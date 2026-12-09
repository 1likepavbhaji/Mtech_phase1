"""
Variational quantum circuit (VQC) layer with SWAPPABLE DATA ENCODINGS.

This is the "something new" for the project: the base papers use plain angle (RY) encoding only.
Here we make the encoding a hyper-parameter and compare it in an ablation.

Encodings (n = number of qubits)
    angle_ry     : 1 feature / qubit,  RY(x_i)                       (baseline = base papers)
    dense_angle  : 2 features / qubit, RY(x_2i) then RZ(x_2i+1)      (twice the information per qubit)
    iqp          : H, RZ(x_i), ZZ(x_i * x_j) on all pairs            (feature map with built-in interactions)
    amplitude    : 2^n features -> amplitudes of the state           (exponential compression)
    reuploading  : RY(x_i) re-applied before EVERY variational layer (data re-uploading, Perez-Salinas et al.)

The classical Linear layer in front of the VQC (done by the caller) maps to `n_inputs(encoding, n_qubits)`.
"""
import math
import threading

import pennylane as qml
import torch
import torch.nn as nn

# PennyLane records operations in a process-global queue -> not thread-safe. A3C workers are threads,
# so circuit execution is serialised with this lock (autograd backward is not affected).
_PL_LOCK = threading.RLock()

ENCODINGS = ["angle_ry", "dense_angle", "iqp", "amplitude", "reuploading"]


def n_inputs(encoding: str, n_qubits: int) -> int:
    if encoding == "dense_angle":
        return 2 * n_qubits
    if encoding == "amplitude":
        return 2 ** n_qubits
    return n_qubits


class TorchSim:
    """Exact statevector simulation of the SAME circuit as the PennyLane qnode below, in plain PyTorch
    (backend="torch").  No PennyLane tape -> no global lock, ~10-50x faster for small circuits; gradients by
    autograd (= PennyLane diff_method="backprop").  Wire 0 = most significant bit (PennyLane convention).
    Row-vector convention: state psi (B, 2^n), an operator acts as psi @ A."""

    def __init__(self, n):
        self.n, self.D = n, 2 ** n
        k = torch.arange(self.D)
        bits = torch.stack([(k >> (n - 1 - i)) & 1 for i in range(n)], 1)          # (D, n) bit of wire i
        self.Z = (1 - 2 * bits).to(torch.float32)                                   # Z eigenvalue per wire
        perm = k.clone()                                                            # ring of CNOTs, in order
        for c in range(n):
            t = (c + 1) % n
            f = torch.where(bits[:, c] == 1, k ^ (1 << (n - 1 - t)), k)
            perm = perm[f]
        self.perm = perm
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if self.pairs:
            self.ZZ = torch.stack([self.Z[:, i] * self.Z[:, j] for i, j in self.pairs], 1)   # (D, P)

    @staticmethod
    def _ry(t):                              # (..., ) -> (..., 2, 2) complex
        c, s = torch.cos(t / 2), torch.sin(t / 2)
        return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)

    @staticmethod
    def _rz(t):
        e = torch.exp(-0.5j * t.to(torch.complex64))
        z = torch.zeros_like(e)
        return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)

    def _product(self, amps):               # list of (B, 2) single-qubit states -> (B, D)
        psi = amps[0]
        for a in amps[1:]:
            psi = (psi.unsqueeze(-1) * a.unsqueeze(-2)).reshape(psi.shape[0], -1)
        return psi

    def _apply(self, psi, U, batched):      # U (n,2,2) or (B,n,2,2): U[i] on wire i, applied to psi (B, D)
        B, n = psi.shape[0], self.n
        for i in range(n):
            p = psi.reshape(B, 2 ** i, 2, 2 ** (n - 1 - i))
            psi = ((U[:, i].unsqueeze(1) if batched else U[i]) @ p).reshape(B, self.D)
        return psi

    def _layer(self, psi, w):               # trainable RY then RZ on every wire, then the CNOT ring
        U = self._rz(w[:, 1]) @ self._ry(w[:, 0])                                   # (n, 2, 2)
        return self._apply(psi, U, False)[:, self.perm]

    def _angle_layer(self, psi, x):         # batched RY(x_i) on every wire of a general state
        return self._apply(psi, self._ry(x), True)

    def run(self, x, w, enc):
        B, n = x.shape[0], self.n
        if enc in ("angle_ry", "reuploading"):
            c, s = torch.cos(x / 2), torch.sin(x / 2)
            psi = self._product([torch.stack([c[:, i], s[:, i]], -1).to(torch.complex64) for i in range(n)])
        elif enc == "dense_angle":
            a, b = x[:, 0::2], x[:, 1::2]
            c, s = torch.cos(a / 2).to(torch.complex64), torch.sin(a / 2).to(torch.complex64)
            e = torch.exp(-0.5j * b.to(torch.complex64))
            psi = self._product([torch.stack([c[:, i] * e[:, i], s[:, i] * e[:, i].conj()], -1) for i in range(n)])
        elif enc == "iqp":
            e = torch.exp(-0.5j * x.to(torch.complex64)) / math.sqrt(2)
            psi = self._product([torch.stack([e[:, i], e[:, i].conj()], -1) for i in range(n)])
            if self.pairs:
                phi = torch.stack([x[:, i] * x[:, j] for i, j in self.pairs], 1)        # (B, P)
                psi = psi * torch.exp(-0.5j * (phi @ self.ZZ.T).to(torch.complex64))
        elif enc == "amplitude":
            psi = (x / x.norm(dim=-1, keepdim=True)).to(torch.complex64)
        else:
            raise ValueError(enc)
        for l in range(self.depth):
            if enc == "reuploading" and l > 0:
                psi = self._angle_layer(psi, x)
            psi = self._layer(psi, w[l])
        return (psi.real ** 2 + psi.imag ** 2) @ self.Z


class VQC(nn.Module):
    """Batched VQC.  forward: (B, n_inputs) -> (B, n_qubits)   (Pauli-Z expectation values).
    backend="torch" -> TorchSim (same circuit, pure PyTorch);  otherwise a PennyLane device name."""

    def __init__(self, n_qubits=4, depth=2, encoding="angle_ry", backend="default.qubit"):
        super().__init__()
        assert encoding in ENCODINGS, f"unknown encoding {encoding}"
        self.n, self.depth, self.encoding = n_qubits, depth, encoding
        self.n_in = n_inputs(encoding, n_qubits)
        self.weights = nn.Parameter(0.1 * torch.randn(depth, n_qubits, 2))
        self.backend = backend
        if backend == "torch":
            self.sim = TorchSim(n_qubits)
            self.sim.depth = depth
            return
        dev = qml.device(backend, wires=n_qubits)
        n, enc = n_qubits, encoding

        def angle(x, off=0):
            for i in range(n):
                qml.RY(x[..., off + i], wires=i)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, w):
            if enc == "angle_ry":
                angle(x)
            elif enc == "dense_angle":
                for i in range(n):
                    qml.RY(x[..., 2 * i], wires=i)
                    qml.RZ(x[..., 2 * i + 1], wires=i)
            elif enc == "iqp":
                for i in range(n):
                    qml.Hadamard(wires=i)
                    qml.RZ(x[..., i], wires=i)
                for i in range(n):
                    for j in range(i + 1, n):
                        qml.IsingZZ(x[..., i] * x[..., j], wires=[i, j])
            elif enc == "amplitude":
                qml.AmplitudeEmbedding(x, wires=range(n), normalize=True)
            elif enc == "reuploading":
                pass  # handled in the layer loop
            for l in range(depth):
                if enc == "reuploading":
                    angle(x)
                for i in range(n):
                    qml.RY(w[l, i, 0], wires=i)
                    qml.RZ(w[l, i, 1], wires=i)
                for i in range(n):                      # ring of CNOTs
                    qml.CNOT(wires=[i, (i + 1) % n])
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]

        self.circuit = circuit

    def scale(self, x):
        """Bring the classical projection into the range the encoding expects."""
        if self.encoding == "amplitude":
            return x + 1e-3                       # avoid the all-zero vector; normalised inside the circuit
        return math.pi * torch.tanh(x)            # angles in (-pi, pi)

    def forward(self, x):
        if self.backend == "torch":
            xs = self.scale(x)
            out = self.sim.run(xs.reshape(-1, xs.shape[-1]).float(), self.weights, self.encoding)
            out = out.reshape(*xs.shape[:-1], self.n)
            return out.to(x.dtype)
        with _PL_LOCK:
            out = self.circuit(self.scale(x), self.weights)
        out = torch.stack(list(out), dim=-1) if isinstance(out, (list, tuple)) else out
        return out.to(x.dtype)
