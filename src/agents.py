"""
Actor-critic networks.

ClassicalAC : MLP actor + MLP critic
QuantumAC   : actor and critic each = Linear -> VQC(encoding) -> Linear head  (as in the base papers, with a
              selectable data encoding)
Policy = Gaussian over portfolio logits (state-independent learned std);  portfolio weights = softmax(logits).

Discrete versions (USD/INR experiment, Chen et al.): ClassicalDiscreteAC, ChenQuantumAC -> categorical policy over
hold / buy / sell; forward returns (logits, None, value).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantum_layers import VQC, n_inputs


class ClassicalAC(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=32):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, act_dim))
        self.critic = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, s):
        return self.actor(s), F.softplus(self.log_std) + 1e-3, self.critic(s).squeeze(-1)


class QuantumAC(nn.Module):
    def __init__(self, obs_dim, act_dim, n_qubits=6, depth=2, encoding="angle_ry", backend="default.qubit"):
        super().__init__()
        n_in = n_inputs(encoding, n_qubits)
        self.a_pre, self.a_vqc, self.a_out = nn.Linear(obs_dim, n_in), VQC(n_qubits, depth, encoding, backend), nn.Linear(n_qubits, act_dim)
        self.c_pre, self.c_vqc, self.c_out = nn.Linear(obs_dim, n_in), VQC(n_qubits, depth, encoding, backend), nn.Linear(n_qubits, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, s):
        mu = self.a_out(self.a_vqc(self.a_pre(s)))
        v = self.c_out(self.c_vqc(self.c_pre(s))).squeeze(-1)
        return mu, F.softplus(self.log_std) + 1e-3, v


class ClassicalDiscreteAC(nn.Module):
    """Discrete-action MLP actor-critic (classical A3C baseline of Chen et al.).  forward -> (logits, None, value)"""

    def __init__(self, obs_dim, act_dim, hidden=32):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, act_dim))
        self.critic = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))

    def forward(self, s):
        return self.actor(s), None, self.critic(s).squeeze(-1)


class ChenQuantumAC(nn.Module):
    """QA3C of Chen et al. (2025): state -> Linear + tanh -> ONE shared n-qubit VQC -> separate actor / critic
    heads with a dense layer of `head` units.  forward -> (logits, None, value)"""

    def __init__(self, obs_dim, act_dim, n_qubits=8, depth=2, encoding="angle_ry", backend="default.qubit", head=8):
        super().__init__()
        self.pre = nn.Linear(obs_dim, n_inputs(encoding, n_qubits))
        self.vqc = VQC(n_qubits, depth, encoding, backend)
        self.actor = nn.Sequential(nn.Linear(n_qubits, head), nn.Tanh(), nn.Linear(head, act_dim))
        self.critic = nn.Sequential(nn.Linear(n_qubits, head), nn.Tanh(), nn.Linear(head, 1))

    def forward(self, s):
        q = self.vqc(torch.tanh(self.pre(s)))
        return self.actor(q), None, self.critic(q).squeeze(-1)


class LiuClassicalAC(nn.Module):
    """Classical A3C of Liu et al. (2025) = MorvanZhou pytorch-A3C discrete Net:
    pi = Linear(s,128)-tanh-Linear(128,A);  V = Linear(s,128)-tanh-Linear(128,1)"""

    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.pi1, self.pi2 = nn.Linear(obs_dim, hidden), nn.Linear(hidden, act_dim)
        self.v1, self.v2 = nn.Linear(obs_dim, hidden), nn.Linear(hidden, 1)

    def forward(self, s):
        return self.pi2(torch.tanh(self.pi1(s))), None, self.v2(torch.tanh(self.v1(s))).squeeze(-1)


class LiuQuantumAC(nn.Module):
    """Quantum A3C of Liu et al. (2025), Sec. II-C: SEPARATE VQCs for policy and value
    pi = softmax(W2 tanh(VQC_pi(tanh(W1 s))));  V = W4 tanh(VQC_V(tanh(W3 s)))"""

    def __init__(self, obs_dim, act_dim, n_qubits=8, depth=2, encoding="angle_ry", backend="default.qubit"):
        super().__init__()
        n_in = n_inputs(encoding, n_qubits)
        self.a_pre, self.a_vqc, self.a_out = nn.Linear(obs_dim, n_in), VQC(n_qubits, depth, encoding, backend), nn.Linear(n_qubits, act_dim)
        self.c_pre, self.c_vqc, self.c_out = nn.Linear(obs_dim, n_in), VQC(n_qubits, depth, encoding, backend), nn.Linear(n_qubits, 1)

    def forward(self, s):
        logits = self.a_out(torch.tanh(self.a_vqc(torch.tanh(self.a_pre(s)))))
        v = self.c_out(torch.tanh(self.c_vqc(torch.tanh(self.c_pre(s))))).squeeze(-1)
        return logits, None, v


class LiuSharedQuantumAC(nn.Module):
    """Parameter-shared variant of LiuQuantumAC: ONE VQC feeds both heads (same input layer, same circuit),
    pi = softmax(W2 tanh(VQC(tanh(W1 s))));  V = W4 tanh(VQC(tanh(W1 s)))   -> 9m + 4n + 4 classical, 2nL quantum"""

    def __init__(self, obs_dim, act_dim, n_qubits=8, depth=2, encoding="angle_ry", backend="default.qubit"):
        super().__init__()
        self.pre = nn.Linear(obs_dim, n_inputs(encoding, n_qubits))
        self.vqc = VQC(n_qubits, depth, encoding, backend)
        self.a_out, self.c_out = nn.Linear(n_qubits, act_dim), nn.Linear(n_qubits, 1)

    def forward(self, s):
        q = torch.tanh(self.vqc(torch.tanh(self.pre(s))))
        return self.a_out(q), None, self.c_out(q).squeeze(-1)


class LiuSharedClassicalAC(nn.Module):
    """Classical counterpart of LiuSharedQuantumAC: one shared tanh hidden layer, separate actor / critic heads."""

    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.h = nn.Linear(obs_dim, hidden)
        self.a_out, self.c_out = nn.Linear(hidden, act_dim), nn.Linear(hidden, 1)

    def forward(self, s):
        z = torch.tanh(self.h(s))
        return self.a_out(z), None, self.c_out(z).squeeze(-1)


def make_agent(kind, obs_dim, act_dim, hidden=32, n_qubits=6, depth=2, encoding="angle_ry", backend="default.qubit",
               discrete=False, arch="chen"):
    if discrete and arch == "liu_shared":
        if kind == "a3c":
            return LiuSharedClassicalAC(obs_dim, act_dim, hidden)
        return LiuSharedQuantumAC(obs_dim, act_dim, n_qubits, depth, encoding, backend)
    if discrete and arch == "liu":
        if kind == "a3c":
            return LiuClassicalAC(obs_dim, act_dim, hidden)
        return LiuQuantumAC(obs_dim, act_dim, n_qubits, depth, encoding, backend)
    if discrete:
        if kind == "a3c":
            return ClassicalDiscreteAC(obs_dim, act_dim, hidden)
        return ChenQuantumAC(obs_dim, act_dim, n_qubits, depth, encoding, backend)
    if kind == "a3c":
        return ClassicalAC(obs_dim, act_dim, hidden)
    return QuantumAC(obs_dim, act_dim, n_qubits, depth, encoding, backend)


def count_params(m):
    q = sum(p.numel() for n, p in m.named_parameters() if n.endswith("vqc.weights"))
    return q, sum(p.numel() for p in m.parameters()) - q
