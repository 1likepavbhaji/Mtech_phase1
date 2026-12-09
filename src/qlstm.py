"""
QLSTM (Chen, Yoo & Fang 2022) adapted to multi-asset forecasting, plus a matching classical LSTM.

Each of the 4 LSTM gates (forget, input, update, output):
      v_t = [x_t ; h_{t-1}]  ->  Linear -> VQC(encoding) -> Linear -> gate activation
Heads (shared hidden state):  next-day return of every stock (regression, standardised)
                              probability that every stock goes up (classification)
"""
import torch
import torch.nn as nn

from .quantum_layers import VQC, n_inputs


class QGate(nn.Module):
    def __init__(self, in_dim, hidden, n_qubits, depth, encoding, backend):
        super().__init__()
        self.pre = nn.Linear(in_dim, n_inputs(encoding, n_qubits))
        self.vqc = VQC(n_qubits, depth, encoding, backend)
        self.post = nn.Linear(n_qubits, hidden)

    def forward(self, v):
        return self.post(self.vqc(self.pre(v)))


class QLSTMCell(nn.Module):
    def __init__(self, in_dim, hidden, n_qubits, depth, encoding, backend):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.ModuleList([QGate(in_dim + hidden, hidden, n_qubits, depth, encoding, backend)
                                    for _ in range(4)])

    def forward(self, x, state):
        h, c = state
        v = torch.cat([x, h], dim=-1)
        f, i, g, o = [gate(v) for gate in self.gates]
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class Forecaster(nn.Module):
    def __init__(self, in_dim, n_assets, hidden=16, quantum=True, n_qubits=4, depth=2,
                 encoding="angle_ry", backend="default.qubit", layers=1, dropout=0.1):
        super().__init__()
        self.quantum, self.hidden = quantum, hidden
        if quantum:
            self.cell = QLSTMCell(in_dim, hidden, n_qubits, depth, encoding, backend)
        else:
            self.rnn = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.reg = nn.Linear(hidden, n_assets)
        self.cls = nn.Linear(hidden, n_assets)

    def forward(self, x):                       # x: (B, L, F)
        if self.quantum:
            B = x.size(0)
            h = x.new_zeros(B, self.hidden); c = x.new_zeros(B, self.hidden)
            for t in range(x.size(1)):
                h, c = self.cell(x[:, t], (h, c))
        else:
            out, _ = self.rnn(x)
            h = out[:, -1]
        h = self.drop(h)
        return self.reg(h), self.cls(h)

    def n_params(self):
        q = sum(p.numel() for n, p in self.named_parameters() if n.endswith("vqc.weights"))
        t = sum(p.numel() for p in self.parameters())
        return q, t - q
