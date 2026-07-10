"""S-DNN base learners — Mo et al. (2023) Table 9 (NASA case): 1-layer/32-unit
RNN/GRU/LSTM + 3-layer(128->64->32) 1D-CNN, each mapping a case's Delta+Meta
run-sequence to a per-run scalar VB prediction. See
configs/techniques/mo2023_sdnn_stacking.yaml for full mechanism/deviations.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

RNN_HIDDEN = 32
CNN_CHANNELS = (128, 64, 32)


class SeqRNNBase(nn.Module):
    """Shared skeleton for plain RNN / GRU / LSTM base learners."""

    def __init__(self, input_dim: int, cell_type: str, hidden_size: int = RNN_HIDDEN) -> None:
        super().__init__()
        cls = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[cell_type]
        self.rnn = cls(input_dim, hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


class CNN1DBase(nn.Module):
    """3-layer causal-padded 1D-CNN, channels 128->64->32, per-timestep scalar head."""

    def __init__(self, input_dim: int, channels: tuple[int, ...] = CNN_CHANNELS, kernel_size: int = 3) -> None:
        super().__init__()
        layers = []
        cin = input_dim
        for cout in channels:
            layers.append(nn.Conv1d(cin, cout, kernel_size, padding=kernel_size - 1))
            layers.append(nn.ReLU())
            cin = cout
        self.conv = nn.Sequential(*layers)
        self.kernel_size = kernel_size
        self.n_layers = len(channels)
        self.head = nn.Linear(cin, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, T] -> causal-trim after each conv -> [B, C_out, T]
        h = x
        for layer in self.conv:
            h = layer(h)
            if isinstance(layer, nn.Conv1d):
                h = h[:, :, : x.shape[-1]]
        return self.head(h.transpose(1, 2)).squeeze(-1)


def pad_batch(seqs: list[np.ndarray], device: torch.device):
    tensors = [torch.tensor(s, dtype=torch.float32) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).to(device)
    return x, lengths


def fit_predict_rnn_base(cell_type: str, train_seqs, train_vb, test_seq, device, seed, epochs, lr, input_dim):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    all_vb = np.concatenate(train_vb)
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = SeqRNNBase(input_dim, cell_type).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    x, lengths = pad_batch(train_seqs, device)
    tgts = [torch.tensor((vb - ymu) / ysd, dtype=torch.float32) for vb in train_vb]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _epoch in range(epochs):
        opt.zero_grad()
        pred = model(x, lengths)
        loss = ((pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        opt.step()

    model.eval()
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).to(device)
    lt = torch.tensor([test_seq.shape[0]])
    with torch.no_grad():
        pred = model(xt, lt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)


def fit_predict_cnn_base(train_seqs, train_vb, test_seq, device, seed, epochs, lr, input_dim):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    all_vb = np.concatenate(train_vb)
    ymu, ysd = float(all_vb.mean()), max(float(all_vb.std()), 1e-8)

    model = CNN1DBase(input_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    tensors = [torch.tensor(s, dtype=torch.float32) for s in train_seqs]
    lengths = [len(s) for s in tensors]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).to(device)
    tgts = [torch.tensor((vb - ymu) / ysd, dtype=torch.float32) for vb in train_vb]
    y = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=float("nan")).to(device)
    mask = ~torch.isnan(y)

    model.train()
    for _epoch in range(epochs):
        opt.zero_grad()
        pred = model(x)
        loss = ((pred[mask] - y[mask]) ** 2).mean()
        loss.backward()
        opt.step()

    model.eval()
    xt = torch.tensor(test_seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2).to(device)
    with torch.no_grad():
        pred = model(xt).squeeze(0).cpu().numpy() * ysd + ymu
    return np.clip(pred, 0.0, None)
