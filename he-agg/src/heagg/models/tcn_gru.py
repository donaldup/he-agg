"""
Hybrid TCN-GRU load forecasting model, matching Section IV-B of the paper:
input 48x5 (lookback x features), hidden size 64, output 24 (horizon).

PyTorch implementation. If your original HE-AGG work used TensorFlow Lite
for edge inference instead, port the trained weights over, or re-train
with this module -- either is fine as long as the paper text matches what
you actually ran.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CausalConv1d(nn.Module):
    """Dilated causal 1D convolution -- the core TCN building block."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=self.pad, dilation=dilation
        )

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, : -self.pad] if self.pad > 0 else out


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        x = self.relu(self.conv1(x))
        x = self.norm(self.conv2(x))
        return self.relu(x + residual)


class TCNGRUForecaster(nn.Module):
    """
    Input:  (batch, lookback=48, n_features)
    Output: (batch, horizon=24)
    """

    def __init__(
        self,
        n_features: int = 5,
        tcn_channels: int = 32,
        gru_hidden: int = 64,
        horizon: int = 24,
        n_tcn_layers: int = 3,
    ):
        super().__init__()
        self.input_proj = nn.Conv1d(n_features, tcn_channels, kernel_size=1)
        self.tcn_layers = nn.ModuleList(
            [
                TCNBlock(tcn_channels, kernel_size=3, dilation=2**i)
                for i in range(n_tcn_layers)
            ]
        )
        self.gru = nn.GRU(input_size=tcn_channels, hidden_size=gru_hidden, batch_first=True)
        self.head = nn.Linear(gru_hidden, horizon)

    def forward(self, x):
        # x: (batch, lookback, n_features) -> (batch, n_features, lookback) for conv
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        for block in self.tcn_layers:
            x = block(x)
        x = x.transpose(1, 2)  # back to (batch, lookback, channels) for GRU
        _, h_n = self.gru(x)
        h_last = h_n[-1]  # (batch, gru_hidden)
        return self.head(h_last)  # (batch, horizon)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
