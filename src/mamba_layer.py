"""Pemilihan layer Mamba.

Eksperimen asli WAJIB memakai mamba-ssm (Linux + GPU NVIDIA).
SlowMamba hanya untuk uji coba kode di CPU (set MSCA_SLOW_MAMBA=1),
jumlah parameternya sama tetapi sangat lambat dan hasilnya tidak untuk dilaporkan.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class SlowMamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        x, gate = self.in_proj(x).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bs, Cs = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)
        h = x.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for t in range(T):
            h = torch.exp(dt[:, t, :, None] * A) * h + (dt[:, t] * x[:, t])[:, :, None] * Bs[:, t, None, :]
            ys.append((h * Cs[:, t, None, :]).sum(-1))
        y = torch.stack(ys, dim=1) + x * self.D
        return self.out_proj(y * F.silu(gate))


def make_mamba(d_model, d_state=16, d_conv=4, expand=2):
    if os.environ.get("MSCA_SLOW_MAMBA") == "1":
        print("PERINGATAN: memakai SlowMamba (hanya untuk uji coba)")
        return SlowMamba(d_model, d_state, d_conv, expand)
    try:
        from mamba_ssm import Mamba
    except ImportError as e:
        raise ImportError("mamba-ssm belum terpasang (lihat docs/COLAB.md). "
                          "Untuk uji coba di CPU: MSCA_SLOW_MAMBA=1") from e
    return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
