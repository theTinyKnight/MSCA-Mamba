"""Baseline MSCA-Mamba (Cetintas, Diagnostics 2026). Asumsi dijelaskan di docs/ASUMSI.md."""
import torch
import torch.nn as nn

from .mamba_layer import make_mamba


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction), nn.ReLU(),
            nn.Linear(channels // reduction, channels), nn.Sigmoid(),
        )

    def forward(self, x):                       # (B, C, T)
        return x * self.fc(x.mean(dim=-1)).unsqueeze(-1)


class MSCAMamba(nn.Module):
    def __init__(self, num_classes=5, branch_ch=32, dilations=(1, 2, 4),
                 use_se=True, use_mamba=True, mamba_dropout=0.1, head_dropout=0.3):
        super().__init__()
        d = branch_ch * len(dilations)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(12, branch_ch, kernel_size=7, dilation=r, padding=3 * r),
                nn.BatchNorm1d(branch_ch),
                nn.ReLU(),
                SEBlock(branch_ch) if use_se else nn.Identity(),
            )
            for r in dilations
        ])
        self.proj = nn.Linear(d, d)
        self.use_mamba = use_mamba
        if use_mamba:
            self.norm = nn.LayerNorm(d)
            self.mamba = make_mamba(d, d_state=16, d_conv=4, expand=2)
            self.dropout = nn.Dropout(mamba_dropout)
        self.norm_final = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(2 * d, 128), nn.GELU(), nn.Dropout(head_dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(head_dropout),
            nn.Linear(64, num_classes),
        )

    def sequence(self, x):
        """Pemodelan urutan. Eksperimen meng-override method ini saja."""
        return self.mamba(x)

    def forward(self, x):                       # (B, 12, T)
        f = torch.cat([branch(x) for branch in self.branches], dim=1)
        z = self.proj(f.transpose(1, 2))        # (B, T, 96)
        if self.use_mamba:
            z = z + self.dropout(self.sequence(self.norm(z)))
        z = self.norm_final(z)
        pooled = torch.cat([z.mean(dim=1), z.amax(dim=1)], dim=1)
        return self.head(pooled)                # logit, tanpa sigmoid


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
