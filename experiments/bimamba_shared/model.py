"""Eksperimen: Bidirectional Mamba berbagi bobot + gate fusion per channel."""
import torch
import torch.nn as nn

from src.model import MSCAMamba


class SharedBiMambaMSCA(MSCAMamba):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = self.proj.out_features
        # sigmoid(0) = 0.5, jadi awalnya rata-rata maju dan mundur
        self.gate = nn.Parameter(torch.zeros(d))

    def sequence(self, x):                      # (B, T, D)
        forward = self.mamba(x)
        backward = self.mamba(x.flip(1)).flip(1)   # bobot Mamba yang sama
        alpha = torch.sigmoid(self.gate)
        return alpha * forward + (1 - alpha) * backward
