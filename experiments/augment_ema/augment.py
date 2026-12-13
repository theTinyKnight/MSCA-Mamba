"""Augmentasi sinyal EKG di GPU, per batch, hanya saat training.

Input sudah z-score per lead (std ~ 1), jadi besaran di bawah dalam satuan std.
Tiap jenis augmentasi dipilih acak per rekaman dengan peluang p.
Nilai ditetapkan di awal (tidak di-tuning ke test set), lihat README.md.
"""
import math

import torch


class ECGAugment:
    def __init__(self, p=0.5, fs=100,
                 scale=(0.9, 1.1),            # skala amplitudo per lead
                 wander_amp=0.1,              # amplitudo maksimum baseline wander
                 wander_hz=(0.05, 0.5),       # frekuensi baseline wander (napas/gerak)
                 noise_std=0.05,              # noise Gaussian (EMG/elektroda)
                 mask_max=50,                 # time mask maks 50 sampel = 0,5 s
                 lead_drop_p=0.1):            # peluang tiap lead dinolkan
        self.p, self.fs = p, fs
        self.scale, self.wander_amp, self.wander_hz = scale, wander_amp, wander_hz
        self.noise_std, self.mask_max, self.lead_drop_p = noise_std, mask_max, lead_drop_p

    def _pick(self, B, device):
        return (torch.rand(B, 1, 1, device=device) < self.p).float()

    @torch.no_grad()
    def __call__(self, x):                    # (B, 12, T)
        B, L, T = x.shape
        dev = x.device

        s = torch.empty(B, L, 1, device=dev).uniform_(*self.scale)
        x = x * (1 + self._pick(B, dev) * (s - 1))

        t = torch.arange(T, device=dev) / self.fs
        f = torch.empty(B, 1, 1, device=dev).uniform_(*self.wander_hz)
        phase = torch.rand(B, L, 1, device=dev) * 2 * math.pi
        amp = torch.rand(B, L, 1, device=dev) * self.wander_amp
        x = x + self._pick(B, dev) * amp * torch.sin(2 * math.pi * f * t + phase)

        x = x + self._pick(B, dev) * self.noise_std * torch.randn_like(x)

        width = torch.randint(0, self.mask_max + 1, (B, 1, 1), device=dev)
        start = (torch.rand(B, 1, 1, device=dev) * (T - width + 1)).long()
        idx = torch.arange(T, device=dev)
        time_mask = (idx >= start) & (idx < start + width) & self._pick(B, dev).bool()
        x = x.masked_fill(time_mask, 0.0)

        lead_mask = (torch.rand(B, L, 1, device=dev) < self.lead_drop_p) & self._pick(B, dev).bool()
        return x.masked_fill(lead_mask, 0.0)
