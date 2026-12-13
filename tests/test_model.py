"""Jalankan: python -m tests.test_model   (di CPU: set MSCA_SLOW_MAMBA=1)"""
import torch

from src.model import MSCAMamba, count_params

# jumlah parameter yang dilaporkan paper (Tabel 4)
EXPECTED = {
    "penuh": ({}, 121_149),
    "tanpa SE": ({"use_se": False}, 119_493),
    "tanpa SE & Mamba": ({"use_se": False, "use_mamba": False}, 51_141),
}


def main():
    for name, (kwargs, expected) in EXPECTED.items():
        n = count_params(MSCAMamba(**kwargs))
        print(f"{name:18s} {n:,} (paper {expected:,})")
        assert n == expected

    model = MSCAMamba()
    if torch.cuda.is_available():
        model = model.cuda()
    x = torch.randn(2, 12, 200, device=next(model.parameters()).device)
    assert model(x).shape == (2, 5)
    print("OK")


if __name__ == "__main__":
    main()
