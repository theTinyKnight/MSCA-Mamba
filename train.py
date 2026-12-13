"""Training baseline: python train.py --data data/ptbxl100.npz"""
from src.engine import run
from src.model import MSCAMamba

if __name__ == "__main__":
    run(MSCAMamba, "baseline")
