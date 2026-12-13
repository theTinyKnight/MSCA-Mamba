"""python -m experiments.bimamba_shared.train --data data/ptbxl100.npz"""
from experiments.bimamba_shared.model import SharedBiMambaMSCA
from src.engine import run

if __name__ == "__main__":
    run(SharedBiMambaMSCA, "bimamba_shared")
