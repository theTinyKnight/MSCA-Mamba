"""python -m experiments.dil8.train --data data/ptbxl100.npz"""
from experiments.dil8.model import Dil8
from src.engine import run

if __name__ == "__main__":
    run(Dil8, "dil8")
