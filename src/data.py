"""Siapkan PTB-XL 100 Hz: label 5 superclass, split resmi, z-score per lead per rekaman.

Pakai: python -m src.data --root /path/ptbxl --out data/ptbxl100.npz
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Tabel 1 paper: jumlah label per split (dipakai untuk memastikan data benar)
PAPER_COUNTS = {
    "train": [7596, 4379, 4186, 3907, 2119],
    "val": [955, 540, 528, 495, 268],
    "test": [963, 550, 521, 496, 262],
}


def build_labels(root: Path):
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    to_super = scp[scp.diagnostic == 1].diagnostic_class.to_dict()

    y = np.zeros((len(db), len(CLASSES)), dtype=np.float32)
    for i, codes in enumerate(db.scp_codes):
        # semua kode diagnostik dipakai, termasuk likelihood 0 (cara contoh resmi PTB-XL)
        for code in ast.literal_eval(codes):
            if code in to_super:
                y[i, CLASSES.index(to_super[code])] = 1.0

    keep = y.sum(axis=1) > 0  # buang rekaman tanpa superclass
    return db[keep], y[keep]


def zscore(x: np.ndarray) -> np.ndarray:
    """x berbentuk (12, T); normalisasi tiap lead di dalam satu rekaman."""
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / (std + 1e-8)


def split_masks(fold: np.ndarray):
    return {"train": fold <= 8, "val": fold == 9, "test": fold == 10}


def check_counts(y: np.ndarray, fold: np.ndarray):
    for name, mask in split_masks(fold).items():
        got = y[mask].sum(axis=0).astype(int).tolist()
        status = "cocok" if got == PAPER_COUNTS[name] else f"BEDA, paper={PAPER_COUNTS[name]}"
        print(f"{name:5s} n={mask.sum():5d} {dict(zip(CLASSES, got))} -> {status}")


def main():
    import wfdb
    from tqdm import tqdm

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder berisi ptbxl_database.csv")
    ap.add_argument("--out", default="data/ptbxl100.npz")
    args = ap.parse_args()

    root = Path(args.root)
    db, y = build_labels(root)
    fold = db.strat_fold.to_numpy()
    check_counts(y, fold)

    X = np.empty((len(db), 12, 1000), dtype=np.float32)
    for i, name in enumerate(tqdm(db.filename_lr)):
        signal = wfdb.rdrecord(str(root / name)).p_signal  # (1000, 12)
        X[i] = zscore(signal.T)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=X, y=y, fold=fold)
    print("tersimpan:", args.out, X.shape)


if __name__ == "__main__":
    main()
