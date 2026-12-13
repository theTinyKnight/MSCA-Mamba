"""Loop training/evaluasi yang dipakai bersama oleh baseline dan eksperimen."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import split_masks
from .metrics import best_thresholds, evaluate
from .model import count_params

SEEDS = [42, 123, 456, 789, 2025]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits(path, smoke=False):
    if smoke:                                 # data acak, hanya untuk cek pipeline
        rng = np.random.default_rng(0)
        X = rng.standard_normal((48, 12, 100)).astype(np.float32)
        y = rng.integers(0, 2, (48, 5)).astype(np.float32)
        y[::2], y[1::2] = 1 - y[1::2], y[1::2].copy()   # tiap kelas punya 0 dan 1
        fold = np.repeat([1, 9, 10], 16)
    else:
        d = np.load(path)
        X, y, fold = d["X"], d["y"], d["fold"]
    return {k: TensorDataset(torch.from_numpy(X[m]), torch.from_numpy(y[m]))
            for k, m in split_masks(fold).items()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.no_grad()
def latency_ms(model, sample, device, warmup=20, runs=200):
    if device.type != "cuda":
        return None
    model.eval()
    x = sample[None].to(device)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / runs


def train_one(model_fn, splits, seed, args, device):
    set_seed(seed)
    model = model_fn().to(device)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(splits["train"], batch_size=16, shuffle=True, generator=gen)
    val_dl = DataLoader(splits["val"], batch_size=64)
    test_dl = DataLoader(splits["test"], batch_size=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(x)

        y_val, p_val = predict(model, val_dl, device)
        auc = evaluate(y_val, p_val, 0.5)["macro_roc_auc"]
        history.append({"epoch": epoch, "train_loss": total / len(splits["train"]),
                        "val_macro_roc_auc": auc})
        print(f"seed {seed} epoch {epoch:2d} loss {history[-1]['train_loss']:.4f} "
              f"val_auc {auc:.4f} ({time.time() - start:.0f}s)", flush=True)

        if auc > best + 1e-4:                 # min_delta
            best, best_state, wait = auc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 7:                     # patience
                break

    model.load_state_dict(best_state)
    thresholds = best_thresholds(*predict(model, val_dl, device))
    result = {
        "seed": seed, "params": count_params(model), "best_val_auc": best,
        "thresholds": thresholds.tolist(),
        "test": evaluate(*predict(model, test_dl, device), thresholds),
        "latency_ms": latency_ms(model, splits["test"][0][0], device),
        "history": history,
    }
    return model, result


def run(model_fn, name):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ptbxl100.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true", help="cek pipeline dengan data acak")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.seeds, args.out = 1, args.seeds[:1], "data/smoke"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.data, args.smoke)

    for seed in args.seeds:
        path = out / f"seed_{seed}.json"
        if path.exists():                     # aman diulang kalau sesi Colab putus
            print("lewati, sudah ada:", path)
            continue
        model, result = train_one(model_fn, splits, seed, args, device)
        torch.save(model.state_dict(), out / f"seed_{seed}.pt")
        path.write_text(json.dumps(result, indent=2))
        print("test macro ROC-AUC:", round(result["test"]["macro_roc_auc"], 4))
