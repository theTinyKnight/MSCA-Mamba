"""Eksperimen: gradient clipping (max_norm 1.0) dan patience 10.

python -m experiments.clip_patience.train --data data/ptbxl100.npz

train_one disalin dari src/engine.py dengan dua perubahan bertanda; baseline tidak diubah.
"""
import copy
import time

import torch
from torch.utils.data import DataLoader

import src.engine as engine
from src.engine import best_thresholds, count_params, evaluate, latency_ms, predict, set_seed
from src.model import MSCAMamba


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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # perubahan 1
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
            if wait >= 10:                   # perubahan 2: patience 7 -> 10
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


if __name__ == "__main__":
    engine.train_one = train_one           # engine.run memakai loop versi eksperimen
    engine.run(MSCAMamba, "clip_patience")
