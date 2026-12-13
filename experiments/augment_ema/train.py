"""Eksperimen augmentasi + EMA (arsitektur sama dengan baseline, 121.149 parameter).

python -m experiments.augment_ema.train --variant aug_ema   # skenario utama (R3)
python -m experiments.augment_ema.train --variant aug       # ablasi (R1)
python -m experiments.augment_ema.train --variant ema       # ablasi (R2)
Uji pipeline di CPU: MSCA_SLOW_MAMBA=1 python -m experiments.augment_ema.train --smoke

Hasil masuk ke results/augment_ema_<variant>, lalu:
python -m experiments.compare augment_ema_<variant>
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.engine import SEEDS, latency_ms, load_splits, predict, set_seed
from src.metrics import best_thresholds, evaluate
from src.model import MSCAMamba, count_params

from .augment import ECGAugment

VARIANTS = {
    "aug": {"augment": True, "ema": False},
    "ema": {"augment": False, "ema": True},
    "aug_ema": {"augment": True, "ema": True},
}


def model_classes():
    from experiments.bimamba_shared.model import SharedBiMambaMSCA
    return {"baseline": MSCAMamba, "bimamba_shared": SharedBiMambaMSCA}


class EMA:
    """Rata-rata eksponensial bobot; model EMA yang dievaluasi dan disimpan."""

    def __init__(self, model, decay):
        self.decay, self.step = decay, 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))   # pemanasan di awal
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):   # statistik BatchNorm
            e.copy_(b)


def train_one(model_cls, cfg, splits, seed, args, device):
    # protokol sama persis dengan src/engine.py; yang beda hanya augment dan EMA
    set_seed(seed)
    model = model_cls().to(device)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(splits["train"], batch_size=16, shuffle=True, generator=gen)
    val_dl = DataLoader(splits["val"], batch_size=64)
    test_dl = DataLoader(splits["test"], batch_size=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    augment = ECGAugment() if cfg["augment"] else None
    ema = EMA(model, args.ema_decay) if cfg["ema"] else None

    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            if augment:
                x = augment(x)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            if ema:
                ema.update(model)
            total += loss.item() * len(x)

        eval_model = ema.model if ema else model
        y_val, p_val = predict(eval_model, val_dl, device)
        auc = evaluate(y_val, p_val, 0.5)["macro_roc_auc"]
        history.append({"epoch": epoch, "train_loss": total / len(splits["train"]),
                        "val_macro_roc_auc": auc})
        print(f"seed {seed} epoch {epoch:2d} loss {history[-1]['train_loss']:.4f} "
              f"val_auc {auc:.4f} ({time.time() - start:.0f}s)", flush=True)

        if auc > best + 1e-4:
            best, best_state, wait = auc, copy.deepcopy(eval_model.state_dict()), 0
        else:
            wait += 1
            if wait >= 7:
                break

    eval_model = ema.model if ema else model
    eval_model.load_state_dict(best_state)
    thresholds = best_thresholds(*predict(eval_model, val_dl, device))
    result = {
        "seed": seed, "params": count_params(model), "best_val_auc": best,
        "config": {**cfg, "ema_decay": args.ema_decay if ema else None,
                   "augment_params": vars(augment) if augment else None},
        "thresholds": thresholds.tolist(),
        "test": evaluate(*predict(eval_model, test_dl, device), thresholds),
        "latency_ms": latency_ms(eval_model, splits["test"][0][0], device),
        "history": history,
    }
    return eval_model, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="aug_ema")
    ap.add_argument("--model", choices=["baseline", "bimamba_shared"], default="baseline")
    ap.add_argument("--data", default="data/ptbxl100.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--smoke", action="store_true", help="cek pipeline dengan data acak")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.seeds, args.out = 1, args.seeds[:1], "data/smoke"

    name = f"augment_ema_{args.variant}" + ("" if args.model == "baseline" else f"_{args.model}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.data, args.smoke)
    model_cls = model_classes()[args.model]

    for seed in args.seeds:
        path = out / f"seed_{seed}.json"
        if path.exists():                     # aman diulang kalau sesi Colab putus
            print("lewati, sudah ada:", path)
            continue
        model, result = train_one(model_cls, VARIANTS[args.variant], splits, seed, args, device)
        torch.save(model.state_dict(), out / f"seed_{seed}.pt")
        path.write_text(json.dumps(result, indent=2))
        print("test macro ROC-AUC:", round(result["test"]["macro_roc_auc"], 4))


if __name__ == "__main__":
    main()
