"""Bandingkan baseline vs satu eksperimen per seed (selisih berpasangan, CI 95% distribusi t).

python -m experiments.compare                   # default: bimamba_shared
python -m experiments.compare nama_eksperimen   # folder results/nama_eksperimen
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = ["macro_roc_auc", "micro_roc_auc", "macro_pr_auc", "macro_f1",
           "micro_f1", "weighted_f1", "subset_accuracy"]


def load(folder):
    return {r["seed"]: r for r in (json.loads(p.read_text())
                                   for p in Path(folder).glob("seed_*.json"))}


def fmt(v):
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "bimamba_shared"
    base, exp = load("results/baseline"), load(f"results/{name}")
    seeds = sorted(set(base) & set(exp))
    if len(seeds) < 2:
        sys.exit(f"Butuh minimal 2 seed yang sama di results/baseline dan results/{name}")

    lines = [f"Seed: {seeds}", "",
             f"| Metrik | Baseline | {name} | Selisih (CI 95%) |",
             "|---|---|---|---|"]
    for m in METRICS:
        a = np.array([base[s]["test"][m] for s in seeds])
        b = np.array([exp[s]["test"][m] for s in seeds])
        d = b - a
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        lines.append(f"| {m} | {fmt(a)} | {fmt(b)} | "
                     f"{d.mean():+.4f} [{d.mean() - half:+.4f}, {d.mean() + half:+.4f}] |")
    lines += ["", f"Parameter: {base[seeds[0]]['params']:,} vs {exp[seeds[0]]['params']:,}"]

    la = [base[s]["latency_ms"] for s in seeds]
    lb = [exp[s]["latency_ms"] for s in seeds]
    if all(la) and all(lb):
        lines.append(f"Latensi ms/rekaman: {np.mean(la):.3f} vs {np.mean(lb):.3f}")

    text = "\n".join(lines) + "\n"
    print(text)
    Path(f"results/comparison_{name}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()