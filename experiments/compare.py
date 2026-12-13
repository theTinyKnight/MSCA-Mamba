"""Bandingkan baseline vs eksperimen per seed (selisih berpasangan, CI 95% distribusi t).

python -m experiments.compare
"""
import json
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
    base, exp = load("results/baseline"), load("results/bimamba_shared")
    seeds = sorted(set(base) & set(exp))
    assert len(seeds) >= 2, "butuh minimal 2 seed yang sama di kedua folder"

    lines = [f"Seed: {seeds}", "",
             "| Metrik | Baseline | Shared BiMamba | Selisih (CI 95%) |",
             "|---|---|---|---|"]
    for m in METRICS:
        a = np.array([base[s]["test"][m] for s in seeds])
        b = np.array([exp[s]["test"][m] for s in seeds])
        d = b - a
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        lines.append(f"| {m} | {fmt(a)} | {fmt(b)} | "
                     f"{d.mean():+.4f} [{d.mean() - half:+.4f}, {d.mean() + half:+.4f}] |")
    lines += ["", f"Parameter: {base[seeds[0]]['params']:,} vs {exp[seeds[0]]['params']:,}"]
    if base[seeds[0]]["latency_ms"] and exp[seeds[0]]["latency_ms"]:
        la = [base[s]["latency_ms"] for s in seeds]
        lb = [exp[s]["latency_ms"] for s in seeds]
        lines.append(f"Latensi ms/rekaman: {np.mean(la):.3f} vs {np.mean(lb):.3f}")

    text = "\n".join(lines) + "\n"
    print(text)
    Path("results/comparison.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
