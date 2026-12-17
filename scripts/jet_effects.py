"""Paired recall changes conditional on true class, with pointwise 95% intervals."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("g", "q", "t", "w", "z")


def effects(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["row_zero_based"]) for r in rows] != list(range(4096, 12288)):
        raise ValueError("Unexpected evaluation rows")
    truth = np.array([r["truth"] for r in rows])
    baseline = np.array([r["fp32"] for r in rows])
    if set(truth) != set(CLASSES):
        raise ValueError("Unexpected class labels")
    for fmt in ("bf16", "fp16", "qdq_int8", "qdq_fp8"):
        pred = np.array([r[fmt] for r in rows])
        if not set(pred).union(baseline) <= set(CLASSES):
            raise ValueError("Unknown predicted class")
        for label in CLASSES:
            mask = truth == label
            n = int(mask.sum())
            a, b = baseline[mask] == label, pred[mask] == label
            lost, gained = int((a & ~b).sum()), int((~a & b).sum())
            # Each paired change is -1, +1 or 0. Sampling the counts is
            # equivalent to resampling n jets with replacement in this class.
            probs = [lost/n, gained/n, (n-lost-gained)/n]
            draws = np.random.default_rng(433).multinomial(n, probs, 10000)
            lo, hi = np.percentile(100*(draws[:, 1]-draws[:, 0])/n, [2.5, 97.5])
            yield dict(format=fmt, label=label, n=n, fp32_correct=int(a.sum()),
                       correct=int(b.sum()), lost=lost, gained=gained,
                       delta_pp=100*(gained-lost)/n, lower_pp=lo, upper_pp=hi)


if __name__ == "__main__":
    data = list(effects(ROOT / "results/raw/jets/predictions.csv"))
    out = ROOT / "results/jet_effects.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print(out)
