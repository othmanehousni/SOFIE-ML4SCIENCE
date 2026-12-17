"""Audit the paper's recorded pairs, predictions and figure inputs without compiling."""
from pathlib import Path
import csv
import json
import math
import statistics
from collections import defaultdict

import numpy as np

RAW = Path(__file__).resolve().parents[1] / "results/raw"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def fusion(folder, expected):
    summary = json.loads((folder / "summary.json").read_text())
    rows = read(folder / "fusion_timings.csv")
    groups = defaultdict(list)
    for row in rows:
        pairs = groups[row["model"]]
        pairs.append(row)
        require(row["backend"] == summary["backend"] and row["correctness"] == "PASS"
                and row["bit_exact"] == "true" and float(row["max_abs_error"]) == 0
                and row["transfers_included"] == "false", row)
        require([int(row[k]) for k in ("warmups", "iterations", "seed")] == [10, 100, 433], row)
    require(len(groups) in expected and len(groups) == len(summary["models"]), folder)
    fingerprints = {}
    for model in summary["models"]:
        name = model["model"]
        block = groups[name]
        require(len(block) == 42, name)
        hashes = {(r["model_sha256"], r["input_sha256"]) for r in block}
        require(len(hashes) == 1, name)
        fingerprints[name] = hashes.pop()
        ratios = []
        for i in range(21):
            pair = block[2*i:2*i+2]
            lat = {r["variant"]: float(r["latency_us"]) for r in pair}
            require(all(math.isfinite(v) and v > 0 for v in lat.values()), name)
            for r in pair:
                require(int(r["pair_id"]) == i+1 and r["order"] == ("BA" if i % 2 else "AB"), name)
                fused = r["variant"] == "experimental" and model["expect_fusion"]
                require((r["fusion_observed"] == "true") == fused, name)
            ratios.append(lat["baseline"] / lat["experimental"])
        require(math.isclose(statistics.median(ratios), model["speedup_median"], rel_tol=1e-6), name)
    print(folder.name, len(groups), "configurations,", len(rows)//2, "pairs")
    return fingerprints


def formats():
    sweep = read(RAW / "blas_formats/sweep.csv")
    require(len(sweep) == 13 * 21, "incomplete magnitude sweep")
    require({r["regime"] for r in sweep} == {f"sigma_{i}" for i in range(-7, 6)}, "sweep levels")
    for row in sweep:
        if row["output"] == "FP32" and row["format"].startswith("fp8_"):
            require(math.isfinite(float(row["rel_frob_err"])), row)
    for folder in ("blas_formats", "blas_formats_cuda"):
        latencies = read(RAW / folder / "gemm_latency.csv")
        variants = {(r["shape"], r["format"]) for r in latencies}
        require(len(variants) == len(latencies) == 78, folder)
        for r in latencies:
            low, med, high = (float(r[k]) for k in ("q1_us", "median_us", "q3_us"))
            require(0 < low <= med <= high and math.isfinite(high), r)
    print("GEMM: 13 sweep levels and 78 latency measurements per device")


def jets():
    rows = read(RAW / "jets/predictions.csv")
    times = read(RAW / "jets/batch_latency_us.csv")
    require([int(r["row_zero_based"]) for r in rows] == list(range(4096, 12288)), "event IDs")
    require([int(r["batch"]) for r in times] == list(range(128)), "batch IDs")
    truth = np.array([r["truth"] for r in rows])
    base = np.array([r["fp32"] for r in rows])
    require(all(r["fp32"] == r["ort_fp32"] for r in rows), "reference disagreement")
    metrics = read(RAW / "jets/metrics.csv")
    require({m["format"] for m in metrics} == {"ort_fp32","fp32","bf16","fp16","qdq_int8","qdq_fp8"}, "formats")
    refs = read(RAW / "jets/fp8_reference.csv")
    require({r["backend"] for r in refs} == {"onnx_reference", "ort_disabled", "ort_default"}, "oracles")
    for r in refs:
        if r["backend"] != "ort_default":
            require(int(r["same_as_sofie"]) == len(rows), r)
    for cls in "gqtwz":
        mask = truth == cls
        print(cls, "n =", sum(mask), "correct FP32, INT8, FP8 =",
              *(sum(r[k] == cls for r in rows if r["truth"] == cls)
                for k in ("fp32", "qdq_int8", "qdq_fp8")))
    for m in metrics:
        key = m["format"]
        pred = np.array([r[key] for r in rows])
        diff = (pred == truth).astype(int) - (base == truth).astype(int)
        lost, gained = np.sum(diff < 0), np.sum(diff > 0)
        require([int(m[k]) for k in ("correct", "changed", "lost", "gained")] ==
                [np.sum(pred == truth), np.sum(base != pred), lost, gained], key)
        require(abs(float(m["accuracy_pct"]) - 100*np.mean(pred == truth)) < .000051, key)
        if key == "ort_fp32":
            continue
        latency = [float(r[key]) for r in times]
        require(all(math.isfinite(v) and v > 0 for v in latency), key)
        # Resampling the paired {-1, 0, 1} changes via their three counts is
        # equivalent to drawing a bootstrap sample of event IDs with replacement.
        n = len(rows)
        counts = np.random.default_rng(433).multinomial(n, [lost/n, gained/n, 1-(lost+gained)/n], 10000)
        low, high = np.percentile(100*(counts[:,1] - counts[:,0])/n, [2.5, 97.5])
        print(f"{key:10s} {statistics.median(latency):7.2f} us   {100*diff.mean():+.3f} pp [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    formats()
    cpu = fusion(RAW / "fusion", (17,))
    gpu = fusion(RAW / "fusion_cuda", (8, 17))
    require(all(cpu[k] == v for k, v in gpu.items()), "CPU/GPU model or input hash mismatch")
    jets()
