"""Evaluate generated CPU classifiers on labelled OpenML 42468 events."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

import numpy as np
import onnxruntime as ort

from run_physics_bench import encode_input_for_dtype, decode_output_bytes

ROOT = Path(__file__).resolve().parents[2]
URL = "https://openml.org/data/v1/download/21854360/hls4ml_lhc_jets_hlf.arff"
SHA = "9afad460cb4d595faae7dabfe158bf1d7a0c7c31cde874131fbfa8f84e7a4d4c"
CLASSES = "gqtwz"  # alphabetic output order, checked on the preprocessing partition
FORMATS = ["fp32", "bf16", "fp16", "qdq_int8", "qdq_fp8"]


def events(path):
    if not path.is_file():
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected OpenML 42468 checksum")
    data = np.loadtxt(path, comments="@", delimiter=",", dtype=str, max_rows=12288)
    if data.shape != (12288, 17):
        raise ValueError(data.shape)
    x = data[:, :16].astype(float)
    y = np.array([CLASSES.index(label) for label in data[:, 16]])
    fit = x[:4096]
    return ((x - fit.mean(0)) / fit.std(0)).astype("f"), y


def predict(directory, batches):
    meta = json.loads(next(directory.glob("*.meta.json")).read_text())
    output = meta["outputs"][0]
    scores, timings = [], []
    for batch in batches:
        raw, _ = encode_input_for_dtype(batch, meta["inputs"][0]["type"])
        (directory / "in_0.bin").write_bytes(raw)
        result = subprocess.run([str(directory / "driver"), "10", "100", "1",
                        meta.get("weight_file", ""), str(directory)],
                       capture_output=True, text=True, check=True)
        timings.append(json.loads(result.stdout.splitlines()[-1])["latency_us_median"])
        data = (directory / "out_0.bin").read_bytes()
        scores.append(decode_output_bytes(data, output["type"], output["shape"]))
    scores = np.concatenate(scores)
    if scores.shape != (8192, 5) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores in {directory}: {scores.shape}, nonfinite={np.sum(~np.isfinite(scores))}")
    return scores, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True, help="physics driver build directory")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/raw/jets")
    args = parser.parse_args()
    x, y = events(args.data)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    ref = ort.InferenceSession(str(ROOT / "experiments/physics_models/lhc_jet_tagger_fp32.onnx"),
                               options, providers=["CPUExecutionProvider"])
    scores = np.concatenate([ref.run(None, {"input": batch})[0] for batch in np.split(x, 192)])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid FP32 scores")
    labels = scores.argmax(1)
    for cls in range(5):
        if np.bincount(labels[:4096][y[:4096] == cls]).argmax() != cls:
            raise ValueError("Check label order on preprocessing data")
    predictions = {"ort_fp32": labels[4096:]}
    times = {}
    for fmt in FORMATS:
        folder = args.work_dir.resolve() / "models" / ("lhc_jet_tagger_" + fmt)
        generated, times[fmt] = predict(folder, np.split(x[4096:], 128))
        if fmt == "fp32":
            np.testing.assert_allclose(generated, scores[4096:], rtol=1e-5, atol=1e-5)
            print("Max absolute SOFIE vs ORT error", np.max(np.abs(generated - scores[4096:])))
        predictions[fmt] = generated.argmax(1)
    truth = y[4096:]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "batch_latency_us.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", *times])
        for i, row in enumerate(zip(*times.values())):
            w.writerow([i, *row])
    with (args.out / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_zero_based", "truth", *predictions])
        for i, row in enumerate(zip(truth, *predictions.values())):
            w.writerow([4096 + i, *(CLASSES[c] for c in row)])
    with (args.out / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["format", "n", "correct", "changed", "lost", "gained", "accuracy_pct"])
        base = predictions["fp32"]
        for fmt, pred in predictions.items():
            row = [fmt, len(truth), sum(pred == truth), sum(pred != base),
                   sum((base == truth) & (pred != truth)), sum((base != truth) & (pred == truth)),
                   round(100 * np.mean(pred == truth), 4)]
            print(*row)
            w.writerow(row)


if __name__ == "__main__":
    main()
