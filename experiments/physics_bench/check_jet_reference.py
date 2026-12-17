"""Compare the frozen FP8 graph with two independent ONNX execution paths."""
import argparse
import csv
from pathlib import Path
import platform

import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator

from evaluate_jets import ROOT, CLASSES, events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "results/raw/jets")
    args = parser.parse_args()
    x, y = events(args.data)
    with (args.results / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal([CLASSES.index(r["truth"]) for r in rows], y[4096:])
    generated = np.array([CLASSES.index(r["qdq_fp8"]) for r in rows])
    graph = str(ROOT / "experiments/physics_models/lhc_jet_tagger_qdq_fp8.onnx")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    backends = {
        "onnx_reference": ReferenceEvaluator(graph),
        "ort_disabled": ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"]),
        "ort_default": ort.InferenceSession(graph, providers=["CPUExecutionProvider"]),
    }
    with (args.results / "fp8_reference.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["backend", "system", "onnx", "ort", "n", "correct", "same_as_sofie"])
        for name, backend in backends.items():
            scores = np.concatenate([backend.run(None, {"input": batch})[0]
                                     for batch in np.split(x[4096:], 128)])
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite outputs from {name}")
            pred = scores.argmax(1)
            writer.writerow([name, platform.system(), onnx.__version__, ort.__version__,
                             len(pred), sum(pred == y[4096:]), sum(pred == generated)])
            if name != "ort_default":
                np.testing.assert_array_equal(pred, generated)


if __name__ == "__main__":
    main()
