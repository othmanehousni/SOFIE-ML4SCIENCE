"""Regenerate the paper figures from the recorded measurements, without a GPU."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1] / "results"
INK, BLUE, ORANGE, TEAL = "#172b40", "#235ca3", "#c2521b", "#00786a"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#a1afbd", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "ytick.major.size": 0, "axes.axisbelow": True, "grid.color": "#dce3ea",
    "legend.frameon": False, "pdf.fonttype": 42, "axes.titleweight": "bold",
})
FORMATS = {"fp16_fp32": "FP16", "bf16_fp32": "BF16",
           "fp8_e4m3_e4m3_fp32": "E4 × E4", "fp8_e4m3_e5m2_fp32": "E4 × E5",
           "fp8_e5m2_e5m2_fp32": "E5 × E5"}


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.09,
                    metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


def precision(raw, out):
    data = rows(raw / "blas_formats/sweep.csv")
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    for fmt, mode, label, color, style in [
        ("e4m3_e4m3", "unscaled", "E4 × E4", ORANGE, "o-"),
        ("e4m3_e5m2", "unscaled", "E4 × E5", BLUE, "s-"),
        ("e4m3_e4m3", "amax_scaled", "E4 × E4, scaled", TEAL, "--"),
    ]:
        curve = sorted((int(r["regime"].split("_")[1]), 100 * float(r["rel_frob_err"]))
                       for r in data if r["format"] == f"fp8_{fmt}_fp32" and r["scale_mode"] == mode)
        if [x for x, _ in curve] != list(range(-7, 6)):
            raise ValueError("Missing or repeated sweep level")
        ax.plot(*zip(*curve), style, lw=2, color=color, label=label, ms=4)
    ax.set(yscale="log", ylabel="Relative error (%)", xlabel="Standard deviation of matrix B",
           ylim=(2.8, 130))
    ticks = range(-7, 6, 2)
    ax.set_xticks(list(ticks), [rf"$10^{{{t}}}$" for t in ticks])
    ax.set_yticks([4, 10, 25, 50, 100], ["4", "10", "25", "50", "100"])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    save(fig, out, "fig1_blas_formats_accuracy_range")


def comparison(ax, names, series, xlabel):
    y = np.arange(len(names))
    ax.axvline(1, ls="--", lw=1.2, color=INK)
    for i, (device, values, errors) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * .32
        ax.errorbar(values, y + offset, xerr=errors, fmt=["o", "s"][i],
                    color=[BLUE, ORANGE][i], ms=6, capsize=3, label=device)
    ax.set_yticks(y, names)
    ax.set_ylim(len(y) - .45, -.55)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))


def latency(raw, out):
    fig, ax = plt.subplots(figsize=(5.4, 2.35))
    series = []
    for folder, device in [("blas_formats", "Ryzen CPU"), ("blas_formats_cuda", "Tesla T4")]:
        times = {r["format"]: float(r["median_us"]) for r in rows(raw / folder / "gemm_latency.csv")
                 if r["shape"] == "512x512x512"}
        series.append((device, [times["fp32"] / times[f] for f in FORMATS], None))
    ax.set_xscale("log")
    ax.set_xticks([.25, .5, 1, 2, 4])
    ax.minorticks_off()
    ax.set_xlim(.21, 4.3)
    comparison(ax, list(FORMATS.values()), series, "Speed relative to FP32 on the same device")
    save(fig, out, "fig2_blas_gemm_latency")


def fusion(raw, out):
    names = {"FP8_QDQ_EncodedGemm": "FP8 GEMM", "QDQ_ReduceMean": "Mean",
             "QDQ_MaxPool": "Max pool", "FP16_ReduceL2": "L2 norm",
             "QDQ_GlobalAvgPool": "Global avg. pool",
             "ONNX_QDQ_QuantMatMul_LeakyRelu": "MatMul + LeakyReLU",
             "ONNX_QDQ_QuantConv_Sigmoid": "Conv + sigmoid",
             "FP8_QDQ_EncodedGemmOddScale": "Unfused control"}
    series = []
    for folder, device in [("fusion", "Ryzen CPU"), ("fusion_cuda", "Tesla T4")]:
        path = raw / folder / "summary.json"
        if not path.exists() and folder == "fusion_cuda":
            continue
        data = {r["model"]: r for r in json.loads(path.read_text())["models"]}
        triples = []
        for key in names:
            r = data.get(key + "_Large")
            if r is None:
                triples.append([np.nan] * 3)
                continue
            if r["correctness"] != "PASS":
                raise ValueError(key)
            triples.append([r["speedup_" + t] for t in ("q1", "median", "q3")])
        lo, mid, hi = np.array(triples).T
        series.append((device, mid, [mid - lo, hi - mid]))
    fig, ax = plt.subplots(figsize=(5.05, 3.15))
    comparison(ax, list(names.values()), series, "Baseline time / experimental time (median and IQR)")
    ax.axhline(6.5, color="#bcc7d1", lw=.8)
    save(fig, out, "fig3_sofie_fusion_speedup")


def jets(raw, out):
    data = rows(raw / "jets/predictions.csv")
    names = {"g": "Gluon", "q": "Quark", "t": "Top", "w": "W", "z": "Z"}
    fig, ax = plt.subplots(figsize=(5.8, 2.35))
    y = np.arange(len(names))
    ax.axvline(0, color=INK, lw=1)
    for fmt, delta, color, label in [("qdq_int8", .2, BLUE, "INT8"),
                                     ("qdq_fp8", -.2, ORANGE, "FP8")]:
        changes = []
        for cls in names:
            subset = [r for r in data if r["truth"] == cls]
            net = sum((r[fmt] == cls) - (r["fp32"] == cls) for r in subset)
            changes.append(100 * net / len(subset))
        bars = ax.barh(y + delta, changes, height=.29, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:+.1f}" for v in changes], padding=3, fontsize=9)
    ax.margins(x=.14)
    ax.set_xlabel("Change in recall vs SOFIE FP32 (percentage points)")
    ax.set_yticks(y, list(names.values()))
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    save(fig, out, "fig4_jet_recall")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for plot in (precision, latency, fusion, jets):
        plot(args.raw_dir, args.out_dir)
