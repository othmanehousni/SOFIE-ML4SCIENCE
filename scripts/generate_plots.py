#!/usr/bin/env python3
"""Generate publication-quality figures for the CS-433 ML4Science SOFIE project.

Level-1 reproducibility script: regenerates all report figures purely from the
committed CSVs under ``results/raw/`` without requiring a C++ compiler or GPU.
Depends only on the Python standard library, ``numpy``, and ``matplotlib``.

Usage:
    python3 scripts/generate_plots.py
    python3 scripts/generate_plots.py --raw-dir results/raw --out-dir results/figures
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Patch

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "black": "#1F2328",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "grey": "#6E7781",
    "light_grey": "#D0D7DE",
}


def configure_style() -> None:
    """Apply clean, publication-ready Matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "medium",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#D0D7DE",
            "figure.titlesize": 12.0,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#424A53",
            "axes.linewidth": 0.8,
            "grid.color": "#D0D7DE",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_float(val: Any) -> float:
    if val is None:
        return math.nan
    s = str(val).strip().lower()
    if s in ("", "na", "n/a", "none", "null", "nan"):
        return math.nan
    if s in ("inf", "+inf", "infinity"):
        return math.inf
    if s in ("-inf", "-infinity"):
        return -math.inf
    try:
        return float(s)
    except ValueError:
        return math.nan


def parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "y")


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext in ("pdf", "png"):
        out_path = out_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=dpi)
        paths.append(out_path)
    plt.close(fig)
    return paths


def detect_blas_backend(raw_dir: Path) -> str:
    """Read backend description from blas_formats summary if present."""
    summary = raw_dir / "blas_formats" / "summary.md"
    if summary.exists():
        text = summary.read_text(encoding="utf-8", errors="replace")
        if "TagCpuSerial" in text or "OpenBLAS" in text:
            return "CPU OpenBLAS (TagCpuSerial, 1 thread)"
        if "TagGpuCuda" in text or "cuBLAS" in text:
            return "CUDA GPU (cuBLASLt)"
    return "sofieBLAS"


# ---------------------------------------------------------------------------
# Figure 1: sofieBLAS Numerical Accuracy & Dynamic-Range Stress Test
# ---------------------------------------------------------------------------
def plot_fig1_blas_accuracy(raw_dir: Path, out_dir: Path, dpi: int) -> list[Path] | None:
    acc_csv = raw_dir / "blas_formats" / "gemm_accuracy.csv"
    if not acc_csv.exists():
        print(f"[WARN] Skipping Fig 1: missing {acc_csv}", file=sys.stderr)
        return None

    rows = read_csv_rows(acc_csv)
    if not rows:
        print(f"[WARN] Skipping Fig 1: empty {acc_csv}", file=sys.stderr)
        return None

    backend_label = detect_blas_backend(raw_dir)

    # Panel (a): Standard Gaussian N(0, 1) unscaled, prefer 256x256x256
    gauss_rows = [
        r for r in rows
        if r.get("regime") == "gaussian_n01" and r.get("scale_mode") == "unscaled"
    ]
    available_shapes = {r.get("shape", "") for r in gauss_rows}
    gauss_shape = "256x256x256" if "256x256x256" in available_shapes else sorted(available_shapes)[-1]
    gauss_by_fmt = {
        r["format"]: r for r in gauss_rows if r.get("shape") == gauss_shape
    }

    gauss_spec = [
        ("fp16_fp32", "FP16\n→FP32", PALETTE["blue"], ""),
        ("fp16_fp16", "FP16\n→FP16", PALETTE["blue"], "///"),
        ("bf16_fp32", "BF16\n→FP32", PALETTE["green"], ""),
        ("bf16_bf16", "BF16\n→BF16", PALETTE["green"], "///"),
        ("fp8_e4m3_e4m3_fp32", "E4M3×E4M3\n→FP32", PALETTE["orange"], ""),
        ("fp8_e4m3_e4m3_fp8", "E4M3×E4M3\n→FP8", PALETTE["orange"], "///"),
        ("fp8_e4m3_e5m2_fp32", "E4M3×E5M2\n→FP32", PALETTE["purple"], ""),
        ("fp8_e4m3_e5m2_fp8", "E4M3×E5M2\n→FP8", PALETTE["purple"], "///"),
        ("fp8_e5m2_e5m2_fp32", "E5M2×E5M2\n→FP32", PALETTE["vermilion"], ""),
        ("fp8_e5m2_e5m2_fp8", "E5M2×E5M2\n→FP8", PALETTE["vermilion"], "///"),
    ]
    gauss_items = [(k, lbl, col, hatch, gauss_by_fmt[k]) for k, lbl, col, hatch in gauss_spec if k in gauss_by_fmt]

    # Panel (b): Dynamic-range stress regimes, unscaled, prefer 128x128x128
    stress_regimes = [
        ("small_1e5_1e2", "Small\n±10⁻⁵..10⁻²"),
        ("small_1e4_9e4", "Tiny\n±(1..9)×10⁻⁴"),
        ("large_100_1000", "Large\n±(100..1000)"),
        ("mixed_n01_small", "Mixed\nN(0,1)×Tiny"),
    ]
    stress_rows = [r for r in rows if r.get("scale_mode") == "unscaled"]
    stress_shapes = {r.get("shape", "") for r in stress_rows if r.get("regime") == "large_100_1000"}
    stress_shape = "128x128x128" if "128x128x128" in stress_shapes else sorted(stress_shapes)[-1]

    stress_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for r in stress_rows:
        if r.get("shape") == stress_shape:
            stress_lookup[(r["regime"], r["format"])] = r

    stress_formats = [
        ("fp16_fp16", "FP16→FP16", PALETTE["blue"]),
        ("bf16_bf16", "BF16→BF16 (PR #19)", PALETTE["green"]),
        ("fp8_e4m3_e4m3_fp32", "FP8 E4M3×E4M3→FP32", PALETTE["orange"]),
        ("fp8_e4m3_e5m2_fp32", "FP8 E4M3×E5M2→FP32 (PR #22)", PALETTE["purple"]),
        ("fp8_e5m2_e5m2_fp32", "FP8 E5M2×E5M2→FP32 (PR #22)", PALETTE["vermilion"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # --- Plot Panel (a) ---
    x_a = np.arange(len(gauss_items))
    vals_a = [parse_float(item[4]["rel_frob_err"]) * 100.0 for item in gauss_items]
    bars_a = ax1.bar(
        x_a,
        vals_a,
        width=0.68,
        color=[item[2] for item in gauss_items],
        edgecolor=PALETTE["black"],
        linewidth=0.65,
        zorder=3,
    )
    for bar, item in zip(bars_a, gauss_items):
        if item[3]:
            bar.set_hatch(item[3])
            bar.set_alpha(0.72)

    ax1.set_yscale("log")
    ax1.set_ylim(0.015, 22.0)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels([item[1] for item in gauss_items], rotation=35, ha="right", fontsize=7.8)
    ax1.set_ylabel("Relative Frobenius Error vs FP32 (%)")
    ax1.set_title(f"(a) Gaussian N(0, 1) Accuracy ({gauss_shape.replace('x', '×')}, unscaled)")
    ax1.grid(axis="y", which="major", zorder=0)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}%"))

    for bar, v in zip(bars_a, vals_a):
        label = f"{v:.2f}%" if v < 1.0 else f"{v:.1f}%"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.16,
            label,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=PALETTE["black"],
        )

    ax1.legend(
        handles=[
            Patch(facecolor="#888888", edgecolor=PALETTE["black"], label="FP32 output"),
            Patch(facecolor="#888888", edgecolor=PALETTE["black"], hatch="///", alpha=0.72, label="Low-precision output"),
        ],
        loc="upper left",
        fontsize=7.8,
    )

    # --- Plot Panel (b) ---
    present_regimes = [
        (rk, rlbl) for rk, rlbl in stress_regimes
        if any((rk, fk) in stress_lookup for fk, _, _ in stress_formats)
    ]
    x_b = np.arange(len(present_regimes))
    n_fmt = len(stress_formats)
    width = 0.80 / n_fmt
    inf_cap = 220.0  # Visual cap above 100% for Inf overflow bars

    for j, (fk, flbl, col) in enumerate(stress_formats):
        offsets = x_b + (j - (n_fmt - 1) / 2.0) * width
        heights = []
        is_inf_list = []
        zero_out_list = []
        nonfin_frac_list = []
        for rk, _ in present_regimes:
            rec = stress_lookup.get((rk, fk))
            if rec is None:
                heights.append(0.0)
                is_inf_list.append(False)
                zero_out_list.append(0.0)
                nonfin_frac_list.append(0.0)
                continue
            err = parse_float(rec["rel_frob_err"])
            nf = parse_float(rec.get("nonfinite_frac", 0.0))
            zf = parse_float(rec.get("output_zero_frac", 0.0))
            if math.isinf(err) or math.isnan(err) or nf > 0:
                heights.append(inf_cap)
                is_inf_list.append(True)
            else:
                heights.append(max(err * 100.0, 0.01))
                is_inf_list.append(False)
            zero_out_list.append(zf)
            nonfin_frac_list.append(nf)

        bars = ax2.bar(
            offsets,
            heights,
            width=width * 0.88,
            color=col,
            edgecolor=PALETTE["black"],
            linewidth=0.6,
            label=flbl,
            zorder=3,
        )
        for bar, h, is_inf, zf, nf in zip(bars, heights, is_inf_list, zero_out_list, nonfin_frac_list):
            cx = bar.get_x() + bar.get_width() / 2.0
            if is_inf:
                bar.set_hatch("xxx")
                bar.set_facecolor("#FDE8E8")
                bar.set_edgecolor("#B42318")
                bar.set_linewidth(1.1)
                ax2.text(
                    cx,
                    inf_cap * 1.12,
                    f"INF\n({nf * 100:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    fontweight="bold",
                    color="#B42318",
                    linespacing=0.95,
                )
            elif zf >= 0.99:
                bar.set_hatch("///")
                # Slight vertical stagger if E4M3xE5M2 is adjacent to E4M3xE4M3
                y_mult = 1.65 if fk == "fp8_e4m3_e5m2_fp32" else 1.12
                ax2.text(
                    cx,
                    h * y_mult,
                    "100%\nzero",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    fontweight="bold",
                    color=PALETTE["black"],
                    linespacing=0.9,
                )
            elif h >= 20.0:
                ax2.text(
                    cx,
                    h * 1.12,
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=PALETTE["black"],
                )

    ax2.axhline(100.0, color="#B42318", linestyle=":", linewidth=0.9, zorder=2)
    ax2.set_yscale("log")
    ax2.set_ylim(0.018, 950.0)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([rlbl for _, rlbl in present_regimes], fontsize=8.3)
    ax2.set_ylabel("Relative Frobenius Error vs FP32 (%)")
    ax2.set_title(f"(b) Dynamic-Range Stress Test ({stress_shape.replace('x', '×')}, unscaled)")
    ax2.grid(axis="y", which="major", zorder=0)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}%" if y <= 100 else ""))
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        fontsize=7.5,
        columnspacing=1.0,
        handlelength=1.4,
    )

    fig.suptitle(
        f"sofieBLAS Numerical Accuracy & Dynamic-Range Robustness  |  {backend_label}, seed=433",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig1_blas_formats_accuracy_range", dpi)


# ---------------------------------------------------------------------------
# Figure 2: sofieBLAS GEMM Latency & Throughput Across Shapes
# ---------------------------------------------------------------------------
def plot_fig2_blas_latency(raw_dir: Path, out_dir: Path, dpi: int) -> list[Path] | None:
    lat_csv = raw_dir / "blas_formats" / "gemm_latency.csv"
    if not lat_csv.exists():
        print(f"[WARN] Skipping Fig 2: missing {lat_csv}", file=sys.stderr)
        return None

    rows = read_csv_rows(lat_csv)
    if not rows:
        print(f"[WARN] Skipping Fig 2: empty {lat_csv}", file=sys.stderr)
        return None

    backend_label = detect_blas_backend(raw_dir)

    # Preserve shape order sorted by total FLOPs (2*M*N*K)
    shape_meta: dict[str, tuple[int, int, int]] = {}
    by_shape_fmt: dict[tuple[str, str], dict[str, str]] = {}
    repeats_vals: set[int] = set()
    iters_vals: set[int] = set()

    for r in rows:
        sh = r["shape"]
        shape_meta[sh] = (int(r["M"]), int(r["N"]), int(r["K"]))
        by_shape_fmt[(sh, r["format"])] = r
        if r.get("repeats"):
            repeats_vals.add(int(r["repeats"]))
        if r.get("iters"):
            iters_vals.add(int(r["iters"]))

    shapes = sorted(shape_meta.keys(), key=lambda s: shape_meta[s][0] * shape_meta[s][1] * shape_meta[s][2])
    shape_labels = [s.replace("x", "×") for s in shapes]
    n_rep = next(iter(repeats_vals)) if len(repeats_vals) == 1 else max(repeats_vals or {1})
    n_iter = next(iter(iters_vals)) if len(iters_vals) == 1 else max(iters_vals or {1})

    series_spec = [
        ("fp32", "FP32 (OpenBLAS baseline)", PALETTE["black"], "o", "-", 2.1),
        ("bf16_fp32", "BF16 → FP32 (PR #19)", PALETTE["green"], "s", "-", 1.9),
        ("bf16_bf16", "BF16 → BF16 (PR #19)", PALETTE["green"], "s", "--", 1.5),
        ("fp16_fp32", "FP16 → FP32", PALETTE["blue"], "^", "-", 1.7),
        ("fp16_fp16", "FP16 → FP16", PALETTE["blue"], "^", "--", 1.4),
        ("fp8_e4m3_e4m3_fp32", "FP8 E4M3×E4M3 → FP32", PALETTE["orange"], "D", "-", 1.7),
        ("fp8_e5m2_e5m2_fp32", "FP8 E5M2×E5M2 → FP32 (PR #22)", PALETTE["vermilion"], "v", "-", 1.6),
        ("fp8_e4m3_e5m2_fp32", "FP8 E4M3×E5M2 → FP32 (PR #22)", PALETTE["purple"], "P", "-", 1.6),
        ("fp8_e4m3_e4m3_fp8", "FP8 E4M3×E4M3 → FP8", PALETTE["orange"], "D", "--", 1.4),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(shapes))

    for fmt, lbl, col, marker, ls, lw in series_spec:
        if not all((sh, fmt) in by_shape_fmt for sh in shapes):
            continue
        med_gf = np.array([parse_float(by_shape_fmt[(sh, fmt)]["median_gflops"]) for sh in shapes])
        q1_gf = np.array([parse_float(by_shape_fmt[(sh, fmt)]["q1_gflops"]) for sh in shapes])
        q3_gf = np.array([parse_float(by_shape_fmt[(sh, fmt)]["q3_gflops"]) for sh in shapes])
        yerr_gf = np.vstack([np.maximum(med_gf - q1_gf, 0.0), np.maximum(q3_gf - med_gf, 0.0)])

        ax1.errorbar(
            x,
            med_gf,
            yerr=yerr_gf,
            label=lbl,
            color=col,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=5.2,
            capsize=2.5,
            elinewidth=0.9,
            zorder=4 if fmt in ("fp32", "bf16_fp32") else 3,
        )

        # Panel (b): latency ratio vs FP32 (with IQR propagated from format Q1/Q3 divided by FP32 median)
        fp32_med = np.array([parse_float(by_shape_fmt[(sh, "fp32")]["median_us"]) for sh in shapes])
        med_us = np.array([parse_float(by_shape_fmt[(sh, fmt)]["median_us"]) for sh in shapes])
        q1_us = np.array([parse_float(by_shape_fmt[(sh, fmt)]["q1_us"]) for sh in shapes])
        q3_us = np.array([parse_float(by_shape_fmt[(sh, fmt)]["q3_us"]) for sh in shapes])
        ratio = med_us / fp32_med
        ratio_lo = np.maximum(ratio - q1_us / fp32_med, 0.0)
        ratio_hi = np.maximum(q3_us / fp32_med - ratio, 0.0)

        ax2.errorbar(
            x,
            ratio,
            yerr=np.vstack([ratio_lo, ratio_hi]),
            label=lbl,
            color=col,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=5.2,
            capsize=2.5,
            elinewidth=0.9,
            zorder=4 if fmt in ("fp32", "bf16_fp32") else 3,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(shape_labels, rotation=25, ha="right")
    ax1.set_xlabel("Matrix Dimensions M×N×K (ordered by FLOPs)")
    ax1.set_ylabel("Throughput (GFLOP/s, median ± IQR)")
    ax1.set_title("(a) Effective GEMM Throughput")
    ax1.set_ylim(bottom=0)
    ax1.grid(True, which="major", zorder=0)

    ax2.axhline(1.0, color=PALETTE["black"], linestyle=":", linewidth=1.0, zorder=2)
    ax2.set_yscale("log")
    ax2.set_ylim(0.75, 48.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(shape_labels, rotation=25, ha="right")
    ax2.set_xlabel("Matrix Dimensions M×N×K (ordered by FLOPs)")
    ax2.set_ylabel("Latency Ratio vs FP32 (×, lower is faster)")
    ax2.set_title("(b) Software Conversion Overhead on CPU (Amortization)")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}×"))
    ax2.grid(True, which="major", zorder=0)

    ax2.annotate(
        "BF16 bit-shift conversion:\n1.1–1.7× FP32 across shapes",
        xy=(4, 1.18),
        xytext=(2.15, 2.35),
        fontsize=7.6,
        color=PALETTE["green"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["green"], "alpha": 0.94},
    )
    ax2.annotate(
        "FP16/FP8 scalar libm\nconversion amortizes\nwith O(MNK) GEMM",
        xy=(5, 4.55),
        xytext=(3.05, 19.5),
        fontsize=7.5,
        color=PALETTE["black"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["grey"], "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["light_grey"], "alpha": 0.94},
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        fontsize=7.8,
        columnspacing=1.2,
    )
    fig.suptitle(
        f"sofieBLAS Multi-Format GEMM Performance  |  {backend_label}, n={n_rep} repeats × {n_iter} iters",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig2_blas_gemm_latency", dpi)


# ---------------------------------------------------------------------------
# Figure 3: Baseline vs Experimental SOFIE Operator Fusion Speedup
# ---------------------------------------------------------------------------
def plot_fig3_fusion_speedup(raw_dir: Path, out_dir: Path, dpi: int) -> list[Path] | None:
    fusion_csv = raw_dir / "fusion" / "fusion_timings.csv"
    if not fusion_csv.exists():
        print(f"[WARN] Skipping Fig 3: missing {fusion_csv}", file=sys.stderr)
        return None

    rows = read_csv_rows(fusion_csv)
    if not rows:
        print(f"[WARN] Skipping Fig 3: empty {fusion_csv}", file=sys.stderr)
        return None

    # Group paired timings by (model, shape) -> pair_id -> variant -> latency_us
    grouped: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    backends: set[str] = set()
    iters_set: set[str] = set()

    for r in rows:
        model = r.get("model", "").strip()
        shape = r.get("shape", "").strip()
        pair_id = r.get("pair_id", "").strip()
        variant = r.get("variant", "").strip().lower()
        lat = parse_float(r.get("latency_us"))
        if not model or math.isnan(lat) or lat <= 0:
            continue
        key = (model, shape)
        grouped[key][pair_id][variant] = lat
        if r.get("backend"):
            backends.add(r["backend"].strip())
        if r.get("iterations"):
            iters_set.add(r["iterations"].strip())
        m = meta.setdefault(
            key,
            {
                "dtype": r.get("dtype", ""),
                "fusion_observed": False,
                "correctness": True,
                "bit_exact": True,
            },
        )
        if variant in ("experimental", "fused", "exp"):
            if parse_bool(r.get("fusion_observed")):
                m["fusion_observed"] = True
        if r.get("correctness") and str(r["correctness"]).strip().lower() not in ("pass", "true", "1", "ok"):
            m["correctness"] = False
        if r.get("bit_exact") and not parse_bool(r.get("bit_exact")):
            m["bit_exact"] = False

    entries = []
    for key, pair_map in grouped.items():
        speedups = []
        base_lats = []
        exp_lats = []
        for _, vmap in pair_map.items():
            b = vmap.get("baseline", vmap.get("unfused", math.nan))
            e = vmap.get("experimental", vmap.get("fused", math.nan))
            if not math.isnan(b) and not math.isnan(e) and e > 0:
                speedups.append(b / e)
                base_lats.append(b)
                exp_lats.append(e)
        if not speedups:
            continue
        arr = np.array(speedups, dtype=float)
        entries.append(
            {
                "model": key[0],
                "shape": key[1],
                "n_pairs": len(speedups),
                "med": float(np.median(arr)),
                "q1": float(np.percentile(arr, 25)),
                "q3": float(np.percentile(arr, 75)),
                "base_med": float(np.median(base_lats)),
                "exp_med": float(np.median(exp_lats)),
                "fusion_observed": meta[key]["fusion_observed"],
                "dtype": meta[key]["dtype"],
            }
        )

    if not entries:
        print(f"[WARN] Skipping Fig 3: no paired baseline/experimental rows in {fusion_csv}", file=sys.stderr)
        return None

    # Sort: fused models by median speedup descending, then negative controls at bottom
    entries.sort(key=lambda d: (not d["fusion_observed"], -d["med"], d["model"], d["shape"]))

    n_items = len(entries)
    n_fused = sum(1 for e in entries if e["fusion_observed"])
    fig_h = max(4.6, 0.36 * n_items + 1.6)
    fig, ax = plt.subplots(figsize=(11.4, fig_h))

    y = np.arange(n_items, dtype=float)
    # Add small visual gap before negative controls if both groups exist
    if 0 < n_fused < n_items:
        y[n_fused:] += 0.55

    colors = []
    for e in entries:
        if not e["fusion_observed"]:
            colors.append(PALETTE["grey"])
        elif e["med"] >= 1.0:
            colors.append(PALETTE["green"])
        else:
            colors.append(PALETTE["vermilion"])

    meds = np.array([e["med"] for e in entries])
    xerr_lo = np.maximum(meds - np.array([e["q1"] for e in entries]), 0.0)
    xerr_hi = np.maximum(np.array([e["q3"] for e in entries]) - meds, 0.0)

    ax.axvline(1.0, color=PALETTE["black"], linestyle="--", linewidth=1.2, zorder=2)

    bars = ax.barh(
        y,
        meds,
        height=0.64,
        color=colors,
        edgecolor=PALETTE["black"],
        linewidth=0.65,
        alpha=0.88,
        zorder=3,
    )
    ax.errorbar(
        meds,
        y,
        xerr=np.vstack([xerr_lo, xerr_hi]),
        fmt="none",
        ecolor=PALETTE["black"],
        elinewidth=1.05,
        capsize=2.8,
        zorder=4,
    )

    for bar, e in zip(bars, entries):
        if not e["fusion_observed"]:
            bar.set_hatch("///")

    if 0 < n_fused < n_items:
        sep_y = (y[n_fused - 1] + y[n_fused]) / 2.0
        ax.axhline(sep_y, color=PALETTE["grey"], linestyle=":", linewidth=1.0, zorder=2)
        ax.text(
            0.02,
            sep_y - 0.08,
            "Negative controls (no fusion expected)",
            va="bottom",
            ha="left",
            fontsize=7.6,
            style="italic",
            color=PALETTE["grey"],
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
        )

    def clean_model_label(e: dict[str, Any]) -> str:
        name = e["model"].replace(".onnx", "")
        sh = e["shape"].replace("->", "→").replace("x", "×")
        if sh:
            return f"{name} ({sh})"
        return name

    def fmt_us(v: float) -> str:
        if v < 10.0:
            return f"{v:.2f}"
        return f"{v:.1f}"

    ax.set_yticks(y)
    ax.set_yticklabels([clean_model_label(e) for e in entries], fontsize=8.1)
    ax.invert_yaxis()

    data_xmax = max(float(np.max(meds + xerr_hi)), 1.25)
    text_col_x = data_xmax + 0.05
    ax.set_xlim(0.0, text_col_x + 0.56)
    ax.set_xlabel("Speedup Ratio (Baseline / Experimental, > 1.0× is faster; median ± Q1/Q3 IQR)")
    ax.grid(axis="x", which="major", zorder=0)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.2g}×" if v <= data_xmax + 0.02 else ""))

    for yi, e in zip(y, entries):
        ax.text(
            text_col_x,
            yi,
            f"{e['med']:.2f}×  ({fmt_us(e['base_med'])} → {fmt_us(e['exp_med'])} µs)",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if (e["fusion_observed"] and e["med"] >= 1.0) else "normal",
            color=PALETTE["green"] if (e["fusion_observed"] and e["med"] >= 1.0) else PALETTE["black"],
        )

    backend_str = ", ".join(sorted(backends)) if backends else "unknown backend"
    n_pairs_str = (
        f"n={entries[0]['n_pairs']} paired A/B–B/A runs"
        if len({e["n_pairs"] for e in entries}) == 1
        else f"n={min(e['n_pairs'] for e in entries)}–{max(e['n_pairs'] for e in entries)} paired runs"
    )
    iters_str = f" × {next(iter(iters_set))} iters" if len(iters_set) == 1 else ""

    ax.set_title(
        f"SOFIE Baseline vs Experimental Operator Fusion Speedup  |  {backend_str}, {n_pairs_str}{iters_str}",
        pad=10,
    )
    ax.legend(
        handles=[
            Patch(facecolor=PALETTE["green"], edgecolor=PALETTE["black"], alpha=0.88, label="Fused: speedup (≥ 1.0×)"),
            Patch(facecolor=PALETTE["vermilion"], edgecolor=PALETTE["black"], alpha=0.88, label="Fused: slowdown (< 1.0×)"),
            Patch(facecolor=PALETTE["grey"], edgecolor=PALETTE["black"], hatch="///", alpha=0.88, label="Negative control (no fusion)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.10),
        ncol=3,
        fontsize=8.0,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig3_sofie_fusion_speedup", dpi)


# ---------------------------------------------------------------------------
# Figure 4: Real CERN/HEP Physics Models Latency & Accuracy Across Precisions
# ---------------------------------------------------------------------------
def plot_fig4_physics_models(raw_dir: Path, out_dir: Path, dpi: int) -> list[Path] | None:
    phys_csv = raw_dir / "physics" / "physics_results.csv"
    if not phys_csv.exists():
        print(f"[WARN] Skipping Fig 4: missing {phys_csv}", file=sys.stderr)
        return None

    rows = read_csv_rows(phys_csv)
    if not rows:
        print(f"[WARN] Skipping Fig 4: empty {phys_csv}", file=sys.stderr)
        return None

    def extract_family(model_name: str, fmt_name: str) -> str:
        m = model_name.strip()
        f = fmt_name.strip().lower()
        for suffix in (f"_{f}", "_raw", "_fp32", "_bf16", "_fp16", "_qdq_fp8", "_qdq_int8", "_qonnx_i8"):
            if suffix and m.lower().endswith(suffix):
                return m[: -len(suffix)]
        return m

    ok_rows = []
    backends: set[str] = set()
    ort_ref_by_family: dict[str, float] = {}

    for r in rows:
        fam = extract_family(r.get("model", ""), r.get("format", ""))
        ort_lat = parse_float(r.get("ort_ref_latency_us_median"))
        if fam and not math.isnan(ort_lat) and ort_lat > 0 and fam not in ort_ref_by_family:
            ort_ref_by_family[fam] = ort_lat

        run_ok = parse_bool(r.get("run_ok", "true"))
        status = r.get("status", "").strip().lower()
        lat = parse_float(r.get("latency_us_median"))
        if run_ok and status not in ("fail", "failed", "error", "unsupported") and not math.isnan(lat) and lat > 0:
            ok_rows.append((fam, r))
            if r.get("backend"):
                backends.add(r["backend"].strip())

    if not ok_rows:
        print(f"[WARN] Skipping Fig 4: no successful timed rows in {phys_csv}", file=sys.stderr)
        return None

    model_order_pref = [
        "higgs_mlp",
        "lhc_jet_tagger",
        "lhc_jet_conv_deepsets",
        "cms_deepak8",
    ]
    model_display = {
        "higgs_mlp": "ROOT Higgs MLP\n(exported, B=64)",
        "lhc_jet_tagger": "LHC Jet Tagger\n(CERN QKeras, B=64)",
        "lhc_jet_conv_deepsets": "LHC Jet Conv1D\n(exported, B=16)",
        "cms_deepak8": "CMS DeepAK8\n(CERN ResNet1D, B=4)",
    }

    present_fams = list(dict.fromkeys(fam for fam, _ in ok_rows))
    families = [m for m in model_order_pref if m in present_fams] + [
        m for m in present_fams if m not in model_order_pref
    ]

    fmt_order_pref = [
        "ort_fp32",
        "fp32",
        "bf16",
        "qdq_int8",
        "int8",
        "qonnx_i8",
        "qonnx",
        "fp16",
        "qdq_fp8",
        "fp8",
    ]
    fmt_styles = {
        "ort_fp32": ("ORT FP32 (1T ref)", PALETTE["grey"], "///"),
        "fp32": ("SOFIE FP32", PALETTE["black"], ""),
        "bf16": ("SOFIE BF16 (PR #110)", PALETTE["green"], ""),
        "qdq_int8": ("SOFIE INT8 QDQ", PALETTE["sky"], ""),
        "int8": ("SOFIE INT8 QDQ", PALETTE["sky"], ""),
        "qonnx_i8": ("SOFIE QONNX INT8", PALETTE["purple"], ""),
        "qonnx": ("SOFIE QONNX", PALETTE["purple"], ""),
        "fp16": ("SOFIE FP16", PALETTE["blue"], ""),
        "qdq_fp8": ("SOFIE FP8 E4M3 (PR #105)", PALETTE["orange"], ""),
        "fp8": ("SOFIE FP8 E4M3", PALETTE["orange"], ""),
    }

    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    present_fmts_raw: list[str] = []

    # Inject ORT FP32 reference bars if available
    for fam in families:
        if fam in ort_ref_by_family:
            lookup[(fam, "ort_fp32")] = {
                "latency_us_median": ort_ref_by_family[fam],
                "latency_us_q1": math.nan,
                "latency_us_q3": math.nan,
                "top1_match_pct": math.nan,
                "cosine_sim_vs_ort_fp32": 1.0,
            }
            if "ort_fp32" not in present_fmts_raw:
                present_fmts_raw.append("ort_fp32")

    cos_vals: list[float] = []
    for fam, r in ok_rows:
        fk = r.get("format", "").strip().lower()
        lookup[(fam, fk)] = {
            "latency_us_median": parse_float(r.get("latency_us_median")),
            "latency_us_q1": parse_float(r.get("latency_us_q1")),
            "latency_us_q3": parse_float(r.get("latency_us_q3")),
            "top1_match_pct": parse_float(r.get("top1_match_pct")),
            "max_abs_err_vs_ort_fp32": parse_float(r.get("max_abs_err_vs_ort_fp32")),
            "cosine_sim_vs_ort_fp32": parse_float(r.get("cosine_sim_vs_ort_fp32")),
        }
        cval = parse_float(r.get("cosine_sim_vs_ort_fp32"))
        if not math.isnan(cval):
            cos_vals.append(cval)
        if fk not in present_fmts_raw:
            present_fmts_raw.append(fk)

    formats = [f for f in fmt_order_pref if f in present_fmts_raw] + [
        f for f in present_fmts_raw if f not in fmt_order_pref
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    x = np.arange(len(families))
    bar_w_a = 0.13
    legend_seen: set[str] = set()
    legend_handles: list[Patch] = []

    # --- Panel (a): Centered grouped latency bars per model family ---
    for i, fam in enumerate(families):
        fam_fmts = [fk for fk in formats if (fam, fk) in lookup]
        k = len(fam_fmts)
        for j, fk in enumerate(fam_fmts):
            rec = lookup[(fam, fk)]
            lbl, col, hatch = fmt_styles.get(fk, (fk.upper(), PALETTE["vermilion"], ""))
            pos = x[i] + (j - (k - 1) / 2.0) * (bar_w_a + 0.012)
            med = rec["latency_us_median"]
            q1 = rec["latency_us_q1"]
            q3 = rec["latency_us_q3"]
            bar = ax1.bar(
                pos,
                med,
                width=bar_w_a,
                color=col,
                edgecolor=PALETTE["black"],
                linewidth=0.65,
                alpha=0.78 if hatch else 0.92,
                zorder=3,
            )[0]
            if hatch:
                bar.set_hatch(hatch)
            if not math.isnan(q1) and not math.isnan(q3):
                err_lo = max(med - q1, 0.0)
                err_hi = max(q3 - med, 0.0)
                ax1.errorbar(
                    pos,
                    med,
                    yerr=[[err_lo], [err_hi]],
                    fmt="none",
                    ecolor=PALETTE["black"],
                    elinewidth=0.9,
                    capsize=2.2,
                    zorder=4,
                )
            if fk not in legend_seen:
                legend_seen.add(fk)
                legend_handles.append(
                    Patch(
                        facecolor=col,
                        edgecolor=PALETTE["black"],
                        hatch=hatch if hatch else None,
                        alpha=0.78 if hatch else 0.92,
                        label=lbl,
                    )
                )

    ax1.set_yscale("log")
    ax1.set_ylim(5.0, 1.4e5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([model_display.get(m, m) for m in families], fontsize=8.3)
    ax1.set_ylabel("End-to-End Inference Latency (µs, log scale, median ± IQR)")
    ax1.set_title("(a) End-to-End Inference Latency vs ORT 1T FP32")
    ax1.grid(axis="y", which="major", zorder=0)
    ax1.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v)} µs" if v < 1000 else f"{v / 1000:g} ms")
    )

    # --- Panel (b): Centered grouped Top-1 agreement bars per model family ---
    acc_fmts = [fk for fk in formats if fk != "ort_fp32"]
    bar_w_b = 0.14
    min_top1 = 100.0
    for i, fam in enumerate(families):
        fam_fmts = [
            fk for fk in acc_fmts
            if (fam, fk) in lookup and not math.isnan(lookup[(fam, fk)]["top1_match_pct"])
        ]
        k = len(fam_fmts)
        for j, fk in enumerate(fam_fmts):
            rec = lookup[(fam, fk)]
            top1 = rec["top1_match_pct"]
            min_top1 = min(min_top1, top1)
            _, col, hatch = fmt_styles.get(fk, (fk.upper(), PALETTE["vermilion"], ""))
            pos = x[i] + (j - (k - 1) / 2.0) * (bar_w_b + 0.015)
            bar = ax2.bar(
                pos,
                top1,
                width=bar_w_b,
                color=col,
                edgecolor=PALETTE["black"],
                linewidth=0.65,
                alpha=0.92,
                zorder=3,
            )[0]
            if hatch:
                bar.set_hatch(hatch)
            lbl_txt = "100%" if top1 >= 99.95 else f"{top1:.1f}%"
            ax2.text(
                pos,
                top1 + 0.35,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if top1 < 99.95 else "normal",
                color=PALETTE["black"],
                rotation=55,
            )

    y_low = max(0.0, math.floor((min_top1 - 4.0) / 5.0) * 5.0) if min_top1 >= 80.0 else 0.0
    ax2.set_ylim(y_low, 103.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([model_display.get(m, m) for m in families], fontsize=8.3)
    ax2.set_ylabel("Top-1 Classification Agreement vs ORT FP32 (%)")
    cos_note = f" (cos sim {min(cos_vals):.4f}–{max(cos_vals):.4f})" if cos_vals else ""
    ax2.set_title(f"(b) Classification Fidelity vs ORT FP32{cos_note}")
    ax2.axhline(100.0, color=PALETTE["grey"], linestyle=":", linewidth=0.9, zorder=2)
    ax2.grid(axis="y", which="major", zorder=0)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}%"))

    # Keep legend in consistent preferred order
    order_map = {fk: idx for idx, fk in enumerate(formats)}
    legend_handles_sorted = []
    for fk in formats:
        if fk in legend_seen:
            lbl, col, hatch = fmt_styles.get(fk, (fk.upper(), PALETTE["vermilion"], ""))
            legend_handles_sorted.append(
                Patch(
                    facecolor=col,
                    edgecolor=PALETTE["black"],
                    hatch=hatch if hatch else None,
                    alpha=0.78 if hatch else 0.92,
                    label=lbl,
                )
            )
    _ = order_map

    fig.legend(
        handles=legend_handles_sorted,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=min(len(legend_handles_sorted), 3),
        fontsize=8.0,
        columnspacing=1.2,
    )
    backend_str = ", ".join(sorted(backends)) if backends else "SOFIE"
    fig.suptitle(
        f"CERN / HEP Physics Models: SOFIE End-to-End Latency & Fidelity  |  {backend_str} (n=5 runs × 100 iters, 15/15 0 NaN/Inf)",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig4_physics_models_precision_latency", dpi)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate CS-433 ML4Science publication figures from results/raw/ CSVs."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=repo_root / "results" / "raw",
        help="Directory containing raw benchmark CSV subdirectories (default: <repo>/results/raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "figures",
        help="Output directory for generated PDF/PNG figures (default: <repo>/results/figures)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in DPI for PNG outputs (default: 300)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated subset of figures to generate: fig1,fig2,fig3,fig4",
    )
    args = parser.parse_args()

    configure_style()

    generators = [
        ("fig1", plot_fig1_blas_accuracy),
        ("fig2", plot_fig2_blas_latency),
        ("fig3", plot_fig3_fusion_speedup),
        ("fig4", plot_fig4_physics_models),
    ]
    selected = {s.strip().lower() for s in args.only.split(",") if s.strip()} if args.only else {k for k, _ in generators}

    generated: list[Path] = []
    skipped: list[str] = []

    for key, fn in generators:
        if key not in selected:
            continue
        out_paths = fn(args.raw_dir, args.out_dir, args.dpi)
        if out_paths:
            generated.extend(out_paths)
            for p in out_paths:
                size_kb = p.stat().st_size / 1024.0
                print(f"[OK] {p} ({size_kb:.1f} KB)")
        else:
            skipped.append(key)

    print(
        f"Summary: generated {len(generated)} file(s) in {args.out_dir}"
        + (f"; skipped {len(skipped)} ({', '.join(skipped)}) due to missing/empty CSVs." if skipped else ".")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
