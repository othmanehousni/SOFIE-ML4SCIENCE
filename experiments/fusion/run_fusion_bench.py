#!/usr/bin/env python3
"""Reproducible Baseline-vs-Experimental SOFIE Operator Fusion Benchmark Runner.

Compares upstream baseline SOFIE (`quantize-v2` @ b1a428af6ef38dc912ff30fcdda9120f2100bfbf)
against experimental SOFIE (`external/SOFIE`) against the SAME `external/sofieBLAS` and
`external/alpaka` headers.

All builds, generated headers, weight blobs, and scaled ONNX models are placed in `--work-dir`
(default: `/tmp/swarm-sofie-fusion`), keeping the git repository clean.

Outputs written under `--out-dir` (default: `<repo>/results/raw/fusion`):
  - `fusion_timings.csv` (exact 20-column schema, 21 paired A/B & B/A runs per model)
  - `generated_diffs/<model>.diff.md` (kernel summary + unified `.hxx` diffs)
  - `summary.md` and `summary.json` (median + Q1/Q3 latencies, paired speedups, correctness)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
FUSION_DIR = Path(__file__).resolve().parent
EXP_SOFIE_SRC = REPO_ROOT / "external" / "SOFIE"
SOFIEBLAS_SRC = REPO_ROOT / "external" / "sofieBLAS"
ALPAKA_SRC = REPO_ROOT / "external" / "alpaka"
QUANT_FIXTURES_DIR = EXP_SOFIE_SRC / "test" / "input_models" / "quantized"

DEFAULT_BASELINE_COMMIT = "b1a428af6ef38dc912ff30fcdda9120f2100bfbf"
CSV_COLUMNS = [
    "run_id",
    "pair_id",
    "order",
    "model",
    "model_sha256",
    "input_sha256",
    "shape",
    "dtype",
    "variant",
    "seed",
    "warmups",
    "iterations",
    "latency_us",
    "correctness",
    "bit_exact",
    "max_abs_error",
    "relative_error",
    "fusion_observed",
    "backend",
    "transfers_included",
]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    onnx_rel: str  # filename inside QUANT_FIXTURES_DIR (unit) or work_dir/scaled_models (large)
    is_scaled: bool
    kind_macro: str
    in_dims: Tuple[int, ...]
    out_dims: Tuple[int, ...]
    shape_label: str
    dtype: str
    category: str
    expect_fusion: bool
    save_diff: bool


MODEL_SPECS: List[ModelSpec] = [
    # Priority 1: Quantized ReduceMean & MaxPool
    ModelSpec("QDQ_ReduceMean", "QDQ_ReduceMean.onnx", False, "KIND_QDQ_REDUCEMEAN",
              (4, 8), (4, 1), "4x8->4x1", "int8_qdq", "Priority 1 (Reduce)", True, True),
    ModelSpec("QDQ_ReduceMean_Large", "QDQ_ReduceMean_Large.onnx", True, "KIND_QDQ_REDUCEMEAN",
              (256, 256), (256, 1), "256x256->256x1", "int8_qdq", "Priority 1 (Reduce, scaled)", True, False),
    ModelSpec("QDQ_MaxPool", "QDQ_MaxPool.onnx", False, "KIND_QDQ_MAXPOOL",
              (2, 4, 4, 4), (2, 4, 2, 2), "2x4x4x4->2x4x2x2", "int8_qdq", "Priority 1 (Pool)", True, True),
    ModelSpec("QDQ_MaxPool_Large", "QDQ_MaxPool_Large.onnx", True, "KIND_QDQ_MAXPOOL",
              (4, 16, 32, 32), (4, 16, 16, 16), "4x16x32x32->4x16x16x16", "int8_qdq", "Priority 1 (Pool, scaled)", True, False),
    # Priority 2: FP16 ReduceL2 & QDQ GlobalAvgPool
    ModelSpec("FP16_ReduceL2", "FP16_ReduceL2.onnx", False, "KIND_FP16_REDUCEL2",
              (4, 8), (4, 1), "4x8->4x1", "fp16", "Priority 2 (Reduce)", True, True),
    ModelSpec("FP16_ReduceL2_Large", "FP16_ReduceL2_Large.onnx", True, "KIND_FP16_REDUCEL2",
              (256, 256), (256, 1), "256x256->256x1", "fp16", "Priority 2 (Reduce, scaled)", True, False),
    ModelSpec("QDQ_GlobalAvgPool", "QDQ_GlobalAvgPool.onnx", False, "KIND_QDQ_GLOBALAVGPOOL",
              (2, 4, 2, 2), (2, 4, 1, 1), "2x4x2x2->2x4x1x1", "int8_qdq", "Priority 2 (Pool)", True, True),
    ModelSpec("QDQ_GlobalAvgPool_Large", "QDQ_GlobalAvgPool_Large.onnx", True, "KIND_QDQ_GLOBALAVGPOOL",
              (8, 32, 16, 16), (8, 32, 1, 1), "8x32x16x16->8x32x1x1", "int8_qdq", "Priority 2 (Pool, scaled)", True, False),
    # Priority 3: DenseLinear fused activations (LeakyRelu, Sigmoid)
    ModelSpec("ONNX_QDQ_QuantMatMul_LeakyRelu", "ONNX_QDQ_QuantMatMul_LeakyRelu.onnx", False, "KIND_QDQ_MATMUL_LEAKYRELU",
              (256, 64), (256, 64), "256x64x64", "int8_qdq", "Priority 3 (Dense epilogue)", True, True),
    ModelSpec("ONNX_QDQ_QuantMatMul_LeakyRelu_Large", "ONNX_QDQ_QuantMatMul_LeakyRelu_Large.onnx", True, "KIND_QDQ_MATMUL_LEAKYRELU",
              (512, 128), (512, 128), "512x128x128", "int8_qdq", "Priority 3 (Dense epilogue, scaled)", True, False),
    ModelSpec("ONNX_QDQ_QuantConv_Sigmoid", "ONNX_QDQ_QuantConv_Sigmoid.onnx", False, "KIND_QDQ_CONV_SIGMOID",
              (1, 64, 256), (1, 64, 256), "1x64x256", "int8_qdq", "Priority 3 (Conv epilogue)", True, True),
    ModelSpec("ONNX_QDQ_QuantConv_Sigmoid_Large", "ONNX_QDQ_QuantConv_Sigmoid_Large.onnx", True, "KIND_QDQ_CONV_SIGMOID",
              (2, 64, 512), (2, 64, 512), "2x64x512", "int8_qdq", "Priority 3 (Conv epilogue, scaled)", True, False),
    # Priority 4: FP8 EncodedGemm (matmulFp8Fp8 vs matmulFp8Fp32)
    ModelSpec("FP8_QDQ_EncodedGemm", "FP8_QDQ_EncodedGemm.onnx", False, "KIND_FP8_ENCODED_GEMM",
              (8, 16), (8, 16), "8x16x16", "fp8_e4m3", "Priority 4 (FP8 encoded GEMM)", True, True),
    ModelSpec("FP8_QDQ_EncodedGemm_Large", "FP8_QDQ_EncodedGemm_Large.onnx", True, "KIND_FP8_ENCODED_GEMM",
              (64, 64), (64, 64), "64x64x64", "fp8_e4m3", "Priority 4 (FP8 encoded GEMM, scaled)", True, False),
    # Negative controls: MUST NOT fuse!
    ModelSpec("FP8_QDQ_EncodedGemmOddScale", "FP8_QDQ_EncodedGemmOddScale.onnx", False, "KIND_FP8_ENCODED_GEMM_ODDSCALE",
              (8, 16), (8, 16), "8x16x16", "fp8_e4m3", "Negative control (odd scale)", False, True),
    ModelSpec("FP8_QDQ_EncodedGemmOddScale_Large", "FP8_QDQ_EncodedGemmOddScale_Large.onnx", True, "KIND_FP8_ENCODED_GEMM_ODDSCALE",
              (64, 64), (64, 64), "64x64x64", "fp8_e4m3", "Negative control (odd scale, scaled)", False, False),
    ModelSpec("FP8_QDQ_EncodedGemmFloatBias", "FP8_QDQ_EncodedGemmFloatBias.onnx", False, "KIND_FP8_ENCODED_GEMM_FLOATBIAS",
              (8, 16), (8, 16), "8x16x16", "fp8_e4m3", "Negative control (float bias)", False, True),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_first_existing(candidates: Sequence[Optional[str]]) -> Optional[Path]:
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.exists():
            return p
    return None


def detect_toolchain() -> Dict[str, str]:
    parent_deps = REPO_ROOT.parent / "build-deps" / "local"
    conda_prefix = os.environ.get("CONDA_PREFIX") or str(Path(sys.executable).resolve().parents[1])

    cmake_bin = find_first_existing([
        os.environ.get("CMAKE"),
        os.environ.get("CMAKE_BIN"),
        str(parent_deps / "usr" / "bin" / "cmake"),
        shutil.which("cmake"),
    ])
    openblas_lib = find_first_existing([
        os.environ.get("OPENBLAS_LIB"),
        str(parent_deps / "usr" / "lib" / "x86_64-linux-gnu" / "openblas-pthread" / "libopenblas.so"),
        "/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so",
        "/usr/lib/x86_64-linux-gnu/libopenblas.so",
        str(Path(conda_prefix) / "lib" / "libopenblas.so"),
    ])
    openblas_inc = find_first_existing([
        os.environ.get("OPENBLAS_INC"),
        str(parent_deps / "usr" / "include" / "x86_64-linux-gnu" / "openblas-pthread"),
        "/usr/include/x86_64-linux-gnu/openblas-pthread",
        "/usr/include/openblas",
        "/usr/include",
    ])
    cmake_prefix = find_first_existing([
        os.environ.get("CMAKE_PREFIX_PATH"),
        conda_prefix,
        "/usr",
    ])

    ld_paths: List[str] = []
    for p in [
        parent_deps / "usr" / "lib" / "x86_64-linux-gnu",
        parent_deps / "usr" / "lib" / "x86_64-linux-gnu" / "openblas-pthread",
        Path(conda_prefix) / "lib",
    ]:
        if p.exists():
            ld_paths.append(str(p))
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_paths.append(os.environ["LD_LIBRARY_PATH"])

    return {
        "cmake": str(cmake_bin) if cmake_bin else "cmake",
        "openblas_lib": str(openblas_lib) if openblas_lib else "",
        "openblas_inc": str(openblas_inc) if openblas_inc else "",
        "prefix": str(cmake_prefix) if cmake_prefix else "",
        "ld_library_path": ":".join(ld_paths),
        "cxx": os.environ.get("CXX", "c++"),
    }


def run_cmd(cmd: Sequence[str], env: Dict[str, str], cwd: Optional[Path] = None, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        env=env,
        cwd=str(cwd) if cwd else None,
        check=True,
        text=True,
        capture_output=capture,
    )


def ensure_baseline_src(work_dir: Path, baseline_src_arg: Optional[str], baseline_commit: str, env: Dict[str, str]) -> Path:
    if baseline_src_arg:
        p = Path(baseline_src_arg)
        if not p.exists():
            raise FileNotFoundError(f"Specified --baseline-src does not exist: {p}")
        return p

    env_src = os.environ.get("SOFIE_BASELINE_SRC")
    if env_src and Path(env_src).exists():
        return Path(env_src)

    if baseline_commit != DEFAULT_BASELINE_COMMIT:
        raise ValueError("For a custom revision, supply --baseline-src")
    archive = FUSION_DIR / "baseline-b1a428a.tar.gz"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "682b7e8ca1dfffaec5404ca5df7bf05e6c0173ab9d1012094c000319442c6fd3":
        raise RuntimeError("Unexpected SOFIE baseline archive checksum")
    dst = work_dir / "baseline-b1a428a"
    dst.mkdir(parents=True, exist_ok=True)
    run_cmd(["tar", "-xzf", str(archive), "-C", str(dst)], env)
    return dst


def ensure_sofie_build(src_dir: Path, build_dir: Path, tc: Dict[str, str], env: Dict[str, str],
                       enable_alpaka_cpu: bool, rebuild: bool) -> None:
    lib_parsers = build_dir / "parsers" / "libSOFIE_parsers.so"
    lib_quant = build_dir / "core" / "libSOFIE_quantization.so"
    if not rebuild and lib_parsers.exists() and lib_quant.exists():
        return

    print(f"[INFO] Configuring & building SOFIE: {src_dir} -> {build_dir}")
    cfg_cmd = [
        tc["cmake"],
        "-S", str(src_dir),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSOFIE_WITH_ROOT=OFF",
        "-DSOFIE_WITH_QUANTIZATION=ON",
        "-Dtesting=OFF",
        f"-DFETCHCONTENT_SOURCE_DIR_SOFIEBLAS:PATH={SOFIEBLAS_SRC}",
    ]
    if tc["prefix"]:
        cfg_cmd.append(f"-DCMAKE_PREFIX_PATH={tc['prefix']}")
    if tc["openblas_lib"]:
        cfg_cmd.append(f"-DBLAS_LIBRARIES={tc['openblas_lib']}")
    if enable_alpaka_cpu:
        cfg_cmd.extend(["-DENABLE_ALPAKA_TESTS=ON", "-DALPAKA_BACKEND=cpu"])
        if tc["openblas_inc"]:
            cfg_cmd.append(f"-DSOFIE_CBLAS_INCLUDE_DIR={tc['openblas_inc']}")
    else:
        cfg_cmd.append("-DENABLE_ALPAKA_TESTS=OFF")

    run_cmd(cfg_cmd, env=env)
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", str(min(os.cpu_count() or 4, 4)))
    run_cmd([tc["cmake"], "--build", str(build_dir), f"-j{jobs}"], env=env)


def compile_helper_tools(baseline_src: Path, base_build: Path, exp_build: Path, work_dir: Path,
                         tc: Dict[str, str], env: Dict[str, str], rebuild: bool = False) -> Tuple[Path, Path, Path]:
    bin_dir = work_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    emit_base = bin_dir / "emit_baseline"
    emit_exp = bin_dir / "emit_experimental"
    make_scaled = bin_dir / "make_scaled_models"

    if not rebuild and emit_base.exists() and emit_exp.exists() and make_scaled.exists():
        return emit_base, emit_exp, make_scaled

    def build_emitter(src_dir: Path, build_dir: Path, out_bin: Path) -> None:
        cmd = [
            tc["cxx"], "-std=c++20", "-O2",
            f"-I{src_dir / 'utils'}",
            f"-I{src_dir / 'core' / 'inc'}",
            f"-I{src_dir / 'parsers' / 'inc'}",
        ]
        if tc["prefix"]:
            cmd.append(f"-I{Path(tc['prefix']) / 'include'}")
        cmd.extend([
            str(FUSION_DIR / "emit_model.cpp"),
            f"-L{build_dir / 'parsers'}",
            f"-L{build_dir / 'core'}",
        ])
        rpaths = [str(build_dir / "parsers"), str(build_dir / "core")]
        if tc["prefix"]:
            lib_dir = str(Path(tc["prefix"]) / "lib")
            cmd.append(f"-L{lib_dir}")
            rpaths.append(lib_dir)
        cmd.extend([
            f"-Wl,-rpath,{':'.join(rpaths)}",
            "-Wl,--no-as-needed", "-lSOFIE_quantization", "-Wl,--as-needed",
            "-lSOFIE_parsers", "-lSOFIE_core", "-lprotobuf",
            "-o", str(out_bin),
        ])
        run_cmd(cmd, env=env)

    build_emitter(baseline_src, base_build, emit_base)
    build_emitter(EXP_SOFIE_SRC, exp_build, emit_exp)

    # Build make_scaled_models linked against SOFIE_parsers (which already embeds onnx_proto3.pb.o) + protobuf
    cmd_scaled = [
        tc["cxx"], "-std=c++20", "-O2",
        f"-I{exp_build / 'parsers'}",
    ]
    if tc["prefix"]:
        cmd_scaled.append(f"-I{Path(tc['prefix']) / 'include'}")
    cmd_scaled.extend([
        str(FUSION_DIR / "make_scaled_models.cpp"),
        f"-L{exp_build / 'parsers'}",
        f"-L{exp_build / 'core'}",
    ])
    rpaths_scaled = [str(exp_build / "parsers"), str(exp_build / "core")]
    if tc["prefix"]:
        lib_dir = str(Path(tc["prefix"]) / "lib")
        cmd_scaled.append(f"-L{lib_dir}")
        rpaths_scaled.append(lib_dir)
    cmd_scaled.extend([
        f"-Wl,-rpath,{':'.join(rpaths_scaled)}",
        "-lSOFIE_parsers", "-lSOFIE_core", "-lprotobuf",
        "-o", str(make_scaled),
    ])
    run_cmd(cmd_scaled, env=env)
    return emit_base, emit_exp, make_scaled


def analyze_generated_header(hxx_text: str) -> Dict[str, object]:
    kernels = re.findall(r"\bstruct\s+([A-Za-z0-9_]*Kernel[A-Za-z0-9_]*)\b", hxx_text)
    wf_match = re.search(r"//\s*SOFIE quantization workflow:.*", hxx_text)
    return {
        "kernels": kernels,
        "kernel_count": len(kernels),
        "fused_eltwise_kernels": [k for k in kernels if k.startswith("FusedEltwiseKernel_")],
        "quant_encode_kernels": [k for k in kernels if k.startswith("QuantEncodeKernel_")],
        "quant_decode_kernels": [k for k in kernels if k.startswith("QuantDecodeKernel_")],
        "dense_epilogue_kernels": [k for k in kernels if "DenseEpilogueKernel" in k or "ConvEpilogueKernel" in k],
        "matmul_fp8_fp8_calls": len(re.findall(r"\bblas\.matmulFp8Fp8\s*\(", hxx_text)),
        "matmul_fp8_fp32_calls": len(re.findall(r"\bblas\.matmulFp8Fp32\s*\(", hxx_text)),
        "workflow_comment": wf_match.group(0) if wf_match else "",
    }


def detect_fusion(spec: ModelSpec, base_info: Dict[str, object], exp_info: Dict[str, object], exp_text: str) -> Tuple[bool, str]:
    if spec.kind_macro in ("KIND_QDQ_REDUCEMEAN", "KIND_QDQ_MAXPOOL", "KIND_FP16_REDUCEL2", "KIND_QDQ_GLOBALAVGPOOL"):
        base_fe = len(base_info["fused_eltwise_kernels"])  # type: ignore[arg-type]
        exp_fe = len(exp_info["fused_eltwise_kernels"])    # type: ignore[arg-type]
        has_inline_decode = ("QuantCodec::Decode" in exp_text)
        has_inline_encode = ("QuantCodec::Encode" in exp_text)
        fused = (base_fe > 0 and exp_fe == 0 and has_inline_decode and has_inline_encode
                 and exp_info["kernel_count"] < base_info["kernel_count"])  # type: ignore[operator]
        reason = (f"baseline kernels={base_info['kernel_count']} (FusedEltwise={base_fe}) -> "
                  f"experimental kernels={exp_info['kernel_count']} (FusedEltwise={exp_fe}, inline QuantCodec decode+encode)")
        return fused, reason

    if spec.kind_macro in ("KIND_QDQ_MATMUL_LEAKYRELU", "KIND_QDQ_CONV_SIGMOID"):
        base_fe = len(base_info["fused_eltwise_kernels"])  # type: ignore[arg-type]
        exp_fe = len(exp_info["fused_eltwise_kernels"])    # type: ignore[arg-type]
        fused = (base_fe > 0 and exp_fe == 0 and exp_info["kernel_count"] < base_info["kernel_count"])  # type: ignore[operator]
        reason = (f"baseline kernels={base_info['kernel_count']} (FusedEltwise={base_fe}) -> "
                  f"experimental kernels={exp_info['kernel_count']} (FusedEltwise={exp_fe}, activation absorbed into epilogue)")
        return fused, reason

    if spec.kind_macro in ("KIND_FP8_ENCODED_GEMM", "KIND_FP8_ENCODED_GEMM_ODDSCALE", "KIND_FP8_ENCODED_GEMM_FLOATBIAS"):
        base_fp8 = int(base_info["matmul_fp8_fp8_calls"])  # type: ignore[arg-type]
        exp_fp8 = int(exp_info["matmul_fp8_fp8_calls"])    # type: ignore[arg-type]
        base_ep = len(base_info["dense_epilogue_kernels"])  # type: ignore[arg-type]
        exp_ep = len(exp_info["dense_epilogue_kernels"])    # type: ignore[arg-type]
        fused = (base_fp8 == 0 and exp_fp8 > 0 and exp_ep < base_ep)
        reason = (f"baseline matmulFp8Fp8={base_fp8}, matmulFp8Fp32={base_info['matmul_fp8_fp32_calls']}, "
                  f"epilogues={base_ep} -> experimental matmulFp8Fp8={exp_fp8}, "
                  f"matmulFp8Fp32={exp_info['matmul_fp8_fp32_calls']}, epilogues={exp_ep}")
        return fused, reason

    return False, "unknown model kind"


def save_generated_diff(spec: ModelSpec, onnx_sha: str, base_hxx: Path, exp_hxx: Path,
                        base_info: Dict[str, object], exp_info: Dict[str, object],
                        fusion_observed: bool, fusion_reason: str, diffs_dir: Path) -> None:
    diffs_dir.mkdir(parents=True, exist_ok=True)
    base_lines = base_hxx.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    exp_lines = exp_hxx.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)

    # Normalize temporary absolute paths inside the diff for clean, portable excerpts
    def norm(lines: List[str]) -> List[str]:
        return [re.sub(r'"[^"]*/([^/"]+\.dat)"', r'"\1"', ln) for ln in lines]

    udiff = list(difflib.unified_diff(
        norm(base_lines), norm(exp_lines),
        fromfile=f"baseline/{spec.name}.hxx",
        tofile=f"experimental/{spec.name}.hxx",
        n=2,
    ))
    max_diff_lines = 220
    truncated = len(udiff) > max_diff_lines
    udiff_excerpt = "".join(udiff[:max_diff_lines])

    md = [
        f"# Generated Header Diff: `{spec.name}`",
        "",
        f"- **ONNX SHA-256:** `{onnx_sha}`",
        f"- **Category:** {spec.category}",
        f"- **Shape / Dtype:** `{spec.shape_label}` / `{spec.dtype}`",
        f"- **Fusion Observed:** `{str(fusion_observed).lower()}` (expected: `{str(spec.expect_fusion).lower()}`)",
        f"- **Evidence:** {fusion_reason}",
        f"- **Baseline workflow:** `{base_info['workflow_comment']}`",
        f"- **Experimental workflow:** `{exp_info['workflow_comment']}`",
        f"- **Baseline kernels ({base_info['kernel_count']}):** `{', '.join(base_info['kernels'])}`",  # type: ignore[arg-type]
        f"- **Experimental kernels ({exp_info['kernel_count']}):** `{', '.join(exp_info['kernels'])}`",  # type: ignore[arg-type]
        f"- **Baseline FP8 GEMMs:** `matmulFp8Fp8={base_info['matmul_fp8_fp8_calls']}`, `matmulFp8Fp32={base_info['matmul_fp8_fp32_calls']}`",
        f"- **Experimental FP8 GEMMs:** `matmulFp8Fp8={exp_info['matmul_fp8_fp8_calls']}`, `matmulFp8Fp32={exp_info['matmul_fp8_fp32_calls']}`",
        "",
        "## Unified Diff (`baseline` vs `experimental`)",
        "",
        "```diff",
        udiff_excerpt.rstrip("\n"),
        "```",
    ]
    if truncated:
        md.append(f"\n*(Diff truncated to first {max_diff_lines} of {len(udiff)} lines.)*\n")
    (diffs_dir / f"{spec.name}.diff.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def prepare_compilable_headers(spec: ModelSpec, base_hxx: Path, exp_hxx: Path, out_dir: Path,
                               backend: str) -> Tuple[Path, Path, str, str]:
    """Create temporary compilation copies in `out_dir` with distinct namespaces/guards.

    On `cpu` backend (`alpaka::AccCpuSerial`), applies ONLY the exact minimal Alpaka-CPU
    compatibility shim (`sofie_workdiv` blockSz=1, `QueueProperty=Blocking`, and `blockSize=1u`
    in `ReduceKernel`) to the baseline temporary copy so both baseline and experimental execute
    on the exact same `AccCpuSerial` queue/workdiv semantics with zero runtime confound.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_txt = base_hxx.read_text(encoding="utf-8")
    exp_txt = exp_hxx.read_text(encoding="utf-8")

    m_ns = re.search(r"namespace\s+(SOFIE_[A-Za-z0-9_]+)\s*\{", exp_txt)
    if not m_ns:
        raise RuntimeError(f"Could not locate namespace SOFIE_* in {exp_hxx}")
    orig_ns = m_ns.group(1)
    base_ns = f"SOFIE_BASE_{spec.name}"
    exp_ns = f"SOFIE_EXP_{spec.name}"

    def rename_guard_and_ns(txt: str, new_ns: str, tag: str) -> str:
        txt = re.sub(r"(#ifndef\s+SOFIE_)([A-Za-z0-9_]+_HXX)", rf"\1{tag}_\2", txt, count=1)
        txt = re.sub(r"(#define\s+SOFIE_)([A-Za-z0-9_]+_HXX)", rf"\1{tag}_\2", txt, count=1)
        txt = txt.replace(f"namespace {orig_ns}{{", f"namespace {new_ns}{{", 1)
        txt = txt.replace(f"namespace {orig_ns} {{", f"namespace {new_ns} {{", 1)
        return txt

    exp_wrapped = rename_guard_and_ns(exp_txt, exp_ns, "EXP")
    base_wrapped = rename_guard_and_ns(base_txt, base_ns, "BASE")

    if backend == "cpu":
        # Minimal AccCpuSerial compatibility shim matching experimental's AccCpuSerial runtime:
        # 1) Use Blocking queue + blockSz=1 sofie_workdiv member on AccCpuSerial.
        shim_queue = (
            "template<typename TDim, typename TIdx>\n"
            "static alpaka::WorkDivMembers<TDim, TIdx> sofie_workdiv(\n"
            "    alpaka::Vec<TDim, TIdx> const& numElems,\n"
            "    TIdx blockSz = sofie_is_serial_acc<Acc> ? TIdx{1} : TIdx{256})\n"
            "{\n"
            "    return ::sofie_workdiv<Acc>(numElems, blockSz);\n"
            "}\n\n"
            "using QueueProperty = std::conditional_t<sofie_is_serial_acc<Acc>, alpaka::Blocking, alpaka::NonBlocking>;"
        )
        if "using QueueProperty = alpaka::NonBlocking;" not in base_wrapped:
            raise RuntimeError(f"Expected QueueProperty in baseline header {base_hxx}")
        base_wrapped = base_wrapped.replace("using QueueProperty = alpaka::NonBlocking;", shim_queue, 1)

        # 2) In ReduceKernel (if present): replace hardcoded 256u block reduction with blockSize=1u on AccCpuSerial.
        if "auto& shmem = alpaka::declareSharedVar<T[256], __COUNTER__>(acc);" in base_wrapped:
            base_wrapped = base_wrapped.replace(
                "auto& shmem = alpaka::declareSharedVar<T[256], __COUNTER__>(acc);",
                "constexpr std::size_t blockSize = sofie_is_serial_acc<TAcc> ? 1u : 256u;\n"
                "         auto& shmem = alpaka::declareSharedVar<T[blockSize], __COUNTER__>(acc);",
            )
            base_wrapped = base_wrapped.replace(
                "for (std::size_t r = thread_id; r < reducedLength; r += 256u)",
                "for (std::size_t r = thread_id; r < reducedLength; r += blockSize)",
            )
            base_wrapped = base_wrapped.replace(
                "for (std::size_t s = 128u; s > 0u; s >>= 1u)",
                "for (std::size_t s = blockSize / 2u; s > 0u; s >>= 1u)",
            )
            base_wrapped = re.sub(
                r"(alpaka::WorkDivMembers<Dim, Idx>\s+workDiv_[A-Za-z0-9_]+\(\s*Vec::all\(Idx\{\d+u\}\),\s*)Vec::all\(Idx\{256u\}\),(\s*Vec::all\(Idx\{1u\}\)\);)",
                r"\1Vec::all(Idx{sofie_is_serial_acc<Acc> ? 1u : 256u}),\2",
                base_wrapped,
            )

    base_out = out_dir / f"{spec.name}_base.hxx"
    exp_out = out_dir / f"{spec.name}_exp.hxx"
    base_out.write_text(base_wrapped, encoding="utf-8")
    exp_out.write_text(exp_wrapped, encoding="utf-8")
    return base_out, exp_out, base_ns, exp_ns


def compile_bench_driver(spec: ModelSpec, base_hdr: Path, exp_hdr: Path, base_ns: str, exp_ns: str,
                         out_bin: Path, backend: str, tc: Dict[str, str], env: Dict[str, str]) -> None:
    if backend == "cpu":
        cmd = [
            tc["cxx"], "-std=c++20", "-O3", "-fPIC", "-pthread",
            "-DALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED",
            "-DALPAKA_HAS_STD_ATOMIC_REF",
            "-DSOFIEBLAS_USE_OPENBLAS",
            f'-DBASE_HEADER="{base_hdr}"',
            f'-DEXP_HEADER="{exp_hdr}"',
            f"-DBASE_NS={base_ns}",
            f"-DEXP_NS={exp_ns}",
            f"-DMODEL_KIND={spec.kind_macro}",
            f"-I{EXP_SOFIE_SRC / 'core' / 'inc'}",
            f"-I{EXP_SOFIE_SRC / 'utils'}",
            f"-I{ALPAKA_SRC / 'include'}",
            f"-I{SOFIEBLAS_SRC / 'include'}",
            f"-I{base_hdr.parent}",
        ]
        if tc["openblas_inc"]:
            cmd.append(f"-I{tc['openblas_inc']}")
        cmd.append(str(FUSION_DIR / "bench_driver.cpp"))
        if tc["openblas_lib"]:
            lib_dir = str(Path(tc["openblas_lib"]).parent)
            cmd.extend([tc["openblas_lib"], f"-Wl,-rpath,{lib_dir}"])
        else:
            cmd.append("-lopenblas")
        cmd.extend(["-o", str(out_bin)])
        run_cmd(cmd, env=env)
    elif backend == "cuda":
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("CUDA backend requested, but `nvcc` was not found in PATH.")
        cmd = [
            nvcc, "-std=c++20", "-O3", "-DNDEBUG", "-arch=native", "--extended-lambda", "--expt-relaxed-constexpr",
            "-DALPAKA_ACC_GPU_CUDA_ENABLED",
            "-DALPAKA_HAS_STD_ATOMIC_REF",
            f'-DBASE_HEADER="{base_hdr}"',
            f'-DEXP_HEADER="{exp_hdr}"',
            f"-DBASE_NS={base_ns}",
            f"-DEXP_NS={exp_ns}",
            f"-DMODEL_KIND={spec.kind_macro}",
            f"-I{EXP_SOFIE_SRC / 'core' / 'inc'}",
            f"-I{EXP_SOFIE_SRC / 'utils'}",
            f"-I{ALPAKA_SRC / 'include'}",
            f"-I{SOFIEBLAS_SRC / 'include'}",
            f"-I{base_hdr.parent}",
            "-x", "cu", str(FUSION_DIR / "bench_driver.cpp"),
            "-lcublas", "-lcublasLt", "-lcudart",
            "-o", str(out_bin),
        ]
        run_cmd(cmd, env=env)
    else:
        raise ValueError(f"Unsupported backend: {backend}")


def quartiles(values: Sequence[float]) -> Tuple[float, float, float]:
    s = sorted(values)
    n = len(s)
    med = statistics.median(s)
    if n < 4:
        return s[0], med, s[-1]
    qs = statistics.quantiles(s, n=4, method="inclusive")
    return qs[0], med, qs[2]


def write_summary(csv_path: Path, out_dir: Path, backend: str, args: argparse.Namespace,
                  meta_by_model: Dict[str, Dict[str, object]]) -> None:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    by_model: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)

    summary_entries: List[Dict[str, object]] = []
    for spec in MODEL_SPECS:
        if spec.name not in by_model:
            continue
        mrows = by_model[spec.name]
        base_by_pair = {int(r["pair_id"]): float(r["latency_us"]) for r in mrows if r["variant"] == "baseline"}
        exp_by_pair = {int(r["pair_id"]): float(r["latency_us"]) for r in mrows if r["variant"] == "experimental"}
        pairs = sorted(base_by_pair)
        if (len(mrows) != 2 * args.pairs or len(pairs) != args.pairs
                or base_by_pair.keys() != exp_by_pair.keys()
                or any(r["correctness"] != "PASS" or not float(r["latency_us"]) > 0 for r in mrows)):
            raise ValueError(f"Invalid or incomplete timing pairs for {spec.name}")
        base_lats = [base_by_pair[p] for p in pairs]
        exp_lats = [exp_by_pair[p] for p in pairs]
        speedups = [base_by_pair[p] / exp_by_pair[p] for p in pairs]

        bq1, bmed, bq3 = quartiles(base_lats)
        eq1, emed, eq3 = quartiles(exp_lats)
        sq1, smed, sq3 = quartiles(speedups)

        exp_rows = [r for r in mrows if r["variant"] == "experimental"]
        base_rows = [r for r in mrows if r["variant"] == "baseline"]
        all_pass = all(r["correctness"] == "PASS" for r in mrows)
        exp_bit_exact = all(r["bit_exact"] == "true" for r in exp_rows)
        max_abs = max(float(r["max_abs_error"]) for r in mrows)
        rel_err = max(float(r["relative_error"]) for r in mrows)
        fusion_obs = exp_rows[0]["fusion_observed"] == "true"
        meta = meta_by_model.get(spec.name, {})

        summary_entries.append({
            "model": spec.name,
            "category": spec.category,
            "shape": spec.shape_label,
            "dtype": spec.dtype,
            "is_scaled": spec.is_scaled,
            "pairs": len(pairs),
            "fusion_observed": fusion_obs,
            "expect_fusion": spec.expect_fusion,
            "correctness": "PASS" if all_pass else "FAIL",
            "bit_exact": exp_bit_exact,
            "max_abs_error": max_abs,
            "relative_error": rel_err,
            "baseline_us_q1": bq1,
            "baseline_us_median": bmed,
            "baseline_us_q3": bq3,
            "experimental_us_q1": eq1,
            "experimental_us_median": emed,
            "experimental_us_q3": eq3,
            "speedup_q1": sq1,
            "speedup_median": smed,
            "speedup_q3": sq3,
            "baseline_kernels": meta.get("base_kernels", 0),
            "experimental_kernels": meta.get("exp_kernels", 0),
            "model_sha256": exp_rows[0]["model_sha256"],
            "input_sha256": exp_rows[0]["input_sha256"],
        })

    (out_dir / "summary.json").write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": "alpaka_cuda" if backend == "cuda" else "alpaka_cpu_serial",
        "baseline_commit": args.baseline_commit,
        "seed": args.seed,
        "pairs": args.pairs,
        "warmups": args.warmups,
        "iterations": args.iterations,
        "models": summary_entries,
    }, indent=2) + "\n", encoding="utf-8")

    md = [
        "# SOFIE Baseline vs Experimental Operator Fusion Benchmark Summary",
        "",
        f"- **Baseline SOFIE:** `upstream/quantize-v2` @ `{args.baseline_commit}`",
        "- **Experimental SOFIE:** `external/SOFIE` (fused Pool, Reduce, DenseLinear epilogues, FP8 `matmulFp8Fp8`)",
        "- **Shared BLAS & Backend:** `external/sofieBLAS` + `external/alpaka` (`" + ("alpaka_cuda" if backend == "cuda" else "alpaka_cpu_serial") + "`)",
        f"- **Protocol:** {args.pairs} paired A/B & B/A runs (alternating order per pair), {args.warmups} warmups, {args.iterations} timed iterations/variant, seed `{args.seed}`, `transfers_included=false`",
        "- Output checks run once per model before timing. CPU baseline headers use a blocking queue and a one-thread work division for Alpaka serial execution. GPU headers do not use these changes.",
        "",
        "## Results Table (Median [Q1, Q3])",
        "",
        "| Model | Shape | Dtype | Kernels (Base->Exp) | Fusion | Correctness | Baseline (us) | Experimental (us) | Paired Speedup (x) |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for e in summary_entries:
        corr_detail = "bit-exact" if e["bit_exact"] else f"max_err={e['max_abs_error']:.2e}"
        md.append(
            f"| `{e['model']}` | `{e['shape']}` | `{e['dtype']}` | "
            f"{e['baseline_kernels']} -> {e['experimental_kernels']} | "
            f"{'yes' if e['fusion_observed'] else 'no'} | "
            f"{e['correctness']} ({corr_detail}) | "
            f"{e['baseline_us_median']:.2f} [{e['baseline_us_q1']:.2f}, {e['baseline_us_q3']:.2f}] | "
            f"{e['experimental_us_median']:.2f} [{e['experimental_us_q1']:.2f}, {e['experimental_us_q3']:.2f}] | "
            f"**{e['speedup_median']:.2f}x** [{e['speedup_q1']:.2f}, {e['speedup_q3']:.2f}] |"
        )

    md.extend([
        "",
        "## Reproduction Command",
        "",
        "```bash",
        f"python3 experiments/fusion/run_fusion_bench.py --backend {backend} --pairs {args.pairs} --warmups {args.warmups} --iterations {args.iterations} --seed {args.seed}"
        + (" --models " + args.models if args.models else "")
        + (" --unit-only" if args.unit_only else ""),
        "```",
        "",
        "Quick single-model verification example:",
        "",
        "```bash",
        "python3 experiments/fusion/run_fusion_bench.py --models QDQ_ReduceMean,QDQ_MaxPool,FP8_QDQ_EncodedGemm,FP8_QDQ_EncodedGemmOddScale --pairs 5 --out-dir /tmp/sofie-smoke",
        "```",
    ])
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Baseline vs Experimental SOFIE fusion benchmarks.")
    parser.add_argument("--work-dir", default="/tmp/swarm-sofie-fusion", help="Out-of-repo build/scratch directory")
    parser.add_argument("--out-dir", help="Output directory for CSV/diffs/summary")
    parser.add_argument("--baseline-src", default=None, help="Path to baseline SOFIE source (commit b1a428a)")
    parser.add_argument("--baseline-commit", default=DEFAULT_BASELINE_COMMIT, help="Baseline git commit SHA")
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu", help="Alpaka execution backend")
    parser.add_argument("--cuda", action="store_true", help="Alias for --backend cuda")
    parser.add_argument("--pairs", type=int, default=21, help="Number of paired A/B & B/A runs (default: 21)")
    parser.add_argument("--warmups", type=int, default=10, help="Warmup iterations per variant (default: 10)")
    parser.add_argument("--iterations", type=int, default=100, help="Timed iterations per variant (default: 100)")
    parser.add_argument("--seed", type=int, default=433, help="Deterministic input seed (default: 433)")
    parser.add_argument("--models", default=None, help="Comma-separated subset of model names to run")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--emit-only", action="store_true", help="Generate both sets of headers for a separate GPU host")
    stages.add_argument("--from-generated", action="store_true", help="Use headers from --emit-only in the same work directory")
    parser.add_argument("--unit-only", action="store_true", help="Run only original unit fixtures (skip scaled large models)")
    parser.add_argument("--openblas-threads", type=int, default=1, help="OPENBLAS_NUM_THREADS on CPU backend (default: 1)")
    parser.add_argument("--rebuild", action="store_true", help="Force CMake rebuild of baseline and experimental SOFIE")
    args = parser.parse_args()

    backend = "cuda" if args.cuda else args.backend
    work_dir = Path(args.work_dir).resolve()
    default_dir = "fusion_cuda" if backend == "cuda" else "fusion"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else REPO_ROOT / "results" / "raw" / default_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    tc = detect_toolchain()
    env = os.environ.copy()
    if tc["ld_library_path"]:
        env["LD_LIBRARY_PATH"] = tc["ld_library_path"]
    if backend == "cpu":
        env["OPENBLAS_NUM_THREADS"] = str(args.openblas_threads)
        env["OMP_NUM_THREADS"] = str(args.openblas_threads)

    scaled_dir = work_dir / "scaled_models"
    if not args.from_generated:
        baseline_src = ensure_baseline_src(work_dir, args.baseline_src, args.baseline_commit, env)
        base_build = work_dir / "build-baseline"
        exp_build = work_dir / "build-experimental"
        ensure_sofie_build(baseline_src, base_build, tc, env, enable_alpaka_cpu=False, rebuild=args.rebuild)
        ensure_sofie_build(EXP_SOFIE_SRC, exp_build, tc, env, enable_alpaka_cpu=(backend == "cpu"), rebuild=args.rebuild)

        emit_base, emit_exp, make_scaled = compile_helper_tools(
            baseline_src, base_build, exp_build, work_dir, tc, env, rebuild=args.rebuild
        )

        scaled_dir.mkdir(parents=True, exist_ok=True)
        run_cmd([str(make_scaled), str(QUANT_FIXTURES_DIR), str(scaled_dir)], env=env)

    selected = MODEL_SPECS
    if args.unit_only:
        selected = [s for s in selected if not s.is_scaled]
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        selected = [s for s in selected if s.name in wanted]
        if not selected:
            raise SystemExit(f"No models matched --models={args.models}")

    gen_base_dir = work_dir / "gen" / "baseline"
    gen_exp_dir = work_dir / "gen" / "experimental"
    bench_hdr_dir = work_dir / "bench_hdrs"
    bench_bin_dir = work_dir / "bench_bins"
    diffs_dir = out_dir / "generated_diffs"
    for d in (gen_base_dir, gen_exp_dir, bench_hdr_dir, bench_bin_dir, diffs_dir):
        d.mkdir(parents=True, exist_ok=True)

    run_id = dt.datetime.now(dt.timezone.utc).strftime("fusion_%Y%m%dT%H%M%SZ")
    csv_path = out_dir / "fusion_timings.csv"
    if not args.emit_only:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(CSV_COLUMNS)

    meta_by_model: Dict[str, Dict[str, object]] = {}

    for spec in selected:
        onnx_path = (scaled_dir if spec.is_scaled else QUANT_FIXTURES_DIR) / spec.onnx_rel
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
        onnx_sha = sha256_file(onnx_path)

        base_hxx = gen_base_dir / f"{spec.name}.hxx"
        exp_hxx = gen_exp_dir / f"{spec.name}.hxx"
        base_dat = gen_base_dir / f"{spec.name}.dat"
        exp_dat = gen_exp_dir / f"{spec.name}.dat"

        print(f"\n=== [{spec.name}] ({spec.shape_label}, {spec.dtype}) ===")
        if not args.from_generated:
            run_cmd([str(emit_base), str(onnx_path), str(base_hxx)], env=env, capture=True)
            run_cmd([str(emit_exp), str(onnx_path), str(exp_hxx)], env=env, capture=True)

        base_txt = base_hxx.read_text(encoding="utf-8", errors="replace")
        exp_txt = exp_hxx.read_text(encoding="utf-8", errors="replace")
        base_info = analyze_generated_header(base_txt)
        exp_info = analyze_generated_header(exp_txt)
        fusion_obs, fusion_reason = detect_fusion(spec, base_info, exp_info, exp_txt)
        print(f"  [FUSION] observed={fusion_obs} (expected={spec.expect_fusion}): {fusion_reason}")

        if fusion_obs != spec.expect_fusion:
            raise RuntimeError(
                f"Fusion assertion FAILED for {spec.name}: observed={fusion_obs}, expected={spec.expect_fusion} ({fusion_reason})"
            )

        if spec.save_diff:
            save_generated_diff(spec, onnx_sha, base_hxx, exp_hxx, base_info, exp_info, fusion_obs, fusion_reason, diffs_dir)

        meta_by_model[spec.name] = {
            "base_kernels": base_info["kernel_count"],
            "exp_kernels": exp_info["kernel_count"],
        }

        if args.emit_only:
            continue
        base_hdr_w, exp_hdr_w, base_ns, exp_ns = prepare_compilable_headers(spec, base_hxx, exp_hxx, bench_hdr_dir, backend)
        drv_bin = bench_bin_dir / f"bench_{spec.name}_{backend}"
        compile_bench_driver(spec, base_hdr_w, exp_hdr_w, base_ns, exp_ns, drv_bin, backend, tc, env)

        run_cmd([
            str(drv_bin),
            "--run-id", run_id,
            "--model", spec.name,
            "--model-sha256", onnx_sha,
            "--shape", spec.shape_label,
            "--dtype", spec.dtype,
            "--base-dat", str(base_dat),
            "--exp-dat", str(exp_dat),
            "--fusion-base", "false",
            "--fusion-exp", "true" if fusion_obs else "false",
            "--pairs", str(args.pairs),
            "--warmups", str(args.warmups),
            "--iterations", str(args.iterations),
            "--seed", str(args.seed),
            "--in-dims", ",".join(str(d) for d in spec.in_dims),
            "--out-dims", ",".join(str(d) for d in spec.out_dims),
            "--csv-out", str(csv_path),
        ], env=env)

    if args.emit_only:
        return 0
    write_summary(csv_path, out_dir, backend, args, meta_by_model)
    print(f"\n[DONE] Wrote {csv_path}, {out_dir / 'summary.md'}, and diffs in {diffs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
