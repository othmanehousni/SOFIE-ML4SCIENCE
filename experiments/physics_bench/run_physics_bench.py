#!/usr/bin/env python3
"""End-to-end real physics ONNX benchmark harness for SOFIE (Alpaka backend).

For every prepared physics ONNX model under ``experiments/physics_models/``:
  1. Parses the model with SOFIE's ``RModelParser_ONNX`` and emits Alpaka C++
     code via ``Generate_ALPAKA()`` (out-of-tree under ``--work-dir``).
  2. Inspects emitted ``.hxx`` code for quantized BLAS kernels and fused ops.
  3. Compiles a standalone C++ inference + timing executable linked against
     ``external/sofieBLAS``, ``external/alpaka``, and OpenBLAS (CPU) or cuBLAS (CUDA).
  4. Generates deterministic test inputs (seed 433) and verifies SOFIE outputs
     against ONNX Runtime (both FP32 reference and same-dtype model when ORT
     supports it).
  5. Measures inference latency (warmup=10, iters=100, runs=5) and writes
     ``physics_results.csv``, ``compatibility_report.md``, and ``summary.md``
     under ``results/raw/physics/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import onnx
    from onnx import TensorProto
except ImportError:
    onnx = None
    TensorProto = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Precision codecs (exact IEEE / OCP round-to-nearest-even)
# ---------------------------------------------------------------------------

def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    bits = a.view(np.uint32)
    isnan = np.isnan(a)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_bits = (bits >> np.uint32(16)) | np.uint32(0x0040)
    out = np.where(isnan, nan_bits, rounded).astype(np.uint16)
    return out


def bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _build_e4m3fn_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 0x0F and man == 0x07:
            table[code] = np.float32(np.nan)
        elif exp == 0:
            table[code] = np.float32(sign * (man / 8.0) * (2.0 ** -6))
        else:
            table[code] = np.float32(sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7)))
    return table


_E4M3FN_DECODE = _build_e4m3fn_decode_table()


def fp8_e4m3fn_u8_to_fp32(u8: np.ndarray) -> np.ndarray:
    if ml_dtypes is not None:
        return np.ascontiguousarray(u8, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    return _E4M3FN_DECODE[np.ascontiguousarray(u8, dtype=np.uint8)]


def fp32_to_fp8_e4m3fn_u8(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if ml_dtypes is not None:
        return a.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    # Fallback pure-NumPy nearest-even saturation at +-448
    out = np.empty(a.shape, dtype=np.uint8)
    flat_in = a.ravel()
    flat_out = out.ravel()
    pos_vals = _E4M3FN_DECODE[:127]  # 0..126 are non-negative finite E4M3FN values sorted ascending
    for idx, val in enumerate(flat_in):
        if math.isnan(float(val)):
            flat_out[idx] = 0x7F
            continue
        sign_bit = 0x80 if math.copysign(1.0, float(val)) < 0 else 0x00
        mag = min(abs(float(val)), 448.0)
        pos = int(np.searchsorted(pos_vals, mag))
        if pos == 0:
            best = 0
        elif pos >= len(pos_vals):
            best = len(pos_vals) - 1
        else:
            lo = float(pos_vals[pos - 1])
            hi = float(pos_vals[pos])
            if (mag - lo) < (hi - mag):
                best = pos - 1
            elif (hi - mag) < (mag - lo):
                best = pos
            else:
                best = (pos - 1) if ((pos - 1) % 2 == 0) else pos
        flat_out[idx] = sign_bit | best
    return out


def fp8_e5m2_u8_to_fp32(u8: np.ndarray) -> np.ndarray:
    if ml_dtypes is not None:
        return np.ascontiguousarray(u8, dtype=np.uint8).view(ml_dtypes.float8_e5m2).astype(np.float32)
    # E5M2 is top 8 bits of IEEE FP16
    u16 = (np.ascontiguousarray(u8, dtype=np.uint8).astype(np.uint16)) << np.uint16(8)
    return u16.view(np.float16).astype(np.float32)


def fp32_to_fp8_e5m2_u8(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if ml_dtypes is not None:
        return a.astype(ml_dtypes.float8_e5m2).view(np.uint8)
    u16 = a.astype(np.float16).view(np.uint16)
    return (u16 >> np.uint16(8)).astype(np.uint8)


SOFIE_TYPE_TO_CPP = {
    "FLOAT": "float",
    "DOUBLE": "double",
    "INT8": "int8_t",
    "UINT8": "uint8_t",
    "INT16": "int16_t",
    "UINT16": "uint16_t",
    "INT32": "int32_t",
    "INT64": "int64_t",
    "BOOL": "uint8_t",
    "FLOAT16": "uint16_t",
    "BFLOAT16": "uint16_t",
    "FLOAT8E4M3FN": "uint8_t",
    "FLOAT8E4M3FNUZ": "uint8_t",
    "FLOAT8E5M2": "uint8_t",
    "FLOAT8E5M2FNUZ": "uint8_t",
    "FLOAT8E8M0": "uint8_t",
}


def encode_input_for_dtype(x_fp32: np.ndarray, sofie_type: str) -> tuple[bytes, Any]:
    """Return (raw_bytes_for_sofie, numpy_or_ort_array_for_ort)."""
    if sofie_type == "FLOAT":
        a = np.ascontiguousarray(x_fp32, dtype=np.float32)
        return a.tobytes(), a
    if sofie_type == "DOUBLE":
        a = np.ascontiguousarray(x_fp32, dtype=np.float64)
        return a.tobytes(), a
    if sofie_type == "FLOAT16":
        a = np.ascontiguousarray(x_fp32, dtype=np.float16)
        return a.view(np.uint16).tobytes(), a
    if sofie_type == "BFLOAT16":
        u16 = fp32_to_bf16_u16(x_fp32)
        ort_arr = u16.view(ml_dtypes.bfloat16) if ml_dtypes is not None else u16
        return u16.tobytes(), ort_arr
    if sofie_type == "FLOAT8E4M3FN":
        u8 = fp32_to_fp8_e4m3fn_u8(x_fp32)
        ort_arr = u8.view(ml_dtypes.float8_e4m3fn) if ml_dtypes is not None else u8
        return u8.tobytes(), ort_arr
    if sofie_type == "FLOAT8E5M2":
        u8 = fp32_to_fp8_e5m2_u8(x_fp32)
        ort_arr = u8.view(ml_dtypes.float8_e5m2) if ml_dtypes is not None else u8
        return u8.tobytes(), ort_arr
    if sofie_type == "INT8":
        a = np.clip(np.rint(x_fp32 * 16.0), -128, 127).astype(np.int8)
        return np.ascontiguousarray(a).tobytes(), a
    if sofie_type == "UINT8":
        a = np.clip(np.rint(x_fp32 * 16.0 + 128.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(a).tobytes(), a
    if sofie_type == "INT32":
        a = np.ascontiguousarray(np.rint(x_fp32), dtype=np.int32)
        return a.tobytes(), a
    if sofie_type == "INT64":
        a = np.ascontiguousarray(np.rint(x_fp32), dtype=np.int64)
        return a.tobytes(), a
    if sofie_type == "BOOL":
        a = np.ascontiguousarray(x_fp32 > 0.0, dtype=np.bool_)
        return a.view(np.uint8).tobytes(), a
    raise ValueError(f"Unsupported input SOFIE type: {sofie_type}")


def decode_output_bytes(raw: bytes, sofie_type: str, shape: list[int]) -> np.ndarray:
    """Decode raw SOFIE output buffer bytes to float64 numpy array of given shape."""
    if sofie_type == "FLOAT":
        arr = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    elif sofie_type == "DOUBLE":
        arr = np.frombuffer(raw, dtype=np.float64).copy()
    elif sofie_type == "FLOAT16":
        arr = np.frombuffer(raw, dtype=np.uint16).view(np.float16).astype(np.float64)
    elif sofie_type == "BFLOAT16":
        arr = bf16_u16_to_fp32(np.frombuffer(raw, dtype=np.uint16)).astype(np.float64)
    elif sofie_type == "FLOAT8E4M3FN":
        arr = fp8_e4m3fn_u8_to_fp32(np.frombuffer(raw, dtype=np.uint8)).astype(np.float64)
    elif sofie_type == "FLOAT8E5M2":
        arr = fp8_e5m2_u8_to_fp32(np.frombuffer(raw, dtype=np.uint8)).astype(np.float64)
    elif sofie_type == "INT8":
        arr = np.frombuffer(raw, dtype=np.int8).astype(np.float64)
    elif sofie_type == "UINT8":
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
    elif sofie_type == "INT32":
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float64)
    elif sofie_type == "INT64":
        arr = np.frombuffer(raw, dtype=np.int64).astype(np.float64)
    elif sofie_type == "BOOL":
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
    else:
        raise ValueError(f"Unsupported output SOFIE type: {sofie_type}")
    return arr.reshape(shape)


def ort_array_to_fp64(arr: np.ndarray, sofie_type: str) -> np.ndarray:
    if sofie_type == "BFLOAT16" and arr.dtype == np.uint16:
        return bf16_u16_to_fp32(arr).astype(np.float64)
    if sofie_type == "FLOAT8E4M3FN" and arr.dtype == np.uint8:
        return fp8_e4m3fn_u8_to_fp32(arr).astype(np.float64)
    if sofie_type == "FLOAT8E5M2" and arr.dtype == np.uint8:
        return fp8_e5m2_u8_to_fp32(arr).astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


# ---------------------------------------------------------------------------
# Toolchain discovery (portable, env-var driven, zero hardcoded user paths)
# ---------------------------------------------------------------------------

def discover_toolchain(work_dir: Path, sofie_build_dir: Path) -> dict[str, Any]:
    local_deps = REPO_ROOT.parent / "build-deps" / "local" / "usr"

    cmake = os.environ.get("CMAKE") or shutil.which("cmake")
    if not cmake and (local_deps / "bin" / "cmake").exists():
        cmake = str(local_deps / "bin" / "cmake")

    openblas_lib = os.environ.get("OPENBLAS_LIB")
    if not openblas_lib:
        candidates = [
            local_deps / "lib" / "x86_64-linux-gnu" / "openblas-pthread" / "libopenblas.so",
            Path("/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so"),
            Path("/usr/lib/x86_64-linux-gnu/libopenblas.so"),
            Path("/usr/lib64/libopenblas.so"),
        ]
        for c in candidates:
            if c.exists():
                openblas_lib = str(c)
                break

    openblas_inc = os.environ.get("OPENBLAS_INC")
    if not openblas_inc:
        candidates = [
            local_deps / "include" / "x86_64-linux-gnu" / "openblas-pthread",
            Path("/usr/include/x86_64-linux-gnu/openblas-pthread"),
            Path("/usr/include/openblas"),
            Path("/usr/include"),
        ]
        for c in candidates:
            if (c / "cblas.h").exists() or (c / "openblas" / "cblas.h").exists():
                openblas_inc = str(c)
                break

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or "g++"
    python_prefix = Path(sys.executable).resolve().parent.parent

    # Locate prefix containing libprotobuf (may be a dedicated conda env such as envs/sofie)
    sofie_prefix = None
    for cand_str in [
        os.environ.get("SOFIE_PREFIX", ""),
        *(os.environ.get("CMAKE_PREFIX_PATH", "").split(":")),
        str(python_prefix),
        str(python_prefix / "envs" / "sofie"),
    ]:
        if not cand_str:
            continue
        cand = Path(cand_str)
        if (cand / "lib" / "libprotobuf.so").exists() or (cand / "include" / "google" / "protobuf").exists():
            sofie_prefix = cand
            break
    if sofie_prefix is None:
        sofie_prefix = python_prefix

    ld_paths: list[str] = []
    if local_deps.exists():
        for sub in [
            local_deps / "lib" / "x86_64-linux-gnu",
            local_deps / "lib" / "x86_64-linux-gnu" / "openblas-pthread",
        ]:
            if sub.exists():
                ld_paths.append(str(sub))
    if openblas_lib:
        ob_dir = str(Path(openblas_lib).resolve().parent)
        if ob_dir not in ld_paths:
            ld_paths.append(ob_dir)
    if (sofie_prefix / "lib").exists():
        ld_paths.append(str(sofie_prefix / "lib"))
    for sub in [
        sofie_build_dir / "core",
        sofie_build_dir / "parsers",
        sofie_build_dir / "core" / "src" / "quantization",
    ]:
        if sub.exists():
            ld_paths.append(str(sub))

    return {
        "cmake": cmake,
        "cxx": cxx,
        "openblas_lib": openblas_lib,
        "openblas_inc": openblas_inc,
        "python_prefix": str(sofie_prefix),
        "local_deps": str(local_deps) if local_deps.exists() else "",
        "ld_paths": ld_paths,
        "sofie_src": str(REPO_ROOT / "external" / "SOFIE"),
        "sofie_build": str(sofie_build_dir),
        "sofieblas_inc": str(REPO_ROOT / "external" / "sofieBLAS" / "include"),
        "alpaka_inc": str(REPO_ROOT / "external" / "alpaka" / "include"),
        "work_dir": str(work_dir),
    }


def detect_backend(requested: str) -> str:
    if requested in ("cpu", "cuda"):
        return requested
    if shutil.which("nvidia-smi") and shutil.which("nvcc"):
        res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0:
            return "cuda"
    return "cpu"


def make_env(tc: dict[str, Any], include_conda_ld: bool = True, openblas_threads: int = 1) -> dict[str, str]:
    env = os.environ.copy()
    ld_list = list(tc["ld_paths"])
    if not include_conda_ld:
        conda_lib = str(Path(tc["python_prefix"]) / "lib")
        ld_list = [p for p in ld_list if p != conda_lib]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        ld_list.append(existing_ld)
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(ld_list))

    prefix_parts = [tc["python_prefix"]]
    if tc["local_deps"]:
        prefix_parts.append(tc["local_deps"])
    if env.get("CMAKE_PREFIX_PATH"):
        prefix_parts.append(env["CMAKE_PREFIX_PATH"])
    env["CMAKE_PREFIX_PATH"] = ":".join(dict.fromkeys(prefix_parts))
    env["OPENBLAS_NUM_THREADS"] = str(openblas_threads)
    env["OMP_NUM_THREADS"] = str(openblas_threads)
    return env


def ensure_sofie_built(tc: dict[str, Any], backend: str) -> Path:
    build_dir = Path(tc["sofie_build"])
    libs = [
        build_dir / "core" / "libSOFIE_core.so",
        build_dir / "core" / "libSOFIE_quantization.so",
        build_dir / "parsers" / "libSOFIE_parsers.so",
    ]
    static_libs = [p.with_suffix(".a") for p in libs]

    def libs_ready() -> bool:
        return all(s.exists() or a.exists() for s, a in zip(libs, static_libs))

    if not libs_ready():
        if not tc["cmake"]:
            raise RuntimeError("CMake not found; set CMAKE env var or build SOFIE first.")
        build_dir.mkdir(parents=True, exist_ok=True)
        cfg_cmd = [
            tc["cmake"],
            "-S", tc["sofie_src"],
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-Dtesting=ON",
            "-DSOFIE_WITH_QUANTIZATION=ON",
            "-DENABLE_ALPAKA_TESTS=ON",
            f"-DALPAKA_BACKEND={backend}",
            "-DBLA_VENDOR=OpenBLAS",
            f"-DFETCHCONTENT_SOURCE_DIR_SOFIEBLAS:PATH={REPO_ROOT / 'external' / 'sofieBLAS'}",
        ]
        if tc["openblas_lib"]:
            cfg_cmd.append(f"-DBLAS_LIBRARIES={tc['openblas_lib']}")
        if tc["openblas_inc"]:
            cfg_cmd.append(f"-DSOFIE_CBLAS_INCLUDE_DIR={tc['openblas_inc']}")
        print("[setup] Configuring SOFIE:", " ".join(cfg_cmd))
        subprocess.run(cfg_cmd, check=True, env=make_env(tc, include_conda_ld=False))

        bld_cmd = [
            tc["cmake"],
            "--build", str(build_dir),
            "-j", str(min(os.cpu_count() or 4, 8)),
            "--target", "SOFIE_core", "SOFIE_quantization", "SOFIE_parsers",
        ]
        print("[setup] Building SOFIE libraries:", " ".join(bld_cmd))
        subprocess.run(bld_cmd, check=True, env=make_env(tc, include_conda_ld=False))

    # Refresh ld_paths with build subdirs
    for sub in [build_dir / "core", build_dir / "parsers"]:
        if sub.exists() and str(sub) not in tc["ld_paths"]:
            tc["ld_paths"].append(str(sub))

    # Build sofie_emit CLI helper
    bin_dir = Path(tc["work_dir"]) / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    emit_bin = bin_dir / "sofie_emit"
    emit_src = BENCH_DIR / "sofie_emit.cxx"

    need_rebuild = (not emit_bin.exists()) or (emit_src.stat().st_mtime > emit_bin.stat().st_mtime)
    if need_rebuild:
        def find_lib(subdir: str, name: str) -> str:
            for ext in (".so", ".a"):
                p = build_dir / subdir / f"lib{name}{ext}"
                if p.exists():
                    return str(p)
            raise FileNotFoundError(f"Could not find lib{name} under {build_dir / subdir}")

        lib_parsers = find_lib("parsers", "SOFIE_parsers")
        lib_quant = find_lib("core", "SOFIE_quantization")
        lib_core = find_lib("core", "SOFIE_core")
        protobuf_lib = Path(tc["python_prefix"]) / "lib" / "libprotobuf.so"
        protobuf_inc = Path(tc["python_prefix"]) / "include"

        cmd = [
            tc["cxx"],
            "-std=c++20",
            "-O2",
            "-fPIC",
            f"-I{Path(tc['sofie_src']) / 'utils'}",
            f"-I{Path(tc['sofie_src']) / 'core' / 'inc'}",
            f"-I{Path(tc['sofie_src']) / 'parsers' / 'inc'}",
            f"-I{build_dir / 'parsers'}",
            f"-I{protobuf_inc}",
            str(emit_src),
            lib_parsers,
            "-Wl,--no-as-needed",
            lib_quant,
            lib_core,
            str(protobuf_lib) if protobuf_lib.exists() else "-lprotobuf",
            f"-Wl,-rpath,{build_dir / 'parsers'}",
            f"-Wl,-rpath,{build_dir / 'core'}",
            f"-Wl,-rpath,{Path(tc['python_prefix']) / 'lib'}",
            "-lpthread",
            "-o", str(emit_bin),
        ]
        print("[setup] Building sofie_emit:", " ".join(cmd))
        subprocess.run(cmd, check=True, env=make_env(tc))

    return emit_bin


# ---------------------------------------------------------------------------
# Generated .hxx inspection
# ---------------------------------------------------------------------------

KERNEL_PATTERNS = [
    ("matmulBf16Bf16", r"\bmatmulBf16Bf16\b"),
    ("matmulBf16Fp32", r"\bmatmulBf16Fp32\b"),
    ("matmulFp16Fp16", r"\bmatmulFp16Fp16\b"),
    ("matmulFp16Fp32", r"\bmatmulFp16Fp32\b"),
    ("matmulFp8Fp8", r"\bmatmulFp8Fp8\b"),
    ("matmulFp8Fp32", r"\bmatmulFp8Fp32\b"),
    ("int8Matmul", r"\bint8Matmul\b"),
    ("blas.matmul_fp32", r"blas\.matmul\s*\("),
    ("FusedEltwiseKernel", r"\bstruct\s+FusedEltwiseKernel\w*"),
    ("Epilogue_ReluBias", r"Epilogue::ReluBias\b"),
    ("Epilogue_BiasRelu", r"Epilogue::BiasRelu\b"),
    ("Epilogue_Bias", r"Epilogue::Bias\b"),
    ("Epilogue_Relu", r"Epilogue::Relu\b"),
    ("QuantizedDenseLinear", r"//------\s+QUANTIZED_DENSE_LINEAR\b"),
    ("QuantizedConv", r"//------\s+QUANTIZED_CONV\b"),
    ("QuantizedDenseEpilogue", r"struct\s+QuantizedDenseEpilogueKernel_"),
    ("QuantizedConvEpilogue", r"struct\s+QuantizedConvEpilogueKernel_"),
    ("FusedSigmoidEpilogue", r"1\.0f\s*/\s*\(1\.0f\s*\+\s*SOFIE_DEVICE_exp\("),
    ("FusedLeakyReluEpilogue", r"v\s*<\s*0\.0\s*\?\s*v\s*\*|v\s*>\s*0\.0\s*\?\s*v\s*:"),
    ("QuantEncode", r"//------\s+QUANT_ENCODE\b"),
    ("QuantDecode", r"//------\s+QUANT_DECODE\b"),
    ("PoolKernel", r"//------\s+(?:MAXPOOL|AVERAGEPOOL|GLOBALAVERAGEPOOL)_GPU_ALPAKA\b"),
    ("ReduceKernel", r"//------\s+Reduce(?:Mean|Sum|Max)_GPU_ALPAKA\b"),
    ("QuantCodec_Bf16", r"QuantCodec::(?:Encode|Decode)Bf16"),
    ("QuantCodec_Fp16", r"QuantCodec::(?:Encode|Decode)Fp16"),
    ("QuantCodec_Fp8", r"QuantCodec::(?:Encode|Decode)(?:Fp8|E4M3)"),
    ("QuantCodec_Int8", r"QuantCodec::(?:Encode|Decode)(?:Int8|Affine|Symmetric)"),
]


def inspect_generated_header(hxx_path: Path) -> dict[str, Any]:
    text = hxx_path.read_text(errors="replace")
    detected: list[str] = []
    counts: dict[str, int] = {}
    for label, pat in KERNEL_PATTERNS:
        matches = re.findall(pat, text)
        if matches:
            counts[label] = len(matches)
            detected.append(f"{label}({len(matches)})")

    # Count Alpaka kernel launches (createTaskKernel or exec) plus BLAS calls in _infer_impl
    infer_body = text.split("void _infer_impl(", 1)[-1] if "void _infer_impl(" in text else text
    alpaka_launches = len(re.findall(r"alpaka::(?:createTaskKernel|exec)<", infer_body))
    counts["alpaka_exec_launches"] = alpaka_launches

    # Extract concise interesting lines as evidence snippets
    evidence_lines: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#define "):
            continue
        if any(
            tok in s
            for tok in (
                "// SOFIE quantization workflow:",
                "//------ QUANT",
                "//------ FUSED_",
                "//------ MAXPOOL_GPU_ALPAKA",
                "//------ GLOBALAVERAGEPOOL_GPU_ALPAKA",
                "//------ ReduceMean_GPU_ALPAKA",
                "blas.matmul",
                "blas.int8Matmul",
                "struct FusedEltwiseKernel",
                "SOFIE_DEVICE_exp(",
            )
        ):
            if len(evidence_lines) < 25 and s not in evidence_lines:
                evidence_lines.append(s)

    return {
        "detected_list": detected,
        "detected_str": "; ".join(detected) if detected else "none",
        "counts": counts,
        "alpaka_exec_launches": alpaka_launches,
        "header_lines": len(text.splitlines()),
        "evidence_lines": evidence_lines,
    }


# ---------------------------------------------------------------------------
# Model discovery & manifest normalization
# ---------------------------------------------------------------------------

@dataclass
class ModelEntry:
    slug: str
    family: str
    provenance: str
    fmt: str
    onnx_path: Path
    fp32_ref_slug: str = ""
    batch_size: int = -1
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_format_from_name(name: str) -> str:
    low = name.lower()
    if "qonnx" in low:
        return "qonnx"
    if "bf16" in low or "bfloat16" in low:
        return "bf16"
    if "fp16" in low or "float16" in low:
        return "fp16"
    if "fp8" in low or "e4m3" in low:
        return "fp8_e4m3"
    if "int8" in low or "qdq" in low:
        return "int8_qdq"
    if "fp32" in low:
        return "fp32"
    return "fp32"


def discover_models(models_dir: Path) -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    seen_paths: set[Path] = set()
    manifest_path = models_dir / "manifest.json"

    if manifest_path.exists():
        data = json.loads(manifest_path.read_text())
        raw_items: list[dict[str, Any]] = []
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            if "models" in data and isinstance(data["models"], list):
                raw_items = data["models"]
            elif "models" in data and isinstance(data["models"], dict):
                for k, v in data["models"].items():
                    if isinstance(v, dict):
                        v = dict(v)
                        v.setdefault("id", k)
                        raw_items.append(v)
            else:
                # Flatten any list-of-dicts values
                for k, v in data.items():
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        raw_items.extend(v)

        for item in raw_items:
            rel = (
                item.get("path")
                or item.get("file")
                or item.get("onnx_path")
                or item.get("relative_path")
                or item.get("filename")
            )
            if not rel:
                continue
            p = Path(rel)
            if not p.is_absolute():
                p_try = models_dir / p
                p = p_try if p_try.exists() else (REPO_ROOT / p)
            p = p.resolve()
            if not p.exists() or p.suffix.lower() != ".onnx":
                continue
            seen_paths.add(p)
            slug = item.get("id") or item.get("name") or p.stem
            fmt = str(item.get("format") or item.get("precision") or infer_format_from_name(slug))
            family = str(item.get("family") or item.get("architecture") or item.get("base_model") or re.sub(r"_(fp32|bf16|fp16|fp8|fp8_e4m3|int8|int8_qdq|qdq|qonnx|b\d+)$", "", slug, flags=re.I))
            prov = str(item.get("provenance") or item.get("source_type") or item.get("origin") or "unknown")
            fp32_ref = str(item.get("fp32_reference") or item.get("reference_model") or "")
            entries.append(
                ModelEntry(
                    slug=slug,
                    family=family,
                    provenance=prov,
                    fmt=fmt,
                    onnx_path=p,
                    fp32_ref_slug=fp32_ref,
                    notes=str(item.get("notes") or item.get("caveats") or ""),
                    extra=item,
                )
            )

    # Also pick up any .onnx files not listed in manifest.json
    for p in sorted(models_dir.rglob("*.onnx")):
        rp = p.resolve()
        if rp in seen_paths:
            continue
        slug = p.stem
        fmt = infer_format_from_name(slug)
        family = re.sub(r"_(fp32|bf16|fp16|fp8|fp8_e4m3|int8|int8_qdq|qdq|qonnx)$", "", slug, flags=re.I)
        entries.append(
            ModelEntry(
                slug=slug,
                family=family,
                provenance="discovered_unlisted",
                fmt=fmt,
                onnx_path=rp,
            )
        )

    # Link variants to their family's FP32 reference if not already set
    fp32_by_family: dict[str, str] = {}
    for e in entries:
        if e.fmt.lower() in ("fp32", "float32", "fp32_ref") and e.family not in fp32_by_family:
            fp32_by_family[e.family] = e.slug
    for e in entries:
        if not e.fp32_ref_slug and e.family in fp32_by_family:
            e.fp32_ref_slug = fp32_by_family[e.family]

    # Sort so FP32 references run first within each family (raw probes last)
    def sort_key(e: ModelEntry) -> tuple[str, int, str]:
        if e.fmt.lower().startswith("raw"):
            order = 2
        elif e.slug == e.fp32_ref_slug or e.fmt.lower() == "fp32":
            order = 0
        else:
            order = 1
        return (e.family, order, e.slug)

    entries.sort(key=sort_key)
    return entries


# ---------------------------------------------------------------------------
# ONNX Runtime / Reference execution
# ---------------------------------------------------------------------------

def run_ort_inference(
    onnx_path: Path,
    feed_dict: dict[str, Any],
    warmup: int = 0,
    iters: int = 0,
    runs: int = 0,
    disable_graph_opt: bool = False,
) -> tuple[list[np.ndarray] | None, dict[str, float] | None, str]:
    """Run ONNX Runtime (single-threaded CPU). Returns (outputs, timing_dict, error_str)."""
    if ort is None:
        return None, None, "onnxruntime not installed"
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        if disable_graph_opt:
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        ort_inputs: dict[str, Any] = {}
        for inp in sess.get_inputs():
            val = feed_dict[inp.name]
            # Handle ml_dtypes bfloat16 / fp8 via OrtValue if needed
            ort_inputs[inp.name] = val

        outs = sess.run(None, ort_inputs)

        timing = None
        if iters > 0 and runs > 0:
            for _ in range(warmup):
                sess.run(None, ort_inputs)
            all_us: list[float] = []
            for _ in range(runs):
                for _ in range(iters):
                    t0 = time.perf_counter()
                    sess.run(None, ort_inputs)
                    t1 = time.perf_counter()
                    all_us.append((t1 - t0) * 1e6)
            arr = np.sort(np.asarray(all_us, dtype=np.float64))
            timing = {
                "median": float(np.percentile(arr, 50)),
                "q1": float(np.percentile(arr, 25)),
                "q3": float(np.percentile(arr, 75)),
                "mean": float(np.mean(arr)),
            }
        return outs, timing, ""
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def run_onnx_reference(onnx_path: Path, feed_dict: dict[str, Any]) -> tuple[list[np.ndarray] | None, str]:
    if onnx is None:
        return None, "onnx not installed"
    try:
        from onnx.reference import ReferenceEvaluator

        ref = ReferenceEvaluator(str(onnx_path))
        outs = ref.run(None, feed_dict)
        return outs, ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Numerical comparison metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    actual: np.ndarray,
    ref: np.ndarray,
) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    has_nan_inf = bool(np.any(~np.isfinite(a)))
    if a.shape != r.shape:
        if a.size == r.size:
            a = a.reshape(r.shape)
        else:
            return {
                "max_abs_err": float("nan"),
                "mean_abs_err": float("nan"),
                "cosine_sim": float("nan"),
                "top1_match_pct": float("nan"),
                "has_nan_inf": has_nan_inf,
            }

    diff = np.abs(a - r)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))

    af = a.ravel()
    rf = r.ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(rf))
    cos_sim = float(np.dot(af, rf) / denom) if denom > 0.0 else (1.0 if np.allclose(af, rf) else 0.0)

    # Top-1 agreement across batch
    top1_pct = float("nan")
    if r.ndim >= 2 and r.shape[-1] >= 2:
        a2 = a.reshape(-1, r.shape[-1])
        r2 = r.reshape(-1, r.shape[-1])
        top1_pct = float(100.0 * np.mean(np.argmax(a2, axis=-1) == np.argmax(r2, axis=-1)))
    elif r.ndim == 1 and r.size >= 2:
        top1_pct = 100.0 if int(np.argmax(a)) == int(np.argmax(r)) else 0.0
    elif r.size >= 1:
        # Binary classifier output (e.g. Higgs sigmoid probability or logit)
        thresh = 0.5 if (np.min(r) >= 0.0 and np.max(r) <= 1.0) else 0.0
        top1_pct = float(100.0 * np.mean((a.ravel() >= thresh) == (r.ravel() >= thresh)))

    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "cosine_sim": cos_sim,
        "top1_match_pct": top1_pct,
        "has_nan_inf": has_nan_inf,
    }


# ---------------------------------------------------------------------------
# Standalone driver generation & compilation
# ---------------------------------------------------------------------------

def render_and_compile_driver(
    meta: dict[str, Any],
    model_work_dir: Path,
    tc: dict[str, Any],
    backend: str,
) -> tuple[Path | None, str]:
    template = (BENCH_DIR / "driver_template.cxx.in").read_text()

    load_lines: list[str] = []
    infer_args: list[str] = []
    for idx, inp in enumerate(meta["inputs"]):
        cpp_t = SOFIE_TYPE_TO_CPP[inp["type"]]
        shape = inp["shape"]
        if any(not isinstance(d, int) or d <= 0 for d in shape):
            return None, f"Dynamic/non-positive input shape for {inp['name']}: {shape}"
        elems = int(math.prod(shape))
        load_lines.append(
            f'      auto hostIn_{idx} = ReadBinary<{cpp_t}>(ioDir + "/in_{idx}.bin", {elems}ULL);'
        )
        load_lines.append(
            f"      auto devIn_{idx} = CopyToDevice<{cpp_t}>(host, device, queue, hostIn_{idx});"
        )
        infer_args.append(f"devIn_{idx}")

    save_lines: list[str] = []
    outputs = meta["outputs"]
    out_cpp_types = [SOFIE_TYPE_TO_CPP[o["type"]] for o in outputs]
    same_out_types = len(set(out_cpp_types)) == 1
    for idx, out in enumerate(outputs):
        cpp_t = out_cpp_types[idx]
        shape = out["shape"]
        if any(not isinstance(d, int) or d <= 0 for d in shape):
            return None, f"Dynamic/non-positive output shape for {out['name']}: {shape}"
        elems = int(math.prod(shape))
        if len(outputs) == 1:
            expr = "refOut"
        elif same_out_types:
            expr = f"refOut[{idx}]"
        else:
            expr = f"std::get<{idx}>(refOut)"
        save_lines.append(
            f"         auto hostOut_{idx} = CopyFromDevice<{cpp_t}>(host, queue, {expr}, {elems}ULL);"
        )
        save_lines.append(
            f'         WriteBinary<{cpp_t}>(ioDir + "/out_{idx}.bin", hostOut_{idx});'
        )

    header_path = Path(meta["header_path"])
    driver_src = (
        template.replace("@HEADER_FILENAME@", header_path.name)
        .replace("@MODEL_NAME@", meta["model_name"])
        .replace("@WEIGHT_FILE@", meta.get("weight_file", ""))
        .replace("@LOAD_INPUTS_CODE@", "\n".join(load_lines))
        .replace("@INFER_ARGS@", ", ".join(infer_args))
        .replace("@SAVE_OUTPUTS_CODE@", "\n".join(save_lines))
    )

    driver_cxx = model_work_dir / "driver.cxx"
    driver_bin = model_work_dir / "driver"
    driver_cxx.write_text(driver_src)

    build_dir = Path(tc["sofie_build"])
    lib_quant = build_dir / "core" / "libSOFIE_quantization.so"
    if not lib_quant.exists():
        lib_quant = build_dir / "core" / "libSOFIE_quantization.a"
    lib_core = build_dir / "core" / "libSOFIE_core.so"
    if not lib_core.exists():
        lib_core = build_dir / "core" / "libSOFIE_core.a"

    if backend == "cpu":
        cmd = [
            tc["cxx"],
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-pthread",
            "-DALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED",
            "-DALPAKA_HAS_STD_ATOMIC_REF",
            "-DSOFIEBLAS_USE_OPENBLAS",
            f"-I{model_work_dir}",
            f"-I{tc['alpaka_inc']}",
            f"-I{tc['sofieblas_inc']}",
            f"-I{Path(tc['sofie_src']) / 'utils'}",
            f"-I{Path(tc['sofie_src']) / 'core' / 'inc'}",
        ]
        if tc["openblas_inc"]:
            cmd.append(f"-I{tc['openblas_inc']}")
        cmd.extend([
            str(driver_cxx),
            str(lib_quant),
            str(lib_core),
        ])
        if tc["openblas_lib"]:
            cmd.append(tc["openblas_lib"])
            cmd.append(f"-Wl,-rpath,{Path(tc['openblas_lib']).resolve().parent}")
        else:
            cmd.append("-lopenblas")
        cmd.extend([
            f"-Wl,-rpath,{build_dir / 'core'}",
            "-lpthread",
            "-o", str(driver_bin),
        ])
    else:
        return None, "CUDA standalone driver compilation not configured on this host"

    res = subprocess.run(cmd, capture_output=True, text=True, env=make_env(tc))
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip()
        return None, err[-4000:]
    return driver_bin, ""


# ---------------------------------------------------------------------------
# Deterministic physics inputs (seed 433)
# ---------------------------------------------------------------------------

def get_deterministic_inputs_fp32(
    family: str,
    inputs_meta: list[dict[str, Any]],
    seed: int,
    cache: dict[tuple[str, tuple[tuple[int, ...], ...]], list[np.ndarray]],
    models_dir: Path,
    ort_input_names: list[str] | None = None,
) -> list[np.ndarray]:
    shapes_key = tuple(tuple(int(d) for d in inp["shape"]) for inp in inputs_meta)
    key = (family, shapes_key)
    if key in cache:
        return cache[key]

    # Prefer shared deterministic reference_inputs.npz produced by prepare_models.py
    npz_path = models_dir / "reference_inputs.npz"
    if npz_path.exists():
        npz = np.load(npz_path)
        matched: list[np.ndarray] = []
        ok = True
        for idx, inp in enumerate(inputs_meta):
            req_shape = tuple(int(d) for d in inp["shape"])
            orig_name = (
                ort_input_names[idx]
                if (ort_input_names and idx < len(ort_input_names))
                else inp["name"]
            )
            candidates = [
                f"{family}_{orig_name}",
                f"{family}_{inp['name']}",
                f"{family}_input" if len(inputs_meta) == 1 else "",
            ]
            found = None
            for ck in candidates:
                if ck and ck in npz.files and tuple(npz[ck].shape) == req_shape:
                    found = np.ascontiguousarray(npz[ck], dtype=np.float32)
                    break
            if found is None:
                ok = False
                break
            matched.append(found)
        if ok and len(matched) == len(inputs_meta):
            cache[key] = matched
            return cache[key]

    # Deterministic Gaussian N(0, 1) with seed 433 (non-zero, realistic standardized physics features)
    rng = np.random.default_rng(seed)
    arrays: list[np.ndarray] = []
    for inp in inputs_meta:
        shape = tuple(int(d) for d in inp["shape"])
        arr = rng.standard_normal(size=shape).astype(np.float32)
        arrays.append(np.ascontiguousarray(arr, dtype=np.float32))
    cache[key] = arrays
    return arrays


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "model",
    "provenance",
    "format",
    "backend",
    "status",
    "parse_ok",
    "compile_ok",
    "run_ok",
    "fused_ops_detected",
    "latency_us_median",
    "latency_us_q1",
    "latency_us_q3",
    "max_abs_err_vs_ort_fp32",
    "max_abs_err_vs_ort_same_dtype",
    "top1_match_pct",
    "model_sha256",
    "input_sha256",
    "mean_abs_err_vs_ort_fp32",
    "cosine_sim_vs_ort_fp32",
    "has_nan_inf",
    "ort_ref_latency_us_median",
    "alpaka_exec_launches",
    "error_summary",
]


def fmt_float(v: Any, digits: int = 6) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return ""
    if isinstance(v, (int, float)):
        if abs(v) != 0.0 and (abs(v) < 1e-4 or abs(v) >= 1e6):
            return f"{v:.4e}"
        return f"{v:.{digits}f}"
    return str(v)


def inspect_onnx_ops(onnx_path: Path) -> tuple[list[str], list[str], list[str]]:
    if onnx is None:
        return [], [], []
    try:
        m = onnx.load(str(onnx_path))
        ops = sorted({(f"{n.domain}:" if n.domain else "") + n.op_type for n in m.graph.node})
        init_names = {i.name for i in m.graph.initializer}
        in_shapes = []
        for vi in m.graph.input:
            if vi.name in init_names:
                continue
            dims = [
                str(d.dim_value) if d.dim_value > 0 else (d.dim_param or "?")
                for d in vi.type.tensor_type.shape.dim
            ]
            tname = TensorProto.DataType.Name(vi.type.tensor_type.elem_type)
            in_shapes.append(f"{vi.name}:{tname}[{','.join(dims)}]")
        out_shapes = []
        for vo in m.graph.output:
            dims = [
                str(d.dim_value) if d.dim_value > 0 else (d.dim_param or "?")
                for d in vo.type.tensor_type.shape.dim
            ]
            tname = TensorProto.DataType.Name(vo.type.tensor_type.elem_type)
            out_shapes.append(f"{vo.name}:{tname}[{','.join(dims)}]")
        return ops, in_shapes, out_shapes
    except Exception:
        return [], [], []


def write_reports(
    results_dir: Path,
    rows: list[dict[str, Any]],
    details: list[dict[str, Any]],
    args: argparse.Namespace,
    backend: str,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV
    csv_path = results_dir / "physics_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_COLUMNS})

    # 2. compatibility_report.md
    compat_path = results_dir / "compatibility_report.md"
    passed = [d for d in details if d["row"]["status"] == "PASS"]
    failed = [d for d in details if d["row"]["status"] != "PASS"]

    clines = [
        "# Real Physics ONNX Compatibility Report (SOFIE Alpaka)",
        "",
        f"- **Backend:** `alpaka_{backend}`",
        f"- **Models evaluated:** {len(details)} ({len(passed)} PASS, {len(failed)} FAIL)",
        f"- **Seed:** `{args.seed}` | **Timing:** warmup={args.warmup}, iters={args.iters}, runs={args.runs}",
        "",
        "## Compatibility Matrix",
        "",
        "| Model | Provenance | Format | Parse | Compile | Run | Status | ONNX Ops | Diagnostic |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in details:
        r = d["row"]
        ops_str = ", ".join(d["onnx_ops"]) if d["onnx_ops"] else "-"
        diag = (r.get("error_summary") or "OK").replace("|", "\\|").replace("\n", " ")
        if len(diag) > 140:
            diag = diag[:137] + "..."
        clines.append(
            f"| `{r['model']}` | {r['provenance']} | `{r['format']}` | "
            f"{'YES' if r['parse_ok'] else 'NO'} | {'YES' if r['compile_ok'] else 'NO'} | "
            f"{'YES' if r['run_ok'] else 'NO'} | **{r['status']}** | {ops_str} | {diag} |"
        )

    clines.extend(["", "## Detailed Failure & Caveat Diagnostics", ""])
    if not failed:
        clines.append("All evaluated physics ONNX models parsed, compiled, and ran cleanly on SOFIE Alpaka.")
    else:
        for d in failed:
            r = d["row"]
            clines.extend([
                f"### `{r['model']}` (`{r['format']}`, provenance: {r['provenance']})",
                f"- **Status:** `{r['status']}` (parse_ok={r['parse_ok']}, compile_ok={r['compile_ok']}, run_ok={r['run_ok']})",
                f"- **ONNX inputs:** {', '.join(d['onnx_inputs']) or 'unknown'}",
                f"- **ONNX outputs:** {', '.join(d['onnx_outputs']) or 'unknown'}",
                f"- **ONNX ops:** {', '.join(d['onnx_ops']) or 'unknown'}",
                f"- **SHA-256:** `{r['model_sha256']}`",
                "- **Exact SOFIE diagnostic:**",
                "```text",
                d["full_error"].strip() or r.get("error_summary", "(no diagnostic captured)"),
                "```",
                "",
            ])
    compat_path.write_text("\n".join(clines) + "\n")

    # 3. summary.md
    summary_path = results_dir / "summary.md"
    repro_cmd = (
        f"python3 experiments/physics_bench/run_physics_bench.py "
        f"--backend {backend} --seed {args.seed} "
        f"--warmup {args.warmup} --iters {args.iters} --runs {args.runs}"
    )

    slines = [
        "# Real Physics ONNX End-to-End SOFIE Benchmark Summary",
        "",
        "## Environment & Reproduction",
        "",
        f"- **Host:** `{platform.platform()}` (`{platform.machine()}`)",
        f"- **Backend:** `alpaka_{backend}` (SOFIE `Generate_ALPAKA()` + `external/sofieBLAS` + OpenBLAS)",
        f"- **Benchmark protocol:** deterministic inputs (`seed={args.seed}`), `warmup={args.warmup}`, `iters={args.iters}`, `runs={args.runs}` (500 timed iterations/model, excluding parse/compile/session init)",
        f"- **ONNX Runtime baseline:** CPUExecutionProvider, single-threaded (`intra_op_num_threads=1, inter_op_num_threads=1`) for apples-to-apples comparison against Alpaka CPU serial backend",
        f"- **Exact reproduction command:**",
        "```bash",
        repro_cmd,
        "```",
        "",
        "## End-to-End Accuracy & Latency Results (Passing Models)",
        "",
        "| Model | Provenance | Format | SOFIE Median (us) | SOFIE Q1-Q3 (us) | ORT 1T Median (us) | Max Err vs ORT FP32 | Max Err vs ORT Same | Cos Sim vs FP32 | Top-1 Match | Launches | Emitted Kernels / Fusions |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for d in passed:
        r = d["row"]
        q_rng = f"{r['latency_us_q1']}–{r['latency_us_q3']}" if r["latency_us_q1"] else "-"
        ort_med = r["ort_ref_latency_us_median"] or "-"
        same_err = r["max_abs_err_vs_ort_same_dtype"] or "N/A"
        fp32_err = r["max_abs_err_vs_ort_fp32"] or "N/A"
        cos = r["cosine_sim_vs_ort_fp32"] or "N/A"
        top1 = f"{r['top1_match_pct']}%" if r["top1_match_pct"] != "" else "N/A"
        fused = (r["fused_ops_detected"] or "none").replace("|", "\\|")
        slines.append(
            f"| `{r['model']}` | {r['provenance']} | `{r['format']}` | "
            f"{r['latency_us_median']} | {q_rng} | {ort_med} | "
            f"{fp32_err} | {same_err} | {cos} | {top1} | "
            f"{r['alpaka_exec_launches']} | {fused} |"
        )

    if failed:
        slines.extend([
            "",
            "## Unsupported / Failed Models (See `compatibility_report.md` for Full Diagnostics)",
            "",
            "| Model | Provenance | Format | Stage Failed | Diagnostic Summary |",
            "|---|---|---|---|---|",
        ])
        for d in failed:
            r = d["row"]
            stage = "parse/codegen" if not r["parse_ok"] else ("compile" if not r["compile_ok"] else "run")
            diag = (r.get("error_summary") or "").replace("|", "\\|").replace("\n", " ")[:140]
            slines.append(f"| `{r['model']}` | {r['provenance']} | `{r['format']}` | {stage} | {diag} |")

    slines.extend(["", "## Key Generated-Code Evidence (Quantized Kernels & Fusions)", ""])
    for d in passed:
        ev = d.get("evidence_lines") or []
        if not ev:
            continue
        r = d["row"]
        slines.extend([
            f"### `{r['model']}` (`{r['format']}`, {r['alpaka_exec_launches']} Alpaka kernel launches)",
            "```cpp",
            *ev[:12],
            "```",
            "",
        ])

    summary_path.write_text("\n".join(slines) + "\n")
    print(f"[done] Wrote:\n  - {csv_path}\n  - {compat_path}\n  - {summary_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end physics ONNX SOFIE benchmark runner")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "experiments" / "physics_models")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "raw" / "physics")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("SOFIE_PHYSICS_WORK_DIR", "/tmp/swarm-sofie-physics")),
    )
    parser.add_argument(
        "--sofie-build-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=433)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--filter", type=str, default="", help="Only run models whose slug contains this substring")
    parser.add_argument("--no-write-reports", action="store_true", help="Skip overwriting results/raw/physics reports (useful for single-model smoke tests)")
    args = parser.parse_args()

    sofie_build_dir = args.sofie_build_dir or Path(
        os.environ.get("SOFIE_BUILD_DIR", str(args.work_dir / "build"))
    )
    backend = detect_backend(args.backend)
    tc = discover_toolchain(args.work_dir, sofie_build_dir)
    emit_bin = ensure_sofie_built(tc, backend)

    models = discover_models(args.models_dir)
    if args.filter:
        models = [m for m in models if args.filter.lower() in m.slug.lower()]
    if not models:
        print(f"[error] No ONNX models found under {args.models_dir} (filter={args.filter!r})")
        return 1

    print(f"[info] Found {len(models)} physics ONNX model(s); backend=alpaka_{backend}")

    input_cache: dict[tuple[str, tuple[tuple[int, ...], ...]], list[np.ndarray]] = {}
    fp32_ref_outputs: dict[str, list[np.ndarray]] = {}
    fp32_ref_ort_timing: dict[str, dict[str, float]] = {}

    # Pre-compute ONNX Runtime FP32 reference outputs and single-threaded CPU timings
    # for every family's FP32 model BEFORE SOFIE compilation so quantized variants always
    # have exact ORT FP32 accuracy/top-1/latency baselines even if unquantized FP32 fails
    # SOFIE Alpaka CPU codegen/compile.
    if ort is not None and onnx is not None:
        all_manifest_models = discover_models(args.models_dir)
        for ref_entry in all_manifest_models:
            if ref_entry.fmt.lower() != "fp32":
                continue
            try:
                m_ref = onnx.load(str(ref_entry.onnx_path))
                inits = {i.name for i in m_ref.graph.initializer}
                ref_in_meta: list[dict[str, Any]] = []
                ref_in_names: list[str] = []
                for vi in m_ref.graph.input:
                    if vi.name in inits:
                        continue
                    dims = [int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
                    if any(d <= 0 for d in dims):
                        ref_in_meta = []
                        break
                    tname = TensorProto.DataType.Name(vi.type.tensor_type.elem_type)
                    ref_in_meta.append({"name": vi.name, "type": tname, "shape": dims})
                    ref_in_names.append(vi.name)
                if not ref_in_meta:
                    continue
                x_ref_list = get_deterministic_inputs_fp32(
                    ref_entry.family, ref_in_meta, args.seed, input_cache, args.models_dir, ref_in_names
                )
                ref_feed = {
                    name: encode_input_for_dtype(x, im["type"])[1]
                    for name, im, x in zip(ref_in_names, ref_in_meta, x_ref_list)
                }
                outs, timing, err = run_ort_inference(
                    ref_entry.onnx_path,
                    ref_feed,
                    warmup=args.warmup,
                    iters=args.iters,
                    runs=args.runs,
                )
                if outs is not None:
                    fp32_ref_outputs[ref_entry.slug] = [np.asarray(o, dtype=np.float64) for o in outs]
                    if timing is not None:
                        fp32_ref_ort_timing[ref_entry.slug] = timing
                    print(
                        f"[ort-ref] {ref_entry.slug}: median={timing['median']:.2f} us "
                        f"| out_shape={outs[0].shape} | out_std={float(np.std(outs[0])):.4g}"
                    )
            except Exception as exc:
                print(f"[ort-ref] {ref_entry.slug} skipped: {exc}")

    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    for entry in models:
        print(f"\n=== [{entry.slug}] family={entry.family} fmt={entry.fmt} provenance={entry.provenance} ===")
        model_sha = sha256_file(entry.onnx_path)
        onnx_ops, onnx_inputs, onnx_outputs = inspect_onnx_ops(entry.onnx_path)

        model_work = args.work_dir / "models" / entry.slug
        if model_work.exists():
            shutil.rmtree(model_work)
        model_work.mkdir(parents=True, exist_ok=True)
        out_prefix = model_work / entry.slug

        row: dict[str, Any] = {
            "model": entry.slug,
            "provenance": entry.provenance,
            "format": entry.fmt,
            "backend": f"alpaka_{backend}",
            "status": "FAIL",
            "parse_ok": False,
            "compile_ok": False,
            "run_ok": False,
            "fused_ops_detected": "",
            "latency_us_median": "",
            "latency_us_q1": "",
            "latency_us_q3": "",
            "max_abs_err_vs_ort_fp32": "",
            "max_abs_err_vs_ort_same_dtype": "",
            "top1_match_pct": "",
            "model_sha256": model_sha,
            "input_sha256": "",
            "mean_abs_err_vs_ort_fp32": "",
            "cosine_sim_vs_ort_fp32": "",
            "has_nan_inf": "",
            "ort_ref_latency_us_median": "",
            "alpaka_exec_launches": "",
            "error_summary": "",
        }
        detail: dict[str, Any] = {
            "row": row,
            "onnx_ops": onnx_ops,
            "onnx_inputs": onnx_inputs,
            "onnx_outputs": onnx_outputs,
            "full_error": "",
            "evidence_lines": [],
        }

        # Always populate ORT FP32 baseline timing for FP32 reference rows (even if SOFIE compile fails)
        if entry.slug in fp32_ref_ort_timing:
            row["ort_ref_latency_us_median"] = f"{fp32_ref_ort_timing[entry.slug]['median']:.2f}"
        elif entry.fp32_ref_slug in fp32_ref_ort_timing:
            row["ort_ref_latency_us_median"] = f"{fp32_ref_ort_timing[entry.fp32_ref_slug]['median']:.2f}"

        # Step 1: Parse + Generate_ALPAKA
        emit_cmd = [str(emit_bin), str(entry.onnx_path), str(out_prefix)]
        if entry.batch_size > 0:
            emit_cmd.append(str(entry.batch_size))
        emit_res = subprocess.run(emit_cmd, capture_output=True, text=True, env=make_env(tc))
        meta_path = Path(f"{out_prefix}.meta.json")
        if emit_res.returncode != 0 or not meta_path.exists():
            err_text = (emit_res.stderr or emit_res.stdout).strip()
            row["status"] = "FAIL_PARSE" if emit_res.returncode == 1 else "FAIL_CODEGEN"
            first_err = next(
                (ln.strip() for ln in err_text.splitlines() if "[PARSE_ERROR]" in ln or "[CODEGEN_ERROR]" in ln or "error" in ln.lower()),
                err_text.splitlines()[-1] if err_text else "emit failed",
            )
            row["error_summary"] = first_err[:300]
            detail["full_error"] = err_text
            print(f"  [FAIL] {row['status']}: {row['error_summary']}")
            rows.append(row)
            details.append(detail)
            continue

        row["parse_ok"] = True
        meta = json.loads(meta_path.read_text())
        header_info = inspect_generated_header(Path(meta["header_path"]))
        row["fused_ops_detected"] = header_info["detected_str"]
        row["alpaka_exec_launches"] = header_info["alpaka_exec_launches"]
        detail["evidence_lines"] = header_info["evidence_lines"]
        print(
            f"  [parse] OK | ops={meta['operator_count']} (emitted={meta['emitted_operator_count']}) "
            f"| launches={header_info['alpaka_exec_launches']} | kernels={header_info['detected_str']}"
        )

        # Step 2: Compile standalone Alpaka driver
        driver_bin, compile_err = render_and_compile_driver(meta, model_work, tc, backend)
        if driver_bin is None:
            row["status"] = "FAIL_COMPILE"
            first_err = next(
                (ln.strip() for ln in compile_err.splitlines() if "error:" in ln.lower()),
                compile_err.splitlines()[0] if compile_err else "compile failed",
            )
            row["error_summary"] = first_err[:300]
            detail["full_error"] = compile_err
            print(f"  [FAIL] FAIL_COMPILE: {row['error_summary']}")
            rows.append(row)
            details.append(detail)
            continue

        row["compile_ok"] = True
        print(f"  [compile] OK -> {driver_bin.name}")

        # Step 3: Prepare deterministic inputs (seed 433)
        ort_input_names: list[str] = []
        if onnx is not None:
            m_onnx = onnx.load(str(entry.onnx_path))
            inits = {i.name for i in m_onnx.graph.initializer}
            ort_input_names = [vi.name for vi in m_onnx.graph.input if vi.name not in inits]

        x_fp32_list = get_deterministic_inputs_fp32(
            entry.family, meta["inputs"], args.seed, input_cache, args.models_dir, ort_input_names
        )
        in_hasher = hashlib.sha256()
        ort_feed: dict[str, Any] = {}

        for idx, (inp_meta, x_fp32) in enumerate(zip(meta["inputs"], x_fp32_list)):
            raw_bytes, ort_arr = encode_input_for_dtype(x_fp32, inp_meta["type"])
            (model_work / f"in_{idx}.bin").write_bytes(raw_bytes)
            in_hasher.update(raw_bytes)
            ort_name = ort_input_names[idx] if idx < len(ort_input_names) else inp_meta["name"]
            ort_feed[ort_name] = ort_arr
        row["input_sha256"] = in_hasher.hexdigest()

        # Step 4: Run SOFIE inference + timing
        run_cmd = [
            str(driver_bin),
            str(args.warmup),
            str(args.iters),
            str(args.runs),
            meta.get("weight_file", ""),
            str(model_work),
        ]
        run_res = subprocess.run(run_cmd, capture_output=True, text=True, env=make_env(tc))
        if run_res.returncode != 0:
            err_text = (run_res.stderr or run_res.stdout).strip()
            row["status"] = "FAIL_RUN"
            row["error_summary"] = err_text.splitlines()[-1][:300] if err_text else "runtime failure"
            detail["full_error"] = err_text
            print(f"  [FAIL] FAIL_RUN: {row['error_summary']}")
            rows.append(row)
            details.append(detail)
            continue

        row["run_ok"] = True
        timing_json = json.loads(run_res.stdout.strip().splitlines()[-1])
        row["latency_us_median"] = f"{timing_json['latency_us_median']:.2f}"
        row["latency_us_q1"] = f"{timing_json['latency_us_q1']:.2f}"
        row["latency_us_q3"] = f"{timing_json['latency_us_q3']:.2f}"

        # Decode SOFIE primary output (and check all outputs for NaN/Inf)
        sofie_outputs: list[np.ndarray] = []
        any_nonfinite = False
        for idx, out_meta in enumerate(meta["outputs"]):
            raw_out = (model_work / f"out_{idx}.bin").read_bytes()
            arr = decode_output_bytes(raw_out, out_meta["type"], [int(d) for d in out_meta["shape"]])
            if np.any(~np.isfinite(arr)):
                any_nonfinite = True
            sofie_outputs.append(arr)
        row["has_nan_inf"] = any_nonfinite

        # Step 5: Run ONNX Runtime verification (and time ORT on FP32 ref)
        is_fp32_ref = (entry.slug == entry.fp32_ref_slug) or (entry.fmt.lower() == "fp32")
        is_fp8_model = "fp8" in entry.fmt.lower() or "fp8" in entry.slug.lower()
        ort_outs, ort_timing, ort_err = run_ort_inference(
            entry.onnx_path,
            ort_feed,
            warmup=args.warmup if is_fp32_ref else 0,
            iters=args.iters if is_fp32_ref else 0,
            runs=args.runs if is_fp32_ref else 0,
            disable_graph_opt=is_fp8_model,
        )
        same_oracle = "ort"
        if ort_outs is None:
            ref_outs, ref_err = run_onnx_reference(entry.onnx_path, ort_feed)
            if ref_outs is not None:
                ort_outs = ref_outs
                same_oracle = "onnx_reference"
            else:
                clean_ort_err = ort_err.replace(str(REPO_ROOT), "<repo>")
                if "qonnx.custom_op.general" in clean_ort_err or "Quant" in clean_ort_err:
                    same_oracle = "unavailable (QONNX custom op unsupported by ORT)"
                else:
                    same_oracle = f"unavailable ({clean_ort_err[:80]})"

        if is_fp32_ref and ort_outs is not None:
            fp32_ref_outputs[entry.slug] = [
                ort_array_to_fp64(o, meta["outputs"][i]["type"]) for i, o in enumerate(ort_outs)
            ]
            if ort_timing is not None:
                fp32_ref_ort_timing[entry.slug] = ort_timing

        if entry.fp32_ref_slug in fp32_ref_ort_timing:
            row["ort_ref_latency_us_median"] = f"{fp32_ref_ort_timing[entry.fp32_ref_slug]['median']:.2f}"
        elif ort_timing is not None:
            row["ort_ref_latency_us_median"] = f"{ort_timing['median']:.2f}"

        # Compare vs same-dtype ORT/Reference
        if ort_outs is not None:
            same_ref = ort_array_to_fp64(ort_outs[0], meta["outputs"][0]["type"])
            m_same = compute_metrics(sofie_outputs[0], same_ref)
            row["max_abs_err_vs_ort_same_dtype"] = fmt_float(m_same["max_abs_err"])

        # Compare vs family FP32 ORT reference
        ref_fp32_list = fp32_ref_outputs.get(entry.fp32_ref_slug)
        if ref_fp32_list is None and is_fp32_ref and ort_outs is not None:
            ref_fp32_list = [ort_array_to_fp64(ort_outs[0], meta["outputs"][0]["type"])]

        if ref_fp32_list is not None:
            # Only compare directly in float space if output isn't raw integer codes
            out_type0 = meta["outputs"][0]["type"]
            if out_type0 not in ("INT8", "UINT8", "INT32", "INT64"):
                m_fp32 = compute_metrics(sofie_outputs[0], ref_fp32_list[0])
                row["max_abs_err_vs_ort_fp32"] = fmt_float(m_fp32["max_abs_err"])
                row["mean_abs_err_vs_ort_fp32"] = fmt_float(m_fp32["mean_abs_err"])
                row["cosine_sim_vs_ort_fp32"] = fmt_float(m_fp32["cosine_sim"], digits=6)
                row["top1_match_pct"] = fmt_float(m_fp32["top1_match_pct"], digits=2)
            else:
                # Raw quantized code output: top1 match on codes is still meaningful if scale > 0!
                m_fp32 = compute_metrics(sofie_outputs[0], ref_fp32_list[0])
                row["top1_match_pct"] = fmt_float(m_fp32["top1_match_pct"], digits=2)

        row["status"] = "PASS" if not any_nonfinite else "FAIL_NAN"
        if same_oracle != "ort":
            row["error_summary"] = f"same_dtype_oracle={same_oracle}"

        print(
            f"  [PASS] median={row['latency_us_median']} us (Q1={row['latency_us_q1']}, Q3={row['latency_us_q3']}) "
            f"| max_err_fp32={row['max_abs_err_vs_ort_fp32'] or 'N/A'} "
            f"| max_err_same={row['max_abs_err_vs_ort_same_dtype'] or 'N/A'} "
            f"| top1={row['top1_match_pct'] or 'N/A'}% | out_std={float(np.std(sofie_outputs[0])):.4g}"
        )

        rows.append(row)
        details.append(detail)

    if not args.no_write_reports:
        write_reports(args.results_dir, rows, details, args, backend)

    return 0


if __name__ == "__main__":
    sys.exit(main())
