#!/usr/bin/env python3
"""Fetch, inspect, prepare, and validate CERN/HEP physics ONNX models for SOFIE.

Provenance categories (strictly distinguished in manifest.json):
  1. downloaded_cern_pretrained:
       Verbatim unmodified ONNX binaries downloaded from official CERN / HEP repositories
       (fastmachinelearning/qonnx_model_zoo, cms-data/RecoBTag-Combined) at pinned commits.
  2. derived_from_downloaded_cern_pretrained:
       Static-shape / precision-adapted ONNX variants built directly from the real pretrained
       weights of the downloaded CERN models (exact BN affine folding for CMS DeepAK8, exact
       dequantized pretrained weights for LHC Jet Tagger).
  3. exported_physics_architecture:
       Clean, deterministically trained (NumPy seed 433) HEP benchmark architectures matching
       standard CERN/LHC networks (ROOT TMVA SOFIE Higgs MLP; LHC Jet Conv1D + DeepSets)
       engineered to exercise every quantized/fused operator in SOFIE.

Usage:
  python prepare_models.py [--out-dir DIR] [--skip-download]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference


SEED = 433

QONNX_COMMIT = "704721e483e460d1cd99af0e18781718d9ca84f0"
CMS_COMMIT = "61611979ed56768b7afb696437c1e29ef2ebd9fc"

DOWNLOAD_SPECS = {
    "qkeras_jettagging_raw.onnx": {
        "repo": "https://github.com/fastmachinelearning/qonnx_model_zoo",
        "commit": QONNX_COMMIT,
        "repo_path": "models/JetTagging/QKeras_hls4ml_3layer/qkeras_jettagging.onnx",
        "url": (
            f"https://raw.githubusercontent.com/fastmachinelearning/qonnx_model_zoo/"
            f"{QONNX_COMMIT}/models/JetTagging/QKeras_hls4ml_3layer/qkeras_jettagging.onnx"
        ),
        "description": (
            "Real CERN/hls4ml 3-hidden-layer LHC 5-class jet tagger (16->64->32->32->5, "
            "76.2% accuracy on hls4ml_lhc_jets_hlf), QKeras->QONNX 6-bit export using legacy "
            "finn.custom_op.general domain."
        ),
        "compatibility_notes": (
            "Raw file uses legacy domain 'finn.custom_op.general' without opset_import and "
            "6-bit Quant nodes (unsigned 6-bit activations). SOFIE QonnxFrontend requires "
            "domain 'qonnx.custom_op.general' opset 1, and SelectGemmFamily selects signed 8-bit."
        ),
    },
    "cms_deepak8_raw.onnx": {
        "repo": "https://github.com/cms-data/RecoBTag-Combined",
        "commit": CMS_COMMIT,
        "repo_path": "DeepBoostedJet/V02/full/resnet.onnx",
        "url": (
            f"https://raw.githubusercontent.com/cms-data/RecoBTag-Combined/"
            f"{CMS_COMMIT}/DeepBoostedJet/V02/full/resnet.onnx"
        ),
        "description": (
            "Real CMS production DeepBoostedJet (DeepAK8) 17-class boosted jet ResNet1D "
            "(27 Conv, 24 BatchNorm, 10 residual Add, 2 GlobalAveragePool, 2 Gemm, Softmax)."
        ),
        "compatibility_notes": (
            "Raw file has dynamic batch dim 0, 1 inference-only Dropout node, and IR-6 "
            "initializers duplicated in graph.input. Derived cms_deepak8_*.onnx variants "
            "remove no-op Dropout, freeze B=4, and algebraically fold BN (eps=2e-5) into Mul+Add."
        ),
    },
    "cms_deepdoublex_bvl_raw.onnx": {
        "repo": "https://github.com/cms-data/RecoBTag-Combined",
        "commit": CMS_COMMIT,
        "repo_path": "DeepDoubleX/102X/V02/BvL.onnx",
        "url": (
            f"https://raw.githubusercontent.com/cms-data/RecoBTag-Combined/"
            f"{CMS_COMMIT}/DeepDoubleX/102X/V02/BvL.onnx"
        ),
        "description": (
            "Real CMS production DeepDoubleX H->bb vs QCD tagger (4 inputs, Conv + 3x GRU + Dense)."
        ),
        "compatibility_notes": (
            "Raw compatibility probe: dynamic batch dim 'N' and GRU operators (parsed by "
            "RModelParser_ONNX on CPU, but GRU lacks Alpaka GPU/CPU codegen in SOFIE)."
        ),
    },
    "cms_particlenet_ak4_hlt_raw.onnx": {
        "repo": "https://github.com/cms-data/RecoBTag-Combined",
        "commit": CMS_COMMIT,
        "repo_path": "HLT/ParticleNetAK4/V01/particle-net.onnx",
        "url": (
            f"https://raw.githubusercontent.com/cms-data/RecoBTag-Combined/"
            f"{CMS_COMMIT}/HLT/ParticleNetAK4/V01/particle-net.onnx"
        ),
        "description": (
            "Real CMS Run-3 HLT ParticleNet AK4 jet tagger (dynamic graph kNN EdgeConv GNN)."
        ),
        "compatibility_notes": (
            "Raw compatibility probe: dynamic dims ('N', 'n_pf', 'n_sv') and ConstantOfShape "
            "(unsupported in SOFIE RModelParser_ONNX)."
        ),
    },
}


# ---------------------------------------------------------------------------
# Tensor & quantization helpers matching SOFIE QuantizedModelGenerator.py
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, skip_if_exists: bool) -> None:
    if skip_if_exists and dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "SOFIE-ML4Science-ModelPrep/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)


def next_pow2(x: float) -> float:
    x = max(float(x), 2.0 ** -20)
    return float(2.0 ** math.ceil(math.log2(x)))


def int8_scale(max_abs: float, headroom: float = 115.0) -> float:
    """Power-of-two per-tensor symmetric INT8 scale with headroom below 127."""
    return next_pow2(max(max_abs, 1e-6) / headroom)


def fp8_scale(max_abs: float, headroom: float = 240.0) -> float:
    """Power-of-two per-tensor E4M3FN scale (max representable = 448)."""
    return next_pow2(max(max_abs, 1e-6) / headroom)


def scalar_f32(name: str, value: float) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(value, dtype=np.float32), name)


def scalar_i8(name: str, value: int) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(value, dtype=np.int8), name)


def scalar_fp8_zp(name: str = "fp8_zp") -> onnx.TensorProto:
    return helper.make_tensor(name, TensorProto.FLOAT8E4M3FN, [], np.zeros(1, dtype=np.uint8).tobytes(), raw=True)


def make_i8_tensor(name: str, arr: np.ndarray, scale: float) -> onnx.TensorProto:
    q = np.clip(np.rint(arr.astype(np.float64) / scale), -127, 127).astype(np.int8)
    return numpy_helper.from_array(q, name)


def make_i8_per_channel_tensor(
    name: str, scale_name: str, zp_name: str, arr: np.ndarray, headroom: float = 127.0, pow2: bool = False
) -> tuple[onnx.TensorProto, onnx.TensorProto, onnx.TensorProto]:
    """Per-output-channel (axis=0) symmetric signed INT8 weight tensor for SOFIE Conv/Gemm."""
    oc = arr.shape[0]
    flat = arr.reshape(oc, -1)
    ch_max = np.max(np.abs(flat), axis=1)
    if pow2:
        scales = np.array([next_pow2(max(float(m), 1e-6) / headroom) for m in ch_max], dtype=np.float32)
    else:
        scales = np.array([max(float(m), 1e-6) / headroom for m in ch_max], dtype=np.float32)
    bcast = scales.reshape([oc] + [1] * (arr.ndim - 1))
    q = np.clip(np.rint(arr.astype(np.float64) / bcast.astype(np.float64)), -127, 127).astype(np.int8)
    zps = np.zeros(oc, dtype=np.int8)
    return (
        numpy_helper.from_array(q, name),
        numpy_helper.from_array(scales, scale_name),
        numpy_helper.from_array(zps, zp_name),
    )


def make_fp8_tensor(name: str, arr: np.ndarray, scale: float) -> onnx.TensorProto:
    scaled = np.clip(arr.astype(np.float32) / np.float32(scale), -448.0, 448.0)
    codes = scaled.astype(ml_dtypes.float8_e4m3fn)
    return helper.make_tensor(
        name, TensorProto.FLOAT8E4M3FN, list(arr.shape), codes.view(np.uint8).tobytes(), raw=True
    )


def make_fp16_tensor(name: str, arr: np.ndarray) -> onnx.TensorProto:
    h = arr.astype(np.float16)
    return helper.make_tensor(name, TensorProto.FLOAT16, list(arr.shape), h.view(np.uint16).tobytes(), raw=True)


def make_bf16_tensor(name: str, arr: np.ndarray) -> onnx.TensorProto:
    b = arr.astype(ml_dtypes.bfloat16)
    return helper.make_tensor(name, TensorProto.BFLOAT16, list(arr.shape), b.view(np.uint16).tobytes(), raw=True)


def snap_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round float32 bias values to exact BF16 values so SOFIE matmulFp8Fp8 fires."""
    return arr.astype(ml_dtypes.bfloat16).astype(np.float32)


def make_model(
    name: str,
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto],
    opset: int,
    ir_version: int,
    extra_opsets: tuple[tuple[str, int], ...] = (),
) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    imports = [helper.make_opsetid("", opset)] + [helper.make_opsetid(d, v) for d, v in extra_opsets]
    model = helper.make_model(graph, opset_imports=imports)
    model.ir_version = ir_version
    onnx.checker.check_model(model)
    return model


def inspect_model_meta(path: Path) -> dict[str, Any]:
    m = onnx.load(str(path))
    init_names = {t.name for t in m.graph.initializer}
    inputs = []
    for vi in m.graph.input:
        if vi.name in init_names:
            continue
        dims = [d.dim_param if d.dim_param else int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
        inputs.append(
            {
                "name": vi.name,
                "dtype": TensorProto.DataType.Name(vi.type.tensor_type.elem_type),
                "shape": dims,
            }
        )
    outputs = []
    for vi in m.graph.output:
        dims = [d.dim_param if d.dim_param else int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
        outputs.append(
            {
                "name": vi.name,
                "dtype": TensorProto.DataType.Name(vi.type.tensor_type.elem_type),
                "shape": dims,
            }
        )
    ops = Counter((n.domain or "ai.onnx", n.op_type) for n in m.graph.node)
    ops_dict = {f"{dom}::{op}" if dom != "ai.onnx" else op: cnt for (dom, op), cnt in sorted(ops.items())}
    checker_ok = True
    checker_error = None
    try:
        onnx.checker.check_model(m)
    except Exception as e:
        checker_ok = False
        checker_error = str(e)
    return {
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "ir_version": int(m.ir_version),
        "opsets": [{o.domain or "ai.onnx": int(o.version)} for o in m.opset_import],
        "num_nodes": len(m.graph.node),
        "num_initializers": len(m.graph.initializer),
        "inputs": inputs,
        "outputs": outputs,
        "ops": ops_dict,
        "onnx_checker_ok": checker_ok,
        "onnx_checker_error": checker_error,
    }


def ort_run(path: Path, feed: dict[str, np.ndarray], disable_opt: bool = False) -> np.ndarray:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if disable_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess.run(None, feed)[0]


def compare_outputs(ref: np.ndarray, test: np.ndarray, is_binary_prob: bool = False) -> dict[str, Any]:
    diff = np.abs(ref.astype(np.float64) - test.astype(np.float64))
    ref_flat = ref.reshape(-1).astype(np.float64)
    test_flat = test.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(test_flat))
    cos = float(np.dot(ref_flat, test_flat) / denom) if denom > 0 else 0.0
    if is_binary_prob:
        top1 = float(np.mean((ref.reshape(-1) >= 0.5) == (test.reshape(-1) >= 0.5)) * 100.0)
    elif ref.ndim >= 2 and ref.shape[-1] > 1:
        top1 = float(np.mean(np.argmax(ref, axis=-1) == np.argmax(test, axis=-1)) * 100.0)
    else:
        top1 = 100.0
    return {
        "all_finite": bool(np.all(np.isfinite(test))),
        "nonzero_output": bool(np.max(np.abs(test)) > 1e-6),
        "max_abs_err_vs_fp32": round(float(diff.max()), 6),
        "mean_abs_err_vs_fp32": round(float(diff.mean()), 6),
        "cosine_sim_vs_fp32": round(cos, 6),
        "top1_match_pct_vs_fp32": round(top1, 2),
    }


# ---------------------------------------------------------------------------
# Generic MLP builders (shared by LHC Jet Tagger and ROOT Higgs MLP)
# ---------------------------------------------------------------------------


def build_mlp_variants(
    out_dir: Path,
    prefix: str,
    layers: list[tuple[np.ndarray, np.ndarray, str]],
    batch_size: int,
    calib_x: np.ndarray,
    include_qonnx: bool = False,
) -> dict[str, Path]:
    """Build FP32, QDQ INT8, QDQ FP8, Native FP16, Native BF16 (and optional QONNX INT8)
    for a feed-forward MLP. Each layer is (W_out_in [N, K], b [N], activation) where
    activation in {'relu', 'leaky_relu', 'sigmoid', 'softmax', 'none'}.
    """
    in_dim = layers[0][0].shape[1]
    out_dim = layers[-1][0].shape[0]

    # Collect activation ranges via exact FP32 forward pass on calib_x
    act_max: list[float] = [float(np.abs(calib_x).max())]
    pre_act_max: list[float] = []
    h = calib_x.astype(np.float32)
    for w, b, act in layers:
        z = h @ w.T + b
        pre_act_max.append(float(np.abs(z).max()))
        if act == "relu":
            h = np.maximum(z, 0.0)
        elif act == "leaky_relu":
            h = np.where(z >= 0.0, z, 0.125 * z)
        elif act == "sigmoid":
            h = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        elif act == "softmax":
            e = np.exp(z - z.max(axis=1, keepdims=True))
            h = e / e.sum(axis=1, keepdims=True)
        else:
            h = z
        act_max.append(float(np.abs(h).max()))

    paths: dict[str, Path] = {}

    # 1. FP32
    nodes, inits = [], []
    cur = "input"
    for i, (w, b, act) in enumerate(layers):
        wn, bn, gn = f"w{i}", f"b{i}", f"gemm{i}"
        inits.append(numpy_helper.from_array(w.astype(np.float32), wn))
        inits.append(numpy_helper.from_array(b.astype(np.float32), bn))
        is_last = i == len(layers) - 1
        out_g = "output" if (is_last and act == "none") else gn
        nodes.append(helper.make_node("Gemm", [cur, wn, bn], [out_g], name=f"gemm_{i}", alpha=1.0, beta=1.0, transB=1))
        cur = out_g
        if act != "none":
            out_a = "output" if is_last else f"act{i}"
            if act == "relu":
                nodes.append(helper.make_node("Relu", [cur], [out_a], name=f"relu_{i}"))
            elif act == "leaky_relu":
                nodes.append(helper.make_node("LeakyRelu", [cur], [out_a], name=f"lrelu_{i}", alpha=0.125))
            elif act == "sigmoid":
                nodes.append(helper.make_node("Sigmoid", [cur], [out_a], name=f"sigmoid_{i}"))
            elif act == "softmax":
                nodes.append(helper.make_node("Softmax", [cur], [out_a], name=f"softmax_{i}", axis=1))
            cur = out_a
    m_fp32 = make_model(
        f"{prefix}_fp32",
        nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, in_dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, out_dim])],
        inits,
        opset=19,
        ir_version=9,
    )
    p = out_dir / f"{prefix}_fp32.onnx"
    onnx.save(m_fp32, str(p))
    paths["fp32"] = p

    # 2. QDQ INT8 (per-tensor signed INT8; matches SOFIE PR #104 LeakyRelu/Sigmoid Q/DQ patterns)
    nodes, inits = [
        helper.make_node("QuantizeLinear", ["input", "s_in", "zp0"], ["in_q"], name="q_in"),
        helper.make_node("DequantizeLinear", ["in_q", "s_in", "zp0"], ["in_dq"], name="dq_in"),
    ], [
        scalar_i8("zp0", 0),
        scalar_f32("s_in", int8_scale(act_max[0])),
    ]
    cur = "in_dq"
    has_sig_zp = False
    for i, (w, b, act) in enumerate(layers):
        sw = int8_scale(float(np.abs(w).max()))
        wn, swn, wdq, bn, gn = f"w{i}_i8", f"s_w{i}", f"w{i}_dq", f"b{i}", f"gemm{i}"
        inits.append(make_i8_tensor(wn, w, sw))
        inits.append(scalar_f32(swn, sw))
        inits.append(numpy_helper.from_array(b.astype(np.float32), bn))
        nodes.append(helper.make_node("DequantizeLinear", [wn, swn, "zp0"], [wdq], name=f"dq_w{i}"))
        nodes.append(helper.make_node("Gemm", [cur, wdq, bn], [gn], name=f"gemm_{i}", alpha=1.0, beta=1.0, transB=1))
        is_last = i == len(layers) - 1
        if act == "relu":
            nodes.append(helper.make_node("Relu", [gn], [f"relu{i}"], name=f"relu_{i}"))
            so_name = f"s_a{i}"
            inits.append(scalar_f32(so_name, int8_scale(act_max[i + 1])))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [f"relu{i}", so_name, "zp0"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", so_name, "zp0"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
        elif act == "leaky_relu":
            sm_name, so_name = f"s_m{i}", f"s_a{i}"
            inits.append(scalar_f32(sm_name, int8_scale(pre_act_max[i])))
            inits.append(scalar_f32(so_name, int8_scale(act_max[i + 1])))
            nodes.append(helper.make_node("QuantizeLinear", [gn, sm_name, "zp0"], [f"m{i}_q"], name=f"q_m{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"m{i}_q", sm_name, "zp0"], [f"m{i}_dq"], name=f"dq_m{i}"))
            nodes.append(helper.make_node("LeakyRelu", [f"m{i}_dq"], [f"lrelu{i}"], name=f"lrelu_{i}", alpha=0.125))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [f"lrelu{i}", so_name, "zp0"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", so_name, "zp0"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
        elif act == "sigmoid":
            sm_name = f"s_m{i}"
            inits.append(scalar_f32(sm_name, int8_scale(pre_act_max[i])))
            if not has_sig_zp:
                inits.append(scalar_f32("s_sig", 1.0 / 256.0))
                inits.append(scalar_i8("zp_sig", -128))
                has_sig_zp = True
            nodes.append(helper.make_node("QuantizeLinear", [gn, sm_name, "zp0"], [f"m{i}_q"], name=f"q_m{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"m{i}_q", sm_name, "zp0"], [f"m{i}_dq"], name=f"dq_m{i}"))
            nodes.append(helper.make_node("Sigmoid", [f"m{i}_dq"], [f"sig{i}"], name=f"sigmoid_{i}"))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [f"sig{i}", "s_sig", "zp_sig"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", "s_sig", "zp_sig"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
        elif act == "softmax":
            sm_name = f"s_m{i}"
            inits.append(scalar_f32(sm_name, int8_scale(pre_act_max[i])))
            nodes.append(helper.make_node("QuantizeLinear", [gn, sm_name, "zp0"], [f"m{i}_q"], name=f"q_m{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"m{i}_q", sm_name, "zp0"], [f"m{i}_dq"], name=f"dq_m{i}"))
            out_a = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("Softmax", [f"m{i}_dq"], [out_a], name=f"softmax_{i}", axis=1))
            cur = out_a
        else:
            so_name = f"s_a{i}"
            inits.append(scalar_f32(so_name, int8_scale(act_max[i + 1])))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [gn, so_name, "zp0"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", so_name, "zp0"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
    m_i8 = make_model(
        f"{prefix}_qdq_int8",
        nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, in_dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, out_dim])],
        inits,
        opset=19,
        ir_version=9,
    )
    p = out_dir / f"{prefix}_qdq_int8.onnx"
    onnx.save(m_i8, str(p))
    paths["qdq_int8"] = p

    # 3. QDQ FP8 E4M3 (power-of-2 scales + BF16-exact bias so PR #105 matmulFp8Fp8 fires!)
    nodes, inits = [
        helper.make_node("QuantizeLinear", ["input", "s_in", "fp8_zp"], ["in_q"], name="q_in"),
        helper.make_node("DequantizeLinear", ["in_q", "s_in", "fp8_zp"], ["in_dq"], name="dq_in"),
    ], [
        scalar_fp8_zp("fp8_zp"),
        scalar_f32("s_in", fp8_scale(act_max[0])),
    ]
    cur = "in_dq"
    for i, (w, b, act) in enumerate(layers):
        sw = fp8_scale(float(np.abs(w).max()))
        wn, swn, wdq, bn, gn = f"w{i}_fp8", f"s_w{i}", f"w{i}_dq", f"b{i}", f"gemm{i}"
        inits.append(make_fp8_tensor(wn, w, sw))
        inits.append(scalar_f32(swn, sw))
        # BF16-exact bias enables direct matmulFp8Fp8 output fusion in SOFIE PR #105
        inits.append(numpy_helper.from_array(snap_bf16_f32(b), bn))
        nodes.append(helper.make_node("DequantizeLinear", [wn, swn, "fp8_zp"], [wdq], name=f"dq_w{i}"))
        nodes.append(helper.make_node("Gemm", [cur, wdq, bn], [gn], name=f"gemm_{i}", alpha=1.0, beta=1.0, transB=1))
        is_last = i == len(layers) - 1
        if act == "relu":
            nodes.append(helper.make_node("Relu", [gn], [f"relu{i}"], name=f"relu_{i}"))
            so_name = f"s_a{i}"
            inits.append(scalar_f32(so_name, fp8_scale(act_max[i + 1])))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [f"relu{i}", so_name, "fp8_zp"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", so_name, "fp8_zp"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
        elif act == "leaky_relu":
            nodes.append(helper.make_node("LeakyRelu", [gn], [f"lrelu{i}"], name=f"lrelu_{i}", alpha=0.125))
            so_name = f"s_a{i}"
            inits.append(scalar_f32(so_name, fp8_scale(act_max[i + 1])))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [f"lrelu{i}", so_name, "fp8_zp"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", so_name, "fp8_zp"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
        elif act == "sigmoid":
            out_a = "output" if is_last else f"sig{i}"
            nodes.append(helper.make_node("Sigmoid", [gn], [out_a], name=f"sigmoid_{i}"))
            cur = out_a
        elif act == "softmax":
            sm_name = f"s_m{i}"
            inits.append(scalar_f32(sm_name, fp8_scale(pre_act_max[i])))
            nodes.append(helper.make_node("QuantizeLinear", [gn, sm_name, "fp8_zp"], [f"m{i}_q"], name=f"q_m{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"m{i}_q", sm_name, "fp8_zp"], [f"m{i}_dq"], name=f"dq_m{i}"))
            out_a = "output" if is_last else f"a{i}"
            nodes.append(helper.make_node("Softmax", [f"m{i}_dq"], [out_a], name=f"softmax_{i}", axis=1))
            cur = out_a
        else:
            so_name = f"s_a{i}"
            inits.append(scalar_f32(so_name, fp8_scale(act_max[i + 1])))
            out_dq = "output" if is_last else f"a{i}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [gn, so_name, "fp8_zp"], [f"a{i}_q"], name=f"q_a{i}"))
            nodes.append(helper.make_node("DequantizeLinear", [f"a{i}_q", so_name, "fp8_zp"], [out_dq], name=f"dq_a{i}"))
            cur = out_dq
    m_fp8 = make_model(
        f"{prefix}_qdq_fp8",
        nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, in_dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, out_dim])],
        inits,
        opset=19,
        ir_version=9,
    )
    p = out_dir / f"{prefix}_qdq_fp8.onnx"
    onnx.save(m_fp8, str(p))
    paths["qdq_fp8"] = p

    # 4 & 5. Native FP16 and Native BF16 (FLOAT I/O with entry/exit Cast)
    for fmt_name, tp, make_t in [
        ("fp16", TensorProto.FLOAT16, make_fp16_tensor),
        ("bf16", TensorProto.BFLOAT16, make_bf16_tensor),
    ]:
        nodes = [helper.make_node("Cast", ["input"], ["in_lp"], name="cast_in", to=tp)]
        inits = []
        cur = "in_lp"
        for i, (w, b, act) in enumerate(layers):
            wn, bn, gn = f"w{i}", f"b{i}", f"gemm{i}"
            inits.append(make_t(wn, w))
            inits.append(make_t(bn, b))
            nodes.append(helper.make_node("Gemm", [cur, wn, bn], [gn], name=f"gemm_{i}", alpha=1.0, beta=1.0, transB=1))
            cur = gn
            if act == "relu":
                nodes.append(helper.make_node("Relu", [cur], [f"act{i}"], name=f"relu_{i}"))
                cur = f"act{i}"
            elif act == "leaky_relu":
                nodes.append(helper.make_node("LeakyRelu", [cur], [f"act{i}"], name=f"lrelu_{i}", alpha=0.125))
                cur = f"act{i}"
            elif act == "sigmoid":
                nodes.append(helper.make_node("Sigmoid", [cur], [f"act{i}"], name=f"sigmoid_{i}"))
                cur = f"act{i}"
            elif act == "softmax":
                nodes.append(helper.make_node("Softmax", [cur], [f"act{i}"], name=f"softmax_{i}", axis=1))
                cur = f"act{i}"
        nodes.append(helper.make_node("Cast", [cur], ["output"], name="cast_out", to=TensorProto.FLOAT))
        m_lp = make_model(
            f"{prefix}_{fmt_name}",
            nodes,
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, in_dim])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, out_dim])],
            inits,
            opset=21,
            ir_version=10,
        )
        p = out_dir / f"{prefix}_{fmt_name}.onnx"
        onnx.save(m_lp, str(p))
        paths[fmt_name] = p

    # 6. Optional QONNX (qonnx.custom_op.general opset 1, signed 8-bit)
    if include_qonnx:
        qdom = "qonnx.custom_op.general"
        nodes = [
            helper.make_node(
                "Quant",
                ["input", "s_in", "zp_f", "bits8"],
                ["in_q"],
                name="q_in",
                domain=qdom,
                narrow=0,
                rounding_mode="ROUND",
                signed=1,
            )
        ]
        inits = [
            scalar_f32("zp_f", 0.0),
            scalar_f32("bits8", 8.0),
            scalar_f32("s_in", int8_scale(act_max[0])),
        ]
        cur = "in_q"
        for i, (w, b, act) in enumerate(layers):
            sw = int8_scale(float(np.abs(w).max()))
            sb = int8_scale(max(float(np.abs(b).max()), 1e-4))
            wn, bn = f"W{i}", f"b{i}"
            swn, sbn = f"s_w{i}", f"s_b{i}"
            inits.extend(
                [
                    numpy_helper.from_array(w.astype(np.float32), wn),
                    numpy_helper.from_array(b.astype(np.float32), bn),
                    scalar_f32(swn, sw),
                    scalar_f32(sbn, sb),
                ]
            )
            nodes.append(
                helper.make_node(
                    "Quant", [wn, swn, "zp_f", "bits8"], [f"{wn}_q"], name=f"q_w{i}",
                    domain=qdom, narrow=0, rounding_mode="ROUND", signed=1,
                )
            )
            nodes.append(
                helper.make_node(
                    "Quant", [bn, sbn, "zp_f", "bits8"], [f"{bn}_q"], name=f"q_b{i}",
                    domain=qdom, narrow=0, rounding_mode="ROUND", signed=1,
                )
            )
            gn = f"gemm{i}"
            nodes.append(
                helper.make_node("Gemm", [cur, f"{wn}_q", f"{bn}_q"], [gn], name=f"gemm_{i}", alpha=1.0, beta=1.0, transB=1)
            )
            is_last = i == len(layers) - 1
            if act == "relu":
                sg = f"s_g{i}"
                sa = f"s_a{i}"
                inits.extend([scalar_f32(sg, int8_scale(pre_act_max[i])), scalar_f32(sa, int8_scale(act_max[i + 1]))])
                nodes.append(
                    helper.make_node(
                        "Quant", [gn, sg, "zp_f", "bits8"], [f"{gn}_q"], name=f"q_g{i}",
                        domain=qdom, narrow=0, rounding_mode="ROUND", signed=1,
                    )
                )
                nodes.append(helper.make_node("Relu", [f"{gn}_q"], [f"a{i}"], name=f"relu_{i}"))
                out_q = "output" if is_last else f"a{i}_q"
                nodes.append(
                    helper.make_node(
                        "Quant", [f"a{i}", sa, "zp_f", "bits8"], [out_q], name=f"q_a{i}",
                        domain=qdom, narrow=0, rounding_mode="ROUND", signed=1,
                    )
                )
                cur = out_q
            elif act == "softmax":
                sg = f"s_g{i}"
                inits.append(scalar_f32(sg, int8_scale(pre_act_max[i])))
                nodes.append(
                    helper.make_node(
                        "Quant", [gn, sg, "zp_f", "bits8"], [f"{gn}_q"], name=f"q_g{i}",
                        domain=qdom, narrow=0, rounding_mode="ROUND", signed=1,
                    )
                )
                out_a = "output" if is_last else f"a{i}"
                nodes.append(helper.make_node("Softmax", [f"{gn}_q"], [out_a], name=f"softmax_{i}", axis=1))
                cur = out_a
            else:
                sg = f"s_g{i}"
                inits.append(scalar_f32(sg, int8_scale(act_max[i + 1])))
                out_q = "output" if is_last else f"g{i}_q"
                nodes.append(
                    helper.make_node(
                        "Quant", [gn, sg, "zp_f", "bits8"], [out_q], name=f"q_g{i}",
                        domain=qdom, narrow=0, rounding_mode="ROUND", signed=1,
                    )
                )
                cur = out_q
        m_qonnx = make_model(
            f"{prefix}_qonnx_i8",
            nodes,
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, in_dim])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, out_dim])],
            inits,
            opset=21,
            ir_version=10,
            extra_opsets=((qdom, 1),),
        )
        p = out_dir / f"{prefix}_qonnx_i8.onnx"
        onnx.save(m_qonnx, str(p))
        paths["qonnx_i8"] = p

    return paths


# ---------------------------------------------------------------------------
# Family 1: Real CERN LHC Jet Tagger (from qkeras_jettagging.onnx)
# ---------------------------------------------------------------------------


def prepare_lhc_jet_tagger(out_dir: Path, raw_path: Path) -> tuple[dict[str, Path], dict[str, np.ndarray]]:
    m = onnx.load(str(raw_path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}

    def dequant_6s(x: np.ndarray, s: float = 0.03125) -> np.ndarray:
        return (np.clip(np.rint(x.astype(np.float64) / s), -32, 31) * s).astype(np.float32)

    # Original MatMul weights are [in, out]; Gemm transB=1 expects [out, in]
    layers = [
        (dequant_6s(inits["Quant_6_param0"]).T, dequant_6s(inits["Quant_7_param0"]), "relu"),
        (dequant_6s(inits["Quant_4_param0"]).T, dequant_6s(inits["Quant_5_param0"]), "relu"),
        (dequant_6s(inits["Quant_2_param0"]).T, dequant_6s(inits["Quant_3_param0"]), "relu"),
        (dequant_6s(inits["Quant_0_param0"]).T, dequant_6s(inits["Quant_1_param0"]), "softmax"),
    ]
    rng = np.random.default_rng(SEED)
    test_x = rng.standard_normal((64, 16)).astype(np.float32)
    paths = build_mlp_variants(out_dir, "lhc_jet_tagger", layers, batch_size=64, calib_x=test_x, include_qonnx=True)
    return paths, {"input": test_x}


# ---------------------------------------------------------------------------
# Family 2: Real CERN CMS DeepAK8 Boosted Jet ResNet1D
# ---------------------------------------------------------------------------


def _clean_cms_graph_fp32(raw_path: Path, batch_size: int = 1) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """Build an exact FP32 inference graph from CMS DeepBoostedJet ResNet:
      - removes inference no-op Dropout
      - freezes static batch_size
      - removes initializers from graph.input
      - algebraically folds BatchNormalization (preserving exact CMS eps=2e-5) into Mul + Add
    """
    raw = onnx.load(str(raw_path))
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in raw.graph.initializer}

    # Build remap for removed Dropout node
    remap: dict[str, str] = {}
    for n in raw.graph.node:
        if n.op_type == "Dropout":
            remap[n.output[0]] = n.input[0]

    def resolve(name: str) -> str:
        while name in remap:
            name = remap[name]
        return name

    new_nodes: list[onnx.NodeProto] = []
    new_inits: dict[str, np.ndarray] = {}

    for n in raw.graph.node:
        if n.op_type == "Dropout":
            continue
        if n.op_type == "BatchNormalization":
            x_in = resolve(n.input[0])
            y_out = n.output[0]
            eps = 1e-5
            for a in n.attribute:
                if a.name == "epsilon":
                    eps = float(a.f)
            gamma = inits[n.input[1]].astype(np.float64)
            beta = inits[n.input[2]].astype(np.float64)
            mean = inits[n.input[3]].astype(np.float64)
            var = inits[n.input[4]].astype(np.float64)
            scale = (gamma / np.sqrt(var + eps)).astype(np.float32).reshape(1, -1, 1, 1)
            shift = (beta - mean * (gamma / np.sqrt(var + eps))).astype(np.float32).reshape(1, -1, 1, 1)
            s_name = f"{y_out}_bn_scale"
            b_name = f"{y_out}_bn_shift"
            m_out = f"{y_out}_bn_mul"
            new_inits[s_name] = scale
            new_inits[b_name] = shift
            new_nodes.append(helper.make_node("Mul", [x_in, s_name], [m_out], name=f"{y_out}_mul"))
            new_nodes.append(helper.make_node("Add", [m_out, b_name], [y_out], name=f"{y_out}_add"))
        else:
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            ins = [resolve(x) for x in n.input]
            for inp in ins:
                if inp in inits and inp not in new_inits:
                    new_inits[inp] = inits[inp]
            new_nodes.append(helper.make_node(n.op_type, ins, list(n.output), name=n.name, **attrs))

    inputs = [
        helper.make_tensor_value_info("pfcand", TensorProto.FLOAT, [batch_size, 42, 100, 1]),
        helper.make_tensor_value_info("sv", TensorProto.FLOAT, [batch_size, 15, 7, 1]),
    ]
    outputs = [helper.make_tensor_value_info("softmax", TensorProto.FLOAT, [batch_size, 17])]
    init_protos = [numpy_helper.from_array(v, k) for k, v in new_inits.items()]
    model = make_model("cms_deepak8_fp32", new_nodes, inputs, outputs, init_protos, opset=19, ir_version=9)

    # Physics-scaled inputs matched to CMS's empirical BN input feature means and stds
    pf_mean = inits["pfcand_bn_data_moving_mean"].reshape(1, 42, 1, 1)
    pf_std = np.sqrt(inits["pfcand_bn_data_moving_var"] + 2e-5).reshape(1, 42, 1, 1)
    sv_mean = inits["sv_bn_data_moving_mean"].reshape(1, 15, 1, 1)
    sv_std = np.sqrt(inits["sv_bn_data_moving_var"] + 2e-5).reshape(1, 15, 1, 1)
    rng = np.random.default_rng(SEED)
    feed = {
        "pfcand": (pf_mean + 0.35 * pf_std * rng.standard_normal((batch_size, 42, 100, 1))).astype(np.float32),
        "sv": (sv_mean + 0.35 * sv_std * rng.standard_normal((batch_size, 15, 7, 1))).astype(np.float32),
    }
    return model, feed


def _collect_tensor_max_abs(fp32_model: onnx.ModelProto, feed: dict[str, np.ndarray]) -> dict[str, float]:
    """Run ORT with every intermediate node output exposed to calibrate per-tensor scales."""
    probe = onnx.ModelProto()
    probe.CopyFrom(fp32_model)
    probe = shape_inference.infer_shapes(probe)
    existing_out = {o.name for o in probe.graph.output}
    vis = {v.name: v for v in list(probe.graph.value_info) + list(probe.graph.input) + list(probe.graph.output)}
    names = []
    for n in probe.graph.node:
        for o in n.output:
            if o not in existing_out and o in vis:
                probe.graph.output.append(vis[o])
                existing_out.add(o)
                names.append(o)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(probe.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
    outs = sess.run(None, feed)
    max_abs: dict[str, float] = {k: float(np.abs(v).max()) for k, v in feed.items()}
    for vi, arr in zip(probe.graph.output, outs):
        max_abs[vi.name] = float(np.abs(arr).max())
    return max_abs


def prepare_cms_deepak8(out_dir: Path, raw_path: Path) -> tuple[dict[str, Path], dict[str, np.ndarray], float]:
    cms_batch = 4
    fp32_model, feed = _clean_cms_graph_fp32(raw_path, batch_size=cms_batch)
    p_fp32 = out_dir / "cms_deepak8_fp32.onnx"
    onnx.save(fp32_model, str(p_fp32))

    # Verify exact algebraic equivalence against unmodified CMS DeepAK8 raw binary
    ref_raw = ort_run(raw_path, feed)
    ref_clean = ort_run(p_fp32, feed)
    bn_fold_err = float(np.max(np.abs(ref_raw - ref_clean)))

    # Calibrate intermediate activation ranges on the physics-scaled batch + extra samples
    raw = onnx.load(str(raw_path))
    raw_inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in raw.graph.initializer}
    pf_mean = raw_inits["pfcand_bn_data_moving_mean"].reshape(1, 42, 1, 1)
    pf_std = np.sqrt(raw_inits["pfcand_bn_data_moving_var"] + 2e-5).reshape(1, 42, 1, 1)
    sv_mean = raw_inits["sv_bn_data_moving_mean"].reshape(1, 15, 1, 1)
    sv_std = np.sqrt(raw_inits["sv_bn_data_moving_var"] + 2e-5).reshape(1, 15, 1, 1)
    rng = np.random.default_rng(SEED + 1)
    max_abs = _collect_tensor_max_abs(fp32_model, feed)
    for _ in range(2):
        cfeed = {
            "pfcand": (pf_mean + 0.35 * pf_std * rng.standard_normal((cms_batch, 42, 100, 1))).astype(np.float32),
            "sv": (sv_mean + 0.35 * sv_std * rng.standard_normal((cms_batch, 15, 7, 1))).astype(np.float32),
        }
        cur_m = _collect_tensor_max_abs(fp32_model, cfeed)
        for k, v in cur_m.items():
            max_abs[k] = max(max_abs.get(k, 0.0), v)

    fp32_inits = {t.name: numpy_helper.to_array(t) for t in fp32_model.graph.initializer}
    paths: dict[str, Path] = {"fp32": p_fp32}

    # Native FP16 and Native BF16 (FLOAT I/O with entry/exit Cast)
    for fmt_name, tp, make_t in [
        ("fp16", TensorProto.FLOAT16, make_fp16_tensor),
        ("bf16", TensorProto.BFLOAT16, make_bf16_tensor),
    ]:
        nodes = [
            helper.make_node("Cast", ["pfcand"], ["pfcand_lp"], name="cast_pfcand", to=tp),
            helper.make_node("Cast", ["sv"], ["sv_lp"], name="cast_sv", to=tp),
        ]
        inits_lp = [make_t(k, v) for k, v in fp32_inits.items()]
        for n in fp32_model.graph.node:
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            ins = ["pfcand_lp" if x == "pfcand" else ("sv_lp" if x == "sv" else x) for x in n.input]
            outs = ["softmax_lp" if y == "softmax" else y for y in n.output]
            nodes.append(helper.make_node(n.op_type, ins, outs, name=n.name, **attrs))
        nodes.append(helper.make_node("Cast", ["softmax_lp"], ["softmax"], name="cast_out", to=TensorProto.FLOAT))
        m_lp = make_model(
            f"cms_deepak8_{fmt_name}",
            nodes,
            [
                helper.make_tensor_value_info("pfcand", TensorProto.FLOAT, [cms_batch, 42, 100, 1]),
                helper.make_tensor_value_info("sv", TensorProto.FLOAT, [cms_batch, 15, 7, 1]),
            ],
            [helper.make_tensor_value_info("softmax", TensorProto.FLOAT, [cms_batch, 17])],
            inits_lp,
            opset=21,
            ir_version=10,
        )
        p = out_dir / f"cms_deepak8_{fmt_name}.onnx"
        onnx.save(m_lp, str(p))
        paths[fmt_name] = p

    # QDQ INT8 and QDQ FP8 E4M3 (quantize all 27 Conv, 2 GlobalAveragePool, and 2 Gemm layers)
    for fmt_name, is_fp8 in [("qdq_int8", False), ("qdq_fp8", True)]:
        q_nodes: list[onnx.NodeProto] = []
        q_inits: list[onnx.TensorProto] = []
        added_inits: set[str] = set()
        zp_name = "fp8_zp" if is_fp8 else "zp0"
        q_inits.append(scalar_fp8_zp(zp_name) if is_fp8 else scalar_i8(zp_name, 0))
        added_inits.add(zp_name)

        def add_scale(name: str, val: float) -> str:
            if name not in added_inits:
                q_inits.append(scalar_f32(name, val))
                added_inits.add(name)
            return name

        def qdq_pair(tensor_name: str, tag: str, scale_val: float) -> str:
            sn = add_scale(f"s_{tag}", scale_val)
            qn, dqn = f"{tag}_q", f"{tag}_dq"
            q_nodes.append(helper.make_node("QuantizeLinear", [tensor_name, sn, zp_name], [qn], name=f"q_{tag}"))
            q_nodes.append(helper.make_node("DequantizeLinear", [qn, sn, zp_name], [dqn], name=f"dq_{tag}"))
            return dqn

        def cms_scale_fn(m_val: float) -> float:
            if is_fp8:
                return fp8_scale(m_val)
            return float(max(m_val, 1e-6) / 127.0)

        scale_fn = cms_scale_fn

        # Map original tensor name -> current tensor name (keeps BN/Add float, quantizes Conv/GAP/Gemm)
        tmap: dict[str, str] = {}

        def get_t(name: str) -> str:
            return tmap.get(name, name)

        # Ensure non-quantized float initializers (BN Mul/Add) are added
        for k, v in fp32_inits.items():
            if k.endswith("_bn_scale") or k.endswith("_bn_shift"):
                q_inits.append(numpy_helper.from_array(v.astype(np.float32), k))
                added_inits.add(k)

        for idx, n in enumerate(fp32_model.graph.node):
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            if n.op_type in ("Conv", "Gemm"):
                x_orig = n.input[0]
                w_orig = n.input[1]
                x_cur = get_t(x_orig)
                sx = scale_fn(max_abs.get(x_orig, 1.0))
                x_dq = qdq_pair(x_cur, f"n{idx}_x", sx)
                w_arr = fp32_inits[w_orig]
                wq_name = f"{w_orig}_q"
                wdq_name = f"n{idx}_wdq"
                if is_fp8:
                    sw = fp8_scale(float(np.abs(w_arr).max()))
                    sw_name = add_scale(f"s_{w_orig}", sw)
                    if wq_name not in added_inits:
                        q_inits.append(make_fp8_tensor(wq_name, w_arr, sw))
                        added_inits.add(wq_name)
                    q_nodes.append(
                        helper.make_node("DequantizeLinear", [wq_name, sw_name, zp_name], [wdq_name], name=f"dq_w{idx}")
                    )
                else:
                    # Per-output-channel (axis=0) symmetric INT8 avoids outlier crushing in CMS DeepAK8
                    sw_name = f"s_{w_orig}"
                    zw_name = f"z_{w_orig}"
                    if wq_name not in added_inits:
                        wt, st, zt = make_i8_per_channel_tensor(wq_name, sw_name, zw_name, w_arr)
                        q_inits.extend([wt, st, zt])
                        added_inits.update({wq_name, sw_name, zw_name})
                    q_nodes.append(
                        helper.make_node(
                            "DequantizeLinear", [wq_name, sw_name, zw_name], [wdq_name], name=f"dq_w{idx}", axis=0
                        )
                    )
                ins = [x_dq, wdq_name]
                if len(n.input) >= 3:
                    b_orig = n.input[2]
                    if b_orig not in added_inits:
                        b_arr = snap_bf16_f32(fp32_inits[b_orig]) if is_fp8 else fp32_inits[b_orig].astype(np.float32)
                        q_inits.append(numpy_helper.from_array(b_arr, b_orig))
                        added_inits.add(b_orig)
                    ins.append(b_orig)
                y_orig = n.output[0]
                q_nodes.append(helper.make_node(n.op_type, ins, [y_orig], name=n.name, **attrs))
                # Trailing Q/DQ on Gemm/Conv output for FP8 direct output / INT8 quantized carrier
                if n.op_type == "Gemm" and y_orig == "fc1_fc":
                    # Leave Relu immediately after fc1_fc so Relu absorbs before trailing Q/DQ
                    tmap[y_orig] = y_orig
                else:
                    sy = scale_fn(max_abs.get(y_orig, 1.0))
                    tmap[y_orig] = qdq_pair(y_orig, f"n{idx}_y", sy)
            elif n.op_type == "GlobalAveragePool":
                x_orig = n.input[0]
                y_orig = n.output[0]
                s_pool = scale_fn(max(max_abs.get(x_orig, 1.0), max_abs.get(y_orig, 1.0)))
                x_dq = qdq_pair(get_t(x_orig), f"n{idx}_px", s_pool)
                q_nodes.append(helper.make_node("GlobalAveragePool", [x_dq], [y_orig], name=n.name))
                tmap[y_orig] = qdq_pair(y_orig, f"n{idx}_py", s_pool)
            elif n.op_type == "Relu" and n.input[0] == "fc1_fc":
                y_orig = n.output[0]
                q_nodes.append(helper.make_node("Relu", [get_t(n.input[0])], [y_orig], name=n.name))
                sy = scale_fn(max_abs.get(y_orig, 1.0))
                tmap[y_orig] = qdq_pair(y_orig, f"n{idx}_relu", sy)
            else:
                ins = [get_t(x) for x in n.input]
                q_nodes.append(helper.make_node(n.op_type, ins, list(n.output), name=n.name, **attrs))
                tmap[n.output[0]] = n.output[0]

        m_q = make_model(
            f"cms_deepak8_{fmt_name}",
            q_nodes,
            [
                helper.make_tensor_value_info("pfcand", TensorProto.FLOAT, [cms_batch, 42, 100, 1]),
                helper.make_tensor_value_info("sv", TensorProto.FLOAT, [cms_batch, 15, 7, 1]),
            ],
            [helper.make_tensor_value_info("softmax", TensorProto.FLOAT, [cms_batch, 17])],
            q_inits,
            opset=19,
            ir_version=9,
        )
        p = out_dir / f"cms_deepak8_{fmt_name}.onnx"
        onnx.save(m_q, str(p))
        paths[fmt_name] = p

    return paths, feed, bn_fold_err


# ---------------------------------------------------------------------------
# Family 3: CERN ROOT Higgs Boson Classifier MLP (7 -> 64 -> 64 -> 1 + Sigmoid)
# ---------------------------------------------------------------------------


def train_and_prepare_higgs_mlp(out_dir: Path) -> tuple[dict[str, Path], dict[str, np.ndarray], float]:
    """Train exact CERN ROOT TMVA_SOFIE_PyTorch_HiggsModel architecture
    (7 invariant-mass observables -> 64 ReLU -> 64 ReLU -> 1 Sigmoid)
    deterministically in NumPy (seed 433) on a realistic synthetic Higgs vs. ttbar
    invariant-mass separation dataset.
    """
    rng = np.random.default_rng(SEED)
    n_train, n_test = 2048, 64
    # 7 invariant-mass observables: m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb
    # Signal peaks near m_H ~ 1.0 (normalized 125 GeV); background shifted in m_bb/m_wwbb/m_jjj
    sig_mu = np.array([1.05, 1.02, 1.04, 0.96, 0.88, 0.98, 0.92], dtype=np.float32)
    bkg_mu = np.array([0.85, 1.18, 1.01, 1.12, 1.24, 1.15, 1.16], dtype=np.float32)
    sig_sd = np.array([0.28, 0.25, 0.18, 0.22, 0.22, 0.24, 0.22], dtype=np.float32)
    bkg_sd = np.array([0.32, 0.30, 0.20, 0.28, 0.30, 0.28, 0.28], dtype=np.float32)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        half = n // 2
        xs = sig_mu + sig_sd * rng.standard_normal((half, 7)).astype(np.float32)
        xb = bkg_mu + bkg_sd * rng.standard_normal((n - half, 7)).astype(np.float32)
        # Add realistic nonlinear mass correlation (m_wwbb depends on m_bb and m_jlv)
        xs[:, 6] += 0.20 * (xs[:, 4] - 0.88) ** 2
        xb[:, 6] -= 0.15 * (xb[:, 4] - 1.24) * (xb[:, 3] - 1.12)
        x = np.vstack([xs, xb]).astype(np.float32)
        y = np.concatenate([np.ones(half), np.zeros(n - half)]).astype(np.float32).reshape(-1, 1)
        perm = rng.permutation(n)
        return x[perm], y[perm]

    x_tr, y_tr = sample(n_train)
    x_te, y_te = sample(n_test)

    # Xavier init
    w0 = (rng.standard_normal((64, 7)) * math.sqrt(2.0 / 7)).astype(np.float32)
    b0 = np.zeros(64, dtype=np.float32)
    w1 = (rng.standard_normal((64, 64)) * math.sqrt(2.0 / 64)).astype(np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    w2 = (rng.standard_normal((1, 64)) * math.sqrt(1.0 / 64)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)

    # Mini-batch SGD with momentum (BCE loss)
    params = [w0, b0, w1, b1, w2, b2]
    vel = [np.zeros_like(p) for p in params]
    lr, mom, bs = 0.04, 0.9, 64
    for _ in range(35):
        perm = rng.permutation(n_train)
        for s in range(0, n_train, bs):
            idx = perm[s : s + bs]
            xb, yb = x_tr[idx], y_tr[idx]
            z0 = xb @ w0.T + b0
            a0 = np.maximum(z0, 0.0)
            z1 = a0 @ w1.T + b1
            a1 = np.maximum(z1, 0.0)
            z2 = a1 @ w2.T + b2
            p = 1.0 / (1.0 + np.exp(-np.clip(z2, -40.0, 40.0)))
            dz2 = (p - yb) / len(idx)
            dw2 = dz2.T @ a1
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ w2
            dz1 = da1 * (z1 > 0.0)
            dw1 = dz1.T @ a0
            db1 = dz1.sum(axis=0)
            da0 = dz1 @ w1
            dz0 = da0 * (z0 > 0.0)
            dw0 = dz0.T @ xb
            db0 = dz0.sum(axis=0)
            for k, g in enumerate([dw0, db0, dw1, db1, dw2, db2]):
                vel[k] = mom * vel[k] - lr * g
                params[k] += vel[k]

    # Evaluate test accuracy
    a0 = np.maximum(x_te @ w0.T + b0, 0.0)
    a1 = np.maximum(a0 @ w1.T + b1, 0.0)
    probs = 1.0 / (1.0 + np.exp(-(a1 @ w2.T + b2)))
    acc = float(np.mean((probs >= 0.5) == (y_te >= 0.5)) * 100.0)

    layers = [(w0, b0, "relu"), (w1, b1, "relu"), (w2, b2, "sigmoid")]
    paths = build_mlp_variants(out_dir, "higgs_mlp", layers, batch_size=64, calib_x=x_te, include_qonnx=False)
    return paths, {"input": x_te}, acc


# ---------------------------------------------------------------------------
# Family 4: LHC Jet Constituent Conv1D + DeepSets Tagger ([16, 16, 32] -> [16, 5])
# Exercises EVERY team PR:
#   #104 LeakyRelu + Sigmoid, #105 FP8 matmulFp8Fp8, #108 ReduceMean,
#   #109 MaxPool, #110 BF16 + CPU Alpaka
# ---------------------------------------------------------------------------


def _conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int = 1) -> np.ndarray:
    n, ic, length = x.shape
    oc, _, k = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=2)  # [N, IC, L_out, K]
    out = np.einsum("nclk,ock->nol", cols, w, optimize=True) + b.reshape(1, oc, 1)
    return out.astype(np.float32)


def _maxpool1d_np(x: np.ndarray) -> np.ndarray:
    n, c, length = x.shape
    return x.reshape(n, c, length // 2, 2).max(axis=3)


def train_and_prepare_jet_conv_deepsets(out_dir: Path) -> tuple[dict[str, Path], dict[str, np.ndarray], float]:
    """Deterministic HEP jet-constituent Conv1D + MaxPool1D + ReduceMean + MLP tagger."""
    rng = np.random.default_rng(SEED)
    b_size, c_in, seq_len, n_cls = 16, 16, 32, 5

    # Synthetic 5-class jet constituent patterns (distinct spectral/multiplicity profiles per jet flavor)
    class_templates = rng.standard_normal((n_cls, c_in, seq_len)).astype(np.float32) * 0.65
    for c in range(n_cls):
        # Localized constituent sub-jet clusters (like 2-prong W/Z, 3-prong top, wide gluon, narrow quark)
        center = (c * 6 + 4) % seq_len
        pos = np.arange(seq_len)
        env = np.exp(-0.5 * ((pos - center) / (2.5 + 0.8 * c)) ** 2).astype(np.float32)
        class_templates[c, c * 3 : c * 3 + 3, :] += 1.4 * env

    def make_batch(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n) % n_cls
        rng.shuffle(y)
        x = class_templates[y] + rng.standard_normal((n, c_in, seq_len)).astype(np.float32) * 0.45
        return x.astype(np.float32), y

    x_tr, y_tr = make_batch(320)
    x_te, y_te = make_batch(b_size)

    # Well-conditioned convolutional feature extractor + trained DeepSets classification head
    wc1 = (rng.standard_normal((32, 16, 3)) * math.sqrt(2.0 / (16 * 3))).astype(np.float32)
    bc1 = (rng.standard_normal(32) * 0.05).astype(np.float32)
    wc2 = (rng.standard_normal((64, 32, 3)) * math.sqrt(2.0 / (32 * 3))).astype(np.float32)
    bc2 = (rng.standard_normal(64) * 0.05).astype(np.float32)

    def extract_features(x: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        c1 = _conv1d_np(x, wc1, bc1, pad=1)
        lr1 = np.where(c1 >= 0.0, c1, 0.125 * c1)
        mp1 = _maxpool1d_np(lr1)
        c2 = _conv1d_np(mp1, wc2, bc2, pad=1)
        r2 = np.maximum(c2, 0.0)
        red = r2.mean(axis=2)  # [N, 64]
        stats = {
            "x": float(np.abs(x).max()),
            "c1": float(np.abs(c1).max()),
            "lr1": float(np.abs(lr1).max()),
            "mp1": float(np.abs(mp1).max()),
            "c2": float(np.abs(c2).max()),
            "r2": float(np.abs(r2).max()),
            "red": float(np.abs(red).max()),
        }
        return red, stats

    f_tr, _ = extract_features(x_tr)
    f_te, stats = extract_features(x_te)

    # Train 2-layer head (64 -> 32 LeakyRelu(0.125) -> 5 Sigmoid) with Adam + L2 reg
    wg1 = (rng.standard_normal((32, 64)) * math.sqrt(2.0 / 64) * 0.5).astype(np.float32)
    bg1 = np.zeros(32, dtype=np.float32)
    wg2 = (rng.standard_normal((n_cls, 32)) * math.sqrt(1.0 / 32) * 0.5).astype(np.float32)
    bg2 = np.zeros(n_cls, dtype=np.float32)
    y_oh = np.eye(n_cls, dtype=np.float32)[y_tr]

    params = [wg1, bg1, wg2, bg2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    lr_adam, beta1, beta2, eps_adam, wd = 0.015, 0.9, 0.999, 1e-8, 1e-3
    for step in range(1, 220):
        z1 = f_tr @ wg1.T + bg1
        a1 = np.where(z1 >= 0.0, z1, 0.125 * z1)
        z2 = a1 @ wg2.T + bg2
        p = 1.0 / (1.0 + np.exp(-np.clip(z2, -30.0, 30.0)))
        dz2 = (p - y_oh) / len(f_tr)
        dw2 = dz2.T @ a1 + wd * wg2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ wg2
        dz1 = da1 * np.where(z1 >= 0.0, 1.0, 0.125)
        dw1 = dz1.T @ f_tr + wd * wg1
        db1 = dz1.sum(axis=0)
        for k, g in enumerate([dw1, db1, dw2, db2]):
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g * g)
            mh = m_adam[k] / (1.0 - beta1 ** step)
            vh = v_adam[k] / (1.0 - beta2 ** step)
            params[k] -= lr_adam * mh / (np.sqrt(vh) + eps_adam)

    z1_te = f_te @ wg1.T + bg1
    a1_te = np.where(z1_te >= 0.0, z1_te, 0.125 * z1_te)
    z2_te = a1_te @ wg2.T + bg2
    p_te = 1.0 / (1.0 + np.exp(-np.clip(z2_te, -30.0, 30.0)))
    acc = float(np.mean(np.argmax(p_te, axis=1) == y_te) * 100.0)
    stats["g1"] = float(np.abs(z1_te).max())
    stats["a1"] = float(np.abs(a1_te).max())
    stats["g2"] = float(np.abs(z2_te).max())
    stats["out"] = float(np.abs(p_te).max())

    axes_init = numpy_helper.from_array(np.array([2], dtype=np.int64), "reduce_axes")
    in_vi = [helper.make_tensor_value_info("input", TensorProto.FLOAT, [b_size, c_in, seq_len])]
    out_vi = [helper.make_tensor_value_info("output", TensorProto.FLOAT, [b_size, n_cls])]
    paths: dict[str, Path] = {}

    # 1. FP32
    m_fp32 = make_model(
        "lhc_jet_conv_deepsets_fp32",
        [
            helper.make_node("Conv", ["input", "wc1", "bc1"], ["c1"], name="conv1", kernel_shape=[3], pads=[1, 1], strides=[1]),
            helper.make_node("LeakyRelu", ["c1"], ["lr1"], name="lrelu1", alpha=0.125),
            helper.make_node("MaxPool", ["lr1"], ["mp1"], name="maxpool1", kernel_shape=[2], strides=[2]),
            helper.make_node("Conv", ["mp1", "wc2", "bc2"], ["c2"], name="conv2", kernel_shape=[3], pads=[1, 1], strides=[1]),
            helper.make_node("Relu", ["c2"], ["r2"], name="relu2"),
            helper.make_node("ReduceMean", ["r2", "reduce_axes"], ["red"], name="reduce_mean", keepdims=0),
            helper.make_node("Gemm", ["red", "wg1", "bg1"], ["g1"], name="gemm1", alpha=1.0, beta=1.0, transB=1),
            helper.make_node("LeakyRelu", ["g1"], ["a1"], name="lrelu2", alpha=0.125),
            helper.make_node("Gemm", ["a1", "wg2", "bg2"], ["g2"], name="gemm2", alpha=1.0, beta=1.0, transB=1),
            helper.make_node("Sigmoid", ["g2"], ["output"], name="sigmoid_out"),
        ],
        in_vi,
        out_vi,
        [
            numpy_helper.from_array(wc1, "wc1"),
            numpy_helper.from_array(bc1, "bc1"),
            numpy_helper.from_array(wc2, "wc2"),
            numpy_helper.from_array(bc2, "bc2"),
            axes_init,
            numpy_helper.from_array(wg1, "wg1"),
            numpy_helper.from_array(bg1, "bg1"),
            numpy_helper.from_array(wg2, "wg2"),
            numpy_helper.from_array(bg2, "bg2"),
        ],
        opset=19,
        ir_version=9,
    )
    p = out_dir / "lhc_jet_conv_deepsets_fp32.onnx"
    onnx.save(m_fp32, str(p))
    paths["fp32"] = p

    # 2. QDQ INT8 (exercises fused Conv+LeakyRelu, MaxPool, ReduceMean, Gemm+LeakyRelu, Gemm+Sigmoid!)
    s_in = int8_scale(stats["x"])
    s_wc1 = int8_scale(float(np.abs(wc1).max()))
    s_c1 = int8_scale(stats["c1"])
    s_mp = int8_scale(max(stats["lr1"], stats["mp1"]))
    s_wc2 = int8_scale(float(np.abs(wc2).max()))
    s_red = int8_scale(max(stats["r2"], stats["red"]))
    s_wg1 = int8_scale(float(np.abs(wg1).max()))
    s_g1 = int8_scale(stats["g1"])
    s_a1 = int8_scale(stats["a1"])
    s_wg2 = int8_scale(float(np.abs(wg2).max()))
    s_g2 = int8_scale(stats["g2"])
    m_i8 = make_model(
        "lhc_jet_conv_deepsets_qdq_int8",
        [
            helper.make_node("QuantizeLinear", ["input", "s_in", "zp0"], ["in_q"], name="q_in"),
            helper.make_node("DequantizeLinear", ["in_q", "s_in", "zp0"], ["in_dq"], name="dq_in"),
            helper.make_node("DequantizeLinear", ["wc1_i8", "s_wc1", "zp0"], ["wc1_dq"], name="dq_wc1"),
            helper.make_node("Conv", ["in_dq", "wc1_dq", "bc1"], ["c1"], name="conv1", kernel_shape=[3], pads=[1, 1], strides=[1]),
            helper.make_node("QuantizeLinear", ["c1", "s_c1", "zp0"], ["c1_q"], name="q_c1"),
            helper.make_node("DequantizeLinear", ["c1_q", "s_c1", "zp0"], ["c1_dq"], name="dq_c1"),
            helper.make_node("LeakyRelu", ["c1_dq"], ["lr1"], name="lrelu1", alpha=0.125),
            helper.make_node("QuantizeLinear", ["lr1", "s_mp", "zp0"], ["lr1_q"], name="q_lr1"),
            helper.make_node("DequantizeLinear", ["lr1_q", "s_mp", "zp0"], ["lr1_dq"], name="dq_lr1"),
            helper.make_node("MaxPool", ["lr1_dq"], ["mp1"], name="maxpool1", kernel_shape=[2], strides=[2]),
            helper.make_node("QuantizeLinear", ["mp1", "s_mp", "zp0"], ["mp1_q"], name="q_mp1"),
            helper.make_node("DequantizeLinear", ["mp1_q", "s_mp", "zp0"], ["mp1_dq"], name="dq_mp1"),
            helper.make_node("DequantizeLinear", ["wc2_i8", "s_wc2", "zp0"], ["wc2_dq"], name="dq_wc2"),
            helper.make_node("Conv", ["mp1_dq", "wc2_dq", "bc2"], ["c2"], name="conv2", kernel_shape=[3], pads=[1, 1], strides=[1]),
            helper.make_node("Relu", ["c2"], ["r2"], name="relu2"),
            helper.make_node("QuantizeLinear", ["r2", "s_red", "zp0"], ["r2_q"], name="q_r2"),
            helper.make_node("DequantizeLinear", ["r2_q", "s_red", "zp0"], ["r2_dq"], name="dq_r2"),
            helper.make_node("ReduceMean", ["r2_dq", "reduce_axes"], ["red"], name="reduce_mean", keepdims=0),
            helper.make_node("QuantizeLinear", ["red", "s_red", "zp0"], ["red_q"], name="q_red"),
            helper.make_node("DequantizeLinear", ["red_q", "s_red", "zp0"], ["red_dq"], name="dq_red"),
            helper.make_node("DequantizeLinear", ["wg1_i8", "s_wg1", "zp0"], ["wg1_dq"], name="dq_wg1"),
            helper.make_node("Gemm", ["red_dq", "wg1_dq", "bg1"], ["g1"], name="gemm1", alpha=1.0, beta=1.0, transB=1),
            helper.make_node("QuantizeLinear", ["g1", "s_g1", "zp0"], ["g1_q"], name="q_g1"),
            helper.make_node("DequantizeLinear", ["g1_q", "s_g1", "zp0"], ["g1_dq"], name="dq_g1"),
            helper.make_node("LeakyRelu", ["g1_dq"], ["a1"], name="lrelu2", alpha=0.125),
            helper.make_node("QuantizeLinear", ["a1", "s_a1", "zp0"], ["a1_q"], name="q_a1"),
            helper.make_node("DequantizeLinear", ["a1_q", "s_a1", "zp0"], ["a1_dq"], name="dq_a1"),
            helper.make_node("DequantizeLinear", ["wg2_i8", "s_wg2", "zp0"], ["wg2_dq"], name="dq_wg2"),
            helper.make_node("Gemm", ["a1_dq", "wg2_dq", "bg2"], ["g2"], name="gemm2", alpha=1.0, beta=1.0, transB=1),
            helper.make_node("QuantizeLinear", ["g2", "s_g2", "zp0"], ["g2_q"], name="q_g2"),
            helper.make_node("DequantizeLinear", ["g2_q", "s_g2", "zp0"], ["g2_dq"], name="dq_g2"),
            helper.make_node("Sigmoid", ["g2_dq"], ["sig_out"], name="sigmoid_out"),
            helper.make_node("QuantizeLinear", ["sig_out", "s_sig", "zp_sig"], ["out_q"], name="q_out"),
            helper.make_node("DequantizeLinear", ["out_q", "s_sig", "zp_sig"], ["output"], name="dq_out"),
        ],
        in_vi,
        out_vi,
        [
            scalar_i8("zp0", 0),
            scalar_i8("zp_sig", -128),
            scalar_f32("s_sig", 1.0 / 256.0),
            scalar_f32("s_in", s_in),
            make_i8_tensor("wc1_i8", wc1, s_wc1),
            scalar_f32("s_wc1", s_wc1),
            numpy_helper.from_array(bc1, "bc1"),
            scalar_f32("s_c1", s_c1),
            scalar_f32("s_mp", s_mp),
            make_i8_tensor("wc2_i8", wc2, s_wc2),
            scalar_f32("s_wc2", s_wc2),
            numpy_helper.from_array(bc2, "bc2"),
            scalar_f32("s_red", s_red),
            axes_init,
            make_i8_tensor("wg1_i8", wg1, s_wg1),
            scalar_f32("s_wg1", s_wg1),
            numpy_helper.from_array(bg1, "bg1"),
            scalar_f32("s_g1", s_g1),
            scalar_f32("s_a1", s_a1),
            make_i8_tensor("wg2_i8", wg2, s_wg2),
            scalar_f32("s_wg2", s_wg2),
            numpy_helper.from_array(bg2, "bg2"),
            scalar_f32("s_g2", s_g2),
        ],
        opset=19,
        ir_version=9,
    )
    p = out_dir / "lhc_jet_conv_deepsets_qdq_int8.onnx"
    onnx.save(m_i8, str(p))
    paths["qdq_int8"] = p

    # 3. QDQ FP8 E4M3 (power-of-2 scales + BF16-rounded bias -> PR #105 matmulFp8Fp8)
    s_in = fp8_scale(stats["x"])
    s_wc1 = fp8_scale(float(np.abs(wc1).max()))
    s_mp = fp8_scale(max(stats["lr1"], stats["mp1"]))
    s_wc2 = fp8_scale(float(np.abs(wc2).max()))
    s_red = fp8_scale(max(stats["r2"], stats["red"]))
    s_wg1 = fp8_scale(float(np.abs(wg1).max()))
    s_a1 = fp8_scale(stats["a1"])
    s_wg2 = fp8_scale(float(np.abs(wg2).max()))
    m_fp8 = make_model(
        "lhc_jet_conv_deepsets_qdq_fp8",
        [
            helper.make_node("QuantizeLinear", ["input", "s_in", "fp8_zp"], ["in_q"], name="q_in"),
            helper.make_node("DequantizeLinear", ["in_q", "s_in", "fp8_zp"], ["in_dq"], name="dq_in"),
            helper.make_node("DequantizeLinear", ["wc1_fp8", "s_wc1", "fp8_zp"], ["wc1_dq"], name="dq_wc1"),
            helper.make_node("Conv", ["in_dq", "wc1_dq", "bc1"], ["c1"], name="conv1", kernel_shape=[3], pads=[1, 1], strides=[1]),
            helper.make_node("LeakyRelu", ["c1"], ["lr1"], name="lrelu1", alpha=0.125),
            helper.make_node("QuantizeLinear", ["lr1", "s_mp", "fp8_zp"], ["lr1_q"], name="q_lr1"),
            helper.make_node("DequantizeLinear", ["lr1_q", "s_mp", "fp8_zp"], ["lr1_dq"], name="dq_lr1"),
            helper.make_node("MaxPool", ["lr1_dq"], ["mp1"], name="maxpool1", kernel_shape=[2], strides=[2]),
            helper.make_node("QuantizeLinear", ["mp1", "s_mp", "fp8_zp"], ["mp1_q"], name="q_mp1"),
            helper.make_node("DequantizeLinear", ["mp1_q", "s_mp", "fp8_zp"], ["mp1_dq"], name="dq_mp1"),
            helper.make_node("DequantizeLinear", ["wc2_fp8", "s_wc2", "fp8_zp"], ["wc2_dq"], name="dq_wc2"),
            helper.make_node("Conv", ["mp1_dq", "wc2_dq", "bc2"], ["c2"], name="conv2", kernel_shape=[3], pads=[1, 1], strides=[1]),
            helper.make_node("Relu", ["c2"], ["r2"], name="relu2"),
            helper.make_node("QuantizeLinear", ["r2", "s_red", "fp8_zp"], ["r2_q"], name="q_r2"),
            helper.make_node("DequantizeLinear", ["r2_q", "s_red", "fp8_zp"], ["r2_dq"], name="dq_r2"),
            helper.make_node("ReduceMean", ["r2_dq", "reduce_axes"], ["red"], name="reduce_mean", keepdims=0),
            helper.make_node("QuantizeLinear", ["red", "s_red", "fp8_zp"], ["red_q"], name="q_red"),
            helper.make_node("DequantizeLinear", ["red_q", "s_red", "fp8_zp"], ["red_dq"], name="dq_red"),
            helper.make_node("DequantizeLinear", ["wg1_fp8", "s_wg1", "fp8_zp"], ["wg1_dq"], name="dq_wg1"),
            helper.make_node("Gemm", ["red_dq", "wg1_dq", "bg1"], ["g1"], name="gemm1", alpha=1.0, beta=1.0, transB=1),
            helper.make_node("LeakyRelu", ["g1"], ["a1"], name="lrelu2", alpha=0.125),
            helper.make_node("QuantizeLinear", ["a1", "s_a1", "fp8_zp"], ["a1_q"], name="q_a1"),
            helper.make_node("DequantizeLinear", ["a1_q", "s_a1", "fp8_zp"], ["a1_dq"], name="dq_a1"),
            helper.make_node("DequantizeLinear", ["wg2_fp8", "s_wg2", "fp8_zp"], ["wg2_dq"], name="dq_wg2"),
            helper.make_node("Gemm", ["a1_dq", "wg2_dq", "bg2"], ["g2"], name="gemm2", alpha=1.0, beta=1.0, transB=1),
            helper.make_node("Sigmoid", ["g2"], ["output"], name="sigmoid_out"),
        ],
        in_vi,
        out_vi,
        [
            scalar_fp8_zp("fp8_zp"),
            scalar_f32("s_in", s_in),
            make_fp8_tensor("wc1_fp8", wc1, s_wc1),
            scalar_f32("s_wc1", s_wc1),
            numpy_helper.from_array(snap_bf16_f32(bc1), "bc1"),
            scalar_f32("s_mp", s_mp),
            make_fp8_tensor("wc2_fp8", wc2, s_wc2),
            scalar_f32("s_wc2", s_wc2),
            numpy_helper.from_array(snap_bf16_f32(bc2), "bc2"),
            scalar_f32("s_red", s_red),
            axes_init,
            make_fp8_tensor("wg1_fp8", wg1, s_wg1),
            scalar_f32("s_wg1", s_wg1),
            numpy_helper.from_array(snap_bf16_f32(bg1), "bg1"),
            scalar_f32("s_a1", s_a1),
            make_fp8_tensor("wg2_fp8", wg2, s_wg2),
            scalar_f32("s_wg2", s_wg2),
            numpy_helper.from_array(snap_bf16_f32(bg2), "bg2"),
        ],
        opset=19,
        ir_version=9,
    )
    p = out_dir / "lhc_jet_conv_deepsets_qdq_fp8.onnx"
    onnx.save(m_fp8, str(p))
    paths["qdq_fp8"] = p

    # 4 & 5. Native FP16 and Native BF16
    for fmt_name, tp, make_t in [
        ("fp16", TensorProto.FLOAT16, make_fp16_tensor),
        ("bf16", TensorProto.BFLOAT16, make_bf16_tensor),
    ]:
        m_lp = make_model(
            f"lhc_jet_conv_deepsets_{fmt_name}",
            [
                helper.make_node("Cast", ["input"], ["in_lp"], name="cast_in", to=tp),
                helper.make_node("Conv", ["in_lp", "wc1", "bc1"], ["c1"], name="conv1", kernel_shape=[3], pads=[1, 1], strides=[1]),
                helper.make_node("LeakyRelu", ["c1"], ["lr1"], name="lrelu1", alpha=0.125),
                helper.make_node("MaxPool", ["lr1"], ["mp1"], name="maxpool1", kernel_shape=[2], strides=[2]),
                helper.make_node("Conv", ["mp1", "wc2", "bc2"], ["c2"], name="conv2", kernel_shape=[3], pads=[1, 1], strides=[1]),
                helper.make_node("Relu", ["c2"], ["r2"], name="relu2"),
                helper.make_node("ReduceMean", ["r2", "reduce_axes"], ["red"], name="reduce_mean", keepdims=0),
                helper.make_node("Gemm", ["red", "wg1", "bg1"], ["g1"], name="gemm1", alpha=1.0, beta=1.0, transB=1),
                helper.make_node("LeakyRelu", ["g1"], ["a1"], name="lrelu2", alpha=0.125),
                helper.make_node("Gemm", ["a1", "wg2", "bg2"], ["g2"], name="gemm2", alpha=1.0, beta=1.0, transB=1),
                helper.make_node("Sigmoid", ["g2"], ["sig_lp"], name="sigmoid_out"),
                helper.make_node("Cast", ["sig_lp"], ["output"], name="cast_out", to=TensorProto.FLOAT),
            ],
            in_vi,
            out_vi,
            [
                make_t("wc1", wc1),
                make_t("bc1", bc1),
                make_t("wc2", wc2),
                make_t("bc2", bc2),
                axes_init,
                make_t("wg1", wg1),
                make_t("bg1", bg1),
                make_t("wg2", wg2),
                make_t("bg2", bg2),
            ],
            opset=21,
            ir_version=10,
        )
        p = out_dir / f"lhc_jet_conv_deepsets_{fmt_name}.onnx"
        onnx.save(m_lp, str(p))
        paths[fmt_name] = p

    return paths, {"input": x_te}, acc


# ---------------------------------------------------------------------------
# Main orchestration + manifest generation
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate CERN/HEP physics ONNX models for SOFIE.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for ONNX models and manifest.json (default: script directory).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse already-downloaded raw CERN ONNX files if present.",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "seed": SEED,
        "generator_script": "experiments/physics_models/prepare_models.py",
        "models": [],
    }

    # Step 1: Download verbatim raw CERN models
    print("[1/5] Downloading real CERN/HEP ONNX models...")
    raw_paths: dict[str, Path] = {}
    for fname, spec in DOWNLOAD_SPECS.items():
        dest = out_dir / fname
        download_file(spec["url"], dest, skip_if_exists=args.skip_download)
        raw_paths[fname] = dest
        meta = inspect_model_meta(dest)
        manifest["models"].append(
            {
                "id": fname.removesuffix(".onnx"),
                "family": (
                    "lhc_jet_tagger"
                    if "qkeras" in fname
                    else ("cms_deepak8" if "deepak8" in fname else fname.removesuffix("_raw.onnx"))
                ),
                "filename": fname,
                "format": "raw_qonnx" if "qkeras" in fname else "raw_fp32",
                "provenance": "downloaded_cern_pretrained",
                "source_repo": spec["repo"],
                "source_commit": spec["commit"],
                "source_path": spec["repo_path"],
                "source_url": spec["url"],
                "description": spec["description"],
                "compatibility_notes": spec["compatibility_notes"],
                "sofie_expected_compatible": False,
                **meta,
            }
        )
        print(f"  {fname}: {meta['size_bytes']:,} B, sha256={meta['sha256'][:12]}..., checker={meta['onnx_checker_ok']}")

    # Step 2: Family 1 — LHC Jet Tagger (real CERN pretrained weights)
    print("[2/5] Preparing LHC Jet Tagger variants from real CERN qkeras_jettagging weights...")
    jt_paths, jt_feed = prepare_lhc_jet_tagger(out_dir, raw_paths["qkeras_jettagging_raw.onnx"])
    jt_ref = ort_run(jt_paths["fp32"], jt_feed)
    for fmt, p in jt_paths.items():
        meta = inspect_model_meta(p)
        ort_val: dict[str, Any]
        if fmt in ("bf16", "qonnx_i8"):
            ort_val = {"ort_cpu_supported": False, "note": f"ORT CPU does not implement {fmt} ops natively; validated via onnx.checker."}
        else:
            y = ort_run(p, jt_feed, disable_opt=(fmt == "qdq_fp8"))
            ort_val = {"ort_cpu_supported": True, **compare_outputs(jt_ref, y)}
            if fmt == "qdq_fp8":
                ort_val["ort_graph_opt"] = "ORT_DISABLE_ALL (avoids ORT 1.32 CPU QDQ FP8 Gemm optimizer bug)"
        manifest["models"].append(
            {
                "id": p.stem,
                "family": "lhc_jet_tagger",
                "filename": p.name,
                "format": fmt,
                "provenance": "derived_from_downloaded_cern_pretrained",
                "source_repo": DOWNLOAD_SPECS["qkeras_jettagging_raw.onnx"]["repo"],
                "source_commit": QONNX_COMMIT,
                "source_path": DOWNLOAD_SPECS["qkeras_jettagging_raw.onnx"]["repo_path"],
                "description": f"Real CERN LHC 5-class Jet Tagger (16->64->32->32->5, B=64) in {fmt}.",
                "input_recipe": "standard_normal(shape=[64,16], seed=433)",
                "sofie_expected_compatible": True,
                "ort_validation": ort_val,
                **meta,
            }
        )
        print(f"  {p.name}: {meta['size_bytes']:,} B, ort={ort_val}")

    # Step 3: Family 2 — Real CERN CMS DeepAK8 Boosted Jet ResNet1D
    print("[3/5] Preparing CMS DeepAK8 ResNet1D variants from real CERN CMS weights...")
    cms_paths, cms_feed, bn_err = prepare_cms_deepak8(out_dir, raw_paths["cms_deepak8_raw.onnx"])
    cms_ref = ort_run(cms_paths["fp32"], cms_feed)
    print(f"  Exact BN->Mul+Add fold max_abs_err vs unmodified CMS raw binary: {bn_err:.2e}")
    for fmt, p in cms_paths.items():
        meta = inspect_model_meta(p)
        if fmt == "bf16":
            ort_val = {"ort_cpu_supported": False, "note": "ORT CPU does not implement BF16 Conv/Gemm; validated via onnx.checker."}
        else:
            y = ort_run(p, cms_feed, disable_opt=(fmt == "qdq_fp8"))
            ort_val = {"ort_cpu_supported": True, **compare_outputs(cms_ref, y)}
            if fmt == "qdq_fp8":
                ort_val["ort_graph_opt"] = "ORT_DISABLE_ALL (avoids ORT 1.32 CPU QDQ FP8 Gemm optimizer bug)"
            if fmt == "fp32":
                ort_val["bn_fold_max_abs_err_vs_raw_cms"] = round(bn_err, 8)
        manifest["models"].append(
            {
                "id": p.stem,
                "family": "cms_deepak8",
                "filename": p.name,
                "format": fmt,
                "provenance": "derived_from_downloaded_cern_pretrained",
                "source_repo": DOWNLOAD_SPECS["cms_deepak8_raw.onnx"]["repo"],
                "source_commit": CMS_COMMIT,
                "source_path": DOWNLOAD_SPECS["cms_deepak8_raw.onnx"]["repo_path"],
                "description": (
                    f"Real CERN CMS DeepBoostedJet (DeepAK8) 17-class ResNet1D (27 Conv, 2 GAP, 2 Gemm, B=4) in {fmt}. "
                    "Dropout removed and BN(eps=2e-5) algebraically folded to Mul+Add."
                ),
                "input_recipe": "CMS empirical BN-matched Gaussian (mean + 0.35*std*N(0,1), seed=433)",
                "sofie_expected_compatible": True,
                "ort_validation": ort_val,
                **meta,
            }
        )
        print(f"  {p.name}: {meta['size_bytes']:,} B, ort={ort_val}")

    # Step 4: Family 3 — CERN ROOT Higgs Boson Classifier MLP
    print("[4/5] Training & exporting ROOT Higgs MLP (7->64->64->1+Sigmoid, B=64)...")
    higgs_paths, higgs_feed, higgs_acc = train_and_prepare_higgs_mlp(out_dir)
    higgs_ref = ort_run(higgs_paths["fp32"], higgs_feed)
    print(f"  Synthetic Higgs test accuracy (FP32): {higgs_acc:.2f}%, output range=[{higgs_ref.min():.4f}, {higgs_ref.max():.4f}]")
    for fmt, p in higgs_paths.items():
        meta = inspect_model_meta(p)
        if fmt == "bf16":
            ort_val = {"ort_cpu_supported": False, "note": "ORT CPU does not implement BF16 Gemm; validated via onnx.checker."}
        else:
            y = ort_run(p, higgs_feed, disable_opt=(fmt == "qdq_fp8"))
            ort_val = {"ort_cpu_supported": True, **compare_outputs(higgs_ref, y, is_binary_prob=True)}
            if fmt == "qdq_fp8":
                ort_val["ort_graph_opt"] = "ORT_DISABLE_ALL (avoids ORT 1.32 CPU QDQ FP8 Gemm optimizer bug)"
        manifest["models"].append(
            {
                "id": p.stem,
                "family": "higgs_mlp",
                "filename": p.name,
                "format": fmt,
                "provenance": "exported_physics_architecture",
                "reference_architecture": "https://github.com/root-project/root/blob/master/tutorials/machine_learning/TMVA_SOFIE_PyTorch_HiggsModel.py",
                "description": (
                    f"Locally trained CERN ROOT Higgs Boson Classifier MLP (7->64->64->1, Gemm+Relu+Sigmoid, B=64, "
                    f"synthetic test acc={higgs_acc:.1f}%) in {fmt}. Exercises PR #104 Sigmoid, #105 FP8, #110 BF16."
                ),
                "input_recipe": "7 invariant-mass observables (m_jj..m_wwbb), shape=[64,7], seed=433",
                "sofie_expected_compatible": True,
                "ort_validation": ort_val,
                **meta,
            }
        )
        print(f"  {p.name}: {meta['size_bytes']:,} B, ort={ort_val}")

    # Step 5: Family 4 — LHC Jet Constituent Conv1D + DeepSets Tagger
    print("[5/5] Training & exporting LHC Jet Conv1D + DeepSets tagger ([16,16,32]->[16,5])...")
    conv_paths, conv_feed, conv_acc = train_and_prepare_jet_conv_deepsets(out_dir)
    conv_ref = ort_run(conv_paths["fp32"], conv_feed)
    print(f"  Synthetic Jet Conv1D+DeepSets test accuracy (FP32): {conv_acc:.2f}%, output range=[{conv_ref.min():.4f}, {conv_ref.max():.4f}]")
    for fmt, p in conv_paths.items():
        meta = inspect_model_meta(p)
        if fmt == "bf16":
            ort_val = {"ort_cpu_supported": False, "note": "ORT CPU does not implement BF16 Conv/Gemm; validated via onnx.checker."}
        else:
            y = ort_run(p, conv_feed, disable_opt=(fmt == "qdq_fp8"))
            ort_val = {"ort_cpu_supported": True, **compare_outputs(conv_ref, y)}
            if fmt == "qdq_fp8":
                ort_val["ort_graph_opt"] = "ORT_DISABLE_ALL (avoids ORT 1.32 CPU QDQ FP8 Gemm optimizer bug)"
        manifest["models"].append(
            {
                "id": p.stem,
                "family": "lhc_jet_conv_deepsets",
                "filename": p.name,
                "format": fmt,
                "provenance": "exported_physics_architecture",
                "description": (
                    f"Locally trained LHC Jet Constituent Conv1D+DeepSets tagger ([16,16,32]->[16,5], "
                    f"synthetic test acc={conv_acc:.1f}%) in {fmt}. Exercises ALL team PRs: "
                    "#104 LeakyRelu+Sigmoid, #105 FP8 matmulFp8Fp8, #108 ReduceMean, #109 MaxPool, #110 BF16."
                ),
                "input_recipe": "16 constituent features x 32 particles, shape=[16,16,32], seed=433",
                "sofie_expected_compatible": True,
                "ort_validation": ort_val,
                **meta,
            }
        )
        print(f"  {p.name}: {meta['size_bytes']:,} B, ort={ort_val}")

    # Also save deterministic test inputs sidecar (small npz, ~40 KB) for exact cross-tool agreement
    np.savez_compressed(
        out_dir / "reference_inputs.npz",
        lhc_jet_tagger_input=jt_feed["input"],
        cms_deepak8_pfcand=cms_feed["pfcand"],
        cms_deepak8_sv=cms_feed["sv"],
        higgs_mlp_input=higgs_feed["input"],
        lhc_jet_conv_deepsets_input=conv_feed["input"],
    )
    manifest["reference_inputs_file"] = "reference_inputs.npz"
    manifest["reference_inputs_sha256"] = sha256_file(out_dir / "reference_inputs.npz")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_mb = sum(f.stat().st_size for f in out_dir.glob("*.onnx")) / (1024 * 1024)
    print(f"\nDone! Wrote {len(manifest['models'])} ONNX models ({total_mb:.2f} MB total) + manifest.json + reference_inputs.npz")


if __name__ == "__main__":
    main()
