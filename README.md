# Low-Precision Quantization and Operator Fusion in SOFIE & sofieBLAS

**EPFL CS-433 (ML4Science) — Reproducibility & Experimental Benchmark Suite**

This repository integrates our team's low-precision quantization, numerical-format, and operator-fusion contributions across CERN's standalone **SOFIE** inference code generator (`external/SOFIE`) and the **sofieBLAS** heterogeneous BLAS abstraction (`external/sofieBLAS`), together with reproducible benchmarks, real CERN/HEP ONNX physics models, raw CSV measurements, and publication figures.

---

## Repository Structure

```text
.
├── run.py                          # Unified three-tier reproducibility entry point
├── README.md                       # Project documentation & verified results summary
├── external/
│   ├── SOFIE/                      # Standalone SOFIE (quantize-v2 + team PRs)
│   ├── sofieBLAS/                  # Header-only heterogeneous BLAS (PR #19 BF16, PR #22 FP8 E5M2)
│   └── alpaka/                     # Vendored Alpaka portability headers (offline builds)
├── experiments/
│   ├── blas_formats/               # sofieBLAS multi-format accuracy, dynamic-range & latency study
│   │   ├── bench_formats.cpp
│   │   └── run_blas_formats.py
│   ├── fusion/                     # Baseline (b1a428a) vs experimental SOFIE operator fusion study
│   │   ├── emit_model.cpp
│   │   ├── make_scaled_models.cpp
│   │   ├── bench_driver.cpp
│   │   └── run_fusion_bench.py
│   ├── physics_models/             # 25 compact CERN/HEP ONNX models + manifest & reference inputs
│   │   ├── prepare_models.py
│   │   ├── manifest.json
│   │   ├── reference_inputs.npz
│   │   └── *.onnx                  # 4 raw CERN binaries, 11 derived CERN, 10 exported HEP models
│   └── physics_bench/              # End-to-end ONNX -> SOFIE codegen, compile, verify & time harness
│       ├── sofie_emit.cxx
│       ├── driver_template.cxx.in
│       └── run_physics_bench.py
├── results/
│   ├── raw/
│   │   ├── blas_formats/           # sofieblas_tests.log, gemm_accuracy.csv, gemm_latency.csv, summary.md
│   │   ├── fusion/                 # fusion_timings.csv, generated_diffs/*.diff.md, logs, summary.{md,json}
│   │   └── physics/                # physics_results.csv, compatibility_report.md, summary.md
│   └── figures/                    # Publication figures (fig1–fig4 in .pdf and 300 DPI .png)
└── scripts/
    └── generate_plots.py           # Level-1 figure generator (stdlib + numpy + matplotlib only)
```

---

## Upstream & PR Provenance

All vendored snapshots are tracked cleanly without nested `.git` directories:

| Component | Base / Upstream Reference | Integrated Team Contributions |
|---|---|---|
| `external/SOFIE` | `sanjibansg/SOFIE` branch `quantize-v2` @ `b1a428a` | **PR #104**: quantized DenseLinear/Conv fused `LeakyRelu` & `Sigmoid` epilogues<br>**PR #105**: direct FP8 E4M3 GEMM output (`matmulFp8Fp8`) with exact-fusion guards<br>**PR #108**: quantized `Reduce` kernels (`ReduceMean`, `ReduceL2`, etc.)<br>**PR #109**: quantized `Pool` kernels (`MaxPool`, `GlobalAveragePool`)<br>**BF16 & Alpaka CPU**: native `BFLOAT16` workflow (`matmulBf16Bf16`/`matmulBf16Fp32`) and `ALPAKA_BACKEND=cpu` (`alpaka::TagCpuSerial`) execution fixes |
| `external/sofieBLAS` | `ML4EP/sofieBLAS` | **PR #19**: BF16 GEMM APIs (`matmulBf16Fp32`, `matmulBf16Bf16`, strided batched) (`bbee0c2`)<br>**PR #22**: FP8 E5M2 and mixed `E4M3 x E5M2` / `E5M2 x E4M3` GEMM support (`ceb145c`) |
| `external/alpaka` | `alpaka-group/alpaka` @ `2fa91a3` | Vendored header-only portability layer for reproducible offline builds |

---

## Prerequisites

- **Level 1 (Figures only — no compiler, CMake, or GPU needed):**
  - Python ≥ 3.10 with `numpy` and `matplotlib`
- **Level 2 (CPU benchmarks & unit tests — Linux / WSL2):**
  - C++20 compiler (`g++ ≥ 11` or `clang++ ≥ 14`), `cmake ≥ 3.16`, `ctest`
  - Protocol Buffers (`protoc` + `libprotobuf` headers/libs) for SOFIE ONNX parsing
  - OpenBLAS (`libopenblas` + `cblas.h`) for CPU `sofieBLAS`
  - Python packages for ONNX preparation & verification: `numpy`, `onnx`, `onnxruntime`, `ml_dtypes`
  - Optional environment overrides (auto-detected if unset): `CMAKE`, `OPENBLAS_LIB`, `OPENBLAS_INC`, `CMAKE_PREFIX_PATH`, `SOFIE_BUILD_DEPS`, `OPENBLAS_NUM_THREADS`
- **Level 3 (Optional NVIDIA GPU / CUDA execution):**
  - CUDA Toolkit ≥ 11.8 (`nvcc`, `cuBLASLt`) and a compatible NVIDIA GPU (`nvidia-smi`)

---

## Three-Level Reproducibility Workflow

All out-of-tree CMake/C++ builds are placed under `/tmp/` (or `--build-root`), keeping the git working tree clean.

### Level 1 — Regenerate All Figures from Committed CSVs (~5 s, no compiler/GPU)

```bash
python3 run.py --plots
# Equivalent direct script call:
python3 scripts/generate_plots.py
```

Regenerates `results/figures/fig1_blas_formats_accuracy_range.{pdf,png}` through `fig4_physics_models_precision_latency.{pdf,png}` directly from `results/raw/`.

### Level 2 — Reproduce CPU Unit Tests & Benchmarks

```bash
# Level 2a: external/sofieBLAS CTest suite + multi-format GEMM study
python3 run.py --blas

# Level 2b: Baseline (b1a428a) vs experimental SOFIE fusion diffs & 21-pair A/B benchmarks
python3 run.py --fusion

# Level 2c: Verify/prepare physics ONNX models + run end-to-end SOFIE physics benchmarks
python3 run.py --physics

# Full pipeline (blas -> fusion -> physics -> plots):
python3 run.py --all
```

> **Note on Python environments:** If your ONNX/Protobuf environment (`onnx`, `onnxruntime`, `ml_dtypes`) is separate from your plotting environment (`matplotlib`), pass `--python /path/to/python` per stage or run `python3 run.py --plots` with the plotting interpreter. Add `--skip-model-prep` to `--physics` to reuse the committed `.onnx` files without regenerating them, or `--dry-run` to inspect commands before execution.

**Fast verification subsets (directly via stage scripts):**

```bash
# 4-model fusion smoke check (5 pairs, out-of-repo output dir):
OPENBLAS_NUM_THREADS=1 python3 experiments/fusion/run_fusion_bench.py \
  --models QDQ_ReduceMean,QDQ_MaxPool,FP8_QDQ_EncodedGemm,FP8_QDQ_EncodedGemmOddScale \
  --pairs 5 --out-dir /tmp/sofie-fusion-smoke

# Single physics model end-to-end smoke check (~15 s):
python3 experiments/physics_bench/run_physics_bench.py \
  --backend cpu --filter higgs_mlp_bf16 --warmup 10 --iters 100 --runs 5 --no-write-reports
```

### Level 3 — Optional CUDA Execution

On an NVIDIA GPU machine with CUDA Toolkit installed, pass `--cuda` (and optionally `--arch <sm>`, e.g. `80` for A100, `86` for RTX 30xx, `89` for Ada/L4, `90` for H100):

```bash
python3 run.py --all --cuda --arch 86
```

This enables `SOFIEBLAS_ENABLE_CUDA=ON` (`-DCMAKE_CUDA_ARCHITECTURES=86`) for `sofieBLAS` tests and switches both the fusion and physics harnesses to `--backend cuda`. For native SOFIE CUDA benchmarking (`external/SOFIE/benchmark`), see [`external/SOFIE/README.md`](external/SOFIE/README.md).

---

## Summary of Verified Results

> **Execution Environment & Scope:** All measurements committed in `results/raw/` were collected on a **CPU-only Linux/WSL2 host** (`AMD Ryzen 7 7735HS`, `g++ 14.2.0 -O3 -DNDEBUG`, `CMake 3.31.6`, `libprotoc 3.20.3`, `OPENBLAS_NUM_THREADS=1`, Alpaka serial CPU backend `alpaka::TagCpuSerial` + OpenBLAS). No NVIDIA or AMD GPU was present (`nvcc`/`nvidia-smi` absent), so CUDA/HIP hardware speedups were not measured here and are discussed honestly below.

### 1. sofieBLAS Numerical Formats & Dynamic Range (`results/raw/blas_formats/`, Figs. 1–2)

- **Unit tests (`sofieBLAS.cpu`):** **PASSED** — 1/1 CTest target, **391 `PASS` checks, 0 failures** (`results/raw/blas_formats/sofieblas_tests.log`).
- **Standard Gaussian `N(0,1)` accuracy (`256×256×256`, unscaled, seed 433):**

| Format | sofieBLAS API | Max Abs Err | Rel Frobenius Err |
|---|---|---:|---:|
| `fp16_fp32` / `fp16_fp16` | `matmulFp16Fp32` / `matmulFp16Fp16` | 0.0208 / 0.0268 | 0.03% / 0.04% |
| `bf16_fp32` / `bf16_bf16` *(PR #19)* | `matmulBf16Fp32` / `matmulBf16Bf16` | 0.1620 / 0.2187 | 0.23% / 0.29% |
| `fp8_e4m3_e4m3_fp32` / `_fp8` | `matmulFp8Fp32` / `matmulFp8Fp8` | 2.6978 / 3.8277 | 3.73% / 4.58% |
| `fp8_e4m3_e5m2_fp32` / `e5m2_e4m3_fp32` *(PR #22)* | `matmulFp8Fp32` (mixed) | 4.8929 / 4.8905 | 5.89% / 5.86% |
| `fp8_e5m2_e5m2_fp32` / `_fp8` *(PR #22)* | `matmulFp8Fp32` / `matmulFp8Fp8` | 4.9392 / 5.9589 | 7.38% / 7.83% |

- **Dynamic-range stress tests (`128×128×128`, unscaled):**
  - **`large_100_1000`:** `matmulFp16Fp16` overflows **16,200 / 16,384 (98.9%)** outputs to `±Inf`, whereas **BF16 (`matmulBf16Bf16`, PR #19)** has **0 non-finite** outputs (0.27% error). Unscaled FP8 E4M3 saturates 61.1% of inputs (62.69% error), while **FP8 E5M2 (PR #22)** has 0% saturation (6.89% error).
  - **`small_1e5_1e2` & `small_1e4_9e4`:** FP8 E4M3 underflows 66.6% (22.31% error) and **100%** (**100.0% error, all-zero output**), whereas **FP8 E5M2** stays intact (7.43% / 6.78% error, 0% input underflow). Even with per-tensor amax scaling on `wide_1e5_1e3`, E4M3 still underflows 29.1% of inputs vs 0.0% for E5M2.
  - **`mixed_n01_small` (`A ~ N(0,1)`, `B ~ ±U(1e-4, 9e-4)`):** mixed **`E4M3 × E5M2` (PR #22)** achieves **5.50%** relative Frobenius error, beating both `E4M3 × E4M3` (100% zero collapse) and `E5M2 × E5M2` (7.30%).
- **CPU latency (`warmup=10`, `iters=100`, `repeats=7`, `OPENBLAS_NUM_THREADS=1`):** FP32 baseline spans `3.5 us` (37.7 GFLOP/s at `64×64×16`) to `2653.4 us` (101.2 GFLOP/s at `512×512×512`). Because `BlasCpu` decodes low-precision inputs to FP32 before calling OpenBLAS `cblas_sgemm`, **BF16 (`1.08–1.92×` FP32)** is 4–10× faster on CPU than FP16/FP8 (`3.34–27.92×` FP32): BF16 converts via auto-vectorizable bit-shifts, whereas FP16/FP8 invoke scalar `libm` calls.

### 2. Baseline vs Experimental SOFIE Operator Fusion (`results/raw/fusion/`, Fig. 3)

- **Unit & Alpaka CPU test suites:** Baseline (`b1a428a`) host tests **6/6 PASSED**; experimental host tests **9/9 PASSED**; experimental Alpaka CPU tests **4/4 CTest targets (66/66 GoogleTest cases) PASSED**.
- **Generated `.hxx` fusion proof (`results/raw/fusion/generated_diffs/`):** All 7 priority topologies (14 unit + scaled benchmarks) fuse as designed and remain **bit-exact (`max_abs_error = 0`)** against baseline and double-precision references (`714/714` paired rows `PASS`). All 3 negative controls (`FP8_QDQ_EncodedGemmOddScale`, `_Large`, `FP8_QDQ_EncodedGemmFloatBias`) correctly avoid fusion (`fusion_observed=false`, `3 -> 3` kernels) and calibrate at **0.99×–1.03×**.
- **Selected scaled-workload paired A/B & B/A results (`alpaka_cpu_serial`, 21 pairs × 100 iters, median [Q1, Q3]):**

| Model (Scaled) | Shape | Kernels (Base→Exp) | Fusion | Baseline (us) | Experimental (us) | Paired Speedup |
|---|---|---:|---|---:|---:|---:|
| `FP8_QDQ_EncodedGemm_Large` *(PR #105)* | `64×64×64` | 3 → 2 | yes | 209.93 | 177.76 | **1.14×** [1.10, 1.24] |
| `ONNX_QDQ_QuantConv_Sigmoid_Large` *(PR #104)* | `2×64×512` | 3 → 2 | yes | 1287.97 | 1310.48 | 0.98× [0.95, 1.00] |
| `QDQ_ReduceMean_Large` *(PR #108)* | `256×256→256×1` | 3 → 2 | yes | 248.19 | 255.53 | 0.97× [0.96, 0.99] |
| `ONNX_QDQ_QuantMatMul_LeakyRelu_Large` *(PR #104)* | `512×128×128` | 2 → 1 | yes | 936.71 | 1007.15 | 0.94× [0.92, 0.97] |
| `QDQ_GlobalAvgPool_Large` *(PR #109)* | `8×32×16×16→8×32×1×1` | 3 → 2 | yes | 273.34 | 272.39 | 0.93× [0.90, 1.00] |
| `QDQ_MaxPool_Large` *(PR #109)* | `4×16×32×32→4×16×16×16` | 3 → 2 | yes | 297.82 | 341.58 | 0.90× [0.84, 0.92] |
| `FP16_ReduceL2_Large` *(PR #108)* | `256×256→256×1` | 4 → 3 | yes | 1219.68 | 1675.39 | 0.72× [0.70, 0.74] |
| `FP8_QDQ_EncodedGemmOddScale_Large` *(neg. ctrl)* | `64×64×64` | 3 → 3 | no | 230.57 | 213.80 | 1.03× [0.88, 1.12] |

> **Why serial CPU shows 0.72×–0.98× on Pool/Reduce/Epilogue despite fewer kernels:** `AccCpuSerial` has zero GPU kernel-launch latency (~5–15 us/launch on CUDA) and L1/L2 caches absorb intermediate buffers, whereas inlining scalar `QuantCodec::Decode*` inside reduction/pooling loops inhibits GCC SIMD auto-vectorization (most pronounced for software FP16 decode in `FP16_ReduceL2_Large` at `0.72×`). Conversely, `FP8_QDQ_EncodedGemm_Large` eliminates an intermediate FP8 re-encode pass and already yields a **1.14×** CPU speedup.

### 3. Real CERN/HEP Physics ONNX End-to-End Benchmarks (`results/raw/physics/`, Fig. 4)

25 compact ONNX models (7.9 MB total, largest 1.90 MB; full SHA-256 inventory in `experiments/physics_models/manifest.json`) are strictly separated into three provenance classes:
1. **`downloaded_cern_pretrained` (4 verbatim raw binaries):** `qkeras_jettagging_raw.onnx` (`fastmachinelearning/qonnx_model_zoo@704721e4`), `cms_deepak8_raw.onnx`, `cms_deepdoublex_bvl_raw.onnx`, `cms_particlenet_ak4_hlt_raw.onnx` (`cms-data/RecoBTag-Combined@61611979`).
2. **`derived_from_downloaded_cern_pretrained` (11 static variants built directly from the real downloaded CERN weights):** `lhc_jet_tagger` (`[64,16]→[64,5]`) and `cms_deepak8` ResNet1D (`[4,42,100,1]+[4,15,7,1]→[4,17]`, 27 `Conv` + 2 `GlobalAveragePool` + 2 `Gemm`; inference-only `Dropout` removed and BN algebraically folded to `Mul+Add` verified to `1.13e-6` max abs err vs raw CMS).
3. **`exported_physics_architecture` (10 locally trained seed-433 HEP models):** `higgs_mlp` (ROOT TMVA Higgs architecture `7→64→64→1` + `Sigmoid`) and `lhc_jet_conv_deepsets` (`Conv1D + LeakyRelu + MaxPool1D + Conv1D + Relu + ReduceMean + Gemm + LeakyRelu + Gemm + Sigmoid`, exercising all PRs #104/#105/#108/#109/#110 together).

**Passing End-to-End Models (15 / 25 PASS, 0 NaN/Inf, `alpaka_cpu`, `warmup=10`, `iters=100`, `runs=5`, vs single-threaded ORT FP32):**

| Model | Provenance | Format | SOFIE Median (us) | ORT 1T FP32 (us) | Max Err vs ORT Same | Cos Sim vs FP32 | Top-1 Match |
|---|---|---|---:|---:|---:|---:|---:|
| `cms_deepak8_qdq_fp8` | derived CERN | `qdq_fp8` | 39107.06 | 2134.44 | 1.19e-07 | 0.991601 | **100.00%** |
| `cms_deepak8_qdq_int8` | derived CERN | `qdq_int8` | 43433.15 | 2134.44 | 0.091975 | 0.992423 | **100.00%** |
| `lhc_jet_tagger_bf16` | derived CERN | `bf16` | **32.22** | 22.63 | 0.015625 | 0.999995 | **100.00%** |
| `lhc_jet_tagger_qonnx_i8` | derived CERN | `qonnx_i8` | 87.42 | 22.63 | N/A *(ORT unsupported)* | 0.996331 | 98.44% |
| `lhc_jet_tagger_qdq_int8` | derived CERN | `qdq_int8` | 88.72 | 22.63 | 1.19e-07 | 0.996331 | 98.44% |
| `lhc_jet_tagger_fp16` | derived CERN | `fp16` | 361.67 | 22.63 | 0.001539 | 1.000000 | **100.00%** |
| `lhc_jet_tagger_qdq_fp8` | derived CERN | `qdq_fp8` | 388.35 | 22.63 | 1.19e-07 | 0.997368 | 98.44% |
| `higgs_mlp_bf16` | exported HEP | `bf16` | **20.69** | 14.60 | 0.007812 | 0.999986 | **100.00%** |
| `higgs_mlp_qdq_int8` | exported HEP | `qdq_int8` | 53.12 | 14.60 | 0.031250 | 0.999612 | **100.00%** |
| `higgs_mlp_fp16` | exported HEP | `fp16` | 179.02 | 14.60 | 0.001325 | 1.000000 | **100.00%** |
| `higgs_mlp_qdq_fp8` | exported HEP | `qdq_fp8` | 185.01 | 14.60 | 5.96e-08 | 0.995935 | 95.31% |
| `lhc_jet_conv_deepsets_qdq_int8` | exported HEP | `qdq_int8` | **1008.83** | 153.72 | 0.003906 | 0.999995 | **100.00%** |
| `lhc_jet_conv_deepsets_bf16` | exported HEP | `bf16` | 2091.16 | 153.72 | 0.003906 | 0.999999 | **100.00%** |
| `lhc_jet_conv_deepsets_qdq_fp8` | exported HEP | `qdq_fp8` | 2996.23 | 153.72 | 1.19e-07 | 0.999994 | **100.00%** |
| `lhc_jet_conv_deepsets_fp16` | exported HEP | `fp16` | 3437.74 | 153.72 | 0.000233 | 1.000000 | **100.00%** |

---

## Known Limitations & Compatibility Findings

1. **CPU-only benchmark hardware:** All timings above use `alpaka::TagCpuSerial` + OpenBLAS on CPU. Low-precision `sofieBLAS` CPU paths emulate FP16/BF16/FP8/INT8 via decode→`cblas_sgemm`→encode, and serial CPU has no GPU kernel-launch overhead. Hardware low-precision speedups and GPU fusion gains require executing Level 3 (`--cuda`) on an NVIDIA GPU with Tensor Cores.
2. **Physics ONNX compatibility diagnostics (`results/raw/physics/compatibility_report.md`, 10 / 25 failing models documented verbatim):**
   - **4 unmodified raw CERN models fail as expected:** `qkeras_jettagging_raw` uses legacy `finn.custom_op.general::Quant` (6-bit); `cms_deepak8_raw` has unspecified dynamic batch dim `0`; `cms_deepdoublex_bvl_raw` has dynamic `Transpose`/GRU; `cms_particlenet_ak4_hlt_raw` has dynamic GNN shapes/`ConstantOfShape`.
   - **3 unquantized FP32 models (`higgs_mlp_fp32`, `lhc_jet_tagger_fp32`, `lhc_jet_conv_deepsets_fp32`):** parse cleanly in SOFIE, but unquantized Alpaka `GEMM`/`CONV` emits CUDA-only `blas.addOperationConfig(...)`, which is absent on `BlasCpu`.
   - **3 derived `cms_deepak8` non-QDQ variants:** `cms_deepak8_fp32` fails ONNX parser registration on residual `Binary` op `_plus0`; `cms_deepak8_bf16` and `cms_deepak8_fp16` hit a duplicate intermediate tensor name (`pfcand_stage1_unit1_relu1_f`) during codegen.
3. **ONNX Runtime 1.32.0 CPU FP8 workaround:** Default ORT CPU graph optimizations miscompile `FLOAT8E4M3FN` `Gemm(transB=1)`; our validation harness sets `ORT_DISABLE_ALL` for `*_qdq_fp8.onnx`, matching SOFIE and NumPy FP8 to `≤ 1.19e-7`. ORT CPU also lacks native BF16 `Gemm`/`Conv` and QONNX `Quant`, so BF16 uses ONNX `ReferenceEvaluator` + ORT FP32 and `qonnx_i8` compares against ORT FP32.
