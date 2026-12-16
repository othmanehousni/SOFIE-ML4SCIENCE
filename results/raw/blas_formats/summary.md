# sofieBLAS Numerical Formats Benchmark Summary

- **Generated:** 2026-12-16 22:58:14 UTC
- **CPU / Backend:** AMD Ryzen 7 7735HS with Radeon Graphics — `sofieBLAS<alpaka::TagCpuSerial>` over OpenBLAS (`OPENBLAS_NUM_THREADS=1`)
- **GPU:** None detected on this host (`nvidia-smi`/`nvcc` and `rocm_agent_enumerator` absent; `sofieBLAS.cuda` and `sofieBLAS.hip` skipped by CMake `AUTO`)
- **Compiler:** `g++ (Debian 14.2.0-19) 14.2.0` (`-std=c++20 -O3 -DNDEBUG`)
- **external/sofieBLAS commit:** `439ab21`
- **Unit tests (`sofieBLAS.cpu`):** `PASSED` (391 `PASS` checks, 0 failures; log: `results/raw/blas_formats/sofieblas_tests.log`)
- **Benchmark settings:** deterministic seed `433`, warmup `10`, timed iterations `100`, repeated runs `7`

## Exact Reproduction Command (Linux / WSL, from repo root)

```bash
OPENBLAS_NUM_THREADS=1 python3 experiments/blas_formats/run_blas_formats.py --seed 433 --warmup 10 --iters 100 --repeats 7 --openblas-threads 1
```

## 1. Numerical Accuracy on Standard Gaussian `N(0, 1)` (`256x256x256`, unscaled)

| Format | Inputs (`A x B`) | Output | sofieBLAS API | Max Abs Err | Mean Abs Err | Rel Frobenius Err |
|---|---|---|---|---:|---:|---:|
| `fp32` | `FP32 x FP32` | `FP32` | `matmul` | 0 | 0 | 0.00% |
| `fp16_fp32` | `FP16 x FP16` | `FP32` | `matmulFp16Fp32` | 0.0208 | 0.0037 | 0.03% |
| `fp16_fp16` | `FP16 x FP16` | `FP16` | `matmulFp16Fp16` | 0.0268 | 0.0045 | 0.04% |
| `bf16_fp32` | `BF16 x BF16` | `FP32` | `matmulBf16Fp32` | 0.1620 | 0.0300 | 0.23% |
| `bf16_bf16` | `BF16 x BF16` | `BF16` | `matmulBf16Bf16` | 0.2187 | 0.0364 | 0.29% |
| `fp8_e4m3_e4m3_fp32` | `FP8_E4M3 x FP8_E4M3` | `FP32` | `matmulFp8Fp32` | 2.6978 | 0.4777 | 3.73% |
| `fp8_e4m3_e4m3_fp8` | `FP8_E4M3 x FP8_E4M3` | `FP8_E4M3` | `matmulFp8Fp8` | 3.8277 | 0.5782 | 4.58% |
| `fp8_e5m2_e5m2_fp32` | `FP8_E5M2 x FP8_E5M2` | `FP32` | `matmulFp8Fp32` | 4.9392 | 0.9464 | 7.38% |
| `fp8_e5m2_e5m2_fp8` | `FP8_E5M2 x FP8_E5M2` | `FP8_E4M3` | `matmulFp8Fp8` | 5.9589 | 1.0031 | 7.83% |
| `fp8_e4m3_e5m2_fp32` | `FP8_E4M3 x FP8_E5M2` | `FP32` | `matmulFp8Fp32` | 4.8929 | 0.7553 | 5.89% |
| `fp8_e4m3_e5m2_fp8` | `FP8_E4M3 x FP8_E5M2` | `FP8_E4M3` | `matmulFp8Fp8` | 5.4055 | 0.8262 | 6.47% |
| `fp8_e5m2_e4m3_fp32` | `FP8_E5M2 x FP8_E4M3` | `FP32` | `matmulFp8Fp32` | 4.8905 | 0.7497 | 5.86% |
| `fp8_e5m2_e4m3_fp8` | `FP8_E5M2 x FP8_E4M3` | `FP8_E4M3` | `matmulFp8Fp8` | 5.9589 | 0.8209 | 6.43% |

## 2. Dynamic-Range & Small-Value Stress Tests (`128x128x128`, unscaled)

Compares native format dynamic ranges without external rescaling (`scaleA = scaleB = scaleD = 1.0`):
- **`small_1e5_1e2`** (`+/- 10^U(-5, -2)`): exposes FP8 E4M3 subnormal underflow (`< 2^-9 ~= 1.95e-3`) while FP8 E5M2 extends down to `2^-16 ~= 1.53e-5`.
- **`small_1e4_9e4`** (`+/- U(1e-4, 9e-4)`): 100% below E4M3's minimum representable threshold (`9.77e-4`), causing total collapse to zero in E4M3 while E5M2 stays finite and accurate.
- **`large_100_1000`** (`+/- U(100, 1000)`): GEMM outputs reach `~10^6-10^7`, overflowing `matmulFp16Fp16` (`max 65504`) to `+/-Inf` and saturating E4M3 (`max 448`), while BF16 (`matmulBf16Bf16`, PR #19) has zero overflows and E5M2 (`max 57344`, PR #22) avoids input saturation.
- **`mixed_n01_small`** (`A ~ N(0,1)`, `B ~ +/- U(1e-4, 9e-4)`): demonstrates **mixed FP8 `E4M3 x E5M2`** (PR #22) outperforming both `E4M3 x E4M3` (collapses to 0) and `E5M2 x E5M2` (coarser 2-bit mantissa on `A`).

| Format | `small_1e5_1e2` (Rel Frob / Diag) | `small_1e4_9e4` (Rel Frob / Diag) | `large_100_1000` (Rel Frob / Diag) | `wide_1e5_1e3` (Rel Frob / Diag) | `mixed_n01_small` (Rel Frob / Diag) |
|---|---:|---:|---:|---:|---:|
| `fp16_fp32` | 0.03% | 0.03% | 0.03% | 0.03% | 0.03% |
| `fp16_fp16` | 0.04% | 0.50% | **INF** (16200/16384 non-finite) | **INF** (11269/16384 non-finite) | 0.04% |
| `bf16_fp32` | 0.24% | 0.22% | 0.21% | 0.22% | 0.23% |
| `bf16_bf16` | 0.30% | 0.27% | 0.27% | 0.28% | 0.28% |
| `fp8_e4m3_e4m3_fp32` | 22.31% (66.6% in=0) | **100.0%** (100% zero out) | 62.69% (61.1% sat) | 54.90% (24.8% in=0) | **100.0%** (100% zero out) |
| `fp8_e5m2_e5m2_fp32` | 7.43% | 6.78% | 6.89% | 7.07% | 7.30% |
| `fp8_e4m3_e5m2_fp32` | 16.59% (33.3% in=0) | **100.0%** (100% zero out) | 41.27% (30.5% sat) | 35.83% (12.5% in=0) | 5.50% |
| `fp8_e5m2_e4m3_fp32` | 16.39% (33.2% in=0) | **100.0%** (100% zero out) | 41.08% (30.6% sat) | 36.51% (12.3% in=0) | **100.0%** (100% zero out) |

## 3. Effect of Per-Tensor Amax Scaling on FP8 (`128x128x128`, `fp32` output)

Per-tensor amax scaling rescues E4M3 on narrow-band shifted regimes (`small_1e4_9e4`, `large_100_1000`), but when a **single** tensor spans 8 orders of magnitude (`wide_1e5_1e3`), optimal amax scaling still forces E4M3 to underflow ~28% of input entries to exact zero (annotated in parentheses below), whereas E5M2 keeps 0.0% input underflow.

| Regime | `fp8_e4m3_e4m3` (unscaled -> scaled) | `fp8_e5m2_e5m2` (unscaled -> scaled) | `fp8_e4m3_e5m2` (unscaled -> scaled) |
|---|---:|---:|---:|
| `gaussian_n01` | 3.75% -> 3.75% | 7.47% -> 7.41% | 5.85% -> 5.86% |
| `small_1e5_1e2` | 22.31% -> 3.61% | 7.43% -> 7.29% | 16.59% -> 5.87% |
| `small_1e4_9e4` | 100.00% -> 3.62% | 6.78% -> 7.14% | 100.00% -> 5.61% |
| `large_100_1000` | 62.69% -> 3.58% | 6.89% -> 7.23% | 41.27% -> 5.65% |
| `wide_1e5_1e3` | 54.90% -> 3.74% (29.1% in=0) | 7.07% -> 7.25% | 35.83% -> 5.80% (14.5% in=0) |

## 4. CPU Latency & Throughput Summary (Median [Q1, Q3] in us, and Median GFLOP/s)

> **CPU backend analysis:** On CPU (`BlasCpu`), low-precision GEMMs decode inputs to FP32 buffers, dispatch to OpenBLAS `cblas_sgemm`, and re-encode outputs when requested. Consequently, CPU latency reflects software conversion overhead on top of FP32 `cblas_sgemm` (which amortizes as `M, N, K` grow: conversion is `O(MK + KN + MN)` vs GEMM `O(MNK)`). Notably, **BF16 (`1.0-1.9x` FP32) is 4-10x faster on CPU than FP16 and FP8 (`3.6-28.8x` FP32)** because `bf16ToFloat`/`floatToBf16` are auto-vectorizable integer bit-shifts (`uint32_t(bits) << 16`), whereas FP16 and FP8 conversions invoke scalar `libm` calls (`std::ldexp`, `std::ilogb`, `std::nearbyint`). Hardware low-precision speedups occur on GPU Tensor Cores (cuBLASLt / hipBLASLt) using the identical `sofieBLAS` API.

| Format | `64x64x16` us (GFLOP/s) | `64x64x64` us (GFLOP/s) | `128x128x128` us (GFLOP/s) | `256x128x64` us (GFLOP/s) | `256x256x256` us (GFLOP/s) | `512x512x512` us (GFLOP/s) |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 3.5 [3.5,3.7] (37.7) | 6.8 [6.5,7.3] (77.2) | 45.7 [44.8,46.3] (91.7) | 50.1 [49.5,51.3] (83.7) | 328.0 [323.6,337.7] (102.3) | 2653.4 [2582.3,2890.8] (101.2) |
| `fp16_fp32` | 26.0 [25.8,33.6] (5.0) | 67.2 [67.1,67.5] (7.8) | 368.2 [362.9,385.3] (11.4) | 322.6 [306.3,355.6] (13.0) | 1531.0 [1499.8,1581.8] (21.9) | 10116.4 [9676.8,10658.9] (26.5) |
| `fp16_fp16` | 97.1 [85.0,106.4] (1.4) | 126.5 [116.8,138.4] (4.1) | 571.1 [545.7,593.7] (7.3) | 669.9 [647.7,682.9] (6.3) | 2319.8 [2290.9,2349.0] (14.5) | 12018.5 [11943.0,12127.4] (22.3) |
| `bf16_fp32` | 4.1 [3.9,5.2] (32.3) | 7.8 [7.6,8.0] (67.0) | 52.5 [49.2,59.5] (79.9) | 54.1 [52.4,62.2] (77.5) | 380.9 [364.1,394.7] (88.1) | 4315.4 [4276.7,4519.3] (62.2) |
| `bf16_bf16` | 6.7 [6.3,7.5] (19.6) | 9.0 [8.9,9.3] (58.3) | 55.4 [54.7,57.3] (75.7) | 65.6 [63.9,65.9] (63.9) | 377.6 [367.9,391.0] (88.9) | 4478.8 [4468.1,4593.4] (59.9) |
| `fp8_e4m3_e4m3_fp32` | 23.1 [21.1,25.3] (5.7) | 71.9 [68.1,73.1] (7.3) | 367.0 [341.7,376.4] (11.4) | 289.7 [277.2,309.2] (14.5) | 1551.4 [1548.1,1574.7] (21.6) | 8942.4 [8892.9,9037.1] (30.0) |
| `fp8_e4m3_e4m3_fp8` | 85.9 [83.1,90.8] (1.5) | 114.1 [114.0,119.2] (4.6) | 602.9 [554.7,622.4] (7.0) | 669.7 [663.5,768.0] (6.3) | 2324.9 [2287.7,2361.3] (14.4) | 12087.9 [11911.9,12321.1] (22.2) |
| `fp8_e5m2_e5m2_fp32` | 25.5 [24.0,28.4] (5.1) | 68.8 [68.3,69.4] (7.6) | 350.1 [334.3,356.3] (12.0) | 279.4 [257.6,304.0] (15.0) | 1493.7 [1487.6,1532.3] (22.5) | 8914.7 [8837.9,8996.8] (30.1) |
| `fp8_e5m2_e5m2_fp8` | 69.7 [67.4,76.4] (1.9) | 120.9 [119.4,122.8] (4.3) | 539.0 [519.9,605.4] (7.8) | 694.9 [681.9,737.5] (6.0) | 2278.3 [2269.4,2294.6] (14.7) | 11914.5 [11860.1,11992.3] (22.5) |
| `fp8_e4m3_e5m2_fp32` | 16.6 [16.5,17.1] (7.9) | 75.7 [71.5,81.4] (6.9) | 407.2 [395.8,415.9] (10.3) | 280.8 [277.4,288.9] (14.9) | 1542.9 [1507.2,1574.4] (21.7) | 9076.8 [9017.7,9123.2] (29.6) |
| `fp8_e4m3_e5m2_fp8` | 62.8 [62.1,63.8] (2.1) | 126.1 [122.0,133.9] (4.2) | 585.8 [582.0,592.9] (7.2) | 688.8 [671.2,722.4] (6.1) | 2356.0 [2291.4,2499.2] (14.2) | 12925.2 [12177.0,12954.5] (20.8) |
| `fp8_e5m2_e4m3_fp32` | 24.0 [20.5,25.2] (5.5) | 97.4 [90.6,112.2] (5.4) | 369.0 [356.2,391.2] (11.4) | 274.6 [267.0,280.9] (15.3) | 1500.2 [1498.0,1505.9] (22.4) | 8871.2 [8826.3,9354.2] (30.3) |
| `fp8_e5m2_e4m3_fp8` | 67.7 [66.2,75.5] (1.9) | 127.7 [121.8,130.7] (4.1) | 541.5 [527.1,565.7] (7.7) | 791.4 [744.2,804.6] (5.3) | 2214.6 [2210.6,2230.9] (15.2) | 12871.4 [12381.3,13698.0] (20.9) |

## 5. Relative Latency vs FP32 Baseline (`median_us / fp32_median_us`)

| Format | `64x64x16` | `64x64x64` | `128x128x128` | `256x128x64` | `256x256x256` | `512x512x512` |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| `fp16_fp32` | 7.48x | 9.89x | 8.05x | 6.44x | 4.67x | 3.81x |
| `fp16_fp16` | 27.92x | 18.62x | 12.48x | 13.37x | 7.07x | 4.53x |
| `bf16_fp32` | 1.17x | 1.15x | 1.15x | 1.08x | 1.16x | 1.63x |
| `bf16_bf16` | 1.92x | 1.32x | 1.21x | 1.31x | 1.15x | 1.69x |
| `fp8_e4m3_e4m3_fp32` | 6.64x | 10.59x | 8.02x | 5.78x | 4.73x | 3.37x |
| `fp8_e4m3_e4m3_fp8` | 24.69x | 16.80x | 13.18x | 13.36x | 7.09x | 4.56x |
| `fp8_e5m2_e5m2_fp32` | 7.33x | 10.13x | 7.65x | 5.58x | 4.55x | 3.36x |
| `fp8_e5m2_e5m2_fp8` | 20.03x | 17.80x | 11.78x | 13.87x | 6.95x | 4.49x |
| `fp8_e4m3_e5m2_fp32` | 4.77x | 11.14x | 8.90x | 5.60x | 4.70x | 3.42x |
| `fp8_e4m3_e5m2_fp8` | 18.06x | 18.56x | 12.80x | 13.74x | 7.18x | 4.87x |
| `fp8_e5m2_e4m3_fp32` | 6.89x | 14.34x | 8.07x | 5.48x | 4.57x | 3.34x |
| `fp8_e5m2_e4m3_fp8` | 19.47x | 18.79x | 11.84x | 15.79x | 6.75x | 4.85x |
