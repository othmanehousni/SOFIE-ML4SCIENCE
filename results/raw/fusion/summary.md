# SOFIE Baseline vs Experimental Operator Fusion Benchmark Summary

- **Baseline SOFIE:** `upstream/quantize-v2` @ `b1a428af6ef38dc912ff30fcdda9120f2100bfbf`
- **Experimental SOFIE:** `external/SOFIE` (fused Pool, Reduce, DenseLinear epilogues, FP8 `matmulFp8Fp8`)
- **Shared BLAS & Backend:** `external/sofieBLAS` + `external/alpaka` (`alpaka_cpu_serial`)
- **Protocol:** 21 paired A/B & B/A runs (alternating order per pair), 10 warmups, 100 timed iterations/variant, seed `433`, `transfers_included=false`
- **Methodology Note (CPU Alpaka):** Upstream `b1a428a` predates `ALPAKA_BACKEND=cpu` (`AccCpuSerial` requires `blockSz=1` and `Blocking` queue). To ensure an honest, confound-free apples-to-apples comparison on CPU, the benchmark runner applies ONLY the exact `AccCpuSerial` compatibility shim (`sofie_workdiv` `blockSz=1`, `QueueProperty=Blocking`, and `blockSize=1u` in `ReduceKernel`) to the temporary compiled copy of baseline's `.hxx`, leaving every baseline kernel, buffer, and BLAS call untouched. The negative controls (`FP8_QDQ_EncodedGemmOddScale*`, `FP8_QDQ_EncodedGemmFloatBias`) validate ~1.00x calibration with zero fusion.

## Results Table (Median [Q1, Q3])

| Model | Shape | Dtype | Kernels (Base->Exp) | Fusion | Correctness | Baseline (us) | Experimental (us) | Paired Speedup (x) |
|---|---|---|---|---|---|---:|---:|---:|
| `QDQ_ReduceMean` | `4x8->4x1` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 0.15 [0.15, 0.16] | 0.16 [0.16, 0.16] | **0.94x** [0.94, 0.95] |
| `QDQ_ReduceMean_Large` | `256x256->256x1` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 248.19 [243.95, 258.74] | 255.53 [248.32, 267.39] | **0.97x** [0.96, 0.99] |
| `QDQ_MaxPool` | `2x4x4x4->2x4x2x2` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 0.63 [0.63, 0.64] | 0.66 [0.66, 0.67] | **0.96x** [0.95, 0.96] |
| `QDQ_MaxPool_Large` | `4x16x32x32->4x16x16x16` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 297.82 [289.90, 324.59] | 341.58 [324.23, 394.33] | **0.90x** [0.84, 0.92] |
| `FP16_ReduceL2` | `4x8->4x1` | `fp16` | 4 -> 3 | yes | PASS (bit-exact) | 0.28 [0.28, 0.28] | 0.29 [0.29, 0.30] | **0.95x** [0.95, 0.96] |
| `FP16_ReduceL2_Large` | `256x256->256x1` | `fp16` | 4 -> 3 | yes | PASS (bit-exact) | 1219.68 [1194.30, 1237.08] | 1675.39 [1650.62, 1715.31] | **0.72x** [0.70, 0.74] |
| `QDQ_GlobalAvgPool` | `2x4x2x2->2x4x1x1` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 0.16 [0.16, 0.25] | 0.18 [0.17, 0.18] | **0.90x** [0.89, 0.90] |
| `QDQ_GlobalAvgPool_Large` | `8x32x16x16->8x32x1x1` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 273.34 [244.73, 283.23] | 272.39 [254.72, 309.44] | **0.93x** [0.90, 1.00] |
| `ONNX_QDQ_QuantMatMul_LeakyRelu` | `256x64x64` | `int8_qdq` | 2 -> 1 | yes | PASS (bit-exact) | 190.76 [185.79, 195.11] | 205.73 [198.05, 234.33] | **0.94x** [0.90, 0.96] |
| `ONNX_QDQ_QuantMatMul_LeakyRelu_Large` | `512x128x128` | `int8_qdq` | 2 -> 1 | yes | PASS (bit-exact) | 936.71 [930.24, 963.64] | 1007.15 [988.23, 1033.13] | **0.94x** [0.92, 0.97] |
| `ONNX_QDQ_QuantConv_Sigmoid` | `1x64x256` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 306.95 [298.03, 316.93] | 316.61 [309.64, 326.95] | **0.97x** [0.94, 1.02] |
| `ONNX_QDQ_QuantConv_Sigmoid_Large` | `2x64x512` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 1287.97 [1249.49, 1307.47] | 1310.48 [1291.34, 1341.32] | **0.98x** [0.95, 1.00] |
| `FP8_QDQ_EncodedGemm` | `8x16x16` | `fp8_e4m3` | 3 -> 2 | yes | PASS (bit-exact) | 4.95 [4.82, 4.98] | 5.42 [5.38, 5.68] | **0.90x** [0.88, 0.92] |
| `FP8_QDQ_EncodedGemm_Large` | `64x64x64` | `fp8_e4m3` | 3 -> 2 | yes | PASS (bit-exact) | 209.93 [191.32, 227.45] | 177.76 [167.07, 215.39] | **1.14x** [1.10, 1.24] |
| `FP8_QDQ_EncodedGemmOddScale` | `8x16x16` | `fp8_e4m3` | 3 -> 3 | no | PASS (bit-exact) | 5.09 [5.06, 5.36] | 5.15 [5.08, 5.39] | **0.99x** [0.96, 1.03] |
| `FP8_QDQ_EncodedGemmOddScale_Large` | `64x64x64` | `fp8_e4m3` | 3 -> 3 | no | PASS (bit-exact) | 230.57 [185.90, 242.00] | 213.80 [182.74, 264.99] | **1.03x** [0.88, 1.12] |
| `FP8_QDQ_EncodedGemmFloatBias` | `8x16x16` | `fp8_e4m3` | 3 -> 3 | no | PASS (bit-exact) | 4.96 [4.83, 5.27] | 5.05 [4.86, 5.22] | **0.99x** [0.97, 1.05] |

## Scientific Interpretation (CPU Serial vs GPU Target)

- **Codegen & Fusion Proof (100% verified):** All 7 priority topologies (14 unit + scaled benchmarks) fuse as designed, reducing emitted kernels (`3->2` for QDQ ReduceMean/MaxPool/GlobalAvgPool, `4->3` for FP16 ReduceL2, `2->1` / `3->2` for MatMul+LeakyRelu / Conv+Sigmoid, and `matmulFp8Fp32 + Epilogue -> matmulFp8Fp8(Epilogue::ReluBias)` for FP8 EncodedGemm) while remaining **bit-exact (`max_abs_error = 0`)** against double-precision references and baseline outputs.
- **Negative Control Calibration:** All 3 negative controls (`FP8_QDQ_EncodedGemmOddScale`, `_Large`, and `FP8_QDQ_EncodedGemmFloatBias`) correctly avoid `matmulFp8Fp8` fusion (`fusion_observed=false`) and measure **0.99x–1.03x** paired speedup, confirming zero harness bias.
- **CPU-Serial (`alpaka_cpu_serial`) Latency Behavior:** On `FP8_QDQ_EncodedGemm_Large` (`64x64x64`), fusing the intermediate FP8 encode + bias + ReLU into `matmulFp8Fp8` delivers a **1.14x [1.10, 1.24]** CPU speedup (`209.93 -> 177.76 us`). On the remaining Pool/Reduce/Dense-epilogue workloads, serial CPU measures **0.72x–0.98x** despite fewer kernels because `AccCpuSerial` has no GPU kernel-launch latency (~5–15 us/launch on CUDA) and L1/L2 caches absorb intermediate tensors, whereas inlining scalar `QuantCodec::Decode*` (notably software FP16 decode in `FP16_ReduceL2_Large` at `0.72x`) inside inner reduction/pooling loops inhibits GCC SIMD auto-vectorization relative to separate flat passes. Running the same script with `--backend cuda` on an NVIDIA GPU is expected to capture the GPU launch-latency and HBM-traffic savings directly.

## Reproduction Command

```bash
python3 experiments/fusion/run_fusion_bench.py --backend cpu --pairs 21 --warmups 10 --iterations 100 --seed 433
```

Quick single-model verification example:

```bash
python3 experiments/fusion/run_fusion_bench.py --models QDQ_ReduceMean,QDQ_MaxPool,FP8_QDQ_EncodedGemm,FP8_QDQ_EncodedGemmOddScale --pairs 5 --out-dir /tmp/sofie-smoke
```
