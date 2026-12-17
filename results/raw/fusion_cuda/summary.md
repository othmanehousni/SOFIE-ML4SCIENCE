# SOFIE Baseline vs Experimental Operator Fusion Benchmark Summary

- **Baseline SOFIE:** `upstream/quantize-v2` @ `b1a428af6ef38dc912ff30fcdda9120f2100bfbf`
- **Experimental SOFIE:** `external/SOFIE` (fused Pool, Reduce, DenseLinear epilogues, FP8 `matmulFp8Fp8`)
- **Shared BLAS & Backend:** `external/sofieBLAS` + `external/alpaka` (`alpaka_cuda`)
- **Protocol:** 21 paired A/B & B/A runs (alternating order per pair), 10 warmups, 100 timed iterations/variant, seed `433`, `transfers_included=false`
- Output checks run once per model before timing. CPU baseline headers use a blocking queue and a one-thread work division for Alpaka serial execution. GPU headers do not use these changes.

## Results Table (Median [Q1, Q3])

| Model | Shape | Dtype | Kernels (Base->Exp) | Fusion | Correctness | Baseline (us) | Experimental (us) | Paired Speedup (x) |
|---|---|---|---|---|---|---:|---:|---:|
| `QDQ_ReduceMean_Large` | `256x256->256x1` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 39.53 [34.11, 39.86] | 39.41 [34.44, 39.90] | **1.00x** [0.98, 1.01] |
| `QDQ_MaxPool_Large` | `4x16x32x32->4x16x16x16` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 39.24 [38.82, 40.06] | 38.35 [37.99, 38.71] | **1.02x** [1.01, 1.03] |
| `FP16_ReduceL2_Large` | `256x256->256x1` | `fp16` | 4 -> 3 | yes | PASS (bit-exact) | 26.78 [26.55, 27.31] | 23.98 [23.59, 24.35] | **1.12x** [1.10, 1.14] |
| `QDQ_GlobalAvgPool_Large` | `8x32x16x16->8x32x1x1` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 96.90 [71.34, 105.31] | 96.74 [95.61, 142.61] | **0.75x** [0.74, 0.75] |
| `ONNX_QDQ_QuantMatMul_LeakyRelu_Large` | `512x128x128` | `int8_qdq` | 2 -> 1 | yes | PASS (bit-exact) | 53.02 [52.17, 79.62] | 49.43 [48.28, 73.59] | **1.08x** [1.07, 1.09] |
| `ONNX_QDQ_QuantConv_Sigmoid_Large` | `2x64x512` | `int8_qdq` | 3 -> 2 | yes | PASS (bit-exact) | 59.28 [57.96, 64.57] | 56.74 [55.72, 61.93] | **1.04x** [1.03, 1.05] |
| `FP8_QDQ_EncodedGemm_Large` | `64x64x64` | `fp8_e4m3` | 3 -> 2 | yes | PASS (bit-exact) | 63.45 [47.99, 63.70] | 52.81 [45.47, 53.60] | **1.18x** [1.05, 1.20] |
| `FP8_QDQ_EncodedGemmOddScale_Large` | `64x64x64` | `fp8_e4m3` | 3 -> 3 | no | PASS (bit-exact) | 55.88 [48.35, 56.81] | 55.34 [49.45, 56.49] | **1.00x** [0.99, 1.03] |

## Reproduction Command

```bash
python3 experiments/fusion/run_fusion_bench.py --backend cuda --pairs 21 --warmups 10 --iterations 100 --seed 433 --models QDQ_ReduceMean_Large,QDQ_MaxPool_Large,FP16_ReduceL2_Large,QDQ_GlobalAvgPool_Large,ONNX_QDQ_QuantMatMul_LeakyRelu_Large,ONNX_QDQ_QuantConv_Sigmoid_Large,FP8_QDQ_EncodedGemm_Large,FP8_QDQ_EncodedGemmOddScale_Large
```

Quick single-model verification example:

```bash
python3 experiments/fusion/run_fusion_bench.py --models QDQ_ReduceMean,QDQ_MaxPool,FP8_QDQ_EncodedGemm,FP8_QDQ_EncodedGemmOddScale --pairs 5 --out-dir /tmp/sofie-smoke
```
