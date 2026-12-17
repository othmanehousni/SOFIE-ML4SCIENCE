# sofieBLAS CUDA GEMMs on Google Colab

Tesla T4, CUDA 13.0.88, project HEAD 65e8c70. Two executions on the same runtime, seed 433. Tables use the second execution (with [log](cuda.log)). The [first execution](run1/) produced the same accuracy CSV. Each timing is the median of 7 repeats, 10 warmups and 100 timed calls per repeat. Host wall time includes launch overhead and synchronization at the end of each batch. CUDA managed buffers were initialized before warmup. This measures isolated GEMMs, excluding initial input encoding.

For the default epilogue, sofieBLAS reported Vendor_withExtendedEpilogue for E4M3 × E4M3 and Native (Alpaka fallback) for all E5M2 pairs. These are startup capabilities, not per-call profiler traces. No direct FP8 vendor path was reported.

## Median latency in microseconds

| Format | 64x64x16 | 64x64x64 | 128x128x128 | 256x128x64 | 256x256x256 | 512x512x512 |
|---|---:|---:|---:|---:|---:|---:|
| fp32 | 7.792 | 5.782 | 6.388 | 7.913 | 18.968 | 54.439 |
| fp16_fp32 | 6.080 | 6.093 | 6.164 | 8.805 | 8.882 | 16.028 |
| fp16_fp16 | 6.039 | 6.301 | 6.166 | 8.101 | 7.716 | 15.904 |
| bf16_fp32 | 7.114 | 8.007 | 12.383 | 7.470 | 20.115 | 88.910 |
| bf16_bf16 | 9.846 | 9.600 | 13.883 | 8.926 | 21.255 | 95.366 |
| fp8_e4m3_e4m3_fp32 | 16.015 | 15.248 | 15.648 | 21.521 | 20.511 | 33.378 |
| fp8_e4m3_e4m3_fp8 | 16.223 | 15.231 | 15.610 | 21.144 | 21.124 | 35.493 |
| fp8_e5m2_e5m2_fp32 | 10.296 | 14.260 | 23.056 | 13.170 | 41.276 | 160.287 |
| fp8_e5m2_e5m2_fp8 | 14.191 | 16.973 | 26.051 | 15.803 | 45.575 | 166.908 |
| fp8_e4m3_e5m2_fp32 | 11.402 | 17.993 | 30.518 | 16.948 | 57.397 | 170.828 |
| fp8_e4m3_e5m2_fp8 | 15.311 | 20.410 | 32.816 | 19.405 | 59.525 | 173.823 |
| fp8_e5m2_e4m3_fp32 | 11.207 | 17.387 | 29.654 | 16.452 | 55.833 | 168.448 |
| fp8_e5m2_e4m3_fp8 | 15.306 | 19.886 | 31.941 | 18.801 | 57.872 | 170.465 |

## Relative Frobenius error against GPU FP32, 128³, unscaled

| Format | gaussian_n01 | small_1e5_1e2 | small_1e4_9e4 | large_100_1000 | wide_1e5_1e3 | mixed_n01_small |
|---|---:|---:|---:|---:|---:|---:|
| fp32 | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% |
| fp16_fp32 | 0.029% | 0.030% | 0.027% | 0.026% | 0.027% | 0.028% |
| fp16_fp16 | 0.036% | 0.039% | 0.496% | 16200 nonfinite | 11269 nonfinite | 0.035% |
| bf16_fp32 | 0.236% | 0.241% | 0.216% | 0.210% | 0.215% | 0.225% |
| bf16_bf16 | 0.288% | 0.298% | 0.272% | 0.268% | 0.276% | 0.281% |
| fp8_e4m3_e4m3_fp32 | 3.749% | 22.309% | 100.000% | 62.691% | 54.899% | 100.000% |
| fp8_e4m3_e4m3_fp8 | 4.609% | 100.000% | 100.000% | 99.992% | 99.902% | 100.000% |
| fp8_e5m2_e5m2_fp32 | 7.472% | 7.426% | 6.776% | 6.887% | 7.071% | 7.301% |
| fp8_e5m2_e5m2_fp8 | 7.926% | 100.000% | 100.000% | 99.991% | 99.899% | 11.615% |
| fp8_e4m3_e5m2_fp32 | 5.848% | 16.588% | 100.000% | 41.272% | 35.832% | 5.504% |
| fp8_e4m3_e5m2_fp8 | 6.425% | 100.000% | 100.000% | 99.992% | 99.900% | 10.610% |
| fp8_e5m2_e4m3_fp32 | 5.932% | 16.389% | 100.000% | 41.083% | 36.514% | 100.000% |
| fp8_e5m2_e4m3_fp8 | 6.489% | 100.000% | 100.000% | 99.992% | 99.900% | 100.000% |

For mixed_n01_small with FP32 output, per-tensor amax scaling changes the ranking. E4M3 × E4M3 reaches 3.688% error versus 5.695% for E4M3 × E5M2. See [accuracy CSV](gemm_accuracy.csv) and [latency CSV](gemm_latency.csv) for details.

## Reproduce on Colab

From the project root, run `tar -czf formats.tgz external/alpaka/include external/sofieBLAS/include results/raw/blas_formats_cuda/bench_formats.cu`. Upload the archive to /content/formats.tgz on a CUDA runtime and execute [run_colab.py](run_colab.py). Download /content/gemm-out.tgz.
