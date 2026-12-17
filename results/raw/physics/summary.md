# Physics ONNX End-to-End SOFIE Benchmark Summary

## Environment & Reproduction

- **Host:** `Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.41` (`x86_64`)
- **Backend:** `alpaka_cpu` (SOFIE `Generate_ALPAKA()` + `external/sofieBLAS` + OpenBLAS)
- **Benchmark protocol:** deterministic inputs (`seed=433`), `warmup=10`, `iters=100`, `runs=5` (500 timed iterations/model, excluding parse/compile/session init)
- **ONNX Runtime baseline:** CPUExecutionProvider, single-threaded (`intra_op_num_threads=1, inter_op_num_threads=1`)
- **Exact reproduction command:**
```bash
python3 experiments/physics_bench/run_physics_bench.py --backend cpu --seed 433 --warmup 10 --iters 100 --runs 5
```

## Output agreement and latency for executable models

| Model | Provenance | Format | SOFIE Median (us) | SOFIE Q1-Q3 (us) | ORT 1T Median (us) | Max Err vs ORT FP32 | Max Err vs ORT Same | Cos Sim vs FP32 | Top-1 Match | Launches | Emitted Kernels / Fusions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cms_deepak8_qdq_fp8` | derived_from_downloaded_cern_pretrained | `qdq_fp8` | 37081.41 | 35784.32–38482.38 | 2184.04 | 0.175704 | 1.1921e-07 | 0.991601 | 100.00% | 98 | matmulFp8Fp8(2); FusedEltwiseKernel(24); Epilogue_ReluBias(1); Epilogue_Bias(1); QuantizedDenseLinear(2); QuantizedConv(27); QuantizedConvEpilogue(27); QuantEncode(11); QuantCodec_Fp8(94) |
| `cms_deepak8_qdq_int8` | derived_from_downloaded_cern_pretrained | `qdq_int8` | 43085.05 | 41783.34–45224.05 | 2184.04 | 0.148644 | 0.091975 | 0.992423 | 100.00% | 99 | int8Matmul(1); FusedEltwiseKernel(24); Epilogue_ReluBias(1); QuantizedDenseLinear(2); QuantizedConv(27); QuantizedDenseEpilogue(1); QuantizedConvEpilogue(27); QuantEncode(11) |
| `higgs_mlp_fp32` | exported_physics_architecture | `fp32` | 11.48 | 11.46–11.52 | 13.58 | 5.9605e-08 | 5.9605e-08 | 1.000000 | 100.00% | 1 | Epilogue_ReluBias(8); Epilogue_Bias(4) |
| `higgs_mlp_bf16` | exported_physics_architecture | `bf16` | 20.34 | 20.24–20.43 | 13.58 | 0.010620 | 0.007812 | 0.999986 | 100.00% | 3 | matmulBf16Bf16(2); matmulBf16Fp32(1); Epilogue_ReluBias(2); QuantizedDenseLinear(3); QuantizedDenseEpilogue(1); FusedSigmoidEpilogue(1); QuantEncode(1); QuantCodec_Bf16(5) |
| `higgs_mlp_fp16` | exported_physics_architecture | `fp16` | 178.24 | 174.00–199.91 | 13.58 | 0.001464 | 0.001325 | 1.000000 | 100.00% | 3 | matmulFp16Fp16(2); matmulFp16Fp32(1); Epilogue_ReluBias(2); QuantizedDenseLinear(3); QuantizedDenseEpilogue(1); FusedSigmoidEpilogue(1); QuantEncode(1); QuantCodec_Fp16(5) |
| `higgs_mlp_qdq_fp8` | exported_physics_architecture | `qdq_fp8` | 188.44 | 182.01–207.69 | 13.58 | 0.193878 | 5.9605e-08 | 0.995935 | 95.31% | 2 | matmulFp8Fp8(2); matmulFp8Fp32(1); Epilogue_ReluBias(2); QuantizedDenseLinear(3); QuantizedDenseEpilogue(1); FusedSigmoidEpilogue(1); QuantEncode(1); QuantCodec_Fp8(1) |
| `higgs_mlp_qdq_int8` | exported_physics_architecture | `qdq_int8` | 53.14 | 53.12–53.37 | 13.58 | 0.108398 | 0.031250 | 0.999612 | 100.00% | 2 | int8Matmul(3); Epilogue_ReluBias(2); QuantizedDenseLinear(3); QuantizedDenseEpilogue(1); FusedSigmoidEpilogue(1); QuantEncode(1) |
| `lhc_jet_conv_deepsets_fp32` | exported_physics_architecture | `fp32` | 213.26 | 207.65–225.06 | 100.94 | 8.8010e-08 | 8.8010e-08 | 1.000000 | 100.00% | 12 | blas.matmul_fp32(2); Epilogue_Bias(8); PoolKernel(1); ReduceKernel(1) |
| `lhc_jet_conv_deepsets_bf16` | exported_physics_architecture | `bf16` | 2448.27 | 2307.03–2661.61 | 100.94 | 0.001842 | 0.003906 | 0.999999 | 100.00% | 10 | matmulBf16Fp32(2); QuantizedDenseLinear(2); QuantizedConv(2); QuantizedDenseEpilogue(2); QuantizedConvEpilogue(2); FusedSigmoidEpilogue(1); QuantEncode(1); PoolKernel(1); ReduceKernel(1); QuantCodec_Bf16(18) |
| `lhc_jet_conv_deepsets_fp16` | exported_physics_architecture | `fp16` | 3166.40 | 3116.79–3286.08 | 100.94 | 0.000233 | 0.000233 | 1.000000 | 100.00% | 10 | matmulFp16Fp32(2); QuantizedDenseLinear(2); QuantizedConv(2); QuantizedDenseEpilogue(2); QuantizedConvEpilogue(2); FusedSigmoidEpilogue(1); QuantEncode(1); PoolKernel(1); ReduceKernel(1); QuantCodec_Fp16(18) |
| `lhc_jet_conv_deepsets_qdq_fp8` | exported_physics_architecture | `qdq_fp8` | 3025.28 | 2946.47–3266.26 | 100.94 | 0.008935 | 1.1921e-07 | 0.999994 | 100.00% | 9 | matmulFp8Fp32(2); QuantizedDenseLinear(2); QuantizedConv(2); QuantizedDenseEpilogue(2); QuantizedConvEpilogue(2); FusedSigmoidEpilogue(1); QuantEncode(1); PoolKernel(1); ReduceKernel(1); QuantCodec_Fp8(8) |
| `lhc_jet_conv_deepsets_qdq_int8` | exported_physics_architecture | `qdq_int8` | 993.28 | 979.43–1031.25 | 100.94 | 0.004756 | 0.003906 | 0.999995 | 100.00% | 9 | int8Matmul(2); QuantizedDenseLinear(2); QuantizedConv(2); QuantizedDenseEpilogue(2); QuantizedConvEpilogue(2); FusedSigmoidEpilogue(1); QuantEncode(1); PoolKernel(1); ReduceKernel(1) |
| `lhc_jet_tagger_fp32` | derived_from_downloaded_cern_pretrained | `fp32` | 13.71 | 13.68–13.76 | 14.71 | 4.7684e-07 | 4.7684e-07 | 1.000000 | 100.00% | 1 | Epilogue_ReluBias(12); Epilogue_Bias(4) |
| `lhc_jet_tagger_bf16` | derived_from_downloaded_cern_pretrained | `bf16` | 31.62 | 31.57–31.66 | 14.71 | 0.006390 | 0.015625 | 0.999995 | 100.00% | 4 | matmulBf16Bf16(4); Epilogue_ReluBias(3); Epilogue_Bias(1); QuantizedDenseLinear(4); QuantEncode(1); QuantDecode(1); QuantCodec_Bf16(8) |
| `lhc_jet_tagger_fp16` | derived_from_downloaded_cern_pretrained | `fp16` | 211.26 | 207.21–219.97 | 14.71 | 0.001539 | 0.001539 | 1.000000 | 100.00% | 4 | matmulFp16Fp16(4); Epilogue_ReluBias(3); Epilogue_Bias(1); QuantizedDenseLinear(4); QuantEncode(1); QuantDecode(1); QuantCodec_Fp16(8) |
| `lhc_jet_tagger_qdq_fp8` | derived_from_downloaded_cern_pretrained | `qdq_fp8` | 225.74 | 222.90–232.74 | 14.71 | 0.139496 | 1.1921e-07 | 0.997368 | 98.44% | 2 | matmulFp8Fp8(4); Epilogue_ReluBias(3); Epilogue_Bias(1); QuantizedDenseLinear(4); QuantEncode(1); QuantCodec_Fp8(5) |
| `lhc_jet_tagger_qdq_int8` | derived_from_downloaded_cern_pretrained | `qdq_int8` | 54.07 | 54.00–54.44 | 14.71 | 0.236354 | 1.1921e-07 | 0.996331 | 98.44% | 3 | int8Matmul(4); Epilogue_ReluBias(3); QuantizedDenseLinear(4); QuantizedDenseEpilogue(1); QuantEncode(1) |
| `lhc_jet_tagger_qonnx_i8` | derived_from_downloaded_cern_pretrained | `qonnx_i8` | 54.65 | 54.34–83.92 | 14.71 | 0.236354 | N/A | 0.996331 | 98.44% | 3 | int8Matmul(4); Epilogue_ReluBias(3); QuantizedDenseLinear(4); QuantizedDenseEpilogue(1); QuantEncode(1) |

## Unsupported / Failed Models (See `compatibility_report.md` for Full Diagnostics)

| Model | Provenance | Format | Stage Failed | Diagnostic Summary |
|---|---|---|---|---|
| `cms_deepak8_fp32` | derived_from_downloaded_cern_pretrained | `fp32` | parse/codegen | [PARSE_ERROR] TMVA::SOFIE ONNX Parser Binary op has input tensor _plus0 but its type is not yet registered |
| `cms_deepak8_bf16` | derived_from_downloaded_cern_pretrained | `bf16` | parse/codegen | [CODEGEN_ERROR] sofie: intermediate tensor with name pfcand_stage1_unit1_relu1_f already exists |
| `cms_deepak8_fp16` | derived_from_downloaded_cern_pretrained | `fp16` | parse/codegen | [CODEGEN_ERROR] sofie: intermediate tensor with name pfcand_stage1_unit1_relu1_f already exists |
| `cms_deepak8_raw` | downloaded_cern_pretrained | `raw_fp32` | parse/codegen | [PARSE_ERROR] TMVA::SOFIE ONNX file error: Valueinfoproto pfcand has neither dim_value nor dim_param! |
| `cms_deepdoublex_bvl_raw` | downloaded_cern_pretrained | `raw_fp32` | parse/codegen | [CODEGEN_ERROR] SOFIE tensor [input_101_transposed] is a dynamic tensor. Use GetDynamicTensorShape instead of GetTensorShape |
| `cms_particlenet_ak4_hlt_raw` | downloaded_cern_pretrained | `raw_fp32` | parse/codegen | [PARSE_ERROR] TMVA::SOFIE ONNX Parser relu op has input tensor/pn/edge_convs.0/Add_1_output_0 but its type is not yet registered |
| `qkeras_jettagging_raw` | downloaded_cern_pretrained | `raw_qonnx` | parse/codegen | [PARSE_ERROR] TMVA::SOFIE Operator type finn.custom_op.general::Quant is not yet supported |

## Key Generated-Code Evidence (Quantized Kernels & Fusions)

### `cms_deepak8_qdq_fp8` (`qdq_fp8`, 98 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 57 operators lowered, 125 boundaries eliminated, 28 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ FUSED_ELTWISE_KERNEL_0_1
struct FusedEltwiseKernel_0_1 {
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_5
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_5
//------ FUSED_ELTWISE_KERNEL_8_9_10
struct FusedEltwiseKernel_8_9_10 {
//------ QUANT_ENCODE_KERNEL_ALPAKA op_11
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_14
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_14
//------ FUSED_ELTWISE_KERNEL_17_18_19_20
struct FusedEltwiseKernel_17_18_19_20 {
```

### `cms_deepak8_qdq_int8` (`qdq_int8`, 99 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 56 operators lowered, 125 boundaries eliminated, 28 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ FUSED_ELTWISE_KERNEL_0_1
struct FusedEltwiseKernel_0_1 {
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_5
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_5
//------ FUSED_ELTWISE_KERNEL_8_9_10
struct FusedEltwiseKernel_8_9_10 {
//------ QUANT_ENCODE_KERNEL_ALPAKA op_11
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_14
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_14
//------ FUSED_ELTWISE_KERNEL_17_18_19_20
struct FusedEltwiseKernel_17_18_19_20 {
```

### `higgs_mlp_bf16` (`bf16`, 3 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 3 operators lowered, 10 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_6
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_20
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_6 [bf16 scale=1 zp=0 codes=[-3.38953e+38,3.38953e+38]]
//------ QUANTIZED_DENSE_LINEAR op_8 (bf16, batch 1, M=64 N=64 K=7)
blas.matmulBf16Bf16('t', 'n', 64, 64, 7, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_w0_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_in_lp_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_gemm0_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type *>(alpaka::getPtrNative(deviceBuf_act0_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_14 (bf16, batch 1, M=64 N=64 K=64)
blas.matmulBf16Bf16('t', 'n', 64, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_w1_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_act0_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_gemm1_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type *>(alpaka::getPtrNative(deviceBuf_act1_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_20 (bf16, batch 1, M=64 N=1 K=64)
blas.matmulBf16Fp32('t', 'n', 1, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_w2_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_act1_codes)), 0.0f, static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_gemm2_sofie_fp32_qdense_acc), Epilogue::Default);
```

### `higgs_mlp_fp16` (`fp16`, 3 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 3 operators lowered, 10 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_6
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_20
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_6 [fp16 scale=1 zp=0 codes=[-65504,65504]]
//------ QUANTIZED_DENSE_LINEAR op_8 (fp16, batch 1, M=64 N=64 K=7)
blas.matmulFp16Fp16('t', 'n', 64, 64, 7, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_w0_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_in_lp_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_gemm0_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type *>(alpaka::getPtrNative(deviceBuf_act0_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_14 (fp16, batch 1, M=64 N=64 K=64)
blas.matmulFp16Fp16('t', 'n', 64, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_w1_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_act0_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_gemm1_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type *>(alpaka::getPtrNative(deviceBuf_act1_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_20 (fp16, batch 1, M=64 N=1 K=64)
blas.matmulFp16Fp32('t', 'n', 1, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_w2_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_act1_codes)), 0.0f, static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_gemm2_sofie_fp32_qdense_acc), Epilogue::Default);
```

### `higgs_mlp_qdq_fp8` (`qdq_fp8`, 2 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 3 operators lowered, 8 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_11
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_0 [fp8e4m3 scale=0.015625 zp=0 codes=[-448,448]]
//------ QUANTIZED_DENSE_LINEAR op_3 (e4m3, batch 1, M=64 N=64 K=7)
blas.matmulFp8Fp8('t', 'n', 64, 64, 7, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w0_fp8)), alpaka::getPtrNative(deviceBuf_relu0_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_in_q)), alpaka::getPtrNative(deviceBuf_relu0_qdense_sx), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_relu0_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type *>(alpaka::getPtrNative(deviceBuf_a0_q)), alpaka::getPtrNative(deviceBuf_relu0_qdense_sd), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_7 (e4m3, batch 1, M=64 N=64 K=64)
blas.matmulFp8Fp8('t', 'n', 64, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w1_fp8)), alpaka::getPtrNative(deviceBuf_relu1_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_a0_q)), alpaka::getPtrNative(deviceBuf_relu1_qdense_sx), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_relu1_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type *>(alpaka::getPtrNative(deviceBuf_a1_q)), alpaka::getPtrNative(deviceBuf_relu1_qdense_sd), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_11 (e4m3, batch 1, M=64 N=1 K=64)
blas.matmulFp8Fp32('t', 'n', 1, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w2_fp8)), alpaka::getPtrNative(deviceBuf_gemm2_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_a1_q)), alpaka::getPtrNative(deviceBuf_gemm2_qdense_sx), static_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(nullptr), alpaka::getPtrNative(deviceBuf_gemm2_qdense_acc), Epilogue::Default);
```

### `higgs_mlp_qdq_int8` (`qdq_int8`, 2 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 3 operators lowered, 10 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_11
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_0 [int8 scale=0.03125 zp=0 codes=[-128,127]]
//------ QUANTIZED_DENSE_LINEAR op_3 (int8, batch 1, M=64 N=64 K=7)
blas.int8Matmul('t', 'n', 64, 64, 7, 0.015625f, alpaka::getPtrNative(deviceBuf_w0_i8), alpaka::getPtrNative(deviceBuf_in_q), alpaka::getPtrNative(deviceBuf_relu0_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a0_q), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_7 (int8, batch 1, M=64 N=64 K=64)
blas.int8Matmul('t', 'n', 64, 64, 64, 0.00390625f, alpaka::getPtrNative(deviceBuf_w1_i8), alpaka::getPtrNative(deviceBuf_a0_q), alpaka::getPtrNative(deviceBuf_relu1_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a1_q), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_11 (int8, batch 1, M=64 N=1 K=64)
blas.int8Matmul('t', 'n', 1, 64, 64, alpaka::getPtrNative(deviceBuf_w2_i8), alpaka::getPtrNative(deviceBuf_a1_q), alpaka::getPtrNative(deviceBuf_gemm2_qdense_acc));
```

### `lhc_jet_conv_deepsets_fp32` (`fp32`, 12 Alpaka kernel launches)
```cpp
blas.matmul('n', 'n', 32, 32, 48, 1.0f, alpaka::getPtrNative(deviceBuf_input_xcol), alpaka::getPtrNative(deviceBuf_input_f), 1.0f, alpaka::getPtrNative(deviceBuf_c1) + out_offset);
//------ MAXPOOL_GPU_ALPAKA
blas.matmul('n', 'n', 16, 64, 96, 1.0f, alpaka::getPtrNative(deviceBuf_mp1_xcol), alpaka::getPtrNative(deviceBuf_mp1_f), 1.0f, alpaka::getPtrNative(deviceBuf_c2) + out_offset);
//------ ReduceMean_GPU_ALPAKA
```

### `lhc_jet_conv_deepsets_bf16` (`bf16`, 10 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 6 operators lowered, 17 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_8
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_10
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_10
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_19
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_19
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_28
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_34
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_8 [bf16 scale=1 zp=0 codes=[-3.38953e+38,3.38953e+38]]
//------ QUANTIZED_CONV op_10 (bf16, groups 1, 32x16x1x3)
blas.matmulBf16Fp32StridedBatched('t', 'n', 32, 32, 48, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_c1_sofie_fp32_qconv_col) + b * 1536), 1536LL, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_c1_sofie_fp32_qconv_matrix)), 1536LL, 0.0f, static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_c1_sofie_fp32_qconv_acc) + b * 1024, 1024LL, 1, Epilogue::Default);
```

### `lhc_jet_conv_deepsets_fp16` (`fp16`, 10 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 6 operators lowered, 17 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_8
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_10
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_10
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_19
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_19
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_28
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_34
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_8 [fp16 scale=1 zp=0 codes=[-65504,65504]]
//------ QUANTIZED_CONV op_10 (fp16, groups 1, 32x16x1x3)
blas.matmulFp16Fp32StridedBatched('t', 'n', 32, 32, 48, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_c1_sofie_fp32_qconv_col) + b * 1536), 1536LL, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_c1_sofie_fp32_qconv_matrix)), 1536LL, 0.0f, static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_c1_sofie_fp32_qconv_acc) + b * 1024, 1024LL, 1, Epilogue::Default);
```

### `lhc_jet_conv_deepsets_qdq_fp8` (`qdq_fp8`, 9 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 6 operators lowered, 15 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_3
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_3
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_11
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_11
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_19
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_24
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_0 [fp8e4m3 scale=0.015625 zp=0 codes=[-448,448]]
//------ QUANTIZED_CONV op_3 (e4m3, groups 1, 32x16x1x3)
blas.matmulFp8Fp32StridedBatched('t', 'n', 32, 32, 48, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_c1_qconv_col) + b * 1536), alpaka::getPtrNative(deviceBuf_c1_qconv_sx), 1536LL, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_c1_qconv_matrix)), alpaka::getPtrNative(deviceBuf_c1_qconv_sw), 1536LL, static_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(nullptr), alpaka::getPtrNative(deviceBuf_c1_qconv_acc) + b * 1024, 1024LL, 1, Epilogue::Default);
```

### `lhc_jet_conv_deepsets_qdq_int8` (`qdq_int8`, 9 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 6 operators lowered, 17 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_3
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_3
//------ QUANTIZED_CONV_IM2COL_KERNEL_ALPAKA op_13
//------ QUANTIZED_CONV_EPILOGUE_KERNEL_ALPAKA op_13
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_21
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_28
v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
//------ QUANT_ENCODE op_0 [int8 scale=0.03125 zp=0 codes=[-128,127]]
//------ QUANTIZED_CONV op_3 (int8, groups 1, 32x16x1x3)
blas.int8MatmulStridedBatched('t', 'n', 32, 32, 48, alpaka::getPtrNative(deviceBuf_c1_qconv_col) + b * 1536, 1536LL, alpaka::getPtrNative(deviceBuf_c1_qconv_matrix), 1536LL, alpaka::getPtrNative(deviceBuf_c1_qconv_acc) + b * 1024, 1024LL, 1);
```

### `lhc_jet_tagger_fp32` (`fp32`, 1 Alpaka kernel launches)
```cpp
for (std::size_t k = 0; k < axisLen; ++k) sum += static_cast<T>(SOFIE_DEVICE_exp(acc, X[base + k] - vmax));
T v = static_cast<T>(SOFIE_DEVICE_exp(acc, X[base + k] - vmax)) * inv;
```

### `lhc_jet_tagger_bf16` (`bf16`, 4 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 5 operators lowered, 14 boundaries eliminated, 2 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_8
for (std::size_t k = 0; k < axisLen; ++k) sum += static_cast<T>(SOFIE_DEVICE_exp(acc, static_cast<T>(SOFIE::QuantCodec::DecodeBf16(static_cast<std::uint16_t>(X[base + k])) * 1) - vmax));
T v = static_cast<T>(SOFIE_DEVICE_exp(acc, static_cast<T>(SOFIE::QuantCodec::DecodeBf16(static_cast<std::uint16_t>(X[base + k])) * 1) - vmax)) * inv;
//------ QUANT_DECODE_KERNEL_ALPAKA op_33
//------ QUANT_ENCODE op_8 [bf16 scale=1 zp=0 codes=[-3.38953e+38,3.38953e+38]]
//------ QUANTIZED_DENSE_LINEAR op_10 (bf16, batch 1, M=64 N=64 K=16)
blas.matmulBf16Bf16('t', 'n', 64, 64, 16, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_w0_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_in_lp_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_gemm0_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type *>(alpaka::getPtrNative(deviceBuf_act0_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_16 (bf16, batch 1, M=64 N=32 K=64)
blas.matmulBf16Bf16('t', 'n', 32, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_w1_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_act0_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_gemm1_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type *>(alpaka::getPtrNative(deviceBuf_act1_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_22 (bf16, batch 1, M=64 N=32 K=32)
blas.matmulBf16Bf16('t', 'n', 32, 64, 32, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_w2_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_act1_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_gemm2_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type *>(alpaka::getPtrNative(deviceBuf_act2_codes)), Epilogue::ReluBias);
```

### `lhc_jet_tagger_fp16` (`fp16`, 4 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 5 operators lowered, 14 boundaries eliminated, 2 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_8
for (std::size_t k = 0; k < axisLen; ++k) sum += static_cast<T>(SOFIE_DEVICE_exp(acc, static_cast<T>(SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(X[base + k])) * 1) - vmax));
T v = static_cast<T>(SOFIE_DEVICE_exp(acc, static_cast<T>(SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(X[base + k])) * 1) - vmax)) * inv;
//------ QUANT_DECODE_KERNEL_ALPAKA op_33
//------ QUANT_ENCODE op_8 [fp16 scale=1 zp=0 codes=[-65504,65504]]
//------ QUANTIZED_DENSE_LINEAR op_10 (fp16, batch 1, M=64 N=64 K=16)
blas.matmulFp16Fp16('t', 'n', 64, 64, 16, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_w0_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_in_lp_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_gemm0_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type *>(alpaka::getPtrNative(deviceBuf_act0_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_16 (fp16, batch 1, M=64 N=32 K=64)
blas.matmulFp16Fp16('t', 'n', 32, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_w1_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_act0_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_gemm1_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type *>(alpaka::getPtrNative(deviceBuf_act1_codes)), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_22 (fp16, batch 1, M=64 N=32 K=32)
blas.matmulFp16Fp16('t', 'n', 32, 64, 32, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_w2_codes)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_act1_codes)), 0.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type const *>(alpaka::getPtrNative(deviceBuf_gemm2_sofie_fp32_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp16Type *>(alpaka::getPtrNative(deviceBuf_act2_codes)), Epilogue::ReluBias);
```

### `lhc_jet_tagger_qdq_fp8` (`qdq_fp8`, 2 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 5 operators lowered, 13 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
for (std::size_t k = 0; k < axisLen; ++k) sum += static_cast<T>(SOFIE_DEVICE_exp(acc, static_cast<T>(SOFIE::QuantCodec::DecodeE4M3(static_cast<std::uint8_t>(X[base + k])) * 0.125) - vmax));
T v = static_cast<T>(SOFIE_DEVICE_exp(acc, static_cast<T>(SOFIE::QuantCodec::DecodeE4M3(static_cast<std::uint8_t>(X[base + k])) * 0.125) - vmax)) * inv;
//------ QUANT_ENCODE op_0 [fp8e4m3 scale=0.015625 zp=0 codes=[-448,448]]
//------ QUANTIZED_DENSE_LINEAR op_3 (e4m3, batch 1, M=64 N=64 K=16)
blas.matmulFp8Fp8('t', 'n', 64, 64, 16, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w0_fp8)), alpaka::getPtrNative(deviceBuf_relu0_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_in_q)), alpaka::getPtrNative(deviceBuf_relu0_qdense_sx), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_relu0_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type *>(alpaka::getPtrNative(deviceBuf_a0_q)), alpaka::getPtrNative(deviceBuf_relu0_qdense_sd), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_7 (e4m3, batch 1, M=64 N=32 K=64)
blas.matmulFp8Fp8('t', 'n', 32, 64, 64, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w1_fp8)), alpaka::getPtrNative(deviceBuf_relu1_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_a0_q)), alpaka::getPtrNative(deviceBuf_relu1_qdense_sx), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_relu1_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type *>(alpaka::getPtrNative(deviceBuf_a1_q)), alpaka::getPtrNative(deviceBuf_relu1_qdense_sd), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_11 (e4m3, batch 1, M=64 N=32 K=32)
blas.matmulFp8Fp8('t', 'n', 32, 64, 32, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w2_fp8)), alpaka::getPtrNative(deviceBuf_relu2_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_a1_q)), alpaka::getPtrNative(deviceBuf_relu2_qdense_sx), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_relu2_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type *>(alpaka::getPtrNative(deviceBuf_a2_q)), alpaka::getPtrNative(deviceBuf_relu2_qdense_sd), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_15 (e4m3, batch 1, M=64 N=5 K=32)
```

### `lhc_jet_tagger_qdq_int8` (`qdq_int8`, 3 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 4 operators lowered, 13 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_15
for (std::size_t k = 0; k < axisLen; ++k) sum += static_cast<T>(SOFIE_DEVICE_exp(acc, X[base + k] - vmax));
T v = static_cast<T>(SOFIE_DEVICE_exp(acc, X[base + k] - vmax)) * inv;
//------ QUANT_ENCODE op_0 [int8 scale=0.03125 zp=0 codes=[-128,127]]
//------ QUANTIZED_DENSE_LINEAR op_3 (int8, batch 1, M=64 N=64 K=16)
blas.int8Matmul('t', 'n', 64, 64, 16, 0.0078125f, alpaka::getPtrNative(deviceBuf_w0_i8), alpaka::getPtrNative(deviceBuf_in_q), alpaka::getPtrNative(deviceBuf_relu0_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a0_q), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_7 (int8, batch 1, M=64 N=32 K=64)
blas.int8Matmul('t', 'n', 32, 64, 64, 0.0078125f, alpaka::getPtrNative(deviceBuf_w1_i8), alpaka::getPtrNative(deviceBuf_a0_q), alpaka::getPtrNative(deviceBuf_relu1_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a1_q), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_11 (int8, batch 1, M=64 N=32 K=32)
blas.int8Matmul('t', 'n', 32, 64, 32, 0.00390625f, alpaka::getPtrNative(deviceBuf_w2_i8), alpaka::getPtrNative(deviceBuf_a1_q), alpaka::getPtrNative(deviceBuf_relu2_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a2_q), Epilogue::ReluBias);
```

### `lhc_jet_tagger_qonnx_i8` (`qonnx_i8`, 3 Alpaka kernel launches)
```cpp
// SOFIE quantization workflow: 4 operators lowered, 13 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_36
for (std::size_t k = 0; k < axisLen; ++k) sum += static_cast<T>(SOFIE_DEVICE_exp(acc, X[base + k] - vmax));
T v = static_cast<T>(SOFIE_DEVICE_exp(acc, X[base + k] - vmax)) * inv;
//------ QUANT_ENCODE op_0 [int8 scale=0.03125 zp=0 codes=[-128,127]]
//------ QUANTIZED_DENSE_LINEAR op_6 (int8, batch 1, M=64 N=64 K=16)
blas.int8Matmul('t', 'n', 64, 64, 16, 0.0078125f, alpaka::getPtrNative(deviceBuf_W0_q_codes), alpaka::getPtrNative(deviceBuf_in_q_codes), alpaka::getPtrNative(deviceBuf_gemm0_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a0_q_codes), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_16 (int8, batch 1, M=64 N=32 K=64)
blas.int8Matmul('t', 'n', 32, 64, 64, 0.0078125f, alpaka::getPtrNative(deviceBuf_W1_q_codes), alpaka::getPtrNative(deviceBuf_a0_q_codes), alpaka::getPtrNative(deviceBuf_gemm1_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a1_q_codes), Epilogue::ReluBias);
//------ QUANTIZED_DENSE_LINEAR op_26 (int8, batch 1, M=64 N=32 K=32)
blas.int8Matmul('t', 'n', 32, 64, 32, 0.00390625f, alpaka::getPtrNative(deviceBuf_W2_q_codes), alpaka::getPtrNative(deviceBuf_a1_q_codes), alpaka::getPtrNative(deviceBuf_gemm2_qdense_fused_bias), alpaka::getPtrNative(deviceBuf_a2_q_codes), Epilogue::ReluBias);
```

