# Physics ONNX Compatibility Report (SOFIE Alpaka)

- **Backend:** `alpaka_cpu`
- **Models evaluated:** 25 (18 PASS, 7 FAIL)
- **Seed:** `433` | **Timing:** warmup=10, iters=100, runs=5

## Compatibility Matrix

| Model | Provenance | Format | Parse | Compile | Run | Status | ONNX Ops | Diagnostic |
|---|---|---|---|---|---|---|---|---|
| `cms_deepak8_fp32` | derived_from_downloaded_cern_pretrained | `fp32` | NO | NO | NO | **FAIL_PARSE** | Add, Concat, Conv, Flatten, Gemm, GlobalAveragePool, Mul, Relu, Softmax | [PARSE_ERROR] TMVA::SOFIE ONNX Parser Binary op has input tensor _plus0 but its type is not yet registered |
| `cms_deepak8_bf16` | derived_from_downloaded_cern_pretrained | `bf16` | NO | NO | NO | **FAIL_CODEGEN** | Add, Cast, Concat, Conv, Flatten, Gemm, GlobalAveragePool, Mul, Relu, Softmax | [CODEGEN_ERROR] sofie: intermediate tensor with name pfcand_stage1_unit1_relu1_f already exists |
| `cms_deepak8_fp16` | derived_from_downloaded_cern_pretrained | `fp16` | NO | NO | NO | **FAIL_CODEGEN** | Add, Cast, Concat, Conv, Flatten, Gemm, GlobalAveragePool, Mul, Relu, Softmax | [CODEGEN_ERROR] sofie: intermediate tensor with name pfcand_stage1_unit1_relu1_f already exists |
| `cms_deepak8_qdq_fp8` | derived_from_downloaded_cern_pretrained | `qdq_fp8` | YES | YES | YES | **PASS** | Add, Concat, Conv, DequantizeLinear, Flatten, Gemm, GlobalAveragePool, Mul, QuantizeLinear, Relu, Softmax | OK |
| `cms_deepak8_qdq_int8` | derived_from_downloaded_cern_pretrained | `qdq_int8` | YES | YES | YES | **PASS** | Add, Concat, Conv, DequantizeLinear, Flatten, Gemm, GlobalAveragePool, Mul, QuantizeLinear, Relu, Softmax | OK |
| `cms_deepak8_raw` | downloaded_cern_pretrained | `raw_fp32` | NO | NO | NO | **FAIL_PARSE** | Add, BatchNormalization, Concat, Conv, Dropout, Flatten, Gemm, GlobalAveragePool, Relu, Softmax | [PARSE_ERROR] TMVA::SOFIE ONNX file error: Valueinfoproto pfcand has neither dim_value nor dim_param! |
| `cms_deepdoublex_bvl_raw` | downloaded_cern_pretrained | `raw_fp32` | NO | NO | NO | **FAIL_CODEGEN** | Add, BatchNormalization, Concat, Conv, Flatten, GRU, MatMul, Relu, Reshape, Softmax, Transpose | [CODEGEN_ERROR] SOFIE tensor [input_101_transposed] is a dynamic tensor. Use GetDynamicTensorShape instead of GetTensorShape |
| `cms_particlenet_ak4_hlt_raw` | downloaded_cern_pretrained | `raw_fp32` | NO | NO | NO | **FAIL_PARSE** | Add, BatchNormalization, Cast, Concat, Constant, ConstantOfShape, Conv, Div, Equal, Expand, Gather, Gemm, MatMul, Max, Mul, Neg, Pow, Range, ReduceMean, ReduceSum, Relu, Reshape, Shape, Slice, Softmax, Sub, Tile, TopK, Transpose, Unsqueeze | [PARSE_ERROR] TMVA::SOFIE ONNX Parser relu op has input tensor/pn/edge_convs.0/Add_1_output_0 but its type is not yet registered |
| `higgs_mlp_fp32` | exported_physics_architecture | `fp32` | YES | YES | YES | **PASS** | Gemm, Relu, Sigmoid | OK |
| `higgs_mlp_bf16` | exported_physics_architecture | `bf16` | YES | YES | YES | **PASS** | Cast, Gemm, Relu, Sigmoid | same_dtype_oracle=onnx_reference |
| `higgs_mlp_fp16` | exported_physics_architecture | `fp16` | YES | YES | YES | **PASS** | Cast, Gemm, Relu, Sigmoid | OK |
| `higgs_mlp_qdq_fp8` | exported_physics_architecture | `qdq_fp8` | YES | YES | YES | **PASS** | DequantizeLinear, Gemm, QuantizeLinear, Relu, Sigmoid | OK |
| `higgs_mlp_qdq_int8` | exported_physics_architecture | `qdq_int8` | YES | YES | YES | **PASS** | DequantizeLinear, Gemm, QuantizeLinear, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_fp32` | exported_physics_architecture | `fp32` | YES | YES | YES | **PASS** | Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_bf16` | exported_physics_architecture | `bf16` | YES | YES | YES | **PASS** | Cast, Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid | same_dtype_oracle=onnx_reference |
| `lhc_jet_conv_deepsets_fp16` | exported_physics_architecture | `fp16` | YES | YES | YES | **PASS** | Cast, Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_qdq_fp8` | exported_physics_architecture | `qdq_fp8` | YES | YES | YES | **PASS** | Conv, DequantizeLinear, Gemm, LeakyRelu, MaxPool, QuantizeLinear, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_qdq_int8` | exported_physics_architecture | `qdq_int8` | YES | YES | YES | **PASS** | Conv, DequantizeLinear, Gemm, LeakyRelu, MaxPool, QuantizeLinear, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_tagger_fp32` | derived_from_downloaded_cern_pretrained | `fp32` | YES | YES | YES | **PASS** | Gemm, Relu, Softmax | OK |
| `lhc_jet_tagger_bf16` | derived_from_downloaded_cern_pretrained | `bf16` | YES | YES | YES | **PASS** | Cast, Gemm, Relu, Softmax | same_dtype_oracle=onnx_reference |
| `lhc_jet_tagger_fp16` | derived_from_downloaded_cern_pretrained | `fp16` | YES | YES | YES | **PASS** | Cast, Gemm, Relu, Softmax | OK |
| `lhc_jet_tagger_qdq_fp8` | derived_from_downloaded_cern_pretrained | `qdq_fp8` | YES | YES | YES | **PASS** | DequantizeLinear, Gemm, QuantizeLinear, Relu, Softmax | OK |
| `lhc_jet_tagger_qdq_int8` | derived_from_downloaded_cern_pretrained | `qdq_int8` | YES | YES | YES | **PASS** | DequantizeLinear, Gemm, QuantizeLinear, Relu, Softmax | OK |
| `lhc_jet_tagger_qonnx_i8` | derived_from_downloaded_cern_pretrained | `qonnx_i8` | YES | YES | YES | **PASS** | Gemm, Relu, Softmax, qonnx.custom_op.general:Quant | same_dtype_oracle=unavailable (QONNX custom op unsupported by ORT) |
| `qkeras_jettagging_raw` | downloaded_cern_pretrained | `raw_qonnx` | NO | NO | NO | **FAIL_PARSE** | Add, MatMul, Relu, Softmax, finn.custom_op.general:Quant | [PARSE_ERROR] TMVA::SOFIE Operator type finn.custom_op.general::Quant is not yet supported |

## Detailed Failure & Caveat Diagnostics

### `cms_deepak8_fp32` (`fp32`, provenance: derived_from_downloaded_cern_pretrained)
- **Status:** `FAIL_PARSE` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** pfcand:FLOAT[4,42,100,1], sv:FLOAT[4,15,7,1]
- **ONNX outputs:** softmax:FLOAT[4,17]
- **ONNX ops:** Add, Concat, Conv, Flatten, Gemm, GlobalAveragePool, Mul, Relu, Softmax
- **SHA-256:** `54940380e2df77d1d478cfff3fd75c904ef59cc473085c161f826c095f14925f`
- **Exact SOFIE diagnostic:**
```text
[PARSE_ERROR] TMVA::SOFIE ONNX Parser Binary op has input tensor _plus0 but its type is not yet registered
```

### `cms_deepak8_bf16` (`bf16`, provenance: derived_from_downloaded_cern_pretrained)
- **Status:** `FAIL_CODEGEN` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** pfcand:FLOAT[4,42,100,1], sv:FLOAT[4,15,7,1]
- **ONNX outputs:** softmax:FLOAT[4,17]
- **ONNX ops:** Add, Cast, Concat, Conv, Flatten, Gemm, GlobalAveragePool, Mul, Relu, Softmax
- **SHA-256:** `0df0da8bc5d9448a41ca18f8037a500c673d752b4c57e6804b3f3d4fc63aff35`
- **Exact SOFIE diagnostic:**
```text
[CODEGEN_ERROR] sofie: intermediate tensor with name pfcand_stage1_unit1_relu1_f already exists
```

### `cms_deepak8_fp16` (`fp16`, provenance: derived_from_downloaded_cern_pretrained)
- **Status:** `FAIL_CODEGEN` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** pfcand:FLOAT[4,42,100,1], sv:FLOAT[4,15,7,1]
- **ONNX outputs:** softmax:FLOAT[4,17]
- **ONNX ops:** Add, Cast, Concat, Conv, Flatten, Gemm, GlobalAveragePool, Mul, Relu, Softmax
- **SHA-256:** `81969fb0bfeb0f0bcb3b411b75bef985e8e366b4d5a8cf05a9ef220cd0803e59`
- **Exact SOFIE diagnostic:**
```text
[CODEGEN_ERROR] sofie: intermediate tensor with name pfcand_stage1_unit1_relu1_f already exists
```

### `cms_deepak8_raw` (`raw_fp32`, provenance: downloaded_cern_pretrained)
- **Status:** `FAIL_PARSE` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** pfcand:FLOAT[?,42,100,1], sv:FLOAT[?,15,7,1]
- **ONNX outputs:** softmax:FLOAT[?,17]
- **ONNX ops:** Add, BatchNormalization, Concat, Conv, Dropout, Flatten, Gemm, GlobalAveragePool, Relu, Softmax
- **SHA-256:** `444e90237f2755e9c22e5011449cf6451f568d1efe49a03032cf8d3d0af18f8c`
- **Exact SOFIE diagnostic:**
```text
[PARSE_ERROR] TMVA::SOFIE ONNX file error: Valueinfoproto pfcand has neither dim_value nor dim_param!
```

### `cms_deepdoublex_bvl_raw` (`raw_fp32`, provenance: downloaded_cern_pretrained)
- **Status:** `FAIL_CODEGEN` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** input_1:FLOAT[N,1,5], input_2:FLOAT[N,60,8], input_3:FLOAT[N,40,21], input_4:FLOAT[N,5,7]
- **ONNX outputs:** ID_pred:FLOAT[N,2]
- **ONNX ops:** Add, BatchNormalization, Concat, Conv, Flatten, GRU, MatMul, Relu, Reshape, Softmax, Transpose
- **SHA-256:** `75534f02fcbc72e52a9802e1dee6685ca5f934ab45df1e1b56df41de9c2b91d5`
- **Exact SOFIE diagnostic:**
```text
[CODEGEN_ERROR] SOFIE tensor [input_101_transposed] is a dynamic tensor. Use GetDynamicTensorShape instead of GetTensorShape
```

### `cms_particlenet_ak4_hlt_raw` (`raw_fp32`, provenance: downloaded_cern_pretrained)
- **Status:** `FAIL_PARSE` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** pf_points:FLOAT[N,2,n_pf], pf_features:FLOAT[N,23,n_pf], pf_mask:FLOAT[N,1,n_pf], sv_points:FLOAT[N,2,n_sv], sv_features:FLOAT[N,11,n_sv], sv_mask:FLOAT[N,1,n_sv]
- **ONNX outputs:** output:FLOAT[N,7]
- **ONNX ops:** Add, BatchNormalization, Cast, Concat, Constant, ConstantOfShape, Conv, Div, Equal, Expand, Gather, Gemm, MatMul, Max, Mul, Neg, Pow, Range, ReduceMean, ReduceSum, Relu, Reshape, Shape, Slice, Softmax, Sub, Tile, TopK, Transpose, Unsqueeze
- **SHA-256:** `aa099e1142c1dff3e542391bdf4a1131678d7a42520f66897dd4ead1c501b686`
- **Exact SOFIE diagnostic:**
```text
[PARSE_ERROR] TMVA::SOFIE ONNX Parser relu op has input tensor/pn/edge_convs.0/Add_1_output_0 but its type is not yet registered
```

### `qkeras_jettagging_raw` (`raw_qonnx`, provenance: downloaded_cern_pretrained)
- **Status:** `FAIL_PARSE` (parse_ok=False, compile_ok=False, run_ok=False)
- **ONNX inputs:** global_in:FLOAT[1,16]
- **ONNX outputs:** global_out:FLOAT[1,5]
- **ONNX ops:** Add, MatMul, Relu, Softmax, finn.custom_op.general:Quant
- **SHA-256:** `1d9aa7e299790c8fdfad84a8c9de174f68cd3c1d2257f740e3951fa166f2f199`
- **Exact SOFIE diagnostic:**
```text
[PARSE_ERROR] TMVA::SOFIE Operator type finn.custom_op.general::Quant is not yet supported
```

