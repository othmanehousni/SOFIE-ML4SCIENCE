# Real Physics ONNX Compatibility Report (SOFIE Alpaka)

- **Backend:** `alpaka_cpu`
- **Models evaluated:** 25 (15 PASS, 10 FAIL)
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
| `higgs_mlp_fp32` | exported_physics_architecture | `fp32` | YES | NO | NO | **FAIL_COMPILE** | Gemm, Relu, Sigmoid | /tmp/swarm-sofie-physics/models/higgs_mlp_fp32/higgs_mlp_fp32.hxx:216:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} h... |
| `higgs_mlp_bf16` | exported_physics_architecture | `bf16` | YES | YES | YES | **PASS** | Cast, Gemm, Relu, Sigmoid | same_dtype_oracle=onnx_reference |
| `higgs_mlp_fp16` | exported_physics_architecture | `fp16` | YES | YES | YES | **PASS** | Cast, Gemm, Relu, Sigmoid | OK |
| `higgs_mlp_qdq_fp8` | exported_physics_architecture | `qdq_fp8` | YES | YES | YES | **PASS** | DequantizeLinear, Gemm, QuantizeLinear, Relu, Sigmoid | OK |
| `higgs_mlp_qdq_int8` | exported_physics_architecture | `qdq_int8` | YES | YES | YES | **PASS** | DequantizeLinear, Gemm, QuantizeLinear, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_fp32` | exported_physics_architecture | `fp32` | YES | NO | NO | **FAIL_COMPILE** | Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid | /tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/lhc_jet_conv_deepsets_fp32.hxx:555:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’... |
| `lhc_jet_conv_deepsets_bf16` | exported_physics_architecture | `bf16` | YES | YES | YES | **PASS** | Cast, Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid | same_dtype_oracle=onnx_reference |
| `lhc_jet_conv_deepsets_fp16` | exported_physics_architecture | `fp16` | YES | YES | YES | **PASS** | Cast, Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_qdq_fp8` | exported_physics_architecture | `qdq_fp8` | YES | YES | YES | **PASS** | Conv, DequantizeLinear, Gemm, LeakyRelu, MaxPool, QuantizeLinear, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_conv_deepsets_qdq_int8` | exported_physics_architecture | `qdq_int8` | YES | YES | YES | **PASS** | Conv, DequantizeLinear, Gemm, LeakyRelu, MaxPool, QuantizeLinear, ReduceMean, Relu, Sigmoid | OK |
| `lhc_jet_tagger_fp32` | derived_from_downloaded_cern_pretrained | `fp32` | YES | NO | NO | **FAIL_COMPILE** | Gemm, Relu, Softmax | /tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/lhc_jet_tagger_fp32.hxx:315:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class B... |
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

### `higgs_mlp_fp32` (`fp32`, provenance: exported_physics_architecture)
- **Status:** `FAIL_COMPILE` (parse_ok=True, compile_ok=False, run_ok=False)
- **ONNX inputs:** input:FLOAT[64,7]
- **ONNX outputs:** output:FLOAT[64,1]
- **ONNX ops:** Gemm, Relu, Sigmoid
- **SHA-256:** `c20fe638b9f3c3f9cdb582ff1a78def6b88df9a4842417c11428fc6c503cacb4`
- **Exact SOFIE diagnostic:**
```text
In file included from /tmp/swarm-sofie-physics/models/higgs_mlp_fp32/driver.cxx:16:
/tmp/swarm-sofie-physics/models/higgs_mlp_fp32/higgs_mlp_fp32.hxx: In instantiation of ‘SOFIE_higgs_mlp_fp32::Session<tagAcc>::Session(std::string) [with tagAcc = alpaka::TagCpuSerial; std::string = std::__cxx11::basic_string<char>]’:
/tmp/swarm-sofie-physics/models/higgs_mlp_fp32/driver.cxx:112:63:   required from here
  112 |       SOFIE_higgs_mlp_fp32::Session<AccTag> session(weightFile);
      |                                                               ^
/tmp/swarm-sofie-physics/models/higgs_mlp_fp32/higgs_mlp_fp32.hxx:216:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  216 | blas.addOperationConfig(64, 64, 7, 7, 7, 64, 't', 'n', Epilogue::ReluBias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/higgs_mlp_fp32/higgs_mlp_fp32.hxx:218:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  218 | blas.addOperationConfig(64, 64, 64, 64, 64, 64, 't', 'n', Epilogue::ReluBias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/higgs_mlp_fp32/higgs_mlp_fp32.hxx:220:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  220 | blas.addOperationConfig(1, 64, 64, 64, 64, 1, 't', 'n', Epilogue::Bias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
```

### `lhc_jet_conv_deepsets_fp32` (`fp32`, provenance: exported_physics_architecture)
- **Status:** `FAIL_COMPILE` (parse_ok=True, compile_ok=False, run_ok=False)
- **ONNX inputs:** input:FLOAT[16,16,32]
- **ONNX outputs:** output:FLOAT[16,5]
- **ONNX ops:** Conv, Gemm, LeakyRelu, MaxPool, ReduceMean, Relu, Sigmoid
- **SHA-256:** `6394cea178a0b32e87561b801782cf8dd740839f3d0ebc22ad06abb12953c335`
- **Exact SOFIE diagnostic:**
```text
In file included from /tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/driver.cxx:16:
/tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/lhc_jet_conv_deepsets_fp32.hxx: In instantiation of ‘SOFIE_lhc_jet_conv_deepsets_fp32::Session<tagAcc>::Session(std::string) [with tagAcc = alpaka::TagCpuSerial; std::string = std::__cxx11::basic_string<char>]’:
/tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/driver.cxx:112:75:   required from here
  112 |       SOFIE_lhc_jet_conv_deepsets_fp32::Session<AccTag> session(weightFile);
      |                                                                           ^
/tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/lhc_jet_conv_deepsets_fp32.hxx:555:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  555 | blas.addOperationConfig(32, 32, 48, 32, 48, 32, 'n', 'n', Epilogue::Default);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/lhc_jet_conv_deepsets_fp32.hxx:557:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  557 | blas.addOperationConfig(16, 64, 96, 16, 96, 16, 'n', 'n', Epilogue::Default);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/lhc_jet_conv_deepsets_fp32.hxx:559:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  559 | blas.addOperationConfig(32, 16, 64, 64, 64, 32, 't', 'n', Epilogue::Bias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/lhc_jet_conv_deepsets_fp32/lhc_jet_conv_deepsets_fp32.hxx:561:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  561 | blas.addOperationConfig(5, 16, 32, 32, 32, 5, 't', 'n', Epilogue::Bias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
```

### `lhc_jet_tagger_fp32` (`fp32`, provenance: derived_from_downloaded_cern_pretrained)
- **Status:** `FAIL_COMPILE` (parse_ok=True, compile_ok=False, run_ok=False)
- **ONNX inputs:** input:FLOAT[64,16]
- **ONNX outputs:** output:FLOAT[64,5]
- **ONNX ops:** Gemm, Relu, Softmax
- **SHA-256:** `e2d7c9d62c26d3bea0b77776b923bece53b3642fa9a7e29693091015a75565b2`
- **Exact SOFIE diagnostic:**
```text
In file included from /tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/driver.cxx:16:
/tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/lhc_jet_tagger_fp32.hxx: In instantiation of ‘SOFIE_lhc_jet_tagger_fp32::Session<tagAcc>::Session(std::string) [with tagAcc = alpaka::TagCpuSerial; std::string = std::__cxx11::basic_string<char>]’:
/tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/driver.cxx:112:68:   required from here
  112 |       SOFIE_lhc_jet_tagger_fp32::Session<AccTag> session(weightFile);
      |                                                                    ^
/tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/lhc_jet_tagger_fp32.hxx:315:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  315 | blas.addOperationConfig(64, 64, 16, 16, 16, 64, 't', 'n', Epilogue::ReluBias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/lhc_jet_tagger_fp32.hxx:317:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  317 | blas.addOperationConfig(32, 64, 64, 64, 64, 32, 't', 'n', Epilogue::ReluBias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/lhc_jet_tagger_fp32.hxx:319:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  319 | blas.addOperationConfig(32, 64, 32, 32, 32, 32, 't', 'n', Epilogue::ReluBias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
/tmp/swarm-sofie-physics/models/lhc_jet_tagger_fp32/lhc_jet_tagger_fp32.hxx:321:6: error: ‘sofieBLAS<alpaka::TagCpuSerial>’ {aka ‘class BlasCpu’} has no member named ‘addOperationConfig’
  321 | blas.addOperationConfig(5, 64, 32, 32, 32, 5, 't', 'n', Epilogue::Bias);
      | ~~~~~^~~~~~~~~~~~~~~~~~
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

