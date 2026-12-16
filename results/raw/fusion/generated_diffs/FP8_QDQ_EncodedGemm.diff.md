# Generated Header Diff: `FP8_QDQ_EncodedGemm`

- **ONNX SHA-256:** `6ab13f08d258169cbf7edfc5c159b1a0a627820636087469e08e62c6548d9469`
- **Category:** Priority 4 (FP8 encoded GEMM)
- **Shape / Dtype:** `8x16x16` / `fp8_e4m3`
- **Fusion Observed:** `true` (expected: `true`)
- **Evidence:** baseline matmulFp8Fp8=0, matmulFp8Fp32=2, epilogues=2 -> experimental matmulFp8Fp8=1, matmulFp8Fp32=1, epilogues=1
- **Baseline workflow:** `// SOFIE quantization workflow: 2 operators lowered, 5 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 2 operators lowered, 5 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (3):** `QuantEncodeKernel_op_0, QuantizedDenseEpilogueKernel_op_3, QuantizedDenseEpilogueKernel_op_7`
- **Experimental kernels (2):** `QuantEncodeKernel_op_0, QuantizedDenseEpilogueKernel_op_7`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=2`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=1`, `matmulFp8Fp32=1`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/FP8_QDQ_EncodedGemm.hxx
+++ experimental/FP8_QDQ_EncodedGemm.hxx
@@ -1,3 +1,3 @@
-//Code generated automatically by TMVA for GPU Inference using ALPAKA of Model file [FP8_QDQ_EncodedGemm.onnx] at [Wed Dec 16 23:09:28 2026] 
+//Code generated automatically by TMVA for GPU Inference using ALPAKA of Model file [FP8_QDQ_EncodedGemm.onnx] at [Wed Dec 16 23:09:29 2026] 
 
 #ifndef SOFIE_FP8_QDQ_ENCODEDGEMM_HXX
@@ -21,4 +21,10 @@
 #ifndef SOFIE_ALPAKA_WORKDIV_DEFINED
 #define SOFIE_ALPAKA_WORKDIV_DEFINED
+template<typename TAcc>
+inline constexpr bool sofie_is_serial_acc = false;
+#if defined(ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED)
+template<typename TDim, typename TIdx>
+inline constexpr bool sofie_is_serial_acc<alpaka::AccCpuSerial<TDim, TIdx>> = true;
+#endif
 template<typename TDim, typename TIdx>
 inline alpaka::WorkDivMembers<TDim, TIdx> sofie_workdiv(
@@ -31,4 +37,11 @@
         alpaka::Vec<TDim, TIdx>::all(blockSz),
         alpaka::Vec<TDim, TIdx>::all(TIdx{1}));
+}
+template<typename TAcc, typename TDim, typename TIdx>
+inline alpaka::WorkDivMembers<TDim, TIdx> sofie_workdiv(
+    alpaka::Vec<TDim, TIdx> const& numElems,
+    TIdx blockSz = sofie_is_serial_acc<TAcc> ? TIdx{1} : TIdx{256})
+{
+    return sofie_workdiv(numElems, sofie_is_serial_acc<TAcc> ? TIdx{1} : blockSz);
 }
 #endif // SOFIE_ALPAKA_WORKDIV_DEFINED
@@ -182,17 +195,4 @@
    };
 
-//------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_3
-   struct QuantizedDenseEpilogueKernel_op_3 {
-      template<typename TAcc, typename TA, typename TS, typename TC, typename TB, typename TOut>
-      ALPAKA_FN_ACC void operator()(TAcc const & acc, TA const * accumulator, TS const * scales, TC const * columnSums, TB const * bias, TOut * y, std::size_t const n) const {
-         auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
-         if (idx >= n) return;
-         std::size_t const col = idx % 16;
-         double v = 1 * static_cast<double>(accumulator[idx]) + static_cast<double>(bias[col]);
-         v = v < 0.0 ? 0.0 : v;
-         y[idx] = static_cast<std::remove_reference_t<decltype(y[idx])>>(SOFIE::QuantCodec::EncodeE4M3Scaled(v, 0.25));
-      }
-   };
-
 //------ QUANTIZED_DENSE_EPILOGUE_KERNEL_ALPAKA op_7
    struct QuantizedDenseEpilogueKernel_op_7 {
@@ -216,5 +216,13 @@
 using DevAcc = alpaka::Dev<Acc>;
 
-using QueueProperty = alpaka::NonBlocking;
+template<typename TDim, typename TIdx>
+static alpaka::WorkDivMembers<TDim, TIdx> sofie_workdiv(
+    alpaka::Vec<TDim, TIdx> const& numElems,
+    TIdx blockSz = sofie_is_serial_acc<Acc> ? TIdx{1} : TIdx{256})
+{
+    return ::sofie_workdiv<Acc>(numElems, blockSz);
+}
+
+using QueueProperty = std::conditional_t<sofie_is_serial_acc<Acc>, alpaka::Blocking, alpaka::NonBlocking>;
 using QueueAcc = alpaka::Queue<Acc, QueueProperty>;
 
@@ -263,8 +271,8 @@
 float tensor_Y_qdense_sx[1] = { 0.25};
 BufF1D deviceBuf_Y_qdense_sx = alpaka::allocBuf<float, Idx>(devAcc, Ext1D::all(Idx{1}));
-float tensor_h_qdense_bias[16] = { -1.5, 1, -1, 1.5, -0.5, 2, 0, -2, 0.5, -1.5, 1, -1, 1.5, -0.5, 2, 0};
-BufF1D deviceBuf_h_qdense_bias = alpaka::allocBuf<float, Idx>(devAcc, Ext1D::all(Idx{16}));
 float tensor_h_qdense_sx[1] = { 0.03125};
 BufF1D deviceBuf_h_qdense_sx = alpaka::allocBuf<float, Idx>(devAcc, Ext1D::all(Idx{1}));
+uint16_t tensor_h_qdense_fused_bias[16] = { 49088, 16256, 49024, 16320, 48896, 16384, 0, 49152, 16128, 49088, 16256, 49024, 16320, 48896, 16384, 0};
+BufUI161D deviceBuf_h_qdense_fused_bias = alpaka::allocBuf<uint16_t, Idx>(devAcc, Ext1D::all(Idx{16}));
 std::vector<uint8_t> fTensor_w1_fp8 = { 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56};
 const uint8_t * tensor_w1_fp8 = fTensor_w1_fp8.data();
@@ -275,7 +283,8 @@
 float tensor_h_qdense_sw[1] = { 1};
 BufF1D deviceBuf_h_qdense_sw = alpaka::allocBuf<float, Idx>(devAcc, Ext1D::all(Idx{1}));
+float tensor_h_qdense_sd[1] = { 4};
+BufF1D deviceBuf_h_qdense_sd = alpaka::allocBuf<float, Idx>(devAcc, Ext1D::all(Idx{1}));
 
 //--- declare and allocate live intermediate tensors
-BufF1D deviceBuf_h_qdense_acc = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{128}));
 BufF1D deviceBuf_Y_qdense_acc = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{128}));
 BufF1D deviceBuf_Y = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{128}));
@@ -301,8 +310,8 @@
      auto hostBuf_Y_qdense_sx = alpaka::createView(hostAcc, tensor_Y_qdense_sx, 1);
      alpaka::memcpy(queue, deviceBuf_Y_qdense_sx, hostBuf_Y_qdense_sx);
-     auto hostBuf_h_qdense_bias = alpaka::createView(hostAcc, tensor_h_qdense_bias, 16);
-     alpaka::memcpy(queue, deviceBuf_h_qdense_bias, hostBuf_h_qdense_bias);
      auto hostBuf_h_qdense_sx = alpaka::createView(hostAcc, tensor_h_qdense_sx, 1);
      alpaka::memcpy(queue, deviceBuf_h_qdense_sx, hostBuf_h_qdense_sx);
+     auto hostBuf_h_qdense_fused_bias = alpaka::createView(hostAcc, tensor_h_qdense_fused_bias, 16);
+     alpaka::memcpy(queue, deviceBuf_h_qdense_fused_bias, hostBuf_h_qdense_fused_bias);
      auto hostBuf_w1_fp8 = alpaka::createView(hostAcc, tensor_w1_fp8, 256);
      alpaka::memcpy(queue, deviceBuf_w1_fp8, hostBuf_w1_fp8);
@@ -311,4 +320,6 @@
      auto hostBuf_h_qdense_sw = alpaka::createView(hostAcc, tensor_h_qdense_sw, 1);
      alpaka::memcpy(queue, deviceBuf_h_qdense_sw, hostBuf_h_qdense_sw);
+     auto hostBuf_h_qdense_sd = alpaka::createView(hostAcc, tensor_h_qdense_sd, 1);
+     alpaka::memcpy(queue, deviceBuf_h_qdense_sd, hostBuf_h_qdense_sd);
 //---- allocate the intermediate dynamic tensors
 
@@ -334,8 +345,8 @@
      auto hostBuf_Y_qdense_sx = alpaka::createView(hostAcc, tensor_Y_qdense_sx, 1);
      alpaka::memcpy(queue, deviceBuf_Y_qdense_sx, hostBuf_Y_qdense_sx);
-     auto hostBuf_h_qdense_bias = alpaka::createView(hostAcc, tensor_h_qdense_bias, 16);
-     alpaka::memcpy(queue, deviceBuf_h_qdense_bias, hostBuf_h_qdense_bias);
      auto hostBuf_h_qdense_sx = alpaka::createView(hostAcc, tensor_h_qdense_sx, 1);
      alpaka::memcpy(queue, deviceBuf_h_qdense_sx, hostBuf_h_qdense_sx);
+     auto hostBuf_h_qdense_fused_bias = alpaka::createView(hostAcc, tensor_h_qdense_fused_bias, 16);
+     alpaka::memcpy(queue, deviceBuf_h_qdense_fused_bias, hostBuf_h_qdense_fused_bias);
      auto hostBuf_w1_fp8 = alpaka::createView(hostAcc, tensor_w1_fp8, 256);
      alpaka::memcpy(queue, deviceBuf_w1_fp8, hostBuf_w1_fp8);
@@ -344,4 +355,6 @@
      auto hostBuf_h_qdense_sw = alpaka::createView(hostAcc, tensor_h_qdense_sw, 1);
      alpaka::memcpy(queue, deviceBuf_h_qdense_sw, hostBuf_h_qdense_sw);
+     auto hostBuf_h_qdense_sd = alpaka::createView(hostAcc, tensor_h_qdense_sd, 1);
+     alpaka::memcpy(queue, deviceBuf_h_qdense_sd, hostBuf_h_qdense_sd);
 //---- allocate the intermediate dynamic tensors
 
@@ -350,5 +363,4 @@
 
    QuantEncodeKernel_op_0 quantEncodeKernel_op_0;
-   QuantizedDenseEpilogueKernel_op_3 quantizedDenseEpilogueKernel_op_3;
    QuantizedDenseEpilogueKernel_op_7 quantizedDenseEpilogueKernel_op_7;
 
@@ -364,9 +376,5 @@
    if constexpr (requires { std::remove_reference_t<decltype(blas)>::Fp8IsFnuz; })
       static_assert(!std::remove_reference_t<decltype(blas)>::Fp8IsFnuz, "SOFIE quantizes to OCP E4M3FN, but this HIP target uses the FNUZ float8 formats");
-   blas.matmulFp8Fp32('t', 'n', 16, 8, 16, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w1_fp8)), alpaka::getPtrNative(deviceBuf_h_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_x_q)), alpaka::getPtrNative(deviceBuf_h_qdense_sx), static_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(nullptr), alpaka::getPtrNative(deviceBuf_h_qdense_acc), Epilogue::Default);
-   {
-      auto const workDiv = sofie_workdiv(Vec::all(Idx{128}));
-      alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv, quantizedDenseEpilogueKernel_op_3, alpaka::getPtrNative(deviceBuf_h_qdense_acc), static_cast<float const *>(nullptr), static_cast<std::int32_t const *>(nullptr), alpaka::getPtrNative(deviceBuf_h_qdense_bias), alpaka::getPtrNative(deviceBuf_h_q), static_cast<std::size_t>(128)));
-   }
+   blas.matmulFp8Fp8('t', 'n', 16, 8, 16, 1.0f, reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_w1_fp8)), alpaka::getPtrNative(deviceBuf_h_qdense_sw), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type const *>(alpaka::getPtrNative(deviceBuf_x_q)), alpaka::getPtrNative(deviceBuf_h_qdense_sx), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Bf16Type const *>(alpaka::getPtrNative(deviceBuf_h_qdense_fused_bias)), reinterpret_cast<typename std::remove_reference_t<decltype(blas)>::Fp8E4M3Type *>(alpaka::getPtrNative(deviceBuf_h_q)), alpaka::getPtrNative(deviceBuf_h_qdense_sd), Epilogue::ReluBias);
 
 //------ QUANTIZED_DENSE_LINEAR op_7 (e4m3, batch 1, M=8 N=16 K=16)
@@ -396,5 +404,4 @@
 
 void resetState(QueueAcc& queue) {
-   alpaka::memset(queue, deviceBuf_h_qdense_acc, 0);
    alpaka::memset(queue, deviceBuf_Y_qdense_acc, 0);
    alpaka::memset(queue, deviceBuf_Y, 0);
```
