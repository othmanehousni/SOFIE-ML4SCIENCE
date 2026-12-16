# Generated Header Diff: `ONNX_QDQ_QuantConv_Sigmoid`

- **ONNX SHA-256:** `13482e20369f3f270ca7b3ab310882170dfe55b10ec66195b433013ff2581964`
- **Category:** Priority 3 (Conv epilogue)
- **Shape / Dtype:** `1x64x256` / `int8_qdq`
- **Fusion Observed:** `true` (expected: `true`)
- **Evidence:** baseline kernels=3 (FusedEltwise=1) -> experimental kernels=2 (FusedEltwise=0, activation absorbed into epilogue)
- **Baseline workflow:** `// SOFIE quantization workflow: 1 operators lowered, 4 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 0 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (3):** `QuantizedConvIm2ColKernel_op_2, QuantizedConvEpilogueKernel_op_2, FusedEltwiseKernel_5_6`
- **Experimental kernels (2):** `QuantizedConvIm2ColKernel_op_2, QuantizedConvEpilogueKernel_op_2`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/ONNX_QDQ_QuantConv_Sigmoid.hxx
+++ experimental/ONNX_QDQ_QuantConv_Sigmoid.hxx
@@ -20,4 +20,10 @@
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
@@ -30,4 +36,11 @@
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
@@ -71,5 +84,5 @@
 #endif // __CUDA_ARCH__
 #endif // SOFIE_ALPAKA_DEVICE_MATH_DEFINED
-// SOFIE quantization workflow: 1 operators lowered, 4 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
+// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 0 kept (SOFIE_QUANT_TRACE=1 explains each)
 
 // SOFIE quantization codec (from SOFIE/quantization/spec/RQuantization_Codec.hxx)
@@ -185,22 +198,9 @@
          std::size_t const oc = (idx / 256) % 64;
          double v = 0.0078125 * static_cast<double>(accumulator[idx]);
-         y[idx] = static_cast<float>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(SOFIE::QuantCodec::EncodeInteger(v, 0.25, 0.0, -128, 127, 0)), 0.25, 0.0));
+         v = SOFIE::QuantCodec::DecodeInteger(static_cast<double>(SOFIE::QuantCodec::EncodeInteger(v, 0.25, 0.0, -128, 127, 0)), 0.25, 0.0);
+         v = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(v))));
+         y[idx] = static_cast<std::remove_reference_t<decltype(y[idx])>>(SOFIE::QuantCodec::EncodeInteger(v, 0.00390625, -128.0, -128, 127, 0));
       }
    };
-
-//------ FUSED_ELTWISE_KERNEL_5_6
-struct FusedEltwiseKernel_5_6 {
-   template<typename TAcc, typename TIn0, typename TOut>
-   ALPAKA_FN_ACC void operator()(TAcc const& acc, TIn0 const* __restrict__ in0, TOut* __restrict__ out, std::size_t n) const {
-      const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
-      if (idx < n) {
-         TIn0 const a0 = in0[idx];
-         float v1;
-         { using T = float; v1 = static_cast<T>(1) / (static_cast<T>(1) + exp(-(a0))); }
-         const auto v2 = SOFIE::QuantCodec::EncodeInteger(static_cast<double>(v1), 0.00390625, -128.0, -128, 127, 0);
-         out[idx] = static_cast<TOut>(v2);
-      }
-   }
-};
 
 
@@ -213,5 +213,13 @@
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
 
@@ -262,5 +270,4 @@
 //--- declare and allocate live intermediate tensors
 BufI81D deviceBuf_output = alpaka::allocBuf<int8_t, size_t>(devAcc, Ext1D::all(Idx{16384}));
-BufF1D deviceBuf_conv_dq = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{16384}));
 BufI321D deviceBuf_conv_qconv_acc = alpaka::allocBuf<int32_t, size_t>(devAcc, Ext1D::all(Idx{16384}));
 BufI81D deviceBuf_conv_qconv_col = alpaka::allocBuf<int8_t, size_t>(devAcc, Ext1D::all(Idx{16384}));
@@ -310,5 +317,4 @@
    QuantizedConvIm2ColKernel_op_2 quantizedConvIm2ColKernel_op_2;
    QuantizedConvEpilogueKernel_op_2 quantizedConvEpilogueKernel_op_2;
-   FusedEltwiseKernel_5_6 fusedEltwiseKernel_5_6;
 
 
@@ -324,14 +330,5 @@
    {
       auto const workDiv = sofie_workdiv(Vec::all(Idx{16384}));
-      alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv, quantizedConvEpilogueKernel_op_2, alpaka::getPtrNative(deviceBuf_conv_qconv_acc), static_cast<float const *>(nullptr), static_cast<std::int32_t const *>(nullptr), static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_conv_dq), static_cast<std::size_t>(16384)));
-   }
-
-//------ FUSED_ELTWISE_GPU_ALPAKA_5_6
-   {
-      auto const elementsPerThread_fused_5_6 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_5_6 = Vec::all(Idx{16384});
-      auto const workDiv_fused_5_6 = sofie_workdiv(elementsPerGrid_fused_5_6);
-      auto task_fused_5_6 = alpaka::createTaskKernel<Acc>(workDiv_fused_5_6, fusedEltwiseKernel_5_6, alpaka::getPtrNative(deviceBuf_conv_dq), alpaka::getPtrNative(deviceBuf_output), static_cast<Idx>(16384));
-      alpaka::enqueue(queue, task_fused_5_6);
+      alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv, quantizedConvEpilogueKernel_op_2, alpaka::getPtrNative(deviceBuf_conv_qconv_acc), static_cast<float const *>(nullptr), static_cast<std::int32_t const *>(nullptr), static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_output), static_cast<std::size_t>(16384)));
    }
 
@@ -348,5 +345,4 @@
 void resetState(QueueAcc& queue) {
    alpaka::memset(queue, deviceBuf_output, 0);
-   alpaka::memset(queue, deviceBuf_conv_dq, 0);
    alpaka::memset(queue, deviceBuf_conv_qconv_acc, 0);
    alpaka::memset(queue, deviceBuf_conv_qconv_col, 0);
```
