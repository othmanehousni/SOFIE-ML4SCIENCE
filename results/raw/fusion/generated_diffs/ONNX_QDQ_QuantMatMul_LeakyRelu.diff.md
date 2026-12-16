# Generated Header Diff: `ONNX_QDQ_QuantMatMul_LeakyRelu`

- **ONNX SHA-256:** `211ccabf1c58b18286ca7def21c84d0796f53ef8a3c00712e984264fd8116788`
- **Category:** Priority 3 (Dense epilogue)
- **Shape / Dtype:** `256x64x64` / `int8_qdq`
- **Fusion Observed:** `true` (expected: `true`)
- **Evidence:** baseline kernels=2 (FusedEltwise=1) -> experimental kernels=1 (FusedEltwise=0, activation absorbed into epilogue)
- **Baseline workflow:** `// SOFIE quantization workflow: 1 operators lowered, 4 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 0 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (2):** `QuantizedDenseEpilogueKernel_op_2, FusedEltwiseKernel_5_6`
- **Experimental kernels (1):** `QuantizedDenseEpilogueKernel_op_2`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/ONNX_QDQ_QuantMatMul_LeakyRelu.hxx
+++ experimental/ONNX_QDQ_QuantMatMul_LeakyRelu.hxx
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
@@ -72,5 +85,5 @@
 #endif // __CUDA_ARCH__
 #endif // SOFIE_ALPAKA_DEVICE_MATH_DEFINED
-// SOFIE quantization workflow: 1 operators lowered, 4 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
+// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 0 kept (SOFIE_QUANT_TRACE=1 explains each)
 
 // SOFIE quantization codec (from SOFIE/quantization/spec/RQuantization_Codec.hxx)
@@ -166,22 +179,9 @@
          std::size_t const col = idx % 64;
          double v = 0.00048828125 * static_cast<double>(accumulator[idx]);
-         y[idx] = static_cast<float>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(SOFIE::QuantCodec::EncodeInteger(v, 0.03125, 5.0, -128, 127, 0)), 0.03125, 5.0));
+         v = SOFIE::QuantCodec::DecodeInteger(static_cast<double>(SOFIE::QuantCodec::EncodeInteger(v, 0.03125, 5.0, -128, 127, 0)), 0.03125, 5.0);
+         v = v < 0.0 ? 0.125 * v : v;
+         y[idx] = static_cast<std::remove_reference_t<decltype(y[idx])>>(SOFIE::QuantCodec::EncodeInteger(v, 0.015625, 0.0, -128, 127, 0));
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
-         { using T = float; v1 = ((a0 >= 0) ? a0 : 0.125000 * a0); }
-         const auto v2 = SOFIE::QuantCodec::EncodeInteger(static_cast<double>(v1), 0.015625, 0.0, -128, 127, 0);
-         out[idx] = static_cast<TOut>(v2);
-      }
-   }
-};
 
 
@@ -194,5 +194,13 @@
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
 
@@ -244,5 +252,4 @@
 BufI81D deviceBuf_output = alpaka::allocBuf<int8_t, size_t>(devAcc, Ext1D::all(Idx{16384}));
 BufI321D deviceBuf_mm_qdense_acc = alpaka::allocBuf<int32_t, size_t>(devAcc, Ext1D::all(Idx{16384}));
-BufF1D deviceBuf_mm_dq = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{16384}));
 public:
 
@@ -289,5 +296,4 @@
 
    QuantizedDenseEpilogueKernel_op_2 quantizedDenseEpilogueKernel_op_2;
-   FusedEltwiseKernel_5_6 fusedEltwiseKernel_5_6;
 
 
@@ -298,14 +304,5 @@
    {
       auto const workDiv = sofie_workdiv(Vec::all(Idx{16384}));
-      alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv, quantizedDenseEpilogueKernel_op_2, alpaka::getPtrNative(deviceBuf_mm_qdense_acc), static_cast<float const *>(nullptr), static_cast<std::int32_t const *>(nullptr), static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_mm_dq), static_cast<std::size_t>(16384)));
-   }
-
-//------ FUSED_ELTWISE_GPU_ALPAKA_5_6
-   {
-      auto const elementsPerThread_fused_5_6 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_5_6 = Vec::all(Idx{16384});
-      auto const workDiv_fused_5_6 = sofie_workdiv(elementsPerGrid_fused_5_6);
-      auto task_fused_5_6 = alpaka::createTaskKernel<Acc>(workDiv_fused_5_6, fusedEltwiseKernel_5_6, alpaka::getPtrNative(deviceBuf_mm_dq), alpaka::getPtrNative(deviceBuf_output), static_cast<Idx>(16384));
-      alpaka::enqueue(queue, task_fused_5_6);
+      alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv, quantizedDenseEpilogueKernel_op_2, alpaka::getPtrNative(deviceBuf_mm_qdense_acc), static_cast<float const *>(nullptr), static_cast<std::int32_t const *>(nullptr), static_cast<float const *>(nullptr), alpaka::getPtrNative(deviceBuf_output), static_cast<std::size_t>(16384)));
    }
 
@@ -323,5 +320,4 @@
    alpaka::memset(queue, deviceBuf_output, 0);
    alpaka::memset(queue, deviceBuf_mm_qdense_acc, 0);
-   alpaka::memset(queue, deviceBuf_mm_dq, 0);
    alpaka::wait(queue);
 }
```
