# Generated Header Diff: `QDQ_MaxPool`

- **ONNX SHA-256:** `3f1346f57d2acc03d20f8bd484c6f2bfefc9aa6b27dc1d5484aa3706484f94f9`
- **Category:** Priority 1 (Pool)
- **Shape / Dtype:** `2x4x4x4->2x4x2x2` / `int8_qdq`
- **Fusion Observed:** `true` (expected: `true`)
- **Evidence:** baseline kernels=3 (FusedEltwise=2) -> experimental kernels=2 (FusedEltwise=0, inline QuantCodec decode+encode)
- **Baseline workflow:** `// SOFIE quantization workflow: 0 operators lowered, 0 boundaries eliminated, 4 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (3):** `FusedEltwiseKernel_0_1, MaxPoolKernel_op_2, FusedEltwiseKernel_3_4`
- **Experimental kernels (2):** `QuantEncodeKernel_op_0, MaxPoolKernel_op_2`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/QDQ_MaxPool.hxx
+++ experimental/QDQ_MaxPool.hxx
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
-// SOFIE quantization workflow: 0 operators lowered, 0 boundaries eliminated, 4 kept (SOFIE_QUANT_TRACE=1 explains each)
+// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
 
 // SOFIE quantization codec (from SOFIE/quantization/spec/RQuantization_Codec.hxx)
@@ -157,27 +170,24 @@
 //--- ALPAKA Kernels
 
-//------ FUSED_ELTWISE_KERNEL_0_1
-struct FusedEltwiseKernel_0_1 {
-   template<typename TAcc, typename TIn0, typename TOut>
-   ALPAKA_FN_ACC void operator()(TAcc const& acc, TIn0 const* __restrict__ in0, TOut* __restrict__ out, std::size_t n) const {
-      const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
-      if (idx < n) {
-         TIn0 const a0 = in0[idx];
-         const auto v1 = SOFIE::QuantCodec::EncodeInteger(static_cast<double>(a0), 0.25, 0.0, -128, 127, 0);
-         const auto v2 = static_cast<float>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(v1), 0.25, 0.0));
-         out[idx] = static_cast<TOut>(v2);
+//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
+   struct QuantEncodeKernel_op_0 {
+      template<typename TAcc, typename TIn, typename TOut>
+      ALPAKA_FN_ACC void operator()(TAcc const & acc, TIn const * x, TOut * y, std::size_t const length) const {
+         auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
+         if (idx >= length) return;
+         y[idx] = static_cast<TOut>(SOFIE::QuantCodec::EncodeInteger(static_cast<double>(x[idx]), 0.25, 0.0, -128, 127, 0));
       }
-   }
-};
+   };
 
 //------ MAXPOOL_KERNEL_ALPAKA
    struct MaxPoolKernel_op_2 {
-      template<typename TAcc, typename T>
+      template<typename TAcc, typename TIn, typename TOut>
       ALPAKA_FN_ACC void operator()(
          TAcc const& acc,
-         T const* __restrict__ X,
-         T* __restrict__ Y,
+         TIn const* __restrict__ X,
+         TOut* __restrict__ Y,
          std::size_t const totalOut) const {
 
+         using T = float;
          constexpr int H        = 4;
          constexpr int W        = 4;
@@ -207,26 +217,15 @@
                for (int m = j; m < j + kw; ++m) {
                   if (m < 0 || m >= W) continue;
-                  T xv = X[base + l * W + m];
+                  T xv = static_cast<T>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(X[base + l * W + m]), 0.25, 0.0));
                   if (xv > value) value = xv;
                }
             }
-            Y[idx] = value;
+            {
+               double const val_snapped = SOFIE::QuantCodec::DecodeInteger(SOFIE::QuantCodec::EncodeInteger(static_cast<double>(value), 0.25, 0.0, -128, 127), 0.25, 0.0);
+               Y[idx] = static_cast<std::remove_reference_t<decltype(Y[idx])>>(val_snapped);
+            }
          }
       }
    };
-
-//------ FUSED_ELTWISE_KERNEL_3_4
-struct FusedEltwiseKernel_3_4 {
-   template<typename TAcc, typename TIn0, typename TOut>
-   ALPAKA_FN_ACC void operator()(TAcc const& acc, TIn0 const* __restrict__ in0, TOut* __restrict__ out, std::size_t n) const {
-      const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
-      if (idx < n) {
-         TIn0 const a0 = in0[idx];
-         const auto v1 = SOFIE::QuantCodec::EncodeInteger(static_cast<double>(a0), 0.25, 0.0, -128, 127, 0);
-         const auto v2 = static_cast<float>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(v1), 0.25, 0.0));
-         out[idx] = static_cast<TOut>(v2);
-      }
-   }
-};
 
 
@@ -239,5 +238,13 @@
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
 
@@ -278,7 +285,6 @@
 
 //--- declare and allocate live intermediate tensors
-BufF1D deviceBuf_y_f = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{32}));
-BufF1D deviceBuf_x_dq = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{128}));
 BufF1D deviceBuf_y = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{32}));
+BufI81D deviceBuf_x_q = alpaka::allocBuf<int8_t, size_t>(devAcc, Ext1D::all(Idx{128}));
 public:
 
@@ -318,35 +324,21 @@
 }
 
-   FusedEltwiseKernel_0_1 fusedEltwiseKernel_0_1;
+   QuantEncodeKernel_op_0 quantEncodeKernel_op_0;
    MaxPoolKernel_op_2 maxPoolKernel_op_2;
-   FusedEltwiseKernel_3_4 fusedEltwiseKernel_3_4;
 
 
 void _infer_impl(ViewConstF1D const& deviceBuf_x){
 
-//------ FUSED_ELTWISE_GPU_ALPAKA_0_1
-   {
-      auto const elementsPerThread_fused_0_1 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_0_1 = Vec::all(Idx{128});
-      auto const workDiv_fused_0_1 = sofie_workdiv(elementsPerGrid_fused_0_1);
-      auto task_fused_0_1 = alpaka::createTaskKernel<Acc>(workDiv_fused_0_1, fusedEltwiseKernel_0_1, alpaka::getPtrNative(deviceBuf_x), alpaka::getPtrNative(deviceBuf_x_dq), static_cast<Idx>(128));
-      alpaka::enqueue(queue, task_fused_0_1);
-   }
+//------ QUANT_ENCODE op_0 [int8 scale=0.25 zp=0 codes=[-128,127]]
+   auto const elementsPerGrid_x_q = Vec::all(Idx{128});
+   auto const workDiv_x_q = sofie_workdiv(elementsPerGrid_x_q);
+   alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv_x_q, quantEncodeKernel_op_0, alpaka::getPtrNative(deviceBuf_x), alpaka::getPtrNative(deviceBuf_x_q), 128));
 
 //------ MAXPOOL_GPU_ALPAKA
-   auto const elementsPerThread_y_f = Vec::all(static_cast<Idx>(1));
-   auto const elementsPerGrid_y_f = Vec::all(Idx{32});
-   auto const workDiv_y_f = sofie_workdiv(elementsPerGrid_y_f);
-   auto task_y_f = alpaka::createTaskKernel<Acc>(workDiv_y_f, maxPoolKernel_op_2, alpaka::getPtrNative(deviceBuf_x_dq), alpaka::getPtrNative(deviceBuf_y_f), static_cast<Idx>(32));
-   alpaka::enqueue(queue, task_y_f);
-
-//------ FUSED_ELTWISE_GPU_ALPAKA_3_4
-   {
-      auto const elementsPerThread_fused_3_4 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_3_4 = Vec::all(Idx{32});
-      auto const workDiv_fused_3_4 = sofie_workdiv(elementsPerGrid_fused_3_4);
-      auto task_fused_3_4 = alpaka::createTaskKernel<Acc>(workDiv_fused_3_4, fusedEltwiseKernel_3_4, alpaka::getPtrNative(deviceBuf_y_f), alpaka::getPtrNative(deviceBuf_y), static_cast<Idx>(32));
-      alpaka::enqueue(queue, task_fused_3_4);
-   }
+   auto const elementsPerThread_y = Vec::all(static_cast<Idx>(1));
+   auto const elementsPerGrid_y = Vec::all(Idx{32});
+   auto const workDiv_y = sofie_workdiv(elementsPerGrid_y);
+   auto task_y = alpaka::createTaskKernel<Acc>(workDiv_y, maxPoolKernel_op_2, alpaka::getPtrNative(deviceBuf_x_q), alpaka::getPtrNative(deviceBuf_y), static_cast<Idx>(32));
+   alpaka::enqueue(queue, task_y);
 
 
@@ -367,7 +359,6 @@
 
 void resetState(QueueAcc& queue) {
-   alpaka::memset(queue, deviceBuf_y_f, 0);
-   alpaka::memset(queue, deviceBuf_x_dq, 0);
    alpaka::memset(queue, deviceBuf_y, 0);
+   alpaka::memset(queue, deviceBuf_x_q, 0);
    alpaka::wait(queue);
 }
```
