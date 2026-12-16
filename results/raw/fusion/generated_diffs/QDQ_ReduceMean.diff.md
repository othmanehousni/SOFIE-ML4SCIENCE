# Generated Header Diff: `QDQ_ReduceMean`

- **ONNX SHA-256:** `03768d0578ac31e93513ac6c28025c1c91569e963472f8e89452053a6434871f`
- **Category:** Priority 1 (Reduce)
- **Shape / Dtype:** `4x8->4x1` / `int8_qdq`
- **Fusion Observed:** `true` (expected: `true`)
- **Evidence:** baseline kernels=3 (FusedEltwise=2) -> experimental kernels=2 (FusedEltwise=0, inline QuantCodec decode+encode)
- **Baseline workflow:** `// SOFIE quantization workflow: 0 operators lowered, 0 boundaries eliminated, 4 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (3):** `FusedEltwiseKernel_0_1, ReduceKernel_ReduceMean_y_f, FusedEltwiseKernel_3_4`
- **Experimental kernels (2):** `QuantEncodeKernel_op_0, ReduceKernel_ReduceMean_y`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/QDQ_ReduceMean.hxx
+++ experimental/QDQ_ReduceMean.hxx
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
-// SOFIE quantization workflow: 0 operators lowered, 0 boundaries eliminated, 4 kept (SOFIE_QUANT_TRACE=1 explains each)
+// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)
 
 // SOFIE quantization codec (from SOFIE/quantization/spec/RQuantization_Codec.hxx)
@@ -158,29 +171,28 @@
 //--- ALPAKA Kernels
 
-//------ FUSED_ELTWISE_KERNEL_0_1
-struct FusedEltwiseKernel_0_1 {
-   template<typename TAcc, typename TIn0, typename TOut>
-   ALPAKA_FN_ACC void operator()(TAcc const& acc, TIn0 const* __restrict__ in0, TOut* __restrict__ out, std::size_t n) const {
-      const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
-      if (idx < n) {
-         TIn0 const a0 = in0[idx];
-         const auto v1 = SOFIE::QuantCodec::EncodeInteger(static_cast<double>(a0), 0.125, 0.0, -128, 127, 0);
-         const auto v2 = static_cast<float>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(v1), 0.125, 0.0));
-         out[idx] = static_cast<TOut>(v2);
+//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
+   struct QuantEncodeKernel_op_0 {
+      template<typename TAcc, typename TIn, typename TOut>
+      ALPAKA_FN_ACC void operator()(TAcc const & acc, TIn const * x, TOut * y, std::size_t const length) const {
+         auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
+         if (idx >= length) return;
+         y[idx] = static_cast<TOut>(SOFIE::QuantCodec::EncodeInteger(static_cast<double>(x[idx]), 0.125, 0.0, -128, 127, 0));
       }
-   }
-};
+   };
 
 //------ ReduceMean_KERNEL_ALPAKA (block parallel reduction)
-   struct ReduceKernel_ReduceMean_y_f {
-      template<typename TAcc, typename T>
+   struct ReduceKernel_ReduceMean_y {
+      template<typename TAcc, typename TIn, typename TOut>
       ALPAKA_FN_ACC void operator()(
          TAcc const& acc,
-         T const* __restrict__ input,
-         T* __restrict__ output,
+         TIn const* __restrict__ input,
+         TOut* __restrict__ output,
          std::size_t const reducedLength,
          std::size_t const outputLength) const {
 
-         auto& shmem = alpaka::declareSharedVar<T[256], __COUNTER__>(acc);
+         using T = float;
+
+         constexpr std::size_t blockSize = sofie_is_serial_acc<TAcc> ? 1u : 256u;
+         auto& shmem = alpaka::declareSharedVar<T[blockSize], __COUNTER__>(acc);
 
          auto const out_idx   = alpaka::getIdx<alpaka::Grid,  alpaka::Blocks  >(acc)[0];
@@ -191,10 +203,11 @@
 
          T partial = static_cast<T>(0);
-         for (std::size_t r = thread_id; r < reducedLength; r += 256u) {
+         for (std::size_t r = thread_id; r < reducedLength; r += blockSize) {
             std::size_t const r_1 = (r / 1u) % 8u;
             std::size_t const in_idx =
                oy_0 * 8u +
                r_1 * 1u;
-            partial += input[in_idx];
+            T const in_val = static_cast<T>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(input[in_idx]), 0.125, 0.0));
+            partial += in_val;
          }
 
@@ -202,5 +215,5 @@
          alpaka::syncBlockThreads(acc);
 
-         for (std::size_t s = 128u; s > 0u; s >>= 1u) {
+         for (std::size_t s = blockSize / 2u; s > 0u; s >>= 1u) {
             if (thread_id < s) {
                shmem[thread_id] += shmem[thread_id + s];
@@ -212,22 +225,11 @@
             T result = shmem[0];
             result /= static_cast<T>(8u);
-            output[out_idx] = result;
+            {
+               double const val_snapped = SOFIE::QuantCodec::DecodeInteger(SOFIE::QuantCodec::EncodeInteger(static_cast<double>(result), 0.125, 0.0, -128, 127), 0.125, 0.0);
+               output[out_idx] = static_cast<std::remove_reference_t<decltype(output[out_idx])>>(val_snapped);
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
-         const auto v1 = SOFIE::QuantCodec::EncodeInteger(static_cast<double>(a0), 0.125, 0.0, -128, 127, 0);
-         const auto v2 = static_cast<float>(SOFIE::QuantCodec::DecodeInteger(static_cast<double>(v1), 0.125, 0.0));
-         out[idx] = static_cast<TOut>(v2);
-      }
-   }
-};
 
 
@@ -240,5 +242,13 @@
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
 
@@ -283,7 +293,6 @@
 
 //--- declare and allocate live intermediate tensors
-BufF1D deviceBuf_y_f = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{4}));
-BufF1D deviceBuf_x_dq = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{32}));
 BufF1D deviceBuf_y = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{4}));
+BufI81D deviceBuf_x_q = alpaka::allocBuf<int8_t, size_t>(devAcc, Ext1D::all(Idx{32}));
 public:
 
@@ -329,35 +338,21 @@
 }
 
-   FusedEltwiseKernel_0_1 fusedEltwiseKernel_0_1;
-   ReduceKernel_ReduceMean_y_f reduceKernel_ReduceMean_y_f;
-   FusedEltwiseKernel_3_4 fusedEltwiseKernel_3_4;
+   QuantEncodeKernel_op_0 quantEncodeKernel_op_0;
+   ReduceKernel_ReduceMean_y reduceKernel_ReduceMean_y;
 
 
 void _infer_impl(ViewConstF1D const& deviceBuf_x){
 
-//------ FUSED_ELTWISE_GPU_ALPAKA_0_1
-   {
-      auto const elementsPerThread_fused_0_1 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_0_1 = Vec::all(Idx{32});
-      auto const workDiv_fused_0_1 = sofie_workdiv(elementsPerGrid_fused_0_1);
-      auto task_fused_0_1 = alpaka::createTaskKernel<Acc>(workDiv_fused_0_1, fusedEltwiseKernel_0_1, alpaka::getPtrNative(deviceBuf_x), alpaka::getPtrNative(deviceBuf_x_dq), static_cast<Idx>(32));
-      alpaka::enqueue(queue, task_fused_0_1);
-   }
+//------ QUANT_ENCODE op_0 [int8 scale=0.125 zp=0 codes=[-128,127]]
+   auto const elementsPerGrid_x_q = Vec::all(Idx{32});
+   auto const workDiv_x_q = sofie_workdiv(elementsPerGrid_x_q);
+   alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv_x_q, quantEncodeKernel_op_0, alpaka::getPtrNative(deviceBuf_x), alpaka::getPtrNative(deviceBuf_x_q), 32));
 
 //------ ReduceMean_GPU_ALPAKA
-   alpaka::WorkDivMembers<Dim, Idx> workDiv_y_f(
+   alpaka::WorkDivMembers<Dim, Idx> workDiv_y(
       Vec::all(Idx{4u}),
-      Vec::all(Idx{256u}),
+      Vec::all(Idx{sofie_is_serial_acc<Acc> ? 1u : 256u}),
       Vec::all(Idx{1u}));
-   alpaka::exec<Acc>(queue, workDiv_y_f, reduceKernel_ReduceMean_y_f, alpaka::getPtrNative(deviceBuf_x_dq), alpaka::getPtrNative(deviceBuf_y_f), static_cast<std::size_t>(8u), static_cast<std::size_t>(4u));
-
-//------ FUSED_ELTWISE_GPU_ALPAKA_3_4
-   {
-      auto const elementsPerThread_fused_3_4 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_3_4 = Vec::all(Idx{4});
-      auto const workDiv_fused_3_4 = sofie_workdiv(elementsPerGrid_fused_3_4);
-      auto task_fused_3_4 = alpaka::createTaskKernel<Acc>(workDiv_fused_3_4, fusedEltwiseKernel_3_4, alpaka::getPtrNative(deviceBuf_y_f), alpaka::getPtrNative(deviceBuf_y), static_cast<Idx>(4));
-      alpaka::enqueue(queue, task_fused_3_4);
-   }
+   alpaka::exec<Acc>(queue, workDiv_y, reduceKernel_ReduceMean_y, alpaka::getPtrNative(deviceBuf_x_q), alpaka::getPtrNative(deviceBuf_y), static_cast<std::size_t>(8u), static_cast<std::size_t>(4u));
 
 
@@ -378,7 +373,6 @@
 
 void resetState(QueueAcc& queue) {
-   alpaka::memset(queue, deviceBuf_y_f, 0);
-   alpaka::memset(queue, deviceBuf_x_dq, 0);
    alpaka::memset(queue, deviceBuf_y, 0);
+   alpaka::memset(queue, deviceBuf_x_q, 0);
    alpaka::wait(queue);
 }
```
