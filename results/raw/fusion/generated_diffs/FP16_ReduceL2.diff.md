# Generated Header Diff: `FP16_ReduceL2`

- **ONNX SHA-256:** `e6abe7e58ec77870d6bee438ab5837cbeb8b7bce79354759f27f02606e98cce2`
- **Category:** Priority 2 (Reduce)
- **Shape / Dtype:** `4x8->4x1` / `fp16`
- **Fusion Observed:** `true` (expected: `true`)
- **Evidence:** baseline kernels=4 (FusedEltwise=2) -> experimental kernels=3 (FusedEltwise=0, inline QuantCodec decode+encode)
- **Baseline workflow:** `// SOFIE quantization workflow: 0 operators lowered, 0 boundaries eliminated, 4 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 1 operators lowered, 3 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (4):** `FusedEltwiseKernel_0_1, ReduceKernel_ReduceL2_r_sofie_fp32, FusedEltwiseKernel_3_4, CastKernel5`
- **Experimental kernels (3):** `QuantEncodeKernel_op_0, ReduceKernel_ReduceL2_r, CastKernel5`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=0`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/FP16_ReduceL2.hxx
+++ experimental/FP16_ReduceL2.hxx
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
@@ -200,29 +213,28 @@
 //--- ALPAKA Kernels
 
-//------ FUSED_ELTWISE_KERNEL_0_1
-struct FusedEltwiseKernel_0_1 {
-   template<typename TAcc, typename TIn0, typename TOut>
-   ALPAKA_FN_ACC void operator()(TAcc const& acc, TIn0 const* __restrict__ in0, TOut* __restrict__ out, std::size_t n) const {
-      const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
-      if (idx < n) {
-         TIn0 const a0 = in0[idx];
-         const auto v1 = SOFIE::QuantCodec::EncodeFp16Scaled(static_cast<double>(a0), 1);
-         const auto v2 = static_cast<float>((SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(v1)) * 1));
-         out[idx] = static_cast<TOut>(v2);
+//------ QUANT_ENCODE_KERNEL_ALPAKA op_0
+   struct QuantEncodeKernel_op_0 {
+      template<typename TAcc, typename TIn, typename TOut>
+      ALPAKA_FN_ACC void operator()(TAcc const & acc, TIn const * x, TOut * y, std::size_t const length) const {
+         auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
+         if (idx >= length) return;
+         y[idx] = static_cast<TOut>(SOFIE::QuantCodec::EncodeFp16Scaled(static_cast<double>(x[idx]), 1));
       }
-   }
-};
+   };
 
 //------ ReduceL2_KERNEL_ALPAKA (block parallel reduction)
-   struct ReduceKernel_ReduceL2_r_sofie_fp32 {
-      template<typename TAcc, typename T>
+   struct ReduceKernel_ReduceL2_r {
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
@@ -233,10 +245,11 @@
 
          T partial = static_cast<T>(0);
-         for (std::size_t r = thread_id; r < reducedLength; r += 256u) {
+         for (std::size_t r = thread_id; r < reducedLength; r += blockSize) {
             std::size_t const r_1 = (r / 1u) % 8u;
             std::size_t const in_idx =
                oy_0 * 8u +
                r_1 * 1u;
-            partial += input[in_idx] * input[in_idx];
+            T const in_val = static_cast<T>((SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(input[in_idx])) * 1));
+            partial += in_val * in_val;
          }
 
@@ -244,5 +257,5 @@
          alpaka::syncBlockThreads(acc);
 
-         for (std::size_t s = 128u; s > 0u; s >>= 1u) {
+         for (std::size_t s = blockSize / 2u; s > 0u; s >>= 1u) {
             if (thread_id < s) {
                shmem[thread_id] += shmem[thread_id + s];
@@ -254,22 +267,11 @@
             T result = shmem[0];
             result = std::sqrt(result);
-            output[out_idx] = result;
+            {
+               float const val_snapped = static_cast<float>(SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(SOFIE::QuantCodec::EncodeFp16Scaled(static_cast<double>(result), 1))) * 1);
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
-         const auto v1 = SOFIE::QuantCodec::EncodeFp16Scaled(static_cast<double>(a0), 1);
-         const auto v2 = static_cast<float>((SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(v1)) * 1));
-         out[idx] = static_cast<TOut>(v2);
-      }
-   }
-};
 
 //------ CAST_KERNEL_ALPAKA
@@ -292,5 +294,13 @@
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
 
@@ -337,6 +347,5 @@
 BufF1D deviceBuf_y = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{4}));
 BufF1D deviceBuf_r = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{4}));
-BufF1D deviceBuf_r_sofie_fp32 = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{4}));
-BufF1D deviceBuf_x16 = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{32}));
+BufUI161D deviceBuf_x16_codes = alpaka::allocBuf<std::uint16_t, size_t>(devAcc, Ext1D::all(Idx{32}));
 public:
 
@@ -382,7 +391,6 @@
 }
 
-   FusedEltwiseKernel_0_1 fusedEltwiseKernel_0_1;
-   ReduceKernel_ReduceL2_r_sofie_fp32 reduceKernel_ReduceL2_r_sofie_fp32;
-   FusedEltwiseKernel_3_4 fusedEltwiseKernel_3_4;
+   QuantEncodeKernel_op_0 quantEncodeKernel_op_0;
+   ReduceKernel_ReduceL2_r reduceKernel_ReduceL2_r;
    CastKernel5 castKernel_5;
 
@@ -390,28 +398,15 @@
 void _infer_impl(ViewConstF1D const& deviceBuf_x){
 
-//------ FUSED_ELTWISE_GPU_ALPAKA_0_1
-   {
-      auto const elementsPerThread_fused_0_1 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_0_1 = Vec::all(Idx{32});
-      auto const workDiv_fused_0_1 = sofie_workdiv(elementsPerGrid_fused_0_1);
-      auto task_fused_0_1 = alpaka::createTaskKernel<Acc>(workDiv_fused_0_1, fusedEltwiseKernel_0_1, alpaka::getPtrNative(deviceBuf_x), alpaka::getPtrNative(deviceBuf_x16), static_cast<Idx>(32));
-      alpaka::enqueue(queue, task_fused_0_1);
-   }
+//------ QUANT_ENCODE op_0 [fp16 scale=1 zp=0 codes=[-65504,65504]]
+   auto const elementsPerGrid_x16_codes = Vec::all(Idx{32});
+   auto const workDiv_x16_codes = sofie_workdiv(elementsPerGrid_x16_codes);
+   alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv_x16_codes, quantEncodeKernel_op_0, alpaka::getPtrNative(deviceBuf_x), alpaka::getPtrNative(deviceBuf_x16_codes), 32));
 
 //------ ReduceL2_GPU_ALPAKA
-   alpaka::WorkDivMembers<Dim, Idx> workDiv_r_sofie_fp32(
+   alpaka::WorkDivMembers<Dim, Idx> workDiv_r(
       Vec::all(Idx{4u}),
-      Vec::all(Idx{256u}),
+      Vec::all(Idx{sofie_is_serial_acc<Acc> ? 1u : 256u}),
       Vec::all(Idx{1u}));
-   alpaka::exec<Acc>(queue, workDiv_r_sofie_fp32, reduceKernel_ReduceL2_r_sofie_fp32, alpaka::getPtrNative(deviceBuf_x16), alpaka::getPtrNative(deviceBuf_r_sofie_fp32), static_cast<std::size_t>(8u), static_cast<std::size_t>(4u));
-
-//------ FUSED_ELTWISE_GPU_ALPAKA_3_4
-   {
-      auto const elementsPerThread_fused_3_4 = Vec::all(static_cast<Idx>(1));
-      auto const elementsPerGrid_fused_3_4 = Vec::all(Idx{4});
-      auto const workDiv_fused_3_4 = sofie_workdiv(elementsPerGrid_fused_3_4);
-      auto task_fused_3_4 = alpaka::createTaskKernel<Acc>(workDiv_fused_3_4, fusedEltwiseKernel_3_4, alpaka::getPtrNative(deviceBuf_r_sofie_fp32), alpaka::getPtrNative(deviceBuf_r), static_cast<Idx>(4));
-      alpaka::enqueue(queue, task_fused_3_4);
-   }
+   alpaka::exec<Acc>(queue, workDiv_r, reduceKernel_ReduceL2_r, alpaka::getPtrNative(deviceBuf_x16_codes), alpaka::getPtrNative(deviceBuf_r), static_cast<std::size_t>(8u), static_cast<std::size_t>(4u));
 
 //------ CAST_GPU_ALPAKA
@@ -441,6 +436,5 @@
    alpaka::memset(queue, deviceBuf_y, 0);
    alpaka::memset(queue, deviceBuf_r, 0);
-   alpaka::memset(queue, deviceBuf_r_sofie_fp32, 0);
-   alpaka::memset(queue, deviceBuf_x16, 0);
+   alpaka::memset(queue, deviceBuf_x16_codes, 0);
    alpaka::wait(queue);
 }
```
