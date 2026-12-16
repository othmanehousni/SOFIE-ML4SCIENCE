# Generated Header Diff: `FP8_QDQ_EncodedGemmFloatBias`

- **ONNX SHA-256:** `b558bf6d99da8c3009168e6f39cd647e72b9e85d6737aff41bd8a646c6d13c47`
- **Category:** Negative control (float bias)
- **Shape / Dtype:** `8x16x16` / `fp8_e4m3`
- **Fusion Observed:** `false` (expected: `false`)
- **Evidence:** baseline matmulFp8Fp8=0, matmulFp8Fp32=2, epilogues=2 -> experimental matmulFp8Fp8=0, matmulFp8Fp32=2, epilogues=2
- **Baseline workflow:** `// SOFIE quantization workflow: 2 operators lowered, 5 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Experimental workflow:** `// SOFIE quantization workflow: 2 operators lowered, 5 boundaries eliminated, 1 kept (SOFIE_QUANT_TRACE=1 explains each)`
- **Baseline kernels (3):** `QuantEncodeKernel_op_0, QuantizedDenseEpilogueKernel_op_3, QuantizedDenseEpilogueKernel_op_7`
- **Experimental kernels (3):** `QuantEncodeKernel_op_0, QuantizedDenseEpilogueKernel_op_3, QuantizedDenseEpilogueKernel_op_7`
- **Baseline FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=2`
- **Experimental FP8 GEMMs:** `matmulFp8Fp8=0`, `matmulFp8Fp32=2`

## Unified Diff (`baseline` vs `experimental`)

```diff
--- baseline/FP8_QDQ_EncodedGemmFloatBias.hxx
+++ experimental/FP8_QDQ_EncodedGemmFloatBias.hxx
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
@@ -216,5 +229,13 @@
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
 
```
