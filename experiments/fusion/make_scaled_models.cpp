// Deterministic ONNX protobuf scaler for realistic-size fusion benchmarks.
// Clones the exact ONNX graph topology, opset, scales, zero points, and attributes from each
// SOFIE unit fixture and scales tensor dimensions + initializers deterministically (seed 433).
//
// Usage: make_scaled_models <quantized_fixtures_dir> <output_dir>

#include "onnx_proto3.pb.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

bool LoadModel(const std::string &path, onnx::ModelProto &model)
{
   std::ifstream ifs(path, std::ios::binary);
   if (!ifs) {
      std::cerr << "[ERROR] Cannot open " << path << "\n";
      return false;
   }
   return model.ParseFromIstream(&ifs);
}

bool SaveModel(const std::string &path, const onnx::ModelProto &model)
{
   std::ofstream ofs(path, std::ios::binary);
   if (!ofs) {
      std::cerr << "[ERROR] Cannot write " << path << "\n";
      return false;
   }
   return model.SerializeToOstream(&ofs);
}

void SetValueInfoShape(onnx::ValueInfoProto *vi, const std::vector<int64_t> &dims)
{
   auto *shape = vi->mutable_type()->mutable_tensor_type()->mutable_shape();
   shape->clear_dim();
   for (int64_t d : dims) {
      shape->add_dim()->set_dim_value(d);
   }
}

onnx::TensorProto *FindInit(onnx::GraphProto *g, const std::string &name)
{
   for (int i = 0; i < g->initializer_size(); ++i) {
      if (g->initializer(i).name() == name)
         return g->mutable_initializer(i);
   }
   return nullptr;
}

void SetInt8Init(onnx::TensorProto *t, const std::vector<int64_t> &dims, const std::vector<int8_t> &vals)
{
   t->clear_dims();
   for (int64_t d : dims) t->add_dims(d);
   t->clear_int32_data();
   t->clear_float_data();
   t->clear_int64_data();
   t->set_raw_data(vals.data(), vals.size() * sizeof(int8_t));
}

void SetUint8Init(onnx::TensorProto *t, const std::vector<int64_t> &dims, const std::vector<uint8_t> &vals)
{
   t->clear_dims();
   for (int64_t d : dims) t->add_dims(d);
   t->clear_int32_data();
   t->clear_float_data();
   t->clear_int64_data();
   t->set_raw_data(vals.data(), vals.size() * sizeof(uint8_t));
}

void SetFloatInit(onnx::TensorProto *t, const std::vector<int64_t> &dims, const std::vector<float> &vals)
{
   t->clear_dims();
   for (int64_t d : dims) t->add_dims(d);
   t->clear_int32_data();
   t->clear_float_data();
   t->clear_int64_data();
   t->set_raw_data(vals.data(), vals.size() * sizeof(float));
}

// Generator int8 pattern matching SOFIE fixtures: ((i * 3 + 1) % 15) - 7
std::vector<int8_t> MakeDeterministicInt8Weights(size_t count)
{
   std::vector<int8_t> w(count);
   for (size_t i = 0; i < count; ++i) {
      w[i] = static_cast<int8_t>(static_cast<int>((i * 3 + 1) % 15) - 7);
   }
   return w;
}

// Identity matrix in FLOAT8E4M3FN encoding: 0.0 -> 0x00, 1.0 -> 0x38 (exp=7, mant=0).
std::vector<uint8_t> MakeFp8Identity(size_t k)
{
   std::vector<uint8_t> w(k * k, 0x00u);
   for (size_t i = 0; i < k; ++i) {
      w[i * k + i] = 0x38u; // exact 1.0 in E4M3FN
   }
   return w;
}

bool ScaleSimpleIO(const std::string &src, const std::string &dst,
                   const std::vector<int64_t> &inDims, const std::vector<int64_t> &outDims)
{
   onnx::ModelProto m;
   if (!LoadModel(src, m)) return false;
   auto *g = m.mutable_graph();
   g->set_name(g->name() + "_Large");
   SetValueInfoShape(g->mutable_input(0), inDims);
   SetValueInfoShape(g->mutable_output(0), outDims);
   return SaveModel(dst, m);
}

bool ScaleMatMulLeakyRelu(const std::string &src, const std::string &dst, int64_t M, int64_t K, int64_t N)
{
   onnx::ModelProto m;
   if (!LoadModel(src, m)) return false;
   auto *g = m.mutable_graph();
   g->set_name(g->name() + "_Large");
   SetValueInfoShape(g->mutable_input(0), {M, K});
   SetValueInfoShape(g->mutable_output(0), {M, N});
   auto *w = FindInit(g, "weight_q");
   if (!w) {
      std::cerr << "[ERROR] weight_q not found in " << src << "\n";
      return false;
   }
   SetInt8Init(w, {K, N}, MakeDeterministicInt8Weights(static_cast<size_t>(K * N)));
   return SaveModel(dst, m);
}

bool ScaleConvSigmoid(const std::string &src, const std::string &dst, int64_t N, int64_t C, int64_t L)
{
   onnx::ModelProto m;
   if (!LoadModel(src, m)) return false;
   auto *g = m.mutable_graph();
   g->set_name(g->name() + "_Large");
   SetValueInfoShape(g->mutable_input(0), {N, C, L});
   SetValueInfoShape(g->mutable_output(0), {N, C, L});
   auto *w = FindInit(g, "weight");
   if (!w) {
      std::cerr << "[ERROR] weight not found in " << src << "\n";
      return false;
   }
   SetInt8Init(w, {C, C, 1}, MakeDeterministicInt8Weights(static_cast<size_t>(C * C)));
   return SaveModel(dst, m);
}

bool ScaleFp8EncodedGemm(const std::string &src, const std::string &dst, int64_t M, int64_t K, bool oddScale)
{
   onnx::ModelProto m;
   if (!LoadModel(src, m)) return false;
   auto *g = m.mutable_graph();
   g->set_name(g->name() + "_Large");
   SetValueInfoShape(g->mutable_input(0), {M, K});
   SetValueInfoShape(g->mutable_output(0), {M, K});
   auto *w1 = FindInit(g, "w1_fp8");
   auto *w2 = FindInit(g, "w2_fp8");
   auto *bias = FindInit(g, "bias");
   if (!w1 || !w2 || !bias) {
      std::cerr << "[ERROR] missing w1_fp8/w2_fp8/bias in " << src << "\n";
      return false;
   }
   auto eye = MakeFp8Identity(static_cast<size_t>(K));
   SetUint8Init(w1, {K, K}, eye);
   SetUint8Init(w2, {K, K}, eye);
   std::vector<float> b(static_cast<size_t>(K));
   for (size_t i = 0; i < b.size(); ++i) {
      b[i] = (static_cast<float>((i * 5 + 1) % 9) - 4.0f) * 0.5f;
   }
   if (oddScale) b[0] = 5.5f;
   SetFloatInit(bias, {K}, b);
   return SaveModel(dst, m);
}

} // namespace

int main(int argc, char *argv[])
{
   if (argc != 3) {
      std::cerr << "Usage: " << argv[0] << " <quantized_fixtures_dir> <output_dir>\n";
      return 2;
   }
   const std::string srcDir = argv[1];
   const std::string dstDir = argv[2];

   bool ok = true;
   ok &= ScaleSimpleIO(srcDir + "/QDQ_ReduceMean.onnx", dstDir + "/QDQ_ReduceMean_Large.onnx",
                       {256, 256}, {256, 1});
   ok &= ScaleSimpleIO(srcDir + "/QDQ_MaxPool.onnx", dstDir + "/QDQ_MaxPool_Large.onnx",
                       {4, 16, 32, 32}, {4, 16, 16, 16});
   ok &= ScaleSimpleIO(srcDir + "/FP16_ReduceL2.onnx", dstDir + "/FP16_ReduceL2_Large.onnx",
                       {256, 256}, {256, 1});
   ok &= ScaleSimpleIO(srcDir + "/QDQ_GlobalAvgPool.onnx", dstDir + "/QDQ_GlobalAvgPool_Large.onnx",
                       {8, 32, 16, 16}, {8, 32, 1, 1});
   ok &= ScaleMatMulLeakyRelu(srcDir + "/ONNX_QDQ_QuantMatMul_LeakyRelu.onnx",
                              dstDir + "/ONNX_QDQ_QuantMatMul_LeakyRelu_Large.onnx",
                              512, 128, 128);
   ok &= ScaleConvSigmoid(srcDir + "/ONNX_QDQ_QuantConv_Sigmoid.onnx",
                          dstDir + "/ONNX_QDQ_QuantConv_Sigmoid_Large.onnx",
                          2, 64, 512);
   ok &= ScaleFp8EncodedGemm(srcDir + "/FP8_QDQ_EncodedGemm.onnx",
                             dstDir + "/FP8_QDQ_EncodedGemm_Large.onnx",
                             64, 64, false);
   ok &= ScaleFp8EncodedGemm(srcDir + "/FP8_QDQ_EncodedGemmOddScale.onnx",
                             dstDir + "/FP8_QDQ_EncodedGemmOddScale_Large.onnx",
                             64, 64, true);

   if (!ok) {
      std::cerr << "[ERROR] Failed generating one or more scaled ONNX models.\n";
      return 1;
   }
   std::cout << "[OK] Generated 8 scaled ONNX models in " << dstDir << "\n";
   return 0;
}
