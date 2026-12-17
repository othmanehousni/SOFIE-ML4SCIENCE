// Paired A/B & B/A Alpaka benchmark driver for Baseline vs Experimental SOFIE fusion evaluation.
// Compiled per model with:
//   -DBASE_HEADER="<path>" -DEXP_HEADER="<path>"
//   -DBASE_NS=SOFIE_BASE_<name> -DEXP_NS=SOFIE_EXP_<name>
//   -DMODEL_KIND=<kind_enum>
//   -DALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED -DSOFIEBLAS_USE_OPENBLAS (CPU)
//   or -DALPAKA_ACC_GPU_CUDA_ENABLED (CUDA)

#include <alpaka/alpaka.hpp>
#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include EXP_HEADER
#include BASE_HEADER

namespace {

using Idx = std::size_t;
using Dim = alpaka::DimInt<1>;
using Ext1D = alpaka::Vec<Dim, Idx>;

#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED)
using BackendTag = alpaka::TagGpuCudaRt;
constexpr const char *kBackendName = "alpaka_cuda";
#elif defined(ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED)
using BackendTag = alpaka::TagCpuSerial;
constexpr const char *kBackendName = "alpaka_cpu_serial";
#else
#error "Require ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED or ALPAKA_ACC_GPU_CUDA_ENABLED"
#endif

using Acc = alpaka::TagToAcc<BackendTag, Dim, Idx>;
using Platform = alpaka::Platform<Acc>;
using DevAcc = alpaka::Dev<Acc>;
#if defined(ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED)
using QueueProp = alpaka::Blocking;
#else
using QueueProp = alpaka::NonBlocking;
#endif
using QueueAcc = alpaka::Queue<DevAcc, QueueProp>;

#define KIND_QDQ_REDUCEMEAN 1
#define KIND_QDQ_MAXPOOL 2
#define KIND_FP16_REDUCEL2 3
#define KIND_QDQ_GLOBALAVGPOOL 4
#define KIND_QDQ_MATMUL_LEAKYRELU 5
#define KIND_QDQ_CONV_SIGMOID 6
#define KIND_FP8_ENCODED_GEMM 7
#define KIND_FP8_ENCODED_GEMM_ODDSCALE 8
#define KIND_FP8_ENCODED_GEMM_FLOATBIAS 9

// ---- Minimal self-contained SHA-256 (RFC 6234) ------------------------------------------------
class Sha256 {
   uint32_t state_[8];
   uint64_t bitlen_ = 0;
   uint8_t data_[64];
   size_t datalen_ = 0;

   static constexpr uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
   };

   static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

   void transform()
   {
      uint32_t m[64];
      for (int i = 0, j = 0; i < 16; ++i, j += 4)
         m[i] = (uint32_t(data_[j]) << 24) | (uint32_t(data_[j + 1]) << 16) |
                (uint32_t(data_[j + 2]) << 8) | uint32_t(data_[j + 3]);
      for (int i = 16; i < 64; ++i) {
         uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
         uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
         m[i] = m[i - 16] + s0 + m[i - 7] + s1;
      }
      uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
      uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
      for (int i = 0; i < 64; ++i) {
         uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
         uint32_t ch = (e & f) ^ ((~e) & g);
         uint32_t t1 = h + S1 + ch + k[i] + m[i];
         uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
         uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
         uint32_t t2 = S0 + maj;
         h = g; g = f; f = e; e = d + t1;
         d = c; c = b; b = a; a = t1 + t2;
      }
      state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
      state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
   }

public:
   Sha256()
   {
      state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u; state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
      state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu; state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
   }

   void update(const uint8_t *bytes, size_t len)
   {
      for (size_t i = 0; i < len; ++i) {
         data_[datalen_++] = bytes[i];
         if (datalen_ == 64) {
            transform();
            bitlen_ += 512;
            datalen_ = 0;
         }
      }
   }

   std::string hexDigest()
   {
      size_t i = datalen_;
      if (datalen_ < 56) {
         data_[i++] = 0x80;
         while (i < 56) data_[i++] = 0x00;
      } else {
         data_[i++] = 0x80;
         while (i < 64) data_[i++] = 0x00;
         transform();
         std::memset(data_, 0, 56);
      }
      bitlen_ += datalen_ * 8;
      for (int b = 0; b < 8; ++b)
         data_[63 - b] = static_cast<uint8_t>((bitlen_ >> (b * 8)) & 0xffu);
      transform();
      std::ostringstream oss;
      oss << std::hex << std::setfill('0');
      for (int s = 0; s < 8; ++s) oss << std::setw(8) << state_[s];
      return oss.str();
   }
};

template <typename T>
std::string HashVector(const std::vector<T> &v)
{
   Sha256 h;
   h.update(reinterpret_cast<const uint8_t *>(v.data()), v.size() * sizeof(T));
   return h.hexDigest();
}

// ---- Exact quantization host reference helpers ------------------------------------------------
inline double Clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline int EncodeInt8(double real, double scale, int lo = -128, int hi = 127)
{
   return static_cast<int>(Clamp(std::nearbyint(real / scale), lo, hi));
}

inline int EncodeAffine(double real, double scale, int zp, int lo = -128, int hi = 127)
{
   return static_cast<int>(Clamp(std::nearbyint(real / scale) + zp, lo, hi));
}

inline float FakeQuantInt8(double real, double scale)
{
   return static_cast<float>(EncodeInt8(real, scale) * scale);
}

inline double RoundToFp16(double value)
{
   if (value != value || value == 0.0) return value;
   const double mag = std::fabs(value);
   double rounded = std::numeric_limits<double>::infinity();
   if (mag < 65520.0) {
      const int exp = std::max(static_cast<int>(std::floor(std::log2(mag))), -14);
      const double q = std::ldexp(1.0, exp - 10);
      rounded = std::nearbyint(mag / q) * q;
   }
   return value < 0.0 ? -rounded : rounded;
}

inline double Fp16Ulp(double value)
{
   const double mag = std::fabs(value);
   const int exp = mag == 0.0 ? -14 : std::max(static_cast<int>(std::floor(std::log2(mag))), -14);
   return std::ldexp(1.0, exp - 10);
}

inline double RoundToE4M3(double value)
{
   if (value == 0.0) return value;
   const double mag = std::fabs(value);
   const int exp = std::max(static_cast<int>(std::floor(std::log2(mag))), -6);
   const double q = std::ldexp(1.0, exp - 3);
   const double rounded = std::min(std::nearbyint(mag / q) * q, 448.0);
   return value < 0.0 ? -rounded : rounded;
}

inline int GeneratorInt8Code(size_t i, size_t seed = 3)
{
   return static_cast<int>((i * seed + 1) % 15) - 7;
}

inline float BiasValue(size_t i)
{
   return static_cast<float>((i * 5 + 1) % 9) - 4.0f;
}

std::vector<size_t> ParseDims(const std::string &s)
{
   std::vector<size_t> dims;
   std::stringstream ss(s);
   std::string tok;
   while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) dims.push_back(static_cast<size_t>(std::stoull(tok)));
   }
   return dims;
}

size_t Product(const std::vector<size_t> &dims)
{
   size_t p = 1;
   for (auto d : dims) p *= d;
   return p;
}

struct VerifyStats {
   bool pass = false;
   bool bit_exact = false;
   double max_abs_error = 0.0;
   double relative_error = 0.0;
   bool any_non_finite = false;
   bool all_zero = true;
};

template <typename T>
VerifyStats CheckOutput(const std::vector<T> &actual, const std::vector<T> &ref, double absTol, bool fp16UlpMode)
{
   VerifyStats st;
   if (actual.size() != ref.size() || actual.empty()) return st;
   st.bit_exact = true;
   double diffSq = 0.0;
   double refSq = 0.0;
   bool withinTol = true;
   for (size_t i = 0; i < actual.size(); ++i) {
      double a = static_cast<double>(actual[i]);
      double r = static_cast<double>(ref[i]);
      if (!std::isfinite(a) || !std::isfinite(r)) {
         st.any_non_finite = true;
         withinTol = false;
         st.bit_exact = false;
         continue;
      }
      if (a != 0.0) st.all_zero = false;
      if (actual[i] != ref[i]) st.bit_exact = false;
      double err = std::fabs(a - r);
      if (err > st.max_abs_error) st.max_abs_error = err;
      diffSq += err * err;
      refSq += r * r;
      double tol = fp16UlpMode ? (absTol * Fp16Ulp(r)) : absTol;
      if (err > tol) withinTol = false;
   }
   st.relative_error = std::sqrt(diffSq) / std::max(std::sqrt(refSq), 1e-12);
   st.pass = withinTol && !st.any_non_finite && !st.all_zero;
   return st;
}

struct Config {
   std::string run_id = "run_001";
   std::string model = "unknown";
   std::string model_sha256 = "";
   std::string shape = "";
   std::string dtype = "";
   std::string base_dat = "";
   std::string exp_dat = "";
   std::string csv_out = "";
   bool fusion_base = false;
   bool fusion_exp = false;
   int pairs = 21;
   int warmups = 10;
   int iterations = 100;
   uint32_t seed = 433;
   std::vector<size_t> in_dims;
   std::vector<size_t> out_dims;
};

template <typename TIn, typename TOut, typename TBaseSession, typename TExpSession>
int RunTypedBenchmark(const Config &cfg, const std::vector<TIn> &input, const std::vector<TOut> &expected,
                      double absTol, bool fp16UlpMode)
{
   alpaka::PlatformCpu hostPlatform{};
   alpaka::DevCpu host = alpaka::getDevByIdx(hostPlatform, 0u);
   Platform platform{};
   DevAcc device = alpaka::getDevByIdx(platform, 0u);
   QueueAcc queue(device);

   const std::string inputSha = HashVector(input);
   const Idx inCount = input.size();
   const Idx outCount = expected.size();

   auto hostIn = alpaka::allocBuf<TIn, Idx>(host, Ext1D::all(inCount));
   std::copy(input.begin(), input.end(), alpaka::getPtrNative(hostIn));
   auto devIn = alpaka::allocBuf<TIn, Idx>(device, Ext1D::all(inCount));
   alpaka::memcpy(queue, devIn, hostIn);
   alpaka::wait(queue);

   TBaseSession baseSession(cfg.base_dat);
   TExpSession expSession(cfg.exp_dat);

   auto readOut = [&](auto &buf) -> std::vector<TOut> {
      alpaka::wait(queue);
#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED)
      if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA synchronization failed");
#endif
      auto h = alpaka::allocBuf<TOut, Idx>(host, Ext1D::all(outCount));
      alpaka::memcpy(queue, h, buf);
      alpaka::wait(queue);
      const TOut *p = alpaka::getPtrNative(h);
      return std::vector<TOut>(p, p + outCount);
   };

   // 1) Correctness check BEFORE timing
   auto baseResBuf = baseSession.infer(devIn);
   auto baseOut = readOut(baseResBuf);
   auto expResBuf = expSession.infer(devIn);
   auto expOut = readOut(expResBuf);

   VerifyStats baseStats = CheckOutput(baseOut, expected, absTol, fp16UlpMode);
   VerifyStats expStats = CheckOutput(expOut, expected, absTol, fp16UlpMode);
   VerifyStats abStats = CheckOutput(expOut, baseOut, absTol, fp16UlpMode);

   std::cerr << "[VERIFY] " << cfg.model << " (" << cfg.shape << "):"
             << " base=" << (baseStats.pass ? "PASS" : "FAIL")
             << " (bit_exact=" << (baseStats.bit_exact ? "true" : "false")
             << ", max_abs=" << baseStats.max_abs_error << ")"
             << " exp=" << (expStats.pass ? "PASS" : "FAIL")
             << " (bit_exact=" << (expStats.bit_exact ? "true" : "false")
             << ", max_abs=" << expStats.max_abs_error << ")"
             << " exp_vs_base_max_abs=" << abStats.max_abs_error << "\n";

   if (!baseStats.pass || !expStats.pass || !abStats.pass) {
      std::cerr << "[ERROR] Correctness check FAILED for " << cfg.model << "!\n";
      return 1;
   }

   // 2) Paired A/B & B/A timing (transfers_included=false; devIn already resides on device)
   volatile const void *sink = nullptr;
   auto measureVariant = [&](auto &session) -> double {
      for (int w = 0; w < cfg.warmups; ++w) {
         auto r = session.infer(devIn);
         sink = alpaka::getPtrNative(r);
      }
      alpaka::wait(queue);
#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED)
      if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA synchronization failed");
#endif
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < cfg.iterations; ++it) {
         auto r = session.infer(devIn);
         sink = alpaka::getPtrNative(r);
      }
      alpaka::wait(queue);
#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED)
      if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA synchronization failed");
#endif
      auto t1 = std::chrono::steady_clock::now();
      (void)sink;
      return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(cfg.iterations);
   };

   std::ofstream ofs;
   std::ostream *out = &std::cout;
   if (!cfg.csv_out.empty()) {
      ofs.open(cfg.csv_out, std::ios::app);
      if (!ofs) {
         std::cerr << "[ERROR] Could not open CSV output: " << cfg.csv_out << "\n";
         return 2;
      }
      out = &ofs;
   }

   auto emitRow = [&](int pairId, const char *order, const char *variant, double latencyUs,
                      const VerifyStats &st, bool fusionObs) {
      (*out) << cfg.run_id << ","
             << pairId << ","
             << order << ","
             << cfg.model << ","
             << cfg.model_sha256 << ","
             << inputSha << ","
             << "\"" << cfg.shape << "\","
             << cfg.dtype << ","
             << variant << ","
             << cfg.seed << ","
             << cfg.warmups << ","
             << cfg.iterations << ","
             << std::fixed << std::setprecision(4) << latencyUs << ","
             << (st.pass ? "PASS" : "FAIL") << ","
             << (st.bit_exact ? "true" : "false") << ","
             << std::scientific << std::setprecision(6) << st.max_abs_error << ","
             << std::scientific << std::setprecision(6) << st.relative_error << ","
             << (fusionObs ? "true" : "false") << ","
             << kBackendName << ","
             << "false\n";
   };

   for (int pair = 1; pair <= cfg.pairs; ++pair) {
      const bool abFirst = (pair % 2 == 1);
      const char *order = abFirst ? "AB" : "BA";
      double baseLat = 0.0, expLat = 0.0;
      if (abFirst) {
         baseLat = measureVariant(baseSession);
         expLat = measureVariant(expSession);
         emitRow(pair, order, "baseline", baseLat, baseStats, cfg.fusion_base);
         emitRow(pair, order, "experimental", expLat, expStats, cfg.fusion_exp);
      } else {
         expLat = measureVariant(expSession);
         baseLat = measureVariant(baseSession);
         emitRow(pair, order, "experimental", expLat, expStats, cfg.fusion_exp);
         emitRow(pair, order, "baseline", baseLat, baseStats, cfg.fusion_base);
      }
   }

   return 0;
}

} // namespace

int main(int argc, char *argv[])
{
   Config cfg;
   for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto next = [&]() -> std::string {
         if (i + 1 >= argc) {
            std::cerr << "[ERROR] Missing value for " << arg << "\n";
            std::exit(2);
         }
         return argv[++i];
      };
      if (arg == "--run-id") cfg.run_id = next();
      else if (arg == "--model") cfg.model = next();
      else if (arg == "--model-sha256") cfg.model_sha256 = next();
      else if (arg == "--shape") cfg.shape = next();
      else if (arg == "--dtype") cfg.dtype = next();
      else if (arg == "--base-dat") cfg.base_dat = next();
      else if (arg == "--exp-dat") cfg.exp_dat = next();
      else if (arg == "--csv-out") cfg.csv_out = next();
      else if (arg == "--fusion-base") cfg.fusion_base = (next() == "true");
      else if (arg == "--fusion-exp") cfg.fusion_exp = (next() == "true");
      else if (arg == "--pairs") cfg.pairs = std::stoi(next());
      else if (arg == "--warmups") cfg.warmups = std::stoi(next());
      else if (arg == "--iterations") cfg.iterations = std::stoi(next());
      else if (arg == "--seed") cfg.seed = static_cast<uint32_t>(std::stoul(next()));
      else if (arg == "--in-dims") cfg.in_dims = ParseDims(next());
      else if (arg == "--out-dims") cfg.out_dims = ParseDims(next());
      else {
         std::cerr << "[ERROR] Unknown argument: " << arg << "\n";
         return 2;
      }
   }

   std::mt19937 rng(cfg.seed);

#if MODEL_KIND == KIND_QDQ_REDUCEMEAN
   {
      constexpr double scale = 0.125;
      const size_t R = cfg.in_dims[0], C = cfg.in_dims[1];
      std::uniform_int_distribution<int> dist(-64, 63);
      std::vector<float> x(R * C);
      for (auto &v : x) v = static_cast<float>(dist(rng) * scale);
      std::vector<float> expected(R);
      for (size_t r = 0; r < R; ++r) {
         double sum = 0.0;
         for (size_t c = 0; c < C; ++c) sum += EncodeInt8(x[r * C + c], scale) * scale;
         expected[r] = FakeQuantInt8(sum / static_cast<double>(C), scale);
      }
      return RunTypedBenchmark<float, float, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 0.0, false);
   }
#elif MODEL_KIND == KIND_QDQ_MAXPOOL
   {
      constexpr double scale = 0.25;
      const size_t N = cfg.in_dims[0], C = cfg.in_dims[1], H = cfg.in_dims[2], W = cfg.in_dims[3];
      const size_t OH = H / 2, OW = W / 2;
      std::uniform_int_distribution<int> dist(-64, 63);
      std::vector<float> x(N * C * H * W);
      for (auto &v : x) v = static_cast<float>(dist(rng) * scale);
      // Force an all-negative 2x2 window at [0,0,0:2,0:2] to exercise -INFINITY initialization.
      x[0] = -2.0f; x[1] = -1.5f; x[W] = -1.0f; x[W + 1] = -0.5f;
      std::vector<float> expected(N * C * OH * OW);
      for (size_t nc = 0; nc < N * C; ++nc) {
         for (size_t oh = 0; oh < OH; ++oh) {
            for (size_t ow = 0; ow < OW; ++ow) {
               double m = -1e30;
               for (size_t kh = 0; kh < 2; ++kh)
                  for (size_t kw = 0; kw < 2; ++kw)
                     m = std::max(m, EncodeInt8(x[nc * H * W + (oh * 2 + kh) * W + (ow * 2 + kw)], scale) * scale);
               expected[nc * OH * OW + oh * OW + ow] = FakeQuantInt8(m, scale);
            }
         }
      }
      return RunTypedBenchmark<float, float, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 0.0, false);
   }
#elif MODEL_KIND == KIND_FP16_REDUCEL2
   {
      const size_t R = cfg.in_dims[0], C = cfg.in_dims[1];
      std::uniform_int_distribution<int> dist(-16, 16);
      std::vector<float> x(R * C);
      for (auto &v : x) v = static_cast<float>(dist(rng) * 0.25);
      std::vector<float> expected(R);
      for (size_t r = 0; r < R; ++r) {
         double sumSq = 0.0;
         for (size_t c = 0; c < C; ++c) {
            const double v = RoundToFp16(x[r * C + c]);
            sumSq += v * v;
         }
         expected[r] = static_cast<float>(RoundToFp16(std::sqrt(sumSq)));
      }
      return RunTypedBenchmark<float, float, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 1.0, true);
   }
#elif MODEL_KIND == KIND_QDQ_GLOBALAVGPOOL
   {
      constexpr double scale = 0.25;
      const size_t N = cfg.in_dims[0], C = cfg.in_dims[1], H = cfg.in_dims[2], W = cfg.in_dims[3];
      const size_t HW = H * W;
      std::uniform_int_distribution<int> dist(-64, 63);
      std::vector<float> x(N * C * HW);
      for (auto &v : x) v = static_cast<float>(dist(rng) * scale);
      std::vector<float> expected(N * C);
      for (size_t nc = 0; nc < N * C; ++nc) {
         double sum = 0.0;
         for (size_t s = 0; s < HW; ++s) sum += EncodeInt8(x[nc * HW + s], scale) * scale;
         expected[nc] = FakeQuantInt8(sum / static_cast<double>(HW), scale);
      }
      return RunTypedBenchmark<float, float, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 0.0, false);
   }
#elif MODEL_KIND == KIND_QDQ_MATMUL_LEAKYRELU
   {
      constexpr double sX = 0.03125, sW = 0.015625, sMid = 0.03125, sY = 0.015625;
      constexpr int midZeroPoint = 5;
      const size_t M = cfg.in_dims[0], K = cfg.in_dims[1], N = cfg.out_dims[1];
      std::uniform_int_distribution<int> dist(-15, 15);
      std::vector<int8_t> x(M * K);
      for (auto &v : x) v = static_cast<int8_t>(dist(rng));
      std::vector<int8_t> expected(M * N);
      for (size_t m = 0; m < M; ++m) {
         for (size_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (size_t k = 0; k < K; ++k)
               acc += static_cast<int32_t>(x[m * K + k]) * GeneratorInt8Code(k * N + n);
            const double mid = (EncodeAffine(acc * sX * sW, sMid, midZeroPoint) - midZeroPoint) * sMid;
            expected[m * N + n] = static_cast<int8_t>(EncodeInt8(mid < 0.0 ? 0.125 * mid : mid, sY));
         }
      }
      return RunTypedBenchmark<int8_t, int8_t, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 0.0, false);
   }
#elif MODEL_KIND == KIND_QDQ_CONV_SIGMOID
   {
      const size_t B = cfg.in_dims[0], C = cfg.in_dims[1], L = cfg.in_dims[2];
      std::uniform_int_distribution<int> dist(-15, 15);
      std::vector<int8_t> x(B * C * L);
      for (auto &v : x) v = static_cast<int8_t>(dist(rng));
      std::vector<int8_t> expected(B * C * L);
      for (size_t b = 0; b < B; ++b) {
         for (size_t oc = 0; oc < C; ++oc) {
            for (size_t p = 0; p < L; ++p) {
               int32_t acc = 0;
               for (size_t ic = 0; ic < C; ++ic)
                  acc += static_cast<int32_t>(x[(b * C + ic) * L + p]) * GeneratorInt8Code(oc * C + ic);
               const float mid = static_cast<float>(EncodeInt8(acc * 0.125 * 0.0625, 0.25) * 0.25);
               expected[(b * C + oc) * L + p] =
                  static_cast<int8_t>(EncodeAffine(1.0f / (1.0f + std::exp(-mid)), 0.00390625, -128));
            }
         }
      }
      return RunTypedBenchmark<int8_t, int8_t, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 0.0, false);
   }
#elif MODEL_KIND == KIND_FP8_ENCODED_GEMM || MODEL_KIND == KIND_FP8_ENCODED_GEMM_ODDSCALE || MODEL_KIND == KIND_FP8_ENCODED_GEMM_FLOATBIAS
   {
      const size_t M = cfg.in_dims[0], K = cfg.in_dims[1];
      std::uniform_int_distribution<int> dist(-6, 6);
      std::vector<float> x(M * K);
      for (auto &v : x) v = static_cast<float>(dist(rng)) / 32.0f;
      // Preserve tie-breaking stress inputs at indices 0 and 5 (matching TestQuantizationFP8.cxx).
      if (x.size() > 5) {
         x[0] = -1.0f / 32.0f;
         x[5] = 4.0f / 32.0f;
      }
#if MODEL_KIND == KIND_FP8_ENCODED_GEMM
      constexpr float yScale = 0.25f;
      const size_t biasIdx = K;
      constexpr float biasVal = 0.0f;
#elif MODEL_KIND == KIND_FP8_ENCODED_GEMM_ODDSCALE
      constexpr float yScale = 7.0f / 64.0f;
      constexpr size_t biasIdx = 0;
      constexpr float biasVal = 5.5f;
#else
      constexpr float yScale = 0.25f;
      constexpr size_t biasIdx = 1;
      constexpr float biasVal = 2.0f + 0x1p-18f;
#endif
      std::vector<float> expected(M * K);
      for (size_t m = 0; m < M; ++m) {
         for (size_t n = 0; n < K; ++n) {
            const float bias = (n == biasIdx) ? biasVal : (BiasValue(n) * 0.5f);
            const float h = std::max(x[m * K + n] + bias, 0.0f);
            const double q = static_cast<float>(static_cast<double>(h) / yScale);
            expected[m * K + n] = static_cast<float>(RoundToE4M3(q) * yScale);
         }
      }
      return RunTypedBenchmark<float, float, BASE_NS::Session<BackendTag>, EXP_NS::Session<BackendTag>>(
         cfg, x, expected, 0.0, false);
   }
#else
#error "Unknown MODEL_KIND"
#endif
}
