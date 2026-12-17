// Standalone multi-format GEMM accuracy, dynamic-range, and latency benchmark
// for external/sofieBLAS (CPU OpenBLAS backend via Alpaka).
//
// Benchmarks FP32, FP16 (fp32/fp16 out), BF16 (PR #19, fp32/bf16 out),
// FP8 E4M3xE4M3 (fp32/fp8 out), FP8 E5M2xE5M2 (PR #22, fp32/fp8 out), and
// mixed FP8 E4M3xE5M2 / E5M2xE4M3 (PR #22, fp32/fp8 out) on identical
// deterministic matrices (seed 433).

#include "sofieBLAS/sofieBLAS.hpp"
#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Idx = uint32_t;
using Blas = sofieBLAS<alpaka::TagCpuSerial>;
using Fp16 = typename Blas::Fp16Type;
using Bf16 = typename Blas::Bf16Type;
using Fp8E4M3 = typename Blas::Fp8E4M3Type;
using Fp8E5M2 = typename Blas::Fp8E5M2Type;

struct Shape {
  unsigned int m;
  unsigned int n;
  unsigned int k;
  const char *label;
};

struct Options {
  uint64_t seed = 433;
  int warmup = 10;
  int iters = 100;
  int repeats = 7;
  std::string accOut = "gemm_accuracy.csv";
  std::string latOut = "gemm_latency.csv";
  std::string mode = "all"; // all | accuracy | latency | sweep
};

static Options parseArgs(int argc, char **argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << a << "\n";
        std::exit(EXIT_FAILURE);
      }
      return argv[++i];
    };
    if (a == "--seed") {
      opt.seed = std::stoull(next());
    } else if (a == "--warmup") {
      opt.warmup = std::stoi(next());
    } else if (a == "--iters") {
      opt.iters = std::stoi(next());
    } else if (a == "--repeats") {
      opt.repeats = std::stoi(next());
    } else if (a == "--acc-out") {
      opt.accOut = next();
    } else if (a == "--lat-out") {
      opt.latOut = next();
    } else if (a == "--mode") {
      opt.mode = next();
    } else if (a == "-h" || a == "--help") {
      std::cout << "Usage: " << argv[0]
                << " [--seed 433] [--warmup 10] [--iters 100] [--repeats 7]"
                   " [--acc-out gemm_accuracy.csv]"
                   " [--lat-out gemm_latency.csv]"
                   " [--mode all|accuracy|latency|sweep]\n";
      std::exit(EXIT_SUCCESS);
    } else {
      std::cerr << "Unknown option: " << a << "\n";
      std::exit(EXIT_FAILURE);
    }
  }
  return opt;
}

// Deterministic per-(regime, shape) seed mixing (SplitMix64)
static uint64_t mixSeed(uint64_t base, uint64_t tag, unsigned int m,
                        unsigned int n, unsigned int k) {
  uint64_t x = base ^ (tag * 0x9e3779b97f4a7c15ULL) ^
               (static_cast<uint64_t>(m) << 32) ^
               (static_cast<uint64_t>(n) << 16) ^ static_cast<uint64_t>(k);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

enum class RegimeKind {
  GaussianN01,       // A, B ~ N(0, 1)
  Small1e5To1e2,     // A, B ~ +/- 10^U(-5, -2) (tests E4M3 underflow vs E5M2)
  Small1e4To9e4,     // A, B ~ +/- U(1e-4, 9e-4) (100% below E4M3 min subnormal)
  Large100To1000,    // A, B ~ +/- U(100, 1000) (tests FP16 overflow vs BF16, E4M3 sat vs E5M2)
  Wide1e5To1e3,      // A, B ~ +/- 10^U(-5, 3) (8 decades inside a single tensor)
  MixedNormalASmallB // A ~ N(0, 1), B ~ +/- U(1e-4, 9e-4) (highlights E4M3xE5M2)
};

struct RegimeSpec {
  RegimeKind kind;
  std::string name;
  const char *description;
  bool allShapes;
};

static void fillMatrix(std::vector<float> &out, std::mt19937_64 &rng,
                       RegimeKind kind, bool isMatrixB) {
  std::normal_distribution<float> norm01(0.0f, 1.0f);
  std::uniform_int_distribution<int> signDist(0, 1);
  auto randSign = [&]() -> float { return signDist(rng) ? 1.0f : -1.0f; };

  switch (kind) {
  case RegimeKind::GaussianN01:
    for (float &v : out)
      v = norm01(rng);
    break;
  case RegimeKind::Small1e5To1e2: {
    std::uniform_real_distribution<double> expDist(-5.0, -2.0);
    for (float &v : out)
      v = randSign() * static_cast<float>(std::pow(10.0, expDist(rng)));
    break;
  }
  case RegimeKind::Small1e4To9e4: {
    std::uniform_real_distribution<float> magDist(1e-4f, 9e-4f);
    for (float &v : out)
      v = randSign() * magDist(rng);
    break;
  }
  case RegimeKind::Large100To1000: {
    std::uniform_real_distribution<float> magDist(100.0f, 1000.0f);
    for (float &v : out)
      v = randSign() * magDist(rng);
    break;
  }
  case RegimeKind::Wide1e5To1e3: {
    std::uniform_real_distribution<double> expDist(-5.0, 3.0);
    for (float &v : out)
      v = randSign() * static_cast<float>(std::pow(10.0, expDist(rng)));
    break;
  }
  case RegimeKind::MixedNormalASmallB: {
    if (!isMatrixB) {
      for (float &v : out)
        v = norm01(rng);
    } else {
      std::uniform_real_distribution<float> magDist(1e-4f, 9e-4f);
      for (float &v : out)
        v = randSign() * magDist(rng);
    }
    break;
  }
  }
}

template <typename T> inline T encodeVal(float x);
template <> inline Fp16 encodeVal<Fp16>(float x) {
  return sofieblas::cpu::floatToFp16(x);
}
template <> inline Bf16 encodeVal<Bf16>(float x) {
  return sofieblas::cpu::floatToBf16(x);
}
template <> inline Fp8E4M3 encodeVal<Fp8E4M3>(float x) {
  return sofieblas::cpu::floatToFp8E4M3(x);
}
template <> inline Fp8E5M2 encodeVal<Fp8E5M2>(float x) {
  return sofieblas::cpu::floatToFp8E5M2(x);
}

template <typename T> inline float decodeVal(T x);
template <> inline float decodeVal<Fp16>(Fp16 x) {
  return sofieblas::cpu::fp16ToFloat(x);
}
template <> inline float decodeVal<Bf16>(Bf16 x) {
  return sofieblas::cpu::bf16ToFloat(x);
}
template <> inline float decodeVal<Fp8E4M3>(Fp8E4M3 x) {
  return sofieblas::cpu::fp8E4M3ToFloat(x);
}
template <> inline float decodeVal<Fp8E5M2>(Fp8E5M2 x) {
  return sofieblas::cpu::fp8E5M2ToFloat(x);
}

template <typename T> constexpr float formatMaxFinite();
template <> constexpr float formatMaxFinite<Fp16>() { return 65504.0f; }
template <> constexpr float formatMaxFinite<Bf16>() { return 3.38953139e38f; }
template <> constexpr float formatMaxFinite<Fp8E4M3>() { return 448.0f; }
template <> constexpr float formatMaxFinite<Fp8E5M2>() { return 57344.0f; }

static float computeAmax(const std::vector<float> &v) {
  float m = 0.0f;
  for (float x : v) {
    float a = std::fabs(x);
    if (a > m)
      m = a;
  }
  return m;
}

struct InputStats {
  double underflowFrac = 0.0;
  double satOrInfFrac = 0.0;
};

template <typename T>
static InputStats encodeBuffer(const std::vector<float> &src, T *dst,
                               float invScale) {
  std::size_t underflow = 0;
  std::size_t satOrInf = 0;
  const float maxVal = formatMaxFinite<T>();
  for (std::size_t i = 0; i < src.size(); ++i) {
    const float scaled = src[i] * invScale;
    const T enc = encodeVal<T>(scaled);
    dst[i] = enc;
    const float dec = decodeVal<T>(enc);
    if (src[i] != 0.0f && dec == 0.0f)
      ++underflow;
    if (!std::isfinite(dec) || std::fabs(scaled) > maxVal)
      ++satOrInf;
  }
  const double n = static_cast<double>(src.size());
  return {n > 0 ? underflow / n : 0.0, n > 0 ? satOrInf / n : 0.0};
}

struct AccMetrics {
  double maxAbsErr = 0.0;
  double meanAbsErr = 0.0;
  double relFrobErr = 0.0;
  double refFrobNorm = 0.0;
  std::size_t numElements = 0;
  std::size_t numNonFinite = 0;
  double nonFiniteFrac = 0.0;
  double outputZeroFrac = 0.0;
  double inputUnderflowFrac = 0.0;
  double inputSatOrInfFrac = 0.0;
};

static AccMetrics computeAccMetrics(const std::vector<float> &actual,
                                    const std::vector<float> &ref,
                                    InputStats inA, InputStats inB,
                                    std::size_t sizeA, std::size_t sizeB) {
  AccMetrics m;
  m.numElements = ref.size();
  double diffSqSum = 0.0;
  double refSqSum = 0.0;
  double absSum = 0.0;
  double maxAbs = 0.0;
  std::size_t zeroCnt = 0;
  bool anyNan = false;

  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double r = static_cast<double>(ref[i]);
    const double a = static_cast<double>(actual[i]);
    refSqSum += r * r;
    if (!std::isfinite(a)) {
      ++m.numNonFinite;
      if (std::isnan(a))
        anyNan = true;
      continue;
    }
    if (a == 0.0 && r != 0.0)
      ++zeroCnt;
    const double d = std::fabs(a - r);
    if (d > maxAbs)
      maxAbs = d;
    absSum += d;
    diffSqSum += d * d;
  }

  m.refFrobNorm = std::sqrt(refSqSum);
  m.nonFiniteFrac =
      m.numElements ? static_cast<double>(m.numNonFinite) / m.numElements : 0.0;
  m.outputZeroFrac =
      m.numElements ? static_cast<double>(zeroCnt) / m.numElements : 0.0;
  const double totalIn = static_cast<double>(sizeA + sizeB);
  m.inputUnderflowFrac =
      (inA.underflowFrac * sizeA + inB.underflowFrac * sizeB) / totalIn;
  m.inputSatOrInfFrac =
      (inA.satOrInfFrac * sizeA + inB.satOrInfFrac * sizeB) / totalIn;

  if (m.numNonFinite > 0) {
    const double sentinel = anyNan ? std::numeric_limits<double>::quiet_NaN()
                                   : std::numeric_limits<double>::infinity();
    m.maxAbsErr = sentinel;
    m.meanAbsErr = sentinel;
    m.relFrobErr = sentinel;
  } else {
    m.maxAbsErr = maxAbs;
    m.meanAbsErr = m.numElements ? absSum / m.numElements : 0.0;
    m.relFrobErr =
        m.refFrobNorm > 0.0 ? std::sqrt(diffSqSum) / m.refFrobNorm : 0.0;
  }
  return m;
}

static std::string fmtDouble(double v) {
  if (std::isnan(v))
    return "nan";
  if (std::isinf(v))
    return "inf";
  std::ostringstream oss;
  oss << std::scientific << std::setprecision(6) << v;
  return oss.str();
}

static double percentileSorted(const std::vector<double> &sorted, double p) {
  if (sorted.empty())
    return 0.0;
  if (sorted.size() == 1)
    return sorted[0];
  const double idx = p * static_cast<double>(sorted.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

template <typename Fn>
static std::vector<double> measureRepeatsUs(Fn &&fn, int warmup, int iters,
                                            int repeats) {
  std::vector<double> runUs;
  runUs.reserve(static_cast<std::size_t>(repeats));
  for (int r = 0; r < repeats; ++r) {
    for (int w = 0; w < warmup; ++w)
      fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it)
      fn();
    const auto t1 = std::chrono::steady_clock::now();
    const double totalUs =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    runUs.push_back(totalUs / static_cast<double>(iters));
  }
  return runUs;
}

static void writeAccRow(std::ofstream &csv, const std::string &regime,
                        const std::string &scaleMode, const Shape &sh,
                        const std::string &format, const std::string &inA,
                        const std::string &inB, const std::string &outT,
                        const std::string &api, const AccMetrics &m) {
  csv << regime << "," << scaleMode << "," << sh.label << "," << sh.m << ","
      << sh.n << "," << sh.k << "," << format << "," << inA << "," << inB << ","
      << outT << "," << api << "," << fmtDouble(m.maxAbsErr) << ","
      << fmtDouble(m.meanAbsErr) << "," << fmtDouble(m.relFrobErr) << ","
      << fmtDouble(m.refFrobNorm) << "," << m.numElements << ","
      << m.numNonFinite << "," << std::fixed << std::setprecision(6)
      << m.nonFiniteFrac << "," << m.outputZeroFrac << ","
      << m.inputUnderflowFrac << "," << m.inputSatOrInfFrac << "\n";
}

static void writeLatRow(std::ofstream &csv, const Shape &sh,
                        const std::string &format, const std::string &inA,
                        const std::string &inB, const std::string &outT,
                        const std::string &api, int warmup, int iters,
                        const std::vector<double> &runUs,
                        double fp32MedianUs) {
  std::vector<double> s = runUs;
  std::sort(s.begin(), s.end());
  const double medianUs = percentileSorted(s, 0.50);
  const double q1Us = percentileSorted(s, 0.25);
  const double q3Us = percentileSorted(s, 0.75);
  const double minUs = s.front();
  const double maxUs = s.back();
  const double meanUs =
      std::accumulate(s.begin(), s.end(), 0.0) / static_cast<double>(s.size());

  const double flops = 2.0 * static_cast<double>(sh.m) *
                       static_cast<double>(sh.n) * static_cast<double>(sh.k);
  const double medianGflops = (flops / (medianUs * 1e-6)) / 1e9;
  const double q1Gflops = (flops / (q3Us * 1e-6)) / 1e9;
  const double q3Gflops = (flops / (q1Us * 1e-6)) / 1e9;
  const double ratioToFp32 = fp32MedianUs > 0.0 ? medianUs / fp32MedianUs : 1.0;

  csv << sh.label << "," << sh.m << "," << sh.n << "," << sh.k << "," << format
      << "," << inA << "," << inB << "," << outT << "," << api << "," << warmup
      << "," << iters << "," << runUs.size() << "," << std::fixed
      << std::setprecision(3) << medianUs << "," << q1Us << "," << q3Us << ","
      << minUs << "," << maxUs << "," << meanUs << "," << std::setprecision(4)
      << medianGflops << "," << q1Gflops << "," << q3Gflops << ","
      << ratioToFp32 << "\n";
}

template <typename TA, typename TB>
static void runFp8AccuracyPair(
    Blas &blas, alpaka::DevCpu &dev, const std::string &regime,
    const std::string &scaleMode, bool useAmaxScaling, const Shape &sh,
    const std::string &pairPrefix, const std::string &inAName,
    const std::string &inBName, const std::vector<float> &A,
    const std::vector<float> &B, const std::vector<float> &refC,
    std::ofstream &csv) {
  const std::size_t sizeA = static_cast<std::size_t>(sh.m) * sh.k;
  const std::size_t sizeB = static_cast<std::size_t>(sh.k) * sh.n;
  const std::size_t sizeC = static_cast<std::size_t>(sh.m) * sh.n;

  auto bufA = alpaka::allocBuf<TA, Idx>(dev, static_cast<Idx>(sizeA));
  auto bufB = alpaka::allocBuf<TB, Idx>(dev, static_cast<Idx>(sizeB));
  auto bufCf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
  auto bufCfp8 = alpaka::allocBuf<Fp8E4M3, Idx>(dev, static_cast<Idx>(sizeC));

  float scaleA = 1.0f;
  float scaleB = 1.0f;
  float scaleD = 1.0f;
  if (useAmaxScaling) {
    const float amaxA = computeAmax(A);
    const float amaxB = computeAmax(B);
    const float amaxC = computeAmax(refC);
    scaleA = amaxA > 0.0f ? (amaxA / formatMaxFinite<TA>()) : 1.0f;
    scaleB = amaxB > 0.0f ? (amaxB / formatMaxFinite<TB>()) : 1.0f;
    scaleD = amaxC > 0.0f ? (formatMaxFinite<Fp8E4M3>() / amaxC) : 1.0f;
  }

  const InputStats stA =
      encodeBuffer<TA>(A, alpaka::getPtrNative(bufA), 1.0f / scaleA);
  const InputStats stB =
      encodeBuffer<TB>(B, alpaka::getPtrNative(bufB), 1.0f / scaleB);

  // FP8 -> FP32
  blas.matmulFp8Fp32('N', 'N', sh.m, sh.n, sh.k, 1.0f,
                     alpaka::getPtrNative(bufA), &scaleA,
                     alpaka::getPtrNative(bufB), &scaleB,
                     static_cast<const Bf16 *>(nullptr),
                     alpaka::getPtrNative(bufCf32), Epilogue::Default);
  std::vector<float> outF32(alpaka::getPtrNative(bufCf32),
                            alpaka::getPtrNative(bufCf32) + sizeC);
  auto metF32 = computeAccMetrics(outF32, refC, stA, stB, sizeA, sizeB);
  writeAccRow(csv, regime, scaleMode, sh, pairPrefix + "_fp32", inAName,
              inBName, "FP32", "matmulFp8Fp32", metF32);

  // FP8 -> FP8 (E4M3 output on CPU)
  blas.matmulFp8Fp8('N', 'N', sh.m, sh.n, sh.k, 1.0f,
                    alpaka::getPtrNative(bufA), &scaleA,
                    alpaka::getPtrNative(bufB), &scaleB,
                    static_cast<const Bf16 *>(nullptr),
                    alpaka::getPtrNative(bufCfp8), &scaleD, Epilogue::Default);
  std::vector<float> outFp8(sizeC);
  const Fp8E4M3 *cPtr = alpaka::getPtrNative(bufCfp8);
  for (std::size_t i = 0; i < sizeC; ++i)
    outFp8[i] = sofieblas::cpu::fp8E4M3ToFloat(cPtr[i]) / scaleD;
  auto metFp8 = computeAccMetrics(outFp8, refC, stA, stB, sizeA, sizeB);
  writeAccRow(csv, regime, scaleMode, sh, pairPrefix + "_fp8", inAName, inBName,
              "FP8_E4M3", "matmulFp8Fp8", metFp8);
}

template <typename TA, typename TB>
static void runFp8LatencyPair(
    Blas &blas, alpaka::DevCpu &dev, const Shape &sh,
    const std::string &pairPrefix, const std::string &inAName,
    const std::string &inBName, const std::vector<float> &A,
    const std::vector<float> &B, const Options &opt, double fp32MedianUs,
    std::ofstream &csv) {
  const std::size_t sizeA = static_cast<std::size_t>(sh.m) * sh.k;
  const std::size_t sizeB = static_cast<std::size_t>(sh.k) * sh.n;
  const std::size_t sizeC = static_cast<std::size_t>(sh.m) * sh.n;

  auto bufA = alpaka::allocBuf<TA, Idx>(dev, static_cast<Idx>(sizeA));
  auto bufB = alpaka::allocBuf<TB, Idx>(dev, static_cast<Idx>(sizeB));
  auto bufCf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
  auto bufCfp8 = alpaka::allocBuf<Fp8E4M3, Idx>(dev, static_cast<Idx>(sizeC));
  encodeBuffer<TA>(A, alpaka::getPtrNative(bufA), 1.0f);
  encodeBuffer<TB>(B, alpaka::getPtrNative(bufB), 1.0f);

  float scaleA = 1.0f, scaleB = 1.0f, scaleD = 1.0f;
  const TA *ptrA = alpaka::getPtrNative(bufA);
  const TB *ptrB = alpaka::getPtrNative(bufB);
  float *ptrCf32 = alpaka::getPtrNative(bufCf32);
  Fp8E4M3 *ptrCfp8 = alpaka::getPtrNative(bufCfp8);

  auto runsF32 = measureRepeatsUs(
      [&]() {
        blas.matmulFp8Fp32('N', 'N', sh.m, sh.n, sh.k, 1.0f, ptrA, &scaleA,
                           ptrB, &scaleB, static_cast<const Bf16 *>(nullptr),
                           ptrCf32, Epilogue::Default);
      },
      opt.warmup, opt.iters, opt.repeats);
  writeLatRow(csv, sh, pairPrefix + "_fp32", inAName, inBName, "FP32",
              "matmulFp8Fp32", opt.warmup, opt.iters, runsF32, fp32MedianUs);

  auto runsFp8 = measureRepeatsUs(
      [&]() {
        blas.matmulFp8Fp8('N', 'N', sh.m, sh.n, sh.k, 1.0f, ptrA, &scaleA, ptrB,
                          &scaleB, static_cast<const Bf16 *>(nullptr), ptrCfp8,
                          &scaleD, Epilogue::Default);
      },
      opt.warmup, opt.iters, opt.repeats);
  writeLatRow(csv, sh, pairPrefix + "_fp8", inAName, inBName, "FP8_E4M3",
              "matmulFp8Fp8", opt.warmup, opt.iters, runsFp8, fp32MedianUs);
}

} // namespace

int main(int argc, char **argv) {
  const Options opt = parseArgs(argc, argv);

  alpaka::PlatformCpu platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<alpaka::DevCpu, alpaka::Blocking> queue{dev};
  Blas blas(queue, {.quantization = true});

  const std::vector<Shape> shapes = {
      {64, 64, 16, "64x64x16"},
      {64, 64, 64, "64x64x64"},
      {128, 128, 128, "128x128x128"},
      {256, 128, 64, "256x128x64"},
      {256, 256, 256, "256x256x256"},
      {512, 512, 512, "512x512x512"},
  };

  std::vector<RegimeSpec> regimes = {
      {RegimeKind::GaussianN01, "gaussian_n01", "A,B ~ N(0,1)", true},
      {RegimeKind::Small1e5To1e2, "small_1e5_1e2", "A,B ~ +/-10^U(-5,-2)",
       false},
      {RegimeKind::Small1e4To9e4, "small_1e4_9e4", "A,B ~ +/-U(1e-4,9e-4)",
       false},
      {RegimeKind::Large100To1000, "large_100_1000", "A,B ~ +/-U(100,1000)",
       false},
      {RegimeKind::Wide1e5To1e3, "wide_1e5_1e3", "A,B ~ +/-10^U(-5,3)", false},
      {RegimeKind::MixedNormalASmallB, "mixed_n01_small",
       "A ~ N(0,1), B ~ +/-U(1e-4,9e-4)", false},
  };

  // =========================================================================
  // 1. Accuracy & dynamic-range study
  // =========================================================================
  // Hold A and the unscaled B fixed. Only the magnitude of B changes.
  const bool sweep = opt.mode == "sweep";
  if (sweep) {
    regimes.clear();
    for (int exponent = -7; exponent <= 5; ++exponent)
      regimes.push_back({RegimeKind::GaussianN01, "sigma_" + std::to_string(exponent), "", false});
  }
  if (sweep || opt.mode == "all" || opt.mode == "accuracy") {
    std::ofstream accCsv(opt.accOut);
    if (!accCsv) {
      std::cerr << "Failed to open accuracy output: " << opt.accOut << "\n";
      return EXIT_FAILURE;
    }
    accCsv << "regime,scale_mode,shape,M,N,K,format,input_a,input_b,output,"
              "sofieblas_api,max_abs_err,mean_abs_err,rel_frob_err,"
              "ref_frob_norm,num_elements,num_nonfinite,nonfinite_frac,"
              "output_zero_frac,input_underflow_frac,input_sat_or_inf_frac\n";

    std::size_t regimeIdx = 0;
    for (const auto &reg : regimes) {
      ++regimeIdx;
      for (const auto &sh : shapes) {
        if (sweep && sh.m != 128) continue;
        if (!reg.allShapes &&
            !(sh.m == 64 && sh.n == 64 && sh.k == 64) &&
            !(sh.m == 128 && sh.n == 128 && sh.k == 128) &&
            !(sh.m == 256 && sh.n == 256 && sh.k == 256)) {
          continue;
        }

        const std::size_t sizeA = static_cast<std::size_t>(sh.m) * sh.k;
        const std::size_t sizeB = static_cast<std::size_t>(sh.k) * sh.n;
        const std::size_t sizeC = static_cast<std::size_t>(sh.m) * sh.n;

        std::mt19937_64 rng(mixSeed(opt.seed, sweep ? 1 : regimeIdx, sh.m, sh.n, sh.k));
        std::vector<float> A(sizeA), B(sizeB);
        fillMatrix(A, rng, reg.kind, false);
        fillMatrix(B, rng, reg.kind, true);
        if (sweep) {
          const float sigma = std::pow(10.f, std::stoi(reg.name.substr(6)));
          for (float &value : B) value *= sigma;
        }

        // FP32 baseline via sofieBLAS
        auto bufAf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeA));
        auto bufBf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeB));
        auto bufCf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
        std::copy(A.begin(), A.end(), alpaka::getPtrNative(bufAf32));
        std::copy(B.begin(), B.end(), alpaka::getPtrNative(bufBf32));
        std::fill_n(alpaka::getPtrNative(bufCf32), sizeC, 0.0f);
        blas.matmul('N', 'N', sh.m, sh.n, sh.k, 1.0f, bufAf32, bufBf32, 0.0f,
                    bufCf32);
        std::vector<float> refC(alpaka::getPtrNative(bufCf32),
                                alpaka::getPtrNative(bufCf32) + sizeC);

        auto metFp32 =
            computeAccMetrics(refC, refC, {0.0, 0.0}, {0.0, 0.0}, sizeA, sizeB);
        writeAccRow(accCsv, reg.name, "unscaled", sh, "fp32", "FP32", "FP32",
                    "FP32", "matmul", metFp32);

        // FP16 -> FP32 and FP16 -> FP16
        {
          auto bufA = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(sizeA));
          auto bufB = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(sizeB));
          auto bufC32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
          auto bufC16 = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(sizeC));
          auto stA = encodeBuffer<Fp16>(A, alpaka::getPtrNative(bufA), 1.0f);
          auto stB = encodeBuffer<Fp16>(B, alpaka::getPtrNative(bufB), 1.0f);

          blas.matmulFp16Fp32('N', 'N', sh.m, sh.n, sh.k, 1.0f,
                              alpaka::getPtrNative(bufA),
                              alpaka::getPtrNative(bufB), 0.0f,
                              static_cast<const float *>(nullptr),
                              alpaka::getPtrNative(bufC32), Epilogue::Default);
          std::vector<float> out32(alpaka::getPtrNative(bufC32),
                                   alpaka::getPtrNative(bufC32) + sizeC);
          writeAccRow(accCsv, reg.name, "unscaled", sh, "fp16_fp32", "FP16",
                      "FP16", "FP32", "matmulFp16Fp32",
                      computeAccMetrics(out32, refC, stA, stB, sizeA, sizeB));

          blas.matmulFp16Fp16('N', 'N', sh.m, sh.n, sh.k, 1.0f,
                              alpaka::getPtrNative(bufA),
                              alpaka::getPtrNative(bufB), 0.0f,
                              static_cast<const Fp16 *>(nullptr),
                              alpaka::getPtrNative(bufC16), Epilogue::Default);
          std::vector<float> out16(sizeC);
          const Fp16 *p16 = alpaka::getPtrNative(bufC16);
          for (std::size_t i = 0; i < sizeC; ++i)
            out16[i] = sofieblas::cpu::fp16ToFloat(p16[i]);
          writeAccRow(accCsv, reg.name, "unscaled", sh, "fp16_fp16", "FP16",
                      "FP16", "FP16", "matmulFp16Fp16",
                      computeAccMetrics(out16, refC, stA, stB, sizeA, sizeB));
        }

        // BF16 -> FP32 and BF16 -> BF16 (PR #19)
        {
          auto bufA = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(sizeA));
          auto bufB = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(sizeB));
          auto bufC32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
          auto bufC16 = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(sizeC));
          auto stA = encodeBuffer<Bf16>(A, alpaka::getPtrNative(bufA), 1.0f);
          auto stB = encodeBuffer<Bf16>(B, alpaka::getPtrNative(bufB), 1.0f);

          blas.matmulBf16Fp32('N', 'N', sh.m, sh.n, sh.k, 1.0f,
                              alpaka::getPtrNative(bufA),
                              alpaka::getPtrNative(bufB), 0.0f,
                              static_cast<const float *>(nullptr),
                              alpaka::getPtrNative(bufC32), Epilogue::Default);
          std::vector<float> out32(alpaka::getPtrNative(bufC32),
                                   alpaka::getPtrNative(bufC32) + sizeC);
          writeAccRow(accCsv, reg.name, "unscaled", sh, "bf16_fp32", "BF16",
                      "BF16", "FP32", "matmulBf16Fp32",
                      computeAccMetrics(out32, refC, stA, stB, sizeA, sizeB));

          blas.matmulBf16Bf16('N', 'N', sh.m, sh.n, sh.k, 1.0f,
                              alpaka::getPtrNative(bufA),
                              alpaka::getPtrNative(bufB), 0.0f,
                              static_cast<const Bf16 *>(nullptr),
                              alpaka::getPtrNative(bufC16), Epilogue::Default);
          std::vector<float> out16(sizeC);
          const Bf16 *p16 = alpaka::getPtrNative(bufC16);
          for (std::size_t i = 0; i < sizeC; ++i)
            out16[i] = sofieblas::cpu::bf16ToFloat(p16[i]);
          writeAccRow(accCsv, reg.name, "unscaled", sh, "bf16_bf16", "BF16",
                      "BF16", "BF16", "matmulBf16Bf16",
                      computeAccMetrics(out16, refC, stA, stB, sizeA, sizeB));
        }

        // All 4 FP8 input pairs (E4M3xE4M3, E5M2xE5M2, E4M3xE5M2, E5M2xE4M3),
        // in both unscaled (native dynamic range) and per-tensor amax-scaled modes
        for (bool useScale : {false, true}) {
          const std::string sm = useScale ? "amax_scaled" : "unscaled";
          runFp8AccuracyPair<Fp8E4M3, Fp8E4M3>(blas, dev, reg.name, sm, useScale,
                                               sh, "fp8_e4m3_e4m3", "FP8_E4M3",
                                               "FP8_E4M3", A, B, refC, accCsv);
          runFp8AccuracyPair<Fp8E5M2, Fp8E5M2>(blas, dev, reg.name, sm, useScale,
                                               sh, "fp8_e5m2_e5m2", "FP8_E5M2",
                                               "FP8_E5M2", A, B, refC, accCsv);
          runFp8AccuracyPair<Fp8E4M3, Fp8E5M2>(blas, dev, reg.name, sm, useScale,
                                               sh, "fp8_e4m3_e5m2", "FP8_E4M3",
                                               "FP8_E5M2", A, B, refC, accCsv);
          runFp8AccuracyPair<Fp8E5M2, Fp8E4M3>(blas, dev, reg.name, sm, useScale,
                                               sh, "fp8_e5m2_e4m3", "FP8_E5M2",
                                               "FP8_E4M3", A, B, refC, accCsv);
        }
      }
    }
    accCsv.close();
    std::cout << "Wrote accuracy results to " << opt.accOut << "\n";
  }

  // =========================================================================
  // 2. Latency study (Gaussian N(0,1), seed 433)
  // =========================================================================
  if (opt.mode == "all" || opt.mode == "latency") {
    std::ofstream latCsv(opt.latOut);
    if (!latCsv) {
      std::cerr << "Failed to open latency output: " << opt.latOut << "\n";
      return EXIT_FAILURE;
    }
    latCsv << "shape,M,N,K,format,input_a,input_b,output,sofieblas_api,"
              "warmup,iters,repeats,median_us,q1_us,q3_us,min_us,max_us,"
              "mean_us,median_gflops,q1_gflops,q3_gflops,ratio_vs_fp32\n";

    for (const auto &sh : shapes) {
      const std::size_t sizeA = static_cast<std::size_t>(sh.m) * sh.k;
      const std::size_t sizeB = static_cast<std::size_t>(sh.k) * sh.n;
      const std::size_t sizeC = static_cast<std::size_t>(sh.m) * sh.n;

      std::mt19937_64 rng(mixSeed(opt.seed, 1, sh.m, sh.n, sh.k));
      std::vector<float> A(sizeA), B(sizeB);
      fillMatrix(A, rng, RegimeKind::GaussianN01, false);
      fillMatrix(B, rng, RegimeKind::GaussianN01, true);

      // FP32 baseline
      auto bufAf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeA));
      auto bufBf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeB));
      auto bufCf32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
      std::copy(A.begin(), A.end(), alpaka::getPtrNative(bufAf32));
      std::copy(B.begin(), B.end(), alpaka::getPtrNative(bufBf32));
      std::fill_n(alpaka::getPtrNative(bufCf32), sizeC, 0.0f);

      auto fp32Runs = measureRepeatsUs(
          [&]() {
            blas.matmul('N', 'N', sh.m, sh.n, sh.k, 1.0f, bufAf32, bufBf32,
                        0.0f, bufCf32);
          },
          opt.warmup, opt.iters, opt.repeats);
      std::vector<double> fp32Sorted = fp32Runs;
      std::sort(fp32Sorted.begin(), fp32Sorted.end());
      const double fp32MedianUs = percentileSorted(fp32Sorted, 0.50);
      writeLatRow(latCsv, sh, "fp32", "FP32", "FP32", "FP32", "matmul",
                  opt.warmup, opt.iters, fp32Runs, fp32MedianUs);

      // FP16 -> FP32 and FP16 -> FP16
      {
        auto bufA = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(sizeA));
        auto bufB = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(sizeB));
        auto bufC32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
        auto bufC16 = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(sizeC));
        encodeBuffer<Fp16>(A, alpaka::getPtrNative(bufA), 1.0f);
        encodeBuffer<Fp16>(B, alpaka::getPtrNative(bufB), 1.0f);
        const Fp16 *pA = alpaka::getPtrNative(bufA);
        const Fp16 *pB = alpaka::getPtrNative(bufB);
        float *pC32 = alpaka::getPtrNative(bufC32);
        Fp16 *pC16 = alpaka::getPtrNative(bufC16);

        auto r32 = measureRepeatsUs(
            [&]() {
              blas.matmulFp16Fp32('N', 'N', sh.m, sh.n, sh.k, 1.0f, pA, pB,
                                  0.0f, static_cast<const float *>(nullptr),
                                  pC32, Epilogue::Default);
            },
            opt.warmup, opt.iters, opt.repeats);
        writeLatRow(latCsv, sh, "fp16_fp32", "FP16", "FP16", "FP32",
                    "matmulFp16Fp32", opt.warmup, opt.iters, r32, fp32MedianUs);

        auto r16 = measureRepeatsUs(
            [&]() {
              blas.matmulFp16Fp16('N', 'N', sh.m, sh.n, sh.k, 1.0f, pA, pB,
                                  0.0f, static_cast<const Fp16 *>(nullptr),
                                  pC16, Epilogue::Default);
            },
            opt.warmup, opt.iters, opt.repeats);
        writeLatRow(latCsv, sh, "fp16_fp16", "FP16", "FP16", "FP16",
                    "matmulFp16Fp16", opt.warmup, opt.iters, r16, fp32MedianUs);
      }

      // BF16 -> FP32 and BF16 -> BF16
      {
        auto bufA = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(sizeA));
        auto bufB = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(sizeB));
        auto bufC32 = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(sizeC));
        auto bufC16 = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(sizeC));
        encodeBuffer<Bf16>(A, alpaka::getPtrNative(bufA), 1.0f);
        encodeBuffer<Bf16>(B, alpaka::getPtrNative(bufB), 1.0f);
        const Bf16 *pA = alpaka::getPtrNative(bufA);
        const Bf16 *pB = alpaka::getPtrNative(bufB);
        float *pC32 = alpaka::getPtrNative(bufC32);
        Bf16 *pC16 = alpaka::getPtrNative(bufC16);

        auto r32 = measureRepeatsUs(
            [&]() {
              blas.matmulBf16Fp32('N', 'N', sh.m, sh.n, sh.k, 1.0f, pA, pB,
                                  0.0f, static_cast<const float *>(nullptr),
                                  pC32, Epilogue::Default);
            },
            opt.warmup, opt.iters, opt.repeats);
        writeLatRow(latCsv, sh, "bf16_fp32", "BF16", "BF16", "FP32",
                    "matmulBf16Fp32", opt.warmup, opt.iters, r32, fp32MedianUs);

        auto r16 = measureRepeatsUs(
            [&]() {
              blas.matmulBf16Bf16('N', 'N', sh.m, sh.n, sh.k, 1.0f, pA, pB,
                                  0.0f, static_cast<const Bf16 *>(nullptr),
                                  pC16, Epilogue::Default);
            },
            opt.warmup, opt.iters, opt.repeats);
        writeLatRow(latCsv, sh, "bf16_bf16", "BF16", "BF16", "BF16",
                    "matmulBf16Bf16", opt.warmup, opt.iters, r16, fp32MedianUs);
      }

      // FP8 pairs (E4M3xE4M3, E5M2xE5M2, E4M3xE5M2, E5M2xE4M3)
      runFp8LatencyPair<Fp8E4M3, Fp8E4M3>(blas, dev, sh, "fp8_e4m3_e4m3",
                                          "FP8_E4M3", "FP8_E4M3", A, B, opt,
                                          fp32MedianUs, latCsv);
      runFp8LatencyPair<Fp8E5M2, Fp8E5M2>(blas, dev, sh, "fp8_e5m2_e5m2",
                                          "FP8_E5M2", "FP8_E5M2", A, B, opt,
                                          fp32MedianUs, latCsv);
      runFp8LatencyPair<Fp8E4M3, Fp8E5M2>(blas, dev, sh, "fp8_e4m3_e5m2",
                                          "FP8_E4M3", "FP8_E5M2", A, B, opt,
                                          fp32MedianUs, latCsv);
      runFp8LatencyPair<Fp8E5M2, Fp8E4M3>(blas, dev, sh, "fp8_e5m2_e4m3",
                                          "FP8_E5M2", "FP8_E4M3", A, B, opt,
                                          fp32MedianUs, latCsv);

      std::cout << "Completed latency benchmark for shape " << sh.label
                << " (FP32 median=" << std::fixed << std::setprecision(2)
                << fp32MedianUs << " us)\n";
    }
    latCsv.close();
    std::cout << "Wrote latency results to " << opt.latOut << "\n";
  }

  return EXIT_SUCCESS;
}
