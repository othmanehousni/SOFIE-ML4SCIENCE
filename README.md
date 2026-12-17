# When does lower precision help SOFIE?

EPFL CS-433 · ML4Science · Ali Najib, Othmane Housni and Yassine Afilal El Alami Idrissi

Repository: https://github.com/othmanehousni/SOFIE-ML4SCIENCE · Supervisor: Sanjiban Sengupta (CERN) · Teaching assistant: Rali Lahlou

SOFIE turns ONNX graphs into C++ inference sessions. We extended its code generator and the sofieBLAS kernels it calls. Three experiments separate numerical range, the cost of operator fusion and the effect on classification.

**[Read the study](report/study.pdf)** · [LaTeX source](report/study.tex) · [Figures for reuse](results/figures) · [Build and test instructions](BUILD.md)

## Code organization

| Path | What it holds |
|---|---|
| `reproduce.py` | One command for graders: `--quick` audits the archived results and redraws the figures; the native mode builds both libraries, runs all test suites and recomputes the CPU results |
| `run.py` | Stage runner called by `reproduce.py` (`--plots`, `--blas`, `--fusion`, `--physics`, `--jets`, `--all`; `--cuda` for GPU stages) |
| `experiments/blas_formats/` | Experiment 1: sofieBLAS GEMM accuracy, range and latency per number format |
| `experiments/fusion/` | Experiment 2: emits baseline and fused SOFIE code, then times them in paired A/B runs (`colab_fusion.py` reruns the emitted pairs on a Colab T4 GPU) |
| `experiments/physics_models/` | ONNX models (FP32, BF16, FP16, INT8 and FP8 QDQ) and `prepare_models.py`, which rebuilds them and their calibration |
| `experiments/physics_bench/` | Experiment 3: emits SOFIE C++ for each model, times it, and evaluates it on the labelled jets |
| `external/SOFIE`, `external/sofieBLAS`, `external/alpaka` | The two libraries with our changes (see *Source contributions*) and the Alpaka backend they use |
| `results/raw/` | Archived measurements of every experiment, CPU and CUDA (Colab T4). `blas_a100/` and `blas_h100/` hold the raw A100 and H100 timings from our Modal runs; `experiments/blas_formats/ryzen_a100_h100.md` explains how to replot them (`scripts/plot_ryzen_a100_h100.py`) or rerun them on Modal |
| `results/figures/`, `results/jet_effects.csv` | The report's figures and the per-class recall table |
| `scripts/` | `check_results.py` (audits the archived data), `generate_plots.py` (draws the figures), `jet_effects.py` (bootstrap recall changes) |
| `report/` | The report PDF and its LaTeX source |
| `BUILD.md` | Native build and test instructions |

## Reproduce the study

[requirements.txt](requirements.txt) lists the Python dependencies for the full study. It includes [requirements-analysis.txt](requirements-analysis.txt), the smaller set needed for the archived analysis. The ONNX and ONNX Runtime versions come from the recorded reference checks. The original ml_dtypes version was not logged. PyTorch is only used in legacy upstream fixture generators outside the study pipeline. The project uses the supplied model files. See [BUILD.md](BUILD.md) for system dependencies.

From the repository root, use Python 3.12 (the analysis also passes on Python 3.13 with NumPy 2.5 and Matplotlib 3.11). No training, GPU or external dataset is needed for the two commands below.

~~~sh
python -m pip install -r requirements-analysis.txt
python reproduce.py --quick
~~~

The quick check takes a few seconds. It verifies the baseline and 25 ONNX files, audits the archived timings and predictions, recomputes the 20 class-level comparisons and renders four plots, then prints `PASS: archived data, class-level results and four figures`. Look in `build/reproduction/` for the new files. The raw measurements and paper figures remain unchanged. This analysis runs on Windows as well as Linux.

For the **native CPU tests**, install the [build dependencies](BUILD.md) under Linux or WSL and run the following instead of the quick check.

~~~sh
python reproduce.py
~~~

This runs the analysis, builds sofieBLAS and SOFIE, then checks the CPU matrix kernels, BF16 workflow, quantization codec, pooling, reductions and generated Alpaka inference: 31 unit tests, the sofieBLAS CPU suite and 66 end-to-end tests that generate, compile and run quantized ONNX graphs against exact references. A missing or skipped required CTest entry fails the run. On success the last test line is `PASS: TestCoreStandalone, TestBf16Workflow, TestQuantizationCodec, TestQuantizedPool, TestQuantizedReduce, TestQuantizationFromONNXForAlpakaCpu`. It passes with GCC 14.2 on Debian and with GCC 13.3, CMake 3.28, Protobuf 3.21 and OpenBLAS 0.3.26 on Ubuntu 24.04. The build takes several minutes. The full run does not repeat the hardware timings. Use the benchmark commands below for new measurements.

**Why one checkout?** The compiler and its matrix library have to agree on the available numerical formats. Both patched source trees and Alpaka are versioned together under `external/`. SOFIE resolves those local headers through [LocalDependencies.cmake](external/SOFIE/cmake/LocalDependencies.cmake). Fetching the latest upstream branches would lose that guarantee.

If you only have [reproduce.py](reproduce.py) and the Python dependencies, `python reproduce.py --fetch clean-study --quick` uses Git to retrieve both integrated projects in a new directory. It checks out [the pinned source snapshot](https://github.com/othmanehousni/SOFIE-ML4SCIENCE/tree/0f241b73cfb2c291894f089ba1f6e6587fc4349c), which contains both patched libraries and the GCC 13 link fix. Omit `--quick` for native tests. This optional path needs network access to GitHub. For the submitted report and latest instructions, use the final submission commit.

## Main results

| Question | Result on the recorded inputs | Evidence |
|---|---|---|
| Can mixed FP8 rescue small inputs? | At a standard deviation of 0.0001, error falls from 100% to 6.50%. Per-matrix scaling gives E4M3 an even lower 3.75% error. | [Input sweep](results/raw/blas_formats/sweep.csv) |
| Does a shorter graph run faster? | FP16 L2 reduction runs at 0.72× baseline speed on serial CPU and 1.12× on a Tesla T4. Direct FP8 output reaches 1.14× and 1.18× respectively. | [CPU pairs](results/raw/fusion/summary.md) · [CUDA pairs](results/raw/fusion_cuda/summary.md) |
| Which decisions change? | On 8,192 labelled simulated jets, FP8 changes 493 labels and reduces accuracy by 2.45 percentage points. Top-jet recall drops by 11.3 points. | [Decisions](results/raw/jets/predictions.csv) · [Counts](results/raw/jets/metrics.csv) |

![Median paired speed ratios with interquartile ranges for eight graphs](results/figures/fig3_sofie_fusion_speedup.png)

## Recreate the figures without a GPU

Run from the repository root. Python 3.12 with NumPy and Matplotlib is enough for the archived measurements.

```sh
python -m pip install -r requirements-analysis.txt
python scripts/check_results.py
python scripts/jet_effects.py
python run.py --plots
```

The analysis was tested with Python 3.12.7 on Windows. It reads archived measurements and runs offline after installation.

[Class-level effects](results/jet_effects.csv) reports gains and losses among events of each true class. For top jets E4M3 loses 200 and gains 8 relative to FP32. The net recall change is −11.32 percentage points (95% interval −12.91 to −9.73). The [analysis](scripts/jet_effects.py) resamples paired changes within each class using 10,000 multinomial draws with seed 433. These pointwise intervals assume independent jets and condition on the fitted preprocessing and model. They exclude training variability and are exploratory, with no multiple-comparison correction.

The audit verifies the SHA-256 hashes of the baseline archive and all 25 ONNX files, recomputes the median and both quartiles of each paired speedup, and checks the paired measurements, input and model hashes, label counts and reference agreement. It prints paired percentile bootstrap intervals for the accuracy changes. The plots go to [results/figures](results/figures) in vector PDF and PNG. To rebuild the paper, run `cd report && pdflatex -halt-on-error study.tex && pdflatex -halt-on-error study.tex`. The paper describes the recorded measurements. Rerunning benchmarks replaces the corresponding tables and can change timings.

## Recompute on CPU

The archived plots use the recorded device names. Do not label measurements from a different machine as Ryzen or T4. Use a separate copy under Linux or WSL to preserve the recorded results. Repeat the analysis commands after collecting new measurements. The paper values describe only the archived data. The recorded runs used Debian, GCC 14.2, CMake 3.31.6, Protobuf 3.20.3 with matching protoc, OpenBLAS on one thread, and Alpaka serial on a Ryzen 7 7735HS. See [BUILD.md](BUILD.md) for C++ tests. On Debian, install build-essential, cmake, libopenblas-dev, protobuf-compiler, libprotobuf-dev, libgtest-dev and libboost-dev. Use a fresh build directory after changing a compiler or dependency. The runner accepts CMAKE, CMAKE_PREFIX_PATH, OPENBLAS_INC and OPENBLAS_LIB overrides.

```sh
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 run.py --blas
python3 run.py --fusion
python3 run.py --jets
python3 run.py --physics --skip-model-prep
```

The ONNX versions above match the archived reference checks. The default ONNX Runtime optimizer gave different classifications from the reference evaluator. Record any version changes. The stages can run independently. Budget several minutes for the first C++ builds. `python3 run.py --all --skip-model-prep` runs the CPU stages and plots together. The ONNX fixtures and both SOFIE versions are included. Only the labelled study needs an external data file.

For a shorter fusion check that leaves the archived results intact, use

```sh
python3 experiments/fusion/run_fusion_bench.py --models QDQ_ReduceMean,QDQ_MaxPool \
  --pairs 5 --work-dir /tmp/sofie-build --out-dir /tmp/sofie-check
```

### Numerical range and execution cost

[bench_formats.cpp](experiments/blas_formats/bench_formats.cpp) draws fixed Gaussian matrices and changes the magnitude of B over 13 levels. The scaled control uses each input's maximum absolute value. The figure uses only FP32 outputs. Initial encoding is outside the latency measurement. The CPU paths decode to float for OpenBLAS. The GPU measurements are specific to the T4, where startup reported no direct FP8 vendor path. See the [CPU](results/raw/blas_formats/summary.md) and [CUDA](results/raw/blas_formats_cuda/summary.md) tables.

### Fusion

The [baseline source archive](experiments/fusion/baseline-b1a428a.tar.gz) includes the license, CMake files, core, parsers and utilities from [ML4EP/SOFIE b1a428a](https://github.com/ML4EP/SOFIE/tree/b1a428af6ef38dc912ff30fcdda9120f2100bfbf). The runner checks its SHA-256 before extraction. The experimental compiler is in [external/SOFIE](external/SOFIE). Both use the same local BLAS and Alpaka headers in a given comparison. Temporary CPU baseline headers require a blocking queue and serial work division. [Generated code differences](results/raw/fusion/generated_diffs) show the transformations.

Each configuration has one output check before timing and 21 pairs in alternating order, with 10 warmups and 100 calls per series. We report the median of pairwise baseline / experimental time ratios. Values below one indicate a slowdown. The CPU data contain 17 configurations. The T4 study repeats the eight larger ones including a control in which FP8 output fusion should stay off. [GPU log](results/raw/fusion_cuda/gpu.log)

### Labelled jet classification

The driver uses [OpenML 42468](https://www.openml.org/d/42468), approximately 252 MB. It downloads the ARFF file automatically and checks SHA-256. To use a local copy, pass `--jet-data /path/to/hls4ml_lhc_jets_hlf.arff` to `run.py --jets`. The first 4,096 rows set the standardization parameters and check the alphabetical class order. The next 8,192 supply the labelled comparison. Original training overlap is unknown. The study compares fixed classifiers on these events and makes no generalization claim.

We reconstruct a dense model from the [QONNX QKeras weights](https://github.com/fastmachinelearning/qonnx_model_zoo/tree/704721e483e460d1cd99af0e18781718d9ca84f0/models/JetTagging/QKeras_hls4ml_3layer). The FP32 version uses weights on the original six-bit grid. The FP8 and INT8 graphs retain calibration on 64 Gaussian inputs (seed 433). [Evaluation](experiments/physics_bench/evaluate_jets.py) runs the generated C++ drivers and checks FP32 scores against ONNX Runtime with absolute and relative tolerances of 1e-5. Each of 128 batches gets 10 warmups and 100 timed calls. [Batch times](results/raw/jets/batch_latency_us.csv)

[Reference check](experiments/physics_bench/check_jet_reference.py) compares FP8 labels to the ONNX reference evaluator and ONNX Runtime with and without graph optimization. The [Windows run](results/raw/jets/fp8_reference.csv) and [Linux repeat](results/raw/jets/fp8_reference_linux.csv) used ONNX 1.23.2 and ONNX Runtime 1.32.0. The default optimized runtime disagreed with the other three paths. The cause remains open.

The separate [compatibility survey](results/raw/physics/compatibility_report.md) covers 25 exports including raw, derived and synthetic models. A pass means the session runs with finite outputs. The 18 passing exports are not 18 independent classification studies. [Model provenance](experiments/physics_models/manifest.json)

## Recompute on CUDA

Use a Linux machine with NVIDIA drivers and the full CUDA toolkit, including nvcc, cuRAND headers, cuBLAS and cuBLASLt. The recorded T4 runs used CUDA 13.0.88. A local GPU host with the same build dependencies can run

```sh
python3 run.py --blas --cuda --skip-unit-tests
python3 experiments/fusion/run_fusion_bench.py --backend cuda \
  --models QDQ_ReduceMean_Large,QDQ_MaxPool_Large,FP16_ReduceL2_Large,QDQ_GlobalAvgPool_Large,ONNX_QDQ_QuantMatMul_LeakyRelu_Large,ONNX_QDQ_QuantConv_Sigmoid_Large,FP8_QDQ_EncodedGemm_Large,FP8_QDQ_EncodedGemmOddScale_Large
```

For a separate CUDA GEMM check on Windows, use a Visual Studio x64 developer shell with CUDA 13.0 on PATH. The following command targets an RTX 3050 Ti (SM 86). It writes outside the archived data. The optional Alpaka vendor RNG is disabled because the benchmark generates its own inputs on the host. The same seed can give different matrices across C++ standard libraries. Compare the workload keys and trends across devices, not exact timings or input samples.

~~~powershell
nvcc -std=c++20 -O3 -DNDEBUG -DALPAKA_DISABLE_VENDOR_RNG -Xcompiler=/utf-8 -arch=sm_86 --extended-lambda --expt-relaxed-constexpr -DALPAKA_ACC_GPU_CUDA_ENABLED -DALPAKA_HAS_STD_ATOMIC_REF -Iexternal/alpaka/include -Iexternal/sofieBLAS/include results/raw/blas_formats_cuda/bench_formats.cu -lcublasLt -lcublas -o audit.exe
.\audit.exe --seed 433 --acc-out check_acc.csv --lat-out check_lat.csv
~~~

For a separate Colab GPU host, generate the headers locally and package only the required files.

```sh
python3 experiments/fusion/run_fusion_bench.py --emit-only --backend cuda --work-dir build
tar czf gpu.tgz build/gen build/scaled_models external/alpaka/include \
  external/sofieBLAS/include external/SOFIE/core/inc external/SOFIE/utils \
  external/SOFIE/test/input_models/quantized experiments/fusion/run_fusion_bench.py \
  experiments/fusion/bench_driver.cpp
```

Upload gpu.tgz to /content, execute [colab_fusion.py](experiments/fusion/colab_fusion.py) and retrieve /content/fusion-out.tgz. Extract it in results/raw/fusion_cuda. The labelled inference experiment runs on CPU. We have no HIP measurements.

## Scope and provenance

The integration and archived measurements come from [the team benchmark snapshot](https://github.com/othmanehousni/SOFIE-ML4SCIENCE/tree/aaf0d9aa613630db1baa878a03de97eff7b78ce4) and the accompanying team handoff. Use the commit supplied with the submission for the final documentation, report and class analysis.

The jet classifier is reconstructed from six-bit weights, with no training, hyperparameter search or cross-validation. Its FP32 version is a controlled numerical reference. The graph-level baseline uses the same local BLAS as the integrated version. It estimates the joint effect of compiler changes. The GEMM comparison instead varies formats within a backend. No hardware memory-traffic counters were collected.

Analysis uses [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [ONNX](https://onnx.ai/), [ONNX Runtime](https://onnxruntime.ai/) and [ml_dtypes](https://github.com/jax-ml/ml_dtypes). Native builds use [Alpaka](https://github.com/alpaka-group/alpaka), [OpenBLAS](https://www.openblas.net/), [Protobuf](https://protobuf.dev/), [Boost](https://www.boost.org/), [GoogleTest](https://github.com/google/googletest) and optionally [CUDA/cuBLAS](https://developer.nvidia.com/cublas).

## Source contributions

Development happened in the upstream pull requests below, where the commit history and review threads remain. This repository is the integration snapshot: it bundles the patched libraries so that one checkout builds and tests everything, which is why its own history is short.

| Change | Pull request | Automated check | Used in |
|---|---|---|---|
| LeakyReLU and sigmoid epilogues | [SOFIE #104](https://github.com/ML4EP/SOFIE/pull/104) | QDQ MatMul+LeakyReLU and Conv+sigmoid end-to-end tests | Fusion figure |
| Direct FP8 GEMM output | [SOFIE #105](https://github.com/ML4EP/SOFIE/pull/105) | FP8 encoded GEMM and odd-scale control tests | Fusion figure |
| Quantized reductions | [SOFIE #108](https://github.com/ML4EP/SOFIE/pull/108) | `TestQuantizedReduce` | Fusion figure |
| Quantized pooling | [SOFIE #109](https://github.com/ML4EP/SOFIE/pull/109) | `TestQuantizedPool` | Fusion figure |
| BF16 workflow | [SOFIE #110](https://github.com/ML4EP/SOFIE/pull/110) | `TestBf16Workflow` and BF16 end-to-end tests | Jet table |
| Serial CPU execution | [SOFIE fork branch](https://github.com/AliNajb/SOFIE/tree/feat/alpaka-cpu-quantization) | 66 end-to-end CPU tests | All CPU results |
| BF16 products | [sofieBLAS #19](https://github.com/ML4EP/sofieBLAS/pull/19) | `sofieBLAS.cpu` | GEMM speed figure |
| Mixed FP8 inputs | [sofieBLAS #22](https://github.com/ML4EP/sofieBLAS/pull/22) | `sofieBLAS.cpu` | Input sweep figure |
| Integration fixes | this repository | all of the above | All results |


- SOFIE [activation epilogues](https://github.com/ML4EP/SOFIE/pull/104), [direct FP8 output](https://github.com/ML4EP/SOFIE/pull/105), [reductions](https://github.com/ML4EP/SOFIE/pull/108), [pooling](https://github.com/ML4EP/SOFIE/pull/109), [BF16](https://github.com/ML4EP/SOFIE/pull/110) and [serial CPU support](https://github.com/AliNajb/SOFIE/tree/feat/alpaka-cpu-quantization).
- sofieBLAS [BF16 GEMMs](https://github.com/ML4EP/sofieBLAS/pull/19) and [mixed FP8 operands](https://github.com/ML4EP/sofieBLAS/pull/22). The mixed E5M2 study exercises sofieBLAS directly. The FP8 classifier uses E4M3.
- Local integration fixes guard GPU-only configuration and avoid reading beyond a broadcast bias in FP32 CPU GEMM when beta is zero. [CPU regression output](results/raw/blas_formats/cpu_regression.log) They also define the move operations of `RModel`, which were declared without a body, so the tests link with GCC 13.
- [Alpaka](https://github.com/alpaka-group/alpaka/tree/2fa91a34ed11b2076e474c5507d920e85cf9b79d) and the two library snapshots retain their licenses under external/.
