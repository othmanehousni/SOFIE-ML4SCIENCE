# Offline CPU build

Run from the repository root with CMake 3.21+, a C++20 compiler, OpenBLAS
(including CBLAS headers), Protobuf with a matching protoc, and GoogleTest
installed. Use a fresh build directory to avoid cached dependency paths.
Set CMAKE_PREFIX_PATH if the packages are outside the system search paths.

SOFIE tests and benchmarks use the headers in `external/sofieBLAS` and
`external/alpaka` directly. Building sofieBLAS separately is optional.
The bundled [Alpaka headers](https://github.com/alpaka-group/alpaka/tree/2fa91a34ed11b2076e474c5507d920e85cf9b79d)
are distributed under their [original license](external/alpaka/LICENSE).

## Automated CPU checks

Use the repository root in a Linux or WSL shell. The orchestrator is Python. The native code uses Unix compiler flags such as -pthread. For Windows without WSL, use the quick analysis in the README. On Debian with CMake 3.21 or later, a C++20 compiler, and matching Protobuf packages, the system prerequisites include the following packages.

~~~sh
sudo apt-get install build-essential cmake libopenblas-dev protobuf-compiler libprotobuf-dev libgtest-dev libboost-dev
python3 -m pip install -r requirements-analysis.txt
python3 reproduce.py --jobs 2
~~~

Use a Python 3.12 virtual environment for the Python commands. The full run passes with GCC 14.2 on Debian and with GCC 13.3, CMake 3.28.3, Protobuf 3.21.12 and OpenBLAS 0.3.26 on Ubuntu 24.04. Builds from before the `RModel` move fix fail to link `TestBf16Workflow` with GCC 13. The runner sets one OpenBLAS and OpenMP thread. Set CMAKE and CTEST to the paths of a matching pair of executables if needed. The two build trees are under `build/reproduction/`. Each contains a `tests.xml` after CTest runs. The SOFIE test selection automatically schedules its CTest fixtures to generate and compile the ONNX models. With limited memory, use `--jobs 1`.

Expected CTest entries are `sofieBLAS.cpu` and the six SOFIE entries listed below. For historical output see the [CPU matrix checks](results/raw/blas_formats/cpu_regression.log), [host tests](results/raw/fusion/host-experimental.log) and [generated inference tests](results/raw/fusion/alpaka-cpu-experimental.log). These logs come from the original experiments. A new run writes separate output. If a dependency is missing, install it and rerun. Use a fresh build directory if the toolchain changes.

## SOFIE quantization

```sh
cmake -S external/SOFIE -B build/sofie -DCMAKE_BUILD_TYPE=Release \
  -Dtesting=ON -DSOFIE_WITH_QUANTIZATION=ON -DENABLE_ALPAKA_TESTS=ON \
  -DALPAKA_BACKEND=cpu -DBLA_VENDOR=OpenBLAS
cmake --build build/sofie -j 4 --target TestCoreStandalone TestQuantizationCodec TestBf16Workflow TestQuantizedPool TestQuantizedReduce
CMAKE_BUILD_PARALLEL_LEVEL=4 ctest --test-dir build/sofie --output-on-failure \
  -R '^(TestCoreStandalone|TestQuantizationCodec|TestBf16Workflow|TestQuantizedPool|TestQuantizedReduce|TestQuantizationFromONNXForAlpakaCpu)$'
```

CTest generates the C++ models from the bundled ONNX files before building
and running the Alpaka inference tests.

## sofieBLAS unit tests and benchmark smoke test

```sh
cmake -S external/sofieBLAS -B build/blas -DSOFIEBLAS_BUILD_TESTS=ON \
  -DSOFIEBLAS_BUILD_BENCHMARKS=ON -DSOFIEBLAS_ENABLE_CUDA=OFF -DSOFIEBLAS_ENABLE_HIP=OFF
cmake --build build/blas -j 2
ctest --test-dir build/blas --no-tests=error --output-on-failure
```
