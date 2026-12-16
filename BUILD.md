# Offline CPU build

Run from the repository root with CMake 3.21+, a C++20 compiler, OpenBLAS
(including CBLAS headers), Protobuf with a matching protoc, and GoogleTest
installed. Use a fresh build directory to avoid cached dependency paths.
Set CMAKE_PREFIX_PATH if the packages are outside the system search paths.

SOFIE tests and benchmarks use the headers in `external/sofieBLAS` and
`external/alpaka` directly. Building sofieBLAS separately is optional.
The bundled [Alpaka headers](https://github.com/alpaka-group/alpaka/tree/2fa91a34ed11b2076e474c5507d920e85cf9b79d)
are distributed under their [original license](external/alpaka/LICENSE).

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
