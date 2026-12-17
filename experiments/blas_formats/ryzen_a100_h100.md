# Matrix multiplication on Ryzen, A100 and H100

Run from the project root with Python 3.11 or newer. The saved measurements are sufficient to reproduce the figure offline after installing Matplotlib.

```sh
python -m pip install matplotlib==3.11.2
python scripts/plot_ryzen_a100_h100.py
```

The script writes the PDF and PNG to `results/figures/ryzen_a100_h100.*` and the 15 plotted points to `results/raw/blas_h100/ryzen_a100_h100.csv`.

## How to read the figure

Each point compares two 512 by 512 matrix multiplications on the same device. Both write FP32. Inputs are already encoded, so timing excludes input conversion. A value above 1 means the lower-precision inputs reduced latency. The benchmark measures one GEMM, excluding the rest of model inference.

Each run uses 10 warm-up calls and seven groups of 100 timed calls. For each run we divide the FP32 median latency by the selected format's median latency. We show one CPU run and the median of three ratios per GPU. The CSV gives the smallest and largest observed ratios and separate median latencies in microseconds. The CPU range reflects a single run.

The Ryzen 7 7735HS used single-threaded OpenBLAS. The A100 SXM4 40 GB and H100 80 GB used CUDA 12.8.93. GPU logs report library capabilities. They do not identify the kernel executed for each call.

For the H100 BF16 error quoted in the report, filter `results/raw/blas_h100/gemm_accuracy.csv` by regime `gaussian_n01`, scale_mode `unscaled`, shape `512x512x512` and format `bf16_fp32`. The relative Frobenius error is 0.002357451 (0.236%). This measures matrix error, not classification accuracy.

## Optional fresh measurements

Use a separate copy because these commands overwrite the saved measurements. Hardware and runtime conditions affect latency. The CPU command uses Linux or WSL with g++ supporting C++20 and the OpenBLAS development package.

```sh
OPENBLAS_NUM_THREADS=1 python3 experiments/blas_formats/run_blas_formats.py --seed 433 --warmup 10 --iters 100 --repeats 7 --openblas-threads 1
```

The following commands require an authenticated Modal account and incur GPU charges. Each launcher sends the benchmark CUDA source, the Alpaka and sofieBLAS include directories and the launcher to Modal. Run the plot script again after both jobs finish.

```sh
python -m pip install modal==1.7.1
python -m modal run experiments/blas_formats/modal_bf16.py
python -m modal run experiments/blas_formats/modal_h100.py
python scripts/plot_ryzen_a100_h100.py
```
