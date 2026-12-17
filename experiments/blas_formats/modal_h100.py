"""Run from the repo root with python -m modal run experiments/blas_formats/modal_h100.py."""
from pathlib import Path
import modal

root = Path(__file__).resolve().parent.parent.parent
app = modal.App("sofie-bf16")
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
         .add_local_dir(root / "external/alpaka/include", "/src/alpaka")
         .add_local_dir(root / "external/sofieBLAS/include", "/src/blas")
         .add_local_file(root / "results/raw/blas_formats_cuda/bench_formats.cu", "/src/bench.cu"))


@app.function(image=image, gpu="H100", timeout=420)
def measure():
    import subprocess
    import os
    os.chdir("/tmp")
    logs = []

    def run(cmd):
        p = subprocess.run(cmd.split(), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(p.stdout[-1200:], flush=True)
        logs.append(cmd + "\n" + p.stdout)
        p.check_returncode()

    run("nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv")
    run("nvcc --version")
    src = Path("/src/bench.cu").read_text()
    marker = '{512, 512, 512, "512x512x512"},'
    assert src.count(marker) == 1
    src = src.replace(marker, marker + '\n{1024,1024,1024,"1024x1024x1024"},\n{2048,2048,2048,"2048x2048x2048"},')
    src = src.replace("      // FP8 pairs (", "      if (sh.m > 512) continue;\n      // FP8 pairs (")
    src = src.replace("if (!reg.allShapes &&", "if (sh.m > 512) continue;\n        if (!reg.allShapes &&")
    Path("study.cu").write_text(src)
    run("nvcc -std=c++20 -O3 -DNDEBUG -arch=sm_90 --extended-lambda --expt-relaxed-constexpr -DALPAKA_ACC_GPU_CUDA_ENABLED -DALPAKA_HAS_STD_ATOMIC_REF -I/src/alpaka -I/src/blas study.cu -lcublasLt -lcublas -o bench")
    run("./bench --mode accuracy")
    files = ["gemm_accuracy.csv"]
    for i in range(3):
        files.append(f"latency_{i}.csv")
        run(f"./bench --mode latency --lat-out {files[-1]}")
    return {**{f: Path(f).read_bytes() for f in files}, "gpu.log": "".join(logs).encode()}


@app.local_entrypoint()
def main():
    out = root / "results/raw/blas_h100"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in measure.remote().items():
        (out / name).write_bytes(data)


