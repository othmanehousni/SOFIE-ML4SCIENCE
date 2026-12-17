import subprocess as sp
from pathlib import Path
import os
os.makedirs('/content/ml4s-formats', exist_ok=True)
os.chdir('/content/ml4s-formats')
def run(cmd):
    print(cmd, flush=True)
    p = sp.run(cmd.split(), stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    print(p.stdout[:3000], flush=True)
    with open('cuda.log','a') as log:
        log.write(cmd+'\n'+p.stdout)
    p.check_returncode()
Path('cuda.log').write_text('')
run('tar xzf /content/formats.tgz')
run('nvidia-smi')
run('nvcc --version')
run('nvcc -std=c++20 -O3 -DNDEBUG -arch=native --extended-lambda --expt-relaxed-constexpr -DALPAKA_ACC_GPU_CUDA_ENABLED -DALPAKA_HAS_STD_ATOMIC_REF -Iexternal/alpaka/include -Iexternal/sofieBLAS/include results/raw/blas_formats_cuda/bench_formats.cu -lcublasLt -lcublas -o bench')
run('./bench')
run('tar czf /content/gemm-out.tgz gemm_accuracy.csv gemm_latency.csv cuda.log')
