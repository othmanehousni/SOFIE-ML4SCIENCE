"""Run locally emitted SOFIE pairs on a CUDA runtime (upload gpu.tgz first)."""
from pathlib import Path
import subprocess as sp

work = Path("/content/fusion")
work.mkdir(exist_ok=True)
sp.run(["tar", "-xzf", "/content/gpu.tgz", "-C", str(work)], check=True)
models = ["QDQ_ReduceMean", "QDQ_MaxPool", "FP16_ReduceL2", "QDQ_GlobalAvgPool",
          "ONNX_QDQ_QuantMatMul_LeakyRelu", "ONNX_QDQ_QuantConv_Sigmoid",
          "FP8_QDQ_EncodedGemm", "FP8_QDQ_EncodedGemmOddScale"]
out = work / "results/raw/fusion_cuda"
out.mkdir(parents=True, exist_ok=True)
with (out / "gpu.log").open("w") as log:
    for cmd in [["nvidia-smi"], ["nvcc", "--version"],
                ["python3", "-u", "experiments/fusion/run_fusion_bench.py",
                 "--work-dir", "build", "--backend", "cuda", "--from-generated",
                 "--models", ",".join(name + "_Large" for name in models)]]:
        proc = sp.Popen(cmd, cwd=work, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if "===" in line or "VERIFY" in line or "error" in line.lower():
                print(line[:400], flush=True)
        if proc.wait():
            print((out / "gpu.log").read_text()[-2000:])
            raise RuntimeError(cmd)
sp.run(["tar", "czf", "/content/fusion-out.tgz", "-C", str(out), "."], check=True)
