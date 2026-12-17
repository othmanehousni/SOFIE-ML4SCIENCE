"""Compare same-device speedups for pre-encoded inputs and FP32 output."""
import csv
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "results"
raw = root / "raw"
formats = {
    "fp16_fp32": "FP16",
    "bf16_fp32": "BF16",
    "fp8_e4m3_e4m3_fp32": "E4M3 × E4M3",
    "fp8_e4m3_e5m2_fp32": "E4M3 × E5M2",
    "fp8_e5m2_e5m2_fp32": "E5M2 × E5M2",
}


def load(path):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["shape"] == "512x512x512" and r["output"] == "FP32"]
    for r in rows:
        assert [int(r[k]) for k in ("warmup", "iters", "repeats")] == [10, 100, 7]
    return {r["format"]: float(r["median_us"]) for r in rows}


cpu = load(raw / "blas_formats/gemm_latency.csv")
gpu = [load(raw / f"blas_a100/latency_{i}.csv") for i in range(3)]
h100 = [load(raw / f"blas_h100/latency_{i}.csv") for i in range(3)]
fig, ax = plt.subplots(figsize=(8.5, 5.7))
fig.subplots_adjust(left=.21, right=.97, top=.78, bottom=.19)
fig.text(.04,.93,"sofieBLAS  /  Speed relative to FP32",weight="bold",size=15,color="#142b43")
fig.text(.04,.86,"512 × 512 matrix multiplication   ·   FP32 output   ·   Each device uses its own FP32 baseline",size=10)
ax.set_xscale("log",base=2)
ax.set_xlim(.12,16)
ax.set_ylim(4.55,-.65)
ax.axvline(1,color="#526475",ls="--",lw=1.25)
ax.axhspan(.52,1.48,color="#eef6f4")
ax.set_axisbelow(True)
ax.grid(axis="x",color="#dce3ea")
with (raw / "blas_h100/ryzen_a100_h100.csv").open("w",newline="",encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["inputs","device","fp32_us","format_us","speedup","min_ratio","max_ratio"])
    for i,(key,name) in enumerate(formats.items()):
        for runs,label,offset,color,marker in [
            ([cpu],"Ryzen 7 7735HS · 1 thread",-.27,"#2457a1","o"),
            (gpu,"NVIDIA A100 · 40 GB",0,"#007b62","s"),
            (h100,"NVIDIA H100 · 80 GB",.27,"#ad4400","^")]:
            values = [r["fp32"]/r[key] for r in runs]
            x = median(values)
            writer.writerow([name,label,median(r["fp32"] for r in runs),median(r[key] for r in runs),x,min(values),max(values)])
            ax.plot(x,i+offset,marker,color=color,ms=7,label=label if i==0 else None)
            ax.annotate(f"{x:.2f}×",(x,i+offset),xytext=(8,0),textcoords="offset points",va="center",color=color,weight="bold",fontsize=9)
ax.set_xticks([.25,.5,1,2,4,8,16],["0.25×","0.5×","1×","2×","4×","8×","16×"])
ax.set_yticks(range(5),formats.values())
ax.minorticks_off()
ax.tick_params(length=0,pad=7)
ax.spines[:].set_visible(False)
fig.legend(ncol=3,loc="lower center",frameon=False,fontsize=10)
for ext in ("pdf","png"):
    fig.savefig(root / "figures" / ("ryzen_a100_h100."+ext),dpi=200,bbox_inches="tight")

