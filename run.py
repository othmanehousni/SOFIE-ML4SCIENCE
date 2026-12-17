#!/usr/bin/env python3
"""Top-level reproducibility runner for the CS-433 ML4Science SOFIE project.

Supports the three-tier reproducibility workflow:
  Level 1  (--plots)   Regenerate all figures from committed results/raw/ CSVs
                       (no C++ compiler, CMake, or GPU required).
  Level 2a (--blas)    Run external/sofieBLAS unit tests and multi-format GEMM
                       accuracy, dynamic-range, and latency benchmarks.
  Level 2b (--fusion)  Run baseline vs experimental SOFIE operator-fusion
                       codegen diffs, tests, and paired A/B latency benchmarks.
  Level 2c (--physics) Verify/prepare CERN/HEP physics ONNX models and run
                       end-to-end SOFIE quantized inference benchmarks.
  Level 2d (--jets)    Measure accuracy and latency on labelled simulated jets.
  All      (--all)     Run the CPU pipeline and regenerate figures.

Optional GPU flags (--cuda, --arch) are forwarded to stages that support CUDA.
All paths are resolved relative to this repository root; external toolchains
can be overridden via environment variables (CMAKE, OPENBLAS_LIB, OPENBLAS_INC,
CMAKE_PREFIX_PATH, SOFIE_BUILD_DEPS, OPENBLAS_NUM_THREADS).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BUILD_ROOT = Path(tempfile.gettempdir()) / "sofie-ml4science-build"


def detect_deps_dir() -> Optional[Path]:
    """Optionally locate a local dependency prefix via env or sibling directory."""
    env_deps = os.environ.get("SOFIE_BUILD_DEPS")
    if env_deps:
        p = Path(env_deps).expanduser().resolve()
        if p.is_dir():
            return p
    sibling = REPO_ROOT.parent / "build-deps" / "local"
    if sibling.is_dir():
        return sibling
    return None


def detect_cmake(deps_dir: Optional[Path]) -> Optional[str]:
    if os.environ.get("CMAKE"):
        return os.environ["CMAKE"]
    if deps_dir is not None:
        candidate = deps_dir / "usr" / "bin" / "cmake"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("cmake")


def detect_openblas(deps_dir: Optional[Path]) -> Tuple[Optional[Path], Optional[Path]]:
    lib_candidates: List[Path] = []
    inc_candidates: List[Path] = []

    if os.environ.get("OPENBLAS_LIB"):
        lib_candidates.append(Path(os.environ["OPENBLAS_LIB"]))
    if os.environ.get("OPENBLAS_INC"):
        inc_candidates.append(Path(os.environ["OPENBLAS_INC"]))

    if deps_dir is not None:
        lib_candidates.extend(
            [
                deps_dir / "usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so",
                deps_dir / "usr/lib/x86_64-linux-gnu/libopenblas.so",
            ]
        )
        inc_candidates.extend(
            [
                deps_dir / "usr/include/x86_64-linux-gnu/openblas-pthread",
                deps_dir / "usr/include/openblas",
                deps_dir / "usr/include",
            ]
        )

    lib_candidates.extend(
        [
            Path("/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so"),
            Path("/usr/lib/x86_64-linux-gnu/openblas-serial/libopenblas.so"),
            Path("/usr/lib/x86_64-linux-gnu/libopenblas.so"),
            Path("/usr/local/lib/libopenblas.so"),
        ]
    )
    inc_candidates.extend(
        [
            Path("/usr/include/x86_64-linux-gnu/openblas-pthread"),
            Path("/usr/include/x86_64-linux-gnu/openblas-serial"),
            Path("/usr/include/openblas"),
            Path("/usr/include"),
            Path("/usr/local/include"),
        ]
    )

    lib = next((p for p in lib_candidates if p.exists()), None)
    inc = next((p for p in inc_candidates if (p / "cblas.h").exists()), None)
    return lib, inc


def build_stage_env(args: argparse.Namespace) -> Dict[str, str]:
    """Assemble child environment with auto-detected toolchain overrides."""
    env = os.environ.copy()
    deps_dir = detect_deps_dir()

    cmake_bin = detect_cmake(deps_dir)
    if cmake_bin and not env.get("CMAKE"):
        env["CMAKE"] = cmake_bin

    openblas_lib, openblas_inc = detect_openblas(deps_dir)
    if openblas_lib and not env.get("OPENBLAS_LIB"):
        env["OPENBLAS_LIB"] = str(openblas_lib)
    if openblas_inc and not env.get("OPENBLAS_INC"):
        env["OPENBLAS_INC"] = str(openblas_inc)

    if deps_dir is not None:
        env.setdefault("SOFIE_BUILD_DEPS", str(deps_dir))
        extra_bin = deps_dir / "usr" / "bin"
        if extra_bin.is_dir():
            path_parts = env.get("PATH", "").split(os.pathsep)
            if str(extra_bin) not in path_parts:
                env["PATH"] = str(extra_bin) + os.pathsep + env.get("PATH", "")

        extra_libs = [
            deps_dir / "usr" / "lib" / "x86_64-linux-gnu",
            deps_dir / "usr" / "lib" / "x86_64-linux-gnu" / "openblas-pthread",
        ]
        existing_ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
        for lib_dir in extra_libs:
            if lib_dir.is_dir() and str(lib_dir) not in existing_ld:
                existing_ld.append(str(lib_dir))
        if existing_ld:
            env["LD_LIBRARY_PATH"] = ":".join(existing_ld)

    if not env.get("CMAKE_PREFIX_PATH"):
        prefix_candidates = [Path(sys.prefix)]
        if deps_dir is not None and (deps_dir / "usr").is_dir():
            prefix_candidates.append(deps_dir / "usr")
        valid_prefixes = [str(p) for p in prefix_candidates if p.is_dir()]
        if valid_prefixes:
            env["CMAKE_PREFIX_PATH"] = ";".join(valid_prefixes)

    env.setdefault("OPENBLAS_NUM_THREADS", str(args.openblas_threads))
    env.setdefault("OMP_NUM_THREADS", str(args.openblas_threads))
    if args.arch:
        env["CMAKE_CUDA_ARCHITECTURES"] = args.arch
        env["SOFIE_BENCHMARK_CUDA_ARCH"] = args.arch
    return env


def run_cmd(
    cmd: List[str],
    *,
    env: Dict[str, str],
    cwd: Path = REPO_ROOT,
    dry_run: bool = False,
    log_path: Optional[Path] = None,
) -> None:
    printable = " ".join(cmd)
    print(f"[run.py] $ {printable}", flush=True)
    if dry_run:
        return
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log_path.write_text(proc.stdout, encoding="utf-8")
        sys.stdout.write(proc.stdout)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    else:
        subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def stage_blas(args: argparse.Namespace, env: Dict[str, str]) -> None:
    """Level 2a: sofieBLAS unit tests and multi-format GEMM micro-benchmarks."""
    print("\n=== Stage 2a: sofieBLAS unit tests & numerical format benchmarks ===")
    sofieblas_dir = REPO_ROOT / "external" / "sofieBLAS"
    out_dir = REPO_ROOT / "results" / "raw" / "blas_formats"
    test_log = (out_dir.with_name("blas_formats_cuda") if args.cuda else out_dir) / "sofieblas_tests.log"
    blas_build_root = args.build_root / "blas"

    if not args.skip_unit_tests:
        cmake_bin = env.get("CMAKE") or shutil.which("cmake")
        ctest_bin = None
        if cmake_bin:
            sibling_ctest = Path(cmake_bin).parent / "ctest"
            ctest_bin = str(sibling_ctest) if sibling_ctest.is_file() else shutil.which("ctest")
        if cmake_bin and ctest_bin:
            test_build = blas_build_root / "sofieblas_tests"
            cfg_cmd = [
                cmake_bin,
                "-S",
                str(sofieblas_dir),
                "-B",
                str(test_build),
                "-DSOFIEBLAS_BUILD_TESTS=ON",
                "-DSOFIEBLAS_BUILD_BENCHMARKS=OFF",
                f"-DSOFIEBLAS_ENABLE_CUDA={'ON' if args.cuda else 'OFF'}",
                "-DSOFIEBLAS_ENABLE_HIP=OFF",
                "-DCPU_BLAS_LIB=OpenBLAS",
            ]
            if args.cuda and args.arch:
                cfg_cmd.append(f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}")
            if env.get("OPENBLAS_LIB"):
                cfg_cmd.append(f"-DBLAS_openblas_LIBRARY={env['OPENBLAS_LIB']}")
            run_cmd(cfg_cmd, env=env, dry_run=args.dry_run)
            run_cmd(
                [cmake_bin, "--build", str(test_build), "-j", str(args.jobs)],
                env=env,
                dry_run=args.dry_run,
            )
            run_cmd(
                [ctest_bin, "--test-dir", str(test_build), "--output-on-failure", "-V"],
                env=env,
                dry_run=args.dry_run,
                log_path=test_log,
            )
        else:
            print(
                "[run.py] Warning: cmake/ctest not found; skipping external/sofieBLAS CTest unit suite.",
                file=sys.stderr,
            )

    if args.cuda:
        folder = REPO_ROOT / "results/raw/blas_formats_cuda"
        binary = blas_build_root / "bench_cuda"
        if not args.dry_run:
            blas_build_root.mkdir(parents=True, exist_ok=True)
        arch = f"sm_{args.arch}" if args.arch else "native"
        run_cmd(["nvcc", "-std=c++20", "-O3", "-DNDEBUG", f"-arch={arch}",
                 "--extended-lambda", "--expt-relaxed-constexpr", "-DALPAKA_ACC_GPU_CUDA_ENABLED",
                 "-DALPAKA_HAS_STD_ATOMIC_REF", f"-I{REPO_ROOT / 'external/alpaka/include'}",
                 f"-I{REPO_ROOT / 'external/sofieBLAS/include'}", str(folder / "bench_formats.cu"),
                 "-lcublasLt", "-lcublas", "-o", str(binary)], env=env, dry_run=args.dry_run)
        run_cmd([str(binary), "--seed", str(args.seed), "--acc-out", str(folder / "gemm_accuracy.csv"),
                 "--lat-out", str(folder / "gemm_latency.csv")], env=env, dry_run=args.dry_run)
        return

    script = REPO_ROOT / "experiments" / "blas_formats" / "run_blas_formats.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing sofieBLAS benchmark script: {script}")

    bench_cmd = [
        args.python,
        str(script),
        "--seed",
        str(args.seed),
        "--openblas-threads",
        str(args.openblas_threads),
        "--build-dir",
        str(blas_build_root / "bench"),
        "--out-dir",
        str(out_dir),
        "--test-log",
        str(test_log),
    ]
    run_cmd(bench_cmd, env=env, dry_run=args.dry_run)


def stage_fusion(args: argparse.Namespace, env: Dict[str, str]) -> None:
    """Level 2b: Baseline vs experimental SOFIE operator fusion benchmark."""
    print("\n=== Stage 2b: Baseline vs experimental SOFIE fusion benchmark ===")
    script = REPO_ROOT / "experiments" / "fusion" / "run_fusion_bench.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing fusion benchmark script: {script}")
    cmd = [
        args.python,
        str(script),
        "--backend",
        "cuda" if args.cuda else "cpu",
        "--seed",
        str(args.seed),
        "--openblas-threads",
        str(args.openblas_threads),
        "--work-dir",
        str(args.build_root / "fusion"),
        "--out-dir",
        str(REPO_ROOT / "results" / "raw" / ("fusion_cuda" if args.cuda else "fusion")),
    ]
    run_cmd(cmd, env=env, dry_run=args.dry_run)


def stage_physics(args: argparse.Namespace, env: Dict[str, str]) -> None:
    """Level 2c: Prepare/verify physics ONNX models and run SOFIE benchmarks."""
    print("\n=== Stage 2c: Physics ONNX models & end-to-end SOFIE benchmarks ===")
    prep_script = REPO_ROOT / "experiments" / "physics_models" / "prepare_models.py"
    if not args.skip_model_prep:
        if not prep_script.is_file():
            raise FileNotFoundError(f"Missing model preparation script: {prep_script}")
        prep_cmd = [args.python, str(prep_script)]
        if not args.redownload:
            prep_cmd.append("--skip-download")
        run_cmd(prep_cmd, env=env, dry_run=args.dry_run)

    bench_script = REPO_ROOT / "experiments" / "physics_bench" / "run_physics_bench.py"
    if not bench_script.is_file():
        raise FileNotFoundError(f"Missing physics benchmark script: {bench_script}")
    bench_cmd = [
        args.python,
        str(bench_script),
        "--backend",
        "cpu",
        "--seed",
        str(args.seed),
        "--models-dir",
        str(REPO_ROOT / "experiments" / "physics_models"),
        "--results-dir",
        str(REPO_ROOT / "results" / "raw" / "physics"),
        "--work-dir",
        str(args.build_root / "physics"),
    ]
    run_cmd(bench_cmd, env=env, dry_run=args.dry_run)


def stage_plots(args: argparse.Namespace, env: Dict[str, str]) -> None:
    """Level 1: Regenerate all figures from committed results/raw/ CSVs."""
    print("\n=== Stage 1: Regenerate publication figures from results/raw/ CSVs ===")
    script = REPO_ROOT / "scripts" / "generate_plots.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing plotting script: {script}")
    cmd = [
        args.python,
        str(script),
        "--raw-dir",
        str(REPO_ROOT / "results" / "raw"),
        "--out-dir",
        str(REPO_ROOT / "results" / "figures"),
    ]
    run_cmd(cmd, env=env, dry_run=args.dry_run)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description=(
            "Reproducibility entry point for CS-433 ML4Science SOFIE & sofieBLAS "
            "low-precision quantization benchmarks."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 run.py --plots              # Level 1: figures only (no compiler/GPU)\n"
            "  python3 run.py --blas               # Level 2a: sofieBLAS tests & GEMM study\n"
            "  python3 run.py --fusion             # Level 2b: baseline vs experimental fusion\n"
            "  python3 run.py --physics            # Level 2c: physics ONNX end-to-end benchmarks\n"
            "  python3 run.py --all                # Full pipeline: blas -> fusion -> physics -> plots\n"
            "  python3 run.py --fusion --cuda       # Level 3: CUDA fusion benchmark\n"
        ),
    )

    stages = parser.add_argument_group("reproducibility stages")
    stages.add_argument(
        "--plots",
        action="store_true",
        help="Level 1: regenerate all figures in results/figures/ from results/raw/ CSVs.",
    )
    stages.add_argument(
        "--blas",
        action="store_true",
        help="Level 2a: run external/sofieBLAS unit tests and numerical format GEMM benchmarks.",
    )
    stages.add_argument(
        "--fusion",
        action="store_true",
        help="Level 2b: run baseline vs experimental SOFIE operator fusion benchmarks.",
    )
    stages.add_argument(
        "--physics",
        action="store_true",
        help="Level 2c: verify/prepare physics ONNX models and run SOFIE end-to-end benchmarks.",
    )
    stages.add_argument(
        "--all",
        action="store_true",
        help="Run all stages in order: blas -> fusion -> physics -> plots.",
    )

    opts = parser.add_argument_group("execution options")
    opts.add_argument(
        "--cuda",
        action="store_true",
        help="Enable CUDA backend where supported (Level 3; requires NVIDIA GPU + CUDA Toolkit).",
    )
    opts.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Optional CUDA SM architecture passed to GPU builds (e.g. 80, 86, 89, 90).",
    )
    opts.add_argument(
        "--python",
        type=str,
        default=os.environ.get("PYTHON", sys.executable),
        help="Python interpreter used to invoke sub-scripts (default: current interpreter).",
    )
    opts.add_argument(
        "--seed",
        type=int,
        default=433,
        help="Deterministic random seed forwarded to benchmarks (default: 433).",
    )
    opts.add_argument(
        "--openblas-threads",
        type=int,
        default=int(os.environ.get("OPENBLAS_NUM_THREADS", "1")),
        help="OPENBLAS_NUM_THREADS for reproducible CPU timing (default: 1).",
    )
    opts.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(os.cpu_count() or 2, 8)),
        help="Parallel build jobs for CMake targets (default: min(nproc, 8)).",
    )
    opts.add_argument(
        "--build-root",
        type=Path,
        default=DEFAULT_BUILD_ROOT,
        help="Out-of-tree temporary build root (never inside the git repository).",
    )
    opts.add_argument(
        "--skip-unit-tests",
        action="store_true",
        help="Skip external/sofieBLAS CTest unit tests during --blas.",
    )
    opts.add_argument(
        "--skip-model-prep",
        action="store_true",
        help="Skip experiments/physics_models/prepare_models.py during --physics.",
    )
    opts.add_argument("--jets", action="store_true", help="Run the labelled jet study on Alpaka CPU.")
    opts.add_argument("--jet-data", type=Path, help="OpenML 42468 ARFF file (downloaded if absent).")
    opts.add_argument(
        "--redownload",
        action="store_true",
        help="Re-download raw CERN ONNX models from GitHub instead of reusing local files.",
    )
    opts.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact commands that would be executed without running them.",
    )

    args = parser.parse_args(argv)
    if args.cuda and (args.physics or args.all or args.jets):
        parser.error("The physics driver is CPU-only. Use --fusion --cuda for GPU comparisons.")
    if not any([args.jets, args.plots, args.blas, args.fusion, args.physics, args.all]):
        parser.print_help()
        sys.exit(1)
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    env = build_stage_env(args)

    run_blas_flag = args.all or args.blas
    run_fusion_flag = args.all or args.fusion
    run_physics_flag = args.all or args.physics
    run_plots_flag = args.all or args.plots

    if run_blas_flag:
        stage_blas(args, env)
    if run_fusion_flag:
        stage_fusion(args, env)
    if run_physics_flag:
        stage_physics(args, env)
    if args.jets or args.all:
        work = args.build_root.resolve() / "physics"
        bench = REPO_ROOT / "experiments" / "physics_bench"
        if not run_physics_flag:
            run_cmd([args.python, str(bench / "run_physics_bench.py"), "--backend", "cpu",
                     "--filter", "lhc_jet_tagger", "--work-dir", str(work), "--no-write-reports"],
                    env=env, dry_run=args.dry_run)
        data = args.jet_data or work / "jets.arff"
        run_cmd([args.python, str(bench / "evaluate_jets.py"), "--work-dir", str(work),
                 "--data", str(data)], env=env, dry_run=args.dry_run)
        run_cmd([args.python, str(bench / "check_jet_reference.py"), "--data", str(data)],
                env=env, dry_run=args.dry_run)
    if run_plots_flag:
        stage_plots(args, env)

    print("\n[run.py] Selected stage(s) completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
