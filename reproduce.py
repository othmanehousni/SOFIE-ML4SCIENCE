"""Reproduce the CS-433 analysis and run the CPU suites without changing archived data."""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

REPOSITORY = "https://github.com/othmanehousni/SOFIE-ML4SCIENCE.git"
# Last snapshot before this runner was added. Includes both patched libraries.
SNAPSHOT = "0c292e068b4e34e87a4b632d0a51a906611112f0"
HOST = ["TestCoreStandalone", "TestBf16Workflow", "TestQuantizationCodec",
        "TestQuantizedPool", "TestQuantizedReduce"]
ALPAKA = "TestQuantizationFromONNXForAlpakaCpu"


def run(*cmd, cwd):
    print("+", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def sources(dest):
    if dest is None:
        return Path(__file__).resolve().parent
    dest = dest.resolve()
    if dest.exists():
        raise ValueError("--fetch requires a new directory")
    run("git", "clone", "--no-checkout", REPOSITORY, dest, cwd=Path.cwd())
    run("git", "checkout", "--detach", SNAPSHOT, cwd=dest)
    return dest


def analysis(root, out):
    for file in ("SOFIE/cmake/LocalDependencies.cmake",
                 "sofieBLAS/include/sofieBLAS/sofieBLAS.hpp",
                 "alpaka/include/alpaka/alpaka.hpp"):
        path = root / "external" / file
        if not path.is_file():
            raise FileNotFoundError(path)
    scripts = root / "scripts"
    raw = root / "results/raw"
    run(sys.executable, scripts / "check_results.py", cwd=root)
    # Use the same calculation as the paper without overwriting the frozen CSV.
    spec = importlib.util.spec_from_file_location("jet_effects", scripts / "jet_effects.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = list(module.effects(raw / "jets/predictions.csv"))
    with (out / "jet_effects.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (root / "results/jet_effects.csv").open(newline="") as f:
        if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError("Class-level results differ from the archived table")
    run(sys.executable, scripts / "generate_plots.py", "--raw-dir", raw,
        "--out-dir", out / "figures", cwd=root)
    for ext in ("png", "pdf"):
        files = list((out / "figures").glob("fig*." + ext))
        if len(files) != 4 or any(p.stat().st_size == 0 for p in files):
            raise ValueError("Expected four nonempty " + ext + " figures")
    print("PASS: archived data, class-level results and four figures", flush=True)


def check_suite(build, names, ctest):
    log = build / "tests.xml"
    log.unlink(missing_ok=True)
    # Selecting the Alpaka test also schedules CTest's model-generation fixtures.
    pattern = "^(" + "|".join(n.replace(".", r"\.") for n in names) + ")$"
    run(ctest, "--test-dir", build, "-C", "Release", "--output-on-failure",
        "--no-tests=error", "-R", pattern, "--output-junit", log, cwd=build)
    passed = {t.get("name") for t in ET.parse(log).iter("testcase")
              if t.get("status", "run") in ("run", "passed")
              and not any(t.find(tag) is not None for tag in ("failure", "error", "skipped"))}
    missing = set(names) - passed
    if missing:
        raise RuntimeError("Missing or skipped tests: " + ", ".join(sorted(missing)))
    print("PASS:", ", ".join(names), flush=True)


def native(root, out, jobs):
    cmake = os.environ.get("CMAKE") or shutil.which("cmake")
    ctest = os.environ.get("CTEST") or shutil.which("ctest")
    if not cmake or not ctest:
        raise RuntimeError("Install CMake and CTest 3.21+ as described in BUILD.md")
    suites = [
        ("sofieBLAS", ["-DSOFIEBLAS_BUILD_TESTS=ON", "-DCPU_BLAS_LIB=OpenBLAS",
                       "-DSOFIEBLAS_ENABLE_CUDA=OFF", "-DSOFIEBLAS_ENABLE_HIP=OFF"],
         ["test_cpu"], ["sofieBLAS.cpu"]),
        ("SOFIE", ["-Dtesting=ON", "-DSOFIE_WITH_QUANTIZATION=ON",
                   "-DENABLE_ALPAKA_TESTS=ON", "-DALPAKA_BACKEND=cpu",
                   "-DBLA_VENDOR=OpenBLAS"], HOST, HOST + [ALPAKA]),
    ]
    for lib, flags, targets, tests in suites:
        build = out / lib
        run(cmake, "-S", root / "external" / lib, "-B", build,
            "-DCMAKE_BUILD_TYPE=Release", *flags, cwd=root)
        if lib == "sofieBLAS":
            cache = (build / "CMakeCache.txt").read_text(encoding="utf8", errors="replace")
            for key in ("OPENBLAS_LIB", "OPENBLAS_INCLUDE_DIR"):
                if key + "-NOTFOUND" in cache:
                    raise RuntimeError(f"{key} missing. Install OpenBLAS with CBLAS headers "
                                       "and set CMAKE_PREFIX_PATH if needed.")
        run(cmake, "--build", build, "--config", "Release", "--parallel", str(jobs),
            "--target", *targets, cwd=root)
        check_suite(build, tests, ctest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Analyse archived data only")
    parser.add_argument("--fetch", type=Path, metavar="NEW_DIR",
                        help="Clone the pinned team snapshot with both libraries and Alpaka")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel build jobs (default 2)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg",
                      CMAKE_BUILD_PARALLEL_LEVEL=str(args.jobs))
    root = sources(args.fetch)
    out = root / "build/reproduction"
    out.mkdir(parents=True, exist_ok=True)
    analysis(root, out)
    if args.quick:
        print("Native tests skipped by --quick.")
    else:
        native(root, out, args.jobs)
    print("Results:", out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, ET.ParseError,
            subprocess.CalledProcessError) as exc:
        sys.exit(f"FAILED: {exc}\nSee BUILD.md for dependencies and README.md for --quick.")

