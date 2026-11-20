"""Build and run the single-threaded comparison against hpcgame_prepare/lu_decompose."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare_driver(lu_dir, build_dir):
    lu = (lu_dir / "lu.cpp").read_text(encoding="utf-8")
    driver = lu[lu.index("template <int b = 32>\nvoid lu("):]
    # Derive all variants from the same LU panel, pivoting, TRSM and update sites.
    for old, new in [
        ("template <int b = 32>", "template <typename Update, int b = 32>"),
        ("void lu(double* A, int n, int* ipiv)",
         "void factor_with_update(double* A, int n, int* ipiv, Update&& update)"),
        ("dgemm(r, r, b, -1.0,", "update(r, r, b, -1.0,"),
    ]:
        if driver.count(old) != 1:
            raise ValueError(f"LU source layout has changed, expected one occurrence of {old!r}")
        driver = driver.replace(old, new)
    (build_dir / "driver.inc").write_text(driver, encoding="utf-8")

    bench = (lu_dir / "lu_bench.cpp").read_text(encoding="utf-8")
    start = bench.index("bool verify(")
    end = bench.index("} // namespace", start)
    (build_dir / "verify.inc").write_text(bench[start:end], encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lu_dir", type=Path, help="directory containing lu.cpp and lu_bench.cpp")
    parser.add_argument("openblas", type=Path, help="SciPy OpenBLAS LP64 DLL")
    parser.add_argument("sizes", type=int, nargs="*", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1 or any(n < 32 or n > 46340 or n % 32 for n in args.sizes):
        parser.error("trials must be positive and sizes must be multiples of 32 in [32, 46340]")
    root = Path(__file__).resolve().parent
    lu_dir = args.lu_dir.resolve(strict=True)
    dll = args.openblas.resolve(strict=True)
    with TemporaryDirectory(prefix=".winograd-lu-", dir=root) as temp:
        build = Path(temp).resolve()
        if build.parent != root:
            raise RuntimeError("unexpected benchmark build directory")
        prepare_driver(lu_dir, build)
        exe = build / "benchmark_lu.exe"
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", "-mavx2", "-mfma", "-fopenmp",
             "-I", str(lu_dir), "-I", str(build), str(root / "benchmark_lu.cpp"),
             str(root / "xgemms.cpp"), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe), str(dll), str(args.trials), *map(str, args.sizes)], check=True)


if __name__ == "__main__":
    main()
