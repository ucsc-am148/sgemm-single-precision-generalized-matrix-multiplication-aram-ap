"""Standalone correctness + timing test for kernel6_stretch.cu (K6 stretch goal).

Uses cupy to load and launch the CUDA C++ kernel, then compares against
numpy A @ B. Requires M, N, K to be multiples of 4 (vectorized float4 loads).

Usage: python k6_runner.py
Author: Claude Code
Coauthor: Aram Aprahamian 
Note: I just had claude make this runner since I don't know how how to use cupy to load and launch kernels.
"""
import math
import pathlib
import time

import cupy as cp
import numpy as np

SIZES = [
    (256, 256, 256),    # square baseline
    (768, 256, 512),    # M > N
    (256, 768, 512),    # N > M
    (768, 768, 512),    # square but larger
    (1024, 1024, 1024), # even larger — sanity check, not autograded
    (2048, 2048, 2048),
]
TOL = 1e-2

BM, BN = 64, 64
THREADS = 256


def load_kernel():
    code = pathlib.Path("kernel6_stretch.cu").read_text()
    return cp.RawKernel(code, "sgemm_vectorize",
                        options=("-std=c++17", "--use_fast_math"))


def launch(k6, dA, dB, dC, M, N, K):
    grid = (math.ceil(N / BN), math.ceil(M / BM))
    k6(grid, (THREADS,), (dA, dB, dC, M, N, K))


def bench_one(k6, dA, dB, dC, M, N, K, warmup=2, iters=5):
    for _ in range(warmup):
        launch(k6, dA, dB, dC, M, N, K)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        launch(k6, dA, dB, dC, M, N, K)
    cp.cuda.Device().synchronize()
    return (time.perf_counter() - t0) / iters


def run_one(k6, M, N, K):
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    ref = A @ B

    dA = cp.asarray(A)
    dB = cp.asarray(B)
    dC = cp.zeros((M, N), dtype=cp.float32)

    try:
        launch(k6, dA, dB, dC, M, N, K)
        cp.cuda.Device().synchronize()
    except Exception as e:
        print(f"{'k6_vectorize':14s} {M:>5d} {N:>5d} {K:>5d}  CRASH: {type(e).__name__}: {e}")
        return

    out = cp.asnumpy(dC)
    err = float(np.max(np.abs(out - ref)))
    t = bench_one(k6, dA, dB, dC, M, N, K)
    g = 2.0 * M * N * K / t / 1e9
    verdict = "PASS" if err < TOL else "FAIL"
    print(f"{'k6_vectorize':14s} {M:>5d} {N:>5d} {K:>5d} {err:>12.4f} {t*1000:>8.3f} {g:>9.1f}  [{verdict}]")


def main():
    np.random.seed(0)
    k6 = load_kernel()

    print(f"{'kernel':14s} {'M':>5} {'N':>5} {'K':>5} {'max abs err':>12} {'ms':>8} {'GFLOPs':>9}")
    print("-" * 72)
    for (M, N, K) in SIZES:
        run_one(k6, M, N, K)
    print()
    print("K6 is the stretch goal (optional). M/N/K must be multiples of 4.")


if __name__ == "__main__":
    main()
