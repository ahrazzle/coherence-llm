"""Honest M1 microbenchmark: dense vs sparse SwiGLU at fixed sparsity levels.

Measures per-MLP-call wall time for batch-1 decode across Qwen3-0.6B/8B dims,
at sparsity in {0, 50, 82, 90}%. Reports the crossover where index_select
overhead makes sparse LOSE to dense. No spin.

Run: python -m clr_runtime.sparse_mlp.bench
"""
import time
import torch
import torch.nn.functional as F
from .kernels import dense_swiglu, sparse_swiglu_indexed, sparse_swiglu_blocked

SHAPES = [("qwen3-0.6b", 1024, 3072), ("qwen3-8b", 4096, 12288)]
SPARSITIES = [0.0, 0.50, 0.82, 0.90]
ITERS = 200
WARMUP = 30


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def timeit(fn, dev):
    for _ in range(WARMUP):
        fn()
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        fn()
    sync(dev)
    return (time.perf_counter() - t0) / ITERS * 1e6  # microseconds/call


def tau_for(g, target):
    s = F.silu(g).abs().flatten().float()
    if target <= 0:
        return -1.0  # keep all
    return float(torch.quantile(s, target))


def run():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32
    print(f"device={dev} dtype={dtype} iters={ITERS}\n")
    gen = torch.Generator(device="cpu").manual_seed(0)
    rows = []
    for name, H, Fdim in SHAPES:
        x = torch.randn(1, H, generator=gen, dtype=torch.float32).to(dev, dtype)
        Wg = (torch.randn(Fdim, H, generator=gen) / H**0.5).to(dev, dtype)
        Wu = (torch.randn(Fdim, H, generator=gen) / H**0.5).to(dev, dtype)
        Wd = (torch.randn(H, Fdim, generator=gen) / Fdim**0.5).to(dev, dtype)
        g = x @ Wg.t()

        t_dense = timeit(lambda: dense_swiglu(x, Wg, Wu, Wd), dev)
        print(f"== {name} (H={H} F={Fdim}) ==  dense={t_dense:8.1f} us")
        for sp in SPARSITIES:
            tau = tau_for(g, sp)
            # precompute g so we measure the up/down savings, not gate (gate is
            # always dense in rung-1 anyway). Pass g_precomputed to be fair:
            # BOTH dense and sparse pay gate; we isolate the up/down delta by
            # timing the full call for both. Here sparse pays gate again.
            yi, ki = sparse_swiglu_indexed(x, Wg, Wu, Wd, tau=tau)
            yb, kb = sparse_swiglu_blocked(x, Wg, Wu, Wd, tau=tau, block=32)
            t_idx = timeit(lambda: sparse_swiglu_indexed(x, Wg, Wu, Wd, tau=tau), dev)
            t_blk = timeit(lambda: sparse_swiglu_blocked(x, Wg, Wu, Wd, tau=tau, block=32), dev)
            print(f"   sp={sp:4.0%} active_idx={ki/Fdim:5.1%} active_blk={kb/Fdim:5.1%} "
                  f"| idx={t_idx:8.1f}us ({t_dense/t_idx:4.2f}x) "
                  f"blk={t_blk:8.1f}us ({t_dense/t_blk:4.2f}x)")
            rows.append((name, sp, t_dense, t_idx, t_blk, ki/Fdim, kb/Fdim))
        print()
    return rows


if __name__ == "__main__":
    run()
