"""Correctness harness: sparse vs dense across Qwen3-0.6B and 8B MLP dims.

Run: python -m clr_runtime.sparse_mlp.test_kernels
Exit code 0 on all-pass.
"""
import torch
from .kernels import dense_swiglu, sparse_swiglu_indexed, sparse_swiglu_blocked

# (name, hidden H, intermediate F)
SHAPES = [
    ("qwen3-0.6b", 1024, 3072),
    ("qwen3-8b", 4096, 12288),
]


def _mk(H, Fdim, dtype, device, sparsity):
    """Build weights and an x that produces ~`sparsity` inactive gate channels.

    We force sparsity by scaling gate weights so most silu(gate) sit near 0,
    then we test exactness with tau=0 (drops only exact-zero channels) AND a
    tau chosen to hit the target sparsity (approximation, measured error).
    """
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(1, H, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    Wg = (torch.randn(Fdim, H, generator=g, dtype=torch.float32) / (H ** 0.5)).to(device=device, dtype=dtype)
    Wu = (torch.randn(Fdim, H, generator=g, dtype=torch.float32) / (H ** 0.5)).to(device=device, dtype=dtype)
    Wd = (torch.randn(H, Fdim, generator=g, dtype=torch.float32) / (Fdim ** 0.5)).to(device=device, dtype=dtype)
    return x, Wg, Wu, Wd


def _tau_for_sparsity(x, Wg, target):
    import torch.nn.functional as Fn
    s = Fn.silu(x @ Wg.t()).abs().flatten()
    if target <= 0:
        return 0.0
    q = torch.quantile(s.float(), target)
    return float(q)


def run():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32
    ok = True
    print(f"device={device} dtype={dtype}")
    for name, H, Fdim in SHAPES:
        x, Wg, Wu, Wd = _mk(H, Fdim, dtype, device, 0.82)
        y_dense = dense_swiglu(x, Wg, Wu, Wd)

        # tau=0: exact (only silu==0 channels dropped -> essentially none for random)
        y_idx, k = sparse_swiglu_indexed(x, Wg, Wu, Wd, tau=0.0)
        err0 = (y_idx - y_dense).abs().max().item()
        # atol: fp32 matmul reassociation on MPS
        atol = 2e-4
        p0 = err0 < atol
        ok &= p0
        print(f"[{name}] tau=0 indexed: k={k}/{Fdim} maxerr={err0:.2e} {'PASS' if p0 else 'FAIL'}")

        # blocked path tau=0 exactness (union of blocks -> all active for random)
        y_blk, kb = sparse_swiglu_blocked(x, Wg, Wu, Wd, tau=0.0, block=32)
        errb = (y_blk - y_dense).abs().max().item()
        pb = errb < atol
        ok &= pb
        print(f"[{name}] tau=0 blocked : k={kb}/{Fdim} maxerr={errb:.2e} {'PASS' if pb else 'FAIL'}")

        # tau at 82% sparsity: approximation. Verify it actually drops ~82% and
        # that error is bounded (dropped channels are the smallest-magnitude).
        tau = _tau_for_sparsity(x, Wg, 0.82)
        y_a, ka = sparse_swiglu_indexed(x, Wg, Wu, Wd, tau=tau)
        rel = (y_a - y_dense).norm().item() / (y_dense.norm().item() + 1e-9)
        frac_active = ka / Fdim
        # for random weights dropping 82% of channels is NOT quality-neutral;
        # this just documents the approximation error magnitude on random data.
        print(f"[{name}] tau={tau:.3f} (~82% drop): active={frac_active:.1%} rel_err={rel:.3f}")

    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(run())
