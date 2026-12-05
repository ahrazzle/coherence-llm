"""End-to-end grounding: Qwen3-0.6B on MPS, patch MLP with rung-1 sparse path.

Confirms (a) identical logits at tau=0, (b) measured decode t/s dense vs sparse
at the exact-82%-sparsity threshold. Run: python -m clr_runtime.sparse_mlp.e2e_qwen
"""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .patch import patch_qwen3_mlp

MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "The theory of coherence lattices predicts that"
NEW_TOKENS = 64


def measure_gate_sparsity(model, tok, device):
    """Empirical per-token 82%-style threshold: collect silu(gate) magnitudes
    over the prompt, return the global tau at the 0.82 quantile."""
    import torch.nn.functional as F
    mags = []
    hooks = []
    def hk(m, i, o):
        mags.append(F.silu(o).abs().detach().flatten().float().cpu())
    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen3MLP":
            hooks.append(mod.gate_proj.register_forward_hook(hk))
    ids = tok(PROMPT, return_tensors="pt").to(device)
    with torch.no_grad():
        model(**ids)
    for h in hooks:
        h.remove()
    allm = torch.cat(mags)
    return float(torch.quantile(allm, 0.82))


def decode_tps(model, tok, device):
    ids = tok(PROMPT, return_tensors="pt").to(device)
    torch.mps.synchronize() if device == "mps" else None
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=NEW_TOKENS, do_sample=False,
                             use_cache=True)
    torch.mps.synchronize() if device == "mps" else None
    dt = time.perf_counter() - t0
    n = out.shape[1] - ids["input_ids"].shape[1]
    return n / dt, out


def run():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(device).eval()

    # reference dense logits
    ids = tok(PROMPT, return_tensors="pt").to(device)
    with torch.no_grad():
        ref = model(**ids).logits.float().cpu()

    # measure the empirical 82% gate threshold BEFORE patching (the patched
    # forward bypasses the gate_proj module so its forward hook never fires)
    tau82 = measure_gate_sparsity(model, tok, device)
    print(f"empirical 82%-quantile tau = {tau82:.4f}")

    cfg = patch_qwen3_mlp(model, tau=0.0)
    print(f"patched {cfg.n_patched} Qwen3MLP modules")

    # tau=0 identical-logits check
    with torch.no_grad():
        got = model(**ids).logits.float().cpu()
    maxerr = (got - ref).abs().max().item()
    print(f"tau=0 logits maxerr vs dense = {maxerr:.3e}  "
          f"argmax-match={(got.argmax(-1)==ref.argmax(-1)).float().mean().item():.4f}")

    # decode t/s: dense (enabled=False), sparse tau=0, sparse tau=82%
    cfg.enabled = False
    tps_dense, _ = decode_tps(model, tok, device)
    cfg.enabled = True; cfg.tau = 0.0
    tps_s0, _ = decode_tps(model, tok, device)
    cfg.tau = tau82
    tps_s82, out82 = decode_tps(model, tok, device)

    print(f"\ndecode t/s ({NEW_TOKENS} tokens, greedy):")
    print(f"  dense           : {tps_dense:6.2f} t/s")
    print(f"  sparse tau=0     : {tps_s0:6.2f} t/s  ({tps_s0/tps_dense:.2f}x)")
    print(f"  sparse tau=82%   : {tps_s82:6.2f} t/s  ({tps_s82/tps_dense:.2f}x)")
    print("\ntau=82% sample:", repr(tok.decode(out82[0], skip_special_tokens=True)[:200]))


if __name__ == "__main__":
    run()
