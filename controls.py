"""Validation-only controls, including an independent interleaved checkpoint evaluation."""
import json
import torch
import torch.nn.functional as F
from inference import ARMS, T, asset, check, forward, load, tokenize


def original(ids):
    raw = torch.frombuffer(bytearray(asset("stories15M.bin")[28:]), dtype=torch.float32)
    i = 0

    def get(size):
        nonlocal i
        t = raw[i:i+6*size*288].view(6, size, 288)
        i += t.numel()
        return t

    table = raw[:32000*288].view(32000, 288)
    i += table.numel()
    norms = get(1)
    q, k, v, out = (get(288) for _ in range(4))
    ff = get(1)
    gate, down, up = (get(768) for _ in range(3))
    last = raw[i:i+288]
    freq = torch.polar(torch.ones(len(ids), 24), torch.outer(torch.arange(len(ids)),
                      10000.0 ** (-torch.arange(24) / 24)))

    def norm(x, w):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w

    def rotate(y):
        z = torch.view_as_complex(y.reshape(-1, 6, 24, 2))
        return torch.view_as_real(z * freq[:, None, :]).flatten(2).transpose(0, 1)

    x = table[torch.tensor(ids)]
    for l in range(6):
        h = norm(x, norms[l])
        a = F.scaled_dot_product_attention(rotate(F.linear(h, q[l])), rotate(F.linear(h, k[l])),
                F.linear(h, v[l]).view(-1, 6, 48).transpose(0, 1), is_causal=True)
        x = x + F.linear(a.transpose(0, 1).reshape(-1, 288), out[l])
        h = norm(x, ff[l])
        x = x + F.linear(F.silu(F.linear(h, gate[l])) * F.linear(h, up[l]), down[l].reshape(288, 768))
    return F.linear(norm(x, last), table)


@torch.inference_mode()
def controls():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, freq = load()
    ids = tokenize("ptb.valid.txt")[:T].copy()
    ids[0] = 1
    ref = original(ids[:256])
    metrics = {}
    results = {}
    for arm in ARMS:
        y = forward(model, freq, ids, arm, logits=True)
        results[arm] = y
        if arm in ("unfurled", "rope"):
            native = forward(model, freq, ids, arm, native=True)
            metrics[arm+"_native_max"] = (native-y).abs().max().item()
        if arm == "unfurled":
            metrics["checkpoint_max"] = (ref-y[:256]).abs().max().item()
    for arm in reversed(ARMS):
        y = forward(model, freq, ids, arm, logits=True)
        check(torch.equal(y, results[arm]), "order dependence")
        changed = ids.copy()
        changed[370:] = 7
        alt = forward(model, freq, changed, arm, logits=True)
        check(torch.equal(alt[:370], y[:370]), "future leakage")
    for dense, folded in (("unfurled", "fold"), ("rope", "combined")):
        check(torch.equal(results[dense][:160], results[folded][:160]), "early divergence")
        check(not torch.equal(results[dense][256:], results[folded][256:]), "inactive fold")
    check(not torch.equal(results["unfurled"], results["rope"]), "inactive interpolation")
    check(max(metrics.values()) < 2e-4, "stock or independent logit mismatch")
    print(json.dumps(dict(errors=metrics, reverse_order=True, causal=True, active=True),sort_keys=True))


if __name__ == "__main__":
    controls()
