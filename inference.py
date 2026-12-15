"""Read the original llama2.c float checkpoint and evaluate the pinned M7+M8 path."""
import hashlib
import math
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from coherence_llm.memory import FoldKVConfig, FoldKVCache, attach_fold_memory

ASSETS = Path(".local")
SHA = {"stories15M.bin": "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a",
       "tokenizer.bin": "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361",
       "ptb.valid.txt": "c9fe6985fe0d4ccb578183407d7668fc6066c20700cb4cf87d8ff1cc34df1bf2",
       "ptb.test.txt": "dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0"}
ARMS = {"unfurled": (False, 1), "fold": (True, 1), "rope": (False, 2), "combined": (True, 2)}
C, T, STEP = 256, 512, 32


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def asset(name):
    data = (ASSETS / name).read_bytes()
    check(sha(data) == SHA[name], "asset mismatch " + name)
    return data


def tokenize(name):
    """Llama byte vocabulary + score-priority merges. Never cross a PTB line."""
    raw, offset = asset("tokenizer.bin"), 4
    vocab, scores, strings = {}, [], []
    for i in range(32000):
        score, size = struct.unpack_from("<fi", raw, offset)
        offset += 8
        piece = raw[offset:offset + size]
        strings.append(piece)
        scores.append(score)
        vocab[piece] = i
        offset += size
    check(offset == len(raw), "vocabulary length")
    tokens = []
    for line in asset(name).splitlines():
        # Preprocessed ASCII newswire. Keep corpus placeholders as literal text.
        line = b" " + line.strip()
        check(line.isascii(), "non-ASCII input")
        ids = [vocab[bytes([ch])] for ch in line]
        pairs = [vocab.get(strings[a] + strings[b]) for a, b in zip(ids, ids[1:])]
        while True:
            best = max((scores[t], -i) for i, t in enumerate(pairs) if t is not None) if any(pairs) else None
            if best is None:
                break
            j = -best[1]
            ids[j:j+2] = [pairs[j]]
            pairs.pop(j)
            for i in (j-1, j):
                if 0 <= i < len(pairs):
                    pairs[i] = vocab.get(strings[ids[i]] + strings[ids[i+1]])
        tokens.extend(ids)
        tokens.append(2)
    return np.array(tokens, dtype="<i8")


def load():
    data = asset("stories15M.bin")
    header = struct.unpack_from("<7i", data)
    check(header == (288, 768, 6, 6, 6, 32000, C), "wrong model or training length")
    d, ff, layers, heads, _, vocab, length = header
    raw = torch.from_numpy(np.frombuffer(data, dtype="<f4", offset=28).copy())
    idx = 0

    def take(*shape):
        nonlocal idx
        size = math.prod(shape)
        x = raw[idx:idx+size].view(*shape)
        idx += size
        return x

    cfg = LlamaConfig(vocab_size=vocab, hidden_size=d, intermediate_size=ff, head_dim=d//heads,
                      num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
                      max_position_embeddings=length, rms_norm_eps=1e-5, tie_word_embeddings=True,
                      rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                      attn_implementation="eager")
    model = LlamaForCausalLM(cfg).eval().requires_grad_(False)
    weights = {"model.embed_tokens.weight": take(vocab, d)}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    for attr, shape in (("input_layernorm", (d,)), ("self_attn.q_proj", (d,d)),
                        ("self_attn.k_proj", (d,d)), ("self_attn.v_proj", (d,d)),
                        ("self_attn.o_proj", (d,d)), ("post_attention_layernorm", (d,)),
                        ("mlp.gate_proj", (ff,d)), ("mlp.down_proj", (d,ff)),
                        ("mlp.up_proj", (ff,d))):
        for i in range(layers):
            x = take(*shape)
            if attr in ("self_attn.q_proj", "self_attn.k_proj"):
                # llama2.c interleaves rotary pairs. HF uses two half-heads.
                x = x.view(heads, d//heads//2, 2, d).transpose(1, 2).reshape(d, d)
            weights[f"model.layers.{i}.{attr}.weight"] = x
    weights["model.norm.weight"] = take(d)
    model.load_state_dict(weights, strict=True)
    freq = model.model.rotary_emb.inv_freq.detach().clone()
    phase = torch.outer(torch.arange(C), freq)
    for expected in (phase.cos(), phase.sin()):
        check(float((expected - take(*expected.shape)).abs().max()) < 3e-5, "stored rotary phases")
    check(idx == raw.numel(), "unexpected weight count")
    return model, freq


def cache_for(freq, fold, scale):
    cfg = FoldKVConfig(sink_tokens=4, window_size=128 if fold else T, block_size=16, k_unfold=2,
                       cold_bits=3, kivi_group_size=16, radar_mode="ir_centroid_clean",
                       index_mode="flat", rebase_positions=False)
    cache = FoldKVCache(num_layers=6, head_dim=48, config=cfg, inv_freq=freq)
    # Derive the IR channels once from unscaled frequencies in all arms.
    # Scale Q, K and archived centroid phases together without selecting a different mask.
    cache.inv_freq.div_(scale)
    for layer in cache.layers:
        layer.inv_freq.div_(scale)
        check(torch.equal(layer.inv_freq, freq / scale), "frequency scaling")
        check(torch.equal(layer.ir_mask, cache.ir_mask), "IR channel mismatch")
    return cache


@torch.inference_mode()
def forward(model, freq, ids, arm, *, native=False, logits=False):
    fold, scale = ARMS[arm]
    model.model.rotary_emb.inv_freq.copy_(freq / scale)
    x = torch.tensor(ids[:T], dtype=torch.long)[None, :]
    if native:
        check(not fold, "native is dense")
        return model(x, use_cache=False).logits[0]
    cache = cache_for(freq, fold, scale)
    outputs, scanned, reads = [], [], 0
    with attach_fold_memory(model, cache=cache):
        for start in range(0, x.shape[1], STEP):
            stop = min(start + STEP, x.shape[1])
            pos = torch.arange(start, stop)[None, :]
            first = cache.layers[0]
            reads += min(first.num_archived_blocks, 2) * (stop-start) * 6 * 6
            scanned.append(first.get_hot_length() + min(first.num_archived_blocks, 2) * 16 + (stop-start))
            y = model(input_ids=x[:, start:stop], position_ids=pos,
                      cache=cache, use_cache=True).logits[0]
            outputs.append(y)
            for layer in cache.layers:
                check(layer.total_tokens == stop == layer.get_hot_length() + layer.archived_tokens,
                      "token conservation")
    output = torch.cat(outputs)
    check(bool(torch.isfinite(output).all()), "nonfinite logits")
    if logits:
        return output
    archived = [layer.num_archived_blocks for layer in cache.layers]
    check(all(b == (23 if fold else 0) for b in archived), "archive did not engage")
    check(len(output) == T and len(ids) == T + 1, "length")
    labels = torch.tensor(ids[1:], dtype=torch.long)
    loss = F.cross_entropy(output, labels, reduction="none")
    hits = output.argmax(dim=-1).eq(labels)
    # Count unique retained tensor storage including views, both key frames and radar.
    stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
              for t in (cache.inv_freq, cache.ir_mask)}
    for layer in cache.layers:
        arrays = [v for v in vars(layer).values() if isinstance(v, torch.Tensor)]
        arrays.extend(layer.radar_centroids_pre + layer.radar_centroids_lab)
        arrays.extend(t for b in layer.cold_blocks for t in vars(b).values() if isinstance(t, torch.Tensor))
        for t in arrays:
            storage = t.untyped_storage()
            stores[storage.data_ptr()] = storage.nbytes()
    return loss.tolist(), hits.int().tolist(), dict(blocks=archived, rows=scanned, reads=reads,
                                                   tensor_bytes=sum(stores.values()),
                                                   ir=sha(cache.ir_mask.numpy().tobytes()))
