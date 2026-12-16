"""Frozen local checkpoints, per-layer cache conventions, and run locks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import DynamicCache, LlamaForCausalLM
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.portable import PortableVault
from worlds import COMMON, GATES, ROOMS, WORDS, MODELS, check, dump, sha, name_tokens

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)
tok = Tokenizer.from_file(str(MODELS/"135/tokenizer.json"))
LAYERS = [round(i*31/29) for i in range(30)]
VOCAB = WORDS+ROOMS+GATES
PREFIX = tok.encode(COMMON).ids
D = 64


def load_model(size):
    for row in Path("bridge/MODELS.sha256").read_text().splitlines():
        digest, filename = row.split()
        if filename.startswith(str(size)+"/") or filename == "135/tokenizer.json":
            with (MODELS/filename).open("rb") as f:
                check(hashlib.file_digest(f, "sha256").hexdigest() == digest, filename)
    return LlamaForCausalLM.from_pretrained(MODELS/str(size), local_files_only=True,
        use_safetensors=True, dtype=torch.float32, attn_implementation="eager").eval().requires_grad_(False)


def ids(texts):
    return torch.tensor([tok.encode(s).ids for s in texts])


def lock():
    git = lambda *args: subprocess.check_output(["git", *args])
    check(not git("status","--porcelain").strip(), "dirty source")
    return dict(commit=git("rev-parse","HEAD").decode().strip(),
                pre_run_bundle_sha256=sha(git("archive","HEAD","bridge")))


def write(path, obj):
    data = (dump(obj)+"\n").encode()
    with path.open("xb") as f:
        f.write(data)
    path.with_suffix(path.suffix+".sha256").write_text(sha(data)+"  "+path.name+"\n")


def read(path):
    data = path.read_bytes()
    check(sha(data)==path.with_suffix(path.suffix+".sha256").read_text().split()[0], "digest")
    return json.loads(data)


def rows(x):
    return x.transpose(1,2).reshape(len(x), x.shape[2], -1)


def extract(model, text, indices):
    cache = model.model(ids(text), use_cache=True).cache
    freq = model.model.rotary_emb.inv_freq
    phases = rope_cos_sin(freq, torch.arange(cache.layers[0].keys.shape[2]))
    data = []
    for i in indices:
        layer = cache.layers[i]
        k = invert_rope(layer.keys, *phases)
        data.append(torch.cat((rows(k),rows(layer.values)), -1))
    return torch.stack(data,1)  # batch, layer, position, joint K/V features


def cache_from(content, freq):
    n, layers, length, width = content.shape
    check(layers==30 and width==384, "target shape")
    k,v = content.reshape(n,layers,length,2,3,D).permute(3,1,0,4,2,5)
    rotated = apply_rope(k, *rope_cos_sin(freq, torch.arange(length)))
    return DynamicCache(ddp_cache_data=list(zip(rotated,v)))


def repeat(cache, count):
    return DynamicCache(ddp_cache_data=[(l.keys.repeat_interleave(count,0),
        l.values.repeat_interleave(count,0)) for l in cache.layers])


def lexical(model):
    layer = model.model.layers[0]
    x = model.model.embed_tokens(torch.tensor(name_tokens(tok,VOCAB)))
    h = layer.input_layernorm(x)
    return torch.cat((layer.self_attn.k_proj(h),layer.self_attn.v_proj(h)),1).numpy()


def calibration(model, size, data, path):
    parts = []
    for j in range(0,len(data),4):
        parts.append(extract(model,[COMMON+w["body"] for w in data[j:j+4]],
                             LAYERS if size==360 else range(30))[:,:,len(PREFIX):])
    np.savez(path, rows=torch.cat(parts).numpy(), vocab=lexical(model))


def write_vault(path, matrix):
    bank = PortableVault("SmolLM2-360M-Instruct","pre_rotary_kv",1,
                         dict(enumerate(matrix)), metadata={"layers_in_source":LAYERS})
    bank.save(path)
    return bank.sha256


def load_vault(path, digest):
    v = PortableVault.load(path)
    check(v.verify_integrity() and v.sha256==digest, "archive identity")
    return np.stack([v.layer_arrays[i] for i in range(30)])
