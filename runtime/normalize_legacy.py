"""Make new GGUFs for two known SmolLM2 exports. Never patch the source."""
from hashlib import sha256
from pathlib import Path
from sys import argv

import gguf
import numpy as np


WIDTH = {
    "bc2f920054f531918cf0899e9a7860a4df75b1873210d91902510fc6a0f85fed": 89,
    "ce4e0bb3a28e03f76a727be4f4c434215cc3ff99488a10612090078e8b01b400": 90,
}


def normalize(source, out):
    digest = sha256(source.read_bytes()).hexdigest()
    if digest not in WIDTH:
        raise ValueError("unknown export, cannot infer the intended rotary layout")
    width = WIDTH[digest]
    r = gguf.GGUFReader(source)
    tensors = {t.name: t.data for t in r.tensors}
    for i in range(32):
        for name, shape in (("q", (960, width)), ("k", (320, width)),
                            ("v", (320, width)), ("output", (width, 960))):
            if tensors[f"blk.{i}.attn_{name}.weight"].shape != shape:
                raise ValueError(f"layout mismatch on layer {i} {name}")
    # Reserve a fresh destination. An interrupted attempt remains available.
    out.touch(exist_ok=False)
    w = gguf.GGUFWriter(out, "llama")
    original_head = {"llama.attention.key_length", "llama.attention.value_length",
                     "llama.rope.dimension_count"}
    for name, field in r.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        value = 64 if name in original_head else field.contents()
        subtype = field.types[1] if len(field.types) > 1 else None
        w.add_key_value(name, value, field.types[0], sub_type=subtype)
    promoted = 0
    for name, data in tensors.items():
        if name.endswith("norm.weight") and data.dtype == np.float16:
            data = data.astype(np.float32)
            promoted += 1
        w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    verify = gguf.GGUFReader(out)
    if len(verify.tensors) != len(tensors) or any(
        not np.array_equal(t.data, tensors[t.name]) for t in verify.tensors
    ):
        raise RuntimeError("tensor values changed")
    print(f"width={width} norms_promoted={promoted} exact_tensors={len(tensors)} "
          f"sha256={sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    if len(argv) != 3:
        raise SystemExit("usage: normalize_legacy.py SOURCE.gguf NEW.gguf")
    normalize(*map(Path, argv[1:]))
