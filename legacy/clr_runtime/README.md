# `clr-runtime`

Python reference modules for:
- **Pure-Physics `FoldCoreArchive` (`foldcore_archive/`, Protocol 5 / Organ 12 `ARCHIVE` `v0.2.2`):** zero-neural-network, zero-PyTorch, zero-`argmax` cold episodic archive for `project-89/living-mind` (NumPy + stdlib only; Dual-Family audited across `Exp 33` and `Exp 33B`). See [`../docs/foldcore_archive/ORGAN12_FOLDCORE_ARCHIVE_HANDOFF_V022_2026-12-02.md`](../docs/foldcore_archive/ORGAN12_FOLDCORE_ARCHIVE_HANDOFF_V022_2026-12-02.md).
- **Reversible Fold-KV virtual memory (`fold_kv/`)**, persistent cross-session cache (`living_cache/`), sparse MLP helpers (`sparse_mlp/`), and HuggingFace inference hooks (`clr_runtime/`).

> **Looking for the C++/Metal GGUF runtime?** Local GGUF inference lives in the separate fork repository **`project-89/llama.cpp-fold`** (keeping this repo focused on audited Python reference implementations and native Rust kernels in `../clr_runtime_rs/`).

## Install & Test

```bash
# Full install (includes PyTorch/Transformers for transformer hooks & fold_kv):
pip install -e .
pytest living_cache/tests fold_kv/tests foldcore_archive/tests

# Pure-NumPy install for project-89/living-mind (zero PyTorch/ML dependencies):
pip install --no-deps -e .
python -B foldcore_archive/tests/test_foldcore_archive_protocol5.py
python -B -O foldcore_archive/tests/test_foldcore_archive_protocol5.py
python -B foldcore_archive/tests/test_foldcore_archive_v020_gate3.py
python -B -O foldcore_archive/tests/test_foldcore_archive_v020_gate3.py
```
