# `clr-optimize`

Paired dynamical anatomy, KV-cache geometry, and quantization toolkit for pretrained Transformers (part of [`project-89/coherence-compression`](../README.md)).

## Scope & Evidence Standard
See [`../LOHE_COMPRESSION_SOURCE_OF_TRUTH.md`](../LOHE_COMPRESSION_SOURCE_OF_TRUTH.md) and [`../audits/`](../audits/) for the audited status of each mechanism across `Gates 1–18`:
- **Certified mechanisms:** Relative residual kick `||w_h||/||x||` anatomy (`Gates 2, 7`, `AUC = 0.75–0.90`), static mean-bias folding (`2.3–18.5×` better than zero-ablation at `k=64`), post-quantization IR / latent centroid radar (`M8`, `Gates 16A/17A`), 100%-compressed streaming virtual memory (`M7+M8`), 64K window-anchored content-frame re-basing (`Gate 17D`), and cross-model Platonic representation alignment (`Gate 18`).
- **Explicitly scoped / retracted mechanisms:** Static calibration-ranked expert/MLP pruning (`Gates 16B/17B`) specializes to calibration domains at the expense of OOD tasks (Code/ARC) and is **not** recommended as an unconditional quality improvement; lossy-only KV compression fails knife-edge factual recovery (`../papers/knife_edge/`), motivating exact-shadow reversible unfold.

## Install & Test

```bash
pip install -e .
pytest tests
```
