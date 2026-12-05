# CLR Spectral Integration + Deployment Session (2026-04-07)

## Summary
Massive session: integrated SpectralQuant into CLR, deployed E4B to phone-size, CLR'd REAP 21B MoE, discovered MoE working memory, validated expert-reduction self-speculative, connected TriAttention to BKT framework.

## Key Results

### 1. SpectralQuant Integration (Dynamis Labs, 2026)
- **d_eff confirmed**: K ≈ 4/head_dim, V ≈ 50/head_dim across models
- **Data-driven codebooks essential**: Standard Gaussian codebooks with spectral rotation WORSE. Lloyd-Max codebooks calibrated from post-rotation distribution needed.
- **48% less KV degradation** on SmolLM2-135M vs random rotation
- **Novel contribution**: Integration with CLR per-layer anatomy allocation (two orthogonal axes of compression intelligence)

### 2. GGUF Converter Fixes
- Per-layer FFN detection moved outside hooks guard (channel pruning modifies weights directly)
- Optional `ffn_down_b` added to Gemma4 loader + graph (mean compensation biases)
- Pipeline runtime_hooks now includes dead heads + per-layer KV bits
- GGUF key formatting fix (`{arch}` → `gemma4`)

### 3. PLE Compression Discovery
- PLE (Per-Layer Embeddings) = 46% of E4B model (2.8B params for a 4B model!)
- **Incompressible via SVD** (power law α=0.255, need rank 3400 for 50% energy)
- **Highly compressible via quantization** (unit norm on S^255, direction = info)
- Q2 embeddings: 5.7 GB → 4.1 GB, quality preserved
- LiteRT gets to 2.5-3 GB likely via same aggressive embedding quantization

### 4. Spectral RoPE Extension (NOVEL)
- BKT-guided per-frequency extension factors from calibrated d_eff
- **2.4× less PPL degradation than YaRN** at 2× extension
- But: baking into GGUF hurts conversational quality at native context
- Correct approach: runtime flag like YaRN, not baked in
- **High-frequency bands carry signal** (band 48 dominates in full-attn) — contradicts YaRN assumption

### 5. REAP 21B CLR Pipeline
- Run on dual A100, all stages
- **CLR IMPROVED quality by 0.54%** (head prune -0.39, channels -0.11, wquant -0.05)
- mixmlp stage HURTS MoE (-0.80) — gate-neg quantization destroys routing. Must skip for MoE.
- Exported + quantized to Q4_K_M: 13 GB
- 42-51 t/s on M1 Max

### 6. MoE Working Memory Discovery
- REAP 21B uses only **2.2 GB working memory** despite 13 GB file
- Only 8/103 experts active → only 7.8% of expert weights are hot
- mmap + Apple Silicon unified memory = automatic expert paging
- **Transforms phone feasibility**: 13 GB file runs on 8 GB phone

### 7. TriAttention Connection (Mao et al., 2025)
- Their Mean Resultant Length R = our BKT order parameter R₀
- Their trigonometric series = our spectral RoPE frequency bands
- **Gemma 4 has LOW Q/K concentration** (R=0.666) due to QK-norm
- QK-norm keeps system near BKT transition (by design), prevents concentration
- Trig self-speculative doesn't work on Gemma 4 (need R > 0.95)
- Would work on Qwen3, Llama3 (no QK-norm)

### 8. Expert Reduction Self-Speculative
- 4 experts vs 8: correct answer (56 for 7×8), clean reasoning
- 2 experts: hallucinated (128), self-corrected — too few
- **95% acceptance rate** (short), **79%** (longer) with 4-expert draft
- Dual-model overhead kills speedup on Apple Silicon unified memory (48→30 t/s)
- Single-context switching needed for unified memory (ggml-level change)
- **Validated concept**: expert reduction is the right self-spec for MoE

### 9. NIAH at Extended Context
- Full CLR spectral pipeline: **found needle at 200K tokens** (1.5× beyond 131K training)
- YaRN also found it at 200K
- Spectral RoPE alone (without spectral KV) failed at 200K
- **Spectral KV rotation helps NIAH** — concentrating signal dimensions helps long-range retrieval

## Paper Mapping

### Main CLR Paper (pruning threshold + compression pipeline)
- Add: SpectralQuant integration as per-dimension compression axis
- Add: d_eff as BKT order parameter (independent validation by SpectralQuant + TriAttention)
- Add: PLE compression for phone deployment
- Add: REAP 21B results (CLR improves quality)
- Add: Expert reduction self-speculative validation (95% acceptance)
- Add: 2.2 GB MoE working memory finding
- Citation: SpectralQuant (Dynamis Labs, 2026), TriAttention (Mao et al., 2025), REAP (Cerebras, ICLR 2026)

### Spectral RoPE Paper (potential standalone)
- BKT-guided per-frequency extension from d_eff
- 2.4× less degradation than YaRN
- High-frequency bands carry signal (contradicts NTK/YaRN assumptions)
- Gemma 4 SWA architecture: only 5/42 layers need extension
- NIAH validation at extended context
- Connection to TriAttention's trigonometric series

### MoE Self-Speculative (section in main paper or short paper)
- Expert reduction from 8→4: 95% acceptance rate
- 4B active params achieve 26B quality
- Single-context implementation needed for unified memory
- Working memory 2.2 GB for 13 GB model

## Deployment Summary

| Model | Size | Working Mem | Speed (M1 Max) | Phone? |
|-------|------|-------------|-----------------|--------|
| CLR E4B Q4+emb2 | 4.1 GB | ~4 GB | 54 t/s | 8 GB ✓ |
| CLR E4B BEST Q4+emb4 | 4.8 GB | ~4.8 GB | 48 t/s | 8 GB tight |
| CLR REAP 21B Q4 | 13 GB | ~2.2 GB | 42-51 t/s | 8 GB ✓ (MoE!) |
| Stock REAP 21B Q4 | 13 GB | ~2.2 GB | 43-46 t/s | 8 GB ✓ |

## What's Next
- [ ] 31B CLR pipeline on A100
- [ ] Proper Q3 REAP from BF16 (not requantized)
- [ ] TriAttention KV pruning integration
- [ ] Single-context self-speculative for unified memory
- [ ] Phone deployment testing (LiteRT/MLC export)
- [ ] Paper writing: CLR main paper, spectral RoPE paper
