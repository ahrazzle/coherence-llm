# Variance Is Not Information — SpectralQuant Follow-up (2026-04-07)

## Source
Dynamis Labs follow-up to SpectralQuant: "Variance is Not Information: The Shaped Cache Experiment"
https://github.com/Dynamis-Labs/spectralquant

## Key Findings

### 1-Bit Keys (SOLVED)
After spectral rotation, keys need only 1 bit (the sign). Key cosine similarity locked at 0.901 regardless of bit width (1, 2, 3, or 4 bits). The spectral rotation concentrates key signal so completely that sign quantization captures it.

**Impact on CLR**: Change our KV bit allocation from K=3-4b, V=3-4b to K=1b, V=5-6b. Same total bits, much better quality (V is the bottleneck).

### Truncation Fails (Confirmed)
Shaped cache at m=4, p=32 (the theoretically predicted operating point) gives cosine sim 0.14-0.21 = effectively random. Even at m=32, p=128 (barely any truncation), only 0.83.

**Why**: "Variance is not information." The 124 noise dimensions collectively outvote the 4 signal dimensions in the dot product. Softmax amplifies small differences into large attention weight changes.

**Impact on CLR**: Validates our finding that noise frequencies matter for RoPE extension (NIAH failure). The noise collectively encodes information even though individual variance is tiny.

### Multi-Regime Quantization
4-regime (signal=4b, mid=3b, tail=2b, noise=1b) Pareto-dominates uniform and our 2-regime allocation. Best result: 0.828 cosine at 7.2x compression (20% more than SpectralQuant).

**Impact on CLR**: Upgrade our spectral KV from 2-regime to 4-regime allocation.

### Value Compression is the Frontier
- Key compression: SOLVED (1 bit after rotation)
- Value compression: d_eff ≈ 45-55, flat eigenvalue spectrum, resists compression below 4 bits
- Research frontier: vector quantization, residual quantization, learned codebooks for values

## Connection to Our BKT Framework

The "ballot box vs wealth" analogy maps exactly to BKT physics:
- Variance concentration = BKT order parameter R₀ (how concentrated on S^(d-1))
- Information in dot product = collective voting (all dimensions contribute)
- Softmax = BKT criticality (amplifies small differences into phase transitions)

The noise dimensions are in the DISORDERED phase (small individual contribution) but collectively they determine the attention pattern. This is why:
1. Our spectral RoPE freezing of noise frequencies failed NIAH (noise frequencies collectively encode position)
2. Our dead head zeroing failed self-speculative (dead heads collectively shape attention routing)
3. Truncation to d_eff fails (noise dimensions collectively outvote signal)

The physics lesson: BKT identifies the ORDER PARAMETER (signal concentration), but the PARTITION FUNCTION (total free energy) depends on ALL degrees of freedom, including the disordered ones.

## Concrete Pipeline Changes

1. **KV bit allocation**: K=1b (sign only after rotation), V=5b (freed budget from K reduction)
2. **Multi-regime**: 4 regimes based on eigenvalue magnitude, not 2
3. **Never truncate dimensions**: Always keep all dims, even at 1 bit
4. **Value-focused research**: Better codebooks for V dimensions, not more K compression

## Attribution
Dynamis Labs, 2026. Must cite in our paper alongside the original SpectralQuant.
