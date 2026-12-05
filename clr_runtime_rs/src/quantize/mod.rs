//! Quantization kernels for CLR-optimized transformer inference.
//!
//! The coherence lattice framework identifies which weights and activations
//! carry high CLR eligibility (above the BKT phase-transition threshold) and
//! which sit in the disordered phase where aggressive quantization is safe.
//! This module provides the low-level formats that exploit that partition:
//!
//! - **RHT** (in `tq3`) -- Randomized Hadamard Transform + Lloyd-Max codebook
//!   weight quantization at 3 or 4 bits per weight.  This is the correct
//!   approach matching TurboQuant/QuIP#: sign flips + WHT decorrelate the
//!   weight block, then a Lloyd-Max codebook for N(0, sigma) quantizes each
//!   rotated coordinate.  Replaces the old ternary and naive Q4 formats.
//! - **RR-KV** -- random-rotation KV-cache compression that decorrelates
//!   channels before scalar quantization, exploiting the fact that K/V
//!   coherence is dominated by a low-rank subspace.
//! - **Gate-Negative** -- fused gate-negative activation quantization for MLP
//!   layers, reducing precision on the ~80% of gated values below zero (which
//!   SiLU maps to near-zero output anyway).

pub mod codebook_sidecar;
pub mod gate_neg;
pub mod gpu_dequant;
pub mod lloyd_max;
pub mod metal_quantized_matmul;
pub mod rr_kv;
pub mod tq3;
