//! Native BF16 runtime for Apple Silicon Metal.
//!
//! Candle doesn't support BF16 on Metal — it only offers F16 (which overflows
//! for Gemma 4's 50.5× embedding scale) or F32 (which doubles memory bandwidth).
//!
//! This module provides a custom BF16 compute pipeline using Metal shaders:
//!   - Store weights as BF16 (same memory footprint as F16)
//!   - Compute matmuls with BF16 inputs, F32 accumulation, BF16 output
//!   - RMSNorm/Softmax in F32 for numerical stability
//!
//! Architecture:
//!   - `Bf16Tensor`: thin wrapper over Metal buffer + shape
//!   - `Bf16Kernels`: compiled Metal pipeline states
//!   - Integration with Transformer via `Bf16Linear` (replaces RuntimeLinear)

pub mod kernels;
pub mod linear;
pub mod tensor;
pub mod transformer;
