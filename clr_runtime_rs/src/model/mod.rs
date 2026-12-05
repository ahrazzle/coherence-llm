//! Transformer model components for CLR-optimized inference.
//!
//! Implements a multi-architecture decoder-only transformer with inline CLR
//! compression hooks: RR KV-cache quantization in attention and gate-negative
//! quantization in the gated MLP.
//!
//! Supported architectures:
//!   - LLaMA / SmolLM2 (separate Q/K/V, RoPE, RMSNorm, SiLU MLP)
//!   - Qwen2 / Qwen3 (same as LLaMA layout)
//!   - Qwen3.5 hybrid (self-attention + Mamba2 linear attention, per layer_types)
//!   - Qwen2-MoE (expert routing + gated experts)
//!   - Phi-3 (same as LLaMA layout)
//!   - Mistral (same as LLaMA layout)
//!   - GPT-2 (LayerNorm, learned positions, Conv1D, dense MLP, biases)

pub mod attention;
pub mod candle_backend;
pub mod layer;
pub mod linear_attention;
#[cfg(feature = "metal")]
pub mod linear_attention_metal;
pub mod mlp;
#[cfg(feature = "metal")]
pub mod packed_i8_metal;
#[cfg(feature = "metal")]
pub mod packed_kv_metal;
pub mod runtime_linear;
pub mod transformer;

pub use attention::{Attention, LayerNorm, NormLayer, RmsNorm};
pub use layer::{AttentionType, DecoderLayer};
pub use linear_attention::LinearAttention;
pub use mlp::Mlp;
pub use runtime_linear::RuntimeLinear;
pub use transformer::Transformer;
