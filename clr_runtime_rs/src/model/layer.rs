//! Decoder layer: pre-norm attention + MLP with residual connections.
//!
//! Supports both RMSNorm (LLaMA, Qwen, Phi, Mistral) and LayerNorm (GPT-2)
//! normalization, detected automatically from the model architecture.
//!
//! For Qwen3.5 hybrid models, layers may use either standard self-attention
//! or Mamba2-style linear attention (SSM), controlled by `AttentionType`.

use anyhow::Result;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use std::sync::Arc;

use super::attention::{
    load_layer_norm_packed, load_rms_norm_packed, Attention, LayerNorm, NormLayer, RmsNorm,
};
use super::linear_attention::LinearAttention;
use super::mlp::Mlp;
use crate::config::{Architecture, KvHookConfig, MlpHookConfig, ModelConfig};

/// Attention variant: standard self-attention or Mamba2 linear attention.
pub enum AttentionType {
    SelfAttention(Attention),
    LinearAttention(LinearAttention),
}

/// Single decoder layer with pre-norm architecture.
pub struct DecoderLayer {
    attn: AttentionType,
    mlp: Mlp,
    input_layernorm: NormLayer,
    post_attention_layernorm: NormLayer,
    // Per-Layer Embedding gate (Gemma 4 E4B/E2B)
    ple_gate: Option<super::runtime_linear::RuntimeLinear>,
    ple_proj: Option<super::runtime_linear::RuntimeLinear>,
    ple_norm: Option<NormLayer>,
    /// Layer scalar (Gemma 4: per-layer trainable scaling)
    layer_scalar: Option<candle_core::Tensor>,
}

impl DecoderLayer {
    /// Load a decoder layer from safetensors.
    pub fn load(
        vb: VarBuilder,
        cfg: &ModelConfig,
        layer_idx: usize,
        kv_config: Option<&KvHookConfig>,
        mlp_config: Option<&MlpHookConfig>,
        device: &candle_core::Device,
    ) -> Result<Self> {
        Self::load_with_rope(vb, cfg, layer_idx, kv_config, mlp_config, None, device)
    }

    /// Load a decoder layer, optionally sharing a pre-built RoPE cache.
    ///
    /// When `shared_rope` is `Some`, self-attention layers use the shared (cos, sin)
    /// cache instead of allocating their own. This saves ~256MB per self-attn layer
    /// for large max_position_embeddings values.
    pub fn load_with_rope(
        vb: VarBuilder,
        cfg: &ModelConfig,
        layer_idx: usize,
        kv_config: Option<&KvHookConfig>,
        mlp_config: Option<&MlpHookConfig>,
        shared_rope: Option<Arc<(Tensor, Tensor)>>,
        device: &candle_core::Device,
    ) -> Result<Self> {
        let arch = cfg.architecture();
        let gate_neg_bits = mlp_config.and_then(|m| m.gate_neg_bits).unwrap_or(16);
        let eps = cfg.norm_eps();

        // Determine attention type and load accordingly
        let attn = if cfg.is_self_attn_layer(layer_idx) {
            // Standard self-attention
            let attn_vb = match arch {
                Architecture::Gpt2 => vb.pp("attn"),
                _ => vb.pp("self_attn"),
            };
            let self_attn =
                Attention::load_with_rope(attn_vb, cfg, layer_idx, kv_config, shared_rope, device)?;
            AttentionType::SelfAttention(self_attn)
        } else {
            // Mamba2 linear attention (Qwen3.5 SSM layers)
            let la_vb = vb.pp("linear_attn");
            let linear_attn = LinearAttention::load(la_vb, cfg)?;
            AttentionType::LinearAttention(linear_attn)
        };

        // Load MLP (same for both attention types)
        let mlp_vb = vb.pp("mlp");
        let mlp = Mlp::load(mlp_vb, cfg, gate_neg_bits)?;

        // Load normalization layers
        let (input_layernorm, post_attention_layernorm) = match arch {
            Architecture::Gpt2 => {
                let ln_1 = LayerNorm::load(vb.pp("ln_1"), cfg.hidden_size, eps)?;
                let ln_2 = LayerNorm::load(vb.pp("ln_2"), cfg.hidden_size, eps)?;
                (NormLayer::Layer(ln_1), NormLayer::Layer(ln_2))
            }
            _ => {
                let ln_1 = RmsNorm::load(vb.pp("input_layernorm"), cfg.hidden_size, eps)?;
                let ln_2 = RmsNorm::load(vb.pp("post_attention_layernorm"), cfg.hidden_size, eps)?;
                (NormLayer::Rms(ln_1), NormLayer::Rms(ln_2))
            }
        };

        // PLE gate/proj/norm (Gemma 4 E4B — optional)
        let ple_gate = candle_nn::linear_no_bias(
            cfg.hidden_size,
            cfg.ple_dim(),
            vb.pp("per_layer_input_gate"),
        )
        .ok()
        .and_then(|l| super::runtime_linear::RuntimeLinear::from_linear(l).ok());
        let ple_proj = candle_nn::linear_no_bias(
            cfg.ple_dim(),
            cfg.hidden_size,
            vb.pp("per_layer_projection"),
        )
        .ok()
        .and_then(|l| super::runtime_linear::RuntimeLinear::from_linear(l).ok());
        let ple_norm = RmsNorm::load(vb.pp("post_per_layer_input_norm"), cfg.hidden_size, eps)
            .ok()
            .map(NormLayer::Rms);

        // Layer scalar (Gemma 4 — optional)
        let layer_scalar = vb
            .get(&[1], "layer_scalar")
            .ok()
            .or_else(|| vb.get(&[], "layer_scalar").ok());

        Ok(Self {
            attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            ple_gate,
            ple_proj,
            ple_norm,
            layer_scalar,
        })
    }

    pub fn load_packed<L, T>(
        prefix: &str,
        cfg: &ModelConfig,
        layer_idx: usize,
        kv_config: Option<&KvHookConfig>,
        mlp_config: Option<&MlpHookConfig>,
        shared_rope: Option<Arc<(Tensor, Tensor)>>,
        device: &candle_core::Device,
        load_linear: &L,
        load_tensor: &T,
    ) -> Result<Self>
    where
        L: Fn(&str, &[&str], usize, usize) -> Result<super::runtime_linear::RuntimeLinear>,
        T: Fn(&str) -> Result<Tensor>,
    {
        let arch = cfg.architecture();
        let gate_neg_bits = mlp_config.and_then(|m| m.gate_neg_bits).unwrap_or(16);
        let eps = cfg.norm_eps();

        let attn = if cfg.is_self_attn_layer(layer_idx) {
            let attn_prefix = match arch {
                Architecture::Gpt2 => format!("{prefix}.attn"),
                _ => format!("{prefix}.self_attn"),
            };
            let self_attn = Attention::load_packed(
                &attn_prefix,
                cfg,
                layer_idx,
                kv_config,
                shared_rope,
                device,
                load_linear,
                load_tensor,
            )?;
            AttentionType::SelfAttention(self_attn)
        } else {
            let la_prefix = format!("{prefix}.linear_attn");
            let linear_attn =
                LinearAttention::load_packed(&la_prefix, cfg, load_linear, load_tensor)?;
            AttentionType::LinearAttention(linear_attn)
        };

        let mlp = Mlp::load_packed(
            &format!("{prefix}.mlp"),
            cfg,
            gate_neg_bits,
            load_linear,
            load_tensor,
        )?;

        let (input_layernorm, post_attention_layernorm) = match arch {
            Architecture::Gpt2 => {
                let ln_1 = load_layer_norm_packed(&format!("{prefix}.ln_1"), eps, load_tensor)?;
                let ln_2 = load_layer_norm_packed(&format!("{prefix}.ln_2"), eps, load_tensor)?;
                (NormLayer::Layer(ln_1), NormLayer::Layer(ln_2))
            }
            _ => {
                let ln_1 =
                    load_rms_norm_packed(&format!("{prefix}.input_layernorm"), eps, load_tensor)?;
                let ln_2 = load_rms_norm_packed(
                    &format!("{prefix}.post_attention_layernorm"),
                    eps,
                    load_tensor,
                )?;
                (NormLayer::Rms(ln_1), NormLayer::Rms(ln_2))
            }
        };

        // PLE components (packed path — try loading, skip if not present)
        let ple_dim = cfg.ple_dim();
        let ple_gate = if ple_dim > 0 {
            load_linear(prefix, &["per_layer_input_gate"], cfg.hidden_size, ple_dim).ok()
        } else {
            None
        };
        let ple_proj = if ple_dim > 0 {
            load_linear(prefix, &["per_layer_projection"], ple_dim, cfg.hidden_size).ok()
        } else {
            None
        };
        let ple_norm = if ple_dim > 0 {
            load_rms_norm_packed(
                &format!("{prefix}.post_per_layer_input_norm"),
                eps,
                load_tensor,
            )
            .ok()
            .map(NormLayer::Rms)
        } else {
            None
        };
        let layer_scalar = load_tensor(&format!("{prefix}.layer_scalar")).ok();

        Ok(Self {
            attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            ple_gate,
            ple_proj,
            ple_norm,
            layer_scalar,
        })
    }

    /// Forward pass: norm -> attn -> residual -> norm -> mlp -> residual [-> PLE gate].
    ///
    /// For self-attention layers, `pos` is the RoPE position offset.
    /// For linear attention layers, `pos` is unused (state is maintained internally).
    ///
    /// `ple_input`: optional per-layer embedding slice [batch, seq, ple_dim].
    /// Provided by the transformer when PLE is active (Gemma 4 E4B/E2B).
    pub fn forward(&mut self, x: &Tensor, pos: usize) -> Result<Tensor> {
        self.forward_with_ple(x, pos, None)
    }

    /// Forward with optional PLE input.
    pub fn forward_with_ple(
        &mut self,
        x: &Tensor,
        pos: usize,
        ple_input: Option<&Tensor>,
    ) -> Result<Tensor> {
        // Attention with pre-norm
        let residual = x;
        let h = self.input_layernorm.forward(x)?;
        let h = match &mut self.attn {
            AttentionType::SelfAttention(attn) => attn.forward(&h, pos)?,
            AttentionType::LinearAttention(la) => la.forward(&h)?,
        };
        let h = (residual + &h)?;

        // MLP with pre-norm
        let residual = &h;
        let out = self.post_attention_layernorm.forward(&h)?;
        let out = self.mlp.forward(&out)?;
        let mut out = (residual + &out)?;

        // Per-Layer Embedding gate (Gemma 4 PLE)
        // h → gate(h) * ple_input → project → norm → residual add
        if let (Some(gate), Some(proj), Some(norm), Some(ple)) =
            (&self.ple_gate, &self.ple_proj, &self.ple_norm, ple_input)
        {
            let residual_ple = &out;
            let gated = gate.forward(&out)?;
            // SiLU activation on gate
            let gated = (&gated * &candle_nn::ops::sigmoid(&gated)?)?;
            // Element-wise multiply with PLE input
            let gated = (&gated * ple)?;
            // Project back to hidden size
            let gated = proj.forward(&gated)?;
            // Norm
            let gated = norm.forward(&gated)?;
            // Residual
            out = (residual_ple + &gated)?;
        }

        // Per-layer scalar (Gemma 4) — broadcast scalar to [batch, seq, hidden]
        if let Some(ref scalar) = self.layer_scalar {
            let s = scalar.to_dtype(out.dtype())?.broadcast_as(out.shape())?;
            out = (&out * &s)?;
        }

        Ok(out)
    }

    /// Clear attention KV cache / SSM state.
    pub fn clear_cache(&mut self) {
        match &mut self.attn {
            AttentionType::SelfAttention(attn) => attn.clear_cache(),
            AttentionType::LinearAttention(la) => la.clear_state(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn test_decoder_layer_forward_shape() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let cfg = crate::config::ModelConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: None,
            vocab_size: 100,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            model_type: None,
            use_bias: None,
            num_experts: None,
            num_experts_per_tok: None,
            tie_word_embeddings: None,
            layer_norm_epsilon: None,
            full_attention_interval: None,
            linear_num_key_heads: None,
            linear_num_value_heads: None,
            linear_key_head_dim: None,
            linear_value_head_dim: None,
            linear_conv_kernel_dim: None,
            layer_types: None,
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            sliding_window: None,
            rope_scaling: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: None,
            global_attention_layer_indices: None,
            global_rope_theta: None,
        };
        let mut layer =
            DecoderLayer::load(vb.pp("model.layers.0"), &cfg, 0, None, None, &device).unwrap();

        let x = Tensor::randn(0.0f32, 1.0, (1, 4, 64), &device).unwrap();
        let out = layer.forward(&x, 0).unwrap();
        assert_eq!(out.dims(), &[1, 4, 64]);
    }

    #[test]
    fn test_decoder_layer_gpt2_forward_shape() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let cfg = crate::config::ModelConfig {
            hidden_size: 64,
            intermediate_size: 256,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: None,
            vocab_size: 100,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            model_type: Some("gpt2".to_string()),
            use_bias: Some(true),
            num_experts: None,
            num_experts_per_tok: None,
            tie_word_embeddings: None,
            layer_norm_epsilon: Some(1e-5),
            full_attention_interval: None,
            linear_num_key_heads: None,
            linear_num_value_heads: None,
            linear_key_head_dim: None,
            linear_value_head_dim: None,
            linear_conv_kernel_dim: None,
            layer_types: None,
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            sliding_window: None,
            rope_scaling: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: None,
            global_attention_layer_indices: None,
            global_rope_theta: None,
        };
        let mut layer =
            DecoderLayer::load(vb.pp("transformer.h.0"), &cfg, 0, None, None, &device).unwrap();

        let x = Tensor::randn(0.0f32, 1.0, (1, 4, 64), &device).unwrap();
        let out = layer.forward(&x, 0).unwrap();
        assert_eq!(out.dims(), &[1, 4, 64]);
    }

    #[test]
    fn test_decoder_layer_linear_attention() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let cfg = crate::config::ModelConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: None,
            vocab_size: 100,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            model_type: Some("qwen3_5_text".to_string()),
            use_bias: None,
            num_experts: None,
            num_experts_per_tok: None,
            tie_word_embeddings: None,
            layer_norm_epsilon: None,
            full_attention_interval: Some(4),
            linear_num_key_heads: Some(2),
            linear_num_value_heads: Some(4),
            linear_key_head_dim: Some(8),
            linear_value_head_dim: Some(8),
            linear_conv_kernel_dim: Some(4),
            layer_types: None,
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            sliding_window: None,
            rope_scaling: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: None,
            global_attention_layer_indices: None,
            global_rope_theta: None,
        };

        // Layer 0 should be linear attention (not every 4th)
        let mut layer =
            DecoderLayer::load(vb.pp("model.layers.0"), &cfg, 0, None, None, &device).unwrap();

        // Single token forward
        let x = Tensor::randn(0.0f32, 1.0, (1, 1, 32), &device).unwrap();
        let out = layer.forward(&x, 0).unwrap();
        assert_eq!(out.dims(), &[1, 1, 32]);
    }
}
