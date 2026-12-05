//! MLP blocks with inline gate-negative quantization.
//!
//! Supports multiple MLP architectures:
//!   - Gated (SwiGLU): gate_proj, up_proj, down_proj (LLaMA, Qwen, Phi, Mistral)
//!   - Dense: c_fc -> GELU -> c_proj (GPT-2, OPT)
//!   - MoE: router + gated experts (Qwen2-MoE)
//!
//! For gated layers where CLR analysis shows the gate's negative activations carry
//! negligible coherence, we quantize only those values to a reduced bit-width.
//! The positive (coherent) portion remains at full precision.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use crate::config::{Architecture, ModelConfig};
use crate::quantize::gate_neg;

use super::attention::try_load_linear;
use super::runtime_linear::RuntimeLinear;

fn infer_partner_dim_from_weight(weight: &Tensor, known_dim: usize, label: &str) -> Result<usize> {
    let (d0, d1) = weight.dims2()?;
    if d0 == known_dim && d1 != known_dim {
        Ok(d1)
    } else if d1 == known_dim && d0 != known_dim {
        Ok(d0)
    } else if d0 == known_dim && d1 == known_dim {
        Ok(known_dim)
    } else {
        anyhow::bail!(
            "could not infer partner dim for {} from shape [{}, {}] with known dim {}",
            label,
            d0,
            d1,
            known_dim
        )
    }
}

fn infer_partner_dim_from_packed<T>(
    prefix: &str,
    names: &[&str],
    known_dim: usize,
    load_tensor: &T,
) -> Result<usize>
where
    T: Fn(&str) -> Result<Tensor>,
{
    for name in names {
        let weight_name = format!("{prefix}.{name}.weight");
        if let Ok(weight) = load_tensor(&weight_name) {
            return infer_partner_dim_from_weight(&weight, known_dim, &weight_name);
        }
    }
    anyhow::bail!(
        "could not infer packed linear dims for {} from any of: {:?}",
        prefix,
        names
    )
}

// ---------------------------------------------------------------------------
// GatedMlpExpert (used by MoE)
// ---------------------------------------------------------------------------

/// A single gated MLP expert (gate_proj, up_proj, down_proj).
pub struct GatedMlpExpert {
    gate_proj: RuntimeLinear,
    up_proj: RuntimeLinear,
    down_proj: RuntimeLinear,
}

impl GatedMlpExpert {
    /// Forward pass for a single expert: SiLU(gate) * up -> down.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let activated = candle_nn::ops::silu(&gate)?.mul(&up)?;
        Ok(self.down_proj.forward(&activated)?)
    }
}

// ---------------------------------------------------------------------------
// MLP type variants
// ---------------------------------------------------------------------------

/// MLP block supporting gated, dense, and MoE architectures.
pub enum MlpType {
    /// SiLU-gated: gate_proj, up_proj, down_proj (LLaMA, Qwen, Phi, Mistral).
    Gated {
        gate_proj: RuntimeLinear,
        up_proj: RuntimeLinear,
        down_proj: RuntimeLinear,
    },
    /// Dense: c_fc -> GELU -> c_proj (GPT-2, OPT).
    Dense {
        c_fc: RuntimeLinear,
        c_proj: RuntimeLinear,
    },
    /// MoE: router + experts (Qwen2-MoE).
    Moe {
        gate: RuntimeLinear,
        experts: Vec<GatedMlpExpert>,
        num_experts_per_tok: usize,
    },
}

// ---------------------------------------------------------------------------
// Mlp
// ---------------------------------------------------------------------------

/// MLP block with optional gate-negative quantization.
pub struct Mlp {
    mlp: MlpType,
    /// Bit-width for gate-negative quantization.  16 = no compression.
    /// Only applies to Gated and MoE variants (Dense has no gate).
    gate_neg_bits: usize,
}

impl Mlp {
    /// Load MLP weights from safetensors via VarBuilder.
    pub fn load(vb: VarBuilder, cfg: &ModelConfig, gate_neg_bits: usize) -> Result<Self> {
        let arch = cfg.architecture();
        let hidden = cfg.hidden_size;
        let intermediate = cfg.intermediate();

        let mlp = match arch {
            Architecture::Gpt2 => {
                let c_fc = try_load_linear(&vb, &["c_fc", "fc1"], hidden, intermediate)?;
                let c_proj = try_load_linear(&vb, &["c_proj", "fc2"], intermediate, hidden)?;
                MlpType::Dense { c_fc, c_proj }
            }
            Architecture::Qwen2Moe => {
                let num_experts = cfg.num_experts.unwrap_or(8);
                let num_experts_per_tok = cfg.num_experts_per_tok.unwrap_or(2);
                let gate = try_load_linear(&vb, &["gate"], hidden, num_experts)?;

                let mut experts = Vec::with_capacity(num_experts);
                for i in 0..num_experts {
                    let evb = vb.pp(&format!("experts.{}", i));
                    let gate_proj = try_load_linear(&evb, &["gate_proj"], hidden, intermediate)?;
                    let up_proj = try_load_linear(&evb, &["up_proj"], hidden, intermediate)?;
                    let down_proj = try_load_linear(&evb, &["down_proj"], intermediate, hidden)?;
                    experts.push(GatedMlpExpert {
                        gate_proj,
                        up_proj,
                        down_proj,
                    });
                }

                MlpType::Moe {
                    gate,
                    experts,
                    num_experts_per_tok,
                }
            }
            _ => {
                // Standard gated MLP (LLaMA, Qwen2, Phi3, Mistral)
                let gate_proj = try_load_linear(&vb, &["gate_proj"], hidden, intermediate)?;
                let up_proj = try_load_linear(&vb, &["up_proj"], hidden, intermediate)?;
                let down_proj = try_load_linear(&vb, &["down_proj"], intermediate, hidden)?;
                MlpType::Gated {
                    gate_proj,
                    up_proj,
                    down_proj,
                }
            }
        };

        Ok(Self { mlp, gate_neg_bits })
    }

    pub fn load_packed<L, T>(
        prefix: &str,
        cfg: &ModelConfig,
        gate_neg_bits: usize,
        load_linear: &L,
        load_tensor: &T,
    ) -> Result<Self>
    where
        L: Fn(&str, &[&str], usize, usize) -> Result<RuntimeLinear>,
        T: Fn(&str) -> Result<Tensor>,
    {
        let arch = cfg.architecture();
        let hidden = cfg.hidden_size;

        let mlp = match arch {
            Architecture::Gpt2 => {
                let intermediate =
                    infer_partner_dim_from_packed(prefix, &["c_fc", "fc1"], hidden, load_tensor)?;
                let c_fc = load_linear(prefix, &["c_fc", "fc1"], hidden, intermediate)?;
                let c_proj = load_linear(prefix, &["c_proj", "fc2"], intermediate, hidden)?;
                MlpType::Dense { c_fc, c_proj }
            }
            Architecture::Qwen2Moe => {
                let num_experts = cfg.num_experts.unwrap_or(8);
                let num_experts_per_tok = cfg.num_experts_per_tok.unwrap_or(2);
                let gate = load_linear(prefix, &["gate"], hidden, num_experts)?;

                let mut experts = Vec::with_capacity(num_experts);
                for i in 0..num_experts {
                    let expert_prefix = format!("{prefix}.experts.{i}");
                    let intermediate = infer_partner_dim_from_packed(
                        &expert_prefix,
                        &["gate_proj"],
                        hidden,
                        load_tensor,
                    )?;
                    let gate_proj =
                        load_linear(&expert_prefix, &["gate_proj"], hidden, intermediate)?;
                    let up_proj = load_linear(&expert_prefix, &["up_proj"], hidden, intermediate)?;
                    let down_proj =
                        load_linear(&expert_prefix, &["down_proj"], intermediate, hidden)?;
                    experts.push(GatedMlpExpert {
                        gate_proj,
                        up_proj,
                        down_proj,
                    });
                }

                MlpType::Moe {
                    gate,
                    experts,
                    num_experts_per_tok,
                }
            }
            _ => {
                let intermediate =
                    infer_partner_dim_from_packed(prefix, &["gate_proj"], hidden, load_tensor)?;
                let gate_proj = load_linear(prefix, &["gate_proj"], hidden, intermediate)?;
                let up_proj = load_linear(prefix, &["up_proj"], hidden, intermediate)?;
                let down_proj = load_linear(prefix, &["down_proj"], intermediate, hidden)?;
                MlpType::Gated {
                    gate_proj,
                    up_proj,
                    down_proj,
                }
            }
        };

        Ok(Self { mlp, gate_neg_bits })
    }

    /// Forward pass dispatches to the appropriate MLP type.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.mlp {
            MlpType::Gated {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let gate = gate_proj.forward(x)?;
                let up = up_proj.forward(x)?;

                // Inline gate-negative quantization (CPU-side for now)
                let gate = if self.gate_neg_bits < 16 {
                    self.apply_gate_neg(&gate)?
                } else {
                    gate
                };

                // SiLU(gate) * up
                let activated = candle_nn::ops::silu(&gate)?.mul(&up)?;
                Ok(down_proj.forward(&activated)?)
            }
            MlpType::Dense { c_fc, c_proj } => {
                let h = c_fc.forward(x)?;
                let h = h.gelu_erf()?;
                Ok(c_proj.forward(&h)?)
            }
            MlpType::Moe {
                gate,
                experts,
                num_experts_per_tok,
            } => self.forward_moe(x, gate, experts, *num_experts_per_tok),
        }
    }

    /// MoE forward: route tokens to top-k experts, combine results.
    fn forward_moe(
        &self,
        x: &Tensor,
        gate: &RuntimeLinear,
        experts: &[GatedMlpExpert],
        num_experts_per_tok: usize,
    ) -> Result<Tensor> {
        let (batch, seq_len, hidden) = x.dims3()?;
        // x_flat: [batch*seq, hidden]
        let x_flat = x.reshape((batch * seq_len, hidden))?;

        // Router logits: [batch*seq, num_experts]
        let router_logits = gate.forward(&x_flat)?;
        let router_probs = candle_nn::ops::softmax_last_dim(&router_logits)?;
        let router_probs_data = router_probs.to_vec2::<f32>()?;

        let num_tokens = batch * seq_len;
        let num_experts = experts.len();
        let k = num_experts_per_tok.min(num_experts);

        // For each token, find top-k experts and their weights
        let mut output_data = vec![0.0f32; num_tokens * hidden];

        for t in 0..num_tokens {
            let probs = &router_probs_data[t];

            // Find top-k indices
            let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let topk: Vec<(usize, f32)> = indexed.into_iter().take(k).collect();

            // Normalize weights
            let sum_w: f32 = topk.iter().map(|(_, w)| w).sum();

            // Get token slice
            let token = x_flat.narrow(0, t, 1)?; // [1, hidden]

            for (expert_idx, weight) in &topk {
                let expert_out = experts[*expert_idx].forward(&token)?;
                let expert_data = expert_out.flatten_all()?.to_vec1::<f32>()?;
                let normalized_w = weight / sum_w;
                for j in 0..hidden {
                    output_data[t * hidden + j] += expert_data[j] * normalized_w;
                }
            }
        }

        let device = x.device();
        let dtype = x.dtype();
        let result = Tensor::from_vec(output_data, (batch, seq_len, hidden), &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(device)?;
        Ok(result)
    }

    /// Apply gate-negative quantization on CPU.
    fn apply_gate_neg(&self, gate: &Tensor) -> Result<Tensor> {
        let device = gate.device().clone();
        let dtype = gate.dtype();
        let shape = gate.shape().clone();

        let gate_cpu = gate.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let mut data = gate_cpu.flatten_all()?.to_vec1::<f32>()?;

        gate_neg::quantize_gate_negative(&mut data, self.gate_neg_bits);

        let result = Tensor::from_vec(data, shape, &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(&device)?;
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_llama_cfg(hidden: usize, intermediate: usize) -> ModelConfig {
        ModelConfig {
            hidden_size: hidden,
            intermediate_size: intermediate,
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
        }
    }

    #[test]
    fn test_mlp_forward_shape() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let cfg = make_llama_cfg(64, 128);
        let mlp = Mlp::load(vb.pp("mlp"), &cfg, 16).unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, 4, 64), &device).unwrap();
        let out = mlp.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 4, 64]);
    }

    #[test]
    fn test_mlp_with_gate_neg() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let cfg = make_llama_cfg(32, 64);
        // gate_neg_bits=4 enables compression
        let mlp = Mlp::load(vb.pp("mlp"), &cfg, 4).unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, 2, 32), &device).unwrap();
        let out = mlp.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 2, 32]);
    }

    #[test]
    fn test_dense_mlp_forward() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let cfg = ModelConfig {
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
        let mlp = Mlp::load(vb.pp("mlp"), &cfg, 16).unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, 4, 64), &device).unwrap();
        let out = mlp.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 4, 64]);
    }
}
