//! Model and CLR configuration loading.
//!
//! Handles three JSON config files that accompany a CLR-optimized model:
//!   - `config.json`        -- HuggingFace model architecture config
//!   - `clr_meta.json`      -- CLR pipeline provenance metadata
//!   - `runtime_hooks.json` -- Per-layer KV compression and MLP quantization settings

use serde::Deserialize;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Architecture enum
// ---------------------------------------------------------------------------

/// Supported model architecture families.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Architecture {
    /// LLaMA 2/3, Qwen3-8B, SmolLM2 (separate Q/K/V, RoPE, RMSNorm, SiLU MLP)
    Llama,
    /// Qwen2/3.5 (may have attention bias, fused QKV variant)
    Qwen2,
    /// Qwen3-MoE (expert routing + fused experts)
    Qwen2Moe,
    /// Phi-3 (su/yarn RoPE, may have different norm)
    Phi3,
    /// Mistral (sliding window attention)
    Mistral,
    /// GPT-2 (LayerNorm, learned positions, Conv1D, dense MLP, biases)
    Gpt2,
    /// Qwen3.5 hybrid (mix of self-attention and Mamba2-style linear attention layers)
    Qwen3_5,
    /// Gemma 4 (embedding scaling, dual RoPE, logit softcapping, PLE, QK-norm, sliding window)
    Gemma4,
}

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------

fn default_rms_norm_eps() -> f64 {
    1e-5
}

/// Deserialize a usize that may be null (GPT-2's `n_inner: null`).
fn deserialize_usize_or_null<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt: Option<usize> = Option::deserialize(deserializer)?;
    Ok(opt.unwrap_or(0))
}

fn default_rope_theta() -> f64 {
    10000.0
}

// ---------------------------------------------------------------------------
// HuggingFace model config
// ---------------------------------------------------------------------------

/// HuggingFace model `config.json`.
///
/// Handles both LLaMA-style names (`hidden_size`, `num_hidden_layers`) and
/// GPT-2-style names (`n_embd`, `n_layer`, `n_head`).
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    #[serde(
        alias = "n_inner",
        default,
        deserialize_with = "deserialize_usize_or_null"
    )]
    pub intermediate_size: usize,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    #[serde(alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,

    /// Model type string from HuggingFace config (e.g. "llama", "qwen2", "gpt2").
    #[serde(default)]
    pub model_type: Option<String>,

    /// Whether projections have bias terms.
    #[serde(default)]
    pub use_bias: Option<bool>,

    /// Number of MoE experts (Qwen2-MoE).
    #[serde(default)]
    pub num_experts: Option<usize>,

    /// Number of active experts per token (MoE).
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,

    /// Whether lm_head shares weights with embed_tokens.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,

    /// Layer norm epsilon (GPT-2 uses this field name instead of rms_norm_eps).
    #[serde(default)]
    pub layer_norm_epsilon: Option<f64>,

    // --- Qwen3.5 hybrid (self-attn + Mamba2 linear attention) fields ---
    /// Interval for full self-attention layers (Qwen3.5: every Nth layer is self-attn).
    #[serde(default)]
    pub full_attention_interval: Option<usize>,

    /// Number of key heads in linear attention (SSM) layers.
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,

    /// Number of value heads in linear attention (SSM) layers.
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,

    /// Per-head key dimension in linear attention layers.
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,

    /// Per-head value dimension in linear attention layers.
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,

    /// Convolution kernel size for SSM conv1d.
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,

    /// Explicit per-layer type list (e.g. ["linear_attention", ..., "self_attn", ...]).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    // --- Gemma 4 Per-Layer Embeddings (PLE) ---
    /// PLE dimension per layer. 0 = no PLE (default for standard models).
    #[serde(default)]
    pub hidden_size_per_layer_input: Option<usize>,

    // --- Gemma 4 architecture-specific fields ---
    /// Final logit soft-capping value (Gemma 4: 30.0). Applies `tanh(logits/cap) * cap`.
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,

    /// Sliding window size for sliding-attention layers (Gemma 4: 512).
    #[serde(default)]
    pub sliding_window: Option<usize>,

    /// Raw rope_scaling dict from config.json (used to detect partial RoPE, dual theta, etc.).
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,

    /// Gemma attention Q/K scaling factor. When present, attention scale = 1/query_pre_attn_scalar
    /// instead of 1/sqrt(head_dim).
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f64>,

    /// Partial rotary factor for full-attention layers (Gemma 4: 0.25).
    /// Only the first `head_dim * partial_rotary_factor` dimensions get RoPE.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,

    /// Indices of full-attention (global) layers. Sliding layers use the complement.
    /// For Gemma 4 E4B: [5,11,17,23,29,35,41].
    #[serde(default)]
    pub global_attention_layer_indices: Option<Vec<usize>>,

    /// RoPE theta for full-attention layers (Gemma 4: 1000000).
    /// Sliding layers use the model-level `rope_theta` (typically 10000).
    #[serde(default)]
    pub global_rope_theta: Option<f64>,
}

impl ModelConfig {
    /// Number of key/value heads (GQA).  Falls back to `num_attention_heads`
    /// when not specified (i.e. MHA).
    pub fn n_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Per-head dimension.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Intermediate (feedforward) size. Defaults to 4 * hidden_size for GPT-2.
    pub fn intermediate(&self) -> usize {
        if self.intermediate_size > 0 {
            self.intermediate_size
        } else {
            self.hidden_size * 4
        }
    }

    /// Default CLR coherence threshold tau = 0.96 / sqrt(hidden_size).
    pub fn tau(&self) -> f64 {
        0.96 / (self.hidden_size as f64).sqrt()
    }

    /// Per-Layer Embedding dimension (Gemma 4 E4B/E2B). 0 = no PLE.
    pub fn ple_dim(&self) -> usize {
        self.hidden_size_per_layer_input.unwrap_or(0)
    }

    /// Detect the architecture family from the `model_type` field.
    pub fn architecture(&self) -> Architecture {
        match self.model_type.as_deref() {
            Some("qwen2_moe") => Architecture::Qwen2Moe,
            Some("qwen3_5_text") | Some("qwen3_5") => Architecture::Qwen3_5,
            Some("qwen2") | Some("qwen3") => Architecture::Qwen2,
            Some("phi3") | Some("phi") => Architecture::Phi3,
            Some("mistral") => Architecture::Mistral,
            Some("gpt2") => Architecture::Gpt2,
            Some("gemma4") | Some("gemma4_text") | Some("gemma3") => Architecture::Gemma4,
            _ => {
                // Heuristic: if PLE + final_logit_softcapping are present, it's Gemma 4
                // exported with model_type="llama" (common for LLaMA-compatible exports)
                if self.hidden_size_per_layer_input.unwrap_or(0) > 0
                    && self.final_logit_softcapping.is_some()
                {
                    Architecture::Gemma4
                } else {
                    Architecture::Llama
                }
            }
        }
    }

    /// Normalization epsilon -- uses layer_norm_epsilon for GPT-2, rms_norm_eps otherwise.
    pub fn norm_eps(&self) -> f64 {
        self.layer_norm_epsilon.unwrap_or(self.rms_norm_eps)
    }

    /// Embedding scale factor. Gemma 4 multiplies embeddings by sqrt(hidden_size).
    /// All other architectures return 1.0.
    pub fn embed_scale(&self) -> f64 {
        if self.architecture() == Architecture::Gemma4 {
            (self.hidden_size as f64).sqrt()
        } else {
            1.0
        }
    }

    /// Whether layer `layer_idx` is a full-attention (global) layer for Gemma 4.
    ///
    /// Full-attention layers see the entire sequence and use a different RoPE config
    /// (higher theta, partial rotation). Sliding layers use a smaller window.
    ///
    /// Uses `global_attention_layer_indices` if present, otherwise defaults to
    /// every 6th layer starting at 5 plus the last layer (for E4B 42-layer).
    pub fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        if self.architecture() != Architecture::Gemma4 {
            return false;
        }
        if let Some(ref indices) = self.global_attention_layer_indices {
            return indices.contains(&layer_idx);
        }
        // Default heuristic for E4B: every 6th starting at 5, plus last layer
        let n = self.num_hidden_layers;
        if layer_idx + 1 == n {
            return true; // last layer is always full attention
        }
        layer_idx >= 5 && (layer_idx - 5) % 6 == 0
    }

    /// RoPE theta for a specific layer. For Gemma 4, full-attention layers use
    /// `global_rope_theta` (default 1_000_000), sliding layers use `rope_theta` (default 10_000).
    pub fn rope_theta_for_layer(&self, layer_idx: usize) -> f64 {
        if self.is_full_attention_layer(layer_idx) {
            self.global_rope_theta.unwrap_or(1_000_000.0)
        } else {
            self.rope_theta
        }
    }

    /// Partial rotary factor for a specific layer. For Gemma 4 full-attention layers,
    /// only this fraction of head_dim gets RoPE. Sliding layers use full rotation (1.0).
    pub fn partial_rotary_factor_for_layer(&self, layer_idx: usize) -> f64 {
        if self.is_full_attention_layer(layer_idx) {
            self.partial_rotary_factor.unwrap_or(0.25)
        } else {
            1.0 // sliding layers rotate all dims
        }
    }

    /// Sliding window size for a specific layer. Full-attention layers return None (no window).
    pub fn sliding_window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        if self.architecture() != Architecture::Gemma4 {
            return None;
        }
        if self.is_full_attention_layer(layer_idx) {
            None // full attention — no window
        } else {
            self.sliding_window.or(Some(512)) // default 512 for Gemma 4
        }
    }

    /// Whether layer `i` uses full self-attention (vs linear/SSM attention).
    ///
    /// Uses `layer_types` if present, otherwise derives from `full_attention_interval`.
    /// Returns `true` for non-hybrid architectures (all layers are self-attn).
    pub fn is_self_attn_layer(&self, i: usize) -> bool {
        if self.architecture() != Architecture::Qwen3_5 {
            return true;
        }
        if let Some(ref types) = self.layer_types {
            if let Some(t) = types.get(i) {
                return t == "self_attn" || t == "self_attention" || t == "full_attention";
            }
        }
        if let Some(interval) = self.full_attention_interval {
            // Every `interval`-th layer (0-indexed: layers interval-1, 2*interval-1, ...)
            return (i + 1) % interval == 0;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// CLR pipeline metadata
// ---------------------------------------------------------------------------

/// Provenance metadata written by the Python CLR pipeline (`clr_meta.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct ClrMeta {
    pub pipeline_version: String,
    pub source_model: String,
    pub tau: f64,
    pub stages_applied: String,
}

// ---------------------------------------------------------------------------
// Runtime hooks config
// ---------------------------------------------------------------------------

/// Top-level runtime hooks configuration (`runtime_hooks.json`).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct RuntimeHooks {
    #[serde(default)]
    pub kv_compression: Option<KvHookConfig>,
    #[serde(default)]
    pub mixed_mlp: Option<MlpHookConfig>,
    /// Coherence-guided inference optimizations (dead-head skip, early exit,
    /// speculative decoding). Generated by the CLR anatomy scan.
    #[serde(default)]
    pub coherence: Option<CoherenceHookConfig>,
}

/// Coherence-guided runtime optimizations from CLR anatomy scan.
///
/// These exploit the BKT phase boundary: heads/layers below the death
/// threshold τ = 0.96/√d are thermal noise sources. Computing them wastes
/// cycles. This config tells the runtime which computation to skip.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct CoherenceHookConfig {
    /// Per-layer list of dead head indices to skip at runtime.
    /// Key: layer index (string), Value: list of head indices.
    /// Dead heads are replaced by their pre-computed mean bias.
    #[serde(default)]
    pub dead_heads: HashMap<String, Vec<usize>>,

    /// Per-layer pre-computed mean output bias for dead heads.
    /// Shape: [hidden_size]. Added to attention output in place of dead head compute.
    /// Key: layer index, Value: file path or inline tensor.
    #[serde(default)]
    pub dead_head_bias_file: Option<String>,

    /// Early exit threshold. When cosine similarity between consecutive layer
    /// outputs exceeds `1 - tau`, skip remaining layers (representation frozen).
    /// 0.0 = disabled (default). Typical: model's tau value (~0.013 for 31B).
    #[serde(default)]
    pub early_exit_tau: f64,

    /// Minimum layer before early exit can trigger (skip initial representation building).
    #[serde(default)]
    pub early_exit_min_layer: Option<usize>,

    /// Self-speculative decoding: number of layers to use as draft model.
    /// 0 = disabled (default). Typical: num_layers / 3 (first third = ordered phase).
    #[serde(default)]
    pub draft_layers: usize,

    /// Number of speculative tokens to draft per step.
    #[serde(default)]
    pub spec_tokens: Option<usize>,
}

/// Per-layer KV compression settings.
///
/// Supports two formats:
/// - Full: `{"per_layer_k_bits": {"0": 4, ...}, "per_layer_v_bits": {...}, "head_dim": 128, ...}`
/// - Simple: `{"bits": 4, "seed": 42}` (uniform bits, model config fills in dimensions)
#[derive(Debug, Clone, Deserialize)]
pub struct KvHookConfig {
    /// Layer index (as string key) -> K bit-width.
    #[serde(default)]
    pub per_layer_k_bits: HashMap<String, usize>,
    /// Layer index (as string key) -> V bit-width.
    #[serde(default)]
    pub per_layer_v_bits: HashMap<String, usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    #[serde(default)]
    pub n_heads: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Simple format: uniform bit-width for all layers.
    #[serde(default)]
    pub bits: Option<usize>,
    /// SpectralQuant-style sign-only keys: K=1, V=`bits`.
    #[serde(default)]
    pub onebit_keys: Option<bool>,
    /// Whether compression is enabled (ignored -- presence of kv_compression implies enabled).
    #[serde(default)]
    pub enabled: Option<bool>,
}

impl KvHookConfig {
    /// Get K bit-width for a layer.
    /// Uses per-layer map if populated, otherwise falls back to `bits` field, then 16.
    pub fn k_bits_for_layer(&self, layer_idx: usize) -> usize {
        if let Some(bits) = self.per_layer_k_bits.get(&layer_idx.to_string()).copied() {
            return bits;
        }
        if self.onebit_keys.unwrap_or(false) && self.bits.unwrap_or(16) < 16 {
            return 1;
        }
        self.bits.unwrap_or(16)
    }

    /// Get V bit-width for a layer.
    pub fn v_bits_for_layer(&self, layer_idx: usize) -> usize {
        self.per_layer_v_bits
            .get(&layer_idx.to_string())
            .copied()
            .or(self.bits)
            .unwrap_or(16)
    }

    /// Resolve head_dim from this config or the model config.
    pub fn resolve_head_dim(&self, model_cfg: &ModelConfig) -> usize {
        self.head_dim.unwrap_or(model_cfg.head_dim())
    }

    /// Resolve n_kv_heads from this config or the model config.
    pub fn resolve_n_kv_heads(&self, model_cfg: &ModelConfig) -> usize {
        self.n_kv_heads.unwrap_or(model_cfg.n_kv_heads())
    }
}

/// MLP quantization settings.
#[derive(Debug, Clone, Deserialize)]
pub struct MlpHookConfig {
    #[serde(default)]
    pub gate_neg_bits: Option<usize>,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_config_deserialize() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 32000,
            "max_position_embeddings": 4096
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.n_kv_heads(), 8);
        assert_eq!(cfg.head_dim(), 128);
        assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-12);
        assert!((cfg.rope_theta - 10000.0).abs() < 1e-6);
    }

    #[test]
    fn test_model_config_mha_fallback() {
        let json = r#"{
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "vocab_size": 50257,
            "max_position_embeddings": 2048
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.n_kv_heads(), 12); // falls back to n_heads
        assert_eq!(cfg.head_dim(), 64);
    }

    #[test]
    fn test_runtime_hooks_deserialize() {
        let json = r#"{
            "kv_compression": {
                "per_layer_k_bits": {"0": 4, "1": 3},
                "per_layer_v_bits": {"0": 4, "1": 2},
                "head_dim": 128,
                "n_kv_heads": 8,
                "n_heads": 32,
                "seed": 42
            },
            "mixed_mlp": {
                "gate_neg_bits": 4
            }
        }"#;
        let hooks: RuntimeHooks = serde_json::from_str(json).unwrap();
        let kv = hooks.kv_compression.unwrap();
        assert_eq!(kv.k_bits_for_layer(0), 4);
        assert_eq!(kv.k_bits_for_layer(99), 16); // default
        assert_eq!(hooks.mixed_mlp.unwrap().gate_neg_bits, Some(4));
    }

    #[test]
    fn test_empty_hooks() {
        let json = "{}";
        let hooks: RuntimeHooks = serde_json::from_str(json).unwrap();
        assert!(hooks.kv_compression.is_none());
        assert!(hooks.mixed_mlp.is_none());
    }

    #[test]
    fn test_onebit_keys_simple_hooks() {
        let json = r#"{
            "kv_compression": {
                "bits": 4,
                "onebit_keys": true
            }
        }"#;
        let hooks: RuntimeHooks = serde_json::from_str(json).unwrap();
        let kv = hooks.kv_compression.unwrap();
        assert_eq!(kv.k_bits_for_layer(0), 1);
        assert_eq!(kv.v_bits_for_layer(0), 4);
    }

    #[test]
    fn test_architecture_detection() {
        let base_json = |model_type: &str| -> String {
            format!(
                r#"{{
                    "hidden_size": 4096,
                    "intermediate_size": 11008,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 32,
                    "vocab_size": 32000,
                    "max_position_embeddings": 4096,
                    "model_type": "{}"
                }}"#,
                model_type
            )
        };

        let cfg: ModelConfig = serde_json::from_str(&base_json("llama")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Llama);

        let cfg: ModelConfig = serde_json::from_str(&base_json("qwen2")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Qwen2);

        let cfg: ModelConfig = serde_json::from_str(&base_json("qwen3")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Qwen2);

        let cfg: ModelConfig = serde_json::from_str(&base_json("qwen2_moe")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Qwen2Moe);

        let cfg: ModelConfig = serde_json::from_str(&base_json("qwen3_5_text")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Qwen3_5);

        let cfg: ModelConfig = serde_json::from_str(&base_json("phi3")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Phi3);

        let cfg: ModelConfig = serde_json::from_str(&base_json("mistral")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Mistral);

        let cfg: ModelConfig = serde_json::from_str(&base_json("gpt2")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Gpt2);

        // Unknown model_type should default to Llama
        let cfg: ModelConfig = serde_json::from_str(&base_json("smollm2")).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Llama);
    }

    #[test]
    fn test_gpt2_config_deserialize() {
        let json = r#"{
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "vocab_size": 50257,
            "max_position_embeddings": 1024,
            "model_type": "gpt2",
            "use_bias": true,
            "tie_word_embeddings": true,
            "layer_norm_epsilon": 1e-5
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Gpt2);
        assert_eq!(cfg.use_bias, Some(true));
        assert_eq!(cfg.tie_word_embeddings, Some(true));
        assert_eq!(cfg.n_kv_heads(), 12); // MHA for GPT-2
        assert_eq!(cfg.head_dim(), 64);
        assert!((cfg.norm_eps() - 1e-5).abs() < 1e-12);
    }

    #[test]
    fn test_qwen3_5_layer_types() {
        // full_attention_interval=4: layers 3,7,11,15 are self-attn, rest are SSM
        let json = r#"{
            "hidden_size": 5120,
            "intermediate_size": 13824,
            "num_hidden_layers": 64,
            "num_attention_heads": 40,
            "vocab_size": 152064,
            "max_position_embeddings": 131072,
            "model_type": "qwen3_5_text",
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Qwen3_5);

        // Layer 0: SSM (linear attention)
        assert!(!cfg.is_self_attn_layer(0));
        // Layer 3: self-attention (4th layer, 0-indexed)
        assert!(cfg.is_self_attn_layer(3));
        // Layer 7: self-attention
        assert!(cfg.is_self_attn_layer(7));
        // Layer 4: SSM
        assert!(!cfg.is_self_attn_layer(4));

        // Count: 16 self-attn, 48 SSM
        let n_sa = (0..64).filter(|i| cfg.is_self_attn_layer(*i)).count();
        assert_eq!(n_sa, 16);
    }

    #[test]
    fn test_qwen3_5_explicit_layer_types() {
        let json = r#"{
            "hidden_size": 5120,
            "intermediate_size": 13824,
            "num_hidden_layers": 4,
            "num_attention_heads": 40,
            "vocab_size": 152064,
            "max_position_embeddings": 131072,
            "model_type": "qwen3_5_text",
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "self_attn"]
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert!(!cfg.is_self_attn_layer(0));
        assert!(!cfg.is_self_attn_layer(1));
        assert!(!cfg.is_self_attn_layer(2));
        assert!(cfg.is_self_attn_layer(3));
    }

    #[test]
    fn test_gemma4_detection_by_model_type() {
        let json = r#"{
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "model_type": "gemma4_text",
            "final_logit_softcapping": 30.0,
            "sliding_window": 512,
            "hidden_size_per_layer_input": 256
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Gemma4);
        assert!((cfg.embed_scale() - 50.596_f64).abs() < 0.01); // sqrt(2560)
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));
        assert_eq!(cfg.sliding_window, Some(512));
        assert_eq!(cfg.ple_dim(), 256);
    }

    #[test]
    fn test_gemma4_detection_by_heuristic() {
        // model_type="llama" but has PLE + softcapping → should detect as Gemma4
        let json = r#"{
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "model_type": "llama",
            "final_logit_softcapping": 30.0,
            "hidden_size_per_layer_input": 256
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.architecture(), Architecture::Gemma4);
    }

    #[test]
    fn test_gemma4_full_attention_layers() {
        let json = r#"{
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "model_type": "gemma4_text",
            "final_logit_softcapping": 30.0,
            "hidden_size_per_layer_input": 256
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();

        // Default heuristic: every 6th from 5, plus last (41)
        assert!(!cfg.is_full_attention_layer(0));
        assert!(!cfg.is_full_attention_layer(4));
        assert!(cfg.is_full_attention_layer(5));
        assert!(cfg.is_full_attention_layer(11));
        assert!(cfg.is_full_attention_layer(17));
        assert!(cfg.is_full_attention_layer(23));
        assert!(cfg.is_full_attention_layer(29));
        assert!(cfg.is_full_attention_layer(35));
        assert!(cfg.is_full_attention_layer(41)); // last layer

        // Sliding layers
        assert!(!cfg.is_full_attention_layer(6));
        assert!(!cfg.is_full_attention_layer(10));

        // Full-attention layers get different RoPE
        assert!((cfg.rope_theta_for_layer(0) - 10000.0).abs() < 1.0);
        assert!((cfg.rope_theta_for_layer(5) - 1_000_000.0).abs() < 1.0);

        // Partial rotary factor
        assert!((cfg.partial_rotary_factor_for_layer(0) - 1.0).abs() < 1e-6);
        assert!((cfg.partial_rotary_factor_for_layer(5) - 0.25).abs() < 1e-6);

        // Sliding window
        assert_eq!(cfg.sliding_window_for_layer(0), Some(512));
        assert_eq!(cfg.sliding_window_for_layer(5), None); // full attention
    }

    #[test]
    fn test_gemma4_explicit_global_layers() {
        let json = r#"{
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "model_type": "gemma4_text",
            "final_logit_softcapping": 30.0,
            "hidden_size_per_layer_input": 256,
            "global_attention_layer_indices": [5, 11, 17, 23, 29, 35, 41]
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        assert!(cfg.is_full_attention_layer(5));
        assert!(cfg.is_full_attention_layer(41));
        assert!(!cfg.is_full_attention_layer(0));
        assert!(!cfg.is_full_attention_layer(6));
    }
}
