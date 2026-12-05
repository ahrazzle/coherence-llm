//! Full decoder-only transformer with CLR-optimized inference.
//!
//! Loads a HuggingFace-format model directory containing:
//!   - config.json
//!   - model-*.safetensors (one or more shards)
//!   - (optional) clr_meta.json
//!   - (optional) runtime_hooks.json
//!
//! Supports multiple architecture families:
//!   - LLaMA / SmolLM2 (model.layers.{i}.self_attn/mlp, RMSNorm, RoPE)
//!   - Qwen2 / Qwen3 (same layout as LLaMA)
//!   - Qwen3.5 hybrid (model.language_model.layers.{i}, self_attn + linear_attn)
//!   - Qwen2-MoE (expert routing)
//!   - Phi-3 (same layout as LLaMA)
//!   - Mistral (same layout as LLaMA)
//!   - GPT-2 (transformer.h.{i}.attn/mlp, LayerNorm, learned positions)

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Embedding, Module, VarBuilder};
use half::f16;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use super::attention::{
    load_layer_norm_packed, load_rms_norm_packed, try_load_linear, LayerNorm, NormLayer, RmsNorm,
};
use super::layer::DecoderLayer;
use super::runtime_linear::RuntimeLinear;
use crate::config::{Architecture, ClrMeta, ModelConfig, RuntimeHooks};

// ---------------------------------------------------------------------------
// Packed int8 manifest
// ---------------------------------------------------------------------------

/// A single tensor entry in the packed manifest.
#[derive(Debug, Clone, serde::Deserialize)]
struct PackedTensorEntry {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    offset: usize,
    size: usize,
    /// Byte offset of per-row float16 scales (int8 tensors only).
    #[serde(default)]
    scale_offset: Option<usize>,
    /// Byte size of the scales buffer (int8 tensors only).
    #[serde(default)]
    scale_size: Option<usize>,
    /// RHT seed used for sign flips (RHT tensors only).
    #[serde(default)]
    seed: Option<u64>,
}

/// Top-level packed model manifest (`model_manifest.json`).
#[derive(Debug, Clone, serde::Deserialize)]
struct PackedManifest {
    #[allow(dead_code)]
    format: String,
    #[allow(dead_code)]
    n_tensors: usize,
    #[allow(dead_code)]
    total_packed_bytes: u64,
    tensors: Vec<PackedTensorEntry>,
}

/// Full decoder-only transformer supporting multiple architecture families.
pub struct Transformer {
    embed_tokens: Embedding,
    /// Learned position embeddings (GPT-2 only; None for RoPE models).
    position_embeddings: Option<Embedding>,
    layers: Vec<DecoderLayer>,
    norm: NormLayer,
    lm_head: RuntimeLinear,
    pub config: ModelConfig,
    pub clr_meta: Option<ClrMeta>,

    // ── Per-Layer Embeddings (Gemma 4 E4B/E2B) ────────────────────
    /// Secondary embedding table: each token → per-layer embedding.
    /// Shape: [vocab_size, n_layers * ple_dim]. None for standard models.
    ple_embed: Option<Embedding>,
    /// Projects main hidden states into PLE space.
    /// Shape: [hidden_size, n_layers * ple_dim]. None for standard models.
    ple_projection: Option<RuntimeLinear>,
    /// RMSNorm on PLE projected inputs.
    ple_projection_norm: Option<NormLayer>,
    /// PLE dimension per layer (0 = no PLE).
    ple_dim: usize,
    /// Scale factor for PLE input combination.
    ple_input_scale: f64,

    // ── Coherence-guided inference ──────────────────────────────────
    /// Early exit tau threshold. 0.0 = disabled.
    coherence_early_exit_tau: f64,
    /// Minimum layer index before early exit triggers.
    coherence_early_exit_min_layer: usize,
    /// Number of draft layers for self-speculative decoding. 0 = disabled.
    pub draft_layers: usize,
    /// Speculative tokens per step.
    pub spec_tokens: usize,
}

impl Transformer {
    /// Load a model from a directory.
    ///
    /// Checks for the packed int8 format (`model_packed.bin` + `model_manifest.json`)
    /// first, then falls back to standard safetensors files.
    pub fn load(model_path: &str, device: &Device) -> Result<Self> {
        let base = Path::new(model_path);

        // Prefer packed format when both files are present
        if base.join("model_packed.bin").exists() && base.join("model_manifest.json").exists() {
            eprintln!("  packed format detected — loading from model_packed.bin");
            return Self::load_packed(model_path, device);
        }

        Self::load_safetensors(model_path, device)
    }

    // ------------------------------------------------------------------
    // Packed int8 streaming loader
    // ------------------------------------------------------------------

    /// Load from the packed int8 format (`model_packed.bin` + `model_manifest.json`).
    ///
    /// Uses streaming per-layer loading to avoid materializing all tensors at once.
    /// Peak memory ≈ model size + one layer's transient tensors (vs 3-4× model size before).
    fn load_packed(model_path: &str, device: &Device) -> Result<Self> {
        let base = Path::new(model_path);

        // 1. Read manifest (lightweight — just the index)
        let manifest_str = std::fs::read_to_string(base.join("model_manifest.json"))
            .with_context(|| "reading model_manifest.json")?;
        let manifest: PackedManifest =
            serde_json::from_str(&manifest_str).with_context(|| "parsing model_manifest.json")?;

        // 2. Open packed binary for pread (no mmap — avoids 29GB file-backed pages)
        let bin_file = std::fs::File::open(base.join("model_packed.bin"))
            .with_context(|| "opening model_packed.bin")?;

        eprintln!(
            "  manifest: {} tensors, {:.2} GB packed",
            manifest.n_tensors,
            manifest.total_packed_bytes as f64 / 1e9,
        );

        // 3. Load configs
        let config_path = base.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let config: ModelConfig =
            serde_json::from_str(&config_str).with_context(|| "parsing config.json")?;
        let arch = config.architecture();

        let clr_meta_path = base.join("clr_meta.json");
        let clr_meta: Option<ClrMeta> = if clr_meta_path.exists() {
            let s = std::fs::read_to_string(&clr_meta_path)?;
            Some(serde_json::from_str(&s)?)
        } else {
            None
        };

        let hooks_path = base.join("runtime_hooks.json");
        let hooks: RuntimeHooks = if hooks_path.exists() {
            let s = std::fs::read_to_string(&hooks_path)?;
            serde_json::from_str(&s)?
        } else {
            RuntimeHooks::default()
        };

        // 4. Build tensor name index for fast prefix lookup
        let tensor_index: HashMap<String, usize> = manifest
            .tensors
            .iter()
            .enumerate()
            .map(|(i, e)| (e.name.clone(), i))
            .collect();

        // Helper: load a single tensor by exact name
        let load_one = |name: &str| -> Result<Tensor> {
            let idx = tensor_index
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("tensor not found: {}", name))?;
            let entry = &manifest.tensors[*idx];
            decode_packed_tensor_pread(entry, &bin_file, *idx, device)
        };

        let load_linear =
            |prefix: &str, names: &[&str], in_d: usize, out_d: usize| -> Result<RuntimeLinear> {
                load_packed_linear(
                    prefix,
                    names,
                    in_d,
                    out_d,
                    &tensor_index,
                    &manifest,
                    &bin_file,
                    device,
                )
            };

        // 5. Determine weight prefixes
        let (model_prefix, layer_prefix) = match arch {
            Architecture::Gpt2 => ("transformer", "h"),
            Architecture::Qwen3_5 => ("model.language_model", "layers"),
            _ => ("model", "layers"),
        };

        // 6. Load global tensors (embed_tokens, lm_head, norm) — ~5GB for 248K vocab
        eprintln!("  loading embeddings...");
        let embed_name = match arch {
            Architecture::Gpt2 => "wte",
            _ => "embed_tokens",
        };
        let embed_full_name = format!("{}.{}", model_prefix, embed_name);
        let embed_weight_name = format!("{}.weight", embed_full_name);
        let embed_weight = load_one(&embed_weight_name)?;
        let embed_tokens = Embedding::new(embed_weight, config.hidden_size);

        // Learned position embeddings (GPT-2 only)
        let position_embeddings = match arch {
            Architecture::Gpt2 => {
                let wpe_name = format!("{}.wpe.weight", model_prefix);
                let wpe_weight = load_one(&wpe_name)?;
                Some(Embedding::new(wpe_weight, config.hidden_size))
            }
            _ => None,
        };

        // lm_head
        let tie = config.tie_word_embeddings.unwrap_or(false);
        let lm_head = if tie {
            let w = embed_tokens.embeddings().clone();
            RuntimeLinear::from_weights(w, None)?
        } else {
            let lm_head_name = "lm_head.weight";
            match load_one(lm_head_name) {
                Ok(w) => RuntimeLinear::from_weights(w, None)?,
                Err(_) => {
                    eprintln!("  lm_head: tied to embed_tokens (not found separately)");
                    let w = embed_tokens.embeddings().clone();
                    RuntimeLinear::from_weights(w, None)?
                }
            }
        };

        // Final norm
        let eps = config.norm_eps();
        let norm_prefix = format!("{}.norm", model_prefix);
        let norm = match arch {
            Architecture::Gpt2 => {
                let ln_prefix = format!("{}.ln_f", model_prefix);
                let ln = load_layer_norm_packed(&ln_prefix, eps, &load_one)?;
                NormLayer::Layer(ln)
            }
            _ => {
                let rms = load_rms_norm_packed(&norm_prefix, eps, &load_one)?;
                NormLayer::Rms(rms)
            }
        };

        // 7. Build shared RoPE cache (one allocation shared by all self-attn layers)
        // Gemma 4 uses per-layer RoPE (dual theta + partial rotation), so no shared cache.
        let shared_rope = if arch != Architecture::Gpt2 && arch != Architecture::Gemma4 {
            let head_dim = config.head_dim();
            // Full context support. For head_dim=256, max_pos=262144:
            // 262144 * 128 * 4 bytes * 2 (cos+sin) ≈ 256 MB — shared across all layers.
            let max_rope_len = config.max_position_embeddings;
            eprintln!(
                "  building shared RoPE cache (head_dim={}, max_pos={}, theta={:.0})",
                head_dim, max_rope_len, config.rope_theta,
            );
            let (cos, sin) = super::attention::build_rope_cache(
                head_dim,
                max_rope_len,
                config.rope_theta,
                device,
            )?;
            Some(Arc::new((cos, sin)))
        } else if arch == Architecture::Gemma4 {
            eprintln!("  Gemma4: per-layer RoPE (dual theta + partial rotation)");
            None
        } else {
            None
        };

        // 8. Stream layers: load each layer's tensors, build layer, drop transients
        let kv_config = hooks.kv_compression.as_ref();
        let mlp_config = hooks.mixed_mlp.as_ref();

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let layer_full_prefix = format!("{}.{}.{}", model_prefix, layer_prefix, i);
            let layer = DecoderLayer::load_packed(
                &layer_full_prefix,
                &config,
                i,
                kv_config,
                mlp_config,
                shared_rope.clone(),
                device,
                &load_linear,
                &load_one,
            )?;
            layers.push(layer);

            if (i + 1) % 8 == 0 || i + 1 == config.num_hidden_layers {
                eprintln!("  layers: {}/{}", i + 1, config.num_hidden_layers,);
            }
        }

        // mmap is dropped here (end of load_packed scope)
        eprintln!("  model loaded — streaming complete");

        // PLE loading from packed format
        let ple_dim = config.ple_dim();
        let (ple_embed, ple_projection, ple_projection_norm) = if ple_dim > 0 {
            let total_ple = config.num_hidden_layers * ple_dim;
            let ple_embed_name = format!("{}.embed_tokens_per_layer.weight", model_prefix);
            let ple_emb = load_one(&ple_embed_name)
                .ok()
                .map(|w| Embedding::new(w, total_ple));
            let ple_proj = load_packed_linear(
                model_prefix,
                &["per_layer_model_projection"],
                config.hidden_size,
                total_ple,
                &tensor_index,
                &manifest,
                &bin_file,
                device,
            )
            .ok();
            let ple_norm = load_rms_norm_packed(
                &format!("{}.per_layer_projection_norm", model_prefix),
                config.norm_eps(),
                &load_one,
            )
            .ok()
            .map(NormLayer::Rms);
            if ple_emb.is_some() {
                eprintln!("  PLE: active (dim={ple_dim}, packed)");
            }
            (ple_emb, ple_proj, ple_norm)
        } else {
            (None, None, None)
        };
        // per_layer_input_scale = 1/sqrt(2) ≈ 0.7071 (Gemma 4 spec)
        let ple_input_scale = if ple_dim > 0 {
            1.0 / 2.0_f64.sqrt()
        } else {
            1.0
        };

        // Parse coherence hooks from runtime_hooks.json
        let coh = hooks.coherence.as_ref();
        let coherence_early_exit_tau = coh.map_or(0.0, |c| c.early_exit_tau);
        let coherence_early_exit_min_layer = coh
            .and_then(|c| c.early_exit_min_layer)
            .unwrap_or(config.num_hidden_layers / 3);
        let draft_layers = coh.map_or(0, |c| c.draft_layers);
        let spec_tokens = coh.and_then(|c| c.spec_tokens).unwrap_or(4);

        if coherence_early_exit_tau > 0.0 {
            eprintln!(
                "  coherence early exit: tau={:.4}, min_layer={}",
                coherence_early_exit_tau, coherence_early_exit_min_layer
            );
        }
        if draft_layers > 0 {
            eprintln!(
                "  self-speculative: draft_layers={}, spec_tokens={}",
                draft_layers, spec_tokens
            );
        }

        Ok(Self {
            embed_tokens,
            position_embeddings,
            layers,
            norm,
            lm_head,
            config,
            clr_meta,
            ple_embed,
            ple_projection,
            ple_projection_norm,
            ple_dim,
            ple_input_scale,
            coherence_early_exit_tau,
            coherence_early_exit_min_layer,
            draft_layers,
            spec_tokens,
        })
    }

    // ------------------------------------------------------------------
    // Safetensors loader (original path)
    // ------------------------------------------------------------------

    /// Load from standard HuggingFace safetensors format.
    fn load_safetensors(model_path: &str, device: &Device) -> Result<Self> {
        let base = Path::new(model_path);

        // Find and load safetensors files
        let safetensor_files = find_safetensor_files(base)?;
        anyhow::ensure!(
            !safetensor_files.is_empty(),
            "no safetensors files found in {}",
            model_path
        );

        // Load with F16 default. Norms are stored as F32 in the safetensors
        // (pre-converted by the export script), and candle mmap preserves the
        // stored dtype for each tensor individually.
        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&safetensor_files, DType::F16, device)? };

        Self::build_from_vb(model_path, vb, device)
    }

    // ------------------------------------------------------------------
    // Shared model construction from VarBuilder
    // ------------------------------------------------------------------

    /// Construct the transformer from a VarBuilder (shared by packed and safetensors paths).
    fn build_from_vb(model_path: &str, vb: VarBuilder<'_>, device: &Device) -> Result<Self> {
        let base = Path::new(model_path);

        // 1. Load config.json
        let config_path = base.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let config: ModelConfig =
            serde_json::from_str(&config_str).with_context(|| "parsing config.json")?;

        let arch = config.architecture();

        // 2. Load optional CLR metadata
        let clr_meta_path = base.join("clr_meta.json");
        let clr_meta: Option<ClrMeta> = if clr_meta_path.exists() {
            let s = std::fs::read_to_string(&clr_meta_path)?;
            Some(serde_json::from_str(&s)?)
        } else {
            None
        };

        // 3. Load optional runtime hooks
        let hooks_path = base.join("runtime_hooks.json");
        let hooks: RuntimeHooks = if hooks_path.exists() {
            let s = std::fs::read_to_string(&hooks_path)?;
            serde_json::from_str(&s)?
        } else {
            RuntimeHooks::default()
        };

        // 4. Build model -- weight prefix depends on architecture
        let (model_prefix, layer_prefix) = match arch {
            Architecture::Gpt2 => ("transformer", "h"),
            Architecture::Qwen3_5 => ("model.language_model", "layers"),
            _ => ("model", "layers"),
        };
        let model_vb = vb.pp(model_prefix);

        // Qwen3.5 also needs a fallback: try model.language_model first,
        // but if embed_tokens isn't found there, fall back to model.
        // We handle this below when loading embed_tokens.

        // Embed tokens
        let embed_name = match arch {
            Architecture::Gpt2 => "wte",
            _ => "embed_tokens",
        };
        let embed_tokens = candle_nn::embedding(
            config.vocab_size,
            config.hidden_size,
            model_vb.pp(embed_name),
        )?;

        // Learned position embeddings (GPT-2 only)
        let position_embeddings = match arch {
            Architecture::Gpt2 => {
                let wpe = candle_nn::embedding(
                    config.max_position_embeddings,
                    config.hidden_size,
                    model_vb.pp("wpe"),
                )?;
                Some(wpe)
            }
            _ => None,
        };

        let kv_config = hooks.kv_compression.as_ref();
        let mlp_config = hooks.mixed_mlp.as_ref();

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let layer_vb = model_vb.pp(&format!("{}.{}", layer_prefix, i));
            let layer = DecoderLayer::load(layer_vb, &config, i, kv_config, mlp_config, device)?;
            layers.push(layer);
        }

        // Final normalization
        let eps = config.norm_eps();
        let norm = match arch {
            Architecture::Gpt2 => {
                let ln = LayerNorm::load(model_vb.pp("ln_f"), config.hidden_size, eps)?;
                NormLayer::Layer(ln)
            }
            _ => {
                let rms = RmsNorm::load(model_vb.pp("norm"), config.hidden_size, eps)?;
                NormLayer::Rms(rms)
            }
        };

        // lm_head: try loading separately, fall back to tied embeddings
        let tie = config.tie_word_embeddings.unwrap_or(false);
        let lm_head = if tie {
            let embed_weight = embed_tokens.embeddings().clone();
            RuntimeLinear::from_weights(embed_weight, None)?
        } else if let Ok(l) =
            candle_nn::linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))
        {
            RuntimeLinear::from_linear(l)?
        } else {
            // lm_head not found — assume tied embeddings (common for GPT-2, SmolLM2)
            eprintln!("  lm_head: tied to embed_tokens");
            let embed_weight = embed_tokens.embeddings().clone();
            RuntimeLinear::from_weights(embed_weight, None)?
        };

        // Per-Layer Embeddings (Gemma 4 E4B/E2B)
        let ple_dim = config.ple_dim();
        let ple_embed = if ple_dim > 0 {
            let total_ple = config.num_hidden_layers * ple_dim;
            candle_nn::embedding(
                config.vocab_size,
                total_ple,
                model_vb.pp("embed_tokens_per_layer"),
            )
            .ok()
        } else {
            None
        };
        let ple_projection = if ple_dim > 0 {
            let total_ple = config.num_hidden_layers * ple_dim;
            try_load_linear(
                &model_vb,
                &["per_layer_model_projection"],
                config.hidden_size,
                total_ple,
            )
            .ok()
        } else {
            None
        };
        let ple_projection_norm = if ple_dim > 0 {
            RmsNorm::load(
                model_vb.pp("per_layer_projection_norm"),
                ple_dim,
                config.norm_eps(),
            )
            .ok()
            .map(NormLayer::Rms)
        } else {
            None
        };
        // per_layer_input_scale = 1/sqrt(2) ≈ 0.7071 (Gemma 4 spec)
        let ple_input_scale = if ple_dim > 0 {
            1.0 / 2.0_f64.sqrt()
        } else {
            1.0
        };
        if ple_embed.is_some() {
            eprintln!("  PLE: active (dim={ple_dim}, input_scale={ple_input_scale:.4})");
        }

        // Parse coherence hooks from runtime_hooks.json
        let coh = hooks.coherence.as_ref();
        let coherence_early_exit_tau = coh.map_or(0.0, |c| c.early_exit_tau);
        let coherence_early_exit_min_layer = coh
            .and_then(|c| c.early_exit_min_layer)
            .unwrap_or(config.num_hidden_layers / 3);
        let draft_layers = coh.map_or(0, |c| c.draft_layers);
        let spec_tokens = coh.and_then(|c| c.spec_tokens).unwrap_or(4);

        if coherence_early_exit_tau > 0.0 {
            eprintln!(
                "  coherence early exit: tau={:.4}, min_layer={}",
                coherence_early_exit_tau, coherence_early_exit_min_layer
            );
        }
        if draft_layers > 0 {
            eprintln!(
                "  self-speculative: draft_layers={}, spec_tokens={}",
                draft_layers, spec_tokens
            );
        }

        Ok(Self {
            embed_tokens,
            position_embeddings,
            layers,
            norm,
            lm_head,
            config,
            clr_meta,
            ple_embed,
            ple_projection,
            ple_projection_norm,
            ple_dim,
            ple_input_scale,
            coherence_early_exit_tau,
            coherence_early_exit_min_layer,
            draft_layers,
            spec_tokens,
        })
    }

    /// Full forward pass: embedding -> layers -> norm -> lm_head.
    ///
    /// `input_ids`: shape `[1, seq_len]` (u32 token IDs)
    /// `pos`: starting position for RoPE / KV cache
    ///
    /// Returns logits of shape `[1, seq_len, vocab_size]`.
    pub fn forward(&mut self, input_ids: &Tensor, pos: usize) -> Result<Tensor> {
        self.forward_layers(input_ids, pos, self.layers.len())
    }

    /// Forward through only the first `n_layers` layers.
    /// Used by self-speculative decoding (draft model = first N layers).
    pub fn forward_layers(
        &mut self,
        input_ids: &Tensor,
        pos: usize,
        n_layers: usize,
    ) -> Result<Tensor> {
        let mut h = self.embed_tokens.forward(input_ids)?;

        // Gemma 4: scale embeddings by sqrt(hidden_size)
        let embed_scale = self.config.embed_scale();
        if embed_scale != 1.0 {
            h = (h * embed_scale)?;
        }

        // Add learned position embeddings (GPT-2)
        if let Some(ref wpe) = self.position_embeddings {
            let seq_len = input_ids.dim(1)?;
            let position_ids: Vec<u32> = (pos as u32..(pos + seq_len) as u32).collect();
            let position_ids =
                Tensor::new(position_ids.as_slice(), input_ids.device())?.unsqueeze(0)?;
            let pos_embeds = wpe.forward(&position_ids)?;
            h = (&h + &pos_embeds)?;
        }

        // Compute PLE inputs if active (Gemma 4 E4B/E2B)
        //
        // Gemma 4 PLE computation:
        //   ple_raw = embed_tokens_per_layer(input_ids)   → [batch, seq, n_layers * ple_dim]
        //   ple_proj = projection(hidden) * (1/sqrt(hidden_size))
        //   ple_proj = norm(ple_proj)
        //   combined = (ple_proj + ple_raw) * (1/sqrt(2))
        let ple_per_layer = if self.ple_dim > 0 {
            if let (Some(ref ple_embed), Some(ref ple_proj)) =
                (&self.ple_embed, &self.ple_projection)
            {
                // PLE embedding: input_ids → [batch, seq, n_layers * ple_dim]
                let ple_raw = ple_embed.forward(input_ids)?;
                let n_layers_total = self.config.num_hidden_layers;
                let ple_dim = self.ple_dim;

                // PLE projection from main embeddings, scaled by 1/sqrt(hidden_size)
                let projection_scale = 1.0 / (self.config.hidden_size as f64).sqrt();
                let ple_proj_out = (ple_proj.forward(&h)? * projection_scale)?;

                // Reshape to [batch, seq, n_layers, ple_dim]
                let (batch, seq, _) = h.dims3()?;
                let ple_raw = ple_raw.reshape((batch, seq, n_layers_total, ple_dim))?;
                let ple_proj_out = ple_proj_out.reshape((batch, seq, n_layers_total, ple_dim))?;

                // Normalize projection
                let ple_proj_normed = if let Some(ref norm) = self.ple_projection_norm {
                    norm.forward(&ple_proj_out)?
                } else {
                    ple_proj_out
                };

                // Combine: (projection + embedding) * per_layer_input_scale
                // per_layer_input_scale = 1/sqrt(2) ≈ 0.7071
                let input_scale = self.ple_input_scale;
                let combined = ((&ple_proj_normed + &ple_raw)? * input_scale)?;
                Some(combined)
            } else {
                None
            }
        } else {
            None
        };

        // Coherence-guided early exit parameters
        let early_exit_tau = self.coherence_early_exit_tau;
        let early_exit_min = self.coherence_early_exit_min_layer;

        let n = n_layers.min(self.layers.len());
        for i in 0..n {
            let h_prev = if early_exit_tau > 0.0 && i >= early_exit_min {
                Some(h.clone())
            } else {
                None
            };

            // Extract per-layer PLE slice if available
            let ple_slice = ple_per_layer.as_ref().map(|ple| {
                // ple shape: [batch, seq, n_layers, ple_dim] → narrow layer i
                ple.narrow(2, i, 1).unwrap().squeeze(2).unwrap()
            });

            h = self.layers[i]
                .forward_with_ple(&h, pos, ple_slice.as_ref())
                .map_err(|e| {
                    anyhow::anyhow!(
                        "layer {} forward failed (input dtype={:?}): {}",
                        i,
                        h.dtype(),
                        e
                    )
                })?;

            // Coherence early exit: if hidden state has converged (cosine sim > 1 - tau),
            // remaining layers are in the frozen phase — skip them.
            if let Some(h_prev) = h_prev {
                if self.check_early_exit(&h_prev, &h, early_exit_tau)? {
                    // Still need to process remaining layers for KV cache consistency
                    // during prefill, but can skip during single-token decode.
                    let seq_len = h.dim(1)?;
                    if seq_len == 1 {
                        // Single-token decode: safe to early exit
                        break;
                    }
                }
            }
        }

        h = self.norm.forward(&h)?;

        // Only compute logits for the last token (optimization for decode)
        let seq_len = h.dim(1)?;
        let last_hidden = h.narrow(1, seq_len - 1, 1)?;
        let mut logits = self.lm_head.forward(&last_hidden)?;

        // Gemma 4: final logit softcapping — tanh(logits / cap) * cap
        if let Some(cap) = self.config.final_logit_softcapping {
            logits = ((logits / cap)?.tanh()? * cap)?;
        }

        Ok(logits)
    }

    /// Check if hidden states have converged (BKT frozen phase).
    /// Returns true when cosine similarity > 1 - tau.
    fn check_early_exit(&self, h_prev: &Tensor, h_curr: &Tensor, tau: f64) -> Result<bool> {
        // Compute cosine similarity on last token only (fast)
        let seq_len = h_prev.dim(1)?;
        let a = h_prev.narrow(1, seq_len - 1, 1)?.squeeze(1)?;
        let b = h_curr.narrow(1, seq_len - 1, 1)?.squeeze(1)?;

        let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()? as f64;
        let na = (&a * &a)?.sum_all()?.to_scalar::<f32>()?.sqrt() as f64;
        let nb = (&b * &b)?.sum_all()?.to_scalar::<f32>()?.sqrt() as f64;

        let cos_sim = if na > 1e-8 && nb > 1e-8 {
            dot / (na * nb)
        } else {
            0.0
        };
        Ok(cos_sim > 1.0 - tau)
    }

    /// Reset all KV caches for a new sequence.
    pub fn clear_kv_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.clear_cache();
        }
    }

    /// Print model summary.
    pub fn summary(&self) {
        let arch = self.config.architecture();
        println!("Architecture: {:?}", arch);
        println!(
            "Model: {} layers, hidden={}, heads={} (kv={}), vocab={}",
            self.config.num_hidden_layers,
            self.config.hidden_size,
            self.config.num_attention_heads,
            self.config.n_kv_heads(),
            self.config.vocab_size,
        );
        println!(
            "  head_dim={}, intermediate={}, max_pos={}",
            self.config.head_dim(),
            self.config.intermediate_size,
            self.config.max_position_embeddings,
        );
        println!(
            "  tau={:.6}, rope_theta={:.0}",
            self.config.tau(),
            self.config.rope_theta,
        );
        if let Some(ref meta) = self.clr_meta {
            println!(
                "  CLR: pipeline={}, source={}, tau={:.6}, stages={}",
                meta.pipeline_version, meta.source_model, meta.tau, meta.stages_applied,
            );
        } else {
            println!("  CLR: no clr_meta.json (vanilla model)");
        }
        if self.position_embeddings.is_some() {
            println!("  Position encoding: learned (absolute)");
        } else {
            println!(
                "  Position encoding: RoPE (theta={:.0})",
                self.config.rope_theta
            );
        }
        if let Some(tie) = self.config.tie_word_embeddings {
            if tie {
                println!("  lm_head: tied to embed_tokens");
            }
        }
        if arch == Architecture::Qwen3_5 {
            let n_sa = (0..self.config.num_hidden_layers)
                .filter(|i| self.config.is_self_attn_layer(*i))
                .count();
            let n_la = self.config.num_hidden_layers - n_sa;
            println!(
                "  Hybrid: {} self-attn + {} linear-attn (SSM) layers",
                n_sa, n_la
            );
            if let Some(interval) = self.config.full_attention_interval {
                println!("  full_attention_interval={}", interval);
            }
        }
        if arch == Architecture::Gemma4 {
            let n_full = (0..self.config.num_hidden_layers)
                .filter(|i| self.config.is_full_attention_layer(*i))
                .count();
            let n_sliding = self.config.num_hidden_layers - n_full;
            println!(
                "  Gemma4: {} full-attention + {} sliding-window layers",
                n_full, n_sliding
            );
            println!(
                "  embed_scale={:.4}, softcap={:?}, sliding_window={:?}",
                self.config.embed_scale(),
                self.config.final_logit_softcapping,
                self.config.sliding_window,
            );
            if self.ple_dim > 0 {
                println!(
                    "  PLE: dim={}, input_scale={:.4}",
                    self.ple_dim, self.ple_input_scale
                );
            }
        }
    }
}

/// Read `size` bytes from a file at `offset` using pread (no mmap needed).
#[cfg(unix)]
fn pread_bytes(file: &std::fs::File, offset: usize, size: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; size];
    file.read_exact_at(&mut buf, offset as u64)
        .with_context(|| format!("pread at offset {} size {}", offset, size))?;
    Ok(buf)
}

/// Decode a single tensor from the packed binary using pread (no mmap).
///
/// Reads only the exact bytes needed for this tensor from disk.
/// Supports float16, int8 (dequantized to f16), RHT (dequantized to f16),
/// and float32 (converted to f16) formats.
fn decode_packed_tensor_pread(
    entry: &PackedTensorEntry,
    file: &std::fs::File,
    entry_idx: usize,
    device: &Device,
) -> Result<Tensor> {
    match entry.dtype.as_str() {
        "float16" | "fp16" | "f16" => {
            let bytes = pread_bytes(file, entry.offset, entry.size)?;
            assert!(
                bytes.len() % 2 == 0,
                "float16 tensor {} has odd byte count",
                entry.name
            );
            let f16_slice: &[f16] = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const f16, bytes.len() / 2)
            };
            // from_vec takes ownership — need a Vec, not a slice
            let f16_vec: Vec<f16> = f16_slice.to_vec();
            // Drop the raw bytes buffer before creating the device tensor
            drop(bytes);
            Ok(Tensor::from_vec(f16_vec, entry.shape.as_slice(), device)?)
        }
        "int8" | "i8" => {
            let scale_offset = entry.scale_offset.ok_or_else(|| {
                anyhow::anyhow!("int8 tensor {} missing scale_offset", entry.name)
            })?;
            let scale_size = entry
                .scale_size
                .ok_or_else(|| anyhow::anyhow!("int8 tensor {} missing scale_size", entry.name))?;

            let int8_bytes = pread_bytes(file, entry.offset, entry.size)?;
            let scale_bytes = pread_bytes(file, scale_offset, scale_size)?;

            let int8_data: &[i8] = unsafe {
                std::slice::from_raw_parts(int8_bytes.as_ptr() as *const i8, int8_bytes.len())
            };
            assert!(
                scale_bytes.len() % 2 == 0,
                "int8 scales for {} have odd byte count",
                entry.name
            );
            let scales: &[f16] = unsafe {
                std::slice::from_raw_parts(
                    scale_bytes.as_ptr() as *const f16,
                    scale_bytes.len() / 2,
                )
            };

            let rows = entry.shape[0];
            let cols = entry.shape[1];
            assert_eq!(
                int8_data.len(),
                rows * cols,
                "int8 tensor {} shape mismatch",
                entry.name
            );
            assert_eq!(
                scales.len(),
                rows,
                "int8 tensor {} scale count mismatch",
                entry.name
            );

            // Dequantize int8 → f16 directly
            let mut f16_data = vec![f16::from_f32(0.0); rows * cols];
            for i in 0..rows {
                let s_f32 = scales[i].to_f32();
                let row_start = i * cols;
                for j in 0..cols {
                    f16_data[row_start + j] =
                        f16::from_f32(int8_data[row_start + j] as f32 * s_f32);
                }
            }
            // Drop source buffers before creating device tensor
            drop(int8_bytes);
            drop(scale_bytes);
            Ok(Tensor::from_vec(f16_data, &[rows, cols], device)?)
        }
        dtype if dtype.starts_with("rht") => {
            let rht_bits: usize = dtype
                .trim_start_matches("rht")
                .trim_end_matches("bit")
                .parse()
                .unwrap_or(5);

            let scale_offset = entry
                .scale_offset
                .ok_or_else(|| anyhow::anyhow!("rht tensor {} missing scale_offset", entry.name))?;
            let scale_size = entry
                .scale_size
                .ok_or_else(|| anyhow::anyhow!("rht tensor {} missing scale_size", entry.name))?;

            let rows = entry.shape[0];
            let cols = entry.shape[1];
            let packed_bytes = pread_bytes(file, entry.offset, entry.size)?;
            let scale_bytes = pread_bytes(file, scale_offset, scale_size)?;
            let scales: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    scale_bytes.as_ptr() as *const f32,
                    scale_bytes.len() / 4,
                )
            };

            let rht_seed = entry.seed.unwrap_or(42 + entry_idx as u64);
            let rht = crate::quantize::tq3::RhtTensor {
                data: packed_bytes,
                scales: scales.to_vec(),
                shape: (rows, cols),
                block_size: 32,
                bits: rht_bits,
                seed: rht_seed,
            };

            let codebook = crate::quantize::tq3::build_rht_codebook(rht_bits);
            let f32_data = crate::quantize::tq3::dequantize_rht(&rht, &codebook);
            // Convert to f16 for memory efficiency
            let f16_data: Vec<f16> = f32_data.iter().map(|&v| f16::from_f32(v)).collect();
            drop(f32_data);
            drop(scale_bytes);
            Ok(Tensor::from_vec(f16_data, &[rows, cols], device)?)
        }
        "float32" | "fp32" | "f32" => {
            let bytes = pread_bytes(file, entry.offset, entry.size)?;
            assert!(
                bytes.len() % 4 == 0,
                "float32 tensor {} has non-aligned byte count",
                entry.name
            );
            let f32_slice: &[f32] = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4)
            };
            // Convert to f16 for memory efficiency
            let f16_data: Vec<f16> = f32_slice.iter().map(|&v| f16::from_f32(v)).collect();
            drop(bytes);
            Ok(Tensor::from_vec(f16_data, entry.shape.as_slice(), device)?)
        }
        other => {
            anyhow::bail!(
                "unsupported dtype '{}' for tensor {} in packed manifest",
                other,
                entry.name
            );
        }
    }
}

fn load_packed_linear(
    prefix: &str,
    names: &[&str],
    in_d: usize,
    out_d: usize,
    tensor_index: &HashMap<String, usize>,
    manifest: &PackedManifest,
    file: &std::fs::File,
    device: &Device,
) -> Result<RuntimeLinear> {
    fn prefer_native_packed_i8(prefix: &str, name: &str) -> bool {
        let enable_qkv = std::env::var("CLR_QKV_CONV_METAL")
            .map(|value| value != "0")
            .unwrap_or(true);
        prefix.contains(".linear_attn") && matches!(name, "in_proj_a" | "in_proj_b" | "in_proj_z")
            || (enable_qkv && prefix.contains(".linear_attn") && name == "in_proj_qkv")
    }

    for name in names {
        let base = format!("{prefix}.{name}");
        let weight_name = format!("{base}.weight");
        let Some(&idx) = tensor_index.get(&weight_name) else {
            continue;
        };
        let entry = &manifest.tensors[idx];
        let bias = tensor_index
            .get(&format!("{base}.bias"))
            .map(|&bias_idx| {
                decode_packed_tensor_pread(&manifest.tensors[bias_idx], file, bias_idx, device)
            })
            .transpose()?;

        let dims = entry.shape.as_slice();
        if dims == [out_d, in_d] {
            if matches!(entry.dtype.as_str(), "int8" | "i8") {
                if let (Some(scale_offset), Some(scale_size)) =
                    (entry.scale_offset, entry.scale_size)
                {
                    let int8_bytes = pread_bytes(file, entry.offset, entry.size)?;
                    let scale_bytes = pread_bytes(file, scale_offset, scale_size)?;
                    if prefer_native_packed_i8(prefix, name) {
                        if let Some(linear) = RuntimeLinear::try_from_clr_packed_i8_native(
                            int8_bytes.clone(),
                            scale_bytes.clone(),
                            out_d,
                            in_d,
                            bias.clone(),
                            device,
                        )? {
                            return Ok(linear);
                        }
                    }
                    if let Ok(linear) = RuntimeLinear::from_clr_packed_i8(
                        int8_bytes,
                        scale_bytes,
                        out_d,
                        in_d,
                        bias.clone(),
                        device,
                    ) {
                        return Ok(linear);
                    }
                }
            }
            let weight = decode_packed_tensor_pread(entry, file, idx, device)?;
            return RuntimeLinear::from_weights(weight, bias);
        }
        if dims == [in_d, out_d] {
            let weight = decode_packed_tensor_pread(entry, file, idx, device)?
                .t()?
                .contiguous()?;
            return RuntimeLinear::from_weights(weight, bias);
        }
    }
    anyhow::bail!("could not load packed linear from any of: {:?}", names)
}

/// Find all safetensors files in a directory.
fn find_safetensor_files(base: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(base)?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    files.sort();
    Ok(files)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_safetensor_files_empty_dir() {
        let dir = std::env::temp_dir().join("clr_test_empty_st");
        let _ = std::fs::create_dir_all(&dir);
        let files = find_safetensor_files(&dir).unwrap();
        assert!(files.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
