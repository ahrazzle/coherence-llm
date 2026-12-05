//! Multi-head attention with RoPE and inline RR KV-cache compression.
//!
//! Supports multiple projection styles:
//!   - Separate Q/K/V projections (LLaMA, Qwen3-8B, Mistral, Phi3)
//!   - Fused QKV projection (some Qwen variants)
//!   - GPT-2 style c_attn (Q+K+V concatenated, with bias, Conv1D-shaped)
//!
//! And multiple position encoding schemes:
//!   - RoPE (LLaMA, Qwen, Phi, Mistral)
//!   - Learned position embeddings (GPT-2)
//!
//! When CLR analysis identifies a layer's KV cache as low-coherence, the
//! K and V projections are quantized via random-rotation + Lloyd-Max scalar
//! quantization before being stored in the cache.  This happens inline in the
//! forward pass -- no hooks, no copies.

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::kv_cache::{Cache, KvCache};
use candle_nn::VarBuilder;
use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "metal")]
use super::packed_kv_metal::PackedKvMetalKernels;
use super::runtime_linear::RuntimeLinear;
use crate::config::{Architecture, KvHookConfig, ModelConfig};
use crate::quantize::codebook_sidecar::load_codebook_sidecar;
use crate::quantize::lloyd_max;
use crate::quantize::rr_kv;

// ---------------------------------------------------------------------------
// RmsNorm (shared helper)
// ---------------------------------------------------------------------------

/// RMS Layer Normalization.
#[derive(Debug)]
pub struct RmsNorm {
    weight: Tensor,
    weight_f32: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn load(vb: VarBuilder, size: usize, eps: f64) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        let weight_f32 = weight.to_dtype(DType::F32)?;
        Ok(Self {
            weight,
            weight_f32,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let variance = x.sqr()?.mean_keepdim(D::Minus1)?;
        let x_normed = x.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let out = x_normed.broadcast_mul(&self.weight_f32)?;
        Ok(out.to_dtype(dtype)?)
    }

    pub fn weight_f32(&self) -> &Tensor {
        &self.weight_f32
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }
}

pub(crate) fn load_rms_norm_packed<T>(prefix: &str, eps: f64, load_tensor: &T) -> Result<RmsNorm>
where
    T: Fn(&str) -> Result<Tensor>,
{
    let weight = load_tensor(&format!("{prefix}.weight"))?;
    let weight_f32 = weight.to_dtype(DType::F32)?;
    Ok(RmsNorm {
        weight,
        weight_f32,
        eps,
    })
}

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------

/// Standard Layer Normalization (GPT-2, OPT).
#[derive(Debug)]
pub struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl LayerNorm {
    pub fn load(vb: VarBuilder, size: usize, eps: f64) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        let bias = vb.get(size, "bias")?;
        Ok(Self { weight, bias, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let mean = x.mean_keepdim(D::Minus1)?;
        let x_centered = x.broadcast_sub(&mean)?;
        let var = x_centered.sqr()?.mean_keepdim(D::Minus1)?;
        let x_normed = x_centered.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let out = x_normed
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?
            .broadcast_add(&self.bias.to_dtype(DType::F32)?)?;
        Ok(out.to_dtype(dtype)?)
    }
}

pub(crate) fn load_layer_norm_packed<T>(
    prefix: &str,
    eps: f64,
    load_tensor: &T,
) -> Result<LayerNorm>
where
    T: Fn(&str) -> Result<Tensor>,
{
    let weight = load_tensor(&format!("{prefix}.weight"))?;
    let bias = load_tensor(&format!("{prefix}.bias"))?;
    Ok(LayerNorm { weight, bias, eps })
}

// ---------------------------------------------------------------------------
// NormLayer -- enum dispatch
// ---------------------------------------------------------------------------

/// Normalization layer: either RMSNorm or LayerNorm.
pub enum NormLayer {
    Rms(RmsNorm),
    Layer(LayerNorm),
}

impl NormLayer {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(n) => n.forward(x),
            Self::Layer(n) => n.forward(x),
        }
    }
}

// ---------------------------------------------------------------------------
// QKV Projection styles
// ---------------------------------------------------------------------------

/// How Q, K, V projections are organized in the model weights.
pub enum QkvProjection {
    /// Separate Q, K, V projections (LLaMA, Qwen3-8B, Mistral, Phi3).
    Separate {
        q_proj: RuntimeLinear,
        k_proj: RuntimeLinear,
        v_proj: RuntimeLinear,
    },
    /// Fused QKV projection (some Qwen variants).
    Fused { qkv_proj: RuntimeLinear },
    /// GPT-2 style c_attn (Q+K+V concatenated, with bias, Conv1D-shaped).
    Gpt2CAttn {
        c_attn: RuntimeLinear, // out_features = 3 * hidden_size
    },
}

// ---------------------------------------------------------------------------
// Position encoding
// ---------------------------------------------------------------------------

/// Position encoding strategy.
pub enum PositionEncoding {
    /// Rotary position embeddings (full head_dim rotation).
    Rope {
        cos_cache: Tensor,
        sin_cache: Tensor,
    },
    /// Partial rotary position embeddings (Gemma 4 full-attention layers).
    /// Only the first `rotary_dim` dimensions get RoPE; the rest pass through.
    PartialRope {
        cos_cache: Tensor,
        sin_cache: Tensor,
        rotary_dim: usize,
    },
    /// Learned absolute position embeddings (GPT-2).
    /// The actual embedding addition happens at the transformer level;
    /// attention just needs to know NOT to apply RoPE.
    Learned,
    /// No position encoding in attention (placeholder).
    None,
}

#[derive(Debug, Clone)]
struct PackedKvCache4 {
    k_codes: Cache,
    k_scales: Cache,
    v_codes: Cache,
    v_scales: Cache,
    combined_codes: Cache,
    combined_scales: Cache,
}

impl PackedKvCache4 {
    fn new(chunk_len: usize) -> Self {
        Self {
            // Packed KV caches are seq-major so the live prefix is contiguous.
            k_codes: Cache::new(0, chunk_len),
            k_scales: Cache::new(0, chunk_len),
            v_codes: Cache::new(0, chunk_len),
            v_scales: Cache::new(0, chunk_len),
            combined_codes: Cache::new(0, chunk_len),
            combined_scales: Cache::new(0, chunk_len),
        }
    }

    fn reset(&mut self) {
        self.k_codes.reset();
        self.k_scales.reset();
        self.v_codes.reset();
        self.v_scales.reset();
        self.combined_codes.reset();
        self.combined_scales.reset();
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Multi-head attention with GQA support and optional RR KV compression.
pub struct Attention {
    qkv: QkvProjection,
    o_proj: RuntimeLinear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    // QK-Norm: RMSNorm on Q and K after projection, before RoPE (Qwen3)
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    // Position encoding
    pos_enc: PositionEncoding,
    // KV cache (grows along sequence dimension)
    kv_cache: KvCache,
    packed_kv_cache: Option<PackedKvCache4>,
    #[cfg(feature = "metal")]
    packed_kv_metal: Option<PackedKvMetalKernels>,
    // CLR: KV compression (16 = no compression)
    kv_k_bits: usize,
    kv_v_bits: usize,
    kv_v_residual: bool,
    kv_quant_after: usize,
    // Rotation matrix + codebooks for RR compression (None when bits == 16).
    // These stay as tensors on the target device to avoid CPU round-trips at decode time.
    rr_pi: Option<Tensor>,
    rr_pi_t: Option<Tensor>,
    rr_k_codebook: Option<Tensor>,
    rr_v_codebook: Option<Tensor>,
    // Sliding window attention (Gemma 4 sliding layers). None = full attention.
    sliding_window: Option<usize>,
    // Attention scale factor. Default: 1/sqrt(head_dim). Gemma 4: 1/sqrt(query_pre_attn_scalar).
    attn_scale: f64,
}

impl Attention {
    /// Load attention weights and pre-compute RoPE cache.
    pub fn load(
        vb: VarBuilder,
        cfg: &ModelConfig,
        layer_idx: usize,
        kv_config: Option<&KvHookConfig>,
        device: &Device,
    ) -> Result<Self> {
        Self::load_with_rope(vb, cfg, layer_idx, kv_config, None, device)
    }

    /// Load attention weights, optionally sharing a pre-built RoPE cache.
    ///
    /// When `shared_rope` is `Some`, uses the shared (cos, sin) tensors instead
    /// of allocating per-layer. This saves ~256MB per layer for large context models.
    pub fn load_with_rope(
        vb: VarBuilder,
        cfg: &ModelConfig,
        layer_idx: usize,
        kv_config: Option<&KvHookConfig>,
        shared_rope: Option<Arc<(Tensor, Tensor)>>,
        device: &Device,
    ) -> Result<Self> {
        let arch = cfg.architecture();
        let cfg_n_heads = cfg.num_attention_heads;
        let cfg_n_kv_heads = cfg.n_kv_heads();
        let head_dim = cfg.head_dim();
        let hidden = cfg.hidden_size;

        // --- Load QKV projections based on architecture ---
        // Returns actual head counts (may differ from config for hybrid attention layers)
        let (qkv, n_heads, n_kv_heads) =
            Self::load_qkv(&vb, arch, hidden, cfg_n_heads, cfg_n_kv_heads, head_dim)?;

        if n_heads != cfg_n_heads {
            eprintln!("    L{layer_idx}: hybrid attention — {n_heads} Q heads, {n_kv_heads} KV heads (config: {cfg_n_heads}/{cfg_n_kv_heads})");
        }

        // --- Load output projection ---
        let o_proj = match arch {
            Architecture::Gpt2 => try_load_linear(&vb, &["c_proj"], n_heads * head_dim, hidden)?,
            _ => try_load_linear(&vb, &["o_proj"], n_heads * head_dim, hidden)?,
        };

        // --- QK-Norm (Qwen3: RMSNorm on Q and K per-head before RoPE) ---
        let q_norm = RmsNorm::load(vb.pp("q_norm"), head_dim, cfg.norm_eps()).ok();
        let k_norm = RmsNorm::load(vb.pp("k_norm"), head_dim, cfg.norm_eps()).ok();
        if q_norm.is_some() {
            eprintln!("    L{layer_idx}: QK-norm loaded (head_dim={head_dim})");
        }

        // --- Position encoding ---
        let pos_enc = match arch {
            Architecture::Gpt2 => PositionEncoding::Learned,
            Architecture::Gemma4 => {
                // Gemma 4 dual RoPE: each layer gets its own RoPE config
                let layer_theta = cfg.rope_theta_for_layer(layer_idx);
                let partial = cfg.partial_rotary_factor_for_layer(layer_idx);
                let max_pos = cfg.max_position_embeddings;
                if partial < 1.0 {
                    // Full-attention layer: partial RoPE (only first 25% of head_dim rotated)
                    let rotary_dim = (head_dim as f64 * partial).round() as usize;
                    let (cos_cache, sin_cache) =
                        build_rope_cache(rotary_dim, max_pos, layer_theta, device)?;
                    eprintln!("    L{layer_idx}: partial RoPE (rotary_dim={rotary_dim}/{head_dim}, theta={layer_theta:.0})");
                    PositionEncoding::PartialRope {
                        cos_cache,
                        sin_cache,
                        rotary_dim,
                    }
                } else {
                    // Sliding layer: full RoPE on all head_dim
                    let (cos_cache, sin_cache) =
                        build_rope_cache(head_dim, max_pos, layer_theta, device)?;
                    PositionEncoding::Rope {
                        cos_cache,
                        sin_cache,
                    }
                }
            }
            _ => match shared_rope {
                Some(rope) => {
                    let (cos, sin) = rope.as_ref();
                    PositionEncoding::Rope {
                        cos_cache: cos.clone(),
                        sin_cache: sin.clone(),
                    }
                }
                None => {
                    let max_pos = cfg.max_position_embeddings;
                    let (cos_cache, sin_cache) =
                        build_rope_cache(head_dim, max_pos, cfg.rope_theta, device)?;
                    PositionEncoding::Rope {
                        cos_cache,
                        sin_cache,
                    }
                }
            },
        };

        // Sliding window (Gemma 4)
        let sliding_window = cfg.sliding_window_for_layer(layer_idx);

        // Attention scale: Gemma 4 uses query_pre_attn_scalar, others use head_dim
        let attn_scale = match cfg.query_pre_attn_scalar {
            Some(s) => 1.0 / s.sqrt(),
            None => 1.0 / (head_dim as f64).sqrt(),
        };

        // KV compression setup (architecture-independent)
        let (kv_k_bits, kv_v_bits) = match kv_config {
            Some(kvc) => (
                kvc.k_bits_for_layer(layer_idx),
                kvc.v_bits_for_layer(layer_idx),
            ),
            None => (16, 16),
        };
        let kv_v_residual = kv_v_bits <= 2 && kv_v_bits > 0;
        let kv_quant_after = if kv_k_bits < 16 || kv_v_bits < 16 {
            std::env::var("CLR_KV_QUANTIZE_AFTER")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(512)
        } else {
            0
        };

        // Build rotation matrix and codebooks if compression is active
        let (rr_pi, rr_pi_t, rr_k_codebook, rr_v_codebook) = if kv_k_bits < 16 || kv_v_bits < 16 {
            let seed = kv_config.and_then(|c| c.seed).unwrap_or(42);
            let pi = Tensor::from_vec(
                rr_kv::build_rotation_matrix(head_dim, seed),
                (head_dim, head_dim),
                device,
            )?
            .to_dtype(DType::F32)?;
            let pi_t = pi.t()?.contiguous()?;
            let k_cb = if kv_k_bits == 1 {
                None
            } else {
                build_rr_codebook_tensor(kv_k_bits, head_dim, "K", device)?
            };
            let v_cb = build_rr_codebook_tensor(kv_v_bits, head_dim, "V", device)?;
            (Some(pi), Some(pi_t), k_cb, v_cb)
        } else {
            (None, None, None, None)
        };
        #[cfg(feature = "metal")]
        let packed_kv_metal = build_packed_kv_metal(
            device,
            kv_k_bits,
            kv_v_bits,
            kv_v_residual,
            rr_k_codebook.as_ref(),
            rr_v_codebook.as_ref(),
        )?;

        Ok(Self {
            qkv,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm,
            k_norm,
            pos_enc,
            kv_cache: KvCache::new(2, kv_cache_chunk_len()),
            packed_kv_cache: None,
            #[cfg(feature = "metal")]
            packed_kv_metal,
            kv_k_bits,
            kv_v_bits,
            kv_v_residual,
            kv_quant_after,
            rr_pi,
            rr_pi_t,
            rr_k_codebook,
            rr_v_codebook,
            sliding_window,
            attn_scale,
        })
    }

    pub fn load_packed<L, T>(
        prefix: &str,
        cfg: &ModelConfig,
        layer_idx: usize,
        kv_config: Option<&KvHookConfig>,
        shared_rope: Option<Arc<(Tensor, Tensor)>>,
        device: &Device,
        load_linear: &L,
        load_tensor: &T,
    ) -> Result<Self>
    where
        L: Fn(&str, &[&str], usize, usize) -> Result<RuntimeLinear>,
        T: Fn(&str) -> Result<Tensor>,
    {
        let arch = cfg.architecture();
        let cfg_n_heads = cfg.num_attention_heads;
        let cfg_n_kv_heads = cfg.n_kv_heads();
        let head_dim = cfg.head_dim();
        let hidden = cfg.hidden_size;

        let (qkv, n_heads, n_kv_heads) = match arch {
            Architecture::Gpt2 => (
                QkvProjection::Gpt2CAttn {
                    c_attn: load_linear(prefix, &["c_attn"], hidden, 3 * hidden)?,
                },
                cfg_n_heads,
                cfg_n_kv_heads,
            ),
            _ => {
                let q_out = if arch == Architecture::Qwen3_5 {
                    2 * cfg_n_heads * head_dim
                } else {
                    cfg_n_heads * head_dim
                };
                // Try config dimensions first; if it fails, try 2× (hybrid attention)
                let (q_proj, actual_n_heads) = match load_linear(prefix, &["q_proj"], hidden, q_out)
                {
                    Ok(proj) => (proj, cfg_n_heads),
                    Err(_) => {
                        let q_out_2x = 2 * cfg_n_heads * head_dim;
                        let proj = load_linear(prefix, &["q_proj"], hidden, q_out_2x)?;
                        (proj, 2 * cfg_n_heads)
                    }
                };
                let actual_n_kv_heads = if actual_n_heads != cfg_n_heads {
                    cfg_n_kv_heads * (actual_n_heads / cfg_n_heads)
                } else {
                    cfg_n_kv_heads
                };
                if actual_n_heads != cfg_n_heads {
                    eprintln!("    L{layer_idx}: hybrid attention — {actual_n_heads} Q heads, {actual_n_kv_heads} KV heads");
                }
                (
                    QkvProjection::Separate {
                        q_proj,
                        k_proj: load_linear(
                            prefix,
                            &["k_proj"],
                            hidden,
                            actual_n_kv_heads * head_dim,
                        )?,
                        v_proj: load_linear(
                            prefix,
                            &["v_proj"],
                            hidden,
                            actual_n_kv_heads * head_dim,
                        )?,
                    },
                    actual_n_heads,
                    actual_n_kv_heads,
                )
            }
        };

        let o_proj = match arch {
            Architecture::Gpt2 => load_linear(prefix, &["c_proj"], n_heads * head_dim, hidden)?,
            _ => load_linear(prefix, &["o_proj"], n_heads * head_dim, hidden)?,
        };

        let q_norm =
            load_rms_norm_packed(&format!("{prefix}.q_norm"), cfg.norm_eps(), load_tensor).ok();
        let k_norm =
            load_rms_norm_packed(&format!("{prefix}.k_norm"), cfg.norm_eps(), load_tensor).ok();
        if q_norm.is_some() {
            eprintln!("    L{layer_idx}: QK-norm loaded (head_dim={head_dim})");
        }

        let pos_enc = match arch {
            Architecture::Gpt2 => PositionEncoding::Learned,
            Architecture::Gemma4 => {
                // Gemma 4 dual RoPE: per-layer theta and partial rotation
                let layer_theta = cfg.rope_theta_for_layer(layer_idx);
                let partial = cfg.partial_rotary_factor_for_layer(layer_idx);
                let max_pos = cfg.max_position_embeddings;
                if partial < 1.0 {
                    let rotary_dim = (head_dim as f64 * partial).round() as usize;
                    let (cos_cache, sin_cache) =
                        build_rope_cache(rotary_dim, max_pos, layer_theta, device)?;
                    eprintln!("    L{layer_idx}: partial RoPE (rotary_dim={rotary_dim}/{head_dim}, theta={layer_theta:.0})");
                    PositionEncoding::PartialRope {
                        cos_cache,
                        sin_cache,
                        rotary_dim,
                    }
                } else {
                    let (cos_cache, sin_cache) =
                        build_rope_cache(head_dim, max_pos, layer_theta, device)?;
                    PositionEncoding::Rope {
                        cos_cache,
                        sin_cache,
                    }
                }
            }
            _ => match shared_rope {
                Some(rope) => {
                    let (cos, sin) = rope.as_ref();
                    PositionEncoding::Rope {
                        cos_cache: cos.clone(),
                        sin_cache: sin.clone(),
                    }
                }
                None => {
                    let max_pos = cfg.max_position_embeddings;
                    let (cos_cache, sin_cache) =
                        build_rope_cache(head_dim, max_pos, cfg.rope_theta, device)?;
                    PositionEncoding::Rope {
                        cos_cache,
                        sin_cache,
                    }
                }
            },
        };

        // Sliding window (Gemma 4)
        let sliding_window = cfg.sliding_window_for_layer(layer_idx);

        // Attention scale
        let attn_scale = match cfg.query_pre_attn_scalar {
            Some(s) => 1.0 / s.sqrt(),
            None => 1.0 / (head_dim as f64).sqrt(),
        };

        let (kv_k_bits, kv_v_bits) = match kv_config {
            Some(kvc) => (
                kvc.k_bits_for_layer(layer_idx),
                kvc.v_bits_for_layer(layer_idx),
            ),
            None => (16, 16),
        };
        let kv_v_residual = kv_v_bits <= 2 && kv_v_bits > 0;
        let kv_quant_after = if kv_k_bits < 16 || kv_v_bits < 16 {
            std::env::var("CLR_KV_QUANTIZE_AFTER")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(512)
        } else {
            0
        };

        let (rr_pi, rr_pi_t, rr_k_codebook, rr_v_codebook) = if kv_k_bits < 16 || kv_v_bits < 16 {
            let seed = kv_config.and_then(|c| c.seed).unwrap_or(42);
            let pi = Tensor::from_vec(
                rr_kv::build_rotation_matrix(head_dim, seed),
                (head_dim, head_dim),
                device,
            )?
            .to_dtype(DType::F32)?;
            let pi_t = pi.t()?.contiguous()?;
            let k_cb = if kv_k_bits == 1 {
                None
            } else {
                build_rr_codebook_tensor(kv_k_bits, head_dim, "K", device)?
            };
            let v_cb = build_rr_codebook_tensor(kv_v_bits, head_dim, "V", device)?;
            (Some(pi), Some(pi_t), k_cb, v_cb)
        } else {
            (None, None, None, None)
        };
        #[cfg(feature = "metal")]
        let packed_kv_metal = build_packed_kv_metal(
            device,
            kv_k_bits,
            kv_v_bits,
            kv_v_residual,
            rr_k_codebook.as_ref(),
            rr_v_codebook.as_ref(),
        )?;

        Ok(Self {
            qkv,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm,
            k_norm,
            pos_enc,
            kv_cache: KvCache::new(2, kv_cache_chunk_len()),
            packed_kv_cache: None,
            #[cfg(feature = "metal")]
            packed_kv_metal,
            kv_k_bits,
            kv_v_bits,
            kv_v_residual,
            kv_quant_after,
            rr_pi,
            rr_pi_t,
            rr_k_codebook,
            rr_v_codebook,
            sliding_window,
            attn_scale,
        })
    }

    /// Load QKV projections based on architecture.
    ///
    /// For hybrid attention models (Gemma 4), full-attention layers may have
    /// different head counts than sliding layers. We probe the actual weight
    /// shape and adapt, returning the detected (n_heads, n_kv_heads) so the
    /// caller can override the config defaults.
    fn load_qkv(
        vb: &VarBuilder,
        arch: Architecture,
        hidden: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(QkvProjection, usize, usize)> {
        match arch {
            Architecture::Gpt2 => {
                // GPT-2: single c_attn with output = 3 * hidden (Q, K, V all full-size)
                let c_attn = try_load_linear(vb, &["c_attn"], hidden, 3 * hidden)?;
                Ok((QkvProjection::Gpt2CAttn { c_attn }, n_heads, n_kv_heads))
            }
            _ => {
                let q_out = if arch == Architecture::Qwen3_5 {
                    2 * n_heads * head_dim
                } else {
                    n_heads * head_dim
                };

                // Try loading q_proj with config dimensions first.
                // If shape mismatches (hybrid attention), probe the actual size.
                let (q_proj, actual_n_heads) = match try_load_linear(vb, &["q_proj"], hidden, q_out)
                {
                    Ok(proj) => (proj, n_heads),
                    Err(_) => {
                        // Probe: try 2× heads (Gemma 4 full-attention layers)
                        let q_out_2x = 2 * n_heads * head_dim;
                        match try_load_linear(vb, &["q_proj"], hidden, q_out_2x) {
                            Ok(proj) => (proj, 2 * n_heads),
                            Err(_) => {
                                // Last resort: try 4× (future-proofing)
                                let q_out_4x = 4 * n_heads * head_dim;
                                let proj = try_load_linear(vb, &["q_proj"], hidden, q_out_4x)?;
                                (proj, 4 * n_heads)
                            }
                        }
                    }
                };

                // If Q heads changed, KV heads scale proportionally
                let actual_n_kv_heads = if actual_n_heads != n_heads {
                    let ratio = actual_n_heads / n_heads;
                    n_kv_heads * ratio
                } else {
                    n_kv_heads
                };

                let k_proj =
                    try_load_linear(vb, &["k_proj"], hidden, actual_n_kv_heads * head_dim)?;
                let v_proj =
                    try_load_linear(vb, &["v_proj"], hidden, actual_n_kv_heads * head_dim)?;
                Ok((
                    QkvProjection::Separate {
                        q_proj,
                        k_proj,
                        v_proj,
                    },
                    actual_n_heads,
                    actual_n_kv_heads,
                ))
            }
        }
    }

    /// Forward pass: project, RoPE, KV compress, GQA, attention, output.
    ///
    /// `x`: shape `[batch=1, seq_len, hidden_size]`
    /// `pos`: starting position index (for incremental decoding)
    pub fn forward(&mut self, x: &Tensor, pos: usize) -> Result<Tensor> {
        let (_, seq_len, _) = x.dims3()?;

        // Project Q, K, V based on projection style
        let (q_raw, k, v) = self.project_qkv(x)?;

        // For Qwen3.5 attn_output_gate: Q projection is 2x size, split into Q + gate
        let (q, attn_gate) = if q_raw.dim(D::Minus1)? > self.n_heads * self.head_dim {
            let q_dim = self.n_heads * self.head_dim;
            let q = q_raw.narrow(D::Minus1, 0, q_dim)?;
            let gate = q_raw.narrow(D::Minus1, q_dim, q_dim)?;
            (q, Some(gate))
        } else {
            (q_raw, None)
        };

        // Reshape to [1, seq, n_heads, head_dim] then transpose to [1, n_heads, seq, head_dim]
        let q = q
            .reshape((1, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((1, seq_len, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((1, seq_len, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // Apply QK-Norm (Qwen3: per-head RMSNorm before RoPE)
        let q = match &self.q_norm {
            Some(norm) => norm.forward(&q)?,
            None => q,
        };
        let k = match &self.k_norm {
            Some(norm) => norm.forward(&k)?,
            None => k,
        };

        // Apply position encoding
        let (q, k) = match &self.pos_enc {
            PositionEncoding::Rope {
                cos_cache,
                sin_cache,
            } => {
                let q = apply_rope(&q, cos_cache, sin_cache, self.head_dim, pos)?;
                let k = apply_rope(&k, cos_cache, sin_cache, self.head_dim, pos)?;
                (q, k)
            }
            PositionEncoding::PartialRope {
                cos_cache,
                sin_cache,
                rotary_dim,
            } => {
                let q = apply_partial_rope(&q, cos_cache, sin_cache, *rotary_dim, pos)?;
                let k = apply_partial_rope(&k, cos_cache, sin_cache, *rotary_dim, pos)?;
                (q, k)
            }
            PositionEncoding::Learned | PositionEncoding::None => {
                // Position embeddings already added at transformer level
                (q, k)
            }
        };

        let cache_len = pos + seq_len;
        let target_dtype = q.dtype();
        let packed_kv = self.should_use_packed_kv(cache_len);
        let direct_packed_decode = packed_kv
            && self.supports_direct_packed_decode()
            && seq_len == 1
            && cache_len >= kv_direct_after();
        if direct_packed_decode {
            let attn_output = self.packed_decode_attention(&q, &k, &v, target_dtype)?;
            let attn_output = attn_output.transpose(1, 2)?.contiguous()?.reshape((
                1,
                seq_len,
                self.n_heads * self.head_dim,
            ))?;
            let attn_output = match attn_gate {
                Some(gate) => {
                    let gate = candle_nn::ops::silu(&gate)?;
                    (attn_output * gate)?
                }
                None => attn_output,
            };
            let out = self.o_proj.forward(&attn_output)?;
            return Ok(out);
        }

        let (q_for_attn, k, v) = if packed_kv {
            let q_rot = self.rotate_heads(&q, true, target_dtype)?;
            let (k_rot, v_rot) = self.update_packed_cache(&k, &v, target_dtype)?;
            (q_rot, self.repeat_kv(&k_rot)?, self.repeat_kv(&v_rot)?)
        } else {
            let k = self.compress_tensor(&k, true, cache_len)?;
            let v = self.compress_tensor(&v, false, cache_len)?;
            let (k, v) = self.update_cache(k, v)?;
            (q, self.repeat_kv(&k)?, self.repeat_kv(&v)?)
        };

        // Scaled dot-product attention
        let attn_weights =
            (q_for_attn.matmul(&k.transpose(D::Minus2, D::Minus1)?)? * self.attn_scale)?;

        // Causal mask: for the new tokens, mask future positions
        // For sliding window attention (Gemma 4), also mask keys outside the window.
        let total_len = attn_weights.dim(D::Minus1)?;
        let attn_weights = apply_causal_mask_with_window(
            &attn_weights,
            pos,
            seq_len,
            total_len,
            self.sliding_window,
        )?;

        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_weights.matmul(&v)?; // [1, n_heads, seq, head_dim]
        let attn_output = if packed_kv {
            self.rotate_heads(&attn_output, false, target_dtype)?
        } else {
            attn_output
        };

        // Reshape back to [1, seq, n_heads * head_dim]
        let attn_output = attn_output.transpose(1, 2)?.contiguous()?.reshape((
            1,
            seq_len,
            self.n_heads * self.head_dim,
        ))?;

        // Apply output gate if present (Qwen3.5 attn_output_gate)
        let attn_output = match attn_gate {
            Some(gate) => {
                let gate = candle_nn::ops::silu(&gate)?;
                (attn_output * gate)?
            }
            None => attn_output,
        };

        let out = self.o_proj.forward(&attn_output)?;
        Ok(out)
    }

    /// Project input into Q, K, V tensors based on projection style.
    /// Returns (Q, K, V) each of shape [1, seq, proj_dim].
    fn project_qkv(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        match &self.qkv {
            QkvProjection::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let q = q_proj.forward(x)?;
                let k = k_proj.forward(x)?;
                let v = v_proj.forward(x)?;
                Ok((q, k, v))
            }
            QkvProjection::Fused { qkv_proj } => {
                let qkv = qkv_proj.forward(x)?;
                let q_dim = self.n_heads * self.head_dim;
                let kv_dim = self.n_kv_heads * self.head_dim;
                let q = qkv.narrow(D::Minus1, 0, q_dim)?;
                let k = qkv.narrow(D::Minus1, q_dim, kv_dim)?;
                let v = qkv.narrow(D::Minus1, q_dim + kv_dim, kv_dim)?;
                Ok((q, k, v))
            }
            QkvProjection::Gpt2CAttn { c_attn } => {
                let qkv = c_attn.forward(x)?; // [1, seq, 3 * hidden]
                let hidden = self.n_heads * self.head_dim;
                let q = qkv.narrow(D::Minus1, 0, hidden)?;
                let k = qkv.narrow(D::Minus1, hidden, hidden)?;
                let v = qkv.narrow(D::Minus1, 2 * hidden, hidden)?;
                Ok((q, k, v))
            }
        }
    }

    /// Apply RR KV compression to a tensor using device-side tensor ops.
    /// `is_key`: true for K tensor, false for V tensor.
    fn compress_tensor(&self, t: &Tensor, is_key: bool, cache_len: usize) -> Result<Tensor> {
        let bits = if is_key {
            self.kv_k_bits
        } else {
            self.kv_v_bits
        };
        if bits >= 16 || cache_len < self.kv_quant_after {
            return Ok(t.clone());
        }

        let pi = match &self.rr_pi {
            Some(p) => p,
            None => return Ok(t.clone()),
        };
        let pi_t = match &self.rr_pi_t {
            Some(p) => p,
            None => return Ok(t.clone()),
        };
        if is_key && bits == 1 {
            let dtype = t.dtype();
            let shape = t.shape().clone();
            let d = self.head_dim;
            let total_elems = t.dims().iter().product::<usize>();
            let flat = t.to_dtype(DType::F32)?.reshape((total_elems / d, d))?;
            let quantized = rr_sign_quantize_rows(&flat, pi, pi_t)?;
            return Ok(quantized.reshape(shape)?.to_dtype(dtype)?);
        }

        let codebook = if is_key {
            match &self.rr_k_codebook {
                Some(cb) => cb,
                None => return Ok(t.clone()),
            }
        } else {
            match &self.rr_v_codebook {
                Some(cb) => cb,
                None => return Ok(t.clone()),
            }
        };

        let dtype = t.dtype();
        let shape = t.shape().clone();

        let d = self.head_dim;
        let total_elems = t.dims().iter().product::<usize>();
        let flat = t.to_dtype(DType::F32)?.reshape((total_elems / d, d))?;

        let quantized = rr_quantize_rows(&flat, pi, pi_t, codebook)?;
        let quantized = if !is_key && self.kv_v_residual {
            let residual = (&flat - &quantized)?;
            (&quantized + rr_quantize_rows(&residual, pi, pi_t, codebook)?)?
        } else {
            quantized
        };

        Ok(quantized.reshape(shape)?.to_dtype(dtype)?)
    }

    fn should_use_packed_kv(&self, cache_len: usize) -> bool {
        self.packed_kv_cache.is_some()
            || (self.supports_packed_kv() && cache_len >= self.kv_quant_after)
    }

    fn supports_packed_kv(&self) -> bool {
        (self.kv_k_bits == 1 || self.kv_k_bits == 4)
            && self.kv_v_bits == 4
            && !self.kv_v_residual
            && self.rr_pi.is_some()
            && self.rr_pi_t.is_some()
            && (self.kv_k_bits == 1 || self.rr_k_codebook.is_some())
            && self.rr_v_codebook.is_some()
    }

    fn supports_direct_packed_decode(&self) -> bool {
        self.kv_k_bits == 4 && self.kv_v_bits == 4 && self.rr_k_codebook.is_some()
    }

    fn update_packed_cache(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        target_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        self.ensure_packed_kv_cache()?;

        let pi_t = self.rr_pi_t.as_ref().expect("packed kv requires rotation");
        let k_codebook = self.rr_k_codebook.as_ref();
        let v_codebook = self
            .rr_v_codebook
            .as_ref()
            .expect("packed kv requires V codebook");

        let (k_codes, k_scales) = if self.kv_k_bits == 1 {
            quantize_rr_cache_tensor_1(k, pi_t)?
        } else {
            quantize_rr_cache_tensor_4(k, pi_t, k_codebook.expect("packed 4-bit K requires codebook"))?
        };
        let (v_codes, v_scales) = quantize_rr_cache_tensor_4(v, pi_t, v_codebook)?;

        let cache = self
            .packed_kv_cache
            .as_mut()
            .expect("packed kv cache should be initialized");
        append_packed_kv_cache(cache, &k_codes, &k_scales, &v_codes, &v_scales)?;

        let k_codes = cache
            .k_codes
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed K codes after append"))?;
        let k_scales = cache
            .k_scales
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed K scales after append"))?;
        let v_codes = cache
            .v_codes
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed V codes after append"))?;
        let v_scales = cache
            .v_scales
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed V scales after append"))?;

        let k = if self.kv_k_bits == 1 {
            dequantize_rr_cache_tensor_1_seq_major(&k_codes, &k_scales, target_dtype)?
        } else {
            dequantize_rr_cache_tensor_4_seq_major(
                &k_codes,
                &k_scales,
                k_codebook.expect("packed 4-bit K requires codebook"),
                target_dtype,
            )?
        };
        let v =
            dequantize_rr_cache_tensor_4_seq_major(&v_codes, &v_scales, v_codebook, target_dtype)?;
        Ok((k, v))
    }

    #[cfg(feature = "metal")]
    fn ensure_packed_kv_metal(&mut self, device: &candle_core::MetalDevice) -> Result<()> {
        if self.packed_kv_metal.is_some() || !self.supports_direct_packed_decode() {
            return Ok(());
        }
        let k_codebook = self
            .rr_k_codebook
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing K codebook"))?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let v_codebook = self
            .rr_v_codebook
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing V codebook"))?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        self.packed_kv_metal = Some(PackedKvMetalKernels::new(device, &k_codebook, &v_codebook)?);
        Ok(())
    }

    #[cfg(feature = "metal")]
    fn try_packed_decode_attention_metal(
        &mut self,
        q: &Tensor,
        k_codes: &Tensor,
        k_scales: &Tensor,
        v_codes: &Tensor,
        v_scales: &Tensor,
        target_dtype: DType,
    ) -> Result<Option<Tensor>> {
        let metal = match q.device().as_metal_device() {
            Ok(device) => device,
            Err(_) => return Ok(None),
        };
        self.ensure_packed_kv_metal(metal)?;
        let kernels = match self.packed_kv_metal.as_ref() {
            Some(kernels) => kernels,
            None => return Ok(None),
        };
        let q_rot = self
            .rotate_heads(q, true, DType::F32)?
            .reshape((
                self.n_kv_heads,
                self.n_heads / self.n_kv_heads,
                self.head_dim,
            ))?
            .contiguous()?;
        let seq_len = k_scales.dim(0)?;
        if kv_single_pass_metal() && seq_len <= kv_single_pass_max_seq() {
            let cache = self
                .packed_kv_cache
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing combined packed KV cache"))?;
            let combined_codes = cache
                .combined_codes
                .current_data()?
                .ok_or_else(|| anyhow::anyhow!("missing combined packed KV codes"))?;
            let combined_scales = cache
                .combined_scales
                .current_data()?
                .ok_or_else(|| anyhow::anyhow!("missing combined packed KV scales"))?;
            let out_rot = kernels
                .decode(&q_rot, &combined_codes, &combined_scales)?
                .reshape((1, self.n_heads, 1, self.head_dim))?;
            return Ok(Some(self.rotate_heads(&out_rot, false, target_dtype)?));
        }
        let scores = kernels.score(&q_rot, &k_codes, &k_scales)?;
        let out_rot = if kv_fused_softmax_values() {
            kernels.softmax_apply_values(&scores, &v_codes, &v_scales)?
        } else {
            let probs = if kv_metal_softmax() {
                kernels.softmax_scores(&scores)?
            } else {
                candle_nn::ops::softmax_last_dim(&scores)?
            };
            kernels.apply_values(&probs, &v_codes, &v_scales)?
        }
        .reshape((1, self.n_heads, 1, self.head_dim))?;
        Ok(Some(self.rotate_heads(&out_rot, false, target_dtype)?))
    }

    #[cfg(not(feature = "metal"))]
    fn try_packed_decode_attention_metal(
        &mut self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: DType,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    fn packed_decode_attention(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        target_dtype: DType,
    ) -> Result<Tensor> {
        self.ensure_packed_kv_cache()?;

        let (k_codes_new, k_scales_new, v_codes_new, v_scales_new) = {
            let pi_t = self.rr_pi_t.as_ref().expect("packed kv requires rotation");
            let k_codebook = self.rr_k_codebook.as_ref();
            let v_codebook = self
                .rr_v_codebook
                .as_ref()
                .expect("packed kv requires V codebook");
            let (k_codes_new, k_scales_new) = if self.kv_k_bits == 1 {
                quantize_rr_cache_tensor_1(k, pi_t)?
            } else {
                quantize_rr_cache_tensor_4(
                    k,
                    pi_t,
                    k_codebook.expect("packed 4-bit K requires codebook"),
                )?
            };
            let (v_codes_new, v_scales_new) = quantize_rr_cache_tensor_4(v, pi_t, v_codebook)?;
            (k_codes_new, k_scales_new, v_codes_new, v_scales_new)
        };

        let cache = self
            .packed_kv_cache
            .as_mut()
            .expect("packed kv cache should be initialized");
        append_packed_kv_cache(
            cache,
            &k_codes_new,
            &k_scales_new,
            &v_codes_new,
            &v_scales_new,
        )?;

        let k_codes = cache
            .k_codes
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed K codes"))?;
        let k_scales = cache
            .k_scales
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed K scales"))?;
        let v_codes = cache
            .v_codes
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed V codes"))?;
        let v_scales = cache
            .v_scales
            .current_data()?
            .ok_or_else(|| anyhow::anyhow!("missing packed V scales"))?;

        if let Some(out) = self.try_packed_decode_attention_metal(
            q,
            &k_codes,
            &k_scales,
            &v_codes,
            &v_scales,
            target_dtype,
        )? {
            return Ok(out);
        }

        let k_codebook = self.rr_k_codebook.as_ref();
        let v_codebook = self
            .rr_v_codebook
            .as_ref()
            .expect("packed kv requires V codebook");
        let q_rot = self.rotate_heads(q, true, DType::F32)?.reshape((
            self.n_kv_heads,
            self.n_heads / self.n_kv_heads,
            self.head_dim,
        ))?;
        let device = q.device();
        let n_rep = self.n_heads / self.n_kv_heads;
        let seq_len = k_codes.dim(0)?;
        let k_packed_d = k_codes.dim(2)?;
        let v_packed_d = v_codes.dim(2)?;
        let k_codes = k_codes.transpose(0, 1)?.contiguous()?;
        let v_codes = v_codes.transpose(0, 1)?.contiguous()?;
        let k_scales = k_scales.transpose(0, 1)?.contiguous()?;
        let v_scales = v_scales.transpose(0, 1)?.contiguous()?;

        let k_rot = if self.kv_k_bits == 1 {
            let k_bits = unpack_codes_1(&k_codes.reshape((self.n_kv_heads * seq_len, k_packed_d))?)?
                .reshape((self.n_kv_heads, seq_len, self.head_dim))?;
            let k_sign = ((k_bits.to_dtype(DType::F32)? * 2.0)? - 1.0)?;
            k_sign.broadcast_mul(&k_scales.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?
        } else {
            let k_codebook = k_codebook.expect("packed 4-bit K requires codebook");
            let k_levels = k_codebook.dim(0)?;
            let k_idx = unpack_codes_4(&k_codes.reshape((self.n_kv_heads * seq_len, k_packed_d))?)?
                .reshape((self.n_kv_heads, seq_len, self.head_dim))?;
            let flat_indices = k_idx.flatten_all()?;
            k_codebook
                .reshape((k_levels,))?
                .index_select(&flat_indices, 0)?
                .reshape((self.n_kv_heads, seq_len, self.head_dim))?
                .broadcast_mul(&k_scales.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?
        };
        let v_idx = unpack_codes_4(&v_codes.reshape((self.n_kv_heads * seq_len, v_packed_d))?)?
            .reshape((self.n_kv_heads, seq_len, self.head_dim))?;
        let levels = v_codebook.dim(0)?;
        let v_codebook_row = v_codebook.reshape((1, 1, 1, levels))?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q_rot
            .unsqueeze(2)?
            .broadcast_mul(&k_rot.unsqueeze(1)?)?
            .sum(D::Minus1)?
            * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;

        let v_scale = v_scales
            .to_dtype(DType::F32)?
            .unsqueeze(1)?
            .unsqueeze(D::Minus1)?;
        let v_lut = probs.unsqueeze(D::Minus1)?.broadcast_mul(&v_scale)?;
        let v_lut = v_lut.broadcast_mul(&v_codebook_row)?;
        let head_seq_offsets = Tensor::from_vec(
            (0..self.n_kv_heads * n_rep)
                .map(|i| i as u32 * (seq_len * levels) as u32)
                .collect::<Vec<u32>>(),
            (self.n_kv_heads, n_rep, 1, 1),
            device,
        )?;
        let seq_offsets = Tensor::from_vec(
            (0..seq_len)
                .map(|i| i as u32 * levels as u32)
                .collect::<Vec<u32>>(),
            (1, 1, seq_len, 1),
            device,
        )?;
        let v_ids = v_idx
            .unsqueeze(1)?
            .broadcast_add(&head_seq_offsets)?
            .broadcast_add(&seq_offsets)?;
        let out_rot = v_lut
            .flatten_all()?
            .index_select(&v_ids.flatten_all()?, 0)?
            .reshape((self.n_kv_heads, n_rep, seq_len, self.head_dim))?
            .sum(2)?
            .reshape((1, self.n_heads, 1, self.head_dim))?;
        self.rotate_heads(&out_rot, false, target_dtype)
    }

    fn ensure_packed_kv_cache(&mut self) -> Result<()> {
        if self.packed_kv_cache.is_some() {
            return Ok(());
        }

        let mut packed = PackedKvCache4::new(kv_cache_chunk_len());
        if self.kv_cache.current_seq_len() > 0 {
            let pi_t = self.rr_pi_t.as_ref().expect("packed kv requires rotation");
            let k_codebook = self.rr_k_codebook.as_ref();
            let v_codebook = self
                .rr_v_codebook
                .as_ref()
                .expect("packed kv requires V codebook");
            if let (Some(k), Some(v)) = (self.kv_cache.k()?, self.kv_cache.v()?) {
                let (k_codes, k_scales) = if self.kv_k_bits == 1 {
                    quantize_rr_cache_tensor_1(&k, pi_t)?
                } else {
                    quantize_rr_cache_tensor_4(
                        &k,
                        pi_t,
                        k_codebook.expect("packed 4-bit K requires codebook"),
                    )?
                };
                let (v_codes, v_scales) = quantize_rr_cache_tensor_4(&v, pi_t, v_codebook)?;
                append_packed_kv_cache(&mut packed, &k_codes, &k_scales, &v_codes, &v_scales)?;
                self.kv_cache.reset();
            }
        }

        self.packed_kv_cache = Some(packed);
        Ok(())
    }

    /// Append new K, V to the rolling cache and return full K, V.
    fn update_cache(&mut self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        Ok(self.kv_cache.append(&k, &v)?)
    }

    /// Repeat KV heads to match the number of Q heads (for GQA).
    fn repeat_kv(&self, x: &Tensor) -> Result<Tensor> {
        let n_rep = self.n_heads / self.n_kv_heads;
        if n_rep == 1 {
            return Ok(x.clone());
        }
        // x: [1, n_kv, seq, head_dim] -> repeat along head dim
        let (b, _n_kv, s, d) = x.dims4()?;
        let x = x.unsqueeze(2)?; // [1, n_kv, 1, seq, head_dim]
        let x = x.expand((b, self.n_kv_heads, n_rep, s, d))?;
        let x = x.reshape((b, self.n_heads, s, d))?;
        Ok(x)
    }

    /// Clear KV cache for a new sequence.
    pub fn clear_cache(&mut self) {
        self.kv_cache.reset();
        if let Some(cache) = self.packed_kv_cache.as_mut() {
            cache.reset();
        }
        self.packed_kv_cache = None;
    }

    fn rotate_heads(&self, t: &Tensor, transpose: bool, target_dtype: DType) -> Result<Tensor> {
        let rot = if transpose {
            self.rr_pi_t
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing transpose rotation matrix"))?
        } else {
            self.rr_pi
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rotation matrix"))?
        };
        let (b, h, s, d) = t.dims4()?;
        let flat = t.to_dtype(DType::F32)?.reshape((b * h * s, d))?;
        Ok(flat
            .matmul(rot)?
            .reshape((b, h, s, d))?
            .to_dtype(target_dtype)?)
    }
}

#[cfg(feature = "metal")]
fn build_packed_kv_metal(
    device: &Device,
    kv_k_bits: usize,
    kv_v_bits: usize,
    kv_v_residual: bool,
    rr_k_codebook: Option<&Tensor>,
    rr_v_codebook: Option<&Tensor>,
) -> Result<Option<PackedKvMetalKernels>> {
    // The current Metal fused decode kernel assumes both K and V use 4-bit
    // nibble packing with the same packed width. Mixed 1-bit K / 4-bit V
    // still uses the packed cache, but falls back to the generic tensor path.
    if kv_k_bits != 4 || kv_v_bits != 4 || kv_v_residual {
        return Ok(None);
    }
    let metal = match device.as_metal_device() {
        Ok(device) => device,
        Err(_) => return Ok(None),
    };
    let k_codebook = match rr_k_codebook {
        Some(tensor) => tensor.to_device(&Device::Cpu)?.to_vec1::<f32>()?,
        None => return Ok(None),
    };
    let v_codebook = match rr_v_codebook {
        Some(tensor) => tensor.to_device(&Device::Cpu)?.to_vec1::<f32>()?,
        None => return Ok(None),
    };
    Ok(Some(PackedKvMetalKernels::new(
        metal,
        &k_codebook,
        &v_codebook,
    )?))
}

fn build_rr_codebook_tensor(
    bits: usize,
    head_dim: usize,
    side: &str,
    device: &Device,
) -> Result<Option<Tensor>> {
    if bits >= 16 || bits == 0 {
        return Ok(None);
    }

    if let Ok(prefix) = std::env::var("CLR_KV_CODEBOOK_PREFIX") {
        let kind = std::env::var(format!("CLR_KV_{side}_CODEBOOK_KIND"))
            .or_else(|_| std::env::var("CLR_KV_CODEBOOK_KIND"))
            .unwrap_or_else(|_| "sig".to_string());
        let sidecar = load_codebook_sidecar(Path::new(&prefix), head_dim, &kind, bits)
            .with_context(|| format!("loading {side} KV codebook sidecar"))?;
        let len = sidecar.values.len();
        return Ok(Some(
            Tensor::from_vec(sidecar.values, (len,), device)?.to_dtype(DType::F32)?,
        ));
    }

    let cb = lloyd_max::build_lloyd_max_codebook(bits, 1.0, 30);
    let len = cb.centroids.len();
    Ok(Some(
        Tensor::from_vec(cb.centroids, (len,), device)?.to_dtype(DType::F32)?,
    ))
}

fn kv_cache_chunk_len() -> usize {
    std::env::var("CLR_KV_CACHE_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(8192)
}

fn kv_direct_after() -> usize {
    std::env::var("CLR_KV_DIRECT_AFTER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256)
}

fn kv_fused_softmax_values() -> bool {
    matches!(
        std::env::var("CLR_KV_FUSE_SOFTMAX_VALUES").as_deref(),
        Ok(v) if !v.is_empty() && v != "0"
    )
}

fn kv_single_pass_metal() -> bool {
    matches!(
        std::env::var("CLR_KV_SINGLE_PASS_METAL").as_deref(),
        Ok(v) if !v.is_empty() && v != "0"
    )
}

fn kv_single_pass_max_seq() -> usize {
    std::env::var("CLR_KV_SINGLE_PASS_MAX_SEQ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024)
}

fn kv_metal_softmax() -> bool {
    !matches!(
        std::env::var("CLR_KV_METAL_SOFTMAX").as_deref(),
        Ok(v) if v == "0"
    )
}

fn to_seq_major_packed_cache(codes: &Tensor, scales: &Tensor) -> Result<(Tensor, Tensor)> {
    let codes = codes.squeeze(0)?.transpose(0, 1)?.contiguous()?;
    let scales = scales
        .squeeze(0)?
        .squeeze(D::Minus1)?
        .transpose(0, 1)?
        .contiguous()?;
    Ok((codes, scales))
}

fn append_packed_kv_cache(
    cache: &mut PackedKvCache4,
    k_codes: &Tensor,
    k_scales: &Tensor,
    v_codes: &Tensor,
    v_scales: &Tensor,
) -> Result<()> {
    let (k_codes, k_scales) = to_seq_major_packed_cache(k_codes, k_scales)?;
    let (v_codes, v_scales) = to_seq_major_packed_cache(v_codes, v_scales)?;

    cache.k_codes.append(&k_codes)?;
    cache.k_scales.append(&k_scales)?;
    cache.v_codes.append(&v_codes)?;
    cache.v_scales.append(&v_scales)?;
    if k_codes.dim(2)? == v_codes.dim(2)? {
        let combined_codes = Tensor::stack(&[&k_codes, &v_codes], 1)?.contiguous()?;
        let combined_scales = Tensor::stack(&[&k_scales, &v_scales], 1)?.contiguous()?;
        cache.combined_codes.append(&combined_codes)?;
        cache.combined_scales.append(&combined_scales)?;
    }
    Ok(())
}

fn quantize_rr_cache_tensor_1(t: &Tensor, pi_t: &Tensor) -> Result<(Tensor, Tensor)> {
    let (b, h, s, d) = t.dims4()?;
    anyhow::ensure!(
        d % 8 == 0,
        "packed 1-bit KV requires head_dim divisible by 8, got {d}"
    );
    let rows = b * h * s;

    let flat = t.to_dtype(DType::F32)?.reshape((rows, d))?;
    let rotated = flat.matmul(pi_t)?;
    let scales = (rotated.sqr()?.sqrt()?.mean_keepdim(D::Minus1)? + 1e-6)?;
    let bits = rotated.ge(0.0)?;
    let packed = pack_codes_1(&bits)?.reshape((b, h, s, d / 8))?;
    let scales = scales.to_dtype(DType::F16)?.reshape((b, h, s, 1))?;
    Ok((packed, scales))
}

fn quantize_rr_cache_tensor_4(
    t: &Tensor,
    pi_t: &Tensor,
    codebook: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (b, h, s, d) = t.dims4()?;
    anyhow::ensure!(
        d % 2 == 0,
        "packed 4-bit KV requires even head_dim, got {d}"
    );
    let rows = b * h * s;

    let flat = t.to_dtype(DType::F32)?.reshape((rows, d))?;
    let mean = flat.mean_keepdim(D::Minus1)?;
    let centered = flat.broadcast_sub(&mean)?;
    let std = (centered.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
    let rotated = flat.matmul(pi_t)?;
    let normalized = rotated.broadcast_div(&std)?;

    let levels = codebook.dim(0)?;
    let codebook = codebook.reshape((1, 1, levels))?;
    let distances = normalized.unsqueeze(2)?.broadcast_sub(&codebook)?.sqr()?;
    let indices = distances.argmin_keepdim(2)?.squeeze(2)?;
    let packed = pack_codes_4(&indices)?.reshape((b, h, s, d / 2))?;
    let scales = std.to_dtype(DType::F16)?.reshape((b, h, s, 1))?;
    Ok((packed, scales))
}

fn dequantize_rr_cache_tensor_1_seq_major(
    packed_codes: &Tensor,
    scales: &Tensor,
    target_dtype: DType,
) -> Result<Tensor> {
    let (s, h, packed_d) = packed_codes.dims3()?;
    let d = packed_d * 8;
    let rows = h * s;

    let head_major = packed_codes.transpose(0, 1)?.contiguous()?;
    let bits = unpack_codes_1(&head_major.reshape((rows, packed_d))?)?;
    let signs = ((bits.to_dtype(DType::F32)? * 2.0)? - 1.0)?;
    let scales = scales
        .transpose(0, 1)?
        .contiguous()?
        .to_dtype(DType::F32)?
        .reshape((rows, 1))?;
    Ok(signs
        .broadcast_mul(&scales)?
        .reshape((1, h, s, d))?
        .to_dtype(target_dtype)?)
}

fn dequantize_rr_cache_tensor_4_seq_major(
    packed_codes: &Tensor,
    scales: &Tensor,
    codebook: &Tensor,
    target_dtype: DType,
) -> Result<Tensor> {
    let (s, h, packed_d) = packed_codes.dims3()?;
    let d = packed_d * 2;
    let rows = h * s;

    let head_major = packed_codes.transpose(0, 1)?.contiguous()?;
    let unpacked = unpack_codes_4(&head_major.reshape((rows, packed_d))?)?;
    let flat_indices = unpacked.flatten_all()?;
    let centroids = codebook
        .reshape((codebook.dim(0)?,))?
        .index_select(&flat_indices, 0)?
        .reshape((h, s, d))?;
    let scales = scales
        .transpose(0, 1)?
        .contiguous()?
        .to_dtype(DType::F32)?
        .reshape((rows, 1))?;
    Ok(centroids
        .reshape((rows, d))?
        .broadcast_mul(&scales)?
        .reshape((1, h, s, d))?
        .to_dtype(target_dtype)?)
}

fn pack_codes_1(bits: &Tensor) -> Result<Tensor> {
    let (rows, d) = bits.dims2()?;
    anyhow::ensure!(
        d % 8 == 0,
        "packed 1-bit KV requires width divisible by 8, got {d}"
    );
    let bit_weights = Tensor::from_vec(
        vec![1f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
        (1, 1, 8),
        bits.device(),
    )?;
    let grouped = bits.to_dtype(DType::F32)?.reshape((rows, d / 8, 8))?;
    Ok(grouped
        .broadcast_mul(&bit_weights)?
        .sum(D::Minus1)?
        .to_dtype(DType::U8)?)
}

fn unpack_codes_1(packed: &Tensor) -> Result<Tensor> {
    let (rows, packed_d) = packed.dims2()?;
    let packed = packed.to_dtype(DType::F32)?;
    let mut unpacked = Vec::with_capacity(8);
    for bit in 0..8 {
        let shifted = (&packed / ((1u32 << bit) as f64))?.floor()?;
        let half = (&shifted / 2.0)?.floor()?;
        let bit_value = (&shifted - &(&half * 2.0)?)?
            .to_dtype(DType::U32)?
            .unsqueeze(2)?;
        unpacked.push(bit_value);
    }
    let refs: Vec<&Tensor> = unpacked.iter().collect();
    Ok(Tensor::cat(&refs, 2)?.reshape((rows, packed_d * 8))?)
}

fn pack_codes_4(indices: &Tensor) -> Result<Tensor> {
    let (rows, d) = indices.dims2()?;
    anyhow::ensure!(d % 2 == 0, "packed 4-bit KV requires even width, got {d}");
    let pairs = indices.to_dtype(DType::U8)?.reshape((rows, d / 2, 2))?;
    let low = pairs.i((.., .., 0))?.to_dtype(DType::F32)?;
    let high = pairs.i((.., .., 1))?.to_dtype(DType::F32)?;
    Ok((&low + &(&high * 16.0)?)?.to_dtype(DType::U8)?)
}

fn unpack_codes_4(packed: &Tensor) -> Result<Tensor> {
    let (rows, packed_d) = packed.dims2()?;
    let packed = packed.to_dtype(DType::F32)?;
    let high = (&packed / 16.0)?.floor()?;
    let low = (&packed - &(&high * 16.0)?)?;
    let low = low.to_dtype(DType::U32)?;
    let high = high.to_dtype(DType::U32)?;
    Ok(
        Tensor::cat(&[&low.unsqueeze(2)?, &high.unsqueeze(2)?], 2)?
            .reshape((rows, packed_d * 2))?,
    )
}

fn rr_quantize_rows(
    flat: &Tensor,
    pi: &Tensor,
    pi_t: &Tensor,
    codebook: &Tensor,
) -> Result<Tensor> {
    let levels = codebook.dim(0)?;

    let mean = flat.mean_keepdim(D::Minus1)?;
    let centered = flat.broadcast_sub(&mean)?;
    let std = (centered.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;

    let rotated = flat.matmul(pi_t)?;
    let normalized = rotated.broadcast_div(&std)?;

    let codebook = codebook.reshape((1, 1, levels))?;
    let distances = normalized.unsqueeze(2)?.broadcast_sub(&codebook)?.sqr()?;
    let indices = distances.argmin_keepdim(2)?.squeeze(2)?;
    let flat_indices = indices.flatten_all()?;
    let quantized = codebook
        .reshape((levels,))?
        .index_select(&flat_indices, 0)?
        .reshape(indices.shape().clone())?;
    let dequantized = quantized.broadcast_mul(&std)?;
    Ok(dequantized.matmul(pi)?)
}

fn rr_sign_quantize_rows(flat: &Tensor, pi: &Tensor, pi_t: &Tensor) -> Result<Tensor> {
    let rotated = flat.matmul(pi_t)?;
    let scales = (rotated.sqr()?.sqrt()?.mean_keepdim(D::Minus1)? + 1e-6)?;
    let signs = ((rotated.ge(0.0)?.to_dtype(DType::F32)? * 2.0)? - 1.0)?;
    Ok(signs.broadcast_mul(&scales)?.matmul(pi)?)
}

// ---------------------------------------------------------------------------
// Helper: try loading a Linear layer with or without bias
// ---------------------------------------------------------------------------

/// Try loading a Linear layer from multiple possible weight names.
/// Tries: no-bias first (most common), then with-bias, then transposed variants.
/// GPT-2 stores Conv1D weights as `[in, out]` instead of `[out, in]`.
pub fn try_load_linear_parts(
    vb: &VarBuilder,
    names: &[&str],
    in_d: usize,
    out_d: usize,
) -> Result<(Tensor, Option<Tensor>)> {
    for name in names {
        // Standard layout [out, in] — try no-bias first (most models)
        match candle_nn::linear_no_bias(in_d, out_d, vb.pp(name)) {
            Ok(l) => return Ok((l.weight().clone(), None)),
            Err(e) => eprintln!("    try_load {} [{},{}]: {}", name, in_d, out_d, e),
        }
        if let Ok(l) = candle_nn::linear(in_d, out_d, vb.pp(name)) {
            return Ok((l.weight().clone(), l.bias().cloned()));
        }
        // Conv1D layout [in, out] — load transposed (GPT-2)
        if let Ok(l) = candle_nn::linear(out_d, in_d, vb.pp(name)) {
            let w_t = l.weight().t()?.contiguous()?;
            let bias = l.bias().cloned();
            return Ok((w_t, bias));
        }
        if let Ok(l) = candle_nn::linear_no_bias(out_d, in_d, vb.pp(name)) {
            let w_t = l.weight().t()?.contiguous()?;
            return Ok((w_t, None));
        }
    }
    anyhow::bail!("could not load linear from any of: {:?}", names)
}

pub fn try_load_linear(
    vb: &VarBuilder,
    names: &[&str],
    in_d: usize,
    out_d: usize,
) -> Result<RuntimeLinear> {
    let (weight, bias) = try_load_linear_parts(vb, names, in_d, out_d)?;
    RuntimeLinear::from_weights(weight, bias)
}

pub fn fuse_linear_parts(parts: Vec<(Tensor, Option<Tensor>)>) -> Result<RuntimeLinear> {
    let weight = {
        let refs: Vec<&Tensor> = parts.iter().map(|(w, _)| w).collect();
        Tensor::cat(&refs, 0)?
    };
    let any_bias = parts.iter().any(|(_, b)| b.is_some());
    let bias = if any_bias {
        let mut bias_tensors = Vec::with_capacity(parts.len());
        for (weight_part, bias_part) in parts.into_iter() {
            match bias_part {
                Some(bias) => bias_tensors.push(bias),
                None => bias_tensors.push(Tensor::zeros(
                    (weight_part.dim(0)?,),
                    weight_part.dtype(),
                    weight_part.device(),
                )?),
            }
        }
        let refs: Vec<&Tensor> = bias_tensors.iter().collect();
        Some(Tensor::cat(&refs, 0)?)
    } else {
        None
    };
    RuntimeLinear::from_weights(weight, bias)
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// Apply rotary position embeddings to tensor of shape [1, n_heads, seq, head_dim].
fn apply_rope(
    x: &Tensor,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    head_dim: usize,
    pos: usize,
) -> Result<Tensor> {
    let seq_len = x.dim(2)?;
    let cos = cos_cache.i(pos..pos + seq_len)?; // [seq, head_dim/2]
    let sin = sin_cache.i(pos..pos + seq_len)?;

    // Split x into first half and second half of head_dim
    let half = head_dim / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;

    // cos/sin are [seq, half] -- need to broadcast to [1, 1, seq, half]
    let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
    let sin = sin.unsqueeze(0)?.unsqueeze(0)?;

    // Cast cos/sin to match input dtype (f16 weights → f16 activations)
    let cos = cos.to_dtype(x.dtype())?;
    let sin = sin.to_dtype(x.dtype())?;

    // RoPE: [x1*cos - x2*sin, x1*sin + x2*cos]
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;

    Ok(Tensor::cat(&[&r1, &r2], D::Minus1)?)
}

/// Apply partial rotary position embeddings to tensor of shape [1, n_heads, seq, head_dim].
///
/// Only the first `rotary_dim` dimensions get RoPE applied. The remaining
/// `head_dim - rotary_dim` dimensions pass through unchanged. Used by Gemma 4
/// full-attention layers where `partial_rotary_factor = 0.25`.
fn apply_partial_rope(
    x: &Tensor,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    rotary_dim: usize,
    pos: usize,
) -> Result<Tensor> {
    let head_dim = x.dim(D::Minus1)?;
    if rotary_dim >= head_dim {
        // Full rotation — fall back to standard RoPE
        return apply_rope(x, cos_cache, sin_cache, head_dim, pos);
    }

    let seq_len = x.dim(2)?;
    let cos = cos_cache.i(pos..pos + seq_len)?; // [seq, rotary_dim/2]
    let sin = sin_cache.i(pos..pos + seq_len)?;

    // Split into rotary and passthrough portions (contiguous for Metal)
    let x_rot = x.narrow(D::Minus1, 0, rotary_dim)?.contiguous()?;
    let x_pass = x
        .narrow(D::Minus1, rotary_dim, head_dim - rotary_dim)?
        .contiguous()?;

    // Apply RoPE to the rotary portion
    let half = rotary_dim / 2;
    let x1 = x_rot.narrow(D::Minus1, 0, half)?.contiguous()?;
    let x2 = x_rot.narrow(D::Minus1, half, half)?.contiguous()?;

    let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
    let sin = sin.unsqueeze(0)?.unsqueeze(0)?;
    let cos = cos.to_dtype(x.dtype())?;
    let sin = sin.to_dtype(x.dtype())?;

    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;

    // Concatenate: [rotated_first_half, rotated_second_half, passthrough]
    Ok(Tensor::cat(&[&r1, &r2, &x_pass], D::Minus1)?)
}

/// Build cos and sin caches for RoPE.
/// Returns `(cos, sin)` each of shape `[max_pos, head_dim/2]`.
pub fn build_rope_cache(
    head_dim: usize,
    max_pos: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut cos_vals = vec![0.0f32; max_pos * half];
    let mut sin_vals = vec![0.0f32; max_pos * half];

    for pos in 0..max_pos {
        for dim in 0..half {
            let freq = 1.0 / theta.powf(2.0 * dim as f64 / head_dim as f64);
            let angle = pos as f64 * freq;
            cos_vals[pos * half + dim] = angle.cos() as f32;
            sin_vals[pos * half + dim] = angle.sin() as f32;
        }
    }

    // Build in f32 then convert to f16 for memory efficiency and dtype matching
    let cos = Tensor::from_vec(cos_vals, (max_pos, half), device)?.to_dtype(DType::F16)?;
    let sin = Tensor::from_vec(sin_vals, (max_pos, half), device)?.to_dtype(DType::F16)?;
    Ok((cos, sin))
}

// ---------------------------------------------------------------------------
// Causal mask
// ---------------------------------------------------------------------------

/// Apply causal mask to attention weights.
///
/// `attn`: shape `[1, n_heads, seq_len, total_len]`
/// For position `pos..pos+seq_len`, token at query position `i` can attend to
/// keys at positions `0..pos+i+1`.
#[cfg(test)]
fn apply_causal_mask(
    attn: &Tensor,
    pos: usize,
    seq_len: usize,
    total_len: usize,
) -> Result<Tensor> {
    apply_causal_mask_with_window(attn, pos, seq_len, total_len, None)
}

/// Apply causal mask with optional sliding window to attention weights.
///
/// `attn`: shape `[1, n_heads, seq_len, total_len]`
/// `sliding_window`: if Some(w), each query can only attend to the most recent `w` keys.
fn apply_causal_mask_with_window(
    attn: &Tensor,
    pos: usize,
    seq_len: usize,
    total_len: usize,
    sliding_window: Option<usize>,
) -> Result<Tensor> {
    // Build mask: mask[q][k] = -inf if key position > query position (future)
    // or if key position is outside the sliding window
    let mut mask_data = vec![0.0f32; seq_len * total_len];
    for q in 0..seq_len {
        let query_pos = pos + q;
        let max_key = query_pos + 1; // can attend up to and including own position
                                     // Sliding window: earliest visible key position
        let min_key = if let Some(w) = sliding_window {
            if query_pos >= w {
                query_pos - w + 1
            } else {
                0
            }
        } else {
            0
        };
        for k_pos in 0..total_len {
            if k_pos >= max_key || k_pos < min_key {
                mask_data[q * total_len + k_pos] = f32::NEG_INFINITY;
            }
        }
    }

    let device = attn.device();
    let mask = Tensor::from_vec(mask_data, (1, 1, seq_len, total_len), device)?;
    let mask = mask.to_dtype(attn.dtype())?;
    Ok(attn.broadcast_add(&mask)?)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_cache_shape() {
        let (cos, sin) = build_rope_cache(64, 128, 10000.0, &Device::Cpu).unwrap();
        assert_eq!(cos.dims(), &[128, 32]);
        assert_eq!(sin.dims(), &[128, 32]);
    }

    #[test]
    fn test_causal_mask_shape() {
        let attn = Tensor::zeros((1, 4, 3, 10), DType::F32, &Device::Cpu).unwrap();
        let masked = apply_causal_mask(&attn, 7, 3, 10).unwrap();
        assert_eq!(masked.dims(), &[1, 4, 3, 10]);

        // Query 0 at pos 7 should see keys 0..8, mask 8..10
        // Flatten and check specific indices: [0,0,0,7] and [0,0,0,8]
        let flat = masked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // Index [0,0,0,7] = 7, [0,0,0,8] = 8 in the last dim
        assert!(flat[7].is_finite()); // pos 7 visible
        assert!(flat[8].is_infinite()); // pos 8 masked
    }

    #[test]
    fn test_rms_norm_shape() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        // RmsNorm with zero weights would zero out, but test it loads
        let norm = RmsNorm::load(vb.pp("norm"), 64, 1e-5).unwrap();
        let x = Tensor::ones((1, 4, 64), DType::F32, &device).unwrap();
        let out = norm.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 4, 64]);
    }

    #[test]
    fn test_layer_norm_shape() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        let norm = LayerNorm::load(vb.pp("ln"), 64, 1e-5).unwrap();
        let x = Tensor::ones((1, 4, 64), DType::F32, &device).unwrap();
        let out = norm.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 4, 64]);
    }

    #[test]
    fn test_fused_qkv_split() {
        // Simulate a fused QKV projection output and verify the split
        let device = Device::Cpu;
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 8;
        let hidden = n_heads * head_dim; // 32

        // Build a fused QKV linear (hidden -> q_dim + 2*kv_dim)
        let q_dim = n_heads * head_dim; // 32
        let kv_dim = n_kv_heads * head_dim; // 16
        let total_out = q_dim + 2 * kv_dim; // 64

        let vb = VarBuilder::zeros(DType::F32, &device);
        let qkv_proj = RuntimeLinear::from_linear(
            candle_nn::linear_no_bias(hidden, total_out, vb.pp("qkv")).unwrap(),
        )
        .unwrap();

        let qkv = QkvProjection::Fused { qkv_proj };

        // Build a minimal attention struct to test project_qkv
        let attn = Attention {
            qkv,
            o_proj: RuntimeLinear::from_linear(
                candle_nn::linear_no_bias(hidden, hidden, vb.pp("o")).unwrap(),
            )
            .unwrap(),
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm: None,
            k_norm: None,
            pos_enc: PositionEncoding::None,
            kv_cache: KvCache::new(2, 16),
            packed_kv_cache: None,
            #[cfg(feature = "metal")]
            packed_kv_metal: None,
            kv_k_bits: 16,
            kv_v_bits: 16,
            kv_v_residual: false,
            kv_quant_after: 0,
            rr_pi: None,
            rr_pi_t: None,
            rr_k_codebook: None,
            rr_v_codebook: None,
            sliding_window: None,
            attn_scale: 1.0 / (head_dim as f64).sqrt(),
        };

        let x = Tensor::randn(0.0f32, 1.0, (1, 3, hidden), &device).unwrap();
        let (q, k, v) = attn.project_qkv(&x).unwrap();

        assert_eq!(q.dims(), &[1, 3, q_dim]);
        assert_eq!(k.dims(), &[1, 3, kv_dim]);
        assert_eq!(v.dims(), &[1, 3, kv_dim]);
    }

    #[test]
    fn test_partial_rope_shape() {
        let device = Device::Cpu;
        let head_dim = 256;
        let rotary_dim = 64; // 25% of 256
        let (cos, sin) = build_rope_cache(rotary_dim, 128, 1_000_000.0, &device).unwrap();
        assert_eq!(cos.dims(), &[128, 32]); // rotary_dim/2

        // Create input: [1, 4, 3, 256] (batch, heads, seq, head_dim)
        let x = Tensor::randn(0.0f32, 1.0, (1, 4, 3, head_dim), &device).unwrap();
        let out = apply_partial_rope(&x, &cos, &sin, rotary_dim, 0).unwrap();
        assert_eq!(out.dims(), &[1, 4, 3, head_dim]);
    }

    #[test]
    fn test_sliding_window_mask() {
        let device = Device::Cpu;
        // 1 query token at position 10, 11 total KV tokens (pos 0..10), window=4
        let attn = Tensor::zeros((1, 1, 1, 11), DType::F32, &device).unwrap();
        let masked = apply_causal_mask_with_window(&attn, 10, 1, 11, Some(4)).unwrap();
        let flat = masked.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        // Query at pos 10, window=4: can see keys at pos 7,8,9,10 (indices 7..11)
        // Keys at pos 0..7 should be masked
        for k in 0..7 {
            assert!(flat[k].is_infinite(), "key at pos {} should be masked", k);
        }
        for k in 7..11 {
            assert!(flat[k].is_finite(), "key at pos {} should be visible", k);
        }
    }

    #[test]
    fn test_pack_unpack_codes_4_roundtrip() {
        let device = Device::Cpu;
        let codes: Vec<u32> = (0..64).map(|i| (i % 16) as u32).collect();
        let codes = Tensor::from_vec(codes, (2, 32), &device).unwrap();
        let packed = pack_codes_4(&codes).unwrap();
        let unpacked = unpack_codes_4(&packed).unwrap();
        assert_eq!(
            codes.to_vec2::<u32>().unwrap(),
            unpacked.to_vec2::<u32>().unwrap()
        );
    }

    #[test]
    fn test_pack_unpack_codes_1_roundtrip() {
        let device = Device::Cpu;
        let bits: Vec<u8> = (0..64).map(|i| ((i * 3 + 1) % 2) as u8).collect();
        let bits = Tensor::from_vec(bits, (2, 32), &device).unwrap();
        let packed = pack_codes_1(&bits).unwrap();
        let unpacked = unpack_codes_1(&packed).unwrap().to_dtype(DType::U8).unwrap();
        assert_eq!(
            bits.to_vec2::<u8>().unwrap(),
            unpacked.to_vec2::<u8>().unwrap()
        );
    }

    #[test]
    fn test_quantize_dequantize_rr_cache_tensor_1_shape() {
        let device = Device::Cpu;
        let head_dim = 16;
        let pi = Tensor::from_vec(
            rr_kv::build_rotation_matrix(head_dim, 42),
            (head_dim, head_dim),
            &device,
        )
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
        let pi_t = pi.t().unwrap().contiguous().unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, 2, 3, head_dim), &device).unwrap();
        let (codes, scales) = quantize_rr_cache_tensor_1(&x, &pi_t).unwrap();
        assert_eq!(codes.dims(), &[1, 2, 3, 2]);
        assert_eq!(scales.dims(), &[1, 2, 3, 1]);
        let seq_codes = codes.squeeze(0).unwrap().transpose(0, 1).unwrap();
        let seq_scales = scales
            .squeeze(0)
            .unwrap()
            .squeeze(D::Minus1)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let deq = dequantize_rr_cache_tensor_1_seq_major(&seq_codes, &seq_scales, DType::F32)
            .unwrap();
        assert_eq!(deq.dims(), &[1, 2, 3, head_dim]);
    }
}
