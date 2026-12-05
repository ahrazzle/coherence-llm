//! Mixed-precision transformer for Gemma 4 E4B on Apple Silicon Metal.
//!
//! Weights stored as BF16 for memory efficiency (half the bandwidth of F32).
//! Hidden states kept as F32 Metal buffers throughout the forward pass to
//! prevent precision loss across 42 layers. The key kernel is `bf16w_f32io_matvec`:
//! BF16 weights x F32 input -> F32 output (F32 accumulation).
//!
//! This bypasses candle entirely for compute — candle's Metal backend only
//! supports F16 (overflows with Gemma 4's 50.5x embed scale) or F32 (correct
//! but 2x slower). BF16 weights + F32 hidden states give us the best of both.
//!
//! Architecture handled:
//!   - Gemma 4 E4B (42 layers, hybrid sliding/full attention, PLE, softcap)
//!   - Sliding layers: 8 Q heads, 2 KV heads, head_dim=256, rope_theta=10K, full rotation
//!   - Full-attn layers: 8 Q heads, 2 KV heads, head_dim=512, rope_theta=1M, 25% rotation
//!   - QK-norm (per-head RMSNorm on Q and K before RoPE)
//!   - Per-Layer Embeddings (PLE): gated per-layer token features
//!   - Layer scalars (per-layer trainable float)
//!   - Final logit softcapping: tanh(logits/30)*30

#![cfg(feature = "metal")]

use anyhow::{Context, Result};
use half::{bf16, f16};
use metal::{Buffer, Device as MetalDevice, MTLResourceOptions};
use std::path::Path;

use super::kernels::Bf16Kernels;
use super::linear::Bf16Linear;
use super::tensor::Bf16Tensor;
use crate::config::ModelConfig;

// ---------------------------------------------------------------------------
// F32 Metal buffer helper
// ---------------------------------------------------------------------------

/// Create an F32 Metal buffer from a slice.
fn f32_buffer(device: &MetalDevice, data: &[f32]) -> Buffer {
    let byte_len = data.len() * 4;
    device.new_buffer_with_data(
        data.as_ptr() as *const _,
        byte_len as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Allocate a zeroed F32 Metal buffer of `n` floats.
fn new_f32_buffer(device: &MetalDevice, n: usize) -> Buffer {
    let byte_len = (n * 4) as u64;
    let buf = device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared);
    // Zero-fill
    unsafe {
        std::ptr::write_bytes(buf.contents() as *mut u8, 0, byte_len as usize);
    }
    buf
}

/// Convert a BF16 tensor to an F32 Metal buffer (CPU copy).
fn bf16_to_f32_buffer(device: &MetalDevice, bf16: &Bf16Tensor) -> Buffer {
    let data = bf16.to_f32_vec();
    f32_buffer(device, &data)
}

/// Read an F32 Metal buffer back to a CPU Vec<f32>.
fn f32_buffer_to_vec(buf: &Buffer, n: usize) -> Vec<f32> {
    let ptr = buf.contents() as *const f32;
    unsafe { std::slice::from_raw_parts(ptr, n).to_vec() }
}

// ---------------------------------------------------------------------------
// Per-layer attention config (differs between sliding and full-attn)
// ---------------------------------------------------------------------------

/// Per-layer attention geometry. Gemma 4 has two layer types with different head
/// counts and head dimensions — we store the actual values per layer.
struct LayerAttnConfig {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    /// Number of dimensions that get RoPE (= head_dim for sliding, head_dim/4 for full).
    rope_dim: usize,
    /// Whether this is a full-attention (global) layer.
    is_full_attn: bool,
}

// ---------------------------------------------------------------------------
// Per-layer weights
// ---------------------------------------------------------------------------

struct LayerWeights {
    // Attention projections
    q_proj: Bf16Linear,
    k_proj: Bf16Linear,
    v_proj: Bf16Linear,
    o_proj: Bf16Linear,

    // QK-norm (F32 weights, applied per-head)
    q_norm_weight: Buffer, // F32 [head_dim]
    k_norm_weight: Buffer, // F32 [head_dim]

    // Norms (Gemma 4 uses 4 norms: pre-attn, post-attn, pre-MLP, post-MLP)
    input_layernorm: Buffer,          // F32 [hidden_size] — pre-attention
    post_attention_layernorm: Buffer, // F32 [hidden_size] — post-attention (before residual add)
    pre_feedforward_layernorm: Option<Buffer>, // F32 [hidden_size] — pre-MLP (Gemma 4 only)
    post_feedforward_layernorm: Option<Buffer>, // F32 [hidden_size] — post-MLP (before residual add)

    // MLP
    gate_proj: Bf16Linear,
    up_proj: Bf16Linear,
    down_proj: Bf16Linear,

    // PLE (optional per-layer components)
    ple_gate: Option<Bf16Linear>,  // [ple_dim, hidden_size]
    ple_proj: Option<Bf16Linear>,  // [hidden_size, ple_dim]
    ple_post_norm: Option<Buffer>, // F32 [hidden_size]

    // Layer scalar
    layer_scalar: f32,

    // Attention geometry
    attn_cfg: LayerAttnConfig,
}

// ---------------------------------------------------------------------------
// KV cache (BF16 Metal buffers, append-only)
// ---------------------------------------------------------------------------

struct KvCache {
    /// Stored K vectors per position: Vec<[n_kv_heads * head_dim]> in F32.
    /// F32 cache prevents BF16 precision loss from compounding across layers.
    k_cache: Vec<Vec<f32>>,
    /// Stored V vectors per position.
    v_cache: Vec<Vec<f32>>,
}

impl KvCache {
    fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.k_cache.len()
    }

    fn clear(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
    }

    fn push_f32(&mut self, k: Vec<f32>, v: Vec<f32>) {
        self.k_cache.push(k);
        self.v_cache.push(v);
    }
}

// ---------------------------------------------------------------------------
// RoPE cache
// ---------------------------------------------------------------------------

struct RopeCache {
    /// cos values: F32 Metal buffer [max_pos, half_dim].
    cos: Buffer,
    /// sin values: F32 Metal buffer [max_pos, half_dim].
    sin: Buffer,
    half_dim: usize,
    max_pos: usize,
}

impl RopeCache {
    /// Build a RoPE cache for `max_pos` positions with the given theta and dimension.
    fn build(device: &MetalDevice, theta: f64, rope_dim: usize, max_pos: usize) -> Self {
        let half_dim = rope_dim / 2;
        let mut cos_data = vec![0.0f32; max_pos * half_dim];
        let mut sin_data = vec![0.0f32; max_pos * half_dim];

        for pos in 0..max_pos {
            for d in 0..half_dim {
                let freq = 1.0 / theta.powf(d as f64 * 2.0 / rope_dim as f64);
                let angle = pos as f64 * freq;
                cos_data[pos * half_dim + d] = angle.cos() as f32;
                sin_data[pos * half_dim + d] = angle.sin() as f32;
            }
        }

        Self {
            cos: f32_buffer(device, &cos_data),
            sin: f32_buffer(device, &sin_data),
            half_dim,
            max_pos,
        }
    }

    /// Get byte offset into cos/sin buffers for a specific position.
    #[allow(dead_code)]
    fn offset_for_pos(&self, pos: usize) -> u64 {
        (pos * self.half_dim * 4) as u64 // 4 bytes per f32
    }
}

// ---------------------------------------------------------------------------
// Bf16Transformer
// ---------------------------------------------------------------------------

/// Self-contained BF16 Gemma 4 transformer.
pub struct Bf16Transformer {
    // Embeddings
    embed_tokens: Bf16Tensor, // [vocab_size, hidden_size] BF16
    embed_scale: f32,         // sqrt(hidden_size)

    // Per-Layer Embeddings (PLE) — global components
    ple_embed: Option<Bf16Tensor>, // [vocab_size, n_layers * ple_dim]
    ple_model_proj: Option<Bf16Linear>, // [n_layers * ple_dim, hidden_size]
    ple_proj_norm_weight: Option<Buffer>, // F32 [ple_dim]
    ple_dim: usize,
    ple_input_scale: f32,
    ple_model_proj_scale: f32,

    // Layers
    layers: Vec<LayerWeights>,

    // Final norm
    final_norm: Buffer, // F32 [hidden_size]

    // LM head (may be tied to embed_tokens)
    lm_head: Option<Bf16Linear>, // None if tie_word_embeddings

    // Config
    pub config: ModelConfig,
    hidden_size: usize,
    n_layers: usize,
    vocab_size: usize,
    softcap: Option<f32>,
    attn_scale: f32, // 1/sqrt(query_pre_attn_scalar)

    // RoPE caches (one per theta value)
    rope_sliding: RopeCache,
    rope_full: RopeCache,

    // KV caches (one per layer)
    kv_caches: Vec<KvCache>,

    // Metal compute
    kernels: Bf16Kernels,
    device: MetalDevice,
}

impl Bf16Transformer {
    /// Load a Gemma 4 model from a safetensors directory.
    pub fn load(model_path: &str) -> Result<Self> {
        let base = Path::new(model_path);
        let device = MetalDevice::system_default()
            .ok_or_else(|| anyhow::anyhow!("no Metal device found"))?;

        // 1. Load config
        let config_str =
            std::fs::read_to_string(base.join("config.json")).context("reading config.json")?;
        let config: ModelConfig =
            serde_json::from_str(&config_str).context("parsing config.json")?;

        let hidden_size = config.hidden_size;
        let n_layers = config.num_hidden_layers;
        let vocab_size = config.vocab_size;
        let head_dim_cfg = config.head_dim();
        let n_heads_cfg = config.num_attention_heads;
        let n_kv_cfg = config.n_kv_heads();

        eprintln!(
            "  bf16: hidden={}, layers={}, vocab={}, head_dim={}",
            hidden_size, n_layers, vocab_size, head_dim_cfg
        );

        // 2. Open safetensors
        let st_path = base.join("model.safetensors");
        let st_data =
            std::fs::read(&st_path).with_context(|| format!("reading {}", st_path.display()))?;
        let tensors =
            safetensors::SafeTensors::deserialize(&st_data).context("deserializing safetensors")?;

        // Helper: load a tensor's raw data
        let get_tensor = |name: &str| -> Result<safetensors::tensor::TensorView<'_>> {
            tensors
                .tensor(name)
                .map_err(|e| anyhow::anyhow!("tensor '{}' not found: {}", name, e))
        };

        // Helper: convert F16 bytes to BF16 tensor
        let load_bf16 = |name: &str, shape: Vec<usize>| -> Result<Bf16Tensor> {
            let tv = get_tensor(name)?;
            let data = tv.data();
            match tv.dtype() {
                safetensors::Dtype::F16 => {
                    let f16_slice = unsafe {
                        std::slice::from_raw_parts(data.as_ptr() as *const f16, data.len() / 2)
                    };
                    Bf16Tensor::from_f16_slice(&device, f16_slice, shape)
                }
                safetensors::Dtype::BF16 => {
                    let bf16_slice = unsafe {
                        std::slice::from_raw_parts(data.as_ptr() as *const bf16, data.len() / 2)
                    };
                    Bf16Tensor::from_bf16_slice(&device, bf16_slice, shape)
                }
                safetensors::Dtype::F32 => {
                    let f32_slice = unsafe {
                        std::slice::from_raw_parts(data.as_ptr() as *const f32, data.len() / 4)
                    };
                    Bf16Tensor::from_f32_slice(&device, f32_slice, shape)
                }
                other => anyhow::bail!("unsupported dtype {:?} for {}", other, name),
            }
        };

        // Helper: load F32 norm weight as Metal buffer
        let load_f32_norm = |name: &str| -> Result<Buffer> {
            let tv = get_tensor(name)?;
            let data = tv.data();
            match tv.dtype() {
                safetensors::Dtype::F32 => {
                    let f32_slice = unsafe {
                        std::slice::from_raw_parts(data.as_ptr() as *const f32, data.len() / 4)
                    };
                    Ok(f32_buffer(&device, f32_slice))
                }
                safetensors::Dtype::F16 => {
                    let f16_slice = unsafe {
                        std::slice::from_raw_parts(data.as_ptr() as *const f16, data.len() / 2)
                    };
                    let f32_data: Vec<f32> = f16_slice.iter().map(|v| v.to_f32()).collect();
                    Ok(f32_buffer(&device, &f32_data))
                }
                other => anyhow::bail!("unsupported norm dtype {:?} for {}", other, name),
            }
        };

        // Helper: load F32 scalar
        let load_scalar = |name: &str| -> Result<f32> {
            let tv = get_tensor(name)?;
            let data = tv.data();
            match tv.dtype() {
                safetensors::Dtype::F32 => {
                    let val = unsafe { *(data.as_ptr() as *const f32) };
                    Ok(val)
                }
                _ => anyhow::bail!("expected F32 scalar for {}", name),
            }
        };

        // Helper: load a linear layer
        let load_linear = |name: &str, out_dim: usize, in_dim: usize| -> Result<Bf16Linear> {
            let weight = load_bf16(name, vec![out_dim, in_dim])?;
            Ok(Bf16Linear::new(weight))
        };

        // 3. Load embeddings
        eprintln!("  bf16: loading embeddings...");
        let embed_tokens = load_bf16("model.embed_tokens.weight", vec![vocab_size, hidden_size])?;

        // 4. Load PLE global components
        let ple_dim = {
            // Detect from tensor existence rather than config (config may say 0)
            if tensors
                .tensor("model.embed_tokens_per_layer.weight")
                .is_ok()
            {
                // Infer ple_dim from shape: [vocab_size, n_layers * ple_dim]
                let tv = get_tensor("model.embed_tokens_per_layer.weight")?;
                let total_ple = tv.shape()[1];
                total_ple / n_layers
            } else {
                0
            }
        };

        let (ple_embed, ple_model_proj, ple_proj_norm_weight) = if ple_dim > 0 {
            eprintln!("  bf16: PLE enabled, ple_dim={}", ple_dim);
            let pe = load_bf16(
                "model.embed_tokens_per_layer.weight",
                vec![vocab_size, n_layers * ple_dim],
            )?;
            let pp = load_linear(
                "model.per_layer_model_projection.weight",
                n_layers * ple_dim,
                hidden_size,
            )?;
            let pn = load_f32_norm("model.per_layer_projection_norm.weight")?;
            (Some(pe), Some(pp), Some(pn))
        } else {
            (None, None, None)
        };

        // 5. Compile Metal kernels
        let kernels = Bf16Kernels::new(&device)?;

        // 6. Load layers
        eprintln!("  bf16: loading {} layers...", n_layers);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let prefix = format!("model.layers.{}", i);
            let is_full = config.is_full_attention_layer(i);

            // Determine per-layer attention geometry from tensor shapes
            let q_name = format!("{}.self_attn.q_proj.weight", prefix);
            let q_tv = get_tensor(&q_name)?;
            let q_out_dim = q_tv.shape()[0]; // n_heads * head_dim
            let k_name = format!("{}.self_attn.k_proj.weight", prefix);
            let k_tv = get_tensor(&k_name)?;
            let k_out_dim = k_tv.shape()[0]; // n_kv_heads * head_dim

            // Infer head counts from weight shapes.
            // Config n_heads/n_kv are for sliding layers. Full-attn layers
            // DOUBLE the head count while keeping head_dim=256.
            let layer_head_dim = head_dim_cfg; // always 256 for Gemma 4
            let layer_n_heads = q_out_dim / layer_head_dim;
            let layer_n_kv = k_out_dim / layer_head_dim;

            let rope_factor = config.partial_rotary_factor_for_layer(i);
            let rope_dim = (layer_head_dim as f64 * rope_factor) as usize;

            let attn_cfg = LayerAttnConfig {
                n_heads: layer_n_heads,
                n_kv_heads: layer_n_kv,
                head_dim: layer_head_dim,
                rope_dim,
                is_full_attn: is_full,
            };

            let v_out_dim = k_out_dim; // V matches K dimensions
            let o_in_dim = q_out_dim; // o_proj input = n_heads * head_dim

            let q_proj = load_linear(&q_name, q_out_dim, hidden_size)?;
            let k_proj = load_linear(&k_name, k_out_dim, hidden_size)?;
            let v_proj = load_linear(
                &format!("{}.self_attn.v_proj.weight", prefix),
                v_out_dim,
                hidden_size,
            )?;
            let o_proj = load_linear(
                &format!("{}.self_attn.o_proj.weight", prefix),
                hidden_size,
                o_in_dim,
            )?;

            let q_norm_weight = load_f32_norm(&format!("{}.self_attn.q_norm.weight", prefix))?;
            let k_norm_weight = load_f32_norm(&format!("{}.self_attn.k_norm.weight", prefix))?;

            let input_layernorm = load_f32_norm(&format!("{}.input_layernorm.weight", prefix))?;
            let post_attention_layernorm =
                load_f32_norm(&format!("{}.post_attention_layernorm.weight", prefix))?;

            // Gemma 4 additional MLP norms (optional — fall back to 2-norm if missing)
            let pre_feedforward_layernorm =
                load_f32_norm(&format!("{}.pre_feedforward_layernorm.weight", prefix)).ok();
            let post_feedforward_layernorm =
                load_f32_norm(&format!("{}.post_feedforward_layernorm.weight", prefix)).ok();

            let gate_proj = load_linear(
                &format!("{}.mlp.gate_proj.weight", prefix),
                config.intermediate(),
                hidden_size,
            )?;
            let up_proj = load_linear(
                &format!("{}.mlp.up_proj.weight", prefix),
                config.intermediate(),
                hidden_size,
            )?;
            let down_proj = load_linear(
                &format!("{}.mlp.down_proj.weight", prefix),
                hidden_size,
                config.intermediate(),
            )?;

            // PLE per-layer components
            let (ple_gate, ple_proj, ple_post_norm) = if ple_dim > 0 {
                let g = load_linear(
                    &format!("{}.per_layer_input_gate.weight", prefix),
                    ple_dim,
                    hidden_size,
                )?;
                let p = load_linear(
                    &format!("{}.per_layer_projection.weight", prefix),
                    hidden_size,
                    ple_dim,
                )?;
                let n = load_f32_norm(&format!("{}.post_per_layer_input_norm.weight", prefix))?;
                (Some(g), Some(p), Some(n))
            } else {
                (None, None, None)
            };

            let layer_scalar = load_scalar(&format!("{}.layer_scalar", prefix)).unwrap_or(1.0);

            layers.push(LayerWeights {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm_weight,
                k_norm_weight,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                gate_proj,
                up_proj,
                down_proj,
                ple_gate,
                ple_proj,
                ple_post_norm,
                layer_scalar,
                attn_cfg,
            });

            if (i + 1) % 10 == 0 || i + 1 == n_layers {
                eprintln!("    loaded layer {}/{}", i + 1, n_layers);
            }
        }

        // 7. Final norm
        let final_norm = load_f32_norm("model.norm.weight")?;

        // 8. LM head — tied to embeddings or separate
        let lm_head = if config.tie_word_embeddings == Some(true) {
            None
        } else {
            let name = "lm_head.weight";
            if tensors.tensor(name).is_ok() {
                Some(load_linear(name, vocab_size, hidden_size)?)
            } else {
                None // fall back to tied
            }
        };

        // 9. Build RoPE caches
        // Sliding: theta=10K, rope_dim=256 (head_dim for sliding)
        // Full-attn: theta=1M, rope_dim=128 (head_dim_full * 0.25 = 512*0.25)
        let max_pos_sliding = config.sliding_window.unwrap_or(512) + 64;
        let sliding_head_dim = head_dim_cfg; // 256
        let rope_sliding = RopeCache::build(
            &device,
            config.rope_theta,
            sliding_head_dim,
            max_pos_sliding,
        );

        // For full-attn layers, determine head_dim from first full-attn layer
        let full_head_dim = layers
            .iter()
            .find(|l| l.attn_cfg.is_full_attn)
            .map(|l| l.attn_cfg.head_dim)
            .unwrap_or(head_dim_cfg * 2);
        let full_rope_dim =
            (full_head_dim as f64 * config.partial_rotary_factor.unwrap_or(0.25)) as usize;
        let max_pos_full = 8192; // reasonable default for full-attn decode
        let rope_full = RopeCache::build(
            &device,
            config.global_rope_theta.unwrap_or(1_000_000.0),
            full_rope_dim,
            max_pos_full,
        );

        eprintln!(
            "  bf16: RoPE caches — sliding: dim={} max_pos={}, full: dim={} max_pos={}",
            sliding_head_dim, max_pos_sliding, full_rope_dim, max_pos_full
        );

        // 10. KV caches
        let kv_caches = (0..n_layers).map(|_| KvCache::new()).collect();

        let softcap = config.final_logit_softcapping.map(|v| v as f32);
        let attn_scale = config
            .query_pre_attn_scalar
            .map(|s| 1.0 / (s as f32).sqrt())
            .unwrap_or(1.0 / (head_dim_cfg as f32).sqrt());

        let ple_input_scale = 1.0 / (2.0f32).sqrt(); // 0.7071
        let ple_model_proj_scale = 1.0 / (hidden_size as f32).sqrt();

        eprintln!(
            "  bf16: model loaded — embed_scale={:.4}, attn_scale={:.6}, softcap={:?}",
            (hidden_size as f32).sqrt(),
            attn_scale,
            softcap
        );

        Ok(Self {
            embed_tokens,
            embed_scale: (hidden_size as f32).sqrt(),
            ple_embed,
            ple_model_proj,
            ple_proj_norm_weight,
            ple_dim,
            ple_input_scale,
            ple_model_proj_scale,
            layers,
            final_norm,
            lm_head,
            config,
            hidden_size,
            n_layers,
            vocab_size,
            softcap,
            attn_scale,
            rope_sliding,
            rope_full,
            kv_caches,
            kernels,
            device,
        })
    }

    /// Clear all KV caches.
    pub fn clear_kv_cache(&mut self) {
        for cache in &mut self.kv_caches {
            cache.clear();
        }
    }

    /// Print model summary.
    pub fn summary(&self) {
        eprintln!(
            "Bf16Transformer: {} layers, hidden={}, vocab={}",
            self.n_layers, self.hidden_size, self.vocab_size
        );
        eprintln!(
            "  PLE: dim={}, embed_scale={:.4}, softcap={:?}",
            self.ple_dim, self.embed_scale, self.softcap
        );
        let n_full = self
            .layers
            .iter()
            .filter(|l| l.attn_cfg.is_full_attn)
            .count();
        eprintln!(
            "  Attention: {} sliding + {} full-attn layers",
            self.n_layers - n_full,
            n_full
        );
        if let Some(l) = self.layers.first() {
            eprintln!(
                "  Sliding: heads={}, kv={}, head_dim={}",
                l.attn_cfg.n_heads, l.attn_cfg.n_kv_heads, l.attn_cfg.head_dim
            );
        }
        if let Some(l) = self.layers.iter().find(|l| l.attn_cfg.is_full_attn) {
            eprintln!(
                "  Full-attn: heads={}, kv={}, head_dim={}",
                l.attn_cfg.n_heads, l.attn_cfg.n_kv_heads, l.attn_cfg.head_dim
            );
        }
    }

    // ---------------------------------------------------------------
    // Forward pass (single token decode)
    // ---------------------------------------------------------------

    /// Forward pass for a single token. Returns logits as f32 vec [vocab_size].
    ///
    /// Mixed precision: hidden states are F32 Metal buffers throughout,
    /// weights stay as BF16 tensors. This prevents precision loss across 42
    /// layers while keeping memory usage identical to pure BF16.
    ///
    /// Split-borrow design: the only mutable state is `kv_caches`. All weight
    /// access, kernel dispatch, and tensor allocation go through shared refs.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>> {
        let k = &self.kernels;
        let hs = self.hidden_size;

        // 1. Embed: lookup BF16 row, scale IN BF16 (matches Python's BF16 precision),
        //    then convert to F32 for subsequent computation.
        //    This is critical: BF16 vs F32 scaling produces different rounding that
        //    compounds through 42 layers of nonlinear computation.
        let embed_bf16 = Self::embed_lookup(
            &self.device,
            &self.embed_tokens,
            hs,
            self.vocab_size,
            token_id,
        )?;
        // Scale in BF16 on CPU (matching Python's BF16 arithmetic)
        let embed_data = embed_bf16.to_bf16_vec();
        let scale_bf16 = half::bf16::from_f32(self.embed_scale);
        let scaled_f32: Vec<f32> = embed_data
            .iter()
            .map(|&v| (v * scale_bf16).to_f32())
            .collect();
        let mut hidden = f32_buffer(&self.device, &scaled_f32);

        // 2. PLE pre-computation (done ONCE from initial embeddings, not per-layer)
        // per_layer_input = (norm(model_proj @ embeds * scale) + token_ple) * input_scale
        // Note: PLE model projection uses the BF16 embed (before F32 conversion) since
        // ple_model_proj is a Bf16Linear. We use run_matvec_mixed for F32 hidden input.
        let ple_per_layer: Option<Vec<Vec<f32>>> = if self.ple_dim > 0 {
            let ple_embed = self.ple_embed.as_ref().unwrap();
            let total_ple = self.n_layers * self.ple_dim;
            let token_ple_tensor = Self::ple_embed_lookup(
                &self.device,
                ple_embed,
                total_ple,
                self.vocab_size,
                token_id,
            )?;
            // PLE embedding has internal scale = sqrt(ple_dim) = 16.0 for ple_dim=256.
            // The exported weights are unscaled, so we multiply here.
            let ple_embed_scale = (self.ple_dim as f32).sqrt();
            let token_ple: Vec<f32> = token_ple_tensor
                .to_f32_vec()
                .into_iter()
                .map(|v| half::bf16::from_f32(v * ple_embed_scale).to_f32())
                .collect();

            // Model projection: [n_layers*ple_dim, hidden] @ embeds -> [n_layers*ple_dim]
            // Use mixed matvec: BF16 weight x F32 hidden -> F32 output
            let ple_proj_ref = self.ple_model_proj.as_ref().unwrap();
            let model_proj_buf = new_f32_buffer(&self.device, total_ple);
            k.run_matvec_mixed(
                &ple_proj_ref.weight,
                &hidden,
                &model_proj_buf,
                total_ple as u32,
                hs as u32,
            )?;
            // Round model projection output to BF16 precision (matches Python)
            let model_proj_data: Vec<f32> = f32_buffer_to_vec(&model_proj_buf, total_ple)
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect();

            let eps = self.config.rms_norm_eps as f32;
            let norm_weight_ptr =
                self.ple_proj_norm_weight.as_ref().unwrap().contents() as *const f32;
            let norm_weight = unsafe { std::slice::from_raw_parts(norm_weight_ptr, self.ple_dim) };

            let mut per_layer = Vec::with_capacity(self.n_layers);
            for li in 0..self.n_layers {
                let start = li * self.ple_dim;
                let mp_slice = &model_proj_data[start..start + self.ple_dim];

                // Scale model projection, round to BF16
                let mp_scaled: Vec<f32> = mp_slice
                    .iter()
                    .map(|v| bf16::from_f32(v * self.ple_model_proj_scale).to_f32())
                    .collect();

                // RMSNorm the scaled model projection, round to BF16
                let sum_sq: f32 = mp_scaled.iter().map(|x| x * x).sum();
                let rms = (sum_sq / self.ple_dim as f32 + eps).sqrt();
                let mp_normed: Vec<f32> = mp_scaled
                    .iter()
                    .enumerate()
                    .map(|(d, v)| bf16::from_f32((v / rms) * norm_weight[d]).to_f32())
                    .collect();

                // Combine: (normed_model_proj + token_ple) * input_scale, round to BF16
                let tp_slice = &token_ple[start..start + self.ple_dim];
                let combined: Vec<f32> = mp_normed
                    .iter()
                    .zip(tp_slice)
                    .map(|(mp, tp)| bf16::from_f32((mp + tp) * self.ple_input_scale).to_f32())
                    .collect();

                per_layer.push(combined);
            }
            Some(per_layer)
        } else {
            None
        };

        // 3. Layer loop — manually split borrows
        let eps = self.config.rms_norm_eps as f32;
        let sliding_window = self.config.sliding_window;
        let attn_scale = self.attn_scale;

        let debug_layers = std::env::var("CLR_DEBUG_LAYERS").is_ok();

        // Debug: print embedding stats
        if debug_layers && pos == 0 {
            let h_data = f32_buffer_to_vec(&hidden, hs);
            let norm: f32 = h_data.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!(
                "  RUST embed: norm={:.4} first3=[{:.4}, {:.4}, {:.4}]",
                norm, h_data[0], h_data[1], h_data[2]
            );
        }

        for layer_idx in 0..self.n_layers {
            hidden = forward_layer_split(
                &self.kernels,
                &self.device,
                &self.layers[layer_idx],
                &mut self.kv_caches[layer_idx],
                layer_idx,
                hidden,
                pos,
                ple_per_layer.as_ref().map(|v| v[layer_idx].as_slice()),
                eps,
                hs,
                attn_scale,
                sliding_window,
                self.ple_dim,
                if self.layers[layer_idx].attn_cfg.is_full_attn {
                    &self.rope_full
                } else {
                    &self.rope_sliding
                },
            )?;

            // Round hidden state to BF16 precision after each layer.
            // This matches Python's BF16 model behavior where the hidden state
            // is stored as BF16 between layers. Without this, F32 accumulation
            // diverges from BF16 through nonlinear ops (SiLU, softmax).
            k.run_f32_round_bf16(&hidden, hs as u32)?;

            // Debug: print per-layer hidden state stats
            if debug_layers && pos == 0 {
                let h_data = f32_buffer_to_vec(&hidden, hs);
                let norm: f32 = h_data.iter().map(|x| x * x).sum::<f32>().sqrt();
                let mean: f32 = h_data.iter().sum::<f32>() / hs as f32;
                eprintln!(
                    "  RUST L{:2}: norm={:10.4} mean={:10.6} first3=[{:.4}, {:.4}, {:.4}]",
                    layer_idx, norm, mean, h_data[0], h_data[1], h_data[2]
                );
            }
        }

        // 4. Final norm (F32 -> F32, then round to BF16 precision)
        let normed = new_f32_buffer(&self.device, hs);
        k.run_f32_rms_norm(&hidden, &self.final_norm, &normed, hs as u32, eps)?;
        k.run_f32_round_bf16(&normed, hs as u32)?;

        // 5. LM head: BF16 weights x F32 normed -> F32 logits
        let logits = new_f32_buffer(&self.device, self.vocab_size);
        if let Some(ref lm_head) = self.lm_head {
            k.run_matvec_mixed(
                &lm_head.weight,
                &normed,
                &logits,
                lm_head.out_dim as u32,
                lm_head.in_dim as u32,
            )?;
        } else {
            k.run_matvec_mixed(
                &self.embed_tokens,
                &normed,
                &logits,
                self.vocab_size as u32,
                hs as u32,
            )?;
        }
        k.run_f32_round_bf16(&logits, self.vocab_size as u32)?;

        // 6. Softcap (F32 -> F32)
        if let Some(cap) = self.softcap {
            let capped = new_f32_buffer(&self.device, self.vocab_size);
            k.run_f32_softcap(&logits, &capped, cap, self.vocab_size as u32)?;
            Ok(f32_buffer_to_vec(&capped, self.vocab_size))
        } else {
            Ok(f32_buffer_to_vec(&logits, self.vocab_size))
        }
    }

    // ---------------------------------------------------------------
    // Embedding lookup (CPU row extraction -> BF16 tensor)
    // ---------------------------------------------------------------

    fn embed_lookup(
        device: &MetalDevice,
        embed_tokens: &Bf16Tensor,
        hidden_size: usize,
        vocab_size: usize,
        token_id: u32,
    ) -> Result<Bf16Tensor> {
        let tid = token_id as usize;
        anyhow::ensure!(
            tid < vocab_size,
            "token_id {} >= vocab_size {}",
            tid,
            vocab_size
        );
        let ptr = embed_tokens.buffer.contents() as *const bf16;
        let row_start = tid * hidden_size;
        let row = unsafe { std::slice::from_raw_parts(ptr.add(row_start), hidden_size) };
        Bf16Tensor::from_bf16_slice(device, row, vec![hidden_size])
    }

    fn ple_embed_lookup(
        device: &MetalDevice,
        ple_embed: &Bf16Tensor,
        total_ple: usize,
        vocab_size: usize,
        token_id: u32,
    ) -> Result<Bf16Tensor> {
        let tid = token_id as usize;
        anyhow::ensure!(
            tid < vocab_size,
            "token_id {} >= vocab_size {}",
            tid,
            vocab_size
        );
        let ptr = ple_embed.buffer.contents() as *const bf16;
        let row_start = tid * total_ple;
        let row = unsafe { std::slice::from_raw_parts(ptr.add(row_start), total_ple) };
        Bf16Tensor::from_bf16_slice(device, row, vec![total_ple])
    }
}

// ---------------------------------------------------------------------------
// Free functions for split-borrow forward pass
// ---------------------------------------------------------------------------

/// Apply RoPE in-place on an F32 slice. Rotates the first `rope_dim` dimensions per head.
fn apply_rope_f32(
    data: &mut [f32],
    rope_cache: &RopeCache,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
) -> Result<()> {
    if rope_dim == 0 {
        return Ok(());
    }
    anyhow::ensure!(
        pos < rope_cache.max_pos,
        "pos {} >= max_pos {}",
        pos,
        rope_cache.max_pos
    );

    let half_rope = rope_dim / 2;

    let cos_ptr = rope_cache.cos.contents() as *const f32;
    let sin_ptr = rope_cache.sin.contents() as *const f32;
    let cos = unsafe {
        std::slice::from_raw_parts(cos_ptr.add(pos * rope_cache.half_dim), rope_cache.half_dim)
    };
    let sin = unsafe {
        std::slice::from_raw_parts(sin_ptr.add(pos * rope_cache.half_dim), rope_cache.half_dim)
    };

    for h in 0..n_heads {
        let base = h * head_dim;
        for d in 0..half_rope {
            let x1 = data[base + d];
            let x2 = data[base + d + half_rope];
            data[base + d] = x1 * cos[d] - x2 * sin[d];
            data[base + d + half_rope] = x1 * sin[d] + x2 * cos[d];
        }
    }
    Ok(())
}

/// Single-layer forward with split borrows (no `&mut self`).
/// All hidden states are F32 Metal buffers; weights remain BF16.
#[allow(clippy::too_many_arguments)]
fn forward_layer_split(
    k: &Bf16Kernels,
    device: &MetalDevice,
    layer: &LayerWeights,
    kv: &mut KvCache,
    _layer_idx: usize,
    hidden: Buffer, // F32
    pos: usize,
    ple_per_layer_input: Option<&[f32]>,
    eps: f32,
    hs: usize,
    attn_scale: f32,
    sliding_window: Option<usize>,
    ple_dim: usize,
    rope_cache: &RopeCache,
) -> Result<Buffer> {
    let hs_u32 = hs as u32;
    let has_4_norms = layer.pre_feedforward_layernorm.is_some();
    let debug = std::env::var("CLR_DEBUG_LAYERS").is_ok() && pos == 0 && _layer_idx == 4;

    // -- Pre-attention norm (F32 -> F32, then round to BF16 precision) --
    let normed = new_f32_buffer(device, hs);
    k.run_f32_rms_norm(&hidden, &layer.input_layernorm, &normed, hs_u32, eps)?;
    k.run_f32_round_bf16(&normed, hs_u32)?; // match Python's BF16 norm output

    if debug {
        let v = f32_buffer_to_vec(&normed, hs);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "  DBG L0 input_norm: norm={:.4} first3=[{:.4}, {:.4}, {:.4}]",
            norm, v[0], v[1], v[2]
        );
    }

    // -- Self-attention (F32 hidden -> F32 attn_out) --
    let attn_out = forward_attention_split(
        k,
        device,
        layer,
        kv,
        pos,
        &normed,
        attn_scale,
        sliding_window,
        rope_cache,
        eps,
        hs,
    )?;

    if debug {
        let v = f32_buffer_to_vec(&attn_out, hs);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "  DBG L0 attn_out:   norm={:.4} first3=[{:.4}, {:.4}, {:.4}]",
            norm, v[0], v[1], v[2]
        );
    }

    // -- Post-attention norm + residual --
    // Gemma 4 (4-norm): norm(attn_out) + residual
    // Llama (2-norm):    attn_out + residual, then norm before MLP
    let post_attn = if has_4_norms {
        // Gemma 4: post_attention_layernorm applied to attn output BEFORE residual add
        let attn_normed = new_f32_buffer(device, hs);
        k.run_f32_rms_norm(
            &attn_out,
            &layer.post_attention_layernorm,
            &attn_normed,
            hs_u32,
            eps,
        )?;
        k.run_f32_round_bf16(&attn_normed, hs_u32)?;
        let result = new_f32_buffer(device, hs);
        k.run_f32_add(&hidden, &attn_normed, &result, hs_u32)?;
        k.run_f32_round_bf16(&result, hs_u32)?;
        result
    } else {
        // Standard pre-norm: residual add first, then norm before MLP
        let result = new_f32_buffer(device, hs);
        k.run_f32_add(&hidden, &attn_out, &result, hs_u32)?;
        k.run_f32_round_bf16(&result, hs_u32)?;
        result
    };

    // -- Pre-MLP norm (F32 -> F32, rounded to BF16) --
    let mlp_input = if has_4_norms {
        // Gemma 4: separate pre_feedforward_layernorm
        let normed2 = new_f32_buffer(device, hs);
        k.run_f32_rms_norm(
            &post_attn,
            layer.pre_feedforward_layernorm.as_ref().unwrap(),
            &normed2,
            hs_u32,
            eps,
        )?;
        k.run_f32_round_bf16(&normed2, hs_u32)?;
        normed2
    } else {
        // Standard: post_attention_layernorm IS the pre-MLP norm
        let normed2 = new_f32_buffer(device, hs);
        k.run_f32_rms_norm(
            &post_attn,
            &layer.post_attention_layernorm,
            &normed2,
            hs_u32,
            eps,
        )?;
        k.run_f32_round_bf16(&normed2, hs_u32)?;
        normed2
    };

    // -- MLP (mixed precision: BF16 weights x F32 hidden -> F32) --
    let inter_dim = layer.gate_proj.out_dim;
    let inter_u32 = inter_dim as u32;

    let gate = new_f32_buffer(device, inter_dim);
    k.run_matvec_mixed(
        &layer.gate_proj.weight,
        &mlp_input,
        &gate,
        inter_u32,
        hs_u32,
    )?;
    k.run_f32_round_bf16(&gate, inter_u32)?;

    let up = new_f32_buffer(device, inter_dim);
    k.run_matvec_mixed(&layer.up_proj.weight, &mlp_input, &up, inter_u32, hs_u32)?;
    k.run_f32_round_bf16(&up, inter_u32)?;

    if debug {
        let gv = f32_buffer_to_vec(&gate, inter_dim);
        let uv = f32_buffer_to_vec(&up, inter_dim);
        let gn: f32 = gv.iter().map(|x| x * x).sum::<f32>().sqrt();
        let un: f32 = uv.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "  DBG L{} gate: norm={:.4} first3=[{:.4},{:.4},{:.4}]",
            _layer_idx, gn, gv[0], gv[1], gv[2]
        );
        eprintln!(
            "  DBG L{} up:   norm={:.4} first3=[{:.4},{:.4},{:.4}]",
            _layer_idx, un, uv[0], uv[1], uv[2]
        );
    }

    let gated = new_f32_buffer(device, inter_dim);
    k.run_f32_gated_silu(&gate, &up, &gated, inter_u32)?;
    k.run_f32_round_bf16(&gated, inter_u32)?;

    if debug {
        let sv = f32_buffer_to_vec(&gated, inter_dim);
        let sn: f32 = sv.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "  DBG L{} silu: norm={:.4} first3=[{:.4},{:.4},{:.4}]",
            _layer_idx, sn, sv[0], sv[1], sv[2]
        );
    }

    let mlp_out = new_f32_buffer(device, hs);
    k.run_matvec_mixed(&layer.down_proj.weight, &gated, &mlp_out, hs_u32, inter_u32)?;
    k.run_f32_round_bf16(&mlp_out, hs_u32)?;

    if debug {
        let v = f32_buffer_to_vec(&mlp_out, hs);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "  DBG L{} mlp:  norm={:.4} first3=[{:.4}, {:.4}, {:.4}]",
            _layer_idx, norm, v[0], v[1], v[2]
        );
    }

    // -- Post-MLP norm + residual --
    let post_mlp = if has_4_norms {
        // Gemma 4: post_feedforward_layernorm on MLP output, then residual add
        let mlp_normed = new_f32_buffer(device, hs);
        k.run_f32_rms_norm(
            &mlp_out,
            layer.post_feedforward_layernorm.as_ref().unwrap(),
            &mlp_normed,
            hs_u32,
            eps,
        )?;
        k.run_f32_round_bf16(&mlp_normed, hs_u32)?;
        let result = new_f32_buffer(device, hs);
        k.run_f32_add(&post_attn, &mlp_normed, &result, hs_u32)?;
        k.run_f32_round_bf16(&result, hs_u32)?;
        result
    } else {
        // Standard: just residual add
        let result = new_f32_buffer(device, hs);
        k.run_f32_add(&post_attn, &mlp_out, &result, hs_u32)?;
        k.run_f32_round_bf16(&result, hs_u32)?;
        result
    };

    // -- PLE (pre-computed per-layer input) --
    let post_ple = if ple_dim > 0 {
        if let Some(ple_input) = ple_per_layer_input {
            forward_ple_split(k, device, layer, &post_mlp, ple_input, eps, hs, ple_dim)?
        } else {
            post_mlp
        }
    } else {
        post_mlp
    };

    // -- Layer scalar --
    let scalar = layer.layer_scalar;
    if (scalar - 1.0).abs() > 1e-6 {
        let scaled = new_f32_buffer(device, hs);
        k.run_f32_scale(&post_ple, &scaled, scalar, hs_u32)?;
        k.run_f32_round_bf16(&scaled, hs_u32)?;
        Ok(scaled)
    } else {
        Ok(post_ple)
    }
}

/// Self-attention forward (single token) with split borrows.
/// Takes F32 normed hidden, returns F32 attention output.
fn forward_attention_split(
    k: &Bf16Kernels,
    device: &MetalDevice,
    layer: &LayerWeights,
    kv: &mut KvCache,
    pos: usize,
    normed: &Buffer, // F32
    attn_scale: f32,
    sliding_window: Option<usize>,
    rope_cache: &RopeCache,
    eps: f32,
    hs: usize,
) -> Result<Buffer> {
    let ac = &layer.attn_cfg;
    let n_heads = ac.n_heads;
    let n_kv = ac.n_kv_heads;
    let head_dim = ac.head_dim;
    let rope_dim = ac.rope_dim;
    let is_full = ac.is_full_attn;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;

    // Q/K/V projections: BF16 weights x F32 hidden -> F32 output
    let q_buf = new_f32_buffer(device, q_dim);
    k.run_matvec_mixed(
        &layer.q_proj.weight,
        normed,
        &q_buf,
        q_dim as u32,
        hs as u32,
    )?;

    let k_buf = new_f32_buffer(device, kv_dim);
    k.run_matvec_mixed(
        &layer.k_proj.weight,
        normed,
        &k_buf,
        kv_dim as u32,
        hs as u32,
    )?;

    let v_buf = new_f32_buffer(device, kv_dim);
    k.run_matvec_mixed(
        &layer.v_proj.weight,
        normed,
        &v_buf,
        kv_dim as u32,
        hs as u32,
    )?;

    // Read F32 data to CPU for per-head QK-norm and RoPE.
    // Round to BF16 precision on CPU to match Python's BF16 intermediate storage.
    let q_data: Vec<f32> = f32_buffer_to_vec(&q_buf, q_dim)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let k_data: Vec<f32> = f32_buffer_to_vec(&k_buf, kv_dim)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let v_data: Vec<f32> = f32_buffer_to_vec(&v_buf, kv_dim)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();

    // QK-norm (per-head RMSNorm on CPU in F32)
    let q_norm_weight = unsafe {
        std::slice::from_raw_parts(layer.q_norm_weight.contents() as *const f32, head_dim)
    };
    let k_norm_weight = unsafe {
        std::slice::from_raw_parts(layer.k_norm_weight.contents() as *const f32, head_dim)
    };

    // QK-norm with BF16 rounding after each per-head result
    let mut q_normed = vec![0.0f32; q_dim];
    for h in 0..n_heads {
        let hd = &q_data[h * head_dim..(h + 1) * head_dim];
        let ho = &mut q_normed[h * head_dim..(h + 1) * head_dim];
        let sum_sq: f32 = hd.iter().map(|x| x * x).sum();
        let rms = (sum_sq / head_dim as f32 + eps).sqrt();
        for d in 0..head_dim {
            ho[d] = bf16::from_f32((hd[d] / rms) * q_norm_weight[d]).to_f32();
        }
    }

    let mut k_normed = vec![0.0f32; kv_dim];
    for h in 0..n_kv {
        let hd = &k_data[h * head_dim..(h + 1) * head_dim];
        let ho = &mut k_normed[h * head_dim..(h + 1) * head_dim];
        let sum_sq: f32 = hd.iter().map(|x| x * x).sum();
        let rms = (sum_sq / head_dim as f32 + eps).sqrt();
        for d in 0..head_dim {
            ho[d] = bf16::from_f32((hd[d] / rms) * k_norm_weight[d]).to_f32();
        }
    }

    // RoPE (CPU — partial rotation for full-attn layers)
    // Round to BF16 after RoPE to match Python's BF16 storage
    apply_rope_f32(&mut q_normed, rope_cache, n_heads, head_dim, rope_dim, pos)?;
    for v in q_normed.iter_mut() {
        *v = bf16::from_f32(*v).to_f32();
    }
    apply_rope_f32(&mut k_normed, rope_cache, n_kv, head_dim, rope_dim, pos)?;
    for v in k_normed.iter_mut() {
        *v = bf16::from_f32(*v).to_f32();
    }

    // V-norm: Gemma 4 applies RMSNorm WITHOUT scale to V per-head.
    // This is a unit normalization: v_head / rms(v_head).
    // Critical for controlling attention output magnitude.
    // Round to BF16 after each per-head V-norm.
    let mut v_normed = vec![0.0f32; kv_dim];
    for h in 0..n_kv {
        let s = h * head_dim;
        let e = s + head_dim;
        let v_head = &v_data[s..e];
        let sum_sq: f32 = v_head.iter().map(|x| x * x).sum();
        let rms = (sum_sq / head_dim as f32 + eps).sqrt();
        for d in 0..head_dim {
            v_normed[s + d] = bf16::from_f32(v_head[d] / rms).to_f32();
        }
    }

    // Store K/V in F32 cache (already BF16-rounded values).
    kv.push_f32(k_normed.clone(), v_normed.clone());
    let seq_len = kv.len();

    // GQA attention on CPU in F32 (seq_len=1 decode: just dot products + softmax)
    let heads_per_kv = n_heads / n_kv;
    let mut attn_output = vec![0.0f32; n_heads * head_dim];

    for h in 0..n_heads {
        let kv_head = h / heads_per_kv;
        let q_vec = &q_normed[h * head_dim..(h + 1) * head_dim];

        // Compute Q . K^T scores over cached positions
        let mut scores = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let k_head = &kv.k_cache[t][kv_head * head_dim..(kv_head + 1) * head_dim];
            let dot: f32 = q_vec.iter().zip(k_head).map(|(a, b)| a * b).sum();
            scores.push(dot * attn_scale);
        }

        // Sliding window mask
        if !is_full {
            let window = sliding_window.unwrap_or(512);
            for t in 0..seq_len {
                if pos >= window && t < pos + 1 - window {
                    scores[t] = f32::NEG_INFINITY;
                }
            }
        }

        // Softmax
        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_scores: Vec<f32> = scores.iter().map(|&s| (s - max_score).exp()).collect();
        let exp_sum: f32 = exp_scores.iter().sum();

        // Weighted sum of V
        let head_out = &mut attn_output[h * head_dim..(h + 1) * head_dim];
        for t in 0..seq_len {
            let w = exp_scores[t] / exp_sum;
            let v_head = &kv.v_cache[t][kv_head * head_dim..(kv_head + 1) * head_dim];
            for d in 0..head_dim {
                head_out[d] += w * v_head[d];
            }
        }
    }

    // Round attention output to BF16 precision before O-projection
    for v in attn_output.iter_mut() {
        *v = bf16::from_f32(*v).to_f32();
    }

    // O-projection: BF16 weights x F32 attn_output -> F32 result
    let attn_f32 = f32_buffer(device, &attn_output);
    let o_out = new_f32_buffer(device, hs);
    k.run_matvec_mixed(
        &layer.o_proj.weight,
        &attn_f32,
        &o_out,
        hs as u32,
        q_dim as u32,
    )?;
    k.run_f32_round_bf16(&o_out, hs as u32)?;
    Ok(o_out)
}

/// PLE forward with pre-computed per-layer input.
/// All hidden states are F32 Metal buffers.
///
/// The per-layer input was pre-computed from initial embeddings:
///   per_layer_input = (norm(model_proj @ embeds * scale) + token_ple) * input_scale
///
/// Per-layer forward:
///   gate = silu(gate_weight @ hidden)          [ple_dim]
///   gated = gate * per_layer_input             [ple_dim]
///   projected = projection_weight @ gated      [hidden_size]
///   normed = rms_norm(projected)               [hidden_size]
///   output = hidden + normed
fn forward_ple_split(
    k: &Bf16Kernels,
    device: &MetalDevice,
    layer: &LayerWeights,
    hidden: &Buffer, // F32
    ple_input: &[f32],
    eps: f32,
    hs: usize,
    ple_dim: usize,
) -> Result<Buffer> {
    let ple_gate = match &layer.ple_gate {
        Some(g) => {
            if std::env::var("CLR_DEBUG_LAYERS").is_ok() {
                eprintln!("  PLE: gate loaded, weight dim={}x{}", g.out_dim, g.in_dim);
            }
            g
        }
        None => {
            if std::env::var("CLR_DEBUG_LAYERS").is_ok() {
                eprintln!("  PLE: NO gate for this layer — passthrough");
            }
            let data = f32_buffer_to_vec(hidden, hs);
            return Ok(f32_buffer(device, &data));
        }
    };
    let ple_proj = layer.ple_proj.as_ref().unwrap();
    let ple_post_norm = layer.ple_post_norm.as_ref().unwrap();
    let ple_u32 = ple_dim as u32;

    // 1. Gate: silu(gate_weight @ hidden) -> [ple_dim]
    //    BF16 weight x F32 hidden -> F32
    let gate_raw = new_f32_buffer(device, ple_dim);
    k.run_matvec_mixed(&ple_gate.weight, hidden, &gate_raw, ple_u32, hs as u32)?;
    k.run_f32_round_bf16(&gate_raw, ple_u32)?;
    let gate_silu = new_f32_buffer(device, ple_dim);
    k.run_f32_silu(&gate_raw, &gate_silu, ple_u32)?;
    k.run_f32_round_bf16(&gate_silu, ple_u32)?;

    // 2. Multiply gate with pre-computed per-layer input (both F32)
    let ple_input_buf = f32_buffer(device, ple_input);
    let gated = new_f32_buffer(device, ple_dim);
    k.run_f32_mul(&gate_silu, &ple_input_buf, &gated, ple_u32)?;
    k.run_f32_round_bf16(&gated, ple_u32)?;

    // 3. Project: per_layer_projection @ gated -> [hidden_size]
    //    BF16 weight x F32 gated -> F32
    let projected = new_f32_buffer(device, hs);
    k.run_matvec_mixed(&ple_proj.weight, &gated, &projected, hs as u32, ple_u32)?;
    k.run_f32_round_bf16(&projected, hs as u32)?;

    // 4. Norm the projection (F32 -> F32)
    let normed = new_f32_buffer(device, hs);
    k.run_f32_rms_norm(&projected, ple_post_norm, &normed, hs as u32, eps)?;
    k.run_f32_round_bf16(&normed, hs as u32)?;

    // 5. Residual add: hidden + normed_projection (F32 -> F32)
    if std::env::var("CLR_DEBUG_LAYERS").is_ok() {
        let nv = f32_buffer_to_vec(&normed, hs);
        let hv = f32_buffer_to_vec(hidden, hs);
        let pn: f32 = nv.iter().map(|x| x * x).sum::<f32>().sqrt();
        let hn: f32 = hv.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "  PLE residual: hidden_norm={:.4}, ple_proj_norm={:.4}, ratio={:.6}",
            hn,
            pn,
            pn / hn
        );
    }
    let result = new_f32_buffer(device, hs);
    k.run_f32_add(hidden, &normed, &result, hs as u32)?;
    k.run_f32_round_bf16(&result, hs as u32)?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;

    #[test]
    fn test_rope_cache_build() {
        let device = MetalDevice::system_default().unwrap();
        let cache = RopeCache::build(&device, 10000.0, 256, 16);
        assert_eq!(cache.half_dim, 128);
        assert_eq!(cache.max_pos, 16);

        // Position 0 should have cos=1, sin=0 for all dims
        let cos_ptr = cache.cos.contents() as *const f32;
        let cos = unsafe { std::slice::from_raw_parts(cos_ptr, 128) };
        for d in 0..128 {
            assert!((cos[d] - 1.0).abs() < 1e-5, "cos[{}]={}", d, cos[d]);
        }
    }

    #[test]
    fn test_f32_buffer() {
        let device = MetalDevice::system_default().unwrap();
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let buf = f32_buffer(&device, &data);
        let ptr = buf.contents() as *const f32;
        let slice = unsafe { std::slice::from_raw_parts(ptr, 4) };
        assert_eq!(slice, &[1.0, 2.0, 3.0, 4.0]);
    }
}
