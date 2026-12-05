//! Random Rotation KV-Cache Compression.
//!
//! The KV cache in transformer attention is dominated by a low-rank coherent
//! subspace (the CLR-eligible channels).  By applying a fixed orthogonal
//! rotation Pi to each head vector before scalar quantization, inter-channel
//! correlations are broken and the quantization error distributes uniformly
//! across all dimensions rather than concentrating on the coherent ones.
//!
//! After quantization + dequantization in the rotated basis, we rotate back
//! with Pi^T.  The rotation is deterministic (seeded QR of randn) so it can be
//! shared between encoder and decoder without transmitting the matrix.
//!
//! For very low bit-widths (v_bits <= 2), a two-pass residual scheme is used:
//! quantize, compute residual, quantize residual with a second codebook, add
//! back.  This roughly halves the MSE at the cost of 2x memory for values.

use super::lloyd_max::{self, LloydMaxCodebook};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// ---------------------------------------------------------------------------
// Rotation matrix construction
// ---------------------------------------------------------------------------

/// Build a deterministic orthogonal rotation matrix of size `head_dim x head_dim`
/// via QR decomposition of a random Gaussian matrix.
///
/// Stored as flat row-major `Vec<f32>` of length `head_dim^2`.
/// The seed ensures reproducibility across encoder/decoder.
pub fn build_rotation_matrix(head_dim: usize, seed: u64) -> Vec<f32> {
    let n = head_dim;
    let mut rng = StdRng::seed_from_u64(seed);

    // Generate random Gaussian matrix
    let a: Vec<f32> = (0..n * n)
        .map(|_| {
            // Box-Muller from two uniforms
            let u1: f32 = rng.gen::<f32>().max(1e-10);
            let u2: f32 = rng.gen();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        })
        .collect();

    // Modified Gram-Schmidt QR to get orthogonal Q
    // Columns of `a` treated as the vectors to orthogonalize.
    // We work column-major for Gram-Schmidt, but store row-major.
    // Transpose to column-major, do GS, transpose back.
    let mut cols: Vec<Vec<f32>> = (0..n)
        .map(|j| (0..n).map(|i| a[i * n + j]).collect())
        .collect();

    for j in 0..n {
        // Normalise column j
        let norm = cols[j].iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for i in 0..n {
                cols[j][i] /= norm;
            }
        }
        // Subtract projection from subsequent columns
        for k in (j + 1)..n {
            let dot: f32 = (0..n).map(|i| cols[j][i] * cols[k][i]).sum();
            for i in 0..n {
                cols[k][i] -= dot * cols[j][i];
            }
        }
    }

    // Write back to row-major flat matrix
    let mut q = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            q[i * n + j] = cols[j][i];
        }
    }
    q
}

// ---------------------------------------------------------------------------
// Per-layer configuration
// ---------------------------------------------------------------------------

/// Per-layer KV compression configuration.
///
/// The CLR analysis determines how many bits each layer's keys and values need:
/// high-CLR layers keep more bits, low-CLR layers compress aggressively.
#[derive(Debug, Clone)]
pub struct RrConfig {
    /// Bits for key quantization (typically 2-4).
    pub k_bits: usize,
    /// Bits for value quantization (typically 2-4).
    pub v_bits: usize,
    /// Use two-pass residual for values when v_bits <= 2.
    pub v_residual: bool,
}

// ---------------------------------------------------------------------------
// KvCompressor -- holds rotation + codebooks
// ---------------------------------------------------------------------------

/// KV-cache compressor that holds the shared rotation matrix and per-bitwidth
/// Lloyd-Max codebooks.
pub struct KvCompressor {
    /// Orthogonal rotation matrix, `head_dim x head_dim`, row-major.
    pub pi: Vec<f32>,
    /// Head dimension.
    pub head_dim: usize,
    /// Number of KV heads.
    pub n_kv_heads: usize,
    /// Per-layer configuration.
    pub layer_configs: Vec<RrConfig>,
    /// Codebooks keyed by bit-width (indices 0..=8, only populated ones used).
    codebooks: Vec<Option<LloydMaxCodebook>>,
}

impl KvCompressor {
    /// Create a new KV compressor.
    ///
    /// Builds the rotation matrix from `seed` and Lloyd-Max codebooks for
    /// every distinct bit-width that appears in the per-layer configs.
    pub fn new(
        head_dim: usize,
        n_kv_heads: usize,
        per_layer_k_bits: &[usize],
        per_layer_v_bits: &[usize],
        seed: u64,
    ) -> Self {
        assert_eq!(per_layer_k_bits.len(), per_layer_v_bits.len());
        let n_layers = per_layer_k_bits.len();

        let pi = build_rotation_matrix(head_dim, seed);

        // Collect unique bit-widths
        let mut need_bits = std::collections::HashSet::new();
        for i in 0..n_layers {
            need_bits.insert(per_layer_k_bits[i]);
            need_bits.insert(per_layer_v_bits[i]);
        }

        // Build codebooks (index by bit-width, max 8 bits)
        let mut codebooks: Vec<Option<LloydMaxCodebook>> = vec![None; 9];
        for &b in &need_bits {
            if b > 0 && b <= 8 {
                // After rotation, entries are approximately N(0, 1/sqrt(d)).
                // We use std=1.0 and rescale per-head at compress time.
                codebooks[b] = Some(lloyd_max::build_lloyd_max_codebook(b, 1.0, 30));
            }
        }

        let layer_configs: Vec<RrConfig> = (0..n_layers)
            .map(|i| RrConfig {
                k_bits: per_layer_k_bits[i],
                v_bits: per_layer_v_bits[i],
                v_residual: per_layer_v_bits[i] <= 2,
            })
            .collect();

        KvCompressor {
            pi,
            head_dim,
            n_kv_heads,
            layer_configs,
            codebooks,
        }
    }

    /// Compress K and V tensors in-place for a given layer.
    ///
    /// `k` and `v` are flat row-major tensors of shape
    /// `[n_heads * seq_len, head_dim]` (each row is one head-position vector).
    ///
    /// The compression is lossy: after this call, `k` and `v` contain the
    /// dequantized approximations, ready for use in attention.
    pub fn compress_kv(
        &self,
        layer_idx: usize,
        k: &mut [f32],
        v: &mut [f32],
        n_heads: usize,
        seq_len: usize,
    ) {
        let cfg = &self.layer_configs[layer_idx];
        let d = self.head_dim;
        let n_rows = n_heads * seq_len;
        assert_eq!(k.len(), n_rows * d);
        assert_eq!(v.len(), n_rows * d);

        let k_cb = self.codebooks[cfg.k_bits]
            .as_ref()
            .expect("missing K codebook");
        let v_cb = self.codebooks[cfg.v_bits]
            .as_ref()
            .expect("missing V codebook");

        for row in 0..n_rows {
            let offset = row * d;
            rr_quantize_head(&mut k[offset..offset + d], d, &self.pi, k_cb);

            if cfg.v_residual {
                let residual_cb = self.codebooks[cfg.v_bits]
                    .as_ref()
                    .expect("missing residual codebook");
                rr_quantize_head_residual(
                    &mut v[offset..offset + d],
                    d,
                    &self.pi,
                    v_cb,
                    residual_cb,
                );
            } else {
                rr_quantize_head(&mut v[offset..offset + d], d, &self.pi, v_cb);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core RR quantize / dequantize
// ---------------------------------------------------------------------------

/// In-place random-rotation quantization of a single head vector.
///
/// 1. Rotate: `h' = Pi^T * h`
/// 2. Scalar-quantize each element of `h'` to nearest codebook centroid.
/// 3. Dequantize: replace each element with its centroid value.
/// 4. Inverse rotate: `h = Pi * h'`
///
/// After this call, `head` contains the dequantized approximation.
pub fn rr_quantize_head(
    head: &mut [f32],
    head_dim: usize,
    pi: &[f32],
    codebook: &LloydMaxCodebook,
) {
    assert_eq!(head.len(), head_dim);
    assert_eq!(pi.len(), head_dim * head_dim);

    // Compute per-head std for rescaling the unit codebook
    let std_val = compute_std(head);
    let inv_std = if std_val > 1e-12 { 1.0 / std_val } else { 1.0 };

    // Step 1: rotate -- h' = Pi^T * h  (Pi^T[i,j] = Pi[j,i])
    let mut rotated = vec![0.0f32; head_dim];
    matvec_transpose(pi, head, &mut rotated, head_dim);

    // Step 2+3: quantize + dequantize in rotated space
    for val in rotated.iter_mut() {
        let normalised = *val * inv_std;
        let idx = lloyd_max::quantize_scalar(normalised, &codebook.boundaries);
        *val = codebook.centroids[idx] * std_val;
    }

    // Step 4: inverse rotate -- h = Pi * h'
    matvec_forward(pi, &rotated, head, head_dim);
}

/// Two-pass residual RR quantization for very low bit-widths.
///
/// Pass 1: standard RR quantize to get approximate values.
/// Pass 2: compute residual = original - approximate, RR quantize the residual.
/// Final: approximate + quantized_residual.
pub fn rr_quantize_head_residual(
    head: &mut [f32],
    head_dim: usize,
    pi: &[f32],
    codebook: &LloydMaxCodebook,
    residual_codebook: &LloydMaxCodebook,
) {
    let original: Vec<f32> = head.to_vec();

    // Pass 1
    rr_quantize_head(head, head_dim, pi, codebook);
    let pass1: Vec<f32> = head.to_vec();

    // Compute residual
    let mut residual: Vec<f32> = original
        .iter()
        .zip(pass1.iter())
        .map(|(o, a)| o - a)
        .collect();

    // Pass 2: quantize residual
    rr_quantize_head(&mut residual, head_dim, pi, residual_codebook);

    // Combine
    for i in 0..head_dim {
        head[i] = pass1[i] + residual[i];
    }
}

// ---------------------------------------------------------------------------
// Linear algebra helpers
// ---------------------------------------------------------------------------

/// Compute `out = A * x` where A is `n x n` row-major.
#[inline(always)]
fn matvec_forward(a: &[f32], x: &[f32], out: &mut [f32], n: usize) {
    for i in 0..n {
        let mut acc = 0.0f32;
        let row = &a[i * n..(i + 1) * n];
        for j in 0..n {
            acc += row[j] * x[j];
        }
        out[i] = acc;
    }
}

/// Compute `out = A^T * x` where A is `n x n` row-major.
#[inline(always)]
fn matvec_transpose(a: &[f32], x: &[f32], out: &mut [f32], n: usize) {
    for i in 0..n {
        out[i] = 0.0;
    }
    for j in 0..n {
        let row = &a[j * n..(j + 1) * n];
        let xj = x[j];
        for i in 0..n {
            out[i] += row[i] * xj;
        }
    }
}

/// Standard deviation of a slice.
#[inline]
fn compute_std(v: &[f32]) -> f32 {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
    var.sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rotation_matrix_orthogonality() {
        let d = 8;
        let pi = build_rotation_matrix(d, 42);
        // Q^T Q should be close to identity
        for i in 0..d {
            for j in 0..d {
                let dot: f32 = (0..d).map(|k| pi[k * d + i] * pi[k * d + j]).sum();
                if i == j {
                    assert!(
                        (dot - 1.0).abs() < 1e-4,
                        "diagonal ({},{}) = {} != 1.0",
                        i,
                        j,
                        dot
                    );
                } else {
                    assert!(
                        dot.abs() < 1e-4,
                        "off-diagonal ({},{}) = {} != 0.0",
                        i,
                        j,
                        dot
                    );
                }
            }
        }
    }

    #[test]
    fn test_rr_quantize_preserves_scale() {
        let d = 16;
        let pi = build_rotation_matrix(d, 123);
        let cb = lloyd_max::build_lloyd_max_codebook(4, 1.0, 30);

        let mut head: Vec<f32> = (0..d).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let original_norm: f32 = head.iter().map(|x| x * x).sum::<f32>().sqrt();

        rr_quantize_head(&mut head, d, &pi, &cb);

        let quantized_norm: f32 = head.iter().map(|x| x * x).sum::<f32>().sqrt();
        // 4-bit quantization should preserve overall scale within ~50%
        assert!(
            (quantized_norm / original_norm - 1.0).abs() < 0.5,
            "norm ratio {} too far from 1.0",
            quantized_norm / original_norm
        );
    }

    #[test]
    fn test_kv_compressor_creation() {
        let head_dim = 8;
        let n_kv_heads = 4;
        let k_bits = vec![4, 3, 2, 2];
        let v_bits = vec![4, 3, 2, 2];

        let compressor = KvCompressor::new(head_dim, n_kv_heads, &k_bits, &v_bits, 42);
        assert_eq!(compressor.layer_configs.len(), 4);
        assert!(compressor.layer_configs[2].v_residual);
        assert!(!compressor.layer_configs[0].v_residual);
    }

    #[test]
    fn test_compress_kv_runs() {
        let head_dim = 8;
        let n_kv_heads = 2;
        let n_layers = 2;
        let seq_len = 3;
        let k_bits = vec![4; n_layers];
        let v_bits = vec![4; n_layers];

        let compressor = KvCompressor::new(head_dim, n_kv_heads, &k_bits, &v_bits, 42);

        let n_elems = n_kv_heads * seq_len * head_dim;
        let mut k: Vec<f32> = (0..n_elems).map(|i| (i as f32) * 0.01).collect();
        let mut v: Vec<f32> = (0..n_elems).map(|i| -(i as f32) * 0.01).collect();

        // Should not panic
        compressor.compress_kv(0, &mut k, &mut v, n_kv_heads, seq_len);
    }
}
