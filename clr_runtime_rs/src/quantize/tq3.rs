//! RHT Weight Quantization: Randomized Hadamard Transform + Lloyd-Max Codebook.
//!
//! Implements the TurboQuant / QuIP# approach for weight quantization:
//!
//! 1. Partition the weight matrix into blocks (power-of-2, typically 32 or 256).
//! 2. Per block: apply deterministic random sign flips (breaks structure).
//! 3. Apply Walsh-Hadamard Transform (makes coordinates ~iid Gaussian).
//! 4. Compute per-block scale = std of rotated block, normalize to unit variance.
//! 5. Quantize each normalized coordinate with a Lloyd-Max codebook for N(0, 1).
//! 6. Pack indices efficiently (3-bit: 8 per 3 bytes; 4-bit: 2 per byte).
//!
//! Dequantization reverses: unpack -> codebook lookup -> rescale by std ->
//! inverse WHT -> undo sign flips.
//!
//! # Supported bit-widths
//!
//! - **3-bit**: 8 levels, NMSE ~ 0.03-0.04 for Gaussian input.
//! - **4-bit**: 16 levels, NMSE ~ 0.008-0.012 for Gaussian input.

use super::lloyd_max::{self, LloydMaxCodebook};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// ---------------------------------------------------------------------------
// Walsh-Hadamard Transform (butterfly, O(n log n))
// ---------------------------------------------------------------------------

/// In-place normalized Walsh-Hadamard Transform.
///
/// `data` must have length that is a power of 2.  The transform is its own
/// inverse (symmetric, orthogonal after normalization), so the same function
/// serves for both forward and inverse transforms.
pub fn hadamard_transform_inplace(data: &mut [f32]) {
    let n = data.len();
    assert!(
        n.is_power_of_two(),
        "WHT requires power-of-2 length, got {}",
        n
    );

    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let x = data[j];
                let y = data[j + h];
                data[j] = x + y;
                data[j + h] = x - y;
            }
        }
        h *= 2;
    }

    // Normalize so the transform is orthogonal (H H^T = I).
    let norm = 1.0 / (n as f32).sqrt();
    for v in data.iter_mut() {
        *v *= norm;
    }
}

// ---------------------------------------------------------------------------
// Deterministic random sign flips
// ---------------------------------------------------------------------------

/// Apply (or undo) deterministic random sign flips to `data`.
///
/// Each coordinate is multiplied by +1 or -1 based on a PRNG seeded from
/// `(seed, block_idx)`.  Because flipping is self-inverse, the same call
/// undoes the flips.
pub fn random_sign_flips(data: &mut [f32], seed: u64, block_idx: usize) {
    let mut rng = StdRng::seed_from_u64(seed ^ (block_idx as u64).wrapping_mul(2654435761));
    for v in data.iter_mut() {
        if rng.gen::<bool>() {
            *v = -*v;
        }
    }
}

// ---------------------------------------------------------------------------
// 3-bit packing: 8 indices (0..7) -> 3 bytes (24 bits)
// ---------------------------------------------------------------------------

/// Pack 3-bit indices into bytes.  Every 8 indices occupy exactly 3 bytes.
///
/// Bit layout for 8 values a,b,c,d,e,f,g,h (each 3 bits):
///   byte0 = a[2:0] | b[2:0] << 3 | c[1:0] << 6
///   byte1 = c[2] | d[2:0] << 1 | e[2:0] << 4 | f[0] << 7
///   byte2 = f[2:1] | g[2:0] << 2 | h[2:0] << 5
pub fn pack_3bit(indices: &[u8]) -> Vec<u8> {
    let n_groups = (indices.len() + 7) / 8;
    let mut packed = Vec::with_capacity(n_groups * 3);

    for grp in 0..n_groups {
        let base = grp * 8;
        let get = |offset: usize| -> u8 {
            if base + offset < indices.len() {
                indices[base + offset] & 0x07
            } else {
                0
            }
        };

        let a = get(0);
        let b = get(1);
        let c = get(2);
        let d = get(3);
        let e = get(4);
        let f = get(5);
        let g_val = get(6);
        let h = get(7);

        let byte0 = a | (b << 3) | (c << 6);
        let byte1 = (c >> 2) | (d << 1) | (e << 4) | (f << 7);
        let byte2 = (f >> 1) | (g_val << 2) | (h << 5);

        packed.push(byte0);
        packed.push(byte1);
        packed.push(byte2);
    }
    packed
}

/// Unpack `n` 3-bit indices from packed bytes.
pub fn unpack_3bit(packed: &[u8], n: usize) -> Vec<u8> {
    let n_groups = (n + 7) / 8;
    let mut out = Vec::with_capacity(n_groups * 8);

    for grp in 0..n_groups {
        let base = grp * 3;
        let byte0 = if base < packed.len() { packed[base] } else { 0 };
        let byte1 = if base + 1 < packed.len() {
            packed[base + 1]
        } else {
            0
        };
        let byte2 = if base + 2 < packed.len() {
            packed[base + 2]
        } else {
            0
        };

        out.push(byte0 & 0x07); // a
        out.push((byte0 >> 3) & 0x07); // b
        out.push(((byte0 >> 6) | (byte1 << 2)) & 0x07); // c
        out.push((byte1 >> 1) & 0x07); // d
        out.push((byte1 >> 4) & 0x07); // e
        out.push(((byte1 >> 7) | (byte2 << 1)) & 0x07); // f
        out.push((byte2 >> 2) & 0x07); // g
        out.push((byte2 >> 5) & 0x07); // h
    }

    out.truncate(n);
    out
}

// ---------------------------------------------------------------------------
// 4-bit packing (nibble, 2 per byte)
// ---------------------------------------------------------------------------

/// Pack 4-bit indices (0..15) into bytes, 2 per byte (low nibble first).
fn pack_4bit(indices: &[u8]) -> Vec<u8> {
    let n_bytes = (indices.len() + 1) / 2;
    let mut packed = Vec::with_capacity(n_bytes);
    for pair in indices.chunks(2) {
        let lo = pair[0] & 0x0F;
        let hi = if pair.len() > 1 { pair[1] & 0x0F } else { 0 };
        packed.push(lo | (hi << 4));
    }
    packed
}

/// Unpack `n` 4-bit indices from nibble-packed bytes.
fn unpack_4bit(packed: &[u8], n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    for &byte in packed {
        out.push(byte & 0x0F);
        if out.len() < n {
            out.push((byte >> 4) & 0x0F);
        }
        if out.len() >= n {
            break;
        }
    }
    out.truncate(n);
    out
}

// ---------------------------------------------------------------------------
// 5-bit packing (8 values → 5 bytes = 40 bits)
// ---------------------------------------------------------------------------

/// Pack 5-bit indices (0..31) into bytes. 8 values per 5 bytes.
pub fn pack_5bit(indices: &[u8]) -> Vec<u8> {
    let n_groups = (indices.len() + 7) / 8;
    let mut packed = Vec::with_capacity(n_groups * 5);

    for grp in 0..n_groups {
        let base = grp * 8;
        let get = |offset: usize| -> u64 {
            if base + offset < indices.len() {
                (indices[base + offset] & 0x1F) as u64
            } else {
                0
            }
        };

        // Pack 8 × 5-bit values into 40 bits (5 bytes)
        let bits: u64 = get(0)
            | (get(1) << 5)
            | (get(2) << 10)
            | (get(3) << 15)
            | (get(4) << 20)
            | (get(5) << 25)
            | (get(6) << 30)
            | (get(7) << 35);

        packed.push((bits & 0xFF) as u8);
        packed.push(((bits >> 8) & 0xFF) as u8);
        packed.push(((bits >> 16) & 0xFF) as u8);
        packed.push(((bits >> 24) & 0xFF) as u8);
        packed.push(((bits >> 32) & 0xFF) as u8);
    }
    packed
}

/// Unpack `n` 5-bit indices from packed bytes.
pub fn unpack_5bit(packed: &[u8], n: usize) -> Vec<u8> {
    let n_groups = (n + 7) / 8;
    let mut out = Vec::with_capacity(n_groups * 8);

    for grp in 0..n_groups {
        let base = grp * 5;
        let mut bits: u64 = 0;
        for i in 0..5 {
            if base + i < packed.len() {
                bits |= (packed[base + i] as u64) << (i * 8);
            }
        }

        for k in 0..8 {
            out.push(((bits >> (k * 5)) & 0x1F) as u8);
        }
    }

    out.truncate(n);
    out
}

// ---------------------------------------------------------------------------
// Generic pack/unpack dispatcher
// ---------------------------------------------------------------------------

/// Pack indices at the given bit width.
pub fn pack_indices(indices: &[u8], bits: usize) -> Vec<u8> {
    match bits {
        3 => pack_3bit(indices),
        4 => pack_4bit(indices),
        5 => pack_5bit(indices),
        _ => pack_4bit(indices), // fallback
    }
}

/// Unpack `n` indices at the given bit width.
pub fn unpack_indices(packed: &[u8], n: usize, bits: usize) -> Vec<u8> {
    match bits {
        3 => unpack_3bit(packed, n),
        4 => unpack_4bit(packed, n),
        5 => unpack_5bit(packed, n),
        _ => unpack_4bit(packed, n),
    }
}

// ---------------------------------------------------------------------------
// RhtTensor -- the primary quantized weight format
// ---------------------------------------------------------------------------

/// RHT-quantized weight tensor.
///
/// Uses Randomized Hadamard Transform + Lloyd-Max codebook for weight
/// quantization at 3, 4, or 5 bits per weight.  This is the correct approach
/// (matching TurboQuant/QuIP#), replacing the old ternary and naive Q4 formats.
#[derive(Debug, Clone)]
pub struct RhtTensor {
    /// Packed quantized indices.
    /// For 3-bit: 8 indices per 3 bytes.
    /// For 4-bit: 2 indices per byte (nibble packed).
    /// For 5-bit: 8 indices per 5 bytes.
    pub data: Vec<u8>,
    /// Per-block scale factors.
    /// scale = std of the rotated block (used for codebook rescaling).
    pub scales: Vec<f32>,
    /// Matrix shape (rows, cols).
    pub shape: (usize, usize),
    /// Quantization block size (must be power of 2, typically 32 or 256).
    pub block_size: usize,
    /// Bits per weight (3, 4, or 5).
    pub bits: usize,
    /// Seed for deterministic sign flips.
    pub seed: u64,
}

// ---------------------------------------------------------------------------
// Core quantization / dequantization
// ---------------------------------------------------------------------------

/// Quantize a row-major weight matrix using RHT + Lloyd-Max.
///
/// The codebook is built for N(0, 1).  Each block is sign-flipped, WHT'd,
/// then normalized by its std before codebook lookup.  The per-block std is
/// stored as the scale factor for dequantization.
pub fn quantize_rht(
    weights: &[f32],
    rows: usize,
    cols: usize,
    bits: usize,
    block_size: usize,
    seed: u64,
) -> RhtTensor {
    assert_eq!(weights.len(), rows * cols);
    assert!(
        block_size.is_power_of_two(),
        "block_size must be power of 2"
    );
    assert!(bits >= 2 && bits <= 8, "bits must be 2-8, got {}", bits);

    let total = rows * cols;
    let n_blocks = (total + block_size - 1) / block_size;

    // Unit codebook -- each block rescales to unit variance before quantizing.
    let codebook = lloyd_max::build_lloyd_max_codebook(bits, 1.0, 40);

    let mut all_indices: Vec<u8> = Vec::with_capacity(total);
    let mut scales: Vec<f32> = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let start = b * block_size;
        let end = (start + block_size).min(total);
        let actual_len = end - start;

        // Copy block, zero-pad to block_size if needed
        let mut block = vec![0.0f32; block_size];
        block[..actual_len].copy_from_slice(&weights[start..end]);

        // Step 1: random sign flips (decorrelate)
        random_sign_flips(&mut block, seed, b);

        // Step 2: Walsh-Hadamard Transform
        hadamard_transform_inplace(&mut block);

        // Step 3: compute block std for rescaling.
        // After sign-flip + WHT, coordinates are approximately iid with zero mean.
        // We normalize by std so the unit N(0,1) codebook applies.
        let n = block_size as f32;
        let var = block.iter().map(|v| v * v).sum::<f32>() / n;
        let std_val = var.sqrt().max(1e-12);
        scales.push(std_val);

        let inv_std = 1.0 / std_val;

        // Step 4: quantize each coordinate with unit codebook
        for i in 0..actual_len {
            let normalised = block[i] * inv_std;
            let idx = lloyd_max::quantize_scalar(normalised, &codebook.boundaries);
            all_indices.push(idx as u8);
        }
    }

    // Step 5: pack indices
    let data = pack_indices(&all_indices, bits);

    RhtTensor {
        data,
        scales,
        shape: (rows, cols),
        block_size,
        bits,
        seed,
    }
}

/// Dequantize one block from an RhtTensor.
///
/// Returns a vector of length = min(block_size, remaining elements in tensor).
pub fn dequantize_rht_block(
    rht: &RhtTensor,
    block_idx: usize,
    codebook: &LloydMaxCodebook,
) -> Vec<f32> {
    let total = rht.shape.0 * rht.shape.1;
    let start = block_idx * rht.block_size;
    let end = (start + rht.block_size).min(total);
    let actual_len = end - start;

    // Compute flat index offset for packed indices.
    let idx_offset: usize = (0..block_idx)
        .map(|b| {
            let bs = b * rht.block_size;
            let be = (bs + rht.block_size).min(total);
            be - bs
        })
        .sum();

    // Unpack indices for this block
    let all = unpack_indices(&rht.data, total, rht.bits);
    let indices = all[idx_offset..idx_offset + actual_len].to_vec();

    // Reconstruct the rotated block from codebook, rescaled by per-block std
    let scale = rht.scales[block_idx];
    let mut block = vec![0.0f32; rht.block_size];
    for i in 0..actual_len {
        block[i] = codebook.centroids[indices[i] as usize] * scale;
    }

    // Inverse WHT (same as forward -- self-inverse)
    hadamard_transform_inplace(&mut block);

    // Undo random sign flips (self-inverse)
    random_sign_flips(&mut block, rht.seed, block_idx);

    block.truncate(actual_len);
    block
}

/// Dequantize the entire RhtTensor to a dense row-major f32 matrix.
///
/// Uses rayon for parallel block dequantization across all CPU cores.
pub fn dequantize_rht(rht: &RhtTensor, codebook: &LloydMaxCodebook) -> Vec<f32> {
    use rayon::prelude::*;

    let (rows, cols) = rht.shape;
    let pad_cols = ((cols + rht.block_size - 1) / rht.block_size) * rht.block_size;
    let n_blocks_per_row = pad_cols / rht.block_size;
    let total_blocks = rows * n_blocks_per_row;
    let total_elements = total_blocks * rht.block_size;

    // Unpack all indices once (sequential, fast)
    let all_indices = unpack_indices(&rht.data, total_elements, rht.bits);

    // Parallel dequant: each block is independent
    let block_results: Vec<Vec<f32>> = (0..total_blocks)
        .into_par_iter()
        .map(|block_idx| {
            let idx_offset = block_idx * rht.block_size;
            let actual_len = rht.block_size; // padded

            // Codebook lookup + rescale
            let scale = rht.scales[block_idx];
            let mut block = vec![0.0f32; rht.block_size];
            for i in 0..actual_len {
                let idx = all_indices[idx_offset + i] as usize;
                block[i] = if idx < codebook.centroids.len() {
                    codebook.centroids[idx] * scale
                } else {
                    0.0
                };
            }

            // Inverse WHT
            hadamard_transform_inplace(&mut block);

            // Undo sign flips
            random_sign_flips(&mut block, rht.seed, block_idx);

            block
        })
        .collect();

    // Assemble into row-major output, trimming padding
    let mut out = vec![0.0f32; rows * cols];
    for block_idx in 0..total_blocks {
        let row = block_idx / n_blocks_per_row;
        let block_in_row = block_idx % n_blocks_per_row;
        let col_start = block_in_row * rht.block_size;
        let block = &block_results[block_idx];
        for i in 0..rht.block_size {
            let col = col_start + i;
            if col < cols {
                out[row * cols + col] = block[i];
            }
        }
    }
    out
}

/// Matrix-vector multiply directly from RHT-packed format.
///
/// Computes `out[i] += sum_j W[i,j] * x[j]` where W is the dequantized
/// weight matrix stored in `rht`.
///
/// This dequantizes one block at a time to avoid materializing the full matrix.
pub fn rht_matvec(rht: &RhtTensor, x: &[f32], out: &mut [f32], codebook: &LloydMaxCodebook) {
    let (rows, cols) = rht.shape;
    assert_eq!(x.len(), cols, "input vector length must match cols");
    assert!(
        out.len() >= rows,
        "output vector must have at least `rows` elements"
    );

    let total = rows * cols;
    let n_blocks = (total + rht.block_size - 1) / rht.block_size;

    for b in 0..n_blocks {
        let flat_start = b * rht.block_size;
        let block_vals = dequantize_rht_block(rht, b, codebook);

        for (k, &w) in block_vals.iter().enumerate() {
            let flat = flat_start + k;
            let row = flat / cols;
            let col = flat % cols;
            out[row] += w * x[col];
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience wrappers
// ---------------------------------------------------------------------------

/// Quantize weights at 3 bits per weight using RHT + Lloyd-Max.
pub fn quantize_rht_3bit(
    weights: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
    seed: u64,
) -> RhtTensor {
    quantize_rht(weights, rows, cols, 3, block_size, seed)
}

/// Quantize weights at 4 bits per weight using RHT + Lloyd-Max.
pub fn quantize_rht_4bit(
    weights: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
    seed: u64,
) -> RhtTensor {
    quantize_rht(weights, rows, cols, 4, block_size, seed)
}

/// Quantize weights at 5 bits per weight using RHT + Lloyd-Max.
pub fn quantize_rht_5bit(
    weights: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
    seed: u64,
) -> RhtTensor {
    quantize_rht(weights, rows, cols, 5, block_size, seed)
}

/// Build a Lloyd-Max codebook suitable for RHT dequantization.
///
/// The codebook is for N(0, 1) because each block is normalized to unit
/// variance before quantization.
pub fn build_rht_codebook(bits: usize) -> LloydMaxCodebook {
    lloyd_max::build_lloyd_max_codebook(bits, 1.0, 40)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hadamard_transform_invertible() {
        let original: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let mut data = original.clone();

        // Apply WHT twice -- should get back original
        hadamard_transform_inplace(&mut data);
        hadamard_transform_inplace(&mut data);

        for (a, b) in original.iter().zip(data.iter()) {
            assert!((a - b).abs() < 1e-4, "WHT not self-inverse: {} vs {}", a, b);
        }
    }

    #[test]
    fn test_hadamard_orthogonal() {
        // WHT should preserve vector norm (it's an orthogonal transform).
        let data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.03 - 0.9).collect();
        let norm_before: f32 = data.iter().map(|x| x * x).sum::<f32>().sqrt();

        let mut transformed = data.clone();
        hadamard_transform_inplace(&mut transformed);
        let norm_after: f32 = transformed.iter().map(|x| x * x).sum::<f32>().sqrt();

        assert!(
            (norm_before - norm_after).abs() < 1e-3,
            "WHT changed norm: {} -> {}",
            norm_before,
            norm_after
        );
    }

    #[test]
    fn test_3bit_pack_unpack_roundtrip() {
        for n in [8, 16, 24, 7, 13, 25] {
            let indices: Vec<u8> = (0..n).map(|i| (i % 8) as u8).collect();
            let packed = pack_3bit(&indices);
            let unpacked = unpack_3bit(&packed, n);
            assert_eq!(
                indices, unpacked,
                "3-bit pack/unpack roundtrip failed for n={}",
                n
            );
        }
    }

    #[test]
    fn test_4bit_pack_unpack_roundtrip() {
        for n in [2, 4, 8, 7, 15] {
            let indices: Vec<u8> = (0..n).map(|i| (i % 16) as u8).collect();
            let packed = pack_4bit(&indices);
            let unpacked = unpack_4bit(&packed, n);
            assert_eq!(
                indices, unpacked,
                "4-bit pack/unpack roundtrip failed for n={}",
                n
            );
        }
    }

    #[test]
    fn test_rht_quantize_dequantize_3bit() {
        let rows = 4;
        let cols = 32;
        let block_size = 32;
        let seed = 42u64;

        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.7123).sin() * 0.5)
            .collect();

        let rht = quantize_rht_3bit(&weights, rows, cols, block_size, seed);
        let codebook = build_rht_codebook(3);
        let deq = dequantize_rht(&rht, &codebook);

        assert_eq!(deq.len(), weights.len());

        let mse: f32 = weights
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / weights.len() as f32;
        let var: f32 = weights.iter().map(|w| w * w).sum::<f32>() / weights.len() as f32;
        let nmse = mse / var;

        assert!(
            nmse < 0.10,
            "3-bit RHT NMSE too high: {} (MSE={}, var={})",
            nmse,
            mse,
            var
        );
    }

    #[test]
    fn test_rht_quantize_dequantize_4bit() {
        let rows = 4;
        let cols = 32;
        let block_size = 32;
        let seed = 42u64;

        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.7123).sin() * 0.5)
            .collect();

        let rht = quantize_rht_4bit(&weights, rows, cols, block_size, seed);
        let codebook = build_rht_codebook(4);
        let deq = dequantize_rht(&rht, &codebook);

        assert_eq!(deq.len(), weights.len());

        let mse: f32 = weights
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / weights.len() as f32;
        let var: f32 = weights.iter().map(|w| w * w).sum::<f32>() / weights.len() as f32;
        let nmse = mse / var;

        assert!(
            nmse < 0.05,
            "4-bit RHT NMSE too high: {} (MSE={}, var={})",
            nmse,
            mse,
            var
        );
    }

    #[test]
    fn test_rht_matvec_3bit() {
        // Use 8x64 with larger weights so the dot products are well above noise.
        let rows = 8;
        let cols = 64;
        let block_size = 64;
        let seed = 42u64;

        let mut rng = StdRng::seed_from_u64(77);
        let weights: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let u1: f32 = rng.gen::<f32>().max(1e-10);
                let u2: f32 = rng.gen();
                (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
            })
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|_| {
                let u1: f32 = rng.gen::<f32>().max(1e-10);
                let u2: f32 = rng.gen();
                (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
            })
            .collect();

        // First verify dequantize roundtrip works
        let rht = quantize_rht_3bit(&weights, rows, cols, block_size, seed);
        let codebook = build_rht_codebook(3);
        let deq = dequantize_rht(&rht, &codebook);
        let mse: f32 = weights
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / weights.len() as f32;
        let var: f32 = weights.iter().map(|w| w * w).sum::<f32>() / weights.len() as f32;
        let nmse = mse / var;
        eprintln!("3-bit matvec test: deq NMSE={:.4}", nmse);
        assert!(nmse < 0.10, "dequantize itself failed: NMSE={}", nmse);

        // Reference matvec from dequantized weights (not original -- to isolate
        // matvec indexing from quantization error).
        let mut ref_out = vec![0.0f32; rows];
        for r in 0..rows {
            for c in 0..cols {
                ref_out[r] += deq[r * cols + c] * x[c];
            }
        }

        // RHT matvec should match the dequantized matvec exactly (both use
        // the same dequantize_rht_block).
        let mut rht_out = vec![0.0f32; rows];
        rht_matvec(&rht, &x, &mut rht_out, &codebook);

        for r in 0..rows {
            let err = (rht_out[r] - ref_out[r]).abs();
            assert!(
                err < 1e-3,
                "3-bit matvec row {}: deq_ref={}, rht_out={}, err={}",
                r,
                ref_out[r],
                rht_out[r],
                err
            );
        }
    }

    #[test]
    fn test_rht_matvec_4bit() {
        let rows = 4;
        let cols = 32;
        let block_size = 32;
        let seed = 42u64;

        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.3).sin() * 0.2)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.5).cos()).collect();

        let mut ref_out = vec![0.0f32; rows];
        for r in 0..rows {
            for c in 0..cols {
                ref_out[r] += weights[r * cols + c] * x[c];
            }
        }

        let rht = quantize_rht_4bit(&weights, rows, cols, block_size, seed);
        let codebook = build_rht_codebook(4);
        let mut rht_out = vec![0.0f32; rows];
        rht_matvec(&rht, &x, &mut rht_out, &codebook);

        let max_abs_err: f32 = ref_out
            .iter()
            .zip(rht_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs_ref: f32 = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

        assert!(
            max_abs_err < max_abs_ref * 0.5 + 0.05,
            "4-bit matvec error too large: max_err={}, max_ref={}",
            max_abs_err,
            max_abs_ref
        );
    }

    #[test]
    fn test_rht_near_lossless_gaussian() {
        // Quantize a large Gaussian matrix and verify NMSE matches expected
        // TurboQuant paper values.
        let rows = 64;
        let cols = 256;
        let block_size = 256;
        let seed = 123u64;

        // Generate Gaussian weights
        let mut rng = StdRng::seed_from_u64(999);
        let weights: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let u1: f32 = rng.gen::<f32>().max(1e-10);
                let u2: f32 = rng.gen();
                (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
            })
            .collect();

        let var: f32 = weights.iter().map(|w| w * w).sum::<f32>() / weights.len() as f32;

        // 3-bit: NMSE should be < 0.05
        {
            let rht = quantize_rht_3bit(&weights, rows, cols, block_size, seed);
            let cb = build_rht_codebook(3);
            let deq = dequantize_rht(&rht, &cb);
            let mse: f32 = weights
                .iter()
                .zip(deq.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / weights.len() as f32;
            let nmse = mse / var;
            eprintln!(
                "3-bit Gaussian NMSE: {:.4} (MSE={:.6}, var={:.4})",
                nmse, mse, var
            );
            assert!(
                nmse < 0.06,
                "3-bit Gaussian NMSE={} too high (expected < 0.06)",
                nmse
            );
        }

        // 4-bit: NMSE should be < 0.015
        {
            let rht = quantize_rht_4bit(&weights, rows, cols, block_size, seed);
            let cb = build_rht_codebook(4);
            let deq = dequantize_rht(&rht, &cb);
            let mse: f32 = weights
                .iter()
                .zip(deq.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / weights.len() as f32;
            let nmse = mse / var;
            eprintln!(
                "4-bit Gaussian NMSE: {:.4} (MSE={:.6}, var={:.4})",
                nmse, mse, var
            );
            assert!(
                nmse < 0.015,
                "4-bit Gaussian NMSE={} too high (expected < 0.015)",
                nmse
            );
        }
    }
}
