//! GPU-accelerated RHT dequantization using candle tensor operations.
//!
//! The Walsh-Hadamard Transform is a sequence of reshape + add + subtract
//! operations — standard tensor ops that Metal/CUDA execute natively.
//! This replaces the slow CPU per-block loop with batched GPU operations.
//!
//! Flow:
//! 1. Unpack indices on CPU (bit manipulation, fast)
//! 2. Codebook lookup → f32 values on CPU
//! 3. Transfer to GPU as (n_blocks, block_size) tensor
//! 4. Batch WHT on GPU (butterfly via tensor reshape/add/sub)
//! 5. Batch sign-flip undo on GPU
//! 6. Rescale and reshape to (rows, cols)

use anyhow::Result;
use candle_core::{Device, Tensor};

use super::lloyd_max::LloydMaxCodebook;
use super::tq3::{self, RhtTensor};

/// GPU-accelerated Walsh-Hadamard Transform on batched blocks.
///
/// `data` shape: `(n_blocks, block_size)` on GPU device.
/// Returns transformed tensor of same shape.
pub fn hadamard_gpu_pub(data: &Tensor, block_size: usize) -> Result<Tensor> {
    hadamard_gpu(data, block_size)
}

fn hadamard_gpu(data: &Tensor, block_size: usize) -> Result<Tensor> {
    let n_blocks = data.dim(0)?;
    let mut x = data.clone();

    let mut h = 1usize;
    while h < block_size {
        let groups = block_size / (2 * h);
        // Reshape: (n_blocks, groups, 2, h)
        x = x.reshape((n_blocks, groups, 2, h))?;
        // Split the '2' dimension
        let a = x.narrow(2, 0, 1)?.squeeze(2)?; // (n_blocks, groups, h)
        let b = x.narrow(2, 1, 1)?.squeeze(2)?; // (n_blocks, groups, h)
                                                // Butterfly: sum and difference
        let sum = (&a + &b)?;
        let diff = (&a - &b)?;
        // Stack back: (n_blocks, groups, 2, h)
        x = Tensor::stack(&[&sum, &diff], 2)?;
        // Flatten back: (n_blocks, block_size)
        x = x.reshape((n_blocks, block_size))?;
        h *= 2;
    }

    // Normalize
    let norm = 1.0 / (block_size as f64).sqrt();
    x = (x * norm)?;
    Ok(x)
}

/// Generate deterministic sign-flip tensor on GPU.
///
/// Returns tensor of shape `(n_blocks, block_size)` with values +1.0 or -1.0.
fn sign_flips_gpu(
    n_blocks: usize,
    block_size: usize,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    // Match `tq3::random_sign_flips`, which reseeds per block using
    // `seed ^ (block_idx * 2654435761)`. The previous implementation used a
    // single global RNG stream, so GPU dequantization applied a different sign
    // pattern than the CPU reference and drifted badly.
    let mut data = vec![1.0f32; n_blocks * block_size];
    for block_idx in 0..n_blocks {
        let start = block_idx * block_size;
        let end = start + block_size;
        tq3::random_sign_flips(&mut data[start..end], seed, block_idx);
    }

    let tensor = Tensor::from_vec(data, (n_blocks, block_size), &Device::Cpu)?;
    Ok(tensor.to_device(device)?)
}

/// Dequantize an RHT-packed weight matrix on GPU.
///
/// Steps (CPU): unpack indices → codebook lookup → build f32 block tensor
/// Steps (GPU): rescale by per-block std → inverse WHT → undo sign flips
///
/// Returns a dense f32 Tensor of shape `(rows, cols)` on `device`.
pub fn dequantize_rht_gpu(
    rht: &RhtTensor,
    codebook: &LloydMaxCodebook,
    device: &Device,
) -> Result<Tensor> {
    let (rows, cols) = rht.shape;
    let block_size = rht.block_size;
    let pad_cols = ((cols + block_size - 1) / block_size) * block_size;
    let n_blocks_per_row = pad_cols / block_size;
    let total_blocks = rows * n_blocks_per_row;
    let total_elements = total_blocks * block_size;

    // Step 1 (CPU): Unpack indices
    let indices = tq3::unpack_indices(&rht.data, total_elements, rht.bits);

    // Step 2 (CPU): Codebook lookup → f32 values
    let mut block_data = vec![0.0f32; total_elements];
    for i in 0..total_elements {
        let idx = indices[i] as usize;
        block_data[i] = if idx < codebook.centroids.len() {
            codebook.centroids[idx]
        } else {
            0.0
        };
    }

    // Step 3: Transfer to GPU as (total_blocks, block_size)
    let blocks = Tensor::from_vec(block_data, (total_blocks, block_size), device)?;

    // Step 4: Rescale by per-block std (scales are per-block f32)
    let scales_tensor = Tensor::from_vec(rht.scales.clone(), (total_blocks, 1), device)?;
    let blocks = blocks.broadcast_mul(&scales_tensor)?;

    // Step 5 (GPU): Inverse WHT (self-inverse, same as forward)
    let blocks = hadamard_gpu(&blocks, block_size)?;

    // Step 6 (GPU): Undo sign flips
    let signs = sign_flips_gpu(total_blocks, block_size, rht.seed, device)?;
    let blocks = blocks.mul(&signs)?;

    // Step 7: Reshape to (rows, pad_cols), then narrow to (rows, cols)
    let full = blocks.reshape((rows, pad_cols))?;
    if pad_cols > cols {
        Ok(full.narrow(1, 0, cols)?)
    } else {
        Ok(full)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hadamard_gpu_invertible() {
        let device = Device::Cpu;
        let block_size = 32;
        let n_blocks = 4;

        // Random data
        let data: Vec<f32> = (0..n_blocks * block_size)
            .map(|i| (i as f32 * 0.1).sin())
            .collect();
        let original = data.clone();
        let tensor = Tensor::from_vec(data, (n_blocks, block_size), &device).unwrap();

        // Apply WHT twice (self-inverse)
        let once = hadamard_gpu(&tensor, block_size).unwrap();
        let twice = hadamard_gpu(&once, block_size).unwrap();

        let result = twice.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (a, b) in original.iter().zip(result.iter()) {
            assert!((a - b).abs() < 1e-4, "WHT not self-inverse: {} vs {}", a, b);
        }
    }

    #[test]
    fn test_dequantize_rht_gpu_roundtrip() {
        let device = Device::Cpu;

        // Create a small weight matrix, quantize, then GPU-dequantize
        let rows = 8;
        let cols = 32;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.01).sin())
            .collect();

        let codebook = tq3::build_rht_codebook(4);
        let rht = tq3::quantize_rht(&weights, rows, cols, 4, 32, 42);

        // CPU dequantize (reference)
        let cpu_result = tq3::dequantize_rht(&rht, &codebook);

        // GPU dequantize
        let gpu_tensor = dequantize_rht_gpu(&rht, &codebook, &device).unwrap();
        let gpu_result = gpu_tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        // Compare
        assert_eq!(cpu_result.len(), gpu_result.len());
        let mut max_diff = 0.0f32;
        for (a, b) in cpu_result.iter().zip(gpu_result.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1e-3,
            "GPU vs CPU dequantize max diff: {} (should be < 1e-3)",
            max_diff
        );
    }
}
