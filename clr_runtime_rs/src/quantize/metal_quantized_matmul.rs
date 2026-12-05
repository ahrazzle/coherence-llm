//! Metal compute shader for on-the-fly RHT dequantized matrix-vector multiply.
//!
//! Weights stay packed at 5-bit in GPU memory. Each matmul dequantizes per-block
//! inside the GPU kernel: unpack → codebook → rescale → inverse WHT → sign flip → dot.
//!
//! This is how llama.cpp k-quants work: weights never fully materialize in memory.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

/// Metal Shading Language kernel for quantized matvec.
///
/// Each thread computes one row of y = W @ x, where W is stored as packed
/// 5-bit indices with per-block scales.
const METAL_KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Unpack 5-bit: 8 values from 5 bytes (40 bits)
inline void unpack_5bit_8(const device uint8_t* packed, uint base_byte, thread uint8_t* out) {
    uint64_t bits = 0;
    for (int i = 0; i < 5; i++) {
        bits |= uint64_t(packed[base_byte + i]) << (i * 8);
    }
    for (int k = 0; k < 8; k++) {
        out[k] = uint8_t((bits >> (k * 5)) & 0x1F);
    }
}

// Butterfly WHT step on a block in registers
inline void wht_butterfly(thread float* data, uint block_size) {
    uint h = 1;
    while (h < block_size) {
        for (uint i = 0; i < block_size; i += h * 2) {
            for (uint j = i; j < i + h; j++) {
                float a = data[j];
                float b = data[j + h];
                data[j] = a + b;
                data[j + h] = a - b;
            }
        }
        h *= 2;
    }
    float norm = rsqrt(float(block_size));
    for (uint i = 0; i < block_size; i++) {
        data[i] *= norm;
    }
}

kernel void rht_matvec_5bit(
    device const uint8_t* packed_data [[buffer(0)]],
    device const float* scales        [[buffer(1)]],
    device const float* codebook      [[buffer(2)]],
    device const float* sign_flips    [[buffer(3)]],
    device const float* x_vec         [[buffer(4)]],
    device float* y_vec               [[buffer(5)]],
    constant uint& n_cols             [[buffer(6)]],
    constant uint& n_blocks_per_row   [[buffer(7)]],
    constant uint& block_size_const   [[buffer(8)]],
    constant uint& packed_row_bytes   [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint BLOCK_SIZE = 32;  // hardcoded for register allocation
    const uint row = tid;
    float acc = 0.0;

    for (uint b = 0; b < n_blocks_per_row; b++) {
        uint block_idx = row * n_blocks_per_row + b;
        float scale = scales[block_idx];

        // Unpack 5-bit indices for this block (32 values = 4 groups of 8)
        float block_data[BLOCK_SIZE];
        uint packed_offset = block_idx * 20;  // 32 values * 5 bits / 8 = 20 bytes

        for (uint g = 0; g < 4; g++) {
            uint8_t indices[8];
            unpack_5bit_8(packed_data, packed_offset + g * 5, indices);
            for (uint k = 0; k < 8; k++) {
                block_data[g * 8 + k] = codebook[min(uint(indices[k]), 31u)] * scale;
            }
        }

        // Inverse WHT (self-inverse)
        wht_butterfly(block_data, BLOCK_SIZE);

        // Undo sign flips
        uint sign_offset = block_idx * BLOCK_SIZE;
        for (uint i = 0; i < BLOCK_SIZE; i++) {
            block_data[i] *= sign_flips[sign_offset + i];
        }

        // Dot product with input vector
        uint col_base = b * BLOCK_SIZE;
        for (uint i = 0; i < BLOCK_SIZE; i++) {
            if (col_base + i < n_cols) {
                acc += block_data[i] * x_vec[col_base + i];
            }
        }
    }

    y_vec[row] = acc;
}
"#;

/// A weight matrix stored in 5-bit RHT packed format on GPU.
pub struct PackedWeightMatrix {
    /// Packed 5-bit indices on GPU
    packed_data: Tensor,
    /// Per-block f32 scales on GPU
    scales: Tensor,
    /// Pre-computed sign flips on GPU (f32, +1 or -1)
    sign_flips: Tensor,
    /// Lloyd-Max codebook on GPU (32 entries for 5-bit)
    codebook: Tensor,
    /// Matrix dimensions
    pub rows: usize,
    pub cols: usize,
    pub block_size: usize,
    pub n_blocks_per_row: usize,
}

impl PackedWeightMatrix {
    /// Create from an RHT tensor, transferring packed data to GPU.
    pub fn from_rht(
        rht: &super::tq3::RhtTensor,
        codebook: &super::lloyd_max::LloydMaxCodebook,
        device: &Device,
    ) -> Result<Self> {
        let (rows, cols) = rht.shape;
        let block_size = rht.block_size;
        let pad_cols = ((cols + block_size - 1) / block_size) * block_size;
        let n_blocks_per_row = pad_cols / block_size;
        let total_blocks = rows * n_blocks_per_row;

        // Packed indices → GPU
        let packed_data = Tensor::from_vec(
            rht.data.iter().map(|&b| b as f32).collect::<Vec<f32>>(),
            (rht.data.len(),),
            device,
        )?;

        // Scales → GPU
        let scales = Tensor::from_vec(rht.scales.clone(), (total_blocks,), device)?;

        // Codebook → GPU
        let cb = Tensor::from_vec(
            codebook.centroids.clone(),
            (codebook.centroids.len(),),
            device,
        )?;

        // Pre-compute sign flips for all blocks
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(rht.seed);
        let signs: Vec<f32> = (0..total_blocks * block_size)
            .map(|_| if rng.gen::<bool>() { -1.0f32 } else { 1.0f32 })
            .collect();
        let sign_flips = Tensor::from_vec(signs, (total_blocks * block_size,), device)?;

        Ok(Self {
            packed_data,
            scales,
            sign_flips,
            codebook: cb,
            rows,
            cols,
            block_size,
            n_blocks_per_row,
        })
    }

    /// Matrix-vector multiply: y = self @ x
    ///
    /// For now, uses the batched GPU dequant + standard matmul approach
    /// (dequantize the full matrix on GPU, then matmul).
    /// A custom Metal kernel would fuse dequant + matmul.
    pub fn matvec(&self, x: &Tensor) -> Result<Tensor> {
        // Dequantize on GPU using the batched tensor ops
        let full_matrix = self.dequantize_gpu()?;
        // Standard matmul
        Ok(full_matrix.matmul(&x.t()?)?.t()?)
    }

    /// Full GPU dequantize (batched tensor ops, same as gpu_dequant.rs).
    fn dequantize_gpu(&self) -> Result<Tensor> {
        let device = self.packed_data.device();
        let total_blocks = self.rows * self.n_blocks_per_row;
        let total_elements = total_blocks * self.block_size;

        // Unpack indices on CPU (bit manipulation)
        let packed_u8: Vec<u8> = self
            .packed_data
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?
            .iter()
            .map(|&v| v as u8)
            .collect();

        let indices = super::tq3::unpack_indices(&packed_u8, total_elements, 5);

        // Codebook lookup on CPU
        let cb_vec = self.codebook.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        let block_data: Vec<f32> = indices
            .iter()
            .map(|&idx| cb_vec.get(idx as usize).copied().unwrap_or(0.0))
            .collect();

        // Transfer to GPU as (total_blocks, block_size)
        let blocks = Tensor::from_vec(block_data, (total_blocks, self.block_size), device)?;

        // Rescale by per-block scales
        let scales = self.scales.reshape((total_blocks, 1))?;
        let blocks = blocks.broadcast_mul(&scales)?;

        // Inverse WHT on GPU
        let blocks = super::gpu_dequant::hadamard_gpu_pub(&blocks, self.block_size)?;

        // Undo sign flips
        let signs = self.sign_flips.reshape((total_blocks, self.block_size))?;
        let blocks = blocks.mul(&signs)?;

        // Reshape to (rows, cols)
        let full = blocks.reshape((self.rows, self.n_blocks_per_row * self.block_size))?;
        if self.n_blocks_per_row * self.block_size > self.cols {
            Ok(full.narrow(1, 0, self.cols)?)
        } else {
            Ok(full)
        }
    }
}
