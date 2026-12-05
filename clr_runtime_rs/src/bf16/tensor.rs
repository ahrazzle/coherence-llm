//! BF16 tensor backed by Metal buffer.
//!
//! A lightweight tensor type that stores data as BF16 in a Metal buffer,
//! enabling native BF16 compute on Apple Silicon without candle's dtype limitations.

use anyhow::Result;
use half::bf16;

#[cfg(feature = "metal")]
use metal::{Buffer, Device as MetalDevice, MTLResourceOptions};

/// A BF16 tensor stored in a Metal buffer.
#[cfg(feature = "metal")]
pub struct Bf16Tensor {
    /// Metal buffer containing BF16 data.
    pub buffer: Buffer,
    /// Tensor shape (e.g., [out_dim, in_dim] for weight matrices).
    pub shape: Vec<usize>,
    /// Total number of elements.
    pub numel: usize,
}

#[cfg(feature = "metal")]
impl Bf16Tensor {
    /// Create a BF16 tensor from a slice of bf16 values.
    pub fn from_bf16_slice(device: &MetalDevice, data: &[bf16], shape: Vec<usize>) -> Result<Self> {
        let numel: usize = shape.iter().product();
        anyhow::ensure!(
            data.len() == numel,
            "data length {} doesn't match shape {:?} (numel={})",
            data.len(),
            shape,
            numel
        );

        let byte_len = numel * 2; // 2 bytes per bf16
        let buffer = device.new_buffer_with_data(
            data.as_ptr() as *const _,
            byte_len as u64,
            MTLResourceOptions::StorageModeShared,
        );

        Ok(Self {
            buffer,
            shape,
            numel,
        })
    }

    /// Create a BF16 tensor from f16 data (converts f16 → bf16).
    pub fn from_f16_slice(
        device: &MetalDevice,
        data: &[half::f16],
        shape: Vec<usize>,
    ) -> Result<Self> {
        let bf16_data: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v.to_f32())).collect();
        Self::from_bf16_slice(device, &bf16_data, shape)
    }

    /// Create a BF16 tensor from f32 data (converts f32 → bf16).
    pub fn from_f32_slice(device: &MetalDevice, data: &[f32], shape: Vec<usize>) -> Result<Self> {
        let bf16_data: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
        Self::from_bf16_slice(device, &bf16_data, shape)
    }

    /// Create an uninitialized BF16 tensor (for output buffers).
    pub fn zeros(device: &MetalDevice, shape: Vec<usize>) -> Result<Self> {
        let numel: usize = shape.iter().product();
        let byte_len = numel * 2;
        let buffer = device.new_buffer(byte_len as u64, MTLResourceOptions::StorageModeShared);
        // Zero-initialize
        unsafe {
            std::ptr::write_bytes(buffer.contents() as *mut u8, 0, byte_len);
        }
        Ok(Self {
            buffer,
            shape,
            numel,
        })
    }

    /// Read tensor contents back to CPU as f32.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let ptr = self.buffer.contents() as *const bf16;
        let slice = unsafe { std::slice::from_raw_parts(ptr, self.numel) };
        slice.iter().map(|v| v.to_f32()).collect()
    }

    /// Read tensor contents back to CPU as bf16.
    pub fn to_bf16_vec(&self) -> Vec<bf16> {
        let ptr = self.buffer.contents() as *const bf16;
        unsafe { std::slice::from_raw_parts(ptr, self.numel).to_vec() }
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Size of a specific dimension.
    pub fn dim(&self, d: usize) -> usize {
        self.shape[d]
    }
}

#[cfg(feature = "metal")]
impl std::fmt::Debug for Bf16Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Bf16Tensor({:?}, numel={})", self.shape, self.numel)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;

    fn get_device() -> MetalDevice {
        MetalDevice::system_default().expect("no Metal device")
    }

    #[test]
    fn test_bf16_tensor_roundtrip() {
        let device = get_device();
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor = Bf16Tensor::from_f32_slice(&device, &data, vec![2, 3]).unwrap();
        assert_eq!(tensor.shape, vec![2, 3]);
        assert_eq!(tensor.numel, 6);

        let back = tensor.to_f32_vec();
        for (a, b) in data.iter().zip(back.iter()) {
            assert!((a - b).abs() < 0.01, "mismatch: {} vs {}", a, b);
        }
    }

    #[test]
    fn test_bf16_tensor_zeros() {
        let device = get_device();
        let tensor = Bf16Tensor::zeros(&device, vec![4, 4]).unwrap();
        let vals = tensor.to_f32_vec();
        assert!(vals.iter().all(|&v| v == 0.0));
    }
}
