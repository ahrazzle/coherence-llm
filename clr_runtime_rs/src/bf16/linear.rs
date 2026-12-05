//! BF16 linear layer: wraps a Bf16Tensor weight and dispatches matvec via Metal.

use anyhow::Result;

#[cfg(feature = "metal")]
use super::kernels::Bf16Kernels;
#[cfg(feature = "metal")]
use super::tensor::Bf16Tensor;

/// A linear layer with BF16 weights, dispatching to Metal BF16 kernels.
#[cfg(feature = "metal")]
pub struct Bf16Linear {
    pub weight: Bf16Tensor, // [out_dim, in_dim]
    pub bias: Option<Bf16Tensor>,
    pub out_dim: usize,
    pub in_dim: usize,
}

#[cfg(feature = "metal")]
impl Bf16Linear {
    /// Create from a weight tensor (no bias).
    pub fn new(weight: Bf16Tensor) -> Self {
        let out_dim = weight.dim(0);
        let in_dim = weight.dim(1);
        Self {
            weight,
            bias: None,
            out_dim,
            in_dim,
        }
    }

    /// Forward: output = weight × input.
    /// Input shape: [in_dim] (single-token decode) or [batch, in_dim] (prefill).
    pub fn forward(&self, input: &Bf16Tensor, kernels: &Bf16Kernels) -> Result<Bf16Tensor> {
        if input.ndim() == 1 {
            // Matvec: [M, K] × [K] → [M]
            let output = Bf16Tensor::zeros(&kernels.device, vec![self.out_dim])?;
            kernels.run_matvec(&self.weight, input, &output)?;
            Ok(output)
        } else {
            // Batch matvec: [M, K] × [B, K] → [B, M]
            let batch = input.dim(0);
            let output = Bf16Tensor::zeros(&kernels.device, vec![batch, self.out_dim])?;
            // TODO: use batch_matvec kernel
            // For now, sequential
            for b in 0..batch {
                // This is a placeholder — proper implementation uses the batch kernel
                let _ = b;
            }
            anyhow::bail!("batch matvec not yet implemented — use single-token decode")
        }
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_linear_forward() {
        let device = metal::Device::system_default().unwrap();
        let kernels = Bf16Kernels::new(&device).unwrap();

        let w = Bf16Tensor::from_f32_slice(&device, &[1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let x = Bf16Tensor::from_f32_slice(&device, &[3.0, 7.0], vec![2]).unwrap();

        let linear = Bf16Linear::new(w);
        let out = linear.forward(&x, &kernels).unwrap();

        let result = out.to_f32_vec();
        assert!((result[0] - 3.0).abs() < 0.01);
        assert!((result[1] - 7.0).abs() < 0.01);
    }
}
