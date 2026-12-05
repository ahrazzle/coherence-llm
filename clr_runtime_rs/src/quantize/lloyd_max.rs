//! Lloyd-Max optimal scalar quantizer for Gaussian sources.
//!
//! Used by both Q4 weight quantization and RR-KV cache compression to build
//! codebooks that minimise MSE for a given bit budget.

/// A Lloyd-Max codebook: `centroids` are the reconstruction levels,
/// `boundaries` are the decision thresholds (midpoints between adjacent
/// centroids).
#[derive(Debug, Clone)]
pub struct LloydMaxCodebook {
    pub centroids: Vec<f32>,
    pub boundaries: Vec<f32>,
    pub bits: usize,
}

/// Build a Lloyd-Max codebook for a zero-mean Gaussian with the given `std`,
/// using `n_iter` iterations of the Lloyd algorithm.
///
/// The codebook has `2^bits` levels.  Initial centroids are uniformly spaced
/// from `-3*std` to `+3*std`; this covers 99.7% of the density and converges
/// quickly in practice.
pub fn build_lloyd_max_codebook(bits: usize, std: f32, n_iter: usize) -> LloydMaxCodebook {
    let n_levels = 1usize << bits;
    assert!(n_levels >= 2, "need at least 1 bit");

    // Initial uniform centroids
    let mut centroids: Vec<f32> = (0..n_levels)
        .map(|i| {
            let t = (i as f32 + 0.5) / n_levels as f32;
            -3.0 * std + 6.0 * std * t
        })
        .collect();

    // Generate a large sample from N(0, std^2) for training.
    // Use a simple Box-Muller with a deterministic seed for reproducibility.
    let n_samples = 100_000usize;
    let samples = gaussian_samples(n_samples, std, 42);

    for _ in 0..n_iter {
        // Compute boundaries as midpoints
        let boundaries: Vec<f32> = centroids.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();

        // Accumulate per-centroid sums and counts
        let mut sums = vec![0.0f64; n_levels];
        let mut counts = vec![0usize; n_levels];

        for &s in &samples {
            let idx = quantize_scalar(s, &boundaries);
            sums[idx] += s as f64;
            counts[idx] += 1;
        }

        // Update centroids
        for i in 0..n_levels {
            if counts[i] > 0 {
                centroids[i] = (sums[i] / counts[i] as f64) as f32;
            }
        }
    }

    // Final boundaries
    let boundaries: Vec<f32> = centroids.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();

    LloydMaxCodebook {
        centroids,
        boundaries,
        bits,
    }
}

/// Quantize a scalar to the nearest centroid index using binary search on
/// the boundary array.
#[inline]
pub fn quantize_scalar(x: f32, boundaries: &[f32]) -> usize {
    match boundaries.binary_search_by(|b| b.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Less)) {
        Ok(i) => i + 1,
        Err(i) => i,
    }
}

/// Generate `n` samples from N(0, std^2) using Box-Muller with a simple LCG.
fn gaussian_samples(n: usize, std: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        // Simple LCG for reproducibility (no external dep needed here)
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = (state >> 33) as f32 / (1u64 << 31) as f32;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = (state >> 33) as f32 / (1u64 << 31) as f32;

        // Clamp to avoid log(0)
        let u1 = u1.max(1e-10);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos() * std);
        if out.len() < n {
            out.push(r * theta.sin() * std);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codebook_levels() {
        let cb = build_lloyd_max_codebook(2, 1.0, 20);
        assert_eq!(cb.centroids.len(), 4);
        assert_eq!(cb.boundaries.len(), 3);
        // Centroids should be sorted
        for w in cb.centroids.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn test_quantize_scalar_edges() {
        let boundaries = vec![-1.0, 0.0, 1.0];
        assert_eq!(quantize_scalar(-2.0, &boundaries), 0);
        assert_eq!(quantize_scalar(-0.5, &boundaries), 1);
        assert_eq!(quantize_scalar(0.5, &boundaries), 2);
        assert_eq!(quantize_scalar(2.0, &boundaries), 3);
    }
}
