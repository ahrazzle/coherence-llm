//! Metal compute kernels for BF16 operations.
//!
//! All kernels use BF16 inputs with F32 accumulation for numerical stability.
//! This matches the behavior of BF16 training (accumulate in F32, store in BF16).
//!
//! Kernels:
//!   - matvec: [M, K] × [K] → [M]  (single-token decode, bandwidth-bound)
//!   - matmul: [M, K] × [K, N] → [M, N]  (prefill, compute-bound)
//!   - rms_norm: normalize in F32, output BF16
//!   - softmax: exp/sum in F32, output BF16
//!   - rope: rotate in F32, output BF16
//!   - elementwise: add, mul, silu in BF16

use anyhow::Result;

#[cfg(feature = "metal")]
use metal::*;

/// Metal shader source for BF16 compute kernels.
#[cfg(feature = "metal")]
pub const BF16_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

// ============================================================
// Matrix-vector multiply: out[m] = sum_k weight[m,k] * input[k]
// BF16 weights, BF16 input, BF16 output.
// ============================================================
kernel void bf16_matvec(
    device const bfloat *weight [[buffer(0)]],
    device const bfloat *input  [[buffer(1)]],
    device bfloat *output       [[buffer(2)]],
    constant uint &M            [[buffer(3)]],
    constant uint &K            [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= M) return;

    float sum = 0.0f;
    device const bfloat *row = weight + gid * K;

    uint k = 0;
    for (; k + 3 < K; k += 4) {
        sum += float(row[k])     * float(input[k]);
        sum += float(row[k + 1]) * float(input[k + 1]);
        sum += float(row[k + 2]) * float(input[k + 2]);
        sum += float(row[k + 3]) * float(input[k + 3]);
    }
    for (; k < K; k++) {
        sum += float(row[k]) * float(input[k]);
    }

    output[gid] = bfloat(sum);
}

// ============================================================
// Mixed-precision matvec: BF16 weights × F32 input → F32 output.
// Hidden states stay in F32 between layers to prevent precision loss.
// Weights stored as BF16 to halve memory bandwidth.
// ============================================================
kernel void bf16w_f32io_matvec(
    device const bfloat *weight [[buffer(0)]],   // [M, K] BF16 weights
    device const float  *input  [[buffer(1)]],   // [K] F32 hidden state
    device float *output        [[buffer(2)]],   // [M] F32 output
    constant uint &M            [[buffer(3)]],
    constant uint &K            [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= M) return;

    // Match Python's BF16 matmul: convert input to BF16 before multiply.
    // This ensures the products match Python's BF16 * BF16 arithmetic.
    // Accumulation stays in F32 for stability (same as GPU BF16 matmul).
    float sum = 0.0f;
    device const bfloat *row = weight + gid * K;

    uint k = 0;
    for (; k + 3 < K; k += 4) {
        sum += float(row[k])     * float(bfloat(input[k]));
        sum += float(row[k + 1]) * float(bfloat(input[k + 1]));
        sum += float(row[k + 2]) * float(bfloat(input[k + 2]));
        sum += float(row[k + 3]) * float(bfloat(input[k + 3]));
    }
    for (; k < K; k++) {
        sum += float(row[k]) * float(bfloat(input[k]));
    }

    output[gid] = sum;
}

// ============================================================
// Batched matrix-vector: out[b, m] = sum_k weight[m, k] * input[b, k]
// For prefill with batch_size > 1.
// ============================================================
kernel void bf16_batch_matvec(
    device const bfloat *weight [[buffer(0)]],  // [M, K]
    device const bfloat *input  [[buffer(1)]],  // [B, K]
    device bfloat *output       [[buffer(2)]],  // [B, M]
    constant uint &M            [[buffer(3)]],
    constant uint &K            [[buffer(4)]],
    constant uint &B            [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]       // (m, b)
) {
    uint m = gid.x;
    uint b = gid.y;
    if (m >= M || b >= B) return;

    float sum = 0.0f;
    device const bfloat *row = weight + m * K;
    device const bfloat *inp = input + b * K;

    for (uint k = 0; k < K; k++) {
        sum += float(row[k]) * float(inp[k]);
    }

    output[b * M + m] = bfloat(sum);
}

// ============================================================
// RMS Norm: out = (x / rms(x)) * weight
// Accumulate in F32 for numerical stability.
// ============================================================
kernel void bf16_rms_norm(
    device const bfloat *input   [[buffer(0)]],  // [dim]
    device const float  *weight  [[buffer(1)]],  // [dim] (F32 norm weights)
    device bfloat *output        [[buffer(2)]],  // [dim]
    constant uint &dim           [[buffer(3)]],
    constant float &eps          [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    // First pass: compute RMS (need threadgroup reduction)
    // For simplicity, each thread processes one element but reads the full
    // input to compute RMS. This is O(dim) per thread — fine for dim ≤ 8192.
    if (gid >= dim) return;

    float sum_sq = 0.0f;
    for (uint i = 0; i < dim; i++) {
        float v = float(input[i]);
        sum_sq += v * v;
    }
    float rms = sqrt(sum_sq / float(dim) + eps);

    float x = float(input[gid]);
    output[gid] = bfloat((x / rms) * weight[gid]);
}

// ============================================================
// Softmax: out = exp(x - max(x)) / sum(exp(x - max(x)))
// F32 accumulation, BF16 output.
// ============================================================
kernel void bf16_softmax(
    device const bfloat *input  [[buffer(0)]],  // [seq_len]
    device bfloat *output       [[buffer(1)]],  // [seq_len]
    constant uint &len          [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;

    // Find max (each thread scans full input — fine for attention lengths)
    float max_val = -INFINITY;
    for (uint i = 0; i < len; i++) {
        float v = float(input[i]);
        max_val = max(max_val, v);
    }

    // Compute exp sum
    float exp_sum = 0.0f;
    for (uint i = 0; i < len; i++) {
        exp_sum += exp(float(input[i]) - max_val);
    }

    float x = float(input[gid]);
    output[gid] = bfloat(exp(x - max_val) / exp_sum);
}

// ============================================================
// Element-wise operations
// ============================================================

// Add: out = a + b
kernel void bf16_add(
    device const bfloat *a  [[buffer(0)]],
    device const bfloat *b  [[buffer(1)]],
    device bfloat *out      [[buffer(2)]],
    constant uint &n        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

// Mul: out = a * b
kernel void bf16_mul(
    device const bfloat *a  [[buffer(0)]],
    device const bfloat *b  [[buffer(1)]],
    device bfloat *out      [[buffer(2)]],
    constant uint &n        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = bfloat(float(a[gid]) * float(b[gid]));
}

// Scale: out = a * scalar
kernel void bf16_scale(
    device const bfloat *a  [[buffer(0)]],
    device bfloat *out      [[buffer(1)]],
    constant float &scalar  [[buffer(2)]],
    constant uint &n        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = bfloat(float(a[gid]) * scalar);
}

// SiLU: out = x * sigmoid(x)
kernel void bf16_silu(
    device const bfloat *input [[buffer(0)]],
    device bfloat *output      [[buffer(1)]],
    constant uint &n           [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float x = float(input[gid]);
    float sig = 1.0f / (1.0f + exp(-x));
    output[gid] = bfloat(x * sig);
}

// Gated SiLU: out = silu(gate) * up
kernel void bf16_gated_silu(
    device const bfloat *gate [[buffer(0)]],
    device const bfloat *up   [[buffer(1)]],
    device bfloat *output     [[buffer(2)]],
    constant uint &n          [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = float(gate[gid]);
    float sig = 1.0f / (1.0f + exp(-g));
    output[gid] = bfloat(g * sig * float(up[gid]));
}

// RoPE: rotate pairs of elements
kernel void bf16_rope(
    device bfloat *x         [[buffer(0)]],  // [n_heads, head_dim] — modified in-place
    device const float *cos  [[buffer(1)]],  // [half_dim]
    device const float *sin  [[buffer(2)]],  // [half_dim]
    constant uint &n_heads   [[buffer(3)]],
    constant uint &head_dim  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]    // (half_dim_idx, head_idx)
) {
    uint d = gid.x;
    uint h = gid.y;
    uint half_dim = head_dim / 2;
    if (d >= half_dim || h >= n_heads) return;

    uint base = h * head_dim;
    float x1 = float(x[base + d]);
    float x2 = float(x[base + d + half_dim]);
    float c = cos[d];
    float s = sin[d];

    x[base + d]        = bfloat(x1 * c - x2 * s);
    x[base + d + half_dim] = bfloat(x1 * s + x2 * c);
}

// ============================================================
// F32 element-wise ops (for mixed-precision hidden states)
// ============================================================

kernel void f32_add(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out     [[buffer(2)]],
    constant uint &n      [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = a[gid] + b[gid];
}

kernel void f32_mul(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out     [[buffer(2)]],
    constant uint &n      [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = a[gid] * b[gid];
}

kernel void f32_scale(
    device const float *a [[buffer(0)]],
    device float *out     [[buffer(1)]],
    constant float &s     [[buffer(2)]],
    constant uint &n      [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = a[gid] * s;
}

kernel void f32_silu(
    device const float *input [[buffer(0)]],
    device float *output      [[buffer(1)]],
    constant uint &n          [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float x = input[gid];
    output[gid] = x / (1.0f + exp(-x));
}

kernel void f32_gated_silu(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device float *output     [[buffer(2)]],
    constant uint &n         [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = gate[gid];
    output[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void f32_rms_norm(
    device const float *input  [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *output       [[buffer(2)]],
    constant uint &dim         [[buffer(3)]],
    constant float &eps        [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    float sum_sq = 0.0f;
    for (uint i = 0; i < dim; i++) {
        sum_sq += input[i] * input[i];
    }
    float rms = sqrt(sum_sq / float(dim) + eps);
    output[gid] = (input[gid] / rms) * weight[gid];
}

// Round F32 to BF16 precision in-place. Simulates BF16 arithmetic.
kernel void f32_round_bf16(
    device float *data [[buffer(0)]],
    constant uint &n   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    data[gid] = float(bfloat(data[gid]));
}

kernel void f32_softcap(
    device const float *input [[buffer(0)]],
    device float *output      [[buffer(1)]],
    constant float &cap       [[buffer(2)]],
    constant uint &n          [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float x = input[gid];
    output[gid] = tanh(x / cap) * cap;
}

// Softcap: out = tanh(x / cap) * cap
kernel void bf16_softcap(
    device const bfloat *input [[buffer(0)]],
    device bfloat *output      [[buffer(1)]],
    constant float &cap        [[buffer(2)]],
    constant uint &n           [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float x = float(input[gid]);
    output[gid] = bfloat(tanh(x / cap) * cap);
}
"#;

/// Compiled Metal pipeline states for BF16 kernels.
#[cfg(feature = "metal")]
pub struct Bf16Kernels {
    pub matvec: ComputePipelineState,
    pub matvec_mixed: ComputePipelineState, // BF16 weights × F32 I/O
    pub batch_matvec: ComputePipelineState,
    pub rms_norm: ComputePipelineState,
    pub softmax: ComputePipelineState,
    pub add: ComputePipelineState,
    pub mul: ComputePipelineState,
    pub scale: ComputePipelineState,
    pub silu: ComputePipelineState,
    pub gated_silu: ComputePipelineState,
    pub rope: ComputePipelineState,
    pub softcap: ComputePipelineState,
    // F32 mixed-precision kernels (hidden states in F32, weights in BF16)
    pub f32_add: ComputePipelineState,
    pub f32_mul: ComputePipelineState,
    pub f32_scale: ComputePipelineState,
    pub f32_silu: ComputePipelineState,
    pub f32_gated_silu: ComputePipelineState,
    pub f32_rms_norm: ComputePipelineState,
    pub f32_softcap: ComputePipelineState,
    pub f32_round_bf16: ComputePipelineState,
    pub command_queue: CommandQueue,
    pub device: metal::Device,
}

#[cfg(feature = "metal")]
impl Bf16Kernels {
    /// Compile all BF16 Metal kernels.
    pub fn new(device: &metal::Device) -> Result<Self> {
        let library = device
            .new_library_with_source(BF16_KERNELS, &CompileOptions::new())
            .map_err(|e| anyhow::anyhow!("BF16 Metal shader compilation failed: {}", e))?;

        let load = |name: &str| -> Result<ComputePipelineState> {
            let func = library
                .get_function(name, None)
                .map_err(|e| anyhow::anyhow!("kernel '{}': {}", name, e))?;
            device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| anyhow::anyhow!("pipeline '{}': {}", name, e))
        };

        let command_queue = device.new_command_queue();

        Ok(Self {
            matvec: load("bf16_matvec")?,
            matvec_mixed: load("bf16w_f32io_matvec")?,
            batch_matvec: load("bf16_batch_matvec")?,
            rms_norm: load("bf16_rms_norm")?,
            softmax: load("bf16_softmax")?,
            add: load("bf16_add")?,
            mul: load("bf16_mul")?,
            scale: load("bf16_scale")?,
            silu: load("bf16_silu")?,
            gated_silu: load("bf16_gated_silu")?,
            rope: load("bf16_rope")?,
            softcap: load("bf16_softcap")?,
            f32_add: load("f32_add")?,
            f32_mul: load("f32_mul")?,
            f32_scale: load("f32_scale")?,
            f32_silu: load("f32_silu")?,
            f32_gated_silu: load("f32_gated_silu")?,
            f32_rms_norm: load("f32_rms_norm")?,
            f32_softcap: load("f32_softcap")?,
            f32_round_bf16: load("f32_round_bf16")?,
            command_queue,
            device: device.clone(),
        })
    }

    // ---------------------------------------------------------------
    // Helper: submit a single command buffer and wait
    // ---------------------------------------------------------------

    fn submit_and_wait(&self, cmd: &metal::CommandBufferRef) {
        cmd.commit();
        cmd.wait_until_completed();
    }

    // ---------------------------------------------------------------
    // Kernel dispatch methods
    // ---------------------------------------------------------------

    /// Run a matvec: [M, K] × [K] → [M].
    pub fn run_matvec(
        &self,
        weight: &super::tensor::Bf16Tensor,
        input: &super::tensor::Bf16Tensor,
        output: &super::tensor::Bf16Tensor,
    ) -> Result<()> {
        let m = weight.dim(0) as u32;
        let k = weight.dim(1) as u32;

        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec);
        enc.set_buffer(0, Some(&weight.buffer), 0);
        enc.set_buffer(1, Some(&input.buffer), 0);
        enc.set_buffer(2, Some(&output.buffer), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const _);
        enc.set_bytes(4, 4, &k as *const u32 as *const _);

        let tpg = MTLSize::new(m as u64, 1, 1);
        let tpt = MTLSize::new(self.matvec.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Mixed-precision matvec: BF16 weights × F32 input → F32 output.
    /// This is the key kernel for keeping hidden states in F32 while
    /// storing weights in BF16 (half the memory bandwidth of F32).
    pub fn run_matvec_mixed(
        &self,
        weight: &super::tensor::Bf16Tensor, // [M, K] BF16
        input: &Buffer,                     // [K] F32
        output: &Buffer,                    // [M] F32
        m: u32,
        k_dim: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_mixed);
        enc.set_buffer(0, Some(&weight.buffer), 0);
        enc.set_buffer(1, Some(input), 0);
        enc.set_buffer(2, Some(output), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const _);
        enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);

        let tpg = MTLSize::new(m as u64, 1, 1);
        let tpt = MTLSize::new(self.matvec_mixed.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 RMS norm on Metal.
    pub fn run_f32_rms_norm(
        &self,
        input: &Buffer,
        weight: &Buffer,
        output: &Buffer,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_rms_norm);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(weight), 0);
        enc.set_buffer(2, Some(output), 0);
        enc.set_bytes(3, 4, &dim as *const u32 as *const _);
        enc.set_bytes(4, 4, &eps as *const f32 as *const _);
        let tpg = MTLSize::new(dim as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_rms_norm.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 element-wise add on Metal.
    pub fn run_f32_add(&self, a: &Buffer, b: &Buffer, out: &Buffer, n: u32) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_add);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_add.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 scale on Metal.
    pub fn run_f32_scale(&self, a: &Buffer, out: &Buffer, scalar: f32, n: u32) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_scale);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(out), 0);
        enc.set_bytes(2, 4, &scalar as *const f32 as *const _);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_scale.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 gated SiLU on Metal.
    pub fn run_f32_gated_silu(
        &self,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_gated_silu);
        enc.set_buffer(0, Some(gate), 0);
        enc.set_buffer(1, Some(up), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_gated_silu.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 softcap on Metal.
    pub fn run_f32_softcap(&self, input: &Buffer, output: &Buffer, cap: f32, n: u32) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_softcap);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(output), 0);
        enc.set_bytes(2, 4, &cap as *const f32 as *const _);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_softcap.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 SiLU on Metal: out = x * sigmoid(x).
    pub fn run_f32_silu(&self, input: &Buffer, output: &Buffer, n: u32) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_silu);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(output), 0);
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_silu.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// F32 element-wise mul on Metal: out = a * b.
    pub fn run_f32_mul(&self, a: &Buffer, b: &Buffer, out: &Buffer, n: u32) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_mul);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_mul.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Round F32 buffer to BF16 precision in-place.
    /// Simulates BF16 arithmetic to match Python's BF16 model behavior.
    pub fn run_f32_round_bf16(&self, data: &Buffer, n: u32) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_round_bf16);
        enc.set_buffer(0, Some(data), 0);
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.f32_round_bf16.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// RMS norm: output[i] = (input[i] / rms(input)) * weight[i].
    /// `weight` is an F32 Metal buffer, `input`/`output` are BF16.
    pub fn run_rms_norm(
        &self,
        input: &super::tensor::Bf16Tensor,
        weight: &Buffer,
        output: &super::tensor::Bf16Tensor,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rms_norm);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(weight), 0);
        enc.set_buffer(2, Some(&output.buffer), 0);
        enc.set_bytes(3, 4, &dim as *const u32 as *const _);
        enc.set_bytes(4, 4, &eps as *const f32 as *const _);

        let tpg = MTLSize::new(dim as u64, 1, 1);
        let tpt = MTLSize::new(self.rms_norm.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Softmax over `len` BF16 elements.
    pub fn run_softmax(
        &self,
        input: &super::tensor::Bf16Tensor,
        output: &super::tensor::Bf16Tensor,
        len: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.softmax);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&output.buffer), 0);
        enc.set_bytes(2, 4, &len as *const u32 as *const _);

        let tpg = MTLSize::new(len as u64, 1, 1);
        let tpt = MTLSize::new(self.softmax.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Element-wise add: out = a + b.
    pub fn run_add(
        &self,
        a: &super::tensor::Bf16Tensor,
        b: &super::tensor::Bf16Tensor,
        out: &super::tensor::Bf16Tensor,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.add);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);

        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.add.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Element-wise mul: out = a * b.
    pub fn run_mul(
        &self,
        a: &super::tensor::Bf16Tensor,
        b: &super::tensor::Bf16Tensor,
        out: &super::tensor::Bf16Tensor,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.mul);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);

        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.mul.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Scale: out = a * scalar.
    pub fn run_scale(
        &self,
        a: &super::tensor::Bf16Tensor,
        out: &super::tensor::Bf16Tensor,
        scalar: f32,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.scale);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        enc.set_bytes(2, 4, &scalar as *const f32 as *const _);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);

        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.scale.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// SiLU: out = x * sigmoid(x).
    pub fn run_silu(
        &self,
        input: &super::tensor::Bf16Tensor,
        output: &super::tensor::Bf16Tensor,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.silu);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&output.buffer), 0);
        enc.set_bytes(2, 4, &n as *const u32 as *const _);

        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.silu.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Gated SiLU: out = silu(gate) * up.
    pub fn run_gated_silu(
        &self,
        gate: &super::tensor::Bf16Tensor,
        up: &super::tensor::Bf16Tensor,
        output: &super::tensor::Bf16Tensor,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.gated_silu);
        enc.set_buffer(0, Some(&gate.buffer), 0);
        enc.set_buffer(1, Some(&up.buffer), 0);
        enc.set_buffer(2, Some(&output.buffer), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);

        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.gated_silu.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// RoPE: rotate pairs in-place. x has shape [n_heads, head_dim].
    /// cos/sin are F32 Metal buffers with shape [half_dim].
    pub fn run_rope(
        &self,
        x: &super::tensor::Bf16Tensor,
        cos: &Buffer,
        sin: &Buffer,
        n_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let half_dim = head_dim / 2;
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rope);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(cos), 0);
        enc.set_buffer(2, Some(sin), 0);
        enc.set_bytes(3, 4, &n_heads as *const u32 as *const _);
        enc.set_bytes(4, 4, &head_dim as *const u32 as *const _);

        let tpg = MTLSize::new(half_dim as u64, n_heads as u64, 1);
        let tpt = MTLSize::new(
            self.rope.thread_execution_width().min(half_dim as u64),
            1,
            1,
        );
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }

    /// Softcap: out = tanh(input / cap) * cap.
    pub fn run_softcap(
        &self,
        input: &super::tensor::Bf16Tensor,
        output: &super::tensor::Bf16Tensor,
        cap: f32,
        n: u32,
    ) -> Result<()> {
        let cmd = self.command_queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.softcap);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&output.buffer), 0);
        enc.set_bytes(2, 4, &cap as *const f32 as *const _);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);

        let tpg = MTLSize::new(n as u64, 1, 1);
        let tpt = MTLSize::new(self.softcap.thread_execution_width(), 1, 1);
        enc.dispatch_threads(tpg, tpt);
        enc.end_encoding();
        self.submit_and_wait(cmd);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use half::bf16;

    fn get_device() -> metal::Device {
        metal::Device::system_default().expect("no Metal device")
    }

    #[test]
    fn test_bf16_kernel_compilation() {
        let device = get_device();
        let kernels = Bf16Kernels::new(&device).expect("failed to compile BF16 kernels");
        // If we get here, all 11 kernels compiled successfully
        assert!(kernels.matvec.thread_execution_width() > 0);
    }

    #[test]
    fn test_bf16_matvec() {
        let device = get_device();
        let kernels = Bf16Kernels::new(&device).unwrap();

        // 2×3 weight matrix × 3-element vector = 2-element output
        // [1 2 3] × [1]   [1+4+9]     [14]
        // [4 5 6]   [2] = [4+10+18] = [32]
        //            [3]
        let w_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let i_data: Vec<f32> = vec![1.0, 2.0, 3.0];

        let weight =
            super::super::tensor::Bf16Tensor::from_f32_slice(&device, &w_data, vec![2, 3]).unwrap();
        let input =
            super::super::tensor::Bf16Tensor::from_f32_slice(&device, &i_data, vec![3]).unwrap();
        let output = super::super::tensor::Bf16Tensor::zeros(&device, vec![2]).unwrap();

        kernels.run_matvec(&weight, &input, &output).unwrap();

        let result = output.to_f32_vec();
        assert!(
            (result[0] - 14.0).abs() < 0.1,
            "expected 14, got {}",
            result[0]
        );
        assert!(
            (result[1] - 32.0).abs() < 0.1,
            "expected 32, got {}",
            result[1]
        );
    }
}
