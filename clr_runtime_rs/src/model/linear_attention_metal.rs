#![cfg(feature = "metal")]

use std::sync::OnceLock;

use anyhow::{Error, Result};
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp3, DType, Layout, MetalDevice, MetalStorage, Shape, Tensor};
use candle_metal_kernels::utils::{set_param, EncoderProvider};
use metal::{CompileOptions, ComputePipelineState, MTLResourceUsage, MTLSize};

const LINEAR_ATTENTION_SSM_METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint NORM_GATE_THREADS = 256;

kernel void fused_ssm_step(
    device const float* state    [[buffer(0)]],
    device const float* qk       [[buffer(1)]],
    device const float* vs       [[buffer(2)]],
    device float* out            [[buffer(3)]],
    constant uint& khd           [[buffer(4)]],
    constant uint& vhd           [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint head = gid.y;
    if (col >= vhd) {
        return;
    }

    const uint state_head_base = head * khd * vhd;
    const uint out_head_base = head * (khd + 1) * vhd;
    const uint q_base = (head * 2) * khd;
    const uint k_base = q_base + khd;
    const uint vs_base = head * (vhd + 2);

    const float v_val = vs[vs_base + col];
    const float decay = vs[vs_base + vhd];
    const float scale = vs[vs_base + vhd + 1];

    float acc = 0.0f;
    for (uint row = 0; row < khd; ++row) {
        const uint idx = state_head_base + row * vhd + col;
        const float next = state[idx] * decay + (qk[k_base + row] * v_val) * scale;
        out[out_head_base + row * vhd + col] = next;
        acc += next * qk[q_base + row];
    }
    out[out_head_base + khd * vhd + col] = acc;
}

kernel void fused_norm_gate(
    device const float* y        [[buffer(0)]],
    device const float* z        [[buffer(1)]],
    device const float* weight   [[buffer(2)]],
    device float* out            [[buffer(3)]],
    constant uint& dim           [[buffer(4)]],
    constant float& eps          [[buffer(5)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 tgp                    [[threadgroup_position_in_grid]]
) {
    const uint row = tgp.y;
    const uint base = row * dim;
    threadgroup float reduce[NORM_GATE_THREADS];

    float local_sum = 0.0f;
    for (uint col = tid; col < dim; col += NORM_GATE_THREADS) {
        const float v = y[base + col];
        local_sum += v * v;
    }
    reduce[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = NORM_GATE_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt(reduce[0] / float(dim) + eps);
    for (uint col = tid; col < dim; col += NORM_GATE_THREADS) {
        const float yv = y[base + col];
        const float zv = z[base + col];
        const float sig = 1.0f / (1.0f + exp(-zv));
        out[base + col] = (yv * inv_rms * weight[col]) * (zv * sig);
    }
}
"#;

const LINEAR_ATTENTION_CONV_METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void fused_conv1d_step(
    device const float* state    [[buffer(0)]],
    device const float* new_col  [[buffer(1)]],
    device const float* weights  [[buffer(2)]],
    device float* out            [[buffer(3)]],
    constant uint& buf_len       [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]]
) {
    const uint row = gid;
    const uint weight_base = row * (buf_len + 1);
    const uint out_base = row * (buf_len + 1);
    const uint state_base = row * buf_len;

    float acc = new_col[row] * weights[weight_base + buf_len];
    for (uint i = 0; i < buf_len; ++i) {
        const float hist = state[state_base + i];
        acc += hist * weights[weight_base + i];
        if (i + 1 < buf_len) {
            out[out_base + i] = state[state_base + i + 1];
        }
    }
    if (buf_len > 0) {
        out[out_base + buf_len - 1] = new_col[row];
    }
    out[out_base + buf_len] = acc;
}
"#;

pub fn prewarm(device: &MetalDevice) -> Result<()> {
    let _ = ssm_kernels(device)?;
    Ok(())
}

pub fn fused_ssm_step(state: &Tensor, qk: &Tensor, vs: &Tensor) -> Result<Option<Tensor>> {
    let device = match state.device().as_metal_device() {
        Ok(device) => device,
        Err(_) => return Ok(None),
    };
    let kernels = ssm_kernels(device)?;
    Ok(Some(state.apply_op3_no_bwd(
        qk,
        vs,
        &FusedSsmStepOp {
            pipeline: &kernels.pipeline,
        },
    )?))
}

pub fn fused_norm_gate(
    y: &Tensor,
    z: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<Option<Tensor>> {
    let device = match y.device().as_metal_device() {
        Ok(device) => device,
        Err(_) => return Ok(None),
    };
    let kernels = ssm_kernels(device)?;
    Ok(Some(y.apply_op3_no_bwd(
        z,
        weight,
        &FusedNormGateOp {
            pipeline: &kernels.norm_gate_pipeline,
            eps: eps as f32,
        },
    )?))
}

pub fn fused_conv1d_step(
    state: &Tensor,
    new_col: &Tensor,
    weights: &Tensor,
) -> Result<Option<Tensor>> {
    let device = match state.device().as_metal_device() {
        Ok(device) => device,
        Err(_) => return Ok(None),
    };
    let kernels = conv_kernels(device)?;
    Ok(Some(state.apply_op3_no_bwd(
        new_col,
        weights,
        &FusedConv1dStepOp {
            pipeline: &kernels.pipeline,
        },
    )?))
}

struct SsmMetalKernels {
    pipeline: ComputePipelineState,
    norm_gate_pipeline: ComputePipelineState,
}

impl SsmMetalKernels {
    fn new(device: &MetalDevice) -> Result<Self> {
        let library = device
            .device()
            .new_library_with_source(LINEAR_ATTENTION_SSM_METAL, &CompileOptions::new())
            .map_err(Error::msg)?;
        let step_fn = library
            .get_function("fused_ssm_step", None)
            .map_err(Error::msg)?;
        let norm_gate_fn = library
            .get_function("fused_norm_gate", None)
            .map_err(Error::msg)?;
        let pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&step_fn)
            .map_err(Error::msg)?;
        let norm_gate_pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&norm_gate_fn)
            .map_err(Error::msg)?;
        Ok(Self {
            pipeline,
            norm_gate_pipeline,
        })
    }
}

struct ConvMetalKernels {
    pipeline: ComputePipelineState,
}

impl ConvMetalKernels {
    fn new(device: &MetalDevice) -> Result<Self> {
        let library = device
            .device()
            .new_library_with_source(LINEAR_ATTENTION_CONV_METAL, &CompileOptions::new())
            .map_err(Error::msg)?;
        let conv_fn = library
            .get_function("fused_conv1d_step", None)
            .map_err(Error::msg)?;
        let pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&conv_fn)
            .map_err(Error::msg)?;
        Ok(Self { pipeline })
    }
}

fn ssm_kernels(device: &MetalDevice) -> Result<&'static SsmMetalKernels> {
    static KERNELS: OnceLock<SsmMetalKernels> = OnceLock::new();
    if let Some(kernels) = KERNELS.get() {
        return Ok(kernels);
    }
    let compiled = SsmMetalKernels::new(device)?;
    let _ = KERNELS.set(compiled);
    Ok(KERNELS
        .get()
        .expect("linear attention metal kernels initialized"))
}

fn conv_kernels(device: &MetalDevice) -> Result<&'static ConvMetalKernels> {
    static KERNELS: OnceLock<ConvMetalKernels> = OnceLock::new();
    if let Some(kernels) = KERNELS.get() {
        return Ok(kernels);
    }
    let compiled = ConvMetalKernels::new(device)?;
    let _ = KERNELS.set(compiled);
    Ok(KERNELS
        .get()
        .expect("linear attention conv metal kernels initialized"))
}

struct FusedSsmStepOp<'a> {
    pipeline: &'a ComputePipelineState,
}

struct FusedNormGateOp<'a> {
    pipeline: &'a ComputePipelineState,
    eps: f32,
}

struct FusedConv1dStepOp<'a> {
    pipeline: &'a ComputePipelineState,
}

impl CustomOp3 for FusedSsmStepOp<'_> {
    fn name(&self) -> &'static str {
        "linear-attention-fused-ssm-metal"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("linear attention fused ssm is only available on Metal")
    }

    fn metal_fwd(
        &self,
        state: &MetalStorage,
        state_l: &Layout,
        qk: &MetalStorage,
        qk_l: &Layout,
        vs: &MetalStorage,
        vs_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(state_l, "linear-attention-fused-ssm state")?;
        ensure_contiguous(qk_l, "linear-attention-fused-ssm qk")?;
        ensure_contiguous(vs_l, "linear-attention-fused-ssm vs")?;
        if state.dtype() != DType::F32 || qk.dtype() != DType::F32 || vs.dtype() != DType::F32 {
            candle_core::bail!("linear-attention-fused-ssm expects state=qk=vs=f32")
        }

        let state_dims = state_l.shape().dims();
        let qk_dims = qk_l.shape().dims();
        let vs_dims = vs_l.shape().dims();
        let [n_heads, khd, vhd]: [usize; 3] = state_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-ssm expects state shape [heads, khd, vhd]".into(),
            )
        })?;
        let [qk_heads, qk_planes, qk_khd]: [usize; 3] = qk_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-ssm expects qk shape [heads, 2, khd]".into(),
            )
        })?;
        let [vs_heads, vs_cols]: [usize; 2] = vs_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-ssm expects vs shape [heads, vhd + 2]".into(),
            )
        })?;
        if qk_heads != n_heads
            || qk_planes != 2
            || qk_khd != khd
            || vs_heads != n_heads
            || vs_cols != vhd + 2
        {
            candle_core::bail!("linear-attention-fused-ssm shape mismatch")
        }

        let out_shape = Shape::from((n_heads, khd + 1, vhd));
        let out_count = out_shape.elem_count();
        let device = state.device();
        let out = device.new_buffer(out_count, DType::F32, "linear-attention-fused-ssm")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let state_offset = contiguous_offset_bytes(state_l, state.dtype())?;
        let qk_offset = contiguous_offset_bytes(qk_l, qk.dtype())?;
        let vs_offset = contiguous_offset_bytes(vs_l, vs.dtype())?;
        set_param(encoder, 0, (state.buffer(), state_offset));
        set_param(encoder, 1, (qk.buffer(), qk_offset));
        set_param(encoder, 2, (vs.buffer(), vs_offset));
        set_param(encoder, 3, (out_storage.buffer(), 0usize));
        set_param(encoder, 4, khd as u32);
        set_param(encoder, 5, vhd as u32);

        encoder.use_resource(state.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(qk.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(vs.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let block = self
            .pipeline
            .max_total_threads_per_threadgroup()
            .min(vhd as u64)
            .max(1);
        let grid_dims = MTLSize {
            width: vhd as u64,
            height: n_heads as u64,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: block,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);

        Ok((out_storage, out_shape))
    }
}

impl CustomOp3 for FusedNormGateOp<'_> {
    fn name(&self) -> &'static str {
        "linear-attention-fused-norm-gate-metal"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("linear attention fused norm-gate is only available on Metal")
    }

    fn metal_fwd(
        &self,
        y: &MetalStorage,
        y_l: &Layout,
        z: &MetalStorage,
        z_l: &Layout,
        weight: &MetalStorage,
        weight_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(y_l, "linear-attention-fused-norm-gate y")?;
        ensure_contiguous(z_l, "linear-attention-fused-norm-gate z")?;
        ensure_contiguous(weight_l, "linear-attention-fused-norm-gate weight")?;
        if y.dtype() != DType::F32 || z.dtype() != DType::F32 || weight.dtype() != DType::F32 {
            candle_core::bail!("linear-attention-fused-norm-gate expects y=z=weight=f32")
        }

        let y_dims = y_l.shape().dims();
        let z_dims = z_l.shape().dims();
        let weight_dims = weight_l.shape().dims();
        let [rows, dim]: [usize; 2] = y_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-norm-gate expects y shape [rows, dim]".into(),
            )
        })?;
        let [z_rows, z_dim]: [usize; 2] = z_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-norm-gate expects z shape [rows, dim]".into(),
            )
        })?;
        let [weight_dim]: [usize; 1] = weight_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-norm-gate expects weight shape [dim]".into(),
            )
        })?;
        if z_rows != rows || z_dim != dim || weight_dim != dim {
            candle_core::bail!("linear-attention-fused-norm-gate shape mismatch")
        }

        let out_shape = Shape::from((rows, dim));
        let out_count = out_shape.elem_count();
        let device = y.device();
        let out = device.new_buffer(out_count, DType::F32, "linear-attention-fused-norm-gate")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let y_offset = contiguous_offset_bytes(y_l, y.dtype())?;
        let z_offset = contiguous_offset_bytes(z_l, z.dtype())?;
        let weight_offset = contiguous_offset_bytes(weight_l, weight.dtype())?;
        set_param(encoder, 0, (y.buffer(), y_offset));
        set_param(encoder, 1, (z.buffer(), z_offset));
        set_param(encoder, 2, (weight.buffer(), weight_offset));
        set_param(encoder, 3, (out_storage.buffer(), 0usize));
        set_param(encoder, 4, dim as u32);
        set_param(encoder, 5, self.eps);

        encoder.use_resource(y.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(z.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(weight.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: 256,
            height: rows as u64,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);

        Ok((out_storage, out_shape))
    }
}

impl CustomOp3 for FusedConv1dStepOp<'_> {
    fn name(&self) -> &'static str {
        "linear-attention-fused-conv1d-metal"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("linear attention fused conv1d is only available on Metal")
    }

    fn metal_fwd(
        &self,
        state: &MetalStorage,
        state_l: &Layout,
        new_col: &MetalStorage,
        new_col_l: &Layout,
        weights: &MetalStorage,
        weights_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(state_l, "linear-attention-fused-conv1d state")?;
        ensure_contiguous(new_col_l, "linear-attention-fused-conv1d new_col")?;
        ensure_contiguous(weights_l, "linear-attention-fused-conv1d weights")?;
        if state.dtype() != DType::F32
            || new_col.dtype() != DType::F32
            || weights.dtype() != DType::F32
        {
            candle_core::bail!("linear-attention-fused-conv1d expects f32 inputs")
        }

        let state_dims = state_l.shape().dims();
        let new_col_dims = new_col_l.shape().dims();
        let weight_dims = weights_l.shape().dims();
        let [rows, buf_len]: [usize; 2] = state_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-conv1d expects state shape [rows, buf_len]".into(),
            )
        })?;
        let [new_rows]: [usize; 1] = new_col_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-conv1d expects new_col shape [rows]".into(),
            )
        })?;
        let [weight_rows, kernel]: [usize; 2] = weight_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "linear-attention-fused-conv1d expects weights shape [rows, buf_len + 1]".into(),
            )
        })?;
        if new_rows != rows || weight_rows != rows || kernel != buf_len + 1 {
            candle_core::bail!("linear-attention-fused-conv1d shape mismatch")
        }

        let out_shape = Shape::from((rows, buf_len + 1));
        let out_count = out_shape.elem_count();
        let device = state.device();
        let out = device.new_buffer(out_count, DType::F32, "linear-attention-fused-conv1d")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let state_offset = contiguous_offset_bytes(state_l, state.dtype())?;
        let new_col_offset = contiguous_offset_bytes(new_col_l, new_col.dtype())?;
        let weight_offset = contiguous_offset_bytes(weights_l, weights.dtype())?;
        set_param(encoder, 0, (state.buffer(), state_offset));
        set_param(encoder, 1, (new_col.buffer(), new_col_offset));
        set_param(encoder, 2, (weights.buffer(), weight_offset));
        set_param(encoder, 3, (out_storage.buffer(), 0usize));
        set_param(encoder, 4, buf_len as u32);

        encoder.use_resource(state.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(new_col.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(weights.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let block = self
            .pipeline
            .max_total_threads_per_threadgroup()
            .min(rows as u64)
            .max(1);
        let grid_dims = MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: block,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);

        Ok((out_storage, out_shape))
    }
}

fn ensure_contiguous(layout: &Layout, op: &'static str) -> candle_core::Result<()> {
    if layout.is_contiguous() {
        Ok(())
    } else {
        Err(candle_core::Error::RequiresContiguous { op })
    }
}

fn contiguous_offset_bytes(layout: &Layout, dtype: DType) -> candle_core::Result<usize> {
    let (start, _) = layout
        .contiguous_offsets()
        .ok_or(candle_core::Error::RequiresContiguous {
            op: "linear-attention-metal",
        })?;
    Ok(start * dtype.size_in_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_fused_ssm_matches_reference() {
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };

        let n_heads = 4usize;
        let khd = 8usize;
        let vhd = 8usize;
        let state = Tensor::randn(0.0f32, 1.0, (n_heads, khd, vhd), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let q = Tensor::randn(0.0f32, 1.0, (n_heads, khd), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let k = Tensor::randn(0.0f32, 1.0, (n_heads, khd), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let v = Tensor::randn(0.0f32, 1.0, (n_heads, vhd), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let decay = Tensor::rand(0.5f32, 0.99, (n_heads, 1), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let scale = Tensor::randn(0.0f32, 0.5, (n_heads, 1), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let qk = Tensor::stack(&[&q, &k], 1).unwrap().contiguous().unwrap();
        let vs = Tensor::cat(&[&v, &decay, &scale], 1)
            .unwrap()
            .contiguous()
            .unwrap();
        let fused = fused_ssm_step(&state, &qk, &vs).unwrap().unwrap();

        let decay_bc = decay.reshape((n_heads, 1, 1)).unwrap();
        let scale_bc = scale.reshape((n_heads, 1, 1)).unwrap();
        let next_state = (state.broadcast_mul(&decay_bc).unwrap()
            + k.unsqueeze(2)
                .unwrap()
                .broadcast_mul(&v.unsqueeze(1).unwrap())
                .unwrap()
                .broadcast_mul(&scale_bc)
                .unwrap())
        .unwrap();
        let y = next_state
            .transpose(1, 2)
            .unwrap()
            .matmul(&q.unsqueeze(2).unwrap())
            .unwrap()
            .squeeze(2)
            .unwrap();
        let expected = Tensor::cat(&[&next_state, &y.unsqueeze(1).unwrap()], 1).unwrap();

        let fused = fused
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        let expected = expected
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        for (expected_heads, fused_heads) in expected.iter().zip(fused.iter()) {
            for (expected_row, fused_row) in expected_heads.iter().zip(fused_heads.iter()) {
                for (&expected, &actual) in expected_row.iter().zip(fused_row.iter()) {
                    let diff = (expected - actual).abs();
                    assert!(
                        diff < 1e-4,
                        "fused ssm mismatch: expected {expected}, got {actual}, diff {diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_fused_conv_step_matches_reference() {
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };

        let rows = 32usize;
        let buf_len = 3usize;
        let state = Tensor::randn(0.0f32, 1.0, (rows, buf_len), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let new_col = Tensor::randn(0.0f32, 1.0, rows, &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let weights = Tensor::randn(0.0f32, 1.0, (rows, buf_len + 1), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let fused = fused_conv1d_step(&state, &new_col, &weights)
            .unwrap()
            .unwrap();

        let hist = state
            .broadcast_mul(&weights.narrow(1, 0, buf_len).unwrap())
            .unwrap()
            .sum(candle_core::D::Minus1)
            .unwrap();
        let cur = (&new_col
            * &weights
                .narrow(1, buf_len, 1)
                .unwrap()
                .reshape((rows,))
                .unwrap())
            .unwrap();
        let conv = (&hist + &cur).unwrap();
        let next_state = Tensor::cat(
            &[
                &state.narrow(1, 1, buf_len - 1).unwrap(),
                &new_col.reshape((rows, 1)).unwrap(),
            ],
            1,
        )
        .unwrap();
        let expected = Tensor::cat(&[&next_state, &conv.reshape((rows, 1)).unwrap()], 1).unwrap();

        let fused = fused
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let expected = expected
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        for (expected_row, fused_row) in expected.iter().zip(fused.iter()) {
            for (&expected, &actual) in expected_row.iter().zip(fused_row.iter()) {
                let diff = (expected - actual).abs();
                assert!(
                    diff < 1e-4,
                    "fused conv mismatch: expected {expected}, got {actual}, diff {diff}"
                );
            }
        }
    }

    #[test]
    fn test_fused_norm_gate_matches_reference() {
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };

        let rows = 6usize;
        let dim = 8usize;
        let eps = 1e-5f64;
        let y = Tensor::randn(0.0f32, 1.0, (rows, dim), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let z = Tensor::randn(0.0f32, 1.0, (rows, dim), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let weight = Tensor::randn(0.0f32, 1.0, dim, &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let fused = fused_norm_gate(&y, &z, &weight, eps).unwrap().unwrap();

        let variance = y
            .sqr()
            .unwrap()
            .mean_keepdim(candle_core::D::Minus1)
            .unwrap();
        let y_normed = y
            .broadcast_div(&(variance + eps).unwrap().sqrt().unwrap())
            .unwrap();
        let expected = y_normed
            .broadcast_mul(&weight)
            .unwrap()
            .broadcast_mul(&candle_nn::ops::silu(&z).unwrap())
            .unwrap();

        let fused = fused
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let expected = expected
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        for (expected_row, fused_row) in expected.iter().zip(fused.iter()) {
            for (&expected, &actual) in expected_row.iter().zip(fused_row.iter()) {
                let diff = (expected - actual).abs();
                assert!(
                    diff < 1e-4,
                    "fused norm-gate mismatch: expected {expected}, got {actual}, diff {diff}"
                );
            }
        }
    }
}
