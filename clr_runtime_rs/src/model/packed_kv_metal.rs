#![cfg(feature = "metal")]

use std::sync::Arc;

use anyhow::{Error, Result};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp3, DType, Layout, MetalDevice, MetalStorage, Shape, Tensor,
};
use candle_metal_kernels::utils::{get_block_dims, set_param, EncoderProvider};
use metal::{Buffer, CompileOptions, ComputePipelineState, MTLResourceUsage, MTLSize};

const PACKED_KV_METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void packed_kv_scores(
    device const float* q          [[buffer(0)]],
    device const uchar* codes      [[buffer(1)]],
    device const half* scales      [[buffer(2)]],
    device const float* codebook   [[buffer(3)]],
    device float* out              [[buffer(4)]],
    constant uint& n_rep           [[buffer(5)]],
    constant uint& seq_len         [[buffer(6)]],
    constant uint& head_dim        [[buffer(7)]],
    constant uint& n_kv            [[buffer(8)]],
    constant float& attn_scale     [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = n_rep * seq_len;
    const uint kv = gid / total;
    const uint rem = gid - kv * total;
    const uint rep = rem / seq_len;
    const uint seq = rem - rep * seq_len;

    const uint packed_d = head_dim / 2;
    const uint q_base = (kv * n_rep + rep) * head_dim;
    const uint code_base = (seq * n_kv + kv) * packed_d;
    float acc = 0.0f;
    for (uint i = 0; i < packed_d; ++i) {
        const uchar packed = codes[code_base + i];
        const uint c0 = packed & 0x0Fu;
        const uint c1 = (packed >> 4) & 0x0Fu;
        const uint d0 = i * 2;
        acc += q[q_base + d0] * codebook[c0];
        acc += q[q_base + d0 + 1] * codebook[c1];
    }
    out[gid] = acc * float(scales[seq * n_kv + kv]) * attn_scale;
}

kernel void packed_kv_values(
    device const float* probs      [[buffer(0)]],
    device const uchar* codes      [[buffer(1)]],
    device const half* scales      [[buffer(2)]],
    device const float* codebook   [[buffer(3)]],
    device float* out              [[buffer(4)]],
    constant uint& n_rep           [[buffer(5)]],
    constant uint& seq_len         [[buffer(6)]],
    constant uint& head_dim        [[buffer(7)]],
    constant uint& n_kv            [[buffer(8)]],
    constant float& sparse_v_thresh [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = n_rep * head_dim;
    const uint kv = gid / total;
    const uint rem = gid - kv * total;
    const uint rep = rem / head_dim;
    const uint dim = rem - rep * head_dim;

    const uint packed_d = head_dim / 2;
    const uint pair = dim / 2;
    const bool hi = (dim & 1u) != 0u;
    float acc = 0.0f;
    for (uint seq = 0; seq < seq_len; ++seq) {
        const float prob = probs[(kv * n_rep + rep) * seq_len + seq];
        if (sparse_v_thresh > 0.0f && prob <= sparse_v_thresh) {
            continue;
        }
        const uchar packed = codes[(seq * n_kv + kv) * packed_d + pair];
        const uint code = hi ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
        const float scale = float(scales[seq * n_kv + kv]);
        acc += prob * scale * codebook[code];
    }
    out[gid] = acc;
}

kernel void packed_kv_softmax_values(
    device const float* scores     [[buffer(0)]],
    device const uchar* codes      [[buffer(1)]],
    device const half* scales      [[buffer(2)]],
    device const float* codebook   [[buffer(3)]],
    device float* out              [[buffer(4)]],
    constant uint& n_rep           [[buffer(5)]],
    constant uint& seq_len         [[buffer(6)]],
    constant uint& head_dim        [[buffer(7)]],
    constant uint& n_kv            [[buffer(8)]],
    constant float& sparse_v_thresh [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = n_rep * head_dim;
    const uint kv = gid / total;
    const uint rem = gid - kv * total;
    const uint rep = rem / head_dim;
    const uint dim = rem - rep * head_dim;

    const uint packed_d = head_dim / 2;
    const uint pair = dim / 2;
    const bool hi = (dim & 1u) != 0u;
    const uint score_base = (kv * n_rep + rep) * seq_len;

    float max_score = -INFINITY;
    for (uint seq = 0; seq < seq_len; ++seq) {
        max_score = max(max_score, scores[score_base + seq]);
    }

    float denom = 0.0f;
    for (uint seq = 0; seq < seq_len; ++seq) {
        const float w = exp(scores[score_base + seq] - max_score);
        denom += w;
    }
    if (denom <= 0.0f) {
        out[gid] = 0.0f;
        return;
    }

    const float inv_denom = 1.0f / denom;
    float acc = 0.0f;
    for (uint seq = 0; seq < seq_len; ++seq) {
        const float prob = exp(scores[score_base + seq] - max_score) * inv_denom;
        if (sparse_v_thresh > 0.0f && prob <= sparse_v_thresh) {
            continue;
        }
        const uchar packed = codes[(seq * n_kv + kv) * packed_d + pair];
        const uint code = hi ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
        const float scale = float(scales[seq * n_kv + kv]);
        acc += prob * scale * codebook[code];
    }

    out[gid] = acc;
}

constant uint PACKED_KV_SINGLE_PASS_MAX_SEQ = 2048;
constant uint PACKED_SOFTMAX_THREADS = 256;

kernel void packed_row_softmax(
    device const float* scores     [[buffer(0)]],
    device float* out              [[buffer(1)]],
    constant uint& seq_len         [[buffer(2)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgp                      [[threadgroup_position_in_grid]]
) {
    const uint row = tgp.y;
    const uint row_base = row * seq_len;

    threadgroup float reduce[PACKED_SOFTMAX_THREADS];

    float local_max = -INFINITY;
    for (uint seq = tid; seq < seq_len; seq += PACKED_SOFTMAX_THREADS) {
        local_max = max(local_max, scores[row_base + seq]);
    }
    reduce[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = PACKED_SOFTMAX_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] = max(reduce[tid], reduce[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float row_max = reduce[0];

    float local_sum = 0.0f;
    for (uint seq = tid; seq < seq_len; seq += PACKED_SOFTMAX_THREADS) {
        local_sum += exp(scores[row_base + seq] - row_max);
    }
    reduce[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = PACKED_SOFTMAX_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_denom = reduce[0] > 0.0f ? 1.0f / reduce[0] : 0.0f;

    for (uint seq = tid; seq < seq_len; seq += PACKED_SOFTMAX_THREADS) {
        out[row_base + seq] = exp(scores[row_base + seq] - row_max) * inv_denom;
    }
}

kernel void packed_kv_decode(
    device const float* q              [[buffer(0)]],
    device const uchar* combined_codes [[buffer(1)]],
    device const half* combined_scales [[buffer(2)]],
    device const float* k_codebook     [[buffer(3)]],
    device const float* v_codebook     [[buffer(4)]],
    device float* out                  [[buffer(5)]],
    constant uint& n_rep               [[buffer(6)]],
    constant uint& n_kv                [[buffer(7)]],
    constant uint& seq_len             [[buffer(8)]],
    constant uint& head_dim            [[buffer(9)]],
    constant float& attn_scale         [[buffer(10)]],
    constant float& sparse_v_thresh    [[buffer(11)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint2 tgp                          [[threadgroup_position_in_grid]]
) {
    if (seq_len > PACKED_KV_SINGLE_PASS_MAX_SEQ) {
        return;
    }

    const uint head = tgp.y;
    const uint kv = head / n_rep;
    const uint rep = head - kv * n_rep;
    const uint packed_d = head_dim / 2;
    const uint q_base = head * head_dim;
    const uint k_code_plane = 0;
    const uint v_code_plane = 1;
    const uint k_scale_plane = 0;
    const uint v_scale_plane = 1;

    threadgroup float weights[PACKED_KV_SINGLE_PASS_MAX_SEQ];
    for (uint seq = tid; seq < seq_len; seq += 64) {
        const uint code_base = (((seq * 2 + k_code_plane) * n_kv) + kv) * packed_d;
        float score = 0.0f;
        for (uint i = 0; i < packed_d; ++i) {
            const uchar packed = combined_codes[code_base + i];
            const uint c0 = packed & 0x0Fu;
            const uint c1 = (packed >> 4) & 0x0Fu;
            const uint d0 = i * 2;
            score += q[q_base + d0] * k_codebook[c0];
            score += q[q_base + d0 + 1] * k_codebook[c1];
        }
        const uint scale_idx = ((seq * 2 + k_scale_plane) * n_kv) + kv;
        weights[seq] = score * float(combined_scales[scale_idx]) * attn_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float max_score = -INFINITY;
        for (uint seq = 0; seq < seq_len; ++seq) {
            max_score = max(max_score, weights[seq]);
        }
        float denom = 0.0f;
        for (uint seq = 0; seq < seq_len; ++seq) {
            const float w = exp(weights[seq] - max_score);
            weights[seq] = w;
            denom += w;
        }
        const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
        for (uint seq = 0; seq < seq_len; ++seq) {
            weights[seq] *= inv_denom;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dim = tid; dim < head_dim; dim += 64) {
        const uint pair = dim / 2;
        const bool hi = (dim & 1u) != 0u;
        float acc = 0.0f;
        for (uint seq = 0; seq < seq_len; ++seq) {
            const float prob = weights[seq];
            if (sparse_v_thresh > 0.0f && prob <= sparse_v_thresh) {
                continue;
            }
            const uint code_base = (((seq * 2 + v_code_plane) * n_kv) + kv) * packed_d + pair;
            const uchar packed = combined_codes[code_base];
            const uint code = hi ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
            const uint scale_idx = ((seq * 2 + v_scale_plane) * n_kv) + kv;
            acc += prob * float(combined_scales[scale_idx]) * v_codebook[code];
        }
        out[q_base + dim] = acc;
    }
}
"#;

pub struct PackedKvMetalKernels {
    score_pipeline: ComputePipelineState,
    softmax_pipeline: ComputePipelineState,
    value_pipeline: ComputePipelineState,
    softmax_value_pipeline: ComputePipelineState,
    decode_pipeline: ComputePipelineState,
    k_codebook: Arc<Buffer>,
    v_codebook: Arc<Buffer>,
}

impl PackedKvMetalKernels {
    pub fn new(device: &MetalDevice, k_codebook: &[f32], v_codebook: &[f32]) -> Result<Self> {
        let library = device
            .device()
            .new_library_with_source(PACKED_KV_METAL, &CompileOptions::new())
            .map_err(Error::msg)?;
        let score_fn = library
            .get_function("packed_kv_scores", None)
            .map_err(Error::msg)?;
        let softmax_fn = library
            .get_function("packed_row_softmax", None)
            .map_err(Error::msg)?;
        let value_fn = library
            .get_function("packed_kv_values", None)
            .map_err(Error::msg)?;
        let softmax_value_fn = library
            .get_function("packed_kv_softmax_values", None)
            .map_err(Error::msg)?;
        let decode_fn = library
            .get_function("packed_kv_decode", None)
            .map_err(Error::msg)?;
        let score_pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&score_fn)
            .map_err(Error::msg)?;
        let softmax_pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&softmax_fn)
            .map_err(Error::msg)?;
        let value_pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&value_fn)
            .map_err(Error::msg)?;
        let softmax_value_pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&softmax_value_fn)
            .map_err(Error::msg)?;
        let decode_pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&decode_fn)
            .map_err(Error::msg)?;
        Ok(Self {
            score_pipeline,
            softmax_pipeline,
            value_pipeline,
            softmax_value_pipeline,
            decode_pipeline,
            k_codebook: device.new_buffer_with_data(k_codebook)?,
            v_codebook: device.new_buffer_with_data(v_codebook)?,
        })
    }

    pub fn score(&self, q: &Tensor, k_codes: &Tensor, k_scales: &Tensor) -> Result<Tensor> {
        Ok(q.apply_op3_no_bwd(
            k_codes,
            k_scales,
            &PackedKScoreOp {
                pipeline: &self.score_pipeline,
                codebook: self.k_codebook.clone(),
            },
        )?)
    }

    pub fn apply_values(
        &self,
        probs: &Tensor,
        v_codes: &Tensor,
        v_scales: &Tensor,
    ) -> Result<Tensor> {
        Ok(probs.apply_op3_no_bwd(
            v_codes,
            v_scales,
            &PackedVApplyOp {
                pipeline: &self.value_pipeline,
                codebook: self.v_codebook.clone(),
                sparse_v_thresh: sparse_v_threshold(),
            },
        )?)
    }

    pub fn softmax_scores(&self, scores: &Tensor) -> Result<Tensor> {
        Ok(scores.apply_op1_no_bwd(&PackedRowSoftmaxOp {
            pipeline: &self.softmax_pipeline,
        })?)
    }

    pub fn softmax_apply_values(
        &self,
        scores: &Tensor,
        v_codes: &Tensor,
        v_scales: &Tensor,
    ) -> Result<Tensor> {
        Ok(scores.apply_op3_no_bwd(
            v_codes,
            v_scales,
            &PackedSoftmaxVApplyOp {
                pipeline: &self.softmax_value_pipeline,
                codebook: self.v_codebook.clone(),
                sparse_v_thresh: sparse_v_threshold(),
            },
        )?)
    }

    pub fn decode(
        &self,
        q: &Tensor,
        combined_codes: &Tensor,
        combined_scales: &Tensor,
    ) -> Result<Tensor> {
        Ok(q.apply_op3_no_bwd(
            combined_codes,
            combined_scales,
            &PackedKvDecodeOp {
                pipeline: &self.decode_pipeline,
                k_codebook: self.k_codebook.clone(),
                v_codebook: self.v_codebook.clone(),
                sparse_v_thresh: sparse_v_threshold(),
            },
        )?)
    }
}

struct PackedKScoreOp<'a> {
    pipeline: &'a ComputePipelineState,
    codebook: Arc<Buffer>,
}

struct PackedRowSoftmaxOp<'a> {
    pipeline: &'a ComputePipelineState,
}

impl CustomOp1 for PackedRowSoftmaxOp<'_> {
    fn name(&self) -> &'static str {
        "packed-row-softmax-metal"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("packed row softmax is only available on Metal")
    }

    fn metal_fwd(
        &self,
        scores: &MetalStorage,
        scores_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(scores_l, "packed-row-softmax scores")?;
        if scores.dtype() != DType::F32 {
            candle_core::bail!("packed-row-softmax expects scores=f32")
        }

        let score_dims = scores_l.shape().dims();
        let [n_kv, n_rep, seq_len]: [usize; 3] = score_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-row-softmax expects scores shape [n_kv, n_rep, seq]".into(),
            )
        })?;
        let rows = n_kv * n_rep;
        let out_shape = Shape::from((n_kv, n_rep, seq_len));
        let out_count = out_shape.elem_count();
        let device = scores.device();
        let out = device.new_buffer(out_count, DType::F32, "packed-row-softmax")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let scores_offset = contiguous_offset_bytes(scores_l, scores.dtype())?;
        set_param(encoder, 0, (scores.buffer(), scores_offset));
        set_param(encoder, 1, (out_storage.buffer(), 0usize));
        set_param(encoder, 2, seq_len as u32);

        encoder.use_resource(scores.buffer(), MTLResourceUsage::Read);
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

impl CustomOp3 for PackedKScoreOp<'_> {
    fn name(&self) -> &'static str {
        "packed-kv-scores-metal"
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
        candle_core::bail!("packed kv metal op is only available on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        codes: &MetalStorage,
        codes_l: &Layout,
        scales: &MetalStorage,
        scales_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(q_l, "packed-kv-scores q")?;
        ensure_contiguous(codes_l, "packed-kv-scores codes")?;
        ensure_contiguous(scales_l, "packed-kv-scores scales")?;
        if q.dtype() != DType::F32 || codes.dtype() != DType::U8 || scales.dtype() != DType::F16 {
            candle_core::bail!("packed-kv-scores expects q=f32, codes=u8, scales=f16")
        }

        let q_dims = q_l.shape().dims();
        let code_dims = codes_l.shape().dims();
        let scale_dims = scales_l.shape().dims();
        let [n_kv, n_rep, head_dim]: [usize; 3] = q_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-scores expects q shape [n_kv, n_rep, head_dim]".into(),
            )
        })?;
        let [seq_len, code_n_kv, packed_d]: [usize; 3] = code_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-scores expects codes shape [seq, n_kv, packed_d]".into(),
            )
        })?;
        let [scale_seq, scale_n_kv]: [usize; 2] = scale_dims.try_into().map_err(|_| {
            candle_core::Error::Msg("packed-kv-scores expects scales shape [seq, n_kv]".into())
        })?;
        if code_n_kv != n_kv
            || scale_n_kv != n_kv
            || scale_seq != seq_len
            || packed_d * 2 != head_dim
        {
            candle_core::bail!("packed-kv-scores shape mismatch")
        }

        let out_shape = Shape::from((n_kv, n_rep, seq_len));
        let out_count = out_shape.elem_count();
        let device = q.device();
        let out = device.new_buffer(out_count, DType::F32, "packed-kv-scores")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let q_offset = contiguous_offset_bytes(q_l, q.dtype())?;
        let codes_offset = contiguous_offset_bytes(codes_l, codes.dtype())?;
        let scales_offset = contiguous_offset_bytes(scales_l, scales.dtype())?;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        set_param(encoder, 0, (q.buffer(), q_offset));
        set_param(encoder, 1, (codes.buffer(), codes_offset));
        set_param(encoder, 2, (scales.buffer(), scales_offset));
        set_param(encoder, 3, &*self.codebook);
        set_param(encoder, 4, (out_storage.buffer(), 0usize));
        set_param(encoder, 5, n_rep as u32);
        set_param(encoder, 6, seq_len as u32);
        set_param(encoder, 7, head_dim as u32);
        set_param(encoder, 8, n_kv as u32);
        set_param(encoder, 9, attn_scale);

        encoder.use_resource(q.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(codes.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(scales.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(&*self.codebook, MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: out_count as u64,
            height: 1,
            depth: 1,
        };
        let block = self.pipeline.max_total_threads_per_threadgroup().min(256);
        let group_dims = get_block_dims(block, 1, 1);
        encoder.dispatch_threads(grid_dims, group_dims);

        Ok((out_storage, out_shape))
    }
}

struct PackedVApplyOp<'a> {
    pipeline: &'a ComputePipelineState,
    codebook: Arc<Buffer>,
    sparse_v_thresh: f32,
}

impl CustomOp3 for PackedVApplyOp<'_> {
    fn name(&self) -> &'static str {
        "packed-kv-values-metal"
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
        candle_core::bail!("packed kv metal op is only available on Metal")
    }

    fn metal_fwd(
        &self,
        probs: &MetalStorage,
        probs_l: &Layout,
        codes: &MetalStorage,
        codes_l: &Layout,
        scales: &MetalStorage,
        scales_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(probs_l, "packed-kv-values probs")?;
        ensure_contiguous(codes_l, "packed-kv-values codes")?;
        ensure_contiguous(scales_l, "packed-kv-values scales")?;
        if probs.dtype() != DType::F32 || codes.dtype() != DType::U8 || scales.dtype() != DType::F16
        {
            candle_core::bail!("packed-kv-values expects probs=f32, codes=u8, scales=f16")
        }

        let probs_dims = probs_l.shape().dims();
        let code_dims = codes_l.shape().dims();
        let scale_dims = scales_l.shape().dims();
        let [n_kv, n_rep, seq_len]: [usize; 3] = probs_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-values expects probs shape [n_kv, n_rep, seq]".into(),
            )
        })?;
        let [code_seq, code_n_kv, packed_d]: [usize; 3] = code_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-values expects codes shape [seq, n_kv, packed_d]".into(),
            )
        })?;
        let [scale_seq, scale_n_kv]: [usize; 2] = scale_dims.try_into().map_err(|_| {
            candle_core::Error::Msg("packed-kv-values expects scales shape [seq, n_kv]".into())
        })?;
        if code_n_kv != n_kv || code_seq != seq_len || scale_n_kv != n_kv || scale_seq != seq_len {
            candle_core::bail!("packed-kv-values shape mismatch")
        }
        let head_dim = packed_d * 2;

        let out_shape = Shape::from((n_kv, n_rep, head_dim));
        let out_count = out_shape.elem_count();
        let device = probs.device();
        let out = device.new_buffer(out_count, DType::F32, "packed-kv-values")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let probs_offset = contiguous_offset_bytes(probs_l, probs.dtype())?;
        let codes_offset = contiguous_offset_bytes(codes_l, codes.dtype())?;
        let scales_offset = contiguous_offset_bytes(scales_l, scales.dtype())?;
        set_param(encoder, 0, (probs.buffer(), probs_offset));
        set_param(encoder, 1, (codes.buffer(), codes_offset));
        set_param(encoder, 2, (scales.buffer(), scales_offset));
        set_param(encoder, 3, &*self.codebook);
        set_param(encoder, 4, (out_storage.buffer(), 0usize));
        set_param(encoder, 5, n_rep as u32);
        set_param(encoder, 6, seq_len as u32);
        set_param(encoder, 7, head_dim as u32);
        set_param(encoder, 8, n_kv as u32);
        set_param(encoder, 9, self.sparse_v_thresh);

        encoder.use_resource(probs.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(codes.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(scales.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(&*self.codebook, MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: out_count as u64,
            height: 1,
            depth: 1,
        };
        let block = self.pipeline.max_total_threads_per_threadgroup().min(256);
        let group_dims = get_block_dims(block, 1, 1);
        encoder.dispatch_threads(grid_dims, group_dims);

        Ok((out_storage, out_shape))
    }
}

struct PackedSoftmaxVApplyOp<'a> {
    pipeline: &'a ComputePipelineState,
    codebook: Arc<Buffer>,
    sparse_v_thresh: f32,
}

struct PackedKvDecodeOp<'a> {
    pipeline: &'a ComputePipelineState,
    k_codebook: Arc<Buffer>,
    v_codebook: Arc<Buffer>,
    sparse_v_thresh: f32,
}

impl CustomOp3 for PackedKvDecodeOp<'_> {
    fn name(&self) -> &'static str {
        "packed-kv-decode-metal"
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
        candle_core::bail!("packed kv metal op is only available on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        combined_codes: &MetalStorage,
        codes_l: &Layout,
        combined_scales: &MetalStorage,
        scales_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(q_l, "packed-kv-decode q")?;
        ensure_contiguous(codes_l, "packed-kv-decode codes")?;
        ensure_contiguous(scales_l, "packed-kv-decode scales")?;
        if q.dtype() != DType::F32
            || combined_codes.dtype() != DType::U8
            || combined_scales.dtype() != DType::F16
        {
            candle_core::bail!("packed-kv-decode expects q=f32, codes=u8, scales=f16")
        }

        let q_dims = q_l.shape().dims();
        let code_dims = codes_l.shape().dims();
        let scale_dims = scales_l.shape().dims();
        let [n_kv, n_rep, head_dim]: [usize; 3] = q_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-decode expects q shape [n_kv, n_rep, head_dim]".into(),
            )
        })?;
        let [seq_len, planes, code_n_kv, packed_d]: [usize; 4] =
            code_dims.try_into().map_err(|_| {
                candle_core::Error::Msg(
                    "packed-kv-decode expects codes shape [seq, 2, n_kv, packed_d]".into(),
                )
            })?;
        let [scale_seq, scale_planes, scale_n_kv]: [usize; 3] =
            scale_dims.try_into().map_err(|_| {
                candle_core::Error::Msg(
                    "packed-kv-decode expects scales shape [seq, 2, n_kv]".into(),
                )
            })?;
        if planes != 2
            || scale_planes != 2
            || code_n_kv != n_kv
            || scale_n_kv != n_kv
            || scale_seq != seq_len
            || packed_d * 2 != head_dim
        {
            candle_core::bail!("packed-kv-decode shape mismatch")
        }
        if seq_len > 2048 {
            candle_core::bail!("packed-kv-decode seq_len {} exceeds 2048", seq_len)
        }

        let out_shape = Shape::from((n_kv, n_rep, head_dim));
        let out_count = out_shape.elem_count();
        let device = q.device();
        let out = device.new_buffer(out_count, DType::F32, "packed-kv-decode")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let q_offset = contiguous_offset_bytes(q_l, q.dtype())?;
        let codes_offset = contiguous_offset_bytes(codes_l, combined_codes.dtype())?;
        let scales_offset = contiguous_offset_bytes(scales_l, combined_scales.dtype())?;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        set_param(encoder, 0, (q.buffer(), q_offset));
        set_param(encoder, 1, (combined_codes.buffer(), codes_offset));
        set_param(encoder, 2, (combined_scales.buffer(), scales_offset));
        set_param(encoder, 3, &*self.k_codebook);
        set_param(encoder, 4, &*self.v_codebook);
        set_param(encoder, 5, (out_storage.buffer(), 0usize));
        set_param(encoder, 6, n_rep as u32);
        set_param(encoder, 7, n_kv as u32);
        set_param(encoder, 8, seq_len as u32);
        set_param(encoder, 9, head_dim as u32);
        set_param(encoder, 10, attn_scale);
        set_param(encoder, 11, self.sparse_v_thresh);

        encoder.use_resource(q.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(combined_codes.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(combined_scales.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(&*self.k_codebook, MTLResourceUsage::Read);
        encoder.use_resource(&*self.v_codebook, MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: 64,
            height: (n_kv * n_rep) as u64,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);

        Ok((out_storage, out_shape))
    }
}

impl CustomOp3 for PackedSoftmaxVApplyOp<'_> {
    fn name(&self) -> &'static str {
        "packed-kv-softmax-values-metal"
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
        candle_core::bail!("packed kv metal op is only available on Metal")
    }

    fn metal_fwd(
        &self,
        scores: &MetalStorage,
        scores_l: &Layout,
        codes: &MetalStorage,
        codes_l: &Layout,
        scales: &MetalStorage,
        scales_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(scores_l, "packed-kv-softmax-values scores")?;
        ensure_contiguous(codes_l, "packed-kv-softmax-values codes")?;
        ensure_contiguous(scales_l, "packed-kv-softmax-values scales")?;
        if scores.dtype() != DType::F32
            || codes.dtype() != DType::U8
            || scales.dtype() != DType::F16
        {
            candle_core::bail!("packed-kv-softmax-values expects scores=f32, codes=u8, scales=f16")
        }

        let score_dims = scores_l.shape().dims();
        let code_dims = codes_l.shape().dims();
        let scale_dims = scales_l.shape().dims();
        let [n_kv, n_rep, seq_len]: [usize; 3] = score_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-softmax-values expects scores shape [n_kv, n_rep, seq]".into(),
            )
        })?;
        let [code_seq, code_n_kv, packed_d]: [usize; 3] = code_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-softmax-values expects codes shape [seq, n_kv, packed_d]".into(),
            )
        })?;
        let [scale_seq, scale_n_kv]: [usize; 2] = scale_dims.try_into().map_err(|_| {
            candle_core::Error::Msg(
                "packed-kv-softmax-values expects scales shape [seq, n_kv]".into(),
            )
        })?;
        if code_n_kv != n_kv || code_seq != seq_len || scale_n_kv != n_kv || scale_seq != seq_len {
            candle_core::bail!("packed-kv-softmax-values shape mismatch")
        }
        let head_dim = packed_d * 2;

        let out_shape = Shape::from((n_kv, n_rep, head_dim));
        let out_count = out_shape.elem_count();
        let device = scores.device();
        let out = device.new_buffer(out_count, DType::F32, "packed-kv-softmax-values")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);

        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(self.pipeline);

        let scores_offset = contiguous_offset_bytes(scores_l, scores.dtype())?;
        let codes_offset = contiguous_offset_bytes(codes_l, codes.dtype())?;
        let scales_offset = contiguous_offset_bytes(scales_l, scales.dtype())?;
        set_param(encoder, 0, (scores.buffer(), scores_offset));
        set_param(encoder, 1, (codes.buffer(), codes_offset));
        set_param(encoder, 2, (scales.buffer(), scales_offset));
        set_param(encoder, 3, &*self.codebook);
        set_param(encoder, 4, (out_storage.buffer(), 0usize));
        set_param(encoder, 5, n_rep as u32);
        set_param(encoder, 6, seq_len as u32);
        set_param(encoder, 7, head_dim as u32);
        set_param(encoder, 8, n_kv as u32);
        set_param(encoder, 9, self.sparse_v_thresh);

        encoder.use_resource(scores.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(codes.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(scales.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(&*self.codebook, MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: out_count as u64,
            height: 1,
            depth: 1,
        };
        let block = self.pipeline.max_total_threads_per_threadgroup().min(256);
        let group_dims = get_block_dims(block, 1, 1);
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
            op: "packed-kv-metal",
        })?;
    Ok(start * dtype.size_in_bytes())
}

fn sparse_v_threshold() -> f32 {
    std::env::var("CLR_KV_SPARSE_V_THRESH")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_single_pass_decode_matches_two_stage_path() {
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };

        let n_kv = 2usize;
        let n_rep = 2usize;
        let seq_len = 17usize;
        let head_dim = 8usize;
        let packed_d = head_dim / 2;

        let q = Tensor::from_vec(
            (0..(n_kv * n_rep * head_dim))
                .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
                .collect::<Vec<_>>(),
            (n_kv, n_rep, head_dim),
            &device,
        )
        .unwrap();

        let k_codes = Tensor::from_vec(
            (0..(seq_len * n_kv * packed_d))
                .map(|i| {
                    let lo = (i % 16) as u8;
                    let hi = ((i * 3 + 5) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect::<Vec<_>>(),
            (seq_len, n_kv, packed_d),
            &device,
        )
        .unwrap();
        let v_codes = Tensor::from_vec(
            (0..(seq_len * n_kv * packed_d))
                .map(|i| {
                    let lo = ((i * 5 + 1) % 16) as u8;
                    let hi = ((i * 7 + 3) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect::<Vec<_>>(),
            (seq_len, n_kv, packed_d),
            &device,
        )
        .unwrap();
        let k_scales = Tensor::from_vec(
            (0..(seq_len * n_kv))
                .map(|i| 0.25f32 + (i % 5) as f32 * 0.05)
                .collect::<Vec<_>>(),
            (seq_len, n_kv),
            &device,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let v_scales = Tensor::from_vec(
            (0..(seq_len * n_kv))
                .map(|i| 0.2f32 + (i % 7) as f32 * 0.04)
                .collect::<Vec<_>>(),
            (seq_len, n_kv),
            &device,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();

        let k_codebook: Vec<f32> = (0..16).map(|i| i as f32 * 0.125 - 1.0).collect();
        let v_codebook: Vec<f32> = (0..16).map(|i| i as f32 * 0.15 - 1.2).collect();
        let kernels =
            PackedKvMetalKernels::new(device.as_metal_device().unwrap(), &k_codebook, &v_codebook)
                .unwrap();

        let scores = kernels.score(&q, &k_codes, &k_scales).unwrap();
        let probs = candle_nn::ops::softmax_last_dim(&scores).unwrap();
        let two_stage = kernels.apply_values(&probs, &v_codes, &v_scales).unwrap();

        let combined_codes = Tensor::stack(&[&k_codes, &v_codes], 1).unwrap();
        let combined_scales = Tensor::stack(&[&k_scales, &v_scales], 1).unwrap();
        let single_pass = kernels
            .decode(&q, &combined_codes, &combined_scales)
            .unwrap();

        let two_stage = two_stage
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        let single_pass = single_pass
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        for (expected_heads, actual_heads) in two_stage.iter().zip(single_pass.iter()) {
            for (expected_row, actual_row) in expected_heads.iter().zip(actual_heads.iter()) {
                for (&expected, &actual) in expected_row.iter().zip(actual_row.iter()) {
                    let diff = (expected - actual).abs();
                    assert!(
                        diff < 1e-4,
                        "single-pass decode mismatch: expected {expected}, got {actual}, diff {diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_packed_row_softmax_matches_candle() {
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };

        let scores = Tensor::from_vec(
            (0..(2 * 3 * 17))
                .map(|i| ((i % 13) as f32 - 6.0) * 0.2)
                .collect::<Vec<_>>(),
            (2, 3, 17),
            &device,
        )
        .unwrap();
        let kernels =
            PackedKvMetalKernels::new(device.as_metal_device().unwrap(), &[0.0; 16], &[0.0; 16])
                .unwrap();

        let expected = candle_nn::ops::softmax_last_dim(&scores).unwrap();
        let actual = kernels.softmax_scores(&scores).unwrap();

        let expected = expected
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        let actual = actual
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        for (expected_heads, actual_heads) in expected.iter().zip(actual.iter()) {
            for (expected_row, actual_row) in expected_heads.iter().zip(actual_heads.iter()) {
                for (&expected, &actual) in expected_row.iter().zip(actual_row.iter()) {
                    let diff = (expected - actual).abs();
                    assert!(
                        diff < 1e-4,
                        "softmax mismatch: expected {expected}, got {actual}, diff {diff}"
                    );
                }
            }
        }
    }
}
