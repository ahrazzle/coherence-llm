#![cfg(feature = "metal")]

use std::fmt;
use std::sync::{Arc, OnceLock};

use anyhow::{Error, Result};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp1, DType, Device, Layout, MetalDevice, MetalStorage, Shape, Tensor,
};
use candle_metal_kernels::utils::{set_param, EncoderProvider};
use half::f16;
use metal::{Buffer, CompileOptions, ComputePipelineState, MTLResourceUsage, MTLSize};

const PACKED_I8_MATVEC_METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void clr_packed_i8_matvec_f16(
    device const char* weights      [[buffer(0)]],
    device const half* scales       [[buffer(1)]],
    device const half* x            [[buffer(2)]],
    device float* y                 [[buffer(3)]],
    constant uint& cols             [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    float acc = 0.0f;
    const uint row_base = row * cols;
    const uint cols4 = cols / 4;
    if ((cols & 3u) == 0u) {
        const device char4* weights4 = (const device char4*)(weights + row_base);
        const device half4* x4 = (const device half4*)x;
        for (uint col4 = lane; col4 < cols4; col4 += 32) {
            const char4 w = weights4[col4];
            const half4 xv = x4[col4];
            acc += dot(float4(w), float4(xv));
        }
    }
    for (uint col = cols4 * 4 + lane; col < cols; col += 32) {
        acc += float(weights[row_base + col]) * float(x[col]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc * float(scales[row]);
    }
}

kernel void clr_packed_i8_matvec_f32(
    device const char* weights      [[buffer(0)]],
    device const half* scales       [[buffer(1)]],
    device const float* x           [[buffer(2)]],
    device float* y                 [[buffer(3)]],
    constant uint& cols             [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    float acc = 0.0f;
    const uint row_base = row * cols;
    const uint cols4 = cols / 4;
    if ((cols & 3u) == 0u) {
        const device char4* weights4 = (const device char4*)(weights + row_base);
        const device float4* x4 = (const device float4*)x;
        for (uint col4 = lane; col4 < cols4; col4 += 32) {
            const char4 w = weights4[col4];
            const float4 xv = x4[col4];
            acc += dot(float4(w), xv);
        }
    }
    for (uint col = cols4 * 4 + lane; col < cols; col += 32) {
        acc += float(weights[row_base + col]) * x[col];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc * float(scales[row]);
    }
}

kernel void clr_packed_i8_abz_f16(
    device const char* a_weights    [[buffer(0)]],
    device const half* a_scales     [[buffer(1)]],
    device const char* b_weights    [[buffer(2)]],
    device const half* b_scales     [[buffer(3)]],
    device const char* z_weights    [[buffer(4)]],
    device const half* z_scales     [[buffer(5)]],
    device const half* x            [[buffer(6)]],
    device float* y                 [[buffer(7)]],
    constant uint& a_rows           [[buffer(8)]],
    constant uint& b_rows           [[buffer(9)]],
    constant uint& z_rows           [[buffer(10)]],
    constant uint& cols             [[buffer(11)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    const uint total_rows = a_rows + b_rows + z_rows;
    if (row >= total_rows) return;

    device const char* weights = nullptr;
    device const half* scales = nullptr;
    uint local_row = row;
    if (row < a_rows) {
        weights = a_weights;
        scales = a_scales;
    } else if (row < a_rows + b_rows) {
        weights = b_weights;
        scales = b_scales;
        local_row = row - a_rows;
    } else {
        weights = z_weights;
        scales = z_scales;
        local_row = row - a_rows - b_rows;
    }

    float acc = 0.0f;
    const uint row_base = local_row * cols;
    const uint cols4 = cols / 4;
    if ((cols & 3u) == 0u) {
        const device char4* weights4 = (const device char4*)(weights + row_base);
        const device half4* x4 = (const device half4*)x;
        for (uint col4 = lane; col4 < cols4; col4 += 32) {
            acc += dot(float4(weights4[col4]), float4(x4[col4]));
        }
    }
    for (uint col = cols4 * 4 + lane; col < cols; col += 32) {
        acc += float(weights[row_base + col]) * float(x[col]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc * float(scales[local_row]);
    }
}

kernel void clr_packed_i8_abz_f32(
    device const char* a_weights    [[buffer(0)]],
    device const half* a_scales     [[buffer(1)]],
    device const char* b_weights    [[buffer(2)]],
    device const half* b_scales     [[buffer(3)]],
    device const char* z_weights    [[buffer(4)]],
    device const half* z_scales     [[buffer(5)]],
    device const float* x           [[buffer(6)]],
    device float* y                 [[buffer(7)]],
    constant uint& a_rows           [[buffer(8)]],
    constant uint& b_rows           [[buffer(9)]],
    constant uint& z_rows           [[buffer(10)]],
    constant uint& cols             [[buffer(11)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    const uint total_rows = a_rows + b_rows + z_rows;
    if (row >= total_rows) return;

    device const char* weights = nullptr;
    device const half* scales = nullptr;
    uint local_row = row;
    if (row < a_rows) {
        weights = a_weights;
        scales = a_scales;
    } else if (row < a_rows + b_rows) {
        weights = b_weights;
        scales = b_scales;
        local_row = row - a_rows;
    } else {
        weights = z_weights;
        scales = z_scales;
        local_row = row - a_rows - b_rows;
    }

    float acc = 0.0f;
    const uint row_base = local_row * cols;
    const uint cols4 = cols / 4;
    if ((cols & 3u) == 0u) {
        const device char4* weights4 = (const device char4*)(weights + row_base);
        const device float4* x4 = (const device float4*)x;
        for (uint col4 = lane; col4 < cols4; col4 += 32) {
            acc += dot(float4(weights4[col4]), x4[col4]);
        }
    }
    for (uint col = cols4 * 4 + lane; col < cols; col += 32) {
        acc += float(weights[row_base + col]) * x[col];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc * float(scales[local_row]);
    }
}

kernel void clr_packed_i8_qkv_conv_f16(
    device const char* weights      [[buffer(0)]],
    device const half* scales       [[buffer(1)]],
    device const half* x            [[buffer(2)]],
    device const float* conv_state  [[buffer(3)]],
    device const float* conv_hist   [[buffer(4)]],
    device const float* conv_cur    [[buffer(5)]],
    device float* y                 [[buffer(6)]],
    constant uint& cols             [[buffer(7)]],
    constant uint& buf_len          [[buffer(8)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    float acc = 0.0f;
    const uint row_base = row * cols;
    const uint cols4 = cols / 4;
    if ((cols & 3u) == 0u) {
        const device char4* weights4 = (const device char4*)(weights + row_base);
        const device half4* x4 = (const device half4*)x;
        for (uint col4 = lane; col4 < cols4; col4 += 32) {
            acc += dot(float4(weights4[col4]), float4(x4[col4]));
        }
    }
    for (uint col = cols4 * 4 + lane; col < cols; col += 32) {
        acc += float(weights[row_base + col]) * float(x[col]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        const float qkv = acc * float(scales[row]);
        const uint state_base = row * buf_len;
        float conv = qkv * conv_cur[row];
        for (uint i = 0; i < buf_len; ++i) {
            conv += conv_state[state_base + i] * conv_hist[state_base + i];
        }
        const float conv_act = conv / (1.0f + exp(-conv));
        for (uint i = 0; i < buf_len; ++i) {
            y[row * (buf_len + 1) + i] = (i + 1 < buf_len) ? conv_state[state_base + i + 1] : qkv;
        }
        y[row * (buf_len + 1) + buf_len] = conv_act;
    }
}

kernel void clr_packed_i8_qkv_conv_f32(
    device const char* weights      [[buffer(0)]],
    device const half* scales       [[buffer(1)]],
    device const float* x           [[buffer(2)]],
    device const float* conv_state  [[buffer(3)]],
    device const float* conv_hist   [[buffer(4)]],
    device const float* conv_cur    [[buffer(5)]],
    device float* y                 [[buffer(6)]],
    constant uint& cols             [[buffer(7)]],
    constant uint& buf_len          [[buffer(8)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    float acc = 0.0f;
    const uint row_base = row * cols;
    const uint cols4 = cols / 4;
    if ((cols & 3u) == 0u) {
        const device char4* weights4 = (const device char4*)(weights + row_base);
        const device float4* x4 = (const device float4*)x;
        for (uint col4 = lane; col4 < cols4; col4 += 32) {
            acc += dot(float4(weights4[col4]), x4[col4]);
        }
    }
    for (uint col = cols4 * 4 + lane; col < cols; col += 32) {
        acc += float(weights[row_base + col]) * x[col];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        const float qkv = acc * float(scales[row]);
        const uint state_base = row * buf_len;
        float conv = qkv * conv_cur[row];
        for (uint i = 0; i < buf_len; ++i) {
            conv += conv_state[state_base + i] * conv_hist[state_base + i];
        }
        const float conv_act = conv / (1.0f + exp(-conv));
        for (uint i = 0; i < buf_len; ++i) {
            y[row * (buf_len + 1) + i] = (i + 1 < buf_len) ? conv_state[state_base + i + 1] : qkv;
        }
        y[row * (buf_len + 1) + buf_len] = conv_act;
    }
}
"#;

pub struct PackedI8MetalLinear {
    weights: Arc<Buffer>,
    scales: Arc<Buffer>,
    rows: usize,
    cols: usize,
}

pub struct PackedI8FusedAbzMetal {
    a: PackedI8MetalLinear,
    b: PackedI8MetalLinear,
    z: PackedI8MetalLinear,
}

impl Clone for PackedI8MetalLinear {
    fn clone(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            scales: self.scales.clone(),
            rows: self.rows,
            cols: self.cols,
        }
    }
}

impl fmt::Debug for PackedI8MetalLinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedI8MetalLinear")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl PackedI8MetalLinear {
    pub fn new(
        int8_bytes: &[u8],
        scale_bytes: &[u8],
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        let metal = match device.as_metal_device() {
            Ok(device) => device,
            Err(_) => return Ok(None),
        };
        if !use_packed_i8_matvec_metal() {
            return Ok(None);
        }
        if int8_bytes.len() != rows * cols {
            anyhow::bail!(
                "expected {} int8 bytes for {}x{} matrix, found {}",
                rows * cols,
                rows,
                cols,
                int8_bytes.len()
            );
        }
        let scales = decode_row_scales(scale_bytes, rows)?;
        Ok(Some(Self {
            weights: metal.new_buffer_with_data(int8_bytes)?,
            scales: metal.new_buffer_with_data(&scales)?,
            rows,
            cols,
        }))
    }

    pub fn try_forward(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let x = match x.dims2() {
            Ok((1, cols)) if cols == self.cols => x.reshape((self.cols,))?,
            _ => return Ok(None),
        };
        let x = if x.dtype() == DType::BF16 {
            x.to_dtype(DType::F16)?
        } else {
            x.clone()
        };
        let y = match x.dtype() {
            DType::F16 => x.apply_op1_no_bwd(&PackedI8MatVecOp {
                weights: self.weights.clone(),
                scales: self.scales.clone(),
                rows: self.rows,
                cols: self.cols,
                input_dtype: DType::F16,
            })?,
            DType::F32 => x.apply_op1_no_bwd(&PackedI8MatVecOp {
                weights: self.weights.clone(),
                scales: self.scales.clone(),
                rows: self.rows,
                cols: self.cols,
                input_dtype: DType::F32,
            })?,
            _ => return Ok(None),
        };
        Ok(Some(y.reshape((1, self.rows))?))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn try_forward_fused_conv(
        &self,
        x: &Tensor,
        conv_state: &Tensor,
        conv_hist: &Tensor,
        conv_cur: &Tensor,
    ) -> Result<Option<Tensor>> {
        if !use_fused_qkv_conv_metal() {
            return Ok(None);
        }
        let x = match x.dims2() {
            Ok((1, cols)) if cols == self.cols => x.reshape((self.cols,))?,
            _ => return Ok(None),
        };
        let x = if x.dtype() == DType::BF16 {
            x.to_dtype(DType::F16)?
        } else {
            x.clone()
        };
        let Ok((state_rows, buf_len)) = conv_state.dims2() else {
            return Ok(None);
        };
        if state_rows != self.rows {
            return Ok(None);
        }
        if conv_hist.dims2().ok() != Some((self.rows, buf_len)) {
            return Ok(None);
        }
        if conv_cur.dims1().ok() != Some(self.rows) {
            return Ok(None);
        }
        let y = match x.dtype() {
            DType::F16 => x.apply_op1_no_bwd(&PackedI8QkvConvOp {
                weights: self.weights.clone(),
                scales: self.scales.clone(),
                rows: self.rows,
                cols: self.cols,
                conv_state: conv_state.clone(),
                conv_hist: conv_hist.clone(),
                conv_cur: conv_cur.clone(),
                buf_len,
                input_dtype: DType::F16,
            })?,
            DType::F32 => x.apply_op1_no_bwd(&PackedI8QkvConvOp {
                weights: self.weights.clone(),
                scales: self.scales.clone(),
                rows: self.rows,
                cols: self.cols,
                conv_state: conv_state.clone(),
                conv_hist: conv_hist.clone(),
                conv_cur: conv_cur.clone(),
                buf_len,
                input_dtype: DType::F32,
            })?,
            _ => return Ok(None),
        };
        Ok(Some(y))
    }
}

impl PackedI8FusedAbzMetal {
    pub fn new(
        a: PackedI8MetalLinear,
        b: PackedI8MetalLinear,
        z: PackedI8MetalLinear,
    ) -> Option<Self> {
        if a.cols != b.cols || a.cols != z.cols {
            return None;
        }
        if !use_fused_abz_metal() {
            return None;
        }
        Some(Self { a, b, z })
    }

    pub fn try_forward(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let x = match x.dims2() {
            Ok((1, cols)) if cols == self.a.cols => x.reshape((self.a.cols,))?,
            _ => return Ok(None),
        };
        let x = if x.dtype() == DType::BF16 {
            x.to_dtype(DType::F16)?
        } else {
            x.clone()
        };
        let y = match x.dtype() {
            DType::F16 => x.apply_op1_no_bwd(&PackedI8AbzOp {
                a_weights: self.a.weights.clone(),
                a_scales: self.a.scales.clone(),
                a_rows: self.a.rows,
                b_weights: self.b.weights.clone(),
                b_scales: self.b.scales.clone(),
                b_rows: self.b.rows,
                z_weights: self.z.weights.clone(),
                z_scales: self.z.scales.clone(),
                z_rows: self.z.rows,
                cols: self.a.cols,
                input_dtype: DType::F16,
            })?,
            DType::F32 => x.apply_op1_no_bwd(&PackedI8AbzOp {
                a_weights: self.a.weights.clone(),
                a_scales: self.a.scales.clone(),
                a_rows: self.a.rows,
                b_weights: self.b.weights.clone(),
                b_scales: self.b.scales.clone(),
                b_rows: self.b.rows,
                z_weights: self.z.weights.clone(),
                z_scales: self.z.scales.clone(),
                z_rows: self.z.rows,
                cols: self.a.cols,
                input_dtype: DType::F32,
            })?,
            _ => return Ok(None),
        };
        Ok(Some(
            y.reshape((1, self.a.rows + self.b.rows + self.z.rows))?,
        ))
    }
}

struct PackedI8MatvecKernels {
    f16_pipeline: ComputePipelineState,
    f32_pipeline: ComputePipelineState,
    abz_f16_pipeline: ComputePipelineState,
    abz_f32_pipeline: ComputePipelineState,
    qkv_conv_f16_pipeline: ComputePipelineState,
    qkv_conv_f32_pipeline: ComputePipelineState,
}

impl PackedI8MatvecKernels {
    fn new(device: &MetalDevice) -> Result<Self> {
        let library = device
            .device()
            .new_library_with_source(PACKED_I8_MATVEC_METAL, &CompileOptions::new())
            .map_err(Error::msg)?;
        let f16_fn = library
            .get_function("clr_packed_i8_matvec_f16", None)
            .map_err(Error::msg)?;
        let f32_fn = library
            .get_function("clr_packed_i8_matvec_f32", None)
            .map_err(Error::msg)?;
        let abz_f16_fn = library
            .get_function("clr_packed_i8_abz_f16", None)
            .map_err(Error::msg)?;
        let abz_f32_fn = library
            .get_function("clr_packed_i8_abz_f32", None)
            .map_err(Error::msg)?;
        let qkv_conv_f16_fn = library
            .get_function("clr_packed_i8_qkv_conv_f16", None)
            .map_err(Error::msg)?;
        let qkv_conv_f32_fn = library
            .get_function("clr_packed_i8_qkv_conv_f32", None)
            .map_err(Error::msg)?;
        Ok(Self {
            f16_pipeline: device
                .device()
                .new_compute_pipeline_state_with_function(&f16_fn)
                .map_err(Error::msg)?,
            f32_pipeline: device
                .device()
                .new_compute_pipeline_state_with_function(&f32_fn)
                .map_err(Error::msg)?,
            abz_f16_pipeline: device
                .device()
                .new_compute_pipeline_state_with_function(&abz_f16_fn)
                .map_err(Error::msg)?,
            abz_f32_pipeline: device
                .device()
                .new_compute_pipeline_state_with_function(&abz_f32_fn)
                .map_err(Error::msg)?,
            qkv_conv_f16_pipeline: device
                .device()
                .new_compute_pipeline_state_with_function(&qkv_conv_f16_fn)
                .map_err(Error::msg)?,
            qkv_conv_f32_pipeline: device
                .device()
                .new_compute_pipeline_state_with_function(&qkv_conv_f32_fn)
                .map_err(Error::msg)?,
        })
    }
}

fn kernels(device: &MetalDevice) -> Result<&'static PackedI8MatvecKernels> {
    static KERNELS: OnceLock<PackedI8MatvecKernels> = OnceLock::new();
    if let Some(kernels) = KERNELS.get() {
        return Ok(kernels);
    }
    let compiled = PackedI8MatvecKernels::new(device)?;
    let _ = KERNELS.set(compiled);
    Ok(KERNELS
        .get()
        .expect("packed i8 matvec metal kernels initialized"))
}

struct PackedI8MatVecOp {
    weights: Arc<Buffer>,
    scales: Arc<Buffer>,
    rows: usize,
    cols: usize,
    input_dtype: DType,
}

struct PackedI8AbzOp {
    a_weights: Arc<Buffer>,
    a_scales: Arc<Buffer>,
    a_rows: usize,
    b_weights: Arc<Buffer>,
    b_scales: Arc<Buffer>,
    b_rows: usize,
    z_weights: Arc<Buffer>,
    z_scales: Arc<Buffer>,
    z_rows: usize,
    cols: usize,
    input_dtype: DType,
}

struct PackedI8QkvConvOp {
    weights: Arc<Buffer>,
    scales: Arc<Buffer>,
    rows: usize,
    cols: usize,
    conv_state: Tensor,
    conv_hist: Tensor,
    conv_cur: Tensor,
    buf_len: usize,
    input_dtype: DType,
}

impl CustomOp1 for PackedI8MatVecOp {
    fn name(&self) -> &'static str {
        "clr-packed-i8-matvec-metal"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("clr packed i8 matvec is only available on Metal")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(x_l, "clr-packed-i8-matvec x")?;
        if x.dtype() != self.input_dtype {
            candle_core::bail!(
                "clr-packed-i8-matvec expected input {:?}, got {:?}",
                self.input_dtype,
                x.dtype()
            )
        }
        let [cols]: [usize; 1] = x_l.shape().dims().try_into().map_err(|_| {
            candle_core::Error::Msg("clr-packed-i8-matvec expects x shape [cols]".into())
        })?;
        if cols != self.cols {
            candle_core::bail!(
                "clr-packed-i8-matvec expected {} cols, got {}",
                self.cols,
                cols
            )
        }

        let out_shape = Shape::from(self.rows);
        let out_count = self.rows;
        let device = x.device();
        let out = device.new_buffer(out_count, DType::F32, "clr-packed-i8-matvec")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);
        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();

        let kernels = kernels(device).map_err(candle_core::Error::wrap)?;
        let pipeline = match self.input_dtype {
            DType::F16 => &kernels.f16_pipeline,
            DType::F32 => &kernels.f32_pipeline,
            _ => candle_core::bail!("unsupported dtype for clr-packed-i8-matvec"),
        };
        encoder.set_compute_pipeline_state(pipeline);

        let x_offset = contiguous_offset_bytes(x_l, x.dtype())?;
        set_param(encoder, 0, &*self.weights);
        set_param(encoder, 1, &*self.scales);
        set_param(encoder, 2, (x.buffer(), x_offset));
        set_param(encoder, 3, (out_storage.buffer(), 0usize));
        set_param(encoder, 4, self.cols as u32);

        encoder.use_resource(&*self.weights, MTLResourceUsage::Read);
        encoder.use_resource(&*self.scales, MTLResourceUsage::Read);
        encoder.use_resource(x.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: 32,
            height: self.rows as u64,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);
        Ok((out_storage, out_shape))
    }
}

impl CustomOp1 for PackedI8AbzOp {
    fn name(&self) -> &'static str {
        "clr-packed-i8-abz-metal"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("clr packed i8 abz is only available on Metal")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(x_l, "clr-packed-i8-abz x")?;
        if x.dtype() != self.input_dtype {
            candle_core::bail!(
                "clr-packed-i8-abz expected input {:?}, got {:?}",
                self.input_dtype,
                x.dtype()
            )
        }
        let [cols]: [usize; 1] = x_l.shape().dims().try_into().map_err(|_| {
            candle_core::Error::Msg("clr-packed-i8-abz expects x shape [cols]".into())
        })?;
        if cols != self.cols {
            candle_core::bail!(
                "clr-packed-i8-abz expected {} cols, got {}",
                self.cols,
                cols
            )
        }

        let total_rows = self.a_rows + self.b_rows + self.z_rows;
        let out_shape = Shape::from(total_rows);
        let device = x.device();
        let out = device.new_buffer(total_rows, DType::F32, "clr-packed-i8-abz")?;
        let out_storage = MetalStorage::new(out, device.clone(), total_rows, DType::F32);
        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();

        let kernels = kernels(device).map_err(candle_core::Error::wrap)?;
        let pipeline = match self.input_dtype {
            DType::F16 => &kernels.abz_f16_pipeline,
            DType::F32 => &kernels.abz_f32_pipeline,
            _ => candle_core::bail!("unsupported dtype for clr-packed-i8-abz"),
        };
        encoder.set_compute_pipeline_state(pipeline);

        let x_offset = contiguous_offset_bytes(x_l, x.dtype())?;
        set_param(encoder, 0, &*self.a_weights);
        set_param(encoder, 1, &*self.a_scales);
        set_param(encoder, 2, &*self.b_weights);
        set_param(encoder, 3, &*self.b_scales);
        set_param(encoder, 4, &*self.z_weights);
        set_param(encoder, 5, &*self.z_scales);
        set_param(encoder, 6, (x.buffer(), x_offset));
        set_param(encoder, 7, (out_storage.buffer(), 0usize));
        set_param(encoder, 8, self.a_rows as u32);
        set_param(encoder, 9, self.b_rows as u32);
        set_param(encoder, 10, self.z_rows as u32);
        set_param(encoder, 11, self.cols as u32);

        encoder.use_resource(&*self.a_weights, MTLResourceUsage::Read);
        encoder.use_resource(&*self.a_scales, MTLResourceUsage::Read);
        encoder.use_resource(&*self.b_weights, MTLResourceUsage::Read);
        encoder.use_resource(&*self.b_scales, MTLResourceUsage::Read);
        encoder.use_resource(&*self.z_weights, MTLResourceUsage::Read);
        encoder.use_resource(&*self.z_scales, MTLResourceUsage::Read);
        encoder.use_resource(x.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: 32,
            height: total_rows as u64,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);
        Ok((out_storage, out_shape))
    }
}

impl CustomOp1 for PackedI8QkvConvOp {
    fn name(&self) -> &'static str {
        "clr-packed-i8-qkv-conv-metal"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("clr packed i8 qkv+conv is only available on Metal")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        ensure_contiguous(x_l, "clr-packed-i8-qkv-conv x")?;
        if x.dtype() != self.input_dtype {
            candle_core::bail!(
                "clr-packed-i8-qkv-conv expected input {:?}, got {:?}",
                self.input_dtype,
                x.dtype()
            )
        }
        let [cols]: [usize; 1] = x_l.shape().dims().try_into().map_err(|_| {
            candle_core::Error::Msg("clr-packed-i8-qkv-conv expects x shape [cols]".into())
        })?;
        if cols != self.cols {
            candle_core::bail!(
                "clr-packed-i8-qkv-conv expected {} cols, got {}",
                self.cols,
                cols
            )
        }

        let (conv_state_s, conv_state_l) = self.conv_state.storage_and_layout();
        let (conv_hist_s, conv_hist_l) = self.conv_hist.storage_and_layout();
        let (conv_cur_s, conv_cur_l) = self.conv_cur.storage_and_layout();
        let conv_state = match &*conv_state_s {
            candle_core::Storage::Metal(storage) => storage,
            _ => candle_core::bail!("clr-packed-i8-qkv-conv requires Metal conv tensors"),
        };
        let conv_hist = match &*conv_hist_s {
            candle_core::Storage::Metal(storage) => storage,
            _ => candle_core::bail!("clr-packed-i8-qkv-conv requires Metal conv tensors"),
        };
        let conv_cur = match &*conv_cur_s {
            candle_core::Storage::Metal(storage) => storage,
            _ => candle_core::bail!("clr-packed-i8-qkv-conv requires Metal conv tensors"),
        };
        ensure_contiguous(&conv_state_l, "clr-packed-i8-qkv-conv conv_state")?;
        ensure_contiguous(&conv_hist_l, "clr-packed-i8-qkv-conv conv_hist")?;
        ensure_contiguous(&conv_cur_l, "clr-packed-i8-qkv-conv conv_cur")?;

        let out_shape = Shape::from((self.rows, self.buf_len + 1));
        let out_count = self.rows * (self.buf_len + 1);
        let device = x.device();
        let out = device.new_buffer(out_count, DType::F32, "clr-packed-i8-qkv-conv")?;
        let out_storage = MetalStorage::new(out, device.clone(), out_count, DType::F32);
        let command_buffer = device.command_buffer()?;
        let command_buffer_ref = &command_buffer;
        let encoder = command_buffer_ref.encoder();
        let encoder = encoder.as_ref();

        let kernels = kernels(device).map_err(candle_core::Error::wrap)?;
        let pipeline = match self.input_dtype {
            DType::F16 => &kernels.qkv_conv_f16_pipeline,
            DType::F32 => &kernels.qkv_conv_f32_pipeline,
            _ => candle_core::bail!("unsupported dtype for clr-packed-i8-qkv-conv"),
        };
        encoder.set_compute_pipeline_state(pipeline);

        let x_offset = contiguous_offset_bytes(x_l, x.dtype())?;
        let conv_state_offset = contiguous_offset_bytes(&conv_state_l, DType::F32)?;
        let conv_hist_offset = contiguous_offset_bytes(&conv_hist_l, DType::F32)?;
        let conv_cur_offset = contiguous_offset_bytes(&conv_cur_l, DType::F32)?;
        set_param(encoder, 0, &*self.weights);
        set_param(encoder, 1, &*self.scales);
        set_param(encoder, 2, (x.buffer(), x_offset));
        set_param(encoder, 3, (conv_state.buffer(), conv_state_offset));
        set_param(encoder, 4, (conv_hist.buffer(), conv_hist_offset));
        set_param(encoder, 5, (conv_cur.buffer(), conv_cur_offset));
        set_param(encoder, 6, (out_storage.buffer(), 0usize));
        set_param(encoder, 7, self.cols as u32);
        set_param(encoder, 8, self.buf_len as u32);

        encoder.use_resource(&*self.weights, MTLResourceUsage::Read);
        encoder.use_resource(&*self.scales, MTLResourceUsage::Read);
        encoder.use_resource(x.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(conv_state.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(conv_hist.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(conv_cur.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(out_storage.buffer(), MTLResourceUsage::Write);

        let grid_dims = MTLSize {
            width: 32,
            height: self.rows as u64,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid_dims, group_dims);
        Ok((out_storage, out_shape))
    }
}

fn decode_row_scales(scale_bytes: &[u8], rows: usize) -> Result<Vec<f16>> {
    anyhow::ensure!(
        scale_bytes.len() == rows * 2,
        "expected {} scale bytes, found {}",
        rows * 2,
        scale_bytes.len()
    );
    Ok(scale_bytes
        .chunks_exact(2)
        .map(|chunk| f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])))
        .collect())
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
            op: "clr-packed-i8-matvec",
        })?;
    Ok(start * dtype.size_in_bytes())
}

fn use_packed_i8_matvec_metal() -> bool {
    std::env::var("CLR_PACKED_I8_MATVEC_METAL")
        .map(|value| value != "0")
        .unwrap_or(true)
}

fn use_fused_abz_metal() -> bool {
    std::env::var("CLR_FUSED_ABZ_METAL")
        .map(|value| value != "0")
        .unwrap_or(true)
}

fn use_fused_qkv_conv_metal() -> bool {
    std::env::var("CLR_QKV_CONV_METAL")
        .map(|value| value != "0")
        .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::D;

    #[test]
    fn test_packed_i8_matvec_matches_dense() {
        unsafe {
            std::env::set_var("CLR_PACKED_I8_MATVEC_METAL", "1");
        }
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };
        let rows = 8usize;
        let cols = 64usize;
        let int8: Vec<u8> = (0..rows * cols)
            .map(|i| (((i as i32 * 7) % 19) - 9) as i8 as u8)
            .collect();
        let mut scale_bytes = Vec::with_capacity(rows * 2);
        for row in 0..rows {
            let scale = f16::from_f32(0.03125 * (row as f32 + 1.0));
            scale_bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
        let packed = PackedI8MetalLinear::new(&int8, &scale_bytes, rows, cols, &device)
            .unwrap()
            .unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, cols), &device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let y_native = packed
            .try_forward(&x)
            .unwrap()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let scales = decode_row_scales(&scale_bytes, rows).unwrap();
        let mut dense_weights = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            let scale = scales[row].to_f32();
            for col in 0..cols {
                dense_weights.push((int8[row * cols + col] as i8 as f32) * scale);
            }
        }
        let weight = Tensor::from_vec(dense_weights, (rows, cols), &device).unwrap();
        let y_dense = weight
            .matmul(&x.to_dtype(DType::F32).unwrap().reshape((cols, 1)).unwrap())
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let diff = (&y_native - &y_dense)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-2, "packed i8 native mismatch: {}", diff);
    }

    #[test]
    fn test_packed_i8_fused_abz_matches_dense() {
        unsafe {
            std::env::set_var("CLR_PACKED_I8_MATVEC_METAL", "1");
            std::env::set_var("CLR_FUSED_ABZ_METAL", "1");
        }
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };
        let cols = 64usize;
        let make = |rows: usize, mul: i32| {
            let int8: Vec<u8> = (0..rows * cols)
                .map(|i| (((i as i32 * mul) % 19) - 9) as i8 as u8)
                .collect();
            let mut scale_bytes = Vec::with_capacity(rows * 2);
            for row in 0..rows {
                let scale = f16::from_f32(0.015625 * (row as f32 + 1.0));
                scale_bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
            }
            (int8, scale_bytes)
        };
        let (a_i8, a_s) = make(8, 3);
        let (b_i8, b_s) = make(8, 5);
        let (z_i8, z_s) = make(16, 7);
        let a = PackedI8MetalLinear::new(&a_i8, &a_s, 8, cols, &device)
            .unwrap()
            .unwrap();
        let b = PackedI8MetalLinear::new(&b_i8, &b_s, 8, cols, &device)
            .unwrap()
            .unwrap();
        let z = PackedI8MetalLinear::new(&z_i8, &z_s, 16, cols, &device)
            .unwrap()
            .unwrap();
        let fused = PackedI8FusedAbzMetal::new(a.clone(), b.clone(), z.clone()).unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, cols), &device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let y_fused = fused
            .try_forward(&x)
            .unwrap()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let y_sep = Tensor::cat(
            &[
                &a.try_forward(&x).unwrap().unwrap(),
                &b.try_forward(&x).unwrap().unwrap(),
                &z.try_forward(&x).unwrap().unwrap(),
            ],
            1,
        )
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
        let diff = (&y_fused - &y_sep)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-3, "packed i8 fused abz mismatch: {}", diff);
    }

    #[test]
    fn test_packed_i8_qkv_conv_matches_separate() {
        unsafe {
            std::env::set_var("CLR_PACKED_I8_MATVEC_METAL", "1");
            std::env::set_var("CLR_QKV_CONV_METAL", "1");
        }
        let device = match Device::new_metal(0) {
            Ok(device) => device,
            Err(_) => return,
        };
        let rows = 32usize;
        let cols = 64usize;
        let buf_len = 3usize;
        let int8: Vec<u8> = (0..rows * cols)
            .map(|i| (((i as i32 * 11) % 23) - 11) as i8 as u8)
            .collect();
        let mut scale_bytes = Vec::with_capacity(rows * 2);
        for row in 0..rows {
            let scale = f16::from_f32(0.015625 * (row as f32 + 1.0));
            scale_bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
        let packed = PackedI8MetalLinear::new(&int8, &scale_bytes, rows, cols, &device)
            .unwrap()
            .unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, cols), &device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let conv_state = Tensor::randn(0.0f32, 1.0, (rows, buf_len), &device).unwrap();
        let conv_hist = Tensor::randn(0.0f32, 1.0, (rows, buf_len), &device).unwrap();
        let conv_cur = Tensor::randn(0.0f32, 1.0, (rows,), &device).unwrap();

        let fused = packed
            .try_forward_fused_conv(&x, &conv_state, &conv_hist, &conv_cur)
            .unwrap()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let qkv = packed
            .try_forward(&x)
            .unwrap()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((rows,))
            .unwrap();
        let hist = conv_state
            .broadcast_mul(&conv_hist)
            .unwrap()
            .sum(D::Minus1)
            .unwrap();
        let cur = (&qkv * &conv_cur).unwrap();
        let conv = candle_nn::ops::silu(&(&hist + &cur).unwrap())
            .unwrap()
            .reshape((rows, 1))
            .unwrap();
        let next_state = Tensor::cat(
            &[
                &conv_state.narrow(1, 1, buf_len - 1).unwrap(),
                &qkv.reshape((rows, 1)).unwrap(),
            ],
            1,
        )
        .unwrap();
        let separate = Tensor::cat(&[&next_state, &conv], 1)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let diff = (&fused - &separate)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-3, "packed i8 fused qkv+conv mismatch: {}", diff);
    }
}
