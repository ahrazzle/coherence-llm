#[cfg(feature = "metal")]
use super::packed_i8_metal::PackedI8MetalLinear;
use anyhow::Result;
use candle_core::quantized::{self, GgmlDType, GgmlType, QMatMul, QStorage, QTensor};
use candle_core::{Device, Module, Tensor};
use half::f16;

const QK4_0: usize = 32;
const QK8_0: usize = 32;

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
struct ClrBlockQ4_0 {
    d: f16,
    qs: [u8; QK4_0 / 2],
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
struct ClrBlockQ8_0 {
    d: f16,
    qs: [i8; QK8_0],
}

impl GgmlType for ClrBlockQ8_0 {
    const DTYPE: GgmlDType = GgmlDType::Q8_0;
    const BLCK_SIZE: usize = QK8_0;
    type VecDotType = ClrBlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) -> candle_core::Result<()> {
        let k = ys.len();
        if k % QK8_0 != 0 {
            candle_core::bail!("dequantize_row_q8_0: {k} is not divisible by {QK8_0}");
        }
        let nb = k / QK8_0;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for j in 0..QK8_0 {
                ys[i * QK8_0 + j] = xs[i].qs[j] as f32 * d;
            }
        }
        Ok(())
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) -> candle_core::Result<()> {
        let k = xs.len();
        if k % Self::BLCK_SIZE != 0 {
            candle_core::bail!("{k} is not divisible by {}", Self::BLCK_SIZE);
        }
        let nb = k / Self::BLCK_SIZE;
        if ys.len() != nb {
            candle_core::bail!(
                "size mismatch {} {} {}",
                xs.len(),
                ys.len(),
                Self::BLCK_SIZE
            );
        }
        for (i, ys) in ys.iter_mut().enumerate() {
            let mut amax = 0f32;
            let xs = &xs[i * Self::BLCK_SIZE..(i + 1) * Self::BLCK_SIZE];
            for &x in xs {
                amax = amax.max(x.abs());
            }
            let d = amax / 127f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            for (y, &x) in ys.qs.iter_mut().zip(xs.iter()) {
                *y = f32::round(x * id) as i8;
            }
        }
        Ok(())
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> candle_core::Result<f32> {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> candle_core::Result<f32> {
        if n % QK8_0 != 0 {
            candle_core::bail!("vec_dot_q8_0_q8_0: {n} is not divisible by {QK8_0}");
        }
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let sum_i = xs
                .qs
                .iter()
                .zip(ys.qs.iter())
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum::<i32>();
            sumf += sum_i as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d);
        }
        Ok(sumf)
    }
}

impl GgmlType for ClrBlockQ4_0 {
    const DTYPE: GgmlDType = GgmlDType::Q4_0;
    const BLCK_SIZE: usize = QK4_0;
    type VecDotType = ClrBlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) -> candle_core::Result<()> {
        let k = ys.len();
        if k % QK4_0 != 0 {
            candle_core::bail!("dequantize_row_q4_0: {k} is not divisible by {QK4_0}");
        }
        let nb = k / QK4_0;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for j in 0..(QK4_0 / 2) {
                let x0 = xs[i].qs[j] & 0x0F;
                let x1 = xs[i].qs[j] >> 4;
                ys[i * QK4_0 + j] = (x0 as i32 - 8) as f32 * d;
                ys[i * QK4_0 + j + QK4_0 / 2] = (x1 as i32 - 8) as f32 * d;
            }
        }
        Ok(())
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) -> candle_core::Result<()> {
        let qk = Self::BLCK_SIZE;
        if ys.len() * qk != xs.len() {
            candle_core::bail!("size mismatch {} {} {}", xs.len(), ys.len(), qk);
        }
        for (i, ys) in ys.iter_mut().enumerate() {
            let mut max = 0f32;
            let mut amax = 0f32;
            let xs = &xs[i * qk..(i + 1) * qk];
            for &x in xs {
                if amax < x.abs() {
                    amax = x.abs();
                    max = x;
                }
            }
            let d = max / -8.0;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            for (j, q) in ys.qs.iter_mut().enumerate() {
                let x0 = xs[j] * id;
                let x1 = xs[qk / 2 + j] * id;
                let xi0 = u8::min(15, (x0 + 8.5) as u8);
                let xi1 = u8::min(15, (x1 + 8.5) as u8);
                *q = xi0 | (xi1 << 4);
            }
        }
        Ok(())
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> candle_core::Result<f32> {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> candle_core::Result<f32> {
        if n % QK8_0 != 0 {
            candle_core::bail!("vec_dot_q4_0_q8_0: {n} is not divisible by {QK8_0}");
        }
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let mut sum_i = 0;
            for j in 0..QK8_0 / 2 {
                let v0 = (xs.qs[j] & 0x0F) as i32 - 8;
                let v1 = (xs.qs[j] >> 4) as i32 - 8;
                sum_i += v0 * ys.qs[j] as i32 + v1 * ys.qs[j + QK8_0 / 2] as i32;
            }
            sumf += sum_i as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d);
        }
        Ok(sumf)
    }
}

/// Runtime linear layer that can execute either as a dense `Linear` or a
/// quantized `QMatMul`, depending on weight shape and runtime policy.
#[derive(Debug, Clone)]
pub enum RuntimeLinear {
    Dense(candle_nn::Linear),
    Quantized {
        weight: QMatMul,
        bias: Option<Tensor>,
    },
    NativeI8 {
        native_i8: NativeI8Linear,
        bias: Option<Tensor>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct NativeI8Linear {
    #[cfg(feature = "metal")]
    metal: Option<PackedI8MetalLinear>,
}

impl RuntimeLinear {
    /// Build a runtime linear from weights, quantizing large 2D matrices when possible.
    pub fn from_weights(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        if Self::should_quantize(&weight) {
            let dtype = Self::quant_dtype();
            if let Ok(qweight) = QTensor::quantize(&weight, dtype) {
                if let Ok(weight) = QMatMul::from_qtensor(qweight) {
                    return Ok(Self::Quantized { weight, bias });
                }
            }
        }
        Ok(Self::Dense(candle_nn::Linear::new(weight, bias)))
    }

    /// Build a dense-only runtime linear.
    pub fn dense_from_weights(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self::Dense(candle_nn::Linear::new(weight, bias))
    }

    pub fn from_linear(linear: candle_nn::Linear) -> Result<Self> {
        Self::from_weights(linear.weight().clone(), linear.bias().cloned())
    }

    /// Build a quantized runtime linear directly from CLR packed int8 rows.
    ///
    /// `int8_bytes` stores row-major signed int8 values and `scale_bytes` stores one
    /// little-endian float16 scale per row.
    pub fn from_clr_packed_i8(
        int8_bytes: Vec<u8>,
        scale_bytes: Vec<u8>,
        rows: usize,
        cols: usize,
        bias: Option<Tensor>,
        device: &Device,
    ) -> Result<Self> {
        if cols % QK8_0 != 0 {
            anyhow::bail!(
                "packed int8 direct path requires cols divisible by {}",
                QK8_0
            );
        }

        let quant_dtype = Self::quant_dtype();
        let qweight = match quant_dtype {
            GgmlDType::Q8_0 => {
                let blocks = build_q8_blocks(&int8_bytes, &scale_bytes, rows, cols)?;
                build_qmatmul_from_blocks(blocks, rows, cols, device)?
            }
            GgmlDType::Q4_0 => {
                let blocks = build_q4_blocks(&int8_bytes, &scale_bytes, rows, cols)?;
                build_qmatmul_from_blocks(blocks, rows, cols, device)?
            }
            other => anyhow::bail!("direct CLR packed path not implemented for {other:?}"),
        };
        Ok(Self::Quantized {
            weight: qweight,
            bias,
        })
    }

    pub fn try_from_clr_packed_i8_native(
        int8_bytes: Vec<u8>,
        scale_bytes: Vec<u8>,
        rows: usize,
        cols: usize,
        bias: Option<Tensor>,
        device: &Device,
    ) -> Result<Option<Self>> {
        let native_i8 =
            NativeI8Linear::from_clr_packed_i8(&int8_bytes, &scale_bytes, rows, cols, device)?;
        if native_i8.is_available() {
            Ok(Some(Self::NativeI8 { native_i8, bias }))
        } else {
            Ok(None)
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(linear) => Ok(linear.forward(x)?),
            Self::Quantized { weight, bias } => {
                let target_dtype = x.dtype();
                let mut y = weight.forward(x)?;
                if y.dtype() != target_dtype {
                    y = y.to_dtype(target_dtype)?;
                }
                match bias {
                    Some(bias) => Ok(y.broadcast_add(&bias.to_dtype(y.dtype())?)?),
                    None => Ok(y),
                }
            }
            Self::NativeI8 { native_i8, bias } => {
                let target_dtype = x.dtype();
                let mut y = native_i8.try_forward(x)?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "native packed i8 linear only supports single-token matvec on Metal"
                    )
                })?;
                if y.dtype() != target_dtype {
                    y = y.to_dtype(target_dtype)?;
                }
                match bias {
                    Some(bias) => Ok(y.broadcast_add(&bias.to_dtype(y.dtype())?)?),
                    None => Ok(y),
                }
            }
        }
    }

    #[cfg(feature = "metal")]
    pub fn packed_i8_metal(&self) -> Option<PackedI8MetalLinear> {
        match self {
            Self::NativeI8 { native_i8, .. } => native_i8.packed_i8_metal(),
            _ => None,
        }
    }

    fn should_quantize(weight: &Tensor) -> bool {
        if matches!(
            std::env::var("CLR_DISABLE_QMATMUL").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        ) {
            return false;
        }

        let Ok((rows, cols)) = weight.dims2() else {
            return false;
        };

        rows > 1 && cols > 1 && cols % Self::quant_dtype().block_size() == 0
    }

    fn quant_dtype() -> GgmlDType {
        match std::env::var("CLR_QMATMUL_DTYPE")
            .ok()
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("q8_0") => GgmlDType::Q8_0,
            Some("q4_0") => GgmlDType::Q4_0,
            Some("q4_1") => GgmlDType::Q4_1,
            Some("q5_0") => GgmlDType::Q5_0,
            Some("q5_1") => GgmlDType::Q5_1,
            Some("q8_1") => GgmlDType::Q8_1,
            _ => GgmlDType::Q4_0,
        }
    }
}

impl NativeI8Linear {
    fn from_clr_packed_i8(
        int8_bytes: &[u8],
        scale_bytes: &[u8],
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> Result<Self> {
        #[cfg(feature = "metal")]
        {
            Ok(Self {
                metal: PackedI8MetalLinear::new(int8_bytes, scale_bytes, rows, cols, device)?,
            })
        }
        #[cfg(not(feature = "metal"))]
        {
            let _ = (int8_bytes, scale_bytes, rows, cols, device);
            Ok(Self::default())
        }
    }

    fn try_forward(&self, x: &Tensor) -> Result<Option<Tensor>> {
        #[cfg(feature = "metal")]
        {
            if let Some(metal) = &self.metal {
                return metal.try_forward(x);
            }
        }
        let _ = x;
        Ok(None)
    }

    fn is_available(&self) -> bool {
        #[cfg(feature = "metal")]
        {
            self.metal.is_some()
        }
        #[cfg(not(feature = "metal"))]
        {
            false
        }
    }

    #[cfg(feature = "metal")]
    fn packed_i8_metal(&self) -> Option<PackedI8MetalLinear> {
        self.metal.clone()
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

fn build_q8_blocks(
    int8_bytes: &[u8],
    scale_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<ClrBlockQ8_0>> {
    anyhow::ensure!(
        int8_bytes.len() == rows * cols,
        "expected {} packed int8 bytes, found {}",
        rows * cols,
        int8_bytes.len()
    );
    let row_scales = decode_row_scales(scale_bytes, rows)?;
    let mut blocks = Vec::with_capacity(rows * (cols / QK8_0));
    for (row, scale) in row_scales.into_iter().enumerate() {
        let row_start = row * cols;
        for block_idx in 0..(cols / QK8_0) {
            let start = row_start + block_idx * QK8_0;
            let mut qs = [0i8; QK8_0];
            for (dst, &src) in qs.iter_mut().zip(int8_bytes[start..start + QK8_0].iter()) {
                *dst = src as i8;
            }
            blocks.push(ClrBlockQ8_0 { d: scale, qs });
        }
    }
    Ok(blocks)
}

fn build_q4_blocks(
    int8_bytes: &[u8],
    scale_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<ClrBlockQ4_0>> {
    anyhow::ensure!(
        int8_bytes.len() == rows * cols,
        "expected {} packed int8 bytes, found {}",
        rows * cols,
        int8_bytes.len()
    );
    let row_scales = decode_row_scales(scale_bytes, rows)?;
    let mut blocks = Vec::with_capacity(rows * (cols / QK4_0));
    for (row, scale) in row_scales.into_iter().enumerate() {
        let scale_f32 = scale.to_f32();
        let row_start = row * cols;
        for block_idx in 0..(cols / QK4_0) {
            let start = row_start + block_idx * QK4_0;
            let block = &int8_bytes[start..start + QK4_0];
            let mut max_i = 0i8;
            let mut max_abs = 0i16;
            for &src in block {
                let x = src as i8;
                let abs = (x as i16).abs();
                if abs > max_abs {
                    max_abs = abs;
                    max_i = x;
                }
            }

            if max_i == 0 || scale_f32 == 0.0 {
                blocks.push(ClrBlockQ4_0 {
                    d: f16::from_f32(0.0),
                    qs: [0u8; QK4_0 / 2],
                });
                continue;
            }

            let d = (max_i as f32 * scale_f32) / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut qs = [0u8; QK4_0 / 2];
            for (j, q) in qs.iter_mut().enumerate() {
                let x0 = (block[j] as i8 as f32) * scale_f32 * id;
                let x1 = (block[QK4_0 / 2 + j] as i8 as f32) * scale_f32 * id;
                let xi0 = (x0 + 8.5).clamp(0.0, 15.0) as u8;
                let xi1 = (x1 + 8.5).clamp(0.0, 15.0) as u8;
                *q = xi0 | (xi1 << 4);
            }
            blocks.push(ClrBlockQ4_0 {
                d: f16::from_f32(d),
                qs,
            });
        }
    }
    Ok(blocks)
}

fn build_qmatmul_from_blocks<T>(
    blocks: Vec<T>,
    rows: usize,
    cols: usize,
    device: &Device,
) -> Result<QMatMul>
where
    T: GgmlType + Send + Sync + 'static,
{
    let storage = match device {
        Device::Cpu => QStorage::Cpu(Box::new(blocks)),
        Device::Metal(device) => {
            #[cfg(feature = "metal")]
            {
                quantized::metal::load_quantized(device, blocks.as_slice())?
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = device;
                anyhow::bail!("Metal quantized direct path requires the metal feature")
            }
        }
        Device::Cuda(device) => {
            #[cfg(feature = "cuda")]
            {
                quantized::cuda::load_quantized(device, blocks.as_slice())?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = device;
                anyhow::bail!("CUDA quantized direct path requires the cuda feature")
            }
        }
    };
    let qtensor = QTensor::new(storage, (rows, cols))?;
    Ok(QMatMul::from_qtensor(qtensor)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_direct_packed_q8_matches_dense() {
        let device = Device::Cpu;
        let rows = 2;
        let cols = 32;
        let mut int8 = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            int8.push(((i as i32 % 17) - 8) as i8 as u8);
        }
        let scales = [f16::from_f32(0.1), f16::from_f32(0.2)];
        let mut scale_bytes = Vec::new();
        for s in scales {
            scale_bytes.extend_from_slice(&s.to_bits().to_le_bytes());
        }
        let linear =
            RuntimeLinear::from_clr_packed_i8(int8.clone(), scale_bytes, rows, cols, None, &device)
                .unwrap();

        let mut dense_weights = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            let scale = [0.1f32, 0.2f32][row];
            for col in 0..cols {
                let q = int8[row * cols + col] as i8 as f32;
                dense_weights.push(f16::from_f32(q * scale));
            }
        }
        let dense = RuntimeLinear::from_weights(
            Tensor::from_vec(dense_weights, (rows, cols), &device).unwrap(),
            None,
        )
        .unwrap();

        let x = Tensor::randn(0.0f32, 1.0, (1, cols), &device).unwrap();
        let y_direct = linear
            .forward(&x)
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap();
        let y_dense = dense
            .forward(&x)
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap();
        let diff = (&y_direct - &y_dense)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 0.5, "direct packed qmatmul drifted by {}", diff);
    }
}
