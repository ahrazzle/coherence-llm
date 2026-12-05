//! Mamba2-style linear attention (SSD) block for Qwen3.5 hybrid architecture.
//!
//! Implements single-token incremental inference with:
//!   - Fused QKV projection + causal conv1d
//!   - Selective state-space scan with per-head decay
//!   - SiLU gating and RMSNorm
//!
//! The SSM state is maintained as a recurrent matrix per value head:
//!   `ssm_state[h] : [key_head_dim, value_head_dim]`
//! Updated each step as:
//!   `ssm_state[h] = decay * ssm_state[h] + (b * dt) * outer(k, v)`
//! Output:
//!   `y[h] = ssm_state[h]^T @ q[h]`

use anyhow::Result;
use candle_core::{DType, Device, Tensor, D};
use candle_nn::VarBuilder;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::attention::{load_rms_norm_packed, try_load_linear, RmsNorm};
#[cfg(feature = "metal")]
use super::linear_attention_metal;
#[cfg(feature = "metal")]
use super::packed_i8_metal::{PackedI8FusedAbzMetal, PackedI8MetalLinear};
use super::runtime_linear::RuntimeLinear;
use crate::config::ModelConfig;

/// Mamba2 SSD linear attention block.
pub struct LinearAttention {
    in_proj_qkv: RuntimeLinear,
    in_proj_a: RuntimeLinear,
    in_proj_b: RuntimeLinear,
    in_proj_z: RuntimeLinear,
    out_proj: RuntimeLinear,
    #[cfg(feature = "metal")]
    packed_qkv: Option<PackedI8MetalLinear>,
    #[cfg(feature = "metal")]
    fused_abz: Option<PackedI8FusedAbzMetal>,
    conv1d_weight_all: Tensor,  // [d_qkv, conv_kernel] in f32
    conv1d_weight_hist: Tensor, // [d_qkv, conv_kernel-1] in f32
    conv1d_weight_cur: Tensor,  // [d_qkv] in f32
    neg_a: Tensor,              // [n_value_heads] in f32
    dt_bias: Tensor,            // [n_value_heads] in f32
    norm: RmsNorm,

    n_value_heads: usize,
    n_key_heads: usize,
    value_head_dim: usize,
    key_head_dim: usize,
    conv_kernel: usize,

    // Recurrent state for incremental inference
    conv_state: Option<Tensor>, // [d_qkv, conv_kernel-1]  (no batch dim, batch=1 always)
    ssm_state: Option<Tensor>,  // [n_value_heads, key_head_dim, value_head_dim]  in f32
}

impl LinearAttention {
    /// Load linear attention weights for a single layer.
    ///
    /// `vb` should be scoped to the layer's `linear_attn` prefix.
    pub fn load(vb: VarBuilder, cfg: &ModelConfig) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let n_value_heads = cfg.linear_num_value_heads.unwrap_or(48);
        let n_key_heads = cfg.linear_num_key_heads.unwrap_or(16);
        let value_head_dim = cfg.linear_value_head_dim.unwrap_or(128);
        let key_head_dim = cfg.linear_key_head_dim.unwrap_or(128);
        let conv_kernel = cfg.linear_conv_kernel_dim.unwrap_or(4);

        let d_qkv = n_value_heads * value_head_dim + 2 * n_key_heads * key_head_dim;
        let d_z = n_value_heads * value_head_dim;

        let in_proj_qkv = try_load_linear(&vb, &["in_proj_qkv"], hidden, d_qkv)?;
        let in_proj_a = try_load_linear(&vb, &["in_proj_a"], hidden, n_value_heads)?;
        let in_proj_b = try_load_linear(&vb, &["in_proj_b"], hidden, n_value_heads)?;
        let in_proj_z = try_load_linear(&vb, &["in_proj_z"], hidden, d_z)?;
        let out_proj = try_load_linear(&vb, &["out_proj"], d_z, hidden)?;
        #[cfg(feature = "metal")]
        let packed_qkv = in_proj_qkv.packed_i8_metal();
        #[cfg(feature = "metal")]
        let fused_abz = build_fused_abz(&in_proj_a, &in_proj_b, &in_proj_z);

        // Conv1d weight: [d_qkv, 1, conv_kernel]
        let conv1d_weight_all = vb
            .get((d_qkv, 1, conv_kernel), "conv1d.weight")?
            .to_dtype(DType::F32)?
            .reshape((d_qkv, conv_kernel))?;
        let conv1d_weight_hist = conv1d_weight_all
            .narrow(1, 0, conv_kernel - 1)?
            .contiguous()?;
        let conv1d_weight_cur = conv1d_weight_all
            .narrow(1, conv_kernel - 1, 1)?
            .reshape((d_qkv,))?;

        // SSM parameters
        let neg_a = vb
            .get(n_value_heads, "A_log")?
            .to_dtype(DType::F32)?
            .exp()?
            .neg()?;
        let dt_bias = vb.get(n_value_heads, "dt_bias")?.to_dtype(DType::F32)?;

        // Per-head norm (applied to each value head's output)
        let norm = RmsNorm::load(vb.pp("norm"), value_head_dim, cfg.norm_eps())?;

        #[cfg(feature = "metal")]
        if use_fused_ssm_metal() {
            if let Ok(device) = vb.device().as_metal_device() {
                let _ = linear_attention_metal::prewarm(device);
            }
        }

        Ok(Self {
            in_proj_qkv,
            in_proj_a,
            in_proj_b,
            in_proj_z,
            out_proj,
            #[cfg(feature = "metal")]
            packed_qkv,
            #[cfg(feature = "metal")]
            fused_abz,
            conv1d_weight_all,
            conv1d_weight_hist,
            conv1d_weight_cur,
            neg_a,
            dt_bias,
            norm,
            n_value_heads,
            n_key_heads,
            value_head_dim,
            key_head_dim,
            conv_kernel,
            conv_state: None,
            ssm_state: None,
        })
    }

    pub fn load_packed<L, T>(
        prefix: &str,
        cfg: &ModelConfig,
        load_linear: &L,
        load_tensor: &T,
    ) -> Result<Self>
    where
        L: Fn(&str, &[&str], usize, usize) -> Result<RuntimeLinear>,
        T: Fn(&str) -> Result<Tensor>,
    {
        let hidden = cfg.hidden_size;
        let n_value_heads = cfg.linear_num_value_heads.unwrap_or(48);
        let n_key_heads = cfg.linear_num_key_heads.unwrap_or(16);
        let value_head_dim = cfg.linear_value_head_dim.unwrap_or(128);
        let key_head_dim = cfg.linear_key_head_dim.unwrap_or(128);
        let conv_kernel = cfg.linear_conv_kernel_dim.unwrap_or(4);

        let d_qkv = n_value_heads * value_head_dim + 2 * n_key_heads * key_head_dim;
        let d_z = n_value_heads * value_head_dim;

        let in_proj_qkv = load_linear(prefix, &["in_proj_qkv"], hidden, d_qkv)?;
        let in_proj_a = load_linear(prefix, &["in_proj_a"], hidden, n_value_heads)?;
        let in_proj_b = load_linear(prefix, &["in_proj_b"], hidden, n_value_heads)?;
        let in_proj_z = load_linear(prefix, &["in_proj_z"], hidden, d_z)?;
        let out_proj = load_linear(prefix, &["out_proj"], d_z, hidden)?;
        #[cfg(feature = "metal")]
        let packed_qkv = in_proj_qkv.packed_i8_metal();
        #[cfg(feature = "metal")]
        let fused_abz = build_fused_abz(&in_proj_a, &in_proj_b, &in_proj_z);

        let conv1d_weight_all = load_tensor(&format!("{prefix}.conv1d.weight"))?
            .to_dtype(DType::F32)?
            .reshape((d_qkv, conv_kernel))?;
        let conv1d_weight_hist = conv1d_weight_all
            .narrow(1, 0, conv_kernel - 1)?
            .contiguous()?;
        let conv1d_weight_cur = conv1d_weight_all
            .narrow(1, conv_kernel - 1, 1)?
            .reshape((d_qkv,))?;

        let neg_a = load_tensor(&format!("{prefix}.A_log"))?
            .to_dtype(DType::F32)?
            .exp()?
            .neg()?;
        let dt_bias = load_tensor(&format!("{prefix}.dt_bias"))?.to_dtype(DType::F32)?;
        let norm = load_rms_norm_packed(&format!("{prefix}.norm"), cfg.norm_eps(), load_tensor)?;

        #[cfg(feature = "metal")]
        if use_fused_ssm_metal() {
            if let Ok(device) = conv1d_weight_hist.device().as_metal_device() {
                let _ = linear_attention_metal::prewarm(device);
            }
        }

        Ok(Self {
            in_proj_qkv,
            in_proj_a,
            in_proj_b,
            in_proj_z,
            out_proj,
            #[cfg(feature = "metal")]
            packed_qkv,
            #[cfg(feature = "metal")]
            fused_abz,
            conv1d_weight_all,
            conv1d_weight_hist,
            conv1d_weight_cur,
            neg_a,
            dt_bias,
            norm,
            n_value_heads,
            n_key_heads,
            value_head_dim,
            key_head_dim,
            conv_kernel,
            conv_state: None,
            ssm_state: None,
        })
    }

    /// Forward pass for one or more tokens.
    ///
    /// `x`: shape `[1, seq_len, hidden_size]`
    ///
    /// For prefill (seq_len > 1): processes tokens sequentially through the SSM.
    /// For decode (seq_len == 1): single-step recurrent update.
    /// Maintains conv1d and SSM state internally.
    pub fn forward(&mut self, x: &Tensor) -> Result<Tensor> {
        let (_, seq_len, _) = x.dims3()?;

        if seq_len > 1 {
            // Prefill: process each token sequentially
            let mut outputs = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let x_t = x.narrow(1, t, 1)?; // [1, 1, hidden]
                let out_t = self.forward_single_token(&x_t)?; // [1, 1, hidden]
                outputs.push(out_t);
            }
            Ok(Tensor::cat(&outputs, 1)?) // [1, seq_len, hidden]
        } else {
            self.forward_single_token(x)
        }
    }

    /// Forward pass for exactly one token.
    fn forward_single_token(&mut self, x: &Tensor) -> Result<Tensor> {
        let device = x.device().clone();
        let dtype = x.dtype();
        let hidden = x.dim(D::Minus1)?;
        let d_qkv =
            self.n_value_heads * self.value_head_dim + 2 * self.n_key_heads * self.key_head_dim;
        let q_dim = self.n_value_heads * self.value_head_dim;
        let k_dim = self.n_key_heads * self.key_head_dim;
        let profiling = ssm_profile_enabled();
        let mut sample = SsmProfileSample::default();

        let x_2d = x.reshape((1, hidden))?; // [1, hidden]

        // 1-2. QKV projection + conv step
        let t0 = profiling.then(Instant::now);
        let (qkv_conv, fused_qkv_conv_applies_silu) = {
            #[cfg(feature = "metal")]
            {
                if let Some(packed_qkv) = &self.packed_qkv {
                    if use_fused_qkv_conv_metal() {
                        let buf_len = self.conv_kernel - 1;
                        let state = match &self.conv_state {
                            Some(state) => state.clone(),
                            None => Tensor::zeros((d_qkv, buf_len), DType::F32, &device)?,
                        }
                        .contiguous()?;
                        match packed_qkv.try_forward_fused_conv(
                            &x_2d,
                            &state,
                            &self.conv1d_weight_hist,
                            &self.conv1d_weight_cur,
                        ) {
                            Ok(Some(fused)) => {
                                let fused = fused.contiguous()?;
                                if buf_len > 0 {
                                    self.conv_state =
                                        Some(fused.narrow(1, 0, buf_len)?.contiguous()?);
                                } else {
                                    self.conv_state = None;
                                }
                                let qkv_conv = fused.narrow(1, buf_len, 1)?.reshape((d_qkv,))?;
                                if let Some(t0) = t0 {
                                    sample.proj_qkv_ns = t0.elapsed().as_nanos();
                                }
                                (qkv_conv, true)
                            }
                            Ok(None) | Err(_) => {
                                let qkv = self.in_proj_qkv.forward(&x_2d)?.to_dtype(DType::F32)?;
                                let qkv_flat = qkv.reshape((d_qkv,))?;
                                if let Some(t0) = t0 {
                                    sample.proj_qkv_ns = t0.elapsed().as_nanos();
                                }
                                let t1 = profiling.then(Instant::now);
                                let qkv_conv =
                                    self.update_conv_state_and_conv(&qkv_flat, &device)?;
                                if let Some(t1) = t1 {
                                    sample.conv_ns = t1.elapsed().as_nanos();
                                }
                                (qkv_conv, false)
                            }
                        }
                    } else {
                        let qkv = self.in_proj_qkv.forward(&x_2d)?.to_dtype(DType::F32)?;
                        let qkv_flat = qkv.reshape((d_qkv,))?;
                        if let Some(t0) = t0 {
                            sample.proj_qkv_ns = t0.elapsed().as_nanos();
                        }
                        let t1 = profiling.then(Instant::now);
                        let qkv_conv = self.update_conv_state_and_conv(&qkv_flat, &device)?;
                        if let Some(t1) = t1 {
                            sample.conv_ns = t1.elapsed().as_nanos();
                        }
                        (qkv_conv, false)
                    }
                } else {
                    let qkv = self.in_proj_qkv.forward(&x_2d)?.to_dtype(DType::F32)?;
                    let qkv_flat = qkv.reshape((d_qkv,))?;
                    if let Some(t0) = t0 {
                        sample.proj_qkv_ns = t0.elapsed().as_nanos();
                    }
                    let t1 = profiling.then(Instant::now);
                    let qkv_conv = self.update_conv_state_and_conv(&qkv_flat, &device)?;
                    if let Some(t1) = t1 {
                        sample.conv_ns = t1.elapsed().as_nanos();
                    }
                    (qkv_conv, false)
                }
            }
            #[cfg(not(feature = "metal"))]
            {
                let qkv = self.in_proj_qkv.forward(&x_2d)?.to_dtype(DType::F32)?;
                let qkv_flat = qkv.reshape((d_qkv,))?;
                if let Some(t0) = t0 {
                    sample.proj_qkv_ns = t0.elapsed().as_nanos();
                }
                let t1 = profiling.then(Instant::now);
                let qkv_conv = self.update_conv_state_and_conv(&qkv_flat, &device)?;
                if let Some(t1) = t1 {
                    sample.conv_ns = t1.elapsed().as_nanos();
                }
                (qkv_conv, false)
            }
        };

        // 3. SiLU activation on conv output
        let t0 = profiling.then(Instant::now);
        let qkv_conv = if fused_qkv_conv_applies_silu {
            qkv_conv
        } else {
            candle_nn::ops::silu(&qkv_conv)?
        };

        // 4. Split into Q, K, V
        let q = qkv_conv.narrow(0, 0, q_dim)?; // [q_dim]
        let k = qkv_conv.narrow(0, q_dim, k_dim)?; // [k_dim]
        let v = qkv_conv.narrow(0, q_dim + k_dim, k_dim)?; // [k_dim]

        // Reshape to heads
        let q = q.reshape((self.n_value_heads, self.value_head_dim))?; // [n_vh, vhd]
        let k = k.reshape((self.n_key_heads, self.key_head_dim))?; // [n_kh, khd]
        let v = v.reshape((self.n_key_heads, self.key_head_dim))?; // [n_kh, khd]
        if let Some(t0) = t0 {
            sample.silu_split_ns = t0.elapsed().as_nanos();
        }

        // 5. SSM parameters
        let t0 = profiling.then(Instant::now);
        let (a_proj, b_proj, z_proj) = {
            #[cfg(feature = "metal")]
            {
                if let Some(fused_abz) = &self.fused_abz {
                    match fused_abz.try_forward(&x_2d) {
                        Ok(Some(abz)) => {
                            let abz = abz.to_dtype(DType::F32)?;
                            let a_proj = abz
                                .narrow(1, 0, self.n_value_heads)?
                                .reshape((self.n_value_heads,))?;
                            let b_proj = abz
                                .narrow(1, self.n_value_heads, self.n_value_heads)?
                                .reshape((self.n_value_heads,))?;
                            let z_proj = abz
                                .narrow(
                                    1,
                                    self.n_value_heads * 2,
                                    self.n_value_heads * self.value_head_dim,
                                )?
                                .reshape((self.n_value_heads, self.value_head_dim))?;
                            (a_proj, b_proj, Some(z_proj))
                        }
                        Ok(None) | Err(_) => {
                            let a_proj = self
                                .in_proj_a
                                .forward(&x_2d)?
                                .to_dtype(DType::F32)?
                                .reshape((self.n_value_heads,))?;
                            let b_proj = self
                                .in_proj_b
                                .forward(&x_2d)?
                                .to_dtype(DType::F32)?
                                .reshape((self.n_value_heads,))?;
                            (a_proj, b_proj, None)
                        }
                    }
                } else {
                    let a_proj = self
                        .in_proj_a
                        .forward(&x_2d)?
                        .to_dtype(DType::F32)?
                        .reshape((self.n_value_heads,))?;
                    let b_proj = self
                        .in_proj_b
                        .forward(&x_2d)?
                        .to_dtype(DType::F32)?
                        .reshape((self.n_value_heads,))?;
                    (a_proj, b_proj, None)
                }
            }
            #[cfg(not(feature = "metal"))]
            {
                let a_proj = self
                    .in_proj_a
                    .forward(&x_2d)?
                    .to_dtype(DType::F32)?
                    .reshape((self.n_value_heads,))?;
                let b_proj = self
                    .in_proj_b
                    .forward(&x_2d)?
                    .to_dtype(DType::F32)?
                    .reshape((self.n_value_heads,))?;
                (a_proj, b_proj, None)
            }
        };
        if let Some(t0) = t0 {
            sample.proj_ab_ns = t0.elapsed().as_nanos();
        }

        // dt = softplus(a_proj + dt_bias)
        let t0 = profiling.then(Instant::now);
        let dt = (&a_proj + &self.dt_bias)?;
        let dt = softplus(&dt)?; // [n_value_heads]
        if let Some(t0) = t0 {
            sample.dt_ns = t0.elapsed().as_nanos();
        }

        let neg_a = self.neg_a.clone();

        // 6. Update SSM state and compute output
        // ssm_state: [n_value_heads, key_head_dim, value_head_dim]
        let t0 = profiling.then(Instant::now);
        let y = self.update_ssm_and_output(&q, &k, &v, &dt, &neg_a, &b_proj, &device)?; // [n_value_heads, value_head_dim]
        if let Some(t0) = t0 {
            sample.ssm_ns = t0.elapsed().as_nanos();
        }

        // 7. Gate with z
        let t0 = profiling.then(Instant::now);
        let z = match z_proj {
            Some(z_proj) => z_proj,
            None => self
                .in_proj_z
                .forward(&x_2d)?
                .to_dtype(DType::F32)?
                .reshape((self.n_value_heads, self.value_head_dim))?,
        };
        if let Some(t0) = t0 {
            sample.proj_z_ns = t0.elapsed().as_nanos();
        }

        // 8. Apply per-head norm then gate
        let t0 = profiling.then(Instant::now);
        let y_gated = if use_fused_norm_gate_metal() {
            #[cfg(feature = "metal")]
            {
                match linear_attention_metal::fused_norm_gate(
                    &y.contiguous()?,
                    &z.contiguous()?,
                    self.norm.weight_f32(),
                    self.norm.eps(),
                ) {
                    Ok(Some(out)) => out.reshape((1, self.n_value_heads * self.value_head_dim))?,
                    Ok(None) | Err(_) => {
                        let y_3d = y.unsqueeze(0)?;
                        let y_normed = self.norm.forward(&y_3d)?;
                        let y_flat = y_normed.squeeze(0)?;
                        let z = candle_nn::ops::silu(&z)?;
                        (&y_flat * &z)?.reshape((1, self.n_value_heads * self.value_head_dim))?
                    }
                }
            }
            #[cfg(not(feature = "metal"))]
            {
                let y_3d = y.unsqueeze(0)?;
                let y_normed = self.norm.forward(&y_3d)?;
                let y_flat = y_normed.squeeze(0)?;
                let z = candle_nn::ops::silu(&z)?;
                (&y_flat * &z)?.reshape((1, self.n_value_heads * self.value_head_dim))?
            }
        } else {
            let y_3d = y.unsqueeze(0)?;
            let y_normed = self.norm.forward(&y_3d)?;
            let y_flat = y_normed.squeeze(0)?;
            let z = candle_nn::ops::silu(&z)?;
            (&y_flat * &z)?.reshape((1, self.n_value_heads * self.value_head_dim))?
        };
        if let Some(t0) = t0 {
            sample.norm_gate_ns = t0.elapsed().as_nanos();
        }

        // 9. Output projection
        let t0 = profiling.then(Instant::now);
        let out = self.out_proj.forward(&y_gated.to_dtype(dtype)?)?;
        if let Some(t0) = t0 {
            sample.out_proj_ns = t0.elapsed().as_nanos();
            record_ssm_profile(sample);
        }

        // Reshape to [1, 1, hidden]
        let out = out.reshape((1, 1, hidden))?;
        Ok(out)
    }

    /// Update the conv1d sliding window state and compute the causal conv output.
    fn update_conv_state_and_conv(
        &mut self,
        new_col: &Tensor, // [d_qkv]
        device: &Device,
    ) -> Result<Tensor> {
        let d_qkv = new_col.dim(0)?;
        let buf_len = self.conv_kernel - 1;
        let new_col_f32 = if new_col.dtype() == DType::F32 {
            new_col.clone()
        } else {
            new_col.to_dtype(DType::F32)?
        };
        let new_col_2d = new_col_f32.reshape((d_qkv, 1))?;

        if buf_len > 0 && use_fused_conv_metal() {
            #[cfg(feature = "metal")]
            {
                let state = match &self.conv_state {
                    Some(state) => state.clone(),
                    None => Tensor::zeros((d_qkv, buf_len), DType::F32, device)?,
                }
                .contiguous()?;
                match linear_attention_metal::fused_conv1d_step(
                    &state,
                    &new_col_f32.contiguous()?,
                    &self.conv1d_weight_all,
                ) {
                    Ok(Some(fused)) => {
                        let next_state = fused.narrow(1, 0, buf_len)?.contiguous()?;
                        let conv = fused.narrow(1, buf_len, 1)?.reshape((d_qkv,))?;
                        self.conv_state = Some(next_state);
                        return Ok(conv);
                    }
                    Ok(None) => {}
                    Err(_) => {}
                }
            }
        }

        let hist_term = match &self.conv_state {
            Some(state) => {
                let hist = state
                    .broadcast_mul(&self.conv1d_weight_hist)?
                    .sum(D::Minus1)?;
                let next_state = if buf_len > 1 {
                    Tensor::cat(&[&state.narrow(1, 1, buf_len - 1)?, &new_col_2d], 1)?
                } else {
                    new_col_2d.clone()
                };
                self.conv_state = Some(next_state);
                hist
            }
            None => {
                if buf_len > 1 {
                    let zeros = Tensor::zeros((d_qkv, buf_len - 1), DType::F32, device)?;
                    self.conv_state = Some(Tensor::cat(&[&zeros, &new_col_2d], 1)?);
                } else if buf_len == 1 {
                    self.conv_state = Some(new_col_2d.clone());
                } else {
                    self.conv_state = None;
                }
                Tensor::zeros((d_qkv,), DType::F32, device)?
            }
        };
        let cur_term = (&new_col_f32 * &self.conv1d_weight_cur)?;
        Ok((&hist_term + &cur_term)?)
    }

    /// Update SSM recurrent state and compute output for all value heads.
    ///
    /// Returns `y`: [n_value_heads, value_head_dim]
    fn update_ssm_and_output(
        &mut self,
        q: &Tensor,     // [n_value_heads, value_head_dim]
        k: &Tensor,     // [n_key_heads, key_head_dim]
        v: &Tensor,     // [n_key_heads, key_head_dim]
        dt: &Tensor,    // [n_value_heads]
        neg_a: &Tensor, // [n_value_heads]  (negative)
        b: &Tensor,     // [n_value_heads]  (B input projection)
        device: &Device,
    ) -> Result<Tensor> {
        let nvh = self.n_value_heads;
        let nkh = self.n_key_heads;
        let khd = self.key_head_dim;
        let vhd = self.value_head_dim;

        // Initialize SSM state if needed
        if self.ssm_state.is_none() {
            self.ssm_state = Some(Tensor::zeros((nvh, khd, vhd), DType::F32, device)?);
        }
        let ssm_state = self.ssm_state.as_ref().unwrap();

        // Repeat key/value heads to match value-head grouping, then align dims for the state update.
        let heads_per_kv = nvh / nkh; // GQA ratio for SSM (e.g. 3:1)
        let k = repeat_heads_2d(k, heads_per_kv)?;
        let v = align_last_dim(&repeat_heads_2d(v, heads_per_kv)?, vhd)?;

        // decay[h] = exp(dt[h] * A[h]) where A[h] is negative.
        let decay = (dt * neg_a)?.exp()?.reshape((nvh, 1, 1))?;
        let scale = (dt * b)?.reshape((nvh, 1, 1))?;

        if use_fused_ssm_metal() {
            #[cfg(feature = "metal")]
            {
                let q = align_last_dim(q, khd)?.contiguous()?;
                let qk = Tensor::stack(&[&q, &k], 1)?.contiguous()?;
                let vs = Tensor::cat(
                    &[&v, &decay.reshape((nvh, 1))?, &scale.reshape((nvh, 1))?],
                    1,
                )?
                .contiguous()?;

                match linear_attention_metal::fused_ssm_step(ssm_state, &qk, &vs) {
                    Ok(Some(fused)) => {
                        let next_state = fused.narrow(1, 0, khd)?.contiguous()?;
                        let y = fused.narrow(1, khd, 1)?.reshape((nvh, vhd))?;
                        self.ssm_state = Some(next_state);
                        return Ok(y);
                    }
                    Ok(None) => {}
                    Err(_) => {}
                }
            }
        }

        // state[h] = decay[h] * state[h] + scale[h] * outer(k[h], v[h])
        let outer = k.unsqueeze(2)?.broadcast_mul(&v.unsqueeze(1)?)?;
        let next_state = (ssm_state.broadcast_mul(&decay)? + outer.broadcast_mul(&scale)?)?;

        // y[h] = state[h]^T @ q[h] with q aligned to the state's key dimension.
        let q = align_last_dim(q, khd)?;
        let y = next_state
            .transpose(1, 2)?
            .matmul(&q.unsqueeze(2)?)?
            .squeeze(2)?;
        self.ssm_state = Some(next_state);
        Ok(y)
    }

    /// Clear all recurrent state for a new sequence.
    pub fn clear_state(&mut self) {
        self.conv_state = None;
        self.ssm_state = None;
    }
}

/// Element-wise softplus: ln(1 + exp(x)).
fn softplus(x: &Tensor) -> Result<Tensor> {
    // softplus(x) = ln(1 + exp(x))
    // For numerical stability: when x > 20, softplus(x) ~ x
    let ones = Tensor::ones_like(x)?;
    let exp_x = x.exp()?;
    let result = (&exp_x + &ones)?.log()?;
    Ok(result)
}

fn repeat_heads_2d(x: &Tensor, repeats: usize) -> Result<Tensor> {
    let (n_heads, dim) = x.dims2()?;
    if repeats == 1 {
        return Ok(x.clone());
    }
    Ok(x.unsqueeze(1)?
        .expand((n_heads, repeats, dim))?
        .reshape((n_heads * repeats, dim))?)
}

fn align_last_dim(x: &Tensor, target_dim: usize) -> Result<Tensor> {
    let (rows, dim) = x.dims2()?;
    if dim == target_dim {
        return Ok(x.clone());
    }
    if dim > target_dim {
        return Ok(x.narrow(1, 0, target_dim)?);
    }
    Ok(x.pad_with_zeros(1, 0, target_dim - dim)?
        .reshape((rows, target_dim))?)
}

fn use_fused_ssm_metal() -> bool {
    std::env::var("CLR_SSM_METAL")
        .map(|value| value != "0")
        .unwrap_or(true)
}

fn use_fused_conv_metal() -> bool {
    std::env::var("CLR_SSM_CONV_METAL")
        .map(|value| value == "1")
        .unwrap_or(false)
}

fn use_fused_norm_gate_metal() -> bool {
    std::env::var("CLR_SSM_NORM_GATE_METAL")
        .map(|value| value == "1")
        .unwrap_or(false)
}

fn use_fused_qkv_conv_metal() -> bool {
    std::env::var("CLR_QKV_CONV_METAL")
        .map(|value| value != "0")
        .unwrap_or(true)
}

#[cfg(feature = "metal")]
fn build_fused_abz(
    in_proj_a: &RuntimeLinear,
    in_proj_b: &RuntimeLinear,
    in_proj_z: &RuntimeLinear,
) -> Option<PackedI8FusedAbzMetal> {
    PackedI8FusedAbzMetal::new(
        in_proj_a.packed_i8_metal()?,
        in_proj_b.packed_i8_metal()?,
        in_proj_z.packed_i8_metal()?,
    )
}

#[derive(Default, Clone, Copy)]
struct SsmProfileSample {
    proj_qkv_ns: u128,
    conv_ns: u128,
    silu_split_ns: u128,
    proj_ab_ns: u128,
    dt_ns: u128,
    ssm_ns: u128,
    proj_z_ns: u128,
    norm_gate_ns: u128,
    out_proj_ns: u128,
}

#[derive(Default)]
struct SsmProfileTotals {
    calls: u64,
    proj_qkv_ns: u128,
    conv_ns: u128,
    silu_split_ns: u128,
    proj_ab_ns: u128,
    dt_ns: u128,
    ssm_ns: u128,
    proj_z_ns: u128,
    norm_gate_ns: u128,
    out_proj_ns: u128,
}

fn ssm_profile_enabled() -> bool {
    std::env::var("CLR_SSM_PROFILE")
        .map(|value| value != "0")
        .unwrap_or(false)
}

fn ssm_profile_every() -> u64 {
    std::env::var("CLR_SSM_PROFILE_EVERY")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(2048)
}

fn ssm_profile_totals() -> &'static Mutex<SsmProfileTotals> {
    static TOTALS: OnceLock<Mutex<SsmProfileTotals>> = OnceLock::new();
    TOTALS.get_or_init(|| Mutex::new(SsmProfileTotals::default()))
}

fn record_ssm_profile(sample: SsmProfileSample) {
    let mut totals = match ssm_profile_totals().lock() {
        Ok(guard) => guard,
        Err(_) => return,
    };
    totals.calls += 1;
    totals.proj_qkv_ns += sample.proj_qkv_ns;
    totals.conv_ns += sample.conv_ns;
    totals.silu_split_ns += sample.silu_split_ns;
    totals.proj_ab_ns += sample.proj_ab_ns;
    totals.dt_ns += sample.dt_ns;
    totals.ssm_ns += sample.ssm_ns;
    totals.proj_z_ns += sample.proj_z_ns;
    totals.norm_gate_ns += sample.norm_gate_ns;
    totals.out_proj_ns += sample.out_proj_ns;

    if totals.calls % ssm_profile_every() != 0 {
        return;
    }

    let total_ns = totals.proj_qkv_ns
        + totals.conv_ns
        + totals.silu_split_ns
        + totals.proj_ab_ns
        + totals.dt_ns
        + totals.ssm_ns
        + totals.proj_z_ns
        + totals.norm_gate_ns
        + totals.out_proj_ns;
    let calls = totals.calls as f64;
    let avg_ms = total_ns as f64 / calls / 1_000_000.0;
    let pct = |ns: u128| {
        if total_ns == 0 {
            0.0
        } else {
            ns as f64 * 100.0 / total_ns as f64
        }
    };
    eprintln!(
        "SSM profile: calls={} avg_ms/call={:.3} qkv={:.1}% conv={:.1}% split={:.1}% ab={:.1}% dt={:.1}% ssm={:.1}% z={:.1}% norm_gate={:.1}% out={:.1}%",
        totals.calls,
        avg_ms,
        pct(totals.proj_qkv_ns),
        pct(totals.conv_ns),
        pct(totals.silu_split_ns),
        pct(totals.proj_ab_ns),
        pct(totals.dt_ns),
        pct(totals.ssm_ns),
        pct(totals.proj_z_ns),
        pct(totals.norm_gate_ns),
        pct(totals.out_proj_ns),
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn test_softplus() {
        let device = Device::Cpu;
        let x = Tensor::new(&[-1.0f32, 0.0, 1.0, 10.0], &device).unwrap();
        let y = softplus(&x).unwrap();
        let vals = y.to_vec1::<f32>().unwrap();
        // softplus(-1) ~ 0.3133, softplus(0) ~ 0.6931, softplus(1) ~ 1.3133
        assert!((vals[0] - 0.3133).abs() < 0.01);
        assert!((vals[1] - 0.6931).abs() < 0.01);
        assert!((vals[2] - 1.3133).abs() < 0.01);
    }

    #[test]
    fn test_linear_attention_load_and_forward() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        // Tiny config for testing
        let cfg = ModelConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: None,
            vocab_size: 100,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            model_type: Some("qwen3_5_text".to_string()),
            use_bias: None,
            num_experts: None,
            num_experts_per_tok: None,
            tie_word_embeddings: None,
            layer_norm_epsilon: None,
            full_attention_interval: Some(4),
            linear_num_key_heads: Some(2),
            linear_num_value_heads: Some(4),
            linear_key_head_dim: Some(8),
            linear_value_head_dim: Some(8),
            linear_conv_kernel_dim: Some(4),
            layer_types: None,
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            sliding_window: None,
            rope_scaling: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: None,
            global_attention_layer_indices: None,
            global_rope_theta: None,
        };

        let mut la = LinearAttention::load(vb.pp("linear_attn"), &cfg).unwrap();

        // Forward a single token
        let x = Tensor::randn(0.0f32, 1.0, (1, 1, 32), &device).unwrap();
        let out = la.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 1, 32]);

        // Second token should also work (tests state update)
        let x2 = Tensor::randn(0.0f32, 1.0, (1, 1, 32), &device).unwrap();
        let out2 = la.forward(&x2).unwrap();
        assert_eq!(out2.dims(), &[1, 1, 32]);
    }

    #[test]
    fn test_clear_state() {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let cfg = ModelConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: None,
            vocab_size: 100,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            model_type: Some("qwen3_5_text".to_string()),
            use_bias: None,
            num_experts: None,
            num_experts_per_tok: None,
            tie_word_embeddings: None,
            layer_norm_epsilon: None,
            full_attention_interval: Some(4),
            linear_num_key_heads: Some(2),
            linear_num_value_heads: Some(4),
            linear_key_head_dim: Some(8),
            linear_value_head_dim: Some(8),
            linear_conv_kernel_dim: Some(4),
            layer_types: None,
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            sliding_window: None,
            rope_scaling: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: None,
            global_attention_layer_indices: None,
            global_rope_theta: None,
        };

        let mut la = LinearAttention::load(vb.pp("linear_attn"), &cfg).unwrap();

        // Run one token to populate state
        let x = Tensor::randn(0.0f32, 1.0, (1, 1, 32), &device).unwrap();
        la.forward(&x).unwrap();
        assert!(la.conv_state.is_some());
        assert!(la.ssm_state.is_some());

        la.clear_state();
        assert!(la.conv_state.is_none());
        assert!(la.ssm_state.is_none());
    }
}
