#[cfg(not(feature = "metal"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("clr-codebook-probe requires the metal feature")
}

#[cfg(feature = "metal")]
fn main() -> anyhow::Result<()> {
    use std::path::PathBuf;
    use std::time::Instant;

    use anyhow::{bail, Context, Result};
    use candle_core::{DType, Device, Tensor};
    use clr_runtime::model::packed_kv_metal::PackedKvMetalKernels;
    use clr_runtime::quantize::codebook_sidecar::load_codebook_sidecar;
    use half::f16;

    #[derive(Debug)]
    struct Config {
        gguf_prefix: PathBuf,
        bits: usize,
        onebit_keys: bool,
        head_dim: usize,
        seq_len: usize,
        n_kv: usize,
        n_rep: usize,
        k_kind: String,
        v_kind: String,
        sparse_v_thresh: f32,
        iters: usize,
    }

    fn parse_args() -> Result<Config> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if args.is_empty() || args.iter().any(|arg| arg == "-h" || arg == "--help") {
            eprintln!("clr-codebook-probe: load CLR KV codebook sidecars and execute packed-KV Metal kernels");
            eprintln!();
            eprintln!("usage:");
            eprintln!("  clr-codebook-probe --gguf-prefix MODEL.gguf [--bits 4] [--head-dim 256]");
            eprintln!();
            eprintln!("options:");
            eprintln!("  --gguf-prefix PATH      GGUF path used as sidecar prefix");
            eprintln!(
                "  --bits N               codebook bits (current executable paths require 4)"
            );
            eprintln!(
                "  --onebit-keys          probe mixed K=1 sign bits, V=--bits codebook cache"
            );
            eprintln!(
                "  --head-dim N           attention head dim encoded in sidecar name (default 256)"
            );
            eprintln!("  --seq-len N            synthetic KV cache length <= 2048 (default 512)");
            eprintln!("  --n-kv N               synthetic KV heads (default 4)");
            eprintln!("  --n-rep N              synthetic query replicas per KV head (default 4)");
            eprintln!("  --k-kind sig|noise     K sidecar kind (default sig)");
            eprintln!("  --v-kind sig|noise     V sidecar kind (default sig)");
            eprintln!("  --sparse-v-thresh F    probability cutoff used by packed value kernels (default 1e-6)");
            eprintln!("  --iters N              timed single-pass decode iterations (default 25)");
            std::process::exit(0);
        }

        let mut gguf_prefix = None;
        let mut bits = 4usize;
        let mut onebit_keys = false;
        let mut head_dim = 256usize;
        let mut seq_len = 512usize;
        let mut n_kv = 4usize;
        let mut n_rep = 4usize;
        let mut k_kind = "sig".to_string();
        let mut v_kind = "sig".to_string();
        let mut sparse_v_thresh = 1e-6f32;
        let mut iters = 25usize;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--gguf-prefix" | "--model" => {
                    i += 1;
                    gguf_prefix = args.get(i).map(PathBuf::from);
                }
                "--bits" => {
                    i += 1;
                    bits = parse_value(&args, i, "--bits")?;
                }
                "--onebit-keys" => {
                    onebit_keys = true;
                }
                "--head-dim" => {
                    i += 1;
                    head_dim = parse_value(&args, i, "--head-dim")?;
                }
                "--seq-len" => {
                    i += 1;
                    seq_len = parse_value(&args, i, "--seq-len")?;
                }
                "--n-kv" => {
                    i += 1;
                    n_kv = parse_value(&args, i, "--n-kv")?;
                }
                "--n-rep" => {
                    i += 1;
                    n_rep = parse_value(&args, i, "--n-rep")?;
                }
                "--k-kind" => {
                    i += 1;
                    k_kind = args.get(i).cloned().context("missing value for --k-kind")?;
                }
                "--v-kind" => {
                    i += 1;
                    v_kind = args.get(i).cloned().context("missing value for --v-kind")?;
                }
                "--sparse-v-thresh" => {
                    i += 1;
                    sparse_v_thresh = parse_value(&args, i, "--sparse-v-thresh")?;
                }
                "--iters" => {
                    i += 1;
                    iters = parse_value(&args, i, "--iters")?;
                }
                other if !other.starts_with('-') && gguf_prefix.is_none() => {
                    gguf_prefix = Some(PathBuf::from(other));
                }
                other => bail!("unknown argument {other:?}"),
            }
            i += 1;
        }

        let gguf_prefix = gguf_prefix.context("missing --gguf-prefix MODEL.gguf")?;
        if bits != 4 {
            bail!(
                "the current executable packed-KV paths require 4-bit V codebooks; got --bits {bits}"
            );
        }
        if bits == 0 || bits > 8 {
            bail!("bits must be in 1..=8, got {bits}");
        }
        if head_dim == 0 || head_dim % 2 != 0 {
            bail!("head_dim must be a non-zero even value");
        }
        if onebit_keys && head_dim % 8 != 0 {
            bail!("--onebit-keys requires head_dim divisible by 8, got {head_dim}");
        }
        if seq_len == 0 || seq_len > 2048 {
            bail!("seq_len must be in 1..=2048 for the single-pass Metal decode kernel");
        }
        if n_kv == 0 || n_rep == 0 {
            bail!("n_kv and n_rep must be non-zero");
        }

        Ok(Config {
            gguf_prefix,
            bits,
            onebit_keys,
            head_dim,
            seq_len,
            n_kv,
            n_rep,
            k_kind,
            v_kind,
            sparse_v_thresh,
            iters,
        })
    }

    fn parse_value<T: std::str::FromStr>(args: &[String], i: usize, flag: &str) -> Result<T>
    where
        T::Err: std::fmt::Display,
    {
        args.get(i)
            .with_context(|| format!("missing value for {flag}"))?
            .parse::<T>()
            .map_err(|err| anyhow::anyhow!("invalid value for {flag}: {err}"))
    }

    fn make_q(n_kv: usize, n_rep: usize, head_dim: usize) -> Vec<f32> {
        (0..(n_kv * n_rep * head_dim))
            .map(|i| {
                let a = ((i * 17 + 11) % 29) as f32 - 14.0;
                let b = ((i * 7 + 3) % 13) as f32 - 6.0;
                (a * 0.03125) + (b * 0.0078125)
            })
            .collect()
    }

    fn make_codes(seq_len: usize, n_kv: usize, packed_d: usize, salt: usize) -> Vec<u8> {
        (0..(seq_len * n_kv * packed_d))
            .map(|i| {
                let lo = ((i * 5 + salt * 3 + 1) % 16) as u8;
                let hi = ((i * 11 + salt * 7 + 9) % 16) as u8;
                lo | (hi << 4)
            })
            .collect()
    }

    fn make_sign_codes(seq_len: usize, n_kv: usize, packed_d: usize, salt: usize) -> Vec<u8> {
        (0..(seq_len * n_kv * packed_d))
            .map(|i| {
                let mut packed = 0u8;
                for bit in 0..8 {
                    let value = (i * 13 + bit * 7 + salt * 5 + 3) % 19;
                    if value >= 9 {
                        packed |= 1 << bit;
                    }
                }
                packed
            })
            .collect()
    }

    fn make_scales(seq_len: usize, n_kv: usize, salt: usize) -> Vec<f32> {
        (0..(seq_len * n_kv))
            .map(|i| {
                let value = 0.1875 + (((i * 7 + salt * 5) % 23) as f32) * 0.00625;
                f16::from_f32(value).to_f32()
            })
            .collect()
    }

    fn unpack_nibble(packed: u8, dim: usize) -> usize {
        if dim & 1 == 0 {
            (packed & 0x0f) as usize
        } else {
            ((packed >> 4) & 0x0f) as usize
        }
    }

    fn unpack_sign(packed: u8, dim: usize) -> f32 {
        if ((packed >> (dim & 7)) & 1) == 0 {
            -1.0
        } else {
            1.0
        }
    }

    fn cpu_reference(
        q: &[f32],
        k_codes: &[u8],
        v_codes: &[u8],
        k_scales: &[f32],
        v_scales: &[f32],
        k_codebook: &[f32],
        v_codebook: &[f32],
        cfg: &Config,
    ) -> Vec<f32> {
        let packed_d = cfg.head_dim / 2;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let mut out = vec![0.0f32; cfg.n_kv * cfg.n_rep * cfg.head_dim];
        let mut scores = vec![0.0f32; cfg.seq_len];

        for kv in 0..cfg.n_kv {
            for rep in 0..cfg.n_rep {
                let q_base = (kv * cfg.n_rep + rep) * cfg.head_dim;
                for seq in 0..cfg.seq_len {
                    let code_base = (seq * cfg.n_kv + kv) * packed_d;
                    let mut score = 0.0f32;
                    for pair in 0..packed_d {
                        let packed = k_codes[code_base + pair];
                        let d0 = pair * 2;
                        score += q[q_base + d0] * k_codebook[unpack_nibble(packed, d0)];
                        score += q[q_base + d0 + 1] * k_codebook[unpack_nibble(packed, d0 + 1)];
                    }
                    scores[seq] = score * k_scales[seq * cfg.n_kv + kv] * attn_scale;
                }

                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0.0f32;
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                    denom += *score;
                }
                if denom > 0.0 {
                    for score in &mut scores {
                        *score /= denom;
                    }
                }

                for dim in 0..cfg.head_dim {
                    let pair = dim / 2;
                    let mut acc = 0.0f32;
                    for seq in 0..cfg.seq_len {
                        let prob = scores[seq];
                        if cfg.sparse_v_thresh > 0.0 && prob <= cfg.sparse_v_thresh {
                            continue;
                        }
                        let code_base = (seq * cfg.n_kv + kv) * packed_d;
                        let code = unpack_nibble(v_codes[code_base + pair], dim);
                        acc += prob * v_scales[seq * cfg.n_kv + kv] * v_codebook[code];
                    }
                    out[q_base + dim] = acc;
                }
            }
        }

        out
    }

    fn cpu_reference_onebit_keys(
        q: &[f32],
        k_codes: &[u8],
        v_codes: &[u8],
        k_scales: &[f32],
        v_scales: &[f32],
        v_codebook: &[f32],
        cfg: &Config,
    ) -> Vec<f32> {
        let k_packed_d = cfg.head_dim / 8;
        let v_packed_d = cfg.head_dim / 2;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let mut out = vec![0.0f32; cfg.n_kv * cfg.n_rep * cfg.head_dim];
        let mut scores = vec![0.0f32; cfg.seq_len];

        for kv in 0..cfg.n_kv {
            for rep in 0..cfg.n_rep {
                let q_base = (kv * cfg.n_rep + rep) * cfg.head_dim;
                for seq in 0..cfg.seq_len {
                    let code_base = (seq * cfg.n_kv + kv) * k_packed_d;
                    let mut score = 0.0f32;
                    for byte in 0..k_packed_d {
                        let packed = k_codes[code_base + byte];
                        for bit in 0..8 {
                            let dim = byte * 8 + bit;
                            score += q[q_base + dim] * unpack_sign(packed, bit);
                        }
                    }
                    scores[seq] = score * k_scales[seq * cfg.n_kv + kv] * attn_scale;
                }

                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0.0f32;
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                    denom += *score;
                }
                if denom > 0.0 {
                    for score in &mut scores {
                        *score /= denom;
                    }
                }

                for dim in 0..cfg.head_dim {
                    let pair = dim / 2;
                    let mut acc = 0.0f32;
                    for seq in 0..cfg.seq_len {
                        let prob = scores[seq];
                        if cfg.sparse_v_thresh > 0.0 && prob <= cfg.sparse_v_thresh {
                            continue;
                        }
                        let code_base = (seq * cfg.n_kv + kv) * v_packed_d;
                        let code = unpack_nibble(v_codes[code_base + pair], dim);
                        acc += prob * v_scales[seq * cfg.n_kv + kv] * v_codebook[code];
                    }
                    out[q_base + dim] = acc;
                }
            }
        }

        out
    }

    fn expand_onebit_keys(k_codes: &[u8], k_scales: &[f32], cfg: &Config) -> Vec<f32> {
        let k_packed_d = cfg.head_dim / 8;
        let mut dense = vec![0.0f32; cfg.seq_len * cfg.n_kv * cfg.head_dim];
        for seq in 0..cfg.seq_len {
            for kv in 0..cfg.n_kv {
                let code_base = (seq * cfg.n_kv + kv) * k_packed_d;
                let dense_base = (seq * cfg.n_kv + kv) * cfg.head_dim;
                let scale = k_scales[seq * cfg.n_kv + kv];
                for byte in 0..k_packed_d {
                    let packed = k_codes[code_base + byte];
                    for bit in 0..8 {
                        dense[dense_base + byte * 8 + bit] = scale * unpack_sign(packed, bit);
                    }
                }
            }
        }
        dense
    }

    fn cpu_reference_dense_keys(
        q: &[f32],
        k_dense: &[f32],
        v_codes: &[u8],
        v_scales: &[f32],
        v_codebook: &[f32],
        cfg: &Config,
    ) -> Vec<f32> {
        let v_packed_d = cfg.head_dim / 2;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let mut out = vec![0.0f32; cfg.n_kv * cfg.n_rep * cfg.head_dim];
        let mut scores = vec![0.0f32; cfg.seq_len];

        for kv in 0..cfg.n_kv {
            for rep in 0..cfg.n_rep {
                let q_base = (kv * cfg.n_rep + rep) * cfg.head_dim;
                for seq in 0..cfg.seq_len {
                    let k_base = (seq * cfg.n_kv + kv) * cfg.head_dim;
                    let mut score = 0.0f32;
                    for dim in 0..cfg.head_dim {
                        score += q[q_base + dim] * k_dense[k_base + dim];
                    }
                    scores[seq] = score * attn_scale;
                }

                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0.0f32;
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                    denom += *score;
                }
                if denom > 0.0 {
                    for score in &mut scores {
                        *score /= denom;
                    }
                }

                for dim in 0..cfg.head_dim {
                    let pair = dim / 2;
                    let mut acc = 0.0f32;
                    for seq in 0..cfg.seq_len {
                        let prob = scores[seq];
                        if cfg.sparse_v_thresh > 0.0 && prob <= cfg.sparse_v_thresh {
                            continue;
                        }
                        let code_base = (seq * cfg.n_kv + kv) * v_packed_d;
                        let code = unpack_nibble(v_codes[code_base + pair], dim);
                        acc += prob * v_scales[seq * cfg.n_kv + kv] * v_codebook[code];
                    }
                    out[q_base + dim] = acc;
                }
            }
        }

        out
    }

    fn flatten3(values: Vec<Vec<Vec<f32>>>) -> Vec<f32> {
        values
            .into_iter()
            .flat_map(|heads| heads.into_iter().flat_map(|row| row.into_iter()))
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn run_onebit_probe(cfg: &Config) -> Result<()> {
        let v_sidecar =
            load_codebook_sidecar(&cfg.gguf_prefix, cfg.head_dim, &cfg.v_kind, cfg.bits)?;
        let k_packed_d = cfg.head_dim / 8;
        let v_packed_d = cfg.head_dim / 2;

        let q = make_q(cfg.n_kv, cfg.n_rep, cfg.head_dim);
        let k_codes = make_sign_codes(cfg.seq_len, cfg.n_kv, k_packed_d, 1);
        let v_codes = make_codes(cfg.seq_len, cfg.n_kv, v_packed_d, 2);
        let k_scales = make_scales(cfg.seq_len, cfg.n_kv, 1);
        let v_scales = make_scales(cfg.seq_len, cfg.n_kv, 2);

        let packed_reference = cpu_reference_onebit_keys(
            &q,
            &k_codes,
            &v_codes,
            &k_scales,
            &v_scales,
            &v_sidecar.values,
            cfg,
        );
        let k_dense = expand_onebit_keys(&k_codes, &k_scales, cfg);
        let dense_reference =
            cpu_reference_dense_keys(&q, &k_dense, &v_codes, &v_scales, &v_sidecar.values, cfg);
        let packed_vs_dense = max_abs_diff(&packed_reference, &dense_reference);

        let start = Instant::now();
        let mut checksum = 0.0f32;
        for _ in 0..cfg.iters {
            let out = cpu_reference_onebit_keys(
                &q,
                &k_codes,
                &v_codes,
                &k_scales,
                &v_scales,
                &v_sidecar.values,
                cfg,
            );
            checksum += out.iter().copied().sum::<f32>();
        }
        let elapsed = start.elapsed();
        let decode_per_s = if cfg.iters > 0 {
            cfg.iters as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };

        let f16_k_bytes_per_token = cfg.n_kv * cfg.head_dim * std::mem::size_of::<f16>();
        let f16_v_bytes_per_token = f16_k_bytes_per_token;
        let f16_bytes_per_token = f16_k_bytes_per_token + f16_v_bytes_per_token;
        let k_code_bytes_per_token = cfg.n_kv * k_packed_d;
        let v_code_bytes_per_token = cfg.n_kv * v_packed_d;
        let k_scale_bytes_per_token = cfg.n_kv * std::mem::size_of::<f16>();
        let v_scale_bytes_per_token = cfg.n_kv * std::mem::size_of::<f16>();
        let k_bytes_per_token = k_code_bytes_per_token + k_scale_bytes_per_token;
        let v_bytes_per_token = v_code_bytes_per_token + v_scale_bytes_per_token;
        let packed_bytes_per_token = k_bytes_per_token + v_bytes_per_token;
        let full_compression = f16_bytes_per_token as f64 / packed_bytes_per_token as f64;
        let k_compression = f16_k_bytes_per_token as f64 / k_bytes_per_token as f64;
        let four_four_bytes_per_token =
            2usize * cfg.n_kv * (cfg.head_dim / 2 + std::mem::size_of::<f16>());
        let vs_four_four = four_four_bytes_per_token as f64 / packed_bytes_per_token as f64;
        let ones = k_codes
            .iter()
            .map(|byte| byte.count_ones() as usize)
            .sum::<usize>();
        let total_bits = k_codes.len() * 8;

        println!("status: ok");
        println!("device: CPU reference");
        println!("gguf_prefix: {}", cfg.gguf_prefix.display());
        println!("k_format: sign1 scale=f16 packed_bits=8-per-byte");
        println!(
            "v_codebook: {} entries={} first={:.6} last={:.6}",
            v_sidecar.path.display(),
            v_sidecar.values.len(),
            v_sidecar.values.first().copied().unwrap_or_default(),
            v_sidecar.values.last().copied().unwrap_or_default()
        );
        println!(
            "shape: seq_len={} n_kv={} n_rep={} head_dim={} k_bits=1 v_bits={}",
            cfg.seq_len, cfg.n_kv, cfg.n_rep, cfg.head_dim, cfg.bits
        );
        println!("diff: packed_sign_vs_dense_sign={:.6e}", packed_vs_dense);
        println!(
            "sign_balance: ones={} total_bits={} pct_ones={:.3}",
            ones,
            total_bits,
            ones as f64 / total_bits as f64
        );
        println!(
            "kv_bytes_per_token: f16={} packed={} k_packed={} v_packed={} full_compression={:.3}x k_only_compression={:.3}x vs_q4q4={:.3}x",
            f16_bytes_per_token,
            packed_bytes_per_token,
            k_bytes_per_token,
            v_bytes_per_token,
            full_compression,
            k_compression,
            vs_four_four
        );
        println!(
            "cpu_mixed_decode: iters={} elapsed_ms={:.3} decodes_per_s={:.2} checksum={:.6e}",
            cfg.iters,
            elapsed.as_secs_f64() * 1000.0,
            decode_per_s,
            checksum
        );

        Ok(())
    }

    fn main_impl() -> Result<()> {
        let cfg = parse_args()?;
        std::env::set_var("CLR_KV_SPARSE_V_THRESH", cfg.sparse_v_thresh.to_string());

        if cfg.onebit_keys {
            return run_onebit_probe(&cfg);
        }

        let k_sidecar =
            load_codebook_sidecar(&cfg.gguf_prefix, cfg.head_dim, &cfg.k_kind, cfg.bits)?;
        let v_sidecar =
            load_codebook_sidecar(&cfg.gguf_prefix, cfg.head_dim, &cfg.v_kind, cfg.bits)?;
        let device = Device::new_metal(0).context("creating Metal device")?;
        let metal = device
            .as_metal_device()
            .context("selected device is not Metal")?;
        let kernels = PackedKvMetalKernels::new(metal, &k_sidecar.values, &v_sidecar.values)?;

        let packed_d = cfg.head_dim / 2;
        let q = make_q(cfg.n_kv, cfg.n_rep, cfg.head_dim);
        let k_codes = make_codes(cfg.seq_len, cfg.n_kv, packed_d, 1);
        let v_codes = make_codes(cfg.seq_len, cfg.n_kv, packed_d, 2);
        let k_scales = make_scales(cfg.seq_len, cfg.n_kv, 1);
        let v_scales = make_scales(cfg.seq_len, cfg.n_kv, 2);

        let q_t = Tensor::from_vec(q.clone(), (cfg.n_kv, cfg.n_rep, cfg.head_dim), &device)?;
        let k_codes_t =
            Tensor::from_vec(k_codes.clone(), (cfg.seq_len, cfg.n_kv, packed_d), &device)?;
        let v_codes_t =
            Tensor::from_vec(v_codes.clone(), (cfg.seq_len, cfg.n_kv, packed_d), &device)?;
        let k_scales_t = Tensor::from_vec(k_scales.clone(), (cfg.seq_len, cfg.n_kv), &device)?
            .to_dtype(DType::F16)?;
        let v_scales_t = Tensor::from_vec(v_scales.clone(), (cfg.seq_len, cfg.n_kv), &device)?
            .to_dtype(DType::F16)?;

        let scores = kernels.score(&q_t, &k_codes_t, &k_scales_t)?;
        let probs = kernels.softmax_scores(&scores)?;
        let two_stage = kernels.apply_values(&probs, &v_codes_t, &v_scales_t)?;
        let fused = kernels.softmax_apply_values(&scores, &v_codes_t, &v_scales_t)?;
        let combined_codes = Tensor::stack(&[&k_codes_t, &v_codes_t], 1)?;
        let combined_scales = Tensor::stack(&[&k_scales_t, &v_scales_t], 1)?;
        let single_pass = kernels.decode(&q_t, &combined_codes, &combined_scales)?;

        let reference = cpu_reference(
            &q,
            &k_codes,
            &v_codes,
            &k_scales,
            &v_scales,
            &k_sidecar.values,
            &v_sidecar.values,
            &cfg,
        );
        let two_stage = flatten3(two_stage.to_device(&Device::Cpu)?.to_vec3::<f32>()?);
        let fused = flatten3(fused.to_device(&Device::Cpu)?.to_vec3::<f32>()?);
        let single_pass = flatten3(single_pass.to_device(&Device::Cpu)?.to_vec3::<f32>()?);

        let reference_vs_two_stage = max_abs_diff(&reference, &two_stage);
        let reference_vs_fused = max_abs_diff(&reference, &fused);
        let reference_vs_single_pass = max_abs_diff(&reference, &single_pass);
        let two_stage_vs_single_pass = max_abs_diff(&two_stage, &single_pass);

        let start = Instant::now();
        let mut timed = None;
        for _ in 0..cfg.iters {
            timed = Some(kernels.decode(&q_t, &combined_codes, &combined_scales)?);
        }
        if let Some(tensor) = timed {
            let _ = tensor.to_device(&Device::Cpu)?.to_vec3::<f32>()?;
        }
        let elapsed = start.elapsed();
        let decode_per_s = if cfg.iters > 0 {
            cfg.iters as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };

        let f16_bytes_per_token = 2usize * cfg.n_kv * cfg.head_dim * std::mem::size_of::<f16>();
        let packed_code_bytes_per_token = 2usize * cfg.n_kv * packed_d;
        let packed_scale_bytes_per_token = 2usize * cfg.n_kv * std::mem::size_of::<f16>();
        let packed_bytes_per_token = packed_code_bytes_per_token + packed_scale_bytes_per_token;
        let compression = f16_bytes_per_token as f64 / packed_bytes_per_token as f64;

        println!("status: ok");
        println!("device: Metal");
        println!("gguf_prefix: {}", cfg.gguf_prefix.display());
        println!(
            "k_codebook: {} entries={} first={:.6} last={:.6}",
            k_sidecar.path.display(),
            k_sidecar.values.len(),
            k_sidecar.values.first().copied().unwrap_or_default(),
            k_sidecar.values.last().copied().unwrap_or_default()
        );
        println!(
            "v_codebook: {} entries={} first={:.6} last={:.6}",
            v_sidecar.path.display(),
            v_sidecar.values.len(),
            v_sidecar.values.first().copied().unwrap_or_default(),
            v_sidecar.values.last().copied().unwrap_or_default()
        );
        println!(
            "shape: seq_len={} n_kv={} n_rep={} head_dim={} bits={}",
            cfg.seq_len, cfg.n_kv, cfg.n_rep, cfg.head_dim, cfg.bits
        );
        println!(
            "diff: cpu_vs_two_stage={:.6e} cpu_vs_fused={:.6e} cpu_vs_single_pass={:.6e} two_stage_vs_single_pass={:.6e}",
            reference_vs_two_stage,
            reference_vs_fused,
            reference_vs_single_pass,
            two_stage_vs_single_pass
        );
        println!(
            "kv_bytes_per_token: f16={} packed={} compression={:.3}x",
            f16_bytes_per_token, packed_bytes_per_token, compression
        );
        println!(
            "single_pass_decode: iters={} elapsed_ms={:.3} decodes_per_s={:.2}",
            cfg.iters,
            elapsed.as_secs_f64() * 1000.0,
            decode_per_s
        );

        Ok(())
    }

    main_impl()
}
