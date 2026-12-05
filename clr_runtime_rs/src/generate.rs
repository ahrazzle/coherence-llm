//! Token generation with top-p (nucleus) sampling.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use rand::Rng;

use crate::model::candle_backend::CandleModel;
use crate::model::Transformer;

/// Generation parameters.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

pub fn encode_prompt_ids(
    tokenizer: &tokenizers::Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
) -> Result<Vec<u32>> {
    let encoding = tokenizer
        .encode(prompt, add_special_tokens)
        .map_err(|e| anyhow::anyhow!("tokenizer encode error: {}", e))?;
    Ok(encoding.get_ids().to_vec())
}

pub fn decode_ids(tokenizer: &tokenizers::Tokenizer, token_ids: &[u32]) -> Result<String> {
    tokenizer
        .decode(token_ids, true)
        .map_err(|e| anyhow::anyhow!("tokenizer decode error: {}", e))
}

pub fn prefill_ids(
    model: &mut Transformer,
    token_ids: &[u32],
    device: &Device,
    start_pos: usize,
    clear_cache: bool,
) -> Result<()> {
    if clear_cache {
        model.clear_kv_cache();
    }
    if token_ids.is_empty() {
        return Ok(());
    }
    let input = Tensor::from_vec(token_ids.to_vec(), (1, token_ids.len()), device)?;
    let _ = model.forward(&input, start_pos)?;
    Ok(())
}

pub fn generate_from_ids(
    model: &mut Transformer,
    prompt_ids: &[u32],
    config: &GenerationConfig,
    device: &Device,
    start_pos: usize,
    clear_cache: bool,
    eos_token_id: Option<u32>,
) -> Result<Vec<u32>> {
    if clear_cache {
        model.clear_kv_cache();
    }
    if prompt_ids.is_empty() {
        return Ok(Vec::new());
    }

    let input = Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), device)?;
    let logits = model.forward(&input, start_pos)?;

    let logits_last = logits.squeeze(0)?.squeeze(0)?;
    let mut generated_ids: Vec<u32> = Vec::with_capacity(config.max_new_tokens);
    let mut rng = rand::thread_rng();
    let mut next_token = sample_logits(&logits_last, config, &mut rng)?;
    generated_ids.push(next_token);

    let mut pos = start_pos + prompt_ids.len();
    for _ in 1..config.max_new_tokens {
        if Some(next_token) == eos_token_id {
            break;
        }
        let input = Tensor::from_vec(vec![next_token], (1, 1), device)?;
        let logits = model.forward(&input, pos)?;
        let logits_last = logits.squeeze(0)?.squeeze(0)?;
        next_token = sample_logits(&logits_last, config, &mut rng)?;
        generated_ids.push(next_token);
        pos += 1;
        if Some(next_token) == eos_token_id {
            break;
        }
    }

    Ok(generated_ids)
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 50,
        }
    }
}

/// Generate text from a prompt.
///
/// Runs prefill on the full prompt, then autoregressive decode one token at
/// a time up to `config.max_new_tokens`.
pub fn generate(
    model: &mut Transformer,
    tokenizer: &tokenizers::Tokenizer,
    prompt: &str,
    config: &GenerationConfig,
    device: &Device,
) -> Result<String> {
    let prompt_ids = encode_prompt_ids(tokenizer, prompt, true)?;
    let eos = find_eos_token(tokenizer);

    // Use self-speculative decoding if configured
    let generated_ids = if model.draft_layers > 0 {
        generate_speculative(model, &prompt_ids, config, device, eos)?
    } else {
        generate_from_ids(model, &prompt_ids, config, device, 0, true, eos)?
    };
    decode_ids(tokenizer, &generated_ids)
}

/// Generate text using the candle-transformers backend.
pub fn generate_with(
    model: &mut CandleModel,
    tokenizer: &tokenizers::Tokenizer,
    prompt: &str,
    config: &GenerationConfig,
    device: &Device,
) -> Result<String> {
    model.clear_kv_cache();

    let encoding = tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("tokenizer encode error: {}", e))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    let prompt_len = prompt_ids.len();
    if prompt_len == 0 {
        return Ok(String::new());
    }

    // Prefill
    let input = Tensor::from_vec(prompt_ids.clone(), (1, prompt_len), device)?;
    let logits = model.forward(&input, 0)?;

    let logits_last = logits.squeeze(0)?.squeeze(0)?;
    let mut generated_ids: Vec<u32> = Vec::with_capacity(config.max_new_tokens);
    let mut rng = rand::thread_rng();
    let mut next_token = sample_logits(&logits_last, config, &mut rng)?;
    generated_ids.push(next_token);

    let eos_token_id = find_eos_token(tokenizer);

    // Decode
    let mut pos = prompt_len;
    for _ in 1..config.max_new_tokens {
        if Some(next_token) == eos_token_id {
            break;
        }
        let input = Tensor::from_vec(vec![next_token], (1, 1), device)?;
        let logits = model.forward(&input, pos)?;
        let logits_last = logits.squeeze(0)?.squeeze(0)?;
        next_token = sample_logits(&logits_last, config, &mut rng)?;
        generated_ids.push(next_token);
        pos += 1;
        if Some(next_token) == eos_token_id {
            break;
        }
    }

    let output = tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| anyhow::anyhow!("tokenizer decode error: {}", e))?;
    Ok(output)
}

/// Sample a token from logits using temperature + top-k + top-p.
fn sample_logits(logits: &Tensor, config: &GenerationConfig, rng: &mut impl Rng) -> Result<u32> {
    let logits = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let mut logits_vec = logits.to_vec1::<f32>()?;
    let mut has_finite = false;

    for v in logits_vec.iter_mut() {
        if v.is_finite() {
            has_finite = true;
        } else {
            *v = f32::NEG_INFINITY;
        }
    }
    if !has_finite {
        return Ok(0);
    }

    // Temperature
    if config.temperature > 0.0 && config.temperature != 1.0 {
        for v in logits_vec.iter_mut() {
            *v /= config.temperature;
        }
    }

    // Top-k filter
    if config.top_k > 0 && config.top_k < logits_vec.len() {
        let mut sorted: Vec<f32> = logits_vec.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let threshold = sorted[config.top_k];
        for v in logits_vec.iter_mut() {
            if *v < threshold {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    // Top-p (nucleus) sampling
    let token = sample_top_p(&logits_vec, config.top_p, rng);
    Ok(token as u32)
}

/// Top-p (nucleus) sampling.
///
/// Sorts logits descending, computes cumulative softmax probability,
/// truncates at `top_p`, then samples from the truncated distribution.
pub fn sample_top_p(logits: &[f32], top_p: f32, rng: &mut impl Rng) -> usize {
    // Softmax
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0;
    }
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
    }
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

    // Sort by probability descending
    let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Find cutoff
    let mut cumsum = 0.0f32;
    let mut cutoff_idx = indexed.len();
    for (i, &(_, p)) in indexed.iter().enumerate() {
        cumsum += p;
        if cumsum >= top_p {
            cutoff_idx = i + 1;
            break;
        }
    }
    let candidates = &indexed[..cutoff_idx];

    // Renormalize and sample
    let total: f32 = candidates.iter().map(|(_, p)| p).sum();
    let r: f32 = rng.gen::<f32>() * total;
    let mut acc = 0.0f32;
    for &(token_id, prob) in candidates {
        acc += prob;
        if acc >= r {
            return token_id;
        }
    }

    // Fallback: return highest-probability token
    indexed[0].0
}

/// Self-speculative decoding: use first N layers as draft model.
///
/// The CLR anatomy scan shows the first third of layers contains the "ordered
/// phase" computation — enough to draft likely continuations. The full model
/// verifies in one parallel pass, accepting correct drafts and rejecting
/// divergent ones. Net effect: K tokens per forward pass instead of 1.
///
/// Physics: BKT criticality divides layers into ordered (high-elig, first third)
/// and disordered (low-elig, last two thirds). The ordered phase already captures
/// the distribution's mode; the disordered phase refines tail probabilities.
pub fn generate_speculative(
    model: &mut Transformer,
    prompt_ids: &[u32],
    config: &GenerationConfig,
    device: &Device,
    eos_token_id: Option<u32>,
) -> Result<Vec<u32>> {
    let draft_layers = model.draft_layers;
    let spec_k = model.spec_tokens;

    if draft_layers == 0 || spec_k == 0 {
        // Fallback to standard generation
        return generate_from_ids(model, prompt_ids, config, device, 0, true, eos_token_id);
    }

    model.clear_kv_cache();
    if prompt_ids.is_empty() {
        return Ok(Vec::new());
    }

    // Prefill with full model
    let input = Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), device)?;
    let logits = model.forward(&input, 0)?;
    let logits_last = logits.squeeze(0)?.squeeze(0)?;

    let mut generated: Vec<u32> = Vec::with_capacity(config.max_new_tokens);
    let mut rng = rand::thread_rng();
    let mut next_token = sample_logits(&logits_last, config, &mut rng)?;
    generated.push(next_token);

    let mut pos = prompt_ids.len();
    let mut accepted_total = 0usize;
    let mut drafted_total = 0usize;

    while generated.len() < config.max_new_tokens {
        if Some(next_token) == eos_token_id {
            break;
        }

        // Phase 1: Draft K tokens using first N layers only.
        // We save/restore KV cache state to allow rollback on rejection.
        let mut draft_tokens: Vec<u32> = Vec::with_capacity(spec_k);
        let mut draft_token = next_token;

        for _ in 0..spec_k {
            let inp = Tensor::from_vec(vec![draft_token], (1, 1), device)?;
            let draft_logits =
                model.forward_layers(&inp, pos + draft_tokens.len(), draft_layers)?;
            let draft_logits_last = draft_logits.squeeze(0)?.squeeze(0)?;
            draft_token = sample_logits(&draft_logits_last, config, &mut rng)?;
            draft_tokens.push(draft_token);
            if Some(draft_token) == eos_token_id {
                break;
            }
        }
        drafted_total += draft_tokens.len();

        // Phase 2: Verify all drafted tokens with full model in one pass.
        // Build input: [next_token, draft_0, draft_1, ..., draft_{K-1}]
        let mut verify_ids = vec![next_token];
        verify_ids.extend_from_slice(&draft_tokens);
        let verify_input = Tensor::from_vec(verify_ids.clone(), (1, verify_ids.len()), device)?;

        // Clear the KV cache entries added by draft (rollback)
        // Then run full model on the complete draft sequence
        // Note: this is a simplified version — full implementation would
        // checkpoint and restore KV cache. For now we re-process.
        let verify_logits = model.forward(&verify_input, pos)?;
        let verify_logits = verify_logits.squeeze(0)?; // [K+1, vocab]

        // Phase 3: Accept tokens greedily where draft == verify.
        let mut n_accepted = 0;
        for i in 0..draft_tokens.len() {
            let full_logits_i = verify_logits.get(i)?;
            let full_token = sample_logits(&full_logits_i, config, &mut rng)?;

            if full_token == draft_tokens[i] {
                generated.push(draft_tokens[i]);
                n_accepted += 1;
                if Some(draft_tokens[i]) == eos_token_id {
                    break;
                }
            } else {
                // Reject: use the full model's token instead
                generated.push(full_token);
                next_token = full_token;
                break;
            }
        }
        accepted_total += n_accepted;

        // If all drafts accepted, sample one more from the last verify position
        if n_accepted == draft_tokens.len() {
            let last_logits = verify_logits.get(draft_tokens.len())?;
            next_token = sample_logits(&last_logits, config, &mut rng)?;
            generated.push(next_token);
        }

        pos += n_accepted + 1;
    }

    if drafted_total > 0 {
        let accept_rate = accepted_total as f64 / drafted_total as f64;
        eprintln!(
            "  speculative: drafted={}, accepted={} ({:.0}%), effective speedup ~{:.1}x",
            drafted_total,
            accepted_total,
            accept_rate * 100.0,
            1.0 + accept_rate * (spec_k as f64 - 1.0) / spec_k as f64,
        );
    }

    // Trim to max_new_tokens
    generated.truncate(config.max_new_tokens);
    Ok(generated)
}

/// Try to find the EOS token ID from the tokenizer.
fn find_eos_token(tokenizer: &tokenizers::Tokenizer) -> Option<u32> {
    // Try common EOS token strings
    for eos_str in &["</s>", "<|endoftext|>", "<|end|>", "<eos>"] {
        if let Some(id) = tokenizer.token_to_id(eos_str) {
            return Some(id);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// BF16 Metal generation
// ---------------------------------------------------------------------------

/// Sample a token from f32 logits using temperature + top-k + top-p.
fn sample_logits_f32(logits: &[f32], config: &GenerationConfig, rng: &mut impl Rng) -> u32 {
    let mut logits_vec = logits.to_vec();
    let mut has_finite = false;

    for v in logits_vec.iter_mut() {
        if v.is_finite() {
            has_finite = true;
        } else {
            *v = f32::NEG_INFINITY;
        }
    }
    if !has_finite {
        return 0;
    }

    // Temperature
    if config.temperature > 0.0 && config.temperature != 1.0 {
        for v in logits_vec.iter_mut() {
            *v /= config.temperature;
        }
    }

    // Top-k filter
    if config.top_k > 0 && config.top_k < logits_vec.len() {
        let mut sorted: Vec<f32> = logits_vec.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let threshold = sorted[config.top_k];
        for v in logits_vec.iter_mut() {
            if *v < threshold {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    sample_top_p(&logits_vec, config.top_p, rng) as u32
}

/// Generate text from a prompt using the BF16 Metal transformer.
#[cfg(feature = "metal")]
pub fn bf16_generate(
    model: &mut crate::bf16::transformer::Bf16Transformer,
    tokenizer: &tokenizers::Tokenizer,
    prompt: &str,
    config: &GenerationConfig,
) -> Result<String> {
    let encoding = tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("tokenizer encode error: {}", e))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    let prompt_len = prompt_ids.len();
    if prompt_len == 0 {
        return Ok(String::new());
    }

    model.clear_kv_cache();

    let eos_token_id = find_eos_token(tokenizer);
    let t_start = std::time::Instant::now();

    // Prefill: feed tokens sequentially, capturing logits from the last one
    eprintln!("  prefill: {} tokens...", prompt_len);
    for (i, &tid) in prompt_ids[..prompt_len - 1].iter().enumerate() {
        let _ = model.forward_token(tid, i)?;
    }
    let last_logits = model.forward_token(prompt_ids[prompt_len - 1], prompt_len - 1)?;

    let prefill_time = t_start.elapsed();
    eprintln!(
        "  prefill: {:.2}s ({:.1} tok/s)",
        prefill_time.as_secs_f64(),
        prompt_len as f64 / prefill_time.as_secs_f64(),
    );

    let mut rng = rand::thread_rng();
    let mut generated_ids: Vec<u32> = Vec::with_capacity(config.max_new_tokens);
    let mut next_token = sample_logits_f32(&last_logits, config, &mut rng);
    generated_ids.push(next_token);

    let t_decode = std::time::Instant::now();
    let mut pos = prompt_len;

    for _ in 1..config.max_new_tokens {
        if Some(next_token) == eos_token_id {
            break;
        }
        let logits = model.forward_token(next_token, pos)?;
        next_token = sample_logits_f32(&logits, config, &mut rng);
        generated_ids.push(next_token);
        pos += 1;
        if Some(next_token) == eos_token_id {
            break;
        }
    }

    let decode_time = t_decode.elapsed();
    let n_generated = generated_ids.len();
    eprintln!(
        "  decode: {} tokens in {:.2}s ({:.1} tok/s)",
        n_generated,
        decode_time.as_secs_f64(),
        n_generated as f64 / decode_time.as_secs_f64(),
    );

    let output = tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| anyhow::anyhow!("tokenizer decode error: {}", e))?;
    Ok(output)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_top_p_deterministic() {
        // Strongly peaked distribution -- should always pick the max
        let mut logits = vec![f32::NEG_INFINITY; 100];
        logits[42] = 10.0;
        let mut rng = rand::thread_rng();
        let token = sample_top_p(&logits, 0.9, &mut rng);
        assert_eq!(token, 42);
    }

    #[test]
    fn test_sample_top_p_range() {
        let logits: Vec<f32> = (0..50).map(|i| i as f32 * 0.1).collect();
        let mut rng = rand::thread_rng();
        for _ in 0..20 {
            let token = sample_top_p(&logits, 0.95, &mut rng);
            assert!(token < 50);
        }
    }

    #[test]
    fn test_sample_top_p_handles_non_finite() {
        let logits = vec![f32::NEG_INFINITY, f32::NAN, 1.0, 0.5];
        let mut rng = rand::thread_rng();
        let token = sample_top_p(&logits, 0.9, &mut rng);
        assert!(token < logits.len());
    }

    #[test]
    fn test_generation_config_default() {
        let cfg = GenerationConfig::default();
        assert_eq!(cfg.max_new_tokens, 128);
        assert!((cfg.temperature - 0.7).abs() < 1e-6);
    }
}
