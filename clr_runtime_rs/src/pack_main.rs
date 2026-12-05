//! clr-pack: Convert safetensors model to CLR packed format.
//!
//! Reads float16 safetensors, applies RHT weight quantization using the
//! fast Rust WHT implementation, packs to int8 with per-row scales.
//! Non-weight tensors (embeddings, norms) are kept as float16.
//!
//! Usage:
//!   clr-pack INPUT_DIR OUTPUT_DIR [--bits 5]
//!
//! The output directory will contain:
//!   model_packed.bin    - all tensors concatenated
//!   model_manifest.json - tensor metadata (offsets, shapes, dtypes)
//!   config.json, tokenizer.json, etc. - copied from input

use anyhow::{Context, Result};
use half::f16;
use safetensors::SafeTensors;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use clr_runtime::quantize::tq3;

#[derive(Serialize)]
struct PackedManifest {
    format: String,
    n_tensors: usize,
    n_weight_matrices: usize,
    total_packed_bytes: usize,
    total_orig_bytes: usize,
    compression: f64,
    tensors: Vec<TensorEntry>,
}

#[derive(Serialize)]
struct TensorEntry {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    offset: usize,
    size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 3 || args[1] == "--help" || args[1] == "-h" {
        eprintln!("clr-pack: Convert safetensors to CLR packed format");
        eprintln!();
        eprintln!("usage: clr-pack INPUT_DIR OUTPUT_DIR [--bits N]");
        eprintln!();
        eprintln!("options:");
        eprintln!("  --bits N    quantization bits for weight matrices (default: 5)");
        eprintln!("              non-weight tensors (embeddings, norms) kept as float16");
        return Ok(());
    }

    let input_dir = Path::new(&args[1]);
    let output_dir = Path::new(&args[2]);

    let mut bits: usize = 5;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--bits" {
            i += 1;
            bits = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(5);
        }
        i += 1;
    }

    fs::create_dir_all(output_dir)?;

    eprintln!(
        "clr-pack: {} → {}",
        input_dir.display(),
        output_dir.display()
    );
    eprintln!("  weight bits: {}", bits);

    let t0 = Instant::now();

    // Find all safetensors files
    let mut st_files: Vec<_> = fs::read_dir(input_dir)?
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()?.to_str()? == "safetensors").then_some(p)
        })
        .collect();
    st_files.sort();

    if st_files.is_empty() {
        anyhow::bail!("no safetensors files in {}", input_dir.display());
    }
    eprintln!("  safetensors files: {}", st_files.len());

    // Build RHT codebook for the target bit width
    let codebook = tq3::build_rht_codebook(bits);
    eprintln!(
        "  codebook: {} levels for {}-bit",
        codebook.centroids.len(),
        bits
    );

    // Process all tensors
    let mut packed_data: Vec<u8> = Vec::new();
    let mut manifest_entries: Vec<TensorEntry> = Vec::new();
    let mut total_orig: usize = 0;
    let mut n_weight_matrices: usize = 0;

    for st_path in &st_files {
        let file_data = fs::read(st_path)?;
        let st = SafeTensors::deserialize(&file_data)
            .with_context(|| format!("parsing {}", st_path.display()))?;

        let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        names.sort();

        for name in &names {
            let tensor_view = st.tensor(name)?;
            let shape: Vec<usize> = tensor_view.shape().to_vec();
            let raw = tensor_view.data();

            let n_elements: usize = shape.iter().product();
            total_orig += n_elements * 2; // float16 = 2 bytes

            let is_2d_weight = shape.len() == 2 && shape[0] > 1 && shape[1] > 1;
            let is_norm_or_embed =
                name.contains("norm") || name.contains("embed") || name.contains("lm_head");

            if is_2d_weight && !is_norm_or_embed {
                // Weight matrix: RHT quantize to N-bit packed format
                let rows = shape[0];
                let cols = shape[1];

                // Convert float16 bytes to f32
                let f16_slice: &[f16] = bytemuck_cast_f16(raw);
                let f32_data: Vec<f32> = f16_slice.iter().map(|v| v.to_f32()).collect();

                // Full RHT: Hadamard rotation + Lloyd-Max codebook + bit packing
                let rht = tq3::quantize_rht(
                    &f32_data,
                    rows,
                    cols,
                    bits,
                    32,                            /* block_size */
                    42 + n_weight_matrices as u64, /* per-matrix seed */
                );

                // Packed indices
                let data_bytes = &rht.data;
                // Per-block scales as f32
                let scale_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        rht.scales.as_ptr() as *const u8,
                        rht.scales.len() * 4,
                    )
                };

                let rht_seed = 42 + n_weight_matrices as u64;
                let entry = TensorEntry {
                    name: name.clone(),
                    shape: shape.clone(),
                    dtype: format!("rht{}bit", bits),
                    offset: packed_data.len(),
                    size: data_bytes.len(),
                    scale_offset: Some(packed_data.len() + data_bytes.len()),
                    scale_size: Some(scale_bytes.len()),
                    seed: Some(rht_seed),
                };

                packed_data.extend_from_slice(data_bytes);
                packed_data.extend_from_slice(scale_bytes);
                manifest_entries.push(entry);
                n_weight_matrices += 1;
            } else {
                // Non-weight tensor: keep as float16
                let entry = TensorEntry {
                    name: name.clone(),
                    shape: shape.clone(),
                    dtype: "float16".to_string(),
                    offset: packed_data.len(),
                    size: raw.len(),
                    scale_offset: None,
                    scale_size: None,
                    seed: None,
                };

                packed_data.extend_from_slice(raw);
                manifest_entries.push(entry);
            }
        }

        eprintln!(
            "  {} — {} tensors processed ({:.1}s)",
            st_path.file_name().unwrap().to_string_lossy(),
            names.len(),
            t0.elapsed().as_secs_f64(),
        );
    }

    // Write packed binary
    let bin_path = output_dir.join("model_packed.bin");
    let mut bin_file = fs::File::create(&bin_path)?;
    bin_file.write_all(&packed_data)?;
    drop(bin_file);

    let total_packed = packed_data.len();
    drop(packed_data); // free memory

    // Write manifest
    let manifest = PackedManifest {
        format: format!("clr_packed_rht{}bit", bits),
        n_tensors: manifest_entries.len(),
        n_weight_matrices,
        total_packed_bytes: total_packed,
        total_orig_bytes: total_orig,
        compression: total_orig as f64 / total_packed as f64,
        tensors: manifest_entries,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(output_dir.join("model_manifest.json"), &manifest_json)?;

    // Copy non-model files
    let copy_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "generation_config.json",
        "clr_meta.json",
        "runtime_hooks.json",
        "added_tokens.json",
        "chat_template.jinja",
    ];
    for fname in &copy_files {
        let src = input_dir.join(fname);
        if src.exists() {
            fs::copy(&src, output_dir.join(fname))?;
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let compression = total_orig as f64 / total_packed as f64;

    eprintln!();
    eprintln!("Done in {:.1}s", elapsed);
    eprintln!("  Original:    {:.2} GB (float16)", total_orig as f64 / 1e9);
    eprintln!(
        "  Packed:      {:.2} GB (int8 + scales)",
        total_packed as f64 / 1e9
    );
    eprintln!("  Compression: {:.1}x", compression);
    eprintln!("  Weights:     {} matrices", n_weight_matrices);
    eprintln!("  Output:      {}", output_dir.display());

    Ok(())
}

/// Reinterpret a byte slice as f16 values.
fn bytemuck_cast_f16(bytes: &[u8]) -> &[f16] {
    assert!(bytes.len() % 2 == 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f16, bytes.len() / 2) }
}
