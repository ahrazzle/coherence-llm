use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

#[derive(Debug, Clone)]
pub struct CodebookSidecar {
    pub path: PathBuf,
    pub head_dim: usize,
    pub kind: String,
    pub bits: usize,
    pub values: Vec<f32>,
}

pub fn normalize_codebook_kind(kind: &str) -> Result<&'static str> {
    match kind {
        "sig" | "signal" => Ok("sig"),
        "noise" => Ok("noise"),
        other => bail!("unknown codebook kind {other:?}; expected sig/signal or noise"),
    }
}

pub fn codebook_sidecar_path(
    gguf_prefix: &Path,
    head_dim: usize,
    kind: &str,
    bits: usize,
) -> Result<PathBuf> {
    let kind = normalize_codebook_kind(kind)?;
    Ok(PathBuf::from(format!(
        "{}.codebook.{head_dim}.{kind}.{bits}.bin",
        gguf_prefix.display()
    )))
}

pub fn load_codebook_sidecar(
    gguf_prefix: &Path,
    head_dim: usize,
    kind: &str,
    bits: usize,
) -> Result<CodebookSidecar> {
    if bits == 0 || bits > 16 {
        bail!("bits must be in 1..=16, got {bits}");
    }
    let kind = normalize_codebook_kind(kind)?;
    let path = codebook_sidecar_path(gguf_prefix, head_dim, kind, bits)?;
    let bytes =
        fs::read(&path).with_context(|| format!("reading codebook sidecar {}", path.display()))?;
    let expected_entries = 1usize << bits;
    let expected_bytes = expected_entries * std::mem::size_of::<f32>();
    if bytes.len() != expected_bytes {
        bail!(
            "codebook {} has {} bytes; expected {} bytes for {} entries at {} bits",
            path.display(),
            bytes.len(),
            expected_bytes,
            expected_entries,
            bits
        );
    }

    let values = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    if values.iter().any(|v| !v.is_finite()) {
        bail!("codebook {} contains non-finite centroids", path.display());
    }

    Ok(CodebookSidecar {
        path,
        head_dim,
        kind: kind.to_string(),
        bits,
        values,
    })
}
