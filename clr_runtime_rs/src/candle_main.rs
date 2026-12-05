//! Alternative entry point using candle-transformers backend.
//! Uses battle-tested model implementations instead of custom code.
//!
//! Usage: clr-run-candle MODEL_PATH [--prompt "..."] [--max-tokens N] [--interactive]

use anyhow::{Context, Result};
use candle_core::Device;
use std::io::{self, BufRead, Write};

use clr_runtime::generate::{generate_with, GenerationConfig};
use clr_runtime::model::candle_backend::CandleModel;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        eprintln!("clr-run-candle: CLR runtime using candle-transformers backend");
        eprintln!();
        eprintln!("usage: clr-run-candle MODEL_PATH [OPTIONS]");
        eprintln!();
        eprintln!("options:");
        eprintln!("  --prompt \"...\"      generate from prompt");
        eprintln!("  --max-tokens N      max new tokens (default: 128)");
        eprintln!("  --temperature F     sampling temperature (default: 0.7)");
        eprintln!("  --top-p F           nucleus sampling threshold (default: 0.9)");
        eprintln!("  --interactive       interactive chat loop");
        return Ok(());
    }

    let model_path = &args[1];
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 128;
    let mut interactive = false;
    let mut temperature: f32 = 0.7;
    let mut top_p: f32 = 0.9;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt = Some(args.get(i).cloned().unwrap_or_default());
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(128);
            }
            "--temperature" => {
                i += 1;
                temperature = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.7);
            }
            "--top-p" => {
                i += 1;
                top_p = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.9);
            }
            "--interactive" => {
                interactive = true;
            }
            other => {
                eprintln!("unknown: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let device = select_device();
    eprintln!("device: {:?}", device);

    eprintln!("loading model from {}...", model_path);
    let mut model = CandleModel::load(model_path, &device)
        .with_context(|| format!("loading model from {}", model_path))?;
    model.summary();

    let tokenizer_path = std::path::Path::new(model_path).join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {}", e))?;

    let gen_config = GenerationConfig {
        max_new_tokens: max_tokens,
        temperature,
        top_p,
        top_k: 50,
    };

    if interactive {
        eprintln!("interactive mode (type 'quit' to exit)");
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        loop {
            print!("> ");
            stdout.flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if line == "quit" || line == "exit" {
                break;
            }
            let output = generate_with(&mut model, &tokenizer, line, &gen_config, &device)?;
            println!("{}", output);
            model.clear_kv_cache();
        }
    } else if let Some(p) = prompt {
        let output = generate_with(&mut model, &tokenizer, &p, &gen_config, &device)?;
        println!("{}", output);
    } else {
        eprintln!("no --prompt or --interactive, showing model stats only");
    }

    Ok(())
}

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(d) = Device::new_cuda(0) {
            return d;
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(d) = Device::new_metal(0) {
            return d;
        }
    }
    Device::Cpu
}
