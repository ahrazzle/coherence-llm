use anyhow::{Context, Result};
use candle_core::Device;
use std::io::{self, BufRead, Write};

use clr_runtime::generate::{generate, GenerationConfig};
use clr_runtime::model::Transformer;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_usage();
        return Ok(());
    }

    let model_path = &args[1];

    // Parse flags
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 128;
    let mut interactive = false;
    let mut temperature: f32 = 0.7;
    let mut top_p: f32 = 0.9;
    let mut use_bf16 = false;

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
            "--bf16" => {
                use_bf16 = true;
            }
            other => {
                eprintln!("unknown flag: {}", other);
                print_usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let gen_config = GenerationConfig {
        max_new_tokens: max_tokens,
        temperature,
        top_p,
        top_k: 50,
    };

    // BF16 Metal path
    #[cfg(feature = "metal")]
    if use_bf16 {
        return run_bf16(model_path, prompt, interactive, &gen_config);
    }
    #[cfg(not(feature = "metal"))]
    if use_bf16 {
        anyhow::bail!("--bf16 requires the 'metal' feature (Apple Silicon only)");
    }

    // Standard candle path
    let device = select_device();
    eprintln!("device: {:?}", device);

    eprintln!("loading model from {}...", model_path);
    let mut model = Transformer::load(model_path, &device)
        .with_context(|| format!("loading model from {}", model_path))?;
    model.summary();

    let tokenizer_path = std::path::Path::new(model_path).join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {}", e))?;

    if interactive {
        run_interactive(&mut model, &tokenizer, &gen_config, &device)?;
    } else if let Some(p) = prompt {
        let output = generate(&mut model, &tokenizer, &p, &gen_config, &device)?;
        println!("{}", output);
    } else {
        eprintln!("no --prompt or --interactive specified, showing model stats only");
    }

    Ok(())
}

/// Run the BF16 Metal pipeline.
#[cfg(feature = "metal")]
fn run_bf16(
    model_path: &str,
    prompt: Option<String>,
    interactive: bool,
    gen_config: &GenerationConfig,
) -> Result<()> {
    use clr_runtime::generate::bf16_generate;

    eprintln!("loading model from {} (BF16 Metal)...", model_path);
    let mut model = clr_runtime::bf16::transformer::Bf16Transformer::load(model_path)?;
    model.summary();

    let tokenizer_path = std::path::Path::new(model_path).join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {}", e))?;

    if interactive {
        run_bf16_interactive(&mut model, &tokenizer, gen_config)?;
    } else if let Some(p) = prompt {
        let output = bf16_generate(&mut model, &tokenizer, &p, gen_config)?;
        println!("{}", output);
    } else {
        eprintln!("no --prompt or --interactive specified, showing model stats only");
    }

    Ok(())
}

/// Interactive loop for BF16 Metal.
#[cfg(feature = "metal")]
fn run_bf16_interactive(
    model: &mut clr_runtime::bf16::transformer::Bf16Transformer,
    tokenizer: &tokenizers::Tokenizer,
    config: &GenerationConfig,
) -> Result<()> {
    use clr_runtime::generate::bf16_generate;

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    eprintln!("interactive mode — BF16 Metal (type 'quit' to exit, 'clear' to reset context)");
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
        if line == "clear" {
            model.clear_kv_cache();
            eprintln!("(context cleared)");
            continue;
        }

        let output = bf16_generate(model, tokenizer, line, config)?;
        println!("{}", output);
        model.clear_kv_cache();
    }

    Ok(())
}

fn run_interactive(
    model: &mut Transformer,
    tokenizer: &tokenizers::Tokenizer,
    config: &GenerationConfig,
    device: &Device,
) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    eprintln!("interactive mode (type 'quit' to exit, 'clear' to reset context)");
    loop {
        print!("> ");
        stdout.flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break; // EOF
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "quit" || line == "exit" {
            break;
        }
        if line == "clear" {
            model.clear_kv_cache();
            eprintln!("(context cleared)");
            continue;
        }

        let output = generate(model, tokenizer, line, config, device)?;
        println!("{}", output);
        // Clear cache between turns for simplicity
        model.clear_kv_cache();
    }

    Ok(())
}

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(device) = Device::new_cuda(0) {
            return device;
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(device) = Device::new_metal(0) {
            return device;
        }
    }
    Device::Cpu
}

fn print_usage() {
    eprintln!("clr-run: CLR-optimized transformer runtime");
    eprintln!();
    eprintln!("usage: clr-run MODEL_PATH [OPTIONS]");
    eprintln!();
    eprintln!("options:");
    eprintln!("  --prompt \"...\"      generate from prompt");
    eprintln!("  --max-tokens N      max new tokens (default: 128)");
    eprintln!("  --temperature F     sampling temperature (default: 0.7)");
    eprintln!("  --top-p F           nucleus sampling threshold (default: 0.9)");
    eprintln!("  --interactive       interactive chat loop");
    eprintln!("  --bf16              use native BF16 Metal runtime (Apple Silicon)");
}
