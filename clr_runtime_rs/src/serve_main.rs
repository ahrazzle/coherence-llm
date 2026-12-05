use anyhow::{Context, Result};
use candle_core::Device;
use rand::{distributions::Alphanumeric, Rng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use clr_runtime::generate::{
    decode_ids, encode_prompt_ids, generate, generate_from_ids, prefill_ids, GenerationConfig,
};
use clr_runtime::model::Transformer;

#[derive(Debug, Deserialize)]
struct GenerateRequest {
    prompt: String,
    session_id: Option<String>,
    reset: Option<bool>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
}

#[derive(Debug, Serialize)]
struct GenerateResponse {
    text: String,
    session_id: Option<String>,
    elapsed_ms: u128,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    session_tokens: Option<usize>,
}

#[derive(Debug, Serialize)]
struct HealthResponse<'a> {
    status: &'a str,
    model_path: &'a str,
    device: String,
    active_session: Option<String>,
    session_count: usize,
}

#[derive(Debug, Serialize)]
struct SessionResponse {
    session_id: String,
}

#[derive(Debug, Default)]
struct SessionState {
    token_ids: Vec<u32>,
}

#[derive(Debug, Default)]
struct SessionStore {
    active_session: Option<String>,
    sessions: HashMap<String, SessionState>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_usage();
        return Ok(());
    }

    let model_path = args[1].clone();
    let mut host = String::from("127.0.0.1");
    let mut port: u16 = 8080;
    let mut default_config = GenerationConfig::default();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                host = args.get(i).cloned().unwrap_or_else(|| host.clone());
            }
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(port);
            }
            "--max-tokens" => {
                i += 1;
                default_config.max_new_tokens = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(default_config.max_new_tokens);
            }
            "--temperature" => {
                i += 1;
                default_config.temperature = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(default_config.temperature);
            }
            "--top-p" => {
                i += 1;
                default_config.top_p = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(default_config.top_p);
            }
            "--top-k" => {
                i += 1;
                default_config.top_k = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(default_config.top_k);
            }
            other => {
                eprintln!("unknown flag: {}", other);
                print_usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let device = select_device();
    eprintln!("device: {:?}", device);
    eprintln!("loading model from {}...", model_path);
    let mut model = Transformer::load(&model_path, &device)
        .with_context(|| format!("loading model from {}", model_path))?;
    model.summary();

    let tokenizer_path = std::path::Path::new(&model_path).join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {}", e))?;

    let addr = format!("{host}:{port}");
    let server = Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("binding HTTP server on {}: {}", addr, e))?;
    eprintln!("warm server listening on http://{addr}");
    eprintln!("POST /generate with JSON {{\"prompt\":\"...\"}}");
    eprintln!("POST /session for a persistent warm session id");

    let mut session_store = SessionStore::default();

    for request in server.incoming_requests() {
        handle_request(
            request,
            &mut model,
            &tokenizer,
            &default_config,
            &device,
            &model_path,
            &mut session_store,
        );
    }

    Ok(())
}

fn handle_request(
    mut request: Request,
    model: &mut Transformer,
    tokenizer: &tokenizers::Tokenizer,
    default_config: &GenerationConfig,
    device: &Device,
    model_path: &str,
    session_store: &mut SessionStore,
) {
    let response = match handle_request_inner(
        &mut request,
        model,
        tokenizer,
        default_config,
        device,
        model_path,
        session_store,
    ) {
        Ok(response) => response,
        Err(err) => json_error(StatusCode(500), &format!("server error: {err:#}")),
    };
    let _ = request.respond(response);
}

fn handle_request_inner(
    request: &mut Request,
    model: &mut Transformer,
    tokenizer: &tokenizers::Tokenizer,
    default_config: &GenerationConfig,
    device: &Device,
    model_path: &str,
    session_store: &mut SessionStore,
) -> Result<Response<std::io::Cursor<Vec<u8>>>> {
    let response = match (request.method(), request.url()) {
        (&Method::Get, "/health") => {
            let body = serde_json::to_string(&HealthResponse {
                status: "ok",
                model_path,
                device: format!("{device:?}"),
                active_session: session_store.active_session.clone(),
                session_count: session_store.sessions.len(),
            })?;
            json_response(StatusCode(200), body)
        }
        (&Method::Post, "/session") => {
            let session_id = create_session_id();
            session_store
                .sessions
                .insert(session_id.clone(), SessionState::default());
            json_response(
                StatusCode(200),
                serde_json::to_string(&SessionResponse { session_id })?,
            )
        }
        (&Method::Post, "/generate") => {
            let mut body = String::new();
            request
                .as_reader()
                .read_to_string(&mut body)
                .context("reading request body")?;
            let req: GenerateRequest =
                serde_json::from_str(&body).context("parsing /generate JSON")?;
            if req.prompt.trim().is_empty() {
                return Ok(json_error(StatusCode(400), "prompt must not be empty"));
            }

            let config = GenerationConfig {
                max_new_tokens: req.max_tokens.unwrap_or(default_config.max_new_tokens),
                temperature: req.temperature.unwrap_or(default_config.temperature),
                top_p: req.top_p.unwrap_or(default_config.top_p),
                top_k: req.top_k.unwrap_or(default_config.top_k),
            };

            let started = Instant::now();
            let eos_token_id = find_eos_token(tokenizer);
            let (text, session_tokens) = if let Some(session_id) = req.session_id.clone() {
                let reset = req.reset.unwrap_or(false);
                if reset {
                    session_store
                        .sessions
                        .insert(session_id.clone(), SessionState::default());
                    session_store.active_session = Some(session_id.clone());
                    model.clear_kv_cache();
                } else if session_store.active_session.as_deref() != Some(session_id.as_str()) {
                    let replay_ids = session_store
                        .sessions
                        .get(&session_id)
                        .map(|state| state.token_ids.clone())
                        .unwrap_or_default();
                    model.clear_kv_cache();
                    prefill_ids(model, &replay_ids, device, 0, false)?;
                    session_store.active_session = Some(session_id.clone());
                }

                let existing_len = session_store
                    .sessions
                    .get(&session_id)
                    .map(|state| state.token_ids.len())
                    .unwrap_or(0);
                let prompt_ids = encode_prompt_ids(tokenizer, &req.prompt, existing_len == 0)?;
                if prompt_ids.is_empty() {
                    return Ok(json_error(StatusCode(400), "prompt encoded to zero tokens"));
                }
                let generated_ids = generate_from_ids(
                    model,
                    &prompt_ids,
                    &config,
                    device,
                    existing_len,
                    false,
                    eos_token_id,
                )?;
                let text = decode_ids(tokenizer, &generated_ids)?;
                let entry = session_store
                    .sessions
                    .entry(session_id.clone())
                    .or_default();
                entry.token_ids.extend_from_slice(&prompt_ids);
                entry.token_ids.extend_from_slice(&generated_ids);
                (text, Some(entry.token_ids.len()))
            } else {
                session_store.active_session = None;
                (
                    generate(model, tokenizer, &req.prompt, &config, device)?,
                    None,
                )
            };
            let response = GenerateResponse {
                text,
                session_id: req.session_id,
                elapsed_ms: started.elapsed().as_millis(),
                max_tokens: config.max_new_tokens,
                temperature: config.temperature,
                top_p: config.top_p,
                top_k: config.top_k,
                session_tokens,
            };
            json_response(StatusCode(200), serde_json::to_string(&response)?)
        }
        (&Method::Options, _) => empty_response(StatusCode(204)),
        _ => json_error(StatusCode(404), "not found"),
    };
    Ok(response)
}

fn json_response(status: StatusCode, body: String) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(body.into_bytes())
        .with_status_code(status)
        .with_header(json_header())
        .with_header(cors_header())
}

fn json_error(status: StatusCode, message: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    let body = serde_json::json!({ "error": message }).to_string();
    json_response(status, body)
}

fn empty_response(status: StatusCode) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(Vec::<u8>::new())
        .with_status_code(status)
        .with_header(cors_header())
}

fn json_header() -> Header {
    Header::from_bytes("Content-Type", "application/json").unwrap()
}

fn cors_header() -> Header {
    Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap()
}

fn create_session_id() -> String {
    rand::thread_rng()
        .sample_iter(&Alphanumeric)
        .take(16)
        .map(char::from)
        .collect()
}

fn find_eos_token(tokenizer: &tokenizers::Tokenizer) -> Option<u32> {
    for eos_str in &["</s>", "<|endoftext|>", "<|end|>", "<eos>"] {
        if let Some(id) = tokenizer.token_to_id(eos_str) {
            return Some(id);
        }
    }
    None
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
    eprintln!("clr-serve: warm HTTP server for CLR-optimized transformer models");
    eprintln!();
    eprintln!("usage: clr-serve MODEL_PATH [OPTIONS]");
    eprintln!();
    eprintln!("options:");
    eprintln!("  --host HOST         bind host (default: 127.0.0.1)");
    eprintln!("  --port PORT         bind port (default: 8080)");
    eprintln!("  --max-tokens N      default max new tokens (default: 128)");
    eprintln!("  --temperature F     default temperature (default: 0.7)");
    eprintln!("  --top-p F           default nucleus threshold (default: 0.9)");
    eprintln!("  --top-k N           default top-k (default: 50)");
}
