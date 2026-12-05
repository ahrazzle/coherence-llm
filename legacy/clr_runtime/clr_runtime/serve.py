"""Minimal OpenAI-compatible API server for CLR-optimized models."""

from __future__ import annotations


def serve_model(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    device: str = "auto",
    dtype: str = "auto",
):
    """Start a FastAPI server with OpenAI-compatible endpoints.

    Requires: pip install clr-runtime[serve]
    """
    try:
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
        import uvicorn
    except ImportError:
        raise ImportError("Install serving dependencies: pip install clr-runtime[serve]")

    import json, time, torch
    from clr_runtime.loader import load_model

    model, tokenizer = load_model(model_path, device=device, dtype=dtype)
    dev = next(model.parameters()).device
    model_name = model_path.rstrip("/").split("/")[-1]

    app = FastAPI(title=f"CLR Runtime: {model_name}")

    @app.get("/v1/models")
    def list_models():
        return {"data": [{"id": model_name, "object": "model"}]}

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name, "device": str(dev)}

    @app.post("/v1/completions")
    async def completions(request: dict):
        prompt = request.get("prompt", "")
        max_tokens = request.get("max_tokens", 256)
        temperature = request.get("temperature", 0.7)

        inputs = tokenizer(prompt, return_tensors="pt").to(dev)
        t0 = time.time()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
                top_p=request.get("top_p", 0.9),
            )
        gen_time = time.time() - t0
        n_gen = output.shape[1] - inputs.input_ids.shape[1]
        text = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        return {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "model": model_name,
            "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": inputs.input_ids.shape[1],
                "completion_tokens": n_gen,
                "total_tokens": inputs.input_ids.shape[1] + n_gen,
            },
            "clr_stats": {
                "tokens_per_second": round(n_gen / max(gen_time, 0.001), 1),
                "generation_time_s": round(gen_time, 2),
            },
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: dict):
        messages = request.get("messages", [])
        max_tokens = request.get("max_tokens", 256)
        temperature = request.get("temperature", 0.7)

        # Format messages
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

        inputs = tokenizer(prompt, return_tensors="pt").to(dev)
        t0 = time.time()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
                top_p=request.get("top_p", 0.9),
            )
        gen_time = time.time() - t0
        n_gen = output.shape[1] - inputs.input_ids.shape[1]
        text = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length",
            }],
            "usage": {
                "prompt_tokens": inputs.input_ids.shape[1],
                "completion_tokens": n_gen,
                "total_tokens": inputs.input_ids.shape[1] + n_gen,
            },
            "clr_stats": {
                "tokens_per_second": round(n_gen / max(gen_time, 0.001), 1),
                "generation_time_s": round(gen_time, 2),
            },
        }

    print(f"\nStarting CLR Runtime server")
    print(f"  Model: {model_name}")
    print(f"  Device: {dev}")
    print(f"  Endpoints: http://{host}:{port}/v1/completions")
    print(f"             http://{host}:{port}/v1/chat/completions")
    print()
    uvicorn.run(app, host=host, port=port)
