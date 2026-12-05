"""CLI entry points for clr-runtime."""

from __future__ import annotations
import click


@click.command("clr-serve")
@click.argument("model_path")
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000, type=int)
@click.option("--device", default="auto")
@click.option("--dtype", default="auto")
def serve_cmd(model_path, host, port, device, dtype):
    """Serve a CLR-optimized model with OpenAI-compatible API."""
    try:
        from clr_runtime.serve import serve_model
    except ImportError:
        click.echo("Serving requires: pip install clr-runtime[serve]")
        raise SystemExit(1)
    serve_model(model_path, host=host, port=port, device=device, dtype=dtype)


@click.command("clr-chat")
@click.argument("model_path")
@click.option("--device", default="auto")
@click.option("--dtype", default="auto")
@click.option("--max-tokens", default=512, type=int)
def chat_cmd(model_path, device, dtype, max_tokens):
    """Interactive chat with a CLR-optimized model."""
    from clr_runtime.loader import load_model
    import torch

    model, tokenizer = load_model(model_path, device=device, dtype=dtype)
    dev = next(model.parameters()).device

    print(f"\nModel loaded on {dev}. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if user_input.strip().lower() in ("quit", "exit", "q"):
            break

        inputs = tokenizer(user_input, return_tensors="pt").to(dev)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        response = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"Model: {response}\n")
