#!/usr/bin/env python3
"""Export E4B text backbone in CLR packed format for Rust runtime testing.

Strips vision/audio towers, applies weight quant (quality config),
writes packed model + coherence hooks for runtime optimization testing.
"""
import json, math, sys, time, gc
from pathlib import Path
import torch
sys.path.insert(0, ".")

from clr_optimize.model_info import ModelInfo
from clr_optimize.calibration import load_calibration
from clr_optimize._utils import eval_loss
from clr_optimize.anatomy import scan as anatomy_scan
from clr_optimize.weights import quantize_weights
from clr_optimize.export_packed import export_packed


def strip_towers(model):
    removed = 0
    for name in ['vision_tower', 'audio_tower', 'embed_vision', 'embed_audio']:
        tower = getattr(model.model, name, None)
        if tower is not None:
            n = sum(p.numel() for p in tower.parameters())
            removed += n
            setattr(model.model, name, None)
    gc.collect()
    return removed


def remap_state_dict_to_llama(model):
    """Remap Gemma 4 text backbone weight names to LLaMA-compatible paths.

    Gemma 4: model.language_model.layers.X.self_attn.q_proj
    LLaMA:   model.layers.X.self_attn.q_proj

    This makes the packed model loadable by the Rust runtime's Llama path.
    """
    lang = model.model.language_model
    remap = {}

    # Embeddings
    remap["model.embed_tokens.weight"] = lang.embed_tokens.weight
    remap["model.norm.weight"] = lang.norm.weight

    # PLE (Per-Layer Embeddings) — critical for E4B
    if hasattr(lang, 'embed_tokens_per_layer') and lang.embed_tokens_per_layer is not None:
        remap["model.embed_tokens_per_layer.weight"] = lang.embed_tokens_per_layer.weight
    if hasattr(lang, 'per_layer_model_projection') and lang.per_layer_model_projection is not None:
        remap["model.per_layer_model_projection.weight"] = lang.per_layer_model_projection.weight
    if hasattr(lang, 'per_layer_projection_norm') and lang.per_layer_projection_norm is not None:
        remap["model.per_layer_projection_norm.weight"] = lang.per_layer_projection_norm.weight

    # Per-layer PLE gate/projection/norm/scalar
    for i, layer in enumerate(lang.layers):
        prefix = f"model.layers.{i}"
        if hasattr(layer, 'per_layer_input_gate') and layer.per_layer_input_gate is not None:
            remap[f"{prefix}.per_layer_input_gate.weight"] = layer.per_layer_input_gate.weight
        if hasattr(layer, 'per_layer_projection') and layer.per_layer_projection is not None:
            remap[f"{prefix}.per_layer_projection.weight"] = layer.per_layer_projection.weight
        if hasattr(layer, 'post_per_layer_input_norm') and layer.post_per_layer_input_norm is not None:
            remap[f"{prefix}.post_per_layer_input_norm.weight"] = layer.post_per_layer_input_norm.weight
        if hasattr(layer, 'layer_scalar') and layer.layer_scalar is not None:
            remap[f"{prefix}.layer_scalar"] = layer.layer_scalar

    # lm_head (may be tied)
    if hasattr(model, 'lm_head') and model.lm_head.weight.data_ptr() != lang.embed_tokens.weight.data_ptr():
        remap["lm_head.weight"] = model.lm_head.weight
    # else: tied, Rust runtime handles this

    # Layers
    for i, layer in enumerate(lang.layers):
        prefix = f"model.layers.{i}"

        # Norms
        remap[f"{prefix}.input_layernorm.weight"] = layer.input_layernorm.weight
        remap[f"{prefix}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight

        # Attention
        attn = layer.self_attn
        for proj in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            p = getattr(attn, proj, None)
            if p is not None:
                remap[f"{prefix}.self_attn.{proj}.weight"] = p.weight
        # QK-norm (Gemma 4 — critical for attention stability)
        for norm_name in ['q_norm', 'k_norm']:
            n = getattr(attn, norm_name, None)
            if n is not None and hasattr(n, 'weight'):
                remap[f"{prefix}.self_attn.{norm_name}.weight"] = n.weight

        # MLP
        mlp = layer.mlp
        for proj in ['gate_proj', 'up_proj', 'down_proj']:
            p = getattr(mlp, proj, None)
            if p is not None:
                remap[f"{prefix}.mlp.{proj}.weight"] = p.weight

    return remap


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-4-E4B"
    out_dir = Path("../out/e4b-clr-phone")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("=" * 70)
    print("EXPORT E4B TEXT BACKBONE → CLR PACKED")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)
    model.eval()

    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=32, n_eval=16, seed=42)

    base_loss = eval_loss(model, eval_batches, device)
    print(f"  Baseline: {base_loss:.4f}")

    # Strip towers
    stripped = strip_towers(model)
    print(f"  Stripped towers: {stripped/1e6:.0f}M params")

    # Anatomy scan (needed for weight quant + coherence hooks)
    info = ModelInfo(model)
    anatomy = anatomy_scan(model, info, cal_batches, device)
    print(f"  Dead heads: {len(anatomy.dead_heads)}/{info.n_heads * info.n_layers}")

    # Weight quantization (quality config — auto bits)
    wq = quantize_weights(model, info, cal_batches, eval_batches, device,
                          anatomy=anatomy, min_bits=0)
    final_loss = eval_loss(model, eval_batches, device)
    print(f"  Post-wquant: {final_loss:.4f} (d={final_loss - base_loss:+.4f}) [eff={wq.effective_bits}b]")

    # Build coherence hooks
    dead_heads_map = {}
    for h in anatomy.dead_heads:
        key = str(h["layer"])
        if key not in dead_heads_map:
            dead_heads_map[key] = []
        dead_heads_map[key].append(h["head"])

    n_layers = info.n_layers
    runtime_hooks = {
        "kv_compression": {"bits": 4, "seed": 42},
        "coherence": {
            "dead_heads": dead_heads_map,
            "early_exit_tau": round(info.model.config.text_config.hidden_size ** -0.5 * 0.96, 6)
                if hasattr(info.model.config, 'text_config')
                else round(info.model.config.hidden_size ** -0.5 * 0.96, 6),
            "early_exit_min_layer": n_layers // 3,
            "draft_layers": n_layers // 3,
            "spec_tokens": 4,
        },
    }

    # Build LLaMA-compatible config.json
    tc = model.config.text_config if hasattr(model.config, 'text_config') else model.config
    llama_config = {
        "model_type": "llama",  # tell Rust runtime to use Llama path
        "hidden_size": tc.hidden_size,
        "intermediate_size": tc.intermediate_size,
        "num_hidden_layers": tc.num_hidden_layers,
        "num_attention_heads": tc.num_attention_heads,
        "num_key_value_heads": tc.num_key_value_heads,
        "head_dim": tc.head_dim,
        "vocab_size": tc.vocab_size,
        "max_position_embeddings": tc.max_position_embeddings,
        "rms_norm_eps": getattr(tc, 'rms_norm_eps', 1e-6),
        "rope_theta": getattr(tc, 'rope_theta', getattr(tc, 'rope_base', 10000.0)),
        "tie_word_embeddings": True,
        "hidden_size_per_layer_input": getattr(tc, 'hidden_size_per_layer_input', 0),
    }

    # Export
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    (out_dir / "config.json").write_text(json.dumps(llama_config, indent=2))
    print(f"  Config: {out_dir / 'config.json'}")

    # Save runtime hooks
    (out_dir / "runtime_hooks.json").write_text(json.dumps(runtime_hooks, indent=2))
    print(f"  Hooks: {out_dir / 'runtime_hooks.json'}")

    # Save tokenizer
    tokenizer.save_pretrained(out_dir)
    print(f"  Tokenizer saved")

    # Remap weights to LLaMA paths and save as safetensors
    print("  Remapping weights to LLaMA paths...")
    weight_map = remap_state_dict_to_llama(model)

    from safetensors.torch import save_file
    print(f"  Saving {len(weight_map)} tensors as safetensors...")
    save_file(weight_map, str(out_dir / "model.safetensors"))

    # CLR meta
    clr_meta = {
        "pipeline_version": "2.0",
        "source_model": model_id,
        "tau": round(0.96 / (tc.hidden_size ** 0.5), 6),
        "stages_applied": "wquant,kv",
        "dead_heads": len(anatomy.dead_heads),
        "effective_bits": wq.effective_bits,
        "baseline_loss": round(base_loss, 4),
        "final_loss": round(final_loss, 4),
    }
    (out_dir / "clr_meta.json").write_text(json.dumps(clr_meta, indent=2))

    print(f"\n  Exported to: {out_dir}")
    print(f"  Files: config.json, runtime_hooks.json, tokenizer.json, clr_meta.json, model_packed.*")
    print(f"  Ready for: cargo run --release -- {out_dir}")


if __name__ == "__main__":
    main()
