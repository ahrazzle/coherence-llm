"""Calibration data loading for CLR pipeline."""

from __future__ import annotations
import functools
import random
from pathlib import Path

import torch

from clr_optimize._constants import DEFAULT_SEQ_LEN, DEFAULT_N_CAL, DEFAULT_N_EVAL, DEFAULT_SEED
from clr_optimize.shannon_calibration import derive_sample_seed, isolated_rng


def _preserve_model_mode(function):
    @functools.wraps(function)
    def wrapped(model, *args, **kwargs):
        was_training = model.training
        try:
            return function(model, *args, **kwargs)
        finally:
            model.train(was_training)

    return wrapped


# Diverse prompt bank for self-distillation calibration.
# Spans the modes an instruction-tuned model was trained on: factual Q&A,
# explanation, reasoning/math, code, creative, conversation, summarization,
# task completion. Shuffle + repeat as needed to reach n_samples.
_SELF_DISTILL_PROMPTS: tuple[str, ...] = (
    # Factual / encyclopedic
    "What is the theory of general relativity?",
    "Explain how photosynthesis works in plants.",
    "Describe the process of evolution by natural selection.",
    "Who was Ada Lovelace and why is she historically important?",
    "What causes the aurora borealis?",
    "How does a transformer neural network work?",
    "What is the difference between weather and climate?",
    "Explain the Pythagorean theorem and when it applies.",
    # Explanation / tutorial
    "Explain Bayes' theorem with a simple example.",
    "Walk me through how DNS resolution works when I type a URL.",
    "Give a beginner's explanation of how a CPU executes instructions.",
    "Explain compound interest and how it differs from simple interest.",
    "How does a solar panel convert sunlight into electricity?",
    "Explain the concept of entropy in thermodynamics.",
    # Reasoning / math
    "If a train travels 60 mph for 2.5 hours, how far does it go?",
    "Solve for x: 3x + 7 = 22.",
    "A farmer has 17 sheep and all but 9 die. How many are left?",
    "What is 15% of 240?",
    "If I flip a fair coin 3 times, what's the probability of getting exactly 2 heads?",
    "Three friends split a bill of $84 equally. How much does each pay?",
    "What's the next number in the sequence 2, 4, 8, 16, 32, ...?",
    # Code
    "Write a Python function to compute the nth Fibonacci number.",
    "Give me a Python snippet that reads a CSV and prints row counts per column.",
    "Write a SQL query to find the top 5 customers by total purchase amount.",
    "Explain what this code does: [x**2 for x in range(10) if x % 2 == 0]",
    "Debug this: def add(a, b): return a - b",
    "Write a bash one-liner to count lines across all .py files in the current directory.",
    "How do I reverse a linked list in place in Python?",
    # Creative / writing
    "Write a short story about a robot learning to paint.",
    "Compose a haiku about autumn.",
    "Write a persuasive paragraph about why public libraries matter.",
    "Draft a friendly email declining a meeting invitation.",
    "Write a product description for a new pair of running shoes.",
    "Give me three different opening lines for a mystery novel.",
    # Conversation / advice
    "I'm feeling anxious about a presentation tomorrow. Any advice?",
    "My cat keeps knocking things off the counter. What can I do?",
    "I want to start running but I'm out of shape. Where should I begin?",
    "How do I have a difficult conversation with a coworker without being confrontational?",
    "Recommend three books on philosophy for beginners.",
    "What are some good habits for improving focus?",
    # Summarization / paraphrase
    "Summarize the plot of Pride and Prejudice in three sentences.",
    "Paraphrase this in plain language: 'The aforementioned stipulations shall supersede any prior arrangement.'",
    "In one paragraph, explain the main argument of the U.S. Declaration of Independence.",
    "Summarize the key differences between supervised, unsupervised, and reinforcement learning.",
    # Task completion / instruction following
    "Make a packing list for a 3-day hiking trip in spring.",
    "Give me a weekly meal plan for a vegetarian trying to eat more protein.",
    "List five interview questions for a senior backend engineer role.",
    "Give me a 30-minute beginner workout I can do without equipment.",
    "Outline a 5-slide presentation on why team communication matters.",
    "Draft a polite message to a landlord about a leaky faucet.",
    # Opinion / analysis
    "What are the main tradeoffs between renting and buying a home?",
    "Compare electric cars and hybrids for a commuter who drives 40 miles a day.",
    "What are the advantages and disadvantages of remote work?",
    "In what situations is a mechanical keyboard better than a membrane one?",
    # Definitions / vocabulary
    "What does 'laconic' mean? Use it in a sentence.",
    "What's the difference between 'affect' and 'effect'?",
    "Define 'entropy' as used in information theory.",
    "What does 'idiomatic' mean when describing code?",
    # Open-ended / reflective
    "What are the most important skills to develop in your twenties?",
    "What's one underrated productivity habit that most people overlook?",
    "If you could redesign the education system, where would you start?",
    "What makes a piece of writing memorable?",
)


def _is_instruct_tokenizer(tokenizer) -> bool:
    """Detect instruction-tuned models by checking for a chat template."""
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        return True
    return False


@_preserve_model_mode
def generate_self_distillation_corpus(
    model,
    tokenizer,
    *,
    n_samples: int = 150,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    strict_determinism: bool = False,
    verbose: bool = True,
) -> str:
    """Generate calibration corpus from the model's own outputs.

    Generic calibration data (WikiText, OpenOrca, Alpaca) sits far outside the
    narrow distribution instruction-tuned models were fine-tuned on, inflating
    baseline CE ~5x (Gemma 4 26B-A4B-it: 10.5 vs expected ~3) and corrupting
    every downstream anatomy / threshold / pruning decision. This function runs
    the *uncompressed* IT model on a diverse prompt bank and captures its own
    (prompt + generation) pairs as calibration text — guaranteed to lie inside
    the model's trained manifold by construction.

    Parameters
    ----------
    model : PreTrainedModel
        The uncompressed IT model to self-distill from.
    tokenizer : PreTrainedTokenizer
        Its tokenizer. Must have a non-empty ``chat_template``.
    n_samples : int
        Number of (prompt, response) pairs to generate. Default 150 gives
        ~38K new tokens, ample for seq_len=128 calibration batches.
    max_new_tokens : int
        Generation length per prompt.
    temperature, top_p : float
        Sampling parameters. Temperature > 0 ensures response diversity.
    seed : int
        Build seed for prompt ordering and per-sample generation. Every
        generation receives a content-addressed isolated RNG stream derived
        from ``(seed, sample index, prompt)``.
    strict_determinism : bool
        If true, additionally require Torch deterministic algorithms during
        each generation. False keeps broad accelerator compatibility while
        preserving isolated sampling streams.
    verbose : bool
        Print progress updates.

    Returns
    -------
    corpus_text : str
        Concatenated chat-formatted (prompt, response) pairs as raw text,
        with special tokens preserved. Ready to pass to ``load_calibration``
        via its ``cal_text`` parameter.
    """
    if not _is_instruct_tokenizer(tokenizer):
        raise ValueError(
            "generate_self_distillation_corpus requires chat_template on tokenizer; "
            "self-distillation is only meaningful for instruction-tuned models"
        )

    rng = random.Random(seed)
    prompts = list(_SELF_DISTILL_PROMPTS)
    rng.shuffle(prompts)
    while len(prompts) < n_samples:
        more = list(_SELF_DISTILL_PROMPTS)
        rng.shuffle(more)
        prompts.extend(more)
    prompts = prompts[:n_samples]

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    # Gemma 4 ConditionalGeneration (and likely future multimodal variants)
    # requires mm_token_type_ids even on text-only inputs, or generate() will
    # crash with "mm_token_type_ids is required as a model input".
    base_model = getattr(model, "get_base_model", lambda: model)() if hasattr(model, "get_base_model") else model
    model_cls_name = type(base_model).__name__
    needs_mm_token_type_ids = "Gemma4ForConditionalGeneration" in model_cls_name

    chunks: list[str] = []
    n_skipped = 0
    first_error: str | None = None
    model.eval()

    if verbose:
        print(
            f"  Generating {n_samples} self-distillation samples "
            f"({max_new_tokens} tok each, T={temperature}, top_p={top_p})..."
        )
        if needs_mm_token_type_ids:
            print(f"    [Gemma4 mode] passing mm_token_type_ids=zeros to generate()")

    for i, prompt in enumerate(prompts):
        msgs = [{"role": "user", "content": prompt}]
        try:
            encoded = tokenizer.apply_chat_template(
                msgs,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            # Newer tokenizer versions (and Gemma 4) return BatchEncoding even
            # with return_tensors="pt". Unwrap to a raw Tensor so downstream
            # torch.zeros_like() works for multimodal mm_token_type_ids.
            if hasattr(encoded, "input_ids"):
                input_ids = encoded.input_ids.to(device)
            else:
                input_ids = encoded.to(device)
        except Exception as exc:
            n_skipped += 1
            err = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            if first_error is None:
                first_error = f"chat_template: {err}"
            if verbose:
                print(f"    [skip {i}] chat_template failed: {err}")
            continue

        try:
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=pad_id,
            )
            if needs_mm_token_type_ids:
                gen_kwargs["mm_token_type_ids"] = torch.zeros_like(input_ids)
            # Sampling must not depend on any ambient RNG consumer before this
            # call. A nominally identical CLR build used to draw a different
            # calibration corpus whenever earlier CUDA work changed the global
            # RNG state.
            sample_seed = derive_sample_seed(seed, i, prompt)
            with isolated_rng(sample_seed, strict=strict_determinism):
                with torch.no_grad():
                    out = model.generate(input_ids, **gen_kwargs)
        except Exception as exc:
            n_skipped += 1
            err = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            if first_error is None:
                first_error = f"generate: {err}"
            if verbose:
                print(f"    [skip {i}] generation failed: {err}")
            continue

        # Preserve special tokens — IT models rely on control tokens
        # (<|channel>thought, <turn|>, etc.) to locate the response region.
        # Stripping them produces calibration text the model has never seen.
        text = tokenizer.decode(out[0], skip_special_tokens=False)
        chunks.append(text)

        if verbose and (i + 1) % 20 == 0:
            total = sum(len(c) for c in chunks)
            print(f"    {i + 1}/{n_samples} done ({total:,} chars, {n_skipped} skipped)")

    if n_skipped:
        detail = f" First error was: {first_error}" if first_error else ""
        raise RuntimeError(
            "self-distillation refuses a partial calibration corpus: "
            f"{n_skipped}/{n_samples} requested samples failed." + detail
        )

    total = sum(len(c) for c in chunks)
    if verbose:
        print(
            f"  Self-distillation corpus: {len(chunks)} samples, "
            f"{total:,} chars, {n_skipped} skipped"
        )
    if not chunks:
        detail = f" First error was: {first_error}" if first_error else ""
        raise RuntimeError(
            "self-distillation produced zero usable samples — check chat_template "
            "and generation parameters." + detail
        )

    return "\n".join(chunks)


def _wrap_as_chat(paragraphs: list[str], tokenizer) -> str:
    """Wrap raw text paragraphs into chat-formatted exchanges.

    Pairs adjacent paragraphs as user/assistant turns so that the
    calibration distribution matches what IT models were trained on.
    Uses the model's own chat template via apply_chat_template.
    """
    conversations = []
    for i in range(0, len(paragraphs) - 1, 2):
        msgs = [
            {"role": "user", "content": paragraphs[i]},
            {"role": "assistant", "content": paragraphs[i + 1]},
        ]
        try:
            formatted = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            conversations.append(formatted)
        except Exception:
            # Fallback: simple concatenation
            conversations.append(paragraphs[i] + "\n" + paragraphs[i + 1])
    return "\n".join(conversations)


def load_calibration(
    tokenizer,
    *,
    cal_path: str | Path | None = None,
    cal_text: str | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    n_cal: int = DEFAULT_N_CAL,
    n_eval: int = DEFAULT_N_EVAL,
    seed: int = DEFAULT_SEED,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Load calibration and evaluation batches.

    Source priority:
      1. ``cal_text`` (raw string injected by caller — e.g. a self-distillation
         corpus produced by :func:`generate_self_distillation_corpus`)
      2. ``cal_path`` (local text file)
      3. OpenOrca/Alpaca chat pairs (if ``_is_instruct_tokenizer`` is true)
      4. WikiText-2 validation split

    For instruction-tuned models (detected via chat_template), generic
    calibration data (WikiText, OpenOrca) sits far outside the model's
    trained distribution — without proper calibration, baseline CE is
    10–100× higher than it should be and all anatomy / pruning decisions
    are made on garbage signal. Pass ``cal_text`` from
    :func:`generate_self_distillation_corpus` for the cleanest IT signal.

    Returns
    -------
    cal_batches : list[Tensor]
        Each tensor has shape ``(1, seq_len)`` -- a single-example batch.
    eval_batches : list[Tensor]
        Same format, disjoint from *cal_batches*.
    """
    is_chat = _is_instruct_tokenizer(tokenizer)

    if cal_text is not None:
        # Raw text injected by caller (self-distillation corpus, custom corpus, etc.)
        text = cal_text
    elif cal_path and Path(cal_path).exists():
        text = Path(cal_path).read_text("utf-8")
    elif is_chat:
        # IT models need actual instruction-response pairs, not WikiText.
        # WikiText wrapped in chat template still gives CE ~11 because the
        # content distribution (encyclopedic text) doesn't match what IT
        # models were trained on (question → answer pairs).
        # Use OpenAssistant or similar instruction dataset instead.
        print("  Instruction-tuned model detected — loading instruction calibration data")
        from datasets import load_dataset
        try:
            ds = load_dataset("Open-Orca/OpenOrca", split="train", streaming=True)
            pairs = []
            for row in ds:
                q = row.get("question", row.get("instruction", ""))
                a = row.get("response", row.get("output", ""))
                if len(q) > 20 and len(a) > 50:
                    pairs.append((q, a))
                if len(pairs) >= 500:
                    break
        except Exception:
            # Fallback: use HuggingFace's built-in dataset
            print("    OpenOrca unavailable, trying tatsu-lab/alpaca")
            ds = load_dataset("tatsu-lab/alpaca", split="train")
            pairs = [(r["instruction"], r["output"]) for r in ds
                     if len(r["instruction"]) > 20 and len(r["output"]) > 50][:500]

        # Format as chat using model's own template
        conversations = []
        for q, a in pairs:
            msgs = [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
            try:
                formatted = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                conversations.append(formatted)
            except Exception:
                conversations.append(f"User: {q}\nAssistant: {a}")
        text = "\n".join(conversations)
        print(f"    Loaded {len(pairs)} instruction pairs")
    else:
        print("  Downloading WikiText-2 for calibration...")
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        paragraphs = [x["text"] for x in ds if len(x["text"]) > 80]
        text = "\n".join(paragraphs)

    ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    # Gemma-family models require BOS at position 0 — without it, loss
    # inflates 2-5× and anatomy/threshold detection is corrupted.
    bos_id = getattr(tokenizer, "bos_token_id", None)
    prepend_bos = bos_id is not None
    chunk_len = seq_len - 1 if prepend_bos else seq_len

    total = len(ids) // chunk_len
    indices = list(range(total))
    random.Random(seed).shuffle(indices)

    def _make_batch(i: int) -> torch.Tensor:
        chunk = ids[i * chunk_len : (i + 1) * chunk_len]
        if prepend_bos:
            chunk = [bos_id] + chunk
        return torch.tensor([chunk], dtype=torch.long)

    cal = [_make_batch(i) for i in sorted(indices[:n_cal])]
    evl = [_make_batch(i) for i in sorted(indices[n_cal : n_cal + n_eval])]
    return cal, evl
