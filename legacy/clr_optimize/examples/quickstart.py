#!/usr/bin/env python3
"""CLR Quickstart: compress SmolLM2-135M on any machine.

This example runs the full CLR pipeline on a small model (135M params)
that auto-downloads from HuggingFace. Runs on CPU in ~2 minutes.

Usage:
    python examples/quickstart.py
"""

from clr_optimize.pipeline import optimize_model

result = optimize_model(
    "HuggingFaceTB/SmolLM2-135M",
    stages="all",
    output="./quickstart_output",
    device="auto",       # uses GPU if available, else CPU
    dtype="float32",     # float32 for CPU compatibility
    tier="conservative", # moderate pruning
    seq_len=128,
    n_cal=16,
    n_eval=8,
)

# Print summary
print("\n" + "=" * 50)
print("CLR QUICKSTART RESULTS")
print("=" * 50)
print(f"Model: SmolLM2-135M")
print(f"Baseline loss: {result['baseline']['loss']:.4f}")

if "prune" in result:
    print(f"Head pruning: {result['prune']['n_pruned']} heads, delta={result['prune']['delta']}")

if "channels" in result:
    print(f"Channel pruning: {result['channels']['dead_pct']:.1f}% dead, delta={result['channels']['delta']}")

if "final" in result:
    print(f"Final: delta={result['final']['delta']}, size={result['final']['size_GB']:.2f} GB")

print(f"\nOutput: ./quickstart_output/")
print("Run `clr-scan HuggingFaceTB/SmolLM2-135M` for anatomy visualization.")
