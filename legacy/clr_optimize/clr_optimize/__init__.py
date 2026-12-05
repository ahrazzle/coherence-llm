"""CLR-guided transformer optimization.

Compress any HuggingFace causal LM using coherence-lattice-renormalization
physics. Zero human tuning required -- all thresholds derived from
tau = 0.96 / sqrt(d_model).

Quick start::

    from clr_optimize import optimize_model, load_optimized

    # Compress a model (returns path to exported artifacts)
    result = optimize_model("meta-llama/Llama-3.2-1B")

    # Load the compressed model for inference
    model, tokenizer = load_optimized("./clr_output/exported_model")
"""

__version__ = "0.1.0"

from clr_optimize.pipeline import optimize_model
from clr_optimize.serve import load_optimized
from clr_optimize.model_info import ModelInfo
from clr_optimize.export_packed import export_packed

__all__ = ["optimize_model", "load_optimized", "ModelInfo", "export_packed", "__version__"]
