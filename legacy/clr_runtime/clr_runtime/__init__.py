"""CLR Runtime: load and serve CLR-optimized models, plus pure-physics FoldCoreArchive (Protocol 5).

pip install clr-runtime
clr-serve ./my-optimized-model --port 8000

Pure-NumPy Living Mind Organ 12 usage (no PyTorch imported):
    from clr_runtime.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
"""

__version__ = "0.2.0"

__all__ = ["load_model", "install_hooks", "__version__"]


def __getattr__(name: str):
    if name == "load_model":
        from clr_runtime.loader import load_model

        return load_model
    if name == "install_hooks":
        from clr_runtime.hooks import install_hooks

        return install_hooks
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
