# Contributing to CLR Optimize

We welcome contributions! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/project-89/coherence-compression
cd clr-optimize
pip install -e ".[dev]"
```

## Running Tests

```bash
# Fast smoke tests (GPT-2, CPU, ~30 seconds)
pytest tests/test_smoke.py -v

# Full validation (requires GPU, ~10 minutes)
pytest tests/ -v
```

## Code Style

- Python 3.10+ with type hints
- No external linting enforced (yet) — just be consistent with existing code
- Docstrings for all public functions

## Adding a New Model Family

1. Run `clr-optimize your-model --stages anatomy` and check if it detects the architecture
2. If auto-detection fails, add your model's attention/MLP naming to `model_info.py`
3. Run the full pipeline and report per-stage deltas
4. Add a test case in `tests/`

## Adding a New Compression Stage

1. Create a new module in `clr_optimize/` following the pattern of `heads.py` or `channels.py`
2. Return a dataclass result with `loss` and `delta` fields
3. Wire it into `pipeline.py`'s stage sequence
4. Add CLI flag in `cli.py`

## Submitting Changes

1. Fork the repo
2. Create a feature branch
3. Add tests for new functionality
4. Submit a PR with description of what changed and why

## Reporting Issues

Include:
- Model name and size
- Device (CPU/CUDA/MPS)
- Pipeline stages and tier used
- Full error traceback
- Python and PyTorch versions
