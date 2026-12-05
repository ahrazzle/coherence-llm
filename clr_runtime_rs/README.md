# `clr-runtime-rs`

Native Rust inference kernels (`TQ3` / `Q4` / `RR-KV` / Candle backend) for Coherence Compression experiments.

## Build & Test

```bash
# Cross-platform CPU build & test (Linux / macOS / CI)
cargo test --no-default-features --features cpu-only

# Apple Silicon Metal + Accelerate build & test
cargo test
```
