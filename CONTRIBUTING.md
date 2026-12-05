# Contributing to dnads

Thanks for your interest in `dnads`. Bug reports, benchmarks on new workloads, and pull requests are welcome.

## Project principles

1. **Zero external crate dependencies**: Keep `Cargo.toml` free of external crates. Standard library only (`std`), including multi-threading (`std::thread::scope`) and the Python `ctypes` wrapper.
2. **Preserve historical baselines**: `single_base`, `apt`, `fractal`, `pad`, `adaptive`, `bridge`, and `baselines_ck6` are kept frozen so all published checkpoint comparisons remain reproducible. Put new designs in new modules.
3. **Separate memory and latency benchmarks**: Never put `CountingAlloc` inside a latency benchmark binary. Measure exact retained heap in a dedicated `*_memory` binary and latency with the default system allocator.
4. **Keep negative results**: If a change introduces a regression or a workload where another baseline wins, document it plainly alongside the wins.

## Local setup and checks

Requires Rust 1.85+ (edition 2024) and Python 3.8+ (optional, for the `ctypes` wrapper).

```bash
# Run all integration tests and doc-tests
RUSTFLAGS="-C target-cpu=native" cargo test --release --tests
RUSTFLAGS="-C target-cpu=native" cargo test --release --doc

# Verify rustdoc builds with zero warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Build shared library and run Python tests
RUSTFLAGS="-C target-cpu=native" cargo build --release --lib
python3 python/test_dnads.py

# Smoke-test dnads-git on this repository
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin dnads-git
./target/release/dnads-git stats .
```

## Pull request checklist

- Keep commits small and focused on one logical change.
- Add or update correctness tests for any algorithmic, FFI, or storage format change (including oracle checks against `DenseVec` or `DenseBitset`).
- Make sure `cargo test`, `cargo doc --no-deps`, and `python3 python/test_dnads.py` pass with zero warnings.

## Licensing

By submitting a contribution, you agree that your work is dual-licensed under MIT and Apache-2.0, matching [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
