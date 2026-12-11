# Changelog

All notable changes to `dnads` are recorded here.

## [1.3.0] - 2026-12-11

### Added
- `dnads::repo_index` (`src/repo_index.rs`): persistent Git repository intelligence index combining `BitDeltaSet` whole-repo tree snapshots, `AdaptiveV2` churn footprints, and inverted file postings over `--first-parent` history (cached atomically in `.git/dnads-repo-index.bin`), with fast `.git/HEAD` change detection, `--at <rev>` leak-free history pinning, and multi-revision `ls-tree` parity auditing (including merge commits).
- `dnads::mcp` (`src/mcp.rs`) & `dnads mcp` CLI subcommand: zero-dependency stdio JSON-RPC 2.0 Model Context Protocol (`2024-11-05`) server exposing 9 tools for AI coding agents (`dnads_repo_context`, `dnads_repo_compare`, `dnads_repo_drift`, `dnads_repo_stats`, `dnads_repo_verify_tree`, `dnads_space_stats`, `dnads_space_search`, `dnads_space_compare`, `dnads_space_anomaly`). Automatically refreshes when `HEAD` moves.
- Integration test suite in `tests/mcp_correctness.rs` (UTF-8 JSON roundtrip, MCP lifecycle, multi-revision `ls-tree` parity, live `HEAD` auto-refresh, `--at <rev>` pinning, and `.dnad` space tools).
- Runnable real-world demos and benchmarks in `examples/`:
  - `examples/crypto_market_demo.py`: real closed Binance daily OHLCV history (`--mode prices|returns`) into `dnads` CLI.
  - `examples/permission_time_machine.py`: enterprise IAM/RBAC policy time machine (1,500 deploys x 2,048 entitlements).
  - `examples/agent_tree_50k.py`: 50,000 branching states x 100,000 dims (`18.6 GiB` raw -> `26.9 MiB` disk, `+98 MiB` RSS) with 50-pair sampled round-trip verification.
  - `examples/audience_1m_bitset.py`: 50,000 versioned segments x 1,000,000 users (`5.8 GiB` raw -> `+59 MiB` RSS).
  - `examples/mcp_repo_benchmark.py`: live stdio MCP client, 100-revision parity audit, and apples-to-apples SQLite+IDF and `git` CLI benchmark.
  - `examples/eval_bug_localization.py`: leak-free 100-bugfix co-file localization evaluation (`<= fix~1` cutoff).
- Cross-platform GitHub Release workflow (`.github/workflows/release.yml`) for prebuilt `dnads` and `dnads-git` binaries.

## [1.2.1] - 2026-12-05

### Security & Hardening
- `DnadsSpace` (`src/space.rs`): encapsulated internal fields (`dim`, `dim_names`, `versions`, `payload`) behind read-only accessors so lookup indices cannot drift out of sync.
- `DnadsSpace::fork_vector` / `fork_bitset`: now reject out-of-bounds dimension/bit indices (`InvalidInput`) and duplicate version labels (`AlreadyExists`) instead of silently skipping or overwriting. Added `make_unique_label()` for importers.
- `DnadsSpace::save_to_path`: atomic file replacement via sibling temp file, `sync_data()`, and `rename()`.
- `src/storage.rs` & `src/space.rs`: hardened deserializers against untrusted/corrupted `.dnad` and `DNAD` inputs with allocation bounds, checked pool/parent indexing, and bitmap popcount/slice length validation.
- Added hardening tests in `tests/space_correctness.rs` (OOB edits, duplicate labels, OOM-bomb payloads, invalid pool/parent indices, atomic save).

### Changed
- `dnads import csv`: automatically detects non-numeric `label`, `parent`, and `note` metadata columns when explicit flags are omitted.

## [1.2.0] - 2026-12-05

### Added
- `dnads::space` (`src/space.rs`): `DnadsSpace` universal single-file container (`DSPC` v1) unifying `AdaptiveV2` vectors and `BitDeltaSet` bitsets with version labels, parent lineage (chains or branching trees), named dimensions, notes, and DAG-deduplicated persistence.
- Global `dnads` CLI (`src/bin/dnads.rs`) supporting domain-agnostic workflows:
  - Creation & importers: `init`, `import csv`, `import jsonl`, `import git`.
  - Inspection & mutation: `stats`, `list` (with `--tree`), `inspect`, `fork` (`--set` / `--flip`), `export`.
  - Comparison & analytics: `compare` (`--top-diffs`), `lineage` (LCA), `trajectory`, `drift`, `search` (by version or external `--query`), `centroid` (`--save-as`), `anomaly` (`centroid` or `parent` z-score), `gram` (`cosine` / `dot` / `l2` / `jaccard` with CSV export).
- Integration tests in `tests/space_correctness.rs`.

## [1.1.0] - 2026-12-05

### Added
- `dnads::ffi` (`src/ffi.rs`) and `cdylib` build target (`libdnads.so` / `.dylib` / `.dll`) with zero external dependencies.
- Pure-stdlib Python wrapper in `python/dnads.py` (with automatic zero-copy NumPy fast path) and verification suite in `python/test_dnads.py`.
- `dnads-git related`: IDF-weighted touched-file delta search with `--no-merges` support.
- `dnads-git radar`: PR and working-tree regression radar reporting file volatility, bugfix density, and top historical bugfix/revert commits.
- `dnads-git --cache`: persists `.git/dnads-cache.bin` (metadata + `BitDeltaSet` DAG + `AdaptiveV2` DAG) for instant reloads without invoking `git`.
- Open-source repository files: `LICENSE-MIT`, `LICENSE-APACHE`, `CONTRIBUTING.md`, `CHANGELOG.md`, and GitHub Actions CI.

### Changed
- `dnads-git` now defaults to tree-only Git traversal (`ls-tree --name-only` + single `git log -m --first-parent --raw`), avoiding blob inflation and network fetches on large or partial-clone repos (`--lines` restores opt-in `--numstat` weights).

## [1.0.0] - 2026-12-05

### Added
- Core research checkpoints CK0 through CK11 with zero external dependencies:
  - `AdaptiveV2` (`src/adaptive_v2.rs`): 16-way compressed bitmap directory with 4-state adaptive regions (`Shared | Sparse | Split | DenseOverlay`) and direct zero-cancellation L2.
  - `LineageBridge` (`src/lineage.rs`): multi-hop cross-base algebra via LCA sparse path composition, `Arc::ptr_eq` chunk skipping, bounded LRU dense fallback, and automatic cancellation guard.
  - `BatchSearchEngine` (`src/batch.rs`): DAG-memoized 1-vs-K exact `score_all_dot`, `top_k_cosine` (single- and multi-threaded), `exact_centroid`, and `exact_gram_matrix`.
  - `BitDeltaSet` & `BitBatchEngine` (`src/bitset.rs`): exact integer Boolean XOR-delta algebra plus `DenseBitset` and `RoaringCowBitmap` competitors.
  - `storage` (`src/storage.rs`): pointer-deduplicated binary DAG snapshots (`DNAD` format with FNV-1a-64 checksum) and streaming `DeltaWalWriter` / `replay_delta_wal` / `replay_delta_wal_recover`.
  - `dnads-git` (`src/bin/dnads_git.rs`): standalone Git evolution analyzer CLI.
  - Frozen research baselines (`single_base`, `apt`, `fractal`, `pad`, `adaptive`, `bridge`, `baselines_ck6`), 23 correctness tests, real `redis/redis` extracted datasets, raw CSVs, and consolidated write-up (`PAPER.md`).
