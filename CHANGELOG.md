# Changelog

All notable changes to `dnads` are recorded here.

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
