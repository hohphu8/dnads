# dnads

[![CI](https://github.com/hohphu8/dnads/actions/workflows/ci.yml/badge.svg)](https://github.com/hohphu8/dnads/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/dnads.svg)](https://crates.io/crates/dnads)
[![Docs.rs](https://docs.rs/dnads/badge.svg)](https://docs.rs/dnads)
[![License](https://img.shields.io/crates/l/dnads.svg)](LICENSE-MIT)

An embedded analytics engine for evolving and branching data, built on Difference-Native Algebraic Data Structures in Rust (zero external dependencies).

`dnads` stores persistent, branching high-dimensional vectors and bitsets as structural deltas, and runs exact linear-algebraic and set queries (`dot`, `distance_squared`, `cosine`, `hamming_distance`, `jaccard`, `top_k_cosine`, `top_k_jaccard`, `exact_centroid`, `exact_gram_matrix`) directly over those deltas without decompressing snapshots first.

The repository includes the library (`dnads`), the universal CLI and stdio MCP server (`dnads`), a specialized Git analyzer (`dnads-git`), a zero-dependency Python binding (`python/dnads.py`), runnable domain demos in `examples/`, all historical research baselines (CK1 through CK11), and the raw benchmark CSVs and notes in [PAPER.md](PAPER.md).

## Universal `dnads` CLI (CSV, JSONL, Git, Vector & Bitset Spaces)

`dnads` stores any evolving or branching dataset (time-series finance, ML features, simulation/agent trees, audience bitsets, or Git history) inside a self-contained `.dnad` space file and provides a shared set of exact query and analytics commands:

```bash
# Install the CLI + MCP server from crates.io (or add as a Rust library via `cargo add dnads`)
RUSTFLAGS="-C target-cpu=native" cargo install dnads --bin dnads

# 1. Create or import into a .dnad space (vector or bitset)
dnads init       sim.dnad --kind vector --dim 10000 --label root
dnads import csv prices.csv --out market.dnad --label-col date --note-col note
dnads import jsonl states.jsonl --out agent.dnad
dnads import git /path/to/repo --out repo.dnad --kind bitset --max 2000

# 2. Mutate, inspect, and view branching trees
dnads stats      market.dnad
dnads list       agent.dnad --tree
dnads fork       agent.dnad root --label branch_a --set gold=500 --set hp=80
dnads inspect    market.dnad latest --top 10

# 3. Compare, lineage, trajectory, search, anomaly, centroid, and Gram matrix
dnads compare    market.dnad 2026-11-03 2026-11-04 --top-diffs 5
dnads lineage    agent.dnad branch_a branch_b
dnads trajectory market.dnad latest
dnads drift      market.dnad --top 10
dnads anomaly    market.dnad --top 5 --mode centroid
dnads search     market.dnad --query BTC=69000,ETH=2150 --top 5
dnads centroid   market.dnad --top 10 --save-as week_mean
dnads gram       market.dnad --last 8 --metric cosine --out gram.csv
```

## MCP Server for AI Coding Agents (`dnads mcp`)

`dnads mcp` runs a zero-dependency stdio JSON-RPC 2.0 Model Context Protocol (`2024-11-05`) server that gives coding agents (Claude Code, Codex, Cursor, Antigravity, etc.) sub-millisecond historical repository intelligence and `.dnad` space analytics without embeddings, vector DB servers, or LLM indexing tokens.

```json
{
  "mcpServers": {
    "dnads": {
      "command": "dnads",
      "args": ["mcp", "--repo", "/path/to/repo", "--max", "20000"]
    }
  }
}
```

Exposed MCP tools:
- Repository intelligence (`--first-parent` scope, cached in `.git/dnads-repo-index.bin`, auto-refreshes whenever `HEAD` moves; pass `--at <rev>` to pin history for leak-free replay): `dnads_repo_context` (per-file volatility & bugfix rate, co-changed coupled files, IDF-weighted relevant past bugfixes, structural shocks), `dnads_repo_compare`, `dnads_repo_drift`, `dnads_repo_stats`, and `dnads_repo_verify_tree` (audits single or multi-revision `sample_count` file-set parity against `git ls-tree -r --name-only`, including merge commits).
- Universal `.dnad` spaces (`--space <file.dnad>` or `space_path` argument): `dnads_space_stats`, `dnads_space_search`, `dnads_space_compare`, `dnads_space_anomaly`.

Measured apples-to-apples on `php/php-src` (20,000 `--first-parent` commits, 30,717 paths, `ext/ffi/ffi.c`; multi-revision `ls-tree` audit: **`100/100` revisions exact including `65` merge commits**, reproducible via `examples/mcp_repo_benchmark.py`):

| Query | `git` CLI | Indexed SQLite+IDF (`17.6 MiB`) | `dnads mcp` (server / stdio RTT) |
|---|---|---|---|
| Single-file commit list (152 hits) | `1,653.7 ms` | (included below) | (included below) |
| Pre-edit context (IDF-weighted bugfixes + Jaccard co-change) | N/A | `2.39 ms` | `0.80 ms` / `5.65 ms` |
| File-set presence diff (`git diff --diff-filter=AD`) | `121.6 ms` | N/A (no tree snapshots) | `0.67 ms` / `6.46 ms` |
| File-set Jaccard + Hamming (`2x git ls-tree`) | `93.8 ms` | N/A (no tree snapshots) | `0.67 ms` / `6.46 ms` |
| Full-history structural tree drift (20,000 steps) | N/A | N/A (no tree snapshots) | `7.88 ms` / `16.05 ms` |

Honest tradeoffs & leak-free localization evaluation (`examples/eval_bug_localization.py`, strict cutoff `<= fix~1`, zero future leakage):
- Across **100 real multi-source `php-src` bugfixes** (predicting hidden companion C/H/stub files from 1 starting file): `dnads_cochange` beats raw unfiltered co-change (`Hit@1 41.0%` vs `17.0%`, which gets polluted by `NEWS` and merges) and `same_dir_recent` (`31.0%`). Combining DNADS with directory fallback (`dnads+dir_fallback`) reaches `Hit@1 44.0%` and `MRR 0.530` (vs `0.460` for `same_dir_recent`). However, pure `dnads_cochange` has lower `Recall@10` (`48.8%` vs `71.0%`) on newer modules with few prior co-changes, so it works best as a high-precision first-look companion signal alongside normal directory/grep search.
- On a small 4-task leak-free live coding-agent A/B pilot (`php-src` snapshots at `fix~1`, no `.git`), the DNADS-assisted agent recovered `7/10` ground-truth source files vs `6/10` for control (both `4/4` root-cause accuracy; avg time `322 s` vs `287 s` due to extra cross-file checks). Larger `N=20-50` test-executed agent evaluations remain future work.

## Try `dnads-git` on any local Git repository

`dnads-git` indexes a local Git repository (working tree or bare repo) into a `BitDeltaSet` (exact file-set per commit) and an `AdaptiveV2` footprint vector, then runs drift analysis, commit comparison, 1-vs-K historical search, and DAG-deduplicated disk snapshots.

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin dnads-git

# Overview, span drift, and DAG compression ratio
./target/release/dnads-git stats /path/to/repo --max 2000

# Top highest-drift commits + automatic detection of exact file-set reverts
./target/release/dnads-git drift /path/to/repo --max 2000 --top 10

# Compare any two commits or tags
./target/release/dnads-git compare /path/to/repo HEAD~500 HEAD --max 2000

# Exact 1-vs-K historical similarity search (footprint cosine + file-set Jaccard)
./target/release/dnads-git search /path/to/repo HEAD --max 2000 --top 5

# Find past commits touching the same files / modules (IDF-weighted, optional --no-merges)
./target/release/dnads-git related /path/to/repo HEAD --max 10000 --top 10 --no-merges

# PR / working-tree regression radar (volatility, bugfix density, and relevant past bugfixes)
./target/release/dnads-git radar /path/to/repo --max 10000 --top 10 --no-merges

# Add --cache to persist .git/dnads-cache.bin for instant reloads (0 git calls on same HEAD)
./target/release/dnads-git stats /path/to/repo --max 10000 --cache

# Export verified DAG snapshot to disk
./target/release/dnads-git snapshot /path/to/repo --out repo.dnad --max 2000
```

Sample runs on real repositories (default tree-only mode, zero blob reads; pass `--lines` for `--numstat` line weights):
- `redis/redis` (2,000 commits, 2,049 files): `git extract 277 ms` (or `14.0 ms` from `--cache`), DNADS build `2.51 ms`, `BitDeltaSet` snapshot `64.6 KiB` (`7.8x` vs raw), `radar` `2.60 ms`, `compare HEAD~500 HEAD` `8.93 us`.
- `php/php-src` (full 27-year history: 78,926 commits from 1999 to 2026, 36,367 files): DNADS build `125.6 ms` (~628K commits/s), `BitDeltaSet` `3.57 MiB` (`95.8x` vs raw), `AdaptiveV2` `90.7 MiB` (`120.7x` vs `10.7 GiB` raw); 1-vs-10,000 exact search in `9.46 ms` (cosine) / `1.40 ms` (file-set Jaccard).

## Python Binding (Zero Dependencies, `ctypes` + Optional NumPy)

`dnads` also builds a C-ABI shared library (`libdnads.so` / `libdnads.dylib` / `dnads.dll`) with a pure-stdlib Python wrapper in [python/dnads.py](python/dnads.py) (zero-copy fast path when `numpy.ndarray` is passed).

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --lib
python3 python/test_dnads.py
```

```python
import sys
sys.path.insert(0, "python")
import dnads

root = dnads.AdaptiveV2.from_array([1.0] * 16_384)
a = root.fork()
b = root.fork()
a.set(42, 3.5)
b.set(12_000, -2.0)

print(a.dot(b), a.distance_squared(b))
print(dnads.top_k_cosine([1.0] * 16_384, [root, a, b], k=2, num_threads=4))
dnads.save_v2_snapshot([root, a, b], "/tmp/demo.dnad")
```

Runnable demos and benchmarks live in `examples/`:

```bash
python3 examples/crypto_market_demo.py        # Real closed Binance daily history (--mode prices|returns) -> dnads CLI
python3 examples/permission_time_machine.py   # Enterprise IAM / RBAC policy history (1,500 deploys x 2,048 entitlements)
python3 examples/agent_tree_50k.py            # 50,000 branching states x 100,000 dims (18.6 GiB raw -> 26.9 MiB disk, +98 MiB RSS)
python3 examples/audience_1m_bitset.py        # 50,000 versioned segments x 1,000,000 users (5.8 GiB raw -> +59 MiB RSS)
python3 examples/mcp_repo_benchmark.py        # Live stdio MCP client + 100-rev parity audit + fair SQLite+IDF / git benchmark
python3 examples/eval_bug_localization.py     # Leak-free 100-bugfix co-file localization eval (strict <= fix~1 cutoff)
```

## Library Quick Start

```rust
use dnads::{
    AdaptiveV2, AlgebraVec, BatchSearchEngine, BitDeltaSet, LineageBridge,
    save_adaptive_v2_snapshot, load_adaptive_v2_snapshot,
};

// 1. Create a shared base vector and fork in O(1).
let base = vec![1.0f32; 16_384];
let root = AdaptiveV2::from_slice(&base);
let mut a = root.fork();
let mut b = root.fork();
a.set(42, 3.5);
b.set(12_000, -2.0);

// 2. Exact pairwise algebra without scanning all 16,384 coordinates.
let dot = a.dot(&b);
let l2_sq = a.distance_squared(&b); // Direct subtree L2 (zero cancellation)
let cos = a.cosine(&b);

// 3. Multi-hop cross-base algebra via LCA LineageBridge (with cancellation guard).
let mut bridge = LineageBridge::new(1024);
let rebased = bridge.rebase_with_bridge(&b);
let mut c = rebased.fork();
c.set(100, 5.0);
let cross_dot = bridge.dot(&a, &c);
let cross_l2 = bridge.distance_squared(&a, &c);

// 4. Exact 1-vs-K Top-K cosine search over a collection of versions.
let versions = [&root, &a, &b];
let query = vec![0.5f32; 16_384];
let top = BatchSearchEngine::top_k_cosine(&query, &versions, 2);

// 5. Bit-packed exact XOR-delta sets (exact Hamming, intersection, Jaccard).
let mut s0 = BitDeltaSet::from_words(65_536, &vec![0xAAAA_AAAA_AAAA_AAAAu64; 1024]);
let mut s1 = s0.fork();
s1.flip(123);
let jaccard = s0.jaccard(&s1);
```

## Modules

| Module | What it does |
|---|---|
| `dnads::adaptive_v2` | `AdaptiveV2`: 16-way compressed bitmap trie (`ThinDirNode`), 4-state adaptive regions (`Shared \| Sparse \| Split \| DenseOverlay`), shared-subtree cancellation, and direct zero-cancellation L2. |
| `dnads::lineage` | `LineageBridge`: cross-base `dot` and `distance_squared` over arbitrary-depth base trees using LCA sparse path composition, `Arc::ptr_eq` chunk skipping, bounded dense LRU fallback, and automatic cancellation guard. |
| `dnads::batch` | `BatchSearchEngine`: DAG-memoized 1-vs-K exact `score_all_dot`, `top_k_cosine` (single- and multi-threaded via `std::thread::scope`), `exact_centroid`, and `exact_gram_matrix`. |
| `dnads::bitset` | `BitDeltaSet` and `BitBatchEngine`: exact integer Boolean XOR-delta algebra (`\|A ∩ B\| = (\|A\| + \|B\| - \|Δ_A ⊕ Δ_B\|) / 2`), plus `DenseBitset` and `RoaringCowBitmap` competitors. |
| `dnads::storage` | Pointer-deduplicated binary DAG snapshots (`DNAD` format with FNV-1a-64 checksum, preserving `Arc::ptr_eq` sharing on reload) and append-only `DeltaWalWriter` / `replay_delta_wal` / `replay_delta_wal_recover`. |
| `dnads::space` | `DnadsSpace`: universal single-file `.dnad` container (`DSPC` v1) combining `AdaptiveV2` / `BitDeltaSet` DAGs with version labels, parent lineage, named dimensions, and analytics powering the global `dnads` CLI. |
| `dnads::repo_index` | `RepoIndex`: persistent Git repository intelligence index combining `BitDeltaSet` tree snapshots, `AdaptiveV2` churn footprints, and inverted postings for pre-edit co-change, bugfix context, and `ls-tree` parity audits. |
| `dnads::mcp` | `McpServer`: zero-dependency stdio JSON-RPC 2.0 MCP server (`2024-11-05`) exposing repository intelligence and `.dnad` space tools to AI coding agents (`dnads mcp`). |
| `dnads::ffi` | Zero-dependency C-ABI (`cdylib`) exports for `AdaptiveV2`, `LineageBridge`, `BatchSearchEngine`, `BitDeltaSet`, and snapshots, paired with [python/dnads.py](python/dnads.py). |
| `single_base`, `apt`, `fractal`, `pad`, `adaptive`, `bridge`, `baselines_ck6` | Frozen research checkpoints (CK1-CK6) kept intact as reproducible baselines. |

## Where it fits (and where it does not)

| Workload | Recommendation | Measured data |
|---|---|---|
| Branching world-states / tree search / MCTS (large shared state + local edits) | Use `AdaptiveV2` + `BatchSearchEngine` | `2.22 MiB` heap (`430x` < Dense), `12.3x` faster random pairs than APT (`CK6-C`); `100K x 1M` Top-10 search in `59.1 ms` using `57.4 MiB` (`CK9`) |
| Temporal dense feature stores (periodic snapshots + Zipfian drift) | Use `AdaptiveV2` + `LineageBridge` | `335x` less RAM than Dense, `2.09x` faster random pairs than APT (`CK6-B`); `10.9x-15.2x` faster cold multi-hop cross-base queries vs CK5 (`CK8-B`) |
| Evolving repo / codebase token vectors (real `redis/redis` Git history, 37% drift) | Use `AdaptiveV2` (`DenseOverlay`) | `7.61 MiB` heap (< APT `8.68 MiB`, no manual rebase), `1.26 us` near dot (`16.4x` faster than CK4.5), `6.93 MiB` on disk (`CK8-A`, `CK11`) |
| Versioned dense/semi-dense bitsets (audience sets, permissions, repo file-sets) | Use `BitDeltaSet` + `BitBatchEngine` | `4.4x-42.8x` smaller heap and `15x-35.5x` faster random-pair Jaccard than `RoaringCowBitmap`; `100K x 1M` fits in `68.6 MiB` RAM / `26.9 MiB` on disk (`CK10`, `CK11`) |
| Ultra-sparse independent vectors over a zero base (e.g., TF-IDF, NNZ << N) | Do not use DNADS; use `SortedSparseVec` / inverted index | `SortedSparseVec` wins RAM (`2.01` vs `2.44 MiB`), build (`3.3x`), and queries (`1.5x`) (`CK6-D`) |
| Ultra-sparse independent bitsets over a zero base (e.g., 100 ones in 1M bits) | Do not use `BitDeltaSet`; use `RoaringCowBitmap` | `RoaringCowBitmap` wins heap (`0.98` vs `5.77 MiB`, `5.88x`) and Jaccard latency (`1.01` vs `1.20 us`) (`CK10`) |
| Unreused independent dense base pairs | Do not use DNADS; use batched dense / BLAS | Lower bound is Omega(N); LRU bridge cache thrashes below 50% budget (`CK5`) |

## Running tests and benchmarks

Compile with `-C target-cpu=native` so AVX2/FMA and POPCNT instructions match the published measurements.

```bash
# Run all correctness tests + doc-tests
RUSTFLAGS="-C target-cpu=native" cargo test --release

# CK3.5: 245-cell frontier, cold-cache audit (>10x LLC), APT sweep
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin frontier

# CK4: 200 -> 100,000 retained versions across 4 PAD layouts
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck4_bench

# CK4.5: pure-allocator latency (10K -> 10M dims) + dedicated 100K memory binary
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck45_memory
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck45_latency

# CK5: cross-base ABB, budget frontier, cancellation audit
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck5_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck5_audit

# CK6: real Redis Git data + modeled workloads + falsification test
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck6_memory
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck6_latency

# CK8: DenseOverlay on Redis Git + 20-hop LCA sweep + memory audit
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck8_memory
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck8_bench

# CK9: 1-vs-10K/100K exact Top-10 cosine search, centroid, Gram matrix
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck9_bench

# CK10: BitDeltaSet vs RoaringCowBitmap & DenseBitset
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck10_memory
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck10_bench

# CK11: DAG disk snapshots + streaming DeltaWal
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck11_bench
```

## Notes and reports

- [DESIGN.md](DESIGN.md) - initial architecture notes (CK0)
- [RESULTS_CK35.md](RESULTS_CK35.md) - 245-cell frontier and cold-cache audit (CK3.5)
- [RESULTS_CK4.md](RESULTS_CK4.md) - 100K-version PAD directory evaluation (CK4)
- [RESULTS_CK45.md](RESULTS_CK45.md) - adaptive recursive regions and direct L2 (CK4.5)
- [RESULTS_CK5.md](RESULTS_CK5.md) - cross-base bridge and budget frontier (CK5)
- [RESULTS_CK6.md](RESULTS_CK6.md) - real Redis Git validation and falsification tests (CK6/6.5)
- [RESULTS_CK8_CK9.md](RESULTS_CK8_CK9.md) - DenseOverlay, multi-hop LCA, and 1-vs-K batch search (CK8/CK9)
- [RESULTS_CK10_CK11.md](RESULTS_CK10_CK11.md) - BitDeltaSet vs Roaring CoW and DAG disk storage (CK10/CK11)
- [PAPER.md](PAPER.md) - consolidated technical write-up

## Contributing and License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
