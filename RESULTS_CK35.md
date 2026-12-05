# CK3.5 - Benchmark Audit & Performance Frontier Report

**Machine:** Intel Core i5-10210U (x86_64, AVX2 + FMA), L1d = 32 KiB, L2 = 256 KiB, L3 (LLC) = 6 MiB  
**Compiler:** `rustc 1.89.0`, `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "thin"`  
**Dimension:** $N = 1{,}000{,}000$ (`f32` values, `f64` metadata)  
**Raw Data:** [results/ck35_frontier.csv](results/ck35_frontier.csv)  
**Reproduce:** `RUSTFLAGS="-C target-cpu=native" cargo run --release --bin frontier`

---

## 1. APT Baseline Tuning Sweep

To ensure `AugmentedPersistentTree` (CK2) is not a weak or cherry-picked baseline, we swept 4 representative configurations across branching factor $B \in \{16, 32, 64\}$ and leaf size $L \in \{64, 256, 1024\}$ (note: 4 representative points rather than the full 3×3 Cartesian grid of 9 combinations):

| Structure | W1 `dot` (10 vs 20k) | W2 `dot` (500 vs 500) | W3 query (`v[10]` vs `v[195]`) | W5 `dot` (50% drift) | W3 RAM (201 vers) | W3 Build |
|---|---:|---:|---:|---:|---:|---:|
| `DenseVec` | 1.23 ms | 1.23 ms | 1.23 ms | **1.12 ms** | 766.75 MiB | N/A |
| `APT(B=16, L=64)` | 1.86 ms | 119.86 µs | 247.60 µs | 1.33 ms | **6.07 MiB** | 1.85 ms |
| `APT(B=32, L=64)` | 3.13 ms | 198.11 µs | 489.60 µs | 3.26 ms | 6.29 MiB | 8.63 ms |
| `APT(B=32, L=256)` | 1.79 ms | 402.77 µs | 653.08 µs | 1.54 ms | 6.86 MiB | 1.70 ms |
| `APT(B=64, L=1024)` | 1.86 ms | 944.02 µs | 1.17 ms | 1.23 ms | 12.54 MiB | 2.68 ms |
| **`FractalDelta` (CK3)** | **238.6 ns** | **3.36 µs** | **2.02 µs** | 1.33 ms | 6.47 MiB | **1.22 ms** |

**Finding:** Every tested APT configuration exhibits the same structural trade-off: small leaves (`L=64`) save RAM and help W2/W3, while large leaves (`L=1024`) help W5 at the cost of 2× RAM and 5× slower W2/W3. None avoids the observed single-sided traversal penalty of pointer-equality APT on scattered asymmetric edits (W1). `FractalDelta` outperforms **every** tested APT configuration by **7,500×+** on W1, **35×+** on W2, **122×+** on W3, while matching the smallest APT RAM footprint and achieving the fastest build time (`1.22 ms`). At W5 (50% drift), `FractalDelta` (`1.33 ms`) ties `APT(B=16, L=64)` and sits within **18.7%** of contiguous `DenseVec` (`1.12 ms`).

---

## 2. Hot-Cache vs. Cold-Cache (> 10× LLC) Anti-Hoisting Audit

All queries pass `black_box(&a)` and `black_box(&b)` as inputs and wrap outputs in `black_box`. Cold-cache runs cycle across **16 independent 4 MiB bases (64 MiB > 10× L3)** with an explicit **24 MiB LLC flush** before each sample batch:

| Workload | Structure | Hot Median | Cold Median | Cold p95 | Cold Speedup vs APT |
|---|---|---:|---:|---:|---:|
| **W1** (10 vs 20k) | `APT(B=32, L=256)` | 1.94 ms | 1.93 ms | 2.23 ms | 1.0× |
| **W1** (10 vs 20k) | `SingleBaseDelta` (CK1) | 35.6 ns | 1.38 µs | 3.39 µs | **1,404.2×** |
| **W1** (10 vs 20k) | `FractalDelta` (CK3) | 265.8 ns | **5.10 µs** | 7.29 µs | **378.9×** |
| **W4** (Hotspot + Rebase) | `APT(B=32, L=256)` | 15.55 µs | 36.51 µs | 40.40 µs | 1.0× |
| **W4** (Hotspot + Rebase) | `SingleBaseDelta` (CK1) | 53.4 ns | 1.44 µs | 2.12 µs | **25.4×** |
| **W4** (Hotspot + Rebase) | `FractalDelta` (CK3) | **27.4 ns** | **2.28 µs** | 4.32 µs | **16.0×** |

**Audit Verdict:** Hot-cache benchmarks overstated the nanosecond ratios by ~15-20× due to L1 residency (e.g., W1 hot `265 ns` vs cold `5.10 µs` = ~40 DRAM misses; W4 hot `27.4 ns` vs cold `2.28 µs`). Even under full cold-DRAM conditions, `FractalDelta` retains a **378.9×** speedup on W1 and **16.0×** on W4.

---

## 3. 7×7 Performance Frontier (245 Cells Across 5 Regimes)

Drift grid: `{0.001%, 0.01%, 0.1%, 1%, 5%, 20%, 50%}` of $N=10^6$ across `uniform_ov0`, `uniform_ov50`, `uniform_ov100`, `clustered_ov50`, and `zipf_ov50`:

- **Pairwise `FractalDelta` vs `APT(B=32, L=256)`:** `FractalDelta` wins **234 / 245 cells (95.5%)**, loses **11 / 245 cells (4.5%)**, ties **0**.
  - Breakdown of the **11 pairwise non-wins** against APT (from `results/ck35_frontier.csv`):
    - **6 cells** where `APT` won overall across all 4 structures (`clustered_ov50`: `(1k,1k)`, `(10k,10k)`, `(50k,50k)`, `(200k,200k)`, `(200k,500k)`, `(500k,200k)`).
    - **3 cells** where `SingleBaseDelta` won overall while `APT` edged out `FractalDelta` (`uniform_ov50 (50k,500k)` at 0.93×; `clustered_ov50 (10k,50k)` at 0.67×; `clustered_ov50 (50k,200k)` at 0.70×).
    - **2 cells** where `DenseVec` won overall while `APT` edged out `FractalDelta` (`uniform_ov50 (500k,500k)` at 0.93×; `clustered_ov50 (500k,500k)` at 0.89× - hash-order chunk iteration overhead when all 245 chunks are materialized).
- **Pairwise `FractalDelta` vs `DenseVec`:** `FractalDelta` wins **215 / 245 cells (87.8%)**.
- **Overall fastest across all 4 structures (single-pair query):** `SingleBaseDelta = 194`, `FractalDelta = 34`, `DenseVec = 11`, `APT = 6` (Delta-Algebra family `F + S = 228 / 245 = 93.1%`).

**Key Frontier Insights:**
1. **Zipfian / Power-Law Dominance (`zipf_ov50`):** `FractalDelta` is the overall #1 fastest structure across the entire `1%..50% × 1%..50%` region (even beating `DenseVec`, `SingleBaseDelta`, and `APT` at `50% × 50%` by `2.5×` over APT.), because adaptive chunking materializes the dense hot head into L1-resident slices while keeping the sparse tail in $O(\min)$ deltas.
2. **Where `SingleBaseDelta` beats `FractalDelta` on single-pair reads:** On uniform low-to-medium drift, flat `FxHashMap` has 1 lookup vs 2 levels (`OverrideLayer` $\to$ `ChunkDelta`), so `SingleBaseDelta` is faster on isolated queries - **at the severe expense of CoW write latency (176 µs vs 4.38 µs) and $O(D^2)$ fork-chain RAM blowup**.
3. **Diagnostic Cause of Clustered Pairwise Losses:** When *both* $A$ and $B$ edit the same 512-element contiguous blocks (`> 128` threshold), both trigger local rebase on the same 4,096-element chunk, forcing a 4,096-float scan vs APT's two 256-float leaves (8× chunk read amplification). This motivates adaptive recursive chunking (CK4.5).
4. **Breakeven vs `DenseVec`:** Under uniform drift, `DenseVec` begins winning only when **both** vectors exceed ~20% drift (`20% × 20%` and `50% × 50%`).

---

## 4. Write/Fork Micro-Costs & Numerical Drift Audit

### Fork / Set Latency (at 500 existing edits, $N = 10^6$)

| Structure | `fork()` | Unshared `set()` | First CoW `fork() + set()` |
|---|---:|---:|---:|
| `APT(B=32, L=256)` | 23.2 ns | 120.5 ns | **993.4 ns** |
| `SingleBaseDelta` (CK1) | 28.3 ns | 103.3 ns | 176.35 µs |
| `FractalDelta` (CK3) | 24.8 ns | 163.3 ns | **4.38 µs** |

**Direct Motivation for CK4:** `FractalDelta` is already **40× faster** than `SingleBaseDelta` on CoW `fork+set`, but still **4.4× slower** than `APT` because `OverrideLayer` (`FxHashMap`) is cloned flat on mutation. Making `OverrideLayer` a **2-level persistent compositional directory** (CK4) directly targets both the `4.38 µs` CoW latency and $O(V)$ memory scaling up to 100,000 versions.

### Numerical Drift Audit
Over $10^2, 10^3, 10^4, 10^5, 10^6$ consecutive overwrites on 16 hot coordinates (`[-10, 10]` range), relative error vs. fresh `DenseVec` `f64` recomputation remained `0.000e0` (`< 1e-15`) across `SingleBaseDelta`, `APT`, and `FractalDelta`. Note: this demonstrates high stability on well-conditioned values, **not** immunity to adversarial scale ping-ponging (e.g., alternating $\pm 10^7$ and $10^{-3}$ without rebasing), where compensated summation or periodic rebase remains necessary for strict bounds.
