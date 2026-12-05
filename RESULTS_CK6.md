# CK6 & CK6.5 - Real-World Validation & Final Audit Report

**Machine:** Intel Core i5-10210U (x86_64, AVX2 + FMA, BMI1/POPCNT), L1d = 32 KiB, L2 = 256 KiB, L3 = 6 MiB  
**Compiler:** `rustc 1.89.0`, `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "thin"`  
**Architecture Status:** CK1-CK4.5 frozen as immutable baselines; CK5 `BridgeRegistry` updated in CK6.5 strictly for correctness with condition-guarded `distance_squared_stable` fallback.  
**Benchmark Hygiene:** Latency ([src/bin/ck6_latency.rs](src/bin/ck6_latency.rs), pure system allocator) strictly separated from retained heap accounting ([src/bin/ck6_memory.rs](src/bin/ck6_memory.rs), `CountingAlloc`).  
**Raw Data:** [results/ck6_memory.csv](results/ck6_memory.csv), `data/redis_tokens.dat`, `data/redis_files.dat` (extracted from `redis/redis` Git history via [scripts/extract_redis_git.py](scripts/extract_redis_git.py)).

---

## Part I - CK5 & CK6.5 Correctness / Reproducibility Audit ([src/bin/ck5_audit.rs](src/bin/ck5_audit.rs))

### 1. Cross-Base Catastrophic Cancellation - Resolved (`2.32%` $\to$ `0.000e0`)
When $S$ and $T$ differ by $+\text{mag}$ on 500 coordinates ($\|S-T\|^2 = 500 \cdot \text{mag}^2$) and deltas $a, b$ cancel that difference down to true $\|A - B\|^2 = 4.000 \times 10^{-6}$:

| `mag` | $\|S - T\|^2$ | True $L_2^2$ | CK5 Unchecked Rel Err | CK6.5 Condition-Guarded `distance_squared` Rel Err |
|---:|---:|---:|---:|---:|
| 10 | $5.00 \times 10^4$ | $4.000 \times 10^{-6}$ | `1.431e-6` | **`0.000e0`** |
| 100 | $5.00 \times 10^6$ | $4.000 \times 10^{-6}$ | `1.033e-4` | **`0.000e0`** |
| 1,000 | $5.00 \times 10^8$ | $4.000 \times 10^{-6}$ | `2.318e-2` (2.32%) | **`0.000e0`** |
| 3,000 | $4.50 \times 10^9$ | $4.000 \times 10^{-6}$ | `2.318e-2` (2.32%) | **`0.000e0`** |

Whenever `est < scale * 1e-8` (>8 digits of `f64` cancellation risk), `BridgeRegistry::distance_squared` automatically falls back to `distance_squared_stable` (which evaluates exact direct $\sum (A_i - B_i)^2$ over the active union of lineage chunks for sparse bridges, or skipping `Arc::ptr_eq` chunks for independent bases).

### 2. Deep Arbitrary-Base Lineage ($S_0 \to S_1 \to \dots \to S_{10}$, 20 edits/rebase, $N = 10^6$)
- **1 hop:** Sparse Parent ABB ($O(\min)$) - `2.80 µs` cold, `143.1 ns` warm.
- **2 / 5 / 10 hops:** Falls back to Dense Bridge Cache on cold query (`328.6 µs` / `701.7 µs` / `867.5 µs` - skipping unmodified `Arc<ChunkBase>` chunks linearly with hop count), then steady-state warm hits in **`205-353 ns`**. Multi-hop sparse composition without caching remains open future work.

### 3. Actual Bridge Heap, Full Rebase Cost & Measured Batched Dense AVX2
- **Actual `BridgeRegistry` heap (2,016 cached bridges, `CountingAlloc`):** **`167,952 B` = `83.3 B / bridge`** (including `FxHashMap` table & load factor, vs 32 B struct payload alone).
- **Full end-to-end `rebase_with_bridge()` ($N = 10^6, K = 4096$):** `0.212 ms` (`+162.8 KiB`, 10 edits) $\to$ `0.589 ms` (`+771.9 KiB`, 50 edits) $\to$ `2.416 ms` (`+3.42 MiB`, 500 edits). Cost is $O(|E| \cdot K)$, not $O(1)$.
- **Actually measured 4×4 cache-tiled AVX2 dense baseline (10,000 cross-base pairs, independent $S \perp T$):**
  - $N = 100\text{K}$: `1,232.84 ms` vs ABB (incl. cold) `11.26 ms` $\implies$ **REAL `109.5×` speedup** (`chk_err = 0.00e0`).
  - $N = 1\text{M}$: `11,463.53 ms` vs ABB (incl. cold) `25.87 ms` $\implies$ **REAL `443.0×` speedup** (`chk_err = 0.00e0`).

### 4. Forensic Audit of Suspicious CK6 Metrics
- **CK6-A2 `3.6 ns` far query:** Confirmed that commits `c[0]..c[88]` in `redis/redis` had 0 file additions/deletions, so `c[10] == c[0]` hit the empty-delta $O(1)$ shortcut. Replaced with the first non-trivial file-changing commit `c[89]` vs `HEAD` (`22.7 ns` - still `68×` faster than APT).
- **CK6-D `0.30 MiB` `SortedSparseVec`:** Confirmed that Zipfian draws with replacement collapsed 150 draws into ~38 unique keys. Fixed to **150 truly distinct NNZ terms/doc**, raising `SortedSparseVec` to **`2.01 MiB`** (matching 1.15 MiB payload + `Vec` capacity).

---

## Part II - Empirical Real Datasets (CK6-A1, CK6-A2)

### CK6-A1 - REAL DATASET: `redis/redis` Git C-Token Evolution
*(500 real commits, 208 `.c/.h` files in `src/`, natural dim $N = 38{,}529$, density `83.5%` $\to$ `99.1%`, median src-commit delta `57` tokens [0.15%], cumulative drift `37.0%`)*

| Structure | Retained Heap | Build | Near `dot` (`c[498],c[499]`) | Far `dot` (`c[5],c[499]`) | Rand-200 Avg |
|---|---:|---:|---:|---:|---:|
| `DenseVec` | 73.50 MiB | 42.02 ms | 46.23 µs | 46.03 µs | 53.71 µs |
| `SortedSparseVec` | 186.72 MiB | 80.13 ms | 110.81 µs | 106.84 µs | 89.50 µs |
| `PersistentSparseTrie` | **6.72 MiB** | 39.37 ms | 3.02 µs | 125.74 µs | 150.27 µs |
| `APT(B=16, L=64)` | 8.68 MiB | 10.93 ms | **1.85 µs** | 51.36 µs | 66.39 µs |
| **`DNADS (CK4.5)`** | 15.60 MiB | 15.39 ms | 21.95 µs | **240.0 ns** | **27.91 µs** |
| **`DNADS+ABB (CK5 reb250)`** | **7.90 MiB** | **7.51 ms** | 14.33 µs | 34.71 µs | 49.69 µs |

- **Key Positive & Architectural Discovery:** On real 83-99%-dense codebase token vectors, `DNADS (CK4.5)` is **#1 fastest on random pairs (`27.91 µs`, `2.38×` vs APT, `5.38×` vs `PersistentSparseTrie`)** and **`214×` faster than APT on far historical commits (`240 ns`)**. Adding periodic CK5 rebasing (`reb250`) cuts retained heap **in half** from `15.60 MiB` $\to$ **`7.90 MiB`** (**beating `APT`'s `8.68 MiB`.**) and achieves the **fastest build time (`7.51 ms`)** by resetting dense-coalesced chunks back to sparse deltas.
- **Preserved Negative Result:** Under 37% linear cumulative drift without rebasing, hysteresis coalescing to `Dense(4096)` causes 16 KiB CoW copies and makes adjacent-tip `Near dot` (`21.95 µs`) **11.9× slower** than `APT` (`1.85 µs`).

### CK6-A2 - REAL DATASET: `redis/redis` Git Binary File-Set Evolution
*(2,000 real commits, natural dim $N = 2{,}639$, cumulative symdiff `25.8%`, non-trivial far pair `c[89]` vs `HEAD`)*

| Structure | Retained Heap | Build | Near `dot` | Far `dot` (`c[89],HEAD`) | Rand-200 Avg |
|---|---:|---:|---:|---:|---:|
| `DenseVec` | 20.20 MiB | 2.81 ms | 2.89 µs | 2.94 µs | 3.59 µs |
| `SortedSparseVec` | 25.49 MiB | 9.35 ms | 4.91 µs | 2.95 µs | 3.74 µs |
| `PersistentSparseTrie` | **0.12 MiB** | 1.75 ms | **2.5 ns** | 801.8 ns | 460.7 ns |
| `APT(B=16, L=64)` | 0.20 MiB | **0.32 ms** | 2.7 ns | 1.54 µs | 929.6 ns |
| **`DNADS (CK4.5)`** | 0.31 MiB | 0.59 ms | 2.9 ns | **22.7 ns** | **352.8 ns** |
| `DNADS+ABB (CK5 reb250)` | 0.33 MiB | 0.58 ms | 5.2 ns | 459.1 ns | 1.14 µs |

---

## Part III - Modeled / Synthetic Workloads (CK6-B, CK6-C, CK6-D)

### CK6-B - MODELED WORKLOAD: Temporal Feature Store ($N = 200{,}000$, 1,001 hourly Zipfian snapshots)

| Structure | Retained Heap | Build | Near `dot` | Far `dot` | Rand-200 Avg |
|---|---:|---:|---:|---:|---:|
| `DenseVec` | 763.73 MiB | 367.34 ms | 205.38 µs | 196.56 µs | 222.74 µs |
| `SortedSparseVec` | 1,527.44 MiB | 1,639.05 ms | 491.89 µs | 492.93 µs | 449.15 µs |
| `PersistentSparseTrie` | 2.48 MiB | 38.69 ms | 336.3 ns | 9.58 µs | 6.00 µs |
| `APT(B=16, L=64)` | **2.00 MiB** | 4.14 ms | **194.6 ns** | 5.93 µs | 4.04 µs |
| **`DNADS (CK4.5)`** | 2.28 MiB | 3.79 ms | 441.6 ns | 90.1 ns | **1.65 µs** |
| `DNADS+ABB (CK5 reb250)` | 2.45 MiB | **3.71 ms** | 399.0 ns | **72.9 ns** | 2.87 µs |

### CK6-C - MODELED WORKLOAD: Branching World-State Simulation ($N = 250{,}000$, 1,001-node tree, 64-elem patches)

| Structure | Retained Heap | Build | Near `dot` | Far `dot` | Rand-200 Avg |
|---|---:|---:|---:|---:|---:|
| `DenseVec` | 954.66 MiB | 545.83 ms | 331.25 µs | 413.76 µs | 468.23 µs |
| `SortedSparseVec` | 1,909.30 MiB | 1,699.73 ms | 1.05 ms | 853.29 µs | 958.53 µs |
| `PersistentSparseTrie` | 3.01 MiB | 79.40 ms | 2.93 µs | 3.58 µs | 12.86 µs |
| `APT(B=16, L=64)` | 2.30 MiB | 12.33 ms | 1.65 µs | 1.65 µs | 5.86 µs |
| **`DNADS (CK4.5)`** | **2.22 MiB** | **9.88 ms** | **32.4 ns** | **19.8 ns** | 424.3 ns |
| `DNADS+ABB (CK5 reb250)` | 2.71 MiB | 10.02 ms | 43.3 ns | 27.5 ns | **410.9 ns** |

### CK6-D - MODELED FALSIFICATION: Ultra-Sparse Independent TF-IDF ($N = 100{,}000$, 150 **distinct** NNZ/doc, zero base)

| Structure | Retained Heap | Build | Near `dot` | Far `dot` | Rand-200 Avg |
|---|---:|---:|---:|---:|---:|
| `DenseVec` | 381.88 MiB | 208.22 ms | 123.24 µs | 121.61 µs | 163.42 µs |
| **`SortedSparseVec`** | **2.01 MiB** | **5.82 ms** | **306.0 ns** | **318.8 ns** | **1.30 µs** |
| `PersistentSparseTrie` | 3.46 MiB | 77.36 ms | 344.0 ns | 366.0 ns | 2.36 µs |
| `APT(B=16, L=64)` | 7.47 MiB | 15.94 ms | 2.15 µs | 2.12 µs | 5.54 µs |
| `DNADS (CK4.5)` | 2.44 MiB | 19.11 ms | 452.1 ns | 471.2 ns | 1.94 µs |
| `DNADS+ABB (CK5 reb250)` | 2.60 MiB | 19.43 ms | 398.0 ns | 425.7 ns | 1.66 µs |

**Falsification Confirmed:** On independent ultra-sparse documents over a zero base (150 distinct NNZ out of 100K), plain **`SortedSparseVec` beats DNADS on every single metric** (`2.01` vs `2.44 MiB`, `5.82` vs `19.11 ms` build, `1.30` vs `1.94 µs` random query). Notably, DNADS still beats `PersistentSparseTrie` (`3.46 MiB`, `2.36 µs`) and `APT` (`7.47 MiB`, `5.54 µs`), confirming that its overhead is purely relative to non-persistent flat sparse storage when no shared non-trivial base state exists.

---

## Final CK6.5 Verdict: **READY FOR CK7**
All correctness, numerical cancellation, memory accounting, and dataset-classification audit items are resolved. Ready to package the clean public Rust crate and technical paper.
