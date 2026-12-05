# CK4.5 - Adaptive Recursive Chunking Research Report

**Machine:** Intel Core i5-10210U (x86_64, AVX2 + FMA, BMI1/POPCNT), L1d = 32 KiB, L2 = 256 KiB, L3 = 6 MiB  
**Compiler:** `rustc 1.89.0`, `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "thin"`  
**Benchmark Hygiene:** Latency ([src/bin/ck45_latency.rs](src/bin/ck45_latency.rs), pure system allocator, **no `CountingAlloc`**) is strictly separated from exact heap accounting ([src/bin/ck45_memory.rs](src/bin/ck45_memory.rs), dedicated `CountingAlloc`).  
**Immutable Baselines Preserved:** CK1 (`single_base.rs`), CK2 (`apt.rs`), CK3 (`fractal.rs`), CK4 (`pad.rs`).  
**Raw Data:** [results/ck45_memory.csv](results/ck45_memory.csv), [results/ck45_dim_scaling.csv](results/ck45_dim_scaling.csv)

---

## 1. Architectural Contributions of CK4.5 (`AdaptiveFractal`)

Implemented in [src/adaptive.rs](src/adaptive.rs):

1. **Thin 8-Byte Directory Slots (`ThinDirNode`):** Moving `(c_region, q_region)` inside `Arc<RegionNode>` shrinks each directory leaf slot from 24 bytes (CK4) to **8 bytes** (3× smaller max leaf CoW copy: `128 B` vs `384 B`).
2. **Four-State Adaptive Recursive Region (`Shared | Sparse | Split | Dense`):**
   - `Shared`: absent from directory bitmap (`0 B`).
   - `Sparse`: exact-size `Box<[u16]>` + `Box<[f32]>` delta (zero `Vec` spare capacity).
   - `Split`: decomposes a `4096`-float root chunk on demand (`> 24` edits) into a `16`-way `u16` bitmap of `256`-float sub-regions (`SubSparse` using **1-byte `u8` keys = 5 B/entry**, or `SubDense` = `1 KiB`).
   - `Dense` + **Hysteresis (`AdaptiveHysteresis`)**: coalesces a saturated `Split` ($\ge 12/16$ dense sub-chunks) into a contiguous `4096`-float L1-resident `Dense` chunk for W5 throughput, and demotes back to `Sparse` only when total sparse entries drop $\le 10$ with 0 dense sub-chunks (preventing threshold thrashing).
3. **Unified Exact Cross-Delta Kernel $\chi(A_i, B_i; S_i) = \langle A_i - S_i, B_i - S_i \rangle$:** Handles all 6 unordered state pairs of `{Sparse, Split, Dense}` without subtracting $\|S_i\|^2$.
4. **Zero-Cancellation Direct Subtree $L_2$ (`ThinDirNode::l2_direct`):** Returns literal `0.0` on any shared `Arc::ptr_eq` subtree and sums cached `q_sum` on single-sided branches without recursion, eliminating catastrophic cancellation when shared delta norms $q(T) \gg \|A - B\|^2$.

---

## 2. Exact 100,000-Version Memory Scaling (`ck45_memory`, $N = 10^6$, 2 edits/ver)

| Structure | 100K Linear Heap | Linear B/ver | 100K Random Tree Heap | Tree B/ver | 100K Wide Star Heap | Star B/ver |
|---|---:|---:|---:|---:|---:|---:|
| `APT(B=16, L=64)` | 165.00 MiB | 1,730 B | 165.05 MiB | 1,731 B | 165.05 MiB | 1,731 B |
| `CK4 PadBitmap16 (K=4096)` | 282.82 MiB | 2,966 B | 60.99 MiB | 640 B | 49.15 MiB | 515 B |
| `Fixed K=4096 (Thin)` *(note 1)* | 2,705.97 MiB | 28,374 B | 49.11 MiB | 515 B | 40.40 MiB | 424 B |
| `Fixed K=1024 (Thin)` *(note 1)* | 634.62 MiB | 6,654 B | 58.50 MiB | 613 B | 51.40 MiB | 539 B |
| `Fixed K=256 (Thin)` | 140.43 MiB | 1,472 B | 61.35 MiB | 643 B | 52.61 MiB | 552 B |
| `AdaptiveRecursive` | **137.46 MiB** | **1,441 B** | **49.11 MiB** | **515 B** | **40.40 MiB** | **424 B** |
| **`AdaptiveHysteresis`** | **137.46 MiB** | **1,441 B** | **49.11 MiB** | **515 B** | **40.40 MiB** | **424 B** |

*(Note 1: `Fixed K=4096 (Thin)` and `Fixed K=1024 (Thin)` mutate materialized `Dense` chunks directly via CoW without wrapping a secondary delta layer over rebased bases, exposing the exact 16 KiB / 4 KiB dense-CoW cliff once chunks saturate on a 200K-edit linear chain. `AdaptiveRecursive`/`AdaptiveHysteresis` avoids this cliff by splitting into 256-float sparse sub-regions first.)*

**Memory Verdict:** `AdaptiveHysteresis` achieves the **#1 lowest heap footprint on ALL THREE 100K-version topologies simultaneously**:
- **100K Linear:** **`137.46 MiB`** - beats target `< 165 MiB`, beats `APT(B=16, L=64)` by **16.7%**, cuts CK4 by **2.06×**, and cuts CK3 (`1,799 MiB`) by **13.1×**.
- **100K Random Tree:** **`49.11 MiB`** - **19.5% smaller** than CK4 (`60.99 MiB`) and **3.36× smaller** than APT (`165.05 MiB`).
- **100K Wide Star:** **`40.40 MiB`** - **4.09× smaller** than APT (`165.05 MiB`).

---

## 3. Clean CoW Latency & Clustered Read-Amplification (`ck45_latency`, Pure System Allocator)

### 3.1 Fork & First CoW `fork() + set()` Latency (No `CountingAlloc`)

| Structure | `fork()` | CoW @500 | CoW @2,000 | CoW @20,000 | Unshared `set()` |
|---|---:|---:|---:|---:|---:|
| `APT(B=16, L=64)` | 16.0 ns | 992.6 ns | 1.12 µs | 1.12 µs | 219.6 ns |
| `APT(B=32, L=256)` | 17.1 ns | 1.41 µs | 1.48 µs | 1.29 µs | 247.5 ns |
| `FractalDelta` (CK3) | 35.0 ns | 4.91 µs | 5.88 µs | 5.66 µs | 659.1 ns |
| `PadBitmap16` (CK4) | 19.6 ns | **808.6 ns** | 1.26 µs | 1.34 µs | 691.1 ns |
| `Fixed K=256 (Thin)` | 20.2 ns | 1.08 µs | 972.5 ns | 1.24 µs | 664.0 ns |
| **`AdaptiveHysteresis`** | **18.3 ns** | **858.9 ns** | **845.8 ns** | **1.10 µs** | 567.6 ns |

Sub-microsecond CoW mutation is directly confirmed for both CK4 (`808.6 ns` at @500) and CK4.5 `AdaptiveHysteresis` (`858.9 ns` at @500, **`845.8 ns`** at @2,000, and **`1.10 µs`** at @20,000 - faster than both APT baselines across all three edit scales).

### 3.2 Clustered Double-Rebase Read Amplification (512-element blocks, 50% overlap, $N = 10^6$)

| Structure | `1K × 1K` | `10K × 10K` | `50K × 50K` | `200K × 200K` |
|---|---:|---:|---:|---:|
| `APT(B=32, L=256)` | 4.47 µs | 48.55 µs | 214.53 µs | 1.03 ms |
| `CK4 PadBitmap16 (K=4096)` | 10.37 µs | 95.02 µs | 579.13 µs | 2.61 ms |
| `Fixed K=1024 (Thin)` | 4.65 µs | 25.90 µs | 175.46 µs | 716.97 µs |
| `Fixed K=256 (Thin)` | 1.14 µs | 13.68 µs | 79.89 µs | **424.78 µs** |
| `AdaptiveRecursive` | **887.5 ns** | 14.66 µs | 91.21 µs | 643.62 µs |
| **`AdaptiveHysteresis`** | **1.00 µs** | **13.70 µs** | **72.67 µs** | **585.31 µs** |

**Result:** CK4's 8× read-amplification loss against APT is **completely reversed**: `AdaptiveHysteresis` is **4.5×-10.4× faster than CK4** and **1.76×-4.47× faster than `APT(B=32, L=256)`** across all four clustered diagonal scales.

### 3.3 Why `AdaptiveHysteresis` Beats Fixed `K=256` and Pure `AdaptiveRecursive` (W1-W5 Audit)

| Structure (ratio vs CK4 `PadBitmap16`) | W1 Hot | W1 Cold | W2 Hot | W2 Cold | W4 Hot | W4 Cold | W5 `dot` (50% drift) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CK4 PadBitmap16` (baseline) | 520.6 ns (1.00×) | 11.14 µs (1.00×) | 3.85 µs (1.00×) | 35.71 µs (1.00×) | 49.8 ns (1.00×) | 3.65 µs (1.00×) | 2.89 ms (1.00×) |
| `Fixed K=256` | 0.94× | 1.65× | **1.83×** | **2.75×** | **1.79×** | 0.78× | 3.66 ms (**1.27×**) |
| `AdaptiveRecursive` (no coalesce) | 0.93× | 1.34× | 1.40× | 0.95× | 1.74× | 0.62× | 3.58 ms (**1.24×**) |
| **`AdaptiveHysteresis`** | **0.81×** | 1.43× | **1.14×** | 1.41× | **1.03×** | **0.56×** | **2.87 ms (0.99×)** |

*(DenseVec W5 reference: `2.55 ms`.)*

**Honest Trade-Off Note:**
- Hysteresis coalescing recovers **100% of W5 throughput** (`2.87 ms`, `0.99×` vs CK4, vs `3.58-3.66 ms` without coalescing) and holds hot W1 (`0.81×`), W2 (`1.14×`), W4 (`1.03×`), and cold W4 (`0.56×`) within or better than the 15% regression target.
- On **Cold W1 (`1.43×`) and Cold W2 (`1.41×`)**, `AdaptiveHysteresis` currently shows ~41-43% cold-DRAM overhead vs CK4 because `split_threshold = 24` splits chunks on the 20K-edit side (adding one extra `SubRegion` pointer chase on cold misses). Raising `split_threshold` slightly (e.g., `24 -> 48`) is a simple lever if cold-W1 latency is prioritized over linear-chain RAM.

---

## 4. Multi-Scale Dimension Sweep ($N = 10\text{K} \to 10\text{M}$ Dims)

From [results/ck45_dim_scaling.csv](results/ck45_dim_scaling.csv):

| Dimension ($N$) | Structure | Asym `dot` | Sym `dot` | Clustered `dot` | CoW @500 |
|---:|---|---:|---:|---:|---:|
| **10,000** | `DenseVec` | 17.96 µs | 16.70 µs | 16.68 µs | 1.50 µs |
| | `APT(B=32, L=256)` | 17.59 µs | 11.49 µs | 2.06 µs | 701.0 ns |
| | `CK4 PadBitmap16` | 99.7 ns | 85.3 ns | 3.49 µs | 461.6 ns |
| | **`AdaptiveHysteresis`** | **71.1 ns** | **80.2 ns** | **531.6 ns** | **597.2 ns** |
| **100,000** | `DenseVec` | 174.55 µs | 185.63 µs | 173.64 µs | 18.24 µs |
| | `APT(B=32, L=256)` | 251.71 µs | 38.63 µs | 4.70 µs | 782.0 ns |
| | `CK4 PadBitmap16` | 136.1 ns | 322.2 ns | 6.68 µs | 751.6 ns |
| | **`AdaptiveHysteresis`** | **105.6 ns** | **201.7 ns** | **1.22 µs** | **789.7 ns** |
| **1,000,000** | `DenseVec` | 2.24 ms | 1.94 ms | 2.30 ms | 578.89 µs |
| | `APT(B=32, L=256)` | 3.65 ms | 1.28 ms | 46.56 µs | 4.18 µs |
| | `CK4 PadBitmap16` | 1.81 µs | 26.76 µs | 184.24 µs | 1.14 µs |
| | **`AdaptiveHysteresis`** | **500.9 ns** | **5.10 µs** | **17.08 µs** | **843.9 ns** |
| **10,000,000** | `DenseVec` | 23.43 ms | 22.75 ms | 25.95 ms | 44.71 ms |
| (40 MiB/vec) | `APT(B=32, L=256)` | 33.11 ms | 2.96 ms | 106.92 µs | 1.77 µs |
| | `CK4 PadBitmap16` | 4.55 µs | 9.34 µs | 193.13 µs | 930.6 ns |
| | **`AdaptiveHysteresis`** | **4.20 µs** | **7.61 µs** | **29.65 µs** | **765.2 ns** |

At **$N = 10{,}000{,}000$ dimensions**, `AdaptiveHysteresis` beats `APT(B=32, L=256)` by **7,883×** on Asymmetric `dot`, **389×** on Symmetric `dot`, **3.61×** on Clustered `dot` (**6.5×** faster than CK4), and achieves **`765.2 ns`** CoW mutation (**2.3× faster than APT**, **58,400× faster than `DenseVec`**).

---

## 5. High-Magnitude Shared-Subtree Numerical Cancellation Stress Test

From [tests/ck45_correctness.rs](tests/ck45_correctness.rs) (`high_magnitude_shared_subtree_cancellation_stress`):
- Setup: 1,000 shared edits of magnitude `3000.0` across 60 chunks ($q(T) \approx 9 \times 10^9$), forked into $A, B$ differing by $\pm 10^{-3}$ on 1 coordinate (true $\|A - B\|_2^2 = 4.000135 \times 10^{-6}$; ratio $q(T) / \|A-B\|^2 \approx 2.25 \times 10^{15}$).
- **CK4 global `q_A + q_B - 2*cross`:** relative error = **`4.636e-2` (4.64% error - catastrophic cancellation)**.
- **CK4.5 `ThinDirNode::l2_direct`:** relative error = **`0.000e0` (exact to full `f64` precision)**.
