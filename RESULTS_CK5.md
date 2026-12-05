# CK5 - Algebraic Base Bridge (ABB) & CK4.5 Ablation Report

**Machine:** Intel Core i5-10210U (x86_64, AVX2 + FMA, BMI1/POPCNT), L1d = 32 KiB, L2 = 256 KiB, L3 = 6 MiB  
**Compiler:** `rustc 1.89.0`, `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "thin"`  
**Benchmark Hygiene:** Pure system allocator (`ck5_bench`, zero `CountingAlloc`). CK1-CK4.5 baselines remain immutable.  
**Implementation:** [src/bridge.rs](src/bridge.rs), [tests/ck5_correctness.rs](tests/ck5_correctness.rs), [src/bin/ck5_bench.rs](src/bin/ck5_bench.rs)  
**Raw Data:** [results/ck5_budget_frontier.csv](results/ck5_budget_frontier.csv)

---

## 1. Fundamental Limits & Architecture of Algebraic Base Bridge (ABB)

Given two versions anchored to **different** bases $A = S + a$ and $B = T + b$ ($S \neq T$):

- **Information-Theoretic Limit:** If $S, T \in \mathbb{R}^N$ are independent, previously unseen dense bases, exact $\langle S, T \rangle$ requires $\Omega(N)$ reads at least once. CK5 makes no claim of sublinear exact algebra on unpreprocessed independent dense pairs.
- **Three-Regime Design (`BridgeRegistry`):**
  1. **Regime 0 - Same Base (`u == v`):** Zero-overhead delegation to CK4.5 `AdaptiveFractal`.
  2. **Regime 1 - Sparse Lineage Bridge (`T = S + δ_ST`, or sibling bases `S_1, S_2` sharing parent `S_0`):**
     Rebasing via `rebase_with_bridge(&v)` registers an $O(1)$-built lineage edge (`dot_st = ||S||^2 + c_v`, `l2_st = q_v`, `delta_st = v.fork()` - $O(K)$ memory for $K$ rebased bases, **not** $O(K^2)$) and breaks the $O(|a|+|b|)$ barrier:
     $$\langle A, B \rangle = \langle S, T \rangle + c_A + c_B + \langle \delta_{ST}, a \rangle - \langle \delta_{ST}, b \rangle + \langle a, b \rangle$$
     $$\|A - B\|_2^2 = \|S - T\|_2^2 + q_A + q_B - 2\langle \delta_{ST}, a \rangle + 2\langle \delta_{ST}, b \rangle - 2\langle a, b \rangle$$
     Cost: **$O\big(1 + \min(|a|, |b|) + \min(|\delta_{ST}|, |a|) + \min(|\delta_{ST}|, |b|)\big)$**.
     Sibling bases $S_1 = S_0 + \delta_1$ and $S_2 = S_0 + \delta_2$ similarly compose without touching $N$.
  3. **Regime 2 - Independent Dense Bases ($S \perp T$) with Bounded LRU Bridge Cache:**
     Computes $(\langle S, T \rangle, \|S - T\|_2^2)$ once (skipping any structurally shared `Arc::ptr_eq` chunks in $O(1)$), stores the 24-byte bridge payload in a hard-capped LRU cache (`max_dense_bridges`), and answers all subsequent cross-base version queries in **$O(1 + |a| + |b|)$**.

---

## 2. Part 1 - Breaking the $O(|a| + |b|)$ Barrier Across Different Bases

Setup: $|\delta_{ST}| = 50$ edits separating base $S$ and rebased base $T$ (and sibling $T_2$); $|a| = 10$ edits on $S$; $|b| = 20{,}000$ edits on $T$:

| Dimension ($N$) | Method | `dot` | `l2` | Speedup vs `DenseVec` (`dot`) | Speedup vs Cached Dense $O(|a|+|b|)$ |
|---:|---|---:|---:|---:|---:|
| **1,000,000** | `DenseVec` ($O(N)$) | 1.41 ms | 1.29 ms | 1.0× | 0.08× |
| | Cached Dense Bridge $O(|a|+|b|)$ | 119.28 µs | 23.62 µs | 11.8× | 1.0× |
| | **Sparse Parent-Child ABB ($O(\min)$)** | **1.30 µs** | **1.38 µs** | **1,083.5×** | **91.8×** |
| | **Sparse Sibling ABB ($O(\min)$)** | **2.91 µs** | **3.19 µs** | **485.0×** | **41.0×** |
| **10,000,000** | `DenseVec` ($O(N)$) | 11.46 ms | 12.27 ms | 1.0× | 0.01× |
| | Cached Dense Bridge $O(|a|+|b|)$ | 107.65 µs | 8.70 µs | 106.5× | 1.0× |
| | **Sparse Parent-Child ABB ($O(\min)$)** | **2.05 µs** | **2.03 µs** | **5,602.1×** | **52.5×** |
| | **Sparse Sibling ABB ($O(\min)$)** | **4.35 µs** | **4.54 µs** | **2,637.9×** | **24.7×** |

**Key Result:** On asymmetric cross-base queries ($|a| = 10$, $|b| = 20{,}000$, $|\delta_{ST}| = 50$), Sparse Lineage ABB is **52.5×-91.8× faster than Cached Dense $O(|a|+|b|)$** and **1,083×-5,602× faster than `DenseVec`**, proving that $O(\min)$ difference-native scaling extends cleanly across distinct rebased bases.

---

## 3. Part 2 - Truly Independent Dense Bases ($S \perp T$): Cold vs. Amortized

Setup: Two completely independent random dense bases $S \perp T$; 100 versions forked off $S$ (`50` edits each) $\times$ 100 versions forked off $T$ (`50` edits each) = **10,000 cross-base queries**:

| Dimension ($N$) | `DenseVec` (10K pairs est.) | ABB Cold 1st Query (builds 32 B bridge) | ABB Warm Avg / Pair | ABB Total 10K Pairs (incl. cold) | Amortized Speedup |
|---:|---:|---:|---:|---:|---:|
| **1,000,000** | 12,303.8 ms | 1.28 ms | **1.63 µs** | **17.58 ms** | **699.8×** |
| **10,000,000** | 111,706.8 ms | 12.76 ms | **2.94 µs** | **42.19 ms** | **2,647.4×** |

One single $\Theta(N)$ base-pair scan (`12.76 ms` at 10M dims) stored in **~32 bytes** amortizes across 10,000 cross-base pairs to reduce total runtime from **111.7 seconds $\to$ 42.19 ms (2,647×)**.

---

## 4. Part 3 - Memory-Budget vs. Hit-Rate vs. Latency Frontier

Setup: $K = 64$ independent bases ($2{,}016$ unique base pairs), $N = 100{,}000$, 4 versions per base (`25` edits each), $4{,}000$ cross-base queries (`DenseVec` ref = `106.21 µs`):

| Budget Entries (% of $B^2$) | Zipf Hit Rate | Zipf Mean Query | Zipf vs Dense | Uniform Hit Rate | Uniform Mean Query | Uniform vs Dense |
|---:|---:|---:|---:|---:|---:|---:|
| `0` (0%) | 0.0% | 133.29 µs | 0.8× | 0.0% | 144.97 µs | 0.7× |
| `20` (1%, ~640 B) | **85.8%** | 29.54 µs | **3.6×** | 0.9% | 133.18 µs | 0.8× |
| `100` (5%, ~3.2 KiB) | **95.2%** | **8.50 µs** | **12.5×** | 4.9% | 126.43 µs | 0.8× |
| `400` (20%, ~12.8 KiB) | **95.8%** | **8.20 µs** | **12.9×** | 17.9% | 169.54 µs | 0.6× |
| `1008` (50%, ~32 KiB) | 95.8% | 10.44 µs | 10.2× | 41.6% | 88.65 µs | 1.2× |
| `2016` (100%, ~64 KiB) | 95.8% | 7.74 µs | 13.7× | 56.4% | 64.65 µs | 1.6× |

**Honest Boundary:**
- Under **skewed (Zipfian) base popularity**, a **5% budget** (`100` entries $\approx$ 3.2 KiB) achieves **95.2% hit rate** and **12.5× speedup** over `DenseVec` without $O(B^2)$ memory growth.
- Under **uniform random independent base pairs** where cache budget $< 50\%$ of active pairs, LRU thrashing yields `0.6×-0.8×` (slower than `DenseVec` due to miss-handling overhead). Even at 100% budget, 4,000 uniform queries over 2,016 pairs experience 43.6% compulsory cold misses (`1.6×` net speedup). This directly maps the real preprocessing-vs-reuse breakeven.

---

## 5. Addendum - CK4.5 Memory Attribution Ablation

Separating the measured RAM drops from CK4 (`PadBitmap16`) to CK4.5 (`AdaptiveHysteresis`) using the exact `ck45_memory.csv` runs (`100K` retained versions, $N = 10^6$):

| Configuration | 100K Random Tree | 100K Wide Star | 100K Linear Chain | Attributed Mechanism |
|---|---:|---:|---:|---|
| CK4 `PadBitmap16` (`24 B` slots + `Vec` deltas + `K=4096`) | 60.99 MiB | 49.15 MiB | 282.82 MiB | Baseline CK4 |
| CK4.5 `Fixed K=4096 (Thin)` (`8 B` slots + exact `Box` deltas, **no split**) | **49.11 MiB** (−11.88 MiB) | **40.40 MiB** (−8.75 MiB) | 2,705.97 MiB *(dense-CoW cliff)* | **100% of sparse tree/star savings** come from 8-byte thin slots + exact `Box` deltas |
| CK4.5 `AdaptiveHysteresis` (`8 B` slots + exact `Box` + **adaptive `Split(16×256, u8)`**) | **49.11 MiB** | **40.40 MiB** | **137.46 MiB** (−145.36 MiB vs CK4) | **Adaptive `Split` + 1-byte `u8` sub-deltas** drive the 2.06× linear-chain RAM cut AND the 4.5-10.4× clustered speedup |

This cleanly separates representation engineering (thin slots + exact-size slices) from the adaptive recursive algorithm (`Split` + hysteresis).
