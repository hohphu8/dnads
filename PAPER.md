# DNADS: Difference-Native Algebraic Data Structures for Persistent and Evolving High-Dimensional Data

**Status:** Technical Report & Experimental Reference Implementation (v0.1.0, Zero-Dependency Rust)  
**Artifact Repository:** `/home/hohphu/data-structure-research` (`crate dnads`)

---

## Abstract

Many modern software systems maintain large collections of evolving, high-dimensional vectors or sets - such as versioned codebase representations, temporal feature stores, and branching world-state simulations - that share most of their underlying state while differing incrementally across versions. Standard representations force an uncomfortable trade-off: flat dense arrays incur $O(VN)$ storage and $O(N)$ query cost; standard sparse vectors blow up when each individual version has high nonzero density; and structural-sharing persistent trees (such as augmented radix tries or copy-on-write bitmaps) achieve compact storage but must traverse every path modified by *either* operand when computing pairwise inner products or distances.

We present **DNADS (Difference-Native Algebraic Data Structures)**, a persistent, adaptive, compressed data structure that executes exact pairwise algebraic queries - inner product, squared Euclidean distance, cosine similarity, and binary set intersection/Jaccard - directly over difference representations without decompression. DNADS integrates four mechanisms: (1) a **Compositional Fractal Delta** decomposition enabling arbitrary local chunk representations while preserving sublinear skipping at parent levels; (2) a **Persistent Algebraic Directory (PAD)** using thin 8-byte slots in a 16-way compressed bitmap trie with a **Shared-Subtree Cancellation Identity** and a **Zero-Cancellation Direct Subtree $L_2$** traversal that improves both speed and floating-point stability; (3) **Four-State Adaptive Recursive Regions** (`Shared | Sparse | Split | Dense`) with hysteresis to bound copy-on-write payloads and read amplification; and (4) an **Algebraic Base Bridge (ABB)** that extends exact difference-native algebra across distinct bases, breaking the $O(|a|+|b|)$ barrier for lineage-related bases and amortizing independent dense base pairs under a hard memory budget with condition-guarded numerical fallback.

Across 245 synthetic frontier cells, 100,000-version scaling tests, multi-scale sweeps up to $N = 10{,}000{,}000$ dimensions, real `redis/redis` Git commit histories, and modeled workloads, we map both DNADS's gains (up to `379×` cold-cache speedup over tuned Augmented Persistent Trees on asymmetric drift, `1.20×-4.09×` lower heap at 100K versions across all three history topologies, `443×` speedup over measured cache-tiled AVX2 dense batching across independent bases, and `12.3×` faster random-pair queries on branching simulations) and its explicit failure regimes (ultra-sparse zero-base independent documents, uncached uniform dense bases, and adjacent-tip mutations on heavily drifted coalesced chunks).

---

## 1. Introduction

Traditional data structures optimize storage and query complexity as functions of $N$, the dimensionality or cardinality of each object. Yet in versioned, branching, and temporal workloads, $V$ objects of dimension $N$ often possess far lower total information content than $V \cdot N$: each version differs from an ancestor by a small difference $\Delta \ll N$.

Existing approaches typically separate *compression/persistence* from *algebraic computation*:
- **Full Dense Snapshots** provide fast sequential SIMD kernels but require $\Theta(VN)$ memory and $\Theta(N)$ time per pairwise query.
- **Standard Sparse Vectors (CSR)** are optimal when individual objects are ultra-sparse (`NNZ << N`) over a zero base, but degenerate to worse-than-dense storage and scan cost when individual snapshots are moderately or heavily dense (e.g., codebase token vectors at 83-99% density or continuous world states).
- **Augmented Persistent Trees (APT)** with `Arc::ptr_eq` shortcuts compress shared subtrees and skip *identically shared* subtrees in $O(1)$. However, when version $A$ modifies $|a|$ coordinates and version $B$ modifies $|b| \gg |a|$ coordinates from a shared base $S$, any subtree modified *only* by $B$ fails `ptr_eq`, forcing APT to traverse $B$'s edits even though $A$ remained identical to $S$ on those subtrees.

**Design Principle.** DNADS is built around a single principle: *storage should scale with new information, and exact algebraic computation should scale with the differences needed to distinguish two versions.* We make no claim of universal superiority or formal academic novelty over all compressed linear algebra literature; rather, we provide a unified, zero-dependency primitive, prove its algebraic invariants, and empirically chart its exact performance and applicability boundaries.

---

## 2. Related Work and Positioning

| Prior Art | Core Mechanism | Boundary with DNADS |
|---|---|---|
| **Gagie, He, Navarro (arXiv:2601.23240, 2026)** | Static MST compression of set collections via symmetric differences (`access`, `member`, `pred/succ`, `support`). | Static construction over sets; does not provide dynamic `fork/set` or online pairwise linear algebra. |
| **Navarro (arXiv:2610.35362, 2026)** | Survey & *Sparse Straight-Line Factorizations* for computation-friendly matrix compression ($Mv$, $M_1M_2$). | Targets **static batch** linear algebra proportional to total compressed matrix size; DNADS targets **dynamic, forkable, online pairwise** queries scaling with pairwise differences. |
| **CHAMP / HAMT / CoW Roaring Bitmaps** | Structural sharing with compressed bitmap nodes and pointer-equality shortcuts. | Cannot skip single-sided modifications without delta aggregates; DNADS embeds compositional delta scalars inside a compressed bitmap trie. |
| **Differential Dataflow** | Incremental maintenance of streaming relational/dataflow operators over differences. | Streaming execution engine rather than a random-access in-memory algebraic vector primitive for arbitrary version pairs. |

---

## 3. Formal Problem and Algebraic Foundations

Let $S \in \mathbb{R}^N$ be an immutable base vector and let dynamic versions evolve via `fork()`, `get(i)`, and `set(i, v)`. For binary sets, restrict coordinates to $\{0, 1\}^N$; then $\langle A, B \rangle = |A \cap B|$, $\|A - B\|_2^2 = |A \triangle B|$, and Jaccard similarity is $\frac{\langle A, B \rangle}{\|A\|_2^2 + \|B\|_2^2 - \langle A, B \rangle}$.

### 3.1 Single-Base Delta-Algebra (CK1)

Represent $A = S + a$ and $B = S + b$ where $a, b$ are sparse signed deltas. Each version maintains three `f64` invariants updated in $O(1)$ per `set`:
$$c_A = \langle S, a \rangle, \qquad q_A = \|a\|_2^2, \qquad \|A\|_2^2 = \|S\|_2^2 + 2c_A + q_A.$$
Then:
$$\langle A, B \rangle = \|S\|_2^2 + c_A + c_B + \langle a, b \rangle, \qquad \|A - B\|_2^2 = q_A + q_B - 2\langle a, b \rangle.$$
Computing $\langle a, b \rangle$ iterates over the smaller sparse map and probes the larger one, taking expected time $O(1 + \min(|a|, |b|))$.

*Limitation:* Flat single-base hash maps clone the entire accumulated delta map on CoW `fork() + set()`, causing $O(D^2)$ memory growth on linear fork chains of depth $D$ and cache thrashing at high drift.

### 3.2 Theorem 1 - Compositional Fractal Delta (CK3)

Partition $[0, N)$ into $M = \lceil N / K \rceil$ disjoint chunks of size $K$, with immutable base directory $S = (S_0, \dots, S_{M-1})$ and $\|S\|_2^2 = \sum_{i=0}^{M-1} \|S_i\|_2^2$. Version $A$ overrides a subset $E_A \subseteq \{0, \dots, M-1\}$ with arbitrary local representations $A_i$ (which may be sparse deltas over $S_i$, recursively split sub-regions, or locally materialized dense chunks). Define per-region compositional scalars:
$$c_{A,i} = \langle S_i, A_i \rangle - \|S_i\|_2^2, \qquad q_{A,i} = \|A_i - S_i\|_2^2,$$
and totals $c_A = \sum_{i \in E_A} c_{A,i}$, $q_A = \sum_{i \in E_A} q_{A,i}$.

**Theorem 1 (Compositional Exactness).** *For any versions $A, B$ sharing root base $S$, regardless of the internal representations of $A_i, B_i$:*
$$\langle A, B \rangle = \|S\|_2^2 + c_A + c_B + \sum_{i \in E_A \cap E_B} \chi(A_i, B_i; S_i), \qquad \|A - B\|_2^2 = q_A + q_B - 2\sum_{i \in E_A \cap E_B} \chi(A_i, B_i; S_i),$$
*where the unified cross-delta kernel is $\chi(A_i, B_i; S_i) := \langle A_i - S_i, B_i - S_i \rangle$.*

*Proof.* Write $A_i = S_i + \delta_{A,i}$ and $B_i = S_i + \delta_{B,i}$ with $\delta_{A,i} = 0$ for $i \notin E_A$ and $\delta_{B,i} = 0$ for $i \notin E_B$. Note $c_{A,i} = \langle S_i, \delta_{A,i} \rangle$ and $q_{A,i} = \|\delta_{A,i}\|_2^2$. Expanding $\sum_{i=0}^{M-1} \langle S_i + \delta_{A,i}, S_i + \delta_{B,i} \rangle$ yields $\sum_i \|S_i\|_2^2 + \sum_{i \in E_A} c_{A,i} + \sum_{i \in E_B} c_{B,i} + \sum_{i \in E_A \cap E_B} \langle \delta_{A,i}, \delta_{B,i} \rangle$. The $L_2$ identity follows identically from $\|\delta_{A,i} - \delta_{B,i}\|_2^2 = q_{A,i} + q_{B,i} - 2\langle \delta_{A,i}, \delta_{B,i} \rangle$. $\blacksquare$

**Corollary (1-Sided Local-Rebase Shortcut).** When $A_i$ has materialized into a dense chunk (or split region) while $B_i = S_i + b_i$ remains sparse, $\chi(A_i, B_i; S_i) = \sum_{k \in b_i} (A_i[k] - S_i[k]) b_i[k]$ runs in $O(|b_i|)$ rather than $O(K)$.

### 3.3 Theorem 2 - Shared-Subtree Cancellation Identity (CK4)

Organize the override set $E_A$ in a Persistent Algebraic Directory (PAD) where every internal/leaf node $T$ caches $c(T) = \sum_{i \in T} c_{A,i}$ and $q(T) = \sum_{i \in T} q_{A,i}$.

**Theorem 2 (Shared-Subtree Cancellation).** *If two versions $A, B$ sharing root base $S$ reference an identical PAD subtree $T$ (`Arc::ptr_eq`), then every $i \in T$ satisfies $A_i = B_i$, so:*
$$\sum_{i \in T} \chi(A_i, B_i; S_i) = \sum_{i \in T} \|A_i - S_i\|_2^2 = q(T).$$
*Thus an entire identically shared historical subtree collapses to $+q(T)$ in $O(1)$ without descending into $T$.* $\blacksquare$

### 3.4 Zero-Cancellation Direct Subtree $L_2$ (CK4.5)

Although $\|A - B\|_2^2 = q_A + q_B - 2\sum \chi$ is algebraically exact, evaluating it in IEEE 754 `f64` suffers catastrophic cancellation whenever a shared subtree has large norm $q(T) \gg \|A - B\|_2^2$ (Section 7). Instead, CK4.5 computes $L_2^2$ directly over the PAD trie:
$$L_2^2(T_A, T_B) = \begin{cases} 0 & \text{if } \mathrm{ptr\_eq}(T_A, T_B) \\ q(T_A) & \text{if } T_B = \varnothing \\ q(T_B) & \text{if } T_A = \varnothing \\ \sum_{j \in \mathrm{only}_A} q(A_j) + \sum_{j \in \mathrm{only}_B} q(B_j) + \sum_{j \in \mathrm{both}} L_2^2(A_j, B_j) & \text{otherwise.} \end{cases}$$
Because every shared `ptr_eq` subtree contributes literal `0.0` without ever entering an addition/subtraction, shared-history cancellation is completely eliminated while single-sided branches still terminate in $O(1)$ via cached $q(\cdot)$.

### 3.5 Theorem 3 - Algebraic Base Bridge for Distinct Bases (CK5)

Consider two versions anchored to **different** bases: $A = S + a$ and $B = T + b$ ($S \neq T$).

**Information-Theoretic Limit.** If $S, T \in \mathbb{R}^N$ are independent, previously unseen dense vectors, computing exact $\langle S, T \rangle$ requires $\Omega(N)$ coordinate reads at least once.

**Theorem 3 (Sparse Lineage ABB).** *If base $T$ is derived from base $S$ via $T = S + \delta$, with $\langle S, T \rangle$ and $\|S - T\|_2^2 = \|\delta\|_2^2$ recorded on the lineage edge:*
$$\langle A, B \rangle = \langle S, T \rangle + c_A + c_B + \langle \delta, a \rangle - \langle \delta, b \rangle + \langle a, b \rangle,$$
$$\|A - B\|_2^2 = \|\delta\|_2^2 + q_A + q_B - 2\langle \delta, a \rangle + 2\langle \delta, b \rangle - 2\langle a, b \rangle.$$
*Proof.* Substitute $\langle S, b \rangle = \langle T - \delta, b \rangle = c_B - \langle \delta, b \rangle$ and $\langle T, a \rangle = \langle S + \delta, a \rangle = c_A + \langle \delta, a \rangle$ into $\langle S + a, T + b \rangle = \langle S, T \rangle + \langle S, b \rangle + \langle T, a \rangle + \langle a, b \rangle$. The $L_2$ identity follows from $A - B = (a - b) - \delta$. $\blacksquare$

**Sibling Extension.** If $S_1 = S_0 + \delta_1$ and $S_2 = S_0 + \delta_2$ share parent $S_0$, then $\langle S_1, S_2 \rangle = \delta_1.\mathrm{dot}(\delta_2)$ and $\langle A, B \rangle = \langle S_1, S_2 \rangle + c_A + c_B + \langle \delta_2 - \delta_1, a \rangle + \langle \delta_1 - \delta_2, b \rangle + \langle a, b \rangle$.

**Full Complexity Bounds (Including Traversal and Dense Regions).** Let $H = \lceil \log_{16}(N/K) \rceil$ be the PAD height ($H=2$ for $N=10^6, K=4096$; $H=3$ for $N=10^7$). For two versions sharing base $S$, letting $I = E_A \cap E_B$ be colliding root chunks, query cost is:
$$T_{\text{same}}(A, B) = O\Big(V_{\text{visited}} + \sum_{i \in I_{\text{sparse}}} \min(|a_i|, |b_i|) + \sum_{i \in I_{\text{1-sided}}} |s_i| + \sum_{i \in I_{\text{split}}} C_{\text{sub}}(i) + |I_{\text{dense}}| \cdot K\Big),$$
where $V_{\text{visited}} \le H \cdot |I| + 1$ counts non-`ptr_eq` PAD nodes visited via `u16` bitwise intersection, $I_{\text{1-sided}}$ are Sparse$\times$(Dense|Split) collisions, $C_{\text{sub}}(i)$ is the 16-way sub-region cost over `256`-float sub-chunks, and $I_{\text{dense}}$ are double-materialized chunks. For Sparse Lineage ABB across $S \to T = S + \delta$, when all colliding chunks remain sparse, the sparse algebraic work is $O(V_{\text{dir}} + \min(|a|, |b|) + \min(|\delta|, |a|) + \min(|\delta|, |b|))$, plus any dense-chunk fallback terms on double-materialized chunks. For cached independent dense bases ($S \perp T$), after one $\Theta(N)$ build (skipping any `ptr_eq` chunks), steady-state queries run in $O(V_A + V_B + |a| + |b|)$.

---

## 4. System Architecture

The final DNADS primitive (`AdaptiveFractal` + `BridgeRegistry`, zero external crates) consists of three layers:

1. **Thin 16-Way Compressed Bitmap PAD (`ThinDirNode`):** Each internal and leaf node stores a `u16` occupancy bitmap, a compact exact-size `Box<[Arc<...>]>` array (length = `popcount(bitmap)`), and `f64` aggregates `(c_sum, q_sum)`. Moving per-region `(c_region, q_region)` inside `Arc<RegionNode>` shrinks leaf slots from 24 bytes (CK4) to **8 bytes** (max leaf copy = `128 B`, fitting in two cache lines). Bitwise intersection (`ba & bb`, `tzcnt`, `popcnt`) compiles to single BMI1/POPCNT instructions.
2. **Four-State Adaptive Recursive Regions (`RegionNode`):** Each `4096`-float root chunk (`16 KiB`, half of L1d) dynamically transitions across:
   - `Shared`: absent from directory (`0 B`).
   - `Sparse`: exact-size sorted `Box<[u16]>` + `Box<[f32]>` (`6 B/entry`, zero `Vec` spare capacity).
   - `Split`: on exceeding `split_threshold = 24`, decomposes into a `u16` bitmap of up to 16 sub-regions of `256` floats (`1 KiB`). Sparse sub-regions use **1-byte `u8` keys (`5 B/entry`)** and promote individually to `SubDense(256)` above `sub_dense_threshold = 48`.
   - `Dense` + **Hysteresis**: if $\ge 12/16$ sub-regions become `SubDense`, coalesces into a single contiguous `Dense(4096)` slice for sequential AVX2 throughput; if all sub-regions are sparse and total entries drop $\le 10$, demotes back to `Sparse`.
3. **Condition-Guarded Algebraic Base Bridge (`BridgeRegistry`):** Maintains $O(K)$ parent-child lineage edges (`rebase_with_bridge`) and a hard-capped LRU cache (`max_dense_bridges`) for independent dense pairs. For `distance_squared`, the fast algebraic estimate `est` is checked against magnitude scale `scale = l2_st + q_a + q_b`; if `est < scale * 1e-8` (>8 decimal digits lost), execution automatically falls back to `distance_squared_stable`, which evaluates direct $\sum (A_i - B_i)^2$ over active lineage chunks without subtracting large squared aggregates.

---

## 5. Experimental Methodology and Audit Hygiene

All benchmarks ran on an Intel Core i5-10210U (x86_64, AVX2 + FMA, L1d = 32 KiB, L2 = 256 KiB, L3 = 6 MiB) using `rustc 1.89.0` with `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "thin"`.

To avoid common microbenchmark pitfalls, we enforced five audit rules:
1. **Strict Allocator Separation:** Starting in CK4.5, latency binaries (`ck45_latency`, `ck5_bench`, `ck6_latency`) use the pure system allocator with zero accounting overhead, while exact retained heap bytes and allocation counts are measured in separate `CountingAlloc` binaries (`ck45_memory`, `ck6_memory`, `ck5_audit`).
2. **Anti-Hoisting & Cold-Cache Eviction:** All query benchmarks wrap inputs (`black_box(&a)`, `black_box(&b)`) and outputs (`black_box(res)`). Cold-cache tests cycle across **16 independent 4 MiB bases (`64 MiB > 10× L3`)** with an explicit **24 MiB LLC flush** before each sample batch.
3. **Strong Multi-Config Baselines:** We benchmarked against 4 APT configs (`B ∈ {16,32,64}`, `L ∈ {64,256,1024}`), `SortedSparseVec` (CSR), `PersistentSparseTrie` (16-way compressed persistent sparse trie with `Arc::ptr_eq`, no delta-algebra), and an **actually executed** 4×4 cache-tiled AVX2 batched dense kernel (`batched_dense_dot_all`).
4. **Real vs. Modeled Dataset Separation:** Real Git commit histories extracted from `redis/redis` (`CK6-A1`, `CK6-A2`) are strictly separated from modeled workloads (`CK6-B`, `CK6-C`) and deliberate falsification tests (`CK6-D`).
5. **Immutable Historical Checkpoints:** CK1-CK4.5 remain frozen in the repository for direct ablation and regression auditing; all 15 integration tests + crate doc-test pass with zero warnings.

---

## 6. Empirical Evaluation

### 6.1 Performance Frontier and Cold-Cache Audit (CK3.5, $N = 10^6$)

Across **245 drift combinations** (7×7 drift grid from `0.001%` to `50%` × 5 regimes: `uniform_ov0`, `uniform_ov50`, `uniform_ov100`, `clustered_ov50`, `zipf_ov50`):
- Pairwise vs `APT(B=32, L=256)`: `FractalDelta` (CK3) won **234 / 245 cells (95.5%)**, losing 11 cells (6 overall APT wins on clustered double-rebase diagonal, 3 where `SingleBaseDelta` won overall, and 2 at 50%×50% where `DenseVec` won overall).
- Pairwise vs `DenseVec`: won **215 / 245 cells (87.8%)**; Delta-Algebra family (`FractalDelta + SingleBaseDelta`) was overall fastest on **228 / 245 cells (93.1%)**.
- **Cold-Cache Audit (> 10× LLC):** On asymmetric drift (`10` vs `20,000` edits, W1), hot-cache latency (`265.8 ns`, `7,300×` vs APT) rose to **`5.10 µs`** under cold DRAM (reflecting ~40 DRAM misses), while APT remained `1.93 ms` - retaining a genuine **`378.9×` cold-cache speedup**. On local hotspot W4, cold-cache speedup was **`16.0×`** (`2.28 µs` vs `36.51 µs`).

### 6.2 Persistent Directory Exploration and 100K-Version Scaling (CK4 & CK4.5)

Evaluating 4 PAD architectures (`PadBitmap64`, `PadRadix16`, `PadHybrid`, `PadBitmap16`) and 5 chunking strategies at **100,000 retained versions** ($N = 10^6$, 2 random edits/version, exact `CountingAlloc`):

| Structure | 100K Linear Heap | 100K Random Tree Heap | 100K Wide Star Heap | Pure CoW @500 | Pure CoW @2,000 |
|---|---:|---:|---:|---:|---:|
| `APT(B=16, L=64)` | 165.00 MiB | 165.05 MiB | 165.05 MiB | 992.6 ns | 1.12 µs |
| `FractalDelta` (CK3, flat map) | 1,799.47 MiB | 134.61 MiB | 46.11 MiB | 4.91 µs | 5.88 µs |
| `PadBitmap64` (CK4, 64-way) | 450.58 MiB | 70.11 MiB | 50.09 MiB | - | - |
| `PadRadix16` (CK4, fixed 16) | 281.35 MiB | 123.88 MiB | 123.92 MiB | - | - |
| `PadBitmap16` (CK4, 24 B slots) | 282.82 MiB | 60.99 MiB | 49.15 MiB | **808.6 ns** | 1.26 µs |
| `Fixed K=256 (Thin)` | 140.43 MiB | 61.35 MiB | 52.61 MiB | 1.08 µs | 972.5 ns |
| **`AdaptiveHysteresis` (CK4.5)** | **137.46 MiB** | **49.11 MiB** | **40.40 MiB** | **858.9 ns** | **845.8 ns** |

**Memory Ablation Attribution:** Comparing `PadBitmap16` (CK4), `Fixed K=4096 (Thin)`, and `AdaptiveHysteresis` (CK4.5) isolates the two mechanisms:
- **8-byte thin slots + exact-size `Box` deltas** account for 100% of sparse tree/star savings (`60.99 → 49.11 MiB` on Random Tree; `49.15 → 40.40 MiB` on Wide Star).
- **Adaptive recursive `Split(16×256, u8)`** eliminates the dense-CoW cliff on linear histories (`282.82 → 137.46 MiB`, `-92.4%` vs CK3, `1.20×` smaller than `APT(B=16, L=64)`) and reverses CK3.5's clustered double-rebase read amplification by **`4.46×-10.37×`** over CK4 (**`1.76×-4.47×`** faster than `APT(B=32, L=256)`).
- **Hysteresis coalescing** recovers full W5 throughput (`2.87 ms`, `0.99×` vs CK4, within 12.5% of `DenseVec` `2.55 ms`), whereas `Fixed K=256` regresses by `1.27×` on W5 and `2.75×` on cold W2.

### 6.3 Multi-Scale Dimension Sweep ($N = 10\text{K} \to 10\text{M}$)

At **$N = 10{,}000{,}000$** (`40 MiB/vector`), `AdaptiveHysteresis` achieves `4.20 µs` asymmetric `dot` (**`7,883×`** vs APT `33.11 ms`, **`5,579×`** vs `DenseVec` `23.43 ms`), `7.61 µs` symmetric `dot` (**`389×`** vs APT), `29.65 µs` clustered `dot` (**`3.61×`** vs APT, **`6.5×`** vs CK4), and **`765.2 ns`** CoW mutation (**`2.3×`** faster than APT).

### 6.4 Cross-Base Algebra and Budget Frontier (CK5 & CK5 Audit)

- **Sparse Lineage ABB ($|\delta_{ST}|=50$, $|a|=10$, $|b|=20{,}000$):** At $N = 10^7$, Sparse Parent-Child ABB runs in **`2.05 µs`** (**`52.5×` faster than Cached Dense $O(|a|+|b|)$ `107.65 µs`** and **`5,602×` faster than `DenseVec` `11.46 ms`**); Sparse Sibling ABB runs in **`4.35 µs`** (**`2,638×`**).
- **Independent Dense Bases ($S \perp T$, 10,000 cross-base pairs, actually measured batched dense AVX2):** At $N = 10^6$, 4×4 cache-tiled AVX2 dense batching took `11,463.5 ms` vs ABB (including cold bridge build) **`25.87 ms`** (**real `443.0×` speedup**, `chk_err = 0.00e0`). Actual `BridgeRegistry` heap averaged **`83.3 B/bridge`** (2,016 bridges = `167.9 KiB` including `FxHashMap` overhead).
- **Memory-Budget Frontier ($K = 64$ independent bases = 2,016 pairs, 4,000 queries):** Under Zipfian base popularity, a **5% budget (`100` entries)** achieved **95.2% hit rate** and **`12.5×` speedup**. Under uniform random access, budgets $< 50\%$ thrashed (`0.6×-0.8×`), and even a 100% budget hit `56.4%` (matching the theoretical compulsory-miss expectation $1 - \frac{2016}{4000}[1 - (1 - \frac{1}{2016})^{4000}] \approx 56.5\%$).

### 6.5 Real-World Datasets and Modeled Validation (CK6 & CK6.5)

| Workload (Type) | Dim ($N$) | Retained Heap (`DNADS` / `DNADS+ABB` vs Best Baseline) | Random-200 Avg (`DNADS` vs `APT` / `Sparse` / `Dense`) | Key Finding |
|---|---:|---|---|---|
| **CK6-A1: `redis/redis` C-Tokens** *(REAL, 500 commits, 83-99% dense, 37% drift)* | 38,529 | `15.60` / **`7.90 MiB`** vs `APT 8.68`, `PST 6.72`, `Dense 73.5`, `Sparse 186.7` | **`27.91 µs`** vs `66.39` / `89.50` / `53.71 µs` (`2.38×` vs APT; Far: `240 ns` = `214×`) | Periodic CK5 rebase cuts heap 2× (beating APT) and is fastest to build (`7.51 ms`); un-rebased coalescing hurts adjacent-tip `Near` (`21.95` vs `1.85 µs`). |
| **CK6-A2: `redis/redis` File-Set** *(REAL, 2,000 commits, 26% symdiff)* | 2,639 | `0.31 MiB` vs `PST 0.12`, `APT 0.20`, `Dense 20.2` | **`352.8 ns`** vs `929.6` / `3,740` / `3,590 ns` (Far `c[89]` vs HEAD: **`22.7 ns`**, `68×` vs APT) | Even at 1-chunk $N=2{,}639$, DNADS is `#1` on random pairs and `65×` smaller than Dense. |
| **CK6-B: Temporal Feature Store** *(MODELED, 1,001 Zipfian snapshots)* | 200,000 | `2.28 MiB` vs `APT 2.00`, `Dense 763.7`, `Sparse 1,527` | **`1.65 µs`** vs `4.04` / `449.2` / `222.7 µs` (`2.45×` vs APT; Far: `90.1 ns` = `66×`) | `335×` smaller than Dense, `670×` smaller than Sparse, `#1` on random & far queries. |
| **CK6-C: Branching World-State** *(MODELED, 1,001-node tree, 64-elem patches)* | 250,000 | **`2.22 MiB`** vs `APT 2.30`, `PST 3.01`, `Dense 954.7` | **`424.3 ns`** (`410.9 ns` ABB) vs `5.86` / `958.5` / `468.2 µs` (**`13.8×` vs APT**) | Sweet spot: `#1` in heap, build (`9.88 ms`), Near (`32.4 ns`), Far (`19.8 ns`), and random pairs. |
| **CK6-D: Ultra-Sparse Independent TF-IDF** *(MODELED FALSIFICATION, 150 distinct NNZ, zero base)* | 100,000 | `2.44 MiB` vs **`Sparse 2.01`**, `PST 3.46`, `APT 7.47` | `1.94 µs` vs **`Sparse 1.30 µs`**, `PST 2.36`, `APT 5.54` | **Falsified as expected:** plain `SortedSparseVec` wins RAM, build (`3.3×`), and query (`1.5×`) over a zero base. |

---

## 7. Numerical Stability Analysis

Incremental `f64` metadata (`c_sum`, `q_sum`) is algorithmically exact (0.0 error on integer/binary sets, `< 1e-15` relative error over $10^6$ well-conditioned `[-10, 10]` overwrites), but naive global subtraction fails under extreme scale cancellation:
- **Same-Base Shared-Subtree Cancellation ($q(T) \approx 9 \times 10^9$, true $L_2^2 = 4 \times 10^{-6}$):** Global `q_A + q_B - 2*cross` (CK4) suffered **`4.64%` relative error**, while CK4.5's `l2_direct` returned **`0.000e0`** relative error.
- **Cross-Base Cancellation ($\|S - T\|^2 = 4.5 \times 10^9$, deltas canceling to true $L_2^2 = 4 \times 10^{-6}$):** Unchecked CK5 global $L_2$ suffered **`2.32%` relative error**, while CK6.5's condition-guarded fallback (`est < scale * 1e-8` $\to$ `distance_squared_stable`) reduced relative error to **`0.000e0`** on both Sparse ABB and Dense ABB.

---

## 8. Negative Results, Limitations, and Future Work

To keep claims strictly grounded in evidence, we highlight five observed limitations:
1. **Ultra-Sparse Zero-Base Independence (`CK6-D`):** When vectors have `NNZ << N` over a zero base and share little state, `SortedSparseVec` beats DNADS on all metrics.
2. **Dense-Coalesced Linear Tip CoW (`CK6-A1`):** Under >30% cumulative linear drift without periodic rebasing, chunks coalesced to `Dense(4096)` suffer 16 KiB CoW copies and slower adjacent-tip queries than `APT(L=64)`. Periodic CK5 rebasing mitigates heap bloat (`15.60 → 7.90 MiB`), while **Dense + Sparse Overlay** (allowing a materialized chunk to absorb a tiny secondary delta layer before CoW-copying) is a natural future extension.
3. **Cold-Cache Trade-Off (`CK4.5`):** Splitting root chunks at `split_threshold = 24` improved linear RAM and clustered queries but added `+41%-43%` cold-cache latency on W1/W2 relative to CK4 due to one extra `SubRegion` pointer chase; tuning `split_threshold` exposes this knob directly.
4. **Unshared Mutation Cost:** Exact-size `Box` reallocation on sparse insert makes unshared `set()` (`567 ns`) ~2.5× slower than `APT(B=16, L=64)` (`220 ns`), favoring read-heavy and fork-heavy workloads over tight single-version mutation loops.
5. **Deep Multi-Hop Lineage & Uncached Uniform Bases (`CK5`):** Beyond 1-hop parent-child and sibling bases, CK5 falls back to the Dense Bridge Cache (skipping shared chunks via `ptr_eq`). Multi-hop LCA sparse composition and hardware-counter (`perf`) cache-miss profiling remain future work.

---

## 9. Conclusion

DNADS demonstrates that combining compressed persistent directories, adaptive recursive region states, compositional delta aggregates, and bounded cross-base algebraic bridges yields a practical, zero-dependency primitive for **persistent high-dimensional data with shared information and algebraic queries**. Its strongest validated domains - branching simulations, temporal dense feature stores, and evolving repository revision analysis - achieve simultaneous memory reductions and multi-order-of-magnitude exact query speedups over dense, sparse, and persistent-tree baselines, while its negative boundaries are clearly delineated and reproducible.

---

## 9. Post-CK7 Extensions: `DenseOverlay`, Multi-Hop LCA, and Collection-Scale Batch Algebra (CK8-CK9)

Full tables, raw CSVs, and trade-off analyses appear in `RESULTS_CK8_CK9.md`.

1. **CK8-A (`AdaptiveV2` / `DenseOverlay`, `src/adaptive_v2.rs`)**: Replaces flat coalesced `Dense(4096)` buffers with an immutable `Arc<LocalDense>` plus a tiny sorted sparse overlay `(keys, deltas)` and 2-level nested delta-algebra ($\chi = q_L + d_A + d_B + \langle o_A, o_B \rangle$ in $O(\min(|o_A|, |o_B|))$). On real `redis/redis` commit history (500 commits, $N=38{,}529$, 37% linear drift, zero manual rebasing), `DenseOverlay` cuts near-tip `dot` by **`16.4×`** vs CK4.5 (`20.65 µs → 1.26 µs`, beating `APT(16,64)` at `1.63 µs`), cuts build time to **`13.41 ms`** (fastest overall), and slashes retained heap from `15.60 MiB` to **`8.87 MiB`** (`overlay=48`) / **`7.61 MiB`** (`overlay=96`, beating `APT`'s `8.68 MiB` by `12.3%`). Trade-off: far coalesced pairs with different `LocalDense` bases incur ~`1.25×` overlay cross-term overhead over CK4.5 (`30.4` vs `24.0 µs`, still `1.54×` faster than APT).
2. **CK8-B (`LineageBridge`, `src/lineage.rs`)**: Generalizes CK5's 1-hop/sibling bridge to arbitrary-depth base trees via Lowest Common Ancestor path delta composition and adaptive `Arc::ptr_eq` chunk-skipping. Across 2-20 hops (plus 8-hop branching cousins) on $N=10^6$, cold first-query latency drops **`10.9×-15.2×`** vs CK5 (`15.5-91.0 µs` vs `198-1,330 µs`), while warm latency remains `0.37-1.39 µs` (`871×-3,293×` faster than `DenseVec`).
3. **CK9 (`BatchSearchEngine`, `src/batch.rs`)**: Elevates DNADS to collection-scale exact analytics over $K$ persistent versions via pointer-keyed DAG memoization of shared `ThinDirNode`, `RegionNode`, `SubRegion`, and `LocalDense` nodes:
   - **1-vs-K Exact Top-10 Cosine Search** (100% exact recall, arbitrary external query $Q \in \mathbb{R}^N$, zero index build): **`3.81 ms` (1T) / `2.20 ms` (4T)** on real Redis 500 commits (`5.6×-9.7×` faster than `DenseVec`); **`17.82 ms` (1T) / `12.02 ms` (4T)** on $K=10{,}000, N=100{,}000$ (`72.1×-106.8×` faster than `DenseVec` `1.28 s`); **`89.58 ms` (1T) / `59.14 ms` (4T)** on **$K=100{,}000, N=1{,}000{,}000$** held in `57.44 MiB` (`372.5 GiB` Dense OOM).
   - **Exact Centroid**: **`44.70 ms`** on $K=10{,}000, N=100{,}000$ (`9.33×` faster than `DenseVec`); **`171.98 ms`** on $K=100{,}000, N=1{,}000{,}000$.
   - **Exact Gram Matrix ($256 \times 256, N=100{,}000$)**: **`38.84 ms`** (`99.07×` faster than `DenseVec`, `11.96×` faster than `APT`).

4. **CK10 (`BitDeltaSet` & `BitBatchEngine`, `src/bitset.rs`, full report in `RESULTS_CK10_CK11.md`)**: Specializes DNADS to exact Boolean XOR-Delta Algebra over $\mathbb{F}_2$ ($|A| = |S| + \text{signed\_diff}(A)$, $|A \oplus B| = |\Delta_A \oplus \Delta_B|$, $|A \cap B| = (|A|+|B|-|A \oplus B|)/2$) with zero floating-point drift and `DenseOverlay` cancellation. On real `redis/redis` file-sets (2,000 commits, $N=2{,}639$), `BitDeltaSet` uses `0.127 MiB` (`4.43×` < `RoaringCowBitmap`) and runs `15×-340×` faster Jaccard queries. On 10,000 evolving 1M-bit sets (50% density, 4 flips/ver), `BitDeltaSet` uses `6.72 MiB` (`42.8×` < `RoaringCowBitmap` `287.7 MiB`, `177.5×` < `DenseBitset`) with `35.5×` faster random-pair Jaccard (`457 ns`) and `16.3×` faster 1-vs-10K Top-10 Jaccard (`6.43 ms`). Falsification boundary: on ultra-sparse independent sets over a zero base (100 ones in 1M bits), `RoaringCowBitmap` wins heap (`5.88×`) and latency (`1.19×`).
5. **CK11 (`storage`, `src/storage.rs`, full report in `RESULTS_CK10_CK11.md`)**: Pointer-deduplicated binary DAG snapshot format (`DNAD`, bottom-up topological pools, 64-bit FNV-1a checksum) plus append-only streaming `DeltaWalWriter`/`replay_delta_wal`. Achieves `10.6×` disk compression on real Redis Git (`73.5 → 6.93 MiB`), `408.5×` on 10K×100K `AdaptiveV2` (`3.73 GiB → 9.34 MiB`, preserving `Arc::ptr_eq` DAG sharing for `12.4 ms` post-load Top-10 search), and `442.6×` on 100K×1M `BitDeltaSet` (`11.64 GiB → 26.93 MiB`), with `80 B/commit` WAL records replaying at `408K commits/s`.

---

## Appendix: Reproducibility Summary

All experiments are deterministic (fixed xorshift64 seeds) and reproducible from the repository root:
- Correctness & cancellation suites (23 tests + doc-test): `RUSTFLAGS="-C target-cpu=native" cargo test --release`
- CK3.5 frontier (`results/ck35_frontier.csv`): `RUSTFLAGS="-C target-cpu=native" cargo run --release --bin frontier`
- CK4 100K scaling (`results/ck4_scaling.csv`): `RUSTFLAGS="-C target-cpu=native" cargo run --release --bin ck4_bench`
- CK4.5 memory & 10M-dim latency (`results/ck45_memory.csv`, `results/ck45_dim_scaling.csv`): `ck45_memory` & `ck45_latency`
- CK5 ABB & audit (`results/ck5_budget_frontier.csv`): `ck5_bench` & `ck5_audit`
- CK6 real Redis Git + modeled validation (`results/ck6_memory.csv`): `scripts/extract_redis_git.py`, `ck6_memory`, `ck6_latency`
- CK8 `DenseOverlay` & multi-hop LCA (`results/ck8_multihop.csv`, `results/ck8_memory.csv`): `ck8_memory` & `ck8_bench`
- CK9 DAG-memoized 1-vs-K search, centroid & Gram (`results/ck9_batch.csv`): `ck9_bench`
- CK10 `BitDeltaSet` vs `RoaringCowBitmap` (`results/ck10_bench.csv`, `results/ck10_memory.csv`): `ck10_memory` & `ck10_bench`
- CK11 DAG disk snapshots & streaming WAL (`results/ck11_storage.csv`): `ck11_bench`
