# DNADS - Difference-Native Algebraic Data Structures (CK0 Specification)

> **Core Thesis:** Storage should scale with *information*. Computation should scale with *differences*.

## 1. Problem Statement

Given a collection of dynamic, forkable $N$-dimensional vectors (or binary sets as the $\{0,1\}^N$ special case) evolving via `fork()`, `set(idx, val)`, and `get(idx)`, support **exact** pairwise algebraic queries between arbitrary versions $A, B$:

- Inner product: $\langle A, B \rangle = \sum_{i=0}^{N-1} A_i B_i$
- Squared Euclidean distance: $\|A - B\|_2^2 = \sum_{i=0}^{N-1} (A_i - B_i)^2$
- Cosine similarity: $\frac{\langle A, B \rangle}{\|A\|_2 \|B\|_2}$
- Binary set intersection cardinality & Jaccard similarity (special case $A, B \in \{0,1\}^N$)

in time sublinear in $N$ - and critically, sublinear in the **sum** of differences $|\Delta_A| + |\Delta_B|$ - without decompressing or materializing full vectors.

---

## 2. Prior Art & Novelty Positioning

| Prior Art | What It Solves | Boundary with DNADS |
|---|---|---|
| **Gagie, He, Navarro (arXiv:2601.23240, 2026)** | Static MST compression of sets via symmetric differences (`access`, `member`, `pred/succ`, `support`). | Static construction; does not provide dynamic `fork/set` or sublinear pairwise algebraic queries. |
| **Navarro (arXiv:2610.35362, 2026)** | Survey & *Sparse Straight-Line Factorization* for computation-friendly matrix compression ($Mv$, $M_1 M_2$). | Optimized for **static batch** linear algebra proportional to total compressed matrix size; not an online, forkable primitive for arbitrary **pairwise** $O(\min(|\Delta_A|, |\Delta_B|))$ queries. |
| **Augmented Persistent Trees (APT / CHAMP / CoW Roaring)** | Structural sharing with cached subtree norms and `ptr_eq` shortcut on identical subtrees. | Cannot skip a subtree modified by *only one* side (`ptr_eq` fails); under scattered edits hitting distinct leaves, pairwise query scales as $O((|\Delta_A| + |\Delta_B|) \log_B N)$ (upper bound / observed behavior when single-sided edits are unclustered). |
| **Differential Dataflow** | Incremental dataflow maintenance of streaming computations over differences. | Streaming operator engine, not an in-memory random-access algebraic primitive for arbitrary version pairs. |

**Key Theoretical & Empirical Separation (DNADS vs. APT):**
When $A$ differs from a shared base $S$ in $|a|$ coordinates and $B$ differs in $|b|$ coordinates (with $|a| \ll |b|$ and scattered edits touching distinct leaves):
- **Pointer-equality APT** must traverse every leaf/path modified by *either* $A$ or $B$ (observed $O((|a| + |b|) \log_B N)$ in the scattered regime; fewer paths when edits share tree paths).
- **DNADS (Delta-Algebra / Fractal Delta)** folds single-sided modifications into $O(1)$ cached scalars and only touches the intersection of modified coordinates/regions: $O(1 + \min(|a|, |b|))$.

---

## 3. Mathematical Foundation

### 3.1 Single-Base Delta-Algebra (CK1)

Represent $A = S + a$ and $B = S + b$ over an immutable base $S \in \mathbb{R}^N$, where $a, b$ are sparse signed deltas. Each version maintains three `f64` scalar invariants updated in $O(1)$ per `set`:

$$c_A = \langle S, a \rangle, \qquad q_A = \langle a, a \rangle = \|a\|_2^2, \qquad n_A = \|A\|_2^2 = \|S\|_2^2 + 2c_A + q_A$$

Then for any $A, B$ sharing base $S$:

$$\langle A, B \rangle = \|S\|_2^2 + c_A + c_B + \langle a, b \rangle$$
$$\|A - B\|_2^2 = q_A + q_B - 2\langle a, b \rangle$$

Computing $\langle a, b \rangle$ iterates over the smaller sparse delta and probes the larger one, yielding expected time **$O(1 + \min(|a|, |b|))$**.

### 3.2 Theorem: Compositional Fractal Delta (CK3)

Partition $[0, N)$ into $M = \lceil N / K \rceil$ disjoint regions (chunks) of size $K$. Let base directory $S = (S_0, \dots, S_{M-1})$ store $\|S\|_2^2 = \sum_{i=0}^{M-1} \|S_i\|_2^2$.

Version $A$ overrides a sparse set of region indices $E_A \subseteq \{0, \dots, M-1\}$ with arbitrary child representations $A_i$ (which may be a `Delta` over $S_i$, OR a locally rebased `Base` $S'_i \neq S_i$). For each $i \in E_A$, store two `f64` compositional scalars:

$$c_{A,i} = \langle S_i, A_i \rangle - \|S_i\|_2^2, \qquad q_{A,i} = \|A_i - S_i\|_2^2$$

and maintain totals $c_A = \sum_{i \in E_A} c_{A,i}$ and $q_A = \sum_{i \in E_A} q_{A,i}$.

**Theorem (Compositional Exactness):** For *any* two versions $A, B$ sharing root directory $S$ - regardless of whether individual chunks $A_i, B_i$ share the same local base or have independently rebased - the following identities hold identically:

$$\langle A, B \rangle = \|S\|_2^2 + c_A + c_B + \sum_{i \in E_A \cap E_B} \Big(\langle A_i, B_i \rangle - \|S_i\|_2^2 - c_{A,i} - c_{B,i}\Big)$$

$$\|A - B\|_2^2 = q_A + q_B + \sum_{i \in E_A \cap E_B} \Big(\|A_i - B_i\|_2^2 - q_{A,i} - q_{B,i}\Big)$$

**Special Fast Path:** When $i \in E_A \cap E_B$ and both $A_i, B_i$ still share local base $S_i$ with local deltas $a_i, b_i$:
- The inner term for dot product simplifies analytically to $+\langle a_i, b_i \rangle$ (zero subtraction cancellation).
- The inner term for squared L2 simplifies analytically to $-2\langle a_i, b_i \rangle$ (zero subtraction cancellation).

**Complexity:** Only regions in $E_A \cap E_B$ are visited, costing $O(\min(|E_A|, |E_B|))$ at the directory level plus per-region work:
- $O(1)$ if `ptr_eq(A_i, B_i)` or one side equals $S_i$;
- $O(\min(|a_i|, |b_i|))$ (or $O(\min \log \max)$ in L1-resident SoA sorted array) if sharing local base $S_i$;
- $O(K)$ bounded SIMD fallback only for chunks that independently rebased past threshold $\tau$.

### 3.3 Numerical Stability Policy
- All vector values are stored as `f32` (compact memory bandwidth); all algebraic metadata (`norm_sq`, `c_dot`, `q_norm`, `c_region`, `q_region`) are accumulated in `f64` to mitigate catastrophic cancellation when $\|S\|^2 \gg |\langle a, b \rangle|$.
- Squared L2 distance never references $\|S\|_2^2$ on same-base paths, making it immune to base-magnitude cancellation.

---

## 4. Benchmark Plan & Kill Gate

**Baselines:**
1. `DenseVec` - flat `Vec<f32>` full-copy ground truth (exact oracle + SIMD scan baseline).
2. `SingleBaseDelta` (CK1) - flat `FxHashMap` delta over single immutable base.
3. `AugmentedPersistentTree` (CK2) - strong baseline: 32-ary radix tree with 64-element leaves, cached `norm_sq: f64` at every node, and `Arc::ptr_eq` shortcut on both `dot` and `distance_squared`.
4. `FractalDelta` (CK3) - compositional local-base delta with adaptive chunk rebasing.

**Workloads:**
1. **W1 - Asymmetric Drift** ($|a| = 10$, $|b| = 20{,}000$ on $N = 10^6$): tests asymptotic $O(\min)$ separation vs APT's $O(|a|+|b|)$.
2. **W2 - Symmetric Scattered** ($|a| = 500$, $|b| = 500$, disjoint/partial overlap on $N = 10^6$): tests constant factors and cache behavior vs APT.
3. **W3 - Deep Fork Chain** (100 sequential forks, 5 edits/fork, querying arbitrary ancestors & siblings on $N = 10^6$).
4. **W4 - Local Hotspot + Rebase** (heavy edits concentrated in a few chunks triggering local rebase, then querying unaffected + affected chunks).
5. **W5 - Adversarial High Drift** (50% of coordinates modified across all chunks): verifies graceful degradation and identifies breakeven point.

**Kill Gate Criterion:**
`FractalDelta` (CK3) MUST demonstrate a clear, reproducible speedup ($\ge 5\times$ on W1 asymmetric and competitive or faster on W2/W3) AND lower memory footprint than `AugmentedPersistentTree` (CK2), while maintaining `f64`-bounded exactness against `DenseVec`. If not, halt and revise the hypothesis.
