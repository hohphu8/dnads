//! CK5: Algebraic Base Bridge (`BridgeRegistry`) — Arbitrary-Base Algebra
//!
//! Removes the single-shared-base restriction of CK1–CK4.5 while explicitly respecting
//! the information-theoretic Omega(N) bound for unseen independent dense bases.
//!
//! Supports three regimes seamlessly behind one API (`dot`, `distance_squared`, `cosine`):
//!
//! 1. **Same Base (`u == v`)**: zero-overhead delegation to `AdaptiveFractal` (CK4.5).
//! 2. **Sparse Lineage Bridge (`T = S + δ_ST`, or sibling bases `S_1, S_2` sharing parent `S_0`)**:
//!    Breaks the `O(|a| + |b|)` barrier across different bases via:
//!      `<A, B> = <S, T> + c_A + c_B + <δ_ST, a> - <δ_ST, b> + <a, b>`
//!      `||A-B||^2 = ||S-T||^2 + q_A + q_B - 2<δ_ST, a> + 2<δ_ST, b> - 2<a, b>`
//!    running in `O(1 + min(|a|,|b|) + min(|δ_ST|,|a|) + min(|δ_ST|,|b|))`!
//! 3. **Independent Dense Bases (`S ⊥ T`) with Memory-Bounded Bridge Cache**:
//!    Computes `(<S, T>, ||S - T||^2)` once (skipping any `Arc::ptr_eq` chunks in O(1)),
//!    caches the 16-byte pair in a strict bounded-capacity Clock/LRU cache (no `O(B^2)` blowup),
//!    and answers all subsequent cross-base version queries in `O(1 + |a| + |b|)`.

use std::sync::Arc;

use crate::adaptive::{AdaptiveFractal, ChunkBase};
use crate::{AlgebraVec, FxHashMap, fx_hashmap};

#[derive(Clone, Copy, Debug, Default)]
pub struct BridgeStats {
    pub same_base_hits: u64,
    pub sparse_parent_hits: u64,
    pub sparse_sibling_hits: u64,
    pub dense_cache_hits: u64,
    pub dense_cache_misses: u64,
    pub dense_cache_evictions: u64,
    /// Number of times `distance_squared` detected catastrophic cancellation and fell back
    /// automatically to the cancellation-free `distance_squared_stable` path.
    pub cancellation_fallbacks: u64,
}

#[derive(Clone, Debug)]
struct LineageEdge {
    parent_base_id: u64,
    /// `delta_st` is an `AdaptiveFractal` snapshot anchored to `parent_base_id`
    /// representing `child_base = parent_base + delta_st`.
    delta_st: AdaptiveFractal,
    dot_st: f64,
    l2_st: f64,
}

#[derive(Clone, Copy, Debug)]
struct CachedDenseBridge {
    dot_st: f64,
    l2_st: f64,
    last_access: u64,
}

/// Memory-bounded Algebraic Base Bridge Registry for arbitrary-base queries over `AdaptiveFractal`.
#[derive(Debug)]
pub struct BridgeRegistry {
    /// Child base_id -> lineage edge to parent base (O(K) memory for K rebased bases).
    lineage: FxHashMap<u64, LineageEdge>,
    /// Bounded cache of `(min_id, max_id) -> (dot_st, l2_st)` for independent dense bases.
    dense_cache: FxHashMap<(u64, u64), CachedDenseBridge>,
    /// Hard maximum number of cached dense base pairs (0 disables caching).
    max_dense_bridges: usize,
    clock: u64,
    stats: BridgeStats,
}

impl BridgeRegistry {
    /// Creates a registry with a hard cap of `max_dense_bridges` cached dense base pairs.
    /// Each cached dense bridge uses ~32 bytes in the hash table (e.g., 65,536 pairs ≈ 2 MiB).
    pub fn new(max_dense_bridges: usize) -> Self {
        Self {
            lineage: fx_hashmap(),
            dense_cache: fx_hashmap(),
            max_dense_bridges,
            clock: 0,
            stats: BridgeStats::default(),
        }
    }

    pub fn stats(&self) -> BridgeStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = BridgeStats::default();
    }

    pub fn dense_cache_len(&self) -> usize {
        self.dense_cache.len()
    }

    pub fn lineage_len(&self) -> usize {
        self.lineage.len()
    }

    /// Rebase `version` (currently anchored to base `S`) into a fresh base `T = S + δ_ST`,
    /// structurally sharing all unchanged chunks with `S` and registering an O(1)-built
    /// Sparse Lineage Bridge `(S -> T)` in this registry.
    pub fn rebase_with_bridge(&mut self, version: &AdaptiveFractal) -> AdaptiveFractal {
        let parent_id = version.base_id();
        let dot_st = version.base_norm_sq() + version.c_total_val();
        let l2_st = version.q_total_val();
        let child = version.materialize_as_new_base();
        let child_id = child.base_id();

        self.lineage.insert(
            child_id,
            LineageEdge {
                parent_base_id: parent_id,
                delta_st: version.fork(),
                dot_st,
                l2_st,
            },
        );
        child
    }

    /// Compute exact `(dot_st, l2_st)` between two `BaseDirectory` chunk arrays,
    /// exploiting `Arc::ptr_eq` O(1) skips on any structurally shared chunks.
    fn compute_base_pair(s_chunks: &[Arc<ChunkBase>], t_chunks: &[Arc<ChunkBase>]) -> (f64, f64) {
        let mut dot = 0.0f64;
        let mut l2 = 0.0f64;
        for (sc, tc) in s_chunks.iter().zip(t_chunks.iter()) {
            if Arc::ptr_eq(sc, tc) {
                dot += sc.norm_sq;
            } else {
                let mut cd = 0.0f64;
                let mut cl = 0.0f64;
                for (&x, &y) in sc.data.iter().zip(tc.data.iter()) {
                    let xf = x as f64;
                    let yf = y as f64;
                    cd += xf * yf;
                    let diff = xf - yf;
                    cl += diff * diff;
                }
                dot += cd;
                l2 += cl;
            }
        }
        (dot, l2)
    }

    /// Looks up or computes `(dot_st, l2_st)` in the bounded dense bridge cache (with LRU eviction).
    fn get_or_compute_dense_bridge(
        &mut self,
        u: u64,
        v: u64,
        s_chunks: &[Arc<ChunkBase>],
        t_chunks: &[Arc<ChunkBase>],
    ) -> (f64, f64) {
        let key = if u < v { (u, v) } else { (v, u) };
        self.clock += 1;
        let now = self.clock;

        if let Some(entry) = self.dense_cache.get_mut(&key) {
            entry.last_access = now;
            self.stats.dense_cache_hits += 1;
            return (entry.dot_st, entry.l2_st);
        }

        self.stats.dense_cache_misses += 1;
        let (dot_st, l2_st) = Self::compute_base_pair(s_chunks, t_chunks);

        if self.max_dense_bridges > 0 {
            if self.dense_cache.len() >= self.max_dense_bridges {
                // Evict least-recently-used entry (O(B) scan for modest budgets; can be O(1) doubly-linked if needed).
                if let Some((&evict_key, _)) = self
                    .dense_cache
                    .iter()
                    .min_by_key(|(_, e)| e.last_access)
                {
                    self.dense_cache.remove(&evict_key);
                    self.stats.dense_cache_evictions += 1;
                }
            }
            self.dense_cache.insert(
                key,
                CachedDenseBridge {
                    dot_st,
                    l2_st,
                    last_access: now,
                },
            );
        }

        (dot_st, l2_st)
    }

    /// Exact inner product `<A, B>` across ANY two `AdaptiveFractal` versions (same or different bases).
    pub fn dot(&mut self, a: &AdaptiveFractal, b: &AdaptiveFractal) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let u = a.base_id();
        let v = b.base_id();

        // Regime 0: Same base (CK4.5 fast path).
        if u == v {
            self.stats.same_base_hits += 1;
            return a.dot(b);
        }

        // Cross-base algebra requires matching chunk_size (fallback if mismatched).
        if a.chunk_size() != b.chunk_size() {
            let mut acc = 0.0f64;
            for i in 0..a.len() {
                acc += (a.get(i) as f64) * (b.get(i) as f64);
            }
            return acc;
        }

        // Regime 1A: Direct Sparse Parent-Child Lineage Bridge (u -> v, i.e., T = S + δ_ST).
        if let Some(edge) = self.lineage.get(&v)
            && edge.parent_base_id == u
        {
            self.stats.sparse_parent_hits += 1;
            // <A, B> = <S, T> + c_A + c_B + <δ_ST, a> - <δ_ST, b> + <a, b>
            let d_a = edge.delta_st.intersect_cross_base(a);
            let d_b = edge.delta_st.intersect_cross_base(b);
            let ab = a.intersect_cross_base(b);
            return edge.dot_st + a.c_total_val() + b.c_total_val() + d_a - d_b + ab;
        }

        // Regime 1B: Direct Sparse Child-Parent Lineage Bridge (v -> u, symmetric swap).
        if let Some(edge) = self.lineage.get(&u)
            && edge.parent_base_id == v
        {
            self.stats.sparse_parent_hits += 1;
            let d_b = edge.delta_st.intersect_cross_base(b);
            let d_a = edge.delta_st.intersect_cross_base(a);
            let ab = a.intersect_cross_base(b);
            return edge.dot_st + b.c_total_val() + a.c_total_val() + d_b - d_a + ab;
        }

        // Regime 1C: Sparse Sibling Bases (S_1 = S_0 + δ_1, S_2 = S_0 + δ_2 sharing parent S_0).
        if let (Some(e1), Some(e2)) = (self.lineage.get(&u), self.lineage.get(&v))
            && e1.parent_base_id == e2.parent_base_id
        {
            self.stats.sparse_sibling_hits += 1;
            // <S_1, S_2> = δ_1.dot(δ_2) in O(min(|δ_1|, |δ_2|))!
            let dot_s1_s2 = e1.delta_st.dot(&e2.delta_st);
            // <A, B> = <S_1, S_2> + c_A + c_B + <δ_2 - δ_1, a> + <δ_1 - δ_2, b> + <a, b>
            let d2_a = e2.delta_st.intersect_cross_base(a);
            let d1_a = e1.delta_st.intersect_cross_base(a);
            let d1_b = e1.delta_st.intersect_cross_base(b);
            let d2_b = e2.delta_st.intersect_cross_base(b);
            let ab = a.intersect_cross_base(b);
            return dot_s1_s2 + a.c_total_val() + b.c_total_val() + (d2_a - d1_a) + (d1_b - d2_b) + ab;
        }

        // Regime 2: Independent Dense Bases (Bounded-Budget Bridge Cache).
        let (dot_st, _) =
            self.get_or_compute_dense_bridge(u, v, a.base_chunks(), b.base_chunks());
        // <A, B> = <S, T> + <T, a> + <S, b> + <a, b> in O(1 + |a| + |b|)
        let t_a = a.dot_delta_with_base(b.base_chunks());
        let s_b = b.dot_delta_with_base(a.base_chunks());
        let ab = a.intersect_cross_base(b);
        dot_st + t_a + s_b + ab
    }

    /// Condition-guarded exact squared Euclidean distance `||A - B||^2` across ANY two bases.
    ///
    /// Uses the fast O(min) / O(|a|+|b|) algebraic path first, and checks the subtraction
    /// condition number (`est < scale * 1e-8`, indicating >8 digits of f64 cancellation).
    /// When cancellation risk is detected, automatically falls back to `distance_squared_stable`.
    pub fn distance_squared(&mut self, a: &AdaptiveFractal, b: &AdaptiveFractal) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let u = a.base_id();
        let v = b.base_id();

        if u == v {
            self.stats.same_base_hits += 1;
            return a.distance_squared(b);
        }

        if a.chunk_size() != b.chunk_size() {
            return self.distance_squared_stable(a, b);
        }

        const CANCELLATION_GUARD: f64 = 1e-8;

        // Regime 1A: u -> v (T = S + δ_ST)
        if let Some(edge) = self.lineage.get(&v)
            && edge.parent_base_id == u
        {
            self.stats.sparse_parent_hits += 1;
            let d_a = edge.delta_st.intersect_cross_base(a);
            let d_b = edge.delta_st.intersect_cross_base(b);
            let ab = a.intersect_cross_base(b);
            let scale = edge.l2_st + a.q_total_val() + b.q_total_val();
            let est = scale - 2.0 * d_a + 2.0 * d_b - 2.0 * ab;
            if scale > 0.0 && est < scale * CANCELLATION_GUARD {
                self.stats.cancellation_fallbacks += 1;
                return self.distance_squared_stable(a, b);
            }
            return est.max(0.0);
        }

        // Regime 1B: v -> u (S = T + δ_TS)
        if let Some(edge) = self.lineage.get(&u)
            && edge.parent_base_id == v
        {
            self.stats.sparse_parent_hits += 1;
            let d_b = edge.delta_st.intersect_cross_base(b);
            let d_a = edge.delta_st.intersect_cross_base(a);
            let ab = a.intersect_cross_base(b);
            let scale = edge.l2_st + b.q_total_val() + a.q_total_val();
            let est = scale - 2.0 * d_b + 2.0 * d_a - 2.0 * ab;
            if scale > 0.0 && est < scale * CANCELLATION_GUARD {
                self.stats.cancellation_fallbacks += 1;
                return self.distance_squared_stable(a, b);
            }
            return est.max(0.0);
        }

        // Regime 1C: Sibling bases sharing parent S_0
        if let (Some(e1), Some(e2)) = (self.lineage.get(&u), self.lineage.get(&v))
            && e1.parent_base_id == e2.parent_base_id
        {
            self.stats.sparse_sibling_hits += 1;
            let l2_s1_s2 = e1.delta_st.distance_squared(&e2.delta_st);
            let d1_a = e1.delta_st.intersect_cross_base(a);
            let d2_a = e2.delta_st.intersect_cross_base(a);
            let d1_b = e1.delta_st.intersect_cross_base(b);
            let d2_b = e2.delta_st.intersect_cross_base(b);
            let ab = a.intersect_cross_base(b);
            let scale = l2_s1_s2 + a.q_total_val() + b.q_total_val();
            let est = scale + 2.0 * (d1_a - d2_a) - 2.0 * (d1_b - d2_b) - 2.0 * ab;
            if scale > 0.0 && est < scale * CANCELLATION_GUARD {
                self.stats.cancellation_fallbacks += 1;
                return self.distance_squared_stable(a, b);
            }
            return est.max(0.0);
        }

        // Regime 2: Independent Dense Bases
        let (_, l2_st) =
            self.get_or_compute_dense_bridge(u, v, a.base_chunks(), b.base_chunks());
        let st_a = a.dot_delta_with_base_diff(b.base_chunks());
        let ts_b = b.dot_delta_with_base_diff(a.base_chunks());
        let ab = a.intersect_cross_base(b);
        let scale = l2_st + a.q_total_val() + b.q_total_val();
        let est = scale + 2.0 * st_a + 2.0 * ts_b - 2.0 * ab;
        if scale > 0.0 && est < scale * CANCELLATION_GUARD {
            self.stats.cancellation_fallbacks += 1;
            return self.distance_squared_stable(a, b);
        }
        est.max(0.0)
    }

    /// Explicitly cancellation-free squared Euclidean distance `||A - B||^2`.
    ///
    /// Never subtracts large squared base/delta aggregates:
    /// - Same base: delegates to CK4.5's zero-cancellation `l2_direct`.
    /// - Sparse lineage (parent-child or sibling): evaluates `sum (A_i - B_i)^2` strictly over
    ///   the union of chunks touched by `delta_st`, `a`, and `b` (skipping all shared chunks in O(1)).
    /// - Independent dense bases: evaluates direct coordinate-wise `(A_i - B_i)^2` (skipping any
    ///   structurally shared `Arc::ptr_eq` base chunks).
    pub fn distance_squared_stable(&mut self, a: &AdaptiveFractal, b: &AdaptiveFractal) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let u = a.base_id();
        let v = b.base_id();
        if u == v {
            return a.distance_squared(b);
        }
        if a.chunk_size() != b.chunk_size() {
            let mut acc = 0.0f64;
            for i in 0..a.len() {
                let d = (a.get(i) as f64) - (b.get(i) as f64);
                acc += d * d;
            }
            return acc;
        }

        // Sparse parent-child: active union = chunks(delta_st) U chunks(a) U chunks(b)
        if let Some(edge) = self.lineage.get(&v)
            && edge.parent_base_id == u
        {
            let mut active = Vec::new();
            edge.delta_st.modified_chunk_ids(&mut active);
            a.modified_chunk_ids(&mut active);
            b.modified_chunk_ids(&mut active);
            active.sort_unstable();
            active.dedup();
            return a.direct_l2_on_chunks(b, &active);
        }
        if let Some(edge) = self.lineage.get(&u)
            && edge.parent_base_id == v
        {
            let mut active = Vec::new();
            edge.delta_st.modified_chunk_ids(&mut active);
            a.modified_chunk_ids(&mut active);
            b.modified_chunk_ids(&mut active);
            active.sort_unstable();
            active.dedup();
            return a.direct_l2_on_chunks(b, &active);
        }
        // Sparse sibling: active union = chunks(d1) U chunks(d2) U chunks(a) U chunks(b)
        if let (Some(e1), Some(e2)) = (self.lineage.get(&u), self.lineage.get(&v))
            && e1.parent_base_id == e2.parent_base_id
        {
            let mut active = Vec::new();
            e1.delta_st.modified_chunk_ids(&mut active);
            e2.delta_st.modified_chunk_ids(&mut active);
            a.modified_chunk_ids(&mut active);
            b.modified_chunk_ids(&mut active);
            active.sort_unstable();
            active.dedup();
            return a.direct_l2_on_chunks(b, &active);
        }

        // Independent dense bases: direct chunk-by-chunk (skipping any ptr_eq chunks).
        a.direct_l2_with_other(b)
    }

    #[inline]
    pub fn cosine(&mut self, a: &AdaptiveFractal, b: &AdaptiveFractal) -> f64 {
        let denom = (a.norm_sq() * b.norm_sq()).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            self.dot(a, b) / denom
        }
    }
}
