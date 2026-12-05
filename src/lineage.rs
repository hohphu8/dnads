//! CK8-B: Multi-Hop Sparse Lineage LCA Bridge (`LineageBridge`)
//!
//! Extends CK5's 1-hop / sibling Algebraic Base Bridge to **arbitrary-depth base lineage trees**
//! (`S_0 -> S_1 -> ... -> S_k`) via Lowest Common Ancestor (LCA) + sparse path delta composition.
//!
//! When two bases `S_u, S_v` share an ancestor `S_L = LCA(u, v)` within `max_lca_hops` and their
//! composed path delta `δ_uv = S_v - S_u` has `<= max_path_delta` nonzeros:
//! - `<S_u, S_v>` and `||S_u - S_v||^2` are computed in `O(|δ_uv|)` WITHOUT scanning `N` floats!
//! - Pairwise `dot(A, B)` runs in `O(1 + min(|a|,|b|) + min(|δ_uv|,|a|) + min(|δ_uv|,|b|))`!
//! - `distance_squared(A, B)` preserves CK6.5's automatic condition-number cancellation guard.

use std::sync::Arc;

use crate::adaptive_v2::{AdaptiveV2, ChunkBase, RegionNode, SubRegion};
use crate::{AlgebraVec, FxHashMap, fx_hashmap};

#[derive(Clone, Copy, Debug, Default)]
pub struct LineageStats {
    pub same_base_hits: u64,
    pub single_hop_hits: u64,
    pub multi_hop_lca_hits: u64,
    pub dense_cache_hits: u64,
    pub dense_cache_misses: u64,
    pub cancellation_fallbacks: u64,
}

#[derive(Clone, Debug)]
struct LineageEdge {
    parent_base_id: u64,
    depth: u32,
    /// Snapshot on `parent_base_id` representing `child = parent + delta_st`.
    delta_st: AdaptiveV2,
    dot_st: f64,
    l2_st: f64,
}

/// Composed sparse path difference `δ_uv = S_v - S_u` cached for multi-hop LCA pairs.
#[derive(Clone, Debug)]
struct SparsePathBridge {
    /// Sorted global coordinate indices where `S_v[idx] != S_u[idx]`.
    coords: Box<[usize]>,
    /// Exact signed difference `S_v[idx] - S_u[idx]` in f64.
    diffs: Box<[f64]>,
    dot_uv: f64,
    l2_uv: f64,
    /// True if `(coords, diffs)` is ordered for `u -> v` (flip sign if queried as `v -> u`).
    from_id: u64,
}

impl SparsePathBridge {
    /// Computes `<δ_uv, delta_vec>` in `O(|δ_uv|)` using point delta lookups into `vec`.
    /// Note: if `|vec|` has fewer modified chunks than `|δ_uv|`, skips chunks not in `vec` in O(1)!
    #[inline]
    fn dot_with_version_delta(&self, vec: &AdaptiveV2) -> f64 {
        let Some(root) = &vec.root else {
            return 0.0;
        };
        let chunk_bits = vec.base_dir.chunk_bits;
        let chunk_mask = vec.base_dir.chunk_mask;
        let shift = vec.base_dir.root_shift;
        let chunks = &vec.base_dir.chunks;

        let mut acc = 0.0f64;
        let mut last_cid = u32::MAX;
        let mut last_reg: Option<&Arc<RegionNode>> = None;

        for (&gidx, &d) in self.coords.iter().zip(self.diffs.iter()) {
            let cid = (gidx >> chunk_bits) as u32;
            if cid != last_cid {
                last_cid = cid;
                last_reg = root.get(cid, shift);
            }
            if let Some(reg) = last_reg {
                let local = (gidx & chunk_mask) as u16;
                acc += d * reg.delta_at(local, &chunks[cid as usize]);
            }
        }
        acc
    }
}

#[derive(Clone, Copy, Debug)]
struct DenseBridgeEntry {
    dot_uv: f64,
    l2_uv: f64,
    last_access: u64,
}

/// CK8-B Multi-Hop Sparse Lineage LCA Bridge Registry for `AdaptiveV2`.
#[derive(Debug)]
pub struct LineageBridge {
    lineage: FxHashMap<u64, LineageEdge>,
    /// Multi-hop sparse path cache for `(min(u,v), max(u,v))`.
    sparse_path_cache: FxHashMap<(u64, u64), Arc<SparsePathBridge>>,
    /// Bounded dense fallback cache for independent bases or dense multi-hop paths.
    dense_cache: FxHashMap<(u64, u64), DenseBridgeEntry>,
    max_dense_bridges: usize,
    max_lca_hops: u32,
    max_path_entries: usize,
    clock: u64,
    stats: LineageStats,
}

impl LineageBridge {
    pub fn new(max_dense_bridges: usize) -> Self {
        Self {
            lineage: fx_hashmap(),
            sparse_path_cache: fx_hashmap(),
            dense_cache: fx_hashmap(),
            max_dense_bridges,
            max_lca_hops: 32,
            max_path_entries: 4_096,
            clock: 0,
            stats: LineageStats::default(),
        }
    }

    pub fn stats(&self) -> LineageStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = LineageStats::default();
    }

    /// Rebase `version` into a fresh `AdaptiveV2` base `T = S + δ_ST`, recording its lineage edge.
    pub fn rebase_with_bridge(&mut self, version: &AdaptiveV2) -> AdaptiveV2 {
        let parent_id = version.base_id();
        let parent_depth = self.lineage.get(&parent_id).map_or(0, |e| e.depth);
        let dot_st = version.base_dir.norm_sq + version.c_total();
        let l2_st = version.q_total();
        let child = version.materialize_as_new_base();
        let child_id = child.base_id();

        self.lineage.insert(
            child_id,
            LineageEdge {
                parent_base_id: parent_id,
                depth: parent_depth + 1,
                delta_st: version.fork(),
                dot_st,
                l2_st,
            },
        );
        child
    }

    /// Collects all candidate modified global coordinate indices from an `AdaptiveV2` edge,
    /// returning `false` if total unique candidates exceed `budget` (e.g., dense edge).
    fn collect_sparse_edge_coords(
        v: &AdaptiveV2,
        coords_set: &mut FxHashMap<usize, ()>,
        budget: usize,
    ) -> bool {
        let Some(root) = &v.root else {
            return true;
        };
        let chunk_size = 1usize << v.base_dir.chunk_bits;
        let chunks = &v.base_dir.chunks;
        let mut ok = true;

        root.for_each_region(v.base_dir.root_shift, 0, &mut |cid, reg| {
            if !ok {
                return;
            }
            let base_off = (cid as usize) * chunk_size;
            let s_base = &chunks[cid as usize];
            match reg.as_ref() {
                RegionNode::Sparse { keys, .. } => {
                    for &k in keys.iter() {
                        coords_set.insert(base_off + k as usize, ());
                    }
                }
                RegionNode::Split { bitmap, subs, .. } => {
                    let mut bm = *bitmap;
                    let mut idx = 0usize;
                    while bm != 0 {
                        let sub_id = bm.trailing_zeros() as usize;
                        bm &= bm - 1;
                        let sub_off = base_off + (sub_id << 8);
                        let s_sub = s_base.sub_slice(sub_id);
                        match subs[idx].as_ref() {
                            SubRegion::Sparse { keys, .. } => {
                                for &k in keys.iter() {
                                    coords_set.insert(sub_off + k as usize, ());
                                }
                            }
                            SubRegion::Dense { data, .. } => {
                                for (k, (&x, &s)) in data.iter().zip(s_sub.iter()).enumerate() {
                                    if x != s {
                                        coords_set.insert(sub_off + k, ());
                                    }
                                }
                            }
                        }
                        idx += 1;
                    }
                }
                RegionNode::DenseOverlay { .. } => {
                    ok = false;
                }
            }
            if coords_set.len() > budget {
                ok = false;
            }
        });
        ok
    }

    /// Walks parent pointers to find `LCA(u, v)` and returns `(path_from_u_to_lca, path_from_v_to_lca)`.
    /// Returns `None` if `u` and `v` are in disjoint trees or exceed `max_lca_hops`.
    fn find_lca_paths(&self, u: u64, v: u64) -> Option<(Vec<u64>, Vec<u64>)> {
        let mut cu = u;
        let mut cv = v;
        let mut du = self.lineage.get(&cu).map_or(0, |e| e.depth);
        let mut dv = self.lineage.get(&cv).map_or(0, |e| e.depth);

        let mut path_u = Vec::new();
        let mut path_v = Vec::new();
        let mut hops = 0u32;

        while du > dv {
            let e = self.lineage.get(&cu)?;
            path_u.push(cu);
            cu = e.parent_base_id;
            du -= 1;
            hops += 1;
            if hops > self.max_lca_hops {
                return None;
            }
        }
        while dv > du {
            let e = self.lineage.get(&cv)?;
            path_v.push(cv);
            cv = e.parent_base_id;
            dv -= 1;
            hops += 1;
            if hops > self.max_lca_hops {
                return None;
            }
        }
        while cu != cv {
            let eu = self.lineage.get(&cu)?;
            let ev = self.lineage.get(&cv)?;
            path_u.push(cu);
            path_v.push(cv);
            cu = eu.parent_base_id;
            cv = ev.parent_base_id;
            hops += 2;
            if hops > self.max_lca_hops {
                return None;
            }
        }
        Some((path_u, path_v))
    }

    /// Attempts to compose (or retrieve from cache) a SparsePathBridge `δ_uv = S_v - S_u` via LCA.
    fn try_get_sparse_lca_bridge(
        &mut self,
        a: &AdaptiveV2,
        b: &AdaptiveV2,
    ) -> Option<Arc<SparsePathBridge>> {
        let u = a.base_id();
        let v = b.base_id();
        let key = if u < v { (u, v) } else { (v, u) };

        if let Some(cached) = self.sparse_path_cache.get(&key) {
            return Some(Arc::clone(cached));
        }

        let (path_u, path_v) = self.find_lca_paths(u, v)?;
        let mut coords_set: FxHashMap<usize, ()> = fx_hashmap();

        // Collect all coordinates touched by any edge along L->v or L->u.
        for &cid in &path_v {
            let edge = self.lineage.get(&cid)?;
            if !Self::collect_sparse_edge_coords(
                &edge.delta_st,
                &mut coords_set,
                self.max_path_entries,
            ) {
                return None;
            }
        }
        for &cid in &path_u {
            let edge = self.lineage.get(&cid)?;
            if !Self::collect_sparse_edge_coords(
                &edge.delta_st,
                &mut coords_set,
                self.max_path_entries,
            ) {
                return None;
            }
        }

        let mut cand: Vec<usize> = coords_set.into_keys().collect();
        cand.sort_unstable();

        // Compute exact f64 difference δ_uv[gidx] = S_v[gidx] - S_u[gidx] directly from stored bases,
        // avoiding any f32 intermediate rounding drift across multi-hop rebases!
        let chunk_bits = a.base_dir.chunk_bits;
        let chunk_mask = a.base_dir.chunk_mask;
        let su_chunks = &a.base_dir.chunks;
        let sv_chunks = &b.base_dir.chunks;

        let mut coords = Vec::with_capacity(cand.len());
        let mut diffs = Vec::with_capacity(cand.len());
        let mut s_dot_d = 0.0f64;
        let mut l2_uv = 0.0f64;
        for gidx in cand {
            let cid = gidx >> chunk_bits;
            let local = gidx & chunk_mask;
            let su = su_chunks[cid].data[local] as f64;
            let sv = sv_chunks[cid].data[local] as f64;
            let df = sv - su;
            if df != 0.0 {
                coords.push(gidx);
                diffs.push(df);
                s_dot_d += su * df;
                l2_uv += df * df;
            }
        }
        let dot_uv = a.base_dir.norm_sq + s_dot_d;

        let bridge = Arc::new(SparsePathBridge {
            coords: coords.into_boxed_slice(),
            diffs: diffs.into_boxed_slice(),
            dot_uv,
            l2_uv,
            from_id: u,
        });
        if self.sparse_path_cache.len() < 4096 {
            self.sparse_path_cache.insert(key, Arc::clone(&bridge));
        }
        Some(bridge)
    }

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
                    let d = xf - yf;
                    cl += d * d;
                }
                dot += cd;
                l2 += cl;
            }
        }
        (dot, l2)
    }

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
        if let Some(e) = self.dense_cache.get_mut(&key) {
            e.last_access = now;
            self.stats.dense_cache_hits += 1;
            return (e.dot_uv, e.l2_uv);
        }
        self.stats.dense_cache_misses += 1;
        let (dot_uv, l2_uv) = Self::compute_base_pair(s_chunks, t_chunks);
        if self.max_dense_bridges > 0 {
            if self.dense_cache.len() >= self.max_dense_bridges {
                if let Some((&ek, _)) = self.dense_cache.iter().min_by_key(|(_, e)| e.last_access) {
                    self.dense_cache.remove(&ek);
                }
            }
            self.dense_cache.insert(
                key,
                DenseBridgeEntry {
                    dot_uv,
                    l2_uv,
                    last_access: now,
                },
            );
        }
        (dot_uv, l2_uv)
    }

    /// Exact cross-base `dot(A, B)` supporting same-base, 1-hop, multi-hop LCA sparse path,
    /// and bounded dense bridge cache!
    pub fn dot(&mut self, a: &AdaptiveV2, b: &AdaptiveV2) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let u = a.base_id();
        let v = b.base_id();
        if u == v {
            self.stats.same_base_hits += 1;
            return a.dot(b);
        }

        // Fast 1-hop parent-child
        if let Some(edge) = self.lineage.get(&v)
            && edge.parent_base_id == u
        {
            self.stats.single_hop_hits += 1;
            let d_a = edge.delta_st.intersect_cross_base(a);
            let d_b = edge.delta_st.intersect_cross_base(b);
            let ab = a.intersect_cross_base(b);
            return edge.dot_st + a.c_total() + b.c_total() + d_a - d_b + ab;
        }
        if let Some(edge) = self.lineage.get(&u)
            && edge.parent_base_id == v
        {
            self.stats.single_hop_hits += 1;
            let d_b = edge.delta_st.intersect_cross_base(b);
            let d_a = edge.delta_st.intersect_cross_base(a);
            let ab = a.intersect_cross_base(b);
            return edge.dot_st + b.c_total() + a.c_total() + d_b - d_a + ab;
        }

        // CK8-B: Multi-hop Sparse Lineage LCA!
        // Adaptive O(min(|δ_uv|, |a|) + min(|δ_uv|, |b|) + min(|a|, |b|)) cross-term evaluation!
        if let Some(path_bridge) = self.try_get_sparse_lca_bridge(a, b) {
            self.stats.multi_hop_lca_hits += 1;
            let sign = if path_bridge.from_id == u { 1.0 } else { -1.0 };
            let plen = path_bridge.coords.len();
            // d_a = <S_v - S_u, a>
            let d_a = if a.overridden_chunks() < plen {
                a.dot_delta_with_base_diff(&b.base_dir.chunks)
            } else {
                sign * path_bridge.dot_with_version_delta(a)
            };
            // -d_b = <S_u - S_v, b>
            let neg_d_b = if b.overridden_chunks() < plen {
                b.dot_delta_with_base_diff(&a.base_dir.chunks)
            } else {
                -sign * path_bridge.dot_with_version_delta(b)
            };
            let ab = a.intersect_cross_base(b);
            return path_bridge.dot_uv + a.c_total() + b.c_total() + d_a + neg_d_b + ab;
        }

        // Fallback: Independent Dense Bridge Cache
        let (dot_uv, _) = self.get_or_compute_dense_bridge(u, v, &a.base_dir.chunks, &b.base_dir.chunks);
        let t_a = a.dot_delta_with_base(&b.base_dir.chunks);
        let s_b = b.dot_delta_with_base(&a.base_dir.chunks);
        let ab = a.intersect_cross_base(b);
        dot_uv + t_a + s_b + ab
    }

    /// Condition-guarded exact cross-base `distance_squared(A, B)` with automatic cancellation fallback.
    pub fn distance_squared(&mut self, a: &AdaptiveV2, b: &AdaptiveV2) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let u = a.base_id();
        let v = b.base_id();
        if u == v {
            self.stats.same_base_hits += 1;
            return a.distance_squared(b);
        }
        const GUARD: f64 = 1e-8;

        if let Some(edge) = self.lineage.get(&v)
            && edge.parent_base_id == u
        {
            self.stats.single_hop_hits += 1;
            let d_a = edge.delta_st.intersect_cross_base(a);
            let d_b = edge.delta_st.intersect_cross_base(b);
            let ab = a.intersect_cross_base(b);
            let scale = edge.l2_st + a.q_total() + b.q_total();
            let est = scale - 2.0 * d_a + 2.0 * d_b - 2.0 * ab;
            if scale > 0.0 && est < scale * GUARD {
                self.stats.cancellation_fallbacks += 1;
                return self.distance_squared_stable(a, b);
            }
            return est.max(0.0);
        }
        if let Some(edge) = self.lineage.get(&u)
            && edge.parent_base_id == v
        {
            self.stats.single_hop_hits += 1;
            let d_b = edge.delta_st.intersect_cross_base(b);
            let d_a = edge.delta_st.intersect_cross_base(a);
            let ab = a.intersect_cross_base(b);
            let scale = edge.l2_st + b.q_total() + a.q_total();
            let est = scale - 2.0 * d_b + 2.0 * d_a - 2.0 * ab;
            if scale > 0.0 && est < scale * GUARD {
                self.stats.cancellation_fallbacks += 1;
                return self.distance_squared_stable(a, b);
            }
            return est.max(0.0);
        }

        if let Some(path_bridge) = self.try_get_sparse_lca_bridge(a, b) {
            self.stats.multi_hop_lca_hits += 1;
            let sign = if path_bridge.from_id == u { 1.0 } else { -1.0 };
            let plen = path_bridge.coords.len();
            let d_a = if a.overridden_chunks() < plen {
                a.dot_delta_with_base_diff(&b.base_dir.chunks)
            } else {
                sign * path_bridge.dot_with_version_delta(a)
            };
            let neg_d_b = if b.overridden_chunks() < plen {
                b.dot_delta_with_base_diff(&a.base_dir.chunks)
            } else {
                -sign * path_bridge.dot_with_version_delta(b)
            };
            let ab = a.intersect_cross_base(b);
            let scale = path_bridge.l2_uv + a.q_total() + b.q_total();
            let est = scale - 2.0 * d_a - 2.0 * neg_d_b - 2.0 * ab;
            if scale > 0.0 && est < scale * GUARD {
                self.stats.cancellation_fallbacks += 1;
                return self.distance_squared_stable(a, b);
            }
            return est.max(0.0);
        }

        let (_, l2_uv) = self.get_or_compute_dense_bridge(u, v, &a.base_dir.chunks, &b.base_dir.chunks);
        let t_a = a.dot_delta_with_base(&b.base_dir.chunks);
        let s_b = b.dot_delta_with_base(&a.base_dir.chunks);
        let ab = a.intersect_cross_base(b);
        let scale = l2_uv + a.q_total() + b.q_total();
        let est = scale + 2.0 * (a.c_total() - t_a) + 2.0 * (b.c_total() - s_b) - 2.0 * ab;
        if scale > 0.0 && est < scale * GUARD {
            self.stats.cancellation_fallbacks += 1;
            return self.distance_squared_stable(a, b);
        }
        est.max(0.0)
    }

    /// Explicitly cancellation-free `distance_squared` over active union of lineage chunks.
    pub fn distance_squared_stable(&mut self, a: &AdaptiveV2, b: &AdaptiveV2) -> f64 {
        let u = a.base_id();
        let v = b.base_id();
        if u == v {
            return a.distance_squared(b);
        }
        if let Some((pu, pv)) = self.find_lca_paths(u, v) {
            let mut active = Vec::new();
            for &cid in &pu {
                if let Some(e) = self.lineage.get(&cid) {
                    e.delta_st.modified_chunk_ids(&mut active);
                }
            }
            for &cid in &pv {
                if let Some(e) = self.lineage.get(&cid) {
                    e.delta_st.modified_chunk_ids(&mut active);
                }
            }
            a.modified_chunk_ids(&mut active);
            b.modified_chunk_ids(&mut active);
            active.sort_unstable();
            active.dedup();
            return a.direct_l2_on_chunks(b, &active);
        }
        a.direct_l2_full(b)
    }
}
