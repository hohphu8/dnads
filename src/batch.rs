//! CK9: DAG-Memoized Batch Algebra & 1-vs-K Exact Search (`BatchSearchEngine`)
//!
//! Exploits the shared Persistent Algebraic Directory DAG across large collections of
//! versions `{V_0, ..., V_{K-1}}`:
//!
//! 1. **1-vs-K Exact Dot / Cosine / L2 / Top-K Search (`score_all_dot`, `top_k_cosine`, `top_k_l2`)**:
//!    Given an arbitrary external query vector `Q ∈ R^N` (unrelated to base `S`):
//!      `<Q, V_j> = <Q, S> + <Q, Δ_j>`
//!    where `<Q, S>` is computed ONCE, and every shared `ThinDirNode`, `RegionNode`, `SubRegion`,
//!    and `LocalDense` pointer in the DAG is evaluated against `Q` **AT MOST ONCE** via pointer memoization!
//!    - Supports both single-threaded and zero-dependency multi-threaded (`std::thread::scope`) execution.
//!    - 100% exact recall (zero approximation / zero index build time!).
//!
//! 2. **Exact Centroid (`exact_centroid`)**:
//!    Computes the exact mean vector `mean(V_0..V_{K-1})` in `O(N + unique_delta_entries)` by
//!    propagating version multiplicities top-down through unique PAD DAG nodes!
//!
//! 3. **Exact Pairwise Gram Matrix (`exact_gram_matrix`)**:
//!    Computes the full `K × K` exact inner-product matrix exploiting Shared-Subtree Cancellation.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use crate::adaptive_v2::{AdaptiveV2, ChunkBase, LocalDense, RegionNode, SubRegion, ThinDirNode};
use crate::{AlgebraVec, FxHashMap, fx_hashmap};

/// A single Top-K search result `(version_index, exact_score)`.
#[derive(Clone, Copy, Debug)]
pub struct TopKHit {
    pub index: usize,
    pub score: f64,
}

#[derive(Clone, Copy)]
struct MinScore(TopKHit);
impl PartialEq for MinScore {
    fn eq(&self, other: &Self) -> bool {
        self.0.score == other.0.score && self.0.index == other.0.index
    }
}
impl Eq for MinScore {}
impl PartialOrd for MinScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinScore {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse score order so BinaryHeap acts as a min-heap on `score` (evicts smallest score first).
        // On equal scores, keep larger `index` at the top so larger indices are evicted first
        // (matching deterministic `sort_by(desc score, asc index)` + `truncate(k)`).
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.index.cmp(&other.0.index))
    }
}

/// Pointer-keyed DAG memoization tables for evaluating `<Q, delta(node)>` at most once per unique node.
struct QueryMemo {
    dir_memo: FxHashMap<usize, f64>,
    reg_memo: FxHashMap<usize, f64>,
    sub_memo: FxHashMap<usize, f64>,
    local_dense_memo: FxHashMap<usize, f64>,
}

impl QueryMemo {
    fn new() -> Self {
        Self {
            dir_memo: fx_hashmap(),
            reg_memo: fx_hashmap(),
            sub_memo: fx_hashmap(),
            local_dense_memo: fx_hashmap(),
        }
    }

    #[inline]
    fn eval_local_dense(
        &mut self,
        lb: &Arc<LocalDense>,
        s_base: &ChunkBase,
        q_chunk: &[f32],
    ) -> f64 {
        let ptr = Arc::as_ptr(lb) as usize;
        if let Some(&val) = self.local_dense_memo.get(&ptr) {
            return val;
        }
        let val: f64 = lb
            .data
            .iter()
            .zip(s_base.data.iter())
            .zip(q_chunk.iter())
            .map(|((&l, &s), &q)| ((l as f64) - (s as f64)) * (q as f64))
            .sum();
        self.local_dense_memo.insert(ptr, val);
        val
    }

    #[inline]
    fn eval_sub(&mut self, sub: &Arc<SubRegion>, s_sub: &[f32], q_sub: &[f32]) -> f64 {
        let ptr = Arc::as_ptr(sub) as usize;
        if let Some(&val) = self.sub_memo.get(&ptr) {
            return val;
        }
        let val = sub.dot_delta_with_slice(s_sub, q_sub);
        self.sub_memo.insert(ptr, val);
        val
    }

    #[inline]
    fn eval_region(&mut self, reg: &Arc<RegionNode>, s_base: &ChunkBase, q_chunk: &[f32]) -> f64 {
        let ptr = Arc::as_ptr(reg) as usize;
        if let Some(&val) = self.reg_memo.get(&ptr) {
            return val;
        }
        let val = match reg.as_ref() {
            RegionNode::Sparse { keys, deltas, .. } => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += (q_chunk[k as usize] as f64) * (d as f64);
                }
                acc
            }
            RegionNode::Split { bitmap, subs, .. } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0.0f64;
                while bm != 0 {
                    let sub_id = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    let start = sub_id << 8;
                    let s_sub = s_base.sub_slice(sub_id);
                    let q_sub = &q_chunk[start..start + s_sub.len()];
                    acc += self.eval_sub(&subs[idx], s_sub, q_sub);
                    idx += 1;
                }
                acc
            }
            RegionNode::DenseOverlay {
                local_base,
                keys,
                deltas,
                ..
            } => {
                let mut acc = self.eval_local_dense(local_base, s_base, q_chunk);
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += (q_chunk[k as usize] as f64) * (d as f64);
                }
                acc
            }
        };
        self.reg_memo.insert(ptr, val);
        val
    }

    fn eval_dir(
        &mut self,
        node: &Arc<ThinDirNode>,
        s_chunks: &[Arc<ChunkBase>],
        query: &[f32],
        chunk_size: usize,
        shift: u32,
        prefix: u32,
    ) -> f64 {
        let ptr = Arc::as_ptr(node) as usize;
        if let Some(&val) = self.dir_memo.get(&ptr) {
            return val;
        }
        let val = match node.as_ref() {
            ThinDirNode::Leaf { bitmap, regions, .. } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0.0f64;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    let cid = (prefix | bit) as usize;
                    let start = cid * chunk_size;
                    let s_base = &s_chunks[cid];
                    let q_chunk = &query[start..start + s_base.data.len()];
                    acc += self.eval_region(&regions[idx], s_base, q_chunk);
                    idx += 1;
                }
                acc
            }
            ThinDirNode::Internal {
                bitmap, children, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0.0f64;
                let child_shift = shift - 4;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    acc += self.eval_dir(
                        &children[idx],
                        s_chunks,
                        query,
                        chunk_size,
                        child_shift,
                        prefix | (bit << shift),
                    );
                    idx += 1;
                }
                acc
            }
        };
        self.dir_memo.insert(ptr, val);
        val
    }
}

/// CK9 DAG-Memoized Batch Algebra & 1-vs-K Exact Search Engine.
pub struct BatchSearchEngine;

impl BatchSearchEngine {
    #[inline]
    fn compute_base_dot(query: &[f32], chunks: &[Arc<ChunkBase>], chunk_size: usize) -> f64 {
        let mut acc = 0.0f64;
        for (cid, cb) in chunks.iter().enumerate() {
            let start = cid * chunk_size;
            let q_slice = &query[start..start + cb.data.len()];
            let partial: f64 = q_slice
                .iter()
                .zip(cb.data.iter())
                .map(|(&q, &s)| (q as f64) * (s as f64))
                .sum();
            acc += partial;
        }
        acc
    }

    /// Computes exact `<query, versions[j]>` for ALL `j in 0..versions.len()`, memoizing every
    /// shared PAD DAG node (supports versions from 1 base or multiple distinct bases!).
    pub fn score_all_dot(query: &[f32], versions: &[&AdaptiveV2]) -> Vec<f64> {
        if versions.is_empty() {
            return Vec::new();
        }
        let mut base_dots: FxHashMap<u64, f64> = fx_hashmap();
        let mut memo = QueryMemo::new();
        let mut out = Vec::with_capacity(versions.len());

        for &v in versions {
            debug_assert_eq!(query.len(), v.len());
            let bid = v.base_id();
            let chunk_size = v.chunk_size();
            let bdot = *base_dots
                .entry(bid)
                .or_insert_with(|| Self::compute_base_dot(query, &v.base_dir.chunks, chunk_size));
            let delta_dot = match &v.root {
                Some(r) => memo.eval_dir(
                    r,
                    &v.base_dir.chunks,
                    query,
                    chunk_size,
                    v.base_dir.root_shift,
                    0,
                ),
                None => 0.0,
            };
            out.push(bdot + delta_dot);
        }
        out
    }

    /// Zero-dependency multi-threaded exact 1-vs-K dot product using `std::thread::scope`.
    /// Each worker thread owns a lock-free `QueryMemo` over its contiguous slice of versions.
    pub fn score_all_dot_parallel(
        query: &[f32],
        versions: &[&AdaptiveV2],
        num_threads: usize,
    ) -> Vec<f64> {
        let n = versions.len();
        if n == 0 {
            return Vec::new();
        }
        let threads = num_threads.max(1).min(n);
        if threads == 1 {
            return Self::score_all_dot(query, versions);
        }

        // Precompute base_dot once per distinct base_id (shared read-only across threads).
        let mut base_dots: FxHashMap<u64, f64> = fx_hashmap();
        for &v in versions {
            let bid = v.base_id();
            base_dots
                .entry(bid)
                .or_insert_with(|| Self::compute_base_dot(query, &v.base_dir.chunks, v.chunk_size()));
        }

        let chunk_len = n.div_ceil(threads);
        let mut out = vec![0.0f64; n];

        std::thread::scope(|scope| {
            let base_dots_ref = &base_dots;
            for (t_idx, out_slice) in out.chunks_mut(chunk_len).enumerate() {
                let start = t_idx * chunk_len;
                let end = (start + out_slice.len()).min(n);
                let ver_slice = &versions[start..end];
                scope.spawn(move || {
                    let mut memo = QueryMemo::new();
                    for (slot, &v) in out_slice.iter_mut().zip(ver_slice.iter()) {
                        let bdot = base_dots_ref[&v.base_id()];
                        let delta_dot = match &v.root {
                            Some(r) => memo.eval_dir(
                                r,
                                &v.base_dir.chunks,
                                query,
                                v.chunk_size(),
                                v.base_dir.root_shift,
                                0,
                            ),
                            None => 0.0,
                        };
                        *slot = bdot + delta_dot;
                    }
                });
            }
        });
        out
    }

    /// Exact 100%-recall Top-K cosine similarity search over `versions` against external `query`.
    pub fn top_k_cosine(query: &[f32], versions: &[&AdaptiveV2], k: usize) -> Vec<TopKHit> {
        if k == 0 || versions.is_empty() {
            return Vec::new();
        }
        let q_norm = query
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if q_norm == 0.0 {
            return (0..k.min(versions.len()))
                .map(|i| TopKHit { index: i, score: 0.0 })
                .collect();
        }
        let dots = Self::score_all_dot(query, versions);
        Self::select_top_k_cosine(&dots, q_norm, versions, k)
    }

    /// Multi-threaded exact 100%-recall Top-K cosine similarity search.
    pub fn top_k_cosine_parallel(
        query: &[f32],
        versions: &[&AdaptiveV2],
        k: usize,
        num_threads: usize,
    ) -> Vec<TopKHit> {
        if k == 0 || versions.is_empty() {
            return Vec::new();
        }
        let q_norm = query
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if q_norm == 0.0 {
            return (0..k.min(versions.len()))
                .map(|i| TopKHit { index: i, score: 0.0 })
                .collect();
        }
        let dots = Self::score_all_dot_parallel(query, versions, num_threads);
        Self::select_top_k_cosine(&dots, q_norm, versions, k)
    }

    fn select_top_k_cosine(
        dots: &[f64],
        q_norm: f64,
        versions: &[&AdaptiveV2],
        k: usize,
    ) -> Vec<TopKHit> {
        let mut heap: BinaryHeap<MinScore> = BinaryHeap::with_capacity(k + 1);
        for (idx, (&dot, &v)) in dots.iter().zip(versions.iter()).enumerate() {
            let v_norm = v.norm_sq().sqrt();
            let score = if v_norm == 0.0 {
                0.0
            } else {
                dot / (q_norm * v_norm)
            };
            if heap.len() < k {
                heap.push(MinScore(TopKHit { index: idx, score }));
            } else if let Some(&MinScore(min_hit)) = heap.peek()
                && (score > min_hit.score
                    || (score == min_hit.score && idx < min_hit.index))
            {
                heap.pop();
                heap.push(MinScore(TopKHit { index: idx, score }));
            }
        }
        let mut res: Vec<TopKHit> = heap.into_iter().map(|m| m.0).collect();
        res.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
        res
    }

    /// Exact centroid `mean(versions)` in `O(N + total_unique_delta_entries)` via DAG multiplicity
    /// propagation! (Avoids `O(K * N)` work completely when versions share a base!)
    pub fn exact_centroid(versions: &[&AdaptiveV2]) -> Vec<f32> {
        assert!(!versions.is_empty());
        let dim = versions[0].len();
        let inv_k = 1.0 / (versions.len() as f64);

        // Group versions by base_id so multi-base collections are also handled cleanly!
        let mut groups: FxHashMap<u64, Vec<&AdaptiveV2>> = fx_hashmap();
        for &v in versions {
            debug_assert_eq!(v.len(), dim);
            groups.entry(v.base_id()).or_default().push(v);
        }

        let mut acc = vec![0.0f64; dim];

        for group in groups.values() {
            let g_len = group.len() as f64;
            let base_dir = &group[0].base_dir;
            let chunk_size = group[0].chunk_size();

            // 1. Add base vector scaled by (g_len / K)
            for (cid, cb) in base_dir.chunks.iter().enumerate() {
                let start = cid * chunk_size;
                let w = g_len * inv_k;
                for (i, &s) in cb.data.iter().enumerate() {
                    acc[start + i] += w * (s as f64);
                }
            }

            // 2. Propagate version multiplicities top-down through unique ThinDirNode pointers!
            //    Each unique node at level L is expanded AT MOST ONCE!
            let mut cur_level: FxHashMap<usize, (Arc<ThinDirNode>, u32, usize)> = fx_hashmap();
            for &v in group {
                if let Some(root) = &v.root {
                    let ptr = Arc::as_ptr(root) as usize;
                    cur_level
                        .entry(ptr)
                        .and_modify(|e| e.2 += 1)
                        .or_insert_with(|| (Arc::clone(root), 0u32, 1));
                }
            }

            let mut shift = base_dir.root_shift;
            let mut region_weights: FxHashMap<usize, (u32, Arc<RegionNode>, usize)> = fx_hashmap();

            while !cur_level.is_empty() {
                let mut next_level: FxHashMap<usize, (Arc<ThinDirNode>, u32, usize)> = fx_hashmap();
                for (_ptr, (node, prefix, mult)) in cur_level {
                    match node.as_ref() {
                        ThinDirNode::Leaf { bitmap, regions, .. } => {
                            let mut bm = *bitmap;
                            let mut idx = 0usize;
                            while bm != 0 {
                                let bit = bm.trailing_zeros();
                                bm &= bm - 1;
                                let cid = prefix | bit;
                                let reg = &regions[idx];
                                let rptr = Arc::as_ptr(reg) as usize;
                                region_weights
                                    .entry(rptr)
                                    .and_modify(|e| e.2 += mult)
                                    .or_insert_with(|| (cid, Arc::clone(reg), mult));
                                idx += 1;
                            }
                        }
                        ThinDirNode::Internal {
                            bitmap, children, ..
                        } => {
                            let mut bm = *bitmap;
                            let mut idx = 0usize;
                            while bm != 0 {
                                let bit = bm.trailing_zeros();
                                bm &= bm - 1;
                                let child_prefix = prefix | (bit << shift);
                                let ch = &children[idx];
                                let cptr = Arc::as_ptr(ch) as usize;
                                next_level
                                    .entry(cptr)
                                    .and_modify(|e| e.2 += mult)
                                    .or_insert_with(|| (Arc::clone(ch), child_prefix, mult));
                                idx += 1;
                            }
                        }
                    }
                }
                cur_level = next_level;
                if shift >= 4 {
                    shift -= 4;
                }
            }

            // 3. Apply each UNIQUE RegionNode / SubRegion / LocalDense delta ONCE scaled by (mult / K)!
            let mut sub_weights: FxHashMap<usize, (u32, usize, Arc<SubRegion>, usize)> = fx_hashmap();
            let mut local_dense_weights: FxHashMap<usize, (u32, Arc<LocalDense>, usize)> =
                fx_hashmap();

            for (_rptr, (cid, reg, mult)) in region_weights {
                let idx = cid as usize;
                let start = idx * chunk_size;
                let w = (mult as f64) * inv_k;
                match reg.as_ref() {
                    RegionNode::Sparse { keys, deltas, .. } => {
                        for (&k, &d) in keys.iter().zip(deltas.iter()) {
                            acc[start + k as usize] += w * (d as f64);
                        }
                    }
                    RegionNode::Split { bitmap, subs, .. } => {
                        let mut bm = *bitmap;
                        let mut sidx = 0usize;
                        while bm != 0 {
                            let sub_id = bm.trailing_zeros() as usize;
                            bm &= bm - 1;
                            let sub = &subs[sidx];
                            let sptr = Arc::as_ptr(sub) as usize;
                            sub_weights
                                .entry(sptr)
                                .and_modify(|e| e.3 += mult)
                                .or_insert_with(|| (cid, sub_id, Arc::clone(sub), mult));
                            sidx += 1;
                        }
                    }
                    RegionNode::DenseOverlay {
                        local_base,
                        keys,
                        deltas,
                        ..
                    } => {
                        let lptr = Arc::as_ptr(local_base) as usize;
                        local_dense_weights
                            .entry(lptr)
                            .and_modify(|e| e.2 += mult)
                            .or_insert_with(|| (cid, Arc::clone(local_base), mult));
                        for (&k, &d) in keys.iter().zip(deltas.iter()) {
                            acc[start + k as usize] += w * (d as f64);
                        }
                    }
                }
            }

            for (_sptr, (cid, sub_id, sub, mult)) in sub_weights {
                let idx = cid as usize;
                let s_sub = base_dir.chunks[idx].sub_slice(sub_id);
                let sub_start = idx * chunk_size + (sub_id << 8);
                let w = (mult as f64) * inv_k;
                match sub.as_ref() {
                    SubRegion::Sparse { keys, deltas, .. } => {
                        for (&k, &d) in keys.iter().zip(deltas.iter()) {
                            acc[sub_start + k as usize] += w * (d as f64);
                        }
                    }
                    SubRegion::Dense { data, .. } => {
                        for (i, (&x, &s)) in data.iter().zip(s_sub.iter()).enumerate() {
                            acc[sub_start + i] += w * ((x as f64) - (s as f64));
                        }
                    }
                }
            }

            for (_lptr, (cid, lb, mult)) in local_dense_weights {
                let idx = cid as usize;
                let s_base = &base_dir.chunks[idx];
                let start = idx * chunk_size;
                let w = (mult as f64) * inv_k;
                for (i, (&l, &s)) in lb.data.iter().zip(s_base.data.iter()).enumerate() {
                    acc[start + i] += w * ((l as f64) - (s as f64));
                }
            }
        }

        acc.into_iter().map(|x| x as f32).collect()
    }

    /// Computes the exact symmetric `K x K` pairwise inner-product Gram matrix (flattened row-major).
    pub fn exact_gram_matrix(versions: &[&AdaptiveV2]) -> Vec<f64> {
        let k = versions.len();
        let mut gram = vec![0.0f64; k * k];
        for i in 0..k {
            gram[i * k + i] = versions[i].norm_sq();
            for j in (i + 1)..k {
                let d = versions[i].dot(versions[j]);
                gram[i * k + j] = d;
                gram[j * k + i] = d;
            }
        }
        gram
    }
}
