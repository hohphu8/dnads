//! CK4.5: Adaptive Recursive Chunking (`AdaptiveFractal`)
//!
//! Combines:
//! 1. Thin 8-byte `Arc<RegionNode>` slots inside a 16-way compressed `u16` bitmap persistent
//!    algebraic directory (3x smaller directory leaf copies: 128 B max vs 384 B in CK4).
//! 2. Four-state Adaptive Recursive Regions (`Shared` | `Sparse` | `Dense` | `Split`):
//!    - `Shared`: absent from directory bitmap (0 bytes).
//!    - `Sparse`: exact-size `Box<[u16]>` + `Box<[f32]>` delta (zero Vec spare capacity).
//!    - `Split`:  16-way `u16` bitmap over 256-float sub-regions (`SubSparse` with 1-byte `u8`
//!                keys [5 B/entry!] or `SubDense` [1 KiB]), eliminating 8x clustered read
//!                amplification and slashing per-edit CoW payload on deep linear chains.
//!    - `Dense`:  materialized `Box<[f32]>` chunk (used directly or via hysteresis coalescing).
//! 3. Unified exact cross-delta kernel `chi(A_i, B_i; S_i) = <A_i - S_i, B_i - S_i>` supporting
//!    all 6 unordered combinations of `{Sparse, Dense, Split}` with zero subtraction cancellation.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::AlgebraVec;

static NEXT_BASE_ID: AtomicU64 = AtomicU64::new(1);

const SUB_BITS: u32 = 8;
const SUB_SIZE: usize = 1 << SUB_BITS; // 256 f32 = 1 KiB
const SUB_MASK: usize = SUB_SIZE - 1;

/// Configuration for `AdaptiveFractal` (supports both fixed-K and adaptive recursive/hysteresis modes).
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveConfig {
    /// Power-of-two root chunk size (must be in 256..=4096; default 4096 = 16 x 256).
    pub chunk_size: usize,
    /// When a root `Sparse` delta exceeds this count:
    /// - if `enable_split` && `chunk_size > 256`, transitions to `Split(SubDir)`.
    /// - otherwise materializes to `Dense(chunk_size)`.
    pub split_threshold: usize,
    /// When a 256-float `SubSparse` delta exceeds this count, materializes that sub-region to `SubDense(256)`.
    pub sub_dense_threshold: usize,
    /// Enable 4-state `Split` recursive decomposition.
    pub enable_split: bool,
    /// Enable hysteresis:
    /// - Demote `Split` back to `Sparse` only when total entries <= `merge_threshold` and 0 dense sub-regions.
    /// - Coalesce `Split` into `Dense(chunk_size)` when dense sub-regions >= `coalesce_dense_subs`.
    pub enable_hysteresis: bool,
    pub merge_threshold: usize,
    pub coalesce_dense_subs: usize,
}

impl AdaptiveConfig {
    /// Adaptive Recursive (without hysteresis demotion/coalescing).
    pub fn adaptive_recursive() -> Self {
        Self {
            chunk_size: 4096,
            split_threshold: 24,
            sub_dense_threshold: 48,
            enable_split: true,
            enable_hysteresis: false,
            merge_threshold: 0,
            coalesce_dense_subs: usize::MAX,
        }
    }

    /// Adaptive Recursive + Hysteresis (prevents split/merge thrashing and coalesces saturated chunks).
    pub fn adaptive_hysteresis() -> Self {
        Self {
            chunk_size: 4096,
            split_threshold: 24,
            sub_dense_threshold: 48,
            enable_split: true,
            enable_hysteresis: true,
            merge_threshold: 10,
            coalesce_dense_subs: 12, // >= 12/16 (75%) dense sub-chunks => coalesce to contiguous 4096
        }
    }

    /// Fixed chunk size without splitting (for clean CK4.5 ablation against K=4096, 1024, 256).
    pub fn fixed_chunk(chunk_size: usize, dense_threshold: usize) -> Self {
        Self {
            chunk_size,
            split_threshold: dense_threshold,
            sub_dense_threshold: dense_threshold,
            enable_split: false,
            enable_hysteresis: false,
            merge_threshold: 0,
            coalesce_dense_subs: usize::MAX,
        }
    }
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self::adaptive_hysteresis()
    }
}

// ============================================================================
// Base Chunk
// ============================================================================

#[derive(Debug)]
pub(crate) struct ChunkBase {
    pub(crate) data: Box<[f32]>,
    pub(crate) norm_sq: f64,
}

impl ChunkBase {
    fn from_slice(slice: &[f32]) -> Arc<Self> {
        let norm_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
        Arc::new(Self {
            data: slice.to_vec().into_boxed_slice(),
            norm_sq,
        })
    }

    #[inline]
    fn sub_slice(&self, sub_id: usize) -> &[f32] {
        let start = sub_id << SUB_BITS;
        let end = (start + SUB_SIZE).min(self.data.len());
        &self.data[start..end]
    }
}

// ============================================================================
// Exact-Size Sparse Delta Helpers (zero Vec spare capacity waste!)
// ============================================================================

#[inline]
fn insert_at<T: Copy>(slice: &[T], pos: usize, val: T) -> Box<[T]> {
    let mut v = Vec::with_capacity(slice.len() + 1);
    v.extend_from_slice(&slice[..pos]);
    v.push(val);
    v.extend_from_slice(&slice[pos..]);
    v.into_boxed_slice()
}

#[inline]
fn remove_at<T: Copy>(slice: &[T], pos: usize) -> Box<[T]> {
    let mut v = Vec::with_capacity(slice.len() - 1);
    v.extend_from_slice(&slice[..pos]);
    v.extend_from_slice(&slice[pos + 1..]);
    v.into_boxed_slice()
}

#[inline]
fn dot_sorted_u16(ka: &[u16], da: &[f32], kb: &[u16], db: &[f32]) -> f64 {
    let (sk, sd, lk, ld) = if ka.len() <= kb.len() {
        (ka, da, kb, db)
    } else {
        (kb, db, ka, da)
    };
    let ns = sk.len();
    let nl = lk.len();
    if ns == 0 {
        return 0.0;
    }
    let mut acc = 0.0f64;
    if nl >= ns * 4 {
        for i in 0..ns {
            if let Ok(j) = lk.binary_search(&sk[i]) {
                acc += (sd[i] as f64) * (ld[j] as f64);
            }
        }
    } else {
        let (mut i, mut j) = (0, 0);
        while i < ns && j < nl {
            let a = sk[i];
            let b = lk[j];
            if a == b {
                acc += (sd[i] as f64) * (ld[j] as f64);
                i += 1;
                j += 1;
            } else if a < b {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    acc
}

#[inline]
fn dot_sorted_u8(ka: &[u8], da: &[f32], kb: &[u8], db: &[f32]) -> f64 {
    let (sk, sd, lk, ld) = if ka.len() <= kb.len() {
        (ka, da, kb, db)
    } else {
        (kb, db, ka, da)
    };
    let ns = sk.len();
    let nl = lk.len();
    if ns == 0 {
        return 0.0;
    }
    let mut acc = 0.0f64;
    if nl >= ns * 4 {
        for i in 0..ns {
            if let Ok(j) = lk.binary_search(&sk[i]) {
                acc += (sd[i] as f64) * (ld[j] as f64);
            }
        }
    } else {
        let (mut i, mut j) = (0, 0);
        while i < ns && j < nl {
            let a = sk[i];
            let b = lk[j];
            if a == b {
                acc += (sd[i] as f64) * (ld[j] as f64);
                i += 1;
                j += 1;
            } else if a < b {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    acc
}

#[inline]
fn chi_dense_slices(a: &[f32], b: &[f32], s: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .zip(s.iter())
        .map(|((&xa, &xb), &xs)| ((xa as f64) - (xs as f64)) * ((xb as f64) - (xs as f64)))
        .sum()
}

// ============================================================================
// SubRegion (256-float child inside a `Split` region; 1-byte `u8` keys!)
// ============================================================================

#[derive(Clone, Debug)]
enum SubRegion {
    Sparse {
        keys: Box<[u8]>,
        deltas: Box<[f32]>,
        c_sub: f64,
        q_sub: f64,
    },
    Dense {
        data: Box<[f32]>,
        c_sub: f64,
        q_sub: f64,
    },
}

impl SubRegion {
    #[inline]
    fn c_sub(&self) -> f64 {
        match self {
            SubRegion::Sparse { c_sub, .. } | SubRegion::Dense { c_sub, .. } => *c_sub,
        }
    }

    #[inline]
    fn q_sub(&self) -> f64 {
        match self {
            SubRegion::Sparse { q_sub, .. } | SubRegion::Dense { q_sub, .. } => *q_sub,
        }
    }

    #[inline]
    fn is_dense(&self) -> bool {
        matches!(self, SubRegion::Dense { .. })
    }

    #[inline]
    fn sparse_len(&self) -> usize {
        match self {
            SubRegion::Sparse { keys, .. } => keys.len(),
            SubRegion::Dense { data, .. } => data.len(),
        }
    }

    #[inline]
    fn get(&self, local: u8, s_sub: &[f32]) -> f32 {
        match self {
            SubRegion::Sparse { keys, deltas, .. } => {
                let b = s_sub[local as usize];
                match keys.binary_search(&local) {
                    Ok(pos) => b + deltas[pos],
                    Err(_) => b,
                }
            }
            SubRegion::Dense { data, .. } => data[local as usize],
        }
    }

    #[inline]
    fn delta_at(&self, local: u8, s_sub: &[f32]) -> f64 {
        match self {
            SubRegion::Sparse { keys, deltas, .. } => match keys.binary_search(&local) {
                Ok(pos) => deltas[pos] as f64,
                Err(_) => 0.0,
            },
            SubRegion::Dense { data, .. } => (data[local as usize] as f64) - (s_sub[local as usize] as f64),
        }
    }

    fn singleton(local: u8, val: f32, s_sub: &[f32]) -> Arc<Self> {
        let base_val = s_sub[local as usize];
        let d = val - base_val;
        let df = d as f64;
        let sf = base_val as f64;
        Arc::new(SubRegion::Sparse {
            keys: Box::new([local]),
            deltas: Box::new([d]),
            c_sub: sf * df,
            q_sub: df * df,
        })
    }

    fn materialize_from_sparse(keys: &[u8], deltas: &[f32], s_sub: &[f32]) -> Self {
        let mut data = s_sub.to_vec();
        for (&k, &d) in keys.iter().zip(deltas.iter()) {
            data[k as usize] += d;
        }
        let mut c_sub = 0.0f64;
        let mut q_sub = 0.0f64;
        for (&x, &s) in data.iter().zip(s_sub.iter()) {
            let diff = (x as f64) - (s as f64);
            c_sub += (s as f64) * diff;
            q_sub += diff * diff;
        }
        SubRegion::Dense {
            data: data.into_boxed_slice(),
            c_sub,
            q_sub,
        }
    }

    /// Persistent update of `local` to `val`.
    /// Returns `(became_empty, dc, dq, dense_count_delta, sparse_len_delta)`.
    fn set(
        node: &mut Arc<Self>,
        local: u8,
        val: f32,
        s_sub: &[f32],
        sub_dense_thresh: usize,
    ) -> (bool, f64, f64, isize, isize) {
        let base_val = s_sub[local as usize];
        let sf = base_val as f64;

        match Arc::make_mut(node) {
            SubRegion::Sparse {
                keys,
                deltas,
                c_sub,
                q_sub,
            } => {
                let new_d = val - base_val;
                let new_df = new_d as f64;
                match keys.binary_search(&local) {
                    Ok(pos) => {
                        let old_d = deltas[pos];
                        if old_d == new_d {
                            return (false, 0.0, 0.0, 0, 0);
                        }
                        let old_df = old_d as f64;
                        let dc = sf * (new_df - old_df);
                        let dq = new_df * new_df - old_df * old_df;
                        if new_d == 0.0 {
                            if keys.len() == 1 {
                                return (true, -*c_sub, -*q_sub, 0, -1);
                            }
                            *keys = remove_at(keys, pos);
                            *deltas = remove_at(deltas, pos);
                            *c_sub += dc;
                            *q_sub = (*q_sub + dq).max(0.0);
                            (false, dc, dq, 0, -1)
                        } else {
                            deltas[pos] = new_d;
                            *c_sub += dc;
                            *q_sub = (*q_sub + dq).max(0.0);
                            (false, dc, dq, 0, 0)
                        }
                    }
                    Err(pos) => {
                        if new_d == 0.0 {
                            return (false, 0.0, 0.0, 0, 0);
                        }
                        let dc = sf * new_df;
                        let dq = new_df * new_df;
                        let new_keys = insert_at(keys, pos, local);
                        let new_deltas = insert_at(deltas, pos, new_d);
                        let new_len = new_keys.len();
                        if new_len > sub_dense_thresh {
                            let old_c = *c_sub;
                            let old_q = *q_sub;
                            let dense = Self::materialize_from_sparse(&new_keys, &new_deltas, s_sub);
                            let actual_dc = dense.c_sub() - old_c;
                            let actual_dq = dense.q_sub() - old_q;
                            *node = Arc::new(dense);
                            (false, actual_dc, actual_dq, 1, 1)
                        } else {
                            *keys = new_keys;
                            *deltas = new_deltas;
                            *c_sub += dc;
                            *q_sub += dq;
                            (false, dc, dq, 0, 1)
                        }
                    }
                }
            }
            SubRegion::Dense { data, c_sub, q_sub } => {
                let old_val = data[local as usize];
                if old_val == val {
                    return (false, 0.0, 0.0, 0, 0);
                }
                let old_diff = (old_val as f64) - sf;
                let new_diff = (val as f64) - sf;
                let dc = sf * (new_diff - old_diff);
                let dq = new_diff * new_diff - old_diff * old_diff;
                data[local as usize] = val;
                *c_sub += dc;
                *q_sub = (*q_sub + dq).max(0.0);
                (false, dc, dq, 0, 0)
            }
        }
    }

    #[inline]
    fn chi(a: &Arc<SubRegion>, b: &Arc<SubRegion>, s_sub: &[f32]) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.q_sub();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                SubRegion::Sparse {
                    keys: ka,
                    deltas: da,
                    ..
                },
                SubRegion::Sparse {
                    keys: kb,
                    deltas: db,
                    ..
                },
            ) => dot_sorted_u8(ka, da, kb, db),
            (SubRegion::Sparse { keys, deltas, .. }, SubRegion::Dense { data, .. })
            | (SubRegion::Dense { data, .. }, SubRegion::Sparse { keys, deltas, .. }) => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    let diff = (data[k as usize] as f64) - (s_sub[k as usize] as f64);
                    acc += diff * (d as f64);
                }
                acc
            }
            (SubRegion::Dense { data: da, .. }, SubRegion::Dense { data: db, .. }) => {
                chi_dense_slices(da, db, s_sub)
            }
        }
    }

    fn collect_unique_bytes(node: &Arc<SubRegion>, seen_subs: &mut HashSet<usize>) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen_subs.insert(ptr) {
            return 0;
        }
        let base = 16 + std::mem::size_of::<SubRegion>();
        match node.as_ref() {
            SubRegion::Sparse { keys, deltas, .. } => {
                base + keys.len() * std::mem::size_of::<u8>()
                    + deltas.len() * std::mem::size_of::<f32>()
            }
            SubRegion::Dense { data, .. } => base + data.len() * std::mem::size_of::<f32>(),
        }
    }
}

// ============================================================================
// 4-State Root RegionNode (`Shared` is absent from parent bitmap!)
// Stores `c_region` and `q_region` internally => parent directory slots are 8 B!
// ============================================================================

#[derive(Clone, Debug)]
enum RegionNode {
    Sparse {
        keys: Box<[u16]>,
        deltas: Box<[f32]>,
        c_region: f64,
        q_region: f64,
    },
    Split {
        bitmap: u16,
        subs: Box<[Arc<SubRegion>]>,
        dense_sub_count: u8,
        total_sparse_entries: u16,
        c_region: f64,
        q_region: f64,
    },
    Dense {
        data: Box<[f32]>,
        c_region: f64,
        q_region: f64,
    },
}

impl RegionNode {
    #[inline]
    fn c_region(&self) -> f64 {
        match self {
            RegionNode::Sparse { c_region, .. }
            | RegionNode::Split { c_region, .. }
            | RegionNode::Dense { c_region, .. } => *c_region,
        }
    }

    #[inline]
    fn q_region(&self) -> f64 {
        match self {
            RegionNode::Sparse { q_region, .. }
            | RegionNode::Split { q_region, .. }
            | RegionNode::Dense { q_region, .. } => *q_region,
        }
    }

    #[inline]
    fn get(&self, local: u16, s_base: &ChunkBase) -> f32 {
        match self {
            RegionNode::Sparse { keys, deltas, .. } => {
                let b = s_base.data[local as usize];
                match keys.binary_search(&local) {
                    Ok(pos) => b + deltas[pos],
                    Err(_) => b,
                }
            }
            RegionNode::Split { bitmap, subs, .. } => {
                let sub_id = (local >> SUB_BITS) as u32;
                let bit = 1u16 << sub_id;
                if (bitmap & bit) == 0 {
                    return s_base.data[local as usize];
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                subs[pos].get((local & (SUB_MASK as u16)) as u8, s_base.sub_slice(sub_id as usize))
            }
            RegionNode::Dense { data, .. } => data[local as usize],
        }
    }

    #[inline]
    fn delta_at(&self, local: u16, s_base: &ChunkBase) -> f64 {
        match self {
            RegionNode::Sparse { keys, deltas, .. } => match keys.binary_search(&local) {
                Ok(pos) => deltas[pos] as f64,
                Err(_) => 0.0,
            },
            RegionNode::Split { bitmap, subs, .. } => {
                let sub_id = (local >> SUB_BITS) as u32;
                let bit = 1u16 << sub_id;
                if (bitmap & bit) == 0 {
                    return 0.0;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                subs[pos].delta_at(
                    (local & (SUB_MASK as u16)) as u8,
                    s_base.sub_slice(sub_id as usize),
                )
            }
            RegionNode::Dense { data, .. } => {
                (data[local as usize] as f64) - (s_base.data[local as usize] as f64)
            }
        }
    }

    fn singleton(local: u16, val: f32, s_base: &ChunkBase) -> Arc<Self> {
        let base_val = s_base.data[local as usize];
        let d = val - base_val;
        let df = d as f64;
        let sf = base_val as f64;
        Arc::new(RegionNode::Sparse {
            keys: Box::new([local]),
            deltas: Box::new([d]),
            c_region: sf * df,
            q_region: df * df,
        })
    }

    fn materialize_from_sparse(keys: &[u16], deltas: &[f32], s_base: &ChunkBase) -> Self {
        let mut data = s_base.data.to_vec();
        for (&k, &d) in keys.iter().zip(deltas.iter()) {
            data[k as usize] += d;
        }
        let mut c_region = 0.0f64;
        let mut q_region = 0.0f64;
        for (&x, &s) in data.iter().zip(s_base.data.iter()) {
            let diff = (x as f64) - (s as f64);
            c_region += (s as f64) * diff;
            q_region += diff * diff;
        }
        RegionNode::Dense {
            data: data.into_boxed_slice(),
            c_region,
            q_region,
        }
    }

    /// Promotes a `Sparse` delta into a `Split(16 x 256)` recursive region.
    fn split_from_sparse(
        keys: &[u16],
        deltas: &[f32],
        s_base: &ChunkBase,
        sub_dense_thresh: usize,
    ) -> Self {
        let mut buckets: [Vec<(u8, f32)>; 16] = std::array::from_fn(|_| Vec::new());
        for (&k, &d) in keys.iter().zip(deltas.iter()) {
            let sub_id = (k >> SUB_BITS) as usize;
            buckets[sub_id].push(((k & (SUB_MASK as u16)) as u8, d));
        }

        let mut bitmap = 0u16;
        let mut subs = Vec::new();
        let mut dense_sub_count = 0u8;
        let mut total_sparse_entries = 0u16;
        let mut c_region = 0.0f64;
        let mut q_region = 0.0f64;

        for (sub_id, items) in buckets.into_iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            bitmap |= 1u16 << sub_id;
            let s_sub = s_base.sub_slice(sub_id);
            let sub_keys: Box<[u8]> = items.iter().map(|&(k, _)| k).collect();
            let sub_deltas: Box<[f32]> = items.iter().map(|&(_, d)| d).collect();
            let sub = if sub_keys.len() > sub_dense_thresh {
                dense_sub_count += 1;
                Arc::new(SubRegion::materialize_from_sparse(
                    &sub_keys,
                    &sub_deltas,
                    s_sub,
                ))
            } else {
                total_sparse_entries += sub_keys.len() as u16;
                let mut cs = 0.0f64;
                let mut qs = 0.0f64;
                for (&k, &d) in sub_keys.iter().zip(sub_deltas.iter()) {
                    let df = d as f64;
                    cs += (s_sub[k as usize] as f64) * df;
                    qs += df * df;
                }
                Arc::new(SubRegion::Sparse {
                    keys: sub_keys,
                    deltas: sub_deltas,
                    c_sub: cs,
                    q_sub: qs,
                })
            };
            c_region += sub.c_sub();
            q_region += sub.q_sub();
            subs.push(sub);
        }

        RegionNode::Split {
            bitmap,
            subs: subs.into_boxed_slice(),
            dense_sub_count,
            total_sparse_entries,
            c_region,
            q_region,
        }
    }

    /// Hysteresis coalesce: converts a saturated `Split` into a single contiguous `Dense(chunk_size)`.
    fn coalesce_split_to_dense(bitmap: u16, subs: &[Arc<SubRegion>], s_base: &ChunkBase) -> Self {
        let mut data = s_base.data.to_vec();
        let mut bm = bitmap;
        let mut idx = 0usize;
        while bm != 0 {
            let sub_id = bm.trailing_zeros() as usize;
            bm &= bm - 1;
            let start = sub_id << SUB_BITS;
            match subs[idx].as_ref() {
                SubRegion::Sparse { keys, deltas, .. } => {
                    for (&k, &d) in keys.iter().zip(deltas.iter()) {
                        data[start + k as usize] += d;
                    }
                }
                SubRegion::Dense { data: sd, .. } => {
                    data[start..start + sd.len()].copy_from_slice(sd);
                }
            }
            idx += 1;
        }
        let mut c_region = 0.0f64;
        let mut q_region = 0.0f64;
        for (&x, &s) in data.iter().zip(s_base.data.iter()) {
            let diff = (x as f64) - (s as f64);
            c_region += (s as f64) * diff;
            q_region += diff * diff;
        }
        RegionNode::Dense {
            data: data.into_boxed_slice(),
            c_region,
            q_region,
        }
    }

    /// Hysteresis demote: collapses a nearly-empty `Split` (0 dense subs) back to a single `Sparse`.
    fn demote_split_to_sparse(bitmap: u16, subs: &[Arc<SubRegion>], c_region: f64, q_region: f64) -> Self {
        let total: usize = subs.iter().map(|s| s.sparse_len()).sum();
        let mut keys = Vec::with_capacity(total);
        let mut deltas = Vec::with_capacity(total);
        let mut bm = bitmap;
        let mut idx = 0usize;
        while bm != 0 {
            let sub_id = bm.trailing_zeros() as u16;
            bm &= bm - 1;
            let prefix = sub_id << SUB_BITS;
            if let SubRegion::Sparse {
                keys: sk,
                deltas: sd,
                ..
            } = subs[idx].as_ref()
            {
                for (&k, &d) in sk.iter().zip(sd.iter()) {
                    keys.push(prefix | (k as u16));
                    deltas.push(d);
                }
            }
            idx += 1;
        }
        RegionNode::Sparse {
            keys: keys.into_boxed_slice(),
            deltas: deltas.into_boxed_slice(),
            c_region,
            q_region,
        }
    }

    /// Persistent update returning `(became_empty, dc, dq)`.
    fn set(
        node: &mut Arc<Self>,
        local: u16,
        val: f32,
        s_base: &ChunkBase,
        cfg: AdaptiveConfig,
    ) -> (bool, f64, f64) {
        let base_val = s_base.data[local as usize];
        let sf = base_val as f64;

        // Avoid cloning if unchanged
        if node.get(local, s_base) == val {
            return (false, 0.0, 0.0);
        }

        match Arc::make_mut(node) {
            RegionNode::Sparse {
                keys,
                deltas,
                c_region,
                q_region,
            } => {
                let new_d = val - base_val;
                let new_df = new_d as f64;
                match keys.binary_search(&local) {
                    Ok(pos) => {
                        let old_d = deltas[pos];
                        let old_df = old_d as f64;
                        let dc = sf * (new_df - old_df);
                        let dq = new_df * new_df - old_df * old_df;
                        if new_d == 0.0 {
                            if keys.len() == 1 {
                                return (true, -*c_region, -*q_region);
                            }
                            *keys = remove_at(keys, pos);
                            *deltas = remove_at(deltas, pos);
                            *c_region += dc;
                            *q_region = (*q_region + dq).max(0.0);
                            (false, dc, dq)
                        } else {
                            deltas[pos] = new_d;
                            *c_region += dc;
                            *q_region = (*q_region + dq).max(0.0);
                            (false, dc, dq)
                        }
                    }
                    Err(pos) => {
                        let dc = sf * new_df;
                        let dq = new_df * new_df;
                        let new_keys = insert_at(keys, pos, local);
                        let new_deltas = insert_at(deltas, pos, new_d);
                        if new_keys.len() > cfg.split_threshold {
                            let old_c = *c_region;
                            let old_q = *q_region;
                            let promoted = if cfg.enable_split && cfg.chunk_size > SUB_SIZE {
                                Self::split_from_sparse(
                                    &new_keys,
                                    &new_deltas,
                                    s_base,
                                    cfg.sub_dense_threshold,
                                )
                            } else {
                                Self::materialize_from_sparse(&new_keys, &new_deltas, s_base)
                            };
                            let actual_dc = promoted.c_region() - old_c;
                            let actual_dq = promoted.q_region() - old_q;
                            *node = Arc::new(promoted);
                            (false, actual_dc, actual_dq)
                        } else {
                            *keys = new_keys;
                            *deltas = new_deltas;
                            *c_region += dc;
                            *q_region += dq;
                            (false, dc, dq)
                        }
                    }
                }
            }
            RegionNode::Split {
                bitmap,
                subs,
                dense_sub_count,
                total_sparse_entries,
                c_region,
                q_region,
            } => {
                let old_c = *c_region;
                let old_q = *q_region;
                let sub_id = (local >> SUB_BITS) as usize;
                let sub_local = (local & (SUB_MASK as u16)) as u8;
                let bit = 1u16 << sub_id;
                let exists = (*bitmap & bit) != 0;
                let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                let s_sub = s_base.sub_slice(sub_id);

                let (dc, dq) = if exists {
                    let was_dense = subs[pos].is_dense();
                    let (became_empty, dc, dq, ddense, dsparse) = SubRegion::set(
                        &mut subs[pos],
                        sub_local,
                        val,
                        s_sub,
                        cfg.sub_dense_threshold,
                    );
                    *c_region += dc;
                    *q_region = (*q_region + dq).max(0.0);
                    *dense_sub_count = (*dense_sub_count as isize + ddense) as u8;
                    if !was_dense && ddense == 0 {
                        *total_sparse_entries =
                            (*total_sparse_entries as isize + dsparse).max(0) as u16;
                    } else if ddense > 0 {
                        *total_sparse_entries = subs
                            .iter()
                            .filter(|s| !s.is_dense())
                            .map(|s| s.sparse_len() as u16)
                            .sum();
                    }

                    if became_empty {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            return (true, -old_c, -old_q);
                        }
                        *bitmap = new_bm;
                        let mut v = Vec::with_capacity(subs.len() - 1);
                        v.extend_from_slice(&subs[..pos]);
                        v.extend_from_slice(&subs[pos + 1..]);
                        *subs = v.into_boxed_slice();
                    }
                    (dc, dq)
                } else {
                    let new_sub = SubRegion::singleton(sub_local, val, s_sub);
                    let dc = new_sub.c_sub();
                    let dq = new_sub.q_sub();
                    *bitmap |= bit;
                    let mut v = Vec::with_capacity(subs.len() + 1);
                    v.extend_from_slice(&subs[..pos]);
                    v.push(new_sub);
                    v.extend_from_slice(&subs[pos..]);
                    *subs = v.into_boxed_slice();
                    *total_sparse_entries += 1;
                    *c_region += dc;
                    *q_region += dq;
                    (dc, dq)
                };

                // Optional hysteresis transitions (coalesce saturated or demote nearly-empty).
                if cfg.enable_hysteresis {
                    if (*dense_sub_count as usize) >= cfg.coalesce_dense_subs {
                        let dense = Self::coalesce_split_to_dense(*bitmap, subs, s_base);
                        let actual_dc = dense.c_region() - old_c;
                        let actual_dq = dense.q_region() - old_q;
                        *node = Arc::new(dense);
                        return (false, actual_dc, actual_dq);
                    } else if *dense_sub_count == 0
                        && (*total_sparse_entries as usize) <= cfg.merge_threshold
                    {
                        let sparse =
                            Self::demote_split_to_sparse(*bitmap, subs, *c_region, *q_region);
                        *node = Arc::new(sparse);
                        return (false, dc, dq);
                    }
                }
                (false, dc, dq)
            }
            RegionNode::Dense {
                data,
                c_region,
                q_region,
            } => {
                let old_val = data[local as usize];
                let old_diff = (old_val as f64) - sf;
                let new_diff = (val as f64) - sf;
                let dc = sf * (new_diff - old_diff);
                let dq = new_diff * new_diff - old_diff * old_diff;
                data[local as usize] = val;
                *c_region += dc;
                *q_region = (*q_region + dq).max(0.0);
                (false, dc, dq)
            }
        }
    }

    /// Unified exact compositional cross-term: `<A_i - S_i, B_i - S_i>`.
    /// Handles ALL 6 state combinations of `{Sparse, Split, Dense}` cleanly with zero subtraction noise!
    #[inline]
    fn chi(a: &Arc<RegionNode>, b: &Arc<RegionNode>, s_base: &ChunkBase) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.q_region();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                RegionNode::Sparse {
                    keys: ka,
                    deltas: da,
                    ..
                },
                RegionNode::Sparse {
                    keys: kb,
                    deltas: db,
                    ..
                },
            ) => dot_sorted_u16(ka, da, kb, db),

            // 1-sided sparse shortcut against Dense OR Split! O(|sparse|)
            (RegionNode::Sparse { keys, deltas, .. }, other)
            | (other, RegionNode::Sparse { keys, deltas, .. }) => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += other.delta_at(k, s_base) * (d as f64);
                }
                acc
            }

            // Split x Split: 1-instruction u16 bitmap intersection + O(1) sub-ptr_eq!
            (
                RegionNode::Split {
                    bitmap: ba,
                    subs: sa,
                    ..
                },
                RegionNode::Split {
                    bitmap: bb,
                    subs: sb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let sub_id = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << sub_id) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += SubRegion::chi(&sa[ia], &sb[ib], s_base.sub_slice(sub_id as usize));
                }
                acc
            }

            // Split x Dense: only visits active sub-regions in Split's bitmap!
            (RegionNode::Split { bitmap, subs, .. }, RegionNode::Dense { data, .. })
            | (RegionNode::Dense { data, .. }, RegionNode::Split { bitmap, subs, .. }) => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0.0f64;
                while bm != 0 {
                    let sub_id = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    let start = sub_id << SUB_BITS;
                    let s_sub = s_base.sub_slice(sub_id);
                    let d_sub = &data[start..start + s_sub.len()];
                    match subs[idx].as_ref() {
                        SubRegion::Sparse { keys, deltas, .. } => {
                            for (&k, &d) in keys.iter().zip(deltas.iter()) {
                                let diff = (d_sub[k as usize] as f64) - (s_sub[k as usize] as f64);
                                acc += diff * (d as f64);
                            }
                        }
                        SubRegion::Dense { data: sd, .. } => {
                            acc += chi_dense_slices(sd, d_sub, s_sub);
                        }
                    }
                    idx += 1;
                }
                acc
            }

            // Dense x Dense: contiguous AVX2 scan of <A - S, B - S>
            (RegionNode::Dense { data: da, .. }, RegionNode::Dense { data: db, .. }) => {
                chi_dense_slices(da, db, &s_base.data)
            }
        }
    }

    /// Zero-cancellation direct squared L2 over a pair of regions: `||A_i - B_i||^2`.
    /// Returns literal `0.0` on `Arc::ptr_eq` at BOTH region and sub-region levels,
    /// avoiding catastrophic cancellation when shared delta norms vastly exceed `||A - B||^2`.
    #[inline]
    fn l2_direct(a: &Arc<RegionNode>, b: &Arc<RegionNode>, s_base: &ChunkBase) -> f64 {
        if Arc::ptr_eq(a, b) {
            return 0.0;
        }
        match (a.as_ref(), b.as_ref()) {
            (
                RegionNode::Split {
                    bitmap: ba,
                    subs: sa,
                    ..
                },
                RegionNode::Split {
                    bitmap: bb,
                    subs: sb,
                    ..
                },
            ) => {
                let mut acc = 0.0f64;
                let mut only_a = ba & !bb;
                while only_a != 0 {
                    let bit = only_a.trailing_zeros();
                    only_a &= only_a - 1;
                    let ia = (ba & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += sa[ia].q_sub();
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += sb[ib].q_sub();
                }
                let mut common = ba & bb;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    if !Arc::ptr_eq(&sa[ia], &sb[ib]) {
                        let s_sub = s_base.sub_slice(bit as usize);
                        acc += (sa[ia].q_sub()
                            + sb[ib].q_sub()
                            - 2.0 * SubRegion::chi(&sa[ia], &sb[ib], s_sub))
                        .max(0.0);
                    }
                }
                acc
            }
            (RegionNode::Dense { data: da, .. }, RegionNode::Dense { data: db, .. }) => da
                .iter()
                .zip(db.iter())
                .map(|(&xa, &xb)| {
                    let d = (xa as f64) - (xb as f64);
                    d * d
                })
                .sum(),
            _ => (a.q_region() + b.q_region() - 2.0 * Self::chi(a, b, s_base)).max(0.0),
        }
    }

    fn collect_unique_bytes(
        node: &Arc<RegionNode>,
        seen_regions: &mut HashSet<usize>,
        seen_subs: &mut HashSet<usize>,
    ) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen_regions.insert(ptr) {
            return 0;
        }
        let base = 16 + std::mem::size_of::<RegionNode>();
        match node.as_ref() {
            RegionNode::Sparse { keys, deltas, .. } => {
                base + keys.len() * std::mem::size_of::<u16>()
                    + deltas.len() * std::mem::size_of::<f32>()
            }
            RegionNode::Dense { data, .. } => base + data.len() * std::mem::size_of::<f32>(),
            RegionNode::Split { subs, .. } => {
                let mut b = base + subs.len() * std::mem::size_of::<Arc<SubRegion>>();
                for s in subs.iter() {
                    b += SubRegion::collect_unique_bytes(s, seen_subs);
                }
                b
            }
        }
    }
}

// ============================================================================
// Thin 8-Byte-Slot 16-Way Compressed Bitmap Persistent Algebraic Directory
// Max leaf copy = 16 * 8 B = 128 bytes (3x smaller than CK4's 384 bytes!)
// ============================================================================

#[derive(Clone, Debug)]
enum ThinDirNode {
    Leaf {
        bitmap: u16,
        regions: Box<[Arc<RegionNode>]>, // 8 bytes per slot!
        c_sum: f64,
        q_sum: f64,
    },
    Internal {
        bitmap: u16,
        children: Box<[Arc<ThinDirNode>]>,
        c_sum: f64,
        q_sum: f64,
    },
}

impl ThinDirNode {
    #[inline]
    fn c_sum(&self) -> f64 {
        match self {
            ThinDirNode::Leaf { c_sum, .. } | ThinDirNode::Internal { c_sum, .. } => *c_sum,
        }
    }

    #[inline]
    fn q_sum(&self) -> f64 {
        match self {
            ThinDirNode::Leaf { q_sum, .. } | ThinDirNode::Internal { q_sum, .. } => *q_sum,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32, shift: u32) -> Option<&Arc<RegionNode>> {
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;
        match self {
            ThinDirNode::Leaf {
                bitmap, regions, ..
            } => {
                if (bitmap & bit) == 0 {
                    return None;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                Some(&regions[pos])
            }
            ThinDirNode::Internal {
                bitmap, children, ..
            } => {
                if (bitmap & bit) == 0 {
                    return None;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                children[pos].get(chunk_id, shift - 4)
            }
        }
    }

    fn singleton(chunk_id: u32, region: Arc<RegionNode>, shift: u32) -> Arc<Self> {
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;
        let c = region.c_region();
        let q = region.q_region();
        if shift == 0 {
            Arc::new(ThinDirNode::Leaf {
                bitmap: bit,
                regions: Box::new([region]),
                c_sum: c,
                q_sum: q,
            })
        } else {
            let child = Self::singleton(chunk_id, region, shift - 4);
            Arc::new(ThinDirNode::Internal {
                bitmap: bit,
                children: Box::new([child]),
                c_sum: c,
                q_sum: q,
            })
        }
    }

    /// Single-pass persistent update of `(chunk_id, local, val)` directly inside the trie!
    /// Zero double-traversal, zero redundant clones when uniquely owned.
    fn update(
        node: &mut Arc<Self>,
        chunk_id: u32,
        local: u16,
        val: f32,
        s_base: &ChunkBase,
        cfg: AdaptiveConfig,
        shift: u32,
    ) -> (bool, f64, f64, isize) {
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;

        // Fast in-place path when uniquely owned.
        if let Some(mut_node) = Arc::get_mut(node) {
            match mut_node {
                ThinDirNode::Leaf {
                    bitmap,
                    regions,
                    c_sum,
                    q_sum,
                } => {
                    let exists = (*bitmap & bit) != 0;
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    if exists {
                        let (became_empty, dc, dq) =
                            RegionNode::set(&mut regions[pos], local, val, s_base, cfg);
                        *c_sum += dc;
                        *q_sum = (*q_sum + dq).max(0.0);
                        if became_empty {
                            let new_bm = *bitmap & !bit;
                            if new_bm == 0 {
                                return (true, dc, dq, -1);
                            }
                            *bitmap = new_bm;
                            let mut v = Vec::with_capacity(regions.len() - 1);
                            v.extend_from_slice(&regions[..pos]);
                            v.extend_from_slice(&regions[pos + 1..]);
                            *regions = v.into_boxed_slice();
                            return (false, dc, dq, -1);
                        }
                        return (false, dc, dq, 0);
                    } else {
                        let reg = RegionNode::singleton(local, val, s_base);
                        let dc = reg.c_region();
                        let dq = reg.q_region();
                        let mut v = Vec::with_capacity(regions.len() + 1);
                        v.extend_from_slice(&regions[..pos]);
                        v.push(reg);
                        v.extend_from_slice(&regions[pos..]);
                        *bitmap |= bit;
                        *regions = v.into_boxed_slice();
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 1);
                    }
                }
                ThinDirNode::Internal {
                    bitmap,
                    children,
                    c_sum,
                    q_sum,
                } => {
                    let exists = (*bitmap & bit) != 0;
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    if exists {
                        let (became_empty, dc, dq, dcount) = Self::update(
                            &mut children[pos],
                            chunk_id,
                            local,
                            val,
                            s_base,
                            cfg,
                            shift - 4,
                        );
                        *c_sum += dc;
                        *q_sum = (*q_sum + dq).max(0.0);
                        if became_empty {
                            let new_bm = *bitmap & !bit;
                            if new_bm == 0 {
                                return (true, dc, dq, dcount);
                            }
                            *bitmap = new_bm;
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            *children = v.into_boxed_slice();
                        }
                        return (false, dc, dq, dcount);
                    } else {
                        let reg = RegionNode::singleton(local, val, s_base);
                        let dc = reg.c_region();
                        let dq = reg.q_region();
                        let child = Self::singleton(chunk_id, reg, shift - 4);
                        let mut v = Vec::with_capacity(children.len() + 1);
                        v.extend_from_slice(&children[..pos]);
                        v.push(child);
                        v.extend_from_slice(&children[pos..]);
                        *bitmap |= bit;
                        *children = v.into_boxed_slice();
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 1);
                    }
                }
            }
        }

        // Shared path-copy.
        let (new_node_opt, dc, dq, dcount) = match node.as_ref() {
            ThinDirNode::Leaf {
                bitmap,
                regions,
                c_sum,
                q_sum,
            } => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let mut reg = Arc::clone(&regions[pos]);
                    let (became_empty, dc, dq) =
                        RegionNode::set(&mut reg, local, val, s_base, cfg);
                    if became_empty {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            (None, dc, dq, -1)
                        } else {
                            let mut v = Vec::with_capacity(regions.len() - 1);
                            v.extend_from_slice(&regions[..pos]);
                            v.extend_from_slice(&regions[pos + 1..]);
                            (
                                Some(Arc::new(ThinDirNode::Leaf {
                                    bitmap: new_bm,
                                    regions: v.into_boxed_slice(),
                                    c_sum: *c_sum + dc,
                                    q_sum: (*q_sum + dq).max(0.0),
                                })),
                                dc,
                                dq,
                                -1,
                            )
                        }
                    } else {
                        let mut v = regions.to_vec();
                        v[pos] = reg;
                        (
                            Some(Arc::new(ThinDirNode::Leaf {
                                bitmap: *bitmap,
                                regions: v.into_boxed_slice(),
                                c_sum: *c_sum + dc,
                                q_sum: (*q_sum + dq).max(0.0),
                            })),
                            dc,
                            dq,
                            0,
                        )
                    }
                } else {
                    let reg = RegionNode::singleton(local, val, s_base);
                    let dc = reg.c_region();
                    let dq = reg.q_region();
                    let mut v = Vec::with_capacity(regions.len() + 1);
                    v.extend_from_slice(&regions[..pos]);
                    v.push(reg);
                    v.extend_from_slice(&regions[pos..]);
                    (
                        Some(Arc::new(ThinDirNode::Leaf {
                            bitmap: *bitmap | bit,
                            regions: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        1,
                    )
                }
            }
            ThinDirNode::Internal {
                bitmap,
                children,
                c_sum,
                q_sum,
            } => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let mut child = Arc::clone(&children[pos]);
                    let (became_empty, dc, dq, dcount) = Self::update(
                        &mut child,
                        chunk_id,
                        local,
                        val,
                        s_base,
                        cfg,
                        shift - 4,
                    );
                    if became_empty {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            (None, dc, dq, dcount)
                        } else {
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            (
                                Some(Arc::new(ThinDirNode::Internal {
                                    bitmap: new_bm,
                                    children: v.into_boxed_slice(),
                                    c_sum: *c_sum + dc,
                                    q_sum: (*q_sum + dq).max(0.0),
                                })),
                                dc,
                                dq,
                                dcount,
                            )
                        }
                    } else {
                        let mut v = children.to_vec();
                        v[pos] = child;
                        (
                            Some(Arc::new(ThinDirNode::Internal {
                                bitmap: *bitmap,
                                children: v.into_boxed_slice(),
                                c_sum: *c_sum + dc,
                                q_sum: (*q_sum + dq).max(0.0),
                            })),
                            dc,
                            dq,
                            dcount,
                        )
                    }
                } else {
                    let reg = RegionNode::singleton(local, val, s_base);
                    let dc = reg.c_region();
                    let dq = reg.q_region();
                    let child = Self::singleton(chunk_id, reg, shift - 4);
                    let mut v = Vec::with_capacity(children.len() + 1);
                    v.extend_from_slice(&children[..pos]);
                    v.push(child);
                    v.extend_from_slice(&children[pos..]);
                    (
                        Some(Arc::new(ThinDirNode::Internal {
                            bitmap: *bitmap | bit,
                            children: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        1,
                    )
                }
            }
        };

        match new_node_opt {
            Some(n) => {
                *node = n;
                (false, dc, dq, dcount)
            }
            None => (true, dc, dq, dcount),
        }
    }

    #[inline]
    fn intersect_chi(
        a: &Arc<ThinDirNode>,
        b: &Arc<ThinDirNode>,
        base_chunks: &[Arc<ChunkBase>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                ThinDirNode::Leaf {
                    bitmap: ba,
                    regions: ra,
                    ..
                },
                ThinDirNode::Leaf {
                    bitmap: bb,
                    regions: rb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    let cid = (prefix | bit) as usize;
                    acc += RegionNode::chi(&ra[ia], &rb[ib], &base_chunks[cid]);
                }
                acc
            }
            (
                ThinDirNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                ThinDirNode::Internal {
                    bitmap: bb,
                    children: cb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                let child_shift = shift - 4;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::intersect_chi(
                        &ca[ia],
                        &cb[ib],
                        base_chunks,
                        child_shift,
                        prefix | (bit << shift),
                    );
                }
                acc
            }
            _ => unreachable!(),
        }
    }

    /// Zero-cancellation direct squared L2 traversal over the persistent directory.
    /// Returns literal `0.0` on any shared `Arc::ptr_eq` subtree (zero cancellation from `q(T)`),
    /// and sums cached `q_sum` in O(1) for single-sided branches (`only_a`, `only_b`) without recursing.
    #[inline]
    fn l2_direct(
        a: &Arc<ThinDirNode>,
        b: &Arc<ThinDirNode>,
        base_chunks: &[Arc<ChunkBase>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return 0.0;
        }
        match (a.as_ref(), b.as_ref()) {
            (
                ThinDirNode::Leaf {
                    bitmap: ba,
                    regions: ra,
                    ..
                },
                ThinDirNode::Leaf {
                    bitmap: bb,
                    regions: rb,
                    ..
                },
            ) => {
                let mut acc = 0.0f64;
                let mut only_a = ba & !bb;
                while only_a != 0 {
                    let bit = only_a.trailing_zeros();
                    only_a &= only_a - 1;
                    let ia = (ba & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += ra[ia].q_region();
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += rb[ib].q_region();
                }
                let mut common = ba & bb;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    let cid = (prefix | bit) as usize;
                    acc += RegionNode::l2_direct(&ra[ia], &rb[ib], &base_chunks[cid]);
                }
                acc
            }
            (
                ThinDirNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                ThinDirNode::Internal {
                    bitmap: bb,
                    children: cb,
                    ..
                },
            ) => {
                let mut acc = 0.0f64;
                let mut only_a = ba & !bb;
                while only_a != 0 {
                    let bit = only_a.trailing_zeros();
                    only_a &= only_a - 1;
                    let ia = (ba & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += ca[ia].q_sum();
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += cb[ib].q_sum();
                }
                let mut common = ba & bb;
                let child_shift = shift - 4;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::l2_direct(
                        &ca[ia],
                        &cb[ib],
                        base_chunks,
                        child_shift,
                        prefix | (bit << shift),
                    );
                }
                acc
            }
            _ => unreachable!(),
        }
    }

    fn collect_unique_bytes(
        node: &Arc<ThinDirNode>,
        seen_dir: &mut HashSet<usize>,
        seen_regions: &mut HashSet<usize>,
        seen_subs: &mut HashSet<usize>,
    ) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen_dir.insert(ptr) {
            return 0;
        }
        let mut bytes = 16 + std::mem::size_of::<ThinDirNode>();
        match node.as_ref() {
            ThinDirNode::Leaf { regions, .. } => {
                bytes += regions.len() * std::mem::size_of::<Arc<RegionNode>>();
                for r in regions.iter() {
                    bytes += RegionNode::collect_unique_bytes(r, seen_regions, seen_subs);
                }
            }
            ThinDirNode::Internal { children, .. } => {
                bytes += children.len() * std::mem::size_of::<Arc<ThinDirNode>>();
                for c in children.iter() {
                    bytes += Self::collect_unique_bytes(c, seen_dir, seen_regions, seen_subs);
                }
            }
        }
        bytes
    }
}

// ============================================================================
// Public CK4.5 Struct: `AdaptiveFractal`
// ============================================================================

#[derive(Debug)]
struct AdaptiveBaseDir {
    id: u64,
    chunks: Box<[Arc<ChunkBase>]>,
    norm_sq: f64,
    dim: usize,
    chunk_bits: u32,
    chunk_mask: usize,
    root_shift: u32,
}

/// CK4.5: Adaptive Persistent Algebraic Data Structure with 4-state recursive regions
/// (`Shared | Sparse | Split | Dense`) and thin 8-byte-slot 16-way bitmap directory.
#[derive(Clone, Debug)]
pub struct AdaptiveFractal {
    base_dir: Arc<AdaptiveBaseDir>,
    root: Option<Arc<ThinDirNode>>,
    overridden_count: usize,
    config: AdaptiveConfig,
}

impl AdaptiveFractal {
    fn compute_root_shift(num_chunks: usize) -> u32 {
        if num_chunks <= 16 {
            return 0;
        }
        let mut shift = 4u32;
        while (1usize << (shift + 4)) < num_chunks {
            shift += 4;
        }
        shift
    }

    pub fn from_slice_with_config(data: &[f32], config: AdaptiveConfig) -> Self {
        assert!(
            config.chunk_size.is_power_of_two()
                && config.chunk_size >= SUB_SIZE
                && config.chunk_size <= 4096,
            "chunk_size must be power of two in 256..=4096"
        );
        let chunk_bits = config.chunk_size.trailing_zeros();
        let chunk_mask = config.chunk_size - 1;
        let num_chunks = data.len().div_ceil(config.chunk_size);
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut norm_sq = 0.0f64;

        let mut offset = 0;
        while offset < data.len() {
            let end = (offset + config.chunk_size).min(data.len());
            let base = ChunkBase::from_slice(&data[offset..end]);
            norm_sq += base.norm_sq;
            chunks.push(base);
            offset = end;
        }

        let base_dir = Arc::new(AdaptiveBaseDir {
            id: NEXT_BASE_ID.fetch_add(1, Ordering::Relaxed),
            chunks: chunks.into_boxed_slice(),
            norm_sq,
            dim: data.len(),
            chunk_bits,
            chunk_mask,
            root_shift: Self::compute_root_shift(num_chunks),
        });

        Self {
            base_dir,
            root: None,
            overridden_count: 0,
            config,
        }
    }

    #[inline]
    pub fn overridden_chunks(&self) -> usize {
        self.overridden_count
    }

    #[inline]
    fn c_total(&self) -> f64 {
        self.root.as_ref().map_or(0.0, |r| r.c_sum())
    }

    #[inline]
    fn q_total(&self) -> f64 {
        self.root.as_ref().map_or(0.0, |r| r.q_sum())
    }

    #[inline]
    fn ptr_eq_dir(&self, other: &Self) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub fn total_unique_bytes(versions: &[&Self]) -> usize {
        let mut seen_base_dirs = HashSet::new();
        let mut seen_dir = HashSet::new();
        let mut seen_regions = HashSet::new();
        let mut seen_subs = HashSet::new();
        let mut total = 0usize;

        for v in versions {
            let bptr = Arc::as_ptr(&v.base_dir) as usize;
            if seen_base_dirs.insert(bptr) {
                total += 16
                    + std::mem::size_of::<AdaptiveBaseDir>()
                    + v.base_dir.chunks.len() * std::mem::size_of::<Arc<ChunkBase>>();
                for c in v.base_dir.chunks.iter() {
                    total += 16
                        + std::mem::size_of::<ChunkBase>()
                        + c.data.len() * std::mem::size_of::<f32>();
                }
            }
            if let Some(r) = &v.root {
                total += ThinDirNode::collect_unique_bytes(
                    r,
                    &mut seen_dir,
                    &mut seen_regions,
                    &mut seen_subs,
                );
            }
        }
        total
    }
}

impl AlgebraVec for AdaptiveFractal {
    fn from_slice(data: &[f32]) -> Self {
        Self::from_slice_with_config(data, AdaptiveConfig::default())
    }

    #[inline]
    fn len(&self) -> usize {
        self.base_dir.dim
    }

    #[inline]
    fn fork(&self) -> Self {
        Self {
            base_dir: Arc::clone(&self.base_dir),
            root: self.root.clone(),
            overridden_count: self.overridden_count,
            config: self.config,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        debug_assert!(idx < self.base_dir.dim);
        let chunk_id = idx >> self.base_dir.chunk_bits;
        let local = (idx & self.base_dir.chunk_mask) as u16;
        let s_base = &self.base_dir.chunks[chunk_id];
        match self
            .root
            .as_ref()
            .and_then(|r| r.get(chunk_id as u32, self.base_dir.root_shift))
        {
            Some(reg) => reg.get(local, s_base),
            None => s_base.data[local as usize],
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        debug_assert!(idx < self.base_dir.dim);
        let chunk_id = (idx >> self.base_dir.chunk_bits) as u32;
        let local = (idx & self.base_dir.chunk_mask) as u16;
        let s_base = &self.base_dir.chunks[chunk_id as usize];

        // Early exit if unchanged (avoids any CoW allocation).
        let cur = match self
            .root
            .as_ref()
            .and_then(|r| r.get(chunk_id, self.base_dir.root_shift))
        {
            Some(reg) => reg.get(local, s_base),
            None => s_base.data[local as usize],
        };
        if cur == val {
            return;
        }

        match &mut self.root {
            None => {
                let reg = RegionNode::singleton(local, val, s_base);
                self.root = Some(ThinDirNode::singleton(
                    chunk_id,
                    reg,
                    self.base_dir.root_shift,
                ));
                self.overridden_count = 1;
            }
            Some(root_arc) => {
                let (became_empty, _, _, dcount) = ThinDirNode::update(
                    root_arc,
                    chunk_id,
                    local,
                    val,
                    s_base,
                    self.config,
                    self.base_dir.root_shift,
                );
                self.overridden_count = (self.overridden_count as isize + dcount) as usize;
                if became_empty {
                    self.root = None;
                    self.overridden_count = 0;
                }
            }
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        (self.base_dir.norm_sq + 2.0 * self.c_total() + self.q_total()).max(0.0)
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base_dir, &other.base_dir) {
            if self.ptr_eq_dir(other) {
                return self.norm_sq();
            }
            let cross = match (&self.root, &other.root) {
                (Some(a), Some(b)) => ThinDirNode::intersect_chi(
                    a,
                    b,
                    &self.base_dir.chunks,
                    self.base_dir.root_shift,
                    0,
                ),
                _ => 0.0,
            };
            return self.base_dir.norm_sq + self.c_total() + other.c_total() + cross;
        }

        let mut acc = 0.0f64;
        for i in 0..self.len() {
            acc += (self.get(i) as f64) * (other.get(i) as f64);
        }
        acc
    }

    #[inline]
    fn distance_squared(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base_dir, &other.base_dir) {
            return match (&self.root, &other.root) {
                (None, None) => 0.0,
                (Some(a), None) => a.q_sum().max(0.0),
                (None, Some(b)) => b.q_sum().max(0.0),
                (Some(a), Some(b)) => ThinDirNode::l2_direct(
                    a,
                    b,
                    &self.base_dir.chunks,
                    self.base_dir.root_shift,
                    0,
                )
                .max(0.0),
            };
        }

        let mut acc = 0.0f64;
        for i in 0..self.len() {
            let d = (self.get(i) as f64) - (other.get(i) as f64);
            acc += d * d;
        }
        acc.max(0.0)
    }

    fn incremental_bytes(&self) -> usize {
        let mut seen_dir = HashSet::new();
        let mut seen_regions = HashSet::new();
        let mut seen_subs = HashSet::new();
        match &self.root {
            Some(r) => {
                ThinDirNode::collect_unique_bytes(r, &mut seen_dir, &mut seen_regions, &mut seen_subs)
            }
            None => 0,
        }
    }
}

// ============================================================================
// CK5 Read-Only `pub(crate)` Bridge Hooks (zero impact on CK4.5 behavior!)
// ============================================================================

impl SubRegion {
    #[inline]
    fn dot_delta_with_slice(&self, s_sub: &[f32], target_sub: &[f32]) -> f64 {
        match self {
            SubRegion::Sparse { keys, deltas, .. } => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += (target_sub[k as usize] as f64) * (d as f64);
                }
                acc
            }
            SubRegion::Dense { data, .. } => data
                .iter()
                .zip(s_sub.iter())
                .zip(target_sub.iter())
                .map(|((&x, &s), &t)| ((x as f64) - (s as f64)) * (t as f64))
                .sum(),
        }
    }

    #[inline]
    fn dot_delta_with_diff(&self, s_sub: &[f32], t_sub: &[f32]) -> f64 {
        match self {
            SubRegion::Sparse { keys, deltas, .. } => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    let st = (s_sub[k as usize] as f64) - (t_sub[k as usize] as f64);
                    acc += st * (d as f64);
                }
                acc
            }
            SubRegion::Dense { data, .. } => data
                .iter()
                .zip(s_sub.iter())
                .zip(t_sub.iter())
                .map(|((&x, &s), &t)| {
                    let a = (x as f64) - (s as f64);
                    let st = (s as f64) - (t as f64);
                    a * st
                })
                .sum(),
        }
    }

    #[inline]
    fn chi_cross_base(a: &Arc<SubRegion>, b: &Arc<SubRegion>, s_sub: &[f32], t_sub: &[f32]) -> f64 {
        match (a.as_ref(), b.as_ref()) {
            (
                SubRegion::Sparse {
                    keys: ka,
                    deltas: da,
                    ..
                },
                SubRegion::Sparse {
                    keys: kb,
                    deltas: db,
                    ..
                },
            ) => dot_sorted_u8(ka, da, kb, db),
            (SubRegion::Sparse { keys, deltas, .. }, SubRegion::Dense { data, .. }) => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    let db = (data[k as usize] as f64) - (t_sub[k as usize] as f64);
                    acc += (d as f64) * db;
                }
                acc
            }
            (SubRegion::Dense { data, .. }, SubRegion::Sparse { keys, deltas, .. }) => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    let da = (data[k as usize] as f64) - (s_sub[k as usize] as f64);
                    acc += da * (d as f64);
                }
                acc
            }
            (SubRegion::Dense { data: da, .. }, SubRegion::Dense { data: db, .. }) => da
                .iter()
                .zip(s_sub.iter())
                .zip(db.iter().zip(t_sub.iter()))
                .map(|((&xa, &xs), (&xb, &xt))| {
                    ((xa as f64) - (xs as f64)) * ((xb as f64) - (xt as f64))
                })
                .sum(),
        }
    }
}

impl RegionNode {
    #[inline]
    fn dot_delta_with_base(&self, s_base: &ChunkBase, t_base: &ChunkBase) -> f64 {
        match self {
            RegionNode::Sparse { keys, deltas, .. } => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += (t_base.data[k as usize] as f64) * (d as f64);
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
                    acc += subs[idx].dot_delta_with_slice(
                        s_base.sub_slice(sub_id),
                        t_base.sub_slice(sub_id),
                    );
                    idx += 1;
                }
                acc
            }
            RegionNode::Dense { data, .. } => data
                .iter()
                .zip(s_base.data.iter())
                .zip(t_base.data.iter())
                .map(|((&x, &s), &t)| ((x as f64) - (s as f64)) * (t as f64))
                .sum(),
        }
    }

    #[inline]
    fn dot_delta_with_base_diff(&self, s_base: &ChunkBase, t_base: &ChunkBase) -> f64 {
        match self {
            RegionNode::Sparse { keys, deltas, .. } => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    let st = (s_base.data[k as usize] as f64) - (t_base.data[k as usize] as f64);
                    acc += st * (d as f64);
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
                    acc += subs[idx].dot_delta_with_diff(
                        s_base.sub_slice(sub_id),
                        t_base.sub_slice(sub_id),
                    );
                    idx += 1;
                }
                acc
            }
            RegionNode::Dense { data, .. } => data
                .iter()
                .zip(s_base.data.iter())
                .zip(t_base.data.iter())
                .map(|((&x, &s), &t)| ((x as f64) - (s as f64)) * ((s as f64) - (t as f64)))
                .sum(),
        }
    }

    #[inline]
    fn chi_cross_base(
        a: &Arc<RegionNode>,
        b: &Arc<RegionNode>,
        s_base: &ChunkBase,
        t_base: &ChunkBase,
    ) -> f64 {
        match (a.as_ref(), b.as_ref()) {
            (
                RegionNode::Sparse {
                    keys: ka,
                    deltas: da,
                    ..
                },
                RegionNode::Sparse {
                    keys: kb,
                    deltas: db,
                    ..
                },
            ) => dot_sorted_u16(ka, da, kb, db),
            (RegionNode::Sparse { keys, deltas, .. }, other) => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += (d as f64) * other.delta_at(k, t_base);
                }
                acc
            }
            (other, RegionNode::Sparse { keys, deltas, .. }) => {
                let mut acc = 0.0f64;
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    acc += other.delta_at(k, s_base) * (d as f64);
                }
                acc
            }
            (
                RegionNode::Split {
                    bitmap: ba,
                    subs: sa,
                    ..
                },
                RegionNode::Split {
                    bitmap: bb,
                    subs: sb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let sub_id = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << sub_id) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += SubRegion::chi_cross_base(
                        &sa[ia],
                        &sb[ib],
                        s_base.sub_slice(sub_id as usize),
                        t_base.sub_slice(sub_id as usize),
                    );
                }
                acc
            }
            (RegionNode::Split { bitmap, subs, .. }, RegionNode::Dense { data, .. }) => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0.0f64;
                while bm != 0 {
                    let sub_id = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    let start = sub_id << SUB_BITS;
                    let s_sub = s_base.sub_slice(sub_id);
                    let t_sub = t_base.sub_slice(sub_id);
                    let db_sub = &data[start..start + t_sub.len()];
                    match subs[idx].as_ref() {
                        SubRegion::Sparse { keys, deltas, .. } => {
                            for (&k, &d) in keys.iter().zip(deltas.iter()) {
                                let db = (db_sub[k as usize] as f64) - (t_sub[k as usize] as f64);
                                acc += (d as f64) * db;
                            }
                        }
                        SubRegion::Dense { data: da_sub, .. } => {
                            acc += da_sub
                                .iter()
                                .zip(s_sub.iter())
                                .zip(db_sub.iter().zip(t_sub.iter()))
                                .map(|((&xa, &xs), (&xb, &xt))| {
                                    ((xa as f64) - (xs as f64)) * ((xb as f64) - (xt as f64))
                                })
                                .sum::<f64>();
                        }
                    }
                    idx += 1;
                }
                acc
            }
            (RegionNode::Dense { data, .. }, RegionNode::Split { bitmap, subs, .. }) => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0.0f64;
                while bm != 0 {
                    let sub_id = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    let start = sub_id << SUB_BITS;
                    let s_sub = s_base.sub_slice(sub_id);
                    let t_sub = t_base.sub_slice(sub_id);
                    let da_sub = &data[start..start + s_sub.len()];
                    match subs[idx].as_ref() {
                        SubRegion::Sparse { keys, deltas, .. } => {
                            for (&k, &d) in keys.iter().zip(deltas.iter()) {
                                let da = (da_sub[k as usize] as f64) - (s_sub[k as usize] as f64);
                                acc += da * (d as f64);
                            }
                        }
                        SubRegion::Dense { data: db_sub, .. } => {
                            acc += da_sub
                                .iter()
                                .zip(s_sub.iter())
                                .zip(db_sub.iter().zip(t_sub.iter()))
                                .map(|((&xa, &xs), (&xb, &xt))| {
                                    ((xa as f64) - (xs as f64)) * ((xb as f64) - (xt as f64))
                                })
                                .sum::<f64>();
                        }
                    }
                    idx += 1;
                }
                acc
            }
            (RegionNode::Dense { data: da, .. }, RegionNode::Dense { data: db, .. }) => da
                .iter()
                .zip(s_base.data.iter())
                .zip(db.iter().zip(t_base.data.iter()))
                .map(|((&xa, &xs), (&xb, &xt))| {
                    ((xa as f64) - (xs as f64)) * ((xb as f64) - (xt as f64))
                })
                .sum(),
        }
    }

    fn materialize_to_chunk_base(&self, s_base: &ChunkBase) -> Arc<ChunkBase> {
        match self {
            RegionNode::Sparse { keys, deltas, .. } => {
                let mut data = s_base.data.to_vec();
                for (&k, &d) in keys.iter().zip(deltas.iter()) {
                    data[k as usize] += d;
                }
                ChunkBase::from_slice(&data)
            }
            RegionNode::Split { bitmap, subs, .. } => {
                let mut data = s_base.data.to_vec();
                let mut bm = *bitmap;
                let mut idx = 0usize;
                while bm != 0 {
                    let sub_id = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    let start = sub_id << SUB_BITS;
                    match subs[idx].as_ref() {
                        SubRegion::Sparse { keys, deltas, .. } => {
                            for (&k, &d) in keys.iter().zip(deltas.iter()) {
                                data[start + k as usize] += d;
                            }
                        }
                        SubRegion::Dense { data: sd, .. } => {
                            data[start..start + sd.len()].copy_from_slice(sd);
                        }
                    }
                    idx += 1;
                }
                ChunkBase::from_slice(&data)
            }
            RegionNode::Dense { data, .. } => ChunkBase::from_slice(data),
        }
    }
}

impl ThinDirNode {
    fn for_each_region<F: FnMut(u32, &Arc<RegionNode>)>(&self, shift: u32, prefix: u32, f: &mut F) {
        match self {
            ThinDirNode::Leaf {
                bitmap, regions, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    f(prefix | bit, &regions[idx]);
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
                    children[idx].for_each_region(shift - 4, prefix | (bit << shift), f);
                    idx += 1;
                }
            }
        }
    }

    #[inline]
    fn intersect_cross_base(
        a: &Arc<ThinDirNode>,
        b: &Arc<ThinDirNode>,
        s_chunks: &[Arc<ChunkBase>],
        t_chunks: &[Arc<ChunkBase>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        match (a.as_ref(), b.as_ref()) {
            (
                ThinDirNode::Leaf {
                    bitmap: ba,
                    regions: ra,
                    ..
                },
                ThinDirNode::Leaf {
                    bitmap: bb,
                    regions: rb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    let cid = (prefix | bit) as usize;
                    acc += RegionNode::chi_cross_base(
                        &ra[ia],
                        &rb[ib],
                        &s_chunks[cid],
                        &t_chunks[cid],
                    );
                }
                acc
            }
            (
                ThinDirNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                ThinDirNode::Internal {
                    bitmap: bb,
                    children: cb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                let child_shift = shift - 4;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::intersect_cross_base(
                        &ca[ia],
                        &cb[ib],
                        s_chunks,
                        t_chunks,
                        child_shift,
                        prefix | (bit << shift),
                    );
                }
                acc
            }
            _ => unreachable!(),
        }
    }
}

impl AdaptiveFractal {
    #[inline]
    pub(crate) fn base_id(&self) -> u64 {
        self.base_dir.id
    }

    #[inline]
    pub(crate) fn chunk_size(&self) -> usize {
        self.config.chunk_size
    }

    #[inline]
    pub(crate) fn base_chunks(&self) -> &[Arc<ChunkBase>] {
        &self.base_dir.chunks
    }

    #[inline]
    pub(crate) fn base_norm_sq(&self) -> f64 {
        self.base_dir.norm_sq
    }

    #[inline]
    pub(crate) fn c_total_val(&self) -> f64 {
        self.c_total()
    }

    #[inline]
    pub(crate) fn q_total_val(&self) -> f64 {
        self.q_total()
    }

    /// Computes `<target_base, delta_self>` in O(|delta_self|).
    #[inline]
    pub(crate) fn dot_delta_with_base(&self, target_chunks: &[Arc<ChunkBase>]) -> f64 {
        let Some(root) = &self.root else {
            return 0.0;
        };
        let mut acc = 0.0f64;
        let s_chunks = &self.base_dir.chunks;
        root.for_each_region(self.base_dir.root_shift, 0, &mut |cid, reg| {
            let idx = cid as usize;
            acc += reg.dot_delta_with_base(&s_chunks[idx], &target_chunks[idx]);
        });
        acc
    }

    /// Computes `<self_base - other_base, delta_self>` in O(|delta_self|), avoiding cancellation.
    #[inline]
    pub(crate) fn dot_delta_with_base_diff(&self, other_chunks: &[Arc<ChunkBase>]) -> f64 {
        let Some(root) = &self.root else {
            return 0.0;
        };
        let mut acc = 0.0f64;
        let s_chunks = &self.base_dir.chunks;
        root.for_each_region(self.base_dir.root_shift, 0, &mut |cid, reg| {
            let idx = cid as usize;
            if !Arc::ptr_eq(&s_chunks[idx], &other_chunks[idx]) {
                acc += reg.dot_delta_with_base_diff(&s_chunks[idx], &other_chunks[idx]);
            }
        });
        acc
    }

    /// Computes `<delta_self, delta_other>` across two different bases with identical chunk_size
    /// in O(min(|E_A|, |E_B|)) via u16 bitmap intersection.
    #[inline]
    pub(crate) fn intersect_cross_base(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.config.chunk_size, other.config.chunk_size);
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => {
                if self.base_dir.id == other.base_dir.id {
                    ThinDirNode::intersect_chi(
                        a,
                        b,
                        &self.base_dir.chunks,
                        self.base_dir.root_shift,
                        0,
                    )
                } else {
                    ThinDirNode::intersect_cross_base(
                        a,
                        b,
                        &self.base_dir.chunks,
                        &other.base_dir.chunks,
                        self.base_dir.root_shift,
                        0,
                    )
                }
            }
            _ => 0.0,
        }
    }

    /// Computes exact direct `||A - B||^2` over the union of active chunks for:
    /// - Parent-child: `A = S + a`, `B = T + b` where `T = S + delta_st` (`A - B = a - delta_st - b`).
    /// - Sibling: `A = S_1 + a`, `B = S_2 + b` where `S_1 = S_0 + d1`, `S_2 = S_0 + d2`.
    /// Never subtracts large squared aggregates — immune to catastrophic cancellation!
    pub(crate) fn direct_l2_with_other(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        let s_chunks = &self.base_dir.chunks;
        let t_chunks = &other.base_dir.chunks;
        let num_chunks = s_chunks.len();
        let mut acc = 0.0f64;

        for cid in 0..num_chunks {
            let ra = self
                .root
                .as_ref()
                .and_then(|r| r.get(cid as u32, self.base_dir.root_shift));
            let rb = other
                .root
                .as_ref()
                .and_then(|r| r.get(cid as u32, other.base_dir.root_shift));

            // Identical base chunk AND neither side modified it => exact 0.0!
            if ra.is_none() && rb.is_none() && Arc::ptr_eq(&s_chunks[cid], &t_chunks[cid]) {
                continue;
            }

            let sb = &s_chunks[cid];
            let tb = &t_chunks[cid];
            let len = sb.data.len();

            // Fast exact sparse-union path when base chunks are ptr_eq and both sides are Sparse/None!
            if Arc::ptr_eq(sb, tb) {
                match (ra, rb) {
                    (Some(r1), Some(r2)) => {
                        acc += RegionNode::l2_direct(r1, r2, sb);
                        continue;
                    }
                    (Some(r1), None) => {
                        acc += r1.q_region();
                        continue;
                    }
                    (None, Some(r2)) => {
                        acc += r2.q_region();
                        continue;
                    }
                    (None, None) => continue,
                }
            }

            // Differing base chunks: exact coordinate-wise (A[k] - B[k])^2 (zero cancellation!).
            for k in 0..len {
                let va = match ra {
                    Some(r) => r.get(k as u16, sb),
                    None => sb.data[k],
                };
                let vb = match rb {
                    Some(r) => r.get(k as u16, tb),
                    None => tb.data[k],
                };
                let d = (va as f64) - (vb as f64);
                acc += d * d;
            }
        }
        acc
    }

    /// Collects the sorted list of chunk IDs modified in `self.root`.
    pub(crate) fn modified_chunk_ids(&self, out: &mut Vec<u32>) {
        if let Some(r) = &self.root {
            r.for_each_region(self.base_dir.root_shift, 0, &mut |cid, _| out.push(cid));
        }
    }

    /// Computes exact direct `||A - B||^2` restricted strictly to `active_chunks` (where
    /// `A` and `B` are guaranteed identical outside `active_chunks`, e.g. sparse lineage union!).
    pub(crate) fn direct_l2_on_chunks(&self, other: &Self, active_chunks: &[u32]) -> f64 {
        let s_chunks = &self.base_dir.chunks;
        let t_chunks = &other.base_dir.chunks;
        let mut acc = 0.0f64;

        for &cid in active_chunks {
            let idx = cid as usize;
            let ra = self
                .root
                .as_ref()
                .and_then(|r| r.get(cid, self.base_dir.root_shift));
            let rb = other
                .root
                .as_ref()
                .and_then(|r| r.get(cid, other.base_dir.root_shift));
            let sb = &s_chunks[idx];
            let tb = &t_chunks[idx];

            if Arc::ptr_eq(sb, tb) {
                match (ra, rb) {
                    (Some(r1), Some(r2)) => acc += RegionNode::l2_direct(r1, r2, sb),
                    (Some(r1), None) => acc += r1.q_region(),
                    (None, Some(r2)) => acc += r2.q_region(),
                    (None, None) => {}
                }
                continue;
            }

            // Differing chunk bases on an active lineage chunk: exact coordinate-wise difference.
            for k in 0..sb.data.len() {
                let va = match ra {
                    Some(r) => r.get(k as u16, sb),
                    None => sb.data[k],
                };
                let vb = match rb {
                    Some(r) => r.get(k as u16, tb),
                    None => tb.data[k],
                };
                let d = (va as f64) - (vb as f64);
                acc += d * d;
            }
        }
        acc
    }

    /// Materializes `self` into a new `AdaptiveFractal` with a fresh `base_id`,
    /// structurally sharing all unmodified `Arc<ChunkBase>` slices from the parent base.
    pub(crate) fn materialize_as_new_base(&self) -> Self {
        let mut new_chunks = self.base_dir.chunks.to_vec();
        if let Some(root) = &self.root {
            let s_chunks = &self.base_dir.chunks;
            root.for_each_region(self.base_dir.root_shift, 0, &mut |cid, reg| {
                let idx = cid as usize;
                new_chunks[idx] = reg.materialize_to_chunk_base(&s_chunks[idx]);
            });
        }
        let norm_sq: f64 = new_chunks.iter().map(|c| c.norm_sq).sum();
        let new_base = Arc::new(AdaptiveBaseDir {
            id: NEXT_BASE_ID.fetch_add(1, Ordering::Relaxed),
            chunks: new_chunks.into_boxed_slice(),
            norm_sq,
            dim: self.base_dir.dim,
            chunk_bits: self.base_dir.chunk_bits,
            chunk_mask: self.base_dir.chunk_mask,
            root_shift: self.base_dir.root_shift,
        });
        Self {
            base_dir: new_base,
            root: None,
            overridden_count: 0,
            config: self.config,
        }
    }
}
