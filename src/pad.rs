//! CK4: Persistent Algebraic Directory (`FractalPad<D>`)
//!
//! Eliminates flat `OverrideLayer` cloning from CK3 while preserving difference-native
//! algebraic query speed AND adding a new algebraic property:
//!
//! **Shared-Subtree Cancellation Identity:**
//! Whenever two versions share an identical persistent directory subtree `T` (`Arc::ptr_eq`),
//! the entire subtree's contribution to the compositional cross-term collapses in O(1) to:
//!   - `+T.q_sum` for inner product (`dot`)
//!   - `-2 * T.q_sum` for squared Euclidean distance (`distance_squared`)
//!
//! This module implements and benchmarks three distinct Persistent Algebraic Directory designs:
//! 1. `BitmapTrieDir`   — 64-way CHAMP/HAMT-style compressed bitmap-indexed trie (`u64` popcount)
//! 2. `Radix16Dir`      — 16-way fixed-slot persistent radix directory (`u16` occupancy mask)
//! 3. `HybridInlineDir` — compact sorted inline layer (<= 8 overrides) promoting to `BitmapTrieDir`

use std::collections::HashSet;
use std::sync::Arc;

use crate::AlgebraVec;
use crate::fractal::FractalConfig;

// ============================================================================
// Chunk Engine (self-contained so CK3 fractal.rs remains an immutable baseline)
// ============================================================================

#[derive(Debug)]
pub struct ChunkBase {
    data: Box<[f32]>,
    norm_sq: f64,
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
    fn dot_slices(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum()
    }

    #[inline]
    fn l2_sq_slices(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x as f64) - (y as f64);
                d * d
            })
            .sum()
    }
}

#[derive(Clone, Debug)]
pub struct ChunkDelta {
    base: Arc<ChunkBase>,
    keys: Vec<u16>,
    deltas: Vec<f32>,
    c_dot: f64,
    q_norm: f64,
}

impl ChunkDelta {
    fn new(base: Arc<ChunkBase>) -> Self {
        Self {
            base,
            keys: Vec::new(),
            deltas: Vec::new(),
            c_dot: 0.0,
            q_norm: 0.0,
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        (self.base.norm_sq + 2.0 * self.c_dot + self.q_norm).max(0.0)
    }

    #[inline]
    fn get(&self, local: u16) -> f32 {
        let b = self.base.data[local as usize];
        match self.keys.binary_search(&local) {
            Ok(pos) => b + self.deltas[pos],
            Err(_) => b,
        }
    }

    #[inline]
    fn set(&mut self, local: u16, val: f32) -> (f32, f32) {
        let base_val = self.base.data[local as usize];
        let new_delta = val - base_val;
        let s = base_val as f64;

        match self.keys.binary_search(&local) {
            Ok(pos) => {
                let old_delta = self.deltas[pos];
                let old_eff = base_val + old_delta;
                if old_delta == new_delta {
                    return (old_eff, old_eff);
                }
                let old_d = old_delta as f64;
                let new_d = new_delta as f64;
                self.c_dot += s * (new_d - old_d);
                self.q_norm += new_d * new_d - old_d * old_d;

                if new_delta == 0.0 {
                    self.keys.remove(pos);
                    self.deltas.remove(pos);
                    if self.keys.is_empty() {
                        self.c_dot = 0.0;
                        self.q_norm = 0.0;
                    }
                    (old_eff, base_val)
                } else {
                    self.deltas[pos] = new_delta;
                    (old_eff, base_val + new_delta)
                }
            }
            Err(pos) => {
                if new_delta == 0.0 {
                    return (base_val, base_val);
                }
                let new_d = new_delta as f64;
                self.c_dot += s * new_d;
                self.q_norm += new_d * new_d;
                self.keys.insert(pos, local);
                self.deltas.insert(pos, new_delta);
                (base_val, base_val + new_delta)
            }
        }
    }

    fn materialize(&self) -> Arc<ChunkBase> {
        let mut data = self.base.data.to_vec();
        for (&k, &d) in self.keys.iter().zip(self.deltas.iter()) {
            data[k as usize] += d;
        }
        let norm_sq: f64 = data.iter().map(|&x| (x as f64) * (x as f64)).sum();
        Arc::new(ChunkBase {
            data: data.into_boxed_slice(),
            norm_sq,
        })
    }

    #[inline]
    fn dot_deltas(a: &ChunkDelta, b: &ChunkDelta) -> f64 {
        let (small, large) = if a.keys.len() <= b.keys.len() {
            (a, b)
        } else {
            (b, a)
        };
        let n_small = small.keys.len();
        let n_large = large.keys.len();
        if n_small == 0 {
            return 0.0;
        }
        let mut acc = 0.0f64;
        if n_large >= n_small * 4 {
            for i in 0..n_small {
                let k = small.keys[i];
                if let Ok(j) = large.keys.binary_search(&k) {
                    acc += (small.deltas[i] as f64) * (large.deltas[j] as f64);
                }
            }
        } else {
            let mut i = 0usize;
            let mut j = 0usize;
            while i < n_small && j < n_large {
                let ka = small.keys[i];
                let kb = large.keys[j];
                if ka == kb {
                    acc += (small.deltas[i] as f64) * (large.deltas[j] as f64);
                    i += 1;
                    j += 1;
                } else if ka < kb {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
        acc
    }

    #[inline]
    fn dot_with_slice(&self, dense: &[f32]) -> f64 {
        let mut acc = 0.0f64;
        for (&k, &d) in self.keys.iter().zip(self.deltas.iter()) {
            acc += (dense[k as usize] as f64) * (d as f64);
        }
        acc
    }

    #[inline]
    fn dot_diff_with_chunk(&self, other: &ChunkNode) -> f64 {
        let mut acc = 0.0f64;
        match other {
            ChunkNode::Base(ob) => {
                for (&k, &d) in self.keys.iter().zip(self.deltas.iter()) {
                    let diff = (ob.data[k as usize] as f64) - (self.base.data[k as usize] as f64);
                    acc += diff * (d as f64);
                }
            }
            ChunkNode::Delta(_) => {
                for (&k, &d) in self.keys.iter().zip(self.deltas.iter()) {
                    let diff = (other.get(k) as f64) - (self.base.data[k as usize] as f64);
                    acc += diff * (d as f64);
                }
            }
        }
        acc
    }
}

#[derive(Clone, Debug)]
pub enum ChunkNode {
    Base(Arc<ChunkBase>),
    Delta(ChunkDelta),
}

impl ChunkNode {
    #[inline]
    fn norm_sq(&self) -> f64 {
        match self {
            ChunkNode::Base(b) => b.norm_sq,
            ChunkNode::Delta(d) => d.norm_sq(),
        }
    }

    #[inline]
    fn get(&self, local: u16) -> f32 {
        match self {
            ChunkNode::Base(b) => b.data[local as usize],
            ChunkNode::Delta(d) => d.get(local),
        }
    }

    #[inline]
    fn compositional_cross_delta(a: &ChunkNode, b: &ChunkNode, s: &ChunkNode) -> Option<f64> {
        let ChunkNode::Base(sb) = s else {
            return None;
        };
        match (a, b) {
            (ChunkNode::Delta(da), ChunkNode::Delta(db))
                if Arc::ptr_eq(&da.base, sb) && Arc::ptr_eq(&db.base, sb) =>
            {
                Some(ChunkDelta::dot_deltas(da, db))
            }
            (ChunkNode::Delta(da), other) if Arc::ptr_eq(&da.base, sb) => {
                Some(da.dot_diff_with_chunk(other))
            }
            (other, ChunkNode::Delta(db)) if Arc::ptr_eq(&db.base, sb) => {
                Some(db.dot_diff_with_chunk(other))
            }
            _ => None,
        }
    }

    #[inline]
    fn dot(a: &Arc<ChunkNode>, b: &Arc<ChunkNode>) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.norm_sq();
        }
        match (a.as_ref(), b.as_ref()) {
            (ChunkNode::Base(ba), ChunkNode::Base(bb)) => {
                if Arc::ptr_eq(ba, bb) {
                    ba.norm_sq
                } else {
                    ChunkBase::dot_slices(&ba.data, &bb.data)
                }
            }
            (ChunkNode::Base(ba), ChunkNode::Delta(db))
            | (ChunkNode::Delta(db), ChunkNode::Base(ba)) => {
                if Arc::ptr_eq(ba, &db.base) {
                    ba.norm_sq + db.c_dot
                } else {
                    ChunkBase::dot_slices(&ba.data, &db.base.data) + db.dot_with_slice(&ba.data)
                }
            }
            (ChunkNode::Delta(da), ChunkNode::Delta(db)) => {
                if Arc::ptr_eq(&da.base, &db.base) {
                    da.base.norm_sq + da.c_dot + db.c_dot + ChunkDelta::dot_deltas(da, db)
                } else {
                    ChunkBase::dot_slices(&da.base.data, &db.base.data)
                        + db.dot_with_slice(&da.base.data)
                        + da.dot_with_slice(&db.base.data)
                        + ChunkDelta::dot_deltas(da, db)
                }
            }
        }
    }

    #[inline]
    fn distance_squared(a: &Arc<ChunkNode>, b: &Arc<ChunkNode>) -> f64 {
        if Arc::ptr_eq(a, b) {
            return 0.0;
        }
        match (a.as_ref(), b.as_ref()) {
            (ChunkNode::Base(ba), ChunkNode::Base(bb)) => {
                if Arc::ptr_eq(ba, bb) {
                    0.0
                } else {
                    ChunkBase::l2_sq_slices(&ba.data, &bb.data)
                }
            }
            (ChunkNode::Base(ba), ChunkNode::Delta(db))
            | (ChunkNode::Delta(db), ChunkNode::Base(ba)) => {
                if Arc::ptr_eq(ba, &db.base) {
                    db.q_norm.max(0.0)
                } else {
                    let base_l2 = ChunkBase::l2_sq_slices(&ba.data, &db.base.data);
                    let cross = db.dot_with_slice(&ba.data) - db.c_dot;
                    (base_l2 + db.q_norm - 2.0 * cross).max(0.0)
                }
            }
            (ChunkNode::Delta(da), ChunkNode::Delta(db)) => {
                if Arc::ptr_eq(&da.base, &db.base) {
                    (da.q_norm + db.q_norm - 2.0 * ChunkDelta::dot_deltas(da, db)).max(0.0)
                } else {
                    let base_l2 = ChunkBase::l2_sq_slices(&da.base.data, &db.base.data);
                    let ab = ChunkDelta::dot_deltas(da, db);
                    let ba_minus_bb_dot_da = da.c_dot - da.dot_with_slice(&db.base.data);
                    let ba_minus_bb_dot_db = db.dot_with_slice(&da.base.data) - db.c_dot;
                    (base_l2
                        + da.q_norm
                        + db.q_norm
                        - 2.0 * ab
                        + 2.0 * ba_minus_bb_dot_da
                        - 2.0 * ba_minus_bb_dot_db)
                        .max(0.0)
                }
            }
        }
    }

    fn collect_unique_bytes(
        node: &Arc<ChunkNode>,
        seen_nodes: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        let mut bytes = 0usize;
        let ptr = Arc::as_ptr(node) as usize;
        if seen_nodes.insert(ptr) {
            bytes += 16 + std::mem::size_of::<ChunkNode>();
            match node.as_ref() {
                ChunkNode::Base(b) => {
                    let bptr = Arc::as_ptr(b) as usize;
                    if seen_bases.insert(bptr) {
                        bytes += 16
                            + std::mem::size_of::<ChunkBase>()
                            + b.data.len() * std::mem::size_of::<f32>();
                    }
                }
                ChunkNode::Delta(d) => {
                    bytes += d.keys.capacity() * std::mem::size_of::<u16>()
                        + d.deltas.capacity() * std::mem::size_of::<f32>();
                    let bptr = Arc::as_ptr(&d.base) as usize;
                    if seen_bases.insert(bptr) {
                        bytes += 16
                            + std::mem::size_of::<ChunkBase>()
                            + d.base.data.len() * std::mem::size_of::<f32>();
                    }
                }
            }
        }
        bytes
    }
}

#[derive(Clone, Debug)]
pub struct OverrideEntry {
    pub chunk: Arc<ChunkNode>,
    /// <S_i, A_i> - ||S_i||^2
    pub c_region: f64,
    /// ||A_i - S_i||^2
    pub q_region: f64,
}

#[inline]
fn entry_dot_cross(a: &OverrideEntry, b: &OverrideEntry, s_chunk: &Arc<ChunkNode>) -> f64 {
    if Arc::ptr_eq(&a.chunk, &b.chunk) {
        return a.q_region;
    }
    if let Some(cross) = ChunkNode::compositional_cross_delta(&a.chunk, &b.chunk, s_chunk) {
        cross
    } else {
        ChunkNode::dot(&a.chunk, &b.chunk) - s_chunk.norm_sq() - a.c_region - b.c_region
    }
}

#[inline]
fn entry_l2_cross(a: &OverrideEntry, b: &OverrideEntry, s_chunk: &Arc<ChunkNode>) -> f64 {
    if Arc::ptr_eq(&a.chunk, &b.chunk) {
        return -2.0 * a.q_region;
    }
    if let Some(cross) = ChunkNode::compositional_cross_delta(&a.chunk, &b.chunk, s_chunk) {
        -2.0 * cross
    } else {
        ChunkNode::distance_squared(&a.chunk, &b.chunk) - a.q_region - b.q_region
    }
}

// ============================================================================
// Persistent Algebraic Directory Trait
// ============================================================================

pub trait PersistentDirectory: Clone + Sized {
    fn empty(num_chunks: usize) -> Self;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn c_total(&self) -> f64;
    fn q_total(&self) -> f64;
    fn ptr_eq(&self, other: &Self) -> bool;
    fn get(&self, chunk_id: u32) -> Option<&OverrideEntry>;
    fn set_entry(&mut self, chunk_id: u32, entry: Option<OverrideEntry>);
    /// Optional single-pass in-place update when the path to `chunk_id` is uniquely owned.
    /// Closure receives `&mut OverrideEntry` and returns `(remove_entry, dc, dq)`.
    /// Returns `true` if handled in place, `false` to fall back to persistent `set_entry`.
    fn try_update_unique<F>(&mut self, _chunk_id: u32, _f: F) -> bool
    where
        F: FnOnce(&mut OverrideEntry) -> (bool, f64, f64),
    {
        false
    }
    fn intersect_dot(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64;
    fn intersect_l2(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64;
    fn for_each_entry<F: FnMut(u32, &OverrideEntry)>(&self, f: F);
    fn collect_unique_bytes(
        &self,
        seen_dir_nodes: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize;
}

// ============================================================================
// Design 1: BitmapTrieDir (64-way CHAMP/HAMT-style Bitmap-Indexed Algebraic Trie)
// ============================================================================

#[derive(Clone, Debug)]
enum BitmapNode {
    Leaf {
        bitmap: u64,
        entries: Box<[OverrideEntry]>,
        c_sum: f64,
        q_sum: f64,
    },
    Internal {
        bitmap: u64,
        children: Box<[Arc<BitmapNode>]>,
        c_sum: f64,
        q_sum: f64,
    },
}

impl BitmapNode {
    #[inline]
    fn c_sum(&self) -> f64 {
        match self {
            BitmapNode::Leaf { c_sum, .. } | BitmapNode::Internal { c_sum, .. } => *c_sum,
        }
    }

    #[inline]
    fn q_sum(&self) -> f64 {
        match self {
            BitmapNode::Leaf { q_sum, .. } | BitmapNode::Internal { q_sum, .. } => *q_sum,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32, shift: u32) -> Option<&OverrideEntry> {
        let slot = (chunk_id >> shift) & 63;
        let bit = 1u64 << slot;
        match self {
            BitmapNode::Leaf {
                bitmap, entries, ..
            } => {
                if (bitmap & bit) == 0 {
                    return None;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                Some(&entries[pos])
            }
            BitmapNode::Internal {
                bitmap, children, ..
            } => {
                if (bitmap & bit) == 0 {
                    return None;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                children[pos].get(chunk_id, shift - 6)
            }
        }
    }

    fn singleton(chunk_id: u32, entry: OverrideEntry, shift: u32) -> Arc<Self> {
        let slot = (chunk_id >> shift) & 63;
        let bit = 1u64 << slot;
        let c = entry.c_region;
        let q = entry.q_region;
        if shift == 0 {
            Arc::new(BitmapNode::Leaf {
                bitmap: bit,
                entries: Box::new([entry]),
                c_sum: c,
                q_sum: q,
            })
        } else {
            let child = Self::singleton(chunk_id, entry, shift - 6);
            Arc::new(BitmapNode::Internal {
                bitmap: bit,
                children: Box::new([child]),
                c_sum: c,
                q_sum: q,
            })
        }
    }

    /// Persistent insert/update/remove returning `(became_empty, dc, dq, count_delta)`.
    fn set(
        node: &mut Arc<Self>,
        chunk_id: u32,
        entry: Option<OverrideEntry>,
        shift: u32,
    ) -> (bool, f64, f64, isize) {
        let slot = (chunk_id >> shift) & 63;
        let bit = 1u64 << slot;

        // Fast path: uniquely owned node can mutate existing slot/child in place.
        if let Some(mut_node) = Arc::get_mut(node) {
            match (mut_node, entry) {
                (
                    BitmapNode::Leaf {
                        bitmap,
                        entries,
                        c_sum,
                        q_sum,
                    },
                    Some(new_e),
                ) => {
                    let exists = (*bitmap & bit) != 0;
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    if exists {
                        let dc = new_e.c_region - entries[pos].c_region;
                        let dq = new_e.q_region - entries[pos].q_region;
                        entries[pos] = new_e;
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 0);
                    } else {
                        let dc = new_e.c_region;
                        let dq = new_e.q_region;
                        let mut v = Vec::with_capacity(entries.len() + 1);
                        v.extend_from_slice(&entries[..pos]);
                        v.push(new_e);
                        v.extend_from_slice(&entries[pos..]);
                        *bitmap |= bit;
                        *entries = v.into_boxed_slice();
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 1);
                    }
                }
                (
                    BitmapNode::Leaf {
                        bitmap,
                        entries,
                        c_sum,
                        q_sum,
                    },
                    None,
                ) => {
                    if (*bitmap & bit) == 0 {
                        return (false, 0.0, 0.0, 0);
                    }
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    let dc = -entries[pos].c_region;
                    let dq = -entries[pos].q_region;
                    let new_bm = *bitmap & !bit;
                    if new_bm == 0 {
                        return (true, dc, dq, -1);
                    }
                    let mut v = Vec::with_capacity(entries.len() - 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.extend_from_slice(&entries[pos + 1..]);
                    *bitmap = new_bm;
                    *entries = v.into_boxed_slice();
                    *c_sum += dc;
                    *q_sum += dq;
                    return (false, dc, dq, -1);
                }
                (
                    BitmapNode::Internal {
                        bitmap,
                        children,
                        c_sum,
                        q_sum,
                    },
                    entry_opt,
                ) => {
                    let exists = (*bitmap & bit) != 0;
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    if exists {
                        let (became_empty, dc, dq, dcount) =
                            Self::set(&mut children[pos], chunk_id, entry_opt, shift - 6);
                        *c_sum += dc;
                        *q_sum += dq;
                        if became_empty {
                            let new_bm = *bitmap & !bit;
                            if new_bm == 0 {
                                return (true, dc, dq, dcount);
                            }
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            *bitmap = new_bm;
                            *children = v.into_boxed_slice();
                        }
                        return (false, dc, dq, dcount);
                    } else if let Some(new_e) = entry_opt {
                        let dc = new_e.c_region;
                        let dq = new_e.q_region;
                        let new_child = Self::singleton(chunk_id, new_e, shift - 6);
                        let mut v = Vec::with_capacity(children.len() + 1);
                        v.extend_from_slice(&children[..pos]);
                        v.push(new_child);
                        v.extend_from_slice(&children[pos..]);
                        *bitmap |= bit;
                        *children = v.into_boxed_slice();
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 1);
                    } else {
                        return (false, 0.0, 0.0, 0);
                    }
                }
            }
        }

        // Shared node: persistent path-copy creating a new Arc<BitmapNode>.
        let (new_node_opt, dc, dq, dcount) = match (node.as_ref(), entry) {
            (
                BitmapNode::Leaf {
                    bitmap,
                    entries,
                    c_sum,
                    q_sum,
                },
                Some(new_e),
            ) => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let dc = new_e.c_region - entries[pos].c_region;
                    let dq = new_e.q_region - entries[pos].q_region;
                    let mut v = entries.to_vec();
                    v[pos] = new_e;
                    (
                        Some(Arc::new(BitmapNode::Leaf {
                            bitmap: *bitmap,
                            entries: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        0,
                    )
                } else {
                    let dc = new_e.c_region;
                    let dq = new_e.q_region;
                    let mut v = Vec::with_capacity(entries.len() + 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.push(new_e);
                    v.extend_from_slice(&entries[pos..]);
                    (
                        Some(Arc::new(BitmapNode::Leaf {
                            bitmap: *bitmap | bit,
                            entries: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        1,
                    )
                }
            }
            (
                BitmapNode::Leaf {
                    bitmap,
                    entries,
                    c_sum,
                    q_sum,
                },
                None,
            ) => {
                if (bitmap & bit) == 0 {
                    return (false, 0.0, 0.0, 0);
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                let dc = -entries[pos].c_region;
                let dq = -entries[pos].q_region;
                let new_bm = *bitmap & !bit;
                if new_bm == 0 {
                    (None, dc, dq, -1)
                } else {
                    let mut v = Vec::with_capacity(entries.len() - 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.extend_from_slice(&entries[pos + 1..]);
                    (
                        Some(Arc::new(BitmapNode::Leaf {
                            bitmap: new_bm,
                            entries: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        -1,
                    )
                }
            }
            (
                BitmapNode::Internal {
                    bitmap,
                    children,
                    c_sum,
                    q_sum,
                },
                entry_opt,
            ) => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let mut child = Arc::clone(&children[pos]);
                    let (became_empty, dc, dq, dcount) =
                        Self::set(&mut child, chunk_id, entry_opt, shift - 6);
                    if became_empty {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            (None, dc, dq, dcount)
                        } else {
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            (
                                Some(Arc::new(BitmapNode::Internal {
                                    bitmap: new_bm,
                                    children: v.into_boxed_slice(),
                                    c_sum: *c_sum + dc,
                                    q_sum: *q_sum + dq,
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
                            Some(Arc::new(BitmapNode::Internal {
                                bitmap: *bitmap,
                                children: v.into_boxed_slice(),
                                c_sum: *c_sum + dc,
                                q_sum: *q_sum + dq,
                            })),
                            dc,
                            dq,
                            dcount,
                        )
                    }
                } else if let Some(new_e) = entry_opt {
                    let dc = new_e.c_region;
                    let dq = new_e.q_region;
                    let new_child = Self::singleton(chunk_id, new_e, shift - 6);
                    let mut v = Vec::with_capacity(children.len() + 1);
                    v.extend_from_slice(&children[..pos]);
                    v.push(new_child);
                    v.extend_from_slice(&children[pos..]);
                    (
                        Some(Arc::new(BitmapNode::Internal {
                            bitmap: *bitmap | bit,
                            children: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        1,
                    )
                } else {
                    return (false, 0.0, 0.0, 0);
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
    fn intersect_dot(
        a: &Arc<BitmapNode>,
        b: &Arc<BitmapNode>,
        base_chunks: &[Arc<ChunkNode>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                BitmapNode::Leaf {
                    bitmap: ba,
                    entries: ea,
                    ..
                },
                BitmapNode::Leaf {
                    bitmap: bb,
                    entries: eb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u64 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    let cid = (prefix | bit) as usize;
                    acc += entry_dot_cross(&ea[ia], &eb[ib], &base_chunks[cid]);
                }
                acc
            }
            (
                BitmapNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                BitmapNode::Internal {
                    bitmap: bb,
                    children: cb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                let child_shift = shift - 6;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u64 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::intersect_dot(
                        &ca[ia],
                        &cb[ib],
                        base_chunks,
                        child_shift,
                        prefix | (bit << shift),
                    );
                }
                acc
            }
            _ => unreachable!("BitmapTrie nodes at equal depth must have matching variant"),
        }
    }

    #[inline]
    fn intersect_l2(
        a: &Arc<BitmapNode>,
        b: &Arc<BitmapNode>,
        base_chunks: &[Arc<ChunkNode>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return -2.0 * a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                BitmapNode::Leaf {
                    bitmap: ba,
                    entries: ea,
                    ..
                },
                BitmapNode::Leaf {
                    bitmap: bb,
                    entries: eb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u64 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    let cid = (prefix | bit) as usize;
                    acc += entry_l2_cross(&ea[ia], &eb[ib], &base_chunks[cid]);
                }
                acc
            }
            (
                BitmapNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                BitmapNode::Internal {
                    bitmap: bb,
                    children: cb,
                    ..
                },
            ) => {
                let mut common = ba & bb;
                let mut acc = 0.0f64;
                let child_shift = shift - 6;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u64 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::intersect_l2(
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

    fn for_each<F: FnMut(u32, &OverrideEntry)>(&self, shift: u32, prefix: u32, f: &mut F) {
        match self {
            BitmapNode::Leaf {
                bitmap, entries, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    f(prefix | bit, &entries[idx]);
                    idx += 1;
                }
            }
            BitmapNode::Internal {
                bitmap, children, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    children[idx].for_each(shift - 6, prefix | (bit << shift), f);
                    idx += 1;
                }
            }
        }
    }

    fn collect_unique_bytes(
        node: &Arc<BitmapNode>,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen_dir.insert(ptr) {
            return 0;
        }
        let mut bytes = 16 + std::mem::size_of::<BitmapNode>();
        match node.as_ref() {
            BitmapNode::Leaf { entries, .. } => {
                bytes += entries.len() * std::mem::size_of::<OverrideEntry>();
                for e in entries.iter() {
                    bytes += ChunkNode::collect_unique_bytes(&e.chunk, seen_chunks, seen_bases);
                }
            }
            BitmapNode::Internal { children, .. } => {
                bytes += children.len() * std::mem::size_of::<Arc<BitmapNode>>();
                for c in children.iter() {
                    bytes += Self::collect_unique_bytes(c, seen_dir, seen_chunks, seen_bases);
                }
            }
        }
        bytes
    }
}

/// Design 1: 64-way compressed Bitmap-Indexed Persistent Algebraic Trie.
#[derive(Clone, Debug)]
pub struct BitmapTrieDir {
    root: Option<Arc<BitmapNode>>,
    root_shift: u32,
    count: usize,
}

impl BitmapTrieDir {
    fn compute_root_shift(num_chunks: usize) -> u32 {
        if num_chunks <= 64 {
            return 0;
        }
        let mut shift = 6u32;
        while (1usize << (shift + 6)) < num_chunks {
            shift += 6;
        }
        shift
    }
}

impl PersistentDirectory for BitmapTrieDir {
    fn empty(num_chunks: usize) -> Self {
        Self {
            root: None,
            root_shift: Self::compute_root_shift(num_chunks),
            count: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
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
    fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32) -> Option<&OverrideEntry> {
        self.root.as_ref()?.get(chunk_id, self.root_shift)
    }

    #[inline]
    fn set_entry(&mut self, chunk_id: u32, entry: Option<OverrideEntry>) {
        match (&mut self.root, entry) {
            (None, None) => {}
            (None, Some(e)) => {
                self.root = Some(BitmapNode::singleton(chunk_id, e, self.root_shift));
                self.count = 1;
            }
            (Some(root_arc), entry_opt) => {
                let (became_empty, _, _, dcount) =
                    BitmapNode::set(root_arc, chunk_id, entry_opt, self.root_shift);
                self.count = (self.count as isize + dcount) as usize;
                if became_empty {
                    self.root = None;
                    self.count = 0;
                }
            }
        }
    }

    #[inline]
    fn intersect_dot(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => BitmapNode::intersect_dot(a, b, base_chunks, self.root_shift, 0),
            _ => 0.0,
        }
    }

    #[inline]
    fn intersect_l2(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => BitmapNode::intersect_l2(a, b, base_chunks, self.root_shift, 0),
            _ => 0.0,
        }
    }

    fn for_each_entry<F: FnMut(u32, &OverrideEntry)>(&self, mut f: F) {
        if let Some(root) = &self.root {
            root.for_each(self.root_shift, 0, &mut f);
        }
    }

    fn collect_unique_bytes(
        &self,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        match &self.root {
            Some(r) => BitmapNode::collect_unique_bytes(r, seen_dir, seen_chunks, seen_bases),
            None => 0,
        }
    }
}

// ============================================================================
// Design 2: Radix16Dir (16-way Fixed-Slot Persistent Algebraic Radix Directory)
// ============================================================================

#[derive(Clone, Debug)]
enum RadixNode {
    Leaf {
        mask: u16,
        slots: Box<[Option<OverrideEntry>; 16]>,
        c_sum: f64,
        q_sum: f64,
    },
    Internal {
        mask: u16,
        children: Box<[Option<Arc<RadixNode>>; 16]>,
        c_sum: f64,
        q_sum: f64,
    },
}

impl RadixNode {
    #[inline]
    fn c_sum(&self) -> f64 {
        match self {
            RadixNode::Leaf { c_sum, .. } | RadixNode::Internal { c_sum, .. } => *c_sum,
        }
    }

    #[inline]
    fn q_sum(&self) -> f64 {
        match self {
            RadixNode::Leaf { q_sum, .. } | RadixNode::Internal { q_sum, .. } => *q_sum,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32, shift: u32) -> Option<&OverrideEntry> {
        let slot = ((chunk_id >> shift) & 15) as usize;
        match self {
            RadixNode::Leaf { slots, .. } => slots[slot].as_ref(),
            RadixNode::Internal { children, .. } => {
                children[slot].as_ref()?.get(chunk_id, shift - 4)
            }
        }
    }

    fn singleton(chunk_id: u32, entry: OverrideEntry, shift: u32) -> Arc<Self> {
        let slot = ((chunk_id >> shift) & 15) as usize;
        let bit = 1u16 << slot;
        let c = entry.c_region;
        let q = entry.q_region;
        if shift == 0 {
            let mut slots: Box<[Option<OverrideEntry>; 16]> = Box::new(std::array::from_fn(|_| None));
            slots[slot] = Some(entry);
            Arc::new(RadixNode::Leaf {
                mask: bit,
                slots,
                c_sum: c,
                q_sum: q,
            })
        } else {
            let mut children: Box<[Option<Arc<RadixNode>>; 16]> =
                Box::new(std::array::from_fn(|_| None));
            children[slot] = Some(Self::singleton(chunk_id, entry, shift - 4));
            Arc::new(RadixNode::Internal {
                mask: bit,
                children,
                c_sum: c,
                q_sum: q,
            })
        }
    }

    fn set(
        node: &mut Arc<Self>,
        chunk_id: u32,
        entry: Option<OverrideEntry>,
        shift: u32,
    ) -> (bool, f64, f64, isize) {
        let slot = ((chunk_id >> shift) & 15) as usize;
        let bit = 1u16 << slot;

        match Arc::make_mut(node) {
            RadixNode::Leaf {
                mask,
                slots,
                c_sum,
                q_sum,
            } => {
                let (old_c, old_q, existed) = match &slots[slot] {
                    Some(e) => (e.c_region, e.q_region, true),
                    None => (0.0, 0.0, false),
                };
                match entry {
                    Some(new_e) => {
                        let dc = new_e.c_region - old_c;
                        let dq = new_e.q_region - old_q;
                        slots[slot] = Some(new_e);
                        *mask |= bit;
                        *c_sum += dc;
                        *q_sum += dq;
                        (false, dc, dq, if existed { 0 } else { 1 })
                    }
                    None => {
                        if !existed {
                            return (false, 0.0, 0.0, 0);
                        }
                        slots[slot] = None;
                        *mask &= !bit;
                        *c_sum -= old_c;
                        *q_sum -= old_q;
                        (*mask == 0, -old_c, -old_q, -1)
                    }
                }
            }
            RadixNode::Internal {
                mask,
                children,
                c_sum,
                q_sum,
            } => {
                if let Some(child) = &mut children[slot] {
                    let (became_empty, dc, dq, dcount) = Self::set(child, chunk_id, entry, shift - 4);
                    *c_sum += dc;
                    *q_sum += dq;
                    if became_empty {
                        children[slot] = None;
                        *mask &= !bit;
                    }
                    (*mask == 0, dc, dq, dcount)
                } else if let Some(new_e) = entry {
                    let dc = new_e.c_region;
                    let dq = new_e.q_region;
                    children[slot] = Some(Self::singleton(chunk_id, new_e, shift - 4));
                    *mask |= bit;
                    *c_sum += dc;
                    *q_sum += dq;
                    (false, dc, dq, 1)
                } else {
                    (false, 0.0, 0.0, 0)
                }
            }
        }
    }

    #[inline]
    fn intersect_dot(
        a: &Arc<RadixNode>,
        b: &Arc<RadixNode>,
        base_chunks: &[Arc<ChunkNode>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                RadixNode::Leaf {
                    mask: ma,
                    slots: sa,
                    ..
                },
                RadixNode::Leaf {
                    mask: mb,
                    slots: sb,
                    ..
                },
            ) => {
                let mut common = ma & mb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let s = bit as usize;
                    let cid = (prefix | bit) as usize;
                    acc += entry_dot_cross(
                        sa[s].as_ref().unwrap(),
                        sb[s].as_ref().unwrap(),
                        &base_chunks[cid],
                    );
                }
                acc
            }
            (
                RadixNode::Internal {
                    mask: ma,
                    children: ca,
                    ..
                },
                RadixNode::Internal {
                    mask: mb,
                    children: cb,
                    ..
                },
            ) => {
                let mut common = ma & mb;
                let mut acc = 0.0f64;
                let child_shift = shift - 4;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let s = bit as usize;
                    acc += Self::intersect_dot(
                        ca[s].as_ref().unwrap(),
                        cb[s].as_ref().unwrap(),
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

    #[inline]
    fn intersect_l2(
        a: &Arc<RadixNode>,
        b: &Arc<RadixNode>,
        base_chunks: &[Arc<ChunkNode>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return -2.0 * a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                RadixNode::Leaf {
                    mask: ma,
                    slots: sa,
                    ..
                },
                RadixNode::Leaf {
                    mask: mb,
                    slots: sb,
                    ..
                },
            ) => {
                let mut common = ma & mb;
                let mut acc = 0.0f64;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let s = bit as usize;
                    let cid = (prefix | bit) as usize;
                    acc += entry_l2_cross(
                        sa[s].as_ref().unwrap(),
                        sb[s].as_ref().unwrap(),
                        &base_chunks[cid],
                    );
                }
                acc
            }
            (
                RadixNode::Internal {
                    mask: ma,
                    children: ca,
                    ..
                },
                RadixNode::Internal {
                    mask: mb,
                    children: cb,
                    ..
                },
            ) => {
                let mut common = ma & mb;
                let mut acc = 0.0f64;
                let child_shift = shift - 4;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let s = bit as usize;
                    acc += Self::intersect_l2(
                        ca[s].as_ref().unwrap(),
                        cb[s].as_ref().unwrap(),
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

    fn for_each<F: FnMut(u32, &OverrideEntry)>(&self, shift: u32, prefix: u32, f: &mut F) {
        match self {
            RadixNode::Leaf { mask, slots, .. } => {
                let mut m = *mask;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    f(prefix | bit, slots[bit as usize].as_ref().unwrap());
                }
            }
            RadixNode::Internal { mask, children, .. } => {
                let mut m = *mask;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    children[bit as usize]
                        .as_ref()
                        .unwrap()
                        .for_each(shift - 4, prefix | (bit << shift), f);
                }
            }
        }
    }

    fn collect_unique_bytes(
        node: &Arc<RadixNode>,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen_dir.insert(ptr) {
            return 0;
        }
        let mut bytes = 16 + std::mem::size_of::<RadixNode>();
        match node.as_ref() {
            RadixNode::Leaf { slots, .. } => {
                bytes += 16 * std::mem::size_of::<Option<OverrideEntry>>();
                for slot in slots.iter().flatten() {
                    bytes += ChunkNode::collect_unique_bytes(&slot.chunk, seen_chunks, seen_bases);
                }
            }
            RadixNode::Internal { children, .. } => {
                bytes += 16 * std::mem::size_of::<Option<Arc<RadixNode>>>();
                for child in children.iter().flatten() {
                    bytes += Self::collect_unique_bytes(child, seen_dir, seen_chunks, seen_bases);
                }
            }
        }
        bytes
    }
}

/// Design 2: 16-way Fixed-Slot Persistent Algebraic Radix Directory.
#[derive(Clone, Debug)]
pub struct Radix16Dir {
    root: Option<Arc<RadixNode>>,
    root_shift: u32,
    count: usize,
}

impl Radix16Dir {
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
}

impl PersistentDirectory for Radix16Dir {
    fn empty(num_chunks: usize) -> Self {
        Self {
            root: None,
            root_shift: Self::compute_root_shift(num_chunks),
            count: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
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
    fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32) -> Option<&OverrideEntry> {
        self.root.as_ref()?.get(chunk_id, self.root_shift)
    }

    #[inline]
    fn set_entry(&mut self, chunk_id: u32, entry: Option<OverrideEntry>) {
        match (&mut self.root, entry) {
            (None, None) => {}
            (None, Some(e)) => {
                self.root = Some(RadixNode::singleton(chunk_id, e, self.root_shift));
                self.count = 1;
            }
            (Some(root_arc), entry_opt) => {
                let (became_empty, _, _, dcount) =
                    RadixNode::set(root_arc, chunk_id, entry_opt, self.root_shift);
                self.count = (self.count as isize + dcount) as usize;
                if became_empty {
                    self.root = None;
                    self.count = 0;
                }
            }
        }
    }

    #[inline]
    fn intersect_dot(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => RadixNode::intersect_dot(a, b, base_chunks, self.root_shift, 0),
            _ => 0.0,
        }
    }

    #[inline]
    fn intersect_l2(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => RadixNode::intersect_l2(a, b, base_chunks, self.root_shift, 0),
            _ => 0.0,
        }
    }

    fn for_each_entry<F: FnMut(u32, &OverrideEntry)>(&self, mut f: F) {
        if let Some(root) = &self.root {
            root.for_each(self.root_shift, 0, &mut f);
        }
    }

    fn collect_unique_bytes(
        &self,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        match &self.root {
            Some(r) => RadixNode::collect_unique_bytes(r, seen_dir, seen_chunks, seen_bases),
            None => 0,
        }
    }
}

// ============================================================================
// Design 3: HybridInlineDir (Inline Sorted Small Layer <= 8 -> 64-way BitmapTrie)
// ============================================================================

const INLINE_THRESHOLD: usize = 8;

#[derive(Clone, Debug)]
struct InlineLayer {
    keys: Box<[u32]>,
    entries: Box<[OverrideEntry]>,
    c_sum: f64,
    q_sum: f64,
}

#[derive(Clone, Debug)]
enum HybridRepr {
    Empty,
    Inline(Arc<InlineLayer>),
    Trie(BitmapTrieDir),
}

/// Design 3: Hybrid Inline (<= 8 modified chunks) promoting seamlessly to 64-way `BitmapTrieDir`.
#[derive(Clone, Debug)]
pub struct HybridInlineDir {
    repr: HybridRepr,
    num_chunks: usize,
}

impl PersistentDirectory for HybridInlineDir {
    fn empty(num_chunks: usize) -> Self {
        Self {
            repr: HybridRepr::Empty,
            num_chunks,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match &self.repr {
            HybridRepr::Empty => 0,
            HybridRepr::Inline(l) => l.keys.len(),
            HybridRepr::Trie(t) => t.len(),
        }
    }

    #[inline]
    fn c_total(&self) -> f64 {
        match &self.repr {
            HybridRepr::Empty => 0.0,
            HybridRepr::Inline(l) => l.c_sum,
            HybridRepr::Trie(t) => t.c_total(),
        }
    }

    #[inline]
    fn q_total(&self) -> f64 {
        match &self.repr {
            HybridRepr::Empty => 0.0,
            HybridRepr::Inline(l) => l.q_sum,
            HybridRepr::Trie(t) => t.q_total(),
        }
    }

    #[inline]
    fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.repr, &other.repr) {
            (HybridRepr::Empty, HybridRepr::Empty) => true,
            (HybridRepr::Inline(a), HybridRepr::Inline(b)) => Arc::ptr_eq(a, b),
            (HybridRepr::Trie(a), HybridRepr::Trie(b)) => a.ptr_eq(b),
            _ => false,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32) -> Option<&OverrideEntry> {
        match &self.repr {
            HybridRepr::Empty => None,
            HybridRepr::Inline(l) => {
                // Linear scan over <= 8 u32 keys (single 32-byte cache line!)
                for (i, &k) in l.keys.iter().enumerate() {
                    if k == chunk_id {
                        return Some(&l.entries[i]);
                    }
                    if k > chunk_id {
                        break;
                    }
                }
                None
            }
            HybridRepr::Trie(t) => t.get(chunk_id),
        }
    }

    #[inline]
    fn set_entry(&mut self, chunk_id: u32, entry: Option<OverrideEntry>) {
        match (&mut self.repr, entry) {
            (HybridRepr::Empty, None) => {}
            (HybridRepr::Empty, Some(e)) => {
                let c = e.c_region;
                let q = e.q_region;
                self.repr = HybridRepr::Inline(Arc::new(InlineLayer {
                    keys: Box::new([chunk_id]),
                    entries: Box::new([e]),
                    c_sum: c,
                    q_sum: q,
                }));
            }
            (HybridRepr::Trie(t), entry_opt) => {
                t.set_entry(chunk_id, entry_opt);
                if t.is_empty() {
                    self.repr = HybridRepr::Empty;
                }
            }
            (HybridRepr::Inline(arc_l), Some(new_e)) => {
                match arc_l.keys.binary_search(&chunk_id) {
                    Ok(pos) => {
                        let dc = new_e.c_region - arc_l.entries[pos].c_region;
                        let dq = new_e.q_region - arc_l.entries[pos].q_region;
                        if let Some(l) = Arc::get_mut(arc_l) {
                            l.entries[pos] = new_e;
                            l.c_sum += dc;
                            l.q_sum += dq;
                        } else {
                            let mut entries = arc_l.entries.to_vec();
                            entries[pos] = new_e;
                            *arc_l = Arc::new(InlineLayer {
                                keys: arc_l.keys.clone(),
                                entries: entries.into_boxed_slice(),
                                c_sum: arc_l.c_sum + dc,
                                q_sum: arc_l.q_sum + dq,
                            });
                        }
                    }
                    Err(pos) => {
                        if arc_l.keys.len() < INLINE_THRESHOLD {
                            let dc = new_e.c_region;
                            let dq = new_e.q_region;
                            let mut keys = Vec::with_capacity(arc_l.keys.len() + 1);
                            keys.extend_from_slice(&arc_l.keys[..pos]);
                            keys.push(chunk_id);
                            keys.extend_from_slice(&arc_l.keys[pos..]);

                            let mut entries = Vec::with_capacity(arc_l.entries.len() + 1);
                            entries.extend_from_slice(&arc_l.entries[..pos]);
                            entries.push(new_e);
                            entries.extend_from_slice(&arc_l.entries[pos..]);

                            *arc_l = Arc::new(InlineLayer {
                                keys: keys.into_boxed_slice(),
                                entries: entries.into_boxed_slice(),
                                c_sum: arc_l.c_sum + dc,
                                q_sum: arc_l.q_sum + dq,
                            });
                        } else {
                            // Promote to 64-way BitmapTrieDir!
                            let mut trie = BitmapTrieDir::empty(self.num_chunks);
                            for (&k, e) in arc_l.keys.iter().zip(arc_l.entries.iter()) {
                                trie.set_entry(k, Some(e.clone()));
                            }
                            trie.set_entry(chunk_id, Some(new_e));
                            self.repr = HybridRepr::Trie(trie);
                        }
                    }
                }
            }
            (HybridRepr::Inline(arc_l), None) => {
                if let Ok(pos) = arc_l.keys.binary_search(&chunk_id) {
                    if arc_l.keys.len() == 1 {
                        self.repr = HybridRepr::Empty;
                    } else {
                        let dc = -arc_l.entries[pos].c_region;
                        let dq = -arc_l.entries[pos].q_region;
                        let mut keys = Vec::with_capacity(arc_l.keys.len() - 1);
                        keys.extend_from_slice(&arc_l.keys[..pos]);
                        keys.extend_from_slice(&arc_l.keys[pos + 1..]);

                        let mut entries = Vec::with_capacity(arc_l.entries.len() - 1);
                        entries.extend_from_slice(&arc_l.entries[..pos]);
                        entries.extend_from_slice(&arc_l.entries[pos + 1..]);

                        *arc_l = Arc::new(InlineLayer {
                            keys: keys.into_boxed_slice(),
                            entries: entries.into_boxed_slice(),
                            c_sum: arc_l.c_sum + dc,
                            q_sum: arc_l.q_sum + dq,
                        });
                    }
                }
            }
        }
    }

    #[inline]
    fn intersect_dot(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.repr, &other.repr) {
            (HybridRepr::Empty, _) | (_, HybridRepr::Empty) => 0.0,
            (HybridRepr::Inline(a), HybridRepr::Inline(b)) => {
                if Arc::ptr_eq(a, b) {
                    return a.q_sum;
                }
                let mut i = 0;
                let mut j = 0;
                let mut acc = 0.0f64;
                while i < a.keys.len() && j < b.keys.len() {
                    let ka = a.keys[i];
                    let kb = b.keys[j];
                    if ka == kb {
                        acc += entry_dot_cross(
                            &a.entries[i],
                            &b.entries[j],
                            &base_chunks[ka as usize],
                        );
                        i += 1;
                        j += 1;
                    } else if ka < kb {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                acc
            }
            (HybridRepr::Inline(small), HybridRepr::Trie(trie))
            | (HybridRepr::Trie(trie), HybridRepr::Inline(small)) => {
                let mut acc = 0.0f64;
                for (&cid, ea) in small.keys.iter().zip(small.entries.iter()) {
                    if let Some(eb) = trie.get(cid) {
                        acc += entry_dot_cross(ea, eb, &base_chunks[cid as usize]);
                    }
                }
                acc
            }
            (HybridRepr::Trie(a), HybridRepr::Trie(b)) => a.intersect_dot(b, base_chunks),
        }
    }

    #[inline]
    fn intersect_l2(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.repr, &other.repr) {
            (HybridRepr::Empty, _) | (_, HybridRepr::Empty) => 0.0,
            (HybridRepr::Inline(a), HybridRepr::Inline(b)) => {
                if Arc::ptr_eq(a, b) {
                    return -2.0 * a.q_sum;
                }
                let mut i = 0;
                let mut j = 0;
                let mut acc = 0.0f64;
                while i < a.keys.len() && j < b.keys.len() {
                    let ka = a.keys[i];
                    let kb = b.keys[j];
                    if ka == kb {
                        acc += entry_l2_cross(
                            &a.entries[i],
                            &b.entries[j],
                            &base_chunks[ka as usize],
                        );
                        i += 1;
                        j += 1;
                    } else if ka < kb {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                acc
            }
            (HybridRepr::Inline(small), HybridRepr::Trie(trie))
            | (HybridRepr::Trie(trie), HybridRepr::Inline(small)) => {
                let mut acc = 0.0f64;
                for (&cid, ea) in small.keys.iter().zip(small.entries.iter()) {
                    if let Some(eb) = trie.get(cid) {
                        acc += entry_l2_cross(ea, eb, &base_chunks[cid as usize]);
                    }
                }
                acc
            }
            (HybridRepr::Trie(a), HybridRepr::Trie(b)) => a.intersect_l2(b, base_chunks),
        }
    }

    fn for_each_entry<F: FnMut(u32, &OverrideEntry)>(&self, mut f: F) {
        match &self.repr {
            HybridRepr::Empty => {}
            HybridRepr::Inline(l) => {
                for (&k, e) in l.keys.iter().zip(l.entries.iter()) {
                    f(k, e);
                }
            }
            HybridRepr::Trie(t) => t.for_each_entry(f),
        }
    }

    fn collect_unique_bytes(
        &self,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        match &self.repr {
            HybridRepr::Empty => 0,
            HybridRepr::Inline(l) => {
                let ptr = Arc::as_ptr(l) as usize;
                if !seen_dir.insert(ptr) {
                    return 0;
                }
                let mut bytes = 16
                    + std::mem::size_of::<InlineLayer>()
                    + l.keys.len() * std::mem::size_of::<u32>()
                    + l.entries.len() * std::mem::size_of::<OverrideEntry>();
                for e in l.entries.iter() {
                    bytes += ChunkNode::collect_unique_bytes(&e.chunk, seen_chunks, seen_bases);
                }
                bytes
            }
            HybridRepr::Trie(t) => t.collect_unique_bytes(seen_dir, seen_chunks, seen_bases),
        }
    }
}

// ============================================================================
// Design 4: BitmapTrie16Dir (16-way Compressed u16 Bitmap-Indexed Algebraic Trie)
// Combines compact sparse leaves (24 B min) with small CoW leaf copies (384 B max)!
// ============================================================================

#[derive(Clone, Debug)]
enum Bitmap16Node {
    Leaf {
        bitmap: u16,
        entries: Box<[OverrideEntry]>,
        c_sum: f64,
        q_sum: f64,
    },
    Internal {
        bitmap: u16,
        children: Box<[Arc<Bitmap16Node>]>,
        c_sum: f64,
        q_sum: f64,
    },
}

impl Bitmap16Node {
    #[inline]
    fn c_sum(&self) -> f64 {
        match self {
            Bitmap16Node::Leaf { c_sum, .. } | Bitmap16Node::Internal { c_sum, .. } => *c_sum,
        }
    }

    #[inline]
    fn q_sum(&self) -> f64 {
        match self {
            Bitmap16Node::Leaf { q_sum, .. } | Bitmap16Node::Internal { q_sum, .. } => *q_sum,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32, shift: u32) -> Option<&OverrideEntry> {
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;
        match self {
            Bitmap16Node::Leaf {
                bitmap, entries, ..
            } => {
                if (bitmap & bit) == 0 {
                    return None;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                Some(&entries[pos])
            }
            Bitmap16Node::Internal {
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

    fn singleton(chunk_id: u32, entry: OverrideEntry, shift: u32) -> Arc<Self> {
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;
        let c = entry.c_region;
        let q = entry.q_region;
        if shift == 0 {
            Arc::new(Bitmap16Node::Leaf {
                bitmap: bit,
                entries: Box::new([entry]),
                c_sum: c,
                q_sum: q,
            })
        } else {
            let child = Self::singleton(chunk_id, entry, shift - 4);
            Arc::new(Bitmap16Node::Internal {
                bitmap: bit,
                children: Box::new([child]),
                c_sum: c,
                q_sum: q,
            })
        }
    }

    /// Single-pass in-place update when every node on the path is uniquely owned.
    /// Returns `Some((became_empty, dc, dq, dcount))` if handled, `None` if shared or missing.
    fn try_update_unique<F>(
        node: &mut Arc<Self>,
        chunk_id: u32,
        shift: u32,
        f: F,
    ) -> Option<(bool, f64, f64, isize)>
    where
        F: FnOnce(&mut OverrideEntry) -> (bool, f64, f64),
    {
        let mut_node = Arc::get_mut(node)?;
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;
        match mut_node {
            Bitmap16Node::Leaf {
                bitmap,
                entries,
                c_sum,
                q_sum,
            } => {
                if (*bitmap & bit) == 0 {
                    return None;
                }
                let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                let (remove, dc, dq) = f(&mut entries[pos]);
                *c_sum += dc;
                *q_sum += dq;
                if remove {
                    let new_bm = *bitmap & !bit;
                    if new_bm == 0 {
                        return Some((true, dc, dq, -1));
                    }
                    let mut v = Vec::with_capacity(entries.len() - 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.extend_from_slice(&entries[pos + 1..]);
                    *bitmap = new_bm;
                    *entries = v.into_boxed_slice();
                    Some((false, dc, dq, -1))
                } else {
                    Some((false, dc, dq, 0))
                }
            }
            Bitmap16Node::Internal {
                bitmap,
                children,
                c_sum,
                q_sum,
            } => {
                if (*bitmap & bit) == 0 {
                    return None;
                }
                let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                let (became_empty, dc, dq, dcount) =
                    Self::try_update_unique(&mut children[pos], chunk_id, shift - 4, f)?;
                *c_sum += dc;
                *q_sum += dq;
                if became_empty {
                    let new_bm = *bitmap & !bit;
                    if new_bm == 0 {
                        return Some((true, dc, dq, dcount));
                    }
                    let mut v = Vec::with_capacity(children.len() - 1);
                    v.extend_from_slice(&children[..pos]);
                    v.extend_from_slice(&children[pos + 1..]);
                    *bitmap = new_bm;
                    *children = v.into_boxed_slice();
                }
                Some((false, dc, dq, dcount))
            }
        }
    }

    fn set(
        node: &mut Arc<Self>,
        chunk_id: u32,
        entry: Option<OverrideEntry>,
        shift: u32,
    ) -> (bool, f64, f64, isize) {
        let slot = (chunk_id >> shift) & 15;
        let bit = 1u16 << slot;

        if let Some(mut_node) = Arc::get_mut(node) {
            match (mut_node, entry) {
                (
                    Bitmap16Node::Leaf {
                        bitmap,
                        entries,
                        c_sum,
                        q_sum,
                    },
                    Some(new_e),
                ) => {
                    let exists = (*bitmap & bit) != 0;
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    if exists {
                        let dc = new_e.c_region - entries[pos].c_region;
                        let dq = new_e.q_region - entries[pos].q_region;
                        entries[pos] = new_e;
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 0);
                    } else {
                        let dc = new_e.c_region;
                        let dq = new_e.q_region;
                        let mut v = Vec::with_capacity(entries.len() + 1);
                        v.extend_from_slice(&entries[..pos]);
                        v.push(new_e);
                        v.extend_from_slice(&entries[pos..]);
                        *bitmap |= bit;
                        *entries = v.into_boxed_slice();
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 1);
                    }
                }
                (
                    Bitmap16Node::Leaf {
                        bitmap,
                        entries,
                        c_sum,
                        q_sum,
                    },
                    None,
                ) => {
                    if (*bitmap & bit) == 0 {
                        return (false, 0.0, 0.0, 0);
                    }
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    let dc = -entries[pos].c_region;
                    let dq = -entries[pos].q_region;
                    let new_bm = *bitmap & !bit;
                    if new_bm == 0 {
                        return (true, dc, dq, -1);
                    }
                    let mut v = Vec::with_capacity(entries.len() - 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.extend_from_slice(&entries[pos + 1..]);
                    *bitmap = new_bm;
                    *entries = v.into_boxed_slice();
                    *c_sum += dc;
                    *q_sum += dq;
                    return (false, dc, dq, -1);
                }
                (
                    Bitmap16Node::Internal {
                        bitmap,
                        children,
                        c_sum,
                        q_sum,
                    },
                    entry_opt,
                ) => {
                    let exists = (*bitmap & bit) != 0;
                    let pos = (*bitmap & (bit - 1)).count_ones() as usize;
                    if exists {
                        let (became_empty, dc, dq, dcount) =
                            Self::set(&mut children[pos], chunk_id, entry_opt, shift - 4);
                        *c_sum += dc;
                        *q_sum += dq;
                        if became_empty {
                            let new_bm = *bitmap & !bit;
                            if new_bm == 0 {
                                return (true, dc, dq, dcount);
                            }
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            *bitmap = new_bm;
                            *children = v.into_boxed_slice();
                        }
                        return (false, dc, dq, dcount);
                    } else if let Some(new_e) = entry_opt {
                        let dc = new_e.c_region;
                        let dq = new_e.q_region;
                        let new_child = Self::singleton(chunk_id, new_e, shift - 4);
                        let mut v = Vec::with_capacity(children.len() + 1);
                        v.extend_from_slice(&children[..pos]);
                        v.push(new_child);
                        v.extend_from_slice(&children[pos..]);
                        *bitmap |= bit;
                        *children = v.into_boxed_slice();
                        *c_sum += dc;
                        *q_sum += dq;
                        return (false, dc, dq, 1);
                    } else {
                        return (false, 0.0, 0.0, 0);
                    }
                }
            }
        }

        let (new_node_opt, dc, dq, dcount) = match (node.as_ref(), entry) {
            (
                Bitmap16Node::Leaf {
                    bitmap,
                    entries,
                    c_sum,
                    q_sum,
                },
                Some(new_e),
            ) => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let dc = new_e.c_region - entries[pos].c_region;
                    let dq = new_e.q_region - entries[pos].q_region;
                    let mut v = entries.to_vec();
                    v[pos] = new_e;
                    (
                        Some(Arc::new(Bitmap16Node::Leaf {
                            bitmap: *bitmap,
                            entries: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        0,
                    )
                } else {
                    let dc = new_e.c_region;
                    let dq = new_e.q_region;
                    let mut v = Vec::with_capacity(entries.len() + 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.push(new_e);
                    v.extend_from_slice(&entries[pos..]);
                    (
                        Some(Arc::new(Bitmap16Node::Leaf {
                            bitmap: *bitmap | bit,
                            entries: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        1,
                    )
                }
            }
            (
                Bitmap16Node::Leaf {
                    bitmap,
                    entries,
                    c_sum,
                    q_sum,
                },
                None,
            ) => {
                if (bitmap & bit) == 0 {
                    return (false, 0.0, 0.0, 0);
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                let dc = -entries[pos].c_region;
                let dq = -entries[pos].q_region;
                let new_bm = *bitmap & !bit;
                if new_bm == 0 {
                    (None, dc, dq, -1)
                } else {
                    let mut v = Vec::with_capacity(entries.len() - 1);
                    v.extend_from_slice(&entries[..pos]);
                    v.extend_from_slice(&entries[pos + 1..]);
                    (
                        Some(Arc::new(Bitmap16Node::Leaf {
                            bitmap: new_bm,
                            entries: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        -1,
                    )
                }
            }
            (
                Bitmap16Node::Internal {
                    bitmap,
                    children,
                    c_sum,
                    q_sum,
                },
                entry_opt,
            ) => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let mut child = Arc::clone(&children[pos]);
                    let (became_empty, dc, dq, dcount) =
                        Self::set(&mut child, chunk_id, entry_opt, shift - 4);
                    if became_empty {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            (None, dc, dq, dcount)
                        } else {
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            (
                                Some(Arc::new(Bitmap16Node::Internal {
                                    bitmap: new_bm,
                                    children: v.into_boxed_slice(),
                                    c_sum: *c_sum + dc,
                                    q_sum: *q_sum + dq,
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
                            Some(Arc::new(Bitmap16Node::Internal {
                                bitmap: *bitmap,
                                children: v.into_boxed_slice(),
                                c_sum: *c_sum + dc,
                                q_sum: *q_sum + dq,
                            })),
                            dc,
                            dq,
                            dcount,
                        )
                    }
                } else if let Some(new_e) = entry_opt {
                    let dc = new_e.c_region;
                    let dq = new_e.q_region;
                    let new_child = Self::singleton(chunk_id, new_e, shift - 4);
                    let mut v = Vec::with_capacity(children.len() + 1);
                    v.extend_from_slice(&children[..pos]);
                    v.push(new_child);
                    v.extend_from_slice(&children[pos..]);
                    (
                        Some(Arc::new(Bitmap16Node::Internal {
                            bitmap: *bitmap | bit,
                            children: v.into_boxed_slice(),
                            c_sum: *c_sum + dc,
                            q_sum: *q_sum + dq,
                        })),
                        dc,
                        dq,
                        1,
                    )
                } else {
                    return (false, 0.0, 0.0, 0);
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
    fn intersect_dot(
        a: &Arc<Bitmap16Node>,
        b: &Arc<Bitmap16Node>,
        base_chunks: &[Arc<ChunkNode>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                Bitmap16Node::Leaf {
                    bitmap: ba,
                    entries: ea,
                    ..
                },
                Bitmap16Node::Leaf {
                    bitmap: bb,
                    entries: eb,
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
                    acc += entry_dot_cross(&ea[ia], &eb[ib], &base_chunks[cid]);
                }
                acc
            }
            (
                Bitmap16Node::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                Bitmap16Node::Internal {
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
                    acc += Self::intersect_dot(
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

    #[inline]
    fn intersect_l2(
        a: &Arc<Bitmap16Node>,
        b: &Arc<Bitmap16Node>,
        base_chunks: &[Arc<ChunkNode>],
        shift: u32,
        prefix: u32,
    ) -> f64 {
        if Arc::ptr_eq(a, b) {
            return -2.0 * a.q_sum();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                Bitmap16Node::Leaf {
                    bitmap: ba,
                    entries: ea,
                    ..
                },
                Bitmap16Node::Leaf {
                    bitmap: bb,
                    entries: eb,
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
                    acc += entry_l2_cross(&ea[ia], &eb[ib], &base_chunks[cid]);
                }
                acc
            }
            (
                Bitmap16Node::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                Bitmap16Node::Internal {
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
                    acc += Self::intersect_l2(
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

    fn for_each<F: FnMut(u32, &OverrideEntry)>(&self, shift: u32, prefix: u32, f: &mut F) {
        match self {
            Bitmap16Node::Leaf {
                bitmap, entries, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    f(prefix | bit, &entries[idx]);
                    idx += 1;
                }
            }
            Bitmap16Node::Internal {
                bitmap, children, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    children[idx].for_each(shift - 4, prefix | (bit << shift), f);
                    idx += 1;
                }
            }
        }
    }

    fn collect_unique_bytes(
        node: &Arc<Bitmap16Node>,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen_dir.insert(ptr) {
            return 0;
        }
        let mut bytes = 16 + std::mem::size_of::<Bitmap16Node>();
        match node.as_ref() {
            Bitmap16Node::Leaf { entries, .. } => {
                bytes += entries.len() * std::mem::size_of::<OverrideEntry>();
                for e in entries.iter() {
                    bytes += ChunkNode::collect_unique_bytes(&e.chunk, seen_chunks, seen_bases);
                }
            }
            Bitmap16Node::Internal { children, .. } => {
                bytes += children.len() * std::mem::size_of::<Arc<Bitmap16Node>>();
                for c in children.iter() {
                    bytes += Self::collect_unique_bytes(c, seen_dir, seen_chunks, seen_bases);
                }
            }
        }
        bytes
    }
}

/// Design 4: 16-way compressed `u16` Bitmap-Indexed Persistent Algebraic Trie.
#[derive(Clone, Debug)]
pub struct BitmapTrie16Dir {
    root: Option<Arc<Bitmap16Node>>,
    root_shift: u32,
    count: usize,
}

impl BitmapTrie16Dir {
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
}

impl PersistentDirectory for BitmapTrie16Dir {
    fn empty(num_chunks: usize) -> Self {
        Self {
            root: None,
            root_shift: Self::compute_root_shift(num_chunks),
            count: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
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
    fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[inline]
    fn get(&self, chunk_id: u32) -> Option<&OverrideEntry> {
        self.root.as_ref()?.get(chunk_id, self.root_shift)
    }

    #[inline]
    fn try_update_unique<F>(&mut self, chunk_id: u32, f: F) -> bool
    where
        F: FnOnce(&mut OverrideEntry) -> (bool, f64, f64),
    {
        let Some(root_arc) = &mut self.root else {
            return false;
        };
        if let Some((became_empty, _, _, dcount)) =
            Bitmap16Node::try_update_unique(root_arc, chunk_id, self.root_shift, f)
        {
            self.count = (self.count as isize + dcount) as usize;
            if became_empty {
                self.root = None;
                self.count = 0;
            }
            true
        } else {
            false
        }
    }

    #[inline]
    fn set_entry(&mut self, chunk_id: u32, entry: Option<OverrideEntry>) {
        match (&mut self.root, entry) {
            (None, None) => {}
            (None, Some(e)) => {
                self.root = Some(Bitmap16Node::singleton(chunk_id, e, self.root_shift));
                self.count = 1;
            }
            (Some(root_arc), entry_opt) => {
                let (became_empty, _, _, dcount) =
                    Bitmap16Node::set(root_arc, chunk_id, entry_opt, self.root_shift);
                self.count = (self.count as isize + dcount) as usize;
                if became_empty {
                    self.root = None;
                    self.count = 0;
                }
            }
        }
    }

    #[inline]
    fn intersect_dot(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => Bitmap16Node::intersect_dot(a, b, base_chunks, self.root_shift, 0),
            _ => 0.0,
        }
    }

    #[inline]
    fn intersect_l2(&self, other: &Self, base_chunks: &[Arc<ChunkNode>]) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => Bitmap16Node::intersect_l2(a, b, base_chunks, self.root_shift, 0),
            _ => 0.0,
        }
    }

    fn for_each_entry<F: FnMut(u32, &OverrideEntry)>(&self, mut f: F) {
        if let Some(root) = &self.root {
            root.for_each(self.root_shift, 0, &mut f);
        }
    }

    fn collect_unique_bytes(
        &self,
        seen_dir: &mut HashSet<usize>,
        seen_chunks: &mut HashSet<usize>,
        seen_bases: &mut HashSet<usize>,
    ) -> usize {
        match &self.root {
            Some(r) => Bitmap16Node::collect_unique_bytes(r, seen_dir, seen_chunks, seen_bases),
            None => 0,
        }
    }
}

// ============================================================================
// Generic FractalPad<D> combining BaseDirectory + PersistentAlgebraicDirectory
// ============================================================================

#[derive(Debug)]
struct BaseDirectory {
    chunks: Box<[Arc<ChunkNode>]>,
    norm_sq: f64,
    dim: usize,
    chunk_bits: u32,
    chunk_mask: usize,
}

#[derive(Clone, Debug)]
pub struct FractalPad<D: PersistentDirectory> {
    base_dir: Arc<BaseDirectory>,
    dir: D,
    config: FractalConfig,
}

pub type FractalPadBitmap = FractalPad<BitmapTrieDir>;
pub type FractalPadBitmap16 = FractalPad<BitmapTrie16Dir>;
pub type FractalPadRadix16 = FractalPad<Radix16Dir>;
pub type FractalPadHybrid = FractalPad<HybridInlineDir>;

impl<D: PersistentDirectory> FractalPad<D> {
    pub fn from_slice_with_config(data: &[f32], config: FractalConfig) -> Self {
        assert!(
            config.chunk_size.is_power_of_two()
                && config.chunk_size >= 64
                && config.chunk_size <= 65536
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
            chunks.push(Arc::new(ChunkNode::Base(base)));
            offset = end;
        }

        let base_dir = Arc::new(BaseDirectory {
            chunks: chunks.into_boxed_slice(),
            norm_sq,
            dim: data.len(),
            chunk_bits,
            chunk_mask,
        });

        Self {
            base_dir,
            dir: D::empty(num_chunks),
            config,
        }
    }

    #[inline]
    pub fn overridden_chunks(&self) -> usize {
        self.dir.len()
    }

    #[inline]
    fn chunk_at(&self, chunk_id: usize) -> &Arc<ChunkNode> {
        match self.dir.get(chunk_id as u32) {
            Some(entry) => &entry.chunk,
            None => &self.base_dir.chunks[chunk_id],
        }
    }

    pub fn rebase_directory(&mut self) {
        if self.dir.is_empty() {
            return;
        }
        let mut chunks = self.base_dir.chunks.to_vec();
        self.dir.for_each_entry(|cid, entry| {
            chunks[cid as usize] = Arc::clone(&entry.chunk);
        });
        let norm_sq: f64 = chunks.iter().map(|c| c.norm_sq()).sum();
        let num_chunks = chunks.len();
        self.base_dir = Arc::new(BaseDirectory {
            chunks: chunks.into_boxed_slice(),
            norm_sq,
            dim: self.base_dir.dim,
            chunk_bits: self.base_dir.chunk_bits,
            chunk_mask: self.base_dir.chunk_mask,
        });
        self.dir = D::empty(num_chunks);
    }

    pub fn total_unique_bytes(versions: &[&Self]) -> usize {
        let mut seen_base_dirs = HashSet::new();
        let mut seen_dir_nodes = HashSet::new();
        let mut seen_chunks = HashSet::new();
        let mut seen_bases = HashSet::new();
        let mut total = 0usize;

        for v in versions {
            let bptr = Arc::as_ptr(&v.base_dir) as usize;
            if seen_base_dirs.insert(bptr) {
                total += 16
                    + std::mem::size_of::<BaseDirectory>()
                    + v.base_dir.chunks.len() * std::mem::size_of::<Arc<ChunkNode>>();
                for c in v.base_dir.chunks.iter() {
                    total += ChunkNode::collect_unique_bytes(c, &mut seen_chunks, &mut seen_bases);
                }
            }
            total += v
                .dir
                .collect_unique_bytes(&mut seen_dir_nodes, &mut seen_chunks, &mut seen_bases);
        }
        total
    }
}

impl<D: PersistentDirectory> AlgebraVec for FractalPad<D> {
    fn from_slice(data: &[f32]) -> Self {
        Self::from_slice_with_config(data, FractalConfig::default())
    }

    #[inline]
    fn len(&self) -> usize {
        self.base_dir.dim
    }

    #[inline]
    fn fork(&self) -> Self {
        Self {
            base_dir: Arc::clone(&self.base_dir),
            dir: self.dir.clone(),
            config: self.config,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        debug_assert!(idx < self.base_dir.dim);
        let chunk_id = idx >> self.base_dir.chunk_bits;
        let local = (idx & self.base_dir.chunk_mask) as u16;
        self.chunk_at(chunk_id).get(local)
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        debug_assert!(idx < self.base_dir.dim);
        let chunk_id = (idx >> self.base_dir.chunk_bits) as u32;
        let local = (idx & self.base_dir.chunk_mask) as u16;

        // Early exit if unchanged.
        if self.chunk_at(chunk_id as usize).get(local) == val {
            return;
        }

        let s_chunk = &self.base_dir.chunks[chunk_id as usize];
        let s_val = s_chunk.get(local) as f64;
        let rebase_thresh = self.config.chunk_rebase_threshold;

        // Fast zero-clone in-place path when uniquely owning the directory path to `chunk_id`.
        let updated_in_place = self.dir.try_update_unique(chunk_id, |entry| {
            let old_c = entry.c_region;
            let old_q = entry.q_region;
            let (old_eff, new_eff, became_empty) = {
                let node = Arc::make_mut(&mut entry.chunk);
                match node {
                    ChunkNode::Base(base_arc) => {
                        let mut delta = ChunkDelta::new(Arc::clone(base_arc));
                        let (oe, ne) = delta.set(local, val);
                        if delta.keys.len() > rebase_thresh {
                            *node = ChunkNode::Base(delta.materialize());
                        } else {
                            *node = ChunkNode::Delta(delta);
                        }
                        (oe, ne, false)
                    }
                    ChunkNode::Delta(delta) => {
                        let (oe, ne) = delta.set(local, val);
                        let empty = delta.keys.is_empty();
                        if delta.keys.len() > rebase_thresh {
                            let new_base = delta.materialize();
                            *node = ChunkNode::Base(new_base);
                        }
                        (oe, ne, empty)
                    }
                }
            };

            let (new_c, new_q, revert_to_base) = match (entry.chunk.as_ref(), s_chunk.as_ref()) {
                (ChunkNode::Delta(d), ChunkNode::Base(sb)) if Arc::ptr_eq(&d.base, sb) => {
                    (d.c_dot, d.q_norm, became_empty)
                }
                _ => {
                    let oe = old_eff as f64;
                    let ne = new_eff as f64;
                    let nc = old_c + s_val * (ne - oe);
                    let nq = old_q + (ne - s_val) * (ne - s_val) - (oe - s_val) * (oe - s_val);
                    (nc, nq.max(0.0), false)
                }
            };

            if revert_to_base {
                (true, -old_c, -old_q)
            } else {
                entry.c_region = new_c;
                entry.q_region = new_q;
                (false, new_c - old_c, new_q - old_q)
            }
        });
        if updated_in_place {
            return;
        }

        if let Some(existing) = self.dir.get(chunk_id) {
            let old_c = existing.c_region;
            let old_q = existing.q_region;
            let mut chunk_arc = Arc::clone(&existing.chunk);

            // NOTE: When mutating a uniquely-owned leaf entry, cloning `chunk_arc` bumps refcount
            // temporarily to 2. To avoid unnecessary ChunkDelta clones when the directory itself is
            // unshared, check if the chunk would be uniquely owned except for our temp handle.
            // Even simpler: CoW clone of ChunkDelta is <= 768 B; we keep persistent semantics clean.
            let (old_eff, new_eff, became_empty) = {
                let node = Arc::make_mut(&mut chunk_arc);
                match node {
                    ChunkNode::Base(base_arc) => {
                        let mut delta = ChunkDelta::new(Arc::clone(base_arc));
                        let (oe, ne) = delta.set(local, val);
                        if delta.keys.len() > self.config.chunk_rebase_threshold {
                            *node = ChunkNode::Base(delta.materialize());
                        } else {
                            *node = ChunkNode::Delta(delta);
                        }
                        (oe, ne, false)
                    }
                    ChunkNode::Delta(delta) => {
                        let (oe, ne) = delta.set(local, val);
                        let empty = delta.keys.is_empty();
                        if delta.keys.len() > self.config.chunk_rebase_threshold {
                            let new_base = delta.materialize();
                            *node = ChunkNode::Base(new_base);
                        }
                        (oe, ne, empty)
                    }
                }
            };

            let (new_c, new_q, revert_to_base) = match (chunk_arc.as_ref(), s_chunk.as_ref()) {
                (ChunkNode::Delta(d), ChunkNode::Base(sb)) if Arc::ptr_eq(&d.base, sb) => {
                    (d.c_dot, d.q_norm, became_empty)
                }
                _ => {
                    let oe = old_eff as f64;
                    let ne = new_eff as f64;
                    let nc = old_c + s_val * (ne - oe);
                    let nq = old_q + (ne - s_val) * (ne - s_val) - (oe - s_val) * (oe - s_val);
                    (nc, nq.max(0.0), false)
                }
            };

            if revert_to_base {
                self.dir.set_entry(chunk_id, None);
            } else {
                self.dir.set_entry(
                    chunk_id,
                    Some(OverrideEntry {
                        chunk: chunk_arc,
                        c_region: new_c,
                        q_region: new_q,
                    }),
                );
            }
        } else {
            let new_chunk = match s_chunk.as_ref() {
                ChunkNode::Base(sb) => {
                    let mut delta = ChunkDelta::new(Arc::clone(sb));
                    delta.set(local, val);
                    Arc::new(ChunkNode::Delta(delta))
                }
                ChunkNode::Delta(sd) => {
                    let mut delta = sd.clone();
                    delta.set(local, val);
                    if delta.keys.len() > self.config.chunk_rebase_threshold {
                        Arc::new(ChunkNode::Base(delta.materialize()))
                    } else {
                        Arc::new(ChunkNode::Delta(delta))
                    }
                }
            };

            let (c_region, q_region) = match (new_chunk.as_ref(), s_chunk.as_ref()) {
                (ChunkNode::Delta(d), ChunkNode::Base(sb)) if Arc::ptr_eq(&d.base, sb) => {
                    (d.c_dot, d.q_norm)
                }
                _ => {
                    let ne = new_chunk.get(local) as f64;
                    let diff = ne - s_val;
                    (s_val * diff, diff * diff)
                }
            };

            self.dir.set_entry(
                chunk_id,
                Some(OverrideEntry {
                    chunk: new_chunk,
                    c_region,
                    q_region,
                }),
            );
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        (self.base_dir.norm_sq + 2.0 * self.dir.c_total() + self.dir.q_total()).max(0.0)
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base_dir, &other.base_dir) {
            if self.dir.ptr_eq(&other.dir) {
                return self.norm_sq();
            }
            return self.base_dir.norm_sq
                + self.dir.c_total()
                + other.dir.c_total()
                + self.dir.intersect_dot(&other.dir, &self.base_dir.chunks);
        }

        let mut acc = 0.0f64;
        for cid in 0..self.base_dir.chunks.len() {
            acc += ChunkNode::dot(self.chunk_at(cid), other.chunk_at(cid));
        }
        acc
    }

    #[inline]
    fn distance_squared(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base_dir, &other.base_dir) {
            if self.dir.ptr_eq(&other.dir) {
                return 0.0;
            }
            return (self.dir.q_total()
                + other.dir.q_total()
                + self.dir.intersect_l2(&other.dir, &self.base_dir.chunks))
            .max(0.0);
        }

        let mut acc = 0.0f64;
        for cid in 0..self.base_dir.chunks.len() {
            acc += ChunkNode::distance_squared(self.chunk_at(cid), other.chunk_at(cid));
        }
        acc.max(0.0)
    }

    fn incremental_bytes(&self) -> usize {
        // Use total_unique_bytes(&[self]) minus base_dir for single-version estimate
        let mut seen_dir = HashSet::new();
        let mut seen_chunks = HashSet::new();
        let mut seen_bases = HashSet::new();
        self.dir
            .collect_unique_bytes(&mut seen_dir, &mut seen_chunks, &mut seen_bases)
    }
}
