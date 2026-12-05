//! CK6 Real-World Strong Competitors (keeps CK1–CK5 completely frozen!)
//!
//! 1. `SortedSparseVec`      — Classic CSR-style `(Vec<u32>, Vec<f32>)` sparse vector (full copy on fork,
//!                             tight two-pointer merge `dot`/`l2`, cached `norm_sq`).
//! 2. `PersistentSparseTrie` — 16-way compressed `u16` bitmap persistent sparse trie storing ONLY
//!                             nonzero entries with cached `norm_sq` and `Arc::ptr_eq` shortcuts
//!                             (structural sharing WITHOUT delta-algebra!).
//! 3. `batched_dense_dot_all` — Actual measured batched pairwise dense AVX2 inner-product kernel.

use std::sync::Arc;

use crate::AlgebraVec;

// ============================================================================
// 1. Standard Sorted Sparse Vector (CSR-style industry baseline)
// ============================================================================

#[derive(Clone, Debug)]
pub struct SortedSparseVec {
    dim: usize,
    keys: Vec<u32>,
    vals: Vec<f32>,
    norm_sq: f64,
}

impl SortedSparseVec {
    #[inline]
    pub fn nnz(&self) -> usize {
        self.keys.len()
    }
}

impl AlgebraVec for SortedSparseVec {
    fn from_slice(data: &[f32]) -> Self {
        let mut keys = Vec::new();
        let mut vals = Vec::new();
        let mut norm_sq = 0.0f64;
        for (i, &x) in data.iter().enumerate() {
            if x != 0.0 {
                keys.push(i as u32);
                vals.push(x);
                norm_sq += (x as f64) * (x as f64);
            }
        }
        keys.shrink_to_fit();
        vals.shrink_to_fit();
        Self {
            dim: data.len(),
            keys,
            vals,
            norm_sq,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.dim
    }

    #[inline]
    fn fork(&self) -> Self {
        self.clone()
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        match self.keys.binary_search(&(idx as u32)) {
            Ok(p) => self.vals[p],
            Err(_) => 0.0,
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        let key = idx as u32;
        match self.keys.binary_search(&key) {
            Ok(p) => {
                let old = self.vals[p] as f64;
                let new = val as f64;
                if self.vals[p] == val {
                    return;
                }
                self.norm_sq = (self.norm_sq + new * new - old * old).max(0.0);
                if val == 0.0 {
                    self.keys.remove(p);
                    self.vals.remove(p);
                } else {
                    self.vals[p] = val;
                }
            }
            Err(p) => {
                if val == 0.0 {
                    return;
                }
                let new = val as f64;
                self.norm_sq += new * new;
                self.keys.insert(p, key);
                self.vals.insert(p, val);
            }
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        self.norm_sq.max(0.0)
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        let (mut i, mut j) = (0usize, 0usize);
        let na = self.keys.len();
        let nb = other.keys.len();
        let mut acc = 0.0f64;
        while i < na && j < nb {
            let ka = self.keys[i];
            let kb = other.keys[j];
            if ka == kb {
                acc += (self.vals[i] as f64) * (other.vals[j] as f64);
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

    #[inline]
    fn distance_squared(&self, other: &Self) -> f64 {
        let (mut i, mut j) = (0usize, 0usize);
        let na = self.keys.len();
        let nb = other.keys.len();
        let mut acc = 0.0f64;
        while i < na && j < nb {
            let ka = self.keys[i];
            let kb = other.keys[j];
            if ka == kb {
                let d = (self.vals[i] as f64) - (other.vals[j] as f64);
                acc += d * d;
                i += 1;
                j += 1;
            } else if ka < kb {
                let v = self.vals[i] as f64;
                acc += v * v;
                i += 1;
            } else {
                let v = other.vals[j] as f64;
                acc += v * v;
                j += 1;
            }
        }
        while i < na {
            let v = self.vals[i] as f64;
            acc += v * v;
            i += 1;
        }
        while j < nb {
            let v = other.vals[j] as f64;
            acc += v * v;
            j += 1;
        }
        acc
    }

    fn incremental_bytes(&self) -> usize {
        self.keys.capacity() * 4 + self.vals.capacity() * 4
    }
}

// ============================================================================
// 2. Persistent Sparse Trie (16-way compressed bitmap, structural sharing,
//    Arc::ptr_eq norm_sq shortcut, ZERO dense base, ZERO delta-algebra!)
// ============================================================================

#[derive(Clone, Debug)]
enum SparseTrieNode {
    Leaf {
        bitmap: u16,
        vals: Box<[f32]>,
        norm_sq: f64,
    },
    Internal {
        bitmap: u16,
        children: Box<[Arc<SparseTrieNode>]>,
        norm_sq: f64,
    },
}

impl SparseTrieNode {
    #[inline]
    fn norm_sq(&self) -> f64 {
        match self {
            SparseTrieNode::Leaf { norm_sq, .. } | SparseTrieNode::Internal { norm_sq, .. } => {
                *norm_sq
            }
        }
    }

    fn build(data: &[f32], offset: usize, shift: u32) -> Option<Arc<Self>> {
        if shift == 0 {
            let end = (offset + 16).min(data.len());
            let mut bm = 0u16;
            let mut vals = Vec::new();
            let mut nsq = 0.0f64;
            for (i, &x) in data[offset..end].iter().enumerate() {
                if x != 0.0 {
                    bm |= 1u16 << i;
                    vals.push(x);
                    nsq += (x as f64) * (x as f64);
                }
            }
            if bm == 0 {
                return None;
            }
            return Some(Arc::new(SparseTrieNode::Leaf {
                bitmap: bm,
                vals: vals.into_boxed_slice(),
                norm_sq: nsq,
            }));
        }

        let span = 1usize << shift;
        let mut bm = 0u16;
        let mut children = Vec::new();
        let mut nsq = 0.0f64;
        for slot in 0..16 {
            let child_off = offset + slot * span;
            if child_off >= data.len() {
                break;
            }
            if let Some(c) = Self::build(data, child_off, shift - 4) {
                bm |= 1u16 << slot;
                nsq += c.norm_sq();
                children.push(c);
            }
        }
        if bm == 0 {
            return None;
        }
        Some(Arc::new(SparseTrieNode::Internal {
            bitmap: bm,
            children: children.into_boxed_slice(),
            norm_sq: nsq,
        }))
    }

    #[inline]
    fn get(&self, idx: usize, shift: u32) -> f32 {
        let slot = (idx >> shift) & 15;
        let bit = 1u16 << slot;
        match self {
            SparseTrieNode::Leaf { bitmap, vals, .. } => {
                if (bitmap & bit) == 0 {
                    return 0.0;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                vals[pos]
            }
            SparseTrieNode::Internal {
                bitmap, children, ..
            } => {
                if (bitmap & bit) == 0 {
                    return 0.0;
                }
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                children[pos].get(idx, shift - 4)
            }
        }
    }

    fn singleton(idx: usize, val: f32, shift: u32) -> Arc<Self> {
        let slot = (idx >> shift) & 15;
        let bit = 1u16 << slot;
        let nsq = (val as f64) * (val as f64);
        if shift == 0 {
            Arc::new(SparseTrieNode::Leaf {
                bitmap: bit,
                vals: Box::new([val]),
                norm_sq: nsq,
            })
        } else {
            let child = Self::singleton(idx, val, shift - 4);
            Arc::new(SparseTrieNode::Internal {
                bitmap: bit,
                children: Box::new([child]),
                norm_sq: nsq,
            })
        }
    }

    /// Returns `(became_empty, delta_norm_sq)`.
    fn set(node: &mut Arc<Self>, idx: usize, val: f32, shift: u32) -> (bool, f64) {
        let slot = (idx >> shift) & 15;
        let bit = 1u16 << slot;

        let (new_opt, dnsq) = match node.as_ref() {
            SparseTrieNode::Leaf {
                bitmap,
                vals,
                norm_sq,
            } => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let old = vals[pos];
                    if old == val {
                        return (false, 0.0);
                    }
                    let d = (val as f64) * (val as f64) - (old as f64) * (old as f64);
                    if val == 0.0 {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            (None, -*norm_sq)
                        } else {
                            let mut v = Vec::with_capacity(vals.len() - 1);
                            v.extend_from_slice(&vals[..pos]);
                            v.extend_from_slice(&vals[pos + 1..]);
                            (
                                Some(Arc::new(SparseTrieNode::Leaf {
                                    bitmap: new_bm,
                                    vals: v.into_boxed_slice(),
                                    norm_sq: (*norm_sq + d).max(0.0),
                                })),
                                d,
                            )
                        }
                    } else {
                        let mut v = vals.to_vec();
                        v[pos] = val;
                        (
                            Some(Arc::new(SparseTrieNode::Leaf {
                                bitmap: *bitmap,
                                vals: v.into_boxed_slice(),
                                norm_sq: (*norm_sq + d).max(0.0),
                            })),
                            d,
                        )
                    }
                } else if val == 0.0 {
                    return (false, 0.0);
                } else {
                    let d = (val as f64) * (val as f64);
                    let mut v = Vec::with_capacity(vals.len() + 1);
                    v.extend_from_slice(&vals[..pos]);
                    v.push(val);
                    v.extend_from_slice(&vals[pos..]);
                    (
                        Some(Arc::new(SparseTrieNode::Leaf {
                            bitmap: *bitmap | bit,
                            vals: v.into_boxed_slice(),
                            norm_sq: *norm_sq + d,
                        })),
                        d,
                    )
                }
            }
            SparseTrieNode::Internal {
                bitmap,
                children,
                norm_sq,
            } => {
                let exists = (bitmap & bit) != 0;
                let pos = (bitmap & (bit - 1)).count_ones() as usize;
                if exists {
                    let mut child = Arc::clone(&children[pos]);
                    let (became_empty, d) = Self::set(&mut child, idx, val, shift - 4);
                    if d == 0.0 && !became_empty {
                        return (false, 0.0);
                    }
                    if became_empty {
                        let new_bm = *bitmap & !bit;
                        if new_bm == 0 {
                            (None, -*norm_sq)
                        } else {
                            let mut v = Vec::with_capacity(children.len() - 1);
                            v.extend_from_slice(&children[..pos]);
                            v.extend_from_slice(&children[pos + 1..]);
                            (
                                Some(Arc::new(SparseTrieNode::Internal {
                                    bitmap: new_bm,
                                    children: v.into_boxed_slice(),
                                    norm_sq: (*norm_sq + d).max(0.0),
                                })),
                                d,
                            )
                        }
                    } else {
                        let mut v = children.to_vec();
                        v[pos] = child;
                        (
                            Some(Arc::new(SparseTrieNode::Internal {
                                bitmap: *bitmap,
                                children: v.into_boxed_slice(),
                                norm_sq: (*norm_sq + d).max(0.0),
                            })),
                            d,
                        )
                    }
                } else if val == 0.0 {
                    return (false, 0.0);
                } else {
                    let d = (val as f64) * (val as f64);
                    let child = Self::singleton(idx, val, shift - 4);
                    let mut v = Vec::with_capacity(children.len() + 1);
                    v.extend_from_slice(&children[..pos]);
                    v.push(child);
                    v.extend_from_slice(&children[pos..]);
                    (
                        Some(Arc::new(SparseTrieNode::Internal {
                            bitmap: *bitmap | bit,
                            children: v.into_boxed_slice(),
                            norm_sq: *norm_sq + d,
                        })),
                        d,
                    )
                }
            }
        };

        match new_opt {
            Some(n) => {
                *node = n;
                (false, dnsq)
            }
            None => (true, dnsq),
        }
    }

    #[inline]
    fn dot(a: &Arc<SparseTrieNode>, b: &Arc<SparseTrieNode>) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.norm_sq();
        }
        match (a.as_ref(), b.as_ref()) {
            (
                SparseTrieNode::Leaf {
                    bitmap: ba,
                    vals: va,
                    ..
                },
                SparseTrieNode::Leaf {
                    bitmap: bb,
                    vals: vb,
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
                    acc += (va[ia] as f64) * (vb[ib] as f64);
                }
                acc
            }
            (
                SparseTrieNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                SparseTrieNode::Internal {
                    bitmap: bb,
                    children: cb,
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
                    acc += Self::dot(&ca[ia], &cb[ib]);
                }
                acc
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    fn l2(a: &Arc<SparseTrieNode>, b: &Arc<SparseTrieNode>) -> f64 {
        if Arc::ptr_eq(a, b) {
            return 0.0;
        }
        match (a.as_ref(), b.as_ref()) {
            (
                SparseTrieNode::Leaf {
                    bitmap: ba,
                    vals: va,
                    ..
                },
                SparseTrieNode::Leaf {
                    bitmap: bb,
                    vals: vb,
                    ..
                },
            ) => {
                let mut acc = 0.0f64;
                let mut only_a = ba & !bb;
                while only_a != 0 {
                    let bit = only_a.trailing_zeros();
                    only_a &= only_a - 1;
                    let ia = (ba & ((1u16 << bit) - 1)).count_ones() as usize;
                    let v = va[ia] as f64;
                    acc += v * v;
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    let v = vb[ib] as f64;
                    acc += v * v;
                }
                let mut common = ba & bb;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    let d = (va[ia] as f64) - (vb[ib] as f64);
                    acc += d * d;
                }
                acc
            }
            (
                SparseTrieNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                SparseTrieNode::Internal {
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
                    acc += ca[ia].norm_sq();
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += cb[ib].norm_sq();
                }
                let mut common = ba & bb;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::l2(&ca[ia], &cb[ib]);
                }
                acc
            }
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PersistentSparseTrie {
    root: Option<Arc<SparseTrieNode>>,
    dim: usize,
    root_shift: u32,
}

impl PersistentSparseTrie {
    fn compute_root_shift(dim: usize) -> u32 {
        if dim <= 16 {
            return 0;
        }
        let mut shift = 4u32;
        while (1usize << (shift + 4)) < dim {
            shift += 4;
        }
        shift
    }
}

impl AlgebraVec for PersistentSparseTrie {
    fn from_slice(data: &[f32]) -> Self {
        let dim = data.len();
        let root_shift = Self::compute_root_shift(dim);
        let root = SparseTrieNode::build(data, 0, root_shift);
        Self {
            root,
            dim,
            root_shift,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.dim
    }

    #[inline]
    fn fork(&self) -> Self {
        self.clone()
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        self.root
            .as_ref()
            .map_or(0.0, |r| r.get(idx, self.root_shift))
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        match &mut self.root {
            None => {
                if val != 0.0 {
                    self.root = Some(SparseTrieNode::singleton(idx, val, self.root_shift));
                }
            }
            Some(r) => {
                let (empty, _) = SparseTrieNode::set(r, idx, val, self.root_shift);
                if empty {
                    self.root = None;
                }
            }
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        self.root.as_ref().map_or(0.0, |r| r.norm_sq().max(0.0))
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        match (&self.root, &other.root) {
            (Some(a), Some(b)) => SparseTrieNode::dot(a, b),
            _ => 0.0,
        }
    }

    #[inline]
    fn distance_squared(&self, other: &Self) -> f64 {
        match (&self.root, &other.root) {
            (None, None) => 0.0,
            (Some(a), None) => a.norm_sq(),
            (None, Some(b)) => b.norm_sq(),
            (Some(a), Some(b)) => SparseTrieNode::l2(a, b).max(0.0),
        }
    }

    fn incremental_bytes(&self) -> usize {
        0
    }
}

// ============================================================================
// 3. Measured Batched Dense AVX2 Kernel (4-way blocked inner product)
// ============================================================================

/// Actually computes all `a_vecs.len() * b_vecs.len()` pairwise dense dot products
/// using cache-blocked 4x4 micro-kernels (auto-vectorized with AVX2+FMA under target-cpu=native).
pub fn batched_dense_dot_all(a_vecs: &[&[f32]], b_vecs: &[&[f32]]) -> f64 {
    let mut checksum = 0.0f64;
    let dim = a_vecs[0].len();
    let tile = 4096usize;

    // Tile across dimension so both A and B tiles stay in L1/L2 cache!
    let mut i = 0;
    while i < a_vecs.len() {
        let i_end = (i + 4).min(a_vecs.len());
        let mut j = 0;
        while j < b_vecs.len() {
            let j_end = (j + 4).min(b_vecs.len());
            let mut acc = [[0.0f64; 4]; 4];
            let mut d = 0;
            while d < dim {
                let d_end = (d + tile).min(dim);
                for ii in i..i_end {
                    let sa = &a_vecs[ii][d..d_end];
                    for jj in j..j_end {
                        let sb = &b_vecs[jj][d..d_end];
                        let mut partial = 0.0f64;
                        for (&x, &y) in sa.iter().zip(sb.iter()) {
                            partial += (x as f64) * (y as f64);
                        }
                        acc[ii - i][jj - j] += partial;
                    }
                }
                d = d_end;
            }
            for ii in 0..(i_end - i) {
                for jj in 0..(j_end - j) {
                    checksum += acc[ii][jj];
                }
            }
            j = j_end;
        }
        i = i_end;
    }
    checksum
}
