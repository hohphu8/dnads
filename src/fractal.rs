//! CK3: Fractal Delta-Algebra (`FractalDelta`)
//!
//! Hierarchical local-base representation implementing the Compositional Fractal Delta Theorem:
//!
//! - Top level: immutable `BaseDirectory` of chunks + sparse `Arc<OverrideLayer>` mapping
//!   modified `chunk_id -> OverrideEntry { chunk, c_region, q_region }`.
//! - Chunk level: either an immutable `ChunkBase` (dense slice, default 4096 floats = 16 KB,
//!   L1-resident) or a `ChunkDelta` (SoA sorted `keys: Vec<u16>`, `deltas: Vec<f32>`) anchored
//!   to a local `Arc<ChunkBase>`.
//! - Adaptive local rebasing: when a `ChunkDelta` exceeds `chunk_rebase_threshold`, only that
//!   single chunk materializes into a fresh `ChunkBase`; top-level compositional scalars
//!   (`c_region`, `q_region`) still update in O(1) and preserve O(min(|E_A|, |E_B|)) skipping.

use std::collections::HashSet;
use std::sync::Arc;

use crate::{AlgebraVec, FxHashMap, fx_hashmap};

/// Tuning parameters for `FractalDelta`.
#[derive(Clone, Copy, Debug)]
pub struct FractalConfig {
    /// Power-of-two chunk size (must be in 64..=65536). Default: 4096 (16 KiB).
    pub chunk_size: usize,
    /// Maximum sparse entries in a `ChunkDelta` before local materialization. Default: 128.
    pub chunk_rebase_threshold: usize,
    /// Optional directory rebase threshold (number of overridden chunks when mutating a shared fork).
    /// `None` keeps versions anchored to the original directory for maximum O(min) cross-version sharing.
    pub dir_rebase_threshold: Option<usize>,
}

impl Default for FractalConfig {
    fn default() -> Self {
        Self {
            chunk_size: 4096,
            chunk_rebase_threshold: 128,
            dir_rebase_threshold: None,
        }
    }
}

#[derive(Debug)]
struct ChunkBase {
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
struct ChunkDelta {
    base: Arc<ChunkBase>,
    /// Strictly sorted local coordinates (0..chunk_size).
    keys: Vec<u16>,
    /// Parallel delta values (`val - base.data[k]`), invariant: never 0.0.
    deltas: Vec<f32>,
    /// <base, delta>
    c_dot: f64,
    /// ||delta||^2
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

    /// Sets `local` to `val`, returning `(old_effective_val, new_effective_val)`.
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

    /// Computes `<a, b>` over two sorted SoA delta arrays.
    /// Uses binary search when asymmetric and tight two-pointer merge when comparable.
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
            // Asymmetric fast path: O(min * log(max)) in L1 cache.
            for i in 0..n_small {
                let k = small.keys[i];
                if let Ok(j) = large.keys.binary_search(&k) {
                    acc += (small.deltas[i] as f64) * (large.deltas[j] as f64);
                }
            }
        } else {
            // Comparable sizes: branch-light sequential merge scan.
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

    /// Computes `<dense_slice, delta>` in O(|delta|).
    #[inline]
    fn dot_with_slice(&self, dense: &[f32]) -> f64 {
        let mut acc = 0.0f64;
        for (&k, &d) in self.keys.iter().zip(self.deltas.iter()) {
            acc += (dense[k as usize] as f64) * (d as f64);
        }
        acc
    }

    /// Computes `<other_chunk - self.base, self.delta>` in O(|self.delta|).
    /// Used for the 1-sided local-rebase compositional fast path.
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
enum ChunkNode {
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

    /// Returns `Some(<A_i - S_i, B_i - S_i>)` in sublinear time whenever at least one
    /// side is a `ChunkDelta` anchored directly to `s`'s `ChunkBase`.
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
                    // Different local bases: <ba + da, bb + db> = <ba, bb> + <ba, db> + <bb, da> + <da, db>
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
                    // ||ba - (bb + db)||^2 = ||ba - bb||^2 + ||db||^2 - 2<ba - bb, db>
                    let base_l2 = ChunkBase::l2_sq_slices(&ba.data, &db.base.data);
                    let cross = db.dot_with_slice(&ba.data) - db.c_dot;
                    (base_l2 + db.q_norm - 2.0 * cross).max(0.0)
                }
            }
            (ChunkNode::Delta(da), ChunkNode::Delta(db)) => {
                if Arc::ptr_eq(&da.base, &db.base) {
                    (da.q_norm + db.q_norm - 2.0 * ChunkDelta::dot_deltas(da, db)).max(0.0)
                } else {
                    // Materialize-free exact L2 across two different local bases:
                    // ||(ba - bb) + (da - db)||^2
                    // = ||ba - bb||^2 + ||da||^2 + ||db||^2 - 2<da, db>
                    //   + 2<ba - bb, da> - 2<ba - bb, db>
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

#[derive(Debug)]
struct BaseDirectory {
    chunks: Box<[Arc<ChunkNode>]>,
    norm_sq: f64,
    dim: usize,
    chunk_bits: u32,
    chunk_mask: usize,
}

#[derive(Clone, Debug)]
struct OverrideEntry {
    chunk: Arc<ChunkNode>,
    /// Compositional scalar: <S_i, A_i> - ||S_i||^2
    c_region: f64,
    /// Compositional scalar: ||A_i - S_i||^2
    q_region: f64,
}

#[derive(Clone, Debug)]
struct OverrideLayer {
    map: FxHashMap<u32, OverrideEntry>,
    c_total: f64,
    q_total: f64,
}

impl OverrideLayer {
    fn empty() -> Self {
        Self {
            map: fx_hashmap(),
            c_total: 0.0,
            q_total: 0.0,
        }
    }
}

/// CK3: Compositional Fractal Delta-Algebra vector.
#[derive(Clone, Debug)]
pub struct FractalDelta {
    base_dir: Arc<BaseDirectory>,
    overrides: Arc<OverrideLayer>,
    config: FractalConfig,
}

impl FractalDelta {
    pub fn from_slice_with_config(data: &[f32], config: FractalConfig) -> Self {
        assert!(
            config.chunk_size.is_power_of_two()
                && config.chunk_size >= 64
                && config.chunk_size <= 65536,
            "chunk_size must be a power of two in 64..=65536"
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
            overrides: Arc::new(OverrideLayer::empty()),
            config,
        }
    }

    #[inline]
    pub fn overridden_chunks(&self) -> usize {
        self.overrides.map.len()
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.base_dir.chunks.len()
    }

    #[inline]
    fn chunk_at(&self, chunk_id: usize) -> &Arc<ChunkNode> {
        match self.overrides.map.get(&(chunk_id as u32)) {
            Some(entry) => &entry.chunk,
            None => &self.base_dir.chunks[chunk_id],
        }
    }

    /// Rebase the top-level directory, sharing all unmodified `Arc<ChunkNode>`s.
    pub fn rebase_directory(&mut self) {
        if self.overrides.map.is_empty() {
            return;
        }
        let mut chunks = self.base_dir.chunks.to_vec();
        for (&cid, entry) in &self.overrides.map {
            chunks[cid as usize] = Arc::clone(&entry.chunk);
        }
        let norm_sq: f64 = chunks.iter().map(|c| c.norm_sq()).sum();
        self.base_dir = Arc::new(BaseDirectory {
            chunks: chunks.into_boxed_slice(),
            norm_sq,
            dim: self.base_dir.dim,
            chunk_bits: self.base_dir.chunk_bits,
            chunk_mask: self.base_dir.chunk_mask,
        });
        self.overrides = Arc::new(OverrideLayer::empty());
    }

    /// Exact deduplicated heap bytes across a collection of forked `FractalDelta` versions.
    pub fn total_unique_bytes(versions: &[&Self]) -> usize {
        let mut seen_dirs = HashSet::new();
        let mut seen_layers = HashSet::new();
        let mut seen_nodes = HashSet::new();
        let mut seen_bases = HashSet::new();
        let mut total = 0usize;

        for v in versions {
            let dptr = Arc::as_ptr(&v.base_dir) as usize;
            if seen_dirs.insert(dptr) {
                total += 16
                    + std::mem::size_of::<BaseDirectory>()
                    + v.base_dir.chunks.len() * std::mem::size_of::<Arc<ChunkNode>>();
                for c in v.base_dir.chunks.iter() {
                    total += ChunkNode::collect_unique_bytes(c, &mut seen_nodes, &mut seen_bases);
                }
            }
            let lptr = Arc::as_ptr(&v.overrides) as usize;
            if seen_layers.insert(lptr) {
                total += 16
                    + std::mem::size_of::<OverrideLayer>()
                    + v.overrides.map.capacity()
                        * (std::mem::size_of::<(u32, OverrideEntry)>() + 1);
                for entry in v.overrides.map.values() {
                    total += ChunkNode::collect_unique_bytes(
                        &entry.chunk,
                        &mut seen_nodes,
                        &mut seen_bases,
                    );
                }
            }
        }
        total
    }
}

impl AlgebraVec for FractalDelta {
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
            overrides: Arc::clone(&self.overrides),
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

        if let Some(dir_thresh) = self.config.dir_rebase_threshold
            && Arc::strong_count(&self.overrides) > 1
            && self.overrides.map.len() >= dir_thresh
        {
            self.rebase_directory();
        }

        let chunk_id = (idx >> self.base_dir.chunk_bits) as u32;
        let local = (idx & self.base_dir.chunk_mask) as u16;

        // Early exit if unchanged (avoids CoW clone).
        if self.chunk_at(chunk_id as usize).get(local) == val {
            return;
        }

        let s_chunk = &self.base_dir.chunks[chunk_id as usize];
        let s_val = s_chunk.get(local) as f64;
        let layer = Arc::make_mut(&mut self.overrides);

        if let Some(entry) = layer.map.get_mut(&chunk_id) {
            let old_c = entry.c_region;
            let old_q = entry.q_region;

            let (old_eff, new_eff, became_empty) = {
                let node = Arc::make_mut(&mut entry.chunk);
                match node {
                    ChunkNode::Base(base_arc) => {
                        // Locally rebased chunk: wrap in a fresh ChunkDelta over this local base!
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

            // Fast exact scalars when delta is directly anchored to s_chunk's ChunkBase.
            let (new_c, new_q, revert_to_base) = match (entry.chunk.as_ref(), s_chunk.as_ref()) {
                (ChunkNode::Delta(d), ChunkNode::Base(sb)) if Arc::ptr_eq(&d.base, sb) => {
                    (d.c_dot, d.q_norm, became_empty)
                }
                _ => {
                    // O(1) incremental compositional scalar update even after local rebase!
                    let oe = old_eff as f64;
                    let ne = new_eff as f64;
                    let nc = old_c + s_val * (ne - oe);
                    let nq = old_q + (ne - s_val) * (ne - s_val) - (oe - s_val) * (oe - s_val);
                    (nc, nq.max(0.0), false)
                }
            };

            layer.c_total += new_c - old_c;
            layer.q_total += new_q - old_q;

            if revert_to_base {
                layer.map.remove(&chunk_id);
                if layer.map.is_empty() {
                    layer.c_total = 0.0;
                    layer.q_total = 0.0;
                }
            } else {
                entry.c_region = new_c;
                entry.q_region = new_q;
            }
        } else {
            // First modification to this chunk in this override layer.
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

            layer.c_total += c_region;
            layer.q_total += q_region;
            layer.map.insert(
                chunk_id,
                OverrideEntry {
                    chunk: new_chunk,
                    c_region,
                    q_region,
                },
            );
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        (self.base_dir.norm_sq + 2.0 * self.overrides.c_total + self.overrides.q_total).max(0.0)
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base_dir, &other.base_dir) {
            if Arc::ptr_eq(&self.overrides, &other.overrides) {
                return self.norm_sq();
            }

            let mut acc =
                self.base_dir.norm_sq + self.overrides.c_total + other.overrides.c_total;

            let (small, large) = if self.overrides.map.len() <= other.overrides.map.len() {
                (&self.overrides.map, &other.overrides.map)
            } else {
                (&other.overrides.map, &self.overrides.map)
            };

            for (&chunk_id, entry_s) in small {
                if let Some(entry_l) = large.get(&chunk_id) {
                    let s_chunk = &self.base_dir.chunks[chunk_id as usize];
                    if let Some(cross) = ChunkNode::compositional_cross_delta(
                        &entry_s.chunk,
                        &entry_l.chunk,
                        s_chunk,
                    ) {
                        // Analytic cancellation fast path (same-base OR 1-sided local rebase!).
                        acc += cross;
                    } else {
                        // General Compositional Fractal Delta formula (both sides independently rebased).
                        let chunk_dot = ChunkNode::dot(&entry_s.chunk, &entry_l.chunk);
                        acc += chunk_dot
                            - s_chunk.norm_sq()
                            - entry_s.c_region
                            - entry_l.c_region;
                    }
                }
            }
            return acc;
        }

        // Cross-directory fallback: still gets O(1) ptr_eq on every unchanged chunk.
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
            if Arc::ptr_eq(&self.overrides, &other.overrides) {
                return 0.0;
            }

            let mut acc = self.overrides.q_total + other.overrides.q_total;

            let (small, large) = if self.overrides.map.len() <= other.overrides.map.len() {
                (&self.overrides.map, &other.overrides.map)
            } else {
                (&other.overrides.map, &self.overrides.map)
            };

            for (&chunk_id, entry_s) in small {
                if let Some(entry_l) = large.get(&chunk_id) {
                    let s_chunk = &self.base_dir.chunks[chunk_id as usize];
                    if let Some(cross) = ChunkNode::compositional_cross_delta(
                        &entry_s.chunk,
                        &entry_l.chunk,
                        s_chunk,
                    ) {
                        acc -= 2.0 * cross;
                    } else {
                        let chunk_l2 =
                            ChunkNode::distance_squared(&entry_s.chunk, &entry_l.chunk);
                        acc += chunk_l2 - entry_s.q_region - entry_l.q_region;
                    }
                }
            }
            return acc.max(0.0);
        }

        let mut acc = 0.0f64;
        for cid in 0..self.base_dir.chunks.len() {
            acc += ChunkNode::distance_squared(self.chunk_at(cid), other.chunk_at(cid));
        }
        acc.max(0.0)
    }

    fn incremental_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<OverrideLayer>()
            + self.overrides.map.capacity()
                * (std::mem::size_of::<(u32, OverrideEntry)>() + 1);
        for entry in self.overrides.map.values() {
            if Arc::strong_count(&entry.chunk) == 1 {
                bytes += 16 + std::mem::size_of::<ChunkNode>();
                match entry.chunk.as_ref() {
                    ChunkNode::Base(b) => {
                        bytes += 16
                            + std::mem::size_of::<ChunkBase>()
                            + b.data.len() * std::mem::size_of::<f32>();
                    }
                    ChunkNode::Delta(d) => {
                        bytes += d.keys.capacity() * std::mem::size_of::<u16>()
                            + d.deltas.capacity() * std::mem::size_of::<f32>();
                    }
                }
            }
        }
        bytes
    }
}
