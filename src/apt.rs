//! CK2: Augmented Persistent Tree (`AugmentedPersistentTree`) — Configurable Strong Baseline
//!
//! A B-ary persistent radix tree with L-element dense leaves (`Arc`-based structural sharing).
//! Every node caches `norm_sq: f64`, enabling O(1) `Arc::ptr_eq` shortcuts on identical subtrees
//! for both `dot()` and `distance_squared()`.

use std::collections::HashSet;
use std::sync::Arc;

use crate::AlgebraVec;

/// Configuration for `AugmentedPersistentTree` (for fair baseline tuning sweeps).
#[derive(Clone, Copy, Debug)]
pub struct AptConfig {
    /// Log2 of leaf chunk size (e.g., 6 => 64 floats, 8 => 256 floats, 10 => 1024 floats).
    pub leaf_bits: usize,
    /// Log2 of branching factor (e.g., 4 => 16-way, 5 => 32-way, 6 => 64-way).
    pub branch_bits: usize,
}

impl Default for AptConfig {
    fn default() -> Self {
        Self {
            leaf_bits: 6,   // L = 64 floats (256 B)
            branch_bits: 5, // B = 32 children
        }
    }
}

impl AptConfig {
    #[inline]
    pub const fn leaf_size(&self) -> usize {
        1usize << self.leaf_bits
    }

    #[inline]
    pub const fn leaf_mask(&self) -> usize {
        self.leaf_size() - 1
    }

    #[inline]
    pub const fn branch_factor(&self) -> usize {
        1usize << self.branch_bits
    }

    #[inline]
    pub const fn branch_mask(&self) -> usize {
        self.branch_factor() - 1
    }
}

#[derive(Clone, Debug)]
enum AptNode {
    Leaf {
        data: Box<[f32]>,
        norm_sq: f64,
    },
    Internal {
        children: Box<[Arc<AptNode>]>,
        norm_sq: f64,
    },
}

impl AptNode {
    #[inline]
    fn norm_sq(&self) -> f64 {
        match self {
            AptNode::Leaf { norm_sq, .. } | AptNode::Internal { norm_sq, .. } => *norm_sq,
        }
    }

    fn build(data: &[f32], shift: usize, cfg: AptConfig) -> Arc<Self> {
        if shift == 0 {
            let norm_sq: f64 = data.iter().map(|&x| (x as f64) * (x as f64)).sum();
            return Arc::new(AptNode::Leaf {
                data: data.to_vec().into_boxed_slice(),
                norm_sq,
            });
        }

        let child_span = 1usize << shift;
        let child_shift = if shift > cfg.leaf_bits {
            shift - cfg.branch_bits
        } else {
            0
        };

        let mut children = Vec::with_capacity(data.len().div_ceil(child_span));
        let mut norm_sq = 0.0f64;
        let mut offset = 0;
        while offset < data.len() {
            let end = (offset + child_span).min(data.len());
            let child = Self::build(&data[offset..end], child_shift, cfg);
            norm_sq += child.norm_sq();
            children.push(child);
            offset = end;
        }

        Arc::new(AptNode::Internal {
            children: children.into_boxed_slice(),
            norm_sq,
        })
    }

    #[inline]
    fn get(&self, idx: usize, shift: usize, cfg: AptConfig) -> f32 {
        match self {
            AptNode::Leaf { data, .. } => data[idx & cfg.leaf_mask()],
            AptNode::Internal { children, .. } => {
                let child_idx = (idx >> shift) & cfg.branch_mask();
                let next_shift = if shift > cfg.leaf_bits {
                    shift - cfg.branch_bits
                } else {
                    0
                };
                children[child_idx].get(idx, next_shift, cfg)
            }
        }
    }

    /// Updates `idx` to `val` via path-copying, returning delta in `norm_sq`.
    fn set(node: &mut Arc<Self>, idx: usize, val: f32, shift: usize, cfg: AptConfig) -> f64 {
        match Arc::make_mut(node) {
            AptNode::Leaf { data, norm_sq } => {
                let local = idx & cfg.leaf_mask();
                let old = data[local] as f64;
                let new = val as f64;
                if data[local] == val {
                    return 0.0;
                }
                data[local] = val;
                let delta = new * new - old * old;
                *norm_sq += delta;
                delta
            }
            AptNode::Internal { children, norm_sq } => {
                let child_idx = (idx >> shift) & cfg.branch_mask();
                let next_shift = if shift > cfg.leaf_bits {
                    shift - cfg.branch_bits
                } else {
                    0
                };
                let delta = Self::set(&mut children[child_idx], idx, val, next_shift, cfg);
                *norm_sq += delta;
                delta
            }
        }
    }

    fn dot(a: &Arc<Self>, b: &Arc<Self>) -> f64 {
        if Arc::ptr_eq(a, b) {
            return a.norm_sq();
        }
        match (a.as_ref(), b.as_ref()) {
            (AptNode::Leaf { data: da, .. }, AptNode::Leaf { data: db, .. }) => da
                .iter()
                .zip(db.iter())
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum(),
            (
                AptNode::Internal { children: ca, .. },
                AptNode::Internal { children: cb, .. },
            ) => {
                let mut acc = 0.0f64;
                for (child_a, child_b) in ca.iter().zip(cb.iter()) {
                    if Arc::ptr_eq(child_a, child_b) {
                        acc += child_a.norm_sq();
                    } else {
                        acc += Self::dot(child_a, child_b);
                    }
                }
                acc
            }
            _ => unreachable!("APT trees of equal dimension must have identical depth"),
        }
    }

    fn distance_squared(a: &Arc<Self>, b: &Arc<Self>) -> f64 {
        if Arc::ptr_eq(a, b) {
            return 0.0;
        }
        match (a.as_ref(), b.as_ref()) {
            (AptNode::Leaf { data: da, .. }, AptNode::Leaf { data: db, .. }) => da
                .iter()
                .zip(db.iter())
                .map(|(&x, &y)| {
                    let d = (x as f64) - (y as f64);
                    d * d
                })
                .sum(),
            (
                AptNode::Internal { children: ca, .. },
                AptNode::Internal { children: cb, .. },
            ) => {
                let mut acc = 0.0f64;
                for (child_a, child_b) in ca.iter().zip(cb.iter()) {
                    if !Arc::ptr_eq(child_a, child_b) {
                        acc += Self::distance_squared(child_a, child_b);
                    }
                }
                acc
            }
            _ => unreachable!("APT trees of equal dimension must have identical depth"),
        }
    }

    fn collect_unique_bytes(node: &Arc<Self>, seen: &mut HashSet<usize>) -> usize {
        let ptr = Arc::as_ptr(node) as usize;
        if !seen.insert(ptr) {
            return 0;
        }
        let arc_overhead = 16;
        match node.as_ref() {
            AptNode::Leaf { data, .. } => {
                arc_overhead
                    + std::mem::size_of::<AptNode>()
                    + data.len() * std::mem::size_of::<f32>()
            }
            AptNode::Internal { children, .. } => {
                let mut bytes = arc_overhead
                    + std::mem::size_of::<AptNode>()
                    + children.len() * std::mem::size_of::<Arc<AptNode>>();
                for c in children.iter() {
                    bytes += Self::collect_unique_bytes(c, seen);
                }
                bytes
            }
        }
    }
}

/// Strong baseline: configurable B-ary Augmented Persistent Radix Tree with `Arc::ptr_eq` shortcuts.
#[derive(Clone, Debug)]
pub struct AugmentedPersistentTree {
    root: Arc<AptNode>,
    dim: usize,
    root_shift: usize,
    config: AptConfig,
}

impl AugmentedPersistentTree {
    pub fn from_slice_with_config(data: &[f32], config: AptConfig) -> Self {
        assert!(config.leaf_bits >= 4 && config.leaf_bits <= 12);
        assert!(config.branch_bits >= 2 && config.branch_bits <= 8);
        let dim = data.len();
        let root_shift = Self::compute_root_shift(dim, config);
        let root = AptNode::build(data, root_shift, config);
        Self {
            root,
            dim,
            root_shift,
            config,
        }
    }

    fn compute_root_shift(dim: usize, cfg: AptConfig) -> usize {
        if dim <= cfg.leaf_size() {
            return 0;
        }
        let mut shift = cfg.leaf_bits;
        while (1usize << (shift + cfg.branch_bits)) < dim {
            shift += cfg.branch_bits;
        }
        shift
    }

    #[inline]
    pub fn config(&self) -> AptConfig {
        self.config
    }

    /// Exact deduplicated heap bytes across a collection of forked APT versions.
    pub fn total_unique_bytes(versions: &[&Self]) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0usize;
        for v in versions {
            total += AptNode::collect_unique_bytes(&v.root, &mut seen);
        }
        total
    }
}

impl AlgebraVec for AugmentedPersistentTree {
    fn from_slice(data: &[f32]) -> Self {
        Self::from_slice_with_config(data, AptConfig::default())
    }

    #[inline]
    fn len(&self) -> usize {
        self.dim
    }

    #[inline]
    fn fork(&self) -> Self {
        Self {
            root: Arc::clone(&self.root),
            dim: self.dim,
            root_shift: self.root_shift,
            config: self.config,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        debug_assert!(idx < self.dim);
        self.root.get(idx, self.root_shift, self.config)
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        debug_assert!(idx < self.dim);
        if self.get(idx) == val {
            return;
        }
        AptNode::set(&mut self.root, idx, val, self.root_shift, self.config);
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        self.root.norm_sq().max(0.0)
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.dim, other.dim);
        AptNode::dot(&self.root, &other.root)
    }

    #[inline]
    fn distance_squared(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.dim, other.dim);
        AptNode::distance_squared(&self.root, &other.root).max(0.0)
    }

    fn incremental_bytes(&self) -> usize {
        fn owned_bytes(node: &Arc<AptNode>) -> usize {
            if Arc::strong_count(node) > 1 {
                return 0;
            }
            let arc_overhead = 16;
            match node.as_ref() {
                AptNode::Leaf { data, .. } => {
                    arc_overhead
                        + std::mem::size_of::<AptNode>()
                        + data.len() * std::mem::size_of::<f32>()
                }
                AptNode::Internal { children, .. } => {
                    let mut b = arc_overhead
                        + std::mem::size_of::<AptNode>()
                        + children.len() * std::mem::size_of::<Arc<AptNode>>();
                    for c in children.iter() {
                        b += owned_bytes(c);
                    }
                    b
                }
            }
        }
        owned_bytes(&self.root)
    }
}
