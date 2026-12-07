//! # dnads - Difference-Native Algebraic Data Structures
//!
//! Zero-dependency Rust data structures for persistent high-dimensional vectors and bitsets with
//! shared information and exact algebraic queries (`dot`, `distance_squared`, `cosine`,
//! `hamming_distance`, `jaccard`, 1-vs-K exact Top-K search, exact centroid, and DAG disk storage).
//!
//! ## Quick Start
//!
//! ```rust
//! use dnads::{AdaptiveV2, AlgebraVec, BatchSearchEngine, BitDeltaSet, LineageBridge};
//!
//! let base_data = vec![1.0f32; 16_384];
//! let root = AdaptiveV2::from_slice(&base_data);
//!
//! let mut branch_a = root.fork();
//! let mut branch_b = root.fork();
//! branch_a.set(42, 3.5);
//! branch_b.set(12_000, -2.0);
//!
//! let dot = branch_a.dot(&branch_b);
//! let l2_sq = branch_a.distance_squared(&branch_b);
//! assert!((l2_sq - ((3.5 - 1.0_f64).powi(2) + (-2.0 - 1.0_f64).powi(2))).abs() < 1e-6);
//! assert!(dot > 0.0);
//!
//! let mut bridge = LineageBridge::new(1024);
//! let rebased = bridge.rebase_with_bridge(&branch_b);
//! let mut branch_c = rebased.fork();
//! branch_c.set(100, 5.0);
//! assert!(bridge.distance_squared(&branch_a, &branch_c) > 0.0);
//!
//! let query = vec![1.0f32; 16_384];
//! let hits = BatchSearchEngine::top_k_cosine(&query, &[&root, &branch_a, &branch_b], 2);
//! assert_eq!(hits.len(), 2);
//!
//! let mut b0 = BitDeltaSet::from_words(4096, &[0xFFFFu64; 64]);
//! let mut b1 = b0.fork();
//! b1.flip(10);
//! assert_eq!(b0.hamming_distance(&b1), 1);
//! ```
//!
//! ## Module Overview
//! - [`adaptive_v2`] (CK8-A): [`AdaptiveV2`] - 16-way compressed bitmap directory with 4-state
//!   adaptive regions (`Shared | Sparse | Split | DenseOverlay`), shared-subtree cancellation,
//!   and direct zero-cancellation L2.
//! - [`lineage`] (CK8-B): [`LineageBridge`] - arbitrary-depth cross-base algebra via LCA sparse
//!   path composition, `Arc::ptr_eq` chunk skipping, bounded dense cache, and cancellation guard.
//! - [`batch`] (CK9): [`BatchSearchEngine`] - DAG-memoized 1-vs-K exact search (`top_k_cosine`),
//!   exact centroid, and exact Gram matrix.
//! - [`bitset`] (CK10): [`BitDeltaSet`] and [`BitBatchEngine`] - exact Boolean XOR-delta algebra
//!   plus `DenseBitset` and `RoaringCowBitmap` competitors.
//! - [`storage`] (CK11): DAG-deduplicated binary snapshots (`DNAD`) and append-only `DeltaWal`.
//! - [`single_base`] (CK1), [`apt`] (CK2), [`fractal`] (CK3), [`pad`] (CK4), [`adaptive`] (CK4.5),
//!   [`bridge`] (CK5), [`baselines_ck6`] (CK6): frozen research baselines for reproducibility.

pub mod adaptive;
pub mod adaptive_v2;
pub mod apt;
pub mod baselines_ck6;
pub mod batch;
pub mod bitset;
pub mod bridge;
pub mod ffi;
pub mod fractal;
pub mod lineage;
pub mod mcp;
pub mod pad;
pub mod repo_index;
pub mod single_base;
pub mod space;
pub mod storage;

pub use adaptive::{AdaptiveConfig, AdaptiveFractal};
pub use adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
pub use batch::{BatchSearchEngine, TopKHit};
pub use bitset::{
    BitBatchEngine, BitDeltaConfig, BitDeltaSet, BitTopKHit, DenseBitset, RoaringCowBitmap,
};
pub use bridge::{BridgeRegistry, BridgeStats};
pub use lineage::{LineageBridge, LineageStats};
pub use mcp::{McpConfig, McpServer};
pub use repo_index::{
    CoChangedFile, CommitInfo, FileVolatility, RelatedCommit, RepoCompareReport, RepoContextReport,
    RepoIndex, StructuralDrift, TreeSampleVerifyReport, TreeVerifyReport,
};
pub use space::{DnadsSpace, SpaceKind, SpacePayload, VersionMeta};
pub use storage::{
    DeltaWalWriter, SnapshotStats, load_adaptive_v2_snapshot, load_bitset_snapshot,
    replay_delta_wal, replay_delta_wal_recover, save_adaptive_v2_snapshot, save_bitset_snapshot,
};

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic FxHasher (zero external dependencies) for integer keys.
#[derive(Default, Clone)]
pub struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517cc1b727220a95;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = self.hash.rotate_left(5).bitxor(i).wrapping_mul(FX_K);
    }
}

trait BitXorExt {
    fn bitxor(self, rhs: Self) -> Self;
}
impl BitXorExt for u64 {
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let chunk = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(chunk);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let chunk = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_to_hash(chunk);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

#[inline]
pub fn fx_hashmap<K, V>() -> FxHashMap<K, V> {
    HashMap::with_hasher(FxBuildHasher::default())
}

#[inline]
pub fn fx_hashmap_with_capacity<K, V>(cap: usize) -> FxHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FxBuildHasher::default())
}

/// Unified trait for forkable algebraic vector representations.
pub trait AlgebraVec: Sized {
    fn from_slice(data: &[f32]) -> Self;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn fork(&self) -> Self;
    fn get(&self, idx: usize) -> f32;
    fn set(&mut self, idx: usize, val: f32);
    fn norm_sq(&self) -> f64;
    fn dot(&self, other: &Self) -> f64;
    fn distance_squared(&self, other: &Self) -> f64;

    #[inline]
    fn cosine(&self, other: &Self) -> f64 {
        let denom = (self.norm_sq() * other.norm_sq()).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            self.dot(other) / denom
        }
    }

    /// Estimated heap bytes exclusively owned by this version (excluding shared base/nodes where applicable).
    fn incremental_bytes(&self) -> usize;
}

/// Flat dense vector reference implementation (full copy on fork, exact f64 accumulation).
#[derive(Clone, Debug)]
pub struct DenseVec {
    data: Vec<f32>,
    norm_sq: f64,
}

impl DenseVec {
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

impl AlgebraVec for DenseVec {
    fn from_slice(data: &[f32]) -> Self {
        let norm_sq: f64 = data.iter().map(|&x| (x as f64) * (x as f64)).sum();
        Self {
            data: data.to_vec(),
            norm_sq,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn fork(&self) -> Self {
        self.clone()
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        self.data[idx]
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        let old = self.data[idx] as f64;
        let new = val as f64;
        self.data[idx] = val;
        self.norm_sq += new * new - old * old;
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        self.norm_sq.max(0.0)
    }

    fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.data.len(), other.data.len());
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    }

    fn distance_squared(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.data.len(), other.data.len());
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .sum()
    }

    fn incremental_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }
}
