//! CK1: Single-Base Delta-Algebra (`SingleBaseDelta`)
//!
//! Represents A = S + a where S is an immutable shared base and `a` is a sparse
//! signed delta stored in an `FxHashMap`.
//!
//! Pairwise operations sharing base S:
//! - `dot(A, B) = ||S||^2 + c_A + c_B + <a, b>` in expected O(1 + min(|a|, |b|))
//! - `distance_squared(A, B) = q_A + q_B - 2<a, b>` in expected O(1 + min(|a|, |b|))

use std::sync::Arc;

use crate::{AlgebraVec, FxHashMap, fx_hashmap};

#[derive(Debug)]
struct BaseVec {
    data: Box<[f32]>,
    norm_sq: f64,
}

#[derive(Clone, Debug)]
struct DeltaLayer {
    /// Maps coordinate index -> delta value (val - base[idx]), invariant: never 0.0.
    deltas: FxHashMap<usize, f32>,
    /// <S, a>
    c_dot: f64,
    /// <a, a> = ||a||^2
    q_norm: f64,
}

impl DeltaLayer {
    fn empty() -> Self {
        Self {
            deltas: fx_hashmap(),
            c_dot: 0.0,
            q_norm: 0.0,
        }
    }
}

/// Single-base difference-native algebraic vector.
#[derive(Clone, Debug)]
pub struct SingleBaseDelta {
    base: Arc<BaseVec>,
    delta: Arc<DeltaLayer>,
}

impl SingleBaseDelta {
    #[inline]
    pub fn delta_len(&self) -> usize {
        self.delta.deltas.len()
    }

    #[inline]
    fn delta_dot(a: &FxHashMap<usize, f32>, b: &FxHashMap<usize, f32>) -> f64 {
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        let mut acc = 0.0f64;
        for (&idx, &da) in small {
            if let Some(&db) = large.get(&idx) {
                acc += (da as f64) * (db as f64);
            }
        }
        acc
    }

    /// Rebase this vector into a fresh immutable base with empty delta.
    pub fn rebase(&mut self) {
        if self.delta.deltas.is_empty() {
            return;
        }
        let mut data = self.base.data.to_vec();
        for (&idx, &d) in &self.delta.deltas {
            data[idx] += d;
        }
        let norm_sq: f64 = data.iter().map(|&x| (x as f64) * (x as f64)).sum();
        self.base = Arc::new(BaseVec {
            data: data.into_boxed_slice(),
            norm_sq,
        });
        self.delta = Arc::new(DeltaLayer::empty());
    }
}

impl AlgebraVec for SingleBaseDelta {
    fn from_slice(data: &[f32]) -> Self {
        let norm_sq: f64 = data.iter().map(|&x| (x as f64) * (x as f64)).sum();
        Self {
            base: Arc::new(BaseVec {
                data: data.to_vec().into_boxed_slice(),
                norm_sq,
            }),
            delta: Arc::new(DeltaLayer::empty()),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.base.data.len()
    }

    #[inline]
    fn fork(&self) -> Self {
        Self {
            base: Arc::clone(&self.base),
            delta: Arc::clone(&self.delta),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        let base_val = self.base.data[idx];
        match self.delta.deltas.get(&idx) {
            Some(&d) => base_val + d,
            None => base_val,
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f32) {
        let base_val = self.base.data[idx];
        let new_delta = val - base_val;

        // Avoid cloning delta layer if value is already unchanged.
        let current_delta = self.delta.deltas.get(&idx).copied().unwrap_or(0.0);
        if current_delta == new_delta {
            return;
        }

        let layer = Arc::make_mut(&mut self.delta);
        let s = base_val as f64;
        let old_d = current_delta as f64;
        let new_d = new_delta as f64;

        layer.c_dot += s * (new_d - old_d);
        layer.q_norm += new_d * new_d - old_d * old_d;

        if new_delta == 0.0 {
            layer.deltas.remove(&idx);
            if layer.deltas.is_empty() {
                layer.c_dot = 0.0;
                layer.q_norm = 0.0;
            }
        } else {
            layer.deltas.insert(idx, new_delta);
        }
    }

    #[inline]
    fn norm_sq(&self) -> f64 {
        (self.base.norm_sq + 2.0 * self.delta.c_dot + self.delta.q_norm).max(0.0)
    }

    #[inline]
    fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base, &other.base) {
            if Arc::ptr_eq(&self.delta, &other.delta) {
                return self.norm_sq();
            }
            let ab = Self::delta_dot(&self.delta.deltas, &other.delta.deltas);
            return self.base.norm_sq + self.delta.c_dot + other.delta.c_dot + ab;
        }

        // Cross-base fallback (O(N)).
        let mut acc = 0.0f64;
        for i in 0..self.len() {
            acc += (self.get(i) as f64) * (other.get(i) as f64);
        }
        acc
    }

    #[inline]
    fn distance_squared(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.len(), other.len());
        if Arc::ptr_eq(&self.base, &other.base) {
            if Arc::ptr_eq(&self.delta, &other.delta) {
                return 0.0;
            }
            let ab = Self::delta_dot(&self.delta.deltas, &other.delta.deltas);
            return (self.delta.q_norm + other.delta.q_norm - 2.0 * ab).max(0.0);
        }

        // Cross-base fallback (O(N)).
        let mut acc = 0.0f64;
        for i in 0..self.len() {
            let d = (self.get(i) as f64) - (other.get(i) as f64);
            acc += d * d;
        }
        acc
    }

    fn incremental_bytes(&self) -> usize {
        // Approximate HashMap bucket memory: capacity * (usize + f32 + padding + 1 ctrl byte)
        self.delta.deltas.capacity() * (std::mem::size_of::<(usize, f32)>() + 1)
            + std::mem::size_of::<DeltaLayer>()
    }
}
