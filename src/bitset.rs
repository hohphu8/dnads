//! CK10: Bit-Packed Exact Delta-Algebra (`BitDeltaSet`), DAG-Memoized 1-vs-K Jaccard Search
//! (`BitBatchEngine`), and Persistent CoW Roaring Bitmap Competitor (`RoaringCowBitmap`).
//!
//! ## Boolean Delta-Algebra over `F_2` (`XOR`) with Exact Integer Cardinality
//!
//! Given a shared immutable base bitset `S ∈ {0, 1}^N` (chunked into 4096-bit = 512 B blocks),
//! each persistent version `A` stores ONLY its XOR-delta `Δ_A = A ⊕ S` in a 16-way compressed
//! bitmap trie (`BitDirNode`) with adaptive leaf regions (`Sparse` sorted `u16` flip list vs
//! `DenseOverlay` immutable `Arc<[u64; 64]>` + tiny sorted `u16` XOR overlay):
//!
//! - Exact cardinality in `O(1)`:
//!   `|A| = |S| + signed_diff(A)`, where `signed_diff(A) = Σ_{i ∈ Δ_A} (1 - 2·S_i) ∈ Z`.
//! - Exact Hamming distance / symmetric difference WITHOUT reading base `S`:
//!   `|A ⊕ B| = |Δ_A ⊕ Δ_B|`
//!   with `Arc::ptr_eq` Shared-Subtree Cancellation (`-> 0` in `O(1)`) and 2-level `DenseOverlay`
//!   cancellation (`Arc::ptr_eq(la, lb) -> |o_A ⊕ o_B|` in `O(min(|o_A|, |o_B|))`).
//! - Exact intersection, union, Jaccard, and Dice in pure integer arithmetic (ZERO float drift!):
//!   `|A ∩ B| = (|A| + |B| - |A ⊕ B|) / 2`,
//!   `|A ∪ B| = |A| + |B| - |A ∩ B|`,
//!   `jaccard(A, B) = |A ∩ B| / |A ∪ B|`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::{FxHashMap, fx_hashmap};

static NEXT_BIT_BASE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn alloc_bit_base_id() -> u64 {
    NEXT_BIT_BASE_ID.fetch_add(1, AtomicOrdering::Relaxed)
}

pub const BIT_CHUNK_BITS: u32 = 12;
pub const BIT_CHUNK_LEN: usize = 1 << BIT_CHUNK_BITS; // 4096 bits = 64 u64 words = 512 bytes
pub const BIT_CHUNK_MASK: usize = BIT_CHUNK_LEN - 1;
pub const BIT_CHUNK_WORDS: usize = BIT_CHUNK_LEN / 64; // 64

#[derive(Clone, Copy, Debug)]
pub struct BitDeltaConfig {
    /// Max sparse `u16` XOR flips in a 4096-bit chunk before promoting to `DenseOverlay`.
    pub sparse_to_dense: usize,
    /// Min active flips in a `DenseOverlay` before demoting back to `Sparse` (hysteresis).
    pub dense_to_sparse: usize,
    /// Max sparse overlay flips on top of a shared `Arc<[u64; 64]>` before re-materializing.
    pub overlay_threshold: usize,
}

impl Default for BitDeltaConfig {
    fn default() -> Self {
        Self {
            sparse_to_dense: 96,
            dense_to_sparse: 48,
            overlay_threshold: 48,
        }
    }
}

/// Immutable 4096-bit base chunk (`64 * u64 = 512 bytes`).
#[derive(Clone, Debug)]
pub(crate) struct BitChunkBase {
    pub(crate) words: [u64; BIT_CHUNK_WORDS],
    pub(crate) popcount: u32,
}

impl BitChunkBase {
    #[inline]
    pub(crate) fn from_words(words: [u64; BIT_CHUNK_WORDS]) -> Arc<Self> {
        let mut pop = 0u32;
        for &w in &words {
            pop += w.count_ones();
        }
        Arc::new(Self {
            words,
            popcount: pop,
        })
    }

    #[inline]
    pub(crate) fn get_bit(&self, local: u16) -> bool {
        let w = (local >> 6) as usize;
        let b = local & 63;
        ((self.words[w] >> b) & 1) != 0
    }
}

/// Shared base directory for `BitDeltaSet`.
#[derive(Debug)]
pub(crate) struct BitBaseDir {
    pub(crate) id: u64,
    pub(crate) chunks: Box<[Arc<BitChunkBase>]>,
    pub(crate) total_popcount: u64,
    pub(crate) num_bits: usize,
    pub(crate) root_shift: u32,
}

/// Immutable 4096-bit XOR-delta base (`L ⊕ S`) shared across `DenseOverlay` chunks.
#[derive(Clone, Debug)]
pub(crate) struct LocalBitDelta {
    pub(crate) words: [u64; BIT_CHUNK_WORDS],
    pub(crate) popcount: u32,
}

impl LocalBitDelta {
    #[inline]
    pub(crate) fn from_words(words: [u64; BIT_CHUNK_WORDS]) -> Arc<Self> {
        let mut pop = 0u32;
        for &w in &words {
            pop += w.count_ones();
        }
        Arc::new(Self {
            words,
            popcount: pop,
        })
    }

    #[inline]
    pub(crate) fn get_bit(&self, local: u16) -> bool {
        let w = (local >> 6) as usize;
        let b = local & 63;
        ((self.words[w] >> b) & 1) != 0
    }
}

/// Adaptive leaf region for a 4096-bit chunk storing ONLY `Δ_c = A_c ⊕ S_c`.
#[derive(Clone, Debug)]
pub(crate) enum BitRegion {
    /// Sorted `u16` local bit positions where `A_c[i] != S_c[i]` (2 bytes per flipped bit!).
    Sparse {
        flips: Box<[u16]>,
        signed_diff: i32,
    },
    /// Immutable 512-byte XOR-delta `local_delta = L_c ⊕ S_c` plus tiny sorted XOR `overlay`.
    /// Effective chunk delta is `local_delta ⊕ overlay`.
    DenseOverlay {
        local_delta: Arc<LocalBitDelta>,
        overlay: Box<[u16]>,
        /// Exact `popcount(local_delta ⊕ overlay)`.
        flip_count: u32,
        /// Exact `popcount(A_c) - popcount(S_c)`.
        signed_diff: i32,
    },
}

/// Counts common elements between two strictly sorted `u16` slices.
#[inline]
fn sorted_u16_intersect_count(a: &[u16], b: &[u16]) -> u32 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    // Galloping / binary search when highly asymmetric
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if large.len() > small.len() * 4 {
        let mut count = 0u32;
        let mut lo = 0usize;
        for &x in small {
            if lo >= large.len() {
                break;
            }
            if let Ok(p) = large[lo..].binary_search(&x) {
                count += 1;
                lo += p + 1;
            }
        }
        return count;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut count = 0u32;
    while i < a.len() && j < b.len() {
        let ka = a[i];
        let kb = b[j];
        if ka == kb {
            count += 1;
            i += 1;
            j += 1;
        } else if ka < kb {
            i += 1;
        } else {
            j += 1;
        }
    }
    count
}

#[inline]
fn toggle_sorted_u16(slice: &[u16], pos: u16) -> (Box<[u16]>, bool) {
    match slice.binary_search(&pos) {
        Ok(idx) => {
            let mut v = Vec::with_capacity(slice.len() - 1);
            v.extend_from_slice(&slice[..idx]);
            v.extend_from_slice(&slice[idx + 1..]);
            (v.into_boxed_slice(), false) // removed
        }
        Err(idx) => {
            let mut v = Vec::with_capacity(slice.len() + 1);
            v.extend_from_slice(&slice[..idx]);
            v.push(pos);
            v.extend_from_slice(&slice[idx..]);
            (v.into_boxed_slice(), true) // inserted
        }
    }
}

impl BitRegion {
    #[inline]
    pub(crate) fn flip_count(&self) -> u32 {
        match self {
            BitRegion::Sparse { flips, .. } => flips.len() as u32,
            BitRegion::DenseOverlay { flip_count, .. } => *flip_count,
        }
    }

    #[inline]
    pub(crate) fn signed_diff(&self) -> i32 {
        match self {
            BitRegion::Sparse { signed_diff, .. } => *signed_diff,
            BitRegion::DenseOverlay { signed_diff, .. } => *signed_diff,
        }
    }

    #[inline]
    pub(crate) fn is_flipped(&self, local: u16) -> bool {
        match self {
            BitRegion::Sparse { flips, .. } => flips.binary_search(&local).is_ok(),
            BitRegion::DenseOverlay {
                local_delta,
                overlay,
                ..
            } => local_delta.get_bit(local) ^ overlay.binary_search(&local).is_ok(),
        }
    }

    #[inline]
    fn single_flip(local: u16, base_bit: bool) -> Arc<Self> {
        let sd = if base_bit { -1 } else { 1 };
        Arc::new(BitRegion::Sparse {
            flips: Box::new([local]),
            signed_diff: sd,
        })
    }

    /// Toggles `local` bit in delta `Δ_c`, returning `(Option<new_region>, delta_signed_diff, delta_flip_count)`.
    /// Returns `None` if the chunk reverts completely to base `S_c`!
    fn toggle_bit(
        reg: &Arc<Self>,
        local: u16,
        base_bit: bool,
        cfg: &BitDeltaConfig,
    ) -> (Option<Arc<Self>>, i64, i64) {
        let was_flipped = reg.is_flipped(local);
        let new_flipped = !was_flipped;
        // Contribution change to |A| - |S|:
        // If base=0: unflipped->flipped adds +1; flipped->unflipped adds -1.
        // If base=1: unflipped->flipped adds -1; flipped->unflipped adds +1.
        let d_sd: i32 = match (base_bit, new_flipped) {
            (false, true) => 1,
            (false, false) => -1,
            (true, true) => -1,
            (true, false) => 1,
        };
        let d_fc: i64 = if new_flipped { 1 } else { -1 };

        match reg.as_ref() {
            BitRegion::Sparse { flips, signed_diff } => {
                let (new_flips, _) = toggle_sorted_u16(flips, local);
                if new_flips.is_empty() {
                    return (None, d_sd as i64, d_fc);
                }
                let new_sd = signed_diff + d_sd;
                if new_flips.len() > cfg.sparse_to_dense {
                    let mut words = [0u64; BIT_CHUNK_WORDS];
                    for &p in new_flips.iter() {
                        words[(p >> 6) as usize] |= 1u64 << (p & 63);
                    }
                    let ld = LocalBitDelta::from_words(words);
                    let fc = ld.popcount;
                    return (
                        Some(Arc::new(BitRegion::DenseOverlay {
                            local_delta: ld,
                            overlay: Box::new([]),
                            flip_count: fc,
                            signed_diff: new_sd,
                        })),
                        d_sd as i64,
                        d_fc,
                    );
                }
                (
                    Some(Arc::new(BitRegion::Sparse {
                        flips: new_flips,
                        signed_diff: new_sd,
                    })),
                    d_sd as i64,
                    d_fc,
                )
            }
            BitRegion::DenseOverlay {
                local_delta,
                overlay,
                flip_count,
                signed_diff,
            } => {
                let new_fc = (*flip_count as i64 + d_fc) as u32;
                let new_sd = signed_diff + d_sd;
                if new_fc == 0 {
                    return (None, d_sd as i64, d_fc);
                }
                let (new_ov, _) = toggle_sorted_u16(overlay, local);

                // Hysteresis demotion back to Sparse if active flip_count drops low
                if (new_fc as usize) <= cfg.dense_to_sparse {
                    let mut words = local_delta.words;
                    for &p in new_ov.iter() {
                        words[(p >> 6) as usize] ^= 1u64 << (p & 63);
                    }
                    let mut flips = Vec::with_capacity(new_fc as usize);
                    for (w_idx, &w) in words.iter().enumerate() {
                        let mut x = w;
                        let base_bit_idx = (w_idx << 6) as u16;
                        while x != 0 {
                            let tz = x.trailing_zeros() as u16;
                            flips.push(base_bit_idx + tz);
                            x &= x - 1;
                        }
                    }
                    return (
                        Some(Arc::new(BitRegion::Sparse {
                            flips: flips.into_boxed_slice(),
                            signed_diff: new_sd,
                        })),
                        d_sd as i64,
                        d_fc,
                    );
                }

                // Re-materialize immutable LocalBitDelta only when overlay exceeds threshold
                if new_ov.len() > cfg.overlay_threshold {
                    let mut words = local_delta.words;
                    for &p in new_ov.iter() {
                        words[(p >> 6) as usize] ^= 1u64 << (p & 63);
                    }
                    let ld = LocalBitDelta::from_words(words);
                    return (
                        Some(Arc::new(BitRegion::DenseOverlay {
                            local_delta: ld,
                            overlay: Box::new([]),
                            flip_count: new_fc,
                            signed_diff: new_sd,
                        })),
                        d_sd as i64,
                        d_fc,
                    );
                }

                (
                    Some(Arc::new(BitRegion::DenseOverlay {
                        local_delta: Arc::clone(local_delta),
                        overlay: new_ov,
                        flip_count: new_fc,
                        signed_diff: new_sd,
                    })),
                    d_sd as i64,
                    d_fc,
                )
            }
        }
    }

    /// Computes exact Hamming distance `|Δ_A ⊕ Δ_B|` for a single chunk WITHOUT reading base `S`!
    #[inline]
    fn hamming(a: &Arc<Self>, b: &Arc<Self>) -> u64 {
        if Arc::ptr_eq(a, b) {
            return 0;
        }
        match (a.as_ref(), b.as_ref()) {
            (BitRegion::Sparse { flips: fa, .. }, BitRegion::Sparse { flips: fb, .. }) => {
                let common = sorted_u16_intersect_count(fa, fb);
                (fa.len() + fb.len()) as u64 - 2 * (common as u64)
            }
            (
                BitRegion::Sparse { flips, .. },
                BitRegion::DenseOverlay {
                    local_delta,
                    overlay,
                    flip_count,
                    ..
                },
            )
            | (
                BitRegion::DenseOverlay {
                    local_delta,
                    overlay,
                    flip_count,
                    ..
                },
                BitRegion::Sparse { flips, .. },
            ) => {
                let mut common = 0u64;
                for &p in flips.iter() {
                    if local_delta.get_bit(p) ^ overlay.binary_search(&p).is_ok() {
                        common += 1;
                    }
                }
                (flips.len() as u64) + (*flip_count as u64) - 2 * common
            }
            (
                BitRegion::DenseOverlay {
                    local_delta: la,
                    overlay: oa,
                    ..
                },
                BitRegion::DenseOverlay {
                    local_delta: lb,
                    overlay: ob,
                    ..
                },
            ) => {
                // CK10 BREAKTHROUGH: Shared LocalBitDelta cancels to EXACT ZERO!
                // (L ⊕ o_A) ⊕ (L ⊕ o_B) = o_A ⊕ o_B in O(min(|o_A|, |o_B|))!!
                if Arc::ptr_eq(la, lb) {
                    let common = sorted_u16_intersect_count(oa, ob);
                    return (oa.len() + ob.len()) as u64 - 2 * (common as u64);
                }
                // Different LocalBitDelta: 64 POPCNT words (~25ns) + overlay XOR adjustment!
                let mut xor_words = [0u64; BIT_CHUNK_WORDS];
                for ((dst, &a_w), &b_w) in xor_words.iter_mut().zip(la.words.iter()).zip(lb.words.iter()) {
                    *dst = a_w ^ b_w;
                }
                for &p in oa.iter() {
                    xor_words[(p >> 6) as usize] ^= 1u64 << (p & 63);
                }
                for &p in ob.iter() {
                    xor_words[(p >> 6) as usize] ^= 1u64 << (p & 63);
                }
                let mut pop = 0u64;
                for &w in &xor_words {
                    pop += w.count_ones() as u64;
                }
                pop
            }
        }
    }

    /// Computes exact signed delta contribution `Σ_{i ∈ Δ_c} Q_i · (1 - 2·S_i)` for 1-vs-K search!
    #[inline]
    pub(crate) fn query_delta_dot(&self, s_chunk: &BitChunkBase, q_words: &[u64; BIT_CHUNK_WORDS]) -> i64 {
        match self {
            BitRegion::Sparse { flips, .. } => {
                let mut acc = 0i64;
                for &p in flips.iter() {
                    let w = (p >> 6) as usize;
                    let b = p & 63;
                    if ((q_words[w] >> b) & 1) != 0 {
                        if ((s_chunk.words[w] >> b) & 1) != 0 {
                            acc -= 1;
                        } else {
                            acc += 1;
                        }
                    }
                }
                acc
            }
            BitRegion::DenseOverlay {
                local_delta,
                overlay,
                ..
            } => {
                let mut eff = local_delta.words;
                for &p in overlay.iter() {
                    eff[(p >> 6) as usize] ^= 1u64 << (p & 63);
                }
                let mut add = 0i64;
                let mut rem = 0i64;
                for i in 0..BIT_CHUNK_WORDS {
                    let qd = q_words[i] & eff[i];
                    if qd != 0 {
                        add += (qd & !s_chunk.words[i]).count_ones() as i64;
                        rem += (qd & s_chunk.words[i]).count_ones() as i64;
                    }
                }
                add - rem
            }
        }
    }
}

/// 16-way compressed bitmap trie directory node for `BitDeltaSet`.
/// Maintains exact `signed_diff` and `flip_count` aggregates at EVERY internal/leaf node!
#[derive(Clone, Debug)]
pub(crate) enum BitDirNode {
    Leaf {
        bitmap: u16,
        regions: Box<[Arc<BitRegion>]>,
        signed_diff: i64,
        flip_count: u64,
    },
    Internal {
        bitmap: u16,
        children: Box<[Arc<BitDirNode>]>,
        signed_diff: i64,
        flip_count: u64,
    },
}

impl BitDirNode {
    #[inline]
    pub(crate) fn signed_diff(&self) -> i64 {
        match self {
            BitDirNode::Leaf { signed_diff, .. } => *signed_diff,
            BitDirNode::Internal { signed_diff, .. } => *signed_diff,
        }
    }

    #[inline]
    pub(crate) fn flip_count(&self) -> u64 {
        match self {
            BitDirNode::Leaf { flip_count, .. } => *flip_count,
            BitDirNode::Internal { flip_count, .. } => *flip_count,
        }
    }

    #[inline]
    pub(crate) fn get(&self, cid: u32, shift: u32) -> Option<&Arc<BitRegion>> {
        match self {
            BitDirNode::Leaf { bitmap, regions, .. } => {
                let slot = (cid & 0xF) as u16;
                let bit = 1u16 << slot;
                if (bitmap & bit) == 0 {
                    return None;
                }
                let idx = (bitmap & (bit - 1)).count_ones() as usize;
                Some(&regions[idx])
            }
            BitDirNode::Internal {
                bitmap, children, ..
            } => {
                let slot = ((cid >> shift) & 0xF) as u16;
                let bit = 1u16 << slot;
                if (bitmap & bit) == 0 {
                    return None;
                }
                let idx = (bitmap & (bit - 1)).count_ones() as usize;
                children[idx].get(cid, shift - 4)
            }
        }
    }

    fn new_singleton(cid: u32, shift: u32, reg: Arc<BitRegion>) -> Arc<Self> {
        let sd = reg.signed_diff() as i64;
        let fc = reg.flip_count() as u64;
        if shift == 0 {
            let slot = (cid & 0xF) as u16;
            Arc::new(BitDirNode::Leaf {
                bitmap: 1u16 << slot,
                regions: Box::new([reg]),
                signed_diff: sd,
                flip_count: fc,
            })
        } else {
            let slot = ((cid >> shift) & 0xF) as u16;
            let child = Self::new_singleton(cid, shift - 4, reg);
            Arc::new(BitDirNode::Internal {
                bitmap: 1u16 << slot,
                children: Box::new([child]),
                signed_diff: sd,
                flip_count: fc,
            })
        }
    }

    fn toggle_bit(
        node: Option<&Arc<Self>>,
        cid: u32,
        local: u16,
        base_bit: bool,
        shift: u32,
        cfg: &BitDeltaConfig,
    ) -> (Option<Arc<Self>>, i64, i64, isize) {
        let Some(cur) = node else {
            let reg = BitRegion::single_flip(local, base_bit);
            let sd = reg.signed_diff() as i64;
            let fc = reg.flip_count() as i64;
            return (Some(Self::new_singleton(cid, shift, reg)), sd, fc, 1);
        };

        match cur.as_ref() {
            BitDirNode::Leaf {
                bitmap,
                regions,
                signed_diff,
                flip_count,
            } => {
                let slot = (cid & 0xF) as u16;
                let bit = 1u16 << slot;
                let idx = (bitmap & (bit - 1)).count_ones() as usize;

                if (bitmap & bit) == 0 {
                    let reg = BitRegion::single_flip(local, base_bit);
                    let d_sd = reg.signed_diff() as i64;
                    let d_fc = reg.flip_count() as i64;
                    let mut nr = Vec::with_capacity(regions.len() + 1);
                    nr.extend_from_slice(&regions[..idx]);
                    nr.push(reg);
                    nr.extend_from_slice(&regions[idx..]);
                    return (
                        Some(Arc::new(BitDirNode::Leaf {
                            bitmap: bitmap | bit,
                            regions: nr.into_boxed_slice(),
                            signed_diff: signed_diff + d_sd,
                            flip_count: (*flip_count as i64 + d_fc) as u64,
                        })),
                        d_sd,
                        d_fc,
                        1,
                    );
                }

                let (new_reg_opt, d_sd, d_fc) = BitRegion::toggle_bit(&regions[idx], local, base_bit, cfg);
                match new_reg_opt {
                    None => {
                        let new_bm = bitmap & !bit;
                        if new_bm == 0 {
                            (None, d_sd, d_fc, -1)
                        } else {
                            let mut nr = Vec::with_capacity(regions.len() - 1);
                            nr.extend_from_slice(&regions[..idx]);
                            nr.extend_from_slice(&regions[idx + 1..]);
                            (
                                Some(Arc::new(BitDirNode::Leaf {
                                    bitmap: new_bm,
                                    regions: nr.into_boxed_slice(),
                                    signed_diff: signed_diff + d_sd,
                                    flip_count: (*flip_count as i64 + d_fc) as u64,
                                })),
                                d_sd,
                                d_fc,
                                -1,
                            )
                        }
                    }
                    Some(new_reg) => {
                        let mut nr = regions.to_vec();
                        nr[idx] = new_reg;
                        (
                            Some(Arc::new(BitDirNode::Leaf {
                                bitmap: *bitmap,
                                regions: nr.into_boxed_slice(),
                                signed_diff: signed_diff + d_sd,
                                flip_count: (*flip_count as i64 + d_fc) as u64,
                            })),
                            d_sd,
                            d_fc,
                            0,
                        )
                    }
                }
            }
            BitDirNode::Internal {
                bitmap,
                children,
                signed_diff,
                flip_count,
            } => {
                let slot = ((cid >> shift) & 0xF) as u16;
                let bit = 1u16 << slot;
                let idx = (bitmap & (bit - 1)).count_ones() as usize;

                if (bitmap & bit) == 0 {
                    let reg = BitRegion::single_flip(local, base_bit);
                    let d_sd = reg.signed_diff() as i64;
                    let d_fc = reg.flip_count() as i64;
                    let child = Self::new_singleton(cid, shift - 4, reg);
                    let mut nc = Vec::with_capacity(children.len() + 1);
                    nc.extend_from_slice(&children[..idx]);
                    nc.push(child);
                    nc.extend_from_slice(&children[idx..]);
                    return (
                        Some(Arc::new(BitDirNode::Internal {
                            bitmap: bitmap | bit,
                            children: nc.into_boxed_slice(),
                            signed_diff: signed_diff + d_sd,
                            flip_count: (*flip_count as i64 + d_fc) as u64,
                        })),
                        d_sd,
                        d_fc,
                        1,
                    );
                }

                let (new_ch_opt, d_sd, d_fc, d_ovr) =
                    Self::toggle_bit(Some(&children[idx]), cid, local, base_bit, shift - 4, cfg);
                match new_ch_opt {
                    None => {
                        let new_bm = bitmap & !bit;
                        if new_bm == 0 {
                            (None, d_sd, d_fc, d_ovr)
                        } else {
                            let mut nc = Vec::with_capacity(children.len() - 1);
                            nc.extend_from_slice(&children[..idx]);
                            nc.extend_from_slice(&children[idx + 1..]);
                            (
                                Some(Arc::new(BitDirNode::Internal {
                                    bitmap: new_bm,
                                    children: nc.into_boxed_slice(),
                                    signed_diff: signed_diff + d_sd,
                                    flip_count: (*flip_count as i64 + d_fc) as u64,
                                })),
                                d_sd,
                                d_fc,
                                d_ovr,
                            )
                        }
                    }
                    Some(new_ch) => {
                        let mut nc = children.to_vec();
                        nc[idx] = new_ch;
                        (
                            Some(Arc::new(BitDirNode::Internal {
                                bitmap: *bitmap,
                                children: nc.into_boxed_slice(),
                                signed_diff: signed_diff + d_sd,
                                flip_count: (*flip_count as i64 + d_fc) as u64,
                            })),
                            d_sd,
                            d_fc,
                            d_ovr,
                        )
                    }
                }
            }
        }
    }

    /// Exact Hamming distance `|Δ_A ⊕ Δ_B|` with O(1) Shared-Subtree Cancellation (`Arc::ptr_eq -> 0`)
    /// and O(1) one-sided subtree aggregates (`only_a -> flip_count`, `only_b -> flip_count`)!
    #[inline]
    fn hamming(a: &Arc<Self>, b: &Arc<Self>) -> u64 {
        if Arc::ptr_eq(a, b) {
            return 0;
        }
        match (a.as_ref(), b.as_ref()) {
            (
                BitDirNode::Leaf {
                    bitmap: ba,
                    regions: ra,
                    ..
                },
                BitDirNode::Leaf {
                    bitmap: bb,
                    regions: rb,
                    ..
                },
            ) => {
                let mut acc = 0u64;
                let mut only_a = ba & !bb;
                while only_a != 0 {
                    let bit = only_a.trailing_zeros();
                    only_a &= only_a - 1;
                    let ia = (ba & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += ra[ia].flip_count() as u64;
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += rb[ib].flip_count() as u64;
                }
                let mut common = ba & bb;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += BitRegion::hamming(&ra[ia], &rb[ib]);
                }
                acc
            }
            (
                BitDirNode::Internal {
                    bitmap: ba,
                    children: ca,
                    ..
                },
                BitDirNode::Internal {
                    bitmap: bb,
                    children: cb,
                    ..
                },
            ) => {
                let mut acc = 0u64;
                let mut only_a = ba & !bb;
                while only_a != 0 {
                    let bit = only_a.trailing_zeros();
                    only_a &= only_a - 1;
                    let ia = (ba & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += ca[ia].flip_count();
                }
                let mut only_b = bb & !ba;
                while only_b != 0 {
                    let bit = only_b.trailing_zeros();
                    only_b &= only_b - 1;
                    let ib = (bb & ((1u16 << bit) - 1)).count_ones() as usize;
                    acc += cb[ib].flip_count();
                }
                let mut common = ba & bb;
                while common != 0 {
                    let bit = common.trailing_zeros();
                    common &= common - 1;
                    let mask = (1u16 << bit) - 1;
                    let ia = (ba & mask).count_ones() as usize;
                    let ib = (bb & mask).count_ones() as usize;
                    acc += Self::hamming(&ca[ia], &cb[ib]);
                }
                acc
            }
            _ => unreachable!("mismatched BitDirNode heights"),
        }
    }
}

/// CK10 Bit-Packed Exact Delta-Algebra Persistent Bitset (`BitDeltaSet`).
#[derive(Clone, Debug)]
pub struct BitDeltaSet {
    pub(crate) base_dir: Arc<BitBaseDir>,
    pub(crate) root: Option<Arc<BitDirNode>>,
    pub(crate) overridden_count: usize,
    pub(crate) config: BitDeltaConfig,
}

impl BitDeltaSet {
    fn compute_root_shift(num_chunks: usize) -> u32 {
        let mut shift = 0u32;
        let mut cap = 16usize;
        while cap < num_chunks {
            shift += 4;
            cap <<= 4;
        }
        shift
    }

    /// Creates a `BitDeltaSet` of length `num_bits` from packed `u64` words (LSB-first).
    pub fn from_words_with_config(
        num_bits: usize,
        words: &[u64],
        config: BitDeltaConfig,
    ) -> Self {
        let num_chunks = num_bits.div_ceil(BIT_CHUNK_LEN).max(1);
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut total_pop = 0u64;

        for cid in 0..num_chunks {
            let mut cw = [0u64; BIT_CHUNK_WORDS];
            let w_start = cid * BIT_CHUNK_WORDS;
            let w_end = (w_start + BIT_CHUNK_WORDS).min(words.len());
            if w_start < w_end {
                cw[..w_end - w_start].copy_from_slice(&words[w_start..w_end]);
            }
            // Mask off any trailing bits beyond num_bits in the last chunk
            let chunk_bit_start = cid * BIT_CHUNK_LEN;
            if chunk_bit_start + BIT_CHUNK_LEN > num_bits {
                let valid_bits = num_bits.saturating_sub(chunk_bit_start);
                let full_words = valid_bits / 64;
                let rem_bits = valid_bits % 64;
                if full_words < BIT_CHUNK_WORDS {
                    if rem_bits > 0 {
                        cw[full_words] &= (1u64 << rem_bits) - 1;
                    } else {
                        cw[full_words] = 0;
                    }
                    for w in &mut cw[full_words + 1..] {
                        *w = 0;
                    }
                }
            }
            let cb = BitChunkBase::from_words(cw);
            total_pop += cb.popcount as u64;
            chunks.push(cb);
        }

        let base_dir = Arc::new(BitBaseDir {
            id: NEXT_BIT_BASE_ID.fetch_add(1, AtomicOrdering::Relaxed),
            chunks: chunks.into_boxed_slice(),
            total_popcount: total_pop,
            num_bits,
            root_shift: Self::compute_root_shift(num_chunks),
        });

        Self {
            base_dir,
            root: None,
            overridden_count: 0,
            config,
        }
    }

    pub fn from_words(num_bits: usize, words: &[u64]) -> Self {
        Self::from_words_with_config(num_bits, words, BitDeltaConfig::default())
    }

    pub fn from_ones(num_bits: usize, ones: &[usize]) -> Self {
        let mut words = vec![0u64; num_bits.div_ceil(64)];
        for &idx in ones {
            debug_assert!(idx < num_bits);
            words[idx >> 6] |= 1u64 << (idx & 63);
        }
        Self::from_words(num_bits, &words)
    }

    #[inline]
    pub fn len_bits(&self) -> usize {
        self.base_dir.num_bits
    }

    #[inline]
    pub fn base_id(&self) -> u64 {
        self.base_dir.id
    }

    #[inline]
    pub fn fork(&self) -> Self {
        Self {
            base_dir: Arc::clone(&self.base_dir),
            root: self.root.clone(),
            overridden_count: self.overridden_count,
            config: self.config,
        }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < self.base_dir.num_bits);
        let cid = idx >> BIT_CHUNK_BITS;
        let local = (idx & BIT_CHUNK_MASK) as u16;
        let base_bit = self.base_dir.chunks[cid].get_bit(local);
        let flipped = self
            .root
            .as_ref()
            .and_then(|r| r.get(cid as u32, self.base_dir.root_shift))
            .is_some_and(|reg| reg.is_flipped(local));
        base_bit ^ flipped
    }

    #[inline]
    pub fn flip(&mut self, idx: usize) {
        debug_assert!(idx < self.base_dir.num_bits);
        let cid = (idx >> BIT_CHUNK_BITS) as u32;
        let local = (idx & BIT_CHUNK_MASK) as u16;
        let base_bit = self.base_dir.chunks[cid as usize].get_bit(local);
        let (new_root, _, _, d_ovr) = BitDirNode::toggle_bit(
            self.root.as_ref(),
            cid,
            local,
            base_bit,
            self.base_dir.root_shift,
            &self.config,
        );
        self.root = new_root;
        self.overridden_count = (self.overridden_count as isize + d_ovr) as usize;
    }

    #[inline]
    pub fn set(&mut self, idx: usize, val: bool) {
        if self.get(idx) != val {
            self.flip(idx);
        }
    }

    /// Exact cardinality `|A|` in `O(1)`!
    #[inline]
    pub fn count_ones(&self) -> u64 {
        let sd = self.root.as_ref().map_or(0i64, |r| r.signed_diff());
        (self.base_dir.total_popcount as i64 + sd) as u64
    }

    /// Exact symmetric difference / Hamming distance `|A ⊕ B|` WITHOUT reading base `S`!
    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u64 {
        debug_assert_eq!(self.base_dir.num_bits, other.base_dir.num_bits);
        if self.base_dir.id == other.base_dir.id {
            return match (&self.root, &other.root) {
                (None, None) => 0,
                (Some(a), None) => a.flip_count(),
                (None, Some(b)) => b.flip_count(),
                (Some(a), Some(b)) => BitDirNode::hamming(a, b),
            };
        }
        // Cross-base fallback: direct word XOR over chunks
        let mut total = 0u64;
        for cid in 0..self.base_dir.chunks.len() {
            let wa = self.materialize_chunk_words(cid);
            let wb = other.materialize_chunk_words(cid);
            for i in 0..BIT_CHUNK_WORDS {
                total += (wa[i] ^ wb[i]).count_ones() as u64;
            }
        }
        total
    }

    /// Exact intersection cardinality `|A ∩ B| = (|A| + |B| - |A ⊕ B|) / 2`!
    #[inline]
    pub fn intersection_count(&self, other: &Self) -> u64 {
        let ca = self.count_ones();
        let cb = other.count_ones();
        let ham = self.hamming_distance(other);
        (ca + cb - ham) / 2
    }

    /// Exact union cardinality `|A ∪ B| = (|A| + |B| + |A ⊕ B|) / 2`!
    #[inline]
    pub fn union_count(&self, other: &Self) -> u64 {
        let ca = self.count_ones();
        let cb = other.count_ones();
        let ham = self.hamming_distance(other);
        (ca + cb + ham) / 2
    }

    /// Exact Jaccard similarity `|A ∩ B| / |A ∪ B|` (returns `1.0` if both sets are empty).
    #[inline]
    pub fn jaccard(&self, other: &Self) -> f64 {
        let ca = self.count_ones();
        let cb = other.count_ones();
        let ham = self.hamming_distance(other);
        let union = (ca + cb + ham) / 2;
        if union == 0 {
            return 1.0;
        }
        let inter = (ca + cb - ham) / 2;
        (inter as f64) / (union as f64)
    }

    #[inline]
    pub(crate) fn materialize_chunk_words(&self, cid: usize) -> [u64; BIT_CHUNK_WORDS] {
        let mut w = self.base_dir.chunks[cid].words;
        if let Some(reg) = self
            .root
            .as_ref()
            .and_then(|r| r.get(cid as u32, self.base_dir.root_shift))
        {
            match reg.as_ref() {
                BitRegion::Sparse { flips, .. } => {
                    for &p in flips.iter() {
                        w[(p >> 6) as usize] ^= 1u64 << (p & 63);
                    }
                }
                BitRegion::DenseOverlay {
                    local_delta,
                    overlay,
                    ..
                } => {
                    for (dst, &lw) in w.iter_mut().zip(local_delta.words.iter()) {
                        *dst ^= lw;
                    }
                    for &p in overlay.iter() {
                        w[(p >> 6) as usize] ^= 1u64 << (p & 63);
                    }
                }
            }
        }
        w
    }

    /// Materializes the entire bitset into packed `u64` words.
    pub fn to_words(&self) -> Vec<u64> {
        let total_words = self.base_dir.num_bits.div_ceil(64);
        let mut out = vec![0u64; total_words];
        for cid in 0..self.base_dir.chunks.len() {
            let cw = self.materialize_chunk_words(cid);
            let start = cid * BIT_CHUNK_WORDS;
            let end = (start + BIT_CHUNK_WORDS).min(total_words);
            if start < end {
                out[start..end].copy_from_slice(&cw[..end - start]);
            }
        }
        out
    }
}

// =================================================================================================
// CK10-B: DAG-Memoized 1-vs-K Exact Jaccard / Intersection Search (`BitBatchEngine`)
// =================================================================================================

#[derive(Clone, Copy, Debug)]
pub struct BitTopKHit {
    pub index: usize,
    pub score: f64,
}

#[derive(Clone, Copy)]
struct MinBitScore(BitTopKHit);
impl PartialEq for MinBitScore {
    fn eq(&self, other: &Self) -> bool {
        self.0.score == other.0.score && self.0.index == other.0.index
    }
}
impl Eq for MinBitScore {}
impl PartialOrd for MinBitScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinBitScore {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.index.cmp(&other.0.index))
    }
}

struct BitQueryMemo {
    dir_memo: FxHashMap<usize, i64>,
    reg_memo: FxHashMap<usize, i64>,
}

impl BitQueryMemo {
    fn new() -> Self {
        Self {
            dir_memo: fx_hashmap(),
            reg_memo: fx_hashmap(),
        }
    }

    #[inline]
    fn eval_region(
        &mut self,
        reg: &Arc<BitRegion>,
        s_chunk: &BitChunkBase,
        q_chunk: &[u64; BIT_CHUNK_WORDS],
    ) -> i64 {
        let ptr = Arc::as_ptr(reg) as usize;
        if let Some(&v) = self.reg_memo.get(&ptr) {
            return v;
        }
        let v = reg.query_delta_dot(s_chunk, q_chunk);
        self.reg_memo.insert(ptr, v);
        v
    }

    fn eval_dir(
        &mut self,
        node: &Arc<BitDirNode>,
        s_chunks: &[Arc<BitChunkBase>],
        q_chunks: &[[u64; BIT_CHUNK_WORDS]],
        shift: u32,
        prefix: u32,
    ) -> i64 {
        let ptr = Arc::as_ptr(node) as usize;
        if let Some(&v) = self.dir_memo.get(&ptr) {
            return v;
        }
        let v = match node.as_ref() {
            BitDirNode::Leaf {
                bitmap, regions, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0i64;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    let cid = (prefix | bit) as usize;
                    acc += self.eval_region(&regions[idx], &s_chunks[cid], &q_chunks[cid]);
                    idx += 1;
                }
                acc
            }
            BitDirNode::Internal {
                bitmap, children, ..
            } => {
                let mut bm = *bitmap;
                let mut idx = 0usize;
                let mut acc = 0i64;
                let child_shift = shift - 4;
                while bm != 0 {
                    let bit = bm.trailing_zeros();
                    bm &= bm - 1;
                    acc += self.eval_dir(
                        &children[idx],
                        s_chunks,
                        q_chunks,
                        child_shift,
                        prefix | (bit << shift),
                    );
                    idx += 1;
                }
                acc
            }
        };
        self.dir_memo.insert(ptr, v);
        v
    }
}

/// DAG-Memoized 1-vs-K Exact Bitset Intersection & Top-K Jaccard Search Engine.
pub struct BitBatchEngine;

impl BitBatchEngine {
    fn pack_query_chunks(num_bits: usize, query_words: &[u64]) -> (Vec<[u64; BIT_CHUNK_WORDS]>, u64) {
        let num_chunks = num_bits.div_ceil(BIT_CHUNK_LEN).max(1);
        let mut q_chunks = vec![[0u64; BIT_CHUNK_WORDS]; num_chunks];
        let mut q_pop = 0u64;
        for (cid, qc) in q_chunks.iter_mut().enumerate() {
            let w_start = cid * BIT_CHUNK_WORDS;
            let w_end = (w_start + BIT_CHUNK_WORDS).min(query_words.len());
            if w_start < w_end {
                qc[..w_end - w_start].copy_from_slice(&query_words[w_start..w_end]);
            }
            for &w in qc.iter() {
                q_pop += w.count_ones() as u64;
            }
        }
        (q_chunks, q_pop)
    }

    fn base_intersection(q_chunks: &[[u64; BIT_CHUNK_WORDS]], s_chunks: &[Arc<BitChunkBase>]) -> u64 {
        let mut acc = 0u64;
        for (qc, sc) in q_chunks.iter().zip(s_chunks.iter()) {
            for (&qw, &sw) in qc.iter().zip(sc.words.iter()) {
                acc += (qw & sw).count_ones() as u64;
            }
        }
        acc
    }

    /// Computes exact `|Q ∩ V_j|` for ALL `j in 0..versions.len()`, memoizing every shared DAG node.
    pub fn score_all_intersection(query_words: &[u64], versions: &[&BitDeltaSet]) -> Vec<u64> {
        if versions.is_empty() {
            return Vec::new();
        }
        let num_bits = versions[0].len_bits();
        let (q_chunks, _) = Self::pack_query_chunks(num_bits, query_words);
        let mut base_inters: FxHashMap<u64, u64> = fx_hashmap();
        let mut memo = BitQueryMemo::new();
        let mut out = Vec::with_capacity(versions.len());

        for &v in versions {
            let bid = v.base_id();
            let base_i = *base_inters
                .entry(bid)
                .or_insert_with(|| Self::base_intersection(&q_chunks, &v.base_dir.chunks));
            let delta = match &v.root {
                Some(r) => memo.eval_dir(r, &v.base_dir.chunks, &q_chunks, v.base_dir.root_shift, 0),
                None => 0,
            };
            out.push((base_i as i64 + delta) as u64);
        }
        out
    }

    /// Exact 100%-recall Top-K Jaccard search against an arbitrary external bitset query `Q`.
    pub fn top_k_jaccard(
        query_words: &[u64],
        versions: &[&BitDeltaSet],
        k: usize,
        num_threads: usize,
    ) -> Vec<BitTopKHit> {
        let n = versions.len();
        if k == 0 || n == 0 {
            return Vec::new();
        }
        let num_bits = versions[0].len_bits();
        let (q_chunks, q_pop) = Self::pack_query_chunks(num_bits, query_words);

        let mut base_inters: FxHashMap<u64, u64> = fx_hashmap();
        for &v in versions {
            let bid = v.base_id();
            base_inters
                .entry(bid)
                .or_insert_with(|| Self::base_intersection(&q_chunks, &v.base_dir.chunks));
        }

        let threads = num_threads.max(1).min(n);
        let inters: Vec<u64> = if threads == 1 {
            let mut memo = BitQueryMemo::new();
            versions
                .iter()
                .map(|&v| {
                    let bi = base_inters[&v.base_id()];
                    let d = match &v.root {
                        Some(r) => memo.eval_dir(r, &v.base_dir.chunks, &q_chunks, v.base_dir.root_shift, 0),
                        None => 0,
                    };
                    (bi as i64 + d) as u64
                })
                .collect()
        } else {
            let chunk_len = n.div_ceil(threads);
            let mut out = vec![0u64; n];
            std::thread::scope(|scope| {
                let bi_ref = &base_inters;
                let qc_ref = &q_chunks;
                for (ti, out_slice) in out.chunks_mut(chunk_len).enumerate() {
                    let start = ti * chunk_len;
                    let end = (start + out_slice.len()).min(n);
                    let ver_slice = &versions[start..end];
                    scope.spawn(move || {
                        let mut memo = BitQueryMemo::new();
                        for (slot, &v) in out_slice.iter_mut().zip(ver_slice.iter()) {
                            let bi = bi_ref[&v.base_id()];
                            let d = match &v.root {
                                Some(r) => memo.eval_dir(r, &v.base_dir.chunks, qc_ref, v.base_dir.root_shift, 0),
                                None => 0,
                            };
                            *slot = (bi as i64 + d) as u64;
                        }
                    });
                }
            });
            out
        };

        let mut heap: BinaryHeap<MinBitScore> = BinaryHeap::with_capacity(k + 1);
        for (idx, (&inter, &v)) in inters.iter().zip(versions.iter()).enumerate() {
            let union = q_pop + v.count_ones() - inter;
            let score = if union == 0 {
                1.0
            } else {
                (inter as f64) / (union as f64)
            };
            if heap.len() < k {
                heap.push(MinBitScore(BitTopKHit { index: idx, score }));
            } else if let Some(&MinBitScore(min_hit)) = heap.peek()
                && (score > min_hit.score || (score == min_hit.score && idx < min_hit.index))
            {
                heap.pop();
                heap.push(MinBitScore(BitTopKHit { index: idx, score }));
            }
        }
        let mut res: Vec<BitTopKHit> = heap.into_iter().map(|m| m.0).collect();
        res.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
        res
    }
}

// =================================================================================================
// Strong Competitor #1: Flat Dense Bitset Oracle (`DenseBitset`)
// =================================================================================================

#[derive(Clone, Debug)]
pub struct DenseBitset {
    num_bits: usize,
    words: Vec<u64>,
    popcount: u64,
}

impl DenseBitset {
    pub fn from_words(num_bits: usize, words: &[u64]) -> Self {
        let n_words = num_bits.div_ceil(64);
        let mut w = vec![0u64; n_words];
        let copy = words.len().min(n_words);
        w[..copy].copy_from_slice(&words[..copy]);
        if num_bits % 64 != 0 && n_words > 0 {
            w[n_words - 1] &= (1u64 << (num_bits % 64)) - 1;
        }
        let popcount: u64 = w.iter().map(|x| x.count_ones() as u64).sum();
        Self {
            num_bits,
            words: w,
            popcount,
        }
    }

    #[inline]
    pub fn len_bits(&self) -> usize {
        self.num_bits
    }

    #[inline]
    pub fn fork(&self) -> Self {
        self.clone()
    }

    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    pub fn flip(&mut self, idx: usize) {
        let mask = 1u64 << (idx & 63);
        let w = &mut self.words[idx >> 6];
        if (*w & mask) != 0 {
            *w &= !mask;
            self.popcount -= 1;
        } else {
            *w |= mask;
            self.popcount += 1;
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize, val: bool) {
        if self.get(idx) != val {
            self.flip(idx);
        }
    }

    #[inline]
    pub fn count_ones(&self) -> u64 {
        self.popcount
    }

    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u64 {
        self.words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| (a ^ b).count_ones() as u64)
            .sum()
    }

    #[inline]
    pub fn intersection_count(&self, other: &Self) -> u64 {
        self.words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| (a & b).count_ones() as u64)
            .sum()
    }

    #[inline]
    pub fn jaccard(&self, other: &Self) -> f64 {
        let inter = self.intersection_count(other);
        let union = self.popcount + other.popcount - inter;
        if union == 0 { 1.0 } else { (inter as f64) / (union as f64) }
    }
}

// =================================================================================================
// Strong Competitor #2: Persistent Copy-on-Write Roaring Bitmap (`RoaringCowBitmap`)
// =================================================================================================
// Standard 16-bit container Roaring Bitmap (Chambi et al., 2016) with Copy-on-Write `Arc` sharing:
// - Top-level sorted `(high16: u16, container: Arc<RoaringContainer>)`
// - Each 65,536-bit container switches at 4096 ones between:
//     * `Array(Box<[u16]>)` (<= 4096 ones, <= 8 KiB)
//     * `Bitmap(Box<[u64; 1024]>, u32)` (> 4096 ones, 8 KiB)
// - Structural sharing via `Arc::ptr_eq` on `fork()` & query shortcut!

const ROARING_ARRAY_MAX: usize = 4096;
const ROARING_BITMAP_WORDS: usize = 1024; // 65,536 bits = 8 KiB

#[derive(Clone, Debug)]
enum RoaringContainer {
    Array(Box<[u16]>),
    Bitmap(Box<[u64; ROARING_BITMAP_WORDS]>, u32),
}

impl RoaringContainer {
    #[inline]
    fn card(&self) -> u64 {
        match self {
            RoaringContainer::Array(a) => a.len() as u64,
            RoaringContainer::Bitmap(_, c) => *c as u64,
        }
    }

    #[inline]
    fn get(&self, lo: u16) -> bool {
        match self {
            RoaringContainer::Array(a) => a.binary_search(&lo).is_ok(),
            RoaringContainer::Bitmap(bm, _) => ((bm[(lo >> 6) as usize] >> (lo & 63)) & 1) != 0,
        }
    }

    fn toggle(&self, lo: u16) -> (Option<Arc<Self>>, i64) {
        match self {
            RoaringContainer::Array(arr) => {
                let (next, added) = toggle_sorted_u16(arr, lo);
                let delta = if added { 1 } else { -1 };
                if next.is_empty() {
                    return (None, delta);
                }
                if next.len() > ROARING_ARRAY_MAX {
                    let mut bm = Box::new([0u64; ROARING_BITMAP_WORDS]);
                    for &x in next.iter() {
                        bm[(x >> 6) as usize] |= 1u64 << (x & 63);
                    }
                    return (Some(Arc::new(RoaringContainer::Bitmap(bm, next.len() as u32))), delta);
                }
                (Some(Arc::new(RoaringContainer::Array(next))), delta)
            }
            RoaringContainer::Bitmap(bm, card) => {
                let mut nbm = bm.clone();
                let w = (lo >> 6) as usize;
                let mask = 1u64 << (lo & 63);
                let (new_card, delta) = if (nbm[w] & mask) != 0 {
                    nbm[w] &= !mask;
                    (card - 1, -1i64)
                } else {
                    nbm[w] |= mask;
                    (card + 1, 1i64)
                };
                if new_card == 0 {
                    return (None, delta);
                }
                if (new_card as usize) <= ROARING_ARRAY_MAX {
                    let mut arr = Vec::with_capacity(new_card as usize);
                    for (wi, &word) in nbm.iter().enumerate() {
                        let mut x = word;
                        let base = (wi << 6) as u16;
                        while x != 0 {
                            arr.push(base + x.trailing_zeros() as u16);
                            x &= x - 1;
                        }
                    }
                    return (Some(Arc::new(RoaringContainer::Array(arr.into_boxed_slice()))), delta);
                }
                (Some(Arc::new(RoaringContainer::Bitmap(nbm, new_card))), delta)
            }
        }
    }

    #[inline]
    fn intersection_count(a: &Arc<Self>, b: &Arc<Self>) -> u64 {
        if Arc::ptr_eq(a, b) {
            return a.card();
        }
        match (a.as_ref(), b.as_ref()) {
            (RoaringContainer::Array(aa), RoaringContainer::Array(ab)) => {
                sorted_u16_intersect_count(aa, ab) as u64
            }
            (RoaringContainer::Array(arr), RoaringContainer::Bitmap(bm, _))
            | (RoaringContainer::Bitmap(bm, _), RoaringContainer::Array(arr)) => {
                let mut c = 0u64;
                for &x in arr.iter() {
                    if ((bm[(x >> 6) as usize] >> (x & 63)) & 1) != 0 {
                        c += 1;
                    }
                }
                c
            }
            (RoaringContainer::Bitmap(ba, _), RoaringContainer::Bitmap(bb, _)) => {
                let mut c = 0u64;
                for i in 0..ROARING_BITMAP_WORDS {
                    c += (ba[i] & bb[i]).count_ones() as u64;
                }
                c
            }
        }
    }
}

/// Persistent Copy-on-Write Roaring Bitmap (16-bit containers with `Arc` structural sharing).
#[derive(Clone, Debug)]
pub struct RoaringCowBitmap {
    keys: Box<[u16]>,
    containers: Box<[Arc<RoaringContainer>]>,
    popcount: u64,
}

impl RoaringCowBitmap {
    pub fn from_words(num_bits: usize, words: &[u64]) -> Self {
        let num_containers = num_bits.div_ceil(65_536);
        let mut keys = Vec::new();
        let mut containers = Vec::new();
        let mut total = 0u64;

        for hi in 0..num_containers {
            let w_start = hi * ROARING_BITMAP_WORDS;
            let w_end = (w_start + ROARING_BITMAP_WORDS).min(words.len());
            if w_start >= w_end {
                break;
            }
            let mut bm = Box::new([0u64; ROARING_BITMAP_WORDS]);
            bm[..w_end - w_start].copy_from_slice(&words[w_start..w_end]);
            let end_bit = (hi + 1) * 65_536;
            if end_bit > num_bits {
                let valid = num_bits.saturating_sub(hi * 65_536);
                let fw = valid / 64;
                let rb = valid % 64;
                if fw < ROARING_BITMAP_WORDS {
                    if rb > 0 { bm[fw] &= (1u64 << rb) - 1; } else { bm[fw] = 0; }
                    for x in &mut bm[fw + 1..] { *x = 0; }
                }
            }
            let card: u32 = bm.iter().map(|x| x.count_ones()).sum();
            if card == 0 {
                continue;
            }
            total += card as u64;
            keys.push(hi as u16);
            if (card as usize) <= ROARING_ARRAY_MAX {
                let mut arr = Vec::with_capacity(card as usize);
                for (wi, &word) in bm.iter().enumerate() {
                    let mut x = word;
                    let base = (wi << 6) as u16;
                    while x != 0 {
                        arr.push(base + x.trailing_zeros() as u16);
                        x &= x - 1;
                    }
                }
                containers.push(Arc::new(RoaringContainer::Array(arr.into_boxed_slice())));
            } else {
                containers.push(Arc::new(RoaringContainer::Bitmap(bm, card)));
            }
        }
        Self {
            keys: keys.into_boxed_slice(),
            containers: containers.into_boxed_slice(),
            popcount: total,
        }
    }

    #[inline]
    pub fn fork(&self) -> Self {
        self.clone()
    }

    #[inline]
    pub fn count_ones(&self) -> u64 {
        self.popcount
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        let hi = (idx >> 16) as u16;
        let lo = (idx & 0xFFFF) as u16;
        match self.keys.binary_search(&hi) {
            Ok(p) => self.containers[p].get(lo),
            Err(_) => false,
        }
    }

    pub fn flip(&mut self, idx: usize) {
        let hi = (idx >> 16) as u16;
        let lo = (idx & 0xFFFF) as u16;
        match self.keys.binary_search(&hi) {
            Ok(p) => {
                let (next_opt, delta) = self.containers[p].toggle(lo);
                self.popcount = (self.popcount as i64 + delta) as u64;
                match next_opt {
                    None => {
                        let mut nk = Vec::with_capacity(self.keys.len() - 1);
                        nk.extend_from_slice(&self.keys[..p]);
                        nk.extend_from_slice(&self.keys[p + 1..]);
                        let mut nc = Vec::with_capacity(self.containers.len() - 1);
                        nc.extend_from_slice(&self.containers[..p]);
                        nc.extend_from_slice(&self.containers[p + 1..]);
                        self.keys = nk.into_boxed_slice();
                        self.containers = nc.into_boxed_slice();
                    }
                    Some(c) => {
                        let mut nc = self.containers.to_vec();
                        nc[p] = c;
                        self.containers = nc.into_boxed_slice();
                    }
                }
            }
            Err(p) => {
                let c = Arc::new(RoaringContainer::Array(Box::new([lo])));
                let mut nk = Vec::with_capacity(self.keys.len() + 1);
                nk.extend_from_slice(&self.keys[..p]);
                nk.push(hi);
                nk.extend_from_slice(&self.keys[p..]);
                let mut nc = Vec::with_capacity(self.containers.len() + 1);
                nc.extend_from_slice(&self.containers[..p]);
                nc.push(c);
                nc.extend_from_slice(&self.containers[p..]);
                self.keys = nk.into_boxed_slice();
                self.containers = nc.into_boxed_slice();
                self.popcount += 1;
            }
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize, val: bool) {
        if self.get(idx) != val {
            self.flip(idx);
        }
    }

    pub fn intersection_count(&self, other: &Self) -> u64 {
        let mut i = 0usize;
        let mut j = 0usize;
        let mut acc = 0u64;
        while i < self.keys.len() && j < other.keys.len() {
            let ka = self.keys[i];
            let kb = other.keys[j];
            if ka == kb {
                acc += RoaringContainer::intersection_count(&self.containers[i], &other.containers[j]);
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
    pub fn hamming_distance(&self, other: &Self) -> u64 {
        let inter = self.intersection_count(other);
        self.popcount + other.popcount - 2 * inter
    }

    #[inline]
    pub fn jaccard(&self, other: &Self) -> f64 {
        let inter = self.intersection_count(other);
        let union = self.popcount + other.popcount - inter;
        if union == 0 { 1.0 } else { (inter as f64) / (union as f64) }
    }
}
