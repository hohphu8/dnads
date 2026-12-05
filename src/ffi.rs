//! Zero-dependency C-ABI (`cdylib`) bindings for DNADS v1.1.
//!
//! Enables calling `AdaptiveV2`, `LineageBridge`, `BatchSearchEngine`, `BitDeltaSet`,
//! `BitBatchEngine`, and DAG snapshot persistence from Python (`ctypes` / NumPy), C, C++, Go,
//! or any language with a C FFI.
//!
//! # Safety
//! All pointer arguments must be valid and non-null unless explicitly documented otherwise.
//! Handles returned by `*_from_*`, `*_fork`, `*_new`, `*_rebase`, and `*_take` must be freed
//! exactly once using their matching `*_free` function.

#![allow(clippy::missing_safety_doc)]

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::slice;

use crate::adaptive_v2::AdaptiveV2;
use crate::batch::BatchSearchEngine;
use crate::bitset::{BitBatchEngine, BitDeltaSet};
use crate::lineage::LineageBridge;
use crate::storage::{load_adaptive_v2_snapshot, save_adaptive_v2_snapshot};
use crate::AlgebraVec;

// =================================================================================================
// AdaptiveV2 FFI
// =================================================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_from_slice(data: *const f32, len: usize) -> *mut AdaptiveV2 {
    if data.is_null() || len == 0 {
        return std::ptr::null_mut();
    }
    let slice = unsafe { slice::from_raw_parts(data, len) };
    Box::into_raw(Box::new(AdaptiveV2::from_slice(slice)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_fork(v: *const AdaptiveV2) -> *mut AdaptiveV2 {
    let Some(v) = (unsafe { v.as_ref() }) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(v.fork()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_free(v: *mut AdaptiveV2) {
    if !v.is_null() {
        unsafe { drop(Box::from_raw(v)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_len(v: *const AdaptiveV2) -> usize {
    unsafe { v.as_ref() }.map_or(0, |x| x.len())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_get(v: *const AdaptiveV2, idx: usize) -> f32 {
    let Some(v) = (unsafe { v.as_ref() }) else {
        return f32::NAN;
    };
    if idx >= v.len() {
        return f32::NAN;
    }
    v.get(idx)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_set(v: *mut AdaptiveV2, idx: usize, val: f32) {
    if let Some(v) = unsafe { v.as_mut() }
        && idx < v.len()
    {
        v.set(idx, val);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_set_batch(
    v: *mut AdaptiveV2,
    indices: *const usize,
    vals: *const f32,
    count: usize,
) {
    let Some(v) = (unsafe { v.as_mut() }) else {
        return;
    };
    if indices.is_null() || vals.is_null() || count == 0 {
        return;
    }
    let idxs = unsafe { slice::from_raw_parts(indices, count) };
    let vs = unsafe { slice::from_raw_parts(vals, count) };
    let dim = v.len();
    for (&i, &val) in idxs.iter().zip(vs.iter()) {
        if i < dim {
            v.set(i, val);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_dot(a: *const AdaptiveV2, b: *const AdaptiveV2) -> f64 {
    match (unsafe { a.as_ref() }, unsafe { b.as_ref() }) {
        (Some(a), Some(b)) => a.dot(b),
        _ => f64::NAN,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_distance_squared(
    a: *const AdaptiveV2,
    b: *const AdaptiveV2,
) -> f64 {
    match (unsafe { a.as_ref() }, unsafe { b.as_ref() }) {
        (Some(a), Some(b)) => a.distance_squared(b),
        _ => f64::NAN,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_cosine(a: *const AdaptiveV2, b: *const AdaptiveV2) -> f64 {
    match (unsafe { a.as_ref() }, unsafe { b.as_ref() }) {
        (Some(a), Some(b)) => a.cosine(b),
        _ => f64::NAN,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_norm_sq(v: *const AdaptiveV2) -> f64 {
    unsafe { v.as_ref() }.map_or(f64::NAN, |x| x.norm_sq())
}

// =================================================================================================
// LineageBridge FFI (Multi-Hop Cross-Base)
// =================================================================================================

#[unsafe(no_mangle)]
pub extern "C" fn dnads_bridge_new(max_dense_bridges: usize) -> *mut LineageBridge {
    Box::into_raw(Box::new(LineageBridge::new(max_dense_bridges)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bridge_free(b: *mut LineageBridge) {
    if !b.is_null() {
        unsafe { drop(Box::from_raw(b)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bridge_rebase(
    bridge: *mut LineageBridge,
    version: *const AdaptiveV2,
) -> *mut AdaptiveV2 {
    match (unsafe { bridge.as_mut() }, unsafe { version.as_ref() }) {
        (Some(b), Some(v)) => Box::into_raw(Box::new(b.rebase_with_bridge(v))),
        _ => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bridge_dot(
    bridge: *mut LineageBridge,
    a: *const AdaptiveV2,
    b: *const AdaptiveV2,
) -> f64 {
    match (
        unsafe { bridge.as_mut() },
        unsafe { a.as_ref() },
        unsafe { b.as_ref() },
    ) {
        (Some(br), Some(a), Some(b)) => br.dot(a, b),
        _ => f64::NAN,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bridge_distance_squared(
    bridge: *mut LineageBridge,
    a: *const AdaptiveV2,
    b: *const AdaptiveV2,
) -> f64 {
    match (
        unsafe { bridge.as_mut() },
        unsafe { a.as_ref() },
        unsafe { b.as_ref() },
    ) {
        (Some(br), Some(a), Some(b)) => br.distance_squared(a, b),
        _ => f64::NAN,
    }
}

// =================================================================================================
// BatchSearchEngine FFI (1-vs-K Exact Top-K Cosine, Exact Centroid, Exact Gram Matrix)
// =================================================================================================

unsafe fn collect_v2_refs<'a>(
    versions: *const *const AdaptiveV2,
    n_versions: usize,
) -> Option<Vec<&'a AdaptiveV2>> {
    if versions.is_null() || n_versions == 0 {
        return None;
    }
    let ptrs = unsafe { slice::from_raw_parts(versions, n_versions) };
    let mut out = Vec::with_capacity(n_versions);
    for &p in ptrs {
        let r = unsafe { p.as_ref() }?;
        out.push(r);
    }
    Some(out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_batch_top_k_cosine(
    query: *const f32,
    dim: usize,
    versions: *const *const AdaptiveV2,
    n_versions: usize,
    k: usize,
    num_threads: usize,
    out_indices: *mut usize,
    out_scores: *mut f64,
) -> usize {
    if query.is_null() || out_indices.is_null() || out_scores.is_null() || k == 0 {
        return 0;
    }
    let Some(refs) = (unsafe { collect_v2_refs(versions, n_versions) }) else {
        return 0;
    };
    let q = unsafe { slice::from_raw_parts(query, dim) };
    let hits = if num_threads <= 1 {
        BatchSearchEngine::top_k_cosine(q, &refs, k)
    } else {
        BatchSearchEngine::top_k_cosine_parallel(q, &refs, k, num_threads)
    };
    let out_i = unsafe { slice::from_raw_parts_mut(out_indices, hits.len()) };
    let out_s = unsafe { slice::from_raw_parts_mut(out_scores, hits.len()) };
    for (pos, h) in hits.iter().enumerate() {
        out_i[pos] = h.index;
        out_s[pos] = h.score;
    }
    hits.len()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_batch_exact_centroid(
    versions: *const *const AdaptiveV2,
    n_versions: usize,
    out_buf: *mut f32,
    dim: usize,
) -> i32 {
    if out_buf.is_null() {
        return -1;
    }
    let Some(refs) = (unsafe { collect_v2_refs(versions, n_versions) }) else {
        return -1;
    };
    if refs[0].len() != dim {
        return -2;
    }
    let c = BatchSearchEngine::exact_centroid(&refs);
    let out = unsafe { slice::from_raw_parts_mut(out_buf, dim) };
    out.copy_from_slice(&c);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_batch_exact_gram(
    versions: *const *const AdaptiveV2,
    n_versions: usize,
    out_gram: *mut f64,
) -> i32 {
    if out_gram.is_null() {
        return -1;
    }
    let Some(refs) = (unsafe { collect_v2_refs(versions, n_versions) }) else {
        return -1;
    };
    let gram = BatchSearchEngine::exact_gram_matrix(&refs);
    let out = unsafe { slice::from_raw_parts_mut(out_gram, gram.len()) };
    out.copy_from_slice(&gram);
    0
}

// =================================================================================================
// BitDeltaSet & BitBatchEngine FFI
// =================================================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_from_words(
    num_bits: usize,
    words: *const u64,
    n_words: usize,
) -> *mut BitDeltaSet {
    let w = if words.is_null() || n_words == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(words, n_words) }
    };
    Box::into_raw(Box::new(BitDeltaSet::from_words(num_bits, w)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_fork(b: *const BitDeltaSet) -> *mut BitDeltaSet {
    let Some(b) = (unsafe { b.as_ref() }) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(b.fork()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_free(b: *mut BitDeltaSet) {
    if !b.is_null() {
        unsafe { drop(Box::from_raw(b)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_flip(b: *mut BitDeltaSet, idx: usize) {
    if let Some(b) = unsafe { b.as_mut() }
        && idx < b.len_bits()
    {
        b.flip(idx);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_set(b: *mut BitDeltaSet, idx: usize, val: u8) {
    if let Some(b) = unsafe { b.as_mut() }
        && idx < b.len_bits()
    {
        b.set(idx, val != 0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_get(b: *const BitDeltaSet, idx: usize) -> u8 {
    match unsafe { b.as_ref() } {
        Some(b) if idx < b.len_bits() => u8::from(b.get(idx)),
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_count_ones(b: *const BitDeltaSet) -> u64 {
    unsafe { b.as_ref() }.map_or(0, |x| x.count_ones())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_hamming(
    a: *const BitDeltaSet,
    b: *const BitDeltaSet,
) -> u64 {
    match (unsafe { a.as_ref() }, unsafe { b.as_ref() }) {
        (Some(a), Some(b)) => a.hamming_distance(b),
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_intersection(
    a: *const BitDeltaSet,
    b: *const BitDeltaSet,
) -> u64 {
    match (unsafe { a.as_ref() }, unsafe { b.as_ref() }) {
        (Some(a), Some(b)) => a.intersection_count(b),
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_jaccard(
    a: *const BitDeltaSet,
    b: *const BitDeltaSet,
) -> f64 {
    match (unsafe { a.as_ref() }, unsafe { b.as_ref() }) {
        (Some(a), Some(b)) => a.jaccard(b),
        _ => f64::NAN,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_bitset_top_k_jaccard(
    q_words: *const u64,
    n_words: usize,
    versions: *const *const BitDeltaSet,
    n_versions: usize,
    k: usize,
    num_threads: usize,
    out_indices: *mut usize,
    out_scores: *mut f64,
) -> usize {
    if q_words.is_null() || versions.is_null() || out_indices.is_null() || out_scores.is_null() || n_versions == 0 || k == 0 {
        return 0;
    }
    let ptrs = unsafe { slice::from_raw_parts(versions, n_versions) };
    let mut refs = Vec::with_capacity(n_versions);
    for &p in ptrs {
        let Some(r) = (unsafe { p.as_ref() }) else {
            return 0;
        };
        refs.push(r);
    }
    let qw = unsafe { slice::from_raw_parts(q_words, n_words) };
    let hits = BitBatchEngine::top_k_jaccard(qw, &refs, k, num_threads);
    let out_i = unsafe { slice::from_raw_parts_mut(out_indices, hits.len()) };
    let out_s = unsafe { slice::from_raw_parts_mut(out_scores, hits.len()) };
    for (pos, h) in hits.iter().enumerate() {
        out_i[pos] = h.index;
        out_s[pos] = h.score;
    }
    hits.len()
}

// =================================================================================================
// CK11 DAG Snapshot Save / Load FFI
// =================================================================================================

pub struct LoadedV2Batch {
    items: Vec<Option<AdaptiveV2>>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_save_snapshot(
    versions: *const *const AdaptiveV2,
    n_versions: usize,
    path_utf8: *const u8,
    path_len: usize,
) -> i64 {
    if path_utf8.is_null() || path_len == 0 {
        return -1;
    }
    let Some(refs) = (unsafe { collect_v2_refs(versions, n_versions) }) else {
        return -1;
    };
    let path_bytes = unsafe { slice::from_raw_parts(path_utf8, path_len) };
    let Ok(path) = std::str::from_utf8(path_bytes) else {
        return -2;
    };
    let Ok(f) = File::create(path) else {
        return -3;
    };
    match save_adaptive_v2_snapshot(&refs, BufWriter::new(f)) {
        Ok(st) => st.bytes_written as i64,
        Err(_) => -4,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_v2_load_snapshot(
    path_utf8: *const u8,
    path_len: usize,
) -> *mut LoadedV2Batch {
    if path_utf8.is_null() || path_len == 0 {
        return std::ptr::null_mut();
    }
    let path_bytes = unsafe { slice::from_raw_parts(path_utf8, path_len) };
    let Ok(path) = std::str::from_utf8(path_bytes) else {
        return std::ptr::null_mut();
    };
    let Ok(f) = File::open(path) else {
        return std::ptr::null_mut();
    };
    match load_adaptive_v2_snapshot(BufReader::new(f)) {
        Ok(v) => Box::into_raw(Box::new(LoadedV2Batch {
            items: v.into_iter().map(Some).collect(),
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_loaded_v2_len(batch: *const LoadedV2Batch) -> usize {
    unsafe { batch.as_ref() }.map_or(0, |b| b.items.len())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_loaded_v2_take(
    batch: *mut LoadedV2Batch,
    idx: usize,
) -> *mut AdaptiveV2 {
    let Some(b) = (unsafe { batch.as_mut() }) else {
        return std::ptr::null_mut();
    };
    if idx >= b.items.len() {
        return std::ptr::null_mut();
    }
    match b.items[idx].take() {
        Some(v) => Box::into_raw(Box::new(v)),
        None => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dnads_loaded_v2_free(batch: *mut LoadedV2Batch) {
    if !batch.is_null() {
        unsafe { drop(Box::from_raw(batch)) };
    }
}
