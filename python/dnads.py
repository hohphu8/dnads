"""
Zero-dependency Python binding for DNADS (`libdnads.so` / `libdnads.dylib` / `dnads.dll`).

Uses Python's built-in `ctypes` module, with an automatic zero-copy fast path when
`numpy.ndarray` (`float32` / `uint64`) is passed.

Build the shared library first:
    RUSTFLAGS="-C target-cpu=native" cargo build --release --lib
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None


def _default_lib_name() -> str:
    if sys.platform == "darwin":
        return "libdnads.dylib"
    if sys.platform == "win32":
        return "dnads.dll"
    return "libdnads.so"


def _find_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    if lib_path:
        return ctypes.CDLL(lib_path)
    env_path = os.environ.get("DNADS_LIB")
    if env_path:
        return ctypes.CDLL(env_path)

    name = _default_lib_name()
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "target" / "release" / name,
        here.parent / "target" / "debug" / name,
        here / name,
    ]
    for cand in candidates:
        if cand.exists():
            return ctypes.CDLL(str(cand))
    return ctypes.CDLL(name)


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t
    c_float = ctypes.c_float
    c_double = ctypes.c_double
    c_uint8 = ctypes.c_uint8
    c_uint64 = ctypes.c_uint64
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64

    # AdaptiveV2
    lib.dnads_v2_from_slice.argtypes = [ctypes.POINTER(c_float), c_size_t]
    lib.dnads_v2_from_slice.restype = c_void_p
    lib.dnads_v2_fork.argtypes = [c_void_p]
    lib.dnads_v2_fork.restype = c_void_p
    lib.dnads_v2_free.argtypes = [c_void_p]
    lib.dnads_v2_free.restype = None
    lib.dnads_v2_len.argtypes = [c_void_p]
    lib.dnads_v2_len.restype = c_size_t
    lib.dnads_v2_get.argtypes = [c_void_p, c_size_t]
    lib.dnads_v2_get.restype = c_float
    lib.dnads_v2_set.argtypes = [c_void_p, c_size_t, c_float]
    lib.dnads_v2_set.restype = None
    lib.dnads_v2_set_batch.argtypes = [c_void_p, ctypes.POINTER(c_size_t), ctypes.POINTER(c_float), c_size_t]
    lib.dnads_v2_set_batch.restype = None
    lib.dnads_v2_dot.argtypes = [c_void_p, c_void_p]
    lib.dnads_v2_dot.restype = c_double
    lib.dnads_v2_distance_squared.argtypes = [c_void_p, c_void_p]
    lib.dnads_v2_distance_squared.restype = c_double
    lib.dnads_v2_cosine.argtypes = [c_void_p, c_void_p]
    lib.dnads_v2_cosine.restype = c_double
    lib.dnads_v2_norm_sq.argtypes = [c_void_p]
    lib.dnads_v2_norm_sq.restype = c_double

    # LineageBridge
    lib.dnads_bridge_new.argtypes = [c_size_t]
    lib.dnads_bridge_new.restype = c_void_p
    lib.dnads_bridge_free.argtypes = [c_void_p]
    lib.dnads_bridge_free.restype = None
    lib.dnads_bridge_rebase.argtypes = [c_void_p, c_void_p]
    lib.dnads_bridge_rebase.restype = c_void_p
    lib.dnads_bridge_dot.argtypes = [c_void_p, c_void_p, c_void_p]
    lib.dnads_bridge_dot.restype = c_double
    lib.dnads_bridge_distance_squared.argtypes = [c_void_p, c_void_p, c_void_p]
    lib.dnads_bridge_distance_squared.restype = c_double

    # BatchSearchEngine
    lib.dnads_batch_top_k_cosine.argtypes = [
        ctypes.POINTER(c_float), c_size_t,
        ctypes.POINTER(c_void_p), c_size_t,
        c_size_t, c_size_t,
        ctypes.POINTER(c_size_t), ctypes.POINTER(c_double),
    ]
    lib.dnads_batch_top_k_cosine.restype = c_size_t
    lib.dnads_batch_exact_centroid.argtypes = [
        ctypes.POINTER(c_void_p), c_size_t, ctypes.POINTER(c_float), c_size_t
    ]
    lib.dnads_batch_exact_centroid.restype = c_int32
    lib.dnads_batch_exact_gram.argtypes = [
        ctypes.POINTER(c_void_p), c_size_t, ctypes.POINTER(c_double)
    ]
    lib.dnads_batch_exact_gram.restype = c_int32

    # BitDeltaSet & BitBatchEngine
    lib.dnads_bitset_from_words.argtypes = [c_size_t, ctypes.POINTER(c_uint64), c_size_t]
    lib.dnads_bitset_from_words.restype = c_void_p
    lib.dnads_bitset_fork.argtypes = [c_void_p]
    lib.dnads_bitset_fork.restype = c_void_p
    lib.dnads_bitset_free.argtypes = [c_void_p]
    lib.dnads_bitset_free.restype = None
    lib.dnads_bitset_flip.argtypes = [c_void_p, c_size_t]
    lib.dnads_bitset_flip.restype = None
    lib.dnads_bitset_set.argtypes = [c_void_p, c_size_t, c_uint8]
    lib.dnads_bitset_set.restype = None
    lib.dnads_bitset_get.argtypes = [c_void_p, c_size_t]
    lib.dnads_bitset_get.restype = c_uint8
    lib.dnads_bitset_count_ones.argtypes = [c_void_p]
    lib.dnads_bitset_count_ones.restype = c_uint64
    lib.dnads_bitset_hamming.argtypes = [c_void_p, c_void_p]
    lib.dnads_bitset_hamming.restype = c_uint64
    lib.dnads_bitset_intersection.argtypes = [c_void_p, c_void_p]
    lib.dnads_bitset_intersection.restype = c_uint64
    lib.dnads_bitset_jaccard.argtypes = [c_void_p, c_void_p]
    lib.dnads_bitset_jaccard.restype = c_double
    lib.dnads_bitset_top_k_jaccard.argtypes = [
        ctypes.POINTER(c_uint64), c_size_t,
        ctypes.POINTER(c_void_p), c_size_t,
        c_size_t, c_size_t,
        ctypes.POINTER(c_size_t), ctypes.POINTER(c_double),
    ]
    lib.dnads_bitset_top_k_jaccard.restype = c_size_t

    # Snapshot storage
    lib.dnads_v2_save_snapshot.argtypes = [ctypes.POINTER(c_void_p), c_size_t, ctypes.c_char_p, c_size_t]
    lib.dnads_v2_save_snapshot.restype = c_int64
    lib.dnads_v2_load_snapshot.argtypes = [ctypes.c_char_p, c_size_t]
    lib.dnads_v2_load_snapshot.restype = c_void_p
    lib.dnads_loaded_v2_len.argtypes = [c_void_p]
    lib.dnads_loaded_v2_len.restype = c_size_t
    lib.dnads_loaded_v2_take.argtypes = [c_void_p, c_size_t]
    lib.dnads_loaded_v2_take.restype = c_void_p
    lib.dnads_loaded_v2_free.argtypes = [c_void_p]
    lib.dnads_loaded_v2_free.restype = None

    return lib


_LIB: Optional[ctypes.CDLL] = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _bind_lib(_find_library())
    return _LIB


def _as_f32_ptr(data) -> Tuple[ctypes.POINTER(ctypes.c_float), int, object]:
    if _np is not None and isinstance(data, _np.ndarray):
        arr = _np.ascontiguousarray(data, dtype=_np.float32)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(arr.size), arr
    buf = (ctypes.c_float * len(data))(*data)
    return buf, len(data), buf


def _as_u64_ptr(words) -> Tuple[ctypes.POINTER(ctypes.c_uint64), int, object]:
    if _np is not None and isinstance(words, _np.ndarray):
        arr = _np.ascontiguousarray(words, dtype=_np.uint64)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), int(arr.size), arr
    buf = (ctypes.c_uint64 * len(words))(*words)
    return buf, len(words), buf


class AdaptiveV2:
    """Persistent high-dimensional f32 vector backed by DNADS AdaptiveV2 (DenseOverlay)."""

    def __init__(self, _ptr: int):
        if not _ptr:
            raise RuntimeError("null AdaptiveV2 handle")
        self._ptr = _ptr

    @classmethod
    def from_array(cls, data) -> "AdaptiveV2":
        ptr, n, _keep = _as_f32_ptr(data)
        return cls(_lib().dnads_v2_from_slice(ptr, n))

    def fork(self) -> "AdaptiveV2":
        return AdaptiveV2(_lib().dnads_v2_fork(self._ptr))

    def __len__(self) -> int:
        return int(_lib().dnads_v2_len(self._ptr))

    def get(self, idx: int) -> float:
        return float(_lib().dnads_v2_get(self._ptr, idx))

    def set(self, idx: int, val: float) -> None:
        _lib().dnads_v2_set(self._ptr, idx, float(val))

    def set_batch(self, indices: Sequence[int], values: Sequence[float]) -> None:
        n = len(indices)
        if n != len(values):
            raise ValueError("indices and values length mismatch")
        if n == 0:
            return
        idx_buf = (ctypes.c_size_t * n)(*indices)
        val_buf = (ctypes.c_float * n)(*values)
        _lib().dnads_v2_set_batch(self._ptr, idx_buf, val_buf, n)

    def dot(self, other: "AdaptiveV2") -> float:
        return float(_lib().dnads_v2_dot(self._ptr, other._ptr))

    def distance_squared(self, other: "AdaptiveV2") -> float:
        return float(_lib().dnads_v2_distance_squared(self._ptr, other._ptr))

    def cosine(self, other: "AdaptiveV2") -> float:
        return float(_lib().dnads_v2_cosine(self._ptr, other._ptr))

    def norm_sq(self) -> float:
        return float(_lib().dnads_v2_norm_sq(self._ptr))

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and _LIB is not None:
            _LIB.dnads_v2_free(ptr)
            self._ptr = None


class LineageBridge:
    """Multi-hop sparse lineage LCA cross-base bridge for AdaptiveV2."""

    def __init__(self, max_dense_bridges: int = 1024):
        self._ptr = _lib().dnads_bridge_new(max_dense_bridges)

    def rebase(self, version: AdaptiveV2) -> AdaptiveV2:
        return AdaptiveV2(_lib().dnads_bridge_rebase(self._ptr, version._ptr))

    def dot(self, a: AdaptiveV2, b: AdaptiveV2) -> float:
        return float(_lib().dnads_bridge_dot(self._ptr, a._ptr, b._ptr))

    def distance_squared(self, a: AdaptiveV2, b: AdaptiveV2) -> float:
        return float(_lib().dnads_bridge_distance_squared(self._ptr, a._ptr, b._ptr))

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and _LIB is not None:
            _LIB.dnads_bridge_free(ptr)
            self._ptr = None


def top_k_cosine(
    query,
    versions: Sequence[AdaptiveV2],
    k: int,
    num_threads: int = 1,
) -> List[Tuple[int, float]]:
    """Exact 100%-recall 1-vs-K Top-K cosine search over a sequence of AdaptiveV2 versions."""
    n = len(versions)
    if n == 0 or k == 0:
        return []
    q_ptr, dim, _keep = _as_f32_ptr(query)
    ptrs = (ctypes.c_void_p * n)(*(v._ptr for v in versions))
    out_k = min(k, n)
    out_idx = (ctypes.c_size_t * out_k)()
    out_sc = (ctypes.c_double * out_k)()
    got = _lib().dnads_batch_top_k_cosine(q_ptr, dim, ptrs, n, out_k, num_threads, out_idx, out_sc)
    return [(int(out_idx[i]), float(out_sc[i])) for i in range(got)]


def exact_centroid(versions: Sequence[AdaptiveV2]):
    """Computes the exact mean vector across all versions via DAG multiplicity propagation."""
    n = len(versions)
    if n == 0:
        raise ValueError("versions must be non-empty")
    dim = len(versions[0])
    ptrs = (ctypes.c_void_p * n)(*(v._ptr for v in versions))
    if _np is not None:
        out = _np.empty(dim, dtype=_np.float32)
        rc = _lib().dnads_batch_exact_centroid(
            ptrs, n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), dim
        )
        if rc != 0:
            raise RuntimeError(f"dnads_batch_exact_centroid failed with code {rc}")
        return out
    out_buf = (ctypes.c_float * dim)()
    rc = _lib().dnads_batch_exact_centroid(ptrs, n, out_buf, dim)
    if rc != 0:
        raise RuntimeError(f"dnads_batch_exact_centroid failed with code {rc}")
    return [float(out_buf[i]) for i in range(dim)]


def save_v2_snapshot(versions: Sequence[AdaptiveV2], path: str) -> int:
    """Saves versions as a DAG-deduplicated binary snapshot. Returns bytes written."""
    n = len(versions)
    ptrs = (ctypes.c_void_p * n)(*(v._ptr for v in versions))
    pb = path.encode("utf-8")
    res = int(_lib().dnads_v2_save_snapshot(ptrs, n, pb, len(pb)))
    if res < 0:
        raise IOError(f"dnads_v2_save_snapshot failed with code {res}")
    return res


def load_v2_snapshot(path: str) -> List[AdaptiveV2]:
    """Loads a DAG-deduplicated binary snapshot, preserving Arc structural sharing."""
    pb = path.encode("utf-8")
    batch = _lib().dnads_v2_load_snapshot(pb, len(pb))
    if not batch:
        raise IOError(f"failed to load DNADS snapshot from {path}")
    try:
        n = int(_lib().dnads_loaded_v2_len(batch))
        return [AdaptiveV2(_lib().dnads_loaded_v2_take(batch, i)) for i in range(n)]
    finally:
        _lib().dnads_loaded_v2_free(batch)


class BitDeltaSet:
    """Exact bit-packed XOR-delta persistent set (CK10)."""

    def __init__(self, _ptr: int):
        if not _ptr:
            raise RuntimeError("null BitDeltaSet handle")
        self._ptr = _ptr

    @classmethod
    def from_words(cls, num_bits: int, words: Sequence[int]) -> "BitDeltaSet":
        w_ptr, n, _keep = _as_u64_ptr(words)
        return cls(_lib().dnads_bitset_from_words(num_bits, w_ptr, n))

    def fork(self) -> "BitDeltaSet":
        return BitDeltaSet(_lib().dnads_bitset_fork(self._ptr))

    def flip(self, idx: int) -> None:
        _lib().dnads_bitset_flip(self._ptr, idx)

    def set(self, idx: int, val: bool) -> None:
        _lib().dnads_bitset_set(self._ptr, idx, 1 if val else 0)

    def get(self, idx: int) -> bool:
        return bool(_lib().dnads_bitset_get(self._ptr, idx))

    def count_ones(self) -> int:
        return int(_lib().dnads_bitset_count_ones(self._ptr))

    def hamming_distance(self, other: "BitDeltaSet") -> int:
        return int(_lib().dnads_bitset_hamming(self._ptr, other._ptr))

    def intersection_count(self, other: "BitDeltaSet") -> int:
        return int(_lib().dnads_bitset_intersection(self._ptr, other._ptr))

    def jaccard(self, other: "BitDeltaSet") -> float:
        return float(_lib().dnads_bitset_jaccard(self._ptr, other._ptr))

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and _LIB is not None:
            _LIB.dnads_bitset_free(ptr)
            self._ptr = None


def top_k_jaccard(
    query_words: Sequence[int],
    versions: Sequence[BitDeltaSet],
    k: int,
    num_threads: int = 1,
) -> List[Tuple[int, float]]:
    """Exact 100%-recall 1-vs-K Top-K Jaccard search over BitDeltaSet versions."""
    n = len(versions)
    if n == 0 or k == 0:
        return []
    q_ptr, nw, _keep = _as_u64_ptr(query_words)
    ptrs = (ctypes.c_void_p * n)(*(v._ptr for v in versions))
    out_k = min(k, n)
    out_idx = (ctypes.c_size_t * out_k)()
    out_sc = (ctypes.c_double * out_k)()
    got = _lib().dnads_bitset_top_k_jaccard(q_ptr, nw, ptrs, n, out_k, num_threads, out_idx, out_sc)
    return [(int(out_idx[i]), float(out_sc[i])) for i in range(got)]
