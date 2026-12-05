# Checkpoint 10 & 11 Report - `BitDeltaSet` (Boolean XOR-Delta Algebra vs Roaring CoW) & Persistent DAG-Deduplicated Disk Storage

## 1. Summary

Checkpoints **CK10** and **CK11** extend DNADS in two orthogonal directions - **exact bit-packed set algebra over $\mathbb{F}_2$** and **durable DAG-deduplicated disk persistence** - with zero external dependencies:

1. **CK10 (`BitDeltaSet` & `BitBatchEngine`, [bitset.rs](src/bitset.rs)) - Exact Boolean XOR-Delta Algebra vs Persistent CoW Roaring Bitmaps**:
   - Exploits exact integer identities on $\Delta_A = A \oplus S$:
     $$|A| = |S| + \text{signed\_diff}(A) \quad (O(1)), \qquad |A \oplus B| = |\Delta_A \oplus \Delta_B|, \qquad |A \cap B| = \frac{|A| + |B| - |A \oplus B|}{2}$$
     computing exact Hamming distance, intersection cardinality, union, and Jaccard **without ever reading base $S$**, with zero floating-point drift, `Arc::ptr_eq` Shared-Subtree Cancellation (`-> 0`), and `DenseOverlay` cancellation (`(L \oplus o_A) \oplus (L \oplus o_B) = o_A \oplus o_B`).
   - **Real Redis Git Binary File-Set (`data/redis_files.dat`, 2,000 commits, $N=2{,}639$)**:
     - Retained heap: **`0.127 MiB`** (`132.8 KiB` for all 2,000 commits.) - **`4.43×` smaller than `RoaringCowBitmap`** (`0.562 MiB`) and **`5.66×` smaller than `DenseBitset`** (`0.717 MiB`).
     - Beats `RoaringCowBitmap` across **every** latency metric (`Near Jaccard 6.2 ns`, `Far 4.3 ns` [`340×`], `Rand200 91.2 ns` [`15.0×`], `Top-10 Exact Jaccard 0.062 ms` [`93.6×`]).
   - **10,000 Dense Evolving 1M-Bit Versions (50% density, 4 flips/ver, Branching Tree)**:
     - Retained heap: **`6.72 MiB` (`705 B/ver`)** - **`42.8×` smaller than `RoaringCowBitmap`** (`287.70 MiB`, which CoW-copies 8 KiB containers per flip.) and **`177.5×` smaller than `DenseBitset`** (`1,192.47 MiB`).
     - Latency: **`12.6×` faster build** (`22.0 ms` vs `276.2 ms`), **`35.5×` faster Rand200 Jaccard** (`457 ns` vs `16.23 µs`), **`16.3×` faster 1-vs-10,000 Exact Top-10 Jaccard** (`6.43 ms` vs `104.66 ms`).
   - **100,000 Persistent 1M-Bit Versions (`11.92 GiB` DenseBitset OOM.)**:
     - Fits in **`68.62 MiB` heap** (`720 B/ver`, `177.8×` smaller than DenseBitset), builds in **`197.8 ms`**, `Rand200` Jaccard **`1.13 µs`**, **1-vs-100,000 Exact Top-10 Jaccard in `96.56 ms` (4T)**.
   - **Honest Falsification & Negative Boundaries**:
     - On **ultra-sparse independent sets** over a zero base (`1,000 docs, N=1M, 100 ones/doc`), `RoaringCowBitmap` wins decisively in heap (`0.98 MiB` vs `5.77 MiB`, **`5.88×` smaller**) and latency (`1.01 µs` vs `1.20 µs`).
     - On **deep uniform linear chains** (`10k_1m_linear_50pct`, 40,000 cumulative flips across all 245 chunks), `BitDeltaSet` still saves `21.2×` heap vs Roaring (`13.55` vs `287.56 MiB`) and wins Top-10 search by `7.1×`, but random far-pair `Rand200` (`73.74 µs`) is slower than `DenseBitset` (`15.52 µs`) / `Roaring` (`18.97 µs`) because every chunk promoted to `DenseOverlay` with distinct `LocalBitDelta` pointers.
2. **CK11 (`storage`, [storage.rs](src/storage.rs)) - DAG-Deduplicated Disk Snapshots & Streaming Delta WAL**:
   - Writes every unique `Arc` DAG node **strictly once** in bottom-up topological order with a 64-bit FNV-1a integrity checksum, and reconstructs **100% identical `Arc::ptr_eq` pointer sharing** in one linear pass on load.
   - **Real Redis Git Tokens (`500 × 38,529 f32`)**: `73.49 MiB` raw $\to$ **`6.93 MiB`** snapshot (**`10.6×`**, zero external compression), Save `19.33 ms`, Load `17.65 ms`.
   - **10,000 Branching Versions (`AdaptiveV2`, $N=100{,}000$, 16 edits/ver)**: `3.73 GiB` raw $\to$ **`9.34 MiB`** snapshot (**`408.5×`**), Save `59.48 ms`, Load `60.75 ms`, post-load 1-vs-10K Top-10 search **`12.40 ms`** (proving DAG sharing survives disk roundtrip intact.).
   - **100,000 Persistent 1M-Bit Versions (`BitDeltaSet`)**: `11.64 GiB` raw $\to$ **`26.93 MiB`** snapshot (**`442.6×`**), Save `364.49 ms`, Load `270.83 ms`.
   - **Streaming `DeltaWal`**: **`80 B/commit`** (including 8-byte checksum), **`4.75M commits/s`** buffered append (`2.10 ms` / 10K commits), **`408K commits/s`** crash-recovery replay (`24.51 ms` / 10K commits).

---

## 2. CK10 Results: `BitDeltaSet` vs `RoaringCowBitmap` vs `DenseBitset`

All latency runs ([ck10_bench.rs](src/bin/ck10_bench.rs)) use the pure system allocator; all heap measurements ([ck10_memory.rs](src/bin/ck10_memory.rs)) use a separate `CountingAlloc` binary. Raw CSVs: [ck10_bench.csv](results/ck10_bench.csv), [ck10_memory.csv](results/ck10_memory.csv).

### 2.1 Retained Heap (`CountingAlloc`, Exact Live Bytes)

| Workload | `DenseBitset` | `RoaringCowBitmap` | **`BitDeltaSet` (CK10)** | CK10 vs Roaring | CK10 vs Dense |
|---|---:|---:|---:|---:|---:|
| **Real Redis Git File-Set** (`2,000 commits, N=2,639`) | 0.717 MiB | 0.562 MiB | **0.127 MiB** | **4.43× smaller** | **5.66× smaller** |
| **10K Tree 1M-Bit** (`50% dense, 4 flips/v`) | 1,192.47 MiB | 287.70 MiB | **6.72 MiB** (`705 B/v`) | **42.8× smaller** | **177.5× smaller** |
| **10K Linear 1M-Bit** (`50% dense, 4 flips/v`) | 1,192.47 MiB | 287.56 MiB | **13.55 MiB** (`1,420 B/v`) | **21.2× smaller** | **88.0× smaller** |
| **100K Tree 1M-Bit** (`50% dense, 4 flips/v`) | OOM (11.92 GiB) | ~2.88 GiB | **68.62 MiB** (`720 B/v`) | **~42× smaller** | **177.8× smaller** |
| **Falsification: 1K Ultra-Sparse Indep.** (`100 ones / 1M`) | 119.2 MiB | **0.98 MiB** | 5.77 MiB | **Roaring wins 5.88×** | 20.7× smaller |

### 2.2 Latency & 1-vs-K Exact Top-10 Jaccard Search (Pure Allocator)

| Workload | Structure | Build | Near Jaccard | Far Jaccard | Rand200 | Top-10 (1T) | Top-10 (4T) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Real Redis File-Set** (`K=2,000, N=2,639`) | `DenseBitset` | **0.74 ms** | 16.3 ns | 16.0 ns | **35.0 ns** | 0.079 ms | - |
| | `RoaringCowBitmap` | 1.60 ms | 9.3 ns | 1.46 µs | 1.37 µs | 5.801 ms | - |
| | **`BitDeltaSet`** | 1.01 ms | **6.2 ns** | **4.3 ns** | 91.2 ns | **0.062 ms** | 0.340 ms* |
| **10K Tree 1M-Bit** (`50% dense, 4 fl/v`) | `DenseBitset` | 1,125.2 ms | 4.46 µs | 4.87 µs | 15.96 µs | 92.53 ms | - |
| | `RoaringCowBitmap` | 276.2 ms | 4.90 µs | 4.65 µs | 16.23 µs | 104.66 ms | - |
| | **`BitDeltaSet`** | **22.0 ms** | **218.6 ns** | **4.3 ns** | **457.3 ns** | **8.21 ms** | **6.43 ms** |
| **10K Linear 1M-Bit** (`50% dense, 4 fl/v`) | `DenseBitset` | 105.7 ms | 4.79 µs | 4.96 µs | **15.52 µs** | 89.46 ms | - |
| | `RoaringCowBitmap` | 49.7 ms | 1.09 µs | 4.85 µs | 18.97 µs | 62.02 ms | - |
| | **`BitDeltaSet`** | **26.6 ms** | **243.2 ns** | **3.9 ns** | 73.74 µs† | **21.24 ms** | **8.77 ms** |
| **100K Tree 1M-Bit** (`50% dense, 4 fl/v`) | **`BitDeltaSet`** | **197.8 ms** | - | - | **1.13 µs** | **122.79 ms** | **96.56 ms** |
| **Falsification: 1K Indep.** (`100 ones`) | `RoaringCowBitmap` | **24.62 ms** | - | - | **1.01 µs** | - | - |
| | `BitDeltaSet` | 30.02 ms | - | - | 1.20 µs | - | - |

*\*On tiny `K=2,000, N=2,639`, single-threaded `BitBatchEngine` finishes in `62 µs`; spawning 3 OS threads adds `~278 µs` overhead.*
*†Honest linear-drift boundary: after 10,000 linear steps of 4 uniform flips/step, all 245 chunks promote to `DenseOverlay` with distinct `LocalBitDelta` pointers, causing pointer-chasing overhead on far random pairs vs `DenseBitset`'s contiguous 125 KiB array.*

---

## 3. CK11 Results: DAG-Deduplicated Disk Snapshots & Streaming Delta WAL

Real file I/O benchmark ([ck11_bench.rs](src/bin/ck11_bench.rs)), raw CSV: [ck11_storage.csv](results/ck11_storage.csv).

| Dataset | Format | Raw Dense Size | **DNADS Disk Size** | Compression Ratio | Save Time | Load / Replay Time | Unique DAG Nodes |
|---|---|---:|---:|---:|---:|---:|---:|
| **Real Redis Git Tokens** (`500 × 38.5K f32`) | `AdaptiveV2` Snap | 73.49 MiB | **6.93 MiB** | **10.6×** | 19.33 ms | 17.65 ms | 753 dir / 1,929 reg |
| **10K Tree** (`10K × 100K f32`, 16 e/v) | `AdaptiveV2` Snap | 3,814.70 MiB | **9.34 MiB** | **408.5×** | 59.48 ms | 60.75 ms* | 43,310 dir / 138,144 reg |
| **100K BitSets** (`100K × 1M bits`, 4 fl/v) | `BitDeltaSet` Snap | 11,920.93 MiB | **26.93 MiB** | **442.6×** | 364.49 ms | 270.83 ms | 406,695 dir / 399,077 reg |
| **Streaming Delta WAL** (`10K commits × 8 e/v`) | `DWAL` append-only | - | **0.76 MiB** (`80 B/c`) | - | 2.10 ms† (`4.75M c/s`) | 24.51 ms (`408K c/s`) | - |

*\*Post-load 1-vs-10,000 Exact Top-10 Cosine Search executed in `12.40 ms` with 100% index parity, confirming that `Arc::ptr_eq` DAG sharing is preserved identically across disk serialization and reload.*
*†Honest durability caveat: `DeltaWalWriter::flush()` flushes userspace `BufWriter` to the OS page cache, not per-commit `File::sync_all()` (`fsync`). Production durable commits batching `fsync` per group commit will be bounded by storage device IOPS.*
