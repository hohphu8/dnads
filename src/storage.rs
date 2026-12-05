//! CK11: Persistent DAG-Deduplicated Binary Snapshot Format & Streaming Delta WAL (`storage`)
//!
//! Serializes and deserializes entire version forests (`&[&AdaptiveV2]` or `&[&BitDeltaSet]`)
//! WITHOUT destroying structural sharing:
//!
//! 1. **Pointer-Deduplicated DAG Pools**: Every unique `Arc` node (`ChunkBase`, `LocalDense`,
//!    `SubRegion`, `RegionNode`, `ThinDirNode` — or `BitChunkBase`, `LocalBitDelta`, `BitRegion`,
//!    `BitDirNode`) is assigned a compact `u32` ID via `Arc::as_ptr` and written **EXACTLY ONCE**
//!    in bottom-up topological order.
//! 2. **100% Preserved `Arc::ptr_eq` Sharing on Reload**: Deserialization reconstructs the exact
//!    shared `Arc` DAG in a single linear pass (zero backpatching), so Shared-Subtree Cancellation,
//!    DAG-Memoized 1-vs-K search, and compressed heap footprint remain intact after loading from disk!
//! 3. **64-bit FNV-1a Integrity Checksum**: Detects corruption/truncation on read.
//! 4. **Append-Only Streaming `DeltaWal`**: Appends new commits (`parent_ver_id + edits`) with
//!    per-record checksums and replays cleanly onto a snapshot-loaded corpus.

use std::io::{self, Error, ErrorKind, Read, Write};
use std::sync::Arc;

use crate::adaptive_v2::{
    AdaptiveV2, AdaptiveV2Config, ChunkBase, LocalDense, RegionNode, SubRegion, ThinDirNode,
    V2BaseDir, alloc_v2_base_id,
};
use crate::bitset::{
    BIT_CHUNK_WORDS, BitBaseDir, BitChunkBase, BitDeltaConfig, BitDeltaSet, BitDirNode, BitRegion,
    LocalBitDelta, alloc_bit_base_id,
};
use crate::{AlgebraVec, FxHashMap, fx_hashmap};

const SNAPSHOT_MAGIC: &[u8; 4] = b"DNAD";
const SNAPSHOT_VERSION: u8 = 1;
const TAG_ADAPTIVE_V2: u8 = 1;
const TAG_BITSET: u8 = 2;

const WAL_MAGIC: &[u8; 4] = b"DWAL";
const WAL_VERSION: u8 = 1;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

// Deserialization safety bounds against hostile or corrupted input streams.
const MAX_POOL_LEN: usize = 16_777_216;
const MAX_CHUNK_SLICE: usize = 65_536;
const MAX_WAL_EDITS: usize = 16_777_216;

#[inline]
fn check_bound(n: usize, max: usize, what: &str) -> io::Result<usize> {
    if n > max {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("{what} length {n} exceeds safety limit {max}"),
        ));
    }
    Ok(n)
}

#[inline]
fn pool_get<T>(pool: &[Arc<T>], id: usize, what: &str) -> io::Result<Arc<T>> {
    pool.get(id).map(Arc::clone).ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidData,
            format!("{what} pool index {id} out of bounds (len={})", pool.len()),
        )
    })
}

#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Wrapper around `W: Write` that maintains a streaming FNV-1a-64 checksum and total byte count.
struct HashWriter<W: Write> {
    inner: W,
    hash: u64,
    bytes: u64,
}

impl<W: Write> HashWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hash: FNV_OFFSET,
            bytes: 0,
        }
    }

    #[inline]
    fn write_bytes(&mut self, buf: &[u8]) -> io::Result<()> {
        self.hash = fnv1a_update(self.hash, buf);
        self.bytes += buf.len() as u64;
        self.inner.write_all(buf)
    }

    #[inline]
    fn write_u8(&mut self, v: u8) -> io::Result<()> {
        self.write_bytes(&[v])
    }
    #[inline]
    fn write_u16(&mut self, v: u16) -> io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    #[inline]
    fn write_u32(&mut self, v: u32) -> io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    #[inline]
    fn write_i32(&mut self, v: i32) -> io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    #[inline]
    fn write_u64(&mut self, v: u64) -> io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    #[inline]
    fn write_i64(&mut self, v: i64) -> io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    #[inline]
    fn write_f64(&mut self, v: f64) -> io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn write_f32_slice(&mut self, slice: &[f32]) -> io::Result<()> {
        self.write_u32(slice.len() as u32)?;
        let mut buf = Vec::with_capacity(slice.len() * 4);
        for &x in slice {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_u16_slice(&mut self, slice: &[u16]) -> io::Result<()> {
        self.write_u32(slice.len() as u32)?;
        let mut buf = Vec::with_capacity(slice.len() * 2);
        for &x in slice {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_u64_fixed<const N: usize>(&mut self, words: &[u64; N]) -> io::Result<()> {
        let mut buf = [0u8; 512];
        if N * 8 == 512 {
            for (i, &w) in words.iter().enumerate() {
                buf[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
            self.write_bytes(&buf)
        } else {
            let mut v = Vec::with_capacity(N * 8);
            for &w in words.iter() {
                v.extend_from_slice(&w.to_le_bytes());
            }
            self.write_bytes(&v)
        }
    }

    fn finish(mut self) -> io::Result<u64> {
        let checksum = self.hash;
        self.inner.write_all(&checksum.to_le_bytes())?;
        self.inner.flush()?;
        Ok(self.bytes + 8)
    }
}

struct HashReader<R: Read> {
    inner: R,
    hash: u64,
}

impl<R: Read> HashReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hash: FNV_OFFSET,
        }
    }

    #[inline]
    fn read_exact_hashed(&mut self, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact(buf)?;
        self.hash = fnv1a_update(self.hash, buf);
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> io::Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact_hashed(&mut b)?;
        Ok(b[0])
    }
    #[inline]
    fn read_u16(&mut self) -> io::Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact_hashed(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    #[inline]
    fn read_u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_hashed(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    #[inline]
    fn read_i32(&mut self) -> io::Result<i32> {
        let mut b = [0u8; 4];
        self.read_exact_hashed(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }
    #[inline]
    fn read_u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact_hashed(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    #[inline]
    fn read_i64(&mut self) -> io::Result<i64> {
        let mut b = [0u8; 8];
        self.read_exact_hashed(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }
    #[inline]
    fn read_f64(&mut self) -> io::Result<f64> {
        let mut b = [0u8; 8];
        self.read_exact_hashed(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_f32_box(&mut self) -> io::Result<Box<[f32]>> {
        let n = check_bound(self.read_u32()? as usize, MAX_CHUNK_SLICE, "f32 slice")?;
        let mut raw = vec![0u8; n * 4];
        self.read_exact_hashed(&mut raw)?;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out.into_boxed_slice())
    }

    fn read_u16_box(&mut self) -> io::Result<Box<[u16]>> {
        let n = check_bound(self.read_u32()? as usize, MAX_CHUNK_SLICE, "u16 slice")?;
        let mut raw = vec![0u8; n * 2];
        self.read_exact_hashed(&mut raw)?;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out.into_boxed_slice())
    }

    fn read_u64_fixed_64(&mut self) -> io::Result<[u64; BIT_CHUNK_WORDS]> {
        let mut raw = [0u8; BIT_CHUNK_WORDS * 8];
        self.read_exact_hashed(&mut raw)?;
        let mut words = [0u64; BIT_CHUNK_WORDS];
        for (i, chunk) in raw.chunks_exact(8).enumerate() {
            words[i] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(words)
    }

    fn verify_checksum(mut self) -> io::Result<()> {
        let expected = self.hash;
        let mut b = [0u8; 8];
        self.inner.read_exact(&mut b)?;
        let got = u64::from_le_bytes(b);
        if got != expected {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("DNADS snapshot checksum mismatch: expected {expected:#x}, got {got:#x}"),
            ));
        }
        Ok(())
    }
}

/// Statistics returned after writing a DAG-deduplicated snapshot.
#[derive(Clone, Copy, Debug)]
pub struct SnapshotStats {
    pub bytes_written: u64,
    pub num_versions: usize,
    pub unique_bases: usize,
    pub unique_base_chunks: usize,
    pub unique_local_dense: usize,
    pub unique_regions: usize,
    pub unique_dir_nodes: usize,
}

// =================================================================================================
// AdaptiveV2 DAG-Deduplicated Snapshot Save & Load
// =================================================================================================

struct V2Collector {
    chunk_ids: FxHashMap<usize, u32>,
    chunks: Vec<Arc<ChunkBase>>,
    base_ids: FxHashMap<usize, u32>,
    bases: Vec<(Arc<V2BaseDir>, Vec<u32>)>,
    local_dense_ids: FxHashMap<usize, u32>,
    local_denses: Vec<Arc<LocalDense>>,
    sub_ids: FxHashMap<usize, u32>,
    subs: Vec<Arc<SubRegion>>,
    reg_ids: FxHashMap<usize, u32>,
    regs: Vec<Arc<RegionNode>>,
    dir_ids: FxHashMap<usize, u32>,
    dirs: Vec<Arc<ThinDirNode>>,
}

impl V2Collector {
    fn new() -> Self {
        Self {
            chunk_ids: fx_hashmap(),
            chunks: Vec::new(),
            base_ids: fx_hashmap(),
            bases: Vec::new(),
            local_dense_ids: fx_hashmap(),
            local_denses: Vec::new(),
            sub_ids: fx_hashmap(),
            subs: Vec::new(),
            reg_ids: fx_hashmap(),
            regs: Vec::new(),
            dir_ids: fx_hashmap(),
            dirs: Vec::new(),
        }
    }

    fn intern_chunk(&mut self, c: &Arc<ChunkBase>) -> u32 {
        let ptr = Arc::as_ptr(c) as usize;
        if let Some(&id) = self.chunk_ids.get(&ptr) {
            return id;
        }
        let id = self.chunks.len() as u32;
        self.chunk_ids.insert(ptr, id);
        self.chunks.push(Arc::clone(c));
        id
    }

    fn intern_base(&mut self, b: &Arc<V2BaseDir>) -> u32 {
        let ptr = Arc::as_ptr(b) as usize;
        if let Some(&id) = self.base_ids.get(&ptr) {
            return id;
        }
        let cids: Vec<u32> = b.chunks.iter().map(|c| self.intern_chunk(c)).collect();
        let id = self.bases.len() as u32;
        self.base_ids.insert(ptr, id);
        self.bases.push((Arc::clone(b), cids));
        id
    }

    fn intern_local_dense(&mut self, ld: &Arc<LocalDense>) -> u32 {
        let ptr = Arc::as_ptr(ld) as usize;
        if let Some(&id) = self.local_dense_ids.get(&ptr) {
            return id;
        }
        let id = self.local_denses.len() as u32;
        self.local_dense_ids.insert(ptr, id);
        self.local_denses.push(Arc::clone(ld));
        id
    }

    fn intern_sub(&mut self, s: &Arc<SubRegion>) -> u32 {
        let ptr = Arc::as_ptr(s) as usize;
        if let Some(&id) = self.sub_ids.get(&ptr) {
            return id;
        }
        let id = self.subs.len() as u32;
        self.sub_ids.insert(ptr, id);
        self.subs.push(Arc::clone(s));
        id
    }

    fn intern_reg(&mut self, r: &Arc<RegionNode>) -> u32 {
        let ptr = Arc::as_ptr(r) as usize;
        if let Some(&id) = self.reg_ids.get(&ptr) {
            return id;
        }
        match r.as_ref() {
            RegionNode::Sparse { .. } => {}
            RegionNode::Split { subs, .. } => {
                for s in subs.iter() {
                    self.intern_sub(s);
                }
            }
            RegionNode::DenseOverlay { local_base, .. } => {
                self.intern_local_dense(local_base);
            }
        }
        let id = self.regs.len() as u32;
        self.reg_ids.insert(ptr, id);
        self.regs.push(Arc::clone(r));
        id
    }

    /// Post-order DFS guarantees children always receive smaller IDs than parents!
    fn intern_dir(&mut self, d: &Arc<ThinDirNode>) -> u32 {
        let ptr = Arc::as_ptr(d) as usize;
        if let Some(&id) = self.dir_ids.get(&ptr) {
            return id;
        }
        match d.as_ref() {
            ThinDirNode::Leaf { regions, .. } => {
                for r in regions.iter() {
                    self.intern_reg(r);
                }
            }
            ThinDirNode::Internal { children, .. } => {
                for ch in children.iter() {
                    self.intern_dir(ch);
                }
            }
        }
        let id = self.dirs.len() as u32;
        self.dir_ids.insert(ptr, id);
        self.dirs.push(Arc::clone(d));
        id
    }
}

/// Writes a DAG-deduplicated binary snapshot of `versions` (`AdaptiveV2`) with integrity checksum.
pub fn save_adaptive_v2_snapshot<W: Write>(
    versions: &[&AdaptiveV2],
    writer: W,
) -> io::Result<SnapshotStats> {
    let mut col = V2Collector::new();
    let mut ver_records = Vec::with_capacity(versions.len());

    for &v in versions {
        let bid = col.intern_base(&v.base_dir);
        let rid = match &v.root {
            Some(r) => col.intern_dir(r),
            None => u32::MAX,
        };
        ver_records.push((bid, rid, v.overridden_count as u32, v.config));
    }

    let mut hw = HashWriter::new(writer);
    hw.write_bytes(SNAPSHOT_MAGIC)?;
    hw.write_u8(TAG_ADAPTIVE_V2)?;
    hw.write_u8(SNAPSHOT_VERSION)?;
    hw.write_u16(0)?;

    // 1. ChunkBase pool
    hw.write_u32(col.chunks.len() as u32)?;
    for c in &col.chunks {
        hw.write_f64(c.norm_sq)?;
        hw.write_f32_slice(&c.data)?;
    }

    // 2. V2BaseDir pool
    hw.write_u32(col.bases.len() as u32)?;
    for (b, cids) in &col.bases {
        hw.write_u64(b.dim as u64)?;
        hw.write_u32(b.chunk_bits)?;
        hw.write_u32(b.root_shift)?;
        hw.write_f64(b.norm_sq)?;
        hw.write_u32(cids.len() as u32)?;
        for &cid in cids {
            hw.write_u32(cid)?;
        }
    }

    // 3. LocalDense pool
    hw.write_u32(col.local_denses.len() as u32)?;
    for ld in &col.local_denses {
        hw.write_f64(ld.c_local)?;
        hw.write_f64(ld.q_local)?;
        hw.write_f32_slice(&ld.data)?;
    }

    // 4. SubRegion pool
    hw.write_u32(col.subs.len() as u32)?;
    for s in &col.subs {
        match s.as_ref() {
            SubRegion::Sparse {
                keys,
                deltas,
                c_sub,
                q_sub,
            } => {
                hw.write_u8(0)?;
                hw.write_f64(*c_sub)?;
                hw.write_f64(*q_sub)?;
                hw.write_u32(keys.len() as u32)?;
                hw.write_bytes(keys)?;
                hw.write_f32_slice(deltas)?;
            }
            SubRegion::Dense { data, c_sub, q_sub } => {
                hw.write_u8(1)?;
                hw.write_f64(*c_sub)?;
                hw.write_f64(*q_sub)?;
                hw.write_f32_slice(data)?;
            }
        }
    }

    // 5. RegionNode pool
    hw.write_u32(col.regs.len() as u32)?;
    for r in &col.regs {
        match r.as_ref() {
            RegionNode::Sparse {
                keys,
                deltas,
                c_region,
                q_region,
            } => {
                hw.write_u8(0)?;
                hw.write_f64(*c_region)?;
                hw.write_f64(*q_region)?;
                hw.write_u16_slice(keys)?;
                hw.write_f32_slice(deltas)?;
            }
            RegionNode::Split {
                bitmap,
                subs,
                dense_sub_count,
                total_sparse_entries,
                c_region,
                q_region,
            } => {
                hw.write_u8(1)?;
                hw.write_u16(*bitmap)?;
                hw.write_u8(*dense_sub_count)?;
                hw.write_u16(*total_sparse_entries)?;
                hw.write_f64(*c_region)?;
                hw.write_f64(*q_region)?;
                hw.write_u32(subs.len() as u32)?;
                for s in subs.iter() {
                    let sid = col.sub_ids[&(Arc::as_ptr(s) as usize)];
                    hw.write_u32(sid)?;
                }
            }
            RegionNode::DenseOverlay {
                local_base,
                keys,
                deltas,
                d_local_diff,
                local_q,
                c_region,
                q_region,
            } => {
                hw.write_u8(2)?;
                let lid = col.local_dense_ids[&(Arc::as_ptr(local_base) as usize)];
                hw.write_u32(lid)?;
                hw.write_f64(*d_local_diff)?;
                hw.write_f64(*local_q)?;
                hw.write_f64(*c_region)?;
                hw.write_f64(*q_region)?;
                hw.write_u16_slice(keys)?;
                hw.write_f32_slice(deltas)?;
            }
        }
    }

    // 6. ThinDirNode pool (topologically sorted bottom-up!)
    hw.write_u32(col.dirs.len() as u32)?;
    for d in &col.dirs {
        match d.as_ref() {
            ThinDirNode::Leaf {
                bitmap,
                regions,
                c_sum,
                q_sum,
            } => {
                hw.write_u8(0)?;
                hw.write_u16(*bitmap)?;
                hw.write_f64(*c_sum)?;
                hw.write_f64(*q_sum)?;
                hw.write_u32(regions.len() as u32)?;
                for r in regions.iter() {
                    let rid = col.reg_ids[&(Arc::as_ptr(r) as usize)];
                    hw.write_u32(rid)?;
                }
            }
            ThinDirNode::Internal {
                bitmap,
                children,
                c_sum,
                q_sum,
            } => {
                hw.write_u8(1)?;
                hw.write_u16(*bitmap)?;
                hw.write_f64(*c_sum)?;
                hw.write_f64(*q_sum)?;
                hw.write_u32(children.len() as u32)?;
                for ch in children.iter() {
                    let cid = col.dir_ids[&(Arc::as_ptr(ch) as usize)];
                    hw.write_u32(cid)?;
                }
            }
        }
    }

    // 7. Version table
    hw.write_u32(ver_records.len() as u32)?;
    for (bid, rid, ovr, cfg) in &ver_records {
        hw.write_u32(*bid)?;
        hw.write_u32(*rid)?;
        hw.write_u32(*ovr)?;
        hw.write_u32(cfg.chunk_size as u32)?;
        hw.write_u32(cfg.split_threshold as u32)?;
        hw.write_u32(cfg.sub_dense_threshold as u32)?;
        hw.write_u32(cfg.merge_threshold as u32)?;
        hw.write_u32(cfg.coalesce_dense_subs as u32)?;
        hw.write_u32(cfg.overlay_threshold as u32)?;
    }

    let bytes_written = hw.finish()?;
    Ok(SnapshotStats {
        bytes_written,
        num_versions: versions.len(),
        unique_bases: col.bases.len(),
        unique_base_chunks: col.chunks.len(),
        unique_local_dense: col.local_denses.len(),
        unique_regions: col.regs.len(),
        unique_dir_nodes: col.dirs.len(),
    })
}

/// Loads a DAG-deduplicated `AdaptiveV2` snapshot, verifying checksum and restoring exact `Arc` sharing!
pub fn load_adaptive_v2_snapshot<R: Read>(reader: R) -> io::Result<Vec<AdaptiveV2>> {
    let mut hr = HashReader::new(reader);
    let mut magic = [0u8; 4];
    hr.read_exact_hashed(&mut magic)?;
    if &magic != SNAPSHOT_MAGIC {
        return Err(Error::new(ErrorKind::InvalidData, "invalid DNADS snapshot magic"));
    }
    let tag = hr.read_u8()?;
    let ver = hr.read_u8()?;
    let _res = hr.read_u16()?;
    if tag != TAG_ADAPTIVE_V2 || ver != SNAPSHOT_VERSION {
        return Err(Error::new(ErrorKind::InvalidData, "unsupported AdaptiveV2 snapshot tag/version"));
    }

    // 1. ChunkBase pool
    let n_chunks = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "ChunkBase pool")?;
    let mut chunks = Vec::with_capacity(n_chunks.min(4096));
    for _ in 0..n_chunks {
        let norm_sq = hr.read_f64()?;
        let data = hr.read_f32_box()?;
        chunks.push(Arc::new(ChunkBase { data, norm_sq }));
    }

    // 2. V2BaseDir pool
    let n_bases = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "V2BaseDir pool")?;
    let mut bases = Vec::with_capacity(n_bases.min(256));
    for _ in 0..n_bases {
        let dim = hr.read_u64()? as usize;
        let chunk_bits = hr.read_u32()?;
        if !(8..=12).contains(&chunk_bits) {
            return Err(Error::new(ErrorKind::InvalidData, "invalid chunk_bits in V2BaseDir"));
        }
        let root_shift = hr.read_u32()?;
        if root_shift > 28 || root_shift % 4 != 0 {
            return Err(Error::new(ErrorKind::InvalidData, "invalid root_shift in V2BaseDir"));
        }
        let norm_sq = hr.read_f64()?;
        let c_len = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "V2BaseDir chunks")?;
        let mut b_chunks = Vec::with_capacity(c_len.min(4096));
        for _ in 0..c_len {
            let cid = hr.read_u32()? as usize;
            b_chunks.push(pool_get(&chunks, cid, "ChunkBase")?);
        }
        bases.push(Arc::new(V2BaseDir {
            id: alloc_v2_base_id(),
            chunks: b_chunks.into_boxed_slice(),
            norm_sq,
            dim,
            chunk_bits,
            chunk_mask: (1usize << chunk_bits) - 1,
            root_shift,
        }));
    }

    // 3. LocalDense pool
    let n_ld = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "LocalDense pool")?;
    let mut local_denses = Vec::with_capacity(n_ld.min(4096));
    for _ in 0..n_ld {
        let c_local = hr.read_f64()?;
        let q_local = hr.read_f64()?;
        let data = hr.read_f32_box()?;
        local_denses.push(Arc::new(LocalDense {
            data,
            c_local,
            q_local,
        }));
    }

    // 4. SubRegion pool
    let n_subs = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "SubRegion pool")?;
    let mut subs = Vec::with_capacity(n_subs.min(4096));
    for _ in 0..n_subs {
        let stag = hr.read_u8()?;
        let c_sub = hr.read_f64()?;
        let q_sub = hr.read_f64()?;
        let sub = match stag {
            0 => {
                let klen = check_bound(hr.read_u32()? as usize, 256, "SubRegion keys")?;
                let mut keys = vec![0u8; klen];
                hr.read_exact_hashed(&mut keys)?;
                let deltas = hr.read_f32_box()?;
                if keys.len() != deltas.len() {
                    return Err(Error::new(ErrorKind::InvalidData, "SubRegion keys/deltas length mismatch"));
                }
                SubRegion::Sparse {
                    keys: keys.into_boxed_slice(),
                    deltas,
                    c_sub,
                    q_sub,
                }
            }
            1 => {
                let data = hr.read_f32_box()?;
                SubRegion::Dense { data, c_sub, q_sub }
            }
            _ => return Err(Error::new(ErrorKind::InvalidData, "bad SubRegion tag")),
        };
        subs.push(Arc::new(sub));
    }

    // 5. RegionNode pool
    let n_regs = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "RegionNode pool")?;
    let mut regs = Vec::with_capacity(n_regs.min(4096));
    for _ in 0..n_regs {
        let rtag = hr.read_u8()?;
        let reg = match rtag {
            0 => {
                let c_region = hr.read_f64()?;
                let q_region = hr.read_f64()?;
                let keys = hr.read_u16_box()?;
                let deltas = hr.read_f32_box()?;
                if keys.len() != deltas.len() {
                    return Err(Error::new(ErrorKind::InvalidData, "RegionNode::Sparse keys/deltas mismatch"));
                }
                RegionNode::Sparse {
                    keys,
                    deltas,
                    c_region,
                    q_region,
                }
            }
            1 => {
                let bitmap = hr.read_u16()?;
                let dense_sub_count = hr.read_u8()?;
                let total_sparse_entries = hr.read_u16()?;
                let c_region = hr.read_f64()?;
                let q_region = hr.read_f64()?;
                let slen = check_bound(hr.read_u32()? as usize, 16, "RegionNode::Split subs")?;
                if slen != bitmap.count_ones() as usize {
                    return Err(Error::new(ErrorKind::InvalidData, "RegionNode::Split bitmap/subs mismatch"));
                }
                let mut r_subs = Vec::with_capacity(slen);
                for _ in 0..slen {
                    let sid = hr.read_u32()? as usize;
                    r_subs.push(pool_get(&subs, sid, "SubRegion")?);
                }
                RegionNode::Split {
                    bitmap,
                    subs: r_subs.into_boxed_slice(),
                    dense_sub_count,
                    total_sparse_entries,
                    c_region,
                    q_region,
                }
            }
            2 => {
                let lid = hr.read_u32()? as usize;
                let d_local_diff = hr.read_f64()?;
                let local_q = hr.read_f64()?;
                let c_region = hr.read_f64()?;
                let q_region = hr.read_f64()?;
                let keys = hr.read_u16_box()?;
                let deltas = hr.read_f32_box()?;
                if keys.len() != deltas.len() {
                    return Err(Error::new(ErrorKind::InvalidData, "DenseOverlay keys/deltas mismatch"));
                }
                RegionNode::DenseOverlay {
                    local_base: pool_get(&local_denses, lid, "LocalDense")?,
                    keys,
                    deltas,
                    d_local_diff,
                    local_q,
                    c_region,
                    q_region,
                }
            }
            _ => return Err(Error::new(ErrorKind::InvalidData, "bad RegionNode tag")),
        };
        regs.push(Arc::new(reg));
    }

    // 6. ThinDirNode pool
    let n_dirs = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "ThinDirNode pool")?;
    let mut dirs: Vec<Arc<ThinDirNode>> = Vec::with_capacity(n_dirs.min(4096));
    for _ in 0..n_dirs {
        let dtag = hr.read_u8()?;
        let bitmap = hr.read_u16()?;
        let c_sum = hr.read_f64()?;
        let q_sum = hr.read_f64()?;
        let clen = check_bound(hr.read_u32()? as usize, 16, "ThinDirNode children")?;
        if clen != bitmap.count_ones() as usize {
            return Err(Error::new(ErrorKind::InvalidData, "ThinDirNode bitmap/children mismatch"));
        }
        let node = match dtag {
            0 => {
                let mut r_vec = Vec::with_capacity(clen);
                for _ in 0..clen {
                    let rid = hr.read_u32()? as usize;
                    r_vec.push(pool_get(&regs, rid, "RegionNode")?);
                }
                ThinDirNode::Leaf {
                    bitmap,
                    regions: r_vec.into_boxed_slice(),
                    c_sum,
                    q_sum,
                }
            }
            1 => {
                let mut c_vec = Vec::with_capacity(clen);
                for _ in 0..clen {
                    let cid = hr.read_u32()? as usize;
                    c_vec.push(pool_get(&dirs, cid, "ThinDirNode")?);
                }
                ThinDirNode::Internal {
                    bitmap,
                    children: c_vec.into_boxed_slice(),
                    c_sum,
                    q_sum,
                }
            }
            _ => return Err(Error::new(ErrorKind::InvalidData, "bad ThinDirNode tag")),
        };
        dirs.push(Arc::new(node));
    }

    // 7. Version table
    let n_vers = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "AdaptiveV2 versions")?;
    let mut out = Vec::with_capacity(n_vers.min(4096));
    for _ in 0..n_vers {
        let bid = hr.read_u32()? as usize;
        let rid = hr.read_u32()?;
        let overridden_count = hr.read_u32()? as usize;
        let config = AdaptiveV2Config {
            chunk_size: hr.read_u32()? as usize,
            split_threshold: hr.read_u32()? as usize,
            sub_dense_threshold: hr.read_u32()? as usize,
            merge_threshold: hr.read_u32()? as usize,
            coalesce_dense_subs: hr.read_u32()? as usize,
            overlay_threshold: hr.read_u32()? as usize,
        };
        out.push(AdaptiveV2 {
            base_dir: pool_get(&bases, bid, "V2BaseDir")?,
            root: if rid == u32::MAX {
                None
            } else {
                Some(pool_get(&dirs, rid as usize, "ThinDirNode")?)
            },
            overridden_count,
            config,
        });
    }

    hr.verify_checksum()?;
    Ok(out)
}

// =================================================================================================
// BitDeltaSet DAG-Deduplicated Snapshot Save & Load
// =================================================================================================

struct BitCollector {
    chunk_ids: FxHashMap<usize, u32>,
    chunks: Vec<Arc<BitChunkBase>>,
    base_ids: FxHashMap<usize, u32>,
    bases: Vec<(Arc<BitBaseDir>, Vec<u32>)>,
    ld_ids: FxHashMap<usize, u32>,
    lds: Vec<Arc<LocalBitDelta>>,
    reg_ids: FxHashMap<usize, u32>,
    regs: Vec<Arc<BitRegion>>,
    dir_ids: FxHashMap<usize, u32>,
    dirs: Vec<Arc<BitDirNode>>,
}

impl BitCollector {
    fn new() -> Self {
        Self {
            chunk_ids: fx_hashmap(),
            chunks: Vec::new(),
            base_ids: fx_hashmap(),
            bases: Vec::new(),
            ld_ids: fx_hashmap(),
            lds: Vec::new(),
            reg_ids: fx_hashmap(),
            regs: Vec::new(),
            dir_ids: fx_hashmap(),
            dirs: Vec::new(),
        }
    }

    fn intern_chunk(&mut self, c: &Arc<BitChunkBase>) -> u32 {
        let ptr = Arc::as_ptr(c) as usize;
        if let Some(&id) = self.chunk_ids.get(&ptr) { return id; }
        let id = self.chunks.len() as u32;
        self.chunk_ids.insert(ptr, id);
        self.chunks.push(Arc::clone(c));
        id
    }

    fn intern_base(&mut self, b: &Arc<BitBaseDir>) -> u32 {
        let ptr = Arc::as_ptr(b) as usize;
        if let Some(&id) = self.base_ids.get(&ptr) { return id; }
        let cids: Vec<u32> = b.chunks.iter().map(|c| self.intern_chunk(c)).collect();
        let id = self.bases.len() as u32;
        self.base_ids.insert(ptr, id);
        self.bases.push((Arc::clone(b), cids));
        id
    }

    fn intern_ld(&mut self, ld: &Arc<LocalBitDelta>) -> u32 {
        let ptr = Arc::as_ptr(ld) as usize;
        if let Some(&id) = self.ld_ids.get(&ptr) { return id; }
        let id = self.lds.len() as u32;
        self.ld_ids.insert(ptr, id);
        self.lds.push(Arc::clone(ld));
        id
    }

    fn intern_reg(&mut self, r: &Arc<BitRegion>) -> u32 {
        let ptr = Arc::as_ptr(r) as usize;
        if let Some(&id) = self.reg_ids.get(&ptr) { return id; }
        if let BitRegion::DenseOverlay { local_delta, .. } = r.as_ref() {
            self.intern_ld(local_delta);
        }
        let id = self.regs.len() as u32;
        self.reg_ids.insert(ptr, id);
        self.regs.push(Arc::clone(r));
        id
    }

    fn intern_dir(&mut self, d: &Arc<BitDirNode>) -> u32 {
        let ptr = Arc::as_ptr(d) as usize;
        if let Some(&id) = self.dir_ids.get(&ptr) { return id; }
        match d.as_ref() {
            BitDirNode::Leaf { regions, .. } => {
                for r in regions.iter() { self.intern_reg(r); }
            }
            BitDirNode::Internal { children, .. } => {
                for ch in children.iter() { self.intern_dir(ch); }
            }
        }
        let id = self.dirs.len() as u32;
        self.dir_ids.insert(ptr, id);
        self.dirs.push(Arc::clone(d));
        id
    }
}

/// Writes a DAG-deduplicated binary snapshot of `versions` (`BitDeltaSet`) with integrity checksum.
pub fn save_bitset_snapshot<W: Write>(
    versions: &[&BitDeltaSet],
    writer: W,
) -> io::Result<SnapshotStats> {
    let mut col = BitCollector::new();
    let mut ver_records = Vec::with_capacity(versions.len());
    for &v in versions {
        let bid = col.intern_base(&v.base_dir);
        let rid = match &v.root {
            Some(r) => col.intern_dir(r),
            None => u32::MAX,
        };
        ver_records.push((bid, rid, v.overridden_count as u32, v.config));
    }

    let mut hw = HashWriter::new(writer);
    hw.write_bytes(SNAPSHOT_MAGIC)?;
    hw.write_u8(TAG_BITSET)?;
    hw.write_u8(SNAPSHOT_VERSION)?;
    hw.write_u16(0)?;

    // 1. BitChunkBase pool
    hw.write_u32(col.chunks.len() as u32)?;
    for c in &col.chunks {
        hw.write_u32(c.popcount)?;
        hw.write_u64_fixed(&c.words)?;
    }

    // 2. BitBaseDir pool
    hw.write_u32(col.bases.len() as u32)?;
    for (b, cids) in &col.bases {
        hw.write_u64(b.num_bits as u64)?;
        hw.write_u64(b.total_popcount)?;
        hw.write_u32(b.root_shift)?;
        hw.write_u32(cids.len() as u32)?;
        for &cid in cids { hw.write_u32(cid)?; }
    }

    // 3. LocalBitDelta pool
    hw.write_u32(col.lds.len() as u32)?;
    for ld in &col.lds {
        hw.write_u32(ld.popcount)?;
        hw.write_u64_fixed(&ld.words)?;
    }

    // 4. BitRegion pool
    hw.write_u32(col.regs.len() as u32)?;
    for r in &col.regs {
        match r.as_ref() {
            BitRegion::Sparse { flips, signed_diff } => {
                hw.write_u8(0)?;
                hw.write_i32(*signed_diff)?;
                hw.write_u16_slice(flips)?;
            }
            BitRegion::DenseOverlay {
                local_delta,
                overlay,
                flip_count,
                signed_diff,
            } => {
                hw.write_u8(1)?;
                let lid = col.ld_ids[&(Arc::as_ptr(local_delta) as usize)];
                hw.write_u32(lid)?;
                hw.write_u32(*flip_count)?;
                hw.write_i32(*signed_diff)?;
                hw.write_u16_slice(overlay)?;
            }
        }
    }

    // 5. BitDirNode pool (bottom-up post-order!)
    hw.write_u32(col.dirs.len() as u32)?;
    for d in &col.dirs {
        match d.as_ref() {
            BitDirNode::Leaf {
                bitmap,
                regions,
                signed_diff,
                flip_count,
            } => {
                hw.write_u8(0)?;
                hw.write_u16(*bitmap)?;
                hw.write_i64(*signed_diff)?;
                hw.write_u64(*flip_count)?;
                hw.write_u32(regions.len() as u32)?;
                for r in regions.iter() {
                    hw.write_u32(col.reg_ids[&(Arc::as_ptr(r) as usize)])?;
                }
            }
            BitDirNode::Internal {
                bitmap,
                children,
                signed_diff,
                flip_count,
            } => {
                hw.write_u8(1)?;
                hw.write_u16(*bitmap)?;
                hw.write_i64(*signed_diff)?;
                hw.write_u64(*flip_count)?;
                hw.write_u32(children.len() as u32)?;
                for ch in children.iter() {
                    hw.write_u32(col.dir_ids[&(Arc::as_ptr(ch) as usize)])?;
                }
            }
        }
    }

    // 6. Version table
    hw.write_u32(ver_records.len() as u32)?;
    for (bid, rid, ovr, cfg) in &ver_records {
        hw.write_u32(*bid)?;
        hw.write_u32(*rid)?;
        hw.write_u32(*ovr)?;
        hw.write_u32(cfg.sparse_to_dense as u32)?;
        hw.write_u32(cfg.dense_to_sparse as u32)?;
        hw.write_u32(cfg.overlay_threshold as u32)?;
    }

    let bytes_written = hw.finish()?;
    Ok(SnapshotStats {
        bytes_written,
        num_versions: versions.len(),
        unique_bases: col.bases.len(),
        unique_base_chunks: col.chunks.len(),
        unique_local_dense: col.lds.len(),
        unique_regions: col.regs.len(),
        unique_dir_nodes: col.dirs.len(),
    })
}

/// Loads a DAG-deduplicated `BitDeltaSet` snapshot, verifying checksum and restoring exact `Arc` sharing!
pub fn load_bitset_snapshot<R: Read>(reader: R) -> io::Result<Vec<BitDeltaSet>> {
    let mut hr = HashReader::new(reader);
    let mut magic = [0u8; 4];
    hr.read_exact_hashed(&mut magic)?;
    if &magic != SNAPSHOT_MAGIC {
        return Err(Error::new(ErrorKind::InvalidData, "invalid DNADS snapshot magic"));
    }
    let tag = hr.read_u8()?;
    let ver = hr.read_u8()?;
    let _res = hr.read_u16()?;
    if tag != TAG_BITSET || ver != SNAPSHOT_VERSION {
        return Err(Error::new(ErrorKind::InvalidData, "unsupported BitDeltaSet snapshot tag/version"));
    }

    let n_chunks = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "BitChunkBase pool")?;
    let mut chunks = Vec::with_capacity(n_chunks.min(4096));
    for _ in 0..n_chunks {
        let popcount = hr.read_u32()?;
        let words = hr.read_u64_fixed_64()?;
        chunks.push(Arc::new(BitChunkBase { words, popcount }));
    }

    let n_bases = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "BitBaseDir pool")?;
    let mut bases = Vec::with_capacity(n_bases.min(256));
    for _ in 0..n_bases {
        let num_bits = hr.read_u64()? as usize;
        let total_popcount = hr.read_u64()?;
        let root_shift = hr.read_u32()?;
        if root_shift > 28 || root_shift % 4 != 0 {
            return Err(Error::new(ErrorKind::InvalidData, "invalid root_shift in BitBaseDir"));
        }
        let clen = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "BitBaseDir chunks")?;
        let mut bc = Vec::with_capacity(clen.min(4096));
        for _ in 0..clen {
            bc.push(pool_get(&chunks, hr.read_u32()? as usize, "BitChunkBase")?);
        }
        bases.push(Arc::new(BitBaseDir {
            id: alloc_bit_base_id(),
            chunks: bc.into_boxed_slice(),
            total_popcount,
            num_bits,
            root_shift,
        }));
    }

    let n_lds = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "LocalBitDelta pool")?;
    let mut lds = Vec::with_capacity(n_lds.min(4096));
    for _ in 0..n_lds {
        let popcount = hr.read_u32()?;
        let words = hr.read_u64_fixed_64()?;
        lds.push(Arc::new(LocalBitDelta { words, popcount }));
    }

    let n_regs = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "BitRegion pool")?;
    let mut regs = Vec::with_capacity(n_regs.min(4096));
    for _ in 0..n_regs {
        let rtag = hr.read_u8()?;
        let reg = match rtag {
            0 => {
                let signed_diff = hr.read_i32()?;
                let flips = hr.read_u16_box()?;
                BitRegion::Sparse { flips, signed_diff }
            }
            1 => {
                let lid = hr.read_u32()? as usize;
                let flip_count = hr.read_u32()?;
                let signed_diff = hr.read_i32()?;
                let overlay = hr.read_u16_box()?;
                BitRegion::DenseOverlay {
                    local_delta: pool_get(&lds, lid, "LocalBitDelta")?,
                    overlay,
                    flip_count,
                    signed_diff,
                }
            }
            _ => return Err(Error::new(ErrorKind::InvalidData, "bad BitRegion tag")),
        };
        regs.push(Arc::new(reg));
    }

    let n_dirs = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "BitDirNode pool")?;
    let mut dirs: Vec<Arc<BitDirNode>> = Vec::with_capacity(n_dirs.min(4096));
    for _ in 0..n_dirs {
        let dtag = hr.read_u8()?;
        let bitmap = hr.read_u16()?;
        let signed_diff = hr.read_i64()?;
        let flip_count = hr.read_u64()?;
        let clen = check_bound(hr.read_u32()? as usize, 16, "BitDirNode children")?;
        if clen != bitmap.count_ones() as usize {
            return Err(Error::new(ErrorKind::InvalidData, "BitDirNode bitmap/children mismatch"));
        }
        let node = match dtag {
            0 => {
                let mut rv = Vec::with_capacity(clen);
                for _ in 0..clen { rv.push(pool_get(&regs, hr.read_u32()? as usize, "BitRegion")?); }
                BitDirNode::Leaf {
                    bitmap,
                    regions: rv.into_boxed_slice(),
                    signed_diff,
                    flip_count,
                }
            }
            1 => {
                let mut cv = Vec::with_capacity(clen);
                for _ in 0..clen { cv.push(pool_get(&dirs, hr.read_u32()? as usize, "BitDirNode")?); }
                BitDirNode::Internal {
                    bitmap,
                    children: cv.into_boxed_slice(),
                    signed_diff,
                    flip_count,
                }
            }
            _ => return Err(Error::new(ErrorKind::InvalidData, "bad BitDirNode tag")),
        };
        dirs.push(Arc::new(node));
    }

    let n_vers = check_bound(hr.read_u32()? as usize, MAX_POOL_LEN, "BitDeltaSet versions")?;
    let mut out = Vec::with_capacity(n_vers.min(4096));
    for _ in 0..n_vers {
        let bid = hr.read_u32()? as usize;
        let rid = hr.read_u32()?;
        let overridden_count = hr.read_u32()? as usize;
        let config = BitDeltaConfig {
            sparse_to_dense: hr.read_u32()? as usize,
            dense_to_sparse: hr.read_u32()? as usize,
            overlay_threshold: hr.read_u32()? as usize,
        };
        out.push(BitDeltaSet {
            base_dir: pool_get(&bases, bid, "BitBaseDir")?,
            root: if rid == u32::MAX { None } else { Some(pool_get(&dirs, rid as usize, "BitDirNode")?) },
            overridden_count,
            config,
        });
    }

    hr.verify_checksum()?;
    Ok(out)
}

// =================================================================================================
// Append-Only Streaming Delta WAL (`DeltaWalWriter` / `replay_delta_wal`)
// =================================================================================================

/// Streaming append-only write-ahead log for `AdaptiveV2` fork+edit commits.
pub struct DeltaWalWriter<W: Write> {
    inner: W,
    bytes_written: u64,
    records: usize,
}

impl<W: Write> DeltaWalWriter<W> {
    pub fn create(mut inner: W) -> io::Result<Self> {
        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(WAL_MAGIC);
        hdr[4] = WAL_VERSION;
        inner.write_all(&hdr)?;
        Ok(Self {
            inner,
            bytes_written: 8,
            records: 0,
        })
    }

    /// Appends a new version forked from `parent_idx` with sparse coordinate `edits`.
    pub fn append_commit(&mut self, parent_idx: u32, edits: &[(usize, f32)]) -> io::Result<()> {
        let mut rec = Vec::with_capacity(16 + edits.len() * 8);
        rec.extend_from_slice(&parent_idx.to_le_bytes());
        rec.extend_from_slice(&(edits.len() as u32).to_le_bytes());
        for &(idx, val) in edits {
            rec.extend_from_slice(&(idx as u32).to_le_bytes());
            rec.extend_from_slice(&val.to_le_bytes());
        }
        let csum = fnv1a_update(FNV_OFFSET, &rec);
        rec.extend_from_slice(&csum.to_le_bytes());
        self.inner.write_all(&rec)?;
        self.bytes_written += rec.len() as u64;
        self.records += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }

    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    pub fn records(&self) -> usize {
        self.records
    }
}

/// Replays a `DeltaWal` stream onto an existing `Vec<AdaptiveV2>` (e.g., loaded from snapshot).
/// Returns the number of replayed commits.
pub fn replay_delta_wal<R: Read>(mut reader: R, versions: &mut Vec<AdaptiveV2>) -> io::Result<usize> {
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr)?;
    if &hdr[0..4] != WAL_MAGIC || hdr[4] != WAL_VERSION {
        return Err(Error::new(ErrorKind::InvalidData, "invalid DWAL header"));
    }

    let mut count = 0usize;
    let mut head = [0u8; 8];
    loop {
        match reader.read_exact(&mut head) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let parent_idx = u32::from_le_bytes(head[0..4].try_into().unwrap()) as usize;
        let n_edits = check_bound(
            u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize,
            MAX_WAL_EDITS,
            "WAL edits",
        )?;
        if parent_idx >= versions.len() {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("WAL parent_idx {parent_idx} out of range (len={})", versions.len()),
            ));
        }

        let mut payload = vec![0u8; n_edits * 8];
        reader.read_exact(&mut payload)?;
        let mut csum_b = [0u8; 8];
        reader.read_exact(&mut csum_b)?;
        let got_csum = u64::from_le_bytes(csum_b);

        let mut h = fnv1a_update(FNV_OFFSET, &head);
        h = fnv1a_update(h, &payload);
        if h != got_csum {
            return Err(Error::new(ErrorKind::InvalidData, "WAL record checksum mismatch"));
        }

        let mut next = versions[parent_idx].fork();
        for chunk in payload.chunks_exact(8) {
            let idx = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
            let val = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            next.set(idx, val);
        }
        versions.push(next);
        count += 1;
    }
    Ok(count)
}

/// Crash-tolerant WAL replay: stops cleanly before any truncated or torn tail record
/// (e.g., power loss mid-write) and returns `(replayed_commits, had_torn_tail)`.
pub fn replay_delta_wal_recover<R: Read>(
    mut reader: R,
    versions: &mut Vec<AdaptiveV2>,
) -> io::Result<(usize, bool)> {
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr)?;
    if &hdr[0..4] != WAL_MAGIC || hdr[4] != WAL_VERSION {
        return Err(Error::new(ErrorKind::InvalidData, "invalid DWAL header"));
    }

    let mut count = 0usize;
    let mut head = [0u8; 8];
    loop {
        let mut got = 0usize;
        while got < 8 {
            let n = reader.read(&mut head[got..])?;
            if n == 0 {
                return Ok((count, got > 0));
            }
            got += n;
        }
        let parent_idx = u32::from_le_bytes(head[0..4].try_into().unwrap()) as usize;
        let n_edits = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
        if parent_idx >= versions.len() || n_edits > MAX_WAL_EDITS {
            return Ok((count, true));
        }

        let mut payload = vec![0u8; n_edits * 8];
        if reader.read_exact(&mut payload).is_err() {
            return Ok((count, true));
        }
        let mut csum_b = [0u8; 8];
        if reader.read_exact(&mut csum_b).is_err() {
            return Ok((count, true));
        }
        let got_csum = u64::from_le_bytes(csum_b);

        let mut h = fnv1a_update(FNV_OFFSET, &head);
        h = fnv1a_update(h, &payload);
        if h != got_csum {
            return Ok((count, true));
        }

        let mut next = versions[parent_idx].fork();
        for chunk in payload.chunks_exact(8) {
            let idx = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
            let val = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            next.set(idx, val);
        }
        versions.push(next);
        count += 1;
    }
}
