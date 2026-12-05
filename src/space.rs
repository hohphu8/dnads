//! Universal Persistent Space Container (`DnadsSpace`) for DNADS v1.2.
//!
//! Unifies `AdaptiveV2` (continuous `f32` spaces) and `BitDeltaSet` (binary bitset spaces)
//! with version labels, parent lineage (chains or branching trees), optional dimension names,
//! notes, and DAG-deduplicated single-file persistence (`DSPC` format with FNV-1a-64 checksum).
//!
//! All internal fields (`dim`, `dim_names`, `versions`, `payload`, and lookup indices) are
//! encapsulated to keep metadata and lookup tables strictly synchronized.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Error, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use crate::batch::BatchSearchEngine;
use crate::bitset::{BitBatchEngine, BitDeltaSet};
use crate::storage::{
    load_adaptive_v2_snapshot, load_bitset_snapshot, save_adaptive_v2_snapshot,
    save_bitset_snapshot,
};
use crate::AlgebraVec;

const SPACE_MAGIC: &[u8; 4] = b"DSPC";
const SPACE_VERSION: u8 = 1;

const MAX_SPACE_DIMS: usize = 16_777_216;
const MAX_SPACE_VERSIONS: usize = 16_777_216;
const MAX_META_STR_LEN: usize = 1_048_576;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Space storage kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceKind {
    Vector = 1,
    Bitset = 2,
}

/// Metadata for a single version stored in a `DnadsSpace`.
#[derive(Clone, Debug)]
pub struct VersionMeta {
    pub label: String,
    pub parent: Option<usize>,
    pub note: String,
}

/// Underlying version payload (all versions share the space's dimensionality).
#[derive(Clone, Debug)]
pub enum SpacePayload {
    Vector(Vec<AdaptiveV2>),
    Bitset(Vec<BitDeltaSet>),
}

/// Universal persistent DNADS space (vector or bitset, linear chain or branching tree).
#[derive(Clone, Debug)]
pub struct DnadsSpace {
    dim: usize,
    dim_names: Vec<String>,
    versions: Vec<VersionMeta>,
    payload: SpacePayload,
    label_index: HashMap<String, usize>,
    dim_index: HashMap<String, usize>,
}

impl DnadsSpace {
    fn build_indices(
        versions: &[VersionMeta],
        dim_names: &[String],
    ) -> (HashMap<String, usize>, HashMap<String, usize>) {
        let mut label_index = HashMap::with_capacity(versions.len());
        for (i, v) in versions.iter().enumerate() {
            label_index.insert(v.label.clone(), i);
        }
        let mut dim_index = HashMap::with_capacity(dim_names.len());
        for (i, n) in dim_names.iter().enumerate() {
            dim_index.insert(n.clone(), i);
        }
        (label_index, dim_index)
    }

    /// Creates a new `Vector` space initialized with root version 0.
    pub fn new_vector(
        base: &[f32],
        dim_names: Vec<String>,
        root_label: impl Into<String>,
        root_note: impl Into<String>,
    ) -> Self {
        let dim = base.len().max(1);
        let cfg = AdaptiveV2Config {
            overlay_threshold: 64,
            ..AdaptiveV2Config::default()
        };
        let root = AdaptiveV2::from_slice_with_config(base, cfg);
        let versions = vec![VersionMeta {
            label: root_label.into(),
            parent: None,
            note: root_note.into(),
        }];
        let (label_index, dim_index) = Self::build_indices(&versions, &dim_names);
        Self {
            dim,
            dim_names,
            versions,
            payload: SpacePayload::Vector(vec![root]),
            label_index,
            dim_index,
        }
    }

    /// Creates a new `Bitset` space initialized with root version 0.
    pub fn new_bitset(
        num_bits: usize,
        base_words: &[u64],
        dim_names: Vec<String>,
        root_label: impl Into<String>,
        root_note: impl Into<String>,
    ) -> Self {
        let dim = num_bits.max(1);
        let root = BitDeltaSet::from_words(dim, base_words);
        let versions = vec![VersionMeta {
            label: root_label.into(),
            parent: None,
            note: root_note.into(),
        }];
        let (label_index, dim_index) = Self::build_indices(&versions, &dim_names);
        Self {
            dim,
            dim_names,
            versions,
            payload: SpacePayload::Bitset(vec![root]),
            label_index,
            dim_index,
        }
    }

    #[inline]
    pub fn kind(&self) -> SpaceKind {
        match self.payload {
            SpacePayload::Vector(_) => SpaceKind::Vector,
            SpacePayload::Bitset(_) => SpaceKind::Bitset,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn dim_names(&self) -> &[String] {
        &self.dim_names
    }

    #[inline]
    pub fn versions(&self) -> &[VersionMeta] {
        &self.versions
    }

    #[inline]
    pub fn payload(&self) -> &SpacePayload {
        &self.payload
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.versions.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.versions.is_empty()
    }

    /// Returns a label guaranteed not to collide with existing labels in this space.
    pub fn make_unique_label(&self, desired: &str) -> String {
        if !self.label_index.contains_key(desired) {
            return desired.to_string();
        }
        let mut suffix = 2usize;
        loop {
            let cand = format!("{desired}#{suffix}");
            if !self.label_index.contains_key(&cand) {
                return cand;
            }
            suffix += 1;
        }
    }

    /// Resolves a version specifier: exact label, `latest`/`HEAD`/`-1`, negative offset `-k`, or 0-based index.
    pub fn resolve_version(&self, spec: &str) -> Option<usize> {
        if self.versions.is_empty() {
            return None;
        }
        if let Some(&idx) = self.label_index.get(spec) {
            return Some(idx);
        }
        if spec.eq_ignore_ascii_case("latest") || spec.eq_ignore_ascii_case("head") {
            return Some(self.versions.len() - 1);
        }
        if let Ok(signed) = spec.parse::<isize>() {
            if signed >= 0 {
                let u = signed as usize;
                return (u < self.versions.len()).then_some(u);
            } else {
                let back = (-signed) as usize;
                if back <= self.versions.len() {
                    return Some(self.versions.len() - back);
                }
            }
        }
        None
    }

    /// Resolves a dimension specifier by name or 0-based numeric index.
    pub fn resolve_dim(&self, spec: &str) -> Option<usize> {
        if let Some(&idx) = self.dim_index.get(spec) {
            return Some(idx);
        }
        if let Ok(u) = spec.parse::<usize>()
            && u < self.dim
        {
            return Some(u);
        }
        None
    }

    pub fn dim_name(&self, idx: usize) -> String {
        self.dim_names
            .get(idx)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("d{idx}"))
    }

    /// Applies initial sparse edits directly to root version 0 (only allowed when `len() == 1`).
    pub fn apply_root_vector_edits(&mut self, edits: &[(usize, f32)]) -> io::Result<()> {
        if self.versions.len() != 1 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "root edits are only permitted before forking child versions",
            ));
        }
        for &(idx, _) in edits {
            if idx >= self.dim {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("dimension index {idx} out of range (dim={})", self.dim),
                ));
            }
        }
        let SpacePayload::Vector(vec) = &mut self.payload else {
            return Err(Error::new(ErrorKind::InvalidInput, "space is Bitset, not Vector"));
        };
        for &(idx, val) in edits {
            vec[0].set(idx, val);
        }
        Ok(())
    }

    /// Applies initial bit edits directly to root version 0 (only allowed when `len() == 1`).
    pub fn apply_root_bitset_edits(&mut self, sets: &[(usize, bool)]) -> io::Result<()> {
        if self.versions.len() != 1 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "root edits are only permitted before forking child versions",
            ));
        }
        for &(idx, _) in sets {
            if idx >= self.dim {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("bit index {idx} out of range (dim={})", self.dim),
                ));
            }
        }
        let SpacePayload::Bitset(vec) = &mut self.payload else {
            return Err(Error::new(ErrorKind::InvalidInput, "space is Vector, not Bitset"));
        };
        for &(idx, b) in sets {
            vec[0].set(idx, b);
        }
        Ok(())
    }

    /// Forks a new vector version from `parent` applying sparse `(dim_idx, value)` edits.
    /// Rejects duplicate labels (`AlreadyExists`) and out-of-bounds indices (`InvalidInput`).
    pub fn fork_vector(
        &mut self,
        parent: usize,
        label: impl Into<String>,
        note: impl Into<String>,
        edits: &[(usize, f32)],
    ) -> io::Result<usize> {
        let label_str = label.into();
        if self.label_index.contains_key(&label_str) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("duplicate version label `{label_str}`"),
            ));
        }
        for &(idx, _) in edits {
            if idx >= self.dim {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("dimension index {idx} out of range (dim={})", self.dim),
                ));
            }
        }
        let SpacePayload::Vector(vec) = &mut self.payload else {
            return Err(Error::new(ErrorKind::InvalidInput, "space is Bitset, not Vector"));
        };
        if parent >= vec.len() {
            return Err(Error::new(ErrorKind::InvalidInput, "parent index out of range"));
        }
        let mut next = vec[parent].fork();
        for &(idx, val) in edits {
            next.set(idx, val);
        }
        let id = vec.len();
        self.label_index.insert(label_str.clone(), id);
        self.versions.push(VersionMeta {
            label: label_str,
            parent: Some(parent),
            note: note.into(),
        });
        vec.push(next);
        Ok(id)
    }

    /// Forks a new bitset version from `parent` applying explicit `(bit_idx, val)` sets and `flips`.
    /// Rejects duplicate labels (`AlreadyExists`) and out-of-bounds indices (`InvalidInput`).
    pub fn fork_bitset(
        &mut self,
        parent: usize,
        label: impl Into<String>,
        note: impl Into<String>,
        sets: &[(usize, bool)],
        flips: &[usize],
    ) -> io::Result<usize> {
        let label_str = label.into();
        if self.label_index.contains_key(&label_str) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("duplicate version label `{label_str}`"),
            ));
        }
        for &(idx, _) in sets {
            if idx >= self.dim {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("bit index {idx} out of range (dim={})", self.dim),
                ));
            }
        }
        for &idx in flips {
            if idx >= self.dim {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("bit index {idx} out of range (dim={})", self.dim),
                ));
            }
        }
        let SpacePayload::Bitset(vec) = &mut self.payload else {
            return Err(Error::new(ErrorKind::InvalidInput, "space is Vector, not Bitset"));
        };
        if parent >= vec.len() {
            return Err(Error::new(ErrorKind::InvalidInput, "parent index out of range"));
        }
        let mut next = vec[parent].fork();
        for &(idx, val) in sets {
            next.set(idx, val);
        }
        for &idx in flips {
            next.flip(idx);
        }
        let id = vec.len();
        self.label_index.insert(label_str.clone(), id);
        self.versions.push(VersionMeta {
            label: label_str,
            parent: Some(parent),
            note: note.into(),
        });
        vec.push(next);
        Ok(id)
    }

    /// Walks ancestor chain `[root, ..., id]`.
    pub fn path_from_root(&self, mut id: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut guard = 0usize;
        while guard <= self.versions.len() {
            path.push(id);
            match self.versions[id].parent {
                Some(p) if p != id => id = p,
                _ => break,
            }
            guard += 1;
        }
        path.reverse();
        path
    }

    /// Finds the Lowest Common Ancestor `(lca_id, dist_a, dist_b)` between versions `a` and `b`.
    pub fn find_lca(&self, a: usize, b: usize) -> Option<(usize, usize, usize)> {
        let pa = self.path_from_root(a);
        let pb = self.path_from_root(b);
        let mut common = 0usize;
        while common < pa.len() && common < pb.len() && pa[common] == pb[common] {
            common += 1;
        }
        if common == 0 {
            return None;
        }
        let lca = pa[common - 1];
        Some((lca, pa.len() - common, pb.len() - common))
    }

    /// Exact distance between versions `a` and `b` (`L2` for Vector, `Hamming` for Bitset).
    pub fn pair_distance(&self, a: usize, b: usize) -> f64 {
        match &self.payload {
            SpacePayload::Vector(v) => v[a].distance_squared(&v[b]).sqrt(),
            SpacePayload::Bitset(v) => v[a].hamming_distance(&v[b]) as f64,
        }
    }

    /// Exact similarity between versions `a` and `b` (`cosine` for Vector, `Jaccard` for Bitset).
    pub fn pair_similarity(&self, a: usize, b: usize) -> f64 {
        match &self.payload {
            SpacePayload::Vector(v) => v[a].cosine(&v[b]),
            SpacePayload::Bitset(v) => v[a].jaccard(&v[b]),
        }
    }

    /// Computes Top-K dimensions with largest absolute difference between `a` and `b`.
    /// Returns `(dim_idx, val_a, val_b, abs_diff)`.
    pub fn top_diff_dims(&self, a: usize, b: usize, top_k: usize) -> Vec<(usize, f32, f32, f32)> {
        let mut diffs = Vec::new();
        match &self.payload {
            SpacePayload::Vector(v) => {
                for i in 0..self.dim {
                    let va = v[a].get(i);
                    let vb = v[b].get(i);
                    let d = (vb - va).abs();
                    if d > 0.0 {
                        diffs.push((i, va, vb, d));
                    }
                }
            }
            SpacePayload::Bitset(v) => {
                let wa = v[a].to_words();
                let wb = v[b].to_words();
                for (wi, (&xa, &xb)) in wa.iter().zip(wb.iter()).enumerate() {
                    let mut x = xa ^ xb;
                    while x != 0 {
                        let bit = x.trailing_zeros() as usize;
                        let idx = (wi << 6) + bit;
                        if idx < self.dim {
                            let va = if ((xa >> bit) & 1) != 0 { 1.0 } else { 0.0 };
                            let vb = if ((xb >> bit) & 1) != 0 { 1.0 } else { 0.0 };
                            diffs.push((idx, va, vb, 1.0));
                        }
                        x &= x - 1;
                    }
                }
            }
        }
        diffs.sort_by(|x, y| y.3.total_cmp(&x.3).then_with(|| x.0.cmp(&y.0)));
        diffs.truncate(top_k);
        diffs
    }

    /// Exact 1-vs-K Top-K search using an external `f32` vector query (Vector space).
    pub fn top_k_vector_query(
        &self,
        query: &[f32],
        k: usize,
        threads: usize,
    ) -> io::Result<Vec<(usize, f64)>> {
        let SpacePayload::Vector(v) = &self.payload else {
            return Err(Error::new(ErrorKind::InvalidInput, "space is not Vector"));
        };
        if query.len() != self.dim {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("query len {} != space dim {}", query.len(), self.dim),
            ));
        }
        let refs: Vec<&AdaptiveV2> = v.iter().collect();
        let hits = if threads <= 1 {
            BatchSearchEngine::top_k_cosine(query, &refs, k)
        } else {
            BatchSearchEngine::top_k_cosine_parallel(query, &refs, k, threads)
        };
        Ok(hits.into_iter().map(|h| (h.index, h.score)).collect())
    }

    /// Exact 1-vs-K Top-K search using an external packed `u64` bitset query (Bitset space).
    pub fn top_k_bitset_query(
        &self,
        q_words: &[u64],
        k: usize,
        threads: usize,
    ) -> io::Result<Vec<(usize, f64)>> {
        let SpacePayload::Bitset(v) = &self.payload else {
            return Err(Error::new(ErrorKind::InvalidInput, "space is not Bitset"));
        };
        let refs: Vec<&BitDeltaSet> = v.iter().collect();
        let hits = BitBatchEngine::top_k_jaccard(q_words, &refs, k, threads);
        Ok(hits.into_iter().map(|h| (h.index, h.score)).collect())
    }

    /// Computes exact centroid vector for `indices` (Vector: exact mean via CK9 DAG propagation;
    /// Bitset: exact per-bit frequency in `[0.0, 1.0]`).
    pub fn exact_centroid_subset(&self, indices: &[usize]) -> Vec<f32> {
        assert!(!indices.is_empty());
        match &self.payload {
            SpacePayload::Vector(v) => {
                let refs: Vec<&AdaptiveV2> = indices.iter().map(|&i| &v[i]).collect();
                BatchSearchEngine::exact_centroid(&refs)
            }
            SpacePayload::Bitset(v) => {
                let mut counts = vec![0u64; self.dim];
                for &id in indices {
                    let words = v[id].to_words();
                    for (wi, &w) in words.iter().enumerate() {
                        let mut x = w;
                        while x != 0 {
                            let b = x.trailing_zeros() as usize;
                            let idx = (wi << 6) + b;
                            if idx < self.dim {
                                counts[idx] += 1;
                            }
                            x &= x - 1;
                        }
                    }
                }
                let inv = 1.0 / (indices.len() as f64);
                counts.into_iter().map(|c| (c as f64 * inv) as f32).collect()
            }
        }
    }

    // =============================================================================================
    // Persistence: Atomic Single-File `.dnad` Space (`DSPC` v1)
    // =============================================================================================

    /// Atomically writes the space to `path` via a sibling temp file, `sync_data()`, and `rename()`.
    /// On crash or I/O error, any previously existing file at `path` remains intact.
    pub fn save_to_path<P: AsRef<Path>>(&self, path: P) -> io::Result<u64> {
        let target = path.as_ref();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_name = format!(
            ".{}.tmp.{pid}.{seq}",
            target
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("dnads")
        );
        let tmp_path: PathBuf = match target.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };

        let write_res = (|| -> io::Result<u64> {
            let file = File::create(&tmp_path)?;
            let mut bw = BufWriter::new(file);
            let bytes = self.save(&mut bw)?;
            let file = bw.into_inner().map_err(|e| e.into_error())?;
            file.sync_data()?;
            Ok(bytes)
        })();

        match write_res {
            Ok(bytes) => {
                if let Err(e) = fs::rename(&tmp_path, target) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(e);
                }
                Ok(bytes)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }

    pub fn load_from_path<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        Self::load(BufReader::new(f))
    }

    pub fn save<W: Write>(&self, mut w: W) -> io::Result<u64> {
        let mut header_bytes = 0u64;
        let kind_byte = self.kind() as u8;
        w.write_all(SPACE_MAGIC)?;
        w.write_all(&[SPACE_VERSION, kind_byte, 0, 0])?;
        w.write_all(&(self.dim as u64).to_le_bytes())?;
        header_bytes += 16;

        // Dimension names
        w.write_all(&(self.dim_names.len() as u32).to_le_bytes())?;
        header_bytes += 4;
        for name in &self.dim_names {
            let b = name.as_bytes();
            w.write_all(&(b.len() as u32).to_le_bytes())?;
            w.write_all(b)?;
            header_bytes += 4 + b.len() as u64;
        }

        // Version metadata
        w.write_all(&(self.versions.len() as u32).to_le_bytes())?;
        header_bytes += 4;
        for vm in &self.versions {
            let lb = vm.label.as_bytes();
            w.write_all(&(lb.len() as u32).to_le_bytes())?;
            w.write_all(lb)?;
            let parent_u32 = vm.parent.map_or(u32::MAX, |p| p as u32);
            w.write_all(&parent_u32.to_le_bytes())?;
            let nb = vm.note.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes())?;
            w.write_all(nb)?;
            header_bytes += 12 + lb.len() as u64 + nb.len() as u64;
        }

        let payload_bytes = match &self.payload {
            SpacePayload::Vector(v) => {
                let refs: Vec<&AdaptiveV2> = v.iter().collect();
                save_adaptive_v2_snapshot(&refs, &mut w)?.bytes_written
            }
            SpacePayload::Bitset(v) => {
                let refs: Vec<&BitDeltaSet> = v.iter().collect();
                save_bitset_snapshot(&refs, &mut w)?.bytes_written
            }
        };
        w.flush()?;
        Ok(header_bytes + payload_bytes)
    }

    pub fn load<R: Read>(mut r: R) -> io::Result<Self> {
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr)?;
        if &hdr[0..4] != SPACE_MAGIC {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "not a DNADS Space file (bad DSPC magic)",
            ));
        }
        if hdr[4] != SPACE_VERSION {
            return Err(Error::new(ErrorKind::InvalidData, "unsupported DSPC version"));
        }
        let kind = match hdr[5] {
            1 => SpaceKind::Vector,
            2 => SpaceKind::Bitset,
            _ => return Err(Error::new(ErrorKind::InvalidData, "unknown space kind")),
        };

        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let dim = u64::from_le_bytes(b8) as usize;
        if dim == 0 || dim > MAX_SPACE_DIMS {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("invalid space dim {dim} (must be 1..={MAX_SPACE_DIMS})"),
            ));
        }

        let read_u32 = |r: &mut R| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_str = |r: &mut R| -> io::Result<String> {
            let n = read_u32(r)? as usize;
            if n > MAX_META_STR_LEN {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!("metadata string length {n} exceeds limit {MAX_META_STR_LEN}"),
                ));
            }
            let mut buf = vec![0u8; n];
            r.read_exact(&mut buf)?;
            String::from_utf8(buf).map_err(|e| Error::new(ErrorKind::InvalidData, e))
        };

        let nd = read_u32(&mut r)? as usize;
        if nd > MAX_SPACE_DIMS {
            return Err(Error::new(ErrorKind::InvalidData, "dim_names count exceeds limit"));
        }
        let mut dim_names = Vec::with_capacity(nd.min(4096));
        for _ in 0..nd {
            dim_names.push(read_str(&mut r)?);
        }

        let nv = read_u32(&mut r)? as usize;
        if nv == 0 || nv > MAX_SPACE_VERSIONS {
            return Err(Error::new(ErrorKind::InvalidData, "version count out of bounds"));
        }
        let mut versions = Vec::with_capacity(nv.min(4096));
        for _ in 0..nv {
            let label = read_str(&mut r)?;
            let p_raw = read_u32(&mut r)?;
            let parent = if p_raw == u32::MAX {
                None
            } else {
                let p = p_raw as usize;
                if p >= nv {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        format!("version parent index {p} out of bounds (nv={nv})"),
                    ));
                }
                Some(p)
            };
            let note = read_str(&mut r)?;
            versions.push(VersionMeta { label, parent, note });
        }

        let payload = match kind {
            SpaceKind::Vector => SpacePayload::Vector(load_adaptive_v2_snapshot(&mut r)?),
            SpaceKind::Bitset => SpacePayload::Bitset(load_bitset_snapshot(&mut r)?),
        };
        let p_len = match &payload {
            SpacePayload::Vector(v) => v.len(),
            SpacePayload::Bitset(v) => v.len(),
        };
        if p_len != versions.len() {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "version count mismatch in DSPC file",
            ));
        }

        let (label_index, dim_index) = Self::build_indices(&versions, &dim_names);
        Ok(Self {
            dim,
            dim_names,
            versions,
            payload,
            label_index,
            dim_index,
        })
    }
}
