//! `dnads::repo_index`: Persistent Git Repository Intelligence Index.
//!
//! Combines DNADS whole-repo state snapshots (`BitDeltaSet` for exact tree file-sets and
//! `AdaptiveV2` for cumulative churn footprints) with per-file inverted postings over
//! `--first-parent` commit history so coding agents and CLI tools can answer:
//! - File volatility & bugfix/revert density
//! - Coupled co-changed files (filtered against giant merge/formatting sweeps)
//! - Exact IDF-weighted relevant historical commits & past bugfixes
//! - Exact tree-state `compare`, `drift`, and `ls-tree` parity verification
//!
//! Zero external dependencies; optional binary cache stored in `<git-dir>/dnads-repo-index.bin`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use crate::bitset::BitDeltaSet;
use crate::storage::{
    load_adaptive_v2_snapshot, load_bitset_snapshot, save_adaptive_v2_snapshot,
    save_bitset_snapshot,
};
use crate::AlgebraVec;

const INDEX_MAGIC: &[u8; 4] = b"DRIX";
const INDEX_VERSION: u8 = 1;

/// Metadata for a single indexed `--first-parent` commit.
#[derive(Clone, Debug)]
pub struct CommitInfo {
    /// Full 40-char SHA-1 (or SHA-256) commit hash.
    pub hash: String,
    /// Abbreviated 8-char hash.
    pub short_hash: String,
    /// Commit author date (`YYYY-MM-DD`).
    pub date: String,
    /// Commit author name.
    pub author: String,
    /// First line of commit message.
    pub subject: String,
    /// True if the commit has more than one parent.
    pub is_merge: bool,
    /// Number of files touched relative to first parent.
    pub files_changed: usize,
}

/// Volatility and bugfix statistics for a single file.
#[derive(Clone, Debug)]
pub struct FileVolatility {
    /// Repository-relative file path.
    pub path: String,
    /// Number of indexed commits touching this file.
    pub commits_touching: u32,
    /// Number of bugfix/revert commits touching this file.
    pub bugfix_commits: u32,
    /// Percentage of touching commits classified as bugfix/revert.
    pub bug_rate_pct: f64,
    /// Smooth IDF weight (`ln((N + 1) / (df + 1)) + 1`).
    pub idf: f64,
    /// Whether the file exists in the latest indexed commit (`HEAD`).
    pub exists_at_head: bool,
}

/// Another file that historically changes together with the queried target file(s).
#[derive(Clone, Debug)]
pub struct CoChangedFile {
    /// Repository-relative path of the coupled file.
    pub path: String,
    /// Number of qualifying commits touching both this file and at least one target file.
    pub co_commits: u32,
    /// Number of qualifying commits touching the target file(s).
    pub target_commits: u32,
    /// Conditional coupling rate `100 * co_commits / target_commits`.
    pub coupling_pct: f64,
    /// Symmetric Jaccard coupling `co_commits / (target_commits + other_commits - co_commits)`.
    pub jaccard: f64,
    /// Number of co-change commits that were bugfixes/reverts.
    pub bugfix_co_commits: u32,
}

/// A historical commit ranked by IDF-weighted similarity to queried target files.
#[derive(Clone, Debug)]
pub struct RelatedCommit {
    /// Commit index inside `RepoIndex::commits`.
    pub index: usize,
    /// Abbreviated commit hash.
    pub short_hash: String,
    /// Commit date (`YYYY-MM-DD`).
    pub date: String,
    /// Commit author.
    pub author: String,
    /// Commit subject line.
    pub subject: String,
    /// Whether this commit is a merge commit.
    pub is_merge: bool,
    /// Whether this commit matches bugfix/revert heuristics.
    pub is_bugfix: bool,
    /// Number of target files touched by this commit.
    pub shared_files: usize,
    /// Total files touched by this commit.
    pub total_files: usize,
    /// IDF-weighted Jaccard score in `[0, 1]`.
    pub idf_jaccard: f64,
}

/// A high-drift structural transition (`parent -> child`) measured on `BitDeltaSet` tree snapshots.
#[derive(Clone, Debug)]
pub struct StructuralDrift {
    /// Child commit index.
    pub index: usize,
    /// Parent short hash.
    pub parent_hash: String,
    /// Child short hash.
    pub child_hash: String,
    /// Child commit date.
    pub date: String,
    /// Child commit subject.
    pub subject: String,
    /// Exact tree Hamming distance (files added + files deleted).
    pub tree_hamming: u64,
    /// Exact tree Jaccard similarity between parent and child snapshots.
    pub tree_jaccard: f64,
    /// Total files modified/added/deleted in commit diff.
    pub files_touched: usize,
}

/// Full repository intelligence context for one or more target files.
#[derive(Clone, Debug)]
pub struct RepoContextReport {
    /// Target files resolved in the index.
    pub matched_files: Vec<String>,
    /// Requested paths not found in the indexed commit window.
    pub missing_files: Vec<String>,
    /// Volatility & bugfix rate per matched file.
    pub file_stats: Vec<FileVolatility>,
    /// Top co-changed coupled files.
    pub co_changed: Vec<CoChangedFile>,
    /// Top relevant historical bugfix/revert commits.
    pub relevant_bugfixes: Vec<RelatedCommit>,
    /// Top relevant historical commits overall.
    pub relevant_commits: Vec<RelatedCommit>,
    /// Largest structural tree transitions touching any matched file.
    pub structural_shocks: Vec<StructuralDrift>,
    /// Query latency in milliseconds.
    pub query_ms: f64,
    /// Total commits in index window.
    pub total_commits: usize,
    /// Scope note (`--first-parent`).
    pub scope: &'static str,
}

/// Pairwise comparison report between two commits.
#[derive(Clone, Debug)]
pub struct RepoCompareReport {
    /// Commit A metadata.
    pub a: CommitInfo,
    /// Commit B metadata.
    pub b: CommitInfo,
    /// Exact file-set Jaccard similarity.
    pub tree_jaccard: f64,
    /// Exact file-set Hamming distance (files added + removed between A and B).
    pub tree_hamming: u64,
    /// Shared file count.
    pub tree_intersection: u64,
    /// File count at commit A.
    pub files_a: u64,
    /// File count at commit B.
    pub files_b: u64,
    /// Exact cumulative churn cosine similarity (`AdaptiveV2`).
    pub churn_cosine: f64,
    /// Exact cumulative churn L2 distance (`AdaptiveV2`).
    pub churn_l2: f64,
    /// Sample files present in B but not A.
    pub added_in_b: Vec<String>,
    /// Sample files present in A but not B.
    pub removed_in_b: Vec<String>,
    /// Query latency in microseconds.
    pub query_us: f64,
}

/// Parity audit comparing DNADS `BitDeltaSet` tree state against `git ls-tree -r --name-only`.
#[derive(Clone, Debug)]
pub struct TreeVerifyReport {
    /// Audited commit hash.
    pub commit_hash: String,
    /// Commit index inside `RepoIndex`.
    pub commit_idx: usize,
    /// History scope used by the index.
    pub scope: &'static str,
    /// File count reported by `git ls-tree -r --name-only`.
    pub git_file_count: usize,
    /// File count stored in DNADS `BitDeltaSet`.
    pub dnads_file_count: usize,
    /// True iff both file sets match 100% identically.
    pub exact_match: bool,
    /// Up to 20 paths present in `git ls-tree` but missing from DNADS.
    pub missing_in_dnads: Vec<String>,
    /// Up to 20 paths present in DNADS but absent from `git ls-tree`.
    pub extra_in_dnads: Vec<String>,
}

/// Multi-revision historical parity audit across random/evenly-spaced commits and merge commits.
#[derive(Clone, Debug)]
pub struct TreeSampleVerifyReport {
    /// History scope used by the index.
    pub scope: &'static str,
    /// Total distinct revisions audited against `git ls-tree -r --name-only`.
    pub total_checked: usize,
    /// Number of audited revisions that were merge commits (`parents > 1`).
    pub merges_checked: usize,
    /// Number of audited revisions with 100% file-set parity.
    pub exact_matches: usize,
    /// Any mismatched revisions (empty when 100% parity holds across all samples).
    pub mismatches: Vec<TreeVerifyReport>,
    /// Total audit time in milliseconds.
    pub query_ms: f64,
}

/// In-memory Git Repository Intelligence index backed by DNADS.
pub struct RepoIndex {
    /// Repository root path.
    pub repo_path: String,
    /// Indexed `--first-parent` commits in chronological order (oldest -> HEAD).
    pub commits: Vec<CommitInfo>,
    /// Full hash -> commit index.
    pub hash_to_idx: HashMap<String, usize>,
    /// Interned file path table (`dim = file_names.len()`).
    pub file_names: Vec<String>,
    /// Path -> file ID.
    pub path_to_id: HashMap<String, usize>,
    /// Exact repo tree file-set at each commit (`BitDeltaSet` DAG).
    pub file_sets: Vec<BitDeltaSet>,
    /// Cumulative file-churn footprint vector at each commit (`AdaptiveV2` DAG).
    pub footprints: Vec<AdaptiveV2>,
    /// Sorted unique file IDs touched by each commit.
    pub touched_per_commit: Vec<Vec<usize>>,
    /// Inverted posting list: file ID -> commit indices touching that file.
    pub postings: Vec<Vec<usize>>,
    /// Number of commits touching each file.
    pub df: Vec<u32>,
    /// Smooth IDF weight per file.
    pub idf: Vec<f64>,
    /// Number of bugfix/revert commits touching each file.
    pub bugfix_df: Vec<u32>,
    /// Git extraction duration in ms (`0.0` when loaded from cache).
    pub extract_ms: f64,
    /// Index build / cache load duration in ms.
    pub build_ms: f64,
    /// Whether this index was loaded from `.git/dnads-repo-index.bin`.
    pub from_cache: bool,
}

/// Heuristic check for bugfix / security fix / regression revert commits.
pub fn is_bugfix_or_revert(subject: &str) -> bool {
    let s = subject.to_ascii_lowercase();
    s.contains("fix")
        || s.contains("bug")
        || s.contains("revert")
        || s.contains("crash")
        || s.contains("leak")
        || s.contains("regression")
        || s.contains("overflow")
        || s.contains("cve")
        || s.contains("race")
        || s.contains("deadlock")
        || s.contains("segfault")
        || s.contains("ub ")
        || s.contains("null")
        || s.contains("use-after-free")
}

fn run_git(repo: &str, args: &[&str]) -> io::Result<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .arg("-c")
        .arg("core.quotePath=false")
        .args(args)
        .output()?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(io::Error::other(format!(
            "git {} failed: {}",
            args.first().copied().unwrap_or(""),
            stderr.trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn git_dir_path(repo: &str) -> io::Result<PathBuf> {
    let out = run_git(repo, &["rev-parse", "--absolute-git-dir"])?;
    Ok(PathBuf::from(out.trim()))
}

fn write_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u32).to_le_bytes())?;
    w.write_all(b)
}

fn read_str<R: Read>(r: &mut R) -> io::Result<String> {
    let mut lb = [0u8; 4];
    r.read_exact(&mut lb)?;
    let len = u32::from_le_bytes(lb) as usize;
    if len > 16 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "string too large"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn build_derived_tables(
    commits: &[CommitInfo],
    file_names: &[String],
    touched_per_commit: &[Vec<usize>],
) -> (HashMap<String, usize>, Vec<Vec<usize>>, Vec<u32>, Vec<f64>, Vec<u32>) {
    let nf = file_names.len();
    let mut path_to_id = HashMap::with_capacity(nf);
    for (i, p) in file_names.iter().enumerate() {
        path_to_id.insert(p.clone(), i);
    }
    let mut postings: Vec<Vec<usize>> = vec![Vec::new(); nf];
    let mut df = vec![0u32; nf];
    let mut bugfix_df = vec![0u32; nf];

    for (ci, touched) in touched_per_commit.iter().enumerate() {
        let bug = is_bugfix_or_revert(&commits[ci].subject);
        for &pid in touched {
            if pid < nf {
                postings[pid].push(ci);
                df[pid] += 1;
                if bug {
                    bugfix_df[pid] += 1;
                }
            }
        }
    }
    let n = commits.len() as f64;
    let idf: Vec<f64> = df
        .iter()
        .map(|&d| ((n + 1.0) / (d as f64 + 1.0)).ln() + 1.0)
        .collect();
    (path_to_id, postings, df, idf, bugfix_df)
}

impl RepoIndex {
    /// Fast-path lookup of the current `HEAD` commit hash for `repo`.
    ///
    /// Reads `.git/HEAD` and its loose ref file directly (~20 us, zero subprocesses) when possible,
    /// falling back to `git rev-parse --verify HEAD^{commit}` for packed refs or unusual layouts.
    pub fn current_head_hash(repo: &str) -> io::Result<String> {
        let dot_git = Path::new(repo).join(".git");
        let git_dir_opt: Option<PathBuf> = if dot_git.is_dir() {
            Some(dot_git)
        } else if dot_git.is_file() {
            fs::read_to_string(&dot_git)
                .ok()
                .and_then(|s| s.trim().strip_prefix("gitdir:").map(|p| p.trim().to_string()))
                .map(|p| {
                    let pb = PathBuf::from(p);
                    if pb.is_absolute() {
                        pb
                    } else {
                        Path::new(repo).join(pb)
                    }
                })
        } else {
            None
        };

        if let Some(gdir) = git_dir_opt
            && let Ok(head_raw) = fs::read_to_string(gdir.join("HEAD"))
        {
            let head = head_raw.trim();
            if let Some(ref_rel) = head.strip_prefix("ref:") {
                let ref_path = gdir.join(ref_rel.trim());
                if let Ok(h) = fs::read_to_string(ref_path) {
                    let trimmed = h.trim();
                    if trimmed.len() >= 40 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Ok(trimmed.to_string());
                    }
                }
            } else if head.len() >= 40 && head.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Ok(head.to_string());
            }
        }
        Ok(run_git(repo, &["rev-parse", "--verify", "HEAD^{commit}"])?
            .trim()
            .to_string())
    }

    /// Returns the full hash of the tip commit (`HEAD` or pinned `--at` rev) in this index.
    pub fn head_hash(&self) -> &str {
        self.commits.last().map(|c| c.hash.as_str()).unwrap_or("")
    }

    /// Opens or builds a `RepoIndex` for `repo` at `HEAD` (up to `max_commits` along `--first-parent`).
    ///
    /// When `use_cache` is true, loads from `<git-dir>/dnads-repo-index.bin` if `HEAD` and
    /// `max_commits` match, or writes the cache atomically after building.
    pub fn open(repo: &str, max_commits: usize, use_cache: bool) -> io::Result<Self> {
        Self::open_at_rev(repo, "HEAD", max_commits, use_cache)
    }

    /// Opens or builds a `RepoIndex` strictly up to `rev` (e.g. `HEAD` or `<commit>~1` for
    /// leak-free historical replay), indexing up to `max_commits` along `--first-parent`.
    pub fn open_at_rev(
        repo: &str,
        rev: &str,
        max_commits: usize,
        use_cache: bool,
    ) -> io::Result<Self> {
        let max_commits = max_commits.max(1);
        let gdir = git_dir_path(repo)?;
        let cache_path = gdir.join("dnads-repo-index.bin");
        let head_hash = if rev == "HEAD" {
            Self::current_head_hash(repo)?
        } else {
            run_git(repo, &["rev-parse", "--verify", &format!("{rev}^{{commit}}")])?
                .trim()
                .to_string()
        };

        if use_cache
            && let Some(cached) = Self::try_load_cache(repo, &cache_path, &head_hash, max_commits)
        {
            return Ok(cached);
        }

        let t_ext = Instant::now();
        let limit_str = max_commits.to_string();
        let log_meta = run_git(
            repo,
            &[
                "log",
                "--first-parent",
                "-n",
                &limit_str,
                "--format=%H\t%P\t%as\t%an\t%s",
                &head_hash,
            ],
        )?;
        let mut commits: Vec<CommitInfo> = log_meta
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|line| {
                let mut parts = line.splitn(5, '\t');
                let hash = parts.next().unwrap_or("").to_string();
                let parents = parts.next().unwrap_or("");
                let is_merge = parents.split_whitespace().count() > 1;
                let short_hash = hash.chars().take(8).collect();
                let date = parts.next().unwrap_or("").to_string();
                let author = parts.next().unwrap_or("").to_string();
                let subject = parts.next().unwrap_or("").to_string();
                CommitInfo {
                    hash,
                    short_hash,
                    date,
                    author,
                    subject,
                    is_merge,
                    files_changed: 0,
                }
            })
            .collect();
        if commits.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("no commits found in `{repo}`"),
            ));
        }
        commits.reverse();

        let mut hash_to_idx = HashMap::with_capacity(commits.len());
        for (i, c) in commits.iter().enumerate() {
            hash_to_idx.insert(c.hash.clone(), i);
        }

        let mut path_to_id: HashMap<String, usize> = HashMap::new();
        let mut file_names: Vec<String> = Vec::new();
        let mut intern_path = |p: &str| -> usize {
            if let Some(&id) = path_to_id.get(p) {
                return id;
            }
            let id = file_names.len();
            path_to_id.insert(p.to_string(), id);
            file_names.push(p.to_string());
            id
        };

        let mut base_files: Vec<usize> = Vec::new();
        let ls_tree = run_git(repo, &["ls-tree", "-r", "--name-only", &commits[0].hash])?;
        for path in ls_tree.lines() {
            if !path.is_empty() {
                base_files.push(intern_path(path));
            }
        }

        #[derive(Default)]
        struct StepDiff {
            added: Vec<usize>,
            modified: Vec<usize>,
            deleted: Vec<usize>,
        }
        let mut diffs: Vec<StepDiff> = (0..commits.len()).map(|_| StepDiff::default()).collect();

        if commits.len() > 1 {
            let range = format!("{}..{}", commits[0].hash, commits.last().unwrap().hash);
            let raw_out = run_git(
                repo,
                &[
                    "log",
                    "-m",
                    "--first-parent",
                    "--reverse",
                    "--raw",
                    "--no-renames",
                    "--format=@@@%H",
                    &range,
                ],
            )?;
            let mut cur_idx: Option<usize> = None;
            for line in raw_out.lines() {
                if let Some(h) = line.strip_prefix("@@@") {
                    cur_idx = hash_to_idx.get(h.trim()).copied();
                    continue;
                }
                if let Some(ci) = cur_idx
                    && line.starts_with(':')
                    && let Some((left, path)) = line.split_once('\t')
                {
                    let status = left.split_whitespace().last().unwrap_or("");
                    let pid = intern_path(path);
                    if status.starts_with('A') {
                        diffs[ci].added.push(pid);
                    } else if status.starts_with('D') {
                        diffs[ci].deleted.push(pid);
                    } else {
                        diffs[ci].modified.push(pid);
                    }
                }
            }
        }
        let extract_ms = t_ext.elapsed().as_secs_f64() * 1e3;

        let t_bld = Instant::now();
        let dim = file_names.len().max(1);
        let mut base_words = vec![0u64; dim.div_ceil(64)];
        let mut base_fp = vec![0.0f32; dim];
        for &id in &base_files {
            base_words[id >> 6] |= 1u64 << (id & 63);
            base_fp[id] = 1.0;
        }

        let mut file_sets = Vec::with_capacity(commits.len());
        let mut footprints = Vec::with_capacity(commits.len());
        let mut touched_per_commit: Vec<Vec<usize>> = Vec::with_capacity(commits.len());
        file_sets.push(BitDeltaSet::from_words(dim, &base_words));
        footprints.push(AdaptiveV2::from_slice_with_config(
            &base_fp,
            AdaptiveV2Config::default(),
        ));
        touched_per_commit.push(Vec::new());

        let mut cur_fp = base_fp;
        for ci in 1..commits.len() {
            let mut fs = file_sets[ci - 1].fork();
            let mut fp = footprints[ci - 1].fork();

            let mut touched: Vec<usize> = Vec::with_capacity(
                diffs[ci].added.len() + diffs[ci].modified.len() + diffs[ci].deleted.len(),
            );
            for &pid in &diffs[ci].added {
                fs.set(pid, true);
                touched.push(pid);
            }
            for &pid in &diffs[ci].deleted {
                fs.set(pid, false);
                touched.push(pid);
            }
            for &pid in &diffs[ci].modified {
                touched.push(pid);
            }
            touched.sort_unstable();
            touched.dedup();
            commits[ci].files_changed = touched.len();

            for &pid in &touched {
                let v = cur_fp[pid] + 1.0;
                cur_fp[pid] = v;
                fp.set(pid, v);
            }
            file_sets.push(fs);
            footprints.push(fp);
            touched_per_commit.push(touched);
        }

        let (path_to_id, postings, df, idf, bugfix_df) =
            build_derived_tables(&commits, &file_names, &touched_per_commit);
        let build_ms = t_bld.elapsed().as_secs_f64() * 1e3;

        let idx = Self {
            repo_path: repo.to_string(),
            commits,
            hash_to_idx,
            file_names,
            path_to_id,
            file_sets,
            footprints,
            touched_per_commit,
            postings,
            df,
            idf,
            bugfix_df,
            extract_ms,
            build_ms,
            from_cache: false,
        };
        if use_cache {
            let _ = idx.save_cache(&cache_path, &head_hash, max_commits);
        }
        Ok(idx)
    }

    fn save_cache(&self, path: &Path, head_hash: &str, max_commits: usize) -> io::Result<()> {
        let tmp_path = path.with_extension(format!("bin.tmp.{}", std::process::id()));
        {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::new(file);
            w.write_all(INDEX_MAGIC)?;
            w.write_all(&[INDEX_VERSION, 0, 0, 0])?;
            write_u64(&mut w, max_commits as u64)?;
            write_str(&mut w, head_hash)?;

            write_u32(&mut w, self.file_names.len() as u32)?;
            for f in &self.file_names {
                write_str(&mut w, f)?;
            }

            write_u32(&mut w, self.commits.len() as u32)?;
            for (c, touched) in self.commits.iter().zip(self.touched_per_commit.iter()) {
                write_str(&mut w, &c.hash)?;
                write_str(&mut w, &c.date)?;
                write_str(&mut w, &c.author)?;
                write_str(&mut w, &c.subject)?;
                w.write_all(&[u8::from(c.is_merge)])?;
                write_u32(&mut w, touched.len() as u32)?;
                for &pid in touched {
                    write_u32(&mut w, pid as u32)?;
                }
            }

            let fs_refs: Vec<&BitDeltaSet> = self.file_sets.iter().collect();
            save_bitset_snapshot(&fs_refs, &mut w)?;
            let fp_refs: Vec<&AdaptiveV2> = self.footprints.iter().collect();
            save_adaptive_v2_snapshot(&fp_refs, &mut w)?;
            w.flush()?;
            w.into_inner()
                .map_err(|e| e.into_error())?
                .sync_data()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    fn try_load_cache(
        repo: &str,
        path: &Path,
        expected_head: &str,
        max_commits: usize,
    ) -> Option<Self> {
        let t0 = Instant::now();
        let f = File::open(path).ok()?;
        let mut r = BufReader::new(f);
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).ok()?;
        if &hdr[0..4] != INDEX_MAGIC || hdr[4] != INDEX_VERSION {
            return None;
        }
        let cached_max = read_u64(&mut r).ok()? as usize;
        if cached_max != max_commits {
            return None;
        }
        let cached_head = read_str(&mut r).ok()?;
        if cached_head != expected_head {
            return None;
        }

        let nf = read_u32(&mut r).ok()? as usize;
        if nf > 5_000_000 {
            return None;
        }
        let mut file_names = Vec::with_capacity(nf);
        for _ in 0..nf {
            file_names.push(read_str(&mut r).ok()?);
        }

        let nc = read_u32(&mut r).ok()? as usize;
        if nc == 0 || nc > 5_000_000 {
            return None;
        }
        let mut commits = Vec::with_capacity(nc);
        let mut hash_to_idx = HashMap::with_capacity(nc);
        let mut touched_per_commit = Vec::with_capacity(nc);
        for i in 0..nc {
            let hash = read_str(&mut r).ok()?;
            let short_hash = hash.chars().take(8).collect();
            let date = read_str(&mut r).ok()?;
            let author = read_str(&mut r).ok()?;
            let subject = read_str(&mut r).ok()?;
            let mut mb = [0u8; 1];
            r.read_exact(&mut mb).ok()?;
            let is_merge = mb[0] != 0;
            let nt = read_u32(&mut r).ok()? as usize;
            if nt > nf {
                return None;
            }
            let mut touched = Vec::with_capacity(nt);
            for _ in 0..nt {
                let pid = read_u32(&mut r).ok()? as usize;
                if pid >= nf {
                    return None;
                }
                touched.push(pid);
            }
            hash_to_idx.insert(hash.clone(), i);
            commits.push(CommitInfo {
                hash,
                short_hash,
                date,
                author,
                subject,
                is_merge,
                files_changed: nt,
            });
            touched_per_commit.push(touched);
        }

        let file_sets = load_bitset_snapshot(&mut r).ok()?;
        let footprints = load_adaptive_v2_snapshot(&mut r).ok()?;
        if file_sets.len() != nc || footprints.len() != nc {
            return None;
        }
        let (path_to_id, postings, df, idf, bugfix_df) =
            build_derived_tables(&commits, &file_names, &touched_per_commit);
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        Some(Self {
            repo_path: repo.to_string(),
            commits,
            hash_to_idx,
            file_names,
            path_to_id,
            file_sets,
            footprints,
            touched_per_commit,
            postings,
            df,
            idf,
            bugfix_df,
            extract_ms: 0.0,
            build_ms: load_ms,
            from_cache: true,
        })
    }

    /// Resolves a commit spec (`HEAD`, `latest`, `0`, numeric index, short/full hash, or git ref).
    pub fn resolve_commit(&self, spec: &str) -> io::Result<usize> {
        let s = spec.trim();
        if s.eq_ignore_ascii_case("latest") || s.eq_ignore_ascii_case("head") {
            return Ok(self.commits.len() - 1);
        }
        if let Ok(idx) = s.parse::<usize>()
            && idx < self.commits.len()
        {
            return Ok(idx);
        }
        if let Some(&idx) = self.hash_to_idx.get(s) {
            return Ok(idx);
        }
        let matches: Vec<usize> = self
            .commits
            .iter()
            .enumerate()
            .filter(|(_, c)| c.hash.starts_with(s))
            .map(|(i, _)| i)
            .collect();
        if matches.len() == 1 {
            return Ok(matches[0]);
        }
        if let Ok(full) = run_git(&self.repo_path, &["rev-parse", "--verify", &format!("{s}^{{commit}}")]) {
            let trimmed = full.trim();
            if let Some(&idx) = self.hash_to_idx.get(trimmed) {
                return Ok(idx);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("commit `{spec}` not found in indexed window ({} commits)", self.commits.len()),
        ))
    }

    /// Returns currently modified tracked files from `git diff --name-only HEAD`.
    pub fn working_tree_files(&self) -> Vec<String> {
        match run_git(&self.repo_path, &["diff", "--name-only", "HEAD"]) {
            Ok(out) => out
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Produces coding-agent historical context for one or more target files.
    ///
    /// Uses inverted postings for sub-millisecond IDF-weighted co-change and historical commit
    /// ranking, paired with `BitDeltaSet` tree snapshots for structural shock detection.
    pub fn repo_context(
        &self,
        requested_files: &[String],
        top_k: usize,
        no_merges: bool,
        max_commit_files: usize,
    ) -> RepoContextReport {
        let t0 = Instant::now();
        let top_k = top_k.clamp(1, 50);
        let max_commit_files = max_commit_files.max(2);

        let mut target_ids: Vec<usize> = Vec::new();
        let mut matched_files: Vec<String> = Vec::new();
        let mut missing_files: Vec<String> = Vec::new();
        let mut seen_ids: HashSet<usize> = HashSet::new();

        for raw in requested_files {
            let clean = raw.trim().trim_start_matches("./");
            if let Some(&pid) = self.path_to_id.get(clean) {
                if seen_ids.insert(pid) {
                    target_ids.push(pid);
                    matched_files.push(self.file_names[pid].clone());
                }
            } else {
                missing_files.push(clean.to_string());
            }
        }
        target_ids.sort_unstable();

        let head_fs = self.file_sets.last().unwrap();
        let file_stats: Vec<FileVolatility> = target_ids
            .iter()
            .map(|&pid| {
                let tot = self.df[pid];
                let bugs = self.bugfix_df[pid];
                let rate = if tot == 0 {
                    0.0
                } else {
                    100.0 * (bugs as f64) / (tot as f64)
                };
                FileVolatility {
                    path: self.file_names[pid].clone(),
                    commits_touching: tot,
                    bugfix_commits: bugs,
                    bug_rate_pct: rate,
                    idf: self.idf[pid],
                    exists_at_head: head_fs.get(pid),
                }
            })
            .collect();

        if target_ids.is_empty() {
            return RepoContextReport {
                matched_files,
                missing_files,
                file_stats,
                co_changed: Vec::new(),
                relevant_bugfixes: Vec::new(),
                relevant_commits: Vec::new(),
                structural_shocks: Vec::new(),
                query_ms: t0.elapsed().as_secs_f64() * 1e3,
                total_commits: self.commits.len(),
                scope: "--first-parent",
            };
        }

        // Gather all candidate commits touching at least one target file via inverted postings.
        let mut commit_shared: HashMap<usize, (usize, f64)> = HashMap::new();
        let mut target_w_sum = 0.0f64;
        for &pid in &target_ids {
            let w = self.idf[pid];
            target_w_sum += w;
            for &ci in &self.postings[pid] {
                if no_merges && self.commits[ci].is_merge {
                    continue;
                }
                let e = commit_shared.entry(ci).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += w;
            }
        }

        // 1. Co-changed coupled files (filter out giant sweeping commits > max_commit_files).
        let mut qualifying_target_commits: u32 = 0;
        let mut co_counts: HashMap<usize, (u32, u32)> = HashMap::new(); // file_id -> (co_total, co_bugfix)
        let mut qualifying_other_df: HashMap<usize, u32> = HashMap::new();

        for &ci in commit_shared.keys() {
            let touched = &self.touched_per_commit[ci];
            if touched.len() > max_commit_files {
                continue;
            }
            qualifying_target_commits += 1;
            let bug = is_bugfix_or_revert(&self.commits[ci].subject);
            for &other_pid in touched {
                if seen_ids.contains(&other_pid) {
                    continue;
                }
                let e = co_counts.entry(other_pid).or_insert((0, 0));
                e.0 += 1;
                if bug {
                    e.1 += 1;
                }
            }
        }
        // Approximate denominator df for candidate coupled files using their filtered commit count.
        for &other_pid in co_counts.keys() {
            let cnt = self.postings[other_pid]
                .iter()
                .filter(|&&ci| {
                    !(no_merges && self.commits[ci].is_merge)
                        && self.touched_per_commit[ci].len() <= max_commit_files
                })
                .count() as u32;
            qualifying_other_df.insert(other_pid, cnt);
        }

        let mut co_changed: Vec<CoChangedFile> = co_counts
            .into_iter()
            .filter(|&(_, (co, _))| co >= 2 || qualifying_target_commits <= 3)
            .map(|(other_pid, (co, co_bug))| {
                let other_df = qualifying_other_df.get(&other_pid).copied().unwrap_or(co).max(co);
                let union = (qualifying_target_commits + other_df).saturating_sub(co).max(1);
                let coupling_pct = if qualifying_target_commits == 0 {
                    0.0
                } else {
                    100.0 * (co as f64) / (qualifying_target_commits as f64)
                };
                CoChangedFile {
                    path: self.file_names[other_pid].clone(),
                    co_commits: co,
                    target_commits: qualifying_target_commits,
                    coupling_pct,
                    jaccard: (co as f64) / (union as f64),
                    bugfix_co_commits: co_bug,
                }
            })
            .collect();
        co_changed.sort_by(|a, b| {
            b.jaccard
                .total_cmp(&a.jaccard)
                .then_with(|| b.co_commits.cmp(&a.co_commits))
                .then_with(|| a.path.cmp(&b.path))
        });
        co_changed.truncate(top_k);

        // 2. Rank candidate commits by exact IDF-weighted Jaccard.
        let mut ranked: Vec<RelatedCommit> = Vec::with_capacity(commit_shared.len());
        let mut shocks: Vec<StructuralDrift> = Vec::new();
        for (ci, (shared_cnt, inter_w)) in commit_shared {
            let touched = &self.touched_per_commit[ci];
            let mut other_w = 0.0f64;
            for &pid in touched {
                other_w += self.idf[pid];
            }
            let union_w = (target_w_sum + other_w - inter_w).max(1e-9);
            let score = inter_w / union_w;
            let c = &self.commits[ci];
            let is_bug = is_bugfix_or_revert(&c.subject);
            ranked.push(RelatedCommit {
                index: ci,
                short_hash: c.short_hash.clone(),
                date: c.date.clone(),
                author: c.author.clone(),
                subject: c.subject.clone(),
                is_merge: c.is_merge,
                is_bugfix: is_bug,
                shared_files: shared_cnt,
                total_files: touched.len(),
                idf_jaccard: score,
            });

            if ci > 0 {
                let ham = self.file_sets[ci - 1].hamming_distance(&self.file_sets[ci]);
                if ham > 0 {
                    shocks.push(StructuralDrift {
                        index: ci,
                        parent_hash: self.commits[ci - 1].short_hash.clone(),
                        child_hash: c.short_hash.clone(),
                        date: c.date.clone(),
                        subject: c.subject.clone(),
                        tree_hamming: ham,
                        tree_jaccard: self.file_sets[ci - 1].jaccard(&self.file_sets[ci]),
                        files_touched: touched.len(),
                    });
                }
            }
        }

        ranked.sort_by(|a, b| {
            b.idf_jaccard
                .total_cmp(&a.idf_jaccard)
                .then_with(|| b.shared_files.cmp(&a.shared_files))
                .then_with(|| b.index.cmp(&a.index))
        });

        let relevant_bugfixes: Vec<RelatedCommit> = ranked
            .iter()
            .filter(|r| r.is_bugfix)
            .take(top_k)
            .cloned()
            .collect();
        let relevant_commits: Vec<RelatedCommit> = ranked.into_iter().take(top_k).collect();

        shocks.sort_by(|a, b| {
            b.tree_hamming
                .cmp(&a.tree_hamming)
                .then_with(|| b.index.cmp(&a.index))
        });
        shocks.truncate(5.min(top_k));

        RepoContextReport {
            matched_files,
            missing_files,
            file_stats,
            co_changed,
            relevant_bugfixes,
            relevant_commits,
            structural_shocks: shocks,
            query_ms: t0.elapsed().as_secs_f64() * 1e3,
            total_commits: self.commits.len(),
            scope: "--first-parent",
        }
    }

    /// Exact pairwise comparison between two commits (`rev_a`, `rev_b`).
    pub fn compare_commits(
        &self,
        rev_a: &str,
        rev_b: &str,
        max_diff_files: usize,
    ) -> io::Result<RepoCompareReport> {
        let ia = self.resolve_commit(rev_a)?;
        let ib = self.resolve_commit(rev_b)?;
        let t0 = Instant::now();
        let fa = &self.file_sets[ia];
        let fb = &self.file_sets[ib];
        let tree_jaccard = fa.jaccard(fb);
        let tree_hamming = fa.hamming_distance(fb);
        let tree_intersection = fa.intersection_count(fb);
        let files_a = fa.count_ones();
        let files_b = fb.count_ones();
        let churn_cosine = self.footprints[ia].cosine(&self.footprints[ib]);
        let churn_l2 = self.footprints[ia].distance_squared(&self.footprints[ib]).sqrt();

        let mut added_in_b = Vec::new();
        let mut removed_in_b = Vec::new();
        if max_diff_files > 0 && tree_hamming > 0 {
            for pid in 0..self.file_names.len() {
                if added_in_b.len() >= max_diff_files && removed_in_b.len() >= max_diff_files {
                    break;
                }
                let in_a = fa.get(pid);
                let in_b = fb.get(pid);
                if !in_a && in_b && added_in_b.len() < max_diff_files {
                    added_in_b.push(self.file_names[pid].clone());
                } else if in_a && !in_b && removed_in_b.len() < max_diff_files {
                    removed_in_b.push(self.file_names[pid].clone());
                }
            }
        }
        let query_us = t0.elapsed().as_secs_f64() * 1e6;
        Ok(RepoCompareReport {
            a: self.commits[ia].clone(),
            b: self.commits[ib].clone(),
            tree_jaccard,
            tree_hamming,
            tree_intersection,
            files_a,
            files_b,
            churn_cosine,
            churn_l2,
            added_in_b,
            removed_in_b,
            query_us,
        })
    }

    /// Top-K largest structural tree transitions (`parent -> child`) across the indexed history.
    pub fn top_drift(&self, top_k: usize) -> (Vec<StructuralDrift>, f64) {
        let t0 = Instant::now();
        let mut entries: Vec<StructuralDrift> = Vec::with_capacity(self.commits.len().saturating_sub(1));
        for i in 1..self.commits.len() {
            let ham = self.file_sets[i - 1].hamming_distance(&self.file_sets[i]);
            if ham == 0 {
                continue;
            }
            entries.push(StructuralDrift {
                index: i,
                parent_hash: self.commits[i - 1].short_hash.clone(),
                child_hash: self.commits[i].short_hash.clone(),
                date: self.commits[i].date.clone(),
                subject: self.commits[i].subject.clone(),
                tree_hamming: ham,
                tree_jaccard: self.file_sets[i - 1].jaccard(&self.file_sets[i]),
                files_touched: self.commits[i].files_changed,
            });
        }
        entries.sort_by(|a, b| {
            b.tree_hamming
                .cmp(&a.tree_hamming)
                .then_with(|| b.index.cmp(&a.index))
        });
        entries.truncate(top_k.clamp(1, 100));
        (entries, t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Verifies that the indexed `BitDeltaSet` at `rev` matches `git ls-tree -r --name-only <rev>` 100%.
    pub fn verify_tree(&self, rev: Option<&str>) -> io::Result<TreeVerifyReport> {
        let idx = match rev {
            Some(r) => self.resolve_commit(r)?,
            None => self.commits.len() - 1,
        };
        let hash = self.commits[idx].hash.clone();
        let ls_out = run_git(&self.repo_path, &["ls-tree", "-r", "--name-only", &hash])?;
        let git_set: HashSet<&str> = ls_out.lines().filter(|l| !l.is_empty()).collect();

        let fs = &self.file_sets[idx];
        let mut dnads_set: HashSet<&str> = HashSet::with_capacity(fs.count_ones() as usize);
        for (pid, name) in self.file_names.iter().enumerate() {
            if fs.get(pid) {
                dnads_set.insert(name.as_str());
            }
        }

        let missing_in_dnads: Vec<String> = git_set
            .difference(&dnads_set)
            .take(20)
            .map(|s| (*s).to_string())
            .collect();
        let extra_in_dnads: Vec<String> = dnads_set
            .difference(&git_set)
            .take(20)
            .map(|s| (*s).to_string())
            .collect();
        let exact_match = git_set.len() == dnads_set.len()
            && missing_in_dnads.is_empty()
            && extra_in_dnads.is_empty();

        Ok(TreeVerifyReport {
            commit_hash: hash,
            commit_idx: idx,
            scope: "--first-parent",
            git_file_count: git_set.len(),
            dnads_file_count: dnads_set.len(),
            exact_match,
            missing_in_dnads,
            extra_in_dnads,
        })
    }

    /// Audits `sample_count` revisions distributed across the indexed history (always including
    /// `HEAD`, oldest commit, and merge commits when `include_merges` is true) against
    /// `git ls-tree -r --name-only <hash>`.
    pub fn verify_tree_sample(
        &self,
        sample_count: usize,
        include_merges: bool,
    ) -> io::Result<TreeSampleVerifyReport> {
        let t0 = Instant::now();
        let n = self.commits.len();
        let target = sample_count.clamp(1, n);
        let mut chosen: Vec<usize> = Vec::with_capacity(target);
        let mut seen: HashSet<usize> = HashSet::with_capacity(target);
        fn push_idx(i: usize, n: usize, seen: &mut HashSet<usize>, chosen: &mut Vec<usize>) {
            if i < n && seen.insert(i) {
                chosen.push(i);
            }
        }

        // Always include tip and oldest commit.
        push_idx(n - 1, n, &mut seen, &mut chosen);
        push_idx(0, n, &mut seen, &mut chosen);

        if include_merges && chosen.len() < target {
            let merge_indices: Vec<usize> = self
                .commits
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_merge)
                .map(|(i, _)| i)
                .collect();
            let merge_budget = ((target - chosen.len()) / 2).max(1).min(merge_indices.len());
            if merge_budget > 0 && !merge_indices.is_empty() {
                for k in 0..merge_budget {
                    let pos = (k * merge_indices.len()) / merge_budget;
                    push_idx(merge_indices[pos], n, &mut seen, &mut chosen);
                    if chosen.len() >= target {
                        break;
                    }
                }
            }
        }

        if chosen.len() < target {
            let rem = target - chosen.len();
            for k in 0..rem {
                let idx = (k * n) / rem;
                push_idx(idx, n, &mut seen, &mut chosen);
                if chosen.len() >= target {
                    break;
                }
            }
            // Top off sequentially if stride collided with already-chosen indices.
            for idx in 0..n {
                if chosen.len() >= target {
                    break;
                }
                push_idx(idx, n, &mut seen, &mut chosen);
            }
        }

        let mut merges_checked = 0usize;
        let mut exact_matches = 0usize;
        let mut mismatches = Vec::new();
        for idx in chosen {
            if self.commits[idx].is_merge {
                merges_checked += 1;
            }
            let rep = self.verify_tree(Some(&idx.to_string()))?;
            if rep.exact_match {
                exact_matches += 1;
            } else {
                mismatches.push(rep);
            }
        }

        Ok(TreeSampleVerifyReport {
            scope: "--first-parent",
            total_checked: seen.len(),
            merges_checked,
            exact_matches,
            mismatches,
            query_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}
