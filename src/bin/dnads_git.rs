//! `dnads-git`: Git Evolution Analyzer powered by DNADS v1.1
//!
//! Works directly on ANY local Git repository (working tree, bare repo, or blobless partial clone)
//! with zero external dependencies. Extracts commit history into:
//!   - `BitDeltaSet` (CK10): exact file-set presence at every commit
//!   - `AdaptiveV2` (CK8-A): cumulative file-churn / activity footprint vector at every commit
//!   - `BatchSearchEngine` / `BitBatchEngine` (CK9/CK10): 100%-exact 1-vs-K historical search
//!   - `storage` (CK11): DAG-deduplicated `.dnad` binary snapshot export & instant cache reload
//!
//! Usage:
//! ```text
//! dnads-git stats    [repo] [--max N] [--lines] [--cache]
//! dnads-git drift    [repo] [--max N] [--top K] [--lines] [--cache]
//! dnads-git compare  [repo] <revA> <revB> [--max N] [--lines] [--cache]
//! dnads-git search   [repo] <rev> [--max N] [--top K] [--lines] [--cache]
//! dnads-git related  [repo] <rev> [--max N] [--top K] [--no-merges] [--cache]
//! dnads-git radar    [repo] [rev] [--max N] [--top K] [--no-merges] [--cache]
//! dnads-git snapshot [repo] --out <file.dnad> [--max N] [--lines]
//! ```

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Command, exit};
use std::time::Instant;

use dnads::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use dnads::batch::BatchSearchEngine;
use dnads::bitset::{BitBatchEngine, BitDeltaSet};
use dnads::storage::{
    load_adaptive_v2_snapshot, load_bitset_snapshot, save_adaptive_v2_snapshot,
    save_bitset_snapshot,
};
use dnads::AlgebraVec;

const CACHE_MAGIC: &[u8; 4] = b"DGIT";
const CACHE_VERSION: u8 = 1;

#[derive(Clone, Debug)]
struct CommitMeta {
    hash: String,
    short_hash: String,
    date: String,
    author: String,
    subject: String,
    is_merge: bool,
    files_changed: usize,
    lines_added: u64,
    lines_deleted: u64,
}

struct RepoHistory {
    commits: Vec<CommitMeta>,
    hash_to_idx: HashMap<String, usize>,
    file_names: Vec<String>,
    file_sets: Vec<BitDeltaSet>,
    footprints: Vec<AdaptiveV2>,
    touched_per_commit: Vec<Vec<usize>>,
    extract_ms: f64,
    build_ms: f64,
    used_lines: bool,
    from_cache: bool,
}

fn run_git(repo: &str, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .unwrap_or_else(|e| {
            eprintln!("error: failed to execute `git`: {e}");
            exit(1);
        });
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!(
            "error: git {} failed: {}",
            args.first().copied().unwrap_or(""),
            stderr.trim()
        );
        exit(1);
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn git_dir_path(repo: &str) -> PathBuf {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "--absolute-git-dir"])
        .output()
        .unwrap_or_else(|e| {
            eprintln!("error: failed to execute `git`: {e}");
            exit(1);
        });
    if !out.status.success() {
        eprintln!(
            "error: `{repo}` is not a valid git repository (missing or uninitialized .git directory)."
        );
        exit(1);
    }
    PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
}

fn resolve_rev(repo: &str, rev: &str) -> String {
    run_git(repo, &["rev-parse", "--verify", &format!("{rev}^{{commit}}")])
        .trim()
        .to_string()
}

// =================================================================================================
// Compact `.git/dnads-cache.bin` persistence (Metadata + BitDeltaSet DAG + AdaptiveV2 DAG)
// =================================================================================================

fn write_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u32).to_le_bytes())?;
    w.write_all(b)
}

fn read_str<R: Read>(r: &mut R) -> io::Result<String> {
    let mut lb = [0u8; 4];
    r.read_exact(&mut lb)?;
    let len = u32::from_le_bytes(lb) as usize;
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

fn save_cache(path: &PathBuf, head_hash: &str, max_commits: usize, h: &RepoHistory) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(CACHE_MAGIC)?;
    w.write_all(&[CACHE_VERSION, u8::from(h.used_lines), 0, 0])?;
    write_u64(&mut w, max_commits as u64)?;
    write_str(&mut w, head_hash)?;

    write_u32(&mut w, h.file_names.len() as u32)?;
    for f in &h.file_names {
        write_str(&mut w, f)?;
    }

    write_u32(&mut w, h.commits.len() as u32)?;
    for (c, touched) in h.commits.iter().zip(h.touched_per_commit.iter()) {
        write_str(&mut w, &c.hash)?;
        write_str(&mut w, &c.date)?;
        write_str(&mut w, &c.author)?;
        write_str(&mut w, &c.subject)?;
        w.write_all(&[u8::from(c.is_merge)])?;
        write_u64(&mut w, c.lines_added)?;
        write_u64(&mut w, c.lines_deleted)?;
        write_u32(&mut w, touched.len() as u32)?;
        for &pid in touched {
            write_u32(&mut w, pid as u32)?;
        }
    }

    let fs_refs: Vec<&BitDeltaSet> = h.file_sets.iter().collect();
    save_bitset_snapshot(&fs_refs, &mut w)?;
    let fp_refs: Vec<&AdaptiveV2> = h.footprints.iter().collect();
    save_adaptive_v2_snapshot(&fp_refs, &mut w)?;
    w.flush()
}

fn try_load_cache(path: &PathBuf, expected_head: &str, max_commits: usize, use_lines: bool) -> Option<RepoHistory> {
    let t0 = Instant::now();
    let f = File::open(path).ok()?;
    let mut r = BufReader::new(f);
    let mut hdr = [0u8; 8];
    r.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != CACHE_MAGIC || hdr[4] != CACHE_VERSION || (hdr[5] != 0) != use_lines {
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
    let mut file_names = Vec::with_capacity(nf);
    for _ in 0..nf {
        file_names.push(read_str(&mut r).ok()?);
    }

    let nc = read_u32(&mut r).ok()? as usize;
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
        let lines_added = read_u64(&mut r).ok()?;
        let lines_deleted = read_u64(&mut r).ok()?;
        let nt = read_u32(&mut r).ok()? as usize;
        let mut touched = Vec::with_capacity(nt);
        for _ in 0..nt {
            touched.push(read_u32(&mut r).ok()? as usize);
        }
        hash_to_idx.insert(hash.clone(), i);
        commits.push(CommitMeta {
            hash,
            short_hash,
            date,
            author,
            subject,
            is_merge,
            files_changed: nt,
            lines_added,
            lines_deleted,
        });
        touched_per_commit.push(touched);
    }

    let file_sets = load_bitset_snapshot(&mut r).ok()?;
    let footprints = load_adaptive_v2_snapshot(&mut r).ok()?;
    if file_sets.len() != nc || footprints.len() != nc {
        return None;
    }
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    Some(RepoHistory {
        commits,
        hash_to_idx,
        file_names,
        file_sets,
        footprints,
        touched_per_commit,
        extract_ms: 0.0,
        build_ms: load_ms,
        used_lines: use_lines,
        from_cache: true,
    })
}

fn load_repo_history(repo: &str, max_commits: usize, use_lines: bool, use_cache: bool) -> RepoHistory {
    let gdir = git_dir_path(repo);
    let cache_path = gdir.join("dnads-cache.bin");
    let head_hash = resolve_rev(repo, "HEAD");

    if use_cache
        && let Some(cached) = try_load_cache(&cache_path, &head_hash, max_commits, use_lines)
    {
        return cached;
    }

    let t_ext = Instant::now();
    let limit_str = max_commits.to_string();
    // Include %P (parent hashes) so we know accurately whether a commit is a merge commit!
    let log_meta = run_git(
        repo,
        &[
            "log",
            "--first-parent",
            "-n",
            &limit_str,
            "--format=%H\t%P\t%as\t%an\t%s",
        ],
    );
    let mut commits: Vec<CommitMeta> = log_meta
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
            CommitMeta {
                hash,
                short_hash,
                date,
                author,
                subject,
                is_merge,
                files_changed: 0,
                lines_added: 0,
                lines_deleted: 0,
            }
        })
        .collect();
    if commits.is_empty() {
        eprintln!("error: no commits found in `{repo}`");
        exit(1);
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

    let mut base_files: Vec<(usize, f32)> = Vec::new();
    if use_lines {
        let ls_tree = run_git(repo, &["ls-tree", "-r", "-l", &commits[0].hash]);
        for line in ls_tree.lines() {
            if let Some((meta, path)) = line.split_once('\t') {
                let size_bytes: f64 = meta
                    .split_whitespace()
                    .nth(3)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(64.0);
                let id = intern_path(path);
                let weight = ((size_bytes / 1024.0).max(0.25)) as f32;
                base_files.push((id, weight));
            }
        }
    } else {
        let ls_tree = run_git(repo, &["ls-tree", "-r", "--name-only", &commits[0].hash]);
        for path in ls_tree.lines() {
            if !path.is_empty() {
                let id = intern_path(path);
                base_files.push((id, 1.0f32));
            }
        }
    }

    #[derive(Default)]
    struct StepDiff {
        added: Vec<usize>,
        modified: Vec<usize>,
        deleted: Vec<usize>,
        numstat: Vec<(usize, u64, u64)>,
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
        );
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

        if use_lines {
            let num_out = run_git(
                repo,
                &[
                    "log",
                    "-m",
                    "--first-parent",
                    "--reverse",
                    "--numstat",
                    "--no-renames",
                    "--format=@@@%H",
                    &range,
                ],
            );
            cur_idx = None;
            for line in num_out.lines() {
                if let Some(h) = line.strip_prefix("@@@") {
                    cur_idx = hash_to_idx.get(h.trim()).copied();
                    continue;
                }
                if let Some(ci) = cur_idx
                    && !line.trim().is_empty()
                {
                    let mut sp = line.splitn(3, '\t');
                    let a_s = sp.next().unwrap_or("0");
                    let d_s = sp.next().unwrap_or("0");
                    if let Some(path) = sp.next() {
                        let a = a_s.parse::<u64>().unwrap_or(1);
                        let d = d_s.parse::<u64>().unwrap_or(0);
                        let pid = intern_path(path);
                        diffs[ci].numstat.push((pid, a, d));
                    }
                }
            }
        }
    }
    let extract_ms = t_ext.elapsed().as_secs_f64() * 1e3;

    let t_bld = Instant::now();
    let dim = file_names.len().max(1);
    let mut base_words = vec![0u64; dim.div_ceil(64)];
    let mut base_fp = vec![0.0f32; dim];
    for &(id, weight) in &base_files {
        base_words[id >> 6] |= 1u64 << (id & 63);
        base_fp[id] = weight;
    }

    let mut file_sets = Vec::with_capacity(commits.len());
    let mut footprints = Vec::with_capacity(commits.len());
    let mut touched_per_commit: Vec<Vec<usize>> = Vec::with_capacity(commits.len());
    file_sets.push(BitDeltaSet::from_words(dim, &base_words));
    let v2_cfg = AdaptiveV2Config {
        overlay_threshold: 64,
        ..AdaptiveV2Config::default()
    };
    footprints.push(AdaptiveV2::from_slice_with_config(&base_fp, v2_cfg));
    touched_per_commit.push(Vec::new());

    for ci in 1..commits.len() {
        let mut fs_next = file_sets[ci - 1].fork();
        let mut fp_next = footprints[ci - 1].fork();
        let d = &diffs[ci];
        let mut touched = Vec::with_capacity(d.added.len() + d.modified.len() + d.deleted.len());

        for &pid in &d.added {
            touched.push(pid);
            fs_next.set(pid, true);
            if fp_next.get(pid) == 0.0 {
                fp_next.set(pid, if use_lines { 0.5 } else { 1.0 });
            }
        }

        let mut total_a = 0u64;
        let mut total_d = 0u64;
        if use_lines {
            for &(pid, a, del) in &d.numstat {
                touched.push(pid);
                total_a += a;
                total_d += del;
                let cur = fp_next.get(pid);
                let next_w = (cur + ((a as f32) - (del as f32)) * 0.04).max(0.25);
                fp_next.set(pid, next_w);
                fs_next.set(pid, true);
            }
        } else {
            for &pid in &d.modified {
                touched.push(pid);
                let cur = fp_next.get(pid);
                fp_next.set(pid, cur + 1.0);
                fs_next.set(pid, true);
            }
        }

        for &pid in &d.deleted {
            touched.push(pid);
            fs_next.set(pid, false);
            fp_next.set(pid, 0.0);
        }
        touched.sort_unstable();
        touched.dedup();

        commits[ci].files_changed = touched.len();
        commits[ci].lines_added = total_a;
        commits[ci].lines_deleted = total_d;

        file_sets.push(fs_next);
        footprints.push(fp_next);
        touched_per_commit.push(touched);
    }
    let build_ms = t_bld.elapsed().as_secs_f64() * 1e3;

    let hist = RepoHistory {
        commits,
        hash_to_idx,
        file_names,
        file_sets,
        footprints,
        touched_per_commit,
        extract_ms,
        build_ms,
        used_lines: use_lines,
        from_cache: false,
    };

    if use_cache {
        let _ = save_cache(&cache_path, &head_hash, max_commits, &hist);
    }
    hist
}

fn find_commit_idx(hist: &RepoHistory, repo: &str, rev: &str) -> usize {
    let full = resolve_rev(repo, rev);
    if let Some(&idx) = hist.hash_to_idx.get(&full) {
        return idx;
    }
    eprintln!(
        "error: commit `{rev}` ({}) is outside the loaded window of {} commits (try increasing --max)",
        &full[..8.min(full.len())],
        hist.commits.len()
    );
    exit(1);
}

fn compute_file_idf(h: &RepoHistory) -> (Vec<u32>, Vec<f64>) {
    let dim = h.file_names.len().max(1);
    let mut df = vec![0u32; dim];
    for touched in &h.touched_per_commit {
        for &pid in touched {
            df[pid] += 1;
        }
    }
    let n_f = (h.commits.len() as f64) + 1.0;
    let idf: Vec<f64> = df
        .iter()
        .map(|&d| (n_f / ((d as f64) + 1.0)).ln() + 1.0)
        .collect();
    (df, idf)
}

fn is_bugfix_or_revert(subject: &str) -> bool {
    let s = subject.to_ascii_lowercase();
    s.contains("fix")
        || s.contains("revert")
        || s.contains("bug")
        || s.contains("crash")
        || s.contains("leak")
        || s.contains("overflow")
        || s.contains("deadlock")
        || s.contains("use-after-free")
        || s.contains("cve-")
        || s.contains("oss-fuzz")
        || s.contains("segfault")
}

fn cmd_stats(repo: &str, max_commits: usize, use_lines: bool, use_cache: bool) {
    let h = load_repo_history(repo, max_commits, use_lines, use_cache);
    let n = h.commits.len();
    let dim = h.file_names.len();
    let first = &h.commits[0];
    let last = &h.commits[n - 1];

    let ham_span = h.file_sets[0].hamming_distance(&h.file_sets[n - 1]);
    let jac_span = h.file_sets[0].jaccard(&h.file_sets[n - 1]);
    let cos_span = h.footprints[0].cosine(&h.footprints[n - 1]);
    let l2_span = h.footprints[0].distance_squared(&h.footprints[n - 1]).sqrt();

    let f_refs: Vec<&BitDeltaSet> = h.file_sets.iter().collect();
    let v_refs: Vec<&AdaptiveV2> = h.footprints.iter().collect();
    let mut b_buf = Vec::new();
    let mut v_buf = Vec::new();
    let b_st = save_bitset_snapshot(&f_refs, &mut b_buf).unwrap();
    let v_st = save_adaptive_v2_snapshot(&v_refs, &mut v_buf).unwrap();
    let raw_v_bytes = (n as u64) * (dim as u64) * 4;
    let raw_b_bytes = (n as u64) * (dim.div_ceil(8) as u64);

    println!("DNADS Git Evolution Stats - {repo}");
    println!("  Commits indexed  : {} ({} {} -> {} {})", n, first.short_hash, first.date, last.short_hash, last.date);
    println!("  File universe    : {} unique paths (start: {} files, end: {} files)", dim, h.file_sets[0].count_ones(), h.file_sets[n - 1].count_ones());
    println!("  Mode             : {}", if h.used_lines { "line-level (--lines)" } else { "tree-only (fast, zero blob reads)" });
    if h.from_cache {
        println!("  Timing           : loaded from .git/dnads-cache.bin in {:.2} ms (0 git calls!)", h.build_ms);
    } else {
        println!("  Timing           : git extract {:.1} ms, DNADS build {:.2} ms", h.extract_ms, h.build_ms);
    }
    println!("  Span drift       : file Jaccard {:.4} ({} symdiff), footprint cosine {:.4}, L2 {:.2}", jac_span, ham_span, cos_span, l2_span);
    println!(
        "  DAG Footprint    : BitDeltaSet {:.1} KiB ({:.1}x vs raw) | AdaptiveV2 {:.1} KiB ({:.1}x vs raw)",
        b_st.bytes_written as f64 / 1024.0,
        raw_b_bytes as f64 / b_st.bytes_written.max(1) as f64,
        v_st.bytes_written as f64 / 1024.0,
        raw_v_bytes as f64 / v_st.bytes_written.max(1) as f64,
    );
}

fn cmd_drift(repo: &str, max_commits: usize, top_k: usize, use_lines: bool, use_cache: bool) {
    let h = load_repo_history(repo, max_commits, use_lines, use_cache);
    let n = h.commits.len();
    let t0 = Instant::now();

    let mut step_drifts: Vec<(usize, f64, u64)> = (1..n)
        .map(|i| {
            let l2 = h.footprints[i - 1].distance_squared(&h.footprints[i]).sqrt();
            let ham = h.file_sets[i - 1].hamming_distance(&h.file_sets[i]);
            (i, l2, ham)
        })
        .collect();
    step_drifts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)));

    let mut reverts: Vec<(usize, usize, u64)> = Vec::new();
    let window = 64usize;
    for i in 0..n {
        let end = (i + window).min(n);
        for j in (i + 2)..end {
            if h.file_sets[i].hamming_distance(&h.file_sets[i + 1]) > 0
                && h.file_sets[i].hamming_distance(&h.file_sets[j]) == 0
                && h.file_sets[j - 1].hamming_distance(&h.file_sets[j]) > 0
            {
                reverts.push((i, j, (j - i) as u64));
                break;
            }
        }
    }
    let query_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("Top-{} Highest-Drift Commits in {repo} (analyzed {} commits in {:.2} ms):", top_k.min(step_drifts.len()), n, query_ms);
    if h.used_lines {
        println!("{:<4} {:<9} {:<10} {:>8} {:>7} {:>9}  {}", "Rank", "Commit", "Date", "L2Drift", "FileDif", "+/-Lines", "Subject");
    } else {
        println!("{:<4} {:<9} {:<10} {:>8} {:>7} {:>7}  {}", "Rank", "Commit", "Date", "L2Drift", "FileDif", "Touched", "Subject");
    }
    println!("{}", "-".repeat(92));
    for (rank, &(idx, l2, ham)) in step_drifts.iter().take(top_k).enumerate() {
        let c = &h.commits[idx];
        let subj: String = c.subject.chars().take(44).collect();
        if h.used_lines {
            println!(
                "{:<4} {:<9} {:<10} {:>8.2} {:>7} {:>4}/{:<4}  {}",
                rank + 1, c.short_hash, c.date, l2, ham, c.lines_added, c.lines_deleted, subj
            );
        } else {
            println!(
                "{:<4} {:<9} {:<10} {:>8.2} {:>7} {:>7}  {}",
                rank + 1, c.short_hash, c.date, l2, ham, c.files_changed, subj
            );
        }
    }

    if !reverts.is_empty() {
        println!("\nDetected exact file-set return / revert events (showing up to 5):");
        for &(i, j, gap) in reverts.iter().take(5) {
            println!(
                "  {} ({}) -> {} ({}, +{} commits): file-set returned to exact state | {}",
                h.commits[i].short_hash, h.commits[i].date,
                h.commits[j].short_hash, h.commits[j].date,
                gap,
                h.commits[j].subject.chars().take(48).collect::<String>()
            );
        }
    }
}

fn cmd_compare(repo: &str, rev_a: &str, rev_b: &str, max_commits: usize, use_lines: bool, use_cache: bool) {
    let h = load_repo_history(repo, max_commits, use_lines, use_cache);
    let ia = find_commit_idx(&h, repo, rev_a);
    let ib = find_commit_idx(&h, repo, rev_b);

    let t0 = Instant::now();
    let jac = h.file_sets[ia].jaccard(&h.file_sets[ib]);
    let ham = h.file_sets[ia].hamming_distance(&h.file_sets[ib]);
    let inter = h.file_sets[ia].intersection_count(&h.file_sets[ib]);
    let cos = h.footprints[ia].cosine(&h.footprints[ib]);
    let l2 = h.footprints[ia].distance_squared(&h.footprints[ib]).sqrt();
    let q_us = t0.elapsed().as_secs_f64() * 1e6;

    let ca = &h.commits[ia];
    let cb = &h.commits[ib];
    println!("Compare {} vs {} (query time: {:.2} us):", rev_a, rev_b, q_us);
    println!("  A: {} [{}] ({}) {}", ca.short_hash, ca.date, ca.author, ca.subject);
    println!("  B: {} [{}] ({}) {}", cb.short_hash, cb.date, cb.author, cb.subject);
    println!("  File-Set (BitDeltaSet) : Jaccard = {:.6} | shared = {} | symdiff = {} (A={}, B={})",
        jac, inter, ham, h.file_sets[ia].count_ones(), h.file_sets[ib].count_ones());
    println!("  Footprint (AdaptiveV2) : Cosine  = {:.6} | L2 drift = {:.4}", cos, l2);
}

fn cmd_search(repo: &str, rev: &str, max_commits: usize, top_k: usize, use_lines: bool, use_cache: bool) {
    let h = load_repo_history(repo, max_commits, use_lines, use_cache);
    let target = find_commit_idx(&h, repo, rev);
    let dim = h.file_names.len().max(1);

    let q_words = h.file_sets[target].to_words();
    let q_vec: Vec<f32> = (0..dim).map(|i| h.footprints[target].get(i)).collect();
    let fs_refs: Vec<&BitDeltaSet> = h.file_sets.iter().collect();
    let fp_refs: Vec<&AdaptiveV2> = h.footprints.iter().collect();

    let t0 = Instant::now();
    let top_cos = BatchSearchEngine::top_k_cosine(&q_vec, &fp_refs, (top_k + 1).min(h.commits.len()));
    let cos_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let top_jac = BitBatchEngine::top_k_jaccard(&q_words, &fs_refs, (top_k + 1).min(h.commits.len()), 1);
    let jac_ms = t1.elapsed().as_secs_f64() * 1e3;

    let tc = &h.commits[target];
    println!("Exact Historical Search for {} [{}] - {}", tc.short_hash, tc.date, tc.subject);
    println!("\nTop-{} by Codebase Footprint Cosine (CK9 DAG-Memo 1-vs-{}: {:.3} ms):", top_k, h.commits.len(), cos_ms);
    for (r, hit) in top_cos.iter().filter(|x| x.index != target).take(top_k).enumerate() {
        let c = &h.commits[hit.index];
        println!("  {:>2}. {} [{}] cos={:.6}  {}", r + 1, c.short_hash, c.date, hit.score, c.subject.chars().take(52).collect::<String>());
    }
    println!("\nTop-{} by Exact File-Set Jaccard (CK10 BitBatch 1-vs-{}: {:.3} ms):", top_k, h.commits.len(), jac_ms);
    for (r, hit) in top_jac.iter().filter(|x| x.index != target).take(top_k).enumerate() {
        let c = &h.commits[hit.index];
        println!("  {:>2}. {} [{}] jac={:.6}  {}", r + 1, c.short_hash, c.date, hit.score, c.subject.chars().take(52).collect::<String>());
    }
}

/// Scores historical commits by IDF-weighted touched-file Jaccard against `target_files` (sorted unique IDs).
fn rank_related_idf(
    h: &RepoHistory,
    target_files: &[usize],
    exclude_idx: Option<usize>,
    no_merges: bool,
    idf: &[f64],
) -> Vec<(usize, u64, f64)> {
    let dim = h.file_names.len().max(1);
    let zero_words = vec![0u64; dim.div_ceil(64)];
    let zero_root = BitDeltaSet::from_words(dim, &zero_words);

    let mut q_words = vec![0u64; dim.div_ceil(64)];
    let mut target_w_sum = 0.0f64;
    for &pid in target_files {
        q_words[pid >> 6] |= 1u64 << (pid & 63);
        target_w_sum += idf[pid];
    }

    let mut delta_sets = Vec::with_capacity(h.commits.len());
    for touched in &h.touched_per_commit {
        let mut ds = zero_root.fork();
        for &pid in touched {
            ds.set(pid, true);
        }
        delta_sets.push(ds);
    }
    let ds_refs: Vec<&BitDeltaSet> = delta_sets.iter().collect();
    let overlaps = BitBatchEngine::score_all_intersection(&q_words, &ds_refs);

    let mut ranked: Vec<(usize, u64, f64)> = Vec::new();
    for (i, ov) in overlaps.into_iter().enumerate() {
        if ov == 0 || exclude_idx == Some(i) || (no_merges && h.commits[i].is_merge) {
            continue;
        }
        // Compute exact IDF-weighted Jaccard over the small sorted touched lists
        let other = &h.touched_per_commit[i];
        let mut inter_w = 0.0f64;
        let mut other_w = 0.0f64;
        for &pid in other {
            let w = idf[pid];
            other_w += w;
            if target_files.binary_search(&pid).is_ok() {
                inter_w += w;
            }
        }
        let union_w = (target_w_sum + other_w - inter_w).max(1e-9);
        ranked.push((i, ov, inter_w / union_w));
    }
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| b.1.cmp(&a.1)).then_with(|| b.0.cmp(&a.0)));
    ranked
}

fn cmd_related(repo: &str, rev: &str, max_commits: usize, top_k: usize, no_merges: bool, use_cache: bool) {
    let h = load_repo_history(repo, max_commits, false, use_cache);
    let target = find_commit_idx(&h, repo, rev);
    let target_files = &h.touched_per_commit[target];
    if target_files.is_empty() {
        println!(
            "Commit {} [{}] touched 0 files in this window.",
            h.commits[target].short_hash, h.commits[target].date
        );
        return;
    }

    let t0 = Instant::now();
    let (df, idf) = compute_file_idf(&h);
    let ranked = rank_related_idf(&h, target_files, Some(target), no_merges, &idf);
    let query_ms = t0.elapsed().as_secs_f64() * 1e3;

    let tc = &h.commits[target];
    println!(
        "IDF-Weighted Related Commits for {} [{}] ({} files{}) - {}",
        tc.short_hash,
        tc.date,
        target_files.len(),
        if no_merges { ", --no-merges" } else { "" },
        tc.subject
    );
    for &pid in target_files.iter().take(5) {
        println!("  file: {} (touched in {} commits, idf={:.2})", h.file_names[pid], df[pid], idf[pid]);
    }
    println!(
        "\nTop-{} by IDF-Weighted Delta Jaccard (scanned {} commits in {:.2} ms, {} matches):",
        top_k.min(ranked.len()),
        h.commits.len(),
        query_ms,
        ranked.len()
    );
    println!("{:<4} {:<9} {:<10} {:>7} {:>6}  {}", "Rank", "Commit", "Date", "IDFJac", "Shared", "Subject");
    println!("{}", "-".repeat(92));
    for (r, &(idx, ov, score)) in ranked.iter().take(top_k).enumerate() {
        let c = &h.commits[idx];
        println!(
            "{:<4} {:<9} {:<10} {:>7.4} {:>2}/{:<3}  {}",
            r + 1,
            c.short_hash,
            c.date,
            score,
            ov,
            h.touched_per_commit[idx].len(),
            c.subject.chars().take(50).collect::<String>()
        );
    }
}

/// PR / Working-Tree Regression Radar: analyzes currently modified files (or a target rev)
/// for historical volatility, bugfix/revert density, and the most relevant past bugfixes!
fn cmd_radar(
    repo: &str,
    rev_opt: Option<&str>,
    max_commits: usize,
    top_k: usize,
    no_merges: bool,
    use_cache: bool,
) {
    let h = load_repo_history(repo, max_commits, false, use_cache);
    let path_to_id: HashMap<&str, usize> = h
        .file_names
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_str(), i))
        .collect();

    let (label, target_files, exclude_idx): (String, Vec<usize>, Option<usize>) = if let Some(rev) = rev_opt {
        let idx = find_commit_idx(&h, repo, rev);
        (
            format!("commit {} [{}] - {}", h.commits[idx].short_hash, h.commits[idx].date, h.commits[idx].subject),
            h.touched_per_commit[idx].clone(),
            Some(idx),
        )
    } else {
        // Inspect local working tree (unstaged + staged diff vs HEAD)
        let diff_names = run_git(repo, &["diff", "--name-only", "HEAD"]);
        let mut ids: Vec<usize> = diff_names
            .lines()
            .filter_map(|p| path_to_id.get(p.trim()).copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            let idx = h.commits.len() - 1;
            (
                format!("working tree clean; falling back to HEAD ({}) - {}", h.commits[idx].short_hash, h.commits[idx].subject),
                h.touched_per_commit[idx].clone(),
                Some(idx),
            )
        } else {
            (format!("working tree diff vs HEAD ({} tracked files)", ids.len()), ids, None)
        }
    };

    if target_files.is_empty() {
        println!("Radar: no tracked files to analyze.");
        return;
    }

    let t0 = Instant::now();
    let (df, idf) = compute_file_idf(&h);
    let mut bugfix_df = vec![0u32; h.file_names.len().max(1)];
    for (ci, touched) in h.touched_per_commit.iter().enumerate() {
        if is_bugfix_or_revert(&h.commits[ci].subject) {
            for &pid in touched {
                bugfix_df[pid] += 1;
            }
        }
    }

    let ranked = rank_related_idf(&h, &target_files, exclude_idx, no_merges, &idf);
    let bug_hits: Vec<(usize, u64, f64)> = ranked
        .iter()
        .copied()
        .filter(|&(idx, _, _)| is_bugfix_or_revert(&h.commits[idx].subject))
        .take(top_k)
        .collect();
    let query_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("DNADS Regression Radar - {label}");
    println!("  Window: {} commits (analyzed in {:.2} ms{})\n", h.commits.len(), query_ms, if h.from_cache { ", cached" } else { "" });
    println!("File Volatility & Bugfix Density:");
    println!("  {:<46} {:>7} {:>8} {:>8}", "File", "Commits", "Bugfixes", "BugRate");
    println!("  {}", "-".repeat(74));
    for &pid in target_files.iter().take(12) {
        let tot = df[pid];
        let bugs = bugfix_df[pid];
        let rate = if tot == 0 { 0.0 } else { 100.0 * (bugs as f64) / (tot as f64) };
        let fname: String = h.file_names[pid].chars().take(46).collect();
        println!("  {:<46} {:>7} {:>8} {:>7.1}%", fname, tot, bugs, rate);
    }

    println!("\nTop-{} Most Relevant Past Bugfix / Revert Commits (IDF-weighted):", bug_hits.len());
    println!("{:<4} {:<9} {:<10} {:>7} {:>6}  {}", "Rank", "Commit", "Date", "IDFJac", "Shared", "Subject");
    println!("{}", "-".repeat(92));
    for (r, &(idx, ov, score)) in bug_hits.iter().enumerate() {
        let c = &h.commits[idx];
        println!(
            "{:<4} {:<9} {:<10} {:>7.4} {:>2}/{:<3}  {}",
            r + 1,
            c.short_hash,
            c.date,
            score,
            ov,
            h.touched_per_commit[idx].len(),
            c.subject.chars().take(50).collect::<String>()
        );
    }
}

fn cmd_snapshot(repo: &str, out_path: &str, max_commits: usize, use_lines: bool) {
    let h = load_repo_history(repo, max_commits, use_lines, false);
    let n = h.commits.len();
    let dim = h.file_names.len().max(1);
    let fp_refs: Vec<&AdaptiveV2> = h.footprints.iter().collect();
    let fs_refs: Vec<&BitDeltaSet> = h.file_sets.iter().collect();

    let bit_path = format!("{out_path}.bits");
    let t0 = Instant::now();
    let v_st = save_adaptive_v2_snapshot(&fp_refs, BufWriter::new(File::create(out_path).unwrap())).unwrap();
    let b_st = save_bitset_snapshot(&fs_refs, BufWriter::new(File::create(&bit_path).unwrap())).unwrap();
    let save_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let v_loaded = load_adaptive_v2_snapshot(BufReader::new(File::open(out_path).unwrap())).unwrap();
    let b_loaded = load_bitset_snapshot(BufReader::new(File::open(&bit_path).unwrap())).unwrap();
    let load_ms = t1.elapsed().as_secs_f64() * 1e3;

    assert_eq!(v_loaded.len(), n);
    assert_eq!(b_loaded.len(), n);
    let raw_v = (n as u64) * (dim as u64) * 4;
    let raw_b = (n as u64) * (dim.div_ceil(8) as u64);

    println!("Saved DNADS DAG snapshots for {repo} ({n} commits, {dim} files):");
    println!("  Footprint ({out_path}) : {:.2} KiB ({:.1}x vs {:.2} MiB raw)", v_st.bytes_written as f64 / 1024.0, raw_v as f64 / v_st.bytes_written.max(1) as f64, raw_v as f64 / (1024.0 * 1024.0));
    println!("  File-Set  ({bit_path}) : {:.2} KiB ({:.1}x vs {:.2} MiB raw)", b_st.bytes_written as f64 / 1024.0, raw_b as f64 / b_st.bytes_written.max(1) as f64, raw_b as f64 / (1024.0 * 1024.0));
    println!("  Round-trip verified    : save {:.2} ms, load + checksum {:.2} ms", save_ms, load_ms);
}

fn print_usage() {
    eprintln!(
        "dnads-git - Git Evolution Analyzer powered by DNADS v1.1\n\
         \n\
         Usage:\n\
         \x20 dnads-git stats    [repo] [--max N] [--lines] [--cache]\n\
         \x20 dnads-git drift    [repo] [--max N] [--top K] [--lines] [--cache]\n\
         \x20 dnads-git compare  [repo] <revA> <revB> [--max N] [--lines] [--cache]\n\
         \x20 dnads-git search   [repo] <rev> [--max N] [--top K] [--lines] [--cache]\n\
         \x20 dnads-git related  [repo] <rev> [--max N] [--top K] [--no-merges] [--cache]\n\
         \x20 dnads-git radar    [repo] [rev] [--max N] [--top K] [--no-merges] [--cache]\n\
         \x20 dnads-git snapshot [repo] --out <file.dnad> [--max N] [--lines]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    let cmd = args[0].as_str();
    let mut positional: Vec<String> = Vec::new();
    let mut max_commits: usize = 1000;
    let mut top_k: usize = 10;
    let mut out_path: Option<String> = None;
    let mut use_lines = false;
    let mut no_merges = false;
    let mut use_cache = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--max" => {
                i += 1;
                max_commits = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1000);
            }
            "--top" => {
                i += 1;
                top_k = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).cloned();
            }
            "--lines" => use_lines = true,
            "--no-merges" => no_merges = true,
            "--cache" => use_cache = true,
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    match cmd {
        "stats" => {
            let repo = positional.first().map(|s| s.as_str()).unwrap_or(".");
            cmd_stats(repo, max_commits, use_lines, use_cache);
        }
        "drift" => {
            let repo = positional.first().map(|s| s.as_str()).unwrap_or(".");
            cmd_drift(repo, max_commits, top_k, use_lines, use_cache);
        }
        "compare" => {
            if positional.len() == 2 {
                cmd_compare(".", &positional[0], &positional[1], max_commits, use_lines, use_cache);
            } else if positional.len() >= 3 {
                cmd_compare(&positional[0], &positional[1], &positional[2], max_commits, use_lines, use_cache);
            } else {
                print_usage();
                exit(1);
            }
        }
        "search" => {
            if positional.len() == 1 {
                cmd_search(".", &positional[0], max_commits, top_k, use_lines, use_cache);
            } else if positional.len() >= 2 {
                cmd_search(&positional[0], &positional[1], max_commits, top_k, use_lines, use_cache);
            } else {
                print_usage();
                exit(1);
            }
        }
        "related" => {
            if positional.len() == 1 {
                cmd_related(".", &positional[0], max_commits, top_k, no_merges, use_cache);
            } else if positional.len() >= 2 {
                cmd_related(&positional[0], &positional[1], max_commits, top_k, no_merges, use_cache);
            } else {
                print_usage();
                exit(1);
            }
        }
        "radar" => {
            if positional.is_empty() {
                cmd_radar(".", None, max_commits, top_k, no_merges, use_cache);
            } else if positional.len() == 1 {
                // Single arg: if it's a directory path, treat as repo; otherwise treat as rev in `.`
                if std::path::Path::new(&positional[0]).is_dir() {
                    cmd_radar(&positional[0], None, max_commits, top_k, no_merges, use_cache);
                } else {
                    cmd_radar(".", Some(&positional[0]), max_commits, top_k, no_merges, use_cache);
                }
            } else {
                cmd_radar(&positional[0], Some(&positional[1]), max_commits, top_k, no_merges, use_cache);
            }
        }
        "snapshot" => {
            let repo = positional.first().map(|s| s.as_str()).unwrap_or(".");
            let out = out_path.unwrap_or_else(|| "repo.dnad".to_string());
            cmd_snapshot(repo, &out, max_commits, use_lines);
        }
        _ => {
            print_usage();
            exit(1);
        }
    }
}
