//! `dnads-git`: Git Evolution Analyzer powered by DNADS v1.0
//!
//! Works directly on ANY local Git repository (working tree, bare repo, or blobless partial clone)
//! with zero external dependencies. Extracts commit history into:
//!   - `BitDeltaSet` (CK10): exact file-set presence at every commit
//!   - `AdaptiveV2` (CK8-A): cumulative file-churn / activity footprint vector at every commit
//!   - `BatchSearchEngine` / `BitBatchEngine` (CK9/CK10): 100%-exact 1-vs-K historical search
//!   - `storage` (CK11): DAG-deduplicated `.dnad` binary snapshot export
//!
//! By default uses tree-only Git traversal (`ls-tree --name-only` + `git log -m --first-parent --raw`),
//! which never inflates or fetches file blobs (runs in milliseconds even on huge repos like php-src
//! or blobless partial clones). Pass `--lines` to additionally run `--numstat` for line-level weights.
//!
//! Usage:
//! ```text
//! dnads-git stats    [repo] [--max N] [--lines]
//! dnads-git drift    [repo] [--max N] [--top K] [--lines]
//! dnads-git compare  [repo] <revA> <revB> [--max N] [--lines]
//! dnads-git search   [repo] <rev> [--max N] [--top K] [--lines]
//! dnads-git related  [repo] <rev> [--max N] [--top K]
//! dnads-git snapshot [repo] --out <file.dnad> [--max N] [--lines]
//! ```

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter};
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

#[derive(Clone, Debug)]
struct CommitMeta {
    hash: String,
    short_hash: String,
    date: String,
    author: String,
    subject: String,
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
        eprintln!("error: git {} failed: {}", args.first().copied().unwrap_or(""), stderr.trim());
        exit(1);
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn check_git_repo(repo: &str) {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "--git-dir"])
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
}

fn resolve_rev(repo: &str, rev: &str) -> String {
    run_git(repo, &["rev-parse", "--verify", &format!("{rev}^{{commit}}")])
        .trim()
        .to_string()
}

fn load_repo_history(repo: &str, max_commits: usize, use_lines: bool) -> RepoHistory {
    check_git_repo(repo);
    let t_ext = Instant::now();

    // 1. Grab latest `max_commits` along first-parent history, then reverse to chronological order.
    let limit_str = max_commits.to_string();
    let log_meta = run_git(
        repo,
        &[
            "log",
            "--first-parent",
            "-n",
            &limit_str,
            "--format=%H\t%as\t%an\t%s",
        ],
    );
    let mut commits: Vec<CommitMeta> = log_meta
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut parts = line.splitn(4, '\t');
            let hash = parts.next().unwrap_or("").to_string();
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

    // 2. Initial tree at commits[0].
    // Default mode uses `ls-tree -r --name-only` (pure tree walk, zero blob fetches/inflations!).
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

    // 3. Single-pass tree-only diff (`-m --first-parent --raw --no-renames`) — ZERO blob reads!
    // Optional `--lines` adds `--numstat` for line-level weights on full local repos.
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

    // 4. Construct persistent DNADS structures: BitDeltaSet + AdaptiveV2.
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

    RepoHistory {
        commits,
        hash_to_idx,
        file_names,
        file_sets,
        footprints,
        touched_per_commit,
        extract_ms,
        build_ms,
        used_lines: use_lines,
    }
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

fn cmd_stats(repo: &str, max_commits: usize, use_lines: bool) {
    let h = load_repo_history(repo, max_commits, use_lines);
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
    println!("  Timing           : git extract {:.1} ms, DNADS build {:.2} ms", h.extract_ms, h.build_ms);
    println!("  Span drift       : file Jaccard {:.4} ({} symdiff), footprint cosine {:.4}, L2 {:.2}", jac_span, ham_span, cos_span, l2_span);
    println!(
        "  DAG Footprint    : BitDeltaSet {:.1} KiB ({:.1}x vs raw) | AdaptiveV2 {:.1} KiB ({:.1}x vs raw)",
        b_st.bytes_written as f64 / 1024.0,
        raw_b_bytes as f64 / b_st.bytes_written.max(1) as f64,
        v_st.bytes_written as f64 / 1024.0,
        raw_v_bytes as f64 / v_st.bytes_written.max(1) as f64,
    );
}

fn cmd_drift(repo: &str, max_commits: usize, top_k: usize, use_lines: bool) {
    let h = load_repo_history(repo, max_commits, use_lines);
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

fn cmd_compare(repo: &str, rev_a: &str, rev_b: &str, max_commits: usize, use_lines: bool) {
    let h = load_repo_history(repo, max_commits, use_lines);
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

fn cmd_search(repo: &str, rev: &str, max_commits: usize, top_k: usize, use_lines: bool) {
    let h = load_repo_history(repo, max_commits, use_lines);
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

fn cmd_related(repo: &str, rev: &str, max_commits: usize, top_k: usize) {
    let h = load_repo_history(repo, max_commits, false);
    let target = find_commit_idx(&h, repo, rev);
    let target_files = &h.touched_per_commit[target];
    if target_files.is_empty() {
        println!(
            "Commit {} [{}] touched 0 files in this window (root commit or empty commit).",
            h.commits[target].short_hash, h.commits[target].date
        );
        return;
    }

    let t0 = Instant::now();
    // Build a shared zero-base BitDeltaSet collection of per-commit touched files and score via BitBatchEngine.
    let dim = h.file_names.len().max(1);
    let zero_words = vec![0u64; dim.div_ceil(64)];
    let zero_root = BitDeltaSet::from_words(dim, &zero_words);
    let mut delta_sets = Vec::with_capacity(h.commits.len());
    for touched in &h.touched_per_commit {
        let mut ds = zero_root.fork();
        for &pid in touched {
            ds.set(pid, true);
        }
        delta_sets.push(ds);
    }
    let q_words = delta_sets[target].to_words();
    let ds_refs: Vec<&BitDeltaSet> = delta_sets.iter().collect();
    let overlaps = BitBatchEngine::score_all_intersection(&q_words, &ds_refs);

    let t_len = target_files.len() as u64;
    let mut ranked: Vec<(usize, u64, f64)> = overlaps
        .into_iter()
        .enumerate()
        .filter(|&(i, ov)| i != target && ov > 0)
        .map(|(i, ov)| {
            let u = t_len + (h.touched_per_commit[i].len() as u64) - ov;
            let jac = (ov as f64) / (u.max(1) as f64);
            (i, ov, jac)
        })
        .collect();
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| b.1.cmp(&a.1)).then_with(|| b.0.cmp(&a.0)));
    let query_ms = t0.elapsed().as_secs_f64() * 1e3;

    let tc = &h.commits[target];
    println!(
        "Related Historical Commits for {} [{}] ({} files touched) - {}",
        tc.short_hash, tc.date, target_files.len(), tc.subject
    );
    let sample_paths: Vec<&str> = target_files.iter().take(4).map(|&id| h.file_names[id].as_str()).collect();
    println!("  Target files: {}{}", sample_paths.join(", "), if target_files.len() > 4 { ", ..." } else { "" });
    println!(
        "\nTop-{} by Touched-File Delta Jaccard (scanned {} commits in {:.2} ms, {} matches):",
        top_k.min(ranked.len()),
        h.commits.len(),
        query_ms,
        ranked.len()
    );
    println!("{:<4} {:<9} {:<10} {:>7} {:>6}  {}", "Rank", "Commit", "Date", "Jaccard", "Shared", "Subject");
    println!("{}", "-".repeat(92));
    for (r, &(idx, ov, jac)) in ranked.iter().take(top_k).enumerate() {
        let c = &h.commits[idx];
        println!(
            "{:<4} {:<9} {:<10} {:>7.4} {:>2}/{:<3}  {}",
            r + 1,
            c.short_hash,
            c.date,
            jac,
            ov,
            h.touched_per_commit[idx].len(),
            c.subject.chars().take(50).collect::<String>()
        );
    }
}

fn cmd_snapshot(repo: &str, out_path: &str, max_commits: usize, use_lines: bool) {
    let h = load_repo_history(repo, max_commits, use_lines);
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
        "dnads-git - Git Evolution Analyzer powered by DNADS v1.0\n\
         \n\
         Usage:\n\
         \x20 dnads-git stats    [repo] [--max N] [--lines]\n\
         \x20 dnads-git drift    [repo] [--max N] [--top K] [--lines]\n\
         \x20 dnads-git compare  [repo] <revA> <revB> [--max N] [--lines]\n\
         \x20 dnads-git search   [repo] <rev> [--max N] [--top K] [--lines]\n\
         \x20 dnads-git related  [repo] <rev> [--max N] [--top K]\n\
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
            "--lines" => {
                use_lines = true;
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    match cmd {
        "stats" => {
            let repo = positional.first().map(|s| s.as_str()).unwrap_or(".");
            cmd_stats(repo, max_commits, use_lines);
        }
        "drift" => {
            let repo = positional.first().map(|s| s.as_str()).unwrap_or(".");
            cmd_drift(repo, max_commits, top_k, use_lines);
        }
        "compare" => {
            if positional.len() == 2 {
                cmd_compare(".", &positional[0], &positional[1], max_commits, use_lines);
            } else if positional.len() >= 3 {
                cmd_compare(&positional[0], &positional[1], &positional[2], max_commits, use_lines);
            } else {
                print_usage();
                exit(1);
            }
        }
        "search" => {
            if positional.len() == 1 {
                cmd_search(".", &positional[0], max_commits, top_k, use_lines);
            } else if positional.len() >= 2 {
                cmd_search(&positional[0], &positional[1], max_commits, top_k, use_lines);
            } else {
                print_usage();
                exit(1);
            }
        }
        "related" => {
            if positional.len() == 1 {
                cmd_related(".", &positional[0], max_commits, top_k);
            } else if positional.len() >= 2 {
                cmd_related(&positional[0], &positional[1], max_commits, top_k);
            } else {
                print_usage();
                exit(1);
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
