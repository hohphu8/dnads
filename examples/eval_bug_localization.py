#!/usr/bin/env python3
"""
Experiment #5 (Tier 1): Leak-Free Historical Bugfix Co-File Localization Benchmark.

Evaluates whether DNADS `dnads_repo_context` (`co_changed_files`) helps predict which
companion files (headers, stubs, arginfo, companion C modules, regression tests) must be
edited together when fixing a real historical bug, under STRICT ZERO-LEAKAGE conditions:

  For every evaluated bugfix commit C at chronological index i:
    - History visible to every method is strictly [0 .. i-1] (equivalent to `dnads mcp --at C~1`).
    - Zero commits >= i ever enter the index.
    - Given ONLY 1 primary source file `f_start` from C, each method ranks candidate companion
      files to recover the hidden files `touched(C) \\ {f_start}`.

Compares 4 methods on the exact same 100 real multi-file bugfixes:
  1. `same_dir_recent`     : Most recently modified files in the same directory (no co-change).
  2. `raw_cochange`        : Unfiltered co-change (includes merges & giant sweeping commits).
  3. `dnads_cochange`      : Exact DNADS MCP `repo_context` algorithm (no merges, <=40 files, Jaccard).
  4. `dnads+dir_fallback`  : DNADS co-change topped up with same-dir recent when < K results.

Also cross-checks 3 sampled bugs directly against live `dnads mcp --at <C>~1` to verify
exact parity with the Rust MCP server.

Usage:
  python3 examples/eval_bug_localization.py --repo ~/pr-work/php-src-84 --max 20000 --n-bugs 100
"""

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict


def run_git(repo: str, args):
    return subprocess.check_output(
        ["git", "-C", repo, "-c", "core.quotePath=false", *args],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def is_bugfix(subject: str) -> bool:
    s = subject.lower()
    return any(
        k in s
        for k in (
            "fix", "bug", "crash", "leak", "regression", "overflow",
            "cve", "race", "deadlock", "segfault", "use-after-free",
            "gh-", "oss-fuzz",
        )
    )


def is_test_file(path: str) -> bool:
    p = path.lower()
    return (
        "/tests/" in p
        or p.startswith("tests/")
        or p.endswith(".phpt")
        or p.endswith("_test.rs")
        or p.endswith("_test.py")
    )


def is_source_file(path: str) -> bool:
    if is_test_file(path):
        return False
    return path.endswith((".c", ".h", ".cc", ".cpp", ".rs", ".py", ".php", ".stub.php", ".y", ".l"))


def extract_history(repo: str, max_commits: int):
    t0 = time.perf_counter()
    raw = run_git(
        repo,
        [
            "log",
            "-m",
            "--first-parent",
            "-n",
            str(max_commits),
            "--raw",
            "--no-renames",
            "--format=@@@%H\t%P\t%as\t%s",
        ],
    )
    commits = []
    cur = None
    for line in raw.splitlines():
        if line.startswith("@@@"):
            if cur is not None:
                cur["files"] = sorted(cur["files"])
                commits.append(cur)
            parts = line[3:].split("\t", 3)
            h = parts[0]
            parents = parts[1] if len(parts) > 1 else ""
            dt = parts[2] if len(parts) > 2 else ""
            subj = parts[3] if len(parts) > 3 else ""
            cur = {
                "hash": h,
                "date": dt,
                "subject": subj,
                "is_merge": len(parents.split()) > 1,
                "files": set(),
            }
        elif line.startswith(":") and "\t" in line and cur is not None:
            _, path = line.split("\t", 1)
            cur["files"].add(path)
    if cur is not None:
        cur["files"] = sorted(cur["files"])
        commits.append(cur)
    commits.reverse()  # Chronological: oldest (0) -> newest (N-1)
    return commits, (time.perf_counter() - t0) * 1e3


def score_ranking(ranked_paths, ground_truth_set):
    if not ground_truth_set:
        return None
    top1 = ranked_paths[:1]
    top5 = ranked_paths[:5]
    top10 = ranked_paths[:10]
    hit1 = 1.0 if any(p in ground_truth_set for p in top1) else 0.0
    hit5 = 1.0 if any(p in ground_truth_set for p in top5) else 0.0
    hit10 = 1.0 if any(p in ground_truth_set for p in top10) else 0.0
    rec5 = sum(1 for p in top5 if p in ground_truth_set) / len(ground_truth_set)
    rec10 = sum(1 for p in top10 if p in ground_truth_set) / len(ground_truth_set)
    rr = 0.0
    for rank, p in enumerate(ranked_paths[:20], start=1):
        if p in ground_truth_set:
            rr = 1.0 / rank
            break
    return (hit1, hit5, hit10, rec5, rec10, rr)


def verify_live_mcp_at_rev(dnads_bin: str, repo: str, rev_hash: str, target_file: str, max_commits: int):
    cmd = [dnads_bin, "mcp", "--repo", repo, "--at", rev_hash, "--max", str(max_commits), "--no-cache"]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        proc.stdin.write(
            json.dumps({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "eval", "version": "1"}},
            }) + "\n"
        )
        proc.stdin.flush()
        proc.stdout.readline()
        proc.stdin.write(
            json.dumps({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "dnads_repo_context", "arguments": {"files": [target_file], "top_k": 10}},
            }) + "\n"
        )
        proc.stdin.flush()
        resp = json.loads(proc.stdout.readline())
        payload = json.loads(resp["result"]["content"][0]["text"])
        return [c["file"] for c in payload["co_changed_files"]]
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description="Experiment #5 Tier 1: Leak-Free Bug Co-File Localization")
    parser.add_argument("--repo", default="/home/hohphu/pr-work/php-src-84", help="Git repo path")
    parser.add_argument("--max", type=int, default=20000, help="Max --first-parent commits")
    parser.add_argument("--n-bugs", type=int, default=100, help="Number of recent multi-file bugfixes to evaluate")
    parser.add_argument("--max-commit-files", type=int, default=40, help="DNADS max_commit_files threshold")
    args = parser.parse_args()

    repo = os.path.abspath(args.repo)
    commits, ext_ms = extract_history(repo, args.max)
    n = len(commits)
    print(f"=== Experiment #5 (Tier 1): Leak-Free Bug Co-File Localization ({n:,} commits extracted in {ext_ms:.0f} ms) ===")

    # Select recent multi-file non-merge bugfixes:
    #   - Table A: up to `n_bugs` general multi-file bugfixes (including NEWS/tests)
    #   - Table B: up to `n_bugs` multi-source bugfixes (>= 2 existing non-test source/header/stub files!)
    min_idx = max(500, n // 4)
    eval_indices = []
    for ci in range(n - 1, min_idx - 1, -1):
        c = commits[ci]
        if c["is_merge"] or not is_bugfix(c["subject"]):
            continue
        files = c["files"]
        if not (2 <= len(files) <= 8):
            continue
        src_files = [f for f in files if is_source_file(f)]
        if not src_files:
            continue
        eval_indices.append(ci)
    eval_indices.reverse()  # chronological order!
    eval_set = set(eval_indices)

    # Online chronological pass (strict zero leakage: evaluate ci using ONLY state from 0..ci-1!)
    seen_files = set()
    dir_last_seen = defaultdict(dict)  # dir -> {path: last_commit_idx}
    raw_postings = defaultdict(list)   # path -> [ci]
    qual_postings = defaultdict(list)  # path -> [ci] (non-merge & len <= max_commit_files)

    methods = ["same_dir_recent", "raw_cochange", "dnads_cochange", "dnads+dir_fallback"]
    all_scores = {m: [] for m in methods}
    src_only_scores = {m: [] for m in methods}
    evaluated_cases = []
    src_cases = []

    for ci, c in enumerate(commits):
        if ci in eval_set and (len(evaluated_cases) < args.n_bugs or len(src_cases) < args.n_bugs):
            files = c["files"]
            src_files = [f for f in files if is_source_file(f) and f in seen_files]
            if src_files:
                src_files.sort(key=lambda p: (0 if p.endswith((".c", ".rs", ".py", ".php")) else 1, p))
                f_start = src_files[0]
                hidden_all = {f for f in files if f != f_start and f in seen_files}
                hidden_src = {f for f in hidden_all if is_source_file(f)}

                need_all = len(evaluated_cases) < args.n_bugs and bool(hidden_all)
                need_src = len(src_cases) < args.n_bugs and bool(hidden_src)

                if need_all or need_src:
                    # 1. Same-dir recent baseline
                    dname = os.path.dirname(f_start)
                    dir_cands = [
                        (last_ci, p)
                        for p, last_ci in dir_last_seen[dname].items()
                        if p != f_start
                    ]
                    dir_cands.sort(reverse=True)
                    rank_dir = [p for _, p in dir_cands[:20]]

                    # 2. Raw unfiltered co-change baseline
                    raw_co = defaultdict(int)
                    for prev_ci in raw_postings[f_start]:
                        for p in commits[prev_ci]["files"]:
                            if p != f_start:
                                raw_co[p] += 1
                    rank_raw = [p for p, _ in sorted(raw_co.items(), key=lambda x: (-x[1], x[0]))[:20]]

                    # 3. Exact DNADS MCP `co_changed_files` algorithm (no merges, <= max_commit_files, Jaccard)
                    qual_list = qual_postings[f_start]
                    target_q = len(qual_list)
                    dnads_co = defaultdict(int)
                    for prev_ci in qual_list:
                        for p in commits[prev_ci]["files"]:
                            if p != f_start:
                                dnads_co[p] += 1
                    dnads_scored = []
                    for p, co in dnads_co.items():
                        if co < 2 and target_q > 3:
                            continue
                        other_q = max(len(qual_postings[p]), co)
                        union = max(1, target_q + other_q - co)
                        dnads_scored.append((co / union, co, p))
                    dnads_scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
                    rank_dnads = [p for _, _, p in dnads_scored[:20]]

                    # 4. Hybrid: DNADS co-change + same-dir recent fallback
                    seen_r = set(rank_dnads)
                    rank_hybrid = list(rank_dnads) + [p for p in rank_dir if p not in seen_r]
                    rank_hybrid = rank_hybrid[:20]

                    rankings = {
                        "same_dir_recent": rank_dir,
                        "raw_cochange": rank_raw,
                        "dnads_cochange": rank_dnads,
                        "dnads+dir_fallback": rank_hybrid,
                    }
                    if need_all:
                        for m, r in rankings.items():
                            all_scores[m].append(score_ranking(r, hidden_all))
                        evaluated_cases.append((ci, c["hash"], f_start, sorted(hidden_all), rank_dnads[:10]))
                    if need_src:
                        for m, r in rankings.items():
                            src_only_scores[m].append(score_ranking(r, hidden_src))
                        src_cases.append((ci, c["hash"], c["date"], c["subject"], f_start, sorted(hidden_src), rank_dnads[:10]))

        # NOW update historical state with commit `ci` (strictly AFTER evaluating `ci`!)
        files = c["files"]
        is_qual = (not c["is_merge"]) and (len(files) <= args.max_commit_files)
        for p in files:
            seen_files.add(p)
            dir_last_seen[os.path.dirname(p)][p] = ci
            raw_postings[p].append(ci)
            if is_qual:
                qual_postings[p].append(ci)

    n_eval = len(evaluated_cases)
    n_src_eval = len(src_cases)
    print(f"  Evaluated {n_eval} general multi-file bugfixes + {n_src_eval} multi-source bugfixes (strict cutoff <= fix~1, ZERO leakage)\n")

    def print_table(title, score_dict):
        print(f"  {title}:")
        print(f"    {'Method':<22} {'Hit@1':>8} {'Hit@5':>8} {'Hit@10':>8} {'Rec@5':>8} {'Rec@10':>8} {'MRR':>8}")
        print("    " + "-" * 72)
        for m in methods:
            rows = score_dict[m]
            k = max(1, len(rows))
            avg = [sum(r[j] for r in rows) / k for j in range(6)]
            print(
                f"    {m:<22} {avg[0]*100:>7.1f}% {avg[1]*100:>7.1f}% {avg[2]*100:>7.1f}% "
                f"{avg[3]*100:>7.1f}% {avg[4]*100:>7.1f}% {avg[5]:>8.3f}"
            )
        print()

    print_table(f"[A] All Existing Companion Files incl. NEWS/tests (N={n_eval} bugfixes)", all_scores)
    print_table(f"[B] Real Companion Source/Header/Stub Files Only (N={n_src_eval} bugfixes)", src_only_scores)

    # Cross-check 2 real multi-source cases directly through live `dnads mcp --at <C>~1`!
    dnads_bin = os.path.join(os.path.dirname(__file__), "..", "target", "release", "dnads")
    if os.path.exists(dnads_bin) and src_cases:
        print("[C] Live Parity Cross-Check against `dnads mcp --at <fix>~1` (2 multi-source bugs):")
        for ci, h, dt, subj, f_start, hidden, expected_top10 in src_cases[-2:]:
            prev_h = commits[ci - 1]["hash"]
            live_top10 = verify_live_mcp_at_rev(dnads_bin, repo, prev_h, f_start, ci)
            overlap = len(set(live_top10[:5]) & set(expected_top10[:5]))
            hit_hidden = [p for p in live_top10 if p in hidden]
            print(
                f"    fix={h[:8]} [{dt}] clue=`{f_start}` -> "
                f"live MCP top-5 overlap={overlap}/5 | recovered={hit_hidden} (truth={hidden})"
            )


if __name__ == "__main__":
    main()
