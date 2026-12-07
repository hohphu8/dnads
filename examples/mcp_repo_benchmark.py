#!/usr/bin/env python3
"""
Live MCP Client Demo & Apples-to-Apples Benchmark: `dnads mcp` vs `git` CLI vs Indexed SQLite.

Spawns `dnads mcp` over stdio JSON-RPC 2.0, audits multi-revision historical file-set parity
(including merge commits!) against `git ls-tree -r --name-only`, inspects live coding-agent
context (`dnads_repo_context`), and benchmarks 4 query classes fairly against:
  1. Direct `git` CLI (`git log --first-parent`, `git diff --diff-filter=AD`, `git ls-tree` set diff)
  2. Indexed SQLite (`sqlite3` with `(path, commit_idx)` index + precomputed `file_idf` table
     computing the EXACT SAME IDF-weighted Jaccard bugfix ranking and co-change Jaccard)
  3. Live `dnads mcp` stdio server (resident `RepoIndex` with `BitDeltaSet` + `AdaptiveV2` + postings)

Usage:
  python3 examples/mcp_repo_benchmark.py
  python3 examples/mcp_repo_benchmark.py --repo ~/pr-work/php-src-84 --file ext/ffi/ffi.c --max 20000 --verify-samples 100
"""

import argparse
import json
import math
import os
import sqlite3
import subprocess
import tempfile
import time


class McpStdioClient:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._id = 0

    def request(self, method: str, params=None):
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"MCP server closed stdout unexpectedly: {err}")
        return json.loads(line)

    def notify(self, method: str, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def call_tool(self, name: str, arguments: dict):
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        res = resp["result"]
        if res.get("isError"):
            raise RuntimeError(f"tool {name} error: {res['content'][0]['text']}")
        return json.loads(res["content"][0]["text"])

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait(timeout=5)


def run_git(repo: str, args):
    return subprocess.check_output(
        ["git", "-C", repo, "-c", "core.quotePath=false", *args],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def build_sqlite_index(repo: str, max_commits: int, db_path: str):
    """Builds a fair, indexed SQLite baseline with precomputed IDF weights matching DNADS exactly."""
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
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE commits (
            idx INTEGER PRIMARY KEY,
            hash TEXT,
            date TEXT,
            subject TEXT,
            is_merge INTEGER,
            is_bugfix INTEGER,
            n_files INTEGER,
            idf_sum REAL
        );
        CREATE TABLE touched (
            commit_idx INTEGER,
            path TEXT
        );
        CREATE TABLE file_stats (
            path TEXT PRIMARY KEY,
            df INTEGER,
            qual_df INTEGER,
            idf REAL
        );
        """
    )

    commits = []
    commit_files = []
    cur_idx = -1
    cur_files = set()

    def flush_cur():
        if cur_idx >= 0:
            commit_files.append(list(cur_files))
            commits[cur_idx] = (*commits[cur_idx][:6], len(cur_files), 0.0)

    for line in raw.splitlines():
        if line.startswith("@@@"):
            flush_cur()
            parts = line[3:].split("\t", 3)
            h = parts[0]
            parents = parts[1] if len(parts) > 1 else ""
            dt = parts[2] if len(parts) > 2 else ""
            subj = parts[3] if len(parts) > 3 else ""
            is_merge = 1 if len(parents.split()) > 1 else 0
            sl = subj.lower()
            is_bug = 1 if any(
                k in sl
                for k in (
                    "fix", "bug", "revert", "crash", "leak", "regression",
                    "overflow", "cve", "race", "deadlock", "segfault", "ub ",
                    "null", "use-after-free",
                )
            ) else 0
            cur_idx = len(commits)
            commits.append((cur_idx, h, dt, subj, is_merge, is_bug, 0, 0.0))
            cur_files = set()
        elif line.startswith(":") and "\t" in line and cur_idx >= 0:
            _, path = line.split("\t", 1)
            cur_files.add(path)
    flush_cur()

    n_commits = len(commits)
    df = {}
    qual_df = {}
    for ci, files in enumerate(commit_files):
        is_merge = commits[ci][4]
        is_qual = (is_merge == 0) and (len(files) <= 40)
        for p in files:
            df[p] = df.get(p, 0) + 1
            if is_qual:
                qual_df[p] = qual_df.get(p, 0) + 1

    idf = {p: math.log((n_commits + 1.0) / (cnt + 1.0)) + 1.0 for p, cnt in df.items()}
    touched_rows = []
    for ci, files in enumerate(commit_files):
        wsum = sum(idf[p] for p in files)
        commits[ci] = (*commits[ci][:7], wsum)
        for p in files:
            touched_rows.append((ci, p))

    file_rows = [(p, df[p], qual_df.get(p, 0), idf[p]) for p in df]
    cur.executemany("INSERT INTO commits VALUES (?,?,?,?,?,?,?,?)", commits)
    cur.executemany("INSERT INTO touched VALUES (?,?)", touched_rows)
    cur.executemany("INSERT INTO file_stats VALUES (?,?,?,?)", file_rows)
    cur.execute("CREATE INDEX idx_touched_path ON touched(path)")
    cur.execute("CREATE INDEX idx_touched_commit ON touched(commit_idx)")
    conn.commit()
    build_ms = (time.perf_counter() - t0) * 1e3
    db_kib = os.path.getsize(db_path) / 1024.0
    return conn, n_commits, build_ms, db_kib


def sqlite_file_context_idf(conn: sqlite3.Connection, target_file: str, top_k: int = 8):
    """Apples-to-apples pre-edit context in SQLite: volatility + Jaccard co-change + IDF-weighted bugfixes."""
    cur = conn.cursor()
    row = cur.execute("SELECT df, qual_df, idf FROM file_stats WHERE path = ?", (target_file,)).fetchone()
    if row is None:
        return None, [], []
    _, target_qual_df, target_idf = row

    vol = cur.execute(
        """
        SELECT COUNT(*), COALESCE(SUM(c.is_bugfix), 0)
        FROM touched t JOIN commits c ON c.idx = t.commit_idx
        WHERE t.path = ? AND c.is_merge = 0
        """,
        (target_file,),
    ).fetchone()

    co = cur.execute(
        """
        SELECT t2.path,
               COUNT(*) AS co_cnt,
               CAST(COUNT(*) AS REAL) / MAX(1, ? + fs.qual_df - COUNT(*)) AS jaccard,
               SUM(c.is_bugfix) AS bug_co
        FROM touched t1
        JOIN commits c ON c.idx = t1.commit_idx
        JOIN touched t2 ON t2.commit_idx = t1.commit_idx
        JOIN file_stats fs ON fs.path = t2.path
        WHERE t1.path = ? AND c.is_merge = 0 AND c.n_files <= 40 AND t2.path != ?
        GROUP BY t2.path
        HAVING co_cnt >= 2 OR ? <= 3
        ORDER BY jaccard DESC, co_cnt DESC
        LIMIT ?
        """,
        (target_qual_df, target_file, target_file, target_qual_df, top_k),
    ).fetchall()

    # Exact IDF-weighted Jaccard over single target file: idf(target) / (idf(target) + c.idf_sum - idf(target)) = idf(target) / c.idf_sum
    bugs = cur.execute(
        """
        SELECT c.hash, c.date, c.subject, (? / MAX(c.idf_sum, 1e-9)) AS idf_jaccard
        FROM touched t
        JOIN commits c ON c.idx = t.commit_idx
        WHERE t.path = ? AND c.is_merge = 0 AND c.is_bugfix = 1
        ORDER BY idf_jaccard DESC, c.idx DESC
        LIMIT ?
        """,
        (target_idf, target_file, top_k),
    ).fetchall()
    return vol, co, bugs


def main():
    parser = argparse.ArgumentParser(description="Fair benchmark: dnads mcp vs git CLI vs SQLite (IDF)")
    parser.add_argument("--repo", default=".", help="Git repository path")
    parser.add_argument("--file", default="src/space.rs", help="Target file path to query")
    parser.add_argument("--max", type=int, default=20000, help="Max --first-parent commits to index")
    parser.add_argument("--verify-samples", type=int, default=100, help="Historical revisions to audit vs git ls-tree")
    parser.add_argument("--no-cache", action="store_true", help="Disable .git/dnads-repo-index.bin cache")
    args = parser.parse_args()

    dnads_bin = os.path.join(os.path.dirname(__file__), "..", "target", "release", "dnads")
    if not os.path.exists(dnads_bin):
        dnads_bin = "dnads"

    repo = os.path.abspath(args.repo)
    cmd = [dnads_bin, "mcp", "--repo", repo, "--max", str(args.max)]
    if args.no_cache:
        cmd.append("--no-cache")

    print("=== DNADS MCP Repository Intelligence Benchmark (Apples-to-Apples) ===")
    print(f"  Repo   : {repo}")
    print(f"  Target : {args.file} | max_commits={args.max:,} | verify_samples={args.verify_samples}\n")

    t_start = time.perf_counter()
    client = McpStdioClient(cmd)
    init = client.request(
        "initialize",
        {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "dnads-bench", "version": "1.1"},
        },
    )
    client.notify("notifications/initialized")
    startup_ms = (time.perf_counter() - t_start) * 1e3

    stats = client.call_tool("dnads_repo_stats", {})
    n_samples = min(args.verify_samples, stats["commits_indexed"])
    verify = client.call_tool(
        "dnads_repo_verify_tree",
        {"sample_count": n_samples, "include_merges": True},
    )
    print(
        f"[1] MCP Startup & Multi-Revision Parity Audit (server={init['result']['serverInfo']['name']} v{init['result']['serverInfo']['version']}):\n"
        f"    Commits indexed : {stats['commits_indexed']:,} ({stats['oldest_commit']}..{stats['head_commit']}, scope={stats['scope']})\n"
        f"    Tracked paths   : {stats['tracked_paths_total']:,} (at HEAD: {stats['files_at_head']:,})\n"
        f"    Startup+index   : {startup_ms:.1f} ms (from_cache={stats['from_cache']}, extract={stats['extract_ms']:.1f} ms, build={stats['build_ms']:.1f} ms)\n"
        f"    ls-tree parity  : {verify['exact_matches']}/{verify['total_checked']} revisions exact "
        f"(merges_checked={verify['merges_checked']}, all_exact={verify['all_exact']}, audit={verify['query_ms']:.1f} ms)\n"
    )
    if not verify["all_exact"]:
        print(f"    WARNING MISMATCHES: {verify['mismatches'][:3]}\n")

    ctx = client.call_tool("dnads_repo_context", {"files": [args.file], "top_k": 5})
    print(f"[2] Live `dnads_repo_context` for `{args.file}` (server query={ctx['query_ms']:.3f} ms):")
    for fv in ctx["file_volatility"]:
        print(
            f"    Volatility : {fv['commits_touching']} commits, {fv['bugfix_commits']} bugfixes "
            f"({fv['bug_rate_pct']:.1f}% bug rate, idf={fv['idf']:.2f}, at_head={fv['exists_at_head']})"
        )
    if ctx["co_changed_files"]:
        print("    Co-changed coupled files:")
        for c in ctx["co_changed_files"][:5]:
            print(
                f"      - {c['file']} ({c['co_commits']}/{c['target_commits']} = {c['coupling_pct']:.1f}% coupling, "
                f"jaccard={c['jaccard']:.3f}, bugfix_co={c['bugfix_co_commits']})"
            )
    if ctx["relevant_bugfixes"]:
        print("    Relevant past bugfixes (IDF-weighted):")
        for b in ctx["relevant_bugfixes"][:5]:
            print(
                f"      - {b['commit']} [{b['date']}] (idf_jac={b['idf_jaccard']:.3f}, "
                f"shared={b['shared_files']}/{b['total_files']}) {b['subject'][:65]}"
            )
    print()

    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tf:
        db_path = tf.name
    try:
        conn, sq_commits, sq_build_ms, sq_kib = build_sqlite_index(repo, args.max, db_path)

        # Q1: Single-file log (`git log --first-parent -n max -- <file>`)
        t0 = time.perf_counter()
        git_log_out = run_git(
            repo,
            ["log", "--first-parent", "-n", str(args.max), "--oneline", "--", args.file],
        )
        git_q1_ms = (time.perf_counter() - t0) * 1e3
        git_hits = len([l for l in git_log_out.splitlines() if l.strip()])

        # Q2: Apples-to-apples pre-edit context (exact same IDF-weighted Jaccard in SQLite vs dnads MCP)
        runs = 5
        t0 = time.perf_counter()
        for _ in range(runs):
            sqlite_file_context_idf(conn, args.file, top_k=8)
        sq_q2_ms = (time.perf_counter() - t0) * 1e3 / runs

        t0 = time.perf_counter()
        for _ in range(runs):
            ctx_r = client.call_tool("dnads_repo_context", {"files": [args.file], "top_k": 8})
        mcp_q2_rtt_ms = (time.perf_counter() - t0) * 1e3 / runs
        mcp_q2_srv_ms = ctx_r["query_ms"]

        # Q3a: Fair file-presence diff (`git diff --name-status --diff-filter=AD` - same scope as BitDeltaSet!)
        oldest = stats["oldest_commit"]
        head = stats["head_commit"]
        t0 = time.perf_counter()
        _ = run_git(repo, ["diff", "--name-status", "--diff-filter=AD", oldest, head])
        git_q3_ad_ms = (time.perf_counter() - t0) * 1e3

        # Q3b: Raw `git ls-tree` x2 set comparison
        t0 = time.perf_counter()
        s_old = set(run_git(repo, ["ls-tree", "-r", "--name-only", oldest]).splitlines())
        s_new = set(run_git(repo, ["ls-tree", "-r", "--name-only", head]).splitlines())
        _ = len(s_old ^ s_new), len(s_old & s_new)
        git_q3_lstree_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        for _ in range(runs):
            cmp_r = client.call_tool("dnads_repo_compare", {"rev_a": oldest, "rev_b": head, "max_diff_files": 10})
        mcp_q3_rtt_ms = (time.perf_counter() - t0) * 1e3 / runs
        mcp_q3_srv_ms = cmp_r["query_us"] / 1000.0

        # Q4: Full-history structural tree drift (all N transitions)
        t0 = time.perf_counter()
        drift_r = client.call_tool("dnads_repo_drift", {"top_k": 10})
        mcp_q4_rtt_ms = (time.perf_counter() - t0) * 1e3
        mcp_q4_srv_ms = drift_r["query_ms"]

        print(
            f"[3] Apples-to-Apples Head-to-Head Benchmark "
            f"({stats['commits_indexed']:,} commits; SQLite+IDF={sq_kib:.1f} KiB built in {sq_build_ms:.1f} ms):"
        )
        print(f"    {'Query':<48} {'git CLI':>10} {'SQLite+IDF':>11} {'dnads MCP':>20}")
        print("    " + "-" * 93)
        print(
            f"    {'Q1: Single-file commit list (' + str(git_hits) + ' hits)':<48} "
            f"{git_q1_ms:>8.2f}ms {'(in Q2)':>11} {'(in Q2)':>20}"
        )
        print(
            f"    {'Q2: Pre-edit context (IDF bugs + Jaccard co-chg)':<48} "
            f"{'N/A':>10} {sq_q2_ms:>9.2f}ms {f'{mcp_q2_srv_ms:.3f}ms ({mcp_q2_rtt_ms:.2f}ms rtt)':>20}"
        )
        print(
            f"    {'Q3a: File-set presence diff (diff --diff-filter=AD)':<48} "
            f"{git_q3_ad_ms:>8.2f}ms {'N/A':>11} {f'{mcp_q3_srv_ms:.3f}ms ({mcp_q3_rtt_ms:.2f}ms rtt)':>20}"
        )
        print(
            f"    {'Q3b: File-set Jaccard+Hamming (2x git ls-tree)':<48} "
            f"{git_q3_lstree_ms:>8.2f}ms {'N/A':>11} {f'{mcp_q3_srv_ms:.3f}ms ({mcp_q3_rtt_ms:.2f}ms rtt)':>20}"
        )
        print(
            f"    {'Q4: Full-history structural tree drift (top-10)':<48} "
            f"{'N/A':>10} {'N/A':>11} {f'{mcp_q4_srv_ms:.3f}ms ({mcp_q4_rtt_ms:.2f}ms rtt)':>20}"
        )
        conn.close()
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)
        client.close()


if __name__ == "__main__":
    main()
