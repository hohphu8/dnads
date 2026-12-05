#!/usr/bin/env python3
"""
Extract REAL Git repository evolution datasets from data/redis.git:
  1. data/redis_tokens.dat — Real C identifier/token frequency vectors across real commits
     (following the actual parent commit DAG in topological order, diffing ONLY modified .c/.h blobs!).
  2. data/redis_files.dat  — Real binary file-set evolution across all commits in data/redis.git.

Outputs exact natural dataset statistics (vocab dim N, NNZ, natural delta distribution,
merge count, lineage depth, cumulative drift) without manufacturing sparsity.
"""
import os
import re
import subprocess
import sys
from collections import Counter

REPO = "/home/hohphu/data-structure-research/data/redis.git"
OUT_TOKENS = "/home/hohphu/data-structure-research/data/redis_tokens.dat"
OUT_FILES = "/home/hohphu/data-structure-research/data/redis_files.dat"
TOKEN_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]{1,}")

def git(*args):
    return subprocess.check_output(["git", f"--git-dir={REPO}", *args])

def extract_git_commits(max_commits=600):
    # Topological reverse order so every parent appears before its children!
    raw = git("rev-list", "--topo-order", "--reverse", "--parents", "HEAD").decode()
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    # Take the latest `max_commits` contiguous commits from the tail (so parents stay inside window)
    if len(lines) > max_commits:
        lines = lines[-max_commits:]
    commits = []
    idx_map = {}
    for line in lines:
        parts = line.split()
        sha = parts[0]
        parents = parts[1:]
        p_idx = [idx_map[p] for p in parents if p in idx_map]
        idx_map[sha] = len(commits)
        commits.append((sha, p_idx))
    return commits

def tokenize_blob(blob_sha, cache):
    if blob_sha in cache:
        return cache[blob_sha]
    if blob_sha == "0" * 40:
        c = Counter()
        cache[blob_sha] = c
        return c
    try:
        data = git("cat-file", "blob", blob_sha)
        c = Counter(TOKEN_RE.findall(data))
    except Exception:
        c = Counter()
    cache[blob_sha] = c
    return c

def build_token_dataset(max_commits=500):
    commits = extract_git_commits(max_commits)
    print(f"[CK6-A1] Extracting real C token evolution across {len(commits)} Redis commits...")

    # Get initial tree blobs for commit 0 (only src/*.c and src/*.h — real C codebase!)
    sha0 = commits[0][0]
    tree0_raw = git("ls-tree", "-r", sha0, "--", "src").decode()
    blob_cache = {}
    base_counts = Counter()
    c_files_0 = 0
    for line in tree0_raw.splitlines():
        meta, path = line.split("\t", 1)
        if not (path.endswith(".c") or path.endswith(".h")):
            continue
        blob_sha = meta.split()[2]
        base_counts.update(tokenize_blob(blob_sha, blob_cache))
        c_files_0 += 1

    # Maintain per-commit full counts lazily via diff-tree against first parent!
    vocab = {tok: i for i, tok in enumerate(sorted(base_counts.keys()))}
    commit_counts = [dict(base_counts)]
    deltas_per_commit = [] # list of (parent_idx, [(tok_id, new_val), ...])
    merges = 0

    for cid in range(1, len(commits)):
        sha, parents = commits[cid]
        if len(parents) > 1:
            merges += 1
        p_idx = parents[0] if parents else 0
        p_sha = commits[p_idx][0]

        # Exact git diff-tree --raw between parent and child on src/
        diff_raw = git("diff-tree", "-r", "--no-commit-id", "--raw", p_sha, sha, "--", "src").decode()
        cur = dict(commit_counts[p_idx])
        changed_toks = set()

        for line in diff_raw.splitlines():
            if not line.startswith(":"):
                continue
            meta, path = line.split("\t", 1)
            if not (path.endswith(".c") or path.endswith(".h")):
                continue
            parts = meta.split()
            old_sha, new_sha = parts[2], parts[3]
            if old_sha == new_sha:
                continue
            old_c = tokenize_blob(old_sha, blob_cache)
            new_c = tokenize_blob(new_sha, blob_cache)
            all_k = set(old_c.keys()) | set(new_c.keys())
            for tok in all_k:
                diff = new_c.get(tok, 0) - old_c.get(tok, 0)
                if diff != 0:
                    nv = cur.get(tok, 0) + diff
                    if nv <= 0:
                        cur.pop(tok, None)
                    else:
                        cur[tok] = nv
                    if tok not in vocab:
                        vocab[tok] = len(vocab)
                    changed_toks.add(tok)

        commit_counts.append(cur)
        edits = []
        for tok in sorted(changed_toks, key=lambda t: vocab[t]):
            edits.append((vocab[tok], float(cur.get(tok, 0))))
        deltas_per_commit.append((p_idx, edits))

    dim = len(vocab)
    delta_lens = sorted(len(e) for _, e in deltas_per_commit)
    nonzero_deltas = [x for x in delta_lens if x > 0]
    nnz0 = len(base_counts)
    nnz_last = len(commit_counts[-1])
    # Total drift between commit 0 and last commit
    c0, cl = commit_counts[0], commit_counts[-1]
    total_drift = sum(1 for k in (set(c0.keys()) | set(cl.keys())) if c0.get(k, 0) != cl.get(k, 0))

    print(f"  C/H files at root commit : {c_files_0}")
    print(f"  Natural vocabulary dim N : {dim}")
    print(f"  Root NNZ / Final NNZ     : {nnz0} ({100*nnz0/dim:.1f}%) / {nnz_last} ({100*nnz_last/dim:.1f}%)")
    print(f"  Merges in window         : {merges}")
    print(f"  Commits touching src/    : {len(nonzero_deltas)} / {len(deltas_per_commit)}")
    print(f"  Delta len (all commits)  : median={delta_lens[len(delta_lens)//2]}, p90={delta_lens[int(len(delta_lens)*0.9)]}, p99={delta_lens[int(len(delta_lens)*0.99)]}, max={delta_lens[-1]}")
    if nonzero_deltas:
        print(f"  Delta len (src-changing) : median={nonzero_deltas[len(nonzero_deltas)//2]}, p90={nonzero_deltas[int(len(nonzero_deltas)*0.9)]}, max={nonzero_deltas[-1]}")
    print(f"  Cumulative drift c0->end : {total_drift} / {dim} ({100*total_drift/dim:.1f}%)")

    # Write clean compact text format:
    # Line 1: dim num_commits
    # Line 2: base_nnz followed by `idx:val` pairs
    # Lines 3..: parent_idx num_edits `idx:val` ...
    with open(OUT_TOKENS, "w") as f:
        f.write(f"{dim} {len(commits)}\n")
        base_items = sorted((vocab[t], float(v)) for t, v in base_counts.items())
        f.write(str(len(base_items)) + " " + " ".join(f"{i}:{v:.0f}" for i, v in base_items) + "\n")
        for p_idx, edits in deltas_per_commit:
            f.write(f"{p_idx} {len(edits)}")
            if edits:
                f.write(" " + " ".join(f"{i}:{v:.0f}" for i, v in edits))
            f.write("\n")
    print(f"  Saved to {OUT_TOKENS} ({os.path.getsize(OUT_TOKENS)/1024:.1f} KiB)\n")

def build_file_dataset(max_commits=2000):
    commits = extract_git_commits(max_commits)
    print(f"[CK6-A2] Extracting real binary file-set evolution across {len(commits)} Redis commits...")
    sha0 = commits[0][0]
    files0 = set(git("ls-tree", "-r", "--name-only", sha0).decode().splitlines())
    vocab = {p: i for i, p in enumerate(sorted(files0))}
    commit_files = [set(files0)]
    deltas = []

    for cid in range(1, len(commits)):
        sha, parents = commits[cid]
        p_idx = parents[0] if parents else 0
        p_sha = commits[p_idx][0]
        diff_raw = git("diff-tree", "-r", "--no-commit-id", "--name-status", p_sha, sha).decode()
        cur = set(commit_files[p_idx])
        changed = []
        for line in diff_raw.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            status = parts[0]
            if status.startswith("A"):
                p = parts[1]
                if p not in cur:
                    cur.add(p)
                    if p not in vocab: vocab[p] = len(vocab)
                    changed.append((vocab[p], 1.0))
            elif status.startswith("D"):
                p = parts[1]
                if p in cur:
                    cur.remove(p)
                    if p not in vocab: vocab[p] = len(vocab)
                    changed.append((vocab[p], 0.0))
            elif status.startswith("R") and len(parts) >= 3:
                old_p, new_p = parts[1], parts[2]
                if old_p in cur:
                    cur.remove(old_p)
                    if old_p not in vocab: vocab[old_p] = len(vocab)
                    changed.append((vocab[old_p], 0.0))
                if new_p not in cur:
                    cur.add(new_p)
                    if new_p not in vocab: vocab[new_p] = len(vocab)
                    changed.append((vocab[new_p], 1.0))
        commit_files.append(cur)
        deltas.append((p_idx, changed))

    dim = len(vocab)
    dl = sorted(len(e) for _, e in deltas)
    nz = [x for x in dl if x > 0]
    drift = len(commit_files[0] ^ commit_files[-1])
    print(f"  Unique file paths dim N  : {dim}")
    print(f"  Root files / Final files : {len(commit_files[0])} / {len(commit_files[-1])}")
    print(f"  Commits adding/del files : {len(nz)} / {len(deltas)}")
    print(f"  File delta len (nonzero) : median={nz[len(nz)//2] if nz else 0}, max={dl[-1]}")
    print(f"  Cumulative file symdiff  : {drift} / {dim} ({100*drift/dim:.1f}%)")

    with open(OUT_FILES, "w") as f:
        f.write(f"{dim} {len(commits)}\n")
        base_items = sorted(vocab[p] for p in files0)
        f.write(str(len(base_items)) + " " + " ".join(f"{i}:1" for i in base_items) + "\n")
        for p_idx, edits in deltas:
            f.write(f"{p_idx} {len(edits)}")
            if edits:
                f.write(" " + " ".join(f"{i}:{v:.0f}" for i, v in edits))
            f.write("\n")
    print(f"  Saved to {OUT_FILES} ({os.path.getsize(OUT_FILES)/1024:.1f} KiB)\n")

if __name__ == "__main__":
    build_token_dataset(500)
    build_file_dataset(2000)
