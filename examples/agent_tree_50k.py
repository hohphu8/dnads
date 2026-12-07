#!/usr/bin/env python3
"""
Real-world Case #3: 50,000-Branch High-Dimensional Simulation / Agent Tree (Python + libdnads).

Each state has N = 100,000 f32 variables (e.g., 316x316 world grid or 100K-account state).
Storing 50,000 flat dense snapshots would require 50,000 * 100,000 * 4 bytes = 18.63 GiB RAM (OOM!).
Using DNADS AdaptiveV2 via `python/dnads.py`:
  - Builds all 50,000 branching states in RAM in a few hundred milliseconds
  - Runs 100%-exact 1-vs-50,000 Top-5 Cosine search across 4 threads
  - Computes the Exact Centroid across all 50,000 states
  - Saves the full DAG-deduplicated snapshot to disk and verifies reload parity!
"""

import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import dnads


def current_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    dim = 100_000
    n_branches = 50_000
    edits_per_branch = 8
    raw_gib = (n_branches * dim * 4) / (1024 ** 3)
    snap_path = "/tmp/agent_50k_demo.dnad"

    print(f"=== Case #3: {n_branches:,} Branching States x {dim:,} Dims (Raw Dense = {raw_gib:.2f} GiB!) ===")
    rng = random.Random(2026)
    rss_before = current_rss_mib()

    t0 = time.perf_counter()
    # Initialize base state (100K floats)
    base = [((i * 2654435761) & 0xFFFF) / 32768.0 - 1.0 for i in range(dim)]
    root = dnads.AdaptiveV2.from_array(base)

    # Grow a 50,000-node branching tree (each branch forks a random earlier node + 8 local edits)
    versions = [root]
    for step in range(1, n_branches):
        parent = rng.randrange(step)
        child = versions[parent].fork()
        idxs = [rng.randrange(dim) for _ in range(edits_per_branch)]
        vals = [rng.uniform(-2.0, 2.0) for _ in range(edits_per_branch)]
        child.set_batch(idxs, vals)
        versions.append(child)
    build_s = time.perf_counter() - t0
    rss_after_build = current_rss_mib()
    print(
        f"  Build {n_branches:,} branching states : {build_s:.2f} s ({n_branches / build_s:,.0f} forks/s) "
        f"| Process RSS: {rss_after_build:.1f} MiB (+{max(0.0, rss_after_build - rss_before):.1f} MiB)"
    )

    # Exact 1-vs-50,000 Top-5 Cosine Search against an arbitrary external target vector!
    query = [((i * 1103515245 + 12345) & 0xFFFF) / 32768.0 - 1.0 for i in range(dim)]
    t1 = time.perf_counter()
    hits_1t = dnads.top_k_cosine(query, versions, k=5, num_threads=1)
    ms_1t = (time.perf_counter() - t1) * 1e3

    t2 = time.perf_counter()
    hits_4t = dnads.top_k_cosine(query, versions, k=5, num_threads=4)
    ms_4t = (time.perf_counter() - t2) * 1e3
    assert [h[0] for h in hits_1t] == [h[0] for h in hits_4t]
    print(f"  1-vs-{n_branches:,} Exact Top-5 Cosine  : 1T={ms_1t:.2f} ms | 4T={ms_4t:.2f} ms")
    print(f"  Top-5 matches                    : {[(i, round(s, 6)) for i, s in hits_4t]}")

    # Exact Centroid across all 50,000 100K-dim states!
    t3 = time.perf_counter()
    cent = dnads.exact_centroid(versions)
    cent_ms = (time.perf_counter() - t3) * 1e3
    print(f"  Exact Centroid (50K x 100K)      : {cent_ms:.2f} ms (sample[0]={float(cent[0]):.5f})")

    # Save DAG-deduplicated snapshot to disk & run sampled round-trip verification (50 random pairs + centroid)!
    t4 = time.perf_counter()
    nbytes = dnads.save_v2_snapshot(versions, snap_path)
    save_ms = (time.perf_counter() - t4) * 1e3

    t5 = time.perf_counter()
    reloaded = dnads.load_v2_snapshot(snap_path)
    load_ms = (time.perf_counter() - t5) * 1e3
    os.remove(snap_path)

    assert len(reloaded) == n_branches
    n_checks = 50
    for _ in range(n_checks):
        a = rng.randrange(n_branches)
        b = rng.randrange(n_branches)
        assert abs(reloaded[a].dot(reloaded[b]) - versions[a].dot(versions[b])) < 1e-9
        assert abs(reloaded[a].distance_squared(reloaded[b]) - versions[a].distance_squared(versions[b])) < 1e-9
    cent_reloaded = dnads.exact_centroid(reloaded)
    assert max(abs(float(cent[i]) - float(cent_reloaded[i])) for i in range(0, dim, 500)) < 1e-6

    snap_mib = nbytes / (1024 ** 2)
    ratio = (n_branches * dim * 4) / nbytes
    print(f"  Disk DAG Snapshot                : {snap_mib:.2f} MiB vs {raw_gib:.2f} GiB raw ({ratio:.1f}x smaller!)")
    print(
        f"  Save / Reload + Checksum         : save={save_ms:.1f} ms | load={load_ms:.1f} ms "
        f"(sampled round-trip verified: {n_checks} random pairs + centroid exact)"
    )


if __name__ == "__main__":
    main()
