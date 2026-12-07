#!/usr/bin/env python3
"""
Real-world Case #4: 1,000,000-User Versioned Audience / Permission Bitset Engine (Python + libdnads).

Models 50,000 **versioned / derived** audience segments (e.g., daily audience snapshots and campaign
A/B forks, each flipping 4 users from a parent segment) over 1,000,000 users (~50% active = 500K ones).
Note: this is a versioned-lineage workload, not 50,000 independent arbitrary sets.
Raw dense bitsets would require 50,000 * 125 KB = 5.82 GiB RAM.
Using DNADS BitDeltaSet via `python/dnads.py`:
  - Builds 50,000 1M-user versioned segments in RAM in milliseconds (with Process RSS reported)
  - Computes exact pairwise user overlap (intersection, Hamming, Jaccard) with 0 error
  - Runs 100%-exact 1-vs-50,000 Top-5 Jaccard search across 4 threads!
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
    num_users = 1_000_000
    n_segments = 50_000
    flips_per_seg = 4
    n_words = (num_users + 63) // 64
    raw_gib = (n_segments * (num_users // 8)) / (1024 ** 3)

    print(
        f"=== Case #4: {n_segments:,} Versioned Audience Segments x {num_users:,} Users "
        f"(Raw Dense = {raw_gib:.2f} GiB) ==="
    )
    rng = random.Random(42)
    rss_before = current_rss_mib()

    t0 = time.perf_counter()
    # Deterministic ~50% active base population
    base_words = [((i * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)) for i in range(n_words)]
    root = dnads.BitDeltaSet.from_words(num_users, base_words)

    segments = [root]
    for step in range(1, n_segments):
        parent = rng.randrange(step)
        seg = segments[parent].fork()
        for _ in range(flips_per_seg):
            seg.flip(rng.randrange(num_users))
        segments.append(seg)
    build_s = time.perf_counter() - t0
    rss_after = current_rss_mib()
    print(
        f"  Build {n_segments:,} 1M-user segments : {build_s:.2f} s ({n_segments / build_s:,.0f} forks/s) "
        f"| Process RSS: {rss_after:.1f} MiB (+{max(0.0, rss_after - rss_before):.1f} MiB)"
    )

    # Exact pairwise overlap benchmark (200 random pairs) + algebraic identity check
    pairs = [(rng.randrange(n_segments), rng.randrange(n_segments)) for _ in range(200)]
    t1 = time.perf_counter()
    sample_inter = 0
    for a, b in pairs:
        sample_inter += segments[a].intersection_count(segments[b])
    avg_us = (time.perf_counter() - t1) * 1e6 / len(pairs)

    for a, b in pairs[:20]:
        ca, cb = segments[a].count_ones(), segments[b].count_ones()
        inter = segments[a].intersection_count(segments[b])
        ham = segments[a].hamming_distance(segments[b])
        assert ca + cb - 2 * inter == ham
        expected_j = inter / (ca + cb - inter)
        assert abs(segments[a].jaccard(segments[b]) - expected_j) < 1e-12

    a0, b0 = pairs[0]
    print(
        f"  Exact Pairwise Overlap (200 avg) : {avg_us:.2f} us/pair "
        f"(sample seg[{a0}] vs seg[{b0}]: overlap={segments[a0].intersection_count(segments[b0]):,}, "
        f"symdiff={segments[a0].hamming_distance(segments[b0])}, jaccard={segments[a0].jaccard(segments[b0]):.6f})"
    )

    # 1-vs-50,000 Exact Top-5 Jaccard Search against a new campaign target audience!
    q_words = [((i * 2862933555777941757 + 3037000493) & ((1 << 64) - 1)) for i in range(n_words)]
    t2 = time.perf_counter()
    hits_1t = dnads.top_k_jaccard(q_words, segments, k=5, num_threads=1)
    ms_1t = (time.perf_counter() - t2) * 1e3

    t3 = time.perf_counter()
    hits_4t = dnads.top_k_jaccard(q_words, segments, k=5, num_threads=4)
    ms_4t = (time.perf_counter() - t3) * 1e3
    assert [h[0] for h in hits_1t] == [h[0] for h in hits_4t]
    print(f"  1-vs-{n_segments:,} Exact Top-5 Jaccard : 1T={ms_1t:.2f} ms | 4T={ms_4t:.2f} ms")
    print(f"  Top-5 closest segments           : {[(i, round(s, 6)) for i, s in hits_4t]}")


if __name__ == "__main__":
    main()
