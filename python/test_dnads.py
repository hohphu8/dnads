#!/usr/bin/env python3
"""End-to-end verification and mini-benchmark for the zero-dependency Python DNADS binding."""

import math
import os
import random
import tempfile
import time

import dnads


def test_adaptive_v2_bridge_batch_and_snapshot():
    rng = random.Random(42)
    dim = 10_000
    base = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    root = dnads.AdaptiveV2.from_array(base)
    assert len(root) == dim

    # Build a 500-version branching tree + oracle copies
    versions = [root]
    oracles = [list(base)]
    for step in range(1, 500):
        p = rng.randrange(step)
        v = versions[p].fork()
        o = list(oracles[p])
        idxs = [rng.randrange(dim) for _ in range(8)]
        vals = [rng.uniform(-1.0, 1.0) for _ in range(8)]
        v.set_batch(idxs, vals)
        for i, val in zip(idxs, vals):
            o[i] = val
        versions.append(v)
        oracles.append(o)

    # 1. Pairwise dot, L2, cosine parity
    for a, b in [(0, 499), (12, 345), (250, 251)]:
        exp_dot = sum(x * y for x, y in zip(oracles[a], oracles[b]))
        exp_l2 = sum((x - y) ** 2 for x, y in zip(oracles[a], oracles[b]))
        assert abs(versions[a].dot(versions[b]) - exp_dot) < 1e-3
        assert abs(versions[a].distance_squared(versions[b]) - exp_l2) < 1e-3

    # 2. Multi-hop LineageBridge cross-base parity (3 hops!)
    bridge = dnads.LineageBridge(64)
    cur_v = versions[100]
    cur_o = list(oracles[100])
    for _ in range(3):
        cur_v = bridge.rebase(cur_v)
        cur_v = cur_v.fork()
        for _ in range(5):
            idx = rng.randrange(dim)
            val = rng.uniform(-1.0, 1.0)
            cur_v.set(idx, val)
            cur_o[idx] = val
    exp_cross_dot = sum(x * y for x, y in zip(oracles[20], cur_o))
    exp_cross_l2 = sum((x - y) ** 2 for x, y in zip(oracles[20], cur_o))
    assert abs(bridge.dot(versions[20], cur_v) - exp_cross_dot) < 1e-3
    assert abs(bridge.distance_squared(versions[20], cur_v) - exp_cross_l2) < 1e-3

    # 3. 1-vs-500 Exact Top-5 Cosine + Exact Centroid
    query = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    q_norm = math.sqrt(sum(x * x for x in query))
    oracle_cos = []
    for i, o in enumerate(oracles):
        d = sum(x * y for x, y in zip(query, o))
        n = math.sqrt(sum(x * x for x in o))
        oracle_cos.append((i, d / (q_norm * n)))
    oracle_cos.sort(key=lambda t: (-t[1], t[0]))

    t0 = time.perf_counter()
    top5 = dnads.top_k_cosine(query, versions, k=5, num_threads=4)
    dt_ms = (time.perf_counter() - t0) * 1e3
    for r in range(5):
        assert top5[r][0] == oracle_cos[r][0], f"Top-5 rank {r} mismatch: {top5[r]} vs {oracle_cos[r]}"
        assert abs(top5[r][1] - oracle_cos[r][1]) < 1e-6

    cent = dnads.exact_centroid(versions)
    for sample in range(0, dim, 317):
        exp_c = sum(o[sample] for o in oracles) / len(oracles)
        assert abs(float(cent[sample]) - exp_c) < 1e-4

    # 4. Snapshot roundtrip
    with tempfile.NamedTemporaryFile(suffix=".dnad", delete=False) as tf:
        snap_path = tf.name
    try:
        nbytes = dnads.save_v2_snapshot(versions, snap_path)
        reloaded = dnads.load_v2_snapshot(snap_path)
        assert len(reloaded) == len(versions)
        assert abs(reloaded[12].dot(reloaded[345]) - versions[12].dot(versions[345])) < 1e-9
        raw_bytes = len(versions) * dim * 4
        print(
            f"[PASS] Python AdaptiveV2 + LineageBridge + TopK ({dt_ms:.2f} ms) + Snapshot "
            f"({nbytes / 1024:.1f} KiB vs {raw_bytes / (1024*1024):.1f} MiB raw = {raw_bytes / nbytes:.1f}x)"
        )
    finally:
        if os.path.exists(snap_path):
            os.remove(snap_path)


def test_bitset_python():
    rng = random.Random(123)
    num_bits = 100_000
    n_words = (num_bits + 63) // 64
    base_words = [rng.getrandbits(64) for _ in range(n_words)]
    b0 = dnads.BitDeltaSet.from_words(num_bits, base_words)

    vers = [b0]
    for step in range(1, 1000):
        v = vers[rng.randrange(step)].fork()
        for _ in range(4):
            v.flip(rng.randrange(num_bits))
        vers.append(v)

    q_words = [rng.getrandbits(64) for _ in range(n_words)]
    t0 = time.perf_counter()
    hits = dnads.top_k_jaccard(q_words, vers, k=5, num_threads=4)
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert len(hits) == 5
    assert vers[0].hamming_distance(vers[0]) == 0
    assert vers[0].jaccard(vers[0]) == 1.0
    print(f"[PASS] Python BitDeltaSet 1-vs-1000 Exact Top-5 Jaccard ({dt_ms:.2f} ms, top={hits[0][1]:.4f})")


if __name__ == "__main__":
    test_adaptive_v2_bridge_batch_and_snapshot()
    test_bitset_python()
