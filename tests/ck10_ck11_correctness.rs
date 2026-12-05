use std::io::Cursor;

use dnads::{
    AdaptiveV2, AdaptiveV2Config, AlgebraVec, BitBatchEngine, BitDeltaConfig, BitDeltaSet,
    DeltaWalWriter, DenseBitset, DenseVec, RoaringCowBitmap, load_adaptive_v2_snapshot,
    load_bitset_snapshot, replay_delta_wal, replay_delta_wal_recover, save_adaptive_v2_snapshot,
    save_bitset_snapshot,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x; x
    }
    fn next_usize(&mut self, b: usize) -> usize { (self.next_u64() as usize) % b }
    fn next_f32(&mut self) -> f32 { ((self.next_u64() & 0xFFFF) as f32 / 32768.0) - 1.0 }
}

#[test]
fn ck10_bitset_all_states_exact_vs_dense_and_roaring() {
    let mut rng = Rng::new(0xC10_BEEF_0001);
    // Non-power-of-two bit count spanning 37 chunks (4096 bits) and 3 Roaring containers (65536 bits)
    let num_bits = 150_000usize;
    let base_words: Vec<u64> = (0..num_bits.div_ceil(64)).map(|_| rng.next_u64()).collect();

    // Aggressive thresholds to exercise EVERY BitDeltaSet transition!
    let cfg = BitDeltaConfig {
        sparse_to_dense: 16,
        dense_to_sparse: 8,
        overlay_threshold: 8,
    };

    let mut d_vers = vec![DenseBitset::from_words(num_bits, &base_words)];
    let mut r_vers = vec![RoaringCowBitmap::from_words(num_bits, &base_words)];
    let mut b_vers = vec![BitDeltaSet::from_words_with_config(num_bits, &base_words, cfg)];

    for step in 1..=60 {
        let parent = if step <= 25 { step - 1 } else { rng.next_usize(d_vers.len()) };
        let mut dv = d_vers[parent].fork();
        let mut rv = r_vers[parent].fork();
        let mut bv = b_vers[parent].fork();

        let flips = if step <= 18 { 25 } else { 5 };
        for _ in 0..flips {
            // Focus early flips into chunk 0 & chunk 36 (partial last chunk!) to hit DenseOverlay + re-materialization
            let idx = if step <= 15 {
                if rng.next_u64() & 3 == 0 {
                    147_456 + rng.next_usize(num_bits - 147_456)
                } else {
                    rng.next_usize(2048)
                }
            } else {
                rng.next_usize(num_bits)
            };
            dv.flip(idx);
            rv.flip(idx);
            bv.flip(idx);
        }

        // Also test hysteresis demotion on step 20 by reverting chunk 0 bits back to base!
        if step == 20 {
            for idx in 0..2048 {
                let base_b = d_vers[0].get(idx);
                dv.set(idx, base_b);
                rv.set(idx, base_b);
                bv.set(idx, base_b);
            }
        }

        assert_eq!(bv.count_ones(), dv.count_ones(), "popcount mismatch step {step}");
        assert_eq!(rv.count_ones(), dv.count_ones(), "roaring popcount mismatch step {step}");
        assert_eq!(bv.to_words(), dv.words(), "to_words mismatch step {step}");

        d_vers.push(dv);
        r_vers.push(rv);
        b_vers.push(bv);
    }

    // Verify ALL 61 x 61 pairs have ZERO integer discrepancy!
    for i in 0..b_vers.len() {
        for j in i..b_vers.len() {
            let exp_ham = d_vers[i].hamming_distance(&d_vers[j]);
            let exp_int = d_vers[i].intersection_count(&d_vers[j]);
            let exp_jac = d_vers[i].jaccard(&d_vers[j]);

            assert_eq!(b_vers[i].hamming_distance(&b_vers[j]), exp_ham, "bit hamming ({i},{j})");
            assert_eq!(b_vers[i].intersection_count(&b_vers[j]), exp_int, "bit inter ({i},{j})");
            assert!((b_vers[i].jaccard(&b_vers[j]) - exp_jac).abs() < 1e-15, "bit jaccard ({i},{j})");

            assert_eq!(r_vers[i].hamming_distance(&r_vers[j]), exp_ham, "roaring hamming ({i},{j})");
            assert_eq!(r_vers[i].intersection_count(&r_vers[j]), exp_int, "roaring inter ({i},{j})");
        }
    }

    // Also test cross-base BitDeltaSet operations
    let base2_words: Vec<u64> = (0..num_bits.div_ceil(64)).map(|_| rng.next_u64()).collect();
    let d2 = DenseBitset::from_words(num_bits, &base2_words);
    let b2 = BitDeltaSet::from_words_with_config(num_bits, &base2_words, cfg);
    assert_eq!(b_vers[15].hamming_distance(&b2), d_vers[15].hamming_distance(&d2));
    assert_eq!(b_vers[15].intersection_count(&b2), d_vers[15].intersection_count(&d2));
}

#[test]
fn ck10_bit_batch_engine_exact_top_k_jaccard() {
    let mut rng = Rng::new(0xC10B_2026_9999);
    let num_bits = 65_536usize;
    let base1: Vec<u64> = (0..num_bits / 64).map(|_| rng.next_u64()).collect();
    let base2: Vec<u64> = (0..num_bits / 64).map(|_| rng.next_u64()).collect();
    let cfg = BitDeltaConfig {
        sparse_to_dense: 16,
        dense_to_sparse: 8,
        overlay_threshold: 8,
    };

    let mut d_vers = vec![DenseBitset::from_words(num_bits, &base1)];
    let mut b_vers = vec![BitDeltaSet::from_words_with_config(num_bits, &base1, cfg)];
    for step in 1..150 {
        let p = if step <= 12 { step - 1 } else { rng.next_usize(d_vers.len()) };
        let mut dv = d_vers[p].fork();
        let mut bv = b_vers[p].fork();
        let nf = if step <= 12 { 30 } else { 8 };
        for _ in 0..nf {
            let idx = if step <= 12 { rng.next_usize(2048) } else { rng.next_usize(num_bits) };
            dv.flip(idx);
            bv.flip(idx);
        }
        d_vers.push(dv);
        b_vers.push(bv);
    }
    // Add 30 versions on a second base
    let b2_start = d_vers.len();
    d_vers.push(DenseBitset::from_words(num_bits, &base2));
    b_vers.push(BitDeltaSet::from_words_with_config(num_bits, &base2, cfg));
    for _ in 1..30 {
        let p = b2_start + rng.next_usize(d_vers.len() - b2_start);
        let mut dv = d_vers[p].fork();
        let mut bv = b_vers[p].fork();
        for _ in 0..10 {
            let idx = rng.next_usize(num_bits);
            dv.flip(idx);
            bv.flip(idx);
        }
        d_vers.push(dv);
        b_vers.push(bv);
    }

    let q_words: Vec<u64> = (0..num_bits / 64).map(|_| rng.next_u64()).collect();
    let q_dense = DenseBitset::from_words(num_bits, &q_words);
    let b_refs: Vec<&BitDeltaSet> = b_vers.iter().collect();

    let inters = BitBatchEngine::score_all_intersection(&q_words, &b_refs);
    for (i, dv) in d_vers.iter().enumerate() {
        assert_eq!(inters[i], q_dense.intersection_count(dv), "batch inter mismatch [{i}]");
    }

    let mut oracle: Vec<(usize, f64)> = d_vers
        .iter()
        .enumerate()
        .map(|(i, dv)| (i, q_dense.jaccard(dv)))
        .collect();
    oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let top1 = BitBatchEngine::top_k_jaccard(&q_words, &b_refs, 10, 1);
    let top4 = BitBatchEngine::top_k_jaccard(&q_words, &b_refs, 10, 4);
    for r in 0..10 {
        assert_eq!(top1[r].index, oracle[r].0, "1T top10 rank {r} mismatch");
        assert_eq!(top4[r].index, oracle[r].0, "4T top10 rank {r} mismatch");
        assert!((top1[r].score - oracle[r].1).abs() < 1e-15);
    }
}

#[test]
fn ck11_adaptive_v2_snapshot_roundtrip_corruption_and_wal() {
    let mut rng = Rng::new(0xC11A_2026_1234);
    let dim = 10_000usize;
    let base1: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 10.0).collect();
    let base2: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 10.0).collect();
    let cfg = AdaptiveV2Config {
        chunk_size: 4096,
        split_threshold: 16,
        sub_dense_threshold: 10,
        merge_threshold: 8,
        coalesce_dense_subs: 2,
        overlay_threshold: 10,
    };

    let mut d_vers = vec![DenseVec::from_slice(&base1)];
    let mut v_vers = vec![AdaptiveV2::from_slice_with_config(&base1, cfg)];
    for step in 1..50 {
        let p = if step <= 18 { step - 1 } else { rng.next_usize(d_vers.len()) };
        let mut dv = d_vers[p].fork();
        let mut vv = v_vers[p].fork();
        let ne = if step <= 15 { 60 } else { 6 };
        for _ in 0..ne {
            let idx = if step <= 15 { rng.next_usize(1500) } else { rng.next_usize(dim) };
            let val = rng.next_f32() * 10.0;
            dv.set(idx, val);
            vv.set(idx, val);
        }
        d_vers.push(dv);
        v_vers.push(vv);
    }
    // Add 10 versions on base2
    let b2_start = d_vers.len();
    d_vers.push(DenseVec::from_slice(&base2));
    v_vers.push(AdaptiveV2::from_slice_with_config(&base2, cfg));
    for _ in 1..10 {
        let p = b2_start + rng.next_usize(d_vers.len() - b2_start);
        let mut dv = d_vers[p].fork();
        let mut vv = v_vers[p].fork();
        for _ in 0..8 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32() * 10.0;
            dv.set(idx, val);
            vv.set(idx, val);
        }
        d_vers.push(dv);
        v_vers.push(vv);
    }

    let refs: Vec<&AdaptiveV2> = v_vers.iter().collect();
    let mut buf = Vec::new();
    let stats = save_adaptive_v2_snapshot(&refs, &mut buf).expect("save v2 snapshot");
    assert_eq!(stats.num_versions, 60);
    assert_eq!(stats.unique_bases, 2);
    assert!(stats.unique_local_dense > 0);
    assert!(stats.bytes_written as usize == buf.len());

    // Reload and verify exact parity + preserved same-base identity!
    let mut loaded = load_adaptive_v2_snapshot(Cursor::new(&buf)).expect("load v2 snapshot");
    assert_eq!(loaded.len(), 60);
    assert_eq!(loaded[0].base_id(), loaded[49].base_id());
    assert_ne!(loaded[0].base_id(), loaded[50].base_id());
    assert_eq!(loaded[50].base_id(), loaded[59].base_id());

    for i in 0..60 {
        assert!((loaded[i].norm_sq() - d_vers[i].norm_sq()).abs() <= 1e-9 * d_vers[i].norm_sq().max(1.0));
        // Spot check pairwise dot/L2 on same-base versions
        let j = if i < 50 { (i + 7) % 50 } else { 50 + ((i - 50 + 3) % 10) };
        let got_dot = loaded[i].dot(&loaded[j]);
        let exp_dot = d_vers[i].dot(&d_vers[j]);
        assert!((got_dot - exp_dot).abs() <= 1e-10 * exp_dot.abs().max(1.0));
        let got_l2 = loaded[i].distance_squared(&loaded[j]);
        let exp_l2 = d_vers[i].distance_squared(&d_vers[j]);
        assert!((got_l2 - exp_l2).abs() <= 1e-10 * exp_l2.abs().max(1.0));
    }

    // Verify bit-flip corruption triggers checksum error!
    let mut corrupt = buf.clone();
    let mid = corrupt.len() / 2;
    corrupt[mid] ^= 0x01;
    assert!(load_adaptive_v2_snapshot(Cursor::new(&corrupt)).is_err());

    // Stream 20 new commits to DeltaWal and replay onto `loaded`!
    let mut wal_buf = Vec::new();
    {
        let mut wal = DeltaWalWriter::create(&mut wal_buf).expect("create wal");
        for _ in 0..20 {
            let parent = rng.next_usize(d_vers.len());
            let mut edits = Vec::new();
            let mut dv = d_vers[parent].fork();
            for _ in 0..10 {
                let idx = rng.next_usize(dim);
                let val = rng.next_f32() * 10.0;
                dv.set(idx, val);
                edits.push((idx, val));
            }
            d_vers.push(dv);
            wal.append_commit(parent as u32, &edits).expect("append wal");
        }
        wal.flush().expect("flush wal");
        assert_eq!(wal.records(), 20);
    }

    let replayed = replay_delta_wal(Cursor::new(&wal_buf), &mut loaded).expect("replay wal");
    assert_eq!(replayed, 20);
    assert_eq!(loaded.len(), 80);
    for i in 60..80 {
        for sample in (0..dim).step_by(97) {
            assert_eq!(loaded[i].get(sample), d_vers[i].get(sample));
        }
        assert!((loaded[i].norm_sq() - d_vers[i].norm_sq()).abs() <= 1e-9 * d_vers[i].norm_sq().max(1.0));
    }

    // Verify crash-tolerant recovery stops cleanly before a truncated/torn tail record!
    let mut torn = wal_buf[..wal_buf.len() - 13].to_vec();
    let mut rec_vers = load_adaptive_v2_snapshot(Cursor::new(&buf)).expect("reload");
    let (n_ok, had_torn) = replay_delta_wal_recover(Cursor::new(&torn), &mut rec_vers).expect("recover");
    assert_eq!(n_ok, 19);
    assert!(had_torn);
    assert_eq!(rec_vers.len(), 79);
    // Strict replay must reject the torn tail
    torn.push(0xFF);
    let mut strict_vers = load_adaptive_v2_snapshot(Cursor::new(&buf)).expect("reload");
    assert!(replay_delta_wal(Cursor::new(&torn), &mut strict_vers).is_err());
}

#[test]
fn ck11_bitset_snapshot_roundtrip_and_corruption() {
    let mut rng = Rng::new(0xC11B_2026_5678);
    let num_bits = 50_000usize;
    let base: Vec<u64> = (0..num_bits.div_ceil(64)).map(|_| rng.next_u64()).collect();
    let cfg = BitDeltaConfig {
        sparse_to_dense: 16,
        dense_to_sparse: 8,
        overlay_threshold: 8,
    };

    let mut vers = vec![BitDeltaSet::from_words_with_config(num_bits, &base, cfg)];
    for step in 1..80 {
        let p = if step <= 15 { step - 1 } else { rng.next_usize(vers.len()) };
        let mut bv = vers[p].fork();
        let nf = if step <= 15 { 24 } else { 5 };
        for _ in 0..nf {
            let idx = if step <= 15 { rng.next_usize(2048) } else { rng.next_usize(num_bits) };
            bv.flip(idx);
        }
        vers.push(bv);
    }

    let refs: Vec<&BitDeltaSet> = vers.iter().collect();
    let mut buf = Vec::new();
    let stats = save_bitset_snapshot(&refs, &mut buf).expect("save bitset snapshot");
    assert_eq!(stats.num_versions, 80);
    assert_eq!(stats.unique_bases, 1);
    assert!(stats.unique_local_dense > 0);

    let loaded = load_bitset_snapshot(Cursor::new(&buf)).expect("load bitset snapshot");
    assert_eq!(loaded.len(), 80);
    for i in 0..80 {
        assert_eq!(loaded[i].count_ones(), vers[i].count_ones());
        assert_eq!(loaded[i].to_words(), vers[i].to_words());
        let j = (i + 13) % 80;
        assert_eq!(loaded[i].hamming_distance(&loaded[j]), vers[i].hamming_distance(&vers[j]));
        assert_eq!(loaded[i].intersection_count(&loaded[j]), vers[i].intersection_count(&vers[j]));
    }

    let mut corrupt = buf.clone();
    corrupt[buf.len() - 12] ^= 0x80;
    assert!(load_bitset_snapshot(Cursor::new(&corrupt)).is_err());
}
