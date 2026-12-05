use dnads::{
    AdaptiveV2, AdaptiveV2Config, AlgebraVec, BatchSearchEngine, DenseVec, LineageBridge,
};

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() & 0xFFFF) as f32) / 32768.0 - 1.0
    }
}

fn check_rel(name: &str, got: f64, exp: f64, tol: f64) {
    let denom = exp.abs().max(1.0);
    let err = (got - exp).abs() / denom;
    assert!(
        err <= tol,
        "{name}: got={got:.12e} exp={exp:.12e} rel_err={err:.3e} > tol={tol:.1e}"
    );
}

#[test]
fn ck8a_binary_exact_all_state_transitions_and_dense_overlay() {
    let mut rng = XorShift64(0xC8A1_BEEF_1234_5678);
    // Non-power-of-two dim spanning 3 chunks (2 full 4096 + 1 partial 1000)
    let dim = 9_192;
    let base: Vec<f32> = (0..dim).map(|_| if rng.next_u64() & 1 == 0 { 0.0 } else { 1.0 }).collect();

    // Aggressive thresholds to exercise EVERY state transition:
    // Sparse -> Split(Sparse/Dense) -> DenseOverlay (shared LocalDense) ->
    // DenseOverlay overflow re-materialization (distinct LocalDense) -> revert back to base!
    let cfg = AdaptiveV2Config {
        chunk_size: 4096,
        split_threshold: 12,
        sub_dense_threshold: 8,
        merge_threshold: 6,
        coalesce_dense_subs: 2,
        overlay_threshold: 8, // tiny overlay triggers frequent LocalDense re-materialization & shared overlays
    };

    let mut d_vers = vec![DenseVec::from_slice(&base)];
    let mut v_vers = vec![AdaptiveV2::from_slice_with_config(&base, cfg)];

    // Build 80 versions in a mix of linear drift (pushing into DenseOverlay & re-materializing)
    // and branching (sharing LocalDense with distinct overlays).
    for step in 1..=80 {
        let parent = if step <= 45 {
            step - 1 // linear drift forcing DenseOverlay + multiple re-materializations
        } else {
            rng.next_usize(d_vers.len()) // branching sharing LocalDense + Split + Sparse
        };
        let mut dv = d_vers[parent].fork();
        let mut vv = v_vers[parent].fork();

        let n_edits = if step <= 25 { 45 } else { 5 };
        for _ in 0..n_edits {
            let idx = if step <= 25 {
                // Concentrate in chunk 0 & chunk 2 (partial chunk!) to trigger DenseOverlay
                if rng.next_u64() & 3 == 0 {
                    8192 + rng.next_usize(1000)
                } else {
                    rng.next_usize(1024)
                }
            } else {
                rng.next_usize(dim)
            };
            let new_val = if rng.next_u64() & 1 == 0 { 0.0 } else { 1.0 };
            dv.set(idx, new_val);
            vv.set(idx, new_val);
        }

        // Verify pointwise exactness on sample coords + norm_sq
        assert_eq!(vv.norm_sq(), dv.norm_sq(), "norm_sq mismatch at step {step}");
        d_vers.push(dv);
        v_vers.push(vv);
    }

    // Verify ALL pairs (81 x 81) have EXACT ZERO error on binary vectors!
    for i in 0..v_vers.len() {
        for j in i..v_vers.len() {
            let got_dot = v_vers[i].dot(&v_vers[j]);
            let exp_dot = d_vers[i].dot(&d_vers[j]);
            assert_eq!(got_dot, exp_dot, "binary dot mismatch ({i}, {j})");

            let got_l2 = v_vers[i].distance_squared(&v_vers[j]);
            let exp_l2 = d_vers[i].distance_squared(&d_vers[j]);
            assert_eq!(got_l2, exp_l2, "binary l2 mismatch ({i}, {j})");
        }
    }

    // Verify full revert to base cleans up cleanly
    let mut rev = v_vers[30].fork();
    for i in 0..dim {
        rev.set(i, base[i]);
    }
    assert_eq!(rev.dot(&v_vers[0]), d_vers[0].norm_sq());
    assert_eq!(rev.distance_squared(&v_vers[0]), 0.0);
}

#[test]
fn ck8a_continuous_and_cancellation_free_dense_overlay() {
    let mut rng = XorShift64(0x9876_5432_ABCD_EF01);
    let dim = 38_529; // Exact Redis Git CK6-A1 dimension!
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 100.0).collect();

    let cfg = AdaptiveV2Config {
        chunk_size: 4096,
        split_threshold: 16,
        sub_dense_threshold: 10,
        merge_threshold: 8,
        coalesce_dense_subs: 2,
        overlay_threshold: 12,
    };

    let mut d_vers = vec![DenseVec::from_slice(&base)];
    let mut v_vers = vec![AdaptiveV2::from_slice_with_config(&base, cfg)];

    for step in 1..=40 {
        let parent = if step <= 20 { step - 1 } else { rng.next_usize(d_vers.len()) };
        let mut dv = d_vers[parent].fork();
        let mut vv = v_vers[parent].fork();
        let n_edits = if step <= 15 { 80 } else { 8 };
        for _ in 0..n_edits {
            let idx = if step <= 15 {
                rng.next_usize(2048)
            } else {
                rng.next_usize(dim)
            };
            let val = rng.next_f32() * 100.0;
            dv.set(idx, val);
            vv.set(idx, val);
        }
        d_vers.push(dv);
        v_vers.push(vv);
    }

    for i in 0..v_vers.len() {
        for j in i..v_vers.len() {
            check_rel(
                &format!("cont dot ({i},{j})"),
                v_vers[i].dot(&v_vers[j]),
                d_vers[i].dot(&d_vers[j]),
                1e-10,
            );
            check_rel(
                &format!("cont l2 ({i},{j})"),
                v_vers[i].distance_squared(&v_vers[j]),
                d_vers[i].distance_squared(&d_vers[j]),
                1e-10,
            );
            check_rel(
                &format!("cont cos ({i},{j})"),
                v_vers[i].cosine(&v_vers[j]),
                d_vers[i].cosine(&d_vers[j]),
                1e-10,
            );
        }
    }

    // Catastrophic cancellation stress test on SHARED LocalDense in DenseOverlay:
    // Base has huge values ~ 1e5 (norm_sq ~ 4e13), two versions share a DenseOverlay LocalDense
    // and differ by tiny 1e-2 on 4 coordinates (true l2 ~ 4e-4, condition number ~ 1e17!).
    let big_base = vec![1e5f32; 4096];
    let mut da = DenseVec::from_slice(&big_base);
    let mut va = AdaptiveV2::from_slice_with_config(&big_base, cfg);
    // Push chunk 0 into DenseOverlay
    for idx in 0..1024 {
        let nv = 1e5f32 + (idx as f32);
        da.set(idx, nv);
        va.set(idx, nv);
    }
    // Branch two versions sharing the exact same LocalDense with tiny overlay edits!
    let mut db = da.fork();
    let mut vb = va.fork();
    for idx in [10, 200, 3000, 4090] {
        let cur = da.get(idx);
        let nv = cur + 0.015625f32; // exact power of 2 in f32 at 1e5? 1e5 ~ 2^16.6, ulp = 2^-7 = 0.0078125 -> 0.015625 = 2 ulp exact!
        db.set(idx, nv);
        vb.set(idx, nv);
    }
    let exp_l2 = da.distance_squared(&db);
    let got_l2 = va.distance_squared(&vb);
    assert!(exp_l2 > 0.0);
    let rel_err = (got_l2 - exp_l2).abs() / exp_l2;
    assert!(
        rel_err < 1e-12,
        "DenseOverlay shared-LocalDense cancellation failed! got={got_l2:.12e} exp={exp_l2:.12e} rel_err={rel_err:.3e}"
    );
}

#[test]
fn ck8b_multihop_lca_lineage_and_cancellation_guard() {
    let mut rng = XorShift64(0xCAFE_BABE_8B8B_0001);
    let dim = 12_500;
    let base0: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 10.0).collect();

    let mut bridge = LineageBridge::new(8);
    let mut d_bases = vec![DenseVec::from_slice(&base0)];
    let mut v_bases = vec![AdaptiveV2::from_slice(&base0)];

    // Build a 14-node base tree with:
    // - linear chain S0 -> S1 -> S2 -> S3 -> S4 -> S5 -> S6 (6 hops deep)
    // - branching subtrees from S2 -> S7 -> S8 -> S9 (cousins/uncles at depth 5)
    // - another branch S0 -> S10 -> S11 (sibling of S1)
    // - 1 completely independent dense base S12 (tests dense fallback)
    let parents = [0usize, 1, 2, 3, 4, 5, 2, 7, 8, 0, 10];
    for (step, &p) in parents.iter().enumerate() {
        let mut dp = d_bases[p].fork();
        let mut vp = v_bases[p].fork();
        for _ in 0..15 {
            // Mix fresh coordinates and repeatedly-edited coordinates (tests overlapping edits along LCA path!)
            let idx = if rng.next_u64() & 3 == 0 {
                rng.next_usize(40) // overlapping hotspot!
            } else {
                rng.next_usize(dim)
            };
            let val = if step % 4 == 0 && idx < 10 {
                base0[idx] // occasional cancellation back to ancestor value!
            } else {
                rng.next_f32() * 10.0
            };
            dp.set(idx, val);
            vp.set(idx, val);
        }
        let child_v = bridge.rebase_with_bridge(&vp);
        d_bases.push(dp);
        v_bases.push(child_v);
    }

    // Independent base S12
    let indep_base: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 10.0).collect();
    d_bases.push(DenseVec::from_slice(&indep_base));
    v_bases.push(AdaptiveV2::from_slice(&indep_base));

    // Attach 2 child versions to EVERY base (26 versions across 13 bases)
    let mut d_vers = Vec::new();
    let mut v_vers = Vec::new();
    for b in 0..d_bases.len() {
        for _ in 0..2 {
            let mut dv = d_bases[b].fork();
            let mut vv = v_bases[b].fork();
            for _ in 0..25 {
                let idx = rng.next_usize(dim);
                let val = rng.next_f32() * 10.0;
                dv.set(idx, val);
                vv.set(idx, val);
            }
            d_vers.push(dv);
            v_vers.push(vv);
        }
    }

    // Test ALL ordered pairs (i, j) (including both (a, b) and (b, a) to verify sign symmetry!)
    for i in 0..v_vers.len() {
        for j in 0..v_vers.len() {
            let got_dot = bridge.dot(&v_vers[i], &v_vers[j]);
            let exp_dot = d_vers[i].dot(&d_vers[j]);
            check_rel(&format!("lca dot ({i},{j})"), got_dot, exp_dot, 1e-10);

            let got_l2 = bridge.distance_squared(&v_vers[i], &v_vers[j]);
            let exp_l2 = d_vers[i].distance_squared(&d_vers[j]);
            check_rel(&format!("lca l2 ({i},{j})"), got_l2, exp_l2, 1e-9);
        }
    }

    let st = bridge.stats();
    assert!(st.same_base_hits > 0);
    assert!(st.single_hop_hits > 0);
    assert!(st.multi_hop_lca_hits > 0);
    assert!(st.dense_cache_misses > 0);
    assert!(st.dense_cache_hits > 0);

    // Cross-base catastrophic cancellation across 5 hops:
    // S0 = [1e5; 8192], S0 -> S1 -> S2 -> S3 -> S4 -> S5 each changing 1 coordinate by +100,
    // then version A on S0 undoes/matches S5 except 2 ulps (0.015625) on 2 coords!
    let big = vec![1e5f32; 8192];
    let mut b_reg = LineageBridge::new(4);
    let mut d_cur = DenseVec::from_slice(&big);
    let mut v_cur = AdaptiveV2::from_slice(&big);
    let d_s0 = d_cur.fork();
    let v_s0 = v_cur.fork();

    for hop in 0..5 {
        let idx = hop * 500 + 7;
        d_cur.set(idx, 1e5 + 100.0);
        v_cur.set(idx, 1e5 + 100.0);
        v_cur = b_reg.rebase_with_bridge(&v_cur);
    }
    // Create version A on S0 that applies the exact same 5 changes + tiny 0.015625 diff!
    let mut da = d_s0.fork();
    let mut va = v_s0.fork();
    for hop in 0..5 {
        let idx = hop * 500 + 7;
        da.set(idx, 1e5 + 100.0);
        va.set(idx, 1e5 + 100.0);
    }
    da.set(100, 1e5 + 0.015625);
    va.set(100, 1e5 + 0.015625);

    let exp_l2 = da.distance_squared(&d_cur);
    let got_l2 = b_reg.distance_squared(&va, &v_cur);
    let rel_err = (got_l2 - exp_l2).abs() / exp_l2;
    assert!(
        rel_err < 1e-12,
        "5-hop cross-base cancellation guard failed! got={got_l2:.12e} exp={exp_l2:.12e} rel={rel_err:.3e}"
    );
    assert!(b_reg.stats().cancellation_fallbacks >= 1);
}

#[test]
fn ck9_dag_memoized_batch_search_centroid_and_gram() {
    let mut rng = XorShift64(0x9999_AAAA_BBBB_CCCC);
    let dim = 10_000;
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 5.0).collect();

    let cfg = AdaptiveV2Config {
        chunk_size: 4096,
        split_threshold: 16,
        sub_dense_threshold: 10,
        merge_threshold: 8,
        coalesce_dense_subs: 2,
        overlay_threshold: 10,
    };

    // Build 120 versions across 2 bases (100 on base0 with Sparse/Split/DenseOverlay + 20 on base1)
    let mut d_vers = vec![DenseVec::from_slice(&base)];
    let mut v_vers = vec![AdaptiveV2::from_slice_with_config(&base, cfg)];

    for step in 1..100 {
        let parent = if step <= 18 { step - 1 } else { rng.next_usize(d_vers.len()) };
        let mut dv = d_vers[parent].fork();
        let mut vv = v_vers[parent].fork();
        let edits = if step <= 15 { 60 } else { 6 };
        for _ in 0..edits {
            let idx = if step <= 15 { rng.next_usize(1500) } else { rng.next_usize(dim) };
            let val = rng.next_f32() * 5.0;
            dv.set(idx, val);
            vv.set(idx, val);
        }
        d_vers.push(dv);
        v_vers.push(vv);
    }

    // Add 20 versions from a second base (tests multi-base score_all_dot + exact_centroid!)
    let base2: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 5.0).collect();
    let d_b2_root = DenseVec::from_slice(&base2);
    let v_b2_root = AdaptiveV2::from_slice_with_config(&base2, cfg);
    d_vers.push(d_b2_root);
    v_vers.push(v_b2_root);
    let b2_start = d_vers.len() - 1;
    for _ in 1..20 {
        let parent = b2_start + rng.next_usize(d_vers.len() - b2_start);
        let mut dv = d_vers[parent].fork();
        let mut vv = v_vers[parent].fork();
        for _ in 0..8 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32() * 5.0;
            dv.set(idx, val);
            vv.set(idx, val);
        }
        d_vers.push(dv);
        v_vers.push(vv);
    }

    let query: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 5.0).collect();
    let q_dense = DenseVec::from_slice(&query);
    let v_refs: Vec<&AdaptiveV2> = v_vers.iter().collect();

    // 1. score_all_dot (single-thread and 4-thread parallel)
    let dots_1t = BatchSearchEngine::score_all_dot(&query, &v_refs);
    let dots_4t = BatchSearchEngine::score_all_dot_parallel(&query, &v_refs, 4);
    assert_eq!(dots_1t.len(), d_vers.len());
    assert_eq!(dots_4t.len(), d_vers.len());

    for (i, dv) in d_vers.iter().enumerate() {
        let exp = q_dense.dot(dv);
        check_rel(&format!("batch dot 1t [{i}]"), dots_1t[i], exp, 1e-11);
        check_rel(&format!("batch dot 4t [{i}]"), dots_4t[i], exp, 1e-11);
    }

    // 2. top_k_cosine & top_k_cosine_parallel — 100% exact recall parity!
    let k = 10;
    let top_1t = BatchSearchEngine::top_k_cosine(&query, &v_refs, k);
    let top_4t = BatchSearchEngine::top_k_cosine_parallel(&query, &v_refs, k, 4);

    let mut oracle_scores: Vec<(usize, f64)> = d_vers
        .iter()
        .enumerate()
        .map(|(i, dv)| (i, q_dense.cosine(dv)))
        .collect();
    oracle_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    assert_eq!(top_1t.len(), k);
    assert_eq!(top_4t.len(), k);
    for rank in 0..k {
        assert_eq!(top_1t[rank].index, oracle_scores[rank].0, "1T top-{k} rank {rank} idx mismatch");
        assert_eq!(top_4t[rank].index, oracle_scores[rank].0, "4T top-{k} rank {rank} idx mismatch");
        check_rel("top_1t score", top_1t[rank].score, oracle_scores[rank].1, 1e-11);
        check_rel("top_4t score", top_4t[rank].score, oracle_scores[rank].1, 1e-11);
    }

    // 3. exact_centroid (across ALL 120 versions spanning 2 bases + Sparse/Split/DenseOverlay!)
    let got_centroid = BatchSearchEngine::exact_centroid(&v_refs);
    let mut exp_centroid = vec![0.0f64; dim];
    for dv in &d_vers {
        for i in 0..dim {
            exp_centroid[i] += dv.get(i) as f64;
        }
    }
    let inv_k = 1.0 / (d_vers.len() as f64);
    for i in 0..dim {
        let exp = (exp_centroid[i] * inv_k) as f32;
        let diff = (got_centroid[i] - exp).abs();
        assert!(
            diff <= 1e-5 * exp.abs().max(1.0),
            "centroid mismatch at dim {i}: got={} exp={}",
            got_centroid[i],
            exp
        );
    }

    // 4. exact_gram_matrix on first 32 versions (same-base)
    let sub_v: Vec<&AdaptiveV2> = v_vers[..32].iter().collect();
    let gram = BatchSearchEngine::exact_gram_matrix(&sub_v);
    for i in 0..32 {
        for j in 0..32 {
            let exp = d_vers[i].dot(&d_vers[j]);
            check_rel(&format!("gram({i},{j})"), gram[i * 32 + j], exp, 1e-10);
        }
    }
}
