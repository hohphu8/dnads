use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::bridge::BridgeRegistry;
use dnads::{AlgebraVec, DenseVec};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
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
        let bits = (self.next_u64() & 0xFFFF) as f32 / 65536.0;
        bits * 4.0 - 2.0
    }
}

fn assert_close(label: &str, got: f64, expected: f64, rel_tol: f64, abs_tol: f64) {
    let diff = (got - expected).abs();
    let limit = abs_tol + rel_tol * expected.abs();
    assert!(
        diff <= limit,
        "{label}: got {got}, expected {expected}, diff={diff:.3e} > limit={limit:.3e}"
    );
}

#[test]
fn ck5_binary_exact_all_bridge_regimes() {
    let mut rng = Rng::new(0x5555_AAAA_1234_9876);
    let dim = 24_576; // 6 chunks of 4096

    // Aggressive adaptive config so Sparse, Split, and Dense all appear across bases!
    let cfg = AdaptiveConfig {
        chunk_size: 4096,
        split_threshold: 4,
        sub_dense_threshold: 6,
        enable_split: true,
        enable_hysteresis: true,
        merge_threshold: 2,
        coalesce_dense_subs: 3,
    };

    let b0_data: Vec<f32> = (0..dim)
        .map(|_| if rng.next_usize(3) == 0 { 1.0 } else { 0.0 })
        .collect();
    let b_indep_data: Vec<f32> = (0..dim)
        .map(|_| if rng.next_usize(3) == 0 { 1.0 } else { 0.0 })
        .collect();

    let mut reg = BridgeRegistry::new(2); // Tiny budget forces eviction too!

    let d_s0 = DenseVec::from_slice(&b0_data);
    let a_s0 = AdaptiveFractal::from_slice_with_config(&b0_data, cfg);

    // Create child base S1 = rebase(S0 + delta1)
    let (mut d_s1, mut a_s1_pre) = (d_s0.fork(), a_s0.fork());
    for _ in 0..40 {
        let idx = rng.next_usize(dim);
        let v = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
        d_s1.set(idx, v);
        a_s1_pre.set(idx, v);
    }
    let a_s1 = reg.rebase_with_bridge(&a_s1_pre);

    // Create sibling base S2 = rebase(S0 + delta2)
    let (mut d_s2, mut a_s2_pre) = (d_s0.fork(), a_s0.fork());
    for _ in 0..40 {
        let idx = rng.next_usize(dim);
        let v = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
        d_s2.set(idx, v);
        a_s2_pre.set(idx, v);
    }
    let a_s2 = reg.rebase_with_bridge(&a_s2_pre);

    // Create grandchild base S3 = rebase(S1 + delta3) (2 hops from S0 -> tests cached dense bridge + shared chunks!)
    let (mut d_s3, mut a_s3_pre) = (d_s1.fork(), a_s1.fork());
    for _ in 0..30 {
        let idx = rng.next_usize(dim);
        let v = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
        d_s3.set(idx, v);
        a_s3_pre.set(idx, v);
    }
    let a_s3 = reg.rebase_with_bridge(&a_s3_pre);

    // Create totally independent dense base T
    let d_t = DenseVec::from_slice(&b_indep_data);
    let a_t = AdaptiveFractal::from_slice_with_config(&b_indep_data, cfg);

    // Fork versions off ALL 5 bases with random edits hitting Sparse/Split/Dense
    let mut d_vers = vec![d_s0, d_s1, d_s2, d_s3, d_t];
    let mut a_vers = vec![a_s0, a_s1, a_s2, a_s3, a_t];

    for _ in 0..30 {
        let p = rng.next_usize(d_vers.len());
        let mut dv = d_vers[p].fork();
        let mut av = a_vers[p].fork();
        let edits = 1 + rng.next_usize(45);
        for _ in 0..edits {
            let idx = rng.next_usize(dim);
            let v = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
            dv.set(idx, v);
            av.set(idx, v);
        }
        d_vers.push(dv);
        a_vers.push(av);
    }

    // All-pairs exact 0-error check across all 35 versions spanning 5 bases!
    for i in 0..d_vers.len() {
        for j in 0..d_vers.len() {
            let exp_dot = d_vers[i].dot(&d_vers[j]);
            let exp_l2 = d_vers[i].distance_squared(&d_vers[j]);
            let got_dot = reg.dot(&a_vers[i], &a_vers[j]);
            let got_l2 = reg.distance_squared(&a_vers[i], &a_vers[j]);
            assert_eq!(got_dot, exp_dot, "binary dot mismatch at ({i},{j})");
            assert_eq!(got_l2, exp_l2, "binary l2 mismatch at ({i},{j})");
        }
    }

    let st = reg.stats();
    assert!(st.same_base_hits > 0);
    assert!(st.sparse_parent_hits > 0);
    assert!(st.sparse_sibling_hits > 0);
    assert!(st.dense_cache_hits > 0);
    assert!(st.dense_cache_evictions > 0);
}

#[test]
fn ck5_continuous_multi_base_forest_and_eviction() {
    let mut rng = Rng::new(0xBEEF_1234_CAFE_5678);
    let dim = 20_480; // 5 chunks of 4096

    let cfg = AdaptiveConfig {
        chunk_size: 4096,
        split_threshold: 6,
        sub_dense_threshold: 10,
        enable_split: true,
        enable_hysteresis: true,
        merge_threshold: 3,
        coalesce_dense_subs: 4,
    };

    let mut reg = BridgeRegistry::new(3);

    // 3 completely independent dense roots
    let mut d_vers = Vec::new();
    let mut a_vers = Vec::new();
    for _ in 0..3 {
        let data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        d_vers.push(DenseVec::from_slice(&data));
        a_vers.push(AdaptiveFractal::from_slice_with_config(&data, cfg));
    }

    // Add 3 rebased bases (2 siblings from root 0, 1 child from root 1)
    for &src in &[0usize, 0, 1] {
        let mut dv = d_vers[src].fork();
        let mut av = a_vers[src].fork();
        for _ in 0..35 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            dv.set(idx, v);
            av.set(idx, v);
        }
        let rebased = reg.rebase_with_bridge(&av);
        d_vers.push(dv);
        a_vers.push(rebased);
    }

    // Add 24 forked mutated versions across all 6 bases
    for _ in 0..24 {
        let p = rng.next_usize(d_vers.len());
        let mut dv = d_vers[p].fork();
        let mut av = a_vers[p].fork();
        let edits = 1 + rng.next_usize(60);
        for _ in 0..edits {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            dv.set(idx, v);
            av.set(idx, v);
        }
        d_vers.push(dv);
        a_vers.push(av);
    }

    for i in 0..d_vers.len() {
        for j in 0..d_vers.len() {
            let exp_dot = d_vers[i].dot(&d_vers[j]);
            let exp_l2 = d_vers[i].distance_squared(&d_vers[j]);
            let exp_cos = d_vers[i].cosine(&d_vers[j]);

            let got_dot = reg.dot(&a_vers[i], &a_vers[j]);
            let got_l2 = reg.distance_squared(&a_vers[i], &a_vers[j]);
            let got_cos = reg.cosine(&a_vers[i], &a_vers[j]);

            assert_close("dot", got_dot, exp_dot, 1e-5, 1e-3);
            assert_close("l2", got_l2, exp_l2, 1e-5, 1e-3);
            assert_close("cos", got_cos, exp_cos, 1e-5, 1e-4);
        }
    }
}

#[test]
fn ck5_cross_base_cancellation_guard_eliminates_error() {
    let dim = 65_536usize;
    let base_s = vec![1.0f32; dim];
    let mut reg_sparse = BridgeRegistry::new(1024);
    let mut reg_dense = BridgeRegistry::new(1024);

    let d_s = DenseVec::from_slice(&base_s);
    let a_s = AdaptiveFractal::from_slice(&base_s);

    // T differs hugely from S (+3000 on 500 coords => ||S-T||^2 = 4.5e9)
    let mut d_t = d_s.fork();
    let mut a_t_pre = a_s.fork();
    for i in 0..500 {
        let idx = i * 97 + 3;
        d_t.set(idx, 3001.0);
        a_t_pre.set(idx, 3001.0);
    }
    let a_t = reg_sparse.rebase_with_bridge(&a_t_pre);

    // A cancels S-T completely and differs from B only by +/- 1e-3 on coord 0!
    let mut d_a = d_s.fork();
    let mut a_a = a_s.fork();
    for i in 0..500 {
        let idx = i * 97 + 3;
        d_a.set(idx, 3001.0);
        a_a.set(idx, 3001.0);
    }
    d_a.set(0, 1.0 + 1e-3);
    a_a.set(0, 1.0 + 1e-3);

    let mut d_b = d_t.fork();
    let mut a_b = a_t.fork();
    d_b.set(0, 1.0 - 1e-3);
    a_b.set(0, 1.0 - 1e-3);

    let true_l2 = d_a.distance_squared(&d_b); // ~ 4.0e-6
    let sp_l2 = reg_sparse.distance_squared(&a_a, &a_b);
    let dn_l2 = reg_dense.distance_squared(&a_a, &a_b);

    let sp_err = (sp_l2 - true_l2).abs() / true_l2;
    let dn_err = (dn_l2 - true_l2).abs() / true_l2;

    assert!(sp_err < 1e-6, "Sparse ABB auto-fallback failed: rel_err={sp_err:.3e}");
    assert!(dn_err < 1e-6, "Dense ABB auto-fallback failed: rel_err={dn_err:.3e}");
    assert!(reg_sparse.stats().cancellation_fallbacks >= 1);
    assert!(reg_dense.stats().cancellation_fallbacks >= 1);
}
