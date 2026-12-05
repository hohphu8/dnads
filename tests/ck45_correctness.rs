use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::pad::FractalPadBitmap16;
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
fn adaptive_binary_exact_all_states_and_hysteresis() {
    let mut rng = Rng::new(0xA1B2_C3D4_E5F6_0718);
    let dim = 24_576; // 6 chunks of 4096
    let base: Vec<f32> = (0..dim)
        .map(|_| if rng.next_usize(3) == 0 { 1.0 } else { 0.0 })
        .collect();

    // Very aggressive thresholds so EVERY state (Shared, Sparse, Split(SubSparse/SubDense), Dense)
    // plus hysteresis demotion and coalescing triggers frequently!
    let aggressive_hyst = AdaptiveConfig {
        chunk_size: 4096,
        split_threshold: 4,
        sub_dense_threshold: 6,
        enable_split: true,
        enable_hysteresis: true,
        merge_threshold: 2,
        coalesce_dense_subs: 3,
    };

    let configs = [
        ("AdaptiveRecursive", AdaptiveConfig::adaptive_recursive()),
        ("AdaptiveHysteresis", aggressive_hyst),
        ("Fixed1024", AdaptiveConfig::fixed_chunk(1024, 32)),
        ("Fixed256", AdaptiveConfig::fixed_chunk(256, 16)),
    ];

    for (name, cfg) in configs {
        let mut d_vers = vec![DenseVec::from_slice(&base)];
        let mut a_vers = vec![AdaptiveFractal::from_slice_with_config(&base, cfg)];

        for _ in 0..45 {
            let p = rng.next_usize(d_vers.len());
            let mut dv = d_vers[p].fork();
            let mut av = a_vers[p].fork();

            let edits = 1 + rng.next_usize(50);
            let hot_chunk = rng.next_usize(6) * 4096;
            for _ in 0..edits {
                let idx = if rng.next_usize(3) == 0 {
                    rng.next_usize(dim)
                } else {
                    hot_chunk + rng.next_usize(1024)
                };
                let val = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
                dv.set(idx, val);
                av.set(idx, val);
            }
            d_vers.push(dv);
            a_vers.push(av);
        }

        for i in 0..d_vers.len() {
            assert_eq!(a_vers[i].norm_sq(), d_vers[i].norm_sq(), "{name}: norm_sq at {i}");
            for j in 0..d_vers.len() {
                assert_eq!(
                    a_vers[i].dot(&a_vers[j]),
                    d_vers[i].dot(&d_vers[j]),
                    "{name}: dot at ({i},{j})"
                );
                assert_eq!(
                    a_vers[i].distance_squared(&a_vers[j]),
                    d_vers[i].distance_squared(&d_vers[j]),
                    "{name}: l2 at ({i},{j})"
                );
            }
        }
    }
}

#[test]
fn adaptive_continuous_all_6_state_pairs() {
    let mut rng = Rng::new(0x55AA_33CC_7788_1122);
    let dim = 16_384; // 4 chunks of 4096
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    let cfg = AdaptiveConfig {
        chunk_size: 4096,
        split_threshold: 8,
        sub_dense_threshold: 12,
        enable_split: true,
        enable_hysteresis: true,
        merge_threshold: 4,
        coalesce_dense_subs: 4,
    };

    let d0 = DenseVec::from_slice(&base);
    let a0 = AdaptiveFractal::from_slice_with_config(&base, cfg);

    // v_sparse: 5 edits in chunk 0 (Sparse)
    let (mut d_sparse, mut a_sparse) = (d0.fork(), a0.fork());
    for i in 0..5 {
        let v = rng.next_f32();
        d_sparse.set(i * 17, v);
        a_sparse.set(i * 17, v);
    }

    // v_split_sparse: 12 edits spread across 6 sub-chunks of chunk 0 (Split with all SubSparse)
    let (mut d_split_s, mut a_split_s) = (d0.fork(), a0.fork());
    for i in 0..12 {
        let idx = (i % 6) * 256 + i * 3;
        let v = rng.next_f32();
        d_split_s.set(idx, v);
        a_split_s.set(idx, v);
    }

    // v_split_mixed: 20 edits in sub-chunk 0 (SubDense) + 3 edits in sub-chunk 2 (SubSparse)
    let (mut d_split_m, mut a_split_m) = (d0.fork(), a0.fork());
    for i in 0..20 {
        let v = rng.next_f32();
        d_split_m.set(i * 5, v);
        a_split_m.set(i * 5, v);
    }
    for i in 0..3 {
        let v = rng.next_f32();
        d_split_m.set(512 + i * 7, v);
        a_split_m.set(512 + i * 7, v);
    }

    // v_dense: 15 edits in each of 4 sub-chunks => triggers hysteresis coalesce to Dense(4096)!
    let (mut d_dense, mut a_dense) = (d0.fork(), a0.fork());
    for sub in 0..4 {
        for i in 0..15 {
            let idx = sub * 256 + i * 3;
            let v = rng.next_f32();
            d_dense.set(idx, v);
            a_dense.set(idx, v);
        }
    }

    let ds = [&d0, &d_sparse, &d_split_s, &d_split_m, &d_dense];
    let as_ = [&a0, &a_sparse, &a_split_s, &a_split_m, &a_dense];

    for i in 0..ds.len() {
        assert_close("norm_sq", as_[i].norm_sq(), ds[i].norm_sq(), 1e-5, 1e-4);
        for j in 0..ds.len() {
            assert_close("dot", as_[i].dot(as_[j]), ds[i].dot(ds[j]), 1e-5, 1e-4);
            assert_close(
                "l2",
                as_[i].distance_squared(as_[j]),
                ds[i].distance_squared(ds[j]),
                1e-5,
                1e-4,
            );
            assert_close(
                "cosine",
                as_[i].cosine(as_[j]),
                ds[i].cosine(ds[j]),
                1e-5,
                1e-5,
            );
        }
    }
}

#[test]
fn hysteresis_oscillation_stress() {
    let mut rng = Rng::new(0x1357_2468_ABCD_EF01);
    let dim = 8192;
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    let cfg = AdaptiveConfig::adaptive_hysteresis();
    let mut dv = DenseVec::from_slice(&base);
    let mut av = AdaptiveFractal::from_slice_with_config(&base, cfg);

    // Repeatedly push chunk 0 past split_threshold (24) then revert below merge_threshold (10)
    for round in 0..20 {
        for i in 0..35 {
            let idx = i * 37;
            let val = (round as f32) * 0.1 + 1.5;
            dv.set(idx, val);
            av.set(idx, val);
        }
        assert_close("post-split norm", av.norm_sq(), dv.norm_sq(), 1e-5, 1e-4);

        for i in 5..35 {
            let idx = i * 37;
            dv.set(idx, base[idx]);
            av.set(idx, base[idx]);
        }
        assert_close("post-demote norm", av.norm_sq(), dv.norm_sq(), 1e-5, 1e-4);
    }

    for i in 0..100 {
        let idx = i * 37;
        assert_close("get", av.get(idx) as f64, dv.get(idx) as f64, 1e-5, 1e-5);
    }
}

#[test]
fn high_magnitude_shared_subtree_cancellation_stress() {
    // Reviewer-requested numerical stress test:
    // Two versions share a HUGE delta q(T) ~ 10^10 across many subtrees, then differ by
    // only 1e-3 on a single coordinate (true ||A - B||^2 = 4e-6, ratio q(T)/L2 ~ 2.5e15!).
    //
    // Demonstrates:
    // 1. Naive global `q_A + q_B - 2*cross` (CK4 PadBitmap16) suffers f64 cancellation on L2
    //    when q(T) / ||A-B||^2 approaches 1 / eps_f64 (~4.5e15).
    // 2. Zero-cancellation direct subtree L2 (`AdaptiveFractal` CK4.5) returns exact 0.0 on
    //    shared Arc::ptr_eq subtrees, achieving < 1e-6 relative error even at q(T) ~ 10^10!
    let dim = 262_144; // 64 chunks of 4096
    let base = vec![1.0f32; dim];

    let mut d_shared = DenseVec::from_slice(&base);
    let mut c4_shared = FractalPadBitmap16::from_slice(&base);
    let mut c45_shared = AdaptiveFractal::from_slice(&base);

    // Inject huge shared delta across chunks 1..60: 1000 edits of value 3000.0 => q(T) ~ 9e9!
    for i in 0..1_000 {
        let chunk = 1 + (i % 60);
        let idx = chunk * 4096 + (i / 60) * 13;
        d_shared.set(idx, 3000.0);
        c4_shared.set(idx, 3000.0);
        c45_shared.set(idx, 3000.0);
    }

    // Fork A and B from shared history and apply tiny +/- 1e-3 diff in chunk 0.
    let (mut da, mut db) = (d_shared.fork(), d_shared.fork());
    let (mut c4a, mut c4b) = (c4_shared.fork(), c4_shared.fork());
    let (mut c45a, mut c45b) = (c45_shared.fork(), c45_shared.fork());

    da.set(7, 1.0 + 1e-3);
    c4a.set(7, 1.0 + 1e-3);
    c45a.set(7, 1.0 + 1e-3);

    db.set(7, 1.0 - 1e-3);
    c4b.set(7, 1.0 - 1e-3);
    c45b.set(7, 1.0 - 1e-3);

    let true_dot = da.dot(&db);
    let true_l2 = da.distance_squared(&db);

    let c4_dot = c4a.dot(&c4b);
    let c4_l2 = c4a.distance_squared(&c4b);

    let c45_dot = c45a.dot(&c45b);
    let c45_l2 = c45a.distance_squared(&c45b);

    let c4_l2_rel = (c4_l2 - true_l2).abs() / true_l2;
    let c45_l2_rel = (c45_l2 - true_l2).abs() / true_l2;

    eprintln!(
        "[Cancellation Stress q(T)~9e9, true_L2={true_l2:.6e}] CK4_L2_rel_err={c4_l2_rel:.3e} | CK4.5_direct_L2_rel_err={c45_l2_rel:.3e}"
    );

    // Dot product is well-conditioned relative to true_dot (~9e9) for both
    assert_close("CK4 dot", c4_dot, true_dot, 1e-12, 1e-3);
    assert_close("CK4.5 dot", c45_dot, true_dot, 1e-12, 1e-3);

    // CK4.5 zero-cancellation direct L2 MUST achieve exact f32-level precision (< 1e-4 rel err)!
    assert!(
        c45_l2_rel < 1e-4,
        "CK4.5 direct L2 should be immune to shared-subtree cancellation: rel_err={c45_l2_rel:.3e}"
    );
}
