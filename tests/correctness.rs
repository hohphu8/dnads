use dnads::apt::AugmentedPersistentTree;
use dnads::fractal::{FractalConfig, FractalDelta};
use dnads::single_base::SingleBaseDelta;
use dnads::{AlgebraVec, DenseVec};

/// Simple deterministic xorshift64 PRNG (zero external dependencies).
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
        // Values in [-2.0, 2.0] quantized to 1/16 steps or general floats.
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
fn binary_set_exactness_zero_error() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_1234);
    let dim = 20_000;
    let base: Vec<f32> = (0..dim)
        .map(|_| if rng.next_usize(3) == 0 { 1.0 } else { 0.0 })
        .collect();

    let mut d_versions = vec![DenseVec::from_slice(&base)];
    let mut s_versions = vec![SingleBaseDelta::from_slice(&base)];
    let mut a_versions = vec![AugmentedPersistentTree::from_slice(&base)];
    let mut f_versions = vec![FractalDelta::from_slice_with_config(
        &base,
        FractalConfig {
            chunk_size: 256,
            chunk_rebase_threshold: 8, // Aggressively force local rebasing!
            dir_rebase_threshold: Some(32),
        },
    )];

    for _ in 0..40 {
        let parent = rng.next_usize(d_versions.len());
        let mut dv = d_versions[parent].fork();
        let mut sv = s_versions[parent].fork();
        let mut av = a_versions[parent].fork();
        let mut fv = f_versions[parent].fork();

        let edits = 1 + rng.next_usize(40);
        for _ in 0..edits {
            let idx = rng.next_usize(dim);
            let val = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
            dv.set(idx, val);
            sv.set(idx, val);
            av.set(idx, val);
            fv.set(idx, val);
        }

        d_versions.push(dv);
        s_versions.push(sv);
        a_versions.push(av);
        f_versions.push(fv);
    }

    // All binary operations (0.0 / 1.0) must be EXACT integers with 0.0 error!
    for i in 0..d_versions.len() {
        assert_eq!(s_versions[i].norm_sq(), d_versions[i].norm_sq());
        assert_eq!(a_versions[i].norm_sq(), d_versions[i].norm_sq());
        assert_eq!(f_versions[i].norm_sq(), d_versions[i].norm_sq());
        for j in 0..d_versions.len() {
            let exp_dot = d_versions[i].dot(&d_versions[j]);
            let exp_l2 = d_versions[i].distance_squared(&d_versions[j]);
            assert_eq!(s_versions[i].dot(&s_versions[j]), exp_dot);
            assert_eq!(a_versions[i].dot(&a_versions[j]), exp_dot);
            assert_eq!(f_versions[i].dot(&f_versions[j]), exp_dot);

            assert_eq!(s_versions[i].distance_squared(&s_versions[j]), exp_l2);
            assert_eq!(a_versions[i].distance_squared(&a_versions[j]), exp_l2);
            assert_eq!(f_versions[i].distance_squared(&f_versions[j]), exp_l2);
        }
    }
}

#[test]
fn randomized_continuous_fork_tree_all_rebase_paths() {
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    // Test multiple tricky non-power-of-two dimensions.
    for &dim in &[1usize, 63, 64, 65, 257, 4097] {
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

        let cfg = FractalConfig {
            chunk_size: 64,
            chunk_rebase_threshold: 4, // Forces constant local rebasing & cross-base queries
            dir_rebase_threshold: Some(8), // Forces cross-directory fallback too
        };

        let mut d_vers = vec![DenseVec::from_slice(&base)];
        let mut s_vers = vec![SingleBaseDelta::from_slice(&base)];
        let mut a_vers = vec![AugmentedPersistentTree::from_slice(&base)];
        let mut f_vers = vec![FractalDelta::from_slice_with_config(&base, cfg)];

        for step in 0..30 {
            let p = rng.next_usize(d_vers.len());
            let mut dv = d_vers[p].fork();
            let mut sv = s_vers[p].fork();
            let mut av = a_vers[p].fork();
            let mut fv = f_vers[p].fork();

            let edits = 1 + rng.next_usize(25);
            for _ in 0..edits {
                let idx = rng.next_usize(dim);
                // Occasionally revert exactly back to base value to test deletion of delta entries.
                let val = if rng.next_usize(5) == 0 {
                    base[idx]
                } else {
                    rng.next_f32()
                };
                dv.set(idx, val);
                sv.set(idx, val);
                av.set(idx, val);
                fv.set(idx, val);
            }

            if step == 15 {
                sv.rebase();
                fv.rebase_directory();
            }

            // Spot-check point reads.
            for _ in 0..10 {
                let idx = rng.next_usize(dim);
                let exp = dv.get(idx);
                assert_close("SingleBase::get", sv.get(idx) as f64, exp as f64, 1e-5, 1e-5);
                assert_eq!(av.get(idx), exp);
                assert_close("Fractal::get", fv.get(idx) as f64, exp as f64, 1e-5, 1e-5);
            }

            d_vers.push(dv);
            s_vers.push(sv);
            a_vers.push(av);
            f_vers.push(fv);
        }

        // Exhaustive all-pairs verification across every version pair (i, j).
        for i in 0..d_vers.len() {
            let exp_n = d_vers[i].norm_sq();
            assert_close("SingleBase::norm_sq", s_vers[i].norm_sq(), exp_n, 1e-5, 1e-4);
            assert_close("APT::norm_sq", a_vers[i].norm_sq(), exp_n, 1e-6, 1e-5);
            assert_close("Fractal::norm_sq", f_vers[i].norm_sq(), exp_n, 1e-5, 1e-4);

            for j in 0..d_vers.len() {
                let exp_dot = d_vers[i].dot(&d_vers[j]);
                let exp_l2 = d_vers[i].distance_squared(&d_vers[j]);
                let exp_cos = d_vers[i].cosine(&d_vers[j]);

                assert_close("SingleBase::dot", s_vers[i].dot(&s_vers[j]), exp_dot, 1e-5, 1e-4);
                assert_close("APT::dot", a_vers[i].dot(&a_vers[j]), exp_dot, 1e-6, 1e-5);
                assert_close("Fractal::dot", f_vers[i].dot(&f_vers[j]), exp_dot, 1e-5, 1e-4);

                assert_close(
                    "SingleBase::l2",
                    s_vers[i].distance_squared(&s_vers[j]),
                    exp_l2,
                    1e-5,
                    1e-4,
                );
                assert_close(
                    "APT::l2",
                    a_vers[i].distance_squared(&a_vers[j]),
                    exp_l2,
                    1e-6,
                    1e-5,
                );
                assert_close(
                    "Fractal::l2",
                    f_vers[i].distance_squared(&f_vers[j]),
                    exp_l2,
                    1e-5,
                    1e-4,
                );

                assert_close(
                    "Fractal::cosine",
                    f_vers[i].cosine(&f_vers[j]),
                    exp_cos,
                    1e-5,
                    1e-5,
                );
            }
        }
    }
}

#[test]
fn cancellation_stress_large_base_tiny_delta() {
    // ||S||^2 ~ 1_000_000 while deltas are ~ 1e-3.
    // Verifies f64 metadata accumulation avoids catastrophic cancellation.
    let dim = 1_000_000;
    let base = vec![1.0f32; dim];

    let mut da = DenseVec::from_slice(&base);
    let mut db = DenseVec::from_slice(&base);
    let mut fa = FractalDelta::from_slice(&base);
    let mut fb = FractalDelta::from_slice(&base);

    for i in 0..50 {
        let idx = i * 7919;
        da.set(idx, 1.0 + 1e-3);
        fa.set(idx, 1.0 + 1e-3);
    }
    for i in 25..75 {
        let idx = i * 7919;
        db.set(idx, 1.0 - 1e-3);
        fb.set(idx, 1.0 - 1e-3);
    }

    let exp_dot = da.dot(&db);
    let got_dot = fa.dot(&fb);
    let exp_l2 = da.distance_squared(&db);
    let got_l2 = fa.distance_squared(&fb);

    assert_close("cancellation dot", got_dot, exp_dot, 1e-9, 1e-6);
    // L2 never even touches ||S||^2 so accuracy is extremely high!
    assert_close("cancellation l2", got_l2, exp_l2, 1e-6, 1e-12);
}
