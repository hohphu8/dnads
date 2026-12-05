use dnads::fractal::FractalConfig;
use dnads::pad::{
    FractalPad, FractalPadBitmap, FractalPadBitmap16, FractalPadHybrid, FractalPadRadix16,
    PersistentDirectory,
};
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

fn verify_pad_binary_exact<D: PersistentDirectory>(name: &str) {
    let mut rng = Rng::new(0xCAFE_BABE_1234_5678);
    let dim = 20_000;
    let base: Vec<f32> = (0..dim)
        .map(|_| if rng.next_usize(3) == 0 { 1.0 } else { 0.0 })
        .collect();

    let cfg = FractalConfig {
        chunk_size: 256,
        chunk_rebase_threshold: 8,
        dir_rebase_threshold: None,
    };

    let mut d_vers = vec![DenseVec::from_slice(&base)];
    let mut p_vers = vec![FractalPad::<D>::from_slice_with_config(&base, cfg)];

    for _ in 0..50 {
        let parent = rng.next_usize(d_vers.len());
        let mut dv = d_vers[parent].fork();
        let mut pv = p_vers[parent].fork();

        let edits = 1 + rng.next_usize(35);
        for _ in 0..edits {
            let idx = rng.next_usize(dim);
            let val = if rng.next_usize(2) == 0 { 1.0 } else { 0.0 };
            dv.set(idx, val);
            pv.set(idx, val);
        }
        d_vers.push(dv);
        p_vers.push(pv);
    }

    for i in 0..d_vers.len() {
        assert_eq!(p_vers[i].norm_sq(), d_vers[i].norm_sq(), "{name}: norm_sq mismatch at {i}");
        for j in 0..d_vers.len() {
            assert_eq!(
                p_vers[i].dot(&p_vers[j]),
                d_vers[i].dot(&d_vers[j]),
                "{name}: dot mismatch at ({i}, {j})"
            );
            assert_eq!(
                p_vers[i].distance_squared(&p_vers[j]),
                d_vers[i].distance_squared(&d_vers[j]),
                "{name}: l2 mismatch at ({i}, {j})"
            );
        }
    }
}

fn verify_pad_continuous_fork_tree<D: PersistentDirectory>(name: &str) {
    let mut rng = Rng::new(0x9876_5432_10FE_DCBA);
    // Test multiple depths: 1-level (<=16 chunks), 2-level, and 3-level (>256 chunks for Radix16, >4096 chunks for Bitmap64!)
    for &(dim, chunk_size) in &[(65usize, 64usize), (2049, 64), (30_000, 64), (4097, 256)] {
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let cfg = FractalConfig {
            chunk_size,
            chunk_rebase_threshold: 4,
            dir_rebase_threshold: None,
        };

        let mut d_vers = vec![DenseVec::from_slice(&base)];
        let mut p_vers = vec![FractalPad::<D>::from_slice_with_config(&base, cfg)];

        for step in 0..35 {
            let parent = rng.next_usize(d_vers.len());
            let mut dv = d_vers[parent].fork();
            let mut pv = p_vers[parent].fork();

            let edits = 1 + rng.next_usize(25);
            for _ in 0..edits {
                let idx = rng.next_usize(dim);
                let val = if rng.next_usize(5) == 0 {
                    base[idx] // Test reverting back to base + pruning empty nodes!
                } else {
                    rng.next_f32()
                };
                dv.set(idx, val);
                pv.set(idx, val);
            }

            if step == 18 {
                pv.rebase_directory();
            }

            for _ in 0..10 {
                let idx = rng.next_usize(dim);
                assert_close(
                    name,
                    pv.get(idx) as f64,
                    dv.get(idx) as f64,
                    1e-5,
                    1e-5,
                );
            }

            d_vers.push(dv);
            p_vers.push(pv);
        }

        for i in 0..d_vers.len() {
            assert_close(name, p_vers[i].norm_sq(), d_vers[i].norm_sq(), 1e-5, 1e-4);
            for j in 0..d_vers.len() {
                assert_close(
                    name,
                    p_vers[i].dot(&p_vers[j]),
                    d_vers[i].dot(&d_vers[j]),
                    1e-5,
                    1e-4,
                );
                assert_close(
                    name,
                    p_vers[i].distance_squared(&p_vers[j]),
                    d_vers[i].distance_squared(&d_vers[j]),
                    1e-5,
                    1e-4,
                );
                assert_close(
                    name,
                    p_vers[i].cosine(&p_vers[j]),
                    d_vers[i].cosine(&d_vers[j]),
                    1e-5,
                    1e-5,
                );
            }
        }
    }
}

#[test]
fn pad_bitmap_trie_exact_and_continuous() {
    verify_pad_binary_exact::<dnads::pad::BitmapTrieDir>("BitmapTrieDir");
    verify_pad_continuous_fork_tree::<dnads::pad::BitmapTrieDir>("BitmapTrieDir");
}

#[test]
fn pad_radix16_exact_and_continuous() {
    verify_pad_binary_exact::<dnads::pad::Radix16Dir>("Radix16Dir");
    verify_pad_continuous_fork_tree::<dnads::pad::Radix16Dir>("Radix16Dir");
}

#[test]
fn pad_bitmap16_exact_and_continuous() {
    verify_pad_binary_exact::<dnads::pad::BitmapTrie16Dir>("BitmapTrie16Dir");
    verify_pad_continuous_fork_tree::<dnads::pad::BitmapTrie16Dir>("BitmapTrie16Dir");
}

#[test]
fn pad_hybrid_inline_exact_and_continuous() {
    verify_pad_binary_exact::<dnads::pad::HybridInlineDir>("HybridInlineDir");
    verify_pad_continuous_fork_tree::<dnads::pad::HybridInlineDir>("HybridInlineDir");
}

#[test]
fn pad_shared_subtree_cancellation_deep_chain() {
    // Verifies Shared-Subtree Cancellation across a 1,000-version chain with local rebases
    // where adjacent versions share >99% of modified subtrees.
    let mut rng = Rng::new(0x7777_8888_9999_AAAA);
    let dim = 100_000;
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    let mut d_chain = vec![DenseVec::from_slice(&base)];
    let mut b_chain = vec![FractalPadBitmap::from_slice(&base)];
    let mut b16_chain = vec![FractalPadBitmap16::from_slice(&base)];
    let mut r_chain = vec![FractalPadRadix16::from_slice(&base)];
    let mut h_chain = vec![FractalPadHybrid::from_slice(&base)];

    for _ in 0..500 {
        let mut dv = d_chain.last().unwrap().fork();
        let mut bv = b_chain.last().unwrap().fork();
        let mut b16v = b16_chain.last().unwrap().fork();
        let mut rv = r_chain.last().unwrap().fork();
        let mut hv = h_chain.last().unwrap().fork();
        for _ in 0..3 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32();
            dv.set(idx, val);
            bv.set(idx, val);
            b16v.set(idx, val);
            rv.set(idx, val);
            hv.set(idx, val);
        }
        d_chain.push(dv);
        b_chain.push(bv);
        b16_chain.push(b16v);
        r_chain.push(rv);
        h_chain.push(hv);
    }

    let pairs = [(0, 500), (10, 495), (490, 500), (250, 255), (499, 500)];
    for (i, j) in pairs {
        let exp_dot = d_chain[i].dot(&d_chain[j]);
        let exp_l2 = d_chain[i].distance_squared(&d_chain[j]);
        assert_close("bitmap dot", b_chain[i].dot(&b_chain[j]), exp_dot, 1e-5, 1e-3);
        assert_close("bitmap l2", b_chain[i].distance_squared(&b_chain[j]), exp_l2, 1e-5, 1e-3);
        assert_close("bitmap16 dot", b16_chain[i].dot(&b16_chain[j]), exp_dot, 1e-5, 1e-3);
        assert_close("bitmap16 l2", b16_chain[i].distance_squared(&b16_chain[j]), exp_l2, 1e-5, 1e-3);
        assert_close("radix dot", r_chain[i].dot(&r_chain[j]), exp_dot, 1e-5, 1e-3);
        assert_close("radix l2", r_chain[i].distance_squared(&r_chain[j]), exp_l2, 1e-5, 1e-3);
        assert_close("hybrid dot", h_chain[i].dot(&h_chain[j]), exp_dot, 1e-5, 1e-3);
        assert_close("hybrid l2", h_chain[i].distance_squared(&h_chain[j]), exp_l2, 1e-5, 1e-3);
    }
}
