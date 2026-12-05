//! CK4.5 Clean Latency Benchmark Binary (ZERO CountingAlloc / pure system allocator!)
//!
//! Benchmarks:
//! - Part A: Clean Fork & First CoW fork()+set() Latency (verifying < 1 us target cleanly)
//! - Part B: Clustered Double-Rebase Read-Amplification Test (eliminating CK3.5's 8x penalty)
//! - Part C: W1, W2, W4, W5 Hot & Cold (> 10x LLC) Regression Check vs CK4 PadBitmap16
//! - Part D: Multi-Scale Dimension Sweep: N = 10,000, 100,000, 1,000,000, 10,000,000

use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::fractal::FractalDelta;
use dnads::pad::FractalPadBitmap16;
use dnads::{AlgebraVec, DenseVec};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() & 0xFFFF) as f32 / 65536.0;
        bits * 2.0 - 1.0
    }
}

fn bench_adaptive<F: FnMut() -> f64>(
    target_sample: Duration,
    samples: usize,
    mut f: F,
) -> (f64, f64) {
    black_box(f());
    let t0 = Instant::now();
    black_box(f());
    let one = t0.elapsed().as_nanos().max(1) as u64;
    let iters = (target_sample.as_nanos() as u64 / one).clamp(1, 50_000) as usize;

    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        timings.push(start.elapsed().as_nanos() as f64 / iters as f64);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        timings[samples / 2],
        timings[(samples * 95 / 100).min(samples - 1)],
    )
}

fn flush_llc(buf: &mut [u64]) {
    let mut acc = 0u64;
    for chunk in buf.iter_mut().step_by(8) {
        *chunk = chunk.wrapping_add(1);
        acc ^= *chunk;
    }
    black_box(acc);
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 {
        format!("{:7.2}ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:7.2}us", ns / 1_000.0)
    } else {
        format!("{:7.1}ns", ns)
    }
}

fn gen_clustered(rng: &mut Rng, dim: usize, count: usize) -> Vec<usize> {
    let block = 512usize.min(dim);
    let mut out = Vec::with_capacity(count);
    let mut written = 0;
    while written < count {
        let start = if dim > block { rng.next_usize(dim - block) } else { 0 };
        let take = (count - written).min(block);
        for j in 0..take {
            out.push(start + j);
        }
        written += take;
    }
    out
}

fn part_a_cow_latency(base: &[f32]) {
    let dim = base.len();
    println!("==================================================================================================");
    println!(" [PART A] Clean Fork & CoW fork()+set() Latency (Pure System Allocator — NO CountingAlloc!)");
    println!("==================================================================================================");
    println!(
        "  {:<22} | {:>9} | {:>11} | {:>11} | {:>11} | {:>12}",
        "Structure", "fork()", "CoW @500", "CoW @2,000", "CoW @20,000", "Unshared set"
    );
    println!("  {}", "-".repeat(90));

    let mut rng = Rng::new(555);
    let edits_20k: Vec<(usize, f32)> = (0..20_000)
        .map(|_| (rng.next_usize(dim), rng.next_f32()))
        .collect();

    fn run_one<T: AlgebraVec>(name: &str, root: T, edits_20k: &[(usize, f32)], dim: usize) {
        let (fork_ns, _) = bench_adaptive(Duration::from_millis(6), 9, || {
            let f = black_box(&root).fork();
            black_box(f.norm_sq())
        });

        let mut v500 = root.fork();
        for &(i, val) in &edits_20k[..500] { v500.set(i, val); }
        let (cow500, _) = bench_adaptive(Duration::from_millis(6), 9, || {
            let mut c = black_box(&v500).fork();
            c.set(black_box(12345), black_box(0.77));
            black_box(c.norm_sq())
        });

        let mut v2k = root.fork();
        for &(i, val) in &edits_20k[..2_000] { v2k.set(i, val); }
        let (cow2k, _) = bench_adaptive(Duration::from_millis(6), 9, || {
            let mut c = black_box(&v2k).fork();
            c.set(black_box(12345), black_box(0.77));
            black_box(c.norm_sq())
        });

        let mut v20k = root.fork();
        for &(i, val) in edits_20k { v20k.set(i, val); }
        let (cow20k, _) = bench_adaptive(Duration::from_millis(6), 9, || {
            let mut c = black_box(&v20k).fork();
            c.set(black_box(12345), black_box(0.77));
            black_box(c.norm_sq())
        });

        let mut u = root.fork();
        for &(i, val) in &edits_20k[..500] { u.set(i, val); }
        let mut cursor = 0usize;
        let (uset, _) = bench_adaptive(Duration::from_millis(6), 9, || {
            cursor = (cursor + 7919) % dim;
            u.set(black_box(cursor), black_box(0.42));
            black_box(u.norm_sq())
        });

        println!(
            "  {:<22} | {:>9} | {:>11} | {:>11} | {:>11} | {:>12}",
            name,
            fmt_ns(fork_ns),
            fmt_ns(cow500),
            fmt_ns(cow2k),
            fmt_ns(cow20k),
            fmt_ns(uset),
        );
    }

    run_one("APT(B=16,L=64)", AugmentedPersistentTree::from_slice_with_config(base, AptConfig { branch_bits: 4, leaf_bits: 6 }), &edits_20k, dim);
    run_one("APT(B=32,L=256)", AugmentedPersistentTree::from_slice_with_config(base, AptConfig { branch_bits: 5, leaf_bits: 8 }), &edits_20k, dim);
    run_one("FractalDelta(CK3)", FractalDelta::from_slice(base), &edits_20k, dim);
    run_one("PadBitmap16(CK4 K4096)", FractalPadBitmap16::from_slice(base), &edits_20k, dim);
    run_one("Fixed K=1024 (Thin)", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::fixed_chunk(1024, 64)), &edits_20k, dim);
    run_one("Fixed K=256  (Thin)", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::fixed_chunk(256, 48)), &edits_20k, dim);
    run_one("AdaptiveRecursive", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::adaptive_recursive()), &edits_20k, dim);
    run_one("AdaptiveHysteresis", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::adaptive_hysteresis()), &edits_20k, dim);
    println!();
}

fn part_b_clustered_read_amp(base: &[f32]) {
    let dim = base.len();
    println!("==================================================================================================");
    println!(" [PART B] Clustered Double-Rebase Read-Amplification Test (512-elem blocks, 50% overlap, N=1M)");
    println!("==================================================================================================");
    println!(
        "  {:<22} | {:>11} | {:>11} | {:>11} | {:>11}",
        "Structure", "1K x 1K", "10K x 10K", "50K x 50K", "200K x 200K"
    );
    println!("  {}", "-".repeat(78));

    let mut rng = Rng::new(2026);
    let levels = [1_000usize, 10_000, 50_000, 200_000];
    let idx_a = gen_clustered(&mut rng, dim, 200_000);
    let idx_b_disj = gen_clustered(&mut rng, dim, 200_000);
    let vals_a: Vec<f32> = (0..200_000).map(|_| rng.next_f32()).collect();
    let vals_b: Vec<f32> = (0..200_000).map(|_| rng.next_f32()).collect();

    fn bench_levels<T: AlgebraVec>(
        name: &str,
        root: T,
        levels: &[usize],
        idx_a: &[usize],
        idx_b_disj: &[usize],
        vals_a: &[f32],
        vals_b: &[f32],
    ) {
        let mut res = Vec::with_capacity(levels.len());
        for &k in levels {
            let mut a = root.fork();
            let mut b = root.fork();
            for t in 0..k {
                a.set(idx_a[t], vals_a[t]);
            }
            let half = k / 2;
            for t in 0..half {
                b.set(idx_a[t], vals_b[t]);
            }
            for t in half..k {
                b.set(idx_b_disj[t], vals_b[t]);
            }
            let (ns, _) = bench_adaptive(Duration::from_millis(8), 7, || {
                black_box(&a).dot(black_box(&b))
            });
            res.push(ns);
        }
        println!(
            "  {:<22} | {:>11} | {:>11} | {:>11} | {:>11}",
            name,
            fmt_ns(res[0]),
            fmt_ns(res[1]),
            fmt_ns(res[2]),
            fmt_ns(res[3]),
        );
    }

    bench_levels("APT(B=32,L=256)", AugmentedPersistentTree::from_slice_with_config(base, AptConfig { branch_bits: 5, leaf_bits: 8 }), &levels, &idx_a, &idx_b_disj, &vals_a, &vals_b);
    bench_levels("PadBitmap16(CK4 K4096)", FractalPadBitmap16::from_slice(base), &levels, &idx_a, &idx_b_disj, &vals_a, &vals_b);
    bench_levels("Fixed K=1024 (Thin)", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::fixed_chunk(1024, 64)), &levels, &idx_a, &idx_b_disj, &vals_a, &vals_b);
    bench_levels("Fixed K=256  (Thin)", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::fixed_chunk(256, 48)), &levels, &idx_a, &idx_b_disj, &vals_a, &vals_b);
    bench_levels("AdaptiveRecursive", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::adaptive_recursive()), &levels, &idx_a, &idx_b_disj, &vals_a, &vals_b);
    bench_levels("AdaptiveHysteresis", AdaptiveFractal::from_slice_with_config(base, AdaptiveConfig::adaptive_hysteresis()), &levels, &idx_a, &idx_b_disj, &vals_a, &vals_b);
    println!();
}

fn part_c_workload_regression(dim: usize) {
    println!("==================================================================================================");
    println!(" [PART C] W1/W2/W4/W5 Regression Check vs CK4 PadBitmap16 (Hot & Cold > 10x LLC, N = {dim})");
    println!("==================================================================================================");

    let pool_n = 16usize;
    let mut rng = Rng::new(777);
    let mut llc_buf = vec![0u64; 3 * 1024 * 1024]; // 24 MiB

    let configs = [
        ("Fixed K=1024", AdaptiveConfig::fixed_chunk(1024, 64)),
        ("Fixed K=256", AdaptiveConfig::fixed_chunk(256, 48)),
        ("AdaptiveRecursive", AdaptiveConfig::adaptive_recursive()),
        ("AdaptiveHysteresis", AdaptiveConfig::adaptive_hysteresis()),
    ];

    // Pre-generate 16 bases and edit specs so all variants run identical ops.
    let bases: Vec<Vec<f32>> = (0..pool_n)
        .map(|_| (0..dim).map(|_| rng.next_f32()).collect())
        .collect();
    let w1_specs: Vec<(Vec<(usize, f32)>, Vec<(usize, f32)>)> = (0..pool_n)
        .map(|_| {
            let a = (0..10).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
            let b = (0..20_000).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
            (a, b)
        })
        .collect();
    let w2_specs: Vec<(Vec<(usize, f32)>, Vec<(usize, f32)>)> = (0..pool_n)
        .map(|_| {
            let mut a = Vec::with_capacity(500);
            let mut b = Vec::with_capacity(500);
            for _ in 0..100 {
                let idx = rng.next_usize(dim);
                a.push((idx, rng.next_f32()));
                b.push((idx, rng.next_f32()));
            }
            for _ in 0..400 {
                a.push((rng.next_usize(dim), rng.next_f32()));
                b.push((rng.next_usize(dim), rng.next_f32()));
            }
            (a, b)
        })
        .collect();
    let w4_specs: Vec<(Vec<(usize, f32)>, Vec<(usize, f32)>)> = (0..pool_n)
        .map(|p| {
            let mut a = Vec::with_capacity(500);
            let mut b = Vec::with_capacity(20);
            let hot = ((p * 11) % (dim / 4096 - 2)) * 4096;
            for i in 0..250 {
                a.push((hot + i * 13, rng.next_f32()));
                a.push((hot + 4096 + i * 13, rng.next_f32()));
            }
            b.push((hot + 13, rng.next_f32()));
            for _ in 0..19 {
                b.push((rng.next_usize(dim), rng.next_f32()));
            }
            (a, b)
        })
        .collect();
    let w5_a: Vec<(usize, f32)> = (0..dim).step_by(2).map(|i| (i, rng.next_f32())).collect();
    let w5_b: Vec<(usize, f32)> = (1..dim).step_by(2).map(|i| (i, rng.next_f32())).collect();

    println!(
        "  {:<22} | {:>8} {:>8} | {:>8} {:>8} | {:>8} {:>8} | {:>8}",
        "Structure", "W1 hot", "W1 cold", "W2 hot", "W2 cold", "W4 hot", "W4 cold", "W5 dot"
    );
    println!("  {}", "-".repeat(94));

    fn eval_structure<T: AlgebraVec>(
        name: &str,
        make: impl Fn(&[f32]) -> T,
        bases: &[Vec<f32>],
        w1: &[(Vec<(usize, f32)>, Vec<(usize, f32)>)],
        w2: &[(Vec<(usize, f32)>, Vec<(usize, f32)>)],
        w4: &[(Vec<(usize, f32)>, Vec<(usize, f32)>)],
        w5_a: &[(usize, f32)],
        w5_b: &[(usize, f32)],
        llc_buf: &mut Vec<u64>,
    ) -> [f64; 7] {
        let mut measure = |specs: &[(Vec<(usize, f32)>, Vec<(usize, f32)>)]| -> (f64, f64) {
            let mut pool = Vec::with_capacity(bases.len());
            for (b, (ea, eb)) in bases.iter().zip(specs.iter()) {
                let r = make(b);
                let mut a = r.fork();
                let mut vb = r.fork();
                for &(i, v) in ea { a.set(i, v); }
                for &(i, v) in eb { vb.set(i, v); }
                pool.push((a, vb));
            }
            let (hot, _) = bench_adaptive(Duration::from_millis(8), 9, || {
                black_box(&pool[0].0).dot(black_box(&pool[0].1))
            });
            let mut cold_s = Vec::with_capacity(7);
            for _ in 0..7 {
                flush_llc(llc_buf);
                let t0 = Instant::now();
                let mut acc = 0.0;
                for p in 0..pool.len() {
                    acc += black_box(black_box(&pool[p].0).dot(black_box(&pool[p].1)));
                }
                black_box(acc);
                cold_s.push(t0.elapsed().as_nanos() as f64 / pool.len() as f64);
            }
            cold_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (hot, cold_s[3])
        };

        let (w1h, w1c) = measure(w1);
        let (w2h, w2c) = measure(w2);
        let (w4h, w4c) = measure(w4);

        let r5 = make(&bases[0]);
        let (mut a5, mut b5) = (r5.fork(), r5.fork());
        for &(i, v) in w5_a { a5.set(i, v); }
        for &(i, v) in w5_b { b5.set(i, v); }
        let (w5d, _) = bench_adaptive(Duration::from_millis(8), 7, || {
            black_box(&a5).dot(black_box(&b5))
        });

        println!(
            "  {:<22} | {:>8} {:>8} | {:>8} {:>8} | {:>8} {:>8} | {:>8}",
            name,
            fmt_ns(w1h),
            fmt_ns(w1c),
            fmt_ns(w2h),
            fmt_ns(w2c),
            fmt_ns(w4h),
            fmt_ns(w4c),
            fmt_ns(w5d),
        );
        [w1h, w1c, w2h, w2c, w4h, w4c, w5d]
    }

    let ck4 = eval_structure("PadBitmap16(CK4)", |b| FractalPadBitmap16::from_slice(b), &bases, &w1_specs, &w2_specs, &w4_specs, &w5_a, &w5_b, &mut llc_buf);
    for (name, cfg) in configs {
        let cur = eval_structure(name, |b| AdaptiveFractal::from_slice_with_config(b, cfg), &bases, &w1_specs, &w2_specs, &w4_specs, &w5_a, &w5_b, &mut llc_buf);
        println!(
            "    -> vs CK4          |   {:.2}x    {:.2}x |   {:.2}x    {:.2}x |   {:.2}x    {:.2}x |   {:.2}x",
            cur[0]/ck4[0], cur[1]/ck4[1], cur[2]/ck4[2], cur[3]/ck4[3], cur[4]/ck4[4], cur[5]/ck4[5], cur[6]/ck4[6]
        );
    }
    // DenseVec W5 reference
    let d0 = DenseVec::from_slice(&bases[0]);
    let (mut da5, mut db5) = (d0.fork(), d0.fork());
    for &(i, v) in &w5_a { da5.set(i, v); }
    for &(i, v) in &w5_b { db5.set(i, v); }
    let (dw5, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&da5).dot(black_box(&db5)));
    println!("  DenseVec W5 reference  : {}\n", fmt_ns(dw5));
}

fn part_d_dimension_scaling() {
    println!("==================================================================================================");
    println!(" [PART D] Multi-Scale Dimension Sweep: N = 10K, 100K, 1M, 10M dims");
    println!("==================================================================================================");
    println!(
        "  {:>10} | {:<20} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Dim (N)", "Structure", "Asym dot", "Sym dot", "Clustered", "CoW @500"
    );
    println!("  {}", "-".repeat(86));

    fs::create_dir_all("results").expect("create results");
    let file = File::create("results/ck45_dim_scaling.csv").expect("create csv");
    let mut csv = BufWriter::new(file);
    writeln!(csv, "dim,structure,asym_dot_ns,sym_dot_ns,clustered_dot_ns,cow_ns").unwrap();

    let dims = [10_000usize, 100_000, 1_000_000, 10_000_000];
    let mut rng = Rng::new(31415);

    for &dim in &dims {
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

        // Scale edit counts proportionally (clamped for small N)
        let asym_a = (dim / 100_000).max(5);
        let asym_b = (dim / 50).min(50_000).max(200);
        let sym_k = (dim / 2_000).max(20).min(1_000);
        let clus_k = (dim / 100).max(512).min(20_000);
        let cow_k = 500.min(dim / 2);

        let e_aa: Vec<(usize, f32)> = (0..asym_a).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
        let e_ab: Vec<(usize, f32)> = (0..asym_b).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
        let e_sa: Vec<(usize, f32)> = (0..sym_k).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
        let e_sb: Vec<(usize, f32)> = (0..sym_k).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
        let c_idx_a = gen_clustered(&mut rng, dim, clus_k);
        let c_idx_b = gen_clustered(&mut rng, dim, clus_k);
        let c_va: Vec<f32> = (0..clus_k).map(|_| rng.next_f32()).collect();
        let c_vb: Vec<f32> = (0..clus_k).map(|_| rng.next_f32()).collect();
        let e_cow: Vec<(usize, f32)> = (0..cow_k).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();

        fn eval_dim<T: AlgebraVec>(
            dim: usize,
            name: &str,
            root: T,
            e_aa: &[(usize, f32)],
            e_ab: &[(usize, f32)],
            e_sa: &[(usize, f32)],
            e_sb: &[(usize, f32)],
            c_idx_a: &[usize],
            c_idx_b: &[usize],
            c_va: &[f32],
            c_vb: &[f32],
            e_cow: &[(usize, f32)],
            csv: &mut BufWriter<File>,
        ) {
            let (mut aa, mut ab) = (root.fork(), root.fork());
            for &(i, v) in e_aa { aa.set(i, v); }
            for &(i, v) in e_ab { ab.set(i, v); }
            let (asym_ns, _) = bench_adaptive(Duration::from_millis(6), 7, || black_box(&aa).dot(black_box(&ab)));

            let (mut sa, mut sb) = (root.fork(), root.fork());
            for &(i, v) in e_sa { sa.set(i, v); }
            for &(i, v) in e_sb { sb.set(i, v); }
            let (sym_ns, _) = bench_adaptive(Duration::from_millis(6), 7, || black_box(&sa).dot(black_box(&sb)));

            let (mut ca, mut cb) = (root.fork(), root.fork());
            let half = c_idx_a.len() / 2;
            for t in 0..c_idx_a.len() { ca.set(c_idx_a[t], c_va[t]); }
            for t in 0..half { cb.set(c_idx_a[t], c_vb[t]); }
            for t in half..c_idx_b.len() { cb.set(c_idx_b[t], c_vb[t]); }
            let (clus_ns, _) = bench_adaptive(Duration::from_millis(6), 7, || black_box(&ca).dot(black_box(&cb)));

            let mut vc = root.fork();
            for &(i, v) in e_cow { vc.set(i, v); }
            let target_idx = dim / 3;
            let (cow_ns, _) = bench_adaptive(Duration::from_millis(6), 7, || {
                let mut f = black_box(&vc).fork();
                f.set(black_box(target_idx), black_box(0.77));
                black_box(f.norm_sq())
            });

            println!(
                "  {:>10} | {:<20} | {:>10} | {:>10} | {:>10} | {:>10}",
                dim, name, fmt_ns(asym_ns), fmt_ns(sym_ns), fmt_ns(clus_ns), fmt_ns(cow_ns)
            );
            writeln!(csv, "{dim},{name},{asym_ns:.2},{sym_ns:.2},{clus_ns:.2},{cow_ns:.2}").unwrap();
        }

        eval_dim(dim, "DenseVec", DenseVec::from_slice(&base), &e_aa, &e_ab, &e_sa, &e_sb, &c_idx_a, &c_idx_b, &c_va, &c_vb, &e_cow, &mut csv);
        eval_dim(dim, "APT(B=32,L=256)", AugmentedPersistentTree::from_slice_with_config(&base, AptConfig { branch_bits: 5, leaf_bits: 8 }), &e_aa, &e_ab, &e_sa, &e_sb, &c_idx_a, &c_idx_b, &c_va, &c_vb, &e_cow, &mut csv);
        eval_dim(dim, "PadBitmap16(CK4)", FractalPadBitmap16::from_slice(&base), &e_aa, &e_ab, &e_sa, &e_sb, &c_idx_a, &c_idx_b, &c_va, &c_vb, &e_cow, &mut csv);
        eval_dim(dim, "AdaptiveHysteresis", AdaptiveFractal::from_slice_with_config(&base, AdaptiveConfig::adaptive_hysteresis()), &e_aa, &e_ab, &e_sa, &e_sb, &c_idx_a, &c_idx_b, &c_va, &c_vb, &e_cow, &mut csv);
        println!("  {}", "-".repeat(86));
    }
    csv.flush().unwrap();
}

fn main() {
    let dim = 1_000_000usize;
    let mut rng = Rng::new(42);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    part_a_cow_latency(&base);
    part_b_clustered_read_amp(&base);
    part_c_workload_regression(dim);
    part_d_dimension_scaling();
}
