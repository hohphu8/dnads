use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::fractal::{FractalConfig, FractalDelta};
use dnads::single_base::SingleBaseDelta;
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
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() & 0xFFFF) as f32 / 65536.0;
        bits * 2.0 - 1.0
    }
}

/// Adaptive benchmark returning (median_ns, p95_ns, last_result).
fn bench_adaptive<F: FnMut() -> f64>(target_sample: Duration, samples: usize, mut f: F) -> (f64, f64, f64) {
    // Warmup & calibrate iterations per sample
    black_box(f());
    let t0 = Instant::now();
    let mut last = black_box(f());
    let one = t0.elapsed().as_nanos().max(1) as u64;
    let target_ns = target_sample.as_nanos() as u64;
    let iters = (target_ns / one).clamp(1, 50_000) as usize;

    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..iters {
            last = black_box(f());
        }
        let ns_per_op = start.elapsed().as_nanos() as f64 / iters as f64;
        timings.push(ns_per_op);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = timings[samples / 2];
    let p95 = timings[(samples * 95 / 100).min(samples - 1)];
    (med, p95, last)
}

/// Thrash L3 cache (6 MiB on i5-10210U) by streaming through a 24 MiB buffer.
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

fn fmt_mb(bytes: usize) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

/// Generate `count` unique-ish indices according to spatial distribution.
fn gen_indices(rng: &mut Rng, dim: usize, count: usize, dist: &str, seed_offset: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(count);
    match dist {
        "uniform" => {
            // Stride-permuted coprime stepping + jitter guarantees distinct keys without O(N) shuffle.
            let stride = 2654435761usize | 1;
            let base = (rng.next_usize(dim) + seed_offset) % dim;
            for i in 0..count {
                out.push((base.wrapping_add(i.wrapping_mul(stride))) % dim);
            }
        }
        "clustered" => {
            // Concentrate edits into contiguous blocks of ~512 indices.
            let block_size = 512usize;
            let mut written = 0;
            while written < count {
                let start = rng.next_usize(dim - block_size);
                let take = (count - written).min(block_size);
                for j in 0..take {
                    out.push(start + j);
                }
                written += take;
            }
        }
        "zipf" => {
            // Approximate Zipf(s ~ 1.1) over [0, dim) using inverse power transform.
            // Uses a bitset-like rejection cap for high counts to maintain desired unique edit count.
            let mut seen = vec![false; dim];
            let mut attempts = 0usize;
            while out.len() < count && attempts < count * 8 + 10_000 {
                attempts += 1;
                let u = rng.next_f64().max(1e-12);
                // P(X >= k) ~ k^(-0.9) => k ~ u^(-1/0.9) - 1
                let raw = (u.powf(-1.1) - 1.0) as usize;
                let idx = (raw + seed_offset) % dim;
                if !seen[idx] {
                    seen[idx] = true;
                    out.push(idx);
                }
            }
            // Top up linearly from hot region if needed for very high drift (20-50%).
            let mut cursor = seed_offset % dim;
            while out.len() < count {
                if !seen[cursor] {
                    seen[cursor] = true;
                    out.push(cursor);
                }
                cursor = (cursor + 1) % dim;
            }
        }
        _ => unreachable!(),
    }
    out
}

fn part1_apt_sweep(base: &[f32]) {
    let dim = base.len();
    println!("==========================================================================================");
    println!(" [PART 1] APT Baseline Tuning Sweep (N = {dim}, AVX2/native)");
    println!("==========================================================================================");

    let configs = [
        ("APT(B=16, L=64) ", AptConfig { branch_bits: 4, leaf_bits: 6 }),
        ("APT(B=32, L=64) ", AptConfig { branch_bits: 5, leaf_bits: 6 }),
        ("APT(B=32, L=256)", AptConfig { branch_bits: 5, leaf_bits: 8 }),
        ("APT(B=64, L=1024)", AptConfig { branch_bits: 6, leaf_bits: 10 }),
    ];

    let mut rng = Rng::new(101);
    let w1_a: Vec<(usize, f32)> = (0..10).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
    let w1_b: Vec<(usize, f32)> = (0..20_000).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
    let w2_a: Vec<(usize, f32)> = (0..500).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
    let w2_b: Vec<(usize, f32)> = (0..500).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
    let w3_ops: Vec<Vec<(usize, f32)>> = (0..200)
        .map(|_| (0..10).map(|_| (rng.next_usize(dim), rng.next_f32())).collect())
        .collect();
    let w5_a: Vec<(usize, f32)> = (0..dim).step_by(2).map(|i| (i, rng.next_f32())).collect();
    let w5_b: Vec<(usize, f32)> = (1..dim).step_by(2).map(|i| (i, rng.next_f32())).collect();

    println!(
        "  {:<18} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>9}",
        "Structure", "W1 dot", "W2 dot", "W3 query", "W5 dot", "W3 RAM", "W3 build"
    );
    println!("  {}", "-".repeat(88));

    // DenseVec row
    {
        let d0 = DenseVec::from_slice(base);
        let (mut da, mut db) = (d0.fork(), d0.fork());
        for &(i, v) in &w1_a { da.set(i, v); }
        for &(i, v) in &w1_b { db.set(i, v); }
        let (w1_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&da).dot(black_box(&db)));

        let (mut da5, mut db5) = (d0.fork(), d0.fork());
        for &(i, v) in &w5_a { da5.set(i, v); }
        for &(i, v) in &w5_b { db5.set(i, v); }
        let (w5_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&da5).dot(black_box(&db5)));

        println!(
            "  {:<18} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>9}",
            "DenseVec",
            fmt_ns(w1_ns),
            fmt_ns(w1_ns),
            fmt_ns(w1_ns),
            fmt_ns(w5_ns),
            fmt_mb(201 * dim * 4),
            "N/A"
        );
    }

    for (name, cfg) in configs {
        let root = AugmentedPersistentTree::from_slice_with_config(base, cfg);

        let (mut a1, mut b1) = (root.fork(), root.fork());
        for &(i, v) in &w1_a { a1.set(i, v); }
        for &(i, v) in &w1_b { b1.set(i, v); }
        let (w1_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&a1).dot(black_box(&b1)));

        let (mut a2, mut b2) = (root.fork(), root.fork());
        for &(i, v) in &w2_a { a2.set(i, v); }
        for &(i, v) in &w2_b { b2.set(i, v); }
        let (w2_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&a2).dot(black_box(&b2)));

        let t0 = Instant::now();
        let mut chain = vec![root.fork()];
        for step in &w3_ops {
            let mut v = chain.last().unwrap().fork();
            for &(i, val) in step { v.set(i, val); }
            chain.push(v);
        }
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let refs: Vec<&AugmentedPersistentTree> = chain.iter().collect();
        let ram = AugmentedPersistentTree::total_unique_bytes(&refs);
        let (w3_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || {
            black_box(&chain[10]).dot(black_box(&chain[195]))
        });

        let (mut a5, mut b5) = (root.fork(), root.fork());
        for &(i, v) in &w5_a { a5.set(i, v); }
        for &(i, v) in &w5_b { b5.set(i, v); }
        let (w5_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&a5).dot(black_box(&b5)));

        println!(
            "  {:<18} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>7.2}ms",
            name,
            fmt_ns(w1_ns),
            fmt_ns(w2_ns),
            fmt_ns(w3_ns),
            fmt_ns(w5_ns),
            fmt_mb(ram),
            build_ms
        );
    }

    // FractalDelta row
    {
        let root = FractalDelta::from_slice(base);
        let (mut a1, mut b1) = (root.fork(), root.fork());
        for &(i, v) in &w1_a { a1.set(i, v); }
        for &(i, v) in &w1_b { b1.set(i, v); }
        let (w1_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&a1).dot(black_box(&b1)));

        let (mut a2, mut b2) = (root.fork(), root.fork());
        for &(i, v) in &w2_a { a2.set(i, v); }
        for &(i, v) in &w2_b { b2.set(i, v); }
        let (w2_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&a2).dot(black_box(&b2)));

        let t0 = Instant::now();
        let mut chain = vec![root.fork()];
        for step in &w3_ops {
            let mut v = chain.last().unwrap().fork();
            for &(i, val) in step { v.set(i, val); }
            chain.push(v);
        }
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let refs: Vec<&FractalDelta> = chain.iter().collect();
        let ram = FractalDelta::total_unique_bytes(&refs);
        let (w3_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || {
            black_box(&chain[10]).dot(black_box(&chain[195]))
        });

        let (mut a5, mut b5) = (root.fork(), root.fork());
        for &(i, v) in &w5_a { a5.set(i, v); }
        for &(i, v) in &w5_b { b5.set(i, v); }
        let (w5_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || black_box(&a5).dot(black_box(&b5)));

        println!(
            "  {:<18} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>7.2}ms",
            "FractalDelta (CK3)",
            fmt_ns(w1_ns),
            fmt_ns(w2_ns),
            fmt_ns(w3_ns),
            fmt_ns(w5_ns),
            fmt_mb(ram),
            build_ms
        );
    }
    println!();
}

fn part2_cold_cache_audit(dim: usize) {
    println!("==========================================================================================");
    println!(" [PART 2] Hot-Cache vs Cold-Cache (> LLC = 6 MiB) Multi-Pair Anti-Hoisting Audit");
    println!("==========================================================================================");
    println!("  Pool: 16 distinct 4 MiB bases (64 MiB > 10x LLC) + 24 MiB LLC flush between cold batches\n");

    let pool_n = 16usize;
    let mut rng = Rng::new(777);
    let mut llc_buf = vec![0u64; 3 * 1024 * 1024]; // 24 MiB

    // Build 16 independent bases so nothing stays resident in L1/L2/L3 across pairs!
    let mut apt_w1 = Vec::with_capacity(pool_n);
    let mut sbd_w1 = Vec::with_capacity(pool_n);
    let mut frc_w1 = Vec::with_capacity(pool_n);

    let mut apt_w4 = Vec::with_capacity(pool_n);
    let mut sbd_w4 = Vec::with_capacity(pool_n);
    let mut frc_w4 = Vec::with_capacity(pool_n);

    let best_apt_cfg = AptConfig { branch_bits: 5, leaf_bits: 8 }; // B=32, L=256

    for p in 0..pool_n {
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let ab = AugmentedPersistentTree::from_slice_with_config(&base, best_apt_cfg);
        let sb = SingleBaseDelta::from_slice(&base);
        let fb = FractalDelta::from_slice(&base);

        // W1 pair for pool p: 10 vs 20,000
        let (mut aa, mut ab2) = (ab.fork(), ab.fork());
        let (mut sa, mut sb2) = (sb.fork(), sb.fork());
        let (mut fa, mut fb2) = (fb.fork(), fb.fork());
        for _ in 0..10 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            aa.set(idx, v); sa.set(idx, v); fa.set(idx, v);
        }
        for _ in 0..20_000 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            ab2.set(idx, v); sb2.set(idx, v); fb2.set(idx, v);
        }
        apt_w1.push((aa, ab2));
        sbd_w1.push((sa, sb2));
        frc_w1.push((fa, fb2));

        // W4 pair for pool p: 500 hotspot edits in 2 chunks vs 20 scattered + 1 hotspot hit
        let (mut aa4, mut ab4) = (ab.fork(), ab.fork());
        let (mut sa4, mut sb4) = (sb.fork(), sb.fork());
        let (mut fa4, mut fb4) = (fb.fork(), fb.fork());
        let hot_chunk = (p * 11) % (dim / 4096 - 2);
        let base0 = hot_chunk * 4096;
        let base1 = (hot_chunk + 1) * 4096;
        for i in 0..250 {
            let i0 = base0 + i * 13;
            let i1 = base1 + i * 13;
            let v0 = rng.next_f32();
            let v1 = rng.next_f32();
            aa4.set(i0, v0); sa4.set(i0, v0); fa4.set(i0, v0);
            aa4.set(i1, v1); sa4.set(i1, v1); fa4.set(i1, v1);
        }
        let vh = rng.next_f32();
        ab4.set(base0 + 13, vh); sb4.set(base0 + 13, vh); fb4.set(base0 + 13, vh);
        for _ in 0..19 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            ab4.set(idx, v); sb4.set(idx, v); fb4.set(idx, v);
        }
        apt_w4.push((aa4, ab4));
        sbd_w4.push((sa4, sb4));
        frc_w4.push((fa4, fb4));
    }

    let measure_cold = |flush: &mut Vec<u64>, mut run_one: Box<dyn FnMut(usize) -> f64>| -> (f64, f64) {
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            flush_llc(flush);
            let t0 = Instant::now();
            let mut sum = 0.0;
            for p in 0..pool_n {
                sum += black_box(run_one(black_box(p)));
            }
            black_box(sum);
            samples.push(t0.elapsed().as_nanos() as f64 / pool_n as f64);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (samples[4], samples[8])
    };

    // W1 Hot vs Cold
    let (apt_w1_hot, _, _) = bench_adaptive(Duration::from_millis(8), 9, || {
        black_box(&apt_w1[0].0).dot(black_box(&apt_w1[0].1))
    });
    let (sbd_w1_hot, _, _) = bench_adaptive(Duration::from_millis(8), 9, || {
        black_box(&sbd_w1[0].0).dot(black_box(&sbd_w1[0].1))
    });
    let (frc_w1_hot, _, _) = bench_adaptive(Duration::from_millis(8), 9, || {
        black_box(&frc_w1[0].0).dot(black_box(&frc_w1[0].1))
    });

    let (apt_w1_cold, apt_w1_p95) = measure_cold(&mut llc_buf, Box::new(|p| black_box(&apt_w1[p].0).dot(black_box(&apt_w1[p].1))));
    let (sbd_w1_cold, sbd_w1_p95) = measure_cold(&mut llc_buf, Box::new(|p| black_box(&sbd_w1[p].0).dot(black_box(&sbd_w1[p].1))));
    let (frc_w1_cold, frc_w1_p95) = measure_cold(&mut llc_buf, Box::new(|p| black_box(&frc_w1[p].0).dot(black_box(&frc_w1[p].1))));

    println!("  [W1 Asymmetric 10 vs 20k]      | Hot med   | Cold med  | Cold p95  | Cold vs APT");
    println!("    APT(B=32, L=256)             | {:>9} | {:>9} | {:>9} |     1.0x", fmt_ns(apt_w1_hot), fmt_ns(apt_w1_cold), fmt_ns(apt_w1_p95));
    println!("    SingleBaseDelta (CK1)        | {:>9} | {:>9} | {:>9} | {:7.1}x", fmt_ns(sbd_w1_hot), fmt_ns(sbd_w1_cold), fmt_ns(sbd_w1_p95), apt_w1_cold / sbd_w1_cold);
    println!("    FractalDelta (CK3)           | {:>9} | {:>9} | {:>9} | {:7.1}x", fmt_ns(frc_w1_hot), fmt_ns(frc_w1_cold), fmt_ns(frc_w1_p95), apt_w1_cold / frc_w1_cold);

    // W4 Hot vs Cold
    let (apt_w4_hot, _, _) = bench_adaptive(Duration::from_millis(8), 9, || {
        black_box(&apt_w4[0].0).dot(black_box(&apt_w4[0].1))
    });
    let (sbd_w4_hot, _, _) = bench_adaptive(Duration::from_millis(8), 9, || {
        black_box(&sbd_w4[0].0).dot(black_box(&sbd_w4[0].1))
    });
    let (frc_w4_hot, _, _) = bench_adaptive(Duration::from_millis(8), 9, || {
        black_box(&frc_w4[0].0).dot(black_box(&frc_w4[0].1))
    });

    let (apt_w4_cold, apt_w4_p95) = measure_cold(&mut llc_buf, Box::new(|p| black_box(&apt_w4[p].0).dot(black_box(&apt_w4[p].1))));
    let (sbd_w4_cold, sbd_w4_p95) = measure_cold(&mut llc_buf, Box::new(|p| black_box(&sbd_w4[p].0).dot(black_box(&sbd_w4[p].1))));
    let (frc_w4_cold, frc_w4_p95) = measure_cold(&mut llc_buf, Box::new(|p| black_box(&frc_w4[p].0).dot(black_box(&frc_w4[p].1))));

    println!("\n  [W4 Local Hotspot + Rebase]    | Hot med   | Cold med  | Cold p95  | Cold vs APT");
    println!("    APT(B=32, L=256)             | {:>9} | {:>9} | {:>9} |     1.0x", fmt_ns(apt_w4_hot), fmt_ns(apt_w4_cold), fmt_ns(apt_w4_p95));
    println!("    SingleBaseDelta (CK1)        | {:>9} | {:>9} | {:>9} | {:7.1}x", fmt_ns(sbd_w4_hot), fmt_ns(sbd_w4_cold), fmt_ns(sbd_w4_p95), apt_w4_cold / sbd_w4_cold);
    println!("    FractalDelta (CK3)           | {:>9} | {:>9} | {:>9} | {:7.1}x", fmt_ns(frc_w4_hot), fmt_ns(frc_w4_cold), fmt_ns(frc_w4_p95), apt_w4_cold / frc_w4_cold);
    println!();
}

fn part3_frontier_matrix(base: &[f32]) {
    let dim = base.len();
    println!("==========================================================================================");
    println!(" [PART 3] 7x7 Drift Performance Frontier (245 cells across 5 regimes, N = {dim})");
    println!("==========================================================================================");
    println!("  Legend: F = FractalDelta (CK3), S = SingleBaseDelta (CK1), A = APT(B=32,L=256), D = DenseVec\n");

    let drifts: [(usize, &str); 7] = [
        (10, "0.001%"),
        (100, "0.01%"),
        (1_000, "0.1%"),
        (10_000, "1%"),
        (50_000, "5%"),
        (200_000, "20%"),
        (500_000, "50%"),
    ];

    let regimes: [(&str, &str, f64); 5] = [
        ("uniform_ov0", "uniform", 0.0),
        ("uniform_ov50", "uniform", 0.5),
        ("uniform_ov100", "uniform", 1.0),
        ("clustered_ov50", "clustered", 0.5),
        ("zipf_ov50", "zipf", 0.5),
    ];

    fs::create_dir_all("results").expect("create results dir");
    let file = File::create("results/ck35_frontier.csv").expect("create csv");
    let mut csv = BufWriter::new(file);
    writeln!(
        csv,
        "regime,drift_a,drift_b,dense_ns,apt_ns,single_ns,fractal_ns,winner,fractal_vs_apt,fractal_vs_dense"
    )
    .unwrap();

    let best_apt_cfg = AptConfig { branch_bits: 5, leaf_bits: 8 };
    let dense_base = DenseVec::from_slice(base);
    let apt_base = AugmentedPersistentTree::from_slice_with_config(base, best_apt_cfg);
    let single_base = SingleBaseDelta::from_slice(base);
    let frac_base = FractalDelta::from_slice_with_config(base, FractalConfig::default());

    // Measure DenseVec dot once (independent of drift!)
    let d_a0 = dense_base.fork();
    let d_b0 = dense_base.fork();
    let (dense_ns, _, _) = bench_adaptive(Duration::from_millis(8), 7, || {
        black_box(&d_a0).dot(black_box(&d_b0))
    });

    let mut total_cells = 0usize;
    let mut f_beats_apt = 0usize;
    let mut f_beats_dense = 0usize;
    let mut f_wins_overall = 0usize;
    let mut s_wins_overall = 0usize;
    let mut d_wins_overall = 0usize;
    let mut a_wins_overall = 0usize;
    let mut f_or_s_wins = 0usize;

    let mut rng = Rng::new(2026);

    for &(regime_name, dist, overlap) in &regimes {
        // Generate max-length (500k) index sequences for A and B with target overlap.
        let max_k = drifts.last().unwrap().0;
        let idx_a_all = gen_indices(&mut rng, dim, max_k, dist, 13);
        let idx_b_disjoint = gen_indices(&mut rng, dim, max_k, dist, 500_017);

        let vals_a: Vec<f32> = (0..max_k).map(|_| rng.next_f32()).collect();
        let vals_b: Vec<f32> = (0..max_k).map(|_| rng.next_f32()).collect();

        // Build 7 versions for A and 7 versions for B (each drift level)
        let mut apt_a = Vec::with_capacity(7);
        let mut sbd_a = Vec::with_capacity(7);
        let mut frc_a = Vec::with_capacity(7);

        for &(k, _) in &drifts {
            let mut aa = apt_base.fork();
            let mut sa = single_base.fork();
            let mut fa = frac_base.fork();
            for t in 0..k {
                let idx = idx_a_all[t];
                let v = vals_a[t];
                aa.set(idx, v);
                sa.set(idx, v);
                fa.set(idx, v);
            }
            apt_a.push(aa);
            sbd_a.push(sa);
            frc_a.push(fa);
        }

        let mut apt_b = Vec::with_capacity(7);
        let mut sbd_b = Vec::with_capacity(7);
        let mut frc_b = Vec::with_capacity(7);

        for &(k, _) in &drifts {
            let mut ab = apt_base.fork();
            let mut sb = single_base.fork();
            let mut fb = frac_base.fork();
            let ov_k = ((k as f64) * overlap).round() as usize;
            for t in 0..ov_k {
                let idx = idx_a_all[t];
                let v = vals_b[t];
                ab.set(idx, v);
                sb.set(idx, v);
                fb.set(idx, v);
            }
            for t in ov_k..k {
                let idx = idx_b_disjoint[t];
                let v = vals_b[t];
                ab.set(idx, v);
                sb.set(idx, v);
                fb.set(idx, v);
            }
            apt_b.push(ab);
            sbd_b.push(sb);
            frc_b.push(fb);
        }

        println!("  --- Regime: {regime_name} (Winner | Fractal vs APT speedup) ---");
        print!("  {:>7} |", "a \\ b");
        for &(_, lbl) in &drifts {
            print!(" {:>10} |", lbl);
        }
        println!();

        for (i, &(ka, lbl_a)) in drifts.iter().enumerate() {
            print!("  {:>7} |", lbl_a);
            for (j, &(kb, _)) in drifts.iter().enumerate() {
                let target = Duration::from_millis(3);
                let (apt_ns, _, _) = bench_adaptive(target, 5, || {
                    black_box(&apt_a[i]).dot(black_box(&apt_b[j]))
                });
                let (sbd_ns, _, _) = bench_adaptive(target, 5, || {
                    black_box(&sbd_a[i]).dot(black_box(&sbd_b[j]))
                });
                let (frc_ns, _, _) = bench_adaptive(target, 5, || {
                    black_box(&frc_a[i]).dot(black_box(&frc_b[j]))
                });

                let mut best_ns = dense_ns;
                let mut winner = 'D';
                if apt_ns < best_ns { best_ns = apt_ns; winner = 'A'; }
                if sbd_ns < best_ns { best_ns = sbd_ns; winner = 'S'; }
                if frc_ns < best_ns { winner = 'F'; }

                total_cells += 1;
                if frc_ns < apt_ns { f_beats_apt += 1; }
                if frc_ns < dense_ns { f_beats_dense += 1; }
                match winner {
                    'F' => { f_wins_overall += 1; f_or_s_wins += 1; }
                    'S' => { s_wins_overall += 1; f_or_s_wins += 1; }
                    'A' => a_wins_overall += 1,
                    'D' => d_wins_overall += 1,
                    _ => {}
                }

                let sp_apt = apt_ns / frc_ns;
                let sp_dense = dense_ns / frc_ns;

                writeln!(
                    csv,
                    "{regime_name},{ka},{kb},{dense_ns:.2},{apt_ns:.2},{sbd_ns:.2},{frc_ns:.2},{winner},{sp_apt:.2},{sp_dense:.2}"
                )
                .unwrap();

                let cell = if sp_apt >= 100.0 {
                    format!("{winner} {:6.0}x", sp_apt)
                } else {
                    format!("{winner} {:6.1}x", sp_apt)
                };
                print!(" {:>10} |", cell);
            }
            println!();
        }
        println!();
    }

    csv.flush().unwrap();
    println!("  [FRONTIER SUMMARY across {total_cells} cells]");
    println!("    FractalDelta beats APT(B=32,L=256) : {f_beats_apt}/{total_cells} ({:.1}%)", 100.0 * f_beats_apt as f64 / total_cells as f64);
    println!("    FractalDelta beats DenseVec        : {f_beats_dense}/{total_cells} ({:.1}%)", 100.0 * f_beats_dense as f64 / total_cells as f64);
    println!("    Overall fastest — Delta-Algebra (F+S): {f_or_s_wins}/{total_cells} (F={f_wins_overall}, S={s_wins_overall}) | Dense={d_wins_overall} | APT={a_wins_overall}");
    println!("    Raw CSV saved to: results/ck35_frontier.csv\n");
}

fn part4_microcost_and_numerical_drift(base: &[f32]) {
    let dim = base.len();
    println!("==========================================================================================");
    println!(" [PART 4] Fork/Set Micro-Costs & Long-Chain Numerical Floating-Point Drift Audit");
    println!("==========================================================================================");

    let mut rng = Rng::new(999);
    let best_apt_cfg = AptConfig { branch_bits: 5, leaf_bits: 8 };
    let apt_base = AugmentedPersistentTree::from_slice_with_config(base, best_apt_cfg);
    let sbd_base = SingleBaseDelta::from_slice(base);
    let frc_base = FractalDelta::from_slice(base);

    // Fork latency
    let (apt_fork, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        let f = black_box(&apt_base).fork();
        black_box(f.norm_sq())
    });
    let (sbd_fork, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        let f = black_box(&sbd_base).fork();
        black_box(f.norm_sq())
    });
    let (frc_fork, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        let f = black_box(&frc_base).fork();
        black_box(f.norm_sq())
    });

    // Unshared in-place set latency (after 500 existing edits)
    let mut apt_u = apt_base.fork();
    let mut sbd_u = sbd_base.fork();
    let mut frc_u = frc_base.fork();
    for _ in 0..500 {
        let idx = rng.next_usize(dim);
        let v = rng.next_f32();
        apt_u.set(idx, v); sbd_u.set(idx, v); frc_u.set(idx, v);
    }
    let mut k1 = 0usize;
    let (apt_set, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        k1 = (k1 + 7919) % dim;
        apt_u.set(black_box(k1), black_box(0.42));
        black_box(apt_u.norm_sq())
    });
    let mut k2 = 0usize;
    let (sbd_set, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        k2 = (k2 + 7919) % dim;
        sbd_u.set(black_box(k2), black_box(0.42));
        black_box(sbd_u.norm_sq())
    });
    let mut k3 = 0usize;
    let (frc_set, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        k3 = (k3 + 7919) % dim;
        frc_u.set(black_box(k3), black_box(0.42));
        black_box(frc_u.norm_sq())
    });

    // First CoW set after fork (from a version with 500 existing edits)
    let apt_snap = apt_u.fork();
    let sbd_snap = sbd_u.fork();
    let frc_snap = frc_u.fork();
    let (apt_cow, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        let mut c = black_box(&apt_snap).fork();
        c.set(black_box(12345), black_box(0.77));
        black_box(c.norm_sq())
    });
    let (sbd_cow, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        let mut c = black_box(&sbd_snap).fork();
        c.set(black_box(12345), black_box(0.77));
        black_box(c.norm_sq())
    });
    let (frc_cow, _, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        let mut c = black_box(&frc_snap).fork();
        c.set(black_box(12345), black_box(0.77));
        black_box(c.norm_sq())
    });

    println!("  [Write/Fork Micro-Costs (at 500 existing edits, N = {dim})]");
    println!("    Structure          |    fork() | unshared set() | CoW fork+set()");
    println!("    APT(B=32, L=256)   | {:>9} | {:>14} | {:>14}", fmt_ns(apt_fork), fmt_ns(apt_set), fmt_ns(apt_cow));
    println!("    SingleBaseDelta    | {:>9} | {:>14} | {:>14}", fmt_ns(sbd_fork), fmt_ns(sbd_set), fmt_ns(sbd_cow));
    println!("    FractalDelta (CK3) | {:>9} | {:>14} | {:>14}", fmt_ns(frc_fork), fmt_ns(frc_set), fmt_ns(frc_cow));

    // Numerical drift audit: 10^2 .. 10^6 repeated overwrites on 16 hot coordinates
    println!("\n  [Numerical Drift Audit: repeated overwrites on 16 hot coordinates vs fresh DenseVec oracle]");
    println!("    Overwrites | SingleBase rel_err | APT rel_err      | Fractal rel_err  | Fractal L2 rel_err");

    let mut d_a = DenseVec::from_slice(base);
    let mut a_a = apt_base.fork();
    let mut s_a = sbd_base.fork();
    let mut f_a = frc_base.fork();

    let mut d_b = DenseVec::from_slice(base);
    let mut a_b = apt_base.fork();
    let mut s_b = sbd_base.fork();
    let mut f_b = frc_base.fork();
    for i in 0..16 {
        let idx = i * 4096 + 7;
        let v = rng.next_f32();
        d_b.set(idx, v); a_b.set(idx, v); s_b.set(idx, v); f_b.set(idx, v);
    }

    let checkpoints = [100usize, 1_000, 10_000, 100_000, 1_000_000];
    let mut done = 0usize;
    for &cp in &checkpoints {
        while done < cp {
            let idx = (done % 16) * 4096 + 7;
            let v = rng.next_f32() * 10.0;
            d_a.set(idx, v);
            a_a.set(idx, v);
            s_a.set(idx, v);
            f_a.set(idx, v);
            done += 1;
        }
        // Recompute exact fresh oracle from dense slices
        let exact_dot = d_a.dot(&d_b);
        let exact_l2 = d_a.distance_squared(&d_b);

        let err_s = (s_a.dot(&s_b) - exact_dot).abs() / exact_dot.abs().max(1.0);
        let err_a = (a_a.dot(&a_b) - exact_dot).abs() / exact_dot.abs().max(1.0);
        let err_f = (f_a.dot(&f_b) - exact_dot).abs() / exact_dot.abs().max(1.0);
        let err_fl2 = (f_a.distance_squared(&f_b) - exact_l2).abs() / exact_l2.abs().max(1.0);
        println!(
            "    {:>10} | {:>18.3e} | {:>16.3e} | {:>16.3e} | {:>18.3e}",
            cp, err_s, err_a, err_f, err_fl2
        );
    }
    println!();
}

fn main() {
    let dim = 1_000_000usize;
    let mut rng = Rng::new(42);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    part1_apt_sweep(&base);
    part2_cold_cache_audit(dim);
    part3_frontier_matrix(&base);
    part4_microcost_and_numerical_drift(&base);
}
