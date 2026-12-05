//! CK8 Latency Benchmark (Pure System Allocator — NO CountingAlloc!)
//!
//! 1. CK8-A (`DenseOverlay` / `AdaptiveV2`) vs `DenseVec`, `APT(16,64)`, `AdaptiveFractal (CK4.5)`
//!    on REAL Redis Git token evolution (`data/redis_tokens.dat`, 500 commits, N=38,529, 37% drift).
//! 2. CK8-B (`LineageBridge` Multi-Hop Sparse LCA) vs `DenseVec` & `CK5 BridgeRegistry`
//!    across 1, 2, 3, 5, 10, 15, 20 hops + 8-hop cousin LCA on N=1,000,000.

use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::time::{Duration, Instant};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::bridge::BridgeRegistry;
use dnads::lineage::LineageBridge;
use dnads::{AlgebraVec, DenseVec};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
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
    fn next_usize(&mut self, b: usize) -> usize { (self.next_u64() as usize) % b }
    #[inline]
    fn next_f32(&mut self) -> f32 { ((self.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0 }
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

fn bench_median<F: FnMut() -> f64>(target: Duration, samples: usize, mut f: F) -> f64 {
    black_box(f());
    let t0 = Instant::now();
    black_box(f());
    let one = t0.elapsed().as_nanos().max(1) as u64;
    let iters = (target.as_nanos() as u64 / one).clamp(1, 20_000) as usize;
    let mut ts = Vec::with_capacity(samples);
    for _ in 0..samples {
        let s = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        ts.push(s.elapsed().as_nanos() as f64 / iters as f64);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[samples / 2]
}

struct Dataset {
    dim: usize,
    base: Vec<f32>,
    steps: Vec<(usize, Vec<(usize, f32)>)>,
}

fn load_git_dataset(path: &str) -> Dataset {
    let f = File::open(path).expect("open git dataset");
    let mut lines = BufReader::new(f).lines();
    let header = lines.next().unwrap().unwrap();
    let mut hp = header.split_whitespace();
    let dim: usize = hp.next().unwrap().parse().unwrap();
    let num_commits: usize = hp.next().unwrap().parse().unwrap();

    let mut base = vec![0.0f32; dim];
    let base_line = lines.next().unwrap().unwrap();
    let mut bp = base_line.split_whitespace();
    let _base_nnz: usize = bp.next().unwrap().parse().unwrap();
    for tok in bp {
        let (k, v) = tok.split_once(':').unwrap();
        base[k.parse::<usize>().unwrap()] = v.parse::<f32>().unwrap();
    }

    let mut steps = Vec::with_capacity(num_commits - 1);
    for line in lines {
        let l = line.unwrap();
        if l.trim().is_empty() {
            continue;
        }
        let mut p = l.split_whitespace();
        let parent: usize = p.next().unwrap().parse().unwrap();
        let n_edits: usize = p.next().unwrap().parse().unwrap();
        let mut edits = Vec::with_capacity(n_edits);
        for tok in p {
            let (k, v) = tok.split_once(':').unwrap();
            edits.push((k.parse::<usize>().unwrap(), v.parse::<f32>().unwrap()));
        }
        steps.push((parent, edits));
    }
    Dataset { dim, base, steps }
}

fn run_ck8a_redis() {
    println!("==========================================================================================");
    println!("CK8-A: REAL REDIS GIT TOKEN EVOLUTION (data/redis_tokens.dat, 500 commits, N=38,529)");
    println!("==========================================================================================");
    let ds = load_git_dataset("data/redis_tokens.dat");
    let n_vers = ds.steps.len() + 1;
    let last = n_vers - 1;
    let mid = n_vers / 2;

    let mut rng = Rng::new(0xC6_A1_2026);
    let rand_pairs: Vec<(usize, usize)> = (0..200)
        .map(|_| (rng.next_usize(n_vers), rng.next_usize(n_vers)))
        .collect();

    // 1. DenseVec
    let t0 = Instant::now();
    let mut d_vers = Vec::with_capacity(n_vers);
    d_vers.push(DenseVec::from_slice(&ds.base));
    for (p, edits) in &ds.steps {
        let mut v = d_vers[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        d_vers.push(v);
    }
    let d_build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 2. APT(16, 64)
    let apt_cfg = AptConfig { branch_bits: 4, leaf_bits: 6 };
    let t0 = Instant::now();
    let mut apt_vers = Vec::with_capacity(n_vers);
    apt_vers.push(AugmentedPersistentTree::from_slice_with_config(&ds.base, apt_cfg));
    for (p, edits) in &ds.steps {
        let mut v = apt_vers[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        apt_vers.push(v);
    }
    let apt_build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 3. CK4.5 AdaptiveFractal
    let t0 = Instant::now();
    let mut ck45_vers = Vec::with_capacity(n_vers);
    ck45_vers.push(AdaptiveFractal::from_slice_with_config(&ds.base, AdaptiveConfig::default()));
    for (p, edits) in &ds.steps {
        let mut v = ck45_vers[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        ck45_vers.push(v);
    }
    let ck45_build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 4. CK8-A AdaptiveV2 (DenseOverlay, overlay=48 default)
    let t0 = Instant::now();
    let mut ck8_48 = Vec::with_capacity(n_vers);
    ck8_48.push(AdaptiveV2::from_slice_with_config(&ds.base, AdaptiveV2Config::default()));
    for (p, edits) in &ds.steps {
        let mut v = ck8_48[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        ck8_48.push(v);
    }
    let ck8_48_build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 5. CK8-A AdaptiveV2 (DenseOverlay, overlay=96)
    let cfg96 = AdaptiveV2Config { overlay_threshold: 96, ..AdaptiveV2Config::default() };
    let t0 = Instant::now();
    let mut ck8_96 = Vec::with_capacity(n_vers);
    ck8_96.push(AdaptiveV2::from_slice_with_config(&ds.base, cfg96));
    for (p, edits) in &ds.steps {
        let mut v = ck8_96[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        ck8_96.push(v);
    }
    let ck8_96_build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Verify exact oracle parity across all 200 random pairs + endpoints!
    let mut max_rel_err = 0.0f64;
    for &(i, j) in rand_pairs.iter().chain(&[(last - 1, last), (0, last), (mid, last)]) {
        let exp = d_vers[i].dot(&d_vers[j]);
        let g48 = ck8_48[i].dot(&ck8_48[j]);
        let g96 = ck8_96[i].dot(&ck8_96[j]);
        max_rel_err = max_rel_err
            .max((g48 - exp).abs() / exp.abs().max(1.0))
            .max((g96 - exp).abs() / exp.abs().max(1.0));
    }
    assert!(max_rel_err < 1e-10, "CK8-A Redis oracle error: {max_rel_err:.3e}");

    let dur = Duration::from_millis(25);
    println!(
        "{:<24} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Structure", "Build", "Near dot", "Near L2", "Mid dot", "Far dot", "Rand200"
    );
    println!("{}", "-".repeat(90));

    macro_rules! report_row {
        ($name:expr, $build:expr, $vec:expr) => {{
            let near_dot = bench_median(dur, 11, || black_box(&$vec[last - 1]).dot(black_box(&$vec[last])));
            let near_l2 = bench_median(dur, 11, || black_box(&$vec[last - 1]).distance_squared(black_box(&$vec[last])));
            let mid_dot = bench_median(dur, 11, || black_box(&$vec[mid]).dot(black_box(&$vec[last])));
            let far_dot = bench_median(dur, 11, || black_box(&$vec[0]).dot(black_box(&$vec[last])));
            let rand_avg = bench_median(Duration::from_millis(40), 7, || {
                let mut acc = 0.0f64;
                for &(i, j) in &rand_pairs {
                    acc += black_box(&$vec[i]).dot(black_box(&$vec[j]));
                }
                acc
            }) / (rand_pairs.len() as f64);
            println!(
                "{:<24} | {:>6.2}ms | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
                $name, $build, fmt_ns(near_dot), fmt_ns(near_l2), fmt_ns(mid_dot), fmt_ns(far_dot), fmt_ns(rand_avg)
            );
        }};
    }

    report_row!("DenseVec (AVX2)", d_build_ms, d_vers);
    report_row!("APT (B=16, L=64)", apt_build_ms, apt_vers);
    report_row!("CK4.5 AdaptiveFractal", ck45_build_ms, ck45_vers);
    report_row!("CK8-A DenseOverlay(48)", ck8_48_build_ms, ck8_48);
    report_row!("CK8-A DenseOverlay(96)", ck8_96_build_ms, ck8_96);
    println!("Oracle max relative error on Redis 500 commits: {:.3e} (dim={})\n", max_rel_err, ds.dim);
}

fn run_ck8b_multihop() {
    println!("==========================================================================================");
    println!("CK8-B: MULTI-HOP SPARSE LINEAGE LCA SWEEP (N=1,000,000, 20 edits/rebase)");
    println!("==========================================================================================");
    let dim = 1_000_000usize;
    let mut rng = Rng::new(0xC8B_2026_0001);
    let base0: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    // Build identical 20-hop linear chain S_0 -> S_1 -> ... -> S_20 in DenseVec, CK5, and CK8-B
    let mut d_bases = vec![DenseVec::from_slice(&base0)];
    let mut ck5_reg = BridgeRegistry::new(64);
    let mut ck5_bases = vec![AdaptiveFractal::from_slice(&base0)];
    let mut ck8_reg = LineageBridge::new(64);
    let mut ck8_bases = vec![AdaptiveV2::from_slice(&base0)];

    for _hop in 1..=20 {
        let mut dp = d_bases.last().unwrap().fork();
        let mut c5 = ck5_bases.last().unwrap().fork();
        let mut c8 = ck8_bases.last().unwrap().fork();
        for _ in 0..20 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32();
            dp.set(idx, val);
            c5.set(idx, val);
            c8.set(idx, val);
        }
        d_bases.push(dp);
        ck5_bases.push(ck5_reg.rebase_with_bridge(&c5));
        ck8_bases.push(ck8_reg.rebase_with_bridge(&c8));
    }

    // Also create a 4-hop cousin branch from S_0 -> B_1 -> B_2 -> B_3 -> B_4 (8 hops from S_4 via LCA S_0)
    let mut d_cousin = d_bases[0].fork();
    let mut c5_cousin = ck5_bases[0].fork();
    let mut c8_cousin = ck8_bases[0].fork();
    for _ in 0..4 {
        for _ in 0..20 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32();
            d_cousin.set(idx, val);
            c5_cousin.set(idx, val);
            c8_cousin.set(idx, val);
        }
        c5_cousin = ck5_reg.rebase_with_bridge(&c5_cousin);
        c8_cousin = ck8_reg.rebase_with_bridge(&c8_cousin);
    }

    // Attach asymmetric query versions: A on S_0 (10 edits), B_h on S_h (100 edits)
    let mut da = d_bases[0].fork();
    let mut c5a = ck5_bases[0].fork();
    let mut c8a = ck8_bases[0].fork();
    for _ in 0..10 {
        let idx = rng.next_usize(dim);
        let val = rng.next_f32();
        da.set(idx, val);
        c5a.set(idx, val);
        c8a.set(idx, val);
    }

    let dense_dot_ns = bench_median(Duration::from_millis(30), 7, || {
        black_box(&da).dot(black_box(&d_bases[10]))
    });

    let mut csv = File::create("results/ck8_multihop.csv").expect("create results/ck8_multihop.csv");
    writeln!(
        csv,
        "scenario,hops,dense_ns,ck5_cold_ns,ck5_warm_ns,ck8_cold_ns,ck8_warm_dot_ns,ck8_warm_l2_ns,speedup_cold_vs_ck5,speedup_warm_vs_dense"
    ).unwrap();

    println!(
        "{:<14} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10}",
        "Scenario", "Hops", "DenseVec", "CK5 Cold", "CK5 Warm", "CK8 Cold", "CK8 Warm", "CK8 L2", "Cold xCK5"
    );
    println!("{}", "-".repeat(98));

    for &h in &[1usize, 2, 3, 5, 10, 15, 20] {
        let mut db = d_bases[h].fork();
        let mut c5b = ck5_bases[h].fork();
        let mut c8b = ck8_bases[h].fork();
        for _ in 0..100 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32();
            db.set(idx, val);
            c5b.set(idx, val);
            c8b.set(idx, val);
        }

        // Measure COLD first query (exact 1st call before any cache entry exists!)
        let t0 = Instant::now();
        let r5 = black_box(ck5_reg.dot(black_box(&c5a), black_box(&c5b)));
        let ck5_cold_ns = t0.elapsed().as_nanos() as f64;

        let t0 = Instant::now();
        let r8 = black_box(ck8_reg.dot(black_box(&c8a), black_box(&c8b)));
        let ck8_cold_ns = t0.elapsed().as_nanos() as f64;

        let exp = da.dot(&db);
        assert!((r5 - exp).abs() / exp.abs().max(1.0) < 1e-10);
        assert!((r8 - exp).abs() / exp.abs().max(1.0) < 1e-10);

        let ck5_warm_ns = bench_median(Duration::from_millis(20), 9, || {
            ck5_reg.dot(black_box(&c5a), black_box(&c5b))
        });
        let ck8_warm_dot_ns = bench_median(Duration::from_millis(20), 9, || {
            ck8_reg.dot(black_box(&c8a), black_box(&c8b))
        });
        let ck8_warm_l2_ns = bench_median(Duration::from_millis(20), 9, || {
            ck8_reg.distance_squared(black_box(&c8a), black_box(&c8b))
        });

        let sp_cold = ck5_cold_ns / ck8_cold_ns;
        let sp_dense = dense_dot_ns / ck8_warm_dot_ns;
        println!(
            "{:<14} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9.1}x",
            format!("chain_S0_S{h}"), h,
            fmt_ns(dense_dot_ns), fmt_ns(ck5_cold_ns), fmt_ns(ck5_warm_ns),
            fmt_ns(ck8_cold_ns), fmt_ns(ck8_warm_dot_ns), fmt_ns(ck8_warm_l2_ns),
            sp_cold
        );
        writeln!(
            csv,
            "chain_S0_S{h},{h},{dense_dot_ns:.2},{ck5_cold_ns:.2},{ck5_warm_ns:.2},{ck8_cold_ns:.2},{ck8_warm_dot_ns:.2},{ck8_warm_l2_ns:.2},{sp_cold:.2},{sp_dense:.2}"
        ).unwrap();
    }

    // Cousin 4+4 = 8 hops via LCA S_0
    let mut db4 = d_bases[4].fork();
    let mut c5b4 = ck5_bases[4].fork();
    let mut c8b4 = ck8_bases[4].fork();
    let mut dc = d_cousin.fork();
    let mut c5c = c5_cousin.fork();
    let mut c8c = c8_cousin.fork();
    for _ in 0..50 {
        let idx = rng.next_usize(dim);
        let val = rng.next_f32();
        db4.set(idx, val);
        c5b4.set(idx, val);
        c8b4.set(idx, val);
    }
    for _ in 0..50 {
        let idx = rng.next_usize(dim);
        let val = rng.next_f32();
        dc.set(idx, val);
        c5c.set(idx, val);
        c8c.set(idx, val);
    }
    let t0 = Instant::now();
    let r5 = black_box(ck5_reg.dot(black_box(&c5b4), black_box(&c5c)));
    let ck5_cold_ns = t0.elapsed().as_nanos() as f64;
    let t0 = Instant::now();
    let r8 = black_box(ck8_reg.dot(black_box(&c8b4), black_box(&c8c)));
    let ck8_cold_ns = t0.elapsed().as_nanos() as f64;
    let exp = db4.dot(&dc);
    assert!((r5 - exp).abs() / exp.abs().max(1.0) < 1e-10);
    assert!((r8 - exp).abs() / exp.abs().max(1.0) < 1e-10);

    let ck5_warm_ns = bench_median(Duration::from_millis(20), 9, || {
        ck5_reg.dot(black_box(&c5b4), black_box(&c5c))
    });
    let ck8_warm_dot_ns = bench_median(Duration::from_millis(20), 9, || {
        ck8_reg.dot(black_box(&c8b4), black_box(&c8c))
    });
    let ck8_warm_l2_ns = bench_median(Duration::from_millis(20), 9, || {
        ck8_reg.distance_squared(black_box(&c8b4), black_box(&c8c))
    });
    let sp_cold = ck5_cold_ns / ck8_cold_ns;
    let sp_dense = dense_dot_ns / ck8_warm_dot_ns;
    println!(
        "{:<14} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9.1}x",
        "cousin_4+4", 8,
        fmt_ns(dense_dot_ns), fmt_ns(ck5_cold_ns), fmt_ns(ck5_warm_ns),
        fmt_ns(ck8_cold_ns), fmt_ns(ck8_warm_dot_ns), fmt_ns(ck8_warm_l2_ns),
        sp_cold
    );
    writeln!(
        csv,
        "cousin_4+4,8,{dense_dot_ns:.2},{ck5_cold_ns:.2},{ck5_warm_ns:.2},{ck8_cold_ns:.2},{ck8_warm_dot_ns:.2},{ck8_warm_l2_ns:.2},{sp_cold:.2},{sp_dense:.2}"
    ).unwrap();
    println!("CK8-B stats: {:?}", ck8_reg.stats());
    println!("Saved results/ck8_multihop.csv");
}

fn main() {
    run_ck8a_redis();
    run_ck8b_multihop();
}
