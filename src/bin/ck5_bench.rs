//! CK5: Algebraic Base Bridge (ABB) Benchmark Suite (Pure System Allocator — NO CountingAlloc!)
//!
//! Benchmarks:
//! - Part 1: Sparse Lineage Bridge vs Cached Dense Bridge O(|a|+|b|) vs DenseVec (N=1M & N=10M)
//! - Part 2: Independent Dense Bases — Cold 1st query vs Amortized 10,000 cross-base pairs
//! - Part 3: Memory-Budget vs Hit-Rate vs Latency Frontier (K=64 bases, 2,016 pairs, Zipf vs Uniform)

use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::bridge::BridgeRegistry;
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

fn bench_adaptive<F: FnMut() -> f64>(target_sample: Duration, samples: usize, mut f: F) -> f64 {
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
    timings[samples / 2]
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

fn part1_sparse_lineage_bridge() {
    println!("==================================================================================================");
    println!(" [PART 1] Sparse Lineage ABB vs Cached Dense O(|a|+|b|) vs DenseVec (Breaking O(|a|+|b|) Barrier!)");
    println!("          Setup: |delta_ST| = 50 edits, |a| = 10 edits on S, |b| = 20,000 edits on T");
    println!("==================================================================================================");
    println!(
        "  {:>10} | {:<32} | {:>10} | {:>10} | {:>12}",
        "Dim (N)", "Method", "dot", "l2", "vs DenseVec"
    );
    println!("  {}", "-".repeat(86));

    let mut rng = Rng::new(1001);
    for &dim in &[1_000_000usize, 10_000_000usize] {
        let base_data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let cfg = AdaptiveConfig::adaptive_hysteresis();

        let d_s = DenseVec::from_slice(&base_data);
        let a_s = AdaptiveFractal::from_slice_with_config(&base_data, cfg);

        // Rebase child T = S + delta_ST (50 edits)
        let mut d_t = d_s.fork();
        let mut a_t_pre = a_s.fork();
        for _ in 0..50 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            d_t.set(idx, v);
            a_t_pre.set(idx, v);
        }

        // Rebase sibling T2 = S + delta_ST2 (50 edits)
        let mut a_t2_pre = a_s.fork();
        for _ in 0..50 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            a_t2_pre.set(idx, v);
        }

        let mut reg_sparse = BridgeRegistry::new(1024);
        let a_t = reg_sparse.rebase_with_bridge(&a_t_pre);
        let a_t2 = reg_sparse.rebase_with_bridge(&a_t2_pre);

        // Also create a registry WITHOUT lineage edge (forces Cached Dense Bridge O(|a|+|b|)!)
        let mut reg_dense_only = BridgeRegistry::new(1024);

        // Asymmetric versions: A on S (10 edits), B on T (20,000 edits), A2 on T2 (10 edits)
        let mut d_a = d_s.fork();
        let mut a_a = a_s.fork();
        let mut a_a2 = a_t2.fork();
        for _ in 0..10 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            d_a.set(idx, v);
            a_a.set(idx, v);
            a_a2.set(idx, v);
        }
        let mut d_b = d_t.fork();
        let mut a_b = a_t.fork();
        for _ in 0..20_000 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            d_b.set(idx, v);
            a_b.set(idx, v);
        }

        // Warm the dense-only bridge once so we measure steady-state O(|a|+|b|)
        let check_d = d_a.dot(&d_b);
        let check_s = reg_sparse.dot(&a_a, &a_b);
        let check_c = reg_dense_only.dot(&a_a, &a_b);
        assert!((check_d - check_s).abs() < 1e-1 && (check_d - check_c).abs() < 1e-1);

        let d_dot = bench_adaptive(Duration::from_millis(8), 7, || black_box(&d_a).dot(black_box(&d_b)));
        let d_l2 = bench_adaptive(Duration::from_millis(8), 7, || black_box(&d_a).distance_squared(black_box(&d_b)));

        let c_dot = bench_adaptive(Duration::from_millis(8), 7, || reg_dense_only.dot(black_box(&a_a), black_box(&a_b)));
        let c_l2 = bench_adaptive(Duration::from_millis(8), 7, || reg_dense_only.distance_squared(black_box(&a_a), black_box(&a_b)));

        let s_dot = bench_adaptive(Duration::from_millis(8), 7, || reg_sparse.dot(black_box(&a_a), black_box(&a_b)));
        let s_l2 = bench_adaptive(Duration::from_millis(8), 7, || reg_sparse.distance_squared(black_box(&a_a), black_box(&a_b)));

        let sib_dot = bench_adaptive(Duration::from_millis(8), 7, || reg_sparse.dot(black_box(&a_a2), black_box(&a_b)));
        let sib_l2 = bench_adaptive(Duration::from_millis(8), 7, || reg_sparse.distance_squared(black_box(&a_a2), black_box(&a_b)));

        println!("  {:>10} | {:<32} | {:>10} | {:>10} | {:>10.1}x", dim, "DenseVec (O(N))", fmt_ns(d_dot), fmt_ns(d_l2), 1.0);
        println!("  {:>10} | {:<32} | {:>10} | {:>10} | {:>10.1}x", dim, "Cached Dense Bridge O(|a|+|b|)", fmt_ns(c_dot), fmt_ns(c_l2), d_dot / c_dot);
        println!("  {:>10} | {:<32} | {:>10} | {:>10} | {:>10.1}x", dim, "Sparse Parent-Child ABB O(min)", fmt_ns(s_dot), fmt_ns(s_l2), d_dot / s_dot);
        println!("  {:>10} | {:<32} | {:>10} | {:>10} | {:>10.1}x", dim, "Sparse Sibling ABB O(min)", fmt_ns(sib_dot), fmt_ns(sib_l2), d_dot / sib_dot);
        println!("  {}", "-".repeat(86));
    }
    println!();
}

fn part2_independent_dense_amortized() {
    println!("==================================================================================================");
    println!(" [PART 2] Truly Independent Dense Bases (S ⊥ T): Cold 1st Query vs Amortized 10,000 Cross Pairs");
    println!("          Setup: 100 versions on S (50 edits) x 100 versions on T (50 edits) = 10,000 pairs");
    println!("==================================================================================================");

    let mut rng = Rng::new(2026);
    for &dim in &[1_000_000usize, 10_000_000usize] {
        let s_data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let t_data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let cfg = AdaptiveConfig::adaptive_hysteresis();

        let a_s = AdaptiveFractal::from_slice_with_config(&s_data, cfg);
        let a_t = AdaptiveFractal::from_slice_with_config(&t_data, cfg);
        let d_s = DenseVec::from_slice(&s_data);
        let d_t = DenseVec::from_slice(&t_data);

        let mut vers_s = Vec::with_capacity(100);
        let mut vers_t = Vec::with_capacity(100);
        for _ in 0..100 {
            let mut vs = a_s.fork();
            let mut vt = a_t.fork();
            for _ in 0..50 {
                vs.set(rng.next_usize(dim), rng.next_f32());
                vt.set(rng.next_usize(dim), rng.next_f32());
            }
            vers_s.push(vs);
            vers_t.push(vt);
        }

        let dense_one_ns = bench_adaptive(Duration::from_millis(8), 7, || black_box(&d_s).dot(black_box(&d_t)));

        let mut reg = BridgeRegistry::new(1024);
        let t_cold = Instant::now();
        let _ = black_box(reg.dot(black_box(&vers_s[0]), black_box(&vers_t[0])));
        let cold_ns = t_cold.elapsed().as_nanos() as f64;

        let t_all = Instant::now();
        let mut acc = 0.0;
        for va in &vers_s {
            for vb in &vers_t {
                acc += black_box(reg.dot(black_box(va), black_box(vb)));
            }
        }
        black_box(acc);
        let all_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let warm_avg_ns = (all_ms * 1_000_000.0) / 10_000.0;
        let total_with_cold_ms = all_ms + cold_ns / 1_000_000.0;
        let dense_10k_ms = dense_one_ns * 10_000.0 / 1_000_000.0;

        println!("  [N = {dim}]");
        println!("    DenseVec single dot       : {}  | Est. 10,000 pairs: {:8.1} ms", fmt_ns(dense_one_ns), dense_10k_ms);
        println!("    ABB Cold 1st query (build): {}  | (1 bridge entry ~32 B)", fmt_ns(cold_ns));
        println!("    ABB Warm per-pair avg     : {}  | Total 10,000 pairs (incl. cold): {:6.2} ms", fmt_ns(warm_avg_ns), total_with_cold_ms);
        println!("    Amortized speedup (10K pairs vs DenseVec): {:.1}x\n", dense_10k_ms / total_with_cold_ms);
    }
}

fn part3_budget_frontier() {
    let dim = 100_000usize;
    let num_bases = 64usize;
    let total_pairs = num_bases * (num_bases - 1) / 2; // 2,016 unique pairs
    let num_queries = 4_000usize;

    println!("==================================================================================================");
    println!(" [PART 3] Memory-Budget vs Hit-Rate vs Latency Frontier");
    println!("          K = {num_bases} independent bases ({total_pairs} unique pairs), N = {dim}, {num_queries} queries");
    println!("==================================================================================================");

    fs::create_dir_all("results").expect("create results");
    let file = File::create("results/ck5_budget_frontier.csv").expect("create csv");
    let mut csv = BufWriter::new(file);
    writeln!(
        csv,
        "pattern,budget_entries,budget_pct,hit_rate_pct,evictions,mean_query_ns,dense_ns,speedup_vs_dense"
    )
    .unwrap();

    let mut rng = Rng::new(9090);
    let cfg = AdaptiveConfig::adaptive_hysteresis();

    // Create 64 independent bases + 4 forked versions per base (25 edits each)
    let mut versions_by_base: Vec<Vec<AdaptiveFractal>> = Vec::with_capacity(num_bases);
    let mut dense_ref_a = None;
    let mut dense_ref_b = None;
    for b in 0..num_bases {
        let data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        if b == 0 { dense_ref_a = Some(DenseVec::from_slice(&data)); }
        if b == 1 { dense_ref_b = Some(DenseVec::from_slice(&data)); }
        let root = AdaptiveFractal::from_slice_with_config(&data, cfg);
        let mut forks = Vec::with_capacity(4);
        for _ in 0..4 {
            let mut f = root.fork();
            for _ in 0..25 {
                f.set(rng.next_usize(dim), rng.next_f32());
            }
            forks.push(f);
        }
        versions_by_base.push(forks);
    }

    let dense_ns = bench_adaptive(Duration::from_millis(8), 7, || {
        black_box(dense_ref_a.as_ref().unwrap()).dot(black_box(dense_ref_b.as_ref().unwrap()))
    });

    // Generate two query streams: Zipfian base popularity vs Uniform random base pairs
    let mut zipf_queries = Vec::with_capacity(num_queries);
    let mut unif_queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        // Zipf pick two distinct bases in 0..64
        let pick_zipf = |r: &mut Rng| -> usize {
            let u = r.next_f64().max(1e-9);
            let k = (u.powf(-0.75) - 1.0) as usize;
            k % num_bases
        };
        let b1 = pick_zipf(&mut rng);
        let mut b2 = pick_zipf(&mut rng);
        if b2 == b1 { b2 = (b1 + 1) % num_bases; }
        zipf_queries.push((b1, rng.next_usize(4), b2, rng.next_usize(4)));

        let u1 = rng.next_usize(num_bases);
        let mut u2 = rng.next_usize(num_bases);
        if u2 == u1 { u2 = (u1 + 1) % num_bases; }
        unif_queries.push((u1, rng.next_usize(4), u2, rng.next_usize(4)));
    }

    let budgets = [
        (0usize, "0%"),
        (20, "1%"),
        (100, "5%"),
        (400, "20%"),
        (1008, "50%"),
        (total_pairs, "100%"),
    ];

    for (pattern, stream) in [("zipf", &zipf_queries), ("uniform", &unif_queries)] {
        println!("\n  --- Access Pattern: {pattern} (DenseVec ref: {}) ---", fmt_ns(dense_ns));
        println!(
            "  {:>8} ({:>4}) | {:>9} | {:>9} | {:>10} | {:>10}",
            "Budget", "%", "Hit Rate", "Evictions", "Mean Query", "vs Dense"
        );
        println!("  {}", "-".repeat(68));

        for &(budget, pct_lbl) in &budgets {
            let mut reg = BridgeRegistry::new(budget);
            let t0 = Instant::now();
            let mut acc = 0.0;
            for &(b1, f1, b2, f2) in stream {
                acc += black_box(reg.dot(
                    black_box(&versions_by_base[b1][f1]),
                    black_box(&versions_by_base[b2][f2]),
                ));
            }
            black_box(acc);
            let mean_ns = t0.elapsed().as_nanos() as f64 / num_queries as f64;
            let st = reg.stats();
            let total_d = st.dense_cache_hits + st.dense_cache_misses;
            let hit_pct = if total_d > 0 {
                100.0 * st.dense_cache_hits as f64 / total_d as f64
            } else {
                0.0
            };
            let speedup = dense_ns / mean_ns;

            println!(
                "  {:>8} ({:>4}) | {:>8.1}% | {:>9} | {:>10} | {:>9.1}x",
                budget,
                pct_lbl,
                hit_pct,
                st.dense_cache_evictions,
                fmt_ns(mean_ns),
                speedup
            );
            writeln!(
                csv,
                "{pattern},{budget},{pct_lbl},{hit_pct:.2},{},{mean_ns:.2},{dense_ns:.2},{speedup:.2}",
                st.dense_cache_evictions
            )
            .unwrap();
        }
    }
    csv.flush().unwrap();
    println!("\n  Raw CSV saved to: results/ck5_budget_frontier.csv\n");
}

fn main() {
    part1_sparse_lineage_bridge();
    part2_independent_dense_amortized();
    part3_budget_frontier();
}
