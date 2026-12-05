use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::fractal::FractalDelta;
use dnads::pad::{FractalPadBitmap, FractalPadBitmap16, FractalPadHybrid, FractalPadRadix16};
use dnads::AlgebraVec;

// ============================================================================
// Exact Counting Global Allocator (zero external dependencies)
// ============================================================================

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            if new_size >= layout.size() {
                let delta = new_size - layout.size();
                let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
                PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Clone, Copy, Debug)]
struct AllocSnapshot {
    allocs: usize,
    live: usize,
}

fn alloc_snapshot() -> AllocSnapshot {
    AllocSnapshot {
        allocs: ALLOC_COUNT.load(Ordering::SeqCst),
        live: LIVE_BYTES.load(Ordering::SeqCst),
    }
}

fn reset_peak() {
    PEAK_BYTES.store(LIVE_BYTES.load(Ordering::SeqCst), Ordering::SeqCst);
}

// ============================================================================
// Utilities
// ============================================================================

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

fn fmt_mib(bytes: usize) -> String {
    format!("{:7.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

#[derive(Clone, Copy)]
enum Topology {
    Linear,
    RandomTree,
    WideStar,
}

impl Topology {
    fn name(self) -> &'static str {
        match self {
            Topology::Linear => "linear",
            Topology::RandomTree => "random_tree",
            Topology::WideStar => "wide_star",
        }
    }
}

struct HistoryOp {
    parent: usize,
    edits: [(usize, f32); 2],
}

fn gen_history(rng: &mut Rng, dim: usize, versions: usize, topo: Topology) -> Vec<HistoryOp> {
    let mut ops = Vec::with_capacity(versions);
    for t in 0..versions {
        let parent = match topo {
            Topology::Linear => t,
            Topology::RandomTree => rng.next_usize(t + 1),
            Topology::WideStar => 0,
        };
        let e0 = (rng.next_usize(dim), rng.next_f32());
        let e1 = (rng.next_usize(dim), rng.next_f32());
        ops.push(HistoryOp {
            parent,
            edits: [e0, e1],
        });
    }
    ops
}

struct ScalingMetrics {
    build_ms: f64,
    allocs: usize,
    live_bytes: usize,
    peak_bytes: usize,
    sibling_dot_ns: f64,
    distant_dot_ns: f64,
}

fn run_scaling_case<T: AlgebraVec>(
    make_root: impl FnOnce() -> T,
    ops: &[HistoryOp],
) -> ScalingMetrics {
    let n = ops.len();
    let root = make_root();
    let base_snap = alloc_snapshot();
    reset_peak();

    let t0 = Instant::now();
    let mut versions = Vec::with_capacity(n + 1);
    versions.push(root);
    for op in ops {
        let mut v = versions[op.parent].fork();
        for &(idx, val) in &op.edits {
            v.set(idx, val);
        }
        versions.push(v);
    }
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let end_snap = alloc_snapshot();
    let peak = PEAK_BYTES.load(Ordering::SeqCst);
    let allocs = end_snap.allocs.saturating_sub(base_snap.allocs);
    let live_bytes = end_snap.live.saturating_sub(base_snap.live);
    let peak_bytes = peak.saturating_sub(base_snap.live);

    // Sibling / near-tip query: v[n - 10] vs v[n]
    let near_i = n.saturating_sub(10);
    let (sibling_dot_ns, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        black_box(&versions[near_i]).dot(black_box(&versions[n]))
    });

    // Distant query: v[min(10, n/2)] vs v[n]
    let far_i = 10.min(n / 2);
    let (distant_dot_ns, _) = bench_adaptive(Duration::from_millis(5), 7, || {
        black_box(&versions[far_i]).dot(black_box(&versions[n]))
    });

    drop(versions);

    ScalingMetrics {
        build_ms,
        allocs,
        live_bytes,
        peak_bytes,
        sibling_dot_ns,
        distant_dot_ns,
    }
}

// ============================================================================
// Part 1: 200 / 1K / 10K / 100K Version Scaling across 3 History Topologies
// ============================================================================

fn part1_version_scaling(base: &[f32]) {
    let dim = base.len();
    println!("==============================================================================================================");
    println!(" [PART 1] Version Scaling (200 -> 100,000 retained versions, 2 edits/version, N = {dim}, Exact Allocator)");
    println!("==============================================================================================================\n");

    fs::create_dir_all("results").expect("create results dir");
    let file = File::create("results/ck4_scaling.csv").expect("create csv");
    let mut csv = BufWriter::new(file);
    writeln!(
        csv,
        "topology,versions,structure,build_ms,allocs,live_bytes,peak_bytes,bytes_per_ver,sibling_dot_ns,distant_dot_ns"
    )
    .unwrap();

    let counts = [200usize, 1_000, 10_000, 100_000];
    let topos = [Topology::Linear, Topology::RandomTree, Topology::WideStar];
    let apt16_cfg = AptConfig { branch_bits: 4, leaf_bits: 6 };
    let apt32_cfg = AptConfig { branch_bits: 5, leaf_bits: 8 };

    let mut rng = Rng::new(404);

    for topo in topos {
        println!("  === Topology: {} ===", topo.name());
        println!(
            "  {:>7} | {:<18} | {:>9} | {:>10} | {:>11} | {:>9} | {:>10} | {:>10}",
            "Vers", "Structure", "Build", "Allocs", "Live Heap", "B/ver", "Near dot", "Far dot"
        );
        println!("  {}", "-".repeat(104));

        for &vcount in &counts {
            let ops = gen_history(&mut rng, dim, vcount, topo);

            let run_and_log = |name: &str, m: ScalingMetrics, csv: &mut BufWriter<File>| {
                let b_per_v = m.live_bytes as f64 / vcount as f64;
                println!(
                    "  {:>7} | {:<18} | {:>7.1}ms | {:>10} | {} | {:>7.0} B | {:>10} | {:>10}",
                    vcount,
                    name,
                    m.build_ms,
                    m.allocs,
                    fmt_mib(m.live_bytes),
                    b_per_v,
                    fmt_ns(m.sibling_dot_ns),
                    fmt_ns(m.distant_dot_ns),
                );
                writeln!(
                    csv,
                    "{},{},{},{:.3},{},{},{},{:.1},{:.2},{:.2}",
                    topo.name(),
                    vcount,
                    name,
                    m.build_ms,
                    m.allocs,
                    m.live_bytes,
                    m.peak_bytes,
                    b_per_v,
                    m.sibling_dot_ns,
                    m.distant_dot_ns
                )
                .unwrap();
            };

            let m = run_scaling_case(
                || AugmentedPersistentTree::from_slice_with_config(base, apt16_cfg),
                &ops,
            );
            run_and_log("APT(B=16,L=64)", m, &mut csv);

            let m = run_scaling_case(
                || AugmentedPersistentTree::from_slice_with_config(base, apt32_cfg),
                &ops,
            );
            run_and_log("APT(B=32,L=256)", m, &mut csv);

            let m = run_scaling_case(|| FractalDelta::from_slice(base), &ops);
            run_and_log("FractalDelta(CK3)", m, &mut csv);

            let m = run_scaling_case(|| FractalPadBitmap::from_slice(base), &ops);
            run_and_log("PadBitmap64", m, &mut csv);

            let m = run_scaling_case(|| FractalPadBitmap16::from_slice(base), &ops);
            run_and_log("PadBitmap16", m, &mut csv);

            let m = run_scaling_case(|| FractalPadRadix16::from_slice(base), &ops);
            run_and_log("PadRadix16", m, &mut csv);

            let m = run_scaling_case(|| FractalPadHybrid::from_slice(base), &ops);
            run_and_log("PadHybrid", m, &mut csv);

            println!("  {}", "-".repeat(104));
        }
        println!();
    }
    csv.flush().unwrap();
}

// ============================================================================
// Part 2: Fork & First CoW Mutation Latency (Target: < 1 us)
// ============================================================================

fn part2_mutation_latency(base: &[f32]) {
    let dim = base.len();
    println!("==============================================================================================================");
    println!(" [PART 2] Fork & First CoW fork()+set() Latency vs Existing Edit Count (Target: < 1 us)");
    println!("==============================================================================================================\n");

    let apt16_cfg = AptConfig { branch_bits: 4, leaf_bits: 6 };
    let apt32_cfg = AptConfig { branch_bits: 5, leaf_bits: 8 };

    println!(
        "  {:<18} | {:>9} | {:>11} | {:>11} | {:>11} | {:>11}",
        "Structure", "fork()", "CoW @500", "CoW @2,000", "CoW @20,000", "Unshared set"
    );
    println!("  {}", "-".repeat(86));

    let mut rng = Rng::new(555);
    let edits_20k: Vec<(usize, f32)> = (0..20_000)
        .map(|_| (rng.next_usize(dim), rng.next_f32()))
        .collect();

    fn measure_muts<T: AlgebraVec>(name: &str, make_root: impl Fn() -> T, edits_20k: &[(usize, f32)], dim: usize) {
        let root = make_root();
        let (fork_ns, _) = bench_adaptive(Duration::from_millis(5), 9, || {
            let f = black_box(&root).fork();
            black_box(f.norm_sq())
        });

        let mut v500 = root.fork();
        for &(i, val) in &edits_20k[..500] { v500.set(i, val); }
        let (cow500, _) = bench_adaptive(Duration::from_millis(5), 9, || {
            let mut c = black_box(&v500).fork();
            c.set(black_box(12345), black_box(0.77));
            black_box(c.norm_sq())
        });

        let mut v2k = root.fork();
        for &(i, val) in &edits_20k[..2_000] { v2k.set(i, val); }
        let (cow2k, _) = bench_adaptive(Duration::from_millis(5), 9, || {
            let mut c = black_box(&v2k).fork();
            c.set(black_box(12345), black_box(0.77));
            black_box(c.norm_sq())
        });

        let mut v20k = root.fork();
        for &(i, val) in edits_20k { v20k.set(i, val); }
        let (cow20k, _) = bench_adaptive(Duration::from_millis(5), 9, || {
            let mut c = black_box(&v20k).fork();
            c.set(black_box(12345), black_box(0.77));
            black_box(c.norm_sq())
        });

        // Unshared set
        let mut u = root.fork();
        for &(i, val) in &edits_20k[..500] { u.set(i, val); }
        let mut cursor = 0usize;
        let (unshared_ns, _) = bench_adaptive(Duration::from_millis(5), 9, || {
            cursor = (cursor + 7919) % dim;
            u.set(black_box(cursor), black_box(0.42));
            black_box(u.norm_sq())
        });

        println!(
            "  {:<18} | {:>9} | {:>11} | {:>11} | {:>11} | {:>11}",
            name,
            fmt_ns(fork_ns),
            fmt_ns(cow500),
            fmt_ns(cow2k),
            fmt_ns(cow20k),
            fmt_ns(unshared_ns)
        );
    }

    measure_muts("APT(B=16,L=64)", || AugmentedPersistentTree::from_slice_with_config(base, apt16_cfg), &edits_20k, dim);
    measure_muts("APT(B=32,L=256)", || AugmentedPersistentTree::from_slice_with_config(base, apt32_cfg), &edits_20k, dim);
    measure_muts("FractalDelta(CK3)", || FractalDelta::from_slice(base), &edits_20k, dim);
    measure_muts("PadBitmap64", || FractalPadBitmap::from_slice(base), &edits_20k, dim);
    measure_muts("PadBitmap16", || FractalPadBitmap16::from_slice(base), &edits_20k, dim);
    measure_muts("PadRadix16", || FractalPadRadix16::from_slice(base), &edits_20k, dim);
    measure_muts("PadHybrid", || FractalPadHybrid::from_slice(base), &edits_20k, dim);
    println!();
}

// ============================================================================
// Part 3: Query Latency Regression Audit vs CK3 (Hot & Cold > 10x LLC)
// ============================================================================

fn part3_query_regression(dim: usize) {
    println!("==============================================================================================================");
    println!(" [PART 3] Query Regression Audit vs CK3 (Target: < 15% regression on W1; Hot & Cold > 10x LLC)");
    println!("==============================================================================================================\n");

    let pool_n = 16usize;
    let mut rng = Rng::new(777);
    let mut llc_buf = vec![0u64; 3 * 1024 * 1024]; // 24 MiB

    let mut ck3_w1 = Vec::with_capacity(pool_n);
    let mut bmp_w1 = Vec::with_capacity(pool_n);
    let mut b16_w1 = Vec::with_capacity(pool_n);
    let mut rdx_w1 = Vec::with_capacity(pool_n);
    let mut hyb_w1 = Vec::with_capacity(pool_n);

    let mut ck3_w2 = Vec::with_capacity(pool_n);
    let mut bmp_w2 = Vec::with_capacity(pool_n);
    let mut b16_w2 = Vec::with_capacity(pool_n);
    let mut rdx_w2 = Vec::with_capacity(pool_n);
    let mut hyb_w2 = Vec::with_capacity(pool_n);

    let mut ck3_w4 = Vec::with_capacity(pool_n);
    let mut bmp_w4 = Vec::with_capacity(pool_n);
    let mut b16_w4 = Vec::with_capacity(pool_n);
    let mut rdx_w4 = Vec::with_capacity(pool_n);
    let mut hyb_w4 = Vec::with_capacity(pool_n);

    for p in 0..pool_n {
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let c0 = FractalDelta::from_slice(&base);
        let b0 = FractalPadBitmap::from_slice(&base);
        let b16_0 = FractalPadBitmap16::from_slice(&base);
        let r0 = FractalPadRadix16::from_slice(&base);
        let h0 = FractalPadHybrid::from_slice(&base);

        // W1: 10 vs 20k
        let (mut ca, mut cb) = (c0.fork(), c0.fork());
        let (mut ba, mut bb) = (b0.fork(), b0.fork());
        let (mut qa, mut qb) = (b16_0.fork(), b16_0.fork());
        let (mut ra, mut rb) = (r0.fork(), r0.fork());
        let (mut ha, mut hb) = (h0.fork(), h0.fork());
        for _ in 0..10 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            ca.set(idx, v); ba.set(idx, v); qa.set(idx, v); ra.set(idx, v); ha.set(idx, v);
        }
        for _ in 0..20_000 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            cb.set(idx, v); bb.set(idx, v); qb.set(idx, v); rb.set(idx, v); hb.set(idx, v);
        }
        ck3_w1.push((ca, cb));
        bmp_w1.push((ba, bb));
        b16_w1.push((qa, qb));
        rdx_w1.push((ra, rb));
        hyb_w1.push((ha, hb));

        // W2: 500 vs 500 (20% overlap)
        let (mut ca2, mut cb2) = (c0.fork(), c0.fork());
        let (mut ba2, mut bb2) = (b0.fork(), b0.fork());
        let (mut qa2, mut qb2) = (b16_0.fork(), b16_0.fork());
        let (mut ra2, mut rb2) = (r0.fork(), r0.fork());
        let (mut ha2, mut hb2) = (h0.fork(), h0.fork());
        for _ in 0..100 {
            let idx = rng.next_usize(dim);
            let va = rng.next_f32();
            let vb = rng.next_f32();
            ca2.set(idx, va); ba2.set(idx, va); qa2.set(idx, va); ra2.set(idx, va); ha2.set(idx, va);
            cb2.set(idx, vb); bb2.set(idx, vb); qb2.set(idx, vb); rb2.set(idx, vb); hb2.set(idx, vb);
        }
        for _ in 0..400 {
            let ia = rng.next_usize(dim);
            let va = rng.next_f32();
            ca2.set(ia, va); ba2.set(ia, va); qa2.set(ia, va); ra2.set(ia, va); ha2.set(ia, va);
            let ib = rng.next_usize(dim);
            let vb = rng.next_f32();
            cb2.set(ib, vb); bb2.set(ib, vb); qb2.set(ib, vb); rb2.set(ib, vb); hb2.set(ib, vb);
        }
        ck3_w2.push((ca2, cb2));
        bmp_w2.push((ba2, bb2));
        b16_w2.push((qa2, qb2));
        rdx_w2.push((ra2, rb2));
        hyb_w2.push((ha2, hb2));

        // W4: Hotspot + Rebase (500 in 2 chunks vs 20 scattered + 1 hit)
        let (mut ca4, mut cb4) = (c0.fork(), c0.fork());
        let (mut ba4, mut bb4) = (b0.fork(), b0.fork());
        let (mut qa4, mut qb4) = (b16_0.fork(), b16_0.fork());
        let (mut ra4, mut rb4) = (r0.fork(), r0.fork());
        let (mut ha4, mut hb4) = (h0.fork(), h0.fork());
        let hot_chunk = (p * 11) % (dim / 4096 - 2);
        let base0 = hot_chunk * 4096;
        let base1 = (hot_chunk + 1) * 4096;
        for i in 0..250 {
            let i0 = base0 + i * 13;
            let i1 = base1 + i * 13;
            let v0 = rng.next_f32();
            let v1 = rng.next_f32();
            ca4.set(i0, v0); ba4.set(i0, v0); qa4.set(i0, v0); ra4.set(i0, v0); ha4.set(i0, v0);
            ca4.set(i1, v1); ba4.set(i1, v1); qa4.set(i1, v1); ra4.set(i1, v1); ha4.set(i1, v1);
        }
        let vh = rng.next_f32();
        cb4.set(base0 + 13, vh); bb4.set(base0 + 13, vh); qb4.set(base0 + 13, vh); rb4.set(base0 + 13, vh); hb4.set(base0 + 13, vh);
        for _ in 0..19 {
            let idx = rng.next_usize(dim);
            let v = rng.next_f32();
            cb4.set(idx, v); bb4.set(idx, v); qb4.set(idx, v); rb4.set(idx, v); hb4.set(idx, v);
        }
        ck3_w4.push((ca4, cb4));
        bmp_w4.push((ba4, bb4));
        b16_w4.push((qa4, qb4));
        rdx_w4.push((ra4, rb4));
        hyb_w4.push((ha4, hb4));
    }

    fn measure_pair<T: AlgebraVec>(
        pool: &[(T, T)],
        llc_buf: &mut Vec<u64>,
    ) -> (f64, f64) {
        let (hot, _) = bench_adaptive(Duration::from_millis(8), 9, || {
            black_box(&pool[0].0).dot(black_box(&pool[0].1))
        });
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            flush_llc(llc_buf);
            let t0 = Instant::now();
            let mut sum = 0.0;
            for p in 0..pool.len() {
                sum += black_box(black_box(&pool[p].0).dot(black_box(&pool[p].1)));
            }
            black_box(sum);
            samples.push(t0.elapsed().as_nanos() as f64 / pool.len() as f64);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (hot, samples[4])
    }

    let (c1h, c1c) = measure_pair(&ck3_w1, &mut llc_buf);
    let (b1h, b1c) = measure_pair(&bmp_w1, &mut llc_buf);
    let (q1h, q1c) = measure_pair(&b16_w1, &mut llc_buf);
    let (r1h, r1c) = measure_pair(&rdx_w1, &mut llc_buf);
    let (h1h, h1c) = measure_pair(&hyb_w1, &mut llc_buf);

    let (c2h, c2c) = measure_pair(&ck3_w2, &mut llc_buf);
    let (b2h, b2c) = measure_pair(&bmp_w2, &mut llc_buf);
    let (q2h, q2c) = measure_pair(&b16_w2, &mut llc_buf);
    let (r2h, r2c) = measure_pair(&rdx_w2, &mut llc_buf);
    let (h2h, h2c) = measure_pair(&hyb_w2, &mut llc_buf);

    let (c4h, c4c) = measure_pair(&ck3_w4, &mut llc_buf);
    let (b4h, b4c) = measure_pair(&bmp_w4, &mut llc_buf);
    let (q4h, q4c) = measure_pair(&b16_w4, &mut llc_buf);
    let (r4h, r4c) = measure_pair(&rdx_w4, &mut llc_buf);
    let (h4h, h4c) = measure_pair(&hyb_w4, &mut llc_buf);

    println!(
        "  {:<18} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9}",
        "Structure", "W1 hot", "W1 cold", "W2 hot", "W2 cold", "W4 hot", "W4 cold"
    );
    println!("  {}", "-".repeat(86));
    println!("  {:<18} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9}", "FractalDelta(CK3)", fmt_ns(c1h), fmt_ns(c1c), fmt_ns(c2h), fmt_ns(c2c), fmt_ns(c4h), fmt_ns(c4c));
    println!("  {:<18} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9}", "PadBitmap64", fmt_ns(b1h), fmt_ns(b1c), fmt_ns(b2h), fmt_ns(b2c), fmt_ns(b4h), fmt_ns(b4c));
    println!("  {:<18} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9}", "PadBitmap16", fmt_ns(q1h), fmt_ns(q1c), fmt_ns(q2h), fmt_ns(q2c), fmt_ns(q4h), fmt_ns(q4c));
    println!("  {:<18} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9}", "PadRadix16", fmt_ns(r1h), fmt_ns(r1c), fmt_ns(r2h), fmt_ns(r2c), fmt_ns(r4h), fmt_ns(r4c));
    println!("  {:<18} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9}", "PadHybrid", fmt_ns(h1h), fmt_ns(h1c), fmt_ns(h2h), fmt_ns(h2c), fmt_ns(h4h), fmt_ns(h4c));

    println!("\n  [Relative vs CK3 (< 1.00x = FASTER than CK3; <= 1.15x meets <15% regression target)]");
    println!("    PadBitmap64   : W1 hot={:.2}x cold={:.2}x | W2 hot={:.2}x cold={:.2}x | W4 hot={:.2}x cold={:.2}x", b1h/c1h, b1c/c1c, b2h/c2h, b2c/c2c, b4h/c4h, b4c/c4c);
    println!("    PadBitmap16   : W1 hot={:.2}x cold={:.2}x | W2 hot={:.2}x cold={:.2}x | W4 hot={:.2}x cold={:.2}x", q1h/c1h, q1c/c1c, q2h/c2h, q2c/c2c, q4h/c4h, q4c/c4c);
    println!("    PadRadix16    : W1 hot={:.2}x cold={:.2}x | W2 hot={:.2}x cold={:.2}x | W4 hot={:.2}x cold={:.2}x", r1h/c1h, r1c/c1c, r2h/c2h, r2c/c2c, r4h/c4h, r4c/c4c);
    println!("    PadHybrid     : W1 hot={:.2}x cold={:.2}x | W2 hot={:.2}x cold={:.2}x | W4 hot={:.2}x cold={:.2}x", h1h/c1h, h1c/c1c, h2h/c2h, h2c/c2c, h4h/c4h, h4c/c4c);
    println!();
}

fn main() {
    let dim = 1_000_000usize;
    let mut rng = Rng::new(42);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let mode = std::env::args().nth(1);

    match mode.as_deref() {
        Some("scaling") => part1_version_scaling(&base),
        Some("micro") => {
            part2_mutation_latency(&base);
            part3_query_regression(dim);
        }
        _ => {
            part1_version_scaling(&base);
            part2_mutation_latency(&base);
            part3_query_regression(dim);
        }
    }
}
