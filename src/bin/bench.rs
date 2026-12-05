use std::hint::black_box;
use std::time::Instant;

use dnads::apt::AugmentedPersistentTree;
use dnads::fractal::{FractalConfig, FractalDelta};
use dnads::single_base::SingleBaseDelta;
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
        bits * 2.0 - 1.0
    }
}

/// Runs `f` with warmup and returns median nanoseconds per call.
fn bench_ns<F: FnMut() -> f64>(iters: usize, mut f: F) -> (f64, f64) {
    // Warmup
    let mut last = 0.0;
    for _ in 0..iters.clamp(3, 50) {
        last = black_box(f());
    }
    let samples = 11;
    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..iters {
            last = black_box(f());
        }
        let elapsed = t0.elapsed().as_nanos() as f64 / iters as f64;
        timings.push(elapsed);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (timings[samples / 2], last)
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 {
        format!("{:8.2} ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:8.2} us", ns / 1_000.0)
    } else {
        format!("{:8.1} ns", ns)
    }
}

fn fmt_bytes(b: usize) -> String {
    if b >= 1024 * 1024 {
        format!("{:.2} MB", b as f64 / (1024.0 * 1024.0))
    } else if b >= 1024 {
        format!("{:.2} KB", b as f64 / 1024.0)
    } else {
        format!("{} B", b)
    }
}

fn print_row(name: &str, dot_ns: f64, l2_ns: f64, apt_dot: f64, apt_l2: f64) {
    println!(
        "  {:<26} | dot: {} ({:7.1}x vs APT) | l2: {} ({:7.1}x vs APT)",
        name,
        fmt_ns(dot_ns),
        apt_dot / dot_ns,
        fmt_ns(l2_ns),
        apt_l2 / l2_ns,
    );
}

fn main() {
    let dim = 1_000_000usize;
    println!("==========================================================================================");
    println!(" DNADS Kill-Gate Benchmark Suite (N = {dim} dims, f32 values, f64 exact metadata)");
    println!("==========================================================================================\n");

    let mut rng = Rng::new(42);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    let dense_base = DenseVec::from_slice(&base);
    let single_base = SingleBaseDelta::from_slice(&base);
    let apt_base = AugmentedPersistentTree::from_slice(&base);
    let fractal_base = FractalDelta::from_slice(&base);

    // -------------------------------------------------------------------------
    // W1: Asymmetric Drift (|a| = 10, |b| = 20,000)
    // -------------------------------------------------------------------------
    println!("[W1] Asymmetric Drift: |a| = 10 edits, |b| = 20,000 edits (N = 1,000,000)");
    {
        let mut da = dense_base.fork();
        let mut db = dense_base.fork();
        let mut sa = single_base.fork();
        let mut sb = single_base.fork();
        let mut aa = apt_base.fork();
        let mut ab = apt_base.fork();
        let mut fa = fractal_base.fork();
        let mut fb = fractal_base.fork();

        for _ in 0..10 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32();
            da.set(idx, val);
            sa.set(idx, val);
            aa.set(idx, val);
            fa.set(idx, val);
        }
        for _ in 0..20_000 {
            let idx = rng.next_usize(dim);
            let val = rng.next_f32();
            db.set(idx, val);
            sb.set(idx, val);
            ab.set(idx, val);
            fb.set(idx, val);
        }

        let (d_dot, d_val) = bench_ns(20, || da.dot(&db));
        let (d_l2, _) = bench_ns(20, || da.distance_squared(&db));
        let (a_dot, a_val) = bench_ns(20, || aa.dot(&ab));
        let (a_l2, _) = bench_ns(20, || aa.distance_squared(&ab));
        let (s_dot, s_val) = bench_ns(5000, || sa.dot(&sb));
        let (s_l2, _) = bench_ns(5000, || sa.distance_squared(&sb));
        let (f_dot, f_val) = bench_ns(5000, || fa.dot(&fb));
        let (f_l2, _) = bench_ns(5000, || fa.distance_squared(&fb));

        assert!((d_val - a_val).abs() < 1e-2 && (d_val - s_val).abs() < 1e-2 && (d_val - f_val).abs() < 1e-2);

        print_row("DenseVec (full scan)", d_dot, d_l2, a_dot, a_l2);
        print_row("APT (CK2 baseline)", a_dot, a_l2, a_dot, a_l2);
        print_row("SingleBaseDelta (CK1)", s_dot, s_l2, a_dot, a_l2);
        print_row("FractalDelta (CK3)", f_dot, f_l2, a_dot, a_l2);
        println!();
    }

    // -------------------------------------------------------------------------
    // W2: Symmetric Scattered (|a| = 500, |b| = 500, 20% overlap)
    // -------------------------------------------------------------------------
    println!("[W2] Symmetric Scattered: |a| = 500 edits, |b| = 500 edits, 20% overlap (N = 1,000,000)");
    {
        let mut da = dense_base.fork();
        let mut db = dense_base.fork();
        let mut sa = single_base.fork();
        let mut sb = single_base.fork();
        let mut aa = apt_base.fork();
        let mut ab = apt_base.fork();
        let mut fa = fractal_base.fork();
        let mut fb = fractal_base.fork();

        let shared_indices: Vec<usize> = (0..100).map(|_| rng.next_usize(dim)).collect();
        for &idx in &shared_indices {
            let va = rng.next_f32();
            let vb = rng.next_f32();
            da.set(idx, va); sa.set(idx, va); aa.set(idx, va); fa.set(idx, va);
            db.set(idx, vb); sb.set(idx, vb); ab.set(idx, vb); fb.set(idx, vb);
        }
        for _ in 0..400 {
            let ia = rng.next_usize(dim);
            let va = rng.next_f32();
            da.set(ia, va); sa.set(ia, va); aa.set(ia, va); fa.set(ia, va);
            let ib = rng.next_usize(dim);
            let vb = rng.next_f32();
            db.set(ib, vb); sb.set(ib, vb); ab.set(ib, vb); fb.set(ib, vb);
        }

        let (d_dot, _) = bench_ns(20, || da.dot(&db));
        let (d_l2, _) = bench_ns(20, || da.distance_squared(&db));
        let (a_dot, _) = bench_ns(200, || aa.dot(&ab));
        let (a_l2, _) = bench_ns(200, || aa.distance_squared(&ab));
        let (s_dot, _) = bench_ns(2000, || sa.dot(&sb));
        let (s_l2, _) = bench_ns(2000, || sa.distance_squared(&sb));
        let (f_dot, _) = bench_ns(2000, || fa.dot(&fb));
        let (f_l2, _) = bench_ns(2000, || fa.distance_squared(&fb));

        print_row("DenseVec (full scan)", d_dot, d_l2, a_dot, a_l2);
        print_row("APT (CK2 baseline)", a_dot, a_l2, a_dot, a_l2);
        print_row("SingleBaseDelta (CK1)", s_dot, s_l2, a_dot, a_l2);
        print_row("FractalDelta (CK3)", f_dot, f_l2, a_dot, a_l2);
        println!();
    }

    // -------------------------------------------------------------------------
    // W3: Deep Fork Chain (200 sequential forks, 10 edits/fork) + Total RAM
    // -------------------------------------------------------------------------
    println!("[W3] Deep Fork Chain: 200 sequential forks x 10 edits/fork (N = 1,000,000)");
    {
        let chain_len = 200usize;
        let edits_per_fork = 10usize;
        let mut ops: Vec<Vec<(usize, f32)>> = Vec::with_capacity(chain_len);
        for _ in 0..chain_len {
            let mut step = Vec::with_capacity(edits_per_fork);
            for _ in 0..edits_per_fork {
                step.push((rng.next_usize(dim), rng.next_f32()));
            }
            ops.push(step);
        }

        let t_apt = Instant::now();
        let mut apt_chain = vec![apt_base.fork()];
        for step in &ops {
            let mut v = apt_chain.last().unwrap().fork();
            for &(i, val) in step {
                v.set(i, val);
            }
            apt_chain.push(v);
        }
        let apt_build_ms = t_apt.elapsed().as_secs_f64() * 1000.0;

        let t_single = Instant::now();
        let mut single_chain = vec![single_base.fork()];
        for step in &ops {
            let mut v = single_chain.last().unwrap().fork();
            for &(i, val) in step {
                v.set(i, val);
            }
            single_chain.push(v);
        }
        let single_build_ms = t_single.elapsed().as_secs_f64() * 1000.0;

        let t_frac = Instant::now();
        let mut frac_chain = vec![fractal_base.fork()];
        for step in &ops {
            let mut v = frac_chain.last().unwrap().fork();
            for &(i, val) in step {
                v.set(i, val);
            }
            frac_chain.push(v);
        }
        let frac_build_ms = t_frac.elapsed().as_secs_f64() * 1000.0;

        // Deduplicated total RAM across all 201 versions:
        let dense_ram = (chain_len + 1) * dim * std::mem::size_of::<f32>();
        let apt_refs: Vec<&AugmentedPersistentTree> = apt_chain.iter().collect();
        let apt_ram = AugmentedPersistentTree::total_unique_bytes(&apt_refs);
        let single_ram = dim * 4 + single_chain.iter().map(|v| v.incremental_bytes()).sum::<usize>();
        let frac_refs: Vec<&FractalDelta> = frac_chain.iter().collect();
        let frac_ram = FractalDelta::total_unique_bytes(&frac_refs);

        println!("  Build 200 forks + 2,000 edits | Total Deduplicated RAM (201 versions):");
        println!("    DenseVec (theoretical) : N/A          | RAM: {}", fmt_bytes(dense_ram));
        println!("    APT (CK2 baseline)     : {:7.2} ms   | RAM: {}", apt_build_ms, fmt_bytes(apt_ram));
        println!("    SingleBaseDelta (CK1)  : {:7.2} ms   | RAM: {}", single_build_ms, fmt_bytes(single_ram));
        println!("    FractalDelta (CK3)     : {:7.2} ms   | RAM: {} ({:.1}x smaller than APT)", frac_build_ms, fmt_bytes(frac_ram), apt_ram as f64 / frac_ram as f64);

        // Query distant ancestor vs tip: v[10] vs v[195]
        let (a_dot, _) = bench_ns(100, || apt_chain[10].dot(&apt_chain[195]));
        let (a_l2, _) = bench_ns(100, || apt_chain[10].distance_squared(&apt_chain[195]));
        let (s_dot, _) = bench_ns(2000, || single_chain[10].dot(&single_chain[195]));
        let (s_l2, _) = bench_ns(2000, || single_chain[10].distance_squared(&single_chain[195]));
        let (f_dot, _) = bench_ns(2000, || frac_chain[10].dot(&frac_chain[195]));
        let (f_l2, _) = bench_ns(2000, || frac_chain[10].distance_squared(&frac_chain[195]));

        println!("  Query (v[10] vs v[195] — 100 edits vs 1,950 edits):");
        print_row("APT (CK2 baseline)", a_dot, a_l2, a_dot, a_l2);
        print_row("SingleBaseDelta (CK1)", s_dot, s_l2, a_dot, a_l2);
        print_row("FractalDelta (CK3)", f_dot, f_l2, a_dot, a_l2);
        println!();
    }

    // -------------------------------------------------------------------------
    // W4: Local Hotspot + Rebase (A edits 500 keys in 2 chunks -> local rebase; B edits 20 keys)
    // -------------------------------------------------------------------------
    println!("[W4] Local Hotspot + Adaptive Chunk Rebase: A edits 500 keys in 2 chunks, B edits 20 keys");
    {
        let mut aa = apt_base.fork();
        let mut ab = apt_base.fork();
        let mut sa = single_base.fork();
        let mut sb = single_base.fork();
        let mut fa = fractal_base.fork();
        let mut fb = fractal_base.fork();

        // A hits chunks 0 and 1 heavily (250 edits each > threshold 128 => triggers local rebase!)
        for i in 0..250 {
            let i0 = i * 13;
            let i1 = 4096 + i * 13;
            let v0 = rng.next_f32();
            let v1 = rng.next_f32();
            aa.set(i0, v0); sa.set(i0, v0); fa.set(i0, v0);
            aa.set(i1, v1); sa.set(i1, v1); fa.set(i1, v1);
        }
        // B edits 19 scattered keys outside hotspot + 1 key inside chunk 0
        let v_hit = rng.next_f32();
        ab.set(13, v_hit); sb.set(13, v_hit); fb.set(13, v_hit);
        for _ in 0..19 {
            let idx = 8192 + rng.next_usize(dim - 8192);
            let v = rng.next_f32();
            ab.set(idx, v); sb.set(idx, v); fb.set(idx, v);
        }

        let (a_dot, _) = bench_ns(500, || aa.dot(&ab));
        let (a_l2, _) = bench_ns(500, || aa.distance_squared(&ab));
        let (s_dot, _) = bench_ns(5000, || sa.dot(&sb));
        let (s_l2, _) = bench_ns(5000, || sa.distance_squared(&sb));
        let (f_dot, _) = bench_ns(2000, || fa.dot(&fb));
        let (f_l2, _) = bench_ns(2000, || fa.distance_squared(&fb));

        print_row("APT (CK2 baseline)", a_dot, a_l2, a_dot, a_l2);
        print_row("SingleBaseDelta (CK1)", s_dot, s_l2, a_dot, a_l2);
        print_row("FractalDelta (CK3)", f_dot, f_l2, a_dot, a_l2);
        println!();
    }

    // -------------------------------------------------------------------------
    // W5: Adversarial High Drift (50% of coordinates modified across all chunks)
    // -------------------------------------------------------------------------
    println!("[W5] Adversarial High Drift: A and B each modify 500,000 / 1,000,000 dims (50%)");
    {
        let mut da = dense_base.fork();
        let mut db = dense_base.fork();
        let mut aa = apt_base.fork();
        let mut ab = apt_base.fork();
        let mut sa = single_base.fork();
        let mut sb = single_base.fork();
        let mut fa = FractalDelta::from_slice_with_config(&base, FractalConfig::default());
        let mut fb = fa.fork();

        for i in (0..dim).step_by(2) {
            let va = rng.next_f32();
            let vb = rng.next_f32();
            da.set(i, va); aa.set(i, va); sa.set(i, va); fa.set(i, va);
            db.set(i + 1, vb); ab.set(i + 1, vb); sb.set(i + 1, vb); fb.set(i + 1, vb);
        }

        let (d_dot, _) = bench_ns(10, || da.dot(&db));
        let (d_l2, _) = bench_ns(10, || da.distance_squared(&db));
        let (a_dot, _) = bench_ns(10, || aa.dot(&ab));
        let (a_l2, _) = bench_ns(10, || aa.distance_squared(&ab));
        let (s_dot, _) = bench_ns(5, || sa.dot(&sb));
        let (s_l2, _) = bench_ns(5, || sa.distance_squared(&sb));
        let (f_dot, _) = bench_ns(10, || fa.dot(&fb));
        let (f_l2, _) = bench_ns(10, || fa.distance_squared(&fb));

        print_row("DenseVec (full scan)", d_dot, d_l2, a_dot, a_l2);
        print_row("APT (CK2 baseline)", a_dot, a_l2, a_dot, a_l2);
        print_row("SingleBaseDelta (CK1)", s_dot, s_l2, a_dot, a_l2);
        print_row("FractalDelta (CK3)", f_dot, f_l2, a_dot, a_l2);
    }
}
