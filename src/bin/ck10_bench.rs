//! CK10 Latency Benchmark (Pure System Allocator — NO CountingAlloc!)
//!
//! Compares `BitDeltaSet` (Boolean XOR-Delta Algebra + DenseOverlay) against:
//!   - `DenseBitset` (flat AVX2/POPCNT `u64` words)
//!   - `RoaringCowBitmap` (16-bit container Copy-on-Write Roaring Bitmap)
//!
//! Across 4 workloads:
//!   1. REAL Redis Git Binary File-Set (`data/redis_files.dat`, 2,000 commits, N=2,639)
//!   2. 10,000 Dense Evolving Bitsets (N=1,000,000, 50% density, 4 flips/ver, Tree + Linear)
//!   3. 100,000 Dense Evolving Bitsets (N=1,000,000, 50% density, 4 flips/ver — DenseBitset 11.9 GiB OOM!)
//!   4. Falsification: 1,000 Ultra-Sparse Independent Bitsets (N=1,000,000, 100 ones/set)

use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::time::{Duration, Instant};

use dnads::bitset::{BitBatchEngine, BitDeltaSet, DenseBitset, RoaringCowBitmap};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x; x
    }
    #[inline]
    fn next_usize(&mut self, b: usize) -> usize { (self.next_u64() as usize) % b }
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 { format!("{:7.2}ms", ns / 1_000_000.0) }
    else if ns >= 1_000.0 { format!("{:7.2}us", ns / 1_000.0) }
    else { format!("{:7.1}ns", ns) }
}

fn bench_ns<T, F: FnMut() -> T>(target: Duration, samples: usize, mut f: F) -> f64 {
    black_box(f());
    let t0 = Instant::now();
    black_box(f());
    let one = t0.elapsed().as_nanos().max(1) as u64;
    let iters = (target.as_nanos() as u64 / one).clamp(1, 30_000) as usize;
    let mut ts = Vec::with_capacity(samples);
    for _ in 0..samples {
        let s = Instant::now();
        for _ in 0..iters { black_box(f()); }
        ts.push(s.elapsed().as_nanos() as f64 / iters as f64);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[samples / 2]
}

fn load_redis_files(path: &str) -> (usize, Vec<u64>, Vec<(usize, Vec<(usize, bool)>)>) {
    let f = File::open(path).expect("open redis_files.dat");
    let mut lines = BufReader::new(f).lines();
    let header = lines.next().unwrap().unwrap();
    let mut hp = header.split_whitespace();
    let dim: usize = hp.next().unwrap().parse().unwrap();
    let num_commits: usize = hp.next().unwrap().parse().unwrap();

    let mut base_words = vec![0u64; dim.div_ceil(64)];
    let base_line = lines.next().unwrap().unwrap();
    let mut bp = base_line.split_whitespace();
    let _nnz: usize = bp.next().unwrap().parse().unwrap();
    for tok in bp {
        let (k, v) = tok.split_once(':').unwrap();
        let idx: usize = k.parse().unwrap();
        let val: f32 = v.parse().unwrap();
        if val != 0.0 {
            base_words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    let mut steps = Vec::with_capacity(num_commits - 1);
    for line in lines {
        let l = line.unwrap();
        if l.trim().is_empty() { continue; }
        let mut p = l.split_whitespace();
        let parent: usize = p.next().unwrap().parse().unwrap();
        let n_edits: usize = p.next().unwrap().parse().unwrap();
        let mut edits = Vec::with_capacity(n_edits);
        for tok in p {
            let (k, v) = tok.split_once(':').unwrap();
            edits.push((k.parse::<usize>().unwrap(), v.parse::<f32>().unwrap() != 0.0));
        }
        steps.push((parent, edits));
    }
    (dim, base_words, steps)
}

fn main() {
    let mut csv = File::create("results/ck10_bench.csv").expect("create results/ck10_bench.csv");
    writeln!(csv, "workload,structure,build_ms,near_ns,far_ns,rand200_ns,top10_1t_ms,top10_4t_ms").unwrap();

    // =========================================================================
    // 1. REAL REDIS GIT BINARY FILE-SET (2,000 commits, N=2,639)
    // =========================================================================
    println!("=================================================================================================");
    println!("CK10-1: REAL REDIS GIT BINARY FILE-SET (data/redis_files.dat, 2,000 commits, N=2,639)");
    println!("=================================================================================================");
    {
        let (dim, base_words, steps) = load_redis_files("data/redis_files.dat");
        let k = steps.len() + 1;
        let last = k - 1;
        let mut rng = Rng::new(0xC10_1111);
        let pairs: Vec<(usize, usize)> = (0..200).map(|_| (rng.next_usize(k), rng.next_usize(k))).collect();
        let q_words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let q_dense = DenseBitset::from_words(dim, &q_words);

        let t0 = Instant::now();
        let mut d_vers = Vec::with_capacity(k);
        d_vers.push(DenseBitset::from_words(dim, &base_words));
        for (p, edits) in &steps {
            let mut v = d_vers[*p].fork();
            for &(i, b) in edits { v.set(i, b); }
            d_vers.push(v);
        }
        let d_build = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let mut r_vers = Vec::with_capacity(k);
        r_vers.push(RoaringCowBitmap::from_words(dim, &base_words));
        for (p, edits) in &steps {
            let mut v = r_vers[*p].fork();
            for &(i, b) in edits { v.set(i, b); }
            r_vers.push(v);
        }
        let r_build = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let mut b_vers = Vec::with_capacity(k);
        b_vers.push(BitDeltaSet::from_words(dim, &base_words));
        for (p, edits) in &steps {
            let mut v = b_vers[*p].fork();
            for &(i, b) in edits { v.set(i, b); }
            b_vers.push(v);
        }
        let b_build = t0.elapsed().as_secs_f64() * 1e3;
        let b_refs: Vec<&BitDeltaSet> = b_vers.iter().collect();

        // Oracle verify
        for &(i, j) in &pairs {
            assert_eq!(b_vers[i].intersection_count(&b_vers[j]), d_vers[i].intersection_count(&d_vers[j]));
            assert_eq!(r_vers[i].intersection_count(&r_vers[j]), d_vers[i].intersection_count(&d_vers[j]));
        }

        let dur = Duration::from_millis(20);
        println!(
            "{:<20} | {:>8} | {:>9} | {:>9} | {:>9} | {:>10} | {:>10}",
            "Structure", "Build", "Near Jac", "Far Jac", "Rand200", "Top10(1T)", "Top10(4T)"
        );
        println!("{}", "-".repeat(90));

        let d_near = bench_ns(dur, 11, || black_box(&d_vers[last - 1]).jaccard(black_box(&d_vers[last])));
        let d_far = bench_ns(dur, 11, || black_box(&d_vers[0]).jaccard(black_box(&d_vers[last])));
        let d_rand = bench_ns(dur, 9, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&d_vers[i]).jaccard(black_box(&d_vers[j])); }
            s
        }) / 200.0;
        let d_top1 = bench_ns(Duration::from_millis(40), 7, || {
            let mut sc: Vec<(usize, f64)> = d_vers.iter().enumerate().map(|(i, v)| (i, q_dense.jaccard(v))).collect();
            sc.sort_by(|a, b| b.1.total_cmp(&a.1));
            sc.truncate(10);
            sc
        }) / 1e6;

        let r_near = bench_ns(dur, 11, || black_box(&r_vers[last - 1]).jaccard(black_box(&r_vers[last])));
        let r_far = bench_ns(dur, 11, || black_box(&r_vers[0]).jaccard(black_box(&r_vers[last])));
        let r_rand = bench_ns(dur, 9, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&r_vers[i]).jaccard(black_box(&r_vers[j])); }
            s
        }) / 200.0;
        let q_roar = RoaringCowBitmap::from_words(dim, &q_words);
        let r_top1 = bench_ns(Duration::from_millis(40), 7, || {
            let mut sc: Vec<(usize, f64)> = r_vers.iter().enumerate().map(|(i, v)| (i, q_roar.jaccard(v))).collect();
            sc.sort_by(|a, b| b.1.total_cmp(&a.1));
            sc.truncate(10);
            sc
        }) / 1e6;

        let b_near = bench_ns(dur, 11, || black_box(&b_vers[last - 1]).jaccard(black_box(&b_vers[last])));
        let b_far = bench_ns(dur, 11, || black_box(&b_vers[0]).jaccard(black_box(&b_vers[last])));
        let b_rand = bench_ns(dur, 9, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&b_vers[i]).jaccard(black_box(&b_vers[j])); }
            s
        }) / 200.0;
        let b_top1 = bench_ns(Duration::from_millis(40), 7, || BitBatchEngine::top_k_jaccard(black_box(&q_words), black_box(&b_refs), 10, 1)) / 1e6;
        let b_top4 = bench_ns(Duration::from_millis(40), 7, || BitBatchEngine::top_k_jaccard(black_box(&q_words), black_box(&b_refs), 10, 4)) / 1e6;

        println!("{:<20} | {:>6.2}ms | {:>9} | {:>9} | {:>9} | {:>8.3}ms | {:>10}", "DenseBitset", d_build, fmt_ns(d_near), fmt_ns(d_far), fmt_ns(d_rand), d_top1, "—");
        println!("{:<20} | {:>6.2}ms | {:>9} | {:>9} | {:>9} | {:>8.3}ms | {:>10}", "RoaringCowBitmap", r_build, fmt_ns(r_near), fmt_ns(r_far), fmt_ns(r_rand), r_top1, "—");
        println!("{:<20} | {:>6.2}ms | {:>9} | {:>9} | {:>9} | {:>8.3}ms | {:>8.3}ms\n", "BitDeltaSet (CK10)", b_build, fmt_ns(b_near), fmt_ns(b_far), fmt_ns(b_rand), b_top1, b_top4);

        writeln!(csv, "redis_files_2000,DenseBitset,{d_build:.3},{d_near:.2},{d_far:.2},{d_rand:.2},{d_top1:.4},0").unwrap();
        writeln!(csv, "redis_files_2000,RoaringCowBitmap,{r_build:.3},{r_near:.2},{r_far:.2},{r_rand:.2},{r_top1:.4},0").unwrap();
        writeln!(csv, "redis_files_2000,BitDeltaSet,{b_build:.3},{b_near:.2},{b_far:.2},{b_rand:.2},{b_top1:.4},{b_top4:.4}").unwrap();
    }

    // =========================================================================
    // 2. 10,000 DENSE EVOLVING BITSETS (N=1,000,000, 50% density, 4 flips/ver)
    // =========================================================================
    for &(label, is_linear) in &[("10k_1m_tree_50pct", false), ("10k_1m_linear_50pct", true)] {
        println!("=================================================================================================");
        println!("CK10-2: {} (K=10,000, N=1,000,000 bits, 50% density, 4 flips/ver)", label);
        println!("=================================================================================================");
        let dim = 1_000_000usize;
        let k = 10_000usize;
        let mut rng = Rng::new(if is_linear { 0xC10_2222 } else { 0xC10_3333 });
        let base_words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let ops: Vec<(usize, [usize; 4])> = (1..k)
            .map(|step| {
                let p = if is_linear { step - 1 } else { rng.next_usize(step) };
                (p, [rng.next_usize(dim), rng.next_usize(dim), rng.next_usize(dim), rng.next_usize(dim)])
            })
            .collect();
        let pairs: Vec<(usize, usize)> = (0..200).map(|_| (rng.next_usize(k), rng.next_usize(k))).collect();
        let q_words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let q_dense = DenseBitset::from_words(dim, &q_words);
        let q_roar = RoaringCowBitmap::from_words(dim, &q_words);

        let t0 = Instant::now();
        let mut d_vers = Vec::with_capacity(k);
        d_vers.push(DenseBitset::from_words(dim, &base_words));
        for &(p, flips) in &ops {
            let mut v = d_vers[p].fork();
            for i in flips { v.flip(i); }
            d_vers.push(v);
        }
        let d_build = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let mut r_vers = Vec::with_capacity(k);
        r_vers.push(RoaringCowBitmap::from_words(dim, &base_words));
        for &(p, flips) in &ops {
            let mut v = r_vers[p].fork();
            for i in flips { v.flip(i); }
            r_vers.push(v);
        }
        let r_build = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let mut b_vers = Vec::with_capacity(k);
        b_vers.push(BitDeltaSet::from_words(dim, &base_words));
        for &(p, flips) in &ops {
            let mut v = b_vers[p].fork();
            for i in flips { v.flip(i); }
            b_vers.push(v);
        }
        let b_build = t0.elapsed().as_secs_f64() * 1e3;
        let b_refs: Vec<&BitDeltaSet> = b_vers.iter().collect();

        // Oracle verify
        for &(i, j) in &pairs[..20] {
            assert_eq!(b_vers[i].intersection_count(&b_vers[j]), d_vers[i].intersection_count(&d_vers[j]));
            assert_eq!(r_vers[i].intersection_count(&r_vers[j]), d_vers[i].intersection_count(&d_vers[j]));
        }

        let dur = Duration::from_millis(25);
        println!(
            "{:<20} | {:>8} | {:>9} | {:>9} | {:>9} | {:>10} | {:>10}",
            "Structure", "Build", "Near Jac", "Far Jac", "Rand200", "Top10(1T)", "Top10(4T)"
        );
        println!("{}", "-".repeat(90));

        let last = k - 1;
        let d_near = bench_ns(dur, 7, || black_box(&d_vers[last - 1]).jaccard(black_box(&d_vers[last])));
        let d_far = bench_ns(dur, 7, || black_box(&d_vers[0]).jaccard(black_box(&d_vers[last])));
        let d_rand = bench_ns(Duration::from_millis(50), 5, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&d_vers[i]).jaccard(black_box(&d_vers[j])); }
            s
        }) / 200.0;
        let d_top1 = bench_ns(Duration::from_millis(120), 3, || {
            let mut sc: Vec<(usize, f64)> = d_vers.iter().enumerate().map(|(i, v)| (i, q_dense.jaccard(v))).collect();
            sc.sort_by(|a, b| b.1.total_cmp(&a.1));
            sc.truncate(10);
            sc
        }) / 1e6;

        let r_near = bench_ns(dur, 7, || black_box(&r_vers[last - 1]).jaccard(black_box(&r_vers[last])));
        let r_far = bench_ns(dur, 7, || black_box(&r_vers[0]).jaccard(black_box(&r_vers[last])));
        let r_rand = bench_ns(Duration::from_millis(50), 5, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&r_vers[i]).jaccard(black_box(&r_vers[j])); }
            s
        }) / 200.0;
        let r_top1 = bench_ns(Duration::from_millis(120), 3, || {
            let mut sc: Vec<(usize, f64)> = r_vers.iter().enumerate().map(|(i, v)| (i, q_roar.jaccard(v))).collect();
            sc.sort_by(|a, b| b.1.total_cmp(&a.1));
            sc.truncate(10);
            sc
        }) / 1e6;

        let b_near = bench_ns(dur, 11, || black_box(&b_vers[last - 1]).jaccard(black_box(&b_vers[last])));
        let b_far = bench_ns(dur, 11, || black_box(&b_vers[0]).jaccard(black_box(&b_vers[last])));
        let b_rand = bench_ns(Duration::from_millis(50), 7, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&b_vers[i]).jaccard(black_box(&b_vers[j])); }
            s
        }) / 200.0;
        let b_top1 = bench_ns(Duration::from_millis(100), 5, || BitBatchEngine::top_k_jaccard(black_box(&q_words), black_box(&b_refs), 10, 1)) / 1e6;
        let b_top4 = bench_ns(Duration::from_millis(100), 5, || BitBatchEngine::top_k_jaccard(black_box(&q_words), black_box(&b_refs), 10, 4)) / 1e6;

        println!("{:<20} | {:>6.1}ms | {:>9} | {:>9} | {:>9} | {:>8.2}ms | {:>10}", "DenseBitset", d_build, fmt_ns(d_near), fmt_ns(d_far), fmt_ns(d_rand), d_top1, "—");
        println!("{:<20} | {:>6.1}ms | {:>9} | {:>9} | {:>9} | {:>8.2}ms | {:>10}", "RoaringCowBitmap", r_build, fmt_ns(r_near), fmt_ns(r_far), fmt_ns(r_rand), r_top1, "—");
        println!("{:<20} | {:>6.1}ms | {:>9} | {:>9} | {:>9} | {:>8.2}ms | {:>8.2}ms\n", "BitDeltaSet (CK10)", b_build, fmt_ns(b_near), fmt_ns(b_far), fmt_ns(b_rand), b_top1, b_top4);

        writeln!(csv, "{label},DenseBitset,{d_build:.3},{d_near:.2},{d_far:.2},{d_rand:.2},{d_top1:.4},0").unwrap();
        writeln!(csv, "{label},RoaringCowBitmap,{r_build:.3},{r_near:.2},{r_far:.2},{r_rand:.2},{r_top1:.4},0").unwrap();
        writeln!(csv, "{label},BitDeltaSet,{b_build:.3},{b_near:.2},{b_far:.2},{b_rand:.2},{b_top1:.4},{b_top4:.4}").unwrap();
    }

    // =========================================================================
    // 3. 100,000 DENSE EVOLVING BITSETS (N=1,000,000, 50% density — Dense=11.92 GiB OOM!)
    // =========================================================================
    println!("=================================================================================================");
    println!("CK10-3: 100,000 BITSETS (N=1,000,000 bits, 50% density, 4 flips/ver — Dense=11.92 GiB OOM!)");
    println!("=================================================================================================");
    {
        let dim = 1_000_000usize;
        let k = 100_000usize;
        let mut rng = Rng::new(0xC10_4444);
        let base_words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let t0 = Instant::now();
        let mut b_vers = Vec::with_capacity(k);
        b_vers.push(BitDeltaSet::from_words(dim, &base_words));
        for step in 1..k {
            let p = rng.next_usize(step);
            let mut v = b_vers[p].fork();
            for _ in 0..4 { v.flip(rng.next_usize(dim)); }
            b_vers.push(v);
        }
        let b_build = t0.elapsed().as_secs_f64() * 1e3;
        let b_refs: Vec<&BitDeltaSet> = b_vers.iter().collect();
        let pairs: Vec<(usize, usize)> = (0..200).map(|_| (rng.next_usize(k), rng.next_usize(k))).collect();
        let q_words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();

        let b_rand = bench_ns(Duration::from_millis(50), 7, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&b_vers[i]).jaccard(black_box(&b_vers[j])); }
            s
        }) / 200.0;
        let b_top1 = bench_ns(Duration::from_millis(120), 5, || BitBatchEngine::top_k_jaccard(black_box(&q_words), black_box(&b_refs), 10, 1)) / 1e6;
        let b_top4 = bench_ns(Duration::from_millis(120), 5, || BitBatchEngine::top_k_jaccard(black_box(&q_words), black_box(&b_refs), 10, 4)) / 1e6;
        println!(
            "BitDeltaSet 100K×1M: Build={:.1}ms | Rand200={} | Top-10 Exact Jaccard 1T={:.2}ms | 4T={:.2}ms\n",
            b_build, fmt_ns(b_rand), b_top1, b_top4
        );
        writeln!(csv, "100k_1m_tree_50pct,BitDeltaSet,{b_build:.3},0,0,{b_rand:.2},{b_top1:.4},{b_top4:.4}").unwrap();
    }

    // =========================================================================
    // 4. FALSIFICATION TEST: Ultra-Sparse Independent Sets (N=1,000,000, 100 ones/set)
    // =========================================================================
    println!("=================================================================================================");
    println!("CK10-4 (FALSIFICATION): ULTRA-SPARSE INDEPENDENT SETS (K=1,000, N=1,000,000, 100 ones/set)");
    println!("=================================================================================================");
    {
        let dim = 1_000_000usize;
        let k = 1_000usize;
        let mut rng = Rng::new(0xC10_5555);
        let zero_words = vec![0u64; dim.div_ceil(64)];
        let doc_ones: Vec<Vec<usize>> = (0..k)
            .map(|_| (0..100).map(|_| rng.next_usize(dim)).collect())
            .collect();
        let pairs: Vec<(usize, usize)> = (0..200).map(|_| (rng.next_usize(k), rng.next_usize(k))).collect();

        let t0 = Instant::now();
        let r_root = RoaringCowBitmap::from_words(dim, &zero_words);
        let mut r_vers = Vec::with_capacity(k);
        for ones in &doc_ones {
            let mut v = r_root.fork();
            for &i in ones { v.set(i, true); }
            r_vers.push(v);
        }
        let r_build = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let b_root = BitDeltaSet::from_words(dim, &zero_words);
        let mut b_vers = Vec::with_capacity(k);
        for ones in &doc_ones {
            let mut v = b_root.fork();
            for &i in ones { v.set(i, true); }
            b_vers.push(v);
        }
        let b_build = t0.elapsed().as_secs_f64() * 1e3;

        let r_rand = bench_ns(Duration::from_millis(40), 9, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&r_vers[i]).jaccard(black_box(&r_vers[j])); }
            s
        }) / 200.0;
        let b_rand = bench_ns(Duration::from_millis(40), 9, || {
            let mut s = 0.0;
            for &(i, j) in &pairs { s += black_box(&b_vers[i]).jaccard(black_box(&b_vers[j])); }
            s
        }) / 200.0;
        println!("  RoaringCowBitmap  : Build={:.2}ms | Rand200 Jaccard={}", r_build, fmt_ns(r_rand));
        println!("  BitDeltaSet (CK10): Build={:.2}ms | Rand200 Jaccard={}\n", b_build, fmt_ns(b_rand));
        writeln!(csv, "ultrasparse_indep_1k,RoaringCowBitmap,{r_build:.3},0,0,{r_rand:.2},0,0").unwrap();
        writeln!(csv, "ultrasparse_indep_1k,BitDeltaSet,{b_build:.3},0,0,{b_rand:.2},0,0").unwrap();
    }
    println!("Saved results/ck10_bench.csv");
}
