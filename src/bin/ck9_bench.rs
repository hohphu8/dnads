//! CK9 DAG-Memoized Batch Algebra & 1-vs-K Exact Search Benchmark (Pure System Allocator!)
//!
//! Evaluates:
//! 1. CK9-A: 1-vs-K Exact Top-10 Cosine Search (100% Exact Recall, Zero Index Build Time)
//!    - A1: REAL Redis Git tokens (K=500, N=38,529)
//!    - A2: Branching World-State / Agent Memory (K=10,000, N=100,000, 16 edits/ver)
//!    - A3: Large-Scale 100K Persistent Versions (K=100,000, N=100,000, 8 edits/ver — 40 GiB Dense OOM!)
//! 2. CK9-B: Exact Centroid (Mean Vector)
//!    - B1: REAL Redis Git (K=500, N=38,529)
//!    - B2: K=10,000 versions on N=100,000 (vs DenseVec)
//!    - B3: K=100,000 versions on N=1,000,000 (400 GiB Dense OOM!)
//! 3. CK9-C: Exact Pairwise Gram Matrix (K=256 x 256, N=100,000)

use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::time::{Duration, Instant};

use dnads::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::batch::BatchSearchEngine;
use dnads::{AlgebraVec, DenseVec};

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
    #[inline]
    fn next_f32(&mut self) -> f32 { ((self.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0 }
}

fn fmt_ms(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:7.2} s", ms / 1000.0)
    } else if ms >= 1.0 {
        format!("{:7.2}ms", ms)
    } else {
        format!("{:7.1}us", ms * 1000.0)
    }
}

fn bench_ms<T, F: FnMut() -> T>(target: Duration, samples: usize, mut f: F) -> f64 {
    black_box(f());
    let t0 = Instant::now();
    black_box(f());
    let one = t0.elapsed().as_nanos().max(1) as u64;
    let iters = (target.as_nanos() as u64 / one).clamp(1, 500) as usize;
    let mut ts = Vec::with_capacity(samples);
    for _ in 0..samples {
        let s = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        ts.push(s.elapsed().as_secs_f64() * 1000.0 / iters as f64);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[samples / 2]
}

fn load_git_dataset(path: &str) -> (usize, Vec<f32>, Vec<(usize, Vec<(usize, f32)>)>) {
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
        if l.trim().is_empty() { continue; }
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
    (dim, base, steps)
}

fn dense_top_k_cosine(query: &[f32], corpus: &[DenseVec], k: usize) -> Vec<(usize, f64)> {
    let q = DenseVec::from_slice(query);
    let mut scores: Vec<(usize, f64)> = corpus.iter().enumerate().map(|(i, v)| (i, q.cosine(v))).collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores.truncate(k);
    scores
}

fn dense_top_k_cosine_parallel(query: &[f32], corpus: &[DenseVec], k: usize, threads: usize) -> Vec<(usize, f64)> {
    let q = DenseVec::from_slice(query);
    let n = corpus.len();
    let chunk = n.div_ceil(threads);
    let mut scores = vec![0.0f64; n];
    std::thread::scope(|s| {
        let q_ref = &q;
        for (ti, out_slice) in scores.chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let end = (start + out_slice.len()).min(n);
            let sub = &corpus[start..end];
            s.spawn(move || {
                for (o, v) in out_slice.iter_mut().zip(sub.iter()) {
                    *o = q_ref.cosine(v);
                }
            });
        }
    });
    let mut idx_scores: Vec<(usize, f64)> = scores.into_iter().enumerate().collect();
    idx_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    idx_scores.truncate(k);
    idx_scores
}

fn dense_centroid(corpus: &[DenseVec]) -> Vec<f32> {
    let dim = corpus[0].len();
    let mut acc = vec![0.0f64; dim];
    for v in corpus {
        for (a, &x) in acc.iter_mut().zip(v.as_slice().iter()) {
            *a += x as f64;
        }
    }
    let inv = 1.0 / (corpus.len() as f64);
    acc.into_iter().map(|x| (x * inv) as f32).collect()
}

fn main() {
    let mut csv = File::create("results/ck9_batch.csv").expect("create results/ck9_batch.csv");
    writeln!(csv, "benchmark,dim,k_versions,baseline,time_ms,speedup_vs_dense1t").unwrap();

    let mut rng = Rng::new(0xC9_2026_CAFE);
    let apt_cfg = AptConfig { branch_bits: 4, leaf_bits: 6 };

    // =========================================================================
    // A1 & B1: REAL REDIS GIT TOKENS (K=500, N=38,529)
    // =========================================================================
    println!("==========================================================================================");
    println!("CK9-A1 & B1: REAL REDIS GIT TOKENS (K=500 commits, N=38,529)");
    println!("==========================================================================================");
    {
        let (dim, base, steps) = load_git_dataset("data/redis_tokens.dat");
        let k_vers = steps.len() + 1;
        let mut d_vers = Vec::with_capacity(k_vers);
        let mut apt_vers = Vec::with_capacity(k_vers);
        let mut v2_vers = Vec::with_capacity(k_vers);
        d_vers.push(DenseVec::from_slice(&base));
        apt_vers.push(AugmentedPersistentTree::from_slice_with_config(&base, apt_cfg));
        v2_vers.push(AdaptiveV2::from_slice_with_config(&base, AdaptiveV2Config::default()));
        for (p, edits) in &steps {
            let mut dv = d_vers[*p].fork();
            let mut av = apt_vers[*p].fork();
            let mut vv = v2_vers[*p].fork();
            for &(i, val) in edits { dv.set(i, val); av.set(i, val); vv.set(i, val); }
            d_vers.push(dv); apt_vers.push(av); v2_vers.push(vv);
        }
        let v2_refs: Vec<&AdaptiveV2> = v2_vers.iter().collect();
        let query: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

        // Exactness check
        let exp_top = dense_top_k_cosine(&query, &d_vers, 10);
        let got_top = BatchSearchEngine::top_k_cosine(&query, &v2_refs, 10);
        for r in 0..10 {
            assert_eq!(exp_top[r].0, got_top[r].index, "Redis Top-10 rank {r} mismatch");
        }

        let t_d1 = bench_ms(Duration::from_millis(80), 7, || dense_top_k_cosine(black_box(&query), black_box(&d_vers), 10));
        let t_d4 = bench_ms(Duration::from_millis(80), 7, || dense_top_k_cosine_parallel(black_box(&query), black_box(&d_vers), 10, 4));
        let t_apt = bench_ms(Duration::from_millis(80), 5, || {
            let qa = AugmentedPersistentTree::from_slice_with_config(black_box(&query), apt_cfg);
            let mut s = 0.0;
            for v in &apt_vers { s += qa.cosine(v); }
            s
        });
        let t_ck9_1 = bench_ms(Duration::from_millis(80), 7, || BatchSearchEngine::top_k_cosine(black_box(&query), black_box(&v2_refs), 10));
        let t_ck9_4 = bench_ms(Duration::from_millis(80), 7, || BatchSearchEngine::top_k_cosine_parallel(black_box(&query), black_box(&v2_refs), 10, 4));

        println!("Top-10 Exact Cosine (100% recall verified):");
        println!("  DenseVec (1T)         : {} (  1.00x)", fmt_ms(t_d1));
        println!("  DenseVec (4T)         : {} ({:6.2}x)", fmt_ms(t_d4), t_d1 / t_d4);
        println!("  APT(16,64) (1T)       : {} ({:6.2}x)", fmt_ms(t_apt), t_d1 / t_apt);
        println!("  CK9 DAG-Memo (1T)     : {} ({:6.2}x)", fmt_ms(t_ck9_1), t_d1 / t_ck9_1);
        println!("  CK9 DAG-Memo (4T)     : {} ({:6.2}x)", fmt_ms(t_ck9_4), t_d1 / t_ck9_4);

        for (b, t) in [("DenseVec_1T", t_d1), ("DenseVec_4T", t_d4), ("APT_1T", t_apt), ("CK9_1T", t_ck9_1), ("CK9_4T", t_ck9_4)] {
            writeln!(csv, "top10_redis_500,{dim},{k_vers},{b},{t:.4},{:.2}", t_d1 / t).unwrap();
        }

        // Exact Centroid on Redis 500
        let c_exp = dense_centroid(&d_vers);
        let c_got = BatchSearchEngine::exact_centroid(&v2_refs);
        for i in 0..dim {
            assert!((c_exp[i] - c_got[i]).abs() <= 1e-4 * c_exp[i].abs().max(1.0));
        }
        let tc_d = bench_ms(Duration::from_millis(80), 7, || dense_centroid(black_box(&d_vers)));
        let tc_9 = bench_ms(Duration::from_millis(80), 7, || BatchSearchEngine::exact_centroid(black_box(&v2_refs)));
        println!("Exact Centroid (Redis 500 commits):");
        println!("  DenseVec mean         : {} (  1.00x)", fmt_ms(tc_d));
        println!("  CK9 DAG Centroid      : {} ({:6.2}x)\n", fmt_ms(tc_9), tc_d / tc_9);
        writeln!(csv, "centroid_redis_500,{dim},{k_vers},DenseVec_1T,{tc_d:.4},1.00").unwrap();
        writeln!(csv, "centroid_redis_500,{dim},{k_vers},CK9_1T,{tc_9:.4},{:.2}", tc_d / tc_9).unwrap();
    }

    // =========================================================================
    // A2 & B2: BRANCHING TREE K=10,000, N=100,000 (16 edits/ver) — vs DenseVec!
    // =========================================================================
    println!("==========================================================================================");
    println!("CK9-A2 & B2: BRANCHING TREE (K=10,000 versions, N=100,000, 16 edits/ver; DenseVec=3.81 GiB!)");
    println!("==========================================================================================");
    {
        let dim = 100_000usize;
        let k_vers = 10_000usize;
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let ops: Vec<(usize, Vec<(usize, f32)>)> = (1..k_vers)
            .map(|step| {
                let p = rng.next_usize(step);
                let edits = (0..16).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
                (p, edits)
            })
            .collect();

        let mut v2_vers = Vec::with_capacity(k_vers);
        v2_vers.push(AdaptiveV2::from_slice(&base));
        for (p, edits) in &ops {
            let mut vv = v2_vers[*p].fork();
            for &(i, val) in edits { vv.set(i, val); }
            v2_vers.push(vv);
        }
        let v2_refs: Vec<&AdaptiveV2> = v2_vers.iter().collect();
        let query: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

        // Build DenseVec (3.81 GiB — fits in our 10 GiB RAM!)
        let mut d_vers = Vec::with_capacity(k_vers);
        d_vers.push(DenseVec::from_slice(&base));
        for (p, edits) in &ops {
            let mut dv = d_vers[*p].fork();
            for &(i, val) in edits { dv.set(i, val); }
            d_vers.push(dv);
        }

        let exp_top = dense_top_k_cosine(&query, &d_vers, 10);
        let got_top1 = BatchSearchEngine::top_k_cosine(&query, &v2_refs, 10);
        let got_top4 = BatchSearchEngine::top_k_cosine_parallel(&query, &v2_refs, 10, 4);
        for r in 0..10 {
            assert_eq!(exp_top[r].0, got_top1[r].index, "10K Top-10 1T rank {r} mismatch");
            assert_eq!(exp_top[r].0, got_top4[r].index, "10K Top-10 4T rank {r} mismatch");
        }

        let t_d1 = bench_ms(Duration::from_millis(200), 3, || dense_top_k_cosine(black_box(&query), black_box(&d_vers), 10));
        let t_d4 = bench_ms(Duration::from_millis(200), 3, || dense_top_k_cosine_parallel(black_box(&query), black_box(&d_vers), 10, 4));
        let t_ck9_1 = bench_ms(Duration::from_millis(120), 5, || BatchSearchEngine::top_k_cosine(black_box(&query), black_box(&v2_refs), 10));
        let t_ck9_4 = bench_ms(Duration::from_millis(120), 5, || BatchSearchEngine::top_k_cosine_parallel(black_box(&query), black_box(&v2_refs), 10, 4));

        println!("Top-10 Exact Cosine (100% recall verified against 3.81 GiB DenseVec):");
        println!("  DenseVec (1T)         : {} (  1.00x)", fmt_ms(t_d1));
        println!("  DenseVec (4T)         : {} ({:6.2}x)", fmt_ms(t_d4), t_d1 / t_d4);
        println!("  CK9 DAG-Memo (1T)     : {} ({:6.2}x)", fmt_ms(t_ck9_1), t_d1 / t_ck9_1);
        println!("  CK9 DAG-Memo (4T)     : {} ({:6.2}x)", fmt_ms(t_ck9_4), t_d1 / t_ck9_4);

        for (b, t) in [("DenseVec_1T", t_d1), ("DenseVec_4T", t_d4), ("CK9_1T", t_ck9_1), ("CK9_4T", t_ck9_4)] {
            writeln!(csv, "top10_tree_10k,{dim},{k_vers},{b},{t:.4},{:.2}", t_d1 / t).unwrap();
        }

        // Exact Centroid on 10K versions
        let c_exp = dense_centroid(&d_vers);
        let c_got = BatchSearchEngine::exact_centroid(&v2_refs);
        for i in 0..dim {
            assert!((c_exp[i] - c_got[i]).abs() <= 1e-4 * c_exp[i].abs().max(1.0));
        }
        let tc_d = bench_ms(Duration::from_millis(200), 3, || dense_centroid(black_box(&d_vers)));
        let tc_9 = bench_ms(Duration::from_millis(120), 5, || BatchSearchEngine::exact_centroid(black_box(&v2_refs)));
        println!("Exact Centroid (10,000 versions, N=100,000):");
        println!("  DenseVec mean         : {} (  1.00x)", fmt_ms(tc_d));
        println!("  CK9 DAG Centroid      : {} ({:6.2}x)\n", fmt_ms(tc_9), tc_d / tc_9);
        writeln!(csv, "centroid_tree_10k,{dim},{k_vers},DenseVec_1T,{tc_d:.4},1.00").unwrap();
        writeln!(csv, "centroid_tree_10k,{dim},{k_vers},CK9_1T,{tc_9:.4},{:.2}", tc_d / tc_9).unwrap();

        // Drop 3.81 GiB DenseVec immediately before 100K run!
        drop(d_vers);
    }

    // =========================================================================
    // A3: LARGE-SCALE 100,000 VERSIONS (N=100,000, 8 edits/ver — DenseVec=40 GiB OOM!)
    // =========================================================================
    println!("==========================================================================================");
    println!("CK9-A3: 100,000 VERSIONS (N=100,000, 8 edits/ver — DenseVec requires 37.25 GiB RAM -> OOM!)");
    println!("==========================================================================================");
    for &(topo, is_linear) in &[("100k_tree", false), ("100k_linear", true)] {
        let dim = 100_000usize;
        let k_vers = 100_000usize;
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let t_b = Instant::now();
        let mut v2_vers = Vec::with_capacity(k_vers);
        v2_vers.push(AdaptiveV2::from_slice(&base));
        for step in 1..k_vers {
            let p = if is_linear { step - 1 } else { rng.next_usize(step) };
            let mut vv = v2_vers[p].fork();
            for _ in 0..8 {
                vv.set(rng.next_usize(dim), rng.next_f32());
            }
            v2_vers.push(vv);
        }
        let build_ms = t_b.elapsed().as_secs_f64() * 1000.0;
        let v2_refs: Vec<&AdaptiveV2> = v2_vers.iter().collect();
        let query: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

        let t_1t = bench_ms(Duration::from_millis(150), 5, || BatchSearchEngine::top_k_cosine(black_box(&query), black_box(&v2_refs), 10));
        let t_4t = bench_ms(Duration::from_millis(150), 5, || BatchSearchEngine::top_k_cosine_parallel(black_box(&query), black_box(&v2_refs), 10, 4));
        let t_cent = bench_ms(Duration::from_millis(150), 5, || BatchSearchEngine::exact_centroid(black_box(&v2_refs)));
        println!("[{}] Build={}:", topo, fmt_ms(build_ms));
        println!("  CK9 Top-10 Exact Cosine (1T): {}", fmt_ms(t_1t));
        println!("  CK9 Top-10 Exact Cosine (4T): {}", fmt_ms(t_4t));
        println!("  CK9 Exact Centroid (1T)     : {}", fmt_ms(t_cent));
        writeln!(csv, "top10_{topo},{dim},{k_vers},CK9_1T,{t_1t:.4},0.00").unwrap();
        writeln!(csv, "top10_{topo},{dim},{k_vers},CK9_4T,{t_4t:.4},0.00").unwrap();
        writeln!(csv, "centroid_{topo},{dim},{k_vers},CK9_1T,{t_cent:.4},0.00").unwrap();
    }

    // =========================================================================
    // B3: 100,000 VERSIONS ON N=1,000,000 (400 GiB DenseVec OOM!)
    // =========================================================================
    println!("\n==========================================================================================");
    println!("CK9-B3: 100,000 VERSIONS ON N=1,000,000 (2 edits/ver — DenseVec = 372.5 GiB OOM!)");
    println!("==========================================================================================");
    {
        let dim = 1_000_000usize;
        let k_vers = 100_000usize;
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let mut v2_vers = Vec::with_capacity(k_vers);
        v2_vers.push(AdaptiveV2::from_slice(&base));
        for step in 1..k_vers {
            let p = rng.next_usize(step);
            let mut vv = v2_vers[p].fork();
            vv.set(rng.next_usize(dim), rng.next_f32());
            vv.set(rng.next_usize(dim), rng.next_f32());
            v2_vers.push(vv);
        }
        let v2_refs: Vec<&AdaptiveV2> = v2_vers.iter().collect();
        let query: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let t_1t = bench_ms(Duration::from_millis(200), 5, || BatchSearchEngine::top_k_cosine(black_box(&query), black_box(&v2_refs), 10));
        let t_4t = bench_ms(Duration::from_millis(200), 5, || BatchSearchEngine::top_k_cosine_parallel(black_box(&query), black_box(&v2_refs), 10, 4));
        let t_cent = bench_ms(Duration::from_millis(200), 5, || BatchSearchEngine::exact_centroid(black_box(&v2_refs)));
        println!("  CK9 Top-10 Exact Cosine (1T): {}", fmt_ms(t_1t));
        println!("  CK9 Top-10 Exact Cosine (4T): {}", fmt_ms(t_4t));
        println!("  CK9 Exact Centroid (1T)     : {}", fmt_ms(t_cent));
        writeln!(csv, "top10_tree_100k_1m,{dim},{k_vers},CK9_1T,{t_1t:.4},0.00").unwrap();
        writeln!(csv, "top10_tree_100k_1m,{dim},{k_vers},CK9_4T,{t_4t:.4},0.00").unwrap();
        writeln!(csv, "centroid_tree_100k_1m,{dim},{k_vers},CK9_1T,{t_cent:.4},0.00").unwrap();
    }

    // =========================================================================
    // CK9-C: EXACT PAIRWISE GRAM MATRIX (K=256 x 256, N=100,000, Random Tree)
    // =========================================================================
    println!("\n==========================================================================================");
    println!("CK9-C: EXACT PAIRWISE GRAM MATRIX (K=256 x 256 = 32,896 pairs, N=100,000)");
    println!("==========================================================================================");
    {
        let dim = 100_000usize;
        let k = 256usize;
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let mut d_vers = vec![DenseVec::from_slice(&base)];
        let mut apt_vers = vec![AugmentedPersistentTree::from_slice_with_config(&base, apt_cfg)];
        let mut v2_vers = vec![AdaptiveV2::from_slice(&base)];
        for step in 1..k {
            let p = rng.next_usize(step);
            let mut dv = d_vers[p].fork();
            let mut av = apt_vers[p].fork();
            let mut vv = v2_vers[p].fork();
            for _ in 0..16 {
                let idx = rng.next_usize(dim);
                let val = rng.next_f32();
                dv.set(idx, val); av.set(idx, val); vv.set(idx, val);
            }
            d_vers.push(dv); apt_vers.push(av); v2_vers.push(vv);
        }
        let v2_refs: Vec<&AdaptiveV2> = v2_vers.iter().collect();

        let t_dense = bench_ms(Duration::from_millis(200), 3, || {
            let mut g = vec![0.0f64; k * k];
            for i in 0..k {
                g[i * k + i] = d_vers[i].norm_sq();
                for j in (i + 1)..k {
                    let d = d_vers[i].dot(&d_vers[j]);
                    g[i * k + j] = d;
                    g[j * k + i] = d;
                }
            }
            g
        });
        let t_apt = bench_ms(Duration::from_millis(200), 3, || {
            let mut g = vec![0.0f64; k * k];
            for i in 0..k {
                g[i * k + i] = apt_vers[i].norm_sq();
                for j in (i + 1)..k {
                    let d = apt_vers[i].dot(&apt_vers[j]);
                    g[i * k + j] = d;
                    g[j * k + i] = d;
                }
            }
            g
        });
        let t_ck9 = bench_ms(Duration::from_millis(120), 5, || {
            BatchSearchEngine::exact_gram_matrix(black_box(&v2_refs))
        });

        println!("  DenseVec Gram (1T)    : {} (  1.00x)", fmt_ms(t_dense));
        println!("  APT(16,64) Gram (1T)  : {} ({:6.2}x)", fmt_ms(t_apt), t_dense / t_apt);
        println!("  CK9 Gram (1T)         : {} ({:6.2}x)", fmt_ms(t_ck9), t_dense / t_ck9);
        writeln!(csv, "gram_256x256,{dim},{k},DenseVec_1T,{t_dense:.4},1.00").unwrap();
        writeln!(csv, "gram_256x256,{dim},{k},APT_1T,{t_apt:.4},{:.2}", t_dense / t_apt).unwrap();
        writeln!(csv, "gram_256x256,{dim},{k},CK9_1T,{t_ck9:.4},{:.2}", t_dense / t_ck9).unwrap();
    }
    println!("\nSaved results/ck9_batch.csv");
}
