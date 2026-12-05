//! CK6 Real-World Validation — Clean Latency Benchmark (Pure System Allocator, NO CountingAlloc!)
//!
//! Evaluates frozen DNADS (CK4.5 AdaptiveHysteresis + CK5 BridgeRegistry) against strong
//! real-world competitors:
//!   - DenseVec (AVX2 flat scan)
//!   - SortedSparseVec (CSR-style sparse vector)
//!   - PersistentSparseTrie (16-way persistent sparse trie, Arc::ptr_eq, NO delta-algebra)
//!   - APT(B=16, L=64) (augmented persistent dense tree)
//!
//! Workloads:
//!   - CK6-A1: REAL Redis C source code token evolution (500 commits, N=38,529, 83-99% dense)
//!   - CK6-A2: REAL Redis binary file-set evolution (2,000 commits, N=2,639, small-N boundary)
//!   - CK6-B:  Temporal Feature Store (1,000 hourly snapshots, N=200,000, Zipfian drift + CK5 rebase)
//!   - CK6-C:  Branching World-State Simulation (1,000-node tree, N=250,000, clustered 64-elem patches)
//!   - CK6-D:  Ultra-Sparse Independent TF-IDF Documents (1,000 docs, N=100,000, NNZ=150 — FALSIFICATION!)

use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::baselines_ck6::{PersistentSparseTrie, SortedSparseVec};
use dnads::bridge::BridgeRegistry;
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
    fn next_f64(&mut self) -> f64 { ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) }
    #[inline]
    fn next_f32(&mut self) -> f32 { ((self.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0 }
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 { format!("{:7.2}ms", ns / 1_000_000.0) }
    else if ns >= 1_000.0 { format!("{:7.2}us", ns / 1_000.0) }
    else { format!("{:7.1}ns", ns) }
}

fn bench_adaptive<F: FnMut() -> f64>(target: Duration, samples: usize, mut f: F) -> f64 {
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
    /// Each step: (parent_version_idx, Vec<(coord_idx, new_val)>)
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
        let mut sp = l.split_whitespace();
        let parent: usize = sp.next().unwrap().parse().unwrap();
        let n_edits: usize = sp.next().unwrap().parse().unwrap();
        let mut edits = Vec::with_capacity(n_edits);
        for tok in sp {
            let (k, v) = tok.split_once(':').unwrap();
            edits.push((k.parse::<usize>().unwrap(), v.parse::<f32>().unwrap()));
        }
        steps.push((parent, edits));
    }
    Dataset { dim, base, steps }
}

fn eval_workload(title: &str, ds: &Dataset, eval_pairs: &[(usize, usize)], random_pairs: &[(usize, usize)]) {
    println!("==================================================================================================");
    println!(" {title} (N = {}, versions = {})", ds.dim, ds.steps.len() + 1);
    println!("==================================================================================================");
    println!(
        "  {:<22} | {:>9} | {:>10} | {:>10} | {:>11} | {:>10}",
        "Structure", "Build", "Near dot", "Far dot", "Rand200 avg", "MaxRelErr"
    );
    println!("  {}", "-".repeat(88));

    let apt16 = AptConfig { branch_bits: 4, leaf_bits: 6 };

    // Build ground truth DenseVec first
    let t0 = Instant::now();
    let mut dense_vers = Vec::with_capacity(ds.steps.len() + 1);
    dense_vers.push(DenseVec::from_slice(&ds.base));
    for (p, edits) in &ds.steps {
        let mut v = dense_vers[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        dense_vers.push(v);
    }
    let dense_build = t0.elapsed().as_secs_f64() * 1000.0;

    let (ni, nj) = eval_pairs[0];
    let (fi, fj) = eval_pairs[1];
    let true_near = dense_vers[ni].dot(&dense_vers[nj]);
    let true_far = dense_vers[fi].dot(&dense_vers[fj]);

    let d_near = bench_adaptive(Duration::from_millis(6), 7, || black_box(&dense_vers[ni]).dot(black_box(&dense_vers[nj])));
    let d_far = bench_adaptive(Duration::from_millis(6), 7, || black_box(&dense_vers[fi]).dot(black_box(&dense_vers[fj])));
    let tr = Instant::now();
    let mut chk_d = 0.0;
    for &(a, b) in random_pairs {
        chk_d += black_box(black_box(&dense_vers[a]).dot(black_box(&dense_vers[b])));
    }
    black_box(chk_d);
    let d_rand = tr.elapsed().as_nanos() as f64 / random_pairs.len() as f64;

    println!(
        "  {:<22} | {:>7.2}ms | {:>10} | {:>10} | {:>11} | {:>10}",
        "DenseVec", dense_build, fmt_ns(d_near), fmt_ns(d_far), fmt_ns(d_rand), "0.00e0"
    );

    fn run_competitor<T: AlgebraVec>(
        name: &str,
        make_root: impl FnOnce() -> T,
        ds: &Dataset,
        ni: usize, nj: usize, fi: usize, fj: usize,
        true_near: f64, true_far: f64,
        random_pairs: &[(usize, usize)],
    ) {
        let t0 = Instant::now();
        let mut vers = Vec::with_capacity(ds.steps.len() + 1);
        vers.push(make_root());
        for (p, edits) in &ds.steps {
            let mut v = vers[*p].fork();
            for &(i, val) in edits { v.set(i, val); }
            vers.push(v);
        }
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let got_near = vers[ni].dot(&vers[nj]);
        let got_far = vers[fi].dot(&vers[fj]);
        let err_n = (got_near - true_near).abs() / true_near.abs().max(1.0);
        let err_f = (got_far - true_far).abs() / true_far.abs().max(1.0);
        let max_err = err_n.max(err_f);

        let near_ns = bench_adaptive(Duration::from_millis(6), 7, || black_box(&vers[ni]).dot(black_box(&vers[nj])));
        let far_ns = bench_adaptive(Duration::from_millis(6), 7, || black_box(&vers[fi]).dot(black_box(&vers[fj])));

        let tr = Instant::now();
        let mut chk = 0.0;
        for &(a, b) in random_pairs {
            chk += black_box(black_box(&vers[a]).dot(black_box(&vers[b])));
        }
        black_box(chk);
        let rand_ns = tr.elapsed().as_nanos() as f64 / random_pairs.len() as f64;

        println!(
            "  {:<22} | {:>7.2}ms | {:>10} | {:>10} | {:>11} | {:>10.2e}",
            name, build_ms, fmt_ns(near_ns), fmt_ns(far_ns), fmt_ns(rand_ns), max_err
        );
    }

    run_competitor("SortedSparseVec", || SortedSparseVec::from_slice(&ds.base), ds, ni, nj, fi, fj, true_near, true_far, random_pairs);
    run_competitor("PersistentSparseTrie", || PersistentSparseTrie::from_slice(&ds.base), ds, ni, nj, fi, fj, true_near, true_far, random_pairs);
    run_competitor("APT(B=16,L=64)", || AugmentedPersistentTree::from_slice_with_config(&ds.base, apt16), ds, ni, nj, fi, fj, true_near, true_far, random_pairs);
    run_competitor("DNADS (CK4.5)", || AdaptiveFractal::from_slice_with_config(&ds.base, AdaptiveConfig::adaptive_hysteresis()), ds, ni, nj, fi, fj, true_near, true_far, random_pairs);

    // Also test CK5 periodic rebase every 250 commits if len >= 400
    if ds.steps.len() >= 400 {
        let mut reg = BridgeRegistry::new(256);
        let t0 = Instant::now();
        let mut vers = Vec::with_capacity(ds.steps.len() + 1);
        vers.push(AdaptiveFractal::from_slice_with_config(&ds.base, AdaptiveConfig::adaptive_hysteresis()));
        for (step_i, (p, edits)) in ds.steps.iter().enumerate() {
            let mut v = vers[*p].fork();
            for &(i, val) in edits { v.set(i, val); }
            if (step_i + 1) % 250 == 0 {
                v = reg.rebase_with_bridge(&v);
            }
            vers.push(v);
        }
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let got_near = reg.dot(&vers[ni], &vers[nj]);
        let got_far = reg.dot(&vers[fi], &vers[fj]);
        let max_err = ((got_near - true_near).abs() / true_near.abs().max(1.0))
            .max((got_far - true_far).abs() / true_far.abs().max(1.0));
        let near_ns = bench_adaptive(Duration::from_millis(6), 7, || reg.dot(black_box(&vers[ni]), black_box(&vers[nj])));
        let far_ns = bench_adaptive(Duration::from_millis(6), 7, || reg.dot(black_box(&vers[fi]), black_box(&vers[fj])));
        let tr = Instant::now();
        let mut chk = 0.0;
        for &(a, b) in random_pairs {
            chk += black_box(reg.dot(black_box(&vers[a]), black_box(&vers[b])));
        }
        black_box(chk);
        let rand_ns = tr.elapsed().as_nanos() as f64 / random_pairs.len() as f64;
        println!(
            "  {:<22} | {:>7.2}ms | {:>10} | {:>10} | {:>11} | {:>10.2e}",
            "DNADS+ABB (CK5 reb250)", build_ms, fmt_ns(near_ns), fmt_ns(far_ns), fmt_ns(rand_ns), max_err
        );
    }
    println!();
}

fn gen_ck6b_temporal_feature_store() -> Dataset {
    // N = 200,000 dense user/item features; 1,000 hourly snapshots; Zipfian feature activity (40 updates/hour)
    let dim = 200_000usize;
    let mut rng = Rng::new(6001);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 5.0).collect();
    let mut steps = Vec::with_capacity(1_000);
    for t in 0..1_000 {
        let mut edits = Vec::with_capacity(40);
        for _ in 0..40 {
            let u = rng.next_f64().max(1e-9);
            let idx = ((u.powf(-1.1) - 1.0) as usize) % dim;
            edits.push((idx, rng.next_f32() * 5.0));
        }
        steps.push((t, edits));
    }
    Dataset { dim, base, steps }
}

fn gen_ck6c_branching_simulation() -> Dataset {
    // N = 250,000 continuous world state; 1,000-node branching planning tree; localized 64-elem spatial patch/action
    let dim = 250_000usize;
    let mut rng = Rng::new(6002);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let mut steps = Vec::with_capacity(1_000);
    for t in 0..1_000 {
        let parent = rng.next_usize(t + 1);
        let patch_start = rng.next_usize(dim - 64);
        let mut edits = Vec::with_capacity(64);
        for j in 0..64 {
            edits.push((patch_start + j, rng.next_f32()));
        }
        steps.push((parent, edits));
    }
    Dataset { dim, base, steps }
}

fn gen_ck6d_ultrasparse_docs_falsification() -> Dataset {
    // DELIBERATE FALSIFICATION WORKLOAD (MODELED):
    // N = 100,000 vocab, ZERO base, 1,000 independent sparse TF-IDF documents with 150 DISTINCT NNZ terms each!
    use std::collections::HashSet;
    let dim = 100_000usize;
    let mut rng = Rng::new(6003);
    let base = vec![0.0f32; dim];
    let mut steps = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let mut seen = HashSet::with_capacity(150);
        let mut edits = Vec::with_capacity(150);
        while edits.len() < 150 {
            let u = rng.next_f64().max(1e-9);
            let idx = ((u.powf(-1.05) - 1.0) as usize) % dim;
            if seen.insert(idx) {
                let tf_idf = (rng.next_f32().abs() + 0.1) * 3.0;
                edits.push((idx, tf_idf));
            }
        }
        steps.push((0, edits)); // Independent docs from zero base!
    }
    Dataset { dim, base, steps }
}

fn make_random_pairs(seed: u64, num_vers: usize, count: usize) -> Vec<(usize, usize)> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| (rng.next_usize(num_vers), rng.next_usize(num_vers)))
        .collect()
}

fn main() {
    // CK6-A1: Real Redis C token evolution
    let ds_tokens = load_git_dataset("/home/hohphu/data-structure-research/data/redis_tokens.dat");
    let nv = ds_tokens.steps.len() + 1;
    let rp = make_random_pairs(11, nv, 200);
    eval_workload("[CK6-A1] REAL Redis Git C-Token Evolution (83.5-99.1% dense)", &ds_tokens, &[(nv - 2, nv - 1), (5, nv - 1)], &rp);

    // CK6-A2: Real Redis binary file-set evolution
    // Pick a non-trivial far pair where BOTH commits have non-empty deltas from root (auditing c[10]==c[0]!)
    let ds_files = load_git_dataset("/home/hohphu/data-structure-research/data/redis_files.dat");
    let nv = ds_files.steps.len() + 1;
    let first_changed = ds_files
        .steps
        .iter()
        .position(|(_, e)| !e.is_empty())
        .map(|i| i + 1)
        .unwrap_or(10);
    let rp = make_random_pairs(22, nv, 200);
    eval_workload(
        &format!("[CK6-A2] REAL DATASET: Redis Git Binary File-Set (far=c[{first_changed}] vs HEAD)"),
        &ds_files,
        &[(nv - 2, nv - 1), (first_changed, nv - 1)],
        &rp,
    );

    // CK6-B: Temporal Feature Store (Modeled)
    let ds_feat = gen_ck6b_temporal_feature_store();
    let nv = ds_feat.steps.len() + 1;
    let rp = make_random_pairs(33, nv, 200);
    eval_workload("[CK6-B] MODELED WORKLOAD: Temporal Feature Store (Zipfian hourly snapshots)", &ds_feat, &[(nv - 2, nv - 1), (10, nv - 1)], &rp);

    // CK6-C: Branching World-State Simulation (Modeled)
    let ds_sim = gen_ck6c_branching_simulation();
    let nv = ds_sim.steps.len() + 1;
    let rp = make_random_pairs(44, nv, 200);
    eval_workload("[CK6-C] MODELED WORKLOAD: Branching World-State Simulation (64-elem patches)", &ds_sim, &[(nv - 2, nv - 1), (10, nv - 1)], &rp);

    // CK6-D: Ultra-Sparse Independent TF-IDF Docs (Modeled Falsification — 150 DISTINCT NNZ/doc!)
    let ds_docs = gen_ck6d_ultrasparse_docs_falsification();
    let nv = ds_docs.steps.len() + 1;
    let rp = make_random_pairs(55, nv, 200);
    eval_workload("[CK6-D] MODELED FALSIFICATION: Ultra-Sparse Independent TF-IDF (150 unique NNZ)", &ds_docs, &[(1, 2), (10, nv - 1)], &rp);
}
