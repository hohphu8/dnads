//! CK6 Real-World Validation — Dedicated Exact-Allocator Memory Benchmark
//! Measures exact retained heap bytes & allocation counts across CK6-A1, A2, B, C, D.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::baselines_ck6::{PersistentSparseTrie, SortedSparseVec};
use dnads::bridge::BridgeRegistry;
use dnads::{AlgebraVec, DenseVec};

struct CountingAlloc;
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            if new_size >= layout.size() {
                LIVE_BYTES.fetch_add(new_size - layout.size(), Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x; x
    }
    fn next_usize(&mut self, b: usize) -> usize { (self.next_u64() as usize) % b }
    fn next_f64(&mut self) -> f64 { ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) }
    fn next_f32(&mut self) -> f32 { ((self.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0 }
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

fn measure_total_heap<T: AlgebraVec>(make_root: impl FnOnce() -> T, ds: &Dataset) -> (usize, usize) {
    let b0 = LIVE_BYTES.load(Ordering::SeqCst);
    let a0 = ALLOC_COUNT.load(Ordering::SeqCst);
    let mut vers = Vec::with_capacity(ds.steps.len() + 1);
    vers.push(make_root());
    for (p, edits) in &ds.steps {
        let mut v = vers[*p].fork();
        for &(i, val) in edits { v.set(i, val); }
        vers.push(v);
    }
    let live = LIVE_BYTES.load(Ordering::SeqCst).saturating_sub(b0);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst).saturating_sub(a0);
    drop(vers);
    (live, allocs)
}

fn measure_abb_heap(ds: &Dataset) -> (usize, usize) {
    let b0 = LIVE_BYTES.load(Ordering::SeqCst);
    let a0 = ALLOC_COUNT.load(Ordering::SeqCst);
    let mut reg = BridgeRegistry::new(256);
    let mut vers = Vec::with_capacity(ds.steps.len() + 1);
    vers.push(AdaptiveFractal::from_slice_with_config(
        &ds.base,
        AdaptiveConfig::adaptive_hysteresis(),
    ));
    for (step_i, (p, edits)) in ds.steps.iter().enumerate() {
        let mut v = vers[*p].fork();
        for &(i, val) in edits {
            v.set(i, val);
        }
        if (step_i + 1) % 250 == 0 {
            v = reg.rebase_with_bridge(&v);
        }
        vers.push(v);
    }
    let live = LIVE_BYTES.load(Ordering::SeqCst).saturating_sub(b0);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst).saturating_sub(a0);
    drop(vers);
    drop(reg);
    (live, allocs)
}

fn eval_mem(name: &str, ds: &Dataset, csv: &mut BufWriter<File>) {
    println!("  === {name} (N={}, versions={}) ===", ds.dim, ds.steps.len() + 1);
    let apt16 = AptConfig { branch_bits: 4, leaf_bits: 6 };
    let cases: [(&str, (usize, usize)); 6] = [
        ("DenseVec", measure_total_heap(|| DenseVec::from_slice(&ds.base), ds)),
        ("SortedSparseVec", measure_total_heap(|| SortedSparseVec::from_slice(&ds.base), ds)),
        ("PersistentSparseTrie", measure_total_heap(|| PersistentSparseTrie::from_slice(&ds.base), ds)),
        ("APT(B=16,L=64)", measure_total_heap(|| AugmentedPersistentTree::from_slice_with_config(&ds.base, apt16), ds)),
        ("DNADS (CK4.5)", measure_total_heap(|| AdaptiveFractal::from_slice_with_config(&ds.base, AdaptiveConfig::adaptive_hysteresis()), ds)),
        ("DNADS+ABB (CK5 reb250)", measure_abb_heap(ds)),
    ];
    for (sname, (live, allocs)) in cases {
        println!("    {:<22} | Live Heap: {:8.2} MiB | Allocs: {:>10}", sname, live as f64 / (1024.0 * 1024.0), allocs);
        writeln!(csv, "{name},{sname},{live},{allocs}").unwrap();
    }
    println!();
}

fn main() {
    fs::create_dir_all("results").expect("create results");
    let file = File::create("results/ck6_memory.csv").expect("create csv");
    let mut csv = BufWriter::new(file);
    writeln!(csv, "workload,structure,live_bytes,allocs").unwrap();

    println!("==========================================================================================");
    println!(" CK6 Real-World Validation — Dedicated Exact-Allocator Retained Heap Comparison");
    println!("==========================================================================================\n");

    let ds_tokens = load_git_dataset("/home/hohphu/data-structure-research/data/redis_tokens.dat");
    eval_mem("CK6-A1_redis_tokens", &ds_tokens, &mut csv);

    let ds_files = load_git_dataset("/home/hohphu/data-structure-research/data/redis_files.dat");
    eval_mem("CK6-A2_redis_files", &ds_files, &mut csv);

    // CK6-B
    let ds_feat = {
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
    };
    eval_mem("CK6-B_temporal_features", &ds_feat, &mut csv);

    // CK6-C
    let ds_sim = {
        let dim = 250_000usize;
        let mut rng = Rng::new(6002);
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let mut steps = Vec::with_capacity(1_000);
        for t in 0..1_000 {
            let parent = rng.next_usize(t + 1);
            let patch_start = rng.next_usize(dim - 64);
            let mut edits = Vec::with_capacity(64);
            for j in 0..64 { edits.push((patch_start + j, rng.next_f32())); }
            steps.push((parent, edits));
        }
        Dataset { dim, base, steps }
    };
    eval_mem("CK6-C_branching_sim", &ds_sim, &mut csv);

    // CK6-D (150 truly DISTINCT NNZ terms per doc!)
    let ds_docs = {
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
                    edits.push((idx, (rng.next_f32().abs() + 0.1) * 3.0));
                }
            }
            steps.push((0, edits));
        }
        Dataset { dim, base, steps }
    };
    eval_mem("CK6-D_ultrasparse_docs", &ds_docs, &mut csv);
    csv.flush().unwrap();
}
