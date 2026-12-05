//! CK8 Memory Accounting Benchmark (Dedicated `CountingAlloc` — Exact Retained Heap Bytes!)
//!
//! Measures exact retained heap usage for:
//! 1. REAL Redis Git token evolution (`data/redis_tokens.dat`, 500 commits, N=38,529, 37% drift)
//!    comparing DenseVec, APT(16,64), CK4.5 AdaptiveFractal, CK8-A AdaptiveV2(48), AdaptiveV2(96).
//! 2. 100,000-version scaling (N=1,000,000, 2 edits/version) on Linear Chain & Random Tree,
//!    confirming CK8-A preserves CK4.5's heap advantage across all topologies.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicIsize, Ordering};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::{AlgebraVec, DenseVec};

struct CountingAlloc;
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE_BYTES.fetch_add(new_size as isize - layout.size() as isize, Ordering::Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn live_bytes() -> isize {
    LIVE_BYTES.load(Ordering::Relaxed)
}

fn mib(bytes: isize) -> f64 {
    (bytes.max(0) as f64) / (1024.0 * 1024.0)
}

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

struct Dataset {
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
    Dataset { base, steps }
}

fn measure_retained<T, F: FnOnce() -> T>(f: F) -> isize {
    let b0 = live_bytes();
    let obj = f();
    let retained = live_bytes() - b0;
    drop(obj);
    retained
}

fn main() {
    let mut csv = File::create("results/ck8_memory.csv").expect("create results/ck8_memory.csv");
    writeln!(csv, "workload,structure,retained_bytes,retained_mib").unwrap();

    println!("==================================================================");
    println!("CK8 MEMORY BENCHMARK (CountingAlloc — Exact Retained Heap Bytes)");
    println!("==================================================================");

    // 1. Real Redis Git tokens (500 commits, N=38,529, 37% drift)
    let ds = load_git_dataset("data/redis_tokens.dat");
    let n_vers = ds.steps.len() + 1;
    let apt_cfg = AptConfig { branch_bits: 4, leaf_bits: 6 };

    let b_dense = measure_retained(|| {
        let mut v = Vec::with_capacity(n_vers);
        v.push(DenseVec::from_slice(&ds.base));
        for (p, edits) in &ds.steps {
            let mut x = v[*p].fork();
            for &(i, val) in edits { x.set(i, val); }
            v.push(x);
        }
        v
    });
    let b_apt = measure_retained(|| {
        let mut v = Vec::with_capacity(n_vers);
        v.push(AugmentedPersistentTree::from_slice_with_config(&ds.base, apt_cfg));
        for (p, edits) in &ds.steps {
            let mut x = v[*p].fork();
            for &(i, val) in edits { x.set(i, val); }
            v.push(x);
        }
        v
    });
    let b_ck45 = measure_retained(|| {
        let mut v = Vec::with_capacity(n_vers);
        v.push(AdaptiveFractal::from_slice_with_config(&ds.base, AdaptiveConfig::default()));
        for (p, edits) in &ds.steps {
            let mut x = v[*p].fork();
            for &(i, val) in edits { x.set(i, val); }
            v.push(x);
        }
        v
    });
    let b_ck8_48 = measure_retained(|| {
        let mut v = Vec::with_capacity(n_vers);
        v.push(AdaptiveV2::from_slice_with_config(&ds.base, AdaptiveV2Config::default()));
        for (p, edits) in &ds.steps {
            let mut x = v[*p].fork();
            for &(i, val) in edits { x.set(i, val); }
            v.push(x);
        }
        v
    });
    let cfg96 = AdaptiveV2Config { overlay_threshold: 96, ..AdaptiveV2Config::default() };
    let b_ck8_96 = measure_retained(|| {
        let mut v = Vec::with_capacity(n_vers);
        v.push(AdaptiveV2::from_slice_with_config(&ds.base, cfg96));
        for (p, edits) in &ds.steps {
            let mut x = v[*p].fork();
            for &(i, val) in edits { x.set(i, val); }
            v.push(x);
        }
        v
    });

    println!("\n[1] REAL Redis Git Tokens (500 commits, N=38,529, 37% drift):");
    for (name, bytes) in [
        ("DenseVec", b_dense),
        ("APT(16,64)", b_apt),
        ("CK4.5 AdaptiveFractal", b_ck45),
        ("CK8-A DenseOverlay(48)", b_ck8_48),
        ("CK8-A DenseOverlay(96)", b_ck8_96),
    ] {
        println!("  {:<26}: {:>8.2} MiB ({} B)", name, mib(bytes), bytes);
        writeln!(csv, "redis_tokens_500,{name},{bytes},{:.4}", mib(bytes)).unwrap();
    }

    // 2. 100,000-version scaling on N=1,000,000 (2 edits/version)
    let dim = 1_000_000usize;
    let k = 100_000usize;
    let mut rng = Rng::new(0x45_1000_0001);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    for &(topo, is_linear) in &[("100k_linear_1m", true), ("100k_tree_1m", false)] {
        let mut erng = Rng::new(if is_linear { 0x1111 } else { 0x2222 });
        let ops: Vec<(usize, [(usize, f32); 2])> = (1..k)
            .map(|step| {
                let parent = if is_linear { step - 1 } else { erng.next_usize(step) };
                let e0 = (erng.next_usize(dim), erng.next_f32());
                let e1 = (erng.next_usize(dim), erng.next_f32());
                (parent, [e0, e1])
            })
            .collect();

        let b_apt_k = measure_retained(|| {
            let mut v = Vec::with_capacity(k);
            v.push(AugmentedPersistentTree::from_slice_with_config(&base, apt_cfg));
            for &(p, edits) in &ops {
                let mut x = v[p].fork();
                for (i, val) in edits { x.set(i, val); }
                v.push(x);
            }
            v
        });
        let b_ck45_k = measure_retained(|| {
            let mut v = Vec::with_capacity(k);
            v.push(AdaptiveFractal::from_slice(&base));
            for &(p, edits) in &ops {
                let mut x = v[p].fork();
                for (i, val) in edits { x.set(i, val); }
                v.push(x);
            }
            v
        });
        let b_ck8_k = measure_retained(|| {
            let mut v = Vec::with_capacity(k);
            v.push(AdaptiveV2::from_slice(&base));
            for &(p, edits) in &ops {
                let mut x = v[p].fork();
                for (i, val) in edits { x.set(i, val); }
                v.push(x);
            }
            v
        });

        println!("\n[2] {} (100,000 versions, N=1,000,000, 2 edits/ver):", topo);
        for (name, bytes) in [
            ("APT(16,64)", b_apt_k),
            ("CK4.5 AdaptiveFractal", b_ck45_k),
            ("CK8-A DenseOverlay(48)", b_ck8_k),
        ] {
            println!("  {:<26}: {:>8.2} MiB ({:.0} B/ver)", name, mib(bytes), bytes as f64 / k as f64);
            writeln!(csv, "{topo},{name},{bytes},{:.4}", mib(bytes)).unwrap();
        }
    }
    println!("\nSaved results/ck8_memory.csv");
}
