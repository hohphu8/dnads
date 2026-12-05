//! CK10 Memory Accounting Benchmark (Dedicated `CountingAlloc` — Exact Retained Heap Bytes!)
//!
//! Compares exact retained heap usage of `DenseBitset`, `RoaringCowBitmap`, and `BitDeltaSet`
//! across:
//!   1. REAL Redis Git binary file-set (`data/redis_files.dat`, 2,000 commits, N=2,639)
//!   2. 10,000 Dense Evolving Bitsets (N=1,000,000, 50% density, 4 flips/ver, Tree & Linear)
//!   3. 100,000 Dense Evolving Bitsets (N=1,000,000, 50% density, 4 flips/ver, Tree)
//!   4. Falsification: 1,000 Ultra-Sparse Independent Bitsets (N=1,000,000, 100 ones/set)

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicIsize, Ordering};

use dnads::bitset::{BitDeltaSet, DenseBitset, RoaringCowBitmap};

struct CountingAlloc;
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() { LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed); }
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

fn live_bytes() -> isize { LIVE_BYTES.load(Ordering::Relaxed) }
fn mib(b: isize) -> f64 { (b.max(0) as f64) / (1024.0 * 1024.0) }

fn measure<T, F: FnOnce() -> T>(f: F) -> isize {
    let b0 = live_bytes();
    let x = f();
    let diff = live_bytes() - b0;
    drop(x);
    diff
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x; x
    }
    fn next_usize(&mut self, b: usize) -> usize { (self.next_u64() as usize) % b }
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
        if v.parse::<f32>().unwrap() != 0.0 {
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
    let mut csv = File::create("results/ck10_memory.csv").expect("create results/ck10_memory.csv");
    writeln!(csv, "workload,structure,retained_bytes,retained_mib").unwrap();

    println!("==================================================================");
    println!("CK10 BITSET MEMORY BENCHMARK (CountingAlloc — Exact Retained Heap)");
    println!("==================================================================");

    // 1. Real Redis Git binary file-set (2,000 commits, N=2,639)
    {
        let (dim, base, steps) = load_redis_files("data/redis_files.dat");
        let k = steps.len() + 1;
        let bd = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(DenseBitset::from_words(dim, &base));
            for (p, edits) in &steps {
                let mut x = v[*p].fork();
                for &(i, b) in edits { x.set(i, b); }
                v.push(x);
            }
            v
        });
        let br = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(RoaringCowBitmap::from_words(dim, &base));
            for (p, edits) in &steps {
                let mut x = v[*p].fork();
                for &(i, b) in edits { x.set(i, b); }
                v.push(x);
            }
            v
        });
        let bb = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(BitDeltaSet::from_words(dim, &base));
            for (p, edits) in &steps {
                let mut x = v[*p].fork();
                for &(i, b) in edits { x.set(i, b); }
                v.push(x);
            }
            v
        });
        println!("\n[1] REAL Redis Git File-Set (2,000 commits, N=2,639):");
        for (n, b) in [("DenseBitset", bd), ("RoaringCowBitmap", br), ("BitDeltaSet", bb)] {
            println!("  {:<20}: {:>8.3} MiB ({} B)", n, mib(b), b);
            writeln!(csv, "redis_files_2000,{n},{b},{:.5}", mib(b)).unwrap();
        }
    }

    // 2. 10,000 Dense Evolving Bitsets (N=1,000,000, 50% density, 4 flips/ver)
    for &(label, is_linear) in &[("10k_1m_tree_50pct", false), ("10k_1m_linear_50pct", true)] {
        let dim = 1_000_000usize;
        let k = 10_000usize;
        let mut rng = Rng::new(if is_linear { 0xC10_2222 } else { 0xC10_3333 });
        let base: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let ops: Vec<(usize, [usize; 4])> = (1..k)
            .map(|s| (if is_linear { s - 1 } else { rng.next_usize(s) }, [rng.next_usize(dim), rng.next_usize(dim), rng.next_usize(dim), rng.next_usize(dim)]))
            .collect();

        let bd = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(DenseBitset::from_words(dim, &base));
            for &(p, fl) in &ops {
                let mut x = v[p].fork();
                for i in fl { x.flip(i); }
                v.push(x);
            }
            v
        });
        let br = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(RoaringCowBitmap::from_words(dim, &base));
            for &(p, fl) in &ops {
                let mut x = v[p].fork();
                for i in fl { x.flip(i); }
                v.push(x);
            }
            v
        });
        let bb = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(BitDeltaSet::from_words(dim, &base));
            for &(p, fl) in &ops {
                let mut x = v[p].fork();
                for i in fl { x.flip(i); }
                v.push(x);
            }
            v
        });
        println!("\n[2] {} (10,000 versions, N=1M bits, 50% density, 4 flips/ver):", label);
        for (n, b) in [("DenseBitset", bd), ("RoaringCowBitmap", br), ("BitDeltaSet", bb)] {
            println!("  {:<20}: {:>8.2} MiB ({:.0} B/ver)", n, mib(b), b as f64 / k as f64);
            writeln!(csv, "{label},{n},{b},{:.4}", mib(b)).unwrap();
        }
    }

    // 3. 100,000 Dense Evolving Bitsets (N=1,000,000, 50% density, 4 flips/ver, Tree)
    {
        let dim = 1_000_000usize;
        let k = 100_000usize;
        let mut rng = Rng::new(0xC10_4444);
        let base: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let bb = measure(|| {
            let mut v = Vec::with_capacity(k);
            v.push(BitDeltaSet::from_words(dim, &base));
            for s in 1..k {
                let p = rng.next_usize(s);
                let mut x = v[p].fork();
                for _ in 0..4 { x.flip(rng.next_usize(dim)); }
                v.push(x);
            }
            v
        });
        println!("\n[3] 100k_1m_tree_50pct (100,000 versions, N=1M bits — Dense=11.92 GiB OOM!):");
        println!("  {:<20}: {:>8.2} MiB ({:.0} B/ver)", "BitDeltaSet", mib(bb), bb as f64 / k as f64);
        writeln!(csv, "100k_1m_tree_50pct,BitDeltaSet,{bb},{:.4}", mib(bb)).unwrap();
    }

    // 4. Falsification: 1,000 Ultra-Sparse Independent Sets (N=1M, 100 ones/set)
    {
        let dim = 1_000_000usize;
        let k = 1_000usize;
        let mut rng = Rng::new(0xC10_5555);
        let zero = vec![0u64; dim.div_ceil(64)];
        let docs: Vec<Vec<usize>> = (0..k).map(|_| (0..100).map(|_| rng.next_usize(dim)).collect()).collect();
        let br = measure(|| {
            let root = RoaringCowBitmap::from_words(dim, &zero);
            let mut v = Vec::with_capacity(k);
            for ones in &docs {
                let mut x = root.fork();
                for &i in ones { x.set(i, true); }
                v.push(x);
            }
            v
        });
        let bb = measure(|| {
            let root = BitDeltaSet::from_words(dim, &zero);
            let mut v = Vec::with_capacity(k);
            for ones in &docs {
                let mut x = root.fork();
                for &i in ones { x.set(i, true); }
                v.push(x);
            }
            v
        });
        println!("\n[4] Falsification — Ultra-Sparse Independent (1,000 docs, N=1M, 100 ones):");
        for (n, b) in [("RoaringCowBitmap", br), ("BitDeltaSet", bb)] {
            println!("  {:<20}: {:>8.2} MiB ({:.0} B/doc)", n, mib(b), b as f64 / k as f64);
            writeln!(csv, "ultrasparse_indep_1k,{n},{b},{:.4}", mib(b)).unwrap();
        }
    }
    println!("\nSaved results/ck10_memory.csv");
}
