//! CK4.5 Dedicated Exact-Allocator Memory Scaling Binary (100,000 retained versions!)
//!
//! Separated from latency benchmarks so CountingAlloc atomic overhead never perturbs timings.
//! Evaluates all 5 CK4.5 configurations + APT(B=16, L=64) across:
//! - 100K Linear Chain (target: < 165 MiB)
//! - 100K Random Tree  (target: <= +10% vs CK4's 61.42 MiB)
//! - 100K Wide-Fork Star

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::apt::{AptConfig, AugmentedPersistentTree};
use dnads::pad::FractalPadBitmap16;
use dnads::AlgebraVec;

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
                let d = new_size - layout.size();
                let live = LIVE_BYTES.fetch_add(d, Ordering::Relaxed) + d;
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

struct HistoryOp {
    parent: usize,
    edits: [(usize, f32); 2],
}

fn gen_history(rng: &mut Rng, dim: usize, versions: usize, topo: &str) -> Vec<HistoryOp> {
    let mut ops = Vec::with_capacity(versions);
    for t in 0..versions {
        let parent = match topo {
            "linear" => t,
            "random_tree" => rng.next_usize(t + 1),
            "wide_star" => 0,
            _ => unreachable!(),
        };
        ops.push(HistoryOp {
            parent,
            edits: [
                (rng.next_usize(dim), rng.next_f32()),
                (rng.next_usize(dim), rng.next_f32()),
            ],
        });
    }
    ops
}

fn measure_mem<T: AlgebraVec>(make_root: impl FnOnce() -> T, ops: &[HistoryOp]) -> (usize, usize, usize) {
    let root = make_root();
    let base_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let base_live = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(base_live, Ordering::SeqCst);

    let mut versions = Vec::with_capacity(ops.len() + 1);
    versions.push(root);
    for op in ops {
        let mut v = versions[op.parent].fork();
        for &(i, val) in &op.edits {
            v.set(i, val);
        }
        versions.push(v);
    }

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst).saturating_sub(base_allocs);
    let live = LIVE_BYTES.load(Ordering::SeqCst).saturating_sub(base_live);
    let peak = PEAK_BYTES.load(Ordering::SeqCst).saturating_sub(base_live);
    drop(versions);
    (allocs, live, peak)
}

fn main() {
    let dim = 1_000_000usize;
    let vcount = 100_000usize;
    let mut rng = Rng::new(404);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    fs::create_dir_all("results").expect("create results");
    let file = File::create("results/ck45_memory.csv").expect("create csv");
    let mut csv = BufWriter::new(file);
    writeln!(csv, "topology,versions,structure,allocs,live_bytes,peak_bytes,bytes_per_ver").unwrap();

    println!("===========================================================================================");
    println!(" CK4.5 Dedicated Exact-Allocator Memory Benchmark (100,000 retained versions, N = 1,000,000)");
    println!("===========================================================================================\n");

    let apt16 = AptConfig { branch_bits: 4, leaf_bits: 6 };

    for topo in ["linear", "random_tree", "wide_star"] {
        let ops = gen_history(&mut rng, dim, vcount, topo);
        println!("  === Topology: {topo} ({vcount} retained versions, 2 edits/ver) ===");
        println!(
            "  {:<24} | {:>10} | {:>11} | {:>11} | {:>9}",
            "Structure", "Allocs", "Live Heap", "Peak Heap", "B/ver"
        );
        println!("  {}", "-".repeat(78));

        let mut log = |name: &str, (allocs, live, peak): (usize, usize, usize)| {
            let bpv = live as f64 / vcount as f64;
            println!(
                "  {:<24} | {:>10} | {:>7.2} MiB | {:>7.2} MiB | {:>7.0} B",
                name,
                allocs,
                live as f64 / (1024.0 * 1024.0),
                peak as f64 / (1024.0 * 1024.0),
                bpv,
            );
            writeln!(csv, "{topo},{vcount},{name},{allocs},{live},{peak},{bpv:.1}").unwrap();
        };

        log("APT(B=16,L=64)", measure_mem(|| AugmentedPersistentTree::from_slice_with_config(&base, apt16), &ops));
        log("CK4 PadBitmap16 (K=4096)", measure_mem(|| FractalPadBitmap16::from_slice(&base), &ops));
        log("Fixed K=4096 (Thin)", measure_mem(|| AdaptiveFractal::from_slice_with_config(&base, AdaptiveConfig::fixed_chunk(4096, 128)), &ops));
        log("Fixed K=1024 (Thin)", measure_mem(|| AdaptiveFractal::from_slice_with_config(&base, AdaptiveConfig::fixed_chunk(1024, 64)), &ops));
        log("Fixed K=256  (Thin)", measure_mem(|| AdaptiveFractal::from_slice_with_config(&base, AdaptiveConfig::fixed_chunk(256, 48)), &ops));
        log("AdaptiveRecursive", measure_mem(|| AdaptiveFractal::from_slice_with_config(&base, AdaptiveConfig::adaptive_recursive()), &ops));
        log("AdaptiveHysteresis", measure_mem(|| AdaptiveFractal::from_slice_with_config(&base, AdaptiveConfig::adaptive_hysteresis()), &ops));
        println!();
    }
    csv.flush().unwrap();
}
