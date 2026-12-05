//! CK5 Comprehensive Audit Suite:
//! 1. Cross-base catastrophic cancellation stress test (Sparse ABB + Dense ABB).
//! 2. Deep arbitrary-base lineage depth sweep (S_0 -> S_1 -> ... -> S_10).
//! 3. Exact BridgeRegistry heap overhead via CountingAlloc (real bytes/bridge).
//! 4. Full end-to-end `rebase_with_bridge()` construction cost (10 -> 5,000 edits).
//! 5. ACTUALLY MEASURED batched cache-tiled dense AVX2 baseline vs ABB for 10,000 cross pairs!

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dnads::adaptive::{AdaptiveConfig, AdaptiveFractal};
use dnads::baselines_ck6::batched_dense_dot_all;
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
    fn next_f32(&mut self) -> f32 { ((self.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0 }
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 { format!("{:7.2}ms", ns / 1_000_000.0) }
    else if ns >= 1_000.0 { format!("{:7.2}us", ns / 1_000.0) }
    else { format!("{:7.1}ns", ns) }
}

fn audit1_cross_base_cancellation() {
    println!("==========================================================================================");
    println!(" [CK5 AUDIT 1] Cross-Base Catastrophic Cancellation Stress Test");
    println!("               S and T differ hugely (||S-T||^2 ~ 10^9..10^10), but a & b nearly cancel!");
    println!("==========================================================================================");

    let dim = 65_536usize;
    let base_s = vec![1.0f32; dim];
    let mut reg_sparse = BridgeRegistry::new(1024);
    let mut reg_dense = BridgeRegistry::new(1024);

    for &mag in &[10.0f32, 100.0, 1_000.0, 3_000.0] {
        let d_s = DenseVec::from_slice(&base_s);
        let a_s = AdaptiveFractal::from_slice(&base_s);

        // T differs from S by +mag on 500 coords => ||S - T||^2 = 500 * mag^2
        let mut d_t = d_s.fork();
        let mut a_t_pre = a_s.fork();
        for i in 0..500 {
            let idx = i * 97 + 3;
            d_t.set(idx, 1.0 + mag);
            a_t_pre.set(idx, 1.0 + mag);
        }
        let a_t = reg_sparse.rebase_with_bridge(&a_t_pre);

        // Now A = S + a adds +mag on those SAME 500 coords (canceling S-T completely!) + tiny 1e-3 on coord 0!
        let mut d_a = d_s.fork();
        let mut a_a = a_s.fork();
        for i in 0..500 {
            let idx = i * 97 + 3;
            d_a.set(idx, 1.0 + mag);
            a_a.set(idx, 1.0 + mag);
        }
        d_a.set(0, 1.0 + 1e-3);
        a_a.set(0, 1.0 + 1e-3);

        let mut d_b = d_t.fork();
        let mut a_b = a_t.fork();
        d_b.set(0, 1.0 - 1e-3);
        a_b.set(0, 1.0 - 1e-3);

        let true_l2 = d_a.distance_squared(&d_b); // ~ 4.0e-6
        let sp_l2 = reg_sparse.distance_squared(&a_a, &a_b);
        let dn_l2 = reg_dense.distance_squared(&a_a, &a_b);
        let sp_err = (sp_l2 - true_l2).abs() / true_l2;
        let dn_err = (dn_l2 - true_l2).abs() / true_l2;
        let base_l2 = 500.0 * (mag as f64) * (mag as f64);

        println!(
            "  mag={:6.0} | ||S-T||^2={:9.2e} | true_L2={:.3e} | Sparse_ABB_rel_err={:.3e} | Dense_ABB_rel_err={:.3e}",
            mag, base_l2, true_l2, sp_err, dn_err
        );
    }
    println!();
}

fn audit2_deep_arbitrary_lineage() {
    println!("==========================================================================================");
    println!(" [CK5 AUDIT 2] Deep Arbitrary-Base Lineage (S_0 -> S_1 -> ... -> S_10, 20 edits/rebase)");
    println!("==========================================================================================");

    let dim = 1_000_000usize;
    let mut rng = Rng::new(77);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let mut reg = BridgeRegistry::new(1024);

    let mut bases = vec![AdaptiveFractal::from_slice(&base)];
    for _ in 0..10 {
        let mut v = bases.last().unwrap().fork();
        for _ in 0..20 {
            v.set(rng.next_usize(dim), rng.next_f32());
        }
        bases.push(reg.rebase_with_bridge(&v));
    }

    // Create 10-edit versions on S_0 and S_k, measure COLD vs WARM dot(S_0+a, S_k+b) for k=1,2,5,10
    let mut a0 = bases[0].fork();
    for _ in 0..10 { a0.set(rng.next_usize(dim), rng.next_f32()); }

    println!("  Hops | Regime Used           | 1st Query (Cold) | Steady-State (Warm) | Chunk ptr_eq skipped");
    println!("  --------------------------------------------------------------------------------------------");
    for &k in &[1usize, 2, 5, 10] {
        let mut bk = bases[k].fork();
        for _ in 0..10 { bk.set(rng.next_usize(dim), rng.next_f32()); }
        reg.reset_stats();

        let t0 = Instant::now();
        let _ = black_box(reg.dot(black_box(&a0), black_box(&bk)));
        let cold_ns = t0.elapsed().as_nanos() as f64;
        let st = reg.stats();
        let regime = if st.sparse_parent_hits > 0 {
            "Sparse Parent (O(min))"
        } else {
            "Dense Fallback+Cache "
        };

        let t1 = Instant::now();
        let iters = 2000;
        for _ in 0..iters {
            black_box(reg.dot(black_box(&a0), black_box(&bk)));
        }
        let warm_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        println!(
            "  {:>4} | {:<21} | {:>16} | {:>19} | (rebased ~{} chunks / 245)",
            k,
            regime,
            fmt_ns(cold_ns),
            fmt_ns(warm_ns),
            (k * 20).min(245)
        );
    }
    println!();
}

fn audit3_actual_bridge_heap_and_rebase_cost() {
    println!("==========================================================================================");
    println!(" [CK5 AUDIT 3 & 4] Actual BridgeRegistry Heap Overhead & Full End-to-End Rebase Cost");
    println!("==========================================================================================");

    let dim = 1_000_000usize;
    let mut rng = Rng::new(303);
    let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let root = AdaptiveFractal::from_slice(&base);

    // Measure full end-to-end `rebase_with_bridge` cost (materialization + lineage registration!)
    println!("  [Full End-to-End rebase_with_bridge() Cost (N = 1,000,000, K = 4096)]");
    let mut reg_r = BridgeRegistry::new(1024);
    for &edits in &[10usize, 50, 500, 5_000] {
        let mut v = root.fork();
        for _ in 0..edits {
            v.set(rng.next_usize(dim), rng.next_f32());
        }
        let chunks_touched = v.overridden_chunks();
        let b0 = LIVE_BYTES.load(Ordering::SeqCst);
        let t0 = Instant::now();
        let rebased = reg_r.rebase_with_bridge(&v);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let bytes = LIVE_BYTES.load(Ordering::SeqCst).saturating_sub(b0);
        println!(
            "    {:>5} edits ({:>3}/245 chunks) | full rebase time: {:7.3} ms | retained heap added: {:7.2} KiB",
            edits,
            chunks_touched,
            ms,
            bytes as f64 / 1024.0
        );
        black_box(rebased);
    }

    // Measure actual heap of BridgeRegistry caching 2,016 independent dense bridges (64 bases)
    println!("\n  [Actual BridgeRegistry Heap Overhead for 2,016 Cached Dense Bridges]");
    let small_dim = 4096usize;
    let bases: Vec<AdaptiveFractal> = (0..64)
        .map(|_| {
            let d: Vec<f32> = (0..small_dim).map(|_| rng.next_f32()).collect();
            AdaptiveFractal::from_slice(&d)
        })
        .collect();

    let live_before = LIVE_BYTES.load(Ordering::SeqCst);
    let allocs_before = ALLOC_COUNT.load(Ordering::SeqCst);
    let mut reg_cache = BridgeRegistry::new(4096);
    for i in 0..64 {
        for j in (i + 1)..64 {
            black_box(reg_cache.dot(&bases[i], &bases[j]));
        }
    }
    let live_after = LIVE_BYTES.load(Ordering::SeqCst);
    let allocs_after = ALLOC_COUNT.load(Ordering::SeqCst);
    let actual_bytes = live_after.saturating_sub(live_before);
    println!(
        "    Cached bridges: {} | Actual live heap: {} B ({:.1} B/bridge incl. FxHashMap table) | Allocs: {}\n",
        reg_cache.dense_cache_len(),
        actual_bytes,
        actual_bytes as f64 / reg_cache.dense_cache_len() as f64,
        allocs_after - allocs_before
    );
}

fn audit5_measured_batched_dense() {
    println!("==========================================================================================");
    println!(" [CK5 AUDIT 5] ACTUALLY MEASURED Batched Cache-Tiled Dense AVX2 vs ABB (10,000 Cross Pairs)");
    println!("==========================================================================================");

    let mut rng = Rng::new(808);
    for &dim in &[100_000usize, 1_000_000usize] {
        let s_data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let t_data: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

        let d_s = DenseVec::from_slice(&s_data);
        let d_t = DenseVec::from_slice(&t_data);
        let a_s = AdaptiveFractal::from_slice_with_config(&s_data, AdaptiveConfig::adaptive_hysteresis());
        let a_t = AdaptiveFractal::from_slice_with_config(&t_data, AdaptiveConfig::adaptive_hysteresis());

        let mut ds_vers = Vec::with_capacity(100);
        let mut dt_vers = Vec::with_capacity(100);
        let mut as_vers = Vec::with_capacity(100);
        let mut at_vers = Vec::with_capacity(100);

        for _ in 0..100 {
            let (mut d1, mut d2) = (d_s.fork(), d_t.fork());
            let (mut a1, mut a2) = (a_s.fork(), a_t.fork());
            for _ in 0..50 {
                let i1 = rng.next_usize(dim); let v1 = rng.next_f32();
                let i2 = rng.next_usize(dim); let v2 = rng.next_f32();
                d1.set(i1, v1); a1.set(i1, v1);
                d2.set(i2, v2); a2.set(i2, v2);
            }
            ds_vers.push(d1); dt_vers.push(d2);
            as_vers.push(a1); at_vers.push(a2);
        }

        let a_slices: Vec<&[f32]> = ds_vers.iter().map(|v| v.as_slice()).collect();
        let b_slices: Vec<&[f32]> = dt_vers.iter().map(|v| v.as_slice()).collect();

        // ACTUALLY execute all 10,000 dense dot products with 4x4 tiled AVX2 kernel!
        let t_dense = Instant::now();
        let chk_dense = black_box(batched_dense_dot_all(&a_slices, &b_slices));
        let dense_ms = t_dense.elapsed().as_secs_f64() * 1000.0;

        // ACTUALLY execute all 10,000 ABB dot products INCLUDING cold 1st query!
        let mut reg = BridgeRegistry::new(1024);
        let t_abb = Instant::now();
        let mut chk_abb = 0.0;
        for va in &as_vers {
            for vb in &at_vers {
                chk_abb += black_box(reg.dot(black_box(va), black_box(vb)));
            }
        }
        let abb_ms = t_abb.elapsed().as_secs_f64() * 1000.0;

        let rel_diff = (chk_dense - chk_abb).abs() / chk_dense.abs().max(1.0);
        println!(
            "  N={:>7} | Batched Tiled Dense (ACTUAL): {:8.2} ms | ABB (incl. cold): {:6.2} ms | REAL Speedup: {:6.1}x | chk_err={:.2e}",
            dim, dense_ms, abb_ms, dense_ms / abb_ms, rel_diff
        );
    }
    println!();
}

fn main() {
    audit1_cross_base_cancellation();
    audit2_deep_arbitrary_lineage();
    audit3_actual_bridge_heap_and_rebase_cost();
    audit5_measured_batched_dense();
}
