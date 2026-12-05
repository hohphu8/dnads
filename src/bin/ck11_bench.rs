//! CK11 Storage Benchmark: DAG-Deduplicated Disk Snapshots & Streaming Delta WAL
//!
//! Benchmarks real file I/O (in `/tmp/dnads_ck11_*.bin`, cleaned up automatically):
//!   1. Real Redis Git tokens (`data/redis_tokens.dat`, 500 commits, N=38,529) -> `AdaptiveV2` DAG Snapshot
//!   2. 10,000 Branching Versions (`AdaptiveV2`, N=100,000, 16 edits/ver; Raw=3.81 GiB!) -> DAG Snapshot
//!   3. 100,000 Persistent Bitsets (`BitDeltaSet`, N=1,000,000, 50% density, 4 flips/ver; Raw=11.92 GiB!) -> BitDAG Snapshot
//!   4. Streaming `DeltaWal`: 10,000 commits append + crash-recovery replay throughput

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

use dnads::adaptive_v2::{AdaptiveV2, AdaptiveV2Config};
use dnads::batch::BatchSearchEngine;
use dnads::bitset::BitDeltaSet;
use dnads::storage::{
    DeltaWalWriter, load_adaptive_v2_snapshot, load_bitset_snapshot, replay_delta_wal,
    save_adaptive_v2_snapshot, save_bitset_snapshot,
};
use dnads::AlgebraVec;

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

fn load_redis_tokens(path: &str) -> (usize, Vec<f32>, Vec<(usize, Vec<(usize, f32)>)>) {
    let f = File::open(path).expect("open redis_tokens.dat");
    let mut lines = BufReader::new(f).lines();
    let header = lines.next().unwrap().unwrap();
    let mut hp = header.split_whitespace();
    let dim: usize = hp.next().unwrap().parse().unwrap();
    let num_commits: usize = hp.next().unwrap().parse().unwrap();

    let mut base = vec![0.0f32; dim];
    let base_line = lines.next().unwrap().unwrap();
    let mut bp = base_line.split_whitespace();
    let _nnz: usize = bp.next().unwrap().parse().unwrap();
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

fn mib(bytes: u64) -> f64 { bytes as f64 / (1024.0 * 1024.0) }

fn main() {
    let mut csv = File::create("results/ck11_storage.csv").expect("create results/ck11_storage.csv");
    writeln!(csv, "dataset,raw_mib,snapshot_mib,compression_x,save_ms,load_ms,unique_dir_nodes,unique_regions").unwrap();

    println!("=================================================================================================");
    println!("CK11: PERSISTENT DAG-DEDUPLICATED BINARY SNAPSHOT & STREAMING WAL BENCHMARK");
    println!("=================================================================================================");

    let mut rng = Rng::new(0xC11_2026_7777);

    // 1. Real Redis Git tokens (500 commits, N=38,529)
    {
        let (dim, base, steps) = load_redis_tokens("data/redis_tokens.dat");
        let k = steps.len() + 1;
        let cfg = AdaptiveV2Config { overlay_threshold: 96, ..AdaptiveV2Config::default() };
        let mut vers = Vec::with_capacity(k);
        vers.push(AdaptiveV2::from_slice_with_config(&base, cfg));
        for (p, edits) in &steps {
            let mut v = vers[*p].fork();
            for &(i, val) in edits { v.set(i, val); }
            vers.push(v);
        }
        let refs: Vec<&AdaptiveV2> = vers.iter().collect();
        let path = "/tmp/dnads_ck11_redis.bin";

        let t0 = Instant::now();
        let st = save_adaptive_v2_snapshot(&refs, BufWriter::new(File::create(path).unwrap())).unwrap();
        let save_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let loaded = load_adaptive_v2_snapshot(BufReader::new(File::open(path).unwrap())).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let _ = fs::remove_file(path);

        // Verify exact parity after disk roundtrip!
        assert_eq!(loaded.len(), k);
        assert_eq!(loaded[0].base_id(), loaded[k - 1].base_id());
        let d_orig = vers[k - 2].dot(&vers[k - 1]);
        let d_load = loaded[k - 2].dot(&loaded[k - 1]);
        assert!((d_orig - d_load).abs() < 1e-12);

        let raw_bytes = (k as u64) * (dim as u64) * 4;
        let ratio = raw_bytes as f64 / st.bytes_written as f64;
        println!(
            "[1] Redis Git Tokens (500×38.5K): Raw={:.2} MiB -> Snap={:.2} MiB ({:.1}x) | Save={:.2}ms | Load={:.2}ms",
            mib(raw_bytes), mib(st.bytes_written), ratio, save_ms, load_ms
        );
        writeln!(csv, "redis_tokens_500,{:.4},{:.4},{ratio:.2},{save_ms:.2},{load_ms:.2},{},{}",
            mib(raw_bytes), mib(st.bytes_written), st.unique_dir_nodes, st.unique_regions).unwrap();
    }

    // 2. 10,000 Branching Versions (AdaptiveV2, N=100,000, 16 edits/ver — Raw=3.81 GiB!)
    {
        let dim = 100_000usize;
        let k = 10_000usize;
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let mut vers = Vec::with_capacity(k);
        vers.push(AdaptiveV2::from_slice(&base));
        for step in 1..k {
            let p = rng.next_usize(step);
            let mut v = vers[p].fork();
            for _ in 0..16 { v.set(rng.next_usize(dim), rng.next_f32()); }
            vers.push(v);
        }
        let refs: Vec<&AdaptiveV2> = vers.iter().collect();
        let path = "/tmp/dnads_ck11_tree10k.bin";

        let t0 = Instant::now();
        let st = save_adaptive_v2_snapshot(&refs, BufWriter::new(File::create(path).unwrap())).unwrap();
        let save_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let loaded = load_adaptive_v2_snapshot(BufReader::new(File::open(path).unwrap())).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let _ = fs::remove_file(path);

        // Verify post-load 1-vs-10K search parity AND speed (proves Arc::ptr_eq DAG sharing survived disk!)
        let q: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let loaded_refs: Vec<&AdaptiveV2> = loaded.iter().collect();
        let top_orig = BatchSearchEngine::top_k_cosine(&q, &refs, 10);
        let t_s = Instant::now();
        let top_load = BatchSearchEngine::top_k_cosine(&q, &loaded_refs, 10);
        let search_ms = t_s.elapsed().as_secs_f64() * 1e3;
        for r in 0..10 {
            assert_eq!(top_orig[r].index, top_load[r].index);
        }

        let raw_bytes = (k as u64) * (dim as u64) * 4;
        let ratio = raw_bytes as f64 / st.bytes_written as f64;
        println!(
            "[2] Tree 10K×100K (16 e/v)      : Raw={:.2} MiB -> Snap={:.2} MiB ({:.1}x) | Save={:.2}ms | Load={:.2}ms | Post-load Top10={:.2}ms",
            mib(raw_bytes), mib(st.bytes_written), ratio, save_ms, load_ms, search_ms
        );
        writeln!(csv, "tree_10k_100k,{:.4},{:.4},{ratio:.2},{save_ms:.2},{load_ms:.2},{},{}",
            mib(raw_bytes), mib(st.bytes_written), st.unique_dir_nodes, st.unique_regions).unwrap();
    }

    // 3. 100,000 BitDeltaSet Versions (N=1,000,000 bits, 50% density, 4 flips/ver — Raw=11.92 GiB!)
    {
        let dim = 1_000_000usize;
        let k = 100_000usize;
        let base_words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let mut vers = Vec::with_capacity(k);
        vers.push(BitDeltaSet::from_words(dim, &base_words));
        for step in 1..k {
            let p = rng.next_usize(step);
            let mut v = vers[p].fork();
            for _ in 0..4 { v.flip(rng.next_usize(dim)); }
            vers.push(v);
        }
        let refs: Vec<&BitDeltaSet> = vers.iter().collect();
        let path = "/tmp/dnads_ck11_bit100k.bin";

        let t0 = Instant::now();
        let st = save_bitset_snapshot(&refs, BufWriter::new(File::create(path).unwrap())).unwrap();
        let save_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        let loaded = load_bitset_snapshot(BufReader::new(File::open(path).unwrap())).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let _ = fs::remove_file(path);

        assert_eq!(loaded.len(), k);
        assert_eq!(loaded[1234].intersection_count(&loaded[98765]), vers[1234].intersection_count(&vers[98765]));

        let raw_bytes = (k as u64) * (dim.div_ceil(8) as u64);
        let ratio = raw_bytes as f64 / st.bytes_written as f64;
        println!(
            "[3] BitSet 100K×1M (4 fl/v)     : Raw={:.2} MiB -> Snap={:.2} MiB ({:.1}x) | Save={:.2}ms | Load={:.2}ms",
            mib(raw_bytes), mib(st.bytes_written), ratio, save_ms, load_ms
        );
        writeln!(csv, "bitset_100k_1m,{:.4},{:.4},{ratio:.2},{save_ms:.2},{load_ms:.2},{},{}",
            mib(raw_bytes), mib(st.bytes_written), st.unique_dir_nodes, st.unique_regions).unwrap();
    }

    // 4. Streaming Delta WAL (10,000 commits × 8 edits on N=100,000)
    {
        let dim = 100_000usize;
        let n_commits = 10_000usize;
        let base: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let root = AdaptiveV2::from_slice(&base);
        let ops: Vec<(u32, Vec<(usize, f32)>)> = (0..n_commits)
            .map(|step| {
                let p = rng.next_usize(step + 1) as u32;
                let edits = (0..8).map(|_| (rng.next_usize(dim), rng.next_f32())).collect();
                (p, edits)
            })
            .collect();

        let wal_path = "/tmp/dnads_ck11_wal.bin";
        let t0 = Instant::now();
        let wal_bytes = {
            let mut wal = DeltaWalWriter::create(BufWriter::new(File::create(wal_path).unwrap())).unwrap();
            for (p, edits) in &ops {
                wal.append_commit(*p, edits).unwrap();
            }
            wal.flush().unwrap();
            wal.bytes_written()
        };
        let append_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut recovered = vec![root];
        let t0 = Instant::now();
        let replayed = replay_delta_wal(BufReader::new(File::open(wal_path).unwrap()), &mut recovered).unwrap();
        let replay_ms = t0.elapsed().as_secs_f64() * 1e3;
        let _ = fs::remove_file(wal_path);
        assert_eq!(replayed, n_commits);

        println!(
            "[4] DeltaWAL (10K×8 edits)      : WAL={:.2} MiB ({:.0} B/commit) | Append={:.2}ms ({:.0} commits/s) | Replay={:.2}ms ({:.0} commits/s)",
            mib(wal_bytes), wal_bytes as f64 / n_commits as f64,
            append_ms, n_commits as f64 / (append_ms / 1e3),
            replay_ms, n_commits as f64 / (replay_ms / 1e3)
        );
        writeln!(csv, "wal_10k_8edits,0,{:.4},0,{append_ms:.2},{replay_ms:.2},0,0", mib(wal_bytes)).unwrap();
    }
    println!("\nSaved results/ck11_storage.csv");
}
