use std::io::{Cursor, ErrorKind};
use std::path::PathBuf;

use dnads::{
    DnadsSpace, SpaceKind, load_adaptive_v2_snapshot, load_bitset_snapshot,
};

#[test]
fn space_vector_branching_lca_analytics_and_roundtrip() {
    let base = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let names: Vec<String> = ["BTC", "ETH", "SOL", "NVDA", "AAPL", "GOLD"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut sp = DnadsSpace::new_vector(&base, names, "day0", "initial baseline");

    let d1 = sp.fork_vector(0, "day1", "mild move", &[(0, 11.0), (1, 21.0)]).unwrap();
    let d2 = sp.fork_vector(d1, "day2", "flash crash", &[(0, 2.0), (2, 5.0)]).unwrap();
    let alt = sp.fork_vector(d1, "whatif_bull", "bull scenario", &[(0, 25.0), (3, 80.0)]).unwrap();

    assert_eq!(sp.kind(), SpaceKind::Vector);
    assert_eq!(sp.len(), 4);
    assert_eq!(sp.dim(), 6);
    assert_eq!(sp.resolve_version("latest"), Some(alt));
    assert_eq!(sp.resolve_version("day2"), Some(d2));
    assert_eq!(sp.resolve_version("-2"), Some(d2));
    assert_eq!(sp.resolve_dim("BTC"), Some(0));
    assert_eq!(sp.resolve_dim("NVDA"), Some(3));

    // LCA of day2 and whatif_bull must be day1 (1 hop each)
    assert_eq!(sp.find_lca(d2, alt), Some((d1, 1, 1)));

    // Top diffs between day2 and whatif_bull: NVDA (+40), SOL (+25), BTC (+23)
    let diffs = sp.top_diff_dims(d2, alt, 3);
    assert_eq!(diffs[0].0, 3);
    assert_eq!(diffs[1].0, 2);
    assert_eq!(diffs[2].0, 0);

    // External query search
    let q = vec![25.0f32, 21.0, 30.0, 80.0, 50.0, 60.0];
    let top = sp.top_k_vector_query(&q, 2, 2).unwrap();
    assert_eq!(top[0].0, alt);
    assert!((top[0].1 - 1.0).abs() < 1e-6);

    // Exact centroid
    let cent = sp.exact_centroid_subset(&[0, 1, 2, 3]);
    assert!((cent[0] - (10.0 + 11.0 + 2.0 + 25.0) / 4.0).abs() < 1e-5);

    // Full DSPC serialization roundtrip
    let mut buf = Vec::new();
    sp.save(&mut buf).unwrap();
    let loaded = DnadsSpace::load(Cursor::new(&buf)).unwrap();
    assert_eq!(loaded.len(), sp.len());
    assert_eq!(loaded.dim(), sp.dim());
    assert_eq!(loaded.find_lca(d2, alt), Some((d1, 1, 1)));
    assert!((loaded.pair_distance(d2, alt) - sp.pair_distance(d2, alt)).abs() < 1e-9);
}

#[test]
fn space_bitset_branching_and_roundtrip() {
    let names: Vec<String> = (0..128).map(|i| format!("user_{i}")).collect();
    let mut sp = DnadsSpace::new_bitset(128, &[0xFFFFu64, 0u64], names, "seg0", "initial");
    let s1 = sp.fork_bitset(0, "seg1", "add 2", &[(64, true), (65, true)], &[]).unwrap();
    let s2 = sp.fork_bitset(s1, "seg2", "flip 0", &[], &[0]).unwrap();

    assert_eq!(sp.kind(), SpaceKind::Bitset);
    assert_eq!(sp.pair_distance(0, s1), 2.0);
    assert_eq!(sp.pair_distance(s1, s2), 1.0);
    assert_eq!(sp.pair_distance(0, s2), 3.0);

    let mut buf = Vec::new();
    sp.save(&mut buf).unwrap();
    let loaded = DnadsSpace::load(Cursor::new(&buf)).unwrap();
    assert_eq!(loaded.kind(), SpaceKind::Bitset);
    assert_eq!(loaded.pair_distance(0, s2), 3.0);
    assert!((loaded.pair_similarity(0, s2) - sp.pair_similarity(0, s2)).abs() < 1e-12);
}

#[test]
fn space_hardening_rejects_oob_edits_and_duplicate_labels() {
    let mut sp = DnadsSpace::new_vector(&[1.0, 2.0, 3.0], vec![], "v0", "");

    // 1. Out-of-bounds edit index must return InvalidInput and leave space untouched.
    let err = sp.fork_vector(0, "bad_oob", "", &[(0, 9.0), (3, 4.0)]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(sp.len(), 1);
    assert_eq!(sp.resolve_version("bad_oob"), None);

    // 2. Duplicate label must return AlreadyExists and keep original mapping intact.
    let v1 = sp.fork_vector(0, "v1", "", &[(1, 5.0)]).unwrap();
    assert_eq!(v1, 1);
    let dup = sp.fork_vector(1, "v1", "", &[(2, 6.0)]).unwrap_err();
    assert_eq!(dup.kind(), ErrorKind::AlreadyExists);
    assert_eq!(sp.resolve_version("v1"), Some(1));
    assert_eq!(sp.len(), 2);
    assert_eq!(sp.make_unique_label("v1"), "v1#2");

    // Same guarantees for Bitset space
    let mut bsp = DnadsSpace::new_bitset(16, &[0u64], vec![], "b0", "");
    assert_eq!(
        bsp.fork_bitset(0, "oob_set", "", &[(16, true)], &[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bsp.fork_bitset(0, "oob_flip", "", &[], &[99]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bsp.fork_bitset(0, "b0", "", &[(0, true)], &[]).unwrap_err().kind(),
        ErrorKind::AlreadyExists
    );
    assert_eq!(bsp.len(), 1);
}

#[test]
fn storage_and_space_hardening_rejects_untrusted_malformed_bytes() {
    // 1. OOM-bomb AdaptiveV2 snapshot (n_chunks = u32::MAX) must fail cleanly without panicking!
    let mut bomb_v2 = Vec::new();
    bomb_v2.extend_from_slice(b"DNAD");
    bomb_v2.extend_from_slice(&[1u8, 1u8, 0, 0]);
    bomb_v2.extend_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        load_adaptive_v2_snapshot(Cursor::new(&bomb_v2)).unwrap_err().kind(),
        ErrorKind::InvalidData
    );

    // 2. OOM-bomb BitDeltaSet snapshot (n_chunks = u32::MAX) must fail cleanly!
    let mut bomb_bit = Vec::new();
    bomb_bit.extend_from_slice(b"DNAD");
    bomb_bit.extend_from_slice(&[2u8, 1u8, 0, 0]);
    bomb_bit.extend_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        load_bitset_snapshot(Cursor::new(&bomb_bit)).unwrap_err().kind(),
        ErrorKind::InvalidData
    );

    // 3. Out-of-bounds pool index in V2BaseDir (0 chunks in pool, base references chunk id 5!)
    let mut bad_pool = Vec::new();
    bad_pool.extend_from_slice(b"DNAD");
    bad_pool.extend_from_slice(&[1u8, 1u8, 0, 0]);
    bad_pool.extend_from_slice(&0u32.to_le_bytes()); // n_chunks = 0
    bad_pool.extend_from_slice(&1u32.to_le_bytes()); // n_bases = 1
    bad_pool.extend_from_slice(&16u64.to_le_bytes()); // dim = 16
    bad_pool.extend_from_slice(&12u32.to_le_bytes()); // chunk_bits = 12
    bad_pool.extend_from_slice(&0u32.to_le_bytes()); // root_shift = 0
    bad_pool.extend_from_slice(&0.0f64.to_le_bytes()); // norm_sq = 0
    bad_pool.extend_from_slice(&1u32.to_le_bytes()); // c_len = 1
    bad_pool.extend_from_slice(&5u32.to_le_bytes()); // cid = 5 (out of bounds!)
    assert_eq!(
        load_adaptive_v2_snapshot(Cursor::new(&bad_pool)).unwrap_err().kind(),
        ErrorKind::InvalidData
    );

    // 4. DSPC space with bogus huge dim or out-of-bounds version parent must return InvalidData!
    let mut bad_space = Vec::new();
    bad_space.extend_from_slice(b"DSPC");
    bad_space.extend_from_slice(&[1u8, 1u8, 0, 0]);
    bad_space.extend_from_slice(&u64::MAX.to_le_bytes()); // huge dim
    assert_eq!(
        DnadsSpace::load(Cursor::new(&bad_space)).unwrap_err().kind(),
        ErrorKind::InvalidData
    );

    let mut bad_parent = Vec::new();
    bad_parent.extend_from_slice(b"DSPC");
    bad_parent.extend_from_slice(&[1u8, 1u8, 0, 0]);
    bad_parent.extend_from_slice(&4u64.to_le_bytes()); // dim = 4
    bad_parent.extend_from_slice(&0u32.to_le_bytes()); // nd = 0
    bad_parent.extend_from_slice(&1u32.to_le_bytes()); // nv = 1
    bad_parent.extend_from_slice(&2u32.to_le_bytes()); // label len = 2
    bad_parent.extend_from_slice(b"v0");
    bad_parent.extend_from_slice(&99u32.to_le_bytes()); // parent = 99 >= nv=1!
    bad_parent.extend_from_slice(&0u32.to_le_bytes()); // note len = 0
    assert_eq!(
        DnadsSpace::load(Cursor::new(&bad_parent)).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
}

#[test]
fn space_atomic_save_replaces_cleanly() {
    let path = PathBuf::from(format!("/tmp/dnads_atomic_test_{}.dnad", std::process::id()));
    let mut sp = DnadsSpace::new_vector(&[1.0, 2.0, 3.0, 4.0], vec![], "v0", "init");
    sp.save_to_path(&path).unwrap();
    sp.fork_vector(0, "v1", "edit", &[(2, 99.0)]).unwrap();
    sp.save_to_path(&path).unwrap();

    let loaded = DnadsSpace::load_from_path(&path).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded.resolve_version("v1"), Some(1));
    let _ = std::fs::remove_file(&path);
}
