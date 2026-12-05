use std::io::Cursor;

use dnads::{DnadsSpace, SpaceKind};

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
    assert_eq!(sp.resolve_version("latest"), Some(alt));
    assert_eq!(sp.resolve_version("day2"), Some(d2));
    assert_eq!(sp.resolve_version("-2"), Some(d2));
    assert_eq!(sp.resolve_dim("BTC"), Some(0));
    assert_eq!(sp.resolve_dim("NVDA"), Some(3));

    // LCA of day2 and whatif_bull must be day1 (1 hop each)
    assert_eq!(sp.find_lca(d2, alt), Some((d1, 1, 1)));

    // Top diffs between day2 and whatif_bull: NVDA (+40) and BTC (+23) and SOL (+25)
    let diffs = sp.top_diff_dims(d2, alt, 3);
    assert_eq!(diffs[0].0, 3); // NVDA: 40 -> 80 (+40)
    assert_eq!(diffs[1].0, 2); // SOL: 5 -> 30 (+25)
    assert_eq!(diffs[2].0, 0); // BTC: 2 -> 25 (+23)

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
    assert_eq!(loaded.dim, sp.dim);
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
