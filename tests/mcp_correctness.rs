use dnads::mcp::{McpConfig, McpServer, parse_json};
use dnads::space::DnadsSpace;

#[test]
fn test_json_parser_roundtrip_and_unicode() {
    let raw = r#"{"msg":"hello \"world\"\n\u0041 \uD83D\uDE80","n":-42,"f":3.25,"ok":true,"arr":[1,null,false]}"#;
    let val = parse_json(raw).expect("valid json");
    assert_eq!(
        val.get("msg").and_then(|v| v.as_str()),
        Some("hello \"world\"\nA 🚀")
    );
    assert_eq!(val.get("n").and_then(|v| match v { dnads::mcp::Json::Int(x) => Some(*x), _ => None }), Some(-42));
    assert_eq!(val.get("ok").and_then(|v| v.as_bool()), Some(true));

    let reserialized = val.to_json_string();
    let reparsed = parse_json(&reserialized).expect("valid reserialized json");
    assert_eq!(val, reparsed);
}

#[test]
fn test_mcp_protocol_and_repo_tools_on_self() {
    let cfg = McpConfig {
        default_repo: Some(".".to_string()),
        pinned_rev: None,
        max_commits: 200,
        use_cache: false,
        default_space: None,
    };
    let mut srv = McpServer::new(cfg).expect("open self git repo");

    // 1. Initialize
    let init_resp = srv
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#,
        )
        .expect("init response");
    let init_j = parse_json(&init_resp).unwrap();
    assert_eq!(
        init_j
            .get("result")
            .and_then(|r| r.get("protocolVersion"))
            .and_then(|v| v.as_str()),
        Some("2024-11-05")
    );

    // 2. Notification must produce NO response
    assert!(
        srv.handle_json_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none()
    );

    // 3. Ping & tools/list
    let ping_resp = srv
        .handle_json_line(r#"{"jsonrpc":"2.0","id":"p1","method":"ping"}"#)
        .unwrap();
    assert!(parse_json(&ping_resp).unwrap().get("result").is_some());

    let list_resp = srv
        .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
        .unwrap();
    let list_j = parse_json(&list_resp).unwrap();
    let tools = list_j
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(|v| v.as_arr())
        .expect("tools array");
    assert_eq!(tools.len(), 9);

    // 4. Verify 100% file-set parity between DNADS BitDeltaSet and `git ls-tree -r --name-only HEAD`
    let verify_resp = srv
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"dnads_repo_verify_tree","arguments":{}}}"#,
        )
        .unwrap();
    let verify_j = parse_json(&verify_resp).unwrap();
    let text = verify_j
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|item| item.get("text"))
        .and_then(|t| t.as_str())
        .expect("tool content text");
    let payload = parse_json(text).expect("tool JSON text");
    assert_eq!(
        payload.get("exact_match").and_then(|v| v.as_bool()),
        Some(true),
        "DNADS tree must match git ls-tree 100%: {text}"
    );

    // 4b. Multi-revision historical parity audit across 15 revisions
    let multi_resp = srv
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"dnads_repo_verify_tree","arguments":{"sample_count":15,"include_merges":true}}}"#,
        )
        .unwrap();
    let multi_j = parse_json(&multi_resp).unwrap();
    let multi_text = multi_j
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|item| item.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let multi_payload = parse_json(multi_text).unwrap();
    assert_eq!(
        multi_payload.get("all_exact").and_then(|v| v.as_bool()),
        Some(true),
        "multi-revision audit failed: {multi_text}"
    );

    // 5. Repo context on `src/space.rs`
    let ctx_resp = srv
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"dnads_repo_context","arguments":{"files":["src/space.rs"],"top_k":5}}}"#,
        )
        .unwrap();
    let ctx_j = parse_json(&ctx_resp).unwrap();
    assert_eq!(
        ctx_j
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    let ctx_text = ctx_j
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|item| item.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let ctx_payload = parse_json(ctx_text).unwrap();
    assert_eq!(
        ctx_payload
            .get("matched_files")
            .and_then(|v| v.as_arr())
            .map(|a| a.len()),
        Some(1)
    );

    // 6. Unknown method returns JSON-RPC error -32601
    let err_resp = srv
        .handle_json_line(r#"{"jsonrpc":"2.0","id":5,"method":"nope/method"}"#)
        .unwrap();
    let err_j = parse_json(&err_resp).unwrap();
    assert_eq!(
        err_j
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(|v| match v { dnads::mcp::Json::Int(x) => Some(*x), _ => None }),
        Some(-32601)
    );
}

#[test]
fn test_mcp_space_tools() {
    let tmp = std::env::temp_dir().join(format!("dnads_mcp_space_{}.dnad", std::process::id()));
    let mut sp = DnadsSpace::new_vector(
        &[10.0, 20.0, 30.0, 40.0],
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        "v0",
        "base",
    );
    sp.fork_vector(0, "v1", "small step", &[(0, 11.0)])
        .unwrap();
    sp.fork_vector(1, "v2", "big shock", &[(2, 230.0)])
        .unwrap();
    sp.save_to_path(&tmp).unwrap();

    let cfg = McpConfig {
        default_repo: None,
        pinned_rev: None,
        max_commits: 100,
        use_cache: false,
        default_space: Some(tmp.to_string_lossy().into_owned()),
    };
    let mut srv = McpServer::new(cfg).unwrap();

    let anom_resp = srv
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"dnads_space_anomaly","arguments":{"mode":"parent","top_k":2}}}"#,
        )
        .unwrap();
    let anom_j = parse_json(&anom_resp).unwrap();
    let text = anom_j
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|item| item.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let payload = parse_json(text).unwrap();
    let top_label = payload
        .get("anomalies")
        .and_then(|a| a.as_arr())
        .and_then(|a| a.first())
        .and_then(|x| x.get("label"))
        .and_then(|v| v.as_str());
    assert_eq!(top_label, Some("v2"));

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_mcp_auto_refreshes_when_head_moves_and_supports_pinned_rev() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("dnads_mcp_refresh_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let run = |args: &[&str]| {
        let st = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };

    run(&["init", "-q"]);
    std::fs::write(dir.join("a.txt"), "v1\n").unwrap();
    run(&["add", "a.txt"]);
    run(&["commit", "-q", "-m", "initial commit"]);

    let repo_str = dir.to_string_lossy().into_owned();
    let cfg = McpConfig {
        default_repo: Some(repo_str.clone()),
        pinned_rev: None,
        max_commits: 100,
        use_cache: false,
        default_space: None,
    };
    let mut srv = McpServer::new(cfg).unwrap();

    let call_stats = |s: &mut McpServer| -> i64 {
        let resp = s
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"dnads_repo_stats","arguments":{}}}"#,
            )
            .unwrap();
        let j = parse_json(&resp).unwrap();
        let txt = j.get("result").unwrap().get("content").unwrap().as_arr().unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap();
        let p = parse_json(txt).unwrap();
        match p.get("commits_indexed") {
            Some(dnads::mcp::Json::Int(n)) => *n,
            other => panic!("unexpected stats: {other:?}"),
        }
    };

    assert_eq!(call_stats(&mut srv), 1);

    // Make a second commit while McpServer stays resident in RAM!
    std::fs::write(dir.join("b.txt"), "v2\n").unwrap();
    run(&["add", "b.txt"]);
    run(&["commit", "-q", "-m", "fix: add b.txt"]);

    // Must automatically detect moved HEAD and reload!
    assert_eq!(call_stats(&mut srv), 2);

    // Also test leak-free pinned_rev = HEAD~1 (must only see 1 commit!)
    let pinned_cfg = McpConfig {
        default_repo: Some(repo_str),
        pinned_rev: Some("HEAD~1".to_string()),
        max_commits: 100,
        use_cache: false,
        default_space: None,
    };
    let mut pinned_srv = McpServer::new(pinned_cfg).unwrap();
    assert_eq!(call_stats(&mut pinned_srv), 1);

    let _ = std::fs::remove_dir_all(&dir);
}
