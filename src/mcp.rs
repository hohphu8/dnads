//! `dnads::mcp`: Zero-Dependency Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server.
//!
//! Exposes DNADS Repository Intelligence (`RepoIndex`) and universal `.dnad` space analytics
//! (`DnadsSpace`) over newline-delimited JSON-RPC 2.0 stdio for coding agents (Claude Code,
//! Codex, Cursor, Antigravity, etc.).
//!
//! Protocol version: `2024-11-05` (compatible with standard stdio MCP clients).
//! Never writes diagnostic logs to `stdout`; only valid JSON-RPC frames go to `stdout`.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::time::Instant;

use crate::repo_index::RepoIndex;
use crate::space::{DnadsSpace, SpaceKind, SpacePayload};
use crate::AlgebraVec;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "dnads-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

// =================================================================================================
// Minimal Zero-Dependency JSON Value + UTF-8 Parser + Serializer
// =================================================================================================

/// Minimal JSON value type for MCP JSON-RPC 2.0 framing.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// 64-bit float.
    Float(f64),
    /// UTF-8 string.
    Str(String),
    /// JSON array.
    Arr(Vec<Json>),
    /// Ordered JSON object.
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// Looks up a field on a JSON object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }

    /// Returns inner `&str` if `Json::Str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns `bool` if `Json::Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns `usize` if non-negative `Json::Int` or integral `Json::Float`.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Int(n) if *n >= 0 => Some(*n as usize),
            Json::Float(f) if *f >= 0.0 && f.is_finite() => Some(*f as usize),
            _ => None,
        }
    }

    /// Returns slice if `Json::Arr`.
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    /// Serializes this value into compact single-line JSON.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Int(n) => out.push_str(&n.to_string()),
            Json::Float(f) => {
                if f.is_finite() {
                    out.push_str(&format!("{f:.6}"));
                } else {
                    out.push_str("null");
                }
            }
            Json::Str(s) => write_escaped_str(out, s),
            Json::Arr(arr) => {
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_json(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(out, k);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            s,
            b: s.as_bytes(),
            i: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".into());
        }
        let hex = &self.s[self.i..self.i + 4];
        self.i += 4;
        u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hex escape `{hex}`"))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let start = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                self.i += 1;
            }
            if self.i > start {
                out.push_str(&self.s[start..self.i]);
            }
            if self.i >= self.b.len() {
                return Err("unterminated string".into());
            }
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            // Escape sequence
            if self.i >= self.b.len() {
                return Err("unterminated escape".into());
            }
            let esc = self.b[self.i];
            self.i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{08}'),
                b'f' => out.push('\u{0C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let u1 = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                            return Err("missing low surrogate".into());
                        }
                        self.i += 2;
                        let u2 = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return Err("invalid low surrogate".into());
                        }
                        let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                        let ch = char::from_u32(cp).ok_or_else(|| "invalid unicode scalar".to_string())?;
                        out.push(ch);
                    } else {
                        let ch = char::from_u32(u1 as u32)
                            .ok_or_else(|| "invalid unicode scalar".to_string())?;
                        out.push(ch);
                    }
                }
                other => return Err(format!("invalid escape `\\{}`", other as char)),
            }
        }
        Err("unterminated string".into())
    }

    fn parse_val(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 64 {
            return Err("JSON nesting depth exceeded".into());
        }
        match self.peek() {
            Some(b'"') => Ok(Json::Str(self.parse_str()?)),
            Some(b'{') => {
                self.i += 1;
                let mut pairs = Vec::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(pairs));
                }
                loop {
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err("expected ':'".into());
                    }
                    self.i += 1;
                    let v = self.parse_val(depth + 1)?;
                    pairs.push((k, v));
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or '}'".into()),
                    }
                }
                Ok(Json::Obj(pairs))
            }
            Some(b'[') => {
                self.i += 1;
                let mut arr = Vec::new();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Json::Arr(arr));
                }
                loop {
                    arr.push(self.parse_val(depth + 1)?);
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or ']'".into()),
                    }
                }
                Ok(Json::Arr(arr))
            }
            Some(b't') if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(Json::Bool(true))
            }
            Some(b'f') if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(Json::Bool(false))
            }
            Some(b'n') if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(Json::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => {
                let start = self.i;
                let mut is_float = false;
                if self.b[self.i] == b'-' {
                    self.i += 1;
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                if self.i < self.b.len() && self.b[self.i] == b'.' {
                    is_float = true;
                    self.i += 1;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                if self.i < self.b.len() && matches!(self.b[self.i], b'e' | b'E') {
                    is_float = true;
                    self.i += 1;
                    if self.i < self.b.len() && matches!(self.b[self.i], b'+' | b'-') {
                        self.i += 1;
                    }
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                let tok = &self.s[start..self.i];
                if !is_float
                    && let Ok(n) = tok.parse::<i64>()
                {
                    return Ok(Json::Int(n));
                }
                let f = tok.parse::<f64>().map_err(|_| format!("bad number `{tok}`"))?;
                Ok(Json::Float(f))
            }
            Some(c) => Err(format!("unexpected byte `{}`", c as char)),
            None => Err("unexpected EOF".into()),
        }
    }
}

/// Parses a single JSON value from `s`.
pub fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = Parser::new(s);
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err("trailing tokens after JSON value".into());
    }
    Ok(val)
}

fn j_obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn j_str(s: impl Into<String>) -> Json {
    Json::Str(s.into())
}

// =================================================================================================
// MCP Server Configuration & State
// =================================================================================================

/// Startup configuration for [`McpServer`].
#[derive(Clone, Debug)]
pub struct McpConfig {
    /// Default Git repository path (if any).
    pub default_repo: Option<String>,
    /// Optional revision cutoff (e.g. `<commit>~1` for leak-free historical evaluation).
    /// When `None`, tracks live `HEAD` and automatically refreshes whenever `HEAD` moves.
    pub pinned_rev: Option<String>,
    /// Maximum `--first-parent` commits to index per repository.
    pub max_commits: usize,
    /// Whether to persist/load `<git-dir>/dnads-repo-index.bin`.
    pub use_cache: bool,
    /// Default `.dnad` space path (if any).
    pub default_space: Option<String>,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            default_repo: None,
            pinned_rev: None,
            max_commits: 20_000,
            use_cache: true,
            default_space: None,
        }
    }
}

/// Stateful zero-dependency MCP server holding cached `RepoIndex` and `DnadsSpace` handles.
pub struct McpServer {
    cfg: McpConfig,
    repos: HashMap<String, RepoIndex>,
    spaces: HashMap<String, DnadsSpace>,
}

impl McpServer {
    /// Creates a new MCP server and preloads any configured default repo or space.
    pub fn new(cfg: McpConfig) -> io::Result<Self> {
        let mut srv = Self {
            cfg: cfg.clone(),
            repos: HashMap::new(),
            spaces: HashMap::new(),
        };
        if let Some(ref repo) = cfg.default_repo {
            let rev = cfg.pinned_rev.as_deref().unwrap_or("HEAD");
            let idx = RepoIndex::open_at_rev(repo, rev, cfg.max_commits, cfg.use_cache)?;
            srv.repos.insert(repo.clone(), idx);
        }
        if let Some(ref sp_path) = cfg.default_space {
            let sp = DnadsSpace::load_from_path(sp_path)?;
            srv.spaces.insert(sp_path.clone(), sp);
        }
        Ok(srv)
    }

    fn get_or_load_repo(&mut self, args: &Json) -> Result<&RepoIndex, String> {
        let path = args
            .get("repo_path")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| self.cfg.default_repo.clone())
            .unwrap_or_else(|| ".".to_string());
        let max_commits = args
            .get("max_commits")
            .and_then(|v| v.as_usize())
            .unwrap_or(self.cfg.max_commits);

        let needs_reload = match self.repos.get(&path) {
            None => true,
            Some(existing) => {
                if self.cfg.pinned_rev.is_some() {
                    false
                } else {
                    match RepoIndex::current_head_hash(&path) {
                        Ok(live_head) => live_head != existing.head_hash(),
                        Err(_) => false,
                    }
                }
            }
        };

        if needs_reload {
            let rev = self.cfg.pinned_rev.as_deref().unwrap_or("HEAD");
            let idx = RepoIndex::open_at_rev(&path, rev, max_commits, self.cfg.use_cache)
                .map_err(|e| format!("failed to open git repo `{path}` at `{rev}`: {e}"))?;
            self.repos.insert(path.clone(), idx);
        }
        Ok(self.repos.get(&path).unwrap())
    }

    fn get_or_load_space(&mut self, args: &Json) -> Result<&DnadsSpace, String> {
        let path = args
            .get("space_path")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| self.cfg.default_space.clone())
            .ok_or_else(|| "missing `space_path` (and no default `--space` configured)".to_string())?;
        if !self.spaces.contains_key(&path) {
            let sp = DnadsSpace::load_from_path(&path)
                .map_err(|e| format!("failed to load space `{path}`: {e}"))?;
            self.spaces.insert(path.clone(), sp);
        }
        Ok(self.spaces.get(&path).unwrap())
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over `stdin` / `stdout`.
    pub fn run_stdio(&mut self) -> io::Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = stdout.lock();
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_json_line(trimmed) {
                writeln!(out, "{resp}")?;
                out.flush()?;
            }
        }
        Ok(())
    }

    /// Processes a single JSON-RPC 2.0 request/notification line.
    ///
    /// Returns `None` for notifications (no `id` field), or `Some(serialized_json)` for responses.
    pub fn handle_json_line(&mut self, line: &str) -> Option<String> {
        let req = match parse_json(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(
                    rpc_error(Json::Null, -32700, &format!("Parse error: {e}")).to_json_string(),
                );
            }
        };

        let id = req.get("id").cloned();
        let method = match req.get("method").and_then(|v| v.as_str()) {
            Some(m) => m,
            None => {
                return id.map(|i| {
                    rpc_error(i, -32600, "Invalid Request: missing `method`").to_json_string()
                });
            }
        };

        // Notifications (no `id`) receive no response per JSON-RPC 2.0.
        let req_id = id?;
        let params = req.get("params").cloned().unwrap_or(Json::Obj(Vec::new()));

        let resp = match method {
            "initialize" => rpc_result(
                req_id,
                j_obj(vec![
                    ("protocolVersion", j_str(MCP_PROTOCOL_VERSION)),
                    ("capabilities", j_obj(vec![("tools", j_obj(vec![]))])),
                    (
                        "serverInfo",
                        j_obj(vec![
                            ("name", j_str(SERVER_NAME)),
                            ("version", j_str(SERVER_VERSION)),
                        ]),
                    ),
                ]),
            ),
            "ping" => rpc_result(req_id, j_obj(vec![])),
            "tools/list" => rpc_result(req_id, j_obj(vec![("tools", tools_schema())])),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or(Json::Obj(Vec::new()));
                match self.dispatch_tool(name, &arguments) {
                    Ok(payload) => rpc_result(
                        req_id,
                        j_obj(vec![
                            (
                                "content",
                                Json::Arr(vec![j_obj(vec![
                                    ("type", j_str("text")),
                                    ("text", j_str(payload.to_json_string())),
                                ])]),
                            ),
                            ("isError", Json::Bool(false)),
                        ]),
                    ),
                    Err(msg) => rpc_result(
                        req_id,
                        j_obj(vec![
                            (
                                "content",
                                Json::Arr(vec![j_obj(vec![
                                    ("type", j_str("text")),
                                    ("text", j_str(msg)),
                                ])]),
                            ),
                            ("isError", Json::Bool(true)),
                        ]),
                    ),
                }
            }
            other => rpc_error(req_id, -32601, &format!("Method not found: `{other}`")),
        };

        Some(resp.to_json_string())
    }

    fn dispatch_tool(&mut self, name: &str, args: &Json) -> Result<Json, String> {
        match name {
            "dnads_repo_stats" => self.tool_repo_stats(args),
            "dnads_repo_context" => self.tool_repo_context(args),
            "dnads_repo_compare" => self.tool_repo_compare(args),
            "dnads_repo_drift" => self.tool_repo_drift(args),
            "dnads_repo_verify_tree" => self.tool_repo_verify_tree(args),
            "dnads_space_stats" => self.tool_space_stats(args),
            "dnads_space_search" => self.tool_space_search(args),
            "dnads_space_compare" => self.tool_space_compare(args),
            "dnads_space_anomaly" => self.tool_space_anomaly(args),
            other => Err(format!("unknown tool `{other}`")),
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Git Repository Intelligence Tools
    // ---------------------------------------------------------------------------------------------

    fn tool_repo_stats(&mut self, args: &Json) -> Result<Json, String> {
        let idx = self.get_or_load_repo(args)?;
        let n = idx.commits.len();
        let first = &idx.commits[0];
        let last = &idx.commits[n - 1];
        let span_j = idx.file_sets[0].jaccard(&idx.file_sets[n - 1]);
        let span_h = idx.file_sets[0].hamming_distance(&idx.file_sets[n - 1]);
        let files_head = idx.file_sets[n - 1].count_ones();
        Ok(j_obj(vec![
            ("repo", j_str(&idx.repo_path)),
            ("scope", j_str("--first-parent")),
            ("commits_indexed", Json::Int(n as i64)),
            ("tracked_paths_total", Json::Int(idx.file_names.len() as i64)),
            ("files_at_head", Json::Int(files_head as i64)),
            ("oldest_commit", j_str(&first.short_hash)),
            ("oldest_date", j_str(&first.date)),
            ("head_commit", j_str(&last.short_hash)),
            ("head_date", j_str(&last.date)),
            ("span_tree_jaccard", Json::Float(span_j)),
            ("span_tree_hamming", Json::Int(span_h as i64)),
            ("from_cache", Json::Bool(idx.from_cache)),
            ("extract_ms", Json::Float(idx.extract_ms)),
            ("build_ms", Json::Float(idx.build_ms)),
        ]))
    }

    fn tool_repo_context(&mut self, args: &Json) -> Result<Json, String> {
        let idx = self.get_or_load_repo(args)?;
        let mut files: Vec<String> = args
            .get("files")
            .and_then(|v| v.as_arr())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(single) = args.get("file").and_then(|v| v.as_str()) {
            files.push(single.to_string());
        }
        let used_working_tree = files.is_empty();
        if files.is_empty() {
            files = idx.working_tree_files();
        }
        let top_k = args.get("top_k").and_then(|v| v.as_usize()).unwrap_or(8);
        let no_merges = args.get("no_merges").and_then(|v| v.as_bool()).unwrap_or(true);
        let max_commit_files = args
            .get("max_commit_files")
            .and_then(|v| v.as_usize())
            .unwrap_or(40);

        let rep = idx.repo_context(&files, top_k, no_merges, max_commit_files);
        Ok(j_obj(vec![
            ("scope", j_str(rep.scope)),
            ("used_working_tree_diff", Json::Bool(used_working_tree)),
            ("total_commits_indexed", Json::Int(rep.total_commits as i64)),
            ("query_ms", Json::Float(rep.query_ms)),
            (
                "matched_files",
                Json::Arr(rep.matched_files.into_iter().map(j_str).collect()),
            ),
            (
                "missing_files",
                Json::Arr(rep.missing_files.into_iter().map(j_str).collect()),
            ),
            (
                "file_volatility",
                Json::Arr(
                    rep.file_stats
                        .into_iter()
                        .map(|f| {
                            j_obj(vec![
                                ("file", j_str(f.path)),
                                ("commits_touching", Json::Int(f.commits_touching as i64)),
                                ("bugfix_commits", Json::Int(f.bugfix_commits as i64)),
                                ("bug_rate_pct", Json::Float(f.bug_rate_pct)),
                                ("idf", Json::Float(f.idf)),
                                ("exists_at_head", Json::Bool(f.exists_at_head)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "co_changed_files",
                Json::Arr(
                    rep.co_changed
                        .into_iter()
                        .map(|c| {
                            j_obj(vec![
                                ("file", j_str(c.path)),
                                ("co_commits", Json::Int(c.co_commits as i64)),
                                ("target_commits", Json::Int(c.target_commits as i64)),
                                ("coupling_pct", Json::Float(c.coupling_pct)),
                                ("jaccard", Json::Float(c.jaccard)),
                                ("bugfix_co_commits", Json::Int(c.bugfix_co_commits as i64)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "relevant_bugfixes",
                Json::Arr(rep.relevant_bugfixes.into_iter().map(related_to_json).collect()),
            ),
            (
                "relevant_commits",
                Json::Arr(rep.relevant_commits.into_iter().map(related_to_json).collect()),
            ),
            (
                "structural_shocks",
                Json::Arr(rep.structural_shocks.into_iter().map(drift_to_json).collect()),
            ),
        ]))
    }

    fn tool_repo_compare(&mut self, args: &Json) -> Result<Json, String> {
        let rev_a = args
            .get("rev_a")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `rev_a`".to_string())?;
        let rev_b = args
            .get("rev_b")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `rev_b`".to_string())?;
        let max_diffs = args.get("max_diff_files").and_then(|v| v.as_usize()).unwrap_or(15);
        let idx = self.get_or_load_repo(args)?;
        let rep = idx
            .compare_commits(rev_a, rev_b, max_diffs)
            .map_err(|e| e.to_string())?;
        Ok(j_obj(vec![
            ("commit_a", j_str(rep.a.short_hash)),
            ("date_a", j_str(rep.a.date)),
            ("commit_b", j_str(rep.b.short_hash)),
            ("date_b", j_str(rep.b.date)),
            ("query_us", Json::Float(rep.query_us)),
            ("tree_jaccard", Json::Float(rep.tree_jaccard)),
            ("tree_hamming", Json::Int(rep.tree_hamming as i64)),
            ("tree_intersection", Json::Int(rep.tree_intersection as i64)),
            ("files_a", Json::Int(rep.files_a as i64)),
            ("files_b", Json::Int(rep.files_b as i64)),
            ("churn_cosine", Json::Float(rep.churn_cosine)),
            ("churn_l2", Json::Float(rep.churn_l2)),
            (
                "added_in_b_sample",
                Json::Arr(rep.added_in_b.into_iter().map(j_str).collect()),
            ),
            (
                "removed_in_b_sample",
                Json::Arr(rep.removed_in_b.into_iter().map(j_str).collect()),
            ),
        ]))
    }

    fn tool_repo_drift(&mut self, args: &Json) -> Result<Json, String> {
        let top_k = args.get("top_k").and_then(|v| v.as_usize()).unwrap_or(10);
        let idx = self.get_or_load_repo(args)?;
        let (drifts, query_ms) = idx.top_drift(top_k);
        Ok(j_obj(vec![
            ("total_commits", Json::Int(idx.commits.len() as i64)),
            ("query_ms", Json::Float(query_ms)),
            ("top_drifts", Json::Arr(drifts.into_iter().map(drift_to_json).collect())),
        ]))
    }

    fn tool_repo_verify_tree(&mut self, args: &Json) -> Result<Json, String> {
        let sample_count = args.get("sample_count").and_then(|v| v.as_usize()).unwrap_or(1);
        let include_merges = args
            .get("include_merges")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let idx = self.get_or_load_repo(args)?;
        if sample_count > 1 {
            let rep = idx
                .verify_tree_sample(sample_count, include_merges)
                .map_err(|e| e.to_string())?;
            return Ok(j_obj(vec![
                ("scope", j_str(rep.scope)),
                ("total_checked", Json::Int(rep.total_checked as i64)),
                ("merges_checked", Json::Int(rep.merges_checked as i64)),
                ("exact_matches", Json::Int(rep.exact_matches as i64)),
                ("all_exact", Json::Bool(rep.mismatches.is_empty())),
                ("query_ms", Json::Float(rep.query_ms)),
                (
                    "mismatches",
                    Json::Arr(
                        rep.mismatches
                            .into_iter()
                            .map(|m| {
                                j_obj(vec![
                                    ("commit_hash", j_str(m.commit_hash)),
                                    ("commit_idx", Json::Int(m.commit_idx as i64)),
                                    ("git_file_count", Json::Int(m.git_file_count as i64)),
                                    ("dnads_file_count", Json::Int(m.dnads_file_count as i64)),
                                    (
                                        "missing_in_dnads",
                                        Json::Arr(m.missing_in_dnads.into_iter().map(j_str).collect()),
                                    ),
                                    (
                                        "extra_in_dnads",
                                        Json::Arr(m.extra_in_dnads.into_iter().map(j_str).collect()),
                                    ),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]));
        }

        let rev = args.get("rev").and_then(|v| v.as_str());
        let rep = idx.verify_tree(rev).map_err(|e| e.to_string())?;
        Ok(j_obj(vec![
            ("commit_hash", j_str(rep.commit_hash)),
            ("commit_idx", Json::Int(rep.commit_idx as i64)),
            ("scope", j_str(rep.scope)),
            ("git_file_count", Json::Int(rep.git_file_count as i64)),
            ("dnads_file_count", Json::Int(rep.dnads_file_count as i64)),
            ("exact_match", Json::Bool(rep.exact_match)),
            (
                "missing_in_dnads",
                Json::Arr(rep.missing_in_dnads.into_iter().map(j_str).collect()),
            ),
            (
                "extra_in_dnads",
                Json::Arr(rep.extra_in_dnads.into_iter().map(j_str).collect()),
            ),
        ]))
    }

    // ---------------------------------------------------------------------------------------------
    // Universal DnadsSpace Tools
    // ---------------------------------------------------------------------------------------------

    fn tool_space_stats(&mut self, args: &Json) -> Result<Json, String> {
        let sp = self.get_or_load_space(args)?;
        let n = sp.len();
        let kind_str = match sp.kind() {
            SpaceKind::Vector => "Vector",
            SpaceKind::Bitset => "Bitset",
        };
        let mut child_cnt = vec![0usize; n];
        let mut depth = vec![0usize; n];
        for (i, vm) in sp.versions().iter().enumerate() {
            if let Some(p) = vm.parent {
                child_cnt[p] += 1;
                depth[i] = depth[p] + 1;
            }
        }
        let max_depth = depth.into_iter().max().unwrap_or(0);
        let branch_points = child_cnt.iter().filter(|&&c| c > 1).count();
        let leaves = child_cnt.iter().filter(|&&c| c == 0).count();
        Ok(j_obj(vec![
            ("kind", j_str(kind_str)),
            ("dim", Json::Int(sp.dim() as i64)),
            ("named_dims", Json::Int(sp.dim_names().len() as i64)),
            ("versions", Json::Int(n as i64)),
            ("first_label", j_str(&sp.versions()[0].label)),
            ("latest_label", j_str(&sp.versions()[n - 1].label)),
            ("max_depth", Json::Int(max_depth as i64)),
            ("branch_points", Json::Int(branch_points as i64)),
            ("leaves", Json::Int(leaves as i64)),
        ]))
    }

    fn tool_space_search(&mut self, args: &Json) -> Result<Json, String> {
        let ver = args.get("version").and_then(|v| v.as_str()).unwrap_or("latest");
        let top_k = args.get("top_k").and_then(|v| v.as_usize()).unwrap_or(5).clamp(1, 100);
        let threads = args.get("threads").and_then(|v| v.as_usize()).unwrap_or(4).clamp(1, 32);
        let sp = self.get_or_load_space(args)?;
        let qid = sp
            .resolve_version(ver)
            .ok_or_else(|| format!("unknown version `{ver}`"))?;

        let t0 = Instant::now();
        let hits: Vec<(usize, f64)> = match sp.payload() {
            SpacePayload::Vector(v) => {
                let q: Vec<f32> = (0..sp.dim()).map(|d| v[qid].get(d)).collect();
                sp.top_k_vector_query(&q, top_k + 1, threads)
                    .map_err(|e| e.to_string())?
                    .into_iter()
                    .filter(|&(i, _)| i != qid)
                    .take(top_k)
                    .collect()
            }
            SpacePayload::Bitset(v) => {
                let q = v[qid].to_words();
                sp.top_k_bitset_query(&q, top_k + 1, threads)
                    .map_err(|e| e.to_string())?
                    .into_iter()
                    .filter(|&(i, _)| i != qid)
                    .take(top_k)
                    .collect()
            }
        };
        let query_ms = t0.elapsed().as_secs_f64() * 1e3;
        let metric = match sp.kind() {
            SpaceKind::Vector => "cosine",
            SpaceKind::Bitset => "jaccard",
        };
        Ok(j_obj(vec![
            ("query_version", j_str(&sp.versions()[qid].label)),
            ("metric", j_str(metric)),
            ("query_ms", Json::Float(query_ms)),
            (
                "hits",
                Json::Arr(
                    hits.into_iter()
                        .map(|(i, s)| {
                            j_obj(vec![
                                ("id", Json::Int(i as i64)),
                                ("label", j_str(&sp.versions()[i].label)),
                                ("score", Json::Float(s)),
                                ("note", j_str(&sp.versions()[i].note)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ]))
    }

    fn tool_space_compare(&mut self, args: &Json) -> Result<Json, String> {
        let va = args
            .get("version_a")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `version_a`".to_string())?;
        let vb = args
            .get("version_b")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `version_b`".to_string())?;
        let top_diffs = args.get("top_diffs").and_then(|v| v.as_usize()).unwrap_or(8).clamp(0, 50);

        let sp = self.get_or_load_space(args)?;
        let ia = sp
            .resolve_version(va)
            .ok_or_else(|| format!("unknown version `{va}`"))?;
        let ib = sp
            .resolve_version(vb)
            .ok_or_else(|| format!("unknown version `{vb}`"))?;

        let t0 = Instant::now();
        let (lca, hops_a, hops_b) = sp.find_lca(ia, ib).unwrap_or((0, 0, 0));
        let diffs = if top_diffs > 0 {
            sp.top_diff_dims(ia, ib, top_diffs)
        } else {
            Vec::new()
        };

        let mut fields = vec![
            ("version_a", j_str(&sp.versions()[ia].label)),
            ("version_b", j_str(&sp.versions()[ib].label)),
            ("lca", j_str(&sp.versions()[lca].label)),
            ("lineage_hops", Json::Int((hops_a + hops_b) as i64)),
        ];
        match sp.payload() {
            SpacePayload::Vector(v) => {
                fields.push(("cosine", Json::Float(v[ia].cosine(&v[ib]))));
                fields.push(("l2", Json::Float(v[ia].distance_squared(&v[ib]).sqrt())));
                fields.push(("dot", Json::Float(v[ia].dot(&v[ib]))));
            }
            SpacePayload::Bitset(v) => {
                fields.push(("jaccard", Json::Float(v[ia].jaccard(&v[ib]))));
                fields.push(("hamming", Json::Int(v[ia].hamming_distance(&v[ib]) as i64)));
                fields.push(("intersection", Json::Int(v[ia].intersection_count(&v[ib]) as i64)));
            }
        }
        let query_us = t0.elapsed().as_secs_f64() * 1e6;
        fields.push(("query_us", Json::Float(query_us)));
        fields.push((
            "top_diffs",
            Json::Arr(
                diffs
                    .into_iter()
                    .map(|(dim_id, a_val, b_val, _)| {
                        j_obj(vec![
                            ("dim", j_str(sp.dim_name(dim_id))),
                            ("a", Json::Float(a_val as f64)),
                            ("b", Json::Float(b_val as f64)),
                            ("delta", Json::Float((b_val - a_val) as f64)),
                        ])
                    })
                    .collect(),
            ),
        ));
        Ok(j_obj(fields))
    }

    fn tool_space_anomaly(&mut self, args: &Json) -> Result<Json, String> {
        let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("parent");
        let top_k = args.get("top_k").and_then(|v| v.as_usize()).unwrap_or(8).clamp(1, 50);
        let sp = self.get_or_load_space(args)?;
        let n = sp.len();
        let t0 = Instant::now();

        if mode == "centroid" {
            let all_idx: Vec<usize> = (0..n).collect();
            let cent = sp.exact_centroid_subset(&all_idx);
            let mut scored: Vec<(usize, f64)> = (0..n)
                .map(|i| {
                    let d2: f64 = match sp.payload() {
                        SpacePayload::Vector(vs) => {
                            let mut s = 0.0f64;
                            for (j, &c) in cent.iter().enumerate() {
                                let d = vs[i].get(j) as f64 - c as f64;
                                s += d * d;
                            }
                            s
                        }
                        SpacePayload::Bitset(bs) => {
                            let mut s = 0.0f64;
                            for (j, &c) in cent.iter().enumerate() {
                                let v = if bs[i].get(j) { 1.0 } else { 0.0 };
                                let d = v - c as f64;
                                s += d * d;
                            }
                            s
                        }
                    };
                    (i, d2.sqrt())
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let query_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(j_obj(vec![
                ("mode", j_str("centroid")),
                ("query_ms", Json::Float(query_ms)),
                (
                    "anomalies",
                    Json::Arr(
                        scored
                            .into_iter()
                            .take(top_k)
                            .map(|(i, dist)| {
                                j_obj(vec![
                                    ("id", Json::Int(i as i64)),
                                    ("label", j_str(&sp.versions()[i].label)),
                                    ("dist_to_mean", Json::Float(dist)),
                                    ("note", j_str(&sp.versions()[i].note)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]));
        }

        // Default: parent z-score shock detection
        let mut steps: Vec<(usize, usize, f64)> = Vec::new();
        for i in 1..n {
            if let Some(p) = sp.versions()[i].parent {
                let d = match sp.payload() {
                    SpacePayload::Vector(v) => v[p].distance_squared(&v[i]).sqrt(),
                    SpacePayload::Bitset(v) => v[p].hamming_distance(&v[i]) as f64,
                };
                steps.push((i, p, d));
            }
        }
        let m = steps.len().max(1) as f64;
        let mean = steps.iter().map(|s| s.2).sum::<f64>() / m;
        let var = steps.iter().map(|s| (s.2 - mean).powi(2)).sum::<f64>() / m;
        let std = var.sqrt().max(1e-9);
        steps.sort_by(|a, b| b.2.total_cmp(&a.2));
        let query_ms = t0.elapsed().as_secs_f64() * 1e3;

        Ok(j_obj(vec![
            ("mode", j_str("parent")),
            ("mean_step_dist", Json::Float(mean)),
            ("std_step_dist", Json::Float(std)),
            ("query_ms", Json::Float(query_ms)),
            (
                "anomalies",
                Json::Arr(
                    steps
                        .into_iter()
                        .take(top_k)
                        .map(|(i, p, d)| {
                            let top_dim = sp
                                .top_diff_dims(p, i, 1)
                                .into_iter()
                                .next()
                                .map(|(did, a, b, _)| {
                                    format!("{} ({:.2}->{:.2})", sp.dim_name(did), a, b)
                                })
                                .unwrap_or_default();
                            j_obj(vec![
                                ("id", Json::Int(i as i64)),
                                ("label", j_str(&sp.versions()[i].label)),
                                ("parent", j_str(&sp.versions()[p].label)),
                                ("step_dist", Json::Float(d)),
                                ("z_score", Json::Float((d - mean) / std)),
                                ("top_outlier_dim", j_str(top_dim)),
                                ("note", j_str(&sp.versions()[i].note)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ]))
    }
}

fn related_to_json(r: crate::repo_index::RelatedCommit) -> Json {
    j_obj(vec![
        ("commit", j_str(r.short_hash)),
        ("date", j_str(r.date)),
        ("author", j_str(r.author)),
        ("subject", j_str(r.subject)),
        ("is_merge", Json::Bool(r.is_merge)),
        ("is_bugfix", Json::Bool(r.is_bugfix)),
        ("shared_files", Json::Int(r.shared_files as i64)),
        ("total_files", Json::Int(r.total_files as i64)),
        ("idf_jaccard", Json::Float(r.idf_jaccard)),
    ])
}

fn drift_to_json(d: crate::repo_index::StructuralDrift) -> Json {
    j_obj(vec![
        ("parent", j_str(d.parent_hash)),
        ("commit", j_str(d.child_hash)),
        ("date", j_str(d.date)),
        ("subject", j_str(d.subject)),
        ("tree_hamming", Json::Int(d.tree_hamming as i64)),
        ("tree_jaccard", Json::Float(d.tree_jaccard)),
        ("files_touched", Json::Int(d.files_touched as i64)),
    ])
}

fn rpc_result(id: Json, result: Json) -> Json {
    j_obj(vec![("jsonrpc", j_str("2.0")), ("id", id), ("result", result)])
}

fn rpc_error(id: Json, code: i64, message: &str) -> Json {
    j_obj(vec![
        ("jsonrpc", j_str("2.0")),
        ("id", id),
        (
            "error",
            j_obj(vec![("code", Json::Int(code)), ("message", j_str(message))]),
        ),
    ])
}

fn tool_def(name: &str, description: &str, props: Vec<(&str, Json)>, required: Vec<&str>) -> Json {
    let mut schema = vec![
        ("type", j_str("object")),
        ("properties", j_obj(props)),
    ];
    if !required.is_empty() {
        schema.push((
            "required",
            Json::Arr(required.into_iter().map(j_str).collect()),
        ));
    }
    j_obj(vec![
        ("name", j_str(name)),
        ("description", j_str(description)),
        ("inputSchema", j_obj(schema)),
    ])
}

fn prop_str(desc: &str) -> Json {
    j_obj(vec![("type", j_str("string")), ("description", j_str(desc))])
}

fn prop_int(desc: &str) -> Json {
    j_obj(vec![("type", j_str("integer")), ("description", j_str(desc))])
}

fn prop_bool(desc: &str) -> Json {
    j_obj(vec![("type", j_str("boolean")), ("description", j_str(desc))])
}

fn prop_str_arr(desc: &str) -> Json {
    j_obj(vec![
        ("type", j_str("array")),
        ("items", j_obj(vec![("type", j_str("string"))])),
        ("description", j_str(desc)),
    ])
}

fn tools_schema() -> Json {
    Json::Arr(vec![
        tool_def(
            "dnads_repo_stats",
            "Return overview statistics of the indexed Git repository (commit window, file count, HEAD, tree Jaccard/Hamming span).",
            vec![
                ("repo_path", prop_str("Optional repository path (defaults to server --repo or `.`).")),
                ("max_commits", prop_int("Optional max --first-parent commits if loading a new repo.")),
            ],
            vec![],
        ),
        tool_def(
            "dnads_repo_context",
            "Get pre-edit historical intelligence for one or more files (or current `git diff HEAD` if omitted): per-file volatility & bugfix rate, co-changed coupled files, IDF-weighted relevant past bugfixes & commits, and structural shock transitions.",
            vec![
                ("files", prop_str_arr("Repository-relative file paths about to be edited or reviewed. Omit to analyze current working-tree diff.")),
                ("file", prop_str("Single file path shorthand (alternative to `files`).")),
                ("top_k", prop_int("Maximum results per section (default 8).")),
                ("no_merges", prop_bool("Exclude merge commits from co-change and related commits (default true).")),
                ("max_commit_files", prop_int("Exclude commits touching more than this many files from co-change coupling (default 40).")),
                ("repo_path", prop_str("Optional repository path override.")),
            ],
            vec![],
        ),
        tool_def(
            "dnads_repo_compare",
            "Exact pairwise comparison between two commits (`rev_a`, `rev_b`): file-set Jaccard/Hamming, sample added/removed files, and cumulative churn cosine/L2.",
            vec![
                ("rev_a", prop_str("First commit ref, hash, index, or `0`.")),
                ("rev_b", prop_str("Second commit ref, hash, index, or `HEAD`/`latest`.")),
                ("max_diff_files", prop_int("Max sample added/removed file paths to include (default 15).")),
                ("repo_path", prop_str("Optional repository path override.")),
            ],
            vec!["rev_a", "rev_b"],
        ),
        tool_def(
            "dnads_repo_drift",
            "List the top-K largest structural tree transitions (parent -> child) across the indexed Git history.",
            vec![
                ("top_k", prop_int("Number of transitions to return (default 10).")),
                ("repo_path", prop_str("Optional repository path override.")),
            ],
            vec![],
        ),
        tool_def(
            "dnads_repo_verify_tree",
            "Verify 100% file-set parity between DNADS BitDeltaSet and `git ls-tree -r --name-only` at a commit (default HEAD) or across `sample_count` historical revisions including merge commits.",
            vec![
                ("rev", prop_str("Optional single commit hash/ref/index to audit (default HEAD, used when sample_count <= 1).")),
                ("sample_count", prop_int("If > 1, audit this many revisions across history (HEAD, oldest, merge commits, and regular commits).")),
                ("include_merges", prop_bool("Include merge commits in multi-revision sample audit (default true).")),
                ("repo_path", prop_str("Optional repository path override.")),
            ],
            vec![],
        ),
        tool_def(
            "dnads_space_stats",
            "Return metadata, topology, and version summary for a universal `.dnad` space file.",
            vec![("space_path", prop_str("Path to `.dnad` file (optional if server launched with --space)."))],
            vec![],
        ),
        tool_def(
            "dnads_space_search",
            "Run exact 1-vs-N Top-K similarity search (Cosine for Vector, Jaccard for Bitset) over a `.dnad` space.",
            vec![
                ("space_path", prop_str("Path to `.dnad` file (optional if server launched with --space).")),
                ("version", prop_str("Query version label, numeric ID, or `latest` (default `latest`).")),
                ("top_k", prop_int("Number of top matches to return (default 5).")),
                ("threads", prop_int("Worker threads (default 4).")),
            ],
            vec![],
        ),
        tool_def(
            "dnads_space_compare",
            "Exact pairwise comparison, LCA lineage hops, and top changed dimensions between two versions in a `.dnad` space.",
            vec![
                ("space_path", prop_str("Path to `.dnad` file (optional if server launched with --space).")),
                ("version_a", prop_str("First version label or ID.")),
                ("version_b", prop_str("Second version label or ID.")),
                ("top_diffs", prop_int("Number of largest dimension changes to include (default 8).")),
            ],
            vec!["version_a", "version_b"],
        ),
        tool_def(
            "dnads_space_anomaly",
            "Detect anomalous versions in a `.dnad` space (`parent` z-score shock detection or `centroid` distance outliers).",
            vec![
                ("space_path", prop_str("Path to `.dnad` file (optional if server launched with --space).")),
                ("mode", prop_str("`parent` (default) or `centroid`.")),
                ("top_k", prop_int("Number of anomalies to return (default 8).")),
            ],
            vec![],
        ),
    ])
}
