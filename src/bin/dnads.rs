//! `dnads`: Universal Persistent Delta-Algebra CLI Engine (v1.2)
//!
//! Domain-agnostic command-line tool for creating, importing, mutating, and querying
//! persistent high-dimensional Vector (`AdaptiveV2`) and Bitset (`BitDeltaSet`) spaces
//! stored in compact DAG-deduplicated `.dnad` files.
//!
//! Usage:
//! ```text
//! Ingestion & Creation:
//!   dnads init       <space.dnad> --kind vector|bitset --dim N [--cols a,b,c] [--fill V] [--label v0]
//!   dnads import csv   <file.csv>   --out <space.dnad> [--kind vector|bitset] [--label-col COL] [--parent-col COL] [--note-col COL] [--delimiter ,]
//!   dnads import jsonl <file.jsonl> --out <space.dnad> [--kind vector|bitset] [--dim N]
//!   dnads import git   <repo>       --out <space.dnad> [--kind vector|bitset] [--max N]
//!
//! Inspect & Mutate:
//!   dnads stats      <space.dnad>
//!   dnads list       <space.dnad> [--limit N] [--tail N] [--tree]
//!   dnads inspect    <space.dnad> <ver> [--cols a,b | --top N | --nonzero]
//!   dnads fork       <space.dnad> <parent> --label <name> [--note "..."] [--set k=v ...] [--flip k ...]
//!   dnads export     <space.dnad> <ver> --out <file.csv>
//!
//! Compare, Lineage & Trajectory:
//!   dnads compare    <space.dnad> <vA> <vB> [--top-diffs K]
//!   dnads lineage    <space.dnad> <vA> [vB]
//!   dnads trajectory <space.dnad> <ver>
//!
//! Collection-Scale Exact Analytics:
//!   dnads drift      <space.dnad> [--top K]
//!   dnads search     <space.dnad> (<ver> | --query k=v,...) [--top K] [--threads T]
//!   dnads centroid   <space.dnad> [--range a..b] [--top K] [--save-as <label>]
//!   dnads anomaly    <space.dnad> [--top K] [--mode centroid|parent]
//!   dnads gram       <space.dnad> [--last M | --versions a,b,c] [--metric cosine|dot|l2|jaccard] [--out matrix.csv]
//! ```

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Command, exit};
use std::time::Instant;

use dnads::mcp::{McpConfig, McpServer};
use dnads::space::{DnadsSpace, SpaceKind, SpacePayload};
use dnads::AlgebraVec;

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    exit(1);
}

fn load_space(path: &str) -> DnadsSpace {
    DnadsSpace::load_from_path(path).unwrap_or_else(|e| die(&format!("failed to load `{path}`: {e}")))
}

fn resolve_v(space: &DnadsSpace, spec: &str) -> usize {
    space
        .resolve_version(spec)
        .unwrap_or_else(|| die(&format!("unknown version `{spec}` (space has {} versions)", space.len())))
}

fn parse_bool_str(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() || t == "0" || t.eq_ignore_ascii_case("false") {
        return false;
    }
    if t == "1" || t.eq_ignore_ascii_case("true") {
        return true;
    }
    t.parse::<f64>().map_or(true, |v| v != 0.0)
}

fn parse_kind(s: &str) -> SpaceKind {
    match s.to_ascii_lowercase().as_str() {
        "vector" | "vec" | "f32" => SpaceKind::Vector,
        "bitset" | "bit" | "bits" | "set" => SpaceKind::Bitset,
        other => die(&format!("unknown --kind `{other}` (use `vector` or `bitset`)")),
    }
}

// =================================================================================================
// Minimal Zero-Dependency JSON Value Parser (for `dnads import jsonl`)
// =================================================================================================

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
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
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' && self.i < self.b.len() {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            } else {
                out.push(c as char);
            }
        }
        Err("unterminated string".into())
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'"') => Ok(JsonVal::Str(self.parse_str()?)),
            Some(b'{') => {
                self.i += 1;
                let mut pairs = Vec::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(JsonVal::Obj(pairs));
                }
                loop {
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err("expected ':'".into());
                    }
                    self.i += 1;
                    let v = self.parse_val()?;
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
                Ok(JsonVal::Obj(pairs))
            }
            Some(b'[') => {
                self.i += 1;
                let mut arr = Vec::new();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                loop {
                    arr.push(self.parse_val()?);
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or ']'".into()),
                    }
                }
                Ok(JsonVal::Arr(arr))
            }
            Some(b't') => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err("bad literal".into())
                }
            }
            Some(b'f') => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("bad literal".into())
                }
            }
            Some(b'n') => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("bad literal".into())
                }
            }
            Some(_) => {
                let start = self.i;
                while self.i < self.b.len()
                    && (self.b[self.i].is_ascii_digit()
                        || matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad utf8")?;
                let n = s.parse::<f64>().map_err(|_| format!("bad number `{s}`"))?;
                Ok(JsonVal::Num(n))
            }
            None => Err("unexpected EOF".into()),
        }
    }
}

fn obj_get<'a>(pairs: &'a [(String, JsonVal)], key: &str) -> Option<&'a JsonVal> {
    pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

// =================================================================================================
// Subcommands: Init & Import (CSV, JSONL, Git)
// =================================================================================================

fn cmd_init(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads init <space.dnad> --kind vector|bitset --dim N [--cols a,b,c] [--fill V] [--label v0]");
    }
    let out_path = &args[0];
    let mut kind = SpaceKind::Vector;
    let mut dim: Option<usize> = None;
    let mut cols: Vec<String> = Vec::new();
    let mut fill: f32 = 0.0;
    let mut label = "v0".to_string();
    let mut note = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--kind" => { i += 1; kind = parse_kind(args.get(i).unwrap_or_else(|| die("missing --kind"))); }
            "--dim" => { i += 1; dim = Some(args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| die("bad --dim"))); }
            "--cols" => {
                i += 1;
                cols = args.get(i).unwrap_or_else(|| die("missing --cols")).split(',').map(|s| s.trim().to_string()).collect();
            }
            "--fill" => { i += 1; fill = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| die("bad --fill")); }
            "--label" => { i += 1; label = args.get(i).unwrap_or_else(|| die("missing --label")).clone(); }
            "--note" => { i += 1; note = args.get(i).unwrap_or_else(|| die("missing --note")).clone(); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let dim_val = dim.unwrap_or(cols.len());
    if dim_val == 0 {
        die("specify --dim N or --cols a,b,c");
    }

    let space = match kind {
        SpaceKind::Vector => {
            let base = vec![fill; dim_val];
            DnadsSpace::new_vector(&base, cols, label, note)
        }
        SpaceKind::Bitset => {
            let fill_word = if fill != 0.0 { u64::MAX } else { 0u64 };
            let words = vec![fill_word; dim_val.div_ceil(64)];
            DnadsSpace::new_bitset(dim_val, &words, cols, label, note)
        }
    };
    let bytes = space.save_to_path(out_path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
    println!(
        "Initialized {:?} space `{out_path}` (dim={}, versions=1, size={:.2} KiB)",
        kind,
        dim_val,
        bytes as f64 / 1024.0
    );
}

fn cmd_import_csv(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads import csv <file.csv> --out <space.dnad> [--kind vector|bitset] [--label-col COL] [--parent-col COL] [--note-col COL] [--delimiter ,]");
    }
    let csv_path = &args[0];
    let mut out_path = String::new();
    let mut kind = SpaceKind::Vector;
    let mut label_col_spec: Option<String> = None;
    let mut parent_col_spec: Option<String> = None;
    let mut note_col_spec: Option<String> = None;
    let mut delim = ',';

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { i += 1; out_path = args.get(i).unwrap_or_else(|| die("missing --out")).clone(); }
            "--kind" => { i += 1; kind = parse_kind(args.get(i).unwrap_or_else(|| die("missing --kind"))); }
            "--label-col" => { i += 1; label_col_spec = Some(args.get(i).unwrap_or_else(|| die("missing --label-col")).clone()); }
            "--parent-col" => { i += 1; parent_col_spec = Some(args.get(i).unwrap_or_else(|| die("missing --parent-col")).clone()); }
            "--note-col" => { i += 1; note_col_spec = Some(args.get(i).unwrap_or_else(|| die("missing --note-col")).clone()); }
            "--delimiter" => { i += 1; delim = args.get(i).and_then(|s| s.chars().next()).unwrap_or(','); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }
    if out_path.is_empty() {
        die("missing --out <space.dnad>");
    }

    let t0 = Instant::now();
    let f = File::open(csv_path).unwrap_or_else(|e| die(&format!("open `{csv_path}`: {e}")));
    let mut raw_lines = BufReader::new(f).lines();
    let header_line = raw_lines.next().unwrap_or_else(|| die("empty CSV")).unwrap();
    let headers: Vec<String> = header_line.split(delim).map(|s| s.trim().to_string()).collect();

    // Buffer non-empty data rows so we can inspect row 0 for automatic label/parent/note detection.
    let data_lines: Vec<String> = raw_lines
        .map(|r| r.unwrap())
        .filter(|l| !l.trim().is_empty())
        .collect();
    if data_lines.is_empty() {
        die("CSV contained no data rows");
    }
    let first_fields: Vec<&str> = data_lines[0].split(delim).map(|s| s.trim()).collect();

    let find_col = |spec: &Option<String>| -> Option<usize> {
        let s = spec.as_ref()?;
        if let Some(pos) = headers.iter().position(|h| h == s) {
            return Some(pos);
        }
        s.parse::<usize>().ok().filter(|&idx| idx < headers.len())
    };
    let mut label_col = find_col(&label_col_spec);
    let mut parent_col = find_col(&parent_col_spec);
    let mut note_col = find_col(&note_col_spec);

    // Smart auto-detection of non-numeric metadata columns when flags are omitted!
    let mut auto_msgs: Vec<String> = Vec::new();
    let is_non_numeric = |c: usize| -> bool {
        first_fields
            .get(c)
            .is_some_and(|s| !s.is_empty() && s.parse::<f32>().is_err())
    };
    if parent_col.is_none()
        && let Some(p) = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case("parent") || h.eq_ignore_ascii_case("parent_id"))
        && Some(p) != label_col
        && Some(p) != note_col
    {
        parent_col = Some(p);
        auto_msgs.push(format!("parent={}", headers[p]));
    }
    if label_col.is_none() {
        if let Some(c) = (0..headers.len()).find(|&c| {
            Some(c) != parent_col
                && Some(c) != note_col
                && is_non_numeric(c)
                && (kind == SpaceKind::Vector
                    || matches!(
                        headers[c].to_ascii_lowercase().as_str(),
                        "label" | "id" | "date" | "time" | "timestamp" | "day" | "version" | "name"
                    ))
        }) {
            label_col = Some(c);
            auto_msgs.push(format!("label={}", headers[c]));
        }
    }
    if note_col.is_none() {
        if let Some(c) = (0..headers.len()).find(|&c| {
            Some(c) != label_col
                && Some(c) != parent_col
                && is_non_numeric(c)
                && (kind == SpaceKind::Vector
                    || matches!(
                        headers[c].to_ascii_lowercase().as_str(),
                        "note" | "notes" | "desc" | "description" | "comment" | "status" | "event"
                    ))
        }) {
            note_col = Some(c);
            auto_msgs.push(format!("note={}", headers[c]));
        }
    }
    if !auto_msgs.is_empty() {
        println!("Auto-detected CSV metadata columns: {}", auto_msgs.join(", "));
    }

    let data_cols: Vec<usize> = (0..headers.len())
        .filter(|&c| Some(c) != label_col && Some(c) != parent_col && Some(c) != note_col)
        .collect();
    if data_cols.is_empty() {
        die("CSV has no numeric/data columns left after metadata columns");
    }
    let dim_names: Vec<String> = data_cols.iter().map(|&c| headers[c].clone()).collect();
    let dim = dim_names.len();

    let mut space_opt: Option<DnadsSpace> = None;
    for (row_num, line) in data_lines.iter().enumerate() {
        let fields: Vec<&str> = line.split(delim).map(|s| s.trim()).collect();
        let label = label_col
            .and_then(|c| fields.get(c))
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("v{row_num}"));
        let note = note_col
            .and_then(|c| fields.get(c))
            .map(|s| s.to_string())
            .unwrap_or_default();

        if space_opt.is_none() {
            match kind {
                SpaceKind::Vector => {
                    let base: Vec<f32> = data_cols
                        .iter()
                        .map(|&c| fields.get(c).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0))
                        .collect();
                    space_opt = Some(DnadsSpace::new_vector(&base, dim_names.clone(), label, note));
                }
                SpaceKind::Bitset => {
                    let mut words = vec![0u64; dim.div_ceil(64)];
                    for (d_idx, &c) in data_cols.iter().enumerate() {
                        if fields.get(c).is_some_and(|s| parse_bool_str(s)) {
                            words[d_idx >> 6] |= 1u64 << (d_idx & 63);
                        }
                    }
                    space_opt = Some(DnadsSpace::new_bitset(dim, &words, dim_names.clone(), label, note));
                }
            }
        } else {
            let sp = space_opt.as_mut().unwrap();
            let parent = parent_col
                .and_then(|c| fields.get(c))
                .filter(|s| !s.is_empty())
                .and_then(|ps| sp.resolve_version(ps))
                .unwrap_or(sp.len() - 1);
            match kind {
                SpaceKind::Vector => {
                    let mut edits = Vec::new();
                    if let SpacePayload::Vector(ref vec) = *sp.payload() {
                        for (d_idx, &c) in data_cols.iter().enumerate() {
                            let val = fields.get(c).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
                            if vec[parent].get(d_idx) != val {
                                edits.push((d_idx, val));
                            }
                        }
                    }
                    let u_label = sp.make_unique_label(&label);
                    sp.fork_vector(parent, u_label, note, &edits)
                        .unwrap_or_else(|e| die(&format!("CSV row {}: {e}", row_num + 1)));
                }
                SpaceKind::Bitset => {
                    let mut sets = Vec::new();
                    if let SpacePayload::Bitset(ref vec) = *sp.payload() {
                        for (d_idx, &c) in data_cols.iter().enumerate() {
                            let val = fields.get(c).is_some_and(|s| parse_bool_str(s));
                            if vec[parent].get(d_idx) != val {
                                sets.push((d_idx, val));
                            }
                        }
                    }
                    let u_label = sp.make_unique_label(&label);
                    sp.fork_bitset(parent, u_label, note, &sets, &[])
                        .unwrap_or_else(|e| die(&format!("CSV row {}: {e}", row_num + 1)));
                }
            }
        }
    }

    let sp = space_opt.unwrap_or_else(|| die("CSV contained no data rows"));
    let bytes = sp.save_to_path(&out_path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let raw_bytes = match kind {
        SpaceKind::Vector => (sp.len() as u64) * (dim as u64) * 4,
        SpaceKind::Bitset => (sp.len() as u64) * (dim.div_ceil(8) as u64),
    };
    println!(
        "Imported CSV `{csv_path}` -> `{out_path}` ({:?}, {} versions x {} dims) in {:.1} ms | {:.2} KiB ({:.1}x vs raw)",
        kind,
        sp.len(),
        dim,
        dt_ms,
        bytes as f64 / 1024.0,
        raw_bytes as f64 / bytes.max(1) as f64
    );
}

fn cmd_import_jsonl(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads import jsonl <file.jsonl> --out <space.dnad> [--kind vector|bitset] [--dim N]");
    }
    let in_path = &args[0];
    let mut out_path = String::new();
    let mut kind = SpaceKind::Vector;
    let mut dim_override: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { i += 1; out_path = args.get(i).unwrap_or_else(|| die("missing --out")).clone(); }
            "--kind" => { i += 1; kind = parse_kind(args.get(i).unwrap_or_else(|| die("missing --kind"))); }
            "--dim" => { i += 1; dim_override = Some(args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| die("bad --dim"))); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }
    if out_path.is_empty() {
        die("missing --out <space.dnad>");
    }

    let t0 = Instant::now();
    let f = File::open(in_path).unwrap_or_else(|e| die(&format!("open `{in_path}`: {e}")));
    let mut space_opt: Option<DnadsSpace> = None;
    let mut row_num = 0usize;

    for (line_no, line_res) in BufReader::new(f).lines().enumerate() {
        let line = line_res.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let val = JsonParser::new(&line)
            .parse_val()
            .unwrap_or_else(|e| die(&format!("JSONL line {}: {e}", line_no + 1)));
        let JsonVal::Obj(pairs) = val else {
            die(&format!("JSONL line {}: expected JSON object", line_no + 1));
        };

        let label = match obj_get(&pairs, "label") {
            Some(JsonVal::Str(s)) => s.clone(),
            _ => format!("v{row_num}"),
        };
        let note = match obj_get(&pairs, "note") {
            Some(JsonVal::Str(s)) => s.clone(),
            _ => String::new(),
        };

        if space_opt.is_none() {
            let dim_names: Vec<String> = match obj_get(&pairs, "dim_names") {
                Some(JsonVal::Arr(arr)) => arr
                    .iter()
                    .filter_map(|x| match x {
                        JsonVal::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let base_arr: Option<&Vec<JsonVal>> = match obj_get(&pairs, "base") {
                Some(JsonVal::Arr(arr)) => Some(arr),
                _ => None,
            };
            let dim = dim_override
                .or_else(|| match obj_get(&pairs, "dim") {
                    Some(JsonVal::Num(n)) => Some(*n as usize),
                    _ => None,
                })
                .or_else(|| base_arr.map(|a| a.len()))
                .or_else(|| (!dim_names.is_empty()).then_some(dim_names.len()))
                .unwrap_or_else(|| die("first JSONL record must specify `dim`, `base`, or `--dim N`"));

            let mut sp = match kind {
                SpaceKind::Vector => {
                    let mut base = vec![0.0f32; dim];
                    if let Some(arr) = base_arr {
                        for (idx, v) in arr.iter().take(dim).enumerate() {
                            if let JsonVal::Num(n) = v {
                                base[idx] = *n as f32;
                            }
                        }
                    }
                    DnadsSpace::new_vector(&base, dim_names, label, note)
                }
                SpaceKind::Bitset => {
                    let mut words = vec![0u64; dim.div_ceil(64)];
                    if let Some(arr) = base_arr {
                        for (idx, v) in arr.iter().take(dim).enumerate() {
                            let bit = match v {
                                JsonVal::Bool(b) => *b,
                                JsonVal::Num(n) => *n != 0.0,
                                _ => false,
                            };
                            if bit {
                                words[idx >> 6] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                    DnadsSpace::new_bitset(dim, &words, dim_names, label, note)
                }
            };
            // Also apply any `edits` present on the first record!
            if let Some(JsonVal::Obj(ep)) = obj_get(&pairs, "edits") {
                match sp.kind() {
                    SpaceKind::Vector => {
                        let resolved: Vec<(usize, f32)> = ep
                            .iter()
                            .filter_map(|(k, v)| match (sp.resolve_dim(k), v) {
                                (Some(idx), JsonVal::Num(n)) => Some((idx, *n as f32)),
                                _ => None,
                            })
                            .collect();
                        sp.apply_root_vector_edits(&resolved)
                            .unwrap_or_else(|e| die(&format!("JSONL line {}: {e}", line_no + 1)));
                    }
                    SpaceKind::Bitset => {
                        let resolved: Vec<(usize, bool)> = ep
                            .iter()
                            .filter_map(|(k, v)| {
                                let idx = sp.resolve_dim(k)?;
                                let b = match v {
                                    JsonVal::Bool(b) => *b,
                                    JsonVal::Num(n) => *n != 0.0,
                                    _ => false,
                                };
                                Some((idx, b))
                            })
                            .collect();
                        sp.apply_root_bitset_edits(&resolved)
                            .unwrap_or_else(|e| die(&format!("JSONL line {}: {e}", line_no + 1)));
                    }
                }
            }
            space_opt = Some(sp);
        } else {
            let sp = space_opt.as_mut().unwrap();
            let parent = match obj_get(&pairs, "parent") {
                Some(JsonVal::Str(s)) => sp.resolve_version(s).unwrap_or(sp.len() - 1),
                Some(JsonVal::Num(n)) => (*n as usize).min(sp.len() - 1),
                _ => sp.len() - 1,
            };
            match kind {
                SpaceKind::Vector => {
                    let mut edits = Vec::new();
                    match obj_get(&pairs, "edits") {
                        Some(JsonVal::Obj(ep)) => {
                            for (k, v) in ep {
                                if let (Some(idx), JsonVal::Num(n)) = (sp.resolve_dim(k), v) {
                                    edits.push((idx, *n as f32));
                                }
                            }
                        }
                        Some(JsonVal::Arr(arr)) => {
                            for item in arr {
                                if let JsonVal::Arr(pair) = item
                                    && pair.len() >= 2
                                    && let (JsonVal::Num(i_f), JsonVal::Num(v_f)) = (&pair[0], &pair[1])
                                {
                                    edits.push((*i_f as usize, *v_f as f32));
                                }
                            }
                        }
                        _ => {}
                    }
                    let u_label = sp.make_unique_label(&label);
                    sp.fork_vector(parent, u_label, note, &edits)
                        .unwrap_or_else(|e| die(&format!("JSONL line {}: {e}", line_no + 1)));
                }
                SpaceKind::Bitset => {
                    let mut sets = Vec::new();
                    let mut flips = Vec::new();
                    if let Some(JsonVal::Obj(ep)) = obj_get(&pairs, "edits") {
                        for (k, v) in ep {
                            if let Some(idx) = sp.resolve_dim(k) {
                                let b = match v {
                                    JsonVal::Bool(b) => *b,
                                    JsonVal::Num(n) => *n != 0.0,
                                    _ => false,
                                };
                                sets.push((idx, b));
                            }
                        }
                    }
                    if let Some(JsonVal::Arr(fl)) = obj_get(&pairs, "flips") {
                        for item in fl {
                            if let JsonVal::Num(n) = item {
                                flips.push(*n as usize);
                            } else if let JsonVal::Str(s) = item
                                && let Some(idx) = sp.resolve_dim(s)
                            {
                                flips.push(idx);
                            }
                        }
                    }
                    let u_label = sp.make_unique_label(&label);
                    sp.fork_bitset(parent, u_label, note, &sets, &flips)
                        .unwrap_or_else(|e| die(&format!("JSONL line {}: {e}", line_no + 1)));
                }
            }
        }
        row_num += 1;
    }

    let sp = space_opt.unwrap_or_else(|| die("JSONL file contained no records"));
    let bytes = sp.save_to_path(&out_path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "Imported JSONL `{in_path}` -> `{out_path}` ({:?}, {} versions x {} dims) in {:.1} ms | {:.2} KiB",
        kind,
        sp.len(),
        sp.dim(),
        dt_ms,
        bytes as f64 / 1024.0
    );
}

fn run_git_cmd(repo: &str, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .unwrap_or_else(|e| die(&format!("failed to execute git: {e}")));
    if !out.status.success() {
        die(&format!("git failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn cmd_import_git(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads import git <repo> --out <space.dnad> [--kind vector|bitset] [--max N]");
    }
    let repo = &args[0];
    let mut out_path = String::new();
    let mut kind = SpaceKind::Vector;
    let mut max_commits = 1000usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { i += 1; out_path = args.get(i).unwrap_or_else(|| die("missing --out")).clone(); }
            "--kind" => { i += 1; kind = parse_kind(args.get(i).unwrap_or_else(|| die("missing --kind"))); }
            "--max" => { i += 1; max_commits = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1000); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }
    if out_path.is_empty() {
        die("missing --out <space.dnad>");
    }

    let t0 = Instant::now();
    let limit = max_commits.to_string();
    let log_meta = run_git_cmd(repo, &["log", "--first-parent", "-n", &limit, "--format=%H\t%as\t%s"]);
    let mut commits: Vec<(String, String, String)> = log_meta
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut p = l.splitn(3, '\t');
            (
                p.next().unwrap_or("").to_string(),
                p.next().unwrap_or("").to_string(),
                p.next().unwrap_or("").to_string(),
            )
        })
        .collect();
    if commits.is_empty() {
        die("no commits found in repository");
    }
    commits.reverse();

    let mut hash_to_idx = HashMap::with_capacity(commits.len());
    for (idx, (h, _, _)) in commits.iter().enumerate() {
        hash_to_idx.insert(h.clone(), idx);
    }

    let mut path_to_id: HashMap<String, usize> = HashMap::new();
    let mut file_names: Vec<String> = Vec::new();
    let mut intern = |p: &str| -> usize {
        if let Some(&id) = path_to_id.get(p) {
            return id;
        }
        let id = file_names.len();
        path_to_id.insert(p.to_string(), id);
        file_names.push(p.to_string());
        id
    };

    let mut base_ids = Vec::new();
    let ls = run_git_cmd(repo, &["ls-tree", "-r", "--name-only", &commits[0].0]);
    for line in ls.lines() {
        if !line.is_empty() {
            base_ids.push(intern(line));
        }
    }

    #[derive(Default)]
    struct Step {
        added: Vec<usize>,
        modified: Vec<usize>,
        deleted: Vec<usize>,
    }
    let mut steps: Vec<Step> = (0..commits.len()).map(|_| Step::default()).collect();
    if commits.len() > 1 {
        let range = format!("{}..{}", commits[0].0, commits.last().unwrap().0);
        let raw = run_git_cmd(
            repo,
            &["log", "-m", "--first-parent", "--reverse", "--raw", "--no-renames", "--format=@@@%H", &range],
        );
        let mut cur: Option<usize> = None;
        for line in raw.lines() {
            if let Some(h) = line.strip_prefix("@@@") {
                cur = hash_to_idx.get(h.trim()).copied();
                continue;
            }
            if let Some(ci) = cur
                && line.starts_with(':')
                && let Some((left, path)) = line.split_once('\t')
            {
                let st = left.split_whitespace().last().unwrap_or("");
                let pid = intern(path);
                if st.starts_with('A') {
                    steps[ci].added.push(pid);
                } else if st.starts_with('D') {
                    steps[ci].deleted.push(pid);
                } else {
                    steps[ci].modified.push(pid);
                }
            }
        }
    }

    let dim = file_names.len().max(1);
    let label0: String = commits[0].0.chars().take(8).collect();
    let note0 = format!("[{}] {}", commits[0].1, commits[0].2);
    let mut sp = match kind {
        SpaceKind::Vector => {
            let mut base = vec![0.0f32; dim];
            for &id in &base_ids {
                base[id] = 1.0;
            }
            DnadsSpace::new_vector(&base, file_names, label0, note0)
        }
        SpaceKind::Bitset => {
            let mut words = vec![0u64; dim.div_ceil(64)];
            for &id in &base_ids {
                words[id >> 6] |= 1u64 << (id & 63);
            }
            DnadsSpace::new_bitset(dim, &words, file_names, label0, note0)
        }
    };

    for ci in 1..commits.len() {
        let lbl: String = commits[ci].0.chars().take(8).collect();
        let note = format!("[{}] {}", commits[ci].1, commits[ci].2);
        let st = &steps[ci];
        match kind {
            SpaceKind::Vector => {
                let mut edits = Vec::new();
                if let SpacePayload::Vector(ref vec) = *sp.payload() {
                    for &pid in &st.added {
                        if vec[ci - 1].get(pid) == 0.0 {
                            edits.push((pid, 1.0));
                        }
                    }
                    for &pid in &st.modified {
                        edits.push((pid, vec[ci - 1].get(pid) + 1.0));
                    }
                    for &pid in &st.deleted {
                        edits.push((pid, 0.0));
                    }
                }
                let u_lbl = sp.make_unique_label(&lbl);
                sp.fork_vector(ci - 1, u_lbl, note, &edits).unwrap();
            }
            SpaceKind::Bitset => {
                let mut sets = Vec::new();
                for &pid in &st.added { sets.push((pid, true)); }
                for &pid in &st.deleted { sets.push((pid, false)); }
                let u_lbl = sp.make_unique_label(&lbl);
                sp.fork_bitset(ci - 1, u_lbl, note, &sets, &[]).unwrap();
            }
        }
    }

    let bytes = sp.save_to_path(&out_path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let raw_bytes = match kind {
        SpaceKind::Vector => (sp.len() as u64) * (dim as u64) * 4,
        SpaceKind::Bitset => (sp.len() as u64) * (dim.div_ceil(8) as u64),
    };
    println!(
        "Imported Git `{repo}` -> `{out_path}` ({:?}, {} commits x {} files) in {:.1} ms | {:.2} KiB ({:.1}x vs raw)",
        kind,
        sp.len(),
        dim,
        dt_ms,
        bytes as f64 / 1024.0,
        raw_bytes as f64 / bytes.max(1) as f64
    );
}

// =================================================================================================
// Subcommands: Inspect, List, Fork, Export
// =================================================================================================

fn cmd_stats(path: &str) {
    let t0 = Instant::now();
    let sp = load_space(path);
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let file_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let n = sp.len();

    // Compute topology stats (tree depth, branching factor, leaves)
    let mut child_counts = vec![0usize; n];
    let mut depths = vec![0usize; n];
    for (i, vm) in sp.versions().iter().enumerate() {
        if let Some(p) = vm.parent {
            child_counts[p] += 1;
            depths[i] = depths[p] + 1;
        }
    }
    let max_depth = depths.iter().copied().max().unwrap_or(0);
    let leaves = child_counts.iter().filter(|&&c| c == 0).count();
    let branches = child_counts.iter().filter(|&&c| c > 1).count();
    let topo = if branches == 0 {
        "linear chain"
    } else {
        "branching tree"
    };

    let raw_bytes = match sp.kind() {
        SpaceKind::Vector => (n as u64) * (sp.dim() as u64) * 4,
        SpaceKind::Bitset => (n as u64) * (sp.dim().div_ceil(8) as u64),
    };
    let ratio = raw_bytes as f64 / file_bytes.max(1) as f64;
    let span_dist = if n > 1 { sp.pair_distance(0, n - 1) } else { 0.0 };
    let span_sim = if n > 1 { sp.pair_similarity(0, n - 1) } else { 1.0 };

    println!("DNADS Space Stats - {path}");
    println!("  Kind       : {:?} ({} dims, named={})", sp.kind(), sp.dim(), sp.dim_names().len());
    println!("  Versions   : {} ({} -> {})", n, sp.versions()[0].label, sp.versions()[n - 1].label);
    println!("  Topology   : {topo} (max depth={max_depth}, branch points={branches}, leaves={leaves})");
    println!("  Disk size  : {:.2} KiB ({:.1}x vs {:.2} MiB raw) | load {:.2} ms", file_bytes as f64 / 1024.0, ratio, raw_bytes as f64 / (1024.0 * 1024.0), load_ms);
    match sp.kind() {
        SpaceKind::Vector => println!("  Span 0->-1 : cosine = {:.6}, L2 = {:.4}", span_sim, span_dist),
        SpaceKind::Bitset => println!("  Span 0->-1 : Jaccard = {:.6}, Hamming = {:.0}", span_sim, span_dist),
    }
}

fn print_tree_rec(sp: &DnadsSpace, children: &[Vec<usize>], node: usize, prefix: &str, is_last: bool, printed: &mut usize, limit: usize) {
    if *printed >= limit {
        return;
    }
    *printed += 1;
    let vm = &sp.versions()[node];
    let branch = if node == 0 { "" } else if is_last { "`-- " } else { "|-- " };
    let note_s = if vm.note.is_empty() { String::new() } else { format!("  {}", vm.note.chars().take(48).collect::<String>()) };
    println!("{prefix}{branch}[{node}] {}{note_s}", vm.label);
    let next_prefix = if node == 0 {
        String::new()
    } else if is_last {
        format!("{prefix}    ")
    } else {
        format!("{prefix}|   ")
    };
    let ch = &children[node];
    for (i, &c) in ch.iter().enumerate() {
        print_tree_rec(sp, children, c, &next_prefix, i + 1 == ch.len(), printed, limit);
    }
}

fn cmd_list(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads list <space.dnad> [--limit N] [--tail N] [--tree]");
    }
    let sp = load_space(&args[0]);
    let mut limit = 40usize;
    let mut tail: Option<usize> = None;
    let mut tree = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--limit" => { i += 1; limit = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(40); }
            "--tail" => { i += 1; tail = args.get(i).and_then(|s| s.parse().ok()); }
            "--tree" => tree = true,
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    if tree {
        let mut children = vec![Vec::new(); sp.len()];
        for (idx, vm) in sp.versions().iter().enumerate() {
            if let Some(p) = vm.parent {
                children[p].push(idx);
            }
        }
        let mut printed = 0usize;
        print_tree_rec(&sp, &children, 0, "", true, &mut printed, limit);
        if sp.len() > printed {
            println!("... ({} more versions omitted; use --limit N)", sp.len() - printed);
        }
        return;
    }

    let start = if let Some(t) = tail {
        sp.len().saturating_sub(t)
    } else {
        0
    };
    let end = if tail.is_some() {
        sp.len()
    } else {
        sp.len().min(limit)
    };
    println!("{:<6} {:<16} {:<12} Note", "ID", "Label", "Parent");
    println!("{}", "-".repeat(76));
    for idx in start..end {
        let vm = &sp.versions()[idx];
        let par = vm.parent.map_or("-".to_string(), |p| sp.versions()[p].label.clone());
        println!("{:<6} {:<16} {:<12} {}", idx, vm.label.chars().take(16).collect::<String>(), par.chars().take(12).collect::<String>(), vm.note.chars().take(40).collect::<String>());
    }
    if end < sp.len() {
        println!("... ({} more versions; use --limit N or --tail N)", sp.len() - end);
    }
}

fn cmd_inspect(args: &[String]) {
    if args.len() < 2 {
        die("usage: dnads inspect <space.dnad> <ver> [--cols a,b | --top N | --nonzero]");
    }
    let sp = load_space(&args[0]);
    let v = resolve_v(&sp, &args[1]);
    let mut cols_opt: Option<Vec<String>> = None;
    let mut top_n = 20usize;
    let mut nonzero_only = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--cols" => {
                i += 1;
                cols_opt = Some(args.get(i).unwrap_or_else(|| die("missing --cols")).split(',').map(|s| s.trim().to_string()).collect());
            }
            "--top" => { i += 1; top_n = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(20); }
            "--nonzero" => nonzero_only = true,
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let vm = &sp.versions()[v];
    println!("Version [{v}] `{}` (parent={:?}) {}", vm.label, vm.parent.map(|p| &sp.versions()[p].label), vm.note);
    match sp.payload() {
        SpacePayload::Vector(vec) => {
            println!("  norm = {:.6}, norm_sq = {:.6}", vec[v].norm_sq().sqrt(), vec[v].norm_sq());
            if let Some(cols) = cols_opt {
                for c in cols {
                    let idx = sp.resolve_dim(&c).unwrap_or_else(|| die(&format!("unknown dim `{c}`")));
                    println!("  {:<24} = {:.6}", sp.dim_name(idx), vec[v].get(idx));
                }
            } else {
                let mut entries: Vec<(usize, f32)> = (0..sp.dim())
                    .map(|idx| (idx, vec[v].get(idx)))
                    .filter(|&(_, x)| !nonzero_only || x != 0.0)
                    .collect();
                entries.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
                for (idx, val) in entries.into_iter().take(top_n) {
                    println!("  {:<24} = {:.6}", sp.dim_name(idx), val);
                }
            }
        }
        SpacePayload::Bitset(vec) => {
            println!("  ones = {} / {} ({:.2}%)", vec[v].count_ones(), sp.dim(), 100.0 * vec[v].count_ones() as f64 / sp.dim() as f64);
            if let Some(cols) = cols_opt {
                for c in cols {
                    let idx = sp.resolve_dim(&c).unwrap_or_else(|| die(&format!("unknown dim `{c}`")));
                    println!("  {:<24} = {}", sp.dim_name(idx), u8::from(vec[v].get(idx)));
                }
            } else {
                let words = vec[v].to_words();
                let mut shown = 0usize;
                for (wi, &w) in words.iter().enumerate() {
                    let mut x = w;
                    while x != 0 && shown < top_n {
                        let b = x.trailing_zeros() as usize;
                        let idx = (wi << 6) + b;
                        if idx < sp.dim() {
                            println!("  [{}] {}", idx, sp.dim_name(idx));
                            shown += 1;
                        }
                        x &= x - 1;
                    }
                }
            }
        }
    }
}

fn cmd_fork(args: &[String]) {
    if args.len() < 2 {
        die("usage: dnads fork <space.dnad> <parent> --label <name> [--note \"...\"] [--set k=v ...] [--flip k ...]");
    }
    let path = &args[0];
    let mut sp = load_space(path);
    let parent = resolve_v(&sp, &args[1]);
    let mut label = format!("v{}", sp.len());
    let mut note = String::new();
    let mut set_pairs: Vec<(String, String)> = Vec::new();
    let mut flips: Vec<String> = Vec::new();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--label" => { i += 1; label = args.get(i).unwrap_or_else(|| die("missing --label")).clone(); }
            "--note" => { i += 1; note = args.get(i).unwrap_or_else(|| die("missing --note")).clone(); }
            "--set" => {
                i += 1;
                let kv = args.get(i).unwrap_or_else(|| die("missing --set k=v"));
                let (k, v) = kv.split_once('=').unwrap_or_else(|| die("expected k=v for --set"));
                set_pairs.push((k.trim().to_string(), v.trim().to_string()));
            }
            "--flip" => {
                i += 1;
                flips.push(args.get(i).unwrap_or_else(|| die("missing --flip k")).clone());
            }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let new_id = match sp.kind() {
        SpaceKind::Vector => {
            let edits: Vec<(usize, f32)> = set_pairs
                .iter()
                .map(|(k, v)| {
                    let idx = sp.resolve_dim(k).unwrap_or_else(|| die(&format!("unknown dim `{k}`")));
                    let val = v.parse::<f32>().unwrap_or_else(|_| die(&format!("bad float `{v}`")));
                    (idx, val)
                })
                .collect();
            sp.fork_vector(parent, label.clone(), note, &edits)
                .unwrap_or_else(|e| die(&format!("fork failed: {e}")))
        }
        SpaceKind::Bitset => {
            let sets: Vec<(usize, bool)> = set_pairs
                .iter()
                .map(|(k, v)| {
                    let idx = sp.resolve_dim(k).unwrap_or_else(|| die(&format!("unknown dim `{k}`")));
                    (idx, parse_bool_str(v))
                })
                .collect();
            let fl: Vec<usize> = flips
                .iter()
                .map(|k| sp.resolve_dim(k).unwrap_or_else(|| die(&format!("unknown dim `{k}`"))))
                .collect();
            sp.fork_bitset(parent, label.clone(), note, &sets, &fl)
                .unwrap_or_else(|e| die(&format!("fork failed: {e}")))
        }
    };
    let bytes = sp.save_to_path(path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
    println!(
        "Forked [{new_id}] `{label}` from [{}] `{}` | {} edits | disk {:.2} KiB",
        parent,
        sp.versions()[parent].label,
        set_pairs.len() + flips.len(),
        bytes as f64 / 1024.0
    );
}

fn cmd_export(args: &[String]) {
    if args.len() < 2 {
        die("usage: dnads export <space.dnad> <ver> --out <file.csv>");
    }
    let sp = load_space(&args[0]);
    let v = resolve_v(&sp, &args[1]);
    let mut out_path = String::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--out" {
            i += 1;
            out_path = args.get(i).unwrap_or_else(|| die("missing --out")).clone();
        }
        i += 1;
    }
    if out_path.is_empty() {
        die("missing --out <file.csv>");
    }
    let mut w = BufWriter::new(File::create(&out_path).unwrap_or_else(|e| die(&format!("create `{out_path}`: {e}"))));
    writeln!(w, "dim_index,dim_name,value").unwrap();
    match sp.payload() {
        SpacePayload::Vector(vec) => {
            for idx in 0..sp.dim() {
                writeln!(w, "{},{},{}", idx, sp.dim_name(idx), vec[v].get(idx)).unwrap();
            }
        }
        SpacePayload::Bitset(vec) => {
            for idx in 0..sp.dim() {
                writeln!(w, "{},{},{}", idx, sp.dim_name(idx), u8::from(vec[v].get(idx))).unwrap();
            }
        }
    }
    w.flush().unwrap();
    println!("Exported version [{v}] `{}` ({} dims) -> `{out_path}`", sp.versions()[v].label, sp.dim());
}

// =================================================================================================
// Subcommands: Compare, Lineage, Trajectory
// =================================================================================================

fn cmd_compare(args: &[String]) {
    if args.len() < 3 {
        die("usage: dnads compare <space.dnad> <vA> <vB> [--top-diffs K]");
    }
    let sp = load_space(&args[0]);
    let a = resolve_v(&sp, &args[1]);
    let b = resolve_v(&sp, &args[2]);
    let mut top_diffs = 10usize;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--top-diffs" {
            i += 1;
            top_diffs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10);
        }
        i += 1;
    }

    let t0 = Instant::now();
    match sp.payload() {
        SpacePayload::Vector(v) => {
            let dot = v[a].dot(&v[b]);
            let l2_sq = v[a].distance_squared(&v[b]);
            let cos = v[a].cosine(&v[b]);
            let q_us = t0.elapsed().as_secs_f64() * 1e6;
            println!("Compare [{a}] `{}` vs [{b}] `{}` (query: {:.2} us):", sp.versions()[a].label, sp.versions()[b].label, q_us);
            println!("  dot      = {:.6}", dot);
            println!("  cosine   = {:.6}", cos);
            println!("  L2       = {:.6} (L2^2 = {:.6})", l2_sq.sqrt(), l2_sq);
            println!("  norm(A)  = {:.6} | norm(B) = {:.6}", v[a].norm_sq().sqrt(), v[b].norm_sq().sqrt());
        }
        SpacePayload::Bitset(v) => {
            let ham = v[a].hamming_distance(&v[b]);
            let inter = v[a].intersection_count(&v[b]);
            let union = v[a].union_count(&v[b]);
            let jac = v[a].jaccard(&v[b]);
            let dice = if v[a].count_ones() + v[b].count_ones() == 0 {
                1.0
            } else {
                2.0 * (inter as f64) / ((v[a].count_ones() + v[b].count_ones()) as f64)
            };
            let q_us = t0.elapsed().as_secs_f64() * 1e6;
            println!("Compare [{a}] `{}` vs [{b}] `{}` (query: {:.2} us):", sp.versions()[a].label, sp.versions()[b].label, q_us);
            println!("  Jaccard  = {:.6} | Dice = {:.6}", jac, dice);
            println!("  Hamming  = {} | intersection = {} | union = {}", ham, inter, union);
            println!("  |A|      = {} | |B| = {}", v[a].count_ones(), v[b].count_ones());
        }
    }

    if let Some((lca, da, db)) = sp.find_lca(a, b) {
        println!("  Lineage  : LCA = [{lca}] `{}` (hops: A={da}, B={db}, total={})", sp.versions()[lca].label, da + db);
    }

    if top_diffs > 0 {
        let diffs = sp.top_diff_dims(a, b, top_diffs);
        if !diffs.is_empty() {
            println!("\nTop-{} Changed Dimensions:", diffs.len());
            println!("  {:<28} {:>12} {:>12} {:>12}", "Dimension", "A", "B", "Delta");
            println!("  {}", "-".repeat(68));
            for (idx, va, vb, _) in diffs {
                println!("  {:<28} {:>12.4} {:>12.4} {:>+12.4}", sp.dim_name(idx).chars().take(28).collect::<String>(), va, vb, vb - va);
            }
        }
    }
}

fn cmd_lineage(args: &[String]) {
    if args.len() < 2 {
        die("usage: dnads lineage <space.dnad> <vA> [vB]");
    }
    let sp = load_space(&args[0]);
    let a = resolve_v(&sp, &args[1]);
    if args.len() >= 3 {
        let b = resolve_v(&sp, &args[2]);
        match sp.find_lca(a, b) {
            Some((lca, da, db)) => {
                println!("LCA([{a}] `{}`, [{b}] `{}`) = [{lca}] `{}`", sp.versions()[a].label, sp.versions()[b].label, sp.versions()[lca].label);
                println!("  Hops from LCA: A={da}, B={db}, total={}", da + db);
                println!("  Algebraic    : sim={:.6}, dist={:.4}", sp.pair_similarity(a, b), sp.pair_distance(a, b));
            }
            None => println!("Versions [{a}] and [{b}] do not share a common ancestor."),
        }
    } else {
        let path = sp.path_from_root(a);
        println!("Ancestor lineage for [{a}] `{}` ({} hops from root):", sp.versions()[a].label, path.len().saturating_sub(1));
        for (depth, &id) in path.iter().enumerate() {
            println!("  depth {:<3} [{id}] `{}`  {}", depth, sp.versions()[id].label, sp.versions()[id].note);
        }
    }
}

fn cmd_trajectory(args: &[String]) {
    if args.len() < 2 {
        die("usage: dnads trajectory <space.dnad> <ver>");
    }
    let sp = load_space(&args[0]);
    let v = resolve_v(&sp, &args[1]);
    let path = sp.path_from_root(v);
    let root = path[0];
    println!("Trajectory from [{root}] `{}` -> [{v}] `{}` ({} versions):", sp.versions()[root].label, sp.versions()[v].label, path.len());
    println!("{:<5} {:<16} {:>11} {:>11} {:>10}  Note", "Step", "Label", "StepDist", "CumDist", "SimToRoot");
    println!("{}", "-".repeat(82));
    for (step, &id) in path.iter().enumerate() {
        let step_d = if step == 0 { 0.0 } else { sp.pair_distance(path[step - 1], id) };
        let cum_d = sp.pair_distance(root, id);
        let sim_r = sp.pair_similarity(root, id);
        println!(
            "{:<5} {:<16} {:>11.4} {:>11.4} {:>10.6}  {}",
            step,
            sp.versions()[id].label.chars().take(16).collect::<String>(),
            step_d,
            cum_d,
            sim_r,
            sp.versions()[id].note.chars().take(28).collect::<String>()
        );
    }
}

// =================================================================================================
// Subcommands: Drift, Search, Centroid, Anomaly, Gram
// =================================================================================================

fn cmd_drift(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads drift <space.dnad> [--top K]");
    }
    let sp = load_space(&args[0]);
    let mut top_k = 10usize;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--top" {
            i += 1;
            top_k = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10);
        }
        i += 1;
    }

    let t0 = Instant::now();
    let mut steps: Vec<(usize, usize, f64, f64)> = Vec::new();
    for (id, vm) in sp.versions().iter().enumerate() {
        if let Some(p) = vm.parent {
            steps.push((id, p, sp.pair_distance(p, id), sp.pair_similarity(p, id)));
        }
    }
    steps.sort_by(|a, b| b.2.total_cmp(&a.2));
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("Top-{} Highest-Drift Transitions ({} versions analyzed in {:.2} ms):", top_k.min(steps.len()), sp.len(), dt_ms);
    println!("{:<4} {:<14} {:<14} {:>11} {:>10}  Note", "Rank", "Parent", "Version", "Distance", "Similarity");
    println!("{}", "-".repeat(86));
    for (rank, &(id, p, dist, sim)) in steps.iter().take(top_k).enumerate() {
        println!(
            "{:<4} {:<14} {:<14} {:>11.4} {:>10.6}  {}",
            rank + 1,
            sp.versions()[p].label.chars().take(14).collect::<String>(),
            sp.versions()[id].label.chars().take(14).collect::<String>(),
            dist,
            sim,
            sp.versions()[id].note.chars().take(32).collect::<String>()
        );
    }
}

fn cmd_search(args: &[String]) {
    if args.len() < 2 {
        die("usage: dnads search <space.dnad> (<ver> | --query k=v,...) [--top K] [--threads T]");
    }
    let sp = load_space(&args[0]);
    let mut ver_spec: Option<String> = None;
    let mut query_spec: Option<String> = None;
    let mut top_k = 10usize;
    let mut threads = 4usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--query" => { i += 1; query_spec = Some(args.get(i).unwrap_or_else(|| die("missing --query")).clone()); }
            "--top" => { i += 1; top_k = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10); }
            "--threads" => { i += 1; threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4); }
            other => ver_spec = Some(other.to_string()),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let (exclude_id, hits, metric_name) = match sp.payload() {
        SpacePayload::Vector(vec) => {
            let (q, ex) = if let Some(qs) = query_spec {
                let mut qv = vec![0.0f32; sp.dim()];
                for tok in qs.split(',') {
                    if let Some((k, v)) = tok.split_once('=') {
                        let idx = sp.resolve_dim(k.trim()).unwrap_or_else(|| die(&format!("unknown dim `{k}`")));
                        let val = v.trim().parse::<f32>().unwrap_or_else(|_| die(&format!("bad float `{v}`")));
                        qv[idx] = val;
                    }
                }
                (qv, None)
            } else {
                let id = resolve_v(&sp, ver_spec.as_deref().unwrap_or("latest"));
                let qv: Vec<f32> = (0..sp.dim()).map(|d| vec[id].get(d)).collect();
                (qv, Some(id))
            };
            let k_req = (top_k + usize::from(ex.is_some())).min(sp.len());
            let res = sp.top_k_vector_query(&q, k_req, threads).unwrap();
            (ex, res, "Cosine")
        }
        SpacePayload::Bitset(vec) => {
            let (qw, ex) = if let Some(qs) = query_spec {
                let mut w = vec![0u64; sp.dim().div_ceil(64)];
                for tok in qs.split(',') {
                    let k = tok.split_once('=').map_or(tok.trim(), |(k, _)| k.trim());
                    if !k.is_empty() {
                        let idx = sp.resolve_dim(k).unwrap_or_else(|| die(&format!("unknown dim `{k}`")));
                        w[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
                (w, None)
            } else {
                let id = resolve_v(&sp, ver_spec.as_deref().unwrap_or("latest"));
                (vec[id].to_words(), Some(id))
            };
            let k_req = (top_k + usize::from(ex.is_some())).min(sp.len());
            let res = sp.top_k_bitset_query(&qw, k_req, threads).unwrap();
            (ex, res, "Jaccard")
        }
    };
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("Exact 1-vs-{} Top-{} {} Search (threads={}, {:.3} ms):", sp.len(), top_k, metric_name, threads, dt_ms);
    println!("{:<4} {:<6} {:<16} {:>10}  Note", "Rank", "ID", "Label", metric_name);
    println!("{}", "-".repeat(78));
    for (r, (idx, score)) in hits.into_iter().filter(|&(i, _)| Some(i) != exclude_id).take(top_k).enumerate() {
        println!(
            "{:<4} {:<6} {:<16} {:>10.6}  {}",
            r + 1,
            idx,
            sp.versions()[idx].label.chars().take(16).collect::<String>(),
            score,
            sp.versions()[idx].note.chars().take(36).collect::<String>()
        );
    }
}

fn cmd_centroid(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads centroid <space.dnad> [--range a..b] [--top K] [--save-as <label>]");
    }
    let path = &args[0];
    let mut sp = load_space(path);
    let mut range_spec: Option<String> = None;
    let mut top_k = 15usize;
    let mut save_as: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--range" => { i += 1; range_spec = Some(args.get(i).unwrap_or_else(|| die("missing --range")).clone()); }
            "--top" => { i += 1; top_k = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(15); }
            "--save-as" => { i += 1; save_as = Some(args.get(i).unwrap_or_else(|| die("missing --save-as")).clone()); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let indices: Vec<usize> = if let Some(rs) = range_spec {
        let (a_s, b_s) = rs.split_once("..").unwrap_or_else(|| die("expected --range start..end"));
        let a = resolve_v(&sp, a_s);
        let b = resolve_v(&sp, b_s);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        (lo..=hi).collect()
    } else {
        (0..sp.len()).collect()
    };

    let t0 = Instant::now();
    let cent = sp.exact_centroid_subset(&indices);
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut ranked: Vec<(usize, f32)> = cent.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));

    println!("Exact Centroid over {} versions (computed in {:.2} ms):", indices.len(), dt_ms);
    println!("  {:<28} {:>12}", "Dimension", "Mean / Freq");
    println!("  {}", "-".repeat(44));
    for (idx, val) in ranked.into_iter().take(top_k) {
        println!("  {:<28} {:>12.6}", sp.dim_name(idx).chars().take(28).collect::<String>(), val);
    }

    if let Some(lbl) = save_as {
        match sp.kind() {
            SpaceKind::Vector => {
                let mut edits = Vec::new();
                if let SpacePayload::Vector(ref vec) = *sp.payload() {
                    for (idx, &val) in cent.iter().enumerate() {
                        if vec[0].get(idx) != val {
                            edits.push((idx, val));
                        }
                    }
                }
                let id = sp
                    .fork_vector(0, lbl.clone(), format!("exact centroid of {} versions", indices.len()), &edits)
                    .unwrap_or_else(|e| die(&format!("save-as failed: {e}")));
                sp.save_to_path(path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
                println!("Saved centroid as version [{id}] `{lbl}` in `{path}`.");
            }
            SpaceKind::Bitset => {
                let mut sets = Vec::new();
                if let SpacePayload::Bitset(ref vec) = *sp.payload() {
                    for (idx, &freq) in cent.iter().enumerate() {
                        let maj = freq >= 0.5;
                        if vec[0].get(idx) != maj {
                            sets.push((idx, maj));
                        }
                    }
                }
                let id = sp
                    .fork_bitset(0, lbl.clone(), format!("majority bitset of {} versions", indices.len()), &sets, &[])
                    .unwrap_or_else(|e| die(&format!("save-as failed: {e}")));
                sp.save_to_path(path).unwrap_or_else(|e| die(&format!("save failed: {e}")));
                println!("Saved majority consensus bitset as version [{id}] `{lbl}` in `{path}`.");
            }
        }
    }
}

fn cmd_anomaly(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads anomaly <space.dnad> [--top K] [--mode centroid|parent]");
    }
    let sp = load_space(&args[0]);
    let mut top_k = 10usize;
    let mut mode = "centroid".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--top" => { i += 1; top_k = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10); }
            "--mode" => { i += 1; mode = args.get(i).unwrap_or_else(|| die("missing --mode")).clone(); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let t0 = Instant::now();
    if mode == "parent" {
        let mut steps: Vec<(usize, usize, f64)> = Vec::new();
        for (id, vm) in sp.versions().iter().enumerate() {
            if let Some(p) = vm.parent {
                steps.push((id, p, sp.pair_distance(p, id)));
            }
        }
        if steps.is_empty() {
            println!("No parent transitions to score.");
            return;
        }
        let mean: f64 = steps.iter().map(|x| x.2).sum::<f64>() / (steps.len() as f64);
        let var: f64 = steps.iter().map(|x| (x.2 - mean).powi(2)).sum::<f64>() / (steps.len() as f64);
        let std = var.sqrt().max(1e-12);
        let mut scored: Vec<(usize, usize, f64, f64)> = steps
            .into_iter()
            .map(|(id, p, d)| (id, p, d, (d - mean) / std))
            .collect();
        scored.sort_by(|a, b| b.3.total_cmp(&a.3));
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        println!("Anomaly Detection (mode=parent z-score; mean={:.4}, std={:.4}, {:.2} ms):", mean, std, dt_ms);
        println!("{:<4} {:<6} {:<14} {:>10} {:>8}  Top Outlier Dim", "Rank", "ID", "Label", "StepDist", "ZScore");
        println!("{}", "-".repeat(86));
        for (r, &(id, p, d, z)) in scored.iter().take(top_k).enumerate() {
            let top_d = sp.top_diff_dims(p, id, 1);
            let cause = top_d
                .first()
                .map(|&(di, va, vb, _)| format!("{} ({:.2}->{:.2})", sp.dim_name(di), va, vb))
                .unwrap_or_else(|| "-".into());
            println!("{:<4} {:<6} {:<14} {:>10.4} {:>8.2}  {}", r + 1, id, sp.versions()[id].label.chars().take(14).collect::<String>(), d, z, cause);
        }
        return;
    }

    // Default: distance-from-exact-centroid outlier detection!
    let all_ids: Vec<usize> = (0..sp.len()).collect();
    let cent = sp.exact_centroid_subset(&all_ids);
    let mut scores: Vec<(usize, f64, usize, f32)> = Vec::with_capacity(sp.len());

    match sp.payload() {
        SpacePayload::Vector(vec) => {
            // Use CK9 DAG-memoized dot product <cent, V_j> to compute exact ||V_j - cent||^2 = ||V_j||^2 + ||cent||^2 - 2<cent, V_j> in O(unique nodes)!
            let refs: Vec<&_> = vec.iter().collect();
            let c_norm_sq: f64 = cent.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let dots = dnads::batch::BatchSearchEngine::score_all_dot(&cent, &refs);
            for (id, (&dot, v)) in dots.iter().zip(vec.iter()).enumerate() {
                let dist = (v.norm_sq() + c_norm_sq - 2.0 * dot).max(0.0).sqrt();
                scores.push((id, dist, 0, 0.0));
            }
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            // Compute top outlier dimension ONLY for the top-K winners!
            for item in scores.iter_mut().take(top_k) {
                let id = item.0;
                let mut best_d = 0usize;
                let mut best_diff = -1.0f32;
                let mut best_signed = 0.0f32;
                for d in 0..sp.dim() {
                    let s = vec[id].get(d) - cent[d];
                    if s.abs() > best_diff {
                        best_diff = s.abs();
                        best_d = d;
                        best_signed = s;
                    }
                }
                item.2 = best_d;
                item.3 = best_signed;
            }
        }
        SpacePayload::Bitset(vec) => {
            // Majority consensus bitset
            let mut maj_words = vec![0u64; sp.dim().div_ceil(64)];
            for (d, &freq) in cent.iter().enumerate() {
                if freq >= 0.5 {
                    maj_words[d >> 6] |= 1u64 << (d & 63);
                }
            }
            let maj_pop: u64 = maj_words.iter().map(|w| w.count_ones() as u64).sum();
            let refs: Vec<&_> = vec.iter().collect();
            let inters = dnads::bitset::BitBatchEngine::score_all_intersection(&maj_words, &refs);
            for (id, (&inter, v)) in inters.iter().zip(vec.iter()).enumerate() {
                let ham = v.count_ones() + maj_pop - 2 * inter;
                scores.push((id, ham as f64, 0, 0.0));
            }
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mean: f64 = scores.iter().map(|x| x.1).sum::<f64>() / (scores.len().max(1) as f64);
    println!("Anomaly Detection (mode=centroid; {} versions, mean_dist={:.4}, {:.2} ms):", sp.len(), mean, dt_ms);
    println!("{:<4} {:<6} {:<16} {:>11}  Top Outlier / Note", "Rank", "ID", "Label", "DistToMean");
    println!("{}", "-".repeat(86));
    for (r, &(id, dist, best_d, signed)) in scores.iter().take(top_k).enumerate() {
        let info = match sp.kind() {
            SpaceKind::Vector => format!("{} ({:+.3})  {}", sp.dim_name(best_d), signed, sp.versions()[id].note.chars().take(24).collect::<String>()),
            SpaceKind::Bitset => sp.versions()[id].note.chars().take(40).collect(),
        };
        println!("{:<4} {:<6} {:<16} {:>11.4}  {}", r + 1, id, sp.versions()[id].label.chars().take(16).collect::<String>(), dist, info);
    }
}

fn cmd_gram(args: &[String]) {
    if args.is_empty() {
        die("usage: dnads gram <space.dnad> [--last M | --versions a,b,c] [--metric cosine|dot|l2|jaccard] [--out matrix.csv]");
    }
    let sp = load_space(&args[0]);
    let mut last_m: usize = 8;
    let mut explicit: Option<Vec<usize>> = None;
    let mut metric = match sp.kind() {
        SpaceKind::Vector => "cosine".to_string(),
        SpaceKind::Bitset => "jaccard".to_string(),
    };
    let mut out_csv: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--last" => { i += 1; last_m = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(8); }
            "--versions" => {
                i += 1;
                explicit = Some(
                    args.get(i)
                        .unwrap_or_else(|| die("missing --versions"))
                        .split(',')
                        .map(|s| resolve_v(&sp, s.trim()))
                        .collect(),
                );
            }
            "--metric" => { i += 1; metric = args.get(i).unwrap_or_else(|| die("missing --metric")).to_ascii_lowercase(); }
            "--out" => { i += 1; out_csv = Some(args.get(i).unwrap_or_else(|| die("missing --out")).clone()); }
            other => die(&format!("unknown flag `{other}`")),
        }
        i += 1;
    }

    let ids: Vec<usize> = explicit.unwrap_or_else(|| {
        let start = sp.len().saturating_sub(last_m);
        (start..sp.len()).collect()
    });
    let m = ids.len();
    let t0 = Instant::now();
    let mut mat = vec![0.0f64; m * m];
    for r in 0..m {
        for c in r..m {
            let a = ids[r];
            let b = ids[c];
            let val = match (sp.payload(), metric.as_str()) {
                (SpacePayload::Vector(v), "dot") => v[a].dot(&v[b]),
                (SpacePayload::Vector(v), "l2") => v[a].distance_squared(&v[b]).sqrt(),
                (SpacePayload::Vector(v), _) => v[a].cosine(&v[b]),
                (SpacePayload::Bitset(v), "hamming" | "l2") => v[a].hamming_distance(&v[b]) as f64,
                (SpacePayload::Bitset(v), "intersection" | "dot") => v[a].intersection_count(&v[b]) as f64,
                (SpacePayload::Bitset(v), _) => v[a].jaccard(&v[b]),
            };
            mat[r * m + c] = val;
            mat[c * m + r] = val;
        }
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

    if let Some(out_p) = out_csv {
        let mut w = BufWriter::new(File::create(&out_p).unwrap_or_else(|e| die(&format!("create `{out_p}`: {e}"))));
        write!(w, "version").unwrap();
        for &id in &ids {
            write!(w, ",{}", sp.versions()[id].label).unwrap();
        }
        writeln!(w).unwrap();
        for r in 0..m {
            write!(w, "{}", sp.versions()[ids[r]].label).unwrap();
            for c in 0..m {
                write!(w, ",{:.6}", mat[r * m + c]).unwrap();
            }
            writeln!(w).unwrap();
        }
        w.flush().unwrap();
        println!("Wrote {}x{} `{metric}` matrix ({:.2} ms) -> `{out_p}`", m, m, dt_ms);
    } else {
        println!("{}x{} Exact `{metric}` Matrix ({:.2} ms):", m, m, dt_ms);
        print!("{:<12}", "");
        for &id in &ids {
            print!("{:>10}", sp.versions()[id].label.chars().take(9).collect::<String>());
        }
        println!();
        for r in 0..m {
            print!("{:<12}", sp.versions()[ids[r]].label.chars().take(11).collect::<String>());
            for c in 0..m {
                print!("{:>10.4}", mat[r * m + c]);
            }
            println!();
        }
    }
}

fn cmd_mcp(args: &[String]) {
    let mut cfg = McpConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--repo" => {
                i += 1;
                cfg.default_repo = Some(args.get(i).unwrap_or_else(|| die("missing --repo")).clone());
            }
            "--at" => {
                i += 1;
                cfg.pinned_rev = Some(args.get(i).unwrap_or_else(|| die("missing --at")).clone());
            }
            "--space" => {
                i += 1;
                cfg.default_space = Some(args.get(i).unwrap_or_else(|| die("missing --space")).clone());
            }
            "--max" => {
                i += 1;
                cfg.max_commits = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| die("bad --max"));
            }
            "--no-cache" => cfg.use_cache = false,
            "--cache" => cfg.use_cache = true,
            other => die(&format!("unknown flag `{other}` for `dnads mcp`")),
        }
        i += 1;
    }

    let mut server = McpServer::new(cfg)
        .unwrap_or_else(|e| die(&format!("failed to initialize MCP server: {e}")));
    if let Err(e) = server.run_stdio() {
        die(&format!("MCP stdio loop error: {e}"));
    }
}

fn print_usage() {
    eprintln!(
        "dnads - Universal Persistent Delta-Algebra CLI (v{})\n\
         \n\
         Create & Import:\n\
         \x20 dnads init         <space.dnad> --kind vector|bitset --dim N [--cols a,b,c] [--fill V] [--label v0]\n\
         \x20 dnads import csv   <file.csv>   --out <space.dnad> [--kind vector|bitset] [--label-col COL] [--parent-col COL] [--note-col COL]\n\
         \x20 dnads import jsonl <file.jsonl> --out <space.dnad> [--kind vector|bitset] [--dim N]\n\
         \x20 dnads import git   <repo>       --out <space.dnad> [--kind vector|bitset] [--max N]\n\
         \n\
         Inspect & Mutate:\n\
         \x20 dnads stats      <space.dnad>\n\
         \x20 dnads list       <space.dnad> [--limit N] [--tail N] [--tree]\n\
         \x20 dnads inspect    <space.dnad> <ver> [--cols a,b | --top N | --nonzero]\n\
         \x20 dnads fork       <space.dnad> <parent> --label <name> [--note \"...\"] [--set k=v ...] [--flip k ...]\n\
         \x20 dnads export     <space.dnad> <ver> --out <file.csv>\n\
         \n\
         Compare, Lineage & Analytics:\n\
         \x20 dnads compare    <space.dnad> <vA> <vB> [--top-diffs K]\n\
         \x20 dnads lineage    <space.dnad> <vA> [vB]\n\
         \x20 dnads trajectory <space.dnad> <ver>\n\
         \x20 dnads drift      <space.dnad> [--top K]\n\
         \x20 dnads search     <space.dnad> (<ver> | --query k=v,...) [--top K] [--threads T]\n\
         \x20 dnads centroid   <space.dnad> [--range a..b] [--top K] [--save-as <label>]\n\
         \x20 dnads anomaly    <space.dnad> [--top K] [--mode centroid|parent]\n\
         \x20 dnads gram       <space.dnad> [--last M | --versions a,b,c] [--metric cosine|dot|l2|jaccard] [--out matrix.csv]\n\
         \n\
         AI Agent MCP Server (stdio JSON-RPC 2.0):\n\
         \x20 dnads mcp        [--repo <git-repo>] [--at <rev>] [--max N] [--space <space.dnad>] [--no-cache]",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }
    if args[0] == "-V" || args[0] == "--version" {
        println!("dnads {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    match args[0].as_str() {
        "init" => cmd_init(&args[1..]),
        "import" => {
            if args.len() < 2 {
                die("usage: dnads import <csv|jsonl|git> ...");
            }
            match args[1].as_str() {
                "csv" => cmd_import_csv(&args[2..]),
                "jsonl" => cmd_import_jsonl(&args[2..]),
                "git" => cmd_import_git(&args[2..]),
                other => die(&format!("unknown importer `{other}` (use csv, jsonl, or git)")),
            }
        }
        "stats" => {
            if args.len() < 2 { die("usage: dnads stats <space.dnad>"); }
            cmd_stats(&args[1]);
        }
        "list" => cmd_list(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "fork" => cmd_fork(&args[1..]),
        "export" => cmd_export(&args[1..]),
        "compare" => cmd_compare(&args[1..]),
        "lineage" => cmd_lineage(&args[1..]),
        "trajectory" => cmd_trajectory(&args[1..]),
        "drift" => cmd_drift(&args[1..]),
        "search" => cmd_search(&args[1..]),
        "centroid" => cmd_centroid(&args[1..]),
        "anomaly" => cmd_anomaly(&args[1..]),
        "gram" => cmd_gram(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        other => die(&format!("unknown command `{other}` (run `dnads --help`)")),
    }
}
