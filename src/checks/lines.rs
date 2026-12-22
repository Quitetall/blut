// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `check_jsonl`'s line checks: scanning a file and reporting what breached.

use super::*;

// ── line checks ────────────────────────────────────────────────────

/// The three line-level breach kinds, in the order their codes are listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineCode {
    InvalidJson,
    MissingField,
    Schema,
}

impl LineCode {
    const ALL: [LineCode; 3] = [
        LineCode::InvalidJson,
        LineCode::MissingField,
        LineCode::Schema,
    ];

    fn code(self) -> &'static str {
        match self {
            LineCode::InvalidJson => "DATA_QUALITY_INVALID_JSON",
            LineCode::MissingField => "DATA_QUALITY_MISSING_FIELD",
            LineCode::Schema => "DATA_QUALITY_SCHEMA",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Why one row failed its line checks: its first problem.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LineFault {
    code: LineCode,
    field: Option<String>,
    reason: String,
}

impl LineFault {
    fn row(code: LineCode, reason: String) -> Self {
        Self {
            code,
            field: None,
            reason,
        }
    }

    fn field(code: LineCode, field: &str, reason: String) -> Self {
        Self {
            code,
            field: Some(field.to_string()),
            reason,
        }
    }
}

/// The per-row rules `schema` and `required_fields` set. Absent when neither
/// is, and then no row is parsed.
#[derive(Clone, Debug)]
pub(super) struct LineRules {
    schema: Option<BTreeMap<String, FieldSpec>>,
    required: Vec<String>,
}

impl LineRules {
    pub(super) fn from_args(args: &CheckJsonlLinesArgs) -> Option<Self> {
        (args.schema.is_some() || !args.required_fields.is_empty()).then(|| Self {
            schema: args.schema.clone(),
            required: args.required_fields.clone(),
        })
    }

    /// Check one non-blank row, stopping at its first problem.
    fn check(&self, row: &str) -> Result<(), LineFault> {
        use serde_json::Value;
        let value: Value = serde_json::from_str(row).map_err(|e| {
            // serde_json ends its message with "at line 1 column N"; within a
            // single row only the column means anything.
            let msg = e.to_string();
            let msg = msg
                .rsplit_once(" at line ")
                .map_or(msg.as_str(), |(m, _)| m);
            LineFault::row(
                LineCode::InvalidJson,
                format!("not valid JSON: {msg} (column {})", e.column()),
            )
        })?;
        let Value::Object(obj) = &value else {
            return Err(LineFault::row(
                LineCode::Schema,
                format!("row is a JSON {}, not an object", json_kind(&value)),
            ));
        };
        let schema_of = |name: &str| self.schema.as_ref().and_then(|s| s.get(name));
        for name in &self.required {
            match obj.get(name) {
                None => {
                    return Err(LineFault::field(
                        LineCode::MissingField,
                        name,
                        "missing".into(),
                    ));
                }
                Some(Value::Null) if !schema_of(name).is_some_and(FieldSpec::allows_null) => {
                    return Err(LineFault::field(
                        LineCode::MissingField,
                        name,
                        "null".into(),
                    ));
                }
                Some(_) => {}
            }
        }
        for (name, spec) in self.schema.iter().flatten() {
            match obj.get(name) {
                None if spec.optional => {}
                None => {
                    return Err(LineFault::field(
                        LineCode::MissingField,
                        name,
                        "missing".into(),
                    ));
                }
                Some(Value::Null) if spec.allows_null() => {}
                Some(v) if spec.ty.matches(v) => {}
                Some(v) => {
                    return Err(LineFault::field(
                        LineCode::Schema,
                        name,
                        format!("expected {}, got {}", spec.ty.name(), json_kind(v)),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One breaching row as a message names it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ListedBreach {
    line: u64,
    field: Option<String>,
    reason: String,
}

impl std::fmt::Display for ListedBreach {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}", self.line)?;
        if let Some(field) = &self.field {
            write!(f, " field {field:?}")?;
        }
        write!(f, ": {}", self.reason)
    }
}

/// Every breach of one code: how many rows, and the first few of them.
#[derive(Clone, Debug, Default)]
struct BreachGroup {
    count: u64,
    listed: Vec<ListedBreach>,
}

impl BreachGroup {
    /// The earliest breaching row (`listed` always holds at least one once
    /// `count > 0`).
    fn first(&self) -> &ListedBreach {
        &self.listed[0]
    }

    /// "N of R rows: line a …; line b …; K more not listed".
    fn describe(&self, rows: u64) -> String {
        let mut s = format!("{} of {rows} rows: ", self.count);
        let listed: Vec<String> = self.listed.iter().map(ToString::to_string).collect();
        s.push_str(&listed.join("; "));
        let more = self.count - self.listed.len() as u64;
        if more > 0 {
            s.push_str(&format!("; {more} more not listed"));
        }
        s
    }
}

/// What one streaming pass over a JSONL file found.
#[derive(Clone, Debug, Default)]
pub(super) struct JsonlScan {
    pub(super) rows: u64,
    groups: [BreachGroup; 3],
}

impl JsonlScan {
    fn record(&mut self, line: u64, fault: LineFault, cap: usize) {
        let group = &mut self.groups[fault.code.index()];
        group.count += 1;
        if group.listed.len() < cap.max(1) {
            group.listed.push(ListedBreach {
                line,
                field: fault.field,
                reason: fault.reason,
            });
        }
    }

    /// The codes that have breaches, in code order.
    fn breached(&self) -> impl Iterator<Item = (LineCode, &BreachGroup)> {
        LineCode::ALL
            .into_iter()
            .map(|c| (c, &self.groups[c.index()]))
            .filter(|(_, g)| g.count > 0)
    }
}

/// Stream `path` once: count its non-blank rows and, with `rules`, check each
/// of them. Memory is one line and its parsed value plus at most `cap` listed
/// breaches per code, whatever the file's size.
///
/// A row is a line that is not empty or whitespace once its `\n` / `\r\n` is
/// removed, which is what the row count has always counted. Without `rules`
/// a line that is not UTF-8 is a read error, as it was before line checks
/// existed; with them it is an invalid-JSON row.
pub(super) fn scan_jsonl(
    path: &Path,
    rules: Option<&LineRules>,
    cap: usize,
) -> std::io::Result<JsonlScan> {
    use std::io::BufRead;
    let file = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::with_capacity(64 * 1024, file);
    let mut buf = Vec::new();
    let mut scan = JsonlScan::default();
    let mut line_no = 0u64;
    loop {
        buf.clear();
        if reader.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        line_no += 1;
        let mut line = buf.as_slice();
        if let Some(rest) = line.strip_suffix(b"\n") {
            line = rest.strip_suffix(b"\r").unwrap_or(rest);
        }
        let text = match (std::str::from_utf8(line), rules) {
            (Ok(text), _) => text,
            (Err(_), None) => {
                // The error `BufRead::lines` gave the row count before.
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "stream did not contain valid UTF-8",
                ));
            }
            (Err(_), Some(_)) => {
                scan.rows += 1;
                let fault = LineFault::row(LineCode::InvalidJson, "not valid UTF-8".into());
                scan.record(line_no, fault, cap);
                continue;
            }
        };
        if text.trim().is_empty() {
            continue;
        }
        scan.rows += 1;
        if let Some(rules) = rules
            && let Err(fault) = rules.check(text)
        {
            scan.record(line_no, fault, cap);
        }
    }
    Ok(scan)
}

/// The breach context naming a group's first row.
fn line_context(first: &ListedBreach, rows: u64, breached: u64) -> Vec<(&'static str, String)> {
    let mut context = vec![("line", first.line.to_string())];
    if let Some(field) = &first.field {
        context.push(("field", field.clone()));
    }
    context.push(("rows", rows.to_string()));
    context.push(("breached_rows", breached.to_string()));
    context
}

/// Apply the breach policy to the line checks' findings. `block`: one failure,
/// carrying the code of the earliest breaching line and a message covering
/// every code. `warn`: one breach event per code.
pub(super) fn handle_line_breaches(
    ctx: &StageContext,
    scan: &JsonlScan,
    on_breach: OnBreach,
) -> Result<(), StageError> {
    let found: Vec<(LineCode, &BreachGroup)> = scan.breached().collect();
    let Some(&(code, group)) = found.iter().min_by_key(|(_, g)| g.first().line) else {
        return Ok(());
    };
    match on_breach {
        OnBreach::Block => {
            let mut detail = group.describe(scan.rows);
            for (other, g) in found.iter().filter(|(c, _)| *c != code) {
                detail.push_str(&format!(
                    " | also {}: {}",
                    other.code(),
                    g.describe(scan.rows)
                ));
            }
            let breached = found.iter().map(|(_, g)| g.count).sum();
            handle_breach(
                ctx,
                CHECK_JSONL,
                code.code(),
                on_breach,
                detail,
                &line_context(group.first(), scan.rows, breached),
            )
        }
        OnBreach::Warn => {
            for (code, g) in found {
                handle_breach(
                    ctx,
                    CHECK_JSONL,
                    code.code(),
                    on_breach,
                    g.describe(scan.rows),
                    &line_context(g.first(), scan.rows, g.count),
                )?;
            }
            Ok(())
        }
    }
}
