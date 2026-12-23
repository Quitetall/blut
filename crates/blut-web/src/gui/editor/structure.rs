// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The structural check the editor runs on every edit (docs/GUI.md §3,
//! Check): the in-process serde parse, which refuses an unknown field or a
//! wrong type, then the indices and stage names a parse cannot judge.
//!
//! It is fast and needs no cookbooks, so it is not the authority: only
//! `<cli> plan check` knows whether every stage exists and every kind
//! matches. A plan with no structural diagnostic can still be refused there.

use std::collections::VecDeque;
use std::fmt::{self, Display};
use std::ops::ControlFlow;

use blut::framework::plan_spec::PlanSpec;

use crate::gui::types::{Diagnostic, Severity};

/// Parse `text` as a PlanSpec. A refusal is one diagnostic with serde's
/// message, which ends with its line and column, cut by [`bounded`].
pub fn parse(text: &str) -> Result<PlanSpec, Vec<Diagnostic>> {
    serde_json::from_str::<PlanSpec>(text).map_err(|e| {
        vec![Diagnostic::error(format!(
            "not a PlanSpec: {}",
            bounded(&e)
        ))]
    })
}

/// The most bytes of a parse message an answer carries: half from its start
/// and half from its end.
///
/// serde quotes a string it did not expect in full, escaped as Rust's `Debug`
/// writes it (`\u{7f}` for the one byte of U+007F), and the answer escapes
/// that again, so a whole message could be seven times the text it is about.
pub const MAX_MESSAGE_BYTES: usize = 1024;

/// `message` as written, or, when it is over [`MAX_MESSAGE_BYTES`], its
/// first and last `MAX_MESSAGE_BYTES / 2` bytes (on character boundaries)
/// with a note between of how many were left out. The end of serde's message
/// says what was expected and where ("expected a sequence at line 1 column
/// 9"), so it is kept. Nothing past the kept bytes is held while the message
/// is written.
pub fn bounded(message: &impl Display) -> String {
    let mut kept = Kept {
        head: String::new(),
        head_closed: false,
        tail: VecDeque::new(),
        total: 0,
    };
    fmt::write(&mut kept, format_args!("{message}")).expect("Kept never refuses a write");
    let mut tail = Vec::from(kept.tail);
    // The tail was cut by bytes: start it on a character boundary.
    let start = tail
        .iter()
        .position(|&b| (b as i8) >= -0x40)
        .unwrap_or(tail.len());
    tail.drain(..start);
    let tail = String::from_utf8(tail).expect("a UTF-8 message, cut on a boundary");
    let left_out = kept.total - kept.head.len() - tail.len();
    let mut text = kept.head;
    if left_out > 0 {
        text.push_str(&format!(" [... {left_out} bytes left out ...] "));
    }
    text.push_str(&tail);
    text
}

/// What [`bounded`] keeps of a message as it is written.
struct Kept {
    /// Its first bytes, up to half of [`MAX_MESSAGE_BYTES`].
    head: String,
    /// Set once a byte did not fit in `head`: every later byte goes to the
    /// tail, so `head` is the message's start.
    head_closed: bool,
    /// Its last bytes, up to the other half.
    tail: VecDeque<u8>,
    /// Every byte written.
    total: usize,
}

impl fmt::Write for Kept {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        const HALF: usize = MAX_MESSAGE_BYTES / 2;
        self.total += s.len();
        let mut rest = s;
        if !self.head_closed {
            let mut end = (HALF - self.head.len()).min(rest.len());
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            self.head.push_str(&rest[..end]);
            rest = &rest[end..];
            self.head_closed = !rest.is_empty();
        }
        self.tail.extend(rest.bytes());
        let excess = self.tail.len().saturating_sub(HALF);
        self.tail.drain(..excess);
        Ok(())
    }
}

/// The most diagnostics [`check`] reports. Past it the check stops and adds
/// one more, which says so ([`capped`] does the same for any list): a plan
/// with thousands of bad edges is told about its first problems, not sent a
/// list many times its own size.
pub const MAX_DIAGNOSTICS: usize = 1000;

/// How many levels of expansion templates [`check`] follows. The engine
/// compiles one (a template with expansions of its own is refused in v1), so
/// a plan nested deeper is told so once per template at this depth, and
/// nothing below it is checked. Each level lengthens the field path every
/// diagnostic below it names, which this also bounds.
pub const MAX_TEMPLATE_DEPTH: usize = 8;

/// The most nodes a cycle's diagnostic names; it counts the rest.
const MAX_CYCLE_NODES: usize = 20;

/// Every structural problem of `spec`, at once: an empty stage name, and an
/// edge, condition gate or expansion that names a node the plan does not
/// have, in the plan and in each expansion's template; and a cycle among the
/// data edges. At most [`MAX_DIAGNOSTICS`] of them, then one saying there
/// are more; templates are followed [`MAX_TEMPLATE_DEPTH`] deep.
pub fn check(spec: &PlanSpec) -> Vec<Diagnostic> {
    let mut report = Report(Vec::new());
    if check_into(spec, "", 0, &mut report).is_break() {
        report.0.push(more_not_shown(Severity::Error));
    }
    report.0
}

/// `list` cut to its first [`MAX_DIAGNOSTICS`], with one more saying that it
/// was cut when it was. A producer that may find many keeps one past the
/// cap, no more, so this knows.
pub fn capped(mut list: Vec<Diagnostic>) -> Vec<Diagnostic> {
    if let Some(first_cut) = list.get(MAX_DIAGNOSTICS) {
        let severity = first_cut.severity;
        list.truncate(MAX_DIAGNOSTICS);
        list.push(more_not_shown(severity));
    }
    list
}

/// The diagnostic that ends a list cut at [`MAX_DIAGNOSTICS`], as severe as
/// the first one it leaves out.
fn more_not_shown(severity: Severity) -> Diagnostic {
    Diagnostic {
        severity,
        ..Diagnostic::error(format!(
            "only the first {MAX_DIAGNOSTICS} are listed; there are more"
        ))
    }
}

/// The diagnostics found so far, up to [`MAX_DIAGNOSTICS`].
struct Report(Vec<Diagnostic>);

impl Report {
    /// Add the diagnostic `make` builds, or break when the report is full,
    /// without building it.
    fn push(&mut self, make: impl FnOnce() -> Diagnostic) -> ControlFlow<()> {
        if self.0.len() >= MAX_DIAGNOSTICS {
            return ControlFlow::Break(());
        }
        self.0.push(make());
        ControlFlow::Continue(())
    }
}

/// `check`, for the plan at field path `prefix` (empty for the top level,
/// `expansions[0].template.` inside a template), `depth` templates down. A
/// top-level node is pinned by its index; a template's node, whose index
/// means nothing in the plan, by its field path. The path is in the field
/// only, not the message. Breaks when the report is full.
fn check_into(spec: &PlanSpec, prefix: &str, depth: usize, out: &mut Report) -> ControlFlow<()> {
    let n = spec.nodes.len();
    let top = prefix.is_empty();
    let has = |i: u32| (i as usize) < n;
    let plural = if n == 1 { "" } else { "s" };
    let whose = if top { "the plan" } else { "the template" };

    for (i, node) in spec.nodes.iter().enumerate() {
        if node.stage.trim().is_empty() {
            out.push(|| {
                let d = Diagnostic::error(format!("node {i} names no stage"));
                if top {
                    d.at_node(i as u64).at_field("stage")
                } else {
                    d.at_field(format!("{prefix}nodes[{i}].stage"))
                }
            })?;
        }
    }
    for (k, &(from, to)) in spec.edges.iter().enumerate() {
        for end in [from, to] {
            if !has(end) {
                out.push(|| {
                    Diagnostic::error(format!(
                        "edge {k} ({from} -> {to}) names node {end}, but {whose} has {n} node{plural}"
                    ))
                    .at_field(format!("{prefix}edges[{k}]"))
                })?;
            }
        }
        if from == to && has(from) {
            out.push(|| {
                let d = Diagnostic::error(format!("edge {k} leads from node {from} to itself"))
                    .at_field(format!("{prefix}edges[{k}]"));
                if top { d.at_node(u64::from(from)) } else { d }
            })?;
        }
    }
    for (k, gate) in spec.condition_gates.iter().enumerate() {
        for (what, end) in [("condition", gate.condition), ("target", gate.target)] {
            if !has(end) {
                out.push(|| {
                    Diagnostic::error(format!(
                        "condition gate {k} names node {end} as its {what}, but {whose} has {n} node{plural}"
                    ))
                    .at_field(format!("{prefix}condition_gates[{k}].{what}"))
                })?;
            }
        }
    }
    for (k, map) in spec.expansions.iter().enumerate() {
        if !has(map.parent) {
            out.push(|| {
                Diagnostic::error(format!(
                    "expansion {k} maps over node {}, but {whose} has {n} node{plural}",
                    map.parent
                ))
                .at_field(format!("{prefix}expansions[{k}].parent"))
            })?;
        }
        if depth >= MAX_TEMPLATE_DEPTH {
            out.push(|| {
                Diagnostic::error(format!(
                    "expansion {k}'s template is more than {MAX_TEMPLATE_DEPTH} templates deep, \
                     so it is not checked (the engine refuses expansions inside a template)"
                ))
                .at_field(format!("{prefix}expansions[{k}].template"))
            })?;
            continue;
        }
        check_into(
            &map.template,
            &format!("{prefix}expansions[{k}].template."),
            depth + 1,
            out,
        )?;
    }
    let cycle = super::layout::cyclic_nodes(n, spec.edges.iter().copied());
    if !cycle.is_empty() {
        out.push(|| {
            let mut list: Vec<String> = cycle
                .iter()
                .take(MAX_CYCLE_NODES)
                .map(usize::to_string)
                .collect();
            if cycle.len() > MAX_CYCLE_NODES {
                list.push(format!("and {} more", cycle.len() - MAX_CYCLE_NODES));
            }
            Diagnostic::error(format!(
                "the edges form a cycle through node{} {}",
                if cycle.len() == 1 { "" } else { "s" },
                list.join(", ")
            ))
            .at_field(format!("{prefix}edges"))
        })?;
    }
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(text: &str) -> PlanSpec {
        parse(text).unwrap()
    }

    #[test]
    fn the_parse_reports_an_unknown_field_with_its_place() {
        let why =
            parse("{\"name\":\"x\",\n\"nodes\":[{\"stage\":\"s\",\"colour\":1}]}").unwrap_err();
        assert_eq!(why.len(), 1);
        assert_eq!(why[0].severity, Severity::Error);
        assert!(why[0].message.contains("unknown field `colour`"), "{why:?}");
        assert!(why[0].message.contains("line 2"), "{why:?}");
        assert!(parse("[]").is_err());
    }

    /// serde quotes an unexpected string whole, each U+007F as `\u{7f}`:
    /// 12.6 MB of message for a 2 MiB buffer before. The refusal keeps the
    /// start of the message and its end, which says what was expected and
    /// where.
    #[test]
    fn a_parse_refusal_keeps_the_start_and_end_of_a_long_message() {
        let text = format!(
            "{{\"name\":\"x\",\"nodes\":\"{}\"}}",
            "\u{7f}".repeat(crate::gui::types::MAX_FILE_BYTES - 32)
        );
        let why = parse(&text).unwrap_err();
        assert_eq!(why.len(), 1);
        let message = &why[0].message;
        assert!(message.len() <= MAX_MESSAGE_BYTES + 64, "{}", message.len());
        assert!(
            message.starts_with("not a PlanSpec: invalid type: string \"\\u{7f}\\u{7f}"),
            "{message}"
        );
        assert!(message.contains(" bytes left out ...] "), "{message}");
        assert!(
            message.contains("\", expected a sequence at line 1 column "),
            "{message}"
        );
    }

    #[test]
    fn a_short_message_is_kept_whole_and_a_long_one_cut_on_character_boundaries() {
        assert_eq!(bounded(&"short"), "short");
        let exact = "x".repeat(MAX_MESSAGE_BYTES);
        assert_eq!(bounded(&exact), exact);
        // Two-byte characters, the cut falling inside one at each end.
        let long = format!("a{}b", "é".repeat(MAX_MESSAGE_BYTES));
        let cut = bounded(&long);
        let (head, rest) = cut.split_once(" [... ").unwrap();
        let (note, tail) = rest.split_once(" ...] ").unwrap();
        assert_eq!(head, format!("a{}", "é".repeat(255)));
        assert_eq!(tail, format!("{}b", "é".repeat(255)));
        let left_out: usize = note
            .strip_suffix(" bytes left out")
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(head.len() + left_out + tail.len(), long.len());
    }

    #[test]
    fn a_sound_plan_has_no_diagnostic() {
        let s = spec(
            r#"{"name":"ok","nodes":[{"stage":"a"},{"stage":"b"}],"edges":[[0,1]],
               "condition_gates":[{"condition":0,"target":1,"when":true}],
               "expansions":[{"parent":0,"template":{"name":"t","nodes":[{"stage":"c"}]}}]}"#,
        );
        assert_eq!(check(&s), []);
    }

    #[test]
    fn every_bad_index_and_empty_stage_is_reported_at_once() {
        let s = spec(
            r#"{"name":"bad","nodes":[{"stage":"a"},{"stage":" "}],
               "edges":[[0,1],[0,7],[1,1]],
               "condition_gates":[{"condition":5,"target":1,"when":false}],
               "expansions":[{"parent":9,"template":{"name":"t","nodes":[{"stage":""}],"edges":[[0,3]]}}]}"#,
        );
        let diagnostics = check(&s);
        let got: Vec<(Option<u64>, Option<&str>)> = diagnostics
            .iter()
            .map(|d| (d.node, d.field.as_deref()))
            .collect();
        assert_eq!(
            got,
            [
                (Some(1), Some("stage")),
                (None, Some("edges[1]")),
                (Some(1), Some("edges[2]")),
                (None, Some("condition_gates[0].condition")),
                (None, Some("expansions[0].parent")),
                (None, Some("expansions[0].template.nodes[0].stage")),
                (None, Some("expansions[0].template.edges[0]")),
            ]
        );
    }

    /// A plan of `edges` edges `[0,0]` and no node: two problems each.
    fn bad_edges(edges: usize) -> PlanSpec {
        let list = vec!["[0,0]"; edges].join(",");
        spec(&format!(
            "{{\"name\":\"many\",\"nodes\":[],\"edges\":[{list}]}}"
        ))
    }

    /// `depth` templates, each the only expansion of the one above, and
    /// `inner` the innermost one.
    fn nested(depth: usize, inner: &str) -> String {
        let mut text = inner.to_string();
        for _ in 0..depth {
            text = format!(
                "{{\"name\":\"t\",\"nodes\":[{{\"stage\":\"s\"}}],\"expansions\":[{{\"parent\":0,\"template\":{text}}}]}}"
            );
        }
        text
    }

    #[test]
    fn diagnostics_stop_at_the_cap_with_one_saying_so() {
        let d = check(&bad_edges(40_000));
        assert_eq!(d.len(), MAX_DIAGNOSTICS + 1);
        assert!(
            d[MAX_DIAGNOSTICS]
                .message
                .starts_with("only the first 1000"),
            "{d:?}"
        );
        assert_eq!(d[MAX_DIAGNOSTICS].severity, Severity::Error);
        // Exactly at the cap: nothing was left out, so nothing says so.
        let d = check(&bad_edges(MAX_DIAGNOSTICS / 2));
        assert_eq!(d.len(), MAX_DIAGNOSTICS);
        assert!(!d.iter().any(|d| d.message.starts_with("only the first")));
        // Any list is cut the same way.
        assert_eq!(capped(check(&bad_edges(10))).len(), 20);
        let long = capped(vec![Diagnostic::warning("w"); 5000]);
        assert_eq!(long.len(), MAX_DIAGNOSTICS + 1);
        assert!(long[MAX_DIAGNOSTICS].message.starts_with("only the first"));
        assert_eq!(long[MAX_DIAGNOSTICS].severity, Severity::Warning);
    }

    #[test]
    fn templates_are_followed_to_a_fixed_depth_and_name_their_path_once() {
        // The bad edge is in the template MAX_TEMPLATE_DEPTH down: found,
        // with its path in the field and not in the message.
        let at = spec(&nested(
            MAX_TEMPLATE_DEPTH,
            r#"{"name":"in","nodes":[],"edges":[[0,0]]}"#,
        ));
        let d = check(&at);
        assert_eq!(d.len(), 2, "{d:?}");
        let field = d[0].field.as_deref().unwrap();
        assert_eq!(
            field.matches("expansions[0].template.").count(),
            MAX_TEMPLATE_DEPTH
        );
        assert!(field.ends_with("template.edges[0]"), "{field}");
        assert!(!d[0].message.contains("expansions"), "{}", d[0].message);
        assert!(
            d[0].message.contains("the template has 0 nodes"),
            "{}",
            d[0].message
        );

        // One level deeper, and 40 deep with 40 000 bad edges at the bottom:
        // one diagnostic, at the template past the limit, whose path is as
        // long as the limit allows.
        for depth in [MAX_TEMPLATE_DEPTH + 2, 40] {
            let edges = vec!["[0,0]"; 40_000].join(",");
            let inner = format!("{{\"name\":\"in\",\"nodes\":[],\"edges\":[{edges}]}}");
            let d = check(&spec(&nested(depth, &inner)));
            assert_eq!(d.len(), 1, "{depth}: {d:?}");
            assert!(d[0].message.contains("not checked"), "{d:?}");
            let field = d[0].field.as_deref().unwrap();
            assert_eq!(
                field.matches("expansions[0]").count(),
                MAX_TEMPLATE_DEPTH + 1
            );
            assert!(d[0].message.len() + field.len() < 400, "{d:?}");
        }
    }

    #[test]
    fn a_long_cycle_names_its_first_nodes_and_counts_the_rest() {
        let nodes = vec![r#"{"stage":"s"}"#; 500].join(",");
        let ring: Vec<String> = (0..500)
            .map(|i| format!("[{i},{}]", (i + 1) % 500))
            .collect();
        let s = spec(&format!(
            "{{\"name\":\"ring\",\"nodes\":[{nodes}],\"edges\":[{}]}}",
            ring.join(",")
        ));
        let d = check(&s);
        assert_eq!(d.len(), 1, "{d:?}");
        assert!(
            d[0].message.ends_with("nodes 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, and 480 more"),
            "{}",
            d[0].message
        );
    }

    #[test]
    fn a_cycle_names_its_nodes() {
        let s = spec(
            r#"{"name":"c","nodes":[{"stage":"a"},{"stage":"b"},{"stage":"c"}],"edges":[[0,1],[1,2],[2,1]]}"#,
        );
        let d = check(&s);
        assert_eq!(d.len(), 1, "{d:?}");
        assert_eq!(d[0].field.as_deref(), Some("edges"));
        assert!(d[0].message.ends_with("nodes 1, 2"), "{}", d[0].message);
    }
}
