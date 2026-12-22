// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The structural check the editor runs on every edit (docs/GUI.md §3,
//! Check): the in-process serde parse, which refuses an unknown field or a
//! wrong type, then the indices and stage names a parse cannot judge.
//!
//! It is fast and needs no cookbooks, so it is not the authority: only
//! `<cli> plan check` knows whether every stage exists and every kind
//! matches. A plan with no structural diagnostic can still be refused there.

use blut::framework::plan_spec::PlanSpec;

use crate::gui::types::Diagnostic;

/// Parse `text` as a PlanSpec. A refusal is one diagnostic with serde's
/// message and its line and column.
pub fn parse(text: &str) -> Result<PlanSpec, Vec<Diagnostic>> {
    // serde's message already ends "at line L column C".
    serde_json::from_str::<PlanSpec>(text)
        .map_err(|e| vec![Diagnostic::error(format!("not a PlanSpec: {e}"))])
}

/// Every structural problem of `spec`, at once: an empty stage name, and an
/// edge, condition gate or expansion that names a node the plan does not
/// have, in the plan and in each expansion's template; and a cycle among the
/// data edges.
pub fn check(spec: &PlanSpec) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    check_into(spec, "", &mut out);
    out
}

/// `check`, for the plan at field path `prefix` (empty for the top level,
/// `expansions[0].template.` inside a template). A top-level node is pinned
/// by its index; a template's node, whose index means nothing in the plan,
/// by its field path.
fn check_into(spec: &PlanSpec, prefix: &str, out: &mut Vec<Diagnostic>) {
    let n = spec.nodes.len();
    let top = prefix.is_empty();
    let has = |i: u32| (i as usize) < n;
    let plural = if n == 1 { "" } else { "s" };

    for (i, node) in spec.nodes.iter().enumerate() {
        if node.stage.trim().is_empty() {
            let d = Diagnostic::error(format!("{prefix}node {i} names no stage"));
            out.push(if top {
                d.at_node(i as u64).at_field("stage")
            } else {
                d.at_field(format!("{prefix}nodes[{i}].stage"))
            });
        }
    }
    for (k, &(from, to)) in spec.edges.iter().enumerate() {
        let field = format!("{prefix}edges[{k}]");
        for end in [from, to] {
            if !has(end) {
                out.push(
                    Diagnostic::error(format!(
                        "{prefix}edge {k} ({from} -> {to}) names node {end}, but the plan has {n} node{plural}"
                    ))
                    .at_field(field.clone()),
                );
            }
        }
        if from == to && has(from) {
            let d = Diagnostic::error(format!("{prefix}edge {k} leads from node {from} to itself"))
                .at_field(field);
            out.push(if top { d.at_node(u64::from(from)) } else { d });
        }
    }
    for (k, gate) in spec.condition_gates.iter().enumerate() {
        for (what, end) in [("condition", gate.condition), ("target", gate.target)] {
            if !has(end) {
                out.push(
                    Diagnostic::error(format!(
                        "{prefix}condition gate {k} names node {end} as its {what}, but the plan has {n} node{plural}"
                    ))
                    .at_field(format!("{prefix}condition_gates[{k}].{what}")),
                );
            }
        }
    }
    for (k, map) in spec.expansions.iter().enumerate() {
        if !has(map.parent) {
            out.push(
                Diagnostic::error(format!(
                    "{prefix}expansion {k} maps over node {}, but the plan has {n} node{plural}",
                    map.parent
                ))
                .at_field(format!("{prefix}expansions[{k}].parent")),
            );
        }
        check_into(
            &map.template,
            &format!("{prefix}expansions[{k}].template."),
            out,
        );
    }
    let cycle = super::layout::cyclic_nodes(n, spec.edges.iter().copied());
    if !cycle.is_empty() {
        let list: Vec<String> = cycle.iter().map(usize::to_string).collect();
        out.push(
            Diagnostic::error(format!(
                "{prefix}the edges form a cycle through node{} {}",
                if cycle.len() == 1 { "" } else { "s" },
                list.join(", ")
            ))
            .at_field(format!("{prefix}edges")),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::types::Severity;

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
