// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The machine-output contract (docs/CLI.md, "Output for scripts"), held to
//! the whole clap tree:
//!
//! - every leaf is in [`CASES`] or [`NOT_RUN`] (it takes `--json`) or in
//!   [`NO_JSON`] (it does not, and why), so a new command is classified
//!   before it ships;
//! - every case runs `blut <words>` in a child process against a scratch
//!   state (HOME, every BLUT, LAMU and XDG directory in a temp dir, the
//!   environment cleared, containment off, no GPU, no systemd), and its
//!   stdout must be exactly one JSON object whose `schema` is
//!   `blut.<noun>/v<major>` (or, for a stream, JSON lines that each carry
//!   one);
//! - a parse error under `--json` is one `blut.error/v1` object too;
//! - the pubkey line and fingerprint `blut p2p keys generate`, `show` and
//!   `rotate` print, in JSON and in text, are what `blut p2p peers rotate`
//!   takes on another machine.
//!
//! A case that cannot succeed in an empty state still runs: its stdout must
//! be the one `blut.error/v1` object. What such a command prints on success
//! goes through [`super::json_out`], which takes the schema as an argument
//! or refuses a value without one.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::Path;

/// One leaf of the command tree.
#[derive(Debug)]
struct Leaf {
    /// The words after `blut`.
    path: String,
    /// Whether it (or a command above it) declares its own `--json`.
    json: bool,
}

/// Every leaf of the parsed tree, the `exp arm` verbs that parse their own
/// flags included.
fn leaves() -> Vec<Leaf> {
    fn own(cmd: &clap::Command) -> bool {
        cmd.get_arguments()
            .any(|a| a.get_id() == "json" && !a.is_global_set())
    }
    fn walk(
        cmd: &clap::Command,
        path: &mut Vec<String>,
        json: bool,
        deferred: &[clap::Command],
        out: &mut Vec<Leaf>,
    ) {
        let json = json || own(cmd);
        let subs: Vec<&clap::Command> = cmd
            .get_subcommands()
            .filter(|s| s.get_name() != "help")
            .collect();
        if subs.is_empty() {
            let json = if path.len() == 3 && path[0] == "exp" && path[1] == "arm" {
                let verb = deferred
                    .iter()
                    .find(|d| d.get_name() == path[2])
                    .unwrap_or_else(|| panic!("no deferred flags for `exp arm {}`", path[2]));
                own(verb)
            } else {
                json
            };
            out.push(Leaf {
                path: path.join(" "),
                json,
            });
        }
        for sub in subs {
            path.push(sub.get_name().to_string());
            walk(sub, path, json, deferred, out);
            path.pop();
        }
    }
    let mut cmd = super::command();
    cmd.build();
    let deferred = super::exp::deferred_arm_commands();
    let mut out = Vec::new();
    walk(&cmd, &mut Vec::new(), false, &deferred, &mut out);
    out
}

/// What a case's stdout must be.
#[derive(Debug, Clone, Copy)]
enum Expect {
    /// Exit 0 and one object of this schema.
    Ok(&'static str),
    /// A non-zero exit and one `blut.error/v1` object: the case needs state
    /// the scratch setup does not make.
    Fails,
    /// A non-zero exit and one object of this schema: a run that did not
    /// start says so in its run result, a check in its findings.
    FailsWith(&'static str),
    /// Exit 0 and at least one JSON line, each of this schema.
    Lines(&'static str),
    /// The run result of a run command: the last line of stdout, exit 0.
    RunResult,
    /// One object of this schema, whatever the exit: the outcome depends
    /// on the machine (a failed doctor check exits 1 with its report).
    Either(&'static str),
}

/// A leaf that takes `--json`, the words to run (placeholders `{dir}`,
/// `{job}`, `{spec}`, `{data}` and `{fp}` are filled in) and what to expect.
/// The cases run in this order, in one scratch state.
type Case = (&'static str, &'static [&'static str], Expect);

const ERROR: &str = "blut.error/v1";
const RUN_RESULT: &str = super::json_out::RUN_RESULT_SCHEMA;

/// Every leaf with `--json`, in the order they run. Leaves of the `p2p` and
/// `cloud` features are skipped when the feature is off.
const CASES: &[Case] = &[
    // ── Daily ──
    (
        "run",
        &["run", "--json", "--", "sh", "-c", "echo ok"],
        Expect::RunResult,
    ),
    ("jobs", &["jobs", "--json"], Expect::Ok("blut.jobs/v1")),
    (
        "jobs",
        &["jobs", "--id", "{job}", "--json"],
        Expect::Ok("blut.job/v1"),
    ),
    (
        "logs",
        &["logs", "{job}", "--json"],
        Expect::Lines("blut.log-line/v1"),
    ),
    (
        "status",
        &["status", "--json"],
        Expect::Ok("blut.status/v1"),
    ),
    ("pause", &["pause", "{job}", "--json"], Expect::Fails),
    ("resume", &["resume", "{job}", "--json"], Expect::Fails),
    (
        "cancel",
        &["cancel", "{job}", "--json"],
        Expect::Ok("blut.cancel-result/v1"),
    ),
    // ── Work ──
    (
        "recipe list",
        &["recipe", "list", "--json"],
        Expect::Ok("blut.recipes/v1"),
    ),
    (
        "recipe show",
        &["recipe", "show", "no-such-recipe", "--json"],
        Expect::Fails,
    ),
    (
        "recipe declare",
        &["recipe", "declare", "{spec}", "--run", "--json"],
        Expect::RunResult,
    ),
    (
        "recipe run",
        &["recipe", "run", "no-such-recipe", "--json"],
        Expect::FailsWith(RUN_RESULT),
    ),
    (
        "recipe partition define",
        &[
            "recipe",
            "partition",
            "define",
            "no-such-recipe",
            "p",
            "--dim",
            "a=1",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "recipe partition list",
        &["recipe", "partition", "list", "--json"],
        Expect::Ok("blut.partitions/v1"),
    ),
    (
        "recipe partition status",
        &[
            "recipe",
            "partition",
            "status",
            "no-such-recipe",
            "p",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "recipe partition backfill",
        &[
            "recipe",
            "partition",
            "backfill",
            "no-such-recipe",
            "p",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "plan check",
        &["plan", "check", "{spec}", "--json"],
        Expect::Ok("blut.plan-check/v1"),
    ),
    (
        "plan inspect",
        &["plan", "inspect", "no-such-recipe", "--json"],
        Expect::Fails,
    ),
    (
        "plan run",
        &["plan", "run", "{spec}", "--json"],
        Expect::RunResult,
    ),
    (
        "plan resume",
        &["plan", "resume", "{job}", "--json"],
        Expect::RunResult,
    ),
    (
        "plan publish",
        &["plan", "publish", "{spec}", "--json"],
        Expect::Ok("blut.plan-publish-result/v1"),
    ),
    (
        "plan promote",
        &["plan", "promote", "{fp}", "registry://plan@prod", "--json"],
        Expect::Ok("blut.plan-promote-result/v1"),
    ),
    (
        "plan history",
        &["plan", "history", "registry://plan@prod", "--json"],
        Expect::Ok("blut.plan-history/v1"),
    ),
    (
        "plan rollback",
        &["plan", "rollback", "registry://plan@prod", "--json"],
        Expect::Fails,
    ),
    (
        "exp ledger list",
        &["exp", "ledger", "list", "--json"],
        Expect::Ok("blut.ledger-runs/v1"),
    ),
    (
        "exp ledger show",
        &["exp", "ledger", "show", "no-such-run", "--json"],
        Expect::Fails,
    ),
    (
        "exp ledger mark-canonical",
        &[
            "exp",
            "ledger",
            "mark-canonical",
            "no-such-run",
            "--reason",
            "r",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "exp ledger gc",
        &["exp", "ledger", "gc", "--json"],
        Expect::Ok("blut.ledger-gc-result/v1"),
    ),
    (
        "exp ledger compare",
        &[
            "exp", "ledger", "compare", "e", "a", "b", "--metric", "m", "--json",
        ],
        Expect::Fails,
    ),
    (
        "exp ledger verify",
        &["exp", "ledger", "verify", "--json"],
        Expect::Ok("blut.ledger-verify/v1"),
    ),
    (
        "exp list",
        &["exp", "list", "--json"],
        Expect::Ok("blut.exp-list/v1"),
    ),
    (
        "exp reconcile",
        &["exp", "reconcile", "--json"],
        Expect::Ok("blut.exp-reconcile/v1"),
    ),
    (
        "exp resume",
        &["exp", "resume", "--all", "--json"],
        Expect::Fails,
    ),
    (
        "exp init",
        &[
            "exp",
            "init",
            "e",
            "--script",
            "train.py",
            "--score",
            "score.py:score",
            "--metric",
            "loss:lower:0.01",
            "--json",
        ],
        Expect::Ok("blut.exp-init/v1"),
    ),
    (
        "exp arm new",
        &[
            "exp",
            "arm",
            "new",
            "e",
            "a",
            "--from",
            "defaults",
            "--hypothesis",
            "h",
            "--json",
        ],
        Expect::FailsWith("blut.arm-new/v1"),
    ),
    (
        "exp arm list",
        &["exp", "arm", "list", "e", "--json"],
        Expect::Ok("blut.arm-list/v1"),
    ),
    (
        "exp arm show",
        &["exp", "arm", "show", "e", "a", "--json"],
        Expect::Ok("blut.arm-show/v1"),
    ),
    (
        "exp arm diff",
        &["exp", "arm", "diff", "e", "a", "--json"],
        Expect::Ok("blut.arm-diff/v1"),
    ),
    (
        "exp arm check",
        &["exp", "arm", "check", "e", "a", "--json"],
        Expect::FailsWith("blut.arm-resolved/v1"),
    ),
    (
        "exp arm rebase",
        &["exp", "arm", "rebase", "e", "a", "--json"],
        Expect::Ok("blut.arm-new/v1"),
    ),
    (
        "exp arm park",
        &["exp", "arm", "park", "e", "a", "--reason", "r", "--json"],
        Expect::Ok("blut.arm-state-result/v1"),
    ),
    (
        "exp arm revive",
        &["exp", "arm", "revive", "e", "a", "--reason", "r", "--json"],
        Expect::Ok("blut.arm-state-result/v1"),
    ),
    (
        "exp arm sweep",
        &[
            "exp",
            "arm",
            "sweep",
            "e",
            "--hypothesis",
            "h",
            "--sweep",
            "k=1,2",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "exp arm import",
        &[
            "exp",
            "arm",
            "import",
            "e",
            "b",
            "--hpo",
            "{job}",
            "--hypothesis",
            "h",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "exp trial plan",
        &["exp", "trial", "plan", "e", "e.a.s0", "--json"],
        Expect::Fails,
    ),
    (
        "exp submit",
        &["exp", "submit", "e", "a", "--no-follow", "--json"],
        Expect::Fails,
    ),
    (
        "exp approve",
        &["exp", "approve", "e", "--all", "--json"],
        Expect::Fails,
    ),
    (
        "exp cancel",
        &["exp", "cancel", "e", "--json"],
        Expect::Ok("blut.exp-cancel-result/v1"),
    ),
    (
        "exp pause",
        &["exp", "pause", "e", "--json"],
        Expect::Ok("blut.exp-pause-result/v1"),
    ),
    (
        "exp unpause",
        &["exp", "unpause", "e", "--json"],
        Expect::Ok("blut.exp-unpause-result/v1"),
    ),
    (
        "exp champion set",
        &[
            "exp", "champion", "set", "e", "--train", "--reason", "r", "--json",
        ],
        Expect::Fails,
    ),
    (
        "exp champion rescore",
        &["exp", "champion", "rescore", "e", "--json"],
        Expect::Fails,
    ),
    (
        "exp champion replicate",
        &[
            "exp",
            "champion",
            "replicate",
            "e",
            "--seeds",
            "1",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "exp champion show",
        &["exp", "champion", "show", "e", "--json"],
        Expect::Ok("blut.exp-champion/v1"),
    ),
    ("exp use", &["exp", "use", "e", "--json"], Expect::Fails),
    (
        "exp promote",
        &["exp", "promote", "e", "a", "--reason", "r", "--json"],
        Expect::Fails,
    ),
    (
        "exp reject",
        &["exp", "reject", "e", "a", "--reason", "r", "--json"],
        Expect::Fails,
    ),
    (
        "exp rollback",
        &["exp", "rollback", "e", "--reason", "r", "--json"],
        Expect::Fails,
    ),
    ("exp card", &["exp", "card", "e", "--json"], Expect::Fails),
    (
        "exp verdict",
        &["exp", "verdict", "e", "a", "--json"],
        Expect::Fails,
    ),
    (
        "exp score",
        &["exp", "score", "e", "--job", "{job}", "--json"],
        Expect::Fails,
    ),
    (
        "exp board",
        &["exp", "board", "e", "--json"],
        Expect::Ok("blut.exp-board/v1"),
    ),
    (
        "exp curves",
        &["exp", "curves", "e", "a", "--json"],
        Expect::Ok("blut.exp-curves/v1"),
    ),
    (
        "exp arm kill",
        &["exp", "arm", "kill", "e", "a", "--reason", "r", "--json"],
        Expect::Ok("blut.arm-state-result/v1"),
    ),
    (
        "exp link",
        &[
            "exp",
            "link",
            "--run-uid",
            "no-such-run",
            "--sink",
            "s",
            "--sink-kind",
            "k",
            "--external-id",
            "x",
            "--json",
        ],
        Expect::Ok("blut.exp-link-result/v1"),
    ),
    (
        "hpo run",
        &["hpo", "run", "no-such-recipe", "--json"],
        Expect::FailsWith(RUN_RESULT),
    ),
    ("hpo show", &["hpo", "show", "--json"], Expect::Fails),
    ("hpo best", &["hpo", "best", "--json"], Expect::Fails),
    (
        "study run",
        &["study", "run", "{dir}/no-such-study.toml", "--json"],
        Expect::Fails,
    ),
    (
        "study report",
        &[
            "study",
            "report",
            "{job}",
            "--spec",
            "{dir}/no-such-study.toml",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "cookbook list",
        &["cookbook", "list", "--json"],
        Expect::Ok("blut.cookbooks/v1"),
    ),
    (
        "cookbook show",
        &["cookbook", "show", "commands", "--json"],
        Expect::Ok("blut.cookbook/v1"),
    ),
    (
        "cookbook check",
        &["cookbook", "check", "{dir}", "--json"],
        Expect::FailsWith("blut.cookbook-check/v1"),
    ),
    (
        "cookbook add",
        &["cookbook", "add", "{dir}/no-such-cookbook", "--json"],
        Expect::Fails,
    ),
    (
        "cookbook update",
        &["cookbook", "update", "no-such-cookbook", "--json"],
        Expect::Fails,
    ),
    (
        "cookbook remove",
        &["cookbook", "remove", "no-such-cookbook", "--json"],
        Expect::Fails,
    ),
    (
        "cookbook run",
        &["cookbook", "run", "no-such-cookbook.node", "--json"],
        Expect::FailsWith(RUN_RESULT),
    ),
    (
        "catalog export",
        &["catalog", "export", "--json"],
        Expect::Ok("blut.catalog/v1"),
    ),
    (
        "catalog check",
        &["catalog", "check", "--json"],
        Expect::Ok("blut.catalog-check/v1"),
    ),
    (
        "catalog errors",
        &["catalog", "errors", "--json"],
        Expect::Ok("blut.error-domains/v1"),
    ),
    (
        "catalog connectors",
        &["catalog", "connectors", "--json"],
        Expect::Ok("blut.connectors/v1"),
    ),
    // ── Results ──
    (
        "compare",
        &["compare", "{job}", "{job}", "--json"],
        Expect::Ok("blut.compare/v1"),
    ),
    (
        "compare",
        &["compare", "--by", "lineage", "{job}", "{job}", "--json"],
        Expect::Ok("blut.lineage-diff/v1"),
    ),
    (
        "compare",
        &["compare", "--by", "recipe", "no-such-recipe", "--json"],
        Expect::Fails,
    ),
    ("results", &["results", "{job}", "--json"], Expect::Fails),
    (
        "results",
        &["results", "{job}", "--checks", "--json"],
        Expect::Ok("blut.results-checks/v1"),
    ),
    (
        "results",
        &["results", "{job}", "--errors", "--json"],
        Expect::Ok("blut.results-errors/v1"),
    ),
    (
        "dag",
        &["dag", "{job}", "--json"],
        Expect::Ok("blut.dag/v1"),
    ),
    (
        "lineage show",
        &["lineage", "show", "{job}", "--json"],
        Expect::Ok("blut.lineage/v1"),
    ),
    (
        "lineage trace",
        &["lineage", "trace", "abcdef", "--json"],
        Expect::Fails,
    ),
    (
        "lineage graph",
        &["lineage", "graph", "abcdef", "--json"],
        Expect::Fails,
    ),
    (
        "lineage card",
        &["lineage", "card", "abcdef", "--json"],
        Expect::Fails,
    ),
    (
        "lineage resolve",
        &["lineage", "resolve", "run://no-such@x", "--json"],
        Expect::Fails,
    ),
    (
        "lineage reindex",
        &["lineage", "reindex", "--json"],
        Expect::Ok("blut.lineage-reindex-result/v1"),
    ),
    (
        "lineage freshness",
        &["lineage", "freshness", "{job}", "--json"],
        Expect::Ok("blut.lineage-freshness/v1"),
    ),
    (
        "export names",
        &["export", "names", "--json"],
        Expect::Ok("blut.export-names/v1"),
    ),
    (
        "model register",
        &[
            "model",
            "register",
            "0000000000000000000000000000000000000000000000000000000000000000",
            "m",
            "--json",
        ],
        Expect::Ok("blut.model-register-result/v1"),
    ),
    (
        "model promote",
        &[
            "model",
            "promote",
            "0000000000000000000000000000000000000000000000000000000000000000",
            "model://m@dev",
            "--json",
        ],
        Expect::Ok("blut.model-promote-result/v1"),
    ),
    (
        "model resolve",
        &["model", "resolve", "model://m@dev", "--json"],
        Expect::Ok("blut.model-resolve/v1"),
    ),
    (
        "model history",
        &["model", "history", "model://m@dev", "--json"],
        Expect::Ok("blut.model-history/v1"),
    ),
    (
        "model list",
        &["model", "list", "--json"],
        Expect::Ok("blut.models/v1"),
    ),
    (
        "model show",
        &["model", "show", "model://m@dev", "--json"],
        Expect::Ok("blut.model/v1"),
    ),
    (
        "model rollback",
        &["model", "rollback", "model://m@dev", "--json"],
        Expect::Fails,
    ),
    (
        "artifact ls",
        &["artifact", "ls", "{job}", "--json"],
        Expect::Ok("blut.artifacts/v1"),
    ),
    (
        "artifact inspect",
        &["artifact", "inspect", "abcdef", "--json"],
        Expect::Fails,
    ),
    (
        "dataset ingest add",
        &["dataset", "ingest", "add", "d", "{data}", "--json"],
        Expect::Ok("blut.dataset-add-result/v1"),
    ),
    (
        "dataset ingest list",
        &["dataset", "ingest", "list", "--json"],
        Expect::Ok("blut.datasets/v1"),
    ),
    (
        "dataset ingest show",
        &["dataset", "ingest", "show", "d", "--json"],
        Expect::Ok("blut.dataset/v1"),
    ),
    (
        "dataset pin",
        &["dataset", "pin", "d", "dataset://d@v1", "--json"],
        Expect::Ok("blut.dataset-pin-result/v1"),
    ),
    (
        "dataset resolve",
        &["dataset", "resolve", "dataset://d@v1", "--json"],
        Expect::Ok("blut.dataset-binding/v1"),
    ),
    (
        "dataset licences",
        &["dataset", "licences", "d", "--json"],
        Expect::Ok("blut.dataset-licences/v1"),
    ),
    (
        "dataset catalog rebuild",
        &["dataset", "catalog", "rebuild", "--json"],
        Expect::Ok("blut.catalog-rebuild-result/v1"),
    ),
    (
        "dataset catalog search",
        &["dataset", "catalog", "search", "kind:jsonl", "--json"],
        Expect::Ok("blut.catalog-search/v1"),
    ),
    (
        "dataset catalog show",
        &["dataset", "catalog", "show", "d", "--json"],
        Expect::Ok("blut.catalog-entry/v1"),
    ),
    (
        "dataset catalog tag",
        &["dataset", "catalog", "tag", "d", "t", "--json"],
        Expect::Ok("blut.catalog-tag-result/v1"),
    ),
    (
        "dataset ingest rm",
        &["dataset", "ingest", "rm", "d", "--json"],
        Expect::Fails,
    ),
    // ── Queue ──
    (
        "queue status",
        &["queue", "status", "--json"],
        Expect::Ok("blut.queue/v1"),
    ),
    (
        "queue estimate",
        &["queue", "estimate", "--json"],
        Expect::Ok("blut.queue-estimate/v1"),
    ),
    (
        "queue history",
        &["queue", "history", "--json"],
        Expect::Ok("blut.queue-history/v1"),
    ),
    (
        "queue pools",
        &["queue", "pools", "--json"],
        Expect::Ok("blut.queue-pools/v1"),
    ),
    (
        "queue gc",
        &["queue", "gc", "--dry-run", "--json"],
        Expect::Ok("blut.queue-gc-result/v1"),
    ),
    (
        "queue rules",
        &["queue", "rules", "--json"],
        Expect::Ok("blut.queue-rules/v1"),
    ),
    (
        "queue rules",
        &["queue", "rules", "--explain", "--json"],
        Expect::Ok("blut.queue-rules-check/v1"),
    ),
    (
        "queue hosts",
        &["queue", "hosts", "--json"],
        Expect::Ok("blut.queue-hosts/v1"),
    ),
    (
        "queue recover",
        &["queue", "recover", "--dry-run", "--json"],
        Expect::Ok("blut.queue-recover/v1"),
    ),
    (
        "queue footprint list",
        &["queue", "footprint", "list", "--json"],
        Expect::Ok("blut.footprints/v1"),
    ),
    (
        "queue footprint forget",
        &["queue", "footprint", "forget", "no-such-key", "--json"],
        Expect::Ok("blut.footprint-forget-result/v1"),
    ),
    (
        "queue tick",
        &["queue", "tick", "--dry-run", "--json"],
        Expect::Ok("blut.queue-tick/v1"),
    ),
    (
        "queue simulate",
        &[
            "queue",
            "simulate",
            "--trace",
            "{dir}/no-such-trace.jsonl",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "queue prune-jobs",
        &["queue", "prune-jobs", "--dry-run", "--json"],
        Expect::Ok("blut.queue-prune-jobs/v1"),
    ),
    (
        "queue outside list",
        &["queue", "outside", "list", "--json"],
        Expect::Ok("blut.outside-jobs/v1"),
    ),
    (
        "node show",
        &["node", "show", "--json"],
        Expect::Ok("blut.node/v1"),
    ),
    (
        "node calibrate",
        &["node", "calibrate", "--runs", "1", "--json"],
        Expect::Ok("blut.node/v1"),
    ),
    (
        "cluster status",
        &["cluster", "status", "--json"],
        Expect::Fails,
    ),
    (
        "cluster leave",
        &["cluster", "leave", "--json"],
        Expect::Ok("blut.cluster-leave-result/v1"),
    ),
    (
        "p2p keys show",
        &["p2p", "keys", "show", "--json"],
        Expect::Fails,
    ),
    (
        "p2p keys generate",
        &[
            "p2p",
            "keys",
            "generate",
            "--key",
            "{dir}/peer.key",
            "--json",
        ],
        Expect::Ok("blut.peer-key/v1"),
    ),
    (
        "p2p keys show",
        &["p2p", "keys", "show", "--key", "{dir}/peer.key", "--json"],
        Expect::Ok("blut.peer-key/v1"),
    ),
    (
        "p2p keys rotate",
        &["p2p", "keys", "rotate", "--key", "{dir}/peer.key", "--json"],
        Expect::Ok("blut.key-rotation/v1"),
    ),
    (
        "p2p peers rotate",
        &[
            "p2p",
            "peers",
            "rotate",
            "00ff",
            "ff00",
            "--fingerprint",
            "00",
            "--json",
        ],
        Expect::Fails,
    ),
    (
        "p2p peers list",
        &["p2p", "peers", "list", "--json"],
        Expect::Ok("blut.peers/v1"),
    ),
    (
        "host show",
        &["host", "show", "--json"],
        Expect::Either("blut.host/v1"),
    ),
    (
        "host setup",
        &["host", "setup", "--json"],
        Expect::Either("blut.host-setup-plan/v1"),
    ),
    (
        "host presence show",
        &["host", "presence", "show", "--json"],
        Expect::Ok("blut.presence-show/v1"),
    ),
    (
        "host presence set",
        &["host", "presence", "set", "away", "--for", "1m", "--json"],
        Expect::Fails,
    ),
    (
        "host presence clear",
        &["host", "presence", "clear", "--json"],
        Expect::Ok("blut.presence-clear-result/v1"),
    ),
    (
        "host presence mode",
        &["host", "presence", "mode", "auto", "--json"],
        Expect::Fails,
    ),
    // ── Triggers ──
    (
        "schedule list",
        &["schedule", "list", "--json"],
        Expect::Ok("blut.schedules/v1"),
    ),
    (
        "schedule policy show",
        &["schedule", "policy", "show", "--json"],
        Expect::Ok("blut.policy/v1"),
    ),
    (
        "schedule policy enable",
        &["schedule", "policy", "enable", "--json"],
        Expect::Ok("blut.policy-result/v1"),
    ),
    (
        "schedule policy disable",
        &["schedule", "policy", "disable", "--json"],
        Expect::Ok("blut.policy-result/v1"),
    ),
    (
        "schedule sensor list",
        &["schedule", "sensor", "list", "--json"],
        Expect::Ok("blut.sensors/v1"),
    ),
    (
        "schedule sensor eval",
        &["schedule", "sensor", "eval", "no-such-sensor", "--json"],
        Expect::Fails,
    ),
    (
        "schedule sla check",
        &["schedule", "sla", "check", "--json"],
        Expect::Ok("blut.sla-check/v1"),
    ),
    // ── Setup ──
    ("init", &["init", "--json"], Expect::Ok("blut.init/v1")),
    (
        "doctor",
        &["doctor", "--json"],
        Expect::Either("blut.doctor/v1"),
    ),
    (
        "config path",
        &["config", "path", "--json"],
        Expect::Ok("blut.config-path/v1"),
    ),
    (
        "config show",
        &["config", "show", "--json"],
        Expect::Ok("blut.config/v1"),
    ),
    (
        "cache show",
        &["cache", "show", "--json"],
        Expect::Ok("blut.cache/v1"),
    ),
    (
        "cache stats",
        &["cache", "stats", "{job}", "--json"],
        Expect::Ok("blut.cache-stats/v1"),
    ),
    (
        "cache prune",
        &["cache", "prune", "--json"],
        Expect::Ok("blut.cache-prune-result/v1"),
    ),
];

/// Leaves without `--json`, and why.
const NO_JSON: &[(&str, &str)] = &[
    ("tui", "opens the terminal UI"),
    (
        "export why",
        "the box owner's diagnosis, in words; never a machine surface",
    ),
    (
        "export audit",
        "the box owner's diagnosis, in words; never a machine surface",
    ),
    ("export rejudge", "an owner act, one line per job"),
    ("export attest", "an owner act, one line per job"),
    ("export sweep", "an owner act, its counts in words"),
    ("export migrate", "an owner act, its counts in words"),
    ("export open-root add", "an owner act, one line"),
    ("export open-root rm", "an owner act, one line"),
    (
        "export open-root list",
        "the box owner's list, one root per line",
    ),
    (
        "queue view",
        "a view for a terminal; `queue status --json` prints its data",
    ),
    ("exp watch", "follows live trials on a terminal"),
    (
        "exp try",
        "runs `arm new`, `submit` and `watch`, which each take --json",
    ),
    (
        "exp trial run",
        "drives one trial for the unit that runs it, which reads its exit code",
    ),
    ("queue install-tick", "plumbing for the presence timer"),
    (
        "queue outside wait",
        "plumbing for the slot wrappers; prints nothing",
    ),
    (
        "queue outside run",
        "plumbing for the slot wrappers; prints nothing",
    ),
    (
        "queue outside end",
        "plumbing for the slot wrappers; prints nothing",
    ),
    (
        "queue trace export",
        "writes a trace file, JSON lines under blut.trace/v1",
    ),
    (
        "schedule daemon",
        "runs until stopped, launching the plans its triggers bind",
    ),
    (
        "cluster join",
        "joins a cluster, then serves it until stopped",
    ),
    ("p2p serve", "serves until stopped"),
    (
        "p2p connect",
        "works for a coordinator until it disconnects",
    ),
    ("p2p node", "serves until stopped"),
    ("p2p peers trust", "not yet: it prints one line per change"),
    ("p2p peers remove", "not yet: it prints one line per change"),
    ("cloud smoke", "a self-test that prints its steps"),
    ("cloud worker", "works a cloud queue until stopped"),
    ("cloud queue", "not yet: it prints one line per change"),
    ("completions", "prints a shell script"),
    ("man", "writes man pages"),
    (
        "node-exec",
        "internal: runs one node of a job for the executor",
    ),
];

/// Leaves with `--json` that this walk does not run, and why. Each prints
/// through `json_out`, which refuses an object without a schema.
const NOT_RUN: &[(&str, &str)] = &[
    ("queue install-recovery", "writes a systemd user unit"),
    ("schedule install", "installs a systemd timer"),
    ("schedule uninstall", "runs systemctl"),
    ("update", "asks the package registry over the network"),
];

/// The top-level commands that exist only with a feature on.
fn feature_off(path: &str) -> bool {
    let top = path.split(' ').next().unwrap_or_default();
    (!cfg!(feature = "p2p") && matches!(top, "p2p" | "cluster"))
        || (!cfg!(feature = "cloud") && top == "cloud")
}

#[test]
fn every_leaf_is_classified_once() {
    let leaves = leaves();
    let by_path: BTreeMap<&str, &Leaf> = leaves.iter().map(|l| (l.path.as_str(), l)).collect();
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    let mut problems = Vec::new();
    let classified = CASES
        .iter()
        .map(|(path, _, _)| (*path, "CASES"))
        .chain(NOT_RUN.iter().map(|(path, _)| (*path, "NOT_RUN")))
        .chain(NO_JSON.iter().map(|(path, _)| (*path, "NO_JSON")));
    for (path, table) in classified {
        if let Some(other) = seen.insert(path, table)
            && other != table
        {
            problems.push(format!("`{path}` is in both {other} and {table}"));
        }
        match by_path.get(path) {
            None if feature_off(path) => {}
            None => problems.push(format!("`{path}` in {table} is not a leaf")),
            Some(leaf) if leaf.json != (table != "NO_JSON") => problems.push(format!(
                "`{path}` is in {table} but {} --json",
                if leaf.json { "takes" } else { "has no" }
            )),
            Some(_) => {}
        }
    }
    for leaf in &leaves {
        if !seen.contains_key(leaf.path.as_str()) {
            problems.push(format!(
                "`{}` ({}) is in no table",
                leaf.path,
                if leaf.json { "--json" } else { "no --json" }
            ));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

// ── the child ─────────────────────────────────────────────────────────

const CHILD_ARGS_ENV: &str = "BLUT_JSON_SCHEMA_TEST_ARGS";
const BEGIN: &str = "JSON-SCHEMA-BEGIN";
const END: &str = "JSON-SCHEMA-END";

/// The child: run the CLI with the words in `CHILD_ARGS_ENV` between two
/// marker lines. A no-op in a normal test run.
#[test]
fn json_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let argv: Vec<std::ffi::OsString> = args.iter().map(Into::into).collect();
    println!("\n{BEGIN}");
    let result = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(super::run_from(crate::framework::Catalog::new(), args));
    // What `blut` itself prints for an error (`cli::run`).
    if let Err(error) = &result {
        let json = super::shared::current().json || super::shared::json_in_argv(&argv);
        let report = super::error_report::render(error, json);
        if let Some(stdout) = &report.stdout {
            println!("{stdout}");
        }
        if let Some(stderr) = &report.stderr {
            eprint!("{stderr}");
        }
    }
    println!("{END}");
    if let Err(error) = result {
        std::process::exit(super::exit_code_of(&error));
    }
}

/// A scratch state: every directory BLUT reads or writes, in a temp dir.
struct Sandbox {
    dir: tempfile::TempDir,
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        for sub in ["home", "tmp"] {
            std::fs::create_dir_all(dir.path().join(sub)).unwrap();
        }
        Self { dir }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    /// The child's whole environment: nothing of this process's but PATH.
    fn env(&self) -> Vec<(&'static str, std::ffi::OsString)> {
        let root = self.root();
        let mut env: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("HOME", root.join("home").into()),
            ("TMPDIR", root.join("tmp").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_CACHE_DIR", root.join("cache").into()),
            ("LAMU_TRAIN_POLICY", root.join("policy.toml").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("BLUT_EXP_DIR", root.join("experiments").into()),
            ("BLUT_CODE_DIR", root.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("BLUT_SYSTEMD_RUN", root.join("no-systemd-run").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("XDG_RUNTIME_DIR", root.join("xdg-runtime").into()),
            ("NO_COLOR", "1".into()),
        ];
        if let Some(path) = std::env::var_os("PATH") {
            env.push(("PATH", path));
        }
        // Under `cargo llvm-cov` the child writes its profile where the
        // parent's goes. Without it the child falls back to
        // `default_*.profraw` in its working directory, the project an
        // `exp arm` command snapshots, and the snapshot goes over its limit.
        if let Some(profile) = std::env::var_os("LLVM_PROFILE_FILE") {
            env.push(("LLVM_PROFILE_FILE", profile));
        }
        env
    }

    /// `blut <words>` in a child: its exit code, its stdout between the
    /// markers, and its stderr.
    fn blut(&self, words: &[String]) -> (i32, String, String) {
        let mut argv = vec!["blut".to_string()];
        argv.extend(words.iter().cloned());
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cli::json_schema_tests::json_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env_clear()
            .envs(self.env())
            .env(CHILD_ARGS_ENV, serde_json::to_string(&argv).unwrap())
            .current_dir(self.root())
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
        let body = stdout
            .split_once(&format!("\n{BEGIN}\n"))
            .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
            .map(|(body, _)| body.to_string())
            .unwrap_or_else(|| format!("(no markers)\n{stdout}"));
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.code().unwrap_or(-1), body, stderr)
    }
}

/// `text` as one JSON object with a `blut.` schema, or what is wrong.
fn one_object(text: &str) -> Result<serde_json::Value, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("not one JSON document ({e})"))?;
    schema_of(&value)?;
    Ok(value)
}

/// The `schema` of `value`, which must be `blut.<noun>/v<major>`.
fn schema_of(value: &serde_json::Value) -> Result<&str, String> {
    let Some(object) = value.as_object() else {
        return Err("not a JSON object".into());
    };
    let Some(schema) = object.get("schema").and_then(serde_json::Value::as_str) else {
        return Err("no `schema` string".into());
    };
    let well_formed = schema
        .strip_prefix("blut.")
        .and_then(|rest| rest.split_once("/v"))
        .is_some_and(|(noun, major)| {
            !noun.is_empty()
                && noun
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '.')
                && !major.is_empty()
                && major.chars().all(|c| c.is_ascii_digit())
        });
    if !well_formed {
        return Err(format!("schema `{schema}` is not blut.<noun>/v<major>"));
    }
    Ok(schema)
}

/// Check one case's output against what it expects.
fn check(expect: Expect, code: i32, out: &str) -> Result<(), String> {
    match expect {
        Expect::Ok(schema) => {
            if code != 0 {
                return Err(format!("exit {code}, expected 0"));
            }
            let value = one_object(out)?;
            match schema_of(&value)? {
                s if s == schema => Ok(()),
                s => Err(format!("schema {s}, expected {schema}")),
            }
        }
        Expect::Fails => {
            if code == 0 {
                return Err("exit 0, expected a failure".into());
            }
            let value = one_object(out)?;
            match schema_of(&value)? {
                ERROR => Ok(()),
                s => Err(format!("schema {s}, expected {ERROR}")),
            }
        }
        Expect::FailsWith(schema) => {
            if code == 0 {
                return Err("exit 0, expected a failure".into());
            }
            let value = one_object(out)?;
            match schema_of(&value)? {
                s if s == schema => Ok(()),
                s => Err(format!("schema {s}, expected {schema}")),
            }
        }
        Expect::Lines(schema) => {
            if code != 0 {
                return Err(format!("exit {code}, expected 0"));
            }
            let lines: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
            if lines.is_empty() {
                return Err("no JSON lines".into());
            }
            for line in lines {
                let value: serde_json::Value = serde_json::from_str(line)
                    .map_err(|e| format!("line {line:?} is not JSON ({e})"))?;
                match schema_of(&value)? {
                    s if s == schema => {}
                    s => return Err(format!("a line's schema is {s}, expected {schema}")),
                }
            }
            Ok(())
        }
        Expect::Either(schema) => {
            let value = one_object(out)?;
            match schema_of(&value)? {
                s if s == schema => Ok(()),
                s => Err(format!("schema {s}, expected {schema}")),
            }
        }
        Expect::RunResult => {
            if code != 0 {
                return Err(format!("exit {code}, expected 0"));
            }
            let last = out.lines().last().unwrap_or_default();
            let value = one_object(last)?;
            match schema_of(&value)? {
                RUN_RESULT => Ok(()),
                s => Err(format!("schema {s}, expected the run result")),
            }
        }
    }
}

/// Fill the placeholders of `words` from `vars`.
fn fill(words: &[&str], vars: &BTreeMap<&str, String>) -> Vec<String> {
    words
        .iter()
        .map(|word| {
            let mut word = (*word).to_string();
            for (name, value) in vars {
                word = word.replace(&format!("{{{name}}}"), value);
            }
            word
        })
        .collect()
}

#[test]
fn every_json_leaf_prints_one_object_with_a_schema() {
    if std::env::var_os(CHILD_ARGS_ENV).is_some() {
        return;
    }
    let sb = Sandbox::new();
    let mut vars: BTreeMap<&str, String> = BTreeMap::new();
    vars.insert("dir", sb.root().display().to_string());

    // The state the cases read: one finished job, a PlanSpec in a file,
    // and a small dataset source.
    let words = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let (code, out, err) = sb.blut(&words(&["run", "--json", "--", "sh", "-c", "echo hi"]));
    assert_eq!(code, 0, "setup run: {out}\n{err}");
    let result: serde_json::Value =
        serde_json::from_str(out.lines().last().unwrap_or_default()).unwrap();
    vars.insert("job", result["job_id"].as_str().unwrap().to_string());
    let (code, spec, err) = sb.blut(&words(&["run", "--dry-run", "--", "sh", "-c", "true"]));
    assert_eq!(code, 0, "setup spec: {spec}\n{err}");
    let spec_path = sb.root().join("spec.json");
    std::fs::write(&spec_path, spec).unwrap();
    vars.insert("spec", spec_path.display().to_string());
    // What `exp init --script` reads; nothing runs it.
    std::fs::write(sb.root().join("train.py"), "print('loss 0.5')\n").unwrap();
    std::fs::write(
        sb.root().join("score.py"),
        "def score(run):\n    return {'loss': 0.5}\n",
    )
    .unwrap();
    let data = sb.root().join("d.jsonl");
    std::fs::write(&data, "{\"x\": 1}\n{\"x\": 2}\n").unwrap();
    vars.insert("data", data.display().to_string());

    let mut failures = Vec::new();
    let mut report = String::new();
    for (path, case, expect) in CASES {
        if feature_off(path) {
            continue;
        }
        let argv = fill(case, &vars);
        let (code, out, err) = sb.blut(&argv);
        let value = serde_json::from_str::<serde_json::Value>(&out).ok();
        let field = |name: &str| {
            value
                .as_ref()
                .and_then(|v| v.get(name).and_then(|s| s.as_str()).map(str::to_string))
                .unwrap_or_else(|| "-".into())
        };
        report.push_str(&format!(
            "{}\t{code}\t{}\t{}\n",
            argv.join(" "),
            field("schema"),
            field("message")
        ));
        if let Err(why) = check(*expect, code, &out) {
            failures.push(format!(
                "blut {}: {why}\n--- stdout ---\n{out}--- stderr ---\n{err}",
                argv.join(" ")
            ));
            continue;
        }
        // A later case names what this one made.
        if *path == "plan publish" {
            let value: serde_json::Value = serde_json::from_str(&out).unwrap();
            if let Some(fp) = value["fingerprint"].as_str() {
                vars.insert("fp", fp.to_string());
            }
        }
    }
    if let Some(path) = std::env::var_os("BLUT_JSON_SCHEMA_REPORT") {
        std::fs::write(path, &report).unwrap();
    }
    assert!(
        failures.is_empty(),
        "{} case(s) failed:\n\n{}",
        failures.len(),
        failures.join("\n\n")
    );
}

#[test]
fn a_parse_error_under_json_is_one_error_object() {
    if std::env::var_os(CHILD_ARGS_ENV).is_some() {
        return;
    }
    let sb = Sandbox::new();
    let cases: &[&[&str]] = &[
        // An unknown flag.
        &["jobs", "--json", "--no-such-flag"],
        // A missing argument.
        &["model", "resolve", "--json"],
        // A bad value.
        &["cancel", "job", "--grace", "soon", "--json"],
        // An unknown subcommand, the shared flag first.
        &["--json", "no-such-command"],
        // A verb that parses its own flags when it runs.
        &["exp", "arm", "new", "--json"],
        // A command without JSON output.
        &["tui", "--json"],
    ];
    let mut failures = Vec::new();
    for words in cases {
        let argv: Vec<String> = words.iter().map(|s| s.to_string()).collect();
        let (code, out, err) = sb.blut(&argv);
        let outcome = check(Expect::Fails, code, &out).and_then(|()| match code {
            2 => Ok(()),
            _ => Err(format!("exit {code}, expected 2")),
        });
        if let Err(why) = outcome {
            failures.push(format!(
                "blut {}: {why}\n--- stdout ---\n{out}--- stderr ---\n{err}",
                argv.join(" ")
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// One key as `blut p2p keys generate`, `show` or `rotate` prints it.
#[cfg(feature = "p2p")]
#[derive(Debug, PartialEq)]
struct PrintedKey {
    peer_id: String,
    fingerprint: String,
    pubkey: String,
}

#[cfg(feature = "p2p")]
impl PrintedKey {
    /// From `out`, one JSON object of schema `schema`.
    fn json(out: &str, schema: &str) -> Self {
        let value = one_object(out).unwrap_or_else(|e| panic!("{e}:\n{out}"));
        assert_eq!(value["schema"], schema, "{out}");
        let field = |name: &str| {
            value[name]
                .as_str()
                .unwrap_or_else(|| panic!("no `{name}` string:\n{out}"))
                .to_string()
        };
        Self {
            peer_id: field("peer_id"),
            fingerprint: field("fingerprint"),
            pubkey: field("pubkey"),
        }
    }

    /// From the `peer id`, `fingerprint` and `pubkey` lines of the text `out`.
    fn text(out: &str) -> Self {
        Self {
            peer_id: text_field(out, "peer id"),
            fingerprint: text_field(out, "fingerprint"),
            pubkey: text_field(out, "pubkey"),
        }
    }

    /// Its whole peer id (64 hex: blake3 over the Ed25519 half of the
    /// pubkey line), which was the key fingerprint before it covered both
    /// halves. `peer_id` is its first 16 hex.
    fn whole_peer_id(&self) -> String {
        let mut ed = [0u8; 32];
        faster_hex::hex_decode(&self.pubkey.as_bytes()[..64], &mut ed)
            .unwrap_or_else(|e| panic!("pubkey line {}: {e}", self.pubkey));
        let verifying = ed25519_dalek::VerifyingKey::from_bytes(&ed)
            .unwrap_or_else(|e| panic!("pubkey line {}: {e}", self.pubkey));
        let id = crate::p2p::peer::PeerId::from_pubkey(&verifying);
        assert_eq!(id.short(), self.peer_id, "{self:?}");
        faster_hex::hex_string(&id.0)
    }
}

/// The value on the one line of `text` that is `label`, spaces and a value.
#[cfg(feature = "p2p")]
fn text_field(text: &str, label: &str) -> String {
    let values: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix(label))
        .filter(|rest| rest.starts_with("  "))
        .map(str::trim)
        .collect();
    match values.as_slice() {
        [value] => (*value).to_string(),
        _ => panic!("{} `{label}` lines, expected 1:\n{text}", values.len()),
    }
}

/// The pubkey line and fingerprint `blut p2p keys` prints are the ones
/// `blut p2p peers rotate` checks on another machine (PARTICIPATION.md
/// P11). Each of the six outputs that print them (`generate`, `show` and
/// `rotate`, in JSON and in text) hands one key over by hand. Each `rotate`
/// prints the key `show` then reads from the key file. The whole peer id
/// (the fingerprint before blake3 over both halves of the line) and the
/// short one `keys` prints are refused as the fingerprint.
#[cfg(feature = "p2p")]
#[test]
fn every_printed_p2p_key_is_accepted_by_hand_on_another_machine() {
    if std::env::var_os(CHILD_ARGS_ENV).is_some() {
        return;
    }
    const KEY: &str = "blut.peer-key/v1";
    // `node` holds the key that changes; `peer` trusts it and accepts each
    // new key by hand.
    let (node, peer) = (Sandbox::new(), Sandbox::new());
    let words = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let blut = |sb: &Sandbox, w: &[&str]| {
        let (code, out, err) = sb.blut(&words(w));
        assert_eq!(
            code,
            0,
            "blut {}: exit {code}\n--- stdout ---\n{out}--- stderr ---\n{err}",
            w.join(" ")
        );
        out
    };
    let key_file = |name: &str| node.root().join(name).display().to_string();
    let accept = |old: &str, new: &PrintedKey| {
        let out = blut(
            &peer,
            &[
                "p2p",
                "peers",
                "rotate",
                old,
                &new.pubkey,
                "--fingerprint",
                &new.fingerprint,
                "--json",
            ],
        );
        let value = one_object(&out).unwrap_or_else(|e| panic!("{e}:\n{out}"));
        assert_eq!(value["schema"], "blut.key-rotation-accepted/v1", "{out}");
        assert_eq!(value["retired"], old, "{out}");
        assert_eq!(value["peer_id"], new.peer_id.as_str(), "{out}");
        assert_eq!(value["trust"], "trusted", "{out}");
        new.peer_id.clone()
    };
    // The key in a key file, as `keys show --json` reads it.
    let shown = |key: &str| {
        PrintedKey::json(
            &blut(&node, &["p2p", "keys", "show", "--key", key, "--json"]),
            KEY,
        )
    };

    // One key, printed the same three ways; the peer trusts it.
    let k1 = key_file("k1.key");
    let first = PrintedKey::json(
        &blut(&node, &["p2p", "keys", "generate", "--key", &k1, "--json"]),
        KEY,
    );
    assert_eq!(shown(&k1), first);
    assert_eq!(
        PrintedKey::text(&blut(&node, &["p2p", "keys", "show", "--key", &k1])),
        first
    );
    blut(&peer, &["p2p", "peers", "trust", &first.pubkey, "trusted"]);

    // `keys rotate --json`. Neither form of its peer id is a fingerprint.
    let out = blut(&node, &["p2p", "keys", "rotate", "--key", &k1, "--json"]);
    let new = PrintedKey::json(&out, "blut.key-rotation/v1");
    assert_eq!(shown(&k1), new, "keys rotate printed another key:\n{out}");
    assert_eq!(
        one_object(&out).unwrap()["old_peer_id"],
        first.peer_id.as_str()
    );
    for id in [new.whole_peer_id(), new.peer_id.clone()] {
        let (code, out, err) = peer.blut(&words(&[
            "p2p",
            "peers",
            "rotate",
            &first.peer_id,
            &new.pubkey,
            "--fingerprint",
            &id,
            "--json",
        ]));
        assert_ne!(
            code, 0,
            "the peer id {id} was taken as the fingerprint:\n{out}"
        );
        assert!(out.contains("--fingerprint does not match"), "{out}\n{err}");
    }
    let mut current = accept(&first.peer_id, &new);

    // `keys rotate` in text.
    let out = blut(&node, &["p2p", "keys", "rotate", "--key", &k1]);
    let new = PrintedKey::text(&out);
    assert_eq!(shown(&k1), new, "keys rotate printed another key:\n{out}");
    current = accept(&current, &new);

    // Keys that replace it without a rotation, read from `keys generate`
    // and then from `keys show`, each in JSON and in text.
    let k2 = key_file("k2.key");
    let new = PrintedKey::json(
        &blut(&node, &["p2p", "keys", "generate", "--key", &k2, "--json"]),
        KEY,
    );
    current = accept(&current, &new);
    let k3 = key_file("k3.key");
    let new = PrintedKey::text(&blut(&node, &["p2p", "keys", "generate", "--key", &k3]));
    current = accept(&current, &new);
    let k4 = key_file("k4.key");
    blut(&node, &["p2p", "keys", "generate", "--key", &k4]);
    let new = shown(&k4);
    current = accept(&current, &new);
    let k5 = key_file("k5.key");
    blut(&node, &["p2p", "keys", "generate", "--key", &k5]);
    let new = PrintedKey::text(&blut(&node, &["p2p", "keys", "show", "--key", &k5]));
    accept(&current, &new);
}

/// The check fails on each kind of bad output, so a blind check cannot pass.
#[test]
fn the_check_catches_bad_output() {
    let bad: &[(Expect, i32, &str)] = &[
        // An array, not an object.
        (Expect::Ok("blut.x/v1"), 0, "[]"),
        // No schema.
        (Expect::Ok("blut.x/v1"), 0, "{\"jobs\": []}"),
        // A schema of the wrong form.
        (Expect::Ok("blut.x/v1"), 0, "{\"schema\": \"x\"}"),
        (Expect::Ok("blut.x/v1"), 0, "{\"schema\": \"blut.x\"}"),
        // Two objects.
        (
            Expect::Ok("blut.x/v1"),
            0,
            "{\"schema\": \"blut.x/v1\"}\n{\"schema\": \"blut.x/v1\"}",
        ),
        // Text after the object.
        (
            Expect::Ok("blut.x/v1"),
            0,
            "{\"schema\": \"blut.x/v1\"}\ndone",
        ),
        // Another schema.
        (Expect::Ok("blut.x/v1"), 0, "{\"schema\": \"blut.y/v1\"}"),
        // A failure where success was expected, and the other way round.
        (Expect::Ok("blut.x/v1"), 1, "{\"schema\": \"blut.x/v1\"}"),
        (Expect::Fails, 0, "{\"schema\": \"blut.error/v1\"}"),
        // A failure that printed its own object and then an error object.
        (
            Expect::Fails,
            1,
            "{\"schema\": \"blut.x/v1\"}\n{\"schema\": \"blut.error/v1\"}",
        ),
        // A failure with nothing on stdout.
        (Expect::Fails, 1, ""),
        // A line without a schema in a stream, and an empty stream.
        (
            Expect::Lines("blut.x/v1"),
            0,
            "{\"schema\": \"blut.x/v1\"}\n{\"line\": 1}",
        ),
        (Expect::Lines("blut.x/v1"), 0, ""),
        // A run result that is not the last line's object.
        (
            Expect::RunResult,
            0,
            "{\"schema\": \"blut.run-result/v1\"}\nok",
        ),
    ];
    for (expect, code, out) in bad {
        assert!(
            check(*expect, *code, out).is_err(),
            "{expect:?} accepted exit {code} and {out:?}"
        );
    }
    assert!(
        check(
            Expect::Ok("blut.x-y/v2"),
            0,
            "{\"schema\": \"blut.x-y/v2\"}"
        )
        .is_ok()
    );
    assert!(check(Expect::Fails, 2, "{\"schema\": \"blut.error/v1\"}").is_ok());
}

/// docs/CLI.md ("Every `--json` output") names every schema a case expects,
/// and every leaf without `--json`.
#[test]
fn the_docs_list_every_schema_and_every_exception() {
    let docs = include_str!("../../docs/CLI.md");
    let mut missing = Vec::new();
    for (path, _, expect) in CASES {
        let schema = match expect {
            Expect::Ok(s) | Expect::FailsWith(s) | Expect::Lines(s) | Expect::Either(s) => *s,
            Expect::RunResult => RUN_RESULT,
            Expect::Fails => continue,
        };
        if !docs.contains(&format!("`{schema}`")) {
            missing.push(format!("`{schema}` (blut {path})"));
        }
    }
    for (path, _) in NO_JSON {
        let shown = format!("`{path}`");
        let last = path.rsplit(' ').next().unwrap_or(path);
        // Hidden plumbing is not documented.
        if !matches!(*path, "node-exec" | "queue install-tick")
            && !docs.contains(&shown)
            && !docs.contains(&format!("{last}`"))
        {
            missing.push(format!("{shown} (no --json)"));
        }
    }
    assert!(
        missing.is_empty(),
        "docs/CLI.md does not name:\n{}",
        missing.join("\n")
    );
}
