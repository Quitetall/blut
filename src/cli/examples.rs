// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `Examples:` block of every leaf command (docs/CLI_STANDARD.md, "Help":
//! every leaf has at least one example). One table, so a test can hold it to
//! the real tree: every leaf has an entry, every entry names a leaf, and every
//! example parses (`help_lint_tests`).

/// Examples by command path (the words after `blut`). Values are made up but
/// well-formed, so each example parses as written.
pub(super) const EXAMPLES: &[(&str, &[&str])] = &[
    (
        "run",
        &[
            "blut run -- python train.py",
            "blut run --class batch --label nightly -- make test",
            "blut run jobs.toml",
            "blut run --env-pass HF_HOME --env-pass-prefix WANDB_ -- python train.py",
            "blut run --priority 4 --project vision --after job-7f3a --retain 7d -- make bench",
            "blut run --supersede ci:test@main --supersede-ref main --generation 12 --freezable -- make test",
            "blut run --attach --log-max-bytes 16M --shared-cache -- make build",
        ],
    ),
    ("jobs", &["blut jobs", "blut jobs --id job-7f3a --json"]),
    (
        "logs",
        &[
            "blut logs job-7f3a",
            "blut logs job-7f3a --stage train --tail 50",
            "blut logs job-7f3a --follow",
        ],
    ),
    ("cancel", &["blut cancel job-7f3a"]),
    (
        "pause",
        &[
            "blut pause job-7f3a --reason \"need the GPU\"",
            "blut pause job-7f3a --node 1",
        ],
    ),
    (
        "resume",
        &["blut resume job-7f3a", "blut resume job-7f3a --node 1"],
    ),
    ("status", &["blut status", "blut status --json"]),
    ("tui", &["blut tui"]),
    (
        "recipe list",
        &["blut recipe list", "blut recipe list --json"],
    ),
    ("recipe show", &["blut recipe show train"]),
    (
        "recipe declare",
        &[
            "blut recipe declare recipe.toml",
            "blut recipe declare recipe.toml --run",
        ],
    ),
    (
        "recipe run",
        &[
            "blut recipe run train",
            "blut recipe run train --set lr=0.01 --set epochs=3",
            "blut recipe run train --sweep lr=0.1,0.01 --dry-run",
            "blut recipe run train --intent campaign",
        ],
    ),
    (
        "recipe partition define",
        &["blut recipe partition define train by-day --dim day=mon,tue,wed"],
    ),
    ("recipe partition list", &["blut recipe partition list"]),
    (
        "recipe partition status",
        &["blut recipe partition status train by-day"],
    ),
    (
        "recipe partition backfill",
        &["blut recipe partition backfill train by-day --missing"],
    ),
    ("plan resume", &["blut plan resume job-7f3a"]),
    ("plan inspect", &["blut plan inspect train"]),
    ("plan check", &["blut plan check plan.toml"]),
    (
        "plan run",
        &[
            "blut plan run plan.toml",
            "blut plan run plan.toml --dry-run",
            "blut plan run plan.toml --intent smoke --after job-7f3a",
        ],
    ),
    ("plan publish", &["blut plan publish plan.toml"]),
    (
        "plan promote",
        &["blut plan promote 9c1e04d2 registry://nightly@prod"],
    ),
    (
        "plan rollback",
        &["blut plan rollback registry://nightly@prod"],
    ),
    (
        "plan history",
        &["blut plan history registry://nightly@prod"],
    ),
    (
        "exp ledger list",
        &["blut exp ledger list", "blut exp ledger list --json"],
    ),
    ("exp ledger show", &["blut exp ledger show run-41c2"]),
    (
        "exp ledger mark-canonical",
        &["blut exp ledger mark-canonical run-41c2 --reason \"reference run\""],
    ),
    (
        "exp ledger gc",
        &["blut exp ledger gc", "blut exp ledger gc --commit"],
    ),
    (
        "exp ledger compare",
        &["blut exp ledger compare mnist cfg-base cfg-wide --metric accuracy"],
    ),
    (
        "exp ledger verify",
        &[
            "blut exp ledger verify",
            "blut exp ledger verify --citations citations.json --project acme",
        ],
    ),
    (
        "exp init",
        &["blut exp init mnist --recipe train --model mnist"],
    ),
    (
        "exp arm new",
        &["blut exp arm new mnist wide --hypothesis \"a wider layer helps\" --set width=512"],
    ),
    ("exp arm list", &["blut exp arm list mnist"]),
    ("exp arm show", &["blut exp arm show mnist wide"]),
    ("exp arm diff", &["blut exp arm diff mnist wide"]),
    ("exp arm check", &["blut exp arm check mnist wide"]),
    (
        "exp arm kill",
        &["blut exp arm kill mnist wide --reason \"diverges\""],
    ),
    (
        "exp arm park",
        &["blut exp arm park mnist wide --reason \"later\""],
    ),
    (
        "exp arm revive",
        &["blut exp arm revive mnist wide --reason \"retry with a smaller rate\""],
    ),
    (
        "exp arm rebase",
        &["blut exp arm rebase mnist wide --dry-run"],
    ),
    (
        "exp arm sweep",
        &["blut exp arm sweep mnist --hypothesis \"the rate matters\" --sweep lr=0.1,0.01"],
    ),
    (
        "exp arm import",
        &["blut exp arm import mnist tuned --hpo job-7f3a --hypothesis \"the tuned rate wins\""],
    ),
    (
        "exp submit",
        &[
            "blut exp submit mnist wide",
            "blut exp submit mnist wide --seeds 3",
        ],
    ),
    ("exp approve", &["blut exp approve mnist --all"]),
    ("exp cancel", &["blut exp cancel mnist wide"]),
    ("exp pause", &["blut exp pause job-7f3a"]),
    ("exp unpause", &["blut exp unpause mnist wide"]),
    ("exp resume", &["blut exp resume job-7f3a"]),
    ("exp trial plan", &["blut exp trial plan mnist trial-1"]),
    ("exp trial run", &["blut exp trial run mnist trial-1"]),
    (
        "exp champion set",
        &["blut exp champion set mnist model://mnist@prod --reason \"the first champion\""],
    ),
    ("exp champion rescore", &["blut exp champion rescore mnist"]),
    (
        "exp champion replicate",
        &["blut exp champion replicate mnist --seeds 3"],
    ),
    ("exp champion show", &["blut exp champion show mnist"]),
    ("exp use", &["blut exp use mnist wide --path"]),
    (
        "exp promote",
        &["blut exp promote mnist wide --reason \"beats the champion\""],
    ),
    (
        "exp reject",
        &["blut exp reject mnist wide --reason \"no gain\""],
    ),
    (
        "exp rollback",
        &["blut exp rollback mnist --reason \"regression found\""],
    ),
    ("exp reconcile", &["blut exp reconcile mnist"]),
    ("exp card", &["blut exp card mnist wide"]),
    (
        "exp verdict",
        &[
            "blut exp verdict mnist wide",
            "blut exp verdict mnist wide --md",
        ],
    ),
    ("exp score", &["blut exp score mnist --job job-7f3a"]),
    (
        "exp board",
        &["blut exp board mnist", "blut exp board mnist --follow"],
    ),
    ("exp list", &["blut exp list"]),
    ("exp curves", &["blut exp curves mnist wide --metric loss"]),
    (
        "exp link",
        &[
            "blut exp link --run-uid run-41c2 --sink mlflow-main --sink-kind mlflow --external-id 17",
        ],
    ),
    ("exp watch", &["blut exp watch mnist"]),
    ("exp try", &["blut exp try arm.toml --why \"quick check\""]),
    (
        "hpo run",
        &[
            "blut hpo run train --param \"lr=loguniform(0.0001,0.1)\" --metric loss --mode min --max-trials 20",
        ],
    ),
    ("hpo show", &["blut hpo show", "blut hpo show job-7f3a"]),
    ("hpo best", &["blut hpo best job-7f3a --json"]),
    ("study run", &["blut study run study.toml"]),
    ("study report", &["blut study report --spec study.toml"]),
    ("cookbook add", &["blut cookbook add ./my-cookbook"]),
    ("cookbook update", &["blut cookbook update my-cookbook"]),
    ("cookbook remove", &["blut cookbook remove my-cookbook"]),
    ("cookbook list", &["blut cookbook list"]),
    ("cookbook show", &["blut cookbook show my-cookbook/train"]),
    ("cookbook check", &["blut cookbook check ./my-cookbook"]),
    (
        "cookbook run",
        &["blut cookbook run my-cookbook/train --set epochs=1 --dry-run"],
    ),
    ("catalog export", &["blut catalog export --pretty"]),
    ("catalog check", &["blut catalog check"]),
    ("catalog errors", &["blut catalog errors"]),
    (
        "catalog connectors",
        &["blut catalog connectors", "blut catalog connectors --check"],
    ),
    (
        "compare",
        &[
            "blut compare job-7f3a job-8b21",
            "blut compare --by recipe train",
            "blut compare --by lineage 4e9a 7c1d",
        ],
    ),
    (
        "results",
        &[
            "blut results job-7f3a",
            "blut results job-7f3a --metric loss --minimize",
            "blut results job-7f3a --errors",
        ],
    ),
    ("dag", &["blut dag job-7f3a"]),
    ("lineage show", &["blut lineage show job-7f3a"]),
    ("lineage trace", &["blut lineage trace 4e9a"]),
    ("lineage graph", &["blut lineage graph 4e9a"]),
    ("lineage card", &["blut lineage card 4e9a"]),
    (
        "lineage resolve",
        &["blut lineage resolve run://mnist/run-41c2"],
    ),
    ("lineage reindex", &["blut lineage reindex"]),
    (
        "export why",
        &[
            "blut export why 20261224-101500-000000001",
            "blut export why id-tuh_eeg",
        ],
    ),
    ("export audit", &["blut export audit"]),
    (
        "export names",
        &["blut export names", "blut export names --json"],
    ),
    (
        "export rejudge",
        &[
            "blut export rejudge 20261224-101500-000000001",
            "blut export rejudge --all",
        ],
    ),
    (
        "export attest",
        &[
            "blut export attest 20261101-090000-000000001 --open --note \"read only public data\"",
            "blut export attest --open --before 2026-12-01 --tenant research/dev --note \"reviewed\"",
        ],
    ),
    (
        "export sweep",
        &["blut export sweep", "blut export sweep --quick"],
    ),
    ("export migrate", &["blut export migrate"]),
    (
        "export open-root add",
        &[
            "blut export open-root add /srv/public --note \"public corpora\"",
            "blut export open-root add --url https://huggingface.co/datasets/",
        ],
    ),
    (
        "export open-root rm",
        &["blut export open-root rm /srv/public"],
    ),
    ("export open-root list", &["blut export open-root list"]),
    ("lineage freshness", &["blut lineage freshness job-7f3a"]),
    ("model register", &["blut model register 4e9a mnist"]),
    (
        "model promote",
        &["blut model promote 4e9a model://mnist@prod"],
    ),
    (
        "model rollback",
        &["blut model rollback model://mnist@prod"],
    ),
    (
        "model resolve",
        &[
            "blut model resolve model://mnist@prod",
            "blut model resolve model://mnist@prod --json",
        ],
    ),
    (
        "model history",
        &[
            "blut model history model://mnist@prod",
            "blut model history model://mnist@prod --json",
        ],
    ),
    (
        "model list",
        &["blut model list", "blut model list --name mnist"],
    ),
    ("model show", &["blut model show model://mnist@prod"]),
    ("artifact ls", &["blut artifact ls job-7f3a"]),
    ("artifact inspect", &["blut artifact inspect 4e9a"]),
    ("dataset ingest list", &["blut dataset ingest list"]),
    (
        "dataset ingest add",
        &["blut dataset ingest add corpus corpus.jsonl --source books=CC0-1.0"],
    ),
    ("dataset ingest rm", &["blut dataset ingest rm corpus"]),
    ("dataset ingest show", &["blut dataset ingest show corpus"]),
    (
        "dataset pin",
        &["blut dataset pin raw dataset://corpus@2026-12"],
    ),
    (
        "dataset resolve",
        &["blut dataset resolve dataset://corpus@2026-12"],
    ),
    ("dataset catalog rebuild", &["blut dataset catalog rebuild"]),
    (
        "dataset catalog search",
        &["blut dataset catalog search fs:256"],
    ),
    (
        "dataset catalog show",
        &["blut dataset catalog show corpus"],
    ),
    (
        "dataset catalog tag",
        &["blut dataset catalog tag corpus reviewed"],
    ),
    (
        "dataset licences",
        &["blut dataset licences corpus --allow CC0-1.0 --allow MIT"],
    ),
    ("queue status", &["blut queue status"]),
    (
        "queue view",
        &["blut queue view", "blut queue view --follow"],
    ),
    (
        "queue estimate",
        &[
            "blut queue estimate --job job-7f3a",
            "blut queue estimate --node local",
            "blut queue estimate --place train --cpu 4 --ram-gib 16 --gpus 1 --class batch",
            "blut queue estimate --place train --input-bytes 2000000000 --input-on NODE --nodes nodes.json",
        ],
    ),
    ("queue history", &["blut queue history"]),
    ("queue pools", &["blut queue pools"]),
    ("queue gc", &["blut queue gc --dry-run"]),
    (
        "queue rules",
        &[
            "blut queue rules --explain",
            "blut queue rules --eval --class batch --pool gpu --gpu",
        ],
    ),
    (
        "queue hosts",
        &["blut queue hosts", "blut queue hosts --probe"],
    ),
    ("queue recover", &["blut queue recover --dry-run"]),
    ("queue install-recovery", &["blut queue install-recovery"]),
    ("queue footprint list", &["blut queue footprint list"]),
    (
        "queue footprint forget",
        &["blut queue footprint forget --recipe train"],
    ),
    ("queue tick", &["blut queue tick --dry-run"]),
    ("queue install-tick", &["blut queue install-tick --apply"]),
    (
        "queue simulate",
        &["blut queue simulate --trace trace.jsonl"],
    ),
    (
        "queue trace export",
        &["blut queue trace export --out trace.jsonl"],
    ),
    ("queue prune-jobs", &["blut queue prune-jobs --dry-run"]),
    (
        "queue outside wait",
        &[
            "blut queue outside wait --id 4242-1 --pool oneoff --pid 4242 --cwd /src/app -- cargo test",
        ],
    ),
    (
        "queue outside run",
        &["blut queue outside run --id 4242-1 --pool oneoff --pid 4242 --slot oneoff-slot1"],
    ),
    (
        "queue outside end",
        &["blut queue outside end --id 4242-1 --pool oneoff --pid 4242 --exit 0"],
    ),
    (
        "queue outside list",
        &["blut queue outside list", "blut queue outside list --json"],
    ),
    ("node show", &["blut node show"]),
    ("node calibrate", &["blut node calibrate"]),
    (
        "cluster join",
        &[
            "blut cluster join 10.0.0.5:9320@PUBKEY",
            "blut cluster join 10.0.0.5:9320@PUBKEY --run",
        ],
    ),
    ("cluster leave", &["blut cluster leave"]),
    ("cluster status", &["blut cluster status"]),
    ("host show", &["blut host show"]),
    (
        "host setup",
        &["blut host setup", "blut host setup --apply"],
    ),
    (
        "host presence show",
        &["blut host presence show", "blut host presence show --json"],
    ),
    (
        "host presence set",
        &[
            "blut host presence set away --for 2h",
            "blut host presence set present --for 3h --profile game --release now",
            "blut host presence set present --for 1h --release next-checkpoint",
        ],
    ),
    ("host presence clear", &["blut host presence clear"]),
    (
        "host presence mode",
        &[
            "blut host presence mode responsive --paused --for 1h",
            "blut host presence mode background",
            "blut host presence mode --reset",
        ],
    ),
    ("p2p keys generate", &["blut p2p keys generate"]),
    ("p2p keys show", &["blut p2p keys show"]),
    (
        "p2p keys rotate",
        &["blut p2p keys rotate", "blut p2p keys rotate --json"],
    ),
    ("p2p serve", &["blut p2p serve --smoke-stage p2p-echo"]),
    (
        "p2p connect",
        &["blut p2p connect 10.0.0.5:9320 --coordinator-pubkey PUBKEY"],
    ),
    (
        "p2p node",
        &[
            "blut p2p node --seed 10.0.0.5:9320@PUBKEY",
            "blut p2p node --seed 10.0.0.5:9320@PUBKEY --probe",
        ],
    ),
    ("p2p peers list", &["blut p2p peers list"]),
    ("p2p peers trust", &["blut p2p peers trust 4e9a trusted"]),
    ("p2p peers remove", &["blut p2p peers remove 4e9a"]),
    (
        "p2p peers rotate",
        &[
            "blut p2p peers rotate 4e9a 7c21 --fingerprint 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        ],
    ),
    ("cloud smoke", &["blut cloud smoke"]),
    (
        "cloud worker",
        &["blut cloud worker --queue s3://jobs/queue"],
    ),
    ("cloud queue", &["blut cloud queue --queue s3://jobs/queue"]),
    ("schedule list", &["blut schedule list"]),
    (
        "schedule install",
        &["blut schedule install train --calendar daily"],
    ),
    ("schedule uninstall", &["blut schedule uninstall train"]),
    ("schedule policy show", &["blut schedule policy show"]),
    ("schedule policy enable", &["blut schedule policy enable"]),
    ("schedule policy disable", &["blut schedule policy disable"]),
    ("schedule sensor list", &["blut schedule sensor list"]),
    (
        "schedule sensor eval",
        &["blut schedule sensor eval new-data"],
    ),
    ("schedule sla check", &["blut schedule sla check"]),
    ("schedule daemon", &["blut schedule daemon --once"]),
    ("doctor", &["blut doctor", "blut doctor --json"]),
    (
        "config path",
        &["blut config path", "blut config path --json"],
    ),
    (
        "config show",
        &["blut config show", "blut config show --json"],
    ),
    (
        "completions",
        &[
            "blut completions bash > ~/.local/share/bash-completion/completions/blut",
            "blut completions zsh > ~/.zfunc/_blut",
        ],
    ),
    ("man", &["blut man ~/.local/share/man/man1"]),
    ("init", &["blut init", "blut init --yes"]),
    ("update", &["blut update", "blut update --check"]),
    ("cache show", &["blut cache show"]),
    ("cache prune", &["blut cache prune --max-gb 50"]),
    ("cache stats", &["blut cache stats job-7f3a"]),
];

/// Commands that need no example: internal plumbing nobody runs by hand.
#[cfg(test)]
pub(super) const NO_EXAMPLE: &[&str] = &["node-exec"];

/// The examples of the command at `path`, if the table has them.
pub(super) fn of(path: &str) -> Option<&'static [&'static str]> {
    EXAMPLES.iter().find(|(p, _)| *p == path).map(|(_, e)| *e)
}

/// The `Examples:` block for `examples`.
pub(super) fn block(examples: &[&str]) -> String {
    let mut out = String::from("Examples:");
    for example in examples {
        out.push_str("\n  ");
        out.push_str(example);
    }
    out
}

/// Attach each leaf's `Examples:` block as its `after_help`, below any it
/// already has. Runs once, when the top-level command is built (clap's
/// `defer`).
pub(super) fn attach(cmd: clap::Command) -> clap::Command {
    attach_at(cmd, "")
}

fn attach_at(mut cmd: clap::Command, path: &str) -> clap::Command {
    let names: Vec<String> = cmd
        .get_subcommands()
        .map(|c| c.get_name().to_string())
        .collect();
    if names.is_empty() {
        if let Some(examples) = of(path) {
            let text = match cmd.get_after_help() {
                Some(existing) => format!("{existing}\n\n{}", block(examples)),
                None => block(examples),
            };
            cmd = cmd.after_help(text);
        }
        return cmd;
    }
    for name in names {
        let sub_path = if path.is_empty() {
            name.clone()
        } else {
            format!("{path} {name}")
        };
        cmd = cmd.mut_subcommand(&name, |sub| attach_at(sub, &sub_path));
    }
    cmd
}

/// `example` split into arguments as a POSIX shell would, for the plain
/// quoting the table uses: words, `'single'` and `"double"` quotes.
#[cfg(test)]
pub(super) fn split(example: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    for c in example.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => word.push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                in_word = true;
            }
            (None, c) if c.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut word));
                    in_word = false;
                }
            }
            (None, c) => {
                word.push(c);
                in_word = true;
            }
        }
    }
    if in_word {
        words.push(word);
    }
    words
}
