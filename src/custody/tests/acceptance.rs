// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The resolver's acceptance tests: the conformance corpus of §15, the open
//! controls, the unknowns, whole-leaf spans, composition, names and shell.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::{Value, json};

use super::world::{
    CLIN_ID, CLIN_REL, J1, J9, WARD_ID, World, args, codes, has_read, open, path_text, reaches,
    withheld_hash,
};
use crate::custody::{
    Bounds, LaunchBase, LaunchInputs, MarkerPart, Origin, Read, ReasonCode, Verdict,
};

/// What a corpus case must reach, besides its reason code.
enum Reach {
    /// A read at or below this path.
    Path(PathBuf),
    /// This read.
    Read(Read),
    /// Nothing more: the case is Restricted for a reason, not a read.
    Code,
}

/// One case of the corpus.
struct Case {
    name: String,
    inputs: LaunchInputs,
    launch: LaunchBase,
    code: ReasonCode,
    reach: Reach,
}

/// A restricted target, and how text may name it.
struct Target {
    name: &'static str,
    code: ReasonCode,
    /// A file it is or holds, below `{T}`, and what reaching it means.
    file: Option<(&'static str, &'static str)>,
    /// The file spelled from the home, from `work/links`, and from a
    /// variable.
    home: &'static str,
    link: &'static str,
    var: &'static str,
    /// An identifier that names it.
    ident: Option<String>,
}

fn targets() -> Vec<Target> {
    vec![
        Target {
            name: "clinical file record",
            code: ReasonCode::RestrictedRecord,
            file: Some((CLIN_REL, CLIN_REL)),
            home: "clin/EEG Exports/Patient (1)/k=v:night 1.edf",
            link: "clin/Patient (1)/k=v:night 1.edf",
            var: "CLIN",
            ident: None,
        },
        Target {
            name: "clinical directory record",
            code: ReasonCode::RestrictedRecord,
            file: Some(("srv/ward7/rec.edf", "srv/ward7")),
            home: "ward/rec.edf",
            link: "ward/rec.edf",
            var: "DATA",
            ident: None,
        },
        Target {
            name: "job that is not Open",
            code: ReasonCode::WithheldJob,
            file: Some((
                "jobs/20270101-120000-000000001/model.bin",
                "jobs/20270101-120000-000000001",
            )),
            home: "lastrun/model.bin",
            link: "lastrun/model.bin",
            var: "JOB1",
            ident: Some(J1.into()),
        },
        Target {
            name: "withheld hash",
            code: ReasonCode::RestrictedRecord,
            file: None,
            home: "",
            link: "",
            var: "",
            ident: Some(withheld_hash()),
        },
        Target {
            name: "unknown job",
            code: ReasonCode::UnknownJob,
            file: None,
            home: "",
            link: "",
            var: "",
            ident: Some(J9.into()),
        },
    ]
}

/// Every byte of `text` as `%XX`.
fn percent_all(text: &str) -> String {
    text.bytes().map(|b| format!("%{b:02X}")).collect()
}

/// The first character of `text` (ASCII) as a JSON `\u` escape.
fn json_first(text: &str) -> String {
    format!("\\u{:04x}{}", text.as_bytes()[0], &text[1..])
}

/// The corpus: every form of every target, and the cases that name no one
/// target.
fn corpus(w: &World) -> Vec<Case> {
    let mut cases = Vec::new();
    let t = path_text(&w.t);
    for target in targets() {
        let code = target.code;
        let mut add = |name: &str, inputs: LaunchInputs, launch: &LaunchBase, reach: Reach| {
            cases.push(Case {
                name: format!("{}: {name}", target.name),
                inputs,
                launch: launch.clone(),
                code,
                reach,
            });
        };
        let launch = w.launch.clone();
        if let Some((file, under)) = target.file {
            let p = format!("{t}/{file}");
            let under = w.t.join(under);
            let (d, n) = p.rsplit_once('/').expect("a parent");
            let dname = d.rsplit_once('/').expect("a grandparent").1;
            let stem = n.rsplit_once('.').expect("an extension").0;
            let reach = || Reach::Path(under.clone());
            let s = |text: String| args(Value::String(text));
            let texts: Vec<(&str, String)> = vec![
                ("as written", p.clone()),
                ("flag=", format!("--data={p}")),
                ("flag and out", format!("--data {p} --out out/")),
                ("key:", format!("key:{p}")),
                ("glued -i", format!("-i{p}")),
                ("@", format!("@{p}")),
                ("leading //", format!("/{p}")),
                ("file://", format!("file://{p}")),
                ("file:", format!("file:{p}")),
                ("file://localhost", format!("file://localhost{p}")),
                ("FILE://", format!("FILE://{p}")),
                ("percent name", format!("{d}/{}", percent_all(n))),
                ("percent slashes", p.replace('/', "%2F")),
                (
                    "percent spaces",
                    format!("file://{}", p.replace(' ', "%20")),
                ),
                ("json slashes", p.replace('/', "\\/")),
                ("shell escape", format!("{d}/\\{n}")),
                ("shell spaces", p.replace(' ', "\\ ")),
                ("double quoted", format!("--data \"{p}\"")),
                ("single quoted", format!("--data '{p}'")),
                ("home", format!("~/{}", target.home)),
                ("home in a flag", format!("--data=~/{}", target.home)),
                ("$VAR", format!("${}/{n}", target.var)),
                ("${VAR}", format!("${{{}}}/{n}", target.var)),
                ("relative ..", format!("../{file}")),
                ("relative ./..", format!("./../{file}")),
                ("relative base entry", format!("links/{}", target.link)),
                ("through a link", format!("{t}/work/links/{}", target.link)),
                ("dotdot after", format!("--data={p} --out ../../x")),
                ("dot dirs", format!("{d}/./{n}")),
                ("up and back", format!("{d}/../{dname}/{n}")),
                ("doubled slashes", format!("{d}//{n}")),
                ("extended", format!("{p}.bak")),
                ("truncated", format!("{d}/{stem}")),
                ("in prose", format!("trained on {p} last week")),
                ("glued to text", format!("x{p}")),
                ("listed", format!("a,{p},b")),
            ];
            for (name, text) in texts {
                add(name, s(text), &launch, reach());
            }
            add(
                "command node",
                LaunchInputs {
                    values: vec![(
                        Origin::Node { id: "train".into() },
                        json!({"argv": ["python", "train.py", "--data", format!("../{file}")]}),
                    )],
                    ..Default::default()
                },
                &launch,
                reach(),
            );
            let mut in_node = launch.clone();
            in_node.node_cwds = vec![PathBuf::from(d)];
            add(
                "bare name in a node's cwd",
                LaunchInputs {
                    values: vec![(Origin::Node { id: "n".into() }, json!({"argv": ["cat", n]}))],
                    ..Default::default()
                },
                &in_node,
                reach(),
            );
            add(
                "composition",
                args(json!({"root": format!("{t}/srv/pub"), "sub": format!("../../{file}")})),
                &launch,
                reach(),
            );
            add(
                "env_pass value",
                LaunchInputs {
                    values: vec![(
                        Origin::Env {
                            name: "DATA_FILE".into(),
                        },
                        json!(p),
                    )],
                    ..Default::default()
                },
                &launch,
                reach(),
            );
            let slug = target.name.replace(' ', "-");
            let cfg = w.t.join("work/cfg");
            std::fs::write(
                cfg.join(format!("{slug}.json")),
                json!({"data": p}).to_string(),
            )
            .expect("a config");
            add(
                "config file",
                args(json!({"config": format!("cfg/{slug}.json")})),
                &launch,
                reach(),
            );
            std::fs::write(
                cfg.join(format!("{slug}-outer.yaml")),
                format!("inner: {slug}-inner.toml\n"),
            )
            .expect("a config");
            std::fs::write(
                cfg.join(format!("{slug}-inner.toml")),
                format!("data = {}\n", json!(p)),
            )
            .expect("a config");
            add(
                "config named by a config",
                args(json!({"config": format!("cfg/{slug}-outer.yaml")})),
                &launch,
                reach(),
            );
            add(
                "hpo space",
                LaunchInputs {
                    values: vec![(Origin::HpoSpace, json!({"data": {"choice": [p, "x"]}}))],
                    ..Default::default()
                },
                &launch,
                reach(),
            );
            add(
                "hpo choice",
                LaunchInputs {
                    values: vec![(
                        Origin::HpoChoice {
                            dim: "data".into(),
                            i: 0,
                        },
                        json!({"data": p}),
                    )],
                    ..Default::default()
                },
                &launch,
                reach(),
            );
            add(
                "map template",
                LaunchInputs {
                    values: vec![(
                        Origin::Template {
                            expansion: "m".into(),
                            node: "n".into(),
                        },
                        json!({"args": {"in": p}}),
                    )],
                    ..Default::default()
                },
                &launch,
                reach(),
            );
            add(
                "spawned sub-plan",
                LaunchInputs {
                    values: vec![(
                        Origin::Spawn { seq: 1 },
                        json!({"nodes": [{"stage": "s", "args": {"data": p}}]}),
                    )],
                    ..Default::default()
                },
                &launch,
                reach(),
            );
            let mut key = serde_json::Map::new();
            key.insert(p.clone(), json!(1));
            add("object key", args(Value::Object(key)), &launch, reach());
        }
        if let Some(ident) = &target.ident {
            let read = if ident.len() == 64 {
                Read::Hash {
                    value: ident.clone(),
                }
            } else {
                Read::Run {
                    value: ident.clone(),
                }
            };
            let texts: Vec<(&str, String)> = vec![
                ("bare", ident.clone()),
                ("glued by -", format!("blut-{ident}-0")),
                ("glued by _", format!("x_{ident}_y")),
                ("glued by .", format!("{ident}.log")),
                ("lease", format!("lease l-{ident}")),
                ("flag=", format!("--resume={ident}")),
                ("@", format!("@{ident}")),
                ("key:", format!("key:{ident}")),
                (
                    "percent",
                    format!("%{:02X}{}", ident.as_bytes()[0], &ident[1..]),
                ),
                ("percent all", percent_all(ident)),
                ("json escape", json_first(ident)),
                ("open url path", format!("https://open.example.org/{ident}")),
                ("prose", format!("resumed from {ident} yesterday")),
                ("absent path", format!("{t}/other/{ident}/x")),
                ("dotdot", format!("{ident}/../x")),
                ("percent prefix", format!("%{ident}")),
                ("at a path", format!("{ident}@clinical/icu")),
            ];
            for (name, text) in texts {
                add(
                    name,
                    args(Value::String(text)),
                    &launch,
                    Reach::Read(read.clone()),
                );
            }
            let mut key = serde_json::Map::new();
            key.insert(ident.clone(), json!(1));
            add(
                "object key",
                args(Value::Object(key)),
                &launch,
                Reach::Read(read.clone()),
            );
            add(
                "env_pass value",
                LaunchInputs {
                    values: vec![(
                        Origin::Env {
                            name: "RESUME".into(),
                        },
                        json!(ident),
                    )],
                    ..Default::default()
                },
                &launch,
                Reach::Read(read.clone()),
            );
            if ident.len() == 64 {
                let extra: Vec<(&str, String)> = vec![
                    ("longer run", format!("{ident}00")),
                    ("run before", format!("0{ident}")),
                    ("upper case", ident.to_uppercase()),
                    ("sha256:", format!("sha256:{ident}")),
                    ("known prefix", format!("ckpt-{}", &ident[..20])),
                    (
                        "known prefix in a path",
                        format!("{t}/work/{}.pt", &ident[..16]),
                    ),
                    ("model handle", format!("model://{ident}")),
                ];
                for (name, text) in extra {
                    add(
                        name,
                        args(Value::String(text)),
                        &launch,
                        Reach::Read(read.clone()),
                    );
                }
            } else {
                add(
                    "run handle",
                    args(json!(format!("run://{ident}"))),
                    &launch,
                    Reach::Read(read.clone()),
                );
            }
        }
    }
    let launch = w.launch.clone();
    let mut add = |name: &str, inputs: LaunchInputs, code: ReasonCode, reach: Reach| {
        cases.push(Case {
            name: name.to_string(),
            inputs,
            launch: launch.clone(),
            code,
            reach,
        });
    };
    let rr = ReasonCode::RestrictedRecord;
    let text = |s: &str| args(Value::String(w.fill(s)));
    let ward = w.t.join("srv/ward7");
    let job1 = w.t.join("jobs").join(J1);
    add(
        "absent child of a clinical folder",
        text("{T}/srv/ward7/new.edf"),
        rr,
        Reach::Path(ward.clone()),
    );
    add(
        "absent child, deeper",
        text("{T}/srv/ward7/new/deeper/x.edf"),
        rr,
        Reach::Path(ward.clone()),
    );
    add(
        "absent child of a job",
        text("{T}/jobs/{J1}/new.bin"),
        ReasonCode::WithheldJob,
        Reach::Path(job1.clone()),
    );
    add(
        "dangling link into a clinical folder",
        text("{T}/work/links/gone"),
        rr,
        Reach::Path(ward.clone()),
    );
    add(
        "dangling link into a job",
        text("links/gonejob"),
        ReasonCode::WithheldJob,
        Reach::Path(job1.clone()),
    );
    add(
        "a clinical folder itself",
        text("{T}/srv/ward7/"),
        rr,
        Reach::Path(ward.clone()),
    );
    add(
        "a folder holding a clinical folder",
        text("{T}/srv/open"),
        rr,
        Reach::Path(w.t.join("srv/open")),
    );
    add(
        "a folder holding a clinical file",
        text("{T}/srv/clin/EEG Exports"),
        rr,
        Reach::Path(w.t.join("srv/clin/EEG Exports")),
    );
    add(
        "a job's folder",
        text("{T}/jobs/{J1}"),
        ReasonCode::WithheldJob,
        Reach::Path(job1.clone()),
    );
    add(
        "the jobs root",
        text("{T}/jobs/"),
        ReasonCode::WithheldJob,
        Reach::Path(w.t.join("jobs")),
    );
    add(
        "a deleted but registered path",
        text("{T}/srv/deleted/gone.edf"),
        rr,
        Reach::Path(w.t.join("srv/deleted/gone.edf")),
    );
    add(
        "symlink parent",
        text("{T}/srv/links/inward/../rec.edf"),
        rr,
        Reach::Path(ward.join("rec.edf")),
    );
    add(
        "a clinical folder left by ..",
        text("{T}/srv/open/icu/../notes.txt"),
        rr,
        Reach::Path(w.t.join("srv/open/icu")),
    );
    add(
        "/proc/self/cwd",
        text("/proc/self/cwd/rec.edf"),
        ReasonCode::Unresolvable,
        Reach::Code,
    );
    add(
        "record name in prose",
        text("trained on Ward 7 ICU"),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "record name in another case",
        text("ward 7 icu baseline"),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "record name glued to a short flag",
        text("-iWard 7 ICU"),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "record name at a path",
        text("Ward 7 ICU@clinical/icu"),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "record base name",
        text("compare with k=v:night 1.edf"),
        rr,
        Reach::Read(Read::Record {
            value: CLIN_ID.into(),
        }),
    );
    add(
        "record id",
        text(WARD_ID),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "dataset handle",
        text("dataset://ward7-icu"),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "dataset handle, upper case",
        text("DATASET://WARD7-ICU/x"),
        rr,
        Reach::Read(Read::Record {
            value: WARD_ID.into(),
        }),
    );
    add(
        "model-path handle",
        text("--model=model-path://ward-model"),
        rr,
        Reach::Read(Read::Model {
            value: withheld_hash(),
        }),
    );
    add(
        "unknown handle",
        text("dataset://nobody"),
        ReasonCode::UnknownHandle,
        Reach::Code,
    );
    add(
        "unknown scheme",
        text("s3://bucket/ward"),
        ReasonCode::UnknownRemote,
        Reach::Read(Read::Url {
            value: "s3://bucket/ward".into(),
        }),
    );
    add(
        "undeclared url",
        text("see https://data.example.com/x.edf."),
        ReasonCode::UnknownRemote,
        Reach::Read(Read::Url {
            value: "https://data.example.com/x.edf".into(),
        }),
    );
    add(
        "file url with a host",
        text("file://host/srv/x"),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    let node = |value: Value| LaunchInputs {
        values: vec![(Origin::Node { id: "n".into() }, value)],
        ..Default::default()
    };
    add(
        "cd script",
        node(json!({"shell": w.fill("cd {T}/srv && cat ward7/rec.edf")})),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "pushd script",
        node(json!({"shell": "pushd data; cat x; popd"})),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "$PWD script",
        node(json!({"shell": "cat $PWD/x"})),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "python -c concatenation",
        node(json!({"argv": ["python", "-c", w.fill("open('{T}/srv/w'+'ard7/rec.edf')")]})),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "python -c with spaces",
        node(
            json!({"argv": ["python", "-c", w.fill("p='{T}/srv/open/i' + 'cu/rec.edf'; open(p)")]}),
        ),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "printf template",
        node(json!({"shell": w.fill("printf '%s/rec.edf' {T}/srv/pub | xargs cat")})),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "glob",
        node(json!({"argv": ["cat", "*.edf"], "cwd": w.fill("{T}/srv/pub")})),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "command substitution",
        text("$(cat /etc/x)"),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "backquote",
        text("`cat x`"),
        ReasonCode::Unjudgeable,
        Reach::Code,
    );
    add(
        "hpo choice() marker",
        LaunchInputs {
            values: vec![(
                Origin::HpoSpace,
                json!({"classification": "choice(internal,clinical)"}),
            )],
            ..Default::default()
        },
        ReasonCode::Marker,
        Reach::Code,
    );
    add(
        "hpo choice marker object",
        LaunchInputs {
            values: vec![(
                Origin::HpoSpace,
                json!({"clinical": {"choice": [false, true]}}),
            )],
            ..Default::default()
        },
        ReasonCode::Marker,
        Reach::Code,
    );
    add(
        "marker only in a map template",
        LaunchInputs {
            values: vec![(
                Origin::Template {
                    expansion: "m".into(),
                    node: "n".into(),
                },
                json!({"args": {"clinical": true}}),
            )],
            ..Default::default()
        },
        ReasonCode::Marker,
        Reach::Code,
    );
    add(
        "marker in a spawned sub-plan",
        LaunchInputs {
            values: vec![(Origin::Spawn { seq: 2 }, json!({"restricted": true}))],
            ..Default::default()
        },
        ReasonCode::Marker,
        Reach::Code,
    );
    add(
        "marker in the recipe marker",
        LaunchInputs {
            values: vec![(
                Origin::Marker {
                    part: MarkerPart::Args,
                },
                json!({"tenant": "clinical/prod"}),
            )],
            ..Default::default()
        },
        ReasonCode::Marker,
        Reach::Code,
    );
    let mut in_ward = w.launch.clone();
    in_ward.node_cwds = vec![ward.clone()];
    cases.push(Case {
        name: "numeric name in a node's cwd".into(),
        inputs: LaunchInputs {
            values: vec![(
                Origin::Node { id: "n".into() },
                json!({"argv": ["cat", "001"]}),
            )],
            ..Default::default()
        },
        launch: in_ward,
        code: rr,
        reach: Reach::Path(ward.join("001")),
    });
    cases
}

/// §15's corpus: every form of a read of a clinical file record, a clinical
/// directory record, a job that is not Open, a withheld hash and an unknown
/// job is Restricted for that read.
#[test]
fn every_form_of_a_restricted_read_is_restricted() {
    let w = World::new();
    // The corpus's base names are not names the walker may lean on: the
    // walk alone must reach the path (`Reach::Path`); the names are their
    // own cases.
    let mut failures = Vec::new();
    let cases = corpus(&w);
    for case in &cases {
        let judgement = w.judge_with(&case.launch, &case.inputs, Bounds::DEFAULT);
        let found = codes(&judgement);
        let reached = match &case.reach {
            Reach::Path(path) => reaches(&judgement, path),
            Reach::Read(read) => has_read(&judgement, read),
            Reach::Code => true,
        };
        if open(&judgement) || !found.contains(&case.code) || !reached {
            failures.push(format!(
                "{}: {:?}, reached {reached}, reads {:?}",
                case.name, found, judgement.reads
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(cases.len(), 249, "the corpus's case count");
}

/// The open controls: what names only open data stays Open.
#[test]
fn open_controls_stay_open() {
    let w = World::new();
    let controls: Vec<(&str, Value)> = vec![
        ("open file with spaces", json!("{T}/srv/pub/rec 1.edf")),
        (
            "open file in a folder with spaces",
            json!("--data={T}/srv/pub/EEG Exports/x.edf --out out/"),
        ),
        (
            "open file beside a clinical folder",
            json!("{T}/srv/open/notes.txt"),
        ),
        ("under an open root", json!("{T}/srv/pub/y.edf")),
        ("an open root's folder", json!("{T}/srv/pub/")),
        ("relative open file", json!("train.py")),
        ("write target in the job directory", json!("--out out/")),
        (
            "absolute write target in the job directory",
            json!("{T}/jobs/{OWN}/ckpt/model.bin"),
        ),
        ("write target from the environment", json!("$OUT/model.bin")),
        (
            "write target in an open root",
            json!("{T}/srv/pub/new/out.csv"),
        ),
        ("own job id", json!("{OWN}")),
        ("git sha", json!("da39a3ee5e6b4b0d3255bfef95601890afd80709")),
        ("epochs flag", json!("--epochs-warmup 1")),
        ("optimizer", json!("adamw")),
        ("numeric string", json!("0.001")),
        ("exponent", json!("1e-5")),
        ("negative number", json!("-0.5")),
        ("open job output", json!("{T}/jobs/{J2}/model.bin")),
        ("open job id", json!("resume {J2}")),
        ("open hash", json!("{HOPEN}")),
        ("open url", json!("https://open.example.org/data.csv")),
        ("open handle", json!("dataset://pubset")),
        ("hpo call", json!("loguniform(1e-5,1e-2)")),
        (
            "prose",
            json!("baseline run, 3 epochs; lr=0.001 (warm start). Brian's notes..."),
        ),
        (
            "object",
            json!({"lr": 0.001, "optimizer": "adamw", "data": "{T}/srv/pub/y.edf", "nested": {"steps": [1, 2, 3], "name": "baseline"}}),
        ),
        (
            "argv",
            json!({"argv": ["python", "train.py", "--epochs", "3"]}),
        ),
        (
            "shell",
            json!({"shell": "python train.py --out out/ && echo done"}),
        ),
        ("config file", json!("cfg/open.json")),
    ];
    std::fs::write(
        w.t.join("work/cfg/open.json"),
        w.fill(r#"{"data": "{T}/srv/pub/y.edf", "lr": 0.1}"#),
    )
    .expect("a config");
    let mut failures = Vec::new();
    for (name, value) in &controls {
        let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
        let judgement = w.judge(&args(filled));
        if !open(&judgement) {
            failures.push(format!("{name}: {:?}", judgement.verdict));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(controls.len(), 28, "the controls' count");
    // The folder that holds the open file and the clinical folder is not
    // open, and neither is the clinical folder.
    assert!(!open(&w.text("{T}/srv/open")));
    assert!(!open(&w.text("{T}/srv/open/icu")));
}

/// What cannot be resolved, and a judge past its bounds, is Restricted.
#[test]
fn unknown_is_restricted() {
    let w = World::new();
    let cases: Vec<(&str, &str, ReasonCode)> = vec![
        (
            "unknown 64-hex",
            "ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34",
            ReasonCode::UnknownHash,
        ),
        ("unknown job id", "{J9}", ReasonCode::UnknownJob),
        (
            "unresolved handle",
            "dataset://nothing-here",
            ReasonCode::UnknownHandle,
        ),
        (
            "undeclared url",
            "https://elsewhere.example.net/a",
            ReasonCode::UnknownRemote,
        ),
        (
            "symlink loop",
            "{T}/srv/open/loop",
            ReasonCode::Unresolvable,
        ),
        (
            "a path no grant covers",
            "{T}/other/z.txt",
            ReasonCode::UnknownPath,
        ),
        (
            "a write target no grant covers",
            "{T}/other/new/x.csv",
            ReasonCode::UnknownPath,
        ),
    ];
    let mut failures = Vec::new();
    for (name, text, code) in &cases {
        let judgement = w.text(text);
        if !codes(&judgement).contains(code) {
            failures.push(format!("{name}: {:?}", judgement.verdict));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        // A directory the judge may not read (root reads anything).
        let root = std::fs::metadata(&w.t).expect("the world").uid() == 0;
        if !root {
            let judgement = w.text("{T}/srv/open/locked/x.edf");
            if !codes(&judgement).contains(&ReasonCode::Unresolvable) {
                failures.push(format!("EACCES: {:?}", judgement.verdict));
            }
        }
    }
    // A file record whose live bytes drifted.
    let mut drifted = World::new();
    drifted.fake.drifted.push(drifted.t.join("srv/pub/y.edf"));
    if !codes(&drifted.text("{T}/srv/pub/y.edf")).contains(&ReasonCode::Drifted) {
        failures.push("drifted".into());
    }
    // A store that cannot be read.
    let mut broken = World::new();
    broken.fake.broken = true;
    if !codes(&broken.text("{T}/srv/pub/y.edf")).contains(&ReasonCode::Store) {
        failures.push("store".into());
    }
    // Past each bound.
    let bounded = |bounds: Bounds, value: Value| {
        let judgement = w.judge_with(&w.launch, &args(value), bounds);
        codes(&judgement).contains(&ReasonCode::Bound)
    };
    let d = Bounds::DEFAULT;
    let bounds: Vec<(&str, Bounds, Value)> = vec![
        (
            "string bytes",
            Bounds {
                string_bytes: 8,
                ..d
            },
            json!("abcdefghijk"),
        ),
        (
            "leaves",
            Bounds { leaves: 3, ..d },
            json!({"a": "x", "b": "y"}),
        ),
        (
            "candidates",
            Bounds { candidates: 3, ..d },
            json!(w.fill("{T}/srv/pub/y.edf")),
        ),
        ("depth", Bounds { depth: 2, ..d }, json!([[[["x"]]]])),
        ("forms", Bounds { forms: 1, ..d }, json!("EEG%20Exports")),
        (
            "deadline",
            Bounds {
                deadline: Duration::ZERO,
                ..d
            },
            json!("adamw"),
        ),
    ];
    for (name, bounds, value) in bounds {
        if !bounded(bounds, value) {
            failures.push(format!("past the {name} bound"));
        }
    }
    // A config named past the second level.
    let cfg = w.t.join("work/cfg");
    std::fs::write(cfg.join("l1.json"), r#"{"next": "l2.json"}"#).expect("a config");
    std::fs::write(cfg.join("l2.json"), r#"{"next": "l3.json"}"#).expect("a config");
    std::fs::write(cfg.join("l3.json"), r#"{"lr": 1}"#).expect("a config");
    if !codes(&w.text("cfg/l1.json")).contains(&ReasonCode::Bound) {
        failures.push("config depth".into());
    }
    std::fs::write(cfg.join("bad.json"), "{").expect("a config");
    if !codes(&w.text("cfg/bad.json")).contains(&ReasonCode::Unjudgeable) {
        failures.push("config that does not parse".into());
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(cases.len(), 7);
}

/// A path spans the whole leaf, across white space: whether the leaf is
/// Open is the path's answer.
#[test]
fn the_whole_leaf_spans_cover_split_words() {
    let leaf = "--data={T}/srv/pub/EEG Exports/x.edf --out out/";
    let w = World::new();
    let judgement = w.text(leaf);
    assert!(open(&judgement), "{:?}", judgement.verdict);
    assert!(reaches(&judgement, &w.t.join("srv/pub/EEG Exports/x.edf")));
    let mut clinical = World::new();
    let x = clinical.t.join("srv/pub/EEG Exports/x.edf");
    clinical
        .fake
        .withheld
        .push((x.clone(), ReasonCode::RestrictedRecord));
    let judgement = clinical.text(leaf);
    assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    assert!(reaches(&judgement, &x));
}

/// A leaf that is an existing directory is a base for its siblings.
#[test]
fn composition() {
    let value = json!({"root": "{T}/srv/pub", "sub": "../ward7/rec.edf"});
    let w = World::new();
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    let rec = w.t.join("srv/ward7/rec.edf");
    let judgement = w.judge(&args(filled.clone()));
    assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    assert!(reaches(&judgement, &rec), "{:?}", judgement.reads);
    // Not clinical: the sub is covered by the root's base and is Open.
    let mut allowed = World::new();
    let ward = allowed.t.join("srv/ward7");
    allowed.fake.withheld.retain(|(path, _)| *path != ward);
    allowed.fake.allowed.push((ward, WARD_ID.into()));
    allowed.fake.records.insert(
        WARD_ID.into(),
        crate::custody::Answer::Open(crate::custody::Grant::Record {
            id: WARD_ID.into(),
            sha256: "0".repeat(64),
        }),
    );
    let filled: Value = serde_json::from_str(&allowed.fill(&value.to_string())).expect("json");
    let judgement = allowed.judge(&args(filled));
    assert_eq!(judgement.verdict, Verdict::Open);
}

/// A withheld record's name in prose is a read of it.
#[test]
fn prose_names() {
    let w = World::new();
    let judgement = w.text("trained on Ward 7 ICU");
    assert!(codes(&judgement).contains(&ReasonCode::RestrictedRecord));
    assert!(has_read(
        &judgement,
        &Read::Record {
            value: WARD_ID.into()
        }
    ));
    // The leaf is recorded with the reads it names (the folder `icu` is a
    // record too, and "ICU" spells its base name).
    match judgement.leaves.get("/0") {
        Some(crate::custody::LeafClass::Reads { reads }) => {
            assert!(reads.contains(&Read::Record {
                value: WARD_ID.into()
            }))
        }
        other => panic!("{other:?}"),
    }
    // The same prose, with no such record, is text.
    let mut nameless = World::new();
    nameless.fake.names = crate::custody::NameIndex::default();
    let judgement = nameless.text("trained on Ward 7 ICU");
    assert!(open(&judgement));
    assert_eq!(
        judgement.leaves.get("/0"),
        Some(&crate::custody::LeafClass::Text)
    );
}

/// Shell that moves the base or builds a path is unjudgeable.
#[test]
fn shell() {
    let w = World::new();
    let node = |value: Value| LaunchInputs {
        values: vec![(Origin::Node { id: "n".into() }, value)],
        ..Default::default()
    };
    for value in [
        json!({"shell": "cd data && tar czf a.tgz ward7"}),
        json!({"argv": ["python", "-c", "open('/srv/w'+'ard7/rec.edf')"]}),
    ] {
        let judgement = w.judge(&node(value.clone()));
        assert!(
            codes(&judgement).contains(&ReasonCode::Unjudgeable),
            "{value}: {:?}",
            judgement.verdict
        );
    }
}
