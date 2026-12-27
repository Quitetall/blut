// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! One test per gap the adversarial review of the resolver found (R1–R13),
//! and AL-R1, named for it.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::world::{J1, J2, World, codes, has_read, open, path_text, reaches};
use crate::custody::{
    Bounds, HANDLE_SCHEMES, Judgement, LaunchBase, LaunchInputs, LeafClass, Origin, Read,
    ReasonCode,
};

/// `value` (filled in) as one node's args.
fn node(w: &World, value: &Value) -> LaunchInputs {
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    LaunchInputs {
        values: vec![(Origin::Node { id: "n".into() }, filled)],
        ..Default::default()
    }
}

/// Judge `value` as one node's args, in `launch`.
fn judge_node(w: &World, launch: &LaunchBase, value: &Value) -> Judgement {
    w.judge_with(launch, &node(w, value), Bounds::DEFAULT)
}

/// The launch with its working directory at `{T}/rel`.
fn launch_in(w: &World, rel: &str) -> LaunchBase {
    let mut launch = w.launch.clone();
    launch.cwd = w.t.join(rel);
    launch
}

/// Each value judged in `launch` is not Open and has `code`.
fn all_have(w: &World, launch: &LaunchBase, values: &[Value], code: ReasonCode) {
    let failures: Vec<String> = values
        .iter()
        .filter_map(|value| {
            let judgement = judge_node(w, launch, value);
            (open(&judgement) || !codes(&judgement).contains(&code))
                .then(|| format!("{value}: {:?} {:?}", judgement.verdict, judgement.reads))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each value judged in `launch` is Open.
fn all_open(w: &World, launch: &LaunchBase, values: &[Value]) {
    let failures: Vec<String> = values
        .iter()
        .filter_map(|value| {
            let judgement = judge_node(w, launch, value);
            (!open(&judgement)).then(|| format!("{value}: {:?}", judgement.verdict))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Sets a directory's mode back when dropped, so the world can be removed.
struct Mode(PathBuf);

impl Drop for Mode {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }
}

#[cfg(unix)]
fn running_as_root(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::metadata(path).expect("the world").uid() == 0
}

/// R1: an open URL's span ends where a URL cannot go on (`,`, `;`, `<`,
/// `>`, `|`, quotes, braces, and `&` and parentheses in a shell script), so
/// it never covers a local path glued after it.
#[test]
fn r1_a_url_span_ends_where_a_url_cannot_go_on() {
    let w = World::new();
    let launch = w.launch.clone();
    let restricted = [
        json!("--sources=https://open.example.org/a.csv,{T}/srv/ward*/rec.edf"),
        json!("https://open.example.org/a,{T}/srv/ward?/rec.edf"),
        json!("https://open.example.org/a,{T}/jobs/2027*/model.bin"),
        json!("https://open.example.org/a;{T}/srv/ward*/rec.edf"),
        json!("https://open.example.org/a|{T}/srv/ward*/rec.edf"),
        json!("https://open.example.org/a\"{T}/srv/ward*/rec.edf"),
        json!({"shell": "curl https://open.example.org/x;cat<{T}/srv/ward*/rec.edf"}),
        json!({"shell": "curl https://open.example.org/x&{T}/srv/ward*/run.sh"}),
        json!({"shell": "curl https://open.example.org/x>{T}/srv/ward*/rec.edf"}),
    ];
    for value in &restricted {
        let judgement = judge_node(&w, &launch, value);
        assert!(!open(&judgement), "{value}: {:?}", judgement.reads);
    }
    // The controls without the URL are restricted too.
    all_have(
        &w,
        &launch,
        &[
            json!("{T}/srv/ward*/rec.edf"),
            json!("a,{T}/srv/ward*/rec.edf"),
        ],
        ReasonCode::Unjudgeable,
    );
    // An open URL with a query, a list of open URLs, and an open URL beside
    // an open path stay open.
    all_open(
        &w,
        &launch,
        &[
            json!("https://open.example.org/a.csv?x=1&y=2"),
            json!("--data=https://open.example.org/a.csv,https://open.example.org/b.csv"),
            json!("--sources=https://open.example.org/a.csv,{T}/srv/pub/y.edf"),
            json!("see https://open.example.org/a.csv."),
        ],
    );
}

/// R2 (AL-R3): a base-moving word is found in every form of a script, so a
/// quoted or escaped `cd` moves the base as a bare one does.
#[test]
fn r2_al_r3_quoted_cd_moves_the_base() {
    let w = World::new();
    let launch = w.launch.clone();
    all_have(
        &w,
        &launch,
        &[
            json!({"shell": "c'd'; cat ward/rec.edf"}),
            json!({"shell": "\"c\"d; cat ward/rec.edf"}),
            json!({"shell": "\"cd\" ward; cat rec.edf"}),
            json!({"shell": "pu\"sh\"d ward; cat rec.edf"}),
            json!({"shell": "po'p'd; cat ward/rec.edf"}),
            json!({"argv": ["sh", "-c", "c'd'; cat ward/rec.edf"]}),
            json!({"argv": ["/usr/bin/env", "bash", "-c", "c\"d\"; cat ward/rec.edf"]}),
        ],
        ReasonCode::Unjudgeable,
    );
}

/// R3 (AL-R2): in a shell script a variable is read from the stage
/// environment only when the script cannot bind it: one it assigns, reads,
/// loops over or exports, one the shell sets itself, one the environment
/// does not hold, and every variable of a script that runs code (`eval`,
/// `source`, `.`) or binds a name it computes, is unjudgeable.
#[test]
fn r3_al_r2_script_variables_are_not_read_from_the_environment() {
    let mut w = World::new();
    w.env.insert("_".into(), path_text(&w.t.join("srv/pub")));
    w.env.insert("N".into(), "D".into());
    w.env.insert("D".into(), String::new());
    let launch = w.launch.clone();
    all_have(
        &w,
        &launch,
        &[
            json!({"shell": "D={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "D+={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "export D={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "for D in {T}/srv/open/ic; do cat ${D}u/rec.edf; done"}),
            json!({"shell": "read D < train.py; cat ${D}u/rec.edf"}),
            json!({"shell": "env D={T}/srv/open/ic sh -c 'cat ${D}u/rec.edf'"}),
            json!({"shell": "cat ${NOPE}u/rec.edf"}),
            json!({"shell": "cat $_/y.edf"}),
            json!({"shell": "read < train.py; cat ${REPLY}u/rec.edf"}),
            json!({"shell": "eval true; cat $OUT/model.bin"}),
            json!({"shell": "source defs.sh; cat $OUT/model.bin"}),
            json!({"shell": ". ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "declare $N={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"argv": ["bash", "-c", "D={T}/srv/open/ic; cat ${D}u/rec.edf"]}),
        ],
        ReasonCode::Unjudgeable,
    );
    // A script that binds nothing it reads stays open; an argument that
    // looks like an assignment binds nothing the script reads.
    all_open(
        &w,
        &launch,
        &[
            json!({"shell": "python train.py --out $OUT/model.bin", "env_pass": ["OUT"]}),
            json!({"shell": "export CUDA_VISIBLE_DEVICES=0 && python train.py --out $OUT/model.bin", "env_pass": ["OUT"]}),
            json!({"shell": "python train.py lr=0.1 --out $OUT/model.bin", "env_pass": ["OUT"]}),
        ],
    );
}

/// R4: a `/` right after a glued short flag (`-d/data`, `-xvf/x`) starts a
/// walk from the root, as one after `=` does.
#[test]
fn r4_a_slash_after_a_glued_short_flag_is_absolute() {
    let mut w = World::new();
    let etc = std::fs::canonicalize("/etc").expect("/etc");
    w.fake
        .withheld
        .push((etc.clone(), ReasonCode::RestrictedRecord));
    let launch = w.launch.clone();
    for text in ["-i/etc", "-i/etc/", "-xvf/etc", "-i /etc", "--input=/etc"] {
        let judgement = judge_node(&w, &launch, &json!(text));
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord) && reaches(&judgement, &etc),
            "{text}: {:?} {:?}",
            judgement.verdict,
            judgement.reads
        );
    }
}

/// R5: a `~` right after a glued short flag (`-i~/x`) walks from the home,
/// as one after `=` does.
#[test]
fn r5_a_tilde_after_a_glued_short_flag_is_home() {
    let w = World::new();
    let ward = w.t.join("srv/ward7");
    for text in ["-i~/ward/rec.edf", "-i~/ward", "--in=~/ward/rec.edf"] {
        let judgement = w.text(text);
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord) && reaches(&judgement, &ward),
            "{text}: {:?} {:?}",
            judgement.verdict,
            judgement.reads
        );
    }
}

/// R6 (AL-R4): a config past the size bound is past the judge's bound, and
/// one that is not a regular file is unjudgeable; neither is skipped.
#[test]
fn r6_al_r4_a_config_past_the_size_bound_is_bound() {
    let w = World::new();
    let cfg = w.t.join("work/cfg");
    let content = w.fill(r#"{"data": "{T}/srv/ward7/rec.edf"}"#);
    std::fs::write(cfg.join("small.json"), &content).expect("a config");
    let small = w.text("cfg/small.json");
    assert!(codes(&small).contains(&ReasonCode::RestrictedRecord));
    let pad = " ".repeat(1024 * 1024);
    std::fs::write(cfg.join("big.json"), format!("{content}{pad}")).expect("a config");
    let big = w.text("cfg/big.json");
    assert!(
        !open(&big) && codes(&big).contains(&ReasonCode::Bound),
        "{:?}",
        big.verdict
    );
    #[cfg(unix)]
    {
        nix::unistd::mkfifo(&cfg.join("pipe.json"), nix::sys::stat::Mode::S_IRWXU).expect("a fifo");
        let pipe = w.text("cfg/pipe.json");
        assert!(
            !open(&pipe) && codes(&pipe).contains(&ReasonCode::Unjudgeable),
            "{:?}",
            pipe.verdict
        );
    }
}

/// R7: a file is a config by the name the leaf spells it with, not only by
/// its symlink target's name.
#[test]
fn r7_a_config_is_named_by_its_spelling() {
    let w = World::new();
    let cfg = w.t.join("work/cfg");
    std::fs::write(
        cfg.join("real.cfgdata"),
        w.fill(r#"{"data": "{T}/srv/ward7/rec.edf"}"#),
    )
    .expect("a config");
    #[cfg(unix)]
    std::os::unix::fs::symlink(cfg.join("real.cfgdata"), cfg.join("link.json")).expect("a symlink");
    let judgement = w.text("cfg/link.json");
    assert!(
        codes(&judgement).contains(&ReasonCode::RestrictedRecord),
        "{:?} {:?}",
        judgement.verdict,
        judgement.reads
    );
    assert!(reaches(&judgement, &w.t.join("srv/ward7/rec.edf")));
}

/// R8: a leaf of any origin that is an existing directory is a base for
/// every leaf of the launch (`DATA_ROOT` in the environment, `sub` in a
/// node's args).
#[test]
fn r8_directories_compose_across_origins() {
    let w = World::new();
    std::fs::create_dir_all(w.t.join("srv/open/sub")).expect("a directory");
    std::fs::create_dir_all(w.t.join("work/proj")).expect("a directory");
    #[cfg(unix)]
    std::os::unix::fs::symlink(w.t.join("srv/open/icu"), w.t.join("srv/open/alias"))
        .expect("a symlink");
    let launch = launch_in(&w, "work/proj");
    let inputs = |root: &str, sub: &str| LaunchInputs {
        values: vec![
            (
                Origin::Env {
                    name: "DATA_ROOT".into(),
                },
                json!(w.fill(root)),
            ),
            (Origin::Node { id: "n".into() }, json!({"sub": sub})),
        ],
        ..Default::default()
    };
    let judgement = w.judge_with(
        &launch,
        &inputs("{T}/srv/open/sub", "../alias/rec.edf"),
        Bounds::DEFAULT,
    );
    assert!(
        codes(&judgement).contains(&ReasonCode::RestrictedRecord),
        "{:?} {:?}",
        judgement.verdict,
        judgement.reads
    );
    assert!(reaches(&judgement, &w.t.join("srv/open/icu")));
    // A directory a config names is a base for the launch's own args.
    std::fs::write(
        w.t.join("work/cfg/root.json"),
        w.fill(r#"{"root": "{T}/srv/open/sub"}"#),
    )
    .expect("a config");
    let judgement = w.judge_with(
        &launch_in(&w, "work"),
        &LaunchInputs {
            values: vec![(
                Origin::RecipeArgs,
                json!({"config": "cfg/root.json", "sub": "../alias/rec.edf"}),
            )],
            ..Default::default()
        },
        Bounds::DEFAULT,
    );
    assert!(
        codes(&judgement).contains(&ReasonCode::RestrictedRecord),
        "{:?} {:?}",
        judgement.verdict,
        judgement.reads
    );
    // Open data composed across origins stays open.
    let judgement = w.judge_with(&launch, &inputs("{T}/srv/pub", "y.edf"), Bounds::DEFAULT);
    assert!(open(&judgement), "{:?}", judgement.verdict);
}

/// R9: a store error on a write target is a reason, even when another base's
/// open write target covers the same slashes.
#[test]
fn r9_a_store_error_on_a_write_target_counts() {
    let mut w = World::new();
    w.fake.write_errors.push(w.t.join("work"));
    let judgement = w.text("--out out/model.bin");
    assert!(
        codes(&judgement).contains(&ReasonCode::Store),
        "{:?}",
        judgement.verdict
    );
}

/// R10: a directory that can be searched but not listed is unresolvable
/// (§3.3 item 4), not probed.
#[test]
fn r10_an_unlistable_directory_is_unresolvable() {
    let mut w = World::new();
    let sealed = w.t.join("srv/pub/sealed");
    let rec = sealed.join("EEG Exports/rec.edf");
    std::fs::create_dir_all(rec.parent().expect("a parent")).expect("a directory");
    std::fs::write(&rec, b"x").expect("a file");
    w.fake
        .withheld
        .push((rec.clone(), ReasonCode::RestrictedRecord));
    #[cfg(unix)]
    {
        if running_as_root(&w.t) {
            return;
        }
        use std::os::unix::fs::PermissionsExt as _;
        let _reset = Mode(sealed.clone());
        std::fs::set_permissions(&sealed, std::fs::Permissions::from_mode(0o311)).expect("a mode");
        for text in [
            "{T}/srv/pub/sealed/EEG",
            "{T}/srv/pub/sealed/EEG Exports/rec.edf",
        ] {
            let judgement = w.text(text);
            assert!(
                codes(&judgement).contains(&ReasonCode::Unresolvable),
                "{text}: {:?} {:?}",
                judgement.verdict,
                judgement.reads
            );
        }
    }
}

/// R11: a URL read whose text came from a `$NAME` expansion is kept as
/// `sha256:<hex>` of its text, in the reads and the leaf's class: the
/// environment's value never reaches the record.
#[test]
fn r11_a_url_from_the_environment_is_kept_as_its_digest() {
    let mut w = World::new();
    let url = "https://open.example.org/x.csv?sig=s3cr3tT0ken";
    w.env.insert("SIGNED_URL".into(), url.into());
    let judgement = w.text("--data=$SIGNED_URL");
    assert!(open(&judgement), "{:?}", judgement.verdict);
    let leaked = |reads: &[Read]| {
        reads.iter().any(|read| {
            serde_json::to_string(read)
                .expect("json")
                .contains("s3cr3t")
        })
    };
    assert!(!leaked(&judgement.reads), "{:?}", judgement.reads);
    let hidden = Read::Url {
        value: format!("sha256:{}", super::super::sha256_hex(url.as_bytes())),
    };
    assert!(has_read(&judgement, &hidden), "{:?}", judgement.reads);
    match judgement.leaves.get("/0") {
        Some(LeafClass::Reads { reads }) => {
            assert!(!leaked(reads), "{reads:?}");
            assert!(reads.contains(&hidden), "{reads:?}");
        }
        other => panic!("{other:?}"),
    }
    // A URL written in the args is kept as written.
    let judgement = w.text("--data=https://open.example.org/x.csv");
    assert!(has_read(
        &judgement,
        &Read::Url {
            value: "https://open.example.org/x.csv".into()
        }
    ));
}

/// R12 (X13): the run scheme from before 0.4 (`experiment://`) is in the one
/// handle table, and is judged as a handle.
#[test]
fn r12_x13_the_legacy_run_scheme_is_a_handle() {
    assert!(HANDLE_SCHEMES.contains(&crate::experiment_registry::LEGACY_RUN_SCHEME));
    assert!(HANDLE_SCHEMES.contains(&crate::experiment_registry::RUN_SCHEME));
    let mut w = World::new();
    for id in [J1, J2] {
        w.fake.handles.push((
            "experiment://".into(),
            id.into(),
            vec![Read::Run { value: id.into() }],
        ));
    }
    let judgement = w.text("experiment://{J2}");
    assert!(open(&judgement), "{:?}", judgement.verdict);
    let judgement = w.text("experiment://{J1}");
    assert!(codes(&judgement).contains(&ReasonCode::WithheldJob));
    assert!(has_read(&judgement, &Read::Run { value: J1.into() }));
    let judgement = w.text("experiment://train/3");
    assert!(codes(&judgement).contains(&ReasonCode::UnknownHandle));
    assert!(!codes(&judgement).contains(&ReasonCode::UnknownRemote));
}

/// R13: an argv element is a shell script (the base-moving and variable
/// rules, an unbalanced quote unjudgeable) only when its argv runs a shell;
/// any other element is exec'd as it is.
#[test]
fn r13_argv_elements_are_scripts_only_under_a_shell() {
    let w = World::new();
    let launch = w.launch.clone();
    all_open(
        &w,
        &launch,
        &[
            json!({"argv": ["python", "train.py", "--title", "Brian's run"]}),
            json!({"argv": ["git", "commit", "-m", "cd fix"]}),
            json!({"argv": ["python", "train.py", "--note", "pushd later"]}),
        ],
    );
    all_have(
        &w,
        &launch,
        &[
            json!({"argv": ["bash", "-c", "cd fix"]}),
            json!({"argv": ["sh", "-c", "echo 'unterminated"]}),
            json!({"argv": ["/bin/sh", "-c", "cd; cat ward/rec.edf"]}),
            json!({"argv": ["ssh", "localhost", "cd; cat ward/rec.edf"]}),
            // A command list in an element is a script, whatever runs it.
            json!({"argv": ["sbatch", "--wrap", "cd; cat ward/rec.edf"]}),
            json!({"argv": ["tmux", "new", "cd && cat ward/rec.edf"]}),
            json!({"argv": ["runner", "D=/x; cat $D"]}),
        ],
        ReasonCode::Unjudgeable,
    );
    // An unbalanced element outside a shell still has a shell reading, the
    // open quote run to the end: what it names is read.
    let in_srv = launch_in(&w, "srv");
    let judgement = judge_node(&w, &in_srv, &json!({"argv": ["tool", "--in", "wa'rd7"]}));
    assert!(
        codes(&judgement).contains(&ReasonCode::RestrictedRecord),
        "{:?} {:?}",
        judgement.verdict,
        judgement.reads
    );
}

/// AL-R1: a `?` is a glob, not punctuation, in a shell script and right
/// after a path, so `ic?` is not read as `ic`.
#[test]
fn al_r1_a_glob_question_mark_is_not_punctuation() {
    let w = World::new();
    let in_open = launch_in(&w, "srv/open");
    all_have(
        &w,
        &in_open,
        &[
            json!({"shell": "ls {T}/srv/open/ic?"}),
            json!({"shell": "ls ic?"}),
            json!({"shell": "tar czf a.tgz i??"}),
            json!({"shell": "ls ic*"}),
            json!({"shell": "ls [i]cu"}),
            json!({"argv": ["sh", "-c", "ls ic?"]}),
            json!("--data={T}/srv/open/zz?"),
        ],
        ReasonCode::Unjudgeable,
    );
    // A glob that matches reads what it matches (fix_resolver::al_r1).
    all_have(
        &w,
        &in_open,
        &[json!("--data={T}/srv/open/ic?")],
        ReasonCode::RestrictedRecord,
    );
    all_open(
        &w,
        &w.launch.clone(),
        &[
            json!("is it ready?"),
            json!({"argv": ["python", "train.py", "--title", "ready?"]}),
        ],
    );
}
