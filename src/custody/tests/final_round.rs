// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge's tests for the export boundary's final fix round
//! (docs/EXPORT_BOUNDARY.md §3.2, §3.3): a config that is a BLUT DAG file
//! is judged with the DAG schema, a node stage's `run` is a command, the
//! variables the engine sets after a command's own are unjudgeable, a
//! program that resets or replaces the environment hides the variables
//! after it, and the AL-R10 to AL-R15 gaps of the script grammar.

use std::time::Duration;

use serde_json::{Value, json};

use super::world::{World, args, codes, open};
use crate::custody::{Judgement, ReasonCode, StageEnv};

/// `value`, filled in, judged as the recipe args.
fn judge(w: &World, value: &Value) -> Judgement {
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    w.judge(&args(filled))
}

/// Every value of `values` that `w` judges Open, as a failure line.
fn opened(w: &World, values: &[Value]) -> Vec<String> {
    values
        .iter()
        .filter_map(|value| {
            let judgement = judge(w, value);
            open(&judgement).then(|| format!("{value}: Open {:?}", judgement.reads))
        })
        .collect()
}

/// Every value of `values` that `w` does not judge Open, as a failure line.
fn closed(w: &World, values: &[Value]) -> Vec<String> {
    values
        .iter()
        .filter_map(|value| {
            let judgement = judge(w, value);
            (!open(&judgement)).then(|| format!("{value}: {:?}", judgement.verdict))
        })
        .collect()
}

/// The world with `X` (`zz`) in the launch environment, so a reference to
/// it that the judge expands from there names the absent `izzcu` beside
/// the clinical `icu`.
fn world() -> World {
    let mut w = World::new();
    w.env.insert("X".into(), "zz".into());
    w
}

/// Write `text` (filled in) to `{T}/work/<name>`.
fn write(w: &World, name: &str, text: &str) {
    std::fs::write(w.t.join("work").join(name), w.fill(text)).expect("a file");
}

/// The repair-round-2 regression: `blut run cached.toml` names its plan
/// after the file, so the plan's name is a token that reads the DAG file
/// beside it (§3.3 items 6 and 7). Judged as a generic config, its `sh`
/// was a plain field, and any shell operator in it made every such launch
/// Restricted. A config that is a BLUT DAG file is judged with the DAG
/// schema: `sh` is a shell script, `run` an argv, and each node's command
/// environment is the base, `[defaults]` and its own `env` and `env_pass`.
/// A DAG whose script reads a withheld path, or a variable the node is not
/// handed, is withheld; a file that is not a DAG stays a generic config,
/// whose shell text under any other key is unjudgeable (fail closed).
#[test]
fn a_dag_file_a_token_reads_is_judged_with_the_dag_schema() {
    let w = world();
    write(
        &w,
        "cached.toml",
        r#"version = 1

[defaults]
env_pass = ["PUB"]

[[node]]
id = "a"
sh = "test -n \"$PUB\" && cat $PUB/y.edf > out.txt && echo run >> runs.log"
outputs = ["out.txt"]

[[node]]
id = "b"
run = ["sh", "-c", "cat out.txt | tee copy.txt"]
after = ["a"]
"#,
    );
    write(
        &w,
        "ward.toml",
        r#"version = 1

[[node]]
id = "a"
sh = "cat {T}/srv/ward7/rec.edf > out.txt"
"#,
    );
    write(
        &w,
        "unpassed.toml",
        r#"version = 1

[[node]]
id = "a"
sh = "cat $PUB/y.edf > out.txt"
"#,
    );
    write(
        &w,
        "hidden.toml",
        r#"version = 1

[[node]]
id = "a"
sh = "cat {T}/srv/open/i${X}cu/rec.edf > out.txt"
"#,
    );
    write(
        &w,
        "notdag.yaml",
        "steps:\n  - run: cat {T}/srv/pub/y.edf > out.txt\n",
    );
    let failures = closed(
        &w,
        &[
            json!({"plan": "cached"}),
            json!({"argv": ["blut", "run", "cached.toml"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    for value in [json!({"plan": "ward"}), json!({"plan": "ward.toml"})] {
        let judgement = judge(&w, &value);
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{value}: {:?}",
            judgement.verdict
        );
    }
    let failures = opened(
        &w,
        &[
            json!({"plan": "unpassed"}),
            json!({"plan": "hidden"}),
            json!({"plan": "notdag"}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same regression at a node's start: once the job has started, a
/// token of the plan (its `launch` key) reads the job's own `launch.json`
/// by its prefix, and as a config its binary path and code hash were not
/// open, so every DAG node launched on another host was withheld at its
/// start (`route_ssh`). A config in the job's own directory is open to the
/// job and is not parsed; the same file anywhere else is.
#[test]
fn a_config_in_the_jobs_own_directory_is_not_parsed() {
    let w = world();
    let own = w.t.join("jobs").join(super::world::OWN);
    std::fs::create_dir_all(&own).expect("the job's directory");
    std::fs::write(
        own.join("launch.json"),
        w.fill(r#"{"binary": "{T}/srv/ward7/rec.edf"}"#),
    )
    .expect("a file");
    let judgement = judge(&w, &json!({"launch": "ssh:fake"}));
    assert!(open(&judgement), "{:?}", judgement.verdict);
    let elsewhere = world();
    write(
        &elsewhere,
        "launch.json",
        r#"{"binary": "{T}/srv/ward7/rec.edf"}"#,
    );
    let judgement = judge(&elsewhere, &json!({"launch": "ssh:fake"}));
    assert!(!open(&judgement), "{:?}", judgement.reads);
}

/// AL-E1: a `node` or `node_gpu` stage runs its NodeArgs' `run` as an
/// argv, with a command node's clean environment. Before the fix the
/// judge read `run` as plain text in the launch's environment, so
/// `sh -c '…${X}…'` read `izzcu` (absent, open) where the node's shell
/// reads the clinical `icu`. What names only open data stays Open.
#[test]
fn a_node_stages_run_is_a_command() {
    let w = world();
    let node = |run: Value| json!({"v": 1, "id": "cb:train", "code": "c0de", "run": run});
    let failures = opened(
        &w,
        &[
            node(json!(["sh", "-c", "cat {T}/srv/open/i${X}cu/rec.edf"])),
            node(json!([
                "python",
                "t.py",
                "--data",
                "{T}/srv/open/i${X}cu/rec.edf"
            ])),
            json!({"nodes": [{"stage": "node_gpu", "args": node(json!(["bash", "-c", "cat {T}/srv/open/i${X}cu/rec.edf"]))}]}),
            // An argv entry exec'd as it is may hold a command list.
            node(json!(["python", "t.py", "--data", "{T}/srv/ward7/rec.edf"])),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let failures = closed(
        &w,
        &[
            node(json!([
                "python",
                "t.py",
                "--data",
                "{T}/srv/pub/y.edf",
                "--out",
                "{out}"
            ])),
            node(json!(["sh", "-c", "python t.py > log.txt"])),
            json!({"v": 1, "id": "cb:x", "code": "c0de", "run": ["sh", "-c", "cat $PUB/y.edf"], "env_pass": ["PUB"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// AL-E2: the engine sets a command's checkpoint, drain, nested-launch and
/// GPU variables after its own `env` and `env_pass`, and a node stage sets
/// its interpreter's and output variables, so the value the judge would
/// read from the launch (or from the node's `env_pass`) is not the one the
/// job sees. A reference to one is unjudgeable, in a command node and in
/// any other leaf; the run-facts variables still read their value.
#[test]
fn a_variable_the_engine_sets_is_unjudgeable() {
    let mut w = world();
    let pub_dir = w.fill("{T}/srv/pub");
    for name in [
        "BLUT_CHECKPOINT_DIR",
        "BLUT_DRAIN_FILE",
        "BLUT_PARENT_LEASE",
        "CUDA_VISIBLE_DEVICES",
        "BLUT_OUT_DIR",
        "VIRTUAL_ENV",
    ] {
        w.env.insert(name.into(), pub_dir.clone());
    }
    let failures = opened(
        &w,
        &[
            json!({"shell": "cat $BLUT_CHECKPOINT_DIR/y.edf", "env_pass": ["BLUT_CHECKPOINT_DIR"], "checkpoint": true}),
            json!({"argv": ["sh", "-c", "cat ${BLUT_DRAIN_FILE}/y.edf"], "env_pass": ["BLUT_DRAIN_FILE"]}),
            json!({"shell": "cat $BLUT_PARENT_LEASE/y.edf", "env_pass": ["BLUT_PARENT_LEASE"]}),
            json!({"shell": "cat $CUDA_VISIBLE_DEVICES/y.edf", "env_pass": ["CUDA_VISIBLE_DEVICES"]}),
            json!({"v": 1, "id": "cb:x", "code": "c0de", "run": ["sh", "-c", "cat $BLUT_OUT_DIR/y.edf"], "env_pass": ["BLUT_OUT_DIR"]}),
            json!({"v": 1, "id": "cb:x", "code": "c0de", "run": ["sh", "-c", "cat $VIRTUAL_ENV/y.edf"], "env_pass": ["VIRTUAL_ENV"]}),
            // A stage that is not a command node: a trainer handed the
            // checkpoint directory expands it itself.
            json!({"resume": "$BLUT_CHECKPOINT_DIR/y.edf"}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // The run facts are what the engine hands every process, and win.
    let env = StageEnv::new(
        [("BLUT_JOB_DIR".to_string(), "stale".to_string())],
        &[("BLUT_JOB_DIR".to_string(), pub_dir.clone())],
    );
    let node = json!({"shell": "x"});
    assert_eq!(
        env.command(node.as_object().unwrap()).get("BLUT_JOB_DIR"),
        Some(&pub_dir)
    );
    assert!(!env.unknown().contains("BLUT_JOB_DIR"));
    assert!(env.unknown().contains("BLUT_CHECKPOINT_DIR"));
}

/// AL-E3: a variable of the launching process whose value is not UTF-8
/// was judged as its lossy form, which names another path. It is left out
/// of the stage environment and its name is unknown, so a reference to it
/// is unjudgeable; a command node, which `commands::stage` hands only UTF-8
/// values, does not have it at all.
#[cfg(unix)]
#[test]
fn a_value_that_is_not_utf8_is_unjudgeable() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt as _;
    let env = StageEnv::of_os(
        [
            (
                OsString::from("RAW"),
                OsString::from_vec(b"/srv/i\xffcu".to_vec()),
            ),
            (OsString::from("OK"), OsString::from("/srv/pub")),
        ],
        &[],
    );
    assert_eq!(env.get("RAW"), None);
    assert!(env.unknown().contains("RAW"));
    assert_eq!(env.get("OK").map(String::as_str), Some("/srv/pub"));
    let node = json!({"shell": "x", "env_pass": ["RAW", "OK"]});
    let command = env.command(node.as_object().unwrap());
    assert!(!command.contains_key("RAW"));
    assert_eq!(command.get("OK").map(String::as_str), Some("/srv/pub"));
    // A launch that hands a stage the variable is unjudgeable; one that
    // hands it a UTF-8 one is judged.
    let w = world();
    let judged = |value: Value| {
        let base = crate::custody::JudgeBase {
            launch: &w.launch,
            env: &env,
            scope: &w.scope,
            bounds: crate::custody::Bounds::DEFAULT,
        };
        let tenant = crate::tenant::Tenant::parse("research/prod").expect("a tenant");
        crate::custody::judge_launch(&base, &args(value), &tenant, &w.fake)
    };
    for value in [
        json!({"env_pass": ["RAW"]}),
        json!({"shell": "python t.py", "env_pass": ["RAW"]}),
    ] {
        let judgement = judged(value.clone());
        assert!(
            codes(&judgement).contains(&ReasonCode::Unjudgeable),
            "{value}: {:?}",
            judgement.verdict
        );
    }
    assert!(open(&judged(json!({"env_pass": ["OK"]}))));
}

/// AL-E4: a program that resets or replaces the environment of the command
/// it runs (`sudo`, `su`, `doas`, `runuser`, `env -i`, `ssh`, `tmux`,
/// `nix-shell`, a batch submitter, a shell that reads startup files) runs
/// it with variables the judge does not know, so a reference after it is
/// unjudgeable. The same reference after `sh -c` or a plain `env` reads
/// what the node is handed.
#[test]
fn a_reference_after_a_program_that_replaces_the_environment_is_unjudgeable() {
    let w = world();
    let icu = "cat {T}/srv/open/i${X}cu/rec.edf";
    let pass = |value: Value| {
        let mut value = value;
        value["env_pass"] = json!(["X"]);
        value
    };
    let failures = opened(
        &w,
        &[
            pass(json!({"argv": ["sudo", "sh", "-c", icu]})),
            pass(json!({"argv": ["env", "-i", "sh", "-c", icu]})),
            pass(json!({"argv": ["env", "--ignore-environment", "sh", "-c", icu]})),
            pass(json!({"argv": ["env", "-u", "X", "sh", "-c", icu]})),
            pass(json!({"argv": ["ssh", "host", icu]})),
            pass(json!({"argv": ["su", "-c", icu, "u"]})),
            pass(json!({"argv": ["doas", "sh", "-c", icu]})),
            pass(json!({"argv": ["tmux", "new-session", "-d", icu]})),
            pass(json!({"argv": ["nix-shell", "--pure", "--run", icu]})),
            pass(json!({"argv": ["sbatch", "--export=NONE", "--wrap", icu]})),
            pass(json!({"argv": ["bash", "-l", "-c", icu]})),
            pass(json!({"argv": ["zsh", "-c", icu]})),
            pass(json!({"shell": format!("sudo sh -c '{icu}'")})),
            pass(json!({"shell": format!("env -i sh -c '{icu}'")})),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let failures = closed(
        &w,
        &[
            json!({"argv": ["sh", "-c", "cat $PUB/y.edf"], "env_pass": ["PUB"]}),
            json!({"argv": ["env", "sh", "-c", "cat $PUB/y.edf"], "env_pass": ["PUB"]}),
            json!({"argv": ["sudo", "cat", "{T}/srv/pub/y.edf"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// AL-R10: a name a script binds is checked against the names the launch
/// spells, but those were read from the raw text only, so a binding whose
/// name is quoted (`export D'X'=c`) was not seen and the judge read the
/// script's `${DX}` with the environment's value (`izzu`, absent) where the
/// shell reads `icu`. The names of every form are spelled, and so is every
/// name a script binds. (Before this round the word grammar already
/// refused each such launch: a quote or a backslash inside a word is
/// unjudgeable, so the rule did not hang on it alone.)
#[test]
fn al_r10_a_name_a_script_binds_under_quotes_is_spelled() {
    let mut w = world();
    w.env.insert("DX".into(), "zz".into());
    let failures = opened(
        &w,
        &[
            json!({"shell": "export D'X'=c; cat {T}/srv/open/i${DX}u/rec.edf", "env_pass": ["DX"]}),
            json!({"shell": "export \"DX\"=c; cat {T}/srv/open/i${DX}u/rec.edf", "env_pass": ["DX"]}),
            json!({"shell": "export D\\X=c; cat {T}/srv/open/i${DX}u/rec.edf", "env_pass": ["DX"]}),
            json!({"argv": ["sh", "-c", "export D'X'=c; cat {T}/srv/open/i${DX}u/rec.edf"], "env_pass": ["DX"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // The same script with the name unbound reads the environment's value.
    let failures = closed(
        &w,
        &[json!({"shell": "cat {T}/srv/open/i${DX}u/rec.edf", "env_pass": ["DX"]})],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// AL-R11: `time` skipped only `-p`, so `time -- printf -v "$N" …` made
/// `--` the command word and the `printf -v` binding was never refused.
/// AL-R12: `wait -p` was refused only as `-p` at the start of a word, not
/// in a flag cluster (`wait -fp`).
#[test]
fn al_r11_r12_bindings_behind_time_and_clustered_flags_are_unjudgeable() {
    let mut w = world();
    w.env.insert("N".into(), "D".into());
    w.env.insert("D".into(), w.fill("{T}/srv/open/x"));
    let failures = opened(
        &w,
        &[
            json!({"shell": "time -- printf -v \"$N\" %s {T}/srv/open/i; cat ${D}cu/rec.edf", "env_pass": ["N", "D"]}),
            json!({"shell": "time -p -- printf -v \"$N\" %s {T}/srv/open/i; cat ${D}cu/rec.edf", "env_pass": ["N", "D"]}),
            json!({"shell": "sleep 1 & wait -fp \"$N\"; cat ${D}cu/rec.edf", "env_pass": ["N", "D"]}),
            json!({"shell": "sleep 1 & wait -n -fp \"$N\"; cat ${D}cu/rec.edf", "env_pass": ["N", "D"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let failures = closed(
        &w,
        &[
            json!({"shell": "time -p cat {T}/srv/pub/y.edf"}),
            json!({"shell": "sleep 1 & wait -n"}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// AL-R13: a command that runs a script may not set, through its `env` or
/// `env_pass`, a variable that makes a shell read a startup file or a
/// command: zsh's `ZDOTDIR`, `NULLCMD` and `READNULLCMD`, fish's and nu's
/// `XDG_CONFIG_HOME`, as it may not set `BASH_ENV`.
#[test]
fn al_r13_a_shells_startup_variables_may_not_be_set() {
    let w = world();
    let failures = opened(
        &w,
        &[
            json!({"argv": ["zsh", "-c", "true"], "env": {"ZDOTDIR": "{T}/srv/pub"}}),
            json!({"argv": ["zsh", "-c", "true"], "env": {"NULLCMD": "cat"}}),
            json!({"argv": ["zsh", "-c", "true"], "env": {"READNULLCMD": "cat"}}),
            json!({"argv": ["fish", "-c", "true"], "env": {"XDG_CONFIG_HOME": "{T}/srv/pub"}}),
            json!({"shell": "true", "env": {"ZDOTDIR": "{T}/srv/pub"}}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// AL-R14: after a program that hands its arguments to a shell, the text
/// from each word that begins a construct is read again as a script, and
/// nested runners did so again at each level: four runners, each followed
/// by 31 assignments, took about 31^4 readings of a text of up to 32 KiB,
/// hours of work for one leaf. Each text is read once per depth, and the
/// text read is bounded (past the bound the script is outside the
/// grammar), so it is read in moments; a chain of plain words is read
/// whole.
#[test]
fn al_r14_a_runner_chain_is_read_within_a_bound() {
    let within = |text: String| {
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(crate::custody::shell::script(&text).is_some());
        });
        receive.recv_timeout(Duration::from_secs(20))
    };
    let heavy = format!("ssh {}", format!("A={} ", "x".repeat(256)).repeat(31));
    assert!(
        within(heavy.repeat(4)).is_ok(),
        "the script was not read within 20 s"
    );
    let light = format!("ssh {}", "time ".repeat(31));
    assert_eq!(within(light.repeat(4)), Ok(true));
}

/// AL-R15: a `?` glob was seen only at the end of a white-space word, so
/// in a list or a call (`ic?,notes.txt`, `f(ic?)`) it was stripped as
/// trailing punctuation of an item and named nothing, while a stage that
/// splits the list and globs the item reads the clinical `icu`.
#[test]
fn al_r15_a_glob_inside_a_list_or_call_is_read() {
    let mut w = world();
    w.launch.cwd = w.t.join("srv/open");
    let failures = opened(
        &w,
        &[
            json!({"subjects": "ic?,notes.txt"}),
            json!({"subjects": "f(ic?)"}),
            json!({"subjects": "notes.txt,ic?"}),
            json!({"argv": ["python", "t.py", "--subjects=ic?,notes.txt"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let failures = closed(
        &w,
        &[
            json!({"subjects": "notes.txt,other"}),
            json!({"question": "is it ready?"}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
