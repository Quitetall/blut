// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! One test per AL-R finding the fix round closes (AL-R1, AL-R2, AL-R5 to
//! AL-R9) and the structural fix (AL-R-DESIGN): a shell script is judged
//! only when it parses into the narrow script grammar, and what it reads
//! is what the stage environment gives it.

use serde_json::{Value, json};

use super::world::{J1, J9, WARD_ID, World, codes, has_read, open};
use crate::custody::{Bounds, Judgement, LaunchBase, LaunchInputs, Origin, Read, ReasonCode};

/// `value` (filled in) as one node's args.
fn node(w: &World, value: &Value) -> LaunchInputs {
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    LaunchInputs {
        values: vec![(Origin::Node { id: "n".into() }, filled)],
        ..Default::default()
    }
}

fn judge_in(w: &World, launch: &LaunchBase, value: &Value) -> Judgement {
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
            let judgement = judge_in(w, launch, value);
            (open(&judgement) || !codes(&judgement).contains(&code))
                .then(|| format!("{value}: {:?} {:?}", judgement.verdict, judgement.reads))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each value judged in `launch` is not Open.
fn all_restricted(w: &World, launch: &LaunchBase, values: &[Value]) {
    let failures: Vec<String> = values
        .iter()
        .filter_map(|value| {
            let judgement = judge_in(w, launch, value);
            open(&judgement).then(|| format!("{value}: {:?}", judgement.reads))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each value judged in `launch` is Open.
fn all_open(w: &World, launch: &LaunchBase, values: &[Value]) {
    let failures: Vec<String> = values
        .iter()
        .filter_map(|value| {
            let judgement = judge_in(w, launch, value);
            (!open(&judgement)).then(|| format!("{value}: {:?}", judgement.verdict))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The world with `D` in the stage environment (empty, so a script that
/// reads it from there names an absent path), `N` naming it, and open
/// folders beside the clinical one and inside `srv/pub`.
fn world() -> World {
    let mut w = World::new();
    w.env.insert("D".into(), String::new());
    w.env.insert("N".into(), "D".into());
    std::fs::create_dir_all(w.t.join("srv/open/empty")).expect("a folder");
    std::fs::create_dir_all(w.t.join("srv/pub/sub")).expect("a folder");
    w
}

/// AL-R1: a word that ends in `?` is a glob to a stage that globs it, in
/// an `argv` entry and any other leaf as in a script: each entry of a base
/// it matches is read (`ic?`, `i??` and `???` match `icu`), while a
/// question in prose that matches nothing stays Open.
#[test]
fn al_r1_a_trailing_question_mark_reads_what_it_matches() {
    let w = world();
    let in_open = launch_in(&w, "srv/open");
    all_have(
        &w,
        &in_open,
        &[
            json!({"argv": ["python", "glob.py", "ic?"]}),
            json!({"argv": ["python", "glob.py", "i??"]}),
            json!({"argv": ["python", "glob.py", "???"]}),
            json!({"argv": ["python", "glob.py", "--data=ic?"]}),
            json!({"data_glob": "ic?"}),
            json!({"data_glob": "x,i??"}),
            json!({"argv": ["python", "glob.py", "../open/ic?"]}),
            json!("--shards ic?."),
        ],
        ReasonCode::RestrictedRecord,
    );
    // `.?` matches `..`, which no listing holds.
    all_have(
        &w,
        &in_open,
        &[json!({"argv": ["python", "glob.py", ".?"]})],
        ReasonCode::Unresolvable,
    );
    // A glob in a script, and one after a path, as before.
    all_have(
        &w,
        &in_open,
        &[
            json!({"shell": "ls ic?"}),
            json!({"shell": "ls i??"}),
            json!({"shell": "ls i*u"}),
            json!({"shell": "ls [i]cu"}),
        ],
        ReasonCode::Unjudgeable,
    );
    // Any other glob a program may expand, in any field.
    all_restricted(
        &w,
        &in_open,
        &[
            json!({"argv": ["python", "glob.py", "{T}/srv/open/i??"]}),
            json!({"argv": ["python", "glob.py", "{T}/srv/o?en/icu/rec.edf"]}),
            json!({"argv": ["python", "glob.py", "i?u"]}),
            json!({"argv": ["python", "glob.py", "?cu"]}),
            json!({"argv": ["python", "glob.py", "ic?/rec.edf"]}),
            json!({"argv": ["python", "glob.py", "i*u"]}),
            json!({"argv": ["python", "glob.py", "[i]cu"]}),
            json!({"data_glob": "i?u/rec.edf"}),
            json!({"data_glob": "{T}/srv/open/i*"}),
            json!({"data_glob": "{T}/srv/op??/icu"}),
        ],
    );
    all_open(
        &w,
        &w.launch.clone(),
        &[
            json!("is it ready?"),
            json!({"argv": ["python", "train.py", "--title", "ready?"]}),
            json!({"note": "done?? yes!"}),
        ],
    );
}

/// AL-R2: a variable a script reads that the launch binds anywhere is not
/// read from the stage environment: a node's `env` key, an assignment, and
/// each binder (`local`, `typeset`, `readonly`, `read -r`, `mapfile`).
/// An `env_pass` entry passes the environment's value and binds nothing.
#[test]
fn al_r2_a_variable_the_launch_binds_is_not_the_environments() {
    let w = world();
    let launch = w.launch.clone();
    all_have(
        &w,
        &launch,
        &[
            json!({"shell": "cat {T}/srv/open/${D}u/rec.edf", "env": {"D": "ic"}}),
            json!({"argv": ["sh", "-c", "cat {T}/srv/open/${D}u/rec.edf"], "env": {"D": "ic"}}),
            json!({"shell": "D={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "local D={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "typeset D={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "readonly D={T}/srv/open/ic; cat ${D}u/rec.edf"}),
            json!({"shell": "read -r D < train.py; cat ${D}u/rec.edf"}),
            json!({"shell": "mapfile D < train.py; cat ${D}u/rec.edf"}),
            json!({"shell": "cat ${NOPE}u/rec.edf"}),
        ],
        ReasonCode::Unjudgeable,
    );
    all_open(
        &w,
        &launch,
        &[
            json!({"shell": "python train.py --out $OUT/model.bin", "env_pass": ["OUT"]}),
            json!({"shell": "python train.py --out $OUT/model.bin", "env": {"SEED": "1"}, "env_pass": ["OUT"]}),
        ],
    );
}

/// AL-R5: a bare word asks the stores: a job id (restricted or unknown),
/// a record's id and name, and a hash prefix the stores know are reads.
#[test]
fn al_r5_bare_ids_and_names_are_reads() {
    let w = world();
    let launch = w.launch.clone();
    let cases = [
        (json!({"from": "{J1}"}), ReasonCode::WithheldJob),
        (
            json!({"argv": ["python", "t.py", "--from", "{J1}"]}),
            ReasonCode::WithheldJob,
        ),
        (json!({"from": "{J9}"}), ReasonCode::UnknownJob),
        (json!({"record": WARD_ID}), ReasonCode::RestrictedRecord),
        (
            json!({"record": "Ward 7 ICU"}),
            ReasonCode::RestrictedRecord,
        ),
        (
            json!({"hash": "c0ffee11c0ff"}),
            ReasonCode::RestrictedRecord,
        ),
    ];
    for (value, code) in cases {
        let judgement = judge_in(&w, &launch, &value);
        assert!(
            !open(&judgement) && codes(&judgement).contains(&code),
            "{value}: {:?}",
            judgement.verdict
        );
    }
    let judgement = judge_in(&w, &launch, &json!({"from": "{J1}"}));
    assert!(has_read(&judgement, &Read::Run { value: J1.into() }));
    assert!(!open(&judge_in(&w, &launch, &json!({"from": J9}))));
}

/// AL-R6: an `argv` that runs a shell is read whole, so a name bound in
/// one entry and read in another is not the environment's (`env D=… sh
/// -c`, an `ssh` command split over entries, an assignment after the
/// script).
#[test]
fn al_r6_argv_entries_bind_for_each_other() {
    let w = world();
    let launch = w.launch.clone();
    all_have(
        &w,
        &launch,
        &[
            json!({"argv": ["env", "D={T}/srv/open/ic", "sh", "-c", "cat ${D}u/rec.edf"]}),
            json!({"argv": ["ssh", "localhost", "D={T}/srv/open/ic;", "cat", "${D}u/rec.edf"]}),
            json!({"argv": ["sh", "-c", "cat ${D}u/rec.edf", "D={T}/srv/open/ic"]}),
            json!({"argv": ["ssh", "localhost", "cd", "{T}/srv;", "cat", "ward7/rec.edf"]}),
            json!({"argv": ["ssh", "localhost", ".", "./defs.sh"]}),
            // `printf -v "$N"` split over entries binds `D` (`N` is `D`).
            json!({"argv": ["ssh", "localhost", "printf", "-v", "$N", "{T}/srv/open/ic;", "cat", "${D}u/rec.edf"]}),
        ],
        ReasonCode::Unjudgeable,
    );
}

/// AL-R7: a binding whose name is computed (`env $N=…`, `declare "$N=…"`,
/// `printf -v "$N"`), and `env` or `sudo` binding a name the script reads,
/// are unjudgeable.
#[test]
fn al_r7_computed_and_precommand_bindings_are_unjudgeable() {
    let w = world();
    let launch = w.launch.clone();
    all_have(
        &w,
        &launch,
        &[
            json!({"shell": "env $N={T}/srv/open/ic sh -c 'cat ${D}u/rec.edf'"}),
            json!({"shell": "env \"$N={T}/srv/open/ic\" sh -c 'cat ${D}u/rec.edf'"}),
            json!({"argv": ["env", "$N={T}/srv/open/ic", "sh", "-c", "cat ${D}u/rec.edf"]}),
            json!({"shell": "declare \"$N={T}/srv/open/ic\"; cat ${D}u/rec.edf"}),
            json!({"shell": "printf -v \"$N\" x; cat ${D}u/rec.edf"}),
            json!({"shell": "sudo D={T}/srv/open/ic sh -c 'cat ${D}u/rec.edf'"}),
            json!({"shell": "env D={T}/srv/open/ic sh -c 'cat ${D}u/rec.edf'"}),
        ],
        ReasonCode::Unjudgeable,
    );
}

/// AL-R8: sourcing after `command`, `builtin` or `exec`, with flags or a
/// redirection before it, or after an assignment or `if`, is unjudgeable
/// (in a folder where nothing else the script names is withheld).
#[test]
fn al_r8_sourcing_behind_a_prefix_is_unjudgeable() {
    let w = world();
    let in_pub = launch_in(&w, "srv/pub");
    all_have(
        &w,
        &in_pub,
        &[
            json!({"shell": "command . ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "command -p . ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "exec . ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "builtin source ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "builtin . ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "2>/dev/null . ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "x=1 . ./defs.sh; cat $OUT/model.bin"}),
            json!({"shell": "if . ./defs.sh; then cat $OUT/model.bin; fi"}),
            json!({"shell": "watch . ./defs.sh"}),
        ],
        ReasonCode::Unjudgeable,
    );
    // The control: the same folder and outputs, without sourcing.
    all_open(
        &w,
        &in_pub,
        &[json!({"shell": "cat y.edf > $OUT/model.bin", "env_pass": ["OUT"]})],
    );
}

/// AL-R9: a script's `~` and its `HOME` are unjudgeable, since the script
/// may rebind `HOME` (with the launch's home in an open root, where a
/// `~` would otherwise be open), and so is a command whose environment
/// sets a variable the shell reads (`HOME`, `BASH_ENV`, `IFS`, `ENV`).
#[test]
fn al_r9_tilde_and_home_in_a_script_are_unjudgeable() {
    let w = world();
    let mut home_open = launch_in(&w, "srv/pub");
    home_open.home = Some(w.t.join("srv/pub/sub"));
    all_have(
        &w,
        &home_open,
        &[
            json!({"shell": "HOME={T}/srv/open/empty; cat ~/../icu/rec.edf"}),
            json!({"shell": "HOME={T}/srv/open/empty cat ~/../icu/rec.edf"}),
            json!({"shell": "export HOME={T}/srv/open/empty; cat ~/../icu/rec.edf"}),
            json!({"shell": "cat ~/../y.edf"}),
            json!({"shell": "cat x ~"}),
            json!({"argv": ["sh", "-c", "cat ~/../y.edf"]}),
            // A variable the shell reads, set by the command's environment.
            json!({"shell": "cat y.edf", "env": {"HOME": "{T}/srv/open/empty"}}),
            json!({"shell": "cat y.edf", "env": {"BASH_ENV": "./defs.sh"}}),
            json!({"argv": ["bash", "-c", "cat y.edf"], "env": {"IFS": "/"}}),
            json!({"shell": "cat y.edf", "env_pass": ["ENV"]}),
        ],
        ReasonCode::Unjudgeable,
    );
    all_open(
        &w,
        &home_open,
        &[json!({"shell": "cat y.edf", "env": {"SEED": "1"}, "env_pass": ["OUT"]})],
    );
    // Outside a script, `~` is the launch's home, as before.
    let judgement = w.judge_with(
        &home_open,
        &super::world::args(Value::String("~/../y.edf".into())),
        Bounds::DEFAULT,
    );
    assert!(open(&judgement), "{:?}", judgement.verdict);
}

/// AL-R-DESIGN: a shell script is judged only when it parses into the
/// narrow script grammar; anything outside it is unjudgeable, in every
/// quoting and nested in any quoted part. Scripts inside it stay Open.
#[test]
fn al_r_design_scripts_outside_the_grammar_are_unjudgeable() {
    let w = world();
    let in_pub = launch_in(&w, "srv/pub");
    all_have(
        &w,
        &in_pub,
        &[
            // Base moves, in any quoting (AL-R3), and in a nested script.
            json!({"shell": "c'd' sub; cat y.edf"}),
            json!({"shell": "\"c\"d sub; cat y.edf"}),
            json!({"shell": "\\cd sub; cat y.edf"}),
            json!({"shell": "c\\d sub; cat y.edf"}),
            json!({"shell": "sh -c 'cd sub; cat y.edf'"}),
            json!({"shell": "ssh localhost cd /x \\; cat y.edf"}),
            // Code and expansions the judge cannot follow.
            json!({"shell": "cat {y,z}.edf"}),
            json!({"shell": "(cat y.edf)"}),
            json!({"shell": "f() { cat y.edf; }; f"}),
            json!({"shell": "cat <<EOF\ny.edf\nEOF"}),
            json!({"shell": "cat y.edf # and more"}),
            json!({"shell": "eval cat y.edf"}),
            json!({"shell": "for f in y.edf; do cat $f; done"}),
            json!({"shell": "IFS=/ cat y.edf"}),
            json!({"shell": "cat $PWD/y.edf"}),
            json!({"shell": "cat ${OUT:-x}"}),
            json!({"shell": "sh -c \"cat *.edf\""}),
            json!({"argv": ["bash", "-c", "cat y.edf; . ./defs.sh"]}),
        ],
        ReasonCode::Unjudgeable,
    );
    all_open(
        &w,
        &in_pub,
        &[
            json!({"shell": "python train.py --out $OUT/model.bin", "env_pass": ["OUT"]}),
            json!({"shell": "export CUDA_VISIBLE_DEVICES=0 && python train.py --out $OUT/model.bin", "env_pass": ["OUT"]}),
            json!({"shell": "set -euo pipefail\ncat y.edf | tee $OUT/log.txt\necho \"done\" > $OUT/ok", "env_pass": ["OUT"]}),
            json!({"shell": "if test -f y.edf; then cat y.edf > $OUT/x; fi", "env_pass": ["OUT"]}),
            json!({"shell": "cat 'rec 1.edf' > \"$OUT/a b\" 2>&1", "env_pass": ["OUT"]}),
            json!({"argv": ["bash", "-c", "python train.py --out \"$OUT/model.bin\""], "env_pass": ["OUT"]}),
            json!({"argv": ["sh", "-c", "ls ."]}),
        ],
    );
}
