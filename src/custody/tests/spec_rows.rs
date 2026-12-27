// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge's spec-coverage rows (docs/EXPORT_BOUNDARY.md §3.2,
//! §3.3, §3.6): the places a review of the judge against its written spec
//! found the code giving Open where the spec forbids it (D1 to D4), and
//! the rules no test held (T1 to T9).

use serde_json::{Value, json};

use super::world::{J1, OWN, World, args, codes, open};
use crate::custody::{
    Bounds, JudgeBase, Judgement, LaunchInputs, Origin, ReasonCode, StageEnv, judge_launch,
};
use crate::tenant::Tenant;

/// The world with `X` (`zz`) in the launch environment: a reference to it
/// the judge expands from there names the absent `izzcu` beside the
/// clinical `icu`.
fn world() -> World {
    let mut w = World::new();
    w.env.insert("X".into(), "zz".into());
    w
}

/// `value` with `{T}` and the ids filled in.
fn fill(w: &World, value: &Value) -> Value {
    serde_json::from_str(&w.fill(&value.to_string())).expect("json")
}

/// `value`, filled in, judged as `origin` in a stage environment whose
/// run-facts variables are `run_env` (filled in).
fn judge_as(w: &World, origin: Origin, value: &Value, run_env: &[(&str, &str)]) -> Judgement {
    let run_env: Vec<(String, String)> = run_env
        .iter()
        .map(|(name, value)| ((*name).to_string(), w.fill(value)))
        .collect();
    let env = StageEnv::new(w.env.clone(), &run_env);
    let tenant = Tenant::parse("research/prod").expect("an open tenant");
    let base = JudgeBase {
        launch: &w.launch,
        env: &env,
        scope: &w.scope,
        bounds: Bounds::DEFAULT,
    };
    let inputs = LaunchInputs {
        values: vec![(origin, fill(w, value))],
        ..Default::default()
    };
    judge_launch(&base, &inputs, &tenant, &w.fake)
}

/// `value`, filled in, judged as the recipe args.
fn judge(w: &World, value: &Value) -> Judgement {
    w.judge(&args(fill(w, value)))
}

/// A failure line for `what` when `judgement` lacks `code`.
fn lacks(what: &str, judgement: &Judgement, code: ReasonCode) -> Option<String> {
    (!codes(judgement).contains(&code)).then(|| format!("{what}: {:?}", judgement.verdict))
}

/// Each value of `values` whose judgement lacks `code`, as a failure line.
fn without(w: &World, code: ReasonCode, values: &[Value]) -> Vec<String> {
    values
        .iter()
        .filter_map(|value| {
            let judgement = judge(w, value);
            (!codes(&judgement).contains(&code))
                .then(|| format!("{value}: {:?}", judgement.verdict))
        })
        .collect()
}

/// Each value of `values` that `w` does not judge Open, as a failure line.
fn closed(w: &World, values: &[Value]) -> Vec<String> {
    values
        .iter()
        .filter_map(|value| {
            let judgement = judge(w, value);
            (!open(&judgement)).then(|| format!("{value}: {:?}", judgement.verdict))
        })
        .collect()
}

/// Write `text` (filled in) to `{T}/<rel>`.
fn write(w: &World, rel: &str, text: &str) {
    let path = w.t.join(rel);
    std::fs::create_dir_all(path.parent().expect("a parent")).expect("a directory");
    std::fs::write(path, w.fill(text)).expect("a file");
}

/// Every environment name of [`World`], so a command node passed them all
/// starts with the stage environment's variables.
const WORLD_NAMES: [&str; 5] = ["CLIN", "DATA", "JOB1", "OUT", "PUB"];

/// D1: a `node` or `node_gpu` stage's args may name a Python function
/// (`call`) instead of an argv (`run`, which `NodeArgs` then leaves out).
/// The stage runs it with a command node's environment and the variables
/// it sets on its program (`NODE_ENV`), but the judge took only an object
/// with a `run` list for a node's args, so it read the args of a `call`
/// node in the launch's environment: `${X}` read `zz` (`izzcu`, absent and
/// open) where the program, not handed `X`, reads the clinical `icu`, and
/// `$VIRTUAL_ENV` read the launch's value where the stage sets its own.
/// (The review's `x${VIRTUAL_ENV}` row was already unjudgeable: an absent
/// span's rest ends at the brace.)
#[test]
fn d1_a_call_node_is_a_command_node() {
    let w = world();
    let call =
        |args: Value| json!({"v": 1, "id": "cb:x", "code": "c0de", "call": "m:f", "args": args});
    let mut failures = Vec::new();
    for value in [
        call(json!({"data": "{T}/srv/open/i${X}cu/rec.edf"})),
        call(json!({"data": "{T}/srv/pub/x${VIRTUAL_ENV}"})),
        // A node stage's args with neither a `run` nor a `call` is still
        // one.
        json!({"v": 1, "id": "cb:x", "code": "c0de", "args": {"data": "{T}/srv/open/i${X}cu/rec.edf"}}),
    ] {
        for origin in [Origin::Node { id: "x".into() }, Origin::RecipeArgs] {
            let judgement = judge_as(&w, origin.clone(), &value, &[]);
            failures.extend(lacks(
                &format!("{origin:?} {value}"),
                &judgement,
                ReasonCode::Unjudgeable,
            ));
        }
    }
    // A variable the stage sets on its program is not the launch's, even
    // when the node is handed it.
    let mut venv = world();
    let pub_dir = venv.fill("{T}/srv/pub");
    venv.env.insert("VIRTUAL_ENV".into(), pub_dir);
    failures.extend(without(
        &venv,
        ReasonCode::Unjudgeable,
        &[
            call(json!({"data": "$VIRTUAL_ENV/y.edf"})),
            json!({"v": 1, "id": "cb:x", "code": "c0de", "call": "m:f",
                   "args": {"data": "$VIRTUAL_ENV/y.edf"}, "env_pass": ["VIRTUAL_ENV"]}),
        ],
    ));
    // What names only open data, with what it is handed, stays Open.
    failures.extend(closed(
        &w,
        &[
            call(json!({"data": "{T}/srv/pub/y.edf"})),
            json!({"v": 1, "id": "cb:x", "code": "c0de", "call": "m:f",
                   "args": {"data": "$PUB/y.edf"}, "env_pass": ["PUB"]}),
        ],
    ));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// D2: a command node's environment could equal the stage environment (a
/// node passed every variable of the launch), and the judge kept one
/// environment per distinct value, so such a node took the stage
/// environment's id. It then skipped the rule that a command node's
/// leaves read only the variables it is handed (`${NOPE}` read as empty),
/// and a DAG file it runs was read with what the launching process gives
/// a command node (the run facts) instead of with that node's environment
/// (in which the inner run's own run facts are unknown).
#[test]
fn d2_a_command_node_is_one_whatever_its_environment_holds() {
    let w = World::new();
    let all = json!(WORLD_NAMES);
    let mut fewer = WORLD_NAMES.to_vec();
    fewer.pop();
    let mut failures = without(
        &w,
        ReasonCode::Unjudgeable,
        &[
            json!({"argv": ["prog", "--in", "{T}/srv/pub/${NOPE}/rec.edf"], "env_pass": all}),
            json!({"shell": "cat {T}/srv/pub/${NOPE}/rec.edf", "env_pass": all}),
            json!({"argv": ["prog", "--in", "{T}/srv/pub/${NOPE}/rec.edf"], "env_pass": fewer}),
        ],
    );
    write(
        &w,
        "work/inner.toml",
        r#"version = 1

[[node]]
id = "a"
sh = "cat $BLUT_JOB_DIR/y.edf > out.txt"
"#,
    );
    let run_env = [("BLUT_JOB_DIR", "{T}/srv/pub")];
    let value = json!({"argv": ["blut", "run", "inner.toml"], "env_pass": all});
    let judgement = judge_as(&w, Origin::RecipeArgs, &value, &run_env);
    failures.extend(lacks(
        &value.to_string(),
        &judgement,
        ReasonCode::Unjudgeable,
    ));
    // A node that reads the run facts itself reads their value.
    let value = json!({"shell": "cat $BLUT_JOB_DIR/y.edf", "env_pass": all});
    let judgement = judge_as(&w, Origin::RecipeArgs, &value, &run_env);
    if !open(&judgement) {
        failures.push(format!("{value}: {:?}", judgement.verdict));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// D3: the forms composed in one fixed order (percent, JSON, backslash,
/// shell, variables, tilde), so text an expansion, the shell or a JSON
/// escape produced was never percent-decoded: `$P` holding
/// `…/open/%69cu`, `%6'9'cu` and `\u002569cu` each read an absent `%69cu`
/// (open) where a stage that decodes it reads the clinical `icu`. Every
/// reading now applies to every form, until no new form appears.
#[test]
fn d3_every_reading_applies_to_every_form() {
    let mut w = world();
    let p = w.fill("{T}/srv/open/%69cu");
    w.env.insert("P".into(), p);
    let mut failures = without(
        &w,
        ReasonCode::RestrictedRecord,
        &[
            json!({"data": "$P/rec.edf"}),
            json!({"data": "file:$P/rec.edf"}),
            json!({"data": "file://$P/rec.edf"}),
            json!({"shell": "python fetch.py file://{T}/srv/open/%6'9'cu/rec.edf"}),
            json!({"data": "{T}/srv/open/\\u002569cu/rec.edf"}),
            json!({"data": "{T}/srv/open/%2569cu/rec.edf"}),
        ],
    );
    // An ordinary escape, a quote and a variable stay Open.
    failures.extend(closed(
        &w,
        &[
            json!({"out": "{T}/srv/pub/my%20file.txt"}),
            json!({"data": "$PUB/y.edf", "note": "it's \"fine\""}),
            json!({"shell": "cat \"$PUB/y.edf\" > out.txt", "env_pass": ["PUB"]}),
        ],
    ));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// D3 (review): forms compose, so a value that names variables is read
/// again; one that names itself many times over (`A` holding `$A` 64 times)
/// grows 64-fold at each reading, and its fifth reading alone would be
/// 2 GiB, long before the leaf has 16 forms. A reading that would take a
/// leaf's forms past 16 times its bytes plus 1 MiB is past the bound before
/// it is built. (Without the bound this row exhausts memory.)
#[test]
fn d3_a_value_that_names_itself_many_times_is_past_the_bound() {
    let mut w = world();
    w.env.insert("A".into(), "$A".repeat(64));
    let mut failures = without(&w, ReasonCode::Bound, &[json!({"data": "$A"})]);
    // A value that names another is read once more and stays Open.
    let mut chain = world();
    chain.env.insert("B".into(), "$C/y.edf".into());
    chain.env.insert("C".into(), chain.fill("{T}/srv/pub"));
    failures.extend(closed(&chain, &[json!({"data": "$B"})]));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// D4, T1: a control character makes a leaf unjudgeable, but for a tab
/// and a line break (`\n`, or `\r\n`), which separate words as a space
/// does, so prose and a multi-line script are read word by word. A
/// carriage return alone is a control character: no shell splits a word
/// there, and on a terminal it hides the text before it.
#[test]
fn d4_a_control_character_but_a_tab_or_a_line_break_is_unjudgeable() {
    let w = world();
    let mut failures = without(
        &w,
        ReasonCode::Unjudgeable,
        &[
            json!({"note": "a\u{7}b"}),
            json!({"note": "a\u{0}b"}),
            json!({"note": "a\rb"}),
            json!({"note": "a\r"}),
            json!({"note": "a\u{b}b"}),
            json!({"note": "a\u{c}b"}),
            json!({"note": "a\u{1b}[2Jb"}),
            json!({"note": "a\u{85}b"}),
            json!({"note": "a\u{7f}b"}),
            json!({"a\u{7}b": "x"}),
            // In a script a carriage return is unjudgeable even before a
            // line feed: raw, it is outside the script grammar; escaped,
            // its backslash lies in no open span.
            json!({"shell": "cat $PUB/y.edf\r\nwc -l y.edf", "env_pass": ["PUB"]}),
            json!({"shell": "cat $PUB/y.edf\\\r\nx", "env_pass": ["PUB"]}),
            json!({"shell": "cat \"$PUB/y.edf\\\r\nx\"", "env_pass": ["PUB"]}),
        ],
    );
    failures.extend(closed(
        &w,
        &[
            json!({"note": "first line\nsecond line"}),
            json!({"note": "first line\r\nsecond line\r\n"}),
            json!({"note": "a\tb"}),
            json!({"shell": "set -e\n\tcat $PUB/y.edf > out.txt\nwc -l out.txt", "env_pass": ["PUB"]}),
        ],
    ));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Write the chain of configs `c0.json` → `d1`, and `d<k>/next.json` →
/// `d<k+1>` for `k` below `links`, in `{T}/srv/pub`: each restart of the
/// judge makes one more directory a base, where the leaf `next.json` names
/// the next config.
fn chain(w: &World, links: usize) {
    write(w, "srv/pub/c0.json", r#"{"dir": "{T}/srv/pub/d1"}"#);
    for k in 1..=links {
        std::fs::create_dir_all(w.t.join(format!("srv/pub/d{k}"))).expect("a directory");
    }
    for k in 1..links {
        write(
            w,
            &format!("srv/pub/d{k}/next.json"),
            &format!(r#"{{"dir": "{{T}}/srv/pub/d{}"}}"#, k + 1),
        );
    }
}

/// T2, T3: when a config names a directory no base was, the judge starts
/// over with it as a base, at most three times; a fourth makes the launch
/// Restricted (`bound`).
#[test]
fn t2_t3_the_judge_starts_over_at_most_three_times() {
    let value = json!({"cfg": "{T}/srv/pub/c0.json", "next": "next.json"});
    let w = World::new();
    chain(&w, 3);
    let judgement = judge(&w, &value);
    assert!(open(&judgement), "three restarts: {:?}", judgement.verdict);
    let w = World::new();
    chain(&w, 4);
    let judgement = judge(&w, &value);
    assert_eq!(codes(&judgement), [ReasonCode::Bound], "four restarts");
}

/// T4: the GUI workspace is a base. (`icu` alone is the base name of a
/// clinical record's path, so a row that spells it is Restricted in any
/// base; `rec.edf` names a record only under a base that holds one.)
#[test]
fn t4_the_gui_workspace_is_a_base() {
    let mut w = World::new();
    let value = json!({"f": "rec.edf", "g": "inner"});
    let judgement = judge(&w, &value);
    assert!(open(&judgement), "no workspace: {:?}", judgement.verdict);
    w.launch.workspace = Some(w.t.join("srv/ward7"));
    let judgement = judge(&w, &value);
    assert!(
        codes(&judgement).contains(&ReasonCode::RestrictedRecord),
        "{:?}",
        judgement.verdict
    );
    w.launch.workspace = Some(w.t.join("srv/open"));
    let judgement = judge(&w, &json!({"f": "icu/rec.edf"}));
    assert!(
        codes(&judgement).contains(&ReasonCode::RestrictedRecord),
        "{:?}",
        judgement.verdict
    );
}

/// T5: the job's own directory is a base, whether it exists yet or not,
/// and `..` leaves it for its neighbours.
#[test]
fn t5_text_relative_to_the_jobs_directory_reaches_its_neighbours() {
    for exists in [false, true] {
        let w = World::new();
        if exists {
            std::fs::create_dir_all(w.t.join("jobs").join(OWN)).expect("a directory");
        }
        for f in [format!("../{J1}/model.bin"), format!("../{J1}/out.bin")] {
            let judgement = judge(&w, &json!({ "f": f }));
            assert!(
                codes(&judgement).contains(&ReasonCode::WithheldJob),
                "{f} (exists: {exists}): {:?}",
                judgement.verdict
            );
        }
    }
}

/// T6: a DAG file's node runs in its `cwd`, which is a base.
#[test]
fn t6_a_dag_nodes_cwd_is_a_base() {
    let w = World::new();
    write(
        &w,
        "work/cwd.toml",
        r#"version = 1

[[node]]
id = "a"
cwd = "{T}/srv/open"
sh = "cat icu/rec.edf > out.txt"
"#,
    );
    write(
        &w,
        "work/relcwd.toml",
        r#"version = 1

[defaults]
cwd = "../srv/open"

[[node]]
id = "a"
sh = "cat icu/rec.edf > out.txt"
"#,
    );
    for value in [
        json!({"argv": ["blut", "run", "cwd.toml"]}),
        json!({"argv": ["blut", "run", "relcwd.toml"]}),
        json!({"plan": "cwd.toml"}),
    ] {
        let judgement = judge(&w, &value);
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{value}: {:?}",
            judgement.verdict
        );
    }
}

/// T7: a walk that reaches `/dev/fd` (or `/proc`, or `/dev`) is
/// unresolvable.
#[test]
fn t7_a_walk_into_dev_fd_is_unresolvable() {
    let w = World::new();
    for f in ["/dev/fd/3/rec.edf", "/proc/self/root/x", "/dev/stdin"] {
        let judgement = judge(&w, &json!({ "f": f }));
        assert!(!open(&judgement), "{f}: Open");
        assert!(
            codes(&judgement)
                .iter()
                .any(|code| matches!(code, ReasonCode::Unresolvable | ReasonCode::Unjudgeable)),
            "{f}: {:?}",
            judgement.verdict
        );
    }
}

/// `/dev/shm` is a tmpfs of ordinary files, not a magic directory: a file
/// and a write target in an open root there are Open (a host that keeps its
/// work in RAM, such as a WSL laptop, declares its open root there), while
/// a symlink there to a device, `/dev/fd` and `/proc` stay unresolvable.
#[cfg(target_os = "linux")]
#[test]
fn shm_is_an_ordinary_directory_but_dev_is_not() {
    let Ok(shm) = tempfile::tempdir_in("/dev/shm") else {
        return; // no /dev/shm on this host
    };
    let root = std::fs::canonicalize(shm.path()).expect("its canonical path");
    std::fs::write(root.join("x.txt"), b"x").expect("a file");
    let mut w = World::new();
    w.fake.open_roots.push(root.clone());
    for value in [
        json!({ "f": format!("{}/x.txt", root.display()) }),
        json!({ "out": format!("{}/new/out.bin", root.display()) }),
        json!({ "dir": root.display().to_string() }),
    ] {
        let judgement = judge(&w, &value);
        assert!(open(&judgement), "{value}: {:?}", judgement.verdict);
    }
    // A link there to a device is followed to it, and so is one inside a
    // directory read.
    std::os::unix::fs::symlink("/dev/null", root.join("null")).expect("a symlink");
    for value in [
        json!({ "f": format!("{}/null", root.display()) }),
        json!({ "dir": root.display().to_string() }),
        json!({ "f": "/dev/null" }),
        json!({ "f": "/dev/fd/3/rec.edf" }),
    ] {
        let judgement = judge(&w, &value);
        assert!(!open(&judgement), "{value}: Open");
        assert!(
            codes(&judgement)
                .iter()
                .any(|code| matches!(code, ReasonCode::Unresolvable | ReasonCode::Unjudgeable)),
            "{value}: {:?}",
            judgement.verdict
        );
    }
    // `/dev` itself, which a walk to `/dev/shm` passes, is never Open.
    assert!(!open(&judge(&w, &json!({ "f": "/dev" }))));
}

/// A script may not run a builtin that runs a command or a function it is
/// given: `compgen -C`, `compgen -F`, `complete -C`.
#[test]
fn compgen_and_complete_are_not_commands() {
    let w = World::new();
    let failures = without(
        &w,
        ReasonCode::Unjudgeable,
        &[
            json!({"shell": "compgen -C 'cat {T}/srv/pub/y.edf' x"}),
            json!({"shell": "compgen -F f x"}),
            json!({"shell": "complete -C 'cat {T}/srv/pub/y.edf' x"}),
            json!({"argv": ["bash", "-c", "compgen -C 'cat {T}/srv/pub/y.edf' x"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// T9: a directory that matches without case is found by any letter with
/// a one-to-one case pair, not only an ASCII one: a directory whose names
/// hold only `Ä` was read by case on a filesystem that folds it.
#[test]
fn t9_a_name_is_flipped_in_any_script() {
    use crate::custody::walk::flip_case;
    assert_eq!(flip_case("Ärzte"), "äRZTE");
    assert_eq!(flip_case("ÄÖ"), "äö");
    assert_eq!(flip_case("Σ001"), "σ001");
    assert_eq!(flip_case("icu"), "ICU");
    // No case pair, or one that is not one character, is kept.
    assert_eq!(flip_case("001-_."), "001-_.");
    assert_eq!(flip_case("ß"), "ß");
    // Nor is a letter whose other case does not lead back to it: the
    // dotless `ı` (upper `I`, whose lower is `i`), the long `ſ`, the Kelvin
    // sign, the final `ς`, the micro sign.
    assert_eq!(flip_case("ıcu"), "ıCU");
    assert_eq!(flip_case("ſ\u{212A}ςµ"), "ſ\u{212A}ςµ");
}

/// T9 (review): one probe decided whether a directory matches without case,
/// so one a filesystem folds otherwise made a directory that matches
/// without case look like one that matches by case, and a name spelled in
/// another case was read as absent: `I` is not the upper case of `ı` on a
/// filesystem that folds by Unicode, `äRZTE` is not `Ärzte` on one that
/// folds ASCII letters only, and an entry removed since the listing is
/// found in no case. Any probe that finds an entry decides.
#[test]
fn t9_any_probe_that_finds_an_entry_decides() {
    use crate::custody::walk::{MAX_CASE_PROBES, matches_without_case};
    use std::collections::BTreeSet;
    // Whether a filesystem that folds as `fold` finds `asked` among `names`.
    fn finds(names: &BTreeSet<String>, fold: fn(&str) -> String, asked: &str) -> bool {
        names.iter().any(|name| fold(name) == fold(asked))
    }
    let set = |names: &[&str]| -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_string()).collect()
    };
    let unicode: fn(&str) -> String = str::to_lowercase;
    let ascii: fn(&str) -> String = str::to_ascii_lowercase;
    let mut failures = Vec::new();
    for (what, names, fold) in [
        ("ASCII-only folding, Ärzte", set(&["Ärzte"]), ascii),
        ("Unicode folding, a dotless ı", set(&["ıδ"]), unicode),
        (
            "Unicode folding, a long ſ and a Kelvin sign",
            set(&["ſ\u{212A}ξ"]),
            unicode,
        ),
        ("Unicode folding, Greek", set(&["Σ001"]), unicode),
    ] {
        if !matches_without_case(&names, |asked| finds(&names, fold, asked)) {
            failures.push(format!("{what}: judged to match by case"));
        }
    }
    // An entry removed since the listing: the next name is asked.
    let names = set(&["Icu", "Ward7"]);
    if !matches_without_case(&names, |asked| {
        !asked.eq_ignore_ascii_case("icu") && finds(&names, unicode, asked)
    }) {
        failures.push("an entry removed since the listing: judged to match by case".into());
    }
    // A directory that matches by case finds no name in another case, and
    // is asked at most MAX_CASE_PROBES times.
    let many: BTreeSet<String> = (0..100).map(|i| format!("ward{i}")).collect();
    let mut asked = 0;
    if matches_without_case(&many, |_| {
        asked += 1;
        false
    }) {
        failures.push("a directory that matches by case: judged to match without case".into());
    }
    if asked != MAX_CASE_PROBES {
        failures.push(format!("{asked} probes, not {MAX_CASE_PROBES}"));
    }
    // A name the listing holds in both cases is not asked.
    let mut asked = 0;
    matches_without_case(&set(&["a", "A"]), |_| {
        asked += 1;
        false
    });
    if asked != 0 {
        failures.push(format!("both cases listed: {asked} probes"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
