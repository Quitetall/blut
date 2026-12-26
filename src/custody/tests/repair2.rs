// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge's tests for the export boundary's second repair round
//! (R2, docs/EXPORT_BOUNDARY.md §3.2, §3.3): a command node's text is read
//! with the environment the node starts with, a variable a program may
//! bind is unjudgeable in any field of a command node, and the programs
//! that run a command line are runners.

use serde_json::{Value, json};

use super::world::{World, args, open};

/// `value`, filled in, judged as the recipe args.
fn judge(w: &World, value: &Value) -> crate::custody::Judgement {
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    w.judge(&args(filled))
}

/// Every value of `values` that `w` judges Open, as a failure line.
fn opened(w: &World, values: &[Value]) -> Vec<String> {
    values
        .iter()
        .filter_map(|value| {
            let judgement = judge(w, value);
            open(&judgement).then(|| format!("{value}: Open"))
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

/// R2.1: the launching process holds `X`, a command node is not passed it.
/// The command's shell expands `${X}` to nothing and reads the clinical
/// folder `icu` inside the open root; before the fix the judge expanded it
/// from the launch's environment (`izzcu`, absent and open) and the launch
/// stayed Open. A command node passed `X` (`env_pass`), and a stage that is
/// not a command node (it starts with the launch's environment), read
/// `izzcu` and stay Open.
#[test]
fn a_command_node_expands_only_the_variables_it_is_handed() {
    let mut w = World::new();
    w.env.insert("X".into(), "zz".into());
    let failures = opened(
        &w,
        &[
            json!({"shell": "cat {T}/srv/open/icu/rec.edf"}),
            json!({"shell": "cat {T}/srv/open/i${X}cu/rec.edf"}),
            json!({"argv": ["sh", "-c", "cat {T}/srv/open/i${X}cu/rec.edf"]}),
            json!({"shell": "python train.py --data {T}/srv/open/i${X}cu/rec.edf"}),
            json!({"argv": ["python", "train.py", "--data", "{T}/srv/open/i${X}cu/rec.edf"]}),
            json!({"nodes": [{"args": {"argv": ["cat", "{T}/srv/open/i${X}cu/rec.edf"]}}]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let failures = closed(
        &w,
        &[
            json!({"shell": "cat {T}/srv/open/i${X}cu/rec.edf", "env_pass": ["X"]}),
            json!({"data": "{T}/srv/open/i${X}cu/rec.edf"}),
            json!({"shell": "cat {T}/srv/pub/y.edf > $OUT/y.edf", "env_pass": ["OUT"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// R2.2: a variable a command node's own `env` binds (or a word of its
/// `argv` binds, `env Y=cu …`) is handed to programs that expand it
/// themselves: `env -S`, `sbatch --wrap`, `tmux`, `nix-shell --run`,
/// `runuser -c`, and a trainer that calls `os.path.expandvars`. Before the
/// fix the judge expanded `${Y}` from the stage environment (empty) in any
/// field but a shell script's, and these programs were not runners, so the
/// launch stayed Open. A program that runs a command line it is given is a
/// runner, so its text is a script (`parallel`'s `{}` and `sbatch`'s brace
/// are outside the grammar, and the quotes in `i''cu` are removed). What
/// names only open data stays Open.
#[test]
fn a_variable_a_command_node_binds_is_unjudgeable_in_any_field() {
    let w = World::new();
    let failures = opened(
        &w,
        &[
            json!({"argv": ["env", "-S", "cat {T}/srv/open/i${Y}/rec.edf"], "env": {"Y": "cu"}}),
            json!({"argv": ["sbatch", "--wrap", "cat {T}/srv/open/i${Y}/rec.edf"], "env": {"Y": "cu"}}),
            json!({"argv": ["tmux", "new-session", "-d", "cat {T}/srv/open/i${Y}/rec.edf"], "env": {"Y": "cu"}}),
            json!({"argv": ["nix-shell", "--run", "cat {T}/srv/open/i${Y}/rec.edf"], "env": {"Y": "cu"}}),
            json!({"argv": ["runuser", "-u", "u", "-c", "cat {T}/srv/open/i${Y}/rec.edf"], "env": {"Y": "cu"}}),
            json!({"argv": ["python", "train.py", "--data", "{T}/srv/open/i${Y}/rec.edf"], "env": {"Y": "cu"}}),
            json!({"argv": ["env", "Y=cu", "python", "train.py", "--data", "{T}/srv/open/i${Y}/rec.edf"]}),
            json!({"argv": ["parallel", "cat", "{T}/srv/open/{}/rec.edf", ":::", "icu"]}),
            json!({"argv": ["sbatch", "--wrap", "cat {T}/srv/open/{icu,x}/rec.edf"]}),
            // A variable the node is not handed, in a field no shell reads:
            // what the program expands it to is unknown.
            json!({"argv": ["python", "train.py", "--data", "{T}/srv/pub/${DATA}/y.edf"]}),
            // Quotes only a shell removes: read as a script, `i''cu` is `icu`.
            json!({"argv": ["sbatch", "--wrap", "cat {T}/srv/open/i''cu/rec.edf"]}),
            json!({"argv": ["tmux", "new-session", "-d", "cat {T}/srv/open/i''cu/rec.edf"]}),
            json!({"argv": ["nix-shell", "--run", "cat {T}/srv/open/i''cu/rec.edf"]}),
            json!({"argv": ["runuser", "-u", "u", "-c", "cat {T}/srv/open/i''cu/rec.edf"]}),
            json!({"argv": ["parallel", "cat {T}/srv/open/i''cu/rec.edf", ":::", "x"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let failures = closed(
        &w,
        &[
            json!({"argv": ["python", "train.py", "--data", "{T}/srv/pub/y.edf"], "env": {"SEED": "1"}}),
            // `env -S` may clear the environment from its string, so since
            // the security review of the final round a `$` beside it is
            // unjudgeable (docs/EXPORT_BOUNDARY.md §3.3); without one it
            // stays Open.
            json!({"argv": ["env", "-S", "python train.py --out m.bin"], "env_pass": ["OUT"]}),
            json!({"argv": ["sbatch", "--wrap", "python train.py --data {T}/srv/pub/y.edf"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// R2.3: the CLI resolves a job by any prefix it begins alone
/// (`blut logs 20270101-120000-00000000`), and an artifact by four hex
/// digits; the judge read only a whole job id and a hash prefix of twelve.
/// A run shaped as the start of a job id through its minutes is now a read
/// of each job it begins (one withheld restricts the launch), the CLI
/// resolves no shorter job prefix, and no artifact prefix shorter than the
/// twelve hex digits the judge reads. What begins only the launch's own job
/// or no job stays Open.
#[test]
fn a_job_or_hash_prefix_the_cli_resolves_is_a_read() {
    use super::world::{J1, OWN, codes};
    use crate::custody::ReasonCode;
    let w = World::new();
    for value in [
        json!({"shell": format!("blut logs {}", &J1[..24])}),
        json!({"argv": ["blut", "runs", "show", &J1[..13]]}),
        json!({"from": &J1[..20]}),
    ] {
        let judgement = judge(&w, &value);
        assert!(
            codes(&judgement).contains(&ReasonCode::WithheldJob),
            "{value}: {:?}",
            judgement.verdict
        );
    }
    let failures = closed(
        &w,
        &[
            json!({"argv": ["blut", "logs", &OWN[..15]]}),
            json!({"tag": "20990101-1200"}),
            json!({"date": "20270101"}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let short =
        crate::framework::lineage::find_by_hash_prefix(&super::world::withheld_hash()[..11]);
    assert!(short.is_err(), "an 11-digit artifact prefix resolved");
}

/// R2.4: a word that names nothing from a base (a token) had no prefix
/// reads, while the same word after `./` had: `tuh`, `--subject tuh` and
/// `--corpus=tuh` did not read the restricted `tuh_eeg` beside them, which
/// a stage that completes a name (`glob(f"{subject}_*")`) reads. A token
/// now reads, as an absent span does, each entry it begins up to a
/// character other than a letter or a digit, and each entry that is a
/// strict prefix of it. A word that begins no entry so stays Open.
#[test]
fn a_token_reads_the_entries_it_cuts_short() {
    use super::world::codes;
    use crate::custody::ReasonCode;
    let mut w = World::new();
    let tuh = w.t.join("srv/open/tuh_eeg");
    std::fs::create_dir_all(&tuh).unwrap();
    std::fs::write(tuh.join("rec.edf"), b"x").unwrap();
    w.fake.withheld.push((tuh, ReasonCode::RestrictedRecord));
    w.launch.cwd = w.t.join("srv/open");
    for value in [
        json!({"subject": "tuh"}),
        json!({"argv": ["python", "t.py", "--subject", "tuh"]}),
        json!({"argv": ["python", "t.py", "--corpus=tuh"]}),
        json!({"shell": "python t.py --corpus tuh"}),
    ] {
        let judgement = judge(&w, &value);
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{value}: {:?}",
            judgement.verdict
        );
    }
    let failures = closed(
        &w,
        &[
            json!({"subject": "tu"}),
            json!({"subject": "tuhx"}),
            json!({"argv": ["python", "t.py", "--corpus=adamw"]}),
        ],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
