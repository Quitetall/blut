// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The run records the engine writes itself (D10, package EX-runrec), through
//! the public CLI:
//!
//! - `recipe run`, `plan run`, `hpo run` and both kinds of `plan resume` write
//!   exactly one `RunStarted` and one `RunEnded` per run, and `blut exp ledger
//!   verify` passes;
//! - a resume is run `<job>~a<n>`, names the job as its parent, and its
//!   processes see `BLUT_RUN_UID=<job>~a2` and `BLUT_JOB_ID=<job>`;
//! - a bare `blut run`, and its resume, write nothing;
//! - `--experiment` is recorded, two runs that differ only in their seed share
//!   a config fingerprint, and a metric reported as NaN is left out;
//! - every line still parses as blut 0.3 read it.
//!
//! And the gate: outside `run_record`, no production code writes a terminal
//! job state itself, so no path can end a run without its `RunEnded`. The
//! gate's self-test plants drift on temp copies and requires it to be caught.

use std::path::Path;

/// The production files whose terminal state writes go through
/// `run_record::finish_run`.
const GATED: &[&str] = &[
    "src/cli/recipe.rs",
    "src/cli/mod.rs",
    "src/cli/plan_resume_spec.rs",
    "src/cli/k8s_run.rs",
    "src/cli/hpo.rs",
    "src/jobs.rs",
    "src/broker/recover.rs",
];

// ── the gate ────────────────────────────────────────────────────────────────

mod gate {
    /// `src` with every comment and the contents of every string, raw-string,
    /// byte-string and char literal replaced by spaces. Newlines are kept, so
    /// offsets and line numbers still match the source.
    pub fn lex(src: &str) -> Result<String, String> {
        let b = src.as_bytes();
        let mut out = b.to_vec();
        let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
            for byte in &mut out[from..to] {
                if *byte != b'\n' {
                    *byte = b' ';
                }
            }
        };
        let ident = |i: usize| i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        let line_of = |i: usize| b[..i].iter().filter(|c| **c == b'\n').count() + 1;
        let mut i = 0;
        while i < b.len() {
            match b[i] {
                b'/' if b.get(i + 1) == Some(&b'/') => {
                    let end = b[i..]
                        .iter()
                        .position(|c| *c == b'\n')
                        .map_or(b.len(), |p| i + p);
                    blank(&mut out, i, end);
                    i = end;
                }
                b'/' if b.get(i + 1) == Some(&b'*') => {
                    let (mut depth, mut j) = (1usize, i + 2);
                    while depth > 0 {
                        match (b.get(j), b.get(j + 1)) {
                            (None, _) => {
                                return Err(format!(
                                    "unterminated block comment at line {}",
                                    line_of(i)
                                ));
                            }
                            (Some(b'/'), Some(b'*')) => {
                                depth += 1;
                                j += 2;
                            }
                            (Some(b'*'), Some(b'/')) => {
                                depth -= 1;
                                j += 2;
                            }
                            _ => j += 1,
                        }
                    }
                    blank(&mut out, i, j);
                    i = j;
                }
                b'r' | b'b' | b'c' if !ident(i) && raw_start(b, i).is_some() => {
                    let (hashes, quote) = raw_start(b, i).expect("checked");
                    let close: Vec<u8> = std::iter::once(b'"')
                        .chain(std::iter::repeat_n(b'#', hashes))
                        .collect();
                    let end = b[quote + 1..]
                        .windows(close.len())
                        .position(|w| w == close.as_slice())
                        .map(|p| quote + 1 + p + close.len())
                        .ok_or_else(|| format!("unterminated raw string at line {}", line_of(i)))?;
                    blank(&mut out, i, end);
                    i = end;
                }
                b'b' | b'c' if !ident(i) && b.get(i + 1) == Some(&b'"') => {
                    let end = string_end(b, i + 1)
                        .ok_or_else(|| format!("unterminated string at line {}", line_of(i)))?;
                    blank(&mut out, i, end);
                    i = end;
                }
                b'"' => {
                    let end = string_end(b, i)
                        .ok_or_else(|| format!("unterminated string at line {}", line_of(i)))?;
                    blank(&mut out, i, end);
                    i = end;
                }
                b'\'' => match char_end(src, i) {
                    Some(end) => {
                        blank(&mut out, i, end);
                        i = end;
                    }
                    // A lifetime or a loop label.
                    None => i += 1,
                },
                _ => i += 1,
            }
        }
        String::from_utf8(out).map_err(|e| e.to_string())
    }

    /// For a raw (byte or C) string starting at `i`: its number of `#` and
    /// the offset of its opening quote.
    fn raw_start(b: &[u8], i: usize) -> Option<(usize, usize)> {
        let mut j = i;
        if matches!(b[j], b'b' | b'c') {
            j += 1;
        }
        if b.get(j) != Some(&b'r') {
            return None;
        }
        j += 1;
        let hashes = b[j..].iter().take_while(|c| **c == b'#').count();
        (b.get(j + hashes) == Some(&b'"')).then_some((hashes, j + hashes))
    }

    /// One past the closing quote of the string whose opening quote is at
    /// `quote`.
    fn string_end(b: &[u8], quote: usize) -> Option<usize> {
        let mut j = quote + 1;
        while j < b.len() {
            match b[j] {
                b'\\' => j += 2,
                b'"' => return Some(j + 1),
                _ => j += 1,
            }
        }
        None
    }

    /// One past the closing quote of the char literal at `i`, or `None` when
    /// the quote starts a lifetime or a label.
    fn char_end(src: &str, i: usize) -> Option<usize> {
        let b = src.as_bytes();
        if b.get(i + 1) == Some(&b'\\') {
            let from = i + 3;
            return b
                .get(from..)?
                .iter()
                .position(|c| *c == b'\'')
                .map(|p| from + p + 1);
        }
        let len = src.get(i + 1..)?.chars().next()?.len_utf8();
        (b.get(i + 1 + len) == Some(&b'\'')).then_some(i + 2 + len)
    }

    /// `lexed` with every item marked `#[cfg(test)]` blanked: up to its
    /// matching `}` when a `{` comes before the next `;`, else up to that `;`.
    /// Unbalanced braces are an error, never a pass.
    pub fn strip_test_items(lexed: &str) -> Result<String, String> {
        const ATTR: &str = "#[cfg(test)]";
        let opens = lexed.matches('{').count();
        let closes = lexed.matches('}').count();
        if opens != closes {
            return Err(format!("unbalanced braces: {opens} '{{' and {closes} '}}'"));
        }
        let mut out = lexed.as_bytes().to_vec();
        let line_of = |i: usize| lexed[..i].matches('\n').count() + 1;
        let mut from = 0;
        while let Some(found) = lexed[from..].find(ATTR) {
            let start = from + found;
            let body = start + ATTR.len();
            let next = lexed[body..]
                .find(['{', ';'])
                .map(|p| body + p)
                .ok_or_else(|| format!("#[cfg(test)] at line {} marks nothing", line_of(start)))?;
            let end = if lexed.as_bytes()[next] == b';' {
                next + 1
            } else {
                let mut depth = 0usize;
                let mut end = None;
                for (k, c) in lexed[next..].char_indices() {
                    match c {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = Some(next + k + 1);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                end.ok_or_else(|| {
                    format!(
                        "the #[cfg(test)] item at line {} never closes its braces",
                        line_of(start)
                    )
                })?
            };
            for byte in &mut out[start..end] {
                if *byte != b'\n' {
                    *byte = b' ';
                }
            }
            from = end;
        }
        String::from_utf8(out).map_err(|e| e.to_string())
    }

    /// One `write_state(...)` call site: its line, and its state argument.
    #[derive(Debug)]
    pub struct Call {
        pub line: usize,
        pub state: String,
    }

    /// Every `write_state(` call in production code (not its definition).
    pub fn calls(src: &str) -> Result<Vec<Call>, String> {
        const NAME: &str = "write_state(";
        let code = strip_test_items(&lex(src)?)?;
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(found) = code[from..].find(NAME) {
            let at = from + found;
            from = at + NAME.len();
            let before = &code[..at];
            if before
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                continue;
            }
            if before.trim_end().ends_with("fn") {
                continue;
            }
            let mut depth = 1usize;
            let mut args = String::new();
            for c in code[from..].chars() {
                match c {
                    '(' | '[' | '{' => depth += 1,
                    ')' | ']' | '}' => depth -= 1,
                    _ => {}
                }
                if depth == 0 {
                    break;
                }
                args.push(if depth == 1 && c == ',' { '\u{1f}' } else { c });
            }
            let state = args
                .split('\u{1f}')
                .nth(1)
                .map(|s| s.split_whitespace().collect::<String>())
                .unwrap_or_default();
            out.push(Call {
                line: before.matches('\n').count() + 1,
                state,
            });
        }
        Ok(out)
    }

    /// A state argument that is not the `Running` variant: a terminal state,
    /// or a variable that may hold one.
    pub fn is_terminal(call: &Call) -> bool {
        !(call.state == "Running" || call.state.ends_with("::Running"))
    }

    /// The terminal writes in the file `name` with text `src`.
    pub fn violations(name: &str, src: &str) -> Result<Vec<String>, String> {
        Ok(calls(src)
            .map_err(|e| format!("{name}: {e}"))?
            .into_iter()
            .filter(is_terminal)
            .map(|call| format!("{name}:{}: write_state(.., {})", call.line, call.state))
            .collect())
    }
}

fn read_source(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn no_production_code_writes_a_terminal_state_outside_run_record() {
    let mut violations = Vec::new();
    let mut running = 0;
    for rel in GATED {
        let src = read_source(rel);
        violations.extend(gate::violations(rel, &src).unwrap_or_else(|e| panic!("{e}")));
        running += gate::calls(&src)
            .unwrap()
            .iter()
            .filter(|call| !gate::is_terminal(call))
            .count();
    }
    assert!(
        violations.is_empty(),
        "terminal job states are written through run_record::finish_run, so every run \
         gets its RunEnded; found:\n{}",
        violations.join("\n")
    );
    // The scan is not silent: the `Running` writes of recipe run, both
    // resumes, k8s and hpo are found and allowed.
    assert!(running >= 5, "only {running} Running writes found");
}

/// The gate run over temp copies of the real files, each with drift planted.
#[test]
fn the_gate_catches_planted_drift_on_temp_copies() {
    let dir = tempfile::tempdir().unwrap();
    let plant = |name: &str, extra: &str| -> Result<Vec<String>, String> {
        let base = read_source("src/jobs.rs");
        let path = dir.path().join(name);
        std::fs::write(&path, format!("{base}\n{extra}\n")).unwrap();
        gate::violations(name, &std::fs::read_to_string(&path).unwrap())
    };

    // (a) A terminal write after a test-only function is production code.
    let found = plant(
        "after_test_fn.rs",
        "#[cfg(test)]\nfn only_in_tests() {}\nfn planted() { write_state(\"j\", JobState::Failed); }",
    )
    .unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("JobState::Failed"), "{found:?}");

    // (b) One inside a test module is not.
    let found = plant(
        "in_test_mod.rs",
        "#[cfg(test)]\nmod planted {\n    fn f() { write_state(\"j\", JobState::Done); }\n}",
    )
    .unwrap();
    assert!(found.is_empty(), "{found:?}");

    // (c) Unbalanced braces fail the gate instead of passing it.
    let err = plant(
        "unbalanced.rs",
        "#[cfg(test)]\nmod planted {\n    fn f() {\n        write_state(\"j\", JobState::Done);\n}",
    )
    .expect_err("unbalanced braces must fail the gate");
    assert!(err.contains("unbalanced"), "{err}");

    // (d) A brace inside a test module's string or char literal is no brace.
    let found = plant(
        "brace_in_literal.rs",
        "#[cfg(test)]\nmod planted {\n    const OPEN: &str = \"{\";\n    const RAW: &str = r#\"}}\"#;\n    fn f() -> char { '{' }\n    // a } in a comment\n    fn g<'a>(s: &'a str) -> &'a str { s }\n}",
    )
    .unwrap();
    assert!(found.is_empty(), "{found:?}");

    // (e) A `#[cfg(test)] mod x;` declaration hides nothing after it.
    let found = plant(
        "after_mod_decl.rs",
        "#[cfg(test)]\nmod planted_tests;\nfn after() { let state = JobState::Cancelled; write_state(\"j\", state); }",
    )
    .unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].ends_with("write_state(.., state)"), "{found:?}");

    // The unplanted copy is clean, as the real file is.
    assert!(plant("clean.rs", "").unwrap().is_empty());
}

#[test]
fn the_lexer_blanks_literals_and_comments_but_not_lifetimes() {
    let src = "fn f<'a>(x: &'a str) -> char { let _ = \"a { b\"; let _ = b\"}\"; \
               let _ = br##\"\"# {\"##; /* { /* nested } */ } */ 'x' } // }\n";
    let lexed = gate::lex(src).unwrap();
    assert_eq!(lexed.len(), src.len());
    assert_eq!(lexed.matches('{').count(), 1, "{lexed}");
    assert_eq!(lexed.matches('}').count(), 1, "{lexed}");
    assert!(lexed.contains("<'a>(x: &'a str)"), "{lexed}");
    assert!(gate::lex("let s = \"open").is_err());
    assert!(gate::lex("/* /* */").is_err());
}

// ── the records, through the CLI ────────────────────────────────────────────

#[cfg(unix)]
mod launches {
    // The env lock is a std Mutex held across the awaited CLI calls, as in the
    // other env-pinning tests; no other task contends for it.
    #![allow(clippy::await_holding_lock)]

    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    use async_trait::async_trait;
    use blut::backends::TrainingBackend;
    use blut::framework::artifact::{Artifact, ContentHash};
    use blut::framework::compat::Compatible;
    use blut::framework::cookbook::{Catalog, Cookbook};
    use blut::framework::plan::{CompiledPlan, Plan};
    use blut::framework::resource::Resource;
    use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
    use blut::framework::status::StageEvent;
    use blut::framework::{RecipeError, StageError};
    use blut::recipes::recipe::{RecipeCategory, RecipeDef};
    use blut_types::experiment::ExperimentHints;
    use serde::{Deserialize, Serialize};
    use serde_json::{Value, json};

    /// One test at a time: each mutates the process environment.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Holds the test lock and points every BLUT state directory into a temp
    /// dir for the test's life, restoring the environment on drop.
    struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(String, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        fn new() -> Self {
            let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().to_path_buf();
            let mut sandbox = Self {
                dir,
                saved: Vec::new(),
                _lock: lock,
            };
            for name in blut::schedule::ENVIRONMENT_ALLOWLIST {
                sandbox.set(name, None);
            }
            let paths = [
                ("HOME", "home"),
                ("BLUT_ADMISSION_DIR", "admission"),
                ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
                ("LAMU_TRAIN_JOBS_DIR", "jobs"),
                ("LAMU_TRAIN_DATA_DIR", "data"),
                ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
                ("BLUT_REGISTRY_DB", "registry.db"),
                ("BLUT_EXP_STATE_DIR", "exp-state"),
                ("BLUT_EXP_DIR", "exp"),
                ("BLUT_CODE_DIR", "code"),
                ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
                ("XDG_DATA_HOME", "xdg-data"),
                ("XDG_CACHE_HOME", "xdg-cache"),
                ("XDG_CONFIG_HOME", "xdg-config"),
                ("XDG_STATE_HOME", "xdg-state"),
            ];
            for (name, rel) in paths {
                sandbox.set(name, Some(root.join(rel).into()));
            }
            for name in ["home", "jobs", "work"] {
                std::fs::create_dir_all(root.join(name)).unwrap();
            }
            sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
            sandbox.set("BLUT_SYSTEMCTL", Some("no-systemctl".into()));
            sandbox.set("BLUT_BOOT_ID", Some("run-record-boot".into()));
            sandbox.set("BLUT_REMOTE_CACHE", None);
            sandbox.set("BLUT_KILL_ON_NAN", None);
            sandbox
        }

        fn set(&mut self, key: &str, value: Option<std::ffi::OsString>) {
            self.saved.push((key.to_string(), std::env::var_os(key)));
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }

        fn root(&self) -> &Path {
            self.dir.path()
        }

        fn work(&self) -> PathBuf {
            self.root().join("work")
        }

        fn jobs(&self) -> Vec<String> {
            let mut ids: Vec<String> = std::fs::read_dir(self.root().join("jobs"))
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            ids.sort();
            ids
        }

        fn ledger_path(&self) -> PathBuf {
            self.root().join("data").join("run-ledger.jsonl")
        }

        /// Every ledger line, as JSON.
        fn ledger(&self) -> Vec<Value> {
            std::fs::read_to_string(self.ledger_path())
                .unwrap_or_default()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        /// The ledger's lines of `kind` for `run_uid`.
        fn records(&self, kind: &str, run_uid: &str) -> Vec<Value> {
            self.ledger()
                .into_iter()
                .filter(|r| r["kind"] == kind && r["run_uid"] == run_uid)
                .collect()
        }

        /// The one `RunStarted` and the one `RunEnded` of `run_uid`.
        fn run(&self, run_uid: &str) -> (Value, Value) {
            let started = self.records("run_started", run_uid);
            let ended = self.records("run_ended", run_uid);
            assert_eq!(
                (started.len(), ended.len()),
                (1, 1),
                "run {run_uid}: {:#?}",
                self.ledger()
            );
            (started[0].clone(), ended[0].clone())
        }

        /// `ledger verify` passes, and every line parses as 0.3 read it.
        async fn verify(&self) {
            blut_with(registry(), &["exp", "ledger", "verify"])
                .await
                .expect("ledger verify");
            let text = std::fs::read_to_string(self.ledger_path()).unwrap();
            for line in text.lines() {
                serde_json::from_str::<Mirror03>(line)
                    .unwrap_or_else(|e| panic!("0.3 cannot read {line}: {e}"));
            }
            let read = blut::run_ledger::RunLedger::at(self.ledger_path())
                .read()
                .unwrap();
            assert_eq!((read.malformed, read.unknown), (0, 0));
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: TEST_LOCK is still held.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(&key, value),
                        None => std::env::remove_var(&key),
                    }
                }
            }
        }
    }

    /// The run ledger's records as blut 0.3 declared them.
    #[allow(dead_code)]
    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum Mirror03 {
        RunStarted {
            schema: String,
            run_uid: String,
            recipe: String,
            intent: String,
            started_unix: i64,
            #[serde(default)]
            tenant: String,
            #[serde(default)]
            experiment: Option<String>,
            #[serde(default)]
            seed: Option<i64>,
            identity: Identity03,
        },
        RunEnded {
            schema: String,
            run_uid: String,
            ended_unix: i64,
            duration_secs: u64,
            outcome: String,
            tier: String,
            identity: Identity03,
            #[serde(default)]
            metrics: BTreeMap<String, f64>,
        },
        Promoted {
            schema: String,
            run_uid: String,
        },
        Cleared {
            schema: String,
            run_uid: String,
        },
    }

    #[allow(dead_code)]
    #[derive(Deserialize)]
    struct Identity03 {
        blut_job_id: String,
        #[serde(default)]
        git_sha: Option<String>,
        #[serde(default)]
        config_fingerprint: Option<String>,
    }

    async fn blut_with(reg: Catalog, args: &[&str]) -> anyhow::Result<()> {
        let argv: Vec<String> = std::iter::once("blut")
            .chain(args.iter().copied())
            .map(String::from)
            .collect();
        blut::cli::run_from(reg, argv).await
    }

    // ── a cookbook whose one stage reports metrics and its run's variables ──

    struct RrBackend;
    impl TrainingBackend for RrBackend {
        const ID: &'static str = "run-record";
        const DESCRIPTION: &'static str = "run record tests";
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(default)]
    struct TrainArgs {
        train_seed: u64,
        lr: f64,
        /// Where the stage writes `env-<tag>.jsonl` and looks for `fail-<tag>`.
        dir: String,
        tag: String,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Num(u64);

    impl Artifact for Num {
        const KIND: &'static str = "run-record.num";
        const SCHEMA: u32 = 1;
        const INLINE: bool = true;

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&self.0.to_le_bytes())
        }

        fn primary_path(&self) -> &Path {
            Path::new("")
        }

        fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
            Ok(self.content_hash())
        }
    }

    /// Appends its run's variables to `env-<tag>.jsonl`, reports `acc` and a
    /// `loss` of NaN, and fails while `fail-<tag>` exists.
    struct Train;

    #[async_trait]
    impl Stage for Train {
        const NAME: &'static str = "rr_train";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = Num;
        type Args = TrainArgs;

        async fn run(
            &self,
            ctx: &StageContext,
            _: (),
            args: &TrainArgs,
        ) -> Result<Num, StageError> {
            use std::io::Write;
            let dir = Path::new(&args.dir);
            let io = |e: std::io::Error| StageError::BadInput(e.to_string());
            let env: BTreeMap<String, String> = ctx.track.run_env().iter().cloned().collect();
            let mut log = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join(format!("env-{}.jsonl", args.tag)))
                .map_err(io)?;
            writeln!(log, "{}", serde_json::to_string(&env).unwrap()).map_err(io)?;
            let _ = ctx.status_tx.send(StageEvent::StageStep {
                node_idx: ctx.node_idx,
                stage_name: Self::NAME.to_string(),
                update: json!({"step": 1, "acc": 0.5 + args.lr, "loss": "nan"}),
            });
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            if dir.join(format!("fail-{}", args.tag)).exists() {
                return Err(StageError::BadInput(format!("{} told to fail", args.tag)));
            }
            Ok(Num(args.train_seed))
        }
    }
    impl Compatible<RrBackend> for Train {}

    fn compile(raw: Value) -> Result<CompiledPlan, RecipeError> {
        let args: TrainArgs =
            serde_json::from_value(raw.clone()).map_err(|e| RecipeError::InvalidArgs {
                field: None,
                message: e.to_string(),
            })?;
        Ok(Plan::<(), RrBackend>::new("rr_recipe", raw)
            .start(Train, args)
            .finish()
            .into_compiled())
    }

    static RECIPE: RecipeDef = RecipeDef {
        name: "rr_recipe",
        description: "one training stage",
        backend_id: "run-record",
        category: RecipeCategory::User,
        input_kinds: &[],
        output_kind: "run-record.num",
        schedule: None,
        args_schema_fn: || blut::recipes::recipe::schema_of::<TrainArgs>(),
        compile_fn: compile,
    };

    struct RrCookbook;

    impl Cookbook for RrCookbook {
        fn name(&self) -> &'static str {
            "run-record"
        }

        fn recipes(&self) -> &'static [&'static RecipeDef] {
            static R: &[&RecipeDef] = &[&RECIPE];
            R
        }

        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            static S: &[(&str, ErasedStageCtor)] = &[("rr_train", || std::sync::Arc::new(Train))];
            S
        }

        fn experiment_hints(&self, recipe: &str) -> Option<ExperimentHints> {
            (recipe == "rr_recipe")
                .then(|| ExperimentHints::new().with_seed_arg(Some("train_seed".into())))
        }
    }

    fn registry() -> Catalog {
        let mut reg = Catalog::new();
        reg.register(Box::new(RrCookbook));
        reg
    }

    fn args(sandbox: &Sandbox, tag: &str, seed: u64, lr: f64) -> String {
        json!({
            "train_seed": seed,
            "lr": lr,
            "dir": sandbox.work().to_str().unwrap(),
            "tag": tag,
        })
        .to_string()
    }

    /// The variables the stage saw in its last run of `tag`.
    fn last_env(sandbox: &Sandbox, tag: &str) -> BTreeMap<String, String> {
        let text =
            std::fs::read_to_string(sandbox.work().join(format!("env-{tag}.jsonl"))).unwrap();
        serde_json::from_str(text.lines().last().unwrap()).unwrap()
    }

    // ── the tests ────────────────────────────────────────────────────────

    #[tokio::test]
    async fn recipe_run_records_one_start_and_one_end() {
        let sandbox = Sandbox::new();
        let a = args(&sandbox, "r", 3, 0.25);
        blut_with(
            registry(),
            &[
                "recipe",
                "run",
                "rr_recipe",
                "--args",
                &a,
                "--experiment",
                "E1",
            ],
        )
        .await
        .unwrap();
        let job = sandbox.jobs().pop().unwrap();
        let (started, ended) = sandbox.run(&job);
        assert_eq!(started["recipe"], "rr_recipe");
        assert_eq!(started["intent"], "probe");
        assert_eq!(started["experiment"], "E1");
        assert_eq!(started["seed"], 3, "the recipe's seed_arg");
        assert_eq!(started["tenant"], "default");
        assert_eq!(started["identity"]["blut_job_id"], job.as_str());
        assert_eq!(
            started["identity"]["config_fingerprint"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        assert!(started["host"].is_string() && started["code_identity"].is_string());
        for absent in ["parent_run_uid", "attempt", "arm", "trial", "datasets"] {
            assert!(started.get(absent).is_none(), "{absent}: {started}");
        }
        assert_eq!(ended["outcome"], "completed");
        assert_eq!(ended["tier"], "scratch");
        assert_eq!(
            ended["metrics"],
            json!({"acc": 0.75}),
            "a NaN is left out, and the step is no metric"
        );
        assert!(
            !sandbox
                .root()
                .join("jobs")
                .join(&job)
                .join("trial.json")
                .exists(),
            "a plain run belongs to no trial"
        );
        sandbox.verify().await;
    }

    #[tokio::test]
    async fn replicates_share_a_fingerprint_and_a_campaign_is_recorded() {
        let sandbox = Sandbox::new();
        let launches = [(1, 0.25, "probe"), (2, 0.25, "probe"), (1, 0.5, "campaign")];
        for (seed, lr, intent) in launches {
            let a = args(&sandbox, "s", seed, lr);
            blut_with(
                registry(),
                &[
                    "recipe",
                    "run",
                    "rr_recipe",
                    "--args",
                    &a,
                    "--experiment",
                    "E1",
                    "--intent",
                    intent,
                ],
            )
            .await
            .unwrap();
        }
        let fp = |job: &str| {
            sandbox.run(job).0["identity"]["config_fingerprint"]
                .as_str()
                .unwrap()
                .to_string()
        };
        let jobs = sandbox.jobs();
        assert_eq!(jobs.len(), 3);
        assert_eq!(fp(&jobs[0]), fp(&jobs[1]), "seeds 1 and 2 of one config");
        assert_ne!(fp(&jobs[0]), fp(&jobs[2]), "another learning rate");
        let (started, ended) = sandbox.run(&jobs[2]);
        assert_eq!(started["intent"], "campaign");
        assert_eq!(ended["tier"], "recorded");
        // `ledger compare` groups the two replicates into one arm.
        let base = fp(&jobs[0]);
        let cand = fp(&jobs[2]);
        blut_with(
            registry(),
            &[
                "exp", "ledger", "compare", "E1", &base, &cand, "--metric", "acc",
            ],
        )
        .await
        .unwrap();
        sandbox.verify().await;
    }

    #[tokio::test]
    async fn recipe_marker_resume_is_attempt_two_of_the_job() {
        let sandbox = Sandbox::new();
        std::fs::write(sandbox.work().join("fail-m"), "").unwrap();
        let a = args(&sandbox, "m", 1, 0.0);
        blut_with(registry(), &["recipe", "run", "rr_recipe", "--args", &a])
            .await
            .expect_err("the first run fails");
        let job = sandbox.jobs().pop().unwrap();
        let (_, ended) = sandbox.run(&job);
        assert_eq!(ended["outcome"], "failed");

        std::fs::remove_file(sandbox.work().join("fail-m")).unwrap();
        blut_with(registry(), &["plan", "resume", &job])
            .await
            .unwrap();
        let attempt = format!("{job}~a2");
        let (started, ended) = sandbox.run(&attempt);
        assert_eq!(started["parent_run_uid"], job.as_str());
        assert_eq!(started["attempt"], 2);
        assert_eq!(started["recipe"], "rr_recipe");
        assert_eq!(ended["outcome"], "completed");
        let env = last_env(&sandbox, "m");
        assert_eq!(env["BLUT_RUN_UID"], attempt);
        assert_eq!(env["BLUT_JOB_ID"], job);
        assert_eq!(
            std::fs::read_to_string(sandbox.root().join("jobs").join(&job).join("run_attempt"))
                .unwrap(),
            "2"
        );
        sandbox.verify().await;
    }

    #[tokio::test]
    async fn plan_run_and_its_planspec_resume_each_record_one_run() {
        let sandbox = Sandbox::new();
        std::fs::write(sandbox.work().join("fail-p"), "").unwrap();
        let spec = json!({
            "name": "rr-plan",
            "nodes": [{"stage": "rr_train", "args": {
                "train_seed": 9, "lr": 0.0, "dir": sandbox.work().to_str().unwrap(), "tag": "p",
            }}],
            "edges": [],
            "expansions": [],
            "version": 1,
        });
        let path = sandbox.work().join("spec.json");
        std::fs::write(&path, spec.to_string()).unwrap();
        blut_with(registry(), &["plan", "run", path.to_str().unwrap()])
            .await
            .expect_err("the first run fails");
        let job = sandbox.jobs().pop().unwrap();
        let (started, ended) = sandbox.run(&job);
        assert_eq!(started["recipe"], "rr-plan");
        assert_eq!(started["intent"], "probe");
        assert_eq!(ended["outcome"], "failed");

        std::fs::remove_file(sandbox.work().join("fail-p")).unwrap();
        blut_with(registry(), &["plan", "resume", &job])
            .await
            .unwrap();
        let attempt = format!("{job}~a2");
        let (started, ended) = sandbox.run(&attempt);
        assert_eq!(
            (&started["parent_run_uid"], &started["attempt"]),
            (&json!(job), &json!(2))
        );
        assert_eq!(ended["outcome"], "completed");
        let env = last_env(&sandbox, "p");
        assert_eq!(
            (&*env["BLUT_RUN_UID"], &*env["BLUT_JOB_ID"]),
            (&*attempt, &*job)
        );
        sandbox.verify().await;
    }

    #[tokio::test]
    async fn a_bare_blut_run_and_its_resume_write_nothing() {
        let sandbox = Sandbox::new();
        let work = sandbox.work();
        let script = format!(
            "printf '%s %s\\n' \"$BLUT_RUN_UID\" \"$BLUT_JOB_ID\" >> {log}; test -f {ok}",
            log = work.join("bare.log").display(),
            ok = work.join("ok").display()
        );
        blut_with(registry(), &["run", "--", "sh", "-c", &script])
            .await
            .expect_err("the first run fails");
        let job = sandbox.jobs().pop().unwrap();
        std::fs::write(work.join("ok"), "").unwrap();
        blut_with(registry(), &["plan", "resume", &job])
            .await
            .unwrap();
        assert!(
            sandbox.ledger().is_empty(),
            "a bare `blut run` is no run: {:#?}",
            sandbox.ledger()
        );
        // Its processes still know their run.
        let log = std::fs::read_to_string(work.join("bare.log")).unwrap();
        assert_eq!(log.lines().last().unwrap(), format!("{job}~a2 {job}"));
    }

    #[tokio::test]
    async fn the_child_of_a_resumed_plan_sees_its_attempt() {
        let sandbox = Sandbox::new();
        let work = sandbox.work();
        let script = format!(
            "printf '%s %s\\n' \"$BLUT_RUN_UID\" \"$BLUT_JOB_ID\" >> {log}; test -f {ok}",
            log = work.join("child.log").display(),
            ok = work.join("ok").display()
        );
        let node = blut::commands::spec::CommandSpec::from_shell("child", script, &work);
        let spec = json!({
            "name": "rr-child",
            "nodes": [{"stage": blut::commands::stage::CommandStage::NAME, "args": node}],
            "edges": [],
            "expansions": [],
            "version": 1,
        });
        let path = work.join("child.json");
        std::fs::write(&path, spec.to_string()).unwrap();
        blut_with(registry(), &["plan", "run", path.to_str().unwrap()])
            .await
            .expect_err("the first run fails");
        let job = sandbox.jobs().pop().unwrap();
        std::fs::write(work.join("ok"), "").unwrap();
        blut_with(registry(), &["plan", "resume", &job])
            .await
            .unwrap();
        let log = std::fs::read_to_string(work.join("child.log")).unwrap();
        assert_eq!(log.lines().last().unwrap(), format!("{job}~a2 {job}"));
        let (started, _) = sandbox.run(&format!("{job}~a2"));
        assert_eq!(started["parent_run_uid"], job.as_str());
        sandbox.verify().await;
    }

    #[tokio::test]
    async fn an_hpo_search_records_one_run() {
        let sandbox = Sandbox::new();
        let a = json!({"dir": sandbox.work().to_str().unwrap(), "tag": "h"}).to_string();
        blut_with(
            registry(),
            &[
                "hpo",
                "run",
                "rr_recipe",
                "--args",
                &a,
                "--param",
                "lr=uniform(0.1,0.2)",
                "--algo",
                "random",
                "--metric",
                "acc",
                "--max-trials",
                "1",
                "--experiment",
                "H1",
            ],
        )
        .await
        .unwrap();
        let job = sandbox.jobs().pop().unwrap();
        let (started, ended) = sandbox.run(&job);
        assert_eq!(started["recipe"], "rr_recipe");
        assert_eq!(started["experiment"], "H1");
        assert_eq!(ended["outcome"], "completed");
        assert!(ended["metrics"]["acc"].as_f64().unwrap() > 0.5);
        sandbox.verify().await;
    }
}
