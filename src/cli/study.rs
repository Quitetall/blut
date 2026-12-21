// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut study` — ADR 0109 multi-objective studies.
//!
//! A study IS an HPO run whose deliverable is a Pareto front rather than a
//! leaderboard. The trials execute through exactly the same path — same plan
//! build, same broker admission, same DAG cache, same early-stop — so this
//! module deliberately owns none of that. It translates a declared
//! [`StudySpec`] into the HPO command that already exists, then reads the trial
//! stream back with every declared objective instead of one.
//!
//! Reusing the execution path rather than cloning it is the point: the module-ownership
//! invariant is that CLI, TUI, local and remote resolve operations through
//! ONE application module, and a second launcher here would drift from
//! `blut hpo run` on retries, admission and cancellation semantics — the exact
//! failure that invariant exists to prevent.
//!
//! **The scheduler still needs a scalar.** ASHA and friends rank trials to
//! decide what to early-stop, and there is no total order over a vector. The
//! FIRST declared objective is handed to the scheduler for that purpose only;
//! it never decides the deliverable, which is computed from all objectives at
//! the end. This is stated in the run banner so nobody infers that objective
//! one is "the" objective.

use anyhow::{Context, Result, anyhow};
use clap::Subcommand;

use crate::hpo::pareto::Direction;
use crate::hpo::study::{StudySpec, reconstruct_study};

#[derive(Subcommand, Debug)]
pub(super) enum StudyCommand {
    /// Run a study with several objectives and write its Pareto front.
    ///
    /// Samples trials, runs them through the ordinary tuning path, and writes
    /// the Pareto front to `pareto.json`.
    Run {
        /// Study spec (TOML): objectives, search space, sampler.
        spec: String,
        /// Base args as inline JSON (the fixed part; search dims overlay it).
        #[arg(long, default_value = "{}")]
        args: String,
        /// Trial budget.
        #[arg(long, default_value_t = 24)]
        max_trials: u32,
        /// Tenant whose quota admits each trial.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Launcher for trial execution (mirrors `blut hpo run`).
        #[arg(long, default_value = "local")]
        launcher: String,
        /// Print the study's report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Rebuild `pareto.json` from a finished study without running it again.
    ///
    /// Useful after changing a spec's objectives, and to save a study that
    /// crashed after its trials finished.
    Report {
        /// Job id (defaults to the most recent HPO job).
        job: Option<String>,
        /// The study spec whose objectives are read back.
        #[arg(long)]
        spec: String,
        /// Also print the report as JSON, with the job and the file it was
        /// written to.
        #[arg(long)]
        json: bool,
    },
}

// Early-stop knobs a study does not declare, mirroring `blut hpo run`'s clap
// defaults. Named rather than inlined so the coupling is greppable: if those
// defaults move, a study would otherwise keep scheduling on the old values and
// nobody would see the divergence at the call site. `study_defaults_track_hpo_run`
// pins them.
const HPO_BUDGET_KEY: &str = "epoch";
const HPO_ETA: u32 = 3;
const HPO_MIN_BUDGET: u32 = 1;
const HPO_GRACE: u32 = 1;
const HPO_PERCENTILE: u32 = 50;

/// Map a study's sampler name onto the HPO `--algo` that carries it.
///
/// An unrecognised sampler is REFUSED rather than silently downgraded: a study
/// that quietly searched with the wrong algorithm still produces a plausible
/// front, and nobody would know the model was never used.
fn algo_for(sampler: &str) -> Result<&'static str> {
    match sampler.trim().to_ascii_lowercase().as_str() {
        "random" => Ok("random"),
        "tpe" => Ok("tpe"),
        "asha" => Ok("asha"),
        // The model-based samplers run through the ADR 0109 search driver: it
        // fits a GP per objective and scores candidates by expected
        // hypervolume improvement against the live front. All three names map
        // to the same driver because the GP+EHVI path IS the surrogate search
        // this ADR specifies; `grid` is a deterministic baseline and stays out.
        "gp" | "mvtpe" | "surrogate" => Ok("surrogate"),
        other => Err(anyhow!(
            "sampler '{other}' is not a search algorithm `blut study run` can \
             dispatch. Use random | tpe | asha for the single-objective \
             schedulers, or gp | mvtpe | surrogate for the ADR 0109 \
             multi-objective driver. Refusing rather than picking one for you, \
             because a study that silently searched with a different algorithm \
             than it declared still produces a plausible front."
        )),
    }
}

pub(super) async fn run_study(reg: &crate::framework::Catalog, cmd: StudyCommand) -> Result<()> {
    match cmd {
        StudyCommand::Report { job, spec, json } => {
            let spec = load_spec(&spec)?;
            let (job_id, manifest) = super::hpo::resolve_hpo_job(job)?;
            emit_report(&spec, &job_id, &manifest, json)
        }
        StudyCommand::Run {
            spec,
            args,
            max_trials,
            tenant,
            launcher,
            json,
        } => {
            let spec_path = spec;
            let spec = load_spec(&spec_path)?;
            let algo = algo_for(&spec.sampler)?;

            // The scheduler ranks on one metric; the deliverable does not.
            let primary = &spec.objectives[0];
            let mode = match primary.direction {
                Direction::Maximize => "max",
                Direction::Minimize => "min",
            };
            eprintln!(
                "study {}: {} objectives ({}), sampler={} → algo={}, {max_trials} trials",
                spec.recipe,
                spec.objectives.len(),
                spec.objective_names().join(", "),
                spec.sampler,
                algo
            );
            eprintln!(
                "  scheduler ranks on '{}' ({mode}) for early-stop ONLY; the front is \
                 computed from all {} objectives",
                primary.name,
                spec.objectives.len()
            );

            // The search space travels as a temp YAML because that is the
            // interface `hpo run` already takes; re-encoding it here keeps the
            // study spec the single place a space is declared.
            let space_yaml = serde_yaml::to_string(&spec.space)
                .map_err(|e| anyhow!("re-encode search space: {e}"))?;
            let tmp =
                std::env::temp_dir().join(format!("blut-study-space-{}.yaml", std::process::id()));
            std::fs::write(&tmp, space_yaml)
                .with_context(|| format!("write temp search space {}", tmp.display()))?;

            let hpo_cmd = super::hpo::HpoCommand::Run {
                name: spec.recipe.clone(),
                args,
                space: Some(tmp.display().to_string()),
                param: Vec::new(),
                algo: algo.to_string(),
                metric: Some(primary.metric.clone()),
                mode: Some(mode.to_string()),
                // Only the surrogate driver consumes this; the single-objective
                // schedulers ignore it and must not be handed a vector they
                // would silently reduce to its first element.
                objectives: if algo == "surrogate" {
                    Some(
                        serde_json::to_string(&spec.objectives)
                            .map_err(|e| anyhow!("encode objectives: {e}"))?,
                    )
                } else {
                    None
                },
                max_trials,
                seed: spec.seed,
                metric_budget_key: HPO_BUDGET_KEY.to_string(),
                eta: HPO_ETA,
                min_budget: HPO_MIN_BUDGET,
                // NOT hpo run's default of 0 — see StudySpec::max_budget.
                max_budget: spec.max_budget,
                grace: HPO_GRACE,
                percentile: HPO_PERCENTILE,
                shared_cache: false,
                launcher,
                sync_io: false,
                tenant,
                experiment: None,
                json: false,
            };

            let outcome = super::hpo::run_hpo(reg, hpo_cmd).await;
            let _ = std::fs::remove_file(&tmp);
            let job_id = outcome?.ok_or_else(|| anyhow!("study run produced no job id"))?;

            let (_, manifest) = super::hpo::resolve_hpo_job(Some(job_id.clone()))?;
            emit_report(&spec, &job_id, &manifest, json)
        }
    }
}

fn load_spec(path: &str) -> Result<StudySpec> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read study spec {path}"))?;
    StudySpec::from_toml(&text).map_err(|e| anyhow!("{path}: {e}"))
}

/// Read the trial stream back, compute the front, and write `pareto.json` into
/// the job directory beside the other artifacts.
fn emit_report(
    spec: &StudySpec,
    job_id: &str,
    manifest: &crate::hpo::results::HpoManifest,
    json: bool,
) -> Result<()> {
    let lines = crate::jobs::read_status_lines(job_id)
        .with_context(|| format!("read status stream for {job_id}"))?;
    let ledger = reconstruct_study(spec, manifest, &lines);
    let report = ledger.report(spec);

    let dir = crate::jobs::job_dir_path(job_id)?;
    let path = dir.join("pareto.json");
    let body = serde_json::to_string_pretty(&report)
        .map_err(|e| anyhow!("serialize pareto report: {e}"))?;
    // Same temp-then-rename the manifest uses: a reader must never observe a
    // half-written front.
    let tmp = dir.join("pareto.json.tmp");
    std::fs::write(&tmp, &body).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("rename into {}", path.display()))?;

    let measured = ledger
        .trials()
        .iter()
        .filter(|t| t.status.is_measured())
        .count();
    eprintln!(
        "study done: {} non-dominated of {measured} measured ({} trials total) — {}",
        report.front.len(),
        ledger.len(),
        path.display()
    );
    if !report.unmeasured_trials.is_empty() {
        // Named, not hidden: a study whose trials mostly failed must not read
        // as a clean small front.
        eprintln!(
            "  {} trial(s) produced no point: {:?}",
            report.unmeasured_trials.len(),
            report.unmeasured_trials
        );
    }
    if report.front.len() < 2 {
        eprintln!(
            "  NOTE: ADR 0109 expects a front of at least 2 points. A smaller front \
             usually means the objectives do not actually compete, or too few trials \
             produced a complete measurement."
        );
    }
    if json {
        super::json_out::emit(
            "blut.study-report/v1",
            serde_json::json!({ "job_id": job_id, "path": path, "report": report }),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    #[test]
    fn study_run_parses_with_the_adr_gate_s_own_argv() {
        // Exactly the invocation ADR 0109's gate names.
        let cli = Cli::try_parse_from([
            "blut",
            "study",
            "run",
            "tests/fixtures/study_multiobj.toml",
            "--max-trials",
            "24",
        ])
        .expect("the gate's argv must parse");
        match cli.command {
            Some(Command::Study {
                cmd: StudyCommand::Run {
                    spec, max_trials, ..
                },
            }) => {
                assert_eq!(spec, "tests/fixtures/study_multiobj.toml");
                assert_eq!(max_trials, 24);
            }
            other => panic!("expected study run, got {other:?}"),
        }
    }

    #[test]
    fn study_report_parses_and_defaults_its_job_to_the_latest() {
        let cli =
            Cli::try_parse_from(["blut", "study", "report", "--spec", "s.toml"]).expect("parse");
        match cli.command {
            Some(Command::Study {
                cmd: StudyCommand::Report { job, spec, .. },
            }) => {
                assert_eq!(spec, "s.toml");
                assert!(job.is_none(), "omitted job means the most recent");
            }
            other => panic!("expected study report, got {other:?}"),
        }
    }

    #[test]
    fn study_defaults_track_hpo_run() {
        // A study does not declare early-stop knobs, so it inherits `blut hpo
        // run`'s. Parse an hpo run with none supplied and require the clap
        // defaults to equal the constants used here — if someone retunes
        // `hpo run`, this fails instead of a study silently scheduling on the
        // old values.
        let cli = Cli::try_parse_from(["blut", "hpo", "run", "demo"]).expect("parse");
        match cli.command {
            Some(Command::Hpo {
                cmd:
                    crate::cli::hpo::HpoCommand::Run {
                        metric_budget_key,
                        eta,
                        min_budget,
                        max_budget,
                        grace,
                        percentile,
                        ..
                    },
            }) => {
                assert_eq!(metric_budget_key, HPO_BUDGET_KEY);
                assert_eq!(eta, HPO_ETA);
                assert_eq!(min_budget, HPO_MIN_BUDGET);
                // A study does NOT inherit this one. `hpo run` defaults it to
                // 0, and `budget >= 0` is vacuously true, so a study inheriting
                // it would treat every trial as complete on its first reporting
                // step. StudySpec declares its own, defaulting to 1.
                assert_eq!(max_budget, 0, "hpo run's default, deliberately overridden");
                assert_eq!(grace, HPO_GRACE);
                assert_eq!(percentile, HPO_PERCENTILE);
            }
            other => panic!("expected hpo run, got {other:?}"),
        }
    }

    #[test]
    fn the_reachable_samplers_map_to_their_hpo_algo() {
        assert_eq!(algo_for("random").unwrap(), "random");
        assert_eq!(algo_for("TPE").unwrap(), "tpe", "case-insensitive");
        assert_eq!(algo_for(" asha ").unwrap(), "asha", "trimmed");
    }

    #[test]
    fn the_objectives_study_encodes_are_what_the_driver_decodes() {
        // The two sides are joined by a JSON string on the command, so nothing
        // in the type system pins them together. This does: encode exactly as
        // `run_study` does, decode exactly as the surrogate branch does, and
        // require the objectives to survive intact — including direction, which
        // is what decides which way the front grows.
        let spec =
            StudySpec::from_toml(include_str!("../../tests/fixtures/study_multiobj.toml")).unwrap();
        let wire = serde_json::to_string(&spec.objectives).expect("encode");
        let decoded: Vec<crate::hpo::study::Objective> =
            serde_json::from_str(&wire).expect("the driver must be able to decode it");
        assert_eq!(decoded, spec.objectives);
        assert_eq!(decoded[0].direction, Direction::Minimize);
        assert_eq!(decoded[1].direction, Direction::Maximize);
        assert_eq!(
            decoded[0].metric, "eval.prd",
            "the dotted metric key survives"
        );
    }

    #[test]
    fn only_the_surrogate_algo_is_handed_an_objective_vector() {
        // A single-objective scheduler handed a vector would silently reduce it
        // to its first element and report a front it never searched for, so the
        // field is populated for exactly one algo.
        for (sampler, expect_some) in [
            ("mvtpe", true),
            ("gp", true),
            ("tpe", false),
            ("random", false),
            ("asha", false),
        ] {
            let algo = algo_for(sampler).unwrap();
            assert_eq!(
                algo == "surrogate",
                expect_some,
                "{sampler} → {algo}: objective vector is passed iff the driver runs"
            );
        }
    }

    #[test]
    fn the_model_based_samplers_reach_the_adr_0109_driver() {
        // gp / mvtpe / surrogate all dispatch to the search driver: the GP+EHVI
        // path IS the surrogate search this ADR specifies, so they are one
        // algorithm under three names a spec might reasonably use.
        for s in ["gp", "mvtpe", "surrogate", "MVTPE", " gp "] {
            assert_eq!(algo_for(s).unwrap(), "surrogate", "{s}");
        }
    }

    #[test]
    fn an_unknown_sampler_is_refused_rather_than_downgraded() {
        // `grid` is a deterministic baseline, not a search algorithm this
        // command dispatches; nonsense is likewise refused. Neither may quietly
        // become random search — that still produces a plausible front.
        for s in ["grid", "bananas", ""] {
            let err = algo_for(s).expect_err("must refuse").to_string();
            assert!(
                err.contains("Refusing rather than picking one"),
                "{s}: {err}"
            );
            assert!(err.contains("plausible front"), "{s}: must say why: {err}");
        }
    }

    #[test]
    fn the_gate_fixture_now_dispatches_to_the_driver() {
        // The shipped fixture declares mvtpe. With the driver wired it must
        // reach `--algo surrogate` — previously this asserted the opposite,
        // which was the honest state before the factory existed.
        let spec =
            StudySpec::from_toml(include_str!("../../tests/fixtures/study_multiobj.toml")).unwrap();
        assert_eq!(spec.sampler, "mvtpe");
        assert_eq!(algo_for(&spec.sampler).unwrap(), "surrogate");
        assert_eq!(
            spec.objectives.len(),
            2,
            "the driver refuses anything but 2 objectives, so the fixture must \
             declare exactly 2 or the gate cannot run"
        );
    }
}
