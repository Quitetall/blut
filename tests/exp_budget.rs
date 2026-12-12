// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EX-budget: projection, accounting, ceilings, money and job GPU time,
//! through the public API.
//!
//! - the projection's fallback chain, one test per step and role;
//! - the units at every boundary (GPU-ms against wall-ms);
//! - accounting: spent, live reservations of every role, queued projections,
//!   a not-admitted job's release, and a race through the ledger lock;
//! - ceilings and the outcome of a job stopped at one;
//! - the money check through `cost::budget_guard`;
//! - `gpu_ms_of_job` and the script default timeouts.
//!
//! Every ledger, cap file and job directory is in a temp dir; nothing reads
//! the environment.

use std::path::Path;

use blut::broker::history::{EstimateKey, estimate_from};
use blut::cost::{self, Micros};
use blut::exp::budget::{
    self, BudgetState, CeilingSource, NodeEstimateInput, Projection, ProjectionRequest,
    ProjectionSource, UsdContext,
};
use blut::exp::ledger::{ExpLedger, ExpLedgerRead};
use blut_types::experiment::{
    BudgetSpec, ExpRecord, ExperimentState, PreflightOutcome, PreflightRecord, PreflightRecorded,
    StateChange, TrainEstimate, TrialEnded, TrialOutcome, TrialPurpose, TrialQueued, TrialRefusal,
    TrialRole, TrialStarted,
};
use blut_types::history::{DurationSample, SampleOutcome};
use blut_types::queue::Estimate;

const T: &str = "default";
const EXP: &str = "digits";
const HOUR: u64 = 3_600_000;

// ── fixtures ─────────────────────────────────────────────────────────

struct Fixture {
    _dir: tempfile::TempDir,
    ledger: ExpLedger,
    at: i64,
    job: u32,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ledger = ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
        Self {
            _dir: dir,
            ledger,
            at: 1_000,
            job: 0,
        }
    }

    fn push(&mut self, record: impl Into<ExpRecord>) {
        self.at += 1;
        self.ledger.append(&record.into()).unwrap();
    }

    /// Queue seed `seed` of `arm`, projected at `projected`; its trial id.
    fn queue(&mut self, arm: &str, seed: u64, projected: u64) -> String {
        let q = TrialQueued::new(T, EXP, self.at, arm, seed, 0, TrialPurpose::Challenger)
            .with_projected_gpu_ms(projected);
        let id = q.trial_id.clone();
        self.push(q);
        id
    }

    /// Start a job of `trial` in `role` reserving `reserved`.
    fn start(&mut self, trial: &str, role: TrialRole, reserved: u64) -> TrialStarted {
        self.job += 1;
        let s = TrialStarted::new(T, EXP, self.at, trial, role, 1, format!("job-{}", self.job))
            .with_reserved_gpu_ms(reserved);
        self.push(s.clone());
        s
    }

    fn end(&mut self, started: &TrialStarted, outcome: TrialOutcome, gpu_ms: u64) {
        let e = TrialEnded::new(started, self.at, outcome).with_gpu_ms(gpu_ms);
        self.push(e);
    }

    /// A completed job of `arm` in `role` that used `gpu_ms`.
    fn finished(&mut self, arm: &str, seed: u64, role: TrialRole, gpu_ms: u64) {
        let trial = self.queue(arm, seed, 0);
        let s = self.start(&trial, role, 0);
        self.end(&s, TrialOutcome::Completed, gpu_ms);
    }

    fn preflight(&mut self, arm: &str, fingerprint: &str, estimate_ms: Option<u64>, gpu_ms: u64) {
        let record =
            PreflightRecord::new(arm, fingerprint, "suite", "host", PreflightOutcome::Passed)
                .with_estimate(estimate_ms.map(|ms| TrainEstimate::new(ms, 1000, "step time")))
                .with_gpu_ms(gpu_ms);
        self.push(PreflightRecorded::new(T, EXP, self.at, "me", record));
    }

    fn read(&self) -> ExpLedgerRead {
        self.ledger.read().unwrap()
    }

    fn state(&self) -> BudgetState {
        BudgetState::from_ledger(&self.read(), T, EXP)
    }
}

fn no_history(_: &str) -> Estimate {
    Estimate::no_history(0, 3)
}

fn gpu_node(gpus: u32) -> NodeEstimateInput {
    NodeEstimateInput::new("train", gpus)
}

fn req(arm: &str, role: TrialRole) -> ProjectionRequest<'_> {
    ProjectionRequest::new(T, EXP, arm, role)
}

fn limited(hours: f64) -> BudgetSpec {
    BudgetSpec::new().with_gpu_hours(Some(hours))
}

// ── the fallback chain ───────────────────────────────────────────────

#[test]
fn step_1_train_uses_this_arms_p80() {
    let mut fx = Fixture::new();
    for (seed, ms) in [
        (1, 10_000),
        (2, 20_000),
        (3, 30_000),
        (4, 40_000),
        (5, 50_000),
    ] {
        fx.finished("a1", seed, TrialRole::Train, ms);
    }
    // Another arm and another role must not count.
    fx.finished("a2", 9, TrialRole::Train, 999_000);
    fx.finished("a1", 9, TrialRole::Eval, 999_000);
    fx.preflight("a1", "fp1", Some(1), 0);
    let p = budget::project(
        &[gpu_node(2)],
        &fx.read(),
        &req("a1", TrialRole::Train)
            .with_fingerprint(Some("fp1"))
            .with_champion_arm(Some("a2")),
        &no_history,
    )
    .unwrap();
    assert_eq!(p.source, ProjectionSource::ArmHistory);
    assert_eq!(p.gpu_ms, 40_000);
    assert_eq!(p.wall_ms, 20_000);
}

#[test]
fn step_1_eval_uses_this_arms_eval_p80() {
    let mut fx = Fixture::new();
    fx.finished("a1", 1, TrialRole::Eval, 7_000);
    fx.finished("a1", 2, TrialRole::Train, 100_000);
    let p = budget::project(
        &[gpu_node(1)],
        &fx.read(),
        &req("a1", TrialRole::Eval),
        &no_history,
    )
    .unwrap();
    assert_eq!(p.source, ProjectionSource::ArmHistory);
    assert_eq!(p.gpu_ms, 7_000);
}

/// A new script arm with a preflight estimate projects from it, not from the
/// champion's time.
#[test]
fn step_2_train_prefers_the_preflight_estimate_to_the_champion() {
    let mut fx = Fixture::new();
    fx.finished("champ", 1, TrialRole::Train, 500_000);
    fx.preflight("a1", "fp-old", Some(1_000_000), 0);
    fx.preflight("a1", "fp1", Some(10_000), 0);
    fx.preflight("a1", "fp1", None, 0); // newer, with no estimate: skipped
    let p = budget::project(
        &[gpu_node(2)],
        &fx.read(),
        &req("a1", TrialRole::Train)
            .with_fingerprint(Some("fp1"))
            .with_champion_arm(Some("champ")),
        &no_history,
    )
    .unwrap();
    assert_eq!(p.source, ProjectionSource::Preflight);
    assert_eq!(p.wall_ms, 12_000, "× 1.2");
    assert_eq!(p.gpu_ms, 24_000, "× 1.2 × gpu_count");
}

#[test]
fn step_2_is_for_train_only_so_eval_goes_to_the_champion() {
    let mut fx = Fixture::new();
    fx.finished("champ", 1, TrialRole::Eval, 3_000);
    fx.preflight("a1", "fp1", Some(10_000), 0);
    let p = budget::project(
        &[gpu_node(1)],
        &fx.read(),
        &req("a1", TrialRole::Eval)
            .with_fingerprint(Some("fp1"))
            .with_champion_arm(Some("champ")),
        &no_history,
    )
    .unwrap();
    assert_eq!(p.source, ProjectionSource::ChampionHistory);
    assert_eq!(p.gpu_ms, 3_000);
}

#[test]
fn step_2a_train_uses_the_champions_p80() {
    let mut fx = Fixture::new();
    fx.finished("champ", 1, TrialRole::Train, 60_000);
    fx.finished("champ", 2, TrialRole::Eval, 1_000);
    let p = budget::project(
        &[gpu_node(3)],
        &fx.read(),
        &req("a1", TrialRole::Train).with_champion_arm(Some("champ")),
        &no_history,
    )
    .unwrap();
    assert_eq!(p.source, ProjectionSource::ChampionHistory);
    assert_eq!(p.gpu_ms, 60_000);
    assert_eq!(p.wall_ms, 20_000);
}

#[test]
fn step_2a_eval_uses_the_champions_eval_p80() {
    let mut fx = Fixture::new();
    fx.finished("champ", 1, TrialRole::Eval, 4_000);
    let p = budget::project(
        &[gpu_node(1)],
        &fx.read(),
        &req("a1", TrialRole::Eval).with_champion_arm(Some("champ")),
        &no_history,
    )
    .unwrap();
    assert_eq!(p.source, ProjectionSource::ChampionHistory);
    assert_eq!(p.gpu_ms, 4_000);
}

fn step_3(role: TrialRole) {
    let fx = Fixture::new();
    let history = |w: &str| match w {
        "train" => Estimate::known(5, 900, 1_000, None),
        _ => Estimate::known(5, 400, 500, None),
    };
    let nodes = [
        gpu_node(2),
        NodeEstimateInput::new("score", 1),
        NodeEstimateInput::new("report", 0),
    ];
    let p = budget::project(&nodes, &fx.read(), &req("a1", role), &history).unwrap();
    assert_eq!(p.source, ProjectionSource::NodeHistory);
    assert_eq!(p.gpu_ms, 2 * 1_000 + 500);
    assert_eq!(p.wall_ms, 1_500);
}

#[test]
fn step_3_train_sums_node_history_times_gpus() {
    step_3(TrialRole::Train);
}

#[test]
fn step_3_eval_sums_node_history_times_gpus() {
    step_3(TrialRole::Eval);
}

fn step_4(role: TrialRole) {
    let fx = Fixture::new();
    let history = |w: &str| match w {
        "train" => Estimate::known(5, 900, 1_000, None),
        _ => Estimate::no_history(1, 3),
    };
    let nodes = [
        gpu_node(1),
        NodeEstimateInput::new("score", 4).with_timeout_ms(Some(2_000)),
    ];
    let p = budget::project(&nodes, &fx.read(), &req("a1", role), &history).unwrap();
    assert_eq!(p.source, ProjectionSource::DeclaredTimeout);
    assert_eq!(p.gpu_ms, 1_000 + 4 * 2_000);
}

#[test]
fn step_4_train_falls_back_to_declared_timeouts() {
    step_4(TrialRole::Train);
}

#[test]
fn step_4_eval_falls_back_to_declared_timeouts() {
    step_4(TrialRole::Eval);
}

#[test]
fn nothing_is_unknown_when_unlimited_and_refused_when_limited() {
    let fx = Fixture::new();
    for role in [TrialRole::Train, TrialRole::Eval] {
        let p = budget::project(&[gpu_node(1)], &fx.read(), &req("a1", role), &no_history).unwrap();
        assert_eq!(p, Projection::new(0, 0, ProjectionSource::Unknown));

        let refusal = budget::project(
            &[gpu_node(1)],
            &fx.read(),
            &req("a1", role).with_remaining_gpu_ms(Some(HOUR)),
            &no_history,
        )
        .unwrap_err();
        assert!(matches!(
            refusal.reason,
            TrialRefusal::Budget { remaining_gpu_ms, .. } if remaining_gpu_ms == HOUR
        ));
        let hint = refusal.hint.clone().unwrap();
        assert!(hint.contains("blut exp arm check digits a1"), "{hint}");
        assert!(
            refusal.to_string().contains("blut exp arm check"),
            "{refusal}"
        );
    }
}

// ── units ────────────────────────────────────────────────────────────

#[test]
fn estimate_node_wall_p80_times_gpu_count_is_the_projection() {
    let samples: Vec<DurationSample> = [100_000, 200_000, 300_000, 400_000, 500_000]
        .iter()
        .enumerate()
        .map(|(i, ms)| {
            DurationSample::new(
                format!("j{i}"),
                0,
                "train",
                SampleOutcome::Done,
                *ms,
                1 + i as u64,
            )
        })
        .collect();
    let history = |w: &str| estimate_from(&samples, &EstimateKey::new(None, w));
    let Estimate::Known { p80_ms, .. } = history("train") else {
        panic!("expected an estimate");
    };
    let fx = Fixture::new();
    let p = budget::project(
        &[gpu_node(4)],
        &fx.read(),
        &req("a1", TrialRole::Train),
        &history,
    )
    .unwrap();
    assert_eq!(p.gpu_ms, p80_ms * 4);
    assert_eq!(p.wall_ms, p80_ms);
    assert_eq!(budget::gpu_ms_of_wall(p80_ms, 4), p.gpu_ms);
    assert_eq!(budget::wall_ms_ceil(7, 2), 4);
    assert_eq!(budget::wall_ms_floor(7, 2), 3);
}

#[test]
fn a_four_gpu_node_gets_a_quarter_of_a_one_gpu_nodes_ceiling() {
    let spec = limited(1.0);
    let state = BudgetState::new();
    let p80 = Some(10 * HOUR); // the factor cap never binds
    let one = budget::node_ceiling(&spec, &state, &gpu_node(1), p80);
    let four = budget::node_ceiling(&spec, &state, &gpu_node(4), p80);
    assert_eq!(one.source, CeilingSource::Budget);
    assert_eq!(one.wall_ms, Some(HOUR));
    assert_eq!(four.wall_ms, Some(HOUR / 4));
}

#[test]
fn a_cpu_only_plan_projects_zero_and_gets_only_its_timeout() {
    let fx = Fixture::new();
    let cpu = NodeEstimateInput::new("eval", 0).with_timeout_ms(Some(5_000));
    let known = |_: &str| Estimate::known(5, 1, 1, None);
    let p = budget::project(
        std::slice::from_ref(&cpu),
        &fx.read(),
        &req("a1", TrialRole::Eval).with_remaining_gpu_ms(Some(0)),
        &known,
    )
    .unwrap();
    assert_eq!(p, Projection::new(0, 0, ProjectionSource::NoGpu));
    let c = budget::node_ceiling(&limited(0.0), &BudgetState::new(), &cpu, Some(1));
    assert_eq!(c.wall_ms, Some(5_000));
    assert_eq!(c.source, CeilingSource::Declared);
    assert_eq!(c.reserved_gpu_ms, 0);
}

// ── accounting ───────────────────────────────────────────────────────

#[test]
fn state_counts_spent_live_reservations_and_queued() {
    let mut fx = Fixture::new();
    let t1 = fx.queue("a1", 1, 9_000);
    let train = fx.start(&t1, TrialRole::Train, 5_000);
    fx.end(&train, TrialOutcome::Completed, 4_000);
    let eval = fx.start(&t1, TrialRole::Eval, 700); // live eval reservation
    let t2 = fx.queue("a1", 2, 3_000);
    let _ = fx.queue("a2", 3, 50); // the arm is cancelled below
    fx.push(
        ExperimentState::new(T, EXP, fx.at, StateChange::Cancelled, "me")
            .with_arm(Some("a2".into())),
    );
    fx.preflight("a1", "fp", None, 600);
    // Another experiment never counts.
    fx.push(
        TrialQueued::new(T, "other", fx.at, "a1", 1, 0, TrialPurpose::Challenger)
            .with_projected_gpu_ms(1_000_000u64),
    );

    let s = fx.state();
    assert_eq!(s.spent_gpu_ms, 4_000 + 600, "preflight GPU time is spent");
    assert_eq!(s.reserved_gpu_ms(), 700);
    assert_eq!(s.reserved.get(&eval.job_id), Some(&700));
    assert_eq!(s.queued_gpu_ms(), 3_000);
    assert_eq!(s.committed_gpu_ms(), 4_600 + 700 + 3_000);
    assert_eq!(s.clone().excluding_trial(&t2).queued_gpu_ms(), 0);
    assert_eq!(s.clone().excluding_job(&eval.job_id).reserved_gpu_ms(), 0);
    assert_eq!(s.remaining_gpu_ms(&limited(1.0)), Some(HOUR - 8_300));
    assert_eq!(s.remaining_gpu_ms(&BudgetSpec::new()), None);
}

#[test]
fn a_not_admitted_job_releases_its_reservation_at_no_cost() {
    let mut fx = Fixture::new();
    let t = fx.queue("a1", 1, 0);
    let s = fx.start(&t, TrialRole::Train, HOUR);
    assert_eq!(fx.state().reserved_gpu_ms(), HOUR);
    fx.end(&s, TrialOutcome::NotAdmitted, 0);
    let state = fx.state();
    assert_eq!(state.reserved_gpu_ms(), 0);
    assert_eq!(state.spent_gpu_ms, 0);
}

#[test]
fn check_refuses_over_the_remainder_and_once_spent_reaches_the_budget() {
    let spec = limited(1.0);
    let mut fx = Fixture::new();
    let t = fx.queue("a1", 1, 0);
    let s = fx.start(&t, TrialRole::Train, 0);
    fx.end(&s, TrialOutcome::Completed, HOUR - 1_000);
    let state = fx.state();
    let fits = Projection::new(1_000, 1_000, ProjectionSource::ArmHistory);
    let over = Projection::new(1_001, 1_001, ProjectionSource::ArmHistory);
    assert_eq!(budget::check(&spec, &state, &fits), Ok(()));
    assert_eq!(
        budget::check(&spec, &state, &over),
        Err(TrialRefusal::Budget {
            projected_gpu_ms: 1_001,
            remaining_gpu_ms: 1_000
        })
    );
    // Overrun: no new job starts once spent ≥ budget, even a free one.
    let s2 = fx.start(&t, TrialRole::Eval, 0);
    fx.end(&s2, TrialOutcome::Completed, 5_000);
    let zero = Projection::new(0, 0, ProjectionSource::NoGpu);
    assert!(budget::check(&spec, &fx.state(), &zero).is_err());
    assert_eq!(
        budget::check(&BudgetSpec::new(), &fx.state(), &over),
        Ok(())
    );
}

/// Two drivers reserve at once; the budget fits one. Exactly one wins.
#[cfg(any(unix, windows))]
#[test]
fn two_threads_never_over_commit() {
    let spec = limited(1.0);
    for round in 0..20 {
        let fx = Fixture::new();
        let barrier = std::sync::Barrier::new(2);
        let results: Vec<Result<(), TrialRefusal>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|i| {
                    let (fx, barrier, spec) = (&fx, &barrier, &spec);
                    scope.spawn(move || {
                        let started = TrialStarted::new(
                            T,
                            EXP,
                            1,
                            format!("trial-{i}"),
                            TrialRole::Train,
                            1,
                            format!("job-{round}-{i}"),
                        )
                        .with_reserved_gpu_ms(HOUR * 2 / 3);
                        barrier.wait();
                        budget::reserve(&fx.ledger, &started, spec).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let refused = results.iter().filter(|r| r.is_err()).count();
        assert_eq!(refused, 1, "round {round}: {results:?}");
        let state = fx.state();
        assert_eq!(state.reserved.len(), 1, "only the winner was appended");
        assert!(state.committed_gpu_ms() <= HOUR);
    }
}

#[test]
fn reserve_does_not_count_the_trials_own_queued_projection() {
    let spec = limited(1.0);
    let mut fx = Fixture::new();
    let t = fx.queue("a1", 1, HOUR);
    let started =
        TrialStarted::new(T, EXP, 1, &t, TrialRole::Train, 1, "job-x").with_reserved_gpu_ms(HOUR);
    assert_eq!(
        budget::reserve(&fx.ledger, &started, &spec).unwrap(),
        Ok(())
    );
    let state = fx.state();
    assert_eq!(state.queued_gpu_ms(), 0);
    assert_eq!(state.reserved_gpu_ms(), HOUR);
}

// ── ceilings ─────────────────────────────────────────────────────────

#[test]
fn an_unlimited_budget_ceiling_is_the_declared_timeout() {
    let node = gpu_node(2).with_timeout_ms(Some(7 * HOUR));
    let c = budget::node_ceiling(&BudgetSpec::new(), &BudgetState::new(), &node, Some(HOUR));
    assert_eq!(c.wall_ms, Some(7 * HOUR));
    assert_eq!(c.source, CeilingSource::Declared);
    assert_eq!(c.reserved_gpu_ms, 2 * HOUR, "reservation = p80 × gpus");
}

#[test]
fn a_limited_ceiling_is_the_smaller_of_factor_and_remainder() {
    let spec = limited(10.0);
    let mut state = BudgetState::new();
    state.spent_gpu_ms = 2 * HOUR;
    state.reserved.insert("other".into(), 4 * HOUR);
    state.queued.insert("q".into(), 100 * HOUR); // never subtracted
    // remainder = (10 − 2 − 4) h = 4 h of GPU over 2 GPUs = 2 h wall.
    let short = budget::node_ceiling(&spec, &state, &gpu_node(2), Some(HOUR / 2));
    assert_eq!(short.wall_ms, Some(3 * HOUR / 2), "3 × p80");
    assert_eq!(short.source, CeilingSource::Factor);
    let long = budget::node_ceiling(&spec, &state, &gpu_node(2), Some(HOUR));
    assert_eq!(long.wall_ms, Some(2 * HOUR), "remainder / gpus");
    assert_eq!(long.source, CeilingSource::Budget);
}

#[test]
fn a_trial_at_1_2_p80_finishes_and_ceilings_map_to_outcomes() {
    let spec = limited(100.0);
    let p80 = 10 * 60_000;
    let c = budget::node_ceiling(&spec, &BudgetState::new(), &gpu_node(1), Some(p80));
    let ran = p80 * 12 / 10;
    assert!(ran < c.wall_ms.unwrap(), "a run at 1.2 × p80 is not killed");
    assert_eq!(c.source, CeilingSource::Factor);
    assert_eq!(
        budget::outcome_for_timeout(c.source),
        TrialOutcome::TimedOut
    );

    let tight = budget::node_ceiling(&limited(0.1), &BudgetState::new(), &gpu_node(1), Some(HOUR));
    assert_eq!(tight.source, CeilingSource::Budget);
    assert_eq!(
        budget::outcome_for_timeout(tight.source),
        TrialOutcome::BudgetExhausted
    );
}

#[test]
fn script_default_timeouts() {
    let spec = BudgetSpec::new();
    assert_eq!(budget::script_timeout_ms(None, &spec, Some(14_000)), HOUR);
    assert_eq!(
        budget::script_timeout_ms(None, &spec, Some(4 * HOUR)),
        12 * HOUR
    );
    assert_eq!(budget::script_timeout_ms(None, &spec, None), 24 * HOUR);
    assert_eq!(
        budget::script_timeout_ms(Some(90), &spec, Some(4 * HOUR)),
        90_000
    );

    let mut fx = Fixture::new();
    fx.preflight("a1", "fp1", Some(4 * HOUR), 0);
    let est = budget::preflight_estimate_ms(&fx.read(), T, EXP, "fp1");
    assert_eq!(est, Some(4 * HOUR));
    assert_eq!(
        budget::preflight_estimate_ms(&fx.read(), T, EXP, "fp2"),
        None
    );
}

// ── money ────────────────────────────────────────────────────────────

#[test]
fn projected_micros_prices_gpu_time_rounding_up() {
    assert_eq!(cost::projected_micros(HOUR, 2_000_000), Micros(2_000_000));
    assert_eq!(cost::projected_micros(1, 1), Micros(1));
    assert_eq!(cost::projected_micros(0, 5), Micros(0));
    assert_eq!(cost::projected_micros(u64::MAX, u64::MAX), Micros(i64::MAX));
}

fn usd_check(spec: &BudgetSpec, cap_path: &Path, gpu_ms: u64) -> Result<(), budget::BudgetRefusal> {
    let ctx = UsdContext::new(T, 1_000_000, &[], cap_path);
    let p = Projection::new(gpu_ms, gpu_ms, ProjectionSource::ArmHistory);
    budget::check_usd(spec, &BudgetState::new(), &p, &ctx)
}

#[test]
fn a_missing_budget_toml_refuses_only_with_usd_set() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("budget.toml");
    assert!(usd_check(&BudgetSpec::new(), &missing, HOUR).is_ok());

    let spec = BudgetSpec::new().with_usd_micros(Some(10_000_000));
    let refusal = usd_check(&spec, &missing, HOUR).unwrap_err();
    assert!(
        refusal
            .hint
            .as_deref()
            .unwrap()
            .contains("budget cap exceeded"),
        "routed through budget_guard: {refusal}"
    );

    std::fs::write(&missing, "default_cents = 500\n").unwrap();
    assert!(usd_check(&spec, &missing, HOUR).is_ok(), "$1 of $5");
    assert!(usd_check(&spec, &missing, 6 * HOUR).is_err(), "$6 of $5");
}

#[test]
fn the_experiments_usd_budget_bounds_committed_plus_projected() {
    let dir = tempfile::tempdir().unwrap();
    let cap = dir.path().join("budget.toml");
    std::fs::write(&cap, "default_cents = 1000000\n").unwrap();
    let spec = BudgetSpec::new().with_usd_micros(Some(2_000_000)); // $2 at $1/GPU-h
    assert!(usd_check(&spec, &cap, 2 * HOUR).is_ok());
    let refusal = usd_check(&spec, &cap, 2 * HOUR + 1).unwrap_err();
    assert_eq!(
        refusal.reason,
        TrialRefusal::Budget {
            projected_gpu_ms: 2 * HOUR + 1,
            remaining_gpu_ms: 2 * HOUR
        }
    );
}

// ── what a job used ──────────────────────────────────────────────────

#[test]
fn gpu_ms_of_job_excludes_a_paused_interval() {
    let dir = tempfile::tempdir().unwrap();
    let grant = r#""grant":{"cpu_millis":0,"ram_bytes":0,"gpu_devices":[0,1],"pools":{}}"#;
    let lines = [
        r#"{"kind":"stage_begin","node_idx":0,"stage_name":"train","at_ms":0}"#.to_string(),
        r#"{"kind":"stage_held","node_idx":0,"stage_name":"train","hold":[],"at_ms":10}"#
            .to_string(),
        format!(
            r#"{{"kind":"stage_admitted","node_idx":0,"stage_name":"train","waited_ms":1000,{grant},"at_ms":1000}}"#
        ),
        r#"{"kind":"stage_paused","node_idx":0,"stage_name":"train","at_ms":3000}"#.to_string(),
        r#"{"kind":"stage_resumed","node_idx":0,"stage_name":"train","paused_ms":4000,"at_ms":7000}"#
            .to_string(),
        r#"{"kind":"stage_end","node_idx":0,"stage_name":"train","duration_ms":1,"at_ms":9000}"#
            .to_string(),
    ];
    std::fs::write(dir.path().join("status.jsonl"), lines.join("\n") + "\n").unwrap();
    // (9 s − 1 s admitted − 4 s paused) × 2 granted GPUs.
    assert_eq!(budget::gpu_ms_of_job(dir.path()).unwrap(), 8_000);
}
