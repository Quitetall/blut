// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Champion and arm aliases in the model registry (EX-alias-core,
//! docs/EXPERIMENTS.md D2 and D3), through the public API only:
//!
//! - the alias classes and the `blut model` verbs that refuse reserved ones;
//! - who owns a model name, where a checkpoint came from, and the arm aliases
//!   a trained checkpoint gets;
//! - the champion gate, champion moves as a compare-and-swap with their
//!   evidence, rollback and the champion stacks the cache keeps;
//! - the status of a checkpoint, `model-path://`, the use policy of arm
//!   aliases, and `plan resume` after an arm alias moved.
//!
//! The tests that read the environment take one lock and point every state
//! directory into a temp dir.
// The env lock is a std Mutex held across the awaited CLI calls, as in the
// other env-pinning tests; no other task contends for it.
#![allow(clippy::await_holding_lock)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::model_registry::{
    self as mr, AliasClass, ChampionEvidence, ChampionExpectation, ChampionMoveError, GateVerdict,
    ModelOrigin,
};
use blut_types::experiment::{
    ChampionPins, Decider, Decision, ExpRecord, ExpVerdict, ExperimentDeclared, MetricSet, Needs,
    PromotionPolicy, ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject, StatsLevel,
    TrialMarker, TrialPurpose, TrialRole, VerdictAction, VerdictRecorded,
};
use rusqlite::Connection;

const T: &str = "default";
const MODEL: &str = "digits";
const EXP: &str = "digits-exp";

/// A checkpoint hash made of one repeated hex digit.
fn h(c: char) -> String {
    std::iter::repeat_n(c, 64).collect()
}

/// A fresh registry file.
fn registry() -> (tempfile::TempDir, PathBuf, Connection) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("registry.db");
    let conn = mr::open_at(&path).unwrap();
    (dir, path, conn)
}

/// A registry whose model name belongs to the experiment.
fn claimed() -> (tempfile::TempDir, PathBuf, Connection) {
    let (dir, path, conn) = registry();
    mr::claim_name(&conn, T, MODEL, EXP, 1).unwrap();
    (dir, path, conn)
}

/// Seed `seed` (number `index`) of `arm`, trained by `job`.
fn origin(hash: &str, job: &str, arm: &str, seed: u64, index: u32) -> ModelOrigin {
    ModelOrigin::new(hash, T, MODEL, job).with_trial(EXP, arm, seed, index)
}

fn pointer(conn: &Connection, alias: &str) -> Option<String> {
    mr::resolve_pointer(conn, T, MODEL, alias).unwrap()
}

fn pins(suite: &str) -> ChampionPins {
    ChampionPins::new(suite, "")
}

fn person() -> Decider {
    Decider::Bootstrap {
        actor: "ana".into(),
        reason: "the first one".into(),
    }
}

/// Register `hash` as seed 0 of `arm` and make it the first champion.
fn bootstrap(conn: &mut Connection, hash: &str, arm: &str, suite: &str) {
    mr::register_arm_model(conn, &origin(hash, &format!("job-{arm}"), arm, 0, 0), 2).unwrap();
    let ev = ChampionEvidence::new(EXP, pins(suite).with_arm(Some(arm.to_string())), person())
        .with_arm(Some(arm.to_string()))
        .with_seed(Some(0));
    mr::promote_champion(
        conn,
        hash,
        T,
        MODEL,
        &ev,
        PromotionPolicy::Approve,
        &ChampionExpectation::default(),
        &[],
        None,
        3,
    )
    .unwrap();
}

/// What the champion is now, as a caller would expect it.
fn now_expected(conn: &Connection) -> ChampionExpectation {
    ChampionExpectation::of(mr::current_champion(conn, T, MODEL).unwrap().as_ref())
}

/// Evidence that `arm` (seed 0) won verdict `verdict` on `suite`.
fn won(arm: &str, suite: &str, decider: Decider, decision: Decision) -> ChampionEvidence {
    ChampionEvidence::new(EXP, pins(suite).with_arm(Some(arm.to_string())), decider).with_verdict(
        arm,
        0,
        format!("verdict-{arm}"),
        decision,
    )
}

fn approved() -> Decider {
    Decider::Approved {
        actor: "ana".into(),
        reason: "it wins".into(),
    }
}

/// Register `hash` as seed 0 of `arm` and promote it over the champion.
fn promote(conn: &mut Connection, hash: &str, arm: &str, suite: &str) -> i64 {
    mr::register_arm_model(conn, &origin(hash, &format!("job-{arm}"), arm, 0, 0), 4).unwrap();
    let expected = now_expected(conn);
    mr::promote_champion(
        conn,
        hash,
        T,
        MODEL,
        &won(arm, suite, approved(), Decision::Promote),
        PromotionPolicy::Approve,
        &expected,
        &[],
        None,
        5,
    )
    .unwrap()
    .seq
}

fn rows(conn: &Connection, table: &str) -> i64 {
    conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
        .unwrap()
}

// ── 1. alias classes ────────────────────────────────────────────────

#[test]
fn classify_alias_accepts_the_reserved_grammar_and_rejects_the_rest() {
    let arm = |arm: &str, seed: Option<u64>| AliasClass::Arm {
        arm: arm.into(),
        seed,
    };
    let gov = ["prod"];
    for (alias, class) in [
        ("champion", AliasClass::Champion),
        ("arm.x", arm("x", None)),
        ("arm.x.s3", arm("x", Some(3))),
        ("arm.conv-2.s0", arm("conv-2", Some(0))),
        ("arm.champion-0.s7", arm("champion-0", Some(7))),
        (
            "arm.x.s9223372036854775807",
            arm("x", Some(9_223_372_036_854_775_807)),
        ),
        ("candidate", AliasClass::Open),
        ("armx", AliasClass::Open),
        ("prod", AliasClass::Governed),
    ] {
        assert_eq!(mr::classify_alias(alias, &gov).unwrap(), class, "{alias}");
    }
    // `champion` stays reserved even when an operator governs it.
    assert_eq!(
        mr::classify_alias("champion", &["champion"]).unwrap(),
        AliasClass::Champion
    );
    for bad in [
        "arm.",
        "arm.a.b",
        "arm.x.s-1",
        "arm.x.sX",
        "arm.x.s18446744073709551616",
        "arm.x.s9223372036854775808",
        "arm.x.s07",
        "arm.x.s+7",
        "arm.x.s",
        "arm.X",
        "arm.x.s1.s2",
    ] {
        assert!(
            mr::classify_alias(bad, &gov).is_err(),
            "{bad} must be refused"
        );
    }
}

#[test]
fn the_model_verbs_refuse_reserved_aliases_and_leave_open_ones_alone() {
    let (_dir, _path, mut conn) = registry();
    let (a, b) = (h('a'), h('b'));
    mr::register(&conn, &a, MODEL, T, None, 1).unwrap();
    mr::register(&conn, &b, MODEL, T, None, 1).unwrap();
    for alias in ["champion", "arm.x", "arm.x.s0", "arm.bad.alias"] {
        let errors = [
            mr::promote(&mut conn, &a, T, MODEL, alias, 2).unwrap_err(),
            mr::promote_governed(
                &mut conn,
                &a,
                T,
                MODEL,
                alias,
                &[alias],
                Some(&GateVerdict::Pass),
                2,
            )
            .unwrap_err(),
            mr::rollback(&mut conn, T, MODEL, alias, 2).unwrap_err(),
        ];
        for error in errors {
            assert!(
                error.to_string().contains("`blut exp promote|rollback`"),
                "{alias}: {error}"
            );
        }
        assert_eq!(pointer(&conn, alias), None, "{alias} did not move");
    }
    // @candidate is unaffected.
    mr::promote(&mut conn, &a, T, MODEL, "candidate", 3).unwrap();
    mr::promote(&mut conn, &b, T, MODEL, "candidate", 4).unwrap();
    assert_eq!(
        mr::rollback(&mut conn, T, MODEL, "candidate", 5).unwrap(),
        a
    );
    // A plain move records no actor, reason or evidence.
    let trail = mr::history_records(&conn, T, MODEL, "candidate").unwrap();
    assert_eq!(trail.len(), 3);
    assert!(
        trail
            .iter()
            .all(|r| r.actor.is_none() && r.reason.is_none() && r.evidence.is_none())
    );
    assert_eq!(
        trail.iter().map(|r| r.kind.as_str()).collect::<Vec<_>>(),
        ["promote", "promote", "rollback"]
    );
}

// ── 2. names, origins and arm aliases ───────────────────────────────

#[test]
fn a_model_name_and_an_experiment_claim_each_other_one_to_one() {
    let (_dir, _path, conn) = registry();
    mr::claim_name(&conn, T, MODEL, EXP, 1).unwrap();
    mr::claim_name(&conn, T, MODEL, EXP, 2).unwrap(); // idempotent
    assert_eq!(
        mr::name_owner(&conn, T, MODEL).unwrap().as_deref(),
        Some(EXP)
    );
    assert_eq!(
        mr::claimed_name(&conn, T, EXP).unwrap().as_deref(),
        Some(MODEL)
    );
    let other_exp = mr::claim_name(&conn, T, MODEL, "other-exp", 3).unwrap_err();
    assert!(other_exp.to_string().contains(EXP), "{other_exp}");
    let other_name = mr::claim_name(&conn, T, "letters", EXP, 4).unwrap_err();
    assert!(other_name.to_string().contains(MODEL), "{other_name}");
    // Another tenant has its own names.
    mr::claim_name(&conn, "research/dev", MODEL, "other-exp", 5).unwrap();
    assert!(mr::claim_name(&conn, T, "bad name", "e2", 6).is_err());
    assert!(mr::claim_name(&conn, T, "ok", "bad.exp", 6).is_err());
    assert_eq!(rows(&conn, "model_experiments"), 2);
}

#[test]
fn register_arm_model_points_seed_aliases_and_the_arm_alias_only_at_seed_zero() {
    let (_dir, _path, mut conn) = claimed();
    let (s1, s0) = (h('1'), h('0'));
    // Seed 1 (the second declared seed) finishes first.
    let first = mr::register_arm_model(&mut conn, &origin(&s1, "job-1", "x", 11, 1), 2).unwrap();
    assert_eq!(first.seed_alias, "arm.x.s11");
    assert_eq!(first.arm_alias, None);
    assert_eq!(pointer(&conn, "arm.x.s11"), Some(s1.clone()));
    assert_eq!(
        pointer(&conn, "arm.x"),
        None,
        "arm.x waits for seed index 0"
    );

    let zero = mr::register_arm_model(&mut conn, &origin(&s0, "job-0", "x", 10, 0), 3).unwrap();
    assert_eq!(zero.arm_alias.as_deref(), Some("arm.x"));
    assert_eq!(pointer(&conn, "arm.x.s10"), Some(s0.clone()));
    assert_eq!(pointer(&conn, "arm.x"), Some(s0.clone()));

    // Again: nothing new.
    let before = rows(&conn, "model_pointer_history");
    let again = mr::register_arm_model(&mut conn, &origin(&s0, "job-0", "x", 10, 0), 4).unwrap();
    assert_eq!(again, zero);
    assert_eq!(rows(&conn, "model_pointer_history"), before);
    assert_eq!(rows(&conn, "model_origins"), 2);

    // The moves carry evidence: unverified, and the job.
    let trail = mr::history_records(&conn, T, MODEL, "arm.x").unwrap();
    assert_eq!(trail.len(), 1);
    assert_eq!(
        trail[0].evidence,
        Some(serde_json::json!({"status": "unverified", "job_id": "job-0"}))
    );
    let found = mr::origins(&conn, &s0).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(
        (found[0].experiment.as_deref(), found[0].arm.as_deref()),
        (Some(EXP), Some("x"))
    );
    assert_eq!((found[0].seed, found[0].seed_index), (Some(10), Some(0)));
    assert_eq!(found[0].registered_at, 3);

    // A hash registered under another name is refused, as `register` refuses it.
    let foreign = h('f');
    mr::register(&conn, &foreign, "letters", T, None, 5).unwrap();
    assert!(mr::register_arm_model(&mut conn, &origin(&foreign, "job-f", "x", 12, 2), 6).is_err());
    // So is an origin without a trial, and an experiment that owns no name.
    let bare = ModelOrigin::new(h('e'), T, MODEL, "job-e");
    assert!(mr::register_arm_model(&mut conn, &bare, 7).is_err());
    let unowned = ModelOrigin::new(h('e'), T, "letters", "job-e").with_trial(EXP, "x", 1, 0);
    assert!(mr::register_arm_model(&mut conn, &unowned, 7).is_err());
    assert!(mr::get_model(&conn, &h('e')).unwrap().is_none());
}

#[test]
fn a_failure_inside_register_arm_model_leaves_nothing_behind() {
    let (_dir, path, mut conn) = claimed();
    // Fail the last write of the transaction: the move of `arm.x`.
    Connection::open(&path)
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER fail_arm BEFORE INSERT ON model_pointer_history \
             WHEN NEW.alias = 'arm.x' BEGIN SELECT RAISE(ABORT, 'injected'); END;",
        )
        .unwrap();
    let s0 = h('0');
    let error = mr::register_arm_model(&mut conn, &origin(&s0, "job-0", "x", 10, 0), 2)
        .unwrap_err()
        .to_string();
    assert!(error.contains("injected"), "{error}");
    assert!(mr::get_model(&conn, &s0).unwrap().is_none());
    assert!(mr::origins(&conn, &s0).unwrap().is_empty());
    assert_eq!(pointer(&conn, "arm.x.s10"), None);
    assert_eq!(rows(&conn, "model_pointer_history"), 0);
    assert_eq!(rows(&conn, "model_pointers"), 0);
}

#[test]
fn record_origin_is_idempotent_per_job_and_refuses_another_identity() {
    let (_dir, _path, conn) = claimed();
    let a = h('a');
    let o = origin(&a, "job-a", "x", 1, 0);
    assert!(mr::record_origin(&conn, &o, 1).is_err(), "unregistered");
    mr::register(&conn, &a, MODEL, T, None, 1).unwrap();
    mr::record_origin(&conn, &o, 2).unwrap();
    mr::record_origin(&conn, &o.clone().with_location(Some("/x".into())), 3).unwrap();
    assert_eq!(mr::origins(&conn, &a).unwrap()[0].registered_at, 2);
    let other_arm = origin(&a, "job-a", "y", 1, 0);
    assert!(mr::record_origin(&conn, &other_arm, 4).is_err());
    // A retrain that gives the same hash is a second origin.
    mr::record_origin(&conn, &origin(&a, "job-b", "x", 1, 0), 5).unwrap();
    assert_eq!(mr::origins(&conn, &a).unwrap().len(), 2);
}

// ── 3. the champion gate ────────────────────────────────────────────

#[test]
fn the_champion_gate_table() {
    use PromotionPolicy::{Approve, Auto};
    let pinned = pins("suite-1").with_policy_hash("policy-1");
    let auto = Decider::Auto {
        policy_hash: "policy-2".into(),
    };
    let overridden = Decider::Override {
        actor: "ana".into(),
        reason: "I know".into(),
    };
    let reject = Decision::Reject { reasons: vec![] };
    let unsure = Decision::Indeterminate {
        needs: Needs::new(),
    };
    let not_comparable = Decision::NotComparable { reasons: vec![] };
    let pass = |ev: &ChampionEvidence, policy, pinned: Option<&ChampionPins>| {
        mr::champion_gate(ev, policy, pinned) == GateVerdict::Pass
    };
    let ev = |decider: Decider, decision: Decision| won("y", "suite-1", decider, decision);

    // Auto only under auto, approval only under approve.
    assert!(pass(
        &ev(auto.clone(), Decision::Promote),
        Auto,
        Some(&pinned)
    ));
    assert!(!pass(
        &ev(auto.clone(), Decision::Promote),
        Approve,
        Some(&pinned)
    ));
    assert!(pass(
        &ev(approved(), Decision::Promote),
        Approve,
        Some(&pinned)
    ));
    assert!(!pass(
        &ev(approved(), Decision::Promote),
        Auto,
        Some(&pinned)
    ));
    // Only an override promotes against a reject or an indeterminate verdict.
    for decision in [reject.clone(), unsure.clone()] {
        assert!(!pass(
            &ev(auto.clone(), decision.clone()),
            Auto,
            Some(&pinned)
        ));
        assert!(!pass(
            &ev(approved(), decision.clone()),
            Approve,
            Some(&pinned)
        ));
        for policy in [Auto, Approve] {
            assert!(pass(
                &ev(overridden.clone(), decision.clone()),
                policy,
                Some(&pinned)
            ));
        }
    }
    assert!(pass(
        &ev(overridden.clone(), Decision::Promote),
        Auto,
        Some(&pinned)
    ));
    // Nothing promotes on a not-comparable verdict, an override neither.
    for decider in [auto.clone(), approved(), overridden.clone()] {
        for policy in [Auto, Approve] {
            assert!(!pass(
                &ev(decider.clone(), not_comparable.clone()),
                policy,
                Some(&pinned)
            ));
        }
    }
    assert!(!pass(
        &ev(overridden.clone(), Decision::Reported),
        Approve,
        Some(&pinned)
    ));
    // The suite must be the pinned one; the policy hash is only recorded.
    let other_suite = won("y", "suite-2", approved(), Decision::Promote);
    let GateVerdict::Fail(why) = mr::champion_gate(&other_suite, Approve, Some(&pinned)) else {
        panic!("a suite mismatch must fail");
    };
    assert!(why.contains("suite-2") && why.contains("suite-1"), "{why}");
    let mut other_policy = ev(approved(), Decision::Promote);
    other_policy.pins.policy_hash = "policy-9".into();
    assert!(pass(&other_policy, Approve, Some(&pinned)));
    // A verdict needs a pinned champion, its arm and its id.
    assert!(!pass(&ev(approved(), Decision::Promote), Approve, None));
    let no_verdict = ChampionEvidence::new(EXP, pins("suite-1"), approved());
    assert!(!pass(&no_verdict, Approve, Some(&pinned)));
    // Bootstrap: only the first champion, with a reason.
    let boot = ChampionEvidence::new(EXP, pins("suite-1"), person());
    assert!(pass(&boot, Approve, None));
    assert!(pass(&boot, Auto, None));
    assert!(!pass(&boot, Approve, Some(&pinned)));
    let silent = Decider::Bootstrap {
        actor: "ana".into(),
        reason: " ".into(),
    };
    assert!(!pass(
        &ChampionEvidence::new(EXP, pins("s"), silent),
        Approve,
        None
    ));
    // Repin: a reason, on any suite.
    let repin = |reason: &str| {
        ChampionEvidence::new(
            EXP,
            pins("suite-2"),
            Decider::Repin {
                actor: "ana".into(),
                reason: reason.into(),
            },
        )
    };
    assert!(pass(&repin("new suite"), Approve, Some(&pinned)));
    assert!(!pass(&repin(""), Approve, Some(&pinned)));
    // A rollback is not a promotion.
    let back = ChampionEvidence::new(
        EXP,
        pins("suite-1"),
        Decider::Rollback {
            actor: "ana".into(),
            reason: "oops".into(),
        },
    );
    assert!(!pass(&back, Approve, Some(&pinned)));
}

// ── 4. champion moves ───────────────────────────────────────────────

#[test]
fn promote_champion_refuses_what_it_must_and_keeps_the_evidence() {
    let (_dir, _path, mut conn) = claimed();
    let (a, b) = (h('a'), h('b'));
    bootstrap(&mut conn, &a, "base", "suite-1");
    let first = mr::current_champion(&conn, T, MODEL).unwrap().unwrap();
    assert_eq!(first.model_hash, a);
    assert!(!first.external);
    assert_eq!(first.actor.as_deref(), Some("ana"));
    // A bootstrap is for the first champion only.
    mr::register_arm_model(&mut conn, &origin(&b, "job-b", "y", 0, 0), 4).unwrap();
    let again = ChampionEvidence::new(EXP, pins("suite-1"), person());
    let expected = now_expected(&conn);
    let refused = |result: Result<mr::ChampionMove, ChampionMoveError>| match result {
        Err(ChampionMoveError::Refused(why)) => why,
        other => panic!("expected a refusal, got {other:?}"),
    };
    fn promote_b(
        conn: &mut Connection,
        ev: &ChampionEvidence,
        expected: &ChampionExpectation,
        governed: &[&str],
        gate: Option<&GateVerdict>,
    ) -> Result<mr::ChampionMove, ChampionMoveError> {
        mr::promote_champion(
            conn,
            &h('b'),
            T,
            MODEL,
            ev,
            PromotionPolicy::Approve,
            expected,
            governed,
            gate,
            6,
        )
    }
    refused(promote_b(&mut conn, &again, &expected, &[], None));

    // A hash without an origin in the verdict's arm.
    let wrong_arm = won("z", "suite-1", approved(), Decision::Promote);
    let why = refused(promote_b(&mut conn, &wrong_arm, &expected, &[], None));
    assert!(why.contains("no origin"), "{why}");
    // Another suite than the pinned one.
    let other_suite = won("y", "suite-2", approved(), Decision::Promote);
    let why = refused(promote_b(&mut conn, &other_suite, &expected, &[], None));
    assert!(why.contains("suite"), "{why}");
    // A stale expectation.
    let ev = won("y", "suite-1", approved(), Decision::Promote);
    let stale = ChampionExpectation::new(Some(h('c')), None);
    match promote_b(&mut conn, &ev, &stale, &[], None) {
        Err(ChampionMoveError::StaleVerdict { expected, found }) => {
            assert_eq!(expected, stale);
            assert_eq!(found, now_expected(&conn));
        }
        other => panic!("expected a stale verdict, got {other:?}"),
    }
    // A governed champion needs the operator's gate.
    let governed = ["prod", "champion"];
    refused(promote_b(&mut conn, &ev, &expected, &governed, None));
    let failed = GateVerdict::Fail("PCCP says no".into());
    let why = refused(promote_b(
        &mut conn,
        &ev,
        &expected,
        &governed,
        Some(&failed),
    ));
    assert!(why.contains("PCCP says no"), "{why}");
    // The name must belong to the evidence's experiment.
    let mut foreign = ev.clone();
    foreign.experiment = "other-exp".into();
    refused(promote_b(&mut conn, &foreign, &expected, &[], None));
    assert_eq!(pointer(&conn, "champion"), Some(a.clone()), "nothing moved");

    let moved = promote_b(
        &mut conn,
        &ev,
        &expected,
        &governed,
        Some(&GateVerdict::Pass),
    )
    .unwrap();
    assert_eq!(
        (moved.from.as_deref(), moved.to.as_str()),
        (Some(a.as_str()), b.as_str())
    );
    let now = mr::current_champion(&conn, T, MODEL).unwrap().unwrap();
    assert_eq!(now.model_hash, b);
    assert_eq!(now.generation, moved.seq);
    assert_eq!(now.pins.as_ref(), Some(&ev.pins));
    let last = mr::history_records(&conn, T, MODEL, "champion")
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(last.seq, moved.seq);
    assert_eq!(
        (last.actor.as_deref(), last.reason.as_deref()),
        (Some("ana"), Some("it wins"))
    );
    let stored: ChampionEvidence = serde_json::from_value(last.evidence.unwrap()).unwrap();
    assert_eq!(stored, ev);
}

#[test]
fn of_two_promotions_against_one_expectation_exactly_one_wins() {
    let (_dir, path, mut conn) = claimed();
    bootstrap(&mut conn, &h('a'), "base", "suite-1");
    for (hash, arm) in [(h('b'), "y"), (h('c'), "z")] {
        mr::register_arm_model(
            &mut conn,
            &origin(&hash, &format!("job-{arm}"), arm, 0, 0),
            4,
        )
        .unwrap();
    }
    let expected = now_expected(&conn);
    drop(conn);
    let barrier = std::sync::Barrier::new(2);
    let outcomes: Vec<_> = std::thread::scope(|scope| {
        let contend = |hash: String, arm: &'static str| {
            let (path, barrier, expected) = (&path, &barrier, &expected);
            scope.spawn(move || {
                let mut conn = mr::open_at(path).unwrap();
                barrier.wait();
                mr::promote_champion(
                    &mut conn,
                    &hash,
                    T,
                    MODEL,
                    &won(arm, "suite-1", approved(), Decision::Promote),
                    PromotionPolicy::Approve,
                    expected,
                    &[],
                    None,
                    9,
                )
            })
        };
        let threads = [contend(h('b'), "y"), contend(h('c'), "z")];
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let wins = outcomes.iter().filter(|o| o.is_ok()).count();
    assert_eq!(wins, 1, "{outcomes:?}");
    assert!(
        outcomes
            .iter()
            .any(|o| matches!(o, Err(ChampionMoveError::StaleVerdict { .. }))),
        "{outcomes:?}"
    );
}

#[test]
fn rollback_walks_the_champion_back_with_the_restored_pins() {
    let (_dir, _path, mut conn) = claimed();
    let (a, b, c) = (h('a'), h('b'), h('c'));
    let rollback =
        |conn: &mut Connection| mr::rollback_champion(conn, T, MODEL, "ana", "it regressed", 20);
    // Nothing to roll back yet.
    assert!(matches!(
        rollback(&mut conn),
        Err(ChampionMoveError::Refused(_))
    ));
    bootstrap(&mut conn, &a, "base", "suite-1");
    let why = match rollback(&mut conn) {
        Err(ChampionMoveError::Refused(why)) => why,
        other => panic!("{other:?}"),
    };
    assert!(why.contains("first champion"), "{why}");
    let a_pins = mr::current_champion(&conn, T, MODEL).unwrap().unwrap().pins;
    promote(&mut conn, &b, "y", "suite-1");
    promote(&mut conn, &c, "z", "suite-1");
    // A repin of C (same hash, new suite) is not a step.
    let repin = ChampionEvidence::new(
        EXP,
        pins("suite-2").with_arm(Some("z".to_string())),
        Decider::Repin {
            actor: "ana".into(),
            reason: "new suite".into(),
        },
    )
    .with_arm(Some("z".to_string()));
    let expected = now_expected(&conn);
    mr::promote_champion(
        &mut conn,
        &c,
        T,
        MODEL,
        &repin,
        PromotionPolicy::Approve,
        &expected,
        &[],
        None,
        10,
    )
    .unwrap();
    // A repin of a checkpoint that is not the champion is refused.
    let expected = now_expected(&conn);
    assert!(
        mr::promote_champion(
            &mut conn,
            &b,
            T,
            MODEL,
            &repin.clone().with_arm(Some("y".to_string())),
            PromotionPolicy::Approve,
            &expected,
            &[],
            None,
            11,
        )
        .is_err()
    );

    let first = rollback(&mut conn).unwrap();
    assert_eq!(
        (first.from.as_deref(), first.to.as_str()),
        (Some(c.as_str()), b.as_str())
    );
    let second = rollback(&mut conn).unwrap();
    assert_eq!(second.to, a);
    let state = mr::current_champion(&conn, T, MODEL).unwrap().unwrap();
    assert_eq!(state.model_hash, a);
    assert_eq!(state.pins, a_pins, "A's pins come back with A");
    assert!(!state.external);
    assert_eq!(state.actor.as_deref(), Some("ana"));
    assert!(matches!(
        rollback(&mut conn),
        Err(ChampionMoveError::Refused(_))
    ));
    let last = mr::history_records(&conn, T, MODEL, "champion")
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(
        (last.kind.as_str(), last.reason.as_deref()),
        ("rollback", Some("it regressed"))
    );
}

#[test]
fn a_rollback_restores_the_newest_pins_of_a_repinned_step() {
    let (_dir, _path, mut conn) = claimed();
    let (a, b) = (h('a'), h('b'));
    bootstrap(&mut conn, &a, "base", "suite-1");
    // Repin A onto suite-2, then promote B on suite-2 and roll it back.
    let repin = ChampionEvidence::new(
        EXP,
        pins("suite-2"),
        Decider::Repin {
            actor: "ana".into(),
            reason: "new suite".into(),
        },
    )
    .with_arm(Some("base".to_string()));
    let expected = now_expected(&conn);
    mr::promote_champion(
        &mut conn,
        &a,
        T,
        MODEL,
        &repin,
        PromotionPolicy::Approve,
        &expected,
        &[],
        None,
        4,
    )
    .unwrap();
    promote(&mut conn, &b, "y", "suite-2");
    mr::rollback_champion(&mut conn, T, MODEL, "ana", "back", 9).unwrap();
    let state = mr::current_champion(&conn, T, MODEL).unwrap().unwrap();
    assert_eq!(state.model_hash, a);
    assert_eq!(
        state.pins.map(|p| p.suite_hash).as_deref(),
        Some("suite-2"),
        "the repinned pins, not the bootstrap's"
    );
}

#[test]
fn champion_stack_hashes_hold_every_stack_entry_and_no_arm_alias() {
    let (_dir, _path, mut conn) = claimed();
    let (a, b, c) = (h('a'), h('b'), h('c'));
    bootstrap(&mut conn, &a, "base", "suite-1");
    promote(&mut conn, &b, "y", "suite-1");
    promote(&mut conn, &c, "z", "suite-1");
    mr::rollback_champion(&mut conn, T, MODEL, "ana", "back", 9).unwrap();
    // Seeds of arms that never became champion.
    mr::register_arm_model(&mut conn, &origin(&h('d'), "job-d", "w", 0, 0), 9).unwrap();
    mr::register_arm_model(&mut conn, &origin(&h('e'), "job-e", "y", 1, 1), 9).unwrap();
    let held = mr::champion_stack_hashes(&conn).unwrap();
    // C was rolled back: no rollback can restore it.
    assert_eq!(held.into_iter().collect::<Vec<_>>(), [a, b]);
}

#[test]
fn a_champion_moved_outside_blut_exp_reads_as_external() {
    let (_dir, path, mut conn) = claimed();
    let a = h('a');
    bootstrap(&mut conn, &a, "base", "suite-1");
    // What a 0.3 binary's `blut model promote … @champion` writes.
    let b = h('b');
    mr::register(&conn, &b, MODEL, T, None, 5).unwrap();
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!(
            "UPDATE model_pointers SET model_hash = '{b}', updated_at = 6 \
               WHERE tenant = '{T}' AND name = '{MODEL}' AND alias = 'champion'; \
             INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at, kind) \
               VALUES ('{T}', '{MODEL}', 'champion', '{b}', 6, 'promote');"
        ))
        .unwrap();
    let state = mr::current_champion(&conn, T, MODEL).unwrap().unwrap();
    assert_eq!(state.model_hash, b);
    assert!(state.external);
    assert_eq!(state.pins, None);
    // A verdict against it cannot promote: rescore or roll back first.
    let c = h('c');
    mr::register_arm_model(&mut conn, &origin(&c, "job-c", "y", 0, 0), 7).unwrap();
    let expected = now_expected(&conn);
    assert!(matches!(
        mr::promote_champion(
            &mut conn,
            &c,
            T,
            MODEL,
            &won("y", "suite-1", approved(), Decision::Promote),
            PromotionPolicy::Approve,
            &expected,
            &[],
            None,
            8,
        ),
        Err(ChampionMoveError::Refused(_))
    ));
    // Rolling back restores A with its evidence.
    mr::rollback_champion(&mut conn, T, MODEL, "ana", "outside move", 9).unwrap();
    let state = mr::current_champion(&conn, T, MODEL).unwrap().unwrap();
    assert_eq!(
        (state.model_hash.as_str(), state.external),
        (a.as_str(), false)
    );
}

// ── 5. status ───────────────────────────────────────────────────────

fn scorecard(hash: &str, id: &str) -> ExpRecord {
    let subject = ScoredSubject::Trial {
        arm: "y".into(),
        trial_id: format!("{EXP}.y.s0"),
        seed: 0,
        seed_index: 0,
        run_uid: "job-y".into(),
        model_id: hash.into(),
        config_fingerprint: "fp".into(),
    };
    let card = Scorecard::new(
        EXP,
        T,
        subject,
        "suite-1",
        Default::default(),
        ScoreProvenance::new("eval-job", vec![]),
    );
    ScorecardRecorded::new(1, id, card).into()
}

fn verdict(card_id: &str, decision: Decision) -> ExpRecord {
    let v = ExpVerdict::new(EXP, T, "y", "fp", StatsLevel::Checkpoint, h('a'), decision)
        .with_challenger_scorecards(vec![card_id.to_string()]);
    VerdictRecorded::new(2, "verdict-y", v, VerdictAction::AwaitingApproval, "test").into()
}

#[test]
fn the_status_of_a_checkpoint_follows_its_arm_and_the_champion() {
    use blut::exp::aliases::{ModelStatus, model_status};
    use blut::exp::ledger::ExpLedger;
    let (dir, _path, mut conn) = claimed();
    let ledger = ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
    let status =
        |conn: &Connection, hash: &str| model_status(conn, &ledger.read().unwrap(), hash).unwrap();
    let (a, b) = (h('a'), h('b'));
    assert_eq!(
        status(&conn, &h('9')),
        ModelStatus::External,
        "unregistered"
    );
    mr::register(&conn, &h('8'), MODEL, T, None, 1).unwrap();
    assert_eq!(status(&conn, &h('8')), ModelStatus::External, "by hand");

    bootstrap(&mut conn, &a, "base", "suite-1");
    assert_eq!(status(&conn, &a), ModelStatus::Champion);
    mr::register_arm_model(&mut conn, &origin(&b, "job-y", "y", 0, 0), 4).unwrap();
    assert_eq!(status(&conn, &b), ModelStatus::Unverified);
    assert_eq!(status(&conn, &b).to_string(), "unverified");
    ledger.append(&scorecard(&b, "card-b")).unwrap();
    assert_eq!(status(&conn, &b), ModelStatus::Scored);
    ledger
        .append(&verdict("card-b", Decision::Promote))
        .unwrap();
    assert_eq!(status(&conn, &b), ModelStatus::Verdict(Decision::Promote));
    assert_eq!(status(&conn, &b).to_string(), "verdict:promote");
    assert!(status(&conn, &b).is_verified());
    assert!(!ModelStatus::Scored.is_verified());

    let expected = now_expected(&conn);
    mr::promote_champion(
        &mut conn,
        &b,
        T,
        MODEL,
        &won("y", "suite-1", approved(), Decision::Promote),
        PromotionPolicy::Approve,
        &expected,
        &[],
        None,
        5,
    )
    .unwrap();
    assert_eq!(status(&conn, &b), ModelStatus::Champion);
    assert_eq!(status(&conn, &a), ModelStatus::Archived);
}

// ── 6. resolution, under a pinned environment ───────────────────────

/// One test at a time: these read and write the process environment.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the lock and points every state directory into a temp dir,
/// restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("HOME", root.join("home").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("BLUT_EXP_DIR", root.join("exp-specs").into()),
            ("BLUT_CODE_DIR", root.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
        ];
        for sub in ["home", "jobs", "data", "work"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: ENV_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn registry(&self) -> Connection {
        mr::open_at(&self.root().join("registry.db")).unwrap()
    }

    fn ledger(&self) -> blut::exp::ledger::ExpLedger {
        blut::exp::ledger::ExpLedger::at(self.root().join("data").join("exp-ledger.jsonl"))
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: the lock is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn resolve(
    conn: &Connection,
    raw: serde_json::Value,
) -> blut::error::Result<(serde_json::Value, blut::registry_args::ResolvedHandles)> {
    let dir = tempfile::tempdir().unwrap();
    let datasets = blut::datasets_db::open_at(&dir.path().join("datasets.db")).unwrap();
    let lineage = blut::lineage_db::LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
    blut::registry_args::resolve_with_reported(
        raw,
        &blut::tenant::Tenant::parse(T).unwrap(),
        blut::config::launcher::LaunchTarget::Local,
        &datasets,
        conn,
        &lineage,
    )
}

#[test]
fn model_path_resolves_to_the_checkpoint_on_this_host_and_fails_closed_otherwise() {
    let sb = Sandbox::new();
    let mut conn = sb.registry();
    mr::claim_name(&conn, T, MODEL, EXP, 1).unwrap();
    let here = blut::host_identity::hostname();
    let ckpt = sb.root().join("work").join("ckpt");
    std::fs::create_dir_all(&ckpt).unwrap();
    let located = |hash: &str, job: &str, arm: &str, location: &Path, host: &str| {
        origin(hash, job, arm, 0, 0)
            .with_location(Some(location.to_str().unwrap().to_string()))
            .with_host(Some(host.to_string()))
    };
    mr::register_arm_model(&mut conn, &located(&h('a'), "job-a", "x", &ckpt, &here), 2).unwrap();
    let (args, handles) = resolve(
        &conn,
        serde_json::json!({"path": "model-path://digits@arm.x", "hash": "model://digits@arm.x"}),
    )
    .unwrap();
    assert_eq!(args["path"], serde_json::json!(ckpt.to_str().unwrap()));
    assert_eq!(args["hash"], serde_json::json!(h('a')));
    assert_eq!(handles.models.len(), 1, "one alias, one checkpoint");
    let model = &handles.models[0];
    assert_eq!(
        (model.alias.as_str(), model.hash.as_str()),
        ("arm.x", h('a').as_str())
    );
    assert_eq!(model.status.as_deref(), Some("unverified"));

    // Gone from this host, or never on it: refused, naming the host.
    let gone = sb.root().join("work").join("gone");
    mr::register_arm_model(&mut conn, &located(&h('b'), "job-b", "y", &gone, &here), 3).unwrap();
    let error = resolve(&conn, serde_json::json!("model-path://digits@arm.y"))
        .unwrap_err()
        .to_string();
    assert!(error.contains(&here) && error.contains("gone"), "{error}");
    mr::register_arm_model(
        &mut conn,
        &located(&h('c'), "job-c", "z", &ckpt, "gpu-box-7"),
        4,
    )
    .unwrap();
    let error = resolve(&conn, serde_json::json!("model-path://digits@arm.z"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("gpu-box-7"), "{error}");
    // A checkpoint registered by hash has no location.
    mr::register(&conn, &h('d'), MODEL, T, None, 5).unwrap();
    mr::promote(&mut conn, &h('d'), T, MODEL, "candidate", 5).unwrap();
    let error = resolve(&conn, serde_json::json!("model-path://digits@candidate"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("no recorded location"), "{error}");
    // An open alias records no status.
    let (_, handles) = resolve(&conn, serde_json::json!("model://digits@candidate")).unwrap();
    assert_eq!(handles.models[0].status, None);
}

#[test]
fn an_unverified_arm_checkpoint_is_refused_when_the_experiment_says_so() {
    let sb = Sandbox::new();
    let mut conn = sb.registry();
    mr::claim_name(&conn, T, MODEL, EXP, 1).unwrap();
    mr::register_arm_model(&mut conn, &origin(&h('b'), "job-y", "y", 0, 0), 2).unwrap();
    let handle = serde_json::json!({"model": "model://digits@arm.y"});
    // No declaration: the default policy allows it.
    resolve(&conn, handle.clone()).unwrap();

    let spec_dir = sb.root().join("spec");
    std::fs::create_dir_all(&spec_dir).unwrap();
    let declare = |allow: bool| {
        std::fs::write(
            spec_dir.join("experiment.toml"),
            format!("name = \"{EXP}\"\n[use_policy]\nallow_unverified = {allow}\n"),
        )
        .unwrap();
    };
    let declared =
        ExperimentDeclared::new(T, EXP, 1, "recipe", MODEL, "train", MetricSet::new(vec![]))
            .with_spec_dir(spec_dir.to_str().unwrap().to_string());
    sb.ledger().append(&declared.into()).unwrap();
    declare(true);
    resolve(&conn, handle.clone()).unwrap();
    declare(false);
    let error = resolve(&conn, handle.clone()).unwrap_err().to_string();
    assert!(error.contains("allow_unverified"), "{error}");
    // A scorecard is not a verdict.
    sb.ledger().append(&scorecard(&h('b'), "card-b")).unwrap();
    assert!(resolve(&conn, handle.clone()).is_err());
    // An unreadable policy fails closed.
    std::fs::remove_file(spec_dir.join("experiment.toml")).unwrap();
    assert!(resolve(&conn, handle.clone()).is_err());
    declare(false);
    // A verdict makes it usable.
    sb.ledger()
        .append(&verdict("card-b", Decision::Reject { reasons: vec![] }))
        .unwrap();
    let (_, handles) = resolve(&conn, handle).unwrap();
    assert_eq!(handles.models[0].status.as_deref(), Some("verdict:reject"));
}

#[test]
fn a_recipe_marker_written_before_models_still_loads() {
    use blut::registry_args::ResolvedHandles;
    for old in [serde_json::json!({}), serde_json::json!({"datasets": []})] {
        let handles: ResolvedHandles = serde_json::from_value(old).unwrap();
        assert!(handles.models.is_empty() && handles.is_empty());
    }
    // And an empty list is left out again.
    assert_eq!(
        serde_json::to_value(ResolvedHandles::default()).unwrap(),
        serde_json::json!({})
    );
}

// ── 7. on_train_end ─────────────────────────────────────────────────

/// A finished train job of seed `seed` of `arm` whose node 2 (`train`) made
/// `content`. Returns the job dir and the model hash.
fn train_job(
    jobs: &Path,
    job: &str,
    arm: &str,
    seed: u64,
    index: u32,
    content: &[u8],
) -> (PathBuf, String) {
    use blut::framework::{ArtifactContentId, ArtifactMetadata, ContentHash};
    let dir = jobs.join(job);
    let stage = dir.join("stages").join("2-train");
    std::fs::create_dir_all(&stage).unwrap();
    std::fs::create_dir_all(dir.join("stages").join(".tmp-2-train-0a1b")).unwrap();
    std::fs::create_dir_all(dir.join("stages").join("12-eval")).unwrap();
    let id = ArtifactContentId::from_digest(ContentHash::of_bytes(content));
    ArtifactMetadata::new("test.checkpoint", 1, id)
        .write_to(&stage.join("output.metadata.json"))
        .unwrap();
    let marker = TrialMarker::new(
        EXP,
        T,
        arm,
        seed,
        index,
        TrialRole::Train,
        TrialPurpose::Challenger,
    )
    .with_model_node(Some(2u32))
    .with_config_fingerprint("fp-1".to_string());
    blut::exp::marker::write_trial_marker(&dir, &marker).unwrap();
    (dir, id.to_hex())
}

#[test]
fn on_train_end_registers_the_declared_model_node() {
    use blut::exp::aliases::on_train_end_in;
    let (dir, _path, mut conn) = claimed();
    let jobs = dir.path().join("jobs");
    let (job, hash) = train_job(&jobs, "job-1", "x", 10, 0, b"weights");
    let reg = on_train_end_in(&mut conn, &job, 5).unwrap().unwrap();
    assert_eq!(reg.model_hash, hash);
    assert_eq!(reg.arm_alias.as_deref(), Some("arm.x"));
    assert_eq!(pointer(&conn, "arm.x.s10"), Some(hash.clone()));
    let found = mr::origins(&conn, &hash).unwrap();
    assert_eq!(found.len(), 1);
    let o = &found[0];
    assert_eq!(o.job_id, "job-1");
    assert_eq!(o.node_idx, Some(2));
    assert_eq!(o.artifact_kind.as_deref(), Some("test.checkpoint"));
    assert_eq!(o.config_fingerprint.as_deref(), Some("fp-1"));
    assert_eq!(o.host, Some(blut::host_identity::hostname()));
    let stage = job.join("stages").join("2-train");
    assert_eq!(o.location.as_deref(), stage.to_str());

    // A cache hit restored its output inside the stage directory.
    let (job, hash) = train_job(&jobs, "job-2", "x", 11, 1, b"other weights");
    let restored = job
        .join("stages")
        .join("2-train")
        .join(".artifact-import")
        .join(&hash);
    std::fs::create_dir_all(&restored).unwrap();
    on_train_end_in(&mut conn, &job, 6).unwrap();
    assert_eq!(
        mr::origins(&conn, &hash).unwrap()[0].location.as_deref(),
        restored.to_str()
    );

    // No model node: an error, never a guess.
    let (job, _) = train_job(&jobs, "job-3", "x", 12, 2, b"third");
    let marker = blut::exp::marker::read_trial_marker(&job)
        .unwrap()
        .unwrap()
        .with_model_node(None);
    blut::exp::marker::write_trial_marker(&job, &marker).unwrap();
    let error = on_train_end_in(&mut conn, &job, 7).unwrap_err().to_string();
    assert!(error.contains("model_node"), "{error}");
    // An eval job, or a job of no trial, registers nothing.
    let mut eval = marker.clone().with_model_node(Some(2u32));
    eval.role = TrialRole::Eval;
    blut::exp::marker::write_trial_marker(&job, &eval).unwrap();
    assert_eq!(on_train_end_in(&mut conn, &job, 8).unwrap(), None);
    let plain = jobs.join("job-4");
    std::fs::create_dir_all(&plain).unwrap();
    assert_eq!(on_train_end_in(&mut conn, &plain, 9).unwrap(), None);
}

// ── 8. `plan resume` after an arm alias moved ───────────────────────

/// Unix only: a recipe run reaches the cache and config directories through
/// the XDG variables, which Windows does not read.
#[cfg(unix)]
mod resume {
    use super::*;
    use async_trait::async_trait;
    use blut::backends::TrainingBackend;
    use blut::framework::artifact::{Artifact, ContentHash};
    use blut::framework::code_identity::BuildIdentity;
    use blut::framework::compat::Compatible;
    use blut::framework::cookbook::{Cookbook, Registry};
    use blut::framework::plan::{CompiledPlan, Plan};
    use blut::framework::resource::Resource;
    use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
    use blut::framework::{RecipeError, StageError};
    use blut::recipes::recipe::{RecipeCategory, RecipeDef};
    use serde::{Deserialize, Serialize};

    struct AliasBackend;
    impl TrainingBackend for AliasBackend {
        const ID: &'static str = "alias-test";
        const DESCRIPTION: &'static str = "alias resume test";
    }

    #[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
    struct UseArgs {
        /// The checkpoint hash a `model://` handle resolved to.
        model: String,
        /// Fails while `<dir>/fail` exists.
        dir: String,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Used(String);

    impl Artifact for Used {
        const KIND: &'static str = "alias-test.used";
        const SCHEMA: u32 = 1;
        const INLINE: bool = true;

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(self.0.as_bytes())
        }

        fn primary_path(&self) -> &Path {
            Path::new("")
        }

        fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
            Ok(self.content_hash())
        }
    }

    struct UseModel;

    #[async_trait]
    impl Stage for UseModel {
        const NAME: &'static str = "alias_use_model";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = Used;
        type Args = UseArgs;

        async fn run(&self, _: &StageContext, _: (), args: &UseArgs) -> Result<Used, StageError> {
            if Path::new(&args.dir).join("fail").exists() {
                return Err(StageError::BadInput("told to fail".into()));
            }
            Ok(Used(args.model.clone()))
        }
    }
    impl Compatible<AliasBackend> for UseModel {}

    fn compile(raw: serde_json::Value) -> Result<CompiledPlan, RecipeError> {
        let args: UseArgs =
            serde_json::from_value(raw.clone()).map_err(|e| RecipeError::InvalidArgs {
                field: None,
                message: e.to_string(),
            })?;
        Ok(Plan::<(), AliasBackend>::new("alias_use", raw)
            .start(UseModel, args)
            .finish()
            .into_compiled())
    }

    static USE: RecipeDef = RecipeDef {
        name: "alias_use",
        description: "reads a model hash",
        backend_id: "alias-test",
        category: RecipeCategory::User,
        input_kinds: &[],
        output_kind: "alias-test.used",
        schedule: None,
        args_schema_fn: || blut::recipes::recipe::schema_of::<UseArgs>(),
        compile_fn: compile,
    };

    struct AliasCookbook;
    impl Cookbook for AliasCookbook {
        fn name(&self) -> &'static str {
            "alias-test"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            static R: &[&RecipeDef] = &[&USE];
            R
        }
        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            static S: &[(&str, ErasedStageCtor)] =
                &[("alias_use_model", || std::sync::Arc::new(UseModel))];
            S
        }
        fn identity(&self) -> Option<BuildIdentity> {
            Some(BuildIdentity::new("alias-test-cookbook", "1.0.0"))
        }
    }

    async fn blut(args: &[&str]) -> anyhow::Result<()> {
        let mut reg = Registry::new();
        reg.register(Box::new(AliasCookbook));
        let argv: Vec<String> = std::iter::once("blut")
            .chain(args.iter().copied())
            .map(String::from)
            .collect();
        blut::cli::run_from(reg, argv).await
    }

    #[tokio::test]
    async fn plan_resume_refuses_once_the_arm_alias_moved() {
        let sb = Sandbox::new();
        let work = sb.root().join("work");
        let mut conn = sb.registry();
        mr::claim_name(&conn, T, MODEL, EXP, 1).unwrap();
        mr::register_arm_model(&mut conn, &origin(&h('a'), "job-a", "x", 0, 0), 2).unwrap();
        std::fs::write(work.join("fail"), "").unwrap();
        let args = serde_json::json!({
            "model": "model://digits@arm.x",
            "dir": work.to_str().unwrap(),
        })
        .to_string();
        assert!(
            blut(&["recipe", "run", "alias_use", "--args", &args])
                .await
                .is_err(),
            "the first run fails"
        );
        let jobs: Vec<String> = std::fs::read_dir(sb.root().join("jobs"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        let job = &jobs[0];
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(sb.root().join("jobs").join(job).join("recipe.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["args"]["model"], serde_json::json!(h('a')));
        assert_eq!(
            marker["resolved_handles"]["models"][0]["hash"],
            serde_json::json!(h('a'))
        );
        assert_eq!(
            marker["resolved_handles"]["models"][0]["status"],
            serde_json::json!("unverified")
        );

        // Seed 0 of arm x is trained again, to another checkpoint.
        mr::register_arm_model(&mut conn, &origin(&h('b'), "job-b", "x", 0, 0), 3).unwrap();
        std::fs::remove_file(work.join("fail")).unwrap();
        let error = blut(&["plan", "resume", job]).await.unwrap_err();
        assert!(
            format!("{error:#}").contains("registry arg revalidation refused"),
            "{error:#}"
        );
    }
}
