// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the model registry.

use super::*;

const HASH_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HASH_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn db() -> Connection {
    // A private in-memory DB per test — no shared file, no env.
    let c = Connection::open_in_memory().unwrap();
    c.execute_batch(CREATE_SCHEMA).unwrap();
    c
}

/// Promote onto a GOVERNED alias with a passing verdict — the test-side
/// shorthand for the vetted path (`promote` itself refuses governed aliases).
fn promote_pass(
    c: &mut Connection,
    hash: &str,
    tenant: &str,
    name: &str,
    alias: &str,
    t: i64,
) -> Result<()> {
    promote_governed(
        c,
        hash,
        tenant,
        name,
        alias,
        DEFAULT_GOVERNED_ALIASES,
        Some(&GateVerdict::Pass),
        t,
    )
}

#[test]
fn register_validates_hash_and_name() {
    let c = db();
    assert!(register(&c, "nothex", "enc", SHARED_TENANT, None, 1).is_err());
    assert!(register(&c, HASH_A, "bad name", SHARED_TENANT, None, 1).is_err());
    assert!(register(&c, HASH_A, "enc-v1", SHARED_TENANT, None, 1).is_ok());
}

#[test]
fn register_is_idempotent_but_refuses_collisions() {
    let c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    // Same hash+tenant+name → idempotent.
    assert!(register(&c, HASH_A, "enc", SHARED_TENANT, None, 2).is_ok());
    // Same hash, different NAME → refused (a hash is one model identity).
    assert!(register(&c, HASH_A, "dec", SHARED_TENANT, None, 3).is_err());
    // Same hash, different TENANT → refused (ADR 0061 boundary).
    assert!(register(&c, HASH_A, "enc", RESTRICTED_TENANT, None, 4).is_err());
}

#[test]
fn garbled_tenant_is_refused() {
    // ADR 0096 tenant grammar: a stray/garbled tenant must never create a
    // namespace or a garbled audit row.
    let mut c = db();
    assert!(register(&c, HASH_A, "enc", "with space", None, 1).is_err());
    assert!(register(&c, HASH_A, "enc", "../evil", None, 1).is_err());
    // A well-formed project/domain tenant is accepted.
    assert!(register(&c, HASH_A, "enc", "research/prod", None, 1).is_ok());
    assert!(promote(&mut c, HASH_A, "bad tenant", "enc", "staging", 2).is_err());
}

#[test]
fn promote_resolve_rollback_roundtrip() {
    let mut c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    register(&c, HASH_B, "enc", SHARED_TENANT, None, 2).unwrap();
    // Promote A→@prod, then B→@prod.
    promote_pass(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).unwrap();
    promote_pass(&mut c, HASH_B, SHARED_TENANT, "enc", "prod", 20).unwrap();
    assert_eq!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .as_deref(),
        Some(HASH_B)
    );
    // Rollback pops @prod back to A.
    let rolled = rollback(&mut c, SHARED_TENANT, "enc", "prod", 30).unwrap();
    assert_eq!(rolled, HASH_A);
    assert_eq!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .as_deref(),
        Some(HASH_A)
    );
    // History is the full audit trail, oldest first: A, B, A.
    let h: Vec<String> = history(&c, SHARED_TENANT, "enc", "prod")
        .unwrap()
        .into_iter()
        .map(|e| e.model_hash)
        .collect();
    assert_eq!(h, vec![HASH_A, HASH_B, HASH_A]);
}

#[test]
fn aliases_are_independent() {
    let mut c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    register(&c, HASH_B, "enc", SHARED_TENANT, None, 2).unwrap();
    promote(&mut c, HASH_A, SHARED_TENANT, "enc", "staging", 10).unwrap();
    promote_pass(&mut c, HASH_B, SHARED_TENANT, "enc", "prod", 11).unwrap();
    assert_eq!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "staging")
            .unwrap()
            .as_deref(),
        Some(HASH_A)
    );
    assert_eq!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .as_deref(),
        Some(HASH_B)
    );
}

#[test]
fn promote_refuses_cross_tenant_and_wrong_name() {
    let mut c = db();
    register(&c, HASH_A, "enc", RESTRICTED_TENANT, None, 1).unwrap();
    // A restricted checkpoint can't be promoted onto a shared-tenant pointer.
    assert!(promote_pass(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).is_err());
    // Nor onto a pointer whose name doesn't match the registered model.
    assert!(promote_pass(&mut c, HASH_A, RESTRICTED_TENANT, "other", "prod", 11).is_err());
    // The matching promote succeeds.
    assert!(promote_pass(&mut c, HASH_A, RESTRICTED_TENANT, "enc", "prod", 12).is_ok());
}

/// `model rollback` walks the promotion history like an undo stack, as
/// `plan rollback` does. It used to read the two most recent trail
/// entries, so repeated rollbacks toggled between the last two targets.
#[test]
fn rollback_walks_the_promotion_history() {
    const HASH_C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const HASH_D: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
    let mut c = db();
    for (i, h) in [HASH_A, HASH_B, HASH_C, HASH_D].iter().enumerate() {
        register(&c, h, "enc", SHARED_TENANT, None, i as i64).unwrap();
    }
    let t = SHARED_TENANT;
    let at = |c: &Connection| resolve_pointer(c, t, "enc", "staging").unwrap();

    // Nothing to roll back: no target, then a single promotion.
    let err = rollback(&mut c, t, "enc", "staging", 10)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no target"), "{err}");
    promote(&mut c, HASH_A, t, "enc", "staging", 11).unwrap();
    let err = rollback(&mut c, t, "enc", "staging", 12)
        .unwrap_err()
        .to_string();
    assert!(err.contains("nothing earlier"), "{err}");
    assert_eq!(
        at(&c).as_deref(),
        Some(HASH_A),
        "a refused rollback moves nothing"
    );

    // A, B, C then two rollbacks: C → B → A, then refused.
    promote(&mut c, HASH_B, t, "enc", "staging", 13).unwrap();
    promote(&mut c, HASH_C, t, "enc", "staging", 14).unwrap();
    assert_eq!(rollback(&mut c, t, "enc", "staging", 15).unwrap(), HASH_B);
    assert_eq!(rollback(&mut c, t, "enc", "staging", 16).unwrap(), HASH_A);
    assert_eq!(at(&c).as_deref(), Some(HASH_A));
    assert!(rollback(&mut c, t, "enc", "staging", 17).is_err());

    // A promotion after a rollback continues from there: [A, D]; rolling
    // back returns to A, and B/C are not reachable by rollback any more.
    promote(&mut c, HASH_D, t, "enc", "staging", 18).unwrap();
    assert_eq!(rollback(&mut c, t, "enc", "staging", 19).unwrap(), HASH_A);
    assert!(rollback(&mut c, t, "enc", "staging", 20).is_err());

    // Re-promoting the current target is recorded but is not a new step.
    promote(&mut c, HASH_B, t, "enc", "staging", 21).unwrap();
    promote(&mut c, HASH_B, t, "enc", "staging", 22).unwrap();
    assert_eq!(rollback(&mut c, t, "enc", "staging", 23).unwrap(), HASH_A);

    // Every move stays in the audit trail with its kind: 6 promotions and 4
    // rollbacks (refused rollbacks record nothing).
    let kinds: Vec<&str> = history_moves(&c, t, "enc", "staging")
        .unwrap()
        .into_iter()
        .map(|(_, k)| k.as_str())
        .collect();
    assert_eq!(
        kinds,
        [
            "promote", "promote", "promote", "rollback", "rollback", "promote", "rollback",
            "promote", "promote", "rollback"
        ]
    );
    assert_eq!(history(&c, t, "enc", "staging").unwrap().len(), 10);
}

/// A registry created before model moves recorded their kind gains the
/// column on open; its old rows count as promotions, and a rollback walks
/// them as such.
#[test]
fn an_old_registry_gains_the_move_kind_on_open() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("registry.db");
    {
        let old = Connection::open(&path).unwrap();
        old.execute_batch(&format!(
            "CREATE TABLE models (model_hash TEXT PRIMARY KEY, name TEXT NOT NULL,
                    tenant TEXT NOT NULL, source TEXT, created_at INTEGER NOT NULL);
                 CREATE TABLE model_pointers (tenant TEXT NOT NULL, name TEXT NOT NULL,
                    alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    updated_at INTEGER NOT NULL, PRIMARY KEY (tenant, name, alias));
                 CREATE TABLE model_pointer_history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,
                    name TEXT NOT NULL, alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    moved_at INTEGER NOT NULL);
                 INSERT INTO models VALUES ('{HASH_A}', 'enc', 'default', NULL, 1),
                    ('{HASH_B}', 'enc', 'default', NULL, 2);
                 INSERT INTO model_pointers VALUES ('default', 'enc', 'staging', '{HASH_B}', 4);
                 INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at)
                    VALUES ('default', 'enc', 'staging', '{HASH_A}', 3),
                           ('default', 'enc', 'staging', '{HASH_B}', 4);"
        ))
        .unwrap();
    }
    let mut c = open_at(&path).unwrap();
    let kinds: Vec<_> = history_moves(&c, "default", "enc", "staging")
        .unwrap()
        .into_iter()
        .map(|(_, k)| k)
        .collect();
    assert_eq!(
        kinds,
        [
            crate::registry_db::MoveKind::Promote,
            crate::registry_db::MoveKind::Promote
        ]
    );
    assert_eq!(
        rollback(&mut c, "default", "enc", "staging", 5).unwrap(),
        HASH_A
    );
    assert!(rollback(&mut c, "default", "enc", "staging", 6).is_err());
    // Reopening is idempotent.
    drop(c);
    open_at(&path).unwrap();
}

#[test]
fn rollback_without_prior_is_refused() {
    let mut c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    promote_pass(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).unwrap();
    // Only ONE entry in the trail → no prior to roll back to.
    assert!(rollback(&mut c, SHARED_TENANT, "enc", "prod", 20).is_err());
}

/// AUDIT REGRESSION (2026-07): governance is a LIBRARY invariant, not a CLI
/// courtesy. The bare `promote()` used to skip the governed-alias check —
/// any cookbook binary calling the crate directly could point `@prod` at an
/// unvetted hash. Now `promote()` itself refuses a governed alias.
#[test]
fn bare_promote_refuses_governed_alias_at_the_library_boundary() {
    let mut c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    let err = promote(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).unwrap_err();
    assert!(
        err.to_string().contains("governed"),
        "bare promote to @prod must cite governance: {err}"
    );
    assert!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .is_none(),
        "the refused promote must not create the pointer"
    );
    // Ungoverned aliases are unaffected.
    promote(&mut c, HASH_A, SHARED_TENANT, "enc", "staging", 11).unwrap();
}

#[test]
fn governed_alias_requires_passing_gate() {
    let mut c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    let gov = DEFAULT_GOVERNED_ALIASES; // ["prod"]

    // Governed alias + no verdict → refused fail-closed (can't promote @prod
    // without a gate).
    assert!(promote_governed(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", gov, None, 10).is_err());
    assert!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .is_none(),
        "a refused governed promote must not create the pointer"
    );
    // Governed alias + NotConfigured → refused.
    assert!(
        promote_governed(
            &mut c,
            HASH_A,
            SHARED_TENANT,
            "enc",
            "prod",
            gov,
            Some(&GateVerdict::NotConfigured),
            11
        )
        .is_err()
    );
    // Governed alias + Fail → refused, error carries the reason.
    let err = promote_governed(
        &mut c,
        HASH_A,
        SHARED_TENANT,
        "enc",
        "prod",
        gov,
        Some(&GateVerdict::Fail("PRD 0.31 < floor 0.42".into())),
        12,
    )
    .unwrap_err();
    assert!(err.to_string().contains("PRD 0.31 < floor 0.42"));
    // Governed alias + Pass → promotes.
    promote_governed(
        &mut c,
        HASH_A,
        SHARED_TENANT,
        "enc",
        "prod",
        gov,
        Some(&GateVerdict::Pass),
        13,
    )
    .unwrap();
    assert_eq!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .as_deref(),
        Some(HASH_A)
    );
}

#[test]
fn ungoverned_alias_ignores_verdict() {
    // An ungoverned alias (`staging`) promotes regardless of the verdict —
    // byte-identical to plain `promote`, even with a Fail verdict passed in.
    let mut c = db();
    register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
    promote_governed(
        &mut c,
        HASH_A,
        SHARED_TENANT,
        "enc",
        "staging",
        DEFAULT_GOVERNED_ALIASES,
        Some(&GateVerdict::Fail("irrelevant".into())),
        10,
    )
    .unwrap();
    assert_eq!(
        resolve_pointer(&c, SHARED_TENANT, "enc", "staging")
            .unwrap()
            .as_deref(),
        Some(HASH_A)
    );
}

#[test]
fn gate_cmd_parse_and_run() {
    assert_eq!(GateCmd::parse("   "), None);
    let g = GateCmd::parse("python gate.py --candidate {hash}").unwrap();
    assert_eq!(g.program, "python");
    assert_eq!(g.args, vec!["gate.py", "--candidate", "{hash}"]);

    // `true` exits 0 ⇒ Pass; `false` exits 1 ⇒ Fail; a missing binary ⇒ Fail
    // (fail-closed: a gate that can't run never yields Pass).
    let pass = GateCmd {
        program: "true".into(),
        args: vec![],
    };
    assert_eq!(
        run_gate(&pass, HASH_A, "enc", "prod", "chg-1"),
        GateVerdict::Pass
    );
    let fail = GateCmd {
        program: "false".into(),
        args: vec![],
    };
    assert!(matches!(
        run_gate(&fail, HASH_A, "enc", "prod", "chg-1"),
        GateVerdict::Fail(_)
    ));
    let missing = GateCmd {
        program: "blut-no-such-gate-xyz".into(),
        args: vec![],
    };
    assert!(matches!(
        run_gate(&missing, HASH_A, "enc", "prod", "chg-1"),
        GateVerdict::Fail(_)
    ));
}

#[test]
fn parse_model_uri_grammar() {
    assert_eq!(
        parse_model_uri("model://enc-v1@prod"),
        Some(("enc-v1", "prod"))
    );
    assert_eq!(parse_model_uri("model://enc@v7"), Some(("enc", "v7")));
    assert_eq!(parse_model_uri("registry://plan@prod"), None); // wrong scheme
    assert_eq!(parse_model_uri("model://enc"), None); // no @alias
    assert_eq!(parse_model_uri("model://enc@"), None); // empty alias
    assert_eq!(parse_model_uri("model://a b@prod"), None); // unsafe name
    assert_eq!(parse_model_uri("model://enc@pr od"), None); // unsafe alias
}

#[test]
fn a_promote_waits_for_a_concurrent_writer_instead_of_failing() {
    // E2E regression: twelve concurrent `blut model promote` calls on one
    // alias — eleven failed with "promote txn: database is locked",
    // because the connection had no busy timeout.
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("registry.db");
    let mut holder = open_at(&path).unwrap();
    register(&holder, HASH_A, "enc", "default", None, 1).unwrap();
    let mut waiter = open_at(&path).unwrap();
    let tx = holder
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .unwrap();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let promoter = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        promote(&mut waiter, HASH_A, "default", "enc", "staging", 2)
    });
    started_rx.recv().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(300));
    tx.commit().unwrap();
    promoter
        .join()
        .unwrap()
        .expect("the second writer waits for the lock and then promotes");
    assert_eq!(
        resolve_pointer(&holder, "default", "enc", "staging")
            .unwrap()
            .as_deref(),
        Some(HASH_A)
    );
}

/// What 0.3's `blut model promote … @champion` did: the plain promote
/// path, with no actor, reason or evidence. The champion it leaves is
/// external, and the next champion move must start from it.
#[test]
fn a_champion_moved_by_the_plain_promote_path_is_external() {
    let mut c = db();
    register(&c, HASH_A, "enc", "default", None, 1).unwrap();
    promote_unchecked(&mut c, HASH_A, "default", "enc", CHAMPION_ALIAS, 2).unwrap();
    let state = current_champion(&c, "default", "enc").unwrap().unwrap();
    assert_eq!(state.model_hash, HASH_A);
    assert!(state.external);
    assert_eq!((state.pins, state.actor), (None, None));
    assert!(state.generation > 0);
    assert_eq!(
        ChampionExpectation::of(current_champion(&c, "default", "enc").unwrap().as_ref()),
        ChampionExpectation::new(Some(HASH_A.into()), None)
    );
    assert!(champion_stack_hashes(&c).unwrap().contains(HASH_A));
}

/// Evidence this binary cannot read fails closed: it is never taken for a
/// champion without pins.
#[test]
fn unreadable_champion_evidence_is_an_error() {
    let mut c = db();
    register(&c, HASH_A, "enc", "default", None, 1).unwrap();
    promote_unchecked(&mut c, HASH_A, "default", "enc", CHAMPION_ALIAS, 2).unwrap();
    c.execute(
        "UPDATE model_pointer_history SET evidence = '{\"pins\": 7}'",
        [],
    )
    .unwrap();
    assert!(current_champion(&c, "default", "enc").is_err());
    // The raw trail still reads, so `model history` can show it.
    let rows = history_records(&c, "default", "enc", CHAMPION_ALIAS).unwrap();
    assert_eq!(rows[0].evidence, Some(serde_json::json!({"pins": 7})));
}

/// A registry an older binary created, opened read-only: the new reads
/// see no origins, no claims and no notes, and change nothing.
#[test]
fn the_new_reads_work_on_an_old_registry_opened_read_only() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("registry.db");
    {
        let old = Connection::open(&path).unwrap();
        old.execute_batch(&format!(
            "CREATE TABLE models (model_hash TEXT PRIMARY KEY, name TEXT NOT NULL,
                    tenant TEXT NOT NULL, source TEXT, created_at INTEGER NOT NULL);
                 CREATE TABLE model_pointers (tenant TEXT NOT NULL, name TEXT NOT NULL,
                    alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    updated_at INTEGER NOT NULL, PRIMARY KEY (tenant, name, alias));
                 CREATE TABLE model_pointer_history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,
                    name TEXT NOT NULL, alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    moved_at INTEGER NOT NULL, kind TEXT NOT NULL DEFAULT 'promote');
                 INSERT INTO models VALUES ('{HASH_A}', 'enc', 'default', NULL, 1);
                 INSERT INTO model_pointers VALUES ('default', 'enc', 'champion', '{HASH_A}', 4);
                 INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at)
                    VALUES ('default', 'enc', 'champion', '{HASH_A}', 4);"
        ))
        .unwrap();
    }
    let before = std::fs::read(&path).unwrap();
    let c = open_read_only(&path).unwrap().unwrap();
    assert!(origins(&c, HASH_A).unwrap().is_empty());
    assert_eq!(name_owner(&c, "default", "enc").unwrap(), None);
    let rows = history_records(&c, "default", "enc", CHAMPION_ALIAS).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].evidence, None);
    let state = current_champion(&c, "default", "enc").unwrap().unwrap();
    assert!(state.external);
    assert_eq!(
        champion_stack_hashes(&c)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        [HASH_A]
    );
    assert_eq!(list_pointers(&c, Some("default"), None).unwrap().len(), 1);
    drop(c);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn parse_model_path_uri_grammar() {
    assert_eq!(
        parse_model_path_uri("model-path://enc@arm.x.s3"),
        Some(("enc", "arm.x.s3"))
    );
    assert_eq!(parse_model_path_uri("model://enc@prod"), None);
    assert_eq!(parse_model_path_uri("model-path://enc"), None);
    assert_eq!(parse_model_path_uri("model-path://enc@a@b"), None);
}
