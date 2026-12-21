// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The champion alias: its gate, state and compare-and-swap moves.

use super::*;

// ── the champion ───────────────────────────────────────────────────────────

/// Why `@champion` moves: what is stored on its trail row (D2), and what
/// [`champion_gate`] judges.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionEvidence {
    /// The experiment that owns the model name.
    pub experiment: String,
    /// The arm the checkpoint came from. `None` only for a bootstrap or repin
    /// of a checkpoint set by bare hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// Its seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The verdict behind the move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict_id: Option<String>,
    /// That verdict's decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<Decision>,
    /// What the new champion was scored with.
    pub pins: ChampionPins,
    /// Who or what decided.
    pub decided_by: Decider,
}

impl ChampionEvidence {
    /// `decided_by` made the checkpoint scored with `pins` the champion of
    /// `experiment`.
    pub fn new(experiment: impl Into<String>, pins: ChampionPins, decided_by: Decider) -> Self {
        Self {
            experiment: experiment.into(),
            arm: None,
            seed: None,
            verdict_id: None,
            decision: None,
            pins,
            decided_by,
        }
    }

    /// The same evidence for seed `seed` of `arm`, judged by verdict
    /// `verdict_id` with `decision`.
    pub fn with_verdict(
        mut self,
        arm: impl Into<String>,
        seed: u64,
        verdict_id: impl Into<String>,
        decision: Decision,
    ) -> Self {
        self.arm = Some(arm.into());
        self.seed = Some(seed);
        self.verdict_id = Some(verdict_id.into());
        self.decision = Some(decision);
        self
    }
}

with_fields!(ChampionEvidence {
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
    with_verdict_id(verdict_id: Option<String>),
    with_decision(decision: Option<Decision>),
});

/// Decide whether evidence `ev` may make its checkpoint the champion under
/// `policy`, given the current champion's `pinned` pins. Pure.
///
/// | Decider | Passes when |
/// |---|---|
/// | `Auto` | `policy` is `Auto`, the decision is `Promote`, and the suite is the pinned one |
/// | `Approved` | `policy` is `Approve`, the decision is `Promote`, and the suite is the pinned one |
/// | `Override` | the decision is `Promote`, `Reject` or `Indeterminate` (never `NotComparable`), and the suite is the pinned one |
/// | `Bootstrap` | there is no pinned champion, and a reason is given |
/// | `Repin` | a reason is given ([`promote_champion`] checks the checkpoint is the champion) |
/// | `Rollback`, or a later variant | never: a rollback is [`rollback_champion`] |
///
/// A verdict's evidence also names its arm and verdict id. `policy_hash` is
/// recorded and never compared: scorecards carry no policy.
pub fn champion_gate(
    ev: &ChampionEvidence,
    policy: PromotionPolicy,
    pinned: Option<&ChampionPins>,
) -> GateVerdict {
    let fail = |why: &str| GateVerdict::Fail(why.to_string());
    let needs_reason = |reason: &str, what: &str| {
        if reason.trim().is_empty() {
            fail(&format!("a {what} needs a reason"))
        } else {
            GateVerdict::Pass
        }
    };
    let override_ok = match &ev.decided_by {
        Decider::Bootstrap { reason, .. } => {
            if pinned.is_some() {
                return fail("there is a champion already; a bootstrap sets the first one");
            }
            return needs_reason(reason.as_str(), "bootstrap");
        }
        Decider::Repin { reason, .. } => return needs_reason(reason.as_str(), "repin"),
        Decider::Auto { .. } => {
            if policy != PromotionPolicy::Auto {
                return fail("the policy is `approve`: a person promotes (`blut exp promote`)");
            }
            false
        }
        Decider::Approved { .. } => {
            if policy != PromotionPolicy::Approve {
                return fail("the policy is `auto`: an approval is not how this champion moves");
            }
            false
        }
        Decider::Override { .. } => true,
        Decider::Rollback { .. } => {
            return fail("a rollback is not a promotion; it walks the champion's trail back");
        }
        _ => return fail("this decider is not known to this binary"),
    };
    if ev.arm.is_none() || ev.verdict_id.is_none() {
        return fail("a promotion needs the verdict and the arm it judged");
    }
    match &ev.decision {
        Some(Decision::Promote) => {}
        Some(Decision::Reject { .. } | Decision::Indeterminate { .. }) if override_ok => {}
        Some(Decision::Reject { .. } | Decision::Indeterminate { .. }) => {
            return fail("the verdict is not promote; only an override promotes against it");
        }
        Some(Decision::NotComparable { .. }) => {
            return fail("the verdict is not comparable: nothing can promote on it");
        }
        Some(_) => return fail("the verdict draws no conclusion that promotes"),
        None => return fail("a promotion needs a verdict"),
    }
    let Some(pinned) = pinned else {
        return fail(
            "the champion has no pins (set outside `blut exp`): rescore or roll it back first",
        );
    };
    if ev.pins.suite_hash != pinned.suite_hash {
        return fail(&format!(
            "the verdict's suite {} is not the champion's pinned suite {}",
            ev.pins.suite_hash, pinned.suite_hash
        ));
    }
    GateVerdict::Pass
}

/// What the champion was when a verdict or a person looked at it. A move
/// proceeds only if it is still that ([`promote_champion`]).
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionExpectation {
    /// The champion's checkpoint. `None`: there was no champion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_hash: Option<String>,
    /// [`crate::exp::ids::pins_digest`] of its pins. `None`: it had none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pins_digest: Option<String>,
}

impl ChampionExpectation {
    /// The champion was `current_hash` with pins of digest `pins_digest`.
    pub fn new(current_hash: Option<String>, pins_digest: Option<String>) -> Self {
        Self {
            current_hash,
            pins_digest,
        }
    }

    /// What `state` says the champion is now.
    pub fn of(state: Option<&ChampionState>) -> Self {
        Self {
            current_hash: state.map(|s| s.model_hash.clone()),
            pins_digest: state
                .and_then(|s| s.pins.as_ref())
                .map(crate::exp::ids::pins_digest),
        }
    }
}

/// A champion move that was committed.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionMove {
    /// The champion before. `None` for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// The champion now.
    pub to: String,
    /// The trail row that records it: `ChampionChanged.registry_seq`.
    pub seq: i64,
}

impl ChampionMove {
    /// The champion moved from `from` to `to` in row `seq`.
    pub fn new(from: Option<String>, to: impl Into<String>, seq: i64) -> Self {
        Self {
            from,
            to: to.into(),
            seq,
        }
    }
}

/// Why a champion move did not happen.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ChampionMoveError {
    /// The champion moved since the caller looked: recompute the verdict
    /// against the champion now.
    #[error(
        "stale verdict — the champion is {} now, not {}; recompute the verdict",
        shown(.found),
        shown(.expected)
    )]
    StaleVerdict {
        /// What the caller saw.
        expected: ChampionExpectation,
        /// What the champion is.
        found: ChampionExpectation,
    },
    /// A rule refused the move; the message says which.
    #[error("champion move refused — {0}")]
    Refused(String),
    /// The registry could not be read or written.
    #[error(transparent)]
    Store(#[from] TrainError),
}

/// The champion an expectation names, for a message.
fn shown(expectation: &ChampionExpectation) -> &str {
    expectation.current_hash.as_deref().unwrap_or("unset")
}

/// `@champion` now.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionState {
    /// The checkpoint.
    pub model_hash: String,
    /// What it was scored with. `None` when it is external.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pins: Option<ChampionPins>,
    /// The trail row that made it champion: it grows with every move.
    pub generation: i64,
    /// Since when, in Unix seconds.
    pub since: i64,
    /// Who moved it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    /// The last move has no evidence: an older binary or a plain promote moved
    /// it (D2). Rescore it or roll it back before submitting.
    pub external: bool,
}

impl ChampionState {
    /// Checkpoint `model_hash` has been champion since `since`, by row
    /// `generation`.
    pub fn new(model_hash: impl Into<String>, generation: i64, since: i64) -> Self {
        Self {
            model_hash: model_hash.into(),
            pins: None,
            generation,
            since,
            actor: None,
            external: true,
        }
    }
}

with_fields!(ChampionState {
    with_pins(pins: Option<ChampionPins>),
    with_actor(actor: Option<String>),
    with_external(external: bool),
});

/// The champion of model `name` of `tenant`, from its pointer and the last
/// row of its trail. `None` when there is none. Evidence that does not parse
/// is an error, never a champion without pins.
pub fn current_champion(
    conn: &Connection,
    tenant: &str,
    name: &str,
) -> Result<Option<ChampionState>> {
    let pointer = conn.query_row(
        "SELECT model_hash, updated_at FROM model_pointers \
         WHERE tenant = ?1 AND name = ?2 AND alias = ?3",
        params![tenant, name, CHAMPION_ALIAS],
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
    );
    let (hash, updated_at) = match pointer {
        Ok(p) => p,
        Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
        Err(e) => return Err(TrainError::other(format!("read champion pointer: {e}"))),
    };
    let last = raw_moves(conn, tenant, name, CHAMPION_ALIAS)?.pop();
    let Some(last) = last.filter(|row| row.model_hash == hash) else {
        // A pointer that its trail does not explain: treat it as moved outside.
        return Ok(Some(ChampionState::new(hash, 0, updated_at)));
    };
    let mut state = ChampionState::new(hash, last.seq, last.moved_at).with_actor(last.actor);
    if let Some(text) = last.evidence {
        let ev = parse_champion_evidence(&text, last.seq)?;
        state = state.with_pins(Some(ev.pins)).with_external(false);
    }
    Ok(Some(state))
}

fn parse_champion_evidence(text: &str, seq: i64) -> Result<ChampionEvidence> {
    serde_json::from_str(text).map_err(|e| {
        TrainError::other(format!(
            "champion trail row {seq} has evidence this binary cannot read: {e}"
        ))
    })
}

/// The actor and reason a decider names, for the trail row's columns.
fn decider_note(decider: &Decider) -> (Option<String>, Option<String>) {
    match decider {
        Decider::Approved { actor, reason }
        | Decider::Override { actor, reason }
        | Decider::Bootstrap { actor, reason }
        | Decider::Repin { actor, reason }
        | Decider::Rollback { actor, reason } => (Some(actor.clone()), Some(reason.clone())),
        _ => (None, None),
    }
}

/// Make `model_hash` the champion of model `name` of `tenant`, in one
/// IMMEDIATE transaction. In order:
///
/// 1. the model is registered under this tenant and name, and the name
///    belongs to `ev.experiment` ([`claim_name`]);
/// 2. when the evidence names an arm, the hash has an origin in that arm of
///    the experiment, so it is the checkpoint the verdict judged;
/// 3. the champion is still what `expectation` says, else
///    [`ChampionMoveError::StaleVerdict`];
/// 4. [`champion_gate`] passes against the current pins; a bootstrap needs
///    no champion at all, and a repin keeps the checkpoint;
/// 5. when `champion` is in `governed` (`$BLUT_MODEL_GOVERNED_ALIASES`, see
///    `exp::actor::governed_aliases`), `operator_gate` is a pass;
/// 6. the pointer moves, and the trail row stores the decider's actor and
///    reason and the whole evidence.
///
/// The staleness check comes before the gate, so a champion that moved is
/// reported as stale rather than as a suite mismatch with the new one.
#[allow(clippy::too_many_arguments)]
pub fn promote_champion(
    conn: &mut Connection,
    model_hash: &str,
    tenant: &str,
    name: &str,
    ev: &ChampionEvidence,
    policy: PromotionPolicy,
    expectation: &ChampionExpectation,
    governed: &[&str],
    operator_gate: Option<&GateVerdict>,
    now_unix: i64,
) -> std::result::Result<ChampionMove, ChampionMoveError> {
    let refuse = ChampionMoveError::Refused;
    check_tenant(tenant).map_err(|e| refuse(e.to_string()))?;
    if !is_model_hash(model_hash) {
        return Err(refuse(format!(
            "'{model_hash}' is not a lowercase 64-char sha256"
        )));
    }
    if let Some(seed) = ev.seed
        && !is_valid_seed(seed)
    {
        return Err(refuse(format!("seed {seed} is above i64::MAX")));
    }
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("champion txn: {e}")))?;
    match get_model(&tx, model_hash)? {
        Some(m) if m.tenant == tenant && m.name == name => {}
        Some(m) => {
            return Err(refuse(format!(
                "checkpoint {model_hash} is model '{}' of tenant '{}', not '{name}' of '{tenant}'",
                m.name, m.tenant
            )));
        }
        None => return Err(refuse(format!("no model {model_hash}: register it first"))),
    }
    match name_owner(&tx, tenant, name)? {
        Some(owner) if owner == ev.experiment => {}
        Some(owner) => {
            return Err(refuse(format!(
                "model name '{name}' belongs to experiment '{owner}', not '{}'",
                ev.experiment
            )));
        }
        None => {
            return Err(refuse(format!(
                "experiment '{}' has not claimed model name '{name}'",
                ev.experiment
            )));
        }
    }
    if let Some(arm) = &ev.arm
        && !has_arm_origin(&tx, model_hash, &ev.experiment, arm)?
    {
        return Err(refuse(format!(
            "{model_hash} has no origin in arm '{arm}' of experiment '{}': it is not the \
             checkpoint the verdict judged",
            ev.experiment
        )));
    }
    let current = current_champion(&tx, tenant, name)?;
    let found = ChampionExpectation::of(current.as_ref());
    if found != *expectation {
        return Err(ChampionMoveError::StaleVerdict {
            expected: expectation.clone(),
            found,
        });
    }
    let pinned = current.as_ref().and_then(|c| c.pins.as_ref());
    if let GateVerdict::Fail(why) = champion_gate(ev, policy, pinned) {
        return Err(refuse(why));
    }
    match &ev.decided_by {
        Decider::Bootstrap { .. } if current.is_some() => {
            return Err(refuse(
                "there is a champion already; a bootstrap sets the first one".into(),
            ));
        }
        Decider::Repin { .. }
            if current.as_ref().map(|c| c.model_hash.as_str()) != Some(model_hash) =>
        {
            return Err(refuse(format!(
                "a repin scores the champion again; {model_hash} is not the champion"
            )));
        }
        _ => {}
    }
    if is_governed(CHAMPION_ALIAS, governed) {
        match operator_gate {
            Some(GateVerdict::Pass) => {}
            Some(GateVerdict::Fail(why)) => {
                return Err(refuse(format!("the operator's gate did not pass: {why}")));
            }
            Some(GateVerdict::NotConfigured) | None => {
                return Err(refuse(
                    "`champion` is governed: its move needs a passing gate \
                     (--gate-cmd / $BLUT_MODEL_GATE_CMD)"
                        .into(),
                ));
            }
        }
    }
    let evidence = serde_json::to_string(ev)
        .map_err(|e| TrainError::other(format!("encode champion evidence: {e}")))?;
    let (actor, reason) = decider_note(&ev.decided_by);
    let seq = append_move(
        &tx,
        &PointerKey::new(tenant, name, CHAMPION_ALIAS),
        model_hash,
        now_unix,
        MoveKind::Promote,
        &MoveNote {
            actor,
            reason,
            evidence: Some(evidence),
        },
    )?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("champion commit: {e}")))?;
    Ok(ChampionMove::new(
        current.map(|c| c.model_hash),
        model_hash,
        seq,
    ))
}

/// Roll `@champion` of model `name` of `tenant` back one step, in one
/// IMMEDIATE transaction. The trail replays as an undo stack, as [`rollback`]
/// replays it; a re-promotion of the same checkpoint (a repin) is not a step,
/// but its pins are the ones that step holds. The rollback row copies the
/// evidence of the row that restored checkpoint last had, and records `actor`
/// and `reason`. Refused when there is no champion or it is at its first
/// promotion.
pub fn rollback_champion(
    conn: &mut Connection,
    tenant: &str,
    name: &str,
    actor: &str,
    reason: &str,
    now_unix: i64,
) -> std::result::Result<ChampionMove, ChampionMoveError> {
    let refuse = ChampionMoveError::Refused;
    check_tenant(tenant).map_err(|e| refuse(e.to_string()))?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("champion rollback txn: {e}")))?;
    let rows = raw_moves(&tx, tenant, name, CHAMPION_ALIAS)?;
    let stack = crate::registry_db::replay_promotion_stack_tagged(rows.iter().map(|row| {
        (
            row.model_hash.clone(),
            MoveKind::from_column(&row.kind),
            row.seq,
        )
    }));
    let ((prev, prev_seq), current) = match stack.as_slice() {
        [] => {
            return Err(refuse(format!(
                "'model://{name}@{CHAMPION_ALIAS}' has no champion for tenant '{tenant}'"
            )));
        }
        [(only, _)] => {
            return Err(refuse(format!(
                "'model://{name}@{CHAMPION_ALIAS}' is at its first champion ({only}); there is \
                 nothing earlier to roll back to"
            )));
        }
        [.., prev, (current, _)] => (prev.clone(), current.clone()),
    };
    if resolve_pointer(&tx, tenant, name, CHAMPION_ALIAS)?.as_deref() != Some(current.as_str()) {
        return Err(refuse(format!(
            "'model://{name}@{CHAMPION_ALIAS}' does not point where its trail ends ({current})"
        )));
    }
    match get_model(&tx, &prev)? {
        Some(m) if m.tenant == tenant && m.name == name => {}
        _ => {
            return Err(refuse(format!(
                "prior champion {prev} is not a '{tenant}'/'{name}' model"
            )));
        }
    }
    let evidence = rows
        .iter()
        .find(|row| row.seq == prev_seq)
        .and_then(|row| row.evidence.clone());
    let seq = append_move(
        &tx,
        &PointerKey::new(tenant, name, CHAMPION_ALIAS),
        &prev,
        now_unix,
        MoveKind::Rollback,
        &MoveNote {
            actor: Some(actor.to_string()),
            reason: Some(reason.to_string()),
            evidence,
        },
    )?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("champion rollback commit: {e}")))?;
    Ok(ChampionMove::new(Some(current), prev, seq))
}

/// Every checkpoint on a champion's promotion stack, of every model: each
/// current champion and every target a rollback could restore. Arm aliases
/// are not included; the cache keeps their checkpoints by other rules.
pub fn champion_stack_hashes(conn: &Connection) -> Result<BTreeSet<String>> {
    let kind = if crate::registry_db::has_column(conn, "model_pointer_history", "kind")? {
        "kind"
    } else {
        "'promote'"
    };
    let mut stmt = conn
        .prepare(&format!(
            "SELECT tenant, name, model_hash, {kind} FROM model_pointer_history \
             WHERE alias = ?1 ORDER BY tenant, name, seq"
        ))
        .map_err(|e| TrainError::other(format!("champion trails prepare: {e}")))?;
    let rows = stmt
        .query_map(params![CHAMPION_ALIAS], |row| {
            Ok((
                (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
                (row.get::<_, String>(2)?, row.get::<_, String>(3)?),
            ))
        })
        .map_err(|e| TrainError::other(format!("champion trails query: {e}")))?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("champion trails collect: {e}")))?;
    let mut trails: BTreeMap<(String, String), Vec<(String, MoveKind)>> = BTreeMap::new();
    for (key, (hash, kind)) in rows {
        trails
            .entry(key)
            .or_default()
            .push((hash, MoveKind::from_column(&kind)));
    }
    let mut hashes: BTreeSet<String> = trails
        .into_values()
        .flat_map(crate::registry_db::replay_promotion_stack)
        .collect();
    // A champion pointer without a trail (hand-edited) is still a champion.
    for pointer in list_pointers(conn, None, None)? {
        if pointer.alias == CHAMPION_ALIAS {
            hashes.insert(pointer.model_hash);
        }
    }
    Ok(hashes)
}
