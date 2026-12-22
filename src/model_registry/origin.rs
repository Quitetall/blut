// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Where a checkpoint came from, and registering an arm's model.

use super::*;

// ── where a checkpoint came from ───────────────────────────────────────────

/// Which job produced a checkpoint, and where it is. A hash may have several:
/// a deterministic retrain gives the same hash.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOrigin {
    /// The checkpoint.
    pub model_hash: String,
    /// Its tenant.
    pub tenant: String,
    /// Its model name.
    pub name: String,
    /// The job that produced it.
    pub job_id: String,
    /// The plan node whose output it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_idx: Option<u32>,
    /// The artifact kind of that output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<String>,
    /// The directory that holds the output, on `host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    /// The host `location` is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// The experiment the job belonged to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// The arm it trained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// The seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// That seed's place in the arm's list. `0` is the checkpoint `arm.<arm>`
    /// points at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_index: Option<u32>,
    /// The arm's config fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    /// When it was recorded, in Unix seconds. Set by [`record_origin`].
    #[serde(default)]
    pub registered_at: i64,
}

impl ModelOrigin {
    /// Job `job_id` produced checkpoint `model_hash` of model `name`.
    pub fn new(
        model_hash: impl Into<String>,
        tenant: impl Into<String>,
        name: impl Into<String>,
        job_id: impl Into<String>,
    ) -> Self {
        Self {
            model_hash: model_hash.into(),
            tenant: tenant.into(),
            name: name.into(),
            job_id: job_id.into(),
            node_idx: None,
            artifact_kind: None,
            location: None,
            host: None,
            experiment: None,
            arm: None,
            seed: None,
            seed_index: None,
            config_fingerprint: None,
            registered_at: 0,
        }
    }

    /// The same origin as seed `seed` (number `seed_index`) of `arm` in
    /// `experiment`.
    pub fn with_trial(
        mut self,
        experiment: impl Into<String>,
        arm: impl Into<String>,
        seed: u64,
        seed_index: u32,
    ) -> Self {
        self.experiment = Some(experiment.into());
        self.arm = Some(arm.into());
        self.seed = Some(seed);
        self.seed_index = Some(seed_index);
        self
    }
}

with_fields!(ModelOrigin {
    with_node_idx(node_idx: Option<u32>),
    with_artifact_kind(artifact_kind: Option<String>),
    with_location(location: Option<String>),
    with_host(host: Option<String>),
    with_experiment(experiment: Option<String>),
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
    with_seed_index(seed_index: Option<u32>),
    with_config_fingerprint(config_fingerprint: Option<String>),
});

/// Record where a registered checkpoint came from, at `now_unix`. Idempotent
/// for one `(model_hash, job_id)`: the first record stays, and a second one
/// that names another tenant, name, experiment, arm or seed is refused.
pub fn record_origin(conn: &Connection, origin: &ModelOrigin, now_unix: i64) -> Result<()> {
    check_origin(origin)?;
    let m = get_model(conn, &origin.model_hash)?.ok_or_else(|| {
        TrainError::other(format!(
            "origin refused — no model {}: register it first",
            origin.model_hash
        ))
    })?;
    if m.tenant != origin.tenant || m.name != origin.name {
        return Err(TrainError::other(format!(
            "origin refused — checkpoint {} is model '{}' of tenant '{}', not '{}' of '{}'",
            origin.model_hash, m.name, m.tenant, origin.name, origin.tenant
        )));
    }
    let seed = origin.seed.map(|s| s as i64); // ≤ i64::MAX, checked above
    let inserted = conn
        .execute(
            "INSERT OR IGNORE INTO model_origins (model_hash, tenant, name, job_id, node_idx, \
             artifact_kind, location, host, experiment, arm, seed, seed_index, \
             config_fingerprint, registered_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                origin.model_hash,
                origin.tenant,
                origin.name,
                origin.job_id,
                origin.node_idx,
                origin.artifact_kind,
                origin.location,
                origin.host,
                origin.experiment,
                origin.arm,
                seed,
                origin.seed_index,
                origin.config_fingerprint,
                now_unix
            ],
        )
        .map_err(|e| TrainError::other(format!("record model origin: {e}")))?;
    if inserted == 1 {
        return Ok(());
    }
    let held = origins(conn, &origin.model_hash)?
        .into_iter()
        .find(|o| o.job_id == origin.job_id)
        .ok_or_else(|| TrainError::other("record model origin: the row vanished"))?;
    let same = (
        &held.tenant,
        &held.name,
        &held.experiment,
        &held.arm,
        held.seed,
    ) == (
        &origin.tenant,
        &origin.name,
        &origin.experiment,
        &origin.arm,
        origin.seed,
    );
    if same {
        Ok(())
    } else {
        Err(TrainError::other(format!(
            "origin refused — job {} is recorded as another origin of {}",
            origin.job_id, origin.model_hash
        )))
    }
}

/// The grammar of an origin's fields.
fn check_origin(origin: &ModelOrigin) -> Result<()> {
    let refuse = |why: String| Err(TrainError::other(format!("origin refused — {why}")));
    check_tenant(&origin.tenant)?;
    if !is_model_hash(&origin.model_hash) {
        return refuse(format!(
            "'{}' is not a lowercase 64-char sha256",
            origin.model_hash
        ));
    }
    if !is_safe_ident(&origin.name) {
        return refuse(format!(
            "model name '{}' is not [A-Za-z0-9_.-]",
            origin.name
        ));
    }
    if origin.job_id.is_empty()
        || origin
            .job_id
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '/' || c == '\\')
    {
        return refuse(format!("'{}' is not a job id", origin.job_id));
    }
    if let Some(experiment) = &origin.experiment
        && !is_valid_exp_name(experiment)
    {
        return refuse(format!("'{experiment}' is not an experiment name"));
    }
    if let Some(arm) = &origin.arm
        && !is_arm_name(arm)
    {
        return refuse(format!("'{arm}' is not an arm name"));
    }
    if let Some(seed) = origin.seed
        && !is_valid_seed(seed)
    {
        return refuse(format!("seed {seed} is above i64::MAX"));
    }
    Ok(())
}

/// Every recorded origin of `model_hash`, oldest first. Empty when there is
/// none, or the registry predates origins and was opened read-only.
pub fn origins(conn: &Connection, model_hash: &str) -> Result<Vec<ModelOrigin>> {
    if !has_table(conn, "model_origins")? {
        return Ok(Vec::new());
    }
    let mut stmt = conn
        .prepare(
            "SELECT model_hash, tenant, name, job_id, node_idx, artifact_kind, location, host, \
             experiment, arm, seed, seed_index, config_fingerprint, registered_at \
             FROM model_origins WHERE model_hash = ?1 ORDER BY registered_at ASC, job_id ASC",
        )
        .map_err(|e| TrainError::other(format!("model origins prepare: {e}")))?;
    let rows = stmt
        .query_map(params![model_hash], |row| {
            Ok(ModelOrigin {
                model_hash: row.get(0)?,
                tenant: row.get(1)?,
                name: row.get(2)?,
                job_id: row.get(3)?,
                node_idx: row.get(4)?,
                artifact_kind: row.get(5)?,
                location: row.get(6)?,
                host: row.get(7)?,
                experiment: row.get(8)?,
                arm: row.get(9)?,
                seed: row.get::<_, Option<i64>>(10)?.map(|s| s as u64),
                seed_index: row.get(11)?,
                config_fingerprint: row.get(12)?,
                registered_at: row.get(13)?,
            })
        })
        .map_err(|e| TrainError::other(format!("model origins query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("model origins collect: {e}")))
}

/// Whether `model_hash` has an origin in `arm` of `experiment`.
pub(super) fn has_arm_origin(
    conn: &Connection,
    model_hash: &str,
    experiment: &str,
    arm: &str,
) -> Result<bool> {
    Ok(origins(conn, model_hash)?
        .iter()
        .any(|o| o.experiment.as_deref() == Some(experiment) && o.arm.as_deref() == Some(arm)))
}

/// The aliases [`register_arm_model`] points at a checkpoint.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmRegistration {
    /// The checkpoint.
    pub model_hash: String,
    /// `arm.<arm>.s<seed>`.
    pub seed_alias: String,
    /// `arm.<arm>`, for the arm's first seed only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_alias: Option<String>,
}

impl ArmRegistration {
    /// `seed_alias` points at `model_hash`.
    pub fn new(model_hash: impl Into<String>, seed_alias: impl Into<String>) -> Self {
        Self {
            model_hash: model_hash.into(),
            seed_alias: seed_alias.into(),
            arm_alias: None,
        }
    }
}

with_fields!(ArmRegistration {
    with_arm_alias(arm_alias: Option<String>),
});

/// The evidence of an arm alias's move: the checkpoint has no verdict yet.
#[derive(Serialize)]
struct ArmEvidence<'a> {
    status: &'a str,
    job_id: &'a str,
}

/// Register a trained checkpoint of a trial and point its arm aliases at it,
/// in one IMMEDIATE transaction:
///
/// - the hash is registered under `origin.name` (idempotently; a hash
///   registered under another name or tenant is refused, as [`register`]
///   refuses it);
/// - the origin is recorded ([`record_origin`]);
/// - `arm.<arm>.s<seed>` points at it, with evidence
///   `{"status":"unverified","job_id":…}`;
/// - `arm.<arm>` points at it only when `origin.seed_index` is 0, so the arm
///   alias is always the checkpoint that can be promoted (D3), whichever seed
///   finishes first.
///
/// The origin must name the experiment, arm, seed and seed index, and the
/// experiment must own the model name ([`claim_name`]). Calling it again for
/// the same origin changes nothing.
pub fn register_arm_model(
    conn: &mut Connection,
    origin: &ModelOrigin,
    now_unix: i64,
) -> Result<ArmRegistration> {
    let refuse = |why: String| TrainError::other(format!("arm registration refused — {why}"));
    check_origin(origin)?;
    let (Some(experiment), Some(arm), Some(seed), Some(seed_index)) = (
        origin.experiment.as_deref(),
        origin.arm.as_deref(),
        origin.seed,
        origin.seed_index,
    ) else {
        return Err(refuse(format!(
            "the origin of {} from job {} names no experiment, arm, seed and seed index",
            origin.model_hash, origin.job_id
        )));
    };
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("arm registration txn: {e}")))?;
    match name_owner(&tx, &origin.tenant, &origin.name)? {
        Some(owner) if owner == experiment => {}
        Some(owner) => {
            return Err(refuse(format!(
                "model name '{}' belongs to experiment '{owner}', not '{experiment}'",
                origin.name
            )));
        }
        None => {
            return Err(refuse(format!(
                "experiment '{experiment}' has not claimed model name '{}'",
                origin.name
            )));
        }
    }
    register(
        &tx,
        &origin.model_hash,
        &origin.name,
        &origin.tenant,
        Some(&format!("job:{}", origin.job_id)),
        now_unix,
    )?;
    record_origin(&tx, origin, now_unix)?;
    let evidence = serde_json::to_string(&ArmEvidence {
        status: "unverified",
        job_id: &origin.job_id,
    })
    .map_err(|e| TrainError::other(format!("encode arm evidence: {e}")))?;
    let seed_alias = arm_seed_alias(arm, seed);
    let whole_arm = (seed_index == 0).then(|| arm_alias(arm));
    for alias in std::iter::once(&seed_alias).chain(whole_arm.as_ref()) {
        if resolve_pointer(&tx, &origin.tenant, &origin.name, alias)?.as_deref()
            == Some(origin.model_hash.as_str())
        {
            continue; // already there: a repeat call is a no-op
        }
        append_move(
            &tx,
            &PointerKey::new(&origin.tenant, &origin.name, alias),
            &origin.model_hash,
            now_unix,
            MoveKind::Promote,
            &MoveNote {
                evidence: Some(evidence.clone()),
                ..MoveNote::default()
            },
        )?;
    }
    tx.commit()
        .map_err(|e| TrainError::other(format!("arm registration commit: {e}")))?;
    Ok(ArmRegistration::new(&origin.model_hash, seed_alias).with_arm_alias(whole_arm))
}
