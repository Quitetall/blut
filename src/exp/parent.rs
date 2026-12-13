// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Finds what an arm starts from.
//! Written by package EX-arms.
//!
//! A parent is written as one of:
//!
//! - `@champion`, or `@<alias>` of the experiment's model: the checkpoint's
//!   origin job gives the arguments. When that job trained an arm, the arm's
//!   record is used as well, so a script arm keeps its parent's declaration and
//!   code.
//! - `job:<id>`, or `job:<id>:<trial>` for an HPO job: the job's recorded
//!   arguments, with the trial's overlay.
//! - `arm:<name>`: another arm of the experiment, registered or only a file.
//! - `defaults`: the recipe's default arguments, or the script target.

use std::path::Path;

use blut_types::experiment::{
    CHAMPION_ALIAS, ParentRef, ResolvedArm, is_reserved_arm_name, is_valid_arm_name,
};
use serde_json::Value;

use super::arms::{ArmContext, Identity, ResolveOptions};
use crate::framework::Registry;
use crate::model_registry as mr;

/// The recipe id of a script target.
pub(crate) const NODE_TARGET: &str = "node";

/// What an arm starts from, settled.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Parent {
    /// The reference as written, with the model, job, fingerprint and
    /// champion generation filled in.
    pub reference: ParentRef,
    /// The recipe it trained, or `node` for a script.
    pub target_id: String,
    /// Its arguments, without the trial keys. Null for a script target that
    /// no record describes.
    pub args: Value,
    /// The parent arm's record, when there is one. A script arm starts from
    /// its declaration and code.
    pub resolved: Option<ResolvedArm>,
    /// What a person should know.
    pub warnings: Vec<String>,
}

impl Parent {
    /// Whether the parent is a script rather than a recipe.
    pub fn is_script(&self) -> bool {
        self.target_id == NODE_TARGET
    }
}

/// A parent reference, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Reference<'a> {
    /// `@<alias>`; `@champion` among them.
    Alias(&'a str),
    /// `job:<id>`, with an HPO trial.
    Job(&'a str, Option<u32>),
    /// `arm:<name>`.
    Arm(&'a str),
    /// `defaults`.
    Defaults,
}

/// Parse `text`. The error lists the forms.
pub(crate) fn parse_reference(text: &str) -> Result<Reference<'_>, String> {
    let forms = "write @champion, @<alias>, job:<id>[:<trial>], arm:<name> or defaults";
    let text = text.trim();
    if text == "defaults" {
        return Ok(Reference::Defaults);
    }
    if let Some(alias) = text.strip_prefix('@') {
        if alias.is_empty() {
            return Err(format!("parent `@` names no alias; {forms}"));
        }
        return Ok(Reference::Alias(alias));
    }
    if let Some(arm) = text.strip_prefix("arm:") {
        if !is_valid_arm_name(arm) && !is_reserved_arm_name(arm) {
            return Err(format!("parent `{text}` names no valid arm"));
        }
        return Ok(Reference::Arm(arm));
    }
    if let Some(job) = text.strip_prefix("job:") {
        let (id, trial) = match job.split_once(':') {
            None => (job, None),
            Some((id, trial)) => {
                let trial: u32 = trial.parse().map_err(|_| {
                    format!("parent `{text}`: the HPO trial `{trial}` is not a trial number")
                })?;
                (id, Some(trial))
            }
        };
        if id.is_empty() || id.contains('/') || id.contains('\\') || id.contains("..") {
            return Err(format!("parent `{text}` names no job"));
        }
        return Ok(Reference::Job(id, trial));
    }
    Err(format!("parent `{text}` is not a reference; {forms}"))
}

/// Resolve `text` for an arm of `ctx`. `chain` holds the arms being resolved,
/// outermost first, so `arm:` parents cannot loop.
pub(crate) fn resolve(
    reg: &Registry,
    ctx: &ArmContext,
    text: &str,
    chain: &mut Vec<String>,
) -> Result<Parent, Vec<String>> {
    let reference = parse_reference(text).map_err(|e| vec![e])?;
    let champion_seq = champion_seq(ctx).map_err(|e| vec![e])?;
    let mut parent = match reference {
        Reference::Alias(alias) => from_alias(ctx, text, alias).map_err(|e| vec![e])?,
        Reference::Job(job, trial) => {
            let (target_id, args, warnings) =
                job_args(ctx, &ctx.sources.jobs_dir, job, trial).map_err(|e| vec![e])?;
            Parent {
                reference: ParentRef::new(text).with_job(Some(job.to_string())),
                target_id,
                args,
                resolved: None,
                warnings,
            }
        }
        Reference::Arm(arm) => from_arm(reg, ctx, text, arm, chain)?,
        Reference::Defaults => defaults(reg, ctx, text).map_err(|e| vec![e])?,
    };
    strip_trial_keys(ctx, &mut parent);
    parent.reference.champion_seq = champion_seq;
    Ok(parent)
}

/// How many times the champion has moved: its trail row. `None` with no
/// champion or no registry.
pub(crate) fn champion_seq(ctx: &ArmContext) -> Result<Option<u64>, String> {
    let Some(conn) = open_registry(ctx)? else {
        return Ok(None);
    };
    let state = mr::current_champion(&conn, &ctx.tenant, &ctx.spec.model)
        .map_err(|e| format!("read @champion of {}: {e}", ctx.spec.model))?;
    Ok(state.and_then(|s| u64::try_from(s.generation).ok()))
}

fn open_registry(ctx: &ArmContext) -> Result<Option<rusqlite::Connection>, String> {
    mr::open_read_only(&ctx.sources.registry_db).map_err(|e| e.to_string())
}

fn from_alias(ctx: &ArmContext, text: &str, alias: &str) -> Result<Parent, String> {
    let exp = &ctx.spec.name;
    let model = &ctx.spec.model;
    let set_hint = format!("`blut exp champion set {exp} job:<id>`");
    let Some(conn) = open_registry(ctx)? else {
        return Err(no_pointer(exp, model, text, alias, &set_hint));
    };
    let Some(hash) = mr::resolve_pointer(&conn, &ctx.tenant, model, alias)
        .map_err(|e| format!("resolve {model}@{alias}: {e}"))?
    else {
        return Err(no_pointer(exp, model, text, alias, &set_hint));
    };
    if alias == CHAMPION_ALIAS {
        let state = mr::current_champion(&conn, &ctx.tenant, model)
            .map_err(|e| format!("read @champion of {model}: {e}"))?;
        if state.is_some_and(|s| s.external) {
            return Err(format!(
                "the champion of {exp} ({}) was moved outside `blut exp`, so nothing records \
                 how it was scored: rescore it with `blut exp champion rescore {exp}`, or roll \
                 it back with `blut exp rollback {exp}`",
                short(&hash)
            ));
        }
    }
    let origins = mr::origins(&conn, &hash).map_err(|e| format!("origins of {hash}: {e}"))?;
    let origin = origins
        .iter()
        .find(|o| o.experiment.as_deref() == Some(exp.as_str()))
        .or_else(|| origins.first());
    let Some(origin) = origin else {
        return Err(format!(
            "parent {text} ({}) has no origin job, so its config is unknown: set the champion \
             by job:<id> so its config is known ({set_hint})",
            short(&hash)
        ));
    };
    let reference = ParentRef::new(text)
        .with_model(Some(hash.clone()))
        .with_job(Some(origin.job_id.clone()));
    // An arm's record holds what the job's arguments cannot: a script's
    // declaration and code.
    if let Some(arm) = &origin.arm
        && origin.experiment.as_deref() == Some(exp.as_str())
        && let Some(created) = super::arms::revision(ctx, arm, origin.config_fingerprint.as_deref())
    {
        let resolved = created.resolved.clone();
        return Ok(Parent {
            reference: reference.with_fingerprint(Some(resolved.fingerprint.clone())),
            target_id: resolved.target_id.clone(),
            args: resolved.args.clone(),
            resolved: Some(resolved),
            warnings: Vec::new(),
        });
    }
    let (target_id, args, warnings) = job_args(ctx, &ctx.sources.jobs_dir, &origin.job_id, None)?;
    Ok(Parent {
        reference,
        target_id,
        args,
        resolved: None,
        warnings,
    })
}

fn no_pointer(exp: &str, model: &str, text: &str, alias: &str, set_hint: &str) -> String {
    if alias == CHAMPION_ALIAS {
        format!(
            "experiment {exp} has no champion yet: set one with {set_hint}, or start from \
             `--from defaults`"
        )
    } else {
        format!("parent {text}: model {model} has no alias `{alias}`")
    }
}

/// The recipe and arguments job `job` was launched with. An HPO job needs
/// `trial`: its record holds the base arguments only, and the trial's overlay
/// is laid over them.
fn job_args(
    ctx: &ArmContext,
    jobs_dir: &Path,
    job: &str,
    trial: Option<u32>,
) -> Result<(String, Value, Vec<String>), String> {
    let dir = jobs_dir.join(job);
    if !dir.is_dir() {
        return Err(format!("job {job} is not on this host ({})", dir.display()));
    }
    let hpo = crate::hpo::results::HpoManifest::read_from(&dir);
    let marker = dir.join("recipe.json");
    let body = match std::fs::read(&marker) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if ctx.spec.target.is_some() && hpo.is_none() {
                return Ok((
                    NODE_TARGET.to_string(),
                    Value::Null,
                    vec![format!(
                        "job {job} recorded no arm, so the arm starts from the experiment's \
                         [target]"
                    )],
                ));
            }
            return Err(format!(
                "job {job} recorded no recipe.json, so its arguments are unknown"
            ));
        }
        Err(e) => return Err(format!("read {}: {e}", marker.display())),
    };
    let record: Value =
        serde_json::from_slice(&body).map_err(|e| format!("parse {}: {e}", marker.display()))?;
    let recipe = record
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let mut args = record
        .get("source_args")
        .filter(|v| !v.is_null())
        .or_else(|| record.get("args"))
        .cloned()
        .unwrap_or(Value::Null);
    match (hpo, trial) {
        (Some(manifest), Some(trial)) => {
            let rec = manifest
                .trials
                .iter()
                .find(|t| t.trial_id == trial)
                .ok_or_else(|| {
                    format!(
                        "HPO job {job} has no trial {trial}; it has {}",
                        manifest
                            .trials
                            .iter()
                            .map(|t| t.trial_id.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
            crate::hpo::space::apply_overlay(&mut args, &rec.overlay);
        }
        (Some(_), None) => {
            return Err(format!(
                "job {job} is an HPO job: name one of its trials, job:{job}:<trial>"
            ));
        }
        (None, Some(trial)) => {
            return Err(format!(
                "job {job} is not an HPO job, so `:{trial}` names nothing; write job:{job}"
            ));
        }
        (None, None) => {}
    }
    let mut warnings = Vec::new();
    if ctx.spec.target.is_none() && recipe != ctx.spec.recipe {
        warnings.push(format!(
            "job {job} ran recipe `{recipe}`, and this experiment trains `{}`",
            ctx.spec.recipe
        ));
    }
    Ok((recipe, args, warnings))
}

fn from_arm(
    reg: &Registry,
    ctx: &ArmContext,
    text: &str,
    arm: &str,
    chain: &mut Vec<String>,
) -> Result<Parent, Vec<String>> {
    if chain.iter().any(|seen| seen == arm) {
        let mut cycle = chain.clone();
        cycle.push(arm.to_string());
        return Err(vec![format!(
            "the parents of the arms form a cycle: {}",
            cycle.join(" -> ")
        )]);
    }
    let reference = ParentRef::new(text);
    if let Some(created) = super::arms::revision(ctx, arm, None) {
        let resolved = created.resolved.clone();
        return Ok(Parent {
            reference: reference.with_fingerprint(Some(resolved.fingerprint.clone())),
            target_id: resolved.target_id.clone(),
            args: resolved.args.clone(),
            resolved: Some(resolved),
            warnings: Vec::new(),
        });
    }
    let spec = crate::exp::spec::load_arm(&ctx.dir, arm, &ctx.spec)
        .map_err(|e| vec![format!("parent {text}: {e:#}")])?;
    let opts = ResolveOptions::new().with_offline(true);
    let resolved = super::arms::resolve_inner(reg, ctx, &spec, &opts, chain, Identity::Parent)
        .map_err(|errors| {
            errors
                .errors
                .into_iter()
                .map(|e| format!("parent {text}: {e}"))
                .collect::<Vec<_>>()
        })?;
    Ok(Parent {
        reference: reference.with_fingerprint(Some(resolved.fingerprint.clone())),
        target_id: resolved.target_id.clone(),
        args: resolved.args.clone(),
        warnings: vec![format!(
            "parent {text} is not registered yet; it was resolved from its file"
        )],
        resolved: Some(resolved),
    })
}

fn defaults(reg: &Registry, ctx: &ArmContext, text: &str) -> Result<Parent, String> {
    let reference = ParentRef::new(text);
    if ctx.spec.target.is_some() {
        return Ok(Parent {
            reference,
            target_id: NODE_TARGET.to_string(),
            args: Value::Null,
            resolved: None,
            warnings: Vec::new(),
        });
    }
    let recipe = &ctx.spec.recipe;
    if reg.find(recipe).is_none() {
        return Err(super::arms::missing_recipe(recipe));
    }
    let args: Value = serde_json::from_str(&reg.prefill_args(recipe))
        .map_err(|e| format!("the default arguments of `{recipe}` do not parse: {e}"))?;
    Ok(Parent {
        reference,
        target_id: recipe.clone(),
        args,
        resolved: None,
        warnings: Vec::new(),
    })
}

/// The seed and run name are the trial's, never the parent's.
fn strip_trial_keys(ctx: &ArmContext, parent: &mut Parent) {
    let keys = if parent.is_script() {
        vec!["seed".to_string()]
    } else {
        ctx.spec.trial.per_trial()
    };
    for key in keys {
        remove_path(&mut parent.args, &key);
    }
}

/// Remove the value at the dotted `path`, if there is one.
pub(crate) fn remove_path(value: &mut Value, path: &str) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    match path.split_once('.') {
        None => {
            object.remove(path);
        }
        Some((head, rest)) => {
            if let Some(child) = object.get_mut(head) {
                remove_path(child, rest);
            }
        }
    }
}

/// The first 12 digits of a hash, for messages.
pub(crate) fn short(hash: &str) -> &str {
    let hex = hash.strip_prefix("sha256:").unwrap_or(hash);
    hex.get(..12).unwrap_or(hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_parse_and_say_what_is_wrong() {
        assert_eq!(
            parse_reference("@champion"),
            Ok(Reference::Alias("champion"))
        );
        assert_eq!(
            parse_reference("job:abc:3"),
            Ok(Reference::Job("abc", Some(3)))
        );
        assert_eq!(parse_reference("job:abc"), Ok(Reference::Job("abc", None)));
        assert_eq!(parse_reference("arm:conv"), Ok(Reference::Arm("conv")));
        assert_eq!(parse_reference(" defaults "), Ok(Reference::Defaults));
        for bad in ["", "@", "job:", "job:a:b", "arm:Conv", "conv", "job:../x"] {
            assert!(parse_reference(bad).is_err(), "{bad}");
        }
    }
}
