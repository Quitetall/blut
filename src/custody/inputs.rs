// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A launch's full argument set, built from what it runs
//! (docs/EXPORT_BOUNDARY.md §3.1).
//!
//! Every launch path builds its [`LaunchInputs`] here, from the final plan
//! after its last launch-time change, so what is judged is what runs:
//!
//! - [`LaunchInputs::add_plan`]: the recipe args, each compiled node's args
//!   with its admission recipe and scope args, and each node of each map
//!   template;
//! - [`LaunchInputs::add_marker`]: the recipe marker's resolved args, source
//!   args and resolved handles;
//! - [`LaunchInputs::add_hpo`]: each initial trial, each value of each
//!   choice dimension applied singly to the base args (the shape a trial
//!   that draws it runs with), and the raw search space;
//! - [`LaunchInputs::add_launch_options`], [`LaunchInputs::add_overlay`],
//!   [`LaunchInputs::add_plan_spec`], [`LaunchInputs::add_cluster`];
//! - [`LaunchInputs::add_env`]: the value of each environment variable a
//!   stage is handed by name ([`env_pass_names`], the owner's `judged_env`);
//! - [`LaunchInputs::runtime`]: a spawned sub-plan or a resumed plan, each
//!   under its runtime origin.
//!
//! [`leaf_digests`] is what the node-start gate compares a node's args
//! against: the SHA-256 of each string leaf and object key judged.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::{LaunchInputs, MarkerPart, Origin};
use crate::error::{Result, TrainError};
use crate::framework::plan::CompiledPlan;

/// The digest of one string leaf or object key.
pub type LeafDigest = [u8; 32];

impl LaunchInputs {
    /// The inputs of a launch of `plan` ([`add_plan`](Self::add_plan)).
    pub fn of_plan(plan: &CompiledPlan) -> Self {
        let mut inputs = Self::default();
        inputs.add_plan(plan);
        inputs
    }

    /// Every argument `plan` gives its stages: its recipe args
    /// (`RecipeArgs`), each node's args, admission recipe args and scope
    /// args (`Node`), and each node of each map template (`Template`), which
    /// runs only when its parent's list arrives.
    pub fn add_plan(&mut self, plan: &CompiledPlan) {
        for (origin, value, stage) in plan.launch_inputs() {
            self.push_staged(origin, value, stage.as_deref());
        }
    }

    /// What the recipe marker records: its resolved `args`, the
    /// `source_args` it was given, and what each registry handle resolved
    /// to (`handles`).
    pub fn add_marker(
        &mut self,
        args: &Value,
        source_args: Option<&Value>,
        handles: &crate::registry_args::ResolvedHandles,
    ) -> Result<()> {
        let part = |part| Origin::Marker { part };
        self.push(part(MarkerPart::Args), args.clone());
        if let Some(source) = source_args {
            self.push(part(MarkerPart::SourceArgs), source.clone());
        }
        let handles = serde_json::to_value(handles)
            .map_err(|e| TrainError::other(format!("custody: encode resolved handles: {e}")))?;
        self.push(part(MarkerPart::Handles), handles);
        Ok(())
    }

    /// What an HPO study may give a trial (§3.1): each initial trial's args
    /// (`base` with its overlay applied, `HpoTrial`), and for each value of
    /// each choice dimension `base` with that one value applied
    /// (`HpoChoice`), so a marker or a path a choice holds is judged in the
    /// shape a trial that draws it runs with, a dotted key included. A
    /// continuous dimension gives numbers, which are inert. Last the raw
    /// `space` (`HpoSpace`).
    pub fn add_hpo(
        &mut self,
        base: &Value,
        space: &crate::hpo::SearchSpace,
        trials: &[crate::hpo::Overlay],
    ) -> Result<()> {
        for (n, overlay) in trials.iter().enumerate() {
            let mut args = base.clone();
            crate::hpo::apply_overlay(&mut args, overlay);
            self.push(Origin::HpoTrial { n: index(n)? }, args);
        }
        for (dim, dist) in &space.dims {
            let crate::hpo::Dist::Choice { choices } = dist else {
                continue;
            };
            for (i, choice) in choices.iter().enumerate() {
                let mut args = base.clone();
                crate::hpo::apply_overlay(&mut args, &vec![(dim.clone(), choice.clone())]);
                let origin = Origin::HpoChoice {
                    dim: dim.clone(),
                    i: index(i)?,
                };
                self.push(origin, args);
            }
        }
        let raw = serde_json::to_value(space)
            .map_err(|e| TrainError::other(format!("custody: encode the search space: {e}")))?;
        self.push(Origin::HpoSpace, raw);
        Ok(())
    }

    /// A launch overlay that reaches stage args, by `name` (default needs,
    /// a PBT base).
    pub fn add_overlay(&mut self, name: &str, value: Value) {
        let origin = Origin::Overlay {
            name: name.to_string(),
        };
        self.push(origin, value);
    }

    /// The launch options a stage or the queue is handed (`LaunchOptions`):
    /// `--after` jobs, project, class, deadline, pools. Nothing when there
    /// are none.
    pub fn add_launch_options(&mut self, value: Value) {
        if !value.is_null() {
            self.push(Origin::LaunchOptions, value);
        }
    }

    /// The PlanSpec of a `plan run` or GUI launch (`PlanSpec`): each node
    /// and template node, at any depth.
    pub fn add_plan_spec(&mut self, spec: &crate::framework::plan_spec::PlanSpec) -> Result<()> {
        let value = serde_json::to_value(spec)
            .map_err(|e| TrainError::other(format!("custody: encode the plan spec: {e}")))?;
        self.push(Origin::PlanSpec, value);
        Ok(())
    }

    /// What a k8s launch gives the cluster (`Cluster`).
    pub fn add_cluster(&mut self, value: Value) {
        self.push(Origin::Cluster, value);
    }

    /// The value of each environment variable in `names` that `lookup`
    /// finds (`Env`). An unset name gives nothing: a stage handed it gets
    /// nothing either.
    pub fn add_env(
        &mut self,
        names: impl IntoIterator<Item = String>,
        lookup: impl Fn(&str) -> Option<String>,
    ) {
        for name in names {
            if let Some(value) = lookup(&name) {
                self.push(Origin::Env { name }, Value::String(value));
            }
        }
    }

    /// A runtime addition (§4.2, §4.3): every value of `plan` under one
    /// runtime `origin` (a spawn's, a resume's).
    pub fn runtime(plan: &CompiledPlan, origin: &Origin) -> Self {
        let mut inputs = Self::default();
        for (_, value, stage) in plan.launch_inputs() {
            inputs.push_staged(origin.clone(), value, stage.as_deref());
        }
        inputs
    }

    /// Every leaf digest of every value ([`leaf_digests`]).
    pub fn leaf_digests(&self) -> BTreeSet<LeafDigest> {
        self.values
            .iter()
            .flat_map(|(_, value)| leaf_digests(value))
            .collect()
    }
}

fn index(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| TrainError::other("custody: too many HPO values to number"))
}

/// The SHA-256 of each string value and each object key of `value`, at any
/// depth: the leaves the judge judges (§3.3). Numbers, booleans and null
/// are inert and have none.
pub fn leaf_digests(value: &Value) -> Vec<LeafDigest> {
    let mut out = Vec::new();
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match value {
            Value::String(text) => out.push(Sha256::digest(text.as_bytes()).into()),
            Value::Array(values) => pending.extend(values),
            Value::Object(object) => {
                for (key, value) in object {
                    out.push(Sha256::digest(key.as_bytes()).into());
                    pending.push(value);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
    out
}

/// The `env_pass` names of every command node of `plan`, map templates
/// included: a stage is handed their values by name, so they are judged
/// (`Env`).
pub fn env_pass_names(plan: &CompiledPlan) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for (_, value, _) in plan.launch_inputs() {
        if let Some(Value::Array(passed)) = value.get("env_pass") {
            names.extend(passed.iter().filter_map(Value::as_str).map(str::to_string));
        }
    }
    names
}

/// The working directory each node of `plan` names (`cwd`: a command
/// node's, a DAG-file node's), canonical, map templates included: bases the
/// judge resolves relative text against, and the only directories besides
/// the launch's own and the job's a stage process of an Open launch may
/// start in (§3.2). A relative one is taken against `launch_cwd`; one that
/// does not exist is left out (the stage refuses it).
pub fn node_cwds(plan: &CompiledPlan, launch_cwd: &Path) -> Vec<PathBuf> {
    let inputs = plan.launch_inputs();
    node_cwds_of(inputs.iter().map(|(_, value, _)| value), launch_cwd)
}

/// The canonical `cwd` of each of `args` that has one (a command node's),
/// relative ones against `launch_cwd`, each once.
pub fn node_cwds_of<'a>(
    args: impl IntoIterator<Item = &'a Value>,
    launch_cwd: &Path,
) -> Vec<PathBuf> {
    let mut cwds = BTreeSet::new();
    for value in args {
        if let Some(Value::String(cwd)) = value.get("cwd")
            && let Ok(canonical) = launch_cwd.join(cwd).canonicalize()
        {
            cwds.insert(canonical);
        }
    }
    cwds.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// E10, E14, X22, X24: the inputs of a plan hold the recipe args, every
    /// compiled node's args (each under its own origin), and every node of
    /// every map template, so a read that only a node or only a template
    /// names reaches the judge.
    #[test]
    fn a_plan_gives_every_node_and_template_its_origin() {
        let plan = CompiledPlan::args_only_for_test(
            json!({"lr": 1}),
            vec![json!({"a": 1}), json!({"data": "/srv/ward7"})],
            vec![json!({"shard": "/srv/icu"})],
        );
        let inputs = LaunchInputs::of_plan(&plan);
        let origins: Vec<_> = inputs.values.iter().map(|(o, _)| o.clone()).collect();
        assert_eq!(
            origins,
            [
                Origin::RecipeArgs,
                Origin::Node { id: "0".into() },
                Origin::Node { id: "1".into() },
                Origin::Template {
                    expansion: "0".into(),
                    node: "0".into()
                },
            ]
        );
        assert_eq!(inputs.values[2].1, json!({"data": "/srv/ward7"}));
        assert_eq!(inputs.values[3].1, json!({"shard": "/srv/icu"}));
    }

    /// X30, X6: each choice is applied singly to the base args, so a marker
    /// a choice holds (a dotted key included) is in the shape a trial runs
    /// with; the trials and the raw space are judged too.
    #[test]
    fn hpo_choices_take_the_trial_shape() {
        let mut space = crate::hpo::SearchSpace::default();
        space.dims.insert(
            "data_class".into(),
            crate::hpo::Dist::Choice {
                choices: vec![json!("internal"), json!("clinical")],
            },
        );
        space.dims.insert(
            "data.meta.restricted".into(),
            crate::hpo::Dist::Choice {
                choices: vec![json!(false), json!(true)],
            },
        );
        space.dims.insert(
            "lr".into(),
            crate::hpo::Dist::LogUniform {
                low: 1e-5,
                high: 1e-2,
            },
        );
        let mut inputs = LaunchInputs::default();
        let trials = vec![vec![("lr".to_string(), json!(0.001))]];
        inputs
            .add_hpo(&json!({"epochs": 2}), &space, &trials)
            .unwrap();
        let shape = |dim: &str, i: u32| {
            inputs
                .values
                .iter()
                .find(|(o, _)| *o == Origin::HpoChoice { dim: dim.into(), i })
                .map(|(_, v)| v.clone())
                .unwrap()
        };
        assert_eq!(
            shape("data_class", 1),
            json!({"epochs": 2, "data_class": "clinical"})
        );
        assert!(crate::custody::markers::marked(&shape("data_class", 1)));
        assert!(!crate::custody::markers::marked(&shape("data_class", 0)));
        assert_eq!(
            shape("data.meta.restricted", 1),
            json!({"epochs": 2, "data": {"meta": {"restricted": true}}})
        );
        assert_eq!(
            inputs.values[0],
            (Origin::HpoTrial { n: 0 }, json!({"epochs": 2, "lr": 0.001}))
        );
        assert_eq!(inputs.values.last().unwrap().0, Origin::HpoSpace);
        assert!(
            !inputs
                .values
                .iter()
                .any(|(o, _)| matches!(o, Origin::HpoChoice { dim, .. } if dim == "lr")),
            "a continuous dimension gives no choice shape"
        );
    }

    #[test]
    fn leaf_digests_cover_values_and_keys_only() {
        let digests = leaf_digests(&json!({"k": ["v", 1, true, null]}));
        assert_eq!(digests.len(), 2);
        assert!(digests.contains(&<[u8; 32]>::from(Sha256::digest(b"k"))));
        assert!(digests.contains(&<[u8; 32]>::from(Sha256::digest(b"v"))));
    }

    #[test]
    fn env_pass_names_and_node_cwds_come_from_every_node() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().canonicalize().unwrap();
        let plan = CompiledPlan::args_only_for_test(
            json!({}),
            vec![json!({"cwd": cwd, "env_pass": ["TOKEN"]})],
            vec![json!({"cwd": ".", "env_pass": ["DATA_DIR"]})],
        );
        assert_eq!(
            env_pass_names(&plan).into_iter().collect::<Vec<_>>(),
            ["DATA_DIR", "TOKEN"]
        );
        assert_eq!(node_cwds(&plan, &cwd), std::slice::from_ref(&cwd));
    }
}
