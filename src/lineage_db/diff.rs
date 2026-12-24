// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Comparing two runs' arguments and results.

use super::*;

impl LineageDb {
    /// The symmetric difference of two runs (ADR 0099): only the recipe /
    /// config-fingerprint / input-hash / argument / gate-outcome / metric fields
    /// that DIFFER. Errors if either run is unknown or persisted args are
    /// malformed, and refuses runs of different tenants and Restricted runs,
    /// which only the exact-tenant seam (`run_diff_for_tenant`) compares. A
    /// local view ([`LocalOnly`]): the export builds its own
    /// ([`crate::export::cloud::diff`]).
    pub fn run_diff(
        &self,
        _: LocalOnly,
        a: &str,
        b: &str,
    ) -> Result<crate::lineage_report::RunDiff> {
        self.run_diff_scoped(a, b, None)
    }

    /// Tenant-authorized comparison for the experiment registry. Restricted
    /// runs may be compared only through this exact-tenant seam; the generic
    /// lineage export remains fail-closed.
    pub(crate) fn run_diff_for_tenant(
        &self,
        a: &str,
        b: &str,
        tenant: &crate::tenant::Tenant,
    ) -> Result<crate::lineage_report::RunDiff> {
        self.run_diff_scoped(a, b, Some(tenant))
    }

    fn run_diff_scoped(
        &self,
        a: &str,
        b: &str,
        expected_tenant: Option<&crate::tenant::Tenant>,
    ) -> Result<crate::lineage_report::RunDiff> {
        let ra = self
            .get_run(a)?
            .ok_or_else(|| TrainError::other(format!("run diff: unknown run {a}")))?;
        let rb = self
            .get_run(b)?
            .ok_or_else(|| TrainError::other(format!("run diff: unknown run {b}")))?;
        let tenant_a = crate::tenant::Tenant::parse(&ra.tenant).ok_or_else(|| {
            TrainError::other(format!("run diff refused: run {a} has an invalid tenant"))
        })?;
        let tenant_b = crate::tenant::Tenant::parse(&rb.tenant).ok_or_else(|| {
            TrainError::other(format!("run diff refused: run {b} has an invalid tenant"))
        })?;
        if tenant_a != tenant_b {
            return Err(TrainError::other(
                "run diff refused: runs belong to different tenants",
            ));
        }
        match expected_tenant {
            Some(expected) if &tenant_a != expected => {
                return Err(TrainError::other(
                    "run diff refused: runs do not belong to the requested tenant",
                ));
            }
            None if tenant_a.is_restricted() => {
                return Err(TrainError::other(
                    "run diff refused: Restricted run details require an exact tenant-scoped experiment comparison",
                ));
            }
            _ => {}
        }

        let diff_opt = |x: &Option<String>, y: &Option<String>| {
            if x != y {
                Some((x.clone(), y.clone()))
            } else {
                None
            }
        };
        let recipe = if ra.recipe != rb.recipe {
            Some((Some(ra.recipe.clone()), Some(rb.recipe.clone())))
        } else {
            None
        };
        let inputs_a = self.input_hashes_for_run(a)?;
        let inputs_b = self.input_hashes_for_run(b)?;
        let input_hashes = (inputs_a != inputs_b).then_some((inputs_a, inputs_b));
        let arg_deltas = diff_args_json(ra.args_json.as_deref(), rb.args_json.as_deref(), a, b)?;

        // Metric deltas: union of names, keep only where a and b differ.
        let ma: std::collections::HashMap<String, f64> =
            self.headline_metrics(a)?.into_iter().collect();
        let mb: std::collections::HashMap<String, f64> =
            self.headline_metrics(b)?.into_iter().collect();
        let mut names: Vec<String> = ma.keys().chain(mb.keys()).cloned().collect();
        names.sort();
        names.dedup();
        let mut metric_deltas = Vec::new();
        for n in names {
            let (va, vb) = (ma.get(&n).copied(), mb.get(&n).copied());
            // Differ if either is missing or the values are not bit-equal
            // (bit-compare avoids the float-cmp lint + treats NaN consistently).
            if va.map(f64::to_bits) != vb.map(f64::to_bits) {
                metric_deltas.push((n, va, vb));
            }
        }

        Ok(crate::lineage_report::RunDiff {
            run_a: a.to_string(),
            run_b: b.to_string(),
            recipe,
            config_fingerprint: diff_opt(&ra.config_fingerprint, &rb.config_fingerprint),
            input_hashes,
            arg_deltas,
            gate_outcome: diff_opt(&ra.outcome, &rb.outcome),
            metric_deltas,
        })
    }
}

pub(crate) fn diff_args_json(
    raw_a: Option<&str>,
    raw_b: Option<&str>,
    run_a: &str,
    run_b: &str,
) -> Result<Vec<crate::lineage_report::ArgDelta>> {
    let parse = |raw: Option<&str>, run: &str| -> Result<Option<serde_json::Value>> {
        raw.map(|body| {
            serde_json::from_str(body).map_err(|e| {
                TrainError::other(format!("run diff: malformed args_json for {run}: {e}"))
            })
        })
        .transpose()
    };
    let parsed_a = parse(raw_a, run_a)?;
    let parsed_b = parse(raw_b, run_b)?;
    let mut leaves_a = std::collections::BTreeMap::new();
    let mut leaves_b = std::collections::BTreeMap::new();
    if let Some(value) = parsed_a {
        flatten_arg_leaves(&value, "$", &mut leaves_a);
    }
    if let Some(value) = parsed_b {
        flatten_arg_leaves(&value, "$", &mut leaves_b);
    }
    let paths: std::collections::BTreeSet<String> =
        leaves_a.keys().chain(leaves_b.keys()).cloned().collect();
    Ok(paths
        .into_iter()
        .filter_map(|path| {
            let a = leaves_a.get(&path).cloned();
            let b = leaves_b.get(&path).cloned();
            (a != b).then_some(crate::lineage_report::ArgDelta { path, a, b })
        })
        .collect())
}

pub(crate) fn flatten_arg_leaves(
    value: &serde_json::Value,
    path: &str,
    out: &mut std::collections::BTreeMap<String, serde_json::Value>,
) {
    match value {
        serde_json::Value::Object(object) if !object.is_empty() => {
            for (key, child) in object {
                let escaped = key.replace('~', "~0").replace('/', "~1");
                let child_path = if path == "$" {
                    format!("$/{escaped}")
                } else {
                    format!("{path}/{escaped}")
                };
                flatten_arg_leaves(child, &child_path, out);
            }
        }
        // Arrays remain one leaf. Treating index-level changes as parameter
        // paths would imply list order is a set; it is not.
        leaf => {
            out.insert(path.to_string(), leaf.clone());
        }
    }
}
