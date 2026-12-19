// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! POL-discover: every `LAMU_*` variable BLUT reads has a `BLUT_*` name. The
//! `BLUT_*` name wins; the `LAMU_*` name is a fallback when the `BLUT_*` one
//! is unset or empty. Pure: an explicit environment, never the process one.

use std::ffi::OsString;

use blut::paths::{ENV_RENAMES, env_source_in, legacy_env_name};

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| OsString::from(v))
    }
}

fn source(pairs: &'static [(&'static str, &'static str)], name: &str) -> Option<(String, String)> {
    env_source_in(&env(pairs), name).map(|(n, v)| (n, v.into_string().unwrap()))
}

#[test]
fn every_rename_maps_blut_to_lamu_by_prefix() {
    assert!(ENV_RENAMES.len() >= 11, "{ENV_RENAMES:?}");
    for (new, old) in ENV_RENAMES {
        assert_eq!(
            new.strip_prefix("BLUT_"),
            old.strip_prefix("LAMU_"),
            "{new} / {old}"
        );
        assert_eq!(legacy_env_name(new).as_deref(), Some(*old));
    }
    for name in [
        "BLUT_TRAIN_DATA_DIR",
        "BLUT_TRAIN_JOBS_DIR",
        "BLUT_TRAIN_CACHE_DIR",
        "BLUT_CACHE_MAX_GB",
        "BLUT_STATUS_MAX_MB",
        "BLUT_MEMORY_DB",
        "BLUT_TRAIN_POLICY",
        "BLUT_REGISTRY_PATH",
        "BLUT_LLAMACPP_DIR",
        "BLUT_TRAIN_PYTHON",
        "BLUT_TRAINER_PY",
    ] {
        assert!(
            ENV_RENAMES.iter().any(|(new, _)| *new == name),
            "{name} is missing"
        );
    }
}

#[test]
fn a_trainer_script_variable_falls_back_by_pattern() {
    assert_eq!(
        legacy_env_name("BLUT_TRAINER_DPO_PY").as_deref(),
        Some("LAMU_TRAINER_DPO_PY")
    );
    assert_eq!(legacy_env_name("BLUT_ADMISSION_DIR"), None);
    assert_eq!(legacy_env_name("LAMU_TRAIN_DATA_DIR"), None);
}

#[test]
fn the_blut_name_wins_and_the_lamu_name_falls_back() {
    assert_eq!(
        source(
            &[
                ("BLUT_TRAIN_JOBS_DIR", "/new"),
                ("LAMU_TRAIN_JOBS_DIR", "/old")
            ],
            "BLUT_TRAIN_JOBS_DIR"
        ),
        Some(("BLUT_TRAIN_JOBS_DIR".into(), "/new".into()))
    );
    assert_eq!(
        source(&[("LAMU_TRAIN_JOBS_DIR", "/old")], "BLUT_TRAIN_JOBS_DIR"),
        Some(("LAMU_TRAIN_JOBS_DIR".into(), "/old".into())),
        "the LAMU_* name is read when the BLUT_* one is unset"
    );
    assert_eq!(
        source(
            &[("BLUT_TRAIN_JOBS_DIR", ""), ("LAMU_TRAIN_JOBS_DIR", "/old")],
            "BLUT_TRAIN_JOBS_DIR"
        ),
        Some(("LAMU_TRAIN_JOBS_DIR".into(), "/old".into())),
        "an empty BLUT_* name falls back"
    );
    assert_eq!(
        source(&[("BLUT_TRAIN_JOBS_DIR", "")], "BLUT_TRAIN_JOBS_DIR"),
        Some(("BLUT_TRAIN_JOBS_DIR".into(), String::new())),
        "an empty BLUT_* name with no fallback is still set"
    );
    assert_eq!(source(&[], "BLUT_TRAIN_JOBS_DIR"), None);
    assert_eq!(
        source(&[("BLUT_ADMISSION_DIR", "/a")], "BLUT_ADMISSION_DIR"),
        Some(("BLUT_ADMISSION_DIR".into(), "/a".into())),
        "a variable with no LAMU_* name reads as itself"
    );
}

/// `blut schedule install` copies both names of every renamed variable it
/// copies, so a timer sees what the installing shell set.
#[test]
fn the_schedule_allowlist_carries_both_names() {
    let allow = blut::schedule::ENVIRONMENT_ALLOWLIST;
    for (new, old) in ENV_RENAMES {
        if allow.contains(old) {
            assert!(allow.contains(new), "{new} is missing beside {old}");
        }
    }
}
