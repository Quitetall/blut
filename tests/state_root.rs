// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `$LAMU_TRAIN_DATA_DIR` is the root of a separate install: every store of
//! user state resolves under it, an explicit per-store variable still wins,
//! and with it unset every path is its XDG default under `blut/`, or its
//! pre-0.4 default while only that exists, until `paths::migrate` moves it.
//!
//! One test in its own binary: it rewrites the process environment, which
//! no other test may observe.

use std::path::{Path, PathBuf};

const STORE_VARS: &[&str] = &[
    "LAMU_TRAIN_DATA_DIR",
    "LAMU_TRAIN_JOBS_DIR",
    "LAMU_TRAIN_CACHE_DIR",
    "BLUT_REGISTRY_DB",
    "BLUT_CATALOG_DB",
    "LAMU_MEMORY_DB",
    "LAMU_TRAIN_POLICY",
    "BLUT_FOOTPRINT_PATH",
    "BLUT_REGISTRY_PATH",
    "LAMU_REGISTRY_PATH",
    "BLUT_PARTITIONS_DIR",
    "BLUT_USER_RECIPES_DIR",
    "BLUT_SLA_PATH",
    "BLUT_COST_LEDGER",
    "BLUT_BUDGET_CAP",
    "BLUT_EVENTS_DIR",
    "BLUT_CHECKPOINTS_DIR",
    "BLUT_SLA_RULES",
    "BLUT_TRIGGERS",
    "BLUT_TENANTS_CONFIG",
];

fn set(key: &str, value: &Path) {
    // SAFETY: the only test in this binary; no other thread reads the env.
    unsafe { std::env::set_var(key, value) };
}

fn unset(key: &str) {
    // SAFETY: as above.
    unsafe { std::env::remove_var(key) };
}

/// Every store this test covers, as `(name, resolved path)`.
fn stores() -> Vec<(&'static str, PathBuf)> {
    vec![
        ("jobs", blut::paths::jobs_dir().unwrap()),
        (
            "cache",
            blut::framework::CacheHandle::default_global_path().unwrap(),
        ),
        ("registry", blut::registry_db::registry_db_path().unwrap()),
        ("catalog", blut::catalog::catalog_db_path().unwrap()),
        ("datasets", blut::datasets_db::registry_path().unwrap()),
        ("policy", blut::policy::policy_path().unwrap()),
        ("footprints", blut::config::footprint_store_path()),
        ("backend registry", blut::config::registry_path()),
        (
            "recipes",
            blut::recipes::declarative::user_recipes_dir().unwrap(),
        ),
        ("sla", blut::sla::default_sla_path()),
        ("cost", blut::cost::default_ledger_path()),
        ("budget", blut::cost::default_cap_path()),
        ("events", blut::trigger::spool_dir("t")),
    ]
}

#[test]
fn the_data_dir_isolates_every_store_and_unset_uses_the_xdg_defaults() {
    let td = tempfile::tempdir().unwrap();
    let home = td.path().join("home");
    for key in STORE_VARS {
        unset(key);
    }
    set("HOME", &home);
    set("XDG_DATA_HOME", &home.join(".local/share"));
    set("XDG_CONFIG_HOME", &home.join(".config"));
    set("XDG_STATE_HOME", &home.join(".local/state"));
    set("XDG_CACHE_HOME", &home.join(".cache"));

    // Unset, on a fresh home: the XDG defaults under `blut/`. Only on Linux:
    // there the defaults follow the XDG variables, which this test points
    // into its temp dir; macOS and Windows have fixed folders.
    let linux = cfg!(target_os = "linux");
    let expected_new: Vec<(&str, PathBuf)> = vec![
        ("jobs", home.join(".local/share/blut/train-jobs")),
        ("cache", home.join(".cache/blut/train-cache")),
        ("registry", home.join(".local/share/blut/registry.db")),
        ("catalog", home.join(".local/share/blut/catalog.db")),
        ("datasets", home.join(".local/share/blut/datasets.db")),
        ("policy", home.join(".config/blut/train-policy.toml")),
        ("footprints", home.join(".config/blut/footprints.json")),
        ("backend registry", home.join(".config/blut/registry.yaml")),
        ("recipes", home.join(".config/blut/recipes")),
        ("sla", home.join(".local/state/blut/sla.jsonl")),
        ("cost", home.join(".local/share/blut/cost.jsonl")),
        ("budget", home.join(".config/blut/budget.toml")),
        ("events", home.join(".local/state/blut/events/t")),
    ];
    if linux {
        assert_eq!(stores(), expected_new);
        assert!(blut::paths::migration_plan().is_empty());
    }

    // A pre-0.4 store stays in use while the new location is absent...
    let old_jobs = home.join(".local/share/lamu/train-jobs");
    let old_registry = home.join(".blut/registry.db");
    let old_datasets = home.join(".local/share/lamu/conversations.db");
    std::fs::create_dir_all(old_jobs.join("job-1")).unwrap();
    std::fs::write(old_jobs.join("job-1/status.jsonl"), "{}\n").unwrap();
    std::fs::create_dir_all(old_registry.parent().unwrap()).unwrap();
    std::fs::write(&old_registry, "not empty").unwrap();
    std::fs::write(home.join(".blut/registry.db-wal"), "log").unwrap();
    std::fs::write(&old_datasets, "lamu's").unwrap();
    if linux {
        assert_eq!(blut::paths::jobs_dir().unwrap(), old_jobs);
        assert_eq!(blut::registry_db::registry_db_path().unwrap(), old_registry);
        assert_eq!(blut::datasets_db::registry_path().unwrap(), old_datasets);
        // ...and the plan names it; LAMU's shared database is kept, not moved.
        let plan = blut::paths::migration_plan();
        let moves: Vec<_> = plan
            .moves
            .iter()
            .map(|m| (m.store, m.from.clone()))
            .collect();
        assert_eq!(
            moves,
            vec![
                (blut::paths::Store::Jobs, old_jobs.clone()),
                (blut::paths::Store::Registry, old_registry.clone()),
            ]
        );
        assert_eq!(plan.kept.len(), 1);
        assert_eq!(plan.kept[0].at, old_datasets);
        // Migrating moves each store (a database with its log) and the new
        // location is used from then on.
        for (m, outcome) in blut::paths::migrate(&plan) {
            assert_eq!(outcome, blut::paths::MoveOutcome::Moved, "{m:?}");
        }
        assert_eq!(blut::paths::jobs_dir().unwrap(), expected_new[0].1);
        assert!(expected_new[0].1.join("job-1/status.jsonl").is_file());
        assert_eq!(
            blut::registry_db::registry_db_path().unwrap(),
            expected_new[2].1
        );
        assert!(home.join(".local/share/blut/registry.db-wal").is_file());
        assert!(!old_registry.exists() && !old_jobs.exists());
        assert!(old_datasets.is_file(), "LAMU's database is never moved");
        assert!(blut::paths::migration_plan().is_empty());
    }

    // Set: everything under the root, nothing under HOME.
    let root = td.path().join("install-a");
    set("LAMU_TRAIN_DATA_DIR", &root);
    for (name, path) in stores() {
        assert!(
            path.starts_with(&root),
            "{name} resolved to {} outside the data dir",
            path.display()
        );
    }
    assert_eq!(blut::paths::data_dir().unwrap(), root);

    // An explicit per-store variable still wins over the root.
    let explicit = td.path().join("elsewhere/registry.db");
    set("BLUT_REGISTRY_DB", &explicit);
    assert_eq!(blut::registry_db::registry_db_path().unwrap(), explicit);
    unset("BLUT_REGISTRY_DB");

    // A second root is a second install: no path is shared.
    let first: Vec<PathBuf> = stores().into_iter().map(|(_, p)| p).collect();
    set("LAMU_TRAIN_DATA_DIR", &td.path().join("install-b"));
    let second: Vec<PathBuf> = stores().into_iter().map(|(_, p)| p).collect();
    assert!(first.iter().all(|p| !second.contains(p)));
}
