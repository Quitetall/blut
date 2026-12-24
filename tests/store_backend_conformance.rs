// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Store backends against the conformance suite, and `BLUT_REMOTE_CACHE`
//! dispatch to a registered backend (#143, P143-cache), through the public
//! API.
//!
//! The suite passes for the built-in local directory backend (a path and a
//! `file://` URL), for the object store's filesystem tier, and for an
//! in-memory backend that stores raw bytes with no integrity checks of its
//! own. It fails for backends that break the contract, so it can fail.

mod support;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};

use blut::framework::object_store::BlockingObjectStore;
use blut::framework::store_backend::conformance::run_conformance;
use blut::framework::store_backend::{LocalDirBackend, RemoteTier, StoreBackend};

/// One test at a time: the CLI case changes the environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

// ── An in-memory backend, with optional contract breaks ────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Flaw {
    #[default]
    None,
    /// `put_if_absent` replaces whatever is there and always reports storing.
    Overwrites,
    /// Every prefix shares one map.
    IgnoresPrefix,
}

#[derive(Debug, Default)]
struct MemoryTier {
    objects: Mutex<BTreeMap<String, Vec<u8>>>,
    flaw: Flaw,
}

impl RemoteTier for MemoryTier {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        Ok(self.objects.lock().unwrap().get(key).cloned())
    }
    fn put_if_absent(&self, key: &str, bytes: &[u8]) -> std::io::Result<bool> {
        let mut objects = self.objects.lock().unwrap();
        if self.flaw == Flaw::Overwrites {
            objects.insert(key.to_string(), bytes.to_vec());
            return Ok(true);
        }
        if objects.contains_key(key) {
            return Ok(false);
        }
        objects.insert(key.to_string(), bytes.to_vec());
        Ok(true)
    }
    fn exists(&self, key: &str) -> std::io::Result<bool> {
        Ok(self.objects.lock().unwrap().contains_key(key))
    }
    fn delete(&self, key: &str) -> std::io::Result<bool> {
        Ok(self.objects.lock().unwrap().remove(key).is_some())
    }
    fn list_prefix(&self, prefix: &str) -> std::io::Result<Vec<String>> {
        Ok(self
            .objects
            .lock()
            .unwrap()
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect())
    }
}

/// Serves `mem://<name>`. Tiers live as long as the backend's shared map, so
/// two registries built from one map see the same store.
#[derive(Clone, Default)]
struct MemoryBackend {
    tiers: Arc<Mutex<HashMap<String, Arc<MemoryTier>>>>,
    opened: Arc<Mutex<Vec<(String, String)>>>,
    flaw: Flaw,
}

impl StoreBackend for MemoryBackend {
    fn scheme(&self) -> &str {
        "mem"
    }
    fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
        self.opened
            .lock()
            .unwrap()
            .push((location.to_string(), prefix.to_string()));
        let name = match self.flaw {
            Flaw::IgnoresPrefix => location.to_string(),
            _ => format!("{location}/{prefix}"),
        };
        let tier = self
            .tiers
            .lock()
            .unwrap()
            .entry(name)
            .or_insert_with(|| {
                Arc::new(MemoryTier {
                    objects: Mutex::default(),
                    flaw: self.flaw,
                })
            })
            .clone();
        Ok(tier)
    }
}

/// The object store's filesystem tier, opened directly rather than through
/// the local directory backend.
struct ObjectStoreDir;

impl StoreBackend for ObjectStoreDir {
    fn scheme(&self) -> &str {
        "objstore"
    }
    fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
        let root = location.strip_prefix("objstore://").unwrap_or(location);
        Ok(Arc::new(BlockingObjectStore::filesystem(
            Path::new(root).join(prefix),
        )))
    }
}

/// A `file://` URL for `path`, percent-encoding what a URL path cannot hold.
fn file_url(path: &Path) -> String {
    let text = path.to_str().expect("a UTF-8 temp path");
    let mut encoded = String::new();
    for c in text.chars() {
        match c {
            ' ' | '%' | '#' | '?' => encoded.push_str(&format!("%{:02X}", c as u32)),
            c => encoded.push(c),
        }
    }
    if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    }
}

// ── Conformance ────────────────────────────────────────────────────────

#[test]
fn the_local_dir_backend_conforms_with_a_path() {
    let _g = lock();
    let td = tempfile::tempdir().unwrap();
    run_conformance(&LocalDirBackend::new(), td.path().to_str().unwrap()).unwrap();
}

#[test]
fn the_local_dir_backend_conforms_with_a_file_url() {
    let _g = lock();
    let td = tempfile::tempdir().unwrap();
    let location = file_url(td.path());
    run_conformance(&LocalDirBackend::new(), &location).unwrap();
    assert!(
        std::fs::read_dir(td.path()).unwrap().next().is_some(),
        "{location} wrote under the directory it names"
    );
}

#[test]
fn the_object_store_filesystem_tier_conforms() {
    let _g = lock();
    let td = tempfile::tempdir().unwrap();
    run_conformance(
        &ObjectStoreDir,
        &format!("objstore://{}", td.path().display()),
    )
    .unwrap();
}

#[test]
fn a_raw_in_memory_backend_conforms() {
    let _g = lock();
    run_conformance(&MemoryBackend::default(), "mem://conformance").unwrap();
}

#[test]
fn the_suite_fails_a_backend_that_breaks_the_contract() {
    let _g = lock();
    for (flaw, expected) in [
        (Flaw::Overwrites, "put_if_absent"),
        (Flaw::IgnoresPrefix, "list_prefix"),
    ] {
        let backend = MemoryBackend {
            flaw,
            ..MemoryBackend::default()
        };
        let error = run_conformance(&backend, "mem://broken")
            .expect_err(&format!("a backend that {flaw:?} must fail"));
        assert!(error.contains(expected), "{flaw:?}: {error}");
    }
}

// ── BLUT_REMOTE_CACHE dispatch ─────────────────────────────────────────

/// Points every BLUT state directory into a temp dir while held, and names
/// the remote cache.
#[cfg(unix)]
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(unix)]
impl Sandbox {
    fn new(remote_cache: &str) -> Self {
        let lock = lock();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
            ("BLUT_REMOTE_CACHE", remote_cache.into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn jobs(&self) -> Vec<std::path::PathBuf> {
        let mut jobs: Vec<std::path::PathBuf> = std::fs::read_dir(self.path().join("jobs"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        jobs.sort();
        jobs
    }
}

#[cfg(unix)]
impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

#[cfg(unix)]
mod dispatch {
    use super::*;
    use async_trait::async_trait;
    use blut::framework::artifact::{Artifact, ContentHash};
    use blut::framework::cookbook::{Catalog, Cookbook};
    use blut::framework::error::StageError;
    use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
    use blut::framework::resource::Resource;
    use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
    use blut::recipes::recipe::RecipeDef;
    use serde::{Deserialize, Serialize};
    use std::sync::atomic::{AtomicU32, Ordering};

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Tag(u32);

    impl Artifact for Tag {
        const KIND: &'static str = "store-backend-conformance.tag";
        const SCHEMA: u32 = 1;
        const INLINE: bool = true;
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&self.0.to_le_bytes())
        }
        fn primary_path(&self) -> &Path {
            Path::new("")
        }
        fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
            Ok(self.content_hash())
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    struct TagArgs {
        #[serde(default)]
        value: u32,
    }

    static RUNS: AtomicU32 = AtomicU32::new(0);

    struct Source;
    #[async_trait]
    impl Stage for Source {
        const NAME: &'static str = "sbc_source";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        type Input = ();
        type Output = Tag;
        type Args = TagArgs;
        async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
            RUNS.fetch_add(1, Ordering::SeqCst);
            Ok(Tag(args.value))
        }
    }

    struct DispatchCookbook;

    impl Cookbook for DispatchCookbook {
        fn name(&self) -> &'static str {
            "store-backend-dispatch"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            &[]
        }
        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            static STAGES: &[(&str, ErasedStageCtor)] = &[("sbc_source", || Arc::new(Source))];
            STAGES
        }
    }

    fn registry(backend: Option<&MemoryBackend>) -> Catalog {
        let mut registry = Catalog::new();
        registry.register(Box::new(DispatchCookbook));
        if let Some(backend) = backend {
            registry.register_store_backend(Box::new(backend.clone()));
        }
        registry
    }

    /// `blut plan run` of a one-node plan.
    async fn plan_run(sandbox: &Sandbox, registry: Catalog) {
        let plan = PlanSpec {
            name: "dispatch".into(),
            nodes: vec![SpecNode::new(
                "sbc_source",
                serde_json::json!({ "value": 7 }),
            )],
            edges: Vec::new(),
            expansions: Vec::new(),
            condition_gates: Vec::new(),
            version: PLAN_SPEC_VERSION,
        };
        let spec_path = sandbox.path().join("dispatch.json");
        std::fs::write(&spec_path, serde_json::to_vec(&plan).unwrap()).unwrap();
        blut::cli::run_from(
            registry,
            [
                "blut".into(),
                "plan".into(),
                "run".into(),
                spec_path.into_os_string(),
            ],
        )
        .await
        .expect("plan run succeeds");
    }

    fn skip_tiers(job: &Path) -> Vec<String> {
        std::fs::read_to_string(job.join("status.jsonl"))
            .unwrap()
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter(|line| line["kind"] == "stage_skipped")
            .map(|line| line["tier"].as_str().unwrap_or("<none>").to_string())
            .collect()
    }

    /// The second of two jobs hits the tier the registered backend opened.
    #[tokio::test]
    async fn a_registered_backend_serves_its_scheme() {
        let sandbox = Sandbox::new("mem://shared");
        // An Open launch (the remote tier is only an Open one's): it reads
        // nothing but the checkout it is launched from (its project label).
        support::custody::declare_open_roots(sandbox.path(), &[support::custody::checkout()]);
        let backend = MemoryBackend::default();
        RUNS.store(0, Ordering::SeqCst);
        plan_run(&sandbox, registry(Some(&backend))).await;
        plan_run(&sandbox, registry(Some(&backend))).await;

        assert_eq!(RUNS.load(Ordering::SeqCst), 1, "the second job hit");
        let jobs = sandbox.jobs();
        assert_eq!(jobs.len(), 2, "{jobs:?}");
        let tiers: Vec<Vec<String>> = jobs.iter().map(|job| skip_tiers(job)).collect();
        assert!(
            tiers.contains(&Vec::new()) && tiers.contains(&vec!["remote".to_string()]),
            "{tiers:?}"
        );
        // An Open launch opens the tier at its Open partition
        // (docs/EXPORT_BOUNDARY.md §10).
        let opened = backend.opened.lock().unwrap().clone();
        let partition = "cache/custody-v2/open".to_string();
        assert_eq!(
            opened,
            vec![
                ("mem://shared".to_string(), partition.clone()),
                ("mem://shared".to_string(), partition)
            ]
        );
        let tiers = backend.tiers.lock().unwrap();
        let tier = tiers
            .get("mem://shared/cache/custody-v2/open")
            .expect("the tier");
        assert!(
            !tier.list_prefix("v1/artifacts/").unwrap().is_empty(),
            "outputs were written through to it"
        );
    }

    /// Without a registered backend, an unknown scheme is refused before any
    /// node runs; a plain directory still works.
    #[tokio::test]
    async fn an_unregistered_scheme_is_refused_and_a_directory_still_works() {
        {
            let sandbox = Sandbox::new("mem://shared");
            // The tier is opened only for an Open launch.
            support::custody::declare_open_roots(sandbox.path(), &[support::custody::checkout()]);
            RUNS.store(0, Ordering::SeqCst);
            let plan = PlanSpec {
                name: "refused".into(),
                nodes: vec![SpecNode::new(
                    "sbc_source",
                    serde_json::json!({ "value": 8 }),
                )],
                edges: Vec::new(),
                expansions: Vec::new(),
                condition_gates: Vec::new(),
                version: PLAN_SPEC_VERSION,
            };
            let spec_path = sandbox.path().join("refused.json");
            std::fs::write(&spec_path, serde_json::to_vec(&plan).unwrap()).unwrap();
            let error = blut::cli::run_from(
                registry(None),
                [
                    "blut".into(),
                    "plan".into(),
                    "run".into(),
                    spec_path.into_os_string(),
                ],
            )
            .await
            .expect_err("no backend serves mem://");
            assert!(
                format!("{error:#}").contains("BLUT_REMOTE_CACHE"),
                "{error:#}"
            );
            assert_eq!(RUNS.load(Ordering::SeqCst), 0);
        }

        let remote = tempfile::tempdir().unwrap();
        let sandbox = Sandbox::new(remote.path().to_str().unwrap());
        // An Open launch (the remote tier is only an Open one's): it reads
        // nothing but the checkout it is launched from (its project label).
        support::custody::declare_open_roots(sandbox.path(), &[support::custody::checkout()]);
        RUNS.store(0, Ordering::SeqCst);
        plan_run(&sandbox, registry(None)).await;
        plan_run(&sandbox, registry(None)).await;
        assert_eq!(RUNS.load(Ordering::SeqCst), 1, "the second job hit");
        assert!(remote.path().join("cache/custody-v2/open/v1").is_dir());
    }
}
