// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! GPU release by checkpoint-and-exit (docs/PARTICIPATION.md P7, PT-GPU).
//!
//! A frozen trainer keeps its VRAM, so presence never freezes GPU work.
//! Instead a GPU node that declares itself `preemptible` (a command node's
//! `preemptible = true`, which needs `checkpoint = true`) gives its GPU back:
//!
//! 1. The presence tick sees that the profile in force lets the node's class
//!    hold fewer GPUs than its live leases hold ([`pick`]), and writes a
//!    request, `preempt/<job>/<node>.json` in the admission state directory,
//!    for the newest preemptible leases until the rest fit.
//! 2. The launch process that runs the node polls for that request
//!    ([`wait_for_request`]). It sends the command SIGTERM, gives it the
//!    request's grace (`[presence] preempt_grace_secs`) to checkpoint
//!    (CONTRACT.md §5, §8) and exit, and kills it after that.
//! 3. The attempt ends with [`Preempted`]. The executor retries it without
//!    spending an attempt: the lease, and with it the GPU, is released and
//!    the node files a new ticket. The presence envelope holds that ticket
//!    while the profile still takes the GPU, and when the GPU is offered
//!    again the node runs from its checkpoint slot (`BLUT_RESUME=1`).
//!
//! A GPU node that does not declare it is refused by the ledger when a
//! switch between the profiles could take its class's GPUs ([`refusal`]):
//! it would otherwise keep the GPU through the switch or be killed without
//! a checkpoint.

use std::path::{Path, PathBuf};
use std::time::Duration;

use blut_types::admission::QueueClass;
use serde::{Deserialize, Serialize};

use super::queue_policy::Waiting;
use crate::config::broker::BrokerConfig;
use crate::config::broker::presence::{PresenceConfig, PresenceProfile};

/// The request directory, in the admission state directory.
pub(crate) const PREEMPT_DIR: &str = "preempt";
/// `schema` of a request file.
pub(crate) const REQUEST_SCHEMA: &str = "blut.preempt-request/v1";
/// How often a preemptible node looks for its request.
pub(crate) const POLL: Duration = Duration::from_millis(250);

/// `preempt/<job>/<node>.json`: the tick asks one node to give its GPU back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PreemptRequest {
    pub(crate) schema: String,
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    /// The lease the request was written for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) lease_id: Option<String>,
    pub(crate) requested_unix_ms: u64,
    /// How long the node has between SIGTERM and the kill.
    pub(crate) grace_ms: u64,
    /// The profile in force when the request was written.
    pub(crate) profile: String,
    /// Why, for status lines and `blut queue` readers.
    pub(crate) reason: String,
}

/// Whether `name` is safe as one path component.
fn safe_component(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\'])
}

/// Where the request of `job`/`node` lives under `dir`; `None` for a job id
/// that is not one path component.
pub(crate) fn request_path(dir: &Path, job: &str, node: u32) -> Option<PathBuf> {
    safe_component(job).then(|| dir.join(PREEMPT_DIR).join(job).join(format!("{node}.json")))
}

/// Write `req` atomically.
pub(crate) fn write_request(dir: &Path, req: &PreemptRequest) -> std::io::Result<()> {
    let path = request_path(dir, &req.job_id, req.node_idx)
        .ok_or_else(|| std::io::Error::other(format!("bad job id {:?}", req.job_id)))?;
    let parent = path.parent().expect("a request path has a parent");
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".{}.{}.tmp", req.node_idx, std::process::id()));
    let body = serde_json::to_vec_pretty(req).map_err(std::io::Error::other)?;
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, &path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// The request of `job`/`node`, when one is there and parses.
pub(crate) fn read_request(dir: &Path, job: &str, node: u32) -> Option<PreemptRequest> {
    let bytes = std::fs::read(request_path(dir, job, node)?).ok()?;
    serde_json::from_slice::<PreemptRequest>(&bytes)
        .ok()
        .filter(|r| r.schema == REQUEST_SCHEMA)
}

/// Remove the request of `job`/`node`, and the job's directory with its last
/// request.
pub(crate) fn remove_request(dir: &Path, job: &str, node: u32) {
    if let Some(path) = request_path(dir, job, node) {
        let _ = std::fs::remove_file(&path);
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir(parent);
        }
    }
}

/// Every request under `dir`, as `(job, node)`.
pub(crate) fn list_requests(dir: &Path) -> Vec<(String, u32)> {
    let Ok(jobs) = std::fs::read_dir(dir.join(PREEMPT_DIR)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for job in jobs.flatten() {
        let Some(job_id) = job.file_name().to_str().map(String::from) else {
            continue;
        };
        let Ok(nodes) = std::fs::read_dir(job.path()) else {
            continue;
        };
        for node in nodes.flatten() {
            if let Some(idx) = node
                .file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .and_then(|n| n.parse::<u32>().ok())
            {
                out.push((job_id.clone(), idx));
            }
        }
    }
    out.sort();
    out
}

// ── Which configurations take the GPU ───────────────────────────────────

/// `Some(limit)` as text, `None` as "no cap".
fn shown(limit: Option<u32>) -> String {
    limit.map_or_else(
        || "no GPU cap".to_string(),
        |n| format!("at most {n} GPU(s)"),
    )
}

/// Why a profile switch can take GPUs from `class` on a host with
/// `host_gpus` devices, or `None` when it cannot: presence is on and the two
/// profiles let the class hold different numbers of GPUs, so moving to the
/// lower one takes the difference back. A cap at or above the host's GPU
/// count caps nothing.
pub(crate) fn takes_gpu(cfg: &PresenceConfig, class: QueueClass, host_gpus: u32) -> Option<String> {
    if !cfg.is_enabled() || class == QueueClass::Interactive {
        return None;
    }
    let effective = |limit: Option<u32>| limit.filter(|&n| n < host_gpus);
    let present = effective(cfg.present.gpu_limit(class));
    let away = effective(cfg.away.gpu_limit(class));
    if present != away {
        return Some(format!(
            "[presence] lets {class} work hold {} while present and {} while away, so a \
             profile switch can take the GPU away",
            shown(present),
            shown(away)
        ));
    }
    // A trigger's profile (PT-GAME) is in force whatever the state.
    let (name, limit) = cfg
        .named
        .iter()
        .map(|(name, p)| (name, effective(p.gpu_limit(class))))
        .find(|(_, limit)| *limit != present)?;
    Some(format!(
        "[presence] lets {class} work hold {} under the {name} profile a trigger selects and \
         {} otherwise, so a trigger can take the GPU away",
        shown(limit),
        shown(present)
    ))
}

/// Why the ledger refuses `t` on a host with `host_gpus` devices, or
/// `None`: a top-level GPU node that is not preemptible, in a class whose
/// GPUs a profile switch can take.
pub(crate) fn refusal(cfg: &BrokerConfig, t: &Waiting, host_gpus: u32) -> Option<String> {
    if t.nested || t.needs.gpu.count == 0 || t.meta.preemptible {
        return None;
    }
    let why = takes_gpu(&cfg.presence, t.class, host_gpus)?;
    Some(format!(
        "refused: this node needs a GPU and is not preemptible; {why}. Declare the node \
         `preemptible = true` (with `checkpoint = true`) so BLUT can checkpoint it, requeue it \
         and resume it when the GPU is offered again, or run it in a class the profiles do \
         not cap (docs/HOST_SCHEDULING.md, PT-GPU)"
    ))
}

// ── Victims ─────────────────────────────────────────────────────────────

/// A live local GPU lease, as [`pick`] sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpuLease {
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    pub(crate) lease_id: Option<String>,
    pub(crate) class: QueueClass,
    /// GPU devices it holds.
    pub(crate) gpu: u32,
    pub(crate) preemptible: bool,
    /// When it was admitted (unix ms); 0 when unknown.
    pub(crate) admitted_ms: u64,
    /// It was asked to give its GPU back already and is releasing it.
    pub(crate) requested: bool,
}

/// What [`pick`] decided.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Pick {
    /// Indices into the leases: the nodes to ask now.
    pub(crate) victims: Vec<usize>,
    /// Caps still exceeded after every preemptible lease was taken, as text.
    pub(crate) stuck: Vec<String>,
}

/// Take the newest preemptible leases of `members` until at most `limit`
/// GPUs stay held. Leases already asked, or taken here, hold nothing.
fn fit(
    leases: &[GpuLease],
    members: &[usize],
    limit: u32,
    scope: &str,
    taken: &mut Vec<usize>,
    stuck: &mut Vec<String>,
) {
    let held = |taken: &Vec<usize>| -> u32 {
        members
            .iter()
            .filter(|&&i| !leases[i].requested && !taken.contains(&i))
            .map(|&i| leases[i].gpu)
            .sum()
    };
    let mut order: Vec<usize> = members
        .iter()
        .copied()
        .filter(|&i| leases[i].preemptible && !leases[i].requested)
        .collect();
    // Newest first, so the work that ran longest keeps its GPU; then by key,
    // so ties break the same way every tick.
    order.sort_by(|&a, &b| {
        (leases[b].admitted_ms, &leases[a].job_id, leases[a].node_idx).cmp(&(
            leases[a].admitted_ms,
            &leases[b].job_id,
            leases[b].node_idx,
        ))
    });
    let mut order = order.into_iter();
    while held(taken) > limit {
        match order.find(|i| !taken.contains(i)) {
            Some(i) => taken.push(i),
            None => {
                stuck.push(format!(
                    "{scope}: {} GPU(s) held, at most {limit} allowed, and no other node is \
                     preemptible",
                    held(taken)
                ));
                return;
            }
        }
    }
}

/// The leases the profile in force takes the GPU from: under the profile's
/// group GPU cap first, then under each class's own GPU cap.
pub(crate) fn pick(profile: &PresenceProfile, leases: &[GpuLease]) -> Pick {
    let mut taken = Vec::new();
    let mut stuck = Vec::new();
    let capped: Vec<usize> = (0..leases.len())
        .filter(|&i| leases[i].gpu > 0 && profile.caps_class(leases[i].class))
        .collect();
    if let Some(limit) = profile.caps.gpu {
        fit(
            leases,
            &capped,
            limit,
            "the profile",
            &mut taken,
            &mut stuck,
        );
    }
    for class in &profile.classes {
        let Some(limit) = profile.class_caps.get(class).and_then(|c| c.gpu) else {
            continue;
        };
        let members: Vec<usize> = capped
            .iter()
            .copied()
            .filter(|&i| leases[i].class == *class)
            .collect();
        fit(
            leases,
            &members,
            limit,
            &format!("{class} alone"),
            &mut taken,
            &mut stuck,
        );
    }
    Pick {
        victims: taken,
        stuck,
    }
}

// ── The running node's side ─────────────────────────────────────────────

/// The error a preempted attempt ends with. The executor retries it without
/// counting an attempt, and the retry waits in admission for the GPU.
#[derive(Debug, thiserror::Error)]
#[error("preempted: {detail}")]
pub struct Preempted {
    /// What took the GPU, and how the node stopped.
    pub detail: String,
}

/// Whether `err` is a preemption ([`Preempted`]).
pub(crate) fn is_preempted(err: &crate::framework::StageError) -> bool {
    matches!(err, crate::framework::StageError::Backend(e) if e.downcast_ref::<Preempted>().is_some())
}

/// Wait until the tick asks `job`/`node` to give its GPU back, and return
/// the request (consumed: the file is removed). Never returns without a
/// request; the caller races it against the command's exit.
pub(crate) async fn wait_for_request(dir: PathBuf, job: String, node: u32) -> PreemptRequest {
    loop {
        if let Some(req) = read_request(&dir, &job, node) {
            remove_request(&dir, &job, node);
            return req;
        }
        tokio::time::sleep(POLL).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::broker::presence::PresenceConfig;

    fn cfg(text: &str) -> PresenceConfig {
        PresenceConfig::from_toml(text).unwrap()
    }

    fn lease(job: &str, class: QueueClass, gpu: u32, preemptible: bool, at: u64) -> GpuLease {
        GpuLease {
            job_id: job.into(),
            node_idx: 0,
            lease_id: Some(format!("l-{job}")),
            class,
            gpu,
            preemptible,
            admitted_ms: at,
            requested: false,
        }
    }

    const PRESENT_NO_GPU: &str = "[profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n";

    #[test]
    fn a_switch_takes_the_gpu_only_when_the_profiles_differ() {
        let c = cfg(PRESENT_NO_GPU);
        let why = takes_gpu(&c, QueueClass::Batch, 1).expect("present 0, away uncapped");
        assert!(why.contains("at most 0 GPU(s) while present"), "{why}");
        assert!(why.contains("no GPU cap while away"), "{why}");
        assert_eq!(takes_gpu(&c, QueueClass::Ci, 1), None, "ci is not capped");
        assert_eq!(takes_gpu(&c, QueueClass::Interactive, 1), None);
        let same = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n\
             [profiles.away]\nclasses = [\"batch\"]\ngpu = 1\n");
        assert_eq!(takes_gpu(&same, QueueClass::Batch, 2), None);
        let sub = cfg("[profiles.present]\nclasses = [\"ci\", \"batch\"]\nbatch = { gpu = 0 }\n");
        assert!(takes_gpu(&sub, QueueClass::Batch, 1).is_some());
        assert_eq!(takes_gpu(&sub, QueueClass::Ci, 1), None);
        assert_eq!(
            takes_gpu(&PresenceConfig::default(), QueueClass::Batch, 1),
            None
        );
        // A cap at the host's GPU count takes nothing; below it, it does.
        let one = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n");
        assert_eq!(takes_gpu(&one, QueueClass::Batch, 1), None);
        assert!(takes_gpu(&one, QueueClass::Batch, 2).is_some());
        // A trigger's profile (PT-GAME) can take the GPU whatever the state.
        let game = cfg("[profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\
             [[triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n");
        let why = takes_gpu(&game, QueueClass::Batch, 1).expect("game takes the GPU");
        assert!(
            why.contains("under the game profile a trigger selects"),
            "{why}"
        );
        assert_eq!(takes_gpu(&game, QueueClass::Ci, 1), None, "game caps batch");
        let same = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n\
             [profiles.away]\nclasses = [\"batch\"]\ngpu = 0\n\
             [profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\
             [[triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n");
        assert_eq!(takes_gpu(&same, QueueClass::Batch, 1), None, "0 everywhere");
    }

    #[test]
    fn the_newest_preemptible_leases_give_their_gpu_back_until_the_rest_fit() {
        let c = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n");
        let leases = vec![
            lease("old", QueueClass::Batch, 1, true, 100),
            lease("new", QueueClass::Batch, 1, true, 300),
            lease("mid", QueueClass::Batch, 1, true, 200),
            lease("ci", QueueClass::Ci, 1, false, 400),
        ];
        let p = pick(&c.present, &leases);
        assert_eq!(p.victims, vec![1, 2], "newest first, ci is not capped");
        assert!(p.stuck.is_empty());
        // Under away nothing is capped.
        assert_eq!(pick(&c.away, &leases), Pick::default());
    }

    #[test]
    fn a_lease_already_asked_counts_as_released_and_is_not_asked_again() {
        let c = cfg(PRESENT_NO_GPU);
        let mut leases = vec![lease("a", QueueClass::Batch, 1, true, 1)];
        assert_eq!(pick(&c.present, &leases).victims, vec![0]);
        leases[0].requested = true;
        assert_eq!(pick(&c.present, &leases), Pick::default());
    }

    #[test]
    fn a_lease_that_is_not_preemptible_is_reported_not_taken() {
        let c = cfg(PRESENT_NO_GPU);
        let leases = vec![
            lease("keep", QueueClass::Batch, 1, false, 1),
            lease("go", QueueClass::Batch, 1, true, 0),
        ];
        let p = pick(&c.present, &leases);
        assert_eq!(p.victims, vec![1]);
        assert_eq!(p.stuck.len(), 1, "{p:?}");
        assert!(p.stuck[0].contains("no other node is preemptible"), "{p:?}");
    }

    #[test]
    fn a_class_cap_takes_only_that_class() {
        let c = cfg("[profiles.present]\nclasses = [\"ci\", \"batch\"]\nbatch = { gpu = 0 }\n");
        let leases = vec![
            lease("b", QueueClass::Batch, 1, true, 1),
            lease("c", QueueClass::Ci, 1, true, 2),
        ];
        assert_eq!(pick(&c.present, &leases).victims, vec![0]);
    }

    fn waiting(class: QueueClass, needs: &str, preemptible: bool) -> Waiting {
        let mut w = Waiting::new("t", class, needs.parse().unwrap(), 0);
        w.meta = blut_types::sched::TicketMeta::new().with_preemptible(preemptible);
        w
    }

    /// [`refusal`] on a host with one GPU.
    fn refusal_1(broker: &BrokerConfig, t: &Waiting) -> Option<String> {
        refusal(broker, t, 1)
    }

    #[test]
    fn only_a_gpu_node_that_is_not_preemptible_is_refused() {
        let broker = BrokerConfig {
            presence: cfg(PRESENT_NO_GPU),
            ..BrokerConfig::default()
        };
        let refused = refusal_1(&broker, &waiting(QueueClass::Batch, "gpu=1", false))
            .expect("a GPU batch node that is not preemptible");
        assert!(refused.contains("not preemptible"), "{refused}");
        assert!(refused.contains("preemptible = true"), "{refused}");
        assert_eq!(
            refusal_1(&broker, &waiting(QueueClass::Batch, "gpu=1", true)),
            None
        );
        assert_eq!(
            refusal_1(&broker, &waiting(QueueClass::Batch, "cpu=1", false)),
            None
        );
        assert_eq!(
            refusal_1(&broker, &waiting(QueueClass::Ci, "gpu=1", false)),
            None
        );
        let mut nested = waiting(QueueClass::Batch, "gpu=1", false);
        nested.nested = true;
        assert_eq!(refusal_1(&broker, &nested), None);
    }

    #[test]
    fn requests_round_trip_and_are_consumed() {
        let dir = tempfile::tempdir().unwrap();
        let req = PreemptRequest {
            schema: REQUEST_SCHEMA.into(),
            job_id: "j1".into(),
            node_idx: 2,
            lease_id: Some("l".into()),
            requested_unix_ms: 5,
            grace_ms: 1000,
            profile: "present".into(),
            reason: "r".into(),
        };
        write_request(dir.path(), &req).unwrap();
        assert_eq!(list_requests(dir.path()), vec![("j1".to_string(), 2)]);
        assert_eq!(read_request(dir.path(), "j1", 2), Some(req.clone()));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let got = rt.block_on(wait_for_request(dir.path().to_path_buf(), "j1".into(), 2));
        assert_eq!(got, req);
        assert!(list_requests(dir.path()).is_empty());
        assert_eq!(request_path(dir.path(), "../x", 0), None);
    }
}
