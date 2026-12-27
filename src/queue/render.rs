// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Text forms of a [`QueueSnapshot`] (#145): the table `blut queue status`
//! prints and the frame `blut queue view` redraws. Pure: no I/O and no
//! clock; elapsed times are measured to the snapshot's own time.
//!
//! Each job is one row (its id, name, state, time since submission, finish
//! estimate and queue class) followed by one row per node (index and label,
//! state with its queue position, hold reasons, elapsed time, duration
//! estimate, and needs with the granted GPUs and the observed usage).

use std::time::Duration;

use blut_types::queue::{JobQueueState, NodeQueueState, QueueJob, QueueNode, QueueSnapshot};

/// The column headers of [`rows`], in order.
pub const COLUMNS: [&str; 7] = [
    "JOB",
    "NODE",
    "STATE",
    "HELD BY",
    "ELAPSED",
    "ESTIMATE",
    "RESOURCES",
];

/// The last line of a [`frame`]: the view itself never pauses or cancels.
pub const FOOTER: &str =
    "Pause or cancel from a shell: `blut pause <job> [--node N]`, `blut cancel <job>`.";

/// The snake_case name of a node state, as in the JSON form.
pub fn node_state_name(state: NodeQueueState) -> &'static str {
    match state {
        NodeQueueState::Pending => "pending",
        NodeQueueState::Queued => "queued",
        NodeQueueState::Held => "held",
        NodeQueueState::Running => "running",
        NodeQueueState::Paused => "paused",
        NodeQueueState::Done => "done",
        NodeQueueState::Failed => "failed",
        NodeQueueState::Skipped => "skipped",
        NodeQueueState::UpstreamFailed => "upstream_failed",
        NodeQueueState::Cancelled => "cancelled",
        _ => "unknown",
    }
}

/// The snake_case name of a job state, as in the JSON form.
pub fn job_state_name(state: JobQueueState) -> &'static str {
    match state {
        JobQueueState::Queued => "queued",
        JobQueueState::Running => "running",
        JobQueueState::Paused => "paused",
        JobQueueState::Done => "done",
        JobQueueState::Failed => "failed",
        JobQueueState::Cancelled => "cancelled",
        _ => "unknown",
    }
}

/// A duration as `42s`, `5m07s`, `2h03m` or `3d04h`.
pub fn elapsed(ms: u64) -> String {
    let secs = ms / 1000;
    match secs {
        0..60 => format!("{secs}s"),
        60..3_600 => format!("{}m{:02}s", secs / 60, secs % 60),
        3_600..86_400 => format!("{}h{:02}m", secs / 3_600, secs % 3_600 / 60),
        _ => format!("{}d{:02}h", secs / 86_400, secs % 86_400 / 3_600),
    }
}

/// A byte count in binary units: `512K`, `3.5M`, `12.0G`.
fn bytes(n: u64) -> String {
    const KIB: f64 = 1024.0;
    let v = n as f64;
    if v >= KIB * KIB * KIB {
        format!("{:.1}G", v / (KIB * KIB * KIB))
    } else if v >= KIB * KIB {
        format!("{:.1}M", v / (KIB * KIB))
    } else if v >= KIB {
        format!("{:.0}K", v / KIB)
    } else {
        format!("{n}B")
    }
}

/// The table cells: one row per job, then one per node of that job.
pub fn rows(snap: &QueueSnapshot) -> Vec<[String; 7]> {
    let mut out = Vec::new();
    for job in &snap.jobs {
        out.push(job_row(job, snap.generated_unix_ms));
        for node in &job.nodes {
            out.push(node_row(node));
        }
    }
    out
}

fn job_row(job: &QueueJob, now_ms: u64) -> [String; 7] {
    let live = matches!(
        job.state,
        JobQueueState::Queued | JobQueueState::Running | JobQueueState::Paused
    );
    let since = job
        .submitted_unix_ms
        .filter(|_| live)
        .map(|at| elapsed(now_ms.saturating_sub(at)))
        .unwrap_or_else(|| "-".into());
    let finish = match job.estimate_finish_unix_ms {
        Some(at) => format!(
            "finish in {}{}",
            elapsed(at.saturating_sub(now_ms)),
            if job.estimate_is_lower_bound {
                " or later"
            } else {
                ""
            }
        ),
        None => "-".into(),
    };
    [
        job.job_id.clone(),
        job.name.clone().unwrap_or_else(|| "-".into()),
        job_state_name(job.state).into(),
        "-".into(),
        since,
        finish,
        format!("class={}", job.class),
    ]
}

fn node_row(node: &QueueNode) -> [String; 7] {
    let name = node.label.as_deref().unwrap_or(&node.stage);
    let mut state = node_state_name(node.state).to_string();
    if let Some(place) = node.queue_position {
        state.push_str(&format!(" #{place}"));
    }
    let held_by = if node.held_by.is_empty() {
        "-".to_string()
    } else {
        node.held_by
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    };
    [
        String::new(),
        format!("{} {name}", node.idx),
        state,
        held_by,
        node.elapsed_ms.map(elapsed).unwrap_or_else(|| "-".into()),
        node.estimate.to_string(),
        resources(node),
    ]
}

/// Declared needs, then the granted GPU devices, then the observed usage.
fn resources(node: &QueueNode) -> String {
    let mut parts = Vec::new();
    if let Some(needs) = &node.needs {
        parts.push(needs.to_string());
    }
    if let Some(grant) = &node.granted
        && !grant.gpu_devices.is_empty()
    {
        let devices: Vec<String> = grant.gpu_devices.iter().map(u32::to_string).collect();
        parts.push(format!("gpu#{}", devices.join(",")));
    }
    if let Some(seen) = &node.observed {
        let mut used = Vec::new();
        if let Some(cpu) = seen.cpu_pct {
            used.push(format!("cpu={cpu:.0}%"));
        }
        if let Some(rss) = seen.rss_bytes {
            used.push(format!("rss={}", bytes(rss)));
        }
        if let Some(mib) = seen.gpu_mem_mib {
            used.push(format!("vram={mib}MiB"));
        }
        if !used.is_empty() {
            parts.push(format!("used {}", used.join(",")));
        }
    }
    if parts.is_empty() {
        "-".into()
    } else {
        parts.join(" ")
    }
}

/// Left-aligned columns two spaces apart, trailing spaces trimmed.
fn align(header: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        let mut text = String::new();
        for (i, (cell, w)) in cells.iter().zip(&widths).enumerate() {
            if i > 0 {
                text.push_str("  ");
            }
            text.push_str(cell);
            let pad = w.saturating_sub(cell.chars().count());
            text.extend(std::iter::repeat_n(' ', pad));
        }
        format!("{}\n", text.trim_end())
    };
    let mut out = line(header.to_vec());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

/// What `blut queue status` prints: the job and node table, then the pools.
pub fn table(snap: &QueueSnapshot) -> String {
    let mut out = if snap.jobs.is_empty() {
        "no jobs in the queue\n".to_string()
    } else {
        let rows: Vec<Vec<String>> = rows(snap).into_iter().map(Vec::from).collect();
        align(&COLUMNS, &rows)
    };
    if !snap.pools.is_empty() {
        let rows: Vec<Vec<String>> = snap
            .pools
            .iter()
            .map(|p| {
                vec![
                    p.name.clone(),
                    p.capacity.to_string(),
                    p.used.to_string(),
                    p.legacy_used.to_string(),
                    p.capacity
                        .saturating_sub(p.used)
                        .saturating_sub(p.legacy_used)
                        .to_string(),
                ]
            })
            .collect();
        out.push('\n');
        out.push_str(&align(&["POOL", "SLOTS", "USED", "LEGACY", "FREE"], &rows));
    }
    out
}

/// The heading of [`outside_table`].
pub const OUTSIDE_HEADING: &str = "outside (slot wrappers; read-only, not scheduled by blut)";

/// The column headers of [`outside_rows`], in order.
pub const OUTSIDE_COLUMNS: [&str; 7] = [
    "POOL", "STATE", "WAITED", "RAN", "PID", "SESSION", "COMMAND",
];

/// The cells of the outside jobs (`super::outside`), at `now_ms`: one row
/// each. A local view's only: these never join a snapshot or an export.
pub fn outside_rows(jobs: &[super::outside::OutsideJob], now_ms: u64) -> Vec<[String; 7]> {
    let time = |ms: Option<u64>| ms.map(elapsed).unwrap_or_else(|| "-".into());
    jobs.iter()
        .map(|j| {
            let mut state = j.state.word().to_string();
            if let Some(code) = j.exit_code {
                state.push_str(&format!(" ({code})"));
            }
            [
                j.pool.clone(),
                state,
                time(j.waited_ms(now_ms)),
                time(j.ran_ms(now_ms)),
                j.pid.to_string(),
                j.session.clone().unwrap_or_else(|| "-".into()),
                j.command.clone().unwrap_or_else(|| "-".into()),
            ]
        })
        .collect()
}

/// The outside jobs as `blut queue status` and `view` print them, under
/// [`OUTSIDE_HEADING`]; empty when there are none.
pub fn outside_table(jobs: &[super::outside::OutsideJob], now_ms: u64) -> String {
    if jobs.is_empty() {
        return String::new();
    }
    let rows: Vec<Vec<String>> = outside_rows(jobs, now_ms)
        .into_iter()
        .map(Vec::from)
        .collect();
    format!("\n{OUTSIDE_HEADING}\n{}", align(&OUTSIDE_COLUMNS, &rows))
}

/// One frame of `blut queue view`: a heading naming the host, the snapshot
/// time and (when it redraws) the interval, then [`table`], then [`FOOTER`].
pub fn frame(snap: &QueueSnapshot, every: Option<Duration>) -> String {
    frame_with(snap, every, "")
}

/// [`frame`] with `local` (a local view's own lines, such as
/// [`outside_table`]) between the table and the footer.
pub fn frame_with(snap: &QueueSnapshot, every: Option<Duration>, local: &str) -> String {
    let at = i64::try_from(snap.generated_unix_ms)
        .ok()
        .and_then(|ms| jiff::Timestamp::from_millisecond(ms).ok())
        .map(|t| t.strftime("%Y-%m-%d %H:%M:%SZ").to_string())
        .unwrap_or_else(|| format!("@{}", snap.generated_unix_ms));
    let mut out = format!("blut queue on {} at {at}", snap.host);
    if let Some(every) = every {
        let every = if every.as_secs() == 0 || every.subsec_millis() != 0 {
            format!("{}ms", every.as_millis())
        } else {
            crate::human_duration::format_secs(every.as_secs())
        };
        out.push_str(&format!(" (every {every}; Ctrl-C to stop)"));
    }
    out.push_str("\n\n");
    out.push_str(&table(snap));
    out.push_str(local);
    out.push('\n');
    out.push_str(FOOTER);
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::{HoldKind, HoldReason, NodeResources, QueueClass, ResourceNeeds};
    use blut_types::queue::{Estimate, ObservedUsage, PoolUsage};

    #[test]
    fn elapsed_and_bytes_formats() {
        assert_eq!(elapsed(0), "0s");
        assert_eq!(elapsed(59_999), "59s");
        assert_eq!(elapsed(307_000), "5m07s");
        assert_eq!(elapsed(7_380_000), "2h03m");
        assert_eq!(elapsed(273_600_000), "3d04h");
        assert_eq!(bytes(512), "512B");
        assert_eq!(bytes(3 << 30), "3.0G");
        assert_eq!(bytes(3 << 19), "1.5M");
    }

    fn snapshot() -> QueueSnapshot {
        let mut held = QueueNode::new(1, "command", NodeQueueState::Held);
        held.label = Some("train".into());
        held.held_by = vec![
            HoldReason::new("gpu_trainer_resident", HoldKind::Ambient)
                .with_current(9800.0)
                .with_limit("<=", 6144.0)
                .with_unit("MiB"),
        ];
        held.queue_position = Some(1);
        held.elapsed_ms = Some(65_000);
        held.estimate = Estimate::no_history(0, 3);
        held.needs = Some(ResourceNeeds::new().with_cpu_millis(4000).with_gpu(1, 0));
        let mut running = QueueNode::new(0, "prep", NodeQueueState::Running);
        running.granted = Some(NodeResources::new().with_gpu_devices(vec![0, 1]));
        let mut seen = ObservedUsage::new(1);
        seen.rss_bytes = Some(3 << 30);
        seen.cpu_pct = Some(150.4);
        running.observed = Some(seen);
        running.estimate = Estimate::known(4, 120_000, 150_000, Some(30_000));
        let mut job = QueueJob::new("job-1", QueueClass::Ci, JobQueueState::Running);
        job.name = Some("nightly".into());
        job.submitted_unix_ms = Some(1_000);
        job.nodes = vec![running, held];
        let mut pool = PoolUsage::new("licence", 2);
        pool.used = 1;
        QueueSnapshot::empty("box", 601_000)
            .with_job(job)
            .with_pool(pool)
    }

    #[test]
    fn the_table_shows_one_row_per_job_and_node() {
        let expected = "\
JOB    NODE     STATE    HELD BY                                                   ELAPSED  ESTIMATE                     RESOURCES
job-1  nightly  running  -                                                         10m00s   -                            class=ci
       0 prep   running  -                                                         -        ~1m (4 samples)              gpu#0,1 used cpu=150%,rss=3.0G
       1 train  held #1  held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)  1m05s    no history (0 of 3 samples)  cpu=4,ram=0,gpu=1

POOL     SLOTS  USED  LEGACY  FREE
licence  2      1     0       1
";
        assert_eq!(table(&snapshot()), expected);
    }

    #[test]
    fn an_empty_queue_and_the_view_frame() {
        let empty = QueueSnapshot::empty("box", 1_796_119_200_000);
        assert_eq!(table(&empty), "no jobs in the queue\n");
        let frame = frame(&empty, Some(Duration::from_secs(2)));
        assert!(
            frame.starts_with(
                "blut queue on box at 2026-12-01 10:00:00Z (every 2s; Ctrl-C to stop)\n\n"
            ),
            "{frame}"
        );
        assert!(frame.ends_with(&format!("{FOOTER}\n")), "{frame}");
        assert!(FOOTER.contains("blut pause") && FOOTER.contains("blut cancel"));
        let fast = super::frame(&empty, Some(Duration::from_millis(500)));
        assert!(fast.contains("(every 500ms; Ctrl-C to stop)"), "{fast}");
        let once = super::frame(&empty, None);
        assert!(
            once.starts_with("blut queue on box at 2026-12-01 10:00:00Z\n\n"),
            "{once}"
        );
    }
}
