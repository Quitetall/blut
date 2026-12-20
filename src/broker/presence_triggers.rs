// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Interactive triggers (PT-GAME, docs/PARTICIPATION.md P6,
//! docs/HOST_SCHEDULING.md "PT-GAME"): something the owner does selects a
//! named participation profile, and the profile reverts when it ends.
//!
//! - The parsers behind the trigger metrics of [`super::rules::Metric`].
//!   The host readers live with the other host readers (the scope guard's
//!   allowlist): `probe::gamemode_clients` (Feral GameMode's `ClientCount`
//!   over D-Bus, through `busctl --user`), `probe::fullscreen_window` (the
//!   active X11 window's `_NET_WM_STATE`, through `xprop`),
//!   `probe::process_count` (a `/proc` scan) and `gpu::gpu_foreign_mib`
//!   (`nvidia-smi pmon`, without BLUT's own units). Each takes its program
//!   or directory from a test seam (`$BLUT_BUSCTL`, `$BLUT_XPROP`,
//!   `$BLUT_PROC_ROOT`; `nvidia-smi` is found on `PATH`), and none needs a
//!   new dependency.
//! - [`evaluate`] is pure: the readings of one presence tick, the previous
//!   [`TriggerHit`] and the configuration give the trigger in force. The
//!   presence step ([`super::presence::step`]) calls it, so triggers are read
//!   by the presence tick and nothing else runs (no daemon).

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::rules::Reading;
use crate::config::broker::presence::PresenceConfig;

/// `presence_trigger` in `events.jsonl`: a trigger started, changed or
/// ended (PT-GAME).
pub(crate) const EVENT_PRESENCE_TRIGGER: &str = "presence_trigger";

/// GameMode's bus name (also its object's interface) and object path.
pub(crate) const GAMEMODE: &str = "com.feralinteractive.GameMode";
pub(crate) const GAMEMODE_PATH: &str = "/com/feralinteractive/GameMode";

/// `comm` holds at most this many bytes of a process name.
const COMM_LEN: usize = 15;

// ── The trigger in force ────────────────────────────────────────────────

/// The trigger in force, as `presence.json` keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TriggerHit {
    /// The trigger's name.
    pub(crate) trigger: String,
    /// The profile it selects.
    pub(crate) profile: String,
    /// Since when it is in force (unix ms).
    pub(crate) since_unix_ms: u64,
    /// The last tick its source was active (unix ms).
    pub(crate) seen_unix_ms: u64,
    /// What made it active, or that it lingers.
    pub(crate) why: String,
}

/// A reading's value when it is a finite number.
fn number(reading: &Reading) -> Option<f64> {
    match reading {
        Reading::Value(v) if v.is_finite() => Some(*v),
        _ => None,
    }
}

/// The trigger in force after a tick at `now_ms`, given `readings`, one per
/// `cfg.triggers` entry in order: the first trigger whose reading is above
/// its threshold, else the previous one while it lingers (`linger_secs`
/// after its source was last active), else none. A reading that is missing
/// or failed is not active.
pub(crate) fn evaluate(
    prev: Option<&TriggerHit>,
    cfg: &PresenceConfig,
    readings: &[Reading],
    now_ms: u64,
) -> Option<TriggerHit> {
    for (trigger, reading) in cfg.triggers.iter().zip(readings) {
        let above = trigger.source.above();
        let Some(v) = number(reading).filter(|v| *v > above) else {
            continue;
        };
        let since = match prev {
            Some(p) if p.trigger == trigger.name && p.profile == trigger.profile => p.since_unix_ms,
            _ => now_ms,
        };
        return Some(TriggerHit {
            trigger: trigger.name.clone(),
            profile: trigger.profile.clone(),
            since_unix_ms: since,
            seen_unix_ms: now_ms,
            why: format!(
                "{}: {} = {} (above {})",
                trigger.name,
                trigger.source.metric().key(),
                v,
                above
            ),
        });
    }
    let prev = prev?;
    let trigger = cfg
        .triggers
        .iter()
        .find(|t| t.name == prev.trigger && t.profile == prev.profile)?;
    let until = prev
        .seen_unix_ms
        .saturating_add(trigger.linger_secs.saturating_mul(1000));
    (now_ms < until).then(|| TriggerHit {
        why: format!(
            "{} ended; lingers {}s more (linger_secs {})",
            trigger.name,
            until.saturating_sub(now_ms).div_ceil(1000),
            trigger.linger_secs
        ),
        ..prev.clone()
    })
}

// ── GameMode ────────────────────────────────────────────────────────────

/// Whether a failed `busctl` call means GameMode is simply not there.
pub fn gamemode_absent(why: &str) -> bool {
    [
        "not activatable",
        "was not provided by any",
        "ServiceUnknown",
        "not found",
        "Unknown object",
        "Unknown interface",
    ]
    .iter()
    .any(|s| why.contains(s))
}

/// The number of `busctl get-property` output for an integer property:
/// `i 2` (or `u 2`).
pub fn parse_busctl_int(out: &str) -> Reading {
    let mut fields = out.split_whitespace();
    let (Some(kind), Some(value), None) = (fields.next(), fields.next(), fields.next()) else {
        return Reading::error(format!("busctl printed `{}`, not one integer", out.trim()));
    };
    match (kind, value.parse::<i64>()) {
        ("i" | "u" | "x" | "t" | "n" | "q" | "y", Ok(n)) => Reading::Value(n as f64),
        _ => Reading::error(format!("busctl printed `{}`, not one integer", out.trim())),
    }
}

// ── Fullscreen ──────────────────────────────────────────────────────────

/// The active window's id from `xprop -root _NET_ACTIVE_WINDOW`
/// (`_NET_ACTIVE_WINDOW(WINDOW): window id # 0x4a00007`); `None` when no
/// window is active (`0x0`) or the property is not set.
pub fn parse_active_window(out: &str) -> Option<String> {
    let id = out.split('#').nth(1)?.split(',').next()?.trim();
    let hex = id.strip_prefix("0x")?;
    let n = u64::from_str_radix(hex, 16).ok()?;
    (n != 0).then(|| id.to_string())
}

/// Whether `xprop -id W _NET_WM_STATE` lists `_NET_WM_STATE_FULLSCREEN`.
pub fn parse_fullscreen(out: &str) -> bool {
    out.split(['=', ',', ' ', '\n'])
        .any(|atom| atom.trim() == "_NET_WM_STATE_FULLSCREEN")
}

// ── Processes ───────────────────────────────────────────────────────────

/// The last part of `argv[0]` of a `/proc/<pid>/cmdline`, split on `/` and
/// `\` (a Wine path).
pub fn argv0_name(cmdline: &[u8]) -> Option<String> {
    let argv0 = cmdline.split(|b| *b == 0).next()?;
    let argv0 = String::from_utf8_lossy(argv0);
    let name = argv0.rsplit(['/', '\\']).next()?.trim();
    (!name.is_empty()).then(|| name.to_string())
}

/// Whether a process with `comm` and `argv0` is called `name`.
pub fn process_matches(name: &str, comm: &str, argv0: Option<&str>) -> bool {
    if comm == name || argv0 == Some(name) {
        return true;
    }
    name.len() > COMM_LEN && name.get(..COMM_LEN) == Some(comm)
}

// ── Foreign GPU use ─────────────────────────────────────────────────────

/// Whether the `/proc/<pid>/cgroup` text names a unit or slice of BLUT's
/// (`blut-<job>-<node>.service`, `blut-ci.slice`).
pub fn blut_cgroup(cgroup: &str) -> bool {
    cgroup
        .lines()
        .filter_map(|l| l.rsplit(':').next())
        .flat_map(|path| path.split('/'))
        .any(|part| part.starts_with("blut-") || part.starts_with("blut."))
}

/// One process row of `nvidia-smi pmon -s m`: pid, frame-buffer MiB and the
/// command name.
#[derive(Debug, Clone, PartialEq)]
pub struct PmonRow {
    /// The process id.
    pub pid: u32,
    /// GPU memory, MiB.
    pub fb_mib: f64,
    /// The command name as pmon prints it (clipped).
    pub command: String,
}

/// The process rows of `nvidia-smi pmon -c 1 -s m`. Columns: gpu, pid, type,
/// fb, then (newer drivers) ccpm, then the command; `#` lines are headers
/// and `-` means no value, so rows without a pid or fb are skipped.
pub fn parse_pmon(out: &str) -> Vec<PmonRow> {
    let mut rows = Vec::new();
    for line in out.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 5 || fields[0].starts_with('#') {
            continue;
        }
        let (Ok(pid), Ok(fb)) = (fields[1].parse::<u32>(), fields[3].parse::<f64>()) else {
            continue;
        };
        rows.push(PmonRow {
            pid,
            fb_mib: fb,
            command: fields[fields.len() - 1].to_string(),
        });
    }
    rows
}

/// The largest GPU memory, MiB, of the `rows` BLUT did not launch: a row
/// whose cgroup (under `proc`) names a BLUT unit or slice is BLUT's, and a
/// row named in `ignore` (by pmon's name or `comm`) never counts. 0 when
/// none is left.
pub fn largest_foreign(rows: &[PmonRow], ignore: &[String], proc: &Path) -> f64 {
    let mut largest = 0.0_f64;
    for row in rows {
        let dir = proc.join(row.pid.to_string());
        let cgroup = std::fs::read_to_string(dir.join("cgroup")).unwrap_or_default();
        if blut_cgroup(&cgroup) {
            continue;
        }
        let comm = std::fs::read_to_string(dir.join("comm")).unwrap_or_default();
        let comm = comm.trim_end_matches('\n');
        let ignored = ignore
            .iter()
            .any(|n| n == &row.command || process_matches(n, comm, None));
        if !ignored {
            largest = largest.max(row.fb_mib);
        }
    }
    largest
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_800_000_000_000;

    fn cfg(text: &str) -> PresenceConfig {
        PresenceConfig::from_toml(&format!("tick_secs = 10\n{text}")).unwrap()
    }

    const TWO: &str = r#"
[freeze]
classes = ["batch"]

[profiles.game]
classes = ["ci", "batch"]
cpu = "10%"
gpu = false
freeze_batch = true

[profiles.gpu-busy]
classes = ["batch"]
gpu = false

[[triggers]]
source = "gamemode"
profile = "game"
linger_secs = 30

[[triggers]]
source = "gpu_foreign"
above_mib = 2048
ignore = ["kwin_wayland"]
profile = "gpu-busy"
"#;

    #[test]
    fn the_first_active_trigger_wins_and_lingers_then_reverts() {
        let c = cfg(TWO);
        let none = [Reading::Value(0.0), Reading::Value(100.0)];
        assert_eq!(evaluate(None, &c, &none, NOW), None);

        let both = [Reading::Value(1.0), Reading::Value(4096.0)];
        let hit = evaluate(None, &c, &both, NOW).unwrap();
        assert_eq!(
            (hit.trigger.as_str(), hit.profile.as_str()),
            ("gamemode", "game")
        );
        assert_eq!(hit.since_unix_ms, NOW);
        assert!(hit.why.contains("gamemode_clients = 1"), "{}", hit.why);

        // Still active ten seconds later: `since` is kept.
        let later = evaluate(Some(&hit), &c, &both, NOW + 10_000).unwrap();
        assert_eq!(later.since_unix_ms, NOW);
        assert_eq!(later.seen_unix_ms, NOW + 10_000);

        // The game ends: it lingers 30 s from the last tick that saw it.
        let lingering = evaluate(Some(&later), &c, &none, NOW + 20_000).unwrap();
        assert_eq!(lingering.profile, "game");
        assert!(lingering.why.contains("lingers 20s"), "{}", lingering.why);
        assert_eq!(
            evaluate(Some(&lingering), &c, &none, NOW + 40_000),
            None,
            "reverts once linger_secs passed"
        );

        // Only the GPU trigger: its profile.
        let gpu = [
            Reading::missing("GameMode is not running"),
            Reading::Value(3000.0),
        ];
        let hit = evaluate(Some(&later), &c, &gpu, NOW + 20_000).unwrap();
        assert_eq!(hit.profile, "gpu-busy");
        assert_eq!(
            hit.since_unix_ms,
            NOW + 20_000,
            "a new trigger starts afresh"
        );
    }

    #[test]
    fn unreadable_sources_are_not_active_and_a_removed_trigger_does_not_linger() {
        let c = cfg(TWO);
        let bad = [
            Reading::error("busctl: timed out"),
            Reading::Value(f64::NAN),
        ];
        assert_eq!(evaluate(None, &c, &bad, NOW), None);
        let gone = TriggerHit {
            trigger: "old".into(),
            profile: "game".into(),
            since_unix_ms: NOW,
            seen_unix_ms: NOW,
            why: String::new(),
        };
        assert_eq!(evaluate(Some(&gone), &c, &bad, NOW + 1000), None);
        let no_triggers = cfg("away_idle_secs = 900\n");
        assert_eq!(evaluate(None, &no_triggers, &[], NOW), None);
    }

    #[test]
    fn busctl_output_parses() {
        assert_eq!(parse_busctl_int("i 0\n"), Reading::Value(0.0));
        assert_eq!(parse_busctl_int("i 2"), Reading::Value(2.0));
        assert_eq!(parse_busctl_int("u 3\n"), Reading::Value(3.0));
        assert!(matches!(parse_busctl_int("s \"x\""), Reading::Error(_)));
        assert!(matches!(parse_busctl_int(""), Reading::Error(_)));
        assert!(gamemode_absent(
            "busctl: exit status: 1: Failed to get property ClientCount on interface \
             com.feralinteractive.GameMode: The name is not activatable"
        ));
        assert!(!gamemode_absent("busctl: timed out after 5s"));
    }

    #[test]
    fn xprop_output_parses() {
        assert_eq!(
            parse_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x4a00007\n").as_deref(),
            Some("0x4a00007")
        );
        assert_eq!(
            parse_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x0\n"),
            None
        );
        assert_eq!(
            parse_active_window("_NET_ACTIVE_WINDOW:  not found.\n"),
            None
        );
        assert!(parse_fullscreen(
            "_NET_WM_STATE(ATOM) = _NET_WM_STATE_FOCUSED, _NET_WM_STATE_FULLSCREEN\n"
        ));
        assert!(!parse_fullscreen(
            "_NET_WM_STATE(ATOM) = _NET_WM_STATE_MAXIMIZED_VERT, _NET_WM_STATE_FOCUSED\n"
        ));
        assert!(!parse_fullscreen("_NET_WM_STATE:  not found.\n"));
    }

    #[test]
    fn process_names_match_comm_or_argv0() {
        assert!(process_matches("steam", "steam", None));
        assert!(process_matches(
            "Game.exe",
            "wine64-preload",
            Some("Game.exe")
        ));
        assert!(process_matches(
            "Cyberpunk2077.exe",
            "Cyberpunk2077.e",
            None
        ));
        assert!(!process_matches(
            "steam",
            "steamwebhelper",
            Some("steamwebhelper")
        ));
        assert_eq!(
            argv0_name(b"Z:\\games\\Game.exe\0--fullscreen\0").as_deref(),
            Some("Game.exe")
        );
        assert_eq!(argv0_name(b"/usr/bin/steam\0").as_deref(), Some("steam"));
        assert_eq!(argv0_name(b""), None);
    }

    fn fake_proc(rows: &[(u32, &str, &[u8], &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (pid, comm, cmdline, cgroup) in rows {
            let p = dir.path().join(pid.to_string());
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("comm"), format!("{comm}\n")).unwrap();
            std::fs::write(p.join("cmdline"), cmdline).unwrap();
            std::fs::write(p.join("cgroup"), format!("0::{cgroup}\n")).unwrap();
        }
        std::fs::create_dir_all(dir.path().join("self")).unwrap();
        dir
    }

    #[test]
    fn the_process_scan_counts_named_processes() {
        use crate::broker::probe::{Seams, process_count};
        let proc = fake_proc(&[
            (
                10,
                "steam",
                b"/usr/bin/steam\0",
                "/app.slice/app-steam.scope",
            ),
            (
                11,
                "wine64-preload",
                b"C:\\x\\Game.exe\0",
                "/app.slice/x.scope",
            ),
            (12, "bash", b"bash\0", "/session.slice/a.scope"),
        ]);
        let seams = Seams {
            proc_root: Some(proc.path().to_path_buf()),
            ..Seams::default()
        };
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            process_count(&names(&["steam", "Game.exe"]), Some(&seams)),
            Reading::Value(2.0)
        );
        assert_eq!(
            process_count(&names(&["factorio"]), Some(&seams)),
            Reading::Value(0.0)
        );
        let missing = Seams {
            proc_root: Some(proc.path().join("nope")),
            ..Seams::default()
        };
        assert!(matches!(
            process_count(&names(&["steam"]), Some(&missing)),
            Reading::Error(_)
        ));
    }

    const PMON: &str = "\
# gpu         pid   type     fb   ccpm    command
# Idx           #    C/G     MB     MB    name
    0       3489   C+G    151      0    kwin_wayland
    0       4000     C   9800      0    python
    0       5000     G   2100      0    firefox
    0       6000     G   3500      0    Game.exe
    0          -     -      -      -    -
";

    #[test]
    fn foreign_gpu_use_skips_blut_units_and_ignored_names() {
        let rows = parse_pmon(PMON);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[1].command, "python");
        let proc = fake_proc(&[
            (
                3489,
                "kwin_wayland",
                b"kwin_wayland\0",
                "/session.slice/plasma-kwin.service",
            ),
            (
                4000,
                "python",
                b"python\0",
                "/app.slice/blut-job1-0.service",
            ),
            (
                5000,
                "firefox",
                b"firefox\0",
                "/app.slice/app-firefox.scope",
            ),
            (
                6000,
                "Game.exe",
                b"Game.exe\0",
                "/app.slice/app-steam.scope",
            ),
        ]);
        let ignore = vec!["firefox".to_string()];
        assert_eq!(largest_foreign(&rows, &ignore, proc.path()), 3500.0);
        assert_eq!(largest_foreign(&rows[..3], &[], proc.path()), 2100.0);
        assert_eq!(
            largest_foreign(&rows[1..2], &[], proc.path()),
            0.0,
            "BLUT's own"
        );
        // Older drivers print no ccpm column.
        let old = parse_pmon("    0  77  G  640  steam\n");
        assert_eq!(old[0].fb_mib, 640.0);
        assert_eq!(old[0].command, "steam");
        assert!(blut_cgroup(
            "0::/user.slice/user@1000.service/blut-ci.slice/x.service\n"
        ));
        assert!(!blut_cgroup(
            "0::/user.slice/user@1000.service/app.slice/app-x.scope\n"
        ));
    }
}
