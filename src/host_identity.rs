// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Who and when this host is: its name and the id of its current boot.
//!
//! The general runner (#138, #142) records both with every admission lease
//! and every launch (`launch.json`), so a lease or a job left behind by a
//! process of an earlier boot is recognised as stale after a reboot.

/// The id of the current boot: `$BLUT_BOOT_ID` when set and non-empty (a test
/// override), else on Linux `/proc/sys/kernel/random/boot_id`, else `None`.
pub fn boot_id() -> Option<String> {
    if let Some(id) = std::env::var("BLUT_BOOT_ID")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
    {
        return Some(id);
    }
    linux_boot_id()
}

#[cfg(target_os = "linux")]
fn linux_boot_id() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .ok()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
}

#[cfg(not(target_os = "linux"))]
fn linux_boot_id() -> Option<String> {
    None
}

/// This host's name, `localhost` when it cannot be read.
pub fn hostname() -> String {
    platform_hostname()
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "localhost".to_string())
}

#[cfg(unix)]
fn platform_hostname() -> Option<String> {
    nix::unistd::gethostname()
        .ok()
        .and_then(|name| name.into_string().ok())
}

#[cfg(windows)]
fn platform_hostname() -> Option<String> {
    std::env::var("COMPUTERNAME").ok()
}

#[cfg(not(any(unix, windows)))]
fn platform_hostname() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boot_id_override_wins() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var_os("BLUT_BOOT_ID");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var("BLUT_BOOT_ID", " test-boot-1 ") };
        let got = boot_id();
        unsafe {
            match prev {
                Some(v) => std::env::set_var("BLUT_BOOT_ID", v),
                None => std::env::remove_var("BLUT_BOOT_ID"),
            }
        }
        assert_eq!(got.as_deref(), Some("test-boot-1"));
    }

    #[test]
    fn hostname_is_never_empty() {
        assert!(!hostname().is_empty());
    }
}
