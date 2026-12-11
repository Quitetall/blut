// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Who acts, and which aliases need a gate.
//!
//! An actor is a name written into a record. It is not authentication (D9).

/// `$BLUT_ACTOR`, else `$USER`, else `unknown`.
pub(crate) fn acting_user() -> String {
    ["BLUT_ACTOR", "USER"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|name| !name.trim().is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// The aliases that need a gate to move: the built-in ones, then those in
/// `raw`, a comma-separated list from the environment. It can only add.
pub(crate) fn governed_aliases(raw: Option<&str>) -> Vec<String> {
    let mut governed: Vec<String> = crate::model_registry::DEFAULT_GOVERNED_ALIASES
        .iter()
        .map(ToString::to_string)
        .collect();
    for alias in raw.unwrap_or_default().split(',').map(str::trim) {
        if !alias.is_empty() && !governed.iter().any(|held| held == alias) {
            governed.push(alias.to_string());
        }
    }
    governed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_actor_is_blut_actor_then_user() {
        let _lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let saved = ["BLUT_ACTOR", "USER"].map(|name| (name, std::env::var_os(name)));
        let with = |actor: Option<&str>, user: Option<&str>| {
            for (name, value) in [("BLUT_ACTOR", actor), ("USER", user)] {
                // SAFETY: TEST_ENV_LOCK serializes env mutation in this crate.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(name, value),
                        None => std::env::remove_var(name),
                    }
                }
            }
            acting_user()
        };
        assert_eq!(with(Some("agent-7"), Some("me")), "agent-7");
        assert_eq!(with(Some(" "), Some("me")), "me");
        assert_eq!(with(None, Some("me")), "me");
        assert_eq!(with(None, None), "unknown");
        for (name, value) in saved {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
}
