// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Which environment variables never reach a program that BLUT starts for
//! someone.
//!
//! One list, read by everything that lets a person name variables to pass: the
//! command runner's `--env-pass` and a cookbook's `env_pass`. With a list each,
//! the two would drift.

/// Whether the variable `name` holds a credential, or is BLUT's own. The case
/// does not matter.
#[allow(dead_code)] // read by S4-env, CF-manifest
pub(crate) fn is_secret_env_name(name: &str) -> bool {
    const ENDINGS: &[&str] = &["_TOKEN", "_KEY", "_SECRET", "_PAT", "_DSN"];
    // BLUT_ covers the engine's variables, BLUT_GHA_* (the CI bridge's
    // credentials) among them.
    const BEGINNINGS: &[&str] = &["BLUT_", "ACTIONS_RUNTIME_", "ACTIONS_ID_TOKEN_"];
    const NAMES: &[&str] = &["GITHUB_TOKEN", "GH_TOKEN", "SSH_AUTH_SOCK"];
    let name = name.to_ascii_uppercase();
    NAMES.contains(&name.as_str())
        || name.contains("PASSWORD")
        || ENDINGS.iter().any(|end| name.ends_with(end))
        || BEGINNINGS.iter().any(|start| name.starts_with(start))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credentials_and_blut_s_own_names_are_refused() {
        for name in [
            "HF_TOKEN",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "OPENAI_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "CLIENT_SECRET",
            "DB_PASSWORD",
            "PASSWORD",
            "PGPASSWORDFILE",
            "AZURE_PAT",
            "SENTRY_DSN",
            "ACTIONS_RUNTIME_URL",
            "ACTIONS_ID_TOKEN_REQUEST_URL",
            "BLUT_GHA_APP_ID",
            "BLUT_PARENT_LEASE",
            "SSH_AUTH_SOCK",
            "hf_token",
        ] {
            assert!(is_secret_env_name(name), "{name}");
        }
        for name in [
            "PATH",
            "HOME",
            "RUST_LOG",
            "CUDA_VISIBLE_DEVICES",
            "TOKENIZERS_PARALLELISM",
            "KEYBOARD",
            "PATTERN",
            "MY_BLUT_DIR",
            "SSH_AGENT_PID",
        ] {
            assert!(!is_secret_env_name(name), "{name}");
        }
    }
}
