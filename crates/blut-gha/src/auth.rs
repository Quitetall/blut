// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The GitHub App credential: the App JWT and the installation token request.
//!
//! The App ID and the private key arrive in the environment from
//! `secrets run` (`BLUT_GHA_APP_ID`, `BLUT_GHA_APP_KEY_B64` = `base64 -w0` of
//! the PEM). The key signs a 10-minute RS256 JWT, and the JWT buys a 1-hour
//! installation token narrowed to the served repositories and to the
//! permissions of one purpose. Neither the key, the JWT nor the token is ever
//! written, logged, put in argv or passed to a child: [`Secret`] has no
//! `Display`, and its `Debug` prints `[redacted]`.

use std::collections::BTreeMap;
use std::ffi::OsString;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use ring::rand::SystemRandom;
use ring::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use serde::{Deserialize, Serialize};

/// The environment variable holding the App ID (or client ID).
pub const ENV_APP_ID: &str = "BLUT_GHA_APP_ID";
/// The environment variable holding `base64 -w0` of the App's PEM key.
pub const ENV_APP_KEY_B64: &str = "BLUT_GHA_APP_KEY_B64";

/// Seconds the JWT is backdated, for clock drift (GitHub's recommendation).
pub const JWT_BACKDATE_SECS: u64 = 60;
/// Seconds the JWT lives after `now`; GitHub refuses more than 600.
pub const JWT_LIFETIME_SECS: u64 = 540;

/// A credential string: a JWT or an installation token.
///
/// It cannot be printed. Read it with [`Secret::expose`] at the one place it
/// goes: an `Authorization` header.
pub struct Secret(String);

impl Secret {
    /// Wrap a credential.
    pub fn new(s: String) -> Self {
        Self(s)
    }

    /// The credential, for an `Authorization` header and nowhere else.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[redacted]")
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        // Safety: zeroes are valid UTF-8, so the String stays valid.
        wipe(unsafe { self.0.as_bytes_mut() });
    }
}

/// Overwrite `buf` with zeroes in a way the optimiser keeps.
pub fn wipe(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // Safety: `b` is a valid, aligned, exclusive reference.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
}

/// Why the credential cannot be used. Messages never contain key material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredError(pub String);

impl std::fmt::Display for CredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The App ID and its signing key.
pub struct AppCredentials {
    app_id: String,
    key: RsaKeyPair,
    rng: SystemRandom,
}

impl std::fmt::Debug for AppCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppCredentials")
            .field("app_id", &self.app_id)
            .field("key", &"[redacted]")
            .finish()
    }
}

impl AppCredentials {
    /// Read both values from the environment.
    pub fn from_env(env: &dyn Fn(&str) -> Option<OsString>) -> Result<Self, CredError> {
        let missing = |name: &str| {
            CredError(format!(
                "{name} is not set: run blut-gha as `secrets run -- blut-gha ...`"
            ))
        };
        let app_id = env(ENV_APP_ID).ok_or_else(|| missing(ENV_APP_ID))?;
        let key = env(ENV_APP_KEY_B64).ok_or_else(|| missing(ENV_APP_KEY_B64))?;
        let app_id = app_id
            .into_string()
            .map_err(|_| CredError(format!("{ENV_APP_ID} is not UTF-8")))?;
        let mut key = key
            .into_string()
            .map_err(|_| CredError(format!("{ENV_APP_KEY_B64} is not UTF-8")))?;
        let out = Self::from_parts(&app_id, &key);
        // Safety: zeroes are valid UTF-8.
        wipe(unsafe { key.as_bytes_mut() });
        out
    }

    /// Build from an App ID and `base64` of a PEM key.
    pub fn from_parts(app_id: &str, key_b64: &str) -> Result<Self, CredError> {
        let app_id = app_id.trim();
        if app_id.is_empty()
            || app_id.len() > 64
            || !app_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(CredError(format!(
                "{ENV_APP_ID} must be the App's numeric ID (or its client ID)"
            )));
        }
        let compact: String = key_b64
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        let mut pem_bytes = STANDARD.decode(compact.as_bytes()).map_err(|_| {
            CredError(format!(
                "{ENV_APP_KEY_B64} is not base64: store the key with \
                 `base64 -w0 key.pem | secrets set {ENV_APP_KEY_B64}`"
            ))
        })?;
        let parsed = pem::parse(&pem_bytes);
        wipe(&mut pem_bytes);
        let block = parsed.map_err(|_| {
            CredError(format!(
                "{ENV_APP_KEY_B64} does not decode to a PEM block (expected the App's \
                 downloaded .pem, base64-encoded)"
            ))
        })?;
        let tag = block.tag().to_string();
        let mut der = block.into_contents();
        let key = match tag.as_str() {
            "RSA PRIVATE KEY" => RsaKeyPair::from_der(&der),
            "PRIVATE KEY" => RsaKeyPair::from_pkcs8(&der),
            _ => {
                wipe(&mut der);
                return Err(CredError(format!(
                    "{ENV_APP_KEY_B64} holds a PEM block that is not an RSA private key"
                )));
            }
        };
        wipe(&mut der);
        let key = key.map_err(|e| {
            CredError(format!(
                "{ENV_APP_KEY_B64} holds an RSA key the signer refused ({e})"
            ))
        })?;
        Ok(Self {
            app_id: app_id.to_string(),
            key,
            rng: SystemRandom::new(),
        })
    }

    /// The App ID, the JWT's `iss`.
    pub fn app_id(&self) -> &str {
        &self.app_id
    }

    /// A JWT valid from `now - 60` to `now + 540`.
    pub fn jwt(&self, now: u64) -> Result<Secret, CredError> {
        let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"RS256","typ":"JWT"}"#);
        let claims = serde_json::json!({
            "iat": now.saturating_sub(JWT_BACKDATE_SECS),
            "exp": now + JWT_LIFETIME_SECS,
            "iss": self.app_id,
        });
        let claims = URL_SAFE_NO_PAD.encode(claims.to_string().as_bytes());
        let signing_input = format!("{header}.{claims}");
        let mut sig = vec![0u8; self.key.public().modulus_len()];
        self.key
            .sign(
                &RSA_PKCS1_SHA256,
                &self.rng,
                signing_input.as_bytes(),
                &mut sig,
            )
            .map_err(|_| CredError("the RSA signer failed to sign the App JWT".into()))?;
        Ok(Secret::new(format!(
            "{signing_input}.{}",
            URL_SAFE_NO_PAD.encode(&sig)
        )))
    }

    /// The public half of the key (DER `RSAPublicKey`), for tests.
    #[cfg(test)]
    pub fn public_key_der(&self) -> Vec<u8> {
        use ring::signature::KeyPair as _;
        self.key.public_key().as_ref().to_vec()
    }
}

/// Why a token is minted. Each purpose asks for the least it needs.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    /// Reading runs, jobs and visibility.
    Poll,
    /// Minting a jitconfig or deleting a runner.
    Admin,
    /// Cancelling a workflow run.
    CancelRun,
}

impl Purpose {
    /// The permissions requested for this purpose, and nothing else.
    pub fn permissions(self) -> BTreeMap<String, String> {
        let pairs: &[(&str, &str)] = match self {
            Purpose::Poll => &[("actions", "read"), ("metadata", "read")],
            Purpose::Admin => &[("administration", "write")],
            Purpose::CancelRun => &[("actions", "write")],
        };
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    /// `actions:read, metadata:read`, for logs and the snapshot.
    pub fn describe(self) -> String {
        describe_permissions(&self.permissions())
    }
}

/// `actions:read, metadata:read`.
pub fn describe_permissions(p: &BTreeMap<String, String>) -> String {
    p.iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The body of `POST /app/installations/{id}/access_tokens`.
pub fn token_request_body(repositories: &[String], purpose: Purpose) -> serde_json::Value {
    serde_json::json!({
        "repositories": repositories,
        "permissions": purpose.permissions(),
    })
}

/// Whether a granted permission set stays within the requested one: no extra
/// permission, and no `write` where `read` was asked.
pub fn grant_within(
    requested: &BTreeMap<String, String>,
    granted: &BTreeMap<String, String>,
) -> bool {
    granted.iter().all(|(k, g)| match requested.get(k) {
        Some(r) => r == g || (r == "write" && g == "read"),
        // GitHub adds metadata:read to every token.
        None => k == "metadata" && g == "read",
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ring::signature::{RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey};
    use std::sync::OnceLock;

    /// A throwaway 2048-bit PKCS#1 key, made by `openssl genrsa -traditional`
    /// in a temp dir at test time. No key is ever committed.
    pub(crate) fn test_key_pem() -> &'static str {
        static KEY: OnceLock<String> = OnceLock::new();
        KEY.get_or_init(|| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("app.pem");
            let st = std::process::Command::new("openssl")
                .args(["genrsa", "-traditional", "-out"])
                .arg(&path)
                .arg("2048")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .expect("the JWT tests need the openssl CLI");
            assert!(st.success(), "openssl genrsa -traditional failed");
            std::fs::read_to_string(&path).unwrap()
        })
    }

    pub(crate) fn test_key_b64() -> String {
        STANDARD.encode(test_key_pem().as_bytes())
    }

    pub(crate) fn test_creds() -> AppCredentials {
        AppCredentials::from_parts("424242", &test_key_b64()).unwrap()
    }

    fn decode_json(seg: &str) -> serde_json::Value {
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(seg).unwrap()).unwrap()
    }

    #[test]
    fn jwt_is_rs256_with_the_documented_claims_and_verifies() {
        assert!(
            test_key_pem()
                .lines()
                .next()
                .unwrap()
                .contains("RSA PRIVATE KEY"),
            "openssl -traditional must give a PKCS#1 key, as GitHub does"
        );
        let creds = test_creds();
        let now = 1_800_000_000;
        let jwt = creds.jwt(now).unwrap();
        let parts: Vec<&str> = jwt.expose().split('.').collect();
        assert_eq!(parts.len(), 3);
        let header = decode_json(parts[0]);
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["typ"], "JWT");
        let claims = decode_json(parts[1]);
        assert_eq!(claims["iat"], now - 60);
        let exp = claims["exp"].as_u64().unwrap();
        assert!(
            exp <= now + 600 && exp > now,
            "exp {exp} not within 10 minutes"
        );
        assert_eq!(claims["iss"], "424242");
        let sig = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        let input = format!("{}.{}", parts[0], parts[1]);
        UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, creds.public_key_der())
            .verify(input.as_bytes(), &sig)
            .expect("the JWT signature verifies with the App's public key");
        // A tampered claim does not verify.
        let forged = format!("{}.{}", parts[0], URL_SAFE_NO_PAD.encode(br#"{"iss":"1"}"#));
        assert!(
            UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, creds.public_key_der())
                .verify(forged.as_bytes(), &sig)
                .is_err()
        );
    }

    #[test]
    fn secrets_never_print() {
        let creds = test_creds();
        let jwt = creds.jwt(1_800_000_000).unwrap();
        assert_eq!(format!("{jwt:?}"), "[redacted]");
        let dbg = format!("{creds:?}");
        assert!(dbg.contains("[redacted]") && dbg.contains("424242"));
        let body_line = test_key_pem().lines().nth(1).unwrap();
        assert!(!dbg.contains(body_line));
    }

    #[test]
    fn malformed_keys_are_refused_without_printing_them() {
        let pem = test_key_pem();
        let body_lines: Vec<&str> = pem.lines().filter(|l| !l.starts_with("-----")).collect();
        // A raw PEM pasted without base64, a truncated key, a key with its
        // body corrupted, a certificate-shaped block, and plain junk.
        let truncated = STANDARD.encode(&pem.as_bytes()[..pem.len() / 2]);
        let corrupted = {
            let mut lines: Vec<String> = pem.lines().map(str::to_string).collect();
            lines[3] = "A".repeat(lines[3].len());
            STANDARD.encode(lines.join("\n").as_bytes())
        };
        let other_block = {
            let label = ["CERTIF", "ICATE"].concat();
            let text = pem.replace("RSA PRIVATE KEY", &label);
            STANDARD.encode(text.as_bytes())
        };
        let cases = [
            ("raw pem", pem.to_string(), "not base64"),
            ("truncated", truncated, "PEM block"),
            ("corrupted", corrupted, "refused"),
            ("other block", other_block, "not an RSA private key"),
            ("junk", STANDARD.encode(b"hello"), "PEM block"),
        ];
        for (what, value, want) in cases {
            let err = AppCredentials::from_parts("1", &value).unwrap_err().0;
            assert!(err.contains(want), "{what}: {err:?} lacks {want:?}");
            assert!(!err.contains(&value), "{what}: the message prints the key");
            for line in &body_lines {
                assert!(!err.contains(line), "{what}: the message prints a key line");
            }
        }
        assert!(AppCredentials::from_parts("", &test_key_b64()).is_err());
        assert!(AppCredentials::from_parts("12 34", &test_key_b64()).is_err());
    }

    #[test]
    fn from_env_names_the_missing_variable_only() {
        let key = test_key_b64();
        let only_key = |k: &str| (k == ENV_APP_KEY_B64).then(|| OsString::from(key.clone()));
        let err = AppCredentials::from_env(&only_key).unwrap_err().0;
        assert!(err.contains(ENV_APP_ID) && err.contains("secrets run"));
        assert!(!err.contains(&key));
        let both = |k: &str| match k {
            ENV_APP_ID => Some(OsString::from("7")),
            ENV_APP_KEY_B64 => Some(OsString::from(key.clone())),
            _ => None,
        };
        assert_eq!(AppCredentials::from_env(&both).unwrap().app_id(), "7");
    }

    #[test]
    fn purposes_ask_for_the_least_they_need() {
        let poll = Purpose::Poll.permissions();
        assert_eq!(poll.len(), 2);
        assert_eq!(poll["actions"], "read");
        assert_eq!(poll["metadata"], "read");
        assert!(!poll.contains_key("administration"));
        assert_eq!(Purpose::Admin.describe(), "administration:write");
        assert_eq!(Purpose::CancelRun.describe(), "actions:write");
        let body = token_request_body(&["LamQuant".into()], Purpose::Poll);
        assert_eq!(body["repositories"], serde_json::json!(["LamQuant"]));
        assert_eq!(body["permissions"]["actions"], "read");
    }

    #[test]
    fn grants_wider_than_requested_are_caught() {
        let req = Purpose::Poll.permissions();
        assert!(grant_within(&req, &req));
        let mut wider = req.clone();
        wider.insert("administration".into(), "write".into());
        assert!(!grant_within(&req, &wider));
        let mut upgraded = req.clone();
        upgraded.insert("actions".into(), "write".into());
        assert!(!grant_within(&req, &upgraded));
        let admin = Purpose::Admin.permissions();
        let mut with_meta = admin.clone();
        with_meta.insert("metadata".into(), "read".into());
        assert!(grant_within(&admin, &with_meta));
    }
}
