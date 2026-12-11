// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Parsing an `s3://bucket[/prefix]` location without ever echoing it.

use anyhow::{anyhow, bail};

/// A parsed `s3://bucket[/prefix]` location.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct S3Location {
    /// The bucket, the URL's host.
    pub(crate) bucket: String,
    /// The key prefix inside the bucket, without leading or trailing `/`
    /// (`""` for the bucket's root). Kept as the URL spells it, the way the
    /// engine's built-in `s3` support reads it, so both address the same
    /// objects.
    pub(crate) path: String,
}

impl S3Location {
    /// Parse `location`. A URL with credentials, a port, a query or a
    /// fragment is refused, and no error repeats the URL: it may carry
    /// credentials that were never meant to be printed.
    pub(crate) fn parse(location: &str) -> anyhow::Result<Self> {
        let parsed = url::Url::parse(location.trim())
            .map_err(|error| anyhow!("the s3 store location is not a URL: {error}"))?;
        if !parsed
            .scheme()
            .eq_ignore_ascii_case(crate::S3Backend::SCHEME)
        {
            bail!("the s3 store serves s3://bucket[/prefix] locations only");
        }
        if !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.port().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
        {
            bail!(
                "an s3 store location must be s3://bucket[/prefix]: credentials, port and \
                 endpoint come from AWS_* environment variables, not the URL"
            );
        }
        let bucket = parsed.host_str().unwrap_or_default();
        if bucket.is_empty() {
            bail!("the s3 store location names no bucket (s3://bucket[/prefix])");
        }
        let valid = bucket.len() <= 255
            && bucket
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
        if !valid {
            bail!(
                "the s3 store location's bucket is not a bucket name (letters, digits, `.`, \
                 `-` and `_`)"
            );
        }
        Ok(Self {
            bucket: bucket.to_string(),
            path: parsed.path().trim_matches('/').to_string(),
        })
    }

    /// Scheme and bucket only, the way the engine prints a remote cache:
    /// `s3://bucket/…`.
    pub(crate) fn redacted(&self) -> String {
        format!("{}://{}/…", crate::S3Backend::SCHEME, self.bucket)
    }
}

/// `a/b` + `c` gives `a/b/c`; either side may be empty.
pub(crate) fn join_prefix(outer: &str, inner: &str) -> String {
    match (outer.trim_matches('/'), inner.trim_matches('/')) {
        ("", inner) => inner.to_string(),
        (outer, "") => outer.to_string(),
        (outer, inner) => format!("{outer}/{inner}"),
    }
}
