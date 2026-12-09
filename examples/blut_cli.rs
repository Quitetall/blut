// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The engine CLI over an empty registry: every engine verb, no cookbook. For
//! checking the CLI on a host without a cookbook binary:
//!
//! ```text
//! cargo run --locked --example blut_cli -- plan run spec.json
//! ```

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    blut::cli::run(blut::framework::Registry::new()).await
}
