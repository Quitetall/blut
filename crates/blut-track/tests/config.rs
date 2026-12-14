// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! track.toml refusals: unknown keys, bad names, an unknown sink, a bad
//! SecretRef, a bad URL. A good file parses.

use blut_track::config::TrackConfig;

const SINK: &str =
    "[[track.sink]]\nname = \"lab\"\nkind = \"mlflow\"\nurl = \"http://127.0.0.1:5000\"\n";

fn refused(text: &str, needle: &str) {
    let err = TrackConfig::parse(text).expect_err(text);
    assert!(
        err.contains(needle),
        "{needle:?} not in {err:?} for\n{text}"
    );
}

#[test]
fn a_full_config_parses() {
    let config = TrackConfig::parse(&format!(
        "[track]\npoll_secs = 5\nblut = \"/usr/bin/blut\"\n\n{SINK}token = {{ name = \"MLFLOW_TRACKING_TOKEN\" }}\nexperiment = \"bench\"\n\n[[track.route]]\nname = \"all-research\"\nsinks = [\"lab\"]\ntenant = \"research\"\nexperiment = \"lr\"\nrecipe = \"train\"\n"
    ))
    .unwrap();
    assert_eq!(config.track.poll_secs, 5);
    assert_eq!(config.track.sink.len(), 1);
    assert_eq!(config.track.route[0].sinks, vec!["lab".to_string()]);
    assert!(config.sink("lab").is_some());
    assert!(
        TrackConfig::parse("").is_ok(),
        "an empty file mirrors nothing"
    );
}

#[test]
fn unknown_keys_are_refused_everywhere() {
    refused("colour = 1\n", "unknown field");
    refused("[track]\npol_secs = 5\n", "unknown field");
    refused(&format!("{SINK}tokn = \"x\"\n"), "unknown field");
    refused(
        &format!("{SINK}\n[[track.route]]\nname = \"r\"\nsinks = [\"lab\"]\ntennant = \"x\"\n"),
        "unknown field",
    );
    refused(
        "[[track.sink]]\nname = \"w\"\nkind = \"neptune\"\nurl = \"http://127.0.0.1:1\"\n",
        "unknown variant",
    );
}

#[test]
fn bad_names_are_refused() {
    refused(
        "[[track.sink]]\nname = \"has space\"\nkind = \"mlflow\"\nurl = \"http://127.0.0.1:1\"\n",
        "invalid sink name",
    );
    refused(&format!("{SINK}{SINK}"), "duplicate sink name");
    refused(
        &format!("{SINK}\n[[track.route]]\nname = \"a/b\"\nsinks = [\"lab\"]\n"),
        "invalid route name",
    );
    refused(
        &format!("{SINK}\n[[track.route]]\nname = \"r\"\nsinks = [\"lab\"]\ntenant = \"a/b/c\"\n"),
        "is not a tenant",
    );
}

#[test]
fn a_route_to_an_unknown_sink_is_refused() {
    refused(
        &format!("{SINK}\n[[track.route]]\nname = \"r\"\nsinks = [\"nowhere\"]\n"),
        "unknown sink",
    );
    refused(
        &format!("{SINK}\n[[track.route]]\nname = \"r\"\nsinks = []\n"),
        "has no sinks",
    );
}

#[test]
fn bad_secret_refs_are_refused() {
    refused(
        &format!("{SINK}token = {{ name = \"1BAD\" }}\n"),
        "bad token reference",
    );
    refused(
        &format!("{SINK}token = {{ name = \"TOKEN=value\" }}\n"),
        "bad token reference",
    );
    refused(
        &format!("{SINK}token = {{ name = \"PHI_KEY\", restricted = true }}\n"),
        "restricted",
    );
    refused(
        &format!("{SINK}token = {{ name = \"OK\", value = \"plaintext\" }}\n"),
        "unknown field",
    );
    // A literal token instead of a reference is refused too.
    refused(&format!("{SINK}token = \"plaintext\"\n"), "");
}

#[test]
fn bad_urls_and_numbers_are_refused() {
    refused(
        "[[track.sink]]\nname = \"s\"\nkind = \"mlflow\"\nurl = \"ftp://127.0.0.1\"\n",
        "http",
    );
    refused(
        "[[track.sink]]\nname = \"s\"\nkind = \"mlflow\"\nurl = \"http://user:pw@host\"\n",
        "credentials",
    );
    refused("[track]\npoll_secs = 0\n", "poll_secs");
    refused("[track]\nmax_lines_per_poll = 0\n", "max_lines_per_poll");
}
