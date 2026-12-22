// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Text a peer supplies: node names, hosts, profiles, GPU models and any
//! other string in an advert, a handshake or a rotation statement.
//!
//! The one place for it. Peer text is **checked where it enters** (a
//! rotation statement's [`verify`](crate::p2p::rotation::KeyRotation::verify),
//! the handshake, an advert's check) and **escaped wherever it is printed or
//! logged**, so a peer cannot move the cursor, recolour, clear or rewrite a
//! terminal, or forge a line in a log, whatever reached the disk before the
//! checks existed.
//!
//! - [`check_node_name`] / [`valid_node_name`]: a node identity, as
//!   `blut node show` prints it (`peer-<hex>`, `host-<hex>` or an owner's
//!   `$BLUT_NODE_ID`): 1 to [`MAX_NODE_NAME`] of `A-Z a-z 0-9 - _ .`.
//! - [`check_free_text`]: a free-text field (a host name, a profile, a GPU
//!   model): bounded, and no character that controls a terminal or reorders
//!   the text around it.
//! - [`escape`]: the display form of any peer string.

use std::borrow::Cow;
use std::fmt::Write as _;

/// The longest node name.
pub const MAX_NODE_NAME: usize = 64;
/// The longest free-text field, in bytes.
pub const MAX_FREE_TEXT: usize = 256;

/// Why a node name is refused.
pub const NODE_NAME_RULE: &str = "a node name is 1 to 64 of A-Z a-z 0-9 - _ .";

/// Whether `name` is a node name: 1 to [`MAX_NODE_NAME`] ASCII letters,
/// digits, `-`, `_` or `.`.
pub fn valid_node_name(name: &str) -> bool {
    check_node_name(name).is_ok()
}

/// [`valid_node_name`], with why not.
pub fn check_node_name(name: &str) -> Result<(), &'static str> {
    if name.is_empty() {
        return Err("it is empty");
    }
    if name.len() > MAX_NODE_NAME {
        return Err("it is longer than 64 characters");
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err("it has a character other than A-Z a-z 0-9 - _ .");
    }
    Ok(())
}

/// Whether `text` may stand in a free-text field: at most `max` bytes, and
/// no [unsafe character](is_unsafe). Empty is allowed; a caller that needs
/// a value says so itself.
pub fn check_free_text(text: &str, max: usize) -> Result<(), &'static str> {
    if text.len() > max {
        return Err("it is too long");
    }
    if text.chars().any(is_unsafe) {
        return Err("it has a control or text-direction character");
    }
    Ok(())
}

/// Whether `c` must never reach a terminal or a log as itself: a control
/// character (C0, DEL, C1: escape sequences, newlines, carriage returns),
/// a line or paragraph separator, or an invisible formatting character
/// that reorders or hides the text around it (bidirectional overrides and
/// isolates, zero-width characters, the byte-order mark).
pub fn is_unsafe(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{061C}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2069}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

/// The display form of a peer string: each [unsafe character](is_unsafe)
/// written as `\u{XX}`, everything else as it is. Borrowed when there is
/// nothing to escape. Escaping twice changes nothing more, so a layer that
/// escapes text already escaped is harmless.
pub fn escape(text: &str) -> Cow<'_, str> {
    if !text.chars().any(is_unsafe) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if is_unsafe(c) {
            let _ = write!(out, "\\u{{{:x}}}", c as u32);
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_names_are_letters_digits_and_three_marks() {
        for good in ["peer-0011aabbccddeeff", "host-01", "node_desk.lab", "a"] {
            assert!(valid_node_name(good), "{good}");
        }
        let long = "n".repeat(MAX_NODE_NAME + 1);
        for bad in [
            "",
            "node\u{1b}[31m",
            "node\nforged: line",
            "node desk",
            "node/desk",
            "nöde",
            "node\u{202e}",
            long.as_str(),
        ] {
            assert!(!valid_node_name(bad), "{bad:?}");
        }
        assert!(valid_node_name(&"n".repeat(MAX_NODE_NAME)));
    }

    #[test]
    fn free_text_is_bounded_and_has_no_control_characters() {
        check_free_text("NVIDIA RTX 4090 — 24 GB", MAX_FREE_TEXT).unwrap();
        check_free_text("", MAX_FREE_TEXT).unwrap();
        for bad in [
            "gpu\u{1b}]0;title\u{7}",
            "gpu\r\nforged",
            "gpu\u{85}",
            "gpu\u{202e}txt.exe",
            "gpu\u{200b}",
            "gpu\u{2028}",
        ] {
            assert!(check_free_text(bad, MAX_FREE_TEXT).is_err(), "{bad:?}");
        }
        assert!(check_free_text(&"x".repeat(MAX_FREE_TEXT + 1), MAX_FREE_TEXT).is_err());
    }

    #[test]
    fn escaping_leaves_no_unsafe_character_and_is_idempotent() {
        assert!(matches!(escape("node-desk"), Cow::Borrowed("node-desk")));
        let hostile = "a\u{1b}[2J\nb\rc\u{7f}d\u{9b}e\u{202e}f\u{feff}g";
        let shown = escape(hostile);
        assert!(!shown.chars().any(is_unsafe), "{shown}");
        assert_eq!(
            shown,
            "a\\u{1b}[2J\\u{a}b\\u{d}c\\u{7f}d\\u{9b}e\\u{202e}f\\u{feff}g"
        );
        assert_eq!(escape(&shown), shown);
        assert_eq!(escape("RTX 4090 — ü"), "RTX 4090 — ü");
    }
}
