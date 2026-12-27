// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The forms of a leaf (docs/EXPORT_BOUNDARY.md §3.3): every reading a stage
//! might give its text. Each form is judged, and every form must pass.
//!
//! Each reading below applies to every form, one another reading produced
//! included, until no reading adds a form (text an expansion, the shell or
//! a JSON escape produced is percent-decoded too, D3):
//!
//! 1. percent-decoded, when a form holds `%XX`;
//! 2. JSON-unescaped, when it holds a JSON escape (`\"`, `\\`, `\/`, `\b`,
//!    `\f`, `\n`, `\r`, `\t`, `\uXXXX`);
//! 3. `\` read as `/`, when it holds `\`;
//! 4. shell-unquoted ([`super::shell::unquote`]), when it holds a quote or
//!    `\`, and always for a shell script or an `argv` element; an unbalanced
//!    quote runs to the end;
//! 5. `$NAME` and `${NAME}` expanded from the environment its reader starts
//!    with (the stage environment, or a command node's own), when it holds
//!    `$` (an unset name expands to nothing; a name whose value is not known,
//!    `super::env::StageEnv::unknown`, makes the leaf unjudgeable);
//! 6. a leading `~` or `~user` expanded.
//!
//! A backquote anywhere, a `$` form other than `$NAME` and `${NAME}`
//! (`$(`, `${NAME:-x}`, `$1`, `$'…'`), an unknown `~user`, a `~` with no
//! home, a percent escape that decodes to bytes that are not UTF-8, and an
//! unbalanced shell script make the leaf unjudgeable. More than the bound's
//! forms is past the bound.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::shell;

/// Why a leaf has no complete set of forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FormError {
    Unjudgeable,
    Bound,
}

/// What reads a leaf (§3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Field {
    /// Any leaf but a command node's `shell` and `argv`.
    Plain,
    /// An element of a command node's `argv` that no shell reads: it is
    /// exec'd as it is.
    Argv,
    /// A shell script: a command node's `shell`, an element of an `argv`
    /// that runs a shell ([`shell::runs_shell`]), or an `argv` element that
    /// holds a command list ([`shell::holds_commands`]).
    Script,
}

impl Field {
    /// Whether shell operators and redirections may stand in it.
    pub fn operators(self) -> bool {
        match self {
            Self::Plain => false,
            Self::Argv | Self::Script => true,
        }
    }
}

/// One form of a leaf.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Form {
    pub text: String,
    /// Whether a `$NAME` expansion put text of the stage environment in it:
    /// what it names is kept without that text (§5.2).
    pub from_env: bool,
}

/// What the forms expand from.
#[derive(Clone, Copy, Debug)]
pub(super) struct Expansion<'a> {
    /// The environment the leaf's reader starts with: the launch
    /// environment plus the run-facts variables, or a command node's own
    /// (`super::env::StageEnv::command`).
    pub env: &'a BTreeMap<String, String>,
    /// The names whose value its reader starts with is not known (the
    /// engine sets them later, or the value is not UTF-8): a reference to
    /// one is unjudgeable.
    pub unknown: &'a BTreeSet<String>,
    /// The launch's home.
    pub home: Option<&'a Path>,
}

/// The bytes a leaf's forms may hold together past `max` times the leaf's
/// own: what reading its variables may add. Forms compose, so a value that
/// names variables is read again, and one that names itself twice (`A`
/// holding `$A$A`) doubles at each reading: the bound stops it before the
/// form count would.
pub(super) const MAX_EXPANSION_BYTES: usize = 1024 * 1024;

/// Every form of `leaf`, the leaf as written first, at most `max`, read as
/// `field` reads it. Past `max` forms, or past `max` times the leaf's bytes
/// plus [`MAX_EXPANSION_BYTES`] in all, the leaf is past the bound.
pub(super) fn forms(
    leaf: &str,
    field: Field,
    expansion: Expansion<'_>,
    max: usize,
) -> Result<Vec<Form>, FormError> {
    if leaf.contains('`') {
        return Err(FormError::Unjudgeable);
    }
    let mut forms = vec![Form {
        text: leaf.to_string(),
        from_env: false,
    }];
    let budget = leaf
        .len()
        .saturating_mul(max)
        .saturating_add(MAX_EXPANSION_BYTES);
    // The bytes the forms hold.
    let mut held = leaf.len();
    let add = |forms: &mut Vec<Form>, held: &mut usize, form: Form| {
        match forms.iter_mut().find(|known| known.text == form.text) {
            // Text a form holds without the environment is not the
            // environment's.
            Some(known) => known.from_env &= form.from_env,
            None => {
                *held = held.saturating_add(form.text.len());
                forms.push(form);
            }
        }
        if forms.len() > max || *held > budget {
            Err(FormError::Bound)
        } else {
            Ok(())
        }
    };
    // Every form, those a reading adds included, is read by every reading
    // until none adds one; `add` keeps each text once and holds the bound.
    let mut i = 0;
    while i < forms.len() {
        for step in Step::ALL {
            let Form {
                text: form,
                from_env,
            } = &forms[i];
            // Each step's form, and whether the environment filled it.
            let next = match step {
                Step::Percent if has_percent_escape(form) => Some((
                    percent_decode(form).ok_or(FormError::Unjudgeable)?,
                    *from_env,
                )),
                Step::Json if has_json_escape(form) => Some((json_unescape(form), *from_env)),
                Step::Backslash if form.contains('\\') => {
                    Some((form.replace('\\', "/"), *from_env))
                }
                Step::Shell if field != Field::Plain || form.contains(['\'', '"', '\\']) => {
                    match shell::unquote(form) {
                        Ok(read) => Some((read, *from_env)),
                        // A script a shell cannot read is unjudgeable: it
                        // runs line by line up to the open quote. Any other
                        // leaf is read with the open quote run to the end.
                        Err(shell::Unbalanced(_)) if field == Field::Script => {
                            return Err(FormError::Unjudgeable);
                        }
                        Err(shell::Unbalanced(read)) => Some((read, *from_env)),
                    }
                }
                Step::Vars if form.contains('$') => {
                    let room = budget.saturating_sub(held);
                    let (text, inserted) =
                        expand_vars(form, expansion.env, expansion.unknown, room)?;
                    Some((text, *from_env || inserted))
                }
                Step::Tilde if form.starts_with('~') => {
                    Some((expand_tilde(form, expansion.home)?, *from_env))
                }
                Step::Percent
                | Step::Json
                | Step::Backslash
                | Step::Shell
                | Step::Vars
                | Step::Tilde => None,
            };
            if let Some((text, from_env)) = next {
                add(&mut forms, &mut held, Form { text, from_env })?;
            }
        }
        i += 1;
    }
    Ok(forms)
}

#[derive(Clone, Copy)]
enum Step {
    Percent,
    Json,
    Backslash,
    Shell,
    Vars,
    Tilde,
}

impl Step {
    const ALL: [Self; 6] = [
        Self::Percent,
        Self::Json,
        Self::Backslash,
        Self::Shell,
        Self::Vars,
        Self::Tilde,
    ];
}

/// Whether `text` holds a `%XX` escape.
pub(super) fn has_percent_escape(text: &str) -> bool {
    text.as_bytes()
        .windows(3)
        .any(|w| w[0] == b'%' && w[1].is_ascii_hexdigit() && w[2].is_ascii_hexdigit())
}

/// `text` with every `%XX` decoded; `None` when the bytes are not UTF-8.
fn percent_decode(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let (Some(h), Some(l)) = (
                bytes.get(i + 1).and_then(|b| hex_value(*b)),
                bytes.get(i + 2).and_then(|b| hex_value(*b)),
            )
        {
            out.push(h * 16 + l);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_value(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|d| d as u8)
}

/// Whether `text` holds a JSON escape sequence.
fn has_json_escape(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.windows(2).enumerate().any(|(i, w)| {
        w[0] == b'\\'
            && match w[1] {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => true,
                b'u' => bytes
                    .get(i + 2..i + 6)
                    .is_some_and(|hex| hex.iter().all(u8::is_ascii_hexdigit)),
                _ => false,
            }
    })
}

/// `text` with its JSON escapes decoded; anything else, an unpaired
/// surrogate included, is kept as written.
fn json_unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let (decoded, used) = json_escape_at(tail);
        match decoded {
            Some(c) => out.push(c),
            None => out.push_str(&tail[..used]),
        }
        rest = &tail[used..];
    }
    out.push_str(rest);
    out
}

/// The character the escape at the start of `tail` (which begins with `\`)
/// stands for, and how many bytes it takes.
fn json_escape_at(tail: &str) -> (Option<char>, usize) {
    let unit = |hex: &str| u16::from_str_radix(hex, 16).ok();
    match tail.as_bytes().get(1) {
        Some(b'"') => (Some('"'), 2),
        Some(b'\\') => (Some('\\'), 2),
        Some(b'/') => (Some('/'), 2),
        Some(b'b') => (Some('\u{8}'), 2),
        Some(b'f') => (Some('\u{c}'), 2),
        Some(b'n') => (Some('\n'), 2),
        Some(b'r') => (Some('\r'), 2),
        Some(b't') => (Some('\t'), 2),
        Some(b'u') => match tail.get(2..6).and_then(unit) {
            Some(high @ 0xD800..=0xDBFF) => {
                let low = tail
                    .get(6..8)
                    .filter(|s| *s == "\\u")
                    .and_then(|_| tail.get(8..12))
                    .and_then(unit)
                    .filter(|low| (0xDC00..=0xDFFF).contains(low));
                match low {
                    Some(low) => {
                        let c = 0x10000
                            + ((u32::from(high) - 0xD800) << 10)
                            + (u32::from(low) - 0xDC00);
                        (char::from_u32(c), 12)
                    }
                    None => (None, 6),
                }
            }
            Some(code) => (char::from_u32(u32::from(code)), 6),
            None => (None, 1),
        },
        _ => (None, 1),
    }
}

/// Whether `c` may begin a variable name.
pub(super) fn name_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

/// Whether `c` may continue a variable name.
pub(super) fn name_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// The `$NAME` or `${NAME}` reference at the start of `text` (which begins
/// with `$`): its name and its length. `None` for a `$` that is literal (at
/// the end, or before white space); an error for any other `$` form.
pub(super) fn var_ref(text: &str) -> Result<Option<(&str, usize)>, FormError> {
    let bytes = text.as_bytes();
    match bytes.get(1) {
        None => Ok(None),
        Some(c) if c.is_ascii_whitespace() => Ok(None),
        Some(&c) if name_start(c) => {
            let len = 1 + bytes[1..].iter().take_while(|b| name_char(**b)).count();
            Ok(Some((&text[1..len], len)))
        }
        Some(b'{') => {
            let inner = &bytes[2..];
            let len = inner.iter().take_while(|b| name_char(**b)).count();
            if len > 0 && name_start(inner[0]) && inner.get(len) == Some(&b'}') {
                Ok(Some((&text[2..2 + len], len + 3)))
            } else {
                Err(FormError::Unjudgeable)
            }
        }
        Some(_) => Err(FormError::Unjudgeable),
    }
}

/// The name of each `$NAME` and `${NAME}` reference in `text`, in order;
/// an error for any other `$` form.
pub(super) fn references(text: &str) -> Result<Vec<&str>, FormError> {
    let mut names = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find('$') {
        let tail = &rest[at..];
        match var_ref(tail)? {
            Some((name, len)) => {
                names.push(name);
                rest = &tail[len..];
            }
            None => rest = &tail[1..],
        }
    }
    Ok(names)
}

/// `text` with each `$NAME` and `${NAME}` replaced by its value in `env`
/// (empty when unset), and whether any value put text in it; unjudgeable
/// when it names one of `unknown`, past the bound when it is longer than
/// `room` bytes.
fn expand_vars(
    text: &str,
    env: &BTreeMap<String, String>,
    unknown: &BTreeSet<String>,
    room: usize,
) -> Result<(String, bool), FormError> {
    let mut out = String::with_capacity(text.len().min(room));
    let mut inserted = false;
    let mut rest = text;
    // Each push is checked before it is made, so a value read many times
    // over is never built past the bound.
    let push = |out: &mut String, piece: &str| {
        if out.len().saturating_add(piece.len()) > room {
            return Err(FormError::Bound);
        }
        out.push_str(piece);
        Ok(())
    };
    while let Some(at) = rest.find('$') {
        push(&mut out, &rest[..at])?;
        let tail = &rest[at..];
        match var_ref(tail)? {
            Some((name, len)) => {
                if let Some(value) = env.get(name) {
                    push(&mut out, value)?;
                    inserted |= !value.is_empty();
                } else if unknown.contains(name) {
                    return Err(FormError::Unjudgeable);
                }
                rest = &tail[len..];
            }
            None => {
                push(&mut out, "$")?;
                rest = &tail[1..];
            }
        }
    }
    push(&mut out, rest)?;
    Ok((out, inserted))
}

/// The home `~user` names: `home` for an empty user, else the user's home
/// from the password database. `None` when it cannot be known, including
/// `~+` and `~-`.
pub(super) fn tilde_home(user: &str, home: Option<&Path>) -> Option<PathBuf> {
    if user.is_empty() {
        return home.map(Path::to_path_buf);
    }
    if !user
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        || user.starts_with('-')
    {
        return None;
    }
    let passwd = std::fs::read_to_string("/etc/passwd").ok()?;
    passwd.lines().find_map(|line| {
        let fields: Vec<&str> = line.split(':').collect();
        (fields.len() >= 6 && fields[0] == user).then(|| PathBuf::from(fields[5]))
    })
}

/// The length of the `~user` at the start of `text` (which begins with `~`):
/// up to `/`, white space or the end.
pub(super) fn tilde_len(text: &str) -> usize {
    1 + text[1..]
        .find(|c: char| c == '/' || c.is_whitespace())
        .unwrap_or(text.len() - 1)
}

/// `text` (which begins with `~`) with its leading `~` or `~user` expanded.
fn expand_tilde(text: &str, home: Option<&Path>) -> Result<String, FormError> {
    let len = tilde_len(text);
    let user = &text[1..len];
    let home = tilde_home(user, home).ok_or(FormError::Unjudgeable)?;
    let home = home.to_str().ok_or(FormError::Unjudgeable)?;
    Ok(format!("{home}{}", &text[len..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> BTreeMap<String, String> {
        BTreeMap::from([
            ("DATA".to_string(), "/srv/ward7".to_string()),
            ("EMPTY".to_string(), String::new()),
        ])
    }

    fn all(leaf: &str, field: Field) -> Result<Vec<String>, FormError> {
        let env = env();
        forms(
            leaf,
            field,
            Expansion {
                env: &env,
                unknown: &BTreeSet::from(["LATER".to_string()]),
                home: Some(Path::new("/home/u")),
            },
            16,
        )
        .map(|forms| forms.into_iter().map(|form| form.text).collect())
    }

    #[test]
    fn each_form_is_added_when_it_applies() {
        assert_eq!(all("adamw", Field::Plain).unwrap(), ["adamw"]);
        assert_eq!(
            all("/srv/EEG%20Exports/x", Field::Plain).unwrap(),
            ["/srv/EEG%20Exports/x", "/srv/EEG Exports/x"]
        );
        assert_eq!(
            all(r"\/srv\/ward7", Field::Plain).unwrap(),
            [r"\/srv\/ward7", "/srv/ward7", "//srv//ward7"]
        );
        assert_eq!(
            all("$DATA/rec.edf", Field::Plain).unwrap(),
            ["$DATA/rec.edf", "/srv/ward7/rec.edf"]
        );
        assert_eq!(
            all("${DATA}/x $UNSET$EMPTY.", Field::Plain).unwrap(),
            ["${DATA}/x $UNSET$EMPTY.", "/srv/ward7/x ."]
        );
        assert_eq!(all("~/x", Field::Plain).unwrap(), ["~/x", "/home/u/x"]);
        assert_eq!(
            all("'/srv/ward 7'", Field::Plain).unwrap(),
            ["'/srv/ward 7'", "/srv/ward 7"]
        );
        // A shell field is always read as a shell reads it.
        assert_eq!(all("cat x", Field::Script).unwrap(), ["cat x"]);
        // The forms compose: percent, then shell, then variables.
        let composed = all("'%24DATA'/x", Field::Plain).unwrap();
        assert!(
            composed.contains(&"/srv/ward7/x".to_string()),
            "{composed:?}"
        );
    }

    #[test]
    fn other_forms_are_unjudgeable() {
        for leaf in [
            "`cat /srv/ward7`",
            "$(cat x)",
            "${DATA:-/srv}",
            "$1",
            "$'x'",
            "%FF%FE",
            "~nosuchuser-blut/x",
            "~+/x",
            // A variable whose value the reader starts with is not known.
            "$LATER/x",
        ] {
            assert_eq!(
                all(leaf, Field::Plain),
                Err(FormError::Unjudgeable),
                "{leaf}"
            );
        }
        assert_eq!(all("it's", Field::Script), Err(FormError::Unjudgeable));
        // Anywhere else, an unbalanced quote runs to the end.
        assert_eq!(all("it's", Field::Plain).unwrap(), ["it's", "its"]);
        assert_eq!(all("it's", Field::Argv).unwrap(), ["it's", "its"]);
        // A trailing or spaced `$` is literal.
        assert_eq!(all("5 $ x $", Field::Plain).unwrap(), ["5 $ x $"]);
    }

    #[test]
    fn past_the_form_bound() {
        let env = env();
        let unknown = BTreeSet::new();
        let expansion = Expansion {
            env: &env,
            unknown: &unknown,
            home: Some(Path::new("/home/u")),
        };
        let leaf = r#"~/a%20\"b\" $DATA"#;
        let many = forms(leaf, Field::Plain, expansion, 64).unwrap();
        assert!(many.len() > 4, "{many:?}");
        assert_eq!(
            forms(leaf, Field::Plain, expansion, many.len() - 1),
            Err(FormError::Bound)
        );
    }

    #[test]
    fn forms_the_environment_filled_are_marked() {
        let env = env();
        let unknown = BTreeSet::new();
        let expansion = Expansion {
            env: &env,
            unknown: &unknown,
            home: Some(Path::new("/home/u")),
        };
        let marked = |leaf: &str| -> Vec<(String, bool)> {
            forms(leaf, Field::Plain, expansion, 16)
                .unwrap()
                .into_iter()
                .map(|form| (form.text, form.from_env))
                .collect()
        };
        assert_eq!(
            marked("$DATA/x"),
            [("$DATA/x".into(), false), ("/srv/ward7/x".into(), true)]
        );
        // An unset or empty variable puts nothing in.
        assert_eq!(
            marked("$EMPTY$UNSET/x"),
            [("$EMPTY$UNSET/x".into(), false), ("/x".into(), false)]
        );
        // Later forms of a marked form are marked.
        assert!(marked("'$DATA'/x").contains(&("/srv/ward7/x".into(), true)));
    }

    #[test]
    fn json_escapes_decode_surrogate_pairs() {
        assert_eq!(json_unescape(r"\ud83d\ude00 \u0041 \q"), "\u{1F600} A \\q");
        assert_eq!(json_unescape(r"\ud83d x"), r"\ud83d x");
    }
}
