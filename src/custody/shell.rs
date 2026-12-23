// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How a POSIX shell reads a leaf (docs/EXPORT_BOUNDARY.md §3.3): its quotes
//! and backslashes, the operators a shell field may hold, the words that
//! move a script's base, the variables a script may bind itself, and the
//! programs that hand their arguments to a shell.

use std::collections::BTreeMap;
use std::ops::Range;

/// A leaf a shell could not read (an unterminated quote or a trailing `\`),
/// with its reading as if the open quote ran to the end: what a shell that
/// reads line by line runs before it fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Unbalanced(pub String);

/// `text` as a POSIX shell reads its quotes and backslashes:
///
/// - inside `'…'` every character is literal;
/// - inside `"…"` a `\` escapes only `$`, a backquote, `"`, `\` and a line
///   break, and is kept before anything else;
/// - outside quotes a `\` escapes the next character;
/// - a `\` before a line break joins the lines.
///
/// Quoted white space stays white space, so the words of the result are
/// the shell's words only where nothing was quoted; the walker matches names
/// with spaces in them, so nothing is lost.
pub(super) fn unquote(text: &str) -> Result<String, Unbalanced> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    let mut balanced = true;
    'read: while let Some(c) = chars.next() {
        match c {
            '\'' => loop {
                match chars.next() {
                    Some('\'') => break,
                    Some(c) => out.push(c),
                    None => {
                        balanced = false;
                        break 'read;
                    }
                }
            },
            '"' => loop {
                match chars.next() {
                    Some('"') => break,
                    Some('\\') => match chars.next() {
                        Some(c @ ('$' | '`' | '"' | '\\')) => out.push(c),
                        Some('\n') => {}
                        Some(c) => {
                            out.push('\\');
                            out.push(c);
                        }
                        None => {
                            balanced = false;
                            break 'read;
                        }
                    },
                    Some(c) => out.push(c),
                    None => {
                        balanced = false;
                        break 'read;
                    }
                }
            },
            '\\' => match chars.next() {
                Some('\n') => {}
                Some(c) => out.push(c),
                None => {
                    balanced = false;
                    break 'read;
                }
            },
            c => out.push(c),
        }
    }
    if balanced {
        Ok(out)
    } else {
        Err(Unbalanced(out))
    }
}

/// The shell's control and redirection operators, each a whole word.
const OPERATORS: [&str; 21] = [
    "&&", "||", "|", "|&", ";", ";;", "&", "!", "(", ")", "{", "}", ">", ">>", "<", "<<", "<<<",
    "<>", ">|", "&>", "&>>",
];

/// Whether `word` is a shell operator (a whole word in a shell field).
pub(super) fn is_operator(word: &str) -> bool {
    OPERATORS.contains(&word)
}

/// The length of the redirection `word` begins with (`2>`, `>>`, `<`, `&>`,
/// `2>&1`, `>&2`, …), if it begins with one. What follows it is the target,
/// judged as a word.
pub(super) fn redirect_prefix(word: &str) -> Option<usize> {
    let bytes = word.as_bytes();
    let mut i = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    let op_start = i;
    if bytes.get(i) == Some(&b'&') && bytes.get(i + 1) == Some(&b'>') {
        i += 2;
    } else if matches!(bytes.get(i), Some(b'>' | b'<')) {
        i += 1;
    } else {
        return None;
    }
    while matches!(bytes.get(i), Some(b'>' | b'<' | b'|')) && i - op_start < 3 {
        i += 1;
    }
    if bytes.get(i) == Some(&b'&') {
        i += 1;
        i += bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_digit() || **b == b'-')
            .count();
    }
    Some(i)
}

/// Whether a shell script moves the base its relative paths resolve
/// against, which makes it unjudgeable (§3.3): a `cd`, `pushd` or `popd`
/// word, or a `$PWD`, `${PWD}`, `$OLDPWD`, `${OLDPWD}`, `~+` or `~-`.
pub(super) fn moves_base(text: &str) -> bool {
    let split = |c: char| c.is_whitespace() || matches!(c, ';' | '&' | '|' | '(' | ')' | '{' | '}');
    if text.split(split).any(|word| {
        let word = word.trim_matches(|c| matches!(c, '"' | '\'' | '`' | '!'));
        matches!(word, "cd" | "pushd" | "popd" | "chdir")
    }) {
        return true;
    }
    for name in ["PWD", "OLDPWD"] {
        if text.contains(&format!("${{{name}}}")) {
            return true;
        }
        let plain = format!("${name}");
        let mut from = 0;
        while let Some(at) = text[from..].find(&plain) {
            let end = from + at + plain.len();
            let continues = text[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            if !continues {
                return true;
            }
            from = end;
        }
    }
    text.split(char::is_whitespace)
        .any(|word| word.starts_with("~+") || word.starts_with("~-"))
}

/// The programs that hand their arguments to a shell: the shells, and
/// `busybox`, `ssh`, `su`, `sudo`, `watch` and `flock`.
const SHELL_RUNNERS: [&str; 17] = [
    "sh", "bash", "dash", "zsh", "ksh", "mksh", "ash", "yash", "fish", "csh", "tcsh", "busybox",
    "ssh", "su", "sudo", "watch", "flock",
];

/// Whether a command's `argv` runs a shell, so that its elements are shell
/// scripts (§3.3): a word of one of `elements` names a program of
/// [`SHELL_RUNNERS`] by its file name (`bash`, `/bin/sh`, `env bash`).
pub(super) fn runs_shell<'a>(elements: impl IntoIterator<Item = &'a str>) -> bool {
    elements.into_iter().any(|element| {
        element.split_whitespace().any(|word| {
            let word = word.trim_matches(|c| matches!(c, '"' | '\''));
            SHELL_RUNNERS.contains(&word.rsplit('/').next().unwrap_or(word))
        })
    })
}

/// Whether an `argv` element holds a command list a program could hand to
/// a shell (`sbatch --wrap 'cd x; cat y'`, `tmux new 'a && b'`): a `;`,
/// `&`, `|`, line break, backquote or `$(`. Such an element is read as a
/// shell script whatever runs it (§3.3).
pub(super) fn holds_commands(element: &str) -> bool {
    element.contains([';', '&', '|', '\n', '`']) || element.contains("$(")
}

/// The variables a shell sets itself, whatever the stage environment
/// holds; every `BASH…` name is one too.
const SHELL_SET: [&str; 23] = [
    "_",
    "REPLY",
    "OPTARG",
    "OPTIND",
    "MAPFILE",
    "COPROC",
    "DIRSTACK",
    "PIPESTATUS",
    "FUNCNAME",
    "GROUPS",
    "LINENO",
    "RANDOM",
    "SRANDOM",
    "SECONDS",
    "EPOCHSECONDS",
    "EPOCHREALTIME",
    "PPID",
    "UID",
    "EUID",
    "HOSTNAME",
    "HISTCMD",
    "PWD",
    "OLDPWD",
];

/// The commands that bind a variable an argument names (`printf` only with
/// `-v`).
const BINDERS: [&str; 15] = [
    "read",
    "declare",
    "typeset",
    "local",
    "export",
    "readonly",
    "let",
    "mapfile",
    "readarray",
    "getopts",
    "select",
    "for",
    "unset",
    "alias",
    "printf",
];

/// The reserved words after which a word is still a command word.
const RESERVED: [&str; 11] = [
    "!", "{", "}", "if", "then", "else", "elif", "do", "while", "until", "time",
];

/// One `$NAME` or `${NAME}` of a script: its name, and the bytes it takes.
struct Reference<'a> {
    name: &'a str,
    span: Range<usize>,
}

/// Every `$NAME` and `${NAME}` of `script`.
fn references(script: &str) -> Vec<Reference<'_>> {
    script
        .match_indices('$')
        .filter_map(|(at, _)| match super::forms::var_ref(&script[at..]) {
            Ok(Some((name, len))) => Some(Reference {
                name,
                span: at..at + len,
            }),
            Ok(None) | Err(_) => None,
        })
        .collect()
}

/// Whether a shell script's variables cannot be read from the stage
/// environment (§3.3): it reads a variable
///
/// - that the stage environment does not hold, or that the shell sets
///   itself ([`SHELL_SET`]);
/// - that it names other than by reference, so may bind (`D=…`, `D+=…`,
///   `for D in`, `read D`, `export D`, `env D=… sh -c '…$D'`);
///
/// or it reads any variable and runs code (`eval`, `source`, `.`) or binds
/// a name it computes (`declare $N=…`, `printf -v "$N"`).
pub(super) fn binds_what_it_reads(script: &str, env: &BTreeMap<String, String>) -> bool {
    let refs = references(script);
    if refs.is_empty() {
        return false;
    }
    refs.iter().any(|reference| {
        let name = reference.name;
        !env.contains_key(name)
            || SHELL_SET.contains(&name)
            || name.starts_with("BASH")
            || named_outside(script, name, &refs)
    }) || runs_or_computes(script)
}

/// Whether `name` is a whole identifier of `script` outside every
/// reference.
fn named_outside(script: &str, name: &str, refs: &[Reference<'_>]) -> bool {
    let bytes = script.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let starts = super::forms::name_start(bytes[i])
            && (i == 0 || !super::forms::name_char(bytes[i - 1]));
        if !starts {
            i += 1;
            continue;
        }
        let end = i + bytes[i..]
            .iter()
            .take_while(|b| super::forms::name_char(**b))
            .count();
        if &script[i..end] == name && !refs.iter().any(|r| r.span.contains(&i)) {
            return true;
        }
        i = end;
    }
    false
}

/// A word or a command separator of a script.
enum Token<'a> {
    Word(&'a str),
    Separator,
}

/// The words of `script` and its command separators (`;`, `&`, `|`, `(`,
/// `)` and a line break).
fn tokens(script: &str) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    let mut start = None;
    for (i, c) in script.char_indices() {
        let separator = matches!(c, ';' | '&' | '|' | '(' | ')' | '\n');
        if separator || c.is_whitespace() {
            if let Some(s) = start.take() {
                tokens.push(Token::Word(&script[s..i]));
            }
            if separator {
                tokens.push(Token::Separator);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        tokens.push(Token::Word(&script[s..]));
    }
    tokens
}

/// Whether `word` is an assignment (`NAME=`, `NAME+=`, `NAME[…]=`).
fn assignment(word: &str) -> bool {
    let bytes = word.as_bytes();
    let len = bytes
        .iter()
        .take_while(|b| super::forms::name_char(**b))
        .count();
    len > 0
        && super::forms::name_start(bytes[0])
        && matches!(&bytes[len..], [b'=', ..] | [b'+', b'=', ..] | [b'[', ..])
}

/// Whether `script` runs code (`eval`, `source`, or `.` as a command) or
/// binds a name it computes: a binder ([`BINDERS`]) with an argument that
/// holds `$`.
fn runs_or_computes(script: &str) -> bool {
    let mut command = true;
    let mut binder: Option<&str> = None;
    let mut printf_v = false;
    for token in tokens(script) {
        let Token::Word(word) = token else {
            command = true;
            binder = None;
            continue;
        };
        if matches!(word, "eval" | "source") || (command && word == ".") {
            return true;
        }
        if let Some(binder) = binder {
            printf_v |= binder == "printf" && word.starts_with("-v");
            if word.contains('$') && (binder != "printf" || printf_v) {
                return true;
            }
        }
        if BINDERS.contains(&word) {
            binder = Some(word);
            printf_v = false;
        }
        command = command && (RESERVED.contains(&word) || assignment(word));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unquote_reads_quotes_as_posix_does() {
        let rows = [
            (r#"cat "a b"/c"#, "cat a b/c"),
            (r"cat 'a $X \n'", r"cat a $X \n"),
            (r#""\$X \q \\ \"""#, r#"$X \q \ ""#),
            (r"a\ b\/c", "a b/c"),
            ("a\\\nb", "ab"),
            (
                r#"python -c "open('/srv/w'+'ard7/rec.edf')""#,
                "python -c open('/srv/w'+'ard7/rec.edf')",
            ),
        ];
        for (text, read) in rows {
            assert_eq!(unquote(text).as_deref(), Ok(read), "{text}");
        }
        for (text, read) in [("it's", "its"), (r#"a "b"#, "a b"), ("x\\", "x")] {
            assert_eq!(unquote(text), Err(Unbalanced(read.into())), "{text}");
        }
    }

    #[test]
    fn operators_and_redirections() {
        for word in ["&&", "||", "|", ";", ">", ">>", "<", "&>", "!", "("] {
            assert!(is_operator(word), "{word}");
        }
        assert!(!is_operator("cat"));
        assert_eq!(redirect_prefix("2>/dev/null"), Some(2));
        assert_eq!(redirect_prefix(">>log.txt"), Some(2));
        assert_eq!(redirect_prefix("2>&1"), Some(4));
        assert_eq!(redirect_prefix("&>out"), Some(2));
        assert_eq!(redirect_prefix("<in.txt"), Some(1));
        assert_eq!(redirect_prefix("x>y"), None);
        assert_eq!(redirect_prefix("12"), None);
    }

    #[test]
    fn argvs_that_run_a_shell() {
        for argv in [
            &["sh", "-c", "x"][..],
            &["/usr/bin/env", "bash", "-c", "x"],
            &["env", "-S", "bash -c x"],
            &["ssh", "host", "x"],
            &["sudo", "-s", "x"],
        ] {
            assert!(runs_shell(argv.iter().copied()), "{argv:?}");
        }
        for argv in [
            &["python", "train.py", "--title", "Brian's run"][..],
            &["git", "commit", "-m", "cd fix"],
            &["bashful", "x"],
        ] {
            assert!(!runs_shell(argv.iter().copied()), "{argv:?}");
        }
    }

    #[test]
    fn variables_a_script_may_bind() {
        let env: BTreeMap<String, String> = ["OUT", "D", "N", "_"]
            .into_iter()
            .map(|name| (name.to_string(), String::new()))
            .collect();
        for script in [
            "D=/x; cat ${D}u",
            "D+=/x; cat $D",
            "export D=/x; cat $D",
            "for D in /x; do cat $D; done",
            "read D < f; cat $D",
            "env D=/x sh -c cat $D",
            "cat $NOPE",
            "cat $_",
            "cat ${BASH_REMATCH}",
            "eval true; cat $OUT",
            "source f; cat $OUT",
            ". ./f; cat $OUT",
            "x && . f; cat $OUT",
            "declare $N=/x; cat $D",
            "printf -v $N /x; cat $D",
        ] {
            assert!(binds_what_it_reads(script, &env), "{script}");
        }
        for script in [
            "python train.py --out $OUT/model.bin",
            "export CUDA_VISIBLE_DEVICES=0 && python train.py --out $OUT",
            "python train.py lr=0.1 --out ${OUT}",
            "ls . && cat $OUT",
            "printf x $OUT",
            "D=/x; cat y",
            "echo DONE",
        ] {
            assert!(!binds_what_it_reads(script, &env), "{script}");
        }
    }

    #[test]
    fn base_moving_words() {
        for text in [
            "cd data && tar czf a.tgz ward7",
            "x;cd /srv",
            "(cd x)",
            "pushd a; popd",
            "echo $PWD/x",
            "echo ${OLDPWD}",
            "ls ~+/x",
        ] {
            assert!(moves_base(text), "{text}");
        }
        for text in ["tar czf a.tgz ward7", "echo $PWDX", "abcd x", "echo cdrom"] {
            assert!(!moves_base(text), "{text}");
        }
    }
}
