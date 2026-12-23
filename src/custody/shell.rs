// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How a POSIX shell reads a leaf (docs/EXPORT_BOUNDARY.md §3.3): its quotes
//! and backslashes, the operators a shell field may hold, and the words that
//! move a script's base.

/// A leaf a shell could not read: an unterminated quote or a trailing `\`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unbalanced;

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
    while let Some(c) = chars.next() {
        match c {
            '\'' => loop {
                match chars.next() {
                    Some('\'') => break,
                    Some(c) => out.push(c),
                    None => return Err(Unbalanced),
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
                        None => return Err(Unbalanced),
                    },
                    Some(c) => out.push(c),
                    None => return Err(Unbalanced),
                }
            },
            '\\' => match chars.next() {
                Some('\n') => {}
                Some(c) => out.push(c),
                None => return Err(Unbalanced),
            },
            c => out.push(c),
        }
    }
    Ok(out)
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
        for text in ["it's", r#"a "b"#, "x\\"] {
            assert_eq!(unquote(text), Err(Unbalanced), "{text}");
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
