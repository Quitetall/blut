// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How a POSIX shell reads a leaf (docs/EXPORT_BOUNDARY.md §3.3): its quotes
//! and backslashes, the operators a shell field may hold, the programs that
//! hand their arguments to a shell, and the narrow grammar a shell script
//! must parse into to be judged at all ([`script`]). The grammar is an
//! allowlist: a construct it does not name is outside it, and a script with
//! one is unjudgeable.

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

/// The programs that hand an argument to a shell, or expand `$NAME` in one
/// themselves (§3.3): the shells, and the programs that run a command
/// line they are given (`ssh h 'cmd'`, `sbatch --wrap 'cmd'`, `tmux new
/// 'cmd'`, `nix-shell --run 'cmd'`, `runuser -c 'cmd'`, `parallel 'cmd'
/// ::: x`, `npx -c 'cmd'`) or split and expand one (`env -S 'cmd ${X}'`).
const SHELL_RUNNERS: [&str; 51] = [
    // Shells.
    "sh",
    "bash",
    "dash",
    "zsh",
    "ksh",
    "mksh",
    "ash",
    "yash",
    "fish",
    "csh",
    "tcsh",
    "rbash",
    "posh",
    "pdksh",
    "oksh",
    "loksh",
    "busybox",
    "elvish",
    "nu",
    "xonsh",
    "pwsh",
    "powershell",
    "cmd",
    "cmd.exe",
    // Programs that run a command line through a shell, or expand one.
    "ssh",
    "mosh",
    "rsh",
    "su",
    "sudo",
    "doas",
    "runuser",
    "sg",
    "machinectl",
    "watch",
    "flock",
    "env",
    "script",
    "sbatch",
    "bsub",
    "qsub",
    "tmux",
    "screen",
    "byobu",
    "nix-shell",
    "parallel",
    "npx",
    "npm",
    "devbox",
    "watchexec",
    "entr",
    "nodemon",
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

/// Whether `name` is a variable the shell sets itself, whatever the stage
/// environment holds: a script that reads one reads the shell's value.
pub(super) fn sets_itself(name: &str) -> bool {
    SHELL_SET.contains(&name) || name.starts_with("BASH")
}

/// The variables the shell itself reads, which a script may not assign:
/// they change how it splits words, expands `~`, finds a directory, or
/// what it runs before the script.
const SHELL_READS: [&str; 13] = [
    "IFS",
    "HOME",
    "PWD",
    "OLDPWD",
    "CDPATH",
    "ENV",
    "SHELLOPTS",
    "GLOBIGNORE",
    "POSIXLY_CORRECT",
    "PS4",
    "PROMPT_COMMAND",
    "FPATH",
    "HISTFILE",
];

/// The words that move a script's base or run code wherever they stand,
/// since a program may hand any word to a shell as its command.
const ANYWHERE: [&str; 9] = [
    "cd", "pushd", "popd", "chdir", "source", "eval", "exec", "command", "builtin",
];

/// The builtins that bind a variable, run code or change the shell, which
/// may not be a command: `fc` re-runs a command its history holds, edited.
const NOT_COMMANDS: [&str; 24] = [
    ".",
    "declare",
    "typeset",
    "local",
    "readonly",
    "read",
    "mapfile",
    "readarray",
    "getopts",
    "let",
    "unset",
    "alias",
    "unalias",
    "for",
    "select",
    "case",
    "function",
    "coproc",
    "trap",
    "shopt",
    "enable",
    "hash",
    "fc",
    "history",
];

/// The flags of `set` a script may use, alone or together (`-euo`).
const SET_FLAGS: &str = "euxvfC";

/// The options `set -o` may name.
const SET_OPTIONS: [&str; 7] = [
    "errexit",
    "nounset",
    "pipefail",
    "xtrace",
    "verbose",
    "noclobber",
    "noglob",
];

/// The reserved words a command may follow.
const BEFORE_COMMAND: [&str; 9] = [
    "!", "time", "if", "then", "else", "elif", "while", "until", "do",
];

/// How deep the quoted parts of a script are read as scripts of their own.
const MAX_NESTING: u32 = 4;

/// What a script the grammar accepts reads: the variables it names, at
/// every depth of quoting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Script {
    pub reads: Vec<String>,
}

/// `text` read as a shell script under the narrow grammar (§3.3), or
/// `None` when any part of it lies outside the grammar. The grammar holds:
///
/// - commands separated by `;`, `&`, `&&`, `||`, `|`, `|&` and line
///   breaks, each a list of words and redirections (`>`, `>>`, `<`, `>|`,
///   `<>`, `&>`, `&>>`, with a descriptor before them or not, then a target
///   word; `>&N`, `<&N`, `>&-`);
/// - words made of unquoted characters, `'…'`, `"…"` (holding only
///   `$NAME`, `${NAME}` and the escapes `\$`, `` \` ``, `\"`, `\\`), a
///   backslash-escaped character, and `$NAME` or `${NAME}`;
/// - leading `NAME=word` or `NAME+=word` assignments and `export` of
///   `NAME=word` or `NAME`, for a `NAME` the shell does not read itself
///   ([`SHELL_READS`], every `BASH…`);
/// - the reserved words [`BEFORE_COMMAND`], `fi` and `done` alone, and
///   `set` with [`SET_FLAGS`] and `-o` of [`SET_OPTIONS`] only.
///
/// Outside it: an unquoted glob, brace, parenthesis, `~`, `#` or `!` in a
/// word, a backquote, any other `$` form, a here-document or here-string,
/// process substitution, `;;`; a word of [`ANYWHERE`] in any place; a
/// command of [`NOT_COMMANDS`], `printf -v`, `wait -p` or `export` with a
/// flag; a word that binds a name it computes (a `$NAME` before an `=`:
/// `env $N=…`); and, after a program that hands its arguments to a shell
/// ([`SHELL_RUNNERS`]), any later word of [`NOT_COMMANDS`], more than
/// [`MAX_RUNNER_WORDS`] words, or later words whose text, from any word
/// where the shell's command may begin, is not a script itself.
/// Each quoted part of a word is read as a script too (a program may hand
/// it to a shell), [`MAX_NESTING`] levels deep.
pub(super) fn script(text: &str) -> Option<Script> {
    let mut reads = Vec::new();
    if !check(text, 0, &mut reads) {
        return None;
    }
    reads.sort();
    reads.dedup();
    Some(Script { reads })
}

/// The text of an `argv` that runs a shell, as one script: each entry one
/// single-quoted word, so the entries are read together (a name bound in
/// one and read in another, `env D=… sh -c 'cat $D'`), and each is read as
/// a script of its own as well.
pub(super) fn argv_script<'a>(entries: impl IntoIterator<Item = &'a str>) -> String {
    entries
        .into_iter()
        .map(|entry| format!("'{}'", entry.replace('\'', r"'\''")))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Every name `text` spells outside a `$NAME` or `${NAME}` reference: a
/// name a script reads that a launch spells anywhere else may be bound
/// there (`D=…`, `for D in`, `read D`, a node's `env`).
pub(super) fn names_outside_references(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut references = Vec::new();
    for (at, _) in text.match_indices('$') {
        if let Ok(Some((_, len))) = super::forms::var_ref(&text[at..]) {
            references.push(at..at + len);
        }
    }
    let mut names = Vec::new();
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
        if !references.iter().any(|r| r.contains(&i)) {
            names.push(&text[i..end]);
        }
        i = end;
    }
    names
}

fn check(text: &str, depth: u32, reads: &mut Vec<String>) -> bool {
    if depth > MAX_NESTING {
        return false;
    }
    let Some(lexed) = Lexer::lex(text) else {
        return false;
    };
    reads.extend(lexed.reads);
    if !lexed
        .nested
        .iter()
        .all(|nested| check(nested, depth + 1, reads))
    {
        return false;
    }
    match commands(&lexed.tokens) {
        Some(commands) => commands.iter().all(|words| command_ok(words, depth, reads)),
        None => false,
    }
}

/// One word of a script.
#[derive(Debug, Default)]
struct Word {
    /// The text the command is handed, each `$NAME` as written.
    value: String,
    /// Whether any of it was quoted or escaped.
    quoted: bool,
    /// Whether it holds a `$NAME` or `${NAME}`.
    computed: bool,
    /// Where its first `$NAME` and its first `=` are in `value`.
    first_reference: Option<usize>,
    first_equals: Option<usize>,
}

impl Word {
    /// Whether it binds a name it computes: a `$NAME` before its first `=`.
    fn computes_a_binding(&self) -> bool {
        matches!((self.first_reference, self.first_equals), (Some(r), Some(e)) if r < e)
    }

    fn push(&mut self, c: char) {
        if c == '=' {
            self.first_equals.get_or_insert(self.value.len());
        }
        self.value.push(c);
    }

    fn push_str(&mut self, text: &str) {
        for c in text.chars() {
            self.push(c);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Separator {
    Line,
    Semicolon,
    Background,
    And,
    Or,
    Pipe,
}

#[derive(Debug)]
enum Token {
    Word(Word),
    /// A redirection, with its target word if it takes one.
    Redirect,
    Separator(Separator),
}

#[derive(Debug, Default)]
struct Lexed {
    tokens: Vec<Token>,
    /// The variables it names.
    reads: Vec<String>,
    /// The text inside each quoted part, as a shell it is handed to reads it.
    nested: Vec<String>,
}

struct Lexer<'a> {
    text: &'a str,
    at: usize,
    out: Lexed,
}

impl<'a> Lexer<'a> {
    fn lex(text: &'a str) -> Option<Lexed> {
        let mut lexer = Self {
            text,
            at: 0,
            out: Lexed::default(),
        };
        lexer.run()?;
        Some(lexer.out)
    }

    fn peek(&self) -> Option<char> {
        self.text[self.at..].chars().next()
    }

    fn peek_second(&self) -> Option<char> {
        self.text[self.at..].chars().nth(1)
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.at += c.len_utf8();
        Some(c)
    }

    fn separator(&mut self, separator: Separator) {
        self.out.tokens.push(Token::Separator(separator));
    }

    /// Skip blanks and escaped line breaks.
    fn blanks(&mut self) {
        loop {
            match self.peek() {
                Some(' ' | '\t') => self.at += 1,
                Some('\\') if self.peek_second() == Some('\n') => self.at += 2,
                _ => return,
            }
        }
    }

    /// Whether a word ends here.
    fn at_word_end(&self) -> bool {
        matches!(
            self.peek(),
            None | Some(' ' | '\t' | '\n' | ';' | '&' | '|' | '<' | '>')
        )
    }

    fn run(&mut self) -> Option<()> {
        loop {
            self.blanks();
            let Some(c) = self.peek() else {
                return Some(());
            };
            match c {
                '\n' => {
                    self.bump();
                    self.separator(Separator::Line);
                }
                ';' => {
                    self.bump();
                    if matches!(self.peek(), Some(';' | '&')) {
                        return None;
                    }
                    self.separator(Separator::Semicolon);
                }
                '&' => {
                    self.bump();
                    match self.peek() {
                        Some('&') => {
                            self.bump();
                            self.separator(Separator::And);
                        }
                        Some('>') => {
                            self.bump();
                            if self.peek() == Some('>') {
                                self.bump();
                            }
                            self.target()?;
                        }
                        _ => self.separator(Separator::Background),
                    }
                }
                '|' => {
                    self.bump();
                    match self.peek() {
                        Some('|') => {
                            self.bump();
                            self.separator(Separator::Or);
                        }
                        Some('&') => {
                            self.bump();
                            self.separator(Separator::Pipe);
                        }
                        _ => self.separator(Separator::Pipe),
                    }
                }
                '<' | '>' => self.redirect()?,
                _ => {
                    let word = self.word()?;
                    // Digits glued to `<` or `>` name the descriptor.
                    let descriptor = !word.quoted
                        && !word.value.is_empty()
                        && word.value.bytes().all(|b| b.is_ascii_digit())
                        && matches!(self.peek(), Some('<' | '>'));
                    if descriptor {
                        self.redirect()?;
                    } else {
                        self.out.tokens.push(Token::Word(word));
                    }
                }
            }
        }
    }

    /// A redirection at `<` or `>`.
    fn redirect(&mut self) -> Option<()> {
        let op = self.bump()?;
        match (op, self.peek()) {
            // A here-document, a here-string, process substitution.
            ('<', Some('<' | '(')) | ('>', Some('(')) => return None,
            ('>', Some('>' | '|')) | ('<', Some('>')) => {
                self.bump();
            }
            (_, Some('&')) => {
                self.bump();
                let start = self.at;
                while matches!(self.peek(), Some('0'..='9')) {
                    self.bump();
                }
                if self.peek() == Some('-') {
                    self.bump();
                }
                if self.at > start {
                    // A descriptor copied or closed: `>&2`, `<&0`, `>&-`.
                    if !self.at_word_end() {
                        return None;
                    }
                    self.out.tokens.push(Token::Redirect);
                    return Some(());
                }
                // `>&file` names a file, as `&>` does.
            }
            _ => {}
        }
        self.target()
    }

    /// The target word of a redirection.
    fn target(&mut self) -> Option<()> {
        self.blanks();
        if self.at_word_end() {
            return None;
        }
        let word = self.word()?;
        if word.value.is_empty() && !word.quoted {
            return None;
        }
        self.out.tokens.push(Token::Redirect);
        Some(())
    }

    /// The `$NAME` or `${NAME}` at a `$`, into `word`; a `$` before white
    /// space or at the end is itself. Any other `$` form is outside.
    fn reference(&mut self, word: &mut Word, quoted: Option<&mut String>) -> Option<()> {
        match super::forms::var_ref(&self.text[self.at..]) {
            Ok(Some((name, len))) => {
                let written = &self.text[self.at..self.at + len];
                self.out.reads.push(name.to_string());
                word.first_reference.get_or_insert(word.value.len());
                word.computed = true;
                word.push_str(written);
                if let Some(content) = quoted {
                    content.push_str(written);
                }
                self.at += len;
                Some(())
            }
            Ok(None) => {
                self.bump();
                word.push('$');
                if let Some(content) = quoted {
                    content.push('$');
                }
                Some(())
            }
            Err(_) => None,
        }
    }

    fn word(&mut self) -> Option<Word> {
        let mut word = Word::default();
        // `!` alone is the reserved word; `[`, `]`, `[[` and `]]` alone are
        // `test` and its end, which match no file.
        for alone in ["!", "[[", "]]", "[", "]"] {
            if self.text[self.at..].starts_with(alone) {
                self.at += alone.len();
                if !self.at_word_end() {
                    return None;
                }
                word.value.push_str(alone);
                return Some(word);
            }
        }
        while !self.at_word_end() {
            let c = self.peek()?;
            match c {
                '\\' => {
                    self.bump();
                    match self.bump()? {
                        '\n' => {}
                        c => {
                            word.push(c);
                            word.quoted = true;
                        }
                    }
                }
                '\'' => {
                    self.bump();
                    let start = self.at;
                    let end = start + self.text[start..].find('\'')?;
                    let content = &self.text[start..end];
                    self.at = end + 1;
                    word.push_str(content);
                    word.quoted = true;
                    self.out.nested.push(content.to_string());
                }
                '"' => {
                    self.bump();
                    let mut content = String::new();
                    loop {
                        match self.peek()? {
                            '"' => {
                                self.bump();
                                break;
                            }
                            '\\' => {
                                self.bump();
                                match self.bump()? {
                                    '\n' => {}
                                    c @ ('$' | '`' | '"' | '\\') => {
                                        word.push(c);
                                        content.push(c);
                                    }
                                    c => {
                                        word.push('\\');
                                        word.push(c);
                                        content.push('\\');
                                        content.push(c);
                                    }
                                }
                            }
                            '$' => self.reference(&mut word, Some(&mut content))?,
                            '`' => return None,
                            c if c.is_control() && c != '\n' && c != '\t' => return None,
                            c => {
                                self.bump();
                                word.push(c);
                                content.push(c);
                            }
                        }
                    }
                    word.quoted = true;
                    self.out.nested.push(content);
                }
                '$' => self.reference(&mut word, None)?,
                '`' | '(' | ')' | '{' | '}' | '*' | '?' | '[' | ']' | '~' | '#' | '!' => {
                    return None;
                }
                c if c.is_control() => return None,
                c => {
                    self.bump();
                    word.push(c);
                }
            }
        }
        Some(word)
    }
}

/// The commands of a script's tokens: the words of each (a redirection's
/// target is not one). `None` for an empty command between operators, an
/// operator at the start, or one at the end that needs a command after it.
fn commands(tokens: &[Token]) -> Option<Vec<Vec<&Word>>> {
    let mut out = Vec::new();
    let mut current: Vec<&Word> = Vec::new();
    let mut started = false;
    let mut owes_command = false;
    for token in tokens {
        match token {
            Token::Word(word) => {
                current.push(word);
                started = true;
            }
            Token::Redirect => started = true,
            Token::Separator(separator) => {
                if !started {
                    // Only a line break may follow nothing: a blank line,
                    // or a command going on to the next one.
                    if *separator != Separator::Line {
                        return None;
                    }
                    continue;
                }
                out.push(std::mem::take(&mut current));
                started = false;
                owes_command =
                    matches!(separator, Separator::And | Separator::Or | Separator::Pipe);
            }
        }
    }
    if started {
        out.push(current);
        owes_command = false;
    }
    (!owes_command).then_some(out)
}

/// Whether `word` is an assignment (`NAME=…`, `NAME+=…`), and its name.
fn assignment(word: &Word) -> Option<&str> {
    let bytes = word.value.as_bytes();
    let len = bytes
        .iter()
        .take_while(|b| super::forms::name_char(**b))
        .count();
    let named = len > 0 && super::forms::name_start(bytes[0]);
    let binds = matches!(&bytes[len..], [b'=', ..] | [b'+', b'=', ..]);
    (named && binds).then(|| &word.value[..len])
}

/// Whether a script, or the environment of a command that runs one, may
/// set `name`: not a variable the shell reads itself.
pub(super) fn assignable(name: &str) -> bool {
    !SHELL_READS.contains(&name) && !name.starts_with("BASH")
}

/// Whether `word` names a program of [`SHELL_RUNNERS`] by its file name.
fn names_a_runner(word: &Word) -> bool {
    let name = word.value.rsplit('/').next().unwrap_or(&word.value);
    SHELL_RUNNERS.contains(&name)
}

/// Whether `set` is given only [`SET_FLAGS`], `-o` with one of
/// [`SET_OPTIONS`], and `pipefail` after `-o` in a flag cluster (`-euo
/// pipefail`).
fn set_ok(words: &[&Word]) -> bool {
    let mut owes_option = false;
    for word in words {
        if word.computed {
            return false;
        }
        if owes_option {
            if !SET_OPTIONS.contains(&word.value.as_str()) {
                return false;
            }
            owes_option = false;
            continue;
        }
        let Some(flags) = word.value.strip_prefix(['-', '+']) else {
            return false;
        };
        let (flags, takes_option) = match flags.strip_suffix('o') {
            Some(flags) => (flags, true),
            None => (flags, false),
        };
        if (flags.is_empty() && !takes_option) || !flags.chars().all(|c| SET_FLAGS.contains(c)) {
            return false;
        }
        owes_option = takes_option;
    }
    !owes_option
}

fn command_ok(words: &[&Word], depth: u32, reads: &mut Vec<String>) -> bool {
    if words
        .iter()
        .any(|word| ANYWHERE.contains(&word.value.as_str()) || word.computes_a_binding())
    {
        return false;
    }
    let mut i = 0;
    loop {
        match words.get(i) {
            Some(word) if !word.quoted && BEFORE_COMMAND.contains(&word.value.as_str()) => {
                i += 1;
                // `time -p`.
                if word.value == "time" && words.get(i).is_some_and(|w| w.value == "-p") {
                    i += 1;
                }
            }
            Some(word) => match assignment(word) {
                Some(name) if !assignable(name) => return false,
                Some(_) => i += 1,
                None => break,
            },
            None => return true,
        }
    }
    let command = words[i];
    let rest = &words[i + 1..];
    // A command a variable names is judged in the form its value fills in.
    if NOT_COMMANDS.contains(&command.value.as_str()) {
        return false;
    }
    match command.value.as_str() {
        "fi" | "done" => return rest.is_empty(),
        "export" => {
            return rest.iter().all(|word| match assignment(word) {
                Some(name) => assignable(name),
                None => {
                    !word.computed
                        && word.value.bytes().all(super::forms::name_char)
                        && word
                            .value
                            .bytes()
                            .next()
                            .is_some_and(super::forms::name_start)
                        && assignable(&word.value)
                }
            });
        }
        "set" => return set_ok(rest),
        // `printf -v D` and `wait -p D` bind `D`.
        "printf" if rest.iter().any(|word| word.value.starts_with("-v")) => return false,
        "wait" if rest.iter().any(|word| word.value.starts_with("-p")) => return false,
        _ => {}
    }
    // A program that hands its arguments to a shell: its command may begin
    // at any later word (`ssh HOST printf -v …`), so the text from each
    // word that begins a construct the grammar limits is a script itself.
    if let Some(at) = words[i..].iter().position(|word| names_a_runner(word)) {
        let after = &words[i + at + 1..];
        if after.len() > MAX_RUNNER_WORDS
            || after
                .iter()
                .any(|word| NOT_COMMANDS.contains(&word.value.as_str()))
        {
            return false;
        }
        for k in 0..after.len() {
            if k > 0 && !begins_a_construct(after[k]) {
                continue;
            }
            let joined: Vec<&str> = after[k..].iter().map(|word| word.value.as_str()).collect();
            if !check(&joined.join(" "), depth + 1, reads) {
                return false;
            }
        }
    }
    true
}

/// How many words may follow a program that hands them to a shell.
const MAX_RUNNER_WORDS: usize = 128;

/// Whether `word`, as a command's first word, begins a construct the
/// grammar limits: a reserved word, an assignment, or `printf`, `wait`,
/// `export` or `set`.
fn begins_a_construct(word: &Word) -> bool {
    BEFORE_COMMAND.contains(&word.value.as_str())
        || matches!(word.value.as_str(), "printf" | "wait" | "export" | "set")
        || assignment(word).is_some()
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

    fn reads(text: &str) -> Option<Vec<String>> {
        script(text).map(|script| script.reads)
    }

    #[test]
    fn scripts_inside_the_grammar() {
        let rows: &[(&str, &[&str])] = &[
            ("python train.py --out $OUT/model.bin", &["OUT"]),
            ("python train.py --out ${OUT}/m.bin && echo done", &["OUT"]),
            ("export CUDA_VISIBLE_DEVICES=0 && python train.py", &[]),
            ("CUDA_VISIBLE_DEVICES=0 python train.py lr=0.1", &[]),
            ("set -euo pipefail\npython a.py\n\npython b.py", &[]),
            (
                "python a.py 2>&1 | tee log.txt; echo \"$OUT\" > out.txt",
                &["OUT"],
            ),
            ("python a.py >>log 2>/dev/null &", &[]),
            ("if test -f x; then python a.py; else exit 3; fi", &[]),
            ("! grep -q x log && ls . -la", &[]),
            ("git commit -m 'fix: a; b' -m \"see $OUT\"", &["OUT"]),
            ("echo a\\ b 'c d' \"e f\"", &[]),
            ("make all \\\n  test", &[]),
            ("printf 'a\\n' >> order.txt && printf a > a.txt", &[]),
            ("bash -c 'python a.py --out \"$OUT\"'", &["OUT"]),
            ("python a.py --name 'my run 1' &>log", &[]),
            ("cat $ x", &[]),
            ("until [ -e go ]; do sleep 0.1; done", &[]),
            ("[[ -f x ]] && cat x", &[]),
            ("set -e; set +x; set -o pipefail -u", &[]),
        ];
        for &(text, names) in rows {
            let expected: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            assert_eq!(reads(text), Some(expected), "{text:?}");
        }
    }

    #[test]
    fn scripts_outside_the_grammar() {
        for text in [
            // Globs, braces, tilde, comments, history, code.
            "ls ic?",
            "ls i*u",
            "ls [i]cu",
            "ls [ab]",
            "ls x]",
            "cat {a,b}",
            "cat ~/x",
            "cat x~",
            "python a.py # note",
            "echo done!",
            "echo `id`",
            "echo $(id)",
            "echo ${D:-x}",
            "echo $1",
            "(cd x)",
            "f() { cat x; }",
            "cat <<EOF\nx\nEOF",
            "cat <<<x",
            "diff <(ls a) <(ls b)",
            "case x in a) ;; esac",
            // Base moves and code, in any quoting.
            "cd x",
            "c'd' x",
            "\"c\"d x",
            "\\cd x",
            "pu\"sh\"d x",
            "x && popd",
            "ssh h cd /x \\; cat y",
            "source f",
            ". ./f",
            "x=1 . ./f",
            "if . ./f; then x; fi",
            "command . ./f",
            "command -p . ./f",
            "exec . ./f",
            "builtin source f",
            "eval x",
            "watch . f",
            "sudo read D",
            // Binders.
            "read D < f",
            "for D in a b; do cat $D; done",
            "local D=x",
            "declare D=x",
            "mapfile D < f",
            "printf -v D x",
            "export -n D",
            "export $N=x",
            "env $N=/x sh -c x",
            "env \"$N=/x\" sh -c x",
            "IFS=/ cat x",
            "HOME=/x cat y",
            "BASH_ENV=f bash x",
            "set -- a b",
            "set -o history",
            "set -H",
            "set -k",
            "set -o",
            "fc -s x=c xd",
            "history -s cd x",
            "hash -p ./f cat",
            "wait -p D",
            // Nested scripts.
            "sh -c 'cd x'",
            "sh -c \"cat *.py\"",
            "bash -c cd\\ x",
            "echo \"it's\"",
            "python -c \"print('x')\"",
            // Syntax.
            "; a",
            "a ; ; b",
            "a &&",
            "a | | b",
            "a >",
            "a >&2x",
            "echo 'open",
            "echo \"open",
            "echo x\\",
            "a\rb",
        ] {
            assert_eq!(reads(text), None, "{text:?}");
        }
    }

    #[test]
    fn nesting_is_bounded() {
        let mut text = "x".to_string();
        for _ in 0..=MAX_NESTING {
            text = format!("sh -c {}", argv_script([text.as_str()]));
        }
        assert_eq!(reads(&text), None);
        let mut text = "x".to_string();
        for _ in 0..2 {
            text = format!("sh -c {}", argv_script([text.as_str()]));
        }
        assert!(reads(&text).is_some(), "{text}");
    }

    #[test]
    fn an_argv_is_read_whole() {
        let joined = argv_script(["env", "D=/x", "sh", "-c", "cat $D/y", "it's"]);
        assert_eq!(joined, r#"'env' 'D=/x' 'sh' '-c' 'cat $D/y' 'it'\''s'"#);
        // Each entry is a script of its own, and the entries after a shell
        // are its script too.
        assert_eq!(
            reads(&argv_script(["sh", "-c", "cat $D/y"])),
            Some(vec!["D".into()])
        );
        assert_eq!(reads(&argv_script(["sh", "-c", "cd x"])), None);
        assert_eq!(reads(&argv_script(["ssh", "h", "cd", "x"])), None);
        assert_eq!(reads(&argv_script(["ssh", "h", ".", "f"])), None);
        assert_eq!(reads(&argv_script(["env", "$N=/x", "sh"])), None);
        // A runner's command may begin at any later word.
        assert_eq!(
            reads(&argv_script(["ssh", "h", "printf", "-v", "$N", "x"])),
            None
        );
        assert_eq!(reads(&argv_script(["ssh", "h", "IFS=/", "cat", "x"])), None);
        assert_eq!(reads(&argv_script(["sudo", "-u", "x", "set", "-k"])), None);
        assert!(
            reads(&argv_script([
                "sudo", "-u", "x", "python", "a.py", "--lr", "0.1"
            ]))
            .is_some()
        );
        let long: Vec<String> = (0..=MAX_RUNNER_WORDS).map(|i| format!("w{i}")).collect();
        assert_eq!(reads(&format!("ssh h {}", long.join(" "))), None);
        assert!(reads(&argv_script(["sh", "-c", "ls ."])).is_some());
    }

    #[test]
    fn names_outside_references_skip_references() {
        assert_eq!(
            names_outside_references("D=/x; cat ${D}u $E/y 'F'"),
            ["D", "x", "cat", "u", "y", "F"]
        );
        assert!(
            names_outside_references("$OUT/model.bin")
                .iter()
                .all(|n| *n != "OUT")
        );
    }

    #[test]
    fn variables_the_shell_sets_or_reads() {
        for name in ["_", "REPLY", "PWD", "OLDPWD", "BASH_REMATCH", "BASHPID"] {
            assert!(sets_itself(name), "{name}");
        }
        assert!(!sets_itself("OUT"));
        for name in ["IFS", "HOME", "CDPATH", "BASH_ENV", "ENV"] {
            assert!(!assignable(name), "{name}");
        }
        assert!(assignable("CUDA_VISIBLE_DEVICES"));
    }
}
