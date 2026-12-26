// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How a POSIX shell reads a leaf (docs/EXPORT_BOUNDARY.md §3.3): its quotes
//! and backslashes, the operators a shell field may hold, the programs that
//! hand their arguments to a shell, and the narrow grammar a shell script
//! must parse into to be judged at all ([`script`]). The grammar is an
//! allowlist: a construct it does not name is outside it, and a script with
//! one is unjudgeable.

use std::collections::{BTreeSet, HashMap};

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
/// ::: x`, `npx -c 'cmd'`) or split and expand one (`env -S 'cmd ${X}'`),
/// and the launchers that run a command, or a shell, as another user, in a
/// container or namespace, elsewhere or in an environment they set up
/// (`docker run i cmd`, `systemd-run`, `conda run`), which all replace the
/// environment ([`replaces_env`]).
const SHELL_RUNNERS: [&str; 83] = [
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
    // Programs that run a command as another user, in a container or
    // namespace, on other hosts, or in an environment they set up.
    "systemd-run",
    "systemd-nspawn",
    "setpriv",
    "pkexec",
    "chroot",
    "unshare",
    "nsenter",
    "firejail",
    "bwrap",
    "docker",
    "podman",
    "nerdctl",
    "kubectl",
    "lxc-attach",
    "schroot",
    "singularity",
    "apptainer",
    "flatpak",
    "distrobox",
    "toolbox",
    "srun",
    "salloc",
    "mpirun",
    "mpiexec",
    "pdsh",
    "clush",
    "conda",
    "mamba",
    "micromamba",
    "pipenv",
    "direnv",
    "dotenv",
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
const SHELL_READS: [&str; 19] = [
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
    // zsh reads `$ZDOTDIR/.zshenv` at every start, and runs `$NULLCMD` or
    // `$READNULLCMD` for a redirection with no command (AL-R13).
    "ZDOTDIR",
    "NULLCMD",
    "READNULLCMD",
    "PSModulePath",
    // Debian's bash sources `~/.bashrc` when either is set, even for a
    // non-interactive `bash -c` (`SSH_SOURCE_BASHRC`).
    "SSH_CLIENT",
    "SSH2_CLIENT",
];

/// The prefixes of the variables a shell reads itself: bash's, zsh's, and
/// the XDG directories fish, nu, elvish and xonsh read their startup files
/// from (AL-R13).
const SHELL_READS_PREFIXES: [&str; 6] = ["BASH", "ZSH", "XDG_", "XONSH", "NU_", "POWERSHELL"];

/// The words that move a script's base or run code wherever they stand,
/// since a program may hand any word to a shell as its command.
const ANYWHERE: [&str; 9] = [
    "cd", "pushd", "popd", "chdir", "source", "eval", "exec", "command", "builtin",
];

/// The builtins that bind a variable, run code or change the shell, which
/// may not be a command: `fc` re-runs a command its history holds, edited;
/// `compgen -C`/`-F` runs a command or a function it is given, and
/// `complete` registers one.
const NOT_COMMANDS: [&str; 26] = [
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
    "compgen",
    "complete",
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

/// What a script the grammar accepts reads and binds: the variables it
/// names, and the names it assigns or exports, at every depth of quoting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Script {
    pub reads: Vec<String>,
    /// The names it binds (`D=…`, `export D=…`, `export D`), as the shell
    /// reads them (`export D'X'=…` binds `DX`, AL-R10).
    pub binds: Vec<String>,
    /// Whether it runs a runner that may replace the environment
    /// ([`replaces_env`], [`runs_through_wrappers`]); such a script holds
    /// no `$`, but a reading of a leaf whose `$NAME`s the environment
    /// filled may be one (`$RUN 'cat $X'`).
    pub replaces: bool,
}

/// How many bytes of text the grammar reads for one script, its nested
/// readings included (AL-R14): past it the script is outside the grammar.
const MAX_READ: usize = 4 * 1024 * 1024;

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
/// where the shell's command may begin, is not a script itself; and any
/// `$` at all in a script that runs a runner which may replace the
/// environment ([`replaces_env`]), or which its command runs through any
/// program but a wrapper that keeps it ([`runs_through_wrappers`]).
/// Each quoted part of a word is read as a script too (a program may hand
/// it to a shell), [`MAX_NESTING`] levels deep.
///
/// The text read, nested readings included, is bounded ([`MAX_READ`]), and
/// a text read again at the same depth is not read twice (AL-R14).
pub(super) fn script(text: &str) -> Option<Script> {
    let mut reader = Reader::default();
    if !reader.check(text, 0) || (reader.replaces && text.contains('$')) {
        return None;
    }
    Some(Script {
        reads: reader.reads.into_iter().collect(),
        binds: reader.binds.into_iter().collect(),
        replaces: reader.replaces,
    })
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

/// One reading of a script and of everything nested in it: what it reads
/// and binds, how much text it read, and what it found of each text it
/// read at each depth.
#[derive(Default)]
struct Reader {
    reads: BTreeSet<String>,
    binds: BTreeSet<String>,
    read: usize,
    checked: HashMap<(String, u32, bool), bool>,
    /// Whether any command of any reading runs a runner that may replace
    /// the environment ([`replaces_env`], [`runs_through_wrappers`]).
    replaces: bool,
    /// Whether the text being read is the words after a runner, read from
    /// one that may not be a command.
    hypothetical: bool,
}

impl Reader {
    fn check(&mut self, text: &str, depth: u32) -> bool {
        if depth > MAX_NESTING {
            return false;
        }
        let key = (text.to_string(), depth, self.hypothetical);
        if let Some(held) = self.checked.get(&key) {
            return *held;
        }
        self.read = self.read.saturating_add(text.len());
        if self.read > MAX_READ {
            return false;
        }
        let held = self.check_text(text, depth);
        self.checked.insert(key, held);
        held
    }

    fn check_text(&mut self, text: &str, depth: u32) -> bool {
        let Some(lexed) = Lexer::lex(text) else {
            return false;
        };
        self.reads.extend(lexed.reads);
        for nested in &lexed.nested {
            if !self.check(nested, depth + 1) {
                return false;
            }
        }
        match commands(&lexed.tokens) {
            Some(commands) => commands.iter().all(|words| self.command_ok(words, depth)),
            None => false,
        }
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
    !SHELL_READS.contains(&name)
        && !SHELL_READS_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Whether `word` names a program of [`SHELL_RUNNERS`] by its file name.
fn names_a_runner(word: &Word) -> bool {
    SHELL_RUNNERS.contains(&program(word))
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

impl Reader {
    fn command_ok(&mut self, words: &[&Word], depth: u32) -> bool {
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
                    // `time -p`, `time --` and `time -p --`: the command is
                    // the word after them (AL-R11). Any other flag after
                    // `time` is one the grammar does not read (`time -f`).
                    if word.value == "time" {
                        while words
                            .get(i)
                            .is_some_and(|w| matches!(w.value.as_str(), "-p" | "--"))
                        {
                            i += 1;
                        }
                        if words.get(i).is_some_and(|w| w.value.starts_with('-')) {
                            return false;
                        }
                    }
                }
                Some(word) => match assignment(word) {
                    Some(name) if !assignable(name) => return false,
                    Some(name) => {
                        self.binds.insert(name.to_string());
                        i += 1;
                    }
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
                for word in rest {
                    let name = match assignment(word) {
                        Some(name) => name,
                        None if !word.computed
                            && word.value.bytes().all(super::forms::name_char)
                            && word
                                .value
                                .bytes()
                                .next()
                                .is_some_and(super::forms::name_start) =>
                        {
                            word.value.as_str()
                        }
                        None => return false,
                    };
                    if !assignable(name) {
                        return false;
                    }
                    self.binds.insert(name.to_string());
                }
                return true;
            }
            "set" => return set_ok(rest),
            // `printf -v D` binds `D`; so does `wait -p D`, alone or in a
            // cluster of flags (`wait -fp D`, AL-R12).
            "printf" if rest.iter().any(|word| word.value.starts_with("-v")) => return false,
            "wait"
                if rest.iter().any(|word| {
                    word.value.starts_with('-')
                        && !word.value.starts_with("--")
                        && word.value.contains('p')
                }) =>
            {
                return false;
            }
            _ => {}
        }
        // A program that hands its arguments to a shell: its command may
        // begin at any later word (`ssh HOST printf -v …`), so the text from
        // each word that begins a construct the grammar limits is a script
        // itself.
        if let Some(at) = words[i..].iter().position(|word| names_a_runner(word)) {
            let after = &words[i + at + 1..];
            if after.len() > MAX_RUNNER_WORDS
                || after
                    .iter()
                    .any(|word| NOT_COMMANDS.contains(&word.value.as_str()))
            {
                return false;
            }
            // A runner that may run its command with an environment other
            // than its own (`sudo`, `env -i`, `ssh`, `docker`, a shell that
            // reads startup files), or one the command runs through any
            // program but a wrapper that keeps it (`docker run i sh`): no
            // `$` of the whole script is read with the environment the judge
            // knows, since text reaches the runner through its arguments, a
            // pipe or a file (AL-E4, [`script`]). A reading of the words
            // after a runner from a word that is not a command does not run
            // them through wrappers.
            if (i + at..words.len()).any(|k| {
                names_a_runner(words[k])
                    && (replaces_env(&words[k..])
                        || (!self.hypothetical && !runs_through_wrappers(&words[i..], k - i)))
            }) {
                self.replaces = true;
            }
            let hypothetical = std::mem::replace(&mut self.hypothetical, true);
            let mut held = true;
            for k in 0..after.len() {
                if k > 0 && !begins_a_construct(after[k]) {
                    continue;
                }
                let joined: Vec<&str> = after[k..].iter().map(|word| word.value.as_str()).collect();
                if !self.check(&joined.join(" "), depth + 1) {
                    held = false;
                    break;
                }
            }
            self.hypothetical = hypothetical;
            if !held {
                return false;
            }
        }
        true
    }
}

/// The POSIX shells, which read no startup file and run their command with
/// the environment they were given, unless told otherwise
/// ([`shell_keeps_env`]).
const POSIX_SHELLS: [&str; 12] = [
    "sh", "bash", "dash", "ash", "ksh", "mksh", "yash", "posh", "pdksh", "oksh", "loksh", "rbash",
];

/// The file name of the program `word` names (`/bin/sh` is `sh`).
fn program(word: &Word) -> &str {
    word.value.rsplit('/').next().unwrap_or(&word.value)
}

/// Whether the runner `words[0]` may run its command with an environment
/// other than its own. It keeps it only when the judge reads its words
/// exactly as one of these (an allowlist; anything else fails closed):
///
/// - a POSIX shell given only flags that keep it ([`shell_keeps_env`]);
/// - `env` given only flags that keep it and assignments of names a shell
///   does not read itself ([`env_command`]);
/// - `flock` running a command, not `-c` ([`flock_command`]);
/// - `watch`, which runs `sh -c`;
/// - `busybox` running `sh` or `ash` as one of these.
///
/// Every other runner resets the environment (`sudo`, `su`, `doas`,
/// `setpriv`), runs the command elsewhere (`ssh`, a batch submitter,
/// `tmux`, a container or namespace launcher), runs a startup file or hook
/// that may set anything (`zsh`, `nix-shell`, `conda`, `direnv`), or runs
/// `$SHELL` (`script`, `parallel`, `entr`, `flock -c`).
fn replaces_env(words: &[&Word]) -> bool {
    match program(words[0]) {
        "busybox" => {
            !matches!(
                words.get(1).map(|word| word.value.as_str()),
                Some("sh" | "ash")
            ) || replaces_env(&words[1..])
        }
        "env" => env_command(words).is_err(),
        "flock" => flock_command(words).is_err(),
        "watch" => false,
        name if POSIX_SHELLS.contains(&name) => !shell_keeps_env(&words[1..]),
        _ => true,
    }
}

/// Whether a POSIX shell given `words` reads no startup file and is not
/// interactive: every flag before its first operand is one of
/// [`SET_FLAGS`], `-c`, `-s`, `-o` (last in its cluster) with one of
/// [`SET_OPTIONS`], `--norc`, `--noprofile` or `--posix`, and no word up
/// to that operand begins with a `$NAME` (it may expand to a flag). Any
/// other flag fails closed: `-l`, `-i`, `--login`, `--rcfile`, `ksh -E`,
/// `bash -k`.
fn shell_keeps_env(words: &[&Word]) -> bool {
    let mut owes_option = false;
    for word in words {
        if word.first_reference == Some(0) {
            return false;
        }
        let flag = word.value.as_str();
        if owes_option {
            if !SET_OPTIONS.contains(&flag) {
                return false;
            }
            owes_option = false;
            continue;
        }
        match flag {
            "--" | "-" => return true,
            "--norc" | "--noprofile" | "--posix" => continue,
            _ if flag.starts_with("--") => return false,
            _ => {}
        }
        let Some(cluster) = flag.strip_prefix(['-', '+']) else {
            return true;
        };
        for (n, c) in cluster.char_indices() {
            match c {
                'o' if n + 1 == cluster.len() => owes_option = true,
                'c' | 's' if flag.starts_with('-') => {}
                c if SET_FLAGS.contains(c) => {}
                _ => return false,
            }
        }
    }
    !owes_option
}

/// The flags of GNU `env` that keep the environment, as it spells them:
/// `-C` and `--chdir` move the command's base, `-a` and `--argv0` may name
/// a login shell (`-sh`), and `-i`, `-`, `-u`, `-S` (whose string may hold
/// `-i`), `--env0-from` and every abbreviation (`--ignore-env`, `--unse=X`)
/// change it.
const ENV_KEEPS: [&str; 8] = [
    "-0",
    "-v",
    "--null",
    "--debug",
    "--list-signal-handling",
    "--block-signal",
    "--default-signal",
    "--ignore-signal",
];

/// The flags of [`ENV_KEEPS`] that take an optional `=SIG`.
const ENV_KEEPS_VALUED: [&str; 3] = ["--block-signal", "--default-signal", "--ignore-signal"];

/// The index in `words` (an `env` command) of the command `env` runs with
/// the environment it was given, plus its assignments (`None` when it runs
/// none): every word before it is a flag of [`ENV_KEEPS`], `--`, or an
/// assignment of a name a shell does not read itself (`env BASH_ENV=f bash`
/// runs `f` first). `Err` for any other flag, or a word among them that
/// begins with a `$NAME` (it may expand to a flag).
fn env_command(words: &[&Word]) -> Result<Option<usize>, Unread> {
    let mut k = 1;
    while let Some(word) = words.get(k) {
        if word.first_reference == Some(0) {
            return Err(Unread);
        }
        let flag = word.value.as_str();
        if flag == "--" {
            k += 1;
            break;
        }
        if !flag.starts_with('-') {
            break;
        }
        let keeps = ENV_KEEPS.contains(&flag)
            || ENV_KEEPS_VALUED.iter().any(|long| {
                flag.strip_prefix(long)
                    .is_some_and(|rest| rest.starts_with('='))
            });
        if !keeps {
            return Err(Unread);
        }
        k += 1;
    }
    while let Some(word) = words.get(k) {
        match assignment(word) {
            Some(name) if assignable(name) => k += 1,
            Some(_) => return Err(Unread),
            None => break,
        }
    }
    match words.get(k) {
        None => Ok(None),
        // `env` reads any word with an `=` before its command as an
        // assignment.
        Some(command) if command.value.contains('=') => Err(Unread),
        Some(_) => Ok(Some(k)),
    }
}

/// A wrapper's words the judge does not read exactly.
#[derive(Debug)]
struct Unread;

/// The index in `words` (a `flock` command) of the command `flock` runs
/// (`None` when it runs none): after its flags, as util-linux spells them,
/// and its lock file. `Err` for `-c` or `--command` there, which runs
/// `$SHELL` (any shell, with its startup files), and for any other flag or
/// a computed word.
fn flock_command(words: &[&Word]) -> Result<Option<usize>, Unread> {
    let mut k = 1;
    loop {
        let Some(word) = words.get(k) else {
            return Ok(None);
        };
        if word.computed {
            return Err(Unread);
        }
        let flag = word.value.as_str();
        match flag {
            "--" => {
                k += 1;
                break;
            }
            "-s" | "-x" | "-e" | "-u" | "-n" | "-o" | "-F" | "--shared" | "--exclusive"
            | "--unlock" | "--nonblock" | "--nb" | "--close" | "--no-fork" | "--verbose"
            | "--fcntl" => k += 1,
            "-w" | "-E" | "--timeout" | "--wait" | "--conflict-exit-code" => k += 2,
            _ if ["--timeout=", "--wait=", "--conflict-exit-code="]
                .iter()
                .any(|long| flag.starts_with(long)) =>
            {
                k += 1;
            }
            _ if flag.starts_with('-') => return Err(Unread),
            _ => break,
        }
    }
    let command = k + 1;
    match words.get(command).map(|word| word.value.as_str()) {
        None => Ok(None),
        Some("-c" | "--command") => Err(Unread),
        Some(_) => Ok(Some(command)),
    }
}

/// The index in `words` (a `nice` command) of the command `nice` runs,
/// after `-n N`, `-nN`, `-N`, `--adjustment[=]N` or `--`; `None` otherwise.
fn nice_command(words: &[&Word]) -> Option<usize> {
    let mut k = 1;
    loop {
        let word = words.get(k)?;
        if word.computed {
            return None;
        }
        let flag = word.value.as_str();
        let number = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
        match flag {
            "--" => {
                k += 1;
                break;
            }
            "-n" | "--adjustment" => k += 2,
            _ if flag.starts_with("--adjustment=") => k += 1,
            _ if flag.strip_prefix("-n").is_some_and(number)
                || flag.strip_prefix('-').is_some_and(number) =>
            {
                k += 1;
            }
            _ if flag.starts_with('-') => return None,
            _ => break,
        }
    }
    words.get(k).map(|_| k)
}

/// The index in `words` (a `timeout` command) of the command `timeout`
/// runs: after its flags, as GNU spells them, and its duration.
fn timeout_command(words: &[&Word]) -> Option<usize> {
    let mut k = 1;
    loop {
        let word = words.get(k)?;
        if word.computed {
            return None;
        }
        let flag = word.value.as_str();
        match flag {
            "--" => {
                k += 1;
                break;
            }
            "-f" | "-p" | "-v" | "--foreground" | "--preserve-status" | "--verbose" => k += 1,
            "-k" | "-s" | "--kill-after" | "--signal" => k += 2,
            _ if flag.starts_with("--kill-after=") || flag.starts_with("--signal=") => k += 1,
            _ if flag.starts_with('-') => return None,
            _ => break,
        }
    }
    words.get(k + 1).map(|_| k + 1)
}

/// The index in `words` of the command the wrapper `words[0]` runs with the
/// environment it was given, its words read exactly: `env`, `flock`,
/// `nice`, `nohup` and `timeout`. `None` for any other program.
fn wrapped(words: &[&Word]) -> Option<usize> {
    match program(words[0]) {
        "env" => env_command(words).ok().flatten(),
        "flock" => flock_command(words).ok().flatten(),
        "nice" => nice_command(words),
        "timeout" => timeout_command(words),
        "nohup" => {
            let k = if words.get(1).is_some_and(|word| word.value == "--") {
                2
            } else {
                1
            };
            let command = words.get(k)?;
            (!command.computed && !command.value.starts_with('-')).then_some(k)
        }
        _ => None,
    }
}

/// Whether `words[k]` is the command `words[0]` runs: `words[0]` itself, or
/// the command of a chain of wrappers from it ([`wrapped`]). A runner any
/// other program runs (`docker run i sh`, `stdbuf -oL sh`, `xvfb-run sh`)
/// may be handed an environment the judge does not know.
fn runs_through_wrappers(words: &[&Word], k: usize) -> bool {
    let mut at = 0;
    while at < k {
        match wrapped(&words[at..]) {
            Some(next) => at += next,
            None => return false,
        }
    }
    at == k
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
            ("time -p -- cat x && time -- ls", &[]),
            ("sleep 1 & wait -n", &[]),
            ("env sh -c 'cat $OUT'", &["OUT"]),
            ("flock l bash -c \"cat $OUT\"", &["OUT"]),
            ("sudo cat x", &[]),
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
            // AL-R11, AL-R12: a binding behind `time`'s flags or in a
            // cluster.
            "time -- printf -v D x",
            "time -p -- printf -v D x",
            "time -f x cat y",
            "wait -fp D",
            "wait -n -fp D",
            // AL-R13: other shells' startup variables.
            "ZDOTDIR=/x zsh -c y",
            "export NULLCMD=cat",
            "XDG_CONFIG_HOME=/x fish -c y",
            // AL-E4: a variable after a program that replaces the
            // environment is not the one the judge knows.
            "sudo cat $OUT",
            "env -i sh -c 'cat $OUT'",
            "env -u X sh -c 'cat $OUT'",
            "env - sh -c 'cat $OUT'",
            "env --ignore-environment sh -c 'cat $OUT'",
            "ssh h cat $OUT",
            "bash -l -c 'cat $OUT'",
            "sh -ic 'cat $OUT'",
            "bash --rcfile f -c 'cat $OUT'",
            "zsh -c 'cat $OUT'",
            "tmux new 'cat $OUT'",
            "nix-shell --pure --run 'cat $OUT'",
            "busybox env -i sh -c 'cat $OUT'",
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

    /// Review round 2: a script that runs a runner which may replace the
    /// environment reads no `$` with the environment the judge knows,
    /// wherever the `$` stands. Each text was read before the fix but the
    /// three marked (two refused because the word held an `i`, one by the
    /// reading of the words after `env`).
    #[test]
    fn a_runner_that_may_replace_the_environment_hides_every_dollar() {
        let read: Vec<&str> = [
            // Finding 1: an `env` flag GNU env reads but the judge does not
            // read exactly (an abbreviation, `-S` in any spelling, which
            // may hold `-i`), an argv0 that makes a login shell, an
            // assignment the shell runs, and `flock -c` (`$SHELL`).
            "env --ignore-env sh -c 'cat $OUT'",
            "env --i sh -c 'cat $OUT'",
            "env --unse=X sh -c 'cat $OUT'",
            "env --u=X sh -c 'cat $OUT'",
            "env -S '-i sh -c \"cat $OUT\"'",
            "env -S'-i sh -c \"cat $OUT\"'", // refused before
            "env --split-string='-i sh -c \"cat $OUT\"'",
            "env --spl '-i sh -c \"cat $OUT\"'", // refused before
            "env -a -sh sh -c 'cat $OUT'",
            "env --env0-from=f sh -c 'cat $OUT'",
            "env BASH_ENV=f bash -c 'cat $OUT'", // refused before
            "flock l -c 'cat $OUT'",
            "ksh -E -c 'cat $OUT'",
            // Finding 2: the `$` reaches the runner through a pipe or a
            // file, or stands in another command of the script.
            "echo 'cat $OUT' | env -i sh",
            "echo \"cat \\$OUT\" | sudo sh",
            "printf 'cat $OUT' > s; ssh h sh s",
            "cat $OUT/x && ssh h ls",
            // Finding 3: a runner a launcher runs, or a launcher alone.
            "docker run i sh -c 'cat $OUT'",
            "podman run i prog '$OUT'",
            "systemd-run --pipe sh -c 'cat $OUT'",
            "kubectl run p --image=i -- sh -c 'cat $OUT'",
            "setpriv --reset-env sh -c 'cat $OUT'",
            "chroot /x sh -c 'cat $OUT'",
            "unshare -m sh -c 'cat $OUT'",
            "nsenter -t 1 -m sh -c 'cat $OUT'",
            "stdbuf -oL sh -c 'cat $OUT'",
            "nice -n 5 xvfb-run sh -c 'cat $OUT'",
        ]
        .into_iter()
        .filter(|text| script(text).is_some())
        .collect();
        assert!(read.is_empty(), "read: {read:#?}");
    }

    /// The wrappers that keep the environment (`env`, `nice`, `nohup`,
    /// `timeout`, `flock`) are read through to the runner they run.
    #[test]
    fn wrappers_that_keep_the_environment_are_read_through() {
        let refused: Vec<&str> = [
            "nice -n 5 sh -c 'cat $OUT'",
            "nice -5 nohup bash -c 'cat $OUT'",
            "timeout -s KILL 5 env sh -c 'cat $OUT'",
            "timeout --signal=KILL 5s nice sh -c 'cat $OUT'",
            "nohup -- bash -euo pipefail -c 'cat $OUT'",
            "env -v -- A=1 sh -c 'cat $OUT'",
            "flock -w 5 l sh -c 'cat $OUT'",
            "sh -e -c 'cat $OUT'",
            // An argv read whole: each entry is read alone too (`env`).
            "'env' 'sh' '-c' 'cat $OUT'",
            "'flock' 'l' 'sh' '-c' 'cat $OUT'",
        ]
        .into_iter()
        .filter(|text| reads(text) != Some(vec!["OUT".to_string()]))
        .collect();
        assert!(refused.is_empty(), "refused: {refused:#?}");
    }

    /// AL-R10: the names a script binds, as the shell reads them.
    #[test]
    fn a_script_binds_names_as_the_shell_reads_them() {
        let binds = |text: &str| script(text).map(|script| script.binds);
        assert_eq!(
            binds("export D'X'=1; \"E\"F=2 cat x; export G; H\\I=3 ls"),
            Some(vec!["DX".into(), "EF".into(), "G".into(), "HI".into()])
        );
        assert_eq!(binds("cat x"), Some(vec![]));
    }

    /// AL-R14: a chain of runners is read within a bound, each text once
    /// per depth.
    #[test]
    fn a_runner_chain_is_read_within_a_bound() {
        // Each word after a runner begins a suffix read as a script, and
        // each suffix's own runners again, to the nesting bound: without
        // the memo, four runners each followed by 31 assignments are about
        // 31^4 readings of up to 64 KiB; with it, about 7.6 MiB, past the
        // bound of text read, so the script is outside the grammar.
        let start = std::time::Instant::now();
        let heavy = format!("ssh {}", format!("A={} ", "x".repeat(512)).repeat(31));
        assert_eq!(reads(&heavy.repeat(4)), None);
        let light = format!("ssh {}", "time ".repeat(31));
        assert!(reads(&light.repeat(4)).is_some());
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        let huge = format!("cat {}", "x".repeat(MAX_READ + 1));
        assert_eq!(reads(&huge), None);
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
