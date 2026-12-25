// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The span finders of one form (docs/EXPORT_BOUNDARY.md §3.3): handles,
//! remote and file URLs, job ids, hashes and hash prefixes, and where walks
//! begin. The walker (`super::walk`) finds paths; the registry's name index
//! (`Authorities::names_in`) finds names.

use std::ops::Range;
use std::path::PathBuf;

use super::forms::Field;
use super::{Authorities, HANDLE_SCHEMES, Read, ReasonCode};
use crate::error::Result;
use crate::tenant::Tenant;

/// One thing a form names, as a byte span of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Finding {
    pub span: Range<usize>,
    pub kind: FindingKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum FindingKind {
    /// Reads that must each be open. When `covers`, the span accounts for
    /// the `/` and `\` inside it once they are.
    Reads { reads: Vec<Read>, covers: bool },
    /// An absent span: a write target.
    Absent { ancestor: PathBuf, rest: String },
    /// A relative word that names nothing: read only where the stores hold
    /// restricted data (§3.3 item 6).
    Token { ancestor: PathBuf, rest: String },
    /// Something named that the judge cannot resolve.
    Unresolved(ReasonCode),
}

impl Finding {
    fn reads(span: Range<usize>, reads: Vec<Read>, covers: bool) -> Self {
        Self {
            span,
            kind: FindingKind::Reads { reads, covers },
        }
    }

    fn unresolved(span: Range<usize>, code: ReasonCode) -> Self {
        Self {
            span,
            kind: FindingKind::Unresolved(code),
        }
    }
}

/// The end of the word byte `at` is in, trailing punctuation stripped.
fn word_end(form: &str, at: usize) -> usize {
    let end = super::walk::word_end(form, at);
    super::walk::strip_trailing(form, at, end).max(at)
}

/// Every registry handle (a scheme of [`HANDLE_SCHEMES`], any case, at any
/// offset). The registry's name index decides where the name ends (the
/// longest registered name wins); a handle that resolves to nothing is
/// unknown.
pub(super) fn handles(
    form: &str,
    tenant: &Tenant,
    stores: &dyn Authorities,
) -> Result<Vec<Finding>> {
    let lower = form.to_ascii_lowercase();
    let mut found = Vec::new();
    for scheme in HANDLE_SCHEMES {
        for (at, _) in lower.match_indices(scheme) {
            let name_at = at + scheme.len();
            let rest = &form[name_at..];
            let resolved = stores
                .handle(scheme, rest, tenant)?
                .filter(|m| m.len > 0 && rest.is_char_boundary(m.len) && !m.reads.is_empty());
            found.push(match resolved {
                Some(m) => Finding::reads(at..name_at + m.len, m.reads, true),
                None => Finding::unresolved(at..word_end(form, at), ReasonCode::UnknownHandle),
            });
        }
    }
    Ok(found)
}

/// Whether `b` may be part of a URL scheme.
fn scheme_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-')
}

/// Where a URL whose `://` is at byte `at` ends: before white space, a
/// control character, or a character a URL does not hold unencoded or a
/// stage may split on (a quote, a backquote, `<`, `>`, `\`, `^`, a brace,
/// `|`, `,`, `;` or a parenthesis), and in a shell script before `&` too;
/// trailing punctuation stripped. So a URL never covers a path glued after
/// it (`https://h/a.csv,/srv/x`).
fn url_end(form: &str, at: usize, field: Field) -> usize {
    let end = form[at..]
        .find(|c: char| {
            c.is_whitespace()
                || c.is_control()
                || "\"'<>\\^`{}|,;()".contains(c)
                || (field == Field::Script && c == '&')
        })
        .map_or(form.len(), |i| at + i);
    super::walk::strip_trailing(form, at, end).max(at)
}

/// Every remote URL: a `scheme://` other than a handle or `file`, from its
/// scheme to where a URL ends ([`url_end`]). Open only when a declared
/// prefix covers it.
pub(super) fn urls(form: &str, field: Field) -> Vec<Finding> {
    let bytes = form.as_bytes();
    let mut found = Vec::new();
    for (at, _) in form.match_indices("://") {
        let mut start = at;
        while start > 0 && scheme_byte(bytes[start - 1]) {
            start -= 1;
        }
        while start < at && !bytes[start].is_ascii_alphabetic() {
            start += 1;
        }
        if start == at {
            continue;
        }
        let scheme = form[start..at].to_ascii_lowercase();
        let with_sep = format!("{scheme}://");
        if scheme == "file" || HANDLE_SCHEMES.contains(&with_sep.as_str()) {
            continue;
        }
        let end = url_end(form, at, field);
        found.push(Finding::reads(
            start..end,
            vec![Read::Url {
                value: form[start..end].to_string(),
            }],
            true,
        ));
    }
    found
}

/// A `file:` URL's path: where its walk from `/` begins, and where its span
/// begins (at `file:`), so the scheme and an empty or `localhost` host are
/// covered with the path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FilePath {
    pub cover: usize,
    pub slash: usize,
}

/// Every `file:` URL, in any case and spelling (`file:/p`, `file:///p`,
/// `file://localhost/p`): the paths to walk, and a `file://` with any other
/// host, which is unjudgeable.
pub(super) fn file_urls(form: &str) -> (Vec<FilePath>, Vec<Finding>) {
    let lower = form.to_ascii_lowercase();
    let mut paths = Vec::new();
    let mut unjudgeable = Vec::new();
    for (at, _) in lower.match_indices("file:") {
        let after = at + "file:".len();
        if let Some(authority) = form[after..].strip_prefix("//") {
            let host_end = authority
                .find(|c: char| c == '/' || c.is_whitespace())
                .unwrap_or(authority.len());
            let host = &authority[..host_end];
            let slash = after + 2 + host_end;
            if (host.is_empty() || host.eq_ignore_ascii_case("localhost"))
                && form.as_bytes().get(slash) == Some(&b'/')
            {
                paths.push(FilePath { cover: at, slash });
            } else {
                unjudgeable.push(Finding::unresolved(
                    at..word_end(form, at),
                    ReasonCode::Unjudgeable,
                ));
            }
        } else if form.as_bytes().get(after) == Some(&b'/') {
            paths.push(FilePath {
                cover: at,
                slash: after,
            });
        }
    }
    (paths, unjudgeable)
}

/// The job ids a form names (§3.3 item 3), at any offset:
///
/// - each 25-byte window shaped as a job id (`YYYYMMDD-HHMMSS-NNNNNNNNN`)
///   is a run read;
/// - each other run shaped as the start of one, through its minutes at
///   least (`YYYYMMDD-HHMM`, `jobs::JOB_PREFIX_MIN` bytes, up to 24), is a
///   read of each job the store holds that it begins (`known(prefix)`), as
///   `jobs::resolve_job_id` resolves it. One that begins none is inert.
pub(super) fn job_ids(
    form: &str,
    mut known: impl FnMut(&str) -> Result<Vec<String>>,
) -> Result<Vec<Finding>> {
    use crate::jobs::{JOB_ID_LEN, JOB_PREFIX_MIN, job_id_byte};
    let bytes = form.as_bytes();
    let mut found = Vec::new();
    for i in 0..bytes.len() {
        let shaped = bytes[i..]
            .iter()
            .take(JOB_ID_LEN)
            .enumerate()
            .take_while(|(j, b)| job_id_byte(*j, **b))
            .count();
        if shaped == JOB_ID_LEN {
            found.push(Finding::reads(
                i..i + JOB_ID_LEN,
                vec![Read::Run {
                    value: form[i..i + JOB_ID_LEN].to_string(),
                }],
                false,
            ));
        } else if shaped >= JOB_PREFIX_MIN {
            let reads: Vec<Read> = known(&form[i..i + shaped])?
                .into_iter()
                .map(|value| Read::Run { value })
                .collect();
            if !reads.is_empty() {
                found.push(Finding::reads(i..i + shaped, reads, false));
            }
        }
    }
    Ok(found)
}

/// The shortest hex run that may name a known hash by its prefix: the
/// shortest prefix the CLI resolves.
pub(super) const MIN_PREFIX: usize = crate::framework::lineage::HASH_PREFIX_MIN;

/// The length of a full hash.
const HASH_LEN: usize = 64;

/// Every maximal run of hex digits, as `(start, end)`.
fn hex_runs(form: &str) -> Vec<(usize, usize)> {
    let bytes = form.as_bytes();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_hexdigit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    runs
}

/// Every hash a form names:
///
/// - each 64-digit window of a hex run of 64 digits or more, any case;
/// - in a run of 12 to 63 digits, each hash a store knows that one of the
///   run's 12-digit windows begins (`known(prefix)`). A run that begins
///   none is inert, so a git SHA is.
pub(super) fn hashes(
    form: &str,
    mut known: impl FnMut(&str) -> Result<Vec<String>>,
) -> Result<Vec<Finding>> {
    let mut found = Vec::new();
    for (start, end) in hex_runs(form) {
        let len = end - start;
        if len >= HASH_LEN {
            for i in start..=end - HASH_LEN {
                found.push(Finding::reads(
                    i..i + HASH_LEN,
                    vec![Read::Hash {
                        value: form[i..i + HASH_LEN].to_ascii_lowercase(),
                    }],
                    false,
                ));
            }
        } else if len >= MIN_PREFIX {
            // Each hash once, from the first window that begins it.
            let mut named: Vec<(usize, String)> = Vec::new();
            for i in start..=end - MIN_PREFIX {
                let prefix = form[i..i + MIN_PREFIX].to_ascii_lowercase();
                for hash in known(&prefix)? {
                    if !named.iter().any(|(_, h)| *h == hash) {
                        named.push((i, hash));
                    }
                }
            }
            for (i, value) in named {
                found.push(Finding::reads(i..end, vec![Read::Hash { value }], false));
            }
        }
    }
    Ok(found)
}

/// The words of `form`: its runs of characters between white space.
pub(super) fn words(form: &str) -> Vec<Range<usize>> {
    let mut words = Vec::new();
    let mut start = None;
    for (i, c) in form.char_indices() {
        match (c.is_whitespace(), start) {
            (true, Some(s)) => {
                words.push(s..i);
                start = None;
            }
            (false, None) => start = Some(i),
            (true, None) | (false, Some(_)) => {}
        }
    }
    if let Some(s) = start {
        words.push(s..form.len());
    }
    words
}

/// Where the value of each glued short flag (`-iVALUE`) begins: the value
/// is read as if it began a word.
pub(super) fn glued_values(form: &str) -> Vec<usize> {
    words(form)
        .into_iter()
        .filter_map(|word| {
            let bytes = &form.as_bytes()[word.clone()];
            (bytes.len() > 2 && bytes[0] == b'-' && bytes[1].is_ascii_alphabetic())
                .then_some(word.start + 2)
        })
        .collect()
}

/// Whether byte `at` of `form` comes right after a cluster of glued short
/// flags that begins its word (`-i`, `-xvf`), where a value begins: a `/`
/// there starts a walk from the root, and a `~` one from the home.
pub(super) fn after_short_flags(form: &str, at: usize) -> bool {
    let start = form[..at]
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace())
        .map_or(0, |(i, c)| i + c.len_utf8());
    let mut cluster = form[start..at].trim_start_matches(LEADING).chars();
    cluster.next() == Some('-')
        && cluster.next().is_some_and(|c| c.is_ascii_alphabetic())
        && cluster.all(|c| c.is_ascii_alphanumeric())
}

/// The characters stripped from a word's start (§3.3 item 6).
const LEADING: &[char] = &['(', '[', '{', '"', '\''];

/// `word` with its leading and trailing punctuation stripped. A `?` is a
/// glob, not punctuation, in a shell script, right after bytes a span
/// claims (`/srv/open/ic?`), and where more than trailing punctuation
/// follows it in its white-space word (an item of a list or a call, a
/// value: `ic?,x`), which no walk reads as a glob (AL-R15): there it stays.
fn stripped(form: &str, word: Range<usize>, cover: &Cover, field: Field) -> Range<usize> {
    let text = &form[word.clone()];
    let start = word.start + (text.len() - text.trim_start_matches(LEADING).len());
    let word_end = super::walk::word_end(form, word.start);
    let mut end = word.end;
    while let Some(c) = form[start..end].chars().next_back() {
        let inside = || {
            form.get(end..word_end)
                .is_some_and(|rest| rest.chars().any(|c| !super::walk::TRAILING.contains(&c)))
        };
        let glob = c == '?'
            && (field == Field::Script || (end - 1 > start && cover.claimed[end - 2]) || inside());
        if glob || !super::walk::TRAILING.contains(&c) {
            break;
        }
        end -= c.len_utf8();
    }
    start..end
}

/// What the spans of one form account for: the bytes any span claims
/// (they read as word characters to the grammar), the bytes an open span
/// covers, and the spans that cover nothing because they are not open.
#[derive(Debug)]
pub(super) struct Cover {
    claimed: Vec<bool>,
    open: Vec<bool>,
    blocked: Vec<(Range<usize>, ReasonCode)>,
}

impl Cover {
    pub fn new(len: usize) -> Self {
        Self {
            claimed: vec![false; len],
            open: vec![false; len],
            blocked: Vec::new(),
        }
    }

    /// A span names something.
    pub fn claim(&mut self, span: Range<usize>) {
        for claimed in &mut self.claimed[span] {
            *claimed = true;
        }
    }

    /// An open span: the `/` and `\` inside it are accounted for.
    pub fn open(&mut self, span: Range<usize>) {
        for open in &mut self.open[span] {
            *open = true;
        }
    }

    /// A span that is not open, and why.
    pub fn blocked(&mut self, span: Range<usize>, code: ReasonCode) {
        self.blocked.push((span, code));
    }

    /// The reasons for each `/` and `\` of `form` no open span covers: the
    /// reasons of the spans around it that are not open, or `unjudgeable`
    /// when none is.
    pub fn uncovered(&self, form: &str) -> Vec<ReasonCode> {
        let mut codes = Vec::new();
        for (i, b) in form.bytes().enumerate() {
            if !matches!(b, b'/' | b'\\') || self.open[i] {
                continue;
            }
            let mut any = false;
            for (span, code) in &self.blocked {
                if span.contains(&i) {
                    any = true;
                    if !codes.contains(code) {
                        codes.push(*code);
                    }
                }
            }
            if !any && !codes.contains(&ReasonCode::Unjudgeable) {
                codes.push(ReasonCode::Unjudgeable);
            }
        }
        codes
    }
}

/// How deep a word's grammar may nest (`--a=b:c,f(d)`).
const MAX_NESTING: u32 = 8;

/// Whether every word of `form` is one the judge can read (§3.3, coverage):
///
/// - plain: it begins with a letter, a digit, `_`, `.`, `$NAME`, `${NAME}`,
///   `%XX` or a byte a span claims, and goes on with those and `+ - / \`,
///   and a `'` between two letters or digits; or it is a flag: dashes alone
///   (`-`, `--`, `---`) or before a plain word. A span claims the bytes of what it names
///   (a path, a URL, a handle, an id, a name);
/// - `@V`, `K=V` and `K:V` with `K` plain and `V` a word (`--name=V`);
/// - a list `A,B,C` of words, and a call `NAME(A,B)` of them;
/// - in a shell script or an `argv` element, a shell operator, or a
///   redirection and its target;
/// - each of these with leading `( [ { " '` and trailing
///   `) ] } " ' , . ; : ! ?` stripped, but for a `?` in a shell script or
///   right after a span ([`stripped`]).
///
/// Anything else (a glob, a quote inside a word, `#`, `*`, a pipe outside
/// a shell field, code) is unjudgeable: a stage may read it as a path the
/// judge did not.
pub(super) fn grammar_holds(form: &str, cover: &Cover, field: Field) -> bool {
    words(form)
        .into_iter()
        .all(|word| word_ok(form, word, cover, field, 0))
}

fn word_ok(form: &str, word: Range<usize>, cover: &Cover, field: Field, depth: u32) -> bool {
    if word.is_empty() || plain(form, word.clone(), cover) {
        return true;
    }
    if depth >= MAX_NESTING {
        return false;
    }
    let next = |range: Range<usize>| word_ok(form, range, cover, field, depth + 1);
    let text = &form[word.clone()];
    if field.operators() {
        if super::shell::is_operator(text) {
            return true;
        }
        if let Some(n) = super::shell::redirect_prefix(text)
            && n > 0
            && next(word.start + n..word.end)
        {
            return true;
        }
    }
    let inner = stripped(form, word.clone(), cover, field);
    if inner != word && next(inner) {
        return true;
    }
    if text.starts_with('@') && next(word.start + 1..word.end) {
        return true;
    }
    let unclaimed = |c: u8| {
        form.as_bytes()[word.clone()]
            .iter()
            .enumerate()
            .find(|(i, b)| **b == c && !cover.claimed[word.start + i])
            .map(|(i, _)| word.start + i)
    };
    for separator in *b"=:" {
        if let Some(at) = unclaimed(separator)
            && plain(form, word.start..at, cover)
            && next(at + 1..word.end)
        {
            return true;
        }
    }
    if let Some(open) = unclaimed(b'(')
        && text.ends_with(')')
        && plain(form, word.start..open, cover)
        && items(form, open + 1..word.end - 1, cover)
            .into_iter()
            .all(&next)
    {
        return true;
    }
    if unclaimed(b',').is_some() {
        let items = items(form, word, cover);
        if items.len() > 1 && items.into_iter().all(next) {
            return true;
        }
    }
    false
}

/// `range` split at each `,` no span claims.
fn items(form: &str, range: Range<usize>, cover: &Cover) -> Vec<Range<usize>> {
    let mut items = Vec::new();
    let mut start = range.start;
    for i in range.clone() {
        if form.as_bytes()[i] == b',' && !cover.claimed[i] {
            items.push(start..i);
            start = i + 1;
        }
    }
    items.push(start..range.end);
    items
}

/// Whether `range` of `form` is plain or a flag ([`grammar_holds`]).
fn plain(form: &str, range: Range<usize>, cover: &Cover) -> bool {
    let text = &form[range.clone()];
    let dashes = if cover.claimed.get(range.start) == Some(&true) {
        0
    } else {
        text.len() - text.trim_start_matches('-').len()
    };
    match dashes {
        0 => body(form, range, cover),
        _ => dashes == text.len() || body(form, range.start + dashes..range.end, cover),
    }
}

/// Whether `range` of `form` is a non-empty run of word units that begins
/// with a letter, a digit, `_`, a variable, an escape or a claimed byte.
fn body(form: &str, range: Range<usize>, cover: &Cover) -> bool {
    if range.is_empty() {
        return false;
    }
    let text = &form[range.clone()];
    let mut i = 0;
    let mut previous: Option<char> = None;
    while i < text.len() {
        let at = range.start + i;
        let tail = &text[i..];
        let c = tail.chars().next().unwrap_or('\0');
        let len = if cover.claimed[at]
            || c.is_alphanumeric()
            || matches!(c, '_' | '.')
            || (i > 0 && matches!(c, '+' | '-' | '/' | '\\'))
        {
            c.len_utf8()
        } else if c == '\''
            && previous.is_some_and(char::is_alphanumeric)
            && tail[1..].chars().next().is_some_and(char::is_alphanumeric)
        {
            1
        } else if c == '%'
            && tail.len() >= 3
            && tail.as_bytes()[1].is_ascii_hexdigit()
            && tail.as_bytes()[2].is_ascii_hexdigit()
        {
            3
        } else if c == '$' {
            match super::forms::var_ref(tail) {
                Ok(Some((_, len))) => len,
                Ok(None) | Err(_) => return false,
            }
        } else {
            return false;
        };
        previous = text[..i + len].chars().next_back();
        i += len;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_ids_are_found_glued_to_anything() {
        let job = "20270101-120000-000000042";
        for text in [
            job.to_string(),
            format!("blut-{job}-0"),
            format!("lease l-{job}"),
            format!("{job}_x"),
            format!("x.{job}"),
            format!("1{job}9"),
        ] {
            let found = job_ids(&text, |_| Ok(Vec::new())).unwrap();
            assert!(
                found.iter().any(|f| f.kind
                    == FindingKind::Reads {
                        reads: vec![Read::Run { value: job.into() }],
                        covers: false
                    }),
                "{text}: {found:?}"
            );
        }
        assert!(
            job_ids("20270101-1200-000000042", |_| Ok(Vec::new()))
                .unwrap()
                .is_empty()
        );
    }

    /// R2.3: a run shaped as the start of a job id through its minutes is
    /// a read of each job it begins that the store holds, as the CLI
    /// resolves it; a shorter run, and one that begins none, is inert.
    #[test]
    fn job_id_prefixes_read_the_jobs_they_begin() {
        let job = "20270101-120000-000000042";
        let names = |text: &str| -> Vec<(std::ops::Range<usize>, String)> {
            job_ids(text, |prefix| {
                Ok(if job.starts_with(prefix) {
                    vec![job.to_string()]
                } else {
                    Vec::new()
                })
            })
            .unwrap()
            .into_iter()
            .flat_map(|f| match f.kind {
                FindingKind::Reads { reads, .. } => reads
                    .into_iter()
                    .map(|read| match read {
                        Read::Run { value } => (f.span.clone(), value),
                        other => panic!("{other:?}"),
                    })
                    .collect::<Vec<_>>(),
                other => panic!("{other:?}"),
            })
            .collect()
        };
        for prefix in [13, 14, 15, 16, 20, 24] {
            let text = format!("blut logs {}", &job[..prefix]);
            assert_eq!(names(&text), [(10..10 + prefix, job.to_string())], "{text}");
        }
        for text in [
            "blut logs 20270101-120",
            "x 20270101",
            "20270101-1201",
            "20270102-1200",
        ] {
            assert!(names(text).is_empty(), "{text}");
        }
    }

    #[test]
    fn hex_runs_name_windows_and_known_prefixes() {
        let hash = "ab".repeat(32);
        let names = |text: &str| -> Vec<String> {
            hashes(text, |prefix| {
                Ok(if hash.starts_with(prefix) {
                    vec![hash.clone()]
                } else {
                    Vec::new()
                })
            })
            .unwrap()
            .into_iter()
            .flat_map(|f| match f.kind {
                FindingKind::Reads { reads, .. } => reads,
                _ => Vec::new(),
            })
            .map(|read| match read {
                Read::Hash { value } => value,
                other => panic!("{other:?}"),
            })
            .collect()
        };
        assert_eq!(names(&hash), std::slice::from_ref(&hash));
        // Longer runs: every window, so the hash is among them.
        let longer = names(&format!("{hash}00"));
        assert_eq!(longer.len(), 3);
        assert!(longer.contains(&hash));
        assert!(names(&format!("0{}", hash.to_uppercase())).contains(&hash));
        // A known prefix, anywhere in a run of 12 to 63.
        assert_eq!(
            names(&format!("ckpt-{}", &hash[..20])),
            std::slice::from_ref(&hash)
        );
        assert_eq!(
            names(&format!("ff{}", &hash[..16])),
            std::slice::from_ref(&hash)
        );
        // A git SHA nothing knows is inert.
        assert!(names("da39a3ee5e6b4b0d3255bfef95601890afd80709").is_empty());
        assert!(names("abc123").is_empty());
    }

    #[test]
    fn values_after_glued_short_flags() {
        for (text, at) in [
            ("-i/srv", 2),
            ("-xvf/srv", 4),
            ("x -O2~/a", 5),
            ("(-d/x", 3),
        ] {
            assert!(after_short_flags(text, at), "{text}");
        }
        for (text, at) in [
            ("--in/srv", 4),
            ("out/x", 3),
            ("a-i/x", 3),
            ("-/x", 1),
            ("-1/x", 2),
        ] {
            assert!(!after_short_flags(text, at), "{text}");
        }
    }

    #[test]
    fn urls_and_file_urls() {
        let found = urls(
            "--model=hf://org/x, see https://Example.com/a?b=1.",
            Field::Plain,
        );
        let texts: Vec<&str> = found
            .iter()
            .map(|f| match &f.kind {
                FindingKind::Reads { reads, .. } => match &reads[0] {
                    Read::Url { value } => value.as_str(),
                    _ => "",
                },
                _ => "",
            })
            .collect();
        assert_eq!(texts, ["hf://org/x", "https://Example.com/a?b=1"]);
        assert!(urls("dataset://x run://y file:///z ://q", Field::Plain).is_empty());
        // A URL ends where a URL cannot go on, `&` too in a shell script.
        let ends = |text: &str, field| -> Vec<String> {
            urls(text, field)
                .into_iter()
                .filter_map(|f| match f.kind {
                    FindingKind::Reads { reads, .. } => match &reads[0] {
                        Read::Url { value } => Some(value.clone()),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        for (text, url) in [
            ("https://h/a.csv,/srv/x", "https://h/a.csv"),
            ("https://h/a;cat</srv/x", "https://h/a"),
            ("https://h/a|x", "https://h/a"),
            ("'https://h/a'", "https://h/a"),
            ("f(https://h/a)", "https://h/a"),
            ("https://h/a?x=1&y=2", "https://h/a?x=1&y=2"),
        ] {
            assert_eq!(ends(text, Field::Plain), [url], "{text}");
        }
        assert_eq!(ends("curl https://h/a&x", Field::Script), ["https://h/a"]);

        let (paths, bad) = file_urls("a file:/p FILE:///p file://localhost/p file://Host/p file:x");
        assert_eq!(
            paths,
            [
                FilePath { cover: 2, slash: 7 },
                FilePath {
                    cover: 10,
                    slash: 17
                },
                FilePath {
                    cover: 20,
                    slash: 36
                },
            ]
        );
        assert_eq!(bad.len(), 1);
        assert_eq!(
            bad[0].kind,
            FindingKind::Unresolved(ReasonCode::Unjudgeable)
        );
    }
}
