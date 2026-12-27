// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The filesystem walker (docs/EXPORT_BOUNDARY.md §3.3 item 4): the
//! filesystem, not a delimiter grammar, decides where a path in a leaf ends.
//!
//! A walk starts in a directory at a byte of the text. At each step it
//! matches every entry of the directory that is a prefix of the remaining
//! text and ends where a name may end (the end of the text, `/`, or before
//! a character outside `[A-Za-z0-9_.-]`); each match is its own branch, so
//! both `a` and `a b` are followed. Repeated slashes collapse, `./` stays,
//! and `../` is taken twice: to the canonical parent (what the kernel does)
//! and to the lexical parent (what `os.path.normpath` does). A symlink is
//! followed to its canonical target.
//!
//! A walk that ends on an entry is an existing read of it, and so is an
//! entry the text leaves again by `/..`. One that stops inside a directory
//! with text left in the word is an absent span `(directory, rest)`, a write
//! target, or, from a base with nothing matched and no `/` left, a token.
//! Each entry of that directory is then an existing read too when it is a
//! strict prefix of the rest's first name (the path glued to more text) or
//! when that name is a prefix of it that ends where the entry's name has a
//! character other than a letter or a digit (the path cut short at a
//! delimiter: `tuh` reads `tuh_eeg`). A loop, an error other than not-found (a directory that may
//! be searched but not listed included), and anything under `/proc` or
//! `/dev` (`/dev/shm`, a tmpfs of ordinary files, aside) is unresolvable.
//!
//! Directories of up to [`MAX_LISTED`] entries are listed once and cached;
//! larger ones are probed with `lstat` on each candidate name. A directory
//! that answers to a name in another case is matched without case.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::Metadata;
use std::ops::Bound;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use super::StatIdentity;

/// The most entries a directory may have and still be listed; past it the
/// walker probes with `lstat`, and a directory read's symlink scan stops.
pub(super) const MAX_LISTED: usize = 65_536;

/// The longest name an entry can have (`NAME_MAX`).
const NAME_MAX: usize = 255;

/// The most names `list` asks a directory for in another case to learn
/// whether it matches without case.
pub(super) const MAX_CASE_PROBES: usize = 8;

/// What one walk found, as a byte span of the text it walked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Hit {
    pub span: Range<usize>,
    pub kind: HitKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HitKind {
    /// An existing entry, canonical.
    Existing {
        path: PathBuf,
        stat: StatIdentity,
        dir: bool,
    },
    /// Nothing is there: the deepest existing directory, canonical, and the
    /// rest of the word below it.
    Absent { ancestor: PathBuf, rest: String },
    /// A relative word with no `/` that names nothing below its base: a
    /// token, read only when the stores hold restricted data at, inside or
    /// around the path it would name (`ancestor`, canonical, and `rest`
    /// below it, as for [`Absent`](Self::Absent)).
    Token { ancestor: PathBuf, rest: String },
    /// A loop, an I/O or permission error, or a magic path.
    Unresolvable,
}

/// A judge bound was passed (the deadline or the candidate count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Exceeded;

/// The judge's shared budget: its deadline and how many candidate spans it
/// may still produce.
#[derive(Debug)]
pub(super) struct Budget {
    pub deadline: Instant,
    pub candidates: usize,
}

impl Budget {
    /// Spend one candidate.
    pub fn spend(&mut self) -> Result<(), Exceeded> {
        if self.candidates == 0 || Instant::now() >= self.deadline {
            return Err(Exceeded);
        }
        self.candidates -= 1;
        Ok(())
    }

    /// Whether the deadline has passed.
    pub fn check(&self) -> Result<(), Exceeded> {
        if Instant::now() >= self.deadline {
            Err(Exceeded)
        } else {
            Ok(())
        }
    }
}

/// Where a walk is: the deepest existing directory, canonical, the names
/// below it that do not exist (a base that is not there yet, such as a job
/// directory before its record), and the path as written, for a lexical
/// `..`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct At {
    real: PathBuf,
    virt: Vec<String>,
    lexical: PathBuf,
}

impl At {
    /// The directory `path` (absolute), resolved: its canonical existing
    /// part and the names below that do not exist. `None` when it cannot
    /// be resolved, or names something that is not a directory.
    pub fn locate(path: &Path) -> Option<Self> {
        let mut virt = Vec::new();
        let mut real = path.to_path_buf();
        loop {
            match std::fs::canonicalize(&real) {
                Ok(canonical) => {
                    if !canonical.is_dir() || magic(&canonical) {
                        return None;
                    }
                    virt.reverse();
                    return Some(Self {
                        real: canonical,
                        virt,
                        lexical: lexical_clean(path),
                    });
                }
                Err(error) if absent(&error) => {
                    let name = real.file_name()?.to_str()?.to_string();
                    virt.push(name);
                    real = real.parent()?.to_path_buf();
                }
                Err(_) => return None,
            }
        }
    }

    /// The root directory.
    pub fn root() -> Self {
        let root = PathBuf::from("/");
        Self {
            real: root.clone(),
            virt: Vec::new(),
            lexical: root,
        }
    }

    /// The directory as one path (its existing part and the rest).
    pub fn path(&self) -> PathBuf {
        let mut path = self.real.clone();
        path.extend(&self.virt);
        path
    }

    /// Where `..` goes: the canonical parent, and the lexical parent when
    /// that differs.
    fn parents(&self) -> Vec<Self> {
        let physical = if self.virt.is_empty() {
            let parent = self.real.parent().unwrap_or(&self.real).to_path_buf();
            Self {
                real: parent.clone(),
                virt: Vec::new(),
                lexical: parent,
            }
        } else {
            let mut up = self.clone();
            up.virt.pop();
            up.lexical = up.path();
            up
        };
        let mut parents = vec![physical];
        let lexical_parent = self.lexical.parent().unwrap_or(&self.lexical);
        if let Some(lexical) = Self::locate(lexical_parent)
            && !parents.contains(&lexical)
        {
            parents.push(lexical);
        }
        parents
    }
}

/// `path` with `.` dropped and `..` taken lexically.
fn lexical_clean(path: &Path) -> PathBuf {
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    clean
}

/// How a walk began, which decides whether a walk that matches nothing
/// still names something.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Start {
    /// At a `/` that begins a word or follows a character that is not part
    /// of a name: `/` alone reads the root.
    Absolute,
    /// At a `/` inside a name (`out/`, `data/dev/x`): a guess, which reads
    /// only what lies two names or more below the root, and nothing it
    /// cannot resolve.
    Interior,
    /// At a `~`: alone it reads the home.
    Home,
    /// Relative to a base: matching nothing, it is a write target only when
    /// its word goes on past a `/`.
    Relative,
}

/// One entry a walk steps into.
#[derive(Clone, Copy)]
struct Step<'a> {
    at: &'a At,
    name: &'a str,
    /// Where its name ends in the text.
    end: usize,
    /// Where the hit's span begins.
    cover: usize,
    /// How many names the walk has matched, this one included.
    depth: u32,
    start: Start,
}

/// A directory's entries, as the walker matches them.
#[derive(Debug)]
enum Listing {
    Listed {
        names: BTreeSet<String>,
        /// The first byte of each name (folded, when matched without case).
        first: Box<[bool; 256]>,
        longest: usize,
        /// Lower-cased name → names, when the directory answers to a name
        /// in another case.
        folded: Option<HashMap<String, Vec<String>>>,
        /// The names that are not UTF-8. Text never spells one, but a glob
        /// a stage expands matches it, and so does a name a stage adds to
        /// (`n?`, `m` read as `m<suffix>`): the walk reaches them by their
        /// bytes (R1.1).
        opaque: Vec<OsString>,
    },
    Probe,
    Unresolvable,
}

/// The filesystem as the judge sees it, with its listings cached.
#[derive(Debug, Default)]
pub(super) struct Fs {
    listings: HashMap<PathBuf, Listing>,
}

impl Fs {
    /// Walk `text` from `at`, beginning at byte `pos`: its hits, each span
    /// beginning at `cover`.
    pub fn walk(
        &mut self,
        text: &str,
        at: At,
        pos: usize,
        cover: usize,
        start: Start,
        budget: &mut Budget,
    ) -> Result<Vec<Hit>, Exceeded> {
        let mut found = Vec::new();
        let out = &mut found;
        let bytes = text.as_bytes();
        let mut stack = vec![(at, pos, 0u32)];
        let mut seen = HashSet::new();
        while let Some((at, pos, depth)) = stack.pop() {
            budget.spend()?;
            if !seen.insert((at.clone(), pos)) {
                continue;
            }
            let mut p = pos;
            while bytes.get(p) == Some(&b'/') {
                p += 1;
            }
            let word_end = word_end(text, p);
            let rest_end = strip_trailing(text, p, word_end);
            // A word that ends in `?` is a glob to a stage that globs it:
            // each entry it matches, of the base or of the directory a path
            // reached (`open/ic?`), is read (§3.3 item 6).
            if start != Start::Interior
                && at.virt.is_empty()
                && let Some((stem, n, end)) = trailing_glob(text, p, word_end)
            {
                let matched = match self.glob(&at.real, stem, n) {
                    // `.?` matches `..`, which no listing holds.
                    Ok(_) if stem == "." && n == 1 => Err(()),
                    other => other,
                };
                match matched {
                    Ok(names) => {
                        for name in names {
                            budget.spend()?;
                            out.push(self.entry_hit(&at.real.join(&name), cover..end));
                        }
                    }
                    Err(()) => out.push(Hit {
                        span: cover..end,
                        kind: HitKind::Unresolvable,
                    }),
                }
            }
            // `.` or `..` alone names its directory, unless it closes a
            // longer word (`start).`): then it is trailing punctuation.
            let dotted = dots(text, p).filter(|_| p < rest_end || !closes_a_word(text, p));
            if p >= rest_end && dotted.is_none() {
                let names_dir = match start {
                    Start::Absolute | Start::Home => true,
                    Start::Relative => depth > 0,
                    Start::Interior => depth >= 2,
                };
                if names_dir {
                    out.push(self.dir_hit(&at, cover..p.max(pos)));
                }
                continue;
            }
            match dotted {
                Some(1) => {
                    stack.push((at, p + 1, depth.max(1)));
                    continue;
                }
                Some(_) => {
                    for parent in at.parents() {
                        stack.push((parent, p + 2, depth.max(1)));
                    }
                    continue;
                }
                None => {}
            }
            let mut entered = false;
            if at.virt.is_empty() {
                for end in candidate_ends(text, p) {
                    let names = match self.lookup(&at.real, &text[p..end]) {
                        Ok(names) => names,
                        Err(()) => {
                            if start != Start::Interior {
                                out.push(Hit {
                                    span: cover..end,
                                    kind: HitKind::Unresolvable,
                                });
                            }
                            entered = true;
                            break;
                        }
                    };
                    for name in names {
                        entered = true;
                        budget.spend()?;
                        let step = Step {
                            at: &at,
                            name: &name,
                            end,
                            cover,
                            depth: depth + 1,
                            start,
                        };
                        self.enter(text, &step, &mut stack, out);
                    }
                }
            }
            if entered {
                continue;
            }
            let rest = &text[p..rest_end];
            let matched = depth > 0;
            let mut written = at.virt.join("/");
            if !written.is_empty() {
                written.push('/');
            }
            written.push_str(rest);
            let kind = match start {
                // A word that names nothing from a base is a token; its
                // prefix reads are an absent span's (§3.3 items 4, 6).
                Start::Relative if !matched && !rest.contains('/') => HitKind::Token {
                    ancestor: at.real.clone(),
                    rest: written,
                },
                Start::Interior if !matched => continue,
                Start::Absolute | Start::Home | Start::Relative | Start::Interior => {
                    HitKind::Absent {
                        ancestor: at.real.clone(),
                        rest: written,
                    }
                }
            };
            out.push(Hit {
                span: cover..rest_end,
                kind,
            });
            if at.virt.is_empty() {
                let first_end = rest.find('/').map_or(rest_end, |at| p + at);
                let first = &text[p..first_end];
                let mut near = Vec::new();
                for (k, _) in first.char_indices().skip(1) {
                    let names = self.lookup(&at.real, &first[..k]).unwrap_or_default();
                    near.extend(names.into_iter().map(|name| (OsString::from(name), p + k)));
                }
                near.extend(
                    self.extensions(&at.real, first)
                        .into_iter()
                        .map(|name| (name, first_end)),
                );
                for (name, end) in near {
                    budget.spend()?;
                    let hit = self.entry_hit(&at.real.join(&name), cover..end);
                    if keep(start, depth + 1, &hit.kind) {
                        out.push(hit);
                    }
                }
            }
        }
        Ok(found)
    }

    /// The hit of a walk that ended in directory `at`.
    fn dir_hit(&self, at: &At, span: Range<usize>) -> Hit {
        if at.virt.is_empty() {
            return self.entry_hit(&at.real, span);
        }
        Hit {
            span,
            kind: HitKind::Absent {
                ancestor: at.real.clone(),
                rest: at.virt.join("/"),
            },
        }
    }

    /// The hit for the entry at `path` (in an existing, canonical
    /// directory): followed if it is a symlink.
    fn entry_hit(&self, path: &Path, span: Range<usize>) -> Hit {
        let kind = match resolve(path) {
            Resolved::Existing(path, meta) => HitKind::Existing {
                stat: identity(&meta),
                dir: meta.is_dir(),
                path,
            },
            Resolved::Dangling(target) => absent_at(&target),
            Resolved::Unresolvable => HitKind::Unresolvable,
        };
        Hit { span, kind }
    }

    /// The entries of `dir` whose names `prefix` begins, cut where the
    /// name has a character other than a letter or a digit. None for a
    /// directory too large to list.
    fn extensions(&mut self, dir: &Path, prefix: &str) -> Vec<OsString> {
        let listing = self
            .listings
            .entry(dir.to_path_buf())
            .or_insert_with(|| list(dir));
        let Listing::Listed {
            names,
            folded,
            opaque,
            ..
        } = listing
        else {
            return Vec::new();
        };
        let cut = |name: &str| {
            name.get(prefix.len()..)
                .and_then(|tail| tail.chars().next())
                .is_some_and(|c| !c.is_alphanumeric())
        };
        let mut found: Vec<OsString> = match folded {
            None => names
                .range::<str, _>((Bound::Excluded(prefix), Bound::Unbounded))
                .take_while(|name| name.starts_with(prefix))
                .filter(|name| cut(name))
                .map(OsString::from)
                .collect(),
            Some(_) => {
                let lower = prefix.to_lowercase();
                names
                    .iter()
                    .filter(|name| {
                        name.get(..prefix.len())
                            .is_some_and(|head| head.to_lowercase() == lower)
                            && cut(name)
                    })
                    .map(OsString::from)
                    .collect()
            }
        };
        // A name that is not UTF-8: its lossy spelling, whose invalid bytes
        // are each a character that is not a letter or a digit.
        found.extend(
            opaque
                .iter()
                .filter(|name| {
                    let lossy = name.to_string_lossy();
                    let head = lossy.get(..prefix.len());
                    let begins = match folded {
                        None => head == Some(prefix),
                        Some(_) => {
                            head.is_some_and(|head| head.to_lowercase() == prefix.to_lowercase())
                        }
                    };
                    begins && cut(&lossy)
                })
                .cloned(),
        );
        found
    }

    /// The entries of `dir` that `stem` followed by `n` `?` matches as a
    /// glob, hidden ones included, in any case where the directory matches
    /// without case. An error when `dir` cannot be listed in full.
    fn glob(&mut self, dir: &Path, stem: &str, n: usize) -> Result<Vec<OsString>, ()> {
        let listing = self
            .listings
            .entry(dir.to_path_buf())
            .or_insert_with(|| list(dir));
        let Listing::Listed {
            names,
            folded,
            opaque,
            ..
        } = listing
        else {
            return Err(());
        };
        let length = stem.chars().count() + n;
        let lower = stem.to_lowercase();
        let begins = |name: &str| match folded {
            None => name.starts_with(stem),
            Some(_) => name.to_lowercase().starts_with(&lower),
        };
        let mut found: Vec<OsString> = names
            .iter()
            .filter(|name| name.chars().count() == length && begins(name))
            .map(OsString::from)
            .collect();
        // A name that is not UTF-8 is as many characters as a glob counts
        // it: each invalid sequence one (its lossy spelling) or each invalid
        // byte one (a shell, Python's `glob`). Either matches.
        found.extend(
            opaque
                .iter()
                .filter(|name| {
                    let lossy = name.to_string_lossy();
                    (lossy.chars().count()..=name.len()).contains(&length) && begins(&lossy)
                })
                .cloned(),
        );
        Ok(found)
    }

    /// Step into the entry `step.name` of `step.at`, matched up to byte
    /// `step.end`.
    fn enter(
        &self,
        text: &str,
        step: &Step<'_>,
        stack: &mut Vec<(At, usize, u32)>,
        out: &mut Vec<Hit>,
    ) {
        let Step {
            at,
            name,
            end,
            cover,
            depth,
            start,
        } = *step;
        let path = at.real.join(name);
        let continues = text.as_bytes().get(end) == Some(&b'/');
        let hit = self.entry_hit(&path, cover..end);
        let mut after = end;
        while text.as_bytes().get(after) == Some(&b'/') {
            after += 1;
        }
        let leaves = continues && dots(text, after) == Some(2);
        match &hit.kind {
            HitKind::Existing {
                path: canonical,
                dir: true,
                ..
            } if continues => {
                // `dir/..` names `dir` on the way: the kernel looks inside it.
                if leaves && keep(start, depth, &hit.kind) {
                    out.push(hit.clone());
                }
                stack.push((
                    At {
                        real: canonical.clone(),
                        virt: Vec::new(),
                        lexical: at.lexical.join(name),
                    },
                    end,
                    depth,
                ));
            }
            HitKind::Existing { dir: false, .. } if continues => {
                // `file/..` is the file's directory to `normpath`.
                if leaves {
                    stack.push((at.clone(), after + 2, depth));
                }
                if keep(start, depth, &hit.kind) {
                    out.push(hit);
                }
            }
            HitKind::Absent { .. } if continues => {
                // A dangling link a path goes on through: the rest is below
                // its target.
                let rest_end = strip_trailing(text, end, word_end(text, end));
                let mut hit = hit;
                if let HitKind::Absent { rest, .. } = &mut hit.kind
                    && end < rest_end
                {
                    rest.push_str(&text[end..rest_end]);
                    hit.span = cover..rest_end;
                }
                out.push(hit);
            }
            HitKind::Existing { .. } | HitKind::Absent { .. } | HitKind::Unresolvable => {
                if keep(start, depth, &hit.kind) {
                    out.push(hit);
                }
            }
            // An entry's hit is never a token.
            HitKind::Token { .. } => {}
        }
    }

    /// The names of `dir`'s entries that `candidate` spells: itself, or
    /// each name it spells in another case where the directory matches
    /// without case. An error when the directory cannot be read.
    fn lookup(&mut self, dir: &Path, candidate: &str) -> Result<Vec<String>, ()> {
        if candidate.len() > NAME_MAX || candidate.is_empty() {
            return Ok(Vec::new());
        }
        let listing = self
            .listings
            .entry(dir.to_path_buf())
            .or_insert_with(|| list(dir));
        match listing {
            Listing::Listed {
                names,
                first,
                longest,
                folded,
                ..
            } => {
                if candidate.len() > *longest {
                    return Ok(Vec::new());
                }
                let lead = candidate.as_bytes()[0];
                match folded {
                    None => {
                        if !first[usize::from(lead)] {
                            return Ok(Vec::new());
                        }
                        Ok(names
                            .contains(candidate)
                            .then(|| candidate.to_string())
                            .into_iter()
                            .collect())
                    }
                    Some(folded) => {
                        if lead.is_ascii() && !first[usize::from(lead.to_ascii_lowercase())] {
                            return Ok(Vec::new());
                        }
                        Ok(folded
                            .get(&candidate.to_lowercase())
                            .cloned()
                            .unwrap_or_default())
                    }
                }
            }
            Listing::Probe => match std::fs::symlink_metadata(dir.join(candidate)) {
                Ok(_) => Ok(vec![candidate.to_string()]),
                Err(error) if absent(&error) => Ok(Vec::new()),
                Err(_) => Err(()),
            },
            Listing::Unresolvable => Err(()),
        }
    }
}

/// Whether a walk keeps a hit `depth` names below where it began. A walk
/// from a `/` inside a name (`data/dev/x`, `out/home`) is a guess: it reads
/// nothing at the root's first level and nothing it cannot resolve.
fn keep(start: Start, depth: u32, kind: &HitKind) -> bool {
    match (start, kind) {
        (Start::Interior, HitKind::Unresolvable) => false,
        (Start::Interior, HitKind::Existing { .. }) => depth >= 2,
        _ => true,
    }
}

/// List `dir` for the walker.
fn list(dir: &Path) -> Listing {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if absent(&error) => return Listing::Probe,
        // A permission error (a directory that may be searched but not
        // listed included), an I/O error or a stale handle: the walk cannot
        // see what the text names in it, nor what the text cuts short.
        Err(_) => return Listing::Unresolvable,
    };
    let mut names = BTreeSet::new();
    let mut opaque = Vec::new();
    for (count, entry) in entries.enumerate() {
        if count >= MAX_LISTED {
            return Listing::Probe;
        }
        match entry {
            Ok(entry) => match entry.file_name().into_string() {
                Ok(name) => {
                    names.insert(name);
                }
                Err(name) => opaque.push(name),
            },
            Err(_) => return Listing::Unresolvable,
        }
    }
    let insensitive = matches_without_case(&names, |flipped| {
        std::fs::symlink_metadata(dir.join(flipped)).is_ok()
    });
    let folded = insensitive.then(|| {
        let mut folded: HashMap<String, Vec<String>> = HashMap::new();
        for name in &names {
            folded
                .entry(name.to_lowercase())
                .or_default()
                .push(name.clone());
        }
        folded
    });
    let mut first = Box::new([false; 256]);
    for name in &names {
        let lead = name.as_bytes()[0];
        first[usize::from(lead)] = true;
        first[usize::from(lead.to_ascii_lowercase())] |= folded.is_some();
    }
    let longest = names.iter().map(String::len).max().unwrap_or(0);
    Listing::Listed {
        names,
        first,
        longest,
        folded,
        opaque,
    }
}

/// Whether a directory that lists `names` matches names without case: a
/// name of it asked in another case (`found`) finds an entry the listing
/// does not hold. Each name is asked with its ASCII letters flipped, which
/// every filesystem that matches without case folds, and with each letter
/// that has a one-to-one case pair flipped, in any script (`Σ001` asked as
/// `σ001`, T9). A probe the filesystem folds otherwise (a letter its case
/// table lacks, an entry removed since the listing) is not the answer: any
/// probe that finds an entry decides, and the next name is asked while
/// none has, up to [`MAX_CASE_PROBES`] probes.
pub(super) fn matches_without_case(
    names: &BTreeSet<String>,
    mut found: impl FnMut(&str) -> bool,
) -> bool {
    let mut probes = 0;
    for name in names {
        let ascii = flip_ascii(name);
        let full = flip_case(name);
        let spellings = if full == ascii {
            vec![ascii]
        } else {
            vec![ascii, full]
        };
        for flipped in spellings {
            // A name the listing holds in both cases says nothing of a
            // name in another case.
            if flipped == *name || names.contains(&flipped) {
                continue;
            }
            if probes == MAX_CASE_PROBES {
                return false;
            }
            probes += 1;
            if found(&flipped) {
                return true;
            }
        }
    }
    false
}

/// `name` with each ASCII letter in its other case (`Ärzte` → `ÄRZTE`).
pub(super) fn flip_ascii(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                c.to_ascii_uppercase()
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// `name` with each letter that has a one-to-one case pair, in any script,
/// in its other case (`Ärzte` → `äRZTE`). A letter is kept when its other
/// case is more than one character (`ß`) or does not lead back to it (the
/// dotless `ı`, whose upper case `I` has the lower case `i`; the long `ſ`;
/// the Kelvin sign; the final `ς`): a filesystem folds those otherwise or
/// not at all.
pub(super) fn flip_case(name: &str) -> String {
    fn single(mut chars: impl Iterator<Item = char>) -> Option<char> {
        let c = chars.next()?;
        chars.next().is_none().then_some(c)
    }
    name.chars()
        .map(|c| {
            let pair = if c.is_lowercase() {
                single(c.to_uppercase()).filter(|&other| single(other.to_lowercase()) == Some(c))
            } else if c.is_uppercase() {
                single(c.to_lowercase()).filter(|&other| single(other.to_uppercase()) == Some(c))
            } else {
                None
            };
            pair.unwrap_or(c)
        })
        .collect()
}

/// What scanning a directory read for symlinks found.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Scan {
    /// Each symlink's target, at any depth: existing (canonical) or absent.
    Links(Vec<HitKind>),
    /// More than the bound's entries.
    Bound,
    /// A directory in it could not be read.
    Unresolvable,
}

/// Every symlink inside `dir`, at any depth, resolved, scanning at most
/// `max` entries. Symlinks are not followed into; the judge reads each
/// target, and scans it when it is a directory.
pub(super) fn scan_links(dir: &Path, max: usize, budget: &Budget) -> Result<Scan, Exceeded> {
    let mut pending = vec![dir.to_path_buf()];
    let mut seen = 0usize;
    let mut links = Vec::new();
    while let Some(dir) = pending.pop() {
        budget.check()?;
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return Ok(Scan::Unresolvable);
        };
        for entry in entries {
            seen += 1;
            if seen > max {
                return Ok(Scan::Bound);
            }
            let Ok(entry) = entry else {
                return Ok(Scan::Unresolvable);
            };
            let Ok(kind) = entry.file_type() else {
                return Ok(Scan::Unresolvable);
            };
            if kind.is_symlink() {
                links.push(match resolve(&entry.path()) {
                    Resolved::Existing(path, meta) => HitKind::Existing {
                        stat: identity(&meta),
                        dir: meta.is_dir(),
                        path,
                    },
                    Resolved::Dangling(target) => absent_at(&target),
                    Resolved::Unresolvable => HitKind::Unresolvable,
                });
            } else if kind.is_dir() {
                pending.push(entry.path());
            }
        }
    }
    Ok(Scan::Links(links))
}

/// What an entry resolves to.
enum Resolved {
    Existing(PathBuf, Metadata),
    /// A symlink whose target is not there: the target, absolute.
    Dangling(PathBuf),
    Unresolvable,
}

/// Resolve the entry at `path`, following a symlink to its canonical
/// target.
fn resolve(path: &Path) -> Resolved {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(_) => return Resolved::Unresolvable,
    };
    if !meta.file_type().is_symlink() {
        if magic(path) {
            return Resolved::Unresolvable;
        }
        return Resolved::Existing(path.to_path_buf(), meta);
    }
    match std::fs::canonicalize(path) {
        Ok(target) if magic(&target) => Resolved::Unresolvable,
        Ok(target) => match std::fs::metadata(&target) {
            Ok(meta) => Resolved::Existing(target, meta),
            Err(_) => Resolved::Unresolvable,
        },
        Err(error) if absent(&error) => dangling_target(path),
        Err(_) => Resolved::Unresolvable,
    }
}

/// The absolute, lexically clean target of the dangling link at `path`;
/// unresolvable when a link it goes through loops or cannot be read.
fn dangling_target(path: &Path) -> Resolved {
    let mut current = path.to_path_buf();
    for _ in 0..40 {
        let target = match std::fs::read_link(&current) {
            Ok(target) => target,
            Err(_) => return Resolved::Unresolvable,
        };
        let parent = current.parent().unwrap_or(Path::new("/"));
        let joined = lexical_clean(&parent.join(target));
        match std::fs::symlink_metadata(&joined) {
            Ok(meta) if meta.file_type().is_symlink() => current = joined,
            Ok(_) => return Resolved::Unresolvable,
            Err(error) if absent(&error) => {
                if magic(&joined) {
                    return Resolved::Unresolvable;
                }
                return Resolved::Dangling(joined);
            }
            Err(_) => return Resolved::Unresolvable,
        }
    }
    Resolved::Unresolvable
}

/// The absent span of the path `target` (absolute, clean): its deepest
/// existing directory and the rest.
fn absent_at(target: &Path) -> HitKind {
    match At::locate(target) {
        Some(at) if !at.virt.is_empty() => HitKind::Absent {
            ancestor: at.real,
            rest: at.virt.join("/"),
        },
        _ => match target.parent().and_then(At::locate) {
            Some(at) => {
                let mut rest = at.virt.join("/");
                if let Some(name) = target.file_name().and_then(|n| n.to_str()) {
                    if !rest.is_empty() {
                        rest.push('/');
                    }
                    rest.push_str(name);
                    HitKind::Absent {
                        ancestor: at.real,
                        rest,
                    }
                } else {
                    HitKind::Unresolvable
                }
            }
            None => HitKind::Unresolvable,
        },
    }
}

/// Whether `error` says only that nothing is there.
fn absent(error: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    matches!(
        error.kind(),
        ErrorKind::NotFound
            | ErrorKind::NotADirectory
            | ErrorKind::InvalidInput
            | ErrorKind::InvalidFilename
    )
}

/// Whether `path` (canonical) is under `/proc` or `/dev`, whose entries are
/// magic links and devices. `/dev/shm` is not: it is the POSIX
/// shared-memory tmpfs, which holds ordinary files and directories (a host
/// that keeps its work in RAM keeps it there), and what lies in it is judged
/// like anything else. Nor is `/dev` itself, the folder a walk to it passes
/// through: read whole, its links to `/proc` still make it unresolvable. A
/// symlink in `/dev/shm` is followed to its canonical target, which is
/// magic when it lies elsewhere under `/dev` or `/proc`.
pub(super) fn magic(path: &Path) -> bool {
    path.starts_with("/proc")
        || (path.starts_with("/dev") && path != Path::new("/dev") && !path.starts_with(SHM))
}

/// The POSIX shared-memory tmpfs ([`magic`]).
const SHM: &str = "/dev/shm";

/// The stat identity in `meta`.
pub(super) fn identity(meta: &Metadata) -> StatIdentity {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        StatIdentity {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.size(),
            mtime_ns: meta
                .mtime()
                .saturating_mul(1_000_000_000)
                .saturating_add(meta.mtime_nsec()),
        }
    }
    #[cfg(not(unix))]
    {
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX));
        StatIdentity {
            dev: 0,
            ino: 0,
            size: meta.len(),
            mtime_ns,
        }
    }
}

/// Whether `c` may sit inside a name without ending it.
fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')
}

/// Where a name beginning at byte `p` may end: before a `/`, before a
/// character outside `[A-Za-z0-9_.-]`, or at the end, within `NAME_MAX`
/// bytes.
fn candidate_ends(text: &str, p: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    for (i, c) in text[p..].char_indices() {
        if i > NAME_MAX {
            return ends;
        }
        if i > 0 && !name_char(c) {
            ends.push(p + i);
        }
        if c == '/' {
            return ends;
        }
    }
    if text.len() - p <= NAME_MAX {
        ends.push(text.len());
    }
    ends
}

/// Whether the text at `p` is a `.` (1) or `..` (2) name.
fn dots(text: &str, p: usize) -> Option<usize> {
    let rest = &text[p..];
    let ends = |n: usize| rest[n..].chars().next().is_none_or(|c| !name_char(c));
    if rest.starts_with("..") && ends(2) {
        Some(2)
    } else if rest.starts_with('.') && ends(1) {
        Some(1)
    } else {
        None
    }
}

/// Whether the dots at byte `p` follow a closing mark of the word they end:
/// `)`, `]`, `}`, `!`, `?`, or a quote that closes one opened in the word
/// (`start).`, `"done".`). They do not after a separator, a `/`, an opening
/// quote or the word's start (`--data=.`, `x/..`, `'.'`).
fn closes_a_word(text: &str, p: usize) -> bool {
    let start = text[..p]
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace())
        .map_or(0, |(at, c)| at + c.len_utf8());
    let word = &text[start..p];
    match word.chars().next_back() {
        Some(')' | ']' | '}' | '!' | '?') => true,
        Some(quote @ ('"' | '\'')) => word.matches(quote).count() % 2 == 0,
        _ => false,
    }
}

/// The end of the word that byte `p` is in: the next white space.
pub(super) fn word_end(text: &str, p: usize) -> usize {
    text[p..]
        .find(char::is_whitespace)
        .map_or(text.len(), |at| p + at)
}

/// The characters stripped from a word's end (§3.3 item 6).
pub(super) const TRAILING: &[char] = &[')', ']', '}', '"', '\'', ',', '.', ';', ':', '!', '?'];

/// The end of `text[p..end]` with trailing punctuation stripped.
pub(super) fn strip_trailing(text: &str, p: usize, end: usize) -> usize {
    p + text[p..end].trim_end_matches(TRAILING).len()
}

/// The glob the word `text[p..end]` ends in, when, with its trailing
/// punctuation but `?` stripped, it ends in `?` and holds no `/`: its stem,
/// how many `?` follow it, and where they end.
fn trailing_glob(text: &str, p: usize, end: usize) -> Option<(&str, usize, usize)> {
    let word = text[p..end].trim_end_matches(|c| c != '?' && TRAILING.contains(&c));
    let stem = word.trim_end_matches('?');
    let n = word.len() - stem.len();
    (n > 0 && !stem.contains('/')).then_some((stem, n, p + word.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> Budget {
        Budget {
            deadline: Instant::now() + std::time::Duration::from_secs(30),
            candidates: 100_000,
        }
    }

    fn tree() -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("srv/EEG Exports/Patient 001")).unwrap();
        std::fs::write(root.join("srv/EEG Exports/Patient 001/rec.edf"), b"x").unwrap();
        std::fs::create_dir_all(root.join("srv/a b")).unwrap();
        std::fs::create_dir_all(root.join("srv/a")).unwrap();
        std::fs::write(root.join("srv/a b/x"), b"x").unwrap();
        std::fs::write(root.join("srv/data.edf"), b"x").unwrap();
        std::fs::create_dir_all(root.join("other")).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("other"), root.join("srv/link")).unwrap();
            std::os::unix::fs::symlink(root.join("gone/x"), root.join("srv/dangle")).unwrap();
            std::os::unix::fs::symlink(root.join("srv/loop"), root.join("srv/loop")).unwrap();
        }
        tmp
    }

    fn hits(text: &str, at: At, start: Start) -> Vec<Hit> {
        let pos = if start == Start::Absolute { 1 } else { 0 };
        Fs::default()
            .walk(text, at, pos, 0, start, &mut budget())
            .unwrap()
    }

    fn existing(hits: &[Hit]) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = hits
            .iter()
            .filter_map(|hit| match &hit.kind {
                HitKind::Existing { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        paths.sort();
        paths.dedup();
        paths
    }

    #[test]
    fn names_with_spaces_end_where_the_filesystem_says() {
        let tmp = tree();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let text = format!(
            "{}/srv/EEG Exports/Patient 001/rec.edf --out x",
            root.display()
        );
        let found = hits(&text, At::root(), Start::Absolute);
        let rec = root.join("srv/EEG Exports/Patient 001/rec.edf");
        assert_eq!(existing(&found), std::slice::from_ref(&rec));
        let span = found
            .iter()
            .find(|hit| matches!(&hit.kind, HitKind::Existing { path, .. } if *path == rec))
            .unwrap()
            .span
            .clone();
        assert_eq!(&text[span], &text[..text.len() - " --out x".len()]);
        // Both `a` and `a b` are followed.
        let text = format!("{}/srv/a b/x", root.display());
        let found = hits(&text, At::root(), Start::Absolute);
        assert_eq!(
            existing(&found),
            [root.join("srv/a"), root.join("srv/a b/x")]
        );
    }

    #[test]
    fn dots_links_and_absent_spans() {
        let tmp = tree();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let r = root.display();
        // `..` physically and lexically: link/.. is root/ physically, srv/
        // lexically. The link's target is read on the way.
        let found = hits(
            &format!("{r}/srv/link/../data.edf"),
            At::root(),
            Start::Absolute,
        );
        assert_eq!(
            existing(&found),
            [root.join("other"), root.join("srv/data.edf")]
        );
        // Only the physical parent (root/) holds srv/data.edf below it.
        let found = hits(
            &format!("{r}/srv/link/../srv/data.edf"),
            At::root(),
            Start::Absolute,
        );
        assert_eq!(
            existing(&found),
            [root.join("other"), root.join("srv/data.edf")]
        );
        // A file followed by `/..` is its directory to normpath.
        let found = hits(
            &format!("{r}/srv/data.edf/../a"),
            At::root(),
            Start::Absolute,
        );
        assert_eq!(
            existing(&found),
            [root.join("srv/a"), root.join("srv/data.edf")]
        );
        // An absent child, and a glued suffix reads what it begins with.
        let found = hits(&format!("{r}/srv/data.edfXYZ"), At::root(), Start::Absolute);
        assert_eq!(existing(&found), [root.join("srv/data.edf")]);
        assert!(found.iter().any(|hit| hit.kind
            == HitKind::Absent {
                ancestor: root.join("srv"),
                rest: "data.edfXYZ".into()
            }));
        // A dangling link is a write target at its target; a loop is not
        // resolvable.
        let found = hits(&format!("{r}/srv/dangle"), At::root(), Start::Absolute);
        assert!(found.iter().any(|hit| hit.kind
            == HitKind::Absent {
                ancestor: root.clone(),
                rest: "gone/x".into()
            }));
        let found = hits(&format!("{r}/srv/loop"), At::root(), Start::Absolute);
        assert!(found.iter().any(|hit| hit.kind == HitKind::Unresolvable));
        // `/proc` and `/dev` are magic.
        let found = hits("/proc/self/cwd", At::root(), Start::Absolute);
        assert_eq!(
            found.iter().map(|h| &h.kind).collect::<Vec<_>>(),
            [&HitKind::Unresolvable]
        );
    }

    #[test]
    fn relative_walks_name_absent_text_only_past_a_slash() {
        let tmp = tree();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let base = At::locate(&root.join("srv")).unwrap();
        assert_eq!(
            existing(&hits("data.edf", base.clone(), Start::Relative)),
            [root.join("srv/data.edf")]
        );
        // A word that names nothing is a token, which the stores judge.
        assert_eq!(
            hits("zeta", base.clone(), Start::Relative)
                .iter()
                .map(|h| &h.kind)
                .collect::<Vec<_>>(),
            [&HitKind::Token {
                ancestor: root.join("srv"),
                rest: "zeta".into()
            }]
        );
        // R2.4: a token has an absent span's prefix reads: the entries it
        // is glued after (`a` in `adamw`) and the entries it cuts short at a
        // delimiter (`EEG Exports` from `EEG`).
        let found = hits("adamw", base.clone(), Start::Relative);
        assert!(found.iter().any(|h| h.kind
            == HitKind::Token {
                ancestor: root.join("srv"),
                rest: "adamw".into()
            }));
        assert_eq!(existing(&found), [root.join("srv/a")]);
        assert_eq!(
            existing(&hits("EEG", base.clone(), Start::Relative)),
            [root.join("srv/EEG Exports")]
        );
        // `.` and `..` alone name the base and its parent.
        assert_eq!(
            existing(&hits(".", base.clone(), Start::Relative)),
            [root.join("srv")]
        );
        assert_eq!(
            existing(&hits("..", base.clone(), Start::Relative)),
            std::slice::from_ref(&root)
        );
        // A walk that begins at the dots closing a longer word reads
        // nothing; one after a separator or an opening quote reads the base.
        for (text, at) in [("start).", 6), ("\"done\".", 6), ("why?..", 4)] {
            let found = Fs::default()
                .walk(text, base.clone(), at, at, Start::Relative, &mut budget())
                .unwrap();
            assert!(found.is_empty(), "{text}: {found:?}");
        }
        for (text, at) in [("--data=.", 7), ("'.'", 1), ("(.)", 1)] {
            let found = Fs::default()
                .walk(text, base.clone(), at, at, Start::Relative, &mut budget())
                .unwrap();
            assert_eq!(existing(&found), [root.join("srv")], "{text}");
        }
        let found = hits("out/x", base.clone(), Start::Relative);
        assert_eq!(
            found.iter().map(|h| &h.kind).collect::<Vec<_>>(),
            [&HitKind::Absent {
                ancestor: root.join("srv"),
                rest: "out/x".into()
            }]
        );
        // A base that is not there yet is empty, and its absent spans start
        // at what exists.
        let job = At::locate(&root.join("jobs/j1")).unwrap();
        assert_eq!(job.path(), root.join("jobs/j1"));
        let found = hits("out/", job, Start::Relative);
        assert_eq!(
            found.iter().map(|h| &h.kind).collect::<Vec<_>>(),
            [&HitKind::Absent {
                ancestor: root.clone(),
                rest: "jobs/j1/out/".into()
            }]
        );
    }

    #[test]
    fn the_candidate_bound_stops_a_walk() {
        let tmp = tree();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let mut fs = Fs::default();
        let mut tight = Budget {
            deadline: Instant::now() + std::time::Duration::from_secs(30),
            candidates: 2,
        };
        let text = format!("{}/srv/a b/x", root.display());
        assert_eq!(
            fs.walk(&text, At::root(), 1, 0, Start::Absolute, &mut tight,),
            Err(Exceeded)
        );
    }
}
