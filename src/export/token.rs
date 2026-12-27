// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Admitted ids (docs/EXPORT_BOUNDARY.md §7.1): `Open<K>` is an id of kind
//! `K` the boundary allowed, and [`Admitted`] a row it let through.
//!
//! Only this module mints either, for the boundary's admissions
//! (`export::admit`, this module's parent: the minting functions are
//! visible to it alone). A surface that emits an id takes an `Open<K>`, so
//! an id the boundary did not judge cannot reach an export, and a
//! `Measure`, `Agg` or `Digest` draws only on admitted rows.
//!
//! What visibility cannot hold across crates, the source guard test
//! (`source_guard`, in this file) does: only this file calls `Admitted::admitted_by_the_boundary`, and
//! only the listed files implement `Classified`, `AdmittedJob` or
//! `Vocabulary`, or serialize a class by its tag (docs/EXPORT_BOUNDARY.md
//! §15).
//!
//! In tests and debug builds every minted id is also recorded in the
//! approval log ([`approved`]), so a property test can check that every id
//! an answer carries was admitted.

use std::marker::PhantomData;

use serde::{Serialize, Serializer};

pub use blut_types::cloud::Admitted;
use blut_types::cloud::{AdmittedJob, ClassTag, Classified, serialize_class};

mod sealed {
    pub trait Sealed {}
}

/// What an admitted id names. Sealed: the kinds below only.
pub trait Kind: sealed::Sealed {}

macro_rules! kinds {
    ($($(#[$doc:meta])* $kind:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Debug)]
        pub enum $kind {}
        impl sealed::Sealed for $kind {}
        impl Kind for $kind {}
    )*};
}

kinds! {
    /// A job id.
    Job,
    /// A content id, a model hash or a file SHA-256.
    Hash,
    /// A dataset registry record's id.
    Record,
    /// A registered model's hash.
    Model,
    /// A tenant label.
    Tenant,
    /// An experiment's name.
    Experiment,
    /// A path whose every record the boundary allows.
    Path,
}

/// An id of kind `K` the boundary admitted. It has no public constructor:
///
/// ```compile_fail,E0624
/// use blut::export::token::{Job, Open};
/// let forged: Open<Job> = Open::mint("20270101-000000-000000001".to_string());
/// ```
///
/// ```compile_fail,E0451
/// use blut::export::token::{Job, Open};
/// let forged = Open::<Job> { id: String::new(), kind: std::marker::PhantomData };
/// ```
pub struct Open<K: Kind> {
    id: String,
    kind: PhantomData<fn() -> K>,
}

impl<K: Kind> Open<K> {
    /// Mint an admitted id: for `export::admit` only.
    pub(super) fn mint(id: String) -> Self {
        #[cfg(any(test, debug_assertions))]
        approval_log::record(&id);
        Self {
            id,
            kind: PhantomData,
        }
    }

    /// The id.
    pub fn as_str(&self) -> &str {
        &self.id
    }
}

impl<K: Kind> Clone for Open<K> {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            kind: PhantomData,
        }
    }
}

impl<K: Kind> std::fmt::Debug for Open<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Open").field(&self.id).finish()
    }
}

impl<K: Kind> PartialEq for Open<K> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<K: Kind> Eq for Open<K> {}

impl<K: Kind> PartialOrd for Open<K> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Kind> Ord for Open<K> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.id.cmp(&other.id)
    }
}

impl<K: Kind> std::hash::Hash for Open<K> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<K: Kind> Serialize for Open<K> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Open, self.id.as_str(), serializer)
    }
}

impl<K: Kind> Classified for Open<K> {}

impl AdmittedJob for Open<Job> {}

/// Admit `row`: for `export::admit` only, after the boundary allowed every
/// subject it names.
pub(super) fn admit<R>(row: R) -> Admitted<R> {
    Admitted::admitted_by_the_boundary(row)
}

/// Whether the boundary minted `id` in this process (tests and debug
/// builds only): the property tests' approval log.
#[cfg(any(test, debug_assertions))]
#[doc(hidden)]
pub fn approved(id: &str) -> bool {
    approval_log::contains(id)
}

#[cfg(any(test, debug_assertions))]
mod approval_log {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    static LOG: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

    pub(super) fn record(id: &str) {
        let mut log = LOG
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.insert(id.to_string());
    }

    pub(super) fn contains(id: &str) -> bool {
        LOG.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(id)
    }
}

/// The source guard (docs/EXPORT_BOUNDARY.md §15): a scan of every Rust
/// source of the repository that ships, for what the types cannot hold to
/// one crate or one file. Test code is left out: a crate's own `tests/`
/// directory, every item under `#[cfg(test)]`, and every module file (and
/// its folder) declared under `#[cfg(test)]`.
#[cfg(test)]
pub(crate) mod source_guard {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use syn::visit::{self, Visit};

    /// What a scan looks for.
    #[derive(Clone, Copy, Default)]
    pub(crate) struct Watch<'a> {
        /// A path segment, a method or an imported name.
        pub(crate) idents: &'a [&'a str],
        /// A trait implemented (`impl Trait for`), by its last segment.
        pub(crate) traits: &'a [&'a str],
        /// A string literal, equal in full, macro arguments included.
        pub(crate) literals: &'a [&'a str],
    }

    /// Every Rust source of the repository that ships, by its path from
    /// the root (`/`-separated), parsed. A file that does not parse fails.
    pub(crate) fn sources() -> Vec<(String, syn::File)> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        rust_files(&root, &mut files);
        let mut parsed = Vec::new();
        let mut test_only: Vec<PathBuf> = Vec::new();
        for file in files {
            let text = std::fs::read_to_string(&file).unwrap();
            let ast = syn::parse_file(&text)
                .unwrap_or_else(|e| panic!("{} does not parse: {e}", file.display()));
            test_only.extend(test_modules(&file, &ast));
            parsed.push((file, ast));
        }
        parsed
            .into_iter()
            .filter(|(file, _)| !test_only.iter().any(|skip| file.starts_with(skip)))
            .map(|(file, ast)| {
                let relative = file.strip_prefix(&root).unwrap();
                let relative = relative
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                (relative, ast)
            })
            .collect()
    }

    /// Every use `watch` names in `ast`, outside test code.
    pub(crate) fn uses(ast: &syn::File, watch: Watch<'_>) -> BTreeSet<String> {
        let mut scan = Scan {
            watch,
            found: BTreeSet::new(),
        };
        scan.visit_file(ast);
        scan.found
    }

    /// Every hand-written `impl Serialize for T` in `sources`, as
    /// `file: T`, whose `T` is a class: a type its crate derives
    /// `Classified` for, or implements it for. What such an impl writes is
    /// what no derive checked, field by field. A type is named by its crate
    /// and its name: the orphan rule keeps both impls in its crate.
    pub(crate) fn hand_serialized_classes(sources: &[(String, syn::File)]) -> BTreeSet<String> {
        let mut classes = BTreeSet::new();
        let mut serialized = Vec::new();
        for (file, ast) in sources {
            Impls {
                file,
                krate: crate_of(file),
                classes: &mut classes,
                serialized: &mut serialized,
            }
            .visit_file(ast);
        }
        serialized
            .into_iter()
            .filter(|(file, ty)| classes.contains(&(crate_of(file).to_string(), ty.clone())))
            .map(|(file, ty)| format!("{file}: {ty}"))
            .collect()
    }

    /// The crate `file` (a path from the repository root) belongs to: the
    /// folder that holds its `src/`.
    fn crate_of(file: &str) -> &str {
        if file.starts_with("src/") {
            return "";
        }
        file.find("/src/").map_or("", |at| &file[..at])
    }

    /// The classes one file declares and the types it serializes by hand,
    /// each by its crate.
    struct Impls<'a> {
        file: &'a str,
        krate: &'a str,
        classes: &'a mut BTreeSet<(String, String)>,
        serialized: &'a mut Vec<(String, String)>,
    }

    /// The last segment of `ty`, when it is a path.
    fn type_name(ty: &syn::Type) -> Option<String> {
        match ty {
            syn::Type::Path(path) => path.path.segments.last().map(|s| s.ident.to_string()),
            _ => None,
        }
    }

    /// Whether `attr` is a `#[derive(..)]` naming `Classified`.
    fn derives_classified(attr: &syn::Attribute) -> bool {
        attr.path().is_ident("derive")
            && attr
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Path, syn::Token![,]>::parse_terminated,
                )
                .is_ok_and(|paths| {
                    paths.iter().any(|path| {
                        path.segments
                            .last()
                            .is_some_and(|s| s.ident == "Classified")
                    })
                })
    }

    impl<'ast> Visit<'ast> for Impls<'_> {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if cfg_test(item_attrs(item)) {
                return;
            }
            let declared = match item {
                syn::Item::Struct(i) => Some((&i.attrs, &i.ident)),
                syn::Item::Enum(i) => Some((&i.attrs, &i.ident)),
                _ => None,
            };
            if let Some((attrs, ident)) = declared
                && attrs.iter().any(derives_classified)
            {
                self.classes
                    .insert((self.krate.to_string(), ident.to_string()));
            }
            visit::visit_item(self, item);
        }

        fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
            if let Some((_, path, _)) = &item.trait_
                && let Some(last) = path.segments.last()
                && let Some(ty) = type_name(&item.self_ty)
            {
                if last.ident == "Classified" {
                    self.classes.insert((self.krate.to_string(), ty));
                } else if last.ident == "Serialize" {
                    self.serialized.push((self.file.to_string(), ty));
                }
            }
            visit::visit_item_impl(self, item);
        }
    }

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let crate_root = dir.join("Cargo.toml").is_file();
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                // Build output, version control, and a crate's own tests.
                if name == "target" || name.starts_with('.') || (crate_root && name == "tests") {
                    continue;
                }
                rust_files(&entry.path(), out);
            } else if kind.is_file() && name.ends_with(".rs") {
                out.push(entry.path());
            }
        }
    }

    /// The files and folders of the modules `file` declares under
    /// `#[cfg(test)]` (`mod tests;`, with or without `#[path]`).
    fn test_modules(file: &Path, ast: &syn::File) -> Vec<PathBuf> {
        let dir = file.parent().unwrap();
        let name = file.file_name().unwrap().to_string_lossy();
        let base = if matches!(name.as_ref(), "lib.rs" | "main.rs" | "mod.rs") {
            dir.to_path_buf()
        } else {
            dir.join(file.file_stem().unwrap())
        };
        let mut out = Vec::new();
        for item in &ast.items {
            let syn::Item::Mod(module) = item else {
                continue;
            };
            if module.content.is_some() || !cfg_test(&module.attrs) {
                continue;
            }
            let explicit = module.attrs.iter().find_map(|attr| {
                let syn::Meta::NameValue(meta) = &attr.meta else {
                    return None;
                };
                let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(path),
                    ..
                }) = &meta.value
                else {
                    return None;
                };
                meta.path.is_ident("path").then(|| dir.join(path.value()))
            });
            let module_dir = base.join(module.ident.to_string());
            match explicit {
                Some(path) => {
                    out.push(path.with_extension(""));
                    out.push(path);
                }
                None => {
                    out.push(module_dir.with_extension("rs"));
                    out.push(module_dir);
                }
            }
        }
        out
    }

    /// Whether `attrs` hold the item to test builds: `#[cfg(test)]`, or
    /// `#[cfg(all(.., test, ..))]`.
    fn cfg_test(attrs: &[syn::Attribute]) -> bool {
        fn test_only(meta: &syn::Meta) -> bool {
            match meta {
                syn::Meta::Path(path) => path.is_ident("test"),
                syn::Meta::List(list) if list.path.is_ident("all") => list
                    .parse_args_with(
                        syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
                    )
                    .is_ok_and(|all| all.iter().any(test_only)),
                _ => false,
            }
        }
        attrs.iter().any(|attr| {
            attr.path().is_ident("cfg")
                && attr.parse_args::<syn::Meta>().is_ok_and(|m| test_only(&m))
        })
    }

    fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
        match item {
            syn::Item::Const(i) => &i.attrs,
            syn::Item::Enum(i) => &i.attrs,
            syn::Item::ExternCrate(i) => &i.attrs,
            syn::Item::Fn(i) => &i.attrs,
            syn::Item::ForeignMod(i) => &i.attrs,
            syn::Item::Impl(i) => &i.attrs,
            syn::Item::Macro(i) => &i.attrs,
            syn::Item::Mod(i) => &i.attrs,
            syn::Item::Static(i) => &i.attrs,
            syn::Item::Struct(i) => &i.attrs,
            syn::Item::Trait(i) => &i.attrs,
            syn::Item::TraitAlias(i) => &i.attrs,
            syn::Item::Type(i) => &i.attrs,
            syn::Item::Union(i) => &i.attrs,
            syn::Item::Use(i) => &i.attrs,
            _ => &[],
        }
    }

    struct Scan<'a> {
        watch: Watch<'a>,
        found: BTreeSet<String>,
    }

    impl Scan<'_> {
        fn ident(&mut self, ident: &str) {
            if self.watch.idents.contains(&ident) {
                self.found.insert(ident.to_string());
            }
        }

        fn literal(&mut self, text: &str) {
            if self.watch.literals.contains(&text) {
                self.found.insert(format!("{text:?}"));
            }
        }

        fn tokens(&mut self, tokens: proc_macro2::TokenStream) {
            for token in tokens {
                match token {
                    proc_macro2::TokenTree::Group(group) => self.tokens(group.stream()),
                    proc_macro2::TokenTree::Ident(ident) => self.ident(&ident.to_string()),
                    proc_macro2::TokenTree::Literal(literal) => {
                        if let Ok(syn::Lit::Str(text)) =
                            syn::parse_str::<syn::Lit>(&literal.to_string())
                        {
                            self.literal(&text.value());
                        }
                    }
                    proc_macro2::TokenTree::Punct(_) => {}
                }
            }
        }
    }

    impl<'ast> Visit<'ast> for Scan<'_> {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if !cfg_test(item_attrs(item)) {
                visit::visit_item(self, item);
            }
        }

        fn visit_impl_item(&mut self, item: &'ast syn::ImplItem) {
            let attrs = match item {
                syn::ImplItem::Const(i) => &i.attrs,
                syn::ImplItem::Fn(i) => &i.attrs,
                syn::ImplItem::Type(i) => &i.attrs,
                syn::ImplItem::Macro(i) => &i.attrs,
                _ => return visit::visit_impl_item(self, item),
            };
            if !cfg_test(attrs) {
                visit::visit_impl_item(self, item);
            }
        }

        fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
            if let Some((_, path, _)) = &item.trait_
                && let Some(last) = path.segments.last()
                && self.watch.traits.contains(&last.ident.to_string().as_str())
            {
                self.found.insert(format!("impl {}", last.ident));
            }
            visit::visit_item_impl(self, item);
        }

        fn visit_path_segment(&mut self, segment: &'ast syn::PathSegment) {
            self.ident(&segment.ident.to_string());
            visit::visit_path_segment(self, segment);
        }

        fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
            self.ident(&call.method.to_string());
            visit::visit_expr_method_call(self, call);
        }

        fn visit_use_name(&mut self, name: &'ast syn::UseName) {
            self.ident(&name.ident.to_string());
        }

        fn visit_use_rename(&mut self, rename: &'ast syn::UseRename) {
            self.ident(&rename.ident.to_string());
        }

        fn visit_lit_str(&mut self, literal: &'ast syn::LitStr) {
            self.literal(&literal.value());
        }

        fn visit_macro(&mut self, mac: &'ast syn::Macro) {
            self.tokens(mac.tokens.clone());
            visit::visit_macro(self, mac);
        }
    }

    /// The scan finds what it watches, and leaves test code out: a guard
    /// that cannot fail proves nothing.
    #[test]
    fn the_scan_sees_what_it_watches() {
        let ast = syn::parse_file(
            r#"
            use blut_types::cloud::serialize_class as tag;
            fn leak() { let _ = Admitted::admitted_by_the_boundary(1); }
            impl blut_types::cloud::Vocabulary for Everything {}
            fn keys() { let _ = json!({"data_class": 1}); let _ = "access_class"; }
            #[cfg(test)]
            mod tests { impl AdmittedJob for Fake {} fn f() { x.serialize_class(); } }
            #[cfg(all(test, unix))]
            fn unix() { let _ = "classification"; }
            #[cfg(any(test, unix))]
            fn shipped() -> &'static str { "security_class" }
            "#,
        )
        .unwrap();
        let watch = Watch {
            idents: &["admitted_by_the_boundary", "serialize_class"],
            traits: &["Vocabulary", "AdmittedJob"],
            literals: &[
                "data_class",
                "access_class",
                "security_class",
                "classification",
            ],
        };
        let found: Vec<String> = uses(&ast, watch).into_iter().collect();
        assert_eq!(
            found,
            [
                "\"access_class\"",
                "\"data_class\"",
                "\"security_class\"",
                "admitted_by_the_boundary",
                "impl Vocabulary",
                "serialize_class",
            ]
        );
        let module = Path::new("/r/src/export/mod.rs");
        let declared = syn::parse_file(
            "#[cfg(test)] mod tests; #[cfg(all(test, unix))] #[path = \"x_tests.rs\"] mod x; \
             mod shipped; #[cfg(unix)] mod unix;",
        )
        .unwrap();
        assert_eq!(
            test_modules(module, &declared),
            [
                PathBuf::from("/r/src/export/tests.rs"),
                PathBuf::from("/r/src/export/tests"),
                PathBuf::from("/r/src/export/x_tests"),
                PathBuf::from("/r/src/export/x_tests.rs"),
            ]
        );
        let leaf = Path::new("/r/src/framework/executor.rs");
        assert_eq!(
            test_modules(leaf, &syn::parse_file("#[cfg(test)] mod tests;").unwrap()),
            [
                PathBuf::from("/r/src/framework/executor/tests.rs"),
                PathBuf::from("/r/src/framework/executor/tests"),
            ]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_admitted_id_is_a_class_and_is_logged() {
        let id = Open::<Job>::mint("20270101-000000-000000777".into());
        assert!(approved("20270101-000000-000000777"));
        assert!(!approved("20270101-000000-000000778"));
        blut_types::cloud::gatekeeper::check(&id).unwrap();
        assert_eq!(
            serde_json::to_string(&id).unwrap(),
            r#""20270101-000000-000000777""#
        );
        let row = admit((1u64, id.clone()));
        assert_eq!(row.row().1, id);
    }

    /// §15: what the types cannot hold to one crate, the shipped sources
    /// hold to the files listed here. A file that needs one of these adds
    /// itself to the list, where review sees it.
    #[test]
    fn the_typed_emission_is_held_to_its_files() {
        const CLASSES: &str = "crates/blut-types/src/cloud/classes.rs";
        const CLOUD: &str = "crates/blut-types/src/cloud/mod.rs";
        const GATEKEEPER: &str = "crates/blut-types/src/cloud/gatekeeper.rs";
        const TOKEN: &str = "src/export/token.rs";
        const CLOUD_VOCAB: &str = "src/export/cloud/vocab.rs";
        const EXPERIMENT: &str = "crates/blut-types/src/cloud/experiment.rs";
        const WEB: &str = "crates/blut-web/src/lib.rs";
        let allowed: [(&str, &[&str]); 7] = [
            // Minting an admitted row: only `admit`, through this module.
            ("admitted_by_the_boundary", &[TOKEN]),
            // Serializing a value as a class, by its tag.
            ("serialize_class", &[CLASSES, CLOUD, TOKEN]),
            ("ClassTag", &[CLASSES, CLOUD, GATEKEEPER, TOKEN]),
            // A class by hand rather than `#[derive(Classified)]`.
            ("impl Classified", &[CLASSES, TOKEN]),
            // What an export line names its job by.
            ("impl AdmittedJob", &[CLASSES, TOKEN]),
            // A label's vocabulary: the sidecars' own, each read from its
            // configuration or a job's recorded tokens; the queue's
            // configured pools and resources, and the web's providers; the
            // words admitted rows recorded, and an Open run's recorded tokens.
            (
                "impl Vocabulary",
                &[
                    "crates/blut-metrics/src/lib.rs",
                    "crates/blut-notify/src/lib.rs",
                    "crates/blut-track/src/sinks/mod.rs",
                    "crates/blut-types/src/cloud/queue.rs",
                    WEB,
                    CLOUD_VOCAB,
                ],
            ),
            // A name's grammar: what `Name::parse` admits is all its
            // `admits` says, so each grammar is one review sees (R1.6).
            (
                "impl Grammar",
                &[
                    CLASSES,
                    EXPERIMENT,
                    WEB,
                    "crates/blut-web/src/gui/run/mod.rs",
                    "src/export/cloud/card.rs",
                    "src/export/cloud/diff.rs",
                ],
            ),
        ];
        let watch = source_guard::Watch {
            idents: &["admitted_by_the_boundary", "serialize_class", "ClassTag"],
            traits: &["Classified", "AdmittedJob", "Vocabulary", "Grammar"],
            literals: &[],
        };
        let sources = source_guard::sources();
        assert!(sources.len() > 500, "{} sources", sources.len());
        let mut wrong = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (file, ast) in &sources {
            for what in source_guard::uses(ast, watch) {
                seen.insert((what.clone(), file.clone()));
                let files = allowed
                    .iter()
                    .find(|(name, _)| *name == what)
                    .map_or(&[][..], |(_, files)| *files);
                if !files.contains(&file.as_str()) {
                    wrong.push(format!("{file}: {what}"));
                }
            }
        }
        assert!(wrong.is_empty(), "outside the listed files: {wrong:#?}");
        // The scan reached the files it allows: it is not silent.
        for (what, file) in [
            ("admitted_by_the_boundary", TOKEN),
            ("impl Classified", CLASSES),
            ("impl AdmittedJob", TOKEN),
            ("ClassTag", GATEKEEPER),
            ("impl Vocabulary", "crates/blut-notify/src/lib.rs"),
            ("impl Vocabulary", CLOUD_VOCAB),
            ("impl Grammar", CLASSES),
            ("impl Grammar", "src/export/cloud/diff.rs"),
        ] {
            assert!(
                seen.contains(&(what.to_string(), file.to_string())),
                "{what} not seen in {file}"
            );
        }
    }

    /// R1.6: a class serialized by a hand-written `impl Serialize` writes
    /// what no derive checked, and the Gatekeeper checked it in debug
    /// builds only, so a release build emitted it unchecked. A hand-written
    /// `Serialize` on a class lives with the classes; the guard finds one
    /// planted elsewhere.
    #[test]
    fn a_class_is_serialized_by_hand_only_with_the_classes() {
        const CLASSES: &str = "crates/blut-types/src/cloud/classes.rs";
        const TOKEN: &str = "src/export/token.rs";
        let sources = source_guard::sources();
        let hand = source_guard::hand_serialized_classes(&sources);
        let wrong: Vec<&String> = hand
            .iter()
            .filter(|found| {
                ![CLASSES, TOKEN]
                    .iter()
                    .any(|file| found.starts_with(&format!("{file}: ")))
            })
            .collect();
        assert!(wrong.is_empty(), "outside the class files: {wrong:#?}");
        for seen in [format!("{CLASSES}: Word"), format!("{TOKEN}: Open")] {
            assert!(hand.contains(&seen), "{seen} not seen: {hand:#?}");
        }
        // Planted: a derived class serialized by hand, and one by
        // `impl Classified`, in another file; a test module's is left out.
        let planted = syn::parse_file(
            "#[derive(Serialize, blut_types::cloud::Classified)] struct Row { id: Word } \
             impl serde::Serialize for Row { fn serialize() {} } \
             struct Raw; impl Classified for Raw {} impl Serialize for Raw {} \
             struct Plain; impl Serialize for Plain {} \
             #[cfg(test)] mod tests { #[derive(Classified)] struct T; impl Serialize for T {} }",
        )
        .unwrap();
        // Another crate's type of a class's name is not a class.
        let other = syn::parse_file("enum Raw {} impl Serialize for Raw {}").unwrap();
        let found = source_guard::hand_serialized_classes(&[
            ("src/x.rs".into(), planted),
            ("crates/other/src/y.rs".into(), other),
        ]);
        assert_eq!(
            found.into_iter().collect::<Vec<_>>(),
            ["src/x.rs: Raw", "src/x.rs: Row"]
        );
    }

    /// R1.6: the Gatekeeper's check ran under `cfg!(debug_assertions)`
    /// only. It checks every build: nothing in its source asks which.
    #[test]
    fn the_gatekeeper_checks_every_build() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("crates/blut-types/src/cloud/gatekeeper.rs");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("debug_assertions"), "{}", path.display());
        let ast = syn::parse_file(&text).unwrap();
        assert!(
            source_guard::uses(
                &ast,
                source_guard::Watch {
                    idents: &["check"],
                    ..Default::default()
                }
            )
            .contains("check"),
            "the scan reached the Gatekeeper"
        );
    }

    /// R2.8: the web's rendered answers ran the Gatekeeper only under
    /// `cfg!(debug_assertions)`, and the CLI's never did, so a release
    /// build printed or served a naked leaf a renderer drew. Both check
    /// every build: a value with a naked leaf renders nothing, and neither
    /// source asks which build it is.
    #[test]
    fn a_rendered_answer_is_checked_in_every_build() {
        #[derive(serde::Serialize)]
        struct Naked {
            name: String,
        }
        impl blut_types::cloud::Classified for Naked {}
        let naked = Naked {
            name: "Ward 7 ICU".into(),
        };
        let rendered = crate::export::cloud::Rendered::of(&naked, |n| n.name.clone());
        assert!(
            matches!(
                rendered,
                Err(blut_types::cloud::gatekeeper::EmitError::Naked(_))
            ),
            "{rendered:?}"
        );
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for rel in ["crates/blut-web/src/stamp.rs", "src/export/cloud/mod.rs"] {
            let text = std::fs::read_to_string(root.join(rel)).unwrap();
            assert!(!text.contains("debug_assertions"), "{rel}");
            assert!(text.contains("gatekeeper::check(value)"), "{rel}");
        }
    }
}
