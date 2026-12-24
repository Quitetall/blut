// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What leaves the box, typed (docs/EXPORT_BOUNDARY.md §7).
//!
//! Every value an export or a sidecar sends off the box is a class
//! ([`Word`], [`Template`], [`Label`], [`Name`], [`Measure`], [`Agg`],
//! [`Digest`], an admitted id), or a structure `#[derive(Classified)]` built
//! of classes. A [`Word`] or a [`Template`] is a literal of the code
//! ([`word!`](crate::word), [`template!`](crate::template)).
//! The [`gatekeeper`] checks values at run time in tests and debug builds;
//! the derive checks types at compile time. [`ExportLine`] is the typed
//! status line the web and the sidecars share.

mod classes;
pub mod experiment;
mod export_line;
pub mod gatekeeper;
pub mod queue;

pub use blut_export_derive::Classified;
pub use classes::{
    Admitted, AdmittedJob, Agg, Classified, Digest, Fingerprinted, Grammar, Ident, Label, Literal,
    Measure, Name, Number, Template, Vocabulary, Word, id_shaped,
};
#[doc(hidden)]
pub use classes::{ClassTag, serialize_class};
pub use export_line::{ExportLine, KINDS};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde::Serialize;

    use super::gatekeeper::{EmitError, check, to_string};
    use super::*;

    /// A value with a naked leaf is refused wherever the leaf is, a map key
    /// included; the path names where, never the value.
    #[test]
    fn gatekeeper_rejects_a_naked_leaf() {
        #[derive(Serialize)]
        struct Row {
            job: Word,
            note: String,
        }
        #[derive(Serialize)]
        enum Shape {
            Point { x: f64 },
        }
        let row = Row {
            job: crate::word!("x"),
            note: "patient Alice".into(),
        };
        let naked = check(&row).unwrap_err();
        assert_eq!((naked.path.as_str(), naked.what), ("/note", "string"));
        assert!(!naked.to_string().contains("Alice"), "{naked}");
        for (value, path, what) in [
            (serde_json::to_value(7u32).unwrap(), "", "number"),
            (serde_json::json!([[true]]), "/0/0", "bool"),
            (serde_json::json!({"a": 1}), "/<key>", "string"),
        ] {
            let naked = check(&value).unwrap_err();
            assert_eq!((naked.path.as_str(), naked.what), (path, what), "{value}");
        }
        assert_eq!(
            check(&Shape::Point { x: 1.0 }).unwrap_err().path,
            "/Point/x"
        );
        assert_eq!(check(&vec![Some(3i8)]).unwrap_err().path, "/0");
        let keyed: BTreeMap<String, Word> = [("Ward 7".to_string(), crate::word!("x"))].into();
        assert_eq!(check(&keyed).unwrap_err().path, "/<key>");
        assert_eq!(check(&b"bytes"[..]).unwrap_err().what, "number");
        // A naked value inside an ordinary newtype struct is still naked.
        #[derive(Serialize)]
        struct Wrapper(String);
        assert!(check(&Wrapper("x".into())).is_err());
        // The emitters refuse it in a debug build.
        #[derive(Serialize)]
        struct Leak(u64);
        impl Classified for Leak {}
        if cfg!(debug_assertions) {
            assert!(matches!(to_string(&Leak(1)), Err(EmitError::Naked(_))));
        }
    }

    /// Every class passes, alone and inside structure, as a map key too.
    #[test]
    fn gatekeeper_accepts_every_class() {
        struct Stages;
        impl Vocabulary for Stages {
            fn contains(&self, word: &str) -> bool {
                word == "train"
            }
        }
        #[derive(Serialize, Classified)]
        enum Hold {
            Earlier,
            Rank { at: Agg<u64> },
        }
        #[derive(Serialize, Classified)]
        struct All {
            word: Word,
            template: Template,
            label: Label<Stages>,
            name: Name<Ident>,
            measure: Measure<f64>,
            flag: Measure<bool>,
            agg: Agg<u64>,
            digest: Digest,
            sidecar: crate::trust::SidecarJob,
            line: ExportLine<crate::trust::SidecarJob, Stages>,
            nested: Vec<Option<BTreeMap<Word, Vec<Measure<u32>>>>>,
            holds: Vec<Hold>,
            none: Option<Word>,
            unit: (),
        }
        let rows = [Admitted::admitted_by_the_boundary((2.5f64, true, 7u32))];
        let all = All {
            word: crate::word!("held"),
            template: Template::WITHHELD,
            label: Label::lookup(&Stages, "train").unwrap(),
            name: Name::parse("eval/loss").unwrap(),
            measure: rows[0].measure(|r| r.0),
            flag: rows[0].measure(|r| r.1),
            agg: Agg::count(&rows, |r| r.1),
            digest: Digest::of(&crate::word!("x")).unwrap(),
            sidecar: crate::trust::SidecarJob::for_tests("20270101-000000-000000001"),
            line: ExportLine::of(
                crate::trust::SidecarJob::for_tests("20270101-000000-000000002"),
                &serde_json::json!({"kind": "stage_step", "stage_name": "train",
                                    "update": {"step": 1, "loss": 0.25}}),
                &Stages,
            )
            .unwrap(),
            nested: vec![
                None,
                Some([(crate::word!("k"), vec![rows[0].measure(|r| r.2)])].into()),
            ],
            holds: vec![
                Hold::Earlier,
                Hold::Rank {
                    at: Agg::count(&rows, |_| true),
                },
            ],
            none: None,
            unit: (),
        };
        check(&all).unwrap();
        let json = to_string(&all).unwrap();
        assert!(
            json.contains(r#""sidecar":"20270101-000000-000000001""#),
            "{json}"
        );
        assert!(
            json.contains(r#""holds":["Earlier",{"Rank":{"at":1}}]"#),
            "{json}"
        );
    }
}
