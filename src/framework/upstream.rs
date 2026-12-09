// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `any_upstream` fan-in (general runner, #137; docs/GENERAL_RUNNER.md).
//!
//! A stage whose `Input` is [`Upstream`] accepts any predecessor set: none,
//! one or many, of any kinds. Plan compilation skips its kind checks, and the
//! executor hands it every predecessor's output, in edge order, as one
//! [`Upstream`] value. Command nodes use it to depend on other nodes without
//! consuming a typed artifact.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::framework::artifact::{Artifact, ContentHash};
use crate::framework::error::PlanError;
use crate::framework::plan::NodeId;
use crate::framework::stage::{ErasedArtifact, ErasedDecodeError, ErasedEncodeError};

/// The input kind of a stage that accepts any predecessor set.
pub const ANY_UPSTREAM_KIND: &str = "any_upstream";

/// The outputs of a node's predecessors, in edge order. A root node gets no
/// members (the unit graph input is not a member).
#[non_exhaustive]
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Upstream {
    /// Each predecessor's erased output, in edge order.
    pub members: Vec<ErasedArtifact>,
}

impl Upstream {
    /// An `Upstream` with these members.
    pub fn new(members: Vec<ErasedArtifact>) -> Self {
        Self { members }
    }
}

impl Artifact for Upstream {
    const KIND: &'static str = ANY_UPSTREAM_KIND;
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> ContentHash {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(ANY_UPSTREAM_KIND.as_bytes());
        h.update((self.members.len() as u64).to_le_bytes());
        for member in &self.members {
            h.update((member.kind.len() as u64).to_le_bytes());
            h.update(member.kind.as_bytes());
            h.update(member.schema.to_le_bytes());
            h.update((member.payload.len() as u64).to_le_bytes());
            h.update(&member.payload);
        }
        ContentHash(h.finalize().into())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }

    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }

    /// The same length-prefixed `bincode(Vec<ErasedArtifact>)` envelope the
    /// executor builds for a `tuple<N>` merge input.
    fn encode_erased(&self) -> Result<ErasedArtifact, ErasedEncodeError> {
        Ok(ErasedArtifact {
            kind: Self::KIND.to_string(),
            schema: Self::SCHEMA,
            payload: bincode::serialize(&self.members).map_err(ErasedEncodeError::Serialize)?,
        })
    }

    fn decode_erased(e: ErasedArtifact) -> Result<Self, ErasedDecodeError> {
        if e.kind != Self::KIND {
            return Err(ErasedDecodeError::Kind {
                expected: Self::KIND,
                got: e.kind,
            });
        }
        if e.schema != Self::SCHEMA {
            return Err(ErasedDecodeError::Schema {
                expected: Self::SCHEMA,
                got: e.schema,
            });
        }
        let members = bincode::deserialize(&e.payload).map_err(ErasedDecodeError::Deserialize)?;
        Ok(Self { members })
    }
}

/// Build an any_upstream node's input: its predecessors' outputs in edge
/// order. A root's unit seed is not a member; a map-template root's element
/// seed is its single member.
pub(crate) fn gather_any_upstream(
    node_id: NodeId,
    preds: &[NodeId],
    outputs: &HashMap<NodeId, ErasedArtifact>,
) -> Result<ErasedArtifact, PlanError> {
    let mut members: Vec<&ErasedArtifact> = Vec::with_capacity(preds.len());
    if preds.is_empty()
        && let Some(seed) = outputs.get(&node_id)
        && seed.kind != <() as Artifact>::KIND
    {
        members.push(seed);
    }
    for &pid in preds {
        let art = outputs.get(&pid).ok_or_else(|| {
            PlanError::Other(format!(
                "node {node_id} predecessor {pid} produced no output"
            ))
        })?;
        members.push(art);
    }
    let payload = bincode::serialize(&members).map_err(|e| {
        PlanError::Other(format!(
            "encode {ANY_UPSTREAM_KIND} input of node {node_id}: {e}"
        ))
    })?;
    Ok(ErasedArtifact {
        kind: ANY_UPSTREAM_KIND.to_string(),
        schema: <Upstream as Artifact>::SCHEMA,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::error::{PlanError, StageError};
    use crate::framework::plan::CompiledPlan;
    use crate::framework::resource::Resource;
    use crate::framework::stage::{Stage, StageContext, StageDyn};
    use std::sync::Arc;

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Tag(u32);

    impl Artifact for Tag {
        const KIND: &'static str = "upstream-test.tag";
        const SCHEMA: u32 = 1;
        const INLINE: bool = true;
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&self.0.to_le_bytes())
        }
        fn primary_path(&self) -> &Path {
            Path::new("")
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    struct NoArgs {}

    struct Source;
    #[async_trait::async_trait]
    impl Stage for Source {
        const NAME: &'static str = "upstream_test_source";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        type Input = ();
        type Output = Tag;
        type Args = NoArgs;
        async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
            Ok(Tag(0))
        }
    }

    struct Fan;
    #[async_trait::async_trait]
    impl Stage for Fan {
        const NAME: &'static str = "upstream_test_fan";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        type Input = Upstream;
        type Output = Tag;
        type Args = NoArgs;
        async fn run(&self, _: &StageContext, up: Upstream, _: &NoArgs) -> Result<Tag, StageError> {
            Ok(Tag(up.members.len() as u32))
        }
    }

    struct NeedsTag;
    #[async_trait::async_trait]
    impl Stage for NeedsTag {
        const NAME: &'static str = "upstream_test_needs_unit";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        type Input = ();
        type Output = Tag;
        type Args = NoArgs;
        async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
            Ok(Tag(9))
        }
    }

    fn erased(n: u32) -> ErasedArtifact {
        ErasedArtifact::from_typed(&Tag(n)).unwrap()
    }

    #[test]
    fn members_follow_edge_order_and_skip_the_unit_seed() {
        let mut outputs = HashMap::new();
        outputs.insert(0, ErasedArtifact::from_typed(&()).unwrap());
        outputs.insert(1, erased(1));
        outputs.insert(2, erased(2));
        outputs.insert(3, erased(3));
        for (preds, want) in [
            (vec![], vec![]),
            (vec![2], vec![2]),
            (vec![3, 1, 2], vec![3, 1, 2]),
        ] {
            let input = gather_any_upstream(0, &preds, &outputs).unwrap();
            let up = Upstream::decode_erased(input).unwrap();
            let got: Vec<u32> = up
                .members
                .into_iter()
                .map(|m| Tag::decode_erased(m).unwrap().0)
                .collect();
            assert_eq!(got, want, "preds {preds:?}");
        }
    }

    #[test]
    fn a_template_root_keeps_its_element_seed() {
        let mut outputs = HashMap::new();
        outputs.insert(5, erased(42));
        let up = Upstream::decode_erased(gather_any_upstream(5, &[], &outputs).unwrap()).unwrap();
        assert_eq!(up.members.len(), 1);
    }

    #[test]
    fn a_missing_predecessor_output_is_an_error() {
        let err = gather_any_upstream(4, &[7], &HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("predecessor 7"), "{err}");
    }

    fn stage<S: Stage>(s: S) -> (Arc<dyn StageDyn>, serde_json::Value) {
        (Arc::new(s), serde_json::json!({}))
    }

    #[test]
    fn any_upstream_accepts_zero_one_and_three_predecessors() {
        // Zero: a root.
        CompiledPlan::from_erased_graph("zero", serde_json::Value::Null, vec![stage(Fan)], vec![])
            .unwrap();
        // One.
        CompiledPlan::from_erased_graph(
            "one",
            serde_json::Value::Null,
            vec![stage(Source), stage(Fan)],
            vec![(0, 1)],
        )
        .unwrap();
        // Three, of mixed kinds (a Fan output feeds another Fan).
        CompiledPlan::from_erased_graph(
            "three",
            serde_json::Value::Null,
            vec![stage(Source), stage(Fan), stage(Source), stage(Fan)],
            vec![(0, 3), (1, 3), (2, 3)],
        )
        .unwrap();
        // The linear chain path too.
        CompiledPlan::from_erased_chain(
            "chain",
            serde_json::Value::Null,
            vec![stage(Fan), stage(Fan)],
        )
        .unwrap();
    }

    #[test]
    fn ordinary_stages_keep_their_kind_checks() {
        let err = CompiledPlan::from_erased_graph(
            "break",
            serde_json::Value::Null,
            vec![stage(Source), stage(NeedsTag)],
            vec![(0, 1)],
        )
        .err()
        .expect("a kind break is refused");
        assert!(matches!(err, PlanError::KindBreak { .. }), "{err}");
    }
}
