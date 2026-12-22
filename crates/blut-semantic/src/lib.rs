// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fail-closed bridge from an authorized semantic physical plan into BLUT's
//! durable DAG executor.
//!
//! [`adapt_durable_plan`] turns an [`AuthorizedPlan`] into an ordinary BLUT
//! [`CompiledPlan`], checking every step's semantics against the stage that
//! implements it through the one mapping in [`projection`].
//! [`compile_durable_plan`] adds the graph-core compile in front and a seed
//! behind, which is what a cookbook recipe calls: its `compile_fn` returns the
//! durable plan, and `blut recipe run` runs it through the executor like any
//! other recipe.

pub mod projection;

use std::collections::BTreeSet;
use std::sync::Arc;

use blut_graph_core::{
    AuthorizedPlan, Effect, ExecutionRealm, Graph, ImplementationId, KernelRegistry, StepId,
};

use blut::framework::plan::CompiledPlan;
use blut::framework::stage::StageDyn;
use blut_types::semantics::StageSemantics;

#[derive(Debug, thiserror::Error)]
pub enum DurablePlanError {
    #[error("semantic plan targets {0:?}, not the BLUT durable realm")]
    WrongRealm(ExecutionRealm),
    #[error("semantic graph does not compile for the BLUT durable realm: {0}")]
    Compile(blut_graph_core::CompileError),
    #[error("durable resolver rejected physical step {step:?}: {message}")]
    Resolve { step: StepId, message: String },
    #[error(
        "step {step:?} projects to {determinism:?}, but its BLUT stage declares \
         DETERMINISTIC = {deterministic}"
    )]
    Determinism {
        step: StepId,
        determinism: blut_types::semantics::Determinism,
        deterministic: bool,
    },
    #[error("step {step:?} projects to {semantic:?}, but its BLUT stage declares {declared:?}")]
    Semantics {
        step: StepId,
        semantic: StageSemantics,
        declared: StageSemantics,
    },
    #[error(
        "step {step:?} retry contract differs: semantic={semantic_attempts}, BLUT={blut_attempts}"
    )]
    Retry {
        step: StepId,
        semantic_attempts: u32,
        blut_attempts: u32,
    },
    #[error("step {step:?} declares {required} bytes but BLUT reserves only {reserved} bytes")]
    Memory {
        step: StepId,
        required: u64,
        reserved: u64,
    },
    #[error("multiple physical buffers connect the same BLUT stages {from:?}->{to:?}")]
    AmbiguousPorts { from: StepId, to: StepId },
    #[error("BLUT's artifact seam cannot represent {outputs} distinct outputs from step {step:?}")]
    MultipleOutputs { step: StepId, outputs: usize },
    #[error("BLUT's tuple seam cannot represent an absent optional input at step {step:?}")]
    AbsentInput { step: StepId },
    #[error("BLUT's artifact seam cannot bind invocation input {input} at step {step:?}")]
    InvocationInput { step: StepId, input: u32 },
    #[error("BLUT adapter cannot preserve {effect:?} effects for step {step:?}")]
    UnsupportedEffect { step: StepId, effect: Effect },
    #[error("BLUT's legacy stage seam cannot provide {scope:?} state for step {step:?}")]
    UnsupportedState {
        step: StepId,
        scope: blut_graph_core::StateScope,
    },
    #[error("durable implementation identity differs for step {step:?}")]
    Implementation { step: StepId },
    #[error("durable checkpoint contract differs for step {step:?}")]
    Checkpoint { step: StepId },
    #[error("BLUT's tuple seam cannot bind feedback state {feedback:?} at step {step:?}")]
    FeedbackInput {
        step: StepId,
        feedback: blut_graph_core::FeedbackId,
    },
    #[error("durable policy recheck differs for step {step:?}")]
    Policy { step: StepId },
    #[error(transparent)]
    Plan(#[from] blut::framework::error::PlanError),
}

/// A semantic recipe's compile failure, as the catalog reports it.
impl From<DurablePlanError> for blut::framework::RecipeError {
    fn from(error: DurablePlanError) -> Self {
        Self::CompileFailed(error.to_string())
    }
}

pub struct ResolvedDurableStep {
    pub stage: Arc<dyn StageDyn>,
    pub args: serde_json::Value,
    pub contract: DurableStepContract,
}

/// Trusted binding asserted by the application registry at adaptation time.
/// BLUT's legacy `StageDyn` cannot express these semantic contracts itself, so
/// missing or mismatched declarations fail closed instead of being inferred.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurableStepContract {
    pub implementation_id: ImplementationId,
    pub effect: Effect,
    pub state: blut_graph_core::StateContract,
    pub rechecked_policy: Vec<String>,
}

/// Trusted application registry that binds each already-authorized physical
/// implementation to a compiled-in BLUT stage.
pub trait DurableStepResolver {
    fn resolve(&self, step: &blut_graph_core::CompiledNode) -> Result<ResolvedDurableStep, String>;
}

/// Keeps semantic identity and physical-step lineage beside the ordinary BLUT
/// plan. Callers execute `durable_plan()` through the existing durable
/// executor and retain this wrapper for audit/receipt correlation.
pub struct DurableAdaptedPlan {
    semantic: AuthorizedPlan,
    durable: CompiledPlan,
}

impl DurableAdaptedPlan {
    #[allow(
        dead_code,
        reason = "audit/receipt correlation API: the only way back to the semantic plan once wrapped"
    )]
    pub fn semantic_plan(&self) -> &AuthorizedPlan {
        &self.semantic
    }

    pub fn durable_plan(&self) -> &CompiledPlan {
        &self.durable
    }

    /// Bind the run to `seed`: every step whose semantics project to
    /// [`Seeded`](blut_types::semantics::Determinism::Seeded) runs with it
    /// and is cached under it ([`CompiledPlan::with_seed`]).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.durable = self.durable.with_seed(seed);
        self
    }

    #[allow(
        dead_code,
        reason = "audit/receipt correlation API: the only way back to the semantic plan once wrapped"
    )]
    pub fn into_parts(self) -> (AuthorizedPlan, CompiledPlan) {
        (self.semantic, self.durable)
    }
}

pub fn adapt_durable_plan(
    name: impl Into<String>,
    recipe_args: serde_json::Value,
    semantic: AuthorizedPlan,
    resolver: &dyn DurableStepResolver,
) -> Result<DurableAdaptedPlan, DurablePlanError> {
    if semantic.realm != ExecutionRealm::BlutDurable {
        return Err(DurablePlanError::WrongRealm(semantic.realm));
    }
    let mut nodes = Vec::with_capacity(semantic.nodes.len());
    for step in &semantic.nodes {
        if step.output_bindings.len() > 1 {
            return Err(DurablePlanError::MultipleOutputs {
                step: step.id,
                outputs: step.output_bindings.len(),
            });
        }
        if step
            .input_bindings
            .contains(&blut_graph_core::InputBinding::Absent)
        {
            return Err(DurablePlanError::AbsentInput { step: step.id });
        }
        if let Some(input) = step
            .input_bindings
            .iter()
            .find_map(|binding| match binding {
                blut_graph_core::InputBinding::Invocation(input) => Some(*input),
                _ => None,
            })
        {
            return Err(DurablePlanError::InvocationInput {
                step: step.id,
                input,
            });
        }
        if let Some(feedback) = step
            .input_bindings
            .iter()
            .find_map(|binding| match binding {
                blut_graph_core::InputBinding::Feedback(feedback) => Some(*feedback),
                _ => None,
            })
        {
            return Err(DurablePlanError::FeedbackInput {
                step: step.id,
                feedback,
            });
        }
        let projected = projection::project(step.determinism, step.effect, step.partiality)
            .map_err(|effect| DurablePlanError::UnsupportedEffect {
                step: step.id,
                effect,
            })?;
        if step.state.scope != blut_graph_core::StateScope::Stateless {
            return Err(DurablePlanError::UnsupportedState {
                step: step.id,
                scope: step.state.scope,
            });
        }
        let resolved = resolver
            .resolve(step)
            .map_err(|message| DurablePlanError::Resolve {
                step: step.id,
                message,
            })?;
        if resolved.contract.implementation_id != step.implementation_id
            || resolved.contract.effect != step.effect
        {
            return Err(DurablePlanError::Implementation { step: step.id });
        }
        if resolved.contract.state != step.state {
            return Err(DurablePlanError::Checkpoint { step: step.id });
        }
        let mut expected_policy = semantic.propagated_policy.clone();
        expected_policy.sort_unstable();
        expected_policy.dedup();
        let mut rechecked_policy = resolved.contract.rechecked_policy.clone();
        rechecked_policy.sort_unstable();
        rechecked_policy.dedup();
        if rechecked_policy != expected_policy {
            return Err(DurablePlanError::Policy { step: step.id });
        }
        // The executor keys a node's downstream on `DETERMINISTIC`, not on its
        // semantics: a nondeterministic node passes on a fingerprint that holds
        // no seed. A stage whose `DETERMINISTIC` disagrees with the projection
        // (a seeded stage declared `DETERMINISTIC = false`) would let one
        // seed's downstream entries serve another seed. Only debug builds
        // assert the two agree, so check before reading the semantics.
        if resolved.stage.deterministic() != projected.determinism.is_reproducible() {
            return Err(DurablePlanError::Determinism {
                step: step.id,
                determinism: projected.determinism,
                deterministic: resolved.stage.deterministic(),
            });
        }
        // The stage must declare exactly what the step projects to: the
        // optimizer, durable resume and the cache act on the stage's own
        // declaration, so any difference would be silently dropped.
        let declared = resolved.stage.semantics_erased(&resolved.args);
        if declared != projected {
            return Err(DurablePlanError::Semantics {
                step: step.id,
                semantic: projected,
                declared,
            });
        }
        let semantic_attempts = u32::from(step.retry_limit) + 1;
        let blut_attempts = resolved.stage.retry().max_attempts;
        if semantic_attempts != blut_attempts {
            return Err(DurablePlanError::Retry {
                step: step.id,
                semantic_attempts,
                blut_attempts,
            });
        }
        let required = step
            .resources
            .peak_bytes
            .saturating_add(step.resources.scratch_bytes);
        let reserved = u64::from(resolved.stage.memory_gib_for(&resolved.args))
            .saturating_mul(blut::broker::footprint::GIB);
        if reserved < required {
            return Err(DurablePlanError::Memory {
                step: step.id,
                required,
                reserved,
            });
        }
        nodes.push((resolved.stage, resolved.args));
    }

    let mut seen = BTreeSet::new();
    let mut edges = Vec::new();
    for consumer in &semantic.nodes {
        for binding in &consumer.input_bindings {
            let blut_graph_core::InputBinding::Buffer(buffer) = binding else {
                continue;
            };
            let producer = semantic.buffers[buffer.0 as usize].producer;
            if !seen.insert((producer, consumer.id)) {
                return Err(DurablePlanError::AmbiguousPorts {
                    from: producer,
                    to: consumer.id,
                });
            }
            // Edge order follows physical-step order, then each step's compiled
            // input-binding order. BLUT preserves that sequence when assembling
            // tuple<N> merge inputs.
            edges.push((producer.0, consumer.id.0));
        }
    }
    let recipe_args = serde_json::json!({
        "user": recipe_args,
        "semantic_graph": {
            "graph_id": hex(&semantic.graph_id.0),
            "plan_id": hex(&semantic.plan_id.0),
            "realm": "blut-durable",
            "steps": semantic.nodes.iter().map(|step| serde_json::json!({
                "step": step.id.0,
                "semantic_nodes": step.semantic_nodes.iter().map(|node| node.0).collect::<Vec<_>>(),
                "semantic_configs": step.semantic_configs,
                "implementation_id": hex(&step.implementation_id.0),
                "ordered_inputs": step.input_ports.iter().zip(&step.input_bindings).map(|(port, binding)| serde_json::json!({
                    "port": port,
                    "binding": match binding {
                        blut_graph_core::InputBinding::Buffer(buffer) => format!("buffer:{}", buffer.0),
                        blut_graph_core::InputBinding::Invocation(input) => format!("invocation:{input}"),
                        blut_graph_core::InputBinding::Feedback(feedback) => format!("feedback:{}", feedback.0),
                        blut_graph_core::InputBinding::Absent => "absent".to_string(),
                    },
                })).collect::<Vec<_>>(),
                "ordered_outputs": step.output_ports.iter().zip(&step.output_bindings).map(|(port, binding)| serde_json::json!({
                    "port": port,
                    "binding": match binding {
                        blut_graph_core::OutputBinding::Buffer(buffer) => format!("buffer:{}", buffer.0),
                        blut_graph_core::OutputBinding::Terminal => "terminal".to_string(),
                    },
                })).collect::<Vec<_>>(),
                "input_contracts": step.input_contracts,
                "output_contracts": step.output_contracts,
                "state": step.state,
                "subgraph_path": step.subgraph_path,
            })).collect::<Vec<_>>(),
            "persistent_state_bytes": semantic.persistent_state_bytes,
            "session": semantic.session,
        }
    });
    let durable = CompiledPlan::from_erased_graph(name, recipe_args, nodes, edges)?;
    Ok(DurableAdaptedPlan { semantic, durable })
}

/// Compile `graph` for the BLUT durable realm against the trusted `registry`,
/// adapt it through `resolver` ([`adapt_durable_plan`]), and bind `seed` when
/// one is given ([`DurableAdaptedPlan::with_seed`]). A cookbook recipe's
/// `compile_fn` calls this and returns
/// [`durable_plan`](DurableAdaptedPlan::durable_plan)'s plan.
pub fn compile_durable_plan(
    name: impl Into<String>,
    recipe_args: serde_json::Value,
    graph: &Graph,
    registry: &KernelRegistry,
    resolver: &dyn DurableStepResolver,
    seed: Option<u64>,
) -> Result<DurableAdaptedPlan, DurablePlanError> {
    let semantic = blut_graph_core::Compiler::new(registry, ExecutionRealm::BlutDurable)
        .compile(graph)
        .map_err(DurablePlanError::Compile)?;
    let adapted = adapt_durable_plan(name, recipe_args, semantic, resolver)?;
    Ok(match seed {
        Some(seed) => adapted.with_seed(seed),
        None => adapted,
    })
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut output, "{byte:02x}").expect("String writes cannot fail");
    }
    output
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use blut_graph_core::{
        Capability, Compiler, Determinism, Edge, Effect, FidelityContract, Graph, ImplementationId,
        KernelDescriptor, KernelId, KernelRegistry, Layout, NodeDescriptor, NodeId, NodeInstance,
        NodeTypeRef, PolicyContract, PortDescriptor, PortRef, ProofContract, ResourceEnvelope,
        Target,
    };

    use super::*;
    use blut::framework::{Resource, Stage, StageContext, StageError};

    struct UnitStage;

    #[async_trait::async_trait]
    impl Stage for UnitStage {
        const NAME: &'static str = "semantic_unit";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const MEMORY_GIB: u32 = 1;
        type Input = ();
        type Output = ();
        type Args = ();

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: Self::Input,
            _args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            Ok(())
        }
    }

    struct Resolver;

    impl DurableStepResolver for Resolver {
        fn resolve(
            &self,
            _step: &blut_graph_core::CompiledNode,
        ) -> Result<ResolvedDurableStep, String> {
            Ok(ResolvedDurableStep {
                stage: Arc::new(UnitStage),
                args: serde_json::json!(null),
                contract: DurableStepContract {
                    implementation_id: _step.implementation_id,
                    effect: _step.effect,
                    state: _step.state.clone(),
                    rechecked_policy: vec![],
                },
            })
        }
    }

    struct WrongPolicyResolver;

    impl DurableStepResolver for WrongPolicyResolver {
        fn resolve(
            &self,
            step: &blut_graph_core::CompiledNode,
        ) -> Result<ResolvedDurableStep, String> {
            Ok(ResolvedDurableStep {
                stage: Arc::new(UnitStage),
                args: serde_json::json!(null),
                contract: DurableStepContract {
                    implementation_id: step.implementation_id,
                    effect: step.effect,
                    state: step.state.clone(),
                    rechecked_policy: vec!["untrusted-extra-policy".into()],
                },
            })
        }
    }

    struct WrongStateResolver;

    impl DurableStepResolver for WrongStateResolver {
        fn resolve(
            &self,
            step: &blut_graph_core::CompiledNode,
        ) -> Result<ResolvedDurableStep, String> {
            Ok(ResolvedDurableStep {
                stage: Arc::new(UnitStage),
                args: serde_json::json!(null),
                contract: DurableStepContract {
                    implementation_id: step.implementation_id,
                    effect: step.effect,
                    state: blut_graph_core::StateContract {
                        scope: blut_graph_core::StateScope::Session,
                        max_bytes: 1,
                        checkpoint: blut_graph_core::CheckpointContract {
                            mode: blut_graph_core::CheckpointMode::Disabled,
                            max_snapshot_bytes: 0,
                            max_interval_invocations: 0,
                        },
                    },
                    rechecked_policy: vec![],
                },
            })
        }
    }

    /// The semantic contract every node of a test plan declares.
    #[derive(Clone, Copy)]
    struct Contract {
        determinism: Determinism,
        effect: Effect,
        partiality: blut_graph_core::Partiality,
    }

    const PURE: Contract = Contract {
        determinism: Determinism::BitExact,
        effect: Effect::Pure,
        partiality: blut_graph_core::Partiality::Atomic,
    };

    /// A stage that declares whatever semantics it is built with (always a
    /// reproducible determinism, so `DETERMINISTIC = true` stays truthful).
    struct Declared(StageSemantics);

    #[async_trait::async_trait]
    impl Stage for Declared {
        const NAME: &'static str = "semantic_declared";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const MEMORY_GIB: u32 = 1;
        type Input = ();
        type Output = ();
        type Args = ();

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: Self::Input,
            _args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            Ok(())
        }

        fn semantics(&self, _args: &()) -> StageSemantics {
            self.0
        }
    }

    /// Binds every step to a [`Declared`] stage that declares `self.0`.
    struct DeclaringResolver(StageSemantics);

    impl DurableStepResolver for DeclaringResolver {
        fn resolve(
            &self,
            step: &blut_graph_core::CompiledNode,
        ) -> Result<ResolvedDurableStep, String> {
            Ok(ResolvedDurableStep {
                stage: Arc::new(Declared(self.0)),
                args: serde_json::json!(null),
                contract: DurableStepContract {
                    implementation_id: step.implementation_id,
                    effect: step.effect,
                    state: step.state.clone(),
                    rechecked_policy: vec![],
                },
            })
        }
    }

    fn descriptor_with(name: &str, input: bool, contract: Contract) -> NodeDescriptor {
        let port = PortDescriptor {
            name: if input { "in" } else { "out" }.into(),
            semantic_type: "abir.block".into(),
            optional: false,
            layouts: vec![Layout::Canonical],
            max_bytes: 64,
            ..PortDescriptor::opaque(if input { "in" } else { "out" }, "abir.block", 64)
        };
        NodeDescriptor {
            type_name: name.into(),
            version: 1,
            inputs: if input { vec![port] } else { vec![] },
            outputs: vec![PortDescriptor {
                name: "out".into(),
                semantic_type: "abir.block".into(),
                optional: false,
                layouts: vec![Layout::Canonical],
                max_bytes: 64,
                ..PortDescriptor::opaque("out", "abir.block", 64)
            }],
            capabilities: vec![Capability("abir".into())],
            targets: vec![Target::BlutDurable, Target::Host],
            resources: ResourceEnvelope::bounded(0, 0, 1),
            determinism: contract.determinism,
            config: blut_graph_core::ConfigSchema::default(),
            state: blut_graph_core::StateContract::stateless(),
            subgraph: None,
            proof: ProofContract {
                requires: vec![],
                provides: vec![],
                invalidates: vec![],
            },
            policy: PolicyContract {
                requires: vec![],
                adds: vec![],
            },
            fidelity: FidelityContract {
                minimum_input: 0,
                maximum_loss: 0,
            },
            partiality: contract.partiality,
            // Explicit gaps must name the failure domains they report.
            failure: blut_graph_core::FailureContract {
                domains: if contract.partiality == blut_graph_core::Partiality::ExplicitGaps {
                    vec!["test.gap".into()]
                } else {
                    vec![]
                },
            },
            effect: contract.effect,
            retry_limit: 0,
        }
    }

    fn plan_with_feedback(realm: ExecutionRealm, feedback: bool) -> AuthorizedPlan {
        plan_with(realm, feedback, PURE)
    }

    fn plan_with(realm: ExecutionRealm, feedback: bool, contract: Contract) -> AuthorizedPlan {
        let mut registry = KernelRegistry::default();
        for (index, name) in ["source", "sink"].into_iter().enumerate() {
            let mut descriptor = descriptor_with(name, index != 0, contract);
            if feedback && index == 0 {
                let mut history = PortDescriptor::opaque("history", "abir.block", 64);
                history.optional = true;
                descriptor.inputs.push(history);
            }
            registry.register_descriptor(descriptor).unwrap();
            let target = realm.target();
            registry
                .register_kernel(KernelDescriptor {
                    id: KernelId(index as u32),
                    implements: vec![NodeTypeRef {
                        type_name: name.into(),
                        version: 1,
                    }],
                    implementation_id: ImplementationId([index as u8 + 1; 32]),
                    conversion: None,
                    target,
                    input_layouts: vec![Layout::Canonical],
                    output_layouts: vec![Layout::Canonical],
                    resources: ResourceEnvelope::bounded(0, 0, 1),
                    determinism: contract.determinism,
                    lowering: "durable-test".into(),
                })
                .unwrap();
        }
        Compiler::new(&registry, realm)
            .compile(&Graph {
                version: 3,
                nodes: vec![
                    NodeInstance {
                        id: NodeId(0),
                        descriptor: "source".into(),
                        descriptor_version: 1,
                        config: BTreeMap::new(),
                    },
                    NodeInstance {
                        id: NodeId(1),
                        descriptor: "sink".into(),
                        descriptor_version: 1,
                        config: BTreeMap::new(),
                    },
                ],
                edges: vec![Edge {
                    from: PortRef {
                        node: NodeId(0),
                        port: "out".into(),
                    },
                    to: PortRef {
                        node: NodeId(1),
                        port: "in".into(),
                    },
                }],
                feedback: if feedback {
                    vec![blut_graph_core::FeedbackEdge {
                        from: PortRef {
                            node: NodeId(1),
                            port: "out".into(),
                        },
                        to: PortRef {
                            node: NodeId(0),
                            port: "history".into(),
                        },
                        delay: blut_graph_core::DelayContract {
                            invocations: 1,
                            initial: blut_graph_core::DelayInitial::Absent,
                        },
                    }]
                } else {
                    vec![]
                },
                invocation_inputs: vec![],
                required_capabilities: vec![Capability("abir".into())],
                required_proofs: vec![],
                policy: vec![],
                minimum_fidelity: 0,
                session: feedback.then(|| blut_graph_core::SessionContract {
                    namespace: "durable-test".into(),
                    max_concurrent_sessions: 2,
                    max_idle_millis: 1_000,
                    reset_on_plan_change: true,
                }),
            })
            .unwrap()
    }

    fn plan(realm: ExecutionRealm) -> AuthorizedPlan {
        plan_with_feedback(realm, false)
    }

    #[test]
    fn authorized_durable_plan_maps_to_the_existing_blut_dag() {
        let semantic = plan(ExecutionRealm::BlutDurable);
        let graph_id = hex(&semantic.graph_id.0);
        let adapted =
            adapt_durable_plan("semantic", serde_json::json!({}), semantic, &Resolver).unwrap();
        assert_eq!(adapted.durable_plan().n_nodes(), 2);
        assert_eq!(adapted.durable_plan().n_edges(), 1);
        assert_eq!(
            adapted.durable_plan().recipe_args()["semantic_graph"]["graph_id"],
            graph_id
        );
        assert_eq!(
            adapted.durable_plan().recipe_args()["semantic_graph"]["steps"][1]["ordered_inputs"][0]
                ["port"],
            "in"
        );
        assert_eq!(
            adapted.durable_plan().recipe_args()["semantic_graph"]["steps"][1]["input_contracts"]
                [0]["semantic_type"],
            "abir.block"
        );
    }

    #[test]
    fn host_plan_cannot_enter_the_durable_adapter() {
        assert!(matches!(
            adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                plan(ExecutionRealm::HostStream),
                &Resolver,
            ),
            Err(DurablePlanError::WrongRealm(ExecutionRealm::HostStream))
        ));
    }

    #[test]
    fn durable_adapter_requires_an_exact_policy_recheck() {
        assert!(matches!(
            adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                plan(ExecutionRealm::BlutDurable),
                &WrongPolicyResolver,
            ),
            Err(DurablePlanError::Policy { .. })
        ));
    }

    #[test]
    fn durable_adapter_requires_exact_state_and_rejects_feedback_until_supported() {
        assert!(matches!(
            adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                plan(ExecutionRealm::BlutDurable),
                &WrongStateResolver,
            ),
            Err(DurablePlanError::Checkpoint { .. })
        ));
        assert!(matches!(
            adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                plan_with_feedback(ExecutionRealm::BlutDurable, true),
                &Resolver,
            ),
            Err(DurablePlanError::FeedbackInput { .. })
        ));
    }

    #[test]
    fn every_projectable_contract_is_accepted_when_the_stage_declares_its_projection() {
        let contracts = [
            PURE,
            Contract {
                determinism: Determinism::NumericallyEquivalent,
                effect: Effect::Idempotent,
                partiality: blut_graph_core::Partiality::Atomic,
            },
            Contract {
                determinism: Determinism::Seeded,
                effect: Effect::AtLeastOnce,
                partiality: blut_graph_core::Partiality::Atomic,
            },
            Contract {
                determinism: Determinism::BitExact,
                effect: Effect::AtMostOnce,
                partiality: blut_graph_core::Partiality::ExplicitGaps,
            },
        ];
        for contract in contracts {
            let semantic = plan_with(ExecutionRealm::BlutDurable, false, contract);
            let expected =
                projection::project(contract.determinism, contract.effect, contract.partiality)
                    .unwrap();
            let adapted = adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                semantic,
                &DeclaringResolver(expected),
            )
            .unwrap_or_else(|error| panic!("{expected:?}: {error}"));
            assert_eq!(adapted.durable_plan().n_nodes(), 2, "{expected:?}");
        }
    }

    #[test]
    fn a_stage_that_declares_other_semantics_is_refused() {
        // A seeded step bound to a legacy deterministic stage: the stage
        // would be cached without its seed.
        let seeded = Contract {
            determinism: Determinism::Seeded,
            ..PURE
        };
        match adapt_durable_plan(
            "semantic",
            serde_json::json!({}),
            plan_with(ExecutionRealm::BlutDurable, false, seeded),
            &Resolver,
        ) {
            Err(DurablePlanError::Semantics {
                semantic, declared, ..
            }) => {
                assert_eq!(
                    semantic.determinism,
                    blut_types::semantics::Determinism::Seeded
                );
                assert_eq!(
                    declared.determinism,
                    blut_types::semantics::Determinism::Deterministic
                );
            }
            Err(other) => panic!("expected a semantics mismatch, got {other}"),
            Ok(_) => panic!("expected a semantics mismatch, got a plan"),
        }
        // Explicit gaps need a stage that declares a partial result.
        let gaps = Contract {
            partiality: blut_graph_core::Partiality::ExplicitGaps,
            ..PURE
        };
        assert!(matches!(
            adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                plan_with(ExecutionRealm::BlutDurable, false, gaps),
                &Resolver,
            ),
            Err(DurablePlanError::Semantics { .. })
        ));
    }

    /// Declares `Seeded` but `DETERMINISTIC = false`, against the
    /// [`Stage::SEMANTICS`] contract.
    struct SeededButNondeterministic;

    #[async_trait::async_trait]
    impl Stage for SeededButNondeterministic {
        const NAME: &'static str = "semantic_seeded_nondeterministic";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const MEMORY_GIB: u32 = 1;
        const DETERMINISTIC: bool = false;
        const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::new(
            blut_types::semantics::Determinism::Seeded,
            blut_types::semantics::Effect::Pure,
            blut_types::semantics::Partiality::Atomic,
        ));
        type Input = ();
        type Output = ();
        type Args = ();

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: Self::Input,
            _args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            Ok(())
        }
    }

    struct SeededButNondeterministicResolver;

    impl DurableStepResolver for SeededButNondeterministicResolver {
        fn resolve(
            &self,
            step: &blut_graph_core::CompiledNode,
        ) -> Result<ResolvedDurableStep, String> {
            Ok(ResolvedDurableStep {
                stage: Arc::new(SeededButNondeterministic),
                args: serde_json::json!(null),
                contract: DurableStepContract {
                    implementation_id: step.implementation_id,
                    effect: step.effect,
                    state: step.state.clone(),
                    rechecked_policy: vec![],
                },
            })
        }
    }

    #[test]
    fn a_seeded_step_bound_to_a_nondeterministic_stage_is_refused() {
        // Its semantics match the projection, but the executor would key its
        // downstream on a fingerprint with no seed in it, so one seed's
        // downstream entries would serve another seed. Refused in every
        // build, before the semantics are read (a debug build would panic
        // there).
        let seeded = Contract {
            determinism: Determinism::Seeded,
            ..PURE
        };
        match adapt_durable_plan(
            "semantic",
            serde_json::json!({}),
            plan_with(ExecutionRealm::BlutDurable, false, seeded),
            &SeededButNondeterministicResolver,
        ) {
            Err(DurablePlanError::Determinism {
                determinism,
                deterministic,
                ..
            }) => {
                assert_eq!(determinism, blut_types::semantics::Determinism::Seeded);
                assert!(!deterministic);
            }
            Err(other) => panic!("expected a determinism mismatch, got {other}"),
            Ok(_) => panic!("expected a determinism mismatch, got a plan"),
        }
    }

    #[test]
    fn transactional_steps_stay_refused() {
        let transactional = Contract {
            effect: Effect::Transactional,
            ..PURE
        };
        assert!(matches!(
            adapt_durable_plan(
                "semantic",
                serde_json::json!({}),
                plan_with(ExecutionRealm::BlutDurable, false, transactional),
                &Resolver,
            ),
            Err(DurablePlanError::UnsupportedEffect {
                effect: Effect::Transactional,
                ..
            })
        ));
    }

    #[test]
    fn a_seed_binds_the_seeded_steps_only() {
        let seeded = Contract {
            determinism: Determinism::Seeded,
            ..PURE
        };
        let declared =
            projection::project(seeded.determinism, seeded.effect, seeded.partiality).unwrap();
        let adapted = adapt_durable_plan(
            "semantic",
            serde_json::json!({}),
            plan_with(ExecutionRealm::BlutDurable, false, seeded),
            &DeclaringResolver(declared),
        )
        .unwrap();
        assert!(adapted.durable_plan().seeds().is_empty(), "unbound");
        let bound = adapted.with_seed(9);
        assert_eq!(bound.durable_plan().seeds(), vec![(0, 9), (1, 9)]);

        let plain = adapt_durable_plan(
            "semantic",
            serde_json::json!({}),
            plan(ExecutionRealm::BlutDurable),
            &Resolver,
        )
        .unwrap()
        .with_seed(9);
        assert!(
            plain.durable_plan().seeds().is_empty(),
            "a deterministic step takes no seed"
        );
    }
}
