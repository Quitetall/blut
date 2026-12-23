//! What a compile costs against what the graph holds, measured on the heap: a
//! counting allocator records what each test thread holds and allocates, so a
//! copy the compiler makes per node or per candidate shows up however the
//! code that makes it is written.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;
use std::collections::BTreeMap;

use blut_graph_core::{
    Capability, Compiler, ConfigField, ConfigSchema, ConfigType, ConfigValue, Determinism, Edge,
    Effect, ExecutionRealm, FailureContract, FidelityContract, Graph, ImplementationId,
    KernelDescriptor, KernelId, KernelRegistry, Layout, NodeDescriptor, NodeId, NodeInstance,
    NodeTypeRef, Partiality, PolicyContract, PortDescriptor, PortRef, ProofContract,
    ResourceEnvelope, StateContract, Target,
};

thread_local! {
    /// Bytes this thread holds now, and the most it has held since `measure`
    /// last reset it.
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
    /// Bytes this thread has allocated.
    static TOTAL: Cell<usize> = const { Cell::new(0) };
}

fn allocated(bytes: usize) {
    let _ = LIVE.try_with(|live| {
        let now = live.get().wrapping_add(bytes as isize);
        live.set(now);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(now)));
    });
    let _ = TOTAL.try_with(|total| total.set(total.get().wrapping_add(bytes)));
}

fn freed(bytes: usize) {
    let _ = LIVE.try_with(|live| live.set(live.get().wrapping_sub(bytes as isize)));
}

struct Counting;

// SAFETY: every call is forwarded unchanged to the system allocator; the
// counters are const-initialised thread locals without destructors, so
// reading them neither allocates nor fails.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        allocated(layout.size());
        // SAFETY: the caller's contract for `alloc` is passed on unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        allocated(layout.size());
        // SAFETY: as for `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        freed(layout.size());
        // SAFETY: `ptr` came from `System` through this allocator, with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        freed(layout.size());
        allocated(new_size);
        // SAFETY: as for `dealloc`, and `new_size` is the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What `run` costs on this thread: the most heap it held at once beyond what
/// the thread held before, and the bytes it allocated in all.
fn measure<T>(run: impl FnOnce() -> T) -> (T, usize, usize) {
    let live = LIVE.with(Cell::get);
    PEAK.with(|peak| peak.set(live));
    let total = TOTAL.with(Cell::get);
    let value = run();
    let peak = PEAK.with(Cell::get).saturating_sub(live).max(0) as usize;
    let allocated = TOTAL.with(Cell::get).wrapping_sub(total);
    (value, peak, allocated)
}

/// A node type with one optional `blob` configuration field of up to 64 KiB.
fn descriptor(name: &str, input: bool) -> NodeDescriptor {
    NodeDescriptor {
        type_name: name.into(),
        version: 1,
        inputs: if input {
            vec![PortDescriptor::opaque("in", "sample.block", 64)]
        } else {
            vec![]
        },
        outputs: vec![PortDescriptor::opaque("out", "sample.block", 64)],
        capabilities: vec![Capability("sample".into())],
        targets: vec![Target::Host],
        resources: ResourceEnvelope::bounded(64, 0, 1),
        determinism: Determinism::BitExact,
        config: ConfigSchema {
            fields: vec![ConfigField {
                name: "blob".into(),
                value_type: ConfigType::Bytes {
                    max_bytes: 64 * 1024,
                },
                required: false,
                default: None,
            }],
        },
        state: StateContract::stateless(),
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
        partiality: Partiality::Atomic,
        failure: FailureContract { domains: vec![] },
        effect: Effect::Pure,
        retry_limit: 0,
    }
}

fn kernel(id: u32, implements: &[&str]) -> KernelDescriptor {
    KernelDescriptor {
        id: KernelId(id),
        implements: implements
            .iter()
            .map(|name| NodeTypeRef {
                type_name: (*name).into(),
                version: 1,
            })
            .collect(),
        implementation_id: ImplementationId([id as u8; 32]),
        conversion: None,
        target: Target::Host,
        input_layouts: vec![Layout::Canonical],
        output_layouts: vec![Layout::Canonical],
        resources: ResourceEnvelope::bounded(64, 0, 1),
        determinism: Determinism::BitExact,
        lowering: format!("test:{id}"),
    }
}

/// `source`, `process` and `sink`, one kernel each, and a fused kernel for a
/// `source -> process` pair.
fn registry() -> KernelRegistry {
    let mut registry = KernelRegistry::default();
    for (index, name) in ["source", "process", "sink"].into_iter().enumerate() {
        registry
            .register_descriptor(descriptor(name, index != 0))
            .unwrap();
        registry
            .register_kernel(kernel(index as u32 + 1, &[name]))
            .unwrap();
    }
    registry
        .register_kernel(kernel(10, &["source", "process"]))
        .unwrap();
    registry
}

fn graph(nodes: Vec<NodeInstance>, edges: Vec<(u32, u32)>) -> Graph {
    Graph {
        version: 3,
        nodes,
        edges: edges
            .into_iter()
            .map(|(from, to)| Edge {
                from: PortRef {
                    node: NodeId(from),
                    port: "out".into(),
                },
                to: PortRef {
                    node: NodeId(to),
                    port: "in".into(),
                },
            })
            .collect(),
        feedback: vec![],
        invocation_inputs: vec![],
        required_capabilities: vec![Capability("sample".into())],
        required_proofs: vec![],
        policy: vec![],
        minimum_fidelity: u16::MAX,
        session: None,
    }
}

fn node(id: u32, descriptor: &str) -> NodeInstance {
    NodeInstance {
        id: NodeId(id),
        descriptor: descriptor.into(),
        descriptor_version: 1,
        config: BTreeMap::new(),
    }
}

/// `source -> process x count -> sink`.
fn chain(count: u32) -> Graph {
    let nodes = std::iter::once(node(0, "source"))
        .chain((1..=count).map(|id| node(id, "process")))
        .chain(std::iter::once(node(count + 1, "sink")))
        .collect();
    graph(nodes, (0..=count).map(|id| (id, id + 1)).collect())
}

/// The semantic pass held a copy of the graph's contract at every node's input
/// and output, so a graph of a few hundred kilobytes could make a compile hold
/// gigabytes. The contract's labels are now held once and each node's state
/// is a bitset over them.
#[test]
fn the_graph_contract_is_held_once_not_at_every_node() {
    let registry = registry();
    let peak = |label_bytes: usize| {
        let mut graph = chain(256);
        graph.policy = vec!["x".repeat(label_bytes)];
        let (plan, peak, _) = measure(|| {
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_fusion(false)
                .compile(&graph)
        });
        assert_eq!(plan.unwrap().propagated_policy, graph.policy);
        peak
    };
    let label_bytes = 32 * 1024;
    let growth = peak(label_bytes).saturating_sub(peak(1));
    // The compile copies the graph once and returns the label in the plan:
    // a few copies, not one per node.
    assert!(
        growth <= 8 * label_bytes,
        "a {label_bytes}-byte policy label grew the compile's peak heap by {growth} bytes"
    );
}

/// `count` independent `source -> process` pairs, every node configured with
/// a `blob` of `blob_bytes` bytes (none when zero). Each pair is fused or
/// not, so the search lowers `2^count` partitions.
fn configured_pairs(count: u32, blob_bytes: usize) -> Graph {
    let configured = |id, descriptor| {
        let mut node = node(id, descriptor);
        if blob_bytes > 0 {
            node.config
                .insert("blob".into(), ConfigValue::Bytes(vec![7; blob_bytes]));
        }
        node
    };
    let nodes = (0..count)
        .flat_map(|pair| {
            [
                configured(2 * pair, "source"),
                configured(2 * pair + 1, "process"),
            ]
        })
        .collect();
    graph(
        nodes,
        (0..count).map(|pair| (2 * pair, 2 * pair + 1)).collect(),
    )
}

/// Every candidate region copied its nodes' configurations, twice, and a
/// configuration is as large as its schema allows, so `max_region_states`
/// bounded the regions built but not the bytes they copied. Candidates now
/// carry no configuration, and the selected plan's steps get it once.
#[test]
fn candidate_regions_do_not_copy_instance_configuration() {
    let registry = registry();
    let allocated = |blob_bytes: usize| {
        let graph = configured_pairs(8, blob_bytes);
        let (plan, _, allocated) =
            measure(|| Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph));
        let plan = plan.unwrap();
        for step in &plan.nodes {
            assert_eq!(step.semantic_configs.len(), step.semantic_nodes.len());
            for config in &step.semantic_configs {
                assert_eq!(config.contains_key("blob"), blob_bytes > 0);
            }
        }
        allocated
    };
    let blob_bytes = 4 * 1024;
    let configured_bytes = 16 * blob_bytes;
    let growth = allocated(blob_bytes).saturating_sub(allocated(0));
    // The search lowers 256 partitions of 8 to 16 regions each; the compile
    // copies the configuration a few times, not once per region.
    assert!(
        growth <= 16 * configured_bytes,
        "{configured_bytes} bytes of configuration made the compile allocate {growth} more bytes"
    );
}
