// SPDX-License-Identifier: AGPL-3.0-or-later
//! Buffer allocation, binding, canonical numbering and alias assignment for a
//! lowered plan.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::error::CompileError;
use crate::model::{BufferId, BufferPlan, CompiledNode, Layout, OutputBinding, StepId};

pub(super) fn synchronize_port_layouts(nodes: &mut [CompiledNode], buffers: &[BufferPlan]) {
    for node in nodes {
        for (contract, binding) in node.input_contracts.iter_mut().zip(&node.input_bindings) {
            if let crate::InputBinding::Buffer(buffer) = binding {
                contract.layout = buffers[buffer.0 as usize].layout;
            }
        }
        for (contract, binding) in node.output_contracts.iter_mut().zip(&node.output_bindings) {
            if let OutputBinding::Buffer(buffer) = binding {
                contract.layout = buffers[buffer.0 as usize].layout;
            }
        }
    }
}

pub(super) fn push_buffer(
    buffers: &mut Vec<BufferPlan>,
    layout: Layout,
    capacity_bytes: u64,
    producer: StepId,
    mut consumers: Vec<StepId>,
) -> BufferId {
    consumers.sort_unstable();
    consumers.dedup();
    let last_consumer = *consumers.last().expect("physical buffer has a consumer");
    let id = BufferId(buffers.len() as u32);
    buffers.push(BufferPlan {
        id,
        layout,
        capacity_bytes,
        producer,
        consumers,
        last_consumer,
        aliases: None,
    });
    id
}

pub(super) fn set_input(
    nodes: &mut [CompiledNode],
    step: StepId,
    index: usize,
    buffer: BufferId,
) -> Result<(), CompileError> {
    let binding = nodes
        .get_mut(step.0 as usize)
        .and_then(|node| node.input_bindings.get_mut(index))
        .ok_or(CompileError::ResourceOverflow)?;
    *binding = crate::model::InputBinding::Buffer(buffer);
    Ok(())
}

pub(super) fn set_invocation(
    nodes: &mut [CompiledNode],
    step: StepId,
    index: usize,
    invocation: u32,
) -> Result<(), CompileError> {
    let binding = nodes
        .get_mut(step.0 as usize)
        .and_then(|node| node.input_bindings.get_mut(index))
        .ok_or(CompileError::ResourceOverflow)?;
    if !matches!(binding, crate::model::InputBinding::Absent) {
        return Err(CompileError::ResourceOverflow);
    }
    *binding = crate::model::InputBinding::Invocation(invocation);
    Ok(())
}

pub(super) fn set_output(
    nodes: &mut [CompiledNode],
    step: StepId,
    index: usize,
    buffer: BufferId,
) -> Result<(), CompileError> {
    let binding = nodes
        .get_mut(step.0 as usize)
        .and_then(|node| node.output_bindings.get_mut(index))
        .ok_or(CompileError::ResourceOverflow)?;
    *binding = OutputBinding::Buffer(buffer);
    Ok(())
}

pub(super) fn canonicalize_buffers(nodes: &mut [CompiledNode], buffers: &mut [BufferPlan]) {
    let mut order: Vec<_> = (0..buffers.len()).collect();
    order.sort_by_key(|index| {
        let buffer = &buffers[*index];
        (buffer.producer, buffer.last_consumer, buffer.id)
    });
    let mut remap = BTreeMap::new();
    for (new, old) in order.iter().copied().enumerate() {
        remap.insert(buffers[old].id, BufferId(new as u32));
    }
    let old = buffers.to_vec();
    for (new, old_index) in order.into_iter().enumerate() {
        buffers[new] = BufferPlan {
            id: BufferId(new as u32),
            aliases: None,
            ..old[old_index].clone()
        };
    }
    for node in nodes {
        for binding in &mut node.input_bindings {
            if let crate::model::InputBinding::Buffer(buffer) = binding {
                *buffer = remap[buffer];
            }
        }
        for binding in &mut node.output_bindings {
            if let OutputBinding::Buffer(buffer) = binding {
                *buffer = remap[buffer];
            }
        }
    }
}

pub(super) fn assign_aliases(buffers: &mut [BufferPlan]) {
    struct Slot {
        root: BufferId,
        layout: Layout,
        capacity_bytes: u64,
        available_after: StepId,
    }
    let mut slots: Vec<Slot> = Vec::new();
    for buffer in buffers {
        let candidate = slots
            .iter_mut()
            .filter(|slot| slot.available_after < buffer.producer)
            .filter(|slot| {
                slot.layout == buffer.layout && slot.capacity_bytes >= buffer.capacity_bytes
            })
            .min_by_key(|slot| (slot.capacity_bytes, slot.root));
        if let Some(slot) = candidate {
            buffer.aliases = Some(slot.root);
            slot.available_after = buffer.last_consumer;
        } else {
            slots.push(Slot {
                root: buffer.id,
                layout: buffer.layout,
                capacity_bytes: buffer.capacity_bytes,
                available_after: buffer.last_consumer,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;

    use super::assign_aliases;
    use crate::compile::Compiler;
    use crate::compile::test_support::fixture;
    use crate::model::{
        BufferId, BufferPlan, Edge, ExecutionRealm, Layout, NodeId, PortRef, StepId,
    };

    #[test]
    fn fanout_shares_one_sized_buffer_and_tracks_every_consumer() {
        let (registry, mut graph) = fixture(false);
        graph.edges.push(Edge {
            from: PortRef {
                node: NodeId(0),
                port: "out".to_string(),
            },
            to: PortRef {
                node: NodeId(2),
                port: "in".to_string(),
            },
        });
        graph
            .edges
            .retain(|edge| !(edge.from.node == NodeId(1) && edge.to.node == NodeId(2)));
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.buffers.len(), 1);
        assert_eq!(plan.buffers[0].capacity_bytes, 64);
        assert_eq!(plan.buffers[0].consumers, vec![StepId(1), StepId(2)]);
        assert_eq!(plan.peak_bytes, 128);
    }

    #[test]
    fn alias_slot_lifetime_advances_after_every_reuse() {
        let mut buffers = vec![
            BufferPlan {
                id: BufferId(0),
                layout: Layout::Canonical,
                capacity_bytes: 64,
                producer: StepId(0),
                consumers: vec![StepId(1)],
                last_consumer: StepId(1),
                aliases: None,
            },
            BufferPlan {
                id: BufferId(1),
                layout: Layout::Canonical,
                capacity_bytes: 64,
                producer: StepId(2),
                consumers: vec![StepId(4)],
                last_consumer: StepId(4),
                aliases: None,
            },
            BufferPlan {
                id: BufferId(2),
                layout: Layout::Canonical,
                capacity_bytes: 64,
                producer: StepId(3),
                consumers: vec![StepId(5)],
                last_consumer: StepId(5),
                aliases: None,
            },
        ];
        assign_aliases(&mut buffers);
        assert_eq!(buffers[1].aliases, Some(BufferId(0)));
        assert_eq!(
            buffers[2].aliases, None,
            "overlapping lifetime needs a new slot"
        );
    }
}
