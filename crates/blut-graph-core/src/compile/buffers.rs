// SPDX-License-Identifier: AGPL-3.0-or-later
//! Buffer allocation, binding, canonical numbering and alias assignment for a
//! lowered plan.

use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap};
use alloc::vec::Vec;
use core::cmp::Reverse;

use super::error::CompileError;
use super::lower::spend;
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

/// Let each buffer reuse the storage of one whose last reader has run: the
/// smallest such slot of its layout that is large enough, the lowest root
/// breaking ties, or a slot of its own if none is free.
///
/// `buffers` must be in canonical order ([`canonicalize_buffers`]), which
/// runs producers in non-decreasing order, so a slot that is free for one
/// buffer stays free for every later one until it is reused. Free slots are
/// therefore kept in an ordered set and busy ones in a heap keyed by the step
/// after which they free up: each buffer costs a logarithmic number of steps,
/// not one per slot, and a plan with many buffers live at once is not
/// quadratic to alias.
pub(super) fn assign_aliases(buffers: &mut [BufferPlan], work: &mut usize) {
    debug_assert!(
        buffers
            .windows(2)
            .all(|pair| pair[0].producer <= pair[1].producer),
        "alias assignment needs buffers in canonical order"
    );
    // (available after, layout, capacity, root) of slots still being read.
    let mut busy: BinaryHeap<Reverse<(StepId, Layout, u64, BufferId)>> = BinaryHeap::new();
    // (layout, capacity, root) of slots free to reuse.
    let mut free: BTreeSet<(Layout, u64, BufferId)> = BTreeSet::new();
    for buffer in buffers {
        while let Some(Reverse((available_after, layout, capacity_bytes, root))) =
            busy.peek().copied()
            && available_after < buffer.producer
        {
            spend(work, 1);
            busy.pop();
            free.insert((layout, capacity_bytes, root));
        }
        spend(work, 1);
        let candidate = free
            .range((buffer.layout, buffer.capacity_bytes, BufferId(0))..)
            .next()
            .copied()
            .filter(|(layout, _, _)| *layout == buffer.layout);
        let (capacity_bytes, root) = match candidate {
            Some(slot @ (_, capacity_bytes, root)) => {
                free.remove(&slot);
                buffer.aliases = Some(root);
                (capacity_bytes, root)
            }
            None => (buffer.capacity_bytes, buffer.id),
        };
        busy.push(Reverse((
            buffer.last_consumer,
            buffer.layout,
            capacity_bytes,
            root,
        )));
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;
    use alloc::vec::Vec;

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
        assign_aliases(&mut buffers, &mut 0);
        assert_eq!(buffers[1].aliases, Some(BufferId(0)));
        assert_eq!(
            buffers[2].aliases, None,
            "overlapping lifetime needs a new slot"
        );
    }

    /// The rule `assign_aliases` implements, one scan of every slot per
    /// buffer.
    fn aliases_by_scan(buffers: &mut [BufferPlan]) {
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

    #[test]
    fn alias_assignment_matches_a_scan_of_every_slot() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _ in 0..200 {
            let count = 1 + next(40) as usize;
            let mut buffers: Vec<_> = (0..count)
                .map(|_| {
                    let producer = next(30) as u32;
                    let last_consumer = producer + 1 + next(8) as u32;
                    BufferPlan {
                        id: BufferId(0),
                        layout: [Layout::Canonical, Layout::TimeMajor][next(2) as usize],
                        capacity_bytes: 16 * (1 + next(4)),
                        producer: StepId(producer),
                        consumers: vec![StepId(last_consumer)],
                        last_consumer: StepId(last_consumer),
                        aliases: None,
                    }
                })
                .collect();
            buffers.sort_by_key(|buffer| (buffer.producer, buffer.last_consumer));
            for (index, buffer) in buffers.iter_mut().enumerate() {
                buffer.id = BufferId(index as u32);
            }
            let mut expected = buffers.clone();
            aliases_by_scan(&mut expected);
            assign_aliases(&mut buffers, &mut 0);
            assert_eq!(buffers, expected);
        }
    }
}
