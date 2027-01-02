//! [`KeptStacks`]: the stacks graph filters read, kept between the preparations of a set's graphs.
//!
//! A graph filter that reads the stack is given all of it, so an edit anywhere below it evaluates every texel again though
//! a stroke changed a few tiles. Each texel's stack is made from what lies at that texel: the painted pixels, and the
//! fields of the layers below. So while nothing but painted pixels changed, the tiles to evaluate are the painted ones and
//! those where a field below holds another value. The fields are compared, not followed: however far a blur, a graph or an
//! anchor point below carried the paint, it shows there.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use texturecraft_core::{Channel, LayerId};

use super::{EvaluationInputs, Field, FieldKey, Fields, KeptOutdated, StackRegion, fields_read};
use crate::field_cache::Key;

/// Which stack: the layer's draw, the filter it reaches up to, the region, the channel and the anchor points recorded.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct StackSlot {
    pub(super) id: LayerId,
    pub(super) offset: [u32; 2],
    pub(super) index: usize,
    pub(super) region: (u32, u32, u32, u32),
    pub(super) channel: Channel,
    pub(super) asked: Vec<(LayerId, Channel)>,
}

/// What a stack was evaluated from.
pub(super) struct StackSources {
    key: Key,
    /// The layers read
    tree: BTreeSet<LayerId>,
    /// Whether the layers below are read: another `tree` by itself, not by an edit.
    reads_below: bool,
    below: Vec<(FieldKey, Arc<Field>)>,
}

impl StackSources {
    /// What the stack of layer `id` is evaluated from now, over the fields `below`. None where an evaluation also depends on
    /// more: on heights below around the texel (a generator's micro detail), on a graph that failed.
    pub(super) fn of(inp: &EvaluationInputs, id: LayerId, reads_below: bool, below: &Fields) -> Option<StackSources> {
        let (roots, tree) = fields_read(inp, id, reads_below)?;
        if inp.anchor_readers.keys().any(|((reader, _), _)| tree.contains(reader)) || has_failed_graph(inp, &tree) {
            return None;
        }

        let key = Key::of(inp, roots, &tree)?;
        let mut below: Vec<_> = below.iter().map(|(key, field)| (*key, field.clone())).collect();
        below.sort_unstable_by_key(|(key, _)| *key);
        Some(StackSources { key, tree, reads_below, below })
    }

    /// Whether the evaluation found every graph it reads: a stack missing one's pixels is not kept.
    pub(super) fn hold(&self, inp: &EvaluationInputs) -> bool {
        !has_failed_graph(inp, &self.tree)
    }

    /// The tiles whose stack can differ between what was evaluated from `self` and what `now` gives; None when it can
    /// differ anywhere.
    fn changed_tiles(&self, now: &StackSources) -> Option<BTreeSet<(u32, u32)>> {
        if !self.below.iter().map(|(key, _)| key).eq(now.below.iter().map(|(key, _)| key)) {
            return None;
        }

        let mut tiles = self.key.changed_tiles(&now.key)?;
        for ((_, before), (_, after)) in self.below.iter().zip(&now.below) {
            tiles.extend(before.changed_tiles(after)?);
        }
        Some(tiles)
    }
}

/// Whether a graph of one of the layers `tree`, or of an effect of one, shows nothing or older pixels.
fn has_failed_graph(inp: &EvaluationInputs, tree: &BTreeSet<LayerId>) -> bool {
    let problems = inp.graphs.problems();
    !problems.is_empty() && {
        let effects: HashSet<LayerId> = tree.iter().filter_map(|id| inp.project.layers.get(id)).flat_map(crate::below::effect_ids).collect();
        problems.iter().any(|(use_, _)| use_.set == inp.ts && (tree.contains(&use_.id) || effects.contains(&use_.id)))
    }
}

struct Kept {
    sources: Arc<StackSources>,
    stack: Arc<StackRegion>,
}

/// See the module docs.
#[derive(Default)]
pub(crate) struct KeptStacks {
    entries: HashMap<StackSlot, Kept>,
    /// The tiles evaluated again of each stack that was kept
    #[cfg(test)]
    pub(crate) updated: Vec<BTreeSet<(u32, u32)>>,
    /// Every change goes unnoticed: what a test of the comparison has to catch
    #[cfg(test)]
    pub(crate) blind: bool,
}

impl KeptStacks {
    /// The stacks kept for `slots` and the tiles where they are not those of `sources`. None unless every one is kept.
    pub(super) fn outdated(&mut self, slots: &[StackSlot], sources: &StackSources) -> Option<KeptOutdated> {
        let mut tiles = BTreeSet::new();
        let mut stacks = Vec::with_capacity(slots.len());
        let mut compared: Option<&Arc<StackSources>> = None;
        for slot in slots {
            let kept = self.entries.get(slot)?;

            // Channels evaluated together were evaluated from the same
            if !compared.is_some_and(|compared| Arc::ptr_eq(compared, &kept.sources)) {
                tiles.extend(kept.sources.changed_tiles(sources)?);
                compared = Some(&kept.sources);
            }
            stacks.push(kept.stack.clone());
        }
        #[cfg(test)]
        if self.blind {
            tiles.clear();
        }
        #[cfg(test)]
        self.updated.push(tiles.clone());
        Some((stacks, tiles))
    }

    pub(super) fn keep(&mut self, slots: Vec<StackSlot>, sources: StackSources, stacks: &[Arc<StackRegion>]) {
        // An edit that did more than paint leaves no use for the layer's other stacks made before it. Those still read are
        // made again in this preparation; those of a filter moved, or of an input it lost, would stay.
        self.entries.retain(|slot, kept| {
            slots.iter().all(|new| new.id != slot.id || new.offset != slot.offset)
                || kept.sources.reads_below != sources.reads_below
                || kept.sources.key.changed_tiles(&sources.key).is_some()
        });

        let sources = Arc::new(sources);
        for (slot, stack) in slots.into_iter().zip(stacks) {
            self.entries.insert(slot, Kept { sources: sources.clone(), stack: stack.clone() });
        }
    }

    /// Keep the stacks of the layers `kept` only.
    pub(crate) fn retain_layers(&mut self, kept: impl Fn(LayerId) -> bool) {
        self.entries.retain(|slot, _| kept(slot.id));
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Bytes held, without the fields at the addresses `counted` holds: the cache has those itself.
    pub(crate) fn bytes(&self, mut counted: HashSet<*const Field>) -> usize {
        let fields = self.entries.values().flat_map(|kept| &kept.sources.below);
        let fields: usize = fields.filter(|(_, field)| counted.insert(Arc::as_ptr(field))).map(|(_, field)| field.bytes()).sum();
        let stacks: usize = self.entries.values().map(|kept| stack_bytes(&kept.stack)).sum();
        fields + stacks
    }
}

fn stack_bytes((values, cover, recorded): &StackRegion) -> usize {
    (values.len() + cover.len()) * size_of::<f32>() + recorded.iter().map(|image| size_of_val(image.as_slice())).sum::<usize>()
}
