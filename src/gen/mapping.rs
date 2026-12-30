//! Truth-to-reconstruction mapping ([`EventMapping`], [`MappedEvent`]) into
//! [`crate::engine::EventData`].

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::{Charge, EventData, FrameId, GroupId, SolvedTree};
use crate::error::RjrError;
use crate::gen::event::GeneratedEvent;
use crate::gen::tree::GenFrameId;
use crate::lorentz::{FourVector, Vec3};

impl GeneratedEvent {
    /// Converts this truth event into reconstruction [`EventData`] (plus truth
    /// combinatoric index mappings) according to `mapping`.
    pub fn to_event_data(&self, mapping: &EventMapping) -> Result<MappedEvent, RjrError> {
        let mut ev = EventData::new();

        for &(gen_id, reco_id) in &mapping.visible_maps {
            let p = self.four_vector(gen_id)?;
            let q = self.charge(gen_id)?;
            ev.set_visible_with_charge(reco_id, p, q);
        }

        let mut truth_group_assignments = Vec::with_capacity(mapping.combinatoric_maps.len());
        for spec in &mapping.combinatoric_maps {
            let mut items: Vec<(usize, GenFrameId, FrameId, FourVector, Charge, u64)> =
                Vec::with_capacity(spec.entries.len());
            for (orig_idx, &(gen_id, reco_id)) in spec.entries.iter().enumerate() {
                let p = self.four_vector(gen_id)?;
                let q = self.charge(gen_id)?;
                let tags = self.tags(gen_id)?;
                items.push((orig_idx, gen_id, reco_id, p, q, tags));
            }

            if spec.sort_by_pt {
                items.sort_by(|a, b| b.3.pt().total_cmp(&a.3.pt()).then_with(|| a.0.cmp(&b.0)));
            }

            let mut input_truth = Vec::with_capacity(items.len());
            let mut truth_to_input = vec![0usize; items.len()];
            for (input_idx, &(orig_idx, gen_id, reco_id, p, q, tags)) in items.iter().enumerate() {
                ev.add_combinatoric_full(spec.group, p, q, tags);
                input_truth.push((gen_id, reco_id));
                truth_to_input[orig_idx] = input_idx;
            }

            truth_group_assignments.push(CombinatoricTruthAssignment {
                group: spec.group,
                input_truth,
                truth_to_input,
            });
        }

        for (group, gen_ids) in &mapping.invisible_maps {
            let mut px = 0.0;
            let mut py = 0.0;
            for &gen_id in gen_ids {
                let p = self.four_vector(gen_id)?;
                px += p.px;
                py += p.py;
            }
            ev.set_invisible_met(*group, Vec3::new(px, py, 0.0));
        }

        Ok(MappedEvent {
            event: ev,
            truth_group_assignments,
        })
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
struct CombinatoricMapSpec {
    group: GroupId,
    entries: Vec<(GenFrameId, FrameId)>,
    sort_by_pt: bool,
}

/// Mapping from truth [`GenFrameId`]s in a [`GenTree`](crate::gen::GenTree) to reconstruction
/// ungrouped [`FrameId`]s, [`CombinatoricGroup`](crate::engine::CombinatoricGroup)s,
/// and [`InvisibleGroup`](crate::engine::InvisibleGroup)s in a
/// [`LabTree`](crate::engine::LabTree).
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventMapping {
    visible_maps: Vec<(GenFrameId, FrameId)>,
    combinatoric_maps: Vec<CombinatoricMapSpec>,
    invisible_maps: Vec<(GroupId, Vec<GenFrameId>)>,
}

impl EventMapping {
    /// Creates an empty event mapping.
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps a truth generator frame to an ungrouped visible reconstruction frame.
    pub fn map_visible(&mut self, gen_frame: GenFrameId, reco_frame: FrameId) -> &mut Self {
        if let Some(entry) = self.visible_maps.iter_mut().find(|(_, r)| *r == reco_frame) {
            entry.0 = gen_frame;
        } else {
            self.visible_maps.push((gen_frame, reco_frame));
        }
        self
    }

    /// Maps a slice of `(truth_gen_frame, expected_reco_frame)` pairs into
    /// combinatoric group `group`.
    ///
    /// When `sort_by_pt` is `true`, the generated objects are sorted by
    /// descending laboratory `pT` before insertion into [`EventData`], and the
    /// permutation is recorded in [`MappedEvent::truth_group_assignments`].
    pub fn map_combinatoric(
        &mut self,
        group: GroupId,
        entries: &[(GenFrameId, FrameId)],
        sort_by_pt: bool,
    ) -> &mut Self {
        if let Some(existing) = self.combinatoric_maps.iter_mut().find(|m| m.group == group) {
            existing.entries = entries.to_vec();
            existing.sort_by_pt = sort_by_pt;
        } else {
            self.combinatoric_maps.push(CombinatoricMapSpec {
                group,
                entries: entries.to_vec(),
                sort_by_pt,
            });
        }
        self
    }

    /// Appends a single `(truth_gen_frame, expected_reco_frame)` pair to
    /// combinatoric group `group`.
    pub fn add_combinatoric_entry(
        &mut self,
        group: GroupId,
        gen_frame: GenFrameId,
        reco_frame: FrameId,
    ) -> &mut Self {
        if let Some(existing) = self.combinatoric_maps.iter_mut().find(|m| m.group == group) {
            existing.entries.push((gen_frame, reco_frame));
        } else {
            self.combinatoric_maps.push(CombinatoricMapSpec {
                group,
                entries: vec![(gen_frame, reco_frame)],
                sort_by_pt: false,
            });
        }
        self
    }

    /// Sets whether objects mapped to combinatoric group `group` are sorted by
    /// descending lab `pT`.
    pub fn set_combinatoric_sort_by_pt(&mut self, group: GroupId, sort_by_pt: bool) -> &mut Self {
        if let Some(existing) = self.combinatoric_maps.iter_mut().find(|m| m.group == group) {
            existing.sort_by_pt = sort_by_pt;
        } else {
            self.combinatoric_maps.push(CombinatoricMapSpec {
                group,
                entries: Vec::new(),
                sort_by_pt,
            });
        }
        self
    }

    /// Maps one or more invisible truth frames into invisible group `group`,
    /// summing their transverse momenta `(px, py, 0.0)` into MET.
    pub fn map_invisible(&mut self, group: GroupId, gen_frames: &[GenFrameId]) -> &mut Self {
        if let Some(existing) = self.invisible_maps.iter_mut().find(|(g, _)| *g == group) {
            existing.1 = gen_frames.to_vec();
        } else {
            self.invisible_maps.push((group, gen_frames.to_vec()));
        }
        self
    }
}

/// Truth-to-input index mapping for a single combinatoric group produced by
/// [`GeneratedEvent::to_event_data`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CombinatoricTruthAssignment {
    /// Target combinatoric group identifier.
    pub group: GroupId,
    /// For each `EventData` input index `i`, the originating truth
    /// `(GenFrameId, expected reco FrameId)`.
    pub input_truth: Vec<(GenFrameId, FrameId)>,
    /// Permutation mapping original [`EventMapping`] entry order to `EventData`
    /// input index (`truth_to_input[orig_idx] == input_idx`).
    pub truth_to_input: Vec<usize>,
}

/// Reconstruction [`EventData`] paired with truth combinatoric assignments for
/// measuring combinatoric efficiency directly against a [`SolvedTree`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MappedEvent {
    /// Ready-to-analyze reconstruction event inputs.
    pub event: EventData,
    /// Per-combinatoric-group truth assignments and `pT`-sort permutations.
    pub truth_group_assignments: Vec<CombinatoricTruthAssignment>,
}

impl MappedEvent {
    /// Returns the truth assignment record for combinatoric group `group`, if mapped.
    pub fn group_assignment(&self, group: GroupId) -> Option<&CombinatoricTruthAssignment> {
        self.truth_group_assignments
            .iter()
            .find(|a| a.group == group)
    }

    /// Returns `true` iff every object in combinatoric group `group` was assigned
    /// by `solved` to its exact truth reconstruction frame.
    pub fn matches_group(&self, solved: &SolvedTree, group: GroupId) -> Result<bool, RjrError> {
        let Some(truth) = self.group_assignment(group) else {
            return Err(RjrError::UnknownGroup { id: group.0 });
        };
        for (input_idx, &(_, expected_reco)) in truth.input_truth.iter().enumerate() {
            if solved.element_frame(group, input_idx)? != Some(expected_reco) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns `true` iff combinatoric group `group` matches truth either
    /// directly or under a global swap of every `(frame_a, frame_b)` pair in
    /// `swap_pairs` (useful for symmetric `a <-> b` pair-production topologies).
    pub fn matches_group_up_to_swap(
        &self,
        solved: &SolvedTree,
        group: GroupId,
        swap_pairs: &[(FrameId, FrameId)],
    ) -> Result<bool, RjrError> {
        let Some(truth) = self.group_assignment(group) else {
            return Err(RjrError::UnknownGroup { id: group.0 });
        };
        let mut direct_ok = true;
        let mut swapped_ok = true;
        for (input_idx, &(_, expected_reco)) in truth.input_truth.iter().enumerate() {
            let assigned = solved.element_frame(group, input_idx)?;
            if assigned != Some(expected_reco) {
                direct_ok = false;
            }
            let swapped_expected = swap_frame(expected_reco, swap_pairs);
            if assigned != Some(swapped_expected) {
                swapped_ok = false;
            }
            if !direct_ok && !swapped_ok {
                return Ok(false);
            }
        }
        Ok(direct_ok || swapped_ok)
    }

    /// Returns `true` iff every mapped combinatoric group matches truth exactly.
    pub fn matches_all(&self, solved: &SolvedTree) -> Result<bool, RjrError> {
        for truth in &self.truth_group_assignments {
            if !self.matches_group(solved, truth.group)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[inline]
fn swap_frame(frame: FrameId, swap_pairs: &[(FrameId, FrameId)]) -> FrameId {
    for &(a, b) in swap_pairs {
        if frame == a {
            return b;
        }
        if frame == b {
            return a;
        }
    }
    frame
}
