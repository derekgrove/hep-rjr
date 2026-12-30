//! Truth-to-reconstruction mapping ([`EventMapping`], [`MappedEvent`]) into
//! [`crate::engine::EventData`].

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "serde")]
use crate::engine::errors::ensure_config;
use crate::engine::{EventData, FrameId, GroupId, SolvedTree};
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
            let momenta = spec
                .entries
                .iter()
                .map(|&(gen_id, _)| self.four_vector(gen_id))
                .collect::<Result<Vec<_>, _>>()?;
            let mut order: Vec<usize> = (0..momenta.len()).collect();
            if spec.sort_by_pt {
                // The sort is stable: entries of equal pT keep their order.
                order.sort_by(|&a, &b| momenta[b].pt().total_cmp(&momenta[a].pt()));
            }

            let mut input_truth = Vec::with_capacity(order.len());
            let mut truth_to_input = vec![0usize; order.len()];
            for (input_idx, &entry) in order.iter().enumerate() {
                let (gen_id, reco_id) = spec.entries[entry];
                let (charge, tags) = (self.charge(gen_id)?, self.tags(gen_id)?);
                ev.add_combinatoric_full(spec.group, momenta[entry], charge, tags);
                input_truth.push((gen_id, reco_id));
                truth_to_input[entry] = input_idx;
            }

            truth_group_assignments.push(CombinatoricTruthAssignment {
                group: spec.group,
                input_truth,
                truth_to_input,
            });
        }

        for (group, gen_ids) in &mapping.invisible_maps {
            let mut sum = FourVector::ZERO;
            for &gen_id in gen_ids {
                sum += self.four_vector(gen_id)?;
            }
            ev.set_invisible_met(*group, Vec3::new(sum.px, sum.py, 0.0));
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
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(try_from = "EventMappingRaw")
)]
pub struct EventMapping {
    visible_maps: Vec<(GenFrameId, FrameId)>,
    combinatoric_maps: Vec<CombinatoricMapSpec>,
    invisible_maps: Vec<(GroupId, Vec<GenFrameId>)>,
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct EventMappingRaw {
    visible_maps: Vec<(GenFrameId, FrameId)>,
    combinatoric_maps: Vec<CombinatoricMapSpec>,
    invisible_maps: Vec<(GroupId, Vec<GenFrameId>)>,
}

#[cfg(feature = "serde")]
impl TryFrom<EventMappingRaw> for EventMapping {
    type Error = RjrError;

    fn try_from(raw: EventMappingRaw) -> Result<Self, Self::Error> {
        for (i, &(_, reco_frame)) in raw.visible_maps.iter().enumerate() {
            ensure_config(
                !raw.visible_maps[..i].iter().any(|&(_, r)| r == reco_frame),
                || format!("EventMapping maps duplicate visible target frame {reco_frame}"),
            )?;
        }
        for (i, spec) in raw.combinatoric_maps.iter().enumerate() {
            ensure_config(
                !raw.combinatoric_maps[..i]
                    .iter()
                    .any(|m| m.group == spec.group),
                || {
                    format!(
                        "EventMapping maps duplicate combinatoric group {}",
                        spec.group
                    )
                },
            )?;
        }
        for (i, &(group, _)) in raw.invisible_maps.iter().enumerate() {
            ensure_config(
                !raw.invisible_maps[..i].iter().any(|&(g, _)| g == group),
                || format!("EventMapping maps duplicate invisible group {group}"),
            )?;
        }
        Ok(Self {
            visible_maps: raw.visible_maps,
            combinatoric_maps: raw.combinatoric_maps,
            invisible_maps: raw.invisible_maps,
        })
    }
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
        let map = self.combinatoric_map_mut(group);
        map.entries = entries.to_vec();
        map.sort_by_pt = sort_by_pt;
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
        let map = self.combinatoric_map_mut(group);
        map.entries.push((gen_frame, reco_frame));
        self
    }

    /// Sets whether objects mapped to combinatoric group `group` are sorted by
    /// descending lab `pT`.
    pub fn set_combinatoric_sort_by_pt(&mut self, group: GroupId, sort_by_pt: bool) -> &mut Self {
        self.combinatoric_map_mut(group).sort_by_pt = sort_by_pt;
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

    /// Returns the combinatoric mapping entry for `group`, inserting an empty
    /// unsorted entry if none exists yet.
    fn combinatoric_map_mut(&mut self, group: GroupId) -> &mut CombinatoricMapSpec {
        let maps = &mut self.combinatoric_maps;
        let index = maps
            .iter()
            .position(|m| m.group == group)
            .unwrap_or_else(|| {
                maps.push(CombinatoricMapSpec {
                    group,
                    entries: Vec::new(),
                    sort_by_pt: false,
                });
                maps.len() - 1
            });
        &mut maps[index]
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
        self.matches_group_up_to_swap(solved, group, &[])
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
        let truth = self
            .group_assignment(group)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        let mut direct_ok = true;
        let mut swapped_ok = true;
        for (input_idx, &(_, expected_reco)) in truth.input_truth.iter().enumerate() {
            let assigned = solved.element_frame(group, input_idx)?;
            direct_ok &= assigned == Some(expected_reco);
            swapped_ok &= assigned == Some(swap_frame(expected_reco, swap_pairs));
            if !direct_ok && !swapped_ok {
                return Ok(false);
            }
        }
        Ok(true)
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
