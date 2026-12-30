//! Event inputs, reusable [`EngineWorkspace`], serial/parallel batch solving,
//! phase-by-phase engine tracing and combinatoric candidate overrides.

#[cfg(feature = "rayon")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::errors::{ensure_input, invalid_input, invalid_override};
use crate::engine::execute::{Executor, JigsawTraceSink};
use crate::engine::frame::{FrameId, FrameKind, LabTree};
use crate::engine::group::{Group, GroupId};
pub use crate::engine::isr_trees::{JetsLepsIsrHandles, LepsIsrHandles};
use crate::engine::jigsaw::{
    CombinatoricJigsawTrace, CombinatoricObject, InvisibleJigsawTrace, JigsawId, JigsawOverride,
};
pub use crate::engine::query::SolvedTree;
use crate::engine::reconstruct::{reconstruct_tree, ReconstructionBuffers};
use crate::engine::state::{Charge, StateId, StateStore};
use crate::error::RjrError;
use crate::lorentz::{clamp_nonneg, FourVector, Vec3};

/// Per-event laboratory inputs supplied to [`LabTree::analyze`].
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventData {
    /// Four-vectors and optional per-event charge overrides for ungrouped
    /// [`FrameKind::Visible`] frames.
    pub visible_inputs: Vec<(FrameId, FourVector, Option<Charge>)>,
    /// Ordered object lists for [`CombinatoricGroup`](crate::engine::group::CombinatoricGroup)s.
    pub combinatoric_inputs: Vec<(GroupId, Vec<CombinatoricObject>)>,
    /// Missing-momentum four-vectors for [`InvisibleGroup`](crate::engine::group::InvisibleGroup)s.
    pub invisible_inputs: Vec<(GroupId, FourVector)>,
}

impl EventData {
    /// Creates an empty event input container.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all stored inputs while retaining allocated vector capacities for reuse.
    pub fn clear(&mut self) -> &mut Self {
        self.visible_inputs.clear();
        self.combinatoric_inputs.clear();
        self.invisible_inputs.clear();
        self
    }

    /// Sets the lab-frame four-vector of an ungrouped visible frame, preserving
    /// any static charge configured via [`TreeBuilder::set_visible_charge`](crate::engine::TreeBuilder::set_visible_charge).
    pub fn set_visible(&mut self, frame: FrameId, p: FourVector) -> &mut Self {
        self.put_visible(frame, p, None)
    }

    /// Sets the lab-frame four-vector and electric charge of an ungrouped visible
    /// frame (accepts `i32` or [`Charge`]).
    pub fn set_visible_with_charge(
        &mut self,
        frame: FrameId,
        p: FourVector,
        charge: impl Into<Charge>,
    ) -> &mut Self {
        self.put_visible(frame, p, Some(charge.into()))
    }

    /// Appends a neutral, untagged lab-frame four-vector to a combinatoric group.
    pub fn add_combinatoric(&mut self, group: GroupId, p: FourVector) -> &mut Self {
        self.add_combinatoric_full(group, p, Charge::ZERO, 0)
    }

    /// Appends a lab-frame four-vector and electric charge to a combinatoric group
    /// (accepts `i32` or [`Charge`]).
    pub fn add_combinatoric_with_charge(
        &mut self,
        group: GroupId,
        p: FourVector,
        charge: impl Into<Charge>,
    ) -> &mut Self {
        self.add_combinatoric_full(group, p, charge, 0)
    }

    /// Appends a neutral lab-frame four-vector with a 64-bit metadata tag bitmask
    /// to a combinatoric group.
    pub fn add_combinatoric_with_tag(
        &mut self,
        group: GroupId,
        p: FourVector,
        tags: u64,
    ) -> &mut Self {
        self.add_combinatoric_full(group, p, Charge::ZERO, tags)
    }

    /// Appends a lab-frame four-vector with electric charge and 64-bit metadata tag
    /// bitmask to a combinatoric group.
    pub fn add_combinatoric_full(
        &mut self,
        group: GroupId,
        p: FourVector,
        charge: impl Into<Charge>,
        tags: u64,
    ) -> &mut Self {
        let object = CombinatoricObject::with_charge_and_tags(p, charge, tags);
        self.objects_mut(group).push(object);
        self
    }

    /// Replaces the lab-frame four-vectors of a combinatoric group (neutral, untagged).
    pub fn set_combinatoric(&mut self, group: GroupId, vectors: &[FourVector]) -> &mut Self {
        let objects = self.objects_mut(group);
        objects.clear();
        objects.extend(vectors.iter().copied().map(CombinatoricObject::new));
        self
    }

    /// Replaces the objects of a combinatoric group with explicit [`CombinatoricObject`]s.
    pub fn set_combinatoric_objects(
        &mut self,
        group: GroupId,
        objects: &[CombinatoricObject],
    ) -> &mut Self {
        let stored = self.objects_mut(group);
        stored.clear();
        stored.extend_from_slice(objects);
        self
    }

    /// Sets an invisible group's missing three-momentum (mass `0`, matching
    /// `InvisibleGroup::SetLabFrameThreeVector` after `ClearEvent`).
    pub fn set_invisible_met(&mut self, group: GroupId, met: Vec3) -> &mut Self {
        self.set_invisible_four_vector(group, FourVector::from_vect_m(met, 0.0))
    }

    /// Sets an invisible group's lab-frame four-vector
    /// (`InvisibleGroup::SetLabFrameFourVector`, clamping mass to `>= 0`).
    pub fn set_invisible_four_vector(&mut self, group: GroupId, p: FourVector) -> &mut Self {
        self.put_invisible(group, p.state_clamped())
    }

    /// Updates an invisible group's mass while preserving its spatial momentum
    /// (`InvisibleGroup::SetMass`).
    pub fn set_invisible_mass(&mut self, group: GroupId, mass: f64) -> &mut Self {
        let stored = self.invisible_inputs.iter().find(|(g, _)| *g == group);
        let momentum = stored.map_or(Vec3::ZERO, |(_, p)| p.vect());
        self.put_invisible(group, FourVector::from_vect_m(momentum, clamp_nonneg(mass)))
    }

    fn put_visible(&mut self, frame: FrameId, p: FourVector, charge: Option<Charge>) -> &mut Self {
        let input = (frame, p, charge);
        match self.visible_inputs.iter_mut().find(|(f, ..)| *f == frame) {
            Some(stored) => *stored = input,
            None => self.visible_inputs.push(input),
        }
        self
    }

    fn put_invisible(&mut self, group: GroupId, p: FourVector) -> &mut Self {
        match self.invisible_inputs.iter_mut().find(|(g, _)| *g == group) {
            Some(stored) => stored.1 = p,
            None => self.invisible_inputs.push((group, p)),
        }
        self
    }

    /// Objects of `group`, starting an empty list if there is none.
    fn objects_mut(&mut self, group: GroupId) -> &mut Vec<CombinatoricObject> {
        let inputs = &mut self.combinatoric_inputs;
        let index = inputs
            .iter()
            .position(|(g, _)| *g == group)
            .unwrap_or_else(|| {
                inputs.push((group, Vec::new()));
                inputs.len() - 1
            });
        &mut inputs[index].1
    }
}

/// Reusable per-thread scratch memory for high-throughput [`LabTree`] evaluation
/// without repeated template cloning or per-trial combinatoric heap allocations.
///
/// Construct with [`LabTree::new_workspace`] and pass to [`LabTree::analyze_with`].
#[derive(Debug, Clone)]
pub struct EngineWorkspace {
    tree_uid: u64,
    store: StateStore,
    input_buffers: Vec<Vec<StateId>>,
    reconstruction: ReconstructionBuffers,
}

impl EngineWorkspace {
    fn reset_for(&mut self, tree: &LabTree) {
        if self.tree_uid == tree.tree_uid {
            self.store.reset_from_template(&tree.template_states);
        } else {
            self.tree_uid = tree.tree_uid;
            self.store = tree.template_states.clone();
        }
    }
}

/// Options controlling trace detail in [`LabTree::analyze_traced`] and
/// [`LabTree::analyze_with_override`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct EngineTraceOptions {
    /// If `true`, record nested jigsaw evaluations inside every combinatoric
    /// search trial; if `false` (default), record all candidates of top-level
    /// combinatoric jigsaws plus the winning nested jigsaw executions.
    pub include_nested_trials: bool,
}

impl EngineTraceOptions {
    /// Creates default trace options (`include_nested_trials = false`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            include_nested_trials: false,
        }
    }

    /// Sets whether nested jigsaw evaluations are recorded for every outer combinatoric trial.
    #[inline]
    #[must_use]
    pub const fn with_nested_trials(mut self, include: bool) -> Self {
        self.include_nested_trials = include;
        self
    }
}

/// Snapshot of a single frame in an [`EngineTrace`], including lab momentum and
/// per-edge boost `(beta, gamma)` from its parent.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct FrameTraceNode {
    /// Frame identifier.
    pub id: FrameId,
    /// Frame name.
    pub name: String,
    /// Display title.
    pub title: String,
    /// Frame kind.
    pub kind: FrameKind,
    /// Parent frame (`None` for Lab).
    pub parent: Option<FrameId>,
    /// Active child frames (post-assembly for `SelfAssembling`).
    pub children: Vec<FrameId>,
    /// Production frame in which [`Self::p_in_prod`] is stored.
    pub prod_frame: FrameId,
    /// `true` if dynamically generated during `SelfAssembling` clustering.
    pub is_generated: bool,
    /// Stored four-vector in [`Self::prod_frame`].
    pub p_in_prod: FourVector,
    /// Four-vector boosted back into the laboratory frame.
    pub p_in_lab: FourVector,
    /// Invariant mass of [`Self::p_in_prod`].
    pub mass: f64,
    /// Velocity boost vector of this frame in its parent's rest frame
    /// (`GetBoostInParentFrame`).
    pub boost_from_parent: Vec3,
    /// Lorentz factor `gamma` of this frame in its parent's rest frame
    /// (`GetGammaInParentFrame`).
    pub gamma_from_parent: f64,
    /// Reconstructed rational electric charge.
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
}

/// Complete "inside-the-box" execution trace of a general [`LabTree`] solve.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct EngineTrace {
    /// Top-level jigsaw execution order.
    pub execution_order: Vec<JigsawId>,
    /// Recorded combinatoric jigsaw searches, candidates, and metrics.
    pub combinatoric_jigsaws: Vec<CombinatoricJigsawTrace>,
    /// Recorded invisible jigsaw evaluations and split branches.
    pub invisible_jigsaws: Vec<InvisibleJigsawTrace>,
    /// Full reconstructed frame tree (including dynamically generated
    /// self-assembled nodes) with per-edge boosts and lab four-vectors.
    pub frames: Vec<FrameTraceNode>,
}

impl EngineTrace {
    /// Serializes this trace as a compact JSON string.
    #[cfg(feature = "serde")]
    pub fn to_json_string(&self) -> Result<String, RjrError> {
        serde_json::to_string(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize EngineTrace: {e}"),
        })
    }

    /// Serializes this trace as a pretty-printed JSON string.
    #[cfg(feature = "serde")]
    pub fn to_json_pretty(&self) -> Result<String, RjrError> {
        serde_json::to_string_pretty(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize EngineTrace: {e}"),
        })
    }
}

impl LabTree {
    /// Creates a reusable [`EngineWorkspace`] pre-sized for this tree.
    pub fn new_workspace(&self) -> EngineWorkspace {
        EngineWorkspace {
            tree_uid: self.tree_uid,
            store: self.template_states.clone(),
            input_buffers: Vec::new(),
            reconstruction: ReconstructionBuffers::default(),
        }
    }

    /// Analyzes a single event, returning the reconstructed [`SolvedTree`].
    pub fn analyze(&self, event: &EventData) -> Result<SolvedTree, RjrError> {
        let mut ws = self.new_workspace();
        self.analyze_with(&mut ws, event)
    }

    /// Analyzes a single event using a reusable [`EngineWorkspace`], avoiding
    /// repeated template cloning and per-trial combinatoric heap allocations.
    pub fn analyze_with(
        &self,
        ws: &mut EngineWorkspace,
        event: &EventData,
    ) -> Result<SolvedTree, RjrError> {
        self.analyze_internal(ws, event, &[], None)
    }

    /// Analyzes a single event and returns both the [`SolvedTree`] and a full
    /// [`EngineTrace`] recording combinatoric candidates, invisible splits, and
    /// per-edge frame boosts.
    pub fn analyze_traced(
        &self,
        event: &EventData,
        options: EngineTraceOptions,
    ) -> Result<(SolvedTree, EngineTrace), RjrError> {
        let mut ws = self.new_workspace();
        self.analyze_traced_with(&mut ws, event, options)
    }

    /// Analyzes a single event with tracing using a reusable [`EngineWorkspace`].
    pub fn analyze_traced_with(
        &self,
        ws: &mut EngineWorkspace,
        event: &EventData,
        options: EngineTraceOptions,
    ) -> Result<(SolvedTree, EngineTrace), RjrError> {
        self.analyze_with_override_in(ws, event, &[], options)
    }

    /// Analyzes a single event while overriding one or more combinatoric jigsaws
    /// to specified base-`k` assignment codes and re-solving all downstream
    /// jigsaws and frames.
    pub fn analyze_with_override(
        &self,
        event: &EventData,
        overrides: &[JigsawOverride],
        options: EngineTraceOptions,
    ) -> Result<(SolvedTree, EngineTrace), RjrError> {
        let mut ws = self.new_workspace();
        self.analyze_with_override_in(&mut ws, event, overrides, options)
    }

    /// Analyzes a single event with overrides and tracing using a reusable [`EngineWorkspace`].
    pub fn analyze_with_override_in(
        &self,
        ws: &mut EngineWorkspace,
        event: &EventData,
        overrides: &[JigsawOverride],
        options: EngineTraceOptions,
    ) -> Result<(SolvedTree, EngineTrace), RjrError> {
        for ov in overrides {
            let j = self.jigsaw(ov.jigsaw)?;
            if !j.is_combinatoric() {
                return Err(invalid_override(format!(
                    "jigsaw '{}' is not a combinatoric jigsaw",
                    j.name()
                )));
            }
        }

        let mut sink = JigsawTraceSink {
            include_nested_trials: options.include_nested_trials,
            ..JigsawTraceSink::default()
        };
        let solved = self.analyze_internal(ws, event, overrides, Some(&mut sink))?;
        let frames = solved
            .frames()
            .iter()
            .map(|sf| {
                let (boost_from_parent, gamma_from_parent) = solved.edge_boost(sf.id)?;
                Ok(FrameTraceNode {
                    id: sf.id,
                    name: sf.name.clone(),
                    title: sf.title.clone(),
                    kind: sf.kind,
                    parent: sf.parent,
                    children: sf.children.clone(),
                    prod_frame: sf.prod_frame,
                    is_generated: sf.is_generated,
                    p_in_prod: sf.p_in_prod,
                    p_in_lab: solved.four_vector(sf.id)?,
                    mass: sf.p_in_prod.m(),
                    boost_from_parent,
                    gamma_from_parent,
                    charge: sf.charge,
                })
            })
            .collect::<Result<_, RjrError>>()?;
        let trace = EngineTrace {
            execution_order: self.execution_order.clone(),
            combinatoric_jigsaws: sink.combinatoric_traces,
            invisible_jigsaws: sink.invisible_traces,
            frames,
        };
        Ok((solved, trace))
    }

    /// Analyzes a slice of events serially using a single reused [`EngineWorkspace`].
    ///
    /// # Errors
    /// Returns the first failing event's error annotated with [`RjrError::in_event`].
    pub fn analyze_batch(&self, events: &[EventData]) -> Result<Vec<SolvedTree>, RjrError> {
        let mut ws = self.new_workspace();
        events
            .iter()
            .enumerate()
            .map(|event| self.analyze_in_batch(&mut ws, event))
            .collect()
    }

    /// Analyzes a slice of events serially, collecting per-event results without
    /// aborting the batch on bad events. Errors are annotated with [`RjrError::in_event`].
    pub fn analyze_batch_lenient(&self, events: &[EventData]) -> Vec<Result<SolvedTree, RjrError>> {
        let mut ws = self.new_workspace();
        events
            .iter()
            .enumerate()
            .map(|event| self.analyze_in_batch(&mut ws, event))
            .collect()
    }

    /// Analyzes a slice of events in parallel using Rayon with one [`EngineWorkspace`]
    /// per worker thread and **deterministic lowest-index error reporting** via
    /// [`RjrError::in_event`].
    #[cfg(feature = "rayon")]
    pub fn analyze_batch_par(&self, events: &[EventData]) -> Result<Vec<SolvedTree>, RjrError> {
        self.analyze_batch_par_lenient(events).into_iter().collect()
    }

    /// Analyzes a slice of events in parallel using Rayon, returning every event's
    /// individual `Result` (errors annotated with [`RjrError::in_event`]).
    #[cfg(feature = "rayon")]
    pub fn analyze_batch_par_lenient(
        &self,
        events: &[EventData],
    ) -> Vec<Result<SolvedTree, RjrError>> {
        events
            .par_iter()
            .enumerate()
            .map_init(
                || self.new_workspace(),
                |ws, event| self.analyze_in_batch(ws, event),
            )
            .collect()
    }

    fn analyze_in_batch(
        &self,
        ws: &mut EngineWorkspace,
        (index, event): (usize, &EventData),
    ) -> Result<SolvedTree, RjrError> {
        self.analyze_with(ws, event).map_err(|e| e.in_event(index))
    }

    fn analyze_internal(
        &self,
        ws: &mut EngineWorkspace,
        event: &EventData,
        overrides: &[JigsawOverride],
        trace: Option<&mut JigsawTraceSink>,
    ) -> Result<SolvedTree, RjrError> {
        self.validate_event(event)?;
        ws.reset_for(self);
        let group_element_states = self.fill_states(&mut ws.store, event)?;

        // Execute top-level jigsaws in scheduled order (LabRecoFrame.cc:271-279).
        let mut executor = Executor {
            frames: &self.frames,
            jigsaws: &self.jigsaws,
            overrides,
            max_trials: self.max_combinatoric_trials,
            store: &mut ws.store,
            input_buffers: &mut ws.input_buffers,
            trace,
            outer_trial_code: None,
        };
        for &jid in &self.execution_order {
            executor.execute(jid)?;
        }

        let frames = reconstruct_tree(self, &mut ws.store, &mut ws.reconstruction)?;

        let mut group_element_frames = Vec::with_capacity(self.groups.len());
        let mut group_frame_elements = Vec::with_capacity(self.groups.len());
        for (g, elements) in self.groups.iter().zip(&group_element_states) {
            let mut element_frames = vec![None; elements.len()];
            let mut frame_elements = Vec::with_capacity(g.frames().len());
            for &frame in g.frames() {
                let state = g
                    .get_child_state_for_frame(frame, &ws.store)
                    .expect("every grouped frame has its own state");
                let indices: Vec<usize> = ws
                    .store
                    .get(state)
                    .elements
                    .iter()
                    .filter_map(|&element| ws.store.get(element).source_index)
                    .collect();
                for &i in &indices {
                    element_frames[i] = Some(frame);
                }
                frame_elements.push((frame, indices));
            }
            group_element_frames.push(element_frames);
            group_frame_elements.push(frame_elements);
        }

        Ok(SolvedTree {
            lab_frame: self.lab_frame,
            frames,
            group_element_states,
            group_element_frames,
            group_frame_elements,
        })
    }

    /// Checks that the inputs are finite and belong to suitable frames and groups.
    fn validate_event(&self, event: &EventData) -> Result<(), RjrError> {
        for &(frame, p, _) in &event.visible_inputs {
            let f = self.frame(frame)?;
            ensure_input(f.kind().is_visible(), || {
                format!(
                    "set_visible target '{}' ({:?}) is not a Visible frame",
                    f.name(),
                    f.kind()
                )
            })?;
            ensure_input(f.group().is_none(), || {
                format!(
                    "frame '{}' belongs to a CombinatoricGroup; pass its inputs via the group rather than set_visible",
                    f.name()
                )
            })?;
            ensure_input(p.is_finite(), || {
                format!("non-finite visible four-vector for frame '{}'", f.name())
            })?;
        }
        for (group, objects) in &event.combinatoric_inputs {
            let g = self.group(*group)?;
            ensure_input(g.as_combinatoric().is_some(), || {
                format!("group '{}' is not a combinatoric group", g.name())
            })?;
            for (idx, object) in objects.iter().enumerate() {
                ensure_input(object.p.is_finite(), || {
                    format!(
                        "non-finite four-vector at index {idx} in combinatoric group '{}'",
                        g.name()
                    )
                })?;
            }
        }
        for &(group, p) in &event.invisible_inputs {
            let g = self.group(group)?;
            ensure_input(g.as_invisible().is_some(), || {
                format!("group '{}' is not an invisible group", g.name())
            })?;
            ensure_input(p.is_finite(), || {
                format!("non-finite four-vector for invisible group '{}'", g.name())
            })?;
        }
        Ok(())
    }

    /// Stores the inputs in the states of ungrouped visible frames, which must all
    /// be supplied, and in the root states of the groups, in tree order
    /// (`LabRecoFrame.cc:262-270`). Returns the object states of each group.
    fn fill_states(
        &self,
        store: &mut StateStore,
        event: &EventData,
    ) -> Result<Vec<Vec<StateId>>, RjrError> {
        for &sid in &self.ungrouped_visible_states {
            let frame = store.get(sid).frames[0];
            let input = event.visible_inputs.iter().find(|(f, ..)| *f == frame);
            let &(_, p, charge) = input.ok_or_else(|| {
                invalid_input(format!(
                    "missing input for ungrouped visible frame '{}' (supply FourVector::ZERO explicitly if empty)",
                    self.frames[frame.0].name
                ))
            })?;
            store.set_four_vector(sid, p);
            if let Some(charge) = charge {
                store.get_mut(sid).charge = charge;
            }
        }

        let mut element_states = vec![Vec::new(); self.groups.len()];
        for &g_idx in &self.tree_group_order {
            let group = GroupId(g_idx);
            let root = self.groups[g_idx]
                .parent_state()
                .expect("every group of a built tree has a root state");
            match &self.groups[g_idx] {
                Group::Combinatoric(_) => {
                    let input = event.combinatoric_inputs.iter().find(|(g, _)| *g == group);
                    let objects = input.map_or(&[][..], |(_, objects)| objects);
                    element_states[g_idx] = objects
                        .iter()
                        .enumerate()
                        .map(|(idx, object)| store.allocate_element(group, idx, object))
                        .collect();
                    store.get_mut(root).add_elements(&element_states[g_idx]);
                }
                Group::Invisible(_) => {
                    let input = event.invisible_inputs.iter().find(|(g, _)| *g == group);
                    let p = input.map_or(FourVector::ZERO, |&(_, p)| p);
                    store.set_four_vector(root, p);
                }
            }
        }
        Ok(element_states)
    }
}
