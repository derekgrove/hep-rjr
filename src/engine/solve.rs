//! Event inputs, reusable [`EngineWorkspace`], serial/parallel batch solving,
//! solved tree queries, phase-by-phase engine tracing, combinatoric candidate
//! overrides, and prebuilt ISR-recoil (`JetsLeps_ISR` and `Leps_ISR`) factory builders.

#[cfg(feature = "rayon")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::execute::{Executor, JigsawTraceSink};
use crate::engine::frame::{FrameId, FrameKind, LabTree, SolvedFrame, TreeBuilder};
use crate::engine::group::{Group, GroupId};
use crate::engine::jigsaw::{
    CombinatoricJigsawTrace, CombinatoricObject, InvisibleJigsawTrace, JigsawId, JigsawOverride,
};
use crate::engine::query::{
    query_boost_four_vector, query_charge, query_cos_decay_angle, query_decay_plane_normal,
    query_delta_phi_boost_visible, query_delta_phi_decay_angle, query_delta_phi_decay_planes,
    query_delta_phi_decay_visible, query_delta_phi_invisible, query_delta_phi_visible, query_depth,
    query_descendants, query_four_vector_in, query_frame_at_depth, query_frame_depth,
    query_invisible_four_vector_in, query_sibling_frame, query_sum_invisible_momentum,
    query_sum_visible_momentum, query_transverse_four_vector, query_visible_four_vector_in,
    query_visible_shape,
};
use crate::engine::reconstruct::reconstruct_tree_with;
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
        for (_, items) in &mut self.combinatoric_inputs {
            items.clear();
        }
        self.combinatoric_inputs.clear();
        self.invisible_inputs.clear();
        self
    }

    /// Sets the lab-frame four-vector of an ungrouped visible frame, preserving
    /// any static charge configured via [`TreeBuilder::set_visible_charge`].
    pub fn set_visible(&mut self, frame: FrameId, p: FourVector) -> &mut Self {
        if let Some(entry) = self.visible_inputs.iter_mut().find(|(f, _, _)| *f == frame) {
            entry.1 = p;
            entry.2 = None;
        } else {
            self.visible_inputs.push((frame, p, None));
        }
        self
    }

    /// Sets the lab-frame four-vector and electric charge of an ungrouped visible
    /// frame (accepts `i32` or [`Charge`]).
    pub fn set_visible_with_charge(
        &mut self,
        frame: FrameId,
        p: FourVector,
        charge: impl Into<Charge>,
    ) -> &mut Self {
        let q = Some(charge.into());
        if let Some(entry) = self.visible_inputs.iter_mut().find(|(f, _, _)| *f == frame) {
            entry.1 = p;
            entry.2 = q;
        } else {
            self.visible_inputs.push((frame, p, q));
        }
        self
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
        let obj = CombinatoricObject::with_charge_and_tags(p, charge, tags);
        if let Some((_, list)) = self
            .combinatoric_inputs
            .iter_mut()
            .find(|(g, _)| *g == group)
        {
            list.push(obj);
        } else {
            self.combinatoric_inputs.push((group, vec![obj]));
        }
        self
    }

    /// Replaces the lab-frame four-vectors of a combinatoric group (neutral, untagged).
    pub fn set_combinatoric(&mut self, group: GroupId, vectors: &[FourVector]) -> &mut Self {
        let items: Vec<CombinatoricObject> = vectors
            .iter()
            .map(|&v| CombinatoricObject::new(v))
            .collect();
        if let Some((_, list)) = self
            .combinatoric_inputs
            .iter_mut()
            .find(|(g, _)| *g == group)
        {
            *list = items;
        } else {
            self.combinatoric_inputs.push((group, items));
        }
        self
    }

    /// Replaces the objects of a combinatoric group with explicit [`CombinatoricObject`]s.
    pub fn set_combinatoric_objects(
        &mut self,
        group: GroupId,
        objects: &[CombinatoricObject],
    ) -> &mut Self {
        if let Some((_, list)) = self
            .combinatoric_inputs
            .iter_mut()
            .find(|(g, _)| *g == group)
        {
            list.clear();
            list.extend_from_slice(objects);
        } else {
            self.combinatoric_inputs.push((group, objects.to_vec()));
        }
        self
    }

    /// Sets an invisible group's missing three-momentum (mass `0`, matching
    /// `InvisibleGroup::SetLabFrameThreeVector` after `ClearEvent`).
    pub fn set_invisible_met(&mut self, group: GroupId, met: Vec3) -> &mut Self {
        let p = FourVector::from_vect_m(met, 0.0);
        self.set_invisible_four_vector(group, p)
    }

    /// Sets an invisible group's lab-frame four-vector
    /// (`InvisibleGroup::SetLabFrameFourVector`, clamping mass to `>= 0`).
    pub fn set_invisible_four_vector(&mut self, group: GroupId, p: FourVector) -> &mut Self {
        let clamped = p.state_clamped();
        if let Some(entry) = self.invisible_inputs.iter_mut().find(|(g, _)| *g == group) {
            entry.1 = clamped;
        } else {
            self.invisible_inputs.push((group, clamped));
        }
        self
    }

    /// Updates an invisible group's mass while preserving its spatial momentum
    /// (`InvisibleGroup::SetMass`).
    pub fn set_invisible_mass(&mut self, group: GroupId, mass: f64) -> &mut Self {
        let m = clamp_nonneg(mass);
        if let Some(entry) = self.invisible_inputs.iter_mut().find(|(g, _)| *g == group) {
            entry.1 = FourVector::from_vect_m(entry.1.vect(), m);
        } else {
            self.invisible_inputs
                .push((group, FourVector::from_vect_m(Vec3::ZERO, m)));
        }
        self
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
    active_child_states: Vec<Vec<Vec<StateId>>>,
    assembled: Vec<bool>,
    input_buffers: Vec<Vec<StateId>>,
}

impl EngineWorkspace {
    fn for_tree(tree: &LabTree) -> Self {
        let active_child_states = tree.frames.iter().map(|f| f.child_states.clone()).collect();
        Self {
            tree_uid: tree.tree_uid,
            store: tree.template_states.clone(),
            active_child_states,
            assembled: vec![false; tree.frames.len()],
            input_buffers: Vec::new(),
        }
    }

    fn reset_for(&mut self, tree: &LabTree) {
        if self.tree_uid == tree.tree_uid {
            self.store.reset_from_template(&tree.template_states);
        } else {
            self.tree_uid = tree.tree_uid;
            self.store = tree.template_states.clone();
            self.active_child_states = tree.frames.iter().map(|f| f.child_states.clone()).collect();
            self.assembled.clear();
            self.assembled.resize(tree.frames.len(), false);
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

/// Result of analyzing one event with a [`LabTree`], supporting arbitrary-frame
/// LCA four-vector queries, transverse projections, decay angles, per-edge
/// boosts, and combinatoric element assignments.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SolvedTree {
    lab_frame: FrameId,
    frames: Vec<SolvedFrame>,
    group_element_states: Vec<Vec<StateId>>,
    group_element_frames: Vec<Vec<Option<FrameId>>>,
    group_frame_elements: Vec<Vec<(FrameId, Vec<usize>)>>,
}

impl SolvedTree {
    /// Returns the root laboratory frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> FrameId {
        self.lab_frame
    }

    /// Returns all reconstructed frames (static frames followed by any
    /// dynamically generated self-assembled frames).
    #[inline]
    pub fn frames(&self) -> &[SolvedFrame] {
        &self.frames
    }

    /// Returns the [`SolvedFrame`] metadata for `id`.
    pub fn frame(&self, id: FrameId) -> Result<&SolvedFrame, RjrError> {
        self.frames
            .get(id.0)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    /// Looks up a reconstructed frame (static or generated) by name.
    pub fn frame_by_name(&self, name: &str) -> Option<FrameId> {
        self.frames.iter().find(|f| f.name == name).map(|f| f.id)
    }

    /// Returns the four-vector of `frame` in the laboratory frame
    /// (`RestFrame::GetFourVector()`).
    pub fn four_vector(&self, frame: FrameId) -> Result<FourVector, RjrError> {
        query_four_vector_in(&self.frames, frame, self.lab_frame)
    }

    /// Returns the four-vector of `frame` evaluated in the rest frame of
    /// `ref_frame` via the exact LCA bare-boost chain (`RestFrame::GetFourVector(ref_frame)`).
    pub fn four_vector_in(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        query_four_vector_in(&self.frames, frame, ref_frame)
    }

    /// Boosts an arbitrary four-vector `p` defined in `from_frame` into `to_frame`
    /// (`RestFrame::GetFourVector(P, def_frame)`).
    pub fn boost_four_vector(
        &self,
        p: FourVector,
        from_frame: FrameId,
        to_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        query_boost_four_vector(&self.frames, p, from_frame, to_frame)
    }

    /// Returns the four-vector of all visible descendants of `frame` evaluated in
    /// the laboratory frame (`RestFrame::GetVisibleFourVector()`).
    pub fn visible_four_vector(&self, frame: FrameId) -> Result<FourVector, RjrError> {
        query_visible_four_vector_in(&self.frames, frame, self.lab_frame)
    }

    /// Returns the four-vector of all visible descendants of `frame` evaluated in
    /// `ref_frame` (`RestFrame::GetVisibleFourVector(ref_frame)`).
    pub fn visible_four_vector_in(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        query_visible_four_vector_in(&self.frames, frame, ref_frame)
    }

    /// Returns the four-vector of all invisible descendants of `frame` evaluated
    /// in the laboratory frame (`RestFrame::GetInvisibleFourVector()`).
    pub fn invisible_four_vector(&self, frame: FrameId) -> Result<FourVector, RjrError> {
        query_invisible_four_vector_in(&self.frames, frame, self.lab_frame)
    }

    /// Returns the four-vector of all invisible descendants of `frame` evaluated
    /// in `ref_frame` (`RestFrame::GetInvisibleFourVector(ref_frame)`).
    pub fn invisible_four_vector_in(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        query_invisible_four_vector_in(&self.frames, frame, ref_frame)
    }

    /// Returns the invariant mass of `frame` from its stored production-frame
    /// four-vector (`RestFrame::GetMass()`).
    pub fn mass(&self, frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.frame(frame)?.p_in_prod.m())
    }

    /// Returns the reconstructed rational electric [`Charge`] of `frame`
    /// (`RestFrame::GetCharge()`, summing visible descendants for composite frames).
    pub fn charge(&self, frame: FrameId) -> Result<Charge, RjrError> {
        query_charge(&self.frames, frame)
    }

    /// Returns the energy of `frame` in `ref_frame` (`RestFrame::GetEnergy`).
    pub fn energy_in(&self, frame: FrameId, ref_frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.four_vector_in(frame, ref_frame)?.e)
    }

    /// Returns the momentum magnitude of `frame` in `ref_frame` (`RestFrame::GetMomentum`).
    pub fn momentum_in(&self, frame: FrameId, ref_frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.four_vector_in(frame, ref_frame)?.p())
    }

    /// Returns the velocity boost of `frame` in its parent's rest frame
    /// (`RestFrame::GetBoostInParentFrame`, `Vec3::ZERO` for Lab).
    pub fn boost_in_parent(&self, frame: FrameId) -> Result<Vec3, RjrError> {
        let sf = self.frame(frame)?;
        if sf.parent.is_none() {
            Ok(Vec3::ZERO)
        } else {
            Ok(-sf.parent_boost)
        }
    }

    /// Returns the Lorentz factor `gamma` of `frame` in its parent's rest frame
    /// (`RestFrame::GetGammaInParentFrame`, `RestFrame.cc:901-910`).
    pub fn gamma_in_parent(&self, frame: FrameId) -> Result<f64, RjrError> {
        let vbeta = self.boost_in_parent(frame)?;
        let beta = vbeta.mag().min(1.0);
        Ok(1.0 / (1.0 - beta * beta).sqrt())
    }

    /// Returns `(boost_in_parent, gamma_in_parent)` for the tree edge entering `frame`.
    pub fn edge_boost(&self, frame: FrameId) -> Result<(Vec3, f64), RjrError> {
        let vbeta = self.boost_in_parent(frame)?;
        let beta = vbeta.mag().min(1.0);
        Ok((vbeta, 1.0 / (1.0 - beta * beta).sqrt()))
    }

    /// Wigner-free parallel-then-perpendicular transverse four-vector of `frame`
    /// evaluated in `ref_frame` with transverse plane perpendicular to `axis`
    /// defined in `axis_frame` (`RestFrame::GetTransverseFourVector`).
    pub fn transverse_four_vector(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
        axis_frame: FrameId,
        axis: Vec3,
    ) -> Result<FourVector, RjrError> {
        query_transverse_four_vector(
            &self.frames,
            self.lab_frame,
            frame,
            ref_frame,
            axis_frame,
            axis,
        )
    }

    /// Wigner-free transverse invariant mass of `frame` evaluated in `ref_frame`
    /// perpendicular to `axis` defined in `axis_frame`
    /// (`GetTransverseFourVector().M()`).
    pub fn transverse_mass(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
        axis_frame: FrameId,
        axis: Vec3,
    ) -> Result<f64, RjrError> {
        Ok(self
            .transverse_four_vector(frame, ref_frame, axis_frame, axis)?
            .m())
    }

    /// Wigner-free transverse momentum magnitude of `frame` evaluated in `ref_frame`
    /// perpendicular to `axis` defined in `axis_frame`
    /// (`RestFrame::GetTransverseMomentum`).
    pub fn transverse_momentum(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
        axis_frame: FrameId,
        axis: Vec3,
    ) -> Result<f64, RjrError> {
        Ok(self
            .transverse_four_vector(frame, ref_frame, axis_frame, axis)?
            .vect()
            .mag())
    }

    /// Cosine of `frame`'s decay angle using [`Vec3::Z_AXIS`] as the lab axis
    /// (`RestFrame::GetCosDecayAngle`).
    pub fn cos_decay_angle(&self, frame: FrameId, child: Option<FrameId>) -> Result<f64, RjrError> {
        query_cos_decay_angle(&self.frames, self.lab_frame, frame, child, Vec3::Z_AXIS)
    }

    /// Cosine of `frame`'s decay angle with a custom lab reference axis.
    pub fn cos_decay_angle_with_axis(
        &self,
        frame: FrameId,
        child: Option<FrameId>,
        lab_axis: Vec3,
    ) -> Result<f64, RjrError> {
        query_cos_decay_angle(&self.frames, self.lab_frame, frame, child, lab_axis)
    }

    /// Unit normal vector to `frame`'s decay plane (`RestFrame::GetDecayPlaneNormalVector`).
    pub fn decay_plane_normal(
        &self,
        frame: FrameId,
        child: Option<FrameId>,
        lab_axis: Vec3,
    ) -> Result<Vec3, RjrError> {
        query_decay_plane_normal(&self.frames, self.lab_frame, frame, child, lab_axis)
    }

    /// Azimuthal angle in `[0, 2*pi)` between the decay planes of `frame` and
    /// `other` (`RestFrame::GetDeltaPhiDecayPlanes`).
    pub fn delta_phi_decay_planes(
        &self,
        frame: FrameId,
        other: FrameId,
        lab_axis: Vec3,
    ) -> Result<f64, RjrError> {
        query_delta_phi_decay_planes(&self.frames, self.lab_frame, frame, other, lab_axis)
    }

    /// Azimuthal decay angle between `frame`'s transverse boost and its first
    /// child in the plane perpendicular to `axis` defined in `ref_frame`
    /// (`RestFrame::GetDeltaPhiDecayAngle`).
    pub fn delta_phi_decay_angle(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        query_delta_phi_decay_angle(&self.frames, self.lab_frame, frame, axis, ref_frame)
    }

    /// Azimuthal angle between `frame`'s transverse boost and its visible
    /// descendants in the plane perpendicular to `axis` defined in `ref_frame`
    /// (`RestFrame::GetDeltaPhiBoostVisible`).
    pub fn delta_phi_boost_visible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        query_delta_phi_boost_visible(&self.frames, frame, axis, ref_frame)
    }

    /// Azimuthal angle between `frame`'s first child and its visible descendants
    /// (`RestFrame::GetDeltaPhiDecayVisible`).
    pub fn delta_phi_decay_visible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        query_delta_phi_decay_visible(&self.frames, frame, axis, ref_frame)
    }

    /// Azimuthal angle between the visible descendants of `frame`'s two children
    /// (`RestFrame::GetDeltaPhiVisible`).
    pub fn delta_phi_visible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        query_delta_phi_visible(&self.frames, frame, axis, ref_frame)
    }

    /// Azimuthal angle between the invisible descendants of `frame`'s two children
    /// in `frame`'s transverse rest frame perpendicular to `axis`.
    pub fn delta_phi_invisible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        query_delta_phi_invisible(&self.frames, frame, axis, ref_frame)
    }

    /// Visible shape observable (`RestFrame::GetVisibleShape`).
    pub fn visible_shape(&self, frame: FrameId) -> Result<f64, RjrError> {
        query_visible_shape(&self.frames, frame)
    }

    /// Scalar sum of child visible momenta in `frame` (`RestFrame::GetSumVisibleMomentum`).
    pub fn sum_visible_momentum(&self, frame: FrameId) -> Result<f64, RjrError> {
        query_sum_visible_momentum(&self.frames, frame)
    }

    /// Scalar sum of child invisible momenta in `frame` (`RestFrame::GetSumInvisibleMomentum`).
    pub fn sum_invisible_momentum(&self, frame: FrameId) -> Result<f64, RjrError> {
        query_sum_invisible_momentum(&self.frames, frame)
    }

    /// Depth of `frame` below the root lab frame (`0` for `lab_frame`).
    pub fn depth(&self, frame: FrameId) -> Result<usize, RjrError> {
        query_depth(&self.frames, frame)
    }

    /// Relative depth of `descendant` beneath `ancestor` (`RestFrame::GetFrameDepth`),
    /// returning `Some(0)` when equal, `Some(d)` when `descendant` is `d` edges
    /// below `ancestor`, or `None` when not a descendant.
    pub fn frame_depth(
        &self,
        ancestor: FrameId,
        descendant: FrameId,
    ) -> Result<Option<usize>, RjrError> {
        query_frame_depth(&self.frames, ancestor, descendant)
    }

    /// Returns the frame at `depth` edges below `ancestor` along the path toward
    /// `target` (`RestFrame::GetFrameAtDepth`).
    pub fn frame_at_depth(
        &self,
        ancestor: FrameId,
        depth: usize,
        target: FrameId,
    ) -> Result<Option<FrameId>, RjrError> {
        query_frame_at_depth(&self.frames, ancestor, depth, target)
    }

    /// Returns the first sibling frame of `frame` (`RestFrame::GetSiblingFrame`).
    pub fn sibling_frame(&self, frame: FrameId) -> Result<Option<FrameId>, RjrError> {
        query_sibling_frame(&self.frames, frame)
    }

    /// Returns all frames in the reconstructed subtree rooted at `frame` in
    /// depth-first pre-order (`RestFrame::GetListFrames`).
    pub fn descendant_frames(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        query_descendants(&self.frames, frame, None)
    }

    /// Returns all [`FrameKind::Visible`] frames in the reconstructed subtree
    /// rooted at `frame` (`RestFrame::GetListVisibleFrames`).
    pub fn visible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        query_descendants(&self.frames, frame, Some(FrameKind::Visible))
    }

    /// Returns all [`FrameKind::Invisible`] frames in the reconstructed subtree
    /// rooted at `frame` (`RestFrame::GetListInvisibleFrames`).
    pub fn invisible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        query_descendants(&self.frames, frame, Some(FrameKind::Invisible))
    }

    /// Returns the visible leaf [`FrameId`] to which input object `element_index`
    /// of combinatoric group `group` was assigned (`CombinatoricGroup::GetFrame`).
    pub fn element_frame(
        &self,
        group: GroupId,
        element_index: usize,
    ) -> Result<Option<FrameId>, RjrError> {
        let frames = self
            .group_element_frames
            .get(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        Ok(frames.get(element_index).copied().flatten())
    }

    /// Returns the original input indices (in insertion order) assigned to
    /// `frame` within combinatoric group `group`.
    pub fn frame_elements(&self, group: GroupId, frame: FrameId) -> Result<Vec<usize>, RjrError> {
        let entries = self
            .group_frame_elements
            .get(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        Ok(entries
            .iter()
            .find(|(f, _)| *f == frame)
            .map_or_else(Vec::new, |(_, idxs)| idxs.clone()))
    }

    /// Returns the dynamically generated visible [`FrameId`] inside an assembled
    /// `SelfAssembling` subtree `sa_frame` corresponding to `element_index` of
    /// combinatoric group `group` (`SelfAssemblingRecoFrame::GetFrame`).
    pub fn assembled_element_frame(
        &self,
        sa_frame: FrameId,
        group: GroupId,
        element_index: usize,
    ) -> Result<Option<FrameId>, RjrError> {
        if sa_frame.0 >= self.frames.len() {
            return Err(RjrError::UnknownFrame { id: sa_frame.0 });
        }
        let elems = self
            .group_element_states
            .get(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        let Some(&elem_sid) = elems.get(element_index) else {
            return Ok(None);
        };
        Ok(find_generated_element_frame(
            &self.frames,
            sa_frame,
            elem_sid,
        ))
    }
}

fn find_generated_element_frame(
    frames: &[SolvedFrame],
    node: FrameId,
    elem_sid: StateId,
) -> Option<FrameId> {
    if frames[node.0].source_element_state == Some(elem_sid) {
        return Some(node);
    }
    for &c in &frames[node.0].children {
        if let Some(found) = find_generated_element_frame(frames, c, elem_sid) {
            return Some(found);
        }
    }
    None
}

impl LabTree {
    /// Creates a reusable [`EngineWorkspace`] pre-sized for this tree.
    pub fn new_workspace(&self) -> EngineWorkspace {
        EngineWorkspace::for_tree(self)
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
        let (solved, _) = self.analyze_internal(ws, event, &[], None)?;
        Ok(solved)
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
        let (solved, trace_opt) = self.analyze_internal(ws, event, &[], Some(options))?;
        Ok((solved, trace_opt.expect("trace requested")))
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
            let j = self
                .jigsaws
                .get(ov.jigsaw.0)
                .ok_or(RjrError::UnknownJigsaw { id: ov.jigsaw.0 })?;
            if !j.is_combinatoric() {
                return Err(RjrError::InvalidOverride {
                    message: format!("jigsaw '{}' is not a combinatoric jigsaw", j.name),
                });
            }
        }
        let (solved, trace_opt) = self.analyze_internal(ws, event, overrides, Some(options))?;
        Ok((solved, trace_opt.expect("trace requested")))
    }

    /// Analyzes a slice of events serially using a single reused [`EngineWorkspace`].
    ///
    /// # Errors
    /// Returns the first failing event's error annotated with [`RjrError::in_event`].
    pub fn analyze_batch(&self, events: &[EventData]) -> Result<Vec<SolvedTree>, RjrError> {
        let mut ws = self.new_workspace();
        let mut out = Vec::with_capacity(events.len());
        for (ev_idx, event) in events.iter().enumerate() {
            let solved = self
                .analyze_with(&mut ws, event)
                .map_err(|e| e.in_event(ev_idx))?;
            out.push(solved);
        }
        Ok(out)
    }

    /// Analyzes a slice of events serially, collecting per-event results without
    /// aborting the batch on bad events. Errors are annotated with [`RjrError::in_event`].
    pub fn analyze_batch_lenient(&self, events: &[EventData]) -> Vec<Result<SolvedTree, RjrError>> {
        let mut ws = self.new_workspace();
        events
            .iter()
            .enumerate()
            .map(|(ev_idx, event)| {
                self.analyze_with(&mut ws, event)
                    .map_err(|e| e.in_event(ev_idx))
            })
            .collect()
    }

    /// Analyzes a slice of events in parallel using Rayon with one [`EngineWorkspace`]
    /// per worker thread and **deterministic lowest-index error reporting** via
    /// [`RjrError::in_event`].
    #[cfg(feature = "rayon")]
    pub fn analyze_batch_par(&self, events: &[EventData]) -> Result<Vec<SolvedTree>, RjrError> {
        let results: Vec<Result<SolvedTree, RjrError>> = events
            .par_iter()
            .map_init(|| self.new_workspace(), |ws, ev| self.analyze_with(ws, ev))
            .collect();
        results
            .into_iter()
            .enumerate()
            .map(|(ev_idx, res)| res.map_err(|e| e.in_event(ev_idx)))
            .collect()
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
                |ws, (ev_idx, ev)| self.analyze_with(ws, ev).map_err(|e| e.in_event(ev_idx)),
            )
            .collect()
    }

    fn analyze_internal(
        &self,
        ws: &mut EngineWorkspace,
        event: &EventData,
        overrides: &[JigsawOverride],
        trace_options: Option<EngineTraceOptions>,
    ) -> Result<(SolvedTree, Option<EngineTrace>), RjrError> {
        // Validate input IDs, visible-frame eligibility, and finiteness.
        for &(fid, p, _) in &event.visible_inputs {
            let f = self
                .frames
                .get(fid.0)
                .ok_or(RjrError::UnknownFrame { id: fid.0 })?;
            if !f.kind.is_visible() {
                return Err(RjrError::InvalidInput {
                    message: format!(
                        "set_visible target '{}' ({:?}) is not a Visible frame",
                        f.name, f.kind
                    ),
                });
            }
            if f.group.is_some() {
                return Err(RjrError::InvalidInput {
                    message: format!(
                        "frame '{}' belongs to a CombinatoricGroup; pass its inputs via the group rather than set_visible",
                        f.name
                    ),
                });
            }
            if !p.is_finite() {
                return Err(RjrError::InvalidInput {
                    message: format!("non-finite visible four-vector for frame '{}'", f.name),
                });
            }
        }
        for (gid, items) in &event.combinatoric_inputs {
            let g = self
                .groups
                .get(gid.0)
                .ok_or(RjrError::UnknownGroup { id: gid.0 })?;
            if g.as_combinatoric().is_none() {
                return Err(RjrError::InvalidInput {
                    message: format!("group '{}' is not a combinatoric group", g.name()),
                });
            }
            for (idx, obj) in items.iter().enumerate() {
                if !obj.p.is_finite() {
                    return Err(RjrError::InvalidInput {
                        message: format!(
                            "non-finite four-vector at index {idx} in combinatoric group '{}'",
                            g.name()
                        ),
                    });
                }
            }
        }
        for &(gid, p) in &event.invisible_inputs {
            let g = self
                .groups
                .get(gid.0)
                .ok_or(RjrError::UnknownGroup { id: gid.0 })?;
            if g.as_invisible().is_none() {
                return Err(RjrError::InvalidInput {
                    message: format!("group '{}' is not an invisible group", g.name()),
                });
            }
            if !p.is_finite() {
                return Err(RjrError::InvalidInput {
                    message: format!("non-finite four-vector for invisible group '{}'", g.name()),
                });
            }
        }

        // Reset workspace state store in place from template (zero heap reallocs when warm).
        ws.reset_for(self);

        // 1. Populate ungrouped visible states; every ungrouped visible frame must be explicitly supplied.
        for &sid in &self.ungrouped_visible_states {
            let fid = ws.store.get(sid).frames[0];
            let Some(&(_, p, q_opt)) = event.visible_inputs.iter().find(|(f, _, _)| *f == fid)
            else {
                return Err(RjrError::InvalidInput {
                    message: format!(
                        "missing input for ungrouped visible frame '{}' (supply FourVector::ZERO explicitly if empty)",
                        self.frames[fid.0].name
                    ),
                });
            };
            ws.store.set_four_vector(sid, p);
            if let Some(q) = q_opt {
                ws.store.get_mut(sid).charge = q;
            }
        }

        // 2. Populate groups in tree group order (LabRecoFrame.cc:262-270).
        let mut group_element_states: Vec<Vec<StateId>> = vec![Vec::new(); self.groups.len()];
        for &g_idx in &self.tree_group_order {
            let gid = GroupId(g_idx);
            match &self.groups[g_idx] {
                Group::Combinatoric(cg) => {
                    let parent_sid =
                        cg.parent_state
                            .ok_or_else(|| RjrError::InvalidConfiguration {
                                message: format!(
                                    "combinatoric group '{}' not initialized",
                                    cg.name
                                ),
                            })?;
                    ws.store.get_mut(parent_sid).clear_elements();
                    if let Some((_, items)) =
                        event.combinatoric_inputs.iter().find(|(g, _)| *g == gid)
                    {
                        let mut elems = Vec::with_capacity(items.len());
                        for (idx, obj) in items.iter().enumerate() {
                            // CombinatoricGroup::AddLabFrameFourVector (CombinatoricGroup.cc:158-164):
                            // negative input mass is set to 0 first, then State::SetFourVector.
                            let p = if obj.p.m() < 0.0 {
                                FourVector::from_vect_m(obj.p.vect(), 0.0)
                            } else {
                                obj.p
                            };
                            let elem_sid =
                                ws.store.allocate_element(gid, idx, p, obj.charge, obj.tags);
                            elems.push(elem_sid);
                        }
                        ws.store.get_mut(parent_sid).add_elements(&elems);
                        group_element_states[g_idx] = elems;
                    }
                }
                Group::Invisible(ig) => {
                    let parent_sid =
                        ig.parent_state
                            .ok_or_else(|| RjrError::InvalidConfiguration {
                                message: format!("invisible group '{}' not initialized", ig.name),
                            })?;
                    let lab_p = event
                        .invisible_inputs
                        .iter()
                        .find(|(g, _)| *g == gid)
                        .map_or(FourVector::ZERO, |&(_, p)| p);
                    ws.store.set_four_vector(parent_sid, lab_p);
                }
            }
        }

        // 3. Execute top-level jigsaws in scheduled order (LabRecoFrame.cc:271-279).
        let mut trace_sink = trace_options.map(|options| JigsawTraceSink {
            include_nested_trials: options.include_nested_trials,
            ..JigsawTraceSink::default()
        });
        let mut executor = Executor {
            frames: &self.frames,
            jigsaws: &self.jigsaws,
            overrides,
            max_trials: self.max_combinatoric_trials,
            store: &mut ws.store,
            input_buffers: &mut ws.input_buffers,
            trace: trace_sink.as_mut(),
            outer_trial_code: None,
        };
        for &jid in &self.execution_order {
            executor.execute(jid)?;
        }

        // 4. Recursively reconstruct frames using reusable workspace buffers.
        let solved_frames = reconstruct_tree_with(
            self,
            &mut ws.store,
            &mut ws.active_child_states,
            &mut ws.assembled,
        )?;

        // Extract compact element-assignment maps from ws.store without cloning StateStore.
        let mut group_element_frames: Vec<Vec<Option<FrameId>>> =
            Vec::with_capacity(self.groups.len());
        let mut group_frame_elements: Vec<Vec<(FrameId, Vec<usize>)>> =
            Vec::with_capacity(self.groups.len());

        for (g_idx, g) in self.groups.iter().enumerate() {
            let elem_sids = &group_element_states[g_idx];
            let mut elem_to_frame = Vec::with_capacity(elem_sids.len());
            for &esid in elem_sids {
                let mut found = None;
                for &sid in g.states().iter().rev() {
                    let st = ws.store.get(sid);
                    if st.elements.contains(&esid) {
                        found = st.frames.first().copied();
                        break;
                    }
                }
                elem_to_frame.push(found);
            }
            group_element_frames.push(elem_to_frame);

            let mut per_frame = Vec::new();
            for &fid in g.frames() {
                let mut indices = Vec::new();
                for &sid in g.states().iter().rev() {
                    let st = ws.store.get(sid);
                    if st.is_single_frame(fid) {
                        indices = st
                            .elements
                            .iter()
                            .filter_map(|&esid| ws.store.get(esid).source_index)
                            .collect();
                        break;
                    }
                }
                per_frame.push((fid, indices));
            }
            group_frame_elements.push(per_frame);
        }

        let solved = SolvedTree {
            lab_frame: self.lab_frame,
            frames: solved_frames,
            group_element_states,
            group_element_frames,
            group_frame_elements,
        };

        // 5. Assemble EngineTrace if requested.
        let engine_trace = if let Some(sink) = trace_sink {
            let mut frame_nodes = Vec::with_capacity(solved.frames.len());
            for sf in &solved.frames {
                let p_in_lab = solved.four_vector(sf.id)?;
                let (boost_from_parent, gamma_from_parent) = solved.edge_boost(sf.id)?;
                frame_nodes.push(FrameTraceNode {
                    id: sf.id,
                    name: sf.name.clone(),
                    title: sf.title.clone(),
                    kind: sf.kind,
                    parent: sf.parent,
                    children: sf.children.clone(),
                    prod_frame: sf.prod_frame,
                    is_generated: sf.is_generated,
                    p_in_prod: sf.p_in_prod,
                    p_in_lab,
                    mass: sf.p_in_prod.m(),
                    boost_from_parent,
                    gamma_from_parent,
                    charge: sf.charge,
                });
            }
            Some(EngineTrace {
                execution_order: self.execution_order.clone(),
                combinatoric_jigsaws: sink.combinatoric_traces,
                invisible_jigsaws: sink.invisible_traces,
                frames: frame_nodes,
            })
        } else {
            None
        };

        Ok((solved, engine_trace))
    }

    /// Constructs the `JetsLeps_ISR` ISR-recoil (jets + leptons + MET) RJR
    /// decay tree directly via [`TreeBuilder`].
    pub fn jets_leps_isr() -> (Self, JetsLepsIsrHandles) {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let cm = b.add_decay_frame("CM", lab).expect("CM");
        let s = b.add_decay_frame("S", cm).expect("S");
        let isr = b.add_visible_frame("ISR", cm).expect("ISR");
        let x2a = b.add_decay_frame("X2a", s).expect("X2a");
        let x2b = b.add_decay_frame("X2b", s).expect("X2b");

        let s_ja = b.add_self_assembling_frame("sJa", x2a).expect("sJa");
        let s_la = b.add_self_assembling_frame("sLa", x2a).expect("sLa");
        let x1a = b.add_invisible_frame("X1a", x2a).expect("X1a");

        let s_jb = b.add_self_assembling_frame("sJb", x2b).expect("sJb");
        let s_lb = b.add_self_assembling_frame("sLb", x2b).expect("sLb");
        let x1b = b.add_invisible_frame("X1b", x2b).expect("X1b");

        let ja = b.add_visible_frame("Ja", s_ja).expect("Ja");
        let la = b.add_visible_frame("La", s_la).expect("La");
        let jb = b.add_visible_frame("Jb", s_jb).expect("Jb");
        let lb = b.add_visible_frame("Lb", s_lb).expect("Lb");

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, x1a).expect("INV X1a");
        b.add_frame_to_group(inv, x1b).expect("INV X1b");

        let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv).expect("InvM");
        let inv_eta = b
            .add_set_rapidity_inv_jigsaw("InvEta", inv)
            .expect("InvEta");
        b.add_inv_visible_frame(inv_eta, s, 0).expect("InvEta vis");

        let inv_split = b
            .add_min_masses_sq_inv_jigsaw("InvSplit", inv, 2)
            .expect("InvSplit");
        b.add_inv_visible_frame(inv_split, x2a, 0)
            .expect("InvSplit vis 0");
        b.add_inv_visible_frame(inv_split, x2b, 1)
            .expect("InvSplit vis 1");
        b.add_inv_invisible_frame(inv_split, x1a, 0)
            .expect("InvSplit inv 0");
        b.add_inv_invisible_frame(inv_split, x1b, 1)
            .expect("InvSplit inv 1");

        let comb_j = b.add_combinatoric_group("COMB_J");
        b.add_frame_to_group(comb_j, isr).expect("COMB_J ISR");
        b.set_min_elements(comb_j, isr, 1, false)
            .expect("COMB_J ISR min 1");
        b.add_frame_to_group(comb_j, ja).expect("COMB_J Ja");
        b.set_min_elements(comb_j, ja, 0, false)
            .expect("COMB_J Ja min 0");
        b.add_frame_to_group(comb_j, jb).expect("COMB_J Jb");
        b.set_min_elements(comb_j, jb, 0, false)
            .expect("COMB_J Jb min 0");

        let comb_split_isr = b
            .add_min_masses_sq_comb_jigsaw("CombSplitSq_ISR", comb_j, 2, 2)
            .expect("CombSplitSq_ISR");
        b.set_jigsaw_transverse(comb_split_isr, true, Vec3::Z_AXIS)
            .expect("CombSplitSq_ISR transverse");
        b.add_comb_frame(comb_split_isr, isr, 0).expect("comb 0");
        b.add_comb_frame(comb_split_isr, ja, 1).expect("comb 1 Ja");
        b.add_comb_frame(comb_split_isr, jb, 1).expect("comb 1 Jb");
        b.add_object_frame(comb_split_isr, isr, 0).expect("obj 0");
        b.add_object_frame(comb_split_isr, s, 1).expect("obj 1");

        let comb_split_j = b
            .add_min_masses_sq_comb_jigsaw("CombSplitSq_J", comb_j, 2, 2)
            .expect("CombSplitSq_J");
        b.add_comb_frame(comb_split_j, ja, 0).expect("comb_j 0");
        b.add_comb_frame(comb_split_j, jb, 1).expect("comb_j 1");
        for f in b.visible_descendants(x2a).expect("X2a vis") {
            b.add_object_frame(comb_split_j, f, 0).expect("obj_j 0");
        }
        for f in b.visible_descendants(x2b).expect("X2b vis") {
            b.add_object_frame(comb_split_j, f, 1).expect("obj_j 1");
        }

        let comb_l = b.add_combinatoric_group("COMB_L");
        b.add_frame_to_group(comb_l, la).expect("COMB_L La");
        b.set_min_elements(comb_l, la, 0, false)
            .expect("COMB_L La min 0");
        b.add_frame_to_group(comb_l, lb).expect("COMB_L Lb");
        b.set_min_elements(comb_l, lb, 0, false)
            .expect("COMB_L Lb min 0");

        let comb_split_l = b
            .add_min_masses_sq_comb_jigsaw("CombSplit_L", comb_l, 2, 2)
            .expect("CombSplit_L");
        b.add_comb_frame(comb_split_l, la, 0).expect("comb_l 0");
        b.add_comb_frame(comb_split_l, lb, 1).expect("comb_l 1");
        for f in b.visible_descendants(x2a).expect("X2a vis") {
            b.add_object_frame(comb_split_l, f, 0).expect("obj_l 0");
        }
        for f in b.visible_descendants(x2b).expect("X2b vis") {
            b.add_object_frame(comb_split_l, f, 1).expect("obj_l 1");
        }

        let tree = b.build().expect("valid JetsLeps_ISR topology");
        let handles = JetsLepsIsrHandles {
            lab,
            cm,
            s,
            isr,
            x2a,
            x2b,
            s_ja,
            s_jb,
            s_la,
            s_lb,
            ja,
            jb,
            la,
            lb,
            x1a,
            x1b,
            inv,
            comb_j,
            comb_l,
            inv_m,
            inv_eta,
            inv_split,
            comb_split_isr,
            comb_split_j,
            comb_split_l,
        };
        (tree, handles)
    }

    /// Constructs the leptonic `Leps_ISR` ISR-recoil (leptons + ungrouped ISR jet recoil)
    /// RJR decay tree directly via [`TreeBuilder`].
    pub fn leps_isr() -> (Self, LepsIsrHandles) {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let cm = b.add_decay_frame("CM", lab).expect("CM");
        let s = b.add_decay_frame("S", cm).expect("S");
        let isr = b.add_visible_frame("ISR", cm).expect("ISR");
        let x2a = b.add_decay_frame("X2a", s).expect("X2a");
        let x2b = b.add_decay_frame("X2b", s).expect("X2b");

        let s_la = b.add_self_assembling_frame("sLa", x2a).expect("sLa");
        let x1a = b.add_invisible_frame("X1a", x2a).expect("X1a");

        let s_lb = b.add_self_assembling_frame("sLb", x2b).expect("sLb");
        let x1b = b.add_invisible_frame("X1b", x2b).expect("X1b");

        let la = b.add_visible_frame("La", s_la).expect("La");
        let lb = b.add_visible_frame("Lb", s_lb).expect("Lb");

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, x1a).expect("INV X1a");
        b.add_frame_to_group(inv, x1b).expect("INV X1b");

        let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv).expect("InvM");
        let inv_eta = b
            .add_set_rapidity_inv_jigsaw("InvEta", inv)
            .expect("InvEta");
        b.add_inv_visible_frame(inv_eta, s, 0).expect("InvEta vis");

        let inv_split = b
            .add_min_masses_sq_inv_jigsaw("InvSplit", inv, 2)
            .expect("InvSplit");
        b.add_inv_visible_frame(inv_split, x2a, 0)
            .expect("InvSplit vis 0");
        b.add_inv_visible_frame(inv_split, x2b, 1)
            .expect("InvSplit vis 1");
        b.add_inv_invisible_frame(inv_split, x1a, 0)
            .expect("InvSplit inv 0");
        b.add_inv_invisible_frame(inv_split, x1b, 1)
            .expect("InvSplit inv 1");

        let comb_l = b.add_combinatoric_group("COMB_L");
        b.add_frame_to_group(comb_l, la).expect("COMB_L La");
        b.set_min_elements(comb_l, la, 0, false)
            .expect("COMB_L La min 0");
        b.add_frame_to_group(comb_l, lb).expect("COMB_L Lb");
        b.set_min_elements(comb_l, lb, 0, false)
            .expect("COMB_L Lb min 0");

        let comb_split_l = b
            .add_min_masses_sq_comb_jigsaw("CombSplit_L", comb_l, 2, 2)
            .expect("CombSplit_L");
        b.add_comb_frame(comb_split_l, la, 0).expect("comb_l 0");
        b.add_comb_frame(comb_split_l, lb, 1).expect("comb_l 1");
        b.add_object_frame(comb_split_l, la, 0).expect("obj_l 0");
        b.add_object_frame(comb_split_l, lb, 1).expect("obj_l 1");

        let tree = b.build().expect("valid Leps_ISR topology");
        let handles = LepsIsrHandles {
            lab,
            cm,
            s,
            isr,
            x2a,
            x2b,
            s_la,
            s_lb,
            la,
            lb,
            x1a,
            x1b,
            inv,
            comb_l,
            inv_m,
            inv_eta,
            inv_split,
            comb_split_l,
        };
        (tree, handles)
    }
}

/// Typed frame, group, and jigsaw handles returned by [`LabTree::jets_leps_isr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JetsLepsIsrHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `CM` decay frame.
    pub cm: FrameId,
    /// `S` sparticle system decay frame.
    pub s: FrameId,
    /// `ISR` visible jet frame.
    pub isr: FrameId,
    /// `X2a` hemisphere-a sparticle decay frame.
    pub x2a: FrameId,
    /// `X2b` hemisphere-b sparticle decay frame.
    pub x2b: FrameId,
    /// `sJa` self-assembling jet frame on side a.
    pub s_ja: FrameId,
    /// `sJb` self-assembling jet frame on side b.
    pub s_jb: FrameId,
    /// `sLa` self-assembling lepton frame on side a.
    pub s_la: FrameId,
    /// `sLb` self-assembling lepton frame on side b.
    pub s_lb: FrameId,
    /// `Ja` visible jet frame on side a.
    pub ja: FrameId,
    /// `Jb` visible jet frame on side b.
    pub jb: FrameId,
    /// `La` visible lepton frame on side a.
    pub la: FrameId,
    /// `Lb` visible lepton frame on side b.
    pub lb: FrameId,
    /// `X1a` invisible LSP frame on side a.
    pub x1a: FrameId,
    /// `X1b` invisible LSP frame on side b.
    pub x1b: FrameId,
    /// `INV` invisible group.
    pub inv: GroupId,
    /// `COMB_J` jet combinatoric group.
    pub comb_j: GroupId,
    /// `COMB_L` lepton combinatoric group.
    pub comb_l: GroupId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`MinMassesSqInvJigsaw`).
    pub inv_split: JigsawId,
    /// `CombSplitSq_ISR` (transverse `MinMassesSqCombJigsaw`).
    pub comb_split_isr: JigsawId,
    /// `CombSplitSq_J` (`MinMassesSqCombJigsaw`).
    pub comb_split_j: JigsawId,
    /// `CombSplit_L` (`MinMassesSqCombJigsaw`).
    pub comb_split_l: JigsawId,
}

/// Typed frame, group, and jigsaw handles returned by [`LabTree::leps_isr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LepsIsrHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `CM` decay frame.
    pub cm: FrameId,
    /// `S` sparticle system decay frame.
    pub s: FrameId,
    /// Ungrouped `ISR` visible frame (total jet recoil).
    pub isr: FrameId,
    /// `X2a` hemisphere-a sparticle decay frame.
    pub x2a: FrameId,
    /// `X2b` hemisphere-b sparticle decay frame.
    pub x2b: FrameId,
    /// `sLa` self-assembling lepton frame on side a.
    pub s_la: FrameId,
    /// `sLb` self-assembling lepton frame on side b.
    pub s_lb: FrameId,
    /// `La` visible lepton frame on side a.
    pub la: FrameId,
    /// `Lb` visible lepton frame on side b.
    pub lb: FrameId,
    /// `X1a` invisible LSP frame on side a.
    pub x1a: FrameId,
    /// `X1b` invisible LSP frame on side b.
    pub x1b: FrameId,
    /// `INV` invisible group.
    pub inv: GroupId,
    /// `COMB_L` lepton combinatoric group.
    pub comb_l: GroupId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`MinMassesSqInvJigsaw`).
    pub inv_split: JigsawId,
    /// `CombSplit_L` (`MinMassesSqCombJigsaw`).
    pub comb_split_l: JigsawId,
}
