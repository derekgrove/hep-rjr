//! Decay tree frames (`Lab`, `Decay`, `Visible`, `Invisible`, `SelfAssembling`),
//! the immutable [`LabTree`] they form, built by a [`TreeBuilder`], and the
//! reconstructed [`SolvedFrame`]s of an event.

use core::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub use crate::engine::builder::TreeBuilder;
use crate::engine::group::{Group, GroupId};
use crate::engine::jigsaw::{CombinatoricSearchMode, Jigsaw, JigsawId, JigsawKind};
use crate::engine::state::{Charge, StateId, StateStore};
#[cfg(feature = "serde")]
use crate::engine::wire::LabTreeRaw;
use crate::error::RjrError;
use crate::lorentz::{FourVector, Vec3};

/// Minimum invariant mass required for a non-terminal frame to define a rest
/// frame boost (`ReconstructionFrame.cc:278`).
pub(crate) const MIN_BOOSTABLE_MASS: f64 = 1e-5;

/// Minimum stored energy required for `GetFourVector` to return a non-zero
/// four-vector (`RestFrame.cc:468`).
pub(crate) const MIN_FRAME_ENERGY: f64 = 1e-8;

static NEXT_TREE_UID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_tree_uid() -> u64 {
    NEXT_TREE_UID.fetch_add(1, Ordering::Relaxed)
}

/// Opaque identifier for a frame inside a [`LabTree`] or [`SolvedTree`](crate::engine::solve::SolvedTree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameId(pub usize);

impl fmt::Display for FrameId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Frame({})", self.0)
    }
}

/// Kind of a reconstruction rest frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FrameKind {
    /// Root laboratory frame (`LabRecoFrame`).
    Lab,
    /// Intermediate resonance / decay frame (`DecayRecoFrame`).
    Decay,
    /// Terminal visible-particle frame (`VisibleRecoFrame`).
    Visible,
    /// Terminal invisible-particle frame (`InvisibleRecoFrame`).
    Invisible,
    /// Dynamically clustered self-assembling decay frame (`SelfAssemblingRecoFrame`).
    SelfAssembling,
}

impl FrameKind {
    /// Returns `true` for terminal leaf frames (`Visible` or `Invisible`).
    #[inline]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Visible | Self::Invisible)
    }

    /// Returns `true` for visible leaf frames.
    #[inline]
    pub const fn is_visible(self) -> bool {
        matches!(self, Self::Visible)
    }

    /// Returns `true` for invisible leaf frames.
    #[inline]
    pub const fn is_invisible(self) -> bool {
        matches!(self, Self::Invisible)
    }

    /// Returns `true` for `Decay` or `SelfAssembling` frames.
    #[inline]
    pub const fn is_decay(self) -> bool {
        matches!(self, Self::Decay | Self::SelfAssembling)
    }
}

/// Internal static specification of a frame within a [`LabTree`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub(crate) struct FrameSpec {
    pub id: FrameId,
    pub name: String,
    pub title: String,
    pub kind: FrameKind,
    pub parent: Option<FrameId>,
    pub children: Vec<FrameId>,
    pub group: Option<GroupId>,
    pub min_mass: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
    pub child_states: Vec<Vec<StateId>>,
}

impl FrameSpec {
    pub fn new(id: FrameId, name: String, kind: FrameKind, parent: Option<FrameId>) -> Self {
        Self {
            id,
            title: name.clone(),
            name,
            kind,
            parent,
            children: Vec::new(),
            group: None,
            min_mass: 0.0,
            charge: Charge::ZERO,
            child_states: Vec::new(),
        }
    }
}

/// Read-only view of a static frame inside a [`LabTree`].
#[derive(Debug, Clone, Copy)]
pub struct FrameInfo<'a>(&'a FrameSpec);

impl<'a> FrameInfo<'a> {
    /// Unique frame identifier.
    #[inline]
    pub fn id(&self) -> FrameId {
        self.0.id
    }

    /// Frame name (e.g. `"LAB"`, `"CM"`, `"X2a"`).
    #[inline]
    pub fn name(&self) -> &'a str {
        &self.0.name
    }

    /// Frame display title.
    #[inline]
    pub fn title(&self) -> &'a str {
        &self.0.title
    }

    /// Frame classification.
    #[inline]
    pub fn kind(&self) -> FrameKind {
        self.0.kind
    }

    /// Parent frame (`None` for the `Lab` root).
    #[inline]
    pub fn parent(&self) -> Option<FrameId> {
        self.0.parent
    }

    /// Ordered child frame identifiers.
    #[inline]
    pub fn children(&self) -> &'a [FrameId] {
        &self.0.children
    }

    /// Owning group identifier (for grouped `Visible` or `Invisible` frames).
    #[inline]
    pub fn group(&self) -> Option<GroupId> {
        self.0.group
    }

    /// Minimum mass constraint for `Invisible` frames.
    #[inline]
    pub fn min_mass(&self) -> f64 {
        self.0.min_mass
    }

    /// Static electric charge configured for ungrouped `Visible` frames.
    #[inline]
    pub fn charge(&self) -> Charge {
        self.0.charge
    }
}

/// Read-only view of a configured jigsaw inside a [`LabTree`].
#[derive(Debug, Clone, Copy)]
pub struct JigsawInfo<'a>(&'a Jigsaw);

impl<'a> JigsawInfo<'a> {
    /// Unique jigsaw identifier.
    #[inline]
    pub fn id(&self) -> JigsawId {
        self.0.id
    }

    /// Jigsaw name.
    #[inline]
    pub fn name(&self) -> &'a str {
        &self.0.name
    }

    /// Jigsaw display title.
    #[inline]
    pub fn title(&self) -> &'a str {
        &self.0.title
    }

    /// Owning group identifier.
    #[inline]
    pub fn group(&self) -> GroupId {
        self.0.group
    }

    /// Jigsaw algorithm variant and parameters.
    #[inline]
    pub fn kind(&self) -> &'a JigsawKind {
        &self.0.kind
    }

    /// Returns `true` if this is an invisible jigsaw.
    #[inline]
    pub fn is_invisible(&self) -> bool {
        self.0.is_invisible()
    }

    /// Returns `true` if this is a combinatoric jigsaw.
    #[inline]
    pub fn is_combinatoric(&self) -> bool {
        self.0.is_combinatoric()
    }

    /// Returns `true` if this combinatoric jigsaw projects states transversely.
    #[inline]
    pub fn is_transverse(&self) -> bool {
        self.0.is_transverse()
    }

    /// Unit transverse projection axis.
    #[inline]
    pub fn transverse_axis(&self) -> Vec3 {
        self.0.transverse_axis()
    }

    /// Output child frame sets per slot.
    #[inline]
    pub fn child_frames(&self) -> &'a [Vec<FrameId>] {
        &self.0.child_frames
    }

    /// Input dependency frame sets per slot.
    #[inline]
    pub fn dep_frames(&self) -> &'a [Vec<FrameId>] {
        &self.0.dep_frames
    }

    /// All dependency jigsaws scheduled upstream of this jigsaw.
    #[inline]
    pub fn dependency_jigsaws(&self) -> &'a [JigsawId] {
        &self.0.dependency_jigsaws
    }

    /// Nested jigsaws executed inside each combinatoric trial of this jigsaw.
    #[inline]
    pub fn execute_jigsaws(&self) -> &'a [JigsawId] {
        &self.0.execute_jigsaws
    }

    /// Minimum element counts per combinatoric output slot.
    #[inline]
    pub fn min_for_child(&self) -> &'a [usize] {
        &self.0.min_for_child
    }

    /// Exclusive flags per combinatoric output slot.
    #[inline]
    pub fn excl_for_child(&self) -> &'a [bool] {
        &self.0.excl_for_child
    }

    /// Optional electric charge constraints per combinatoric output slot.
    #[inline]
    pub fn charge_for_child(&self) -> &'a [Option<Charge>] {
        &self.0.charge_for_child
    }

    /// Optional electric charge constraints per combinatoric object slot.
    #[inline]
    pub fn charge_for_object(&self) -> &'a [Option<Charge>] {
        &self.0.charge_for_object
    }

    /// Required tag bitmasks per combinatoric output slot.
    #[inline]
    pub fn required_tags_for_child(&self) -> &'a [u64] {
        &self.0.required_tags_for_child
    }

    /// Forbidden tag bitmasks per combinatoric output slot.
    #[inline]
    pub fn forbidden_tags_for_child(&self) -> &'a [u64] {
        &self.0.forbidden_tags_for_child
    }

    /// Combinatoric search strategy (`Exhaustive` or `Beam`).
    #[inline]
    pub fn search_mode(&self) -> CombinatoricSearchMode {
        self.0.search_mode
    }
}

/// A validated, initialized, immutable Recursive Jigsaw Reconstruction decay
/// tree that can evaluate arbitrary events (and is safely shareable across threads).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Deserialize), serde(try_from = "LabTreeRaw"))]
pub struct LabTree {
    pub(crate) tree_uid: u64,
    pub(crate) lab_frame: FrameId,
    pub(crate) frames: Vec<FrameSpec>,
    pub(crate) groups: Vec<Group>,
    pub(crate) tree_group_order: Vec<usize>,
    pub(crate) jigsaws: Vec<Jigsaw>,
    pub(crate) execution_order: Vec<JigsawId>,
    pub(crate) template_states: StateStore,
    pub(crate) ungrouped_visible_states: Vec<StateId>,
    pub(crate) max_combinatoric_trials: usize,
}

impl LabTree {
    /// Returns the root laboratory frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> FrameId {
        self.lab_frame
    }

    /// Returns the number of static frames in the tree.
    #[inline]
    pub fn n_frames(&self) -> usize {
        self.frames.len()
    }

    /// Returns a read-only iterator over all static frames in the tree.
    #[inline]
    pub fn frames(&self) -> impl ExactSizeIterator<Item = FrameInfo<'_>> + '_ {
        self.frames.iter().map(FrameInfo)
    }

    /// Returns a read-only view of static frame `id`.
    pub fn frame(&self, id: FrameId) -> Result<FrameInfo<'_>, RjrError> {
        self.frames
            .get(id.0)
            .map(FrameInfo)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    /// Returns the number of groups registered in the tree.
    #[inline]
    pub fn n_groups(&self) -> usize {
        self.groups.len()
    }

    /// Returns all groups registered in the tree.
    #[inline]
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// Returns a reference to group `id`.
    pub fn group(&self, id: GroupId) -> Result<&Group, RjrError> {
        self.groups
            .get(id.0)
            .ok_or(RjrError::UnknownGroup { id: id.0 })
    }

    /// Returns the number of jigsaws registered in the tree.
    #[inline]
    pub fn n_jigsaws(&self) -> usize {
        self.jigsaws.len()
    }

    /// Returns a read-only iterator over all jigsaws registered in the tree.
    #[inline]
    pub fn jigsaws(&self) -> impl ExactSizeIterator<Item = JigsawInfo<'_>> + '_ {
        self.jigsaws.iter().map(JigsawInfo)
    }

    /// Returns a read-only view of jigsaw `id`.
    pub fn jigsaw(&self, id: JigsawId) -> Result<JigsawInfo<'_>, RjrError> {
        self.jigsaws
            .get(id.0)
            .map(JigsawInfo)
            .ok_or(RjrError::UnknownJigsaw { id: id.0 })
    }

    /// Returns the name of jigsaw `id`.
    pub fn jigsaw_name(&self, id: JigsawId) -> Result<&str, RjrError> {
        Ok(self.jigsaw(id)?.name())
    }

    /// Returns the [`JigsawKind`] of jigsaw `id`.
    pub fn jigsaw_kind(&self, id: JigsawId) -> Result<&JigsawKind, RjrError> {
        Ok(self.jigsaw(id)?.kind())
    }

    /// Returns the owning [`GroupId`] of jigsaw `id`.
    pub fn jigsaw_group(&self, id: JigsawId) -> Result<GroupId, RjrError> {
        Ok(self.jigsaw(id)?.group())
    }

    /// Returns the top-level jigsaw execution order computed by cycle-breaking
    /// dependency scheduling (`LabRecoFrame::m_TreeJigsaws`).
    #[inline]
    pub fn execution_order(&self) -> &[JigsawId] {
        &self.execution_order
    }

    /// Returns the maximum exhaustive combinatoric trial cap configured for this tree.
    #[inline]
    pub const fn max_combinatoric_trials(&self) -> usize {
        self.max_combinatoric_trials
    }

    /// Looks up a static frame by name.
    pub fn frame_by_name(&self, name: &str) -> Option<FrameId> {
        self.frames.iter().find(|f| f.name == name).map(|f| f.id)
    }

    /// Looks up a group by name.
    pub fn group_by_name(&self, name: &str) -> Option<GroupId> {
        self.groups.iter().find(|g| g.name() == name).map(Group::id)
    }

    /// Looks up a jigsaw by name.
    pub fn jigsaw_by_name(&self, name: &str) -> Option<JigsawId> {
        self.jigsaws.iter().find(|j| j.name == name).map(|j| j.id)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn jigsaw_specs(&self) -> &[Jigsaw] {
        &self.jigsaws
    }
}

/// Reconstructed kinematic state of a single frame (static or dynamically
/// generated by a [`FrameKind::SelfAssembling`] frame) inside a solved event.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct SolvedFrame {
    /// Frame identifier (`0..n_static` for static frames, `>= n_static` for
    /// dynamically generated self-assembled frames).
    pub id: FrameId,
    /// Frame name.
    pub name: String,
    /// Display title.
    pub title: String,
    /// Frame kind.
    pub kind: FrameKind,
    /// Parent frame in the reconstructed tree (`None` for Lab).
    pub parent: Option<FrameId>,
    /// Active child frames (post-assembly for `SelfAssembling` frames).
    pub children: Vec<FrameId>,
    /// Production frame in which [`Self::p_in_prod`] was stored (`m_ProdFramePtr`).
    pub prod_frame: FrameId,
    /// Stored four-momentum in [`Self::prod_frame`] (`RestFrame::m_P`).
    pub p_in_prod: FourVector,
    /// Boost vector to each active child frame, parallel to [`Self::children`]
    /// (`m_ChildBoosts`).
    pub child_boosts: Vec<Vec3>,
    /// Boost vector from this frame to its parent (`-child_boost` from parent,
    /// `RestFrame::m_ParentBoost`).
    pub parent_boost: Vec3,
    /// `true` if generated dynamically during `SelfAssembling` expansion/clustering.
    pub is_generated: bool,
    /// Reconstructed rational electric charge.
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
    /// Backing element state ID for generated visible leaves of a
    /// `SelfAssembling` frame.
    pub source_element_state: Option<StateId>,
}
