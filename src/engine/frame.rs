//! Decay tree frames (`Lab`, `Decay`, `Visible`, `Invisible`, `SelfAssembling`),
//! [`TreeBuilder`] / [`LabTree`] topology construction and validation, exact
//! recursive `RestFrames` frame reconstruction, self-assembling subtree
//! clustering, and arbitrary-frame LCA boost/kinematic queries.

use core::f64::consts::PI;
use core::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::group::{CombinatoricGroup, Group, GroupId, InvisibleGroup};
#[cfg(feature = "serde")]
use crate::engine::jigsaw::{
    kind_is_invisible, kind_n_children, kind_n_dep_slots, JigsawKindWire, RuleRegistry,
};
use crate::engine::jigsaw::{
    validate_jigsaw_kind, CombinatoricRule, CombinatoricRuleHandle, CombinatoricSearchMode,
    InvisibleRule, InvisibleRuleHandle, Jigsaw, JigsawId, JigsawKind,
    DEFAULT_MAX_COMBINATORIC_TRIALS,
};
use crate::engine::schedule::initialize_all_jigsaws;
use crate::engine::state::{Charge, StateId, StateKind, StateStore};
use crate::error::RjrError;
use crate::kernels::is_valid_boost;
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

/// Fluent builder for constructing and validating a general composable
/// RJR [`LabTree`].
#[derive(Debug, Clone)]
pub struct TreeBuilder {
    lab_frame: FrameId,
    frames: Vec<FrameSpec>,
    groups: Vec<Group>,
    jigsaws: Vec<Jigsaw>,
    max_combinatoric_trials: usize,
}

impl TreeBuilder {
    /// Creates a new `TreeBuilder` rooted at a [`FrameKind::Lab`] frame.
    pub fn new(lab_name: impl Into<String>) -> Self {
        let name = lab_name.into();
        let title = name.clone();
        let lab_frame = FrameId(0);
        let root = FrameSpec {
            id: lab_frame,
            name,
            title,
            kind: FrameKind::Lab,
            parent: None,
            children: Vec::new(),
            group: None,
            min_mass: 0.0,
            charge: Charge::ZERO,
            child_states: Vec::new(),
        };
        Self {
            lab_frame,
            frames: vec![root],
            groups: Vec::new(),
            jigsaws: Vec::new(),
            max_combinatoric_trials: DEFAULT_MAX_COMBINATORIC_TRIALS,
        }
    }

    /// Returns the root [`FrameKind::Lab`] frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> FrameId {
        self.lab_frame
    }

    /// Configures the maximum combinatoric search space (`n_comb^n_input`) allowed
    /// per exhaustive combinatoric jigsaw call (defaults to
    /// [`DEFAULT_MAX_COMBINATORIC_TRIALS`]).
    pub fn set_max_combinatoric_trials(
        &mut self,
        max_trials: usize,
    ) -> Result<&mut Self, RjrError> {
        if max_trials == 0 {
            return Err(RjrError::InvalidConfiguration {
                message: "max_combinatoric_trials must be >= 1".to_owned(),
            });
        }
        self.max_combinatoric_trials = max_trials;
        Ok(self)
    }

    fn add_frame(
        &mut self,
        name: impl Into<String>,
        kind: FrameKind,
        parent: FrameId,
    ) -> Result<FrameId, RjrError> {
        if kind == FrameKind::Lab {
            return Err(RjrError::InvalidTopology {
                message: "cannot add a Lab frame as a child of another frame".to_owned(),
            });
        }
        let parent_spec = self
            .frames
            .get(parent.0)
            .ok_or(RjrError::UnknownFrame { id: parent.0 })?;
        if parent_spec.kind.is_terminal() {
            return Err(RjrError::InvalidTopology {
                message: format!(
                    "cannot add child to terminal frame '{}' ({:?})",
                    parent_spec.name, parent_spec.kind
                ),
            });
        }
        let id = FrameId(self.frames.len());
        let name = name.into();
        let title = name.clone();
        self.frames.push(FrameSpec {
            id,
            name,
            title,
            kind,
            parent: Some(parent),
            children: Vec::new(),
            group: None,
            min_mass: 0.0,
            charge: Charge::ZERO,
            child_states: Vec::new(),
        });
        self.frames[parent.0].children.push(id);
        Ok(id)
    }

    /// Adds an intermediate [`FrameKind::Decay`] child frame under `parent`.
    pub fn add_decay_frame(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
    ) -> Result<FrameId, RjrError> {
        self.add_frame(name, FrameKind::Decay, parent)
    }

    /// Adds a terminal [`FrameKind::Visible`] child frame under `parent`.
    pub fn add_visible_frame(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
    ) -> Result<FrameId, RjrError> {
        self.add_frame(name, FrameKind::Visible, parent)
    }

    /// Adds a terminal [`FrameKind::Invisible`] child frame under `parent`.
    pub fn add_invisible_frame(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
    ) -> Result<FrameId, RjrError> {
        self.add_frame(name, FrameKind::Invisible, parent)
    }

    /// Adds a [`FrameKind::SelfAssembling`] child frame under `parent`.
    pub fn add_self_assembling_frame(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
    ) -> Result<FrameId, RjrError> {
        self.add_frame(name, FrameKind::SelfAssembling, parent)
    }

    /// Sets a custom display title for `frame`.
    pub fn set_frame_title(
        &mut self,
        frame: FrameId,
        title: impl Into<String>,
    ) -> Result<&mut Self, RjrError> {
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        f.title = title.into();
        Ok(self)
    }

    /// Sets the minimum mass of an [`FrameKind::Invisible`] frame
    /// (`InvisibleRecoFrame::SetMinimumMass`, `InvisibleRecoFrame.cc:52-57`).
    ///
    /// Negative values are stored as `-1.0` to enable tachyonic `ContraBoost` mode.
    pub fn set_invisible_min_mass(
        &mut self,
        frame: FrameId,
        min_mass: f64,
    ) -> Result<&mut Self, RjrError> {
        if !min_mass.is_finite() {
            return Err(RjrError::InvalidConfiguration {
                message: format!("invisible minimum mass must be finite, got {min_mass}"),
            });
        }
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if !f.kind.is_invisible() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set invisible minimum mass on non-invisible frame '{}'",
                    f.name
                ),
            });
        }
        f.min_mass = if min_mass < 0.0 {
            -1.0
        } else if min_mass > 0.0 {
            min_mass
        } else {
            0.0
        };
        Ok(self)
    }

    /// Sets the electric charge of a [`FrameKind::Visible`] frame (accepts `i32` or [`Charge`]).
    pub fn set_visible_charge(
        &mut self,
        frame: FrameId,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if !f.kind.is_visible() {
            return Err(RjrError::InvalidConfiguration {
                message: format!("cannot set charge on non-visible frame '{}'", f.name),
            });
        }
        f.charge = charge.into();
        Ok(self)
    }

    /// Returns all [`FrameKind::Visible`] descendants of `frame` (including
    /// `frame` itself if visible) in depth-first pre-order (`GetListVisibleFrames`).
    pub fn visible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        if frame.0 >= self.frames.len() {
            return Err(RjrError::UnknownFrame { id: frame.0 });
        }
        let mut out = Vec::new();
        collect_frames_dfs(&self.frames, frame, Some(FrameKind::Visible), &mut out);
        Ok(out)
    }

    /// Returns all [`FrameKind::Invisible`] descendants of `frame` (including
    /// `frame` itself if invisible) in depth-first pre-order (`GetListInvisibleFrames`).
    pub fn invisible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        if frame.0 >= self.frames.len() {
            return Err(RjrError::UnknownFrame { id: frame.0 });
        }
        let mut out = Vec::new();
        collect_frames_dfs(&self.frames, frame, Some(FrameKind::Invisible), &mut out);
        Ok(out)
    }

    /// Creates a new [`CombinatoricGroup`] and returns its [`GroupId`].
    pub fn add_combinatoric_group(&mut self, name: impl Into<String>) -> GroupId {
        let id = GroupId(self.groups.len());
        self.groups
            .push(Group::Combinatoric(CombinatoricGroup::new(id, name)));
        id
    }

    /// Creates a new [`InvisibleGroup`] and returns its [`GroupId`].
    pub fn add_invisible_group(&mut self, name: impl Into<String>) -> GroupId {
        let id = GroupId(self.groups.len());
        self.groups
            .push(Group::Invisible(InvisibleGroup::new(id, name)));
        id
    }

    /// Assigns `frame` to `group`, validating kind compatibility (`Visible` for
    /// combinatoric groups, `Invisible` for invisible groups).
    pub fn add_frame_to_group(
        &mut self,
        group: GroupId,
        frame: FrameId,
    ) -> Result<&mut Self, RjrError> {
        if group.0 >= self.groups.len() {
            return Err(RjrError::UnknownGroup { id: group.0 });
        }
        let f_kind = self
            .frames
            .get(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?
            .kind;
        let f_name = self.frames[frame.0].name.clone();

        if let Some(prev_g) = self.frames[frame.0].group {
            if prev_g != group {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("frame '{f_name}' is already assigned to group {prev_g}"),
                });
            }
            return Ok(self);
        }

        match &mut self.groups[group.0] {
            Group::Combinatoric(cg) => {
                if !f_kind.is_visible() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric group '{}' only accepts Visible frames, got '{f_name}' ({f_kind:?})",
                            cg.name
                        ),
                    });
                }
                cg.add_frame(frame);
            }
            Group::Invisible(ig) => {
                if !f_kind.is_invisible() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "invisible group '{}' only accepts Invisible frames, got '{f_name}' ({f_kind:?})",
                            ig.name
                        ),
                    });
                }
                ig.add_frame(frame);
            }
        }
        self.frames[frame.0].group = Some(group);
        Ok(self)
    }

    /// Sets the element multiplicity constraint for `frame` inside combinatoric
    /// group `group` (`CombinatoricGroup::SetNElementsForFrame`).
    pub fn set_min_elements(
        &mut self,
        group: GroupId,
        frame: FrameId,
        min_elements: usize,
        exclusive: bool,
    ) -> Result<&mut Self, RjrError> {
        let g = self
            .groups
            .get_mut(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        match g {
            Group::Combinatoric(cg) => {
                cg.set_min_elements(frame, min_elements, exclusive)?;
                Ok(self)
            }
            Group::Invisible(ig) => Err(RjrError::InvalidConfiguration {
                message: format!("group '{}' is not a combinatoric group", ig.name),
            }),
        }
    }

    fn add_jigsaw_inner(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        kind: JigsawKind,
    ) -> Result<JigsawId, RjrError> {
        validate_jigsaw_kind(&kind)?;
        let g = self
            .groups
            .get_mut(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        let id = JigsawId(self.jigsaws.len());
        let jigsaw = Jigsaw::new(id, name, group, kind);

        match (g, jigsaw.is_invisible()) {
            (Group::Invisible(ig), true) => ig.add_jigsaw(id),
            (Group::Combinatoric(cg), false) => cg.add_jigsaw(id),
            (grp, _) => {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "jigsaw '{}' kind is incompatible with group '{}' ({:?})",
                        jigsaw.name,
                        grp.name(),
                        grp.kind()
                    ),
                });
            }
        }
        self.jigsaws.push(jigsaw);
        Ok(id)
    }

    /// Adds a [`JigsawKind::SetMassInv`] jigsaw to invisible group `group`.
    pub fn add_set_mass_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(name, group, JigsawKind::SetMassInv)
    }

    /// Adds a [`JigsawKind::SetRapidityInv`] jigsaw (defaulting to [`Vec3::Z_AXIS`])
    /// to invisible group `group`.
    pub fn add_set_rapidity_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::SetRapidityInv { axis: Vec3::Z_AXIS },
        )
    }

    /// Configures the longitudinal axis of a [`JigsawKind::SetRapidityInv`] jigsaw.
    /// Rejects zero or non-finite axes with [`RjrError::InvalidConfiguration`].
    pub fn set_rapidity_axis(
        &mut self,
        jigsaw: JigsawId,
        axis: Vec3,
    ) -> Result<&mut Self, RjrError> {
        let mag = axis.mag();
        if !(mag.is_finite() && mag > 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: "rapidity axis must be finite and non-zero".to_owned(),
            });
        }
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        match &mut j.kind {
            JigsawKind::SetRapidityInv { axis: a } => {
                *a = axis;
                Ok(self)
            }
            _ => Err(RjrError::InvalidConfiguration {
                message: format!("jigsaw '{}' is not a SetRapidityInvJigsaw", j.name),
            }),
        }
    }

    /// Adds a [`JigsawKind::MinMassesSqInv`] jigsaw with `n_pairs` `(visible, invisible)`
    /// pairs (`2..=MAX_JIGSAW_SLOTS`) to invisible group `group`.
    pub fn add_min_masses_sq_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_pairs: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(name, group, JigsawKind::MinMassesSqInv { n_pairs })
    }

    /// Adds a [`JigsawKind::ContraBoostInv`] jigsaw to invisible group `group`.
    pub fn add_contra_boost_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(name, group, JigsawKind::ContraBoostInv)
    }

    /// Adds a [`JigsawKind::CombinedCBInv`] jigsaw with `n_cb` contra-boost pairs
    /// (`2 * n_cb` invisible and visible slots) to invisible group `group`.
    pub fn add_combined_cb_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_cb: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(name, group, JigsawKind::CombinedCBInv { n_cb })
    }

    /// Adds a [`JigsawKind::MinMassDiffInv`] jigsaw (`RestFrames::MinMassDiffInvJigsaw`)
    /// with `n_pairs` `(visible, invisible)` pairs (`2..=MAX_JIGSAW_SLOTS`).
    pub fn add_min_mass_diff_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_pairs: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(name, group, JigsawKind::MinMassDiffInv { n_pairs })
    }

    /// Adds a [`JigsawKind::MaxProbBreitWignerInv`] jigsaw
    /// (`RestFrames::MaxProbBreitWignerInvJigsaw`) maximizing `prod_i BW(M_i; pole_masses[i], widths[i])`.
    pub fn add_max_prob_bw_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            },
        )
    }

    /// Adds a [`JigsawKind::MinMassesSqComb`] jigsaw with `n_comb` partitions (`>= 2`)
    /// and `n_mass` object mass slots (`>= 1`) to combinatoric group `group`.
    pub fn add_min_masses_sq_comb_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_comb: usize,
        n_mass: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::MinMassesSqComb {
                n_comb,
                n_mass,
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Adds a [`JigsawKind::MinMassesComb`] jigsaw to combinatoric group `group`.
    pub fn add_min_masses_comb_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::MinMassesComb {
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Adds a [`JigsawKind::MinMassChi2Comb`] jigsaw (`RestFrames::MinMassChi2CombJigsaw`)
    /// minimizing `sum_i ((M_i - pole_masses[i]) / sigmas[i])^2`.
    pub fn add_min_mass_chi2_comb_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_comb: usize,
        n_mass: usize,
        pole_masses: Vec<f64>,
        sigmas: Vec<f64>,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Adds a [`JigsawKind::MinMassDiffComb`] jigsaw (`RestFrames::MinMassDiffCombJigsaw`)
    /// minimizing `sum_{i<j} (M_i - M_j)^2`.
    pub fn add_min_mass_diff_comb_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_comb: usize,
        n_mass: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::MinMassDiffComb {
                n_comb,
                n_mass,
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Adds a [`JigsawKind::MaxProbBreitWignerComb`] jigsaw
    /// (`RestFrames::MaxProbBreitWignerCombJigsaw`) minimizing
    /// `sum_i ln((M_i^2 - pole_masses[i]^2)^2 + pole_masses[i]^2 * widths[i]^2)`.
    pub fn add_max_prob_bw_comb_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_comb: usize,
        n_mass: usize,
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Adds a user-defined [`InvisibleRule`] jigsaw to invisible group `group`.
    pub fn add_invisible_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        rule: impl InvisibleRule + 'static,
    ) -> Result<JigsawId, RjrError> {
        let rule_name = rule.rule_name().map(str::to_owned);
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::CustomInv {
                rule_name,
                rule: InvisibleRuleHandle(Arc::new(rule)),
            },
        )
    }

    /// Adds a user-defined [`InvisibleRule`] jigsaw with an explicit `rule_name`
    /// for JSON serialization/deserialization via `RuleRegistry` (requires the `serde` feature).
    pub fn add_named_invisible_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        rule_name: impl Into<String>,
        rule: impl InvisibleRule + 'static,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::CustomInv {
                rule_name: Some(rule_name.into()),
                rule: InvisibleRuleHandle(Arc::new(rule)),
            },
        )
    }

    /// Adds a user-defined combinatoric jigsaw to combinatoric group `group`.
    ///
    /// Accepts any [`CombinatoricMetric`](crate::engine::jigsaw::CombinatoricMetric)
    /// (via blanket impl) or full [`CombinatoricRule`] (including custom `solve()` algorithms).
    pub fn add_combinatoric_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        rule: impl CombinatoricRule + 'static,
    ) -> Result<JigsawId, RjrError> {
        let rule_name = rule.rule_name().map(str::to_owned);
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::CustomComb {
                rule_name,
                rule: CombinatoricRuleHandle(Arc::new(rule)),
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Alias for [`Self::add_combinatoric_jigsaw`], accepting any [`CombinatoricRule`].
    pub fn add_combinatoric_rule(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        rule: impl CombinatoricRule + 'static,
    ) -> Result<JigsawId, RjrError> {
        self.add_combinatoric_jigsaw(name, group, rule)
    }

    /// Adds a user-defined [`CombinatoricRule`] jigsaw with an explicit `rule_name`
    /// for JSON serialization/deserialization via `RuleRegistry` (requires the `serde` feature).
    pub fn add_named_combinatoric_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        rule_name: impl Into<String>,
        rule: impl CombinatoricRule + 'static,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw_inner(
            name,
            group,
            JigsawKind::CustomComb {
                rule_name: Some(rule_name.into()),
                rule: CombinatoricRuleHandle(Arc::new(rule)),
                transverse: false,
                transverse_axis: Vec3::Z_AXIS,
            },
        )
    }

    /// Adds all visible descendants of `frame` to visible dependency slot `slot`
    /// of invisible jigsaw `jigsaw` (`InvisibleJigsaw::AddVisibleFrame`).
    pub fn add_inv_visible_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let vis = self.visible_descendants(frame)?;
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_invisible() || slot >= j.n_vis_slots() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid visible slot {slot} for invisible jigsaw '{}'",
                    j.name
                ),
            });
        }
        for f in vis {
            j.add_dep_frame(f, slot);
        }
        Ok(self)
    }

    /// Adds all visible AND invisible descendants of `frame` to dependency slot `slot`
    /// of invisible jigsaw `jigsaw` (`Jigsaw::AddDependancyFrame`), allowing custom
    /// invisible rules to depend on frames from another invisible group as well as
    /// visible frames.
    pub fn add_inv_dependency_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let mut all = self.visible_descendants(frame)?;
        for f in self.invisible_descendants(frame)? {
            if !all.contains(&f) {
                all.push(f);
            }
        }
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_invisible() || slot >= j.n_vis_slots() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid dependency slot {slot} for invisible jigsaw '{}'",
                    j.name
                ),
            });
        }
        for f in all {
            j.add_dep_frame(f, slot);
        }
        Ok(self)
    }

    /// Adds all visible descendants of `frame` to mass dependency slot `slot`
    /// of invisible jigsaw `jigsaw` (`InvisibleJigsaw::AddMassFrame`).
    pub fn add_inv_mass_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let vis = self.visible_descendants(frame)?;
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        let n_vis = j.n_vis_slots();
        if !j.is_invisible() || slot >= n_vis {
            return Err(RjrError::InvalidConfiguration {
                message: format!("invalid mass slot {slot} for invisible jigsaw '{}'", j.name),
            });
        }
        for f in vis {
            j.add_dep_frame(f, n_vis + slot);
        }
        Ok(self)
    }

    /// Adds all invisible descendants of `frame` to output child slot `slot`
    /// of invisible jigsaw `jigsaw` (`InvisibleJigsaw::AddInvisibleFrame`).
    pub fn add_inv_invisible_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let inv = self.invisible_descendants(frame)?;
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_invisible() || slot >= j.n_children() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid invisible slot {slot} for invisible jigsaw '{}'",
                    j.name
                ),
            });
        }
        for f in inv {
            j.add_child_frame(f, slot);
        }
        Ok(self)
    }

    /// Adds all visible descendants of `frame` to combinatoric output partition
    /// `slot` of combinatoric jigsaw `jigsaw` (`CombinatoricJigsaw::AddCombFrame`).
    pub fn add_comb_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let vis = self.visible_descendants(frame)?;
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() || slot >= j.n_children() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid combinatoric slot {slot} for combinatoric jigsaw '{}'",
                    j.name
                ),
            });
        }
        for f in vis {
            j.add_child_frame(f, slot);
        }
        Ok(self)
    }

    /// Adds all visible AND invisible descendants of `frame` (visible DFS first,
    /// then invisible DFS) to object evaluation slot `slot` of combinatoric jigsaw
    /// `jigsaw` (`CombinatoricJigsaw::AddObjectFrame`, `CombinatoricJigsaw.cc:110-119`).
    pub fn add_object_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let mut all = self.visible_descendants(frame)?;
        let inv = self.invisible_descendants(frame)?;
        for f in inv {
            if !all.contains(&f) {
                all.push(f);
            }
        }
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() || slot >= j.n_dep_slots() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid object slot {slot} for combinatoric jigsaw '{}'",
                    j.name
                ),
            });
        }
        for f in all {
            j.add_dep_frame(f, slot);
        }
        Ok(self)
    }

    /// Convenience matching `MinMassesCombJigsaw::AddFrame` (`MinMassesCombJigsaw.cc:50-63`):
    /// adds every visible/invisible descendant of `frame` to object slot `slot`,
    /// and every descendant belonging to the jigsaw's combinatoric group to comb slot `slot`.
    pub fn add_min_masses_comb_frame(
        &mut self,
        jigsaw: JigsawId,
        frame: FrameId,
        slot: usize,
    ) -> Result<&mut Self, RjrError> {
        let mut all = self.visible_descendants(frame)?;
        for f in self.invisible_descendants(frame)? {
            if !all.contains(&f) {
                all.push(f);
            }
        }
        let g_id = self
            .jigsaws
            .get(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?
            .group;
        let group_frames = self.groups[g_id.0].frames().to_vec();
        let j = &mut self.jigsaws[jigsaw.0];
        if !j.is_combinatoric() || slot >= j.n_children() || slot >= j.n_dep_slots() {
            return Err(RjrError::InvalidConfiguration {
                message: format!("invalid slot {slot} for MinMassesCombJigsaw '{}'", j.name),
            });
        }
        for f in all {
            if group_frames.contains(&f) {
                j.add_child_frame(f, slot);
            }
            j.add_dep_frame(f, slot);
        }
        Ok(self)
    }

    /// Configures transverse projection mode on a combinatoric jigsaw
    /// (`CombinatoricJigsaw::SetTransverse`, `CombinatoricJigsaw.cc:328-332`).
    ///
    /// When `transverse == true`, rejects zero or non-finite axes with
    /// [`RjrError::InvalidConfiguration`].
    pub fn set_jigsaw_transverse(
        &mut self,
        jigsaw: JigsawId,
        transverse: bool,
        axis: Vec3,
    ) -> Result<&mut Self, RjrError> {
        if transverse {
            let mag = axis.mag();
            if !(mag.is_finite() && mag > 0.0) {
                return Err(RjrError::InvalidConfiguration {
                    message: "transverse projection axis must be finite and non-zero".to_owned(),
                });
            }
        }
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        match &mut j.kind {
            JigsawKind::MinMassesSqComb {
                transverse: t,
                transverse_axis: a,
                ..
            }
            | JigsawKind::MinMassesComb {
                transverse: t,
                transverse_axis: a,
            }
            | JigsawKind::MinMassChi2Comb {
                transverse: t,
                transverse_axis: a,
                ..
            }
            | JigsawKind::MinMassDiffComb {
                transverse: t,
                transverse_axis: a,
                ..
            }
            | JigsawKind::MaxProbBreitWignerComb {
                transverse: t,
                transverse_axis: a,
                ..
            }
            | JigsawKind::CustomComb {
                transverse: t,
                transverse_axis: a,
                ..
            } => {
                *t = transverse;
                if transverse {
                    *a = axis.unit();
                }
                Ok(self)
            }
            _ => Err(RjrError::InvalidConfiguration {
                message: format!("jigsaw '{}' is not a combinatoric jigsaw", j.name),
            }),
        }
    }

    /// Sets an electric charge constraint on combinatoric child partition `slot`
    /// (accepts `i32` or [`Charge`]).
    pub fn set_comb_charge(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() || slot >= j.charge_for_child.len() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid combinatoric charge slot {slot} on jigsaw '{}'",
                    j.name
                ),
            });
        }
        j.charge_for_child[slot] = Some(charge.into());
        Ok(self)
    }

    /// Sets an electric charge constraint on combinatoric object evaluation `slot`
    /// (accepts `i32` or [`Charge`]).
    pub fn set_object_charge(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() || slot >= j.charge_for_object.len() {
            return Err(RjrError::InvalidConfiguration {
                message: format!("invalid object charge slot {slot} on jigsaw '{}'", j.name),
            });
        }
        j.charge_for_object[slot] = Some(charge.into());
        Ok(self)
    }

    /// Requires that the bitwise OR of object tags assigned to combinatoric output
    /// partition `slot` contains every bit in `required_tags`.
    pub fn set_comb_required_tags(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        required_tags: u64,
    ) -> Result<&mut Self, RjrError> {
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() || slot >= j.required_tags_for_child.len() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid combinatoric tag slot {slot} on jigsaw '{}'",
                    j.name
                ),
            });
        }
        j.required_tags_for_child[slot] = required_tags;
        Ok(self)
    }

    /// Forbids any object carrying any bit in `forbidden_tags` from being assigned
    /// to combinatoric output partition `slot`.
    pub fn set_comb_forbidden_tags(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        forbidden_tags: u64,
    ) -> Result<&mut Self, RjrError> {
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() || slot >= j.forbidden_tags_for_child.len() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "invalid combinatoric tag slot {slot} on jigsaw '{}'",
                    j.name
                ),
            });
        }
        j.forbidden_tags_for_child[slot] = forbidden_tags;
        Ok(self)
    }

    /// Configures the search strategy (`Exhaustive` or `Beam { width }`) of a
    /// combinatoric jigsaw.
    pub fn set_comb_search_mode(
        &mut self,
        jigsaw: JigsawId,
        mode: CombinatoricSearchMode,
    ) -> Result<&mut Self, RjrError> {
        if let CombinatoricSearchMode::Beam { width } = mode {
            if width == 0 {
                return Err(RjrError::InvalidConfiguration {
                    message: "beam search width must be >= 1".to_owned(),
                });
            }
        }
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
        if !j.is_combinatoric() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set combinatoric search mode on invisible jigsaw '{}'",
                    j.name
                ),
            });
        }
        j.search_mode = mode;
        Ok(self)
    }

    /// Validates topology, resolves all group unknowns, initializes jigsaw
    /// dependencies and nested execution lists, and builds an immutable,
    /// reusable [`LabTree`] (`LabRecoFrame::InitializeTree` + `InitializeAnalysis`).
    pub fn build(mut self) -> Result<LabTree, RjrError> {
        // 1. Validate tree topology: acyclic, reachable, non-empty non-terminal frames,
        //    and exactly one Lab child (RestFrames LabFrame.cc:61-66).
        let mut visited = vec![false; self.frames.len()];
        validate_tree_dfs(&self.frames, self.lab_frame, &mut visited)?;
        for (idx, seen) in visited.iter().enumerate() {
            if !seen {
                return Err(RjrError::InvalidTopology {
                    message: format!(
                        "frame '{}' ({idx}) is unreachable from lab root",
                        self.frames[idx].name
                    ),
                });
            }
        }
        let lab_children = self.frames[self.lab_frame.0].children.len();
        if lab_children != 1 {
            return Err(RjrError::InvalidTopology {
                message: format!("lab frame must have exactly one child, found {lab_children}"),
            });
        }
        for f in &self.frames {
            if !f.kind.is_terminal() && f.children.is_empty() {
                return Err(RjrError::InvalidTopology {
                    message: format!(
                        "non-terminal frame '{}' ({:?}) has no child frames",
                        f.name, f.kind
                    ),
                });
            }
        }

        // 2. Collect groups in depth-first tree order (ReconstructionFrame.cc:155-160)
        //    and reject empty / unattached groups.
        let mut tree_group_order: Vec<usize> = Vec::new();
        collect_groups_dfs(&self.frames, self.lab_frame, &mut tree_group_order);

        for g in &self.groups {
            if g.frames().is_empty() || !tree_group_order.contains(&g.id().0) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("group '{}' has no frames attached in the tree", g.name()),
                });
            }
        }

        // 3. Allocate template state store and resolve unknowns in every tree group.
        let mut template_states = StateStore::new();
        for &g_idx in &tree_group_order {
            self.groups[g_idx].resolve_unknowns(&mut self.jigsaws, &mut template_states)?;
        }

        // Reject orphan/unused jigsaws that did not resolve any group state.
        for g in &self.groups {
            if let Some(&unused) = g.unresolved_jigsaws().first() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "jigsaw '{}' on group '{}' does not resolve any state in the tree",
                        self.jigsaws[unused.0].name,
                        g.name()
                    ),
                });
            }
        }
        for j in &self.jigsaws {
            if j.parent_state.is_none() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw '{}' does not resolve any state in the tree", j.name),
                });
            }
        }

        // 4. Create ungrouped VisibleStates and verify every Invisible frame has a group
        // (LabRecoFrame::InitializeTreeStates, LabRecoFrame.cc:134-177).
        let mut ungrouped_visible_states: Vec<StateId> = Vec::new();
        let mut vis_frames = Vec::new();
        collect_frames_dfs(
            &self.frames,
            self.lab_frame,
            Some(FrameKind::Visible),
            &mut vis_frames,
        );
        let mut vis_counter = 0usize;
        for f in vis_frames {
            if self.frames[f.0].group.is_none() {
                vis_counter += 1;
                let sid = template_states.allocate(
                    format!("{}_{vis_counter}", self.frames[self.lab_frame.0].name),
                    StateKind::Visible,
                );
                let st = template_states.get_mut(sid);
                st.add_frame(f);
                st.charge = self.frames[f.0].charge;
                ungrouped_visible_states.push(sid);
            }
        }

        let mut inv_frames = Vec::new();
        collect_frames_dfs(
            &self.frames,
            self.lab_frame,
            Some(FrameKind::Invisible),
            &mut inv_frames,
        );
        for f in inv_frames {
            if self.frames[f.0].group.is_none() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "invisible frame '{}' is not assigned to any InvisibleGroup",
                        self.frames[f.0].name
                    ),
                });
            }
        }

        // 5. Initialize jigsaw dependency states & nested execution order.
        let execution_order = initialize_all_jigsaws(
            &self.groups,
            &tree_group_order,
            &ungrouped_visible_states,
            &mut self.jigsaws,
            &template_states,
        )?;

        // 6. Initialize per-frame child states in exact ReconstructionFrame order
        // (InitializeVisibleStates + InitializeGroupStates, ReconstructionFrame.cc:162-216).
        let n_frames = self.frames.len();
        for f_idx in 0..n_frames {
            let children = self.frames[f_idx].children.clone();
            let mut frame_groups = Vec::new();
            collect_groups_dfs(&self.frames, FrameId(f_idx), &mut frame_groups);

            let mut all_child_states = Vec::with_capacity(children.len());
            for &child in &children {
                let mut states_for_child: Vec<StateId> = Vec::new();

                // Pass A: ungrouped visible states in DFS order (InitializeVisibleStates).
                let mut child_vis = Vec::new();
                collect_frames_dfs(
                    &self.frames,
                    child,
                    Some(FrameKind::Visible),
                    &mut child_vis,
                );
                for &vf in &child_vis {
                    if self.frames[vf.0].group.is_none() {
                        let sid = ungrouped_visible_states
                            .iter()
                            .copied()
                            .find(|&s| template_states.get(s).is_single_frame(vf))
                            .ok_or_else(|| RjrError::InvalidConfiguration {
                                message: format!(
                                    "missing ungrouped state for visible frame '{}'",
                                    self.frames[vf.0].name
                                ),
                            })?;
                        if !states_for_child.contains(&sid) {
                            states_for_child.push(sid);
                        }
                    }
                }

                // Pass B: grouped visible states in DFS order, followed by invisible
                // states in DFS order (InitializeGroupStates).
                let mut child_inv = Vec::new();
                collect_frames_dfs(
                    &self.frames,
                    child,
                    Some(FrameKind::Invisible),
                    &mut child_inv,
                );
                let mut combined = child_vis;
                for iv in child_inv {
                    if !combined.contains(&iv) {
                        combined.push(iv);
                    }
                }
                for &df in &combined {
                    for &g_idx in &frame_groups {
                        if self.groups[g_idx].contains_frame(df) {
                            let sid = self.groups[g_idx]
                                .get_child_state_for_frame(df, &template_states)
                                .ok_or_else(|| RjrError::InvalidConfiguration {
                                    message: format!(
                                        "group '{}' has no leaf state for frame '{}'",
                                        self.groups[g_idx].name(),
                                        self.frames[df.0].name
                                    ),
                                })?;
                            if !states_for_child.contains(&sid) {
                                states_for_child.push(sid);
                            }
                            break;
                        }
                    }
                }

                all_child_states.push(states_for_child);
            }
            self.frames[f_idx].child_states = all_child_states;
        }

        Ok(LabTree {
            tree_uid: next_tree_uid(),
            lab_frame: self.lab_frame,
            frames: self.frames,
            groups: self.groups,
            tree_group_order,
            jigsaws: self.jigsaws,
            execution_order,
            template_states,
            ungrouped_visible_states,
            max_combinatoric_trials: self.max_combinatoric_trials,
        })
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

#[cfg(feature = "serde")]
fn default_max_combinatoric_trials() -> usize {
    DEFAULT_MAX_COMBINATORIC_TRIALS
}

#[cfg(feature = "serde")]
#[derive(Serialize, Deserialize)]
struct JigsawRaw {
    id: JigsawId,
    name: String,
    title: String,
    group: GroupId,
    kind: JigsawKindWire,
    child_frames: Vec<Vec<FrameId>>,
    dep_frames: Vec<Vec<FrameId>>,
    parent_state: Option<StateId>,
    child_states: Vec<StateId>,
    dep_states: Vec<Vec<StateId>>,
    dependency_jigsaws: Vec<JigsawId>,
    execute_jigsaws: Vec<JigsawId>,
    min_for_child: Vec<usize>,
    excl_for_child: Vec<bool>,
    min_input_total: usize,
    excl_input_total: bool,
    charge_for_child: Vec<Option<Charge>>,
    charge_for_object: Vec<Option<Charge>>,
    #[serde(default)]
    required_tags_for_child: Vec<u64>,
    #[serde(default)]
    forbidden_tags_for_child: Vec<u64>,
    #[serde(default)]
    search_mode: CombinatoricSearchMode,
}

#[cfg(feature = "serde")]
impl JigsawRaw {
    fn from_jigsaw(j: &Jigsaw) -> Result<Self, String> {
        Ok(Self {
            id: j.id,
            name: j.name.clone(),
            title: j.title.clone(),
            group: j.group,
            kind: JigsawKindWire::from_kind(&j.kind)?,
            child_frames: j.child_frames.clone(),
            dep_frames: j.dep_frames.clone(),
            parent_state: j.parent_state,
            child_states: j.child_states.clone(),
            dep_states: j.dep_states.clone(),
            dependency_jigsaws: j.dependency_jigsaws.clone(),
            execute_jigsaws: j.execute_jigsaws.clone(),
            min_for_child: j.min_for_child.clone(),
            excl_for_child: j.excl_for_child.clone(),
            min_input_total: j.min_input_total,
            excl_input_total: j.excl_input_total,
            charge_for_child: j.charge_for_child.clone(),
            charge_for_object: j.charge_for_object.clone(),
            required_tags_for_child: j.required_tags_for_child.clone(),
            forbidden_tags_for_child: j.forbidden_tags_for_child.clone(),
            search_mode: j.search_mode,
        })
    }

    fn into_jigsaw(self, registry: Option<&RuleRegistry>) -> Result<Jigsaw, RjrError> {
        let kind = self.kind.into_kind(registry)?;
        let n_child = kind_n_children(&kind);
        let req_tags = if self.required_tags_for_child.is_empty() {
            vec![0; n_child]
        } else {
            self.required_tags_for_child
        };
        let forb_tags = if self.forbidden_tags_for_child.is_empty() {
            vec![0; n_child]
        } else {
            self.forbidden_tags_for_child
        };
        Ok(Jigsaw {
            id: self.id,
            name: self.name,
            title: self.title,
            group: self.group,
            kind,
            child_frames: self.child_frames,
            dep_frames: self.dep_frames,
            parent_state: self.parent_state,
            child_states: self.child_states,
            dep_states: self.dep_states,
            dependency_jigsaws: self.dependency_jigsaws,
            execute_jigsaws: self.execute_jigsaws,
            min_for_child: self.min_for_child,
            excl_for_child: self.excl_for_child,
            min_input_total: self.min_input_total,
            excl_input_total: self.excl_input_total,
            charge_for_child: self.charge_for_child,
            charge_for_object: self.charge_for_object,
            required_tags_for_child: req_tags,
            forbidden_tags_for_child: forb_tags,
            search_mode: self.search_mode,
        })
    }
}

#[cfg(feature = "serde")]
#[derive(Serialize, Deserialize)]
struct LabTreeRaw {
    lab_frame: FrameId,
    frames: Vec<FrameSpec>,
    groups: Vec<Group>,
    tree_group_order: Vec<usize>,
    jigsaws: Vec<JigsawRaw>,
    execution_order: Vec<JigsawId>,
    template_states: StateStore,
    ungrouped_visible_states: Vec<StateId>,
    #[serde(default = "default_max_combinatoric_trials")]
    max_combinatoric_trials: usize,
}

#[cfg(feature = "serde")]
impl Serialize for LabTree {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut raw_jigsaws = Vec::with_capacity(self.jigsaws.len());
        for j in &self.jigsaws {
            raw_jigsaws.push(JigsawRaw::from_jigsaw(j).map_err(serde::ser::Error::custom)?);
        }
        let raw = LabTreeRaw {
            lab_frame: self.lab_frame,
            frames: self.frames.clone(),
            groups: self.groups.clone(),
            tree_group_order: self.tree_group_order.clone(),
            jigsaws: raw_jigsaws,
            execution_order: self.execution_order.clone(),
            template_states: self.template_states.clone(),
            ungrouped_visible_states: self.ungrouped_visible_states.clone(),
            max_combinatoric_trials: self.max_combinatoric_trials,
        };
        raw.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl TryFrom<LabTreeRaw> for LabTree {
    type Error = RjrError;

    fn try_from(raw: LabTreeRaw) -> Result<Self, Self::Error> {
        raw.into_lab_tree(None)
    }
}

#[cfg(feature = "serde")]
impl LabTreeRaw {
    fn into_lab_tree(self, registry: Option<&RuleRegistry>) -> Result<LabTree, RjrError> {
        let n_frames = self.frames.len();
        let n_groups = self.groups.len();
        let n_jigsaws = self.jigsaws.len();
        let n_states = self.template_states.len();

        if n_frames == 0 || self.lab_frame.0 >= n_frames {
            return Err(RjrError::InvalidTopology {
                message: format!(
                    "invalid lab_frame {} for tree with {n_frames} frames",
                    self.lab_frame.0
                ),
            });
        }
        if self.frames[self.lab_frame.0].kind != FrameKind::Lab
            || self.frames[self.lab_frame.0].parent.is_some()
        {
            return Err(RjrError::InvalidTopology {
                message: "root lab_frame must have FrameKind::Lab and no parent".to_owned(),
            });
        }
        if self.max_combinatoric_trials == 0 {
            return Err(RjrError::InvalidConfiguration {
                message: "max_combinatoric_trials must be >= 1".to_owned(),
            });
        }

        // Validate every frame record and all FrameId / GroupId / StateId indices.
        for (idx, f) in self.frames.iter().enumerate() {
            if f.id != FrameId(idx) {
                return Err(RjrError::InvalidTopology {
                    message: format!("frame at index {idx} has mismatched id {}", f.id),
                });
            }
            if !f.min_mass.is_finite() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("frame '{}' has non-finite min_mass", f.name),
                });
            }
            if idx != self.lab_frame.0 {
                if f.kind == FrameKind::Lab {
                    return Err(RjrError::InvalidTopology {
                        message: format!("non-root frame '{}' has FrameKind::Lab", f.name),
                    });
                }
                match f.parent {
                    Some(p) if p.0 < n_frames => {}
                    _ => {
                        return Err(RjrError::InvalidTopology {
                            message: format!(
                                "frame '{}' has missing or out-of-range parent",
                                f.name
                            ),
                        });
                    }
                }
            }
            if f.kind.is_terminal() && !f.children.is_empty() {
                return Err(RjrError::InvalidTopology {
                    message: format!("terminal frame '{}' cannot have children", f.name),
                });
            }
            if !f.kind.is_terminal() && f.children.is_empty() {
                return Err(RjrError::InvalidTopology {
                    message: format!("non-terminal frame '{}' has no children", f.name),
                });
            }
            if f.child_states.len() != f.children.len() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "frame '{}' child_states len ({}) != children len ({})",
                        f.name,
                        f.child_states.len(),
                        f.children.len()
                    ),
                });
            }
            for &c in &f.children {
                if c.0 >= n_frames {
                    return Err(RjrError::InvalidTopology {
                        message: format!(
                            "frame '{}' child id {} out of range ({n_frames})",
                            f.name, c.0
                        ),
                    });
                }
                if self.frames[c.0].parent != Some(f.id) {
                    return Err(RjrError::InvalidTopology {
                        message: format!(
                            "frame '{}' child '{}' does not point back to parent",
                            f.name, self.frames[c.0].name
                        ),
                    });
                }
            }
            for slot in &f.child_states {
                for &sid in slot {
                    if sid.0 >= n_states {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "frame '{}' child state id {} out of range ({n_states})",
                                f.name, sid.0
                            ),
                        });
                    }
                }
            }
            if let Some(g) = f.group {
                if g.0 >= n_groups {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "frame '{}' group id {} out of range ({n_groups})",
                            f.name, g.0
                        ),
                    });
                }
            } else if f.kind.is_invisible() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("invisible frame '{}' has no owning group", f.name),
                });
            }
        }

        // Acyclic & reachable from lab_frame, and lab_frame has exactly 1 child.
        let mut visited = vec![false; n_frames];
        validate_tree_dfs(&self.frames, self.lab_frame, &mut visited)?;
        for (idx, &seen) in visited.iter().enumerate() {
            if !seen {
                return Err(RjrError::InvalidTopology {
                    message: format!(
                        "frame '{}' ({idx}) is unreachable from lab root",
                        self.frames[idx].name
                    ),
                });
            }
        }
        let lab_children = self.frames[self.lab_frame.0].children.len();
        if lab_children != 1 {
            return Err(RjrError::InvalidTopology {
                message: format!("lab frame must have exactly one child, found {lab_children}"),
            });
        }

        // Validate groups.
        for (idx, g) in self.groups.iter().enumerate() {
            if g.id() != GroupId(idx) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("group at index {idx} has mismatched id {}", g.id()),
                });
            }
            if g.frames().is_empty() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("group '{}' has no frames", g.name()),
                });
            }
            if let Some(cg) = g.as_combinatoric() {
                if cg.constraints.len() != cg.frames.len() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric group '{}' constraints len ({}) != frames len ({})",
                            cg.name,
                            cg.constraints.len(),
                            cg.frames.len()
                        ),
                    });
                }
            }
            let expected_inv = g.as_invisible().is_some();
            for &fid in g.frames() {
                if fid.0 >= n_frames {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("group '{}' frame id {} out of range", g.name(), fid.0),
                    });
                }
                let f = &self.frames[fid.0];
                if f.group != Some(g.id()) {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "group '{}' references frame '{}' whose group is {:?}",
                            g.name(),
                            f.name,
                            f.group
                        ),
                    });
                }
                if expected_inv && !f.kind.is_invisible() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "invisible group '{}' contains non-invisible frame '{}'",
                            g.name(),
                            f.name
                        ),
                    });
                }
                if !expected_inv && !f.kind.is_visible() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric group '{}' contains non-visible frame '{}'",
                            g.name(),
                            f.name
                        ),
                    });
                }
            }
            match g.parent_state() {
                Some(ps) if ps.0 < n_states => {}
                _ => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "group '{}' has missing or out-of-range parent_state",
                            g.name()
                        ),
                    });
                }
            }
            for &sid in g.states() {
                if sid.0 >= n_states {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("group '{}' state id {} out of range", g.name(), sid.0),
                    });
                }
            }
            for &jid in g.jigsaws() {
                if jid.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("group '{}' jigsaw id {} out of range", g.name(), jid.0),
                    });
                }
            }
        }

        // Validate tree_group_order.
        let mut seen_groups = vec![false; n_groups];
        for &g_idx in &self.tree_group_order {
            if g_idx >= n_groups || seen_groups[g_idx] {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "invalid or duplicate group index {g_idx} in tree_group_order"
                    ),
                });
            }
            seen_groups[g_idx] = true;
        }
        if seen_groups.iter().any(|&s| !s) {
            return Err(RjrError::InvalidConfiguration {
                message: "tree_group_order does not cover all groups".to_owned(),
            });
        }

        // Resolve and validate jigsaws.
        let mut jigsaws = Vec::with_capacity(n_jigsaws);
        for (idx, jraw) in self.jigsaws.into_iter().enumerate() {
            let j = jraw.into_jigsaw(registry)?;
            if j.id != JigsawId(idx) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw at index {idx} has mismatched id {}", j.id),
                });
            }
            if j.group.0 >= n_groups {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw '{}' group id {} out of range", j.name, j.group.0),
                });
            }
            validate_jigsaw_kind(&j.kind)?;
            let is_inv = kind_is_invisible(&j.kind);
            if is_inv != self.groups[j.group.0].as_invisible().is_some() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "jigsaw '{}' kind is incompatible with group '{}'",
                        j.name,
                        self.groups[j.group.0].name()
                    ),
                });
            }
            let expected_children = kind_n_children(&j.kind);
            let expected_deps = kind_n_dep_slots(&j.kind);
            if j.child_frames.len() != expected_children
                || j.child_states.len() != expected_children
                || j.dep_frames.len() != expected_deps
                || j.dep_states.len() != expected_deps
            {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw '{}' slot counts do not match its kind", j.name),
                });
            }
            match j.parent_state {
                Some(ps) if ps.0 < n_states => {}
                _ => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "jigsaw '{}' has missing or out-of-range parent_state",
                            j.name
                        ),
                    });
                }
            }
            for slot in &j.child_frames {
                for &fid in slot {
                    if fid.0 >= n_frames {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' child_frame {} out of range",
                                j.name, fid.0
                            ),
                        });
                    }
                }
            }
            for slot in &j.dep_frames {
                for &fid in slot {
                    if fid.0 >= n_frames {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' dep_frame {} out of range",
                                j.name, fid.0
                            ),
                        });
                    }
                }
            }
            for &sid in &j.child_states {
                if sid.0 >= n_states {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("jigsaw '{}' child_state {} out of range", j.name, sid.0),
                    });
                }
            }
            for slot in &j.dep_states {
                for &sid in slot {
                    if sid.0 >= n_states {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' dep_state {} out of range",
                                j.name, sid.0
                            ),
                        });
                    }
                }
            }
            for &dj in &j.dependency_jigsaws {
                if dj.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "jigsaw '{}' dependency_jigsaw {} out of range",
                            j.name, dj.0
                        ),
                    });
                }
            }
            for &ej in &j.execute_jigsaws {
                if ej.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "jigsaw '{}' execute_jigsaw {} out of range",
                            j.name, ej.0
                        ),
                    });
                }
            }
            if !is_inv {
                if j.min_for_child.len() != expected_children
                    || j.excl_for_child.len() != expected_children
                    || j.charge_for_child.len() != expected_children
                    || j.charge_for_object.len() != expected_deps
                    || j.required_tags_for_child.len() != expected_children
                    || j.forbidden_tags_for_child.len() != expected_children
                {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric jigsaw '{}' constraint vector lengths do not match slot counts",
                            j.name
                        ),
                    });
                }
                if let CombinatoricSearchMode::Beam { width: 0 } = j.search_mode {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("jigsaw '{}' beam width must be >= 1", j.name),
                    });
                }
            }
            jigsaws.push(j);
        }

        // Verify execute_jigsaws graph is acyclic.
        let mut j_color = vec![0u8; n_jigsaws]; // 0 = unvisited, 1 = visiting, 2 = done
        for idx in 0..n_jigsaws {
            if j_color[idx] == 0 {
                validate_jigsaw_exec_acyclic(&jigsaws, idx, &mut j_color)?;
            }
        }

        // Validate execution_order.
        let mut seen_exec = vec![false; n_jigsaws];
        for &jid in &self.execution_order {
            if jid.0 >= n_jigsaws || seen_exec[jid.0] {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("invalid or duplicate jigsaw {} in execution_order", jid.0),
                });
            }
            seen_exec[jid.0] = true;
        }

        // Validate template_states integrity and acyclicity.
        for (idx, st) in self.template_states.as_slice().iter().enumerate() {
            if st.id != StateId(idx) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("template state at index {idx} has mismatched id {}", st.id),
                });
            }
            if !st.p.is_finite() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("template state {} has non-finite four-vector", st.id),
                });
            }
            for &fid in &st.frames {
                if fid.0 >= n_frames {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("template state {} frame {} out of range", st.id, fid.0),
                    });
                }
            }
            if let Some(pj) = st.parent_jigsaw {
                if pj.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "template state {} parent_jigsaw {} out of range",
                            st.id, pj.0
                        ),
                    });
                }
            }
            if let Some(cj) = st.child_jigsaw {
                if cj.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "template state {} child_jigsaw {} out of range",
                            st.id, cj.0
                        ),
                    });
                }
            }
            for &eid in &st.elements {
                if eid.0 >= n_states || eid == st.id {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("template state {} has invalid element {}", st.id, eid.0),
                    });
                }
            }
        }
        let mut st_color = vec![0u8; n_states];
        for idx in 0..n_states {
            if st_color[idx] == 0 {
                validate_state_elements_acyclic(&self.template_states, idx, &mut st_color)?;
            }
        }
        let mut mm_color = vec![0u8; n_states];
        for idx in 0..n_states {
            if mm_color[idx] == 0 {
                validate_state_min_mass_acyclic(
                    &self.template_states,
                    &jigsaws,
                    idx,
                    &mut mm_color,
                )?;
            }
        }

        // Validate ungrouped_visible_states.
        for &sid in &self.ungrouped_visible_states {
            if sid.0 >= n_states {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("ungrouped visible state {} out of range", sid.0),
                });
            }
            let st = self.template_states.get(sid);
            if st.frames.len() != 1 {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "ungrouped visible state {} must cover exactly 1 frame",
                        sid.0
                    ),
                });
            }
            let f = &self.frames[st.frames[0].0];
            if !f.kind.is_visible() || f.group.is_some() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "ungrouped visible state {} references non-ungrouped-visible frame '{}'",
                        sid.0, f.name
                    ),
                });
            }
        }

        Ok(LabTree {
            tree_uid: next_tree_uid(),
            lab_frame: self.lab_frame,
            frames: self.frames,
            groups: self.groups,
            tree_group_order: self.tree_group_order,
            jigsaws,
            execution_order: self.execution_order,
            template_states: self.template_states,
            ungrouped_visible_states: self.ungrouped_visible_states,
            max_combinatoric_trials: self.max_combinatoric_trials,
        })
    }
}

#[cfg(feature = "serde")]
fn validate_jigsaw_exec_acyclic(
    jigsaws: &[Jigsaw],
    idx: usize,
    color: &mut [u8],
) -> Result<(), RjrError> {
    color[idx] = 1;
    for &ej in &jigsaws[idx].execute_jigsaws {
        match color[ej.0] {
            1 => {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("cycle in execute_jigsaws involving '{}'", jigsaws[idx].name),
                });
            }
            0 => validate_jigsaw_exec_acyclic(jigsaws, ej.0, color)?,
            _ => {}
        }
    }
    color[idx] = 2;
    Ok(())
}

#[cfg(feature = "serde")]
fn validate_state_elements_acyclic(
    store: &StateStore,
    idx: usize,
    color: &mut [u8],
) -> Result<(), RjrError> {
    color[idx] = 1;
    for &eid in &store.get(StateId(idx)).elements {
        match color[eid.0] {
            1 => {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("cycle in state elements involving state {idx}"),
                });
            }
            0 => validate_state_elements_acyclic(store, eid.0, color)?,
            _ => {}
        }
    }
    color[idx] = 2;
    Ok(())
}

#[cfg(feature = "serde")]
fn validate_state_min_mass_acyclic(
    store: &StateStore,
    jigsaws: &[Jigsaw],
    idx: usize,
    color: &mut [u8],
) -> Result<(), RjrError> {
    color[idx] = 1;
    if let Some(cj) = store.get(StateId(idx)).child_jigsaw {
        for &csid in &jigsaws[cj.0].child_states {
            match color[csid.0] {
                1 => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("cycle in state child_jigsaw graph involving state {idx}"),
                    });
                }
                0 => validate_state_min_mass_acyclic(store, jigsaws, csid.0, color)?,
                _ => {}
            }
        }
    }
    color[idx] = 2;
    Ok(())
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

    /// Serializes this `LabTree` as a compact JSON string.
    ///
    /// Trees containing anonymous custom jigsaw rules cannot be serialized;
    /// register them with a stable `rule_name` (via `add_named_*` or
    /// `InvisibleRule::rule_name` / `CombinatoricRule::rule_name`) to enable
    /// round-tripping with [`Self::from_json_str_with_registry`].
    #[cfg(feature = "serde")]
    pub fn to_json_string(&self) -> Result<String, RjrError> {
        serde_json::to_string(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize LabTree: {e}"),
        })
    }

    /// Serializes this `LabTree` as a pretty-printed JSON string.
    #[cfg(feature = "serde")]
    pub fn to_json_pretty(&self) -> Result<String, RjrError> {
        serde_json::to_string_pretty(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize LabTree: {e}"),
        })
    }

    /// Deserializes and validates a `LabTree` from JSON (built-in jigsaws only).
    #[cfg(feature = "serde")]
    pub fn from_json_str(json: &str) -> Result<Self, RjrError> {
        let raw: LabTreeRaw = serde_json::from_str(json).map_err(|e| RjrError::Io {
            message: format!("failed to parse LabTree JSON: {e}"),
        })?;
        raw.into_lab_tree(None)
    }

    /// Deserializes and validates a `LabTree` from JSON, resolving named custom
    /// jigsaw rules against `registry`.
    #[cfg(feature = "serde")]
    pub fn from_json_str_with_registry(
        json: &str,
        registry: &RuleRegistry,
    ) -> Result<Self, RjrError> {
        let raw: LabTreeRaw = serde_json::from_str(json).map_err(|e| RjrError::Io {
            message: format!("failed to parse LabTree JSON: {e}"),
        })?;
        raw.into_lab_tree(Some(registry))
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

/// Performs exact recursive `RestFrames` frame reconstruction using reusable
/// workspace scratch buffers (`active_child_states` and `assembled`).
pub(crate) fn reconstruct_tree_with(
    tree: &LabTree,
    store: &mut StateStore,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    assembled: &mut Vec<bool>,
) -> Result<Vec<SolvedFrame>, RjrError> {
    let mut solved: Vec<SolvedFrame> = tree
        .frames
        .iter()
        .map(|f| SolvedFrame {
            id: f.id,
            name: f.name.clone(),
            title: f.title.clone(),
            kind: f.kind,
            parent: f.parent,
            children: f.children.clone(),
            prod_frame: f.parent.unwrap_or(tree.lab_frame),
            p_in_prod: FourVector::ZERO,
            child_boosts: vec![Vec3::ZERO; f.children.len()],
            parent_boost: Vec3::ZERO,
            is_generated: false,
            charge: f.charge,
            source_element_state: None,
        })
        .collect();

    // Reset active_child_states in place from tree template without reallocating outer/inner Vecs.
    let n_static = tree.frames.len();
    active_child_states.truncate(n_static);
    if active_child_states.len() < n_static {
        active_child_states.resize_with(n_static, Vec::new);
    }
    for (dst_frame, f) in active_child_states.iter_mut().zip(&tree.frames) {
        let n_ch = f.child_states.len();
        dst_frame.truncate(n_ch);
        if dst_frame.len() < n_ch {
            dst_frame.resize_with(n_ch, Vec::new);
        }
        for (dst_slot, src_slot) in dst_frame.iter_mut().zip(&f.child_states) {
            dst_slot.clear();
            dst_slot.extend_from_slice(src_slot);
        }
    }

    // One flag per static frame: the exact analogue of `SelfAssemblingRecoFrame::m_NewEvent`.
    assembled.clear();
    assembled.resize(n_static, false);

    reconstruct_recursive(
        tree.lab_frame,
        tree.lab_frame,
        &mut solved,
        active_child_states,
        store,
        assembled,
    )?;

    Ok(solved)
}

fn reconstruct_recursive(
    frame_id: FrameId,
    lab_id: FrameId,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    store: &mut StateStore,
    assembled: &mut [bool],
) -> Result<(), RjrError> {
    // Generated frames (ids past `assembled.len()`) are never self-assembling.
    let is_self_assembling = solved[frame_id.0].kind == FrameKind::SelfAssembling
        && !assembled.get(frame_id.0).copied().unwrap_or(true);

    if is_self_assembling {
        // Mirror `SelfAssemblingRecoFrame::m_NewEvent = false` BEFORE the disassembled pass
        // so nested `SelfAssembling` frames are assembled exactly once per event.
        assembled[frame_id.0] = true;

        // 1. Run full disassembled AnalyzeEventRecursive pass first, preserving
        //    original leaf m_P / prod_frame.
        reconstruct_recursive(
            frame_id,
            lab_id,
            solved,
            active_child_states,
            store,
            assembled,
        )?;

        // 2. Assemble: expand combinatoric states and cluster N > 2 hemispheres.
        assemble_self_frame(frame_id, solved, active_child_states, store)?;
    }

    // Standard ReconstructionFrame::ReconstructFrame (ReconstructionFrame.cc:262-298).
    let n_children = solved[frame_id.0].children.len();
    solved[frame_id.0].child_boosts.clear();
    solved[frame_id.0]
        .child_boosts
        .resize(n_children, Vec3::ZERO);
    let mut p_tot = FourVector::ZERO;

    for (i, child_states_i) in active_child_states[frame_id.0]
        .iter()
        .enumerate()
        .take(n_children)
    {
        let child_id = solved[frame_id.0].children[i];
        let p_raw = store.sum_four_vectors(child_states_i);
        let terminal = solved[child_id.0].kind.is_terminal();

        // Compute boost vector from unnormalized sum before state_clamped (ReconstructionFrame.cc:274-287).
        let boost = if terminal || p_raw.m() <= MIN_BOOSTABLE_MASS {
            Vec3::ZERO
        } else {
            p_raw.boost_vector()
        };
        let p_clamped = p_raw.state_clamped();

        solved[frame_id.0].child_boosts[i] = boost;
        solved[child_id.0].parent_boost = -boost;
        solved[child_id.0].p_in_prod = p_clamped;
        solved[child_id.0].prod_frame = frame_id;

        p_tot += p_clamped;

        if solved[child_id.0].kind.is_visible() {
            solved[child_id.0].charge = store.sum_charges(child_states_i);
        }
    }

    if frame_id == lab_id {
        solved[frame_id.0].p_in_prod = p_tot;
        solved[frame_id.0].prod_frame = lab_id;
    }

    // Standard ReconstructionFrame::AnalyzeEventRecursive (ReconstructionFrame.cc:312-332).
    for i in 0..n_children {
        let child_id = solved[frame_id.0].children[i];
        let boost = solved[frame_id.0].child_boosts[i];
        let terminal = solved[child_id.0].kind.is_terminal();

        if !terminal {
            let neg_b = -boost;
            if is_valid_boost(neg_b) {
                store.boost_list(&active_child_states[frame_id.0][i], neg_b);
            }
        }

        reconstruct_recursive(
            child_id,
            lab_id,
            solved,
            active_child_states,
            store,
            assembled,
        )?;

        if !terminal && is_valid_boost(boost) {
            store.boost_list(&active_child_states[frame_id.0][i], boost);
        }
    }

    Ok(())
}

/// `SelfAssemblingRecoFrame::Assemble` + `AssembleRecursive`
/// (`SelfAssemblingRecoFrame.cc:111-283`).
fn assemble_self_frame(
    sa_id: FrameId,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    store: &StateStore,
) -> Result<(), RjrError> {
    let sa_name = solved[sa_id.0].name.clone();
    let sa_title = solved[sa_id.0].title.clone();
    let orig_children = solved[sa_id.0].children.clone();
    let orig_child_states = active_child_states[sa_id.0].clone();

    let mut vis_counter = 0usize;
    let mut decay_counter = 0usize;

    // Entries: (frame_id, clustering_four_vector, leaf_states, is_expanded_visible)
    let mut items: Vec<(FrameId, FourVector, Vec<StateId>, bool)> = Vec::new();

    for (i, &child_id) in orig_children.iter().enumerate() {
        let c_states = &orig_child_states[i];
        let mut expanded = false;

        if c_states.len() == 1
            && solved[child_id.0].kind.is_visible()
            && store.get(c_states[0]).kind == StateKind::Combinatoric
        {
            let elems = &store.get(c_states[0]).elements;
            if !elems.is_empty() {
                expanded = true;
                let base_name = solved[child_id.0].name.clone();
                let base_title = solved[child_id.0].title.clone();
                for &elem_sid in elems {
                    vis_counter += 1;
                    let new_id = FrameId(solved.len());
                    solved.push(SolvedFrame {
                        id: new_id,
                        name: format!("{base_name}_{vis_counter}"),
                        title: format!("#left({base_title}#right)_{{{vis_counter}}}"),
                        kind: FrameKind::Visible,
                        parent: None,
                        children: Vec::new(),
                        prod_frame: sa_id,
                        p_in_prod: FourVector::ZERO,
                        child_boosts: Vec::new(),
                        parent_boost: Vec3::ZERO,
                        is_generated: true,
                        charge: store.charge(elem_sid),
                        source_element_state: Some(elem_sid),
                    });
                    active_child_states.push(Vec::new());

                    let mut v = store.four_vector(elem_sid);
                    if v.m() < 0.0 {
                        v = FourVector::from_vect_m(v.vect(), 0.0);
                    }
                    items.push((new_id, v, vec![elem_sid], true));
                }
            }
        }

        if !expanded {
            let mut v = store.sum_four_vectors(c_states);
            if v.m() < 0.0 {
                v = FourVector::from_vect_m(v.vect(), 0.0);
            }
            items.push((child_id, v, c_states.clone(), false));
        }
    }

    // Clear `sa_id`'s active children (keeping original children's disassembled m_P intact!).
    solved[sa_id.0].children.clear();
    active_child_states[sa_id.0].clear();

    let frames: Vec<FrameId> = items.iter().map(|x| x.0).collect();
    let ps: Vec<FourVector> = items.iter().map(|x| x.1).collect();
    let leaf_info: Vec<(FrameId, Vec<StateId>, bool)> = items
        .into_iter()
        .map(|(f, _, st, exp)| (f, st, exp))
        .collect();

    assemble_recursive(
        sa_id,
        &sa_name,
        &sa_title,
        &frames,
        &ps,
        &mut decay_counter,
        solved,
        active_child_states,
    )?;

    rebuild_assembled_child_states(sa_id, &leaf_info, solved, active_child_states);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_recursive(
    parent_id: FrameId,
    sa_name: &str,
    sa_title: &str,
    frames: &[FrameId],
    ps: &[FourVector],
    decay_counter: &mut usize,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
) -> Result<(), RjrError> {
    let n_input = frames.len();
    if n_input <= 2 {
        for &f in frames {
            solved[parent_id.0].children.push(f);
            solved[f.0].parent = Some(parent_id);
        }
        return Ok(());
    }

    let mut tot = FourVector::ZERO;
    for &p in ps {
        tot += p;
    }
    let mut boost = tot.boost_vector();
    if !is_valid_boost(boost) {
        boost = Vec3::ZERO;
    }

    let mut boosted_ps: Vec<FourVector> = Vec::with_capacity(n_input);
    for &p in ps {
        let mut v = p;
        if v.m() < 0.0 {
            v = FourVector::from_vect_m(v.vect(), v.m());
        }
        v.boost_in_place(-boost);
        boosted_ps.push(v);
    }

    let mut ip_max = [0usize; 2];
    let mut jp_max = [0usize; 2];
    let mut val_max = -1.0_f64;

    for ip0 in 0..(n_input - 1) {
        for ip1 in (ip0 + 1)..n_input {
            let n_ref = boosted_ps[ip0].vect().cross(boosted_ps[ip1].vect());
            let mut n_hem = [0usize; 2];
            let mut hem = [FourVector::ZERO; 2];
            for (i, &bp) in boosted_ps.iter().enumerate() {
                if i == ip0 || i == ip1 {
                    continue;
                }
                let ihem = usize::from(bp.vect().dot(n_ref) > 0.0);
                n_hem[ihem] += 1;
                hem[ihem] += bp;
            }
            for jp0 in 0..2 {
                for jp1 in 0..2 {
                    if jp0 == jp1 && n_hem[(jp0 + 1) % 2] == 0 {
                        continue;
                    }
                    let mut hem_probes = hem;
                    hem_probes[jp0] += boosted_ps[ip0];
                    hem_probes[jp1] += boosted_ps[ip1];
                    let val = hem_probes[0].p() + hem_probes[1].p();
                    if val > val_max {
                        val_max = val;
                        ip_max = [ip0, ip1];
                        jp_max = [jp0, jp1];
                    }
                }
            }
        }
    }

    if val_max < 0.0 {
        return Err(RjrError::InvalidInput {
            message: format!("SelfAssemblingRecoFrame '{sa_name}' found no valid hemisphere split"),
        });
    }

    let mut child_frames: [Vec<FrameId>; 2] = [Vec::new(), Vec::new()];
    let mut child_ps: [Vec<FourVector>; 2] = [Vec::new(), Vec::new()];
    let mut hem = [FourVector::ZERO; 2];

    for k in 0..2 {
        let side = jp_max[k];
        child_frames[side].push(frames[ip_max[k]]);
        child_ps[side].push(boosted_ps[ip_max[k]]);
        hem[side] += boosted_ps[ip_max[k]];
    }

    let n_ref = boosted_ps[ip_max[0]]
        .vect()
        .cross(boosted_ps[ip_max[1]].vect());
    for (i, &bp) in boosted_ps.iter().enumerate() {
        if i == ip_max[0] || i == ip_max[1] {
            continue;
        }
        let ihem = usize::from(bp.vect().dot(n_ref) > 0.0);
        child_frames[ihem].push(frames[i]);
        child_ps[ihem].push(bp);
        hem[ihem] += bp;
    }

    // Heavier hemisphere placed first (SelfAssemblingRecoFrame.cc:272-282).
    let flip = usize::from(hem[1].m() > hem[0].m());
    for i in 0..2 {
        let j = (i + flip) % 2;
        if child_frames[j].len() == 1 {
            let leaf = child_frames[j][0];
            solved[parent_id.0].children.push(leaf);
            solved[leaf.0].parent = Some(parent_id);
        } else {
            *decay_counter += 1;
            let new_decay = FrameId(solved.len());
            solved.push(SolvedFrame {
                id: new_decay,
                name: format!("{sa_name}_{decay_counter}"),
                title: format!("#left({sa_title}#right)_{{{decay_counter}}}"),
                kind: FrameKind::Decay,
                parent: Some(parent_id),
                children: Vec::new(),
                prod_frame: parent_id,
                p_in_prod: FourVector::ZERO,
                child_boosts: Vec::new(),
                parent_boost: Vec3::ZERO,
                is_generated: true,
                charge: Charge::ZERO,
                source_element_state: None,
            });
            active_child_states.push(Vec::new());
            solved[parent_id.0].children.push(new_decay);

            assemble_recursive(
                new_decay,
                sa_name,
                sa_title,
                &child_frames[j],
                &child_ps[j],
                decay_counter,
                solved,
                active_child_states,
            )?;
        }
    }

    Ok(())
}

fn rebuild_assembled_child_states(
    node_id: FrameId,
    leaf_info: &[(FrameId, Vec<StateId>, bool)],
    solved: &[SolvedFrame],
    active_child_states: &mut [Vec<Vec<StateId>>],
) {
    let children = solved[node_id.0].children.clone();
    let mut new_child_states = Vec::with_capacity(children.len());

    for &child in &children {
        let mut states_for_child = Vec::new();
        let mut leaves = Vec::new();
        collect_assembled_leaves(child, leaf_info, solved, &mut leaves);

        // Pass 1: expanded / ungrouped visible states first in DFS order.
        for &(_, ref sids, is_expanded) in &leaves {
            if is_expanded {
                for &sid in sids {
                    if !states_for_child.contains(&sid) {
                        states_for_child.push(sid);
                    }
                }
            }
        }
        // Pass 2: non-expanded leaf states in DFS order.
        for &(_, ref sids, is_expanded) in &leaves {
            if !is_expanded {
                for &sid in sids {
                    if !states_for_child.contains(&sid) {
                        states_for_child.push(sid);
                    }
                }
            }
        }
        new_child_states.push(states_for_child);

        if solved[child.0].is_generated && solved[child.0].kind == FrameKind::Decay {
            rebuild_assembled_child_states(child, leaf_info, solved, active_child_states);
        }
    }

    active_child_states[node_id.0] = new_child_states;
}

fn collect_assembled_leaves(
    node_id: FrameId,
    leaf_info: &[(FrameId, Vec<StateId>, bool)],
    solved: &[SolvedFrame],
    out: &mut Vec<(FrameId, Vec<StateId>, bool)>,
) {
    if let Some((_, sids, is_exp)) = leaf_info.iter().find(|(f, _, _)| *f == node_id) {
        out.push((node_id, sids.clone(), *is_exp));
        return;
    }
    for &c in &solved[node_id.0].children {
        collect_assembled_leaves(c, leaf_info, solved, out);
    }
}

/// Computes the exact edge-boost list along the unique tree path from `from` to
/// `to` via their lowest common ancestor (matching `RestFrame::FindPathToFrame`,
/// `RestFrame.cc:379-407`).
pub(crate) fn path_boosts_lca(
    solved: &[SolvedFrame],
    from: FrameId,
    to: FrameId,
) -> Result<Vec<Vec3>, RjrError> {
    if from.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: from.0 });
    }
    if to.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: to.0 });
    }
    if from == to {
        return Ok(Vec::new());
    }

    let from_chain = ancestors_from_root(solved, from);
    let to_chain = ancestors_from_root(solved, to);

    let mut common = 0usize;
    let min_len = from_chain.len().min(to_chain.len());
    while common < min_len && from_chain[common] == to_chain[common] {
        common += 1;
    }
    if common == 0 {
        return Err(RjrError::InvalidTopology {
            message: format!("no tree path between frames {from} and {to}"),
        });
    }

    let mut boosts = Vec::new();
    for &node in from_chain[common..].iter().rev() {
        boosts.push(solved[node.0].parent_boost);
    }
    for &node in &to_chain[common..] {
        boosts.push(-solved[node.0].parent_boost);
    }

    Ok(boosts)
}

fn ancestors_from_root(solved: &[SolvedFrame], mut node: FrameId) -> Vec<FrameId> {
    let mut chain = Vec::new();
    let mut guard = 0usize;
    loop {
        chain.push(node);
        guard += 1;
        if guard > solved.len() + 1 {
            break;
        }
        match solved[node.0].parent {
            Some(p) => node = p,
            None => break,
        }
    }
    chain.reverse();
    chain
}

/// Exact `RestFrame::GetFourVector(ref_frame)` (`RestFrame.cc:451-488`).
pub(crate) fn query_four_vector_in(
    solved: &[SolvedFrame],
    frame: FrameId,
    ref_frame: FrameId,
) -> Result<FourVector, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    let mut v = sf.p_in_prod;
    if v.e <= MIN_FRAME_ENERGY {
        return Ok(FourVector::ZERO);
    }
    if ref_frame == sf.prod_frame {
        return Ok(v);
    }
    let boosts = path_boosts_lca(solved, sf.prod_frame, ref_frame)?;
    for b in boosts {
        if is_valid_boost(b) {
            v.boost_in_place(-b);
        }
    }
    Ok(v)
}

/// Exact `RestFrame::GetFourVector(P, def_frame)` (`RestFrame.cc:595-631`).
pub(crate) fn query_boost_four_vector(
    solved: &[SolvedFrame],
    mut p: FourVector,
    from_frame: FrameId,
    to_frame: FrameId,
) -> Result<FourVector, RjrError> {
    if from_frame == to_frame {
        if from_frame.0 >= solved.len() {
            return Err(RjrError::UnknownFrame { id: from_frame.0 });
        }
        return Ok(p);
    }
    let boosts = path_boosts_lca(solved, from_frame, to_frame)?;
    for b in boosts {
        if is_valid_boost(b) {
            p.boost_in_place(-b);
        }
    }
    Ok(p)
}

/// Exact `RestFrame::GetVisibleFourVector(ref_frame)` (`RestFrame.cc:490-515`).
pub(crate) fn query_visible_four_vector_in(
    solved: &[SolvedFrame],
    frame: FrameId,
    ref_frame: FrameId,
) -> Result<FourVector, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    if sf.kind.is_visible() {
        return query_four_vector_in(solved, frame, ref_frame);
    }
    let mut sum = FourVector::ZERO;
    for &c in &sf.children {
        let mut vis = Vec::new();
        collect_solved_frames_dfs(solved, c, Some(FrameKind::Visible), &mut vis);
        for vf in vis {
            sum += query_four_vector_in(solved, vf, ref_frame)?;
        }
    }
    Ok(sum)
}

/// Exact `RestFrame::GetInvisibleFourVector(ref_frame)` (`RestFrame.cc:517-542`).
pub(crate) fn query_invisible_four_vector_in(
    solved: &[SolvedFrame],
    frame: FrameId,
    ref_frame: FrameId,
) -> Result<FourVector, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    if sf.kind.is_invisible() {
        return query_four_vector_in(solved, frame, ref_frame);
    }
    let mut sum = FourVector::ZERO;
    for &c in &sf.children {
        let mut inv = Vec::new();
        collect_solved_frames_dfs(solved, c, Some(FrameKind::Invisible), &mut inv);
        for iv in inv {
            sum += query_four_vector_in(solved, iv, ref_frame)?;
        }
    }
    Ok(sum)
}

/// Exact Wigner-free parallel-then-perpendicular `RestFrame::GetTransverseFourVector`
/// (`RestFrame.cc:633-671`).
pub(crate) fn query_transverse_four_vector(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    ref_frame: FrameId,
    axis_frame: FrameId,
    axis: Vec3,
) -> Result<FourVector, RjrError> {
    let axis_u = axis.unit();
    if ref_frame == axis_frame {
        let v = query_four_vector_in(solved, frame, ref_frame)?;
        return Ok(v.transverse_projected(axis_u));
    }

    let mut p_this = query_four_vector_in(solved, frame, axis_frame)?;
    let mut p_frame = if ref_frame == lab_id {
        let pf = query_four_vector_in(solved, axis_frame, ref_frame)?;
        FourVector::from_vect_m(-pf.vect(), pf.m())
    } else {
        query_four_vector_in(solved, ref_frame, axis_frame)?
    };

    if p_frame.e == 0.0 {
        return Ok(p_this.transverse_projected(axis_u));
    }

    let boost_par = axis_u.scale(p_frame.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_frame.boost_in_place(-boost_par);
    let boost_perp = p_frame.boost_vector();
    p_this.boost_in_place(-boost_perp);

    Ok(p_this.transverse_projected(axis_u))
}

/// Exact `RestFrame::GetCosDecayAngle` (`RestFrame.cc:912-931`).
pub(crate) fn query_cos_decay_angle(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    child: Option<FrameId>,
    lab_axis: Vec3,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let v1 = if frame == lab_id {
        lab_axis
    } else {
        sf.parent_boost.unit()
    };
    let target = match child {
        Some(c) => c,
        None => {
            if sf.children.is_empty() {
                return Ok(0.0);
            }
            sf.children[0]
        }
    };
    let v2 = query_four_vector_in(solved, target, frame)?.vect().unit();
    Ok(v1.dot(v2))
}

/// Exact `RestFrame::GetDecayPlaneNormalVector` (`RestFrame.cc:933-975`).
pub(crate) fn query_decay_plane_normal(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    child: Option<FrameId>,
    lab_axis: Vec3,
) -> Result<Vec3, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let target = match child {
        Some(c) => c,
        None => {
            if sf.children.is_empty() {
                return Ok(lab_axis);
            }
            sf.children[0]
        }
    };

    let (v1, v2) = if frame != lab_id {
        let parent = sf.parent.unwrap_or(lab_id);
        let p1 = query_four_vector_in(solved, target, parent)?.vect();
        let p2 = query_four_vector_in(solved, frame, parent)?.vect();
        (p1, p2)
    } else {
        let p1 = query_four_vector_in(solved, target, frame)?.vect().unit();
        (p1, lab_axis)
    };

    let ret = v1.cross(v2);
    if ret.mag() > 0.0 {
        return Ok(ret.unit());
    }
    for try_v in [Vec3::X_AXIS, Vec3::Y_AXIS, Vec3::Z_AXIS] {
        let r = v1.cross(try_v);
        if r.mag() > 0.0 {
            return Ok(r.unit());
        }
    }
    Ok(lab_axis)
}

/// Exact `RestFrame::GetDeltaPhiDecayPlanes` (`RestFrame.cc:977-995`).
pub(crate) fn query_delta_phi_decay_planes(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    other: FrameId,
    lab_axis: Vec3,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.is_empty() {
        return Ok(0.0);
    }
    let n_other = query_decay_plane_normal(solved, lab_id, other, None, lab_axis)?;
    let n_this = query_decay_plane_normal(solved, lab_id, frame, None, lab_axis)?;
    let mut dphi = n_this.angle(n_other);
    let p_other = query_four_vector_in(solved, other, frame)?.vect();
    if p_other.cross(n_other).dot(n_this) < 0.0 {
        dphi = 2.0 * PI - dphi;
    }
    Ok(dphi)
}

/// Exact `RestFrame::GetDeltaPhiDecayAngle` (`RestFrame.cc:997-1021`).
pub(crate) fn query_delta_phi_decay_angle(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if frame == lab_id || sf.children.is_empty() {
        return Ok(0.0);
    }
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    let mut p_child = query_four_vector_in(solved, sf.children[0], ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_child.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p_child.boost_in_place(-boost_perp);

    let v1 = boost_perp - axis_u.scale(boost_perp.dot(axis_u));
    let v2 = p_child.vect() - axis_u.scale(p_child.vect().dot(axis_u));
    Ok(v1.angle(v2))
}

/// Exact `RestFrame::GetDeltaPhiBoostVisible` (`RestFrame.cc:1026-1046`).
pub(crate) fn query_delta_phi_boost_visible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let mut p_vis = query_visible_four_vector_in(solved, frame, ref_frame)?;
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_vis.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p_vis.boost_in_place(-boost_perp);

    let v = p_vis.vect() - axis_u.scale(p_vis.vect().dot(axis_u));
    Ok(v.angle(boost_perp))
}

/// Exact `RestFrame::GetDeltaPhiDecayVisible` (`RestFrame.cc:1052-1079`).
pub(crate) fn query_delta_phi_decay_visible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.is_empty() {
        return Ok(0.0);
    }
    let mut p_vis = query_visible_four_vector_in(solved, frame, ref_frame)?;
    let mut p_child = query_four_vector_in(solved, sf.children[0], ref_frame)?;
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_vis.boost_in_place(-boost_par);
    p_child.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p_vis.boost_in_place(-boost_perp);
    p_child.boost_in_place(-boost_perp);

    let vv = p_vis.vect() - axis_u.scale(p_vis.vect().dot(axis_u));
    let vc = p_child.vect() - axis_u.scale(p_child.vect().dot(axis_u));
    Ok(vv.angle(vc))
}

/// Exact `RestFrame::GetDeltaPhiVisible` (`RestFrame.cc:1084-1111`).
pub(crate) fn query_delta_phi_visible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.len() != 2 {
        return Ok(0.0);
    }
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    let mut p1 = query_visible_four_vector_in(solved, sf.children[0], ref_frame)?;
    let mut p2 = query_visible_four_vector_in(solved, sf.children[1], ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p1.boost_in_place(-boost_par);
    p2.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p1.boost_in_place(-boost_perp);
    p2.boost_in_place(-boost_perp);

    let v1 = p1.vect() - axis_u.scale(p1.vect().dot(axis_u));
    let v2 = p2.vect() - axis_u.scale(p2.vect().dot(axis_u));
    Ok(v1.angle(v2))
}

/// Azimuthal angle between the invisible descendants of `frame`'s two children
/// in `frame`'s transverse rest frame perpendicular to `axis`.
pub(crate) fn query_delta_phi_invisible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.len() != 2 {
        return Ok(0.0);
    }
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    let mut p1 = query_invisible_four_vector_in(solved, sf.children[0], ref_frame)?;
    let mut p2 = query_invisible_four_vector_in(solved, sf.children[1], ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p1.boost_in_place(-boost_par);
    p2.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p1.boost_in_place(-boost_perp);
    p2.boost_in_place(-boost_perp);

    let v1 = p1.vect() - axis_u.scale(p1.vect().dot(axis_u));
    let v2 = p2.vect() - axis_u.scale(p2.vect().dot(axis_u));
    Ok(v1.angle(v2))
}

/// Exact `RestFrame::GetVisibleShape` (`RestFrame.cc:826-847`).
pub(crate) fn query_visible_shape(solved: &[SolvedFrame], frame: FrameId) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let n = sf.children.len();
    let mut ps = Vec::with_capacity(n);
    let mut p_sum = 0.0;
    for &c in &sf.children {
        let v = query_visible_four_vector_in(solved, c, frame)?;
        p_sum += v.p();
        ps.push(v.vect());
    }
    if p_sum <= 0.0 {
        return Ok(0.0);
    }
    let mut x_sum = 0.0;
    for i in 0..n.saturating_sub(1) {
        let m1 = ps[i].mag();
        for j in (i + 1)..n {
            let m2 = ps[j].mag();
            x_sum += (m1 + m2) * (m1 + m2) - (ps[i] - ps[j]).mag2();
        }
    }
    Ok(if x_sum > 0.0 {
        x_sum.sqrt() / p_sum
    } else {
        0.0
    })
}

/// Scalar sum of child visible momenta in `frame` (`RestFrame::GetSumVisibleMomentum`).
pub(crate) fn query_sum_visible_momentum(
    solved: &[SolvedFrame],
    frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let mut sum = 0.0;
    for &c in &sf.children {
        sum += query_visible_four_vector_in(solved, c, frame)?.p();
    }
    Ok(sum)
}

/// Scalar sum of child invisible momenta in `frame` (`RestFrame::GetSumInvisibleMomentum`).
pub(crate) fn query_sum_invisible_momentum(
    solved: &[SolvedFrame],
    frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let mut sum = 0.0;
    for &c in &sf.children {
        sum += query_invisible_four_vector_in(solved, c, frame)?.p();
    }
    Ok(sum)
}

/// Reconstructed electric charge of `frame` (`RestFrame::GetCharge`):
/// for visible frames returns stored charge; for invisible frames returns `0`;
/// for decay/self-assembling/lab frames sums all visible descendants' charges.
pub(crate) fn query_charge(solved: &[SolvedFrame], frame: FrameId) -> Result<Charge, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.kind.is_visible() {
        return Ok(sf.charge);
    }
    if sf.kind.is_invisible() {
        return Ok(Charge::ZERO);
    }
    let mut vis = Vec::new();
    collect_solved_frames_dfs(solved, frame, Some(FrameKind::Visible), &mut vis);
    let mut total = Charge::ZERO;
    for vf in vis {
        total += solved[vf.0].charge;
    }
    Ok(total)
}

/// Depth of `frame` below the root lab frame (`0` for `lab_frame`).
pub(crate) fn query_depth(solved: &[SolvedFrame], frame: FrameId) -> Result<usize, RjrError> {
    if frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: frame.0 });
    }
    let mut depth = 0usize;
    let mut cur = frame;
    while let Some(p) = solved[cur.0].parent {
        depth += 1;
        cur = p;
        if depth > solved.len() {
            break;
        }
    }
    Ok(depth)
}

/// Relative depth of `descendant` beneath `ancestor` (`RestFrame::GetFrameDepth`),
/// returning `Some(0)` if `ancestor == descendant`, `Some(d)` if `descendant` lies
/// `d` edges below `ancestor`, or `None` if `descendant` is not in `ancestor`'s subtree.
pub(crate) fn query_frame_depth(
    solved: &[SolvedFrame],
    ancestor: FrameId,
    descendant: FrameId,
) -> Result<Option<usize>, RjrError> {
    if ancestor.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ancestor.0 });
    }
    if descendant.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: descendant.0 });
    }
    let mut depth = 0usize;
    let mut cur = descendant;
    loop {
        if cur == ancestor {
            return Ok(Some(depth));
        }
        match solved[cur.0].parent {
            Some(p) => {
                depth += 1;
                cur = p;
                if depth > solved.len() {
                    return Ok(None);
                }
            }
            None => return Ok(None),
        }
    }
}

/// Returns the frame at `depth` edges below `ancestor` along the path toward
/// `target` (`RestFrame::GetFrameAtDepth`).
pub(crate) fn query_frame_at_depth(
    solved: &[SolvedFrame],
    ancestor: FrameId,
    depth: usize,
    target: FrameId,
) -> Result<Option<FrameId>, RjrError> {
    let Some(total_depth) = query_frame_depth(solved, ancestor, target)? else {
        return Ok(None);
    };
    if depth == 0 || depth > total_depth {
        return Ok(None);
    }
    let mut cur = target;
    for _ in 0..(total_depth - depth) {
        match solved[cur.0].parent {
            Some(p) => cur = p,
            None => return Ok(None),
        }
    }
    Ok(Some(cur))
}

/// Returns the first sibling of `frame` (`RestFrame::GetSiblingFrame`).
pub(crate) fn query_sibling_frame(
    solved: &[SolvedFrame],
    frame: FrameId,
) -> Result<Option<FrameId>, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let Some(parent) = sf.parent else {
        return Ok(None);
    };
    Ok(solved[parent.0]
        .children
        .iter()
        .copied()
        .find(|&c| c != frame))
}

/// Collects all descendant frames of `frame` (including `frame` itself if matching
/// `filter`) in depth-first pre-order (`RestFrame::GetListFrames`).
pub(crate) fn query_descendants(
    solved: &[SolvedFrame],
    frame: FrameId,
    filter: Option<FrameKind>,
) -> Result<Vec<FrameId>, RjrError> {
    if frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: frame.0 });
    }
    let mut out = Vec::new();
    collect_solved_frames_dfs(solved, frame, filter, &mut out);
    Ok(out)
}

fn validate_tree_dfs(
    frames: &[FrameSpec],
    node: FrameId,
    visited: &mut [bool],
) -> Result<(), RjrError> {
    if visited[node.0] {
        return Err(RjrError::InvalidTopology {
            message: format!(
                "circular frame reference involving '{}'",
                frames[node.0].name
            ),
        });
    }
    visited[node.0] = true;
    for &c in &frames[node.0].children {
        validate_tree_dfs(frames, c, visited)?;
    }
    Ok(())
}

fn collect_frames_dfs(
    frames: &[FrameSpec],
    node: FrameId,
    filter: Option<FrameKind>,
    out: &mut Vec<FrameId>,
) {
    if out.contains(&node) {
        return;
    }
    if filter.is_none() || filter == Some(frames[node.0].kind) {
        out.push(node);
    }
    for &c in &frames[node.0].children {
        collect_frames_dfs(frames, c, filter, out);
    }
}

fn collect_solved_frames_dfs(
    solved: &[SolvedFrame],
    node: FrameId,
    filter: Option<FrameKind>,
    out: &mut Vec<FrameId>,
) {
    if out.contains(&node) {
        return;
    }
    if filter.is_none() || filter == Some(solved[node.0].kind) {
        out.push(node);
    }
    for &c in &solved[node.0].children {
        collect_solved_frames_dfs(solved, c, filter, out);
    }
}

fn collect_groups_dfs(frames: &[FrameSpec], node: FrameId, out: &mut Vec<usize>) {
    if let Some(gid) = frames[node.0].group {
        if !out.contains(&gid.0) {
            out.push(gid.0);
        }
    }
    for &c in &frames[node.0].children {
        collect_groups_dfs(frames, c, out);
    }
}
