//! Decay tree frames (`Lab`, `Decay`, `Visible`, `Invisible`, `SelfAssembling`),
//! [`TreeBuilder`] / [`LabTree`] topology construction and validation, exact
//! recursive `RestFrames` frame reconstruction, self-assembling subtree
//! clustering, and arbitrary-frame LCA boost/kinematic queries.

use core::f64::consts::PI;
use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::group::{CombinatoricGroup, Group, GroupId, InvisibleGroup};
use crate::engine::jigsaw::{initialize_all_jigsaws, Jigsaw, JigsawId, JigsawKind};
use crate::engine::state::{StateId, StateKind, StateStore};
use crate::error::RjrError;
use crate::lorentz::{FourVector, Vec3};

/// Minimum invariant mass required for a non-terminal frame to define a rest
/// frame boost (`ReconstructionFrame.cc:278`).
pub(crate) const MIN_BOOSTABLE_MASS: f64 = 1e-5;

/// Minimum stored energy required for `GetFourVector` to return a non-zero
/// four-vector (`RestFrame.cc:468`).
pub(crate) const MIN_FRAME_ENERGY: f64 = 1e-8;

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

/// Static specification of a frame within a [`LabTree`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameSpec {
    /// Unique frame identifier.
    pub id: FrameId,
    /// Frame name (e.g. `"LAB"`, `"CM"`, `"X2a"`).
    pub name: String,
    /// Display title.
    pub title: String,
    /// Frame classification.
    pub kind: FrameKind,
    /// Parent frame (`None` for the `Lab` root).
    pub parent: Option<FrameId>,
    /// Ordered child frames.
    pub children: Vec<FrameId>,
    /// Owning group (for grouped `Visible` or `Invisible` frames).
    pub group: Option<GroupId>,
    /// Minimum mass constraint for `Invisible` frames (default `0.0`; negative
    /// values stored as `-1.0` for tachyonic `ContraBoost` semantics).
    pub min_mass: f64,
    /// Electric charge for ungrouped `Visible` frames (default `0`).
    pub charge: i32,
    /// Ordered child states parallel to [`Self::children`]
    /// (`ReconstructionFrame::m_ChildStates`).
    pub child_states: Vec<Vec<StateId>>,
}

/// Fluent builder for constructing and validating a general composable
/// RJR [`LabTree`].
#[derive(Debug, Clone)]
pub struct TreeBuilder {
    lab_frame: FrameId,
    frames: Vec<FrameSpec>,
    groups: Vec<Group>,
    jigsaws: Vec<Jigsaw>,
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
            charge: 0,
            child_states: Vec::new(),
        };
        Self {
            lab_frame,
            frames: vec![root],
            groups: Vec::new(),
            jigsaws: Vec::new(),
        }
    }

    /// Returns the root [`FrameKind::Lab`] frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> FrameId {
        self.lab_frame
    }

    /// Adds a child frame of the given `kind` under `parent`.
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
            charge: 0,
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

    /// Sets the electric charge of a [`FrameKind::Visible`] frame.
    pub fn set_visible_charge(
        &mut self,
        frame: FrameId,
        charge: i32,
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
        f.charge = charge;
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
    pub fn set_rapidity_axis(
        &mut self,
        jigsaw: JigsawId,
        axis: Vec3,
    ) -> Result<&mut Self, RjrError> {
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
    /// pairs to invisible group `group`.
    pub fn add_min_masses_sq_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_pairs: usize,
    ) -> Result<JigsawId, RjrError> {
        if n_pairs < 2 {
            return Err(RjrError::InvalidConfiguration {
                message: format!("MinMassesSqInvJigsaw requires n_pairs >= 2, got {n_pairs}"),
            });
        }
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
        if n_cb < 1 {
            return Err(RjrError::InvalidConfiguration {
                message: "CombinedCBInvJigsaw requires n_cb >= 1".to_owned(),
            });
        }
        self.add_jigsaw_inner(name, group, JigsawKind::CombinedCBInv { n_cb })
    }

    /// Adds a [`JigsawKind::MinMassesSqComb`] jigsaw with `n_comb` partitions and
    /// `n_mass` object mass slots to combinatoric group `group`.
    pub fn add_min_masses_sq_comb_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_comb: usize,
        n_mass: usize,
    ) -> Result<JigsawId, RjrError> {
        if n_comb < 1 || n_mass < 1 {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "MinMassesSqCombJigsaw requires n_comb >= 1 and n_mass >= 1, got ({n_comb}, {n_mass})"
                ),
            });
        }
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
    pub fn set_jigsaw_transverse(
        &mut self,
        jigsaw: JigsawId,
        transverse: bool,
        axis: Vec3,
    ) -> Result<&mut Self, RjrError> {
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

    /// Sets an electric charge constraint on combinatoric child partition `slot`.
    pub fn set_comb_charge(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        charge: i32,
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
        j.charge_for_child[slot] = Some(charge);
        Ok(self)
    }

    /// Sets an electric charge constraint on combinatoric object evaluation `slot`.
    pub fn set_object_charge(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        charge: i32,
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
        j.charge_for_object[slot] = Some(charge);
        Ok(self)
    }

    /// Validates topology, resolves all group unknowns, initializes jigsaw
    /// dependencies and nested execution lists, and builds an immutable,
    /// reusable [`LabTree`] (`LabRecoFrame::InitializeTree` + `InitializeAnalysis`).
    pub fn build(mut self) -> Result<LabTree, RjrError> {
        // 1. Validate tree topology: acyclic, reachable, non-empty non-terminal frames.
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

        // 2. Collect groups in depth-first tree order (ReconstructionFrame.cc:155-160).
        let mut tree_group_order: Vec<usize> = Vec::new();
        collect_groups_dfs(&self.frames, self.lab_frame, &mut tree_group_order);

        // 3. Allocate template state store and resolve unknowns in every tree group.
        let mut template_states = StateStore::new();
        for &g_idx in &tree_group_order {
            self.groups[g_idx].resolve_unknowns(&mut self.jigsaws, &mut template_states)?;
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
            lab_frame: self.lab_frame,
            frames: self.frames,
            groups: self.groups,
            tree_group_order,
            jigsaws: self.jigsaws,
            execution_order,
            template_states,
            ungrouped_visible_states,
        })
    }
}

/// A validated, initialized, immutable Recursive Jigsaw Reconstruction decay
/// tree that can evaluate arbitrary events (and is safely shareable across threads).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LabTree {
    pub(crate) lab_frame: FrameId,
    pub(crate) frames: Vec<FrameSpec>,
    pub(crate) groups: Vec<Group>,
    pub(crate) tree_group_order: Vec<usize>,
    pub(crate) jigsaws: Vec<Jigsaw>,
    pub(crate) execution_order: Vec<JigsawId>,
    pub(crate) template_states: StateStore,
    pub(crate) ungrouped_visible_states: Vec<StateId>,
}

impl LabTree {
    /// Returns the root laboratory frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> FrameId {
        self.lab_frame
    }

    /// Returns all static frame specifications in the tree.
    #[inline]
    pub fn frames(&self) -> &[FrameSpec] {
        &self.frames
    }

    /// Returns all groups registered in the tree.
    #[inline]
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// Returns all jigsaws registered in the tree.
    #[inline]
    pub fn jigsaws(&self) -> &[Jigsaw] {
        &self.jigsaws
    }

    /// Returns the top-level jigsaw execution order computed by cycle-breaking
    /// dependency scheduling (`LabRecoFrame::m_TreeJigsaws`).
    #[inline]
    pub fn execution_order(&self) -> &[JigsawId] {
        &self.execution_order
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
}

/// Reconstructed kinematic state of a single frame (static or dynamically
/// generated by a [`FrameKind::SelfAssembling`] frame) inside a solved event.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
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
    /// Reconstructed electric charge.
    pub charge: i32,
    /// Backing element state ID for generated visible leaves of a
    /// `SelfAssembling` frame.
    pub source_element_state: Option<StateId>,
}

/// Performs exact recursive `RestFrames` frame reconstruction
/// (`LabRecoFrame::AnalyzeEventRecursive` and
/// `SelfAssemblingRecoFrame::ReconstructFrame`), mutating `store` down and up
/// every branch and populating `solved_frames` (including dynamically assembled
/// subtrees for any [`FrameKind::SelfAssembling`] frames).
pub(crate) fn reconstruct_tree(
    tree: &LabTree,
    store: &mut StateStore,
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

    let mut active_child_states: Vec<Vec<Vec<StateId>>> =
        tree.frames.iter().map(|f| f.child_states.clone()).collect();

    reconstruct_recursive(
        tree.lab_frame,
        tree.lab_frame,
        &mut solved,
        &mut active_child_states,
        store,
        false,
    )?;

    Ok(solved)
}

fn reconstruct_recursive(
    frame_id: FrameId,
    lab_id: FrameId,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    store: &mut StateStore,
    skip_self_assembly: bool,
) -> Result<(), RjrError> {
    let is_self_assembling =
        solved[frame_id.0].kind == FrameKind::SelfAssembling && !skip_self_assembly;

    if is_self_assembling {
        // SelfAssemblingRecoFrame::ReconstructFrame (SelfAssemblingRecoFrame.cc:285-299):
        // 1. Run full disassembled AnalyzeEventRecursive pass first, preserving
        //    original leaf m_P / prod_frame.
        reconstruct_recursive(frame_id, lab_id, solved, active_child_states, store, true)?;

        // 2. Assemble: expand combinatoric states and cluster N > 2 hemispheres.
        assemble_self_frame(frame_id, solved, active_child_states, store)?;
    }

    // Standard ReconstructionFrame::ReconstructFrame (ReconstructionFrame.cc:262-298).
    let n_children = solved[frame_id.0].children.len();
    solved[frame_id.0].child_boosts = vec![Vec3::ZERO; n_children];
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
            if neg_b.mag() < 1.0 {
                store.boost_list(&active_child_states[frame_id.0][i], neg_b);
            }
        }

        reconstruct_recursive(child_id, lab_id, solved, active_child_states, store, false)?;

        if !terminal && boost.mag() < 1.0 {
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

    // Re-initialize child_states for the assembled subtree rooted at `sa_id`,
    // matching InitializeVisibleStates (expanded/ungrouped leaves first in DFS)
    // followed by InitializeGroupStates (non-expanded leaf states in DFS).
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
    if boost.mag() >= 1.0 {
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
                charge: 0,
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
        for &(lf, ref sids, is_expanded) in &leaves {
            let _ = lf;
            if is_expanded {
                for &sid in sids {
                    if !states_for_child.contains(&sid) {
                        states_for_child.push(sid);
                    }
                }
            }
        }
        // Pass 2: non-expanded leaf states in DFS order.
        for &(lf, ref sids, is_expanded) in &leaves {
            let _ = lf;
            if !is_expanded {
                for &sid in sids {
                    if !states_for_child.contains(&sid) {
                        states_for_child.push(sid);
                    }
                }
            }
        }
        new_child_states.push(states_for_child);

        // Recurse only into generated intermediate decay nodes (non-expanded
        // original subtrees already have valid child_states).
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
///
/// Each returned vector `b` is applied as `V.boost(-b)` when `b.mag() < 1.0`.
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

    // Climb UP from `from` to LCA: edge boost is `node.parent_boost` (= -child_boost).
    // Applying `V.boost(-node.parent_boost)` boosts by `+child_boost` toward the parent!
    for &node in from_chain[common..].iter().rev() {
        boosts.push(solved[node.0].parent_boost);
    }

    // Descend DOWN from LCA to `to`: edge boost is `parent.child_boost[child]`
    // (= -child.parent_boost). Applying `V.boost(-edge_boost)` boosts into child!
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

/// Exact `RestFrame::GetFourVector(ref_frame)` (`RestFrame.cc:451-488`):
/// starts from stored production-frame four-vector, returns `ZERO` if `e <= 1e-8`,
/// and applies bare `-boost` along the LCA path with NO state clamping.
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
        if b.mag() < 1.0 {
            v.boost_in_place(-b);
        }
    }
    Ok(v)
}

/// Exact `RestFrame::GetFourVector(P, def_frame)` (`RestFrame.cc:595-631`):
/// boosts an arbitrary four-vector `p` defined in `from_frame` into `to_frame`.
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
        if b.mag() < 1.0 {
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
