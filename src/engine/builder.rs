//! [`TreeBuilder`]: decay-tree topology construction, validation and wiring.

use std::sync::Arc;

use crate::engine::errors::{ensure_config, ensure_topology, invalid_config};
use crate::engine::frame::{next_tree_uid, FrameId, FrameKind, FrameSpec, LabTree};
use crate::engine::group::{CombinatoricGroup, Group, GroupId, InvisibleGroup};
use crate::engine::jigsaw::{
    check_axis, CombinatoricRule, CombinatoricRuleHandle, CombinatoricSearchMode, InvisibleRule,
    InvisibleRuleHandle, Jigsaw, JigsawId, JigsawKind, DEFAULT_MAX_COMBINATORIC_TRIALS,
};
use crate::engine::schedule::initialize_all_jigsaws;
use crate::engine::state::{Charge, StateId, StateKind, StateStore};
use crate::error::RjrError;
use crate::lorentz::{clamp_nonneg, Vec3};

/// Fluent builder for constructing and validating a general composable
/// RJR [`LabTree`].
#[derive(Debug, Clone)]
pub struct TreeBuilder {
    lab_frame: FrameId,
    frames: Vec<FrameSpec>,
    pub(crate) groups: Vec<Group>,
    pub(crate) jigsaws: Vec<Jigsaw>,
    max_combinatoric_trials: usize,
}

impl TreeBuilder {
    /// Creates a new `TreeBuilder` rooted at a [`FrameKind::Lab`] frame.
    pub fn new(lab_name: impl Into<String>) -> Self {
        let lab_frame = FrameId(0);
        Self {
            lab_frame,
            frames: vec![FrameSpec::new(
                lab_frame,
                lab_name.into(),
                FrameKind::Lab,
                None,
            )],
            groups: Vec::new(),
            jigsaws: Vec::new(),
            max_combinatoric_trials: DEFAULT_MAX_COMBINATORIC_TRIALS,
        }
    }

    fn frame_mut(&mut self, id: FrameId) -> Result<&mut FrameSpec, RjrError> {
        self.frames
            .get_mut(id.0)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    fn group_mut(&mut self, id: GroupId) -> Result<&mut Group, RjrError> {
        self.groups
            .get_mut(id.0)
            .ok_or(RjrError::UnknownGroup { id: id.0 })
    }

    fn jigsaw_mut(&mut self, id: JigsawId) -> Result<&mut Jigsaw, RjrError> {
        self.jigsaws
            .get_mut(id.0)
            .ok_or(RjrError::UnknownJigsaw { id: id.0 })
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
        ensure_config(max_trials > 0, || {
            "max_combinatoric_trials must be >= 1".to_owned()
        })?;
        self.max_combinatoric_trials = max_trials;
        Ok(self)
    }

    pub(crate) fn add_frame(
        &mut self,
        name: impl Into<String>,
        kind: FrameKind,
        parent: FrameId,
    ) -> Result<FrameId, RjrError> {
        ensure_topology(kind != FrameKind::Lab, || {
            "cannot add a Lab frame as a child of another frame".to_owned()
        })?;
        let id = FrameId(self.frames.len());
        let parent_spec = self.frame_mut(parent)?;
        ensure_topology(!parent_spec.kind.is_terminal(), || {
            format!(
                "cannot add child to terminal frame '{}' ({:?})",
                parent_spec.name, parent_spec.kind
            )
        })?;
        parent_spec.children.push(id);
        self.frames
            .push(FrameSpec::new(id, name.into(), kind, Some(parent)));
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
        self.frame_mut(frame)?.title = title.into();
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
        ensure_config(min_mass.is_finite(), || {
            format!("invisible minimum mass must be finite, got {min_mass}")
        })?;
        let f = self.frame_mut(frame)?;
        ensure_config(f.kind.is_invisible(), || {
            format!(
                "cannot set invisible minimum mass on non-invisible frame '{}'",
                f.name
            )
        })?;
        f.min_mass = if min_mass < 0.0 {
            -1.0
        } else {
            clamp_nonneg(min_mass)
        };
        Ok(self)
    }

    /// Sets the electric charge of a [`FrameKind::Visible`] frame (accepts `i32` or [`Charge`]).
    pub fn set_visible_charge(
        &mut self,
        frame: FrameId,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let f = self.frame_mut(frame)?;
        ensure_config(f.kind.is_visible(), || {
            format!("cannot set charge on non-visible frame '{}'", f.name)
        })?;
        f.charge = charge.into();
        Ok(self)
    }

    /// Returns all [`FrameKind::Visible`] descendants of `frame` (including
    /// `frame` itself if visible) in depth-first pre-order (`GetListVisibleFrames`).
    pub fn visible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        self.descendants(frame, FrameKind::Visible)
    }

    /// Returns all [`FrameKind::Invisible`] descendants of `frame` (including
    /// `frame` itself if invisible) in depth-first pre-order (`GetListInvisibleFrames`).
    pub fn invisible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        self.descendants(frame, FrameKind::Invisible)
    }

    fn descendants(&self, frame: FrameId, kind: FrameKind) -> Result<Vec<FrameId>, RjrError> {
        if frame.0 >= self.frames.len() {
            return Err(RjrError::UnknownFrame { id: frame.0 });
        }
        let mut out = Vec::new();
        collect_frames_dfs(&self.frames, frame, kind, &mut out);
        Ok(out)
    }

    /// Visible descendants of `frame` followed by the invisible ones.
    fn terminal_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        let mut out = self.visible_descendants(frame)?;
        out.extend(self.invisible_descendants(frame)?);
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
        let g = self
            .groups
            .get_mut(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;

        if let Some(assigned) = f.group {
            ensure_config(assigned == group, || {
                format!("frame '{}' is already assigned to group {assigned}", f.name)
            })?;
            return Ok(self);
        }

        match g {
            Group::Combinatoric(cg) => {
                ensure_config(f.kind.is_visible(), || {
                    format!(
                        "combinatoric group '{}' only accepts Visible frames, got '{}' ({:?})",
                        cg.name, f.name, f.kind
                    )
                })?;
                cg.add_frame(frame);
            }
            Group::Invisible(ig) => {
                ensure_config(f.kind.is_invisible(), || {
                    format!(
                        "invisible group '{}' only accepts Invisible frames, got '{}' ({:?})",
                        ig.name, f.name, f.kind
                    )
                })?;
                ig.add_frame(frame);
            }
        }
        f.group = Some(group);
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
        match self.group_mut(group)? {
            Group::Combinatoric(cg) => cg.set_min_elements(frame, min_elements, exclusive)?,
            Group::Invisible(ig) => {
                return Err(invalid_config(format!(
                    "group '{}' is not a combinatoric group",
                    ig.name
                )));
            }
        }
        Ok(self)
    }

    pub(crate) fn add_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        kind: JigsawKind,
    ) -> Result<JigsawId, RjrError> {
        kind.validate()?;
        let id = JigsawId(self.jigsaws.len());
        let jigsaw = Jigsaw::new(id, name, group, kind);
        match self.group_mut(group)? {
            Group::Invisible(ig) if jigsaw.is_invisible() => ig.add_jigsaw(id),
            Group::Combinatoric(cg) if jigsaw.is_combinatoric() => cg.add_jigsaw(id),
            other => {
                return Err(invalid_config(format!(
                    "jigsaw '{}' kind is incompatible with group '{}' ({:?})",
                    jigsaw.name,
                    other.name(),
                    other.kind()
                )));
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
        self.add_jigsaw(name, group, JigsawKind::SetMassInv)
    }

    /// Adds a [`JigsawKind::SetRapidityInv`] jigsaw (defaulting to [`Vec3::Z_AXIS`])
    /// to invisible group `group`.
    pub fn add_set_rapidity_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw(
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
        check_axis("rapidity", axis)?;
        let j = self.jigsaw_mut(jigsaw)?;
        let JigsawKind::SetRapidityInv { axis: current } = &mut j.kind else {
            return Err(invalid_config(format!(
                "jigsaw '{}' is not a SetRapidityInvJigsaw",
                j.name
            )));
        };
        *current = axis;
        Ok(self)
    }

    /// Adds a [`JigsawKind::MinMassesSqInv`] jigsaw with `n_pairs` `(visible, invisible)`
    /// pairs (`2..=MAX_JIGSAW_SLOTS`) to invisible group `group`.
    pub fn add_min_masses_sq_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_pairs: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw(name, group, JigsawKind::MinMassesSqInv { n_pairs })
    }

    /// Adds a [`JigsawKind::ContraBoostInv`] jigsaw to invisible group `group`.
    pub fn add_contra_boost_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw(name, group, JigsawKind::ContraBoostInv)
    }

    /// Adds a [`JigsawKind::CombinedCBInv`] jigsaw with `n_cb` contra-boost pairs
    /// (`2 * n_cb` invisible and visible slots) to invisible group `group`.
    pub fn add_combined_cb_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_cb: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw(name, group, JigsawKind::CombinedCBInv { n_cb })
    }

    /// Adds a [`JigsawKind::MinMassDiffInv`] jigsaw (`RestFrames::MinMassDiffInvJigsaw`)
    /// with `n_pairs` `(visible, invisible)` pairs (`2..=MAX_JIGSAW_SLOTS`).
    pub fn add_min_mass_diff_inv_jigsaw(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        n_pairs: usize,
    ) -> Result<JigsawId, RjrError> {
        self.add_jigsaw(name, group, JigsawKind::MinMassDiffInv { n_pairs })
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        self.add_jigsaw(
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
        let visible = self.visible_descendants(frame)?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_invisible() && slot < j.n_vis_slots(), || {
            format!(
                "invalid visible slot {slot} for invisible jigsaw '{}'",
                j.name
            )
        })?;
        j.add_dep_frames(&visible, slot);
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
        let terminal = self.terminal_descendants(frame)?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_invisible() && slot < j.n_vis_slots(), || {
            format!(
                "invalid dependency slot {slot} for invisible jigsaw '{}'",
                j.name
            )
        })?;
        j.add_dep_frames(&terminal, slot);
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
        let visible = self.visible_descendants(frame)?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_invisible() && slot < j.n_vis_slots(), || {
            format!("invalid mass slot {slot} for invisible jigsaw '{}'", j.name)
        })?;
        j.add_dep_frames(&visible, j.n_vis_slots() + slot);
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
        let invisible = self.invisible_descendants(frame)?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_invisible() && slot < j.n_children(), || {
            format!(
                "invalid invisible slot {slot} for invisible jigsaw '{}'",
                j.name
            )
        })?;
        j.add_child_frames(&invisible, slot);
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
        let visible = self.visible_descendants(frame)?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric() && slot < j.n_children(), || {
            format!(
                "invalid combinatoric slot {slot} for combinatoric jigsaw '{}'",
                j.name
            )
        })?;
        j.add_child_frames(&visible, slot);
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
        let terminal = self.terminal_descendants(frame)?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric() && slot < j.n_dep_slots(), || {
            format!(
                "invalid object slot {slot} for combinatoric jigsaw '{}'",
                j.name
            )
        })?;
        j.add_dep_frames(&terminal, slot);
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
        let terminal = self.terminal_descendants(frame)?;
        let group = self.jigsaw_mut(jigsaw)?.group;
        let in_group: Vec<FrameId> = terminal
            .iter()
            .copied()
            .filter(|&f| self.frames[f.0].group == Some(group))
            .collect();
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(
            j.is_combinatoric() && slot < j.n_children().min(j.n_dep_slots()),
            || format!("invalid slot {slot} for MinMassesCombJigsaw '{}'", j.name),
        )?;
        j.add_child_frames(&in_group, slot);
        j.add_dep_frames(&terminal, slot);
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
            check_axis("transverse projection", axis)?;
        }
        let j = self.jigsaw_mut(jigsaw)?;
        let Some((t, a)) = j.kind.transverse_mode_mut() else {
            return Err(invalid_config(format!(
                "jigsaw '{}' is not a combinatoric jigsaw",
                j.name
            )));
        };
        *t = transverse;
        if transverse {
            *a = axis.unit();
        }
        Ok(self)
    }

    /// Sets an electric charge constraint on combinatoric child partition `slot`
    /// (accepts `i32` or [`Charge`]).
    pub fn set_comb_charge(
        &mut self,
        jigsaw: JigsawId,
        slot: usize,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric() && slot < j.n_children(), || {
            format!(
                "invalid combinatoric charge slot {slot} on jigsaw '{}'",
                j.name
            )
        })?;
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
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric() && slot < j.n_dep_slots(), || {
            format!("invalid object charge slot {slot} on jigsaw '{}'", j.name)
        })?;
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
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric() && slot < j.n_children(), || {
            format!(
                "invalid combinatoric tag slot {slot} on jigsaw '{}'",
                j.name
            )
        })?;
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
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric() && slot < j.n_children(), || {
            format!(
                "invalid combinatoric tag slot {slot} on jigsaw '{}'",
                j.name
            )
        })?;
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
        ensure_config(mode != CombinatoricSearchMode::Beam { width: 0 }, || {
            "beam search width must be >= 1".to_owned()
        })?;
        let j = self.jigsaw_mut(jigsaw)?;
        ensure_config(j.is_combinatoric(), || {
            format!(
                "cannot set combinatoric search mode on invisible jigsaw '{}'",
                j.name
            )
        })?;
        j.search_mode = mode;
        Ok(self)
    }

    /// Validates topology, resolves all group unknowns, initializes jigsaw
    /// dependencies and nested execution lists, and builds an immutable,
    /// reusable [`LabTree`] (`LabRecoFrame::InitializeTree` + `InitializeAnalysis`).
    pub fn build(mut self) -> Result<LabTree, RjrError> {
        self.validate_topology()?;

        // Groups in depth-first tree order (ReconstructionFrame.cc:155-160).
        let mut tree_group_order = Vec::new();
        collect_groups_dfs(&self.frames, self.lab_frame, &mut tree_group_order);
        for g in &self.groups {
            ensure_config(tree_group_order.contains(&g.id().0), || {
                format!("group '{}' has no frames attached in the tree", g.name())
            })?;
        }

        let mut template_states = StateStore::new();
        for &g_idx in &tree_group_order {
            self.groups[g_idx].resolve_unknowns(&mut self.jigsaws, &mut template_states)?;
        }
        for g in &self.groups {
            if let Some(&unused) = g.unresolved_jigsaws().first() {
                return Err(invalid_config(format!(
                    "jigsaw '{}' on group '{}' does not resolve any state in the tree",
                    self.jigsaws[unused.0].name,
                    g.name()
                )));
            }
        }

        let ungrouped_visible_states = self.allocate_ungrouped_states(&mut template_states)?;
        let execution_order = initialize_all_jigsaws(
            &self.groups,
            &tree_group_order,
            &ungrouped_visible_states,
            &mut self.jigsaws,
            &template_states,
        )?;
        self.initialize_child_states(&ungrouped_visible_states, &template_states);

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

    /// Checks that the frames form one tree with a single lab child
    /// (`LabFrame.cc:61-66`) and without empty decay frames.
    fn validate_topology(&self) -> Result<(), RjrError> {
        let mut visited = vec![false; self.frames.len()];
        validate_tree_dfs(&self.frames, self.lab_frame, &mut visited)?;
        for (f, seen) in self.frames.iter().zip(visited) {
            ensure_topology(seen, || {
                format!(
                    "frame '{}' ({}) is unreachable from lab root",
                    f.name, f.id.0
                )
            })?;
        }
        let lab_children = self.frames[self.lab_frame.0].children.len();
        ensure_topology(lab_children == 1, || {
            format!("lab frame must have exactly one child, found {lab_children}")
        })?;
        for f in &self.frames {
            ensure_topology(f.kind.is_terminal() || !f.children.is_empty(), || {
                format!(
                    "non-terminal frame '{}' ({:?}) has no child frames",
                    f.name, f.kind
                )
            })?;
        }
        Ok(())
    }

    /// Allocates one state per ungrouped visible frame and checks that every
    /// invisible frame has a group (`LabRecoFrame::InitializeTreeStates`,
    /// `LabRecoFrame.cc:134-177`).
    fn allocate_ungrouped_states(&self, states: &mut StateStore) -> Result<Vec<StateId>, RjrError> {
        let lab_name = &self.frames[self.lab_frame.0].name;
        let mut ungrouped = Vec::new();
        for frame in self.visible_descendants(self.lab_frame)? {
            let f = &self.frames[frame.0];
            if f.group.is_none() {
                let name = format!("{lab_name}_{}", ungrouped.len() + 1);
                let sid = states.allocate(name, StateKind::Visible);
                let state = states.get_mut(sid);
                state.frames.push(frame);
                state.charge = f.charge;
                ungrouped.push(sid);
            }
        }
        for frame in self.invisible_descendants(self.lab_frame)? {
            let f = &self.frames[frame.0];
            ensure_config(f.group.is_some(), || {
                format!(
                    "invisible frame '{}' is not assigned to any InvisibleGroup",
                    f.name
                )
            })?;
        }
        Ok(ungrouped)
    }

    /// Lists the states below each child of every frame in exact
    /// `ReconstructionFrame` order: ungrouped visible, grouped visible, then
    /// invisible states (`InitializeVisibleStates` + `InitializeGroupStates`,
    /// `ReconstructionFrame.cc:162-216`).
    fn initialize_child_states(&mut self, ungrouped_visible: &[StateId], states: &StateStore) {
        let state_of = |frame: FrameId| {
            let state = match self.frames[frame.0].group {
                Some(group) => self.groups[group.0].get_child_state_for_frame(frame, states),
                None => ungrouped_visible
                    .iter()
                    .copied()
                    .find(|&sid| states.get(sid).is_single_frame(frame)),
            };
            state.expect("every terminal frame has its own state once the groups are resolved")
        };
        let states_below = |child: FrameId| -> Vec<StateId> {
            let mut visible = Vec::new();
            collect_frames_dfs(&self.frames, child, FrameKind::Visible, &mut visible);
            let mut invisible = Vec::new();
            collect_frames_dfs(&self.frames, child, FrameKind::Invisible, &mut invisible);
            let (grouped, ungrouped): (Vec<_>, Vec<_>) = visible
                .into_iter()
                .partition(|f| self.frames[f.0].group.is_some());
            [ungrouped, grouped, invisible]
                .concat()
                .into_iter()
                .map(state_of)
                .collect()
        };
        let child_states: Vec<Vec<Vec<StateId>>> = self
            .frames
            .iter()
            .map(|f| f.children.iter().copied().map(states_below).collect())
            .collect();
        for (f, child_states) in self.frames.iter_mut().zip(child_states) {
            f.child_states = child_states;
        }
    }
}

fn validate_tree_dfs(
    frames: &[FrameSpec],
    node: FrameId,
    visited: &mut [bool],
) -> Result<(), RjrError> {
    ensure_topology(!visited[node.0], || {
        format!(
            "circular frame reference involving '{}'",
            frames[node.0].name
        )
    })?;
    visited[node.0] = true;
    for &c in &frames[node.0].children {
        validate_tree_dfs(frames, c, visited)?;
    }
    Ok(())
}

/// Appends the frames of `kind` at or below `node` in depth-first pre-order.
fn collect_frames_dfs(
    frames: &[FrameSpec],
    node: FrameId,
    kind: FrameKind,
    out: &mut Vec<FrameId>,
) {
    if frames[node.0].kind == kind {
        out.push(node);
    }
    for &c in &frames[node.0].children {
        collect_frames_dfs(frames, c, kind, out);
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
