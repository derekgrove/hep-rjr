//! [`TreeBuilder`]: decay-tree topology construction, validation and wiring.

use std::sync::Arc;

use crate::engine::errors::invalid_config;
use crate::engine::frame::{next_tree_uid, FrameId, FrameKind, FrameSpec, LabTree};
use crate::engine::group::{CombinatoricGroup, Group, GroupId, InvisibleGroup};
use crate::engine::jigsaw::{
    check_axis, CombinatoricRule, CombinatoricRuleHandle, CombinatoricSearchMode, InvisibleRule,
    InvisibleRuleHandle, Jigsaw, JigsawId, JigsawKind, DEFAULT_MAX_COMBINATORIC_TRIALS,
};
use crate::engine::schedule::initialize_all_jigsaws;
use crate::engine::state::{Charge, StateId, StateKind, StateStore};
use crate::error::RjrError;
use crate::lorentz::Vec3;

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
        kind.validate()?;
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
        check_axis("rapidity", axis)?;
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
            check_axis("transverse projection", axis)?;
        }
        let j = self
            .jigsaws
            .get_mut(jigsaw.0)
            .ok_or(RjrError::UnknownJigsaw { id: jigsaw.0 })?;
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

pub(crate) fn validate_tree_dfs(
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
