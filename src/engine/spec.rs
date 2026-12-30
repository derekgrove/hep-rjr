//! Declarative name-based [`TreeSpec`] configuration, its exporter and its builder.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::errors::{ensure_config, ensure_topology, invalid_config, invalid_topology};
use crate::engine::frame::{FrameId, FrameKind, LabTree, TreeBuilder};
use crate::engine::group::GroupKind;
use crate::engine::jigsaw::{
    CombinatoricSearchMode, Jigsaw, JigsawId, JigsawKind, DEFAULT_MAX_COMBINATORIC_TRIALS,
};
use crate::engine::state::Charge;
use crate::error::RjrError;
use crate::lorentz::Vec3;

/// Declarative specification of a single non-lab frame inside a [`TreeSpec`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameSpecEntry {
    /// Unique frame name.
    pub name: String,
    /// Optional display title (defaults to `name`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub title: Option<String>,
    /// Frame kind (`Decay`, `Visible`, `Invisible`, or `SelfAssembling`).
    pub kind: FrameKind,
    /// Name of the parent frame in the tree.
    pub parent: String,
    /// Minimum mass constraint for `Invisible` frames (defaults to `0.0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub min_mass: f64,
    /// Static electric charge for `Visible` frames (defaults to `0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
}

/// Declarative per-frame multiplicity constraint inside a combinatoric [`GroupSpecEntry`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameConstraintSpec {
    /// Target visible frame name belonging to the enclosing group.
    pub frame: String,
    /// Minimum (or exact, if `exclusive`) element count required.
    pub min_elements: usize,
    /// Whether `min_elements` is an exact (`true`) or lower-bound (`false`) constraint.
    pub exclusive: bool,
}

/// Declarative specification of a frame group inside a [`TreeSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GroupSpecEntry {
    /// Unique group name.
    pub name: String,
    /// Group kind (`Combinatoric` or `Invisible`).
    pub kind: GroupKind,
    /// Names of frames assigned to this group.
    pub frames: Vec<String>,
    /// Per-frame multiplicity constraints (for `Combinatoric` groups).
    #[cfg_attr(feature = "serde", serde(default))]
    pub constraints: Vec<FrameConstraintSpec>,
}

/// Built-in jigsaw algorithm specification used by [`JigsawSpecEntry`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum JigsawKindSpec {
    /// `RestFrames::SetMassInvJigsaw`.
    SetMassInv,
    /// `RestFrames::SetRapidityInvJigsaw` with optional custom longitudinal axis
    /// (defaults to [`Vec3::Z_AXIS`]).
    SetRapidityInv {
        /// Optional longitudinal axis.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        axis: Option<Vec3>,
    },
    /// `RestFrames::MinMassesSqInvJigsaw`.
    MinMassesSqInv {
        /// Number of `(visible, invisible)` pairs (`>= 2`).
        n_pairs: usize,
    },
    /// `RestFrames::ContraBoostInvJigsaw`.
    ContraBoostInv,
    /// `RestFrames::CombinedCBInvJigsaw`.
    CombinedCBInv {
        /// Number of contra-boost pairs (`2 * n_cb` slots).
        n_cb: usize,
    },
    /// `RestFrames::MinMassDiffInvJigsaw`.
    MinMassDiffInv {
        /// Number of `(visible, invisible)` pairs (`>= 2`).
        n_pairs: usize,
    },
    /// `RestFrames::MaxProbBreitWignerInvJigsaw`.
    MaxProbBreitWignerInv {
        /// Resonance pole masses (`>= 0`).
        pole_masses: Vec<f64>,
        /// Resonance widths (`> 0`).
        widths: Vec<f64>,
    },
    /// `RestFrames::MinMassesSqCombJigsaw`.
    MinMassesSqComb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 1`).
        n_mass: usize,
    },
    /// `RestFrames::MinMassesCombJigsaw`.
    MinMassesComb,
    /// `RestFrames::MinMassChi2CombJigsaw`.
    MinMassChi2Comb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Target masses per object slot.
        pole_masses: Vec<f64>,
        /// Mass uncertainties per object slot.
        sigmas: Vec<f64>,
    },
    /// `RestFrames::MinMassDiffCombJigsaw`.
    MinMassDiffComb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 2`).
        n_mass: usize,
    },
    /// `RestFrames::MaxProbBreitWignerCombJigsaw`.
    MaxProbBreitWignerComb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Resonance pole masses.
        pole_masses: Vec<f64>,
        /// Resonance widths.
        widths: Vec<f64>,
    },
}

/// Declarative specification of a jigsaw inside a [`TreeSpec`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JigsawSpecEntry {
    /// Jigsaw name.
    pub name: String,
    /// Owning group name.
    pub group: String,
    /// Built-in jigsaw algorithm and parameters.
    pub kind: JigsawKindSpec,
    /// Visible dependency frame names per slot (for invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub visible_frames: Vec<Vec<String>>,
    /// General visible+invisible dependency frame names per slot (for invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub dependency_frames: Vec<Vec<String>>,
    /// Mass-frame dependency names per slot (for invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub mass_frames: Vec<Vec<String>>,
    /// Invisible child frame names per slot (for multi-child invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub invisible_frames: Vec<Vec<String>>,
    /// Combinatoric output frame names per partition slot (for combinatoric jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub comb_frames: Vec<Vec<String>>,
    /// Object evaluation frame names per slot (for combinatoric jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub object_frames: Vec<Vec<String>>,
    /// Whether transverse projection mode is enabled (for combinatoric jigsaws).
    #[cfg_attr(feature = "serde", serde(default))]
    pub transverse: bool,
    /// Optional transverse projection axis (defaults to [`Vec3::Z_AXIS`] when `transverse` is `true`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub transverse_axis: Option<Vec3>,
    /// Optional electric charge constraints per combinatoric child slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub comb_charges: Vec<Option<Charge>>,
    /// Optional electric charge constraints per combinatoric object slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub object_charges: Vec<Option<Charge>>,
    /// Required metadata tag bitmasks per combinatoric child slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub required_tags: Vec<u64>,
    /// Forbidden metadata tag bitmasks per combinatoric child slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub forbidden_tags: Vec<u64>,
    /// Combinatoric search strategy (`Exhaustive` or `Beam`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub search_mode: CombinatoricSearchMode,
}

/// Declarative, human-readable, name-based configuration describing an entire
/// RJR [`LabTree`] without requiring internal numeric IDs.
///
/// Supports lossless round-tripping with [`LabTree::to_spec`] and JSON
/// import/export under the `serde` feature.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TreeSpec {
    /// Name of the root [`FrameKind::Lab`] frame.
    pub lab: String,
    /// Optional custom display title for the root lab frame.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub lab_title: Option<String>,
    /// Optional cap on exhaustive combinatoric trials per jigsaw.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_combinatoric_trials: Option<usize>,
    /// Non-lab frames in the decay tree.
    pub frames: Vec<FrameSpecEntry>,
    /// Frame groups (`Combinatoric` and `Invisible`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub groups: Vec<GroupSpecEntry>,
    /// Built-in jigsaws attached to groups.
    #[cfg_attr(feature = "serde", serde(default))]
    pub jigsaws: Vec<JigsawSpecEntry>,
}

impl JigsawKindSpec {
    /// The built-in `kind` without its transverse mode, or `None` for a custom one.
    fn from_kind(kind: JigsawKind) -> Option<Self> {
        Some(match kind {
            JigsawKind::SetMassInv => Self::SetMassInv,
            JigsawKind::SetRapidityInv { axis } => Self::SetRapidityInv {
                axis: (axis != Vec3::Z_AXIS).then_some(axis),
            },
            JigsawKind::MinMassesSqInv { n_pairs } => Self::MinMassesSqInv { n_pairs },
            JigsawKind::ContraBoostInv => Self::ContraBoostInv,
            JigsawKind::CombinedCBInv { n_cb } => Self::CombinedCBInv { n_cb },
            JigsawKind::MinMassDiffInv { n_pairs } => Self::MinMassDiffInv { n_pairs },
            JigsawKind::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            } => Self::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            },
            JigsawKind::MinMassesSqComb { n_comb, n_mass, .. } => {
                Self::MinMassesSqComb { n_comb, n_mass }
            }
            JigsawKind::MinMassesComb { .. } => Self::MinMassesComb,
            JigsawKind::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
                ..
            } => Self::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
            },
            JigsawKind::MinMassDiffComb { n_comb, n_mass, .. } => {
                Self::MinMassDiffComb { n_comb, n_mass }
            }
            JigsawKind::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
                ..
            } => Self::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
            },
            JigsawKind::CustomInv { .. } | JigsawKind::CustomComb { .. } => return None,
        })
    }

    /// The jigsaw kind, in non-transverse mode.
    fn into_kind(self) -> JigsawKind {
        let (transverse, transverse_axis) = (false, Vec3::Z_AXIS);
        match self {
            Self::SetMassInv => JigsawKind::SetMassInv,
            Self::SetRapidityInv { axis } => JigsawKind::SetRapidityInv {
                axis: axis.unwrap_or(Vec3::Z_AXIS),
            },
            Self::MinMassesSqInv { n_pairs } => JigsawKind::MinMassesSqInv { n_pairs },
            Self::ContraBoostInv => JigsawKind::ContraBoostInv,
            Self::CombinedCBInv { n_cb } => JigsawKind::CombinedCBInv { n_cb },
            Self::MinMassDiffInv { n_pairs } => JigsawKind::MinMassDiffInv { n_pairs },
            Self::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            } => JigsawKind::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            },
            Self::MinMassesSqComb { n_comb, n_mass } => JigsawKind::MinMassesSqComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            },
            Self::MinMassesComb => JigsawKind::MinMassesComb {
                transverse,
                transverse_axis,
            },
            Self::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
            } => JigsawKind::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
                transverse,
                transverse_axis,
            },
            Self::MinMassDiffComb { n_comb, n_mass } => JigsawKind::MinMassDiffComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            },
            Self::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
            } => JigsawKind::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
                transverse,
                transverse_axis,
            },
        }
    }
}

impl LabTree {
    /// Exports this [`LabTree`] as a declarative, name-based [`TreeSpec`].
    ///
    /// Returns [`RjrError::InvalidConfiguration`] if the tree contains custom
    /// trait-object jigsaws (`CustomInv` / `CustomComb`) or non-unique frame /
    /// group names.
    pub fn to_spec(&self) -> Result<TreeSpec, RjrError> {
        let mut frame_names = BTreeSet::new();
        for f in &self.frames {
            ensure_config(frame_names.insert(&f.name), || {
                format!("cannot export TreeSpec: duplicate frame name '{}'", f.name)
            })?;
        }
        let mut group_names = BTreeSet::new();
        for g in &self.groups {
            ensure_config(group_names.insert(g.name()), || {
                format!(
                    "cannot export TreeSpec: duplicate group name '{}'",
                    g.name()
                )
            })?;
        }

        // Non-lab frames in depth-first parent-before-child order.
        let mut frames = Vec::with_capacity(self.frames.len() - 1);
        let mut stack = vec![self.lab_frame];
        while let Some(fid) = stack.pop() {
            let f = &self.frames[fid.0];
            stack.extend(f.children.iter().rev());
            if let Some(parent) = f.parent {
                frames.push(FrameSpecEntry {
                    name: f.name.clone(),
                    title: (f.title != f.name).then(|| f.title.clone()),
                    kind: f.kind,
                    parent: self.frames[parent.0].name.clone(),
                    min_mass: f.min_mass,
                    charge: f.charge,
                });
            }
        }

        let groups = self
            .groups
            .iter()
            .map(|g| {
                let frames = self.frame_names(g.frames());
                let constraints = frames
                    .iter()
                    .zip(g.constraints())
                    .map(|(frame, c)| FrameConstraintSpec {
                        frame: frame.clone(),
                        min_elements: c.min_elements,
                        exclusive: c.exclusive,
                    })
                    .collect();
                GroupSpecEntry {
                    name: g.name().to_owned(),
                    kind: g.kind(),
                    frames,
                    constraints,
                }
            })
            .collect();

        let lab = &self.frames[self.lab_frame.0];
        let max_trials = self.max_combinatoric_trials;
        Ok(TreeSpec {
            lab: lab.name.clone(),
            lab_title: (lab.title != lab.name).then(|| lab.title.clone()),
            max_combinatoric_trials: (max_trials != DEFAULT_MAX_COMBINATORIC_TRIALS)
                .then_some(max_trials),
            frames,
            groups,
            jigsaws: self
                .jigsaws
                .iter()
                .map(|j| self.jigsaw_to_spec(j))
                .collect::<Result<_, _>>()?,
        })
    }

    fn jigsaw_to_spec(&self, j: &Jigsaw) -> Result<JigsawSpecEntry, RjrError> {
        let kind = JigsawKindSpec::from_kind(j.kind.clone()).ok_or_else(|| {
            invalid_config(format!(
                "TreeSpec only supports built-in jigsaw kinds; jigsaw '{}' is custom",
                j.name
            ))
        })?;
        let slot_names = |slots: &[Vec<FrameId>]| -> Vec<Vec<String>> {
            slots.iter().map(|slot| self.frame_names(slot)).collect()
        };

        let mut entry = JigsawSpecEntry {
            name: j.name.clone(),
            group: self.groups[j.group.0].name().to_owned(),
            kind,
            visible_frames: Vec::new(),
            dependency_frames: Vec::new(),
            mass_frames: Vec::new(),
            invisible_frames: Vec::new(),
            comb_frames: Vec::new(),
            object_frames: Vec::new(),
            transverse: j.is_transverse(),
            transverse_axis: j.is_transverse().then(|| j.transverse_axis()),
            comb_charges: unless_all_default(j.charge_for_child.clone()),
            object_charges: unless_all_default(j.charge_for_object.clone()),
            required_tags: unless_all_default(j.required_tags_for_child.clone()),
            forbidden_tags: unless_all_default(j.forbidden_tags_for_child.clone()),
            search_mode: j.search_mode,
        };
        if j.is_combinatoric() {
            entry.comb_frames = slot_names(&j.child_frames);
            entry.object_frames = slot_names(&j.dep_frames);
        } else {
            // Slots with invisible frames were filled by `add_inv_dependency_frame`.
            let (slots, mass_slots) = j.dep_frames.split_at(j.n_vis_slots());
            let is_visible =
                |slot: &[FrameId]| slot.iter().all(|fid| self.frames[fid.0].kind.is_visible());
            let mut visible = slot_names(slots);
            let mut dependency = visible.clone();
            for (i, slot) in slots.iter().enumerate() {
                if is_visible(slot) {
                    dependency[i].clear();
                } else {
                    visible[i].clear();
                }
            }
            entry.visible_frames = unless_all_default(visible);
            entry.dependency_frames = unless_all_default(dependency);
            entry.mass_frames = unless_all_default(slot_names(mass_slots));
            if j.n_children() > 1 {
                entry.invisible_frames = slot_names(&j.child_frames);
            }
        }
        Ok(entry)
    }

    fn frame_names(&self, frames: &[FrameId]) -> Vec<String> {
        frames
            .iter()
            .map(|fid| self.frames[fid.0].name.clone())
            .collect()
    }

    /// Builds and validates a [`LabTree`] from a declarative [`TreeSpec`].
    pub fn from_spec(spec: &TreeSpec) -> Result<Self, RjrError> {
        spec.build()
    }
}

/// Returns `slots` if any entry differs from `T::default()`, or an empty `Vec` otherwise.
fn unless_all_default<T: Default + PartialEq>(slots: Vec<T>) -> Vec<T> {
    if slots.iter().all(|slot| *slot == T::default()) {
        Vec::new()
    } else {
        slots
    }
}

/// A [`TreeBuilder`] method adding a frame to a jigsaw slot.
type AddFrame =
    fn(&mut TreeBuilder, JigsawId, FrameId, usize) -> Result<&mut TreeBuilder, RjrError>;

impl TreeSpec {
    /// Parses a [`TreeSpec`] from a JSON string (requires the `serde` feature).
    #[cfg(feature = "serde")]
    pub fn from_json_str(json: &str) -> Result<Self, RjrError> {
        serde_json::from_str(json).map_err(|e| RjrError::Io {
            message: format!("failed to parse TreeSpec JSON: {e}"),
        })
    }

    /// Serializes this [`TreeSpec`] as a compact JSON string (requires the `serde` feature).
    #[cfg(feature = "serde")]
    pub fn to_json_string(&self) -> Result<String, RjrError> {
        serde_json::to_string(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize TreeSpec: {e}"),
        })
    }

    /// Serializes this [`TreeSpec`] as a pretty-printed JSON string (requires the `serde` feature).
    #[cfg(feature = "serde")]
    pub fn to_json_pretty(&self) -> Result<String, RjrError> {
        serde_json::to_string_pretty(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize TreeSpec: {e}"),
        })
    }

    /// Validates and compiles this declarative specification into a [`LabTree`].
    pub fn build(&self) -> Result<LabTree, RjrError> {
        let mut b = TreeBuilder::new(&self.lab);
        if let Some(title) = &self.lab_title {
            b.set_frame_title(b.lab_frame(), title)?;
        }
        if let Some(max_trials) = self.max_combinatoric_trials {
            b.set_max_combinatoric_trials(max_trials)?;
        }

        let frame_ids = self.add_frames(&mut b)?;
        let frame_id = |name: &str| {
            frame_ids.get(name).copied().ok_or_else(|| {
                invalid_config(format!("TreeSpec references unknown frame '{name}'"))
            })
        };

        let mut group_ids = BTreeMap::new();
        for g in &self.groups {
            ensure_config(!group_ids.contains_key(g.name.as_str()), || {
                format!("TreeSpec contains duplicate group name '{}'", g.name)
            })?;
            let group = match g.kind {
                GroupKind::Combinatoric => b.add_combinatoric_group(&g.name),
                GroupKind::Invisible => b.add_invisible_group(&g.name),
            };
            for name in &g.frames {
                b.add_frame_to_group(group, frame_id(name)?)?;
            }
            for c in &g.constraints {
                b.set_min_elements(group, frame_id(&c.frame)?, c.min_elements, c.exclusive)?;
            }
            group_ids.insert(g.name.as_str(), group);
        }

        for j in &self.jigsaws {
            let &group = group_ids.get(j.group.as_str()).ok_or_else(|| {
                invalid_config(format!(
                    "TreeSpec jigsaw '{}' references unknown group '{}'",
                    j.name, j.group
                ))
            })?;
            let kind = j.kind.clone().into_kind();
            let is_combinatoric = kind.transverse_mode().is_some();
            let id = b.add_jigsaw(&j.name, group, kind)?;

            let slots: &[(&Vec<Vec<String>>, AddFrame)] = if is_combinatoric {
                &[
                    (&j.comb_frames, TreeBuilder::add_comb_frame),
                    (&j.object_frames, TreeBuilder::add_object_frame),
                ]
            } else {
                &[
                    (&j.visible_frames, TreeBuilder::add_inv_visible_frame),
                    (&j.dependency_frames, TreeBuilder::add_inv_dependency_frame),
                    (&j.mass_frames, TreeBuilder::add_inv_mass_frame),
                    (&j.invisible_frames, TreeBuilder::add_inv_invisible_frame),
                ]
            };
            for (frames, add_frame) in slots {
                for (slot, names) in frames.iter().enumerate() {
                    for name in names {
                        add_frame(&mut b, id, frame_id(name)?, slot)?;
                    }
                }
            }
            if is_combinatoric {
                j.configure_combinatoric(&mut b, id)?;
            }
        }
        b.build()
    }

    /// Adds frames in topological parent-before-child order, preserving input order among peers.
    fn add_frames(&self, b: &mut TreeBuilder) -> Result<BTreeMap<&str, FrameId>, RjrError> {
        let mut names = BTreeSet::from([self.lab.as_str()]);
        for f in &self.frames {
            ensure_config(names.insert(&f.name), || {
                format!("TreeSpec contains duplicate frame name '{}'", f.name)
            })?;
            ensure_topology(f.kind != FrameKind::Lab, || {
                format!("TreeSpec frame '{}' cannot have FrameKind::Lab", f.name)
            })?;
        }

        let mut ids = BTreeMap::from([(self.lab.as_str(), b.lab_frame())]);
        let mut pending: Vec<&FrameSpecEntry> = self.frames.iter().collect();
        while let Some(first) = pending.first().copied() {
            let n_pending = pending.len();
            let mut orphans = Vec::new();
            for f in pending {
                let Some(&parent) = ids.get(f.parent.as_str()) else {
                    orphans.push(f);
                    continue;
                };
                let id = b.add_frame(&f.name, f.kind, parent)?;
                if let Some(title) = &f.title {
                    b.set_frame_title(id, title)?;
                }
                if f.min_mass != 0.0 {
                    b.set_invisible_min_mass(id, f.min_mass)?;
                }
                if f.charge != Charge::ZERO {
                    b.set_visible_charge(id, f.charge)?;
                }
                ids.insert(&f.name, id);
            }
            if orphans.len() == n_pending {
                return Err(invalid_topology(format!(
                    "TreeSpec frame has unknown or cyclic parent: '{}' (parent '{}')",
                    first.name, first.parent
                )));
            }
            pending = orphans;
        }
        Ok(ids)
    }
}

impl JigsawSpecEntry {
    /// Applies the settings that only combinatoric jigsaws have.
    fn configure_combinatoric(&self, b: &mut TreeBuilder, id: JigsawId) -> Result<(), RjrError> {
        if self.transverse {
            b.set_jigsaw_transverse(id, true, self.transverse_axis.unwrap_or(Vec3::Z_AXIS))?;
        }
        for (slot, charge) in self.comb_charges.iter().enumerate() {
            if let Some(charge) = *charge {
                b.set_comb_charge(id, slot, charge)?;
            }
        }
        for (slot, charge) in self.object_charges.iter().enumerate() {
            if let Some(charge) = *charge {
                b.set_object_charge(id, slot, charge)?;
            }
        }
        for (slot, &tags) in self.required_tags.iter().enumerate() {
            if tags != 0 {
                b.set_comb_required_tags(id, slot, tags)?;
            }
        }
        for (slot, &tags) in self.forbidden_tags.iter().enumerate() {
            if tags != 0 {
                b.set_comb_forbidden_tags(id, slot, tags)?;
            }
        }
        b.set_comb_search_mode(id, self.search_mode)?;
        Ok(())
    }
}
