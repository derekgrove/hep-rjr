//! Composable kinematic and combinatoric jigsaws, user-defined jigsaw rule traits,
//! rule contexts, and trace records. Scheduling lives in `schedule`, per-event
//! execution in `execute`.

use core::fmt;
use std::sync::Arc;

#[cfg(feature = "serde")]
use std::collections::BTreeMap;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::execute::{
    apply_assignments, execute_jigsaw, state_minimum_mass, validate_child_constraints,
    validate_object_constraints, JigsawExecScratch,
};
use crate::engine::frame::{FrameId, FrameSpec};
use crate::engine::group::{frame_set_equal, ElementConstraint, GroupId};
use crate::engine::state::{Charge, StateId, StateStore};
use crate::error::RjrError;
use crate::lorentz::{clamp_nonneg, FourVector, Vec3};

/// Default maximum combinatoric search space size (`n_comb^n_input`) guarded against
/// runaway enumeration unless overridden via
/// [`TreeBuilder::set_max_combinatoric_trials`](crate::engine::frame::TreeBuilder::set_max_combinatoric_trials).
pub const DEFAULT_MAX_COMBINATORIC_TRIALS: usize = 16_777_216; // 2^24

/// Maximum number of child or dependency slots permitted on a single jigsaw.
pub const MAX_JIGSAW_SLOTS: usize = 64;

/// Single visible object supplied to a [`CombinatoricGroup`](crate::engine::group::CombinatoricGroup),
/// carrying its laboratory four-momentum, rational electric [`Charge`], and
/// user-defined 64-bit metadata tag bitmask.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CombinatoricObject {
    /// Laboratory four-momentum.
    pub p: FourVector,
    /// Rational electric charge (default `0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
    /// Optional user-defined bitmask of object tags (e.g. b-tag, lepton flavor, jet ID).
    #[cfg_attr(feature = "serde", serde(default))]
    pub tags: u64,
}

impl CombinatoricObject {
    /// Constructs a neutral, untagged combinatoric object from a four-vector.
    #[inline]
    pub const fn new(p: FourVector) -> Self {
        Self {
            p,
            charge: Charge::ZERO,
            tags: 0,
        }
    }

    /// Constructs a combinatoric object with momentum, charge, and metadata tags.
    #[inline]
    pub fn with_charge_and_tags(p: FourVector, charge: impl Into<Charge>, tags: u64) -> Self {
        Self {
            p,
            charge: charge.into(),
            tags,
        }
    }
}

/// Opaque identifier for a jigsaw inside a [`LabTree`](crate::engine::frame::LabTree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JigsawId(pub usize);

impl fmt::Display for JigsawId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Jigsaw({})", self.0)
    }
}

/// Search strategy for a combinatoric jigsaw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum CombinatoricSearchMode {
    /// Exact exhaustive base-`k` enumeration (default, matches `RestFrames`).
    #[default]
    Exhaustive,
    /// Beam search retaining the top `width` partial assignments per step followed
    /// by greedy single-object local refinement. Scales to high multiplicity
    /// (`N >= 12`) where exhaustive `k^N` enumeration exceeds the trial cap.
    Beam {
        /// Number of partial assignments retained at each step (`>= 1`).
        width: usize,
    },
}

/// Specific algorithm implemented by a jigsaw.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum JigsawKind {
    /// Sets the invariant mass of an invisible state to its downstream minimum
    /// mass (`RestFrames::SetMassInvJigsaw`).
    SetMassInv,
    /// Sets the longitudinal rapidity of an invisible state along `axis` to
    /// match its visible dependency system (`RestFrames::SetRapidityInvJigsaw`).
    SetRapidityInv {
        /// Longitudinal axis (defaults to [`Vec3::Z_AXIS`]).
        axis: Vec3,
    },
    /// Splits an invisible state into `n_pairs` children minimizing the sum of
    /// squared visible+invisible masses (`RestFrames::MinMassesSqInvJigsaw`).
    MinMassesSqInv {
        /// Number of `(visible, invisible)` pairs (`2..=MAX_JIGSAW_SLOTS`).
        n_pairs: usize,
    },
    /// Closed-form two-body contra-boost invisible split
    /// (`RestFrames::ContraBoostInvJigsaw`).
    ContraBoostInv,
    /// Combined multi-pair contra-boost invisible split
    /// (`RestFrames::CombinedCBInvJigsaw`).
    CombinedCBInv {
        /// Number of contra-boost pairs (`2 * n_cb` invisible/visible slots).
        n_cb: usize,
    },
    /// Splits an invisible state into `n_pairs` children minimizing pairwise
    /// parent mass differences `sum_{i<j} (M_i - M_j)^2`
    /// (`RestFrames::MinMassDiffInvJigsaw`).
    ///
    /// Uses an exact closed-form analytic solution for `n_pairs == 2` and a
    /// deterministic pure-Rust SO(3) rotation optimizer for `n_pairs >= 3`,
    /// preserving exact 4-momentum conservation and child minimum masses.
    MinMassDiffInv {
        /// Number of `(visible, invisible)` pairs (`2..=MAX_JIGSAW_SLOTS`).
        n_pairs: usize,
    },
    /// Splits an invisible state into `pole_masses.len()` children maximizing
    /// the product of Breit-Wigner resonance probabilities
    /// `prod_i BW(M_i; pole_masses[i], widths[i])`
    /// (`RestFrames::MaxProbBreitWignerInvJigsaw`).
    MaxProbBreitWignerInv {
        /// Resonance pole masses (`>= 0`, length `>= 2`).
        pole_masses: Vec<f64>,
        /// Resonance widths (`> 0`, same length as `pole_masses`).
        widths: Vec<f64>,
    },
    /// Combinatoric partition minimizing the sum of squared invariant masses
    /// (in 3D or projected transverse to `transverse_axis`) via base-`k`
    /// enumeration (`RestFrames::MinMassesSqCombJigsaw`).
    MinMassesSqComb {
        /// Number of output combinatoric partitions (`>= 2`).
        n_comb: usize,
        /// Number of mass/object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Whether to project every dependency state perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
    /// Two-hemisphere combinatoric partition maximizing CM decay momentum via
    /// `O(N^3)` probe-pair plane splits when eligible, or `1 / get_p` fallback
    /// enumeration (`RestFrames::MinMassesCombJigsaw`).
    MinMassesComb {
        /// Whether to project inputs/states perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
    /// Combinatoric partition minimizing `sum_i ((M_i - pole_masses[i]) / sigmas[i])^2`
    /// (`RestFrames::MinMassChi2CombJigsaw`).
    MinMassChi2Comb {
        /// Number of output combinatoric partitions (`>= 2`).
        n_comb: usize,
        /// Number of mass/object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Target masses per object slot (`>= 0`).
        pole_masses: Vec<f64>,
        /// Mass uncertainties per object slot (`> 0`).
        sigmas: Vec<f64>,
        /// Whether to project every dependency state perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
    /// Combinatoric partition minimizing pairwise mass differences
    /// `sum_{i<j} (M_i - M_j)^2` (`RestFrames::MinMassDiffCombJigsaw`).
    ///
    /// Implements the intended physics (fixing two upstream bugs in
    /// `MinMassDiffCombJigsaw.cc`: an inverted transverse projection check and
    /// an inner loop condition testing `i` instead of `j`).
    MinMassDiffComb {
        /// Number of output combinatoric partitions (`>= 2`).
        n_comb: usize,
        /// Number of mass/object evaluation slots (`>= 2`).
        n_mass: usize,
        /// Whether to project every dependency state perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
    /// Combinatoric partition minimizing
    /// `sum_i ln((M_i^2 - pole_masses[i]^2)^2 + pole_masses[i]^2 * widths[i]^2)`
    /// (equivalently maximizing `prod_i BW(M_i)` without floating-point
    /// overflow/underflow, `RestFrames::MaxProbBreitWignerCombJigsaw`).
    MaxProbBreitWignerComb {
        /// Number of output combinatoric partitions (`>= 2`).
        n_comb: usize,
        /// Number of mass/object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Resonance pole masses (`>= 0`).
        pole_masses: Vec<f64>,
        /// Resonance widths (`> 0`).
        widths: Vec<f64>,
        /// Whether to project every dependency state perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
    /// User-defined invisible jigsaw rule (`RestFrames::InvisibleJigsaw` subclass).
    CustomInv {
        /// Optional stable registry name for JSON serialization via `RuleRegistry` (`serde` feature).
        rule_name: Option<String>,
        /// Shared handle to the user's [`InvisibleRule`].
        rule: InvisibleRuleHandle,
    },
    /// User-defined combinatoric jigsaw rule (`RestFrames::CombinatoricJigsaw` subclass).
    CustomComb {
        /// Optional stable registry name for JSON serialization via `RuleRegistry` (`serde` feature).
        rule_name: Option<String>,
        /// Shared handle to the user's [`CombinatoricRule`].
        rule: CombinatoricRuleHandle,
        /// Whether transverse mode was requested via `set_jigsaw_transverse`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
}

/// Serde wire representation of [`JigsawKind`], supporting all 12 built-in variants
/// and named custom rules resolved via [`RuleRegistry`].
#[cfg(feature = "serde")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum JigsawKindWire {
    SetMassInv,
    SetRapidityInv {
        axis: Vec3,
    },
    MinMassesSqInv {
        n_pairs: usize,
    },
    ContraBoostInv,
    CombinedCBInv {
        n_cb: usize,
    },
    MinMassDiffInv {
        n_pairs: usize,
    },
    MaxProbBreitWignerInv {
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
    },
    MinMassesSqComb {
        n_comb: usize,
        n_mass: usize,
        transverse: bool,
        transverse_axis: Vec3,
    },
    MinMassesComb {
        transverse: bool,
        transverse_axis: Vec3,
    },
    MinMassChi2Comb {
        n_comb: usize,
        n_mass: usize,
        pole_masses: Vec<f64>,
        sigmas: Vec<f64>,
        transverse: bool,
        transverse_axis: Vec3,
    },
    MinMassDiffComb {
        n_comb: usize,
        n_mass: usize,
        transverse: bool,
        transverse_axis: Vec3,
    },
    MaxProbBreitWignerComb {
        n_comb: usize,
        n_mass: usize,
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
        transverse: bool,
        transverse_axis: Vec3,
    },
    CustomInvNamed {
        rule_name: String,
        n_invisible: usize,
        n_visible: usize,
    },
    CustomCombNamed {
        rule_name: String,
        n_partitions: usize,
        n_objects: usize,
        transverse: bool,
        transverse_axis: Vec3,
    },
}

#[cfg(feature = "serde")]
impl JigsawKindWire {
    pub(crate) fn from_kind(kind: &JigsawKind) -> Result<Self, String> {
        Ok(match kind {
            JigsawKind::SetMassInv => Self::SetMassInv,
            JigsawKind::SetRapidityInv { axis } => Self::SetRapidityInv { axis: *axis },
            JigsawKind::MinMassesSqInv { n_pairs } => Self::MinMassesSqInv { n_pairs: *n_pairs },
            JigsawKind::ContraBoostInv => Self::ContraBoostInv,
            JigsawKind::CombinedCBInv { n_cb } => Self::CombinedCBInv { n_cb: *n_cb },
            JigsawKind::MinMassDiffInv { n_pairs } => Self::MinMassDiffInv { n_pairs: *n_pairs },
            JigsawKind::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            } => Self::MaxProbBreitWignerInv {
                pole_masses: pole_masses.clone(),
                widths: widths.clone(),
            },
            JigsawKind::MinMassesSqComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            } => Self::MinMassesSqComb {
                n_comb: *n_comb,
                n_mass: *n_mass,
                transverse: *transverse,
                transverse_axis: *transverse_axis,
            },
            JigsawKind::MinMassesComb {
                transverse,
                transverse_axis,
            } => Self::MinMassesComb {
                transverse: *transverse,
                transverse_axis: *transverse_axis,
            },
            JigsawKind::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
                transverse,
                transverse_axis,
            } => Self::MinMassChi2Comb {
                n_comb: *n_comb,
                n_mass: *n_mass,
                pole_masses: pole_masses.clone(),
                sigmas: sigmas.clone(),
                transverse: *transverse,
                transverse_axis: *transverse_axis,
            },
            JigsawKind::MinMassDiffComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            } => Self::MinMassDiffComb {
                n_comb: *n_comb,
                n_mass: *n_mass,
                transverse: *transverse,
                transverse_axis: *transverse_axis,
            },
            JigsawKind::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
                transverse,
                transverse_axis,
            } => Self::MaxProbBreitWignerComb {
                n_comb: *n_comb,
                n_mass: *n_mass,
                pole_masses: pole_masses.clone(),
                widths: widths.clone(),
                transverse: *transverse,
                transverse_axis: *transverse_axis,
            },
            JigsawKind::CustomInv { rule_name, rule } => {
                let name = rule_name.as_deref().ok_or_else(|| {
                    "cannot serialize anonymous custom invisible rule; provide a rule_name or register it in a RuleRegistry".to_owned()
                })?;
                Self::CustomInvNamed {
                    rule_name: name.to_owned(),
                    n_invisible: rule.0.n_invisible(),
                    n_visible: rule.0.n_visible(),
                }
            }
            JigsawKind::CustomComb {
                rule_name,
                rule,
                transverse,
                transverse_axis,
            } => {
                let name = rule_name.as_deref().ok_or_else(|| {
                    "cannot serialize anonymous custom combinatoric rule; provide a rule_name or register it in a RuleRegistry".to_owned()
                })?;
                Self::CustomCombNamed {
                    rule_name: name.to_owned(),
                    n_partitions: rule.0.n_partitions(),
                    n_objects: rule.0.n_objects(),
                    transverse: *transverse,
                    transverse_axis: *transverse_axis,
                }
            }
        })
    }

    pub(crate) fn into_kind(self, registry: Option<&RuleRegistry>) -> Result<JigsawKind, RjrError> {
        Ok(match self {
            Self::SetMassInv => JigsawKind::SetMassInv,
            Self::SetRapidityInv { axis } => JigsawKind::SetRapidityInv { axis },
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
            Self::MinMassesSqComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            } => JigsawKind::MinMassesSqComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            },
            Self::MinMassesComb {
                transverse,
                transverse_axis,
            } => JigsawKind::MinMassesComb {
                transverse,
                transverse_axis,
            },
            Self::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
                transverse,
                transverse_axis,
            } => JigsawKind::MinMassChi2Comb {
                n_comb,
                n_mass,
                pole_masses,
                sigmas,
                transverse,
                transverse_axis,
            },
            Self::MinMassDiffComb {
                n_comb,
                n_mass,
                transverse,
                transverse_axis,
            } => JigsawKind::MinMassDiffComb {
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
                transverse,
                transverse_axis,
            } => JigsawKind::MaxProbBreitWignerComb {
                n_comb,
                n_mass,
                pole_masses,
                widths,
                transverse,
                transverse_axis,
            },
            Self::CustomInvNamed {
                rule_name,
                n_invisible,
                n_visible,
            } => {
                let reg = registry.ok_or_else(|| RjrError::InvalidConfiguration {
                    message: format!(
                        "custom invisible rule '{rule_name}' requires a RuleRegistry; use LabTree::from_json_str_with_registry"
                    ),
                })?;
                let rule = reg
                    .get_invisible(&rule_name)
                    .ok_or_else(|| RjrError::InvalidConfiguration {
                        message: format!(
                            "custom invisible rule '{rule_name}' is not registered in RuleRegistry"
                        ),
                    })?
                    .clone();
                if rule.0.n_invisible() != n_invisible || rule.0.n_visible() != n_visible {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "registered invisible rule '{rule_name}' has slots ({}, {}), expected ({n_invisible}, {n_visible})",
                            rule.0.n_invisible(),
                            rule.0.n_visible()
                        ),
                    });
                }
                JigsawKind::CustomInv {
                    rule_name: Some(rule_name),
                    rule,
                }
            }
            Self::CustomCombNamed {
                rule_name,
                n_partitions,
                n_objects,
                transverse,
                transverse_axis,
            } => {
                let reg = registry.ok_or_else(|| RjrError::InvalidConfiguration {
                    message: format!(
                        "custom combinatoric rule '{rule_name}' requires a RuleRegistry; use LabTree::from_json_str_with_registry"
                    ),
                })?;
                let rule = reg
                    .get_combinatoric(&rule_name)
                    .ok_or_else(|| RjrError::InvalidConfiguration {
                        message: format!(
                            "custom combinatoric rule '{rule_name}' is not registered in RuleRegistry"
                        ),
                    })?
                    .clone();
                if rule.0.n_partitions() != n_partitions || rule.0.n_objects() != n_objects {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "registered combinatoric rule '{rule_name}' has slots ({}, {}), expected ({n_partitions}, {n_objects})",
                            rule.0.n_partitions(),
                            rule.0.n_objects()
                        ),
                    });
                }
                JigsawKind::CustomComb {
                    rule_name: Some(rule_name),
                    rule,
                    transverse,
                    transverse_axis,
                }
            }
        })
    }
}

#[cfg(feature = "serde")]
impl Serialize for JigsawKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let wire = JigsawKindWire::from_kind(self).map_err(serde::ser::Error::custom)?;
        wire.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for JigsawKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = JigsawKindWire::deserialize(deserializer)?;
        wire.into_kind(None).map_err(serde::de::Error::custom)
    }
}

/// A user-defined invisible jigsaw rule (`RestFrames::InvisibleJigsaw` subclass).
pub trait InvisibleRule: Send + Sync + fmt::Debug {
    /// Number of invisible child states produced (`Ninvisible`, must be `1..=64`).
    fn n_invisible(&self) -> usize;

    /// Number of visible/dependency slots consumed (`Nvisible`, must be `0..=64`).
    fn n_visible(&self) -> usize;

    /// Whether `minimum_mass` reads the mass-frame slots
    /// (`InvisibleJigsaw::m_InvMassDependancy`).
    fn uses_mass_frames(&self) -> bool {
        false
    }

    /// Whether this rule's execution depends transitively on downstream invisible
    /// child minimum masses (like `SetMassInvJigsaw::FillJigsawDependancies`).
    ///
    /// Return `true` for custom `SetMass`-style rules so the scheduler orders
    /// upstream combinatoric/mass dependencies properly inside combinatoric trees.
    fn depends_on_child_minimum_masses(&self) -> bool {
        false
    }

    /// Optional stable registry identifier used when serializing/deserializing a
    /// [`LabTree`](crate::engine::frame::LabTree) with a `RuleRegistry` (`serde` feature).
    fn rule_name(&self) -> Option<&str> {
        None
    }

    /// `InvisibleJigsaw::GetMinimumMass`. Defaults to the base-class behavior:
    /// the sum of the children's non-negative minimum masses.
    fn minimum_mass(&self, ctx: &InvisibleRuleContext<'_>) -> f64 {
        (0..ctx.n_children())
            .filter_map(|i| ctx.child_minimum_mass(i))
            .map(clamp_nonneg)
            .sum()
    }

    /// `InvisibleJigsaw::AnalyzeEvent`: write one four-vector per child into `out`
    /// (`out.len() == self.n_invisible()`).
    fn solve(&self, ctx: &InvisibleRuleContext<'_>, out: &mut [FourVector])
        -> Result<(), RjrError>;
}

/// A user-defined combinatoric metric (`RestFrames::CombinatoricJigsaw::EvaluateMetric`).
///
/// Implementing [`CombinatoricMetric`] automatically implements [`CombinatoricRule`]
/// via a blanket impl so the engine handles enumeration (or beam search),
/// multiplicity/charge/tag constraints, nested dependency jigsaws, overrides,
/// and tracing automatically.
pub trait CombinatoricMetric: Send + Sync + fmt::Debug {
    /// Number of output partitions (`Ncomb`, must be `2..=64`).
    fn n_partitions(&self) -> usize;

    /// Number of object evaluation slots (`Nobject`, must be `1..=64`).
    fn n_objects(&self) -> usize;

    /// Optional stable registry identifier used when serializing/deserializing a
    /// [`LabTree`](crate::engine::frame::LabTree) with a `RuleRegistry` (`serde` feature).
    fn rule_name(&self) -> Option<&str> {
        None
    }

    /// Evaluates the objective metric for the current trial assignment; smaller
    /// values win (with strict `<` tie-breaking). Returning `None` rejects the
    /// trial (matching C++ `EvaluateMetric` returning `false`).
    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64>;
}

/// Full user-defined combinatoric jigsaw rule (`RestFrames::CombinatoricJigsaw` subclass),
/// supporting both metric-only evaluation ([`Self::evaluate`]) and optional
/// full-algorithm overrides ([`Self::solve`], mirroring `CombinatoricJigsaw::AnalyzeEvent`
/// for custom `O(N^3)`, Hungarian, clustering, or branch-and-bound solvers).
pub trait CombinatoricRule: Send + Sync + fmt::Debug {
    /// Number of output partitions (`Ncomb`, must be `2..=64`).
    fn n_partitions(&self) -> usize;

    /// Number of object evaluation slots (`Nobject`, must be `1..=64`).
    fn n_objects(&self) -> usize;

    /// Optional stable registry identifier used when serializing/deserializing a
    /// [`LabTree`](crate::engine::frame::LabTree) with a `RuleRegistry` (`serde` feature).
    fn rule_name(&self) -> Option<&str> {
        None
    }

    /// Evaluates the objective metric for the current trial assignment; smaller
    /// values win. Returning `None` rejects the trial.
    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64>;

    /// Optional custom search algorithm overriding `CombinatoricJigsaw::AnalyzeEvent`.
    ///
    /// Return `Ok(None)` (the default) to use the engine's standard exhaustive or
    /// beam search via [`Self::evaluate`]. Return `Ok(Some(assignments))` with a
    /// partition index (`0..self.n_partitions()`) per input object to bypass
    /// enumeration completely. Return `Err(RjrError::InvalidInput { .. })` if the
    /// custom algorithm determines no valid assignment exists.
    fn solve(
        &self,
        _ctx: &mut CombinatoricSolveContext<'_>,
    ) -> Result<Option<Vec<usize>>, RjrError> {
        Ok(None)
    }
}

impl<T: CombinatoricMetric> CombinatoricRule for T {
    fn n_partitions(&self) -> usize {
        CombinatoricMetric::n_partitions(self)
    }

    fn n_objects(&self) -> usize {
        CombinatoricMetric::n_objects(self)
    }

    fn rule_name(&self) -> Option<&str> {
        CombinatoricMetric::rule_name(self)
    }

    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
        CombinatoricMetric::evaluate(self, ctx)
    }
}

/// Shared handle to an [`InvisibleRule`] stored inside [`JigsawKind::CustomInv`].
#[derive(Clone)]
pub struct InvisibleRuleHandle(pub Arc<dyn InvisibleRule>);

/// Shared handle to a [`CombinatoricRule`] stored inside [`JigsawKind::CustomComb`].
#[derive(Clone)]
pub struct CombinatoricRuleHandle(pub Arc<dyn CombinatoricRule>);

/// Backwards-compatible alias for [`CombinatoricRuleHandle`].
pub type CombinatoricMetricHandle = CombinatoricRuleHandle;

impl fmt::Debug for InvisibleRuleHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl fmt::Debug for CombinatoricRuleHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl PartialEq for InvisibleRuleHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl PartialEq for CombinatoricRuleHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Registry mapping stable rule names to custom [`InvisibleRule`] and
/// [`CombinatoricRule`] implementations for JSON serialization/deserialization
/// of [`LabTree`](crate::engine::frame::LabTree)s containing custom rules.
#[cfg(feature = "serde")]
#[derive(Debug, Default, Clone)]
pub struct RuleRegistry {
    invisible: BTreeMap<String, InvisibleRuleHandle>,
    combinatoric: BTreeMap<String, CombinatoricRuleHandle>,
}

#[cfg(feature = "serde")]
impl RuleRegistry {
    /// Creates an empty rule registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an [`InvisibleRule`] under `name`.
    pub fn register_invisible(
        &mut self,
        name: impl Into<String>,
        rule: impl InvisibleRule + 'static,
    ) -> &mut Self {
        self.invisible
            .insert(name.into(), InvisibleRuleHandle(Arc::new(rule)));
        self
    }

    /// Registers a [`CombinatoricRule`] (including any [`CombinatoricMetric`]) under `name`.
    pub fn register_combinatoric(
        &mut self,
        name: impl Into<String>,
        rule: impl CombinatoricRule + 'static,
    ) -> &mut Self {
        self.combinatoric
            .insert(name.into(), CombinatoricRuleHandle(Arc::new(rule)));
        self
    }

    /// Looks up a registered invisible rule by name.
    pub fn get_invisible(&self, name: &str) -> Option<&InvisibleRuleHandle> {
        self.invisible.get(name)
    }

    /// Looks up a registered combinatoric rule by name.
    pub fn get_combinatoric(&self, name: &str) -> Option<&CombinatoricRuleHandle> {
        self.combinatoric.get(name)
    }
}

/// Read-only, bounds-checked event view handed to an [`InvisibleRule`].
pub struct InvisibleRuleContext<'a> {
    pub(super) j: &'a Jigsaw,
    pub(super) frames: &'a [FrameSpec],
    pub(super) jigsaws: &'a [Jigsaw],
    pub(super) store: &'a StateStore,
}

impl InvisibleRuleContext<'_> {
    /// Parent invisible state four-vector (`GetParentState().GetFourVector()`).
    #[inline]
    pub fn parent(&self) -> FourVector {
        self.j
            .parent_state
            .map_or(FourVector::ZERO, |s| self.store.four_vector(s))
    }

    /// Number of invisible child states produced by this jigsaw.
    #[inline]
    pub fn n_children(&self) -> usize {
        self.j.child_states.len()
    }

    /// Number of visible/dependency slots declared by this jigsaw.
    #[inline]
    pub fn n_visible(&self) -> usize {
        self.j.n_vis_slots()
    }

    /// Summed four-vector of visible/dependency slot `slot`
    /// (`GetDependancyStates(slot).GetFourVector()`), or `None` if `slot >= n_visible()`.
    #[inline]
    pub fn visible(&self, slot: usize) -> Option<FourVector> {
        if slot >= self.j.n_vis_slots() {
            return None;
        }
        Some(self.store.sum_four_vectors(&self.j.dep_states[slot]))
    }

    /// Individual dependency state four-vectors making up visible slot `slot`,
    /// or `None` if `slot >= n_visible()`.
    #[inline]
    pub fn visible_parts(&self, slot: usize) -> Option<impl Iterator<Item = FourVector> + '_> {
        if slot >= self.j.n_vis_slots() {
            return None;
        }
        Some(
            self.j.dep_states[slot]
                .iter()
                .map(|&sid| self.store.four_vector(sid)),
        )
    }

    /// Summed four-vector of mass-frame slot `slot`
    /// (`GetDependancyStates(Nvis + slot).GetFourVector()`), or `None` if `slot >= n_visible()`.
    #[inline]
    pub fn mass_frames(&self, slot: usize) -> Option<FourVector> {
        let n_vis = self.j.n_vis_slots();
        if slot >= n_vis {
            return None;
        }
        Some(
            self.store
                .sum_four_vectors(&self.j.dep_states[n_vis + slot]),
        )
    }

    /// Individual dependency state four-vectors making up mass-frame slot `slot`,
    /// or `None` if `slot >= n_visible()`.
    #[inline]
    pub fn mass_frame_parts(&self, slot: usize) -> Option<impl Iterator<Item = FourVector> + '_> {
        let n_vis = self.j.n_vis_slots();
        if slot >= n_vis {
            return None;
        }
        Some(
            self.j.dep_states[n_vis + slot]
                .iter()
                .map(|&sid| self.store.four_vector(sid)),
        )
    }

    /// Downstream minimum mass of invisible child `i` (`GetChildState(i).GetMinimumMass()`),
    /// or `None` if `i >= n_children()`.
    #[inline]
    pub fn child_minimum_mass(&self, i: usize) -> Option<f64> {
        self.j
            .child_states
            .get(i)
            .map(|&csid| state_minimum_mass(csid, self.frames, self.jigsaws, self.store))
    }
}

/// Read-only, bounds-checked trial view handed to a [`CombinatoricMetric`] or
/// [`CombinatoricRule`].
pub struct CombinatoricRuleContext<'a> {
    pub(super) j: &'a Jigsaw,
    pub(super) store: &'a StateStore,
}

impl CombinatoricRuleContext<'_> {
    /// Number of object evaluation slots (`Nobject`).
    #[inline]
    pub fn n_objects(&self) -> usize {
        self.j.dep_states.len()
    }

    /// Number of output combinatoric partitions (`Ncomb`).
    #[inline]
    pub fn n_partitions(&self) -> usize {
        self.j.child_states.len()
    }

    /// Summed four-vector of object evaluation slot `slot`
    /// (`GetDependancyStates(slot).GetFourVector()`), or `None` if out of range.
    #[inline]
    pub fn object(&self, slot: usize) -> Option<FourVector> {
        self.j
            .dep_states
            .get(slot)
            .map(|sids| self.store.sum_four_vectors(sids))
    }

    /// Individual state four-vectors making up object evaluation slot `slot`,
    /// or `None` if out of range.
    #[inline]
    pub fn object_parts(&self, slot: usize) -> Option<impl Iterator<Item = FourVector> + '_> {
        self.j
            .dep_states
            .get(slot)
            .map(|sids| sids.iter().map(|&sid| self.store.four_vector(sid)))
    }

    /// Summed four-vector of combinatoric output partition `slot`, or `None` if out of range.
    #[inline]
    pub fn partition(&self, slot: usize) -> Option<FourVector> {
        self.j
            .child_states
            .get(slot)
            .map(|&sid| self.store.four_vector(sid))
    }

    /// Number of elements currently assigned to partition `slot`, or `None` if out of range.
    #[inline]
    pub fn partition_count(&self, slot: usize) -> Option<usize> {
        self.j
            .child_states
            .get(slot)
            .map(|&sid| self.store.get(sid).elements.len())
    }

    /// Individual element four-vectors currently assigned to partition `slot`,
    /// or `None` if out of range.
    #[inline]
    pub fn partition_parts(&self, slot: usize) -> Option<impl Iterator<Item = FourVector> + '_> {
        self.j.child_states.get(slot).map(|&sid| {
            self.store
                .get(sid)
                .elements
                .iter()
                .map(|&esid| self.store.four_vector(esid))
        })
    }

    /// Total electric charge of object evaluation slot `slot`, or `None` if out of range.
    #[inline]
    pub fn object_charge(&self, slot: usize) -> Option<Charge> {
        self.j
            .dep_states
            .get(slot)
            .map(|sids| self.store.sum_charges(sids))
    }

    /// Total electric charge of combinatoric output partition `slot`, or `None` if out of range.
    #[inline]
    pub fn partition_charge(&self, slot: usize) -> Option<Charge> {
        self.j
            .child_states
            .get(slot)
            .map(|&sid| self.store.charge(sid))
    }

    /// Iterator over per-element `u64` tag bitmasks currently assigned to partition `slot`,
    /// or `None` if out of range.
    #[inline]
    pub fn partition_tags(&self, slot: usize) -> Option<impl Iterator<Item = u64> + '_> {
        self.j.child_states.get(slot).map(|&sid| {
            self.store
                .get(sid)
                .elements
                .iter()
                .map(|&esid| self.store.get(esid).tags)
        })
    }

    /// Bitwise OR of all element `u64` tag bitmasks currently assigned to partition `slot`,
    /// or `None` if out of range.
    #[inline]
    pub fn partition_tags_union(&self, slot: usize) -> Option<u64> {
        self.j
            .child_states
            .get(slot)
            .map(|&sid| self.store.tags_union(sid))
    }

    /// Whether transverse projection mode is enabled (`IsTransverse()`).
    #[inline]
    pub fn is_transverse(&self) -> bool {
        self.j.is_transverse()
    }

    /// Unit transverse projection axis (`GetTransverseAxis()`).
    #[inline]
    pub fn transverse_axis(&self) -> Vec3 {
        self.j.transverse_axis()
    }
}

/// Interactive solver context handed to [`CombinatoricRule::solve`], enabling
/// arbitrary custom combinatoric search algorithms (`O(N^3)`, Hungarian,
/// clustering, branch-and-bound, etc.) with full access to constraints,
/// per-object charges/tags, and nested dependency jigsaw execution.
pub struct CombinatoricSolveContext<'a> {
    pub(super) j: &'a Jigsaw,
    pub(super) input_states: &'a [StateId],
    pub(super) frames: &'a [FrameSpec],
    pub(super) jigsaws: &'a [Jigsaw],
    pub(super) store: &'a mut StateStore,
    pub(super) overrides: &'a [JigsawOverride],
    pub(super) max_trials: usize,
    pub(super) scratch: &'a mut JigsawExecScratch,
    pub(super) depth: usize,
    pub(super) last_nested_error: Option<RjrError>,
}

impl CombinatoricSolveContext<'_> {
    /// Number of input objects to partition.
    #[inline]
    pub fn n_inputs(&self) -> usize {
        self.input_states.len()
    }

    /// Number of output partitions (`Ncomb`).
    #[inline]
    pub fn n_partitions(&self) -> usize {
        self.j.n_children()
    }

    /// Number of object evaluation slots (`Nobject`).
    #[inline]
    pub fn n_objects(&self) -> usize {
        self.j.n_dep_slots()
    }

    /// Iterator over the input objects `(p, charge, tags)` in input order.
    #[inline]
    pub fn input_elements(&self) -> impl ExactSizeIterator<Item = CombinatoricObject> + '_ {
        self.input_states.iter().map(|&sid| {
            let st = self.store.get(sid);
            CombinatoricObject {
                p: st.p,
                charge: st.charge,
                tags: st.tags,
            }
        })
    }

    /// Four-vector of input object `idx`, or `None` if out of range.
    #[inline]
    pub fn input_four_vector(&self, idx: usize) -> Option<FourVector> {
        self.input_states
            .get(idx)
            .map(|&sid| self.store.four_vector(sid))
    }

    /// Charge of input object `idx`, or `None` if out of range.
    #[inline]
    pub fn input_charge(&self, idx: usize) -> Option<Charge> {
        self.input_states
            .get(idx)
            .map(|&sid| self.store.charge(sid))
    }

    /// Tag bitmask of input object `idx`, or `None` if out of range.
    #[inline]
    pub fn input_tags(&self, idx: usize) -> Option<u64> {
        self.input_states
            .get(idx)
            .map(|&sid| self.store.get(sid).tags)
    }

    /// Multiplicity constraints per output partition.
    pub fn child_constraints(&self) -> Vec<ElementConstraint> {
        self.j
            .min_for_child
            .iter()
            .zip(&self.j.excl_for_child)
            .map(|(&min_elements, &exclusive)| ElementConstraint {
                min_elements,
                exclusive,
            })
            .collect()
    }

    /// Optional electric charge constraint on output partition `slot`.
    #[inline]
    pub fn child_charge_constraint(&self, slot: usize) -> Option<Charge> {
        self.j.charge_for_child.get(slot).copied().flatten()
    }

    /// Optional electric charge constraint on object slot `slot`.
    #[inline]
    pub fn object_charge_constraint(&self, slot: usize) -> Option<Charge> {
        self.j.charge_for_object.get(slot).copied().flatten()
    }

    /// Required tag bitmask for output partition `slot`, or `None` if out of range.
    #[inline]
    pub fn child_required_tags(&self, slot: usize) -> Option<u64> {
        self.j.required_tags_for_child.get(slot).copied()
    }

    /// Forbidden tag bitmask for output partition `slot`, or `None` if out of range.
    #[inline]
    pub fn child_forbidden_tags(&self, slot: usize) -> Option<u64> {
        self.j.forbidden_tags_for_child.get(slot).copied()
    }

    /// Whether transverse mode is enabled.
    #[inline]
    pub fn is_transverse(&self) -> bool {
        self.j.is_transverse()
    }

    /// Unit transverse projection axis.
    #[inline]
    pub fn transverse_axis(&self) -> Vec3 {
        self.j.transverse_axis()
    }

    /// Applies `assignments` (one partition index in `0..n_partitions()` per input
    /// object), validates child multiplicity/charge/tag constraints, runs all
    /// nested dependency jigsaws, and validates object charge constraints.
    ///
    /// Returns `Ok(true)` if the assignment is viable (in which case
    /// [`Self::rule_context`], [`Self::object`], [`Self::partition`], etc. reflect
    /// the fully solved nested states), `Ok(false)` if constraints or a nested
    /// jigsaw reject this trial, or `Err(e)` for structural/configuration errors.
    pub fn try_assignment(&mut self, assignments: &[usize]) -> Result<bool, RjrError> {
        let n_comb = self.j.n_children();
        if assignments.len() != self.input_states.len() {
            return Err(RjrError::InvalidInput {
                message: format!(
                    "jigsaw '{}' custom assignment length {} != input count {}",
                    self.j.name,
                    assignments.len(),
                    self.input_states.len()
                ),
            });
        }
        for (idx, &part) in assignments.iter().enumerate() {
            if part >= n_comb {
                return Err(RjrError::InvalidInput {
                    message: format!(
                        "jigsaw '{}' custom assignment[{idx}] = {part} >= n_partitions ({n_comb})",
                        self.j.name
                    ),
                });
            }
        }
        apply_assignments(self.j, self.input_states, assignments, self.store);
        if !validate_child_constraints(self.j, self.store) {
            return Ok(false);
        }
        for &nested in &self.j.execute_jigsaws {
            match execute_jigsaw(
                nested,
                self.frames,
                self.jigsaws,
                self.store,
                self.overrides,
                None,
                false,
                self.max_trials,
                self.scratch,
                self.depth + 1,
                None,
            ) {
                Ok(()) => {}
                Err(e @ (RjrError::InvalidInput { .. } | RjrError::InvalidOverride { .. })) => {
                    self.last_nested_error = Some(e);
                    return Ok(false);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(validate_object_constraints(self.j, self.store))
    }

    /// Returns a read-only [`CombinatoricRuleContext`] reflecting the most recent
    /// [`Self::try_assignment`] call.
    #[inline]
    pub fn rule_context(&self) -> CombinatoricRuleContext<'_> {
        CombinatoricRuleContext {
            j: self.j,
            store: self.store,
        }
    }

    /// Summed four-vector of object slot `slot` from the latest trial.
    #[inline]
    pub fn object(&self, slot: usize) -> Option<FourVector> {
        self.rule_context().object(slot)
    }

    /// Summed four-vector of output partition `slot` from the latest trial.
    #[inline]
    pub fn partition(&self, slot: usize) -> Option<FourVector> {
        self.rule_context().partition(slot)
    }

    /// Number of elements assigned to partition `slot` in the latest trial.
    #[inline]
    pub fn partition_count(&self, slot: usize) -> Option<usize> {
        self.rule_context().partition_count(slot)
    }

    /// Total electric charge of object slot `slot` in the latest trial.
    #[inline]
    pub fn object_charge(&self, slot: usize) -> Option<Charge> {
        self.rule_context().object_charge(slot)
    }

    /// Total electric charge of output partition `slot` in the latest trial.
    #[inline]
    pub fn partition_charge(&self, slot: usize) -> Option<Charge> {
        self.rule_context().partition_charge(slot)
    }
}

/// Execution branch recorded when tracing an invisible jigsaw evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum InvisibleSplitBranch {
    /// `SetMassInvJigsaw` mass assignment.
    SetMass,
    /// `SetRapidityInvJigsaw` rapidity boost.
    SetRapidity,
    /// `MinMassesSqInvJigsaw` Branch A: `|BoostCM| >= 1` (or non-finite) or an empty visible slot.
    MinMassesSqDegenerateCmOrEmpty,
    /// `MinMassesSqInvJigsaw` Branch B: `|BoostINV| >= 1` or `|BoostVIS| >= 1` (or non-finite).
    MinMassesSqDegenerateInvOrVis,
    /// `MinMassesSqInvJigsaw` Branch C (`N = 2`): closed-form two-body split.
    MinMassesSqTwoBody,
    /// `MinMassesSqInvJigsaw` Branch C (`N > 2`): optimal rotation + Newton-Raphson scale.
    MinMassesSqMultiBody,
    /// `ContraBoostInvJigsaw` closed-form split.
    ContraBoost,
    /// `CombinedCBInvJigsaw` multi-pair split.
    CombinedContraBoost,
    /// `MinMassDiffInvJigsaw` degenerate CM boost or empty visible slot.
    MinMassDiffDegenerateCmOrEmpty,
    /// `MinMassDiffInvJigsaw` degenerate invisible or visible boost.
    MinMassDiffDegenerateInvOrVis,
    /// `MinMassDiffInvJigsaw` (`N = 2`): exact analytic mass-equalizing split.
    MinMassDiffTwoBody,
    /// `MinMassDiffInvJigsaw` (`N > 2`): SO(3) rotation optimization + Newton-Raphson scale.
    MinMassDiffMultiBody,
    /// `MaxProbBreitWignerInvJigsaw` degenerate CM boost or empty visible slot.
    MaxProbBreitWignerDegenerateCmOrEmpty,
    /// `MaxProbBreitWignerInvJigsaw` degenerate invisible or visible boost.
    MaxProbBreitWignerDegenerateInvOrVis,
    /// `MaxProbBreitWignerInvJigsaw` (`N = 2`): 1D global rotation optimization.
    MaxProbBreitWignerTwoBody,
    /// `MaxProbBreitWignerInvJigsaw` (`N > 2`): SO(3) rotation optimization + Newton-Raphson scale.
    MaxProbBreitWignerMultiBody,
    /// User-defined [`InvisibleRule`].
    Custom,
}

/// Override forcing a specific combinatoric jigsaw to use a given base-`k`
/// assignment code instead of searching for the minimum metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JigsawOverride {
    /// Target combinatoric jigsaw identifier.
    pub jigsaw: JigsawId,
    /// Base-`n_comb` LSB-first assignment code (`0 .. n_comb^n_input`).
    pub code: usize,
}

impl JigsawOverride {
    /// Constructs a new [`JigsawOverride`].
    #[inline]
    pub const fn new(jigsaw: JigsawId, code: usize) -> Self {
        Self { jigsaw, code }
    }
}

/// Trace record of a single valid combinatoric candidate evaluated during search.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct CombinatoricCandidateTrace {
    /// Base-`n_comb` LSB-first assignment code.
    pub code: usize,
    /// Assigned partition index (`0..n_comb`) for each input element in order.
    pub assignments: Vec<usize>,
    /// Evaluated objective metric value.
    pub metric: f64,
    /// Whether this candidate was selected (either as winner or by override).
    pub is_winner: bool,
    /// `metric - winner_metric`.
    pub delta_from_winner: f64,
}

/// Trace record of a combinatoric jigsaw execution.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct CombinatoricJigsawTrace {
    /// Jigsaw identifier.
    pub jigsaw: JigsawId,
    /// Jigsaw name.
    pub name: String,
    /// Original group-element indices of the objects partitioned in this call.
    pub input_element_indices: Vec<usize>,
    /// Number of output partitions (`n_comb`).
    pub n_partitions: usize,
    /// All valid candidates evaluated (or the single overridden/custom candidate).
    pub candidates: Vec<CombinatoricCandidateTrace>,
    /// Winning (or overridden) assignment code.
    pub winner_code: usize,
    /// Winning (or overridden) assignment vector (`0..n_comb` per input element).
    pub winner_assignments: Vec<usize>,
    /// Winning metric value.
    pub winner_metric: f64,
    /// `true` if forced by a [`JigsawOverride`].
    pub overridden: bool,
    /// `true` if `MinMassesComb` used its `O(N^3)` hemisphere algorithm.
    pub used_n3_hemisphere: bool,
    /// Outer combinatoric trial code that invoked this nested jigsaw, or `None`
    /// for top-level jigsaw executions.
    #[cfg_attr(feature = "serde", serde(default))]
    pub outer_trial_code: Option<usize>,
}

/// Trace record of an invisible jigsaw execution.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct InvisibleJigsawTrace {
    /// Jigsaw identifier.
    pub jigsaw: JigsawId,
    /// Jigsaw name.
    pub name: String,
    /// Execution branch taken.
    pub branch: InvisibleSplitBranch,
    /// Input parent invisible state four-vector.
    pub parent_p: FourVector,
    /// Minimum mass computed (if applicable).
    pub minimum_mass: Option<f64>,
    /// Output four-vectors stored in child invisible states.
    pub child_outputs: Vec<FourVector>,
    /// Outer combinatoric trial code that invoked this nested jigsaw, or `None`
    /// for top-level jigsaw executions.
    #[cfg_attr(feature = "serde", serde(default))]
    pub outer_trial_code: Option<usize>,
}

/// Internal configuration and initialized wiring for a single jigsaw in a [`LabTree`](crate::engine::frame::LabTree).
#[derive(Debug, Clone)]
pub(crate) struct Jigsaw {
    pub id: JigsawId,
    pub name: String,
    pub title: String,
    pub group: GroupId,
    pub kind: JigsawKind,
    pub child_frames: Vec<Vec<FrameId>>,
    pub dep_frames: Vec<Vec<FrameId>>,
    pub parent_state: Option<StateId>,
    pub child_states: Vec<StateId>,
    pub dep_states: Vec<Vec<StateId>>,
    pub dependency_jigsaws: Vec<JigsawId>,
    pub execute_jigsaws: Vec<JigsawId>,
    pub min_for_child: Vec<usize>,
    pub excl_for_child: Vec<bool>,
    pub min_input_total: usize,
    pub excl_input_total: bool,
    pub charge_for_child: Vec<Option<Charge>>,
    pub charge_for_object: Vec<Option<Charge>>,
    pub required_tags_for_child: Vec<u64>,
    pub forbidden_tags_for_child: Vec<u64>,
    pub search_mode: CombinatoricSearchMode,
}

impl Jigsaw {
    /// Creates a new jigsaw with empty frame slots sized according to `kind`.
    pub fn new(id: JigsawId, name: impl Into<String>, group: GroupId, kind: JigsawKind) -> Self {
        let name = name.into();
        let title = name.clone();
        let n_child = kind_n_children(&kind);
        let n_deps = kind_n_dep_slots(&kind);
        Self {
            id,
            name,
            title,
            group,
            kind,
            child_frames: vec![Vec::new(); n_child],
            dep_frames: vec![Vec::new(); n_deps],
            parent_state: None,
            child_states: Vec::new(),
            dep_states: vec![Vec::new(); n_deps],
            dependency_jigsaws: Vec::new(),
            execute_jigsaws: Vec::new(),
            min_for_child: Vec::new(),
            excl_for_child: Vec::new(),
            min_input_total: 0,
            excl_input_total: true,
            charge_for_child: vec![None; n_child],
            charge_for_object: vec![None; n_deps],
            required_tags_for_child: vec![0; n_child],
            forbidden_tags_for_child: vec![0; n_child],
            search_mode: CombinatoricSearchMode::Exhaustive,
        }
    }

    #[inline]
    pub fn is_invisible(&self) -> bool {
        kind_is_invisible(&self.kind)
    }

    #[inline]
    pub fn is_combinatoric(&self) -> bool {
        !self.is_invisible()
    }

    #[inline]
    pub fn n_children(&self) -> usize {
        self.child_frames.len()
    }

    #[inline]
    pub fn n_dep_slots(&self) -> usize {
        self.dep_frames.len()
    }

    #[inline]
    pub fn n_vis_slots(&self) -> usize {
        if self.is_invisible() {
            self.dep_frames.len() / 2
        } else {
            self.dep_frames.len()
        }
    }

    #[inline]
    pub fn has_inv_mass_dependency(&self) -> bool {
        match &self.kind {
            JigsawKind::CustomInv { rule, .. } => rule.0.uses_mass_frames(),
            kind => matches!(
                kind,
                JigsawKind::SetRapidityInv { .. }
                    | JigsawKind::MinMassesSqInv { .. }
                    | JigsawKind::ContraBoostInv
                    | JigsawKind::CombinedCBInv { .. }
                    | JigsawKind::MinMassDiffInv { .. }
                    | JigsawKind::MaxProbBreitWignerInv { .. }
            ),
        }
    }

    #[inline]
    pub fn depends_on_child_minimum_masses(&self) -> bool {
        match &self.kind {
            JigsawKind::SetMassInv => true,
            JigsawKind::CustomInv { rule, .. } => rule.0.depends_on_child_minimum_masses(),
            _ => false,
        }
    }

    pub fn add_child_frame(&mut self, frame: FrameId, slot: usize) {
        if slot < self.child_frames.len() && !self.child_frames[slot].contains(&frame) {
            self.child_frames[slot].push(frame);
        }
    }

    pub fn add_dep_frame(&mut self, frame: FrameId, slot: usize) {
        if slot < self.dep_frames.len() && !self.dep_frames[slot].contains(&frame) {
            self.dep_frames[slot].push(frame);
        }
    }

    pub fn remove_frames(&mut self, frames: &[FrameId]) {
        for slot in &mut self.child_frames {
            slot.retain(|f| !frames.contains(f));
        }
        for slot in &mut self.dep_frames {
            slot.retain(|f| !frames.contains(f));
        }
    }

    pub fn parent_frames(&self) -> Vec<FrameId> {
        let mut out = Vec::new();
        for slot in &self.child_frames {
            for &f in slot {
                if !out.contains(&f) {
                    out.push(f);
                }
            }
        }
        out
    }

    pub fn is_sound_body(&self) -> bool {
        let n_child = self.child_frames.len();
        if n_child == 0 {
            return false;
        }
        for i in 0..n_child {
            if self.child_frames[i].is_empty() {
                return false;
            }
            for j in (i + 1)..n_child {
                if self.child_frames[i]
                    .iter()
                    .any(|f| self.child_frames[j].contains(f))
                {
                    return false;
                }
            }
        }
        if self.is_invisible() {
            let n_vis = self.n_vis_slots();
            for slot in self.dep_frames.iter().take(n_vis) {
                if slot.is_empty() {
                    return false;
                }
            }
        } else {
            for slot in &self.dep_frames {
                if slot.is_empty() {
                    return false;
                }
            }
        }
        true
    }

    pub fn can_resolve(&self, target_frames: &[FrameId]) -> bool {
        if !self.is_sound_body() {
            return false;
        }
        frame_set_equal(&self.parent_frames(), target_frames)
    }

    #[inline]
    pub fn is_transverse(&self) -> bool {
        match self.kind {
            JigsawKind::MinMassesSqComb { transverse, .. }
            | JigsawKind::MinMassesComb { transverse, .. }
            | JigsawKind::MinMassChi2Comb { transverse, .. }
            | JigsawKind::MinMassDiffComb { transverse, .. }
            | JigsawKind::MaxProbBreitWignerComb { transverse, .. }
            | JigsawKind::CustomComb { transverse, .. } => transverse,
            _ => false,
        }
    }

    #[inline]
    pub fn transverse_axis(&self) -> Vec3 {
        match self.kind {
            JigsawKind::MinMassesSqComb {
                transverse_axis, ..
            }
            | JigsawKind::MinMassesComb {
                transverse_axis, ..
            }
            | JigsawKind::MinMassChi2Comb {
                transverse_axis, ..
            }
            | JigsawKind::MinMassDiffComb {
                transverse_axis, ..
            }
            | JigsawKind::MaxProbBreitWignerComb {
                transverse_axis, ..
            }
            | JigsawKind::CustomComb {
                transverse_axis, ..
            } => transverse_axis,
            _ => Vec3::Z_AXIS,
        }
    }
}

pub(crate) fn kind_is_invisible(kind: &JigsawKind) -> bool {
    matches!(
        kind,
        JigsawKind::SetMassInv
            | JigsawKind::SetRapidityInv { .. }
            | JigsawKind::MinMassesSqInv { .. }
            | JigsawKind::ContraBoostInv
            | JigsawKind::CombinedCBInv { .. }
            | JigsawKind::MinMassDiffInv { .. }
            | JigsawKind::MaxProbBreitWignerInv { .. }
            | JigsawKind::CustomInv { .. }
    )
}

pub(crate) fn kind_n_children(kind: &JigsawKind) -> usize {
    match kind {
        JigsawKind::SetMassInv | JigsawKind::SetRapidityInv { .. } => 1,
        JigsawKind::MinMassesSqInv { n_pairs } | JigsawKind::MinMassDiffInv { n_pairs } => *n_pairs,
        JigsawKind::MaxProbBreitWignerInv { pole_masses, .. } => pole_masses.len(),
        JigsawKind::ContraBoostInv | JigsawKind::MinMassesComb { .. } => 2,
        JigsawKind::CombinedCBInv { n_cb } => 2 * n_cb,
        JigsawKind::MinMassesSqComb { n_comb, .. }
        | JigsawKind::MinMassChi2Comb { n_comb, .. }
        | JigsawKind::MinMassDiffComb { n_comb, .. }
        | JigsawKind::MaxProbBreitWignerComb { n_comb, .. } => *n_comb,
        JigsawKind::CustomInv { rule, .. } => rule.0.n_invisible(),
        JigsawKind::CustomComb { rule, .. } => rule.0.n_partitions(),
    }
}

pub(crate) fn kind_n_dep_slots(kind: &JigsawKind) -> usize {
    match kind {
        JigsawKind::SetMassInv => 0,
        JigsawKind::SetRapidityInv { .. } => 2,
        JigsawKind::MinMassesSqInv { n_pairs } | JigsawKind::MinMassDiffInv { n_pairs } => {
            2 * n_pairs
        }
        JigsawKind::MaxProbBreitWignerInv { pole_masses, .. } => 2 * pole_masses.len(),
        JigsawKind::ContraBoostInv => 4,
        JigsawKind::CombinedCBInv { n_cb } => 4 * n_cb,
        JigsawKind::MinMassesSqComb { n_mass, .. }
        | JigsawKind::MinMassChi2Comb { n_mass, .. }
        | JigsawKind::MinMassDiffComb { n_mass, .. }
        | JigsawKind::MaxProbBreitWignerComb { n_mass, .. } => *n_mass,
        JigsawKind::MinMassesComb { .. } => 2,
        JigsawKind::CustomInv { rule, .. } => 2 * rule.0.n_visible(),
        JigsawKind::CustomComb { rule, .. } => rule.0.n_objects(),
    }
}

/// Validates internal parameters of a [`JigsawKind`] (slot bounds, positive sigmas/widths,
/// finite non-zero axes).
pub(crate) fn validate_jigsaw_kind(kind: &JigsawKind) -> Result<(), RjrError> {
    match kind {
        JigsawKind::SetMassInv | JigsawKind::ContraBoostInv => Ok(()),
        JigsawKind::SetRapidityInv { axis } => {
            let mag = axis.mag();
            if !(mag.is_finite() && mag > 0.0) {
                return Err(RjrError::InvalidConfiguration {
                    message: "rapidity axis must be finite and non-zero".to_owned(),
                });
            }
            Ok(())
        }
        JigsawKind::MinMassesSqInv { n_pairs } | JigsawKind::MinMassDiffInv { n_pairs } => {
            if !(2..=MAX_JIGSAW_SLOTS).contains(n_pairs) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("n_pairs must be in 2..={MAX_JIGSAW_SLOTS}, got {n_pairs}"),
                });
            }
            Ok(())
        }
        JigsawKind::CombinedCBInv { n_cb } => {
            let max_cb = MAX_JIGSAW_SLOTS / 2;
            if !(1..=max_cb).contains(n_cb) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("CombinedCBInv n_cb must be in 1..={max_cb}, got {n_cb}"),
                });
            }
            Ok(())
        }
        JigsawKind::MaxProbBreitWignerInv {
            pole_masses,
            widths,
        } => {
            let n = pole_masses.len();
            if !(2..=MAX_JIGSAW_SLOTS).contains(&n) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "MaxProbBreitWignerInv requires 2..={MAX_JIGSAW_SLOTS} slots, got {n}"
                    ),
                });
            }
            if widths.len() != n {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "MaxProbBreitWignerInv pole_masses len ({n}) != widths len ({})",
                        widths.len()
                    ),
                });
            }
            for (i, (&m, &w)) in pole_masses.iter().zip(widths).enumerate() {
                if !m.is_finite() || m < 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "MaxProbBreitWignerInv pole_masses[{i}] must be finite and >= 0, got {m}"
                        ),
                    });
                }
                if !w.is_finite() || w <= 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "MaxProbBreitWignerInv widths[{i}] must be finite and > 0, got {w}"
                        ),
                    });
                }
            }
            Ok(())
        }
        JigsawKind::MinMassesSqComb {
            n_comb,
            n_mass,
            transverse,
            transverse_axis,
        } => {
            validate_comb_slots(*n_comb, *n_mass, 1, "MinMassesSqComb")?;
            validate_transverse_axis(*transverse, *transverse_axis)
        }
        JigsawKind::MinMassesComb {
            transverse,
            transverse_axis,
        } => validate_transverse_axis(*transverse, *transverse_axis),
        JigsawKind::MinMassChi2Comb {
            n_comb,
            n_mass,
            pole_masses,
            sigmas,
            transverse,
            transverse_axis,
        } => {
            validate_comb_slots(*n_comb, *n_mass, 1, "MinMassChi2Comb")?;
            if pole_masses.len() != *n_mass || sigmas.len() != *n_mass {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "MinMassChi2Comb pole_masses ({}) and sigmas ({}) must match n_mass ({n_mass})",
                        pole_masses.len(),
                        sigmas.len()
                    ),
                });
            }
            for (i, (&m, &s)) in pole_masses.iter().zip(sigmas).enumerate() {
                if !m.is_finite() || m < 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "MinMassChi2Comb pole_masses[{i}] must be finite and >= 0, got {m}"
                        ),
                    });
                }
                if !s.is_finite() || s <= 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "MinMassChi2Comb sigmas[{i}] must be finite and > 0, got {s}"
                        ),
                    });
                }
            }
            validate_transverse_axis(*transverse, *transverse_axis)
        }
        JigsawKind::MinMassDiffComb {
            n_comb,
            n_mass,
            transverse,
            transverse_axis,
        } => {
            validate_comb_slots(*n_comb, *n_mass, 2, "MinMassDiffComb")?;
            validate_transverse_axis(*transverse, *transverse_axis)
        }
        JigsawKind::MaxProbBreitWignerComb {
            n_comb,
            n_mass,
            pole_masses,
            widths,
            transverse,
            transverse_axis,
        } => {
            validate_comb_slots(*n_comb, *n_mass, 1, "MaxProbBreitWignerComb")?;
            if pole_masses.len() != *n_mass || widths.len() != *n_mass {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "MaxProbBreitWignerComb pole_masses ({}) and widths ({}) must match n_mass ({n_mass})",
                        pole_masses.len(),
                        widths.len()
                    ),
                });
            }
            for (i, (&m, &w)) in pole_masses.iter().zip(widths).enumerate() {
                if !m.is_finite() || m < 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "MaxProbBreitWignerComb pole_masses[{i}] must be finite and >= 0, got {m}"
                        ),
                    });
                }
                if !w.is_finite() || w <= 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "MaxProbBreitWignerComb widths[{i}] must be finite and > 0, got {w}"
                        ),
                    });
                }
            }
            validate_transverse_axis(*transverse, *transverse_axis)
        }
        JigsawKind::CustomInv { rule, .. } => {
            let n_inv = rule.0.n_invisible();
            let n_vis = rule.0.n_visible();
            if n_inv == 0 || n_inv > MAX_JIGSAW_SLOTS || n_vis > MAX_JIGSAW_SLOTS {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "custom invisible rule slots (n_invisible={n_inv}, n_visible={n_vis}) out of range (1..={MAX_JIGSAW_SLOTS}, 0..={MAX_JIGSAW_SLOTS})"
                    ),
                });
            }
            Ok(())
        }
        JigsawKind::CustomComb {
            rule,
            transverse,
            transverse_axis,
            ..
        } => {
            validate_comb_slots(rule.0.n_partitions(), rule.0.n_objects(), 1, "CustomComb")?;
            validate_transverse_axis(*transverse, *transverse_axis)
        }
    }
}

fn validate_comb_slots(
    n_comb: usize,
    n_mass: usize,
    min_mass: usize,
    label: &str,
) -> Result<(), RjrError> {
    if !(2..=MAX_JIGSAW_SLOTS).contains(&n_comb) {
        return Err(RjrError::InvalidConfiguration {
            message: format!("{label} requires n_comb in 2..={MAX_JIGSAW_SLOTS}, got {n_comb}"),
        });
    }
    if !(min_mass..=MAX_JIGSAW_SLOTS).contains(&n_mass) {
        return Err(RjrError::InvalidConfiguration {
            message: format!(
                "{label} requires n_mass in {min_mass}..={MAX_JIGSAW_SLOTS}, got {n_mass}"
            ),
        });
    }
    Ok(())
}

fn validate_transverse_axis(transverse: bool, axis: Vec3) -> Result<(), RjrError> {
    if transverse {
        let mag = axis.mag();
        if !(mag.is_finite() && mag > 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: "transverse projection axis must be finite and non-zero".to_owned(),
            });
        }
    }
    Ok(())
}
