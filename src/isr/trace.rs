//! Five-phase "inside-the-box" introspection and candidate-override API for the
//! `JetsLeps_ISR` ISR-recoil RJR solver.
//!
//! Every intermediate state from raw lab four-vectors through the full combinatoric
//! search landscape, invisible mass/rapidity/split jigsaw evaluation, hierarchical
//! rest-frame tree (including dynamic `SelfAssemblingRecoFrame` subtrees), and final
//! observable construction is captured in a versioned, serde-serializable [`EventTrace`].
//!
//! Passing a [`CandidateOverride`] via [`solve_with_override`] forces Phases 2–4 to
//! execute on any valid `(isr_mask, lep_mask, sjet_mask)` while preserving the full
//! ranked Phase 1 search space for side-by-side "what-if" comparison.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::RjrError;
use crate::lorentz::{gamma_from_beta, FourVector, Vec3};

use super::jets_leps_isr::{
    compute_t0_observables_into, evaluate_outer_candidate, fill_subset_sums, frame_idx,
    minimum_mass, outer_transverse_metric, prepare_t0_search, reconstruct_t0_tree_in_place,
    search_t0, set_mass_inv, set_rapidity_inv, split_invisible, validate_t0_input, EventInput,
    EventInputRef, InvisibleSplitDetail, JetsLepsIsrOutput, JetsLepsIsrWorkspace, NoTrace,
    ObjectSide, OuterEval, SearchVisitor, SolvedT0Tree, SplitBranch, DEFAULT_MAX_TRIALS,
    MIN_FRAME_ENERGY, T0_NAMES, T0_PARENT,
};

/// Schema identifier embedded in every serialized [`EventTrace`].
pub const TRACE_SCHEMA_VERSION: &str = "hep-rjr.trace.v1";

/// Controls how much search-space detail is recorded during [`solve_traced`] or
/// [`solve_with_override`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct TraceOptions {
    /// When `true`, record every inner `(lep_mask, sjet_mask)` trial inside each
    /// outer `isr_mask` candidate. Defaults to `false` to keep trace payloads compact.
    pub include_inner_trials: bool,
    /// Optional cap on the number of top-ranked outer ISR/S candidates retained in
    /// [`Phase1SearchSpace::candidates`]. When `Some(k)`, a bounded top-`k` heap retains
    /// only the best `k` candidates by `(outer_metric, isr_mask)` during the search
    /// (plus the overridden candidate if outside the top `k`).
    pub max_outer_candidates: Option<usize>,
    /// Optional override for the maximum total combinatoric inner trials
    /// `(3^Njet - 2^Njet) * 2^Nlep`. Defaults to `None` ([`DEFAULT_MAX_TRIALS`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub max_trials: Option<u128>,
}

impl TraceOptions {
    /// Creates default trace options (`include_inner_trials = false`,
    /// `max_outer_candidates = None`, `max_trials = None`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            include_inner_trials: false,
            max_outer_candidates: None,
            max_trials: None,
        }
    }

    /// Sets whether every inner `(lep_mask, sjet_mask)` trial is recorded per kept candidate.
    #[inline]
    #[must_use]
    pub const fn with_inner_trials(mut self, include: bool) -> Self {
        self.include_inner_trials = include;
        self
    }

    /// Sets the optional cap on top-ranked outer ISR/S candidates retained in memory.
    #[inline]
    #[must_use]
    pub const fn with_max_outer_candidates(mut self, max_outer_candidates: Option<usize>) -> Self {
        self.max_outer_candidates = max_outer_candidates;
        self
    }

    /// Sets the optional upper bound on total combinatoric inner trials allowed for tracing.
    #[inline]
    #[must_use]
    pub const fn with_max_trials(mut self, max_trials: Option<u128>) -> Self {
        self.max_trials = max_trials;
        self
    }
}

/// Explicit combinatoric assignment used by [`solve_with_override`] to force Phases 2–4
/// onto an arbitrary valid candidate partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CandidateOverride {
    /// Bitmask over input jets: bit `i == 0` assigns jet `i` to `ISR`, bit `i == 1` to `S`.
    /// Must satisfy `isr_mask < (1 << Njet) - 1` (at least one jet in `ISR`).
    pub isr_mask: u64,
    /// Bitmask over input leptons: bit `i == 0` assigns lepton `i` to raw side `a` (`La`),
    /// bit `i == 1` to raw side `b` (`Lb`). Must satisfy `lep_mask < (1 << Nlep)`.
    pub lep_mask: u64,
    /// Bitmask over the `S`-side jets (in ascending input jet index order): bit `k == 0`
    /// assigns the `k`-th `S`-jet to raw side `a` (`Ja`), bit `k == 1` to raw side `b` (`Jb`).
    /// Must satisfy `sjet_mask < (1 << isr_mask.count_ones())`.
    pub sjet_mask: u64,
}

/// Complete five-phase RJR trace for a single `JetsLeps_ISR` (`t = 0`) event.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventTrace {
    /// Schema version string (`"hep-rjr.trace.v1"`).
    pub schema: String,
    /// Phase 0: raw and RestFrames-normalized input physics objects and MET.
    pub phase0_inputs: Phase0Inputs,
    /// Phase 1: ranked combinatoric search space over ISR/S and hemisphere partitions.
    pub phase1_search: Phase1SearchSpace,
    /// Phase 2: invisible mass, rapidity, and two-body split jigsaw internals.
    pub phase2_invisible_split: Phase2InvisibleSplit,
    /// Phase 3: complete reconstructed rest-frame tree (static + dynamic self-assembled nodes).
    pub phase3_frame_tree: Phase3FrameTree,
    /// Phase 4: final observables and intermediate boost/perpendicular diagnostic vectors.
    pub phase4_observables: Phase4Observables,
}

impl EventTrace {
    /// Serializes this trace to a compact JSON string.
    ///
    /// # Errors
    /// Returns [`RjrError::Io`] if JSON serialization fails.
    #[cfg(feature = "serde")]
    pub fn to_json_string(&self) -> Result<String, RjrError> {
        serde_json::to_string(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize EventTrace to JSON: {e}"),
        })
    }

    /// Serializes this trace to a pretty-printed JSON string.
    ///
    /// # Errors
    /// Returns [`RjrError::Io`] if JSON serialization fails.
    #[cfg(feature = "serde")]
    pub fn to_json_pretty(&self) -> Result<String, RjrError> {
        serde_json::to_string_pretty(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize EventTrace to pretty JSON: {e}"),
        })
    }
}

/// A single jet or lepton recorded in Phase 0 with both Cartesian and cylindrical views.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InputObject {
    /// Zero-based index in the input jet or lepton collection.
    pub index: usize,
    /// Medium-WP b-tag flag (always `false` for leptons or when b-tag flags are omitted).
    pub is_btag: bool,
    /// Original lab-frame four-vector supplied by the caller.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub raw: FourVector,
    /// Normalized four-vector after `AddLabFrameFourVector` + `State::SetFourVector` clamping.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub normalized: FourVector,
    /// Lab transverse momentum of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub pt: f64,
    /// Lab pseudorapidity of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub eta: f64,
    /// Lab azimuth of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub phi: f64,
    /// Lab invariant mass of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m: f64,
}

/// Phase 0: raw and normalized physics inputs entering the RJR tree.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Phase0Inputs {
    /// Input jets in their original descending-$p_T$ insertion order.
    pub jets: Vec<InputObject>,
    /// Input leptons in their original descending-$p_T$ insertion order.
    pub leptons: Vec<InputObject>,
    /// Missing transverse momentum three-vector `(MET_x, MET_y, MET_z)`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub met: Vec3,
    /// Magnitude of transverse MET (`met.perp()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub met_pt: f64,
    /// Azimuth of MET (`met.phi()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub met_phi: f64,
}

/// One inner `(lep_mask, sjet_mask)` trial inside an outer `isr_mask` evaluation.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InnerTrial {
    /// Lepton hemisphere bitmask (`0` = raw `La`, `1` = raw `Lb`).
    pub lep_mask: u64,
    /// `S`-jet hemisphere bitmask (`0` = raw `Ja`, `1` = raw `Jb`).
    pub sjet_mask: u64,
    /// Inner objective $M^2(J_a + L_a) + M^2(J_b + L_b)$.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub metric: f64,
    /// Excess over the best inner metric within this `isr_mask` (`metric - best_inner_metric`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub delta_from_best: f64,
    /// `true` if this trial won the inner minimization for this `isr_mask`.
    pub is_inner_winner: bool,
    /// Visible invariant mass of raw hemisphere `a` (`(Ja + La).m()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_va: f64,
    /// Visible invariant mass of raw hemisphere `b` (`(Jb + Lb).m()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_vb: f64,
}

/// Jigsaw-level lab four-vectors and masses for an outer ISR/S candidate configuration.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CandidateSystems {
    /// Total `CM` four-vector (`isr + s`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub cm: FourVector,
    /// `ISR` jet system four-vector.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub isr: FourVector,
    /// Sparticle pair system `S` four-vector (`va + vb + i`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub s: FourVector,
    /// Combined invisible system `I` four-vector after `InvM` and `InvEta`.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub i: FourVector,
    /// Raw hemisphere `a` visible system (`ja + la`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub va: FourVector,
    /// Raw hemisphere `b` visible system (`jb + lb`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub vb: FourVector,
    /// Raw hemisphere `a` jet sum (`Ja`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub ja: FourVector,
    /// Raw hemisphere `b` jet sum (`Jb`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub jb: FourVector,
    /// Raw hemisphere `a` lepton sum (`La`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub la: FourVector,
    /// Raw hemisphere `b` lepton sum (`Lb`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub lb: FourVector,
    /// Raw hemisphere `a` invisible child (`X1a`) from `InvSplit`.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x1a: FourVector,
    /// Raw hemisphere `b` invisible child (`X1b`) from `InvSplit`.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x1b: FourVector,
    /// Raw hemisphere `a` parent (`X2a = va + x1a`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x2a: FourVector,
    /// Raw hemisphere `b` parent (`X2b = vb + x1b`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x2b: FourVector,
    /// Invariant mass of `cm`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_cm: f64,
    /// Invariant mass of `isr`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_isr: f64,
    /// Invariant mass of `s`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_s: f64,
    /// Invariant mass of `i` (`m_i`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_i: f64,
    /// Invariant mass of `va`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_va: f64,
    /// Invariant mass of `vb`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_vb: f64,
    /// Invariant mass of `x2a`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_x2a: f64,
    /// Invariant mass of `x2b`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_x2b: f64,
    /// Which `MinMassesSqInvJigsaw` branch fired for this candidate.
    pub split_branch: SplitBranch,
}

/// One outer `CombSplit_ISR` candidate evaluated during Phase 1.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OuterCandidate {
    /// Outer ISR/S jet bitmask (`0` = `ISR`, `1` = `S`).
    pub isr_mask: u64,
    /// Inner lepton bitmask evaluated for this `isr_mask` (the winning inner partition, or the
    /// forced inner partition when this candidate was selected via [`CandidateOverride`]).
    pub best_lep_mask: u64,
    /// Inner `S`-jet bitmask evaluated for this `isr_mask` (the winning inner partition, or the
    /// forced inner partition when this candidate was selected via [`CandidateOverride`]).
    pub best_sjet_mask: u64,
    /// Outer transverse objective $M_T^2(\mathrm{ISR}) + M_T^2(S)$ evaluated on the collapsed 3-state `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub outer_metric: f64,
    /// Inner objective $M^2(V_a) + M^2(V_b)$ for the recorded `(best_lep_mask, best_sjet_mask)`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub inner_metric: f64,
    /// Excess over the global winning `outer_metric` (`outer_metric - winner_outer_metric`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub delta_outer_from_winner: f64,
    /// Minimum invisible system mass `M_I` produced by `InvM` for this candidate.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_i: f64,
    /// Zero-based global rank when all outer candidates are sorted by `(outer_metric, isr_mask)`
    /// ascending (`0` = natural winner).
    pub rank: usize,
    /// `true` if this candidate won the deterministic RJR combinatoric search.
    pub is_winner: bool,
    /// `true` if this non-winning candidate's `outer_metric` equals the winning `outer_metric`
    /// exactly (`!is_winner && outer_metric == winner_outer_metric`).
    pub tied_with_winner: bool,
    /// Per-jet raw assignment (`Isr`, `SideA`, or `SideB`) aligned with `Phase0Inputs::jets`.
    pub jet_side: Vec<ObjectSide>,
    /// Per-lepton raw assignment (`SideA` or `SideB`) aligned with `Phase0Inputs::leptons`.
    pub lep_side: Vec<ObjectSide>,
    /// Jigsaw-level lab four-vectors and invariant masses for this candidate.
    pub systems: CandidateSystems,
    /// Optional complete list of inner `(lep_mask, sjet_mask)` trials when
    /// [`TraceOptions::include_inner_trials`] is `true`.
    pub inner_trials: Option<Vec<InnerTrial>>,
}

/// Phase 1: full combinatoric search landscape of `CombSplit_ISR`, `CombSplit_L`, and `CombSplit_J`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Phase1SearchSpace {
    /// Total valid outer `ISR`/`S` partitions evaluated (`(1 << Njet) - 1`).
    pub total_isr_candidates: usize,
    /// Total inner `(lep_mask, sjet_mask)` combinations evaluated across all outer candidates.
    pub total_inner_trials: usize,
    /// Winning outer `isr_mask` selected by RJR.
    pub winner_isr_mask: u64,
    /// Winning inner `lep_mask` selected by RJR.
    pub winner_lep_mask: u64,
    /// Winning inner `sjet_mask` selected by RJR.
    pub winner_sjet_mask: u64,
    /// Minimum outer transverse objective achieved by the RJR winner.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub winner_outer_metric: f64,
    /// Outer `isr_mask` actually used for Phases 2–4 (differs from winner when overridden).
    pub selected_isr_mask: u64,
    /// Inner `lep_mask` actually used for Phases 2–4.
    pub selected_lep_mask: u64,
    /// Inner `sjet_mask` actually used for Phases 2–4.
    pub selected_sjet_mask: u64,
    /// `true` when produced via [`solve_with_override`].
    pub is_overridden: bool,
    /// Outer candidates sorted by `(outer_metric, isr_mask)` ascending (possibly truncated by
    /// [`TraceOptions::max_outer_candidates`], with any out-of-cap overridden candidate appended).
    pub candidates: Vec<OuterCandidate>,
}

impl Phase1SearchSpace {
    /// Looks up a recorded outer candidate by its zero-based global [`OuterCandidate::rank`].
    ///
    /// Prefer this over direct slice indexing into [`Self::candidates`], because when
    /// [`TraceOptions::max_outer_candidates`] truncates the list and appends an out-of-cap
    /// overridden candidate, a candidate's slice position can differ from its global `rank`.
    #[must_use]
    pub fn candidate_by_rank(&self, rank: usize) -> Option<&OuterCandidate> {
        self.candidates.iter().find(|c| c.rank == rank)
    }
}

/// Phase 2: detailed internals of `InvM`, `InvEta`, and `InvSplit` (`MinMassesSqInvJigsaw`)
/// for the selected configuration.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Phase2InvisibleSplit {
    /// Which kinematic branch (`BranchA`, `BranchB`, or `BranchC`) fired in `MinMassesSqInvJigsaw`.
    pub split_branch: SplitBranch,
    /// Minimum invisible system mass $M_I = |p_{V_a}(V)| + |p_{V_b}(V)|$ set by `InvM`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_i: f64,
    /// Longitudinal rapidity $y_V$ of the visible `S` system (`jets_S + leps_total`) matched by `InvEta`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub y_v: f64,
    /// Velocity vector $\vec{\beta}_{S}$ of the sparticle system $S = V + I$ in the lab frame.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub beta_cm: Vec3,
    /// Velocity vector $\vec{\beta}_{I|S}$ of the invisible system inside $S$ (zero on `BranchA`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub beta_inv: Vec3,
    /// Velocity vector $\vec{\beta}_{V|S}$ of the visible system inside $S$ (zero on `BranchA`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub beta_vis: Vec3,
    /// Unit split direction $\hat{u} = \mathrm{unit}(\vec{p}_{V_a}(I) - \vec{p}_{V_b}(I))$ inside $I$
    /// (zero on degenerate branches `BranchA`/`BranchB`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub split_axis_u: Vec3,
    /// Back-to-back invisible child momentum magnitude $p_I^* = \mathrm{get\_p}(M_I, 0, 0)$
    /// (zero on degenerate branches `BranchA`/`BranchB`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub p_inv_star: f64,
    /// Total invisible four-vector $I$ in the lab frame after `InvM` and `InvEta`.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub i_lab: FourVector,
    /// Raw hemisphere `a` invisible four-vector `X1a` in the lab frame.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x1a_lab: FourVector,
    /// Raw hemisphere `b` invisible four-vector `X1b` in the lab frame.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x1b_lab: FourVector,
}

/// Kind of node in the reconstructed [`Phase3FrameTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FrameNodeKind {
    /// Root laboratory frame (`LAB`).
    Lab,
    /// Static decay frame (`CM`, `S`, `X2a`, `X2b`).
    Decay,
    /// Static self-assembling frame (`sJa`, `sLa`, `sJb`, `sLb`).
    SelfAssembling,
    /// Static visible combinatoric leaf frame (`ISR`, `Ja`, `La`, `Jb`, `Lb`).
    VisibleLeaf,
    /// Static invisible leaf frame (`X1a`, `X1b`).
    InvisibleLeaf,
    /// Dynamically constructed decay node inside a `SelfAssemblingRecoFrame` (for `N >= 3`).
    AssembledDecay,
    /// Dynamically constructed per-particle visible leaf inside a `SelfAssemblingRecoFrame`.
    AssembledLeaf,
}

/// Whether a source physics object is a jet or a lepton.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ObjectKind {
    /// Jet object from `Phase0Inputs::jets`.
    Jet,
    /// Lepton object from `Phase0Inputs::leptons`.
    Lepton,
}

/// Pointer from a dynamic [`FrameNodeKind::AssembledLeaf`] node back to its input jet or lepton.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SourceObjectRef {
    /// Physics object collection (`Jet` or `Lepton`).
    pub kind: ObjectKind,
    /// Zero-based index into `Phase0Inputs::jets` or `Phase0Inputs::leptons`.
    pub index: usize,
}

/// Mapping between raw RestFrames hemispheres (`a`/`b`) and post-`BSideIsA` analysis labels.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SideRelabeling {
    /// `true` when raw side `b` was strictly more massive than raw side `a`.
    pub b_side_is_a: bool,
    /// Output hemisphere label assigned to raw side `a` (`"a"` or `"b"`).
    pub raw_a_to: String,
    /// Output hemisphere label assigned to raw side `b` (`"b"` or `"a"`).
    pub raw_b_to: String,
    /// Lab visible mass of raw side `a`: `(La + Ja).m()`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub raw_a_visible_mass: f64,
    /// Lab visible mass of raw side `b`: `(Lb + Jb).m()`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub raw_b_visible_mass: f64,
}

/// One node in the reconstructed hierarchical rest-frame tree (Phase 3).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameNode {
    /// Node index inside [`Phase3FrameTree::nodes`] (`0..16` correspond to [`frame_idx`]).
    pub id: usize,
    /// Human-readable frame name (e.g. `"CM"`, `"X2a"`, `"sJa_d0"`, `"sJa_j2"`).
    pub name: String,
    /// Structural role of this frame in the tree.
    pub kind: FrameNodeKind,
    /// Parent node ID (`None` only for `LAB`).
    pub parent: Option<usize>,
    /// Ordered child node IDs.
    pub children: Vec<usize>,
    /// Production frame ID in which `p_in_production_frame` is stored (`None` for `LAB`).
    pub production_frame: Option<usize>,
    /// Stored four-vector in this node's production frame (exact `RestFrame::m_P`).
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub p_in_production_frame: FourVector,
    /// Four-vector transported to `LAB` along the exact ancestry boost chain.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub p_in_lab: FourVector,
    /// Lorentz boost vector $\vec{\beta}$ from `parent` into this frame's rest frame
    /// (`Vec3::ZERO` for `LAB` and terminal leaves).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub boost_from_parent: Vec3,
    /// Lorentz factor $\gamma = (1 - |\vec{\beta}|^2)^{-1/2}$ of `boost_from_parent`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub gamma_from_parent: f64,
    /// Original jet/lepton reference for dynamic [`FrameNodeKind::AssembledLeaf`] nodes.
    pub source_object: Option<SourceObjectRef>,
    /// `true` for active analysis leaves (`ISR`, `X1a`, `X1b`, and dynamic `AssembledLeaf` nodes).
    pub is_analysis_leaf: bool,
}

/// Phase 3: complete reconstructed frame hierarchy with exact LCA frame-to-frame queries.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Phase3FrameTree {
    /// All static frames (`0..16`) followed by dynamically self-assembled nodes (`16..`).
    pub nodes: Vec<FrameNode>,
    /// Depth-first pre-order node IDs rooted at `LAB` (`0`) for tree rendering.
    pub display_order: Vec<usize>,
    /// Convenience mirror of `raw_to_relabeled.b_side_is_a`.
    pub b_side_is_a: bool,
    /// Raw-to-relabeled hemisphere correspondence and the post-reconstruction lab masses that decided it.
    pub raw_to_relabeled: SideRelabeling,
}

impl Phase3FrameTree {
    /// Returns the chain of node IDs from `LAB` (excluded) down to `target` (included).
    fn path_from_lab(&self, target: usize) -> Vec<usize> {
        let mut chain = Vec::with_capacity(8);
        let mut cur = target;
        while let Some(p) = self.nodes[cur].parent {
            chain.push(cur);
            cur = p;
        }
        chain.reverse();
        chain
    }

    /// Evaluates the four-vector of `node_id` as observed in the rest frame of `ref_node_id`,
    /// reproducing `RestFrame::GetFourVector(*ref_frame)` via the exact lowest-common-ancestor
    /// (LCA) boost chain.
    ///
    /// # Errors
    /// Returns [`RjrError::UnknownFrame`] if either `node_id` or `ref_node_id` is out of bounds.
    pub fn four_vector_in(
        &self,
        node_id: usize,
        ref_node_id: usize,
    ) -> Result<FourVector, RjrError> {
        if node_id >= self.nodes.len() {
            return Err(RjrError::UnknownFrame { id: node_id });
        }
        if ref_node_id >= self.nodes.len() {
            return Err(RjrError::UnknownFrame { id: ref_node_id });
        }
        let node = &self.nodes[node_id];
        let mut v = node.p_in_production_frame;
        if v.e <= MIN_FRAME_ENERGY {
            return Ok(FourVector::ZERO);
        }
        let prod = node.production_frame.unwrap_or(frame_idx::LAB);
        if ref_node_id == prod {
            return Ok(v);
        }
        let src_path = self.path_from_lab(prod);
        let dst_path = self.path_from_lab(ref_node_id);
        let mut common = 0usize;
        let lim = src_path.len().min(dst_path.len());
        while common < lim && src_path[common] == dst_path[common] {
            common += 1;
        }
        for &step in src_path[common..].iter().rev() {
            let b = self.nodes[step].boost_from_parent;
            if b.mag() < 1.0 {
                v = v.boost(b);
            }
        }
        for &step in &dst_path[common..] {
            let b = self.nodes[step].boost_from_parent;
            if b.mag() < 1.0 {
                v = v.boost(-b);
            }
        }
        Ok(v)
    }

    /// Looks up a frame node by its exact name (e.g. `"CM"`, `"X2a"`, `"sJa_j0"`).
    #[must_use]
    pub fn node_by_name(&self, name: &str) -> Option<&FrameNode> {
        self.nodes.iter().find(|n| n.name == name)
    }
}

/// Phase 4: complete `t = 0` observables plus intermediate diagnostic vectors.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Phase4Observables {
    /// Complete bit-exact `JetsLeps_ISR` observable bundle.
    pub output: JetsLepsIsrOutput,
    /// Unit recoil axis $\hat{d} = \mathrm{unit}(\vec{p}_S(\mathrm{CM}))$ used for parallel boost removal.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub axis_d: Vec3,
    /// Parallel boost component removed from visible children in `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub boost_vis: Vec3,
    /// Parallel boost component removed from invisible children in `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub boost_inv: Vec3,
    /// Relabeled parallel-boost-removed parent four-vector $X_{2a,\perp}$ in `S`.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x2a_perp: FourVector,
    /// Relabeled parallel-boost-removed parent four-vector $X_{2b,\perp}$ in `S`.
    #[cfg_attr(
        feature = "serde",
        serde(with = "super::serde_float::four_vector_exact")
    )]
    pub x2b_perp: FourVector,
    /// 3-momentum $\vec{p}_S(\mathrm{CM})$ used for `PISR` and `RISR`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub v_p_isr_cm: Vec3,
    /// Combined invisible 3-momentum $\vec{p}_{X1a}(\mathrm{CM}) + \vec{p}_{X1b}(\mathrm{CM})$ used for `RISR`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::vec3_exact"))]
    pub v_p_inv_cm: Vec3,
}

/// Runs the `JetsLeps_ISR` (`t = 0`) solver and records all five phases of introspection data.
///
/// The Phase 4 [`JetsLepsIsrOutput`] is guaranteed bit-exact with [`super::jets_leps_isr::solve`].
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve_traced(input: &EventInput, options: TraceOptions) -> Result<EventTrace, RjrError> {
    solve_traced_impl(input.as_ref(), None, options)
}

/// Borrowed variant of [`solve_traced`].
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve_traced_ref(
    input: EventInputRef<'_>,
    options: TraceOptions,
) -> Result<EventTrace, RjrError> {
    solve_traced_impl(input, None, options)
}

/// Runs the full Phase 1 search landscape, then overrides Phases 2–4 to evaluate an explicit
/// [`CandidateOverride`] partition `(isr_mask, lep_mask, sjet_mask)`.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid event inputs,
/// or [`RjrError::InvalidOverride`] if any mask in `candidate` violates tree constraints.
pub fn solve_with_override(
    input: &EventInput,
    candidate: CandidateOverride,
    options: TraceOptions,
) -> Result<EventTrace, RjrError> {
    solve_traced_impl(input.as_ref(), Some(candidate), options)
}

/// Borrowed variant of [`solve_with_override`].
///
/// # Errors
/// Returns [`RjrError::InvalidInput`], [`RjrError::ShapeMismatch`], or [`RjrError::InvalidOverride`].
pub fn solve_with_override_ref(
    input: EventInputRef<'_>,
    candidate: CandidateOverride,
    options: TraceOptions,
) -> Result<EventTrace, RjrError> {
    solve_traced_impl(input, Some(candidate), options)
}

fn validate_override(candidate: CandidateOverride, nj: usize, nl: usize) -> Result<(), RjrError> {
    let full_jet_mask = (1u64 << nj) - 1;
    if candidate.isr_mask >= full_jet_mask {
        return Err(RjrError::InvalidOverride {
            message: format!(
                "isr_mask {} is invalid for Njet={nj} (must be < {full_jet_mask} so at least 1 jet stays in ISR)",
                candidate.isr_mask
            ),
        });
    }
    let lep_limit = 1u64 << nl;
    if candidate.lep_mask >= lep_limit {
        return Err(RjrError::InvalidOverride {
            message: format!(
                "lep_mask {} is out of range for Nlep={nl} (must be < {lep_limit})",
                candidate.lep_mask
            ),
        });
    }
    let n_s = candidate.isr_mask.count_ones() as usize;
    let sjet_limit = 1u64 << n_s;
    if candidate.sjet_mask >= sjet_limit {
        return Err(RjrError::InvalidOverride {
            message: format!(
                "sjet_mask {} is out of range for Njet_S={n_s} (must be < {sjet_limit})",
                candidate.sjet_mask
            ),
        });
    }
    Ok(())
}

fn build_sides(
    nj: usize,
    nl: usize,
    isr_mask: u64,
    lep_mask: u64,
    sjet_mask: u64,
) -> (Vec<ObjectSide>, Vec<ObjectSide>) {
    let mut jet_side = Vec::with_capacity(nj);
    let mut s_pos = 0usize;
    for i in 0..nj {
        if ((isr_mask >> i) & 1) == 0 {
            jet_side.push(ObjectSide::Isr);
        } else {
            let side = if ((sjet_mask >> s_pos) & 1) == 0 {
                ObjectSide::SideA
            } else {
                ObjectSide::SideB
            };
            jet_side.push(side);
            s_pos += 1;
        }
    }
    let mut lep_side = Vec::with_capacity(nl);
    for i in 0..nl {
        let side = if ((lep_mask >> i) & 1) == 0 {
            ObjectSide::SideA
        } else {
            ObjectSide::SideB
        };
        lep_side.push(side);
    }
    (jet_side, lep_side)
}

fn build_phase3_tree(tree: &SolvedT0Tree) -> Phase3FrameTree {
    let mut nodes: Vec<FrameNode> = Vec::with_capacity(frame_idx::COUNT + 16);

    // Static frames 0..16 in canonical frame_idx order.
    let static_children: [&[usize]; frame_idx::COUNT] = [
        &[frame_idx::CM],                                  // LAB
        &[frame_idx::S, frame_idx::ISR],                   // CM
        &[frame_idx::X2A, frame_idx::X2B],                 // S
        &[],                                               // ISR
        &[frame_idx::SJA, frame_idx::SLA, frame_idx::X1A], // X2a
        &[frame_idx::SJB, frame_idx::SLB, frame_idx::X1B], // X2b
        &[frame_idx::JA],                                  // sJa
        &[frame_idx::LA],                                  // sLa
        &[],                                               // X1a
        &[frame_idx::JB],                                  // sJb
        &[frame_idx::LB],                                  // sLb
        &[],                                               // X1b
        &[],                                               // Ja
        &[],                                               // La
        &[],                                               // Jb
        &[],                                               // Lb
    ];

    for f in 0..frame_idx::COUNT {
        let kind = match f {
            frame_idx::LAB => FrameNodeKind::Lab,
            frame_idx::CM | frame_idx::S | frame_idx::X2A | frame_idx::X2B => FrameNodeKind::Decay,
            frame_idx::SJA | frame_idx::SLA | frame_idx::SJB | frame_idx::SLB => {
                FrameNodeKind::SelfAssembling
            }
            frame_idx::ISR | frame_idx::JA | frame_idx::LA | frame_idx::JB | frame_idx::LB => {
                FrameNodeKind::VisibleLeaf
            }
            frame_idx::X1A | frame_idx::X1B => FrameNodeKind::InvisibleLeaf,
            _ => unreachable!(),
        };
        let parent = if f == frame_idx::LAB {
            None
        } else {
            Some(T0_PARENT[f])
        };
        let b = tree.beta_in_parent[f];
        let is_analysis_leaf = matches!(f, frame_idx::ISR | frame_idx::X1A | frame_idx::X1B);
        nodes.push(FrameNode {
            id: f,
            name: T0_NAMES[f].to_string(),
            kind,
            parent,
            children: static_children[f].to_vec(),
            production_frame: parent,
            p_in_production_frame: tree.stored[f],
            p_in_lab: tree.lab[f],
            boost_from_parent: b,
            gamma_from_parent: gamma_from_beta(b),
            source_object: None,
            is_analysis_leaf,
        });
    }

    // Attach dynamically assembled SelfAssemblingRecoFrame nodes under [sJa, sLa, sJb, sLb].
    let group_meta = [
        (frame_idx::SJA, "sJa", ObjectKind::Jet, 'j'),
        (frame_idx::SLA, "sLa", ObjectKind::Lepton, 'l'),
        (frame_idx::SJB, "sJb", ObjectKind::Jet, 'j'),
        (frame_idx::SLB, "sLb", ObjectKind::Lepton, 'l'),
    ];

    for (g, &(static_parent, prefix, obj_kind, tag_char)) in group_meta.iter().enumerate() {
        let records = &tree.assembly_records[g];
        let orig_indices = &tree.assembly_orig_indices[g];
        let mut local_to_node = Vec::with_capacity(records.len());
        let mut decay_counter = 0usize;

        for rec in records {
            let parent_id = match rec.local_parent {
                None => static_parent,
                Some(lp) => local_to_node[lp],
            };
            let node_id = nodes.len();
            local_to_node.push(node_id);
            nodes[parent_id].children.push(node_id);

            let (name, kind, source_object) = if rec.is_leaf {
                let local_idx = rec.local_element_index.unwrap_or(0);
                let orig = orig_indices[local_idx];
                (
                    format!("{prefix}_{tag_char}{orig}"),
                    FrameNodeKind::AssembledLeaf,
                    Some(SourceObjectRef {
                        kind: obj_kind,
                        index: orig,
                    }),
                )
            } else {
                let name = format!("{prefix}_d{decay_counter}");
                decay_counter += 1;
                (name, FrameNodeKind::AssembledDecay, None)
            };

            nodes.push(FrameNode {
                id: node_id,
                name,
                kind,
                parent: Some(parent_id),
                children: Vec::new(),
                production_frame: Some(parent_id),
                p_in_production_frame: rec.stored,
                p_in_lab: rec.p_in_lab,
                boost_from_parent: rec.boost_in_parent,
                gamma_from_parent: gamma_from_beta(rec.boost_in_parent),
                source_object,
                is_analysis_leaf: rec.is_leaf,
            });
        }
    }

    // Build DFS pre-order display list starting from LAB.
    let mut display_order = Vec::with_capacity(nodes.len());
    fn dfs_order(nodes: &[FrameNode], cur: usize, out: &mut Vec<usize>) {
        out.push(cur);
        for &ch in &nodes[cur].children {
            dfs_order(nodes, ch, out);
        }
    }
    dfs_order(&nodes, frame_idx::LAB, &mut display_order);

    let raw_a_visible_mass = (tree.lab[frame_idx::LA] + tree.lab[frame_idx::JA]).m();
    let raw_b_visible_mass = (tree.lab[frame_idx::LB] + tree.lab[frame_idx::JB]).m();
    let b_side_is_a = raw_b_visible_mass > raw_a_visible_mass;

    let raw_to_relabeled = SideRelabeling {
        b_side_is_a,
        raw_a_to: if b_side_is_a { "b" } else { "a" }.to_string(),
        raw_b_to: if b_side_is_a { "a" } else { "b" }.to_string(),
        raw_a_visible_mass,
        raw_b_visible_mass,
    };

    Phase3FrameTree {
        nodes,
        display_order,
        b_side_is_a,
        raw_to_relabeled,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_candidate_systems(
    isr_sum: FourVector,
    inv_eta: FourVector,
    ja: FourVector,
    jb: FourVector,
    la: FourVector,
    lb: FourVector,
    va: FourVector,
    vb: FourVector,
    split: InvisibleSplitDetail,
) -> CandidateSystems {
    let s_vec = va + vb + inv_eta;
    let cm_vec = isr_sum + s_vec;
    let x2a_vec = va + split.x1a;
    let x2b_vec = vb + split.x1b;
    CandidateSystems {
        cm: cm_vec,
        isr: isr_sum,
        s: s_vec,
        i: inv_eta,
        va,
        vb,
        ja,
        jb,
        la,
        lb,
        x1a: split.x1a,
        x1b: split.x1b,
        x2a: x2a_vec,
        x2b: x2b_vec,
        m_cm: cm_vec.m(),
        m_isr: isr_sum.m(),
        m_s: s_vec.m(),
        m_i: inv_eta.m(),
        m_va: va.m(),
        m_vb: vb.m(),
        m_x2a: x2a_vec.m(),
        m_x2b: x2b_vec.m(),
        split_branch: split.branch,
    }
}

#[inline]
fn cmp_outer_key(a_metric: f64, a_mask: u64, b_metric: f64, b_mask: u64) -> Ordering {
    a_metric
        .total_cmp(&b_metric)
        .then_with(|| a_mask.cmp(&b_mask))
}

/// Max-heap wrapper ordered by `(outer_metric, isr_mask)` so the worst kept candidate
/// sits at the top of a bounded top-`k` [`BinaryHeap`].
struct HeapEntry(OuterCandidate);

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_outer_key(
            self.0.outer_metric,
            self.0.isr_mask,
            other.0.outer_metric,
            other.0.isr_mask,
        )
    }
}

enum CandidateStorage {
    Unbounded(Vec<OuterCandidate>),
    Bounded {
        cap: usize,
        heap: BinaryHeap<HeapEntry>,
        fallback_winner: Option<Box<OuterCandidate>>,
        override_evicted: Option<Box<OuterCandidate>>,
    },
}

struct TraceSearchVisitor {
    nj: usize,
    nl: usize,
    include_inner_trials: bool,
    override_target: Option<(f64, u64)>,
    override_better_count: usize,
    total_inner_trials: usize,
    scratch_trials: Vec<InnerTrial>,
    recycled_trials: Option<Vec<InnerTrial>>,
    storage: CandidateStorage,
}

impl TraceSearchVisitor {
    fn new(
        nj: usize,
        nl: usize,
        full_jet_mask: usize,
        options: TraceOptions,
        override_target: Option<(f64, u64)>,
    ) -> Self {
        let storage = match options.max_outer_candidates {
            None => CandidateStorage::Unbounded(Vec::with_capacity(full_jet_mask)),
            Some(cap) => {
                let reserve = cap.min(full_jet_mask);
                CandidateStorage::Bounded {
                    cap,
                    heap: BinaryHeap::with_capacity(reserve.saturating_add(1)),
                    fallback_winner: None,
                    override_evicted: None,
                }
            }
        };
        Self {
            nj,
            nl,
            include_inner_trials: options.include_inner_trials,
            override_target,
            override_better_count: 0,
            total_inner_trials: 0,
            scratch_trials: Vec::new(),
            recycled_trials: None,
            storage,
        }
    }

    fn build_candidate(&mut self, eval: &OuterEval) -> OuterCandidate {
        let split = split_invisible(eval.inv_eta, eval.va, eval.vb);
        let (jet_side, lep_side) = build_sides(
            self.nj,
            self.nl,
            eval.isr_mask,
            eval.best_lep_mask,
            eval.best_sjet_mask,
        );
        let systems = build_candidate_systems(
            eval.isr_sum,
            eval.inv_eta,
            eval.ja,
            eval.jb,
            eval.la,
            eval.lb,
            eval.va,
            eval.vb,
            split,
        );
        let inner_trials = if self.include_inner_trials {
            let mut tvec = core::mem::take(&mut self.scratch_trials);
            if let Some(recycled) = self.recycled_trials.take() {
                self.scratch_trials = recycled;
            }
            for t in &mut tvec {
                t.delta_from_best = t.metric - eval.inner_metric;
                t.is_inner_winner =
                    t.lep_mask == eval.best_lep_mask && t.sjet_mask == eval.best_sjet_mask;
            }
            Some(tvec)
        } else {
            None
        };
        OuterCandidate {
            isr_mask: eval.isr_mask,
            best_lep_mask: eval.best_lep_mask,
            best_sjet_mask: eval.best_sjet_mask,
            outer_metric: eval.outer_metric,
            inner_metric: eval.inner_metric,
            delta_outer_from_winner: 0.0,
            m_i: eval.m_i,
            rank: 0,
            is_winner: false,
            tied_with_winner: false,
            jet_side,
            lep_side,
            systems,
            inner_trials,
        }
    }

    fn into_ranked_candidates(
        self,
        winner_isr_mask: u64,
        best_outer: f64,
    ) -> (Vec<OuterCandidate>, usize) {
        let total_inner_trials = self.total_inner_trials;
        let override_rank = self.override_better_count;

        let mut candidates = match self.storage {
            CandidateStorage::Unbounded(mut v) => {
                v.sort_by(|a, b| {
                    cmp_outer_key(a.outer_metric, a.isr_mask, b.outer_metric, b.isr_mask)
                });
                for (rank, c) in v.iter_mut().enumerate() {
                    c.rank = rank;
                    c.delta_outer_from_winner = c.outer_metric - best_outer;
                    c.is_winner = c.isr_mask == winner_isr_mask;
                    c.tied_with_winner = !c.is_winner && c.outer_metric == best_outer;
                }
                v
            }
            CandidateStorage::Bounded {
                cap,
                heap,
                fallback_winner,
                override_evicted,
            } => {
                let mut kept: Vec<OuterCandidate> = heap.into_iter().map(|e| e.0).collect();
                kept.sort_by(|a, b| {
                    cmp_outer_key(a.outer_metric, a.isr_mask, b.outer_metric, b.isr_mask)
                });
                for (rank, c) in kept.iter_mut().enumerate() {
                    c.rank = rank;
                    c.delta_outer_from_winner = c.outer_metric - best_outer;
                    c.is_winner = c.isr_mask == winner_isr_mask;
                    c.tied_with_winner = !c.is_winner && c.outer_metric == best_outer;
                }
                if let Some(mut ov) = override_evicted.map(|b| *b) {
                    ov.rank = override_rank;
                    ov.delta_outer_from_winner = ov.outer_metric - best_outer;
                    ov.is_winner = ov.isr_mask == winner_isr_mask;
                    ov.tied_with_winner = !ov.is_winner && ov.outer_metric == best_outer;
                    kept.push(ov);
                } else if cap == 0 {
                    if let Some(mut win) = fallback_winner.map(|b| *b) {
                        win.rank = 0;
                        win.delta_outer_from_winner = 0.0;
                        win.is_winner = true;
                        win.tied_with_winner = false;
                        kept.push(win);
                    }
                }
                kept
            }
        };

        // Ensure strict post-condition: the winner itself never sets tied_with_winner.
        for c in &mut candidates {
            if c.is_winner {
                c.tied_with_winner = false;
            }
        }
        (candidates, total_inner_trials)
    }
}

impl SearchVisitor for TraceSearchVisitor {
    #[inline]
    fn begin_outer(&mut self, _isr_code: usize, n_inner_trials: usize) {
        self.total_inner_trials += n_inner_trials;
        if self.include_inner_trials {
            self.scratch_trials.clear();
            if self.scratch_trials.capacity() < n_inner_trials {
                self.scratch_trials
                    .reserve(n_inner_trials - self.scratch_trials.len());
            }
        }
    }

    #[inline]
    fn on_inner_trial(
        &mut self,
        lep_mask: u64,
        sjet_mask: u64,
        va: FourVector,
        vb: FourVector,
        metric: f64,
    ) {
        if self.include_inner_trials {
            self.scratch_trials.push(InnerTrial {
                lep_mask,
                sjet_mask,
                metric,
                delta_from_best: 0.0,
                is_inner_winner: false,
                m_va: va.m(),
                m_vb: vb.m(),
            });
        }
    }

    fn on_outer_candidate(&mut self, eval: &OuterEval, is_new_best: bool) {
        if let Some((ov_metric, ov_mask)) = self.override_target {
            if cmp_outer_key(eval.outer_metric, eval.isr_mask, ov_metric, ov_mask) == Ordering::Less
            {
                self.override_better_count += 1;
            }
        }
        let is_override_target = self
            .override_target
            .is_some_and(|(_, ov_mask)| ov_mask == eval.isr_mask);

        match &mut self.storage {
            CandidateStorage::Unbounded(_) => {
                let cand = self.build_candidate(eval);
                if let CandidateStorage::Unbounded(ref mut v) = self.storage {
                    v.push(cand);
                }
            }
            CandidateStorage::Bounded { cap, heap, .. } => {
                let cap = *cap;
                if cap == 0 {
                    if is_override_target {
                        let cand = self.build_candidate(eval);
                        if let CandidateStorage::Bounded {
                            ref mut override_evicted,
                            ..
                        } = self.storage
                        {
                            *override_evicted = Some(Box::new(cand));
                        }
                    } else if self.override_target.is_none() && is_new_best {
                        let cand = self.build_candidate(eval);
                        if let CandidateStorage::Bounded {
                            ref mut fallback_winner,
                            ..
                        } = self.storage
                        {
                            if let Some(prev) = fallback_winner.replace(Box::new(cand)) {
                                if let Some(v) = prev.inner_trials {
                                    self.recycled_trials = Some(v);
                                }
                            }
                        }
                    }
                    return;
                }

                let enters_heap = heap.len() < cap
                    || heap.peek().is_some_and(|worst| {
                        cmp_outer_key(
                            eval.outer_metric,
                            eval.isr_mask,
                            worst.0.outer_metric,
                            worst.0.isr_mask,
                        ) == Ordering::Less
                    });

                if !enters_heap && !is_override_target {
                    return;
                }

                let cand = self.build_candidate(eval);
                let ov_mask_opt = self.override_target.map(|(_, m)| m);

                if let CandidateStorage::Bounded {
                    ref mut heap,
                    ref mut override_evicted,
                    ..
                } = self.storage
                {
                    if enters_heap {
                        if heap.len() == cap {
                            if let Some(evicted) = heap.pop() {
                                if ov_mask_opt == Some(evicted.0.isr_mask) {
                                    *override_evicted = Some(Box::new(evicted.0));
                                } else if let Some(v) = evicted.0.inner_trials {
                                    self.recycled_trials = Some(v);
                                }
                            }
                        }
                        heap.push(HeapEntry(cand));
                    } else if is_override_target {
                        *override_evicted = Some(Box::new(cand));
                    }
                }
            }
        }
    }
}

fn solve_traced_impl(
    input: EventInputRef<'_>,
    override_cand: Option<CandidateOverride>,
    options: TraceOptions,
) -> Result<EventTrace, RjrError> {
    let max_trials = options.max_trials.unwrap_or(DEFAULT_MAX_TRIALS);
    validate_t0_input(input, max_trials)?;
    let nj = input.jets.len();
    let nl = input.leptons.len();

    if let Some(cand) = override_cand {
        validate_override(cand, nj, nl)?;
    }

    // ---- Phase 0: Inputs ----
    let mut ws = JetsLepsIsrWorkspace::new();
    prepare_t0_search(input, &mut ws);

    let has_btag = !input.jet_is_btag.is_empty();
    let mut phase0_jets = Vec::with_capacity(nj);
    for (i, (&raw, &normalized)) in input.jets.iter().zip(ws.norm_jets.iter()).enumerate() {
        phase0_jets.push(InputObject {
            index: i,
            is_btag: has_btag && input.jet_is_btag[i],
            raw,
            normalized,
            pt: raw.pt(),
            eta: raw.eta(),
            phi: raw.phi(),
            m: raw.m(),
        });
    }

    let mut phase0_leps = Vec::with_capacity(nl);
    for (i, (&raw, &normalized)) in input.leptons.iter().zip(ws.norm_leps.iter()).enumerate() {
        phase0_leps.push(InputObject {
            index: i,
            is_btag: false,
            raw,
            normalized,
            pt: raw.pt(),
            eta: raw.eta(),
            phi: raw.phi(),
            m: raw.m(),
        });
    }

    let phase0_inputs = Phase0Inputs {
        jets: phase0_jets,
        leptons: phase0_leps,
        met: input.met,
        met_pt: input.met.perp(),
        met_phi: input.met.phi(),
    };

    // ---- Phase 1: Unified Combinatoric Search Space (with bounded Top-K heap) ----
    let full_jet_mask = (1usize << nj) - 1;
    let full_lep_mask = (1usize << nl) - 1;
    let leps_total = ws.lep_subsets[full_lep_mask];

    // When both a cap and an override are active, pre-evaluate the overridden `isr_mask`
    // once so we can count its exact global rank in O(1) memory during the search.
    let override_target = if let Some(ov) = override_cand {
        if options.max_outer_candidates.is_some() {
            let natural =
                evaluate_outer_candidate(&mut ws, input.met, ov.isr_mask as usize, &mut NoTrace);
            Some((natural.outer_metric, ov.isr_mask))
        } else {
            None
        }
    } else {
        None
    };

    let mut visitor = TraceSearchVisitor::new(nj, nl, full_jet_mask, options, override_target);
    let winner = search_t0(&mut ws, input.met, &mut visitor);
    let (mut candidates, total_inner_trials) =
        visitor.into_ranked_candidates(winner.isr_mask, winner.outer_metric);

    let (selected_isr_mask, selected_lep_mask, selected_sjet_mask, is_overridden) =
        match override_cand {
            Some(c) => (c.isr_mask, c.lep_mask, c.sjet_mask, true),
            None => (winner.isr_mask, winner.lep_mask, winner.sjet_mask, false),
        };

    // Reject empty S (all jets in ISR and zero leptons) consistently with `jets_leps_isr::solve`.
    if selected_isr_mask == 0 && input.leptons.is_empty() {
        return Err(RjrError::InvalidInput {
            message: "JetsLeps_ISR selected partition assigns no visible object to S (Njet_S == 0 and Nlep == 0)".to_string(),
        });
    }

    // ---- Phase 2: Invisible Mass, Rapidity, and Split for the Selected Partition ----
    let sel_isr_usize = selected_isr_mask as usize;
    let sel_lep_usize = selected_lep_mask as usize;
    let sel_sjet_usize = selected_sjet_mask as usize;
    let sel_isr_sum = ws.jet_subsets[full_jet_mask ^ sel_isr_usize];
    let sel_jets_s = ws.jet_subsets[sel_isr_usize];

    ws.sjet_buf.clear();
    for (i, &j) in ws.norm_jets.iter().enumerate() {
        if ((selected_isr_mask >> i) & 1) != 0 {
            ws.sjet_buf.push(j);
        }
    }
    let sel_n_s = ws.sjet_buf.len();
    fill_subset_sums(&ws.sjet_buf, &mut ws.sjet_subsets);
    let sel_full_s = (1usize << sel_n_s) - 1;

    let sel_ja = ws.sjet_subsets[sel_full_s ^ sel_sjet_usize];
    let sel_jb = ws.sjet_subsets[sel_sjet_usize];
    let sel_la = ws.lep_subsets[full_lep_mask ^ sel_lep_usize];
    let sel_lb = ws.lep_subsets[sel_lep_usize];
    let sel_va = sel_ja + sel_la;
    let sel_vb = sel_jb + sel_lb;

    let sel_vis_s = sel_jets_s + leps_total;
    let sel_inner_metric = sel_va.m2() + sel_vb.m2();
    let sel_m_i = minimum_mass(sel_va, sel_vb);
    let sel_inv_m = set_mass_inv(input.met, sel_m_i);
    let sel_inv_eta = set_rapidity_inv(sel_inv_m, sel_vis_s);
    let sel_outer_metric =
        outer_transverse_metric(sel_isr_sum, sel_jets_s, leps_total, sel_inv_eta);
    let sel_split = split_invisible(sel_inv_eta, sel_va, sel_vb);

    // When an override forces a different inner (lep_mask, sjet_mask) partition on the selected
    // candidate, record the actual evaluated inner partition, metrics, object sides, and 14 system
    // four-vectors on that candidate's Phase 1 entry.
    if is_overridden {
        if let Some(entry) = candidates
            .iter_mut()
            .find(|c| c.isr_mask == selected_isr_mask)
        {
            if entry.best_lep_mask != selected_lep_mask
                || entry.best_sjet_mask != selected_sjet_mask
            {
                let (jet_side, lep_side) = build_sides(
                    nj,
                    nl,
                    selected_isr_mask,
                    selected_lep_mask,
                    selected_sjet_mask,
                );
                entry.best_lep_mask = selected_lep_mask;
                entry.best_sjet_mask = selected_sjet_mask;
                entry.inner_metric = sel_inner_metric;
                entry.m_i = sel_m_i;
                entry.outer_metric = sel_outer_metric;
                entry.delta_outer_from_winner = sel_outer_metric - winner.outer_metric;
                entry.tied_with_winner =
                    !entry.is_winner && sel_outer_metric == winner.outer_metric;
                entry.jet_side = jet_side;
                entry.lep_side = lep_side;
                entry.systems = build_candidate_systems(
                    sel_isr_sum,
                    sel_inv_eta,
                    sel_ja,
                    sel_jb,
                    sel_la,
                    sel_lb,
                    sel_va,
                    sel_vb,
                    sel_split,
                );
            }
        }
    }

    let phase1_search = Phase1SearchSpace {
        total_isr_candidates: full_jet_mask,
        total_inner_trials,
        winner_isr_mask: winner.isr_mask,
        winner_lep_mask: winner.lep_mask,
        winner_sjet_mask: winner.sjet_mask,
        winner_outer_metric: winner.outer_metric,
        selected_isr_mask,
        selected_lep_mask,
        selected_sjet_mask,
        is_overridden,
        candidates,
    };

    let phase2_invisible_split = Phase2InvisibleSplit {
        split_branch: sel_split.branch,
        m_i: sel_m_i,
        y_v: sel_vis_s.rapidity(),
        beta_cm: sel_split.beta_cm,
        beta_inv: sel_split.beta_inv,
        beta_vis: sel_split.beta_vis,
        split_axis_u: sel_split.split_axis_u,
        p_inv_star: sel_split.p_inv_star,
        i_lab: sel_inv_eta,
        x1a_lab: sel_split.x1a,
        x1b_lab: sel_split.x1b,
    };

    // ---- Phase 3: Frame Tree Reconstruction ----
    reconstruct_t0_tree_in_place(
        selected_isr_mask,
        selected_lep_mask,
        selected_sjet_mask,
        sel_split.x1a,
        sel_split.x1b,
        &mut ws,
        true,
    );
    let phase3_frame_tree = build_phase3_tree(&ws.tree);

    // ---- Phase 4: Observables & Diagnostics ----
    let mut output = JetsLepsIsrOutput::with_capacity(nj, nl);
    let diag = compute_t0_observables_into(
        input,
        selected_isr_mask,
        selected_lep_mask,
        selected_sjet_mask,
        &ws.tree,
        &mut output,
    );
    let phase4_observables = Phase4Observables {
        output,
        axis_d: diag.axis_d,
        boost_vis: diag.boost_vis,
        boost_inv: diag.boost_inv,
        x2a_perp: diag.x2a_perp,
        x2b_perp: diag.x2b_perp,
        v_p_isr_cm: diag.v_p_isr_cm,
        v_p_inv_cm: diag.v_p_inv_cm,
    };

    Ok(EventTrace {
        schema: TRACE_SCHEMA_VERSION.to_string(),
        phase0_inputs,
        phase1_search,
        phase2_invisible_split,
        phase3_frame_tree,
        phase4_observables,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isr::jets_leps_isr;

    fn sample_multijet_event() -> EventInput {
        // 5 jets + 2 leptons so at least one side can trigger SelfAssembling N >= 3.
        EventInput::with_btags(
            vec![
                FourVector::from_pt_eta_phi_m(260.0, 0.3, 0.1, 18.0),
                FourVector::from_pt_eta_phi_m(95.0, -0.8, -2.7, 11.0),
                FourVector::from_pt_eta_phi_m(62.0, -0.4, -2.4, 8.5),
                FourVector::from_pt_eta_phi_m(48.0, -0.6, -2.9, 6.2),
                FourVector::from_pt_eta_phi_m(38.0, 0.9, 2.5, 5.1),
            ],
            vec![false, true, false, false, false],
            vec![
                FourVector::from_pt_eta_phi_m(28.0, 0.5, 2.3, 0.105658),
                FourVector::from_pt_eta_phi_m(16.0, -0.2, -2.6, 0.000511),
            ],
            Vec3::from_pt_phi(230.0, -3.0),
        )
        .unwrap()
    }

    #[test]
    fn traced_matches_fast_solver_bit_for_bit() {
        let ev = sample_multijet_event();
        let fast = jets_leps_isr::solve(&ev).unwrap();
        let trace = solve_traced(&ev, TraceOptions::new().with_inner_trials(true)).unwrap();

        assert_eq!(trace.schema, TRACE_SCHEMA_VERSION);
        assert_eq!(trace.phase4_observables.output, fast);
        assert_eq!(trace.phase1_search.total_isr_candidates, (1 << 5) - 1);
        assert!(!trace.phase1_search.is_overridden);
        assert_eq!(trace.phase1_search.candidates.len(), (1 << 5) - 1);
        assert!(trace.phase1_search.candidates[0].is_winner);
        assert!(!trace.phase1_search.candidates[0].tied_with_winner);
        assert_eq!(trace.phase1_search.candidates[0].rank, 0);
        assert_eq!(
            trace.phase1_search.candidates[0].delta_outer_from_winner,
            0.0
        );
        assert!(trace.phase1_search.candidates[0].inner_trials.is_some());

        // Verify candidates are monotonically sorted by outer_metric.
        for w in trace.phase1_search.candidates.windows(2) {
            assert!(w[0].outer_metric <= w[1].outer_metric);
        }
    }

    #[test]
    fn phase3_lca_four_vector_in_self_consistency() {
        let ev = sample_multijet_event();
        let trace = solve_traced(&ev, TraceOptions::default()).unwrap();
        let tree = &trace.phase3_frame_tree;

        // Every frame's four-vector in LAB matches its cached p_in_lab bit-for-bit.
        for node in &tree.nodes {
            let p_lab = tree.four_vector_in(node.id, frame_idx::LAB).unwrap();
            assert_eq!(p_lab, node.p_in_lab, "node {} ({})", node.id, node.name);
        }

        // Every non-terminal frame with positive boost is at rest in its own rest frame.
        for f in [frame_idx::CM, frame_idx::S, frame_idx::X2A, frame_idx::X2B] {
            let p_self = tree.four_vector_in(f, f).unwrap();
            assert!(
                p_self.p() < 1e-10,
                "frame {} should be at rest in itself, got |p|={}",
                tree.nodes[f].name,
                p_self.p()
            );
        }

        // Dynamic assembled leaves exist for every S-side jet and lepton, and the
        // 3-jet hemisphere triggers at least one dynamic AssembledDecay node.
        let assembled_leaves: Vec<&FrameNode> = tree
            .nodes
            .iter()
            .filter(|n| n.kind == FrameNodeKind::AssembledLeaf)
            .collect();
        let assembled_decays: Vec<&FrameNode> = tree
            .nodes
            .iter()
            .filter(|n| n.kind == FrameNodeKind::AssembledDecay)
            .collect();
        let expected_s_vis =
            trace.phase4_observables.output.n_jet_s + trace.phase4_observables.output.n_lep_s;
        assert_eq!(assembled_leaves.len(), expected_s_vis);
        assert!(
            !assembled_decays.is_empty(),
            "3-jet side should generate at least one SelfAssembling AssembledDecay node"
        );
        assert_eq!(tree.display_order.len(), tree.nodes.len());

        // Out-of-bounds node IDs return RjrError::UnknownFrame.
        assert!(matches!(
            tree.four_vector_in(999, frame_idx::LAB),
            Err(RjrError::UnknownFrame { .. })
        ));
        assert!(matches!(
            tree.four_vector_in(frame_idx::S, 999),
            Err(RjrError::UnknownFrame { .. })
        ));
    }

    #[test]
    fn override_matches_winner_and_changes_non_winner() {
        let ev = sample_multijet_event();
        let natural = solve_traced(&ev, TraceOptions::default()).unwrap();

        // Overriding with the natural winner reproduces Phases 2-4 bit-for-bit.
        let win_override = CandidateOverride {
            isr_mask: natural.phase1_search.winner_isr_mask,
            lep_mask: natural.phase1_search.winner_lep_mask,
            sjet_mask: natural.phase1_search.winner_sjet_mask,
        };
        let same = solve_with_override(&ev, win_override, TraceOptions::default()).unwrap();
        assert!(same.phase1_search.is_overridden);
        assert_eq!(same.phase2_invisible_split, natural.phase2_invisible_split);
        assert_eq!(same.phase3_frame_tree, natural.phase3_frame_tree);
        assert_eq!(same.phase4_observables, natural.phase4_observables);

        // Overriding with rank-1 candidate (runner-up) keeps full Phase 1 search space and
        // updates selected_isr_mask + observables.
        let runner_up = &natural.phase1_search.candidates[1];
        let alt = solve_with_override(
            &ev,
            CandidateOverride {
                isr_mask: runner_up.isr_mask,
                lep_mask: runner_up.best_lep_mask,
                sjet_mask: runner_up.best_sjet_mask,
            },
            TraceOptions::new().with_max_outer_candidates(Some(1)),
        )
        .unwrap();
        assert_eq!(alt.phase1_search.selected_isr_mask, runner_up.isr_mask);
        // Cap=1 keeps rank-0 winner plus the overridden runner-up.
        assert_eq!(alt.phase1_search.candidates.len(), 2);
        assert_ne!(
            alt.phase4_observables.output.index_jet_isr,
            natural.phase4_observables.output.index_jet_isr
        );

        // Invalid override masks return RjrError::InvalidOverride.
        assert!(matches!(
            solve_with_override(
                &ev,
                CandidateOverride {
                    isr_mask: (1 << 5) - 1,
                    lep_mask: 0,
                    sjet_mask: 0,
                },
                TraceOptions::default()
            ),
            Err(RjrError::InvalidOverride { .. })
        ));
        assert!(matches!(
            solve_with_override(
                &ev,
                CandidateOverride {
                    isr_mask: 0,
                    lep_mask: 99,
                    sjet_mask: 0,
                },
                TraceOptions::default()
            ),
            Err(RjrError::InvalidOverride { .. })
        ));
    }

    #[test]
    fn degenerate_empty_visible_hemisphere_triggers_branch_a() {
        // 2 jets + 0 leptons with 1 jet in ISR and 1 jet in S -> one visible hemisphere non-empty
        // and the other empty (`Jb = 0`), triggering BranchA while S remains non-empty.
        let ev = EventInput::new(
            vec![
                FourVector::from_pt_eta_phi_m(300.0, 0.1, 0.0, 20.0),
                FourVector::from_pt_eta_phi_m(60.0, -0.4, 3.0, 8.0),
            ],
            vec![],
            Vec3::from_pt_phi(250.0, -3.1),
        );
        let trace = solve_traced(&ev, TraceOptions::default()).unwrap();
        assert_eq!(
            trace.phase2_invisible_split.split_branch,
            SplitBranch::BranchA
        );
        assert_eq!(trace.phase2_invisible_split.x1b_lab, FourVector::ZERO);
        assert!(trace.phase2_invisible_split.x1a_lab.e > 0.0);
        assert_eq!(trace.phase4_observables.output.n_jet_s, 1);

        // 1 jet + 0 leptons forces S to have zero visible objects and is rejected.
        let empty_s = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(220.0, 0.2, 0.5, 15.0)],
            vec![],
            Vec3::from_pt_phi(210.0, -2.6),
        );
        assert!(matches!(
            solve_traced(&empty_s, TraceOptions::default()),
            Err(RjrError::InvalidInput { .. })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn json_round_trip() {
        let ev = sample_multijet_event();
        let trace = solve_traced(&ev, TraceOptions::default()).unwrap();
        let json = trace.to_json_string().unwrap();
        let pretty = trace.to_json_pretty().unwrap();
        assert!(pretty.contains('\n'));
        let parsed: EventTrace = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.schema, TRACE_SCHEMA_VERSION);
        assert_eq!(
            parsed.phase4_observables.output.index_jet_isr,
            trace.phase4_observables.output.index_jet_isr
        );
        assert_eq!(
            parsed.phase4_observables.output.index_jet_a,
            trace.phase4_observables.output.index_jet_a
        );
        assert_eq!(
            parsed.phase4_observables.output.index_lep_a,
            trace.phase4_observables.output.index_lep_a
        );
        assert!(
            (parsed.phase4_observables.output.m_perp - trace.phase4_observables.output.m_perp)
                .abs()
                < 1e-12
        );
        assert!(
            (parsed.phase4_observables.output.pt_cm - trace.phase4_observables.output.pt_cm).abs()
                < 1e-12
        );
        assert_eq!(
            parsed.phase3_frame_tree.nodes.len(),
            trace.phase3_frame_tree.nodes.len()
        );
    }
}
