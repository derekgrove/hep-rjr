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
use crate::kernels::{split_invisible_2body, SplitInvisible2BodyResult};
use crate::lorentz::{gamma_from_beta, FourVector, Vec3};

use super::jets_leps_isr::{
    search_trials, validate_input, BoostDiagnostics, EventInput, EventInputRef, JetsLepsIsrOutput,
    JetsLepsIsrWorkspace, ObjectSide, SplitBranch, DEFAULT_MAX_TRIALS,
};
use super::search::{next_subset, Candidate, Partition, SearchTables};
use super::tree::{
    boost_between, frame_idx, parent_of, AssembledFrame, FrameState, SolvedTree, JETS_A, JETS_B,
    LEPS_A, LEPS_B, MIN_FRAME_ENERGY,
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub raw: FourVector,
    /// Normalized four-vector after `AddLabFrameFourVector` + `State::SetFourVector` clamping.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub normalized: FourVector,
    /// Lab transverse momentum of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub pt: f64,
    /// Lab pseudorapidity of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub eta: f64,
    /// Lab azimuth of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub phi: f64,
    /// Lab invariant mass of `raw`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub met: Vec3,
    /// Magnitude of transverse MET (`met.perp()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub met_pt: f64,
    /// Azimuth of MET (`met.phi()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub metric: f64,
    /// Excess over the best inner metric within this `isr_mask` (`metric - best_inner_metric`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub delta_from_best: f64,
    /// `true` if this trial won the inner minimization for this `isr_mask`.
    pub is_inner_winner: bool,
    /// Visible invariant mass of raw hemisphere `a` (`(Ja + La).m()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_va: f64,
    /// Visible invariant mass of raw hemisphere `b` (`(Jb + Lb).m()`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_vb: f64,
}

/// Jigsaw-level lab four-vectors and masses for an outer ISR/S candidate configuration.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CandidateSystems {
    /// Total `CM` four-vector (`isr + s`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub cm: FourVector,
    /// `ISR` jet system four-vector.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub isr: FourVector,
    /// Sparticle pair system `S` four-vector (`va + vb + i`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub s: FourVector,
    /// Combined invisible system `I` four-vector after `InvM` and `InvEta`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub i: FourVector,
    /// Raw hemisphere `a` visible system (`ja + la`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub va: FourVector,
    /// Raw hemisphere `b` visible system (`jb + lb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub vb: FourVector,
    /// Raw hemisphere `a` jet sum (`Ja`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub ja: FourVector,
    /// Raw hemisphere `b` jet sum (`Jb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub jb: FourVector,
    /// Raw hemisphere `a` lepton sum (`La`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub la: FourVector,
    /// Raw hemisphere `b` lepton sum (`Lb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub lb: FourVector,
    /// Raw hemisphere `a` invisible child (`X1a`) from `InvSplit`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x1a: FourVector,
    /// Raw hemisphere `b` invisible child (`X1b`) from `InvSplit`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x1b: FourVector,
    /// Raw hemisphere `a` parent (`X2a = va + x1a`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x2a: FourVector,
    /// Raw hemisphere `b` parent (`X2b = vb + x1b`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x2b: FourVector,
    /// Invariant mass of `cm`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_cm: f64,
    /// Invariant mass of `isr`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_isr: f64,
    /// Invariant mass of `s`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_s: f64,
    /// Invariant mass of `i` (`m_i`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_i: f64,
    /// Invariant mass of `va`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_va: f64,
    /// Invariant mass of `vb`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_vb: f64,
    /// Invariant mass of `x2a`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_x2a: f64,
    /// Invariant mass of `x2b`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub outer_metric: f64,
    /// Inner objective $M^2(V_a) + M^2(V_b)$ for the recorded `(best_lep_mask, best_sjet_mask)`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub inner_metric: f64,
    /// Excess over the global winning `outer_metric` (`outer_metric - winner_outer_metric`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub delta_outer_from_winner: f64,
    /// Minimum invisible system mass `M_I` produced by `InvM` for this candidate.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub m_i: f64,
    /// Longitudinal rapidity $y_V$ of the visible `S` system (`jets_S + leps_total`) matched by `InvEta`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub y_v: f64,
    /// Velocity vector $\vec{\beta}_{S}$ of the sparticle system $S = V + I$ in the lab frame.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub beta_cm: Vec3,
    /// Velocity vector $\vec{\beta}_{I|S}$ of the invisible system inside $S$ (zero on `BranchA`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub beta_inv: Vec3,
    /// Velocity vector $\vec{\beta}_{V|S}$ of the visible system inside $S$ (zero on `BranchA`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub beta_vis: Vec3,
    /// Unit split direction $\hat{u} = \mathrm{unit}(\vec{p}_{V_a}(I) - \vec{p}_{V_b}(I))$ inside $I$
    /// (zero on degenerate branches `BranchA`/`BranchB`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub split_axis_u: Vec3,
    /// Back-to-back invisible child momentum magnitude $p_I^* = \mathrm{get\_p}(M_I, 0, 0)$
    /// (zero on degenerate branches `BranchA`/`BranchB`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub p_inv_star: f64,
    /// Total invisible four-vector $I$ in the lab frame after `InvM` and `InvEta`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub i_lab: FourVector,
    /// Raw hemisphere `a` invisible four-vector `X1a` in the lab frame.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x1a_lab: FourVector,
    /// Raw hemisphere `b` invisible four-vector `X1b` in the lab frame.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub raw_a_visible_mass: f64,
    /// Lab visible mass of raw side `b`: `(Lb + Jb).m()`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub p_in_production_frame: FourVector,
    /// Four-vector transported to `LAB` along the exact ancestry boost chain.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub p_in_lab: FourVector,
    /// Lorentz boost vector $\vec{\beta}$ from `parent` into this frame's rest frame
    /// (`Vec3::ZERO` for `LAB` and terminal leaves).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub boost_from_parent: Vec3,
    /// Lorentz factor $\gamma = (1 - |\vec{\beta}|^2)^{-1/2}$ of `boost_from_parent`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    fn node(&self, id: usize) -> Result<&FrameNode, RjrError> {
        self.nodes.get(id).ok_or(RjrError::UnknownFrame { id })
    }

    /// Returns the chain of node IDs from `LAB` (excluded) down to `target` (included).
    fn path_from_lab(&self, target: usize) -> Result<Vec<usize>, RjrError> {
        let mut path = Vec::with_capacity(8);
        let mut id = target;
        while let Some(parent) = self.node(id)?.parent {
            if path.len() == self.nodes.len() {
                // A deserialized tree can contain a parent cycle.
                return Err(RjrError::UnknownFrame { id: target });
            }
            path.push(id);
            id = parent;
        }
        path.reverse();
        Ok(path)
    }

    /// Evaluates the four-vector of `node_id` as observed in the rest frame of `ref_node_id`,
    /// reproducing `RestFrame::GetFourVector(*ref_frame)` via the exact lowest-common-ancestor
    /// (LCA) boost chain.
    ///
    /// # Errors
    /// Returns [`RjrError::UnknownFrame`] if either `node_id` or `ref_node_id` is out of bounds,
    /// or if their ancestry in a deserialized tree is broken or cyclic.
    pub fn four_vector_in(
        &self,
        node_id: usize,
        ref_node_id: usize,
    ) -> Result<FourVector, RjrError> {
        let node = self.node(node_id)?;
        self.node(ref_node_id)?;
        let v = node.p_in_production_frame;
        if v.e <= MIN_FRAME_ENERGY {
            return Ok(FourVector::ZERO);
        }
        let production_frame = node.production_frame.unwrap_or(frame_idx::LAB);
        if ref_node_id == production_frame {
            return Ok(v);
        }
        let from = self.path_from_lab(production_frame)?;
        let to = self.path_from_lab(ref_node_id)?;
        Ok(boost_between(v, &from, &to, |id| {
            self.nodes[id].boost_from_parent
        }))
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub axis_d: Vec3,
    /// Parallel boost component removed from visible children in `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub boost_vis: Vec3,
    /// Parallel boost component removed from invisible children in `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub boost_inv: Vec3,
    /// Relabeled parallel-boost-removed parent four-vector $X_{2a,\perp}$ in `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x2a_perp: FourVector,
    /// Relabeled parallel-boost-removed parent four-vector $X_{2b,\perp}$ in `S`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub x2b_perp: FourVector,
    /// 3-momentum $\vec{p}_S(\mathrm{CM})$ used for `PISR` and `RISR`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
    pub v_p_isr_cm: Vec3,
    /// Combined invisible 3-momentum $\vec{p}_{X1a}(\mathrm{CM}) + \vec{p}_{X1b}(\mathrm{CM})$ used for `RISR`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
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
    let CandidateOverride {
        isr_mask,
        lep_mask,
        sjet_mask,
    } = candidate;
    let full_jet_mask = (1u64 << nj) - 1;
    let lep_limit = 1u64 << nl;
    let n_s = isr_mask.count_ones();

    let message = if isr_mask >= full_jet_mask {
        format!("isr_mask {isr_mask} is invalid for Njet={nj} (must be < {full_jet_mask} so at least 1 jet stays in ISR)")
    } else if lep_mask >= lep_limit {
        format!("lep_mask {lep_mask} is out of range for Nlep={nl} (must be < {lep_limit})")
    } else if sjet_mask >= 1u64 << n_s {
        let sjet_limit = 1u64 << n_s;
        format!("sjet_mask {sjet_mask} is out of range for Njet_S={n_s} (must be < {sjet_limit})")
    } else {
        return Ok(());
    };
    Err(RjrError::InvalidOverride { message })
}

fn build_input_objects(
    raw: &[FourVector],
    normalized: &[FourVector],
    btags: &[bool],
) -> Vec<InputObject> {
    raw.iter()
        .zip(normalized)
        .enumerate()
        .map(|(index, (&raw, &normalized))| InputObject {
            index,
            is_btag: btags.get(index) == Some(&true),
            raw,
            normalized,
            pt: raw.pt(),
            eta: raw.eta(),
            phi: raw.phi(),
            m: raw.m(),
        })
        .collect()
}

/// Outer candidate ordered by rank: `(outer_metric, isr_mask)`, best first.
struct Ranked(Candidate);

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .outer_metric
            .total_cmp(&other.0.outer_metric)
            .then_with(|| self.0.partition.s_jets.cmp(&other.0.partition.s_jets))
    }
}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ranked {}

/// Outcome of the Phase 1 search: the winner and the candidates to report with their ranks.
struct RankedSearch {
    winner: Candidate,
    reported: Vec<(usize, Candidate)>,
}

/// Runs the full search, keeping the best `max_candidates` in a bounded heap. The candidate
/// with jet split `required_split` (or the winner, if nothing else is kept) is always reported.
fn search_ranked(
    tables: &SearchTables,
    met: Vec3,
    max_candidates: Option<usize>,
    required_split: Option<usize>,
) -> RankedSearch {
    let capacity = max_candidates.unwrap_or(usize::MAX);
    let required = required_split.map(|s_jets| Ranked(tables.evaluate_split(s_jets, met)));
    let mut better_than_required = 0;
    let mut kept = BinaryHeap::new();
    let winner = tables.search(met, |&candidate| {
        let candidate = Ranked(candidate);
        if required.as_ref().is_some_and(|r| candidate < *r) {
            better_than_required += 1;
        }
        kept.push(candidate);
        if kept.len() > capacity {
            kept.pop(); // the worst candidate
        }
    });

    let mut reported: Vec<(usize, Candidate)> = kept
        .into_sorted_vec()
        .into_iter()
        .map(|ranked| ranked.0)
        .enumerate()
        .collect();
    match required {
        Some(required) if better_than_required >= reported.len() => {
            reported.push((better_than_required, required.0));
        }
        None if reported.is_empty() => reported.push((0, winner)),
        _ => {}
    }
    RankedSearch { winner, reported }
}

fn build_candidate_systems(tables: &SearchTables, candidate: &Candidate) -> CandidateSystems {
    let Candidate { va, vb, inv, .. } = *candidate;
    let split = split_invisible_2body(inv, va, vb, 0.0, 0.0);
    let [ja, la, jb, lb] = tables.hemisphere_sums(candidate.partition);
    let isr = tables.isr_sum(candidate.partition);
    let s = va + vb + inv;
    let cm = isr + s;
    let x2a = va + split.inv_a;
    let x2b = vb + split.inv_b;
    CandidateSystems {
        cm,
        isr,
        s,
        i: inv,
        va,
        vb,
        ja,
        jb,
        la,
        lb,
        x1a: split.inv_a,
        x1b: split.inv_b,
        x2a,
        x2b,
        m_cm: cm.m(),
        m_isr: isr.m(),
        m_s: s.m(),
        m_i: inv.m(),
        m_va: va.m(),
        m_vb: vb.m(),
        m_x2a: x2a.m(),
        m_x2b: x2b.m(),
        split_branch: split.branch.into(),
    }
}

/// Every `(lep_mask, sjet_mask)` trial of the ISR/S jet split won by `best`.
fn build_inner_trials(tables: &SearchTables, best: &Candidate) -> Vec<InnerTrial> {
    let s_jets = best.partition.s_jets;
    let n_lep_masks = tables.lep_sums.len();
    let n_sjet_masks = 1 << s_jets.count_ones();
    let mut trials = Vec::with_capacity(n_lep_masks * n_sjet_masks);
    for b_leps in 0..n_lep_masks {
        let mut b_jets = 0;
        for sjet_mask in 0..n_sjet_masks {
            let partition = Partition {
                s_jets,
                b_jets,
                b_leps,
            };
            let [ja, la, jb, lb] = tables.hemisphere_sums(partition);
            let va = ja + la;
            let vb = jb + lb;
            let metric = va.m2() + vb.m2();
            trials.push(InnerTrial {
                lep_mask: b_leps as u64,
                sjet_mask: sjet_mask as u64,
                metric,
                delta_from_best: metric - best.inner_metric,
                is_inner_winner: partition == best.partition,
                m_va: va.m(),
                m_vb: vb.m(),
            });
            b_jets = next_subset(b_jets, s_jets);
        }
    }
    trials
}

fn build_phase1(
    tables: &SearchTables,
    search: &RankedSearch,
    selected: &Candidate,
    is_overridden: bool,
    include_inner_trials: bool,
) -> Phase1SearchSpace {
    let n_jets = tables.jets.len();
    let n_leps = tables.leptons.len();
    let winner = &search.winner;

    let build_candidate = |&(rank, best): &(usize, Candidate)| {
        // The selected split reports the hemispheres actually used, which an override may have
        // forced; its rank and inner trials still refer to its natural best assignment.
        let is_selected = best.partition.s_jets == selected.partition.s_jets;
        let shown = if is_selected { selected } else { &best };
        let partition = shown.partition;
        let is_winner = partition.s_jets == winner.partition.s_jets;
        OuterCandidate {
            isr_mask: partition.s_jets as u64,
            best_lep_mask: partition.b_leps as u64,
            best_sjet_mask: partition.sjet_mask(),
            outer_metric: shown.outer_metric,
            inner_metric: shown.inner_metric,
            delta_outer_from_winner: shown.outer_metric - winner.outer_metric,
            m_i: shown.m_i,
            rank,
            is_winner,
            tied_with_winner: !is_winner && shown.outer_metric == winner.outer_metric,
            jet_side: (0..n_jets).map(|i| partition.jet_side(i)).collect(),
            lep_side: (0..n_leps).map(|i| partition.lepton_side(i)).collect(),
            systems: build_candidate_systems(tables, shown),
            inner_trials: include_inner_trials.then(|| build_inner_trials(tables, &best)),
        }
    };

    Phase1SearchSpace {
        total_isr_candidates: tables.jet_sums.len() - 1,
        total_inner_trials: search_trials(n_jets, n_leps) as usize,
        winner_isr_mask: winner.partition.s_jets as u64,
        winner_lep_mask: winner.partition.b_leps as u64,
        winner_sjet_mask: winner.partition.sjet_mask(),
        winner_outer_metric: winner.outer_metric,
        selected_isr_mask: selected.partition.s_jets as u64,
        selected_lep_mask: selected.partition.b_leps as u64,
        selected_sjet_mask: selected.partition.sjet_mask(),
        is_overridden,
        candidates: search.reported.iter().map(build_candidate).collect(),
    }
}

fn build_phase2(
    tables: &SearchTables,
    selected: &Candidate,
    split: &SplitInvisible2BodyResult,
) -> Phase2InvisibleSplit {
    let visible = tables.jet_sums[selected.partition.s_jets] + tables.all_leptons();
    Phase2InvisibleSplit {
        split_branch: split.branch.into(),
        m_i: selected.m_i,
        y_v: visible.rapidity(),
        beta_cm: split.beta_cm,
        beta_inv: split.beta_inv,
        beta_vis: split.beta_vis,
        split_axis_u: split.split_axis_u,
        p_inv_star: split.p_inv_star,
        i_lab: selected.inv,
        x1a_lab: split.inv_a,
        x1b_lab: split.inv_b,
    }
}

/// Name and kind of every static frame, indexed by [`frame_idx`].
const STATIC_FRAMES: [(&str, FrameNodeKind); frame_idx::COUNT] = [
    ("LAB", FrameNodeKind::Lab),
    ("CM", FrameNodeKind::Decay),
    ("S", FrameNodeKind::Decay),
    ("ISR", FrameNodeKind::VisibleLeaf),
    ("X2a", FrameNodeKind::Decay),
    ("X2b", FrameNodeKind::Decay),
    ("sJa", FrameNodeKind::SelfAssembling),
    ("sLa", FrameNodeKind::SelfAssembling),
    ("X1a", FrameNodeKind::InvisibleLeaf),
    ("sJb", FrameNodeKind::SelfAssembling),
    ("sLb", FrameNodeKind::SelfAssembling),
    ("X1b", FrameNodeKind::InvisibleLeaf),
    ("Ja", FrameNodeKind::VisibleLeaf),
    ("La", FrameNodeKind::VisibleLeaf),
    ("Jb", FrameNodeKind::VisibleLeaf),
    ("Lb", FrameNodeKind::VisibleLeaf),
];

/// Appends a node, registers it with its parent, and returns its ID.
fn push_node(
    nodes: &mut Vec<FrameNode>,
    name: String,
    kind: FrameNodeKind,
    parent: Option<usize>,
    state: &FrameState,
    source_object: Option<SourceObjectRef>,
) -> usize {
    let id = nodes.len();
    if let Some(parent) = parent {
        nodes[parent].children.push(id);
    }
    nodes.push(FrameNode {
        id,
        name,
        kind,
        parent,
        children: Vec::new(),
        production_frame: parent,
        p_in_production_frame: state.in_parent,
        p_in_lab: state.in_lab,
        boost_from_parent: state.boost,
        gamma_from_parent: gamma_from_beta(state.boost),
        source_object,
        is_analysis_leaf: matches!(
            kind,
            FrameNodeKind::InvisibleLeaf | FrameNodeKind::AssembledLeaf
        ) || id == frame_idx::ISR,
    });
    id
}

/// Appends the frames assembled inside the self-assembling frame `root`. `inputs` maps each
/// element of its group to an input jet or lepton index.
fn push_assembled_nodes(
    nodes: &mut Vec<FrameNode>,
    root: usize,
    frames: &[AssembledFrame],
    object_kind: ObjectKind,
    inputs: &[usize],
) {
    let (prefix, _) = STATIC_FRAMES[root];
    let tag = match object_kind {
        ObjectKind::Jet => 'j',
        ObjectKind::Lepton => 'l',
    };
    let first_id = nodes.len();
    let mut n_decays = 0;
    for frame in frames {
        let parent = frame.parent.map_or(root, |position| first_id + position);
        let (name, kind, source) = if let Some(element) = frame.element {
            let index = inputs[element];
            let source = SourceObjectRef {
                kind: object_kind,
                index,
            };
            let name = format!("{prefix}_{tag}{index}");
            (name, FrameNodeKind::AssembledLeaf, Some(source))
        } else {
            let name = format!("{prefix}_d{n_decays}");
            n_decays += 1;
            (name, FrameNodeKind::AssembledDecay, None)
        };
        push_node(nodes, name, kind, Some(parent), &frame.state, source);
    }
}

fn push_depth_first(nodes: &[FrameNode], id: usize, order: &mut Vec<usize>) {
    order.push(id);
    for &child in &nodes[id].children {
        push_depth_first(nodes, child, order);
    }
}

fn build_phase3(tables: &SearchTables, partition: Partition, tree: &SolvedTree) -> Phase3FrameTree {
    let mut nodes = Vec::with_capacity(frame_idx::COUNT + 16);
    for (frame, (name, kind)) in STATIC_FRAMES.into_iter().enumerate() {
        let state = &tree.frames[frame];
        push_node(
            &mut nodes,
            name.to_string(),
            kind,
            parent_of(frame),
            state,
            None,
        );
    }

    let jets_on = |side: ObjectSide| -> Vec<usize> {
        (0..tables.jets.len())
            .filter(|&jet| partition.jet_side(jet) == side)
            .collect()
    };
    let leptons_on = |side: ObjectSide| -> Vec<usize> {
        (0..tables.leptons.len())
            .filter(|&lepton| partition.lepton_side(lepton) == side)
            .collect()
    };
    let (jet, lepton) = (ObjectKind::Jet, ObjectKind::Lepton);
    let (side_a, side_b) = (ObjectSide::SideA, ObjectSide::SideB);
    for (root, group, object_kind, inputs) in [
        (frame_idx::SJA, JETS_A, jet, jets_on(side_a)),
        (frame_idx::SLA, LEPS_A, lepton, leptons_on(side_a)),
        (frame_idx::SJB, JETS_B, jet, jets_on(side_b)),
        (frame_idx::SLB, LEPS_B, lepton, leptons_on(side_b)),
    ] {
        push_assembled_nodes(
            &mut nodes,
            root,
            &tree.assembled[group],
            object_kind,
            &inputs,
        );
    }

    let mut display_order = Vec::with_capacity(nodes.len());
    push_depth_first(&nodes, frame_idx::LAB, &mut display_order);

    let lab = |frame: usize| tree.frames[frame].in_lab;
    let raw_a_visible_mass = (lab(frame_idx::LA) + lab(frame_idx::JA)).m();
    let raw_b_visible_mass = (lab(frame_idx::LB) + lab(frame_idx::JB)).m();
    let b_side_is_a = raw_b_visible_mass > raw_a_visible_mass;
    let (raw_a_to, raw_b_to) = if b_side_is_a { ("b", "a") } else { ("a", "b") };

    Phase3FrameTree {
        nodes,
        display_order,
        b_side_is_a,
        raw_to_relabeled: SideRelabeling {
            b_side_is_a,
            raw_a_to: raw_a_to.to_string(),
            raw_b_to: raw_b_to.to_string(),
            raw_a_visible_mass,
            raw_b_visible_mass,
        },
    }
}

fn solve_traced_impl(
    input: EventInputRef<'_>,
    forced: Option<CandidateOverride>,
    options: TraceOptions,
) -> Result<EventTrace, RjrError> {
    let n_jets = input.jets.len();
    let n_leps = input.leptons.len();
    validate_input(input, options.max_trials.unwrap_or(DEFAULT_MAX_TRIALS))?;
    if let Some(forced) = forced {
        validate_override(forced, n_jets, n_leps)?;
    }

    let mut workspace = JetsLepsIsrWorkspace::new();
    workspace.reserve(n_jets, n_leps);
    workspace.tables.load(input.jets, input.leptons);
    let tables = &workspace.tables;

    let phase0_inputs = Phase0Inputs {
        jets: build_input_objects(input.jets, &tables.jets, input.jet_is_btag),
        leptons: build_input_objects(input.leptons, &tables.leptons, &[]),
        met: input.met,
        met_pt: input.met.perp(),
        met_phi: input.met.phi(),
    };

    let forced_split = forced.map(|c| c.isr_mask as usize);
    let search = search_ranked(
        tables,
        input.met,
        options.max_outer_candidates,
        forced_split,
    );
    let selected = match forced {
        Some(c) => {
            let partition = Partition::from_masks(c.isr_mask, c.lep_mask, c.sjet_mask);
            tables.evaluate(partition, input.met)
        }
        None => search.winner,
    };
    // Reject empty S (all jets in ISR and zero leptons) consistently with `jets_leps_isr::solve`.
    if selected.partition.s_jets == 0 && input.leptons.is_empty() {
        return Err(RjrError::invalid_input(
            "JetsLeps_ISR selected partition assigns no visible object to S (Njet_S == 0 and Nlep == 0)",
        ));
    }
    let phase1_search = build_phase1(
        tables,
        &search,
        &selected,
        forced.is_some(),
        options.include_inner_trials,
    );

    let mut output = JetsLepsIsrOutput::with_capacity(n_jets, n_leps);
    let (split, boosts) = workspace.reconstruct(input, &selected, true, &mut output);
    let JetsLepsIsrWorkspace { tables, tree } = &workspace;

    let BoostDiagnostics {
        axis_d,
        boost_vis,
        boost_inv,
        x2a_perp,
        x2b_perp,
        v_p_isr_cm,
        v_p_inv_cm,
    } = boosts;
    Ok(EventTrace {
        schema: TRACE_SCHEMA_VERSION.to_string(),
        phase0_inputs,
        phase1_search,
        phase2_invisible_split: build_phase2(tables, &selected, &split),
        phase3_frame_tree: build_phase3(tables, selected.partition, tree),
        phase4_observables: Phase4Observables {
            output,
            axis_d,
            boost_vis,
            boost_inv,
            x2a_perp,
            x2b_perp,
            v_p_isr_cm,
            v_p_inv_cm,
        },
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
