//! Fast, zero-allocation bit-exact solver for the `JetsLeps_ISR` Initial-State
//! Radiation (ISR) recoil Recursive Jigsaw Reconstruction tree (`CM -> ISR + S`).
//!
//! This module implements the exact frame topology, combinatoric/invisible jigsaw
//! rules, state-boundary normalizations, self-assembling subtrees, and observable
//! definitions of the `JetsLeps_ISR` recoil tree (C. Rogan, arXiv:1607.08307,
//! arXiv:1705.10733), numerically matching `RestFrames`.
//!
//! # Tree Topology (`JetsLeps_ISR`)
//!
//! ```text
//! LAB
//!  └── CM
//!       ├── ISR                       (Visible, COMB_J, >= 1 jet)
//!       └── S
//!            ├── X2a
//!            │    ├── sJa -> Ja       (SelfAssembling -> Visible, COMB_J, >= 0 jets)
//!            │    ├── sLa -> La       (SelfAssembling -> Visible, COMB_L, >= 0 leps)
//!            │    └── X1a             (Invisible, INV)
//!            └── X2b
//!                 ├── sJb -> Jb       (SelfAssembling -> Visible, COMB_J, >= 0 jets)
//!                 ├── sLb -> Lb       (SelfAssembling -> Visible, COMB_L, >= 0 leps)
//!                 └── X1b             (Invisible, INV)
//! ```

#[cfg(feature = "rayon")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::RjrError;
use crate::kernels::{split_invisible_2body, MinMassesSq2BodyBranch, SplitInvisible2BodyResult};
use crate::lorentz::{clamp_nonneg, FourVector, Vec3};

use super::search::{validate_btag_count, validate_components, Candidate, Partition, SearchTables};
use super::tree::SolvedTree;

pub use super::tree::frame_idx;
use frame_idx::{CM, ISR, JA, JB, LA, LAB, LB, S, SJA, SJB, SLA, SLB, X1A, X1B, X2A, X2B};

/// Maximum number of jets supported by the exhaustive combinatoric solver.
///
/// The inclusive ISR+hemisphere search evaluates $(3^{N_{\text{jet}}} - 2^{N_{\text{jet}}}) \cdot 2^{N_{\text{lep}}}$
/// inner combinations; capping at 20 prevents integer overflow in bitmask tables.
pub const MAX_JETS: usize = 20;

/// Maximum number of leptons supported by the exhaustive combinatoric solver.
pub const MAX_LEPTONS: usize = 20;

/// Default upper bound on total combinatoric inner trials ($2^{24} = 16\,777\,216$),
/// matching [`crate::engine::DEFAULT_MAX_COMBINATORIC_TRIALS`].
pub const DEFAULT_MAX_TRIALS: u128 = 16_777_216;

/// Which branch of `MinMassesSqInvJigsaw::AnalyzeEvent` (`MinMassesSqInvJigsaw.cc:121-186`) fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SplitBranch {
    /// Lab-frame degenerate branch (`|beta_cm| >= 1` or at least one visible hemisphere has `E <= 1e-6`):
    /// `X1a` receives all lab invisible momentum with mass 0, `X1b` is zero.
    BranchA,
    /// `S`-frame degenerate branch (`|beta_inv| >= 1` or `|beta_vis| >= 1` inside `S`):
    /// `X1a` receives all `S`-frame invisible momentum boosted back to lab, `X1b` is zero.
    BranchB,
    /// Normal back-to-back split in the invisible system rest frame along `unit(p_Va - p_Vb)`
    /// with magnitude `get_p(M_I, 0, 0)`, boosted back through `+beta_inv` and `+beta_cm`.
    BranchC,
}

impl From<MinMassesSq2BodyBranch> for SplitBranch {
    fn from(branch: MinMassesSq2BodyBranch) -> Self {
        match branch {
            MinMassesSq2BodyBranch::DegenerateCmOrEmpty => Self::BranchA,
            MinMassesSq2BodyBranch::DegenerateInvOrVis => Self::BranchB,
            MinMassesSq2BodyBranch::TwoBody => Self::BranchC,
        }
    }
}

/// Assignment side of a visible physics object in the `JetsLeps_ISR` combinatoric search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ObjectSide {
    /// Assigned to the initial-state radiation (`ISR`) frame.
    Isr,
    /// Assigned to hemisphere `a` (`Ja` or `La`).
    SideA,
    /// Assigned to hemisphere `b` (`Jb` or `Lb`).
    SideB,
}

/// Owned event inputs for the ISR-recoil RJR solvers (`JetsLeps_ISR`, `Leps_ISR`).
///
/// Objects should be sorted in descending $p_T$ order so insertion order
/// matches standard collider object ordering (insertion order controls tie-breaking
/// and floating-point summation order).
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventInput {
    /// Reconstructed jet four-vectors in lab Cartesian coordinates.
    pub jets: Vec<FourVector>,
    /// Optional medium-working-point b-tag flags aligned with `jets` (empty means all `false`).
    pub jet_is_btag: Vec<bool>,
    /// Reconstructed lepton four-vectors in lab Cartesian coordinates.
    pub leptons: Vec<FourVector>,
    /// Missing transverse momentum three-vector `(MET_x, MET_y, MET_z)` (typically `z = 0`).
    pub met: Vec3,
}

impl EventInput {
    /// Creates an `EventInput` from Cartesian four-vectors with no b-tag flags (all `false`).
    #[must_use]
    pub fn new(jets: Vec<FourVector>, leptons: Vec<FourVector>, met: Vec3) -> Self {
        Self {
            jets,
            jet_is_btag: Vec::new(),
            leptons,
            met,
        }
    }

    /// Creates an `EventInput` with explicit medium-WP b-tag flags per jet.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if `jet_is_btag` is non-empty and its length
    /// does not match `jets.len()`.
    pub fn with_btags(
        jets: Vec<FourVector>,
        jet_is_btag: Vec<bool>,
        leptons: Vec<FourVector>,
        met: Vec3,
    ) -> Result<Self, RjrError> {
        validate_btag_count(jet_is_btag.len(), jets.len())?;
        Ok(Self {
            jets,
            jet_is_btag,
            leptons,
            met,
        })
    }

    /// Constructs an `EventInput` from cylindrical `(pt, eta, phi, m)` slices and `(met_pt, met_phi)`.
    ///
    /// Uses [`FourVector::from_pt_eta_phi_m`] and [`Vec3::from_pt_phi`] matching ROOT's
    /// `TLorentzVector::SetPtEtaPhiM` and `TVector3::SetPtEtaPhi(pt, 0, phi)`.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if any jet or lepton coordinate slices differ in length.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pt_eta_phi_m(
        jet_pt: &[f64],
        jet_eta: &[f64],
        jet_phi: &[f64],
        jet_m: &[f64],
        lep_pt: &[f64],
        lep_eta: &[f64],
        lep_phi: &[f64],
        lep_m: &[f64],
        met_pt: f64,
        met_phi: f64,
    ) -> Result<Self, RjrError> {
        let jets = four_vectors_from_slices("jet", jet_pt, jet_eta, jet_phi, jet_m)?;
        let leptons = four_vectors_from_slices("lepton", lep_pt, lep_eta, lep_phi, lep_m)?;
        Ok(Self::new(jets, leptons, Vec3::from_pt_phi(met_pt, met_phi)))
    }

    /// Borrows this event as a zero-copy [`EventInputRef`].
    #[inline]
    #[must_use]
    pub fn as_ref(&self) -> EventInputRef<'_> {
        EventInputRef {
            jets: &self.jets,
            jet_is_btag: &self.jet_is_btag,
            leptons: &self.leptons,
            met: self.met,
        }
    }
}

fn four_vectors_from_slices(
    kind: &str,
    pt: &[f64],
    eta: &[f64],
    phi: &[f64],
    m: &[f64],
) -> Result<Vec<FourVector>, RjrError> {
    let n = pt.len();
    if eta.len() != n || phi.len() != n || m.len() != n {
        return Err(RjrError::shape_mismatch(format!(
            "{kind} coordinate slice lengths mismatch: pt={n}, eta={}, phi={}, m={}",
            eta.len(),
            phi.len(),
            m.len()
        )));
    }
    Ok((0..n)
        .map(|i| FourVector::from_pt_eta_phi_m(pt[i], eta[i], phi[i], m[i]))
        .collect())
}

/// Borrowed event input for zero-copy hot-path execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventInputRef<'a> {
    /// Reconstructed jet four-vectors in lab Cartesian coordinates.
    pub jets: &'a [FourVector],
    /// Optional medium-WP b-tag flags aligned with `jets` (empty means all `false`).
    pub jet_is_btag: &'a [bool],
    /// Reconstructed lepton four-vectors in lab Cartesian coordinates.
    pub leptons: &'a [FourVector],
    /// Missing transverse momentum three-vector `(MET_x, MET_y, MET_z)`.
    pub met: Vec3,
}

impl<'a> EventInputRef<'a> {
    /// Creates a borrowed input without b-tag flags.
    #[inline]
    #[must_use]
    pub const fn new(jets: &'a [FourVector], leptons: &'a [FourVector], met: Vec3) -> Self {
        Self {
            jets,
            jet_is_btag: &[],
            leptons,
            met,
        }
    }

    /// Creates a borrowed input with b-tag flags.
    #[inline]
    #[must_use]
    pub const fn with_btags(
        jets: &'a [FourVector],
        jet_is_btag: &'a [bool],
        leptons: &'a [FourVector],
        met: Vec3,
    ) -> Self {
        Self {
            jets,
            jet_is_btag,
            leptons,
            met,
        }
    }
}

observables! {
    /// Complete `t = 0` (`JetsLeps_ISR`) output covering primary and extended
    /// RJR kinematic observables of the `JetsLeps_ISR` decay tree.
    ///
    /// Note that certain ratio or mass-scale observables (such as `r_isr`, `r_isr_t`,
    /// `m_qv`, `gamma_v`, `gamma_t`, `gamma_cm0`, `gamma_perp_cm0`) can legitimately be
    /// `NaN` or non-finite on degenerate physical kinematics (for example, zero recoil
    /// momentum or slightly spacelike numerical sums matching upstream `RestFrames`).
    /// Call [`Self::all_finite`] to check whether every floating-point observable is finite.
    pub struct JetsLepsIsrOutput {
        // ---- Primary RJR kinematics ----
        /// Transverse momentum of `S` in `CM` via `S->GetTransverseFourVector(*CM).Vect().Mag()` (`PTISR`).
        pub pt_isr: f64,
        /// Projection of `(X1a + X1b)` onto `S` in `CM` divided by `|p_S(CM)|` (`RISR`).
        /// May be `NaN` if `|p_S(CM)| == 0`.
        pub r_isr: f64,
        /// Perpendicular-boosted parent mass estimator $\sqrt{(M_{X2a,\perp}^2 + M_{X2b,\perp}^2)/2}$ (`Mperp`).
        pub m_perp: f64,
        /// Inverse Lorentz-boost estimator $\gamma_\perp$ (`gammaT`).
        pub gamma_t: f64,
        /// Lab transverse momentum of `CM` (`PTCM`).
        pub pt_cm: f64,
        /// Lab longitudinal momentum of `CM` (`PzCM`).
        pub pz_cm: f64,
        /// Azimuthal angle in `CM` between `CM` boost and visible children (`dphiCMI`).
        pub dphi_cm_i: f64,
        /// Azimuthal difference in lab between visible `S` leaves and `ETMiss` (`dphiMET_V`).
        pub dphi_met_v: f64,
        /// Lab leptonic energy fraction $E_{\text{lep}} / (E_{\text{lep}} + E_{\text{jet},S})$ (`lephad_E_ratio`).
        pub lephad_e_ratio: f64,
        /// `true` if `Njet_S == 0` or the leading `S`-side jet has `pT < 45 GeV` (`leadSjet_Pt45`).
        pub lead_sjet_pt45: bool,
        /// `true` if raw side `b` had strictly larger visible mass than raw side `a` (`BSideIsA`),
        /// so stored `a` and `b` quantities have been swapped.
        pub b_side_is_a: bool,

        // ---- Object indices & multiplicities (post-BSideIsA relabeling) ----
        /// Indices of input jets assigned to `ISR` (`index_jet_ISR`).
        pub index_jet_isr: Vec<usize>,
        /// Indices of input jets assigned to `S` (`index_jet_S`).
        pub index_jet_s: Vec<usize>,
        /// Indices of input jets assigned to relabeled hemisphere `a` (`index_jet_a`).
        pub index_jet_a: Vec<usize>,
        /// Indices of input jets assigned to relabeled hemisphere `b` (`index_jet_b`).
        pub index_jet_b: Vec<usize>,
        /// Indices of input leptons assigned to `S` (`index_lep_S`, always `0..Nlep`).
        pub index_lep_s: Vec<usize>,
        /// Indices of input leptons assigned to relabeled hemisphere `a` (`index_lep_a`).
        pub index_lep_a: Vec<usize>,
        /// Indices of input leptons assigned to relabeled hemisphere `b` (`index_lep_b`).
        pub index_lep_b: Vec<usize>,

        /// Number of jets assigned to `ISR` (`Njet_ISR`).
        pub n_jet_isr: usize,
        /// Number of jets assigned to `S` (`Njet_S`).
        pub n_jet_s: usize,
        /// Number of jets assigned to relabeled hemisphere `a` (`Njet_a`).
        pub n_jet_a: usize,
        /// Number of jets assigned to relabeled hemisphere `b` (`Njet_b`).
        pub n_jet_b: usize,
        /// Number of medium b-tagged jets assigned to `ISR` (`Nbjet_ISR`).
        pub n_bjet_isr: usize,
        /// Number of medium b-tagged jets assigned to `S` (`Nbjet_S`).
        pub n_bjet_s: usize,
        /// Number of medium b-tagged jets assigned to relabeled hemisphere `a` (`Nbjet_a`).
        pub n_bjet_a: usize,
        /// Number of medium b-tagged jets assigned to relabeled hemisphere `b` (`Nbjet_b`).
        pub n_bjet_b: usize,
        /// Number of leptons assigned to `S` (`Nlep_S`).
        pub n_lep_s: usize,
        /// Number of leptons assigned to relabeled hemisphere `a` (`Nlep_a`).
        pub n_lep_a: usize,
        /// Number of leptons assigned to relabeled hemisphere `b` (`Nlep_b`).
        pub n_lep_b: usize,

        // ---- Extended t = 0 observables ----
        /// Lab pseudorapidity of `CM` (`EtaCM`).
        pub eta_cm: f64,
        /// Lab azimuth of `CM` (`PhiCM`).
        pub phi_cm: f64,
        /// Lab invariant mass of `CM` (`MCM`).
        pub m_cm: f64,
        /// Cosine decay angle of `CM` (`cosCM`).
        pub cos_cm: f64,
        /// Transverse decay angle of `CM` (`dphiCM`).
        pub dphi_cm: f64,
        /// Momentum magnitude of `S` in `CM` (`PS`).
        pub p_s: f64,
        /// Invariant mass of `S` (`MS`).
        pub m_s: f64,
        /// Cosine decay angle of `S` (`cosS`).
        pub cos_s: f64,
        /// Transverse decay angle of `S` (`dphiS`).
        pub dphi_s: f64,
        /// Azimuthal angle between `S` boost and `S` visible children (`dphiSI`).
        pub dphi_si: f64,
        /// Lab transverse momentum of `S` (`PTS`).
        pub pt_s: f64,
        /// Lab pseudorapidity of `S` (`EtaS`).
        pub eta_s: f64,
        /// Lab azimuth of `S` (`PhiS`).
        pub phi_s: f64,
        /// Lab longitudinal momentum of `S` (`PzS`).
        pub pz_s: f64,
        /// Reconstructed mass of relabeled hemisphere parent `X2a` (`MX2a`).
        pub m_x2a: f64,
        /// Reconstructed mass of relabeled hemisphere parent `X2b` (`MX2b`).
        pub m_x2b: f64,
        /// Invariant mass of all visible leaves in `S` (`MV`).
        pub m_v: f64,
        /// Invariant mass of visible leaves in relabeled hemisphere `a` (`MVa`).
        pub m_va: f64,
        /// Invariant mass of visible leaves in relabeled hemisphere `b` (`MVb`).
        pub m_vb: f64,
        /// Mass of relabeled jet frame `Ja` (`MJa`).
        pub m_ja: f64,
        /// Mass of relabeled jet frame `Jb` (`MJb`).
        pub m_jb: f64,
        /// Mass of relabeled lepton frame `La` (`MLa`).
        pub m_la: f64,
        /// Mass of relabeled lepton frame `Lb` (`MLb`).
        pub m_lb: f64,
        /// `sJa->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosJa`).
        pub cos_ja: f64,
        /// `sJb->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosJb`).
        pub cos_jb: f64,
        /// `sLa->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosLa`).
        pub cos_la: f64,
        /// `sLb->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosLb`).
        pub cos_lb: f64,
        /// 3-momentum magnitude of `S` in `CM` (`PISR`).
        pub p_isr: f64,
        /// Mass of `ISR` frame (`MISR`).
        pub m_isr: f64,
        /// Transverse ISR ratio (`RISRT`). May be `NaN` if transverse recoil is zero.
        pub r_isr_t: f64,
        /// Momentum magnitude of `X2a` in `S` (`PX2`).
        pub p_x2: f64,
        /// Momentum magnitude of parallel-boost-removed `X2a` (`PX2_BoostT`).
        pub p_x2_boost_t: f64,
        /// Parallel-boost-removed mass of relabeled `X2a` (`MX2a_BoostT`).
        pub m_x2a_boost_t: f64,
        /// Parallel-boost-removed mass of relabeled `X2b` (`MX2b_BoostT`).
        pub m_x2b_boost_t: f64,
        /// Massless CM-perpendicular total mass (`MSperpCM0`).
        pub m_s_perp_cm0: f64,
        /// Massless CM-perpendicular relabeled `a` mass (`MaPerpCM0`).
        pub m_a_perp_cm0: f64,
        /// Massless CM-perpendicular relabeled `b` mass (`MbPerpCM0`).
        pub m_b_perp_cm0: f64,
        /// Quadratic mean $\sqrt{(M_{a,\perp,0}^2 + M_{b,\perp,0}^2)/2}$ (`MQperpCM0`).
        pub m_q_perp_cm0: f64,
        /// $2 M_{Q,\perp,0} / M_{S,\perp,0}$ (`gammaPerpCM0`).
        pub gamma_perp_cm0: f64,
        /// Massless CM total mass (`MSCM0`).
        pub m_s_cm0: f64,
        /// Massless CM relabeled `a` mass (`MaCM0`).
        pub m_a_cm0: f64,
        /// Massless CM relabeled `b` mass (`MbCM0`).
        pub m_b_cm0: f64,
        /// Quadratic mean $\sqrt{(M_{a,0}^2 + M_{b,0}^2)/2}$ (`MQCM0`).
        pub m_q_cm0: f64,
        /// $2 M_{Q,0} / M_{S,0}$ (`gammaCM0`).
        pub gamma_cm0: f64,
        /// Visible quadratic mass $\sqrt{(M(J_a+L_a)^2 + M(J_b+L_b)^2)/2}$ (`MQV`).
        /// May be `NaN` if a massless single-object hemisphere has slightly negative numerical `m2()`.
        pub m_qv: f64,
        /// $2 M_{QV} / M_{S,\text{CM}0}$ (`gammaV`). May be `NaN` whenever `m_qv` is `NaN` or `m_s_cm0 == 0`.
        pub gamma_v: f64,
        /// `S->GetCosDecayAngle()` (`CosDecayAngle_S`).
        pub cos_decay_angle_s: f64,
        /// `X2a->GetCosDecayAngle()` after `BSideIsA` swap (`CosDecayAngle_Pa`).
        pub cos_decay_angle_pa: f64,
        /// `X2b->GetCosDecayAngle()` after `BSideIsA` swap (`CosDecayAngle_Pb`).
        pub cos_decay_angle_pb: f64,
        /// Lab total lepton energy $\sum_\ell E_\ell^{\text{lab}}$ (`E_lep_lab`).
        pub e_lep_lab: f64,
        /// Lab total `S`-system jet energy $\sum_{j \in S} E_j^{\text{lab}}$ (`E_had_lab`).
        pub e_had_lab: f64,
        /// Total lepton energy in the `S` rest frame `(La + Lb)_S.E` (`EL`).
        pub e_l: f64,
        /// Total `S`-jet energy in the `S` rest frame `(Ja + Jb)_S.E` (`EJ`).
        pub e_j: f64,
        /// Total lepton energy in the parallel-boost-removed `S` frame (`EL_BoostT`).
        pub e_l_boost_t: f64,
        /// Total `S`-jet energy in the parallel-boost-removed `S` frame (`EJ_BoostT`).
        pub e_j_boost_t: f64,
    }
}

impl JetsLepsIsrOutput {
    /// Creates an output buffer with pre-reserved capacity for object index vectors,
    /// suitable for zero-allocation repeated solves with [`JetsLepsIsrSolver::solve_into`].
    #[must_use]
    pub fn with_capacity(max_jets: usize, max_leps: usize) -> Self {
        Self {
            index_jet_isr: Vec::with_capacity(max_jets),
            index_jet_s: Vec::with_capacity(max_jets),
            index_jet_a: Vec::with_capacity(max_jets),
            index_jet_b: Vec::with_capacity(max_jets),
            index_lep_s: Vec::with_capacity(max_leps),
            index_lep_a: Vec::with_capacity(max_leps),
            index_lep_b: Vec::with_capacity(max_leps),
            ..Self::default()
        }
    }
}

/// Reusable scratch buffers for zero-allocation repeated solves of `JetsLeps_ISR`.
#[derive(Debug, Default, Clone)]
pub struct JetsLepsIsrWorkspace {
    pub(super) tables: SearchTables,
    pub(super) tree: SolvedTree,
}

impl JetsLepsIsrWorkspace {
    /// Creates an empty workspace with no upfront heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates all internal scratch buffers for events up to `(max_jets, max_leps)`
    /// (clamped to [`MAX_JETS`]/[`MAX_LEPTONS`]), ensuring zero heap allocations on every
    /// subsequent solve within those multiplicities regardless of hemisphere partition.
    pub fn reserve(&mut self, max_jets: usize, max_leps: usize) {
        let n_jets = max_jets.min(MAX_JETS);
        let n_leps = max_leps.min(MAX_LEPTONS);
        self.tables.reserve(n_jets, n_leps);
        self.tree.reserve(n_jets, n_leps);
    }

    /// Runs `InvSplit` on `candidate`, reconstructs its frame tree, and fills `out`.
    pub(super) fn reconstruct(
        &mut self,
        input: EventInputRef<'_>,
        candidate: &Candidate,
        record_assembly: bool,
        out: &mut JetsLepsIsrOutput,
    ) -> (SplitInvisible2BodyResult, BoostDiagnostics) {
        let Self { tables, tree } = self;
        let partition = candidate.partition;
        let split = split_invisible_2body(candidate.inv, candidate.va, candidate.vb, 0.0, 0.0);
        tree.load(tables, partition, [split.inv_a, split.inv_b]);

        // `InitializeGroupStates` visits visible groups, then invisible ones, depth first.
        let [ja, la, jb, lb] = tables.hemisphere_sums(partition);
        let p_cm = ja + la + jb + lb + tables.isr_sum(partition) + split.inv_a + split.inv_b;
        tree.reconstruct(p_cm, record_assembly);
        (split, fill_observables(input, partition, tree, out))
    }
}

/// Fast, reusable solver for the `JetsLeps_ISR` ISR-recoil RJR tree.
#[derive(Debug, Clone)]
pub struct JetsLepsIsrSolver {
    workspace: JetsLepsIsrWorkspace,
    max_trials: u128,
}

impl Default for JetsLepsIsrSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl JetsLepsIsrSolver {
    /// Constructs a new `JetsLepsIsrSolver` with an internal reusable workspace
    /// and the default trial cap ([`DEFAULT_MAX_TRIALS`]).
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_trials(DEFAULT_MAX_TRIALS)
    }

    /// Constructs a new `JetsLepsIsrSolver` with a custom upper bound on total
    /// combinatoric inner trials `(3^Njet - 2^Njet) * 2^Nlep`.
    #[must_use]
    pub fn with_max_trials(max_trials: u128) -> Self {
        Self {
            workspace: JetsLepsIsrWorkspace::new(),
            max_trials,
        }
    }

    /// Updates the upper bound on total combinatoric inner trials allowed per event.
    pub fn set_max_trials(&mut self, max_trials: u128) {
        self.max_trials = max_trials;
    }

    /// Returns the configured upper bound on total combinatoric inner trials per event.
    #[must_use]
    pub const fn max_trials(&self) -> u128 {
        self.max_trials
    }

    /// Pre-allocates internal scratch buffers for events up to `(max_jets, max_leps)`.
    pub fn reserve(&mut self, max_jets: usize, max_leps: usize) {
        self.workspace.reserve(max_jets, max_leps);
    }

    /// Solves one owned [`EventInput`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] if `jets` is empty, multiplicities exceed
    /// [`MAX_JETS`]/[`MAX_LEPTONS`] or [`Self::max_trials`], any component is non-finite or
    /// overflows kinematic limits, or the winning partition leaves `S` with zero visible objects;
    /// returns [`RjrError::ShapeMismatch`] if `jet_is_btag` has an invalid length.
    pub fn solve(&mut self, input: &EventInput) -> Result<JetsLepsIsrOutput, RjrError> {
        self.solve_ref(input.as_ref())
    }

    /// Solves one borrowed [`EventInputRef`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs
    /// or when the winning partition assigns zero visible objects to `S`.
    pub fn solve_ref(&mut self, input: EventInputRef<'_>) -> Result<JetsLepsIsrOutput, RjrError> {
        let mut out = JetsLepsIsrOutput::with_capacity(input.jets.len(), input.leptons.len());
        self.solve_ref_into(input, &mut out)?;
        Ok(out)
    }

    /// Solves one owned [`EventInput`] into a caller-provided `out` buffer with zero
    /// per-event heap allocations once both solver workspace and `out` are warmed.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs
    /// or when the winning partition assigns zero visible objects to `S`.
    pub fn solve_into(
        &mut self,
        input: &EventInput,
        out: &mut JetsLepsIsrOutput,
    ) -> Result<(), RjrError> {
        self.solve_ref_into(input.as_ref(), out)
    }

    /// Solves one borrowed [`EventInputRef`] into a caller-provided `out` buffer with zero
    /// per-event heap allocations once both solver workspace and `out` are warmed.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs
    /// or when the winning partition assigns zero visible objects to `S`.
    pub fn solve_ref_into(
        &mut self,
        input: EventInputRef<'_>,
        out: &mut JetsLepsIsrOutput,
    ) -> Result<(), RjrError> {
        if !self.solve_ref_into_opt(input, out)? {
            return Err(RjrError::invalid_input(
                "JetsLeps_ISR winning partition assigns no visible object to S (Njet_S == 0 and Nlep == 0)",
            ));
        }
        Ok(())
    }

    /// Solves one borrowed [`EventInputRef`] into `out`, returning `Ok(false)` instead of an
    /// error when the winning partition assigns zero visible objects to `S`
    /// (`index_jet_s.is_empty() && input.leptons.is_empty()`).
    ///
    /// When `Ok(true)` is returned, every field of `out` has been populated in place without
    /// heap allocation (once warmed). When `Ok(false)` is returned, `out` is left unmodified.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
    pub fn solve_ref_into_opt(
        &mut self,
        input: EventInputRef<'_>,
        out: &mut JetsLepsIsrOutput,
    ) -> Result<bool, RjrError> {
        validate_input(input, self.max_trials)?;
        self.workspace
            .reserve(input.jets.len(), input.leptons.len());
        self.workspace.tables.load(input.jets, input.leptons);
        let winner = self.workspace.tables.search(input.met, |_| {});
        // An empty S would leave `lephad_e_ratio = 0/0` and a spurious `r_isr = 1.0`.
        if winner.partition.s_jets == 0 && input.leptons.is_empty() {
            return Ok(false);
        }
        self.workspace.reconstruct(input, &winner, false, out);
        Ok(true)
    }

    /// Borrows the underlying reusable workspace.
    #[must_use]
    pub fn workspace(&self) -> &JetsLepsIsrWorkspace {
        &self.workspace
    }
}

/// Solves a single `JetsLeps_ISR` (`t = 0`) event.
///
/// For repeated calls over many events, prefer [`JetsLepsIsrSolver`] (or [`JetsLepsIsrSolver::solve_into`])
/// or [`solve_batch`] to reuse workspace buffers without per-event allocations.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs
/// or when the winning partition assigns zero visible objects to `S`.
pub fn solve(input: &EventInput) -> Result<JetsLepsIsrOutput, RjrError> {
    JetsLepsIsrSolver::new().solve(input)
}

/// Solves a single borrowed `JetsLeps_ISR` (`t = 0`) event.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs
/// or when the winning partition assigns zero visible objects to `S`.
pub fn solve_ref(input: EventInputRef<'_>) -> Result<JetsLepsIsrOutput, RjrError> {
    JetsLepsIsrSolver::new().solve_ref(input)
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events sequentially, reusing one workspace.
///
/// # Errors
/// Returns the error for the first failing event, annotated with its zero-based index via
/// [`RjrError::in_event`].
pub fn solve_batch(inputs: &[EventInput]) -> Result<Vec<JetsLepsIsrOutput>, RjrError> {
    let mut outputs = Vec::with_capacity(inputs.len());
    for result in solve_events(inputs) {
        outputs.push(result?);
    }
    Ok(outputs)
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events sequentially without aborting on bad events.
///
/// Every `Err` element carries its zero-based event index via [`RjrError::in_event`].
#[must_use]
pub fn solve_batch_lenient(inputs: &[EventInput]) -> Vec<Result<JetsLepsIsrOutput, RjrError>> {
    solve_events(inputs).collect()
}

fn solve_events(
    inputs: &[EventInput],
) -> impl Iterator<Item = Result<JetsLepsIsrOutput, RjrError>> + '_ {
    let mut solver = JetsLepsIsrSolver::new();
    inputs
        .iter()
        .enumerate()
        .map(move |(event, input)| solver.solve(input).map_err(|e| e.in_event(event)))
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events in parallel using Rayon,
/// reusing one [`JetsLepsIsrSolver`] per worker task.
///
/// Error reporting is **deterministic**: if multiple events fail, the error for the
/// lowest failing event index is always returned, annotated via [`RjrError::in_event`].
///
/// # Errors
/// Returns the lowest-index failing event's error annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_batch_par(inputs: &[EventInput]) -> Result<Vec<JetsLepsIsrOutput>, RjrError> {
    solve_batch_par_lenient(inputs).into_iter().collect()
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events in parallel using Rayon without aborting
/// on bad events.
///
/// Every `Err` element carries its zero-based event index via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
#[must_use]
pub fn solve_batch_par_lenient(inputs: &[EventInput]) -> Vec<Result<JetsLepsIsrOutput, RjrError>> {
    inputs
        .par_iter()
        .enumerate()
        .map_init(JetsLepsIsrSolver::new, |solver, (event, input)| {
            solver.solve(input).map_err(|e| e.in_event(event))
        })
        .collect()
}

/// Exact number of inner combinatoric trials `(3^nj - 2^nj) * 2^nl` for `JetsLeps_ISR`.
/// Cannot overflow `u128` for `nj <= MAX_JETS` and `nl <= MAX_LEPTONS`.
pub(super) fn search_trials(nj: usize, nl: usize) -> u128 {
    (3u128.pow(nj as u32) - 2u128.pow(nj as u32)) << nl
}

pub(super) fn validate_input(input: EventInputRef<'_>, max_trials: u128) -> Result<(), RjrError> {
    let nj = input.jets.len();
    let nl = input.leptons.len();
    if nj == 0 {
        return Err(RjrError::invalid_input(
            "JetsLeps_ISR (t=0) requires at least 1 jet (Njet >= 1)",
        ));
    }
    if nj > MAX_JETS {
        return Err(RjrError::invalid_input(format!(
            "JetsLeps_ISR jet count {nj} exceeds MAX_JETS ({MAX_JETS})"
        )));
    }
    if nl > MAX_LEPTONS {
        return Err(RjrError::invalid_input(format!(
            "JetsLeps_ISR lepton count {nl} exceeds MAX_LEPTONS ({MAX_LEPTONS})"
        )));
    }
    let trials = search_trials(nj, nl);
    if trials > max_trials {
        return Err(RjrError::invalid_input(format!(
            "JetsLeps_ISR combinatoric trial count {trials} for {nj} jets and {nl} leptons exceeds max_trials ({max_trials})"
        )));
    }
    validate_components(input)
}

/// Intermediate vectors of the parallel-boost removal, reported in Phase 4 of the trace.
#[derive(Debug, Clone, Copy)]
pub(super) struct BoostDiagnostics {
    pub axis_d: Vec3,
    pub boost_vis: Vec3,
    pub boost_inv: Vec3,
    pub x2a_perp: FourVector,
    pub x2b_perp: FourVector,
    pub v_p_isr_cm: Vec3,
    pub v_p_inv_cm: Vec3,
}

/// Computes every `t = 0` observable from the reconstructed tree, reusing the index buffers of
/// `out`. Side `a`/`b` observables are swapped when raw side `b` is the heavier one.
fn fill_observables(
    input: EventInputRef<'_>,
    partition: Partition,
    tree: &SolvedTree,
    out: &mut JetsLepsIsrOutput,
) -> BoostDiagnostics {
    let lab = |frame: usize| tree.frames[frame].in_lab;
    let mass = |frame: usize| tree.frames[frame].in_parent.m();

    let b_side_is_a = (lab(LB) + lab(JB)).m() > (lab(LA) + lab(JA)).m();
    let relabel = |a: f64, b: f64| if b_side_is_a { (b, a) } else { (a, b) };
    out.b_side_is_a = b_side_is_a;
    fill_object_assignment(input, partition, out);

    let mut e_lep = 0.0;
    for lepton in input.leptons {
        e_lep += lepton.e;
    }
    let mut e_had = 0.0;
    for &jet in &out.index_jet_s {
        e_had += input.jets[jet].e;
    }
    out.e_lep_lab = e_lep;
    out.e_had_lab = e_had;
    out.lephad_e_ratio = e_lep / (e_lep + e_had);
    out.lead_sjet_pt45 = match out.index_jet_s.first() {
        Some(&leading) => input.jets[leading].pt() < 45.0,
        None => true,
    };

    // CM and S in the lab, and their decay angles.
    let s_vis = tree.visible_in_lab(0..4);
    out.pt_cm = lab(CM).pt();
    out.eta_cm = lab(CM).eta();
    out.phi_cm = lab(CM).phi();
    out.pz_cm = lab(CM).pz;
    out.m_cm = lab(CM).m();
    out.cos_cm = tree.cos_decay_angle(CM, S);
    out.dphi_cm = tree.delta_phi_decay_angle(CM, S);
    out.dphi_cm_i = tree.delta_phi_boost_visible(CM, s_vis + lab(ISR));

    out.pt_s = lab(S).pt();
    out.eta_s = lab(S).eta();
    out.phi_s = lab(S).phi();
    out.pz_s = lab(S).pz;
    out.m_s = mass(S);
    out.cos_s = tree.cos_decay_angle(S, X2A);
    out.dphi_s = tree.delta_phi_decay_angle(S, X2A);
    out.dphi_si = tree.delta_phi_boost_visible(S, s_vis);
    out.dphi_met_v = s_vis.vect().delta_phi(input.met);
    out.cos_decay_angle_s = out.cos_s;

    // Hemisphere masses and decay angles.
    out.m_v = s_vis.m();
    (out.m_va, out.m_vb) = relabel(tree.visible_in_lab(0..2).m(), tree.visible_in_lab(2..4).m());
    (out.m_x2a, out.m_x2b) = relabel(mass(X2A), mass(X2B));
    (out.m_ja, out.m_jb) = relabel(mass(JA), mass(JB));
    (out.m_la, out.m_lb) = relabel(mass(LA), mass(LB));
    (out.cos_ja, out.cos_jb) = relabel(
        tree.cos_decay_angle(SJA, LAB),
        tree.cos_decay_angle(SJB, LAB),
    );
    (out.cos_la, out.cos_lb) = relabel(
        tree.cos_decay_angle(SLA, LAB),
        tree.cos_decay_angle(SLB, LAB),
    );
    (out.cos_decay_angle_pa, out.cos_decay_angle_pb) = relabel(
        tree.cos_decay_angle(X2A, SJA),
        tree.cos_decay_angle(X2B, SJB),
    );

    // ISR recoil scale and the invisible projection onto it.
    let invisible_cm = tree.four_vector_in(X1A, CM) + tree.four_vector_in(X1B, CM);
    let v_p_isr = tree.four_vector_in(S, CM).vect();
    let v_p_inv = invisible_cm.vect();
    out.p_s = v_p_isr.mag();
    out.p_isr = out.p_s;
    out.m_isr = mass(ISR);
    out.r_isr = recoil_fraction(v_p_inv, v_p_isr);

    let v_pt_isr = tree.transverse_four_vector_in(S, CM).vect();
    let invisible_pt =
        tree.transverse_four_vector_in(X1A, CM) + tree.transverse_four_vector_in(X1B, CM);
    out.pt_isr = v_pt_isr.mag();
    out.r_isr_t = recoil_fraction(invisible_pt.vect(), v_pt_isr);

    // Mperp and gammaT: visible and invisible children in S after removing the boost along the
    // recoil axis.
    const LEAVES: [usize; 6] = [JA, LA, X1A, JB, LB, X1B];
    let [ja, la, ia, jb, lb, ib] = LEAVES.map(|leaf| tree.four_vector_in(leaf, S));
    out.e_j = (ja + jb).e;
    out.e_l = (la + lb).e;
    out.p_x2 = (ja + la + ia).p();

    let axis = v_p_isr.unit();
    let boost_vis = axis.scale((ja + la + jb + lb).boost_vector().dot(axis));
    let boost_inv = axis.scale((ia + ib).boost_vector().dot(axis));
    let [ja, la, jb, lb] = [ja, la, jb, lb].map(|v| remove_boost(v, boost_vis));
    let [ia, ib] = [ia, ib].map(|v| remove_boost(v, boost_inv));
    out.e_j_boost_t = (ja + jb).e;
    out.e_l_boost_t = (la + lb).e;

    let raw_a = ja + la + ia;
    let raw_b = jb + lb + ib;
    out.p_x2_boost_t = raw_a.p();
    (out.m_x2a_boost_t, out.m_x2b_boost_t) = relabel(raw_a.m(), raw_b.m());
    (out.m_perp, out.gamma_t) =
        perp_mass_and_gamma(out.m_x2a_boost_t, out.m_x2b_boost_t, out.p_x2_boost_t);

    // Mass scales built from massless children in CM, perpendicular to the recoil axis and in
    // full.
    let leaves_cm = LEAVES.map(|leaf| tree.four_vector_in(leaf, CM).vect());
    let perpendicular = leaves_cm.map(|p| massless(p - axis.scale(p.dot(axis))));
    let (m_s, m_a, m_b) = system_and_side_masses(perpendicular);
    out.m_s_perp_cm0 = m_s;
    (out.m_a_perp_cm0, out.m_b_perp_cm0) = relabel(m_a, m_b);
    out.m_q_perp_cm0 = quadratic_mean(m_a, m_b);
    out.gamma_perp_cm0 = 2.0 * out.m_q_perp_cm0 / m_s;

    let (m_s, m_a, m_b) = system_and_side_masses(leaves_cm.map(massless));
    out.m_s_cm0 = m_s;
    (out.m_a_cm0, out.m_b_cm0) = relabel(m_a, m_b);
    out.m_q_cm0 = quadratic_mean(m_a, m_b);
    out.gamma_cm0 = 2.0 * out.m_q_cm0 / m_s;

    out.m_qv = (((lab(JA) + lab(LA)).m2() + (lab(JB) + lab(LB)).m2()) / 2.0).sqrt();
    out.gamma_v = 2.0 * out.m_qv / out.m_s_cm0;

    let (x2a_perp, x2b_perp) = if b_side_is_a {
        (raw_b, raw_a)
    } else {
        (raw_a, raw_b)
    };
    BoostDiagnostics {
        axis_d: axis,
        boost_vis,
        boost_inv,
        x2a_perp,
        x2b_perp,
        v_p_isr_cm: v_p_isr,
        v_p_inv_cm: v_p_inv,
    }
}

/// Lists and counts the objects in `ISR`, `S`, and the relabeled hemispheres.
fn fill_object_assignment(
    input: EventInputRef<'_>,
    partition: Partition,
    out: &mut JetsLepsIsrOutput,
) {
    let reported_a = if out.b_side_is_a {
        ObjectSide::SideB
    } else {
        ObjectSide::SideA
    };

    out.index_jet_isr.clear();
    out.index_jet_s.clear();
    out.index_jet_a.clear();
    out.index_jet_b.clear();
    for jet in 0..input.jets.len() {
        let side = partition.jet_side(jet);
        if side == ObjectSide::Isr {
            out.index_jet_isr.push(jet);
            continue;
        }
        out.index_jet_s.push(jet);
        if side == reported_a {
            out.index_jet_a.push(jet);
        } else {
            out.index_jet_b.push(jet);
        }
    }

    out.index_lep_s.clear();
    out.index_lep_a.clear();
    out.index_lep_b.clear();
    for lepton in 0..input.leptons.len() {
        out.index_lep_s.push(lepton);
        if partition.lepton_side(lepton) == reported_a {
            out.index_lep_a.push(lepton);
        } else {
            out.index_lep_b.push(lepton);
        }
    }

    let count_btags = |jets: &[usize]| {
        jets.iter()
            .filter(|&&jet| input.jet_is_btag.get(jet) == Some(&true))
            .count()
    };
    out.n_jet_isr = out.index_jet_isr.len();
    out.n_jet_s = out.index_jet_s.len();
    out.n_jet_a = out.index_jet_a.len();
    out.n_jet_b = out.index_jet_b.len();
    out.n_bjet_isr = count_btags(&out.index_jet_isr);
    out.n_bjet_s = count_btags(&out.index_jet_s);
    out.n_bjet_a = count_btags(&out.index_jet_a);
    out.n_bjet_b = count_btags(&out.index_jet_b);
    out.n_lep_s = out.index_lep_s.len();
    out.n_lep_a = out.index_lep_a.len();
    out.n_lep_b = out.index_lep_b.len();
}

/// `|p_inv . unit(p_recoil)| / |p_recoil|` (`RISR`).
pub(super) fn recoil_fraction(p_inv: Vec3, p_recoil: Vec3) -> f64 {
    p_inv.dot(p_recoil.unit()).abs() / p_recoil.mag()
}

/// Boosts `v` by `-boost`, or puts it at rest when the boost is not subluminal.
pub(super) fn remove_boost(v: FourVector, boost: Vec3) -> FourVector {
    if boost.mag() < 1.0 {
        v.boost(-boost)
    } else {
        FourVector::from_vect_m(Vec3::ZERO, clamp_nonneg(v.m()))
    }
}

/// `(Mperp, gammaT)` of two parents with masses `m_a`, `m_b` and back-to-back momentum `p`.
pub(super) fn perp_mass_and_gamma(m_a: f64, m_b: f64, p: f64) -> (f64, f64) {
    let m_perp = (m_a * m_a + m_b * m_b).sqrt() / 2.0_f64.sqrt();
    let energy = (m_a * m_a + p * p).sqrt() + (m_b * m_b + p * p).sqrt();
    (m_perp, 2.0 * m_perp / energy)
}

pub(super) fn quadratic_mean(m_a: f64, m_b: f64) -> f64 {
    ((m_a * m_a + m_b * m_b) / 2.0).sqrt()
}

/// Massless four-vector with momentum `p`, through ROOT's `SetPtEtaPhiM` round trip.
pub(super) fn massless(p: Vec3) -> FourVector {
    FourVector::from_pt_eta_phi_m(p.perp(), p.eta(), p.phi(), 0.0)
}

/// `(M_S, M_a, M_b)` of the leaves `[Ja, La, X1a, Jb, Lb, X1b]`.
fn system_and_side_masses([ja, la, ia, jb, lb, ib]: [FourVector; 6]) -> (f64, f64, f64) {
    let system = ja + jb + la + lb + ia + ib;
    (system.m(), (ja + la + ia).m(), (jb + lb + ib).m())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Minimal exact JSON value parser for tests using Rust stdlib `str::parse::<f64>()`.
    /// (`serde_json` without `float_roundtrip` can introduce 1-ULP errors when parsing
    /// 17-digit decimal floats, which amplifies near ultrarelativistic muon boosts.)
    enum ExactJson {
        Str(String),
        Num(f64),
        Arr(Vec<ExactJson>),
        Obj(Vec<(String, ExactJson)>),
        Other,
    }

    impl ExactJson {
        fn parse(src: &str) -> Self {
            fn skip_ws(b: &[u8], i: &mut usize) {
                while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
                    *i += 1;
                }
            }
            fn parse_str(b: &[u8], i: &mut usize) -> String {
                *i += 1; // opening '"'
                let start = *i;
                while *i < b.len() && b[*i] != b'"' {
                    if b[*i] == b'\\' {
                        *i += 2;
                    } else {
                        *i += 1;
                    }
                }
                let s = std::str::from_utf8(&b[start..*i]).unwrap().to_string();
                *i += 1; // closing '"'
                s
            }
            fn parse_val(b: &[u8], i: &mut usize) -> ExactJson {
                skip_ws(b, i);
                match b[*i] {
                    b'"' => ExactJson::Str(parse_str(b, i)),
                    b'[' => {
                        *i += 1;
                        let mut v = Vec::new();
                        skip_ws(b, i);
                        if b[*i] == b']' {
                            *i += 1;
                            return ExactJson::Arr(v);
                        }
                        loop {
                            v.push(parse_val(b, i));
                            skip_ws(b, i);
                            if b[*i] == b',' {
                                *i += 1;
                            } else {
                                *i += 1; // ']'
                                break;
                            }
                        }
                        ExactJson::Arr(v)
                    }
                    b'{' => {
                        *i += 1;
                        let mut m = Vec::new();
                        skip_ws(b, i);
                        if b[*i] == b'}' {
                            *i += 1;
                            return ExactJson::Obj(m);
                        }
                        loop {
                            skip_ws(b, i);
                            let k = parse_str(b, i);
                            skip_ws(b, i);
                            *i += 1; // ':'
                            let val = parse_val(b, i);
                            m.push((k, val));
                            skip_ws(b, i);
                            if b[*i] == b',' {
                                *i += 1;
                            } else {
                                *i += 1; // '}'
                                break;
                            }
                        }
                        ExactJson::Obj(m)
                    }
                    b'-' | b'0'..=b'9' => {
                        let start = *i;
                        while *i < b.len()
                            && matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                        {
                            *i += 1;
                        }
                        let s = std::str::from_utf8(&b[start..*i]).unwrap();
                        ExactJson::Num(s.parse::<f64>().unwrap())
                    }
                    _ => {
                        while *i < b.len() && !matches!(b[*i], b',' | b']' | b'}' | b' ' | b'\n') {
                            *i += 1;
                        }
                        ExactJson::Other
                    }
                }
            }
            let mut i = 0;
            parse_val(src.as_bytes(), &mut i)
        }

        fn get_field(&self, key: &str) -> Option<&ExactJson> {
            let ExactJson::Obj(entries) = self else {
                return None;
            };
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }
        fn field(&self, key: &str) -> &ExactJson {
            self.get_field(key)
                .unwrap_or_else(|| panic!("missing JSON field `{key}`"))
        }
        fn as_str(&self) -> &str {
            let ExactJson::Str(s) = self else {
                panic!("expected string");
            };
            s
        }
        fn as_f64(&self) -> f64 {
            let ExactJson::Num(x) = self else {
                panic!("expected number");
            };
            *x
        }
        fn as_usize_vec(&self) -> Vec<usize> {
            let ExactJson::Arr(v) = self else {
                panic!("expected array");
            };
            v.iter().map(|e| e.as_f64() as usize).collect()
        }
        fn as_vec3(&self) -> [f64; 3] {
            let ExactJson::Arr(v) = self else {
                panic!("expected array");
            };
            [v[0].as_f64(), v[1].as_f64(), v[2].as_f64()]
        }
        fn as_v4_vec(&self) -> Vec<[f64; 4]> {
            let ExactJson::Arr(v) = self else {
                panic!("expected array");
            };
            v.iter()
                .map(|row| {
                    let ExactJson::Arr(c) = row else {
                        panic!("expected 4-array");
                    };
                    [c[0].as_f64(), c[1].as_f64(), c[2].as_f64(), c[3].as_f64()]
                })
                .collect()
        }
    }

    #[test]
    fn guards_invalid_inputs() {
        let empty_jets = EventInput::new(vec![], vec![], Vec3::new(200.0, 0.0, 0.0));
        assert!(matches!(
            solve(&empty_jets),
            Err(RjrError::InvalidInput { .. })
        ));

        let too_many_jets = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(50.0, 0.0, 0.0, 5.0); MAX_JETS + 1],
            vec![],
            Vec3::new(200.0, 0.0, 0.0),
        );
        assert!(matches!(
            solve(&too_many_jets),
            Err(RjrError::InvalidInput { .. })
        ));

        let bad_btags = EventInput::with_btags(
            vec![FourVector::from_pt_eta_phi_m(50.0, 0.0, 0.0, 5.0)],
            vec![true, false],
            vec![],
            Vec3::new(200.0, 0.0, 0.0),
        );
        assert!(matches!(bad_btags, Err(RjrError::ShapeMismatch { .. })));

        let nan_met = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(50.0, 0.0, 0.0, 5.0)],
            vec![],
            Vec3::new(f64::NAN, 0.0, 0.0),
        );
        assert!(matches!(
            solve(&nan_met),
            Err(RjrError::InvalidInput { .. })
        ));
    }

    #[test]
    fn parity_against_golden_events_t0() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_events.json");
        assert!(
            path.exists(),
            "missing required golden fixture file at {}",
            path.display()
        );
        let raw = std::fs::read_to_string(&path).expect("read golden_events.json");
        let doc = ExactJson::parse(&raw);
        let ExactJson::Arr(events) = doc.field("events") else {
            panic!("events array");
        };

        let mut solver = JetsLepsIsrSolver::new();
        let mut tested_cart = 0usize;
        let mut tested_cyl = 0usize;
        let mut max_cart_err = 0.0_f64;
        let mut max_cyl_err = 0.0_f64;

        for ev in events {
            let id = ev.field("id").as_str();
            let repr = ev.field("input_repr").as_str();

            let (input, is_cart) = if repr == "cartesian" {
                let jets: Vec<FourVector> = ev
                    .field("jets_xyze")
                    .as_v4_vec()
                    .into_iter()
                    .map(FourVector::from_array)
                    .collect();
                let leptons: Vec<FourVector> = ev
                    .field("leptons_xyze")
                    .as_v4_vec()
                    .into_iter()
                    .map(FourVector::from_array)
                    .collect();
                let met = Vec3::from_array(ev.field("met_xyz").as_vec3());
                (EventInput::new(jets, leptons, met), true)
            } else {
                let ExactJson::Arr(jet_arr) = ev.field("jets") else {
                    panic!("jets");
                };
                let ExactJson::Arr(lep_arr) = ev.field("leptons") else {
                    panic!("leptons");
                };
                let mut jets = Vec::with_capacity(jet_arr.len());
                let mut btags = Vec::with_capacity(jet_arr.len());
                for j in jet_arr {
                    jets.push(FourVector::from_pt_eta_phi_m(
                        j.field("pt").as_f64(),
                        j.field("eta").as_f64(),
                        j.field("phi").as_f64(),
                        j.field("m").as_f64(),
                    ));
                    let is_b = j
                        .get_field("btag_id")
                        .map(|v| v.as_f64() >= 3.0)
                        .unwrap_or(false);
                    btags.push(is_b);
                }
                let leptons: Vec<FourVector> = lep_arr
                    .iter()
                    .map(|l| {
                        FourVector::from_pt_eta_phi_m(
                            l.field("pt").as_f64(),
                            l.field("eta").as_f64(),
                            l.field("phi").as_f64(),
                            l.field("m").as_f64(),
                        )
                    })
                    .collect();
                let m = ev.field("met");
                let met = Vec3::from_pt_phi(m.field("pt").as_f64(), m.field("phi").as_f64());
                (
                    EventInput::with_btags(jets, btags, leptons, met).unwrap(),
                    false,
                )
            };

            let out = solver.solve(&input).expect("solve golden t0");
            let r = ev.field("ref_t0");

            assert_eq!(
                out.index_jet_isr,
                r.field("index_jet_ISR").as_usize_vec(),
                "{id} jet_ISR"
            );
            assert_eq!(
                out.index_jet_s,
                r.field("index_jet_S").as_usize_vec(),
                "{id} jet_S"
            );
            assert_eq!(
                out.index_lep_s,
                r.field("index_lep_S").as_usize_vec(),
                "{id} lep_S"
            );

            let want_ja = r.field("index_jet_a").as_usize_vec();
            let want_jb = r.field("index_jet_b").as_usize_vec();
            let want_la = r.field("index_lep_a").as_usize_vec();
            let want_lb = r.field("index_lep_b").as_usize_vec();

            let raw_mass_gap = ev
                .field("diagnostics")
                .field("raw_abs_ma_minus_mb")
                .as_f64();
            let exact_ab_swap = out.index_jet_a == want_jb
                && out.index_jet_b == want_ja
                && out.index_lep_a == want_lb
                && out.index_lep_b == want_la;

            if is_cart || raw_mass_gap >= 1e-5 {
                // Cartesian oracles (including exact 0.0 ties and 6.72e-14 BSideIsA flips)
                // and all non-degenerate cylindrical events must match 100% strictly.
                assert_eq!(out.index_jet_a, want_ja, "{id} jet_a");
                assert_eq!(out.index_jet_b, want_jb, "{id} jet_b");
                assert_eq!(out.index_lep_a, want_la, "{id} lep_a");
                assert_eq!(out.index_lep_b, want_lb, "{id} lep_b");
            } else {
                // Cylindrical pt/eta/phi/m round-trip on ultra-degenerate (~1e-8 GeV) electron pairs
                // can flip only the global a<->b hemisphere relabeling.
                assert!(
                    (out.index_jet_a == want_ja && out.index_lep_a == want_la) || exact_ab_swap,
                    "{id}: unexpected partition mismatch"
                );
            }

            if !is_cart {
                assert_eq!(
                    out.n_bjet_isr,
                    r.field("Nbjet_ISR").as_f64() as usize,
                    "{id} Nbjet_ISR"
                );
                assert_eq!(
                    out.n_bjet_s,
                    r.field("Nbjet_S").as_f64() as usize,
                    "{id} Nbjet_S"
                );
                if !exact_ab_swap {
                    assert_eq!(
                        out.n_bjet_a,
                        r.field("Nbjet_a").as_f64() as usize,
                        "{id} Nbjet_a"
                    );
                    assert_eq!(
                        out.n_bjet_b,
                        r.field("Nbjet_b").as_f64() as usize,
                        "{id} Nbjet_b"
                    );
                }
            }

            let tol = if is_cart { 2e-15 } else { 1e-7 };
            let mut checks = vec![
                ("PTCM", out.pt_cm, r.field("PTCM").as_f64()),
                ("PzCM", out.pz_cm, r.field("PzCM").as_f64()),
                ("PTISR", out.pt_isr, r.field("PTISR").as_f64()),
                ("RISR", out.r_isr, r.field("RISR").as_f64()),
                ("Mperp", out.m_perp, r.field("Mperp").as_f64()),
                ("gammaT", out.gamma_t, r.field("gammaT").as_f64()),
                ("dphiCMI", out.dphi_cm_i, r.field("dphiCMI").as_f64()),
                ("dphiMET_V", out.dphi_met_v, r.field("dphiMET_V").as_f64()),
            ];
            if let Some(lr) = r.get_field("lephad_E_ratio") {
                checks.push(("lephad_E_ratio", out.lephad_e_ratio, lr.as_f64()));
            }
            for (name, got, want) in checks {
                let err = (got - want).abs();
                if is_cart {
                    if err > max_cart_err {
                        max_cart_err = err;
                    }
                } else if err > max_cyl_err {
                    max_cyl_err = err;
                }
                assert!(
                    err <= tol,
                    "{id} ({repr}) {name}: got={got:.17e} want={want:.17e} err={err:.3e}"
                );
            }
            if is_cart {
                tested_cart += 1;
            } else {
                tested_cyl += 1;
            }
        }
        eprintln!(
            "golden_events.json t=0 ({tested_cart} cartesian + {tested_cyl} real CMS pt/eta/phi/m): 0 index mismatches, 0 b-tag mismatches; max cart err={max_cart_err:.3e}, max cyl err={max_cyl_err:.3e}"
        );
        assert_eq!(tested_cart + tested_cyl, 31);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn batch_par_matches_sequential() {
        let inputs = vec![
            EventInput::new(
                vec![
                    FourVector::from_pt_eta_phi_m(220.0, 0.3, 0.2, 14.0),
                    FourVector::from_pt_eta_phi_m(75.0, -0.5, -2.5, 9.0),
                ],
                vec![
                    FourVector::from_pt_eta_phi_m(30.0, 0.1, -2.1, 0.10566),
                    FourVector::from_pt_eta_phi_m(18.0, -0.4, 2.7, 0.000511),
                ],
                Vec3::from_pt_phi(240.0, -2.9),
            ),
            EventInput::new(
                vec![FourVector::from_pt_eta_phi_m(180.0, -0.2, 1.1, 12.0)],
                vec![
                    FourVector::from_pt_eta_phi_m(40.0, 0.5, -1.9, 0.10566),
                    FourVector::from_pt_eta_phi_m(22.0, -0.3, -2.2, 0.10566),
                ],
                Vec3::from_pt_phi(190.0, -2.0),
            ),
        ];
        let seq = solve_batch(&inputs).unwrap();
        let par = solve_batch_par(&inputs).unwrap();
        assert_eq!(seq, par);
    }
}
