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
use crate::lorentz::{clamp_nonneg, get_p, FourVector, Vec3};

/// Maximum number of jets supported by the exhaustive combinatoric solver.
///
/// The inclusive ISR+hemisphere search evaluates $(3^{N_{\text{jet}}} - 2^{N_{\text{jet}}}) \cdot 2^{N_{\text{lep}}}$
/// inner combinations; capping at 20 prevents integer overflow and runaway runtimes.
pub const MAX_JETS: usize = 20;

/// Maximum number of leptons supported by the exhaustive combinatoric solver.
pub const MAX_LEPTONS: usize = 20;

/// Minimum invariant mass below which `ReconstructionFrame::ReconstructFrame`
/// (`ReconstructionFrame.cc:278`) zeroes a child's boost vector.
pub(crate) const MIN_BOOSTABLE_MASS: f64 = 1e-5;

/// Minimum energy floor below which `RestFrame::GetFourVector` (`RestFrame.cc:468`)
/// returns a zero four-vector.
pub(crate) const MIN_FRAME_ENERGY: f64 = 1e-8;

/// Minimum visible energy floor in `SetRapidityInvJigsaw::AnalyzeEvent` (`SetRapidityInvJigsaw.cc:62`).
pub(crate) const VISIBLE_ENERGY_FLOOR: f64 = 1e-8;

/// Empty-hemisphere energy threshold in `MinMassesSqInvJigsaw::AnalyzeEvent` (`MinMassesSqInvJigsaw.cc:112`).
pub(crate) const EMPTY_SIDE_ENERGY: f64 = 1e-6;

/// Canonical fixed indices for the 16 static frames of the `t = 0` (`JetsLeps_ISR`) tree.
pub mod frame_idx {
    /// Lab frame (`LAB`).
    pub const LAB: usize = 0;
    /// Center-of-mass frame (`CM`).
    pub const CM: usize = 1;
    /// Sparticle pair system (`S`).
    pub const S: usize = 2;
    /// Initial-state radiation system (`ISR`).
    pub const ISR: usize = 3;
    /// First sparticle parent hemisphere (`X2a`).
    pub const X2A: usize = 4;
    /// Second sparticle parent hemisphere (`X2b`).
    pub const X2B: usize = 5;
    /// Self-assembling jet frame on hemisphere `a` (`sJa`).
    pub const SJA: usize = 6;
    /// Self-assembling lepton frame on hemisphere `a` (`sLa`).
    pub const SLA: usize = 7;
    /// Invisible child on hemisphere `a` (`X1a`).
    pub const X1A: usize = 8;
    /// Self-assembling jet frame on hemisphere `b` (`sJb`).
    pub const SJB: usize = 9;
    /// Self-assembling lepton frame on hemisphere `b` (`sLb`).
    pub const SLB: usize = 10;
    /// Invisible child on hemisphere `b` (`X1b`).
    pub const X1B: usize = 11;
    /// Original combinatoric jet leaf frame on hemisphere `a` (`Ja`).
    pub const JA: usize = 12;
    /// Original combinatoric lepton leaf frame on hemisphere `a` (`La`).
    pub const LA: usize = 13;
    /// Original combinatoric jet leaf frame on hemisphere `b` (`Jb`).
    pub const JB: usize = 14;
    /// Original combinatoric lepton leaf frame on hemisphere `b` (`Lb`).
    pub const LB: usize = 15;
    /// Total count of static frames in `t = 0`.
    pub const COUNT: usize = 16;
}

/// Parent index table for the 16 static frames of `t = 0`.
pub(crate) const T0_PARENT: [usize; frame_idx::COUNT] = [
    frame_idx::LAB, // LAB
    frame_idx::LAB, // CM
    frame_idx::CM,  // S
    frame_idx::CM,  // ISR
    frame_idx::S,   // X2a
    frame_idx::S,   // X2b
    frame_idx::X2A, // sJa
    frame_idx::X2A, // sLa
    frame_idx::X2A, // X1a
    frame_idx::X2B, // sJb
    frame_idx::X2B, // sLb
    frame_idx::X2B, // X1b
    frame_idx::SJA, // Ja
    frame_idx::SLA, // La
    frame_idx::SJB, // Jb
    frame_idx::SLB, // Lb
];

/// Static frame names indexed by [`frame_idx`].
pub(crate) const T0_NAMES: [&str; frame_idx::COUNT] = [
    "LAB", "CM", "S", "ISR", "X2a", "X2b", "sJa", "sLa", "X1a", "sJb", "sLb", "X1b", "Ja", "La",
    "Jb", "Lb",
];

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
        if !jet_is_btag.is_empty() && jet_is_btag.len() != jets.len() {
            return Err(RjrError::ShapeMismatch {
                message: format!(
                    "jet_is_btag length ({}) does not match jets length ({})",
                    jet_is_btag.len(),
                    jets.len()
                ),
            });
        }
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
        let nj = jet_pt.len();
        if jet_eta.len() != nj || jet_phi.len() != nj || jet_m.len() != nj {
            return Err(RjrError::ShapeMismatch {
                message: format!(
                    "jet coordinate slice lengths mismatch: pt={nj}, eta={}, phi={}, m={}",
                    jet_eta.len(),
                    jet_phi.len(),
                    jet_m.len()
                ),
            });
        }
        let nl = lep_pt.len();
        if lep_eta.len() != nl || lep_phi.len() != nl || lep_m.len() != nl {
            return Err(RjrError::ShapeMismatch {
                message: format!(
                    "lepton coordinate slice lengths mismatch: pt={nl}, eta={}, phi={}, m={}",
                    lep_eta.len(),
                    lep_phi.len(),
                    lep_m.len()
                ),
            });
        }
        let mut jets = Vec::with_capacity(nj);
        for i in 0..nj {
            jets.push(FourVector::from_pt_eta_phi_m(
                jet_pt[i], jet_eta[i], jet_phi[i], jet_m[i],
            ));
        }
        let mut leptons = Vec::with_capacity(nl);
        for i in 0..nl {
            leptons.push(FourVector::from_pt_eta_phi_m(
                lep_pt[i], lep_eta[i], lep_phi[i], lep_m[i],
            ));
        }
        Ok(Self {
            jets,
            jet_is_btag: Vec::new(),
            leptons,
            met: Vec3::from_pt_phi(met_pt, met_phi),
        })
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

/// Complete `t = 0` (`JetsLeps_ISR`) output covering primary and extended
/// RJR kinematic observables of the `JetsLeps_ISR` decay tree.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JetsLepsIsrOutput {
    // ---- Primary RJR kinematics ----
    /// Transverse momentum of `S` in `CM` via `S->GetTransverseFourVector(*CM).Vect().Mag()` (`PTISR`).
    pub pt_isr: f64,
    /// Projection of `(X1a + X1b)` onto `S` in `CM` divided by `|p_S(CM)|` (`RISR`).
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
    /// Transverse ISR ratio (`RISRT`).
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
    pub m_qv: f64,
    /// $2 M_{QV} / M_{S,\text{CM}0}$ (`gammaV`).
    pub gamma_v: f64,
    /// `S->GetCosDecayAngle()` (`CosDecayAngle_S`).
    pub cos_decay_angle_s: f64,
    /// `X2a->GetCosDecayAngle()` after `BSideIsA` swap (`CosDecayAngle_Pa`).
    pub cos_decay_angle_pa: f64,
    /// `X2b->GetCosDecayAngle()` after `BSideIsA` swap (`CosDecayAngle_Pb`).
    pub cos_decay_angle_pb: f64,
}

/// Reusable scratch buffers for zero-allocation repeated solves of `JetsLeps_ISR`.
#[derive(Debug, Default, Clone)]
pub struct JetsLepsIsrWorkspace {
    norm_jets: Vec<FourVector>,
    norm_leps: Vec<FourVector>,
    jet_subsets: Vec<FourVector>,
    lep_subsets: Vec<FourVector>,
    sjet_buf: Vec<FourVector>,
    sjet_subsets: Vec<FourVector>,
    sjet_indices: Vec<usize>,
    // Tree state transport scratch
    state_isr: Vec<FourVector>,
    state_ja: Vec<FourVector>,
    state_jb: Vec<FourVector>,
    state_la: Vec<FourVector>,
    state_lb: Vec<FourVector>,
}

impl JetsLepsIsrWorkspace {
    /// Creates an empty workspace with no upfront heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Fast, reusable solver for the `JetsLeps_ISR` ISR-recoil RJR tree.
#[derive(Debug, Default, Clone)]
pub struct JetsLepsIsrSolver {
    workspace: JetsLepsIsrWorkspace,
}

impl JetsLepsIsrSolver {
    /// Constructs a new `JetsLepsIsrSolver` with an internal reusable workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            workspace: JetsLepsIsrWorkspace::new(),
        }
    }

    /// Solves one owned [`EventInput`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] if `jets` is empty, multiplicities exceed
    /// [`MAX_JETS`]/[`MAX_LEPTONS`], or any component is non-finite, or
    /// [`RjrError::ShapeMismatch`] if `jet_is_btag` has an invalid length.
    pub fn solve(&mut self, input: &EventInput) -> Result<JetsLepsIsrOutput, RjrError> {
        self.solve_ref(input.as_ref())
    }

    /// Solves one borrowed [`EventInputRef`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
    pub fn solve_ref(&mut self, input: EventInputRef<'_>) -> Result<JetsLepsIsrOutput, RjrError> {
        solve_with_workspace(input, &mut self.workspace)
    }

    /// Borrows the underlying reusable workspace.
    #[must_use]
    pub fn workspace(&self) -> &JetsLepsIsrWorkspace {
        &self.workspace
    }
}

/// Solves a single `JetsLeps_ISR` (`t = 0`) event.
///
/// For repeated calls over many events, prefer [`JetsLepsIsrSolver`] or [`solve_batch`]
/// to reuse workspace buffers without per-event allocations.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve(input: &EventInput) -> Result<JetsLepsIsrOutput, RjrError> {
    let mut ws = JetsLepsIsrWorkspace::new();
    solve_with_workspace(input.as_ref(), &mut ws)
}

/// Solves a single borrowed `JetsLeps_ISR` (`t = 0`) event.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve_ref(input: EventInputRef<'_>) -> Result<JetsLepsIsrOutput, RjrError> {
    let mut ws = JetsLepsIsrWorkspace::new();
    solve_with_workspace(input, &mut ws)
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events sequentially, reusing one workspace.
///
/// # Errors
/// Returns the first error encountered while validating or solving an event.
pub fn solve_batch(inputs: &[EventInput]) -> Result<Vec<JetsLepsIsrOutput>, RjrError> {
    let mut ws = JetsLepsIsrWorkspace::new();
    let mut out = Vec::with_capacity(inputs.len());
    for input in inputs {
        out.push(solve_with_workspace(input.as_ref(), &mut ws)?);
    }
    Ok(out)
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events in parallel using Rayon,
/// allocating one [`JetsLepsIsrWorkspace`] per worker thread.
///
/// # Errors
/// Returns an error if any event fails validation.
#[cfg(feature = "rayon")]
pub fn solve_batch_par(inputs: &[EventInput]) -> Result<Vec<JetsLepsIsrOutput>, RjrError> {
    inputs
        .par_iter()
        .map_init(JetsLepsIsrWorkspace::new, |ws, input| {
            solve_with_workspace(input.as_ref(), ws)
        })
        .collect()
}

// ============================================================================
// Exact RestFrames numerical kernels (shared across jets_leps_isr, leps_isr, trace)
// ============================================================================

/// Exact `CombinatoricGroup::AddLabFrameFourVector` (`CombinatoricGroup.cc:158-163`):
/// negative mass is first zeroed via `SetVectM(V.Vect(), 0.)`, then `State::SetFourVector`
/// clamps `max(0., P.M())` and recomputes energy.
#[inline]
pub(crate) fn normalize_input(v: FourVector) -> FourVector {
    let p = if v.m() < 0.0 {
        FourVector::from_vect_m(v.vect(), 0.0)
    } else {
        v
    };
    p.state_clamped()
}

/// Validates event inputs for `t = 0` (`JetsLeps_ISR`).
pub(crate) fn validate_t0_input(input: EventInputRef<'_>) -> Result<(), RjrError> {
    let nj = input.jets.len();
    let nl = input.leptons.len();
    if nj == 0 {
        return Err(RjrError::InvalidInput {
            message: "JetsLeps_ISR (t=0) requires at least 1 jet (Njet >= 1)".to_string(),
        });
    }
    if nj > MAX_JETS {
        return Err(RjrError::InvalidInput {
            message: format!("JetsLeps_ISR jet count {nj} exceeds MAX_JETS ({MAX_JETS})"),
        });
    }
    if nl > MAX_LEPTONS {
        return Err(RjrError::InvalidInput {
            message: format!("JetsLeps_ISR lepton count {nl} exceeds MAX_LEPTONS ({MAX_LEPTONS})"),
        });
    }
    if !input.jet_is_btag.is_empty() && input.jet_is_btag.len() != nj {
        return Err(RjrError::ShapeMismatch {
            message: format!(
                "jet_is_btag length ({}) does not match jets length ({nj})",
                input.jet_is_btag.len()
            ),
        });
    }
    if !input.met.is_finite() {
        return Err(RjrError::InvalidInput {
            message: "non-finite MET component".to_string(),
        });
    }
    for (i, j) in input.jets.iter().enumerate() {
        if !j.is_finite() {
            return Err(RjrError::InvalidInput {
                message: format!("non-finite jet four-vector at index {i}"),
            });
        }
    }
    for (i, l) in input.leptons.iter().enumerate() {
        if !l.is_finite() {
            return Err(RjrError::InvalidInput {
                message: format!("non-finite lepton four-vector at index {i}"),
            });
        }
    }
    Ok(())
}

/// Populates `out[0..(1 << objs.len())]` with bit-exact left-associated ascending-index sums:
/// `out[mask] = (((0 + obj[i_0]) + obj[i_1]) + ... + obj[i_k])` for set bits `i_0 < ... < i_k`.
#[inline]
pub(crate) fn fill_subset_sums(objs: &[FourVector], out: &mut Vec<FourVector>) {
    let n = objs.len();
    let total = 1usize << n;
    out.clear();
    out.resize(total, FourVector::ZERO);
    // For every non-zero mask, stripping its highest set bit h gives the exact
    // left-associated prefix sum of all bits < h, so out[mask] = out[mask ^ (1<<h)] + objs[h].
    for (h, &v) in objs.iter().enumerate() {
        let bit = 1usize << h;
        for prev in 0..bit {
            out[prev | bit] = out[prev] + v;
        }
    }
}

/// Rule 1a (`MinMassesSqInvJigsaw::GetMinimumMass`, `MinMassesSqInvJigsaw.cc:56-94`,
/// `m_Npair = 2`, massless invisible children):
/// returns `clamp_nonneg(|p_Va(V)| + |p_Vb(V)|)` evaluated in the rest frame of `Va + Vb`.
#[inline]
pub(crate) fn minimum_mass(va: FourVector, vb: FourVector) -> f64 {
    let vis_tot = va + vb;
    let boost = vis_tot.boost_vector();
    let bmag = boost.mag();
    if bmag >= 1.0 || !bmag.is_finite() {
        return 0.0;
    }
    let va_r = va.boost(-boost);
    let vb_r = vb.boost(-boost);
    let pa = va_r.p();
    let pb = vb_r.p();
    // Preserves C++ sqrt(Pvis*Pvis + 0*0) operation order.
    let ecm = (pa * pa).sqrt() + (pb * pb).sqrt();
    clamp_nonneg(ecm)
}

/// Rule 1b (`SetMassInvJigsaw::AnalyzeEvent`, `SetMassInvJigsaw.cc:53-64`):
/// attaches `m_i` to the lab MET three-vector and applies `State::SetFourVector`.
#[inline]
pub(crate) fn set_mass_inv(met: Vec3, m_i: f64) -> FourVector {
    let m = clamp_nonneg(m_i);
    // SetMassInvJigsaw.cc:60-61: SetVectM followed by child State::SetFourVector.
    FourVector::from_vect_m(met, m).state_clamped()
}

/// Rule 2 (`SetRapidityInvJigsaw::AnalyzeEvent`, `SetRapidityInvJigsaw.cc:51-72`, default `z` axis):
/// strips longitudinal momentum from `inv_p`, boosts along `z` by `vis_p`'s longitudinal
/// velocity (when `vis_p.e > 1e-8` and `|beta_z| < 1`), and applies `State::SetFourVector`.
#[inline]
pub(crate) fn set_rapidity_inv(inv_p: FourVector, vis_p: FourVector) -> FourVector {
    let axis = Vec3::Z_AXIS;
    let v_inv = inv_p.vect();
    let v_perp = v_inv - axis.scale(v_inv.dot(axis));
    let mut p = FourVector::from_vect_m(v_perp, inv_p.m());
    if vis_p.e > VISIBLE_ENERGY_FLOOR {
        let bv = vis_p.boost_vector();
        let boost_z = axis.scale(bv.dot(axis));
        if boost_z.mag() < 1.0 && boost_z.is_finite() {
            p = p.boost(boost_z);
        }
    }
    p.state_clamped()
}

/// Detailed outputs of `MinMassesSqInvJigsaw::AnalyzeEvent` (`N = 2`, massless children).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InvisibleSplitDetail {
    pub x1a: FourVector,
    pub x1b: FourVector,
    pub branch: SplitBranch,
    pub beta_cm: Vec3,
    pub beta_inv: Vec3,
    pub beta_vis: Vec3,
    pub split_axis_u: Vec3,
    pub p_inv_star: f64,
}

/// Rule 3 (`MinMassesSqInvJigsaw::AnalyzeEvent`, `MinMassesSqInvJigsaw.cc:96-187`,
/// including Branch A and Branch B degenerate-kinematics guards).
#[inline]
pub(crate) fn split_invisible(
    inv: FourVector,
    va: FourVector,
    vb: FourVector,
) -> InvisibleSplitDetail {
    let minv = inv.m();
    let vis = va + vb;
    let n_nonzero = usize::from(va.e > EMPTY_SIDE_ENERGY) + usize::from(vb.e > EMPTY_SIDE_ENERGY);
    let boost_cm = (vis + inv).boost_vector();

    if boost_cm.mag() >= 1.0 || !boost_cm.mag().is_finite() || n_nonzero < 2 {
        let x1a = FourVector::from_vect_m(inv.vect(), 0.0).state_clamped();
        let x1b = FourVector::ZERO;
        return InvisibleSplitDetail {
            x1a,
            x1b,
            branch: SplitBranch::BranchA,
            beta_cm: boost_cm,
            beta_inv: Vec3::ZERO,
            beta_vis: Vec3::ZERO,
            split_axis_u: Vec3::ZERO,
            p_inv_star: 0.0,
        };
    }

    let inv_cm = inv.boost(-boost_cm);
    // RestFrames boosts the aggregate VIS four-vector directly before computing BoostVIS.
    let vis_cm = vis.boost(-boost_cm);
    let va_cm = va.boost(-boost_cm);
    let vb_cm = vb.boost(-boost_cm);

    let boost_inv = inv_cm.boost_vector();
    let boost_vis = vis_cm.boost_vector();

    if boost_inv.mag() >= 1.0
        || boost_vis.mag() >= 1.0
        || !boost_inv.mag().is_finite()
        || !boost_vis.mag().is_finite()
    {
        let x1a = FourVector::from_vect_m(inv_cm.vect(), 0.0)
            .boost(boost_cm)
            .state_clamped();
        let x1b = FourVector::ZERO;
        return InvisibleSplitDetail {
            x1a,
            x1b,
            branch: SplitBranch::BranchB,
            beta_cm: boost_cm,
            beta_inv: boost_inv,
            beta_vis: boost_vis,
            split_axis_u: Vec3::ZERO,
            p_inv_star: 0.0,
        };
    }

    let va_i = va_cm.boost(-boost_inv);
    let vb_i = vb_cm.boost(-boost_inv);
    let vdiff = (va_i.vect() - vb_i.vect()).unit();
    let pinv = get_p(minv, 0.0, 0.0);

    let x1a = FourVector::from_vect_m(vdiff.scale(pinv), 0.0)
        .boost(boost_inv)
        .boost(boost_cm)
        .state_clamped();
    let x1b = FourVector::from_vect_m(vdiff.scale(-pinv), 0.0)
        .boost(boost_inv)
        .boost(boost_cm)
        .state_clamped();

    InvisibleSplitDetail {
        x1a,
        x1b,
        branch: SplitBranch::BranchC,
        beta_cm: boost_cm,
        beta_inv: boost_inv,
        beta_vis: boost_vis,
        split_axis_u: vdiff,
        p_inv_star: pinv,
    }
}

/// Transverse `MinMassesSqCombJigsaw::EvaluateMetric` (`MinMassesSqCombJigsaw.cc:51-65`)
/// for the collapsed 3-state `CombSplit_ISR` objective:
/// `M_T^2({ISR}) + M_T^2({jets_S, leps_total, I})`.
#[inline]
pub(crate) fn outer_transverse_metric(
    isr: FourVector,
    jets_s: FourVector,
    leps_total: FourVector,
    inv: FourVector,
) -> f64 {
    let m2_isr = isr.transverse_projected(Vec3::Z_AXIS).m2();
    let s_cm = jets_s.transverse_projected(Vec3::Z_AXIS)
        + leps_total.transverse_projected(Vec3::Z_AXIS)
        + inv.transverse_projected(Vec3::Z_AXIS);
    m2_isr + s_cm.m2()
}

// ============================================================================
// SelfAssemblingRecoFrame exact partition + recursive state transport
// ============================================================================

/// Recursive binary tree produced by `SelfAssemblingRecoFrame::AssembleRecursive`
/// (`SelfAssemblingRecoFrame.cc:189-283`).
#[derive(Debug, Clone)]
pub(crate) enum AssembledNode {
    /// Terminal leaf referencing a local element index `0..k` inside the self-assembling frame.
    Leaf(usize),
    /// Dynamically generated `DecayRecoFrame` with ordered children (heavier hemisphere first).
    Decay(Vec<AssembledNode>),
}

impl AssembledNode {
    /// Collects leaf indices in depth-first left-to-right order.
    pub(crate) fn collect_indices(&self, out: &mut Vec<usize>) {
        match self {
            Self::Leaf(i) => out.push(*i),
            Self::Decay(children) => {
                for ch in children {
                    ch.collect_indices(out);
                }
            }
        }
    }
}

/// Exact `SelfAssemblingRecoFrame::AssembleRecursive` (`SelfAssemblingRecoFrame.cc:189-283`).
pub(crate) fn assemble_partition(indices: &[usize], momenta: &[FourVector]) -> AssembledNode {
    let n = indices.len();
    if n <= 2 {
        return AssembledNode::Decay(indices.iter().copied().map(AssembledNode::Leaf).collect());
    }

    let mut tot = FourVector::ZERO;
    for &p in momenta {
        tot += p;
    }
    let mut boost = tot.boost_vector();
    let bmag = boost.mag();
    if bmag >= 1.0 || bmag.is_nan() {
        // C++ SetMagThetaPhi(0., theta, phi) produces a zero vector when mag > 1.
        boost = Vec3::ZERO;
    }
    let mut ps = Vec::with_capacity(n);
    for &p in momenta {
        let p_fixed = if p.m() < 0.0 {
            FourVector::from_vect_m(p.vect(), p.m())
        } else {
            p
        };
        ps.push(p_fixed.boost(-boost));
    }

    let mut val_max = -1.0_f64;
    let mut ip_max = [0usize; 2];
    let mut jp_max = [0usize; 2];
    let mut found = false;

    for p0 in 0..(n - 1) {
        for p1 in (p0 + 1)..n {
            let n_ref = ps[p0].vect().cross(ps[p1].vect());
            let mut n_hem = [0usize; 2];
            let mut hem = [FourVector::ZERO; 2];
            for (i, &p) in ps.iter().enumerate() {
                if i == p0 || i == p1 {
                    continue;
                }
                let h = usize::from(p.vect().dot(n_ref) > 0.0);
                n_hem[h] += 1;
                hem[h] += p;
            }
            for h0 in 0..2 {
                for h1 in 0..2 {
                    if h0 == h1 && n_hem[(h0 + 1) % 2] == 0 {
                        continue;
                    }
                    let mut hem_probes = hem;
                    hem_probes[h0] += ps[p0];
                    hem_probes[h1] += ps[p1];
                    let val = hem_probes[0].p() + hem_probes[1].p();
                    if val > val_max {
                        val_max = val;
                        ip_max = [p0, p1];
                        jp_max = [h0, h1];
                        found = true;
                    }
                }
            }
        }
    }

    if !found {
        // Unreachable for finite vectors; deterministic fallback splits off index 0.
        return AssembledNode::Decay(vec![
            AssembledNode::Leaf(indices[0]),
            assemble_partition(&indices[1..], &ps[1..]),
        ]);
    }

    let mut slots: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut sums = [FourVector::ZERO; 2];
    for k in 0..2 {
        let p = ip_max[k];
        let h = jp_max[k];
        slots[h].push(p);
        sums[h] += ps[p];
    }
    let n_ref = ps[ip_max[0]].vect().cross(ps[ip_max[1]].vect());
    for (i, &p) in ps.iter().enumerate() {
        if i == ip_max[0] || i == ip_max[1] {
            continue;
        }
        let h = usize::from(p.vect().dot(n_ref) > 0.0);
        slots[h].push(i);
        sums[h] += p;
    }

    let flip = usize::from(sums[1].m() > sums[0].m());
    let mut children = Vec::with_capacity(2);
    for i in 0..2 {
        let slot = &slots[(i + flip) % 2];
        if slot.len() == 1 {
            children.push(AssembledNode::Leaf(indices[slot[0]]));
        } else {
            let sub_idx: Vec<usize> = slot.iter().map(|&k| indices[k]).collect();
            let sub_p: Vec<FourVector> = slot.iter().map(|&k| ps[k]).collect();
            children.push(assemble_partition(&sub_idx, &sub_p));
        }
    }
    AssembledNode::Decay(children)
}

/// Recorded dynamic node produced during `SelfAssemblingRecoFrame` reconstruction
/// (used by both the observable leaf-sum path and `trace.rs` Phase 3 tree).
#[derive(Debug, Clone)]
pub(crate) struct AssembledFrameRecord {
    pub is_leaf: bool,
    /// Local element index when `is_leaf` is true.
    pub local_element_index: Option<usize>,
    /// Index of parent inside the parent's local record vector (`None` -> parent is the `sX` frame).
    pub local_parent: Option<usize>,
    /// Stored four-vector in production frame (`State::SetFourVector` clamped).
    pub stored: FourVector,
    /// Boost vector in production frame (`Vec3::ZERO` for leaves or `p.m() <= 1e-5`).
    pub boost_in_parent: Vec3,
    /// Lab four-vector transported with bare ancestry boosts.
    pub p_in_lab: FourVector,
}

/// Runs `SelfAssemblingRecoFrame::Assemble()` + `ReconstructionFrame::AnalyzeEventRecursive()`
/// on a list of element states already boosted into the `sX` frame.
///
/// Returns `(records, lab_leaves_in_dfs_order)`.
pub(crate) fn run_self_assembly(
    frame_states: &[FourVector],
    to_lab_boosts: &[Vec3],
) -> (Vec<AssembledFrameRecord>, Vec<FourVector>) {
    if frame_states.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let ps: Vec<FourVector> = frame_states
        .iter()
        .map(|&p| {
            if p.m() < 0.0 {
                FourVector::from_vect_m(p.vect(), 0.0)
            } else {
                p
            }
        })
        .collect();
    let indices: Vec<usize> = (0..frame_states.len()).collect();
    let root = assemble_partition(&indices, &ps);

    let mut states = frame_states.to_vec();
    let mut records = Vec::new();
    let mut lab_leaves = Vec::new();
    let mut boost_stack: Vec<Vec3> = to_lab_boosts.to_vec();

    fn transport_rec(
        node: &AssembledNode,
        local_parent: Option<usize>,
        states: &mut [FourVector],
        boost_stack: &mut Vec<Vec3>,
        records: &mut Vec<AssembledFrameRecord>,
        lab_leaves: &mut Vec<FourVector>,
    ) {
        let AssembledNode::Decay(children) = node else {
            return;
        };

        // ReconstructFrame pass: compute stored & child boost for every child before recursing.
        let mut child_meta = Vec::with_capacity(children.len());
        let mut idx_buf = Vec::new();
        for child in children {
            idx_buf.clear();
            child.collect_indices(&mut idx_buf);
            let mut p = FourVector::ZERO;
            for &idx in &idx_buf {
                p += states[idx];
            }
            let is_leaf = matches!(child, AssembledNode::Leaf(_));
            let beta = if is_leaf || p.m() <= MIN_BOOSTABLE_MASS {
                Vec3::ZERO
            } else {
                p.boost_vector()
            };
            let stored = p.state_clamped();

            let p_in_lab = if stored.e <= MIN_FRAME_ENERGY {
                FourVector::ZERO
            } else {
                let mut v = stored;
                for &b in boost_stack.iter().rev() {
                    if b.mag() < 1.0 {
                        v = v.boost(b);
                    }
                }
                v
            };

            let local_element_index = match child {
                AssembledNode::Leaf(idx) => Some(*idx),
                AssembledNode::Decay(_) => None,
            };
            let rec_idx = records.len();
            records.push(AssembledFrameRecord {
                is_leaf,
                local_element_index,
                local_parent,
                stored,
                boost_in_parent: beta,
                p_in_lab,
            });
            child_meta.push((rec_idx, is_leaf, beta, idx_buf.clone()));
        }

        // Recurse pass: boost states into each non-leaf child, recurse, boost back.
        for (child, (rec_idx, is_leaf, beta, members)) in children.iter().zip(child_meta) {
            if is_leaf {
                lab_leaves.push(records[rec_idx].p_in_lab);
            } else {
                let usable = beta.mag() < 1.0;
                if usable {
                    for &idx in &members {
                        states[idx] = states[idx].boost(-beta).state_clamped();
                    }
                }
                boost_stack.push(beta);
                transport_rec(
                    child,
                    Some(rec_idx),
                    states,
                    boost_stack,
                    records,
                    lab_leaves,
                );
                boost_stack.pop();
                if usable {
                    for &idx in &members {
                        states[idx] = states[idx].boost(beta).state_clamped();
                    }
                }
            }
        }
    }

    // `to_lab_boosts` is ordered [self, parent, ..., CM], so reverse it so `rev()` iterates self->CM.
    boost_stack.reverse();
    transport_rec(
        &root,
        None,
        &mut states,
        &mut boost_stack,
        &mut records,
        &mut lab_leaves,
    );

    (records, lab_leaves)
}

// ============================================================================
// Solved t = 0 reconstruction tree (production-frame storage + LCA queries)
// ============================================================================

/// Internal solved representation of the `t = 0` (`JetsLeps_ISR`) frame tree,
/// holding production-frame four-vectors, per-edge boosts, and self-assembly subtrees.
#[derive(Debug, Clone)]
pub(crate) struct SolvedT0Tree {
    pub stored: [FourVector; frame_idx::COUNT],
    pub beta_in_parent: [Vec3; frame_idx::COUNT],
    pub lab: [FourVector; frame_idx::COUNT],
    /// Dynamic `SelfAssemblingRecoFrame` records and lab leaves for `[sJa, sLa, sJb, sLb]`.
    pub assembly_records: [Vec<AssembledFrameRecord>; 4],
    pub assembly_orig_indices: [Vec<usize>; 4],
    pub assembly_lab_leaves: [Vec<FourVector>; 4],
}

impl SolvedT0Tree {
    /// Path of frame IDs from `LAB` (excluded) down to `target` (included).
    pub(crate) fn path_from_lab(target: usize) -> Vec<usize> {
        let mut chain = Vec::with_capacity(6);
        let mut node = target;
        while node != frame_idx::LAB {
            chain.push(node);
            node = T0_PARENT[node];
        }
        chain.reverse();
        chain
    }

    /// Exact `RestFrame::GetFourVector(dest)` (`RestFrame.cc:451-488`) for any static frame.
    pub(crate) fn four_vector_in(&self, frame: usize, target: usize) -> FourVector {
        let mut v = self.stored[frame];
        if v.e <= MIN_FRAME_ENERGY {
            return FourVector::ZERO;
        }
        let prod = T0_PARENT[frame];
        if target == prod {
            return v;
        }
        let src_path = Self::path_from_lab(prod);
        let dst_path = Self::path_from_lab(target);
        let mut common = 0;
        let lim = src_path.len().min(dst_path.len());
        while common < lim && src_path[common] == dst_path[common] {
            common += 1;
        }
        for &step in src_path[common..].iter().rev() {
            let b = self.beta_in_parent[step];
            if b.mag() < 1.0 {
                v = v.boost(b);
            }
        }
        for &step in &dst_path[common..] {
            let b = self.beta_in_parent[step];
            if b.mag() < 1.0 {
                v = v.boost(-b);
            }
        }
        v
    }

    /// Exact `RestFrame::GetTransverseFourVector(*target)` (`RestFrame.cc:633-671`)
    /// with default `axis = Z_AXIS` and `axis_frame = LAB`.
    pub(crate) fn transverse_four_vector_in(&self, frame: usize, target: usize) -> FourVector {
        let axis = Vec3::Z_AXIS;
        if target == frame_idx::LAB {
            return self.lab[frame].transverse_projected(axis);
        }
        let mut p_this = self.lab[frame];
        let mut p_frame = self.lab[target];
        let boost_par = axis.scale(p_frame.boost_vector().dot(axis));
        p_this = p_this.boost(-boost_par);
        p_frame = p_frame.boost(-boost_par);
        let boost_perp = p_frame.boost_vector();
        p_this = p_this.boost(-boost_perp);
        p_this.transverse_projected(axis)
    }

    /// Exact `RestFrame::GetVisibleFourVector(LAB)` (`RestFrame.cc:490-515`) using
    /// the dynamically assembled visible leaves in C++ DFS traversal order.
    pub(crate) fn visible_four_vector_in_lab(&self, frame: usize) -> FourVector {
        let mut tot = FourVector::ZERO;
        let groups: &[usize] = match frame {
            frame_idx::LAB | frame_idx::CM | frame_idx::S => &[0, 1, 2, 3],
            frame_idx::X2A => &[0, 1],
            frame_idx::X2B => &[2, 3],
            frame_idx::SJA => &[0],
            frame_idx::SLA => &[1],
            frame_idx::SJB => &[2],
            frame_idx::SLB => &[3],
            frame_idx::ISR => return self.lab[frame_idx::ISR],
            _ => return self.lab[frame],
        };
        for &g in groups {
            for &leaf in &self.assembly_lab_leaves[g] {
                tot += leaf;
            }
        }
        if frame == frame_idx::CM || frame == frame_idx::LAB {
            tot += self.lab[frame_idx::ISR];
        }
        tot
    }

    /// Exact `RestFrame::GetCosDecayAngle(other)` (`RestFrame.cc:912-931`).
    pub(crate) fn cos_decay_angle(&self, frame: usize, other: Option<usize>) -> f64 {
        let v1 = if frame == frame_idx::LAB {
            Vec3::Z_AXIS
        } else {
            (-self.beta_in_parent[frame]).unit()
        };
        let target = match other {
            Some(f) => f,
            None => match frame {
                frame_idx::LAB => frame_idx::CM,
                frame_idx::CM => frame_idx::S,
                frame_idx::S => frame_idx::X2A,
                frame_idx::X2A => frame_idx::SJA,
                frame_idx::X2B => frame_idx::SJB,
                _ => return 0.0,
            },
        };
        let v2 = self.four_vector_in(target, frame).vect().unit();
        v1.dot(v2)
    }

    /// Exact `RestFrame::GetDeltaPhiDecayAngle()` (`RestFrame.cc:997-1021`, `axis = Z_AXIS`, `frame = LAB`).
    pub(crate) fn delta_phi_decay_angle(&self, frame: usize) -> f64 {
        if frame == frame_idx::LAB {
            return 0.0;
        }
        let child0 = match frame {
            frame_idx::CM => frame_idx::S,
            frame_idx::S => frame_idx::X2A,
            frame_idx::X2A => frame_idx::SJA,
            frame_idx::X2B => frame_idx::SJB,
            _ => return 0.0,
        };
        let axis = Vec3::Z_AXIS;
        let mut p_this = self.lab[frame];
        let mut p_child = self.lab[child0];
        let boost_par = axis.scale(p_this.boost_vector().dot(axis));
        p_this = p_this.boost(-boost_par);
        p_child = p_child.boost(-boost_par);
        let boost_perp = p_this.boost_vector();
        p_child = p_child.boost(-boost_perp);
        let v1 = boost_perp - axis.scale(boost_perp.dot(axis));
        let v2 = p_child.vect() - axis.scale(p_child.vect().dot(axis));
        v1.angle(v2)
    }

    /// Exact `RestFrame::GetDeltaPhiBoostVisible()` (`RestFrame.cc:1026-1046`, `axis = Z_AXIS`, `frame = LAB`).
    pub(crate) fn delta_phi_boost_visible(&self, frame: usize) -> f64 {
        let axis = Vec3::Z_AXIS;
        let mut p_vis = self.visible_four_vector_in_lab(frame);
        let mut p_this = self.lab[frame];
        let boost_par = axis.scale(p_this.boost_vector().dot(axis));
        p_this = p_this.boost(-boost_par);
        p_vis = p_vis.boost(-boost_par);
        let boost_perp = p_this.boost_vector();
        p_vis = p_vis.boost(-boost_perp);
        let v = p_vis.vect() - axis.scale(p_vis.vect().dot(axis));
        v.angle(boost_perp)
    }
}

/// Diagnostic vectors captured alongside [`JetsLepsIsrOutput`] for Phase 4 introspection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct T0ObservableDiagnostics {
    pub axis_d: Vec3,
    pub boost_vis: Vec3,
    pub boost_inv: Vec3,
    pub x2a_perp: FourVector,
    pub x2b_perp: FourVector,
    pub v_p_isr_cm: Vec3,
    pub v_p_inv_cm: Vec3,
}

/// Reconstructs the exact `t = 0` tree with mutable per-element state transport down and up
/// (`ReconstructionFrame.cc:262-335`, `SelfAssemblingRecoFrame.cc:111-299`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_t0_tree(
    norm_jets: &[FourVector],
    norm_leps: &[FourVector],
    isr_mask: u64,
    lep_mask: u64,
    sjet_mask: u64,
    x1a_init: FourVector,
    x1b_init: FourVector,
    ws: &mut JetsLepsIsrWorkspace,
) -> SolvedT0Tree {
    // Populate individual element states in exact input index order.
    ws.state_isr.clear();
    ws.state_ja.clear();
    ws.state_jb.clear();
    ws.state_la.clear();
    ws.state_lb.clear();

    let mut orig_ja = Vec::new();
    let mut orig_jb = Vec::new();
    let mut orig_la = Vec::new();
    let mut orig_lb = Vec::new();

    let mut s_pos = 0usize;
    for (i, &j) in norm_jets.iter().enumerate() {
        if ((isr_mask >> i) & 1) == 0 {
            ws.state_isr.push(j);
        } else {
            if ((sjet_mask >> s_pos) & 1) == 0 {
                ws.state_ja.push(j);
                orig_ja.push(i);
            } else {
                ws.state_jb.push(j);
                orig_jb.push(i);
            }
            s_pos += 1;
        }
    }
    for (i, &l) in norm_leps.iter().enumerate() {
        if ((lep_mask >> i) & 1) == 0 {
            ws.state_la.push(l);
            orig_la.push(i);
        } else {
            ws.state_lb.push(l);
            orig_lb.push(i);
        }
    }

    let mut state_x1a = x1a_init;
    let mut state_x1b = x1b_init;

    let mut stored = [FourVector::ZERO; frame_idx::COUNT];
    let mut beta_in_parent = [Vec3::ZERO; frame_idx::COUNT];

    #[inline]
    fn sum_slice(s: &[FourVector]) -> FourVector {
        let mut tot = FourVector::ZERO;
        for &v in s {
            tot += v;
        }
        tot
    }

    #[inline]
    fn boost_slice(s: &mut [FourVector], b: Vec3) {
        if b.mag() < 1.0 {
            for v in s.iter_mut() {
                *v = v.boost(b).state_clamped();
            }
        }
    }

    #[inline]
    fn boost_single(v: &mut FourVector, b: Vec3) {
        if b.mag() < 1.0 {
            *v = v.boost(b).state_clamped();
        }
    }

    #[inline]
    fn child_boost(p: FourVector, is_terminal: bool) -> Vec3 {
        if is_terminal || p.m() <= MIN_BOOSTABLE_MASS {
            Vec3::ZERO
        } else {
            p.boost_vector()
        }
    }

    // ---- 1. LAB -> CM ----
    // ReconstructionFrame::InitializeGroupStates: DFS visible then DFS invisible:
    // CM child states = [Ja, La, Jb, Lb, ISR, X1a, X1b].
    let p_cm = sum_slice(&ws.state_ja)
        + sum_slice(&ws.state_la)
        + sum_slice(&ws.state_jb)
        + sum_slice(&ws.state_lb)
        + sum_slice(&ws.state_isr)
        + state_x1a
        + state_x1b;
    let b_cm = child_boost(p_cm, false);
    beta_in_parent[frame_idx::CM] = b_cm;
    stored[frame_idx::CM] = p_cm.state_clamped();
    stored[frame_idx::LAB] = stored[frame_idx::CM];

    // Boost CM states into CM frame.
    let neg_b_cm = -b_cm;
    boost_slice(&mut ws.state_ja, neg_b_cm);
    boost_slice(&mut ws.state_la, neg_b_cm);
    boost_slice(&mut ws.state_jb, neg_b_cm);
    boost_slice(&mut ws.state_lb, neg_b_cm);
    boost_slice(&mut ws.state_isr, neg_b_cm);
    boost_single(&mut state_x1a, neg_b_cm);
    boost_single(&mut state_x1b, neg_b_cm);

    // ---- 2. CM -> {S, ISR} ----
    // S child states = [Ja, La, Jb, Lb, X1a, X1b]; ISR child states = [ISR].
    let p_s = sum_slice(&ws.state_ja)
        + sum_slice(&ws.state_la)
        + sum_slice(&ws.state_jb)
        + sum_slice(&ws.state_lb)
        + state_x1a
        + state_x1b;
    let b_s = child_boost(p_s, false);
    beta_in_parent[frame_idx::S] = b_s;
    stored[frame_idx::S] = p_s.state_clamped();

    let p_isr = sum_slice(&ws.state_isr);
    beta_in_parent[frame_idx::ISR] = Vec3::ZERO;
    stored[frame_idx::ISR] = p_isr.state_clamped();

    // Boost S states into S frame.
    let neg_b_s = -b_s;
    boost_slice(&mut ws.state_ja, neg_b_s);
    boost_slice(&mut ws.state_la, neg_b_s);
    boost_slice(&mut ws.state_jb, neg_b_s);
    boost_slice(&mut ws.state_lb, neg_b_s);
    boost_single(&mut state_x1a, neg_b_s);
    boost_single(&mut state_x1b, neg_b_s);

    // ---- 3. S -> {X2a, X2b} ----
    // X2a states = [Ja, La, X1a]; X2b states = [Jb, Lb, X1b].
    let p_x2a = sum_slice(&ws.state_ja) + sum_slice(&ws.state_la) + state_x1a;
    let b_x2a = child_boost(p_x2a, false);
    beta_in_parent[frame_idx::X2A] = b_x2a;
    stored[frame_idx::X2A] = p_x2a.state_clamped();

    let p_x2b = sum_slice(&ws.state_jb) + sum_slice(&ws.state_lb) + state_x1b;
    let b_x2b = child_boost(p_x2b, false);
    beta_in_parent[frame_idx::X2B] = b_x2b;
    stored[frame_idx::X2B] = p_x2b.state_clamped();

    // ---- 4. X2a -> {sJa, sLa, X1a} ----
    let neg_b_x2a = -b_x2a;
    boost_slice(&mut ws.state_ja, neg_b_x2a);
    boost_slice(&mut ws.state_la, neg_b_x2a);
    boost_single(&mut state_x1a, neg_b_x2a);

    let p_sja = sum_slice(&ws.state_ja);
    let b_sja = child_boost(p_sja, false);
    beta_in_parent[frame_idx::SJA] = b_sja;
    stored[frame_idx::SJA] = p_sja.state_clamped();

    let p_sla = sum_slice(&ws.state_la);
    let b_sla = child_boost(p_sla, false);
    beta_in_parent[frame_idx::SLA] = b_sla;
    stored[frame_idx::SLA] = p_sla.state_clamped();

    beta_in_parent[frame_idx::X1A] = Vec3::ZERO;
    stored[frame_idx::X1A] = state_x1a.state_clamped();

    // sJa disassembled pass -> Ja, then self-assembly snapshot
    boost_slice(&mut ws.state_ja, -b_sja);
    let p_ja = sum_slice(&ws.state_ja);
    stored[frame_idx::JA] = p_ja.state_clamped();
    let (rec_sja, leaves_sja) = run_self_assembly(&ws.state_ja, &[b_sja, b_x2a, b_s, b_cm]);
    boost_slice(&mut ws.state_ja, b_sja);

    // sLa disassembled pass -> La, then self-assembly snapshot
    boost_slice(&mut ws.state_la, -b_sla);
    let p_la = sum_slice(&ws.state_la);
    stored[frame_idx::LA] = p_la.state_clamped();
    let (rec_sla, leaves_sla) = run_self_assembly(&ws.state_la, &[b_sla, b_x2a, b_s, b_cm]);
    boost_slice(&mut ws.state_la, b_sla);

    // Boost X2a states back to S frame (maintaining exact C++ round-trip symmetry).
    boost_slice(&mut ws.state_ja, b_x2a);
    boost_slice(&mut ws.state_la, b_x2a);
    boost_single(&mut state_x1a, b_x2a);

    // ---- 5. X2b -> {sJb, sLb, X1b} ----
    let neg_b_x2b = -b_x2b;
    boost_slice(&mut ws.state_jb, neg_b_x2b);
    boost_slice(&mut ws.state_lb, neg_b_x2b);
    boost_single(&mut state_x1b, neg_b_x2b);

    let p_sjb = sum_slice(&ws.state_jb);
    let b_sjb = child_boost(p_sjb, false);
    beta_in_parent[frame_idx::SJB] = b_sjb;
    stored[frame_idx::SJB] = p_sjb.state_clamped();

    let p_slb = sum_slice(&ws.state_lb);
    let b_slb = child_boost(p_slb, false);
    beta_in_parent[frame_idx::SLB] = b_slb;
    stored[frame_idx::SLB] = p_slb.state_clamped();

    beta_in_parent[frame_idx::X1B] = Vec3::ZERO;
    stored[frame_idx::X1B] = state_x1b.state_clamped();

    // sJb disassembled pass -> Jb, then self-assembly
    boost_slice(&mut ws.state_jb, -b_sjb);
    let p_jb = sum_slice(&ws.state_jb);
    stored[frame_idx::JB] = p_jb.state_clamped();
    let (rec_sjb, leaves_sjb) = run_self_assembly(&ws.state_jb, &[b_sjb, b_x2b, b_s, b_cm]);
    boost_slice(&mut ws.state_jb, b_sjb);

    // sLb disassembled pass -> Lb, then self-assembly
    boost_slice(&mut ws.state_lb, -b_slb);
    let p_lb = sum_slice(&ws.state_lb);
    stored[frame_idx::LB] = p_lb.state_clamped();
    let (rec_slb, leaves_slb) = run_self_assembly(&ws.state_lb, &[b_slb, b_x2b, b_s, b_cm]);
    boost_slice(&mut ws.state_lb, b_slb);

    let mut tree = SolvedT0Tree {
        stored,
        beta_in_parent,
        lab: [FourVector::ZERO; frame_idx::COUNT],
        assembly_records: [rec_sja, rec_sla, rec_sjb, rec_slb],
        assembly_orig_indices: [orig_ja, orig_la, orig_jb, orig_lb],
        assembly_lab_leaves: [leaves_sja, leaves_sla, leaves_sjb, leaves_slb],
    };
    for f in 0..frame_idx::COUNT {
        tree.lab[f] = tree.four_vector_in(f, frame_idx::LAB);
    }
    tree
}

/// Computes all `t = 0` (`JetsLeps_ISR`) observables and Phase 4 diagnostic vectors
/// from a reconstructed [`SolvedT0Tree`] and original inputs.
pub(crate) fn compute_t0_observables(
    input: EventInputRef<'_>,
    isr_mask: u64,
    lep_mask: u64,
    sjet_mask: u64,
    tree: &SolvedT0Tree,
) -> (JetsLepsIsrOutput, T0ObservableDiagnostics) {
    // Post-reconstruction lab four-vectors determine hemisphere mass ordering (BSideIsA).
    let b_side_is_a = (tree.lab[frame_idx::LB] + tree.lab[frame_idx::JB]).m()
        > (tree.lab[frame_idx::LA] + tree.lab[frame_idx::JA]).m();

    // Build relabeled index lists & counts in input index order.
    let nj = input.jets.len();
    let nl = input.leptons.len();
    let has_btag = !input.jet_is_btag.is_empty();

    let mut index_jet_isr = Vec::with_capacity(nj);
    let mut index_jet_s = Vec::with_capacity(nj);
    let mut index_jet_a = Vec::with_capacity(nj);
    let mut index_jet_b = Vec::with_capacity(nj);
    let mut n_bjet_isr = 0usize;
    let mut n_bjet_s = 0usize;
    let mut n_bjet_a = 0usize;
    let mut n_bjet_b = 0usize;

    let mut s_pos = 0usize;
    for i in 0..nj {
        let is_b = has_btag && input.jet_is_btag[i];
        if ((isr_mask >> i) & 1) == 0 {
            index_jet_isr.push(i);
            if is_b {
                n_bjet_isr += 1;
            }
        } else {
            let raw_is_b = ((sjet_mask >> s_pos) & 1) != 0;
            s_pos += 1;
            let relabeled_is_a = raw_is_b == b_side_is_a;
            index_jet_s.push(i);
            if is_b {
                n_bjet_s += 1;
            }
            if relabeled_is_a {
                index_jet_a.push(i);
                if is_b {
                    n_bjet_a += 1;
                }
            } else {
                index_jet_b.push(i);
                if is_b {
                    n_bjet_b += 1;
                }
            }
        }
    }

    let mut index_lep_s = Vec::with_capacity(nl);
    let mut index_lep_a = Vec::with_capacity(nl);
    let mut index_lep_b = Vec::with_capacity(nl);
    for i in 0..nl {
        index_lep_s.push(i);
        let raw_is_b = ((lep_mask >> i) & 1) != 0;
        let relabeled_is_a = raw_is_b == b_side_is_a;
        if relabeled_is_a {
            index_lep_a.push(i);
        } else {
            index_lep_b.push(i);
        }
    }

    // Lab leptonic energy fraction over all S-system visible objects.
    let mut e_lep = 0.0_f64;
    for l in input.leptons {
        e_lep += l.e;
    }
    let mut e_had = 0.0_f64;
    for &idx in &index_jet_s {
        e_had += input.jets[idx].e;
    }
    let lephad_e_ratio = e_lep / (e_lep + e_had);

    // Leading S-system jet soft-pT indicator (true when Njet_S == 0 or pT_lead < 45 GeV).
    let lead_sjet_pt45 = index_jet_s.is_empty() || input.jets[index_jet_s[0]].pt() < 45.0;

    // CM & S lab-frame and decay-angle observables.
    let cm_lab = tree.lab[frame_idx::CM];
    let s_lab = tree.lab[frame_idx::S];
    let pt_cm = cm_lab.pt();
    let eta_cm = cm_lab.eta();
    let phi_cm = cm_lab.phi();
    let m_cm = cm_lab.m();
    let pz_cm = cm_lab.pz;
    let cos_cm = tree.cos_decay_angle(frame_idx::CM, None);
    let dphi_cm = tree.delta_phi_decay_angle(frame_idx::CM);
    let dphi_cm_i = tree.delta_phi_boost_visible(frame_idx::CM);

    let vp_s_cm = tree.four_vector_in(frame_idx::S, frame_idx::CM);
    let p_s = vp_s_cm.p();
    let m_s = tree.stored[frame_idx::S].m();
    let cos_s = tree.cos_decay_angle(frame_idx::S, None);
    let dphi_s = tree.delta_phi_decay_angle(frame_idx::S);
    let dphi_si = tree.delta_phi_boost_visible(frame_idx::S);
    let pt_s = s_lab.pt();
    let eta_s = s_lab.eta();
    let phi_s = s_lab.phi();
    let pz_s = s_lab.pz;

    // Lab azimuthal separation between assembled visible S leaves and MET.
    let s_vis_lab = tree.visible_four_vector_in_lab(frame_idx::S);
    let dphi_met_v = s_vis_lab.vect().delta_phi(input.met);

    // Hemisphere parent/visible masses and lab decay-angle cosines.
    let raw_m_x2a = tree.stored[frame_idx::X2A].m();
    let raw_m_x2b = tree.stored[frame_idx::X2B].m();
    let (m_x2a, m_x2b) = if b_side_is_a {
        (raw_m_x2b, raw_m_x2a)
    } else {
        (raw_m_x2a, raw_m_x2b)
    };

    let m_v = s_vis_lab.m();
    let raw_m_va = tree.visible_four_vector_in_lab(frame_idx::X2A).m();
    let raw_m_vb = tree.visible_four_vector_in_lab(frame_idx::X2B).m();
    let (m_va, m_vb) = if b_side_is_a {
        (raw_m_vb, raw_m_va)
    } else {
        (raw_m_va, raw_m_vb)
    };

    let raw_m_ja = tree.stored[frame_idx::JA].m();
    let raw_m_jb = tree.stored[frame_idx::JB].m();
    let raw_m_la = tree.stored[frame_idx::LA].m();
    let raw_m_lb = tree.stored[frame_idx::LB].m();
    let raw_cos_ja = tree.cos_decay_angle(frame_idx::SJA, Some(frame_idx::LAB));
    let raw_cos_jb = tree.cos_decay_angle(frame_idx::SJB, Some(frame_idx::LAB));
    let raw_cos_la = tree.cos_decay_angle(frame_idx::SLA, Some(frame_idx::LAB));
    let raw_cos_lb = tree.cos_decay_angle(frame_idx::SLB, Some(frame_idx::LAB));
    let (m_ja, m_jb, m_la, m_lb, cos_ja, cos_jb, cos_la, cos_lb) = if b_side_is_a {
        (
            raw_m_jb, raw_m_ja, raw_m_lb, raw_m_la, raw_cos_jb, raw_cos_ja, raw_cos_lb, raw_cos_la,
        )
    } else {
        (
            raw_m_ja, raw_m_jb, raw_m_la, raw_m_lb, raw_cos_ja, raw_cos_jb, raw_cos_la, raw_cos_lb,
        )
    };

    // Parallel-boost-removed transverse observables Mperp & gammaT.
    let mut vp_ja_s = tree.four_vector_in(frame_idx::JA, frame_idx::S);
    let mut vp_jb_s = tree.four_vector_in(frame_idx::JB, frame_idx::S);
    let mut vp_la_s = tree.four_vector_in(frame_idx::LA, frame_idx::S);
    let mut vp_lb_s = tree.four_vector_in(frame_idx::LB, frame_idx::S);
    let mut vp_ia_s = tree.four_vector_in(frame_idx::X1A, frame_idx::S);
    let mut vp_ib_s = tree.four_vector_in(frame_idx::X1B, frame_idx::S);

    let p_x2 = (vp_ja_s + vp_la_s + vp_ia_s).p();

    let da_boost = vp_s_cm.vect().unit();
    let bv_raw = (vp_ja_s + vp_la_s + vp_jb_s + vp_lb_s).boost_vector();
    let bi_raw = (vp_ia_s + vp_ib_s).boost_vector();
    let boost_vis = da_boost.scale(bv_raw.dot(da_boost));
    let boost_inv = da_boost.scale(bi_raw.dot(da_boost));

    #[inline]
    fn remove_boost(v: FourVector, b: Vec3) -> FourVector {
        let mag = b.mag();
        if !mag.is_nan() && mag < 1.0 {
            v.boost(-b)
        } else {
            FourVector::from_vect_m(Vec3::ZERO, clamp_nonneg(v.m()))
        }
    }

    vp_ja_s = remove_boost(vp_ja_s, boost_vis);
    vp_jb_s = remove_boost(vp_jb_s, boost_vis);
    vp_la_s = remove_boost(vp_la_s, boost_vis);
    vp_lb_s = remove_boost(vp_lb_s, boost_vis);
    vp_ia_s = remove_boost(vp_ia_s, boost_inv);
    vp_ib_s = remove_boost(vp_ib_s, boost_inv);

    let raw_x2a_perp = vp_ja_s + vp_la_s + vp_ia_s;
    let raw_x2b_perp = vp_jb_s + vp_lb_s + vp_ib_s;
    let p_x2_boost_t = raw_x2a_perp.p();
    let (x2a_perp, x2b_perp) = if b_side_is_a {
        (raw_x2b_perp, raw_x2a_perp)
    } else {
        (raw_x2a_perp, raw_x2b_perp)
    };
    let m_x2a_boost_t = x2a_perp.m();
    let m_x2b_boost_t = x2b_perp.m();
    let m_perp =
        (m_x2a_boost_t * m_x2a_boost_t + m_x2b_boost_t * m_x2b_boost_t).sqrt() / 2.0_f64.sqrt();
    let gamma_t = 2.0 * m_perp
        / ((m_x2a_boost_t * m_x2a_boost_t + p_x2_boost_t * p_x2_boost_t).sqrt()
            + (m_x2b_boost_t * m_x2b_boost_t + p_x2_boost_t * p_x2_boost_t).sqrt());

    // ISR recoil scale and invisible-projection ratio observables.
    let v_p_isr = vp_s_cm.vect();
    let v_p_inv = (tree.four_vector_in(frame_idx::X1A, frame_idx::CM)
        + tree.four_vector_in(frame_idx::X1B, frame_idx::CM))
    .vect();
    let m_isr = tree.stored[frame_idx::ISR].m();
    let r_isr = v_p_inv.dot(v_p_isr.unit()).abs() / v_p_isr.mag();
    let p_isr = v_p_isr.mag();

    let v_pt_isr = tree
        .transverse_four_vector_in(frame_idx::S, frame_idx::CM)
        .vect();
    let v_pt_inv = (tree.transverse_four_vector_in(frame_idx::X1A, frame_idx::CM)
        + tree.transverse_four_vector_in(frame_idx::X1B, frame_idx::CM))
    .vect();
    let pt_isr = v_pt_isr.mag();
    let r_isr_t = v_pt_inv.dot(v_pt_isr.unit()).abs() / v_pt_isr.mag();

    // Massless CM and CM-perpendicular mass-scale observables.
    let vp_ja_cm = tree.four_vector_in(frame_idx::JA, frame_idx::CM);
    let vp_jb_cm = tree.four_vector_in(frame_idx::JB, frame_idx::CM);
    let vp_la_cm = tree.four_vector_in(frame_idx::LA, frame_idx::CM);
    let vp_lb_cm = tree.four_vector_in(frame_idx::LB, frame_idx::CM);
    let vp_ia_cm = tree.four_vector_in(frame_idx::X1A, frame_idx::CM);
    let vp_ib_cm = tree.four_vector_in(frame_idx::X1B, frame_idx::CM);

    #[inline]
    fn perp_massless(v: FourVector, axis: Vec3) -> FourVector {
        let p = v.vect();
        let perp = p - axis.scale(p.dot(axis));
        FourVector::from_pt_eta_phi_m(perp.perp(), perp.eta(), perp.phi(), 0.0)
    }

    #[inline]
    fn cm_massless(v: FourVector) -> FourVector {
        FourVector::from_pt_eta_phi_m(v.pt(), v.eta(), v.phi(), 0.0)
    }

    let ja_p0 = perp_massless(vp_ja_cm, da_boost);
    let jb_p0 = perp_massless(vp_jb_cm, da_boost);
    let la_p0 = perp_massless(vp_la_cm, da_boost);
    let lb_p0 = perp_massless(vp_lb_cm, da_boost);
    let ia_p0 = perp_massless(vp_ia_cm, da_boost);
    let ib_p0 = perp_massless(vp_ib_cm, da_boost);

    let m_s_perp_cm0 = (ja_p0 + jb_p0 + la_p0 + lb_p0 + ia_p0 + ib_p0).m();
    let raw_ma_p0 = (ja_p0 + la_p0 + ia_p0).m();
    let raw_mb_p0 = (jb_p0 + lb_p0 + ib_p0).m();
    let (m_a_perp_cm0, m_b_perp_cm0) = if b_side_is_a {
        (raw_mb_p0, raw_ma_p0)
    } else {
        (raw_ma_p0, raw_mb_p0)
    };
    let m_q_perp_cm0 = ((m_a_perp_cm0 * m_a_perp_cm0 + m_b_perp_cm0 * m_b_perp_cm0) / 2.0).sqrt();
    let gamma_perp_cm0 = 2.0 * m_q_perp_cm0 / m_s_perp_cm0;

    let ja_0 = cm_massless(vp_ja_cm);
    let jb_0 = cm_massless(vp_jb_cm);
    let la_0 = cm_massless(vp_la_cm);
    let lb_0 = cm_massless(vp_lb_cm);
    let ia_0 = cm_massless(vp_ia_cm);
    let ib_0 = cm_massless(vp_ib_cm);

    let m_s_cm0 = (ja_0 + jb_0 + la_0 + lb_0 + ia_0 + ib_0).m();
    let raw_ma_0 = (ja_0 + la_0 + ia_0).m();
    let raw_mb_0 = (jb_0 + lb_0 + ib_0).m();
    let (m_a_cm0, m_b_cm0) = if b_side_is_a {
        (raw_mb_0, raw_ma_0)
    } else {
        (raw_ma_0, raw_mb_0)
    };
    let m_q_cm0 = ((m_a_cm0 * m_a_cm0 + m_b_cm0 * m_b_cm0) / 2.0).sqrt();
    let gamma_cm0 = 2.0 * m_q_cm0 / m_s_cm0;

    let m_qv = (((tree.lab[frame_idx::JA] + tree.lab[frame_idx::LA]).m2()
        + (tree.lab[frame_idx::JB] + tree.lab[frame_idx::LB]).m2())
        / 2.0)
        .sqrt();
    let gamma_v = 2.0 * m_qv / m_s_cm0;

    let cos_decay_angle_s = cos_s;
    let raw_cos_pa = tree.cos_decay_angle(frame_idx::X2A, None);
    let raw_cos_pb = tree.cos_decay_angle(frame_idx::X2B, None);
    let (cos_decay_angle_pa, cos_decay_angle_pb) = if b_side_is_a {
        (raw_cos_pb, raw_cos_pa)
    } else {
        (raw_cos_pa, raw_cos_pb)
    };

    let n_jet_isr = index_jet_isr.len();
    let n_jet_s = index_jet_s.len();
    let n_jet_a = index_jet_a.len();
    let n_jet_b = index_jet_b.len();
    let n_lep_s = index_lep_s.len();
    let n_lep_a = index_lep_a.len();
    let n_lep_b = index_lep_b.len();

    let output = JetsLepsIsrOutput {
        pt_isr,
        r_isr,
        m_perp,
        gamma_t,
        pt_cm,
        pz_cm,
        dphi_cm_i,
        dphi_met_v,
        lephad_e_ratio,
        lead_sjet_pt45,
        b_side_is_a,
        index_jet_isr,
        index_jet_s,
        index_jet_a,
        index_jet_b,
        index_lep_s,
        index_lep_a,
        index_lep_b,
        n_jet_isr,
        n_jet_s,
        n_jet_a,
        n_jet_b,
        n_bjet_isr,
        n_bjet_s,
        n_bjet_a,
        n_bjet_b,
        n_lep_s,
        n_lep_a,
        n_lep_b,
        eta_cm,
        phi_cm,
        m_cm,
        cos_cm,
        dphi_cm,
        p_s,
        m_s,
        cos_s,
        dphi_s,
        dphi_si,
        pt_s,
        eta_s,
        phi_s,
        pz_s,
        m_x2a,
        m_x2b,
        m_v,
        m_va,
        m_vb,
        m_ja,
        m_jb,
        m_la,
        m_lb,
        cos_ja,
        cos_jb,
        cos_la,
        cos_lb,
        p_isr,
        m_isr,
        r_isr_t,
        p_x2,
        p_x2_boost_t,
        m_x2a_boost_t,
        m_x2b_boost_t,
        m_s_perp_cm0,
        m_a_perp_cm0,
        m_b_perp_cm0,
        m_q_perp_cm0,
        gamma_perp_cm0,
        m_s_cm0,
        m_a_cm0,
        m_b_cm0,
        m_q_cm0,
        gamma_cm0,
        m_qv,
        gamma_v,
        cos_decay_angle_s,
        cos_decay_angle_pa,
        cos_decay_angle_pb,
    };

    let diag = T0ObservableDiagnostics {
        axis_d: da_boost,
        boost_vis,
        boost_inv,
        x2a_perp,
        x2b_perp,
        v_p_isr_cm: v_p_isr,
        v_p_inv_cm: v_p_inv,
    };

    (output, diag)
}

/// Core fast-path solver using reusable workspace buffers (zero allocations in combinatoric loop).
fn solve_with_workspace(
    input: EventInputRef<'_>,
    ws: &mut JetsLepsIsrWorkspace,
) -> Result<JetsLepsIsrOutput, RjrError> {
    validate_t0_input(input)?;

    let nj = input.jets.len();
    let nl = input.leptons.len();

    ws.norm_jets.clear();
    ws.norm_jets
        .extend(input.jets.iter().copied().map(normalize_input));
    ws.norm_leps.clear();
    ws.norm_leps
        .extend(input.leptons.iter().copied().map(normalize_input));

    fill_subset_sums(&ws.norm_jets, &mut ws.jet_subsets);
    fill_subset_sums(&ws.norm_leps, &mut ws.lep_subsets);

    let full_jet_mask = (1usize << nj) - 1;
    let full_lep_mask = (1usize << nl) - 1;
    let n_lep_comb = 1usize << nl;
    let leps_total = ws.lep_subsets[full_lep_mask];

    let mut best_outer = f64::INFINITY;
    let mut have_outer = false;
    let mut best_isr_mask = 0u64;
    let mut best_lep_mask = 0u64;
    let mut best_sjet_mask = 0u64;
    let mut best_va = FourVector::ZERO;
    let mut best_vb = FourVector::ZERO;
    let mut best_inv = FourVector::ZERO;

    // Outer loop: CombSplit_ISR (c = 0 .. 2^nj - 2; c = full_jet_mask rejected by ISR >= 1).
    for isr_code in 0..full_jet_mask {
        let isr_sum = ws.jet_subsets[full_jet_mask ^ isr_code];
        let jets_s_sum = ws.jet_subsets[isr_code];

        // Gather S-jets in ascending index order and build exact subset sums.
        ws.sjet_buf.clear();
        ws.sjet_indices.clear();
        for i in 0..nj {
            if ((isr_code >> i) & 1) != 0 {
                ws.sjet_buf.push(ws.norm_jets[i]);
                ws.sjet_indices.push(i);
            }
        }
        let n_s = ws.sjet_buf.len();
        fill_subset_sums(&ws.sjet_buf, &mut ws.sjet_subsets);
        let full_s_mask = (1usize << n_s) - 1;
        let n_s_comb = 1usize << n_s;

        // Inner loop: CombSplit_L (outer) x CombSplit_J (inner), lepton-major tie-breaking!
        // Both minimize M^2(Ja + La) + M^2(Jb + Lb), strict `<` keeps earliest code.
        let mut inner_min = f64::INFINITY;
        let mut have_inner = false;
        let mut win_lep = 0usize;
        let mut win_sjet = 0usize;
        let mut win_va = FourVector::ZERO;
        let mut win_vb = FourVector::ZERO;

        for l_code in 0..n_lep_comb {
            let la = ws.lep_subsets[full_lep_mask ^ l_code];
            let lb = ws.lep_subsets[l_code];
            for j_code in 0..n_s_comb {
                let ja = ws.sjet_subsets[full_s_mask ^ j_code];
                let jb = ws.sjet_subsets[j_code];
                let va = ja + la;
                let vb = jb + lb;
                let metric = va.m2() + vb.m2();
                if !have_inner || metric < inner_min {
                    have_inner = true;
                    inner_min = metric;
                    win_lep = l_code;
                    win_sjet = j_code;
                    win_va = va;
                    win_vb = vb;
                }
            }
        }

        // InvM -> InvEta inside CombSplit_ISR (with exact collapsed S-jet + all-lepton sum order).
        let m_i = minimum_mass(win_va, win_vb);
        let inv_m = set_mass_inv(input.met, m_i);
        let inv_eta = set_rapidity_inv(inv_m, jets_s_sum + leps_total);

        let outer = outer_transverse_metric(isr_sum, jets_s_sum, leps_total, inv_eta);
        if !have_outer || outer < best_outer {
            have_outer = true;
            best_outer = outer;
            best_isr_mask = isr_code as u64;
            best_lep_mask = win_lep as u64;
            best_sjet_mask = win_sjet as u64;
            best_va = win_va;
            best_vb = win_vb;
            best_inv = inv_eta;
        }
    }

    // InvSplit runs once at top level for the winning assignment.
    let split = split_invisible(best_inv, best_va, best_vb);

    // Clone normalized slices out of ws before mutable tree transport (small stack/heap copies <= 20).
    let norm_jets = ws.norm_jets.clone();
    let norm_leps = ws.norm_leps.clone();
    let tree = reconstruct_t0_tree(
        &norm_jets,
        &norm_leps,
        best_isr_mask,
        best_lep_mask,
        best_sjet_mask,
        split.x1a,
        split.x1b,
        ws,
    );

    let (output, _) =
        compute_t0_observables(input, best_isr_mask, best_lep_mask, best_sjet_mask, &tree);
    Ok(output)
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
        if !path.exists() {
            return;
        }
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
