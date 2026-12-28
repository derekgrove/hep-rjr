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
use crate::kernels::{self, MinMassesSq2BodyBranch};
use crate::lorentz::{clamp_nonneg, FourVector, Vec3};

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

/// Maximum allowed absolute magnitude for any input four-vector or MET component (`1e70`),
/// preventing `p^2` and `p^4` (`get_p`, `Vec3::angle`) overflow to `inf` / `NaN` inside kinematics.
pub(crate) const MAX_INPUT_MAGNITUDE: f64 = 1e70;

/// Minimum invariant mass below which `ReconstructionFrame::ReconstructFrame`
/// (`ReconstructionFrame.cc:278`) zeroes a child's boost vector.
pub(crate) const MIN_BOOSTABLE_MASS: f64 = 1e-5;

/// Minimum energy floor below which `RestFrame::GetFourVector` (`RestFrame.cc:468`)
/// returns a zero four-vector.
pub(crate) const MIN_FRAME_ENERGY: f64 = 1e-8;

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
///
/// Note that certain ratio or mass-scale observables (such as `r_isr`, `r_isr_t`,
/// `m_qv`, `gamma_v`, `gamma_t`, `gamma_cm0`, `gamma_perp_cm0`) can legitimately be
/// `NaN` or non-finite on degenerate physical kinematics (for example, zero recoil
/// momentum or slightly spacelike numerical sums matching upstream `RestFrames`).
/// Call [`Self::all_finite`] to check whether every floating-point observable is finite.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JetsLepsIsrOutput {
    // ---- Primary RJR kinematics ----
    /// Transverse momentum of `S` in `CM` via `S->GetTransverseFourVector(*CM).Vect().Mag()` (`PTISR`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub pt_isr: f64,
    /// Projection of `(X1a + X1b)` onto `S` in `CM` divided by `|p_S(CM)|` (`RISR`).
    /// May be `NaN` if `|p_S(CM)| == 0`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub r_isr: f64,
    /// Perpendicular-boosted parent mass estimator $\sqrt{(M_{X2a,\perp}^2 + M_{X2b,\perp}^2)/2}$ (`Mperp`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_perp: f64,
    /// Inverse Lorentz-boost estimator $\gamma_\perp$ (`gammaT`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub gamma_t: f64,
    /// Lab transverse momentum of `CM` (`PTCM`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub pt_cm: f64,
    /// Lab longitudinal momentum of `CM` (`PzCM`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub pz_cm: f64,
    /// Azimuthal angle in `CM` between `CM` boost and visible children (`dphiCMI`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub dphi_cm_i: f64,
    /// Azimuthal difference in lab between visible `S` leaves and `ETMiss` (`dphiMET_V`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub dphi_met_v: f64,
    /// Lab leptonic energy fraction $E_{\text{lep}} / (E_{\text{lep}} + E_{\text{jet},S})$ (`lephad_E_ratio`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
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
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub eta_cm: f64,
    /// Lab azimuth of `CM` (`PhiCM`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub phi_cm: f64,
    /// Lab invariant mass of `CM` (`MCM`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_cm: f64,
    /// Cosine decay angle of `CM` (`cosCM`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_cm: f64,
    /// Transverse decay angle of `CM` (`dphiCM`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub dphi_cm: f64,
    /// Momentum magnitude of `S` in `CM` (`PS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub p_s: f64,
    /// Invariant mass of `S` (`MS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_s: f64,
    /// Cosine decay angle of `S` (`cosS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_s: f64,
    /// Transverse decay angle of `S` (`dphiS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub dphi_s: f64,
    /// Azimuthal angle between `S` boost and `S` visible children (`dphiSI`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub dphi_si: f64,
    /// Lab transverse momentum of `S` (`PTS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub pt_s: f64,
    /// Lab pseudorapidity of `S` (`EtaS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub eta_s: f64,
    /// Lab azimuth of `S` (`PhiS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub phi_s: f64,
    /// Lab longitudinal momentum of `S` (`PzS`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub pz_s: f64,
    /// Reconstructed mass of relabeled hemisphere parent `X2a` (`MX2a`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_x2a: f64,
    /// Reconstructed mass of relabeled hemisphere parent `X2b` (`MX2b`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_x2b: f64,
    /// Invariant mass of all visible leaves in `S` (`MV`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_v: f64,
    /// Invariant mass of visible leaves in relabeled hemisphere `a` (`MVa`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_va: f64,
    /// Invariant mass of visible leaves in relabeled hemisphere `b` (`MVb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_vb: f64,
    /// Mass of relabeled jet frame `Ja` (`MJa`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_ja: f64,
    /// Mass of relabeled jet frame `Jb` (`MJb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_jb: f64,
    /// Mass of relabeled lepton frame `La` (`MLa`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_la: f64,
    /// Mass of relabeled lepton frame `Lb` (`MLb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_lb: f64,
    /// `sJa->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosJa`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_ja: f64,
    /// `sJb->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosJb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_jb: f64,
    /// `sLa->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosLa`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_la: f64,
    /// `sLb->GetCosDecayAngle(*LAB)` after `BSideIsA` swap (`cosLb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_lb: f64,
    /// 3-momentum magnitude of `S` in `CM` (`PISR`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub p_isr: f64,
    /// Mass of `ISR` frame (`MISR`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_isr: f64,
    /// Transverse ISR ratio (`RISRT`). May be `NaN` if transverse recoil is zero.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub r_isr_t: f64,
    /// Momentum magnitude of `X2a` in `S` (`PX2`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub p_x2: f64,
    /// Momentum magnitude of parallel-boost-removed `X2a` (`PX2_BoostT`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub p_x2_boost_t: f64,
    /// Parallel-boost-removed mass of relabeled `X2a` (`MX2a_BoostT`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_x2a_boost_t: f64,
    /// Parallel-boost-removed mass of relabeled `X2b` (`MX2b_BoostT`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_x2b_boost_t: f64,
    /// Massless CM-perpendicular total mass (`MSperpCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_s_perp_cm0: f64,
    /// Massless CM-perpendicular relabeled `a` mass (`MaPerpCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_a_perp_cm0: f64,
    /// Massless CM-perpendicular relabeled `b` mass (`MbPerpCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_b_perp_cm0: f64,
    /// Quadratic mean $\sqrt{(M_{a,\perp,0}^2 + M_{b,\perp,0}^2)/2}$ (`MQperpCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_q_perp_cm0: f64,
    /// $2 M_{Q,\perp,0} / M_{S,\perp,0}$ (`gammaPerpCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub gamma_perp_cm0: f64,
    /// Massless CM total mass (`MSCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_s_cm0: f64,
    /// Massless CM relabeled `a` mass (`MaCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_a_cm0: f64,
    /// Massless CM relabeled `b` mass (`MbCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_b_cm0: f64,
    /// Quadratic mean $\sqrt{(M_{a,0}^2 + M_{b,0}^2)/2}$ (`MQCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_q_cm0: f64,
    /// $2 M_{Q,0} / M_{S,0}$ (`gammaCM0`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub gamma_cm0: f64,
    /// Visible quadratic mass $\sqrt{(M(J_a+L_a)^2 + M(J_b+L_b)^2)/2}$ (`MQV`).
    /// May be `NaN` if a massless single-object hemisphere has slightly negative numerical `m2()`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub m_qv: f64,
    /// $2 M_{QV} / M_{S,\text{CM}0}$ (`gammaV`). May be `NaN` whenever `m_qv` is `NaN` or `m_s_cm0 == 0`.
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub gamma_v: f64,
    /// `S->GetCosDecayAngle()` (`CosDecayAngle_S`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_decay_angle_s: f64,
    /// `X2a->GetCosDecayAngle()` after `BSideIsA` swap (`CosDecayAngle_Pa`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_decay_angle_pa: f64,
    /// `X2b->GetCosDecayAngle()` after `BSideIsA` swap (`CosDecayAngle_Pb`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub cos_decay_angle_pb: f64,
    /// Lab total lepton energy $\sum_\ell E_\ell^{\text{lab}}$ (`E_lep_lab`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub e_lep_lab: f64,
    /// Lab total `S`-system jet energy $\sum_{j \in S} E_j^{\text{lab}}$ (`E_had_lab`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub e_had_lab: f64,
    /// Total lepton energy in the `S` rest frame `(La + Lb)_S.E` (`EL`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub e_l: f64,
    /// Total `S`-jet energy in the `S` rest frame `(Ja + Jb)_S.E` (`EJ`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub e_j: f64,
    /// Total lepton energy in the parallel-boost-removed `S` frame (`EL_BoostT`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub e_l_boost_t: f64,
    /// Total `S`-jet energy in the parallel-boost-removed `S` frame (`EJ_BoostT`).
    #[cfg_attr(feature = "serde", serde(with = "super::serde_float::f64_exact"))]
    pub e_j_boost_t: f64,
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

    /// Returns `true` iff every floating-point observable in this output is finite (not `NaN` or `±inf`).
    #[must_use]
    pub fn all_finite(&self) -> bool {
        let Self {
            pt_isr,
            r_isr,
            m_perp,
            gamma_t,
            pt_cm,
            pz_cm,
            dphi_cm_i,
            dphi_met_v,
            lephad_e_ratio,
            lead_sjet_pt45: _,
            b_side_is_a: _,
            index_jet_isr: _,
            index_jet_s: _,
            index_jet_a: _,
            index_jet_b: _,
            index_lep_s: _,
            index_lep_a: _,
            index_lep_b: _,
            n_jet_isr: _,
            n_jet_s: _,
            n_jet_a: _,
            n_jet_b: _,
            n_bjet_isr: _,
            n_bjet_s: _,
            n_bjet_a: _,
            n_bjet_b: _,
            n_lep_s: _,
            n_lep_a: _,
            n_lep_b: _,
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
            e_lep_lab,
            e_had_lab,
            e_l,
            e_j,
            e_l_boost_t,
            e_j_boost_t,
        } = *self;

        [
            pt_isr,
            r_isr,
            m_perp,
            gamma_t,
            pt_cm,
            pz_cm,
            dphi_cm_i,
            dphi_met_v,
            lephad_e_ratio,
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
            e_lep_lab,
            e_had_lab,
            e_l,
            e_j,
            e_l_boost_t,
            e_j_boost_t,
        ]
        .into_iter()
        .all(f64::is_finite)
    }
}

/// Reusable scratch buffers for zero-allocation repeated solves of `JetsLeps_ISR`.
#[derive(Debug, Default, Clone)]
pub struct JetsLepsIsrWorkspace {
    reserved_jets: usize,
    reserved_leps: usize,
    pub(crate) norm_jets: Vec<FourVector>,
    pub(crate) norm_leps: Vec<FourVector>,
    pub(crate) jet_subsets: Vec<FourVector>,
    pub(crate) lep_subsets: Vec<FourVector>,
    pub(crate) sjet_buf: Vec<FourVector>,
    pub(crate) sjet_subsets: Vec<FourVector>,
    // Tree state transport scratch
    state_isr: Vec<FourVector>,
    state_ja: Vec<FourVector>,
    state_jb: Vec<FourVector>,
    state_la: Vec<FourVector>,
    state_lb: Vec<FourVector>,
    sa_scratch: SelfAssemblyScratch,
    pub(crate) tree: SolvedT0Tree,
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
        let nj = max_jets.min(MAX_JETS);
        let nl = max_leps.min(MAX_LEPTONS);
        if nj > self.reserved_jets {
            let jet_mask_len = 1usize << nj;
            reserve_to(&mut self.norm_jets, nj);
            reserve_to(&mut self.jet_subsets, jet_mask_len);
            reserve_to(&mut self.sjet_buf, nj);
            // At least 1 jet is always in ISR, so Njet_S <= max(0, nj - 1),
            // leaving 1 << nj.saturating_sub(1) as the exact maximum sjet subset table size.
            let sjet_mask_len = 1usize << nj.saturating_sub(1);
            reserve_to(&mut self.sjet_subsets, sjet_mask_len);
            reserve_to(&mut self.state_isr, nj);
            reserve_to(&mut self.state_ja, nj);
            reserve_to(&mut self.state_jb, nj);
            reserve_to(&mut self.tree.assembly_lab_leaves[0], nj);
            reserve_to(&mut self.tree.assembly_lab_leaves[2], nj);
            self.reserved_jets = nj;
        }
        if nl > self.reserved_leps {
            let lep_mask_len = 1usize << nl;
            reserve_to(&mut self.norm_leps, nl);
            reserve_to(&mut self.lep_subsets, lep_mask_len);
            reserve_to(&mut self.state_la, nl);
            reserve_to(&mut self.state_lb, nl);
            reserve_to(&mut self.tree.assembly_lab_leaves[1], nl);
            reserve_to(&mut self.tree.assembly_lab_leaves[3], nl);
            self.reserved_leps = nl;
        }
        self.sa_scratch
            .reserve_for(self.reserved_jets.max(self.reserved_leps));
    }
}

#[inline]
pub(crate) fn reserve_to<T>(v: &mut Vec<T>, target_cap: usize) {
    if v.capacity() < target_cap {
        v.reserve(target_cap - v.len());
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
            return Err(RjrError::InvalidInput {
                message: "JetsLeps_ISR winning partition assigns no visible object to S (Njet_S == 0 and Nlep == 0)".to_string(),
            });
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
        solve_with_workspace_into_opt(input, &mut self.workspace, self.max_trials, out)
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
    let mut ws = JetsLepsIsrWorkspace::new();
    solve_with_workspace(input.as_ref(), &mut ws, DEFAULT_MAX_TRIALS)
}

/// Solves a single borrowed `JetsLeps_ISR` (`t = 0`) event.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs
/// or when the winning partition assigns zero visible objects to `S`.
pub fn solve_ref(input: EventInputRef<'_>) -> Result<JetsLepsIsrOutput, RjrError> {
    let mut ws = JetsLepsIsrWorkspace::new();
    solve_with_workspace(input, &mut ws, DEFAULT_MAX_TRIALS)
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events sequentially, reusing one workspace.
///
/// # Errors
/// Returns the error for the first failing event, annotated with its zero-based index via
/// [`RjrError::in_event`].
pub fn solve_batch(inputs: &[EventInput]) -> Result<Vec<JetsLepsIsrOutput>, RjrError> {
    let mut ws = JetsLepsIsrWorkspace::new();
    let mut out = Vec::with_capacity(inputs.len());
    for (ev, input) in inputs.iter().enumerate() {
        out.push(
            solve_with_workspace(input.as_ref(), &mut ws, DEFAULT_MAX_TRIALS)
                .map_err(|e| e.in_event(ev))?,
        );
    }
    Ok(out)
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events sequentially without aborting on bad events.
///
/// Every `Err` element carries its zero-based event index via [`RjrError::in_event`].
#[must_use]
pub fn solve_batch_lenient(inputs: &[EventInput]) -> Vec<Result<JetsLepsIsrOutput, RjrError>> {
    let mut ws = JetsLepsIsrWorkspace::new();
    inputs
        .iter()
        .enumerate()
        .map(|(ev, input)| {
            solve_with_workspace(input.as_ref(), &mut ws, DEFAULT_MAX_TRIALS)
                .map_err(|e| e.in_event(ev))
        })
        .collect()
}

/// Solves a slice of `JetsLeps_ISR` (`t = 0`) events in parallel using Rayon,
/// allocating one [`JetsLepsIsrWorkspace`] per worker thread.
///
/// Error reporting is **deterministic**: if multiple events fail, the error for the
/// lowest failing event index is always returned, annotated via [`RjrError::in_event`].
///
/// # Errors
/// Returns the lowest-index failing event's error annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_batch_par(inputs: &[EventInput]) -> Result<Vec<JetsLepsIsrOutput>, RjrError> {
    let results: Vec<Result<JetsLepsIsrOutput, RjrError>> = inputs
        .par_iter()
        .map_init(JetsLepsIsrWorkspace::new, |ws, input| {
            solve_with_workspace(input.as_ref(), ws, DEFAULT_MAX_TRIALS)
        })
        .collect();
    results
        .into_iter()
        .enumerate()
        .map(|(ev, r)| r.map_err(|e| e.in_event(ev)))
        .collect()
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
        .map_init(JetsLepsIsrWorkspace::new, |ws, (ev, input)| {
            solve_with_workspace(input.as_ref(), ws, DEFAULT_MAX_TRIALS).map_err(|e| e.in_event(ev))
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

/// Validates finiteness and kinematic overflow bounds on a single input four-vector.
#[inline]
pub(crate) fn validate_four_vector(v: FourVector, kind: &str, idx: usize) -> Result<(), RjrError> {
    if !v.is_finite() {
        return Err(RjrError::InvalidInput {
            message: format!("non-finite {kind} four-vector at index {idx}"),
        });
    }
    if v.px.abs() > MAX_INPUT_MAGNITUDE
        || v.py.abs() > MAX_INPUT_MAGNITUDE
        || v.pz.abs() > MAX_INPUT_MAGNITUDE
        || v.e.abs() > MAX_INPUT_MAGNITUDE
        || !v.m2().is_finite()
        || !(v.e * v.e).is_finite()
    {
        return Err(RjrError::InvalidInput {
            message: format!(
                "{kind} four-vector at index {idx} magnitude exceeds safe kinematic limit ({MAX_INPUT_MAGNITUDE:.0e})"
            ),
        });
    }
    Ok(())
}

/// Validates finiteness and kinematic overflow bounds on an input MET three-vector.
#[inline]
pub(crate) fn validate_met(met: Vec3) -> Result<(), RjrError> {
    if !met.is_finite() {
        return Err(RjrError::InvalidInput {
            message: "non-finite MET component".to_string(),
        });
    }
    if met.x.abs() > MAX_INPUT_MAGNITUDE
        || met.y.abs() > MAX_INPUT_MAGNITUDE
        || met.z.abs() > MAX_INPUT_MAGNITUDE
        || !met.mag2().is_finite()
    {
        return Err(RjrError::InvalidInput {
            message: format!(
                "MET magnitude exceeds safe kinematic limit ({MAX_INPUT_MAGNITUDE:.0e})"
            ),
        });
    }
    Ok(())
}

/// Exact number of inner combinatoric trials `(3^nj - 2^nj) * 2^nl` for `JetsLeps_ISR`.
/// Cannot overflow `u128` for `nj <= MAX_JETS` and `nl <= MAX_LEPTONS`.
#[inline]
pub(crate) fn t0_search_trials(nj: usize, nl: usize) -> u128 {
    (3u128.pow(nj as u32) - 2u128.pow(nj as u32)) << nl
}

/// Validates event inputs for `t = 0` (`JetsLeps_ISR`).
pub(crate) fn validate_t0_input(
    input: EventInputRef<'_>,
    max_trials: u128,
) -> Result<(), RjrError> {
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
    let trials = t0_search_trials(nj, nl);
    if trials > max_trials {
        return Err(RjrError::InvalidInput {
            message: format!(
                "JetsLeps_ISR combinatoric trial count {trials} for {nj} jets and {nl} leptons exceeds max_trials ({max_trials})"
            ),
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
    validate_met(input.met)?;
    for (i, &j) in input.jets.iter().enumerate() {
        validate_four_vector(j, "jet", i)?;
    }
    for (i, &l) in input.leptons.iter().enumerate() {
        validate_four_vector(l, "lepton", i)?;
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
/// `m_Npair = 2`, massless invisible children), delegated to [`crate::kernels`].
#[inline]
pub(crate) fn minimum_mass(va: FourVector, vb: FourVector) -> f64 {
    kernels::minimum_mass_2body_massless(va, vb)
}

/// Rule 1b (`SetMassInvJigsaw::AnalyzeEvent`, `SetMassInvJigsaw.cc:53-64`),
/// delegated to [`crate::kernels`].
#[inline]
pub(crate) fn set_mass_inv(met: Vec3, m_i: f64) -> FourVector {
    kernels::set_mass_inv(met, m_i)
}

/// Rule 2 (`SetRapidityInvJigsaw::AnalyzeEvent`, `SetRapidityInvJigsaw.cc:51-72`, default `z` axis),
/// delegated to [`crate::kernels`].
#[inline]
pub(crate) fn set_rapidity_inv(inv_p: FourVector, vis_p: FourVector) -> FourVector {
    kernels::set_rapidity_inv(inv_p, vis_p)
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

/// Rule 3 (`MinMassesSqInvJigsaw::AnalyzeEvent`, `MinMassesSqInvJigsaw.cc:96-187`),
/// delegated to [`crate::kernels::split_invisible_2body`] for structural cross-layer parity.
#[inline]
pub(crate) fn split_invisible(
    inv: FourVector,
    va: FourVector,
    vb: FourVector,
) -> InvisibleSplitDetail {
    let res = kernels::split_invisible_2body(inv, va, vb, 0.0, 0.0);
    let branch = match res.branch {
        MinMassesSq2BodyBranch::DegenerateCmOrEmpty => SplitBranch::BranchA,
        MinMassesSq2BodyBranch::DegenerateInvOrVis => SplitBranch::BranchB,
        MinMassesSq2BodyBranch::TwoBody => SplitBranch::BranchC,
    };
    InvisibleSplitDetail {
        x1a: res.inv_a,
        x1b: res.inv_b,
        branch,
        beta_cm: res.beta_cm,
        beta_inv: res.beta_inv,
        beta_vis: res.beta_vis,
        split_axis_u: res.split_axis_u,
        p_inv_star: res.p_inv_star,
    }
}

/// Transverse `MinMassesSqCombJigsaw::EvaluateMetric` (`MinMassesSqCombJigsaw.cc:51-65`)
/// for the collapsed 3-state `CombSplit_ISR` objective, delegated to [`crate::kernels`].
#[inline]
pub(crate) fn outer_transverse_metric(
    isr: FourVector,
    jets_s: FourVector,
    leps_total: FourVector,
    inv: FourVector,
) -> f64 {
    kernels::outer_transverse_metric(isr, jets_s, leps_total, inv)
}

// ============================================================================
// SelfAssemblingRecoFrame exact partition + zero-allocation recursive transport
// ============================================================================

/// Flat arena node produced by `SelfAssemblingRecoFrame::AssembleRecursive`
/// (`SelfAssemblingRecoFrame.cc:189-283`), avoiding per-node heap allocations.
#[derive(Debug, Clone, Copy)]
enum AssembledNodeFlat {
    /// Terminal leaf referencing a local element index `0..k` inside the self-assembling frame.
    Leaf(usize),
    /// Dynamically generated `DecayRecoFrame` with 1 or 2 ordered child node indices.
    Decay {
        child_count: u8,
        children: [usize; 2],
    },
}

/// Reusable LIFO scratch pools for zero-allocation `SelfAssemblingRecoFrame` reconstruction.
#[derive(Debug, Default, Clone)]
pub(crate) struct SelfAssemblyScratch {
    reserved_n: usize,
    nodes: Vec<AssembledNodeFlat>,
    p_pool: Vec<FourVector>,
    idx_pool: Vec<usize>,
    slot_pool: Vec<usize>,
    hem_pool: Vec<u8>,
    states: Vec<FourVector>,
    boost_stack: Vec<Vec3>,
    members_pool: Vec<usize>,
}

impl SelfAssemblyScratch {
    /// Pre-allocates all LIFO scratch arenas for self-assembling frames up to `max_n` objects.
    pub(crate) fn reserve_for(&mut self, max_n: usize) {
        if max_n <= self.reserved_n {
            return;
        }
        let tri = max_n.saturating_mul(max_n.saturating_add(1)) / 2;
        reserve_to(&mut self.nodes, 2 * max_n + 2);
        reserve_to(&mut self.p_pool, tri + max_n);
        reserve_to(&mut self.idx_pool, tri);
        reserve_to(&mut self.slot_pool, tri);
        reserve_to(&mut self.hem_pool, tri);
        reserve_to(&mut self.states, max_n);
        reserve_to(&mut self.boost_stack, max_n + 8);
        reserve_to(&mut self.members_pool, tri);
        self.reserved_n = max_n;
    }

    /// Collects leaf indices under `node_id` in depth-first left-to-right order into `self.members_pool`.
    fn collect_indices_into_members(&mut self, node_id: usize) {
        match self.nodes[node_id] {
            AssembledNodeFlat::Leaf(i) => self.members_pool.push(i),
            AssembledNodeFlat::Decay {
                child_count,
                children,
            } => {
                for &ch in &children[..(child_count as usize)] {
                    self.collect_indices_into_members(ch);
                }
            }
        }
    }
}

/// Exact `SelfAssemblingRecoFrame::AssembleRecursive` (`SelfAssemblingRecoFrame.cc:189-283`)
/// operating entirely inside `scratch` arenas (zero heap allocations once warmed).
fn assemble_partition_flat(
    scratch: &mut SelfAssemblyScratch,
    idx_start: usize,
    p_start: usize,
    n: usize,
) -> usize {
    if n <= 2 {
        let mut children = [0usize; 2];
        for (i, ch) in children.iter_mut().enumerate().take(n) {
            let leaf_idx = scratch.idx_pool[idx_start + i];
            let nid = scratch.nodes.len();
            scratch.nodes.push(AssembledNodeFlat::Leaf(leaf_idx));
            *ch = nid;
        }
        let nid = scratch.nodes.len();
        scratch.nodes.push(AssembledNodeFlat::Decay {
            child_count: n as u8,
            children,
        });
        return nid;
    }

    let mut tot = FourVector::ZERO;
    for k in 0..n {
        tot += scratch.p_pool[p_start + k];
    }
    let mut boost = tot.boost_vector();
    let bmag = boost.mag();
    if bmag >= 1.0 || bmag.is_nan() {
        // C++ SetMagThetaPhi(0., theta, phi) produces a zero vector when mag > 1.
        boost = Vec3::ZERO;
    }

    let ps_start = scratch.p_pool.len();
    for k in 0..n {
        let p = scratch.p_pool[p_start + k];
        let p_fixed = if p.m() < 0.0 {
            FourVector::from_vect_m(p.vect(), p.m())
        } else {
            p
        };
        scratch.p_pool.push(p_fixed.boost(-boost));
    }

    let mut val_max = -1.0_f64;
    let mut ip_max = [0usize; 2];
    let mut jp_max = [0usize; 2];
    let mut found = false;

    {
        let ps = &scratch.p_pool[ps_start..(ps_start + n)];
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
    }

    if !found {
        // Unreachable for finite vectors; deterministic fallback splits off index 0.
        let leaf_idx = scratch.idx_pool[idx_start];
        let c0 = scratch.nodes.len();
        scratch.nodes.push(AssembledNodeFlat::Leaf(leaf_idx));
        let c1 = assemble_partition_flat(scratch, idx_start + 1, ps_start + 1, n - 1);
        scratch.p_pool.truncate(ps_start);
        let nid = scratch.nodes.len();
        scratch.nodes.push(AssembledNodeFlat::Decay {
            child_count: 2,
            children: [c0, c1],
        });
        return nid;
    }

    let hem_base = scratch.hem_pool.len();
    scratch.hem_pool.resize(hem_base + n, 0);
    let mut sums = [FourVector::ZERO; 2];
    {
        let ps = &scratch.p_pool[ps_start..(ps_start + n)];
        for k in 0..2 {
            let p = ip_max[k];
            let h = jp_max[k];
            sums[h] += ps[p];
        }
        let n_ref = ps[ip_max[0]].vect().cross(ps[ip_max[1]].vect());
        for (i, &p) in ps.iter().enumerate() {
            if i == ip_max[0] || i == ip_max[1] {
                continue;
            }
            let h = usize::from(p.vect().dot(n_ref) > 0.0);
            scratch.hem_pool[hem_base + i] = h as u8;
            sums[h] += p;
        }
    }

    let slot_base = scratch.slot_pool.len();
    let mut slot_ranges = [(0usize, 0usize); 2];
    for (target_h, range) in slot_ranges.iter_mut().enumerate() {
        let start = scratch.slot_pool.len();
        for k in 0..2 {
            if jp_max[k] == target_h {
                scratch.slot_pool.push(ip_max[k]);
            }
        }
        for i in 0..n {
            if i == ip_max[0] || i == ip_max[1] {
                continue;
            }
            if scratch.hem_pool[hem_base + i] as usize == target_h {
                scratch.slot_pool.push(i);
            }
        }
        *range = (start, scratch.slot_pool.len());
    }

    let flip = usize::from(sums[1].m() > sums[0].m());
    let mut children = [0usize; 2];
    for (i, ch) in children.iter_mut().enumerate() {
        let (st, en) = slot_ranges[(i + flip) % 2];
        let slen = en - st;
        if slen == 1 {
            let k = scratch.slot_pool[st];
            let leaf_idx = scratch.idx_pool[idx_start + k];
            let nid = scratch.nodes.len();
            scratch.nodes.push(AssembledNodeFlat::Leaf(leaf_idx));
            *ch = nid;
        } else {
            let sub_idx_start = scratch.idx_pool.len();
            let sub_p_start = scratch.p_pool.len();
            for pos in st..en {
                let k = scratch.slot_pool[pos];
                let orig_i = scratch.idx_pool[idx_start + k];
                let pk = scratch.p_pool[ps_start + k];
                scratch.idx_pool.push(orig_i);
                scratch.p_pool.push(pk);
            }
            *ch = assemble_partition_flat(scratch, sub_idx_start, sub_p_start, slen);
            scratch.idx_pool.truncate(sub_idx_start);
            scratch.p_pool.truncate(sub_p_start);
        }
    }

    scratch.slot_pool.truncate(slot_base);
    scratch.hem_pool.truncate(hem_base);
    scratch.p_pool.truncate(ps_start);

    let nid = scratch.nodes.len();
    scratch.nodes.push(AssembledNodeFlat::Decay {
        child_count: 2,
        children,
    });
    nid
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
/// on a list of element states already boosted into the `sX` frame, reusing `scratch` and
/// writing directly into `records` (optional) and `lab_leaves` with zero heap allocations once warmed.
pub(crate) fn run_self_assembly_into(
    frame_states: &[FourVector],
    to_lab_boosts: &[Vec3],
    scratch: &mut SelfAssemblyScratch,
    mut records: Option<&mut Vec<AssembledFrameRecord>>,
    lab_leaves: &mut Vec<FourVector>,
) {
    if let Some(ref mut r) = records {
        r.clear();
    }
    lab_leaves.clear();
    if frame_states.is_empty() {
        return;
    }

    scratch.nodes.clear();
    scratch.p_pool.clear();
    scratch.idx_pool.clear();
    scratch.slot_pool.clear();
    scratch.hem_pool.clear();
    scratch.members_pool.clear();

    for (i, &p) in frame_states.iter().enumerate() {
        scratch.idx_pool.push(i);
        let p_fixed = if p.m() < 0.0 {
            FourVector::from_vect_m(p.vect(), 0.0)
        } else {
            p
        };
        scratch.p_pool.push(p_fixed);
    }
    let root = assemble_partition_flat(scratch, 0, 0, frame_states.len());

    scratch.states.clear();
    scratch.states.extend_from_slice(frame_states);
    scratch.boost_stack.clear();
    scratch.boost_stack.extend_from_slice(to_lab_boosts);
    // `to_lab_boosts` is ordered [self, parent, ..., CM], so reverse it so `rev()` iterates self->CM.
    scratch.boost_stack.reverse();

    fn transport_rec(
        node_id: usize,
        local_parent: Option<usize>,
        scratch: &mut SelfAssemblyScratch,
        records: &mut Option<&mut Vec<AssembledFrameRecord>>,
        lab_leaves: &mut Vec<FourVector>,
    ) {
        let AssembledNodeFlat::Decay {
            child_count,
            children,
        } = scratch.nodes[node_id]
        else {
            return;
        };
        let n_children = child_count as usize;
        let members_base = scratch.members_pool.len();

        // ReconstructFrame pass: compute stored & child boost for every child before recursing.
        // Each Decay node has at most 2 children, so metadata stays completely on the stack.
        let mut child_meta: [(usize, bool, Vec3, FourVector, usize, usize); 2] =
            [(0, false, Vec3::ZERO, FourVector::ZERO, 0, 0); 2];

        for i in 0..n_children {
            let child_id = children[i];
            let mem_start = scratch.members_pool.len();
            scratch.collect_indices_into_members(child_id);
            let mem_end = scratch.members_pool.len();

            let mut p = FourVector::ZERO;
            for pos in mem_start..mem_end {
                let idx = scratch.members_pool[pos];
                p += scratch.states[idx];
            }

            let local_element_index = match scratch.nodes[child_id] {
                AssembledNodeFlat::Leaf(idx) => Some(idx),
                AssembledNodeFlat::Decay { .. } => None,
            };
            let is_leaf = local_element_index.is_some();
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
                for &b in scratch.boost_stack.iter().rev() {
                    if b.mag() < 1.0 {
                        v = v.boost(b);
                    }
                }
                v
            };

            let rec_idx = if let Some(ref mut r) = records {
                let idx = r.len();
                r.push(AssembledFrameRecord {
                    is_leaf,
                    local_element_index,
                    local_parent,
                    stored,
                    boost_in_parent: beta,
                    p_in_lab,
                });
                idx
            } else {
                0
            };

            child_meta[i] = (rec_idx, is_leaf, beta, p_in_lab, mem_start, mem_end);
        }

        // Recurse pass: boost states into each non-leaf child, recurse, boost back.
        for i in 0..n_children {
            let (rec_idx, is_leaf, beta, p_in_lab, mem_start, mem_end) = child_meta[i];
            if is_leaf {
                lab_leaves.push(p_in_lab);
            } else {
                let usable = beta.mag() < 1.0;
                if usable {
                    for pos in mem_start..mem_end {
                        let idx = scratch.members_pool[pos];
                        scratch.states[idx] = scratch.states[idx].boost(-beta).state_clamped();
                    }
                }
                scratch.boost_stack.push(beta);
                transport_rec(children[i], Some(rec_idx), scratch, records, lab_leaves);
                scratch.boost_stack.pop();
                if usable {
                    for pos in mem_start..mem_end {
                        let idx = scratch.members_pool[pos];
                        scratch.states[idx] = scratch.states[idx].boost(beta).state_clamped();
                    }
                }
            }
        }

        scratch.members_pool.truncate(members_base);
    }

    transport_rec(root, None, scratch, &mut records, lab_leaves);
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

impl Default for SolvedT0Tree {
    fn default() -> Self {
        Self {
            stored: [FourVector::ZERO; frame_idx::COUNT],
            beta_in_parent: [Vec3::ZERO; frame_idx::COUNT],
            lab: [FourVector::ZERO; frame_idx::COUNT],
            assembly_records: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            assembly_orig_indices: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            assembly_lab_leaves: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

impl SolvedT0Tree {
    /// Stack-allocated path of frame IDs from `LAB` (excluded) down to `target` (included).
    #[inline]
    pub(crate) fn path_from_lab(target: usize) -> ([usize; 6], usize) {
        let mut chain = [0usize; 6];
        let mut len = 0usize;
        let mut node = target;
        while node != frame_idx::LAB {
            chain[len] = node;
            len += 1;
            node = T0_PARENT[node];
        }
        chain[..len].reverse();
        (chain, len)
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
        let (src_buf, src_len) = Self::path_from_lab(prod);
        let (dst_buf, dst_len) = Self::path_from_lab(target);
        let src_path = &src_buf[..src_len];
        let dst_path = &dst_buf[..dst_len];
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

/// Reconstructs the exact `t = 0` tree in place inside `ws.tree` with mutable per-element
/// state transport down and up (`ReconstructionFrame.cc:262-335`,
/// `SelfAssemblingRecoFrame.cc:111-299`), performing zero heap allocations once warmed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_t0_tree_in_place(
    isr_mask: u64,
    lep_mask: u64,
    sjet_mask: u64,
    x1a_init: FourVector,
    x1b_init: FourVector,
    ws: &mut JetsLepsIsrWorkspace,
    collect_records: bool,
) {
    // Populate individual element states in exact input index order.
    ws.state_isr.clear();
    ws.state_ja.clear();
    ws.state_jb.clear();
    ws.state_la.clear();
    ws.state_lb.clear();
    if collect_records {
        for indices in &mut ws.tree.assembly_orig_indices {
            indices.clear();
        }
    }

    let mut s_pos = 0usize;
    for (i, &j) in ws.norm_jets.iter().enumerate() {
        if ((isr_mask >> i) & 1) == 0 {
            ws.state_isr.push(j);
        } else {
            if ((sjet_mask >> s_pos) & 1) == 0 {
                ws.state_ja.push(j);
                if collect_records {
                    ws.tree.assembly_orig_indices[0].push(i);
                }
            } else {
                ws.state_jb.push(j);
                if collect_records {
                    ws.tree.assembly_orig_indices[2].push(i);
                }
            }
            s_pos += 1;
        }
    }
    for (i, &l) in ws.norm_leps.iter().enumerate() {
        if ((lep_mask >> i) & 1) == 0 {
            ws.state_la.push(l);
            if collect_records {
                ws.tree.assembly_orig_indices[1].push(i);
            }
        } else {
            ws.state_lb.push(l);
            if collect_records {
                ws.tree.assembly_orig_indices[3].push(i);
            }
        }
    }

    let mut state_x1a = x1a_init;
    let mut state_x1b = x1b_init;

    ws.tree.stored = [FourVector::ZERO; frame_idx::COUNT];
    ws.tree.beta_in_parent = [Vec3::ZERO; frame_idx::COUNT];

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
    ws.tree.beta_in_parent[frame_idx::CM] = b_cm;
    ws.tree.stored[frame_idx::CM] = p_cm.state_clamped();
    ws.tree.stored[frame_idx::LAB] = ws.tree.stored[frame_idx::CM];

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
    ws.tree.beta_in_parent[frame_idx::S] = b_s;
    ws.tree.stored[frame_idx::S] = p_s.state_clamped();

    let p_isr = sum_slice(&ws.state_isr);
    ws.tree.beta_in_parent[frame_idx::ISR] = Vec3::ZERO;
    ws.tree.stored[frame_idx::ISR] = p_isr.state_clamped();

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
    ws.tree.beta_in_parent[frame_idx::X2A] = b_x2a;
    ws.tree.stored[frame_idx::X2A] = p_x2a.state_clamped();

    let p_x2b = sum_slice(&ws.state_jb) + sum_slice(&ws.state_lb) + state_x1b;
    let b_x2b = child_boost(p_x2b, false);
    ws.tree.beta_in_parent[frame_idx::X2B] = b_x2b;
    ws.tree.stored[frame_idx::X2B] = p_x2b.state_clamped();

    // ---- 4. X2a -> {sJa, sLa, X1a} ----
    let neg_b_x2a = -b_x2a;
    boost_slice(&mut ws.state_ja, neg_b_x2a);
    boost_slice(&mut ws.state_la, neg_b_x2a);
    boost_single(&mut state_x1a, neg_b_x2a);

    let p_sja = sum_slice(&ws.state_ja);
    let b_sja = child_boost(p_sja, false);
    ws.tree.beta_in_parent[frame_idx::SJA] = b_sja;
    ws.tree.stored[frame_idx::SJA] = p_sja.state_clamped();

    let p_sla = sum_slice(&ws.state_la);
    let b_sla = child_boost(p_sla, false);
    ws.tree.beta_in_parent[frame_idx::SLA] = b_sla;
    ws.tree.stored[frame_idx::SLA] = p_sla.state_clamped();

    ws.tree.beta_in_parent[frame_idx::X1A] = Vec3::ZERO;
    ws.tree.stored[frame_idx::X1A] = state_x1a.state_clamped();

    // sJa disassembled pass -> Ja, then self-assembly snapshot
    boost_slice(&mut ws.state_ja, -b_sja);
    let p_ja = sum_slice(&ws.state_ja);
    ws.tree.stored[frame_idx::JA] = p_ja.state_clamped();
    run_self_assembly_into(
        &ws.state_ja,
        &[b_sja, b_x2a, b_s, b_cm],
        &mut ws.sa_scratch,
        if collect_records {
            Some(&mut ws.tree.assembly_records[0])
        } else {
            None
        },
        &mut ws.tree.assembly_lab_leaves[0],
    );
    boost_slice(&mut ws.state_ja, b_sja);

    // sLa disassembled pass -> La, then self-assembly snapshot
    boost_slice(&mut ws.state_la, -b_sla);
    let p_la = sum_slice(&ws.state_la);
    ws.tree.stored[frame_idx::LA] = p_la.state_clamped();
    run_self_assembly_into(
        &ws.state_la,
        &[b_sla, b_x2a, b_s, b_cm],
        &mut ws.sa_scratch,
        if collect_records {
            Some(&mut ws.tree.assembly_records[1])
        } else {
            None
        },
        &mut ws.tree.assembly_lab_leaves[1],
    );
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
    ws.tree.beta_in_parent[frame_idx::SJB] = b_sjb;
    ws.tree.stored[frame_idx::SJB] = p_sjb.state_clamped();

    let p_slb = sum_slice(&ws.state_lb);
    let b_slb = child_boost(p_slb, false);
    ws.tree.beta_in_parent[frame_idx::SLB] = b_slb;
    ws.tree.stored[frame_idx::SLB] = p_slb.state_clamped();

    ws.tree.beta_in_parent[frame_idx::X1B] = Vec3::ZERO;
    ws.tree.stored[frame_idx::X1B] = state_x1b.state_clamped();

    // sJb disassembled pass -> Jb, then self-assembly
    boost_slice(&mut ws.state_jb, -b_sjb);
    let p_jb = sum_slice(&ws.state_jb);
    ws.tree.stored[frame_idx::JB] = p_jb.state_clamped();
    run_self_assembly_into(
        &ws.state_jb,
        &[b_sjb, b_x2b, b_s, b_cm],
        &mut ws.sa_scratch,
        if collect_records {
            Some(&mut ws.tree.assembly_records[2])
        } else {
            None
        },
        &mut ws.tree.assembly_lab_leaves[2],
    );
    boost_slice(&mut ws.state_jb, b_sjb);

    // sLb disassembled pass -> Lb, then self-assembly
    boost_slice(&mut ws.state_lb, -b_slb);
    let p_lb = sum_slice(&ws.state_lb);
    ws.tree.stored[frame_idx::LB] = p_lb.state_clamped();
    run_self_assembly_into(
        &ws.state_lb,
        &[b_slb, b_x2b, b_s, b_cm],
        &mut ws.sa_scratch,
        if collect_records {
            Some(&mut ws.tree.assembly_records[3])
        } else {
            None
        },
        &mut ws.tree.assembly_lab_leaves[3],
    );
    boost_slice(&mut ws.state_lb, b_slb);

    ws.tree.lab = [FourVector::ZERO; frame_idx::COUNT];
    for f in 0..frame_idx::COUNT {
        ws.tree.lab[f] = ws.tree.four_vector_in(f, frame_idx::LAB);
    }
}

/// Computes all `t = 0` (`JetsLeps_ISR`) observables into `out` (reusing its index `Vec`
/// capacities for zero heap allocations once warmed) and returns Phase 4 diagnostic vectors.
pub(crate) fn compute_t0_observables_into(
    input: EventInputRef<'_>,
    isr_mask: u64,
    lep_mask: u64,
    sjet_mask: u64,
    tree: &SolvedT0Tree,
    out: &mut JetsLepsIsrOutput,
) -> T0ObservableDiagnostics {
    // Post-reconstruction lab four-vectors determine hemisphere mass ordering (BSideIsA).
    let b_side_is_a = (tree.lab[frame_idx::LB] + tree.lab[frame_idx::JB]).m()
        > (tree.lab[frame_idx::LA] + tree.lab[frame_idx::JA]).m();

    // Build relabeled index lists & counts in input index order, reusing `out`'s buffers.
    let nj = input.jets.len();
    let nl = input.leptons.len();

    out.index_jet_isr.clear();
    out.index_jet_s.clear();
    out.index_jet_a.clear();
    out.index_jet_b.clear();
    out.index_lep_s.clear();
    out.index_lep_a.clear();
    out.index_lep_b.clear();

    let mut n_bjet_isr = 0usize;
    let mut n_bjet_s = 0usize;
    let mut n_bjet_a = 0usize;
    let mut n_bjet_b = 0usize;

    let mut s_pos = 0usize;
    for i in 0..nj {
        let is_b = input.jet_is_btag.get(i).copied().unwrap_or(false);
        if ((isr_mask >> i) & 1) == 0 {
            out.index_jet_isr.push(i);
            if is_b {
                n_bjet_isr += 1;
            }
        } else {
            let raw_is_b = ((sjet_mask >> s_pos) & 1) != 0;
            s_pos += 1;
            let relabeled_is_a = raw_is_b == b_side_is_a;
            out.index_jet_s.push(i);
            if is_b {
                n_bjet_s += 1;
            }
            if relabeled_is_a {
                out.index_jet_a.push(i);
                if is_b {
                    n_bjet_a += 1;
                }
            } else {
                out.index_jet_b.push(i);
                if is_b {
                    n_bjet_b += 1;
                }
            }
        }
    }

    for i in 0..nl {
        out.index_lep_s.push(i);
        let raw_is_b = ((lep_mask >> i) & 1) != 0;
        let relabeled_is_a = raw_is_b == b_side_is_a;
        if relabeled_is_a {
            out.index_lep_a.push(i);
        } else {
            out.index_lep_b.push(i);
        }
    }

    // Lab leptonic energy fraction over all S-system visible objects.
    let mut e_lep = 0.0_f64;
    for l in input.leptons {
        e_lep += l.e;
    }
    let mut e_had = 0.0_f64;
    for &idx in &out.index_jet_s {
        e_had += input.jets[idx].e;
    }
    let lephad_e_ratio = e_lep / (e_lep + e_had);

    // Leading S-system jet soft-pT indicator (true when Njet_S == 0 or pT_lead < 45 GeV).
    let lead_sjet_pt45 = out.index_jet_s.is_empty() || input.jets[out.index_jet_s[0]].pt() < 45.0;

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

    let e_j = (vp_ja_s + vp_jb_s).e;
    let e_l = (vp_la_s + vp_lb_s).e;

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

    let e_j_boost_t = (vp_ja_s + vp_jb_s).e;
    let e_l_boost_t = (vp_la_s + vp_lb_s).e;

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

    out.pt_isr = pt_isr;
    out.r_isr = r_isr;
    out.m_perp = m_perp;
    out.gamma_t = gamma_t;
    out.pt_cm = pt_cm;
    out.pz_cm = pz_cm;
    out.dphi_cm_i = dphi_cm_i;
    out.dphi_met_v = dphi_met_v;
    out.lephad_e_ratio = lephad_e_ratio;
    out.lead_sjet_pt45 = lead_sjet_pt45;
    out.b_side_is_a = b_side_is_a;
    out.n_jet_isr = out.index_jet_isr.len();
    out.n_jet_s = out.index_jet_s.len();
    out.n_jet_a = out.index_jet_a.len();
    out.n_jet_b = out.index_jet_b.len();
    out.n_bjet_isr = n_bjet_isr;
    out.n_bjet_s = n_bjet_s;
    out.n_bjet_a = n_bjet_a;
    out.n_bjet_b = n_bjet_b;
    out.n_lep_s = out.index_lep_s.len();
    out.n_lep_a = out.index_lep_a.len();
    out.n_lep_b = out.index_lep_b.len();
    out.eta_cm = eta_cm;
    out.phi_cm = phi_cm;
    out.m_cm = m_cm;
    out.cos_cm = cos_cm;
    out.dphi_cm = dphi_cm;
    out.p_s = p_s;
    out.m_s = m_s;
    out.cos_s = cos_s;
    out.dphi_s = dphi_s;
    out.dphi_si = dphi_si;
    out.pt_s = pt_s;
    out.eta_s = eta_s;
    out.phi_s = phi_s;
    out.pz_s = pz_s;
    out.m_x2a = m_x2a;
    out.m_x2b = m_x2b;
    out.m_v = m_v;
    out.m_va = m_va;
    out.m_vb = m_vb;
    out.m_ja = m_ja;
    out.m_jb = m_jb;
    out.m_la = m_la;
    out.m_lb = m_lb;
    out.cos_ja = cos_ja;
    out.cos_jb = cos_jb;
    out.cos_la = cos_la;
    out.cos_lb = cos_lb;
    out.p_isr = p_isr;
    out.m_isr = m_isr;
    out.r_isr_t = r_isr_t;
    out.p_x2 = p_x2;
    out.p_x2_boost_t = p_x2_boost_t;
    out.m_x2a_boost_t = m_x2a_boost_t;
    out.m_x2b_boost_t = m_x2b_boost_t;
    out.m_s_perp_cm0 = m_s_perp_cm0;
    out.m_a_perp_cm0 = m_a_perp_cm0;
    out.m_b_perp_cm0 = m_b_perp_cm0;
    out.m_q_perp_cm0 = m_q_perp_cm0;
    out.gamma_perp_cm0 = gamma_perp_cm0;
    out.m_s_cm0 = m_s_cm0;
    out.m_a_cm0 = m_a_cm0;
    out.m_b_cm0 = m_b_cm0;
    out.m_q_cm0 = m_q_cm0;
    out.gamma_cm0 = gamma_cm0;
    out.m_qv = m_qv;
    out.gamma_v = gamma_v;
    out.cos_decay_angle_s = cos_decay_angle_s;
    out.cos_decay_angle_pa = cos_decay_angle_pa;
    out.cos_decay_angle_pb = cos_decay_angle_pb;
    out.e_lep_lab = e_lep;
    out.e_had_lab = e_had;
    out.e_l = e_l;
    out.e_j = e_j;
    out.e_l_boost_t = e_l_boost_t;
    out.e_j_boost_t = e_j_boost_t;

    T0ObservableDiagnostics {
        axis_d: da_boost,
        boost_vis,
        boost_inv,
        x2a_perp,
        x2b_perp,
        v_p_isr_cm: v_p_isr,
        v_p_inv_cm: v_p_inv,
    }
}

// ============================================================================
// Unified zero-cost generic search engine shared by jets_leps_isr and trace
// ============================================================================

/// Complete evaluation of a single outer `CombSplit_ISR` partition.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OuterEval {
    pub isr_mask: u64,
    pub best_lep_mask: u64,
    pub best_sjet_mask: u64,
    pub outer_metric: f64,
    pub inner_metric: f64,
    pub m_i: f64,
    pub isr_sum: FourVector,
    pub inv_eta: FourVector,
    pub ja: FourVector,
    pub jb: FourVector,
    pub la: FourVector,
    pub lb: FourVector,
    pub va: FourVector,
    pub vb: FourVector,
}

/// Global winning assignment returned by [`search_t0`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct SearchWinner {
    pub isr_mask: u64,
    pub lep_mask: u64,
    pub sjet_mask: u64,
    pub outer_metric: f64,
    pub va: FourVector,
    pub vb: FourVector,
    pub inv_eta: FourVector,
}

/// Static-dispatch visitor hooked into [`search_t0`].
///
/// Using [`NoTrace`] on the fast path compiles every hook away to zero instructions
/// while guaranteeing structural 0-ULP parity between `solve` and `trace`.
pub(crate) trait SearchVisitor {
    /// Called before inner `(lep_mask, sjet_mask)` enumeration for `isr_code`.
    #[inline]
    fn begin_outer(&mut self, _isr_code: usize, _n_inner_trials: usize) {}

    /// Called for each inner `(lep_mask, sjet_mask)` trial inside the current outer candidate.
    #[inline]
    fn on_inner_trial(
        &mut self,
        _lep_mask: u64,
        _sjet_mask: u64,
        _va: FourVector,
        _vb: FourVector,
        _metric: f64,
    ) {
    }

    /// Called after evaluating the outer metric for `eval`.
    #[inline]
    fn on_outer_candidate(&mut self, _eval: &OuterEval, _is_new_best: bool) {}
}

/// Zero-cost visitor used by the fast path (`solve` / `solve_into`).
pub(crate) struct NoTrace;

impl SearchVisitor for NoTrace {}

/// Normalizes input jets/leptons and builds exact ascending-index subset sums inside `ws`.
pub(crate) fn prepare_t0_search(input: EventInputRef<'_>, ws: &mut JetsLepsIsrWorkspace) {
    ws.reserve(input.jets.len(), input.leptons.len());
    ws.norm_jets.clear();
    ws.norm_jets
        .extend(input.jets.iter().copied().map(normalize_input));
    ws.norm_leps.clear();
    ws.norm_leps
        .extend(input.leptons.iter().copied().map(normalize_input));

    fill_subset_sums(&ws.norm_jets, &mut ws.jet_subsets);
    fill_subset_sums(&ws.norm_leps, &mut ws.lep_subsets);
}

/// Evaluates one outer `CombSplit_ISR` partition (`isr_code`) and its nested inner
/// `CombSplit_L` x `CombSplit_J` minimization using exact RestFrames operation order.
pub(crate) fn evaluate_outer_candidate<V: SearchVisitor>(
    ws: &mut JetsLepsIsrWorkspace,
    met: Vec3,
    isr_code: usize,
    visitor: &mut V,
) -> OuterEval {
    let nj = ws.norm_jets.len();
    let nl = ws.norm_leps.len();
    let full_jet_mask = (1usize << nj) - 1;
    let full_lep_mask = (1usize << nl) - 1;
    let n_lep_comb = 1usize << nl;
    let leps_total = ws.lep_subsets[full_lep_mask];

    let isr_sum = ws.jet_subsets[full_jet_mask ^ isr_code];
    let jets_s_sum = ws.jet_subsets[isr_code];

    // Gather S-jets in ascending index order and build exact subset sums.
    ws.sjet_buf.clear();
    for i in 0..nj {
        if ((isr_code >> i) & 1) != 0 {
            ws.sjet_buf.push(ws.norm_jets[i]);
        }
    }
    let n_s = ws.sjet_buf.len();
    fill_subset_sums(&ws.sjet_buf, &mut ws.sjet_subsets);
    let full_s_mask = (1usize << n_s) - 1;
    let n_s_comb = 1usize << n_s;

    visitor.begin_outer(isr_code, n_lep_comb * n_s_comb);

    // Inner loop: CombSplit_L (outer) x CombSplit_J (inner), lepton-major tie-breaking!
    // Both minimize M^2(Ja + La) + M^2(Jb + Lb), strict `<` keeps earliest code.
    let mut inner_min = f64::INFINITY;
    let mut have_inner = false;
    let mut win_lep = 0usize;
    let mut win_sjet = 0usize;
    let mut win_ja = FourVector::ZERO;
    let mut win_jb = FourVector::ZERO;
    let mut win_la = FourVector::ZERO;
    let mut win_lb = FourVector::ZERO;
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
            visitor.on_inner_trial(l_code as u64, j_code as u64, va, vb, metric);
            if !have_inner || metric < inner_min {
                have_inner = true;
                inner_min = metric;
                win_lep = l_code;
                win_sjet = j_code;
                win_ja = ja;
                win_jb = jb;
                win_la = la;
                win_lb = lb;
                win_va = va;
                win_vb = vb;
            }
        }
    }

    // InvM -> InvEta inside CombSplit_ISR (with exact collapsed S-jet + all-lepton sum order).
    let m_i = minimum_mass(win_va, win_vb);
    let inv_m = set_mass_inv(met, m_i);
    let inv_eta = set_rapidity_inv(inv_m, jets_s_sum + leps_total);
    let outer_metric = outer_transverse_metric(isr_sum, jets_s_sum, leps_total, inv_eta);

    OuterEval {
        isr_mask: isr_code as u64,
        best_lep_mask: win_lep as u64,
        best_sjet_mask: win_sjet as u64,
        outer_metric,
        inner_metric: inner_min,
        m_i,
        isr_sum,
        inv_eta,
        ja: win_ja,
        jb: win_jb,
        la: win_la,
        lb: win_lb,
        va: win_va,
        vb: win_vb,
    }
}

/// Runs the exhaustive `CombSplit_ISR` -> `CombSplit_L` x `CombSplit_J` search using `ws`
/// (must have been prepared via [`prepare_t0_search`]).
pub(crate) fn search_t0<V: SearchVisitor>(
    ws: &mut JetsLepsIsrWorkspace,
    met: Vec3,
    visitor: &mut V,
) -> SearchWinner {
    let nj = ws.norm_jets.len();
    let full_jet_mask = (1usize << nj) - 1;

    let mut best_outer = f64::INFINITY;
    let mut have_outer = false;
    let mut winner = SearchWinner {
        isr_mask: 0,
        lep_mask: 0,
        sjet_mask: 0,
        outer_metric: f64::INFINITY,
        va: FourVector::ZERO,
        vb: FourVector::ZERO,
        inv_eta: FourVector::ZERO,
    };

    // Outer loop: CombSplit_ISR (c = 0 .. 2^nj - 2; c = full_jet_mask rejected by ISR >= 1).
    for isr_code in 0..full_jet_mask {
        let eval = evaluate_outer_candidate(ws, met, isr_code, visitor);
        let is_new_best = !have_outer || eval.outer_metric < best_outer;
        if is_new_best {
            have_outer = true;
            best_outer = eval.outer_metric;
            winner = SearchWinner {
                isr_mask: eval.isr_mask,
                lep_mask: eval.best_lep_mask,
                sjet_mask: eval.best_sjet_mask,
                outer_metric: eval.outer_metric,
                va: eval.va,
                vb: eval.vb,
                inv_eta: eval.inv_eta,
            };
        }
        visitor.on_outer_candidate(&eval, is_new_best);
    }

    winner
}

/// Core fast-path solver writing directly into `out` with zero heap allocations once warmed.
/// Returns `Ok(false)` if the winning partition leaves `S` with zero visible objects.
fn solve_with_workspace_into_opt(
    input: EventInputRef<'_>,
    ws: &mut JetsLepsIsrWorkspace,
    max_trials: u128,
    out: &mut JetsLepsIsrOutput,
) -> Result<bool, RjrError> {
    validate_t0_input(input, max_trials)?;
    prepare_t0_search(input, ws);
    let winner = search_t0(ws, input.met, &mut NoTrace);

    // Reject empty S (all jets in ISR and zero leptons): leaves `lephad_e_ratio = 0/0`
    // and spurious `r_isr = 1.0`.
    if winner.isr_mask == 0 && input.leptons.is_empty() {
        return Ok(false);
    }

    // InvSplit runs once at top level for the winning assignment.
    let split = split_invisible(winner.inv_eta, winner.va, winner.vb);

    reconstruct_t0_tree_in_place(
        winner.isr_mask,
        winner.lep_mask,
        winner.sjet_mask,
        split.x1a,
        split.x1b,
        ws,
        false,
    );

    let _ = compute_t0_observables_into(
        input,
        winner.isr_mask,
        winner.lep_mask,
        winner.sjet_mask,
        &ws.tree,
        out,
    );
    Ok(true)
}

/// Core fast-path allocating wrapper returning an owned [`JetsLepsIsrOutput`].
fn solve_with_workspace(
    input: EventInputRef<'_>,
    ws: &mut JetsLepsIsrWorkspace,
    max_trials: u128,
) -> Result<JetsLepsIsrOutput, RjrError> {
    let mut out = JetsLepsIsrOutput::with_capacity(input.jets.len(), input.leptons.len());
    if !solve_with_workspace_into_opt(input, ws, max_trials, &mut out)? {
        return Err(RjrError::InvalidInput {
            message: "JetsLeps_ISR winning partition assigns no visible object to S (Njet_S == 0 and Nlep == 0)".to_string(),
        });
    }
    Ok(out)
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
