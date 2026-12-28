//! Optional `hep-columns` integration: lossless vector conversions and columnar
//! batch runners for ISR-recoil RJR topologies (`JetsLeps_ISR`, `Leps_ISR`).
//!
//! All batch entry points accept zero-copy [`hep_columns::vectors::Particles`]
//! views generic over [`hep_columns::Float`] (handling both `f32` NanoAOD and
//! `f64` kinematic ntuple columns without intermediate array allocations) and
//! return flat `Vec` + [`hep_columns::Jagged`] columns matching `hep-columns`
//! idioms.
//!
//! Rows that cannot form the requested topology (`Njet == 0` or empty `S`
//! system where all jets go to `ISR` and `Nlep == 0` for `JetsLeps_ISR`;
//! `Njet == 0` or `Nlep < 2` for `Leps_ISR`; or `mask[i] == false` in masked
//! runners) are marked `valid[i] = false` with `NaN` floats, `false` flags,
//! `0` counts, and empty index lists rather than aborting the batch. Genuinely
//! malformed inputs (shape mismatches, non-finite values, or multiplicities
//! exceeding [`MAX_JETS`](crate::isr::MAX_JETS) /
//! [`MAX_LEPTONS`](crate::isr::MAX_LEPTONS) /
//! [`DEFAULT_MAX_TRIALS`](crate::isr::DEFAULT_MAX_TRIALS)) return an
//! explicit [`RjrError`] annotated with the lowest failing zero-based event
//! index (both sequentially and under Rayon), or can be marked invalid per row
//! via the `*_lenient` / `*_with_policy` runners using
//! [`BatchErrorPolicy::MarkInvalid`].

use hep_columns::vectors::{Momentum, Particles, Transverse};
use hep_columns::{Float, Jagged, JaggedSlice};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::RjrError;
use crate::isr::jets_leps_isr::{EventInputRef, JetsLepsIsrOutput, JetsLepsIsrSolver};
use crate::isr::leps_isr::{LepsIsrOutput, LepsIsrSolver};
use crate::lorentz::{FourVector, Vec3};

// ---------------------------------------------------------------------------
// Lossless conversions between hep-rjr and hep-columns vector types
// ---------------------------------------------------------------------------

impl From<FourVector> for Momentum {
    #[inline]
    fn from(v: FourVector) -> Self {
        Self {
            e: v.e,
            px: v.px,
            py: v.py,
            pz: v.pz,
        }
    }
}

impl From<Momentum> for FourVector {
    #[inline]
    fn from(m: Momentum) -> Self {
        Self {
            px: m.px,
            py: m.py,
            pz: m.pz,
            e: m.e,
        }
    }
}

impl From<Transverse> for Vec3 {
    #[inline]
    fn from(t: Transverse) -> Self {
        Self {
            x: t.px,
            y: t.py,
            z: 0.0,
        }
    }
}

impl From<Vec3> for Transverse {
    #[inline]
    fn from(v: Vec3) -> Self {
        Self { px: v.x, py: v.y }
    }
}

// ---------------------------------------------------------------------------
// Batch error policy
// ---------------------------------------------------------------------------

/// Error handling policy for per-event solver failures in columnar batch runners.
///
/// Batch-level shape mismatches (such as differing event counts, mismatched
/// `jet_is_btag` counts, or mismatched mask length) always return
/// [`RjrError::ShapeMismatch`] regardless of policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum BatchErrorPolicy {
    /// Abort the batch and return the lowest-index failing event's error
    /// annotated via [`RjrError::in_event`].
    #[default]
    FailFast,
    /// Mark any failing event row as invalid (`valid[i] = false`, `NaN` floats,
    /// `false` flags, `0` counts, and empty jagged index lists) and continue
    /// solving the remaining events.
    MarkInvalid,
}

// ---------------------------------------------------------------------------
// Columnar output containers
// ---------------------------------------------------------------------------

/// Columnar output table for a batch of `JetsLeps_ISR` events.
///
/// Every flat vector has length `self.len()`, and every [`Jagged<i32>`] index
/// column has `self.len()` events (`offsets.len() == self.len() + 1`).
///
/// Rows with `valid[i] == false` (for example `Njet == 0` events, empty-`S`
/// events where all jets are assigned to `ISR` with `Nlep == 0`, events
/// excluded by a caller-supplied mask, or failing events under
/// [`BatchErrorPolicy::MarkInvalid`]) carry `f64::NAN` in float columns,
/// `false` in boolean columns, `0` in count columns, and empty slices in
/// jagged index columns.
///
/// [`PartialEq`] and [`Eq`] compare every floating-point column bit-for-bit via
/// [`f64::to_bits`] (and all non-float columns by `==`), so two bitwise-identical
/// tables containing `NaN` in invalid rows compare equal.
#[derive(Debug, Clone, Default)]
pub struct JetsLepsIsrColumns {
    /// `true` if event `i` was reconstructed; `false` if skipped or marked invalid.
    pub valid: Vec<bool>,

    // ---- Primary kinematics ----
    /// Transverse momentum of `S` in `CM` (`PTISR`).
    pub pt_isr: Vec<f64>,
    /// ISR recoil ratio (`RISR`).
    pub r_isr: Vec<f64>,
    /// Perpendicular-boosted parent mass estimator (`Mperp`).
    pub m_perp: Vec<f64>,
    /// Inverse Lorentz-boost estimator (`gammaT`).
    pub gamma_t: Vec<f64>,
    /// Lab transverse momentum of `CM` (`PTCM`).
    pub pt_cm: Vec<f64>,
    /// Lab longitudinal momentum of `CM` (`PzCM`).
    pub pz_cm: Vec<f64>,
    /// Azimuthal angle in `CM` between `CM` boost and visible children (`dphiCMI`).
    pub dphi_cm_i: Vec<f64>,
    /// Azimuthal separation between visible `S` leaves and `MET` (`dphiMET_V`).
    pub dphi_met_v: Vec<f64>,
    /// Lab leptonic energy fraction $E_{\text{lep}} / (E_{\text{lep}} + E_{\text{jet},S})$ (`lephad_E_ratio`).
    pub lephad_e_ratio: Vec<f64>,
    /// Lab total lepton energy $\sum_\ell E_\ell^{\text{lab}}$ (`E_lep_lab`).
    pub e_lep_lab: Vec<f64>,
    /// Lab total `S`-system jet energy $\sum_{j \in S} E_j^{\text{lab}}$ (`E_had_lab`).
    pub e_had_lab: Vec<f64>,
    /// Total lepton energy in the `S` rest frame `(La + Lb)_S.E` (`EL`).
    pub e_l: Vec<f64>,
    /// Total `S`-jet energy in the `S` rest frame `(Ja + Jb)_S.E` (`EJ`).
    pub e_j: Vec<f64>,
    /// Total lepton energy in the parallel-boost-removed `S` frame (`EL_BoostT`).
    pub e_l_boost_t: Vec<f64>,
    /// Total `S`-jet energy in the parallel-boost-removed `S` frame (`EJ_BoostT`).
    pub e_j_boost_t: Vec<f64>,

    // ---- Extended t = 0 kinematics ----
    /// Invariant mass of `S` (`MS`).
    pub m_s: Vec<f64>,
    /// Reconstructed mass of relabeled hemisphere parent `X2a` (`MX2a`).
    pub m_x2a: Vec<f64>,
    /// Reconstructed mass of relabeled hemisphere parent `X2b` (`MX2b`).
    pub m_x2b: Vec<f64>,
    /// Invariant mass of visible leaves in relabeled hemisphere `a` (`MVa`).
    pub m_va: Vec<f64>,
    /// Invariant mass of visible leaves in relabeled hemisphere `b` (`MVb`).
    pub m_vb: Vec<f64>,
    /// Mass of relabeled jet frame `Ja` (`MJa`).
    pub m_ja: Vec<f64>,
    /// Mass of relabeled jet frame `Jb` (`MJb`).
    pub m_jb: Vec<f64>,
    /// Mass of relabeled lepton frame `La` (`MLa`).
    pub m_la: Vec<f64>,
    /// Mass of relabeled lepton frame `Lb` (`MLb`).
    pub m_lb: Vec<f64>,
    /// Mass of `ISR` frame (`MISR`).
    pub m_isr: Vec<f64>,
    /// 3-momentum magnitude of `S` in `CM` (`PISR`).
    pub p_isr: Vec<f64>,
    /// Momentum magnitude of `S` in `CM` (`PS`).
    pub p_s: Vec<f64>,
    /// Cosine decay angle of `CM` (`cosCM`).
    pub cos_cm: Vec<f64>,
    /// Cosine decay angle of `S` (`cosS`).
    pub cos_s: Vec<f64>,
    /// Transverse decay angle of `CM` (`dphiCM`).
    pub dphi_cm: Vec<f64>,
    /// Transverse decay angle of `S` (`dphiS`).
    pub dphi_s: Vec<f64>,
    /// Azimuthal angle between `S` boost and `S` visible children (`dphiSI`).
    pub dphi_si: Vec<f64>,

    // ---- Boolean flags ----
    /// `true` if `Njet_S == 0` or the leading `S`-side jet has `pT < 45 GeV` (`leadSjet_Pt45`).
    pub lead_sjet_pt45: Vec<bool>,
    /// `true` if raw side `b` had strictly larger visible mass than raw side `a` (`BSideIsA`).
    pub b_side_is_a: Vec<bool>,

    // ---- Object multiplicities ----
    /// Number of jets assigned to `ISR` (`Njet_ISR`).
    pub n_jet_isr: Vec<u32>,
    /// Number of jets assigned to `S` (`Njet_S`).
    pub n_jet_s: Vec<u32>,
    /// Number of jets assigned to relabeled hemisphere `a` (`Njet_a`).
    pub n_jet_a: Vec<u32>,
    /// Number of jets assigned to relabeled hemisphere `b` (`Njet_b`).
    pub n_jet_b: Vec<u32>,
    /// Number of medium b-tagged jets assigned to `ISR` (`Nbjet_ISR`).
    pub n_bjet_isr: Vec<u32>,
    /// Number of medium b-tagged jets assigned to `S` (`Nbjet_S`).
    pub n_bjet_s: Vec<u32>,
    /// Number of medium b-tagged jets assigned to relabeled hemisphere `a` (`Nbjet_a`).
    pub n_bjet_a: Vec<u32>,
    /// Number of medium b-tagged jets assigned to relabeled hemisphere `b` (`Nbjet_b`).
    pub n_bjet_b: Vec<u32>,
    /// Number of leptons assigned to `S` (`Nlep_S`).
    pub n_lep_s: Vec<u32>,
    /// Number of leptons assigned to relabeled hemisphere `a` (`Nlep_a`).
    pub n_lep_a: Vec<u32>,
    /// Number of leptons assigned to relabeled hemisphere `b` (`Nlep_b`).
    pub n_lep_b: Vec<u32>,

    // ---- Jagged object index columns ----
    /// Input jet indices assigned to `ISR` (`index_jet_ISR`).
    pub index_jet_isr: Jagged<i32>,
    /// Input jet indices assigned to `S` (`index_jet_S`).
    pub index_jet_s: Jagged<i32>,
    /// Input jet indices assigned to relabeled hemisphere `a` (`index_jet_a`).
    pub index_jet_a: Jagged<i32>,
    /// Input jet indices assigned to relabeled hemisphere `b` (`index_jet_b`).
    pub index_jet_b: Jagged<i32>,
    /// Input lepton indices assigned to `S` (`index_lep_S`).
    pub index_lep_s: Jagged<i32>,
    /// Input lepton indices assigned to relabeled hemisphere `a` (`index_lep_a`).
    pub index_lep_a: Jagged<i32>,
    /// Input lepton indices assigned to relabeled hemisphere `b` (`index_lep_b`).
    pub index_lep_b: Jagged<i32>,
}

impl JetsLepsIsrColumns {
    /// Allocates an empty table pre-sized for `capacity` events.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let mut out = Self {
            valid: Vec::with_capacity(capacity),
            pt_isr: Vec::with_capacity(capacity),
            r_isr: Vec::with_capacity(capacity),
            m_perp: Vec::with_capacity(capacity),
            gamma_t: Vec::with_capacity(capacity),
            pt_cm: Vec::with_capacity(capacity),
            pz_cm: Vec::with_capacity(capacity),
            dphi_cm_i: Vec::with_capacity(capacity),
            dphi_met_v: Vec::with_capacity(capacity),
            lephad_e_ratio: Vec::with_capacity(capacity),
            e_lep_lab: Vec::with_capacity(capacity),
            e_had_lab: Vec::with_capacity(capacity),
            e_l: Vec::with_capacity(capacity),
            e_j: Vec::with_capacity(capacity),
            e_l_boost_t: Vec::with_capacity(capacity),
            e_j_boost_t: Vec::with_capacity(capacity),
            m_s: Vec::with_capacity(capacity),
            m_x2a: Vec::with_capacity(capacity),
            m_x2b: Vec::with_capacity(capacity),
            m_va: Vec::with_capacity(capacity),
            m_vb: Vec::with_capacity(capacity),
            m_ja: Vec::with_capacity(capacity),
            m_jb: Vec::with_capacity(capacity),
            m_la: Vec::with_capacity(capacity),
            m_lb: Vec::with_capacity(capacity),
            m_isr: Vec::with_capacity(capacity),
            p_isr: Vec::with_capacity(capacity),
            p_s: Vec::with_capacity(capacity),
            cos_cm: Vec::with_capacity(capacity),
            cos_s: Vec::with_capacity(capacity),
            dphi_cm: Vec::with_capacity(capacity),
            dphi_s: Vec::with_capacity(capacity),
            dphi_si: Vec::with_capacity(capacity),
            lead_sjet_pt45: Vec::with_capacity(capacity),
            b_side_is_a: Vec::with_capacity(capacity),
            n_jet_isr: Vec::with_capacity(capacity),
            n_jet_s: Vec::with_capacity(capacity),
            n_jet_a: Vec::with_capacity(capacity),
            n_jet_b: Vec::with_capacity(capacity),
            n_bjet_isr: Vec::with_capacity(capacity),
            n_bjet_s: Vec::with_capacity(capacity),
            n_bjet_a: Vec::with_capacity(capacity),
            n_bjet_b: Vec::with_capacity(capacity),
            n_lep_s: Vec::with_capacity(capacity),
            n_lep_a: Vec::with_capacity(capacity),
            n_lep_b: Vec::with_capacity(capacity),
            index_jet_isr: jagged_with_event_capacity(capacity),
            index_jet_s: jagged_with_event_capacity(capacity),
            index_jet_a: jagged_with_event_capacity(capacity),
            index_jet_b: jagged_with_event_capacity(capacity),
            index_lep_s: jagged_with_event_capacity(capacity),
            index_lep_a: jagged_with_event_capacity(capacity),
            index_lep_b: jagged_with_event_capacity(capacity),
        };
        // Ensure zero-event invariant offsets == [0] holds from construction.
        debug_assert_eq!(out.index_jet_isr.offsets.len(), 1);
        let _ = &mut out;
        out
    }

    /// Number of event rows stored in this columnar table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.valid.len()
    }

    /// Returns `true` if the table contains zero event rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.valid.is_empty()
    }

    /// Number of event rows with `valid[i] == true`.
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> usize {
        self.valid.iter().filter(|&&v| v).count()
    }

    /// Transposes a slice of per-event optional [`JetsLepsIsrOutput`] results
    /// into columnar storage.
    #[must_use]
    pub fn from_outputs(outputs: &[Option<JetsLepsIsrOutput>]) -> Self {
        let mut cols = Self::with_capacity(outputs.len());
        for opt in outputs {
            match opt {
                Some(out) => cols.push_valid(out),
                None => cols.push_invalid(),
            }
        }
        cols
    }

    fn push_valid(&mut self, out: &JetsLepsIsrOutput) {
        self.valid.push(true);
        self.pt_isr.push(out.pt_isr);
        self.r_isr.push(out.r_isr);
        self.m_perp.push(out.m_perp);
        self.gamma_t.push(out.gamma_t);
        self.pt_cm.push(out.pt_cm);
        self.pz_cm.push(out.pz_cm);
        self.dphi_cm_i.push(out.dphi_cm_i);
        self.dphi_met_v.push(out.dphi_met_v);
        self.lephad_e_ratio.push(out.lephad_e_ratio);
        self.e_lep_lab.push(out.e_lep_lab);
        self.e_had_lab.push(out.e_had_lab);
        self.e_l.push(out.e_l);
        self.e_j.push(out.e_j);
        self.e_l_boost_t.push(out.e_l_boost_t);
        self.e_j_boost_t.push(out.e_j_boost_t);

        self.m_s.push(out.m_s);
        self.m_x2a.push(out.m_x2a);
        self.m_x2b.push(out.m_x2b);
        self.m_va.push(out.m_va);
        self.m_vb.push(out.m_vb);
        self.m_ja.push(out.m_ja);
        self.m_jb.push(out.m_jb);
        self.m_la.push(out.m_la);
        self.m_lb.push(out.m_lb);
        self.m_isr.push(out.m_isr);
        self.p_isr.push(out.p_isr);
        self.p_s.push(out.p_s);
        self.cos_cm.push(out.cos_cm);
        self.cos_s.push(out.cos_s);
        self.dphi_cm.push(out.dphi_cm);
        self.dphi_s.push(out.dphi_s);
        self.dphi_si.push(out.dphi_si);

        self.lead_sjet_pt45.push(out.lead_sjet_pt45);
        self.b_side_is_a.push(out.b_side_is_a);

        self.n_jet_isr.push(out.n_jet_isr as u32);
        self.n_jet_s.push(out.n_jet_s as u32);
        self.n_jet_a.push(out.n_jet_a as u32);
        self.n_jet_b.push(out.n_jet_b as u32);
        self.n_bjet_isr.push(out.n_bjet_isr as u32);
        self.n_bjet_s.push(out.n_bjet_s as u32);
        self.n_bjet_a.push(out.n_bjet_a as u32);
        self.n_bjet_b.push(out.n_bjet_b as u32);
        self.n_lep_s.push(out.n_lep_s as u32);
        self.n_lep_a.push(out.n_lep_a as u32);
        self.n_lep_b.push(out.n_lep_b as u32);

        push_indices(&mut self.index_jet_isr, &out.index_jet_isr);
        push_indices(&mut self.index_jet_s, &out.index_jet_s);
        push_indices(&mut self.index_jet_a, &out.index_jet_a);
        push_indices(&mut self.index_jet_b, &out.index_jet_b);
        push_indices(&mut self.index_lep_s, &out.index_lep_s);
        push_indices(&mut self.index_lep_a, &out.index_lep_a);
        push_indices(&mut self.index_lep_b, &out.index_lep_b);
    }

    fn push_invalid(&mut self) {
        self.valid.push(false);
        self.pt_isr.push(f64::NAN);
        self.r_isr.push(f64::NAN);
        self.m_perp.push(f64::NAN);
        self.gamma_t.push(f64::NAN);
        self.pt_cm.push(f64::NAN);
        self.pz_cm.push(f64::NAN);
        self.dphi_cm_i.push(f64::NAN);
        self.dphi_met_v.push(f64::NAN);
        self.lephad_e_ratio.push(f64::NAN);
        self.e_lep_lab.push(f64::NAN);
        self.e_had_lab.push(f64::NAN);
        self.e_l.push(f64::NAN);
        self.e_j.push(f64::NAN);
        self.e_l_boost_t.push(f64::NAN);
        self.e_j_boost_t.push(f64::NAN);

        self.m_s.push(f64::NAN);
        self.m_x2a.push(f64::NAN);
        self.m_x2b.push(f64::NAN);
        self.m_va.push(f64::NAN);
        self.m_vb.push(f64::NAN);
        self.m_ja.push(f64::NAN);
        self.m_jb.push(f64::NAN);
        self.m_la.push(f64::NAN);
        self.m_lb.push(f64::NAN);
        self.m_isr.push(f64::NAN);
        self.p_isr.push(f64::NAN);
        self.p_s.push(f64::NAN);
        self.cos_cm.push(f64::NAN);
        self.cos_s.push(f64::NAN);
        self.dphi_cm.push(f64::NAN);
        self.dphi_s.push(f64::NAN);
        self.dphi_si.push(f64::NAN);

        self.lead_sjet_pt45.push(false);
        self.b_side_is_a.push(false);

        self.n_jet_isr.push(0);
        self.n_jet_s.push(0);
        self.n_jet_a.push(0);
        self.n_jet_b.push(0);
        self.n_bjet_isr.push(0);
        self.n_bjet_s.push(0);
        self.n_bjet_a.push(0);
        self.n_bjet_b.push(0);
        self.n_lep_s.push(0);
        self.n_lep_a.push(0);
        self.n_lep_b.push(0);

        push_empty_indices(&mut self.index_jet_isr);
        push_empty_indices(&mut self.index_jet_s);
        push_empty_indices(&mut self.index_jet_a);
        push_empty_indices(&mut self.index_jet_b);
        push_empty_indices(&mut self.index_lep_s);
        push_empty_indices(&mut self.index_lep_a);
        push_empty_indices(&mut self.index_lep_b);
    }
}

#[inline]
fn bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl PartialEq for JetsLepsIsrColumns {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            valid,
            pt_isr,
            r_isr,
            m_perp,
            gamma_t,
            pt_cm,
            pz_cm,
            dphi_cm_i,
            dphi_met_v,
            lephad_e_ratio,
            e_lep_lab,
            e_had_lab,
            e_l,
            e_j,
            e_l_boost_t,
            e_j_boost_t,
            m_s,
            m_x2a,
            m_x2b,
            m_va,
            m_vb,
            m_ja,
            m_jb,
            m_la,
            m_lb,
            m_isr,
            p_isr,
            p_s,
            cos_cm,
            cos_s,
            dphi_cm,
            dphi_s,
            dphi_si,
            lead_sjet_pt45,
            b_side_is_a,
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
            index_jet_isr,
            index_jet_s,
            index_jet_a,
            index_jet_b,
            index_lep_s,
            index_lep_a,
            index_lep_b,
        } = self;

        valid == &other.valid
            && bits_eq(pt_isr, &other.pt_isr)
            && bits_eq(r_isr, &other.r_isr)
            && bits_eq(m_perp, &other.m_perp)
            && bits_eq(gamma_t, &other.gamma_t)
            && bits_eq(pt_cm, &other.pt_cm)
            && bits_eq(pz_cm, &other.pz_cm)
            && bits_eq(dphi_cm_i, &other.dphi_cm_i)
            && bits_eq(dphi_met_v, &other.dphi_met_v)
            && bits_eq(lephad_e_ratio, &other.lephad_e_ratio)
            && bits_eq(e_lep_lab, &other.e_lep_lab)
            && bits_eq(e_had_lab, &other.e_had_lab)
            && bits_eq(e_l, &other.e_l)
            && bits_eq(e_j, &other.e_j)
            && bits_eq(e_l_boost_t, &other.e_l_boost_t)
            && bits_eq(e_j_boost_t, &other.e_j_boost_t)
            && bits_eq(m_s, &other.m_s)
            && bits_eq(m_x2a, &other.m_x2a)
            && bits_eq(m_x2b, &other.m_x2b)
            && bits_eq(m_va, &other.m_va)
            && bits_eq(m_vb, &other.m_vb)
            && bits_eq(m_ja, &other.m_ja)
            && bits_eq(m_jb, &other.m_jb)
            && bits_eq(m_la, &other.m_la)
            && bits_eq(m_lb, &other.m_lb)
            && bits_eq(m_isr, &other.m_isr)
            && bits_eq(p_isr, &other.p_isr)
            && bits_eq(p_s, &other.p_s)
            && bits_eq(cos_cm, &other.cos_cm)
            && bits_eq(cos_s, &other.cos_s)
            && bits_eq(dphi_cm, &other.dphi_cm)
            && bits_eq(dphi_s, &other.dphi_s)
            && bits_eq(dphi_si, &other.dphi_si)
            && lead_sjet_pt45 == &other.lead_sjet_pt45
            && b_side_is_a == &other.b_side_is_a
            && n_jet_isr == &other.n_jet_isr
            && n_jet_s == &other.n_jet_s
            && n_jet_a == &other.n_jet_a
            && n_jet_b == &other.n_jet_b
            && n_bjet_isr == &other.n_bjet_isr
            && n_bjet_s == &other.n_bjet_s
            && n_bjet_a == &other.n_bjet_a
            && n_bjet_b == &other.n_bjet_b
            && n_lep_s == &other.n_lep_s
            && n_lep_a == &other.n_lep_a
            && n_lep_b == &other.n_lep_b
            && index_jet_isr == &other.index_jet_isr
            && index_jet_s == &other.index_jet_s
            && index_jet_a == &other.index_jet_a
            && index_jet_b == &other.index_jet_b
            && index_lep_s == &other.index_lep_s
            && index_lep_a == &other.index_lep_a
            && index_lep_b == &other.index_lep_b
    }
}

impl Eq for JetsLepsIsrColumns {}

/// Columnar output table for a batch of `Leps_ISR` events.
///
/// Rows with `valid[i] == false` (for example `Njet == 0` or `Nlep < 2` events,
/// masked-out events, or failing events under [`BatchErrorPolicy::MarkInvalid`])
/// carry `f64::NAN` in float columns, `false` in `b_side_is_a`, `0` in count
/// columns, and empty slices in `index_lep_a` / `index_lep_b`.
///
/// [`PartialEq`] and [`Eq`] compare every floating-point column bit-for-bit via
/// [`f64::to_bits`] (and all non-float columns by `==`), so two bitwise-identical
/// tables containing `NaN` in invalid rows compare equal.
#[derive(Debug, Clone, Default)]
pub struct LepsIsrColumns {
    /// `true` if event `i` was reconstructed; `false` if skipped or marked invalid.
    pub valid: Vec<bool>,

    // ---- Scalar observables (*_LEP) ----
    /// Transverse momentum of `S` in `CM` (`PTISR_LEP`).
    pub pt_isr: Vec<f64>,
    /// ISR recoil ratio (`RISR_LEP`).
    pub r_isr: Vec<f64>,
    /// Parallel-boost-removed parent mass estimator (`Mperp_LEP`).
    pub m_perp: Vec<f64>,
    /// Inverse Lorentz-boost estimator (`gammaT_LEP`).
    pub gamma_t: Vec<f64>,
    /// Lab transverse momentum of `CM` (`PTCM_LEP`).
    pub pt_cm: Vec<f64>,
    /// Lab longitudinal momentum of `CM` (`PzCM_LEP`).
    pub pz_cm: Vec<f64>,
    /// Azimuthal angle in `CM` between `CM` boost and visible children (`dphiCMI_LEP`).
    pub dphi_cm_i: Vec<f64>,
    /// Azimuthal separation between visible `S` leaves and `MET` (`dphiMET_V_LEP`).
    pub dphi_met_v: Vec<f64>,
    /// Lab invariant mass of `S` (`MS_LEP`).
    pub m_s: Vec<f64>,
    /// Reconstructed parent mass of relabeled hemisphere `a` (`MPa_LEP`).
    pub m_pa: Vec<f64>,
    /// Reconstructed parent mass of relabeled hemisphere `b` (`MPb_LEP`).
    pub m_pb: Vec<f64>,
    /// Reconstructed visible mass of relabeled hemisphere `a` (`MVa_LEP`).
    pub m_va: Vec<f64>,
    /// Reconstructed visible mass of relabeled hemisphere `b` (`MVb_LEP`).
    pub m_vb: Vec<f64>,
    /// Ratio `m_va / m_pa` (`MaRatio_LEP`).
    pub m_a_ratio: Vec<f64>,
    /// Ratio `m_vb / m_pb` (`MbRatio_LEP`).
    pub m_b_ratio: Vec<f64>,
    /// Visible quadratic mass $\sqrt{(M_{La}^2 + M_{Lb}^2) / 2}$ (`MQV_LEP`).
    pub m_qv: Vec<f64>,
    /// $2 M_{QV} / M_{S,S0}$ (`gammaV_LEP`).
    pub gamma_v: Vec<f64>,
    /// Massless parallel-boost-removed parent mass estimator (`Mperp0_LEP`).
    pub m_perp0: Vec<f64>,
    /// Massless parallel-boost-removed inverse Lorentz-boost estimator (`gammaT0_LEP`).
    pub gamma_t0: Vec<f64>,

    // ---- Flags & counts ----
    /// `true` if raw `Lb` had strictly larger mass than raw `La` (`BSideIsA`).
    pub b_side_is_a: Vec<bool>,
    /// Number of leptons assigned to relabeled hemisphere `a` (`Nlep_a_LEP`).
    pub n_lep_a: Vec<u32>,
    /// Number of leptons assigned to relabeled hemisphere `b` (`Nlep_b_LEP`).
    pub n_lep_b: Vec<u32>,

    // ---- Jagged index lists ----
    /// Input lepton indices assigned to relabeled hemisphere `a` (`index_lep_a_LEP`).
    pub index_lep_a: Jagged<i32>,
    /// Input lepton indices assigned to relabeled hemisphere `b` (`index_lep_b_LEP`).
    pub index_lep_b: Jagged<i32>,
}

impl LepsIsrColumns {
    /// Allocates an empty table pre-sized for `capacity` events.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            valid: Vec::with_capacity(capacity),
            pt_isr: Vec::with_capacity(capacity),
            r_isr: Vec::with_capacity(capacity),
            m_perp: Vec::with_capacity(capacity),
            gamma_t: Vec::with_capacity(capacity),
            pt_cm: Vec::with_capacity(capacity),
            pz_cm: Vec::with_capacity(capacity),
            dphi_cm_i: Vec::with_capacity(capacity),
            dphi_met_v: Vec::with_capacity(capacity),
            m_s: Vec::with_capacity(capacity),
            m_pa: Vec::with_capacity(capacity),
            m_pb: Vec::with_capacity(capacity),
            m_va: Vec::with_capacity(capacity),
            m_vb: Vec::with_capacity(capacity),
            m_a_ratio: Vec::with_capacity(capacity),
            m_b_ratio: Vec::with_capacity(capacity),
            m_qv: Vec::with_capacity(capacity),
            gamma_v: Vec::with_capacity(capacity),
            m_perp0: Vec::with_capacity(capacity),
            gamma_t0: Vec::with_capacity(capacity),
            b_side_is_a: Vec::with_capacity(capacity),
            n_lep_a: Vec::with_capacity(capacity),
            n_lep_b: Vec::with_capacity(capacity),
            index_lep_a: jagged_with_event_capacity(capacity),
            index_lep_b: jagged_with_event_capacity(capacity),
        }
    }

    /// Number of event rows stored in this columnar table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.valid.len()
    }

    /// Returns `true` if the table contains zero event rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.valid.is_empty()
    }

    /// Number of event rows with `valid[i] == true`.
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> usize {
        self.valid.iter().filter(|&&v| v).count()
    }

    /// Transposes a slice of per-event optional [`LepsIsrOutput`] results
    /// into columnar storage.
    #[must_use]
    pub fn from_outputs(outputs: &[Option<LepsIsrOutput>]) -> Self {
        let mut cols = Self::with_capacity(outputs.len());
        for opt in outputs {
            match opt {
                Some(out) => cols.push_valid(out),
                None => cols.push_invalid(),
            }
        }
        cols
    }

    fn push_valid(&mut self, out: &LepsIsrOutput) {
        self.valid.push(true);
        self.pt_isr.push(out.pt_isr);
        self.r_isr.push(out.r_isr);
        self.m_perp.push(out.m_perp);
        self.gamma_t.push(out.gamma_t);
        self.pt_cm.push(out.pt_cm);
        self.pz_cm.push(out.pz_cm);
        self.dphi_cm_i.push(out.dphi_cm_i);
        self.dphi_met_v.push(out.dphi_met_v);
        self.m_s.push(out.m_s);
        self.m_pa.push(out.m_pa);
        self.m_pb.push(out.m_pb);
        self.m_va.push(out.m_va);
        self.m_vb.push(out.m_vb);
        self.m_a_ratio.push(out.m_a_ratio);
        self.m_b_ratio.push(out.m_b_ratio);
        self.m_qv.push(out.m_qv);
        self.gamma_v.push(out.gamma_v);
        self.m_perp0.push(out.m_perp0);
        self.gamma_t0.push(out.gamma_t0);
        self.b_side_is_a.push(out.b_side_is_a);
        self.n_lep_a.push(out.n_lep_a as u32);
        self.n_lep_b.push(out.n_lep_b as u32);
        push_indices(&mut self.index_lep_a, &out.index_lep_a);
        push_indices(&mut self.index_lep_b, &out.index_lep_b);
    }

    fn push_invalid(&mut self) {
        self.valid.push(false);
        self.pt_isr.push(f64::NAN);
        self.r_isr.push(f64::NAN);
        self.m_perp.push(f64::NAN);
        self.gamma_t.push(f64::NAN);
        self.pt_cm.push(f64::NAN);
        self.pz_cm.push(f64::NAN);
        self.dphi_cm_i.push(f64::NAN);
        self.dphi_met_v.push(f64::NAN);
        self.m_s.push(f64::NAN);
        self.m_pa.push(f64::NAN);
        self.m_pb.push(f64::NAN);
        self.m_va.push(f64::NAN);
        self.m_vb.push(f64::NAN);
        self.m_a_ratio.push(f64::NAN);
        self.m_b_ratio.push(f64::NAN);
        self.m_qv.push(f64::NAN);
        self.gamma_v.push(f64::NAN);
        self.m_perp0.push(f64::NAN);
        self.gamma_t0.push(f64::NAN);
        self.b_side_is_a.push(false);
        self.n_lep_a.push(0);
        self.n_lep_b.push(0);
        push_empty_indices(&mut self.index_lep_a);
        push_empty_indices(&mut self.index_lep_b);
    }
}

impl PartialEq for LepsIsrColumns {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            valid,
            pt_isr,
            r_isr,
            m_perp,
            gamma_t,
            pt_cm,
            pz_cm,
            dphi_cm_i,
            dphi_met_v,
            m_s,
            m_pa,
            m_pb,
            m_va,
            m_vb,
            m_a_ratio,
            m_b_ratio,
            m_qv,
            gamma_v,
            m_perp0,
            gamma_t0,
            b_side_is_a,
            n_lep_a,
            n_lep_b,
            index_lep_a,
            index_lep_b,
        } = self;

        valid == &other.valid
            && bits_eq(pt_isr, &other.pt_isr)
            && bits_eq(r_isr, &other.r_isr)
            && bits_eq(m_perp, &other.m_perp)
            && bits_eq(gamma_t, &other.gamma_t)
            && bits_eq(pt_cm, &other.pt_cm)
            && bits_eq(pz_cm, &other.pz_cm)
            && bits_eq(dphi_cm_i, &other.dphi_cm_i)
            && bits_eq(dphi_met_v, &other.dphi_met_v)
            && bits_eq(m_s, &other.m_s)
            && bits_eq(m_pa, &other.m_pa)
            && bits_eq(m_pb, &other.m_pb)
            && bits_eq(m_va, &other.m_va)
            && bits_eq(m_vb, &other.m_vb)
            && bits_eq(m_a_ratio, &other.m_a_ratio)
            && bits_eq(m_b_ratio, &other.m_b_ratio)
            && bits_eq(m_qv, &other.m_qv)
            && bits_eq(gamma_v, &other.gamma_v)
            && bits_eq(m_perp0, &other.m_perp0)
            && bits_eq(gamma_t0, &other.gamma_t0)
            && b_side_is_a == &other.b_side_is_a
            && n_lep_a == &other.n_lep_a
            && n_lep_b == &other.n_lep_b
            && index_lep_a == &other.index_lep_a
            && index_lep_b == &other.index_lep_b
    }
}

impl Eq for LepsIsrColumns {}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn jagged_with_event_capacity(events: usize) -> Jagged<i32> {
    let mut offsets = Vec::with_capacity(events + 1);
    offsets.push(0);
    Jagged {
        offsets,
        values: Vec::new(),
    }
}

#[inline]
fn push_indices(jagged: &mut Jagged<i32>, indices: &[usize]) {
    jagged.values.extend(indices.iter().map(|&idx| idx as i32));
    jagged.offsets.push(jagged.values.len());
}

#[inline]
fn push_empty_indices(jagged: &mut Jagged<i32>) {
    jagged.offsets.push(jagged.values.len());
}

#[inline]
fn fill_event_four_vectors<F: Float>(
    particles: Particles<'_, F>,
    event: usize,
    buf: &mut Vec<FourVector>,
) {
    buf.clear();
    let pts = particles.pt().event(event);
    let etas = particles.eta().event(event);
    let phis = particles.phi().event(event);
    let masses = particles.mass().map(|m| m.event(event));
    buf.reserve(pts.len());
    for i in 0..pts.len() {
        let m = masses.map_or(0.0, |ms| ms[i].to_f64());
        buf.push(FourVector::from_pt_eta_phi_m(
            pts[i].to_f64(),
            etas[i].to_f64(),
            phis[i].to_f64(),
            m,
        ));
    }
}

#[derive(Clone, Copy)]
enum MetColumn<'a, F: Float> {
    Polar { pt: &'a [F], phi: &'a [F] },
    Transverse(&'a [Transverse]),
}

impl<F: Float> MetColumn<'_, F> {
    #[inline]
    fn get_vec3(self, event: usize) -> Vec3 {
        match self {
            Self::Polar { pt, phi } => Vec3::from_pt_phi(pt[event].to_f64(), phi[event].to_f64()),
            Self::Transverse(v) => Vec3::from(v[event]),
        }
    }
}

fn validate_batch_shapes<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
) -> Result<usize, RjrError> {
    let n_events = jets.events();
    if leptons.events() != n_events {
        return Err(RjrError::ShapeMismatch {
            message: format!(
                "leptons event count ({}) does not match jets event count ({n_events})",
                leptons.events()
            ),
        });
    }
    match met {
        MetColumn::Polar { pt, phi } => {
            if pt.len() != n_events {
                return Err(RjrError::ShapeMismatch {
                    message: format!(
                        "met_pt length ({}) does not match jets event count ({n_events})",
                        pt.len()
                    ),
                });
            }
            if phi.len() != n_events {
                return Err(RjrError::ShapeMismatch {
                    message: format!(
                        "met_phi length ({}) does not match jets event count ({n_events})",
                        phi.len()
                    ),
                });
            }
        }
        MetColumn::Transverse(v) => {
            if v.len() != n_events {
                return Err(RjrError::ShapeMismatch {
                    message: format!(
                        "met length ({}) does not match jets event count ({n_events})",
                        v.len()
                    ),
                });
            }
        }
    }
    if let Some(m) = mask {
        if m.len() != n_events {
            return Err(RjrError::ShapeMismatch {
                message: format!(
                    "event mask length ({}) does not match jets event count ({n_events})",
                    m.len()
                ),
            });
        }
    }
    if let Some(btags) = jet_is_btag {
        if btags.events() != n_events {
            return Err(RjrError::ShapeMismatch {
                message: format!(
                    "jet_is_btag event count ({}) does not match jets event count ({n_events})",
                    btags.events()
                ),
            });
        }
        let jet_pt = jets.pt();
        for ev in 0..n_events {
            let nj = jet_pt.event(ev).len();
            let nb = btags.event(ev).len();
            if nb != nj {
                return Err(RjrError::ShapeMismatch {
                    message: format!(
                        "jet_is_btag count ({nb}) does not match jet count ({nj}) at event {ev}"
                    ),
                });
            }
        }
    }
    Ok(n_events)
}

#[derive(Default)]
struct T0Scratch {
    solver: JetsLepsIsrSolver,
    jets: Vec<FourVector>,
    leptons: Vec<FourVector>,
    out: JetsLepsIsrOutput,
}

#[derive(Default)]
struct T1Scratch {
    solver: LepsIsrSolver,
    jets: Vec<FourVector>,
    leptons: Vec<FourVector>,
    out: LepsIsrOutput,
}

fn solve_t0_event<F: Float>(
    ev: usize,
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
    scratch: &mut T0Scratch,
) -> Result<bool, RjrError> {
    if let Some(m) = mask {
        if !m[ev] {
            return Ok(false);
        }
    }
    if jets.pt().event(ev).is_empty() {
        return Ok(false);
    }
    fill_event_four_vectors(jets, ev, &mut scratch.jets);
    fill_event_four_vectors(leptons, ev, &mut scratch.leptons);
    let btags = jet_is_btag.map_or(&[][..], |b| b.event(ev));
    let input = EventInputRef::with_btags(&scratch.jets, btags, &scratch.leptons, met.get_vec3(ev));
    scratch.solver.solve_ref_into_opt(input, &mut scratch.out)
}

fn solve_t1_event<F: Float>(
    ev: usize,
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
    scratch: &mut T1Scratch,
) -> Result<bool, RjrError> {
    if let Some(m) = mask {
        if !m[ev] {
            return Ok(false);
        }
    }
    if leptons.pt().event(ev).len() < 2 || jets.pt().event(ev).is_empty() {
        return Ok(false);
    }
    fill_event_four_vectors(jets, ev, &mut scratch.jets);
    fill_event_four_vectors(leptons, ev, &mut scratch.leptons);
    let input = EventInputRef::new(&scratch.jets, &scratch.leptons, met.get_vec3(ev));
    scratch.solver.solve_ref_into(input, &mut scratch.out)?;
    Ok(true)
}

fn run_t0_seq<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<JetsLepsIsrColumns, RjrError> {
    let n_events = validate_batch_shapes(jets, jet_is_btag, leptons, met, mask)?;
    let mut cols = JetsLepsIsrColumns::with_capacity(n_events);
    let mut scratch = T0Scratch::default();
    for ev in 0..n_events {
        match solve_t0_event(ev, jets, jet_is_btag, leptons, met, mask, &mut scratch) {
            Ok(true) => cols.push_valid(&scratch.out),
            Ok(false) => cols.push_invalid(),
            Err(err) => match policy {
                BatchErrorPolicy::FailFast => return Err(err.in_event(ev)),
                BatchErrorPolicy::MarkInvalid => cols.push_invalid(),
            },
        }
    }
    Ok(cols)
}

#[cfg(feature = "rayon")]
fn run_t0_par<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<JetsLepsIsrColumns, RjrError> {
    let n_events = validate_batch_shapes(jets, jet_is_btag, leptons, met, mask)?;
    let results: Vec<Result<Option<JetsLepsIsrOutput>, RjrError>> = (0..n_events)
        .into_par_iter()
        .map_init(T0Scratch::default, |scratch, ev| {
            if solve_t0_event(ev, jets, jet_is_btag, leptons, met, mask, scratch)? {
                Ok(Some(scratch.out.clone()))
            } else {
                Ok(None)
            }
        })
        .collect();
    let mut cols = JetsLepsIsrColumns::with_capacity(n_events);
    for (ev, res) in results.into_iter().enumerate() {
        match res {
            Ok(Some(out)) => cols.push_valid(&out),
            Ok(None) => cols.push_invalid(),
            Err(err) => match policy {
                BatchErrorPolicy::FailFast => return Err(err.in_event(ev)),
                BatchErrorPolicy::MarkInvalid => cols.push_invalid(),
            },
        }
    }
    Ok(cols)
}

fn run_t1_seq<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<LepsIsrColumns, RjrError> {
    let n_events = validate_batch_shapes(jets, None, leptons, met, mask)?;
    let mut cols = LepsIsrColumns::with_capacity(n_events);
    let mut scratch = T1Scratch::default();
    for ev in 0..n_events {
        match solve_t1_event(ev, jets, leptons, met, mask, &mut scratch) {
            Ok(true) => cols.push_valid(&scratch.out),
            Ok(false) => cols.push_invalid(),
            Err(err) => match policy {
                BatchErrorPolicy::FailFast => return Err(err.in_event(ev)),
                BatchErrorPolicy::MarkInvalid => cols.push_invalid(),
            },
        }
    }
    Ok(cols)
}

#[cfg(feature = "rayon")]
fn run_t1_par<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: MetColumn<'_, F>,
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<LepsIsrColumns, RjrError> {
    let n_events = validate_batch_shapes(jets, None, leptons, met, mask)?;
    let results: Vec<Result<Option<LepsIsrOutput>, RjrError>> = (0..n_events)
        .into_par_iter()
        .map_init(T1Scratch::default, |scratch, ev| {
            if solve_t1_event(ev, jets, leptons, met, mask, scratch)? {
                Ok(Some(scratch.out.clone()))
            } else {
                Ok(None)
            }
        })
        .collect();
    let mut cols = LepsIsrColumns::with_capacity(n_events);
    for (ev, res) in results.into_iter().enumerate() {
        match res {
            Ok(Some(out)) => cols.push_valid(&out),
            Ok(None) => cols.push_invalid(),
            Err(err) => match policy {
                BatchErrorPolicy::FailFast => return Err(err.in_event(ev)),
                BatchErrorPolicy::MarkInvalid => cols.push_invalid(),
            },
        }
    }
    Ok(cols)
}

// ---------------------------------------------------------------------------
// Public columnar batch runners
// ---------------------------------------------------------------------------

/// Solves a columnar batch of `JetsLeps_ISR` events sequentially.
///
/// Events with zero jets (`Njet == 0`) or an empty `S` system (all jets assigned
/// to `ISR` and `Nlep == 0`) are marked `valid[i] = false` with `NaN` floats,
/// `false` flags, `0` counts, and empty index lists.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] if event counts or `jet_is_btag` counts
/// disagree, or [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`]
/// for the lowest failing event index if a reconstructed event has non-finite
/// components or exceeds combinatoric limits.
pub fn solve_jets_leps_isr_columns<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_seq(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events sequentially, marking any
/// per-event solver failures (such as non-finite inputs, `> MAX_JETS`, or
/// `> max_trials`) as invalid rows (`valid[i] = false`) instead of aborting.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] if batch-level event counts or
/// `jet_is_btag` counts disagree.
pub fn solve_jets_leps_isr_columns_lenient<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_seq(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::MarkInvalid,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events sequentially with an
/// optional event mask and explicit [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// first failing event's [`RjrError`] (annotated via [`RjrError::in_event`])
/// when `policy == BatchErrorPolicy::FailFast`.
pub fn solve_jets_leps_isr_columns_with_policy<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_seq(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        mask,
        policy,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events sequentially,
/// skipping any row where `mask[i] == false` (in addition to `Njet == 0` or empty `S`).
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or [`RjrError::InvalidInput`] (annotated
/// via [`RjrError::in_event`]) on inconsistent shapes or invalid inputs in active rows.
pub fn solve_jets_leps_isr_columns_masked<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: &[bool],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_seq(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        Some(mask),
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events sequentially
/// using Cartesian [`Transverse`] MET vectors (`px`, `py`).
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or [`RjrError::InvalidInput`] (annotated
/// via [`RjrError::in_event`]) on inconsistent shapes or invalid event inputs.
pub fn solve_jets_leps_isr_columns_transverse<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_seq(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Transverse(met),
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events sequentially using
/// Cartesian [`Transverse`] MET vectors with an optional mask and explicit
/// [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// lowest failing event's [`RjrError`] when `policy == BatchErrorPolicy::FailFast`.
pub fn solve_jets_leps_isr_columns_transverse_with_policy<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_seq(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Transverse(met),
        mask,
        policy,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events in parallel
/// using Rayon.
///
/// Both outputs and error reporting are deterministic and identical to
/// [`solve_jets_leps_isr_columns`] (on multiple failures, the lowest failing
/// event index is always returned).
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or the lowest failing event's
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_jets_leps_isr_columns_par<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_par(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events in parallel using Rayon,
/// marking any per-event solver failures as invalid rows (`valid[i] = false`)
/// instead of aborting.
///
/// Results are bitwise identical to [`solve_jets_leps_isr_columns_lenient`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] if batch-level event counts or
/// `jet_is_btag` counts disagree.
#[cfg(feature = "rayon")]
pub fn solve_jets_leps_isr_columns_par_lenient<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_par(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::MarkInvalid,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events in parallel using Rayon
/// with an optional event mask and explicit [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// lowest failing event's [`RjrError`] (annotated via [`RjrError::in_event`])
/// when `policy == BatchErrorPolicy::FailFast`.
#[cfg(feature = "rayon")]
pub fn solve_jets_leps_isr_columns_par_with_policy<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_par(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        mask,
        policy,
    )
}

/// Solves a masked columnar batch of `JetsLeps_ISR` events in
/// parallel using Rayon.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or the lowest failing active row's
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_jets_leps_isr_columns_masked_par<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: &[bool],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_par(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        Some(mask),
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events in parallel
/// using Cartesian [`Transverse`] MET vectors.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or the lowest failing event's
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_jets_leps_isr_columns_transverse_par<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_par(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Transverse(met),
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of `JetsLeps_ISR` events in parallel using
/// Cartesian [`Transverse`] MET vectors with an optional mask and explicit
/// [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// lowest failing event's [`RjrError`] when `policy == BatchErrorPolicy::FailFast`.
#[cfg(feature = "rayon")]
pub fn solve_jets_leps_isr_columns_transverse_par_with_policy<F: Float>(
    jets: Particles<'_, F>,
    jet_is_btag: Option<JaggedSlice<'_, bool>>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<JetsLepsIsrColumns, RjrError> {
    run_t0_par(
        jets,
        jet_is_btag,
        leptons,
        MetColumn::Transverse(met),
        mask,
        policy,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events sequentially.
///
/// Events with zero jets (`Njet == 0`) or fewer than two leptons (`Nlep < 2`)
/// are marked `valid[i] = false` with `NaN` floats, `false` flags, `0` counts,
/// and empty index lists.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] if event counts disagree, or
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`] if a
/// reconstructed event has non-finite components or exceeds combinatoric limits.
pub fn solve_leps_isr_columns<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_seq(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events sequentially, marking
/// any per-event solver failures (such as non-finite inputs or `> MAX_LEPTONS`)
/// as invalid rows (`valid[i] = false`) instead of aborting.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] if batch-level event counts disagree.
pub fn solve_leps_isr_columns_lenient<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_seq(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::MarkInvalid,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events sequentially with an
/// optional event mask and explicit [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// first failing event's [`RjrError`] (annotated via [`RjrError::in_event`])
/// when `policy == BatchErrorPolicy::FailFast`.
pub fn solve_leps_isr_columns_with_policy<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_seq(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        mask,
        policy,
    )
}

/// Solves a masked columnar batch of leptonic `Leps_ISR` events
/// sequentially, skipping rows where `mask[i] == false`, `Njet == 0`, or `Nlep < 2`.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or [`RjrError::InvalidInput`] (annotated
/// via [`RjrError::in_event`]) on inconsistent shapes or invalid inputs in active rows.
pub fn solve_leps_isr_columns_masked<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: &[bool],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_seq(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        Some(mask),
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events
/// sequentially using Cartesian [`Transverse`] MET vectors.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or [`RjrError::InvalidInput`] (annotated
/// via [`RjrError::in_event`]) on inconsistent shapes or invalid event inputs.
pub fn solve_leps_isr_columns_transverse<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_seq(
        jets,
        leptons,
        MetColumn::Transverse(met),
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events sequentially using
/// Cartesian [`Transverse`] MET vectors with an optional mask and explicit
/// [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// first failing event's [`RjrError`] when `policy == BatchErrorPolicy::FailFast`.
pub fn solve_leps_isr_columns_transverse_with_policy<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_seq(jets, leptons, MetColumn::Transverse(met), mask, policy)
}

/// Solves a columnar batch of leptonic `Leps_ISR` events in
/// parallel using Rayon.
///
/// Both outputs and error reporting are deterministic and identical to
/// [`solve_leps_isr_columns`] (on multiple failures, the lowest failing event
/// index is always returned).
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or the lowest failing event's
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_leps_isr_columns_par<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_par(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events in parallel using
/// Rayon, marking any per-event solver failures as invalid rows
/// (`valid[i] = false`) instead of aborting.
///
/// Results are bitwise identical to [`solve_leps_isr_columns_lenient`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] if batch-level event counts disagree.
#[cfg(feature = "rayon")]
pub fn solve_leps_isr_columns_par_lenient<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_par(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        None,
        BatchErrorPolicy::MarkInvalid,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events in parallel using
/// Rayon with an optional event mask and explicit [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// lowest failing event's [`RjrError`] (annotated via [`RjrError::in_event`])
/// when `policy == BatchErrorPolicy::FailFast`.
#[cfg(feature = "rayon")]
pub fn solve_leps_isr_columns_par_with_policy<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_par(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        mask,
        policy,
    )
}

/// Solves a masked columnar batch of leptonic `Leps_ISR` events in
/// parallel using Rayon.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or the lowest failing active row's
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_leps_isr_columns_masked_par<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met_pt: &[F],
    met_phi: &[F],
    mask: &[bool],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_par(
        jets,
        leptons,
        MetColumn::Polar {
            pt: met_pt,
            phi: met_phi,
        },
        Some(mask),
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events in
/// parallel using Cartesian [`Transverse`] MET vectors.
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] or the lowest failing event's
/// [`RjrError::InvalidInput`] annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_leps_isr_columns_transverse_par<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_par(
        jets,
        leptons,
        MetColumn::Transverse(met),
        None,
        BatchErrorPolicy::FailFast,
    )
}

/// Solves a columnar batch of leptonic `Leps_ISR` events in parallel using
/// Cartesian [`Transverse`] MET vectors with an optional mask and explicit
/// [`BatchErrorPolicy`].
///
/// # Errors
/// Returns [`RjrError::ShapeMismatch`] on batch-level shape mismatches, or the
/// lowest failing event's [`RjrError`] when `policy == BatchErrorPolicy::FailFast`.
#[cfg(feature = "rayon")]
pub fn solve_leps_isr_columns_transverse_par_with_policy<F: Float>(
    jets: Particles<'_, F>,
    leptons: Particles<'_, F>,
    met: &[Transverse],
    mask: Option<&[bool]>,
    policy: BatchErrorPolicy,
) -> Result<LepsIsrColumns, RjrError> {
    run_t1_par(jets, leptons, MetColumn::Transverse(met), mask, policy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isr::{jets_leps_isr, leps_isr, EventInput};

    #[test]
    fn lossless_vector_conversions() {
        let fv = FourVector::new(12.5, -34.25, 56.75, 101.125);
        let mom: Momentum = fv.into();
        assert_eq!(mom.px, fv.px);
        assert_eq!(mom.py, fv.py);
        assert_eq!(mom.pz, fv.pz);
        assert_eq!(mom.e, fv.e);
        let roundtrip: FourVector = mom.into();
        assert_eq!(roundtrip, fv);

        let tr = Transverse::from_cartesian(-45.5, 88.25);
        let v3: Vec3 = tr.into();
        assert_eq!(v3, Vec3::new(-45.5, 88.25, 0.0));
        let tr_back: Transverse = Vec3::new(-45.5, 88.25, 19.0).into();
        assert_eq!(tr_back, tr);
    }

    #[test]
    fn t0_and_t1_columnar_match_row_solvers_and_skip_empty_rows() {
        // 4 events:
        //  ev 0: 3 jets, 2 leptons (valid for both t=0 and t=1)
        //  ev 1: 0 jets, 2 leptons (skipped for both t=0 and t=1: Njet == 0)
        //  ev 2: 2 jets, 1 lepton  (valid for t=0, skipped for t=1: Nlep < 2)
        //  ev 3: 1 jet,  0 leptons (empty S for t=0 -> invalid; Nlep < 2 for t=1 -> invalid)
        let jet_offsets = [0usize, 3, 3, 5, 6];
        let jet_pt = [220.0_f64, 55.0, 32.0, 180.0, 42.0, 190.0];
        let jet_eta = [0.4, -0.8, 1.1, -0.3, 0.9, 0.2];
        let jet_phi = [0.1, 2.9, -2.5, 0.2, -2.7, 0.05];
        let jet_m = [12.0, 6.0, 4.5, 10.0, 5.0, 8.0];
        let jet_b = [false, true, false, false, true, false];

        let lep_offsets = [0usize, 2, 4, 5, 5];
        let lep_pt = [25.0_f64, 14.0, 40.0, 18.0, 30.0];
        let lep_eta = [-0.2, 0.7, 0.1, -0.5, 0.6];
        let lep_phi = [-2.9, -2.2, 1.0, -1.5, -2.8];
        let lep_m = [0.10566_f64, 0.000511, 0.10566, 0.10566, 0.000511];

        let met_pt = [260.0_f64, 150.0, 210.0, 185.0];
        let met_phi = [-3.0_f64, 0.4, -2.95, -3.05];

        let jets = Particles::new(&jet_offsets, &jet_pt, &jet_eta, &jet_phi, Some(&jet_m));
        let btags = JaggedSlice::new(&jet_offsets, &jet_b);
        let leps = Particles::new(&lep_offsets, &lep_pt, &lep_eta, &lep_phi, Some(&lep_m));

        let t0 = solve_jets_leps_isr_columns(jets, Some(btags), leps, &met_pt, &met_phi).unwrap();
        assert_eq!(t0.len(), 4);
        assert!(!t0.is_empty());
        assert_eq!(t0.valid, vec![true, false, true, false]);
        assert_eq!(t0.valid_count(), 2);
        for inv_ev in [1usize, 3] {
            assert!(t0.pt_isr[inv_ev].is_nan());
            assert!(t0.r_isr[inv_ev].is_nan());
            assert!(t0.lephad_e_ratio[inv_ev].is_nan());
            assert_eq!(t0.n_jet_isr[inv_ev], 0);
            assert!(t0.index_jet_isr.event(inv_ev).is_empty());
            assert!(!t0.lead_sjet_pt45[inv_ev]);
        }

        // Compare ev 0 and ev 2 bit-for-bit against single-event row solver.
        for ev in [0usize, 2] {
            let mut input = EventInput::from_pt_eta_phi_m(
                jets.pt().event(ev),
                jets.eta().event(ev),
                jets.phi().event(ev),
                jets.mass().unwrap().event(ev),
                leps.pt().event(ev),
                leps.eta().event(ev),
                leps.phi().event(ev),
                leps.mass().unwrap().event(ev),
                met_pt[ev],
                met_phi[ev],
            )
            .unwrap();
            input.jet_is_btag = btags.event(ev).to_vec();
            let row = jets_leps_isr::solve(&input).unwrap();
            assert_eq!(t0.pt_isr[ev].to_bits(), row.pt_isr.to_bits());
            assert_eq!(t0.r_isr[ev].to_bits(), row.r_isr.to_bits());
            assert_eq!(t0.m_perp[ev].to_bits(), row.m_perp.to_bits());
            assert_eq!(t0.gamma_t[ev].to_bits(), row.gamma_t.to_bits());
            assert_eq!(t0.pt_cm[ev].to_bits(), row.pt_cm.to_bits());
            assert_eq!(t0.pz_cm[ev].to_bits(), row.pz_cm.to_bits());
            assert_eq!(t0.dphi_cm_i[ev].to_bits(), row.dphi_cm_i.to_bits());
            assert_eq!(t0.dphi_met_v[ev].to_bits(), row.dphi_met_v.to_bits());
            assert_eq!(
                t0.lephad_e_ratio[ev].to_bits(),
                row.lephad_e_ratio.to_bits()
            );
            assert_eq!(t0.m_s[ev].to_bits(), row.m_s.to_bits());
            assert_eq!(t0.lead_sjet_pt45[ev], row.lead_sjet_pt45);
            assert_eq!(t0.b_side_is_a[ev], row.b_side_is_a);
            assert_eq!(t0.n_bjet_s[ev] as usize, row.n_bjet_s);
            let expected_isr: Vec<i32> = row.index_jet_isr.iter().map(|&i| i as i32).collect();
            assert_eq!(t0.index_jet_isr.event(ev), expected_isr.as_slice());
        }

        // Transverse MET runner must match polar MET runner bit-for-bit (including NaN rows).
        let met_tr: Vec<Transverse> = met_pt
            .iter()
            .zip(&met_phi)
            .map(|(&pt, &phi)| Vec3::from_pt_phi(pt, phi).into())
            .collect();
        let t0_tr =
            solve_jets_leps_isr_columns_transverse(jets, Some(btags), leps, &met_tr).unwrap();
        assert_eq!(t0_tr, t0);

        // Masked runner skips ev 2 cleanly.
        let t0_masked = solve_jets_leps_isr_columns_masked(
            jets,
            Some(btags),
            leps,
            &met_pt,
            &met_phi,
            &[true, true, false, true],
        )
        .unwrap();
        assert_eq!(t0_masked.valid, vec![true, false, false, false]);
        assert_eq!(t0_masked.pt_isr[0].to_bits(), t0.pt_isr[0].to_bits());
        assert!(t0_masked.pt_isr[2].is_nan());

        // t=1 Leps_ISR columnar runner: 0-jet ev 1 is also marked invalid.
        let t1 = solve_leps_isr_columns(jets, leps, &met_pt, &met_phi).unwrap();
        assert_eq!(t1.len(), 4);
        assert_eq!(t1.valid, vec![true, false, false, false]);
        assert_eq!(t1.valid_count(), 1);
        for inv_ev in [1usize, 2, 3] {
            assert!(t1.pt_isr[inv_ev].is_nan());
            assert!(t1.index_lep_a.event(inv_ev).is_empty());
        }

        {
            let ev = 0usize;
            let input = EventInput::from_pt_eta_phi_m(
                jets.pt().event(ev),
                jets.eta().event(ev),
                jets.phi().event(ev),
                jets.mass().unwrap().event(ev),
                leps.pt().event(ev),
                leps.eta().event(ev),
                leps.phi().event(ev),
                leps.mass().unwrap().event(ev),
                met_pt[ev],
                met_phi[ev],
            )
            .unwrap();
            let row = leps_isr::solve(&input).unwrap();
            assert_eq!(t1.pt_isr[ev].to_bits(), row.pt_isr.to_bits());
            assert_eq!(t1.r_isr[ev].to_bits(), row.r_isr.to_bits());
            assert_eq!(t1.m_perp[ev].to_bits(), row.m_perp.to_bits());
            assert_eq!(t1.m_pa[ev].to_bits(), row.m_pa.to_bits());
            assert_eq!(t1.m_va[ev].to_bits(), row.m_va.to_bits());
            assert_eq!(t1.b_side_is_a[ev], row.b_side_is_a);
        }

        // f32 NanoAOD-style inputs work zero-copy via Float trait.
        let jet_pt32: Vec<f32> = jet_pt.iter().map(|&x| x as f32).collect();
        let jet_eta32: Vec<f32> = jet_eta.iter().map(|&x| x as f32).collect();
        let jet_phi32: Vec<f32> = jet_phi.iter().map(|&x| x as f32).collect();
        let lep_pt32: Vec<f32> = lep_pt.iter().map(|&x| x as f32).collect();
        let lep_eta32: Vec<f32> = lep_eta.iter().map(|&x| x as f32).collect();
        let lep_phi32: Vec<f32> = lep_phi.iter().map(|&x| x as f32).collect();
        let met_pt32: Vec<f32> = met_pt.iter().map(|&x| x as f32).collect();
        let met_phi32: Vec<f32> = met_phi.iter().map(|&x| x as f32).collect();
        let jets32 = Particles::massless(&jet_offsets, &jet_pt32, &jet_eta32, &jet_phi32);
        let leps32 = Particles::massless(&lep_offsets, &lep_pt32, &lep_eta32, &lep_phi32);
        let t0_32 =
            solve_jets_leps_isr_columns(jets32, None, leps32, &met_pt32, &met_phi32).unwrap();
        assert_eq!(t0_32.valid, vec![true, false, true, false]);
        assert!(t0_32.pt_isr[0].is_finite());

        #[cfg(feature = "rayon")]
        {
            let t0_par =
                solve_jets_leps_isr_columns_par(jets, Some(btags), leps, &met_pt, &met_phi)
                    .unwrap();
            assert_eq!(t0, t0_par);

            let t1_par = solve_leps_isr_columns_par(jets, leps, &met_pt, &met_phi).unwrap();
            assert_eq!(t1, t1_par);
        }
    }

    #[test]
    fn bitwise_partial_eq_handles_nan_rows_and_detects_bit_differences() {
        let mut a = JetsLepsIsrColumns::with_capacity(2);
        a.push_invalid();
        a.push_invalid();
        let mut b = a.clone();
        assert_eq!(a, b);
        b.pt_isr[0] = 0.0;
        assert_ne!(a, b);
        a.pt_isr[0] = -0.0;
        assert_ne!(a, b);

        let mut c = LepsIsrColumns::with_capacity(2);
        c.push_invalid();
        let mut d = c.clone();
        assert_eq!(c, d);
        d.gamma_t0[0] = 1.0;
        assert_ne!(c, d);
    }

    #[test]
    fn deterministic_lowest_index_error_and_lenient_mode() {
        // Build 32 events so Rayon distributes work across multiple threads.
        // Failing events:
        //   ev 5  : NaN jet pT (fails both t0 and t1)
        //   ev 13 : 21 jets (> MAX_JETS, fails t0)
        //   ev 21 : +inf MET (fails both t0 and t1)
        let n_events = 32usize;
        let mut jet_offsets = Vec::with_capacity(n_events + 1);
        let mut jet_pt = Vec::new();
        let mut jet_eta = Vec::new();
        let mut jet_phi = Vec::new();
        let mut jet_m = Vec::new();
        jet_offsets.push(0);

        let mut lep_offsets = Vec::with_capacity(n_events + 1);
        let mut lep_pt = Vec::new();
        let mut lep_eta = Vec::new();
        let mut lep_phi = Vec::new();
        let mut lep_m = Vec::new();
        lep_offsets.push(0);

        let mut met_pt = Vec::with_capacity(n_events);
        let mut met_phi = Vec::with_capacity(n_events);

        for ev in 0..n_events {
            if ev == 13 {
                for j in 0..21 {
                    jet_pt.push(100.0 - j as f64);
                    jet_eta.push(0.1 * (j as f64 - 10.0));
                    jet_phi.push(0.2 * j as f64 - 2.0);
                    jet_m.push(5.0);
                }
            } else {
                let p0 = if ev == 5 { f64::NAN } else { 200.0 + ev as f64 };
                jet_pt.extend_from_slice(&[p0, 48.0]);
                jet_eta.extend_from_slice(&[0.3, -0.6]);
                jet_phi.extend_from_slice(&[0.15, -2.6]);
                jet_m.extend_from_slice(&[10.0, 5.0]);
            }
            jet_offsets.push(jet_pt.len());

            lep_pt.extend_from_slice(&[32.0, 18.0]);
            lep_eta.extend_from_slice(&[-0.2, 0.5]);
            lep_phi.extend_from_slice(&[-2.8, -2.1]);
            lep_m.extend_from_slice(&[0.10566, 0.10566]);
            lep_offsets.push(lep_pt.len());

            met_pt.push(if ev == 21 { f64::INFINITY } else { 240.0 });
            met_phi.push(-2.95);
        }

        let jets = Particles::new(&jet_offsets, &jet_pt, &jet_eta, &jet_phi, Some(&jet_m));
        let leps = Particles::new(&lep_offsets, &lep_pt, &lep_eta, &lep_phi, Some(&lep_m));

        // Fail-fast sequential always reports lowest failing index (event 5).
        let err_t0_seq =
            solve_jets_leps_isr_columns(jets, None, leps, &met_pt, &met_phi).unwrap_err();
        assert!(
            matches!(&err_t0_seq, RjrError::InvalidInput { message } if message.starts_with("event 5:")),
            "expected event 5 error, got {err_t0_seq:?}"
        );
        let err_t1_seq = solve_leps_isr_columns(jets, leps, &met_pt, &met_phi).unwrap_err();
        assert!(
            matches!(&err_t1_seq, RjrError::InvalidInput { message } if message.starts_with("event 5:")),
            "expected event 5 error, got {err_t1_seq:?}"
        );

        // Lenient sequential marks bad rows invalid and solves all remaining events.
        let t0_len =
            solve_jets_leps_isr_columns_lenient(jets, None, leps, &met_pt, &met_phi).unwrap();
        assert_eq!(t0_len.len(), n_events);
        assert_eq!(t0_len.valid_count(), n_events - 3);
        for bad in [5usize, 13, 21] {
            assert!(!t0_len.valid[bad]);
            assert!(t0_len.pt_isr[bad].is_nan());
        }
        assert!(t0_len.valid[0] && t0_len.pt_isr[0].is_finite());
        assert!(t0_len.valid[14] && t0_len.pt_isr[14].is_finite());

        let t1_len = solve_leps_isr_columns_lenient(jets, leps, &met_pt, &met_phi).unwrap();
        assert_eq!(t1_len.len(), n_events);
        // For Leps_ISR, 21 jets is fine (jets are summed into ISR), so only ev 5 and ev 21 fail.
        assert_eq!(t1_len.valid_count(), n_events - 2);
        assert!(!t1_len.valid[5]);
        assert!(t1_len.valid[13]);
        assert!(!t1_len.valid[21]);

        #[cfg(feature = "rayon")]
        {
            for _ in 0..8 {
                let err_t0_par =
                    solve_jets_leps_isr_columns_par(jets, None, leps, &met_pt, &met_phi)
                        .unwrap_err();
                assert_eq!(err_t0_par, err_t0_seq);

                let err_t1_par =
                    solve_leps_isr_columns_par(jets, leps, &met_pt, &met_phi).unwrap_err();
                assert_eq!(err_t1_par, err_t1_seq);
            }

            let t0_len_par =
                solve_jets_leps_isr_columns_par_lenient(jets, None, leps, &met_pt, &met_phi)
                    .unwrap();
            assert_eq!(t0_len, t0_len_par);

            let t1_len_par =
                solve_leps_isr_columns_par_lenient(jets, leps, &met_pt, &met_phi).unwrap();
            assert_eq!(t1_len, t1_len_par);
        }

        // Lenient mode still rejects batch-level shape mismatches.
        let err = solve_jets_leps_isr_columns_lenient(jets, None, leps, &met_pt[..1], &met_phi)
            .unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));
    }

    #[test]
    fn rejects_shape_mismatches() {
        let j_off = [0usize, 1];
        let l_off = [0usize, 1, 2];
        let jets = Particles::massless(&j_off, &[100.0_f64], &[0.0], &[0.0]);
        let leps = Particles::massless(&l_off, &[20.0_f64, 15.0], &[0.0, 0.1], &[1.0, -1.0]);
        let err = solve_jets_leps_isr_columns(jets, None, leps, &[100.0], &[0.0]).unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));

        let l_off_ok = [0usize, 1];
        let leps_ok = Particles::massless(&l_off_ok, &[20.0_f64], &[0.0], &[1.0]);
        let bad_btags = JaggedSlice::new(&[0usize, 2], &[true, false]);
        let err = solve_jets_leps_isr_columns(jets, Some(bad_btags), leps_ok, &[100.0], &[0.0])
            .unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));

        let err =
            solve_jets_leps_isr_columns(jets, None, leps_ok, &[100.0, 50.0], &[0.0]).unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));

        let err = solve_jets_leps_isr_columns_masked(
            jets,
            None,
            leps_ok,
            &[100.0],
            &[0.0],
            &[true, false],
        )
        .unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));
    }
}
