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

use core::ops::Range;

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

/// One output column: how it stores an observable of the row output and an invalid row.
trait Column {
    type Observable;

    fn with_capacity(events: usize) -> Self;
    fn push_value(&mut self, value: &Self::Observable);
    fn push_missing(&mut self);
    #[cfg(feature = "rayon")]
    fn append(&mut self, other: Self);
    /// Equality that compares floating-point values bit for bit.
    fn bits_eq(&self, other: &Self) -> bool;
}

macro_rules! flat_column {
    ($Stored:ty, $Observable:ty, $missing:expr, $to_bits:expr) => {
        impl Column for Vec<$Stored> {
            type Observable = $Observable;

            fn with_capacity(events: usize) -> Self {
                Vec::with_capacity(events)
            }

            fn push_value(&mut self, value: &$Observable) {
                self.push(*value as $Stored);
            }

            fn push_missing(&mut self) {
                self.push($missing);
            }

            #[cfg(feature = "rayon")]
            fn append(&mut self, other: Self) {
                self.extend_from_slice(&other);
            }

            fn bits_eq(&self, other: &Self) -> bool {
                self.iter().map($to_bits).eq(other.iter().map($to_bits))
            }
        }
    };
}

flat_column!(f64, f64, f64::NAN, |v| v.to_bits());
flat_column!(bool, bool, false, |v| *v);
flat_column!(u32, usize, 0, |v| *v);

impl Column for Jagged<i32> {
    type Observable = Vec<usize>;

    fn with_capacity(events: usize) -> Self {
        let mut offsets = Vec::with_capacity(events + 1);
        offsets.push(0);
        Jagged {
            offsets,
            values: Vec::new(),
        }
    }

    fn push_value(&mut self, indices: &Vec<usize>) {
        self.values
            .extend(indices.iter().map(|&index| index as i32));
        self.offsets.push(self.values.len());
    }

    fn push_missing(&mut self) {
        self.offsets.push(self.values.len());
    }

    #[cfg(feature = "rayon")]
    fn append(&mut self, other: Self) {
        let shift = self.values.len();
        self.values.extend_from_slice(&other.values);
        self.offsets
            .extend(other.offsets[1..].iter().map(|offset| offset + shift));
    }

    fn bits_eq(&self, other: &Self) -> bool {
        self == other
    }
}

/// A columnar table filled row by row from per-event outputs.
pub(crate) trait Table: Sized {
    type Output;

    fn with_rows(capacity: usize) -> Self;
    fn push_valid(&mut self, output: &Self::Output);
    fn push_invalid(&mut self);
    #[cfg(feature = "rayon")]
    fn append(&mut self, other: Self);
}

/// Declares the columnar table of a row output struct in ordinary struct syntax. Every column
/// except `valid` is named after the output field it stores.
macro_rules! table_of {
    (
        $Output:ident =>
        $(#[$struct_meta:meta])*
        pub struct $Columns:ident {
            $(#[$valid_meta:meta])*
            pub valid: Vec<bool>,
            $($(#[$meta:meta])* pub $column:ident: $Type:ty,)*
        }
    ) => {
        $(#[$struct_meta])*
        #[derive(Debug, Clone, Default)]
        pub struct $Columns {
            $(#[$valid_meta])*
            pub valid: Vec<bool>,
            $($(#[$meta])* pub $column: $Type,)*
        }

        impl $Columns {
            /// Allocates an empty table pre-sized for `capacity` events.
            #[must_use]
            pub fn with_capacity(capacity: usize) -> Self {
                Self::with_rows(capacity)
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

            #[doc = concat!(
                "Transposes a slice of per-event optional [`", stringify!($Output), "`] results\n",
                "into columnar storage."
            )]
            #[must_use]
            pub fn from_outputs(outputs: &[Option<$Output>]) -> Self {
                let mut columns = Self::with_rows(outputs.len());
                for output in outputs {
                    match output {
                        Some(output) => columns.push_valid(output),
                        None => columns.push_invalid(),
                    }
                }
                columns
            }
        }

        impl Table for $Columns {
            type Output = $Output;

            fn with_rows(capacity: usize) -> Self {
                Self {
                    valid: Vec::with_capacity(capacity),
                    $($column: Column::with_capacity(capacity),)*
                }
            }

            fn push_valid(&mut self, output: &$Output) {
                self.valid.push(true);
                $(self.$column.push_value(&output.$column);)*
            }

            fn push_invalid(&mut self) {
                self.valid.push(false);
                $(self.$column.push_missing();)*
            }

            #[cfg(feature = "rayon")]
            fn append(&mut self, other: Self) {
                self.valid.extend(other.valid);
                $(Column::append(&mut self.$column, other.$column);)*
            }
        }

        impl PartialEq for $Columns {
            fn eq(&self, other: &Self) -> bool {
                self.valid == other.valid $(&& self.$column.bits_eq(&other.$column))*
            }
        }

        impl Eq for $Columns {}
    };
}

table_of! {
    JetsLepsIsrOutput =>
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
}

table_of! {
    LepsIsrOutput =>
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
}

// ---------------------------------------------------------------------------
// Batch evaluation
// ---------------------------------------------------------------------------

/// A row solver that can run over a columnar batch.
pub(crate) trait Topology: Default {
    type Output: Default;
    type Columns: Table<Output = Self::Output> + Send;

    /// Rows with fewer leptons (or without jets) cannot form the topology and are skipped.
    const MIN_LEPTONS: usize;

    /// Solves one event into `out`, returning `false` if its solution leaves `S` empty.
    fn solve_row(
        &mut self,
        input: EventInputRef<'_>,
        out: &mut Self::Output,
    ) -> Result<bool, RjrError>;
}

impl Topology for JetsLepsIsrSolver {
    type Output = JetsLepsIsrOutput;
    type Columns = JetsLepsIsrColumns;
    const MIN_LEPTONS: usize = 0;

    fn solve_row(
        &mut self,
        input: EventInputRef<'_>,
        out: &mut JetsLepsIsrOutput,
    ) -> Result<bool, RjrError> {
        self.solve_ref_into_opt(input, out)
    }
}

impl Topology for LepsIsrSolver {
    type Output = LepsIsrOutput;
    type Columns = LepsIsrColumns;
    const MIN_LEPTONS: usize = 2;

    fn solve_row(
        &mut self,
        input: EventInputRef<'_>,
        out: &mut LepsIsrOutput,
    ) -> Result<bool, RjrError> {
        self.solve_ref_into(input, out).map(|()| true)
    }
}

/// Solver and row buffers reused from event to event.
#[derive(Default)]
struct Scratch<T: Topology> {
    solver: T,
    jets: Vec<FourVector>,
    leptons: Vec<FourVector>,
    out: T::Output,
}

#[derive(Clone, Copy)]
pub(crate) enum Met<'a, F: Float> {
    /// `(met_pt, met_phi)` columns.
    Polar(&'a [F], &'a [F]),
    Transverse(&'a [Transverse]),
}

impl<F: Float> Met<'_, F> {
    fn event(self, event: usize) -> Vec3 {
        match self {
            Self::Polar(pt, phi) => Vec3::from_pt_phi(pt[event].to_f64(), phi[event].to_f64()),
            Self::Transverse(met) => Vec3::from(met[event]),
        }
    }
}

/// Borrowed inputs and options of one columnar batch. By default there are no b-tags, no mask,
/// and the first failing event aborts the batch.
#[derive(Clone, Copy)]
pub(crate) struct Batch<'a, F: Float> {
    jets: Particles<'a, F>,
    leptons: Particles<'a, F>,
    met: Met<'a, F>,
    jet_is_btag: Option<JaggedSlice<'a, bool>>,
    mask: Option<&'a [bool]>,
    policy: BatchErrorPolicy,
}

impl<'a, F: Float> Batch<'a, F> {
    pub(crate) fn new(jets: Particles<'a, F>, leptons: Particles<'a, F>, met: Met<'a, F>) -> Self {
        Self {
            jets,
            leptons,
            met,
            jet_is_btag: None,
            mask: None,
            policy: BatchErrorPolicy::FailFast,
        }
    }

    pub(crate) fn btags(self, jet_is_btag: Option<JaggedSlice<'a, bool>>) -> Self {
        Self {
            jet_is_btag,
            ..self
        }
    }

    fn mask(self, mask: Option<&'a [bool]>) -> Self {
        Self { mask, ..self }
    }

    pub(crate) fn policy(self, policy: BatchErrorPolicy) -> Self {
        Self { policy, ..self }
    }

    fn validate_shapes(&self) -> Result<(), RjrError> {
        let n_events = self.jets.events();
        let require_events = |what: &str, n: usize| {
            if n == n_events {
                return Ok(());
            }
            Err(RjrError::shape_mismatch(format!(
                "{what} ({n}) does not match jets event count ({n_events})"
            )))
        };
        require_events("leptons event count", self.leptons.events())?;
        match self.met {
            Met::Polar(pt, phi) => {
                require_events("met_pt length", pt.len())?;
                require_events("met_phi length", phi.len())?;
            }
            Met::Transverse(met) => require_events("met length", met.len())?,
        }
        if let Some(mask) = self.mask {
            require_events("event mask length", mask.len())?;
        }
        if let Some(btags) = self.jet_is_btag {
            require_events("jet_is_btag event count", btags.events())?;
            for ev in 0..n_events {
                let nj = self.jets.pt().event(ev).len();
                let nb = btags.event(ev).len();
                if nb != nj {
                    return Err(RjrError::shape_mismatch(format!(
                        "jet_is_btag count ({nb}) does not match jet count ({nj}) at event {ev}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn solve<T: Topology>(&self) -> Result<T::Columns, RjrError> {
        self.validate_shapes()?;
        self.solve_rows::<T>(0..self.jets.events(), &mut Scratch::default())
    }

    /// Solves short runs of rows in parallel and joins them in order, so results and the
    /// reported error are identical to [`Self::solve`].
    #[cfg(feature = "rayon")]
    pub(crate) fn solve_par<T: Topology + Send>(&self) -> Result<T::Columns, RjrError>
    where
        T::Output: Send,
    {
        self.validate_shapes()?;
        let n_events = self.jets.events();
        let rows_per_task = (n_events / (8 * rayon::current_num_threads())).clamp(1, 256);
        let parts: Vec<Result<T::Columns, RjrError>> = (0..n_events.div_ceil(rows_per_task))
            .into_par_iter()
            .map_init(Scratch::<T>::default, |scratch, task| {
                let first = task * rows_per_task;
                let last = (first + rows_per_task).min(n_events);
                self.solve_rows(first..last, scratch)
            })
            .collect();
        let mut columns = T::Columns::with_rows(n_events);
        for part in parts {
            columns.append(part?);
        }
        Ok(columns)
    }

    fn solve_rows<T: Topology>(
        &self,
        events: Range<usize>,
        scratch: &mut Scratch<T>,
    ) -> Result<T::Columns, RjrError> {
        let mut columns = T::Columns::with_rows(events.len());
        for event in events {
            match self.solve_event(event, scratch) {
                Ok(true) => columns.push_valid(&scratch.out),
                Err(err) if self.policy == BatchErrorPolicy::FailFast => {
                    return Err(err.in_event(event))
                }
                Ok(false) | Err(_) => columns.push_invalid(),
            }
        }
        Ok(columns)
    }

    /// Solves one event into `scratch.out`, returning `false` if the row is masked out or cannot
    /// form the topology.
    fn solve_event<T: Topology>(
        &self,
        event: usize,
        scratch: &mut Scratch<T>,
    ) -> Result<bool, RjrError> {
        let is_masked_out = self.mask.is_some_and(|mask| !mask[event]);
        if is_masked_out
            || self.jets.pt().event(event).is_empty()
            || self.leptons.pt().event(event).len() < T::MIN_LEPTONS
        {
            return Ok(false);
        }
        load_four_vectors(self.jets, event, &mut scratch.jets);
        load_four_vectors(self.leptons, event, &mut scratch.leptons);
        let btags = self.jet_is_btag.map_or(&[][..], |b| b.event(event));
        let met = self.met.event(event);
        let input = EventInputRef::with_btags(&scratch.jets, btags, &scratch.leptons, met);
        scratch.solver.solve_row(input, &mut scratch.out)
    }
}

fn load_four_vectors<F: Float>(
    particles: Particles<'_, F>,
    event: usize,
    four_vectors: &mut Vec<FourVector>,
) {
    let pt = particles.pt().event(event);
    let eta = particles.eta().event(event);
    let phi = particles.phi().event(event);
    let mass = particles.mass().map(|mass| mass.event(event));
    four_vectors.clear();
    four_vectors.extend((0..pt.len()).map(|i| {
        FourVector::from_pt_eta_phi_m(
            pt[i].to_f64(),
            eta[i].to_f64(),
            phi[i].to_f64(),
            mass.map_or(0.0, |mass| mass[i].to_f64()),
        )
    }));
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .solve::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .policy(BatchErrorPolicy::MarkInvalid)
        .solve::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .mask(mask)
        .policy(policy)
        .solve::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .mask(Some(mask))
        .solve::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met))
        .btags(jet_is_btag)
        .solve::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met))
        .btags(jet_is_btag)
        .mask(mask)
        .policy(policy)
        .solve::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .solve_par::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .policy(BatchErrorPolicy::MarkInvalid)
        .solve_par::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .mask(mask)
        .policy(policy)
        .solve_par::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .btags(jet_is_btag)
        .mask(Some(mask))
        .solve_par::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met))
        .btags(jet_is_btag)
        .solve_par::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met))
        .btags(jet_is_btag)
        .mask(mask)
        .policy(policy)
        .solve_par::<JetsLepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi)).solve::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .policy(BatchErrorPolicy::MarkInvalid)
        .solve::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .mask(mask)
        .policy(policy)
        .solve::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .mask(Some(mask))
        .solve::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met)).solve::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met))
        .mask(mask)
        .policy(policy)
        .solve::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi)).solve_par::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .policy(BatchErrorPolicy::MarkInvalid)
        .solve_par::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .mask(mask)
        .policy(policy)
        .solve_par::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Polar(met_pt, met_phi))
        .mask(Some(mask))
        .solve_par::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met)).solve_par::<LepsIsrSolver>()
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
    Batch::new(jets, leptons, Met::Transverse(met))
        .mask(mask)
        .policy(policy)
        .solve_par::<LepsIsrSolver>()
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
