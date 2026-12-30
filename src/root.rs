//! Optional `hep-root` integration: pure-Rust ROOT TTree readers for kinematic
//! analysis ntuple trees, stored RJR reference branches, and standard CMS
//! NanoAOD `Events` trees.
//!
//! Built on [`hep_root::RootFile`] (supporting both local files and arbitrary
//! [`hep_root::ByteSource`] implementations) and [`hep_columns`] jagged/particle
//! containers with zero `unsafe` code.
//!
//! Two standard ROOT layouts are supported out of the box:
//! - **Kinematic analysis ntuple trees** (`PT_jet`/`Eta_jet`/`Phi_jet`/`M_jet`,
//!   `PT_lep`/`Eta_lep`/`Phi_lep`/`M_lep`, `MET`/`MET_phi`, optional
//!   `BtagID_jet`, and optional stored RJR reference branches): loaded via
//!   [`read_ntuple_range`] / [`read_ntuple_file`] and
//!   [`read_ntuple_reference_range`] / [`read_ntuple_reference_file`].
//! - **Standard CMS NanoAOD `Events` trees** (`run`, `luminosityBlock`,
//!   `event`, `Jet_pt`/`eta`/`phi`/`mass`, `Electron_pt`/`eta`/`phi`/`mass`,
//!   `Muon_pt`/`eta`/`phi`/`mass`, `PuppiMET_pt`/`phi` with `MET_pt`/`phi`
//!   fallback): loaded via [`read_nanoaod_range`] / [`read_nanoaod_file`] (or
//!   with object-level kinematic/multiplicity cuts via
//!   [`read_nanoaod_range_with_selection`] /
//!   [`read_nanoaod_file_with_selection`] and [`NanoAodSelection`]), merging
//!   electrons and muons per event in descending $p_T$ order.

use std::path::Path;

use hep_columns::vectors::{OwnedParticles, Particles};
use hep_columns::{Jagged, JaggedSlice};
use hep_root::columns::Kind;
use hep_root::source::LocalFile;
use hep_root::{ByteSource, RootFile, Tree, Values};

use crate::columns::{Batch, BatchErrorPolicy, JetsLepsIsrColumns, LepsIsrColumns, Met};
use crate::error::RjrError;
use crate::isr::{JetsLepsIsrSolver, LepsIsrSolver, MAX_JETS, MAX_LEPTONS};

/// Declares [`NtupleRjrReference`], one optional column per stored branch.
macro_rules! reference_branches {
    ($(#[$struct_meta:meta])* pub struct $Reference:ident {
        $($(#[$meta:meta])* $branch:literal => pub $field:ident: $Column:ty,)*
    }) => {
        $(#[$struct_meta])*
        pub struct $Reference {
            /// Number of tree entries covered by this reference slice.
            pub entries: usize,
            $($(#[$meta])* pub $field: Option<$Column>,)*
        }

        impl $Reference {
            /// Returns `true` if at least one stored RJR branch was found in the tree.
            #[must_use]
            pub fn has_any(&self) -> bool {
                false $(|| self.$field.is_some())*
            }

            fn read<S: ByteSource>(slice: &TreeSlice<'_, S>) -> Result<Self, RjrError> {
                Ok(Self {
                    entries: slice.entries,
                    $($field: slice.optional($branch)?,)*
                })
            }
        }
    };
}

reference_branches! {
    /// Optional stored RJR reference branches read from an analysis ROOT TTree.
    ///
    /// Any branch absent in a particular ntuple layout is decoded as `None` rather
    /// than failing the read.
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct NtupleRjrReference {
        // ---- t = 0 (JetsLeps_ISR) scalar observables ----
        /// Stored `PTISR` column.
        "PTISR" => pub pt_isr: Vec<f64>,
        /// Stored `RISR` column.
        "RISR" => pub r_isr: Vec<f64>,
        /// Stored `Mperp` column.
        "Mperp" => pub m_perp: Vec<f64>,
        /// Stored `gammaT` column.
        "gammaT" => pub gamma_t: Vec<f64>,
        /// Stored `PTCM` column.
        "PTCM" => pub pt_cm: Vec<f64>,
        /// Stored `PzCM` column.
        "PzCM" => pub pz_cm: Vec<f64>,
        /// Stored `dphiCMI` column.
        "dphiCMI" => pub dphi_cm_i: Vec<f64>,
        /// Stored `dphiMET_V` column.
        "dphiMET_V" => pub dphi_met_v: Vec<f64>,
        /// Stored `lephad_E_ratio` column.
        "lephad_E_ratio" => pub lephad_e_ratio: Vec<f64>,
        /// Stored `leadSjet_Pt45` flag column.
        "leadSjet_Pt45" => pub lead_sjet_pt45: Vec<bool>,

        // ---- t = 0 multiplicity counts ----
        /// Stored `Njet_ISR` count column.
        "Njet_ISR" => pub n_jet_isr: Vec<i32>,
        /// Stored `Njet_S` count column.
        "Njet_S" => pub n_jet_s: Vec<i32>,
        /// Stored `Njet_a` count column.
        "Njet_a" => pub n_jet_a: Vec<i32>,
        /// Stored `Njet_b` count column.
        "Njet_b" => pub n_jet_b: Vec<i32>,
        /// Stored `Nbjet_ISR` count column.
        "Nbjet_ISR" => pub n_bjet_isr: Vec<i32>,
        /// Stored `Nbjet_S` count column.
        "Nbjet_S" => pub n_bjet_s: Vec<i32>,
        /// Stored `Nbjet_a` count column.
        "Nbjet_a" => pub n_bjet_a: Vec<i32>,
        /// Stored `Nbjet_b` count column.
        "Nbjet_b" => pub n_bjet_b: Vec<i32>,
        /// Stored `Nlep_S` count column.
        "Nlep_S" => pub n_lep_s: Vec<i32>,
        /// Stored `Nlep_a` count column.
        "Nlep_a" => pub n_lep_a: Vec<i32>,
        /// Stored `Nlep_b` count column.
        "Nlep_b" => pub n_lep_b: Vec<i32>,

        // ---- t = 0 jagged index lists ----
        /// Stored `index_jet_ISR` jagged column.
        "index_jet_ISR" => pub index_jet_isr: Jagged<i32>,
        /// Stored `index_jet_S` jagged column.
        "index_jet_S" => pub index_jet_s: Jagged<i32>,
        /// Stored `index_jet_a` jagged column.
        "index_jet_a" => pub index_jet_a: Jagged<i32>,
        /// Stored `index_jet_b` jagged column.
        "index_jet_b" => pub index_jet_b: Jagged<i32>,
        /// Stored `index_lep_S` jagged column.
        "index_lep_S" => pub index_lep_s: Jagged<i32>,
        /// Stored `index_lep_a` jagged column.
        "index_lep_a" => pub index_lep_a: Jagged<i32>,
        /// Stored `index_lep_b` jagged column.
        "index_lep_b" => pub index_lep_b: Jagged<i32>,

        // ---- t = 1 (Leps_ISR / *_LEP) scalar observables ----
        /// Stored `PTISR_LEP` column.
        "PTISR_LEP" => pub pt_isr_lep: Vec<f64>,
        /// Stored `RISR_LEP` column.
        "RISR_LEP" => pub r_isr_lep: Vec<f64>,
        /// Stored `Mperp_LEP` column.
        "Mperp_LEP" => pub m_perp_lep: Vec<f64>,
        /// Stored `gammaT_LEP` column.
        "gammaT_LEP" => pub gamma_t_lep: Vec<f64>,
        /// Stored `PTCM_LEP` column.
        "PTCM_LEP" => pub pt_cm_lep: Vec<f64>,
        /// Stored `PzCM_LEP` column.
        "PzCM_LEP" => pub pz_cm_lep: Vec<f64>,
        /// Stored `dphiCMI_LEP` column.
        "dphiCMI_LEP" => pub dphi_cm_i_lep: Vec<f64>,
        /// Stored `dphiMET_V_LEP` column.
        "dphiMET_V_LEP" => pub dphi_met_v_lep: Vec<f64>,
        /// Stored `MS_LEP` column.
        "MS_LEP" => pub m_s_lep: Vec<f64>,
        /// Stored `MPa_LEP` column.
        "MPa_LEP" => pub m_pa_lep: Vec<f64>,
        /// Stored `MPb_LEP` column.
        "MPb_LEP" => pub m_pb_lep: Vec<f64>,
        /// Stored `MVa_LEP` column.
        "MVa_LEP" => pub m_va_lep: Vec<f64>,
        /// Stored `MVb_LEP` column.
        "MVb_LEP" => pub m_vb_lep: Vec<f64>,
        /// Stored `MaRatio_LEP` column.
        "MaRatio_LEP" => pub m_a_ratio_lep: Vec<f64>,
        /// Stored `MbRatio_LEP` column.
        "MbRatio_LEP" => pub m_b_ratio_lep: Vec<f64>,
        /// Stored `MQV_LEP` column.
        "MQV_LEP" => pub m_qv_lep: Vec<f64>,
        /// Stored `gammaV_LEP` column.
        "gammaV_LEP" => pub gamma_v_lep: Vec<f64>,
        /// Stored `Mperp0_LEP` column.
        "Mperp0_LEP" => pub m_perp0_lep: Vec<f64>,
        /// Stored `gammaT0_LEP` column.
        "gammaT0_LEP" => pub gamma_t0_lep: Vec<f64>,

        // ---- t = 1 counts & jagged index lists ----
        /// Stored `Nlep_a_LEP` count column.
        "Nlep_a_LEP" => pub n_lep_a_lep: Vec<i32>,
        /// Stored `Nlep_b_LEP` count column.
        "Nlep_b_LEP" => pub n_lep_b_lep: Vec<i32>,
        /// Stored `index_lep_a_LEP` jagged column.
        "index_lep_a_LEP" => pub index_lep_a_lep: Jagged<i32>,
        /// Stored `index_lep_b_LEP` jagged column.
        "index_lep_b_LEP" => pub index_lep_b_lep: Jagged<i32>,
    }
}

impl NtupleRjrReference {
    /// Number of entries in this reference slice.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries
    }

    /// Returns `true` if this reference slice contains zero entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }
}

/// Object-level kinematic and multiplicity selection applied when reading
/// CMS NanoAOD `Events` trees via [`read_nanoaod_range_with_selection`],
/// [`read_nanoaod_file_with_selection`], or
/// [`read_nanoaod_file_range_with_selection`].
///
/// Unfiltered NanoAOD events can contain more than [`MAX_JETS`] jets (or
/// soft/forward jets outside detector acceptance), which exceed the exhaustive
/// combinatoric solver limit. [`Default::default()`] caps jets at
/// `Some(MAX_JETS)` and leptons at `Some(MAX_LEPTONS)` (keeping the highest-$p_T$
/// objects per event) with no kinematic $p_T$/$|\eta|$ thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NanoAodSelection {
    /// Minimum jet transverse momentum in GeV (`pt >= min_jet_pt`). `None` disables the cut.
    pub min_jet_pt: Option<f64>,
    /// Maximum jet pseudorapidity magnitude (`eta.abs() <= max_jet_abs_eta`). `None` disables the cut.
    pub max_jet_abs_eta: Option<f64>,
    /// Maximum number of jets retained per event (keeping highest-$p_T$ jets first).
    /// Defaults to `Some(MAX_JETS)`.
    pub max_jets: Option<usize>,
    /// Minimum lepton transverse momentum in GeV (`pt >= min_lep_pt`). `None` disables the cut.
    pub min_lep_pt: Option<f64>,
    /// Maximum lepton pseudorapidity magnitude (`eta.abs() <= max_lep_abs_eta`). `None` disables the cut.
    pub max_lep_abs_eta: Option<f64>,
    /// Maximum number of merged leptons retained per event (keeping highest-$p_T$ leptons first).
    /// Defaults to `Some(MAX_LEPTONS)`.
    pub max_leptons: Option<usize>,
}

impl Default for NanoAodSelection {
    fn default() -> Self {
        Self {
            min_jet_pt: None,
            max_jet_abs_eta: None,
            max_jets: Some(MAX_JETS),
            min_lep_pt: None,
            max_lep_abs_eta: None,
            max_leptons: Some(MAX_LEPTONS),
        }
    }
}

impl NanoAodSelection {
    /// Returns an unfiltered selection with no kinematic cuts and no multiplicity caps.
    #[must_use]
    pub const fn unfiltered() -> Self {
        Self {
            min_jet_pt: None,
            max_jet_abs_eta: None,
            max_jets: None,
            min_lep_pt: None,
            max_lep_abs_eta: None,
            max_leptons: None,
        }
    }
    fn select_jets(self, jets: OwnedParticles<f64>) -> OwnedParticles<f64> {
        let jets = apply_cuts(jets, self.min_jet_pt, self.max_jet_abs_eta);
        match self.max_jets {
            Some(max_jets) => jets
                .as_view()
                .sort_by_pt_desc()
                .as_view()
                .slice_prefix(max_jets),
            None => jets,
        }
    }

    /// Merges electrons and muons in descending $p_T$ order.
    fn select_leptons(
        self,
        electrons: &OwnedParticles<f64>,
        muons: &OwnedParticles<f64>,
    ) -> Result<OwnedParticles<f64>, RjrError> {
        let leptons = electrons
            .as_view()
            .concat(muons.as_view())
            .map_err(|err| RjrError::shape_mismatch(format!("cannot merge leptons: {err}")))?;
        let leptons = apply_cuts(leptons, self.min_lep_pt, self.max_lep_abs_eta)
            .as_view()
            .sort_by_pt_desc();
        Ok(match self.max_leptons {
            Some(max_leptons) => leptons.as_view().slice_prefix(max_leptons),
            None => leptons,
        })
    }
}

fn apply_cuts(
    particles: OwnedParticles<f64>,
    min_pt: Option<f64>,
    max_abs_eta: Option<f64>,
) -> OwnedParticles<f64> {
    if min_pt.is_none() && max_abs_eta.is_none() {
        return particles;
    }
    let passes = |(pt, eta): (&f64, &f64)| {
        min_pt.is_none_or(|min| *pt >= min) && max_abs_eta.is_none_or(|max| eta.abs() <= max)
    };
    let mask: Vec<bool> = particles
        .pt
        .iter()
        .zip(&particles.eta)
        .map(passes)
        .collect();
    particles.as_view().filter(&mask)
}

/// A batch of reconstructed events read from a ROOT TTree (analysis ntuple or
/// CMS NanoAOD), ready for columnar RJR solving and benchmarking.
#[derive(Debug, Clone, PartialEq)]
pub struct NtupleEventBatch {
    /// Run number (`runnum` in analysis ntuple layout, `run` in NanoAOD).
    pub runnum: Vec<i32>,
    /// Luminosity block (`luminum` in analysis ntuple layout, `luminosityBlock` in NanoAOD).
    pub luminum: Vec<i32>,
    /// Event number (`eventnum` in analysis ntuple layout, `event` in NanoAOD).
    pub eventnum: Vec<i64>,
    /// Selected jets (`PT_jet`/`Eta_jet`/`Phi_jet`/`M_jet` or `Jet_pt`/`eta`/`phi`/`mass`).
    pub jets: OwnedParticles<f64>,
    /// Medium-working-point b-tag flags (`BtagID_jet >= 3` when present, else all `false`).
    pub jet_is_btag: Jagged<bool>,
    /// Selected leptons (`PT_lep`/`Eta_lep`/`Phi_lep`/`M_lep`, or merged `Electron` + `Muon` in NanoAOD).
    pub leptons: OwnedParticles<f64>,
    /// Missing transverse momentum magnitude (`MET`, `PuppiMET_pt`, or `MET_pt`).
    pub met_pt: Vec<f64>,
    /// Missing transverse momentum azimuth (`MET_phi` or `PuppiMET_phi`).
    pub met_phi: Vec<f64>,
    /// Optional stored reference RJR branches present in the same tree.
    pub reference: Option<NtupleRjrReference>,
    /// Non-fatal decoding error encountered while reading optional reference RJR
    /// branches, if any. When `Some`, [`Self::reference`] is `None` while all
    /// required kinematic columns remain intact.
    pub reference_error: Option<RjrError>,
}

impl NtupleEventBatch {
    /// Number of events in this batch.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.runnum.len()
    }

    /// Returns `true` if this batch contains zero events.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runnum.is_empty()
    }

    /// Validates and borrows [`Self::jets`] as a zero-copy [`Particles`] view.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if offsets or kinematic columns are inconsistent.
    pub fn try_jets_view(&self) -> Result<Particles<'_, f64>, RjrError> {
        particles_view("jets", &self.jets)
    }

    /// Validates and borrows [`Self::leptons`] as a zero-copy [`Particles`] view.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if offsets or kinematic columns are inconsistent.
    pub fn try_leptons_view(&self) -> Result<Particles<'_, f64>, RjrError> {
        particles_view("leptons", &self.leptons)
    }

    /// Validates and borrows [`Self::jet_is_btag`] as a zero-copy [`JaggedSlice`].
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if offsets or values are inconsistent.
    pub fn try_jet_is_btag_slice(&self) -> Result<JaggedSlice<'_, bool>, RjrError> {
        JaggedSlice::try_new(&self.jet_is_btag.offsets, &self.jet_is_btag.values).map_err(|err| {
            RjrError::shape_mismatch(format!("invalid `jet_is_btag` jagged layout: {err}"))
        })
    }

    fn jets_leps_batch(&self) -> Result<Batch<'_, f64>, RjrError> {
        let jets = self.try_jets_view()?;
        let jet_is_btag = self.try_jet_is_btag_slice()?;
        let leptons = self.try_leptons_view()?;
        let met = Met::Polar(&self.met_pt, &self.met_phi);
        Ok(Batch::new(jets, leptons, met).btags(Some(jet_is_btag)))
    }

    fn leps_batch(&self) -> Result<Batch<'_, f64>, RjrError> {
        let jets = self.try_jets_view()?;
        let leptons = self.try_leptons_view()?;
        let met = Met::Polar(&self.met_pt, &self.met_phi);
        Ok(Batch::new(jets, leptons, met))
    }

    /// Runs the `JetsLeps_ISR` columnar solver over this batch.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths/offsets, or [`RjrError::InvalidInput`] (annotated with the lowest
    /// failing event index) if any event fails validation.
    pub fn solve_jets_leps_isr(&self) -> Result<JetsLepsIsrColumns, RjrError> {
        self.jets_leps_batch()?.solve::<JetsLepsIsrSolver>()
    }

    /// Runs the `JetsLeps_ISR` columnar solver over this batch in lenient mode,
    /// marking per-event failures (such as `> MAX_JETS` or non-finite inputs)
    /// invalid instead of aborting.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths or offsets.
    pub fn solve_jets_leps_isr_lenient(&self) -> Result<JetsLepsIsrColumns, RjrError> {
        self.jets_leps_batch()?
            .policy(BatchErrorPolicy::MarkInvalid)
            .solve::<JetsLepsIsrSolver>()
    }

    /// Runs the `JetsLeps_ISR` columnar solver in parallel using Rayon.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths/offsets, or [`RjrError::InvalidInput`] (annotated with the lowest
    /// failing event index) if any event fails validation.
    #[cfg(feature = "rayon")]
    pub fn solve_jets_leps_isr_par(&self) -> Result<JetsLepsIsrColumns, RjrError> {
        self.jets_leps_batch()?.solve_par::<JetsLepsIsrSolver>()
    }

    /// Runs the `JetsLeps_ISR` columnar solver in parallel using Rayon in
    /// lenient mode, marking per-event failures invalid instead of aborting.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths or offsets.
    #[cfg(feature = "rayon")]
    pub fn solve_jets_leps_isr_par_lenient(&self) -> Result<JetsLepsIsrColumns, RjrError> {
        self.jets_leps_batch()?
            .policy(BatchErrorPolicy::MarkInvalid)
            .solve_par::<JetsLepsIsrSolver>()
    }

    /// Runs the leptonic `Leps_ISR` columnar solver over this batch.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths/offsets, or [`RjrError::InvalidInput`] (annotated with the lowest
    /// failing event index) if any event fails validation.
    pub fn solve_leps_isr(&self) -> Result<LepsIsrColumns, RjrError> {
        self.leps_batch()?.solve::<LepsIsrSolver>()
    }

    /// Runs the leptonic `Leps_ISR` columnar solver over this batch in lenient
    /// mode, marking per-event failures invalid instead of aborting.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths or offsets.
    pub fn solve_leps_isr_lenient(&self) -> Result<LepsIsrColumns, RjrError> {
        self.leps_batch()?
            .policy(BatchErrorPolicy::MarkInvalid)
            .solve::<LepsIsrSolver>()
    }

    /// Runs the leptonic `Leps_ISR` columnar solver in parallel using Rayon.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths/offsets, or [`RjrError::InvalidInput`] (annotated with the lowest
    /// failing event index) if any event fails validation.
    #[cfg(feature = "rayon")]
    pub fn solve_leps_isr_par(&self) -> Result<LepsIsrColumns, RjrError> {
        self.leps_batch()?.solve_par::<LepsIsrSolver>()
    }

    /// Runs the leptonic `Leps_ISR` columnar solver in parallel using Rayon in
    /// lenient mode, marking per-event failures invalid instead of aborting.
    ///
    /// # Errors
    /// Returns [`RjrError::ShapeMismatch`] if batch fields have inconsistent
    /// lengths or offsets.
    #[cfg(feature = "rayon")]
    pub fn solve_leps_isr_par_lenient(&self) -> Result<LepsIsrColumns, RjrError> {
        self.leps_batch()?
            .policy(BatchErrorPolicy::MarkInvalid)
            .solve_par::<LepsIsrSolver>()
    }
}

fn particles_view<'a>(
    name: &str,
    particles: &'a OwnedParticles<f64>,
) -> Result<Particles<'a, f64>, RjrError> {
    Particles::try_new(
        &particles.offsets,
        &particles.pt,
        &particles.eta,
        &particles.phi,
        particles.mass.as_deref(),
    )
    .map_err(|err| RjrError::shape_mismatch(format!("invalid `{name}` particle layout: {err}")))
}

fn io_err(msg: impl Into<String>) -> RjrError {
    RjrError::Io {
        message: msg.into(),
    }
}

fn root_err(context: &str, err: hep_root::Error) -> RjrError {
    io_err(format!("{context}: {err}"))
}

// ---------------------------------------------------------------------------
// Decoding of hep-root `Values` (zero unsafe)
// ---------------------------------------------------------------------------

/// A column type that can be decoded from the raw values of one branch.
trait BranchColumn: Sized {
    fn decode(branch_name: &str, values: &Values) -> Result<Self, RjrError>;
}

/// An element type together with the ROOT leaf types it can be decoded from.
trait BranchElement: Sized {
    fn decode_elements(branch_name: &str, values: &Values) -> Result<Vec<Self>, RjrError>;
}

impl<T: BranchElement> BranchColumn for Vec<T> {
    fn decode(branch_name: &str, values: &Values) -> Result<Self, RjrError> {
        if values.counts.is_some() {
            return Err(io_err(format!(
                "branch '{branch_name}': expected flat scalar column, got jagged array"
            )));
        }
        element_count(branch_name, values)?;
        T::decode_elements(branch_name, values)
    }
}

impl<T: BranchElement> BranchColumn for Jagged<T> {
    fn decode(branch_name: &str, values: &Values) -> Result<Self, RjrError> {
        Ok(Self {
            offsets: decode_offsets(branch_name, values)?,
            values: T::decode_elements(branch_name, values)?,
        })
    }
}

impl BranchElement for f64 {
    fn decode_elements(branch_name: &str, values: &Values) -> Result<Vec<Self>, RjrError> {
        let bytes = &values.bytes;
        match values.kind {
            Kind::F64 => Ok(little_endian(bytes, f64::from_le_bytes).collect()),
            Kind::F32 => Ok(little_endian(bytes, f32::from_le_bytes)
                .map(f64::from)
                .collect()),
            other => Err(io_err(format!(
                "branch '{branch_name}': expected floating-point column (double/float), got {}",
                other.name()
            ))),
        }
    }
}

impl BranchElement for i32 {
    fn decode_elements(branch_name: &str, values: &Values) -> Result<Vec<Self>, RjrError> {
        decode_i32_values(branch_name, values)
    }
}

impl BranchElement for i64 {
    fn decode_elements(branch_name: &str, values: &Values) -> Result<Vec<Self>, RjrError> {
        let bytes = &values.bytes;
        match values.kind {
            Kind::I64 => Ok(little_endian(bytes, i64::from_le_bytes).collect()),
            Kind::U64 => little_endian(bytes, u64::from_le_bytes)
                .map(|value| {
                    i64::try_from(value).map_err(|_| {
                        io_err(format!(
                            "branch '{branch_name}': uint64 value {value} overflows i64"
                        ))
                    })
                })
                .collect(),
            Kind::I32 => Ok(little_endian(bytes, i32::from_le_bytes)
                .map(i64::from)
                .collect()),
            Kind::U32 => Ok(little_endian(bytes, u32::from_le_bytes)
                .map(i64::from)
                .collect()),
            other => Err(io_err(format!(
                "branch '{branch_name}': expected 64-bit integer column, got {}",
                other.name()
            ))),
        }
    }
}

impl BranchElement for bool {
    fn decode_elements(branch_name: &str, values: &Values) -> Result<Vec<Self>, RjrError> {
        match values.kind {
            Kind::Bool | Kind::U8 | Kind::I8 => {
                Ok(values.bytes.iter().map(|&byte| byte != 0).collect())
            }
            other => Err(io_err(format!(
                "branch '{branch_name}': expected boolean column, got {}",
                other.name()
            ))),
        }
    }
}

fn decode_i32_values(branch_name: &str, values: &Values) -> Result<Vec<i32>, RjrError> {
    let bytes = &values.bytes;
    match values.kind {
        Kind::I32 => Ok(little_endian(bytes, i32::from_le_bytes).collect()),
        Kind::U32 => little_endian(bytes, u32::from_le_bytes)
            .map(|value| {
                i32::try_from(value).map_err(|_| {
                    io_err(format!(
                        "branch '{branch_name}': uint32 value {value} overflows i32"
                    ))
                })
            })
            .collect(),
        Kind::I16 => Ok(little_endian(bytes, i16::from_le_bytes)
            .map(i32::from)
            .collect()),
        Kind::U16 => Ok(little_endian(bytes, u16::from_le_bytes)
            .map(i32::from)
            .collect()),
        Kind::I8 => Ok(little_endian(bytes, i8::from_le_bytes)
            .map(i32::from)
            .collect()),
        Kind::U8 => Ok(bytes.iter().map(|&byte| i32::from(byte)).collect()),
        Kind::Bool => Ok(bytes.iter().map(|&byte| i32::from(byte != 0)).collect()),
        other => Err(io_err(format!(
            "branch '{branch_name}': expected integer or boolean column (int32/uint32/int16/uint16/int8/uint8/bool), got {}",
            other.name()
        ))),
    }
}

fn little_endian<'a, const WIDTH: usize, T>(
    bytes: &'a [u8],
    from_le_bytes: impl Fn([u8; WIDTH]) -> T + 'a,
) -> impl Iterator<Item = T> + 'a {
    let (elements, _) = bytes.as_chunks::<WIDTH>();
    elements.iter().map(move |&element| from_le_bytes(element))
}

fn element_count(branch_name: &str, values: &Values) -> Result<usize, RjrError> {
    let width = values.kind.size();
    if !values.bytes.len().is_multiple_of(width) {
        return Err(io_err(format!(
            "branch '{branch_name}': byte length {} is not a multiple of {width}",
            values.bytes.len()
        )));
    }
    Ok(values.bytes.len() / width)
}

fn decode_offsets(branch_name: &str, values: &Values) -> Result<Vec<usize>, RjrError> {
    let Some(counts) = values.counts.as_deref() else {
        return Err(io_err(format!(
            "branch '{branch_name}': expected jagged vector column, got flat scalar"
        )));
    };
    let actual_elements = element_count(branch_name, values)?;
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0);
    let mut total = 0usize;
    for &count in counts {
        total = total.checked_add(count).ok_or_else(|| {
            io_err(format!(
                "branch '{branch_name}': jagged element count overflowed usize"
            ))
        })?;
        offsets.push(total);
    }
    if total != actual_elements {
        return Err(io_err(format!(
            "branch '{branch_name}': counts sum to {total} elements, but buffer holds {actual_elements}"
        )));
    }
    Ok(offsets)
}

fn decode_particles(
    tree_name: &str,
    names: [&str; 4],
    [pt, eta, phi, mass]: [&Values; 4],
) -> Result<OwnedParticles<f64>, RjrError> {
    let [pt_name, eta_name, phi_name, mass_name] = names;
    let pt = Jagged::<f64>::decode(pt_name, pt)?;
    let eta = Jagged::<f64>::decode(eta_name, eta)?;
    let phi = Jagged::<f64>::decode(phi_name, phi)?;
    let mass = Jagged::<f64>::decode(mass_name, mass)?;
    if pt.offsets != eta.offsets || pt.offsets != phi.offsets || pt.offsets != mass.offsets {
        return Err(RjrError::shape_mismatch(format!(
            "tree '{tree_name}': inconsistent jagged offsets among {pt_name}/{eta_name}/{phi_name}/{mass_name}"
        )));
    }
    Ok(OwnedParticles {
        offsets: pt.offsets,
        pt: pt.values,
        eta: eta.values,
        phi: phi.values,
        mass: Some(mass.values),
    })
}

fn no_btags(jets: &OwnedParticles<f64>) -> Jagged<bool> {
    Jagged {
        offsets: jets.offsets.clone(),
        values: vec![false; jets.pt.len()],
    }
}

fn decode_optional_reference(
    result: Result<NtupleRjrReference, RjrError>,
) -> (Option<NtupleRjrReference>, Option<RjrError>) {
    match result {
        Ok(reference) => (reference.has_any().then_some(reference), None),
        Err(err) => (None, Some(err)),
    }
}

// ---------------------------------------------------------------------------
// Tree access
// ---------------------------------------------------------------------------

fn open_local(path: &Path) -> Result<RootFile<LocalFile>, RjrError> {
    let source =
        LocalFile::open(path).map_err(|e| root_err(&format!("opening '{}'", path.display()), e))?;
    RootFile::open(source)
        .map_err(|e| root_err(&format!("parsing ROOT file '{}'", path.display()), e))
}

/// A range of entries of one open tree, from which branches are read by name.
struct TreeSlice<'a, S: ByteSource> {
    file: &'a RootFile<S>,
    tree: Tree,
    first: i64,
    last: i64,
    entries: usize,
}

impl<'a, S: ByteSource> TreeSlice<'a, S> {
    /// Opens entries `first..last`, or all entries if `range` is `None`.
    fn open(
        file: &'a RootFile<S>,
        tree_name: &str,
        range: Option<(u64, u64)>,
    ) -> Result<Self, RjrError> {
        let tree = file
            .tree(tree_name)
            .map_err(|e| root_err(&format!("opening tree '{tree_name}'"), e))?;
        let in_tree = |message: String| io_err(format!("tree '{tree_name}': {message}"));

        let available = u64::try_from(tree.entries)
            .map_err(|_| in_tree(format!("negative entry count {}", tree.entries)))?;
        let (first, last) = range.unwrap_or((0, available));
        if first > last {
            return Err(in_tree(format!(
                "invalid entry range {first}..{last} (first > last)"
            )));
        }
        if last > available {
            return Err(in_tree(format!(
                "requested range {first}..{last} exceeds {available} entries"
            )));
        }
        let entries = usize::try_from(last - first)
            .map_err(|_| in_tree(format!("entry count {} overflows usize", last - first)))?;
        Ok(Self {
            file,
            tree,
            // Both bounds are at most `tree.entries`, which is an `i64`.
            first: first as i64,
            last: last as i64,
            entries,
        })
    }

    fn values(&self, name: &str) -> Result<Option<Values>, RjrError> {
        let Some(branch) = self.tree.branch(name) else {
            return Ok(None);
        };
        self.file
            .read_range(branch, self.first, self.last)
            .map(Some)
            .map_err(|e| root_err(&format!("reading branch '{name}'"), e))
    }

    fn required_values(&self, name: &str) -> Result<Values, RjrError> {
        self.values(name)?.ok_or_else(|| {
            io_err(format!(
                "tree '{}': required branch '{name}' not found",
                self.tree.name
            ))
        })
    }

    fn optional<C: BranchColumn>(&self, name: &str) -> Result<Option<C>, RjrError> {
        match self.values(name)? {
            Some(values) => C::decode(name, &values).map(Some),
            None => Ok(None),
        }
    }

    fn required<C: BranchColumn>(&self, name: &str) -> Result<C, RjrError> {
        C::decode(name, &self.required_values(name)?)
    }

    fn particles(&self, names: [&str; 4]) -> Result<OwnedParticles<f64>, RjrError> {
        let [pt, eta, phi, mass] = self.particle_values(names)?;
        decode_particles(&self.tree.name, names, [&pt, &eta, &phi, &mass])
    }

    fn particle_values(&self, [pt, eta, phi, mass]: [&str; 4]) -> Result<[Values; 4], RjrError> {
        Ok([
            self.required_values(pt)?,
            self.required_values(eta)?,
            self.required_values(phi)?,
            self.required_values(mass)?,
        ])
    }
}

// ---------------------------------------------------------------------------
// Public readers — kinematic analysis ntuple trees
// ---------------------------------------------------------------------------

/// Reads entries `first..last` of a kinematic analysis TTree from an open
/// [`RootFile`].
///
/// Decodes event identifiers (`runnum`, `luminum`, `eventnum`), jet and lepton
/// four-vector columns (`PT_*`, `Eta_*`, `Phi_*`, `M_*`), medium b-tag flags
/// (`BtagID_jet >= 3` when present), `MET`/`MET_phi`, and any stored reference
/// RJR branches present in the tree.
///
/// # Errors
/// Returns [`RjrError::Io`] if the tree or a required kinematic branch is
/// missing, the entry range is out of bounds, or ROOT decoding fails, or
/// [`RjrError::ShapeMismatch`] if companion jagged branch offsets disagree.
pub fn read_ntuple_range<S: ByteSource>(
    file: &RootFile<S>,
    tree_name: &str,
    first: u64,
    last: u64,
) -> Result<NtupleEventBatch, RjrError> {
    read_ntuple(&TreeSlice::open(file, tree_name, Some((first, last)))?)
}

fn read_ntuple<S: ByteSource>(slice: &TreeSlice<'_, S>) -> Result<NtupleEventBatch, RjrError> {
    let runnum = slice.required("runnum")?;
    let luminum = slice.required("luminum")?;
    let eventnum = slice.required("eventnum")?;
    let jets = slice.particles(["PT_jet", "Eta_jet", "Phi_jet", "M_jet"])?;
    let leptons = slice.particles(["PT_lep", "Eta_lep", "Phi_lep", "M_lep"])?;

    let jet_is_btag = match slice.optional::<Jagged<i32>>("BtagID_jet")? {
        Some(btag_id) if btag_id.offsets != jets.offsets => {
            return Err(RjrError::shape_mismatch(format!(
                "tree '{}': BtagID_jet offsets do not match PT_jet offsets",
                slice.tree.name
            )));
        }
        Some(btag_id) => Jagged {
            offsets: btag_id.offsets,
            values: btag_id.values.into_iter().map(|id| id >= 3).collect(),
        },
        None => no_btags(&jets),
    };

    let met_pt = slice.required("MET")?;
    let met_phi = slice.required("MET_phi")?;
    let (reference, reference_error) = decode_optional_reference(NtupleRjrReference::read(slice));

    Ok(NtupleEventBatch {
        runnum,
        luminum,
        eventnum,
        jets,
        jet_is_btag,
        leptons,
        met_pt,
        met_phi,
        reference,
        reference_error,
    })
}

/// Reads all entries of a kinematic analysis TTree from a local `.root` file.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_ntuple_file(
    path: impl AsRef<Path>,
    tree_name: &str,
) -> Result<NtupleEventBatch, RjrError> {
    let file = open_local(path.as_ref())?;
    read_ntuple(&TreeSlice::open(&file, tree_name, None)?)
}

/// Reads entries `first..last` of a kinematic analysis TTree from a local `.root` file.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_ntuple_file_range(
    path: impl AsRef<Path>,
    tree_name: &str,
    first: u64,
    last: u64,
) -> Result<NtupleEventBatch, RjrError> {
    read_ntuple_range(&open_local(path.as_ref())?, tree_name, first, last)
}

/// Reads only the stored RJR reference branches for entries `first..last` from
/// an open [`RootFile`].
///
/// Every absent branch is returned cleanly as `None`.
///
/// # Errors
/// Returns [`RjrError::Io`] if the tree is missing, the entry range is out of
/// bounds, or a present reference branch fails to decode.
pub fn read_ntuple_reference_range<S: ByteSource>(
    file: &RootFile<S>,
    tree_name: &str,
    first: u64,
    last: u64,
) -> Result<NtupleRjrReference, RjrError> {
    NtupleRjrReference::read(&TreeSlice::open(file, tree_name, Some((first, last)))?)
}

/// Reads all stored RJR reference branches of `tree_name` from a local `.root` file.
///
/// # Errors
/// Returns [`RjrError::Io`] if opening or decoding fails.
pub fn read_ntuple_reference_file(
    path: impl AsRef<Path>,
    tree_name: &str,
) -> Result<NtupleRjrReference, RjrError> {
    let file = open_local(path.as_ref())?;
    NtupleRjrReference::read(&TreeSlice::open(&file, tree_name, None)?)
}

// ---------------------------------------------------------------------------
// Public readers — standard CMS NanoAOD Events trees
// ---------------------------------------------------------------------------

/// Reads entries `first..last` of a standard CMS NanoAOD `Events` TTree from
/// an open [`RootFile`] with no object-level filtering.
///
/// Reads `run`, `luminosityBlock`, `event`, `Jet_{pt,eta,phi,mass}`,
/// `Electron_{pt,eta,phi,mass}`, `Muon_{pt,eta,phi,mass}`, and
/// `PuppiMET_{pt,phi}` (falling back to `MET_{pt,phi}` if `PuppiMET_*` is not
/// present). Electrons and muons are merged per event and sorted in descending
/// $p_T$ order. `jet_is_btag` is initialized to all `false` (callers may apply
/// era-specific b-tagger working points separately).
///
/// **Multiplicity note:** Unfiltered NanoAOD events can contain more than
/// [`MAX_JETS`] jets (or exceed the solver's trial cap), causing fail-fast
/// solvers to return [`RjrError::InvalidInput`]. Either read with
/// [`read_nanoaod_range_with_selection`] (for example using
/// [`NanoAodSelection::default()`], which caps jets at `MAX_JETS` keeping the
/// highest-$p_T$ objects), or solve the batch with
/// [`NtupleEventBatch::solve_jets_leps_isr_lenient`] /
/// `solve_jets_leps_isr_par_lenient` to mark oversized rows invalid without
/// aborting the file.
///
/// # Errors
/// Returns [`RjrError::Io`] if a required NanoAOD branch is missing, the range
/// is invalid, or decoding fails, or [`RjrError::ShapeMismatch`] if companion
/// jagged offsets disagree.
pub fn read_nanoaod_range<S: ByteSource>(
    file: &RootFile<S>,
    tree_name: &str,
    first: u64,
    last: u64,
) -> Result<NtupleEventBatch, RjrError> {
    read_nanoaod_range_with_selection(file, tree_name, first, last, NanoAodSelection::unfiltered())
}

/// Reads entries `first..last` of a standard CMS NanoAOD `Events` TTree from
/// an open [`RootFile`], applying the object-level kinematic cuts and
/// multiplicity caps configured in `selection`.
///
/// # Errors
/// Returns [`RjrError::Io`] if a required NanoAOD branch is missing, the range
/// is invalid, or decoding fails, or [`RjrError::ShapeMismatch`] if companion
/// jagged offsets disagree.
pub fn read_nanoaod_range_with_selection<S: ByteSource>(
    file: &RootFile<S>,
    tree_name: &str,
    first: u64,
    last: u64,
    selection: NanoAodSelection,
) -> Result<NtupleEventBatch, RjrError> {
    let slice = TreeSlice::open(file, tree_name, Some((first, last)))?;
    read_nanoaod(&slice, selection)
}

const NANOAOD_JET: [&str; 4] = ["Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass"];
const NANOAOD_ELECTRON: [&str; 4] = [
    "Electron_pt",
    "Electron_eta",
    "Electron_phi",
    "Electron_mass",
];
const NANOAOD_MUON: [&str; 4] = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass"];

fn read_nanoaod<S: ByteSource>(
    slice: &TreeSlice<'_, S>,
    selection: NanoAodSelection,
) -> Result<NtupleEventBatch, RjrError> {
    let has_puppi_met =
        slice.tree.branch("PuppiMET_pt").is_some() && slice.tree.branch("PuppiMET_phi").is_some();
    let (met_pt_name, met_phi_name) = if has_puppi_met {
        ("PuppiMET_pt", "PuppiMET_phi")
    } else {
        ("MET_pt", "MET_phi")
    };

    let run = slice.required_values("run")?;
    let lumi = slice.required_values("luminosityBlock")?;
    let event = slice.required_values("event")?;
    let jets = slice.particle_values(NANOAOD_JET)?;
    let electrons = slice.particle_values(NANOAOD_ELECTRON)?;
    let muons = slice.particle_values(NANOAOD_MUON)?;
    let met_pt = slice.required_values(met_pt_name)?;
    let met_phi = slice.required_values(met_phi_name)?;

    assemble_nanoaod_batch(
        &slice.tree.name,
        &run,
        &lumi,
        &event,
        jets.each_ref(),
        electrons.each_ref(),
        muons.each_ref(),
        &met_pt,
        &met_phi,
        selection,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_nanoaod_batch(
    tree_name: &str,
    run: &Values,
    lumi: &Values,
    event: &Values,
    jets: [&Values; 4],
    electrons: [&Values; 4],
    muons: [&Values; 4],
    met_pt: &Values,
    met_phi: &Values,
    selection: NanoAodSelection,
) -> Result<NtupleEventBatch, RjrError> {
    let runnum = Vec::decode("run", run)?;
    let luminum = Vec::decode("luminosityBlock", lumi)?;
    let eventnum = Vec::decode("event", event)?;
    let met_pt = Vec::decode("MET_pt", met_pt)?;
    let met_phi = Vec::decode("MET_phi", met_phi)?;

    let jets = selection.select_jets(decode_particles(tree_name, NANOAOD_JET, jets)?);
    let electrons = decode_particles(tree_name, NANOAOD_ELECTRON, electrons)?;
    let muons = decode_particles(tree_name, NANOAOD_MUON, muons)?;
    let leptons = selection.select_leptons(&electrons, &muons)?;

    Ok(NtupleEventBatch {
        runnum,
        luminum,
        eventnum,
        jet_is_btag: no_btags(&jets),
        jets,
        leptons,
        met_pt,
        met_phi,
        reference: None,
        reference_error: None,
    })
}

/// Reads all entries of the `"Events"` TTree from a local CMS NanoAOD `.root`
/// file without object-level filtering.
///
/// Unfiltered NanoAOD events with more than [`MAX_JETS`] jets can either be
/// filtered upfront using [`read_nanoaod_file_with_selection`] (with
/// [`NanoAodSelection`]) or solved with
/// [`NtupleEventBatch::solve_jets_leps_isr_lenient`] /
/// `solve_jets_leps_isr_par_lenient`, which marks oversized rows invalid
/// without aborting the file.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_nanoaod_file(path: impl AsRef<Path>) -> Result<NtupleEventBatch, RjrError> {
    read_nanoaod_file_with_selection(path, NanoAodSelection::unfiltered())
}

/// Reads all entries of the `"Events"` TTree from a local CMS NanoAOD `.root`
/// file, applying the object-level cuts and multiplicity caps in `selection`.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_nanoaod_file_with_selection(
    path: impl AsRef<Path>,
    selection: NanoAodSelection,
) -> Result<NtupleEventBatch, RjrError> {
    let file = open_local(path.as_ref())?;
    read_nanoaod(&TreeSlice::open(&file, "Events", None)?, selection)
}

/// Reads entries `first..last` of the `"Events"` TTree from a local CMS NanoAOD
/// `.root` file without object-level filtering.
///
/// See [`read_nanoaod_file`] for handling events with `> MAX_JETS` jets via
/// [`read_nanoaod_file_range_with_selection`] or lenient solvers.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_nanoaod_file_range(
    path: impl AsRef<Path>,
    first: u64,
    last: u64,
) -> Result<NtupleEventBatch, RjrError> {
    read_nanoaod_file_range_with_selection(path, first, last, NanoAodSelection::unfiltered())
}

/// Reads entries `first..last` of the `"Events"` TTree from a local CMS NanoAOD
/// `.root` file, applying the object-level cuts and multiplicity caps in
/// `selection`.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_nanoaod_file_range_with_selection(
    path: impl AsRef<Path>,
    first: u64,
    last: u64,
    selection: NanoAodSelection,
) -> Result<NtupleEventBatch, RjrError> {
    let file = open_local(path.as_ref())?;
    read_nanoaod_range_with_selection(&file, "Events", first, last, selection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hep_root::source::MemorySource;
    use hep_root::write::{Column, Directory, Options, Tree as WriteTree};

    fn le_f32(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn le_u32(xs: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn le_u64(xs: &[u64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 8);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn reads_synthetic_reference_tree_in_memory() {
        let mut dir = Directory::new();
        let tree = WriteTree::new(
            "Events",
            vec![
                ("PTISR".into(), Column::F64(vec![250.5, 310.25])),
                ("RISR".into(), Column::F64(vec![0.81, 0.92])),
                ("Mperp".into(), Column::F64(vec![18.5, 22.0])),
                ("gammaT".into(), Column::F64(vec![0.77, 0.85])),
                ("PTCM".into(), Column::F64(vec![42.0, 15.25])),
                ("PzCM".into(), Column::F64(vec![-110.5, 88.0])),
                ("lephad_E_ratio".into(), Column::F64(vec![0.4, 1.0])),
                ("leadSjet_Pt45".into(), Column::Bool(vec![false, true])),
                ("Njet_ISR".into(), Column::I32(vec![1, 2])),
                ("Njet_S".into(), Column::I32(vec![1, 0])),
            ],
        );
        dir.add_tree(tree).unwrap();
        let bytes = dir.to_bytes("synthetic.root", &Options::default()).unwrap();

        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        let refs = read_ntuple_reference_range(&rf, "Events", 0, 2).unwrap();
        assert_eq!(refs.len(), 2);
        assert!(!refs.is_empty());
        assert!(refs.has_any());
        assert_eq!(refs.pt_isr.as_deref(), Some(&[250.5, 310.25][..]));
        assert_eq!(refs.r_isr.as_deref(), Some(&[0.81, 0.92][..]));
        assert_eq!(refs.pt_cm.as_deref(), Some(&[42.0, 15.25][..]));
        assert_eq!(refs.pz_cm.as_deref(), Some(&[-110.5, 88.0][..]));
        assert_eq!(refs.lephad_e_ratio.as_deref(), Some(&[0.4, 1.0][..]));
        assert_eq!(refs.lead_sjet_pt45.as_deref(), Some(&[false, true][..]));
        assert_eq!(refs.n_jet_isr.as_deref(), Some(&[1, 2][..]));
        assert_eq!(refs.n_jet_s.as_deref(), Some(&[1, 0][..]));
        // Absent branches cleanly return None.
        assert!(refs.index_jet_isr.is_none());
        assert!(refs.pt_isr_lep.is_none());

        // Single-entry sub-range decoding.
        let sub = read_ntuple_reference_range(&rf, "Events", 1, 2).unwrap();
        assert_eq!(sub.len(), 1);
        assert_eq!(sub.pt_isr.as_deref(), Some(&[310.25][..]));

        // Missing kinematic branches produce a clear I/O error.
        let err = read_ntuple_range(&rf, "Events", 0, 2).unwrap_err();
        assert!(matches!(err, RjrError::Io { .. }));
        let err = read_nanoaod_range(&rf, "Events", 0, 2).unwrap_err();
        assert!(matches!(err, RjrError::Io { .. }));

        // Empty range 0..0 succeeds cleanly.
        let empty_ref = read_ntuple_reference_range(&rf, "Events", 0, 0).unwrap();
        assert_eq!(empty_ref.len(), 0);
        assert!(empty_ref.is_empty());

        // Out-of-bounds and reversed ranges fail cleanly.
        let err = read_ntuple_reference_range(&rf, "Events", 2, 1).unwrap_err();
        assert!(matches!(err, RjrError::Io { .. }));
        let err = read_ntuple_reference_range(&rf, "Events", 0, 3).unwrap_err();
        assert!(matches!(err, RjrError::Io { .. }));
    }

    #[test]
    fn assembles_and_solves_synthetic_cms_nanoaod_batch() {
        // Synthetic 3-event CMS NanoAOD batch:
        //   ev 0: 3 jets, 1 electron (pT 18) + 2 muons (pT 35, 12) -> merged leptons sorted [35, 18, 12]
        //   ev 1: 0 jets, 2 electrons (pT 40, 22) + 0 muons        -> t=0 skipped, t=1 valid
        //   ev 2: 2 jets, 0 electrons + 1 muon (pT 28)             -> t=0 valid, t=1 skipped
        let run = Values {
            kind: Kind::U32,
            bytes: le_u32(&[355_001, 355_001, 355_002]),
            counts: None,
        };
        let lumi = Values {
            kind: Kind::U32,
            bytes: le_u32(&[10, 10, 42]),
            counts: None,
        };
        let event = Values {
            kind: Kind::U64,
            bytes: le_u64(&[100_001, 100_002, 9_000_000_003]),
            counts: None,
        };

        let jet_counts = Some(vec![3, 0, 2]);
        let j_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[240.0, 58.0, 31.0, 195.0, 44.0]),
            counts: jet_counts.clone(),
        };
        let j_eta = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.35, -0.75, 1.15, -0.25, 0.85]),
            counts: jet_counts.clone(),
        };
        let j_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.12, 2.85, -2.45, 0.18, -2.65]),
            counts: jet_counts.clone(),
        };
        let j_m = Values {
            kind: Kind::F32,
            bytes: le_f32(&[14.0, 6.5, 4.2, 11.0, 5.5]),
            counts: jet_counts,
        };

        let ele_counts = Some(vec![1, 2, 0]);
        let e_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[18.0, 40.0, 22.0]),
            counts: ele_counts.clone(),
        };
        let e_eta = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.6, 0.1, -0.4]),
            counts: ele_counts.clone(),
        };
        let e_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-2.2, 1.1, -1.6]),
            counts: ele_counts.clone(),
        };
        let e_m = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.000511, 0.000511, 0.000511]),
            counts: ele_counts,
        };

        let mu_counts = Some(vec![2, 0, 1]);
        let m_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[35.0, 12.0, 28.0]),
            counts: mu_counts.clone(),
        };
        let m_eta = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-0.25, 0.9, 0.55]),
            counts: mu_counts.clone(),
        };
        let m_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-2.95, 2.6, -2.75]),
            counts: mu_counts.clone(),
        };
        let m_m = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.10566, 0.10566, 0.10566]),
            counts: mu_counts,
        };

        let met_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[265.0, 155.0, 215.0]),
            counts: None,
        };
        let met_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-3.02, 0.35, -2.92]),
            counts: None,
        };

        let batch = assemble_nanoaod_batch(
            "Events",
            &run,
            &lumi,
            &event,
            [&j_pt, &j_eta, &j_phi, &j_m],
            [&e_pt, &e_eta, &e_phi, &e_m],
            [&m_pt, &m_eta, &m_phi, &m_m],
            &met_pt,
            &met_phi,
            NanoAodSelection::unfiltered(),
        )
        .unwrap();

        assert_eq!(batch.len(), 3);
        assert_eq!(batch.runnum, vec![355_001, 355_001, 355_002]);
        assert_eq!(batch.luminum, vec![10, 10, 42]);
        assert_eq!(batch.eventnum, vec![100_001, 100_002, 9_000_000_003]);
        assert!(batch.reference.is_none());
        assert!(batch.reference_error.is_none());

        // Event 0 leptons must be merged and sorted descending by pT: [35.0, 18.0, 12.0].
        assert_eq!(batch.leptons.as_view().pt().event(0), &[35.0, 18.0, 12.0]);
        assert_eq!(batch.leptons.as_view().pt().event(1), &[40.0, 22.0]);
        assert_eq!(batch.leptons.as_view().pt().event(2), &[28.0]);

        let t0 = batch.solve_jets_leps_isr().unwrap();
        assert_eq!(t0.valid, vec![true, false, true]);
        assert!(t0.pt_isr[0].is_finite() && t0.pt_isr[0] > 0.0);
        assert!(t0.r_isr[0].is_finite());
        assert!(t0.pt_isr[1].is_nan());
        assert!(t0.pt_isr[2].is_finite() && t0.pt_isr[2] > 0.0);

        // Event 1 has 0 jets, so t=1 marks it invalid alongside ev 2 (1 lepton).
        let t1 = batch.solve_leps_isr().unwrap();
        assert_eq!(t1.valid, vec![true, false, false]);
        assert!(t1.pt_isr[0].is_finite() && t1.pt_isr[0] > 0.0);
        assert!(t1.pt_isr[1].is_nan());
        assert!(t1.pt_isr[2].is_nan());

        #[cfg(feature = "rayon")]
        {
            let t0_par = batch.solve_jets_leps_isr_par().unwrap();
            assert_eq!(t0_par, t0);
            let t1_par = batch.solve_leps_isr_par().unwrap();
            assert_eq!(t1_par, t1);
        }
    }

    #[test]
    fn nanoaod_rejects_mismatched_jagged_offsets() {
        let ok = Values {
            kind: Kind::F32,
            bytes: le_f32(&[50.0]),
            counts: Some(vec![1]),
        };
        let bad = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.1, 0.2]),
            counts: Some(vec![2]),
        };
        let scalar_u32 = Values {
            kind: Kind::U32,
            bytes: le_u32(&[1]),
            counts: None,
        };
        let scalar_u64 = Values {
            kind: Kind::U64,
            bytes: le_u64(&[1]),
            counts: None,
        };
        let scalar_f32 = Values {
            kind: Kind::F32,
            bytes: le_f32(&[100.0]),
            counts: None,
        };
        let empty = Values {
            kind: Kind::F32,
            bytes: Vec::new(),
            counts: Some(vec![0]),
        };
        let err = assemble_nanoaod_batch(
            "Events",
            &scalar_u32,
            &scalar_u32,
            &scalar_u64,
            [&ok, &bad, &ok, &ok],
            [&empty, &empty, &empty, &empty],
            [&empty, &empty, &empty, &empty],
            &scalar_f32,
            &scalar_f32,
            NanoAodSelection::unfiltered(),
        )
        .unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));
    }

    #[test]
    fn reference_has_any_checks_every_optional_field() {
        let empty = NtupleRjrReference::default();
        assert!(!empty.has_any());

        // Previously unchecked fields across all categories must return true.
        let with_m_s_lep = NtupleRjrReference {
            entries: 1,
            m_s_lep: Some(vec![125.0]),
            ..NtupleRjrReference::default()
        };
        assert!(with_m_s_lep.has_any());

        let with_n_jet_isr = NtupleRjrReference {
            entries: 1,
            n_jet_isr: Some(vec![2]),
            ..NtupleRjrReference::default()
        };
        assert!(with_n_jet_isr.has_any());

        let with_gamma_t0_lep = NtupleRjrReference {
            entries: 1,
            gamma_t0_lep: Some(vec![0.75]),
            ..NtupleRjrReference::default()
        };
        assert!(with_gamma_t0_lep.has_any());

        let with_index_lep_b_lep = NtupleRjrReference {
            entries: 1,
            index_lep_b_lep: Some(Jagged {
                offsets: vec![0, 1],
                values: vec![0],
            }),
            ..NtupleRjrReference::default()
        };
        assert!(with_index_lep_b_lep.has_any());

        // Also verify in-memory ROOT file with ONLY MS_LEP keeps reference = Some(...).
        let mut dir = Directory::new();
        dir.add_tree(WriteTree::new(
            "Events",
            vec![("MS_LEP".into(), Column::F64(vec![110.5, 220.25]))],
        ))
        .unwrap();
        let bytes = dir.to_bytes("slim_ref.root", &Options::default()).unwrap();
        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        let refs = read_ntuple_reference_range(&rf, "Events", 0, 2).unwrap();
        assert!(refs.has_any());
        assert_eq!(refs.m_s_lep.as_deref(), Some(&[110.5, 220.25][..]));
    }

    #[test]
    fn decode_i32_supports_i8_u8_bool_and_optional_ref_errors_are_non_fatal() {
        let i8_vals = Values {
            kind: Kind::I8,
            bytes: vec![(-5i8) as u8, 0, 42],
            counts: None,
        };
        assert_eq!(
            decode_i32_values("b_i8", &i8_vals).unwrap(),
            vec![-5, 0, 42]
        );

        let u8_vals = Values {
            kind: Kind::U8,
            bytes: vec![0, 1, 200],
            counts: None,
        };
        assert_eq!(
            decode_i32_values("b_u8", &u8_vals).unwrap(),
            vec![0, 1, 200]
        );

        let bool_vals = Values {
            kind: Kind::Bool,
            bytes: vec![0, 1, 7],
            counts: None,
        };
        assert_eq!(
            decode_i32_values("b_bool", &bool_vals).unwrap(),
            vec![0, 1, 1]
        );

        // Real in-memory ROOT tree with I8/U8/Bool integer reference branches.
        let mut dir = Directory::new();
        dir.add_tree(WriteTree::new(
            "Events",
            vec![
                ("Njet_ISR".into(), Column::U8(vec![1, 3])),
                ("Njet_S".into(), Column::I8(vec![2, 0])),
                ("Nbjet_ISR".into(), Column::Bool(vec![false, true])),
            ],
        ))
        .unwrap();
        let bytes = dir
            .to_bytes("small_ints.root", &Options::default())
            .unwrap();
        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        let refs = read_ntuple_reference_range(&rf, "Events", 0, 2).unwrap();
        assert!(refs.has_any());
        assert_eq!(refs.n_jet_isr.as_deref(), Some(&[1, 3][..]));
        assert_eq!(refs.n_jet_s.as_deref(), Some(&[2, 0][..]));
        assert_eq!(refs.n_bjet_isr.as_deref(), Some(&[0, 1][..]));

        // Non-fatal reference error wrapper captures decoding failure without aborting.
        let mut bad_dir = Directory::new();
        bad_dir
            .add_tree(WriteTree::new(
                "Events",
                vec![("Njet_ISR".into(), Column::F64(vec![1.5, 2.5]))],
            ))
            .unwrap();
        let bad_bytes = bad_dir
            .to_bytes("bad_ref.root", &Options::default())
            .unwrap();
        let bad_rf = RootFile::open(MemorySource(bad_bytes)).unwrap();
        let (opt_ref, ref_err) =
            decode_optional_reference(read_ntuple_reference_range(&bad_rf, "Events", 0, 2));
        assert!(opt_ref.is_none());
        assert!(matches!(ref_err, Some(RjrError::Io { .. })));
    }

    #[test]
    fn batch_solve_returns_shape_mismatch_without_panicking_on_mutated_fields() {
        let base = NtupleEventBatch {
            runnum: vec![1, 1],
            luminum: vec![1, 1],
            eventnum: vec![10, 11],
            jets: OwnedParticles {
                offsets: vec![0, 2, 4],
                pt: vec![200.0, 50.0, 180.0, 45.0],
                eta: vec![0.2, -0.5, 0.1, 0.6],
                phi: vec![0.1, -2.5, 0.2, -2.7],
                mass: Some(vec![10.0, 5.0, 9.0, 4.0]),
            },
            jet_is_btag: Jagged {
                offsets: vec![0, 2, 4],
                values: vec![false, true, false, false],
            },
            leptons: OwnedParticles {
                offsets: vec![0, 2, 4],
                pt: vec![30.0, 18.0, 25.0, 15.0],
                eta: vec![-0.1, 0.4, 0.2, -0.3],
                phi: vec![-2.8, -2.1, -2.9, -2.0],
                mass: Some(vec![0.10566; 4]),
            },
            met_pt: vec![230.0, 210.0],
            met_phi: vec![-2.95, -2.9],
            reference: None,
            reference_error: None,
        };

        // 1. Mutated met_pt length -> Err(ShapeMismatch), no panic.
        let mut bad_met = base.clone();
        bad_met.met_pt.pop();
        assert!(matches!(
            bad_met.solve_jets_leps_isr(),
            Err(RjrError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            bad_met.solve_jets_leps_isr_lenient(),
            Err(RjrError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            bad_met.solve_leps_isr(),
            Err(RjrError::ShapeMismatch { .. })
        ));

        // 2. Mutated jets.pt (inconsistent with jets.offsets / jets.eta) -> Err(ShapeMismatch), no panic!
        let mut bad_jets = base.clone();
        bad_jets.jets.pt.pop();
        assert!(matches!(
            bad_jets.solve_jets_leps_isr(),
            Err(RjrError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            bad_jets.solve_leps_isr(),
            Err(RjrError::ShapeMismatch { .. })
        ));

        // 3. Mutated jet_is_btag values -> Err(ShapeMismatch), no panic!
        let mut bad_btag = base.clone();
        bad_btag.jet_is_btag.values.pop();
        assert!(matches!(
            bad_btag.solve_jets_leps_isr(),
            Err(RjrError::ShapeMismatch { .. })
        ));

        #[cfg(feature = "rayon")]
        {
            assert!(matches!(
                bad_jets.solve_jets_leps_isr_par(),
                Err(RjrError::ShapeMismatch { .. })
            ));
            assert!(matches!(
                bad_jets.solve_jets_leps_isr_par_lenient(),
                Err(RjrError::ShapeMismatch { .. })
            ));
            assert!(matches!(
                bad_met.solve_leps_isr_par(),
                Err(RjrError::ShapeMismatch { .. })
            ));
        }
    }

    #[test]
    fn nanoaod_selection_filters_kinematics_and_caps_multiplicity() {
        // 1 event with 24 jets (unsorted pT including soft and forward jets) and 4 leptons.
        let n_jets = 24usize;
        let mut raw_j_pt = Vec::with_capacity(n_jets);
        let mut raw_j_eta = Vec::with_capacity(n_jets);
        let mut raw_j_phi = Vec::with_capacity(n_jets);
        let mut raw_j_m = Vec::with_capacity(n_jets);
        for i in 0..n_jets {
            // Put one high-pT forward jet (eta = 3.5) and several soft jets (pT < 30).
            let pt = if i == 0 {
                12.0_f32
            } else if i == 1 {
                350.0_f32
            } else {
                25.0_f32 + (i as f32) * 10.0
            };
            let eta = if i == 1 {
                3.5_f32
            } else {
                -1.0_f32 + 0.08 * (i as f32)
            };
            raw_j_pt.push(pt);
            raw_j_eta.push(eta);
            raw_j_phi.push(-2.5 + 0.2 * (i as f32));
            raw_j_m.push(6.0);
        }

        let run = Values {
            kind: Kind::U32,
            bytes: le_u32(&[1]),
            counts: None,
        };
        let lumi = Values {
            kind: Kind::U32,
            bytes: le_u32(&[1]),
            counts: None,
        };
        let event = Values {
            kind: Kind::U64,
            bytes: le_u64(&[42]),
            counts: None,
        };
        let j_counts = Some(vec![n_jets]);
        let j_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&raw_j_pt),
            counts: j_counts.clone(),
        };
        let j_eta = Values {
            kind: Kind::F32,
            bytes: le_f32(&raw_j_eta),
            counts: j_counts.clone(),
        };
        let j_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&raw_j_phi),
            counts: j_counts.clone(),
        };
        let j_m = Values {
            kind: Kind::F32,
            bytes: le_f32(&raw_j_m),
            counts: j_counts,
        };

        let e_counts = Some(vec![2]);
        let e_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[8.0, 42.0]),
            counts: e_counts.clone(),
        };
        let e_eta = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.2, 2.8]),
            counts: e_counts.clone(),
        };
        let e_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.5, -1.5]),
            counts: e_counts.clone(),
        };
        let e_m = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.000511, 0.000511]),
            counts: e_counts,
        };

        let m_counts = Some(vec![2]);
        let m_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[55.0, 22.0]),
            counts: m_counts.clone(),
        };
        let m_eta = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-0.4, 0.9]),
            counts: m_counts.clone(),
        };
        let m_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-2.8, -2.1]),
            counts: m_counts.clone(),
        };
        let m_m = Values {
            kind: Kind::F32,
            bytes: le_f32(&[0.10566, 0.10566]),
            counts: m_counts,
        };

        let met_pt = Values {
            kind: Kind::F32,
            bytes: le_f32(&[280.0]),
            counts: None,
        };
        let met_phi = Values {
            kind: Kind::F32,
            bytes: le_f32(&[-3.0]),
            counts: None,
        };

        // Unfiltered batch has 24 jets -> fail-fast rejects (> MAX_JETS), lenient marks invalid.
        let unfiltered = assemble_nanoaod_batch(
            "Events",
            &run,
            &lumi,
            &event,
            [&j_pt, &j_eta, &j_phi, &j_m],
            [&e_pt, &e_eta, &e_phi, &e_m],
            [&m_pt, &m_eta, &m_phi, &m_m],
            &met_pt,
            &met_phi,
            NanoAodSelection::unfiltered(),
        )
        .unwrap();
        assert_eq!(unfiltered.jets.as_view().pt().event(0).len(), 24);
        assert!(matches!(
            unfiltered.solve_jets_leps_isr(),
            Err(RjrError::InvalidInput { .. })
        ));
        let len_out = unfiltered.solve_jets_leps_isr_lenient().unwrap();
        assert_eq!(len_out.valid, vec![false]);

        // Default selection caps jets at MAX_JETS (20) keeping top-pT descending.
        let default_sel = assemble_nanoaod_batch(
            "Events",
            &run,
            &lumi,
            &event,
            [&j_pt, &j_eta, &j_phi, &j_m],
            [&e_pt, &e_eta, &e_phi, &e_m],
            [&m_pt, &m_eta, &m_phi, &m_m],
            &met_pt,
            &met_phi,
            NanoAodSelection::default(),
        )
        .unwrap();
        let def_pts = default_sel.jets.as_view().pt().event(0);
        assert_eq!(def_pts.len(), MAX_JETS);
        assert_eq!(def_pts[0], 350.0);
        assert!(def_pts.windows(2).all(|w| w[0] >= w[1]));
        assert_eq!(default_sel.jet_is_btag.event(0).len(), MAX_JETS);

        // Kinematic + multiplicity selection keeps only central jets >= 30 GeV capped at 6
        // and central leptons >= 10 GeV capped at 2.
        let sel = NanoAodSelection {
            min_jet_pt: Some(30.0),
            max_jet_abs_eta: Some(2.4),
            max_jets: Some(6),
            min_lep_pt: Some(10.0),
            max_lep_abs_eta: Some(2.5),
            max_leptons: Some(2),
        };
        let filtered = assemble_nanoaod_batch(
            "Events",
            &run,
            &lumi,
            &event,
            [&j_pt, &j_eta, &j_phi, &j_m],
            [&e_pt, &e_eta, &e_phi, &e_m],
            [&m_pt, &m_eta, &m_phi, &m_m],
            &met_pt,
            &met_phi,
            sel,
        )
        .unwrap();
        let kept_j_pt = filtered.jets.as_view().pt().event(0);
        let kept_j_eta = filtered.jets.as_view().eta().event(0);
        assert_eq!(kept_j_pt.len(), 6);
        assert!(kept_j_pt.iter().all(|&p| p >= 30.0));
        assert!(kept_j_eta.iter().all(|&e| e.abs() <= 2.4));
        // Forward 350 GeV jet was excluded, so leading kept jet is i=23 -> 255 GeV.
        assert_eq!(kept_j_pt[0], 255.0);
        assert_eq!(filtered.leptons.as_view().pt().event(0), &[55.0, 22.0]);

        let solved = filtered.solve_jets_leps_isr().unwrap();
        assert_eq!(solved.valid, vec![true]);
        assert!(solved.pt_isr[0].is_finite());
    }

    #[test]
    fn entry_range_bounds_and_empty_slices_match_hep_root_0_8() {
        let mut dir = Directory::new();
        let tree = WriteTree::new(
            "Events",
            vec![
                ("PTISR".into(), Column::F64(vec![250.5, 310.25])),
                ("Njet_ISR".into(), Column::I32(vec![1, 2])),
            ],
        );
        dir.add_tree(tree).unwrap();
        let bytes = dir.to_bytes("bounds.root", &Options::default()).unwrap();
        let rf = RootFile::open(MemorySource(bytes)).unwrap();

        // Empty slices succeed cleanly with zero entries.
        let empty0 = read_ntuple_reference_range(&rf, "Events", 0, 0).unwrap();
        assert!(empty0.is_empty());
        assert_eq!(empty0.pt_isr.as_deref(), Some(&[][..]));
        let empty1 = read_ntuple_reference_range(&rf, "Events", 1, 1).unwrap();
        assert!(empty1.is_empty());

        // Out-of-range and inverted bounds return clear RjrError::Io errors.
        assert!(matches!(
            read_ntuple_reference_range(&rf, "Events", 2, 1),
            Err(RjrError::Io { .. })
        ));
        assert!(matches!(
            read_ntuple_reference_range(&rf, "Events", 0, 3),
            Err(RjrError::Io { .. })
        ));

        // Direct hep-root 0.8 Error::EntryOutOfRange maps cleanly to RjrError::Io.
        let tree = rf.tree("Events").unwrap();
        let br = tree.branch("PTISR").unwrap();
        let err = rf.read_range(br, 0, 3).unwrap_err();
        assert!(matches!(
            err,
            hep_root::Error::EntryOutOfRange {
                entry: 3,
                entries: 2
            }
        ));
        assert!(matches!(root_err("bounds check", err), RjrError::Io { .. }));
    }
}
