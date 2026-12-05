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
//!   fallback): loaded via [`read_nanoaod_range`] / [`read_nanoaod_file`],
//!   merging electrons and muons per event in descending $p_T$ order.

use std::path::Path;

use hep_columns::vectors::OwnedParticles;
use hep_columns::Jagged;
use hep_root::columns::Kind;
use hep_root::source::LocalFile;
use hep_root::{ByteSource, RootFile, Tree, Values};

use crate::columns::{
    solve_jets_leps_isr_columns, solve_leps_isr_columns, JetsLepsIsrColumns, LepsIsrColumns,
};
#[cfg(feature = "rayon")]
use crate::columns::{solve_jets_leps_isr_columns_par, solve_leps_isr_columns_par};
use crate::error::RjrError;

/// Optional stored RJR reference branches read from an analysis ROOT TTree.
///
/// Any branch absent in a particular ntuple layout is decoded as `None` rather
/// than failing the read.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NtupleRjrReference {
    /// Number of tree entries covered by this reference slice.
    pub entries: usize,

    // ---- t = 0 (JetsLeps_ISR) scalar observables ----
    /// Stored `PTISR` column.
    pub pt_isr: Option<Vec<f64>>,
    /// Stored `RISR` column.
    pub r_isr: Option<Vec<f64>>,
    /// Stored `Mperp` column.
    pub m_perp: Option<Vec<f64>>,
    /// Stored `gammaT` column.
    pub gamma_t: Option<Vec<f64>>,
    /// Stored `PTCM` column.
    pub pt_cm: Option<Vec<f64>>,
    /// Stored `PzCM` column.
    pub pz_cm: Option<Vec<f64>>,
    /// Stored `dphiCMI` column.
    pub dphi_cm_i: Option<Vec<f64>>,
    /// Stored `dphiMET_V` column.
    pub dphi_met_v: Option<Vec<f64>>,
    /// Stored `lephad_E_ratio` column.
    pub lephad_e_ratio: Option<Vec<f64>>,
    /// Stored `leadSjet_Pt45` flag column.
    pub lead_sjet_pt45: Option<Vec<bool>>,

    // ---- t = 0 multiplicity counts ----
    /// Stored `Njet_ISR` count column.
    pub n_jet_isr: Option<Vec<i32>>,
    /// Stored `Njet_S` count column.
    pub n_jet_s: Option<Vec<i32>>,
    /// Stored `Njet_a` count column.
    pub n_jet_a: Option<Vec<i32>>,
    /// Stored `Njet_b` count column.
    pub n_jet_b: Option<Vec<i32>>,
    /// Stored `Nbjet_ISR` count column.
    pub n_bjet_isr: Option<Vec<i32>>,
    /// Stored `Nbjet_S` count column.
    pub n_bjet_s: Option<Vec<i32>>,
    /// Stored `Nbjet_a` count column.
    pub n_bjet_a: Option<Vec<i32>>,
    /// Stored `Nbjet_b` count column.
    pub n_bjet_b: Option<Vec<i32>>,
    /// Stored `Nlep_S` count column.
    pub n_lep_s: Option<Vec<i32>>,
    /// Stored `Nlep_a` count column.
    pub n_lep_a: Option<Vec<i32>>,
    /// Stored `Nlep_b` count column.
    pub n_lep_b: Option<Vec<i32>>,

    // ---- t = 0 jagged index lists ----
    /// Stored `index_jet_ISR` jagged column.
    pub index_jet_isr: Option<Jagged<i32>>,
    /// Stored `index_jet_S` jagged column.
    pub index_jet_s: Option<Jagged<i32>>,
    /// Stored `index_jet_a` jagged column.
    pub index_jet_a: Option<Jagged<i32>>,
    /// Stored `index_jet_b` jagged column.
    pub index_jet_b: Option<Jagged<i32>>,
    /// Stored `index_lep_S` jagged column.
    pub index_lep_s: Option<Jagged<i32>>,
    /// Stored `index_lep_a` jagged column.
    pub index_lep_a: Option<Jagged<i32>>,
    /// Stored `index_lep_b` jagged column.
    pub index_lep_b: Option<Jagged<i32>>,

    // ---- t = 1 (Leps_ISR / *_LEP) scalar observables ----
    /// Stored `PTISR_LEP` column.
    pub pt_isr_lep: Option<Vec<f64>>,
    /// Stored `RISR_LEP` column.
    pub r_isr_lep: Option<Vec<f64>>,
    /// Stored `Mperp_LEP` column.
    pub m_perp_lep: Option<Vec<f64>>,
    /// Stored `gammaT_LEP` column.
    pub gamma_t_lep: Option<Vec<f64>>,
    /// Stored `PTCM_LEP` column.
    pub pt_cm_lep: Option<Vec<f64>>,
    /// Stored `PzCM_LEP` column.
    pub pz_cm_lep: Option<Vec<f64>>,
    /// Stored `dphiCMI_LEP` column.
    pub dphi_cm_i_lep: Option<Vec<f64>>,
    /// Stored `dphiMET_V_LEP` column.
    pub dphi_met_v_lep: Option<Vec<f64>>,
    /// Stored `MS_LEP` column.
    pub m_s_lep: Option<Vec<f64>>,
    /// Stored `MPa_LEP` column.
    pub m_pa_lep: Option<Vec<f64>>,
    /// Stored `MPb_LEP` column.
    pub m_pb_lep: Option<Vec<f64>>,
    /// Stored `MVa_LEP` column.
    pub m_va_lep: Option<Vec<f64>>,
    /// Stored `MVb_LEP` column.
    pub m_vb_lep: Option<Vec<f64>>,
    /// Stored `MaRatio_LEP` column.
    pub m_a_ratio_lep: Option<Vec<f64>>,
    /// Stored `MbRatio_LEP` column.
    pub m_b_ratio_lep: Option<Vec<f64>>,
    /// Stored `MQV_LEP` column.
    pub m_qv_lep: Option<Vec<f64>>,
    /// Stored `gammaV_LEP` column.
    pub gamma_v_lep: Option<Vec<f64>>,
    /// Stored `Mperp0_LEP` column.
    pub m_perp0_lep: Option<Vec<f64>>,
    /// Stored `gammaT0_LEP` column.
    pub gamma_t0_lep: Option<Vec<f64>>,

    // ---- t = 1 counts & jagged index lists ----
    /// Stored `Nlep_a_LEP` count column.
    pub n_lep_a_lep: Option<Vec<i32>>,
    /// Stored `Nlep_b_LEP` count column.
    pub n_lep_b_lep: Option<Vec<i32>>,
    /// Stored `index_lep_a_LEP` jagged column.
    pub index_lep_a_lep: Option<Jagged<i32>>,
    /// Stored `index_lep_b_LEP` jagged column.
    pub index_lep_b_lep: Option<Jagged<i32>>,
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

    /// Returns `true` if at least one stored RJR branch was found in the tree.
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.pt_isr.is_some()
            || self.r_isr.is_some()
            || self.m_perp.is_some()
            || self.gamma_t.is_some()
            || self.pt_cm.is_some()
            || self.pz_cm.is_some()
            || self.dphi_cm_i.is_some()
            || self.dphi_met_v.is_some()
            || self.lephad_e_ratio.is_some()
            || self.lead_sjet_pt45.is_some()
            || self.index_jet_isr.is_some()
            || self.index_lep_a.is_some()
            || self.pt_isr_lep.is_some()
            || self.index_lep_a_lep.is_some()
    }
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

    /// Runs the `t = 0` (`JetsLeps_ISR`) columnar solver over this batch.
    ///
    /// # Errors
    /// Returns [`RjrError`] if any event fails validation.
    pub fn solve_jets_leps_isr(&self) -> Result<JetsLepsIsrColumns, RjrError> {
        solve_jets_leps_isr_columns(
            self.jets.as_view(),
            Some(self.jet_is_btag.as_slice()),
            self.leptons.as_view(),
            &self.met_pt,
            &self.met_phi,
        )
    }

    /// Runs the `t = 0` (`JetsLeps_ISR`) columnar solver in parallel using Rayon.
    ///
    /// # Errors
    /// Returns [`RjrError`] if any event fails validation.
    #[cfg(feature = "rayon")]
    pub fn solve_jets_leps_isr_par(&self) -> Result<JetsLepsIsrColumns, RjrError> {
        solve_jets_leps_isr_columns_par(
            self.jets.as_view(),
            Some(self.jet_is_btag.as_slice()),
            self.leptons.as_view(),
            &self.met_pt,
            &self.met_phi,
        )
    }

    /// Runs the `t = 1` (`Leps_ISR` / `*_LEP`) columnar solver over this batch.
    ///
    /// # Errors
    /// Returns [`RjrError`] if any event fails validation.
    pub fn solve_leps_isr(&self) -> Result<LepsIsrColumns, RjrError> {
        solve_leps_isr_columns(
            self.jets.as_view(),
            self.leptons.as_view(),
            &self.met_pt,
            &self.met_phi,
        )
    }

    /// Runs the `t = 1` (`Leps_ISR` / `*_LEP`) columnar solver in parallel using Rayon.
    ///
    /// # Errors
    /// Returns [`RjrError`] if any event fails validation.
    #[cfg(feature = "rayon")]
    pub fn solve_leps_isr_par(&self) -> Result<LepsIsrColumns, RjrError> {
        solve_leps_isr_columns_par(
            self.jets.as_view(),
            self.leptons.as_view(),
            &self.met_pt,
            &self.met_phi,
        )
    }
}

// ---------------------------------------------------------------------------
// Internal hep-root Values decoding (zero unsafe)
// ---------------------------------------------------------------------------

fn io_err(msg: impl Into<String>) -> RjrError {
    RjrError::Io {
        message: msg.into(),
    }
}

fn root_err(context: &str, err: hep_root::Error) -> RjrError {
    io_err(format!("{context}: {err}"))
}

fn validate_entry_range(tree: &Tree, first: u64, last: u64) -> Result<(i64, i64, usize), RjrError> {
    if first > last {
        return Err(io_err(format!(
            "tree '{}': invalid entry range {first}..{last} (first > last)",
            tree.name
        )));
    }
    let first_i64 = i64::try_from(first).map_err(|_| {
        io_err(format!(
            "tree '{}': start entry {first} overflows i64",
            tree.name
        ))
    })?;
    let last_i64 = i64::try_from(last).map_err(|_| {
        io_err(format!(
            "tree '{}': end entry {last} overflows i64",
            tree.name
        ))
    })?;
    if last_i64 > tree.entries {
        return Err(io_err(format!(
            "tree '{}': requested range {first}..{last} exceeds {} entries",
            tree.name, tree.entries
        )));
    }
    let count = usize::try_from(last - first).map_err(|_| {
        io_err(format!(
            "tree '{}': entry count {} overflows usize",
            tree.name,
            last - first
        ))
    })?;
    Ok((first_i64, last_i64, count))
}

fn decode_offsets(branch_name: &str, values: &Values) -> Result<Vec<usize>, RjrError> {
    let Some(counts) = values.counts.as_deref() else {
        return Err(io_err(format!(
            "branch '{branch_name}': expected jagged vector column, got flat scalar"
        )));
    };
    let width = values.kind.size();
    if !values.bytes.len().is_multiple_of(width) {
        return Err(io_err(format!(
            "branch '{branch_name}': byte length {} is not a multiple of {width}",
            values.bytes.len()
        )));
    }
    let actual_elements = values.bytes.len() / width;
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0);
    let mut total = 0usize;
    for &c in counts {
        total = total.checked_add(c).ok_or_else(|| {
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

fn check_flat(branch_name: &str, values: &Values) -> Result<(), RjrError> {
    if values.counts.is_some() {
        return Err(io_err(format!(
            "branch '{branch_name}': expected flat scalar column, got jagged array"
        )));
    }
    let width = values.kind.size();
    if !values.bytes.len().is_multiple_of(width) {
        return Err(io_err(format!(
            "branch '{branch_name}': byte length {} is not a multiple of {width}",
            values.bytes.len()
        )));
    }
    Ok(())
}

fn decode_f64_values(branch_name: &str, values: &Values) -> Result<Vec<f64>, RjrError> {
    match values.kind {
        Kind::F64 => Ok(values
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        Kind::F32 => Ok(values
            .bytes
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        other => Err(io_err(format!(
            "branch '{branch_name}': expected floating-point column (double/float), got {}",
            other.name()
        ))),
    }
}

fn decode_i32_values(branch_name: &str, values: &Values) -> Result<Vec<i32>, RjrError> {
    match values.kind {
        Kind::I32 => Ok(values
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Kind::U32 => values
            .bytes
            .chunks_exact(4)
            .map(|c| {
                let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                i32::try_from(u).map_err(|_| {
                    io_err(format!(
                        "branch '{branch_name}': uint32 value {u} overflows i32"
                    ))
                })
            })
            .collect(),
        Kind::I16 => Ok(values
            .bytes
            .chunks_exact(2)
            .map(|c| i32::from(i16::from_le_bytes([c[0], c[1]])))
            .collect()),
        Kind::U16 => Ok(values
            .bytes
            .chunks_exact(2)
            .map(|c| i32::from(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(io_err(format!(
            "branch '{branch_name}': expected integer column (int32), got {}",
            other.name()
        ))),
    }
}

fn decode_i64_values(branch_name: &str, values: &Values) -> Result<Vec<i64>, RjrError> {
    match values.kind {
        Kind::I64 => Ok(values
            .bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        Kind::U64 => values
            .bytes
            .chunks_exact(8)
            .map(|c| {
                let u = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                i64::try_from(u).map_err(|_| {
                    io_err(format!(
                        "branch '{branch_name}': uint64 value {u} overflows i64"
                    ))
                })
            })
            .collect(),
        Kind::I32 => Ok(values
            .bytes
            .chunks_exact(4)
            .map(|c| i64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        Kind::U32 => Ok(values
            .bytes
            .chunks_exact(4)
            .map(|c| i64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        other => Err(io_err(format!(
            "branch '{branch_name}': expected 64-bit integer column, got {}",
            other.name()
        ))),
    }
}

fn decode_bool_values(branch_name: &str, values: &Values) -> Result<Vec<bool>, RjrError> {
    match values.kind {
        Kind::Bool | Kind::U8 | Kind::I8 => Ok(values.bytes.iter().map(|&b| b != 0).collect()),
        other => Err(io_err(format!(
            "branch '{branch_name}': expected boolean column, got {}",
            other.name()
        ))),
    }
}

fn decode_jagged_f64_values(branch_name: &str, values: &Values) -> Result<Jagged<f64>, RjrError> {
    let offsets = decode_offsets(branch_name, values)?;
    let data = decode_f64_values(branch_name, values)?;
    Ok(Jagged {
        offsets,
        values: data,
    })
}

fn particles_from_jagged(
    tree_name: &str,
    names: [&str; 4],
    pt: Jagged<f64>,
    eta: Jagged<f64>,
    phi: Jagged<f64>,
    mass: Jagged<f64>,
) -> Result<OwnedParticles<f64>, RjrError> {
    let [pt_name, eta_name, phi_name, m_name] = names;
    if pt.offsets != eta.offsets || pt.offsets != phi.offsets || pt.offsets != mass.offsets {
        return Err(RjrError::ShapeMismatch {
            message: format!(
                "tree '{tree_name}': inconsistent jagged offsets among {pt_name}/{eta_name}/{phi_name}/{m_name}"
            ),
        });
    }
    Ok(OwnedParticles {
        offsets: pt.offsets,
        pt: pt.values,
        eta: eta.values,
        phi: phi.values,
        mass: Some(mass.values),
    })
}

fn read_req_flat_f64<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Vec<f64>, RjrError> {
    let branch = tree.branch(name).ok_or_else(|| {
        io_err(format!(
            "tree '{}': required branch '{name}' not found",
            tree.name
        ))
    })?;
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    check_flat(name, &vals)?;
    decode_f64_values(name, &vals)
}

fn read_req_flat_i32<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Vec<i32>, RjrError> {
    let branch = tree.branch(name).ok_or_else(|| {
        io_err(format!(
            "tree '{}': required branch '{name}' not found",
            tree.name
        ))
    })?;
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    check_flat(name, &vals)?;
    decode_i32_values(name, &vals)
}

fn read_req_flat_i64<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Vec<i64>, RjrError> {
    let branch = tree.branch(name).ok_or_else(|| {
        io_err(format!(
            "tree '{}': required branch '{name}' not found",
            tree.name
        ))
    })?;
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    check_flat(name, &vals)?;
    decode_i64_values(name, &vals)
}

fn read_req_jagged_f64<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Jagged<f64>, RjrError> {
    let branch = tree.branch(name).ok_or_else(|| {
        io_err(format!(
            "tree '{}': required jagged branch '{name}' not found",
            tree.name
        ))
    })?;
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    decode_jagged_f64_values(name, &vals)
}

fn read_opt_flat_f64<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Option<Vec<f64>>, RjrError> {
    let Some(branch) = tree.branch(name) else {
        return Ok(None);
    };
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    check_flat(name, &vals)?;
    decode_f64_values(name, &vals).map(Some)
}

fn read_opt_flat_i32<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Option<Vec<i32>>, RjrError> {
    let Some(branch) = tree.branch(name) else {
        return Ok(None);
    };
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    check_flat(name, &vals)?;
    decode_i32_values(name, &vals).map(Some)
}

fn read_opt_flat_bool<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Option<Vec<bool>>, RjrError> {
    let Some(branch) = tree.branch(name) else {
        return Ok(None);
    };
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    check_flat(name, &vals)?;
    decode_bool_values(name, &vals).map(Some)
}

fn read_opt_jagged_i32<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    name: &str,
    first: i64,
    last: i64,
) -> Result<Option<Jagged<i32>>, RjrError> {
    let Some(branch) = tree.branch(name) else {
        return Ok(None);
    };
    let vals = file
        .read_range(branch, first, last)
        .map_err(|e| root_err(&format!("reading branch '{name}'"), e))?;
    let offsets = decode_offsets(name, &vals)?;
    let data = decode_i32_values(name, &vals)?;
    Ok(Some(Jagged {
        offsets,
        values: data,
    }))
}

fn read_particles_group<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    names: [&str; 4],
    first: i64,
    last: i64,
) -> Result<OwnedParticles<f64>, RjrError> {
    let [pt_name, eta_name, phi_name, m_name] = names;
    let pt = read_req_jagged_f64(file, tree, pt_name, first, last)?;
    let eta = read_req_jagged_f64(file, tree, eta_name, first, last)?;
    let phi = read_req_jagged_f64(file, tree, phi_name, first, last)?;
    let mass = read_req_jagged_f64(file, tree, m_name, first, last)?;
    particles_from_jagged(&tree.name, names, pt, eta, phi, mass)
}

fn merge_particles_by_pt_desc(
    left: &OwnedParticles<f64>,
    right: &OwnedParticles<f64>,
) -> Result<OwnedParticles<f64>, RjrError> {
    let n_events = left.events();
    if right.events() != n_events {
        return Err(RjrError::ShapeMismatch {
            message: format!(
                "cannot merge particle collections with differing event counts ({n_events} vs {})",
                right.events()
            ),
        });
    }
    let total = left.len() + right.len();
    let mut offsets = Vec::with_capacity(n_events + 1);
    let mut pt = Vec::with_capacity(total);
    let mut eta = Vec::with_capacity(total);
    let mut phi = Vec::with_capacity(total);
    let mut mass = Vec::with_capacity(total);
    let mut scratch: Vec<(f64, f64, f64, f64)> = Vec::new();
    offsets.push(0);

    let lv = left.as_view();
    let rv = right.as_view();
    let lm = lv.mass();
    let rm = rv.mass();

    for ev in 0..n_events {
        scratch.clear();
        let l_pt = lv.pt().event(ev);
        let l_eta = lv.eta().event(ev);
        let l_phi = lv.phi().event(ev);
        let l_m = lm.map(|m| m.event(ev));
        for i in 0..l_pt.len() {
            scratch.push((l_pt[i], l_eta[i], l_phi[i], l_m.map_or(0.0, |ms| ms[i])));
        }
        let r_pt = rv.pt().event(ev);
        let r_eta = rv.eta().event(ev);
        let r_phi = rv.phi().event(ev);
        let r_m = rm.map(|m| m.event(ev));
        for i in 0..r_pt.len() {
            scratch.push((r_pt[i], r_eta[i], r_phi[i], r_m.map_or(0.0, |ms| ms[i])));
        }
        scratch.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(p, e, ph, m) in &scratch {
            pt.push(p);
            eta.push(e);
            phi.push(ph);
            mass.push(m);
        }
        offsets.push(pt.len());
    }

    Ok(OwnedParticles {
        offsets,
        pt,
        eta,
        phi,
        mass: Some(mass),
    })
}

fn read_reference_from_tree<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    first: i64,
    last: i64,
    entries: usize,
) -> Result<NtupleRjrReference, RjrError> {
    Ok(NtupleRjrReference {
        entries,
        pt_isr: read_opt_flat_f64(file, tree, "PTISR", first, last)?,
        r_isr: read_opt_flat_f64(file, tree, "RISR", first, last)?,
        m_perp: read_opt_flat_f64(file, tree, "Mperp", first, last)?,
        gamma_t: read_opt_flat_f64(file, tree, "gammaT", first, last)?,
        pt_cm: read_opt_flat_f64(file, tree, "PTCM", first, last)?,
        pz_cm: read_opt_flat_f64(file, tree, "PzCM", first, last)?,
        dphi_cm_i: read_opt_flat_f64(file, tree, "dphiCMI", first, last)?,
        dphi_met_v: read_opt_flat_f64(file, tree, "dphiMET_V", first, last)?,
        lephad_e_ratio: read_opt_flat_f64(file, tree, "lephad_E_ratio", first, last)?,
        lead_sjet_pt45: read_opt_flat_bool(file, tree, "leadSjet_Pt45", first, last)?,

        n_jet_isr: read_opt_flat_i32(file, tree, "Njet_ISR", first, last)?,
        n_jet_s: read_opt_flat_i32(file, tree, "Njet_S", first, last)?,
        n_jet_a: read_opt_flat_i32(file, tree, "Njet_a", first, last)?,
        n_jet_b: read_opt_flat_i32(file, tree, "Njet_b", first, last)?,
        n_bjet_isr: read_opt_flat_i32(file, tree, "Nbjet_ISR", first, last)?,
        n_bjet_s: read_opt_flat_i32(file, tree, "Nbjet_S", first, last)?,
        n_bjet_a: read_opt_flat_i32(file, tree, "Nbjet_a", first, last)?,
        n_bjet_b: read_opt_flat_i32(file, tree, "Nbjet_b", first, last)?,
        n_lep_s: read_opt_flat_i32(file, tree, "Nlep_S", first, last)?,
        n_lep_a: read_opt_flat_i32(file, tree, "Nlep_a", first, last)?,
        n_lep_b: read_opt_flat_i32(file, tree, "Nlep_b", first, last)?,

        index_jet_isr: read_opt_jagged_i32(file, tree, "index_jet_ISR", first, last)?,
        index_jet_s: read_opt_jagged_i32(file, tree, "index_jet_S", first, last)?,
        index_jet_a: read_opt_jagged_i32(file, tree, "index_jet_a", first, last)?,
        index_jet_b: read_opt_jagged_i32(file, tree, "index_jet_b", first, last)?,
        index_lep_s: read_opt_jagged_i32(file, tree, "index_lep_S", first, last)?,
        index_lep_a: read_opt_jagged_i32(file, tree, "index_lep_a", first, last)?,
        index_lep_b: read_opt_jagged_i32(file, tree, "index_lep_b", first, last)?,

        pt_isr_lep: read_opt_flat_f64(file, tree, "PTISR_LEP", first, last)?,
        r_isr_lep: read_opt_flat_f64(file, tree, "RISR_LEP", first, last)?,
        m_perp_lep: read_opt_flat_f64(file, tree, "Mperp_LEP", first, last)?,
        gamma_t_lep: read_opt_flat_f64(file, tree, "gammaT_LEP", first, last)?,
        pt_cm_lep: read_opt_flat_f64(file, tree, "PTCM_LEP", first, last)?,
        pz_cm_lep: read_opt_flat_f64(file, tree, "PzCM_LEP", first, last)?,
        dphi_cm_i_lep: read_opt_flat_f64(file, tree, "dphiCMI_LEP", first, last)?,
        dphi_met_v_lep: read_opt_flat_f64(file, tree, "dphiMET_V_LEP", first, last)?,
        m_s_lep: read_opt_flat_f64(file, tree, "MS_LEP", first, last)?,
        m_pa_lep: read_opt_flat_f64(file, tree, "MPa_LEP", first, last)?,
        m_pb_lep: read_opt_flat_f64(file, tree, "MPb_LEP", first, last)?,
        m_va_lep: read_opt_flat_f64(file, tree, "MVa_LEP", first, last)?,
        m_vb_lep: read_opt_flat_f64(file, tree, "MVb_LEP", first, last)?,
        m_a_ratio_lep: read_opt_flat_f64(file, tree, "MaRatio_LEP", first, last)?,
        m_b_ratio_lep: read_opt_flat_f64(file, tree, "MbRatio_LEP", first, last)?,
        m_qv_lep: read_opt_flat_f64(file, tree, "MQV_LEP", first, last)?,
        gamma_v_lep: read_opt_flat_f64(file, tree, "gammaV_LEP", first, last)?,
        m_perp0_lep: read_opt_flat_f64(file, tree, "Mperp0_LEP", first, last)?,
        gamma_t0_lep: read_opt_flat_f64(file, tree, "gammaT0_LEP", first, last)?,

        n_lep_a_lep: read_opt_flat_i32(file, tree, "Nlep_a_LEP", first, last)?,
        n_lep_b_lep: read_opt_flat_i32(file, tree, "Nlep_b_LEP", first, last)?,
        index_lep_a_lep: read_opt_jagged_i32(file, tree, "index_lep_a_LEP", first, last)?,
        index_lep_b_lep: read_opt_jagged_i32(file, tree, "index_lep_b_LEP", first, last)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_nanoaod_batch(
    tree_name: &str,
    run_vals: &Values,
    lumi_vals: &Values,
    event_vals: &Values,
    jet_vals: [&Values; 4],
    ele_vals: [&Values; 4],
    mu_vals: [&Values; 4],
    met_pt_vals: &Values,
    met_phi_vals: &Values,
) -> Result<NtupleEventBatch, RjrError> {
    check_flat("run", run_vals)?;
    check_flat("luminosityBlock", lumi_vals)?;
    check_flat("event", event_vals)?;
    check_flat("MET_pt", met_pt_vals)?;
    check_flat("MET_phi", met_phi_vals)?;

    let runnum = decode_i32_values("run", run_vals)?;
    let luminum = decode_i32_values("luminosityBlock", lumi_vals)?;
    let eventnum = decode_i64_values("event", event_vals)?;
    let met_pt = decode_f64_values("MET_pt", met_pt_vals)?;
    let met_phi = decode_f64_values("MET_phi", met_phi_vals)?;

    let jet_names = ["Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass"];
    let jets = particles_from_jagged(
        tree_name,
        jet_names,
        decode_jagged_f64_values(jet_names[0], jet_vals[0])?,
        decode_jagged_f64_values(jet_names[1], jet_vals[1])?,
        decode_jagged_f64_values(jet_names[2], jet_vals[2])?,
        decode_jagged_f64_values(jet_names[3], jet_vals[3])?,
    )?;

    let ele_names = [
        "Electron_pt",
        "Electron_eta",
        "Electron_phi",
        "Electron_mass",
    ];
    let electrons = particles_from_jagged(
        tree_name,
        ele_names,
        decode_jagged_f64_values(ele_names[0], ele_vals[0])?,
        decode_jagged_f64_values(ele_names[1], ele_vals[1])?,
        decode_jagged_f64_values(ele_names[2], ele_vals[2])?,
        decode_jagged_f64_values(ele_names[3], ele_vals[3])?,
    )?;

    let mu_names = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass"];
    let muons = particles_from_jagged(
        tree_name,
        mu_names,
        decode_jagged_f64_values(mu_names[0], mu_vals[0])?,
        decode_jagged_f64_values(mu_names[1], mu_vals[1])?,
        decode_jagged_f64_values(mu_names[2], mu_vals[2])?,
        decode_jagged_f64_values(mu_names[3], mu_vals[3])?,
    )?;

    let leptons = merge_particles_by_pt_desc(&electrons, &muons)?;
    let jet_is_btag = Jagged {
        offsets: jets.offsets.clone(),
        values: vec![false; jets.pt.len()],
    };

    Ok(NtupleEventBatch {
        runnum,
        luminum,
        eventnum,
        jets,
        jet_is_btag,
        leptons,
        met_pt,
        met_phi,
        reference: None,
    })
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
    let tree = file
        .tree(tree_name)
        .map_err(|e| root_err(&format!("opening tree '{tree_name}'"), e))?;
    let (first_i64, last_i64, entries) = validate_entry_range(&tree, first, last)?;

    let runnum = read_req_flat_i32(file, &tree, "runnum", first_i64, last_i64)?;
    let luminum = read_req_flat_i32(file, &tree, "luminum", first_i64, last_i64)?;
    let eventnum = read_req_flat_i64(file, &tree, "eventnum", first_i64, last_i64)?;

    let jets = read_particles_group(
        file,
        &tree,
        ["PT_jet", "Eta_jet", "Phi_jet", "M_jet"],
        first_i64,
        last_i64,
    )?;
    let leptons = read_particles_group(
        file,
        &tree,
        ["PT_lep", "Eta_lep", "Phi_lep", "M_lep"],
        first_i64,
        last_i64,
    )?;

    let jet_is_btag = match read_opt_jagged_i32(file, &tree, "BtagID_jet", first_i64, last_i64)? {
        Some(btag_id) => {
            if btag_id.offsets != jets.offsets {
                return Err(RjrError::ShapeMismatch {
                    message: format!(
                        "tree '{tree_name}': BtagID_jet offsets do not match PT_jet offsets"
                    ),
                });
            }
            Jagged {
                offsets: btag_id.offsets,
                values: btag_id.values.into_iter().map(|id| id >= 3).collect(),
            }
        }
        None => Jagged {
            offsets: jets.offsets.clone(),
            values: vec![false; jets.pt.len()],
        },
    };

    let met_pt = read_req_flat_f64(file, &tree, "MET", first_i64, last_i64)?;
    let met_phi = read_req_flat_f64(file, &tree, "MET_phi", first_i64, last_i64)?;

    let ref_cols = read_reference_from_tree(file, &tree, first_i64, last_i64, entries)?;
    let reference = ref_cols.has_any().then_some(ref_cols);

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
    let source = LocalFile::open(path.as_ref())
        .map_err(|e| root_err(&format!("opening '{}'", path.as_ref().display()), e))?;
    let file = RootFile::open(source).map_err(|e| {
        root_err(
            &format!("parsing ROOT file '{}'", path.as_ref().display()),
            e,
        )
    })?;
    let tree = file
        .tree(tree_name)
        .map_err(|e| root_err(&format!("opening tree '{tree_name}'"), e))?;
    let entries = u64::try_from(tree.entries).map_err(|_| {
        io_err(format!(
            "tree '{tree_name}': negative entry count {}",
            tree.entries
        ))
    })?;
    read_ntuple_range(&file, tree_name, 0, entries)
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
    let source = LocalFile::open(path.as_ref())
        .map_err(|e| root_err(&format!("opening '{}'", path.as_ref().display()), e))?;
    let file = RootFile::open(source).map_err(|e| {
        root_err(
            &format!("parsing ROOT file '{}'", path.as_ref().display()),
            e,
        )
    })?;
    read_ntuple_range(&file, tree_name, first, last)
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
    let tree = file
        .tree(tree_name)
        .map_err(|e| root_err(&format!("opening tree '{tree_name}'"), e))?;
    let (first_i64, last_i64, entries) = validate_entry_range(&tree, first, last)?;
    read_reference_from_tree(file, &tree, first_i64, last_i64, entries)
}

/// Reads all stored RJR reference branches of `tree_name` from a local `.root` file.
///
/// # Errors
/// Returns [`RjrError::Io`] if opening or decoding fails.
pub fn read_ntuple_reference_file(
    path: impl AsRef<Path>,
    tree_name: &str,
) -> Result<NtupleRjrReference, RjrError> {
    let source = LocalFile::open(path.as_ref())
        .map_err(|e| root_err(&format!("opening '{}'", path.as_ref().display()), e))?;
    let file = RootFile::open(source).map_err(|e| {
        root_err(
            &format!("parsing ROOT file '{}'", path.as_ref().display()),
            e,
        )
    })?;
    let tree = file
        .tree(tree_name)
        .map_err(|e| root_err(&format!("opening tree '{tree_name}'"), e))?;
    let entries = u64::try_from(tree.entries).map_err(|_| {
        io_err(format!(
            "tree '{tree_name}': negative entry count {}",
            tree.entries
        ))
    })?;
    read_ntuple_reference_range(&file, tree_name, 0, entries)
}

// ---------------------------------------------------------------------------
// Public readers — standard CMS NanoAOD Events trees
// ---------------------------------------------------------------------------

/// Reads entries `first..last` of a standard CMS NanoAOD `Events` TTree from
/// an open [`RootFile`].
///
/// Reads `run`, `luminosityBlock`, `event`, `Jet_{pt,eta,phi,mass}`,
/// `Electron_{pt,eta,phi,mass}`, `Muon_{pt,eta,phi,mass}`, and
/// `PuppiMET_{pt,phi}` (falling back to `MET_{pt,phi}` if `PuppiMET_*` is not
/// present). Electrons and muons are merged per event and sorted in descending
/// $p_T$ order. `jet_is_btag` is initialized to all `false` (callers may apply
/// era-specific b-tagger working points separately).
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
    let tree = file
        .tree(tree_name)
        .map_err(|e| root_err(&format!("opening tree '{tree_name}'"), e))?;
    let (first_i64, last_i64, _entries) = validate_entry_range(&tree, first, last)?;

    let read_branch = |name: &str| -> Result<Values, RjrError> {
        let branch = tree.branch(name).ok_or_else(|| {
            io_err(format!(
                "tree '{tree_name}': required NanoAOD branch '{name}' not found"
            ))
        })?;
        file.read_range(branch, first_i64, last_i64)
            .map_err(|e| root_err(&format!("reading NanoAOD branch '{name}'"), e))
    };

    let (met_pt_name, met_phi_name) =
        if tree.branch("PuppiMET_pt").is_some() && tree.branch("PuppiMET_phi").is_some() {
            ("PuppiMET_pt", "PuppiMET_phi")
        } else {
            ("MET_pt", "MET_phi")
        };

    let run_vals = read_branch("run")?;
    let lumi_vals = read_branch("luminosityBlock")?;
    let event_vals = read_branch("event")?;

    let j_pt = read_branch("Jet_pt")?;
    let j_eta = read_branch("Jet_eta")?;
    let j_phi = read_branch("Jet_phi")?;
    let j_m = read_branch("Jet_mass")?;

    let e_pt = read_branch("Electron_pt")?;
    let e_eta = read_branch("Electron_eta")?;
    let e_phi = read_branch("Electron_phi")?;
    let e_m = read_branch("Electron_mass")?;

    let m_pt = read_branch("Muon_pt")?;
    let m_eta = read_branch("Muon_eta")?;
    let m_phi = read_branch("Muon_phi")?;
    let m_m = read_branch("Muon_mass")?;

    let met_pt_vals = read_branch(met_pt_name)?;
    let met_phi_vals = read_branch(met_phi_name)?;

    assemble_nanoaod_batch(
        tree_name,
        &run_vals,
        &lumi_vals,
        &event_vals,
        [&j_pt, &j_eta, &j_phi, &j_m],
        [&e_pt, &e_eta, &e_phi, &e_m],
        [&m_pt, &m_eta, &m_phi, &m_m],
        &met_pt_vals,
        &met_phi_vals,
    )
}

/// Reads all entries of the `"Events"` TTree from a local CMS NanoAOD `.root` file.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_nanoaod_file(path: impl AsRef<Path>) -> Result<NtupleEventBatch, RjrError> {
    let source = LocalFile::open(path.as_ref())
        .map_err(|e| root_err(&format!("opening '{}'", path.as_ref().display()), e))?;
    let file = RootFile::open(source).map_err(|e| {
        root_err(
            &format!("parsing ROOT file '{}'", path.as_ref().display()),
            e,
        )
    })?;
    let tree = file
        .tree("Events")
        .map_err(|e| root_err("opening tree 'Events'", e))?;
    let entries = u64::try_from(tree.entries).map_err(|_| {
        io_err(format!(
            "tree 'Events': negative entry count {}",
            tree.entries
        ))
    })?;
    read_nanoaod_range(&file, "Events", 0, entries)
}

/// Reads entries `first..last` of the `"Events"` TTree from a local CMS NanoAOD `.root` file.
///
/// # Errors
/// Returns [`RjrError::Io`] or [`RjrError::ShapeMismatch`] if opening or
/// decoding the file fails.
pub fn read_nanoaod_file_range(
    path: impl AsRef<Path>,
    first: u64,
    last: u64,
) -> Result<NtupleEventBatch, RjrError> {
    let source = LocalFile::open(path.as_ref())
        .map_err(|e| root_err(&format!("opening '{}'", path.as_ref().display()), e))?;
    let file = RootFile::open(source).map_err(|e| {
        root_err(
            &format!("parsing ROOT file '{}'", path.as_ref().display()),
            e,
        )
    })?;
    read_nanoaod_range(&file, "Events", first, last)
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
        )
        .unwrap();

        assert_eq!(batch.len(), 3);
        assert_eq!(batch.runnum, vec![355_001, 355_001, 355_002]);
        assert_eq!(batch.luminum, vec![10, 10, 42]);
        assert_eq!(batch.eventnum, vec![100_001, 100_002, 9_000_000_003]);
        assert!(batch.reference.is_none());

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

        let t1 = batch.solve_leps_isr().unwrap();
        assert_eq!(t1.valid, vec![true, true, false]);
        assert!(t1.pt_isr[0].is_finite() && t1.pt_isr[0] > 0.0);
        assert!(t1.pt_isr[1].is_finite());
        assert!(t1.pt_isr[2].is_nan());

        #[cfg(feature = "rayon")]
        {
            let t0_par = batch.solve_jets_leps_isr_par().unwrap();
            assert_eq!(t0_par.valid, t0.valid);
            assert_eq!(t0_par.pt_isr[0].to_bits(), t0.pt_isr[0].to_bits());
            assert_eq!(t0_par.r_isr[2].to_bits(), t0.r_isr[2].to_bits());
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
        )
        .unwrap_err();
        assert!(matches!(err, RjrError::ShapeMismatch { .. }));
    }
}
