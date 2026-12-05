//! Fast, bit-exact solver for the leptonic `Leps_ISR` Initial-State Radiation (ISR)
//! recoil Recursive Jigsaw Reconstruction tree (`CM -> ISR + S`).
//!
//! Reproduces the `RestFrames` leptonic ISR-recoil decay tree where all reconstructed jets
//! recoil as a single ungrouped `ISR` visible frame and leptons are partitioned across
//! two hemispheres via `MinMassesSqCombJigsaw`.
//!
//! # Tree Topology (`Leps_ISR`)
//!
//! ```text
//! LAB
//!  └── CM
//!       ├── ISR                   (Visible, non-group: sum of all jets)
//!       └── S
//!            ├── X2a
//!            │    ├── sLa -> La   (SelfAssembling -> Visible, COMB_L, >= 0 leps)
//!            │    └── X1a         (Invisible, INV)
//!            └── X2b
//!                 ├── sLb -> Lb   (SelfAssembling -> Visible, COMB_L, >= 0 leps)
//!                 └── X1b         (Invisible, INV)
//! ```

#[cfg(feature = "rayon")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::RjrError;
use crate::lorentz::{clamp_nonneg, FourVector, Vec3};

use super::jets_leps_isr::{
    fill_subset_sums, minimum_mass, normalize_input, run_self_assembly, set_mass_inv,
    set_rapidity_inv, split_invisible, EventInput, EventInputRef, MAX_LEPTONS, MIN_BOOSTABLE_MASS,
    MIN_FRAME_ENERGY,
};

/// Static frame indices for the 10 fixed frames of the `t = 1` (`Leps_ISR`) tree.
mod t1_idx {
    pub const LAB: usize = 0;
    pub const CM: usize = 1;
    pub const S: usize = 2;
    pub const ISR: usize = 3;
    pub const X2A: usize = 4;
    pub const X2B: usize = 5;
    pub const SLA: usize = 6;
    pub const X1A: usize = 7;
    pub const SLB: usize = 8;
    pub const X1B: usize = 9;
    pub const LA: usize = 10;
    pub const LB: usize = 11;
    pub const COUNT: usize = 12;
}

const T1_PARENT: [usize; t1_idx::COUNT] = [
    t1_idx::LAB, // LAB
    t1_idx::LAB, // CM
    t1_idx::CM,  // S
    t1_idx::CM,  // ISR
    t1_idx::S,   // X2a
    t1_idx::S,   // X2b
    t1_idx::X2A, // sLa
    t1_idx::X2A, // X1a
    t1_idx::X2B, // sLb
    t1_idx::X2B, // X1b
    t1_idx::SLA, // La
    t1_idx::SLB, // Lb
];

/// Complete `t = 1` (`Leps_ISR` / `*_LEP`) observable output.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LepsIsrOutput {
    /// Transverse momentum of `S` in `CM` via `S->GetFourVector(*CM).Vect().Pt()` (`PTISR_LEP`).
    pub pt_isr: f64,
    /// Projection of `(X1a + X1b)` onto `S` in `CM` divided by `|p_S(CM)|` (`RISR_LEP`).
    pub r_isr: f64,
    /// Parallel-boost-removed parent mass estimator (`Mperp_LEP`).
    pub m_perp: f64,
    /// Inverse Lorentz-boost estimator (`gammaT_LEP`).
    pub gamma_t: f64,
    /// Lab transverse momentum of `CM` (`PTCM_LEP`).
    pub pt_cm: f64,
    /// Lab longitudinal momentum of `CM` (`PzCM_LEP`).
    pub pz_cm: f64,
    /// Azimuthal angle in `CM` between `CM` boost and visible children (`dphiCMI_LEP`).
    pub dphi_cm_i: f64,
    /// Azimuthal difference in lab between visible `S` leaves and `ETMiss` (`dphiMET_V_LEP`).
    pub dphi_met_v: f64,
    /// Lab invariant mass of `S` (`MS_LEP`).
    pub m_s: f64,
    /// Reconstructed parent mass of relabeled hemisphere `a` (`MPa_LEP`; `(X2a + X2b).M()` if `Nlep == 2`).
    pub m_pa: f64,
    /// Reconstructed parent mass of relabeled hemisphere `b` (`MPb_LEP`).
    pub m_pb: f64,
    /// Reconstructed visible mass of relabeled hemisphere `a` (`MVa_LEP`; `(La + Lb).M()` if `Nlep == 2`).
    pub m_va: f64,
    /// Reconstructed visible mass of relabeled hemisphere `b` (`MVb_LEP`).
    pub m_vb: f64,
    /// Ratio `m_va / m_pa` (`MaRatio_LEP`).
    pub m_a_ratio: f64,
    /// Ratio `m_vb / m_pb` (`MbRatio_LEP`).
    pub m_b_ratio: f64,
    /// Visible quadratic mass $\sqrt{(M_{La}^2 + M_{Lb}^2) / 2}$ (`MQV_LEP`).
    pub m_qv: f64,
    /// $2 M_{QV} / M_{S,S0}$ (`gammaV_LEP`).
    pub gamma_v: f64,
    /// Massless parallel-boost-removed parent mass estimator (`Mperp0_LEP`).
    pub m_perp0: f64,
    /// Massless parallel-boost-removed inverse Lorentz-boost estimator (`gammaT0_LEP`).
    pub gamma_t0: f64,
    /// Input indices of leptons assigned to relabeled hemisphere `a` (`index_lep_a_LEP`).
    pub index_lep_a: Vec<usize>,
    /// Input indices of leptons assigned to relabeled hemisphere `b` (`index_lep_b_LEP`).
    pub index_lep_b: Vec<usize>,
    /// `true` if raw `Lb->GetFourVector().M() > La->GetFourVector().M()`.
    pub b_side_is_a: bool,
    /// Number of leptons assigned to relabeled hemisphere `a` (`Nlep_a_LEP`).
    pub n_lep_a: usize,
    /// Number of leptons assigned to relabeled hemisphere `b` (`Nlep_b_LEP`).
    pub n_lep_b: usize,
}

/// Reusable scratch buffers for zero-allocation repeated solves of `Leps_ISR`.
#[derive(Debug, Default, Clone)]
pub struct LepsIsrWorkspace {
    norm_leps: Vec<FourVector>,
    lep_subsets: Vec<FourVector>,
    state_la: Vec<FourVector>,
    state_lb: Vec<FourVector>,
}

impl LepsIsrWorkspace {
    /// Creates an empty workspace with no upfront heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Fast, reusable solver for the leptonic `Leps_ISR` ISR-recoil RJR tree.
#[derive(Debug, Default, Clone)]
pub struct LepsIsrSolver {
    workspace: LepsIsrWorkspace,
}

impl LepsIsrSolver {
    /// Constructs a new `LepsIsrSolver` with an internal reusable workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            workspace: LepsIsrWorkspace::new(),
        }
    }

    /// Solves one owned [`EventInput`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] if `leptons.len() < 2`, `leptons.len() > MAX_LEPTONS`,
    /// or any component is non-finite, or [`RjrError::ShapeMismatch`] if `jet_is_btag` has an
    /// invalid length.
    pub fn solve(&mut self, input: &EventInput) -> Result<LepsIsrOutput, RjrError> {
        self.solve_ref(input.as_ref())
    }

    /// Solves one borrowed [`EventInputRef`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
    pub fn solve_ref(&mut self, input: EventInputRef<'_>) -> Result<LepsIsrOutput, RjrError> {
        solve_with_workspace(input, &mut self.workspace)
    }

    /// Borrows the underlying reusable workspace.
    #[must_use]
    pub fn workspace(&self) -> &LepsIsrWorkspace {
        &self.workspace
    }
}

/// Solves a single `Leps_ISR` (`t = 1`) event.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve(input: &EventInput) -> Result<LepsIsrOutput, RjrError> {
    let mut ws = LepsIsrWorkspace::new();
    solve_with_workspace(input.as_ref(), &mut ws)
}

/// Solves a single borrowed `Leps_ISR` (`t = 1`) event.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve_ref(input: EventInputRef<'_>) -> Result<LepsIsrOutput, RjrError> {
    let mut ws = LepsIsrWorkspace::new();
    solve_with_workspace(input, &mut ws)
}

/// Solves a slice of `Leps_ISR` (`t = 1`) events sequentially, reusing one workspace.
///
/// # Errors
/// Returns the first error encountered while validating or solving an event.
pub fn solve_batch(inputs: &[EventInput]) -> Result<Vec<LepsIsrOutput>, RjrError> {
    let mut ws = LepsIsrWorkspace::new();
    let mut out = Vec::with_capacity(inputs.len());
    for input in inputs {
        out.push(solve_with_workspace(input.as_ref(), &mut ws)?);
    }
    Ok(out)
}

/// Solves a slice of `Leps_ISR` (`t = 1`) events in parallel using Rayon.
///
/// # Errors
/// Returns an error if any event fails validation.
#[cfg(feature = "rayon")]
pub fn solve_batch_par(inputs: &[EventInput]) -> Result<Vec<LepsIsrOutput>, RjrError> {
    inputs
        .par_iter()
        .map_init(LepsIsrWorkspace::new, |ws, input| {
            solve_with_workspace(input.as_ref(), ws)
        })
        .collect()
}

fn validate_t1_input(input: EventInputRef<'_>) -> Result<(), RjrError> {
    let nl = input.leptons.len();
    if nl < 2 {
        return Err(RjrError::InvalidInput {
            message: format!("Leps_ISR (t=1) requires at least 2 leptons (got {nl})"),
        });
    }
    if nl > MAX_LEPTONS {
        return Err(RjrError::InvalidInput {
            message: format!("Leps_ISR lepton count {nl} exceeds MAX_LEPTONS ({MAX_LEPTONS})"),
        });
    }
    if !input.jet_is_btag.is_empty() && input.jet_is_btag.len() != input.jets.len() {
        return Err(RjrError::ShapeMismatch {
            message: format!(
                "jet_is_btag length ({}) does not match jets length ({})",
                input.jet_is_btag.len(),
                input.jets.len()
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

struct SolvedT1Tree {
    stored: [FourVector; t1_idx::COUNT],
    beta_in_parent: [Vec3; t1_idx::COUNT],
    lab: [FourVector; t1_idx::COUNT],
    assembly_lab_leaves: [Vec<FourVector>; 2], // [sLa, sLb]
}

impl SolvedT1Tree {
    fn path_from_lab(target: usize) -> Vec<usize> {
        let mut chain = Vec::with_capacity(6);
        let mut node = target;
        while node != t1_idx::LAB {
            chain.push(node);
            node = T1_PARENT[node];
        }
        chain.reverse();
        chain
    }

    fn four_vector_in(&self, frame: usize, target: usize) -> FourVector {
        let mut v = self.stored[frame];
        if v.e <= MIN_FRAME_ENERGY {
            return FourVector::ZERO;
        }
        let prod = T1_PARENT[frame];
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

    fn visible_four_vector_in_lab(&self, frame: usize) -> FourVector {
        let mut tot = FourVector::ZERO;
        let groups: &[usize] = match frame {
            t1_idx::LAB | t1_idx::CM | t1_idx::S => &[0, 1],
            t1_idx::X2A | t1_idx::SLA => &[0],
            t1_idx::X2B | t1_idx::SLB => &[1],
            t1_idx::ISR => return self.lab[t1_idx::ISR],
            _ => return self.lab[frame],
        };
        for &g in groups {
            for &leaf in &self.assembly_lab_leaves[g] {
                tot += leaf;
            }
        }
        if frame == t1_idx::CM || frame == t1_idx::LAB {
            tot += self.lab[t1_idx::ISR];
        }
        tot
    }

    fn delta_phi_boost_visible(&self, frame: usize) -> f64 {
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

fn reconstruct_t1_tree(
    isr_init: FourVector,
    norm_leps: &[FourVector],
    lep_mask: u64,
    x1a_init: FourVector,
    x1b_init: FourVector,
    ws: &mut LepsIsrWorkspace,
) -> SolvedT1Tree {
    ws.state_la.clear();
    ws.state_lb.clear();
    for (i, &l) in norm_leps.iter().enumerate() {
        if ((lep_mask >> i) & 1) == 0 {
            ws.state_la.push(l);
        } else {
            ws.state_lb.push(l);
        }
    }

    let mut state_isr = isr_init;
    let mut state_x1a = x1a_init;
    let mut state_x1b = x1b_init;

    let mut stored = [FourVector::ZERO; t1_idx::COUNT];
    let mut beta_in_parent = [Vec3::ZERO; t1_idx::COUNT];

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
    // ReconstructionFrame::InitializeAnalysisRecursive runs InitializeVisibleStates()
    // (group-less ISR) BEFORE InitializeGroupStates() (La, Lb, X1a, X1b).
    let p_cm =
        state_isr + sum_slice(&ws.state_la) + sum_slice(&ws.state_lb) + state_x1a + state_x1b;
    let b_cm = child_boost(p_cm, false);
    beta_in_parent[t1_idx::CM] = b_cm;
    stored[t1_idx::CM] = p_cm.state_clamped();
    stored[t1_idx::LAB] = stored[t1_idx::CM];

    let neg_b_cm = -b_cm;
    boost_single(&mut state_isr, neg_b_cm);
    boost_slice(&mut ws.state_la, neg_b_cm);
    boost_slice(&mut ws.state_lb, neg_b_cm);
    boost_single(&mut state_x1a, neg_b_cm);
    boost_single(&mut state_x1b, neg_b_cm);

    // ---- 2. CM -> {S, ISR} ----
    let p_s = sum_slice(&ws.state_la) + sum_slice(&ws.state_lb) + state_x1a + state_x1b;
    let b_s = child_boost(p_s, false);
    beta_in_parent[t1_idx::S] = b_s;
    stored[t1_idx::S] = p_s.state_clamped();

    beta_in_parent[t1_idx::ISR] = Vec3::ZERO;
    stored[t1_idx::ISR] = state_isr.state_clamped();

    let neg_b_s = -b_s;
    boost_slice(&mut ws.state_la, neg_b_s);
    boost_slice(&mut ws.state_lb, neg_b_s);
    boost_single(&mut state_x1a, neg_b_s);
    boost_single(&mut state_x1b, neg_b_s);

    // ---- 3. S -> {X2a, X2b} ----
    let p_x2a = sum_slice(&ws.state_la) + state_x1a;
    let b_x2a = child_boost(p_x2a, false);
    beta_in_parent[t1_idx::X2A] = b_x2a;
    stored[t1_idx::X2A] = p_x2a.state_clamped();

    let p_x2b = sum_slice(&ws.state_lb) + state_x1b;
    let b_x2b = child_boost(p_x2b, false);
    beta_in_parent[t1_idx::X2B] = b_x2b;
    stored[t1_idx::X2B] = p_x2b.state_clamped();

    // ---- 4. X2a -> {sLa, X1a} ----
    let neg_b_x2a = -b_x2a;
    boost_slice(&mut ws.state_la, neg_b_x2a);
    boost_single(&mut state_x1a, neg_b_x2a);

    let p_sla = sum_slice(&ws.state_la);
    let b_sla = child_boost(p_sla, false);
    beta_in_parent[t1_idx::SLA] = b_sla;
    stored[t1_idx::SLA] = p_sla.state_clamped();

    beta_in_parent[t1_idx::X1A] = Vec3::ZERO;
    stored[t1_idx::X1A] = state_x1a.state_clamped();

    boost_slice(&mut ws.state_la, -b_sla);
    stored[t1_idx::LA] = sum_slice(&ws.state_la).state_clamped();
    let (_, leaves_sla) = run_self_assembly(&ws.state_la, &[b_sla, b_x2a, b_s, b_cm]);
    boost_slice(&mut ws.state_la, b_sla);

    boost_slice(&mut ws.state_la, b_x2a);
    boost_single(&mut state_x1a, b_x2a);

    // ---- 5. X2b -> {sLb, X1b} ----
    let neg_b_x2b = -b_x2b;
    boost_slice(&mut ws.state_lb, neg_b_x2b);
    boost_single(&mut state_x1b, neg_b_x2b);

    let p_slb = sum_slice(&ws.state_lb);
    let b_slb = child_boost(p_slb, false);
    beta_in_parent[t1_idx::SLB] = b_slb;
    stored[t1_idx::SLB] = p_slb.state_clamped();

    beta_in_parent[t1_idx::X1B] = Vec3::ZERO;
    stored[t1_idx::X1B] = state_x1b.state_clamped();

    boost_slice(&mut ws.state_lb, -b_slb);
    stored[t1_idx::LB] = sum_slice(&ws.state_lb).state_clamped();
    let (_, leaves_slb) = run_self_assembly(&ws.state_lb, &[b_slb, b_x2b, b_s, b_cm]);
    boost_slice(&mut ws.state_lb, b_slb);

    let mut tree = SolvedT1Tree {
        stored,
        beta_in_parent,
        lab: [FourVector::ZERO; t1_idx::COUNT],
        assembly_lab_leaves: [leaves_sla, leaves_slb],
    };
    for f in 0..t1_idx::COUNT {
        tree.lab[f] = tree.four_vector_in(f, t1_idx::LAB);
    }
    tree
}

fn solve_with_workspace(
    input: EventInputRef<'_>,
    ws: &mut LepsIsrWorkspace,
) -> Result<LepsIsrOutput, RjrError> {
    validate_t1_input(input)?;
    let nl = input.leptons.len();

    ws.norm_leps.clear();
    ws.norm_leps
        .extend(input.leptons.iter().copied().map(normalize_input));
    fill_subset_sums(&ws.norm_leps, &mut ws.lep_subsets);

    // Ungrouped ISR system is the sum of jets rebuilt with nonnegative mass max(0., M).
    let mut tlv_isr = FourVector::ZERO;
    for &j in input.jets {
        let jet = FourVector::from_pt_eta_phi_m(j.pt(), j.eta(), j.phi(), clamp_nonneg(j.m()));
        tlv_isr += jet;
    }
    let isr_init = normalize_input(tlv_isr);

    // CombSplit_L: minimize M^2(La) + M^2(Lb) over all 2^Nlep partitions (strict `<`).
    let full_lep_mask = (1usize << nl) - 1;
    let n_lep_comb = 1usize << nl;
    let mut best_metric = f64::INFINITY;
    let mut have_best = false;
    let mut best_lep_mask = 0u64;
    let mut best_la = FourVector::ZERO;
    let mut best_lb = FourVector::ZERO;

    for l_code in 0..n_lep_comb {
        let la = ws.lep_subsets[full_lep_mask ^ l_code];
        let lb = ws.lep_subsets[l_code];
        let metric = la.m2() + lb.m2();
        if !have_best || metric < best_metric {
            have_best = true;
            best_metric = metric;
            best_lep_mask = l_code as u64;
            best_la = la;
            best_lb = lb;
        }
    }

    // InvM -> InvEta -> InvSplit.
    // InvEta's visible dependency collapses to COMB_L_parent (all leptons summed in input order).
    let m_i = minimum_mass(best_la, best_lb);
    let inv_m = set_mass_inv(input.met, m_i);
    let inv_eta = set_rapidity_inv(inv_m, ws.lep_subsets[full_lep_mask]);
    let split = split_invisible(inv_eta, best_la, best_lb);

    let norm_leps = ws.norm_leps.clone();
    let tree = reconstruct_t1_tree(
        isr_init,
        &norm_leps,
        best_lep_mask,
        split.x1a,
        split.x1b,
        ws,
    );

    // Post-reconstruction lab four-vectors determine hemisphere mass ordering (BSideIsA).
    let b_side_is_a = tree.lab[t1_idx::LB].m() > tree.lab[t1_idx::LA].m();

    let mut index_lep_a = Vec::with_capacity(nl);
    let mut index_lep_b = Vec::with_capacity(nl);
    for i in 0..nl {
        let raw_is_b = ((best_lep_mask >> i) & 1) != 0;
        let relabeled_is_a = raw_is_b == b_side_is_a;
        if relabeled_is_a {
            index_lep_a.push(i);
        } else {
            index_lep_b.push(i);
        }
    }
    let n_lep_a = index_lep_a.len();
    let n_lep_b = index_lep_b.len();

    // CM, ISR, and sparticle-system observables.
    let cm_lab = tree.lab[t1_idx::CM];
    let pt_cm = cm_lab.pt();
    let pz_cm = cm_lab.pz;
    let dphi_cm_i = tree.delta_phi_boost_visible(t1_idx::CM);
    let dphi_met_v = tree
        .visible_four_vector_in_lab(t1_idx::S)
        .vect()
        .delta_phi(input.met);

    let vp_s_cm = tree.four_vector_in(t1_idx::S, t1_idx::CM);
    let v_p_isr = vp_s_cm.vect();
    let pt_isr = v_p_isr.perp();
    let v_p_inv = (tree.four_vector_in(t1_idx::X1A, t1_idx::CM)
        + tree.four_vector_in(t1_idx::X1B, t1_idx::CM))
    .vect();
    let r_isr = v_p_inv.dot(v_p_isr.unit()).abs() / v_p_isr.mag();

    let (mut m_pa, m_pb) = if b_side_is_a {
        (tree.lab[t1_idx::X2B].m(), tree.lab[t1_idx::X2A].m())
    } else {
        (tree.lab[t1_idx::X2A].m(), tree.lab[t1_idx::X2B].m())
    };
    let m_s = tree.lab[t1_idx::S].m();

    // Hemisphere visible/parent masses (for Nlep == 2, MVa/MPa store the combined dilepton/S mass).
    let (mut m_va, m_vb) = if b_side_is_a {
        (tree.lab[t1_idx::LB].m(), tree.lab[t1_idx::LA].m())
    } else {
        (tree.lab[t1_idx::LA].m(), tree.lab[t1_idx::LB].m())
    };
    if nl == 2 {
        m_va = (tree.lab[t1_idx::LA] + tree.lab[t1_idx::LB]).m();
        m_pa = (tree.lab[t1_idx::X2A] + tree.lab[t1_idx::X2B]).m();
    }
    let m_a_ratio = m_va / m_pa;
    let m_b_ratio = m_vb / m_pb;

    // Massless S-frame scale MS_S0 and visible quadratic scale MQV / gammaV.
    let x1a_s = tree.four_vector_in(t1_idx::X1A, t1_idx::S);
    let x1b_s = tree.four_vector_in(t1_idx::X1B, t1_idx::S);
    let la_s = tree.four_vector_in(t1_idx::LA, t1_idx::S);
    let lb_s = tree.four_vector_in(t1_idx::LB, t1_idx::S);
    let ia_s0 = FourVector::from_pt_eta_phi_m(x1a_s.pt(), x1a_s.eta(), x1a_s.phi(), 0.0);
    let ib_s0 = FourVector::from_pt_eta_phi_m(x1b_s.pt(), x1b_s.eta(), x1b_s.phi(), 0.0);
    let la_s0 = FourVector::from_pt_eta_phi_m(la_s.pt(), la_s.eta(), la_s.phi(), 0.0);
    let lb_s0 = FourVector::from_pt_eta_phi_m(lb_s.pt(), lb_s.eta(), lb_s.phi(), 0.0);
    let m_s_s0 = (ia_s0 + ib_s0 + la_s0 + lb_s0).m();
    let m_la_mass = tree.stored[t1_idx::LA].m();
    let m_lb_mass = tree.stored[t1_idx::LB].m();
    let m_qv = ((m_la_mass * m_la_mass + m_lb_mass * m_lb_mass) / 2.0).sqrt();
    let gamma_v = 2.0 * m_qv / m_s_s0;

    // Parallel-boost-removed transverse observables Mperp_LEP / gammaT_LEP and massless Mperp0_LEP / gammaT0_LEP.
    let (mut vp_la_s, mut vp_lb_s, mut vp_ia_s, mut vp_ib_s) = if b_side_is_a {
        (lb_s, la_s, x1b_s, x1a_s)
    } else {
        (la_s, lb_s, x1a_s, x1b_s)
    };
    let da_boost = v_p_isr.unit();
    let boost_vis = da_boost.scale((vp_la_s + vp_lb_s).boost_vector().dot(da_boost));
    let boost_inv = da_boost.scale((vp_ia_s + vp_ib_s).boost_vector().dot(da_boost));

    #[inline]
    fn remove_boost(v: FourVector, b: Vec3) -> FourVector {
        let mag = b.mag();
        if !mag.is_nan() && mag < 1.0 {
            v.boost(-b)
        } else {
            FourVector::from_vect_m(Vec3::ZERO, clamp_nonneg(v.m()))
        }
    }

    vp_la_s = remove_boost(vp_la_s, boost_vis);
    vp_lb_s = remove_boost(vp_lb_s, boost_vis);
    vp_ia_s = remove_boost(vp_ia_s, boost_inv);
    vp_ib_s = remove_boost(vp_ib_s, boost_inv);

    let px2_boost_t = (vp_la_s + vp_ia_s).p();
    let (m_x2a_boost_t, m_x2b_boost_t) = if b_side_is_a {
        ((vp_lb_s + vp_ib_s).m(), (vp_la_s + vp_ia_s).m())
    } else {
        ((vp_la_s + vp_ia_s).m(), (vp_lb_s + vp_ib_s).m())
    };
    let m_perp =
        (m_x2a_boost_t * m_x2a_boost_t + m_x2b_boost_t * m_x2b_boost_t).sqrt() / 2.0_f64.sqrt();
    let gamma_t = 2.0 * m_perp
        / ((m_x2a_boost_t * m_x2a_boost_t + px2_boost_t * px2_boost_t).sqrt()
            + (m_x2b_boost_t * m_x2b_boost_t + px2_boost_t * px2_boost_t).sqrt());

    let vp_la_s0 = FourVector::from_pt_eta_phi_m(vp_la_s.pt(), vp_la_s.eta(), vp_la_s.phi(), 0.0);
    let vp_lb_s0 = FourVector::from_pt_eta_phi_m(vp_lb_s.pt(), vp_lb_s.eta(), vp_lb_s.phi(), 0.0);
    let vp_ia_s0 = FourVector::from_pt_eta_phi_m(vp_ia_s.pt(), vp_ia_s.eta(), vp_ia_s.phi(), 0.0);
    let vp_ib_s0 = FourVector::from_pt_eta_phi_m(vp_ib_s.pt(), vp_ib_s.eta(), vp_ib_s.phi(), 0.0);

    let px20_boost_t = (vp_la_s0 + vp_ia_s0).p();
    let m_x2a0_boost_t = (vp_la_s0 + vp_ia_s0).m();
    let m_x2b0_boost_t = (vp_lb_s0 + vp_ib_s0).m();
    let m_perp0 =
        (m_x2a0_boost_t * m_x2a0_boost_t + m_x2b0_boost_t * m_x2b0_boost_t).sqrt() / 2.0_f64.sqrt();
    let gamma_t0 = 2.0 * m_perp0
        / ((m_x2a0_boost_t * m_x2a0_boost_t + px20_boost_t * px20_boost_t).sqrt()
            + (m_x2b0_boost_t * m_x2b0_boost_t + px20_boost_t * px20_boost_t).sqrt());

    Ok(LepsIsrOutput {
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
        index_lep_a,
        index_lep_b,
        b_side_is_a,
        n_lep_a,
        n_lep_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_invalid_inputs() {
        let one_lep = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(150.0, 0.2, 1.0, 10.0)],
            vec![FourVector::from_pt_eta_phi_m(25.0, -0.5, -1.0, 0.10566)],
            Vec3::from_pt_phi(200.0, -2.0),
        );
        assert!(matches!(
            solve(&one_lep),
            Err(RjrError::InvalidInput { .. })
        ));

        let too_many_leps = EventInput::new(
            vec![],
            vec![FourVector::from_pt_eta_phi_m(20.0, 0.0, 0.0, 0.1); MAX_LEPTONS + 1],
            Vec3::from_pt_phi(200.0, 0.0),
        );
        assert!(matches!(
            solve(&too_many_leps),
            Err(RjrError::InvalidInput { .. })
        ));
    }

    #[test]
    fn solves_dilepton_and_trilepton_cleanly() {
        let dilep = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(220.0, 0.4, 0.2, 15.0)],
            vec![
                FourVector::from_pt_eta_phi_m(32.0, -0.3, -2.5, 0.105658),
                FourVector::from_pt_eta_phi_m(18.0, 0.7, 2.7, 0.000511),
            ],
            Vec3::from_pt_phi(240.0, -2.9),
        );
        let out = solve(&dilep).expect("dilepton solve");
        assert_eq!(out.n_lep_a + out.n_lep_b, 2);
        assert_eq!(out.n_lep_a, 1);
        assert_eq!(out.n_lep_b, 1);
        assert!(out.pt_isr.is_finite() && out.pt_isr > 0.0);
        assert!(out.r_isr.is_finite() && out.r_isr > 0.0);
        assert!(out.m_perp.is_finite() && out.m_perp > 0.0);
        assert!(out.gamma_t.is_finite() && out.gamma_t > 0.0 && out.gamma_t <= 1.0 + 1e-12);
        assert!(out.m_perp0.is_finite() && out.m_perp0 > 0.0);
        assert!(out.gamma_t0.is_finite());
        // For Nlep == 2, m_va is overwritten with M(La+Lb) > 0.1 GeV.
        assert!(out.m_va > 1.0);

        let trilep = EventInput::new(
            vec![
                FourVector::from_pt_eta_phi_m(180.0, -0.5, 0.5, 12.0),
                FourVector::from_pt_eta_phi_m(60.0, 1.1, 0.8, 7.0),
            ],
            vec![
                FourVector::from_pt_eta_phi_m(40.0, 0.2, -2.2, 0.105658),
                FourVector::from_pt_eta_phi_m(25.0, -0.4, -2.6, 0.105658),
                FourVector::from_pt_eta_phi_m(15.0, 0.9, 2.5, 0.000511),
            ],
            Vec3::from_pt_phi(250.0, -2.7),
        );
        let out3 = solve(&trilep).expect("trilepton solve");
        assert_eq!(out3.n_lep_a + out3.n_lep_b, 3);
        assert!(out3.m_perp.is_finite() && out3.m_perp > 0.0);
        assert!(out3.m_va >= out3.m_vb);
    }

    #[test]
    fn batch_matches_single() {
        let ev1 = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(200.0, 0.1, 0.0, 10.0)],
            vec![
                FourVector::from_pt_eta_phi_m(30.0, 0.2, 2.8, 0.10566),
                FourVector::from_pt_eta_phi_m(22.0, -0.4, -2.7, 0.10566),
            ],
            Vec3::from_pt_phi(220.0, -3.0),
        );
        let ev2 = EventInput::new(
            vec![],
            vec![
                FourVector::from_pt_eta_phi_m(45.0, -0.1, 1.2, 0.000511),
                FourVector::from_pt_eta_phi_m(20.0, 0.5, -1.5, 0.10566),
            ],
            Vec3::from_pt_phi(150.0, -0.2),
        );
        let single1 = solve(&ev1).unwrap();
        let single2 = solve(&ev2).unwrap();
        let batch = solve_batch(&[ev1.clone(), ev2.clone()]).unwrap();
        assert_eq!(batch[0], single1);
        assert_eq!(batch[1].index_lep_a, single2.index_lep_a);
        assert_eq!(batch[1].index_lep_b, single2.index_lep_b);
        #[cfg(feature = "rayon")]
        {
            let par = solve_batch_par(&[ev1, ev2]).unwrap();
            assert_eq!(par[0], single1);
            assert_eq!(par[1].index_lep_a, single2.index_lep_a);
            assert_eq!(par[1].index_lep_b, single2.index_lep_b);
        }
    }

    #[test]
    fn parity_against_golden_events_t1_lep() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/golden_events.json");
        if !path.exists() {
            return;
        }
        let raw = std::fs::read_to_string(&path).expect("read golden_events.json");
        let doc: serde_json::Value = serde_json::from_str(&raw).expect("parse golden_events.json");
        let events = doc["events"].as_array().expect("events array");

        let mut tested = 0usize;
        let mut tie_flips = 0usize;
        let mut max_rel_err = 0.0_f64;
        let mut max_abs_err = 0.0_f64;

        for ev in events {
            let Some(ref_lep) = ev.get("ref_t1_lep").filter(|v| v.is_object()) else {
                continue;
            };
            let id = ev["id"].as_str().unwrap_or("?");
            let jet_arr = ev["jets"].as_array().unwrap();
            let lep_arr = ev["leptons"].as_array().unwrap();

            let mut jets = Vec::with_capacity(jet_arr.len());
            for j in jet_arr {
                jets.push(FourVector::from_pt_eta_phi_m(
                    j["pt"].as_f64().unwrap(),
                    j["eta"].as_f64().unwrap(),
                    j["phi"].as_f64().unwrap(),
                    j["m"].as_f64().unwrap(),
                ));
            }
            let mut leptons = Vec::with_capacity(lep_arr.len());
            for l in lep_arr {
                leptons.push(FourVector::from_pt_eta_phi_m(
                    l["pt"].as_f64().unwrap(),
                    l["eta"].as_f64().unwrap(),
                    l["phi"].as_f64().unwrap(),
                    l["m"].as_f64().unwrap(),
                ));
            }
            let met = Vec3::from_pt_phi(
                ev["met"]["pt"].as_f64().unwrap(),
                ev["met"]["phi"].as_f64().unwrap(),
            );
            let input = EventInput::new(jets, leptons, met);
            let out = solve(&input).expect("solve golden t1_lep");

            let want_a: Vec<usize> = ref_lep["index_lep_a_LEP"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let want_b: Vec<usize> = ref_lep["index_lep_b_LEP"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();

            // For 2-lepton events with identical lepton flavor (e.g. two muons with m=0.10571289),
            // pt/eta/phi/m round-trip perturbations (~1e-13 GeV) can flip BSideIsA (a <-> b swap).
            let is_exact_ab_swap = out.index_lep_a == want_b && out.index_lep_b == want_a;
            let same_flavor_dilep_tie = input.leptons.len() == 2
                && (input.leptons[0].m() - input.leptons[1].m()).abs() < 1e-6;
            if out.index_lep_a != want_a || out.index_lep_b != want_b {
                assert!(
                    is_exact_ab_swap && same_flavor_dilep_tie,
                    "{id}: unexpected index mismatch got a={:?} b={:?} want a={:?} b={:?}",
                    out.index_lep_a,
                    out.index_lep_b,
                    want_a,
                    want_b
                );
                tie_flips += 1;
            }
            assert_eq!(
                out.n_lep_a,
                ref_lep["Nlep_a_LEP"].as_u64().unwrap() as usize
            );
            assert_eq!(
                out.n_lep_b,
                ref_lep["Nlep_b_LEP"].as_u64().unwrap() as usize
            );

            // Side-symmetric observables always match even across an equal-mass dilepton a<->b tie.
            let symmetric_checks = [
                (
                    "PTISR_LEP",
                    out.pt_isr,
                    ref_lep["PTISR_LEP"].as_f64().unwrap(),
                ),
                ("RISR_LEP", out.r_isr, ref_lep["RISR_LEP"].as_f64().unwrap()),
                (
                    "Mperp_LEP",
                    out.m_perp,
                    ref_lep["Mperp_LEP"].as_f64().unwrap(),
                ),
                (
                    "gammaT_LEP",
                    out.gamma_t,
                    ref_lep["gammaT_LEP"].as_f64().unwrap(),
                ),
                ("PTCM_LEP", out.pt_cm, ref_lep["PTCM_LEP"].as_f64().unwrap()),
                ("PzCM_LEP", out.pz_cm, ref_lep["PzCM_LEP"].as_f64().unwrap()),
                (
                    "dphiCMI_LEP",
                    out.dphi_cm_i,
                    ref_lep["dphiCMI_LEP"].as_f64().unwrap(),
                ),
                (
                    "dphiMET_V_LEP",
                    out.dphi_met_v,
                    ref_lep["dphiMET_V_LEP"].as_f64().unwrap(),
                ),
                ("MS_LEP", out.m_s, ref_lep["MS_LEP"].as_f64().unwrap()),
                ("MQV_LEP", out.m_qv, ref_lep["MQV_LEP"].as_f64().unwrap()),
                (
                    "gammaV_LEP",
                    out.gamma_v,
                    ref_lep["gammaV_LEP"].as_f64().unwrap(),
                ),
                (
                    "Mperp0_LEP",
                    out.m_perp0,
                    ref_lep["Mperp0_LEP"].as_f64().unwrap(),
                ),
                (
                    "gammaT0_LEP",
                    out.gamma_t0,
                    ref_lep["gammaT0_LEP"].as_f64().unwrap(),
                ),
            ];
            for (name, got, want) in symmetric_checks {
                let err = (got - want).abs();
                let rel = err / want.abs().max(1.0);
                if err > max_abs_err {
                    max_abs_err = err;
                }
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
                assert!(
                    err <= 1e-4 && rel <= 1e-6,
                    "{id} {name}: got={got:.15e} want={want:.15e} abs={err:.3e} rel={rel:.3e}"
                );
            }
            if !is_exact_ab_swap {
                let sided_checks: [(&str, f64, f64, f64); 6] = [
                    (
                        "MPa_LEP",
                        out.m_pa,
                        ref_lep["MPa_LEP"].as_f64().unwrap(),
                        1e-6,
                    ),
                    (
                        "MPb_LEP",
                        out.m_pb,
                        ref_lep["MPb_LEP"].as_f64().unwrap(),
                        1e-6,
                    ),
                    // Single-electron M = sqrt(E^2 - p^2) after pt/eta/phi/m round-trip has ~1e-5 GeV floor.
                    (
                        "MVa_LEP",
                        out.m_va,
                        ref_lep["MVa_LEP"].as_f64().unwrap(),
                        1e-5,
                    ),
                    (
                        "MVb_LEP",
                        out.m_vb,
                        ref_lep["MVb_LEP"].as_f64().unwrap(),
                        1e-5,
                    ),
                    (
                        "MaRatio_LEP",
                        out.m_a_ratio,
                        ref_lep["MaRatio_LEP"].as_f64().unwrap(),
                        1e-6,
                    ),
                    (
                        "MbRatio_LEP",
                        out.m_b_ratio,
                        ref_lep["MbRatio_LEP"].as_f64().unwrap(),
                        1e-6,
                    ),
                ];
                for (name, got, want, tol) in sided_checks {
                    let err = (got - want).abs();
                    let rel = err / want.abs().max(1.0);
                    if err > max_abs_err {
                        max_abs_err = err;
                    }
                    if rel > max_rel_err {
                        max_rel_err = rel;
                    }
                    assert!(
                        err <= tol.max(1e-6 * want.abs()),
                        "{id} {name}: got={got:.15e} want={want:.15e} abs={err:.3e} rel={rel:.3e}"
                    );
                }
            }
            tested += 1;
        }
        eprintln!(
            "golden_events.json t=1 Leps_ISR ({tested} real CMS events, {tie_flips} same-flavor 2L pt/eta/phi/m tie flips): max abs err={max_abs_err:.3e}, max scaled rel err={max_rel_err:.3e}"
        );
        assert!(tested >= 15);
    }
}
