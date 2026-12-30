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

use crate::error::RjrError;
use crate::kernels::split_invisible_2body;
use crate::lorentz::{clamp_nonneg, FourVector};

use super::jets_leps_isr::{
    massless, perp_mass_and_gamma, quadratic_mean, recoil_fraction, remove_boost, EventInput,
    EventInputRef, ObjectSide, DEFAULT_MAX_TRIALS, MAX_LEPTONS,
};
use super::search::{validate_components, Partition, SearchTables};
use super::tree::frame_idx::{CM, ISR, LA, LB, S, X1A, X1B, X2A, X2B};
use super::tree::SolvedTree;

observables! {
    /// Complete `t = 1` (`Leps_ISR` / `*_LEP`) observable output.
    ///
    /// Note that certain ratio or mass-scale observables (such as `r_isr`, `m_a_ratio`,
    /// `m_b_ratio`, `m_qv`, `gamma_v`, `gamma_t`, `gamma_t0`) can legitimately be `NaN`
    /// or non-finite on degenerate physical kinematics (for example, zero recoil momentum
    /// or zero denominator mass). Call [`Self::all_finite`] to check whether every
    /// floating-point observable is finite.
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
}

impl LepsIsrOutput {
    /// Creates an output buffer with pre-reserved lepton index capacities for
    /// zero-allocation repeated solves via [`LepsIsrSolver::solve_into`].
    #[must_use]
    pub fn with_capacity(max_leps: usize) -> Self {
        Self {
            index_lep_a: Vec::with_capacity(max_leps),
            index_lep_b: Vec::with_capacity(max_leps),
            ..Self::default()
        }
    }
}

/// Reusable scratch buffers for zero-allocation repeated solves of `Leps_ISR`.
#[derive(Debug, Default, Clone)]
pub struct LepsIsrWorkspace {
    tables: SearchTables,
    tree: SolvedTree,
}

impl LepsIsrWorkspace {
    /// Creates an empty workspace with no upfront heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates all internal scratch buffers for events up to `max_leps` leptons
    /// (clamped to [`MAX_LEPTONS`]), ensuring zero heap allocations on subsequent solves.
    pub fn reserve(&mut self, max_leps: usize) {
        let n_leps = max_leps.min(MAX_LEPTONS);
        self.tables.reserve(0, n_leps);
        self.tree.reserve(0, n_leps);
        self.tree.isr.reserve(1);
    }
}

/// Fast, reusable solver for the leptonic `Leps_ISR` ISR-recoil RJR tree.
#[derive(Debug, Clone)]
pub struct LepsIsrSolver {
    workspace: LepsIsrWorkspace,
    max_trials: u128,
}

impl Default for LepsIsrSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl LepsIsrSolver {
    /// Constructs a new `LepsIsrSolver` with an internal reusable workspace
    /// and the default trial cap ([`DEFAULT_MAX_TRIALS`]).
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_trials(DEFAULT_MAX_TRIALS)
    }

    /// Constructs a new `LepsIsrSolver` with a custom upper bound on total
    /// combinatoric trials (`2^Nlep`).
    #[must_use]
    pub fn with_max_trials(max_trials: u128) -> Self {
        Self {
            workspace: LepsIsrWorkspace::new(),
            max_trials,
        }
    }

    /// Updates the upper bound on total combinatoric trials allowed per event.
    pub fn set_max_trials(&mut self, max_trials: u128) {
        self.max_trials = max_trials;
    }

    /// Returns the configured upper bound on total combinatoric trials per event.
    #[must_use]
    pub const fn max_trials(&self) -> u128 {
        self.max_trials
    }

    /// Pre-allocates internal scratch buffers for events up to `max_leps` leptons.
    pub fn reserve(&mut self, max_leps: usize) {
        self.workspace.reserve(max_leps);
    }

    /// Solves one owned [`EventInput`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] if `jets` is empty, `leptons.len() < 2`,
    /// `leptons.len() > MAX_LEPTONS`, `2^Nlep > max_trials`, or any component is non-finite
    /// or overflows kinematic limits; returns [`RjrError::ShapeMismatch`] if `jet_is_btag`
    /// has an invalid length.
    pub fn solve(&mut self, input: &EventInput) -> Result<LepsIsrOutput, RjrError> {
        self.solve_ref(input.as_ref())
    }

    /// Solves one borrowed [`EventInputRef`] reusing internal scratch allocations.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
    pub fn solve_ref(&mut self, input: EventInputRef<'_>) -> Result<LepsIsrOutput, RjrError> {
        let mut out = LepsIsrOutput::with_capacity(input.leptons.len());
        self.solve_ref_into(input, &mut out)?;
        Ok(out)
    }

    /// Solves one owned [`EventInput`] into a caller-provided `out` buffer with zero
    /// per-event heap allocations once both solver workspace and `out` are warmed.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
    pub fn solve_into(
        &mut self,
        input: &EventInput,
        out: &mut LepsIsrOutput,
    ) -> Result<(), RjrError> {
        self.solve_ref_into(input.as_ref(), out)
    }

    /// Solves one borrowed [`EventInputRef`] into a caller-provided `out` buffer with zero
    /// per-event heap allocations once both solver workspace and `out` are warmed.
    ///
    /// # Errors
    /// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
    pub fn solve_ref_into(
        &mut self,
        input: EventInputRef<'_>,
        out: &mut LepsIsrOutput,
    ) -> Result<(), RjrError> {
        validate_input(input, self.max_trials)?;
        self.workspace.reserve(input.leptons.len());
        let LepsIsrWorkspace { tables, tree } = &mut self.workspace;

        // The ungrouped ISR system is the sum of jets rebuilt with nonnegative mass max(0., M),
        // matching `ISR->SetLabFrameFourVector(TLV_ISR)` (`State::SetFourVector` clamping).
        let mut isr = FourVector::ZERO;
        for jet in input.jets {
            let mass = clamp_nonneg(jet.m());
            isr += FourVector::from_pt_eta_phi_m(jet.pt(), jet.eta(), jet.phi(), mass);
        }
        let isr = isr.state_clamped();

        // With no jets in the search, every S system consists of all leptons.
        tables.load(&[], input.leptons);
        let winner = tables.evaluate_split(0, input.met);
        let split = split_invisible_2body(winner.inv, winner.va, winner.vb, 0.0, 0.0);
        tree.load(tables, winner.partition, [split.inv_a, split.inv_b]);
        tree.isr.push(isr);

        // `InitializeVisibleStates` adds the group-less ISR frame before the grouped leptons.
        let [_, la, _, lb] = tables.hemisphere_sums(winner.partition);
        tree.reconstruct(isr + la + lb + split.inv_a + split.inv_b, false);
        fill_observables(input, winner.partition, tree, out);
        Ok(())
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
    LepsIsrSolver::new().solve(input)
}

/// Solves a single borrowed `Leps_ISR` (`t = 1`) event.
///
/// # Errors
/// Returns [`RjrError::InvalidInput`] or [`RjrError::ShapeMismatch`] on invalid inputs.
pub fn solve_ref(input: EventInputRef<'_>) -> Result<LepsIsrOutput, RjrError> {
    LepsIsrSolver::new().solve_ref(input)
}

/// Solves a slice of `Leps_ISR` (`t = 1`) events sequentially, reusing one workspace.
///
/// # Errors
/// Returns the error for the first failing event, annotated with its zero-based index via
/// [`RjrError::in_event`].
pub fn solve_batch(inputs: &[EventInput]) -> Result<Vec<LepsIsrOutput>, RjrError> {
    let mut outputs = Vec::with_capacity(inputs.len());
    for result in solve_events(inputs) {
        outputs.push(result?);
    }
    Ok(outputs)
}

/// Solves a slice of `Leps_ISR` (`t = 1`) events sequentially without aborting on bad events.
///
/// Every `Err` element carries its zero-based event index via [`RjrError::in_event`].
#[must_use]
pub fn solve_batch_lenient(inputs: &[EventInput]) -> Vec<Result<LepsIsrOutput, RjrError>> {
    solve_events(inputs).collect()
}

fn solve_events(
    inputs: &[EventInput],
) -> impl Iterator<Item = Result<LepsIsrOutput, RjrError>> + '_ {
    let mut solver = LepsIsrSolver::new();
    inputs
        .iter()
        .enumerate()
        .map(move |(event, input)| solver.solve(input).map_err(|e| e.in_event(event)))
}

/// Solves a slice of `Leps_ISR` (`t = 1`) events in parallel using Rayon.
///
/// Error reporting is **deterministic**: if multiple events fail, the error for the
/// lowest failing event index is always returned, annotated via [`RjrError::in_event`].
///
/// # Errors
/// Returns the lowest-index failing event's error annotated via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
pub fn solve_batch_par(inputs: &[EventInput]) -> Result<Vec<LepsIsrOutput>, RjrError> {
    solve_batch_par_lenient(inputs).into_iter().collect()
}

/// Solves a slice of `Leps_ISR` (`t = 1`) events in parallel using Rayon without aborting
/// on bad events.
///
/// Every `Err` element carries its zero-based event index via [`RjrError::in_event`].
#[cfg(feature = "rayon")]
#[must_use]
pub fn solve_batch_par_lenient(inputs: &[EventInput]) -> Vec<Result<LepsIsrOutput, RjrError>> {
    inputs
        .par_iter()
        .enumerate()
        .map_init(LepsIsrSolver::new, |solver, (event, input)| {
            solver.solve(input).map_err(|e| e.in_event(event))
        })
        .collect()
}

fn validate_input(input: EventInputRef<'_>, max_trials: u128) -> Result<(), RjrError> {
    let nl = input.leptons.len();
    if input.jets.is_empty() {
        return Err(RjrError::invalid_input(
            "Leps_ISR (t=1) requires at least 1 jet for the ISR recoil system (Njet >= 1)",
        ));
    }
    if nl < 2 {
        return Err(RjrError::invalid_input(format!(
            "Leps_ISR (t=1) requires at least 2 leptons (got {nl})"
        )));
    }
    if nl > MAX_LEPTONS {
        return Err(RjrError::invalid_input(format!(
            "Leps_ISR lepton count {nl} exceeds MAX_LEPTONS ({MAX_LEPTONS})"
        )));
    }
    let trials = 1u128 << nl;
    if trials > max_trials {
        return Err(RjrError::invalid_input(format!(
            "Leps_ISR combinatoric trial count {trials} for {nl} leptons exceeds max_trials ({max_trials})"
        )));
    }
    validate_components(input)
}

/// Computes every `t = 1` observable from the reconstructed tree, reusing the index buffers of
/// `out`. Side `a`/`b` observables are swapped when raw side `b` is the heavier one.
fn fill_observables(
    input: EventInputRef<'_>,
    partition: Partition,
    tree: &SolvedTree,
    out: &mut LepsIsrOutput,
) {
    let lab = |frame: usize| tree.frames[frame].in_lab;

    let b_side_is_a = lab(LB).m() > lab(LA).m();
    let relabel = |a: f64, b: f64| if b_side_is_a { (b, a) } else { (a, b) };
    let reported_a = if b_side_is_a {
        ObjectSide::SideB
    } else {
        ObjectSide::SideA
    };
    out.b_side_is_a = b_side_is_a;
    out.index_lep_a.clear();
    out.index_lep_b.clear();
    for lepton in 0..input.leptons.len() {
        if partition.lepton_side(lepton) == reported_a {
            out.index_lep_a.push(lepton);
        } else {
            out.index_lep_b.push(lepton);
        }
    }
    out.n_lep_a = out.index_lep_a.len();
    out.n_lep_b = out.index_lep_b.len();

    // CM and ISR recoil.
    let s_vis = tree.visible_in_lab(0..4);
    out.pt_cm = lab(CM).pt();
    out.pz_cm = lab(CM).pz;
    out.dphi_cm_i = tree.delta_phi_boost_visible(CM, s_vis + lab(ISR));
    out.dphi_met_v = s_vis.vect().delta_phi(input.met);

    let v_p_isr = tree.four_vector_in(S, CM).vect();
    let invisible_cm = tree.four_vector_in(X1A, CM) + tree.four_vector_in(X1B, CM);
    out.pt_isr = v_p_isr.perp();
    out.r_isr = recoil_fraction(invisible_cm.vect(), v_p_isr);

    // Lab masses. With two leptons, side `a` reports the whole dilepton and S systems.
    out.m_s = lab(S).m();
    (out.m_pa, out.m_pb) = relabel(lab(X2A).m(), lab(X2B).m());
    (out.m_va, out.m_vb) = relabel(lab(LA).m(), lab(LB).m());
    if input.leptons.len() == 2 {
        out.m_va = (lab(LA) + lab(LB)).m();
        out.m_pa = (lab(X2A) + lab(X2B)).m();
    }
    out.m_a_ratio = out.m_va / out.m_pa;
    out.m_b_ratio = out.m_vb / out.m_pb;

    // Visible mass scale relative to S built from massless children.
    let in_s = [LA, X1A, LB, X1B].map(|leaf| tree.four_vector_in(leaf, S));
    let [la0, ia0, lb0, ib0] = in_s.map(|v| massless(v.vect()));
    let mass = |frame: usize| tree.frames[frame].in_parent.m();
    out.m_qv = quadratic_mean(mass(LA), mass(LB));
    out.gamma_v = 2.0 * out.m_qv / (ia0 + ib0 + la0 + lb0).m();

    // Mperp and gammaT after removing the boost along the recoil axis, with true and with
    // massless children. The common momentum is taken from the reported side `a`.
    let [mut la, mut ia, mut lb, mut ib] = in_s;
    if b_side_is_a {
        core::mem::swap(&mut la, &mut lb);
        core::mem::swap(&mut ia, &mut ib);
    }
    let axis = v_p_isr.unit();
    let boost_vis = axis.scale((la + lb).boost_vector().dot(axis));
    let boost_inv = axis.scale((ia + ib).boost_vector().dot(axis));
    let [la, lb] = [la, lb].map(|v| remove_boost(v, boost_vis));
    let [ia, ib] = [ia, ib].map(|v| remove_boost(v, boost_inv));

    let x2a = la + ia;
    (out.m_perp, out.gamma_t) = perp_mass_and_gamma(x2a.m(), (lb + ib).m(), x2a.p());

    let [la0, ia0, lb0, ib0] = [la, ia, lb, ib].map(|v| massless(v.vect()));
    let x2a0 = la0 + ia0;
    (out.m_perp0, out.gamma_t0) = perp_mass_and_gamma(x2a0.m(), (lb0 + ib0).m(), x2a0.p());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lorentz::Vec3;

    #[test]
    fn guards_invalid_inputs() {
        let zero_jets = EventInput::new(
            vec![],
            vec![
                FourVector::from_pt_eta_phi_m(30.0, 0.2, 2.8, 0.10566),
                FourVector::from_pt_eta_phi_m(22.0, -0.4, -2.7, 0.10566),
            ],
            Vec3::from_pt_phi(200.0, -2.0),
        );
        assert!(matches!(
            solve(&zero_jets),
            Err(RjrError::InvalidInput { .. })
        ));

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
            vec![FourVector::from_pt_eta_phi_m(150.0, 0.2, 1.0, 10.0)],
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
            vec![FourVector::from_pt_eta_phi_m(160.0, -0.3, -2.5, 9.0)],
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
        assert!(
            path.exists(),
            "missing required golden fixture file at {}",
            path.display()
        );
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
