//! Example 1 (Rust): ISR-recoil topology (`JetsLeps_ISR`) for compressed mass spectra.
//!
//! Computes identical observables to the side-by-side C++ `RestFrames` and Python
//! `hep_rjr` examples under `examples/side_by_side/01_isr_recoil/`, then inspects
//! the runner-up combinatoric partition via `EventTrace` and cross-checks against
//! the general composable `LabTree::jets_leps_isr()` engine.
//!
//! Run with:
//! ```bash
//! cargo run --example isr_recoil
//! ```

use hep_rjr::engine::{EventData, LabTree};
use hep_rjr::isr::{
    solve_traced_ref, solve_with_override_ref, CandidateOverride, EventInputRef, JetsLepsIsrSolver,
    TraceOptions,
};
use hep_rjr::{FourVector, Vec3};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 4 jets, 2 leptons, and missing transverse momentum (pT, eta, phi, m in GeV).
    let jets = [
        FourVector::from_pt_eta_phi_m(310.0, 0.42, 0.15, 18.5),
        FourVector::from_pt_eta_phi_m(78.0, -0.65, 2.85, 9.2),
        FourVector::from_pt_eta_phi_m(52.0, 0.88, -2.55, 7.1),
        FourVector::from_pt_eta_phi_m(34.0, -0.20, 0.45, 5.4),
    ];
    let leptons = [
        FourVector::from_pt_eta_phi_m(28.0, -0.35, 2.95, 0.10566),
        FourVector::from_pt_eta_phi_m(19.0, 0.62, -2.40, 0.000511),
    ];
    let met_pt = 265.0_f64;
    let met_phi = -2.98_f64;
    let met = Vec3::new(met_pt * met_phi.cos(), met_pt * met_phi.sin(), 0.0);

    // 1. Fast Layer 2 solver (reusable workspace, zero heap allocations on hot loops).
    let mut solver = JetsLepsIsrSolver::new();
    let input = EventInputRef::new(&jets, &leptons, met);
    let out = solver.solve_ref(input)?;

    println!("=== hep-rjr (Rust) — JetsLeps_ISR ===");
    println!("ISR jet indices : {:?}", out.index_jet_isr);
    println!("S   jet indices : {:?}", out.index_jet_s);
    println!("PTISR           = {:.12}", out.pt_isr);
    println!("RISR            = {:.12}", out.r_isr);
    println!("Mperp           = {:.12}", out.m_perp);
    println!("gammaT          = {:.12}", out.gamma_t);
    println!("M_S             = {:.12}", out.m_s);
    println!("cos_CM          = {:.12}", out.cos_cm);
    println!("cos_S           = {:.12}", out.cos_s);
    println!("dphi_CM_I       = {:.12}", out.dphi_cm_i);
    println!("M_X2a           = {:.12}", out.m_x2a);
    println!("M_X2b           = {:.12}", out.m_x2b);

    // 2. Five-phase introspection & runner-up "what-if" override (not available in RestFrames).
    let trace = solve_traced_ref(input, TraceOptions::default())?;
    let c0 = &trace.phase1_search.candidates[0];
    let c1 = &trace.phase1_search.candidates[1];
    let rel_margin = c1.delta_outer_from_winner / c0.outer_metric.abs().max(1e-30);
    let alt = solve_with_override_ref(
        input,
        CandidateOverride {
            isr_mask: c1.isr_mask,
            lep_mask: c1.best_lep_mask,
            sjet_mask: c1.best_sjet_mask,
        },
        TraceOptions::default(),
    )?;
    println!("\n--- Phase 1 Combinatoric Introspection ---");
    println!(
        "Evaluated {} outer ISR/S partitions (runner-up margin = {:.4}%)",
        trace.phase1_search.total_isr_candidates,
        100.0 * rel_margin
    );
    println!(
        "Winner    : PTISR = {:.4} GeV, RISR = {:.6}, Mperp = {:.4} GeV",
        out.pt_isr, out.r_isr, out.m_perp
    );
    println!(
        "Runner-up : PTISR = {:.4} GeV, RISR = {:.6}, Mperp = {:.4} GeV",
        alt.phase4_observables.output.pt_isr,
        alt.phase4_observables.output.r_isr,
        alt.phase4_observables.output.m_perp
    );

    // 3. Cross-check against Layer 1 general composable LabTree::jets_leps_isr().
    let (tree, h) = LabTree::jets_leps_isr();
    let mut ev = EventData::new();
    ev.set_combinatoric(h.comb_j, &jets)
        .set_combinatoric(h.comb_l, &leptons)
        .set_invisible_met(h.inv, met);
    let solved = tree.analyze(&ev)?;
    assert!((solved.mass(h.s)? - out.m_s).abs() < 1e-12);
    assert!((solved.cos_decay_angle(h.cm, None)? - out.cos_cm).abs() < 1e-12);
    println!("\nLayer 1 LabTree::jets_leps_isr() parity check: OK (|diff| < 1e-12)");

    Ok(())
}
