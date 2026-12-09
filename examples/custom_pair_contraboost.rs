//! Example 2 (Rust): Custom pair-production tree (`X -> Xa(Va, Ia) + Xb(Vb, Ib)`)
//! comparing `ContraBoostInvJigsaw` and `MinMassesSqInvJigsaw` via `TreeBuilder`.
//!
//! Computes identical observables to the side-by-side C++ `RestFrames` and Python
//! `hep_rjr` examples under `examples/side_by_side/02_custom_pair_contraboost/`.
//!
//! Run with:
//! ```bash
//! cargo run --example custom_pair_contraboost
//! ```

use hep_rjr::engine::{EventData, FrameId, GroupId, LabTree, TreeBuilder};
use hep_rjr::{FourVector, Vec3};

struct PairHandles {
    x: FrameId,
    xa: FrameId,
    xb: FrameId,
    va: FrameId,
    vb: FrameId,
    ia: FrameId,
    ib: FrameId,
    inv: GroupId,
}

fn build_pair_tree(use_contraboost: bool) -> Result<(LabTree, PairHandles), hep_rjr::RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab)?;
    let xa = b.add_decay_frame("Xa", x)?;
    let xb = b.add_decay_frame("Xb", x)?;
    let va = b.add_visible_frame("Va", xa)?;
    let ia = b.add_invisible_frame("Ia", xa)?;
    let vb = b.add_visible_frame("Vb", xb)?;
    let ib = b.add_invisible_frame("Ib", xb)?;

    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, ia)?;
    b.add_frame_to_group(inv, ib)?;

    b.add_set_mass_inv_jigsaw("InvM", inv)?;
    let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
    b.add_inv_visible_frame(inv_eta, x, 0)?;

    let inv_split = if use_contraboost {
        b.add_contra_boost_inv_jigsaw("InvSplit", inv)?
    } else {
        b.add_min_masses_sq_inv_jigsaw("InvSplit", inv, 2)?
    };
    b.add_inv_visible_frame(inv_split, va, 0)?;
    b.add_inv_visible_frame(inv_split, vb, 1)?;
    b.add_inv_invisible_frame(inv_split, ia, 0)?;
    b.add_inv_invisible_frame(inv_split, ib, 1)?;

    let tree = b.build()?;
    let handles = PairHandles {
        x,
        xa,
        xb,
        va,
        vb,
        ia,
        ib,
        inv,
    };
    Ok((tree, handles))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Symmetric pair-production event: two visible systems + MET (GeV).
    let va_p = FourVector::from_pt_eta_phi_m(115.0, 0.55, 0.72, 12.0);
    let vb_p = FourVector::from_pt_eta_phi_m(92.0, -0.68, -2.15, 8.5);
    let met = Vec3::new(-68.0, 54.0, 0.0);

    for (label, use_cb) in [("ContraBoostInv", true), ("MinMassesSqInv", false)] {
        let (tree, h) = build_pair_tree(use_cb)?;
        let mut ev = EventData::new();
        ev.set_visible(h.va, va_p)
            .set_visible(h.vb, vb_p)
            .set_invisible_met(h.inv, met);

        let solved = tree.analyze(&ev)?;
        let (_, gamma_xa) = solved.edge_boost(h.xa)?;
        let (_, gamma_xb) = solved.edge_boost(h.xb)?;

        println!("=== hep-rjr (Rust) — {label} ===");
        println!("M_X                = {:.12}", solved.mass(h.x)?);
        println!("M_Xa               = {:.12}", solved.mass(h.xa)?);
        println!("M_Xb               = {:.12}", solved.mass(h.xb)?);
        println!("M_Ia               = {:.12}", solved.mass(h.ia)?);
        println!("M_Ib               = {:.12}", solved.mass(h.ib)?);
        println!(
            "cos_X              = {:.12}",
            solved.cos_decay_angle(h.x, None)?
        );
        println!(
            "cos_Xa             = {:.12}",
            solved.cos_decay_angle(h.xa, None)?
        );
        println!(
            "cos_Xb             = {:.12}",
            solved.cos_decay_angle(h.xb, None)?
        );
        println!(
            "dphi_decay_planes  = {:.12}",
            solved.delta_phi_decay_planes(h.xa, h.xb, Vec3::Z_AXIS)?
        );
        println!("gamma(X -> Xa)     = {:.12}", gamma_xa);
        println!("gamma(X -> Xb)     = {:.12}", gamma_xb);
        println!();
    }

    Ok(())
}
