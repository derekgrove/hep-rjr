//! Canonical Recursive Jigsaw Reconstruction (RJR) decay-tree topology library.
//!
//! Provides verified, ready-to-use [`LabTree`] factories paired with typed handle
//! structs covering standard collider physics analyses:
//!
//! - [`pair_production_contraboost`] & [`pair_production_min_masses_sq`]:
//!   symmetric pair production `X -> Xa(Va Ia) + Xb(Vb Ib)`.
//! - [`di_top_dileptonic`]: dileptonic `t tbar -> (b l+ nu)(bbar l- nubar)`
//!   with optional opposite-sign lepton charge constraints.
//! - [`di_top_semileptonic`]: semileptonic `t tbar -> (b W(jj))(bbar W(l nu))`
//!   using `MinMassChi2Comb` with `m_W = 80.4 GeV`, `m_t = 172.5 GeV`.
//! - [`higgs_to_tautau`]: `H -> tau_a tau_b`, with or without an ISR recoil frame.
//! - [`gluino_pair_4jet`]: gluino pair production `X -> ga(sJa -> Ja, Xa) + gb(sJb -> Jb, Xb)`
//!   with `SelfAssembling` jet hemispheres (`>= 2` jets per side).
//! - [`jets_leps_isr`] & [`leps_isr`]: convenience re-exports of the compressed-spectrum
//!   ISR recoil topologies from [`LabTree`].

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::{FrameId, GroupId, JigsawId, LabTree, TreeBuilder};
use crate::error::RjrError;

pub use crate::engine::{JetsLepsIsrHandles, LepsIsrHandles};

/// Nominal W-boson pole mass (GeV) used in [`di_top_semileptonic`].
pub const W_BOSON_MASS_GEV: f64 = 80.4;

/// Nominal top-quark pole mass (GeV) used in [`di_top_semileptonic`].
pub const TOP_QUARK_MASS_GEV: f64 = 172.5;

/// Typed frame, group, and jigsaw handles returned by
/// [`pair_production_contraboost`] and [`pair_production_min_masses_sq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PairProductionHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `X` parent pair-production decay frame.
    pub x: FrameId,
    /// `Xa` side-a decay frame (`Xa -> Va + Ia`).
    pub xa: FrameId,
    /// `Xb` side-b decay frame (`Xb -> Vb + Ib`).
    pub xb: FrameId,
    /// `Va` ungrouped visible frame on side a.
    pub va: FrameId,
    /// `Vb` ungrouped visible frame on side b.
    pub vb: FrameId,
    /// `Ia` invisible frame on side a.
    pub ia: FrameId,
    /// `Ib` invisible frame on side b.
    pub ib: FrameId,
    /// `INV` invisible group covering `{Ia, Ib}`.
    pub inv: GroupId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`ContraBoostInvJigsaw` or `MinMassesSqInvJigsaw`).
    pub inv_split: JigsawId,
}

/// Typed frame, group, and jigsaw handles returned by [`di_top_dileptonic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DiTopDileptonicHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `TT` di-top decay frame.
    pub tt: FrameId,
    /// `Ta` side-a top-quark decay frame (`Ta -> Ba + Wa`).
    pub ta: FrameId,
    /// `Tb` side-b top-quark decay frame (`Tb -> Bb + Wb`).
    pub tb: FrameId,
    /// `Ba` visible b-jet frame on side a.
    pub ba: FrameId,
    /// `Bb` visible b-jet frame on side b.
    pub bb: FrameId,
    /// `Wa` W-boson decay frame on side a (`Wa -> La + Nua`).
    pub wa: FrameId,
    /// `Wb` W-boson decay frame on side b (`Wb -> Lb + Nub`).
    pub wb: FrameId,
    /// `La` visible lepton frame on side a (charge `+1` when charge-constrained).
    pub la: FrameId,
    /// `Lb` visible lepton frame on side b (charge `-1` when charge-constrained).
    pub lb: FrameId,
    /// `Nua` invisible neutrino frame on side a.
    pub nua: FrameId,
    /// `Nub` invisible neutrino frame on side b.
    pub nub: FrameId,
    /// `B_COMB` combinatoric group for the two b-jets `{Ba, Bb}`.
    pub b_comb: GroupId,
    /// `L_COMB` combinatoric group for the two leptons `{La, Lb}`.
    pub l_comb: GroupId,
    /// `INV` invisible group covering `{Nua, Nub}`.
    pub inv: GroupId,
    /// `CombL` lepton assignment jigsaw (`MinMassesSqCombJigsaw`).
    pub comb_l: JigsawId,
    /// `CombB` b-jet / lepton hemisphere pairing jigsaw (`MinMassesSqCombJigsaw`).
    pub comb_b: JigsawId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`ContraBoostInvJigsaw`).
    pub inv_split: JigsawId,
}

/// Typed frame, group, and jigsaw handles returned by [`di_top_semileptonic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DiTopSemileptonicHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `TT` di-top decay frame.
    pub tt: FrameId,
    /// `T_had` hadronic top decay frame (`T_had -> B_had + W_had`).
    pub t_had: FrameId,
    /// `T_lep` leptonic top decay frame (`T_lep -> B_lep + W_lep`).
    pub t_lep: FrameId,
    /// `B_had` hadronic-side b-jet frame.
    pub b_had: FrameId,
    /// `B_lep` leptonic-side b-jet frame.
    pub b_lep: FrameId,
    /// `W_had` hadronic W-boson decay frame (`W_had -> J1 + J2`).
    pub w_had: FrameId,
    /// `W_lep` leptonic W-boson decay frame (`W_lep -> Lep + Nu`).
    pub w_lep: FrameId,
    /// `J1` first hadronic W-decay jet frame.
    pub j1: FrameId,
    /// `J2` second hadronic W-decay jet frame.
    pub j2: FrameId,
    /// `Lep` ungrouped visible lepton frame.
    pub lep: FrameId,
    /// `Nu` invisible neutrino frame.
    pub nu: FrameId,
    /// `J_COMB` combinatoric group covering `{B_had, B_lep, J1, J2}`.
    pub j_comb: GroupId,
    /// `INV` invisible group covering `{Nu}`.
    pub inv: GroupId,
    /// `CombJ` jet assignment jigsaw (`MinMassChi2CombJigsaw`).
    pub comb_j: JigsawId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
}

/// Typed frame, group, and jigsaw handles returned by [`higgs_to_tautau`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct HiggsToTauTauHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// Optional `CM` decay frame (`Some` when `with_isr == true`, `None` otherwise).
    pub cm: Option<FrameId>,
    /// Optional ungrouped `ISR` visible frame (`Some` when `with_isr == true`).
    pub isr: Option<FrameId>,
    /// `H` Higgs decay frame (`H -> TauA + TauB`).
    pub h: FrameId,
    /// `TauA` side-a tau decay frame (`TauA -> Va + Ia`).
    pub tau_a: FrameId,
    /// `TauB` side-b tau decay frame (`TauB -> Vb + Ib`).
    pub tau_b: FrameId,
    /// `Va` ungrouped visible tau-a decay product frame.
    pub va: FrameId,
    /// `Vb` ungrouped visible tau-b decay product frame.
    pub vb: FrameId,
    /// `Ia` invisible tau-a neutrino system frame.
    pub ia: FrameId,
    /// `Ib` invisible tau-b neutrino system frame.
    pub ib: FrameId,
    /// `INV` invisible group covering `{Ia, Ib}`.
    pub inv: GroupId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`MinMassesSqInvJigsaw(2)`).
    pub inv_split: JigsawId,
}

/// Typed frame, group, and jigsaw handles returned by [`gluino_pair_4jet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GluinoPairHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `X` gluino-pair parent decay frame.
    pub x: FrameId,
    /// `Ga` side-a gluino decay frame (`Ga -> sJa + Xa`).
    pub ga: FrameId,
    /// `Gb` side-b gluino decay frame (`Gb -> sJb + Xb`).
    pub gb: FrameId,
    /// `sJa` self-assembling visible jet hemisphere on side a.
    pub s_ja: FrameId,
    /// `sJb` self-assembling visible jet hemisphere on side b.
    pub s_jb: FrameId,
    /// `Ja` visible jet leaf frame on side a.
    pub ja: FrameId,
    /// `Jb` visible jet leaf frame on side b.
    pub jb: FrameId,
    /// `Xa` invisible LSP frame on side a.
    pub xa: FrameId,
    /// `Xb` invisible LSP frame on side b.
    pub xb: FrameId,
    /// `J_COMB` combinatoric jet group covering `{Ja, Jb}` (`min = 2` each).
    pub j_comb: GroupId,
    /// `INV` invisible group covering `{Xa, Xb}`.
    pub inv: GroupId,
    /// `CombJ` jet hemisphere assignment jigsaw (`MinMassesSqCombJigsaw`).
    pub comb_j: JigsawId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`ContraBoostInvJigsaw`).
    pub inv_split: JigsawId,
}

fn build_pair_production(
    min_mass_ia: f64,
    min_mass_ib: f64,
    use_contraboost: bool,
) -> Result<(LabTree, PairProductionHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab)?;
    let xa = b.add_decay_frame("Xa", x)?;
    let xb = b.add_decay_frame("Xb", x)?;
    let va = b.add_visible_frame("Va", xa)?;
    let ia = b.add_invisible_frame("Ia", xa)?;
    let vb = b.add_visible_frame("Vb", xb)?;
    let ib = b.add_invisible_frame("Ib", xb)?;

    b.set_invisible_min_mass(ia, min_mass_ia)?;
    b.set_invisible_min_mass(ib, min_mass_ib)?;

    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, ia)?;
    b.add_frame_to_group(inv, ib)?;

    let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv)?;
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
    let handles = PairProductionHandles {
        lab,
        x,
        xa,
        xb,
        va,
        vb,
        ia,
        ib,
        inv,
        inv_m,
        inv_eta,
        inv_split,
    };
    Ok((tree, handles))
}

/// Constructs a symmetric pair-production decay tree
/// `X -> Xa(Va Ia) + Xb(Vb Ib)` using `SetMassInv`, `SetRapidityInv(X)`, and
/// `ContraBoostInv`.
///
/// Supply `Va` and `Vb` via [`EventData::set_visible`](crate::engine::EventData::set_visible)
/// and MET via [`EventData::set_invisible_met`](crate::engine::EventData::set_invisible_met).
/// Pass negative `min_mass_ia` / `min_mass_ib` to enable tachyonic `ContraBoost` mode.
pub fn pair_production_contraboost(
    min_mass_ia: f64,
    min_mass_ib: f64,
) -> Result<(LabTree, PairProductionHandles), RjrError> {
    build_pair_production(min_mass_ia, min_mass_ib, true)
}

/// Constructs a symmetric pair-production decay tree
/// `X -> Xa(Va Ia) + Xb(Vb Ib)` using `SetMassInv`, `SetRapidityInv(X)`, and
/// `MinMassesSqInv(2)`.
pub fn pair_production_min_masses_sq(
    min_mass_ia: f64,
    min_mass_ib: f64,
) -> Result<(LabTree, PairProductionHandles), RjrError> {
    build_pair_production(min_mass_ia, min_mass_ib, false)
}

/// Constructs the dileptonic `t tbar` decay tree:
/// `TT -> Ta(Ba, Wa(La, Nua)) + Tb(Bb, Wb(Lb, Nub))`.
///
/// Uses:
/// - `L_COMB = {La, Lb}` (`min = 1, exclusive = true`) resolved by `CombL`
///   (`MinMassesSqComb`), with optional `+1` / `-1` electric charge constraints
///   when `use_charge_constraints` is `true`.
/// - `B_COMB = {Ba, Bb}` (`min = 1, exclusive = true`) resolved by `CombB`
///   (`MinMassesSqComb`) minimizing `M(Ba + La)^2 + M(Bb + Lb)^2`.
/// - `INV = {Nua, Nub}` resolved by `SetMassInv`, `SetRapidityInv(TT)`, and
///   `ContraBoostInv` on `(Ta, Tb)`.
pub fn di_top_dileptonic(
    use_charge_constraints: bool,
) -> Result<(LabTree, DiTopDileptonicHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let tt = b.add_decay_frame("TT", lab)?;
    let ta = b.add_decay_frame("Ta", tt)?;
    let tb = b.add_decay_frame("Tb", tt)?;

    let ba = b.add_visible_frame("Ba", ta)?;
    let wa = b.add_decay_frame("Wa", ta)?;
    let la = b.add_visible_frame("La", wa)?;
    let nua = b.add_invisible_frame("Nua", wa)?;

    let bb = b.add_visible_frame("Bb", tb)?;
    let wb = b.add_decay_frame("Wb", tb)?;
    let lb = b.add_visible_frame("Lb", wb)?;
    let nub = b.add_invisible_frame("Nub", wb)?;

    // Lepton combinatoric group (exactly 1 lepton per W).
    let l_comb = b.add_combinatoric_group("L_COMB");
    b.add_frame_to_group(l_comb, la)?;
    b.set_min_elements(l_comb, la, 1, true)?;
    b.add_frame_to_group(l_comb, lb)?;
    b.set_min_elements(l_comb, lb, 1, true)?;

    let comb_l = b.add_min_masses_sq_comb_jigsaw("CombL", l_comb, 2, 2)?;
    b.add_comb_frame(comb_l, la, 0)?;
    b.add_comb_frame(comb_l, lb, 1)?;
    b.add_object_frame(comb_l, la, 0)?;
    b.add_object_frame(comb_l, lb, 1)?;
    if use_charge_constraints {
        b.set_comb_charge(comb_l, 0, 1)?;
        b.set_comb_charge(comb_l, 1, -1)?;
    }

    // b-jet combinatoric group (exactly 1 b-jet per top; pairs b with lepton by M(b l)^2).
    let b_comb = b.add_combinatoric_group("B_COMB");
    b.add_frame_to_group(b_comb, ba)?;
    b.set_min_elements(b_comb, ba, 1, true)?;
    b.add_frame_to_group(b_comb, bb)?;
    b.set_min_elements(b_comb, bb, 1, true)?;

    let comb_b = b.add_min_masses_sq_comb_jigsaw("CombB", b_comb, 2, 2)?;
    b.add_comb_frame(comb_b, ba, 0)?;
    b.add_comb_frame(comb_b, bb, 1)?;
    for f in b.visible_descendants(ta)? {
        b.add_object_frame(comb_b, f, 0)?;
    }
    for f in b.visible_descendants(tb)? {
        b.add_object_frame(comb_b, f, 1)?;
    }

    // Neutrino invisible group.
    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, nua)?;
    b.add_frame_to_group(inv, nub)?;

    let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv)?;
    let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
    b.add_inv_visible_frame(inv_eta, tt, 0)?;

    let inv_split = b.add_contra_boost_inv_jigsaw("InvSplit", inv)?;
    b.add_inv_visible_frame(inv_split, ta, 0)?;
    b.add_inv_visible_frame(inv_split, tb, 1)?;
    b.add_inv_invisible_frame(inv_split, nua, 0)?;
    b.add_inv_invisible_frame(inv_split, nub, 1)?;

    let tree = b.build()?;
    let handles = DiTopDileptonicHandles {
        lab,
        tt,
        ta,
        tb,
        ba,
        bb,
        wa,
        wb,
        la,
        lb,
        nua,
        nub,
        b_comb,
        l_comb,
        inv,
        comb_l,
        comb_b,
        inv_m,
        inv_eta,
        inv_split,
    };
    Ok((tree, handles))
}

/// Constructs the semileptonic `t tbar` decay tree:
/// `TT -> T_had(B_had, W_had(J1, J2)) + T_lep(B_lep, W_lep(Lep, Nu))`.
///
/// Uses:
/// - `INV = {Nu}` resolved by `SetMassInv` (`m_nu = 0`) and `SetRapidityInv(W_lep)`
///   matching the lepton rapidity.
/// - `J_COMB = {B_had, B_lep, J1, J2}` (`min = 1, exclusive = true` each) resolved
///   by `MinMassChi2Comb` targeting `(m_W = 80.4, m_t_had = 172.5, m_t_lep = 172.5)` GeV
///   with widths `(10.0, 15.0, 20.0)` GeV.
pub fn di_top_semileptonic() -> Result<(LabTree, DiTopSemileptonicHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let tt = b.add_decay_frame("TT", lab)?;

    let t_had = b.add_decay_frame("T_had", tt)?;
    let b_had = b.add_visible_frame("B_had", t_had)?;
    let w_had = b.add_decay_frame("W_had", t_had)?;
    let j1 = b.add_visible_frame("J1", w_had)?;
    let j2 = b.add_visible_frame("J2", w_had)?;

    let t_lep = b.add_decay_frame("T_lep", tt)?;
    let b_lep = b.add_visible_frame("B_lep", t_lep)?;
    let w_lep = b.add_decay_frame("W_lep", t_lep)?;
    let lep = b.add_visible_frame("Lep", w_lep)?;
    let nu = b.add_invisible_frame("Nu", w_lep)?;

    // Single-neutrino invisible group.
    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, nu)?;
    let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv)?;
    let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
    b.add_inv_visible_frame(inv_eta, w_lep, 0)?;

    // Four-jet combinatoric group resolved by mass chi^2 on (W_had, T_had, T_lep).
    let j_comb = b.add_combinatoric_group("J_COMB");
    for f in [b_had, b_lep, j1, j2] {
        b.add_frame_to_group(j_comb, f)?;
        b.set_min_elements(j_comb, f, 1, true)?;
    }

    let comb_j = b.add_min_mass_chi2_comb_jigsaw(
        "CombJ",
        j_comb,
        4,
        3,
        vec![W_BOSON_MASS_GEV, TOP_QUARK_MASS_GEV, TOP_QUARK_MASS_GEV],
        vec![10.0, 15.0, 20.0],
    )?;
    b.add_comb_frame(comb_j, b_had, 0)?;
    b.add_comb_frame(comb_j, b_lep, 1)?;
    b.add_comb_frame(comb_j, j1, 2)?;
    b.add_comb_frame(comb_j, j2, 3)?;
    b.add_object_frame(comb_j, w_had, 0)?;
    b.add_object_frame(comb_j, t_had, 1)?;
    b.add_object_frame(comb_j, t_lep, 2)?;

    let tree = b.build()?;
    let handles = DiTopSemileptonicHandles {
        lab,
        tt,
        t_had,
        t_lep,
        b_had,
        b_lep,
        w_had,
        w_lep,
        j1,
        j2,
        lep,
        nu,
        j_comb,
        inv,
        comb_j,
        inv_m,
        inv_eta,
    };
    Ok((tree, handles))
}

/// Constructs the `H -> tau_a(Va Ia) + tau_b(Vb Ib)` decay tree, optionally
/// recoiling against an initial-state radiation jet (`CM -> ISR + H`) when
/// `with_isr` is `true`.
///
/// Uses `SetMassInv`, `SetRapidityInv(H)`, and `MinMassesSqInv(2)` on `{Ia, Ib}`.
pub fn higgs_to_tautau(with_isr: bool) -> Result<(LabTree, HiggsToTauTauHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();

    let (cm, isr, h) = if with_isr {
        let cm = b.add_decay_frame("CM", lab)?;
        let isr = b.add_visible_frame("ISR", cm)?;
        let h = b.add_decay_frame("H", cm)?;
        (Some(cm), Some(isr), h)
    } else {
        let h = b.add_decay_frame("H", lab)?;
        (None, None, h)
    };

    let tau_a = b.add_decay_frame("TauA", h)?;
    let va = b.add_visible_frame("Va", tau_a)?;
    let ia = b.add_invisible_frame("Ia", tau_a)?;

    let tau_b = b.add_decay_frame("TauB", h)?;
    let vb = b.add_visible_frame("Vb", tau_b)?;
    let ib = b.add_invisible_frame("Ib", tau_b)?;

    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, ia)?;
    b.add_frame_to_group(inv, ib)?;

    let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv)?;
    let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
    b.add_inv_visible_frame(inv_eta, h, 0)?;

    let inv_split = b.add_min_masses_sq_inv_jigsaw("InvSplit", inv, 2)?;
    b.add_inv_visible_frame(inv_split, va, 0)?;
    b.add_inv_visible_frame(inv_split, vb, 1)?;
    b.add_inv_invisible_frame(inv_split, ia, 0)?;
    b.add_inv_invisible_frame(inv_split, ib, 1)?;

    let tree = b.build()?;
    let handles = HiggsToTauTauHandles {
        lab,
        cm,
        isr,
        h,
        tau_a,
        tau_b,
        va,
        vb,
        ia,
        ib,
        inv,
        inv_m,
        inv_eta,
        inv_split,
    };
    Ok((tree, handles))
}

/// Constructs the 4-jet gluino pair-production topology:
/// `X -> Ga(sJa -> Ja, Xa) + Gb(sJb -> Jb, Xb)` with [`FrameKind::SelfAssembling`](crate::engine::FrameKind::SelfAssembling)
/// jet hemispheres.
///
/// Uses:
/// - `J_COMB = {Ja, Jb}` with `min_elements = 2, exclusive = false` per hemisphere,
///   resolved by `MinMassesSqComb`.
/// - `INV = {Xa, Xb}` with minimum LSP mass `min_lsp_mass`, resolved by
///   `SetMassInv`, `SetRapidityInv(X)`, and `ContraBoostInv`.
pub fn gluino_pair_4jet(min_lsp_mass: f64) -> Result<(LabTree, GluinoPairHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab)?;

    let ga = b.add_decay_frame("Ga", x)?;
    let s_ja = b.add_self_assembling_frame("sJa", ga)?;
    let ja = b.add_visible_frame("Ja", s_ja)?;
    let xa = b.add_invisible_frame("Xa", ga)?;

    let gb = b.add_decay_frame("Gb", x)?;
    let s_jb = b.add_self_assembling_frame("sJb", gb)?;
    let jb = b.add_visible_frame("Jb", s_jb)?;
    let xb = b.add_invisible_frame("Xb", gb)?;

    b.set_invisible_min_mass(xa, min_lsp_mass)?;
    b.set_invisible_min_mass(xb, min_lsp_mass)?;

    let j_comb = b.add_combinatoric_group("J_COMB");
    b.add_frame_to_group(j_comb, ja)?;
    b.set_min_elements(j_comb, ja, 2, false)?;
    b.add_frame_to_group(j_comb, jb)?;
    b.set_min_elements(j_comb, jb, 2, false)?;

    let comb_j = b.add_min_masses_sq_comb_jigsaw("CombJ", j_comb, 2, 2)?;
    b.add_comb_frame(comb_j, ja, 0)?;
    b.add_comb_frame(comb_j, jb, 1)?;
    b.add_object_frame(comb_j, ja, 0)?;
    b.add_object_frame(comb_j, jb, 1)?;

    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, xa)?;
    b.add_frame_to_group(inv, xb)?;

    let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv)?;
    let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
    b.add_inv_visible_frame(inv_eta, x, 0)?;

    let inv_split = b.add_contra_boost_inv_jigsaw("InvSplit", inv)?;
    b.add_inv_visible_frame(inv_split, s_ja, 0)?;
    b.add_inv_visible_frame(inv_split, s_jb, 1)?;
    b.add_inv_invisible_frame(inv_split, xa, 0)?;
    b.add_inv_invisible_frame(inv_split, xb, 1)?;

    let tree = b.build()?;
    let handles = GluinoPairHandles {
        lab,
        x,
        ga,
        gb,
        s_ja,
        s_jb,
        ja,
        jb,
        xa,
        xb,
        j_comb,
        inv,
        comb_j,
        inv_m,
        inv_eta,
        inv_split,
    };
    Ok((tree, handles))
}

/// Convenience re-export of [`LabTree::jets_leps_isr`] (`JetsLeps_ISR` recoil topology).
pub fn jets_leps_isr() -> (LabTree, JetsLepsIsrHandles) {
    LabTree::jets_leps_isr()
}

/// Convenience re-export of [`LabTree::leps_isr`] (`Leps_ISR` recoil topology).
pub fn leps_isr() -> (LabTree, LepsIsrHandles) {
    LabTree::leps_isr()
}
