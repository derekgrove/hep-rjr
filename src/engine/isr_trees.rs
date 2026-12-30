//! Prebuilt ISR-recoil trees (`JetsLeps_ISR` and `Leps_ISR`), and the
//! [`TreeBuilder`] building blocks they share with [`crate::topologies`].

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::frame::{FrameId, LabTree, TreeBuilder};
use crate::engine::group::GroupId;
use crate::engine::jigsaw::{JigsawId, JigsawKind};
use crate::error::RjrError;
use crate::lorentz::Vec3;

/// An `INV` group and the jigsaws resolving it.
pub(crate) struct InvisiblePair {
    pub inv: GroupId,
    pub inv_m: JigsawId,
    pub inv_eta: JigsawId,
    pub inv_split: JigsawId,
}

impl TreeBuilder {
    /// Groups the invisible frames of a decay with two sides, given as
    /// `(visible, invisible)` frames below `parent`. Their total mass is set by
    /// `SetMassInv`, their rapidity to that of the visible part of `parent`, and
    /// `split` divides them between the sides.
    pub(crate) fn add_invisible_pair(
        &mut self,
        parent: FrameId,
        split: JigsawKind,
        sides: [(FrameId, FrameId); 2],
    ) -> Result<InvisiblePair, RjrError> {
        let inv = self.add_invisible_group("INV");
        for (_, invisible) in sides {
            self.add_frame_to_group(inv, invisible)?;
        }
        let inv_m = self.add_set_mass_inv_jigsaw("InvM", inv)?;
        let inv_eta = self.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
        self.add_inv_visible_frame(inv_eta, parent, 0)?;

        let inv_split = self.add_jigsaw("InvSplit", inv, split)?;
        for (slot, (visible, invisible)) in sides.into_iter().enumerate() {
            self.add_inv_visible_frame(inv_split, visible, slot)?;
            self.add_inv_invisible_frame(inv_split, invisible, slot)?;
        }
        Ok(InvisiblePair {
            inv,
            inv_m,
            inv_eta,
            inv_split,
        })
    }

    /// Combinatoric group of `(frame, min_elements)` members.
    pub(crate) fn add_combinatoric_group_of(
        &mut self,
        name: &str,
        members: &[(FrameId, usize)],
        exclusive: bool,
    ) -> Result<GroupId, RjrError> {
        let group = self.add_combinatoric_group(name);
        for &(frame, min_elements) in members {
            self.add_frame_to_group(group, frame)?;
            self.set_min_elements(group, frame, min_elements, exclusive)?;
        }
        Ok(group)
    }

    /// `MinMassesSqComb` jigsaw dividing objects between two `frames` so that the
    /// visible parts of the two `hemispheres` have minimal squared masses.
    pub(crate) fn add_hemisphere_comb_jigsaw(
        &mut self,
        name: &str,
        group: GroupId,
        frames: [FrameId; 2],
        hemispheres: [FrameId; 2],
    ) -> Result<JigsawId, RjrError> {
        let jigsaw = self.add_min_masses_sq_comb_jigsaw(name, group, 2, 2)?;
        for slot in 0..2 {
            self.add_comb_frame(jigsaw, frames[slot], slot)?;
            for visible in self.visible_descendants(hemispheres[slot])? {
                self.add_object_frame(jigsaw, visible, slot)?;
            }
        }
        Ok(jigsaw)
    }
}

impl LabTree {
    /// Constructs the `JetsLeps_ISR` ISR-recoil (jets + leptons + MET) RJR
    /// decay tree directly via [`TreeBuilder`].
    pub fn jets_leps_isr() -> (Self, JetsLepsIsrHandles) {
        build_jets_leps_isr().expect("valid JetsLeps_ISR topology")
    }

    /// Constructs the leptonic `Leps_ISR` ISR-recoil (leptons + ungrouped ISR jet recoil)
    /// RJR decay tree directly via [`TreeBuilder`].
    pub fn leps_isr() -> (Self, LepsIsrHandles) {
        build_leps_isr().expect("valid Leps_ISR topology")
    }
}

fn build_jets_leps_isr() -> Result<(LabTree, JetsLepsIsrHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let cm = b.add_decay_frame("CM", lab)?;
    let s = b.add_decay_frame("S", cm)?;
    let isr = b.add_visible_frame("ISR", cm)?;
    let x2a = b.add_decay_frame("X2a", s)?;
    let x2b = b.add_decay_frame("X2b", s)?;

    let s_ja = b.add_self_assembling_frame("sJa", x2a)?;
    let s_la = b.add_self_assembling_frame("sLa", x2a)?;
    let x1a = b.add_invisible_frame("X1a", x2a)?;

    let s_jb = b.add_self_assembling_frame("sJb", x2b)?;
    let s_lb = b.add_self_assembling_frame("sLb", x2b)?;
    let x1b = b.add_invisible_frame("X1b", x2b)?;

    let ja = b.add_visible_frame("Ja", s_ja)?;
    let la = b.add_visible_frame("La", s_la)?;
    let jb = b.add_visible_frame("Jb", s_jb)?;
    let lb = b.add_visible_frame("Lb", s_lb)?;

    let min_masses_sq = JigsawKind::MinMassesSqInv { n_pairs: 2 };
    let InvisiblePair {
        inv,
        inv_m,
        inv_eta,
        inv_split,
    } = b.add_invisible_pair(s, min_masses_sq, [(x2a, x1a), (x2b, x1b)])?;

    let comb_j = b.add_combinatoric_group_of("COMB_J", &[(isr, 1), (ja, 0), (jb, 0)], false)?;
    let comb_split_isr = b.add_min_masses_sq_comb_jigsaw("CombSplitSq_ISR", comb_j, 2, 2)?;
    b.set_jigsaw_transverse(comb_split_isr, true, Vec3::Z_AXIS)?;
    b.add_comb_frame(comb_split_isr, isr, 0)?;
    b.add_comb_frame(comb_split_isr, ja, 1)?;
    b.add_comb_frame(comb_split_isr, jb, 1)?;
    b.add_object_frame(comb_split_isr, isr, 0)?;
    b.add_object_frame(comb_split_isr, s, 1)?;
    let comb_split_j =
        b.add_hemisphere_comb_jigsaw("CombSplitSq_J", comb_j, [ja, jb], [x2a, x2b])?;

    let comb_l = b.add_combinatoric_group_of("COMB_L", &[(la, 0), (lb, 0)], false)?;
    let comb_split_l = b.add_hemisphere_comb_jigsaw("CombSplit_L", comb_l, [la, lb], [x2a, x2b])?;

    let handles = JetsLepsIsrHandles {
        lab,
        cm,
        s,
        isr,
        x2a,
        x2b,
        s_ja,
        s_jb,
        s_la,
        s_lb,
        ja,
        jb,
        la,
        lb,
        x1a,
        x1b,
        inv,
        comb_j,
        comb_l,
        inv_m,
        inv_eta,
        inv_split,
        comb_split_isr,
        comb_split_j,
        comb_split_l,
    };
    Ok((b.build()?, handles))
}

fn build_leps_isr() -> Result<(LabTree, LepsIsrHandles), RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let cm = b.add_decay_frame("CM", lab)?;
    let s = b.add_decay_frame("S", cm)?;
    let isr = b.add_visible_frame("ISR", cm)?;
    let x2a = b.add_decay_frame("X2a", s)?;
    let x2b = b.add_decay_frame("X2b", s)?;

    let s_la = b.add_self_assembling_frame("sLa", x2a)?;
    let x1a = b.add_invisible_frame("X1a", x2a)?;
    let s_lb = b.add_self_assembling_frame("sLb", x2b)?;
    let x1b = b.add_invisible_frame("X1b", x2b)?;
    let la = b.add_visible_frame("La", s_la)?;
    let lb = b.add_visible_frame("Lb", s_lb)?;

    let min_masses_sq = JigsawKind::MinMassesSqInv { n_pairs: 2 };
    let InvisiblePair {
        inv,
        inv_m,
        inv_eta,
        inv_split,
    } = b.add_invisible_pair(s, min_masses_sq, [(x2a, x1a), (x2b, x1b)])?;

    let comb_l = b.add_combinatoric_group_of("COMB_L", &[(la, 0), (lb, 0)], false)?;
    let comb_split_l = b.add_hemisphere_comb_jigsaw("CombSplit_L", comb_l, [la, lb], [la, lb])?;

    let handles = LepsIsrHandles {
        lab,
        cm,
        s,
        isr,
        x2a,
        x2b,
        s_la,
        s_lb,
        la,
        lb,
        x1a,
        x1b,
        inv,
        comb_l,
        inv_m,
        inv_eta,
        inv_split,
        comb_split_l,
    };
    Ok((b.build()?, handles))
}

/// Typed frame, group, and jigsaw handles returned by [`LabTree::jets_leps_isr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JetsLepsIsrHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `CM` decay frame.
    pub cm: FrameId,
    /// `S` sparticle system decay frame.
    pub s: FrameId,
    /// `ISR` visible jet frame.
    pub isr: FrameId,
    /// `X2a` hemisphere-a sparticle decay frame.
    pub x2a: FrameId,
    /// `X2b` hemisphere-b sparticle decay frame.
    pub x2b: FrameId,
    /// `sJa` self-assembling jet frame on side a.
    pub s_ja: FrameId,
    /// `sJb` self-assembling jet frame on side b.
    pub s_jb: FrameId,
    /// `sLa` self-assembling lepton frame on side a.
    pub s_la: FrameId,
    /// `sLb` self-assembling lepton frame on side b.
    pub s_lb: FrameId,
    /// `Ja` visible jet frame on side a.
    pub ja: FrameId,
    /// `Jb` visible jet frame on side b.
    pub jb: FrameId,
    /// `La` visible lepton frame on side a.
    pub la: FrameId,
    /// `Lb` visible lepton frame on side b.
    pub lb: FrameId,
    /// `X1a` invisible LSP frame on side a.
    pub x1a: FrameId,
    /// `X1b` invisible LSP frame on side b.
    pub x1b: FrameId,
    /// `INV` invisible group.
    pub inv: GroupId,
    /// `COMB_J` jet combinatoric group.
    pub comb_j: GroupId,
    /// `COMB_L` lepton combinatoric group.
    pub comb_l: GroupId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`MinMassesSqInvJigsaw`).
    pub inv_split: JigsawId,
    /// `CombSplitSq_ISR` (transverse `MinMassesSqCombJigsaw`).
    pub comb_split_isr: JigsawId,
    /// `CombSplitSq_J` (`MinMassesSqCombJigsaw`).
    pub comb_split_j: JigsawId,
    /// `CombSplit_L` (`MinMassesSqCombJigsaw`).
    pub comb_split_l: JigsawId,
}

/// Typed frame, group, and jigsaw handles returned by [`LabTree::leps_isr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LepsIsrHandles {
    /// Root `LAB` frame.
    pub lab: FrameId,
    /// `CM` decay frame.
    pub cm: FrameId,
    /// `S` sparticle system decay frame.
    pub s: FrameId,
    /// Ungrouped `ISR` visible frame (total jet recoil).
    pub isr: FrameId,
    /// `X2a` hemisphere-a sparticle decay frame.
    pub x2a: FrameId,
    /// `X2b` hemisphere-b sparticle decay frame.
    pub x2b: FrameId,
    /// `sLa` self-assembling lepton frame on side a.
    pub s_la: FrameId,
    /// `sLb` self-assembling lepton frame on side b.
    pub s_lb: FrameId,
    /// `La` visible lepton frame on side a.
    pub la: FrameId,
    /// `Lb` visible lepton frame on side b.
    pub lb: FrameId,
    /// `X1a` invisible LSP frame on side a.
    pub x1a: FrameId,
    /// `X1b` invisible LSP frame on side b.
    pub x1b: FrameId,
    /// `INV` invisible group.
    pub inv: GroupId,
    /// `COMB_L` lepton combinatoric group.
    pub comb_l: GroupId,
    /// `InvM` (`SetMassInvJigsaw`).
    pub inv_m: JigsawId,
    /// `InvEta` (`SetRapidityInvJigsaw`).
    pub inv_eta: JigsawId,
    /// `InvSplit` (`MinMassesSqInvJigsaw`).
    pub inv_split: JigsawId,
    /// `CombSplit_L` (`MinMassesSqCombJigsaw`).
    pub comb_split_l: JigsawId,
}
