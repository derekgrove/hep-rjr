//! Truth-level kinematics of a generated event ([`GeneratedEvent`]).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::Charge;
use crate::error::RjrError;
use crate::gen::tree::{GenFrameId, GenFrameKind};
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub(super) struct GeneratedFrame {
    pub(super) id: GenFrameId,
    pub(super) name: String,
    pub(super) kind: GenFrameKind,
    pub(super) parent: Option<GenFrameId>,
    pub(super) children: Vec<GenFrameId>,
    pub(super) prod_frame: GenFrameId,
    pub(super) p_in_prod: FourVector,
    pub(super) p_in_lab: FourVector,
    pub(super) parent_boost: Vec3,
    pub(super) mass: f64,
    pub(super) charge: Charge,
    pub(super) tags: u64,
}

/// Truth-level kinematics of a single generated Monte Carlo event from [`GenTree`](crate::gen::GenTree).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GeneratedEvent {
    pub(super) lab_frame: GenFrameId,
    pub(super) frames: Vec<GeneratedFrame>,
}

impl GeneratedEvent {
    /// Returns the root lab frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> GenFrameId {
        self.lab_frame
    }

    /// Returns the number of frames in this event.
    #[inline]
    pub fn n_frames(&self) -> usize {
        self.frames.len()
    }

    /// Returns the name of generator frame `frame`.
    pub fn frame_name(&self, frame: GenFrameId) -> Result<&str, RjrError> {
        self.frames
            .get(frame.0)
            .map(|f| f.name.as_str())
            .ok_or(RjrError::UnknownFrame { id: frame.0 })
    }

    /// Looks up a generator frame identifier by name in this event.
    pub fn frame_by_name(&self, name: &str) -> Option<GenFrameId> {
        self.frames.iter().find(|f| f.name == name).map(|f| f.id)
    }

    /// Returns the laboratory-frame four-vector of `frame`.
    pub fn four_vector(&self, frame: GenFrameId) -> Result<FourVector, RjrError> {
        self.frames
            .get(frame.0)
            .map(|f| f.p_in_lab)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })
    }

    /// Returns the four-vector of `frame` evaluated in the rest frame of
    /// `ref_frame` via the exact LCA tree-edge boost chain.
    pub fn four_vector_in(
        &self,
        frame: GenFrameId,
        ref_frame: GenFrameId,
    ) -> Result<FourVector, RjrError> {
        gen_query_four_vector_in(&self.frames, frame, ref_frame)
    }

    /// Returns the exact generated invariant mass of `frame`.
    pub fn mass(&self, frame: GenFrameId) -> Result<f64, RjrError> {
        self.frames
            .get(frame.0)
            .map(|f| f.mass)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })
    }

    /// Returns the electric charge of `frame` (summing visible descendants for
    /// composite decay frames).
    pub fn charge(&self, frame: GenFrameId) -> Result<Charge, RjrError> {
        let gf = self
            .frames
            .get(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if gf.kind.is_visible() {
            return Ok(gf.charge);
        }
        if gf.kind.is_invisible() {
            return Ok(Charge::ZERO);
        }
        let mut total = Charge::ZERO;
        let mut stack = vec![frame];
        while let Some(cur) = stack.pop() {
            let f = &self.frames[cur.0];
            if f.kind.is_visible() {
                total += f.charge;
            } else {
                for &c in &f.children {
                    stack.push(c);
                }
            }
        }
        Ok(total)
    }

    /// Returns the user metadata tag bitmask configured on `frame`.
    pub fn tags(&self, frame: GenFrameId) -> Result<u64, RjrError> {
        self.frames
            .get(frame.0)
            .map(|f| f.tags)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })
    }

    /// Returns the truth missing transverse momentum vector `(sum_px, sum_py, 0.0)`
    /// obtained by summing all terminal [`GenFrameKind::InvisibleGen`] lab
    /// transverse momenta.
    pub fn met(&self) -> Vec3 {
        let mut px = 0.0;
        let mut py = 0.0;
        for f in &self.frames {
            if f.kind.is_invisible() {
                px += f.p_in_lab.px;
                py += f.p_in_lab.py;
            }
        }
        Vec3::new(px, py, 0.0)
    }

    /// Returns the sum of all terminal [`GenFrameKind::InvisibleGen`] lab four-vectors.
    pub fn invisible_momentum_sum(&self) -> FourVector {
        let mut sum = FourVector::ZERO;
        for f in &self.frames {
            if f.kind.is_invisible() {
                sum += f.p_in_lab;
            }
        }
        sum
    }

    /// Returns all terminal [`GenFrameKind::VisibleGen`] frames and their lab
    /// four-vectors in tree index order.
    pub fn visible_four_vectors(&self) -> Vec<(GenFrameId, FourVector)> {
        self.frames
            .iter()
            .filter(|f| f.kind.is_visible())
            .map(|f| (f.id, f.p_in_lab))
            .collect()
    }

    /// Returns all terminal [`GenFrameKind::InvisibleGen`] frames and their lab
    /// four-vectors in tree index order.
    pub fn invisible_four_vectors(&self) -> Vec<(GenFrameId, FourVector)> {
        self.frames
            .iter()
            .filter(|f| f.kind.is_invisible())
            .map(|f| (f.id, f.p_in_lab))
            .collect()
    }

    /// Returns the cosine of `frame`'s decay angle (`cos(theta)` between
    /// `frame`'s parent boost axis and its first child's momentum in `frame`'s
    /// rest frame, matching [`SolvedTree::cos_decay_angle`](crate::engine::SolvedTree::cos_decay_angle)).
    pub fn cos_decay_angle(&self, frame: GenFrameId) -> Result<f64, RjrError> {
        let gf = self
            .frames
            .get(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if gf.children.is_empty() {
            return Ok(0.0);
        }
        let v1 = if frame == self.lab_frame || gf.parent_boost.mag2() == 0.0 {
            Vec3::Z_AXIS
        } else {
            gf.parent_boost.unit()
        };
        let v2 = self.four_vector_in(gf.children[0], frame)?.vect().unit();
        Ok(v1.dot(v2))
    }
}

fn gen_ancestors_from_root(frames: &[GeneratedFrame], mut node: GenFrameId) -> Vec<GenFrameId> {
    let mut chain = Vec::new();
    let mut guard = 0usize;
    loop {
        chain.push(node);
        guard += 1;
        if guard > frames.len() + 1 {
            break;
        }
        match frames[node.0].parent {
            Some(p) => node = p,
            None => break,
        }
    }
    chain.reverse();
    chain
}

fn gen_path_boosts_lca(
    frames: &[GeneratedFrame],
    from: GenFrameId,
    to: GenFrameId,
) -> Result<Vec<Vec3>, RjrError> {
    if from.0 >= frames.len() {
        return Err(RjrError::UnknownFrame { id: from.0 });
    }
    if to.0 >= frames.len() {
        return Err(RjrError::UnknownFrame { id: to.0 });
    }
    if from == to {
        return Ok(Vec::new());
    }
    let from_chain = gen_ancestors_from_root(frames, from);
    let to_chain = gen_ancestors_from_root(frames, to);

    let mut common = 0usize;
    let min_len = from_chain.len().min(to_chain.len());
    while common < min_len && from_chain[common] == to_chain[common] {
        common += 1;
    }
    if common == 0 {
        return Err(RjrError::InvalidTopology {
            message: format!("no tree path between generator frames {from} and {to}"),
        });
    }

    let mut boosts = Vec::new();
    for &node in from_chain[common..].iter().rev() {
        boosts.push(frames[node.0].parent_boost);
    }
    for &node in &to_chain[common..] {
        boosts.push(-frames[node.0].parent_boost);
    }
    Ok(boosts)
}

pub(super) fn gen_query_four_vector_in(
    frames: &[GeneratedFrame],
    frame: GenFrameId,
    ref_frame: GenFrameId,
) -> Result<FourVector, RjrError> {
    let gf = frames
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= frames.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    let mut v = gf.p_in_prod;
    if ref_frame == gf.prod_frame {
        return Ok(v);
    }
    let boosts = gen_path_boosts_lca(frames, gf.prod_frame, ref_frame)?;
    for b in boosts {
        if is_valid_boost(b) {
            v.boost_in_place(-b);
        }
    }
    Ok(v)
}
