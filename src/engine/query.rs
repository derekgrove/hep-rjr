//! Arbitrary-frame boost and kinematic queries on a reconstructed tree.

use core::f64::consts::PI;

use crate::engine::frame::{FrameId, FrameKind, SolvedFrame, MIN_FRAME_ENERGY};
use crate::engine::state::Charge;
use crate::error::RjrError;
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};

/// Computes the exact edge-boost list along the unique tree path from `from` to
/// `to` via their lowest common ancestor (matching `RestFrame::FindPathToFrame`,
/// `RestFrame.cc:379-407`).
pub(crate) fn path_boosts_lca(
    solved: &[SolvedFrame],
    from: FrameId,
    to: FrameId,
) -> Result<Vec<Vec3>, RjrError> {
    if from.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: from.0 });
    }
    if to.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: to.0 });
    }
    if from == to {
        return Ok(Vec::new());
    }

    let from_chain = ancestors_from_root(solved, from);
    let to_chain = ancestors_from_root(solved, to);

    let mut common = 0usize;
    let min_len = from_chain.len().min(to_chain.len());
    while common < min_len && from_chain[common] == to_chain[common] {
        common += 1;
    }
    if common == 0 {
        return Err(RjrError::InvalidTopology {
            message: format!("no tree path between frames {from} and {to}"),
        });
    }

    let mut boosts = Vec::new();
    for &node in from_chain[common..].iter().rev() {
        boosts.push(solved[node.0].parent_boost);
    }
    for &node in &to_chain[common..] {
        boosts.push(-solved[node.0].parent_boost);
    }

    Ok(boosts)
}

fn ancestors_from_root(solved: &[SolvedFrame], mut node: FrameId) -> Vec<FrameId> {
    let mut chain = Vec::new();
    let mut guard = 0usize;
    loop {
        chain.push(node);
        guard += 1;
        if guard > solved.len() + 1 {
            break;
        }
        match solved[node.0].parent {
            Some(p) => node = p,
            None => break,
        }
    }
    chain.reverse();
    chain
}

/// Exact `RestFrame::GetFourVector(ref_frame)` (`RestFrame.cc:451-488`).
pub(crate) fn query_four_vector_in(
    solved: &[SolvedFrame],
    frame: FrameId,
    ref_frame: FrameId,
) -> Result<FourVector, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    let mut v = sf.p_in_prod;
    if v.e <= MIN_FRAME_ENERGY {
        return Ok(FourVector::ZERO);
    }
    if ref_frame == sf.prod_frame {
        return Ok(v);
    }
    let boosts = path_boosts_lca(solved, sf.prod_frame, ref_frame)?;
    for b in boosts {
        if is_valid_boost(b) {
            v.boost_in_place(-b);
        }
    }
    Ok(v)
}

/// Exact `RestFrame::GetFourVector(P, def_frame)` (`RestFrame.cc:595-631`).
pub(crate) fn query_boost_four_vector(
    solved: &[SolvedFrame],
    mut p: FourVector,
    from_frame: FrameId,
    to_frame: FrameId,
) -> Result<FourVector, RjrError> {
    if from_frame == to_frame {
        if from_frame.0 >= solved.len() {
            return Err(RjrError::UnknownFrame { id: from_frame.0 });
        }
        return Ok(p);
    }
    let boosts = path_boosts_lca(solved, from_frame, to_frame)?;
    for b in boosts {
        if is_valid_boost(b) {
            p.boost_in_place(-b);
        }
    }
    Ok(p)
}

/// Exact `RestFrame::GetVisibleFourVector(ref_frame)` (`RestFrame.cc:490-515`).
pub(crate) fn query_visible_four_vector_in(
    solved: &[SolvedFrame],
    frame: FrameId,
    ref_frame: FrameId,
) -> Result<FourVector, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    if sf.kind.is_visible() {
        return query_four_vector_in(solved, frame, ref_frame);
    }
    let mut sum = FourVector::ZERO;
    for &c in &sf.children {
        let mut vis = Vec::new();
        collect_solved_frames_dfs(solved, c, Some(FrameKind::Visible), &mut vis);
        for vf in vis {
            sum += query_four_vector_in(solved, vf, ref_frame)?;
        }
    }
    Ok(sum)
}

/// Exact `RestFrame::GetInvisibleFourVector(ref_frame)` (`RestFrame.cc:517-542`).
pub(crate) fn query_invisible_four_vector_in(
    solved: &[SolvedFrame],
    frame: FrameId,
    ref_frame: FrameId,
) -> Result<FourVector, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if ref_frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ref_frame.0 });
    }
    if sf.kind.is_invisible() {
        return query_four_vector_in(solved, frame, ref_frame);
    }
    let mut sum = FourVector::ZERO;
    for &c in &sf.children {
        let mut inv = Vec::new();
        collect_solved_frames_dfs(solved, c, Some(FrameKind::Invisible), &mut inv);
        for iv in inv {
            sum += query_four_vector_in(solved, iv, ref_frame)?;
        }
    }
    Ok(sum)
}

/// Exact Wigner-free parallel-then-perpendicular `RestFrame::GetTransverseFourVector`
/// (`RestFrame.cc:633-671`).
pub(crate) fn query_transverse_four_vector(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    ref_frame: FrameId,
    axis_frame: FrameId,
    axis: Vec3,
) -> Result<FourVector, RjrError> {
    let axis_u = axis.unit();
    if ref_frame == axis_frame {
        let v = query_four_vector_in(solved, frame, ref_frame)?;
        return Ok(v.transverse_projected(axis_u));
    }

    let mut p_this = query_four_vector_in(solved, frame, axis_frame)?;
    let mut p_frame = if ref_frame == lab_id {
        let pf = query_four_vector_in(solved, axis_frame, ref_frame)?;
        FourVector::from_vect_m(-pf.vect(), pf.m())
    } else {
        query_four_vector_in(solved, ref_frame, axis_frame)?
    };

    if p_frame.e == 0.0 {
        return Ok(p_this.transverse_projected(axis_u));
    }

    let boost_par = axis_u.scale(p_frame.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_frame.boost_in_place(-boost_par);
    let boost_perp = p_frame.boost_vector();
    p_this.boost_in_place(-boost_perp);

    Ok(p_this.transverse_projected(axis_u))
}

/// Exact `RestFrame::GetCosDecayAngle` (`RestFrame.cc:912-931`).
pub(crate) fn query_cos_decay_angle(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    child: Option<FrameId>,
    lab_axis: Vec3,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let v1 = if frame == lab_id {
        lab_axis
    } else {
        sf.parent_boost.unit()
    };
    let target = match child {
        Some(c) => c,
        None => {
            if sf.children.is_empty() {
                return Ok(0.0);
            }
            sf.children[0]
        }
    };
    let v2 = query_four_vector_in(solved, target, frame)?.vect().unit();
    Ok(v1.dot(v2))
}

/// Exact `RestFrame::GetDecayPlaneNormalVector` (`RestFrame.cc:933-975`).
pub(crate) fn query_decay_plane_normal(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    child: Option<FrameId>,
    lab_axis: Vec3,
) -> Result<Vec3, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let target = match child {
        Some(c) => c,
        None => {
            if sf.children.is_empty() {
                return Ok(lab_axis);
            }
            sf.children[0]
        }
    };

    let (v1, v2) = if frame != lab_id {
        let parent = sf.parent.unwrap_or(lab_id);
        let p1 = query_four_vector_in(solved, target, parent)?.vect();
        let p2 = query_four_vector_in(solved, frame, parent)?.vect();
        (p1, p2)
    } else {
        let p1 = query_four_vector_in(solved, target, frame)?.vect().unit();
        (p1, lab_axis)
    };

    let ret = v1.cross(v2);
    if ret.mag() > 0.0 {
        return Ok(ret.unit());
    }
    for try_v in [Vec3::X_AXIS, Vec3::Y_AXIS, Vec3::Z_AXIS] {
        let r = v1.cross(try_v);
        if r.mag() > 0.0 {
            return Ok(r.unit());
        }
    }
    Ok(lab_axis)
}

/// Exact `RestFrame::GetDeltaPhiDecayPlanes` (`RestFrame.cc:977-995`).
pub(crate) fn query_delta_phi_decay_planes(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    other: FrameId,
    lab_axis: Vec3,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.is_empty() {
        return Ok(0.0);
    }
    let n_other = query_decay_plane_normal(solved, lab_id, other, None, lab_axis)?;
    let n_this = query_decay_plane_normal(solved, lab_id, frame, None, lab_axis)?;
    let mut dphi = n_this.angle(n_other);
    let p_other = query_four_vector_in(solved, other, frame)?.vect();
    if p_other.cross(n_other).dot(n_this) < 0.0 {
        dphi = 2.0 * PI - dphi;
    }
    Ok(dphi)
}

/// Exact `RestFrame::GetDeltaPhiDecayAngle` (`RestFrame.cc:997-1021`).
pub(crate) fn query_delta_phi_decay_angle(
    solved: &[SolvedFrame],
    lab_id: FrameId,
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if frame == lab_id || sf.children.is_empty() {
        return Ok(0.0);
    }
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    let mut p_child = query_four_vector_in(solved, sf.children[0], ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_child.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p_child.boost_in_place(-boost_perp);

    let v1 = boost_perp - axis_u.scale(boost_perp.dot(axis_u));
    let v2 = p_child.vect() - axis_u.scale(p_child.vect().dot(axis_u));
    Ok(v1.angle(v2))
}

/// Exact `RestFrame::GetDeltaPhiBoostVisible` (`RestFrame.cc:1026-1046`).
pub(crate) fn query_delta_phi_boost_visible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let mut p_vis = query_visible_four_vector_in(solved, frame, ref_frame)?;
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_vis.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p_vis.boost_in_place(-boost_perp);

    let v = p_vis.vect() - axis_u.scale(p_vis.vect().dot(axis_u));
    Ok(v.angle(boost_perp))
}

/// Exact `RestFrame::GetDeltaPhiDecayVisible` (`RestFrame.cc:1052-1079`).
pub(crate) fn query_delta_phi_decay_visible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.is_empty() {
        return Ok(0.0);
    }
    let mut p_vis = query_visible_four_vector_in(solved, frame, ref_frame)?;
    let mut p_child = query_four_vector_in(solved, sf.children[0], ref_frame)?;
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p_vis.boost_in_place(-boost_par);
    p_child.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p_vis.boost_in_place(-boost_perp);
    p_child.boost_in_place(-boost_perp);

    let vv = p_vis.vect() - axis_u.scale(p_vis.vect().dot(axis_u));
    let vc = p_child.vect() - axis_u.scale(p_child.vect().dot(axis_u));
    Ok(vv.angle(vc))
}

/// Exact `RestFrame::GetDeltaPhiVisible` (`RestFrame.cc:1084-1111`).
pub(crate) fn query_delta_phi_visible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.len() != 2 {
        return Ok(0.0);
    }
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    let mut p1 = query_visible_four_vector_in(solved, sf.children[0], ref_frame)?;
    let mut p2 = query_visible_four_vector_in(solved, sf.children[1], ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p1.boost_in_place(-boost_par);
    p2.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p1.boost_in_place(-boost_perp);
    p2.boost_in_place(-boost_perp);

    let v1 = p1.vect() - axis_u.scale(p1.vect().dot(axis_u));
    let v2 = p2.vect() - axis_u.scale(p2.vect().dot(axis_u));
    Ok(v1.angle(v2))
}

/// Azimuthal angle between the invisible descendants of `frame`'s two children
/// in `frame`'s transverse rest frame perpendicular to `axis`.
pub(crate) fn query_delta_phi_invisible(
    solved: &[SolvedFrame],
    frame: FrameId,
    axis: Vec3,
    ref_frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.children.len() != 2 {
        return Ok(0.0);
    }
    let mut p_this = query_four_vector_in(solved, frame, ref_frame)?;
    let mut p1 = query_invisible_four_vector_in(solved, sf.children[0], ref_frame)?;
    let mut p2 = query_invisible_four_vector_in(solved, sf.children[1], ref_frame)?;
    if p_this.e == 0.0 {
        return Ok(0.0);
    }

    let axis_u = axis.unit();
    let boost_par = axis_u.scale(p_this.boost_vector().dot(axis_u));
    p_this.boost_in_place(-boost_par);
    p1.boost_in_place(-boost_par);
    p2.boost_in_place(-boost_par);
    let boost_perp = p_this.boost_vector();
    p1.boost_in_place(-boost_perp);
    p2.boost_in_place(-boost_perp);

    let v1 = p1.vect() - axis_u.scale(p1.vect().dot(axis_u));
    let v2 = p2.vect() - axis_u.scale(p2.vect().dot(axis_u));
    Ok(v1.angle(v2))
}

/// Exact `RestFrame::GetVisibleShape` (`RestFrame.cc:826-847`).
pub(crate) fn query_visible_shape(solved: &[SolvedFrame], frame: FrameId) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let n = sf.children.len();
    let mut ps = Vec::with_capacity(n);
    let mut p_sum = 0.0;
    for &c in &sf.children {
        let v = query_visible_four_vector_in(solved, c, frame)?;
        p_sum += v.p();
        ps.push(v.vect());
    }
    if p_sum <= 0.0 {
        return Ok(0.0);
    }
    let mut x_sum = 0.0;
    for i in 0..n.saturating_sub(1) {
        let m1 = ps[i].mag();
        for j in (i + 1)..n {
            let m2 = ps[j].mag();
            x_sum += (m1 + m2) * (m1 + m2) - (ps[i] - ps[j]).mag2();
        }
    }
    Ok(if x_sum > 0.0 {
        x_sum.sqrt() / p_sum
    } else {
        0.0
    })
}

/// Scalar sum of child visible momenta in `frame` (`RestFrame::GetSumVisibleMomentum`).
pub(crate) fn query_sum_visible_momentum(
    solved: &[SolvedFrame],
    frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let mut sum = 0.0;
    for &c in &sf.children {
        sum += query_visible_four_vector_in(solved, c, frame)?.p();
    }
    Ok(sum)
}

/// Scalar sum of child invisible momenta in `frame` (`RestFrame::GetSumInvisibleMomentum`).
pub(crate) fn query_sum_invisible_momentum(
    solved: &[SolvedFrame],
    frame: FrameId,
) -> Result<f64, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let mut sum = 0.0;
    for &c in &sf.children {
        sum += query_invisible_four_vector_in(solved, c, frame)?.p();
    }
    Ok(sum)
}

/// Reconstructed electric charge of `frame` (`RestFrame::GetCharge`):
/// for visible frames returns stored charge; for invisible frames returns `0`;
/// for decay/self-assembling/lab frames sums all visible descendants' charges.
pub(crate) fn query_charge(solved: &[SolvedFrame], frame: FrameId) -> Result<Charge, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    if sf.kind.is_visible() {
        return Ok(sf.charge);
    }
    if sf.kind.is_invisible() {
        return Ok(Charge::ZERO);
    }
    let mut vis = Vec::new();
    collect_solved_frames_dfs(solved, frame, Some(FrameKind::Visible), &mut vis);
    let mut total = Charge::ZERO;
    for vf in vis {
        total += solved[vf.0].charge;
    }
    Ok(total)
}

/// Depth of `frame` below the root lab frame (`0` for `lab_frame`).
pub(crate) fn query_depth(solved: &[SolvedFrame], frame: FrameId) -> Result<usize, RjrError> {
    if frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: frame.0 });
    }
    let mut depth = 0usize;
    let mut cur = frame;
    while let Some(p) = solved[cur.0].parent {
        depth += 1;
        cur = p;
        if depth > solved.len() {
            break;
        }
    }
    Ok(depth)
}

/// Relative depth of `descendant` beneath `ancestor` (`RestFrame::GetFrameDepth`),
/// returning `Some(0)` if `ancestor == descendant`, `Some(d)` if `descendant` lies
/// `d` edges below `ancestor`, or `None` if `descendant` is not in `ancestor`'s subtree.
pub(crate) fn query_frame_depth(
    solved: &[SolvedFrame],
    ancestor: FrameId,
    descendant: FrameId,
) -> Result<Option<usize>, RjrError> {
    if ancestor.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: ancestor.0 });
    }
    if descendant.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: descendant.0 });
    }
    let mut depth = 0usize;
    let mut cur = descendant;
    loop {
        if cur == ancestor {
            return Ok(Some(depth));
        }
        match solved[cur.0].parent {
            Some(p) => {
                depth += 1;
                cur = p;
                if depth > solved.len() {
                    return Ok(None);
                }
            }
            None => return Ok(None),
        }
    }
}

/// Returns the frame at `depth` edges below `ancestor` along the path toward
/// `target` (`RestFrame::GetFrameAtDepth`).
pub(crate) fn query_frame_at_depth(
    solved: &[SolvedFrame],
    ancestor: FrameId,
    depth: usize,
    target: FrameId,
) -> Result<Option<FrameId>, RjrError> {
    let Some(total_depth) = query_frame_depth(solved, ancestor, target)? else {
        return Ok(None);
    };
    if depth == 0 || depth > total_depth {
        return Ok(None);
    }
    let mut cur = target;
    for _ in 0..(total_depth - depth) {
        match solved[cur.0].parent {
            Some(p) => cur = p,
            None => return Ok(None),
        }
    }
    Ok(Some(cur))
}

/// Returns the first sibling of `frame` (`RestFrame::GetSiblingFrame`).
pub(crate) fn query_sibling_frame(
    solved: &[SolvedFrame],
    frame: FrameId,
) -> Result<Option<FrameId>, RjrError> {
    let sf = solved
        .get(frame.0)
        .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
    let Some(parent) = sf.parent else {
        return Ok(None);
    };
    Ok(solved[parent.0]
        .children
        .iter()
        .copied()
        .find(|&c| c != frame))
}

/// Collects all descendant frames of `frame` (including `frame` itself if matching
/// `filter`) in depth-first pre-order (`RestFrame::GetListFrames`).
pub(crate) fn query_descendants(
    solved: &[SolvedFrame],
    frame: FrameId,
    filter: Option<FrameKind>,
) -> Result<Vec<FrameId>, RjrError> {
    if frame.0 >= solved.len() {
        return Err(RjrError::UnknownFrame { id: frame.0 });
    }
    let mut out = Vec::new();
    collect_solved_frames_dfs(solved, frame, filter, &mut out);
    Ok(out)
}

fn collect_solved_frames_dfs(
    solved: &[SolvedFrame],
    node: FrameId,
    filter: Option<FrameKind>,
    out: &mut Vec<FrameId>,
) {
    if out.contains(&node) {
        return;
    }
    if filter.is_none() || filter == Some(solved[node.0].kind) {
        out.push(node);
    }
    for &c in &solved[node.0].children {
        collect_solved_frames_dfs(solved, c, filter, out);
    }
}
