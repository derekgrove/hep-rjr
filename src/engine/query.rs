//! [`SolvedTree`]: arbitrary-frame boost and kinematic queries on a reconstructed event.

use core::f64::consts::PI;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "serde")]
use crate::engine::errors::ensure_topology;
use crate::engine::errors::invalid_topology;
use crate::engine::frame::{FrameId, FrameKind, SolvedFrame, MIN_FRAME_ENERGY};
use crate::engine::group::GroupId;
use crate::engine::state::{Charge, StateId};
use crate::error::RjrError;
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};

/// Result of analyzing one event with a [`LabTree`](crate::engine::frame::LabTree), supporting arbitrary-frame
/// LCA four-vector queries, transverse projections, decay angles, per-edge
/// boosts, and combinatoric element assignments.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(try_from = "SolvedTreeRaw")
)]
pub struct SolvedTree {
    pub(crate) lab_frame: FrameId,
    pub(crate) frames: Vec<SolvedFrame>,
    pub(crate) group_element_states: Vec<Vec<StateId>>,
    pub(crate) group_element_frames: Vec<Vec<Option<FrameId>>>,
    pub(crate) group_frame_elements: Vec<Vec<(FrameId, Vec<usize>)>>,
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct SolvedTreeRaw {
    lab_frame: FrameId,
    frames: Vec<SolvedFrame>,
    group_element_states: Vec<Vec<StateId>>,
    group_element_frames: Vec<Vec<Option<FrameId>>>,
    group_frame_elements: Vec<Vec<(FrameId, Vec<usize>)>>,
}

#[cfg(feature = "serde")]
impl TryFrom<SolvedTreeRaw> for SolvedTree {
    type Error = RjrError;

    fn try_from(raw: SolvedTreeRaw) -> Result<Self, Self::Error> {
        let n_frames = raw.frames.len();
        ensure_topology(n_frames > 0, || "SolvedTree has no frames".to_owned())?;
        ensure_topology(raw.lab_frame.0 < n_frames, || {
            format!(
                "SolvedTree lab_frame {} is out of bounds (n_frames={n_frames})",
                raw.lab_frame
            )
        })?;
        ensure_topology(raw.frames[raw.lab_frame.0].parent.is_none(), || {
            "SolvedTree lab_frame must not have a parent".to_owned()
        })?;

        for (i, frame) in raw.frames.iter().enumerate() {
            ensure_topology(frame.id == FrameId(i), || {
                format!(
                    "SolvedTree frame at index {i} has mismatched id {}",
                    frame.id
                )
            })?;
            ensure_topology(frame.prod_frame.0 < n_frames, || {
                format!(
                    "SolvedTree frame '{}' has out-of-bounds prod_frame {}",
                    frame.name, frame.prod_frame
                )
            })?;
            ensure_topology(frame.children.len() == frame.child_boosts.len(), || {
                format!(
                    "SolvedTree frame '{}' children count ({}) != child_boosts count ({})",
                    frame.name,
                    frame.children.len(),
                    frame.child_boosts.len()
                )
            })?;
            if i != raw.lab_frame.0 {
                let parent = frame.parent.ok_or_else(|| {
                    invalid_topology(format!(
                        "SolvedTree non-lab frame '{}' has no parent",
                        frame.name
                    ))
                })?;
                ensure_topology(parent.0 < n_frames, || {
                    format!(
                        "SolvedTree frame '{}' has out-of-bounds parent {parent}",
                        frame.name
                    )
                })?;
            }
            for (pos, &child) in frame.children.iter().enumerate() {
                ensure_topology(child.0 < n_frames, || {
                    format!(
                        "SolvedTree frame '{}' has out-of-bounds child {child}",
                        frame.name
                    )
                })?;
                ensure_topology(raw.frames[child.0].parent == Some(FrameId(i)), || {
                    format!(
                        "SolvedTree child {child} of frame '{}' does not point back to parent {}",
                        frame.name, frame.id
                    )
                })?;
                ensure_topology(!frame.children[..pos].contains(&child), || {
                    format!(
                        "SolvedTree frame '{}' lists duplicate child {child}",
                        frame.name
                    )
                })?;
            }
        }

        // Verify every frame's parent chain terminates cleanly at `lab_frame` without cycles.
        for start in 0..n_frames {
            let mut cur = start;
            let mut steps = 0usize;
            while let Some(parent) = raw.frames[cur].parent {
                steps += 1;
                ensure_topology(steps < n_frames, || {
                    format!(
                        "SolvedTree parent chain from frame '{}' contains a cycle",
                        raw.frames[start].name
                    )
                })?;
                cur = parent.0;
            }
            ensure_topology(cur == raw.lab_frame.0, || {
                format!(
                    "SolvedTree frame '{}' is not rooted at lab_frame {}",
                    raw.frames[start].name, raw.lab_frame
                )
            })?;
        }

        // Validate group-to-frame lookup tables.
        let n_groups = raw.group_element_states.len();
        ensure_topology(
            raw.group_element_frames.len() == n_groups
                && raw.group_frame_elements.len() == n_groups,
            || "SolvedTree group table lengths do not match".to_owned(),
        )?;
        for g in 0..n_groups {
            let n_elements = raw.group_element_states[g].len();
            ensure_topology(raw.group_element_frames[g].len() == n_elements, || {
                format!(
                    "SolvedTree group {g} element frame count ({}) != element count ({n_elements})",
                    raw.group_element_frames[g].len()
                )
            })?;
            for &assigned in &raw.group_element_frames[g] {
                if let Some(frame) = assigned {
                    ensure_topology(frame.0 < n_frames, || {
                        format!("SolvedTree group {g} references out-of-bounds frame {frame}")
                    })?;
                }
            }
            for (frame, indices) in &raw.group_frame_elements[g] {
                ensure_topology(frame.0 < n_frames, || {
                    format!("SolvedTree group {g} references out-of-bounds frame {frame}")
                })?;
                for &idx in indices {
                    ensure_topology(idx < n_elements, || {
                        format!(
                            "SolvedTree group {g} element index {idx} is out of bounds (n_elements={n_elements})"
                        )
                    })?;
                }
            }
        }

        Ok(Self {
            lab_frame: raw.lab_frame,
            frames: raw.frames,
            group_element_states: raw.group_element_states,
            group_element_frames: raw.group_element_frames,
            group_frame_elements: raw.group_frame_elements,
        })
    }
}

impl SolvedTree {
    /// Returns the root laboratory frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> FrameId {
        self.lab_frame
    }

    /// Returns all reconstructed frames (static frames followed by any
    /// dynamically generated self-assembled frames).
    #[inline]
    pub fn frames(&self) -> &[SolvedFrame] {
        &self.frames
    }

    /// Returns the [`SolvedFrame`] metadata for `id`.
    pub fn frame(&self, id: FrameId) -> Result<&SolvedFrame, RjrError> {
        self.frames
            .get(id.0)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    /// Looks up a reconstructed frame (static or generated) by name.
    pub fn frame_by_name(&self, name: &str) -> Option<FrameId> {
        self.frames.iter().find(|f| f.name == name).map(|f| f.id)
    }

    /// Returns the four-vector of `frame` in the laboratory frame
    /// (`RestFrame::GetFourVector()`).
    pub fn four_vector(&self, frame: FrameId) -> Result<FourVector, RjrError> {
        self.four_vector_in(frame, self.lab_frame)
    }

    /// Returns the four-vector of `frame` evaluated in the rest frame of
    /// `ref_frame` via the exact LCA bare-boost chain (`RestFrame::GetFourVector(ref_frame)`).
    pub fn four_vector_in(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        // RestFrame.cc:451-488
        let sf = self.frame(frame)?;
        self.frame(ref_frame)?;
        if sf.p_in_prod.e <= MIN_FRAME_ENERGY {
            return Ok(FourVector::ZERO);
        }
        self.boost_four_vector(sf.p_in_prod, sf.prod_frame, ref_frame)
    }

    /// Boosts an arbitrary four-vector `p` defined in `from_frame` into `to_frame`
    /// (`RestFrame::GetFourVector(P, def_frame)`).
    pub fn boost_four_vector(
        &self,
        p: FourVector,
        from_frame: FrameId,
        to_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        // RestFrame.cc:595-631; the path runs through the lowest common ancestor
        // (RestFrame::FindPathToFrame, RestFrame.cc:379-407).
        self.frame(from_frame)?;
        self.frame(to_frame)?;
        if from_frame == to_frame {
            return Ok(p);
        }
        let chain_of = |frame| -> Vec<(usize, Vec3)> {
            self.ancestors(frame)
                .map(|f| (f.id.0, f.parent_boost))
                .collect()
        };
        boost_along_tree(p, &chain_of(from_frame), &chain_of(to_frame)).ok_or_else(|| {
            invalid_topology(format!(
                "no tree path between frames {from_frame} and {to_frame}"
            ))
        })
    }

    /// Returns the four-vector of all visible descendants of `frame` evaluated in
    /// the laboratory frame (`RestFrame::GetVisibleFourVector()`).
    pub fn visible_four_vector(&self, frame: FrameId) -> Result<FourVector, RjrError> {
        self.visible_four_vector_in(frame, self.lab_frame)
    }

    /// Returns the four-vector of all visible descendants of `frame` evaluated in
    /// `ref_frame` (`RestFrame::GetVisibleFourVector(ref_frame)`).
    pub fn visible_four_vector_in(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        // RestFrame.cc:490-515
        self.leaf_four_vector_in(frame, FrameKind::Visible, ref_frame)
    }

    /// Returns the four-vector of all invisible descendants of `frame` evaluated
    /// in the laboratory frame (`RestFrame::GetInvisibleFourVector()`).
    pub fn invisible_four_vector(&self, frame: FrameId) -> Result<FourVector, RjrError> {
        self.invisible_four_vector_in(frame, self.lab_frame)
    }

    /// Returns the four-vector of all invisible descendants of `frame` evaluated
    /// in `ref_frame` (`RestFrame::GetInvisibleFourVector(ref_frame)`).
    pub fn invisible_four_vector_in(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        // RestFrame.cc:517-542
        self.leaf_four_vector_in(frame, FrameKind::Invisible, ref_frame)
    }

    /// Returns the invariant mass of `frame` from its stored production-frame
    /// four-vector (`RestFrame::GetMass()`).
    pub fn mass(&self, frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.frame(frame)?.p_in_prod.m())
    }

    /// Returns the reconstructed rational electric [`Charge`] of `frame`
    /// (`RestFrame::GetCharge()`, summing visible descendants for composite frames).
    pub fn charge(&self, frame: FrameId) -> Result<Charge, RjrError> {
        let mut total = Charge::ZERO;
        for f in self.visible_descendants(frame)? {
            total += self.frames[f.0].charge;
        }
        Ok(total)
    }

    /// Returns the energy of `frame` in `ref_frame` (`RestFrame::GetEnergy`).
    pub fn energy_in(&self, frame: FrameId, ref_frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.four_vector_in(frame, ref_frame)?.e)
    }

    /// Returns the momentum magnitude of `frame` in `ref_frame` (`RestFrame::GetMomentum`).
    pub fn momentum_in(&self, frame: FrameId, ref_frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.four_vector_in(frame, ref_frame)?.p())
    }

    /// Returns the velocity boost of `frame` in its parent's rest frame
    /// (`RestFrame::GetBoostInParentFrame`, `Vec3::ZERO` for Lab).
    pub fn boost_in_parent(&self, frame: FrameId) -> Result<Vec3, RjrError> {
        let sf = self.frame(frame)?;
        if sf.parent.is_none() {
            Ok(Vec3::ZERO)
        } else {
            Ok(-sf.parent_boost)
        }
    }

    /// Returns the Lorentz factor `gamma` of `frame` in its parent's rest frame
    /// (`RestFrame::GetGammaInParentFrame`, `RestFrame.cc:901-910`).
    pub fn gamma_in_parent(&self, frame: FrameId) -> Result<f64, RjrError> {
        Ok(self.edge_boost(frame)?.1)
    }

    /// Returns `(boost_in_parent, gamma_in_parent)` for the tree edge entering `frame`.
    pub fn edge_boost(&self, frame: FrameId) -> Result<(Vec3, f64), RjrError> {
        let vbeta = self.boost_in_parent(frame)?;
        let beta = vbeta.mag().min(1.0);
        Ok((vbeta, 1.0 / (1.0 - beta * beta).sqrt()))
    }

    /// Wigner-free parallel-then-perpendicular transverse four-vector of `frame`
    /// evaluated in `ref_frame` with transverse plane perpendicular to `axis`
    /// defined in `axis_frame` (`RestFrame::GetTransverseFourVector`).
    pub fn transverse_four_vector(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
        axis_frame: FrameId,
        axis: Vec3,
    ) -> Result<FourVector, RjrError> {
        // RestFrame.cc:633-671
        let axis = axis.unit();
        if ref_frame == axis_frame {
            let p = self.four_vector_in(frame, ref_frame)?;
            return Ok(p.transverse_projected(axis));
        }

        let p_this = self.four_vector_in(frame, axis_frame)?;
        let p_ref = if ref_frame == self.lab_frame {
            let p_axis_frame = self.four_vector(axis_frame)?;
            FourVector::from_vect_m(-p_axis_frame.vect(), p_axis_frame.m())
        } else {
            self.four_vector_in(ref_frame, axis_frame)?
        };
        if p_ref.e == 0.0 {
            return Ok(p_this.transverse_projected(axis));
        }
        let (_, [p_this]) = boost_to_rest_frame(p_ref, axis, [p_this]);
        Ok(p_this.transverse_projected(axis))
    }

    /// Wigner-free transverse invariant mass of `frame` evaluated in `ref_frame`
    /// perpendicular to `axis` defined in `axis_frame`
    /// (`GetTransverseFourVector().M()`).
    pub fn transverse_mass(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
        axis_frame: FrameId,
        axis: Vec3,
    ) -> Result<f64, RjrError> {
        Ok(self
            .transverse_four_vector(frame, ref_frame, axis_frame, axis)?
            .m())
    }

    /// Wigner-free transverse momentum magnitude of `frame` evaluated in `ref_frame`
    /// perpendicular to `axis` defined in `axis_frame`
    /// (`RestFrame::GetTransverseMomentum`).
    pub fn transverse_momentum(
        &self,
        frame: FrameId,
        ref_frame: FrameId,
        axis_frame: FrameId,
        axis: Vec3,
    ) -> Result<f64, RjrError> {
        Ok(self
            .transverse_four_vector(frame, ref_frame, axis_frame, axis)?
            .vect()
            .mag())
    }

    /// Cosine of `frame`'s decay angle using [`Vec3::Z_AXIS`] as the lab axis
    /// (`RestFrame::GetCosDecayAngle`).
    pub fn cos_decay_angle(&self, frame: FrameId, child: Option<FrameId>) -> Result<f64, RjrError> {
        self.cos_decay_angle_with_axis(frame, child, Vec3::Z_AXIS)
    }

    /// Cosine of `frame`'s decay angle with a custom lab reference axis.
    pub fn cos_decay_angle_with_axis(
        &self,
        frame: FrameId,
        child: Option<FrameId>,
        lab_axis: Vec3,
    ) -> Result<f64, RjrError> {
        // RestFrame.cc:912-931
        let sf = self.frame(frame)?;
        let Some(child) = child.or(sf.children.first().copied()) else {
            return Ok(0.0);
        };
        let v1 = if frame == self.lab_frame {
            lab_axis
        } else {
            sf.parent_boost.unit()
        };
        let v2 = self.four_vector_in(child, frame)?.vect().unit();
        Ok(v1.dot(v2))
    }

    /// Unit normal vector to `frame`'s decay plane (`RestFrame::GetDecayPlaneNormalVector`).
    pub fn decay_plane_normal(
        &self,
        frame: FrameId,
        child: Option<FrameId>,
        lab_axis: Vec3,
    ) -> Result<Vec3, RjrError> {
        // RestFrame.cc:933-975
        let sf = self.frame(frame)?;
        let Some(child) = child.or(sf.children.first().copied()) else {
            return Ok(lab_axis);
        };
        let (v1, v2) = if frame == self.lab_frame {
            let p_child = self.four_vector_in(child, frame)?.vect();
            (p_child.unit(), lab_axis)
        } else {
            let parent = sf.parent.unwrap_or(self.lab_frame);
            let p_child = self.four_vector_in(child, parent)?.vect();
            (p_child, self.four_vector_in(frame, parent)?.vect())
        };

        // Any normal of `v1` will do if the decay is collinear.
        for v in [v2, Vec3::X_AXIS, Vec3::Y_AXIS, Vec3::Z_AXIS] {
            let normal = v1.cross(v);
            if normal.mag() > 0.0 {
                return Ok(normal.unit());
            }
        }
        Ok(lab_axis)
    }

    /// Azimuthal angle in `[0, 2*pi)` between the decay planes of `frame` and
    /// `other` (`RestFrame::GetDeltaPhiDecayPlanes`).
    pub fn delta_phi_decay_planes(
        &self,
        frame: FrameId,
        other: FrameId,
        lab_axis: Vec3,
    ) -> Result<f64, RjrError> {
        // RestFrame.cc:977-995
        if self.frame(frame)?.children.is_empty() {
            return Ok(0.0);
        }
        let n_other = self.decay_plane_normal(other, None, lab_axis)?;
        let n_this = self.decay_plane_normal(frame, None, lab_axis)?;
        let dphi = n_this.angle(n_other);
        let p_other = self.four_vector_in(other, frame)?.vect();
        if p_other.cross(n_other).dot(n_this) < 0.0 {
            Ok(2.0 * PI - dphi)
        } else {
            Ok(dphi)
        }
    }

    /// Azimuthal decay angle between `frame`'s transverse boost and its first
    /// child in the plane perpendicular to `axis` defined in `ref_frame`
    /// (`RestFrame::GetDeltaPhiDecayAngle`).
    pub fn delta_phi_decay_angle(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        // RestFrame.cc:997-1021
        let sf = self.frame(frame)?;
        if frame == self.lab_frame || sf.children.is_empty() {
            return Ok(0.0);
        }
        let p_this = self.four_vector_in(frame, ref_frame)?;
        let p_child = self.four_vector_in(sf.children[0], ref_frame)?;
        if p_this.e == 0.0 {
            return Ok(0.0);
        }
        let axis = axis.unit();
        let (boost, [p_child]) = boost_to_rest_frame(p_this, axis, [p_child]);
        Ok(perpendicular(boost, axis).angle(perpendicular(p_child.vect(), axis)))
    }

    /// Azimuthal angle between `frame`'s transverse boost and its visible
    /// descendants in the plane perpendicular to `axis` defined in `ref_frame`
    /// (`RestFrame::GetDeltaPhiBoostVisible`).
    pub fn delta_phi_boost_visible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        // RestFrame.cc:1026-1046
        let p_vis = self.visible_four_vector_in(frame, ref_frame)?;
        let p_this = self.four_vector_in(frame, ref_frame)?;
        if p_this.e == 0.0 {
            return Ok(0.0);
        }
        let axis = axis.unit();
        let (boost, [p_vis]) = boost_to_rest_frame(p_this, axis, [p_vis]);
        Ok(perpendicular(p_vis.vect(), axis).angle(boost))
    }

    /// Azimuthal angle between `frame`'s first child and its visible descendants
    /// (`RestFrame::GetDeltaPhiDecayVisible`).
    pub fn delta_phi_decay_visible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        // RestFrame.cc:1052-1079
        let Some(&child) = self.frame(frame)?.children.first() else {
            return Ok(0.0);
        };
        let p_vis = self.visible_four_vector_in(frame, ref_frame)?;
        let p_child = self.four_vector_in(child, ref_frame)?;
        self.delta_phi_in_rest_frame(frame, axis, ref_frame, [p_vis, p_child])
    }

    /// Azimuthal angle between the visible descendants of `frame`'s two children
    /// (`RestFrame::GetDeltaPhiVisible`).
    pub fn delta_phi_visible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        // RestFrame.cc:1084-1111
        let [child_a, child_b] = self.frame(frame)?.children[..] else {
            return Ok(0.0);
        };
        let p_a = self.visible_four_vector_in(child_a, ref_frame)?;
        let p_b = self.visible_four_vector_in(child_b, ref_frame)?;
        self.delta_phi_in_rest_frame(frame, axis, ref_frame, [p_a, p_b])
    }

    /// Azimuthal angle between the invisible descendants of `frame`'s two children
    /// in `frame`'s transverse rest frame perpendicular to `axis`.
    pub fn delta_phi_invisible(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
    ) -> Result<f64, RjrError> {
        let [child_a, child_b] = self.frame(frame)?.children[..] else {
            return Ok(0.0);
        };
        let p_a = self.invisible_four_vector_in(child_a, ref_frame)?;
        let p_b = self.invisible_four_vector_in(child_b, ref_frame)?;
        self.delta_phi_in_rest_frame(frame, axis, ref_frame, [p_a, p_b])
    }

    /// Visible shape observable (`RestFrame::GetVisibleShape`).
    pub fn visible_shape(&self, frame: FrameId) -> Result<f64, RjrError> {
        // RestFrame.cc:826-847
        let children = &self.frame(frame)?.children;
        let mut ps = Vec::with_capacity(children.len());
        let mut p_sum = 0.0;
        for &c in children {
            let p = self.visible_four_vector_in(c, frame)?;
            p_sum += p.p();
            ps.push(p.vect());
        }
        if p_sum <= 0.0 {
            return Ok(0.0);
        }
        let mut x_sum = 0.0;
        for (i, &p1) in ps.iter().enumerate() {
            for &p2 in &ps[i + 1..] {
                let m = p1.mag() + p2.mag();
                x_sum += m * m - (p1 - p2).mag2();
            }
        }
        Ok(if x_sum > 0.0 {
            x_sum.sqrt() / p_sum
        } else {
            0.0
        })
    }

    /// Scalar sum of child visible momenta in `frame` (`RestFrame::GetSumVisibleMomentum`).
    pub fn sum_visible_momentum(&self, frame: FrameId) -> Result<f64, RjrError> {
        let mut sum = 0.0;
        for &c in &self.frame(frame)?.children {
            sum += self.visible_four_vector_in(c, frame)?.p();
        }
        Ok(sum)
    }

    /// Scalar sum of child invisible momenta in `frame` (`RestFrame::GetSumInvisibleMomentum`).
    pub fn sum_invisible_momentum(&self, frame: FrameId) -> Result<f64, RjrError> {
        let mut sum = 0.0;
        for &c in &self.frame(frame)?.children {
            sum += self.invisible_four_vector_in(c, frame)?.p();
        }
        Ok(sum)
    }

    /// Depth of `frame` below the root lab frame (`0` for `lab_frame`).
    pub fn depth(&self, frame: FrameId) -> Result<usize, RjrError> {
        self.frame(frame)?;
        Ok(self.ancestors(frame).count() - 1)
    }

    /// Relative depth of `descendant` beneath `ancestor` (`RestFrame::GetFrameDepth`),
    /// returning `Some(0)` when equal, `Some(d)` when `descendant` is `d` edges
    /// below `ancestor`, or `None` when not a descendant.
    pub fn frame_depth(
        &self,
        ancestor: FrameId,
        descendant: FrameId,
    ) -> Result<Option<usize>, RjrError> {
        self.frame(ancestor)?;
        self.frame(descendant)?;
        Ok(self.ancestors(descendant).position(|f| f.id == ancestor))
    }

    /// Returns the frame at `depth` edges below `ancestor` along the path toward
    /// `target` (`RestFrame::GetFrameAtDepth`).
    pub fn frame_at_depth(
        &self,
        ancestor: FrameId,
        depth: usize,
        target: FrameId,
    ) -> Result<Option<FrameId>, RjrError> {
        let Some(target_depth) = self.frame_depth(ancestor, target)? else {
            return Ok(None);
        };
        if depth == 0 || depth > target_depth {
            return Ok(None);
        }
        Ok(self
            .ancestors(target)
            .nth(target_depth - depth)
            .map(|f| f.id))
    }

    /// Returns the first sibling frame of `frame` (`RestFrame::GetSiblingFrame`).
    pub fn sibling_frame(&self, frame: FrameId) -> Result<Option<FrameId>, RjrError> {
        let Some(parent) = self.frame(frame)?.parent else {
            return Ok(None);
        };
        let siblings = &self.frame(parent)?.children;
        Ok(siblings.iter().copied().find(|&c| c != frame))
    }

    /// Returns all frames in the reconstructed subtree rooted at `frame` in
    /// depth-first pre-order (`RestFrame::GetListFrames`).
    pub fn descendant_frames(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        self.descendants(frame, None)
    }

    /// Returns all [`FrameKind::Visible`] frames in the reconstructed subtree
    /// rooted at `frame` (`RestFrame::GetListVisibleFrames`).
    pub fn visible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        self.descendants(frame, Some(FrameKind::Visible))
    }

    /// Returns all [`FrameKind::Invisible`] frames in the reconstructed subtree
    /// rooted at `frame` (`RestFrame::GetListInvisibleFrames`).
    pub fn invisible_descendants(&self, frame: FrameId) -> Result<Vec<FrameId>, RjrError> {
        self.descendants(frame, Some(FrameKind::Invisible))
    }

    /// Returns the visible leaf [`FrameId`] to which input object `element_index`
    /// of combinatoric group `group` was assigned (`CombinatoricGroup::GetFrame`).
    pub fn element_frame(
        &self,
        group: GroupId,
        element_index: usize,
    ) -> Result<Option<FrameId>, RjrError> {
        let frames = self
            .group_element_frames
            .get(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        Ok(frames.get(element_index).copied().flatten())
    }

    /// Returns the original input indices (in insertion order) assigned to
    /// `frame` within combinatoric group `group`.
    pub fn frame_elements(&self, group: GroupId, frame: FrameId) -> Result<Vec<usize>, RjrError> {
        let entries = self
            .group_frame_elements
            .get(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        Ok(entries
            .iter()
            .find(|(f, _)| *f == frame)
            .map_or_else(Vec::new, |(_, idxs)| idxs.clone()))
    }

    /// Returns the dynamically generated visible [`FrameId`] inside an assembled
    /// `SelfAssembling` subtree `sa_frame` corresponding to `element_index` of
    /// combinatoric group `group` (`SelfAssemblingRecoFrame::GetFrame`).
    pub fn assembled_element_frame(
        &self,
        sa_frame: FrameId,
        group: GroupId,
        element_index: usize,
    ) -> Result<Option<FrameId>, RjrError> {
        let subtree = self.descendants(sa_frame, None)?;
        let elements = self
            .group_element_states
            .get(group.0)
            .ok_or(RjrError::UnknownGroup { id: group.0 })?;
        let Some(&element) = elements.get(element_index) else {
            return Ok(None);
        };
        Ok(subtree
            .into_iter()
            .find(|f| self.frames[f.0].source_element_state == Some(element)))
    }

    /// `frame` and its ancestors up to the lab frame.
    fn ancestors(&self, frame: FrameId) -> impl Iterator<Item = &SolvedFrame> {
        let parent = |f: &&SolvedFrame| self.frames.get(f.parent?.0);
        // The bound only matters for a deserialized tree with a parent cycle.
        core::iter::successors(Some(&self.frames[frame.0]), parent).take(self.frames.len() + 1)
    }

    /// `frame` and its descendants in depth-first pre-order, restricted to one kind
    /// if given.
    fn descendants(
        &self,
        frame: FrameId,
        kind: Option<FrameKind>,
    ) -> Result<Vec<FrameId>, RjrError> {
        self.frame(frame)?;
        let mut out = Vec::new();
        self.collect_descendants(frame, &mut out);
        if let Some(kind) = kind {
            out.retain(|f| self.frames[f.0].kind == kind);
        }
        Ok(out)
    }

    fn collect_descendants(&self, node: FrameId, out: &mut Vec<FrameId>) {
        // Neither check fails for a solved tree, only for a damaged deserialized one.
        let Some(sf) = self.frames.get(node.0) else {
            return;
        };
        if out.len() == self.frames.len() {
            return;
        }
        out.push(node);
        for &c in &sf.children {
            self.collect_descendants(c, out);
        }
    }

    /// Summed four-vector in `ref_frame` of the leaves of one kind below `frame`.
    fn leaf_four_vector_in(
        &self,
        frame: FrameId,
        kind: FrameKind,
        ref_frame: FrameId,
    ) -> Result<FourVector, RjrError> {
        let is_leaf = self.frame(frame)?.kind == kind;
        self.frame(ref_frame)?;
        if is_leaf {
            return self.four_vector_in(frame, ref_frame);
        }
        let mut sum = FourVector::ZERO;
        for leaf in self.descendants(frame, Some(kind))? {
            sum += self.four_vector_in(leaf, ref_frame)?;
        }
        Ok(sum)
    }

    /// Azimuthal angle around `axis` between two momenta given in `ref_frame`, after
    /// boosting them to the rest frame of `frame`.
    fn delta_phi_in_rest_frame(
        &self,
        frame: FrameId,
        axis: Vec3,
        ref_frame: FrameId,
        ps: [FourVector; 2],
    ) -> Result<f64, RjrError> {
        let p_this = self.four_vector_in(frame, ref_frame)?;
        if p_this.e == 0.0 {
            return Ok(0.0);
        }
        let axis = axis.unit();
        let (_, [p_a, p_b]) = boost_to_rest_frame(p_this, axis, ps);
        Ok(perpendicular(p_a.vect(), axis).angle(perpendicular(p_b.vect(), axis)))
    }
}

/// Boosts `p` from the first frame of `from_chain` to the first of `to_chain`: up
/// to their lowest common ancestor, then down. A chain lists a frame and its
/// ancestors up to the root, each with the velocity of its parent in its rest frame.
/// Returns `None` if the chains have no common ancestor.
pub(crate) fn boost_along_tree(
    mut p: FourVector,
    from_chain: &[(usize, Vec3)],
    to_chain: &[(usize, Vec3)],
) -> Option<FourVector> {
    let n_common = from_chain
        .iter()
        .rev()
        .zip(to_chain.iter().rev())
        .take_while(|((a, _), (b, _))| a == b)
        .count();
    if n_common == 0 {
        return None;
    }

    let up = from_chain[..from_chain.len() - n_common].iter();
    let down = to_chain[..to_chain.len() - n_common].iter().rev();
    for boost in up.map(|&(_, b)| b).chain(down.map(|&(_, b)| -b)) {
        if is_valid_boost(boost) {
            p.boost_in_place(-boost);
        }
    }
    Some(p)
}

/// Boosts `ps` to the rest frame of `p_rest`, first along the unit vector `axis` and
/// then perpendicular to it. Also returns the perpendicular boost.
fn boost_to_rest_frame<const N: usize>(
    mut p_rest: FourVector,
    axis: Vec3,
    mut ps: [FourVector; N],
) -> (Vec3, [FourVector; N]) {
    let boost_par = axis.scale(p_rest.boost_vector().dot(axis));
    p_rest.boost_in_place(-boost_par);
    let boost_perp = p_rest.boost_vector();
    for p in &mut ps {
        p.boost_in_place(-boost_par);
        p.boost_in_place(-boost_perp);
    }
    (boost_perp, ps)
}

/// Component of `v` perpendicular to the unit vector `axis`.
fn perpendicular(v: Vec3, axis: Vec3) -> Vec3 {
    v - axis.scale(v.dot(axis))
}
