//! Truth-level kinematics of a generated event ([`GeneratedEvent`]).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "serde")]
use crate::engine::errors::ensure_topology;
use crate::engine::errors::invalid_topology;
use crate::engine::query::boost_along_tree;
use crate::engine::Charge;
use crate::error::RjrError;
use crate::gen::tree::{GenFrameId, GenFrameKind};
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
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(try_from = "GeneratedEventRaw")
)]
pub struct GeneratedEvent {
    pub(super) lab_frame: GenFrameId,
    pub(super) frames: Vec<GeneratedFrame>,
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct GeneratedEventRaw {
    lab_frame: GenFrameId,
    frames: Vec<GeneratedFrame>,
}

#[cfg(feature = "serde")]
impl TryFrom<GeneratedEventRaw> for GeneratedEvent {
    type Error = RjrError;

    fn try_from(raw: GeneratedEventRaw) -> Result<Self, Self::Error> {
        let n_frames = raw.frames.len();
        ensure_topology(n_frames > 0, || "GeneratedEvent has no frames".to_owned())?;
        ensure_topology(raw.lab_frame.0 < n_frames, || {
            format!(
                "GeneratedEvent lab_frame {} is out of bounds (n_frames={n_frames})",
                raw.lab_frame
            )
        })?;
        ensure_topology(raw.frames[raw.lab_frame.0].parent.is_none(), || {
            "GeneratedEvent lab_frame must not have a parent".to_owned()
        })?;

        for (i, frame) in raw.frames.iter().enumerate() {
            ensure_topology(frame.id == GenFrameId(i), || {
                format!(
                    "GeneratedEvent frame at index {i} has mismatched id {}",
                    frame.id
                )
            })?;
            ensure_topology(frame.prod_frame.0 < n_frames, || {
                format!(
                    "GeneratedEvent frame '{}' has out-of-bounds prod_frame {}",
                    frame.name, frame.prod_frame
                )
            })?;
            if i != raw.lab_frame.0 {
                let parent = frame.parent.ok_or_else(|| {
                    invalid_topology(format!(
                        "GeneratedEvent non-lab frame '{}' has no parent",
                        frame.name
                    ))
                })?;
                ensure_topology(parent.0 < n_frames, || {
                    format!(
                        "GeneratedEvent frame '{}' has out-of-bounds parent {parent}",
                        frame.name
                    )
                })?;
            }
            for (pos, &child) in frame.children.iter().enumerate() {
                ensure_topology(child.0 < n_frames, || {
                    format!(
                        "GeneratedEvent frame '{}' has out-of-bounds child {child}",
                        frame.name
                    )
                })?;
                ensure_topology(raw.frames[child.0].parent == Some(GenFrameId(i)), || {
                    format!(
                        "GeneratedEvent child {child} of frame '{}' does not point back to parent {}",
                        frame.name, frame.id
                    )
                })?;
                ensure_topology(!frame.children[..pos].contains(&child), || {
                    format!(
                        "GeneratedEvent frame '{}' lists duplicate child {child}",
                        frame.name
                    )
                })?;
            }
        }

        // Verify the frames form a single connected acyclic tree rooted at `lab_frame`.
        let mut visited = vec![false; n_frames];
        let mut stack = vec![raw.lab_frame];
        while let Some(id) = stack.pop() {
            ensure_topology(!visited[id.0], || {
                format!(
                    "GeneratedEvent contains a cycle involving frame '{}'",
                    raw.frames[id.0].name
                )
            })?;
            visited[id.0] = true;
            stack.extend(&raw.frames[id.0].children);
        }
        ensure_topology(visited.iter().all(|&seen| seen), || {
            "GeneratedEvent contains frames unreachable from lab_frame".to_owned()
        })?;

        Ok(Self {
            lab_frame: raw.lab_frame,
            frames: raw.frames,
        })
    }
}

impl GeneratedEvent {
    fn frame(&self, id: GenFrameId) -> Result<&GeneratedFrame, RjrError> {
        self.frames
            .get(id.0)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    /// `frame` and its ancestors up to the lab frame, each with its parent boost.
    fn ancestors(&self, frame: GenFrameId) -> Vec<(usize, Vec3)> {
        let parent = |f: &&GeneratedFrame| self.frames.get(f.parent?.0);
        core::iter::successors(self.frames.get(frame.0), parent)
            // The bound only matters for a deserialized event with a parent cycle.
            .take(self.frames.len() + 1)
            .map(|f| (f.id.0, f.parent_boost))
            .collect()
    }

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
        Ok(&self.frame(frame)?.name)
    }

    /// Looks up a generator frame identifier by name in this event.
    pub fn frame_by_name(&self, name: &str) -> Option<GenFrameId> {
        self.frames.iter().find(|f| f.name == name).map(|f| f.id)
    }

    /// Returns the laboratory-frame four-vector of `frame`.
    pub fn four_vector(&self, frame: GenFrameId) -> Result<FourVector, RjrError> {
        Ok(self.frame(frame)?.p_in_lab)
    }

    /// Returns the four-vector of `frame` evaluated in the rest frame of
    /// `ref_frame` via the exact LCA tree-edge boost chain.
    pub fn four_vector_in(
        &self,
        frame: GenFrameId,
        ref_frame: GenFrameId,
    ) -> Result<FourVector, RjrError> {
        let gf = self.frame(frame)?;
        self.frame(ref_frame)?;
        let from = self.ancestors(gf.prod_frame);
        boost_along_tree(gf.p_in_prod, &from, &self.ancestors(ref_frame)).ok_or_else(|| {
            invalid_topology(format!(
                "no tree path between generator frames {} and {ref_frame}",
                gf.prod_frame
            ))
        })
    }

    /// Returns the exact generated invariant mass of `frame`.
    pub fn mass(&self, frame: GenFrameId) -> Result<f64, RjrError> {
        Ok(self.frame(frame)?.mass)
    }

    /// Returns the electric charge of `frame` (summing visible descendants for
    /// composite decay frames).
    pub fn charge(&self, frame: GenFrameId) -> Result<Charge, RjrError> {
        let gf = self.frame(frame)?;
        if gf.kind.is_visible() {
            return Ok(gf.charge);
        }
        let mut total = Charge::ZERO;
        let mut stack = vec![frame];
        while let Some(cur) = stack.pop() {
            let f = &self.frames[cur.0];
            if f.kind.is_visible() {
                total += f.charge;
            } else {
                stack.extend(&f.children);
            }
        }
        Ok(total)
    }

    /// Returns the user metadata tag bitmask configured on `frame`.
    pub fn tags(&self, frame: GenFrameId) -> Result<u64, RjrError> {
        Ok(self.frame(frame)?.tags)
    }

    /// Returns the truth missing transverse momentum vector `(sum_px, sum_py, 0.0)`
    /// obtained by summing all terminal [`GenFrameKind::InvisibleGen`] lab
    /// transverse momenta.
    pub fn met(&self) -> Vec3 {
        let sum = self.invisible_momentum_sum();
        Vec3::new(sum.px, sum.py, 0.0)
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
        let gf = self.frame(frame)?;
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
