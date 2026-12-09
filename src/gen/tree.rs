//! RestFrames-style generator frame hierarchy (`GenTreeBuilder`, `GenTree`,
//! `GeneratedEvent`) and direct truth-to-reconstruction mapping (`EventMapping`,
//! `MappedEvent`) into [`crate::engine::EventData`].

use core::f64::consts::PI;
use core::fmt;

#[cfg(feature = "rayon")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::{Charge, EventData, FrameId, GroupId, SolvedTree};
use crate::error::RjrError;
use crate::gen::phase_space::{decay_2body, decay_nbody};
use crate::gen::rng::{MomentumSpec, SeededRng};
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};
use crate::math;

/// Minimum invariant mass required for a generator frame to define a rest-frame boost.
const MIN_BOOSTABLE_MASS: f64 = 1e-8;

/// Kinematic slack allowed when comparing sibling mass sums to a parent mass.
const MASS_THRESHOLD_EPS: f64 = 1e-11;

/// Maximum retries for sampling constrained sibling resonance masses or `pp` kinematics.
const MAX_SAMPLE_RETRIES: usize = 10_000;

/// Opaque identifier for a frame inside a [`GenTree`] or [`GeneratedEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GenFrameId(pub usize);

impl fmt::Display for GenFrameId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GenFrame({})", self.0)
    }
}

/// Classification of a RestFrames generator frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum GenFrameKind {
    /// Fixed-target or generic laboratory generator frame (`RestFrames::LabGenFrame`).
    LabGen,
    /// Proton-proton collider laboratory frame (`RestFrames::ppLabGenFrame`).
    PpLabGen,
    /// Fixed-mass decaying parent frame (`RestFrames::DecayGenFrame`).
    DecayGen,
    /// Relativistic Breit-Wigner resonance frame (`RestFrames::ResonanceGenFrame`).
    ResonanceGen,
    /// Terminal visible final-state particle (`RestFrames::VisibleGenFrame`).
    VisibleGen,
    /// Terminal invisible final-state particle (`RestFrames::InvisibleGenFrame`).
    InvisibleGen,
}

impl GenFrameKind {
    /// Returns `true` for root lab frames (`LabGen` or `PpLabGen`).
    #[inline]
    pub const fn is_lab(self) -> bool {
        matches!(self, Self::LabGen | Self::PpLabGen)
    }

    /// Returns `true` for terminal final-state frames (`VisibleGen` or `InvisibleGen`).
    #[inline]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::VisibleGen | Self::InvisibleGen)
    }

    /// Returns `true` for visible leaf frames.
    #[inline]
    pub const fn is_visible(self) -> bool {
        matches!(self, Self::VisibleGen)
    }

    /// Returns `true` for invisible leaf frames.
    #[inline]
    pub const fn is_invisible(self) -> bool {
        matches!(self, Self::InvisibleGen)
    }

    /// Returns `true` for intermediate decaying frames (`DecayGen` or `ResonanceGen`).
    #[inline]
    pub const fn is_decay(self) -> bool {
        matches!(self, Self::DecayGen | Self::ResonanceGen)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
enum PpLongitudinalSpec {
    /// Symmetric proton-PDF-like sampling over kinematically allowed rapidity
    /// weighted by `(1 - x_1)^2 (1 - x_2)^2`.
    PdfDefault,
    /// Direct longitudinal momentum `p_z` distribution (clamped to kinematic `sqrt(s)` limit).
    Pz(MomentumSpec),
    /// Direct rapidity `y` distribution (bounded by `|y| <= ln(sqrt(s) / M_T)`).
    Rapidity(MomentumSpec),
    /// Direct Feynman-`x = 2 p_z / sqrt(s)` distribution.
    FeynmanX(MomentumSpec),
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
struct GenFrameSpec {
    id: GenFrameId,
    name: String,
    kind: GenFrameKind,
    parent: Option<GenFrameId>,
    children: Vec<GenFrameId>,
    /// Fixed mass for `DecayGen`, `VisibleGen`, `InvisibleGen`, or pole mass for `ResonanceGen`.
    mass: f64,
    /// Breit-Wigner width for `ResonanceGen` (`0.0` otherwise).
    width: f64,
    /// Optional lower mass truncation for `ResonanceGen`.
    mass_min: Option<f64>,
    /// Optional upper mass truncation for `ResonanceGen`.
    mass_max: Option<f64>,
    /// Precomputed minimum kinematically achievable mass for this subtree.
    min_possible_mass: f64,
    /// Electric charge (for `VisibleGen`).
    charge: Charge,
    /// User metadata tag bitmask (for `VisibleGen`).
    tags: u64,
    /// Optional configured 2-body `cos(theta)` distribution (`None` = isotropic `[-1, 1]`).
    cos_theta: Option<MomentumSpec>,
    /// Optional configured 2-body `phi` distribution (`None` = isotropic `(-pi, pi]`).
    phi: Option<MomentumSpec>,
}

/// Read-only view of a static frame inside a [`GenTree`].
#[derive(Debug, Clone, Copy)]
pub struct GenFrameInfo<'a>(&'a GenFrameSpec);

impl<'a> GenFrameInfo<'a> {
    /// Unique generator frame identifier.
    #[inline]
    pub fn id(&self) -> GenFrameId {
        self.0.id
    }

    /// Frame name.
    #[inline]
    pub fn name(&self) -> &'a str {
        &self.0.name
    }

    /// Frame kind.
    #[inline]
    pub fn kind(&self) -> GenFrameKind {
        self.0.kind
    }

    /// Parent frame (`None` for the root lab frame).
    #[inline]
    pub fn parent(&self) -> Option<GenFrameId> {
        self.0.parent
    }

    /// Ordered child frame identifiers.
    #[inline]
    pub fn children(&self) -> &'a [GenFrameId] {
        &self.0.children
    }

    /// Configured fixed mass (`DecayGen`, `VisibleGen`, `InvisibleGen`) or pole mass (`ResonanceGen`).
    #[inline]
    pub fn mass(&self) -> f64 {
        self.0.mass
    }

    /// Breit-Wigner pole mass for `ResonanceGen` frames, or `None` otherwise.
    #[inline]
    pub fn pole_mass(&self) -> Option<f64> {
        (self.0.kind == GenFrameKind::ResonanceGen).then_some(self.0.mass)
    }

    /// Breit-Wigner width for `ResonanceGen` frames, or `None` otherwise.
    #[inline]
    pub fn width(&self) -> Option<f64> {
        (self.0.kind == GenFrameKind::ResonanceGen).then_some(self.0.width)
    }

    /// Configured `(mass_min, mass_max)` truncation bounds for `ResonanceGen` frames.
    #[inline]
    pub fn mass_range(&self) -> (Option<f64>, Option<f64>) {
        (self.0.mass_min, self.0.mass_max)
    }

    /// Electric charge configured on a `VisibleGen` frame.
    #[inline]
    pub fn charge(&self) -> Charge {
        self.0.charge
    }

    /// User metadata tag bitmask configured on a `VisibleGen` frame.
    #[inline]
    pub fn tags(&self) -> u64 {
        self.0.tags
    }
}

/// Fluent builder for constructing and validating a deterministic RestFrames
/// generator decay tree ([`GenTree`]).
#[derive(Debug, Clone)]
pub struct GenTreeBuilder {
    lab_frame: GenFrameId,
    frames: Vec<GenFrameSpec>,
    /// Center-of-mass energy `sqrt(s)` for `PpLabGen` (`None` for `LabGen`).
    pp_sqrt_s: Option<f64>,
    lab_pt: MomentumSpec,
    lab_pz: MomentumSpec,
    lab_phi: Option<f64>,
    pp_longitudinal: PpLongitudinalSpec,
    pp_invariant_mass: Option<MomentumSpec>,
}

impl GenTreeBuilder {
    /// Creates a new `GenTreeBuilder` rooted at a [`GenFrameKind::LabGen`] frame
    /// (`RestFrames::LabGenFrame`).
    pub fn new(lab_name: impl Into<String>) -> Self {
        let lab_frame = GenFrameId(0);
        let root = GenFrameSpec {
            id: lab_frame,
            name: lab_name.into(),
            kind: GenFrameKind::LabGen,
            parent: None,
            children: Vec::new(),
            mass: 0.0,
            width: 0.0,
            mass_min: None,
            mass_max: None,
            min_possible_mass: 0.0,
            charge: Charge::ZERO,
            tags: 0,
            cos_theta: None,
            phi: None,
        };
        Self {
            lab_frame,
            frames: vec![root],
            pp_sqrt_s: None,
            lab_pt: MomentumSpec::Fixed(0.0),
            lab_pz: MomentumSpec::Fixed(0.0),
            lab_phi: None,
            pp_longitudinal: PpLongitudinalSpec::PdfDefault,
            pp_invariant_mass: None,
        }
    }

    /// Creates a new `GenTreeBuilder` rooted at a [`GenFrameKind::PpLabGen`]
    /// proton-proton collider lab frame (`RestFrames::ppLabGenFrame`) with
    /// center-of-mass energy `sqrt_s` (`> 0`).
    ///
    /// Invalid `sqrt_s` (`<= 0` or non-finite) is rejected by [`Self::build`].
    pub fn new_pp(lab_name: impl Into<String>, sqrt_s: f64) -> Self {
        let mut b = Self::new(lab_name);
        b.frames[0].kind = GenFrameKind::PpLabGen;
        b.pp_sqrt_s = Some(sqrt_s);
        b
    }

    /// Returns the root lab frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> GenFrameId {
        self.lab_frame
    }

    fn push_frame(
        &mut self,
        name: impl Into<String>,
        kind: GenFrameKind,
        parent: GenFrameId,
        mass: f64,
        width: f64,
    ) -> Result<GenFrameId, RjrError> {
        let parent_spec = self
            .frames
            .get(parent.0)
            .ok_or(RjrError::UnknownFrame { id: parent.0 })?;
        if parent_spec.kind.is_terminal() {
            return Err(RjrError::InvalidTopology {
                message: format!(
                    "cannot add child to terminal generator frame '{}' ({:?})",
                    parent_spec.name, parent_spec.kind
                ),
            });
        }
        let id = GenFrameId(self.frames.len());
        self.frames.push(GenFrameSpec {
            id,
            name: name.into(),
            kind,
            parent: Some(parent),
            children: Vec::new(),
            mass,
            width,
            mass_min: None,
            mass_max: None,
            min_possible_mass: 0.0,
            charge: Charge::ZERO,
            tags: 0,
            cos_theta: None,
            phi: None,
        });
        self.frames[parent.0].children.push(id);
        Ok(id)
    }

    /// Adds a fixed-mass [`GenFrameKind::DecayGen`] child frame under `parent`.
    pub fn add_decay_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        mass: f64,
    ) -> Result<GenFrameId, RjrError> {
        if !(mass.is_finite() && mass >= 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("decay frame mass must be finite and >= 0, got {mass}"),
            });
        }
        self.push_frame(name, GenFrameKind::DecayGen, parent, mass, 0.0)
    }

    /// Adds a relativistic Breit-Wigner [`GenFrameKind::ResonanceGen`] child
    /// frame with pole mass `pole_mass > 0` and width `width > 0` under `parent`.
    pub fn add_resonance_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        pole_mass: f64,
        width: f64,
    ) -> Result<GenFrameId, RjrError> {
        if !(pole_mass.is_finite() && pole_mass > 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("resonance pole_mass must be finite and > 0, got {pole_mass}"),
            });
        }
        if !(width.is_finite() && width > 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("resonance width must be finite and > 0, got {width}"),
            });
        }
        self.push_frame(name, GenFrameKind::ResonanceGen, parent, pole_mass, width)
    }

    /// Sets the `[min, max]` mass truncation window on a
    /// [`GenFrameKind::ResonanceGen`] frame (`max` may be [`f64::INFINITY`] for
    /// a one-sided lower cut).
    pub fn set_resonance_mass_range(
        &mut self,
        frame: GenFrameId,
        min: f64,
        max: f64,
    ) -> Result<&mut Self, RjrError> {
        if !(min.is_finite() && min >= 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("resonance mass min must be finite and >= 0, got {min}"),
            });
        }
        if max.is_nan() || max < min {
            return Err(RjrError::InvalidConfiguration {
                message: format!("resonance mass range [{min}, {max}] is invalid"),
            });
        }
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if f.kind != GenFrameKind::ResonanceGen {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set resonance mass range on non-resonance frame '{}' ({:?})",
                    f.name, f.kind
                ),
            });
        }
        f.mass_min = Some(min);
        f.mass_max = if max.is_finite() { Some(max) } else { None };
        Ok(self)
    }

    /// Adds a terminal [`GenFrameKind::VisibleGen`] child frame with mass `mass >= 0`.
    pub fn add_visible_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        mass: f64,
    ) -> Result<GenFrameId, RjrError> {
        if !(mass.is_finite() && mass >= 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("visible frame mass must be finite and >= 0, got {mass}"),
            });
        }
        self.push_frame(name, GenFrameKind::VisibleGen, parent, mass, 0.0)
    }

    /// Adds a terminal [`GenFrameKind::InvisibleGen`] child frame with mass `mass >= 0`.
    pub fn add_invisible_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        mass: f64,
    ) -> Result<GenFrameId, RjrError> {
        if !(mass.is_finite() && mass >= 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("invisible frame mass must be finite and >= 0, got {mass}"),
            });
        }
        self.push_frame(name, GenFrameKind::InvisibleGen, parent, mass, 0.0)
    }

    /// Configures the rational electric [`Charge`] on a [`GenFrameKind::VisibleGen`]
    /// frame (accepts `i32` or [`Charge`]).
    pub fn set_visible_charge(
        &mut self,
        frame: GenFrameId,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if !f.kind.is_visible() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set charge on non-visible generator frame '{}' ({:?})",
                    f.name, f.kind
                ),
            });
        }
        f.charge = charge.into();
        Ok(self)
    }

    /// Configures a 64-bit user metadata tag bitmask on a [`GenFrameKind::VisibleGen`]
    /// frame (propagated to [`crate::engine::CombinatoricObject`] when mapped).
    pub fn set_visible_tags(
        &mut self,
        frame: GenFrameId,
        tags: u64,
    ) -> Result<&mut Self, RjrError> {
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if !f.kind.is_visible() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set tags on non-visible generator frame '{}' ({:?})",
                    f.name, f.kind
                ),
            });
        }
        f.tags = tags;
        Ok(self)
    }

    /// Configures the transverse momentum (`pT >= 0`) distribution of the root
    /// system in the laboratory frame.
    pub fn set_lab_pt(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        spec.validate(true, "lab_pt")?;
        self.lab_pt = spec;
        Ok(self)
    }

    /// Configures the longitudinal momentum (`pz`) distribution of the root
    /// system in the laboratory frame.
    pub fn set_lab_pz(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        spec.validate(false, "lab_pz")?;
        self.lab_pz = spec;
        if self.pp_sqrt_s.is_some() {
            self.pp_longitudinal = PpLongitudinalSpec::Pz(spec);
        }
        Ok(self)
    }

    /// Configures an optional fixed lab azimuthal angle `phi` (`None` = uniform
    /// in `(-pi, pi]`, the default).
    pub fn set_lab_phi(&mut self, phi: Option<f64>) -> Result<&mut Self, RjrError> {
        if let Some(p) = phi {
            if !p.is_finite() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("lab_phi must be finite, got {p}"),
                });
            }
        }
        self.lab_phi = phi;
        Ok(self)
    }

    /// Configures a custom rapidity `y` distribution for a [`GenFrameKind::PpLabGen`]
    /// collider frame (sampled values are bounded to the kinematic limit `|y| <= ln(sqrt(s)/M_T)`).
    pub fn set_pp_rapidity(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        if self.pp_sqrt_s.is_none() {
            return Err(RjrError::InvalidConfiguration {
                message: "set_pp_rapidity is only valid on PpLabGen trees".to_owned(),
            });
        }
        spec.validate(false, "pp_rapidity")?;
        self.pp_longitudinal = PpLongitudinalSpec::Rapidity(spec);
        Ok(self)
    }

    /// Configures a custom Feynman-`x = 2 p_z / sqrt(s)` distribution for a
    /// [`GenFrameKind::PpLabGen`] collider frame.
    pub fn set_pp_feynman_x(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        if self.pp_sqrt_s.is_none() {
            return Err(RjrError::InvalidConfiguration {
                message: "set_pp_feynman_x is only valid on PpLabGen trees".to_owned(),
            });
        }
        spec.validate(false, "pp_feynman_x")?;
        self.pp_longitudinal = PpLongitudinalSpec::FeynmanX(spec);
        Ok(self)
    }

    /// Configures an optional variable hard-scatter invariant mass distribution
    /// on a [`GenFrameKind::PpLabGen`] collider frame, overriding the root
    /// child's fixed mass while enforcing kinematic bounds `[min_children, sqrt(s)]`.
    pub fn set_pp_invariant_mass(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        if self.pp_sqrt_s.is_none() {
            return Err(RjrError::InvalidConfiguration {
                message: "set_pp_invariant_mass is only valid on PpLabGen trees".to_owned(),
            });
        }
        spec.validate(true, "pp_invariant_mass")?;
        self.pp_invariant_mass = Some(spec);
        Ok(self)
    }

    /// Configures the two-body decay polar angle `cos(theta)` distribution on a
    /// `DecayGen` or `ResonanceGen` frame (default is isotropic `Uniform[-1, 1]`).
    pub fn set_decay_cos_theta(
        &mut self,
        frame: GenFrameId,
        spec: MomentumSpec,
    ) -> Result<&mut Self, RjrError> {
        spec.validate(false, "decay_cos_theta")?;
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if !f.kind.is_decay() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set decay angle on non-decay frame '{}' ({:?})",
                    f.name, f.kind
                ),
            });
        }
        f.cos_theta = Some(spec);
        Ok(self)
    }

    /// Configures the two-body decay azimuthal angle `phi` distribution on a
    /// `DecayGen` or `ResonanceGen` frame (default is isotropic `Uniform[-pi, pi)`).
    pub fn set_decay_phi(
        &mut self,
        frame: GenFrameId,
        spec: MomentumSpec,
    ) -> Result<&mut Self, RjrError> {
        spec.validate(false, "decay_phi")?;
        let f = self
            .frames
            .get_mut(frame.0)
            .ok_or(RjrError::UnknownFrame { id: frame.0 })?;
        if !f.kind.is_decay() {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "cannot set decay phi on non-decay frame '{}' ({:?})",
                    f.name, f.kind
                ),
            });
        }
        f.phi = Some(spec);
        Ok(self)
    }

    /// Validates topology, kinematic mass bounds, and collider settings, and
    /// produces an immutable, thread-safe [`GenTree`].
    pub fn build(mut self) -> Result<GenTree, RjrError> {
        if let Some(ecm) = self.pp_sqrt_s {
            if !(ecm.is_finite() && ecm > 0.0) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("PpLabGen sqrt_s must be finite and > 0, got {ecm}"),
                });
            }
        }

        // 1. Validate acyclicity and full reachability from lab root.
        let mut visited = vec![false; self.frames.len()];
        validate_gen_dfs(&self.frames, self.lab_frame, &mut visited)?;
        for (idx, &seen) in visited.iter().enumerate() {
            if !seen {
                return Err(RjrError::InvalidTopology {
                    message: format!(
                        "generator frame '{}' ({idx}) is unreachable from lab root",
                        self.frames[idx].name
                    ),
                });
            }
        }

        // 2. Validate child counts: Lab must have exactly 1 child; non-terminal
        //    decay/resonance frames must have >= 2 children.
        let lab_children = self.frames[self.lab_frame.0].children.len();
        if lab_children != 1 {
            return Err(RjrError::InvalidTopology {
                message: format!(
                    "generator lab frame '{}' must have exactly 1 child, found {lab_children}",
                    self.frames[self.lab_frame.0].name
                ),
            });
        }
        for f in &self.frames {
            if f.kind.is_decay() && f.children.len() < 2 {
                return Err(RjrError::InvalidTopology {
                    message: format!(
                        "decay/resonance generator frame '{}' must have >= 2 children, found {}",
                        f.name,
                        f.children.len()
                    ),
                });
            }
        }

        // 3. Compute post-order minimum possible masses and validate fixed-mass kinematics.
        let root_child = self.frames[self.lab_frame.0].children[0];
        let root_min = compute_and_validate_min_masses(
            &mut self.frames,
            root_child,
            self.pp_invariant_mass.is_some(),
        )?;
        self.frames[self.lab_frame.0].min_possible_mass = root_min;

        if let Some(ecm) = self.pp_sqrt_s {
            if root_min > ecm + MASS_THRESHOLD_EPS {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "PpLabGen sqrt_s ({ecm}) is smaller than minimum root child mass ({root_min})"
                    ),
                });
            }
            if let Some(spec) = self.pp_invariant_mass {
                let child_min = if self.frames[root_child.0].children.is_empty() {
                    self.frames[root_child.0].min_possible_mass
                } else {
                    self.frames[root_child.0]
                        .children
                        .iter()
                        .map(|c| self.frames[c.0].min_possible_mass)
                        .sum()
                };
                match spec {
                    MomentumSpec::Fixed(m) => {
                        if m + MASS_THRESHOLD_EPS < child_min || m > ecm + MASS_THRESHOLD_EPS {
                            return Err(RjrError::InvalidConfiguration {
                                message: format!(
                                    "pp_invariant_mass Fixed({m}) outside feasible range [{child_min}, {ecm}]"
                                ),
                            });
                        }
                    }
                    MomentumSpec::Uniform { min, max } => {
                        if max + MASS_THRESHOLD_EPS < child_min || min > ecm + MASS_THRESHOLD_EPS {
                            return Err(RjrError::InvalidConfiguration {
                                message: format!(
                                    "pp_invariant_mass Uniform[{min}, {max}] does not intersect feasible range [{child_min}, {ecm}]"
                                ),
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        Ok(GenTree {
            lab_frame: self.lab_frame,
            frames: self.frames,
            pp_sqrt_s: self.pp_sqrt_s,
            lab_pt: self.lab_pt,
            lab_pz: self.lab_pz,
            lab_phi: self.lab_phi,
            pp_longitudinal: self.pp_longitudinal,
            pp_invariant_mass: self.pp_invariant_mass,
        })
    }
}

fn validate_gen_dfs(
    frames: &[GenFrameSpec],
    node: GenFrameId,
    visited: &mut [bool],
) -> Result<(), RjrError> {
    if visited[node.0] {
        return Err(RjrError::InvalidTopology {
            message: format!(
                "circular generator frame reference involving '{}'",
                frames[node.0].name
            ),
        });
    }
    visited[node.0] = true;
    for &c in &frames[node.0].children {
        validate_gen_dfs(frames, c, visited)?;
    }
    Ok(())
}

fn compute_and_validate_min_masses(
    frames: &mut [GenFrameSpec],
    node: GenFrameId,
    root_mass_overridden: bool,
) -> Result<f64, RjrError> {
    let children = frames[node.0].children.clone();
    let mut sum_child_min = 0.0;
    for c in children {
        sum_child_min += compute_and_validate_min_masses(frames, c, false)?;
    }

    let f = &mut frames[node.0];
    let min_m = match f.kind {
        GenFrameKind::VisibleGen | GenFrameKind::InvisibleGen => f.mass,
        GenFrameKind::DecayGen => {
            if root_mass_overridden {
                sum_child_min
            } else {
                if f.mass + MASS_THRESHOLD_EPS < sum_child_min {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "DecayGen frame '{}' mass ({}) < minimum sum of child masses ({sum_child_min})",
                            f.name, f.mass
                        ),
                    });
                }
                f.mass
            }
        }
        GenFrameKind::ResonanceGen => {
            let eff_min = f.mass_min.unwrap_or(0.0).max(sum_child_min);
            if let Some(hi) = f.mass_max {
                if hi + MASS_THRESHOLD_EPS < eff_min {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "ResonanceGen frame '{}' mass_max ({hi}) < minimum required mass ({eff_min})",
                            f.name
                        ),
                    });
                }
            }
            eff_min
        }
        GenFrameKind::LabGen | GenFrameKind::PpLabGen => sum_child_min,
    };

    f.min_possible_mass = min_m;
    Ok(min_m)
}

/// A validated, immutable RestFrames toy Monte Carlo generator decay tree.
///
/// Safe to share across threads; deterministic batch generation produces
/// bit-identical results serially ([`Self::generate_batch`]) and in parallel
/// ([`Self::generate_batch_par`], under the `rayon` feature).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GenTree {
    lab_frame: GenFrameId,
    frames: Vec<GenFrameSpec>,
    pp_sqrt_s: Option<f64>,
    lab_pt: MomentumSpec,
    lab_pz: MomentumSpec,
    lab_phi: Option<f64>,
    pp_longitudinal: PpLongitudinalSpec,
    pp_invariant_mass: Option<MomentumSpec>,
}

impl GenTree {
    /// Returns the root laboratory frame identifier.
    #[inline]
    pub const fn lab_frame(&self) -> GenFrameId {
        self.lab_frame
    }

    /// Returns the total number of frames in the generator tree.
    #[inline]
    pub fn n_frames(&self) -> usize {
        self.frames.len()
    }

    /// Returns a read-only iterator over all frames in the generator tree.
    #[inline]
    pub fn frames(&self) -> impl ExactSizeIterator<Item = GenFrameInfo<'_>> + '_ {
        self.frames.iter().map(GenFrameInfo)
    }

    /// Returns metadata for generator frame `id`.
    pub fn frame(&self, id: GenFrameId) -> Result<GenFrameInfo<'_>, RjrError> {
        self.frames
            .get(id.0)
            .map(GenFrameInfo)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    /// Looks up a generator frame by name.
    pub fn frame_by_name(&self, name: &str) -> Option<GenFrameId> {
        self.frames.iter().find(|f| f.name == name).map(|f| f.id)
    }

    /// Returns the `sqrt(s)` center-of-mass energy if rooted at [`GenFrameKind::PpLabGen`].
    #[inline]
    pub const fn pp_sqrt_s(&self) -> Option<f64> {
        self.pp_sqrt_s
    }

    /// Generates a single deterministic toy MC event from `rng`.
    pub fn generate(&self, rng: &mut SeededRng) -> Result<GeneratedEvent, RjrError> {
        let n = self.frames.len();
        let root_child = self.frames[self.lab_frame.0].children[0];

        // 1. Sample all frame invariant masses respecting kinematic thresholds.
        let mut masses = vec![0.0; n];
        if let Some(ecm) = self.pp_sqrt_s {
            if let Some(mass_spec) = self.pp_invariant_mass {
                let child_min: f64 = if self.frames[root_child.0].children.is_empty() {
                    self.frames[root_child.0].min_possible_mass
                } else {
                    self.frames[root_child.0]
                        .children
                        .iter()
                        .map(|c| self.frames[c.0].min_possible_mass)
                        .sum()
                };
                let mut sampled_m = None;
                for _ in 0..MAX_SAMPLE_RETRIES {
                    let m = mass_spec.sample_nonneg(rng);
                    if m + MASS_THRESHOLD_EPS >= child_min && m <= ecm + MASS_THRESHOLD_EPS {
                        sampled_m = Some(m.clamp(child_min, ecm));
                        break;
                    }
                }
                let root_m = sampled_m.ok_or_else(|| RjrError::InvalidInput {
                    message: format!(
                        "failed to sample pp_invariant_mass inside [{child_min}, {ecm}] within {MAX_SAMPLE_RETRIES} retries"
                    ),
                })?;
                masses[root_child.0] = root_m;
                if !self.frames[root_child.0].children.is_empty() {
                    self.sample_children_masses(root_child, root_m, &mut masses, rng)?;
                }
            } else {
                self.sample_subtree_masses(root_child, Some(ecm), &mut masses, rng)?;
            }
        } else {
            self.sample_subtree_masses(root_child, None, &mut masses, rng)?;
        }
        masses[self.lab_frame.0] = masses[root_child.0];

        // 2. Sample lab-frame 4-momentum of the root child.
        let p_root_lab = self.sample_root_lab_momentum(masses[root_child.0], rng)?;

        let mut p_in_prod = vec![FourVector::ZERO; n];
        let mut parent_boost = vec![Vec3::ZERO; n];
        let mut child_boosts: Vec<Vec<Vec3>> = self
            .frames
            .iter()
            .map(|f| vec![Vec3::ZERO; f.children.len()])
            .collect();

        p_in_prod[self.lab_frame.0] = p_root_lab;
        p_in_prod[root_child.0] = p_root_lab;

        let root_boost = if !self.frames[root_child.0].kind.is_terminal()
            && masses[root_child.0] > MIN_BOOSTABLE_MASS
        {
            let b = p_root_lab.boost_vector();
            if is_valid_boost(b) {
                b
            } else {
                Vec3::ZERO
            }
        } else {
            Vec3::ZERO
        };
        child_boosts[self.lab_frame.0][0] = root_boost;
        parent_boost[root_child.0] = -root_boost;

        // 3. Top-down recursive decay generation in each parent's rest frame.
        self.generate_decays_recursive(
            root_child,
            &masses,
            &mut p_in_prod,
            &mut parent_boost,
            &mut child_boosts,
            rng,
        )?;

        // 4. Construct frame states & compute lab 4-vectors via exact upward boost chain.
        let mut gen_frames: Vec<GeneratedFrame> = Vec::with_capacity(n);
        for f in &self.frames {
            gen_frames.push(GeneratedFrame {
                id: f.id,
                name: f.name.clone(),
                kind: f.kind,
                parent: f.parent,
                children: f.children.clone(),
                prod_frame: f.parent.unwrap_or(self.lab_frame),
                p_in_prod: p_in_prod[f.id.0],
                p_in_lab: FourVector::ZERO,
                parent_boost: parent_boost[f.id.0],
                mass: masses[f.id.0],
                charge: f.charge,
                tags: f.tags,
            });
        }

        // Compute exact lab four-vectors via upward parent-boost transport from prod_frame to lab.
        for idx in 0..n {
            let p_lab = gen_query_four_vector_in(&gen_frames, GenFrameId(idx), self.lab_frame)?;
            gen_frames[idx].p_in_lab = p_lab;
        }

        Ok(GeneratedEvent {
            lab_frame: self.lab_frame,
            frames: gen_frames,
        })
    }

    /// Generates `n` events deterministically using per-event sub-seeds derived
    /// from `seed` via [`SeededRng::for_event`].
    ///
    /// Produces bit-for-bit identical output to [`Self::generate_batch_par`].
    pub fn generate_batch(&self, n: usize, seed: u64) -> Result<Vec<GeneratedEvent>, RjrError> {
        let mut out = Vec::with_capacity(n);
        for idx in 0..n {
            let mut rng = SeededRng::for_event(seed, idx);
            let ev = self.generate(&mut rng).map_err(|e| e.in_event(idx))?;
            out.push(ev);
        }
        Ok(out)
    }

    /// Generates `n` events in parallel using Rayon with deterministic per-event
    /// sub-seeds derived from `seed`, yielding results bit-for-bit identical to
    /// [`Self::generate_batch`].
    #[cfg(feature = "rayon")]
    pub fn generate_batch_par(&self, n: usize, seed: u64) -> Result<Vec<GeneratedEvent>, RjrError> {
        let results: Vec<Result<GeneratedEvent, RjrError>> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let mut rng = SeededRng::for_event(seed, idx);
                self.generate(&mut rng)
            })
            .collect();
        results
            .into_iter()
            .enumerate()
            .map(|(idx, res)| res.map_err(|e| e.in_event(idx)))
            .collect()
    }

    fn sample_subtree_masses(
        &self,
        node: GenFrameId,
        upper_bound: Option<f64>,
        masses: &mut [f64],
        rng: &mut SeededRng,
    ) -> Result<f64, RjrError> {
        let f = &self.frames[node.0];
        let m = match f.kind {
            GenFrameKind::VisibleGen | GenFrameKind::InvisibleGen => f.mass,
            GenFrameKind::DecayGen => f.mass,
            GenFrameKind::ResonanceGen => {
                let eff_max = match (f.mass_max, upper_bound) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                rng.breit_wigner(f.mass, f.width, f.min_possible_mass, eff_max)?
            }
            GenFrameKind::LabGen | GenFrameKind::PpLabGen => 0.0,
        };
        masses[node.0] = m;
        if !f.children.is_empty() {
            self.sample_children_masses(node, m, masses, rng)?;
        }
        Ok(m)
    }

    fn sample_children_masses(
        &self,
        parent: GenFrameId,
        parent_mass: f64,
        masses: &mut [f64],
        rng: &mut SeededRng,
    ) -> Result<(), RjrError> {
        let children = &self.frames[parent.0].children;
        let has_resonance = children
            .iter()
            .any(|c| self.frames[c.0].kind == GenFrameKind::ResonanceGen);

        if !has_resonance {
            for &c in children {
                self.sample_subtree_masses(c, None, masses, rng)?;
            }
            return Ok(());
        }

        let total_min: f64 = children
            .iter()
            .map(|c| self.frames[c.0].min_possible_mass)
            .sum();

        if parent_mass + MASS_THRESHOLD_EPS < total_min {
            return Err(RjrError::InvalidInput {
                message: format!(
                    "parent '{}' mass ({parent_mass}) < sum of child minimum masses ({total_min})",
                    self.frames[parent.0].name
                ),
            });
        }

        let mut trial_masses = vec![0.0; children.len()];
        let mut accepted = false;
        for _ in 0..MAX_SAMPLE_RETRIES {
            let mut sum = 0.0;
            for (idx, &c) in children.iter().enumerate() {
                let cf = &self.frames[c.0];
                let cm = match cf.kind {
                    GenFrameKind::ResonanceGen => {
                        let other_min = total_min - cf.min_possible_mass;
                        let max_allowed = (parent_mass - other_min).max(cf.min_possible_mass);
                        let eff_max = match cf.mass_max {
                            Some(hi) => Some(hi.min(max_allowed)),
                            None => Some(max_allowed),
                        };
                        rng.breit_wigner(cf.mass, cf.width, cf.min_possible_mass, eff_max)?
                    }
                    _ => cf.mass,
                };
                trial_masses[idx] = cm;
                sum += cm;
            }
            if sum <= parent_mass + MASS_THRESHOLD_EPS {
                accepted = true;
                break;
            }
        }

        if !accepted {
            return Err(RjrError::InvalidInput {
                message: format!(
                    "could not sample valid child resonance masses under '{}' (mass={parent_mass}) within {MAX_SAMPLE_RETRIES} retries",
                    self.frames[parent.0].name
                ),
            });
        }

        for (idx, &c) in children.iter().enumerate() {
            masses[c.0] = trial_masses[idx];
            if !self.frames[c.0].children.is_empty() {
                self.sample_children_masses(c, trial_masses[idx], masses, rng)?;
            }
        }
        Ok(())
    }

    fn sample_root_lab_momentum(
        &self,
        root_mass: f64,
        rng: &mut SeededRng,
    ) -> Result<FourVector, RjrError> {
        let phi = match self.lab_phi {
            Some(p) => p,
            None => rng.uniform(-PI, PI),
        };
        let (sin_p, cos_p) = math::sincos(phi);

        if let Some(ecm) = self.pp_sqrt_s {
            // Ensure M_T = sqrt(M^2 + pT^2) <= sqrt(s) with bounded retries.
            let mut chosen_pt = None;
            for _ in 0..MAX_SAMPLE_RETRIES {
                let pt = self.lab_pt.sample_nonneg(rng);
                let mt = (root_mass * root_mass + pt * pt).sqrt();
                if mt <= ecm + MASS_THRESHOLD_EPS {
                    chosen_pt = Some((pt, mt.min(ecm)));
                    break;
                }
            }
            let (pt, mt) = chosen_pt.ok_or_else(|| RjrError::InvalidInput {
                message: format!(
                    "PpLabGen failed to sample pT with M_T <= sqrt_s ({ecm}) for mass {root_mass}"
                ),
            })?;

            let s = ecm * ecm;
            let mt2 = mt * mt;
            let pz_max = ((s - mt2).max(0.0)) / (2.0 * ecm);
            let y_max = if mt > 0.0 && mt < ecm {
                -math::log(mt / ecm)
            } else {
                0.0
            };

            let pz = match self.pp_longitudinal {
                PpLongitudinalSpec::PdfDefault => {
                    if y_max <= 0.0 {
                        0.0
                    } else {
                        let ratio = mt / ecm;
                        let w_max = {
                            let one_minus_r = (1.0 - ratio).max(0.0);
                            let sq = one_minus_r * one_minus_r;
                            sq * sq
                        };
                        let mut y_pick = 0.0;
                        for _ in 0..MAX_SAMPLE_RETRIES {
                            let y = rng.uniform(-y_max, y_max);
                            let x1 = ratio * math::exp(y);
                            let x2 = ratio * math::exp(-y);
                            let f1 = (1.0 - x1).max(0.0);
                            let f2 = (1.0 - x2).max(0.0);
                            let w = f1 * f1 * f2 * f2;
                            if w_max <= 0.0 || rng.uniform01() * w_max <= w {
                                y_pick = y;
                                break;
                            }
                        }
                        mt * math::sinh(y_pick)
                    }
                }
                PpLongitudinalSpec::Pz(spec) => {
                    let raw = spec.sample(rng);
                    raw.clamp(-pz_max, pz_max)
                }
                PpLongitudinalSpec::Rapidity(spec) => {
                    if y_max <= 0.0 {
                        0.0
                    } else {
                        let y = spec.sample(rng).clamp(-y_max, y_max);
                        mt * math::sinh(y)
                    }
                }
                PpLongitudinalSpec::FeynmanX(spec) => {
                    let xf = spec.sample(rng);
                    (0.5 * xf * ecm).clamp(-pz_max, pz_max)
                }
            };

            let p_vec = Vec3::new(pt * cos_p, pt * sin_p, pz);
            Ok(FourVector::from_vect_m(p_vec, root_mass))
        } else {
            let pt = self.lab_pt.sample_nonneg(rng);
            let pz = self.lab_pz.sample(rng);
            let p_vec = Vec3::new(pt * cos_p, pt * sin_p, pz);
            Ok(FourVector::from_vect_m(p_vec, root_mass))
        }
    }

    fn generate_decays_recursive(
        &self,
        frame_id: GenFrameId,
        masses: &[f64],
        p_in_prod: &mut [FourVector],
        parent_boost: &mut [Vec3],
        child_boosts: &mut [Vec<Vec3>],
        rng: &mut SeededRng,
    ) -> Result<(), RjrError> {
        let f = &self.frames[frame_id.0];
        if f.kind.is_terminal() || f.children.is_empty() {
            return Ok(());
        }

        let parent_m = masses[frame_id.0];
        let child_ps: Vec<FourVector> = if f.children.len() == 2 {
            let c0 = f.children[0];
            let c1 = f.children[1];
            let cos_t = match f.cos_theta {
                Some(spec) => spec.sample(rng),
                None => rng.uniform(-1.0, 1.0),
            };
            let phi = match f.phi {
                Some(spec) => spec.sample(rng),
                None => rng.uniform(-PI, PI),
            };
            let z_axis = parent_boost[frame_id.0];
            decay_2body(parent_m, masses[c0.0], masses[c1.0], cos_t, phi, z_axis)?.to_vec()
        } else {
            let child_ms: Vec<f64> = f.children.iter().map(|c| masses[c.0]).collect();
            decay_nbody(parent_m, &child_ms, rng)?
        };

        for (i, (&c_id, &p_c)) in f.children.iter().zip(&child_ps).enumerate() {
            p_in_prod[c_id.0] = p_c;
            let boost =
                if !self.frames[c_id.0].kind.is_terminal() && masses[c_id.0] > MIN_BOOSTABLE_MASS {
                    let b = p_c.boost_vector();
                    if is_valid_boost(b) {
                        b
                    } else {
                        Vec3::ZERO
                    }
                } else {
                    Vec3::ZERO
                };
            child_boosts[frame_id.0][i] = boost;
            parent_boost[c_id.0] = -boost;
        }

        for &c_id in &f.children {
            self.generate_decays_recursive(
                c_id,
                masses,
                p_in_prod,
                parent_boost,
                child_boosts,
                rng,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
struct GeneratedFrame {
    id: GenFrameId,
    name: String,
    kind: GenFrameKind,
    parent: Option<GenFrameId>,
    children: Vec<GenFrameId>,
    prod_frame: GenFrameId,
    p_in_prod: FourVector,
    p_in_lab: FourVector,
    parent_boost: Vec3,
    mass: f64,
    charge: Charge,
    tags: u64,
}

/// Truth-level kinematics of a single generated Monte Carlo event from [`GenTree`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GeneratedEvent {
    lab_frame: GenFrameId,
    frames: Vec<GeneratedFrame>,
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
    /// rest frame, matching [`SolvedTree::cos_decay_angle`]).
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

    /// Converts this truth event into reconstruction [`EventData`] (plus truth
    /// combinatoric index mappings) according to `mapping`.
    pub fn to_event_data(&self, mapping: &EventMapping) -> Result<MappedEvent, RjrError> {
        let mut ev = EventData::new();

        for &(gen_id, reco_id) in &mapping.visible_maps {
            let p = self.four_vector(gen_id)?;
            let q = self.charge(gen_id)?;
            ev.set_visible_with_charge(reco_id, p, q);
        }

        let mut truth_group_assignments = Vec::with_capacity(mapping.combinatoric_maps.len());
        for spec in &mapping.combinatoric_maps {
            let mut items: Vec<(usize, GenFrameId, FrameId, FourVector, Charge, u64)> =
                Vec::with_capacity(spec.entries.len());
            for (orig_idx, &(gen_id, reco_id)) in spec.entries.iter().enumerate() {
                let p = self.four_vector(gen_id)?;
                let q = self.charge(gen_id)?;
                let tags = self.tags(gen_id)?;
                items.push((orig_idx, gen_id, reco_id, p, q, tags));
            }

            if spec.sort_by_pt {
                items.sort_by(|a, b| b.3.pt().total_cmp(&a.3.pt()).then_with(|| a.0.cmp(&b.0)));
            }

            let mut input_truth = Vec::with_capacity(items.len());
            let mut truth_to_input = vec![0usize; items.len()];
            for (input_idx, &(orig_idx, gen_id, reco_id, p, q, tags)) in items.iter().enumerate() {
                ev.add_combinatoric_full(spec.group, p, q, tags);
                input_truth.push((gen_id, reco_id));
                truth_to_input[orig_idx] = input_idx;
            }

            truth_group_assignments.push(CombinatoricTruthAssignment {
                group: spec.group,
                input_truth,
                truth_to_input,
            });
        }

        for (group, gen_ids) in &mapping.invisible_maps {
            let mut px = 0.0;
            let mut py = 0.0;
            for &gen_id in gen_ids {
                let p = self.four_vector(gen_id)?;
                px += p.px;
                py += p.py;
            }
            ev.set_invisible_met(*group, Vec3::new(px, py, 0.0));
        }

        Ok(MappedEvent {
            event: ev,
            truth_group_assignments,
        })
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

fn gen_query_four_vector_in(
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

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
struct CombinatoricMapSpec {
    group: GroupId,
    entries: Vec<(GenFrameId, FrameId)>,
    sort_by_pt: bool,
}

/// Mapping from truth [`GenFrameId`]s in a [`GenTree`] to reconstruction
/// ungrouped [`FrameId`]s, [`CombinatoricGroup`](crate::engine::CombinatoricGroup)s,
/// and [`InvisibleGroup`](crate::engine::InvisibleGroup)s in a
/// [`LabTree`](crate::engine::LabTree).
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventMapping {
    visible_maps: Vec<(GenFrameId, FrameId)>,
    combinatoric_maps: Vec<CombinatoricMapSpec>,
    invisible_maps: Vec<(GroupId, Vec<GenFrameId>)>,
}

impl EventMapping {
    /// Creates an empty event mapping.
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps a truth generator frame to an ungrouped visible reconstruction frame.
    pub fn map_visible(&mut self, gen_frame: GenFrameId, reco_frame: FrameId) -> &mut Self {
        if let Some(entry) = self.visible_maps.iter_mut().find(|(_, r)| *r == reco_frame) {
            entry.0 = gen_frame;
        } else {
            self.visible_maps.push((gen_frame, reco_frame));
        }
        self
    }

    /// Maps a slice of `(truth_gen_frame, expected_reco_frame)` pairs into
    /// combinatoric group `group`.
    ///
    /// When `sort_by_pt` is `true`, the generated objects are sorted by
    /// descending laboratory `pT` before insertion into [`EventData`], and the
    /// permutation is recorded in [`MappedEvent::truth_group_assignments`].
    pub fn map_combinatoric(
        &mut self,
        group: GroupId,
        entries: &[(GenFrameId, FrameId)],
        sort_by_pt: bool,
    ) -> &mut Self {
        if let Some(existing) = self.combinatoric_maps.iter_mut().find(|m| m.group == group) {
            existing.entries = entries.to_vec();
            existing.sort_by_pt = sort_by_pt;
        } else {
            self.combinatoric_maps.push(CombinatoricMapSpec {
                group,
                entries: entries.to_vec(),
                sort_by_pt,
            });
        }
        self
    }

    /// Appends a single `(truth_gen_frame, expected_reco_frame)` pair to
    /// combinatoric group `group`.
    pub fn add_combinatoric_entry(
        &mut self,
        group: GroupId,
        gen_frame: GenFrameId,
        reco_frame: FrameId,
    ) -> &mut Self {
        if let Some(existing) = self.combinatoric_maps.iter_mut().find(|m| m.group == group) {
            existing.entries.push((gen_frame, reco_frame));
        } else {
            self.combinatoric_maps.push(CombinatoricMapSpec {
                group,
                entries: vec![(gen_frame, reco_frame)],
                sort_by_pt: false,
            });
        }
        self
    }

    /// Sets whether objects mapped to combinatoric group `group` are sorted by
    /// descending lab `pT`.
    pub fn set_combinatoric_sort_by_pt(&mut self, group: GroupId, sort_by_pt: bool) -> &mut Self {
        if let Some(existing) = self.combinatoric_maps.iter_mut().find(|m| m.group == group) {
            existing.sort_by_pt = sort_by_pt;
        } else {
            self.combinatoric_maps.push(CombinatoricMapSpec {
                group,
                entries: Vec::new(),
                sort_by_pt,
            });
        }
        self
    }

    /// Maps one or more invisible truth frames into invisible group `group`,
    /// summing their transverse momenta `(px, py, 0.0)` into MET.
    pub fn map_invisible(&mut self, group: GroupId, gen_frames: &[GenFrameId]) -> &mut Self {
        if let Some(existing) = self.invisible_maps.iter_mut().find(|(g, _)| *g == group) {
            existing.1 = gen_frames.to_vec();
        } else {
            self.invisible_maps.push((group, gen_frames.to_vec()));
        }
        self
    }
}

/// Truth-to-input index mapping for a single combinatoric group produced by
/// [`GeneratedEvent::to_event_data`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CombinatoricTruthAssignment {
    /// Target combinatoric group identifier.
    pub group: GroupId,
    /// For each `EventData` input index `i`, the originating truth
    /// `(GenFrameId, expected reco FrameId)`.
    pub input_truth: Vec<(GenFrameId, FrameId)>,
    /// Permutation mapping original [`EventMapping`] entry order to `EventData`
    /// input index (`truth_to_input[orig_idx] == input_idx`).
    pub truth_to_input: Vec<usize>,
}

/// Reconstruction [`EventData`] paired with truth combinatoric assignments for
/// measuring combinatoric efficiency directly against a [`SolvedTree`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MappedEvent {
    /// Ready-to-analyze reconstruction event inputs.
    pub event: EventData,
    /// Per-combinatoric-group truth assignments and `pT`-sort permutations.
    pub truth_group_assignments: Vec<CombinatoricTruthAssignment>,
}

impl MappedEvent {
    /// Returns the truth assignment record for combinatoric group `group`, if mapped.
    pub fn group_assignment(&self, group: GroupId) -> Option<&CombinatoricTruthAssignment> {
        self.truth_group_assignments
            .iter()
            .find(|a| a.group == group)
    }

    /// Returns `true` iff every object in combinatoric group `group` was assigned
    /// by `solved` to its exact truth reconstruction frame.
    pub fn matches_group(&self, solved: &SolvedTree, group: GroupId) -> Result<bool, RjrError> {
        let Some(truth) = self.group_assignment(group) else {
            return Err(RjrError::UnknownGroup { id: group.0 });
        };
        for (input_idx, &(_, expected_reco)) in truth.input_truth.iter().enumerate() {
            if solved.element_frame(group, input_idx)? != Some(expected_reco) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns `true` iff combinatoric group `group` matches truth either
    /// directly or under a global swap of every `(frame_a, frame_b)` pair in
    /// `swap_pairs` (useful for symmetric `a <-> b` pair-production topologies).
    pub fn matches_group_up_to_swap(
        &self,
        solved: &SolvedTree,
        group: GroupId,
        swap_pairs: &[(FrameId, FrameId)],
    ) -> Result<bool, RjrError> {
        let Some(truth) = self.group_assignment(group) else {
            return Err(RjrError::UnknownGroup { id: group.0 });
        };
        let mut direct_ok = true;
        let mut swapped_ok = true;
        for (input_idx, &(_, expected_reco)) in truth.input_truth.iter().enumerate() {
            let assigned = solved.element_frame(group, input_idx)?;
            if assigned != Some(expected_reco) {
                direct_ok = false;
            }
            let swapped_expected = swap_frame(expected_reco, swap_pairs);
            if assigned != Some(swapped_expected) {
                swapped_ok = false;
            }
            if !direct_ok && !swapped_ok {
                return Ok(false);
            }
        }
        Ok(direct_ok || swapped_ok)
    }

    /// Returns `true` iff every mapped combinatoric group matches truth exactly.
    pub fn matches_all(&self, solved: &SolvedTree) -> Result<bool, RjrError> {
        for truth in &self.truth_group_assignments {
            if !self.matches_group(solved, truth.group)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[inline]
fn swap_frame(frame: FrameId, swap_pairs: &[(FrameId, FrameId)]) -> FrameId {
    for &(a, b) in swap_pairs {
        if frame == a {
            return b;
        }
        if frame == b {
            return a;
        }
    }
    frame
}
