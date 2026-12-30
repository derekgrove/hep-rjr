//! RestFrames-style generator frame hierarchy: [`GenTreeBuilder`] and [`GenTree`].

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::Charge;
use crate::error::RjrError;
use crate::gen::rng::MomentumSpec;

/// Kinematic slack allowed when comparing sibling mass sums to a parent mass.
pub(super) const MASS_THRESHOLD_EPS: f64 = 1e-11;

/// Opaque identifier for a frame inside a [`GenTree`] or [`GeneratedEvent`](crate::gen::GeneratedEvent).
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
pub(super) enum PpLongitudinalSpec {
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
pub(super) struct GenFrameSpec {
    pub(super) id: GenFrameId,
    pub(super) name: String,
    pub(super) kind: GenFrameKind,
    pub(super) parent: Option<GenFrameId>,
    pub(super) children: Vec<GenFrameId>,
    /// Fixed mass for `DecayGen`, `VisibleGen`, `InvisibleGen`, or pole mass for `ResonanceGen`.
    pub(super) mass: f64,
    /// Breit-Wigner width for `ResonanceGen` (`0.0` otherwise).
    pub(super) width: f64,
    /// Optional lower mass truncation for `ResonanceGen`.
    pub(super) mass_min: Option<f64>,
    /// Optional upper mass truncation for `ResonanceGen`.
    pub(super) mass_max: Option<f64>,
    /// Precomputed minimum kinematically achievable mass for this subtree.
    pub(super) min_possible_mass: f64,
    /// Electric charge (for `VisibleGen`).
    pub(super) charge: Charge,
    /// User metadata tag bitmask (for `VisibleGen`).
    pub(super) tags: u64,
    /// Optional configured 2-body `cos(theta)` distribution (`None` = isotropic `[-1, 1]`).
    pub(super) cos_theta: Option<MomentumSpec>,
    /// Optional configured 2-body `phi` distribution (`None` = isotropic `(-pi, pi]`).
    pub(super) phi: Option<MomentumSpec>,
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
    /// Invalid `sqrt_s` (`<= 0`, non-finite, or with an overflowing square) is rejected
    /// by [`Self::build`].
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
            if !(ecm * ecm).is_finite() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("PpLabGen sqrt_s ({ecm}) is too large: s overflows"),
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
                    MomentumSpec::Fixed(m)
                        if m + MASS_THRESHOLD_EPS < child_min || m > ecm + MASS_THRESHOLD_EPS =>
                    {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "pp_invariant_mass Fixed({m}) outside feasible range [{child_min}, {ecm}]"
                            ),
                        });
                    }
                    MomentumSpec::Uniform { min, max }
                        if max + MASS_THRESHOLD_EPS < child_min
                            || min > ecm + MASS_THRESHOLD_EPS =>
                    {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "pp_invariant_mass Uniform[{min}, {max}] does not intersect feasible range [{child_min}, {ecm}]"
                            ),
                        });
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
    pub(super) lab_frame: GenFrameId,
    pub(super) frames: Vec<GenFrameSpec>,
    pub(super) pp_sqrt_s: Option<f64>,
    pub(super) lab_pt: MomentumSpec,
    pub(super) lab_pz: MomentumSpec,
    pub(super) lab_phi: Option<f64>,
    pub(super) pp_longitudinal: PpLongitudinalSpec,
    pub(super) pp_invariant_mass: Option<MomentumSpec>,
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
}
