//! RestFrames-style generator frame hierarchy: [`GenTreeBuilder`] and [`GenTree`].

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::errors::{ensure_config, ensure_topology};
use crate::engine::Charge;
use crate::error::RjrError;
use crate::gen::phase_space::MASS_THRESHOLD_EPS;
use crate::gen::rng::MomentumSpec;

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

impl GenFrameSpec {
    fn new(
        id: GenFrameId,
        name: String,
        kind: GenFrameKind,
        parent: Option<GenFrameId>,
        mass: f64,
        width: f64,
    ) -> Self {
        Self {
            id,
            name,
            kind,
            parent,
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
        }
    }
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
        let kind = GenFrameKind::LabGen;
        let root = GenFrameSpec::new(lab_frame, lab_name.into(), kind, None, 0.0, 0.0);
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

    fn frame_mut(&mut self, id: GenFrameId) -> Result<&mut GenFrameSpec, RjrError> {
        self.frames
            .get_mut(id.0)
            .ok_or(RjrError::UnknownFrame { id: id.0 })
    }

    /// Returns mutable access to frame `id`, failing with an invalid-configuration
    /// error (`"cannot {action} frame ..."`) if `is_allowed(frame.kind)` is `false`.
    fn frame_mut_of_kind(
        &mut self,
        id: GenFrameId,
        is_allowed: fn(GenFrameKind) -> bool,
        action: &str,
    ) -> Result<&mut GenFrameSpec, RjrError> {
        let frame = self.frame_mut(id)?;
        ensure_config(is_allowed(frame.kind), || {
            format!("cannot {action} frame '{}' ({:?})", frame.name, frame.kind)
        })?;
        Ok(frame)
    }

    fn push_frame(
        &mut self,
        name: impl Into<String>,
        kind: GenFrameKind,
        parent: GenFrameId,
        mass: f64,
        width: f64,
    ) -> Result<GenFrameId, RjrError> {
        let id = GenFrameId(self.frames.len());
        let parent_spec = self.frame_mut(parent)?;
        ensure_topology(!parent_spec.kind.is_terminal(), || {
            format!(
                "cannot add child to terminal generator frame '{}' ({:?})",
                parent_spec.name, parent_spec.kind
            )
        })?;
        parent_spec.children.push(id);
        let name = name.into();
        self.frames
            .push(GenFrameSpec::new(id, name, kind, Some(parent), mass, width));
        Ok(id)
    }

    /// Adds a fixed-mass [`GenFrameKind::DecayGen`] child frame under `parent`.
    pub fn add_decay_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        mass: f64,
    ) -> Result<GenFrameId, RjrError> {
        check_frame_mass("decay", mass)?;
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
        ensure_config(pole_mass.is_finite() && pole_mass > 0.0, || {
            format!("resonance pole_mass must be finite and > 0, got {pole_mass}")
        })?;
        ensure_config(width.is_finite() && width > 0.0, || {
            format!("resonance width must be finite and > 0, got {width}")
        })?;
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
        ensure_config(min.is_finite() && min >= 0.0, || {
            format!("resonance mass min must be finite and >= 0, got {min}")
        })?;
        ensure_config(max >= min, || {
            format!("resonance mass range [{min}, {max}] is invalid")
        })?;
        let is_resonance = |kind| kind == GenFrameKind::ResonanceGen;
        let refused = "set resonance mass range on non-resonance";
        let f = self.frame_mut_of_kind(frame, is_resonance, refused)?;
        f.mass_min = Some(min);
        f.mass_max = max.is_finite().then_some(max);
        Ok(self)
    }

    /// Adds a terminal [`GenFrameKind::VisibleGen`] child frame with mass `mass >= 0`.
    pub fn add_visible_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        mass: f64,
    ) -> Result<GenFrameId, RjrError> {
        check_frame_mass("visible", mass)?;
        self.push_frame(name, GenFrameKind::VisibleGen, parent, mass, 0.0)
    }

    /// Adds a terminal [`GenFrameKind::InvisibleGen`] child frame with mass `mass >= 0`.
    pub fn add_invisible_frame(
        &mut self,
        name: impl Into<String>,
        parent: GenFrameId,
        mass: f64,
    ) -> Result<GenFrameId, RjrError> {
        check_frame_mass("invisible", mass)?;
        self.push_frame(name, GenFrameKind::InvisibleGen, parent, mass, 0.0)
    }

    /// Configures the rational electric [`Charge`] on a [`GenFrameKind::VisibleGen`]
    /// frame (accepts `i32` or [`Charge`]).
    pub fn set_visible_charge(
        &mut self,
        frame: GenFrameId,
        charge: impl Into<Charge>,
    ) -> Result<&mut Self, RjrError> {
        let refused = "set charge on non-visible generator";
        let f = self.frame_mut_of_kind(frame, GenFrameKind::is_visible, refused)?;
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
        let refused = "set tags on non-visible generator";
        let f = self.frame_mut_of_kind(frame, GenFrameKind::is_visible, refused)?;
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
            ensure_config(p.is_finite(), || format!("lab_phi must be finite, got {p}"))?;
        }
        self.lab_phi = phi;
        Ok(self)
    }

    fn check_is_pp(&self, method: &str) -> Result<(), RjrError> {
        ensure_config(self.pp_sqrt_s.is_some(), || {
            format!("{method} is only valid on PpLabGen trees")
        })
    }

    /// Configures a custom rapidity `y` distribution for a [`GenFrameKind::PpLabGen`]
    /// collider frame (sampled values are bounded to the kinematic limit `|y| <= ln(sqrt(s)/M_T)`).
    pub fn set_pp_rapidity(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        self.check_is_pp("set_pp_rapidity")?;
        spec.validate(false, "pp_rapidity")?;
        self.pp_longitudinal = PpLongitudinalSpec::Rapidity(spec);
        Ok(self)
    }

    /// Configures a custom Feynman-`x = 2 p_z / sqrt(s)` distribution for a
    /// [`GenFrameKind::PpLabGen`] collider frame.
    pub fn set_pp_feynman_x(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        self.check_is_pp("set_pp_feynman_x")?;
        spec.validate(false, "pp_feynman_x")?;
        self.pp_longitudinal = PpLongitudinalSpec::FeynmanX(spec);
        Ok(self)
    }

    /// Configures an optional variable hard-scatter invariant mass distribution
    /// on a [`GenFrameKind::PpLabGen`] collider frame, overriding the root
    /// child's fixed mass while enforcing kinematic bounds `[min_children, sqrt(s)]`.
    pub fn set_pp_invariant_mass(&mut self, spec: MomentumSpec) -> Result<&mut Self, RjrError> {
        self.check_is_pp("set_pp_invariant_mass")?;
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
        let refused = "set decay angle on non-decay";
        let f = self.frame_mut_of_kind(frame, GenFrameKind::is_decay, refused)?;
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
        let refused = "set decay phi on non-decay";
        let f = self.frame_mut_of_kind(frame, GenFrameKind::is_decay, refused)?;
        f.phi = Some(spec);
        Ok(self)
    }

    /// Validates topology, kinematic mass bounds, and collider settings, and
    /// produces an immutable, thread-safe [`GenTree`].
    pub fn build(mut self) -> Result<GenTree, RjrError> {
        if let Some(ecm) = self.pp_sqrt_s {
            ensure_config(ecm.is_finite() && ecm > 0.0, || {
                format!("PpLabGen sqrt_s must be finite and > 0, got {ecm}")
            })?;
            ensure_config((ecm * ecm).is_finite(), || {
                format!("PpLabGen sqrt_s ({ecm}) is too large: s overflows")
            })?;
        }

        // Every frame was added below an existing one, so the tree is connected and
        // acyclic; only the numbers of children remain to be checked.
        let lab = &self.frames[self.lab_frame.0];
        ensure_topology(lab.children.len() == 1, || {
            format!(
                "generator lab frame '{}' must have exactly 1 child, found {}",
                lab.name,
                lab.children.len()
            )
        })?;
        let root_child = lab.children[0];
        for f in &self.frames {
            ensure_topology(!f.kind.is_decay() || f.children.len() >= 2, || {
                format!(
                    "decay/resonance generator frame '{}' must have >= 2 children, found {}",
                    f.name,
                    f.children.len()
                )
            })?;
        }

        let root_min = set_min_possible_masses(
            &mut self.frames,
            root_child,
            self.pp_invariant_mass.is_some(),
        )?;
        self.frames[self.lab_frame.0].min_possible_mass = root_min;

        validate_pp_feasibility(
            &self.frames,
            root_child,
            root_min,
            self.pp_sqrt_s,
            self.pp_invariant_mass,
        )?;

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

fn validate_pp_feasibility(
    frames: &[GenFrameSpec],
    root_child: GenFrameId,
    root_min: f64,
    pp_sqrt_s: Option<f64>,
    pp_invariant_mass: Option<MomentumSpec>,
) -> Result<(), RjrError> {
    let Some(ecm) = pp_sqrt_s else {
        return Ok(());
    };
    ensure_config(root_min <= ecm + MASS_THRESHOLD_EPS, || {
        format!("PpLabGen sqrt_s ({ecm}) is smaller than minimum root child mass ({root_min})")
    })?;
    if let Some(spec) = pp_invariant_mass {
        let child_min = min_decay_mass(frames, root_child);
        let overlaps = |min: f64, max: f64| {
            max + MASS_THRESHOLD_EPS >= child_min && min <= ecm + MASS_THRESHOLD_EPS
        };
        match spec {
            MomentumSpec::Fixed(m) => ensure_config(overlaps(m, m), || {
                format!("pp_invariant_mass Fixed({m}) outside feasible range [{child_min}, {ecm}]")
            })?,
            MomentumSpec::Uniform { min, max } => ensure_config(overlaps(min, max), || {
                format!(
                    "pp_invariant_mass Uniform[{min}, {max}] does not intersect feasible range [{child_min}, {ecm}]"
                )
            })?,
            // Exponential and Gaussian tails are unbounded, so feasibility is checked when sampling.
            MomentumSpec::Exponential { .. } | MomentumSpec::Gaussian { .. } => {}
        }
    }
    Ok(())
}

fn check_frame_mass(kind: &str, mass: f64) -> Result<(), RjrError> {
    ensure_config(mass.is_finite() && mass >= 0.0, || {
        format!("{kind} frame mass must be finite and >= 0, got {mass}")
    })
}

/// Smallest mass that `node` can decay from: the sum of its children's minimum
/// masses, or its own mass for a final-state frame.
pub(super) fn min_decay_mass(frames: &[GenFrameSpec], node: GenFrameId) -> f64 {
    let f = &frames[node.0];
    if f.children.is_empty() {
        return f.min_possible_mass;
    }
    f.children
        .iter()
        .map(|c| frames[c.0].min_possible_mass)
        .sum()
}

/// Computes and stores `min_possible_mass` bottom-up from `node`, verifying that fixed
/// masses and resonance mass windows satisfy child mass thresholds. Returns `node`'s
/// minimum mass (ignoring `node`'s fixed mass when `is_mass_overridden` is `true`).
fn set_min_possible_masses(
    frames: &mut [GenFrameSpec],
    node: GenFrameId,
    is_mass_overridden: bool,
) -> Result<f64, RjrError> {
    let mut children_min = 0.0;
    for c in frames[node.0].children.clone() {
        children_min += set_min_possible_masses(frames, c, false)?;
    }

    let f = &mut frames[node.0];
    f.min_possible_mass = match f.kind {
        GenFrameKind::VisibleGen | GenFrameKind::InvisibleGen => f.mass,
        GenFrameKind::DecayGen if !is_mass_overridden => {
            ensure_config(f.mass + MASS_THRESHOLD_EPS >= children_min, || {
                format!(
                    "DecayGen frame '{}' mass ({}) < minimum sum of child masses ({children_min})",
                    f.name, f.mass
                )
            })?;
            f.mass
        }
        GenFrameKind::ResonanceGen => {
            let required = f.mass_min.unwrap_or(0.0).max(children_min);
            if let Some(hi) = f.mass_max {
                ensure_config(hi + MASS_THRESHOLD_EPS >= required, || {
                    format!(
                        "ResonanceGen frame '{}' mass_max ({hi}) < minimum required mass ({required})",
                        f.name
                    )
                })?;
            }
            required
        }
        GenFrameKind::DecayGen | GenFrameKind::LabGen | GenFrameKind::PpLabGen => children_min,
    };
    Ok(f.min_possible_mass)
}

/// A validated, immutable RestFrames toy Monte Carlo generator decay tree.
///
/// Safe to share across threads; deterministic batch generation produces
/// bit-identical results serially ([`Self::generate_batch`]) and in parallel
/// ([`Self::generate_batch_par`], under the `rayon` feature).
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(try_from = "GenTreeRaw")
)]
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

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct GenTreeRaw {
    lab_frame: GenFrameId,
    frames: Vec<GenFrameSpec>,
    pp_sqrt_s: Option<f64>,
    lab_pt: MomentumSpec,
    lab_pz: MomentumSpec,
    lab_phi: Option<f64>,
    pp_longitudinal: PpLongitudinalSpec,
    pp_invariant_mass: Option<MomentumSpec>,
}

#[cfg(feature = "serde")]
impl TryFrom<GenTreeRaw> for GenTree {
    type Error = RjrError;

    fn try_from(raw: GenTreeRaw) -> Result<Self, Self::Error> {
        let n_frames = raw.frames.len();
        ensure_topology(n_frames > 0, || "GenTree has no frames".to_owned())?;
        ensure_topology(raw.lab_frame.0 < n_frames, || {
            format!(
                "GenTree lab_frame {} is out of bounds (n_frames={n_frames})",
                raw.lab_frame
            )
        })?;

        let lab = &raw.frames[raw.lab_frame.0];
        ensure_topology(lab.kind.is_lab(), || {
            format!("GenTree root frame '{}' is not a lab frame", lab.name)
        })?;
        ensure_topology(lab.parent.is_none(), || {
            "GenTree lab_frame must not have a parent".to_owned()
        })?;
        ensure_topology(lab.children.len() == 1, || {
            format!(
                "generator lab frame '{}' must have exactly 1 child, found {}",
                lab.name,
                lab.children.len()
            )
        })?;

        // Validate collider energy and lab momentum distributions.
        match (lab.kind, raw.pp_sqrt_s) {
            (GenFrameKind::PpLabGen, Some(ecm)) => {
                ensure_config(ecm.is_finite() && ecm > 0.0, || {
                    format!("PpLabGen sqrt_s must be finite and > 0, got {ecm}")
                })?;
                ensure_config((ecm * ecm).is_finite(), || {
                    format!("PpLabGen sqrt_s ({ecm}) is too large: s overflows")
                })?;
            }
            (GenFrameKind::LabGen, None) => {
                ensure_config(
                    raw.pp_longitudinal == PpLongitudinalSpec::PdfDefault
                        && raw.pp_invariant_mass.is_none(),
                    || {
                        "LabGen tree cannot set PpLabGen longitudinal or invariant-mass options"
                            .to_owned()
                    },
                )?;
            }
            _ => {
                return Err(crate::engine::errors::invalid_config(
                    "GenTree pp_sqrt_s presence must match PpLabGen root frame kind",
                ));
            }
        }
        raw.lab_pt.validate(true, "lab_pt")?;
        raw.lab_pz.validate(false, "lab_pz")?;
        if let Some(phi) = raw.lab_phi {
            ensure_config(phi.is_finite(), || {
                format!("lab_phi must be finite, got {phi}")
            })?;
        }
        match raw.pp_longitudinal {
            PpLongitudinalSpec::PdfDefault => {}
            PpLongitudinalSpec::Pz(spec) => spec.validate(false, "lab_pz")?,
            PpLongitudinalSpec::Rapidity(spec) => spec.validate(false, "pp_rapidity")?,
            PpLongitudinalSpec::FeynmanX(spec) => spec.validate(false, "pp_feynman_x")?,
        }
        if let Some(spec) = raw.pp_invariant_mass {
            spec.validate(true, "pp_invariant_mass")?;
        }

        // Validate every frame's metadata, links, and kinematic parameters.
        for (i, frame) in raw.frames.iter().enumerate() {
            ensure_topology(frame.id == GenFrameId(i), || {
                format!("GenTree frame at index {i} has mismatched id {}", frame.id)
            })?;
            if i != raw.lab_frame.0 {
                ensure_topology(!frame.kind.is_lab(), || {
                    format!(
                        "GenTree non-root frame '{}' cannot be a lab frame",
                        frame.name
                    )
                })?;
                let parent = frame.parent.ok_or_else(|| {
                    crate::engine::errors::invalid_topology(format!(
                        "GenTree non-lab frame '{}' has no parent",
                        frame.name
                    ))
                })?;
                ensure_topology(parent.0 < n_frames, || {
                    format!(
                        "GenTree frame '{}' has out-of-bounds parent {parent}",
                        frame.name
                    )
                })?;
            }
            if frame.kind.is_terminal() {
                ensure_topology(frame.children.is_empty(), || {
                    format!(
                        "GenTree terminal frame '{}' cannot have children",
                        frame.name
                    )
                })?;
            } else if frame.kind.is_decay() {
                ensure_topology(frame.children.len() >= 2, || {
                    format!(
                        "decay/resonance generator frame '{}' must have >= 2 children, found {}",
                        frame.name,
                        frame.children.len()
                    )
                })?;
            }
            for (pos, &child) in frame.children.iter().enumerate() {
                ensure_topology(child.0 < n_frames, || {
                    format!(
                        "GenTree frame '{}' has out-of-bounds child {child}",
                        frame.name
                    )
                })?;
                ensure_topology(raw.frames[child.0].parent == Some(GenFrameId(i)), || {
                    format!(
                        "GenTree child {child} of frame '{}' does not point back to parent {}",
                        frame.name, frame.id
                    )
                })?;
                ensure_topology(!frame.children[..pos].contains(&child), || {
                    format!(
                        "GenTree frame '{}' lists duplicate child {child}",
                        frame.name
                    )
                })?;
            }

            match frame.kind {
                GenFrameKind::ResonanceGen => {
                    ensure_config(frame.mass.is_finite() && frame.mass > 0.0, || {
                        format!(
                            "resonance '{}' pole_mass must be finite and > 0, got {}",
                            frame.name, frame.mass
                        )
                    })?;
                    ensure_config(frame.width.is_finite() && frame.width > 0.0, || {
                        format!(
                            "resonance '{}' width must be finite and > 0, got {}",
                            frame.name, frame.width
                        )
                    })?;
                    if let Some(lo) = frame.mass_min {
                        ensure_config(lo.is_finite() && lo >= 0.0, || {
                            format!(
                                "resonance '{}' mass_min must be finite and >= 0, got {lo}",
                                frame.name
                            )
                        })?;
                    }
                    if let Some(hi) = frame.mass_max {
                        let lo = frame.mass_min.unwrap_or(0.0);
                        ensure_config(hi.is_finite() && hi >= lo, || {
                            format!(
                                "resonance '{}' mass range [{lo}, {hi}] is invalid",
                                frame.name
                            )
                        })?;
                    }
                }
                _ => {
                    ensure_config(frame.mass.is_finite() && frame.mass >= 0.0, || {
                        format!(
                            "frame '{}' mass must be finite and >= 0, got {}",
                            frame.name, frame.mass
                        )
                    })?;
                    ensure_config(
                        frame.width == 0.0 && frame.mass_min.is_none() && frame.mass_max.is_none(),
                        || {
                            format!(
                                "non-resonance frame '{}' cannot set resonance width or mass range",
                                frame.name
                            )
                        },
                    )?;
                }
            }
            if let Some(spec) = frame.cos_theta {
                ensure_config(frame.kind.is_decay(), || {
                    format!(
                        "non-decay frame '{}' cannot set decay cos_theta",
                        frame.name
                    )
                })?;
                spec.validate(false, "decay_cos_theta")?;
            }
            if let Some(spec) = frame.phi {
                ensure_config(frame.kind.is_decay(), || {
                    format!("non-decay frame '{}' cannot set decay phi", frame.name)
                })?;
                spec.validate(false, "decay_phi")?;
            }
        }

        // Verify the frames form a single connected acyclic tree rooted at `lab_frame`.
        let mut visited = vec![false; n_frames];
        let mut stack = vec![raw.lab_frame];
        while let Some(id) = stack.pop() {
            ensure_topology(!visited[id.0], || {
                format!(
                    "GenTree contains a cycle involving frame '{}'",
                    raw.frames[id.0].name
                )
            })?;
            visited[id.0] = true;
            stack.extend(&raw.frames[id.0].children);
        }
        ensure_topology(visited.iter().all(|&seen| seen), || {
            "GenTree contains frames unreachable from lab_frame".to_owned()
        })?;

        // Recompute `min_possible_mass` and verify it matches the stored values.
        let root_child = raw.frames[raw.lab_frame.0].children[0];
        let mut recomputed = raw.frames.clone();
        let root_min =
            set_min_possible_masses(&mut recomputed, root_child, raw.pp_invariant_mass.is_some())?;
        recomputed[raw.lab_frame.0].min_possible_mass = root_min;
        for (stored, expected) in raw.frames.iter().zip(&recomputed) {
            ensure_config(
                stored.min_possible_mass.is_finite()
                    && stored.min_possible_mass == expected.min_possible_mass,
                || {
                    format!(
                        "GenTree frame '{}' stored min_possible_mass ({}) does not match derived value ({})",
                        stored.name, stored.min_possible_mass, expected.min_possible_mass
                    )
                },
            )?;
        }
        validate_pp_feasibility(
            &recomputed,
            root_child,
            root_min,
            raw.pp_sqrt_s,
            raw.pp_invariant_mass,
        )?;

        Ok(Self {
            lab_frame: raw.lab_frame,
            frames: raw.frames,
            pp_sqrt_s: raw.pp_sqrt_s,
            lab_pt: raw.lab_pt,
            lab_pz: raw.lab_pz,
            lab_phi: raw.lab_phi,
            pp_longitudinal: raw.pp_longitudinal,
            pp_invariant_mass: raw.pp_invariant_mass,
        })
    }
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
