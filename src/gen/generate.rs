//! Event generation: mass and momentum sampling and the top-down decay of a
//! [`GenTree`] into a [`GeneratedEvent`].

use core::f64::consts::PI;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::engine::errors::invalid_input;
use crate::error::RjrError;
use crate::gen::event::{GeneratedEvent, GeneratedFrame};
use crate::gen::phase_space::{decay_2body, decay_nbody, MASS_THRESHOLD_EPS};
use crate::gen::rng::SeededRng;
use crate::gen::tree::{
    min_decay_mass, GenFrameId, GenFrameKind, GenFrameSpec, GenTree, PpLongitudinalSpec,
};
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};
use crate::math;

/// Minimum invariant mass required for a generator frame to define a rest-frame boost.
const MIN_BOOSTABLE_MASS: f64 = 1e-8;

/// Maximum retries for sampling constrained sibling resonance masses or `pp` kinematics.
const MAX_SAMPLE_RETRIES: usize = 10_000;

impl GenTree {
    /// Generates a single deterministic toy MC event from `rng`.
    pub fn generate(&self, rng: &mut SeededRng) -> Result<GeneratedEvent, RjrError> {
        let root = self.frames[self.lab_frame.0].children[0];

        // 1. Sample all frame invariant masses respecting kinematic thresholds.
        let mut masses = vec![0.0; self.frames.len()];
        masses[root.0] = self.sample_root_mass(root, rng)?;
        self.sample_masses_below(root, &mut masses, rng)?;
        masses[self.lab_frame.0] = masses[root.0];

        // 2. Sample the lab-frame 4-momentum of the root child.
        let p_root = self.sample_root_momentum(masses[root.0], rng)?;
        let mut frames: Vec<GeneratedFrame> = self
            .frames
            .iter()
            .zip(&masses)
            .map(|(f, &mass)| self.frame_at_rest(f, mass))
            .collect();
        frames[self.lab_frame.0].p_in_prod = p_root;
        set_production_momentum(&mut frames[root.0], p_root);

        // 3. Top-down recursive decay generation in each parent's rest frame.
        self.decay(root, &mut frames, rng)?;

        // 4. Transport all momenta from their production frames to the lab.
        let mut event = GeneratedEvent {
            lab_frame: self.lab_frame,
            frames,
        };
        for idx in 0..event.frames.len() {
            event.frames[idx].p_in_lab = event.four_vector_in(GenFrameId(idx), self.lab_frame)?;
        }
        Ok(event)
    }

    /// Generates `n` events deterministically using per-event sub-seeds derived
    /// from `seed` via [`SeededRng::for_event`].
    ///
    /// Produces bit-for-bit identical output to [`Self::generate_batch_par`].
    pub fn generate_batch(&self, n: usize, seed: u64) -> Result<Vec<GeneratedEvent>, RjrError> {
        (0..n)
            .map(|idx| self.generate_in_batch(idx, seed))
            .collect()
    }

    /// Generates `n` events in parallel using Rayon with deterministic per-event
    /// sub-seeds derived from `seed`, yielding results bit-for-bit identical to
    /// [`Self::generate_batch`].
    #[cfg(feature = "rayon")]
    pub fn generate_batch_par(&self, n: usize, seed: u64) -> Result<Vec<GeneratedEvent>, RjrError> {
        // All results are collected first, so that the lowest failing index is reported.
        let results: Vec<Result<GeneratedEvent, RjrError>> = (0..n)
            .into_par_iter()
            .map(|idx| self.generate_in_batch(idx, seed))
            .collect();
        results.into_iter().collect()
    }

    fn generate_in_batch(&self, idx: usize, seed: u64) -> Result<GeneratedEvent, RjrError> {
        self.generate(&mut SeededRng::for_event(seed, idx))
            .map_err(|e| e.in_event(idx))
    }

    /// Samples the mass of the lab frame's child from `pp_invariant_mass` if
    /// configured, or otherwise using the frame's own mass/resonance definition.
    fn sample_root_mass(&self, root: GenFrameId, rng: &mut SeededRng) -> Result<f64, RjrError> {
        let (Some(ecm), Some(spec)) = (self.pp_sqrt_s, self.pp_invariant_mass) else {
            let upper_bound = self.pp_sqrt_s.unwrap_or(f64::INFINITY);
            return sample_mass(&self.frames[root.0], upper_bound, rng);
        };
        let child_min = min_decay_mass(&self.frames, root);
        for _ in 0..MAX_SAMPLE_RETRIES {
            let m = spec.sample_nonneg(rng);
            if m + MASS_THRESHOLD_EPS >= child_min && m <= ecm + MASS_THRESHOLD_EPS {
                // Rounding may put `child_min` just above `ecm`.
                return Ok(m.clamp(child_min, ecm.max(child_min)));
            }
        }
        Err(invalid_input(format!(
            "failed to sample pp_invariant_mass inside [{child_min}, {ecm}] within {MAX_SAMPLE_RETRIES} retries"
        )))
    }

    /// Samples the masses of all descendants of `parent`, whose own mass is set.
    fn sample_masses_below(
        &self,
        parent: GenFrameId,
        masses: &mut [f64],
        rng: &mut SeededRng,
    ) -> Result<(), RjrError> {
        let children = &self.frames[parent.0].children;
        let is_resonance = |c: &GenFrameId| self.frames[c.0].kind == GenFrameKind::ResonanceGen;
        if children.iter().any(is_resonance) {
            self.sample_sibling_masses(parent, masses, rng)?;
        } else {
            for &c in children {
                masses[c.0] = self.frames[c.0].mass;
            }
        }
        for &c in children {
            self.sample_masses_below(c, masses, rng)?;
        }
        Ok(())
    }

    /// Samples the masses of the children of `parent` until they fit into its mass.
    fn sample_sibling_masses(
        &self,
        parent: GenFrameId,
        masses: &mut [f64],
        rng: &mut SeededRng,
    ) -> Result<(), RjrError> {
        let parent_mass = masses[parent.0];
        let GenFrameSpec { name, children, .. } = &self.frames[parent.0];
        let total_min = min_decay_mass(&self.frames, parent);
        if parent_mass + MASS_THRESHOLD_EPS < total_min {
            return Err(invalid_input(format!(
                "parent '{name}' mass ({parent_mass}) < sum of child minimum masses ({total_min})"
            )));
        }

        for _ in 0..MAX_SAMPLE_RETRIES {
            let mut sum = 0.0;
            for &c in children {
                let child = &self.frames[c.0];
                let other_min = total_min - child.min_possible_mass;
                let max_allowed = (parent_mass - other_min).max(child.min_possible_mass);
                masses[c.0] = sample_mass(child, max_allowed, rng)?;
                sum += masses[c.0];
            }
            if sum <= parent_mass + MASS_THRESHOLD_EPS {
                return Ok(());
            }
        }
        Err(invalid_input(format!(
            "could not sample valid child resonance masses under '{name}' (mass={parent_mass}) within {MAX_SAMPLE_RETRIES} retries"
        )))
    }

    /// Samples the lab momentum of the lab frame's child.
    fn sample_root_momentum(
        &self,
        root_mass: f64,
        rng: &mut SeededRng,
    ) -> Result<FourVector, RjrError> {
        let phi = match self.lab_phi {
            Some(phi) => phi,
            None => rng.uniform(-PI, PI),
        };
        let (sin_p, cos_p) = math::sincos(phi);
        let (pt, pz) = match self.pp_sqrt_s {
            Some(ecm) => self.sample_pp_momentum(ecm, root_mass, rng)?,
            None => (self.lab_pt.sample_nonneg(rng), self.lab_pz.sample(rng)),
        };
        let p = Vec3::new(pt * cos_p, pt * sin_p, pz);
        Ok(FourVector::from_vect_m(p, root_mass))
    }

    /// Samples `(pT, pz)` of a system of mass `root_mass` within the limits set by `sqrt(s)`.
    fn sample_pp_momentum(
        &self,
        ecm: f64,
        root_mass: f64,
        rng: &mut SeededRng,
    ) -> Result<(f64, f64), RjrError> {
        let (pt, mt) = self.sample_pp_pt(ecm, root_mass, rng)?;
        let pz_max = ((ecm * ecm - mt * mt).max(0.0)) / (2.0 * ecm);
        let y_max = if mt > 0.0 && mt < ecm {
            -math::log(mt / ecm)
        } else {
            0.0
        };

        let pz = match self.pp_longitudinal {
            PpLongitudinalSpec::PdfDefault | PpLongitudinalSpec::Rapidity(_) if y_max <= 0.0 => 0.0,
            PpLongitudinalSpec::PdfDefault => {
                mt * math::sinh(sample_pdf_rapidity(mt / ecm, y_max, rng))
            }
            PpLongitudinalSpec::Rapidity(spec) => {
                mt * math::sinh(spec.sample(rng).clamp(-y_max, y_max))
            }
            PpLongitudinalSpec::Pz(spec) => spec.sample(rng).clamp(-pz_max, pz_max),
            PpLongitudinalSpec::FeynmanX(spec) => {
                (0.5 * spec.sample(rng) * ecm).clamp(-pz_max, pz_max)
            }
        };
        Ok((pt, pz))
    }

    /// Samples `pT` until `M_T = sqrt(M^2 + pT^2) <= sqrt(s)` and returns both.
    fn sample_pp_pt(
        &self,
        ecm: f64,
        root_mass: f64,
        rng: &mut SeededRng,
    ) -> Result<(f64, f64), RjrError> {
        for _ in 0..MAX_SAMPLE_RETRIES {
            let pt = self.lab_pt.sample_nonneg(rng);
            let mt = (root_mass * root_mass + pt * pt).sqrt();
            if mt <= ecm + MASS_THRESHOLD_EPS {
                return Ok((pt, mt.min(ecm)));
            }
        }
        Err(invalid_input(format!(
            "PpLabGen failed to sample pT with M_T <= sqrt_s ({ecm}) for mass {root_mass}"
        )))
    }

    /// Generated state of `f` before its momentum is known.
    fn frame_at_rest(&self, f: &GenFrameSpec, mass: f64) -> GeneratedFrame {
        GeneratedFrame {
            id: f.id,
            name: f.name.clone(),
            kind: f.kind,
            parent: f.parent,
            children: f.children.clone(),
            prod_frame: f.parent.unwrap_or(self.lab_frame),
            p_in_prod: FourVector::ZERO,
            p_in_lab: FourVector::ZERO,
            parent_boost: Vec3::ZERO,
            mass,
            charge: f.charge,
            tags: f.tags,
        }
    }

    /// Decays `frame` and then its children, setting their momenta in its rest frame.
    fn decay(
        &self,
        frame: GenFrameId,
        frames: &mut [GeneratedFrame],
        rng: &mut SeededRng,
    ) -> Result<(), RjrError> {
        let f = &self.frames[frame.0];
        if f.children.is_empty() {
            return Ok(());
        }

        let mass = frames[frame.0].mass;
        let momenta = if let [c0, c1] = f.children[..] {
            let cos_theta = match f.cos_theta {
                Some(spec) => spec.sample(rng),
                None => rng.uniform(-1.0, 1.0),
            };
            let phi = match f.phi {
                Some(spec) => spec.sample(rng),
                None => rng.uniform(-PI, PI),
            };
            let z_axis = frames[frame.0].parent_boost;
            let (m0, m1) = (frames[c0.0].mass, frames[c1.0].mass);
            decay_2body(mass, m0, m1, cos_theta, phi, z_axis)?.to_vec()
        } else {
            let child_masses: Vec<f64> = f.children.iter().map(|c| frames[c.0].mass).collect();
            decay_nbody(mass, &child_masses, rng)?
        };
        for (&c, p) in f.children.iter().zip(momenta) {
            set_production_momentum(&mut frames[c.0], p);
        }

        for &c in &f.children {
            self.decay(c, frames, rng)?;
        }
        Ok(())
    }
}

/// The fixed mass of `f`, or a sample of its Breit-Wigner not above `upper_bound`.
fn sample_mass(f: &GenFrameSpec, upper_bound: f64, rng: &mut SeededRng) -> Result<f64, RjrError> {
    if f.kind != GenFrameKind::ResonanceGen {
        return Ok(f.mass);
    }
    let m_max = f.mass_max.unwrap_or(f64::INFINITY).min(upper_bound);
    rng.breit_wigner(f.mass, f.width, f.min_possible_mass, Some(m_max))
}

/// Samples a rapidity in `[-y_max, y_max]` with the weight `(1 - x_1)^2 (1 - x_2)^2`
/// for `x_{1,2} = ratio * exp(+-y)` with `ratio = M_T / sqrt(s)`, or `0` if no trial
/// is accepted.
fn sample_pdf_rapidity(ratio: f64, y_max: f64, rng: &mut SeededRng) -> f64 {
    let one_minus_ratio = (1.0 - ratio).max(0.0);
    let squared = one_minus_ratio * one_minus_ratio;
    let w_max = squared * squared;
    for _ in 0..MAX_SAMPLE_RETRIES {
        let y = rng.uniform(-y_max, y_max);
        let x1 = ratio * math::exp(y);
        let x2 = ratio * math::exp(-y);
        let f1 = (1.0 - x1).max(0.0);
        let f2 = (1.0 - x2).max(0.0);
        let w = f1 * f1 * f2 * f2;
        if w_max <= 0.0 || rng.uniform01() * w_max <= w {
            return y;
        }
    }
    0.0
}

/// Stores `frame`'s four-momentum `p` in its production frame and computes the
/// corresponding parent boost vector.
fn set_production_momentum(frame: &mut GeneratedFrame, p: FourVector) {
    let mut boost = Vec3::ZERO;
    if !frame.kind.is_terminal() && frame.mass > MIN_BOOSTABLE_MASS {
        let b = p.boost_vector();
        if is_valid_boost(b) {
            boost = b;
        }
    }
    frame.p_in_prod = p;
    frame.parent_boost = -boost;
}
