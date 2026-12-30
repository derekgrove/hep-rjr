//! Event generation: mass and momentum sampling and the top-down decay of a
//! [`GenTree`] into a [`GeneratedEvent`].

use core::f64::consts::PI;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::RjrError;
use crate::gen::event::{gen_query_four_vector_in, GeneratedEvent, GeneratedFrame};
use crate::gen::phase_space::{decay_2body, decay_nbody};
use crate::gen::rng::SeededRng;
use crate::gen::tree::{GenFrameId, GenFrameKind, GenTree, PpLongitudinalSpec, MASS_THRESHOLD_EPS};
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
                        // Rounding may put `child_min` just above `ecm`.
                        sampled_m = Some(m.clamp(child_min, ecm.max(child_min)));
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
