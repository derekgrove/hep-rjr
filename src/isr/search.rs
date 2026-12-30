//! Input checks and the exhaustive jet/lepton assignment search shared by the
//! `JetsLeps_ISR` solver, the `Leps_ISR` solver, and the trace.

use crate::error::RjrError;
use crate::kernels::{minimum_mass_2body, set_mass_inv, set_rapidity_inv_axis};
use crate::lorentz::{FourVector, Vec3};

use super::jets_leps_isr::{EventInputRef, ObjectSide, MAX_JETS};

/// Maximum allowed absolute magnitude for any input four-vector or MET component (`1e70`),
/// preventing `p^2` and `p^4` (`get_p`, `Vec3::angle`) overflow to `inf` / `NaN` inside kinematics.
const MAX_INPUT_MAGNITUDE: f64 = 1e70;

/// Requires one b-tag flag per jet, or none at all.
pub(super) fn validate_btag_count(n_btags: usize, n_jets: usize) -> Result<(), RjrError> {
    if n_btags != 0 && n_btags != n_jets {
        return Err(RjrError::shape_mismatch(format!(
            "jet_is_btag length ({n_btags}) does not match jets length ({n_jets})"
        )));
    }
    Ok(())
}

/// Checks b-tag shape, finiteness, and magnitude of every input component.
pub(super) fn validate_components(input: EventInputRef<'_>) -> Result<(), RjrError> {
    validate_btag_count(input.jet_is_btag.len(), input.jets.len())?;

    let met = input.met;
    if !met.is_finite() {
        return Err(RjrError::invalid_input("non-finite MET component"));
    }
    if met.to_array().iter().any(|c| c.abs() > MAX_INPUT_MAGNITUDE) {
        return Err(RjrError::invalid_input(format!(
            "MET magnitude exceeds safe kinematic limit ({MAX_INPUT_MAGNITUDE:.0e})"
        )));
    }

    validate_four_vectors(input.jets, "jet")?;
    validate_four_vectors(input.leptons, "lepton")
}

fn validate_four_vectors(objects: &[FourVector], kind: &str) -> Result<(), RjrError> {
    for (i, v) in objects.iter().enumerate() {
        if !v.is_finite() {
            return Err(RjrError::invalid_input(format!(
                "non-finite {kind} four-vector at index {i}"
            )));
        }
        if v.to_array().iter().any(|c| c.abs() > MAX_INPUT_MAGNITUDE) {
            return Err(RjrError::invalid_input(format!(
                "{kind} four-vector at index {i} magnitude exceeds safe kinematic limit ({MAX_INPUT_MAGNITUDE:.0e})"
            )));
        }
    }
    Ok(())
}

/// Exact `CombinatoricGroup::AddLabFrameFourVector` (`CombinatoricGroup.cc:158-163`):
/// negative mass is first zeroed via `SetVectM(V.Vect(), 0.)`, then `State::SetFourVector`
/// clamps `max(0., P.M())` and recomputes energy.
fn normalize_input(v: FourVector) -> FourVector {
    let p = if v.m() < 0.0 {
        FourVector::from_vect_m(v.vect(), 0.0)
    } else {
        v
    };
    p.state_clamped()
}

/// Assignment of every input jet and lepton to `ISR`, side `a`, or side `b`, as bitmasks over
/// input indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Partition {
    /// Jets in `S`; the others are in `ISR`.
    pub s_jets: usize,
    /// The subset of `s_jets` on side `b`.
    pub b_jets: usize,
    /// Leptons on side `b`; the others are on side `a`.
    pub b_leps: usize,
}

impl Partition {
    /// Builds a partition from the public trace masks, whose `sjet_mask` bit `k` refers to the
    /// `k`-th jet *in `S`*.
    pub fn from_masks(isr_mask: u64, lep_mask: u64, sjet_mask: u64) -> Self {
        let s_jets = isr_mask as usize;
        let b_jets = jet_indices(s_jets)
            .enumerate()
            .filter(|(k, _)| (sjet_mask >> k) & 1 == 1)
            .map(|(_, jet)| 1 << jet)
            .sum();
        Self {
            s_jets,
            b_jets,
            b_leps: lep_mask as usize,
        }
    }

    /// Side-`b` jets re-indexed over the jets in `S` (inverse of [`Self::from_masks`]).
    pub fn sjet_mask(self) -> u64 {
        jet_indices(self.s_jets)
            .enumerate()
            .map(|(k, jet)| ((self.b_jets as u64 >> jet) & 1) << k)
            .sum()
    }

    pub fn jet_side(self, jet: usize) -> ObjectSide {
        if (self.s_jets >> jet) & 1 == 0 {
            ObjectSide::Isr
        } else if (self.b_jets >> jet) & 1 == 0 {
            ObjectSide::SideA
        } else {
            ObjectSide::SideB
        }
    }

    pub fn lepton_side(self, lepton: usize) -> ObjectSide {
        if (self.b_leps >> lepton) & 1 == 0 {
            ObjectSide::SideA
        } else {
            ObjectSide::SideB
        }
    }
}

/// Indices of the jets set in `mask`, ascending.
fn jet_indices(mask: usize) -> impl Iterator<Item = usize> {
    (0..MAX_JETS).filter(move |jet| (mask >> jet) & 1 == 1)
}

/// The subset of `mask` that follows `subset` in ascending numeric order.
#[inline]
pub(super) fn next_subset(subset: usize, mask: usize) -> usize {
    subset.wrapping_sub(mask) & mask
}

/// One evaluated partition: visible hemispheres, invisible system, and search metrics.
#[derive(Debug, Clone, Copy)]
pub(super) struct Candidate {
    pub partition: Partition,
    /// Visible hemisphere sums `Ja + La` and `Jb + Lb`.
    pub va: FourVector,
    pub vb: FourVector,
    /// Inner objective `M^2(Va) + M^2(Vb)`.
    pub inner_metric: f64,
    /// Invisible mass set by `InvM`.
    pub m_i: f64,
    /// Invisible system after `InvM` and `InvEta`.
    pub inv: FourVector,
    /// Outer objective `M_T^2(ISR) + M_T^2(S)`.
    pub outer_metric: f64,
}

/// Normalized inputs and their precomputed subset sums.
#[derive(Debug, Default, Clone)]
pub(super) struct SearchTables {
    pub jets: Vec<FourVector>,
    pub leptons: Vec<FourVector>,
    /// Sum of the jets in every bitmask.
    pub jet_sums: Vec<FourVector>,
    /// Sum of the leptons in every bitmask.
    pub lep_sums: Vec<FourVector>,
}

impl SearchTables {
    pub fn reserve(&mut self, n_jets: usize, n_leps: usize) {
        reserve_to(&mut self.jets, n_jets);
        reserve_to(&mut self.leptons, n_leps);
        reserve_to(&mut self.jet_sums, 1 << n_jets);
        reserve_to(&mut self.lep_sums, 1 << n_leps);
    }

    /// Normalizes one event and tabulates its subset sums. `Leps_ISR` passes no jets, because
    /// its jets are not part of the search.
    pub fn load(&mut self, jets: &[FourVector], leptons: &[FourVector]) {
        self.jets.clear();
        self.jets.extend(jets.iter().copied().map(normalize_input));
        self.leptons.clear();
        self.leptons
            .extend(leptons.iter().copied().map(normalize_input));
        fill_subset_sums(&self.jets, &mut self.jet_sums);
        fill_subset_sums(&self.leptons, &mut self.lep_sums);
    }

    /// `CombSplit_ISR`: the winning candidate over every ISR/S jet split with at least one ISR
    /// jet. Ties go to the smallest `s_jets`. `on_candidate` sees each split's best candidate.
    pub fn search(&self, met: Vec3, mut on_candidate: impl FnMut(&Candidate)) -> Candidate {
        let all_jets = self.jet_sums.len() - 1;
        let mut winner = self.evaluate_split(0, met);
        on_candidate(&winner);
        for s_jets in 1..all_jets {
            let candidate = self.evaluate_split(s_jets, met);
            on_candidate(&candidate);
            if candidate.outer_metric < winner.outer_metric {
                winner = candidate;
            }
        }
        winner
    }

    /// Best hemisphere assignment for a fixed ISR/S jet split.
    pub fn evaluate_split(&self, s_jets: usize, met: Vec3) -> Candidate {
        self.evaluate(self.best_hemispheres(s_jets), met)
    }

    /// `CombSplit_L` x `CombSplit_J`: the assignment minimizing `M^2(Va) + M^2(Vb)`, scanning
    /// leptons in the outer loop and jets in the inner loop. Ties go to the earliest assignment.
    fn best_hemispheres(&self, s_jets: usize) -> Partition {
        // Exchanging sides a and b gives a bit-identical metric, and of two mirrored assignments
        // the one with the last lepton (or, without leptons, the last S jet) on side a is scanned
        // first. It therefore wins every tie, and the other half need not be scanned.
        let all_leps = self.lep_sums.len() - 1;
        let (lep_codes, free_jets) = if all_leps > 0 {
            (self.lep_sums.len() / 2, s_jets)
        } else {
            (1, without_highest_bit(s_jets))
        };

        let mut best_metric = f64::INFINITY;
        let mut best = Partition {
            s_jets,
            b_jets: 0,
            b_leps: 0,
        };
        for b_leps in 0..lep_codes {
            let la = self.lep_sums[all_leps ^ b_leps];
            let lb = self.lep_sums[b_leps];
            let mut b_jets = 0;
            loop {
                let va = self.jet_sums[s_jets ^ b_jets] + la;
                let vb = self.jet_sums[b_jets] + lb;
                let metric = va.m2() + vb.m2();
                if metric < best_metric {
                    best_metric = metric;
                    best.b_jets = b_jets;
                    best.b_leps = b_leps;
                }
                if b_jets == free_jets {
                    break;
                }
                b_jets = next_subset(b_jets, free_jets);
            }
        }
        best
    }

    /// Evaluates both objectives and the invisible system for one partition, in exact
    /// RestFrames operation order.
    pub fn evaluate(&self, partition: Partition, met: Vec3) -> Candidate {
        let [ja, la, jb, lb] = self.hemisphere_sums(partition);
        let va = ja + la;
        let vb = jb + lb;
        let jets_s = self.jet_sums[partition.s_jets];
        let leps = self.all_leptons();

        // InvM -> InvEta inside CombSplit_ISR.
        let m_i = minimum_mass_2body(va, vb, 0.0, 0.0);
        let inv = set_rapidity_inv_axis(set_mass_inv(met, m_i), jets_s + leps, Vec3::Z_AXIS);

        // Transverse `MinMassesSqCombJigsaw::EvaluateMetric` (`MinMassesSqCombJigsaw.cc:51-65`),
        // where S is the sum of three separately projected states.
        let transverse = |v: FourVector| v.transverse_projected(Vec3::Z_AXIS);
        let s_transverse = transverse(jets_s) + transverse(leps) + transverse(inv);

        Candidate {
            partition,
            va,
            vb,
            inner_metric: va.m2() + vb.m2(),
            m_i,
            inv,
            outer_metric: transverse(self.isr_sum(partition)).m2() + s_transverse.m2(),
        }
    }

    /// Lab sums `[Ja, La, Jb, Lb]`.
    pub fn hemisphere_sums(&self, partition: Partition) -> [FourVector; 4] {
        let all_leps = self.lep_sums.len() - 1;
        [
            self.jet_sums[partition.s_jets ^ partition.b_jets],
            self.lep_sums[all_leps ^ partition.b_leps],
            self.jet_sums[partition.b_jets],
            self.lep_sums[partition.b_leps],
        ]
    }

    pub fn isr_sum(&self, partition: Partition) -> FourVector {
        let all_jets = self.jet_sums.len() - 1;
        self.jet_sums[all_jets ^ partition.s_jets]
    }

    pub fn all_leptons(&self) -> FourVector {
        self.lep_sums[self.lep_sums.len() - 1]
    }
}

fn without_highest_bit(mask: usize) -> usize {
    match mask.checked_ilog2() {
        Some(bit) => mask ^ (1 << bit),
        None => 0,
    }
}

/// Fills `sums[mask]` with the bit-exact left-associated ascending-index sum
/// `(((0 + obj[i_0]) + obj[i_1]) + ...)` over the bits `i_0 < i_1 < ...` of `mask`.
fn fill_subset_sums(objects: &[FourVector], sums: &mut Vec<FourVector>) {
    sums.clear();
    sums.resize(1 << objects.len(), FourVector::ZERO);
    for (i, &object) in objects.iter().enumerate() {
        // Every mask whose highest bit is `i` extends the sum over its lower bits.
        let bit = 1 << i;
        for lower in 0..bit {
            sums[lower | bit] = sums[lower] + object;
        }
    }
}

pub(super) fn reserve_to<T>(v: &mut Vec<T>, capacity: usize) {
    if v.capacity() < capacity {
        v.reserve(capacity - v.len());
    }
}
