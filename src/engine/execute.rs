//! Per-event execution of invisible and combinatoric jigsaws
//! (`Jigsaw::AnalyzeEvent`), including nested trials, overrides and tracing.

use core::cmp::Ordering;

use crate::engine::errors::{invalid_input, invalid_override};
use crate::engine::frame::FrameSpec;
use crate::engine::group::frame_set_equal;
use crate::engine::jigsaw::{
    CombinatoricCandidateTrace, CombinatoricJigsawTrace, CombinatoricRuleContext,
    CombinatoricSearchMode, CombinatoricSolveContext, InvisibleJigsawTrace, InvisibleRuleContext,
    InvisibleRuleHandle, InvisibleSplitBranch, Jigsaw, JigsawId, JigsawKind, JigsawOverride,
    MAX_JIGSAW_SLOTS,
};
use crate::engine::state::{StateId, StateStore};
use crate::error::RjrError;
use crate::kernels::{
    apply_optimal_rotation, cb_pair_minimum_mass, get_p_scale, is_valid_boost, minimum_mass_2body,
    minimum_mass_nbody, optimize_angle_1d, optimize_angles_3d, rotate_around, set_mass_inv,
    set_rapidity_inv_axis, split_invisible_2body, MinMassesSq2BodyBranch, EMPTY_SIDE_ENERGY,
};
use crate::lorentz::{clamp_nonneg, get_p, FourVector, Vec3};
use crate::math;

/// Collector of jigsaw traces during one event solve.
#[derive(Default)]
pub(crate) struct JigsawTraceSink {
    pub include_nested_trials: bool,
    pub combinatoric_traces: Vec<CombinatoricJigsawTrace>,
    pub invisible_traces: Vec<InvisibleJigsawTrace>,
}

/// Runs jigsaws on the state values of one event.
pub(crate) struct Executor<'a> {
    pub frames: &'a [FrameSpec],
    pub jigsaws: &'a [Jigsaw],
    pub overrides: &'a [JigsawOverride],
    pub max_trials: usize,
    pub store: &'a mut StateStore,
    /// Spare input lists for nested combinatoric jigsaws, so that trial loops do not allocate.
    pub input_buffers: &'a mut Vec<Vec<StateId>>,
    /// Set only while executed jigsaws are to be recorded.
    pub trace: Option<&'a mut JigsawTraceSink>,
    /// Assignment code of the enclosing combinatoric trial, if any.
    pub outer_trial_code: Option<usize>,
}

impl Executor<'_> {
    /// Executes a single jigsaw (`Jigsaw::AnalyzeEvent`), including the nested
    /// jigsaws of a combinatoric one, and records it if tracing is on.
    pub fn execute(&mut self, jid: JigsawId) -> Result<(), RjrError> {
        let j = &self.jigsaws[jid.0];
        if j.is_combinatoric() {
            return self.exec_combinatoric(j);
        }

        let parent_p = self.store.four_vector(j.parent());
        let branch = match &j.kind {
            JigsawKind::SetMassInv => self.set_mass(j, parent_p),
            JigsawKind::SetRapidityInv { axis } => self.set_rapidity(j, *axis, parent_p),
            // Fast path sharing the exact kernel with the ISR solvers.
            JigsawKind::MinMassesSqInv { n_pairs: 2 } => self.split_two_body(j, parent_p),
            JigsawKind::ContraBoostInv => self.split_contra_boost(j, parent_p),
            JigsawKind::CombinedCBInv { n_cb } => {
                self.split_combined_contra_boost(j, *n_cb, parent_p)
            }
            JigsawKind::CustomInv { rule, .. } => self.apply_invisible_rule(j, rule)?,
            _ => self.split_by_rotation(j, parent_p),
        };
        self.record_invisible(j, branch, parent_p);
        Ok(())
    }

    /// Runs the nested dependency jigsaws of `j` for the trial `trial_code`.
    fn execute_nested(&mut self, j: &Jigsaw, trial_code: usize) -> Result<(), RjrError> {
        let outer_trial_code = self.outer_trial_code.replace(trial_code);
        let result = j
            .execute_jigsaws
            .iter()
            .try_for_each(|&nested| self.execute(nested));
        self.outer_trial_code = outer_trial_code;
        result
    }

    /// Runs `trials` with tracing suspended.
    fn untraced<T>(&mut self, trials: impl FnOnce(&mut Self) -> T) -> T {
        let trace = self.trace.take();
        let result = trials(self);
        self.trace = trace;
        result
    }

    fn view<'v>(&'v self, j: &'v Jigsaw) -> InvisibleRuleContext<'v> {
        InvisibleRuleContext {
            j,
            frames: self.frames,
            jigsaws: self.jigsaws,
            store: self.store,
        }
    }

    // ------------------------------------------------------------------
    // Invisible jigsaws
    // ------------------------------------------------------------------

    fn record_invisible(&mut self, j: &Jigsaw, branch: InvisibleSplitBranch, parent_p: FourVector) {
        if self.trace.is_none() {
            return;
        }
        let minimum_mass = match j.kind {
            JigsawKind::SetRapidityInv { .. } | JigsawKind::CustomInv { .. } => None,
            JigsawKind::SetMassInv
            | JigsawKind::ContraBoostInv
            | JigsawKind::CombinedCBInv { .. } => Some(self.view(j).minimum_mass()),
            _ => Some(parent_p.m()),
        };
        let record = InvisibleJigsawTrace {
            jigsaw: j.id,
            name: j.name.clone(),
            branch,
            parent_p,
            minimum_mass,
            child_outputs: j
                .child_states
                .iter()
                .map(|&sid| self.store.four_vector(sid))
                .collect(),
            outer_trial_code: self.outer_trial_code,
        };
        if let Some(sink) = self.trace.as_deref_mut() {
            sink.invisible_traces.push(record);
        }
    }

    fn apply_invisible_rule(
        &mut self,
        j: &Jigsaw,
        rule: &InvisibleRuleHandle,
    ) -> Result<InvisibleSplitBranch, RjrError> {
        let mut out = vec![FourVector::ZERO; j.child_states.len()];
        rule.0.solve(&self.view(j), &mut out)?;
        if let Some(i) = out.iter().position(|p| !p.is_finite()) {
            return Err(invalid_input(format!(
                "custom invisible rule '{}' produced non-finite four-vector for child {i}",
                j.name
            )));
        }
        for (&sid, &p) in j.child_states.iter().zip(&out) {
            self.store.set_four_vector(sid, p);
        }
        Ok(InvisibleSplitBranch::Custom)
    }

    /// `SetMassInvJigsaw::AnalyzeEvent` (`SetMassInvJigsaw.cc:53-64`).
    fn set_mass(&mut self, j: &Jigsaw, parent_p: FourVector) -> InvisibleSplitBranch {
        let m = clamp_nonneg(self.view(j).child_state_minimum_mass(0));
        self.store
            .set_four_vector_clamped(j.child_states[0], set_mass_inv(parent_p.vect(), m));
        InvisibleSplitBranch::SetMass
    }

    /// `SetRapidityInvJigsaw::AnalyzeEvent` (`SetRapidityInvJigsaw.cc:51-72`).
    fn set_rapidity(
        &mut self,
        j: &Jigsaw,
        axis: Vec3,
        parent_p: FourVector,
    ) -> InvisibleSplitBranch {
        let vis_p = self.store.sum_four_vectors(&j.dep_states[0]);
        self.store.set_four_vector_clamped(
            j.child_states[0],
            set_rapidity_inv_axis(parent_p, vis_p, axis),
        );
        InvisibleSplitBranch::SetRapidity
    }

    /// `MinMassesSqInvJigsaw::AnalyzeEvent` for two pairs.
    fn split_two_body(&mut self, j: &Jigsaw, parent_p: FourVector) -> InvisibleSplitBranch {
        let va = self.store.sum_four_vectors(&j.dep_states[0]);
        let vb = self.store.sum_four_vectors(&j.dep_states[1]);
        let ma = self.view(j).child_state_minimum_mass(0);
        let mb = self.view(j).child_state_minimum_mass(1);
        let split = split_invisible_2body(parent_p, va, vb, ma, mb);
        self.store
            .set_four_vector_clamped(j.child_states[0], split.inv_a);
        self.store
            .set_four_vector_clamped(j.child_states[1], split.inv_b);
        match split.branch {
            MinMassesSq2BodyBranch::DegenerateCmOrEmpty => {
                InvisibleSplitBranch::MinMassesSqDegenerateCmOrEmpty
            }
            MinMassesSq2BodyBranch::DegenerateInvOrVis => {
                InvisibleSplitBranch::MinMassesSqDegenerateInvOrVis
            }
            MinMassesSq2BodyBranch::TwoBody => InvisibleSplitBranch::MinMassesSqTwoBody,
        }
    }

    /// `MinMassesSqInvJigsaw::AnalyzeEvent` (`MinMassesSqInvJigsaw.cc:96-306`)
    /// for three or more pairs, `MinMassDiffInvJigsaw` and
    /// `MaxProbBreitWignerInvJigsaw`.
    ///
    /// All three work in the invisible rest frame, where each child starts out
    /// along its visible partner with its minimum mass, and differ only in how
    /// the children are then scaled and rotated.
    fn split_by_rotation(&mut self, j: &Jigsaw, parent_p: FourVector) -> InvisibleSplitBranch {
        let n_pairs = j.n_children();
        let (degenerate_cm_or_empty, degenerate_inv_or_vis) = match j.kind {
            JigsawKind::MinMassDiffInv { .. } => (
                InvisibleSplitBranch::MinMassDiffDegenerateCmOrEmpty,
                InvisibleSplitBranch::MinMassDiffDegenerateInvOrVis,
            ),
            JigsawKind::MaxProbBreitWignerInv { .. } => (
                InvisibleSplitBranch::MaxProbBreitWignerDegenerateCmOrEmpty,
                InvisibleSplitBranch::MaxProbBreitWignerDegenerateInvOrVis,
            ),
            _ => (
                InvisibleSplitBranch::MinMassesSqDegenerateCmOrEmpty,
                InvisibleSplitBranch::MinMassesSqDegenerateInvOrVis,
            ),
        };

        let mut inv = parent_p;
        let minv_tot = inv.m();
        let mut vis = FourVector::ZERO;
        let mut p_vis = Vec::with_capacity(n_pairs);
        for dep_slot in &j.dep_states[..n_pairs] {
            let pv = self.store.sum_four_vectors(dep_slot);
            vis += pv;
            p_vis.push(pv);
        }

        // Branch A: no centre-of-mass frame, or a visible slot is empty.
        let boost_cm = (vis + inv).boost_vector();
        if !is_valid_boost(boost_cm) || !p_vis.iter().all(|pv| pv.e > EMPTY_SIDE_ENERGY) {
            self.assign_all_to_first_child(j, inv, None);
            return degenerate_cm_or_empty;
        }

        inv.boost_in_place(-boost_cm);
        vis.boost_in_place(-boost_cm);
        for pv in &mut p_vis {
            pv.boost_in_place(-boost_cm);
        }

        // Branch B: no invisible or visible rest frame.
        let boost_inv = inv.boost_vector();
        let boost_vis = vis.boost_vector();
        if !is_valid_boost(boost_inv) || !is_valid_boost(boost_vis) {
            self.assign_all_to_first_child(j, inv, Some(boost_cm));
            return degenerate_inv_or_vis;
        }

        let mut p_inv = Vec::with_capacity(n_pairs);
        let mut m_inv = Vec::with_capacity(n_pairs);
        for (i, &pv) in p_vis.iter().enumerate() {
            let mi = clamp_nonneg(self.view(j).child_state_minimum_mass(i));
            m_inv.push(mi);
            p_inv.push(FourVector::from_vect_m(pv.boost(-boost_vis).vect(), mi));
        }
        for pv in &mut p_vis {
            pv.boost_in_place(-boost_inv);
        }

        // Branch C: arrange the children in the invisible rest frame.
        let branch = match &j.kind {
            JigsawKind::MinMassDiffInv { .. } => {
                equalize_pair_masses(minv_tot, &p_vis, &mut p_inv, &m_inv)
            }
            JigsawKind::MaxProbBreitWignerInv {
                pole_masses,
                widths,
            } => {
                let branch = if n_pairs == 2 {
                    let vdiff = (p_vis[0].vect() - p_vis[1].vect()).unit();
                    let pinv = get_p(minv_tot, m_inv[0], m_inv[1]);
                    set_back_to_back(&mut p_inv, vdiff, pinv, &m_inv);
                    InvisibleSplitBranch::MaxProbBreitWignerTwoBody
                } else {
                    scale_to_total_mass(minv_tot, &mut p_inv, &m_inv);
                    InvisibleSplitBranch::MaxProbBreitWignerMultiBody
                };
                optimize_invisible_rotation(&p_vis, &mut p_inv, |trial_inv| {
                    let mut neg_log_bw = 0.0;
                    for (i, (&vi, &ii)) in p_vis.iter().zip(trial_inv).enumerate() {
                        let den =
                            breit_wigner_denominator((vi + ii).m2(), pole_masses[i], widths[i]);
                        if den > 0.0 {
                            neg_log_bw += math::log(den);
                        } else {
                            return f64::INFINITY;
                        }
                    }
                    neg_log_bw
                });
                branch
            }
            _ => {
                apply_optimal_rotation(&p_vis, &mut p_inv);
                scale_to_total_mass(minv_tot, &mut p_inv, &m_inv);
                InvisibleSplitBranch::MinMassesSqMultiBody
            }
        };

        for (&sid, pi) in j.child_states.iter().zip(&p_inv) {
            self.store
                .set_four_vector(sid, pi.boost(boost_inv).boost(boost_cm));
        }
        branch
    }

    /// Degenerate splits: child 0 takes the whole invisible momentum `inv`
    /// (boosted back by `boost_cm` if given) and the other children rest.
    fn assign_all_to_first_child(&mut self, j: &Jigsaw, inv: FourVector, boost_cm: Option<Vec3>) {
        for (i, &sid) in j.child_states.iter().enumerate() {
            let mi = clamp_nonneg(self.view(j).child_state_minimum_mass(i));
            let p = match (i, boost_cm) {
                (0, None) => FourVector::from_vect_m(inv.vect(), mi),
                (0, Some(beta)) => FourVector::from_vect_m(inv.vect(), mi).boost(beta),
                _ => FourVector::from_vect_m(Vec3::ZERO, mi),
            };
            self.store.set_four_vector(sid, p);
        }
    }

    /// `ContraBoostInvJigsaw::AnalyzeEvent` (`ContraBoostInvJigsaw.cc:85-154`).
    fn split_contra_boost(&mut self, j: &Jigsaw, parent_p: FourVector) -> InvisibleSplitBranch {
        let mut vis = [0, 1].map(|slot| self.store.sum_four_vectors(&j.dep_states[slot]));
        let mut inv = parent_p;

        let boost = (vis[0] + vis[1] + inv).boost_vector();
        let valid_boost = is_valid_boost(boost);
        if valid_boost {
            vis[0].boost_in_place(-boost);
            vis[1].boost_in_place(-boost);
            inv.boost_in_place(-boost);
        }

        let min_mass = [0, 1].map(|i| self.view(j).child_state_minimum_mass(i));
        let mut pair = ContraBoostPair::new(vis, min_mass);
        let (sum_e, sum_ce) = pair.energy_sums();
        let e_tot2 = sum_e * sum_e - (vis[0] + vis[1]).m2() + inv.m2();
        pair.rescale(contra_boost_scale(e_tot2, sum_e, sum_ce));

        self.store_contra_boost_pair(j, 0, &pair, valid_boost.then_some(boost));
        InvisibleSplitBranch::ContraBoost
    }

    /// `CombinedCBInvJigsaw::AnalyzeEvent` (`CombinedCBInvJigsaw.cc:130-242`).
    fn split_combined_contra_boost(
        &mut self,
        j: &Jigsaw,
        n_cb: usize,
        parent_p: FourVector,
    ) -> InvisibleSplitBranch {
        let mut vis_tot = FourVector::ZERO;
        let mut vis_pairs = Vec::with_capacity(n_cb);
        for i in 0..n_cb {
            let vis =
                [2 * i, 2 * i + 1].map(|slot| self.store.sum_four_vectors(&j.dep_states[slot]));
            vis_tot += vis[0] + vis[1];
            vis_pairs.push(vis);
        }

        let boost = (vis_tot + parent_p).boost_vector();
        let valid_boost = is_valid_boost(boost);

        // Contra-boost each pair on its own at its minimum mass...
        let mut pairs = Vec::with_capacity(n_cb);
        let mut sum_e = 0.0;
        let mut sum_ce = 0.0;
        for (i, mut vis) in vis_pairs.into_iter().enumerate() {
            if valid_boost {
                vis[0].boost_in_place(-boost);
                vis[1].boost_in_place(-boost);
            }
            let min_mass = [2 * i, 2 * i + 1].map(|c| self.view(j).child_state_minimum_mass(c));
            let mut pair = ContraBoostPair::new(vis, min_mass);
            let pair_min_mass = self.view(j).contra_boost_pair_minimum_mass(i);
            let (pair_e, pair_ce) = pair.energy_sums();
            let e_tot2 = pair_e * pair_e + pair_min_mass * pair_min_mass - (vis[0] + vis[1]).m2();
            pair.rescale(contra_boost_scale(e_tot2, pair_e, pair_ce));

            let (pair_e, pair_ce) = pair.energy_sums();
            sum_e += pair_e;
            sum_ce += pair_ce;
            pairs.push(pair);
        }

        // ... then scale all pairs together to the total invisible mass.
        let e_tot2 = sum_e * sum_e + parent_p.m2() - vis_tot.m2();
        let scale = contra_boost_scale(e_tot2, sum_e, sum_ce);
        for (i, pair) in pairs.iter_mut().enumerate() {
            pair.rescale(scale);
            self.store_contra_boost_pair(j, i, pair, valid_boost.then_some(boost));
        }
        InvisibleSplitBranch::CombinedContraBoost
    }

    fn store_contra_boost_pair(
        &mut self,
        j: &Jigsaw,
        pair_index: usize,
        pair: &ContraBoostPair,
        boost: Option<Vec3>,
    ) {
        for (side, mut p) in pair.invisible_momenta().into_iter().enumerate() {
            if let Some(beta) = boost {
                p.boost_in_place(beta);
            }
            self.store
                .set_four_vector(j.child_states[2 * pair_index + side], p);
        }
    }

    // ------------------------------------------------------------------
    // Combinatoric jigsaws
    // ------------------------------------------------------------------

    /// Partitions the elements of the parent state among the child states.
    fn exec_combinatoric(&mut self, j: &Jigsaw) -> Result<(), RjrError> {
        let mut inputs = self.input_buffers.pop().unwrap_or_default();
        inputs.clear();
        inputs.extend_from_slice(&self.store.get(j.parent()).elements);
        let result = self.partition(j, &inputs);
        self.input_buffers.push(inputs);
        result
    }

    /// Selects the partitioning algorithm: an explicit override, a custom
    /// [`CombinatoricRule::solve`](crate::engine::jigsaw::CombinatoricRule::solve),
    /// the hemisphere split of `MinMassesComb`, beam search or enumeration.
    fn partition(&mut self, j: &Jigsaw, inputs: &[StateId]) -> Result<(), RjrError> {
        let n_input = inputs.len();
        if n_input < j.min_input_total {
            return Err(invalid_input(format!(
                "jigsaw '{}' requires at least {} input objects, got {n_input}",
                j.name, j.min_input_total
            )));
        }
        if j.excl_input_total && n_input != j.min_input_total {
            return Err(invalid_input(format!(
                "jigsaw '{}' requires exactly {} input objects, got {n_input}",
                j.name, j.min_input_total
            )));
        }

        if let Some(code) = self.override_code(j) {
            return self.partition_by_override(j, inputs, code);
        }
        if let JigsawKind::CustomComb { rule, .. } = &j.kind {
            let mut ctx = CombinatoricSolveContext {
                j,
                input_states: inputs,
                exec: Executor {
                    store: &mut *self.store,
                    input_buffers: &mut *self.input_buffers,
                    trace: None,
                    ..*self
                },
            };
            if let Some(assignments) = rule.0.solve(&mut ctx)? {
                return self.partition_by_rule(j, inputs, assignments);
            }
        }
        if n_input >= 2 && j.is_hemisphere_split() {
            return self.partition_by_hemispheres(j, inputs);
        }
        match j.search_mode {
            CombinatoricSearchMode::Exhaustive => self.partition_exhaustively(j, inputs),
            CombinatoricSearchMode::Beam { width } => self.partition_by_beam(j, inputs, width),
        }
    }

    fn override_code(&self, j: &Jigsaw) -> Option<usize> {
        self.overrides
            .iter()
            .find(|ov| ov.jigsaw == j.id)
            .map(|ov| ov.code)
    }

    fn partition_by_override(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        code: usize,
    ) -> Result<(), RjrError> {
        let n_codes = j.n_assignments(inputs.len())?;
        if code >= n_codes {
            return Err(invalid_override(format!(
                "override code {code} for jigsaw '{}' exceeds max {}",
                j.name,
                n_codes - 1
            )));
        }
        let assignments = decode_assignments(code, j.n_children(), inputs.len());
        apply_assignments(j, inputs, assignments.iter().copied(), self.store);
        if !j.child_constraints_hold(self.store) {
            return Err(invalid_override(format!(
                "override code {code} for jigsaw '{}' violates multiplicity/charge/tag constraints",
                j.name
            )));
        }
        self.execute_nested(j, code)?;
        if !j.object_constraints_hold(self.store) {
            return Err(invalid_override(format!(
                "override code {code} for jigsaw '{}' violates object charge constraints",
                j.name
            )));
        }
        let metric = combinatoric_metric(j, self.store).ok_or_else(|| {
            invalid_override(format!(
                "override code {code} for jigsaw '{}' was rejected by its metric",
                j.name
            ))
        })?;
        self.record_combinatoric(j, inputs, candidate(code, assignments, metric), Vec::new());
        Ok(())
    }

    /// Applies the assignment chosen by a custom solver.
    fn partition_by_rule(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        assignments: Vec<usize>,
    ) -> Result<(), RjrError> {
        let n_comb = j.n_children();
        if assignments.len() != inputs.len() {
            return Err(invalid_input(format!(
                "custom combinatoric solver '{}' returned {} assignments for {} inputs",
                j.name,
                assignments.len(),
                inputs.len()
            )));
        }
        if let Some(idx) = assignments.iter().position(|&part| part >= n_comb) {
            return Err(invalid_input(format!(
                "custom combinatoric solver '{}' returned invalid partition {} at index {idx} (n_partitions={n_comb})",
                j.name, assignments[idx]
            )));
        }
        apply_assignments(j, inputs, assignments.iter().copied(), self.store);
        if !j.child_constraints_hold(self.store) {
            return Err(invalid_input(format!(
                "custom combinatoric solver '{}' returned an assignment violating child constraints",
                j.name
            )));
        }
        let code = encode_assignments(&assignments, n_comb);
        self.execute_nested(j, code)?;
        if !j.object_constraints_hold(self.store) {
            return Err(invalid_input(format!(
                "custom combinatoric solver '{}' returned an assignment violating object constraints",
                j.name
            )));
        }
        let metric = combinatoric_metric(j, self.store).unwrap_or(0.0);
        self.record_combinatoric(j, inputs, candidate(code, assignments, metric), Vec::new());
        Ok(())
    }

    /// `O(N^3)` probe-pair hemisphere split for `MinMassesCombJigsaw`
    /// (`MinMassesCombJigsaw.cc:106-195`).
    fn partition_by_hemispheres(&mut self, j: &Jigsaw, inputs: &[StateId]) -> Result<(), RjrError> {
        let mut ps = Vec::with_capacity(inputs.len());
        let mut tot = FourVector::ZERO;
        for &sid in inputs {
            let mut p = self.store.four_vector(sid);
            if p.m() < 0.0 {
                p = FourVector::from_vect_m(p.vect(), 0.0);
            }
            if j.is_transverse() {
                p = p.transverse_projected(j.transverse_axis());
            }
            tot += p;
            ps.push(p);
        }
        let mut boost = tot.boost_vector();
        let bmag = boost.mag();
        if !bmag.is_finite() {
            boost = Vec3::ZERO;
        } else if bmag >= 1.0 {
            boost = boost.scale((1.0 - 1.0e-8) / bmag);
        }
        for p in &mut ps {
            p.boost_in_place(-boost);
        }

        let split = hemisphere_split(&ps).ok_or_else(|| {
            invalid_input(format!(
                "MinMassesCombJigsaw '{}' found no valid hemisphere split",
                j.name
            ))
        })?;

        // Note: RestFrames MinMassesCombJigsaw.cc:185 compares child 1 to itself,
        // so no post-hoc hemisphere swap occurs in C++ RestFrames.
        let mut assignments = vec![0usize; inputs.len()];
        for (side, members) in split.members.iter().enumerate() {
            let child = self.store.get_mut(j.child_states[side]);
            child.elements.clear();
            for &i in members {
                child.elements.push(inputs[i]);
                assignments[i] = side;
            }
        }
        let code = encode_assignments(&assignments, 2);
        self.execute_nested(j, code)?;
        self.record_combinatoric(
            j,
            inputs,
            candidate(code, assignments, split.metric),
            Vec::new(),
        );
        Ok(())
    }

    /// Exhaustive base-`k` LSB-first enumeration with strict `<` tie-breaking.
    fn partition_exhaustively(&mut self, j: &Jigsaw, inputs: &[StateId]) -> Result<(), RjrError> {
        let (n_comb, n_input) = (j.n_children(), inputs.len());
        let n_codes = j.n_assignments(n_input)?;
        if n_codes > self.max_trials {
            return Err(invalid_input(format!(
                "jigsaw '{}' combinatoric space {n_comb}^{n_input} = {n_codes} exceeds limit {}",
                j.name, self.max_trials
            )));
        }

        let trace_nested_trials = self
            .trace
            .as_deref()
            .is_some_and(|sink| sink.include_nested_trials);
        let mut best: Option<(usize, f64)> = None;
        let mut candidates = Vec::new();
        let mut rejection = None;
        for code in 0..n_codes {
            let parts = partitions_of_code(code, n_comb);
            let metric = if trace_nested_trials {
                self.evaluate_trial(j, inputs, parts, code, &mut rejection)?
            } else {
                self.untraced(|exec| exec.evaluate_trial(j, inputs, parts, code, &mut rejection))?
            };
            let Some(metric) = metric else { continue };
            if self.trace.is_some() {
                let assignments = decode_assignments(code, n_comb, n_input);
                candidates.push(candidate(code, assignments, metric));
            }
            // Exact C++ CombinatoricJigsaw.cc:450-458 strict `<` tie-breaking.
            if best.is_none_or(|(_, best_metric)| metric < best_metric) {
                best = Some((code, metric));
            }
        }
        let Some((code, metric)) = best else {
            return Err(rejection.unwrap_or_else(|| {
                invalid_input(format!(
                    "jigsaw '{}' found no combinatoric assignment satisfying constraints",
                    j.name
                ))
            }));
        };

        // Re-apply the winning assignment and its nested jigsaws.
        apply_assignments(j, inputs, partitions_of_code(code, n_comb), self.store);
        if trace_nested_trials {
            self.untraced(|exec| exec.execute_nested(j, code))?;
        } else {
            self.execute_nested(j, code)?;
        }
        if self.trace.is_some() {
            let assignments = decode_assignments(code, n_comb, n_input);
            self.record_combinatoric(j, inputs, candidate(code, assignments, metric), candidates);
        }
        Ok(())
    }

    /// Beam search followed by greedy single-object refinement, for multiplicities
    /// beyond the reach of enumeration.
    fn partition_by_beam(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        width: usize,
    ) -> Result<(), RjrError> {
        let n_comb = j.n_children();
        let mut best: Option<(Vec<usize>, f64)> = None;
        let mut candidates = Vec::new();
        let mut rejection = None;

        // Evaluate all beam completions with exact constraints, nested jigsaws and metric.
        for assignments in self.beam_completions(j, inputs, width)? {
            let Some(metric) = self.evaluate_untraced(j, inputs, &assignments, &mut rejection)?
            else {
                continue;
            };
            if self.trace.is_some() {
                let code = encode_assignments(&assignments, n_comb);
                candidates.push(candidate(code, assignments.clone(), metric));
            }
            if best
                .as_ref()
                .is_none_or(|&(_, best_metric)| metric < best_metric)
            {
                best = Some((assignments, metric));
            }
        }
        let Some((mut assignments, mut best_metric)) = best else {
            return Err(rejection.unwrap_or_else(|| {
                invalid_input(format!(
                    "beam search for jigsaw '{}' found no valid combinatoric assignment",
                    j.name
                ))
            }));
        };

        // Greedy single-object local refinement (up to 4 passes).
        for _pass in 0..4 {
            let mut improved = false;
            for idx in 0..inputs.len() {
                let orig_part = assignments[idx];
                for alt_part in (0..n_comb).filter(|&part| part != orig_part) {
                    assignments[idx] = alt_part;
                    let metric = self.evaluate_untraced(j, inputs, &assignments, &mut rejection)?;
                    if let Some(metric) = metric.filter(|&m| m < best_metric) {
                        best_metric = metric;
                        improved = true;
                        if self.trace.is_some() {
                            let code = encode_assignments(&assignments, n_comb);
                            candidates.push(candidate(code, assignments.clone(), metric));
                        }
                        break;
                    }
                    assignments[idx] = orig_part;
                }
            }
            if !improved {
                break;
            }
        }

        // Re-apply the winning assignment and its nested jigsaws.
        let code = encode_assignments(&assignments, n_comb);
        apply_assignments(j, inputs, assignments.iter().copied(), self.store);
        self.execute_nested(j, code)?;
        self.record_combinatoric(
            j,
            inputs,
            candidate(code, assignments, best_metric),
            candidates,
        );
        Ok(())
    }

    /// Grows assignments object by object in descending energy, keeping the
    /// `width` best partial assignments at each step. Returns complete
    /// assignments in input order.
    fn beam_completions(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        width: usize,
    ) -> Result<Vec<Vec<usize>>, RjrError> {
        let (n_comb, n_input) = (j.n_children(), inputs.len());
        let mut order: Vec<usize> = (0..n_input).collect();
        let energy = |i: usize| self.store.four_vector(inputs[i]).e;
        order.sort_by(|&a, &b| energy(b).total_cmp(&energy(a)));
        let ordered_inputs: Vec<StateId> = order.iter().map(|&i| inputs[i]).collect();

        // Each beam entry: partial assignment (in `order`) and per-partition counts.
        let mut beam = vec![(Vec::new(), vec![0usize; n_comb])];
        for (step, &sid) in ordered_inputs.iter().enumerate() {
            let remaining_after = n_input - 1 - step;
            let tags = self.store.get(sid).tags;
            let mut next: Vec<(f64, Vec<usize>, Vec<usize>)> =
                Vec::with_capacity(beam.len() * n_comb);

            for (partial, counts) in &beam {
                for part in 0..n_comb {
                    let mut counts = counts.clone();
                    counts[part] += 1;
                    // Prune exclusive upper bounds, forbidden tags, and minimum
                    // counts that the remaining objects can no longer satisfy.
                    let needed: usize = counts
                        .iter()
                        .zip(&j.min_for_child)
                        .map(|(&count, &min)| min.saturating_sub(count))
                        .sum();
                    if (j.excl_for_child[part] && counts[part] > j.min_for_child[part])
                        || (tags & j.forbidden_tags_for_child[part]) != 0
                        || needed > remaining_after
                    {
                        continue;
                    }

                    let partial = [partial.as_slice(), &[part]].concat();
                    // Complete assignments are ranked later with full validation.
                    let score = if remaining_after > 0 {
                        apply_assignments(j, &ordered_inputs, partial.iter().copied(), self.store);
                        self.partial_score(j)
                    } else {
                        0.0
                    };
                    next.push((score, partial, counts));
                }
            }

            if next.is_empty() {
                return Err(invalid_input(format!(
                    "beam search for jigsaw '{}' found no feasible partial assignment at step {step}",
                    j.name
                )));
            }
            if remaining_after > 0 {
                next.sort_by(|a, b| compare_scores(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
                next.truncate(width.max(1));
            }
            beam = next
                .into_iter()
                .map(|(_, partial, counts)| (partial, counts))
                .collect();
        }

        let to_input_order = |(partial, _): (Vec<usize>, Vec<usize>)| {
            let mut assignments = vec![0usize; n_input];
            for (&i, part) in order.iter().zip(partial) {
                assignments[i] = part;
            }
            assignments
        };
        Ok(beam.into_iter().map(to_input_order).collect())
    }

    /// Ranks a partial assignment by the metric or, if that needs nested jigsaws
    /// or rejects the trial, by the sum of squared partition masses.
    fn partial_score(&self, j: &Jigsaw) -> f64 {
        let metric = if j.execute_jigsaws.is_empty() {
            combinatoric_metric(j, self.store)
        } else {
            None
        };
        metric.unwrap_or_else(|| {
            j.child_states
                .iter()
                .map(|&sid| self.store.four_vector(sid).m2())
                .sum()
        })
    }

    /// Checks the assignment currently applied to the child states of `j` against
    /// all constraints, running nested dependency jigsaws in between.
    ///
    /// If a nested jigsaw rejects the trial with an input or override error, the
    /// trial is marked non-viable and the error is saved in `rejection`. Structural
    /// errors propagate immediately.
    pub fn trial_is_viable(
        &mut self,
        j: &Jigsaw,
        trial_code: usize,
        rejection: &mut Option<RjrError>,
    ) -> Result<bool, RjrError> {
        if !j.child_constraints_hold(self.store) {
            return Ok(false);
        }
        match self.execute_nested(j, trial_code) {
            Ok(()) => Ok(j.object_constraints_hold(self.store)),
            Err(e @ (RjrError::InvalidInput { .. } | RjrError::InvalidOverride { .. })) => {
                *rejection = Some(e);
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    /// Applies the assignment `parts` and returns its metric, or `None` if the
    /// trial is not viable.
    fn evaluate_trial(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        parts: impl Iterator<Item = usize>,
        trial_code: usize,
        rejection: &mut Option<RjrError>,
    ) -> Result<Option<f64>, RjrError> {
        apply_assignments(j, inputs, parts, self.store);
        if !self.trial_is_viable(j, trial_code, rejection)? {
            return Ok(None);
        }
        Ok(combinatoric_metric(j, self.store))
    }

    fn evaluate_untraced(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        assignments: &[usize],
        rejection: &mut Option<RjrError>,
    ) -> Result<Option<f64>, RjrError> {
        let parts = assignments.iter().copied();
        self.untraced(|exec| exec.evaluate_trial(j, inputs, parts, 0, rejection))
    }

    /// Records a solved combinatoric jigsaw. `candidates` holds every viable trial
    /// of a search and is empty if `winner` was found without one.
    fn record_combinatoric(
        &mut self,
        j: &Jigsaw,
        inputs: &[StateId],
        winner: CombinatoricCandidateTrace,
        mut candidates: Vec<CombinatoricCandidateTrace>,
    ) {
        let overridden = self.override_code(j).is_some();
        let Some(sink) = self.trace.as_deref_mut() else {
            return;
        };
        for candidate in &mut candidates {
            candidate.is_winner = candidate.assignments == winner.assignments;
            candidate.delta_from_winner = candidate.metric - winner.metric;
        }
        if candidates.is_empty() {
            candidates.push(winner.clone());
        }
        sink.combinatoric_traces.push(CombinatoricJigsawTrace {
            jigsaw: j.id,
            name: j.name.clone(),
            input_element_indices: inputs
                .iter()
                .enumerate()
                .map(|(i, &sid)| self.store.get(sid).source_index.unwrap_or(i))
                .collect(),
            n_partitions: j.n_children(),
            candidates,
            winner_code: winner.code,
            winner_assignments: winner.assignments,
            winner_metric: winner.metric,
            overridden,
            used_n3_hemisphere: !overridden && inputs.len() >= 2 && j.is_hemisphere_split(),
            outer_trial_code: self.outer_trial_code,
        });
    }
}

/// Order of beam scores: ascending with every NaN last. Like `<`, it does not
/// distinguish `-0.0` from `0.0`.
fn compare_scores(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

fn candidate(code: usize, assignments: Vec<usize>, metric: f64) -> CombinatoricCandidateTrace {
    CombinatoricCandidateTrace {
        code,
        assignments,
        metric,
        is_winner: true,
        delta_from_winner: 0.0,
    }
}

// ----------------------------------------------------------------------
// Minimum masses of invisible states
// ----------------------------------------------------------------------

impl InvisibleRuleContext<'_> {
    /// `InvisibleState::GetMinimumMass()` of child state `i` (`InvisibleState.cc:81-88`).
    pub(super) fn child_state_minimum_mass(&self, i: usize) -> f64 {
        let state = self.store.get(self.j.child_states[i]);
        match state.child_jigsaw {
            Some(next) => Self {
                j: &self.jigsaws[next.0],
                ..*self
            }
            .minimum_mass(),
            None if state.frames.len() == 1 => self.frames[state.frames[0].0].min_mass,
            None => 0.0,
        }
    }

    /// `InvisibleJigsaw::GetMinimumMass()` and its overrides.
    fn minimum_mass(&self) -> f64 {
        let n_children = self.j.child_states.len();
        match &self.j.kind {
            JigsawKind::SetMassInv | JigsawKind::SetRapidityInv { .. } => {
                clamp_nonneg(self.child_state_minimum_mass(0))
            }
            JigsawKind::MinMassesSqInv { .. }
            | JigsawKind::MinMassDiffInv { .. }
            | JigsawKind::MaxProbBreitWignerInv { .. } => {
                let mass_slot = |i: usize| {
                    self.store
                        .sum_four_vectors(&self.j.dep_states[n_children + i])
                };
                if n_children == 2 {
                    return minimum_mass_2body(
                        mass_slot(0),
                        mass_slot(1),
                        self.child_state_minimum_mass(0),
                        self.child_state_minimum_mass(1),
                    );
                }
                let p_vis: Vec<FourVector> = (0..n_children).map(mass_slot).collect();
                let m_inv: Vec<f64> = (0..n_children)
                    .map(|i| self.child_state_minimum_mass(i))
                    .collect();
                minimum_mass_nbody(&p_vis, &m_inv)
            }
            JigsawKind::ContraBoostInv | JigsawKind::CombinedCBInv { n_cb: 1 } => {
                self.contra_boost_pair_minimum_mass(0)
            }
            JigsawKind::CombinedCBInv { n_cb } => self.combined_contra_boost_minimum_mass(*n_cb),
            JigsawKind::CustomInv { rule, .. } => rule.0.minimum_mass(self),
            JigsawKind::MinMassesSqComb { .. }
            | JigsawKind::MinMassesComb { .. }
            | JigsawKind::MinMassChi2Comb { .. }
            | JigsawKind::MinMassDiffComb { .. }
            | JigsawKind::MaxProbBreitWignerComb { .. }
            | JigsawKind::CustomComb { .. } => 0.0,
        }
    }

    fn contra_boost_pair_minimum_mass(&self, pair: usize) -> f64 {
        cb_pair_minimum_mass(
            self.child_state_minimum_mass(2 * pair),
            self.child_state_minimum_mass(2 * pair + 1),
            self.store.sum_four_vectors(&self.j.dep_states[2 * pair]),
            self.store
                .sum_four_vectors(&self.j.dep_states[2 * pair + 1]),
        )
    }

    /// `CombinedCBInvJigsaw::GetMinimumMass()` for two or more pairs.
    fn combined_contra_boost_minimum_mass(&self, n_cb: usize) -> f64 {
        let mut m_min2 = 0.0;
        let mut minv2 = Vec::with_capacity(n_cb);
        let mut p_vis = Vec::with_capacity(n_cb);
        let mut m_vis2 = Vec::with_capacity(n_cb);
        for i in 0..n_cb {
            let m = self.contra_boost_pair_minimum_mass(i);
            minv2.push(m * m);
            m_min2 += m * m;
            let pv = self.store.sum_four_vectors(&self.j.dep_states[2 * i])
                + self.store.sum_four_vectors(&self.j.dep_states[2 * i + 1]);
            m_vis2.push(pv.m2());
            p_vis.push(pv);
        }

        let mass_ratio = |i: usize| {
            if minv2[i] > 0.0 && m_vis2[i] <= 0.0 {
                1.0
            } else {
                minv2[i] / m_vis2[i]
            }
        };
        for i in 0..(n_cb - 1) {
            for k in (i + 1)..n_cb {
                let cross = clamp_nonneg((p_vis[i] + p_vis[k]).m2() - m_vis2[i] - m_vis2[k]);
                if minv2[i] > m_vis2[i] || minv2[k] > m_vis2[k] {
                    let ri = mass_ratio(i);
                    let rk = mass_ratio(k);
                    let rmax = if ri > rk { ri } else { rk };
                    m_min2 += cross * rmax;
                } else {
                    m_min2 += cross;
                    let di = minv2[i] - m_vis2[i];
                    let dk = minv2[k] - m_vis2[k];
                    let dmax = if di > dk { di } else { dk };
                    m_min2 += dmax * 2.0;
                }
            }
        }
        clamp_nonneg(m_min2).sqrt()
    }
}

// ----------------------------------------------------------------------
// Contra-boost pairs
// ----------------------------------------------------------------------

/// One visible pair of a contra-boost split in the rest frame of the whole
/// (visible + invisible) system.
struct ContraBoostPair {
    vis: [FourVector; 2],
    /// Minimum masses of the two invisible partners (negative: tachyonic allowed).
    min_mass: [f64; 2],
    /// Coefficients `c1, c2` of the visible momenta in the invisible ones.
    c: [f64; 2],
}

impl ContraBoostPair {
    /// Computes the contra-boost coefficients up to their common scale.
    fn new(vis: [FourVector; 2], min_mass: [f64; 2]) -> Self {
        let [e1, e2] = [vis[0].e, vis[1].e];
        let [m1, m2] = [clamp_nonneg(vis[0].m()), clamp_nonneg(vis[1].m())];
        let minv = clamp_nonneg(min_mass[0].max(min_mass[1]));
        let mvis = m1.min(m2);

        let mut c = [1.0, 1.0];
        if minv < mvis {
            let mc2 = 2.0 * (e1 * e2 + vis[0].vect().dot(vis[1].vect()));
            let k1 = (m1 + m2) * (m1 - m2) * (1.0 - minv / mvis) + mc2 - 2.0 * m1 * m2
                + (m1 + m2) * (m1 - m2).abs() * minv / mvis;
            let k2 = -(m1 + m2) * (m1 - m2) * (1.0 - minv / mvis) + mc2 - 2.0 * m1 * m2
                + (m1 + m2) * (m1 - m2).abs() * minv / mvis;
            let denom = k1 * k1 * m1 * m1 + k2 * k2 * m2 * m2 + k1 * k2 * mc2;
            if denom > 0.0 {
                let xbar = clamp_nonneg(
                    (k1 + k2) * (k1 + k2) * (mc2 * mc2 - 4.0 * m1 * m1 * m2 * m2)
                        + 16.0 * minv * minv * denom,
                )
                .sqrt();
                let k_val = ((k1 * m1 * m1 - k2 * m2 * m2).abs() - 0.5 * (k2 - k1).abs() * mc2
                    + 0.5 * xbar)
                    / denom;
                c = [0.5 * (1.0 + k_val * k1), 0.5 * (1.0 + k_val * k2)];
            }
        }
        Self { vis, min_mass, c }
    }

    /// `(E1 + E2, c1 E1 + c2 E2)`.
    fn energy_sums(&self) -> (f64, f64) {
        let [e1, e2] = [self.vis[0].e, self.vis[1].e];
        (e1 + e2, self.c[0] * e1 + self.c[1] * e2)
    }

    fn rescale(&mut self, scale: f64) {
        self.c[0] *= scale;
        self.c[1] *= scale;
    }

    /// Invisible four-vectors, raised to their minimum masses if below them.
    fn invisible_momenta(&self) -> [FourVector; 2] {
        let [c1, c2] = self.c;
        let [e1, e2] = [self.vis[0].e, self.vis[1].e];
        let [p1, p2] = [self.vis[0].vect(), self.vis[1].vect()];
        let at_least = |p: Vec3, e: f64, min_mass: f64| {
            let inv = FourVector::new(p.x, p.y, p.z, e);
            if min_mass >= 0.0 && inv.m() < min_mass {
                FourVector::from_vect_m(p, min_mass)
            } else {
                inv
            }
        };
        [
            at_least(
                p1.scale(c1 - 1.0) - p2.scale(c2),
                (c1 - 1.0) * e1 + c2 * e2,
                self.min_mass[0],
            ),
            at_least(
                p2.scale(c2 - 1.0) - p1.scale(c1),
                c1 * e1 + (c2 - 1.0) * e2,
                self.min_mass[1],
            ),
        ]
    }
}

/// Common factor of the contra-boost coefficients that yields the squared total
/// energy `e_tot2`.
fn contra_boost_scale(e_tot2: f64, sum_e: f64, sum_ce: f64) -> f64 {
    if sum_ce > 0.0 {
        (clamp_nonneg(e_tot2).sqrt() + sum_e) / sum_ce / 2.0
    } else {
        0.0
    }
}

// ----------------------------------------------------------------------
// Arrangements in the invisible rest frame
// ----------------------------------------------------------------------

/// Scales all momenta by a common factor so that the total mass is `minv_tot`.
fn scale_to_total_mass(minv_tot: f64, p_inv: &mut [FourVector], m_inv: &[f64]) {
    let k = get_p_scale(minv_tot, p_inv, m_inv);
    for (pi, &mi) in p_inv.iter_mut().zip(m_inv) {
        *pi = FourVector::from_vect_m(pi.vect().scale(k), mi);
    }
}

fn set_back_to_back(p_inv: &mut [FourVector], dir: Vec3, pinv: f64, m_inv: &[f64]) {
    p_inv[0] = FourVector::from_vect_m(dir.scale(pinv), m_inv[0]);
    p_inv[1] = FourVector::from_vect_m(dir.scale(-pinv), m_inv[1]);
}

/// `MinMassDiffInvJigsaw`: minimizes the pairwise parent mass differences
/// `sum_{i<j} (M(V_i + I_i) - M(V_j + I_j))^2`.
fn equalize_pair_masses(
    minv_tot: f64,
    p_vis: &[FourVector],
    p_inv: &mut [FourVector],
    m_inv: &[f64],
) -> InvisibleSplitBranch {
    if p_vis.len() > 2 {
        scale_to_total_mass(minv_tot, p_inv, m_inv);
        optimize_invisible_rotation(p_vis, p_inv, |trial_inv| {
            let mut masses = [0.0_f64; MAX_JIGSAW_SLOTS];
            for (i, (&vi, &ii)) in p_vis.iter().zip(trial_inv).enumerate() {
                masses[i] = (vi + ii).m();
            }
            sum_squared_differences(&masses[..p_vis.len()])
        });
        return InvisibleSplitBranch::MinMassDiffMultiBody;
    }

    // Exact closed-form 2-body solution equating M(V0 + I0) = M(V1 + I1)
    // in the invisible rest frame while preserving I0 + I1 = I_parent and M(I_i) = m_inv[i].
    let pinv = get_p(minv_tot, m_inv[0], m_inv[1]);
    let e0 = (pinv * pinv + m_inv[0] * m_inv[0]).sqrt();
    let e1 = (pinv * pinv + m_inv[1] * m_inv[1]).sqrt();
    let (v0, v1) = (p_vis[0], p_vis[1]);
    let s_vec = v0.vect() + v1.vect();
    let s_mag = s_vec.mag();
    let diff_vec = v0.vect() - v1.vect();

    let dir = if pinv > 0.0 && s_mag > 1e-12 {
        let e1_hat = s_vec.scale(1.0 / s_mag);
        let c_val = (v0.m2() + m_inv[0] * m_inv[0] + 2.0 * v0.e * e0)
            - (v1.m2() + m_inv[1] * m_inv[1] + 2.0 * v1.e * e1);
        let cos_alpha = (c_val / (2.0 * pinv * s_mag)).clamp(-1.0, 1.0);
        let sin_alpha = clamp_nonneg(1.0 - cos_alpha * cos_alpha).sqrt();

        let e2_raw = diff_vec - e1_hat.scale(diff_vec.dot(e1_hat));
        let e2_hat = if e2_raw.mag() > 1e-12 {
            e2_raw.unit()
        } else {
            orthogonal_unit(e1_hat)
        };
        (e1_hat.scale(cos_alpha) + e2_hat.scale(sin_alpha)).unit()
    } else {
        diff_vec.unit()
    };
    set_back_to_back(p_inv, dir, pinv, m_inv);
    InvisibleSplitBranch::MinMassDiffTwoBody
}

/// `sum_{i<j} (m_i - m_j)^2`.
fn sum_squared_differences(masses: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (i, &mi) in masses.iter().enumerate() {
        for &mk in &masses[i + 1..] {
            let d = mi - mk;
            sum += d * d;
        }
    }
    sum
}

/// `(M^2 - m0^2)^2 + m0^2 Gamma^2`, the inverse of the Breit-Wigner probability
/// up to a constant.
fn breit_wigner_denominator(m2: f64, pole_mass: f64, width: f64) -> f64 {
    let dm2 = m2 - pole_mass * pole_mass;
    dm2 * dm2 + (pole_mass * width) * (pole_mass * width)
}

/// Shared SO(3) / SO(2) rigid rotation optimizer for `MinMassDiffInv` and
/// `MaxProbBreitWignerInv` in the invisible rest frame.
fn optimize_invisible_rotation<F: Fn(&[FourVector]) -> f64>(
    p_vis: &[FourVector],
    p_inv: &mut [FourVector],
    objective: F,
) {
    let n = p_inv.len();
    let mut z = p_inv
        .iter()
        .zip(p_vis)
        .map(|(pi, pv)| pi.vect().cross(pv.vect()))
        .find(|normal| normal.mag() > 1e-12)
        .map_or(Vec3::ZERO, Vec3::unit);
    if z.mag() <= 0.0 {
        // Vectors are collinear; choose a deterministic perpendicular axis.
        let along = p_vis
            .iter()
            .chain(p_inv.iter())
            .find(|v| v.p() > 1e-12)
            .map_or(Vec3::X_AXIS, |v| v.vect().unit());
        z = orthogonal_unit(along);
    }
    let leaves_plane = |v: &FourVector| z.dot(v.vect().unit()).abs() > 1e-8;
    let is_planar = n <= 2 || !p_vis.iter().chain(p_inv.iter()).any(leaves_plane);

    let base: Vec<FourVector> = p_inv.to_vec();
    if is_planar {
        let rotate_all = |phi: f64, out: &mut [FourVector]| {
            for (o, b) in out.iter_mut().zip(&base) {
                let r = rotate_around(b.vect(), phi, z);
                *o = FourVector::new(r.x, r.y, r.z, b.e);
            }
        };
        let best_phi = optimize_angle_1d(|phi| {
            let mut trial = [FourVector::ZERO; MAX_JIGSAW_SLOTS];
            rotate_all(phi, &mut trial[..n]);
            objective(&trial[..n])
        });
        rotate_all(best_phi, p_inv);
    } else {
        let mut x = Vec3::ZERO;
        for (pv, pi) in p_vis.iter().zip(&base) {
            x += pv.vect() - pi.vect();
        }
        x -= z.scale(x.dot(z));
        let x = if x.mag() <= 1e-12 {
            orthogonal_unit(z)
        } else {
            x.unit()
        };
        let y = z.cross(x).unit();
        let rotate_all = |[p0, p1, p2]: [f64; 3], out: &mut [FourVector]| {
            for (o, b) in out.iter_mut().zip(&base) {
                let r0 = rotate_around(b.vect(), p0, z);
                let r1 = rotate_around(r0, p1, y);
                let r2 = rotate_around(r1, p2, x);
                *o = FourVector::new(r2.x, r2.y, r2.z, b.e);
            }
        };
        let best = optimize_angles_3d(|p0, p1, p2| {
            let mut trial = [FourVector::ZERO; MAX_JIGSAW_SLOTS];
            rotate_all([p0, p1, p2], &mut trial[..n]);
            objective(&trial[..n])
        });
        rotate_all(best, p_inv);
    }
}

fn orthogonal_unit(u: Vec3) -> Vec3 {
    let trial = if u.x.abs() < 0.9 {
        Vec3::X_AXIS
    } else {
        Vec3::Y_AXIS
    };
    u.cross(trial).unit()
}

// ----------------------------------------------------------------------
// Combinatoric assignments, constraints and metrics
// ----------------------------------------------------------------------

/// Partition of each input object for assignment `code`: its base-`n_comb`
/// digits, least significant first.
fn partitions_of_code(mut code: usize, n_comb: usize) -> impl Iterator<Item = usize> {
    core::iter::repeat_with(move || {
        let part = code % n_comb;
        code /= n_comb;
        part
    })
}

fn decode_assignments(code: usize, n_comb: usize, n_input: usize) -> Vec<usize> {
    partitions_of_code(code, n_comb).take(n_input).collect()
}

/// Inverse of [`decode_assignments`]; meaningless once `n_comb^n_input`
/// overflows `usize`.
fn encode_assignments(assignments: &[usize], n_comb: usize) -> usize {
    let mut code = 0usize;
    let mut mult = 1usize;
    for &part in assignments {
        if let Some(next) = part
            .checked_mul(mult)
            .and_then(|term| code.checked_add(term))
        {
            code = next;
        }
        mult = mult.saturating_mul(n_comb);
    }
    code
}

/// Distributes `inputs` over the child states of `j`, in input order.
pub(crate) fn apply_assignments(
    j: &Jigsaw,
    inputs: &[StateId],
    parts: impl Iterator<Item = usize>,
    store: &mut StateStore,
) {
    for &sid in &j.child_states {
        store.get_mut(sid).elements.clear();
    }
    for (&elem, part) in inputs.iter().zip(parts) {
        store.get_mut(j.child_states[part]).elements.push(elem);
    }
}

impl Jigsaw {
    /// Size `n_comb^n_input` of the assignment space.
    fn n_assignments(&self, n_input: usize) -> Result<usize, RjrError> {
        let n_comb = self.n_children();
        u32::try_from(n_input)
            .ok()
            .and_then(|exp| n_comb.checked_pow(exp))
            .ok_or_else(|| {
                invalid_input(format!(
                    "jigsaw '{}' combinatoric space {n_comb}^{n_input} overflows usize",
                    self.name
                ))
            })
    }

    /// Whether `MinMassesComb` may use its `O(N^3)` hemisphere algorithm: the
    /// objects are the partitions themselves, without further constraints
    /// (`MinMassesCombJigsaw.cc:83-96`).
    fn is_hemisphere_split(&self) -> bool {
        matches!(self.kind, JigsawKind::MinMassesComb { .. })
            && frame_set_equal(&self.dep_frames[0], &self.child_frames[0])
            && frame_set_equal(&self.dep_frames[1], &self.child_frames[1])
            && self.min_for_child.iter().all(|&min| min <= 1)
            && self.excl_for_child.iter().all(|&exclusive| !exclusive)
            && self.charge_for_child.iter().all(Option::is_none)
            && self.charge_for_object.iter().all(Option::is_none)
            && self.required_tags_for_child.iter().all(|&tags| tags == 0)
            && self.forbidden_tags_for_child.iter().all(|&tags| tags == 0)
    }

    /// Multiplicity, charge and tag constraints of the child states.
    fn child_constraints_hold(&self, store: &StateStore) -> bool {
        for (i, &sid) in self.child_states.iter().enumerate() {
            let (count, min) = (store.get(sid).elements.len(), self.min_for_child[i]);
            if count < min || (self.excl_for_child[i] && count != min) {
                return false;
            }
            if self.charge_for_child[i].is_some_and(|q| store.charge(sid) != q) {
                return false;
            }
            let required = self.required_tags_for_child[i];
            let forbidden = self.forbidden_tags_for_child[i];
            if required != 0 || forbidden != 0 {
                let tags = store.tags_union(sid);
                if (tags & required) != required || (tags & forbidden) != 0 {
                    return false;
                }
            }
        }
        true
    }

    /// Charge constraints of the object slots.
    fn object_constraints_hold(&self, store: &StateStore) -> bool {
        self.charge_for_object
            .iter()
            .zip(&self.dep_states)
            .all(|(charge, slot)| charge.is_none_or(|q| store.sum_charges(slot) == q))
    }
}

/// Evaluates a combinatoric jigsaw's objective metric (`None` rejects the trial).
fn combinatoric_metric(j: &Jigsaw, store: &StateStore) -> Option<f64> {
    let (transverse, axis) = (j.is_transverse(), j.transverse_axis());
    // Four-vector of an object slot, projected state by state in transverse mode.
    let object = |slot: usize| {
        if !transverse {
            return store.sum_four_vectors(&j.dep_states[slot]);
        }
        let mut sum = FourVector::ZERO;
        for &sid in &j.dep_states[slot] {
            sum += store.four_vector(sid).transverse_projected(axis);
        }
        sum
    };
    let n_objects = j.n_dep_slots();

    match &j.kind {
        JigsawKind::CustomComb { rule, .. } => rule
            .0
            .evaluate(&CombinatoricRuleContext { j, store })
            .filter(|metric| metric.is_finite()),
        JigsawKind::MinMassesSqComb { .. } => {
            let mut sum = 0.0;
            for i in 0..n_objects {
                sum += object(i).m2();
            }
            Some(sum)
        }
        JigsawKind::MinMassesComb { .. } => {
            let (p1, p2) = (object(0), object(1));
            let p = get_p((p1 + p2).m(), p1.m(), p2.m());
            Some(if p <= 0.0 { -1.0 } else { 1.0 / p })
        }
        JigsawKind::MinMassChi2Comb {
            pole_masses,
            sigmas,
            ..
        } => {
            let mut chi2 = 0.0;
            for i in 0..n_objects {
                let d = (object(i).m() - pole_masses[i]) / sigmas[i];
                chi2 += d * d;
            }
            Some(chi2)
        }
        JigsawKind::MinMassDiffComb { .. } => {
            // Implements the intended pairwise squared mass difference sum_{i<j} (M_i - M_j)^2
            // (fixing upstream MinMassDiffCombJigsaw.cc's inverted transverse check and loop bug).
            let mut masses = [0.0_f64; MAX_JIGSAW_SLOTS];
            for (i, mass) in masses[..n_objects].iter_mut().enumerate() {
                *mass = object(i).m();
            }
            Some(sum_squared_differences(&masses[..n_objects]))
        }
        JigsawKind::MaxProbBreitWignerComb {
            pole_masses,
            widths,
            ..
        } => {
            // Minimizes sum_i ln((M_i^2 - m0_i^2)^2 + m0_i^2 * Gamma_i^2),
            // equivalently maximizing prod_i BW(M_i) without overflow/underflow.
            let mut neg_log_prob = 0.0;
            for i in 0..n_objects {
                let den = breit_wigner_denominator(object(i).m2(), pole_masses[i], widths[i]);
                if den <= 0.0 || !den.is_finite() {
                    return None;
                }
                neg_log_prob += math::log(den);
            }
            Some(neg_log_prob)
        }
        _ => unreachable!("invisible jigsaw '{}' has no metric", j.name),
    }
}

/// Two hemispheres of input indices, probes first, and `|p_0| + |p_1|`.
pub(crate) struct HemisphereSplit {
    pub members: [Vec<usize>; 2],
    pub metric: f64,
}

/// Splits `ps` (at least two, in their rest frame) into the two hemispheres of
/// largest summed momenta, by trying the plane through every pair of probes
/// (`MinMassesCombJigsaw.cc:106-195`, `SelfAssemblingRecoFrame.cc:200-271`).
/// Returns `None` if no split has a valid metric.
pub(crate) fn hemisphere_split(ps: &[FourVector]) -> Option<HemisphereSplit> {
    let mut metric = -1.0_f64;
    let mut probes = [0usize; 2];
    let mut probe_sides = [0usize; 2];
    let side_of = |p: FourVector, normal: Vec3| usize::from(p.vect().dot(normal) > 0.0);

    for ip0 in 0..(ps.len() - 1) {
        for ip1 in (ip0 + 1)..ps.len() {
            let normal = ps[ip0].vect().cross(ps[ip1].vect());
            let mut n_hem = [0usize; 2];
            let mut hem = [FourVector::ZERO; 2];
            for (i, &p) in ps.iter().enumerate() {
                if i == ip0 || i == ip1 {
                    continue;
                }
                let side = side_of(p, normal);
                n_hem[side] += 1;
                // Adding zero to the other side needs no branch and changes no bits.
                let parts = match side {
                    0 => [p, FourVector::ZERO],
                    _ => [FourVector::ZERO, p],
                };
                hem[0] += parts[0];
                hem[1] += parts[1];
            }
            for jp0 in 0..2 {
                for jp1 in 0..2 {
                    if jp0 == jp1 && n_hem[1 - jp0] == 0 {
                        continue;
                    }
                    let mut hem_probes = hem;
                    hem_probes[jp0] += ps[ip0];
                    hem_probes[jp1] += ps[ip1];
                    let trial = hem_probes[0].p() + hem_probes[1].p();
                    if trial > metric {
                        metric = trial;
                        probes = [ip0, ip1];
                        probe_sides = [jp0, jp1];
                    }
                }
            }
        }
    }
    if metric < 0.0 {
        return None;
    }

    let mut members = [Vec::with_capacity(ps.len()), Vec::with_capacity(ps.len())];
    for (probe, side) in probes.into_iter().zip(probe_sides) {
        members[side].push(probe);
    }
    let normal = ps[probes[0]].vect().cross(ps[probes[1]].vect());
    for (i, &p) in ps.iter().enumerate() {
        if !probes.contains(&i) {
            members[side_of(p, normal)].push(i);
        }
    }
    Some(HemisphereSplit { members, metric })
}
