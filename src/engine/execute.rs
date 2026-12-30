//! Per-event execution of invisible and combinatoric jigsaws
//! (`Jigsaw::AnalyzeEvent`), including nested trials, overrides and tracing.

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

/// Reusable scratch buffers for zero-allocation nested combinatoric execution.
#[derive(Debug, Clone, Default)]
pub(crate) struct JigsawExecScratch {
    input_states_stack: Vec<Vec<StateId>>,
    assignments_buf: Vec<usize>,
}

impl JigsawExecScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Optional collector passed during event solve to record jigsaw traces.
pub(crate) struct JigsawTraceSink {
    pub include_nested_trials: bool,
    pub combinatoric_traces: Vec<CombinatoricJigsawTrace>,
    pub invisible_traces: Vec<InvisibleJigsawTrace>,
}

impl JigsawTraceSink {
    pub fn new(include_nested_trials: bool) -> Self {
        Self {
            include_nested_trials,
            combinatoric_traces: Vec::new(),
            invisible_traces: Vec::new(),
        }
    }
}

/// Evaluates `InvisibleState::GetMinimumMass()` (`InvisibleState.cc:81-88`).
pub(crate) fn state_minimum_mass(
    sid: StateId,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &StateStore,
) -> f64 {
    let s = store.get(sid);
    if let Some(cj) = s.child_jigsaw {
        return jigsaw_minimum_mass(cj, frames, jigsaws, store);
    }
    if s.frames.len() == 1 {
        frames[s.frames[0].0].min_mass
    } else {
        0.0
    }
}

/// Evaluates `InvisibleJigsaw::GetMinimumMass()` and its overrides.
pub(crate) fn jigsaw_minimum_mass(
    jid: JigsawId,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &StateStore,
) -> f64 {
    let j = &jigsaws[jid.0];
    match &j.kind {
        JigsawKind::SetMassInv | JigsawKind::SetRapidityInv { .. } => {
            let mut m = 0.0;
            for &csid in &j.child_states {
                m += clamp_nonneg(state_minimum_mass(csid, frames, jigsaws, store));
            }
            m
        }
        JigsawKind::MinMassesSqInv { n_pairs } | JigsawKind::MinMassDiffInv { n_pairs } => {
            let n_pairs = *n_pairs;
            if n_pairs == 0 {
                return 0.0;
            }
            if n_pairs == 1 {
                return clamp_nonneg(state_minimum_mass(
                    j.child_states[0],
                    frames,
                    jigsaws,
                    store,
                ));
            }
            if n_pairs == 2 {
                let va = store.sum_four_vectors(&j.dep_states[2]);
                let vb = store.sum_four_vectors(&j.dep_states[3]);
                let ma = state_minimum_mass(j.child_states[0], frames, jigsaws, store);
                let mb = state_minimum_mass(j.child_states[1], frames, jigsaws, store);
                return minimum_mass_2body(va, vb, ma, mb);
            }
            let mut p_vis = Vec::with_capacity(n_pairs);
            let mut m_inv = Vec::with_capacity(n_pairs);
            for i in 0..n_pairs {
                p_vis.push(store.sum_four_vectors(&j.dep_states[i + n_pairs]));
                m_inv.push(state_minimum_mass(
                    j.child_states[i],
                    frames,
                    jigsaws,
                    store,
                ));
            }
            minimum_mass_nbody(&p_vis, &m_inv)
        }
        JigsawKind::MaxProbBreitWignerInv { pole_masses, .. } => {
            let n_pairs = pole_masses.len();
            if n_pairs == 2 {
                let va = store.sum_four_vectors(&j.dep_states[2]);
                let vb = store.sum_four_vectors(&j.dep_states[3]);
                let ma = state_minimum_mass(j.child_states[0], frames, jigsaws, store);
                let mb = state_minimum_mass(j.child_states[1], frames, jigsaws, store);
                return minimum_mass_2body(va, vb, ma, mb);
            }
            let mut p_vis = Vec::with_capacity(n_pairs);
            let mut m_inv = Vec::with_capacity(n_pairs);
            for i in 0..n_pairs {
                p_vis.push(store.sum_four_vectors(&j.dep_states[i + n_pairs]));
                m_inv.push(state_minimum_mass(
                    j.child_states[i],
                    frames,
                    jigsaws,
                    store,
                ));
            }
            minimum_mass_nbody(&p_vis, &m_inv)
        }
        JigsawKind::ContraBoostInv => cb_pair_minimum_mass(
            state_minimum_mass(j.child_states[0], frames, jigsaws, store),
            state_minimum_mass(j.child_states[1], frames, jigsaws, store),
            store.sum_four_vectors(&j.dep_states[0]),
            store.sum_four_vectors(&j.dep_states[1]),
        ),
        JigsawKind::CombinedCBInv { n_cb } => {
            let n_cb = *n_cb;
            if n_cb == 0 {
                return 0.0;
            }
            if n_cb == 1 {
                return cb_pair_minimum_mass(
                    state_minimum_mass(j.child_states[0], frames, jigsaws, store),
                    state_minimum_mass(j.child_states[1], frames, jigsaws, store),
                    store.sum_four_vectors(&j.dep_states[0]),
                    store.sum_four_vectors(&j.dep_states[1]),
                );
            }
            let mut m_min2 = 0.0;
            let mut minv2 = Vec::with_capacity(n_cb);
            for i in 0..n_cb {
                let m = cb_pair_minimum_mass(
                    state_minimum_mass(j.child_states[2 * i], frames, jigsaws, store),
                    state_minimum_mass(j.child_states[2 * i + 1], frames, jigsaws, store),
                    store.sum_four_vectors(&j.dep_states[2 * i]),
                    store.sum_four_vectors(&j.dep_states[2 * i + 1]),
                );
                let m2 = m * m;
                minv2.push(m2);
                m_min2 += m2;
            }

            let mut p_vis = Vec::with_capacity(n_cb);
            let mut m_vis2 = Vec::with_capacity(n_cb);
            for i in 0..n_cb {
                let pv = store.sum_four_vectors(&j.dep_states[2 * i])
                    + store.sum_four_vectors(&j.dep_states[2 * i + 1]);
                m_vis2.push(pv.m2());
                p_vis.push(pv);
            }

            for i in 0..(n_cb - 1) {
                for k in (i + 1)..n_cb {
                    let cross = clamp_nonneg((p_vis[i] + p_vis[k]).m2() - m_vis2[i] - m_vis2[k]);
                    if minv2[i] > m_vis2[i] || minv2[k] > m_vis2[k] {
                        let ri = if minv2[i] > 0.0 && m_vis2[i] <= 0.0 {
                            1.0
                        } else {
                            minv2[i] / m_vis2[i]
                        };
                        let rk = if minv2[k] > 0.0 && m_vis2[k] <= 0.0 {
                            1.0
                        } else {
                            minv2[k] / m_vis2[k]
                        };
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
        JigsawKind::CustomInv { rule, .. } => rule.0.minimum_mass(&InvisibleRuleContext {
            j,
            frames,
            jigsaws,
            store,
        }),
        JigsawKind::MinMassesSqComb { .. }
        | JigsawKind::MinMassesComb { .. }
        | JigsawKind::MinMassChi2Comb { .. }
        | JigsawKind::MinMassDiffComb { .. }
        | JigsawKind::MaxProbBreitWignerComb { .. }
        | JigsawKind::CustomComb { .. } => 0.0,
    }
}

/// Executes a single jigsaw (`Jigsaw::AnalyzeEvent`), recursively invoking
/// nested dependency jigsaws when needed and optionally recording traces.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_jigsaw(
    jid: JigsawId,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    max_trials: usize,
    scratch: &mut JigsawExecScratch,
    depth: usize,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let j = &jigsaws[jid.0];
    match &j.kind {
        JigsawKind::SetMassInv => exec_set_mass_inv(
            j,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::SetRapidityInv { axis } => {
            exec_set_rapidity_inv(j, *axis, store, trace, record_this, outer_trial_code)
        }
        JigsawKind::MinMassesSqInv { n_pairs } => exec_min_masses_sq_inv(
            j,
            *n_pairs,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::ContraBoostInv => exec_contra_boost_inv(
            j,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::CombinedCBInv { n_cb } => exec_combined_cb_inv(
            j,
            *n_cb,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::MinMassDiffInv { n_pairs } => exec_min_mass_diff_inv(
            j,
            *n_pairs,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::MaxProbBreitWignerInv {
            pole_masses,
            widths,
        } => exec_max_prob_bw_inv(
            j,
            pole_masses,
            widths,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::CustomInv { rule, .. } => exec_custom_inv(
            j,
            rule,
            frames,
            jigsaws,
            store,
            trace,
            record_this,
            outer_trial_code,
        ),
        JigsawKind::MinMassesComb { .. } => exec_combinatoric(
            j,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
            true,
            max_trials,
            scratch,
            depth,
            outer_trial_code,
        ),
        JigsawKind::MinMassesSqComb { .. }
        | JigsawKind::MinMassChi2Comb { .. }
        | JigsawKind::MinMassDiffComb { .. }
        | JigsawKind::MaxProbBreitWignerComb { .. }
        | JigsawKind::CustomComb { .. } => exec_combinatoric(
            j,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
            false,
            max_trials,
            scratch,
            depth,
            outer_trial_code,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_custom_inv(
    j: &Jigsaw,
    rule: &InvisibleRuleHandle,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let mut out = vec![FourVector::ZERO; j.child_states.len()];
    rule.0.solve(
        &InvisibleRuleContext {
            j,
            frames,
            jigsaws,
            store,
        },
        &mut out,
    )?;
    for (i, &p) in out.iter().enumerate() {
        if !p.is_finite() {
            return Err(RjrError::InvalidInput {
                message: format!(
                    "custom invisible rule '{}' produced non-finite four-vector for child {i}",
                    j.name
                ),
            });
        }
    }
    for (&sid, &p) in j.child_states.iter().zip(&out) {
        store.set_four_vector(sid, p);
    }
    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::Custom,
                parent_p,
                minimum_mass: None,
                child_outputs: j
                    .child_states
                    .iter()
                    .map(|&sid| store.four_vector(sid))
                    .collect(),
                outer_trial_code,
            });
        }
    }
    Ok(())
}

/// `SetMassInvJigsaw::AnalyzeEvent` (`SetMassInvJigsaw.cc:53-64`).
fn exec_set_mass_inv(
    j: &Jigsaw,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let inv_p = store.four_vector(parent_sid);
    let m = clamp_nonneg(state_minimum_mass(
        j.child_states[0],
        frames,
        jigsaws,
        store,
    ));
    let updated = set_mass_inv(inv_p.vect(), m);
    store.set_four_vector_clamped(j.child_states[0], updated);
    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::SetMass,
                parent_p: inv_p,
                minimum_mass: Some(m),
                child_outputs: vec![updated],
                outer_trial_code,
            });
        }
    }
    Ok(())
}

/// `SetRapidityInvJigsaw::AnalyzeEvent` (`SetRapidityInvJigsaw.cc:51-72`).
fn exec_set_rapidity_inv(
    j: &Jigsaw,
    axis: Vec3,
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let vis_p = store.sum_four_vectors(&j.dep_states[0]);
    let updated = set_rapidity_inv_axis(parent_p, vis_p, axis);
    store.set_four_vector_clamped(j.child_states[0], updated);
    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::SetRapidity,
                parent_p,
                minimum_mass: None,
                child_outputs: vec![updated],
                outer_trial_code,
            });
        }
    }
    Ok(())
}

/// `MinMassesSqInvJigsaw::AnalyzeEvent` (`MinMassesSqInvJigsaw.cc:96-306`).
#[allow(clippy::too_many_arguments)]
fn exec_min_masses_sq_inv(
    j: &Jigsaw,
    n_pairs: usize,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    if n_pairs <= 1 {
        return Err(RjrError::InvalidConfiguration {
            message: format!(
                "MinMassesSqInvJigsaw '{}' requires at least 2 pairs, got {n_pairs}",
                j.name
            ),
        });
    }
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;

    let parent_p = store.four_vector(parent_sid);

    // Fast path for n_pairs == 2 sharing the exact kernel with Layer 2.
    if n_pairs == 2 {
        let va = store.sum_four_vectors(&j.dep_states[0]);
        let vb = store.sum_four_vectors(&j.dep_states[1]);
        let ma = state_minimum_mass(j.child_states[0], frames, jigsaws, store);
        let mb = state_minimum_mass(j.child_states[1], frames, jigsaws, store);
        let res = split_invisible_2body(parent_p, va, vb, ma, mb);
        store.set_four_vector_clamped(j.child_states[0], res.inv_a);
        store.set_four_vector_clamped(j.child_states[1], res.inv_b);
        if record_this {
            if let Some(sink) = trace {
                let branch = match res.branch {
                    MinMassesSq2BodyBranch::DegenerateCmOrEmpty => {
                        InvisibleSplitBranch::MinMassesSqDegenerateCmOrEmpty
                    }
                    MinMassesSq2BodyBranch::DegenerateInvOrVis => {
                        InvisibleSplitBranch::MinMassesSqDegenerateInvOrVis
                    }
                    MinMassesSq2BodyBranch::TwoBody => InvisibleSplitBranch::MinMassesSqTwoBody,
                };
                sink.invisible_traces.push(InvisibleJigsawTrace {
                    jigsaw: j.id,
                    name: j.name.clone(),
                    branch,
                    parent_p,
                    minimum_mass: Some(parent_p.m()),
                    child_outputs: vec![res.inv_a, res.inv_b],
                    outer_trial_code,
                });
            }
        }
        return Ok(());
    }

    // General N >= 3 path with unified is_finite() / subluminal guards.
    let mut inv = parent_p;
    let minv_tot = inv.m();

    let mut vis = FourVector::ZERO;
    let mut p_vis = Vec::with_capacity(n_pairs);
    let mut n_nonzero = 0usize;
    for dep_slot in j.dep_states.iter().take(n_pairs) {
        let pv = store.sum_four_vectors(dep_slot);
        vis += pv;
        if pv.e > EMPTY_SIDE_ENERGY {
            n_nonzero += 1;
        }
        p_vis.push(pv);
    }

    let boost_cm = (vis + inv).boost_vector();
    if !is_valid_boost(boost_cm) || n_nonzero < n_pairs {
        assign_degenerate_branch_a(j, n_pairs, inv, frames, jigsaws, store);
        record_inv_trace(
            trace,
            record_this,
            j,
            InvisibleSplitBranch::MinMassesSqDegenerateCmOrEmpty,
            parent_p,
            Some(minv_tot),
            store,
            outer_trial_code,
        );
        return Ok(());
    }

    inv.boost_in_place(-boost_cm);
    vis.boost_in_place(-boost_cm);
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_cm);
    }

    let boost_inv = inv.boost_vector();
    let boost_vis = vis.boost_vector();
    if !is_valid_boost(boost_inv) || !is_valid_boost(boost_vis) {
        assign_degenerate_branch_b(j, n_pairs, inv, boost_cm, frames, jigsaws, store);
        record_inv_trace(
            trace,
            record_this,
            j,
            InvisibleSplitBranch::MinMassesSqDegenerateInvOrVis,
            parent_p,
            Some(minv_tot),
            store,
            outer_trial_code,
        );
        return Ok(());
    }

    let mut p_inv = Vec::with_capacity(n_pairs);
    let mut m_inv = Vec::with_capacity(n_pairs);
    for (i, &pv) in p_vis.iter().enumerate() {
        let mi = clamp_nonneg(state_minimum_mass(
            j.child_states[i],
            frames,
            jigsaws,
            store,
        ));
        m_inv.push(mi);
        let pi = pv.boost(-boost_vis);
        p_inv.push(FourVector::from_vect_m(pi.vect(), mi));
    }
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_inv);
    }

    apply_optimal_rotation(&p_vis, &mut p_inv);
    let k = get_p_scale(minv_tot, &p_inv, &m_inv);
    for (pi, &mi) in p_inv.iter_mut().zip(&m_inv) {
        *pi = FourVector::from_vect_m(pi.vect().scale(k), mi);
    }

    for (i, pi) in p_inv.iter_mut().enumerate() {
        pi.boost_in_place(boost_inv);
        pi.boost_in_place(boost_cm);
        store.set_four_vector(j.child_states[i], *pi);
    }

    record_inv_trace(
        trace,
        record_this,
        j,
        InvisibleSplitBranch::MinMassesSqMultiBody,
        parent_p,
        Some(minv_tot),
        store,
        outer_trial_code,
    );
    Ok(())
}

/// `MinMassDiffInvJigsaw::AnalyzeEvent`: minimizes pairwise parent mass differences
/// `sum_{i<j} (M(V_i + I_i) - M(V_j + I_j))^2` in the invisible rest frame.
#[allow(clippy::too_many_arguments)]
fn exec_min_mass_diff_inv(
    j: &Jigsaw,
    n_pairs: usize,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    if n_pairs <= 1 {
        return Err(RjrError::InvalidConfiguration {
            message: format!(
                "MinMassDiffInvJigsaw '{}' requires at least 2 pairs, got {n_pairs}",
                j.name
            ),
        });
    }
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let mut inv = parent_p;
    let minv_tot = inv.m();

    let mut vis = FourVector::ZERO;
    let mut p_vis = Vec::with_capacity(n_pairs);
    let mut n_nonzero = 0usize;
    for dep_slot in j.dep_states.iter().take(n_pairs) {
        let pv = store.sum_four_vectors(dep_slot);
        vis += pv;
        if pv.e > EMPTY_SIDE_ENERGY {
            n_nonzero += 1;
        }
        p_vis.push(pv);
    }

    let boost_cm = (vis + inv).boost_vector();
    if !is_valid_boost(boost_cm) || n_nonzero < n_pairs {
        assign_degenerate_branch_a(j, n_pairs, inv, frames, jigsaws, store);
        record_inv_trace(
            trace,
            record_this,
            j,
            InvisibleSplitBranch::MinMassDiffDegenerateCmOrEmpty,
            parent_p,
            Some(minv_tot),
            store,
            outer_trial_code,
        );
        return Ok(());
    }

    inv.boost_in_place(-boost_cm);
    vis.boost_in_place(-boost_cm);
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_cm);
    }

    let boost_inv = inv.boost_vector();
    let boost_vis = vis.boost_vector();
    if !is_valid_boost(boost_inv) || !is_valid_boost(boost_vis) {
        assign_degenerate_branch_b(j, n_pairs, inv, boost_cm, frames, jigsaws, store);
        record_inv_trace(
            trace,
            record_this,
            j,
            InvisibleSplitBranch::MinMassDiffDegenerateInvOrVis,
            parent_p,
            Some(minv_tot),
            store,
            outer_trial_code,
        );
        return Ok(());
    }

    let mut m_inv = Vec::with_capacity(n_pairs);
    let mut p_inv = Vec::with_capacity(n_pairs);
    for (i, &pv) in p_vis.iter().enumerate() {
        let mi = clamp_nonneg(state_minimum_mass(
            j.child_states[i],
            frames,
            jigsaws,
            store,
        ));
        m_inv.push(mi);
        let pi = pv.boost(-boost_vis);
        p_inv.push(FourVector::from_vect_m(pi.vect(), mi));
    }
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_inv);
    }

    let branch = if n_pairs == 2 {
        // Exact closed-form 2-body solution equating M(V0 + I0) = M(V1 + I1)
        // in the invisible rest frame while preserving I0 + I1 = I_parent and M(I_i) = m_inv[i].
        let pinv = get_p(minv_tot, m_inv[0], m_inv[1]);
        let e0 = (pinv * pinv + m_inv[0] * m_inv[0]).sqrt();
        let e1 = (pinv * pinv + m_inv[1] * m_inv[1]).sqrt();
        let v0 = p_vis[0];
        let v1 = p_vis[1];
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

        p_inv[0] = FourVector::from_vect_m(dir.scale(pinv), m_inv[0]);
        p_inv[1] = FourVector::from_vect_m(dir.scale(-pinv), m_inv[1]);
        InvisibleSplitBranch::MinMassDiffTwoBody
    } else {
        let k = get_p_scale(minv_tot, &p_inv, &m_inv);
        for (pi, &mi) in p_inv.iter_mut().zip(&m_inv) {
            *pi = FourVector::from_vect_m(pi.vect().scale(k), mi);
        }
        optimize_invisible_rotation(&p_vis, &mut p_inv, |rot_inv| {
            let mut masses = [0.0_f64; MAX_JIGSAW_SLOTS];
            for (i, (&vi, &ii)) in p_vis.iter().zip(rot_inv).enumerate() {
                masses[i] = (vi + ii).m();
            }
            let mut diff = 0.0;
            for i in 0..(n_pairs - 1) {
                for k_idx in (i + 1)..n_pairs {
                    let d = masses[i] - masses[k_idx];
                    diff += d * d;
                }
            }
            diff
        });
        InvisibleSplitBranch::MinMassDiffMultiBody
    };

    for (i, pi) in p_inv.iter_mut().enumerate() {
        pi.boost_in_place(boost_inv);
        pi.boost_in_place(boost_cm);
        store.set_four_vector(j.child_states[i], *pi);
    }

    record_inv_trace(
        trace,
        record_this,
        j,
        branch,
        parent_p,
        Some(minv_tot),
        store,
        outer_trial_code,
    );
    Ok(())
}

/// `MaxProbBreitWignerInvJigsaw::AnalyzeEvent`: splits an invisible state to
/// maximize `prod_i BW(M(V_i + I_i); pole_masses[i], widths[i])` via exact
/// 4-momentum-conserving rotation optimization in the invisible rest frame.
#[allow(clippy::too_many_arguments)]
fn exec_max_prob_bw_inv(
    j: &Jigsaw,
    pole_masses: &[f64],
    widths: &[f64],
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let n_pairs = pole_masses.len();
    if n_pairs <= 1 {
        return Err(RjrError::InvalidConfiguration {
            message: format!(
                "MaxProbBreitWignerInvJigsaw '{}' requires at least 2 pairs, got {n_pairs}",
                j.name
            ),
        });
    }
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let mut inv = parent_p;
    let minv_tot = inv.m();

    let mut vis = FourVector::ZERO;
    let mut p_vis = Vec::with_capacity(n_pairs);
    let mut n_nonzero = 0usize;
    for dep_slot in j.dep_states.iter().take(n_pairs) {
        let pv = store.sum_four_vectors(dep_slot);
        vis += pv;
        if pv.e > EMPTY_SIDE_ENERGY {
            n_nonzero += 1;
        }
        p_vis.push(pv);
    }

    let boost_cm = (vis + inv).boost_vector();
    if !is_valid_boost(boost_cm) || n_nonzero < n_pairs {
        assign_degenerate_branch_a(j, n_pairs, inv, frames, jigsaws, store);
        record_inv_trace(
            trace,
            record_this,
            j,
            InvisibleSplitBranch::MaxProbBreitWignerDegenerateCmOrEmpty,
            parent_p,
            Some(minv_tot),
            store,
            outer_trial_code,
        );
        return Ok(());
    }

    inv.boost_in_place(-boost_cm);
    vis.boost_in_place(-boost_cm);
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_cm);
    }

    let boost_inv = inv.boost_vector();
    let boost_vis = vis.boost_vector();
    if !is_valid_boost(boost_inv) || !is_valid_boost(boost_vis) {
        assign_degenerate_branch_b(j, n_pairs, inv, boost_cm, frames, jigsaws, store);
        record_inv_trace(
            trace,
            record_this,
            j,
            InvisibleSplitBranch::MaxProbBreitWignerDegenerateInvOrVis,
            parent_p,
            Some(minv_tot),
            store,
            outer_trial_code,
        );
        return Ok(());
    }

    let mut m_inv = Vec::with_capacity(n_pairs);
    let mut p_inv = Vec::with_capacity(n_pairs);
    for (i, &pv) in p_vis.iter().enumerate() {
        let mi = clamp_nonneg(state_minimum_mass(
            j.child_states[i],
            frames,
            jigsaws,
            store,
        ));
        m_inv.push(mi);
        let pi = pv.boost(-boost_vis);
        p_inv.push(FourVector::from_vect_m(pi.vect(), mi));
    }
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_inv);
    }

    let branch = if n_pairs == 2 {
        let vdiff = (p_vis[0].vect() - p_vis[1].vect()).unit();
        let pinv = get_p(minv_tot, m_inv[0], m_inv[1]);
        p_inv[0] = FourVector::from_vect_m(vdiff.scale(pinv), m_inv[0]);
        p_inv[1] = FourVector::from_vect_m(vdiff.scale(-pinv), m_inv[1]);
        InvisibleSplitBranch::MaxProbBreitWignerTwoBody
    } else {
        let k = get_p_scale(minv_tot, &p_inv, &m_inv);
        for (pi, &mi) in p_inv.iter_mut().zip(&m_inv) {
            *pi = FourVector::from_vect_m(pi.vect().scale(k), mi);
        }
        InvisibleSplitBranch::MaxProbBreitWignerMultiBody
    };

    optimize_invisible_rotation(&p_vis, &mut p_inv, |rot_inv| {
        let mut neg_log_bw = 0.0;
        for (i, (&vi, &ii)) in p_vis.iter().zip(rot_inv).enumerate() {
            let m2 = (vi + ii).m2();
            let m0 = pole_masses[i];
            let w = widths[i];
            let dm2 = m2 - m0 * m0;
            let den = dm2 * dm2 + (m0 * w) * (m0 * w);
            if den > 0.0 {
                neg_log_bw += math::log(den);
            } else {
                return f64::INFINITY;
            }
        }
        neg_log_bw
    });

    for (i, pi) in p_inv.iter_mut().enumerate() {
        pi.boost_in_place(boost_inv);
        pi.boost_in_place(boost_cm);
        store.set_four_vector(j.child_states[i], *pi);
    }

    record_inv_trace(
        trace,
        record_this,
        j,
        branch,
        parent_p,
        Some(minv_tot),
        store,
        outer_trial_code,
    );
    Ok(())
}

/// Shared SO(3) / SO(2) rigid rotation optimizer for `MinMassDiffInv` and
/// `MaxProbBreitWignerInv` in the invisible rest frame.
fn optimize_invisible_rotation<F: Fn(&[FourVector]) -> f64>(
    p_vis: &[FourVector],
    p_inv: &mut [FourVector],
    objective: F,
) {
    let n = p_inv.len();
    let mut z = Vec3::ZERO;
    for i in 0..n {
        let c = p_inv[i].vect().cross(p_vis[i].vect());
        if c.mag() > 1e-12 {
            z = c.unit();
            break;
        }
    }
    if z.mag() <= 0.0 {
        // Vectors are collinear; choose a deterministic perpendicular axis.
        let ref_v = p_vis
            .iter()
            .chain(p_inv.iter())
            .find(|v| v.p() > 1e-12)
            .map_or(Vec3::X_AXIS, |v| v.vect().unit());
        z = orthogonal_unit(ref_v);
    }

    let mut is_2d = true;
    if n > 2 {
        for i in 0..n {
            if z.dot(p_vis[i].vect().unit()).abs() > 1e-8
                || z.dot(p_inv[i].vect().unit()).abs() > 1e-8
            {
                is_2d = false;
                break;
            }
        }
    }

    let base: Vec<FourVector> = p_inv.to_vec();
    if is_2d {
        let best_phi = optimize_angle_1d(|phi| {
            let mut trial = [FourVector::ZERO; MAX_JIGSAW_SLOTS];
            for i in 0..n {
                let r = rotate_around(base[i].vect(), phi, z);
                trial[i] = FourVector::new(r.x, r.y, r.z, base[i].e);
            }
            objective(&trial[..n])
        });
        for i in 0..n {
            let r = rotate_around(base[i].vect(), best_phi, z);
            p_inv[i] = FourVector::new(r.x, r.y, r.z, base[i].e);
        }
    } else {
        let mut x = Vec3::ZERO;
        for i in 0..n {
            x += p_vis[i].vect() - p_inv[i].vect();
        }
        x -= z.scale(x.dot(z));
        if x.mag() <= 1e-12 {
            x = orthogonal_unit(z);
        } else {
            x = x.unit();
        }
        let y = z.cross(x).unit();

        let best = optimize_angles_3d(|p0, p1, p2| {
            let mut trial = [FourVector::ZERO; MAX_JIGSAW_SLOTS];
            for i in 0..n {
                let r0 = rotate_around(base[i].vect(), p0, z);
                let r1 = rotate_around(r0, p1, y);
                let r2 = rotate_around(r1, p2, x);
                trial[i] = FourVector::new(r2.x, r2.y, r2.z, base[i].e);
            }
            objective(&trial[..n])
        });
        for i in 0..n {
            let r0 = rotate_around(base[i].vect(), best[0], z);
            let r1 = rotate_around(r0, best[1], y);
            let r2 = rotate_around(r1, best[2], x);
            p_inv[i] = FourVector::new(r2.x, r2.y, r2.z, base[i].e);
        }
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

fn assign_degenerate_branch_a(
    j: &Jigsaw,
    n_pairs: usize,
    inv: FourVector,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
) {
    let m0 = clamp_nonneg(state_minimum_mass(
        j.child_states[0],
        frames,
        jigsaws,
        store,
    ));
    store.set_four_vector(j.child_states[0], FourVector::from_vect_m(inv.vect(), m0));
    for &csid in j.child_states.iter().take(n_pairs).skip(1) {
        let mi = clamp_nonneg(state_minimum_mass(csid, frames, jigsaws, store));
        store.set_four_vector(csid, FourVector::from_vect_m(Vec3::ZERO, mi));
    }
}

fn assign_degenerate_branch_b(
    j: &Jigsaw,
    n_pairs: usize,
    inv_cm: FourVector,
    boost_cm: Vec3,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
) {
    let m0 = clamp_nonneg(state_minimum_mass(
        j.child_states[0],
        frames,
        jigsaws,
        store,
    ));
    let p0 = FourVector::from_vect_m(inv_cm.vect(), m0).boost(boost_cm);
    store.set_four_vector(j.child_states[0], p0);
    for &csid in j.child_states.iter().take(n_pairs).skip(1) {
        let mi = clamp_nonneg(state_minimum_mass(csid, frames, jigsaws, store));
        store.set_four_vector(csid, FourVector::from_vect_m(Vec3::ZERO, mi));
    }
}

#[allow(clippy::too_many_arguments)]
fn record_inv_trace(
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    j: &Jigsaw,
    branch: InvisibleSplitBranch,
    parent_p: FourVector,
    minimum_mass: Option<f64>,
    store: &StateStore,
    outer_trial_code: Option<usize>,
) {
    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch,
                parent_p,
                minimum_mass,
                child_outputs: j
                    .child_states
                    .iter()
                    .map(|&s| store.four_vector(s))
                    .collect(),
                outer_trial_code,
            });
        }
    }
}

/// `ContraBoostInvJigsaw::AnalyzeEvent` (`ContraBoostInvJigsaw.cc:85-154`).
#[allow(clippy::too_many_arguments)]
fn exec_contra_boost_inv(
    j: &Jigsaw,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let mut pvis1 = store.sum_four_vectors(&j.dep_states[0]);
    let mut pvis2 = store.sum_four_vectors(&j.dep_states[1]);
    let mut inv = parent_p;

    let boost = (pvis1 + pvis2 + inv).boost_vector();
    let valid_boost = is_valid_boost(boost);
    if valid_boost {
        pvis1.boost_in_place(-boost);
        pvis2.boost_in_place(-boost);
        inv.boost_in_place(-boost);
    }

    let e1 = pvis1.e;
    let e2 = pvis2.e;
    let m1 = clamp_nonneg(pvis1.m());
    let m2 = clamp_nonneg(pvis2.m());
    let p1 = pvis1.vect();
    let p2 = pvis2.vect();

    let minv1 = state_minimum_mass(j.child_states[0], frames, jigsaws, store);
    let minv2 = state_minimum_mass(j.child_states[1], frames, jigsaws, store);
    let minv = clamp_nonneg(minv1.max(minv2));
    let mvis = m1.min(m2);

    let mut c1 = 1.0;
    let mut c2 = 1.0;
    if minv < mvis {
        let mc2 = 2.0 * (e1 * e2 + p1.dot(p2));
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
            c1 = 0.5 * (1.0 + k_val * k1);
            c2 = 0.5 * (1.0 + k_val * k2);
        }
    }

    let sum_e = e1 + e2;
    let sum_ce = c1 * e1 + c2 * e2;
    let n_scale = if sum_ce > 0.0 {
        (clamp_nonneg(sum_e * sum_e - (pvis1 + pvis2).m2() + inv.m2()).sqrt() + sum_e)
            / sum_ce
            / 2.0
    } else {
        0.0
    };

    c1 *= n_scale;
    c2 *= n_scale;

    let e_inv1 = (c1 - 1.0) * e1 + c2 * e2;
    let e_inv2 = c1 * e1 + (c2 - 1.0) * e2;
    let p_inv1 = p1.scale(c1 - 1.0) - p2.scale(c2);
    let p_inv2 = p2.scale(c2 - 1.0) - p1.scale(c1);

    let mut inv1 = FourVector::new(p_inv1.x, p_inv1.y, p_inv1.z, e_inv1);
    let mut inv2 = FourVector::new(p_inv2.x, p_inv2.y, p_inv2.z, e_inv2);

    if minv1 >= 0.0 && inv1.m() < minv1 {
        inv1 = FourVector::from_vect_m(p_inv1, minv1);
    }
    if minv2 >= 0.0 && inv2.m() < minv2 {
        inv2 = FourVector::from_vect_m(p_inv2, minv2);
    }

    if valid_boost {
        inv1.boost_in_place(boost);
        inv2.boost_in_place(boost);
    }

    store.set_four_vector(j.child_states[0], inv1);
    store.set_four_vector(j.child_states[1], inv2);

    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::ContraBoost,
                parent_p,
                minimum_mass: Some(jigsaw_minimum_mass(j.id, frames, jigsaws, store)),
                child_outputs: vec![
                    store.four_vector(j.child_states[0]),
                    store.four_vector(j.child_states[1]),
                ],
                outer_trial_code,
            });
        }
    }
    Ok(())
}

/// `CombinedCBInvJigsaw::AnalyzeEvent` (`CombinedCBInvJigsaw.cc:130-242`).
#[allow(clippy::too_many_arguments)]
fn exec_combined_cb_inv(
    j: &Jigsaw,
    n_cb: usize,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    if n_cb < 1 {
        return Err(RjrError::InvalidConfiguration {
            message: format!("CombinedCBInvJigsaw '{}' requires n_cb >= 1", j.name),
        });
    }
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let inv = parent_p;
    let mut vis = FourVector::ZERO;

    let mut pvis0 = Vec::with_capacity(n_cb);
    let mut pvis1 = Vec::with_capacity(n_cb);
    for i in 0..n_cb {
        let v0 = store.sum_four_vectors(&j.dep_states[2 * i]);
        let v1 = store.sum_four_vectors(&j.dep_states[2 * i + 1]);
        vis += v0 + v1;
        pvis0.push(v0);
        pvis1.push(v1);
    }

    let boost = (vis + inv).boost_vector();
    let valid_boost = is_valid_boost(boost);
    if valid_boost {
        for i in 0..n_cb {
            pvis0[i].boost_in_place(-boost);
            pvis1[i].boost_in_place(-boost);
        }
    }

    let mut c0 = vec![1.0_f64; n_cb];
    let mut c1 = vec![1.0_f64; n_cb];
    let mut e0 = Vec::with_capacity(n_cb);
    let mut e1 = Vec::with_capacity(n_cb);
    let mut minv0 = Vec::with_capacity(n_cb);
    let mut minv1 = Vec::with_capacity(n_cb);

    for i in 0..n_cb {
        let ei0 = pvis0[i].e;
        let ei1 = pvis1[i].e;
        let m1 = clamp_nonneg(pvis0[i].m());
        let m2 = clamp_nonneg(pvis1[i].m());
        let mi0 = state_minimum_mass(j.child_states[2 * i], frames, jigsaws, store);
        let mi1 = state_minimum_mass(j.child_states[2 * i + 1], frames, jigsaws, store);
        let cb_min = cb_pair_minimum_mass(
            mi0,
            mi1,
            store.sum_four_vectors(&j.dep_states[2 * i]),
            store.sum_four_vectors(&j.dep_states[2 * i + 1]),
        );
        let cb_min2 = cb_min * cb_min;

        e0.push(ei0);
        e1.push(ei1);
        minv0.push(mi0);
        minv1.push(mi1);

        let minvmax = clamp_nonneg(mi0.max(mi1));
        let mvismin = m1.min(m2);
        if minvmax < mvismin {
            let mc2 = 2.0 * (ei0 * ei1 + pvis0[i].vect().dot(pvis1[i].vect()));
            let k1 = (m1 + m2) * (m1 - m2) * (1.0 - minvmax / mvismin) + mc2 - 2.0 * m1 * m2
                + (m1 + m2) * (m1 - m2).abs() * minvmax / mvismin;
            let k2 = -(m1 + m2) * (m1 - m2) * (1.0 - minvmax / mvismin) + mc2 - 2.0 * m1 * m2
                + (m1 + m2) * (m1 - m2).abs() * minvmax / mvismin;
            let denom = k1 * k1 * m1 * m1 + k2 * k2 * m2 * m2 + k1 * k2 * mc2;
            if denom > 0.0 {
                let xbar = clamp_nonneg(
                    (k1 + k2) * (k1 + k2) * (mc2 * mc2 - 4.0 * m1 * m1 * m2 * m2)
                        + 16.0 * minvmax * minvmax * denom,
                )
                .sqrt();
                let k_val = ((k1 * m1 * m1 - k2 * m2 * m2).abs() - 0.5 * (k2 - k1).abs() * mc2
                    + 0.5 * xbar)
                    / denom;
                c0[i] = 0.5 * (1.0 + k_val * k1);
                c1[i] = 0.5 * (1.0 + k_val * k2);
            }
        }

        let sum_e = ei0 + ei1;
        let sum_ce = c0[i] * ei0 + c1[i] * ei1;
        let n_i = if sum_ce > 0.0 {
            (clamp_nonneg(sum_e * sum_e + cb_min2 - (pvis0[i] + pvis1[i]).m2()).sqrt() + sum_e)
                / sum_ce
                / 2.0
        } else {
            0.0
        };
        c0[i] *= n_i;
        c1[i] *= n_i;
    }

    let mut sum_e = 0.0;
    let mut sum_ce = 0.0;
    for i in 0..n_cb {
        sum_e += e0[i] + e1[i];
        sum_ce += c0[i] * e0[i] + c1[i] * e1[i];
    }

    let n_tot = if sum_ce > 0.0 {
        (clamp_nonneg(sum_e * sum_e + inv.m2() - vis.m2()).sqrt() + sum_e) / sum_ce / 2.0
    } else {
        0.0
    };

    for i in 0..n_cb {
        c0[i] *= n_tot;
        c1[i] *= n_tot;

        let e_inv1 = (c0[i] - 1.0) * e0[i] + c1[i] * e1[i];
        let e_inv2 = (c1[i] - 1.0) * e1[i] + c0[i] * e0[i];
        let p_inv1 = pvis0[i].vect().scale(c0[i] - 1.0) - pvis1[i].vect().scale(c1[i]);
        let p_inv2 = pvis1[i].vect().scale(c1[i] - 1.0) - pvis0[i].vect().scale(c0[i]);

        let mut inv1 = FourVector::new(p_inv1.x, p_inv1.y, p_inv1.z, e_inv1);
        let mut inv2 = FourVector::new(p_inv2.x, p_inv2.y, p_inv2.z, e_inv2);

        if minv0[i] >= 0.0 && inv1.m() < minv0[i] {
            inv1 = FourVector::from_vect_m(p_inv1, minv0[i]);
        }
        if minv1[i] >= 0.0 && inv2.m() < minv1[i] {
            inv2 = FourVector::from_vect_m(p_inv2, minv1[i]);
        }

        if valid_boost {
            inv1.boost_in_place(boost);
            inv2.boost_in_place(boost);
        }

        store.set_four_vector(j.child_states[2 * i], inv1);
        store.set_four_vector(j.child_states[2 * i + 1], inv2);
    }

    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::CombinedContraBoost,
                parent_p,
                minimum_mass: Some(jigsaw_minimum_mass(j.id, frames, jigsaws, store)),
                child_outputs: j
                    .child_states
                    .iter()
                    .map(|&s| store.four_vector(s))
                    .collect(),
                outer_trial_code,
            });
        }
    }
    Ok(())
}

/// Helper computing the 3D or transverse-projected four-vector for object slot `slot`.
#[inline]
fn slot_four_vector(
    j: &Jigsaw,
    slot: usize,
    transverse: bool,
    transverse_axis: Vec3,
    store: &StateStore,
) -> FourVector {
    if !transverse {
        store.sum_four_vectors(&j.dep_states[slot])
    } else {
        let mut cm = FourVector::ZERO;
        for &sid in &j.dep_states[slot] {
            cm += store.four_vector(sid).transverse_projected(transverse_axis);
        }
        cm
    }
}

/// Evaluates a combinatoric jigsaw's objective metric (`None` rejects the trial).
fn evaluate_combinatoric_metric(j: &Jigsaw, store: &StateStore) -> Option<f64> {
    match &j.kind {
        JigsawKind::CustomComb { rule, .. } => {
            let val = rule.0.evaluate(&CombinatoricRuleContext { j, store })?;
            if val.is_finite() {
                Some(val)
            } else {
                None
            }
        }
        JigsawKind::MinMassesSqComb {
            n_mass,
            transverse,
            transverse_axis,
            ..
        } => {
            let mut sum = 0.0;
            for i in 0..*n_mass {
                sum += slot_four_vector(j, i, *transverse, *transverse_axis, store).m2();
            }
            Some(sum)
        }
        JigsawKind::MinMassesComb {
            transverse,
            transverse_axis,
        } => {
            let p1 = slot_four_vector(j, 0, *transverse, *transverse_axis, store);
            let p2 = slot_four_vector(j, 1, *transverse, *transverse_axis, store);
            let p = get_p((p1 + p2).m(), p1.m(), p2.m());
            if p <= 0.0 {
                Some(-1.0)
            } else {
                Some(1.0 / p)
            }
        }
        JigsawKind::MinMassChi2Comb {
            n_mass,
            pole_masses,
            sigmas,
            transverse,
            transverse_axis,
            ..
        } => {
            let mut chi2 = 0.0;
            for i in 0..*n_mass {
                let m = slot_four_vector(j, i, *transverse, *transverse_axis, store).m();
                let d = (m - pole_masses[i]) / sigmas[i];
                chi2 += d * d;
            }
            Some(chi2)
        }
        JigsawKind::MinMassDiffComb {
            n_mass,
            transverse,
            transverse_axis,
            ..
        } => {
            // Implements the intended pairwise squared mass difference sum_{i<j} (M_i - M_j)^2
            // (fixing upstream MinMassDiffCombJigsaw.cc's inverted transverse check and loop bug).
            let mut masses = [0.0_f64; MAX_JIGSAW_SLOTS];
            for (i, slot_m) in masses.iter_mut().enumerate().take(*n_mass) {
                *slot_m = slot_four_vector(j, i, *transverse, *transverse_axis, store).m();
            }
            let mut diff = 0.0;
            for i in 0..n_mass.saturating_sub(1) {
                for k in (i + 1)..*n_mass {
                    let d = masses[i] - masses[k];
                    diff += d * d;
                }
            }
            Some(diff)
        }
        JigsawKind::MaxProbBreitWignerComb {
            n_mass,
            pole_masses,
            widths,
            transverse,
            transverse_axis,
            ..
        } => {
            // Minimizes sum_i ln((M_i^2 - m0_i^2)^2 + m0_i^2 * Gamma_i^2),
            // equivalently maximizing prod_i BW(M_i) without overflow/underflow.
            let mut neg_log_prob = 0.0;
            for i in 0..*n_mass {
                let m2 = slot_four_vector(j, i, *transverse, *transverse_axis, store).m2();
                let m0 = pole_masses[i];
                let w = widths[i];
                let dm2 = m2 - m0 * m0;
                let den = dm2 * dm2 + (m0 * w) * (m0 * w);
                if den <= 0.0 || !den.is_finite() {
                    return None;
                }
                neg_log_prob += math::log(den);
            }
            Some(neg_log_prob)
        }
        _ => Some(0.0),
    }
}

/// Executes a combinatoric jigsaw, reusing per-depth scratch buffers so nested
/// combinatoric loops perform zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn exec_combinatoric(
    j: &Jigsaw,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    allow_n3: bool,
    max_trials: usize,
    scratch: &mut JigsawExecScratch,
    depth: usize,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;

    if depth >= scratch.input_states_stack.len() {
        scratch.input_states_stack.resize_with(depth + 1, Vec::new);
    }
    let mut input_states = core::mem::take(&mut scratch.input_states_stack[depth]);
    input_states.clear();
    input_states.extend_from_slice(&store.get(parent_sid).elements);

    let res = exec_combinatoric_with_inputs(
        j,
        &input_states,
        frames,
        jigsaws,
        store,
        overrides,
        trace,
        record_this,
        allow_n3,
        max_trials,
        scratch,
        depth,
        outer_trial_code,
    );

    scratch.input_states_stack[depth] = input_states;
    res
}

#[allow(clippy::too_many_arguments)]
fn exec_combinatoric_with_inputs(
    j: &Jigsaw,
    input_states: &[StateId],
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    mut trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    allow_n3: bool,
    max_trials: usize,
    scratch: &mut JigsawExecScratch,
    depth: usize,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let n_input = input_states.len();
    let n_comb = j.n_children();

    if n_input < j.min_input_total {
        return Err(RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' requires at least {} input objects, got {n_input}",
                j.name, j.min_input_total
            ),
        });
    }
    if j.excl_input_total && n_input != j.min_input_total {
        return Err(RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' requires exactly {} input objects, got {n_input}",
                j.name, j.min_input_total
            ),
        });
    }

    let override_code = overrides
        .iter()
        .find(|ov| ov.jigsaw == j.id)
        .map(|ov| ov.code);

    // 1. Check custom CombinatoricRule::solve override when no explicit JigsawOverride is set.
    if override_code.is_none() {
        if let JigsawKind::CustomComb { ref rule, .. } = j.kind {
            let mut solve_ctx = CombinatoricSolveContext {
                j,
                input_states,
                frames,
                jigsaws,
                store,
                overrides,
                max_trials,
                scratch,
                depth,
                last_nested_error: None,
            };
            if let Some(winner_assignments) = rule.0.solve(&mut solve_ctx)? {
                let n_in = input_states.len();
                if winner_assignments.len() != n_in {
                    return Err(RjrError::InvalidInput {
                        message: format!(
                            "custom combinatoric solver '{}' returned {} assignments for {} inputs",
                            j.name,
                            winner_assignments.len(),
                            n_in
                        ),
                    });
                }
                for (idx, &part) in winner_assignments.iter().enumerate() {
                    if part >= n_comb {
                        return Err(RjrError::InvalidInput {
                            message: format!(
                                "custom combinatoric solver '{}' returned invalid partition {part} at index {idx} (n_partitions={n_comb})",
                                j.name
                            ),
                        });
                    }
                }
                apply_assignments(j, input_states, &winner_assignments, store);
                if !validate_child_constraints(j, store) {
                    return Err(RjrError::InvalidInput {
                        message: format!(
                            "custom combinatoric solver '{}' returned an assignment violating child constraints",
                            j.name
                        ),
                    });
                }
                let winner_code = encode_assignments(&winner_assignments, n_comb);
                for &nested in &j.execute_jigsaws {
                    execute_jigsaw(
                        nested,
                        frames,
                        jigsaws,
                        store,
                        overrides,
                        if record_this {
                            trace.as_deref_mut()
                        } else {
                            None
                        },
                        record_this,
                        max_trials,
                        scratch,
                        depth + 1,
                        Some(winner_code),
                    )?;
                }
                if !validate_object_constraints(j, store) {
                    return Err(RjrError::InvalidInput {
                        message: format!(
                            "custom combinatoric solver '{}' returned an assignment violating object constraints",
                            j.name
                        ),
                    });
                }
                let winner_metric = evaluate_combinatoric_metric(j, store).unwrap_or(0.0);
                if record_this {
                    if let Some(sink) = trace {
                        let input_element_indices = collect_input_indices(input_states, store);
                        sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                            jigsaw: j.id,
                            name: j.name.clone(),
                            input_element_indices,
                            n_partitions: n_comb,
                            candidates: vec![CombinatoricCandidateTrace {
                                code: winner_code,
                                assignments: winner_assignments.clone(),
                                metric: winner_metric,
                                is_winner: true,
                                delta_from_winner: 0.0,
                            }],
                            winner_code,
                            winner_assignments,
                            winner_metric,
                            overridden: false,
                            used_n3_hemisphere: false,
                            outer_trial_code,
                        });
                    }
                }
                return Ok(());
            }
        }
    }

    // 2. Check O(N^3) hemisphere eligibility for MinMassesCombJigsaw (MinMassesCombJigsaw.cc:83-96).
    let do_n3 = allow_n3
        && override_code.is_none()
        && n_input >= 2
        && frame_set_equal(&j.dep_frames[0], &j.child_frames[0])
        && frame_set_equal(&j.dep_frames[1], &j.child_frames[1])
        && j.min_for_child[0] <= 1
        && j.min_for_child[1] <= 1
        && !j.excl_for_child[0]
        && !j.excl_for_child[1]
        && j.charge_for_child.iter().all(Option::is_none)
        && j.charge_for_object.iter().all(Option::is_none)
        && j.required_tags_for_child.iter().all(|&t| t == 0)
        && j.forbidden_tags_for_child.iter().all(|&t| t == 0);

    if do_n3 {
        return exec_min_masses_comb_n3(
            j,
            input_states,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
            max_trials,
            scratch,
            depth,
            outer_trial_code,
        );
    }

    // 3. Handle explicit override.
    if let Some(code) = override_code {
        let n_total_comb =
            checked_pow_usize(n_comb, n_input).ok_or_else(|| RjrError::InvalidInput {
                message: format!(
                    "jigsaw '{}' combinatoric space {}^{} overflows usize",
                    j.name, n_comb, n_input
                ),
            })?;
        if code >= n_total_comb {
            return Err(RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' exceeds max {}",
                    j.name,
                    n_total_comb.saturating_sub(1)
                ),
            });
        }
        apply_code_into(j, input_states, code, store, &mut scratch.assignments_buf);
        let assignments = scratch.assignments_buf.clone();
        if !validate_child_constraints(j, store) {
            return Err(RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' violates multiplicity/charge/tag constraints",
                    j.name
                ),
            });
        }
        for &nested in &j.execute_jigsaws {
            execute_jigsaw(
                nested,
                frames,
                jigsaws,
                store,
                overrides,
                if record_this {
                    trace.as_deref_mut()
                } else {
                    None
                },
                record_this,
                max_trials,
                scratch,
                depth + 1,
                Some(code),
            )?;
        }
        if !validate_object_constraints(j, store) {
            return Err(RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' violates object charge constraints",
                    j.name
                ),
            });
        }
        let metric =
            evaluate_combinatoric_metric(j, store).ok_or_else(|| RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' was rejected by its metric",
                    j.name
                ),
            })?;
        if record_this {
            if let Some(sink) = trace {
                let input_element_indices = collect_input_indices(input_states, store);
                sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                    jigsaw: j.id,
                    name: j.name.clone(),
                    input_element_indices,
                    n_partitions: n_comb,
                    candidates: vec![CombinatoricCandidateTrace {
                        code,
                        assignments: assignments.clone(),
                        metric,
                        is_winner: true,
                        delta_from_winner: 0.0,
                    }],
                    winner_code: code,
                    winner_assignments: assignments,
                    winner_metric: metric,
                    overridden: true,
                    used_n3_hemisphere: false,
                    outer_trial_code,
                });
            }
        }
        return Ok(());
    }

    // 4. Beam-search mode when configured.
    if let CombinatoricSearchMode::Beam { width } = j.search_mode {
        return exec_combinatoric_beam(
            j,
            input_states,
            width,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
            max_trials,
            scratch,
            depth,
            outer_trial_code,
        );
    }

    // 5. Standard exhaustive base-k LSB-first enumeration with strict `<` tie-breaking.
    let n_total_comb =
        checked_pow_usize(n_comb, n_input).ok_or_else(|| RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' combinatoric space {}^{} overflows usize",
                j.name, n_comb, n_input
            ),
        })?;
    if n_total_comb > max_trials {
        return Err(RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' combinatoric space {}^{} = {n_total_comb} exceeds limit {max_trials}",
                j.name, n_comb, n_input
            ),
        });
    }

    let mut best_code: Option<usize> = None;
    let mut best_metric = 0.0_f64;
    let mut last_nested_error: Option<RjrError> = None;
    let record_candidates = record_this && trace.is_some();
    let record_nested_trials =
        record_this && trace.as_deref().is_some_and(|s| s.include_nested_trials);
    let mut recorded_candidates: Vec<(usize, Vec<usize>, f64)> = Vec::new();

    for c in 0..n_total_comb {
        apply_code_fast(j, input_states, c, store);
        if !validate_child_constraints(j, store) {
            continue;
        }
        let mut nested_ok = true;
        for &nested in &j.execute_jigsaws {
            match execute_jigsaw(
                nested,
                frames,
                jigsaws,
                store,
                overrides,
                if record_nested_trials {
                    trace.as_deref_mut()
                } else {
                    None
                },
                record_nested_trials,
                max_trials,
                scratch,
                depth + 1,
                Some(c),
            ) {
                Ok(()) => {}
                // Nested jigsaw cannot resolve this trial -> trial is not viable.
                Err(e @ (RjrError::InvalidInput { .. } | RjrError::InvalidOverride { .. })) => {
                    last_nested_error = Some(e);
                    nested_ok = false;
                    break;
                }
                // Configuration / unknown-id errors are structural -> propagate immediately!
                Err(e) => return Err(e),
            }
        }
        if !nested_ok {
            continue;
        }
        if !validate_object_constraints(j, store) {
            continue;
        }

        let Some(metric) = evaluate_combinatoric_metric(j, store) else {
            continue;
        };
        if record_candidates {
            decode_code_into(c, n_comb, n_input, &mut scratch.assignments_buf);
            recorded_candidates.push((c, scratch.assignments_buf.clone(), metric));
        }

        // Exact C++ CombinatoricJigsaw.cc:450-458 strict `<` tie-breaking.
        if best_code.is_none() || metric < best_metric {
            best_metric = metric;
            best_code = Some(c);
        }
    }

    let winner_code = match best_code {
        Some(c) => c,
        None => {
            return Err(last_nested_error.unwrap_or_else(|| RjrError::InvalidInput {
                message: format!(
                    "jigsaw '{}' found no combinatoric assignment satisfying constraints",
                    j.name
                ),
            }));
        }
    };

    // Re-apply winning assignment and execute nested dependency jigsaws.
    apply_code_fast(j, input_states, winner_code, store);
    let record_winning_nested = record_this && !record_nested_trials;
    for &nested in &j.execute_jigsaws {
        execute_jigsaw(
            nested,
            frames,
            jigsaws,
            store,
            overrides,
            if record_winning_nested {
                trace.as_deref_mut()
            } else {
                None
            },
            record_winning_nested,
            max_trials,
            scratch,
            depth + 1,
            Some(winner_code),
        )?;
    }

    if record_this {
        if let Some(sink) = trace {
            decode_code_into(winner_code, n_comb, n_input, &mut scratch.assignments_buf);
            let winner_assignments = scratch.assignments_buf.clone();
            let input_element_indices = collect_input_indices(input_states, store);
            let candidates = recorded_candidates
                .into_iter()
                .map(|(code, assignments, metric)| CombinatoricCandidateTrace {
                    code,
                    assignments,
                    metric,
                    is_winner: code == winner_code,
                    delta_from_winner: metric - best_metric,
                })
                .collect();
            sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                input_element_indices,
                n_partitions: n_comb,
                candidates,
                winner_code,
                winner_assignments,
                winner_metric: best_metric,
                overridden: false,
                used_n3_hemisphere: false,
                outer_trial_code,
            });
        }
    }

    Ok(())
}

/// Beam-search + greedy single-object refinement combinatoric solver for high-multiplicity events.
#[allow(clippy::too_many_arguments)]
fn exec_combinatoric_beam(
    j: &Jigsaw,
    input_states: &[StateId],
    width: usize,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    mut trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    max_trials: usize,
    scratch: &mut JigsawExecScratch,
    depth: usize,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let n_input = input_states.len();
    let n_comb = j.n_children();
    let beam_width = width.max(1);

    // Order input objects by descending energy (deterministic tie-break by index).
    let mut order: Vec<usize> = (0..n_input).collect();
    order.sort_by(|&a, &b| {
        let ea = store.four_vector(input_states[a]).e;
        let eb = store.four_vector(input_states[b]).e;
        eb.partial_cmp(&ea)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    // Each beam state: (partial assignment vector in `order`, per-partition counts).
    let mut beam: Vec<(Vec<usize>, Vec<usize>)> =
        vec![(Vec::with_capacity(n_input), vec![0; n_comb])];

    for (step, &obj_idx) in order.iter().enumerate() {
        let remaining_after = n_input - 1 - step;
        let obj_sid = input_states[obj_idx];
        let obj_tags = store.get(obj_sid).tags;

        let mut next_candidates: Vec<(f64, Vec<usize>, Vec<usize>)> =
            Vec::with_capacity(beam.len() * n_comb);

        for (partial, counts) in &beam {
            for part in 0..n_comb {
                // Prune exclusive upper bound.
                if j.excl_for_child[part] && counts[part] + 1 > j.min_for_child[part] {
                    continue;
                }
                // Prune forbidden tag bitmask immediately.
                if (obj_tags & j.forbidden_tags_for_child[part]) != 0 {
                    continue;
                }
                // Prune if remaining objects cannot satisfy all minimum counts.
                let mut needed = 0usize;
                for (p, (&cnt, &min_c)) in
                    counts.iter().zip(&j.min_for_child).enumerate().take(n_comb)
                {
                    let c = cnt + usize::from(p == part);
                    if c < min_c {
                        needed += min_c - c;
                    }
                }
                if needed > remaining_after {
                    continue;
                }

                let mut next_partial = partial.clone();
                next_partial.push(part);
                let mut next_counts = counts.clone();
                next_counts[part] += 1;

                // Score partial assignment on intermediate steps (final step scored with full validation below).
                let score = if remaining_after > 0 {
                    for &csid in &j.child_states {
                        store.get_mut(csid).clear_elements();
                    }
                    for (&ord_i, &p) in order.iter().zip(&next_partial) {
                        store
                            .get_mut(j.child_states[p])
                            .push_element_unchecked(input_states[ord_i]);
                    }
                    if j.execute_jigsaws.is_empty() {
                        evaluate_combinatoric_metric(j, store).unwrap_or_else(|| {
                            j.child_states
                                .iter()
                                .map(|&csid| store.four_vector(csid).m2())
                                .sum()
                        })
                    } else {
                        j.child_states
                            .iter()
                            .map(|&csid| store.four_vector(csid).m2())
                            .sum()
                    }
                } else {
                    0.0
                };
                next_candidates.push((score, next_partial, next_counts));
            }
        }

        if next_candidates.is_empty() {
            return Err(RjrError::InvalidInput {
                message: format!(
                    "beam search for jigsaw '{}' found no feasible partial assignment at step {step}",
                    j.name
                ),
            });
        }

        if remaining_after > 0 {
            next_candidates.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            next_candidates.truncate(beam_width);
        }

        beam = next_candidates
            .into_iter()
            .map(|(_, p, c)| (p, c))
            .collect();
    }

    // Evaluate all full beam completions with exact constraints, nested jigsaws, and exact metric.
    let mut best_assignments: Option<Vec<usize>> = None;
    let mut best_metric = 0.0_f64;
    let mut last_nested_error: Option<RjrError> = None;
    let record_candidates = record_this && trace.is_some();
    let mut recorded_candidates: Vec<(usize, Vec<usize>, f64)> = Vec::new();

    for (partial_ord, _) in beam {
        let mut assignments = vec![0usize; n_input];
        for (&ord_i, &p) in order.iter().zip(&partial_ord) {
            assignments[ord_i] = p;
        }
        apply_assignments(j, input_states, &assignments, store);
        if !validate_child_constraints(j, store) {
            continue;
        }
        let mut nested_ok = true;
        let cand_code = encode_assignments(&assignments, n_comb);
        for &nested in &j.execute_jigsaws {
            match execute_jigsaw(
                nested,
                frames,
                jigsaws,
                store,
                overrides,
                None,
                false,
                max_trials,
                scratch,
                depth + 1,
                Some(cand_code),
            ) {
                Ok(()) => {}
                Err(e @ (RjrError::InvalidInput { .. } | RjrError::InvalidOverride { .. })) => {
                    last_nested_error = Some(e);
                    nested_ok = false;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        if !nested_ok || !validate_object_constraints(j, store) {
            continue;
        }
        let Some(metric) = evaluate_combinatoric_metric(j, store) else {
            continue;
        };
        if record_candidates {
            recorded_candidates.push((cand_code, assignments.clone(), metric));
        }
        if best_assignments.is_none() || metric < best_metric {
            best_metric = metric;
            best_assignments = Some(assignments);
        }
    }

    let mut winner_assignments = match best_assignments {
        Some(a) => a,
        None => {
            return Err(last_nested_error.unwrap_or_else(|| RjrError::InvalidInput {
                message: format!(
                    "beam search for jigsaw '{}' found no valid combinatoric assignment",
                    j.name
                ),
            }));
        }
    };

    // Greedy single-object local refinement (up to 4 passes).
    for _pass in 0..4 {
        let mut improved = false;
        for idx in 0..n_input {
            let orig_part = winner_assignments[idx];
            for alt_part in 0..n_comb {
                if alt_part == orig_part {
                    continue;
                }
                winner_assignments[idx] = alt_part;
                apply_assignments(j, input_states, &winner_assignments, store);
                if !validate_child_constraints(j, store) {
                    winner_assignments[idx] = orig_part;
                    continue;
                }
                let mut nested_ok = true;
                for &nested in &j.execute_jigsaws {
                    match execute_jigsaw(
                        nested,
                        frames,
                        jigsaws,
                        store,
                        overrides,
                        None,
                        false,
                        max_trials,
                        scratch,
                        depth + 1,
                        None,
                    ) {
                        Ok(()) => {}
                        Err(RjrError::InvalidInput { .. } | RjrError::InvalidOverride { .. }) => {
                            nested_ok = false;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if !nested_ok || !validate_object_constraints(j, store) {
                    winner_assignments[idx] = orig_part;
                    continue;
                }
                if let Some(metric) = evaluate_combinatoric_metric(j, store) {
                    if metric < best_metric {
                        best_metric = metric;
                        improved = true;
                        let code = encode_assignments(&winner_assignments, n_comb);
                        if record_candidates {
                            recorded_candidates.push((code, winner_assignments.clone(), metric));
                        }
                        break;
                    }
                }
                winner_assignments[idx] = orig_part;
            }
        }
        if !improved {
            break;
        }
    }

    // Re-apply winning assignment and execute nested dependency jigsaws.
    let winner_code = encode_assignments(&winner_assignments, n_comb);
    apply_assignments(j, input_states, &winner_assignments, store);
    for &nested in &j.execute_jigsaws {
        execute_jigsaw(
            nested,
            frames,
            jigsaws,
            store,
            overrides,
            if record_this {
                trace.as_deref_mut()
            } else {
                None
            },
            record_this,
            max_trials,
            scratch,
            depth + 1,
            Some(winner_code),
        )?;
    }

    if record_this {
        if let Some(sink) = trace {
            let input_element_indices = collect_input_indices(input_states, store);
            let candidates = recorded_candidates
                .into_iter()
                .map(|(code, assignments, metric)| CombinatoricCandidateTrace {
                    code,
                    is_winner: assignments == winner_assignments,
                    assignments,
                    metric,
                    delta_from_winner: metric - best_metric,
                })
                .collect();
            sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                input_element_indices,
                n_partitions: n_comb,
                candidates,
                winner_code,
                winner_assignments,
                winner_metric: best_metric,
                overridden: false,
                used_n3_hemisphere: false,
                outer_trial_code,
            });
        }
    }

    Ok(())
}

/// `O(N^3)` probe-pair hemisphere split for `MinMassesCombJigsaw`
/// (`MinMassesCombJigsaw.cc:106-195`).
#[allow(clippy::too_many_arguments)]
fn exec_min_masses_comb_n3(
    j: &Jigsaw,
    input_states: &[StateId],
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    mut trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    max_trials: usize,
    scratch: &mut JigsawExecScratch,
    depth: usize,
    outer_trial_code: Option<usize>,
) -> Result<(), RjrError> {
    let n_input = input_states.len();
    let mut inputs: Vec<FourVector> = Vec::with_capacity(n_input);
    for &sid in input_states {
        let mut v = store.four_vector(sid);
        if v.m() < 0.0 {
            v = FourVector::from_vect_m(v.vect(), 0.0);
        }
        inputs.push(v);
    }

    if j.is_transverse() {
        let axis = j.transverse_axis();
        for v in &mut inputs {
            *v = v.transverse_projected(axis);
        }
    }

    let mut tot = FourVector::ZERO;
    for &v in &inputs {
        tot += v;
    }
    let mut boost = tot.boost_vector();
    let bmag = boost.mag();
    if !bmag.is_finite() {
        boost = Vec3::ZERO;
    } else if bmag >= 1.0 {
        boost = boost.scale((1.0 - 1.0e-8) / bmag);
    }
    for v in &mut inputs {
        v.boost_in_place(-boost);
    }

    let mut ip_max = [0usize; 2];
    let mut jp_max = [0usize; 2];
    let mut metric_max = -1.0_f64;

    for ip0 in 0..(n_input - 1) {
        for ip1 in (ip0 + 1)..n_input {
            let n_ref = inputs[ip0].vect().cross(inputs[ip1].vect());
            let mut n_hem = [0usize; 2];
            let mut hem = [FourVector::ZERO; 2];
            for (i, &inp) in inputs.iter().enumerate() {
                if i == ip0 || i == ip1 {
                    continue;
                }
                let ihem = usize::from(inp.vect().dot(n_ref) > 0.0);
                n_hem[ihem] += 1;
                hem[ihem] += inp;
            }
            for jp0 in 0..2 {
                for jp1 in 0..2 {
                    if jp0 == jp1 && n_hem[1 - jp0] == 0 {
                        continue;
                    }
                    let mut hem_probes = hem;
                    hem_probes[jp0] += inputs[ip0];
                    hem_probes[jp1] += inputs[ip1];
                    let metric = hem_probes[0].p() + hem_probes[1].p();
                    if metric > metric_max {
                        metric_max = metric;
                        ip_max = [ip0, ip1];
                        jp_max = [jp0, jp1];
                    }
                }
            }
        }
    }

    if metric_max < 0.0 {
        return Err(RjrError::InvalidInput {
            message: format!(
                "MinMassesCombJigsaw '{}' found no valid hemisphere split",
                j.name
            ),
        });
    }

    store.get_mut(j.child_states[0]).clear_elements();
    store.get_mut(j.child_states[1]).clear_elements();
    let mut assignments = vec![0usize; n_input];

    for k in 0..2 {
        store
            .get_mut(j.child_states[jp_max[k]])
            .push_element_unchecked(input_states[ip_max[k]]);
        assignments[ip_max[k]] = jp_max[k];
    }
    let n_ref = inputs[ip_max[0]].vect().cross(inputs[ip_max[1]].vect());
    for (i, &inp) in inputs.iter().enumerate() {
        if i == ip_max[0] || i == ip_max[1] {
            continue;
        }
        let ihem = usize::from(inp.vect().dot(n_ref) > 0.0);
        store
            .get_mut(j.child_states[ihem])
            .push_element_unchecked(input_states[i]);
        assignments[i] = ihem;
    }

    // Note: RestFrames MinMassesCombJigsaw.cc:185 compares child 1 to itself,
    // so no post-hoc hemisphere swap occurs in C++ RestFrames.
    let winner_code = encode_assignments(&assignments, 2);

    for &nested in &j.execute_jigsaws {
        execute_jigsaw(
            nested,
            frames,
            jigsaws,
            store,
            overrides,
            if record_this {
                trace.as_deref_mut()
            } else {
                None
            },
            record_this,
            max_trials,
            scratch,
            depth + 1,
            Some(winner_code),
        )?;
    }

    if record_this {
        if let Some(sink) = trace {
            let input_element_indices = collect_input_indices(input_states, store);
            sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                input_element_indices,
                n_partitions: 2,
                candidates: vec![CombinatoricCandidateTrace {
                    code: winner_code,
                    assignments: assignments.clone(),
                    metric: metric_max,
                    is_winner: true,
                    delta_from_winner: 0.0,
                }],
                winner_code,
                winner_assignments: assignments,
                winner_metric: metric_max,
                overridden: false,
                used_n3_hemisphere: true,
                outer_trial_code,
            });
        }
    }

    Ok(())
}

#[inline]
fn apply_code_fast(j: &Jigsaw, input_states: &[StateId], code: usize, store: &mut StateStore) {
    let n_comb = j.n_children();
    for &csid in &j.child_states {
        store.get_mut(csid).clear_elements();
    }
    let mut key = code;
    for &elem in input_states {
        let ihem = key % n_comb;
        key /= n_comb;
        store
            .get_mut(j.child_states[ihem])
            .push_element_unchecked(elem);
    }
}

fn apply_code_into(
    j: &Jigsaw,
    input_states: &[StateId],
    code: usize,
    store: &mut StateStore,
    assignments: &mut Vec<usize>,
) {
    let n_comb = j.n_children();
    for &csid in &j.child_states {
        store.get_mut(csid).clear_elements();
    }
    assignments.clear();
    let mut key = code;
    for &elem in input_states {
        let ihem = key % n_comb;
        key /= n_comb;
        store
            .get_mut(j.child_states[ihem])
            .push_element_unchecked(elem);
        assignments.push(ihem);
    }
}

fn decode_code_into(code: usize, n_comb: usize, n_input: usize, out: &mut Vec<usize>) {
    out.clear();
    let mut key = code;
    for _ in 0..n_input {
        out.push(key % n_comb);
        key /= n_comb;
    }
}

pub(crate) fn apply_assignments(
    j: &Jigsaw,
    input_states: &[StateId],
    assignments: &[usize],
    store: &mut StateStore,
) {
    for &csid in &j.child_states {
        store.get_mut(csid).clear_elements();
    }
    for (&elem, &part) in input_states.iter().zip(assignments) {
        store
            .get_mut(j.child_states[part])
            .push_element_unchecked(elem);
    }
}

fn encode_assignments(assignments: &[usize], n_comb: usize) -> usize {
    let mut code = 0usize;
    let mut mult = 1usize;
    for &part in assignments {
        if let Some(term) = part.checked_mul(mult) {
            if let Some(next) = code.checked_add(term) {
                code = next;
            }
        }
        mult = mult.saturating_mul(n_comb);
    }
    code
}

fn collect_input_indices(input_states: &[StateId], store: &StateStore) -> Vec<usize> {
    input_states
        .iter()
        .enumerate()
        .map(|(i, &sid)| store.get(sid).source_index.unwrap_or(i))
        .collect()
}

pub(crate) fn validate_child_constraints(j: &Jigsaw, store: &StateStore) -> bool {
    for i in 0..j.n_children() {
        let csid = j.child_states[i];
        let n_el = store.get(csid).elements.len();
        if j.excl_for_child[i] {
            if n_el != j.min_for_child[i] {
                return false;
            }
        } else if n_el < j.min_for_child[i] {
            return false;
        }
        if let Some(req_q) = j.charge_for_child[i] {
            if store.charge(csid) != req_q {
                return false;
            }
        }
        let req_tags = j.required_tags_for_child[i];
        let forb_tags = j.forbidden_tags_for_child[i];
        if req_tags != 0 || forb_tags != 0 {
            let union = store.tags_union(csid);
            if (union & req_tags) != req_tags {
                return false;
            }
            if (union & forb_tags) != 0 {
                return false;
            }
        }
    }
    true
}

pub(crate) fn validate_object_constraints(j: &Jigsaw, store: &StateStore) -> bool {
    for (i, req_opt) in j.charge_for_object.iter().enumerate() {
        if let Some(req_q) = *req_opt {
            if store.sum_charges(&j.dep_states[i]) != req_q {
                return false;
            }
        }
    }
    true
}

fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.checked_mul(base)?;
    }
    Some(acc)
}
