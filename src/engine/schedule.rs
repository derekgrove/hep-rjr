//! Jigsaw dependency analysis and cycle-breaking execution scheduling
//! (`Jigsaw::InitializeAnalysis`, `LabRecoFrame.cc:187-227`).

use crate::engine::frame::FrameId;
use crate::engine::group::Group;
use crate::engine::jigsaw::{Jigsaw, JigsawId};
use crate::engine::state::{StateId, StateStore};
use crate::error::RjrError;

/// Initializes dependency states for all jigsaws (`Jigsaw::InitializeAnalysis`,
/// `InvisibleJigsaw::InitializeAnalysis`, `CombinatoricJigsaw::InitializeAnalysis`),
/// computes dependency graphs (`InitializeDependancyJigsaws`), and builds the
/// top-level + nested execution lists.
pub(crate) fn initialize_all_jigsaws(
    groups: &[Group],
    tree_group_order: &[usize],
    ungrouped_visible_states: &[StateId],
    jigsaws: &mut [Jigsaw],
    store: &StateStore,
) -> Result<Vec<JigsawId>, RjrError> {
    // 1. Collect active jigsaws in tree group order (LabRecoFrame.cc:187-212).
    let mut active_jigsaws: Vec<JigsawId> = Vec::new();
    for &g_idx in tree_group_order {
        for &jid in groups[g_idx].jigsaws() {
            if !active_jigsaws.contains(&jid) {
                active_jigsaws.push(jid);
            }
        }
    }

    // 2. Initialize dependency states and combinatoric element constraints.
    for &jid in &active_jigsaws {
        if jigsaws[jid.0].is_invisible() {
            let n_vis = jigsaws[jid.0].n_vis_slots();
            for v in 0..n_vis {
                if jigsaws[jid.0].dep_frames[n_vis + v].is_empty() {
                    let vis_frames = jigsaws[jid.0].dep_frames[v].clone();
                    jigsaws[jid.0].dep_frames[n_vis + v] = vis_frames;
                }
            }
        }

        let n_deps = jigsaws[jid.0].n_dep_slots();
        let mut resolved_dep_states = vec![Vec::new(); n_deps];

        for (d, dep_slot_states) in resolved_dep_states.iter_mut().enumerate().take(n_deps) {
            let mut per_group_frames: Vec<Vec<FrameId>> = vec![Vec::new(); tree_group_order.len()];
            let dep_frames = &jigsaws[jid.0].dep_frames[d];

            for &frame in dep_frames {
                let mut found_group = false;
                for (pos, &g_idx) in tree_group_order.iter().enumerate() {
                    if groups[g_idx].contains_frame(frame) {
                        if !per_group_frames[pos].contains(&frame) {
                            per_group_frames[pos].push(frame);
                        }
                        found_group = true;
                        break;
                    }
                }
                if !found_group {
                    let vis_sid = ungrouped_visible_states
                        .iter()
                        .copied()
                        .find(|&sid| store.get(sid).is_single_frame(frame))
                        .ok_or_else(|| RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' cannot find ungrouped state for frame {frame}",
                                jigsaws[jid.0].name
                            ),
                        })?;
                    if !dep_slot_states.contains(&vis_sid) {
                        dep_slot_states.push(vis_sid);
                    }
                }
            }

            for (pos, &g_idx) in tree_group_order.iter().enumerate() {
                if per_group_frames[pos].is_empty() {
                    continue;
                }
                let g_states = groups[g_idx].get_child_states(&per_group_frames[pos], store)?;
                for sid in g_states {
                    if !dep_slot_states.contains(&sid) {
                        dep_slot_states.push(sid);
                    }
                }
            }
        }
        jigsaws[jid.0].dep_states = resolved_dep_states;

        if jigsaws[jid.0].is_combinatoric() {
            let g_id = jigsaws[jid.0].group;
            let comb_group =
                groups[g_id.0]
                    .as_combinatoric()
                    .ok_or_else(|| RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric jigsaw '{}' attached to non-combinatoric group",
                            jigsaws[jid.0].name
                        ),
                    })?;
            let n_comb = jigsaws[jid.0].n_children();
            let mut min_for_child = Vec::with_capacity(n_comb);
            let mut excl_for_child = Vec::with_capacity(n_comb);
            let mut min_total = 0usize;
            let mut excl_total = true;

            for c in 0..n_comb {
                let c_sid = jigsaws[jid.0].child_states[c];
                let mut n_tot = 0usize;
                let mut excl_tot = true;
                for &f in &store.get(c_sid).frames {
                    let constraint = comb_group.constraint_for(f).ok_or_else(|| {
                        RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' child frame {f} not in group '{}'",
                                jigsaws[jid.0].name, comb_group.name
                            ),
                        }
                    })?;
                    n_tot += constraint.min_elements;
                    excl_tot = excl_tot && constraint.exclusive;
                }
                min_for_child.push(n_tot);
                excl_for_child.push(excl_tot);
                min_total += n_tot;
                excl_total = excl_total && excl_tot;
            }
            let j = &mut jigsaws[jid.0];
            j.min_for_child = min_for_child;
            j.excl_for_child = excl_for_child;
            j.min_input_total = min_total;
            j.excl_input_total = excl_total;
        }
    }

    // 3. Initialize dependency jigsaw lists (InitializeDependancyJigsaws).
    for &jid in &active_jigsaws {
        let mut deps = Vec::new();
        fill_jigsaw_dependencies(jid, jigsaws, store, &mut deps);
        deps.retain(|&x| x != jid);

        if jigsaws[jid.0].is_invisible() {
            let mut mdeps = Vec::new();
            fill_invisible_mass_jigsaw_dependencies(jid, jigsaws, store, &mut mdeps);
            for x in mdeps {
                if x != jid && !deps.contains(&x) {
                    deps.push(x);
                }
            }
            let mut group_dependants = Vec::new();
            fill_group_jigsaw_dependants(jid, jigsaws, store, &mut group_dependants);
            group_dependants.retain(|&x| x != jid);
            deps.retain(|x| !group_dependants.contains(x));
        }
        jigsaws[jid.0].dependency_jigsaws = deps;
    }

    // 4. Build cycle-breaking execution list (LabRecoFrame.cc:213-227).
    let mut working_deps: Vec<Vec<JigsawId>> = jigsaws
        .iter()
        .map(|j| j.dependency_jigsaws.clone())
        .collect();
    let mut exec_jigsaws: Vec<JigsawId> = Vec::new();
    let mut todo_jigsaws: Vec<JigsawId> = Vec::new();

    for &jid in &active_jigsaws {
        init_execution_list_recursive(
            jid,
            jigsaws,
            store,
            &mut working_deps,
            &mut exec_jigsaws,
            &mut todo_jigsaws,
        )?;
    }

    Ok(todo_jigsaws)
}

fn fill_jigsaw_dependencies(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    if out.contains(&jid) {
        return;
    }
    out.push(jid);

    let j = &jigsaws[jid.0];
    if let Some(ps) = j.parent_state {
        if let Some(pj) = store.get(ps).parent_jigsaw {
            fill_jigsaw_dependencies(pj, jigsaws, store, out);
        }
    }
    for slot in &j.dep_states {
        for &sid in slot {
            if let Some(pj) = store.get(sid).parent_jigsaw {
                fill_jigsaw_dependencies(pj, jigsaws, store, out);
            }
        }
    }
    // SetMassInvJigsaw::FillJigsawDependancies (SetMassInvJigsaw.cc:66-69)
    // and custom InvisibleRule::depends_on_child_minimum_masses()!
    if j.depends_on_child_minimum_masses() {
        fill_invisible_mass_jigsaw_dependencies(jid, jigsaws, store, out);
    }
}

fn fill_invisible_mass_jigsaw_dependencies(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    let j = &jigsaws[jid.0];
    if !j.is_invisible() {
        return;
    }
    if j.has_inv_mass_dependency() {
        let n_vis = j.n_vis_slots();
        for slot in &j.dep_states[n_vis..(2 * n_vis)] {
            for &sid in slot {
                if let Some(pj) = store.get(sid).parent_jigsaw {
                    fill_jigsaw_dependencies(pj, jigsaws, store, out);
                }
            }
        }
    }
    for &csid in &j.child_states {
        if let Some(cj) = store.get(csid).child_jigsaw {
            if jigsaws[cj.0].is_invisible() {
                fill_invisible_mass_jigsaw_dependencies(cj, jigsaws, store, out);
            }
        }
    }
}

fn fill_group_jigsaw_dependencies(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    if out.contains(&jid) {
        return;
    }
    out.push(jid);
    if let Some(ps) = jigsaws[jid.0].parent_state {
        if let Some(pj) = store.get(ps).parent_jigsaw {
            fill_group_jigsaw_dependencies(pj, jigsaws, store, out);
        }
    }
}

fn fill_group_jigsaw_dependants(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    if out.contains(&jid) {
        return;
    }
    out.push(jid);
    for &csid in &jigsaws[jid.0].child_states {
        if let Some(cj) = store.get(csid).child_jigsaw {
            fill_group_jigsaw_dependants(cj, jigsaws, store, out);
        }
    }
}

fn init_execution_list_recursive(
    jid: JigsawId,
    jigsaws: &mut [Jigsaw],
    store: &StateStore,
    working_deps: &mut [Vec<JigsawId>],
    exec_jigsaws: &mut Vec<JigsawId>,
    todo_jigsaws: &mut Vec<JigsawId>,
) -> Result<(), RjrError> {
    if exec_jigsaws.contains(&jid) {
        return Ok(());
    }

    if jigsaws[jid.0].is_combinatoric() {
        jigsaws[jid.0].execute_jigsaws.clear();
    }

    // 1. Satisfy upstream jigsaws in the same group first.
    let mut group_deps = Vec::new();
    fill_group_jigsaw_dependencies(jid, jigsaws, store, &mut group_deps);
    group_deps.retain(|&x| x != jid);

    for &dep in group_deps.iter().rev() {
        if !exec_jigsaws.contains(&dep) {
            init_execution_list_recursive(
                dep,
                jigsaws,
                store,
                working_deps,
                exec_jigsaws,
                todo_jigsaws,
            )?;
        }
        working_deps[jid.0].retain(|&x| x != dep);
    }

    // 2. Satisfy remaining dependency jigsaws from back to front.
    let is_comb = jigsaws[jid.0].is_combinatoric();
    let mut guard = 0usize;
    let max_iter = jigsaws
        .len()
        .saturating_mul(jigsaws.len())
        .saturating_add(16);

    while !working_deps[jid.0].is_empty() {
        guard += 1;
        if guard > max_iter {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "unresolvable dependency cycle involving jigsaw '{}'",
                    jigsaws[jid.0].name
                ),
            });
        }
        let dep = *working_deps[jid.0].last().expect("non-empty working_deps");
        if exec_jigsaws.contains(&dep) {
            working_deps[jid.0].retain(|&x| x != dep);
            continue;
        }

        if is_comb && working_deps[dep.0].contains(&jid) {
            let mut temp_todo = todo_jigsaws.clone();
            if !exec_jigsaws.contains(&jid) {
                exec_jigsaws.push(jid);
            }
            for &ej in &jigsaws[jid.0].execute_jigsaws {
                if !exec_jigsaws.contains(&ej) {
                    exec_jigsaws.push(ej);
                }
            }
            working_deps[jid.0].retain(|&x| x != dep);
            init_execution_list_recursive(
                dep,
                jigsaws,
                store,
                working_deps,
                exec_jigsaws,
                &mut temp_todo,
            )?;
            temp_todo.retain(|x| !todo_jigsaws.contains(x));
            exec_jigsaws.retain(|&x| x != jid);
            working_deps[jid.0].retain(|x| !exec_jigsaws.contains(x));
            for x in temp_todo {
                if !jigsaws[jid.0].execute_jigsaws.contains(&x) {
                    jigsaws[jid.0].execute_jigsaws.push(x);
                }
            }
        } else {
            init_execution_list_recursive(
                dep,
                jigsaws,
                store,
                working_deps,
                exec_jigsaws,
                todo_jigsaws,
            )?;
            working_deps[jid.0].retain(|&x| x != dep);
        }
    }

    if !exec_jigsaws.contains(&jid) {
        exec_jigsaws.push(jid);
        todo_jigsaws.push(jid);
    }
    Ok(())
}
