//! Exact recursive `RestFrames` frame reconstruction and self-assembling subtree
//! clustering.

use crate::engine::frame::{FrameId, FrameKind, LabTree, SolvedFrame, MIN_BOOSTABLE_MASS};
use crate::engine::state::{Charge, StateId, StateKind, StateStore};
use crate::error::RjrError;
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};

/// Performs exact recursive `RestFrames` frame reconstruction using reusable
/// workspace scratch buffers (`active_child_states` and `assembled`).
pub(crate) fn reconstruct_tree_with(
    tree: &LabTree,
    store: &mut StateStore,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    assembled: &mut Vec<bool>,
) -> Result<Vec<SolvedFrame>, RjrError> {
    let mut solved: Vec<SolvedFrame> = tree
        .frames
        .iter()
        .map(|f| SolvedFrame {
            id: f.id,
            name: f.name.clone(),
            title: f.title.clone(),
            kind: f.kind,
            parent: f.parent,
            children: f.children.clone(),
            prod_frame: f.parent.unwrap_or(tree.lab_frame),
            p_in_prod: FourVector::ZERO,
            child_boosts: vec![Vec3::ZERO; f.children.len()],
            parent_boost: Vec3::ZERO,
            is_generated: false,
            charge: f.charge,
            source_element_state: None,
        })
        .collect();

    // Reset active_child_states in place from tree template without reallocating outer/inner Vecs.
    let n_static = tree.frames.len();
    active_child_states.truncate(n_static);
    if active_child_states.len() < n_static {
        active_child_states.resize_with(n_static, Vec::new);
    }
    for (dst_frame, f) in active_child_states.iter_mut().zip(&tree.frames) {
        let n_ch = f.child_states.len();
        dst_frame.truncate(n_ch);
        if dst_frame.len() < n_ch {
            dst_frame.resize_with(n_ch, Vec::new);
        }
        for (dst_slot, src_slot) in dst_frame.iter_mut().zip(&f.child_states) {
            dst_slot.clear();
            dst_slot.extend_from_slice(src_slot);
        }
    }

    // One flag per static frame: the exact analogue of `SelfAssemblingRecoFrame::m_NewEvent`.
    assembled.clear();
    assembled.resize(n_static, false);

    reconstruct_recursive(
        tree.lab_frame,
        tree.lab_frame,
        &mut solved,
        active_child_states,
        store,
        assembled,
    )?;

    Ok(solved)
}

fn reconstruct_recursive(
    frame_id: FrameId,
    lab_id: FrameId,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    store: &mut StateStore,
    assembled: &mut [bool],
) -> Result<(), RjrError> {
    // Generated frames (ids past `assembled.len()`) are never self-assembling.
    let is_self_assembling = solved[frame_id.0].kind == FrameKind::SelfAssembling
        && !assembled.get(frame_id.0).copied().unwrap_or(true);

    if is_self_assembling {
        // Mirror `SelfAssemblingRecoFrame::m_NewEvent = false` BEFORE the disassembled pass
        // so nested `SelfAssembling` frames are assembled exactly once per event.
        assembled[frame_id.0] = true;

        // 1. Run full disassembled AnalyzeEventRecursive pass first, preserving
        //    original leaf m_P / prod_frame.
        reconstruct_recursive(
            frame_id,
            lab_id,
            solved,
            active_child_states,
            store,
            assembled,
        )?;

        // 2. Assemble: expand combinatoric states and cluster N > 2 hemispheres.
        assemble_self_frame(frame_id, solved, active_child_states, store)?;
    }

    // Standard ReconstructionFrame::ReconstructFrame (ReconstructionFrame.cc:262-298).
    let n_children = solved[frame_id.0].children.len();
    solved[frame_id.0].child_boosts.clear();
    solved[frame_id.0]
        .child_boosts
        .resize(n_children, Vec3::ZERO);
    let mut p_tot = FourVector::ZERO;

    for (i, child_states_i) in active_child_states[frame_id.0]
        .iter()
        .enumerate()
        .take(n_children)
    {
        let child_id = solved[frame_id.0].children[i];
        let p_raw = store.sum_four_vectors(child_states_i);
        let terminal = solved[child_id.0].kind.is_terminal();

        // Compute boost vector from unnormalized sum before state_clamped (ReconstructionFrame.cc:274-287).
        let boost = if terminal || p_raw.m() <= MIN_BOOSTABLE_MASS {
            Vec3::ZERO
        } else {
            p_raw.boost_vector()
        };
        let p_clamped = p_raw.state_clamped();

        solved[frame_id.0].child_boosts[i] = boost;
        solved[child_id.0].parent_boost = -boost;
        solved[child_id.0].p_in_prod = p_clamped;
        solved[child_id.0].prod_frame = frame_id;

        p_tot += p_clamped;

        if solved[child_id.0].kind.is_visible() {
            solved[child_id.0].charge = store.sum_charges(child_states_i);
        }
    }

    if frame_id == lab_id {
        solved[frame_id.0].p_in_prod = p_tot;
        solved[frame_id.0].prod_frame = lab_id;
    }

    // Standard ReconstructionFrame::AnalyzeEventRecursive (ReconstructionFrame.cc:312-332).
    for i in 0..n_children {
        let child_id = solved[frame_id.0].children[i];
        let boost = solved[frame_id.0].child_boosts[i];
        let terminal = solved[child_id.0].kind.is_terminal();

        if !terminal {
            let neg_b = -boost;
            if is_valid_boost(neg_b) {
                store.boost_list(&active_child_states[frame_id.0][i], neg_b);
            }
        }

        reconstruct_recursive(
            child_id,
            lab_id,
            solved,
            active_child_states,
            store,
            assembled,
        )?;

        if !terminal && is_valid_boost(boost) {
            store.boost_list(&active_child_states[frame_id.0][i], boost);
        }
    }

    Ok(())
}

/// `SelfAssemblingRecoFrame::Assemble` + `AssembleRecursive`
/// (`SelfAssemblingRecoFrame.cc:111-283`).
fn assemble_self_frame(
    sa_id: FrameId,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
    store: &StateStore,
) -> Result<(), RjrError> {
    let sa_name = solved[sa_id.0].name.clone();
    let sa_title = solved[sa_id.0].title.clone();
    let orig_children = solved[sa_id.0].children.clone();
    let orig_child_states = active_child_states[sa_id.0].clone();

    let mut vis_counter = 0usize;
    let mut decay_counter = 0usize;

    // Entries: (frame_id, clustering_four_vector, leaf_states, is_expanded_visible)
    let mut items: Vec<(FrameId, FourVector, Vec<StateId>, bool)> = Vec::new();

    for (i, &child_id) in orig_children.iter().enumerate() {
        let c_states = &orig_child_states[i];
        let mut expanded = false;

        if c_states.len() == 1
            && solved[child_id.0].kind.is_visible()
            && store.get(c_states[0]).kind == StateKind::Combinatoric
        {
            let elems = &store.get(c_states[0]).elements;
            if !elems.is_empty() {
                expanded = true;
                let base_name = solved[child_id.0].name.clone();
                let base_title = solved[child_id.0].title.clone();
                for &elem_sid in elems {
                    vis_counter += 1;
                    let new_id = FrameId(solved.len());
                    solved.push(SolvedFrame {
                        id: new_id,
                        name: format!("{base_name}_{vis_counter}"),
                        title: format!("#left({base_title}#right)_{{{vis_counter}}}"),
                        kind: FrameKind::Visible,
                        parent: None,
                        children: Vec::new(),
                        prod_frame: sa_id,
                        p_in_prod: FourVector::ZERO,
                        child_boosts: Vec::new(),
                        parent_boost: Vec3::ZERO,
                        is_generated: true,
                        charge: store.charge(elem_sid),
                        source_element_state: Some(elem_sid),
                    });
                    active_child_states.push(Vec::new());

                    let mut v = store.four_vector(elem_sid);
                    if v.m() < 0.0 {
                        v = FourVector::from_vect_m(v.vect(), 0.0);
                    }
                    items.push((new_id, v, vec![elem_sid], true));
                }
            }
        }

        if !expanded {
            let mut v = store.sum_four_vectors(c_states);
            if v.m() < 0.0 {
                v = FourVector::from_vect_m(v.vect(), 0.0);
            }
            items.push((child_id, v, c_states.clone(), false));
        }
    }

    // Clear `sa_id`'s active children (keeping original children's disassembled m_P intact!).
    solved[sa_id.0].children.clear();
    active_child_states[sa_id.0].clear();

    let frames: Vec<FrameId> = items.iter().map(|x| x.0).collect();
    let ps: Vec<FourVector> = items.iter().map(|x| x.1).collect();
    let leaf_info: Vec<(FrameId, Vec<StateId>, bool)> = items
        .into_iter()
        .map(|(f, _, st, exp)| (f, st, exp))
        .collect();

    assemble_recursive(
        sa_id,
        &sa_name,
        &sa_title,
        &frames,
        &ps,
        &mut decay_counter,
        solved,
        active_child_states,
    )?;

    rebuild_assembled_child_states(sa_id, &leaf_info, solved, active_child_states);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_recursive(
    parent_id: FrameId,
    sa_name: &str,
    sa_title: &str,
    frames: &[FrameId],
    ps: &[FourVector],
    decay_counter: &mut usize,
    solved: &mut Vec<SolvedFrame>,
    active_child_states: &mut Vec<Vec<Vec<StateId>>>,
) -> Result<(), RjrError> {
    let n_input = frames.len();
    if n_input <= 2 {
        for &f in frames {
            solved[parent_id.0].children.push(f);
            solved[f.0].parent = Some(parent_id);
        }
        return Ok(());
    }

    let mut tot = FourVector::ZERO;
    for &p in ps {
        tot += p;
    }
    let mut boost = tot.boost_vector();
    if !is_valid_boost(boost) {
        boost = Vec3::ZERO;
    }

    let mut boosted_ps: Vec<FourVector> = Vec::with_capacity(n_input);
    for &p in ps {
        let mut v = p;
        if v.m() < 0.0 {
            v = FourVector::from_vect_m(v.vect(), v.m());
        }
        v.boost_in_place(-boost);
        boosted_ps.push(v);
    }

    let mut ip_max = [0usize; 2];
    let mut jp_max = [0usize; 2];
    let mut val_max = -1.0_f64;

    for ip0 in 0..(n_input - 1) {
        for ip1 in (ip0 + 1)..n_input {
            let n_ref = boosted_ps[ip0].vect().cross(boosted_ps[ip1].vect());
            let mut n_hem = [0usize; 2];
            let mut hem = [FourVector::ZERO; 2];
            for (i, &bp) in boosted_ps.iter().enumerate() {
                if i == ip0 || i == ip1 {
                    continue;
                }
                let ihem = usize::from(bp.vect().dot(n_ref) > 0.0);
                n_hem[ihem] += 1;
                hem[ihem] += bp;
            }
            for jp0 in 0..2 {
                for jp1 in 0..2 {
                    if jp0 == jp1 && n_hem[(jp0 + 1) % 2] == 0 {
                        continue;
                    }
                    let mut hem_probes = hem;
                    hem_probes[jp0] += boosted_ps[ip0];
                    hem_probes[jp1] += boosted_ps[ip1];
                    let val = hem_probes[0].p() + hem_probes[1].p();
                    if val > val_max {
                        val_max = val;
                        ip_max = [ip0, ip1];
                        jp_max = [jp0, jp1];
                    }
                }
            }
        }
    }

    if val_max < 0.0 {
        return Err(RjrError::InvalidInput {
            message: format!("SelfAssemblingRecoFrame '{sa_name}' found no valid hemisphere split"),
        });
    }

    let mut child_frames: [Vec<FrameId>; 2] = [Vec::new(), Vec::new()];
    let mut child_ps: [Vec<FourVector>; 2] = [Vec::new(), Vec::new()];
    let mut hem = [FourVector::ZERO; 2];

    for k in 0..2 {
        let side = jp_max[k];
        child_frames[side].push(frames[ip_max[k]]);
        child_ps[side].push(boosted_ps[ip_max[k]]);
        hem[side] += boosted_ps[ip_max[k]];
    }

    let n_ref = boosted_ps[ip_max[0]]
        .vect()
        .cross(boosted_ps[ip_max[1]].vect());
    for (i, &bp) in boosted_ps.iter().enumerate() {
        if i == ip_max[0] || i == ip_max[1] {
            continue;
        }
        let ihem = usize::from(bp.vect().dot(n_ref) > 0.0);
        child_frames[ihem].push(frames[i]);
        child_ps[ihem].push(bp);
        hem[ihem] += bp;
    }

    // Heavier hemisphere placed first (SelfAssemblingRecoFrame.cc:272-282).
    let flip = usize::from(hem[1].m() > hem[0].m());
    for i in 0..2 {
        let j = (i + flip) % 2;
        if child_frames[j].len() == 1 {
            let leaf = child_frames[j][0];
            solved[parent_id.0].children.push(leaf);
            solved[leaf.0].parent = Some(parent_id);
        } else {
            *decay_counter += 1;
            let new_decay = FrameId(solved.len());
            solved.push(SolvedFrame {
                id: new_decay,
                name: format!("{sa_name}_{decay_counter}"),
                title: format!("#left({sa_title}#right)_{{{decay_counter}}}"),
                kind: FrameKind::Decay,
                parent: Some(parent_id),
                children: Vec::new(),
                prod_frame: parent_id,
                p_in_prod: FourVector::ZERO,
                child_boosts: Vec::new(),
                parent_boost: Vec3::ZERO,
                is_generated: true,
                charge: Charge::ZERO,
                source_element_state: None,
            });
            active_child_states.push(Vec::new());
            solved[parent_id.0].children.push(new_decay);

            assemble_recursive(
                new_decay,
                sa_name,
                sa_title,
                &child_frames[j],
                &child_ps[j],
                decay_counter,
                solved,
                active_child_states,
            )?;
        }
    }

    Ok(())
}

fn rebuild_assembled_child_states(
    node_id: FrameId,
    leaf_info: &[(FrameId, Vec<StateId>, bool)],
    solved: &[SolvedFrame],
    active_child_states: &mut [Vec<Vec<StateId>>],
) {
    let children = solved[node_id.0].children.clone();
    let mut new_child_states = Vec::with_capacity(children.len());

    for &child in &children {
        let mut states_for_child = Vec::new();
        let mut leaves = Vec::new();
        collect_assembled_leaves(child, leaf_info, solved, &mut leaves);

        // Pass 1: expanded / ungrouped visible states first in DFS order.
        for &(_, ref sids, is_expanded) in &leaves {
            if is_expanded {
                for &sid in sids {
                    if !states_for_child.contains(&sid) {
                        states_for_child.push(sid);
                    }
                }
            }
        }
        // Pass 2: non-expanded leaf states in DFS order.
        for &(_, ref sids, is_expanded) in &leaves {
            if !is_expanded {
                for &sid in sids {
                    if !states_for_child.contains(&sid) {
                        states_for_child.push(sid);
                    }
                }
            }
        }
        new_child_states.push(states_for_child);

        if solved[child.0].is_generated && solved[child.0].kind == FrameKind::Decay {
            rebuild_assembled_child_states(child, leaf_info, solved, active_child_states);
        }
    }

    active_child_states[node_id.0] = new_child_states;
}

fn collect_assembled_leaves(
    node_id: FrameId,
    leaf_info: &[(FrameId, Vec<StateId>, bool)],
    solved: &[SolvedFrame],
    out: &mut Vec<(FrameId, Vec<StateId>, bool)>,
) {
    if let Some((_, sids, is_exp)) = leaf_info.iter().find(|(f, _, _)| *f == node_id) {
        out.push((node_id, sids.clone(), *is_exp));
        return;
    }
    for &c in &solved[node_id.0].children {
        collect_assembled_leaves(c, leaf_info, solved, out);
    }
}
