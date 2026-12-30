//! Jigsaw dependency analysis and cycle-breaking execution scheduling
//! (`Jigsaw::InitializeAnalysis`, `LabRecoFrame.cc:187-227`).

use crate::engine::errors::invalid_config;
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
    // 1. Active jigsaws in tree group order (LabRecoFrame.cc:187-212).
    let tree_groups: Vec<&Group> = tree_group_order.iter().map(|&g| &groups[g]).collect();
    let active_jigsaws: Vec<JigsawId> = tree_groups
        .iter()
        .flat_map(|g| g.jigsaws())
        .copied()
        .collect();

    // 2. Initialize dependency states and combinatoric element constraints.
    for &jid in &active_jigsaws {
        let j = &mut jigsaws[jid.0];
        if j.is_invisible() {
            // Mass-frame slots default to the corresponding visible slot.
            let n_vis = j.n_vis_slots();
            let (visible, mass_frames) = j.dep_frames.split_at_mut(n_vis);
            for (mass_slot, vis_slot) in mass_frames.iter_mut().zip(visible) {
                if mass_slot.is_empty() {
                    mass_slot.clone_from(vis_slot);
                }
            }
        }
        j.dep_states = j
            .dep_frames
            .iter()
            .map(|frames| covering_states(j, frames, &tree_groups, ungrouped_visible_states, store))
            .collect::<Result<_, _>>()?;
        if j.is_combinatoric() {
            initialize_element_constraints(j, groups, store)?;
        }
    }

    // 3. Initialize dependency jigsaw lists (InitializeDependancyJigsaws).
    let graph = JigsawGraph { jigsaws, store };
    let dependencies: Vec<Vec<JigsawId>> = active_jigsaws
        .iter()
        .map(|&jid| graph.dependency_jigsaws(jid))
        .collect();
    for (&jid, deps) in active_jigsaws.iter().zip(dependencies) {
        jigsaws[jid.0].dependency_jigsaws = deps;
    }

    // 4. Build cycle-breaking execution list (LabRecoFrame.cc:213-227).
    let mut scheduler = Scheduler {
        pending: jigsaws
            .iter()
            .map(|j| j.dependency_jigsaws.clone())
            .collect(),
        jigsaws,
        store,
        scheduled: Vec::new(),
        in_progress: Vec::new(),
    };
    let mut execution_order = Vec::new();
    for &jid in &active_jigsaws {
        scheduler.schedule(jid, &mut execution_order)?;
    }
    Ok(execution_order)
}

/// States covering the dependency `frames` of jigsaw `j`: first those of ungrouped
/// visible frames, then those of each group in tree order.
fn covering_states(
    j: &Jigsaw,
    frames: &[FrameId],
    tree_groups: &[&Group],
    ungrouped_visible_states: &[StateId],
    store: &StateStore,
) -> Result<Vec<StateId>, RjrError> {
    let mut states = Vec::new();
    for &frame in frames {
        if tree_groups.iter().any(|g| g.contains_frame(frame)) {
            continue;
        }
        let state = ungrouped_visible_states
            .iter()
            .copied()
            .find(|&sid| store.get(sid).is_single_frame(frame))
            .ok_or_else(|| {
                invalid_config(format!(
                    "jigsaw '{}' cannot find ungrouped state for frame {frame}",
                    j.name
                ))
            })?;
        states.push(state);
    }
    for group in tree_groups {
        let in_group: Vec<FrameId> = frames
            .iter()
            .copied()
            .filter(|&f| group.contains_frame(f))
            .collect();
        if !in_group.is_empty() {
            states.extend(group.get_child_states(&in_group, store)?);
        }
    }
    Ok(states)
}

/// Sums the element constraints of each child state's frames
/// (`CombinatoricJigsaw::InitializeAnalysis`).
fn initialize_element_constraints(
    j: &mut Jigsaw,
    groups: &[Group],
    store: &StateStore,
) -> Result<(), RjrError> {
    let group = groups[j.group.0].as_combinatoric().ok_or_else(|| {
        invalid_config(format!(
            "combinatoric jigsaw '{}' attached to non-combinatoric group",
            j.name
        ))
    })?;
    j.min_for_child.clear();
    j.excl_for_child.clear();
    for &sid in &j.child_states {
        let mut min_elements = 0usize;
        let mut exclusive = true;
        for &f in &store.get(sid).frames {
            let constraint = group.constraint_for(f).ok_or_else(|| {
                invalid_config(format!(
                    "jigsaw '{}' child frame {f} not in group '{}'",
                    j.name, group.name
                ))
            })?;
            min_elements = min_elements.saturating_add(constraint.min_elements);
            exclusive &= constraint.exclusive;
        }
        j.min_for_child.push(min_elements);
        j.excl_for_child.push(exclusive);
    }
    j.min_input_total = j
        .min_for_child
        .iter()
        .fold(0, |total, &min| total.saturating_add(min));
    j.excl_input_total = j.excl_for_child.iter().all(|&exclusive| exclusive);
    Ok(())
}

/// Links between jigsaws through the states they produce and consume.
struct JigsawGraph<'a> {
    jigsaws: &'a [Jigsaw],
    store: &'a StateStore,
}

impl JigsawGraph<'_> {
    /// All jigsaws that must run before `jid` (`Jigsaw::InitializeDependancyJigsaws`).
    fn dependency_jigsaws(&self, jid: JigsawId) -> Vec<JigsawId> {
        let mut deps = Vec::new();
        self.collect_dependencies(jid, &mut deps);
        deps.retain(|&x| x != jid);

        if self.jigsaws[jid.0].is_invisible() {
            let mut mass_deps = Vec::new();
            self.collect_mass_dependencies(jid, &mut mass_deps);
            for x in mass_deps {
                if x != jid && !deps.contains(&x) {
                    deps.push(x);
                }
            }
            let mut dependants = Vec::new();
            self.collect_downstream(jid, &mut dependants);
            deps.retain(|x| !dependants.contains(x));
        }
        deps
    }

    fn collect_dependencies(&self, jid: JigsawId, out: &mut Vec<JigsawId>) {
        if out.contains(&jid) {
            return;
        }
        out.push(jid);

        let j = &self.jigsaws[jid.0];
        for &sid in j.parent_state.iter().chain(j.dep_states.iter().flatten()) {
            if let Some(producer) = self.store.get(sid).parent_jigsaw {
                self.collect_dependencies(producer, out);
            }
        }
        // SetMassInvJigsaw::FillJigsawDependancies (SetMassInvJigsaw.cc:66-69)
        // and custom InvisibleRule::depends_on_child_minimum_masses()!
        if j.depends_on_child_minimum_masses() {
            self.collect_mass_dependencies(jid, out);
        }
    }

    /// Collects all jigsaws whose output states feed into the minimum-mass
    /// calculations of `jid` and its downstream jigsaws
    /// (`InvisibleJigsaw::FillInvisibleMassJigsawDependancies`).
    fn collect_mass_dependencies(&self, jid: JigsawId, out: &mut Vec<JigsawId>) {
        let j = &self.jigsaws[jid.0];
        if j.has_inv_mass_dependency() {
            for &sid in j.dep_states[j.n_vis_slots()..].iter().flatten() {
                if let Some(producer) = self.store.get(sid).parent_jigsaw {
                    self.collect_dependencies(producer, out);
                }
            }
        }
        for &sid in &j.child_states {
            if let Some(consumer) = self.store.get(sid).child_jigsaw {
                self.collect_mass_dependencies(consumer, out);
            }
        }
    }

    /// `jid` and all jigsaws below it in its group.
    fn collect_downstream(&self, jid: JigsawId, out: &mut Vec<JigsawId>) {
        out.push(jid);
        for &sid in &self.jigsaws[jid.0].child_states {
            if let Some(consumer) = self.store.get(sid).child_jigsaw {
                self.collect_downstream(consumer, out);
            }
        }
    }
}

/// Orders jigsaws so that each runs after its dependencies. Dependencies that in
/// turn depend on a combinatoric jigsaw are nested into it (`execute_jigsaws`)
/// and run once per trial.
struct Scheduler<'a> {
    jigsaws: &'a mut [Jigsaw],
    store: &'a StateStore,
    /// Dependencies of each jigsaw that have not been scheduled yet.
    pending: Vec<Vec<JigsawId>>,
    scheduled: Vec<JigsawId>,
    /// Jigsaws whose dependencies are being satisfied, since the last nesting.
    in_progress: Vec<JigsawId>,
}

impl Scheduler<'_> {
    /// Schedules `jid` after everything it needs, appending to `todo`.
    fn schedule(&mut self, jid: JigsawId, todo: &mut Vec<JigsawId>) -> Result<(), RjrError> {
        if self.scheduled.contains(&jid) {
            return Ok(());
        }
        // Only nesting into a combinatoric jigsaw can break a cycle.
        if self.in_progress.contains(&jid) {
            return Err(invalid_config(format!(
                "unresolvable dependency cycle involving jigsaw '{}'",
                self.jigsaws[jid.0].name
            )));
        }
        self.in_progress.push(jid);

        let is_combinatoric = self.jigsaws[jid.0].is_combinatoric();
        if is_combinatoric {
            self.jigsaws[jid.0].execute_jigsaws.clear();
        }

        // 1. Satisfy upstream jigsaws in the same group first, starting at the top.
        for dep in self.upstream_in_group(jid).into_iter().rev() {
            self.schedule(dep, todo)?;
            self.pending[jid.0].retain(|&x| x != dep);
        }

        // 2. Satisfy remaining dependency jigsaws from back to front.
        while let Some(&dep) = self.pending[jid.0].last() {
            let is_mutual = self.pending[dep.0].contains(&jid) && !self.scheduled.contains(&dep);
            if is_combinatoric && is_mutual {
                self.nest(jid, dep, todo)?;
            } else {
                self.schedule(dep, todo)?;
                self.pending[jid.0].retain(|&x| x != dep);
            }
        }

        self.in_progress.pop();
        if !self.scheduled.contains(&jid) {
            self.scheduled.push(jid);
            todo.push(jid);
        }
        Ok(())
    }

    /// Breaks the cycle between the combinatoric `jid` and its dependency `dep`:
    /// schedules `dep` as if `jid` had run, and nests everything new into `jid`.
    fn nest(&mut self, jid: JigsawId, dep: JigsawId, todo: &[JigsawId]) -> Result<(), RjrError> {
        self.scheduled.push(jid);
        let already_nested = self.jigsaws[jid.0].execute_jigsaws.clone();
        for nested in already_nested {
            if !self.scheduled.contains(&nested) {
                self.scheduled.push(nested);
            }
        }
        self.pending[jid.0].retain(|&x| x != dep);

        let mut nested_todo = todo.to_vec();
        let outer_in_progress = core::mem::take(&mut self.in_progress);
        self.schedule(dep, &mut nested_todo)?;
        self.in_progress = outer_in_progress;

        let Self {
            jigsaws,
            pending,
            scheduled,
            ..
        } = self;
        scheduled.retain(|&x| x != jid);
        pending[jid.0].retain(|x| !scheduled.contains(x));
        let execute_jigsaws = &mut jigsaws[jid.0].execute_jigsaws;
        for x in nested_todo {
            if !todo.contains(&x) && !execute_jigsaws.contains(&x) {
                execute_jigsaws.push(x);
            }
        }
        Ok(())
    }

    /// Jigsaws above `jid` in its group, nearest first.
    fn upstream_in_group(&self, jid: JigsawId) -> Vec<JigsawId> {
        let producer = |jid: JigsawId| {
            let parent = self.jigsaws[jid.0].parent_state?;
            self.store.get(parent).parent_jigsaw
        };
        core::iter::successors(producer(jid), |&up| producer(up)).collect()
    }
}
