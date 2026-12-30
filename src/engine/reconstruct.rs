//! Exact recursive `RestFrames` frame reconstruction and self-assembling subtree
//! clustering.

use crate::engine::errors::invalid_input;
use crate::engine::execute::hemisphere_split;
use crate::engine::frame::{FrameId, FrameKind, LabTree, SolvedFrame, MIN_BOOSTABLE_MASS};
use crate::engine::state::{Charge, StateId, StateStore};
use crate::error::RjrError;
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};

/// Buffers of [`reconstruct_tree`] reused from event to event.
#[derive(Debug, Clone, Default)]
pub(crate) struct ReconstructionBuffers {
    /// States below each child of every frame, parallel to its `children`.
    child_states: Vec<Vec<Vec<StateId>>>,
    /// Whether each static frame was assembled in this event
    /// (the inverse of `SelfAssemblingRecoFrame::m_NewEvent`).
    assembled: Vec<bool>,
}

/// Reconstructs all frames of `tree` from the solved lab-frame states in `store`.
pub(crate) fn reconstruct_tree(
    tree: &LabTree,
    store: &mut StateStore,
    buffers: &mut ReconstructionBuffers,
) -> Result<Vec<SolvedFrame>, RjrError> {
    let n_static = tree.frames.len();
    buffers.child_states.resize_with(n_static, Vec::new);
    for (states, f) in buffers.child_states.iter_mut().zip(&tree.frames) {
        states.clone_from(&f.child_states);
    }
    buffers.assembled.clear();
    buffers.assembled.resize(n_static, false);

    let frames = tree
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
            child_boosts: Vec::with_capacity(f.children.len()),
            parent_boost: Vec3::ZERO,
            is_generated: false,
            charge: f.charge,
            source_element_state: None,
        })
        .collect();
    let mut reconstruction = Reconstruction {
        lab_frame: tree.lab_frame,
        frames,
        store,
        buffers,
    };
    reconstruction.reconstruct(tree.lab_frame)?;
    Ok(reconstruction.frames)
}

struct Reconstruction<'a> {
    lab_frame: FrameId,
    frames: Vec<SolvedFrame>,
    store: &'a mut StateStore,
    buffers: &'a mut ReconstructionBuffers,
}

/// Input of the self-assembling clustering: a child of the original frame, or one
/// object of a combinatoric visible child.
struct Leaf {
    frame: FrameId,
    states: Vec<StateId>,
    is_object: bool,
}

/// Clustering of one self-assembling frame.
struct Assembly {
    frame: FrameId,
    leaves: Vec<Leaf>,
    n_decays: usize,
}

impl Reconstruction<'_> {
    /// Reconstructs `frame` and everything below it. The states below `frame` must
    /// be in its rest frame, and are again on return.
    fn reconstruct(&mut self, frame: FrameId) -> Result<(), RjrError> {
        if self.frames[frame.0].kind == FrameKind::SelfAssembling
            && !self.buffers.assembled[frame.0]
        {
            // Reconstruct the disassembled frame first, which sets the momenta of its
            // original children and assembles nested self-assembling frames.
            self.buffers.assembled[frame.0] = true;
            self.reconstruct(frame)?;
            self.assemble(frame)?;
        }

        // ReconstructionFrame::ReconstructFrame (ReconstructionFrame.cc:262-298).
        let n_children = self.frames[frame.0].children.len();
        self.frames[frame.0].child_boosts.clear();
        let mut p_tot = FourVector::ZERO;
        for i in 0..n_children {
            let states = &self.buffers.child_states[frame.0][i];
            let child_id = self.frames[frame.0].children[i];
            let child = &mut self.frames[child_id.0];

            // The boost comes from the sum before clamping (ReconstructionFrame.cc:274-287).
            let p_raw = self.store.sum_four_vectors(states);
            let boost = if child.kind.is_terminal() || p_raw.m() <= MIN_BOOSTABLE_MASS {
                Vec3::ZERO
            } else {
                p_raw.boost_vector()
            };
            child.parent_boost = -boost;
            child.p_in_prod = p_raw.state_clamped();
            child.prod_frame = frame;
            if child.kind.is_visible() {
                child.charge = self.store.sum_charges(states);
            }
            p_tot += child.p_in_prod;
            self.frames[frame.0].child_boosts.push(boost);
        }
        if frame == self.lab_frame {
            self.frames[frame.0].p_in_prod = p_tot;
        }

        // ReconstructionFrame::AnalyzeEventRecursive (ReconstructionFrame.cc:312-332).
        for i in 0..n_children {
            let child = self.frames[frame.0].children[i];
            if self.frames[child.0].kind.is_terminal() {
                continue;
            }
            let boost = self.frames[frame.0].child_boosts[i];
            self.store
                .boost_list(&self.buffers.child_states[frame.0][i], -boost);
            self.reconstruct(child)?;
            self.store
                .boost_list(&self.buffers.child_states[frame.0][i], boost);
        }
        Ok(())
    }

    /// Replaces the children of the self-assembling frame `sa` by a binary tree of
    /// generated decay frames (`SelfAssemblingRecoFrame::Assemble`,
    /// `SelfAssemblingRecoFrame.cc:111-283`).
    fn assemble(&mut self, sa: FrameId) -> Result<(), RjrError> {
        let mut leaves = Vec::new();
        let mut momenta = Vec::new();
        let mut add_leaf = |leaf: Leaf, p: FourVector| {
            momenta.push((leaves.len(), non_tachyonic(p)));
            leaves.push(leaf);
        };

        let mut n_objects = 0;
        let children = core::mem::take(&mut self.frames[sa.0].children);
        let child_states = core::mem::take(&mut self.buffers.child_states[sa.0]);
        for (child, states) in children.into_iter().zip(child_states) {
            // A visible child of a combinatoric group is split into its objects.
            let objects = match states[..] {
                [sid] if self.frames[child.0].kind.is_visible() => {
                    self.store.get(sid).elements.clone()
                }
                _ => Vec::new(),
            };
            if objects.is_empty() {
                let p = self.store.sum_four_vectors(&states);
                let leaf = Leaf {
                    frame: child,
                    states,
                    is_object: false,
                };
                add_leaf(leaf, p);
            }
            for object in objects {
                n_objects += 1;
                let frame = self.generate_frame(FrameKind::Visible, child, n_objects, sa);
                self.frames[frame.0].source_element_state = Some(object);
                let leaf = Leaf {
                    frame,
                    states: vec![object],
                    is_object: true,
                };
                add_leaf(leaf, self.store.four_vector(object));
            }
        }

        let mut assembly = Assembly {
            frame: sa,
            leaves,
            n_decays: 0,
        };
        self.cluster(&mut assembly, sa, momenta)?;
        Ok(())
    }

    /// Splits `items`, leaf indices with their momenta, into two hemispheres below
    /// `parent`, recursively (`SelfAssemblingRecoFrame::AssembleRecursive`).
    /// Returns the leaves in depth-first order.
    fn cluster(
        &mut self,
        assembly: &mut Assembly,
        parent: FrameId,
        items: Vec<(usize, FourVector)>,
    ) -> Result<Vec<usize>, RjrError> {
        let hemispheres = if items.len() <= 2 {
            items.into_iter().map(|item| vec![item]).collect()
        } else {
            self.split_hemispheres(assembly.frame, &items)?
        };

        let mut all_leaves = Vec::new();
        for hemisphere in hemispheres {
            let (child, leaves) = if let [(leaf, _)] = hemisphere[..] {
                (assembly.leaves[leaf].frame, vec![leaf])
            } else {
                assembly.n_decays += 1;
                let decay = self.generate_frame(
                    FrameKind::Decay,
                    assembly.frame,
                    assembly.n_decays,
                    parent,
                );
                (decay, self.cluster(assembly, decay, hemisphere)?)
            };
            self.frames[child.0].parent = Some(parent);
            self.frames[parent.0].children.push(child);

            // Object states come first, as in ReconstructionFrame::InitializeVisibleStates.
            let (objects, others): (Vec<&Leaf>, Vec<&Leaf>) = leaves
                .iter()
                .map(|&leaf| &assembly.leaves[leaf])
                .partition(|leaf| leaf.is_object);
            let states = objects.into_iter().chain(others);
            self.buffers.child_states[parent.0].push(
                states
                    .flat_map(|leaf| leaf.states.iter().copied())
                    .collect(),
            );
            all_leaves.extend(leaves);
        }
        Ok(all_leaves)
    }

    /// Hemispheres of `items` in their rest frame, the heavier one first
    /// (`SelfAssemblingRecoFrame.cc:272-282`).
    fn split_hemispheres(
        &self,
        sa: FrameId,
        items: &[(usize, FourVector)],
    ) -> Result<Vec<Vec<(usize, FourVector)>>, RjrError> {
        let mut p_tot = FourVector::ZERO;
        for &(_, p) in items {
            p_tot += p;
        }
        let mut boost = p_tot.boost_vector();
        if !is_valid_boost(boost) {
            boost = Vec3::ZERO;
        }
        let boosted: Vec<FourVector> = items
            .iter()
            .map(|&(_, p)| {
                let p = if p.m() < 0.0 {
                    FourVector::from_vect_m(p.vect(), p.m())
                } else {
                    p
                };
                p.boost(-boost)
            })
            .collect();

        let split = hemisphere_split(&boosted).ok_or_else(|| {
            invalid_input(format!(
                "SelfAssemblingRecoFrame '{}' found no valid hemisphere split",
                self.frames[sa.0].name
            ))
        })?;
        let mass = |members: &[usize]| {
            let mut p = FourVector::ZERO;
            for &i in members {
                p += boosted[i];
            }
            p.m()
        };
        let [mut first, mut second] = split.members;
        if mass(&second) > mass(&first) {
            core::mem::swap(&mut first, &mut second);
        }
        let to_items = |members: Vec<usize>| {
            members
                .into_iter()
                .map(|i| (items[i].0, boosted[i]))
                .collect()
        };
        Ok(vec![to_items(first), to_items(second)])
    }

    /// Appends the `n`-th frame generated from `base`.
    fn generate_frame(
        &mut self,
        kind: FrameKind,
        base: FrameId,
        n: usize,
        parent: FrameId,
    ) -> FrameId {
        let id = FrameId(self.frames.len());
        let base = &self.frames[base.0];
        let frame = SolvedFrame {
            id,
            name: format!("{}_{n}", base.name),
            title: format!("#left({}#right)_{{{n}}}", base.title),
            kind,
            parent: Some(parent),
            children: Vec::new(),
            prod_frame: parent,
            p_in_prod: FourVector::ZERO,
            child_boosts: Vec::new(),
            parent_boost: Vec3::ZERO,
            is_generated: true,
            charge: Charge::ZERO,
            source_element_state: None,
        };
        self.frames.push(frame);
        self.buffers.child_states.push(Vec::new());
        id
    }
}

/// `p` with a negative mass replaced by zero.
fn non_tachyonic(p: FourVector) -> FourVector {
    if p.m() < 0.0 {
        FourVector::from_vect_m(p.vect(), 0.0)
    } else {
        p
    }
}
