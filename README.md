# hep-rjr

> **Disclaimer:** `hep-rjr` is an independent, unofficial reimplementation of Recursive Jigsaw Reconstruction (RJR) built on a pure-Rust backend with a Python API, inspired by [RestFrames](http://restframes.com/) (C. Rogan, [arXiv:1607.08307](https://arxiv.org/abs/1607.08307), [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)). It is not affiliated with or endorsed by the official RestFrames project.

Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR) in pure safe Rust (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`), numerically matching C++ `RestFrames v1.0.0` without ROOT.

All floating-point kinematics run in 64 bits (`f64`) using vendored pure-safe IEEE-754 `libm` transcendental kernels, giving cross-platform bit-for-bit (`0 ULP`) reproducibility across Linux and macOS with zero default dependencies.

Minimum Rust version: `1.88` (edition `2021`). MIT licensed (see [`LICENSE`](LICENSE) and [`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES)).

## Architecture & Capabilities

`hep-rjr` combines a general RestFrames-parity reconstruction engine, specialized zero-allocation ISR-recoil solvers, a deterministic toy Monte Carlo generator, and a library of canonical collider topologies:

1. **Layer 1 — General Composable Engine (`hep_rjr::engine`)**
   A full pure-Rust implementation of the `RestFrames` graph model supporting arbitrary user-defined decay topologies:
   - **Frames**: `Lab`, `Decay`, `Visible`, `Invisible`, and dynamic `SelfAssembling` frames (including nested `SelfAssembling` trees, $O(N^3)$ probe-pair hemisphere clustering, heavier-child-first ordering, and disassembled-then-assembled reconstruction passes).
   - **Groups & Constraints**: `CombinatoricGroup` (arbitrary `min_elements`, `exclusive`, rational charge constraints, and per-object `u64` tag bitmasks with `set_comb_required_tags` / `set_comb_forbidden_tags`) and `InvisibleGroup` with automatic unknown resolution and dependency-state collapse.
   - **Rational Electric Charges (`Charge` / `RFCharge`)**: Exact reduced rational charges `Charge { num: i32, den: u32 }` (supporting fractional quark charges like `+2/3`, `-1/3`, with `From<i32>` ergonomics) across frames, states, `EventData`, and combinatoric constraints.
   - **All 12 RestFrames v1.0.0 Built-in Jigsaws** (zero dynamic dispatch, full `serde` & Python support):
     - *Invisible (7)*: `SetMassInvJigsaw`, `SetRapidityInvJigsaw` (configurable finite non-zero boost axis), `MinMassesSqInvJigsaw` ($N = 2$ closed form + $N \ge 3$ 2D/3D Kabsch SVD & Newton-Raphson `GetPScale`), `ContraBoostInvJigsaw`, `CombinedCBInvJigsaw` ($2 N_{\text{CB}}$ invisibles), `MinMassDiffInvJigsaw`, and `MaxProbBreitWignerInvJigsaw`.
     - *Combinatoric (5)*: `MinMassesSqCombJigsaw` (3D, transverse projection, charge & tag constraints), `MinMassesCombJigsaw` ($O(N^3)$ hemisphere mode and $1/\text{GetP}$ fallback), `MinMassChi2CombJigsaw` (3D & transverse), `MinMassDiffCombJigsaw` (3D & transverse), and `MaxProbBreitWignerCombJigsaw` (3D & transverse).
   - **100%-General Custom Jigsaw Rules**:
     - `InvisibleRule` trait (`n_invisible`, `n_visible`, `uses_mass_frames`, `depends_on_child_minimum_masses` wired into transitive scheduling, `minimum_mass`, `solve`) with bounds-checked `InvisibleRuleContext` and cross-group `add_inv_dependency_frame`.
     - `CombinatoricMetric` trait (`evaluate(&self, ctx) -> Option<f64>`) plugging seamlessly into exhaustive/beam search, constraints, nested jigsaws, and tracing — plus full-algorithm `CombinatoricRule::solve(&self, ctx: &mut CombinatoricSolveContext<'_>)` for custom $O(N^3)$, Hungarian, greedy, or branch-and-bound solvers that bypass $k^N$ enumeration.
     - Optional named-rule JSON round-tripping via `RuleRegistry` (`--features serde`).
   - **Scalable Execution & Introspection**: `CombinatoricSearchMode::Beam { width }` for high-multiplicity events, configurable `set_max_combinatoric_trials`, reusable `EngineWorkspace` (`LabTree::analyze_with`), deterministic serial & Rayon parallel batch execution (`LabTree::analyze_batch`, `analyze_batch_lenient`, `analyze_batch_par`, `analyze_batch_par_lenient`), full `RestFrame` queries (`four_vector_in`, `transverse_four_vector`, `transverse_mass`, `transverse_momentum`, `delta_phi_invisible`, `depth`, `frame_depth`, `edge_boost`, etc.), `analyze_traced`, `analyze_with_override`, plus native Graphviz DOT (`LabTree::to_dot`, `SolvedTree::to_dot`), Mermaid (`LabTree::to_mermaid`), human-readable `LabTree::summary()`, and declarative `TreeSpec` JSON import/export.

2. **Layer 2 — Fast ISR-Recoil Solvers & Five-Phase Introspection (`hep_rjr::isr`)**
   High-throughput solvers for Initial-State Radiation (ISR) recoil topologies (`CM -> ISR + S`, commonly used for compressed mass spectra; [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)) sharing identical guarded physics kernels with Layer 1 (`src/kernels.rs`):
   - `jets_leps_isr`: jet + lepton + MET ISR-recoil topology computing `PTISR`, `RISR`, `Mperp`, `gammaT`, `PTCM`, `PzCM`, `dphiCMI`, `dphiMET_V`, `lephad_e_ratio`, `MS`, `MX2a/b`, `MVa/b`, `MJa/b`, `MLa/b`, decay angles, hemisphere object indices, and b-tag multiplicities.
   - `leps_isr`: leptonic ISR-recoil topology (all jets assigned to the `ISR` recoil frame; leptons partitioned between hemispheres $a$ and $b$ of `S`).
   - **True zero heap allocations per event** on warmed solvers & output buffers via `JetsLepsIsrSolver::solve_into` / `solve_ref_into_opt` and `LepsIsrSolver::solve_into` (verified by a counting global allocator test).
   - **Deterministic batch execution & trial budgeting**: configurable `max_trials` (default `DEFAULT_MAX_TRIALS = 2^24`), lowest-index `RjrError::in_event` reporting across serial and Rayon runs, plus lenient batch runners.
   - `trace`: captures the entire `JetsLeps_ISR` reconstruction in a five-phase, bit-exact JSON-serializable `EventTrace` (`schema: "hep-rjr.trace.v1"`, bounded Top-K candidate heap) with `CandidateOverride` re-evaluation.

3. **Deterministic RestFrames Generator Frames (`hep_rjr::gen`)**
   Zero-dependency toy Monte Carlo event generator mirroring `RestFrames` generator frames (`LabGenFrame`, `ppLabGenFrame`, `DecayGenFrame`, `ResonanceGenFrame`, `VisibleGenFrame`, `InvisibleGenFrame`):
   - Cross-platform bit-exact `SeededRng` (`Xoshiro256++` + `SplitMix64`, backed solely by vendored `src/math`).
   - Exact 2-body helicity decays, unweighted $N$-body **Raubold-Lynch** phase-space decays, and truncated relativistic Breit-Wigner resonances.
   - Direct `EventMapping` / `GeneratedEvent::to_event_data` bridge into `LabTree` with truth-matching helpers (`matches_group`, `matches_group_up_to_swap`, `matches_all`) for instant resolution and combinatoric-efficiency studies without ROOT or external MC.

4. **Canonical Topology Library (`hep_rjr::topologies`)**
   Verified `LabTree` factories paired with typed handle structs: `jets_leps_isr`, `leps_isr`, `pair_production_contraboost`, `pair_production_min_masses_sq`, `di_top_dileptonic`, `di_top_semileptonic`, `higgs_to_tautau` (with optional ISR recoil), and `gluino_pair_4jet`.

## Inside the Box: Five-Phase Introspection & 3D Visualization

RJR is deterministic: it minimizes invariant-mass objectives over combinatoric partitions and applies closed-form kinematic jigsaw rules to resolve invisible degrees of freedom. `hep_rjr::isr::trace` shares the exact same static-dispatch search loop as `jets_leps_isr` and exposes all five phases cleanly for diagnostics, teaching, and 3D visualizers:

| Phase | Struct | What is captured |
|---|---|---|
| Phase 0 | `Phase0Inputs` | Raw and `State::SetFourVector`-normalized lab 4-vectors (Cartesian + cylindrical `(pt, eta, phi, m)`), b-tag flags, and `MET` |
| Phase 1 | `Phase1SearchSpace` | Ranked outer `ISR`/`S` combinatoric candidates (up to $2^{N_{\text{jet}}} - 1$, bounded Top-K heap) with `outer_metric` ($M_T^2$), `inner_metric` ($M^2$), `delta_outer_from_winner`, all 14 reconstructed system 4-vectors & masses (`CM`, `ISR`, `S`, `I`, `Va`, `Vb`, `Ja`, `Jb`, `La`, `Lb`, `X1a`, `X1b`, `X2a`, `X2b`), optional inner `(lep_mask, sjet_mask)` trials, and `CandidateOverride` support |
| Phase 2 | `Phase2InvisibleSplit` | `SetMassInv` ($M_I$), `SetRapidityInv` ($p_{z,I}$), `MinMassesSqInv` branch (`BranchA`/`BranchB`/`BranchC`), intermediate boost vectors, and rest-frame split axis |
| Phase 3 | `Phase3FrameTree` | Full reconstructed decay tree (16 static frames plus dynamically assembled `SelfAssembling` nodes), parent/child adjacency, per-edge $(\vec{\beta}, \gamma)$ boost vectors, explicit raw vs `BSideIsA`-relabeled hemisphere mapping, and exact step-by-step LCA `four_vector_in(node, ref_node)` |
| Phase 4 | `Phase4Observables` | Complete `JetsLepsIsrOutput` and intermediate boost/perpendicular diagnostic vectors |

With `--features serde`, `EventTrace`, `EngineTrace`, `LabTree`, and `TreeSpec` serialize to JSON (`to_json_string` / `to_json_pretty`). `EventTrace` enables `serde_json/float_roundtrip` and encodes non-finite floats as `"NaN"`, `"Infinity"`, or `"-Infinity"` (while still accepting legacy `null` on deserialize), giving bit-exact JSON round-trips. Because the core crate has zero default OS or FFI dependencies, it compiles cleanly to `wasm32-unknown-unknown` for running live RJR directly in a web browser alongside Three.js / React 3D displays.

## Rust Quick Start

### Fast Zero-Allocation `JetsLeps_ISR` Solve, Five-Phase Trace, and Override

```rust
# fn main() -> Result<(), hep_rjr::RjrError> {
use hep_rjr::isr::{
    solve_traced, solve_with_override, CandidateOverride, EventInput, JetsLepsIsrOutput,
    JetsLepsIsrSolver, TraceOptions,
};

let input = EventInput::from_pt_eta_phi_m(
    &[220.0, 65.0, 45.0],
    &[0.3, -0.8, 0.9],
    &[0.1, 2.8, -2.5],
    &[12.0, 8.0, 6.0],
    &[32.0, 24.0],
    &[-0.4, 0.7],
    &[2.9, -2.3],
    &[0.10566, 0.10566],
    165.0,
    -2.9,
)?;

// Warm solver + output buffer: zero heap allocations per event via solve_into / solve_ref_into_opt.
let mut solver = JetsLepsIsrSolver::new();
solver.reserve(8, 4);
let mut out = JetsLepsIsrOutput::with_capacity(8, 4);
solver.solve_into(&input, &mut out)?;
assert!(out.all_finite());
println!("PTISR={:.2}, RISR={:.4}, Mperp={:.2}", out.pt_isr, out.r_isr, out.m_perp);

// Full five-phase trace (all 7 ISR/S candidates, boosts, and arbitrary-frame LCA queries).
let trace = solve_traced(&input, TraceOptions::new().with_inner_trials(true))?;
let s_id = trace.phase3_frame_tree.node_by_name("S").unwrap().id;
let s_in_s = trace.phase3_frame_tree.four_vector_in(s_id, s_id)?;
assert!(s_in_s.p() < 1e-10);

// Interactive "what-if" override: force a runner-up partition and re-solve Phases 2-4.
let runner_up = &trace.phase1_search.candidates[1];
let alt = solve_with_override(
    &input,
    CandidateOverride {
        isr_mask: runner_up.isr_mask,
        lep_mask: runner_up.best_lep_mask,
        sjet_mask: runner_up.best_sjet_mask,
    },
    TraceOptions::default(),
)?;
println!(
    "Runner-up PTISR={:.2}, Mperp={:.2}",
    alt.phase4_observables.output.pt_isr,
    alt.phase4_observables.output.m_perp,
);
# Ok(())
# }
```

### General Composable Tree, Custom Jigsaw Rules & `EngineWorkspace`

```rust
# fn main() -> Result<(), hep_rjr::RjrError> {
use hep_rjr::engine::{CombinatoricMetric, CombinatoricRuleContext, EventData, TreeBuilder};
use hep_rjr::{Charge, FourVector, Vec3};

#[derive(Debug)]
struct MinMassDiffSq;

impl CombinatoricMetric for MinMassDiffSq {
    fn n_partitions(&self) -> usize { 2 }
    fn n_objects(&self) -> usize { 2 }
    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
        let diff = ctx.object(0)?.m() - ctx.object(1)?.m();
        Some(diff * diff)
    }
}

let mut b = TreeBuilder::new("LAB");
let lab = b.lab_frame();
let x = b.add_decay_frame("X", lab)?;
let xa = b.add_decay_frame("Xa", x)?;
let xb = b.add_decay_frame("Xb", x)?;
let va = b.add_visible_frame("Va", xa)?;
let vb = b.add_visible_frame("Vb", xb)?;
let ia = b.add_invisible_frame("Ia", xa)?;
let ib = b.add_invisible_frame("Ib", xb)?;

let vis = b.add_combinatoric_group("VIS");
b.add_frame_to_group(vis, va)?;
b.add_frame_to_group(vis, vb)?;
b.set_min_elements(vis, va, 2, true)?;
b.set_min_elements(vis, vb, 2, true)?;

let inv = b.add_invisible_group("INV");
b.add_frame_to_group(inv, ia)?;
b.add_frame_to_group(inv, ib)?;
b.add_set_mass_inv_jigsaw("InvM", inv)?;
let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)?;
b.add_inv_visible_frame(eta, x, 0)?;
let cb = b.add_contra_boost_inv_jigsaw("CB", inv)?;
b.add_inv_visible_frame(cb, va, 0)?;
b.add_inv_visible_frame(cb, vb, 1)?;
b.add_inv_invisible_frame(cb, ia, 0)?;
b.add_inv_invisible_frame(cb, ib, 1)?;

let split = b.add_combinatoric_jigsaw("EqualMassSplit", vis, MinMassDiffSq)?;
b.add_comb_frame(split, va, 0)?;
b.add_comb_frame(split, vb, 1)?;
b.add_object_frame(split, va, 0)?;
b.add_object_frame(split, vb, 1)?;
b.set_comb_charge(split, 0, Charge::ZERO)?;
b.set_comb_charge(split, 1, Charge::ZERO)?;

let tree = b.build()?;
let mut ws = tree.new_workspace();
let mut ev = EventData::new();
ev.add_combinatoric_with_charge(vis, FourVector::from_pt_eta_phi_m(60.0, 0.3, 0.2, 5.0), Charge::new(2, 3))
    .add_combinatoric_with_charge(vis, FourVector::from_pt_eta_phi_m(55.0, -0.2, 0.6, 5.0), Charge::new(-2, 3))
    .add_combinatoric_with_charge(vis, FourVector::from_pt_eta_phi_m(58.0, 0.4, -2.5, 5.0), Charge::new(1, 3))
    .add_combinatoric_with_charge(vis, FourVector::from_pt_eta_phi_m(52.0, -0.4, -2.1, 5.0), Charge::new(-1, 3))
    .set_invisible_met(inv, Vec3::new(-40.0, 30.0, 0.0));

let solved = tree.analyze_with(&mut ws, &ev)?;
assert!((solved.mass(xa)? - solved.mass(xb)?).abs() < 1e-6);
assert!(tree.to_mermaid().starts_with("flowchart"));
# Ok(())
# }
```

### Toy Monte Carlo (`hep_rjr::gen`) + Canonical Topologies (`hep_rjr::topologies`)

```rust
# fn main() -> Result<(), hep_rjr::RjrError> {
use hep_rjr::gen::{EventMapping, GenTreeBuilder, MomentumSpec, SeededRng};
use hep_rjr::topologies;

// 1. Build a deterministic toy MC generator for X(600) -> Xa(250 -> Va + Ia(100)) + Xb(250 -> Vb + Ib(100)).
let mut gb = GenTreeBuilder::new("LAB");
let gx = gb.add_decay_frame("X", gb.lab_frame(), 600.0)?;
let gxa = gb.add_decay_frame("Xa", gx, 250.0)?;
let gxb = gb.add_decay_frame("Xb", gx, 250.0)?;
let gva = gb.add_visible_frame("Va", gxa, 20.0)?;
let gia = gb.add_invisible_frame("Ia", gxa, 100.0)?;
let gvb = gb.add_visible_frame("Vb", gxb, 20.0)?;
let gib = gb.add_invisible_frame("Ib", gxb, 100.0)?;
gb.set_lab_pt(MomentumSpec::Exponential { mean: 60.0 })?;
let gen_tree = gb.build()?;

// 2. Pair directly with a canonical RJR topology and typed handles.
let (reco_tree, h) = topologies::pair_production_contraboost(100.0, 100.0)?;
let mut mapping = EventMapping::new();
mapping
    .map_visible(gva, h.va)
    .map_visible(gvb, h.vb)
    .map_invisible(h.inv, &[gia, gib]);

let mut rng = SeededRng::new(42);
let mut ws = reco_tree.new_workspace();
let truth = gen_tree.generate(&mut rng)?;
let mapped = truth.to_event_data(&mapping)?;
let solved = reco_tree.analyze_with(&mut ws, &mapped.event)?;
assert!((solved.mass(h.xa)? - solved.mass(h.xb)?).abs() < 1e-6);
# Ok(())
# }
```

### Columnar Batch & Pure-Rust ROOT Integration (`--features root,rayon`)

```rust,no_run
# #[cfg(all(feature = "root", feature = "rayon"))]
# fn main() -> Result<(), hep_rjr::RjrError> {
use hep_rjr::root::read_ntuple_file;

let batch = read_ntuple_file("events.root", "Events")?;
let t0 = batch.solve_jets_leps_isr_par()?;
let t1 = batch.solve_leps_isr_par()?;
println!(
    "Reconstructed {} valid JetsLeps_ISR events and {} valid Leps_ISR events",
    t0.valid_count(),
    t1.valid_count(),
);
# Ok(())
# }
# #[cfg(not(all(feature = "root", feature = "rayon")))]
# fn main() {}
```

## Multiplicity Limits, Trial Cap & Cost Curve

To prevent integer bitmask overflow and runaway combinatoric runtimes on high-multiplicity events, Layer 2 enforces explicit multiplicity and trial-count bounds:

- `MAX_JETS = 20`
- `MAX_LEPTONS = 20`
- `DEFAULT_MAX_TRIALS = 16_777_216` ($2^{24}$), configurable via `JetsLepsIsrSolver::with_max_trials` / `set_max_trials` (and `TreeBuilder::set_max_combinatoric_trials` in Layer 1, which also offers `CombinatoricSearchMode::Beam { width }` for $N \ge 12$).

The exhaustive `JetsLeps_ISR` search evaluates $(3^{N_{\text{jet}}} - 2^{N_{\text{jet}}}) \cdot 2^{N_{\text{lep}}}$ inner combinations:

| $N_{\text{jet}}$ | $N_{\text{lep}}$ | Total inner trials $(3^{N_j} - 2^{N_j}) \cdot 2^{N_\ell}$ | Default cap ($2^{24} = 16{,}777{,}216$) |
|---:|---:|---:|---|
| 4 | 2 | 260 | Allowed |
| 6 | 2 | 2,660 | Allowed |
| 8 | 2 | 25,220 | Allowed |
| 10 | 2 | 232,100 | Allowed |
| 12 | 2 | 2,110,980 | Allowed |
| 14 | 2 | 19,066,220 | Exceeds default cap (`InvalidInput` unless raised) |
| 16 | 0 | 42,981,185 | Exceeds default cap |
| 20 | 4 | $5.58 \times 10^{10}$ | Exceeds default cap |

## `JetsLepsIsrOutput` vs. `LepsIsrOutput` & `all_finite()`

Both Layer 2 topologies reconstruct an ISR recoil system `CM -> ISR + S`, but several identically named observables follow the distinct conventions of their respective RestFrames trees:

| Field | `JetsLepsIsrOutput` (`JetsLeps_ISR`, `t = 0`) | `LepsIsrOutput` (`Leps_ISR`, `t = 1`) |
|---|---|---|
| `ISR` assignment | Combinatoric (`>= 1` jet in `ISR`; remaining jets + all leptons in `S`) | Fixed (sum of all jets in `ISR`; requires `Njet >= 1` and `Nlep >= 2`) |
| `pt_isr` | Wigner-free `S->GetTransverseFourVector(*CM).Vect().Mag()` | `S->GetFourVector(*CM).Vect().Pt()` (`vp_s_cm.vect().perp()`) |
| `b_side_is_a` | `M(Lb + Jb) > M(La + Ja)` in `LAB` | `M(Lb) > M(La)` in `LAB` |
| Hemisphere parent masses | `m_x2a`, `m_x2b` (always single-hemisphere `X2a`/`X2b`) | `m_pa`, `m_pb` (when `Nlep == 2`, `m_pa` stores `(X2a + X2b).M()`) |
| Hemisphere visible masses | `m_va`, `m_vb` (always single-hemisphere visible `a`/`b`) | `m_va`, `m_vb` (when `Nlep == 2`, `m_va` stores `(La + Lb).M()`) |
| `m_qv` / `gamma_v` | `sqrt((M(Ja+La)^2 + M(Jb+Lb)^2) / 2)`, denominator `m_s_cm0` | `sqrt((M(La)^2 + M(Lb)^2) / 2)`, denominator `m_s_s0` |

**Non-finite observables & `all_finite()`:** On degenerate physical kinematics (e.g., zero recoil momentum $|p_S(\text{CM})| = 0$, zero denominator mass, or slightly spacelike numerical sums matching upstream `RestFrames`), ratio and mass-scale fields — specifically `r_isr`, `r_isr_t`, `m_qv`, `gamma_v`, `gamma_t`, `gamma_t0`, `gamma_cm0`, `gamma_perp_cm0`, `m_a_ratio`, and `m_b_ratio` — can legitimately evaluate to `NaN` or `±inf`. Both `JetsLepsIsrOutput::all_finite()` and `LepsIsrOutput::all_finite()` check every floating-point field in one call.

## Cargo Features

| Feature | Default | Dependencies | Purpose |
|---|---:|---|---|
| *(none)* | yes | zero | Pure-Rust `lorentz`, `engine`, `isr`, `gen`, and `topologies` (including 5-phase trace, DOT/Mermaid, and `wasm32` support) |
| `columns` | no | `hep-columns` | Lossless `FourVector <-> Momentum` & `Vec3 <-> Transverse` conversions plus columnar `Particles<'_, F>` batch runners (`JetsLepsIsrColumns`, `LepsIsrColumns`, `BatchErrorPolicy`) |
| `root` | no | `hep-root`, `columns` | Pure-Rust ROOT TTree readers (`read_ntuple_file`, `read_ntuple_range`, `read_nanoaod_file`, `NanoAodSelection`) |
| `rayon` | no | `rayon` | Deterministic multi-threaded parallel batch execution (`LabTree::analyze_batch_par`, `solve_batch_par`, `solve_*_columns_par`) |
| `serde` | no | `serde`, `serde_json` (`float_roundtrip`) | Validated JSON serialization for `LabTree`, `TreeSpec`, `RuleRegistry`, `GenTree`, `EngineTrace`, and bit-exact `EventTrace` (`hep-rjr.trace.v1`) |

## Python Bindings (`hep-rjr`)

The standalone PyO3/maturin package under [`python/`](python/) exposes GIL-free columnar batches (zero-copy `float32`/`float64` NumPy, plus optional Awkward Array and PyArrow adapters), five-phase tracing/overrides, all 12 built-in jigsaws, custom Python jigsaw rules, `LabTree.analyze_batch`, canonical topologies with typed handles, deterministic `hep_rjr.gen` toy MC, and `hep-fig` diagnostic plots (including `resolution_profile` and `combinatoric_efficiency`):

```bash
pip install hep-rjr           # NumPy only
pip install "hep-rjr[plots]"  # With hep-fig >= 1.0 diagnostic plots
pip install "hep-rjr[all]"    # With Awkward Array, PyArrow, and hep-fig
```

```python
import awkward as ak
import hep_rjr
from hep_rjr import diagnostics as diag

# Columnar batch — pass Awkward record arrays (e.g. from CMS NanoAOD), PyArrow, or NumPy tuples
res = hep_rjr.jets_leps_isr(events.Jet, events.Lepton, events.PuppiMET, parallel=True)
print(res.valid, res.pt_isr, res.r_isr, res.m_perp, res.lephad_e_ratio)

# Single-event 5-phase trace directly from Awkward records (or tuples / dicts / NumPy)
trace = hep_rjr.trace_jets_leps_isr(events.Jet[0], events.Lepton[0], events.PuppiMET[0])
print(trace.summary())
alt = trace.select_candidate(1)

# Customizable hep-fig v1.0 diagnostic plots (returns live hep_fig.Figure builders)
fig = diag.isr_plateau(res, reference_ratio=0.90)
fig.save("isr_plateau.pdf")
diag.tree_diagram(hep_rjr.LabTree.jets_leps_isr(), out="tree.png")
```

See [`python/README.md`](python/README.md) for the full Python API reference and coordinate convention table, and [`examples/side_by_side/README.md`](examples/side_by_side/README.md) for complete side-by-side **Python**, **Rust**, and **C++ `RestFrames`** examples verified numerically against upstream `RestFrames v1.0.0`:

```bash
cargo run --example isr_recoil
cargo run --example custom_pair_contraboost
```

## Verification & Numerical Parity

- **Fixture oracle (`tests/golden_oracle.rs`, `tests/fixtures/golden_events.json`):** Verified offline against a curated 31-event `RestFrames v1.0.0` (ROOT `6.38.04`) fixture with recorded provenance:
  - **12 Cartesian events:** bit-identical (`0 ULP`) agreement on all tested algebraic observables (`PTCM`, `PzCM`, `PTISR`, `RISR`, `Mperp`, `gammaT`, `lephad_E_ratio`) and `<= 1e-14` rad (`<= 4.44e-16` rad measured) on angular observables (`dphiCMI`, `dphiMET_V`) against the oracle build that generated the fixture.
  - **19 cylindrical `(pt, eta, phi, m)` CMS events:** `<= 1e-7` agreement on `JetsLeps_ISR` and `Leps_ISR` observables (within `max(1e-6, 1e-7 * |want|)` on `Leps_ISR` macro observables and `1e-5` on single-electron hemisphere masses).
- **Cross-compiler FMA sensitivity:** Across C++ builds of `RestFrames`, compiler floating-point contraction flags (e.g., `-ffp-contract=off` vs default arm64/x86_64 FMA contraction) can shift ill-conditioned observables (`Mperp`, `gammaT`, `dphiCMI`) by `~1e-9`–`4e-8` relative between two builds of the exact same C++ source. Against the local `RestFrames v1.0.0` side-by-side build, Rust and Python agree to `<= 1e-9` relative on `Mperp`/`gammaT`/`dphiCMI` and `< 1e-13`–`< 1e-14` relative on the remaining observables.
- **Cross-layer `0 ULP` equivalence (`tests/engine_vs_isr.rs`):** Verifies bitwise (`0 ULP`) equality between Layer 1 (`engine::LabTree`) and Layer 2 (`hep_rjr::isr`) across all 31 `JetsLeps_ISR` golden events, synthetic stress cases (all three split branches, exact ties, 8j+4l `SelfAssembling`), non-winning candidate overrides, all 19 `Leps_ISR` golden events, and 300 seeded random `Leps_ISR` events (1–6 jets, 2–6 leptons).

```bash
# Offline unit, integration, and doc tests
cargo test --all-targets --locked --offline
cargo test --all-targets --all-features --locked --offline
cargo test --doc --all-features --locked --offline

# Pure-Rust ROOT ntuple benchmark & reference validator
cargo run --release --features root,rayon --example bench_ntuple -- \
    /path/to/events.root Events
```

## Known Differences from RestFrames

The following deliberate differences from upstream C++ `RestFrames v1.0.0` are tested and documented:

1. **`ContraBoostInv` / `CombinedCBInv` with massless visibles and zero invisible minimum mass:** When the lighter visible system is massless (`m_vis_min <= 0`) and both invisible minimum masses are zero (`minv1 == minv2 == 0`), upstream `ContraBoostInvJigsaw.cc:82` evaluates `M12 * (1 + 0/0)` (`NaN`), which `SetMassInvJigsaw` collapses to `0` and breaks $M(X_a) = M(X_b)$. `hep-rjr` returns `M12`, the continuous limit of the massive case.
2. **`MinMassDiffCombJigsaw` bug fixes:** Upstream `MinMassDiffCombJigsaw.cc:49,62` contains an unprojected transverse branch and a broken pairwise inner-loop index. `hep-rjr` implements the intended transverse projection and pairwise mass-difference sum cleanly for arbitrary `n_comb` / `n_mass`.
3. **Unified degenerate-case guards (`src/kernels.rs`):** Both Layer 1 and Layer 2 share identical finite/subluminal boost guards (`bmag.is_finite() && bmag < 1.0`), `clamp_nonneg` under square roots, `denom > 0` and `sum_ce > 0` checks in `MinMassesSqInv`, and zero-energy (`e == 0.0`) early returns in frame queries. Where upstream C++ can produce `NaN` on degenerate zero-energy or superluminal intermediate states, `hep-rjr` stays finite and consistent across both layers.
4. **Layer 2 ISR-recoil validation & strict Layer 1 builder/input checks:**
   - Layer 2 `jets_leps_isr` rejects empty-`S` events (`Njet_S == 0 && Nlep == 0`) and `leps_isr` rejects 0-jet events with `RjrError::InvalidInput` (and marks those rows `valid = false` in columnar and Python batch runners), preventing pathological `r_isr = 1.0` / `8e14` rows from silently entering signal regions. Layer 1 `LabTree::jets_leps_isr()` and `LabTree::leps_isr()` preserve raw `RestFrames` behavior.
   - Layer 1 requires every ungrouped `Visible` frame to be explicitly supplied via `EventData::set_visible` (still allowing `FourVector::ZERO` when an empty visible frame is intentional) and rejects `set_visible` on grouped or non-visible frames. `TreeBuilder::build` enforces upstream's 1-child `Lab` invariant and rejects zero/non-finite axes, empty groups, and orphan jigsaws; `LabTree` JSON deserialization runs the same structural validation via `TryFrom`.

## Upstream Quirks Reproduced on Purpose

To preserve bit-for-bit parity with `RestFrames v1.0.0`, four upstream quirks are intentionally reproduced and should **not** be "fixed":

1. **Self-comparison in `MinMassesCombJigsaw` (`MinMassesCombJigsaw.cc:185`):** The $O(N^3)$ hemisphere probe loop includes the `i == j` self-pair.
2. **No-op `SetVectM` in `SelfAssemblingRecoFrame` (`SelfAssemblingRecoFrame.cc:204`):** Preserves the exact upstream handling of empty/zero vectors during recursive assembly.
3. **2-D coplanarity test without `abs` in `MinMassesSqInv`:** Matches upstream's sign-sensitive check when deciding between 2-D rotation and 3-D Kabsch SVD for $N \ge 3$.
4. **Lone massless lepton `a`/`b` hemisphere tie noise:** When a single massless lepton populates one hemisphere, sub-ULP floating-point cancellation in `sqrt(E^2 - p^2)` decides `BSideIsA` in ~27% of such events, matching upstream `RestFrames`.

## Licensing & Third-Party Notices

`hep-rjr` is released under the MIT license ([`LICENSE`](LICENSE)). The vendored pure-safe IEEE-754 `f64` transcendental math kernels in `src/math/` derive from `rust-lang/libm 0.2.16` (musl libc and FreeBSD `msun` / Sun Microsystems FDLIBM); full copyright and permission notices are shipped in [`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES) in both the Rust crate and Python wheels.
