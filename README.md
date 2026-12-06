# hep-rjr

> **Disclaimer:** `hep-rjr` is an independent, unofficial reimplementation of Recursive Jigsaw Reconstruction (RJR) built on a pure-Rust backend with a Python API, inspired by [RestFrames](http://restframes.com/) (C. Rogan, [arXiv:1607.08307](https://arxiv.org/abs/1607.08307), [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)). It is not affiliated with or endorsed by the official RestFrames project.

Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR) in pure safe Rust (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`), numerically matching C++ `RestFrames` without ROOT.

All floating-point kinematics run in 64 bits (`f64`) using vendored IEEE-754 `libm` transcendental kernels, giving cross-platform bit-for-bit (`0 ULP`) reproducibility across Linux and macOS with zero default dependencies.

Minimum Rust version: `1.88` (edition `2021`). MIT licensed.

## Two-Layer Architecture

`hep-rjr` separates general decay-tree reconstruction from specialized high-throughput solvers for Initial-State Radiation (ISR) recoil topologies while enforcing bit-for-bit equivalence between the two layers:

1. **Layer 1 — General Composable Engine (`hep_rjr::engine`)**
   A full pure-Rust implementation of the `RestFrames` graph model supporting arbitrary user-defined decay topologies:
   - **Frames**: `Lab`, `Decay`, `Visible`, `Invisible`, and dynamic `SelfAssembling` frames (including $O(N^3)$ probe-pair hemisphere clustering, heavier-child-first ordering, and disassembled-then-assembled reconstruction passes).
   - **Groups**: `CombinatoricGroup` (arbitrary `min_elements` and `exclusive` constraints) and `InvisibleGroup` with automatic unknown resolution and dependency-state collapse.
   - **Jigsaws**: `SetMassInvJigsaw`, `SetRapidityInvJigsaw` (configurable boost axis), `MinMassesSqInvJigsaw` ($N = 2$ closed form with degenerate guards plus $N \ge 3$ 2D/3D Kabsch SVD and Newton-Raphson `GetPScale`), `ContraBoostInvJigsaw`, `CombinedCBInvJigsaw`, `MinMassesSqCombJigsaw` (3D, transverse projection, and charge constraints), and `MinMassesCombJigsaw` ($O(N^3)$ hemisphere mode and $1/\text{GetP}$ fallback).
   - **Scheduling & Frame Transport**: Automatic dependency analysis and cycle-breaking nested jigsaw execution, exact `State::SetFourVector` mass clamping, step-by-step lowest-common-ancestor (LCA) boost chains (`four_vector_in`), per-edge $(\vec{\beta}, \gamma)$ boost vectors, Wigner-free `transverse_four_vector`, decay angles, full tracing (`analyze_traced`), and interactive overrides (`analyze_with_override`).
   - **Prebuilt Factories**: `LabTree::jets_leps_isr()` and `LabTree::leps_isr()`.

2. **Layer 2 — Fast ISR-Recoil Solvers & Five-Phase Introspection (`hep_rjr::isr`)**
   Zero-allocation hot-path solvers for the ISR-recoil decay topologies (`CM -> ISR + S`, commonly used for compressed mass spectra; [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)):
   - `jets_leps_isr`: jet + lepton + MET ISR-recoil topology computing `PTISR`, `RISR`, `Mperp`, `gammaT`, `PTCM`, `PzCM`, `dphiCMI`, `dphiMET_V`, `lephad_e_ratio`, `MS`, `MX2a/b`, `MVa/b`, `MJa/b`, `MLa/b`, decay angles, hemisphere object indices, and b-tag multiplicities.
   - `leps_isr`: leptonic ISR-recoil topology (all jets assigned to the `ISR` recoil frame; leptons partitioned between hemispheres $a$ and $b$ of `S`).
   - `trace`: captures the entire `JetsLeps_ISR` reconstruction in a five-phase, serde-serializable `EventTrace` (`schema: "hep-rjr.trace.v1"`) with `CandidateOverride` re-evaluation.

## Inside the Box: Five-Phase Introspection & 3D Visualization

RJR is deterministic: it minimizes invariant-mass objectives over combinatoric partitions and applies closed-form kinematic jigsaw rules to resolve invisible degrees of freedom. `hep_rjr::isr::trace` exposes all five phases cleanly for diagnostics, teaching, and 3D event/phase visualizers:

| Phase | Struct | What is captured |
|---|---|---|
| Phase 0 | `Phase0Inputs` | Raw and `State::SetFourVector`-normalized lab 4-vectors (Cartesian + cylindrical `(pt, eta, phi, m)`), b-tag flags, and `MET` |
| Phase 1 | `Phase1SearchSpace` | Ranked outer `ISR`/`S` combinatoric candidates ($2^{N_{\text{jet}}} - 1$ partitions) with `outer_metric` ($M_T^2$), `inner_metric` ($M^2$), `delta_outer_from_winner`, all 14 reconstructed system 4-vectors & masses (`CM`, `ISR`, `S`, `I`, `Va`, `Vb`, `Ja`, `Jb`, `La`, `Lb`, `X1a`, `X1b`, `X2a`, `X2b`), plus optional inner `(lep_mask, sjet_mask)` trials and `CandidateOverride` support |
| Phase 2 | `Phase2InvisibleSplit` | `SetMassInv` ($M_I$), `SetRapidityInv` ($p_{z,I}$), `MinMassesSqInv` branch (`BranchA`/`BranchB`/`BranchC`), intermediate boost vectors, and rest-frame split axis |
| Phase 3 | `Phase3FrameTree` | Full reconstructed decay tree (16 static frames plus dynamically assembled `SelfAssembling` nodes), parent/child adjacency, per-edge $(\vec{\beta}, \gamma)$ boost vectors, explicit raw vs `BSideIsA`-relabeled hemisphere mapping, and exact step-by-step LCA `four_vector_in(node, ref_node)` |
| Phase 4 | `Phase4Observables` | Complete `JetsLepsIsrOutput` and intermediate boost/perpendicular diagnostic vectors |

With `--features serde`, both `EventTrace` and `EngineTrace` serialize directly to JSON (`to_json_string` / `to_json_pretty`). Because the core crate has zero default OS or FFI dependencies, it compiles cleanly to `wasm32-unknown-unknown` for running live RJR directly in a web browser alongside Three.js / React 3D displays.

## Rust Quick Start

### Fast `JetsLeps_ISR` Solve, Five-Phase Trace, and Candidate Override

```rust
# fn main() -> Result<(), hep_rjr::RjrError> {
use hep_rjr::isr::{
    jets_leps_isr, solve_traced, solve_with_override, CandidateOverride, EventInput, TraceOptions,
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

// Fast zero-allocation solver (reusable via JetsLepsIsrSolver for event loops).
let out = jets_leps_isr::solve(&input)?;
println!("PTISR={:.2}, RISR={:.4}, Mperp={:.2}", out.pt_isr, out.r_isr, out.m_perp);

// Full five-phase trace (all 7 ISR/S candidates, boosts, and arbitrary-frame LCA queries).
let trace = solve_traced(
    &input,
    TraceOptions {
        include_inner_trials: true,
        max_outer_candidates: None,
    },
)?;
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

### General Composable RJR Tree (`hep_rjr::engine`)

```rust
# fn main() -> Result<(), hep_rjr::RjrError> {
use hep_rjr::engine::{EventData, TreeBuilder};
use hep_rjr::{FourVector, Vec3};

let mut b = TreeBuilder::new("LAB");
let lab = b.lab_frame();
let x = b.add_decay_frame("X", lab)?;
let xa = b.add_decay_frame("Xa", x)?;
let xb = b.add_decay_frame("Xb", x)?;
let va = b.add_visible_frame("Va", xa)?;
let vb = b.add_visible_frame("Vb", xb)?;
let ia = b.add_invisible_frame("Ia", xa)?;
let ib = b.add_invisible_frame("Ib", xb)?;
b.set_invisible_min_mass(ia, 10.0)?;
b.set_invisible_min_mass(ib, 10.0)?;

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

let tree = b.build()?;
let mut ev = EventData::new();
ev.set_visible(va, FourVector::from_pt_eta_phi_m(90.0, 0.4, 0.3, 25.0))
    .set_visible(vb, FourVector::from_pt_eta_phi_m(85.0, -0.5, -2.4, 30.0))
    .set_invisible_met(inv, Vec3::new(-50.0, 40.0, 0.0));

let solved = tree.analyze(&ev)?;
let m_xa = solved.mass(xa)?;
let m_xb = solved.mass(xb)?;
let (_beta_xa, gamma_xa) = solved.edge_boost(xa)?;
let va_in_xa = solved.four_vector_in(va, xa)?;
println!(
    "M(Xa)={m_xa:.2}, M(Xb)={m_xb:.2}, gamma(Xa)={gamma_xa:.3}, |p(Va in Xa)|={:.2}",
    va_in_xa.p(),
);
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

## Cargo Features

| Feature | Default | Dependencies | Purpose |
|---|---:|---|---|
| *(none)* | yes | zero | Pure-Rust `lorentz`, `engine`, and `isr` (including 5-phase trace & overrides; `wasm32`-ready) |
| `columns` | no | `hep-columns` | Lossless `FourVector <-> Momentum` & `Vec3 <-> Transverse` conversions plus columnar `Particles<'_, F>` batch runners (`JetsLepsIsrColumns`, `LepsIsrColumns`) |
| `root` | no | `hep-root`, `columns` | Pure-Rust ROOT TTree readers (`read_ntuple_file`, `read_ntuple_range`, `read_nanoaod_file`) |
| `rayon` | no | `rayon` | Deterministic multi-threaded parallel batch execution (`solve_batch_par`, `solve_*_columns_par`) |
| `serde` | no | `serde`, `serde_json` | JSON serialization for traces, frames, boosts, candidates, and outputs (`hep-rjr.trace.v1`) |

## Python Bindings (`hep-rjr`)

The standalone PyO3/maturin package under [`python/`](python/) exposes GIL-free columnar batches (zero-copy `float32`/`float64` NumPy, plus optional Awkward Array and PyArrow adapters), five-phase tracing/overrides, and the general `TreeBuilder` / `LabTree` / `SolvedTree` engine:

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
s_in_s = trace.four_vector_in("S", "S")
beta_s, gamma_s = trace.edge_boost("S")
payload = trace.to_json(pretty=True)

# Interactive "what-if" flip to the runner-up combinatoric partition in one call
alt = trace.select_candidate(1)
print(alt.observables().pt_isr, alt.observables().m_perp)

# Customizable hep-fig v1.0 diagnostic plots (returns live hep_fig.Figure builders)
fig = diag.isr_plateau(res, reference_ratio=0.90)
fig.save("isr_plateau.pdf")             # or .png / .svg, or display inline in Jupyter
diag.tree_diagram(hep_rjr.LabTree.jets_leps_isr(), out="tree.png")

# General composable tree
tree = hep_rjr.LabTree.jets_leps_isr()
```

See [`python/README.md`](python/README.md) for the full Python API reference, and [`examples/side_by_side/README.md`](examples/side_by_side/README.md) for complete side-by-side **Python**, **Rust**, and **C++ `RestFrames`** examples verified numerically against upstream `RestFrames v1.0.0`:

```bash
# Runnable Rust examples (also mirrored in Python and C++ RestFrames)
cargo run --example isr_recoil
cargo run --example custom_pair_contraboost
```

## Verification & Testing

- **Bit-exact `RestFrames` parity**: Cross-checked offline against a curated 31-event reference fixture (`tests/fixtures/golden_events.json`) spanning 1–10 jets, 2–5 leptons, exact equal-mass ties, sub-$10^{-13}$ GeV near-tie hemisphere relabelings, and `SelfAssembling` subtrees, achieving `0 ULP` agreement on algebraic observables and `<= 4.4e-16` rad on angles.
- **Cross-layer equivalence**: `tests/engine_vs_isr.rs` verifies bitwise (`0 ULP`) agreement between the general composable `engine::LabTree` and the specialized `hep_rjr::isr` fast-path solvers (`JetsLeps_ISR`, `Leps_ISR`) across all golden events, synthetic stress cases, and non-winning candidate overrides.

```bash
# Offline unit, integration, and doc tests
cargo test --all-targets --locked
cargo test --all-targets --all-features --locked
cargo test --doc --all-features --locked

# Pure-Rust ROOT ntuple benchmark & reference validator
cargo run --release --features root,rayon --example bench_ntuple -- \
    /path/to/events.root Events
```
