# Changelog

All notable changes to `hep-rjr` (both the Rust crate and the Python package) are documented in this file.

## [0.1.1] - 2026-12-05

### Changed
- Added an unofficial `RestFrames` reimplementation disclaimer at the top of `README.md`, `python/README.md`, and crate-level rustdoc (`src/lib.rs`).
- Clarified ISR-recoil physics terminology across documentation and docstrings (replacing `"compressed-ISR"` and internal tree-index labels with explicit `JetsLeps_ISR` / `Leps_ISR` ISR-recoil descriptions).

## [0.1.0] - 2026-12-05

### Added
- **Pure-safe Rust RJR core (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`)** with zero default dependencies, vendored IEEE-754 `libm` transcendental kernels for cross-platform bit-for-bit determinism (Linux & macOS), and `wasm32` compatibility.
- **Layer 1 — General composable RJR / `RestFrames` graph engine (`hep_rjr::engine`)**:
  - `Lab`, `Decay`, `Visible`, `Invisible`, and dynamic `SelfAssembling` frames ($O(N^3)$ hemisphere clustering and disassembled-then-assembled passes).
  - `CombinatoricGroup` and `InvisibleGroup` with exact dependency-state collapse and automatic unknown resolution.
  - Standard jigsaws: `SetMassInvJigsaw`, `SetRapidityInvJigsaw`, `MinMassesSqInvJigsaw` ($N=2$ closed form with degenerate guards + $N \ge 3$ 2D/3D Kabsch SVD & Newton-Raphson `GetPScale`), `ContraBoostInvJigsaw`, `CombinedCBInvJigsaw`, `MinMassesSqCombJigsaw` (3D, transverse, charge constraints), and `MinMassesCombJigsaw` ($O(N^3)$ hemisphere + $1/\text{GetP}$ fallback).
  - Step-by-step lowest-common-ancestor (LCA) arbitrary-frame queries (`four_vector_in`), per-edge $(\vec{\beta}, \gamma)$ boost queries, Wigner-free transverse projections, `analyze_traced`, `analyze_with_override`, and prebuilt `LabTree::jets_leps_isr()` / `LabTree::leps_isr()` factories.
- **Layer 2 — Fast ISR-recoil solvers & 5-phase introspection (`hep_rjr::isr`)**:
  - Zero-allocation `JetsLeps_ISR` and `Leps_ISR` solvers (for `CM -> ISR + S` compressed-spectrum topologies) with Rayon parallel batching.
  - Five-phase `EventTrace` (`schema: "hep-rjr.trace.v1"`) capturing inputs, ranked combinatoric search candidates & metrics, invisible split internals, complete rest-frame tree with per-edge boosts and LCA queries, and observables, plus interactive `CandidateOverride` / `select_candidate` re-evaluation and JSON serialization (`--features serde`).
- **Ecosystem integrations**: optional `columns` (`hep-columns`), `root` (`hep-root`, including CMS NanoAOD branch schema support), `rayon`, and `serde` Cargo features, plus `examples/bench_ntuple.rs`.
- **Python package (`hep-rjr` on PyPI, `import hep_rjr`)**:
  - GIL-free columnar batch runners (`jets_leps_isr`, `leps_isr`) with zero-copy `float32`/`float64` NumPy borrowing and optional Awkward Array & PyArrow interop.
  - Single-event ergonomic API accepting Awkward records/arrays, 2D NumPy arrays, dicts, or tuples (`jets_leps_isr_event`, `trace_jets_leps_isr`, `override_jets_leps_isr`, `EventTrace.select_candidate`, `EventTrace.override`, `EventTrace.edge_boost`, `EventTrace.summary`).
  - Full Python exposure of `TreeBuilder`, `LabTree`, `SolvedTree`, `FourVector`, and `Vec3`, with PEP 561 type stubs (`__init__.pyi` + `py.typed`).
- **Offline verification suite**: curated 31-event deterministic `RestFrames` reference fixture (`tests/fixtures/golden_events.json`), cross-layer `engine::LabTree` vs `hep_rjr::isr` `0 ULP` equivalence tests, and full Rust & Python unit/integration test suites.
