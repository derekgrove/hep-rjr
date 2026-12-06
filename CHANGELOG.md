# Changelog

All notable changes to `hep-rjr` (both the Rust crate and the Python package) are documented in this file.

## [0.2.0] - 2026-12-05

### Added
- **Optional `hep_rjr.diagnostics` plotting suite (`pip install "hep-rjr[plots]"`, powered by `hep-fig>=1.0`)**:
  - `tree_diagram`: `RestFrames::TreePlot`-inspired static decay-tree, group-membership, multiplicity/mass-constraint, and nested jigsaw execution-schedule schematic accepting `LabTree`, `TreeBuilder`, or `LabTree.topology()` dicts.
  - `isr_plateau`: 2D $R_{\text{ISR}}$ vs $p_T^{\text{ISR}}$ heatmap with 25–75% IQR band, bin-median profile, optional mass-ratio reference line, flexible 2D bin counts / explicit bin edges, and independent `profile_bins`.
  - `combinatoric_margin`: $\log_{10}(\Delta M_T^2 / M_{T,\text{winner}}^2)$ stratified by jet multiplicity (or custom `groups`) with shaded ambiguous threshold and automatic right-sidebar overflow for many groups.
  - `jigsaw_comparison`: overlaid distributions across competing rules (1D arrays or `(LabTree, events, frame)` specs) with stacked `Rule / Baseline` ratio pad and collision-free staggered reference callouts.
  - `correlation_matrix`: pure-NumPy Pearson / average-rank Spearman heatmap via `hep_fig.table2d` with block dividers and adaptive label/text scaling up to dense 20×20 matrices.
  - `boost_ladder`: per-edge Lorentz $\gamma$ or $|\vec{\beta}|$ distributions across `EventTrace` or `SolvedTree` sequences with extreme-boost alert bands.
  - `candidate_sensitivity`: 1×2 side-by-side $\Delta R_{\text{ISR}}$ and relative $\Delta M_\perp / M_\perp^{\text{win}}$ distributions via `trace.select_candidate(rank)` with per-panel binning and quiet-corner stats boxes.
  - `overview`: one-call 2×2 diagnostic dashboard supporting both traced and batch-only (`traces=None`) modes plus global or per-panel `bins` and `profile_bins`.
- **Fast Python introspection helpers**:
  - `LabTree.topology()` returning the full static frame/group/constraint/jigsaw/schedule graph dictionary.
  - O(1) zero-JSON `EventTrace` getters (`n_recorded_candidates`, `runner_up_margin`, `m_i`) for instant high-multiplicity diagnostics.
- **Side-by-side Rust, Python, and C++ `RestFrames` examples** under [`examples/side_by_side/`](examples/side_by_side/README.md) (`examples/isr_recoil.rs` and `examples/custom_pair_contraboost.rs`) numerically verified against upstream C++ `RestFrames v1.0.0` (ROOT `6.38.04`) to machine precision (`< 1e-10`–`< 1e-14` relative diff).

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
