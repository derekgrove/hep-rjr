# Changelog

All notable changes to `hep-rjr` (both the Rust crate and the Python package) are documented in this file.

## [Unreleased]

## [0.4.0] - 2026-12-29

### Added
- **`t = 0` (`JetsLeps_ISR`) S-frame energy observables & Python Cartesian collection flags:** Exposed `e_lep_lab`, `e_had_lab`, `e_l`, `e_j`, `e_l_boost_t`, and `e_j_boost_t` on `JetsLepsIsrOutput`, `JetsLepsIsrColumns`, and Python `jets_leps_isr`, plus `cartesian=True` / `cartesian_met=True` flags on Python ISR runners.

Internal simplification of the Rust core, the Python bindings and `hep_rjr.diagnostics`. Results on finite input are bit-identical to 0.3.0.

### Changed
- **Faster ISR solvers:** `jets_leps_isr` scans each hemisphere assignment and its mirror image once instead of twice (1.2x to 2.5x faster, growing with multiplicity). The parallel columnar runners solve runs of rows per task (about 1.9x faster).
- **Faster Python bindings:** batches of 100k events take 1.4x to 2x less time, and single events and `LabTree.analyze` several times less. Small parallel ISR batches (< 24 events) run sequentially to avoid Rayon scheduling overhead.
- **Stricter JSON deserialization:** `LabTree::from_json_str` and unpickling rebuild the tree with `TreeBuilder` and reject JSON whose stored states, dependencies or schedule do not follow from its frames, groups and jigsaws. `SolvedTree`, `GenTree`, `GeneratedEvent`, and `EventMapping` also validate frame IDs, bounds, acyclicity, kinematic constraints, and unique keys on load instead of allowing corrupt graphs to panic or hang.
- `NanoAodSelection` ranks an object with NaN `pt` first regardless of the sign of the NaN, so its event is reported as invalid instead of depending on the platform.
- `GenTreeBuilder::build` rejects a `sqrt_s` whose square overflows (above about 1.3e154). The limits on `pz` and Feynman-x were lost for such values.

### Fixed
- **Engine:**
  - Invisible jigsaws that depend on each other's frames made `TreeBuilder::build` overflow the stack; they are now an `InvalidConfiguration` error.
  - Beam search panicked when a partial assignment scored NaN, which happens for objects near the overflow threshold.
  - Minimum element counts whose sum exceeds `usize::MAX` panicked in debug builds and wrapped around in release builds.
- **ISR traces:** `Phase3FrameTree::four_vector_in` panicked or did not return for a deserialized trace with a broken or cyclic parent chain; it now returns `UnknownFrame`.
- **Kinematics:**
  - A NaN or minus infinite mass in `(pt, eta, phi, m)` input became an object with zero energy, and its event was solved with wrong observables. `FourVector::from_pt_eta_phi_m` now gives a NaN energy, so the event is rejected like any other with non-finite input.
  - `phi_mpi_pi` did not return for very large angles.
- **Generator:** `set_pp_invariant_mass` panicked if the daughter masses add up to `sqrt_s` within rounding.
- **Python input:**
  - Misaligned NumPy arrays, such as fields of packed structured arrays, were read from the wrong memory. They are now copied first.
  - `ak.Array([])` as a collection, and an empty `mask` or `jet_is_btag` for a batch without events, raised `TypeError`.
  - Using one `EngineWorkspace` from several threads at once raised `PanicException`; it is now a `RuntimeError`. The type stub no longer declares a constructor for it.
- **`hep_rjr.diagnostics`:**
  - Missing `valid` flags (masked NumPy, NaN, Arrow integer nulls) counted as valid, and the `valid` flags of per-event results were ignored.
  - `combinatoric_margin` raised `OverflowError` or lost its ties for extreme axis ranges, and `jigsaw_comparison` returned a figure that could not be rendered if its automatic range overflowed.
  - `overview` leaked a `RuntimeWarning` for empty angular histograms, and raised `TypeError` instead of `ValueError` for unknown `bins` keys of mixed types.
  - `tree_diagram` drew overlapping or cut-off boxes for trees with about 20 or more frames per level.

## [0.3.0] - 2026-12-09

### Breaking Changes (Pre-1.0 API Hardening)
- **Encapsulated engine internals & `#[non_exhaustive]`:** Internal engine types (`Jigsaw`, `State`, `StateStore`, `FrameSpec`) are now `pub(crate)`, replaced by read-only inspection views (`FrameInfo`, `JigsawInfo`) on `LabTree`. Public engine enums and trace structs are marked `#[non_exhaustive]`.
- **Strict ungrouped visible-frame validation in Layer 1:** Every ungrouped `Visible` frame must be explicitly provided via `EventData::set_visible` (still allowing `FourVector::ZERO` when deliberately empty); calling `set_visible` on a grouped or non-visible frame now returns `RjrError::InvalidInput`. `TreeBuilder::build` enforces upstream's single-child `Lab` invariant and rejects zero/non-finite axes, empty groups, orphan jigsaws, and oversized jigsaw slot counts (`> MAX_JIGSAW_SLOTS`).
- **Layer 2 empty-`S` and 0-jet ISR-recoil validation:** `isr::jets_leps_isr::solve` / `solve_traced` now return `RjrError::InvalidInput` when the winning partition assigns zero visible objects to `S` (`Njet_S == 0 && Nlep == 0`), and `isr::leps_isr::solve` rejects 0-jet events. Columnar and Python batch runners mark those rows `valid = false` instead of emitting pathological `r_isr = 1.0` / `8e14` values. Layer 1 `LabTree::jets_leps_isr()` and `LabTree::leps_isr()` retain raw `RestFrames` behavior.
- **Typed Python exceptions:** Unknown frame/group/jigsaw lookups now raise `UnknownIdError(RjrValueError, KeyError)`, I/O failures raise `OSError`, and other physics/input/config errors raise `RjrValueError(ValueError)` (backwards compatible with `except ValueError:`).
- **Optional ecosystem dependency upgrades:** Bumped optional `hep-columns` from `1.1` to `3.0` and `hep-root` from `0.4` to `0.8` (aligned on `hep-root 0.8` with zero duplicate dependencies in `cargo tree -d`, bringing `hep-root 0.5–0.8` parser hardening and `Error::EntryOutOfRange` bounds checks).

### Added
- **100%-general custom jigsaw rules (Rust & Python):**
  - Rust `InvisibleRule` trait (`uses_mass_frames`, `depends_on_child_minimum_masses` wired into transitive scheduling, `minimum_mass`, `solve`) with bounds-checked `InvisibleRuleContext` and cross-group `add_inv_dependency_frame`.
  - Rust `CombinatoricMetric` trait (`evaluate`) plus full-algorithm `CombinatoricRule::solve` (`CombinatoricSolveContext` exposing elements, constraints, and `try_assignment`) for custom non-exhaustive search algorithms, with optional named-rule JSON deserialization via `RuleRegistry`.
  - Python callable registration via `TreeBuilder.add_invisible_jigsaw` and `TreeBuilder.add_combinatoric_jigsaw` (supporting both `evaluate` and `solve` callbacks).
- **All 5 remaining RestFrames v1.0.0 built-in jigsaws** (completing all 12 built-ins as first-class `JigsawKind` variants with full `serde` & Python support):
  - `MinMassDiffInvJigsaw`, `MaxProbBreitWignerInvJigsaw`, `MinMassChi2CombJigsaw`, `MinMassDiffCombJigsaw` (fixing upstream's transverse projection & pairwise loop bugs), and `MaxProbBreitWignerCombJigsaw`.
- **Rational electric charges (`Charge` / `RFCharge`):** Reduced `Charge { num: i32, den: u32 }` with `From<i32>` ergonomics across frames, states, `EventData`, combinatoric constraints, and Python bindings.
- **Deterministic zero-dependency RestFrames Generator Frames (`hep_rjr::gen` & `hep_rjr.gen`):** `SeededRng` (`Xoshiro256++` + vendored `libm`), `MomentumSpec`, `GenTreeBuilder`, `GenTree` (`LabGen`, `PpLabGen`, 2-body helicity & $N$-body Raubold-Lynch `DecayGen`, truncated relativistic Breit-Wigner `ResonanceGen`, `VisibleGen`, `InvisibleGen`), and `EventMapping` -> `MappedEvent` truth-matching bridge into `LabTree`.
- **Canonical topology library (`hep_rjr::topologies` & Python module/static factories):** `pair_production_contraboost`, `pair_production_min_masses_sq`, `di_top_dileptonic`, `di_top_semileptonic`, `higgs_to_tautau`, `gluino_pair_4jet`, plus `jets_leps_isr_with_handles` and `leps_isr_with_handles` with typed handle structs.
- **High-throughput general engine & scalable combinatorics:**
  - `EngineWorkspace` + `LabTree::analyze_with` + serial/Rayon `LabTree::analyze_batch` / `analyze_batch_lenient` / `analyze_batch_par` / `analyze_batch_par_lenient` (and GIL-free Python `LabTree.analyze_batch(...)` accepting Awkward, NumPy, and PyArrow columns).
  - Per-object `u64` tag bitmasks (`add_combinatoric_with_tag`, `set_comb_required_tags`, `set_comb_forbidden_tags`), `CombinatoricSearchMode::Beam { width }`, and configurable `set_max_combinatoric_trials` / `max_trials`.
  - Remaining `RestFrame` queries on `SolvedTree` (`transverse_mass`, `transverse_momentum`, `delta_phi_invisible`, `depth`, `frame_depth`, `frame_at_depth`, `sibling_frame`, `descendant_frames`, `visible_descendants`, `invisible_descendants`, `sum_visible_momentum`, `sum_invisible_momentum`).
- **Native tree visualization, serialization & diagnostics:**
  - `LabTree::to_dot()`, `LabTree::to_mermaid()`, `SolvedTree::to_dot()`, `LabTree::summary()`, `TreeSpec` JSON import/export (`to_spec_json` / `from_spec_json`), and Python `LabTree` pickling + JSON serialization.
  - `JetsLepsIsrOutput::all_finite()` and `LepsIsrOutput::all_finite()`, zero-alloc `solve_into` / `solve_ref_into_opt`, reusable Python `JetsLepsIsrSolver` / `LepsIsrSolver`, and Python `EventData` + `mask` / `cartesian_met` / `on_error` / `max_trials` batch controls.
  - New `hep_rjr.diagnostics` builders: `resolution_profile` (truth-vs-reco median/IQR/68% bias & spread) and `combinatoric_efficiency` (Clopper-Pearson and Wilson binomial intervals).
- **CI, packaging & legal notices:** Added `.github/workflows/ci.yml` (Linux/macOS, MSRV 1.88 & stable, `fmt`, `clippy`, default/all features, `wasm32-unknown-unknown`, Python tests), hardened `.github/workflows/release.yml` (`main`-ancestry check, no `skip-existing` on real tags), added `THIRD-PARTY-NOTICES` (musl + Sun FDLIBM / `libm 0.2.16`) shipped in crate & wheels, and recorded oracle provenance in `tests/fixtures/golden_events.json`.

### Fixed
- **Nested `SelfAssembling` frames:** Replaced single `skip_self_assembly` boolean with per-frame `assembled: &mut [bool]` (mirroring `SelfAssemblingRecoFrame::m_NewEvent`), fixing double-assembly zeroing of nested leaves and pinning C++ `RestFrames v1.0.0` leaf energies.
- **Unified Layer 1 & Layer 2 physics kernels (`src/kernels.rs`) & unified ISR search loop:** Eliminated cross-layer zero-MET `NaN` vs `0` discrepancies and deduplicated `jets_leps_isr` / `trace` search loops via static-dispatch `SearchVisitor`; verified `0 ULP` cross-layer parity on both `JetsLeps_ISR` and `Leps_ISR` (19 golden + 300 random events).
- **True zero-allocation ISR hot path:** Eliminated scratch allocations (`path_from_lab` on stack, `mem::take` instead of cloning, `solve_into` / `solve_ref_into_opt`), verified by a counting global allocator test.
- **Bounded combinatoric work & Top-K trace heap:** Enforced total trial budget `(3^nj - 2^nj) * 2^nl <= max_trials` (default `2^24`) and bounded Top-K candidate tracking in `trace.rs` without eager `2^nj` allocation.
- **Bit-exact Trace JSON round-trip & override bookkeeping:** Enabled `serde_json/float_roundtrip`, serialized non-finite floats as `"NaN"`/`"Infinity"`/`"-Infinity"` (still parsing legacy `null`), fixed `tied_with_winner` and overridden inner-partition recording, looked up candidates by `rank` in Python, and preserved `TraceOptions` across re-solves.
- **Deterministic batch errors with event indices:** Serial and Rayon batch runners across Layer 1, Layer 2, `columns`, and Python now report the lowest failing event index via `RjrError::in_event(ev)` and offer lenient / `BatchErrorPolicy::MarkInvalid` / `on_error="invalid"` modes.
- **Nested jigsaw error propagation & trace linking:** Propagated non-viability errors immediately, preserved the real failing nested jigsaw error when all outer trials fail, and linked nested trace records with `outer_trial_code`.
- **Validated `LabTree` deserialization:** Deserializing malformed `LabTree` JSON via `#[serde(try_from)]` now returns an error instead of panicking on out-of-range IDs.
- **Python input handling & stub sync:** Fixed `_is_awkward` / `_is_arrow` to accept Coffea `NanoEvents` & `vector` subclasses (`isinstance` via `sys.modules`), fixed `_align_jagged` sliced/derived buffer lengths, rejected PyArrow struct/field nulls and NumPy masked arrays, fixed zero-width regular array `ZeroDivisionError`, fixed `solve_jets_leps_isr(cartesian=True, met_phi=...)`, resolved visible charge keys by `FrameId`, accepted arbitrary `Mapping` inputs, updated `pyproject.toml` OS classifiers & `numpy>=1.26`, and added runtime-vs-stub consistency checks.
- **Diagnostics suite (`diagnostics.py`):** Fixed truncated `isr_plateau` median/IQR stats, `boost_ladder` log-y floor & dropped-edge annotation, unified `_fraction_hist` denominator + under/overflow notes, `np.abs(dphi_met_v)`, `jigsaw_comparison` NumPy edges & `bins < 1`, unified bin-spec parsing, `overview` without `m_perp`/`gamma_t`, rank-based fast Spearman, `tree_diagram` 2-letter subscripts, brace-safe `_truncate_label`, `hep-fig` version check, cached `observables()`, and `diagnostics.pyi` sync.
- **Columns, ROOT & math polish:** Implemented bitwise `PartialEq` on column tables, macro-generated `NtupleRjrReference::has_any()`, non-fatal optional reference decoding (`reference_error`) + `I8`/`U8`/`Bool` support, fallible `NtupleEventBatch` views, configurable `NanoAodSelection` with `MAX_JETS` guard, real failing validation in `examples/bench_ntuple.rs`, removed platform `sin`/`cos` from `examples/isr_recoil.rs`, fixed `cargo fmt`, fixed `src/math/mod.rs` doc typo, and added seeded differential tests against `libm 0.2.16`.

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
- **Side-by-side Rust, Python, and C++ `RestFrames` examples** under [`examples/side_by_side/`](examples/side_by_side/README.md) (`examples/isr_recoil.rs` and `examples/custom_pair_contraboost.rs`) numerically verified against upstream C++ `RestFrames v1.0.0` (ROOT `6.38.04`): `< 1e-13`–`< 1e-14` relative diff on well-conditioned observables and `<= 1e-9` relative on `Mperp`, `gammaT`, and `dphi_CM_I` (where compiler FMA contraction flags shift C++ builds of the same source by `2e-9`–`4e-8`).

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
  - Reusable-workspace `JetsLeps_ISR` and `Leps_ISR` solvers (for `CM -> ISR + S` compressed-spectrum topologies) with Rayon parallel batching.
  - Five-phase `EventTrace` (`schema: "hep-rjr.trace.v1"`) capturing inputs, ranked combinatoric search candidates & metrics, invisible split internals, complete rest-frame tree with per-edge boosts and LCA queries, and observables, plus interactive `CandidateOverride` / `select_candidate` re-evaluation and JSON serialization (`--features serde`).
- **Ecosystem integrations**: optional `columns` (`hep-columns`), `root` (`hep-root`, including CMS NanoAOD branch schema support), `rayon`, and `serde` Cargo features, plus `examples/bench_ntuple.rs`.
- **Python package (`hep-rjr` on PyPI, `import hep_rjr`)**:
  - GIL-free columnar batch runners (`jets_leps_isr`, `leps_isr`) with zero-copy `float32`/`float64` NumPy borrowing and optional Awkward Array & PyArrow interop.
  - Single-event ergonomic API accepting Awkward records/arrays, 2D NumPy arrays, dicts, or tuples (`jets_leps_isr_event`, `trace_jets_leps_isr`, `override_jets_leps_isr`, `EventTrace.select_candidate`, `EventTrace.override`, `EventTrace.edge_boost`, `EventTrace.summary`).
  - Full Python exposure of `TreeBuilder`, `LabTree`, `SolvedTree`, `FourVector`, and `Vec3`, with PEP 561 type stubs (`__init__.pyi` + `py.typed`).
- **Offline verification suite**: curated 31-event deterministic `RestFrames` reference fixture (`tests/fixtures/golden_events.json`), cross-layer `engine::LabTree` vs `hep_rjr::isr` `0 ULP` equivalence tests, and full Rust & Python unit/integration test suites.
