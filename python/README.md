# hep-rjr (Python)

> **Disclaimer:** `hep-rjr` is an independent, unofficial reimplementation of Recursive Jigsaw
> Reconstruction (RJR) built on a pure-Rust backend with a Python API, inspired by
> [RestFrames](http://restframes.com/) (C. Rogan,
> [arXiv:1607.08307](https://arxiv.org/abs/1607.08307),
> [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)). It is not affiliated with or endorsed by
> the official RestFrames project.

Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR) in pure Rust, numerically
matching C++ `RestFrames v1.0.0` without ROOT, with zero-copy Python bindings for **NumPy**,
**Awkward Array** (including Coffea `NanoEvents` and `vector` behavior subclasses), and **PyArrow**.

- **One-liner ISR-recoil columnar batches:** Pass Awkward record arrays (`jets`, `leptons`, `met`),
  PyArrow `ListArray`/`LargeListArray`, or raw NumPy `(offsets, pt, eta, phi, m)` tuples directly to
  `jets_leps_isr(...)` and `leps_isr(...)` — with event `mask`, `cartesian_met=True`, configurable
  `max_trials`, and `on_error="raise" | "invalid"`. Kernels release the Python GIL (`py.detach`),
  widen contiguous `float32` buffers to `float64` in registers without copying, and scale across CPU
  cores with Rayon (`parallel=True`) with deterministic lowest-index error reporting.
- **Full RestFrames engine + custom Python jigsaw rules:** Build arbitrary decay trees with
  `TreeBuilder`, `LabTree`, `EventData`, `EngineWorkspace`, `SolvedTree`, rational `Charge`
  (`+2/3`, `-1/3`), per-object `u64` tag bitmasks, beam search, all **12 RestFrames v1.0.0 built-in
  jigsaws**, and **custom Python jigsaw rules** (`add_invisible_jigsaw`,
  `add_combinatoric_jigsaw` supporting both metric callbacks and full-algorithm `solve` callbacks).
- **High-throughput general batching & canonical topologies:** Run **any** `LabTree` over Awkward,
  NumPy, or PyArrow columns GIL-free with `LabTree.analyze_batch(...)`, instantiate verified
  topologies with typed handles (`pair_production_contraboost`, `di_top_dileptonic`,
  `di_top_semileptonic`, `higgs_to_tautau`, `gluino_pair_4jet`, `jets_leps_isr_with_handles`,
  `leps_isr_with_handles`), serialize/pickle `LabTree` (`to_json`, `from_json`, `to_spec_json`,
  `pickle`), and export Graphviz DOT (`to_dot`) or Mermaid (`to_mermaid`).
- **Deterministic toy MC (`hep_rjr.gen`) & diagnostics (`hep_rjr.diagnostics`):** Generate
  cross-platform bit-exact phase-space and Breit-Wigner events via `hep_rjr.gen` (`GenTreeBuilder`,
  `SeededRng`, `EventMapping`) and plot truth-vs-reco `resolution_profile`,
  `combinatoric_efficiency`, `isr_plateau`, `combinatoric_margin`, and more with `hep-fig>=1.0`.

## Installation

```bash
pip install hep-rjr           # NumPy >= 1.26 only (zero awkward/pyarrow/hep-fig requirement)
pip install "hep-rjr[plots]"  # With publication-grade diagnostic plots via hep-fig>=1.0
pip install "hep-rjr[all]"    # With Awkward Array, PyArrow, and hep-fig
```

Requires Python 3.11 or later. Wheels and sdists include [`LICENSE`](LICENSE) and
[`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES).

## Quick Start

### Awkward Array / NanoEvents Columnar One-Liner

```python
import awkward as ak
import hep_rjr

# Zero-copy from Awkward / uproot / NanoEvents / vector record arrays (float32 widened in registers!)
jets = ak.zip({
    "pt":   ak.Array([[321.4, 71.4], []]),
    "eta":  ak.Array([[0.84, 0.85], []]),
    "phi":  ak.Array([[1.19, 0.59], []]),
    "mass": ak.Array([[22.4, 8.9], []]),
})
leptons = ak.zip({
    "pt":   ak.Array([[46.1, 26.1, 6.26], [30.0]]),
    "eta":  ak.Array([[0.12, -0.36, -0.54], [0.2]]),
    "phi":  ak.Array([[0.95, -1.91, -2.06], [-1.5]]),
    "mass": ak.Array([[0.0005, 0.1057, 0.1057], [0.1057]]),
})
met = ak.zip({"pt": ak.Array([466.5, 120.0]), "phi": ak.Array([-2.09, 0.5])})

res = hep_rjr.jets_leps_isr(
    jets,
    leptons,
    met,
    parallel=True,
    mask=[True, True],        # optional boolean event selection mask
    cartesian_met=False,      # set True to pass MET as (px, py)
    on_error="raise",         # or "invalid" to mark bad rows valid=False instead of raising
    max_trials=hep_rjr.DEFAULT_MAX_TRIALS,
)
print(res.valid)           # [True, False]  (Njet == 0 or empty-S marked valid=False)
print(res.pt_isr)          # [413.7..., nan]
print(res.r_isr)           # [1.003..., nan]
print(res.m_perp)          # [38.17..., nan]
print(res.lephad_e_ratio)  # [1.0, nan]

# Jagged indices index directly back into your Awkward jet/lepton collections!
isr_jets = jets[res.index_jet_isr]
s_jets   = jets[res.index_jet_s]
```

*Note:* Events with `Njet == 0` or an empty `S` system (`Njet_S == 0 and Nlep == 0`) in
`jets_leps_isr`, and events with `Njet == 0` or `Nlep < 2` in `leps_isr`, are marked `valid=False`
in columnar batch runners (and raise `RjrValueError` in single-event solvers). Struct-level and
field-level PyArrow nulls and NumPy `MaskedArray` inputs are rejected explicitly rather than solved
as silent garbage.

### Single-Event Solvers, Reusable Solvers & Five-Phase Introspection

```python
# Reusable zero-scratch solvers for tight Python event loops
solver = hep_rjr.JetsLepsIsrSolver(max_trials=hep_rjr.DEFAULT_MAX_TRIALS)
solver.reserve(max_jets=10, max_leps=4)
ev_out = solver.solve(jets[0], leptons[0], met[0])
assert ev_out.all_finite()

lep_solver = hep_rjr.LepsIsrSolver()
lep_out = lep_solver.solve(jets[0], leptons[0], met[0])

# Full five-phase trace + one-line runner-up flip
trace = hep_rjr.trace_jets_leps_isr(
    jets[0], leptons[0], met[0], include_inner_trials=True, max_outer_candidates=32
)
print(trace.summary())
alt = trace.select_candidate(1)       # looks up by candidate rank and preserves TraceOptions
beta_s, gamma_s = trace.edge_boost("S")
s_in_s = trace.four_vector_in("S", "S")
payload = trace.to_json(pretty=True)  # bit-exact JSON ("NaN" / "Infinity" / "-Infinity" for non-finite)
```

### General Composable Engine, All 12 Jigsaws, Custom Python Rules & `analyze_batch`

All **12 RestFrames v1.0.0 built-in jigsaws** are available on `TreeBuilder`:

- **Invisible (7):** `add_set_mass_inv_jigsaw`, `add_set_rapidity_inv_jigsaw`,
  `add_min_masses_sq_inv_jigsaw`, `add_contra_boost_inv_jigsaw`, `add_combined_cb_inv_jigsaw`,
  `add_min_mass_diff_inv_jigsaw`, `add_max_prob_bw_inv_jigsaw`.
- **Combinatoric (5):** `add_min_masses_sq_comb_jigsaw`, `add_min_masses_comb_jigsaw`,
  `add_min_mass_chi2_comb_jigsaw`, `add_min_mass_diff_comb_jigsaw`, `add_max_prob_bw_comb_jigsaw`.

You can also attach **custom Python jigsaw rules** via `add_invisible_jigsaw(...)` and
`add_combinatoric_jigsaw(...)` (metric-only `evaluate` callback or full-algorithm `solve` callback):

```python
import pickle
import hep_rjr

b = hep_rjr.TreeBuilder("LAB")
x = b.add_decay_frame("X", b.lab_frame)
xa = b.add_decay_frame("Xa", x)
xb = b.add_decay_frame("Xb", x)
va = b.add_visible_frame("Va", xa)
vb = b.add_visible_frame("Vb", xb)
ia = b.add_invisible_frame("Ia", xa)
ib = b.add_invisible_frame("Ib", xb)

vis = b.add_combinatoric_group("VIS")
b.add_frame_to_group(vis, va)
b.add_frame_to_group(vis, vb)
b.set_min_elements(vis, va, 2, exclusive=True)
b.set_min_elements(vis, vb, 2, exclusive=True)

inv = b.add_invisible_group("INV")
b.add_frame_to_group(inv, ia)
b.add_frame_to_group(inv, ib)
b.add_set_mass_inv_jigsaw("InvM", inv)
eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)
b.add_inv_visible_frame(eta, x, 0)
cb = b.add_contra_boost_inv_jigsaw("CB", inv)
b.add_inv_visible_frame(cb, va, 0)
b.add_inv_visible_frame(cb, vb, 1)
b.add_inv_invisible_frame(cb, ia, 0)
b.add_inv_invisible_frame(cb, ib, 1)

# Custom Python combinatoric metric minimizing (M(Va) - M(Vb))^2
split = b.add_combinatoric_jigsaw(
    "EqualMassSplit",
    vis,
    n_partitions=2,
    n_objects=2,
    evaluate=lambda ctx: (ctx.object(0).m - ctx.object(1).m) ** 2,
)
b.add_comb_frame(split, va, 0)
b.add_comb_frame(split, vb, 1)
b.add_object_frame(split, va, 0)
b.add_object_frame(split, vb, 1)
b.set_comb_charge(split, 0, hep_rjr.Charge(0))
b.set_comb_charge(split, 1, hep_rjr.Charge(0))

tree = b.build()
ev = (
    hep_rjr.EventData()
    .add_combinatoric(vis, (60.0, 0.3, 0.2, 5.0), charge=hep_rjr.Charge(2, 3), tags=0b01)
    .add_combinatoric(vis, (55.0, -0.2, 0.6, 5.0), charge=hep_rjr.Charge(-2, 3), tags=0b00)
    .add_combinatoric(vis, (58.0, 0.4, -2.5, 5.0), charge=hep_rjr.Charge(1, 3), tags=0b01)
    .add_combinatoric(vis, (52.0, -0.4, -2.1, 5.0), charge=hep_rjr.Charge(-1, 3), tags=0b00)
    .set_invisible_met(inv, hep_rjr.Vec3(-40.0, 30.0, 0.0))
)
ws = tree.new_workspace()
solved = tree.analyze_with(ws, ev)
print(solved.mass(xa), solved.mass(xb), solved.charge(va))

# Built-in LabTrees support pickle, JSON, TreeSpec JSON, Graphviz DOT, and Mermaid
pair_tree, h = hep_rjr.pair_production_contraboost(min_mass_ia=10.0, min_mass_ib=10.0)
assert pickle.loads(pickle.dumps(pair_tree)).summary() == pair_tree.summary()
dot_src = pair_tree.to_dot()
mermaid_src = pair_tree.to_mermaid()

# High-throughput GIL-free batching over ANY built-in LabTree
batch_out = pair_tree.analyze_batch(
    events={"Va": va_col, "Vb": vb_col, "INV": met_col},
    observables={"m_x": ("mass", "X"), "m_xa": ("mass", h.xa), "cos_x": ("cos_decay_angle", "X")},
    parallel=True,
    on_error="invalid",
)
```

> **Performance note on custom Python rules:** Built-in jigsaws execute completely in Rust without
> acquiring the Python GIL and scale linearly across Rayon threads in `LabTree.analyze_batch`.
> Custom Python callbacks (`add_invisible_jigsaw` / `add_combinatoric_jigsaw`) must re-acquire the
> Python GIL on each evaluation, making them ideal for prototyping and moderate-multiplicity
> exploration; migrate hot inner-loop rules to Rust traits (`InvisibleRule` / `CombinatoricRule`)
> for multi-million-event throughput.

### Canonical Topology Factories & Deterministic Toy MC (`hep_rjr.gen`)

Ready-to-use `(LabTree, Handles)` factories are exposed both at module level and as `LabTree` static
methods: `jets_leps_isr_with_handles()`, `leps_isr_with_handles()`,
`pair_production_contraboost(...)`, `pair_production_min_masses_sq(...)`,
`di_top_dileptonic(use_charge_constraints=...)`, `di_top_semileptonic()`,
`higgs_to_tautau(with_isr=...)`, and `gluino_pair_4jet(min_lsp_mass=...)`.

```python
import numpy as np
import hep_rjr
from hep_rjr import diagnostics, gen

# Deterministic RestFrames-style toy MC generator (zero external dependencies)
gb = gen.GenTreeBuilder("LAB")
gx = gb.add_decay_frame("X", gb.lab_frame, mass=600.0)
gxa = gb.add_decay_frame("Xa", gx, mass=250.0)
gxb = gb.add_decay_frame("Xb", gx, mass=250.0)
gva = gb.add_visible_frame("Va", gxa, mass=20.0)
gia = gb.add_invisible_frame("Ia", gxa, mass=100.0)
gvb = gb.add_visible_frame("Vb", gxb, mass=20.0)
gib = gb.add_invisible_frame("Ib", gxb, mass=100.0)
gb.set_lab_pt(gen.MomentumSpec.exponential(60.0))
gen_tree = gb.build()

reco_tree, h = hep_rjr.pair_production_contraboost(100.0, 100.0)
mapping = (
    gen.EventMapping(gen_tree, reco_tree)
    .map_visible("Va", h.va)
    .map_visible("Vb", h.vb)
    .map_invisible(h.inv, ["Ia", "Ib"])
)

truth_events = gen_tree.generate_batch(200, seed=42, parallel=True)
mapped_events = [ev.to_event_data(mapping) for ev in truth_events]
ws = reco_tree.new_workspace()
reco_m_xa = np.array([reco_tree.analyze_with(ws, m.event).mass(h.xa) for m in mapped_events])
true_m_xa = np.array([ev.mass("Xa") for ev in truth_events])

# Truth-vs-reco resolution profile (requires hep-rjr[plots])
fig = diagnostics.resolution_profile(reco_m_xa, true_m_xa, x=None, mode="relative")
```

## Coordinate Convention Table

Every `FourVector` and `Vec3` object stores Cartesian coordinates internally and is always passed as
Cartesian regardless of `cartesian=...`. Raw tuples, sequences, dicts, and arrays follow the table
below:

| Entry point / operation | Default tuple / array convention | With `cartesian=True` / `cartesian_met=True` | Notes |
|---|---|---|---|
| `FourVector(px, py, pz, e)` | **Cartesian** `(px, py, pz, e)` | — | Use `FourVector.from_pt_eta_phi_m(pt, eta, phi, m)` for polar |
| `Vec3(x, y, z)` | **Cartesian** `(x, y, z)` | — | Use `Vec3.from_pt_phi(pt, phi)` for polar transverse |
| `FourVector` / `Vec3` arithmetic (`+`, `-`, `dot`, `cross`, `boost`, ...) | **Cartesian** `(px, py, pz, e)` / `(x, y, z)` | — | Tuple operands are always Cartesian |
| `jets_leps_isr`, `leps_isr`, `*_batch` | Jets & leptons: **cylindrical** `(pt, eta, phi, m)`; MET: **polar** `(pt, phi)` | `cartesian_met=True`: MET is `(px, py)` | Jets & leptons in batch runners are always `(pt, eta, phi, m)` |
| `jets_leps_isr_event`, `leps_isr_event`, `trace_jets_leps_isr`, `override_jets_leps_isr`, `JetsLepsIsrSolver.solve`, `LepsIsrSolver.solve` | Jets, leptons: `(pt, eta, phi, m)`; MET: `(pt, phi)` | Jets, leptons: `(px, py, pz, e)`; MET: `(px, py)` or `(px, py, pz)` | `FourVector` / `Vec3` objects always stay Cartesian |
| `solve_jets_leps_isr(jets, leps, met, met_phi=...)` | Same as `jets_leps_isr_event` | Jets & leptons: `(px, py, pz, e)`; explicit `(met, met_phi)` pair is **always polar `(pt, phi)`** | `met_phi` unambiguously selects polar MET |
| `EventData.set_visible`, `add_combinatoric`, `set_combinatoric`, `set_invisible_met`, `set_invisible_four_vector`, `CombinatoricObject`, `LabTree.analyze*` | Visible/comb: `(pt, eta, phi, m)`; MET: `(pt, phi)` | Visible/comb: `(px, py, pz, e)`; MET: `(px, py[, pz])` | Applies to `analyze`, `analyze_with`, `analyze_traced`, `analyze_with_override`, `analyze_batch` |
| `SolvedTree.boost_four_vector(p, from_frame, to_frame, *, cartesian=True)` | **Cartesian** `(px, py, pz, e)` (`cartesian=True` by default) | `cartesian=False`: `(pt, eta, phi, m)` | Matches `FourVector` returned by `four_vector_in(...)` |

## Limits, Exceptions & JSON Conventions

- **Multiplicity & trial limits:** `MAX_JETS = 20`, `MAX_LEPTONS = 20`, and
  `DEFAULT_MAX_TRIALS = 16_777_216` ($2^{24}$). Exhaustive `JetsLeps_ISR` evaluates
  $(3^{N_{\text{jet}}} - 2^{N_{\text{jet}}}) \cdot 2^{N_{\text{lep}}}$ inner combinations (e.g.
  `4j+2l` = 260; `8j+2l` = 25,220; `12j+2l` = 2.11M; `14j+2l` = 19.1M > default cap). Pass
  `max_trials=...` to adjust the budget, or use `TreeBuilder.set_comb_search_mode(jigsaw, "beam", beam_width=...)`
  for high-multiplicity Layer 1 trees.
- **Typed exceptions:**
  - `RjrValueError(ValueError)` — physics/input/configuration/topology/override errors (existing
    `except ValueError:` handlers continue to catch it).
  - `UnknownIdError(RjrValueError, KeyError)` — unknown frame, group, or jigsaw name/ID.
  - `OSError` — I/O or serialization errors.
- **Non-finite floats in JSON:** `EventTrace.to_json()` uses `float_roundtrip` and encodes
  non-finite floats as `"NaN"`, `"Infinity"`, and `"-Infinity"` (so JSON stays standards-compliant
  and round-trips bit-for-bit without collapsing `NaN` to `null`).

## Diagnostic Plots (`hep-fig`)

Install the optional plotting extra (`pip install "hep-rjr[plots]"`) to generate publication-grade
RJR diagnostic figures powered by `hep-fig` (`>=1.0`). All 10 builders accept NumPy, Awkward Array,
or PyArrow outputs from `hep_rjr`, return live customizable `hep_fig.Figure` objects (with
`experiment="none"` by default, or pass `experiment="cms"`, `status=...`, `lumi=...`), and save
directly to `.png`, `.pdf`, or `.svg` when `out=...` is supplied:

```python
from hep_rjr import diagnostics

# 1. R_ISR recoil plateau (stats computed on full valid sample, never truncated by y_range)
diagnostics.isr_plateau(res, bins=(40, 32), profile_bins=16, reference_ratio=0.80, out="plateau.png")

# 2. Combinatoric decision margin stratified by jet multiplicity (or custom groups)
diagnostics.combinatoric_margin(traces, bins=30, ambiguous_threshold=0.03, out="margin.png")

# 3. Jigsaw rule comparison with optional lower Rule / Baseline ratio pad
diagnostics.jigsaw_comparison({"ContraBoost": m_cb, "MinMassesSq": m_mm}, bins=36, out="jigsaws.png")

# 4. Pearson / Spearman observable correlation matrix with block dividers
diagnostics.correlation_matrix(res, traces=traces, method="pearson", out="corr.png")

# 5. Per-edge Lorentz boost ladder (EventTrace or SolvedTree)
diagnostics.boost_ladder(traces, quantity="gamma", bins=36, warn_gamma=20.0, out="boosts.png")

# 6. Runner-up candidate sensitivity (int, edges, or per-panel (risr_bins, mperp_bins))
diagnostics.candidate_sensitivity(traces, rank=1, bins=(32, 32), out="sensitivity.png")

# 7. One-line 2x2 diagnostic overview (traces or batch-only mode)
diagnostics.overview(res, traces=traces, reference_ratio=0.80, bins=32, profile_bins=14, out="overview.pdf")

# 8. Static decay-tree, group-membership, and jigsaw-schedule schematic
diagnostics.tree_diagram(hep_rjr.LabTree.jets_leps_isr(), out="tree.png")

# 9. Truth-vs-reco resolution profile (median bias, IQR, and 68% spread; 1D or profiled vs x)
diagnostics.resolution_profile(reco_m, truth_m, x=truth_pt, mode="relative", out="resolution.png")

# 10. Combinatoric assignment efficiency with Clopper-Pearson or Wilson binomial intervals
diagnostics.combinatoric_efficiency(correct_flags, n_jets, interval="clopper-pearson", out="eff.png")
```

## Side-by-Side Examples (Python, Rust & C++ `RestFrames`)

Complete runnable examples comparing Python `hep_rjr`, Rust `hep-rjr`, and traditional C++
`RestFrames` on identical events (with verified numerical parity tables) live in
[`examples/side_by_side/`](https://github.com/derekgrove/hep-rjr/tree/main/examples/side_by_side):

- [`01_isr_recoil/run.py`](https://github.com/derekgrove/hep-rjr/blob/main/examples/side_by_side/01_isr_recoil/run.py) — ISR-recoil `JetsLeps_ISR` single-event, `EventTrace` runner-up flip, parallel batch, and optional `--plots-dir` diagnostics.
- [`02_custom_pair_contraboost/run.py`](https://github.com/derekgrove/hep-rjr/blob/main/examples/side_by_side/02_custom_pair_contraboost/run.py) — custom `TreeBuilder` decay tree comparing `ContraBoostInv` and `MinMassesSqInv`.
