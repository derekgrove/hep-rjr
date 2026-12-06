# hep-rjr (Python)

> **Disclaimer:** `hep-rjr` is an independent, unofficial reimplementation of Recursive Jigsaw
> Reconstruction (RJR) built on a pure-Rust backend with a Python API, inspired by
> [RestFrames](http://restframes.com/) (C. Rogan,
> [arXiv:1607.08307](https://arxiv.org/abs/1607.08307),
> [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)). It is not affiliated with or endorsed by
> the official RestFrames project.

Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR) in pure Rust, numerically
matching C++ `RestFrames` without ROOT, with zero-copy Python bindings for **NumPy**, **Awkward
Array**, and **PyArrow**.

- **One-liner columnar batches:** Pass Awkward record arrays (`jets`, `leptons`, `met`), PyArrow
  `ListArray`/`LargeListArray`, or raw NumPy `(offsets, pt, eta, phi, m)` tuples directly to
  `jets_leps_isr(...)` and `leps_isr(...)` (the `CM -> ISR + S` recoil topologies for compressed
  mass spectra). Kernels release the Python GIL (`py.detach`), widen contiguous `float32` NanoAOD
  buffers to `float64` in registers without copying, and scale across CPU cores with Rayon
  (`parallel=True`).
- **Effortless single-event introspection:** Pass single-event Awkward slices (`ev.Jet`,
  `ev.Lepton`, `ev.PuppiMET`), attribute objects (`vector` / dataclasses / `SimpleNamespace`),
  dicts, `(N, 4)` NumPy arrays, or 4-tuples straight into `trace_jets_leps_isr(...)`. Inspect
  human-readable summaries (`trace.summary()`), flip to runner-up configurations in one line
  (`trace.select_candidate(1)`), query per-edge boosts (`trace.edge_boost("S")`) and arbitrary
  rest-frame four-vectors (`trace.four_vector_in("S", "S")`), and export versioned JSON
  (`hep-rjr.trace.v1`).
- **General composable RJR engine:** Build arbitrary decay trees in Python with `TreeBuilder`,
  `LabTree`, and `SolvedTree` — including `ContraBoostInvJigsaw`, `MinMassesSqInvJigsaw`,
  `MinMassesCombJigsaw`, `SelfAssembling` frames, and prebuilt `LabTree.jets_leps_isr()` /
  `LabTree.leps_isr()` topologies.

## Installation

```bash
pip install hep-rjr           # NumPy only (zero awkward/pyarrow/hep-fig requirement)
pip install "hep-rjr[plots]"  # With publication-grade diagnostic plots via hep-fig>=1.0
pip install "hep-rjr[all]"    # With Awkward Array, PyArrow, and hep-fig
```

Requires Python 3.11 or later.

## Quick Start

### Awkward Array / NanoEvents Columnar One-Liner

```python
import awkward as ak
import hep_rjr

# Zero-copy from Awkward / uproot / NanoEvents record arrays (float32 widened in registers!)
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

res = hep_rjr.jets_leps_isr(jets, leptons, met)
print(res.valid)           # [True, False]  (Njet == 0 handled gracefully)
print(res.pt_isr)          # [413.7..., nan]
print(res.r_isr)           # [1.003..., nan]
print(res.m_perp)          # [38.17..., nan]
print(res.lephad_e_ratio)  # [1.0, nan]

# Jagged indices index directly back into your Awkward jet/lepton collections!
isr_jets = jets[res.index_jet_isr]
s_jets   = jets[res.index_jet_s]
```

### Single-Event Five-Phase Introspection & Candidate Flipping

```python
# Pass single-event Awkward slices (ev_jets = jets[0], ...), SimpleNamespace/vector objects, or tuples!
trace = hep_rjr.trace_jets_leps_isr(jets[0], leptons[0], met[0], include_inner_trials=True)
print(trace.summary())

# Flip directly to the runner-up ISR/S configuration in one line
alt = trace.select_candidate(1)
print("Winner PTISR:", trace.observables().pt_isr, "-> Runner-up PTISR:", alt.observables().pt_isr)

# Query per-edge Lorentz boosts and arbitrary rest-frame four-vectors
beta_s, gamma_s = trace.edge_boost("S")
s_in_s = trace.four_vector_in("S", "S")  # rest frame: |p| ~ 0
payload = trace.to_json(pretty=True)     # schema "hep-rjr.trace.v1"

# Or force any explicit (isr_mask, lep_mask, sjet_mask) partition
custom = trace.override(isr_mask=1, lep_mask=0, sjet_mask=0)
```

### NumPy Jagged Tuples (Zero Extra Dependencies)

```python
import numpy as np
import hep_rjr

jet_offsets = np.array([0, 2, 2], dtype=np.int64)
jet_pt  = np.array([321.4, 71.4], dtype=np.float32)
jet_eta = np.array([0.84, 0.85], dtype=np.float32)
jet_phi = np.array([1.19, 0.59], dtype=np.float32)
jet_m   = np.array([22.4, 8.9], dtype=np.float32)

lep_offsets = np.array([0, 3, 3], dtype=np.int64)
lep_pt  = np.array([46.1, 26.1, 6.26], dtype=np.float32)
lep_eta = np.array([0.12, -0.36, -0.54], dtype=np.float32)
lep_phi = np.array([0.95, -1.91, -2.06], dtype=np.float32)
lep_m   = np.array([0.0005, 0.1057, 0.1057], dtype=np.float32)

met_pt  = np.array([466.5, 100.0], dtype=np.float32)
met_phi = np.array([-2.09, 0.5], dtype=np.float32)

res = hep_rjr.jets_leps_isr(
    (jet_offsets, jet_pt, jet_eta, jet_phi, jet_m),
    (lep_offsets, lep_pt, lep_eta, lep_phi, lep_m),
    met_pt,
    met_phi,
    parallel=True,
)
print(res.valid, res.pt_isr, res.r_isr, res.m_perp)
```

### General Composable RJR Engine (`TreeBuilder` / `LabTree` / `SolvedTree`)

```python
import hep_rjr

b = hep_rjr.TreeBuilder("LAB")
x = b.add_decay_frame("X", b.lab_frame)
xa = b.add_decay_frame("Xa", x)
xb = b.add_decay_frame("Xb", x)
va = b.add_visible_frame("Va", xa)
vb = b.add_visible_frame("Vb", xb)
ia = b.add_invisible_frame("Ia", xa)
ib = b.add_invisible_frame("Ib", xb)
b.set_invisible_min_mass(ia, 10.0)
b.set_invisible_min_mass(ib, 10.0)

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

tree = b.build()
solved, trace = tree.analyze_traced(
    visible={va: (90.0, 0.4, 0.3, 25.0), vb: (85.0, -0.5, -2.4, 30.0)},
    invisible_met={inv: hep_rjr.Vec3(-50.0, 40.0, 0.0)},
)
print(solved.mass("Xa"), solved.mass("Xb"), solved.edge_boost("Xa"))
print(solved.cos_decay_angle("X"), solved.four_vector_in("Va", "Xa"))
```

### Diagnostic Plots (`hep-fig`)

Install the optional plotting extra (`pip install "hep-rjr[plots]"`) to generate publication-grade
RJR diagnostic figures powered by `hep-fig` (`>=1.0`). All builders accept NumPy, Awkward Array,
or PyArrow outputs from `hep_rjr`, return live customizable `hep_fig.Figure` objects (with
`experiment="none"` by default, or pass `experiment="cms"`, `status=...`, `lumi=...`), and save
directly to `.png`, `.pdf`, or `.svg` when `out=...` is supplied:

```python
import hep_rjr
from hep_rjr import diagnostics

res = hep_rjr.jets_leps_isr(jets, leptons, met)
traces = [hep_rjr.trace_jets_leps_isr(jets[i], leptons[i], met[i]) for i in range(len(met))]

# 1. R_ISR recoil plateau (supports custom 2D bins / explicit edges & profile_bins)
diagnostics.isr_plateau(res, bins=(40, 32), profile_bins=16, reference_ratio=0.80, out="plateau.png")

# 2. Combinatoric decision margin stratified by jet multiplicity (int or explicit edges)
diagnostics.combinatoric_margin(traces, bins=30, ambiguous_threshold=0.03, out="margin.png")

# 3. Jigsaw rule comparison with optional lower Rule / Baseline ratio pad
diagnostics.jigsaw_comparison({"ContraBoost": m_cb, "MinMassesSq": m_mm}, bins=36, out="jigsaws.png")

# 4. Pearson / Spearman observable correlation matrix with block dividers
diagnostics.correlation_matrix(res, traces=traces, method="pearson", out="corr.png")

# 5. Per-edge Lorentz boost ladder (EventTrace or SolvedTree)
diagnostics.boost_ladder(traces, quantity="gamma", bins=36, warn_gamma=20.0, out="boosts.png")

# 6. Runner-up candidate sensitivity (int, edges, or per-panel (risr_bins, mperp_bins))
diagnostics.candidate_sensitivity(traces, rank=1, bins=(32, 32), out="sensitivity.png")

# 7. One-line 2x2 diagnostic overview (accepts global int bins or per-panel dict)
fig = diagnostics.overview(res, traces=traces, reference_ratio=0.80, bins=32, profile_bins=14)
fig.save("overview.pdf")

# 8. Static decay-tree, group-membership, and jigsaw-schedule schematic
diagnostics.tree_diagram(hep_rjr.LabTree.jets_leps_isr(), out="tree.png")
```

### Side-by-Side Examples (Python, Rust & C++ `RestFrames`)

Complete runnable examples comparing Python `hep_rjr`, Rust `hep-rjr`, and traditional C++
`RestFrames` on identical events (with verified numerical parity tables) live in
[`examples/side_by_side/`](https://github.com/derekgrove/hep-rjr/tree/main/examples/side_by_side):

- [`01_isr_recoil/run.py`](https://github.com/derekgrove/hep-rjr/blob/main/examples/side_by_side/01_isr_recoil/run.py) — ISR-recoil `JetsLeps_ISR` single-event, `EventTrace` runner-up flip, parallel batch, and optional `--plots-dir` diagnostics.
- [`02_custom_pair_contraboost/run.py`](https://github.com/derekgrove/hep-rjr/blob/main/examples/side_by_side/02_custom_pair_contraboost/run.py) — custom `TreeBuilder` decay tree comparing `ContraBoostInv` and `MinMassesSqInv`.
