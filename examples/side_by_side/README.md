# Side-by-Side Examples: C++ `RestFrames` vs. Rust `hep-rjr` vs. Python `hep_rjr`

This directory contains two self-contained physics examples implemented **identically** in:

1. **Traditional C++ `RestFrames`** (with ROOT)
2. **Pure Rust `hep-rjr`** (zero ROOT dependency)
3. **Python `hep_rjr`** (zero ROOT dependency, plus optional `hep-fig` diagnostic plots)

Every numerical value below was verified directly by compiling and running the upstream C++ `RestFrames` (`v1.0.0`, ROOT `6.38.04`) programs alongside the Rust and Python implementations on the exact same input four-vectors.

---

## Example 1: ISR-Recoil Topology for Compressed Spectra (`JetsLeps_ISR`)

Reconstructs a 4-jet + 2-lepton + MET event under `LAB -> CM -> ISR + S -> X2a + X2b -> (sJa(Ja), sLa(La), X1a) + (sJb(Jb), sLb(Lb), X1b)` using transverse `MinMassesSqCombJigsaw` for `ISR` vs `S` jets, `MinMassesSqCombJigsaw` for `a`/`b` hemispheres, and `SetMassInv` + `SetRapidityInv` + `MinMassesSqInv` for the invisible system.

| Implementation | File | How to run |
|---|---|---|
| **Python (`hep_rjr`)** | [`01_isr_recoil/run.py`](01_isr_recoil/run.py) | `python examples/side_by_side/01_isr_recoil/run.py` *(add `--plots-dir out/` for diagnostics)* |
| **Rust (`hep-rjr`)** | [`../isr_recoil.rs`](../isr_recoil.rs) | `cargo run --example isr_recoil` |
| **C++ (`RestFrames`)** | [`01_isr_recoil/restframes.cc`](01_isr_recoil/restframes.cc) | `g++ -O2 -std=c++17 examples/side_by_side/01_isr_recoil/restframes.cc $(root-config --cflags --libs) $(restframes-config --cxxflags --libs) -o rf_isr && ./rf_isr` |

### Verified Numerical Parity (Example 1)

| Observable | C++ `RestFrames` | Rust `hep-rjr` | Python `hep_rjr` | Max relative diff |
|---|---:|---:|---:|---:|
| `ISR` jet indices | `[0, 2, 3]` | `[0, 2, 3]` | `[0, 2, 3]` | exact |
| `S` jet indices | `[1]` | `[1]` | `[1]` | exact |
| `PTISR` [GeV] | `338.551109403263` | `338.551109403263` | `338.551109403263` | `< 1e-14` |
| `RISR` | `0.694570057183` | `0.694570057183` | `0.694570057183` | `< 1e-13` |
| `Mperp` [GeV] | `22.613455518459` | `22.613455517353` | `22.613455517353` | `4.9e-11` |
| `gammaT` | `0.298402751491` | `0.298402751245` | `0.298402751245` | `8.2e-10` |
| `M_S` [GeV] | `163.785068002666` | `163.785068002665` | `163.785068002665` | `6.1e-15` |
| `cos_CM` | `-0.726523903587` | `-0.726523903587` | `-0.726523903587` | `< 1e-13` |
| `cos_S` | `0.458183895924` | `0.458183895924` | `0.458183895924` | `< 1e-13` |
| `dphi_CM_I` [rad] | `2.903590761323` | `2.903590761440` | `2.903590761440` | `4.0e-11` |
| `M_X2a` [GeV] | `43.569589924963` | `43.569589924963` | `43.569589924963` | `< 1e-14` |
| `M_X2b` [GeV] | `41.964158460526` | `41.964158460526` | `41.964158460526` | `< 1e-14` |

In addition to matching `RestFrames` out of the box, the Rust and Python examples demonstrate `EventTrace` Phase 1 introspection (reporting all 15 outer ISR/S combinatoric candidates, the `1.6153%` runner-up margin, and the rank-1 "what-if" observable shift) and GIL-free parallel batch solving.

---

## Example 2: Custom Pair-Production Tree (`ContraBoostInv` vs. `MinMassesSqInv`)

Builds a custom symmetric pair-production decay tree `LAB -> X -> (Xa -> Va + Ia) + (Xb -> Vb + Ib)` from scratch via `TreeBuilder` (mirroring the `RestFrames` frame/group/jigsaw wiring 1-to-1) and compares two invisible splitting rules:

- **`ContraBoostInvJigsaw`** (equalizes hemisphere parent masses $M_{X_a} = M_{X_b}$)
- **`MinMassesSqInvJigsaw`** (minimizes $M_{X_a}^2 + M_{X_b}^2$ with massless invisible daughters)

| Implementation | File | How to run |
|---|---|---|
| **Python (`hep_rjr`)** | [`02_custom_pair_contraboost/run.py`](02_custom_pair_contraboost/run.py) | `python examples/side_by_side/02_custom_pair_contraboost/run.py` *(add `--plots-dir out/` for diagnostics)* |
| **Rust (`hep-rjr`)** | [`../custom_pair_contraboost.rs`](../custom_pair_contraboost.rs) | `cargo run --example custom_pair_contraboost` |
| **C++ (`RestFrames`)** | [`02_custom_pair_contraboost/restframes.cc`](02_custom_pair_contraboost/restframes.cc) | `g++ -O2 -std=c++17 examples/side_by_side/02_custom_pair_contraboost/restframes.cc $(root-config --cflags --libs) $(restframes-config --cxxflags --libs) -o rf_pair && ./rf_pair` |

### Verified Numerical Parity (Example 2)

#### `ContraBoostInvJigsaw`

| Observable | C++ `RestFrames` | Rust `hep-rjr` | Python `hep_rjr` | Max relative diff |
|---|---:|---:|---:|---:|
| `M_X` [GeV] | `503.311043427948` | `503.311043427948` | `503.311043427948` | `< 1e-14` |
| `M_Xa` [GeV] | `60.863305348495` | `60.863305348495` | `60.863305348495` | `< 1e-14` |
| `M_Xb` [GeV] | `60.863305348495` | `60.863305348495` | `60.863305348495` | `< 1e-14` |
| `M_Ia` [GeV] | `9.974125434861` | `9.974125434861` | `9.974125434861` | `< 1e-13` |
| `M_Ib` [GeV] | `10.089884652151` | `10.089884652152` | `10.089884652152` | `< 1e-13` |
| `cos_X` | `-0.217299681326` | `-0.217299681326` | `-0.217299681326` | `< 1e-13` |
| `cos_Xa` | `-0.042439815046` | `-0.042439815046` | `-0.042439815046` | `< 1e-13` |
| `cos_Xb` | `0.042439815046` | `0.042439815046` | `0.042439815046` | `< 1e-13` |
| `dphi_decay_planes` [rad] | `3.141592653590` | `3.141592653590` | `3.141592653590` | `< 1e-14` |
| `gamma(X -> Xa)` | `4.134765936109` | `4.134765936109` | `4.134765936109` | `< 1e-14` |
| `gamma(X -> Xb)` | `4.134765936109` | `4.134765936109` | `4.134765936109` | `< 1e-14` |

#### `MinMassesSqInvJigsaw`

| Observable | C++ `RestFrames` | Rust `hep-rjr` | Python `hep_rjr` | Max relative diff |
|---|---:|---:|---:|---:|
| `M_X` [GeV] | `503.263606597634` | `503.263606597634` | `503.263606597634` | `< 1e-14` |
| `M_Xa` [GeV] | `56.781439380974` | `56.781439380974` | `56.781439380974` | `< 1e-14` |
| `M_Xb` [GeV] | `61.410587601790` | `61.410587601791` | `61.410587601791` | `1.6e-14` |
| `cos_X` | `-0.208556428454` | `-0.208556428454` | `-0.208556428454` | `< 1e-13` |
| `cos_Xa` | `-0.008712985430` | `-0.008712985430` | `-0.008712985430` | `< 1e-13` |
| `cos_Xb` | `0.071789883405` | `0.071789883405` | `0.071789883405` | `< 1e-13` |
| `dphi_decay_planes` [rad] | `3.141592653590` | `3.141592653590` | `3.141592653590` | `< 1e-14` |
| `gamma(X -> Xa)` | `4.422012292917` | `4.422012292917` | `4.422012292917` | `< 1e-14` |
| `gamma(X -> Xb)` | `4.106382848518` | `4.106382848518` | `4.106382848518` | `< 1e-14` |

*(For `MinMassesSqInvJigsaw`, both invisible daughters are physically massless (`0 GeV`), so `sqrt(max(0, E^2 - |p|^2))` fluctuates at floating-point cancellation level `~1e-6 GeV` relative to `E ~ 250 GeV` in both C++ and Rust/Python.)*
