"""Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR).

Wraps the Rust ``hep-rjr`` engine with zero-copy NumPy, Awkward Array, and PyArrow adapters.
Columnar batch kernels release the Python GIL so Rayon thread parallelism scales across cores,
widening contiguous ``float32`` NanoAOD branches losslessly to ``float64`` in registers without
allocating intermediate copies.
"""

from __future__ import annotations

from collections.abc import Mapping
import sys
from typing import Any, Literal, NamedTuple

import numpy as _np

from . import _hep_rjr as _ext
from ._hep_rjr import (
    DEFAULT_MAX_TRIALS,
    MAX_JETS,
    MAX_LEPTONS,
    Charge,
    CombinatoricObject,
    CombinatoricRuleContext,
    CombinatoricSolveContext,
    DiTopDileptonicHandles,
    DiTopSemileptonicHandles,
    EngineTrace,
    EngineWorkspace,
    EventData,
    EventTrace,
    FourVector,
    GluinoPairHandles,
    HiggsToTauTauHandles,
    InvisibleRuleContext,
    JetsLepsIsrEvent,
    JetsLepsIsrHandles,
    JetsLepsIsrSolver,
    LabTree,
    LepsIsrEvent,
    LepsIsrHandles,
    LepsIsrSolver,
    PairProductionHandles,
    RjrValueError,
    SolvedTree,
    TreeBuilder,
    UnknownIdError,
    Vec3,
    __version__,
    gen,
    jets_leps_isr_event,
    leps_isr_event,
    override_jets_leps_isr,
    trace_jets_leps_isr,
)

# Register the compiled `hep_rjr.gen` submodule in sys.modules so
# `import hep_rjr.gen` and `from hep_rjr.gen import GenTreeBuilder` work directly.
sys.modules.setdefault(f"{__name__}.gen", gen)


# Convenience top-level aliases for prebuilt topology factories
def jets_leps_isr_with_handles() -> tuple[LabTree, JetsLepsIsrHandles]:
    """Builds the general-engine ``JetsLeps_ISR`` tree paired with typed handles."""
    return LabTree.jets_leps_isr_with_handles()


def leps_isr_with_handles() -> tuple[LabTree, LepsIsrHandles]:
    """Builds the general-engine ``Leps_ISR`` tree paired with typed handles."""
    return LabTree.leps_isr_with_handles()


def pair_production_contraboost(
    min_mass_ia: float = 0.0,
    min_mass_ib: float = 0.0,
) -> tuple[LabTree, PairProductionHandles]:
    """Builds a symmetric pair-production ``X -> Xa(Va Ia) + Xb(Vb Ib)`` ContraBoost tree."""
    return LabTree.pair_production_contraboost(min_mass_ia, min_mass_ib)


def pair_production_min_masses_sq(
    min_mass_ia: float = 0.0,
    min_mass_ib: float = 0.0,
) -> tuple[LabTree, PairProductionHandles]:
    """Builds a symmetric pair-production ``X -> Xa(Va Ia) + Xb(Vb Ib)`` MinMassesSq tree."""
    return LabTree.pair_production_min_masses_sq(min_mass_ia, min_mass_ib)


def di_top_dileptonic(
    use_charge_constraints: bool = False,
) -> tuple[LabTree, DiTopDileptonicHandles]:
    """Builds a dileptonic ``ttbar`` tree with b-jet combinatorics and ContraBoost split."""
    return LabTree.di_top_dileptonic(use_charge_constraints)


def di_top_semileptonic() -> tuple[LabTree, DiTopSemileptonicHandles]:
    """Builds a semileptonic ``ttbar`` tree with jet combinatorics and single-neutrino recoil."""
    return LabTree.di_top_semileptonic()


def higgs_to_tautau(
    with_isr: bool = False,
) -> tuple[LabTree, HiggsToTauTauHandles]:
    """Builds a ``H -> tau tau`` tree, optionally preceded by an ISR recoil frame."""
    return LabTree.higgs_to_tautau(with_isr)


def gluino_pair_4jet(
    min_lsp_mass: float = 0.0,
) -> tuple[LabTree, GluinoPairHandles]:
    """Builds a 4-jet gluino pair-production tree with jet hemisphere combinatorics."""
    return LabTree.gluino_pair_4jet(min_lsp_mass)


__all__ = [
    "__version__",
    "MAX_JETS",
    "MAX_LEPTONS",
    "DEFAULT_MAX_TRIALS",
    "RjrValueError",
    "UnknownIdError",
    "Charge",
    "FourVector",
    "Vec3",
    "JetsLepsIsrResult",
    "LepsIsrResult",
    "JetsLepsIsrEvent",
    "LepsIsrEvent",
    "JetsLepsIsrSolver",
    "LepsIsrSolver",
    "EventTrace",
    "CombinatoricObject",
    "EventData",
    "EngineWorkspace",
    "InvisibleRuleContext",
    "CombinatoricRuleContext",
    "CombinatoricSolveContext",
    "TreeBuilder",
    "LabTree",
    "SolvedTree",
    "EngineTrace",
    "JetsLepsIsrHandles",
    "LepsIsrHandles",
    "PairProductionHandles",
    "DiTopDileptonicHandles",
    "DiTopSemileptonicHandles",
    "HiggsToTauTauHandles",
    "GluinoPairHandles",
    "jets_leps_isr_with_handles",
    "leps_isr_with_handles",
    "pair_production_contraboost",
    "pair_production_min_masses_sq",
    "di_top_dileptonic",
    "di_top_semileptonic",
    "higgs_to_tautau",
    "gluino_pair_4jet",
    "jets_leps_isr",
    "jets_leps_isr_batch",
    "leps_isr",
    "leps_isr_batch",
    "jets_leps_isr_event",
    "solve_jets_leps_isr",
    "leps_isr_event",
    "trace_jets_leps_isr",
    "override_jets_leps_isr",
    "to_awkward",
    "to_arrow",
    "gen",
    "diagnostics",
]


class JetsLepsIsrResult(NamedTuple):
    """Columnar output bundle for the ``JetsLeps_ISR`` ISR-recoil topology."""

    valid: Any
    # Primary kinematics
    pt_isr: Any
    r_isr: Any
    m_perp: Any
    gamma_t: Any
    pt_cm: Any
    pz_cm: Any
    dphi_cm_i: Any
    dphi_met_v: Any
    lephad_e_ratio: Any
    lead_sjet_pt45: Any
    b_side_is_a: Any
    # Jagged object indices (post-BSideIsA relabeling)
    index_jet_isr: Any
    index_jet_s: Any
    index_jet_a: Any
    index_jet_b: Any
    index_lep_s: Any
    index_lep_a: Any
    index_lep_b: Any
    # Multiplicities
    n_jet_isr: Any
    n_jet_s: Any
    n_jet_a: Any
    n_jet_b: Any
    n_bjet_isr: Any
    n_bjet_s: Any
    n_bjet_a: Any
    n_bjet_b: Any
    n_lep_s: Any
    n_lep_a: Any
    n_lep_b: Any
    # Extended t = 0 observables
    eta_cm: Any
    phi_cm: Any
    m_cm: Any
    cos_cm: Any
    dphi_cm: Any
    p_s: Any
    m_s: Any
    cos_s: Any
    dphi_s: Any
    dphi_si: Any
    pt_s: Any
    eta_s: Any
    phi_s: Any
    pz_s: Any
    m_x2a: Any
    m_x2b: Any
    m_v: Any
    m_va: Any
    m_vb: Any
    m_ja: Any
    m_jb: Any
    m_la: Any
    m_lb: Any
    cos_ja: Any
    cos_jb: Any
    cos_la: Any
    cos_lb: Any
    p_isr: Any
    m_isr: Any
    r_isr_t: Any
    p_x2: Any
    p_x2_boost_t: Any
    m_x2a_boost_t: Any
    m_x2b_boost_t: Any
    m_s_perp_cm0: Any
    m_a_perp_cm0: Any
    m_b_perp_cm0: Any
    m_q_perp_cm0: Any
    gamma_perp_cm0: Any
    m_s_cm0: Any
    m_a_cm0: Any
    m_b_cm0: Any
    m_q_cm0: Any
    gamma_cm0: Any
    m_qv: Any
    gamma_v: Any
    cos_decay_angle_s: Any
    cos_decay_angle_pa: Any
    cos_decay_angle_pb: Any
    e_lep_lab: Any
    e_had_lab: Any
    e_l: Any
    e_j: Any
    e_l_boost_t: Any
    e_j_boost_t: Any


class LepsIsrResult(NamedTuple):
    """Columnar output bundle for the leptonic ``Leps_ISR`` ISR-recoil topology."""

    valid: Any
    pt_isr: Any
    r_isr: Any
    m_perp: Any
    gamma_t: Any
    pt_cm: Any
    pz_cm: Any
    dphi_cm_i: Any
    dphi_met_v: Any
    m_s: Any
    m_pa: Any
    m_pb: Any
    m_va: Any
    m_vb: Any
    m_a_ratio: Any
    m_b_ratio: Any
    m_qv: Any
    gamma_v: Any
    m_perp0: Any
    gamma_t0: Any
    b_side_is_a: Any
    index_lep_a: Any
    index_lep_b: Any
    n_lep_a: Any
    n_lep_b: Any


# ---------------------------------------------------------------------------
# Internal optional adapters (zero-copy for NumPy, Awkward Array, PyArrow)
# ---------------------------------------------------------------------------


def _needs(module: str, what: str):
    try:
        return __import__(module)
    except ImportError:
        raise ImportError(f"{what} needs {module}: pip install {module}") from None


def _is_awkward(x: Any) -> bool:
    ak = sys.modules.get("awkward")
    return ak is not None and isinstance(x, ak.Array)


def _is_arrow(x: Any) -> bool:
    pa = sys.modules.get("pyarrow")
    return pa is not None and isinstance(x, (pa.Array, pa.ChunkedArray))


# NumPy


def _reject_masked_numpy(x: Any, label: str = "input") -> Any:
    if _np.ma.isMaskedArray(x):
        if _np.any(_np.ma.getmaskarray(x)):
            raise RjrValueError(
                f"{label}: masked NumPy arrays containing masked entries are not supported"
            )
        return _np.asarray(x.data)
    return x


def _as_numpy_checked(x: Any, label: str = "input", *, dtype: Any = None) -> _np.ndarray:
    return _np.asarray(_reject_masked_numpy(x, label), dtype=dtype)


def _as_numpy_columns(**columns: Any) -> list[_np.ndarray]:
    return [_as_numpy_checked(column, name) for name, column in columns.items()]


def _split_columns(table: _np.ndarray) -> list[_np.ndarray]:
    """Splits an ``(N, k)`` array into ``k`` contiguous columns."""
    return [_np.ascontiguousarray(table[:, i]) for i in range(table.shape[1])]


def _regular_offsets(n_events: int, width: int) -> _np.ndarray:
    return _np.arange(n_events + 1, dtype=_np.int64) * width


def _flatten_table(table: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
    """Return ``(offsets, values)`` for a regular 2D ``(n_events, width)`` array."""
    n_events, width = table.shape
    return _regular_offsets(n_events, width), _np.ascontiguousarray(table).reshape(-1)


# Awkward Array


def _without_nulls(x: Any, axis: int, label: str, level: str = "") -> Any:
    """Removes the option type at ``axis`` of an Awkward Array, which must not contain nulls."""
    import awkward as ak

    if ak.any(ak.is_none(x, axis=axis)):
        raise RjrValueError(
            f"{label}: Awkward Array contains {level}null (None) entries, which are not supported"
        )
    return ak.drop_none(x, axis=axis)


def _has_option_content(layout: Any) -> bool:
    return bool(getattr(getattr(layout, "content", None), "is_option", False))


def _awkward_jagged_buffers(layout: Any, default_empty_dtype: Any):
    """Returns the ``(offsets, values)`` buffers of a 1-level jagged Awkward layout, or ``None``
    if the layout has to be packed first or is not 1-level jagged."""
    import awkward as ak

    if isinstance(layout, ak.contents.EmptyArray):
        return _regular_offsets(0, 0), _np.empty(0, dtype=default_empty_dtype)
    if isinstance(layout, ak.contents.NumpyArray) and layout.data.ndim == 2:
        return _flatten_table(_np.asarray(layout.data))
    if isinstance(layout, ak.contents.ListOffsetArray):
        offsets = _np.asarray(layout.offsets.data)
        n_values = None
    elif isinstance(layout, ak.contents.RegularArray):
        offsets = _regular_offsets(layout.length, layout.size)
        n_values = layout.length * layout.size
    else:
        return None
    if isinstance(layout.content, ak.contents.EmptyArray):
        return offsets, _np.empty(0, dtype=default_empty_dtype)
    if isinstance(layout.content, ak.contents.NumpyArray) and layout.content.data.ndim == 1:
        return offsets, _np.asarray(layout.content.data)[:n_values]
    return None


def _awkward_to_jagged(x: Any, default_empty_dtype: Any, label: str):
    import awkward as ak

    buffers = _awkward_jagged_buffers(x.layout, default_empty_dtype)
    if buffers is not None:
        return buffers

    if x.layout.is_option:
        x = _without_nulls(x, 0, label, "list-level ")
    # Nulls may also hide below a ListArray, IndexedArray or RegularArray.
    if _has_option_content(x.layout) or ak.any(ak.is_none(x, axis=-1)):
        x = _without_nulls(x, -1, label, "element-level ")
    layout = ak.to_packed(x).layout
    buffers = _awkward_jagged_buffers(layout, default_empty_dtype)
    if buffers is None:
        raise TypeError(
            f"{label}: expected a 1-level jagged numeric/boolean Awkward Array, got layout {type(layout).__name__}"
        )
    return buffers


# PyArrow


def _combine_chunks(x: Any) -> Any:
    import pyarrow as pa

    return x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x


def _is_arrow_list(x: Any) -> bool:
    import pyarrow as pa

    return pa.types.is_list(x.type) or pa.types.is_large_list(x.type)


def _arrow_list_parts(array: Any, label: str) -> tuple[_np.ndarray, Any]:
    """Returns the offsets, shifted to start at 0, and the PyArrow values of a list array."""
    if array.null_count != 0:
        raise RjrValueError(f"{label}: list-level nulls in PyArrow ListArray are not supported")
    offsets = array.offsets.to_numpy(zero_copy_only=False)
    start, stop = (int(offsets[0]), int(offsets[-1])) if len(offsets) > 0 else (0, 0)
    return offsets if start == 0 else offsets - start, array.values.slice(start, stop - start)


def _arrow_struct_columns(array: Any, fields: list[str], label: str, what: str) -> list[_np.ndarray]:
    columns = []
    for field in fields:
        column = array.field(field)
        if column.null_count != 0:
            raise RjrValueError(f"{label}.{field}: field-level nulls in {what} are not supported")
        columns.append(column.to_numpy(zero_copy_only=False))
    return columns


# Any library


def _is_jagged_input(x: Any) -> bool:
    if isinstance(x, tuple) and len(x) == 2:
        return True
    if _is_awkward(x):
        return x.ndim >= 2
    if _is_arrow(x):
        return _is_arrow_list(x)
    return isinstance(x, _np.ndarray) and x.ndim == 2


def _as_jagged(x: Any, *, default_empty_dtype=_np.float64, label: str = "input"):
    """Extracts ``(offsets, values, kind)`` from an Awkward Array, PyArrow List/LargeListArray,
    ``(offsets, values)`` tuple, or 2D NumPy array without copying contiguous buffers."""
    if isinstance(x, tuple) and len(x) == 2:
        offsets, values = x
        return (
            _as_numpy_checked(offsets, f"{label}.offsets"),
            _as_numpy_checked(values, f"{label}.values"),
            "numpy",
        )
    if _is_awkward(x):
        offsets, values = _awkward_to_jagged(x, default_empty_dtype, label)
        return offsets, values, "awkward"
    if _is_arrow(x):
        if not _is_arrow_list(x):
            raise TypeError(
                f"{label}: expected PyArrow ListArray or LargeListArray, got {type(x).__name__}"
            )
        offsets, values = _arrow_list_parts(_combine_chunks(x), label)
        if values.null_count != 0:
            raise RjrValueError(
                f"{label}: element-level nulls in PyArrow ListArray values are not supported"
            )
        return offsets, values.to_numpy(zero_copy_only=False), "arrow"
    if isinstance(x, _np.ndarray) and x.ndim == 2:
        offsets, values = _flatten_table(_reject_masked_numpy(x, label))
        return offsets, values, "numpy"
    raise TypeError(
        f"{label}: expected an Awkward Array, PyArrow ListArray/LargeListArray, or (offsets, values) tuple; "
        f"got {type(x).__name__}"
    )


def _as_flat(x: Any, label: str = "input"):
    """Extracts ``(values_1d, kind)`` from a NumPy, Awkward, PyArrow array, or sequence."""
    if _is_awkward(x):
        import awkward as ak

        if x.layout.is_option:
            x = _without_nulls(x, 0, label)
        if isinstance(x.layout, ak.contents.NumpyArray) and x.layout.data.ndim == 1:
            return _np.asarray(x.layout.data), "awkward"
        if isinstance(x.layout, ak.contents.EmptyArray):
            return _np.empty(0, dtype=_np.float64), "awkward"
        return _as_numpy_checked(ak.to_numpy(x), label), "awkward"
    if _is_arrow(x):
        array = _combine_chunks(x)
        if array.null_count != 0:
            raise RjrValueError(f"{label}: nulls in PyArrow array are not supported")
        return array.to_numpy(zero_copy_only=False), "arrow"
    return _as_numpy_checked(x, label), "numpy"


def _as_flat_columns(columns, labels: list[str]) -> list[_np.ndarray]:
    return [_as_flat(column, label)[0] for column, label in zip(columns, labels)]


def _active_values(offsets: _np.ndarray, values: _np.ndarray) -> _np.ndarray:
    """Returns the part of ``values`` that ``offsets`` refer to."""
    if len(offsets) == 0:
        return values[:0]
    start, stop = int(offsets[0]), int(offsets[-1])
    if start < 0 or stop < start or stop > len(values):
        raise RjrValueError(
            f"jagged offsets slice [{start}:{stop}] out of bounds for values of length {len(values)}"
        )
    return values[start:stop]


def _normalize_offsets(offsets: _np.ndarray) -> _np.ndarray:
    """Returns ``int64`` offsets that start at 0."""
    offsets = _as_numpy_checked(offsets, "offsets", dtype=_np.int64)
    if len(offsets) == 0:
        return _np.zeros(1, dtype=_np.int64)
    start = int(offsets[0])
    return offsets if start == 0 else offsets - start


def _align_jagged(parts: list[tuple[_np.ndarray, _np.ndarray]], labels: list[str]):
    """Returns shared offsets and the values of ``(offsets, values)`` parts with equal list lengths."""
    first_offsets, first_values = parts[0]
    if (
        all(o is first_offsets or _np.array_equal(o, first_offsets) for o, _ in parts[1:])
        and len(first_offsets) > 0
        and int(first_offsets[0]) == 0
        and all(len(v) == len(first_values) for _, v in parts[1:])
        and int(first_offsets[-1]) <= len(first_values)
    ):
        return first_offsets, [v for _, v in parts]

    shared_offsets = _normalize_offsets(first_offsets)
    aligned = [_active_values(first_offsets, first_values)]
    for (offsets, values), label in zip(parts[1:], labels[1:]):
        if not _np.array_equal(_normalize_offsets(offsets), shared_offsets):
            raise RjrValueError(f"{label}: jagged offsets do not match primary array offsets")
        aligned.append(_active_values(offsets, values))
    return shared_offsets, aligned


# ---------------------------------------------------------------------------
# Four-vector collections and MET
# ---------------------------------------------------------------------------

# Accepted field names of each component, the preferred one first.
_PT_ETA_PHI_M_FIELDS = (("pt", "PT", "pT"), ("eta", "Eta"), ("phi", "Phi"), ("mass", "m", "M"))
_PX_PY_PZ_E_FIELDS = (
    ("px", "Px", "PX", "x", "X"),
    ("py", "Py", "PY", "y", "Y"),
    ("pz", "Pz", "PZ", "z", "Z"),
    ("e", "E", "energy", "Energy", "t", "T"),
)
_MET_PT_PHI_FIELDS = (("pt", "PT", "pT", "MET"), ("phi", "Phi", "MET_phi"))
_MET_X_Y_FIELDS = (
    ("px", "Px", "PX", "x", "X", "met_x", "MET_x"),
    ("py", "Py", "PY", "y", "Y", "met_y", "MET_y"),
)


def _field_names(obj: Any) -> set[str]:
    """Returns the field names of an Awkward, PyArrow struct, or Mapping object, if it has any."""
    if _is_awkward(obj):
        return set(obj.fields)
    if _is_arrow(obj):
        import pyarrow as pa

        return {field.name for field in obj.type} if pa.types.is_struct(obj.type) else set()
    return set(obj.keys()) if isinstance(obj, Mapping) else set()


def _pick_fields(available: set[str], components: tuple[tuple[str, ...], ...], label: str) -> list[str]:
    """Returns the available field name of each component."""
    picked = []
    for candidates in components:
        field = next((c for c in candidates if c in available), None)
        if field is None:
            raise KeyError(
                f"{label}: missing field (expected one of {candidates}, found {sorted(available)})"
            )
        picked.append(field)
    return picked


def _pick_four_vector_fields(available: set[str], label: str, *, cartesian: bool) -> list[str]:
    return _pick_fields(available, _PX_PY_PZ_E_FIELDS if cartesian else _PT_ETA_PHI_M_FIELDS, label)


def _align_components(components, labels: list[str]):
    """Extracts jagged component columns as ``((offsets, *components), kind)``."""
    parts = [_as_jagged(component, label=label) for component, label in zip(components, labels)]
    offsets, values = _align_jagged([(o, v) for o, v, _ in parts], labels)
    return (offsets, *values), parts[0][2]


def _empty_collection(offsets: _np.ndarray):
    empty = _np.empty(0, dtype=_np.float64)
    return offsets, empty, empty, empty, empty


def _extract_collection(
    obj: Any,
    name: str,
    n_events_hint: int | None = None,
    *,
    cartesian: bool = False,
):
    """Extracts ``((offsets, c0, c1, c2, c3), kind)`` from:
    - ``None`` (empty collection for ``n_events_hint`` events),
    - 5-tuple ``(offsets, c0, c1, c2, c3)`` of NumPy arrays,
    - 4-tuple ``(c0, c1, c2, c3)`` of jagged Awkward / PyArrow / ``(offsets, values)`` arrays,
    - Awkward ``Array`` of records with ``pt/eta/phi/(mass|m)`` (or ``px/py/pz/e``) fields,
    - PyArrow ``ListArray`` / ``LargeListArray`` of structs with those fields,
    - Mapping ``{"pt": ..., "eta": ..., "phi": ..., "mass"|"m": ...[, "offsets": ...]}``.
    """
    if obj is None:
        if n_events_hint is None:
            raise RjrValueError(
                f"{name}: cannot be None without another collection defining n_events"
            )
        return _empty_collection(_regular_offsets(n_events_hint, 0)), "numpy"

    if isinstance(obj, tuple):
        if len(obj) == 5:
            labels = [f"{name}.offsets", *(f"{name}[{i}]" for i in range(1, 5))]
            checked = tuple(_as_numpy_checked(col, lbl) for col, lbl in zip(obj, labels))
            return checked, "numpy"
        if len(obj) == 4:
            return _align_components(obj, [f"{name}[{i}]" for i in range(4)])
        raise TypeError(
            f"{name}: tuple must be (offsets, c0, c1, c2, c3) or (c0, c1, c2, c3); got len {len(obj)}"
        )

    if _is_awkward(obj):
        return _extract_awkward_collection(obj, name, cartesian=cartesian), "awkward"

    if _is_arrow(obj):
        import pyarrow as pa

        if _is_arrow_list(obj):
            offsets, structs = _arrow_list_parts(_combine_chunks(obj), name)
            if pa.types.is_struct(structs.type):
                if structs.null_count != 0:
                    raise RjrValueError(
                        f"{name}: struct-level nulls in PyArrow ListArray are not supported"
                    )
                fields = _pick_four_vector_fields(_field_names(structs), name, cartesian=cartesian)
                columns = _arrow_struct_columns(structs, fields, name, "PyArrow struct array")
                return (offsets, *columns), "arrow"
        raise TypeError(
            f"{name}: expected PyArrow ListArray/LargeListArray of structs with 4-vector fields, "
            f"got {type(obj).__name__}"
        )

    if isinstance(obj, Mapping):
        available = _field_names(obj)
        fields = _pick_four_vector_fields(available, name, cartesian=cartesian)
        if "offsets" in available:
            columns = [_as_numpy_checked(obj[f], f"{name}.{f}") for f in ("offsets", *fields)]
            return tuple(columns), "numpy"
        return _align_components([obj[f] for f in fields], [f"{name}.{f}" for f in fields])

    raise TypeError(
        f"{name}: expected (offsets, c0, c1, c2, c3) tuple, (c0, c1, c2, c3) jagged tuple, "
        f"Awkward Array, PyArrow ListArray of structs, or Mapping; got {type(obj).__name__}"
    )


def _extract_awkward_collection(array: Any, name: str, *, cartesian: bool):
    """Extracts ``(offsets, c0, c1, c2, c3)`` from jagged records or jagged lists of 4 numbers."""
    import awkward as ak

    if array.layout.is_option:
        array = _without_nulls(array, 0, name, "list-level ")
    if _has_option_content(array.layout):
        array = _without_nulls(array, -1, name, "record-level ")

    if array.fields:
        fields = _pick_four_vector_fields(set(array.fields), name, cartesian=cartesian)
        components = [array[f] for f in fields]
        return _align_components(components, [f"{name}.{f}" for f in fields])[0]

    # Without fields: no events, only empty lists (e.g. ak.Array([[], []])), or lists of (c0, c1, c2, c3).
    layout = ak.to_packed(array).layout
    if isinstance(layout, ak.contents.EmptyArray):
        return _empty_collection(_regular_offsets(0, 0))
    content = getattr(layout, "content", None)
    has_no_content = isinstance(content, ak.contents.EmptyArray)
    if isinstance(layout, ak.contents.ListOffsetArray):
        offsets = _np.asarray(layout.offsets.data)
        if has_no_content:
            return _empty_collection(offsets)
        if (
            isinstance(content, ak.contents.RegularArray)
            and content.size == 4
            and isinstance(content.content, ak.contents.NumpyArray)
        ):
            table = _np.asarray(content.content.data).reshape(-1, 4)
            return offsets, *_split_columns(table)
    if isinstance(layout, ak.contents.RegularArray) and (has_no_content or layout.size == 0):
        return _empty_collection(_regular_offsets(layout.length, 0))
    raise TypeError(
        f"{name}: expected an Awkward Array of records with 4-vector fields, "
        f"got layout {type(layout).__name__}"
    )


def _extract_met_columns(met_pt: Any, met_phi: Any, *, cartesian: bool = False):
    """Extracts ``((c0, c1), kind)`` from two columns, a 2-tuple, named fields, or an ``(N, 2)`` array."""
    if met_phi is not None:
        components, labels = (met_pt, met_phi), ["met_pt", "met_phi"]
    elif isinstance(met_pt, tuple) and len(met_pt) == 2:
        components, labels = met_pt, ["met[0]", "met[1]"]
    elif isinstance(met_pt, _np.ndarray) and met_pt.ndim == 2 and met_pt.shape[1] == 2:
        c0, c1 = _split_columns(_reject_masked_numpy(met_pt, "met"))
        return (c0, c1), "numpy"
    else:
        met = _without_record_nulls(met_pt, "met")
        if not (_is_awkward(met) or isinstance(met, Mapping) or _field_names(met)):
            raise TypeError(
                "met: pass (met_pt, met_phi) as two arguments or a 2-tuple / Awkward record / PyArrow struct"
            )
        fields = _pick_fields(
            _field_names(met), _MET_X_Y_FIELDS if cartesian else _MET_PT_PHI_FIELDS, "met"
        )
        if _is_arrow(met):
            return _arrow_struct_columns(met, fields, "met", "PyArrow struct"), "arrow"
        components, labels = [met[f] for f in fields], [f"met.{f}" for f in fields]
    c0, kind = _as_flat(components[0], labels[0])
    c1, _ = _as_flat(components[1], labels[1])
    return (c0, c1), kind


def _without_record_nulls(obj: Any, label: str) -> Any:
    """Prepares one record per event for field access; Awkward and PyArrow nulls are rejected."""
    if _is_awkward(obj) and obj.layout.is_option:
        return _without_nulls(obj, 0, label)
    if _is_arrow(obj):
        obj = _combine_chunks(obj)
        if obj.null_count != 0:
            raise RjrValueError(f"{label}: struct-level nulls in PyArrow array are not supported")
    return obj


def _extract_flat_four_vectors(obj: Any, name: str, *, cartesian: bool = False) -> list[_np.ndarray]:
    """Extracts 4 aligned 1D NumPy arrays ``[c0, c1, c2, c3]`` for a flat per-event
    four-vector column (used by ``LabTree.analyze_batch``)."""
    if isinstance(obj, tuple) and len(obj) == 4:
        return _as_flat_columns(obj, [f"{name}[{i}]" for i in range(4)])

    obj = _without_record_nulls(obj, name)
    available = _field_names(obj)
    if available or isinstance(obj, Mapping):
        fields = _pick_four_vector_fields(available, name, cartesian=cartesian)
        if _is_arrow(obj):
            return _arrow_struct_columns(obj, fields, name, "PyArrow struct")
        return _as_flat_columns([obj[f] for f in fields], [f"{name}.{f}" for f in fields])
    if _is_arrow(obj):
        raise TypeError(f"{name}: expected PyArrow StructArray with 4-vector fields")

    if _is_awkward(obj):
        import awkward as ak

        table = _as_numpy_checked(ak.to_numpy(obj), name)
        expected = "expected Awkward record array with 4-vector fields or (N, 4) array"
    else:
        table = _as_numpy_checked(obj, name)
        expected = (
            "expected 4-tuple of 1D arrays, (N, 4) array, Awkward record array, "
            f"PyArrow StructArray, or Mapping; got {type(obj).__name__}"
        )
    if table.ndim != 2 or table.shape[1] != 4:
        raise TypeError(f"{name}: {expected}")
    return _split_columns(table)


def _is_four_vector_column(obj: Any, *, cartesian: bool) -> bool:
    """Heuristic distinguishing a 4-component invisible 4-vector column from a 2-component MET column."""
    if isinstance(obj, tuple):
        return len(obj) == 4
    if isinstance(obj, _np.ndarray):
        return obj.ndim == 2 and obj.shape[1] == 4
    try:
        _pick_four_vector_fields(_field_names(obj), "inv", cartesian=cartesian)
    except KeyError:
        return False
    return True


def _extract_lab_tree_columnar(
    topo: dict[str, Any],
    events: Mapping[Any, Any],
    cartesian: bool,
):
    """Internal helper invoked by ``LabTree.analyze_batch`` for columnar Mapping inputs.

    Supports both:
      - Flat mappings keyed by frame/group name or ID, e.g.
        ``{"Va": va_col, "Vb": vb_col, "INV": met_col}``, and
      - Structured mappings with any subset of
        ``{"visible": ..., "combinatoric": ..., "invisible_met": ..., "invisible_four_vector": ...}``.

    Returns ``(n_events, visible, combinatoric, invisible_met, invisible_four_vector)``, where each
    list holds one ``(frame or group ID, *columns)`` tuple per entry.
    """
    frames_by_name = {f["name"]: f for f in topo["frames"]}
    groups_by_name = {g["name"]: g for g in topo["groups"]}
    visible: list[tuple] = []
    combinatoric: list[tuple] = []
    invisible_met: list[tuple] = []
    invisible_four_vector: list[tuple] = []
    n_events: int | None = None

    def resolve(key: Any, what: str, by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if isinstance(key, str):
            if key in by_name:
                return by_name[key]
            raise UnknownIdError(f"unknown {what} name {key!r}")
        if isinstance(key, int) and not isinstance(key, bool):
            for entry in topo[f"{what}s"]:
                if entry["id"] == key:
                    return entry
            raise UnknownIdError(f"unknown {what} ID {key}")
        raise TypeError(f"expected {what} name (str) or ID (int), got {type(key).__name__}")

    def check_n_events(n: int, label: str) -> None:
        nonlocal n_events
        if n_events is None:
            n_events = n
        elif n != n_events:
            raise RjrValueError(
                f"{label}: event count ({n}) does not match previous columns ({n_events})"
            )

    def add_four_vectors(
        target: list[tuple], frame_or_group: dict[str, Any], label: str, column: Any
    ) -> None:
        components = _extract_flat_four_vectors(column, label, cartesian=cartesian)
        check_n_events(len(components[0]), label)
        target.append((frame_or_group["id"], *components))

    def add_combinatoric(group: dict[str, Any], label: str, column: Any) -> None:
        columns, _ = _extract_collection(column, label, n_events, cartesian=cartesian)
        check_n_events(max(len(columns[0]) - 1, 0), label)
        combinatoric.append((group["id"], *columns))

    def add_met(group: dict[str, Any], label: str, column: Any) -> None:
        components, _ = _extract_met_columns(column, None, cartesian=cartesian)
        check_n_events(len(components[0]), label)
        invisible_met.append((group["id"], *components))

    def structured_groups(section: str, kind: str, description: str):
        for key, column in (events.get(section) or {}).items():
            group = resolve(key, "group", groups_by_name)
            if group["kind"] != kind:
                raise RjrValueError(f"{key!r} is not {description} group")
            yield group, str(key), column

    structured_keys = {"visible", "combinatoric", "invisible_met", "invisible_four_vector"}
    is_structured = len(events) > 0 and all(
        isinstance(key, str)
        and key in structured_keys
        and key not in frames_by_name
        and key not in groups_by_name
        and (events[key] is None or isinstance(events[key], Mapping))
        for key in events
    )

    if is_structured:
        for key, column in (events.get("visible") or {}).items():
            add_four_vectors(visible, resolve(key, "frame", frames_by_name), str(key), column)
        for group, label, column in structured_groups("combinatoric", "Combinatoric", "a combinatoric"):
            add_combinatoric(group, label, column)
        for group, label, column in structured_groups("invisible_met", "Invisible", "an invisible"):
            add_met(group, label, column)
        for group, label, column in structured_groups(
            "invisible_four_vector", "Invisible", "an invisible"
        ):
            add_four_vectors(invisible_four_vector, group, label, column)
        return n_events or 0, visible, combinatoric, invisible_met, invisible_four_vector

    for key, column in events.items():
        if not isinstance(key, str):
            raise RjrValueError(
                f"integer key {key!r} is ambiguous in flat columnar mapping; pass string names "
                f"or a structured {{'visible': ..., 'combinatoric': ..., 'invisible_met': ...}} dict"
            )
        frame = frames_by_name.get(key)
        group = groups_by_name.get(key)
        if frame is not None and group is not None:
            raise RjrValueError(
                f"key {key!r} matches both a frame and a group; use structured "
                f"{{'visible': ..., 'combinatoric': ..., 'invisible_met': ...}} dict"
            )
        if frame is not None:
            add_four_vectors(visible, frame, key, column)
        elif group is None:
            raise UnknownIdError(f"unknown frame or group name {key!r}")
        elif group["kind"] == "Combinatoric":
            add_combinatoric(group, key, column)
        elif _is_four_vector_column(column, cartesian=cartesian):
            add_four_vectors(invisible_four_vector, group, key, column)
        else:
            add_met(group, key, column)
    return n_events or 0, visible, combinatoric, invisible_met, invisible_four_vector


# ---------------------------------------------------------------------------
# Output packing
# ---------------------------------------------------------------------------


def _wrap_flat(values: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(ak.contents.NumpyArray(values))
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.array(values)
    return values


def _wrap_jagged(offsets: _np.ndarray, values: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(values)
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.LargeListArray.from_arrays(offsets, pa.array(values))
    return offsets, values


def _resolve_output_kind(
    output_format: Literal["auto", "numpy", "awkward", "arrow"],
    *detected_kinds: str,
) -> str:
    if output_format == "auto":
        return next((kind for kind in detected_kinds if kind != "numpy"), "numpy")
    if output_format in ("numpy", "awkward", "arrow"):
        return output_format
    raise RjrValueError(
        f"output_format must be 'auto', 'numpy', 'awkward', or 'arrow'; got {output_format!r}"
    )


def _pack_result(result_type, raw: dict[str, Any], kind: str):
    """Wrap raw solver output columns in the requested array format.

    Jagged index columns arrive from the extension as ``(offsets, values)`` tuples.
    """
    packed = []
    for name in result_type._fields:
        column = raw[name]
        if isinstance(column, tuple):
            offsets, values = column
            packed.append(_wrap_jagged(offsets, values, kind))
        else:
            packed.append(_wrap_flat(column, kind))
    return result_type(*packed)


# ---------------------------------------------------------------------------
# Interop helpers (matching hep-columns)
# ---------------------------------------------------------------------------


def _jagged_parts(offsets_or_jagged: Any, values: Any) -> tuple[_np.ndarray, _np.ndarray]:
    offsets = offsets_or_jagged
    if values is None:
        offsets, values, _ = _as_jagged(offsets_or_jagged)
    return (
        _as_numpy_checked(offsets, "offsets", dtype=_np.int64),
        _as_numpy_checked(values, "values"),
    )


def to_awkward(offsets_or_jagged: Any, values: Any = None):
    """Wraps ``(offsets, values)`` as an Awkward ``ListOffsetArray`` zero-copy."""
    _needs("awkward", "to_awkward()")
    if values is None and _is_awkward(offsets_or_jagged):
        return offsets_or_jagged
    offsets, flat_values = _jagged_parts(offsets_or_jagged, values)
    return _wrap_jagged(offsets, flat_values, "awkward")


def to_arrow(offsets_or_jagged: Any, values: Any = None):
    """Wraps ``(offsets, values)`` as a PyArrow ``LargeListArray``."""
    _needs("pyarrow", "to_arrow()")
    if values is None and _is_arrow(offsets_or_jagged):
        return offsets_or_jagged
    offsets, flat_values = _jagged_parts(offsets_or_jagged, values)
    return _wrap_jagged(offsets, flat_values, "arrow")


# ---------------------------------------------------------------------------
# Public columnar batch & convenience wrappers
# ---------------------------------------------------------------------------


def jets_leps_isr_batch(
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    jet_is_btag=None,
    parallel: bool = True,
    *,
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> JetsLepsIsrResult:
    """GIL-released columnar ``JetsLeps_ISR`` batch solver on raw NumPy arrays.

    Zero-copy borrows contiguous ``float32`` and ``float64`` NumPy arrays and widens ``float32``
    to ``float64`` in registers. Events with ``Njet == 0``, empty ``S`` (e.g. 1 jet, 0 leptons),
    or ``mask[i] == False`` are marked with ``valid[i] = False``, ``NaN`` float observables,
    ``0`` counts, and empty index lists. Pass ``on_error="invalid"`` to mark events failing
    input validation (non-finite inputs, ``Njet > MAX_JETS``, or trial-cap exhaustion) as
    invalid instead of raising.
    """
    columns = _as_numpy_columns(
        jet_offsets=jet_offsets,
        jet_pt=jet_pt,
        jet_eta=jet_eta,
        jet_phi=jet_phi,
        jet_m=jet_m,
        lep_offsets=lep_offsets,
        lep_pt=lep_pt,
        lep_eta=lep_eta,
        lep_phi=lep_phi,
        lep_m=lep_m,
        met_pt=met_pt,
        met_phi=met_phi,
    )
    raw = _ext.jets_leps_isr_batch(
        *columns,
        None if jet_is_btag is None else _as_numpy_checked(jet_is_btag, "jet_is_btag"),
        parallel,
        mask=None if mask is None else _as_numpy_checked(mask, "mask"),
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    return _pack_result(JetsLepsIsrResult, raw, "numpy")


def leps_isr_batch(
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    parallel: bool = True,
    *,
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> LepsIsrResult:
    """GIL-released columnar ``Leps_ISR`` batch solver on raw NumPy arrays.

    Events with ``Njet == 0``, ``Nlep < 2``, or ``mask[i] == False`` are handled gracefully
    with ``valid[i] = False``, ``NaN`` float observables, ``0`` counts, and empty index lists.
    """
    columns = _as_numpy_columns(
        jet_offsets=jet_offsets,
        jet_pt=jet_pt,
        jet_eta=jet_eta,
        jet_phi=jet_phi,
        jet_m=jet_m,
        lep_offsets=lep_offsets,
        lep_pt=lep_pt,
        lep_eta=lep_eta,
        lep_phi=lep_phi,
        lep_m=lep_m,
        met_pt=met_pt,
        met_phi=met_phi,
    )
    raw = _ext.leps_isr_batch(
        *columns,
        parallel,
        mask=None if mask is None else _as_numpy_checked(mask, "mask"),
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    return _pack_result(LepsIsrResult, raw, "numpy")


def jets_leps_isr(
    jets,
    leptons,
    met_pt,
    met_phi=None,
    *,
    jet_is_btag=None,
    parallel: bool = True,
    output_format: Literal["auto", "numpy", "awkward", "arrow"] = "auto",
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> JetsLepsIsrResult:
    """High-level columnar ``JetsLeps_ISR`` solver for NumPy, Awkward Array, and PyArrow.

    ``jets`` and ``leptons`` may each be:
      - an Awkward ``Array`` (including Coffea NanoEvents / vector subclasses) with
        ``pt``/``eta``/``phi``/(``mass`` or ``m``) fields (or ``px``/``py``/``pz``/``E`` when ``cartesian=True``),
      - a PyArrow ``ListArray``/``LargeListArray`` of structs with ``pt``/``eta``/``phi``/``mass``,
      - a 5-tuple ``(offsets, pt, eta, phi, m)`` of NumPy arrays,
      - a 4-tuple ``(pt, eta, phi, m)`` of jagged Awkward/PyArrow/``(offsets, values)`` arrays, or
      - ``None`` for ``leptons`` (0 leptons in every event).

    ``met_pt`` and ``met_phi`` may be passed as two 1D arrays, or ``met_pt`` alone as a
    ``(met_pt, met_phi)`` tuple, Awkward record array, or PyArrow struct array. When
    ``cartesian_met=True``, MET components are interpreted as Cartesian ``(px, py)``.
    """
    met, met_kind = _extract_met_columns(met_pt, met_phi, cartesian=cartesian_met)
    n_events = len(met[0])
    jet_columns, jet_kind = _extract_collection(jets, "jets", n_events, cartesian=cartesian)
    lep_columns, lep_kind = _extract_collection(leptons, "leptons", n_events, cartesian=cartesian)

    btags = None
    if jet_is_btag is not None:
        if _is_jagged_input(jet_is_btag):
            btag_offsets, btags, _ = _as_jagged(
                jet_is_btag, default_empty_dtype=_np.bool_, label="jet_is_btag"
            )
            jet_offsets, jet_pt, jet_eta, jet_phi, jet_m = jet_columns
            jet_offsets, aligned = _align_jagged(
                [
                    (jet_offsets, jet_pt),
                    (jet_offsets, jet_eta),
                    (jet_offsets, jet_phi),
                    (jet_offsets, jet_m),
                    (btag_offsets, btags),
                ],
                ["jets.pt", "jets.eta", "jets.phi", "jets.m", "jet_is_btag"],
            )
            jet_pt, jet_eta, jet_phi, jet_m, btags = aligned
            jet_columns = (jet_offsets, jet_pt, jet_eta, jet_phi, jet_m)
        else:
            btags, _ = _as_flat(jet_is_btag, "jet_is_btag")

    raw = _ext.jets_leps_isr_batch(
        *jet_columns,
        *lep_columns,
        *met,
        btags,
        parallel,
        mask=None if mask is None else _as_flat(mask, "mask")[0],
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    kind = _resolve_output_kind(output_format, jet_kind, lep_kind, met_kind)
    return _pack_result(JetsLepsIsrResult, raw, kind)


def leps_isr(
    jets,
    leptons,
    met_pt,
    met_phi=None,
    *,
    parallel: bool = True,
    output_format: Literal["auto", "numpy", "awkward", "arrow"] = "auto",
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> LepsIsrResult:
    """High-level columnar ``Leps_ISR`` solver for NumPy, Awkward Array, and PyArrow.

    Accepts the same container formats as :func:`jets_leps_isr`; events with ``Njet == 0``
    or ``Nlep < 2`` are returned with ``valid[i] = False``.
    """
    met, met_kind = _extract_met_columns(met_pt, met_phi, cartesian=cartesian_met)
    n_events = len(met[0])
    jet_columns, jet_kind = _extract_collection(jets, "jets", n_events, cartesian=cartesian)
    lep_columns, lep_kind = _extract_collection(leptons, "leptons", n_events, cartesian=cartesian)

    raw = _ext.leps_isr_batch(
        *jet_columns,
        *lep_columns,
        *met,
        parallel,
        mask=None if mask is None else _as_flat(mask, "mask")[0],
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    kind = _resolve_output_kind(output_format, lep_kind, jet_kind, met_kind)
    return _pack_result(LepsIsrResult, raw, kind)


def solve_jets_leps_isr(
    jets,
    leptons,
    met,
    met_phi: float | None = None,
    *,
    cartesian: bool = False,
    jet_is_btag=None,
    max_trials: int | None = None,
) -> JetsLepsIsrEvent:
    """Single-event ``JetsLeps_ISR`` convenience wrapper accepting either
    ``(jets, leptons, met)`` or ``(jets, leptons, met_pt, met_phi)``.

    When ``met_phi`` is provided, ``(met, met_phi)`` is always converted as polar
    ``(pt, phi)`` via :meth:`Vec3.from_pt_phi` even when ``cartesian=True`` is set
    for the jet/lepton four-vectors.
    """
    met_arg = Vec3.from_pt_phi(met, met_phi) if met_phi is not None else met
    return jets_leps_isr_event(
        jets,
        leptons,
        met_arg,
        cartesian=cartesian,
        jet_is_btag=jet_is_btag,
        max_trials=max_trials,
    )


def __getattr__(name: str) -> Any:
    if name == "diagnostics":
        import importlib

        return importlib.import_module(f"{__name__}.diagnostics")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
