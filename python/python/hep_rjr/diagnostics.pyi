from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import os
from typing import Any, Literal, TypeAlias

import numpy as np

from . import (
    EventTrace,
    JetsLepsIsrEvent,
    JetsLepsIsrResult,
    LabTree,
    LepsIsrEvent,
    LepsIsrResult,
    SolvedTree,
    TreeBuilder,
)

PathLike: TypeAlias = str | os.PathLike[str]

_ResultLike: TypeAlias = (
    JetsLepsIsrResult
    | LepsIsrResult
    | Mapping[str, Any]
    | Sequence[JetsLepsIsrEvent | LepsIsrEvent | EventTrace]
    | None
)
_TraceLike: TypeAlias = EventTrace | SolvedTree
_TreeLike: TypeAlias = LabTree | TreeBuilder | Mapping[str, Any]
_TreeSeriesEntry: TypeAlias = tuple[LabTree, Sequence[Any], str | int | Callable[[SolvedTree], float]]
_JigsawSeriesValue: TypeAlias = Sequence[float] | np.ndarray[Any, Any] | Any | _TreeSeriesEntry

_Bins1D: TypeAlias = int | Sequence[float] | np.ndarray[Any, Any]
_BinsPair: TypeAlias = _Bins1D | tuple[_Bins1D, _Bins1D]

__all__ = [
    "isr_plateau",
    "combinatoric_margin",
    "jigsaw_comparison",
    "correlation_matrix",
    "boost_ladder",
    "candidate_sensitivity",
    "overview",
    "tree_diagram",
    "resolution_profile",
    "combinatoric_efficiency",
]

def isr_plateau(
    result: _ResultLike,
    *,
    pt_range: tuple[float, float] | None = None,
    risr_range: tuple[float, float] | None = None,
    bins: _BinsPair = (36, 36),
    profile_bins: _Bins1D | None = None,
    reference_ratio: float | None = None,
    reference_label: str | None = None,
    show_profile: bool = True,
    show_iqr: bool = True,
    palette: str = "viridis",
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def combinatoric_margin(
    traces: Sequence[EventTrace] | None = None,
    *,
    groups: Mapping[str, Sequence[EventTrace]] | None = None,
    bins: _Bins1D = 30,
    x_range: tuple[float, float] | None = None,
    ambiguous_threshold: float | None = 0.03,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def jigsaw_comparison(
    series: Mapping[str, _JigsawSeriesValue],
    *,
    bins: _Bins1D = 36,
    x_range: tuple[float, float] | None = None,
    x_title: str = "Reconstructed mass scale [GeV]",
    y_title: str | None = None,
    normalize: bool = True,
    ratio: bool = True,
    ratio_range: tuple[float, float] = (0.0, 2.2),
    reference_lines: Mapping[str, float] | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def correlation_matrix(
    result: _ResultLike,
    *,
    traces: Sequence[EventTrace] | None = None,
    observables: Mapping[str, Any] | Sequence[tuple[str, str]] | None = None,
    method: Literal["pearson", "spearman"] = "pearson",
    palette: str = "coolwarm",
    dividers: Sequence[int] | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def boost_ladder(
    traces: Sequence[_TraceLike],
    *,
    frames: str | Sequence[str] = ("CM", "S", "X2a", "X2b"),
    quantity: Literal["gamma", "beta"] = "gamma",
    bins: _Bins1D = 36,
    x_range: tuple[float, float] | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    warn_gamma: float | None = 20.0,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def candidate_sensitivity(
    traces: Sequence[EventTrace],
    *,
    rank: int = 1,
    bins: _BinsPair = 32,
    risr_range: tuple[float, float] | None = None,
    mperp_rel_range: tuple[float, float] | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def overview(
    result: _ResultLike,
    *,
    traces: Sequence[EventTrace] | None = None,
    reference_ratio: float | None = None,
    bins: int | Mapping[str, Any] | None = None,
    profile_bins: _Bins1D | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def tree_diagram(
    tree: _TreeLike,
    *,
    show_groups: bool = True,
    show_jigsaws: bool = True,
    show_constraints: bool = True,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def resolution_profile(
    reco: Any,
    truth: Any,
    *,
    x: Any | None = None,
    x_label: str = "Truth observable",
    var_label: str = "Observable",
    mode: Literal["relative", "residual"] = "relative",
    bins: _Bins1D = 20,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    show_iqr: bool = True,
    show_68: bool = True,
    min_bin_count: int = 3,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def combinatoric_efficiency(
    correct_mask: Any,
    x: Any,
    *,
    bins: _Bins1D = 16,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] = (0.0, 1.08),
    x_label: str = "Kinematic variable",
    y_label: str = "Combinatoric efficiency",
    interval: Literal["clopper-pearson", "wilson"] = "clopper-pearson",
    confidence: float = 0.6826894921370859,
    show_band: bool = True,
    reference_efficiency: float | None = None,
    reference_label: str | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...
