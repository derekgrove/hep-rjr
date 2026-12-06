from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import os
from typing import Any, Literal, TypeAlias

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
ResultLike: TypeAlias = (
    JetsLepsIsrResult
    | LepsIsrResult
    | Mapping[str, Any]
    | Sequence[JetsLepsIsrEvent | LepsIsrEvent | EventTrace]
)
TraceLike: TypeAlias = EventTrace | SolvedTree
TreeLike: TypeAlias = LabTree | TreeBuilder | Mapping[str, Any]
TreeSeriesEntry: TypeAlias = tuple[LabTree, Sequence[Any], str | int | Callable[[SolvedTree], float]]
JigsawSeriesValue: TypeAlias = Sequence[float] | Any | TreeSeriesEntry

Bins1D: TypeAlias = int | Sequence[float]
Bins2D: TypeAlias = int | tuple[Bins1D, Bins1D]

__all__ = [
    "isr_plateau",
    "combinatoric_margin",
    "jigsaw_comparison",
    "correlation_matrix",
    "boost_ladder",
    "candidate_sensitivity",
    "overview",
    "tree_diagram",
]

def isr_plateau(
    result: ResultLike,
    *,
    pt_range: tuple[float, float] | None = None,
    risr_range: tuple[float, float] | None = None,
    bins: Bins2D = (36, 36),
    profile_bins: Bins1D | None = None,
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
    bins: Bins1D = 30,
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
    series: Mapping[str, JigsawSeriesValue],
    *,
    bins: int | Sequence[float] = 36,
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
    result: ResultLike,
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
    traces: Sequence[TraceLike],
    *,
    frames: Sequence[str] = ("CM", "S", "X2a", "X2b"),
    quantity: Literal["gamma", "beta"] = "gamma",
    bins: Bins1D = 36,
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
    bins: Bins1D | tuple[Bins1D, Bins1D] = 32,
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
    result: ResultLike,
    *,
    traces: Sequence[EventTrace] | None = None,
    reference_ratio: float | None = None,
    bins: int | Mapping[str, Any] | None = None,
    profile_bins: Bins1D | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any: ...

def tree_diagram(
    tree: TreeLike,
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
