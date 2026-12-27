"""Centralized static type aliases, Literal option types, and TypedDict schemas for `fem`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NotRequired, TypeAlias, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from fem.bc.conditions import BoundaryCondition
    from fem.forms.linear import LinearForm
    from fem.space.function_space import FunctionSpace
    from fem.time.impulse import TemporalPointSource
    from fem.transforms.curves import BoundaryCurve

# NumPy dtype array aliases
FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]

# Scalar, vector, and tensor PDE coefficient / field callables
ScalarFieldFn: TypeAlias = Callable[..., FloatArray | float]
ScalarOrFn: TypeAlias = float | int | ScalarFieldFn
CoeffOrTensor: TypeAlias = float | int | FloatArray | Callable[..., FloatArray | float]
VectorCoeff: TypeAlias = Sequence[float] | FloatArray | Callable[..., tuple[FloatArray, ...] | FloatArray]

# Space, boundary-condition, and time-dependent source specifications
SpacePair: TypeAlias = "tuple[FunctionSpace, FunctionSpace]"
SpaceTriple: TypeAlias = "tuple[FunctionSpace, FunctionSpace, FunctionSpace]"
SpaceSpec: TypeAlias = "FunctionSpace | SpacePair | SpaceTriple"
BCSpec: TypeAlias = (
    "BoundaryCondition | Sequence[BoundaryCondition] "
    "| Callable[[float], BoundaryCondition | Sequence[BoundaryCondition] | None] | None"
)
TimeSourceItem: TypeAlias = "ScalarOrFn | LinearForm | TemporalPointSource | Callable[[float], object] | None"
TimeSourceSpec: TypeAlias = "TimeSourceItem | Sequence[TimeSourceItem]"

# Literal option types
CellType: TypeAlias = Literal["triangle", "quad", "tetra"]
MacroMode: TypeAlias = Literal["tri3", "tri12", "quad_diag", "quad_grid_2"]
ContinuityLabel: TypeAlias = Literal["DG", "C0", "C1", "C2"]
SolverBackend: TypeAlias = Literal["auto", "scipy", "pardiso", "dense"]
PreconditionerKind: TypeAlias = Literal["jacobi", "ruiz", "block_cholesky", "block_jacobi", "auto"]
RefineStepsSpec: TypeAlias = int | Literal["auto"]
BiharmonicVariant: TypeAlias = Literal["hessian", "laplacian", "plate"]
NitscheVariant: TypeAlias = Literal["nitsche", "nitsche_symmetric", "nitsche_unsymmetric", "penalty"]
DirichletMethod: TypeAlias = Literal["auto", "strong", "nitsche", "nitsche_unsymmetric", "penalty", "lagrange"]
TestNormKind: TypeAlias = Literal["h2", "adjoint"]
InitialProjectionKind: TypeAlias = Literal["l2_bc", "l2"]
ParabolicMethod: TypeAlias = Literal[
    "backward_euler",
    "be",
    "implicit_euler",
    "bdf1",
    "forward_euler",
    "fe",
    "explicit_euler",
    "crank_nicolson",
    "cn",
    "trapezoidal",
    "rannacher",
    "cn_rannacher",
    "tr_bdf2",
    "trbdf2",
    "bdf2",
    "bdf3",
    "theta",
]
HyperbolicMethod: TypeAlias = Literal[
    "newmark",
    "trapezoidal",
    "average_acceleration",
    "crank_nicolson",
    "generalized_alpha",
    "gen_alpha",
    "chung_hulbert",
    "hht_alpha",
    "hht",
    "bathe",
    "leapfrog",
    "verlet",
    "velocity_verlet",
    "central_difference",
    "explicit",
    "rk4",
]
SolutionComponent: TypeAlias = Literal[
    "value",
    "dx",
    "dy",
    "grad_norm",
    "dxx",
    "dxy",
    "dyy",
    "laplacian",
    "dxxx",
    "dxxy",
    "dxyy",
    "dyyy",
    "d_lap_x",
    "d_lap_y",
    "grad_lap_norm",
]
PlotKind: TypeAlias = Literal["3d", "2d"]
ProjectionMode: TypeAlias = Literal["orthographic", "perspective"]
ToQuadsMode: TypeAlias = bool | Literal["recombine", "split"]
TransfiniteArrangement: TypeAlias = Literal["Alternate", "Left", "Right"]

# Meshing obstacle & embedded-curve specifications
Point2DLike: TypeAlias = tuple[float, float] | Sequence[float] | FloatArray
RectBounds2D: TypeAlias = tuple[tuple[float, float], tuple[float, float]]
ObstacleGeom: TypeAlias = "RectBounds2D | Sequence[Point2DLike] | FloatArray | BoundaryCurve"
ObstacleEntry: TypeAlias = (
    "ObstacleGeom | tuple[ObstacleGeom, float | str | None] | tuple[ObstacleGeom, float | None, str]"
)
ObstacleSpec: TypeAlias = (
    "ObstacleEntry | Sequence[ObstacleEntry] "
    "| Mapping[str, ObstacleGeom | tuple[ObstacleGeom, float | None] "
    "| Sequence[ObstacleGeom | tuple[ObstacleGeom, float | None]] "
    "| tuple[Sequence[ObstacleGeom | tuple[ObstacleGeom, float | None]], float | None]]"
)
EmbedCurveGeom: TypeAlias = "Sequence[Point2DLike] | FloatArray | BoundaryCurve"
EmbedCurveEntry: TypeAlias = (
    "EmbedCurveGeom | tuple[EmbedCurveGeom, float | str | None] | tuple[EmbedCurveGeom, float | None, str]"
)
EmbedCurveSpec: TypeAlias = (
    "EmbedCurveEntry | Sequence[EmbedCurveEntry] | Mapping[str, EmbedCurveGeom | tuple[EmbedCurveGeom, float | None]]"
)


# Structured dictionary return schemas
class ElementInfo(TypedDict):
    name: str
    cell_type: str
    dim: int
    degree: int
    n_dofs: int
    default_quad_order: int
    value_shape: tuple[int, ...]
    continuity_order: int
    continuity: str
    continuous: bool
    discontinuous: bool
    conforming: bool
    nonconforming: bool
    conforming_kind: Literal["conforming", "nonconforming", "discontinuous"]
    macro: bool
    macro_mode: str | None
    curved: bool
    curved_companion: bool
    straight_companion: str | None
    supported_curved_degrees: tuple[int, ...] | None
    h2_compatible: bool
    ultra_weak_test: bool
    max_supported_deriv: int
    cartesian_rect_only: bool
    axis_aligned_only: bool
    uses_geometry_map_in_transform: bool
    has_vertex_dofs: bool
    has_edge_dofs: bool
    has_face_dofs: bool
    has_cell_dofs: bool


class SolutionEvaluation(TypedDict):
    phys_pts: FloatArray
    values: FloatArray
    grads: NotRequired[FloatArray]
    hess: NotRequired[FloatArray]
    d3: NotRequired[FloatArray]


class PointEvaluation(TypedDict):
    values: FloatArray
    grads: NotRequired[FloatArray]
    hess: NotRequired[FloatArray]
    d3: NotRequired[FloatArray]


class StationaryErrorMetrics(TypedDict):
    L2: float
    Linf_nodal: float
    Linf_quad: float
    H1_semi: NotRequired[float]
    H1: NotRequired[float]
    H2_semi: NotRequired[float]
    H3_semi: NotRequired[float]


class ConvergenceStudyResult(TypedDict):
    h: FloatArray
    errors: dict[str, FloatArray]
    rates: dict[str, list[float]]


class TimeSeriesPointEvaluation(TypedDict):
    times: FloatArray
    values: FloatArray
    grads: NotRequired[FloatArray]
    hess: NotRequired[FloatArray]
    d3: NotRequired[FloatArray]


class SpaceTimeErrorMetrics(TypedDict):
    L2_final: float
    Linf_nodal_final: float
    Linf_quad_final: float
    Linf_L2: float
    L2_L2: float
    per_step_L2: FloatArray
    H1_semi_final: NotRequired[float]
    H1_final: NotRequired[float]
    L2_H1_semi: NotRequired[float]
    Linf_H1: NotRequired[float]
    H2_semi_final: NotRequired[float]


__all__ = [
    "ArrayLike",
    "FloatArray",
    "IntArray",
    "BoolArray",
    "ScalarFieldFn",
    "ScalarOrFn",
    "CoeffOrTensor",
    "VectorCoeff",
    "SpacePair",
    "SpaceTriple",
    "SpaceSpec",
    "BCSpec",
    "TimeSourceItem",
    "TimeSourceSpec",
    "CellType",
    "MacroMode",
    "ContinuityLabel",
    "SolverBackend",
    "PreconditionerKind",
    "RefineStepsSpec",
    "BiharmonicVariant",
    "NitscheVariant",
    "DirichletMethod",
    "TestNormKind",
    "InitialProjectionKind",
    "ParabolicMethod",
    "HyperbolicMethod",
    "SolutionComponent",
    "PlotKind",
    "ProjectionMode",
    "ToQuadsMode",
    "TransfiniteArrangement",
    "Point2DLike",
    "RectBounds2D",
    "ObstacleGeom",
    "ObstacleEntry",
    "ObstacleSpec",
    "EmbedCurveGeom",
    "EmbedCurveEntry",
    "EmbedCurveSpec",
    "ElementInfo",
    "SolutionEvaluation",
    "PointEvaluation",
    "StationaryErrorMetrics",
    "ConvergenceStudyResult",
    "TimeSeriesPointEvaluation",
    "SpaceTimeErrorMetrics",
]
