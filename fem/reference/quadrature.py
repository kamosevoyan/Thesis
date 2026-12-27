"""Exact Gauss-Legendre, Duffy simplex, quad, and HCT macro-triangle quadrature rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from fem.elements.base import FiniteElement
    from fem.transforms.geometry import GeometryMap
    from fem.typing import CellType, FloatArray, IntArray, MacroMode


@dataclass(frozen=True)
class QuadratureRule:
    """Quadrature points and weights on a reference cell."""

    points: FloatArray
    weights: FloatArray
    subcell_ids: IntArray | None = None


_VALID_MACRO_MODES: dict[str, tuple[str | None, ...]] = {
    "triangle": (None, "tri_bary", "tri_ps12"),
    "quad": (None, "quad_grid_2", "quad_grid_3", "quad_diag"),
    "tetra": (None,),
}


def validate_quad_order(order: int, *, min_order: int = 0, context: str = "") -> int:
    """Validate that `order` is an integer >= `min_order` (rejecting bools, floats, and negatives)."""
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        prefix = f"{context}: " if context else ""
        raise TypeError(f"{prefix}quad_order must be an integer, got {type(order).__name__} ({order!r}).")
    val = int(order)
    if val < min_order:
        prefix = f"{context}: " if context else ""
        raise ValueError(f"{prefix}quad_order must be >= {min_order}, got {val}.")
    return val


def geometry_map_degree(geometry_map: GeometryMap | None) -> int:
    """Return the polynomial degree of a geometry map (1 for affine / piecewise-affine / bilinear Q1)."""
    if geometry_map is None or getattr(geometry_map, "is_affine", False):
        return 1
    deg = getattr(geometry_map, "degree", None)
    if deg is not None:
        return int(deg)
    geo_el = getattr(geometry_map, "geo_element", None)
    if geo_el is not None and hasattr(geo_el, "degree"):
        return int(geo_el.degree)
    el = getattr(geometry_map, "element", None)
    if el is not None and hasattr(el, "degree"):
        return int(el.degree)
    # CubicHermiteBoundaryMap or custom smooth curved map
    return 3


def minimum_quad_order(element: FiniteElement, required_deriv: int = 0, geometry_map: GeometryMap | None = None) -> int:
    """Return the minimum quadrature order needed to avoid under-integrating `(element, required_deriv)`."""
    eff_deg = max(int(element.degree) - int(required_deriv), 0)
    min_ord = max(1, 2 * eff_deg)
    geo_deg = geometry_map_degree(geometry_map)
    if geo_deg > 1:
        # Non-affine Jacobian determinant contributes at least (geo_deg - 1) additional degree
        min_ord = max(min_ord, 2 * eff_deg + (geo_deg - 1))
    return min_ord


def recommended_quad_order(
    element: FiniteElement,
    required_deriv: int = 0,
    geometry_map: GeometryMap | None = None,
    base_order: int | None = None,
    extra: int = 0,
) -> int:
    """Compute a safe default quadrature order accounting for both element and curved geometry degree."""
    order = int(element.default_quad_order) if base_order is None else int(base_order)
    order = max(order, minimum_quad_order(element, required_deriv=required_deriv, geometry_map=geometry_map) + extra)
    geo_deg = geometry_map_degree(geometry_map)
    if geo_deg > 1 and not getattr(element, "uses_geometry_map_in_transform", False):
        # Standard elements (e.g. P1/P2/Q1) on high-order curved maps need extra points for det_J and J^{-1}
        order = max(order, 2 * int(element.degree) + 2 * (geo_deg - 1) + extra)
    return order


@lru_cache(maxsize=64)
def gauss_legendre_1d(order: int) -> QuadratureRule:
    """Gauss-Legendre rule on [0, 1] exact for polynomials of degree <= order."""
    order = validate_quad_order(order, min_order=0, context="gauss_legendre_1d")
    n = max(1, math.ceil((order + 1) / 2))
    xi, w = np.polynomial.legendre.leggauss(n)
    pts = (0.5 * (xi + 1.0))[:, None]
    wts = 0.5 * w
    return QuadratureRule(points=pts.astype(np.float64), weights=wts.astype(np.float64))


@lru_cache(maxsize=64)
def triangle_quadrature(order: int) -> QuadratureRule:
    """Duffy-transformed Gauss-Legendre rule on reference triangle, exact for degree <= order.

    Points are strictly interior to the triangle (never on edges or vertices) and
    weights sum to 0.5.
    """
    order = validate_quad_order(order, min_order=0, context="triangle_quadrature")
    n = max(1, math.ceil((order + 2) / 2))
    r1d = gauss_legendre_1d(2 * n - 1)
    s = r1d.points[:, 0]
    ws = r1d.weights

    S, T = np.meshgrid(s, s, indexing="ij")
    WS, WT = np.meshgrid(ws, ws, indexing="ij")

    x = S.ravel()
    y = ((1.0 - S) * T).ravel()
    w = (WS * WT * (1.0 - S)).ravel()
    pts = np.stack([x, y], axis=-1)
    return QuadratureRule(points=pts.astype(np.float64), weights=w.astype(np.float64))


@lru_cache(maxsize=8)
def ps12_ref_subtriangles() -> tuple[FloatArray, FloatArray]:
    """Return `(subtris, area_ratios)` for the 12-subtriangle Powell-Sabin reference split.

    `subtris` has shape `(12, 3, 2)` and `area_ratios` gives each subtriangle's area
    divided by the reference triangle area (`1/8` for the 6 outer, `1/24` for the 6 inner).
    """
    v0 = (0.0, 0.0)
    v1 = (1.0, 0.0)
    v2 = (0.0, 1.0)
    m0 = (0.5, 0.5)
    m1 = (0.0, 0.5)
    m2 = (0.5, 0.0)
    q0 = (0.25, 0.25)
    q1 = (0.5, 0.25)
    q2 = (0.25, 0.5)
    b = (1.0 / 3.0, 1.0 / 3.0)
    subtris = np.array(
        [
            # 6 outer subtriangles (area 1/16 -> ratio 1/8)
            [v0, m2, q0],
            [v1, q1, m2],
            [v1, m0, q1],
            [v2, q2, m0],
            [v2, m1, q2],
            [v0, q0, m1],
            # 6 inner subtriangles inside medial triangle (area 1/48 -> ratio 1/24)
            [q0, m2, b],
            [m2, q1, b],
            [q1, m0, b],
            [m0, q2, b],
            [q2, m1, b],
            [m1, q0, b],
        ],
        dtype=np.float64,
    )
    ratios = np.array([1.0 / 8.0] * 6 + [1.0 / 24.0] * 6, dtype=np.float64)
    return subtris, ratios


@lru_cache(maxsize=64)
def macro_ps12_quadrature(order: int) -> QuadratureRule:
    """Composite quadrature rule for 12-subtriangle Powell-Sabin macro-triangles.

    Applies triangle_quadrature(order) separately on each of the 12 subtriangles so
    no quadrature point ever crosses internal C2 crease lines.
    """
    base = triangle_quadrature(order)
    subtris, ratios = ps12_ref_subtriangles()
    u = base.points[:, 0:1]
    v = base.points[:, 1:2]
    l0 = 1.0 - u - v
    all_pts: list[FloatArray] = []
    all_wts: list[FloatArray] = []
    all_ids: list[IntArray] = []
    for sid in range(12):
        p0, p1, p2 = subtris[sid]
        all_pts.append(l0 * p0[None, :] + u * p1[None, :] + v * p2[None, :])
        all_wts.append(base.weights * ratios[sid])
        all_ids.append(np.full(len(base.weights), sid, dtype=np.int64))
    return QuadratureRule(
        points=np.concatenate(all_pts, axis=0),
        weights=np.concatenate(all_wts, axis=0),
        subcell_ids=np.concatenate(all_ids, axis=0),
    )


@lru_cache(maxsize=64)
def macro_triangle_quadrature(order: int) -> QuadratureRule:
    """Composite quadrature rule for HCT/rHCT barycentric macro-triangles.

    Applies triangle_quadrature(order) separately on each of the 3 subtriangles
    so no quadrature point ever crosses internal C1-discontinuous 2nd-derivative
    interfaces or lies on the barycenter.
    """
    base = triangle_quadrature(order)
    bary = np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    # Subtriangle 0: (v0, v1, bary) - touches edge 2
    # Subtriangle 1: (v1, v2, bary) - touches edge 0
    # Subtriangle 2: (v2, v0, bary) - touches edge 1
    subtris = [(verts[0], verts[1], bary), (verts[1], verts[2], bary), (verts[2], verts[0], bary)]
    all_pts: list[FloatArray] = []
    all_wts: list[FloatArray] = []
    all_ids: list[IntArray] = []
    u = base.points[:, 0:1]
    v = base.points[:, 1:2]
    l0 = 1.0 - u - v
    for sid, (p0, p1, p2) in enumerate(subtris):
        pts = l0 * p0[None, :] + u * p1[None, :] + v * p2[None, :]
        # Each subtriangle has area 1/6 vs reference triangle area 1/2 -> scale = 1/3
        wts = base.weights / 3.0
        all_pts.append(pts)
        all_wts.append(wts)
        all_ids.append(np.full(len(wts), sid, dtype=np.int64))

    return QuadratureRule(
        points=np.concatenate(all_pts, axis=0),
        weights=np.concatenate(all_wts, axis=0),
        subcell_ids=np.concatenate(all_ids, axis=0),
    )


@lru_cache(maxsize=64)
def quad_quadrature(order: int) -> QuadratureRule:
    """Tensor-product Gauss-Legendre rule on [0, 1]^2 exact for tensor degree <= order."""
    order = validate_quad_order(order, min_order=0, context="quad_quadrature")
    r1d = gauss_legendre_1d(order)
    p = r1d.points[:, 0]
    w = r1d.weights
    X, Y = np.meshgrid(p, p, indexing="ij")
    WX, WY = np.meshgrid(w, w, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], axis=-1)
    wts = (WX * WY).ravel()
    return QuadratureRule(points=pts.astype(np.float64), weights=wts.astype(np.float64))


@lru_cache(maxsize=64)
def macro_quad_grid_quadrature(order: int, n_split: int = 2) -> QuadratureRule:
    """Composite tensor-product quadrature on an n_split x n_split grid of [0, 1]^2."""
    order = validate_quad_order(order, min_order=0, context="macro_quad_grid_quadrature")
    if isinstance(n_split, bool) or not isinstance(n_split, (int, np.integer)) or int(n_split) < 1:
        raise ValueError(f"macro_quad_grid_quadrature n_split must be an integer >= 1, got {n_split!r}.")
    k = int(n_split)
    base = quad_quadrature(order)
    all_pts: list[FloatArray] = []
    all_wts: list[FloatArray] = []
    all_ids: list[IntArray] = []
    scale = 1.0 / k
    w_scale = scale * scale
    for i in range(k):
        for j in range(k):
            sid = i * k + j
            pts = np.empty_like(base.points)
            pts[:, 0] = (i + base.points[:, 0]) * scale
            pts[:, 1] = (j + base.points[:, 1]) * scale
            all_pts.append(pts)
            all_wts.append(base.weights * w_scale)
            all_ids.append(np.full(len(base.weights), sid, dtype=np.int64))
    return QuadratureRule(
        points=np.concatenate(all_pts, axis=0),
        weights=np.concatenate(all_wts, axis=0),
        subcell_ids=np.concatenate(all_ids, axis=0),
    )


@lru_cache(maxsize=64)
def macro_quad_diag_quadrature(order: int) -> QuadratureRule:
    """Composite quadrature rule for 4-subtriangle diagonal-split macro-quads (FVS)."""
    base = triangle_quadrature(order)
    center = np.array([0.5, 0.5], dtype=np.float64)
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    subtris = [
        (verts[0], verts[1], center),
        (verts[1], verts[2], center),
        (verts[2], verts[3], center),
        (verts[3], verts[0], center),
    ]
    all_pts: list[FloatArray] = []
    all_wts: list[FloatArray] = []
    all_ids: list[IntArray] = []
    u = base.points[:, 0:1]
    v = base.points[:, 1:2]
    l0 = 1.0 - u - v
    for sid, (p0, p1, p2) in enumerate(subtris):
        pts = l0 * p0[None, :] + u * p1[None, :] + v * p2[None, :]
        # Each subtriangle has area 1/4 vs reference triangle area 1/2 -> scale = 1/2
        wts = base.weights * 0.5
        all_pts.append(pts)
        all_wts.append(wts)
        all_ids.append(np.full(len(wts), sid, dtype=np.int64))
    return QuadratureRule(
        points=np.concatenate(all_pts, axis=0),
        weights=np.concatenate(all_wts, axis=0),
        subcell_ids=np.concatenate(all_ids, axis=0),
    )


@lru_cache(maxsize=64)
def tet_quadrature(order: int) -> QuadratureRule:
    """Duffy-transformed Gauss-Legendre rule on reference tetrahedron, exact for degree <= order."""
    order = validate_quad_order(order, min_order=0, context="tet_quadrature")
    n = max(1, math.ceil((order + 3) / 2))
    r1d = gauss_legendre_1d(2 * n - 1)
    p = r1d.points[:, 0]
    w = r1d.weights
    U, V, W = np.meshgrid(p, p, p, indexing="ij")
    WU, WV, WW = np.meshgrid(w, w, w, indexing="ij")
    x = U.ravel()
    y = ((1.0 - U) * V).ravel()
    z = ((1.0 - U) * (1.0 - V) * W).ravel()
    wt = (WU * WV * WW * (1.0 - U) ** 2 * (1.0 - V)).ravel()
    pts = np.stack([x, y, z], axis=-1)
    return QuadratureRule(points=pts.astype(np.float64), weights=wt.astype(np.float64))


def get_quadrature(
    cell_name: CellType | str, order: int, macro: bool = False, macro_mode: MacroMode | str | None = None
) -> QuadratureRule:
    """Dispatch quadrature rule by reference cell name and optional macro mode."""
    order = validate_quad_order(order, min_order=0, context="get_quadrature")
    if cell_name not in _VALID_MACRO_MODES:
        raise ValueError(f"Unsupported reference cell '{cell_name}'. Available: {tuple(_VALID_MACRO_MODES)}.")
    if macro_mode not in _VALID_MACRO_MODES[cell_name]:
        raise ValueError(
            f"Unsupported macro_mode '{macro_mode}' for reference cell '{cell_name}'. "
            f"Supported modes: {_VALID_MACRO_MODES[cell_name]}."
        )
    if cell_name == "triangle":
        if macro_mode == "tri_ps12":
            return macro_ps12_quadrature(order)
        return macro_triangle_quadrature(order) if (macro or macro_mode == "tri_bary") else triangle_quadrature(order)
    if cell_name == "quad":
        if macro_mode == "quad_grid_2":
            return macro_quad_grid_quadrature(order, 2)
        if macro_mode == "quad_grid_3":
            return macro_quad_grid_quadrature(order, 3)
        if macro_mode == "quad_diag":
            return macro_quad_diag_quadrature(order)
        if macro:
            return macro_quad_grid_quadrature(order, 2)
        return quad_quadrature(order)
    return tet_quadrature(order)
