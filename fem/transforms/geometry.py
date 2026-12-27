"""Vectorized geometry mappings (Affine, Isoparametric, Cubic Hermite curvilinear)."""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from fem.elements.base import FiniteElement
    from fem.mesh.mesh import Mesh
    from fem.transforms.curves import BoundaryCurve
    from fem.typing import ArrayLike, BoolArray, FloatArray, IntArray


@dataclass
class GeometryData:
    """Evaluated physical coordinates and Jacobian quantities at quadrature points."""

    phys_pts: FloatArray  # (N_cells, N_q, dim)
    J: FloatArray  # (N_cells, N_q, dim, dim)  J[..., a, b] = dx_a / dxi_b
    J_inv: FloatArray  # (N_cells, N_q, dim, dim)  J_inv[..., p, a] = dxi_p / dx_a
    det_J: FloatArray  # (N_cells, N_q)
    abs_det_J: FloatArray  # (N_cells, N_q)
    H_F: FloatArray | None = None  # (N_cells, N_q, dim, dim, dim)  H_F[..., a, p, r] = d^2 F_a / (dxi_p dxi_r)
    D3_F: FloatArray | None = None  # (N_cells, N_q, dim, dim, dim, dim)  d^3 F_a / (dxi_p dxi_r dxi_s)


class GeometryMap(ABC):
    """Abstract mapping from reference cell coordinates to physical elements."""

    is_affine: bool = False
    degree: int = 1

    @abstractmethod
    def evaluate(
        self,
        mesh: Mesh,
        ref_pts: ArrayLike,
        cell_indices: IntArray | None = None,
        compute_hess: bool = False,
        compute_d3: bool = False,
    ) -> GeometryData:
        """Evaluate mapping and Jacobian (plus optional H_F, D3_F) at ref_pts (N_q, dim)."""


class AffineMap(GeometryMap):
    """Exact affine mapping for triangles (2D) and tetrahedra (3D)."""

    is_affine = True
    degree = 1

    def evaluate(
        self,
        mesh: Mesh,
        ref_pts: ArrayLike,
        cell_indices: IntArray | None = None,
        compute_hess: bool = False,
        compute_d3: bool = False,
    ) -> GeometryData:
        pts = np.asarray(ref_pts, dtype=np.float64)
        cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, dim+1, dim)
        n_c = X.shape[0]
        n_q = pts.shape[0]
        dim = mesh.dim

        # x = x0 + sum_b (x_{b+1} - x0) * xi_b
        # Shape functions: [1 - sum(xi), xi_0, ..., xi_{dim-1}]
        l0 = 1.0 - np.sum(pts, axis=1, keepdims=True)
        N = np.concatenate([l0, pts], axis=1)  # (N_q, dim+1)
        phys_pts = np.einsum("qi,cid->cqd", N, X)

        # Constant Jacobian per cell: column b of J is (X[:, b+1, :] - X[:, 0, :])
        J_const = np.stack([X[:, b + 1, :] - X[:, 0, :] for b in range(dim)], axis=-1)  # (N_c, dim, dim)
        J_inv_const = np.linalg.inv(J_const)
        det_const = np.linalg.det(J_const)
        abs_det_const = np.abs(det_const)

        J = np.broadcast_to(J_const[:, None, :, :], (n_c, n_q, dim, dim)).copy()
        J_inv = np.broadcast_to(J_inv_const[:, None, :, :], (n_c, n_q, dim, dim)).copy()
        det_J = np.broadcast_to(det_const[:, None], (n_c, n_q)).copy()
        abs_det_J = np.broadcast_to(abs_det_const[:, None], (n_c, n_q)).copy()
        H_F = np.zeros((n_c, n_q, dim, dim, dim), dtype=np.float64) if (compute_hess or compute_d3) else None
        D3_F = np.zeros((n_c, n_q, dim, dim, dim, dim), dtype=np.float64) if compute_d3 else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F, D3_F=D3_F)


class IsoparametricMap(GeometryMap):
    """Unified arbitrary-order isoparametric map for continuous scalar Lagrange elements (`P{n}`, `Q{n}`, `P{n}_3D`)."""

    def __init__(self, geo_element: FiniteElement | str, use_geo_cells: bool | None = None) -> None:
        if isinstance(geo_element, str):
            from fem.elements.registry import create_element

            geo_element = create_element(geo_element)
        deg = getattr(geo_element, "degree", None)
        if isinstance(deg, bool) or not isinstance(deg, (int, np.integer)) or int(deg) < 1:
            raise ValueError(
                f"IsoparametricMap requires a geometry element with integer degree >= 1, "
                f"got '{getattr(geo_element, 'name', type(geo_element).__name__)}' (degree={deg!r})."
            )
        layout = getattr(geo_element, "dof_layout", None)
        if layout is not None and layout.discontinuous:
            raise ValueError(
                "IsoparametricMap requires a continuous scalar Lagrange element, "
                f"got discontinuous '{geo_element.name}'."
            )
        if getattr(geo_element, "value_shape", ()) != ():
            raise ValueError(
                f"IsoparametricMap requires a scalar geometry element, got value_shape={geo_element.value_shape}."
            )
        use_gc = (int(deg) > 1) if use_geo_cells is None else bool(use_geo_cells)
        if not use_gc and int(deg) != 1:
            raise ValueError(
                f"IsoparametricMap(geo_element='{geo_element.name}', use_geo_cells=False) uses linear vertex "
                f"connectivity `mesh.cells` and requires a degree-1 geometry element, got degree={int(deg)}."
            )
        self.geo_element: FiniteElement = geo_element
        self.use_geo_cells = use_gc
        self.is_affine = False
        self.degree = int(deg)

    @classmethod
    def for_mesh(cls, mesh: Mesh) -> IsoparametricMap:
        """Build the matching IsoparametricMap for `mesh` (`triangle`, `quad`, or `tetra`, order 1..10+)."""
        from fem.elements.lagrange import LagrangeQuad, LagrangeTetra, LagrangeTriangle

        has_high = mesh.geo_cells is not None and int(mesh.geo_order) >= 2
        order = int(mesh.geo_order) if has_high else 1
        if mesh.cell_type == "triangle":
            return cls(LagrangeTriangle(order), use_geo_cells=has_high)
        if mesh.cell_type == "quad":
            return cls(LagrangeQuad(order), use_geo_cells=has_high)
        if mesh.cell_type == "tetra":
            return cls(LagrangeTetra(order), use_geo_cells=has_high)
        raise ValueError(f"IsoparametricMap.for_mesh unsupported for cell_type '{mesh.cell_type}'.")

    def validate_mesh(self, mesh: Mesh) -> None:
        """Verify cell type, high-order `mesh.geo_cells`, and polynomial degree consistency."""
        expected_cell = self.geo_element.reference_cell.name
        if mesh.cell_type != expected_cell:
            raise ValueError(
                f"IsoparametricMap cell type mismatch: geo_element '{self.geo_element.name}' is defined on "
                f"'{expected_cell}', but mesh has cell_type='{mesh.cell_type}'."
            )
        if self.use_geo_cells:
            if mesh.geo_cells is None:
                raise ValueError(
                    f"IsoparametricMap(geo_element='{self.geo_element.name}', use_geo_cells=True) "
                    "requires a high-order curved mesh with `mesh.geo_cells`."
                )
            if mesh.geo_order != self.geo_element.degree:
                raise ValueError(
                    f"IsoparametricMap degree mismatch: geo_element '{self.geo_element.name}' has degree "
                    f"{self.geo_element.degree}, but mesh has geo_order={mesh.geo_order}."
                )
            if mesh.geo_cells.shape[1] != self.geo_element.n_dofs:
                raise ValueError(
                    f"IsoparametricMap node-count mismatch: geo_element '{self.geo_element.name}' expects "
                    f"{self.geo_element.n_dofs} geometry nodes per cell, but mesh.geo_cells has "
                    f"{mesh.geo_cells.shape[1]}."
                )

    def evaluate(
        self,
        mesh: Mesh,
        ref_pts: ArrayLike,
        cell_indices: IntArray | None = None,
        compute_hess: bool = False,
        compute_d3: bool = False,
    ) -> GeometryData:
        pts = np.asarray(ref_pts, dtype=np.float64)
        self.validate_mesh(mesh)
        if self.use_geo_cells:
            assert mesh.geo_cells is not None
            cells = mesh.geo_cells if cell_indices is None else mesh.geo_cells[cell_indices]
        else:
            cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, n_geo, dim)

        max_d = (
            3
            if (compute_d3 and self.geo_element.max_supported_deriv >= 3)
            else (2 if (compute_hess or compute_d3) else 1)
        )
        tab = self.geo_element.tabulate(pts, max_deriv=max_d)
        N = tab.values  # (N_q, n_geo)
        dN = tab.grads  # (N_q, n_geo, dim)
        assert dN is not None

        phys_pts = np.einsum("qi,cid->cqd", N, X)
        # J[c, q, a, b] = sum_i X[c, i, a] * dN[q, i, b]
        J = np.einsum("cia,qib->cqab", X, dN)
        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        H_F = (
            np.einsum("cia,qipr->cqapr", X, tab.hess)
            if ((compute_hess or compute_d3) and tab.hess is not None)
            else None
        )
        D3_F = np.einsum("cia,qiprs->cqaprs", X, tab.d3) if (compute_d3 and tab.d3 is not None) else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F, D3_F=D3_F)


def quad_diagonal_intersections(points: FloatArray, cells: IntArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute diagonal intersections O = (1-alpha)*v0 + alpha*v2 = (1-beta)*v1 + beta*v3 for convex quads."""
    X = points[cells]  # (N_c, 4, 2)
    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    d02 = v2 - v0
    d13 = v3 - v1
    d01 = v1 - v0
    det = d02[:, 0] * d13[:, 1] - d02[:, 1] * d13[:, 0]
    if np.any(np.abs(det) < 1e-14):
        raise ValueError("FVSQuad requires strictly convex quadrilaterals (parallel/degenerate diagonals).")
    alpha = (d01[:, 0] * d13[:, 1] - d01[:, 1] * d13[:, 0]) / det
    beta = (d01[:, 0] * d02[:, 1] - d01[:, 1] * d02[:, 0]) / det
    if np.any(alpha <= 1e-10) or np.any(alpha >= 1.0 - 1e-10) or np.any(beta <= 1e-10) or np.any(beta >= 1.0 - 1e-10):
        raise ValueError("FVSQuad requires strictly convex quadrilaterals.")
    diag_o = v0 + alpha[:, None] * d02
    return diag_o, alpha, beta


def classify_quad_diag_subtriangles(ref_pts: FloatArray) -> IntArray:
    """Assign each [0, 1]^2 point to diagonal-split sub-triangle 0 (bottom), 1 (right), 2 (top), or 3 (left)."""
    u = ref_pts[:, 0] - 0.5
    v = ref_pts[:, 1] - 0.5
    m0 = v <= -np.abs(u) + 1e-14
    m2 = (~m0) & (v >= np.abs(u) - 1e-14)
    m1 = (~m0) & (~m2) & (u >= 0.0)
    return np.where(m0, 0, np.where(m2, 2, np.where(m1, 1, 3))).astype(np.int64)


class FVSDiagonalMap(GeometryMap):
    """Piecewise-affine 4-subtriangle diagonal-split map for Fraeijs de Veubeke-Sander (FVS) quads."""

    is_affine = False
    degree = 1

    @staticmethod
    def subtriangle_jacobians(mesh: Mesh, cell_indices: IntArray | None = None) -> tuple[FloatArray, FloatArray]:
        """Return per-cell, per-subtriangle constant (J_sub, J_inv_sub) of shape (N_c, 4, 2, 2)."""
        cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, 4, 2)
        diag_o, _, _ = quad_diagonal_intersections(mesh.points, cells)
        v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        n_c = X.shape[0]
        J_sub = np.empty((n_c, 4, 2, 2), dtype=np.float64)
        # m=0: col0 = v1 - v0, col1 = 2*O - v0 - v1
        J_sub[:, 0, :, 0] = v1 - v0
        J_sub[:, 0, :, 1] = 2.0 * diag_o - v0 - v1
        # m=1: col0 = v1 + v2 - 2*O, col1 = v2 - v1
        J_sub[:, 1, :, 0] = v1 + v2 - 2.0 * diag_o
        J_sub[:, 1, :, 1] = v2 - v1
        # m=2: col0 = v2 - v3, col1 = v2 + v3 - 2*O
        J_sub[:, 2, :, 0] = v2 - v3
        J_sub[:, 2, :, 1] = v2 + v3 - 2.0 * diag_o
        # m=3: col0 = 2*O - v3 - v0, col1 = v3 - v0
        J_sub[:, 3, :, 0] = 2.0 * diag_o - v3 - v0
        J_sub[:, 3, :, 1] = v3 - v0
        J_inv_sub = np.linalg.inv(J_sub)
        return J_sub, J_inv_sub

    def evaluate(
        self,
        mesh: Mesh,
        ref_pts: ArrayLike,
        cell_indices: IntArray | None = None,
        compute_hess: bool = False,
        compute_d3: bool = False,
        subcell_ids: IntArray | None = None,
    ) -> GeometryData:
        pts = np.asarray(ref_pts, dtype=np.float64)
        cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, 4, 2)
        diag_o, _, _ = quad_diagonal_intersections(mesh.points, cells)
        n_c = X.shape[0]
        n_q = pts.shape[0]

        sids = classify_quad_diag_subtriangles(pts) if subcell_ids is None else np.asarray(subcell_ids, dtype=np.int64)
        xi = pts[:, 0]
        eta = pts[:, 1]

        J_sub, J_inv_sub = self.subtriangle_jacobians(mesh, cell_indices)
        phys_pts = np.empty((n_c, n_q, 2), dtype=np.float64)
        J = np.empty((n_c, n_q, 2, 2), dtype=np.float64)
        J_inv = np.empty((n_c, n_q, 2, 2), dtype=np.float64)

        for m in range(4):
            mask = sids == m
            if not np.any(mask):
                continue
            xm = xi[mask]
            ym = eta[mask]
            if m == 0:
                l0 = 1.0 - xm - ym
                l1 = xm - ym
                l2 = 2.0 * ym
            elif m == 1:
                l0 = xm - ym
                l1 = xm + ym - 1.0
                l2 = 2.0 - 2.0 * xm
            elif m == 2:
                l0 = xm + ym - 1.0
                l1 = ym - xm
                l2 = 2.0 - 2.0 * ym
            else:
                l0 = ym - xm
                l1 = 1.0 - xm - ym
                l2 = 2.0 * xm
            va = X[:, m]
            vb = X[:, (m + 1) % 4]
            phys_pts[:, mask, :] = (
                l0[None, :, None] * va[:, None, :]
                + l1[None, :, None] * vb[:, None, :]
                + l2[None, :, None] * diag_o[:, None, :]
            )
            J[:, mask, :, :] = J_sub[:, m : m + 1, :, :]
            J_inv[:, mask, :, :] = J_inv_sub[:, m : m + 1, :, :]

        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        H_F = np.zeros((n_c, n_q, 2, 2, 2), dtype=np.float64) if (compute_hess or compute_d3) else None
        D3_F = np.zeros((n_c, n_q, 2, 2, 2, 2), dtype=np.float64) if compute_d3 else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F, D3_F=D3_F)


def _eval_cubic_hermite_10_ref(
    ref_pts: FloatArray, compute_hess: bool = False, compute_d3: bool = False
) -> tuple[FloatArray, FloatArray, FloatArray | None, FloatArray | None]:
    """Evaluate 10-DOF cubic Hermite mapping basis on reference triangle.

    DOFs: [v0, v1, v2, dv0_e2(v0->v1), dv0_e1(v0->v2),
           dv1_e2(v1->v0), dv1_e0(v1->v2), dv2_e1(v2->v0), dv2_e0(v2->v1), bary(1/3,1/3)]
    """
    x = ref_pts[:, 0]
    y = ref_pts[:, 1]

    C, exps = _cubic_hermite_10_coeffs()
    mon_val = np.stack([(x**p) * (y**q) for p, q in exps], axis=1)
    mon_dx = np.stack([p * (x ** max(p - 1, 0)) * (y**q) if p > 0 else np.zeros_like(x) for p, q in exps], axis=1)
    mon_dy = np.stack([q * (x**p) * (y ** max(q - 1, 0)) if q > 0 else np.zeros_like(x) for p, q in exps], axis=1)
    N = mon_val @ C.T
    dN = np.stack([mon_dx @ C.T, mon_dy @ C.T], axis=-1)
    ddN = None
    if compute_hess or compute_d3:
        mon_dxx = np.stack(
            [p * (p - 1) * (x ** max(p - 2, 0)) * (y**q) if p > 1 else np.zeros_like(x) for p, q in exps], axis=1
        )
        mon_dxy = np.stack(
            [
                p * q * (x ** max(p - 1, 0)) * (y ** max(q - 1, 0)) if (p > 0 and q > 0) else np.zeros_like(x)
                for p, q in exps
            ],
            axis=1,
        )
        mon_dyy = np.stack(
            [q * (q - 1) * (x**p) * (y ** max(q - 2, 0)) if q > 1 else np.zeros_like(x) for p, q in exps], axis=1
        )
        hxx = mon_dxx @ C.T
        hxy = mon_dxy @ C.T
        hyy = mon_dyy @ C.T
        ddN = np.empty((len(x), 10, 2, 2), dtype=np.float64)
        ddN[:, :, 0, 0] = hxx
        ddN[:, :, 0, 1] = hxy
        ddN[:, :, 1, 0] = hxy
        ddN[:, :, 1, 1] = hyy
    d3N = None
    if compute_d3:
        mon_dxxx = np.stack(
            [p * (p - 1) * (p - 2) * (x ** max(p - 3, 0)) * (y**q) if p >= 3 else np.zeros_like(x) for p, q in exps],
            axis=1,
        )
        mon_dxxy = np.stack(
            [
                p * (p - 1) * q * (x ** max(p - 2, 0)) * (y ** max(q - 1, 0))
                if (p >= 2 and q >= 1)
                else np.zeros_like(x)
                for p, q in exps
            ],
            axis=1,
        )
        mon_dxyy = np.stack(
            [
                p * q * (q - 1) * (x ** max(p - 1, 0)) * (y ** max(q - 2, 0))
                if (p >= 1 and q >= 2)
                else np.zeros_like(x)
                for p, q in exps
            ],
            axis=1,
        )
        mon_dyyy = np.stack(
            [q * (q - 1) * (q - 2) * (x**p) * (y ** max(q - 3, 0)) if q >= 3 else np.zeros_like(x) for p, q in exps],
            axis=1,
        )
        d_xxx = mon_dxxx @ C.T
        d_xxy = mon_dxxy @ C.T
        d_xyy = mon_dxyy @ C.T
        d_yyy = mon_dyyy @ C.T
        d3N = np.empty((len(x), 10, 2, 2, 2), dtype=np.float64)
        d3N[:, :, 0, 0, 0] = d_xxx
        d3N[:, :, 0, 0, 1] = d3N[:, :, 0, 1, 0] = d3N[:, :, 1, 0, 0] = d_xxy
        d3N[:, :, 0, 1, 1] = d3N[:, :, 1, 0, 1] = d3N[:, :, 1, 1, 0] = d_xyy
        d3N[:, :, 1, 1, 1] = d_yyy
    return N, dN, ddN, d3N


_HERMITE10_CACHE: tuple[FloatArray, list[tuple[int, int]]] | None = None


def _cubic_hermite_10_coeffs() -> tuple[FloatArray, list[tuple[int, int]]]:
    global _HERMITE10_CACHE
    if _HERMITE10_CACHE is not None:
        return _HERMITE10_CACHE

    import sympy as sp
    from sympy import Rational as R

    rx, ry = sp.symbols("x y")
    exps = [(i, j) for d in range(4) for i in range(d, -1, -1) for j in [d - i]]
    mons = [rx**i * ry**j for i, j in exps]

    V = sp.zeros(10, 10)
    v0 = {rx: 0, ry: 0}
    v1 = {rx: 1, ry: 0}
    v2 = {rx: 0, ry: 1}
    bary = {rx: R(1, 3), ry: R(1, 3)}

    for i, m in enumerate(mons):
        dx = m.diff(rx)
        dy = m.diff(ry)
        V[i, 0] = m.subs(v0)
        V[i, 1] = m.subs(v1)
        V[i, 2] = m.subs(v2)
        # Edge tangents outward from vertex along edge direction:
        # at v0 along v0->v1 (+x) and v0->v2 (+y)
        V[i, 3] = dx.subs(v0)
        V[i, 4] = dy.subs(v0)
        # at v1 along v1->v0 (-x) and v1->v2 (-x + y)
        V[i, 5] = -dx.subs(v1)
        V[i, 6] = (-dx + dy).subs(v1)
        # at v2 along v2->v0 (-y) and v2->v1 (x - y)
        V[i, 7] = -dy.subs(v2)
        V[i, 8] = (dx - dy).subs(v2)
        V[i, 9] = m.subs(bary)

    C = np.array(V.inv().tolist(), dtype=np.float64)
    _HERMITE10_CACHE = (C, exps)
    return C, exps


class CubicHermiteBoundaryMap(GeometryMap):
    """Curvilinear cubic Hermite mapping for 2D triangular meshes on smooth curved domains.

    Every triangle edge that lies on the boundary uses tangent vectors evaluated via
    `boundary_tangent_fn(pts)` (oriented along the chord and scaled by chord length or
    cubic-Hermite arc length), while every interior edge uses straight chord vectors so
    interior triangles collapse to exact affine maps and triangles with 1, 2, or 3
    boundary edges are all handled without element rotation or infinite loops.
    """

    degree = 3

    def __init__(
        self,
        boundary_tangent_fn: Callable[[FloatArray], ArrayLike] | None = None,
        boundary_normal_fn: Callable[[FloatArray], ArrayLike] | None = None,
        arc_scale: float = 1.0,
    ) -> None:
        if boundary_tangent_fn is None and boundary_normal_fn is None:
            raise ValueError("Provide either boundary_tangent_fn or boundary_normal_fn.")
        self.boundary_tangent_fn = boundary_tangent_fn
        self.boundary_normal_fn = boundary_normal_fn
        self.arc_scale = arc_scale
        self.is_affine = False

    def validate_mesh(self, mesh: Mesh) -> None:
        if mesh.cell_type != "triangle":
            raise ValueError(
                f"CubicHermiteBoundaryMap only supports 2D triangular meshes, got cell_type='{mesh.cell_type}'."
            )

    def _unit_tangents(self, pts: FloatArray) -> FloatArray:
        if self.boundary_tangent_fn is not None:
            t = np.asarray(self.boundary_tangent_fn(pts), dtype=np.float64)
        else:
            assert self.boundary_normal_fn is not None
            n = np.asarray(self.boundary_normal_fn(pts), dtype=np.float64)
            t = np.stack([-n[:, 1], n[:, 0]], axis=1)
        nrm = np.linalg.norm(t, axis=1, keepdims=True)
        return t / np.where(nrm > 0, nrm, 1.0)

    def _cell_control_points(self, mesh: Mesh, c_idx: IntArray) -> FloatArray:
        """Compute (N_c, 10, 2) cubic Hermite control points for `c_idx`."""
        cells = mesh.cells[c_idx]
        X = mesh.points[cells]  # (N_c, 3, 2)
        v0, v1, v2 = X[:, 0], X[:, 1], X[:, 2]
        v11 = v1 - v0
        v12 = v2 - v0
        v21 = v0 - v1
        v22 = v2 - v1
        v31 = v0 - v2
        v32 = v1 - v2
        xc = (v0 + v1 + v2) / 3.0

        bnd_edges = mesh.is_boundary_edge[mesh.cell_to_edges[c_idx]]  # (N_c, 3): [e0, e1, e2]

        def curve_pair(
            p_a: FloatArray, p_b: FloatArray, chord_ab: FloatArray, chord_ba: FloatArray, mask: BoolArray
        ) -> tuple[FloatArray, FloatArray]:
            if not np.any(mask):
                return chord_ab, chord_ba
            ta = self._unit_tangents(p_a[mask])
            tb = self._unit_tangents(p_b[mask])
            L = np.linalg.norm(chord_ab[mask], axis=1, keepdims=True) * self.arc_scale
            sa = np.where(np.sum(ta * chord_ab[mask], axis=1, keepdims=True) >= 0, 1.0, -1.0)
            sb = np.where(np.sum(tb * chord_ba[mask], axis=1, keepdims=True) >= 0, 1.0, -1.0)
            out_ab = chord_ab.copy()
            out_ba = chord_ba.copy()
            out_ab[mask] = ta * sa * L
            out_ba[mask] = tb * sb * L
            return out_ab, out_ba

        v22, v32 = curve_pair(v1, v2, v22, v32, bnd_edges[:, 0])
        v12, v31 = curve_pair(v0, v2, v12, v31, bnd_edges[:, 1])
        v11, v21 = curve_pair(v0, v1, v11, v21, bnd_edges[:, 2])
        return np.stack([v0, v1, v2, v11, v12, v21, v22, v31, v32, xc], axis=1)

    def evaluate(
        self,
        mesh: Mesh,
        ref_pts: ArrayLike,
        cell_indices: IntArray | None = None,
        compute_hess: bool = False,
        compute_d3: bool = False,
    ) -> GeometryData:
        self.validate_mesh(mesh)
        pts = np.asarray(ref_pts, dtype=np.float64)
        c_idx = (
            np.arange(mesh.n_cells, dtype=np.int64)
            if cell_indices is None
            else np.asarray(cell_indices, dtype=np.int64)
        )
        N, dN, ddN, d3N = _eval_cubic_hermite_10_ref(
            pts, compute_hess=(compute_hess or compute_d3), compute_d3=compute_d3
        )
        ctrl = self._cell_control_points(mesh, c_idx)
        phys_pts = np.einsum("qi,cid->cqd", N, ctrl)
        J = np.einsum("cia,qib->cqab", ctrl, dN)
        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        H_F = np.einsum("cia,qipr->cqapr", ctrl, ddN) if ((compute_hess or compute_d3) and ddN is not None) else None
        D3_F = np.einsum("cia,qiprs->cqaprs", ctrl, d3N, optimize=True) if (compute_d3 and d3N is not None) else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F, D3_F=D3_F)


# Fixed orientation-preserving affine pullbacks R_{e*}: (xi, eta) -> (u, v) = (lambda_a, lambda_b)
# for each curved local edge e* in {0, 1, 2}, keeping det(A_{e*}) = +1:
#   e*=0 (opp v0, arc v1->v2): u = xi,          v = eta
#   e*=1 (opp v1, arc v2->v0): u = eta,         v = 1 - xi - eta
#   e*=2 (opp v2, arc v0->v1): u = 1 - xi - eta, v = xi
_BERNADOU_EDGE_TRIPLETS: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
_BERNADOU_A: tuple[FloatArray, ...] = (
    np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
    np.array([[0.0, 1.0], [-1.0, -1.0]], dtype=np.float64),
    np.array([[-1.0, -1.0], [1.0, 0.0]], dtype=np.float64),
)
_BERNADOU_B: tuple[FloatArray, ...] = (
    np.array([0.0, 0.0], dtype=np.float64),
    np.array([0.0, 1.0], dtype=np.float64),
    np.array([1.0, 0.0], dtype=np.float64),
)


def _bernadou_deg7_coeffs(
    d: FloatArray, p0: FloatArray, p1: FloatArray, q0: FloatArray, q1: FloatArray, r0: FloatArray, r1: FloatArray
) -> FloatArray:
    """Compute the 6 vector coefficients of the degree-7 Bernadou Hermite edge factor Q(t)."""
    return np.stack(
        [
            -d + p0,
            -d + p0 + 0.5 * q0,
            -d + p0 + 0.5 * q0 + r0 / 6.0,
            34.0 * d - (19.0 * p0 + 15.0 * p1) - 4.5 * q0 + 2.5 * q1 - 0.5 * r0 - r1 / 6.0,
            -50.0 * d + (26.0 * p0 + 24.0 * p1) + 5.5 * q0 - 4.5 * q1 + 0.5 * r0 + r1 / 3.0,
            20.0 * d - 10.0 * (p0 + p1) - 2.0 * q0 + 2.0 * q1 - (r0 + r1) / 6.0,
        ],
        axis=-1,
    )


def _bernadou_eval_1d_derivs(coeffs: FloatArray, x: FloatArray, max_order: int) -> list[FloatArray]:
    """Evaluate batched 1D polynomial `sum_l coeffs[..., l] * x^l` and derivatives 0..max_order."""
    n_poly = coeffs.shape[-1]
    n_c = coeffs.shape[0]
    n_q = x.shape[0]
    out: list[FloatArray] = []
    for d_ord in range(max_order + 1):
        if d_ord >= n_poly:
            out.append(np.zeros((n_c, n_q, 2), dtype=np.float64))
            continue
        pows = np.stack(
            [
                (math.factorial(k) // math.factorial(k - d_ord)) * (x ** (k - d_ord))
                if k >= d_ord
                else np.zeros(n_q, dtype=np.float64)
                for k in range(n_poly)
            ],
            axis=0,
        )
        out.append(np.einsum("cal,lq->cqa", coeffs, pows))
    return out


class BernadouCurvedMap(GeometryMap):
    """Bernadou exact-boundary blending map F_K in (P_n)^2 (n = 3, 5, or 7).

    Leaves the two interior sides of each boundary triangle strictly affine while
    replacing the curved boundary side with a cubic (n=3), quintic (n=5), or heptic (n=7)
    Hermite approximation matching exact curve position, tangent (n=3,5,7), curvature (n=5,7),
    and 3rd-order arc derivative (n=7).
    """

    def __init__(
        self, mesh: Mesh, curve: BoundaryCurve | Mapping[str, BoundaryCurve], degree: int = 3, tag: str = "boundary"
    ) -> None:
        if mesh.cell_type not in ("triangle", "quad"):
            raise ValueError(
                f"BernadouCurvedMap supports 2D triangular or quadrilateral meshes, got '{mesh.cell_type}'."
            )
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise TypeError(f"BernadouCurvedMap degree must be an integer (3, 5, or 7), got {type(degree).__name__}.")
        if degree not in (3, 5, 7):
            raise ValueError(f"BernadouCurvedMap degree must be 3, 5, or 7, got {degree}.")
        if mesh.cell_type == "quad" and degree == 7:
            raise ValueError(
                "BernadouCurvedMap degree=7 is only supported on triangular meshes; use degree=3 or 5 on quads."
            )
        self.mesh = mesh
        self.degree = int(degree)
        self.is_affine = False

        if isinstance(curve, Mapping):
            self.curve_by_tag: dict[str, BoundaryCurve] = dict(curve)
        else:
            self.curve_by_tag = {tag: curve}

        for t in self.curve_by_tag:
            if t not in mesh.facet_tags:
                raise KeyError(f"Unknown boundary facet tag '{t}'. Available: {list(mesh.facet_tags)}")

        n_edges = mesh.n_edges
        self.edge_curve: list[BoundaryCurve | None] = [None] * n_edges
        self.edge_tag: list[str | None] = [None] * n_edges
        for t, crv in self.curve_by_tag.items():
            mask = mesh.facet_tags[t] & mesh.is_boundary_edge
            matched = np.where(mask)[0]
            if len(matched) == 0:
                raise ValueError(f"Tag '{t}' matched no boundary edges in BernadouCurvedMap.")
            for eid in matched:
                if self.edge_curve[int(eid)] is not None and self.edge_curve[int(eid)] is not crv:
                    raise ValueError(f"Boundary edge {eid} matches multiple distinct curves in BernadouCurvedMap.")
                self.edge_curve[int(eid)] = crv
                self.edge_tag[int(eid)] = t

        self.curved_edge_mask = np.array([c is not None for c in self.edge_curve], dtype=bool)
        c2e = mesh.cell_to_edges
        c_is_curved = self.curved_edge_mask[c2e]  # (N_c, n_le)
        counts = np.sum(c_is_curved, axis=1)
        if mesh.cell_type == "triangle":
            bad = np.where(counts > 1)[0]
            if len(bad) > 0:
                raise ValueError(
                    f"Cell {int(bad[0])} has {int(counts[bad[0]])} curved boundary edges. "
                    "Bernadou curved triangular maps require at most 1 curved edge per triangle; "
                    "call `split_double_boundary_cells(mesh)` first."
                )

            curved_le = np.full(mesh.n_cells, -1, dtype=np.int64)
            has_curved = counts == 1
            if np.any(has_curved):
                curved_le[has_curved] = np.argmax(c_is_curved[has_curved], axis=1)
            self.curved_local_edge = curved_le
            self.curved_cell_mask = has_curved
            self.curved_cell_ids = np.where(has_curved)[0]
            self.straight_cell_ids = np.where(~has_curved)[0]

            # Precompute Bernadou polynomial coefficients (beta, beta_tilde) for curved cells
            n_poly = degree - 1  # 2 for n=3, 4 for n=5
            self._x3 = np.zeros((mesh.n_cells, 2), dtype=np.float64)
            self._dx1 = np.zeros((mesh.n_cells, 2), dtype=np.float64)
            self._dx2 = np.zeros((mesh.n_cells, 2), dtype=np.float64)
            self._beta = np.zeros((mesh.n_cells, 2, n_poly), dtype=np.float64)
            self._beta_tilde = np.zeros((mesh.n_cells, 2, n_poly), dtype=np.float64)

            pts = mesh.points
            for cid in self.curved_cell_ids:
                le = int(self.curved_local_edge[cid])
                edge_id = int(c2e[cid, le])
                edge_crv = self.edge_curve[edge_id]
                assert edge_crv is not None
                opp, va, vb = _BERNADOU_EDGE_TRIPLETS[le]
                tri = mesh.cells[cid]
                x3 = pts[tri[opp]]
                x1 = pts[tri[va]]
                x2 = pts[tri[vb]]
                d = x2 - x1

                self._x3[cid] = x3
                self._dx1[cid] = x1 - x3
                self._dx2[cid] = x2 - x3
                if degree == 3:
                    p0, p1, _, _ = edge_crv.edge_hermite_data(x1, x2)
                    self._beta[cid, :, 0] = -d + p0
                    self._beta[cid, :, 1] = 2.0 * d - (p0 + p1)
                    self._beta_tilde[cid, :, 0] = d - p1
                    self._beta_tilde[cid, :, 1] = -2.0 * d + (p0 + p1)
                elif degree == 5:
                    p0, p1, q0, q1 = edge_crv.edge_hermite_data(x1, x2)
                    self._beta[cid, :, 0] = -d + p0
                    self._beta[cid, :, 1] = -d + p0 + 0.5 * q0
                    self._beta[cid, :, 2] = 9.0 * d - (5.0 * p0 + 4.0 * p1) - 0.5 * (2.0 * q0 - q1)
                    self._beta[cid, :, 3] = -6.0 * d + 3.0 * (p0 + p1) + 0.5 * (q0 - q1)
                    self._beta_tilde[cid, :, 0] = d - p1
                    self._beta_tilde[cid, :, 1] = d - p1 + 0.5 * q1
                    self._beta_tilde[cid, :, 2] = -9.0 * d + (5.0 * p1 + 4.0 * p0) - 0.5 * (2.0 * q1 - q0)
                    self._beta_tilde[cid, :, 3] = 6.0 * d - 3.0 * (p1 + p0) + 0.5 * (q1 - q0)
                else:
                    p0, p1, q0, q1, r0, r1 = edge_crv.edge_hermite_c2_data(x1, x2)
                    self._beta[cid] = _bernadou_deg7_coeffs(d, p0, p1, q0, q1, r0, r1)
                    self._beta_tilde[cid] = _bernadou_deg7_coeffs(-d, -p1, -p0, q1, q0, -r1, -r0)
        else:
            # Quadrilateral: Coons-Gordon boundary blending supporting 0..4 curved edges per quad
            has_curved = counts > 0
            self.curved_local_edge = np.where(has_curved, np.argmax(c_is_curved, axis=1), -1).astype(np.int64)
            self.curved_cell_mask = has_curved
            self.curved_cell_ids = np.where(has_curved)[0]
            self.straight_cell_ids = np.where(~has_curved)[0]
            # Store per-cell, per-side (0..3) 1D Hermite departure from chord delta_gamma_s(t) in monomials [1..t^5].
            # Sides: 0 (eta=0, v0->v1), 1 (xi=1, v1->v2), 2 (eta=1, v3->v2), 3 (xi=0, v0->v3).
            self._quad_delta = np.zeros((mesh.n_cells, 4, 2, 6), dtype=np.float64)
            pts = mesh.points
            quad_sides = ((0, 1, 0), (1, 2, 1), (3, 2, 2), (0, 3, 3))
            for cid in self.curved_cell_ids:
                q_verts = mesh.cells[cid]
                for s_idx, (va, vb, le) in enumerate(quad_sides):
                    edge_id = int(c2e[cid, le])
                    edge_crv = self.edge_curve[edge_id]
                    if edge_crv is None:
                        continue
                    x1 = pts[q_verts[va]]
                    x2 = pts[q_verts[vb]]
                    d = x2 - x1
                    p0, p1, q0, q1 = edge_crv.edge_hermite_data(x1, x2)
                    # delta_gamma(t) = gamma(t) - ((1-t)*x1 + t*x2) vanishes at t=0,1
                    if degree == 3:
                        # t*(1-t)^2*(p0 - d) + t^2*(t-1)*(p1 - d)
                        a0 = p0 - d
                        a1 = p1 - d
                        self._quad_delta[cid, s_idx, :, 1] = a0
                        self._quad_delta[cid, s_idx, :, 2] = -2.0 * a0 - a1
                        self._quad_delta[cid, s_idx, :, 3] = a0 + a1
                    else:
                        # Quintic Hermite departure: matches (0, p0-d, q0, 0, p1-d, q1)
                        a0 = p0 - d
                        a1 = p1 - d
                        self._quad_delta[cid, s_idx, :, 1] = a0
                        self._quad_delta[cid, s_idx, :, 2] = 0.5 * q0
                        self._quad_delta[cid, s_idx, :, 3] = -6.0 * a0 - 4.0 * a1 - 1.5 * q0 + 0.5 * q1
                        self._quad_delta[cid, s_idx, :, 4] = 8.0 * a0 + 7.0 * a1 + 1.5 * q0 - q1
                        self._quad_delta[cid, s_idx, :, 5] = -3.0 * a0 - 3.0 * a1 - 0.5 * q0 + 0.5 * q1

            # Verify curved quad corner Jacobians are strictly non-degenerate and non-inverted
            if len(self.curved_cell_ids) > 0:
                from fem.elements.lagrange import LagrangeQ1

                ref_c = mesh.ref_cell.vertices
                # Compute J at corners without calling inv (so singular corners raise ValueError, not LinAlgError)
                base_c = IsoparametricMap(LagrangeQ1(), use_geo_cells=False).evaluate(
                    mesh, ref_c, self.curved_cell_ids, compute_hess=False
                )
                J_c = base_c.J.copy()
                qd_c = self._quad_delta[self.curved_cell_ids]
                xi_c, eta_c = ref_c[:, 0], ref_c[:, 1]
                d0 = _bernadou_eval_1d_derivs(qd_c[:, 0], xi_c, 1)
                d1 = _bernadou_eval_1d_derivs(qd_c[:, 1], eta_c, 1)
                d2 = _bernadou_eval_1d_derivs(qd_c[:, 2], xi_c, 1)
                d3 = _bernadou_eval_1d_derivs(qd_c[:, 3], eta_c, 1)
                om_xi = (1.0 - xi_c)[None, :, None]
                xi_b = xi_c[None, :, None]
                om_eta = (1.0 - eta_c)[None, :, None]
                eta_b = eta_c[None, :, None]
                J_c[..., 0] += om_eta * d0[1] + eta_b * d2[1] + d1[0] - d3[0]
                J_c[..., 1] += -d0[0] + d2[0] + xi_b * d1[1] + om_xi * d3[1]
                det_c = np.linalg.det(J_c)  # (N_cv, 4)
                min_det = np.min(det_c, axis=1)
                bad_q = np.where(min_det <= 1e-12)[0]
                if len(bad_q) > 0:
                    bad_cid = int(self.curved_cell_ids[bad_q[0]])
                    n_ce = int(counts[bad_cid])
                    extra = (
                        " (cell has multiple curved boundary edges forming a ~180-degree corner; "
                        "remesh without double-boundary quads, e.g. split triangles before converting to quads)"
                        if n_ce > 1
                        else ""
                    )
                    raise ValueError(
                        f"Degenerate or inverted curved quad cell {bad_cid} in BernadouCurvedMap "
                        f"(min corner det(J)={float(min_det[bad_q[0]]):.3e}){extra}."
                    )

        if mesh.geo_cells is not None or int(getattr(mesh, "geo_order", 1)) >= 2:
            warnings.warn(
                f"Mesh has high-order geometry nodes (geo_order={mesh.geo_order}) that BernadouCurvedMap ignores "
                "(only primary corner vertices `mesh.cells` are used). Pass `order=1` when generating the mesh for "
                "BernadouCurvedMap, or omit `geometry_map` in FunctionSpace to use the mesh's IsoparametricMap.",
                UserWarning,
                stacklevel=2,
            )

    def _eval_curved_group(
        self, cids: IntArray, le: int, ref_pts: FloatArray, max_order: int = 1
    ) -> tuple[FloatArray, FloatArray, FloatArray | None, FloatArray | None, FloatArray | None]:
        """Evaluate F_K, J, and optional higher derivatives up to `max_order` (1..4) on one curved group."""
        A = _BERNADOU_A[le]
        b = _BERNADOU_B[le]
        uv = ref_pts @ A.T + b[None, :]  # (N_q, 2)
        u = uv[:, 0]  # (N_q,)
        v = uv[:, 1]  # (N_q,)
        n_c = len(cids)
        n_q = len(u)

        x3 = self._x3[cids]
        dx1 = self._dx1[cids]
        dx2 = self._dx2[cids]
        Qd = _bernadou_eval_1d_derivs(self._beta[cids], v, max_order)
        Qtd = _bernadou_eval_1d_derivs(self._beta_tilde[cids], u, max_order)

        Q0, Q1 = Qd[0], Qd[1]
        Qt0, Qt1 = Qtd[0], Qtd[1]
        S = Q0 + Qt0
        u3 = u[None, :, None]
        v3 = v[None, :, None]

        phys = x3[:, None, :] + dx1[:, None, :] * u3 + dx2[:, None, :] * v3 + 0.5 * (u3 * v3) * S
        dF_du = dx1[:, None, :] + 0.5 * v3 * (S + u3 * Qt1)
        dF_dv = dx2[:, None, :] + 0.5 * u3 * (S + v3 * Q1)
        J_tilde = np.stack([dF_du, dF_dv], axis=-1)
        J = np.einsum("cqau,ub->cqab", J_tilde, A)

        H_F = None
        if max_order >= 2:
            Q2, Qt2 = Qd[2], Qtd[2]
            d2_uu = 0.5 * v3 * (2.0 * Qt1 + u3 * Qt2)
            d2_vv = 0.5 * u3 * (2.0 * Q1 + v3 * Q2)
            d2_uv = 0.5 * (S + v3 * Q1 + u3 * Qt1)
            H_tilde = np.empty((n_c, n_q, 2, 2, 2), dtype=np.float64)
            H_tilde[:, :, :, 0, 0] = d2_uu
            H_tilde[:, :, :, 0, 1] = d2_uv
            H_tilde[:, :, :, 1, 0] = d2_uv
            H_tilde[:, :, :, 1, 1] = d2_vv
            H_F = np.einsum("cqauv,up,vr->cqapr", H_tilde, A, A)

        D3_F = None
        if max_order >= 3:
            Q3, Qt3 = Qd[3], Qtd[3]
            d3_uuu = 0.5 * v3 * (3.0 * Qt2 + u3 * Qt3)
            d3_uuv = 0.5 * (2.0 * Qt1 + u3 * Qt2)
            d3_uvv = 0.5 * (2.0 * Q1 + v3 * Q2)
            d3_vvv = 0.5 * u3 * (3.0 * Q2 + v3 * Q3)
            D3_tilde = np.empty((n_c, n_q, 2, 2, 2, 2), dtype=np.float64)
            D3_tilde[:, :, :, 0, 0, 0] = d3_uuu
            D3_tilde[:, :, :, 0, 0, 1] = D3_tilde[:, :, :, 0, 1, 0] = D3_tilde[:, :, :, 1, 0, 0] = d3_uuv
            D3_tilde[:, :, :, 0, 1, 1] = D3_tilde[:, :, :, 1, 0, 1] = D3_tilde[:, :, :, 1, 1, 0] = d3_uvv
            D3_tilde[:, :, :, 1, 1, 1] = d3_vvv
            D3_F = np.einsum("cqaprs,pi,rj,sk->cqaijk", D3_tilde, A, A, A)

        D4_F = None
        if max_order >= 4:
            Q4, Qt4 = Qd[4], Qtd[4]
            d4_uuuu = 0.5 * v3 * (4.0 * Qt3 + u3 * Qt4)
            d4_uuuv = 0.5 * (3.0 * Qt2 + u3 * Qt3)
            d4_uvvv = 0.5 * (3.0 * Q2 + v3 * Q3)
            d4_vvvv = 0.5 * u3 * (4.0 * Q3 + v3 * Q4)
            D4_tilde = np.zeros((n_c, n_q, 2, 2, 2, 2, 2), dtype=np.float64)
            D4_tilde[:, :, :, 0, 0, 0, 0] = d4_uuuu
            for p_idx in ((0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0)):
                D4_tilde[:, :, :, *p_idx] = d4_uuuv
            # d4_uuvv vanishes identically for Bernadou blending
            for p_idx in ((0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)):
                D4_tilde[:, :, :, *p_idx] = d4_uvvv
            D4_tilde[:, :, :, 1, 1, 1, 1] = d4_vvvv
            D4_F = np.einsum("cqaprst,pi,rj,sk,tl->cqaijkl", D4_tilde, A, A, A, A)

        return phys, J, H_F, D3_F, D4_F

    def eval_jets(
        self, mesh: Mesh, ref_pts: ArrayLike, cell_indices: IntArray | None = None, max_order: int = 4
    ) -> tuple[FloatArray, FloatArray, FloatArray | None, FloatArray | None, FloatArray | None]:
        """Evaluate F_K, J, and exact derivatives up to `max_order` (1..4) for mixed straight/curved cells."""
        pts = np.asarray(ref_pts, dtype=np.float64)
        c_idx = (
            np.arange(mesh.n_cells, dtype=np.int64)
            if cell_indices is None
            else np.asarray(cell_indices, dtype=np.int64)
        )
        n_c = len(c_idx)
        n_q = pts.shape[0]
        le_sel = self.curved_local_edge[c_idx]

        phys_pts = np.empty((n_c, n_q, 2), dtype=np.float64)
        J = np.empty((n_c, n_q, 2, 2), dtype=np.float64)
        H_F = np.zeros((n_c, n_q, 2, 2, 2), dtype=np.float64) if max_order >= 2 else None
        D3_F = np.zeros((n_c, n_q, 2, 2, 2, 2), dtype=np.float64) if max_order >= 3 else None
        D4_F = np.zeros((n_c, n_q, 2, 2, 2, 2, 2), dtype=np.float64) if max_order >= 4 else None

        straight_pos = np.where(le_sel < 0)[0]
        if len(straight_pos) > 0:
            aff = AffineMap().evaluate(mesh, pts, cell_indices=c_idx[straight_pos])
            phys_pts[straight_pos] = aff.phys_pts
            J[straight_pos] = aff.J

        for le in range(3):
            pos = np.where(le_sel == le)[0]
            if len(pos) == 0:
                continue
            p_sub, j_sub, h_sub, d3_sub, d4_sub = self._eval_curved_group(c_idx[pos], le, pts, max_order=max_order)
            phys_pts[pos] = p_sub
            J[pos] = j_sub
            if H_F is not None and h_sub is not None:
                H_F[pos] = h_sub
            if D3_F is not None and d3_sub is not None:
                D3_F[pos] = d3_sub
            if D4_F is not None and d4_sub is not None:
                D4_F[pos] = d4_sub

        return phys_pts, J, H_F, D3_F, D4_F

    def _eval_quad(
        self, c_idx: IntArray, ref_pts: FloatArray, compute_hess: bool, compute_d3: bool = False
    ) -> GeometryData:
        """Evaluate bilinear Coons-Gordon curved quadrilateral map at ref_pts."""
        from fem.elements.lagrange import LagrangeQ1

        base = IsoparametricMap(LagrangeQ1(), use_geo_cells=False).evaluate(
            self.mesh, ref_pts, cell_indices=c_idx, compute_hess=(compute_hess or compute_d3)
        )
        le_sel = self.curved_local_edge[c_idx]
        if np.all(le_sel < 0):
            if compute_d3:
                n_c, n_q = base.phys_pts.shape[:2]
                return GeometryData(
                    phys_pts=base.phys_pts,
                    J=base.J,
                    J_inv=base.J_inv,
                    det_J=base.det_J,
                    abs_det_J=base.abs_det_J,
                    H_F=base.H_F,
                    D3_F=np.zeros((n_c, n_q, 2, 2, 2, 2), dtype=np.float64),
                )
            return base

        xi = ref_pts[:, 0]
        eta = ref_pts[:, 1]
        n_q = len(xi)
        xi_p = np.stack([xi**m for m in range(6)], axis=0)  # (6, N_q)
        eta_p = np.stack([eta**m for m in range(6)], axis=0)
        xi_d1 = np.stack([m * (xi ** (m - 1)) if m >= 1 else np.zeros(n_q) for m in range(6)], axis=0)
        eta_d1 = np.stack([m * (eta ** (m - 1)) if m >= 1 else np.zeros(n_q) for m in range(6)], axis=0)

        delta = self._quad_delta[c_idx]  # (N_c, 4, 2, 6)
        d0 = np.einsum("cam,mq->cqa", delta[:, 0], xi_p)
        d1 = np.einsum("cam,mq->cqa", delta[:, 1], eta_p)
        d2 = np.einsum("cam,mq->cqa", delta[:, 2], xi_p)
        d3 = np.einsum("cam,mq->cqa", delta[:, 3], eta_p)

        phi0_x = 1.0 - xi
        phi1_x = xi
        phi0_y = 1.0 - eta
        phi1_y = eta

        dphi0_x = -np.ones_like(xi)
        dphi1_x = np.ones_like(xi)
        dphi0_y = -np.ones_like(eta)
        dphi1_y = np.ones_like(eta)

        phys_pts = (
            base.phys_pts
            + phi0_y[None, :, None] * d0
            + phi1_x[None, :, None] * d1
            + phi1_y[None, :, None] * d2
            + phi0_x[None, :, None] * d3
        )

        d0_x = np.einsum("cam,mq->cqa", delta[:, 0], xi_d1)
        d2_x = np.einsum("cam,mq->cqa", delta[:, 2], xi_d1)
        d1_y = np.einsum("cam,mq->cqa", delta[:, 1], eta_d1)
        d3_y = np.einsum("cam,mq->cqa", delta[:, 3], eta_d1)

        J = base.J.copy()
        J[:, :, :, 0] += (
            phi0_y[None, :, None] * d0_x
            + phi1_y[None, :, None] * d2_x
            + dphi1_x[None, :, None] * d1
            + dphi0_x[None, :, None] * d3
        )
        J[:, :, :, 1] += (
            phi1_x[None, :, None] * d1_y
            + phi0_x[None, :, None] * d3_y
            + dphi0_y[None, :, None] * d0
            + dphi1_y[None, :, None] * d2
        )

        H_F = None
        D3_F = None
        if (compute_hess or compute_d3) and base.H_F is not None:
            xi_d2 = np.stack([m * (m - 1) * (xi ** (m - 2)) if m >= 2 else np.zeros(n_q) for m in range(6)], axis=0)
            eta_d2 = np.stack([m * (m - 1) * (eta ** (m - 2)) if m >= 2 else np.zeros(n_q) for m in range(6)], axis=0)
            d0_xx = np.einsum("cam,mq->cqa", delta[:, 0], xi_d2)
            d2_xx = np.einsum("cam,mq->cqa", delta[:, 2], xi_d2)
            d1_yy = np.einsum("cam,mq->cqa", delta[:, 1], eta_d2)
            d3_yy = np.einsum("cam,mq->cqa", delta[:, 3], eta_d2)
            H_F = base.H_F.copy()
            H_F[:, :, :, 0, 0] += phi0_y[None, :, None] * d0_xx + phi1_y[None, :, None] * d2_xx
            H_F[:, :, :, 1, 1] += phi1_x[None, :, None] * d1_yy + phi0_x[None, :, None] * d3_yy
            d_xy = (
                dphi0_y[None, :, None] * d0_x
                + dphi1_y[None, :, None] * d2_x
                + dphi1_x[None, :, None] * d1_y
                + dphi0_x[None, :, None] * d3_y
            )
            H_F[:, :, :, 0, 1] += d_xy
            H_F[:, :, :, 1, 0] += d_xy

            if compute_d3:
                xi_d3 = np.stack(
                    [m * (m - 1) * (m - 2) * (xi ** (m - 3)) if m >= 3 else np.zeros(n_q) for m in range(6)], axis=0
                )
                eta_d3 = np.stack(
                    [m * (m - 1) * (m - 2) * (eta ** (m - 3)) if m >= 3 else np.zeros(n_q) for m in range(6)], axis=0
                )
                d0_xxx = np.einsum("cam,mq->cqa", delta[:, 0], xi_d3)
                d2_xxx = np.einsum("cam,mq->cqa", delta[:, 2], xi_d3)
                d1_yyy = np.einsum("cam,mq->cqa", delta[:, 1], eta_d3)
                d3_yyy = np.einsum("cam,mq->cqa", delta[:, 3], eta_d3)
                D3_F = np.zeros((len(c_idx), n_q, 2, 2, 2, 2), dtype=np.float64)
                D3_F[:, :, :, 0, 0, 0] = phi0_y[None, :, None] * d0_xxx + phi1_y[None, :, None] * d2_xxx
                d_xxy = d2_xx - d0_xx
                D3_F[:, :, :, 0, 0, 1] = D3_F[:, :, :, 0, 1, 0] = D3_F[:, :, :, 1, 0, 0] = d_xxy
                d_xyy = d1_yy - d3_yy
                D3_F[:, :, :, 0, 1, 1] = D3_F[:, :, :, 1, 0, 1] = D3_F[:, :, :, 1, 1, 0] = d_xyy
                D3_F[:, :, :, 1, 1, 1] = phi1_x[None, :, None] * d1_yyy + phi0_x[None, :, None] * d3_yyy

        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        return GeometryData(
            phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=np.abs(det_J), H_F=H_F, D3_F=D3_F
        )

    def evaluate(
        self,
        mesh: Mesh,
        ref_pts: ArrayLike,
        cell_indices: IntArray | None = None,
        compute_hess: bool = False,
        compute_d3: bool = False,
    ) -> GeometryData:
        pts = np.asarray(ref_pts, dtype=np.float64)
        c_idx = (
            np.arange(mesh.n_cells, dtype=np.int64)
            if cell_indices is None
            else np.asarray(cell_indices, dtype=np.int64)
        )
        if mesh.cell_type == "quad":
            return self._eval_quad(c_idx, pts, compute_hess=compute_hess, compute_d3=compute_d3)
        le_sel = self.curved_local_edge[c_idx]

        # Fast path when all selected cells are straight
        if np.all(le_sel < 0):
            return AffineMap().evaluate(mesh, pts, cell_indices=c_idx, compute_hess=compute_hess, compute_d3=compute_d3)

        max_order = 3 if compute_d3 else (2 if compute_hess else 1)
        phys_pts, J, H_F, D3_F, _ = self.eval_jets(mesh, pts, cell_indices=c_idx, max_order=max_order)
        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F, D3_F=D3_F)

    def _smooth_vertex_curves(self, tag: str = "boundary") -> dict[int, BoundaryCurve]:
        """Return `{vertex_idx: curve}` for boundary vertices whose incident edges on `tag` share one smooth curve."""
        mesh = self.mesh
        if tag not in mesh.facet_tags:
            raise KeyError(f"Unknown boundary tag '{tag}'. Available: {list(mesh.facet_tags)}")
        edge_ids = np.where(mesh.facet_tags[tag] & self.curved_edge_mask)[0]
        if len(edge_ids) == 0:
            return {}

        vert_curves: dict[int, list[BoundaryCurve]] = {}
        for eid in edge_ids:
            crv = self.edge_curve[int(eid)]
            if crv is None:
                continue
            u, v = mesh.edges[int(eid)]
            vert_curves.setdefault(int(u), []).append(crv)
            vert_curves.setdefault(int(v), []).append(crv)

        all_bnd_edges = np.where(mesh.facet_tags[tag] & mesh.is_boundary_edge)[0]
        bnd_deg: dict[int, int] = {}
        for eid in all_bnd_edges:
            u, v = mesh.edges[int(eid)]
            bnd_deg[int(u)] = bnd_deg.get(int(u), 0) + 1
            bnd_deg[int(v)] = bnd_deg.get(int(v), 0) + 1

        return {
            vidx: crvs[0]
            for vidx, crvs in vert_curves.items()
            if len(crvs) == bnd_deg.get(vidx, 0) and all(c is crvs[0] for c in crvs)
        }

    def boundary_vertex_geometry(self, tag: str = "boundary") -> dict[int, tuple[FloatArray, FloatArray, float]]:
        """Return `{vertex_idx: (unit_tangent, unit_outward_normal, signed_kappa)}` on smooth curved vertices."""
        pts = self.mesh.points
        return {vidx: crv.vertex_geometry(pts[vidx]) for vidx, crv in self._smooth_vertex_curves(tag).items()}

    def boundary_vertex_c2_geometry(
        self, tag: str = "boundary"
    ) -> dict[int, tuple[FloatArray, FloatArray, float, float, float]]:
        """Return `{vertex_idx: (tau, n, kappa, dkappa_ds, d2kappa_ds2)}` on smooth curved vertices."""
        pts = self.mesh.points
        return {vidx: crv.vertex_c2_geometry(pts[vidx]) for vidx, crv in self._smooth_vertex_curves(tag).items()}

    def curved_edge_unit_normals_at(self, edge_ids: ArrayLike, s_vals: ArrayLike) -> FloatArray:
        """Return exact unit normals `(len(edge_ids), len(s_vals), 2)` aligned with `mesh.edge_normals`."""
        e_arr = np.asarray(edge_ids, dtype=np.int64)
        s_arr = np.asarray(s_vals, dtype=np.float64)
        n_s = len(s_arr)
        normals = np.broadcast_to(self.mesh.edge_normals[e_arr, None, :], (len(e_arr), n_s, 2)).copy()
        ref_cell = self.mesh.ref_cell
        for k, eid in enumerate(e_arr):
            if not self.curved_edge_mask[eid]:
                continue
            cid = int(self.mesh.edge_to_cells[eid, 0])
            le = int(self.mesh.edge_local_idx[eid, 0])
            sgn = int(self.mesh.cell_edge_signs[cid, le])
            s_eval = s_arr if sgn > 0 else (1.0 - s_arr)
            pts_ref = ref_cell.edge_map(le, s_eval)
            geom = self.evaluate(self.mesh, pts_ref, np.array([cid], dtype=np.int64), compute_hess=False)
            a, b = ref_cell.local_edges[le]
            tau_ref = ref_cell.vertices[b] - ref_cell.vertices[a]
            t_phys = np.einsum("qap,p->qa", geom.J[0], tau_ref)
            t_unit = t_phys / np.linalg.norm(t_phys, axis=-1, keepdims=True)
            n_cand = np.stack([t_unit[:, 1], -t_unit[:, 0]], axis=-1)
            ref_dir = self.mesh.edge_normals[eid]
            flip_mask = (n_cand @ ref_dir) < 0.0
            n_cand[flip_mask] = -n_cand[flip_mask]
            normals[k] = n_cand
        return normals

    def curved_edge_midpoint_normals(self, edge_ids: ArrayLike) -> FloatArray:
        """Return exact unit normal at the midpoint of each edge, sign-aligned with `mesh.edge_normals`."""
        return self.curved_edge_unit_normals_at(edge_ids, np.array([0.5], dtype=np.float64))[:, 0, :]
