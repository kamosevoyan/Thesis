"""Vectorized geometry mappings (Affine, Isoparametric, Cubic Hermite curvilinear)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from fem.transforms.curves import BoundaryCurve


@dataclass
class GeometryData:
    """Evaluated physical coordinates and Jacobian quantities at quadrature points."""

    phys_pts: np.ndarray  # (N_cells, N_q, dim)
    J: np.ndarray  # (N_cells, N_q, dim, dim)  J[..., a, b] = dx_a / dxi_b
    J_inv: np.ndarray  # (N_cells, N_q, dim, dim)  J_inv[..., p, a] = dxi_p / dx_a
    det_J: np.ndarray  # (N_cells, N_q)
    abs_det_J: np.ndarray  # (N_cells, N_q)
    H_F: np.ndarray | None = None  # (N_cells, N_q, dim, dim, dim)  H_F[..., a, p, r] = d^2 F_a / (dxi_p dxi_r)


class GeometryMap(ABC):
    """Abstract mapping from reference cell coordinates to physical elements."""

    is_affine: bool = False

    @abstractmethod
    def evaluate(
        self, mesh, ref_pts: np.ndarray, cell_indices: np.ndarray | None = None, compute_hess: bool = False
    ) -> GeometryData:
        """Evaluate mapping and Jacobian (and optional H_F when compute_hess=True) at ref_pts (N_q, dim)."""


class AffineMap(GeometryMap):
    """Exact affine mapping for triangles (2D) and tetrahedra (3D)."""

    is_affine = True

    def evaluate(
        self, mesh, ref_pts: np.ndarray, cell_indices: np.ndarray | None = None, compute_hess: bool = False
    ) -> GeometryData:
        ref_pts = np.asarray(ref_pts, dtype=np.float64)
        cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, dim+1, dim)
        n_c = X.shape[0]
        n_q = ref_pts.shape[0]
        dim = mesh.dim

        # x = x0 + sum_b (x_{b+1} - x0) * xi_b
        # Shape functions: [1 - sum(xi), xi_0, ..., xi_{dim-1}]
        l0 = 1.0 - np.sum(ref_pts, axis=1, keepdims=True)
        N = np.concatenate([l0, ref_pts], axis=1)  # (N_q, dim+1)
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
        H_F = np.zeros((n_c, n_q, dim, dim, dim), dtype=np.float64) if compute_hess else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F)


class IsoparametricMap(GeometryMap):
    """Isoparametric mapping using an arbitrary scalar Lagrange geometry element (e.g. Q1, curved P2/P3)."""

    def __init__(self, geo_element, use_geo_cells: bool = True) -> None:
        self.geo_element = geo_element
        self.use_geo_cells = use_geo_cells
        self.is_affine = False

    def evaluate(
        self, mesh, ref_pts: np.ndarray, cell_indices: np.ndarray | None = None, compute_hess: bool = False
    ) -> GeometryData:
        ref_pts = np.asarray(ref_pts, dtype=np.float64)
        if self.use_geo_cells and mesh.geo_cells is not None:
            cells = mesh.geo_cells if cell_indices is None else mesh.geo_cells[cell_indices]
        else:
            cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, n_geo, dim)

        tab = self.geo_element.tabulate(ref_pts, max_deriv=2 if compute_hess else 1)
        N = tab.values  # (N_q, n_geo)
        dN = tab.grads  # (N_q, n_geo, dim)

        phys_pts = np.einsum("qi,cid->cqd", N, X)
        # J[c, q, a, b] = sum_i X[c, i, a] * dN[q, i, b]
        J = np.einsum("cia,qib->cqab", X, dN)
        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        H_F = np.einsum("cia,qipr->cqapr", X, tab.hess) if (compute_hess and tab.hess is not None) else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F)


def quad_diagonal_intersections(points: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    O = v0 + alpha[:, None] * d02
    return O, alpha, beta


def classify_quad_diag_subtriangles(ref_pts: np.ndarray) -> np.ndarray:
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

    @staticmethod
    def subtriangle_jacobians(mesh, cell_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-cell, per-subtriangle constant (J_sub, J_inv_sub) of shape (N_c, 4, 2, 2)."""
        cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, 4, 2)
        O, _, _ = quad_diagonal_intersections(mesh.points, cells)
        v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        n_c = X.shape[0]
        J_sub = np.empty((n_c, 4, 2, 2), dtype=np.float64)
        # m=0: col0 = v1 - v0, col1 = 2*O - v0 - v1
        J_sub[:, 0, :, 0] = v1 - v0
        J_sub[:, 0, :, 1] = 2.0 * O - v0 - v1
        # m=1: col0 = v1 + v2 - 2*O, col1 = v2 - v1
        J_sub[:, 1, :, 0] = v1 + v2 - 2.0 * O
        J_sub[:, 1, :, 1] = v2 - v1
        # m=2: col0 = v2 - v3, col1 = v2 + v3 - 2*O
        J_sub[:, 2, :, 0] = v2 - v3
        J_sub[:, 2, :, 1] = v2 + v3 - 2.0 * O
        # m=3: col0 = 2*O - v3 - v0, col1 = v3 - v0
        J_sub[:, 3, :, 0] = 2.0 * O - v3 - v0
        J_sub[:, 3, :, 1] = v3 - v0
        J_inv_sub = np.linalg.inv(J_sub)
        return J_sub, J_inv_sub

    def evaluate(
        self,
        mesh,
        ref_pts: np.ndarray,
        cell_indices: np.ndarray | None = None,
        compute_hess: bool = False,
        subcell_ids: np.ndarray | None = None,
    ) -> GeometryData:
        ref_pts = np.asarray(ref_pts, dtype=np.float64)
        cells = mesh.cells if cell_indices is None else mesh.cells[cell_indices]
        X = mesh.points[cells]  # (N_c, 4, 2)
        O, _, _ = quad_diagonal_intersections(mesh.points, cells)
        n_c = X.shape[0]
        n_q = ref_pts.shape[0]

        sids = (
            classify_quad_diag_subtriangles(ref_pts) if subcell_ids is None else np.asarray(subcell_ids, dtype=np.int64)
        )
        xi = ref_pts[:, 0]
        eta = ref_pts[:, 1]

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
                + l2[None, :, None] * O[:, None, :]
            )
            J[:, mask, :, :] = J_sub[:, m : m + 1, :, :]
            J_inv[:, mask, :, :] = J_inv_sub[:, m : m + 1, :, :]

        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        H_F = np.zeros((n_c, n_q, 2, 2, 2), dtype=np.float64) if compute_hess else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F)


def _eval_cubic_hermite_10_ref(
    ref_pts: np.ndarray, compute_hess: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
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
    if compute_hess:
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
    return N, dN, ddN


_HERMITE10_CACHE: tuple[np.ndarray, list[tuple[int, int]]] | None = None


def _cubic_hermite_10_coeffs() -> tuple[np.ndarray, list[tuple[int, int]]]:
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

    def __init__(
        self,
        boundary_tangent_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        boundary_normal_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        arc_scale: float = 1.0,
    ) -> None:
        if boundary_tangent_fn is None and boundary_normal_fn is None:
            raise ValueError("Provide either boundary_tangent_fn or boundary_normal_fn.")
        self.boundary_tangent_fn = boundary_tangent_fn
        self.boundary_normal_fn = boundary_normal_fn
        self.arc_scale = arc_scale
        self.is_affine = False

    def _unit_tangents(self, pts: np.ndarray) -> np.ndarray:
        if self.boundary_tangent_fn is not None:
            t = np.asarray(self.boundary_tangent_fn(pts), dtype=np.float64)
        else:
            n = np.asarray(self.boundary_normal_fn(pts), dtype=np.float64)
            t = np.stack([-n[:, 1], n[:, 0]], axis=1)
        nrm = np.linalg.norm(t, axis=1, keepdims=True)
        return t / np.where(nrm > 0, nrm, 1.0)

    def evaluate(
        self, mesh, ref_pts: np.ndarray, cell_indices: np.ndarray | None = None, compute_hess: bool = False
    ) -> GeometryData:
        ref_pts = np.asarray(ref_pts, dtype=np.float64)
        c_idx = np.arange(mesh.n_cells) if cell_indices is None else np.asarray(cell_indices)
        cells = mesh.cells[c_idx]
        X = mesh.points[cells]  # (N_c, 3, 2)

        N, dN, ddN = _eval_cubic_hermite_10_ref(ref_pts, compute_hess=compute_hess)

        # Edge chords along reference local edges:
        # e2: v0->v1, e1: v0->v2, e0: v1->v2
        v0, v1, v2 = X[:, 0], X[:, 1], X[:, 2]
        v11 = v1 - v0  # at v0 along e2 (v0->v1)
        v12 = v2 - v0  # at v0 along e1 (v0->v2)
        v21 = v0 - v1  # at v1 along e2 (v1->v0)
        v22 = v2 - v1  # at v1 along e0 (v1->v2)
        v31 = v0 - v2  # at v2 along e1 (v2->v0)
        v32 = v1 - v2  # at v2 along e0 (v2->v1)
        xc = (v0 + v1 + v2) / 3.0

        # Replace tangents on boundary edges using exact boundary tangents
        bnd_edges = mesh.is_boundary_edge[mesh.cell_to_edges[c_idx]]  # (N_c, 3): [e0, e1, e2]

        def curve_pair(p_a, p_b, chord_ab, chord_ba, mask):
            if not np.any(mask):
                return chord_ab, chord_ba
            ta = self._unit_tangents(p_a[mask])
            tb = self._unit_tangents(p_b[mask])
            L = np.linalg.norm(chord_ab[mask], axis=1, keepdims=True) * self.arc_scale
            # Orient tangent at p_a toward p_b, and at p_b toward p_a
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

        ctrl = np.stack([v0, v1, v2, v11, v12, v21, v22, v31, v32, xc], axis=1)  # (N_c, 10, 2)
        phys_pts = np.einsum("qi,cid->cqd", N, ctrl)
        J = np.einsum("cia,qib->cqab", ctrl, dN)
        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        H_F = np.einsum("cia,qipr->cqapr", ctrl, ddN) if (compute_hess and ddN is not None) else None
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F)


# Fixed orientation-preserving affine pullbacks R_{e*}: (xi, eta) -> (u, v) = (lambda_a, lambda_b)
# for each curved local edge e* in {0, 1, 2}, keeping det(A_{e*}) = +1:
#   e*=0 (opp v0, arc v1->v2): u = xi,          v = eta
#   e*=1 (opp v1, arc v2->v0): u = eta,         v = 1 - xi - eta
#   e*=2 (opp v2, arc v0->v1): u = 1 - xi - eta, v = xi
_BERNADOU_EDGE_TRIPLETS: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
_BERNADOU_A: tuple[np.ndarray, ...] = (
    np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
    np.array([[0.0, 1.0], [-1.0, -1.0]], dtype=np.float64),
    np.array([[-1.0, -1.0], [1.0, 0.0]], dtype=np.float64),
)
_BERNADOU_B: tuple[np.ndarray, ...] = (
    np.array([0.0, 0.0], dtype=np.float64),
    np.array([0.0, 1.0], dtype=np.float64),
    np.array([1.0, 0.0], dtype=np.float64),
)


class BernadouCurvedMap(GeometryMap):
    """Bernadou exact-boundary blending map F_K in (P_n)^2 (n = 3 or n = 5).

    Leaves the two interior sides of each boundary triangle strictly affine while
    replacing the curved boundary side with a cubic (n=3) or quintic (n=5) Hermite
    approximation matching exact curve position, tangent (n=3,5), and curvature (n=5).
    """

    def __init__(
        self, mesh, curve: "BoundaryCurve | dict[str, BoundaryCurve]", degree: int = 3, tag: str = "boundary"
    ) -> None:
        if mesh.cell_type not in ("triangle", "quad"):
            raise ValueError(
                f"BernadouCurvedMap supports 2D triangular or quadrilateral meshes, got '{mesh.cell_type}'."
            )
        if degree not in (3, 5):
            raise ValueError(f"BernadouCurvedMap degree must be 3 or 5, got {degree}.")
        self.mesh = mesh
        self.degree = int(degree)
        self.is_affine = False

        if isinstance(curve, dict):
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
            for eid in np.where(mask)[0]:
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
                    "Bernadou curved C1 elements require at most 1 curved edge per triangle; "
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
                eid = int(c2e[cid, le])
                crv = self.edge_curve[eid]
                assert crv is not None
                opp, va, vb = _BERNADOU_EDGE_TRIPLETS[le]
                tri = mesh.cells[cid]
                x3 = pts[tri[opp]]
                x1 = pts[tri[va]]
                x2 = pts[tri[vb]]
                d = x2 - x1
                p0, p1, q0, q1 = crv.edge_hermite_data(x1, x2)

                self._x3[cid] = x3
                self._dx1[cid] = x1 - x3
                self._dx2[cid] = x2 - x3
                if degree == 3:
                    self._beta[cid, :, 0] = -d + p0
                    self._beta[cid, :, 1] = 2.0 * d - (p0 + p1)
                    self._beta_tilde[cid, :, 0] = d - p1
                    self._beta_tilde[cid, :, 1] = -2.0 * d + (p0 + p1)
                else:
                    self._beta[cid, :, 0] = -d + p0
                    self._beta[cid, :, 1] = -d + p0 + 0.5 * q0
                    self._beta[cid, :, 2] = 9.0 * d - (5.0 * p0 + 4.0 * p1) - 0.5 * (2.0 * q0 - q1)
                    self._beta[cid, :, 3] = -6.0 * d + 3.0 * (p0 + p1) + 0.5 * (q0 - q1)
                    self._beta_tilde[cid, :, 0] = d - p1
                    self._beta_tilde[cid, :, 1] = d - p1 + 0.5 * q1
                    self._beta_tilde[cid, :, 2] = -9.0 * d + (5.0 * p1 + 4.0 * p0) - 0.5 * (2.0 * q1 - q0)
                    self._beta_tilde[cid, :, 3] = 6.0 * d - 3.0 * (p1 + p0) + 0.5 * (q1 - q0)
        else:
            # Quadrilateral: Coons-Gordon boundary blending supporting 0..4 curved edges per quad
            has_curved = counts > 0
            self.curved_local_edge = np.where(has_curved, np.argmax(c_is_curved, axis=1), -1).astype(np.int64)
            self.curved_cell_mask = has_curved
            self.curved_cell_ids = np.where(has_curved)[0]
            self.straight_cell_ids = np.where(~has_curved)[0]
            # Store per-cell, per-side (0..3) 1D Hermite departure from chord delta_gamma_s(t) in monomials [1..t^5]
            # Side 0 (eta=0, xi: v0->v1), Side 1 (xi=1, eta: v1->v2), Side 2 (eta=1, xi: v3->v2), Side 3 (xi=0, eta: v0->v3)
            self._quad_delta = np.zeros((mesh.n_cells, 4, 2, 6), dtype=np.float64)
            pts = mesh.points
            quad_sides = ((0, 1, 0), (1, 2, 1), (3, 2, 2), (0, 3, 3))
            for cid in self.curved_cell_ids:
                q_verts = mesh.cells[cid]
                for s_idx, (va, vb, le) in enumerate(quad_sides):
                    eid = int(c2e[cid, le])
                    crv = self.edge_curve[eid]
                    if crv is None:
                        continue
                    x1 = pts[q_verts[va]]
                    x2 = pts[q_verts[vb]]
                    d = x2 - x1
                    p0, p1, q0, q1 = crv.edge_hermite_data(x1, x2)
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

    def _eval_curved_group(
        self, cids: np.ndarray, le: int, ref_pts: np.ndarray, compute_hess: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Evaluate F_K, J, and optional H_F on a batch of curved cells sharing local edge `le`."""
        A = _BERNADOU_A[le]
        b = _BERNADOU_B[le]
        uv = ref_pts @ A.T + b[None, :]  # (N_q, 2)
        u = uv[:, 0]  # (N_q,)
        v = uv[:, 1]  # (N_q,)

        x3 = self._x3[cids]  # (N_g, 2)
        dx1 = self._dx1[cids]
        dx2 = self._dx2[cids]
        beta = self._beta[cids]  # (N_g, 2, L)
        btilde = self._beta_tilde[cids]  # (N_g, 2, L)

        n_poly = self.degree - 1
        v_pow = np.stack([v**l for l in range(n_poly)], axis=0)  # (L, N_q)
        u_pow = np.stack([u**l for l in range(n_poly)], axis=0)

        Q = np.einsum("cal,lq->cqa", beta, v_pow)
        Qt = np.einsum("cal,lq->cqa", btilde, u_pow)
        uv_half = 0.5 * (u * v)[None, :, None]

        phys = (
            x3[:, None, :]
            + dx1[:, None, :] * u[None, :, None]
            + dx2[:, None, :] * v[None, :, None]
            + uv_half * (Q + Qt)
        )

        # Derivatives of Q(v) wrt v and Qt(u) wrt u
        vp_pow = np.stack([l * (v ** (l - 1)) if l >= 1 else np.zeros_like(v) for l in range(n_poly)], axis=0)
        up_pow = np.stack([l * (u ** (l - 1)) if l >= 1 else np.zeros_like(u) for l in range(n_poly)], axis=0)
        Qp = np.einsum("cal,lq->cqa", beta, vp_pow)
        Qtp = np.einsum("cal,lq->cqa", btilde, up_pow)

        S = Q + Qt
        dF_du = dx1[:, None, :] + 0.5 * v[None, :, None] * (S + u[None, :, None] * Qtp)
        dF_dv = dx2[:, None, :] + 0.5 * u[None, :, None] * (S + v[None, :, None] * Qp)
        J_tilde = np.stack([dF_du, dF_dv], axis=-1)  # (N_g, N_q, 2, 2)
        J = np.einsum("cqau,ub->cqab", J_tilde, A)

        H_F = None
        if compute_hess:
            vpp_pow = np.stack(
                [l * (l - 1) * (v ** (l - 2)) if l >= 2 else np.zeros_like(v) for l in range(n_poly)], axis=0
            )
            upp_pow = np.stack(
                [l * (l - 1) * (u ** (l - 2)) if l >= 2 else np.zeros_like(u) for l in range(n_poly)], axis=0
            )
            Qpp = np.einsum("cal,lq->cqa", beta, vpp_pow)
            Qtpp = np.einsum("cal,lq->cqa", btilde, upp_pow)

            d2_uu = 0.5 * v[None, :, None] * (2.0 * Qtp + u[None, :, None] * Qtpp)
            d2_vv = 0.5 * u[None, :, None] * (2.0 * Qp + v[None, :, None] * Qpp)
            d2_uv = 0.5 * (S + v[None, :, None] * Qp + u[None, :, None] * Qtp)
            H_tilde = np.empty((len(cids), len(u), 2, 2, 2), dtype=np.float64)
            H_tilde[:, :, :, 0, 0] = d2_uu
            H_tilde[:, :, :, 0, 1] = d2_uv
            H_tilde[:, :, :, 1, 0] = d2_uv
            H_tilde[:, :, :, 1, 1] = d2_vv
            H_F = np.einsum("cqauv,up,vr->cqapr", H_tilde, A, A)

        return phys, J, H_F

    def _eval_quad(self, c_idx: np.ndarray, ref_pts: np.ndarray, compute_hess: bool) -> GeometryData:
        """Evaluate bilinear Coons-Gordon curved quadrilateral map at ref_pts."""
        from fem.elements.lagrange import LagrangeQ1

        base = IsoparametricMap(LagrangeQ1(), use_geo_cells=False).evaluate(
            self.mesh, ref_pts, cell_indices=c_idx, compute_hess=compute_hess
        )
        le_sel = self.curved_local_edge[c_idx]
        if np.all(le_sel < 0):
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
        if compute_hess and base.H_F is not None:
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

        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=np.abs(det_J), H_F=H_F)

    def evaluate(
        self, mesh, ref_pts: np.ndarray, cell_indices: np.ndarray | None = None, compute_hess: bool = False
    ) -> GeometryData:
        ref_pts = np.asarray(ref_pts, dtype=np.float64)
        c_idx = (
            np.arange(mesh.n_cells, dtype=np.int64)
            if cell_indices is None
            else np.asarray(cell_indices, dtype=np.int64)
        )
        if mesh.cell_type == "quad":
            return self._eval_quad(c_idx, ref_pts, compute_hess=compute_hess)
        n_c = len(c_idx)
        n_q = ref_pts.shape[0]
        le_sel = self.curved_local_edge[c_idx]

        # Fast path when all selected cells are straight
        if np.all(le_sel < 0):
            return AffineMap().evaluate(mesh, ref_pts, cell_indices=c_idx, compute_hess=compute_hess)

        phys_pts = np.empty((n_c, n_q, 2), dtype=np.float64)
        J = np.empty((n_c, n_q, 2, 2), dtype=np.float64)
        H_F = np.zeros((n_c, n_q, 2, 2, 2), dtype=np.float64) if compute_hess else None

        straight_pos = np.where(le_sel < 0)[0]
        if len(straight_pos) > 0:
            aff = AffineMap().evaluate(mesh, ref_pts, cell_indices=c_idx[straight_pos], compute_hess=compute_hess)
            phys_pts[straight_pos] = aff.phys_pts
            J[straight_pos] = aff.J

        for le in range(3):
            pos = np.where(le_sel == le)[0]
            if len(pos) == 0:
                continue
            p_sub, j_sub, h_sub = self._eval_curved_group(c_idx[pos], le, ref_pts, compute_hess=compute_hess)
            phys_pts[pos] = p_sub
            J[pos] = j_sub
            if compute_hess and h_sub is not None and H_F is not None:
                H_F[pos] = h_sub

        J_inv = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        abs_det_J = np.abs(det_J)
        return GeometryData(phys_pts=phys_pts, J=J, J_inv=J_inv, det_J=det_J, abs_det_J=abs_det_J, H_F=H_F)

    def boundary_vertex_geometry(self, tag: str = "boundary") -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
        """Return `{vertex_idx: (unit_tangent, unit_outward_normal, signed_kappa)}` on smooth curved vertices."""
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

        # Check full boundary vertex incidence so mixed curved/straight corners are left to tangent checks
        all_bnd_edges = np.where(mesh.facet_tags[tag] & mesh.is_boundary_edge)[0]
        bnd_deg: dict[int, int] = {}
        for eid in all_bnd_edges:
            u, v = mesh.edges[int(eid)]
            bnd_deg[int(u)] = bnd_deg.get(int(u), 0) + 1
            bnd_deg[int(v)] = bnd_deg.get(int(v), 0) + 1

        out: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
        for vidx, crvs in vert_curves.items():
            # Require all incident boundary edges on `tag` to share the same smooth curve
            if len(crvs) == bnd_deg.get(vidx, 0) and all(c is crvs[0] for c in crvs):
                out[vidx] = crvs[0].vertex_geometry(mesh.points[vidx])
        return out

    def curved_edge_midpoint_normals(self, edge_ids: np.ndarray) -> np.ndarray:
        """Return exact unit normal at the midpoint of each edge, sign-aligned with `mesh.edge_normals`."""
        e_arr = np.asarray(edge_ids, dtype=np.int64)
        normals = self.mesh.edge_normals[e_arr].copy()
        ref_cell = self.mesh.ref_cell
        for k, eid in enumerate(e_arr):
            if not self.curved_edge_mask[eid]:
                continue
            cid = int(self.mesh.edge_to_cells[eid, 0])
            le = int(self.mesh.edge_local_idx[eid, 0])
            mid_ref = ref_cell.edge_map(le, np.array([0.5], dtype=np.float64))
            geom = self.evaluate(self.mesh, mid_ref, np.array([cid], dtype=np.int64), compute_hess=False)
            a, b = ref_cell.local_edges[le]
            tau_ref = ref_cell.vertices[b] - ref_cell.vertices[a]
            t_phys = geom.J[0, 0] @ tau_ref
            t_unit = t_phys / float(np.linalg.norm(t_phys))
            n_cand = np.array([t_unit[1], -t_unit[0]], dtype=np.float64)
            if float(np.dot(n_cand, normals[k])) < 0.0:
                n_cand = -n_cand
            normals[k] = n_cand
        return normals
