"""Hermite finite elements: Cubic Hermite Triangle (reduced & full) and Bicubic Hermite Quad."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp
from sympy import Rational as R

from fem.elements.base import (
    DofLayout,
    PhysicalBasis,
    SympyPolynomialElement,
    Tabulation,
    monomial_exponents_2d,
    solve_vandermonde_2d,
)
from fem.reference.cells import REFERENCE_QUAD, REFERENCE_TRIANGLE
from fem.transforms.dof_transform import bicubic_hermite_quad_M, hermite_triangle_M

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryData, GeometryMap
    from fem.typing import FloatArray, IntArray


class CubicHermiteTriangle(SympyPolynomialElement):
    """Reduced 9-DOF cubic Hermite triangle (u, ux, uy at 3 vertices; centroid bubble eliminated)."""

    name = "Hermite"
    reference_cell = REFERENCE_TRIANGLE
    degree = 2  # P2-complete (bubble eliminated); cubics minus bubble
    default_quad_order = 6
    max_supported_deriv = 2
    supported_curved_degrees = ()
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy"))

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = monomial_exponents_2d(3)
        rx, ry = sp.symbols("x y")
        p1, p2, p3 = rx, ry, R(1) - rx - ry

        # Exact reduced cubic Hermite basis matching Ciarlet / thesis notebook:
        # DOFs: [v0(u, ux, uy), v1(u, ux, uy), v2(u, ux, uy)]
        q0 = p3**2 * (R(3) - R(2) * p3) + R(2) * p1 * p2 * p3
        r0 = p3**2 * p1 + R(1, 2) * p1 * p2 * p3
        s0 = p3**2 * p2 + R(1, 2) * p1 * p2 * p3

        q1 = p1**2 * (R(3) - R(2) * p1) + R(2) * p1 * p2 * p3
        r1 = p1**2 * (p1 - R(1)) - p1 * p2 * p3
        s1 = p1**2 * p2 + R(1, 2) * p1 * p2 * p3

        q2 = p2**2 * (R(3) - R(2) * p2) + R(2) * p1 * p2 * p3
        r2 = p2**2 * p1 + R(1, 2) * p1 * p2 * p3
        s2 = p2**2 * (p2 - R(1)) - p1 * p2 * p3

        basis = [q0, r0, s0, q1, r1, s1, q2, r2, s2]
        C = np.zeros((9, len(exps)), dtype=np.float64)
        for i, b in enumerate(basis):
            poly = sp.Poly(sp.expand(b), rx, ry)
            for j, (px, py) in enumerate(exps):
                C[i, j] = float(poly.coeff_monomial(rx**px * ry**py))
        return exps, C

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return hermite_triangle_M(mesh, cell_indices)


class CubicHermiteTriangleFull(SympyPolynomialElement):
    """Full 10-DOF P3-complete cubic Hermite triangle (9 vertex DOFs + 1 centroid value)."""

    name = "HermiteFull"
    reference_cell = REFERENCE_TRIANGLE
    degree = 3
    default_quad_order = 6
    max_supported_deriv = 2
    supported_curved_degrees = ()
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy"), cell_dofs=("u_center",))

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = monomial_exponents_2d(3)
        verts = [(0, 0), (1, 0), (0, 1)]

        def eval_dofs(m: Any, x: Any, y: Any) -> list[Any]:
            dx = m.diff(x)
            dy = m.diff(y)
            vals = []
            for vx, vy in verts:
                vals.extend([m.subs({x: vx, y: vy}), dx.subs({x: vx, y: vy}), dy.subs({x: vx, y: vy})])
            vals.append(m.subs({x: R(1, 3), y: R(1, 3)}))
            return vals

        C = solve_vandermonde_2d(exps, eval_dofs)
        return exps, C

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        M9 = hermite_triangle_M(mesh, cell_indices)
        n_c = M9.shape[0]
        M10 = np.zeros((n_c, 10, 10), dtype=np.float64)
        M10[:, :9, :9] = M9
        M10[:, 9, 9] = 1.0
        return M10


class BicubicHermiteQuad(SympyPolynomialElement):
    """C1-conforming 16-DOF bicubic Hermite element on Cartesian rectangles (u, ux, uy, uxy per vertex)."""

    name = "BicubicHermite"
    reference_cell = REFERENCE_QUAD
    degree = 3
    default_quad_order = 6
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()
    requires_cartesian_rect = True
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxy"))

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = [(i, j) for i in range(4) for j in range(4)]
        verts = [(0, 0), (1, 0), (1, 1), (0, 1)]

        def eval_dofs(m: Any, x: Any, y: Any) -> list[Any]:
            dx = m.diff(x)
            dy = m.diff(y)
            dxy = dx.diff(y)
            vals = []
            for vx, vy in verts:
                vals.extend(
                    [m.subs({x: vx, y: vy}), dx.subs({x: vx, y: vy}), dy.subs({x: vx, y: vy}), dxy.subs({x: vx, y: vy})]
                )
            return vals

        C = solve_vandermonde_2d(exps, eval_dofs)
        return exps, C

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return bicubic_hermite_quad_M(mesh, cell_indices)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = True,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        # On Cartesian rectangles, Q1 map is strictly affine (D^2 F == 0).
        X = mesh.points[mesh.cells[cell_indices]]
        off1 = np.max(np.abs(X[:, 1, 1] - X[:, 0, 1]))
        off2 = np.max(np.abs(X[:, 3, 0] - X[:, 0, 0]))
        if off1 > 1e-11 or off2 > 1e-11:
            raise ValueError("BicubicHermiteQuad requires axis-aligned rectangular elements.")
        return super().pushforward(tab, geom, mesh, cell_indices, is_affine=True, geometry_map=geometry_map)
