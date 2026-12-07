"""Lagrange finite elements (2D P1/P2/P3, Q1, DG P1, and 3D P1)."""

from __future__ import annotations

import sympy as sp
from sympy import Rational as R

from fem.elements.base import (
    DofLayout,
    SympyPolynomialElement,
    monomial_exponents_2d,
    monomial_exponents_3d,
    solve_vandermonde_2d,
    solve_vandermonde_3d,
)
from fem.reference.cells import REFERENCE_QUAD, REFERENCE_TETRAHEDRON, REFERENCE_TRIANGLE


class DiscontinuousLagrangeP0(SympyPolynomialElement):
    """Discontinuous scalar Lagrange element on triangle (1 cell-local DOF)."""

    name = "DG_P0"
    reference_cell = REFERENCE_TRIANGLE
    degree = 0
    default_quad_order = 1
    max_supported_deriv = 1
    dof_layout = DofLayout(cell_dofs=("u",), discontinuous=True)

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_2d(0)
        pts = [(1.0 / 3.0, 1.0 / 3.0)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C


class LagrangeP1(SympyPolynomialElement):
    """Linear Lagrange element on triangle (3 vertex DOFs)."""

    name = "P1"
    reference_cell = REFERENCE_TRIANGLE
    degree = 1
    default_quad_order = 2
    max_supported_deriv = 2
    dof_layout = DofLayout(vertex_dofs=("u",))

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_2d(1)
        pts = [(0, 0), (1, 0), (0, 1)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C


class DiscontinuousLagrangeP1(LagrangeP1):
    """Discontinuous linear Lagrange element on triangle (3 cell-local DOFs)."""

    name = "DG_P1"
    dof_layout = DofLayout(cell_dofs=("u0", "u1", "u2"), discontinuous=True)


class LagrangeP2(SympyPolynomialElement):
    """Quadratic Lagrange element on triangle (3 vertices + 3 edge midpoints)."""

    name = "P2"
    reference_cell = REFERENCE_TRIANGLE
    degree = 2
    default_quad_order = 4
    max_supported_deriv = 2
    dof_layout = DofLayout(vertex_dofs=("u",), edge_dofs=("u",))

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_2d(2)
        # Canonical order: v0, v1, v2, e0_mid(1-2), e1_mid(0-2), e2_mid(0-1)
        pts = [(0, 0), (1, 0), (0, 1), (R(1, 2), R(1, 2)), (0, R(1, 2)), (R(1, 2), 0)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C


class DiscontinuousLagrangeP2(LagrangeP2):
    """Discontinuous quadratic Lagrange element on triangle (6 cell-local DOFs)."""

    name = "DG_P2"
    dof_layout = DofLayout(cell_dofs=("u0", "u1", "u2", "e1", "e2", "e3"), discontinuous=True)


class LagrangeP3(SympyPolynomialElement):
    """Cubic Lagrange element on triangle (3 vertices, 2x3 edge trisection, 1 center)."""

    name = "P3"
    reference_cell = REFERENCE_TRIANGLE
    degree = 3
    default_quad_order = 6
    max_supported_deriv = 2
    dof_layout = DofLayout(vertex_dofs=("u",), edge_dofs=("u_1/3", "u_2/3"), cell_dofs=("u_center",))

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_2d(3)
        # Canonical order along local_edges:
        # e0: v1 -> v2: (2/3, 1/3), (1/3, 2/3)
        # e1: v0 -> v2: (0, 1/3), (0, 2/3)
        # e2: v0 -> v1: (1/3, 0), (2/3, 0)
        # center: (1/3, 1/3)
        pts = [
            (0, 0),
            (1, 0),
            (0, 1),
            (R(2, 3), R(1, 3)),
            (R(1, 3), R(2, 3)),
            (0, R(1, 3)),
            (0, R(2, 3)),
            (R(1, 3), 0),
            (R(2, 3), 0),
            (R(1, 3), R(1, 3)),
        ]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C


class DiscontinuousLagrangeQ0(SympyPolynomialElement):
    """Discontinuous piecewise-constant Lagrange element on quadrilateral [0, 1]^2 (1 cell-local DOF)."""

    name = "DG_Q0"
    reference_cell = REFERENCE_QUAD
    degree = 0
    default_quad_order = 1
    max_supported_deriv = 1
    dof_layout = DofLayout(cell_dofs=("u",), discontinuous=True)

    def _build_monomial_coeffs(self):
        exps = [(0, 0)]
        pts = [(0.5, 0.5)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C

    def pushforward(self, tab, geom, mesh, cell_indices, is_affine=False, geometry_map=None):
        return super().pushforward(tab, geom, mesh, cell_indices, is_affine=False, geometry_map=geometry_map)


class LagrangeQ1(SympyPolynomialElement):
    """Bilinear Lagrange element on quadrilateral [0, 1]^2 (4 vertex DOFs)."""

    name = "Q1"
    reference_cell = REFERENCE_QUAD
    degree = 1
    default_quad_order = 3
    max_supported_deriv = 1
    dof_layout = DofLayout(vertex_dofs=("u",))

    def _build_monomial_coeffs(self):
        exps = [(0, 0), (1, 0), (0, 1), (1, 1)]
        pts = [(0, 0), (1, 0), (1, 1), (0, 1)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C

    def pushforward(self, tab, geom, mesh, cell_indices, is_affine=False, geometry_map=None):
        return super().pushforward(tab, geom, mesh, cell_indices, is_affine=False, geometry_map=geometry_map)


class DiscontinuousLagrangeQ1(SympyPolynomialElement):
    """Bilinear Lagrange element on quadrilateral [0, 1]^2 (4 vertex DOFs)."""

    name = "DG_Q1"
    reference_cell = REFERENCE_QUAD
    degree = 1
    default_quad_order = 3
    max_supported_deriv = 1
    dof_layout = DofLayout(cell_dofs=("u0", "u1", "u2", "u3"), discontinuous=True)

    def _build_monomial_coeffs(self):
        exps = [(0, 0), (1, 0), (0, 1), (1, 1)]
        pts = [(0, 0), (1, 0), (1, 1), (0, 1)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C

    def pushforward(self, tab, geom, mesh, cell_indices, is_affine=False, geometry_map=None):
        return super().pushforward(tab, geom, mesh, cell_indices, is_affine=False, geometry_map=geometry_map)


class LagrangeP1_3D(SympyPolynomialElement):
    """Linear Lagrange element on tetrahedron (4 vertex DOFs)."""

    name = "P1_3D"
    reference_cell = REFERENCE_TETRAHEDRON
    degree = 1
    default_quad_order = 2
    max_supported_deriv = 1
    dof_layout = DofLayout(vertex_dofs=("u",))

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_3d(1)
        pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        C = solve_vandermonde_3d(exps, lambda m, x, y, z: [m.subs({x: px, y: py, z: pz}) for px, py, pz in pts])
        return exps, C
