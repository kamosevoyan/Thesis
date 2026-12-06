"""Nonconforming finite elements: Crouzeix-Raviart (P1) and Morley (P2)."""

from __future__ import annotations

import numpy as np
import sympy as sp
from sympy import Rational as R

from fem.elements.base import DofLayout, SympyPolynomialElement, monomial_exponents_2d, solve_vandermonde_2d
from fem.reference.cells import REFERENCE_TRIANGLE
from fem.transforms.dof_transform import kirby_morley_M


class CrouzeixRaviartP1(SympyPolynomialElement):
    """Nonconforming linear Crouzeix-Raviart element (3 edge-midpoint DOFs)."""

    name = "CR"
    reference_cell = REFERENCE_TRIANGLE
    degree = 1
    default_quad_order = 2
    max_supported_deriv = 2
    is_nonconforming = True
    dof_layout = DofLayout(edge_dofs=("u",))

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_2d(1)
        # Edge midpoints opposite v0, v1, v2: e0=(1/2, 1/2), e1=(0, 1/2), e2=(1/2, 0)
        pts = [(R(1, 2), R(1, 2)), (0, R(1, 2)), (R(1, 2), 0)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C


class MorleyP2(SympyPolynomialElement):
    """Nonconforming quadratic Morley plate element (3 vertex values + 3 edge normal derivs)."""

    name = "Morley"
    reference_cell = REFERENCE_TRIANGLE
    degree = 2
    default_quad_order = 4
    max_supported_deriv = 2
    is_nonconforming = True
    is_h2_compatible = True
    uses_geometry_map_in_transform = True
    dof_layout = DofLayout(vertex_dofs=("u",), edge_dofs=("dn",))

    def _build_monomial_coeffs(self):
        exps = monomial_exponents_2d(2)
        n_hat = self.reference_cell.edge_normals
        mids = [(R(1, 2), R(1, 2)), (0, R(1, 2)), (R(1, 2), 0)]

        def eval_dofs(m, x, y):
            dx = m.diff(x)
            dy = m.diff(y)
            vals = [m.subs({x: 0, y: 0}), m.subs({x: 1, y: 0}), m.subs({x: 0, y: 1})]
            for e, (mx, my) in enumerate(mids):
                # Reference normals are exact multiples of 1/sqrt(2) or 1
                n0 = sp.nsimplify(n_hat[e, 0]) if e != 0 else R(1) / sp.sqrt(2)
                n1 = sp.nsimplify(n_hat[e, 1]) if e != 0 else R(1) / sp.sqrt(2)
                dn = n0 * dx + n1 * dy
                vals.append(dn.subs({x: mx, y: my}))
            return vals

        C = solve_vandermonde_2d(exps, eval_dofs)
        return exps, C

    def transform_matrix(self, mesh, cell_indices: np.ndarray, geometry_map=None) -> np.ndarray:
        return kirby_morley_M(mesh, cell_indices, geometry_map=geometry_map)
