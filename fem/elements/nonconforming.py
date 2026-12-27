"""Nonconforming elements: Crouzeix-Raviart (P1), Rannacher-Turek (Q1rot), Morley (P2), and Zienkiewicz (BCIZ)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp
from sympy import Rational as R

from fem.elements.base import (
    DofLayout,
    FiniteElement,
    PhysicalBasis,
    SympyPolynomialElement,
    Tabulation,
    monomial_exponents_2d,
    solve_vandermonde_2d,
)
from fem.elements.hermite import CubicHermiteTriangle
from fem.reference.cells import REFERENCE_QUAD, REFERENCE_TRIANGLE
from fem.transforms.dof_transform import kirby_morley_M

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryData, GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray


class CrouzeixRaviartP1(SympyPolynomialElement):
    """Nonconforming linear Crouzeix-Raviart element (3 edge-midpoint DOFs)."""

    name = "CR"
    reference_cell = REFERENCE_TRIANGLE
    degree = 1
    default_quad_order = 2
    max_supported_deriv = 2
    is_nonconforming = True
    dof_layout = DofLayout(edge_dofs=("u",))

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = monomial_exponents_2d(1)
        # Edge midpoints opposite v0, v1, v2: e0=(1/2, 1/2), e1=(0, 1/2), e2=(1/2, 0)
        pts = [(R(1, 2), R(1, 2)), (0, R(1, 2)), (R(1, 2), 0)]
        C = solve_vandermonde_2d(exps, lambda m, x, y: [m.subs({x: px, y: py}) for px, py in pts])
        return exps, C


class RannacherTurekQuad(FiniteElement):
    """Nonconforming rotated-bilinear Rannacher-Turek quadrilateral element (4 edge DOFs).

    Uses the non-parametric physical rotated polynomial space
    ``span{1, tx, ty, tx^2 - ty^2}`` in a local orthonormal frame aligned with the
    bisector of the element bimedians so that ``P_1(K)`` is contained exactly on
    arbitrary convex quadrilaterals.

    Parameters
    ----------
    variant : {"mean", "midpoint"}, default "mean"
        - ``"mean"``: integral-mean edge DOFs ``(1/|e|) int_e u ds`` (classic Rannacher & Turek 1992).
          Guarantees ``int_e [v_h] ds = 0`` and passes the exact linear patch test to machine precision
          on arbitrary distorted convex quadrilaterals.
        - ``"midpoint"``: point-value edge-midpoint DOFs ``u(m_e)``.
    """

    reference_cell = REFERENCE_QUAD
    degree = 1
    default_quad_order = 4
    max_supported_deriv = 3
    is_nonconforming = True
    supported_curved_degrees = ()
    dof_layout = DofLayout(edge_dofs=("u",))

    def __init__(self, variant: str = "mean") -> None:
        key = str(variant).lower().strip()
        if key not in ("mean", "midpoint"):
            raise ValueError(f"RannacherTurekQuad variant must be 'mean' or 'midpoint', got {variant!r}.")
        self.variant = key
        self.name = "RannacherTurek" if key == "mean" else "RannacherTurekMidpoint"

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        """Tabulate reference `[0, 1]^2` Rannacher-Turek basis functions up to `max_deriv`."""
        pts = np.asarray(ref_pts, dtype=np.float64)
        n_q = pts.shape[0]
        xh = 2.0 * pts[:, 0] - 1.0
        yh = 2.0 * pts[:, 1] - 1.0
        c = 1.5 if self.variant == "mean" else 1.0

        values = 0.25 * np.column_stack(
            [
                1.0 - 2.0 * yh + c * (yh * yh - xh * xh),
                1.0 + 2.0 * xh + c * (xh * xh - yh * yh),
                1.0 + 2.0 * yh + c * (yh * yh - xh * xh),
                1.0 - 2.0 * xh + c * (xh * xh - yh * yh),
            ]
        )

        grads = None
        if max_deriv >= 1:
            grads = np.empty((n_q, 4, 2), dtype=np.float64)
            grads[:, 0, 0] = -c * xh
            grads[:, 0, 1] = -1.0 + c * yh
            grads[:, 1, 0] = 1.0 + c * xh
            grads[:, 1, 1] = -c * yh
            grads[:, 2, 0] = -c * xh
            grads[:, 2, 1] = 1.0 + c * yh
            grads[:, 3, 0] = -1.0 + c * xh
            grads[:, 3, 1] = -c * yh

        hess = None
        if max_deriv >= 2:
            hess = np.zeros((n_q, 4, 2, 2), dtype=np.float64)
            for i, sgn in enumerate((-1.0, 1.0, -1.0, 1.0)):
                hess[:, i, 0, 0] = 2.0 * c * sgn
                hess[:, i, 1, 1] = -2.0 * c * sgn

        d3 = np.zeros((n_q, 4, 2, 2, 2), dtype=np.float64) if max_deriv >= 3 else None
        return Tabulation(values=values, grads=grads, hess=hess, d3=d3)

    def _cell_local_basis_data(
        self, mesh: Mesh, cell_indices: IntArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """Build per-cell `(center, e1, e2, h_c, C)` for physical space `span{1, tx, ty, tx^2 - ty^2}`."""
        X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
        center = X.mean(axis=1)  # (N_c, 2)
        m0 = 0.5 * (X[:, 0] + X[:, 1])
        m1 = 0.5 * (X[:, 1] + X[:, 2])
        m2 = 0.5 * (X[:, 2] + X[:, 3])
        m3 = 0.5 * (X[:, 3] + X[:, 0])

        d1 = m1 - m3  # bimedian e3 -> e1
        d2 = m2 - m0  # bimedian e0 -> e2
        len1 = np.linalg.norm(d1, axis=1, keepdims=True)
        len2 = np.linalg.norm(d2, axis=1, keepdims=True)
        u1 = d1 / len1
        u2 = d2 / len2

        # Orthonormal frame aligned with the bisector of u1 and rot(-90)(u2):
        # guarantees strict unisolvence on every non-degenerate convex quad.
        u2_rot = np.stack([u2[:, 1], -u2[:, 0]], axis=1)
        u2_rot = np.where(np.sum(u1 * u2_rot, axis=1, keepdims=True) < 0.0, -u2_rot, u2_rot)
        e1 = u1 + u2_rot
        e1_norm = np.linalg.norm(e1, axis=1, keepdims=True)
        e1 = np.where(e1_norm > 1e-14, e1 / np.maximum(e1_norm, 1e-30), u1)
        e2 = np.stack([-e1[:, 1], e1[:, 0]], axis=1)
        h_c = 0.5 * (len1[:, 0] + len2[:, 0])

        def _eval_mon(pts_c: FloatArray) -> FloatArray:
            rel = (pts_c - center[:, None, :]) / h_c[:, None, None]
            tx = np.einsum("cma,ca->cm", rel, e1)
            ty = np.einsum("cma,ca->cm", rel, e2)
            return np.stack([np.ones_like(tx), tx, ty, tx * tx - ty * ty], axis=-1)

        if self.variant == "midpoint":
            mids = np.stack([m0, m1, m2, m3], axis=1)
            V = _eval_mon(mids)
        else:
            # 2-point Gauss-Legendre along each straight edge is exact for degree <= 3
            s1 = 0.5 - 1.0 / (2.0 * np.sqrt(3.0))
            s2 = 0.5 + 1.0 / (2.0 * np.sqrt(3.0))
            edge_a = X[:, [0, 1, 2, 3]]
            edge_b = X[:, [1, 2, 3, 0]]
            V = 0.5 * (_eval_mon((1.0 - s1) * edge_a + s1 * edge_b) + _eval_mon((1.0 - s2) * edge_a + s2 * edge_b))

        C = np.linalg.inv(V)  # (N_c, 4, 4): phi_i = sum_j C[c, j, i] * mon_j
        return center, e1, e2, h_c, C

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        """Evaluate non-parametric physical Rannacher-Turek basis directly at `geom.phys_pts`."""
        center, e1, e2, h_c, C = self._cell_local_basis_data(mesh, cell_indices)
        phys_pts = geom.phys_pts  # (N_c, N_q, 2)
        n_c, n_q, _ = phys_pts.shape

        rel = (phys_pts - center[:, None, :]) / h_c[:, None, None]
        tx = np.einsum("cqa,ca->cq", rel, e1)
        ty = np.einsum("cqa,ca->cq", rel, e2)
        M_q = np.stack([np.ones_like(tx), tx, ty, tx * tx - ty * ty], axis=-1)
        values = np.einsum("cqj,cji->cqi", M_q, C)

        grads = None
        if tab.grads is not None:
            inv_h = 1.0 / h_c[:, None, None]
            dM = np.zeros((n_c, n_q, 4, 2), dtype=np.float64)
            dM[:, :, 1, :] = e1[:, None, :] * inv_h
            dM[:, :, 2, :] = e2[:, None, :] * inv_h
            dM[:, :, 3, :] = (2.0 * tx[:, :, None] * e1[:, None, :] - 2.0 * ty[:, :, None] * e2[:, None, :]) * inv_h
            grads = np.einsum("cqja,cji->cqia", dM, C)

        hess = None
        if tab.hess is not None:
            inv_h2 = 1.0 / (h_c * h_c)[:, None, None]
            H3 = 2.0 * (e1[:, :, None] * e1[:, None, :] - e2[:, :, None] * e2[:, None, :]) * inv_h2
            h_const = np.einsum("cab,ci->ciab", H3, C[:, 3, :])
            hess = np.broadcast_to(h_const[:, None, :, :, :], (n_c, n_q, 4, 2, 2)).copy()

        d3 = np.zeros((n_c, n_q, 4, 2, 2, 2), dtype=np.float64) if tab.d3 is not None else None
        return PhysicalBasis(values=values, grads=grads, hess=hess, d3=d3)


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

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = monomial_exponents_2d(2)
        n_hat = self.reference_cell.edge_normals
        assert n_hat is not None
        mids = [(R(1, 2), R(1, 2)), (0, R(1, 2)), (R(1, 2), 0)]

        def eval_dofs(m: Any, x: Any, y: Any) -> list[Any]:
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

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_morley_M(mesh, cell_indices, geometry_map=geometry_map)


class ZienkiewiczTriangle(CubicHermiteTriangle):
    """Nonconforming 9-DOF Zienkiewicz (BCIZ) plate bending triangle (u, ux, uy at 3 vertices).

    Bazeley-Cheung-Irons-Zienkiewicz (1965) 9-dimensional P2-complete subspace of P3(K)
    defined by eliminating the cubic bubble via the affine-invariant constraint
    ``p(a_c) = (1/3) sum_i p(a_i) + (1/6) sum_i grad(p)(a_i) . (a_c - a_i)``.
    C0-continuous across edges with normal slope continuous at vertices; passes the H2
    patch test and converges optimally (O(h) in H2, O(h^2) in L2) on 3-directional meshes.
    """

    name = "Zienkiewicz"
    reference_cell = REFERENCE_TRIANGLE
    degree = 2
    default_quad_order = 6
    max_supported_deriv = 3
    is_nonconforming = True
    is_h2_compatible = True
    continuity_order = 0
    supported_curved_degrees = ()
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy"))
