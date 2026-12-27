"""C1-conforming plate elements: Argyris (P5), Bell (P5), HCT (macro-P3), and rHCT."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp
from sympy import Rational as R

from fem.elements.base import (
    DofLayout,
    FiniteElement,
    SympyPolynomialElement,
    Tabulation,
    _eval_monomial_basis_2d,
    monomial_exponents_2d,
    solve_vandermonde_2d,
)
from fem.reference.cells import REFERENCE_TRIANGLE
from fem.transforms.dof_transform import kirby_argyris_M, kirby_bell_M, kirby_hct_M, kirby_rhct_M

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray


class ArgyrisP5(SympyPolynomialElement):
    """C1-conforming quintic Argyris triangle (21 DOFs)."""

    name = "Argyris"
    reference_cell = REFERENCE_TRIANGLE
    degree = 5
    default_quad_order = 10
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"), edge_dofs=("dn",))

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = monomial_exponents_2d(5)
        verts = [(0, 0), (1, 0), (0, 1)]
        mids = [(R(1, 2), R(1, 2)), (0, R(1, 2)), (R(1, 2), 0)]
        n_hat = self.reference_cell.edge_normals
        assert n_hat is not None

        def eval_dofs(m: Any, x: Any, y: Any) -> list[Any]:
            dx = m.diff(x)
            dy = m.diff(y)
            dxx = dx.diff(x)
            dxy = dx.diff(y)
            dyy = dy.diff(y)
            vals = []
            for vx, vy in verts:
                sub = {x: vx, y: vy}
                vals.extend([m.subs(sub), dx.subs(sub), dy.subs(sub), dxx.subs(sub), dxy.subs(sub), dyy.subs(sub)])
            for e, (mx, my) in enumerate(mids):
                n0 = R(1) / sp.sqrt(2) if e == 0 else sp.Integer(int(n_hat[e, 0]))
                n1 = R(1) / sp.sqrt(2) if e == 0 else sp.Integer(int(n_hat[e, 1]))
                vals.append((n0 * dx + n1 * dy).subs({x: mx, y: my}))
            return vals

        C = solve_vandermonde_2d(exps, eval_dofs)
        return exps, C

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_argyris_M(mesh, cell_indices)


class BellP5(SympyPolynomialElement):
    """C1-conforming quintic Bell triangle (18 physical DOFs -> 21 ref basis functions)."""

    name = "Bell"
    reference_cell = REFERENCE_TRIANGLE
    degree = 4  # P4-complete subspace of P5
    default_quad_order = 10
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"))

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        exps = monomial_exponents_2d(5)
        verts = [(0, 0), (1, 0), (0, 1)]
        n_hat = self.reference_cell.edge_normals
        assert n_hat is not None
        s = sp.Symbol("s")
        L4 = R(70) * s**4 - R(140) * s**3 + R(90) * s**2 - R(20) * s + R(1)
        # Edge parameterizations along v_a -> v_b:
        edge_subs = [lambda x, y: {x: 1 - s, y: s}, lambda x, y: {x: 0, y: s}, lambda x, y: {x: s, y: 0}]

        def eval_dofs(m: Any, x: Any, y: Any) -> list[Any]:
            dx = m.diff(x)
            dy = m.diff(y)
            dxx = dx.diff(x)
            dxy = dx.diff(y)
            dyy = dy.diff(y)
            vals = []
            for vx, vy in verts:
                sub = {x: vx, y: vy}
                vals.extend([m.subs(sub), dx.subs(sub), dy.subs(sub), dxx.subs(sub), dxy.subs(sub), dyy.subs(sub)])
            for e in range(3):
                n0 = R(1) / sp.sqrt(2) if e == 0 else sp.Integer(int(n_hat[e, 0]))
                n1 = R(1) / sp.sqrt(2) if e == 0 else sp.Integer(int(n_hat[e, 1]))
                dn = (n0 * dx + n1 * dy).subs(edge_subs[e](x, y))
                vals.append(sp.integrate(L4 * dn, (s, 0, 1)))
            return vals

        C = solve_vandermonde_2d(exps, eval_dofs)
        return exps, C

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_bell_M(mesh, cell_indices)


def _solve_hct_subtriangle_coeffs(reduced: bool = False) -> tuple[list[tuple[int, int]], FloatArray]:
    """Build exact (3, 12, 10) polynomial coefficient tensor for HCT / rHCT subtriangles.

    Subtriangles:
      0: (v0, v1, bary) - touches exterior edge 2 (v0 -> v1)
      1: (v1, v2, bary) - touches exterior edge 0 (v1 -> v2)
      2: (v2, v0, bary) - touches exterior edge 1 (v2 -> v0)
    """
    rx, ry = sp.symbols("x y")
    exps = monomial_exponents_2d(3)
    mons = [rx**p * ry**q for p, q in exps]

    v0 = {rx: 0, ry: 0}
    v1 = {rx: 1, ry: 0}
    v2 = {rx: 0, ry: 1}
    bary = {rx: R(1, 3), ry: R(1, 3)}

    # Reference outward normals on exterior edges 0, 1, 2
    ext_normals = [(R(1) / sp.sqrt(2), R(1) / sp.sqrt(2)), (R(-1), R(0)), (R(0), R(-1))]
    # Subtriangle internal edges and their midpoints / normals:
    # edge 0_sub (v0 -> bary), shared by subtriangles 0 and 2
    # edge 1_sub (v1 -> bary), shared by subtriangles 1 and 0
    # edge 2_sub (v2 -> bary), shared by subtriangles 2 and 1
    e0_sub = {rx: R(1, 6), ry: R(1, 6)}
    e1_sub = {rx: R(2, 3), ry: R(1, 6)}
    e2_sub = {rx: R(1, 6), ry: R(2, 3)}
    n0_sub = (R(1), R(-1))  # orthogonal to (1/3, 1/3)
    n1_sub = (R(1), R(2))  # orthogonal to (-2/3, 1/3)
    n2_sub = (R(-2), R(-1))  # orthogonal to (1/3, -2/3)

    s = sp.Symbol("s")
    L2 = R(6) * s**2 - R(6) * s + R(1)
    edge_subs = [{rx: 1 - s, ry: s}, {rx: 0, ry: s}, {rx: s, ry: 0}]
    mids = [{rx: R(1, 2), ry: R(1, 2)}, {rx: 0, ry: R(1, 2)}, {rx: R(1, 2), ry: 0}]

    V = sp.zeros(30, 30)
    for i in range(10):
        m = mons[i]
        dx = m.diff(rx)
        dy = m.diff(ry)

        # DOF 0..2: v0 on subtriangle 0
        V[0 + i, 0] = m.subs(v0)
        V[0 + i, 1] = dx.subs(v0)
        V[0 + i, 2] = dy.subs(v0)
        # DOF 3..5: v1 on subtriangle 1
        V[10 + i, 3] = m.subs(v1)
        V[10 + i, 4] = dx.subs(v1)
        V[10 + i, 5] = dy.subs(v1)
        # DOF 6..8: v2 on subtriangle 2
        V[20 + i, 6] = m.subs(v2)
        V[20 + i, 7] = dx.subs(v2)
        V[20 + i, 8] = dy.subs(v2)

        # DOF 9..11: normal derivative / L2 moment on exterior edges 0 (sub 1), 1 (sub 2), 2 (sub 0)
        sub_for_edge = [1, 2, 0]
        for e in range(3):
            nx, ny = ext_normals[e]
            dn = nx * dx + ny * dy
            row = 10 * sub_for_edge[e] + i
            if reduced:
                V[row, 9 + e] = sp.integrate(L2 * dn.subs(edge_subs[e]), (s, 0, 1))
            else:
                V[row, 9 + e] = dn.subs(mids[e])

        # Internal C1 constraints (12..29) -> zero in the basis coefficients
        # C1 continuity at v1 (sub 0 == sub 1)
        V[0 + i, 12] = m.subs(v1)
        V[10 + i, 12] = -m.subs(v1)
        V[0 + i, 13] = dx.subs(v1)
        V[10 + i, 13] = -dx.subs(v1)
        V[0 + i, 14] = dy.subs(v1)
        V[10 + i, 14] = -dy.subs(v1)

        # C1 continuity at v2 (sub 1 == sub 2)
        V[10 + i, 15] = m.subs(v2)
        V[20 + i, 15] = -m.subs(v2)
        V[10 + i, 16] = dx.subs(v2)
        V[20 + i, 16] = -dx.subs(v2)
        V[10 + i, 17] = dy.subs(v2)
        V[20 + i, 17] = -dy.subs(v2)

        # C1 continuity at v0 (sub 2 == sub 0)
        V[20 + i, 18] = m.subs(v0)
        V[0 + i, 18] = -m.subs(v0)
        V[20 + i, 19] = dx.subs(v0)
        V[0 + i, 19] = -dx.subs(v0)
        V[20 + i, 20] = dy.subs(v0)
        V[0 + i, 20] = -dy.subs(v0)

        # C1 continuity at barycenter (sub 1 == sub 0, sub 2 == sub 0)
        V[10 + i, 21] = m.subs(bary)
        V[0 + i, 21] = -m.subs(bary)
        V[10 + i, 22] = dx.subs(bary)
        V[0 + i, 22] = -dx.subs(bary)
        V[10 + i, 23] = dy.subs(bary)
        V[0 + i, 23] = -dy.subs(bary)

        V[20 + i, 24] = m.subs(bary)
        V[0 + i, 24] = -m.subs(bary)
        V[20 + i, 25] = dx.subs(bary)
        V[0 + i, 25] = -dx.subs(bary)
        V[20 + i, 26] = dy.subs(bary)
        V[0 + i, 26] = -dy.subs(bary)

        # Normal derivative continuity at internal edge midpoints
        dn0s = n0_sub[0] * dx + n0_sub[1] * dy
        V[0 + i, 27] = dn0s.subs(e0_sub)
        V[20 + i, 27] = -dn0s.subs(e0_sub)

        dn1s = n1_sub[0] * dx + n1_sub[1] * dy
        V[10 + i, 28] = dn1s.subs(e1_sub)
        V[0 + i, 28] = -dn1s.subs(e1_sub)

        dn2s = n2_sub[0] * dx + n2_sub[1] * dy
        V[20 + i, 29] = dn2s.subs(e2_sub)
        V[10 + i, 29] = -dn2s.subs(e2_sub)

    V_inv = np.array(V.inv().evalf(30).tolist(), dtype=np.float64)
    # Rows 0..11 are the 12 basis functions; columns 0..9, 10..19, 20..29 are subtriangles 0, 1, 2
    C_sub = np.stack([V_inv[:12, 0:10], V_inv[:12, 10:20], V_inv[:12, 20:30]], axis=0)
    return exps, C_sub


def _classify_subtriangles(pts: FloatArray) -> IntArray:
    """Assign each ref triangle point (N_q, 2) to subtriangle 0, 1, or 2."""
    x = pts[:, 0]
    y = pts[:, 1]
    # Subtriangle boundaries from barycenter (1/3, 1/3) to vertices:
    # Ray 0 (v0 -> bary): y = x
    # Ray 1 (v1 -> bary): y = (1 - x) / 2  -> 2y + x - 1 = 0
    # Ray 2 (v2 -> bary): y = 1 - 2x       -> y + 2x - 1 = 0
    # Sub 0: (v0, v1, bary): y <= x and 2y + x <= 1
    # Sub 1: (v1, v2, bary): 2y + x >= 1 and y + 2x >= 1
    # Sub 2: (v2, v0, bary): else
    s0 = (y <= x + 1e-13) & (2.0 * y + x <= 1.0 + 1e-13)
    s1 = (~s0) & (y + 2.0 * x >= 1.0 - 1e-13)
    ids = np.where(s0, 0, np.where(s1, 1, 2))
    return ids.astype(np.int64)


class _BaseHCT(FiniteElement):
    reference_cell = REFERENCE_TRIANGLE
    is_macro = True
    macro_mode = "tri_bary"
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()

    def __init__(self, reduced: bool) -> None:
        self._reduced = reduced
        self._exps: list[tuple[int, int]] | None = None
        self._C_sub: FloatArray | None = None

    def _ensure_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        if self._C_sub is None or self._exps is None:
            self._exps, self._C_sub = _solve_hct_subtriangle_coeffs(reduced=self._reduced)
        return self._exps, self._C_sub

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        exps, C_sub = self._ensure_coeffs()
        if subcell_ids is None:
            subcell_ids = _classify_subtriangles(pts)

        n_q = pts.shape[0]
        n_ref = 12
        values = np.zeros((n_q, n_ref), dtype=np.float64)
        grads = np.zeros((n_q, n_ref, 2), dtype=np.float64) if max_deriv >= 1 else None
        hess = np.zeros((n_q, n_ref, 2, 2), dtype=np.float64) if max_deriv >= 2 else None

        for sid in range(3):
            mask = subcell_ids == sid
            if not np.any(mask):
                continue
            tab_s = _eval_monomial_basis_2d(pts[mask], exps, C_sub[sid], max_deriv)
            values[mask] = tab_s.values
            if grads is not None and tab_s.grads is not None:
                grads[mask] = tab_s.grads
            if hess is not None and tab_s.hess is not None:
                hess[mask] = tab_s.hess

        return Tabulation(values=values, grads=grads, hess=hess)


class HCTMacroCubic(_BaseHCT):
    """C1-conforming Hsieh-Clough-Tocher macro-cubic element (12 DOFs)."""

    name = "HCT"
    degree = 3
    default_quad_order = 6
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy"), edge_dofs=("dn",))

    def __init__(self) -> None:
        super().__init__(reduced=False)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_hct_M(mesh, cell_indices)


class ReducedHCTMacroCubic(_BaseHCT):
    """C1-conforming Reduced Hsieh-Clough-Tocher element (9 physical DOFs -> 12 ref functions)."""

    name = "rHCT"
    degree = 2
    default_quad_order = 6
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy"))

    def __init__(self) -> None:
        super().__init__(reduced=True)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_rhct_M(mesh, cell_indices)
