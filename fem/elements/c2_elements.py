"""C2-conforming 2D triangular finite elements: Zenisek P9, CT-3 septic, and PS-12 quintic."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp
from sympy import Rational as R
from sympy.polys.domains import QQ
from sympy.polys.matrices import DomainMatrix

from fem.elements.base import (
    DofLayout,
    FiniteElement,
    SympyPolynomialElement,
    Tabulation,
    _eval_monomial_basis_2d,
    monomial_exponents_2d,
)
from fem.elements.c1_elements import _classify_subtriangles
from fem.reference.cells import REFERENCE_TRIANGLE
from fem.reference.quadrature import ps12_ref_subtriangles
from fem.transforms.dof_transform import kirby_c2hct_M, kirby_c2ps12_M, kirby_zenisek_M

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray

_C3_VERTEX_DOFS: tuple[str, ...] = ("u", "ux", "uy", "uxx", "uxy", "uyy", "uxxx", "uxxy", "uxyy", "uyyy")

_C4_VERTEX_DOFS: tuple[str, ...] = _C3_VERTEX_DOFS + ("uxxxx", "uxxxy", "uxxyy", "uxyyy", "uyyyy")

_CT3_EDGE_DOFS: tuple[str, ...] = ("d2n_1/3", "dn", "d2n_2/3")
_CT3_EDGE_S: tuple[float, ...] = (1.0 / 3.0, 0.5, 2.0 / 3.0)

_CT3_INTERIOR_COORDS: tuple[tuple[R, R], ...] = (
    (R(1, 3), R(1, 3)),
    (R(4, 9), R(1, 9)),
    (R(4, 9), R(4, 9)),
    (R(1, 9), R(4, 9)),
    (R(3, 8), R(1, 4)),
    (R(3, 8), R(3, 8)),
    (R(1, 4), R(3, 8)),
    (R(1, 5), R(1, 5)),
    (R(3, 5), R(1, 5)),
    (R(1, 5), R(3, 5)),
)

_PS12_EDGE_DOFS: tuple[str, ...] = ("d2n_1/4", "dn_1/4", "u_1/2", "d2n_1/2", "dn_3/4", "d2n_3/4")
_PS12_EDGE_S: tuple[float, ...] = (0.25, 0.25, 0.5, 0.5, 0.75, 0.75)
_PS12_EDGE_FLIP_PERM: tuple[int, ...] = (5, 4, 2, 3, 1, 0)

# Strictly interior S3-symmetric PS-12 cell evaluation nodes:
# barycenter (sid 6), 3 midpoints (bary, m_i), 3 midpoints (bary, q_i), 3 midpoints (p_i, q_i)
_PS12_INTERIOR_NODES: tuple[tuple[R, R, int], ...] = (
    (R(1, 3), R(1, 3), 6),
    (R(5, 12), R(5, 12), 8),
    (R(1, 6), R(5, 12), 10),
    (R(5, 12), R(1, 6), 6),
    (R(7, 24), R(7, 24), 6),
    (R(5, 12), R(7, 24), 8),
    (R(7, 24), R(5, 12), 10),
    (R(1, 8), R(1, 8), 0),
    (R(3, 4), R(1, 8), 1),
    (R(1, 8), R(3, 4), 3),
)

_REF_VERTS_QQ: tuple[tuple[R, R], ...] = ((R(0), R(0)), (R(1), R(0)), (R(0), R(1)))
_REF_EDGE_PARAMS: tuple[tuple[R, R, R, R, tuple[int, int]], ...] = (
    # (x0, dx, y0, dy, nonunit_normal_qq): edge 0: v1->v2, edge 1: v2->v0, edge 2: v0->v1
    (R(1), R(-1), R(0), R(1), (1, 1)),
    (R(0), R(0), R(0), R(1), (-1, 0)),
    (R(0), R(1), R(0), R(0), (0, -1)),
)


def _eval_directional_qq(
    mons: list[Any], rx: Any, ry: Any, xval: Any, yval: Any, dirs: list[tuple[Any, Any]]
) -> list[Any]:
    """Evaluate directional derivative along `dirs` on monomial list at `(xval, yval)` in `QQ`."""
    sub = {rx: xval, ry: yval}
    out = []
    for m in mons:
        cur = m
        for vx, vy in dirs:
            cur = vx * cur.diff(rx) + vy * cur.diff(ry)
        out.append(QQ.from_sympy(cur.subs(sub)))
    return out


def _affine_monomial_change_qq(
    exps: list[tuple[int, int]], x_coeffs: tuple[Any, Any, Any], y_coeffs: tuple[Any, Any, Any]
) -> Any:
    """Build exact rational `(n_mon, n_mon)` matrix mapping `(x, y)` monomials to `(u, v)` ones.

    Here `x(u, v) = x_coeffs[0] + x_coeffs[1]*u + x_coeffs[2]*v` and likewise for `y`.
    """
    deg = max(p + q for p, q in exps)
    n_mon = len(exps)
    idx_map = {e: k for k, e in enumerate(exps)}

    def _mul_lin(poly_arr: list[Any], lin: tuple[Any, Any, Any]) -> list[Any]:
        a0, a1, a2 = [QQ.from_sympy(v) for v in lin]
        nxt = [QQ(0)] * n_mon
        for k, val in enumerate(poly_arr):
            if val == 0:
                continue
            p, q = exps[k]
            if a0 != 0:
                nxt[k] += val * a0
            if a1 != 0 and (p + 1, q) in idx_map:
                nxt[idx_map[(p + 1, q)]] += val * a1
            if a2 != 0 and (p, q + 1) in idx_map:
                nxt[idx_map[(p, q + 1)]] += val * a2
        return nxt

    def _mul_poly(pa: list[Any], pb: list[Any]) -> list[Any]:
        out = [QQ(0)] * n_mon
        for i, va in enumerate(pa):
            if va == 0:
                continue
            pa_i, qa_i = exps[i]
            for j, vb in enumerate(pb):
                if vb == 0:
                    continue
                target = (pa_i + exps[j][0], qa_i + exps[j][1])
                t_idx = idx_map.get(target)
                if t_idx is not None:
                    out[t_idx] += va * vb
        return out

    unit = [QQ(0)] * n_mon
    unit[0] = QQ(1)
    pow_x = [unit]
    pow_y = [unit]
    for _ in range(deg):
        pow_x.append(_mul_lin(pow_x[-1], x_coeffs))
        pow_y.append(_mul_lin(pow_y[-1], y_coeffs))

    rows = [_mul_poly(pow_x[p], pow_y[q]) for p, q in exps]
    return DomainMatrix(rows, (n_mon, n_mon), QQ).to_Matrix()


@lru_cache(maxsize=1)
def _zenisek_data() -> tuple[list[tuple[int, int]], FloatArray]:
    """Build exact `(exps, C)` for the 55-DOF C2 Zenisek P9 triangle."""
    rx, ry = sp.symbols("x y")
    exps = monomial_exponents_2d(9)
    mons = [rx**p * ry**q for p, q in exps]
    n_mon = len(mons)

    dof_rows = []
    for vx, vy in _REF_VERTS_QQ:
        sub = {rx: vx, ry: vy}
        for d in range(5):
            for a in range(d, -1, -1):
                b = d - a
                dof_rows.append([QQ.from_sympy(m.diff(rx, a).diff(ry, b).subs(sub)) for m in mons])

    for x0, dx, y0, dy, nrm in _REF_EDGE_PARAMS:
        for s_val, order_n in ((R(1, 3), 2), (R(1, 2), 1), (R(2, 3), 2)):
            px = x0 + s_val * dx
            py = y0 + s_val * dy
            dof_rows.append(_eval_directional_qq(mons, rx, ry, px, py, [nrm] * order_n))

    dof_rows.append([QQ.from_sympy(m.subs({rx: R(1, 3), ry: R(1, 3)})) for m in mons])

    # V[m, j] = functional_j(m) -> row i of V^{-1} expands true functional basis_i in mons
    dm_V = DomainMatrix([[dof_rows[j][i] for j in range(n_mon)] for i in range(n_mon)], (n_mon, n_mon), QQ)
    C = np.array(dm_V.inv().to_Matrix().evalf(30).tolist(), dtype=np.float64)

    # Rescale edge-0 normal derivatives from (1, 1) to unit normal (1, 1)/sqrt(2)
    C[45, :] *= 2.0
    C[46, :] *= math.sqrt(2.0)
    C[47, :] *= 2.0
    return exps, C


def _solve_c2_macro_local_coeffs(
    degree: int,
    subtris: tuple[tuple[tuple[R, R], tuple[R, R], tuple[R, R]], ...],
    vertex_sub_ids: tuple[int, int, int],
    vertex_order: int,
    edge_specs: tuple[tuple[int, int, R, int], ...],
    interior_nodes: tuple[tuple[R, R, int], ...],
    extra_c3_pairs: tuple[tuple[tuple[R, R], tuple[int, int]], ...] = (),
) -> tuple[list[tuple[int, int]], FloatArray, FloatArray, FloatArray]:
    """Solve exact C2 macro-triangle spline basis and convert each subtriangle to local `(u, v)` coords."""
    rx, ry = sp.symbols("x y")
    exps = monomial_exponents_2d(degree)
    mons = [rx**p * ry**q for p, q in exps]
    n_mon = len(mons)
    n_sub = len(subtris)
    n_cols = n_sub * n_mon

    def _edge_key(va: tuple[R, R], vb: tuple[R, R]) -> tuple[tuple[R, R], tuple[R, R]]:
        return (va, vb) if va <= vb else (vb, va)

    # 1. C2 continuity equations across all shared interior subtriangle edges
    edge_owners: dict[tuple[tuple[R, R], tuple[R, R]], list[tuple[int, tuple[R, R], tuple[R, R]]]] = {}
    for sid, tri in enumerate(subtris):
        for i in range(3):
            va, vb = tri[i], tri[(i + 1) % 3]
            edge_owners.setdefault(_edge_key(va, vb), []).append((sid, va, vb))

    crows = []
    for owners in edge_owners.values():
        if len(owners) != 2:
            continue
        (s_a, va, vb), (s_b, _, _) = owners
        dxv, dyv = vb[0] - va[0], vb[1] - va[1]
        nrm = (-dyv, dxv)
        for ord_n in (0, 1, 2):
            deg_tr = degree - ord_n
            dirs = [nrm] * ord_n
            for j in range(deg_tr + 1):
                tj = R(j, deg_tr)
                px = va[0] + tj * dxv
                py = va[1] + tj * dyv
                vals = _eval_directional_qq(mons, rx, ry, px, py, dirs)
                row = [QQ(0)] * n_cols
                for m_i, v in enumerate(vals):
                    row[s_a * n_mon + m_i] = v
                    row[s_b * n_mon + m_i] = -v
                crows.append(row)

    # Primary-vertex C3 continuity across the pair of subtriangles meeting at each vertex (needed for PS-12)
    for (vx, vy), (s_a, s_b) in extra_c3_pairs:
        sub = {rx: vx, ry: vy}
        for a in range(3, -1, -1):
            b = 3 - a
            vals = [QQ.from_sympy(m.diff(rx, a).diff(ry, b).subs(sub)) for m in mons]
            row = [QQ(0)] * n_cols
            for m_i, v in enumerate(vals):
                row[s_a * n_mon + m_i] = v
                row[s_b * n_mon + m_i] = -v
            crows.append(row)

    K_dm = DomainMatrix(crows, (len(crows), n_cols), QQ).nullspace().transpose()

    # 2. Boundary and interior functional rows
    drows = []
    edge_0_scales: dict[int, float] = {}
    for vi, (vx, vy) in enumerate(_REF_VERTS_QQ):
        sid = vertex_sub_ids[vi]
        sub = {rx: vx, ry: vy}
        for d in range(vertex_order + 1):
            for a in range(d, -1, -1):
                b = d - a
                vals = [QQ.from_sympy(m.diff(rx, a).diff(ry, b).subs(sub)) for m in mons]
                row = [QQ(0)] * n_cols
                for m_i, v in enumerate(vals):
                    row[sid * n_mon + m_i] = v
                drows.append(row)

    for e, sid, s_val, ord_n in edge_specs:
        x0, dx, y0, dy, nrm = _REF_EDGE_PARAMS[e]
        px, py = x0 + s_val * dx, y0 + s_val * dy
        vals = _eval_directional_qq(mons, rx, ry, px, py, [nrm] * ord_n)
        row = [QQ(0)] * n_cols
        for m_i, v in enumerate(vals):
            row[sid * n_mon + m_i] = v
        dof_idx = len(drows)
        drows.append(row)
        if e == 0 and ord_n > 0:
            edge_0_scales[dof_idx] = math.sqrt(2.0) if ord_n == 1 else 2.0

    for px, py, sid in interior_nodes:
        sub = {rx: px, ry: py}
        vals = [QQ.from_sympy(m.subs(sub)) for m in mons]
        row = [QQ(0)] * n_cols
        for m_i, v in enumerate(vals):
            row[sid * n_mon + m_i] = v
        drows.append(row)

    n_dof = len(drows)
    dm_all = DomainMatrix(drows, (n_dof, n_cols), QQ)
    dm_sys = dm_all * K_dm
    if dm_sys.shape[0] != dm_sys.shape[1] or dm_sys.rank() != n_dof:
        raise RuntimeError(f"Expected invertible {n_dof}x{n_dof} macro C2 system, got shape {dm_sys.shape}.")
    C_global_sym = (K_dm * dm_sys.inv()).transpose().to_Matrix()

    # 3. Convert each subtriangle block to local unit coordinates (u, v) for machine-precision stability
    C_loc = np.empty((n_dof, n_sub, n_mon), dtype=np.float64)
    v0_sub = np.empty((n_sub, 2), dtype=np.float64)
    J_inv_sub = np.empty((n_sub, 2, 2), dtype=np.float64)
    for sid, (va, vb, vc) in enumerate(subtris):
        x_lin = (va[0], vb[0] - va[0], vc[0] - va[0])
        y_lin = (va[1], vb[1] - va[1], vc[1] - va[1])
        T_s = _affine_monomial_change_qq(exps, x_lin, y_lin)
        block = C_global_sym[:, sid * n_mon : (sid + 1) * n_mon] * T_s
        C_loc[:, sid, :] = np.array(block.evalf(30).tolist(), dtype=np.float64)

        p_a = np.array([float(va[0]), float(va[1])], dtype=np.float64)
        p_b = np.array([float(vb[0]), float(vb[1])], dtype=np.float64)
        p_c = np.array([float(vc[0]), float(vc[1])], dtype=np.float64)
        v0_sub[sid] = p_a
        J_inv_sub[sid] = np.linalg.inv(np.column_stack([p_b - p_a, p_c - p_a]))

    for dof_idx, scale in edge_0_scales.items():
        C_loc[dof_idx] *= scale

    return exps, C_loc, v0_sub, J_inv_sub


@lru_cache(maxsize=1)
def _c2_hct_data() -> tuple[list[tuple[int, int]], FloatArray, FloatArray, FloatArray]:
    bary = (R(1, 3), R(1, 3))
    subtris = (
        (_REF_VERTS_QQ[0], _REF_VERTS_QQ[1], bary),
        (_REF_VERTS_QQ[1], _REF_VERTS_QQ[2], bary),
        (_REF_VERTS_QQ[2], _REF_VERTS_QQ[0], bary),
    )
    sub_for_edge = (1, 2, 0)
    edge_specs = tuple(
        (e, sub_for_edge[e], s_val, ord_n)
        for e in range(3)
        for s_val, ord_n in ((R(1, 3), 2), (R(1, 2), 1), (R(2, 3), 2))
    )
    inodes = tuple(
        (px, py, int(_classify_subtriangles(np.array([[float(px), float(py)]]))[0])) for px, py in _CT3_INTERIOR_COORDS
    )
    return _solve_c2_macro_local_coeffs(
        degree=7,
        subtris=subtris,
        vertex_sub_ids=(0, 1, 2),
        vertex_order=3,
        edge_specs=edge_specs,
        interior_nodes=inodes,
        extra_c3_pairs=((_REF_VERTS_QQ[0], (0, 2)), (_REF_VERTS_QQ[1], (1, 0)), (_REF_VERTS_QQ[2], (2, 1))),
    )


def _classify_ps12_subtriangles(ref_pts: FloatArray) -> IntArray:
    """Vectorized classification of reference points into Powell-Sabin 12 subtriangles (0..11)."""
    x = ref_pts[:, 0]
    y = ref_pts[:, 1]
    sid = np.empty(len(x), dtype=np.int64)
    tol = 1e-12

    m_v0 = (x + y) <= (0.5 + tol)
    m_v1 = (~m_v0) & (x >= 0.5 - tol)
    m_v2 = (~m_v0) & (~m_v1) & (y >= 0.5 - tol)
    m_mid = ~(m_v0 | m_v1 | m_v2)

    sid[m_v0] = np.where(x[m_v0] >= y[m_v0], 0, 5)
    sid[m_v1] = np.where(x[m_v1] + 2.0 * y[m_v1] <= 1.0 + tol, 1, 2)
    sid[m_v2] = np.where(2.0 * x[m_v2] + y[m_v2] >= 1.0 - tol, 3, 4)

    if np.any(m_mid):
        xm, ym = x[m_mid], y[m_mid]
        d0 = xm - ym
        d1 = xm + 2.0 * ym - 1.0
        d2 = 2.0 * xm + ym - 1.0
        sub_m = np.empty(len(xm), dtype=np.int64)
        p0 = d0 >= 0.0
        sub_m[p0 & (d1 <= 0.0) & (d2 <= 0.0)] = 6
        sub_m[p0 & (d1 <= 0.0) & (d2 > 0.0)] = 7
        sub_m[p0 & (d1 > 0.0)] = 8
        sub_m[(~p0) & (d1 >= 0.0) & (d2 >= 0.0)] = 9
        sub_m[(~p0) & (d1 >= 0.0) & (d2 < 0.0)] = 10
        sub_m[(~p0) & (d1 < 0.0)] = 11
        sid[m_mid] = sub_m
    return sid


@lru_cache(maxsize=1)
def _c2_ps12_data() -> tuple[list[tuple[int, int]], FloatArray, FloatArray, FloatArray]:
    subtris_f, _ = ps12_ref_subtriangles()
    v0, v1, v2 = _REF_VERTS_QQ
    m0, m1, m2 = (R(1, 2), R(1, 2)), (R(0), R(1, 2)), (R(1, 2), R(0))
    q0, q1, q2 = (R(1, 4), R(1, 4)), (R(1, 2), R(1, 4)), (R(1, 4), R(1, 2))
    bb = (R(1, 3), R(1, 3))
    subtris_qq = (
        (v0, m2, q0),
        (v1, q1, m2),
        (v1, m0, q1),
        (v2, q2, m0),
        (v2, m1, q2),
        (v0, q0, m1),
        (q0, m2, bb),
        (m2, q1, bb),
        (q1, m0, bb),
        (m0, q2, bb),
        (q2, m1, bb),
        (m1, q0, bb),
    )
    assert len(subtris_qq) == len(subtris_f) == 12

    s_specs = ((R(1, 4), 2), (R(1, 4), 1), (R(1, 2), 0), (R(1, 2), 2), (R(3, 4), 1), (R(3, 4), 2))
    edge_sub_slots = ((2, 2, 2, 2, 3, 3), (5, 5, 5, 5, 4, 4), (0, 0, 0, 0, 1, 1))
    edge_specs = tuple(
        (e, sid, s_val, ord_n) for e in range(3) for (s_val, ord_n), sid in zip(s_specs, edge_sub_slots[e])
    )
    return _solve_c2_macro_local_coeffs(
        degree=5,
        subtris=subtris_qq,
        vertex_sub_ids=(0, 1, 3),
        vertex_order=3,
        edge_specs=edge_specs,
        interior_nodes=_PS12_INTERIOR_NODES,
        extra_c3_pairs=((v0, (0, 5)), (v1, (1, 2)), (v2, (3, 4))),
    )


class ZenisekP9(SympyPolynomialElement):
    """C2-conforming Zenisek P9 triangle (55 DOFs)."""

    name = "Zenisek"
    reference_cell = REFERENCE_TRIANGLE
    degree = 9
    default_quad_order = 18
    max_supported_deriv = 3
    continuity_order = 2
    supported_curved_degrees = ()
    dof_layout = DofLayout(
        vertex_dofs=_C4_VERTEX_DOFS,
        edge_dofs=_CT3_EDGE_DOFS,
        cell_dofs=("u_center",),
        edge_dof_s=_CT3_EDGE_S,
        cell_dof_ref_coords=((1.0 / 3.0, 1.0 / 3.0),),
    )

    def _build_monomial_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        return _zenisek_data()

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_zenisek_M(mesh, cell_indices)


class _BaseC2Macro(FiniteElement):
    """Shared subtriangle evaluator for C2 macro-triangular splines using exact local coordinates."""

    reference_cell = REFERENCE_TRIANGLE
    is_macro = True
    max_supported_deriv = 3
    continuity_order = 2
    supported_curved_degrees = ()
    _n_sub: int

    def _ensure_local_data(self) -> tuple[list[tuple[int, int]], FloatArray, FloatArray, FloatArray]:
        raise NotImplementedError

    def _classify_subcells(self, ref_pts: FloatArray) -> IntArray:
        raise NotImplementedError

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        exps, C_loc, v0_sub, J_inv_sub = self._ensure_local_data()
        if subcell_ids is None:
            subcell_ids = self._classify_subcells(pts)

        n_q = pts.shape[0]
        n_ref = self.n_dofs
        values = np.zeros((n_q, n_ref), dtype=np.float64)
        grads = np.zeros((n_q, n_ref, 2), dtype=np.float64) if max_deriv >= 1 else None
        hess = np.zeros((n_q, n_ref, 2, 2), dtype=np.float64) if max_deriv >= 2 else None
        d3 = np.zeros((n_q, n_ref, 2, 2, 2), dtype=np.float64) if max_deriv >= 3 else None

        for sid in range(self._n_sub):
            mask = subcell_ids == sid
            if not np.any(mask):
                continue
            J_inv = J_inv_sub[sid]
            uv_pts = (pts[mask] - v0_sub[sid][None, :]) @ J_inv.T
            tab_s = _eval_monomial_basis_2d(uv_pts, exps, C_loc[:, sid, :], max_deriv)
            values[mask] = tab_s.values
            if grads is not None and tab_s.grads is not None:
                grads[mask] = np.einsum("pa,qip->qia", J_inv, tab_s.grads)
            if hess is not None and tab_s.hess is not None:
                hess[mask] = np.einsum("pa,rb,qipr->qiab", J_inv, J_inv, tab_s.hess)
            if d3 is not None and tab_s.d3 is not None:
                d3[mask] = np.einsum("pa,rb,sd,qiprs->qiabd", J_inv, J_inv, J_inv, tab_s.d3)

        return Tabulation(values=values, grads=grads, hess=hess, d3=d3)


class C2HCTMacroSeptic(_BaseC2Macro):
    """C2-conforming Laghchim-Lahlou & Sablonniere 3-split Clough-Tocher septic macro element (49 DOFs)."""

    name = "C2HCT"
    degree = 7
    default_quad_order = 14
    macro_mode = "tri_bary"
    _n_sub = 3
    dof_layout = DofLayout(
        vertex_dofs=_C3_VERTEX_DOFS,
        edge_dofs=_CT3_EDGE_DOFS,
        cell_dofs=("u_center",) + tuple(f"u_int{i}" for i in range(1, 10)),
        edge_dof_s=_CT3_EDGE_S,
        cell_dof_ref_coords=tuple((float(px), float(py)) for px, py in _CT3_INTERIOR_COORDS),
    )

    def _ensure_local_data(self) -> tuple[list[tuple[int, int]], FloatArray, FloatArray, FloatArray]:
        return _c2_hct_data()

    def _classify_subcells(self, ref_pts: FloatArray) -> IntArray:
        return _classify_subtriangles(ref_pts)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_c2hct_M(mesh, cell_indices)


class C2PS12Quintic(_BaseC2Macro):
    """C2-conforming Powell-Sabin 12-split quintic macro element (58 DOFs)."""

    name = "C2PS12"
    degree = 5
    default_quad_order = 10
    macro_mode = "tri_ps12"
    _n_sub = 12
    dof_layout = DofLayout(
        vertex_dofs=_C3_VERTEX_DOFS,
        edge_dofs=_PS12_EDGE_DOFS,
        cell_dofs=("u_center",) + tuple(f"u_int{i}" for i in range(1, 10)),
        edge_dof_s=_PS12_EDGE_S,
        edge_dof_flip_perm=_PS12_EDGE_FLIP_PERM,
        cell_dof_ref_coords=tuple((float(px), float(py)) for px, py, _ in _PS12_INTERIOR_NODES),
    )

    def _ensure_local_data(self) -> tuple[list[tuple[int, int]], FloatArray, FloatArray, FloatArray]:
        return _c2_ps12_data()

    def _classify_subcells(self, ref_pts: FloatArray) -> IntArray:
        return _classify_ps12_subtriangles(ref_pts)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_c2ps12_M(mesh, cell_indices)
