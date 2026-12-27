"""C1-conforming quadrilateral finite elements on arbitrary convex and curved quadrilaterals.

Implements C1-conforming quadrilateral elements from the literature plus curved companions:
- BrennerSungQ5 ("BSQ5" / "BrennerSung", 32 DOFs): Kapl, Sangalli & Takacs (2020), p=5.
- BrennerSungQ4 ("BSQ4", 37 DOFs): Kapl, Sangalli & Takacs (2020), p=4 (2x2 B-spline macro).
- BrennerSungQ3 ("BSQ3", 44 DOFs): Kapl, Sangalli & Takacs (2020), p=3 (3x3 B-spline macro).
- CurvedBSQ5 / CurvedBSQ4 / CurvedBSQ3: C1-compatible curved Brenner-Sung companions for BernadouCurvedMap.
- WuXingLiuCQ24 ("CQ24", 24 DOFs) & CurvedCQ24: Wu, Xing & Liu (2020), single-patch Hermite-blending quad.
- WuXingLiuCQ28 ("CQ28", 28 DOFs) & CurvedCQ28: Wu, Xing & Liu (2020), single-patch Hermite-blending quad.
- FVSQuad ("FVS", 16 DOFs): Fraeijs de Veubeke (1968) / Sander / Liu & Hong (2003), 4-subtriangle cubic macro.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from fem.elements.base import (
    DofLayout,
    FiniteElement,
    PhysicalBasis,
    Tabulation,
    _eval_monomial_basis_2d,
    validate_curved_geometry_map,
)
from fem.reference.cells import REFERENCE_QUAD
from fem.transforms.dof_transform import hessian_theta_fwd, pushforward_scalar
from fem.transforms.geometry import (
    BernadouCurvedMap,
    FVSDiagonalMap,
    GeometryData,
    IsoparametricMap,
    classify_quad_diag_subtriangles,
    quad_diagonal_intersections,
)

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryMap
    from fem.typing import ArrayLike, BoolArray, FloatArray, IntArray

# ---------------------------------------------------------------------------
# Shared Bilinear H_F fallback helper for manual callers with compute_hess=False
# ---------------------------------------------------------------------------


def _ensure_bilinear_hess(geom: GeometryData, mesh: Mesh, cell_indices: IntArray) -> GeometryData:
    """Attach exact bilinear Q1 geometry Hessian H_F if missing when 2nd derivatives are requested."""
    if geom.H_F is not None:
        return geom
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    q_vec = X[:, 0] - X[:, 1] + X[:, 2] - X[:, 3]  # d^2 F / (dxi deta), shape (N_c, 2)
    n_c, n_q = geom.phys_pts.shape[:2]
    H_F = np.zeros((n_c, n_q, 2, 2, 2), dtype=np.float64)
    H_F[:, :, :, 0, 1] = q_vec[:, None, :]
    H_F[:, :, :, 1, 0] = q_vec[:, None, :]
    return GeometryData(
        phys_pts=geom.phys_pts, J=geom.J, J_inv=geom.J_inv, det_J=geom.det_J, abs_det_J=geom.abs_det_J, H_F=H_F
    )


# ---------------------------------------------------------------------------
# 1D Bernstein / B-Spline Evaluators for Brenner-Sung Elements (p = 5, 4, 3)
# ---------------------------------------------------------------------------


def _bspline_sympy_polys(degree: int) -> tuple[Any, Any, Any, int, int, list[list[Any]]]:
    """Build exact SymPy Cox-de Boor polynomials per segment on [0, 1]."""
    import sympy as sp
    from sympy import Rational as R

    t = sp.Symbol("t")
    if degree == 5:
        knots = [R(0)] * 6 + [R(1)] * 6
        n_segs = 1
    elif degree == 4:
        knots = [R(0)] * 5 + [R(1, 2), R(1, 2)] + [R(1)] * 5
        n_segs = 2
    elif degree == 3:
        knots = [R(0)] * 4 + [R(1, 3), R(1, 3), R(2, 3), R(2, 3)] + [R(1)] * 4
        n_segs = 3
    else:
        raise ValueError(f"Unsupported Brenner-Sung degree {degree}; expected 3, 4, or 5.")

    n_basis = len(knots) - degree - 1
    seg_exprs = []
    for seg in range(n_segs):
        a = R(seg, n_segs)
        b = R(seg + 1, n_segs)
        mid = (a + b) / 2
        N_prev = [sp.Integer(1) if (knots[i] <= mid < knots[i + 1]) else sp.Integer(0) for i in range(len(knots) - 1)]
        for deg in range(1, degree + 1):
            N_cur = []
            for i in range(len(knots) - deg - 1):
                expr = sp.Integer(0)
                d1 = knots[i + deg] - knots[i]
                if d1 != 0 and N_prev[i] != 0:
                    expr += ((t - knots[i]) / d1) * N_prev[i]
                d2 = knots[i + deg + 1] - knots[i + 1]
                if d2 != 0 and N_prev[i + 1] != 0:
                    expr += ((knots[i + deg + 1] - t) / d2) * N_prev[i + 1]
                N_cur.append(sp.expand(expr))
            N_prev = N_cur
        seg_exprs.append(N_prev)
    return sp, R, t, n_basis, n_segs, seg_exprs


@lru_cache(maxsize=4)
def _bspline_piecewise_monomials(degree: int) -> tuple[int, int, FloatArray]:
    """Return `(n_basis, n_segs, coeffs)` of shape `(n_segs, n_basis, degree + 1)` via exact SymPy Cox-de Boor.

    coeffs[seg, j, m] is the exact float64 coefficient of t^m for 1D basis function b_j^p(t)
    on segment [seg / n_segs, (seg + 1) / n_segs].
    """
    sp, _, t, n_basis, n_segs, seg_exprs = _bspline_sympy_polys(degree)
    coeffs = np.zeros((n_segs, n_basis, degree + 1), dtype=np.float64)
    for seg in range(n_segs):
        for j in range(n_basis):
            poly = sp.Poly(seg_exprs[seg][j], t)
            for m in range(degree + 1):
                coeffs[seg, j, m] = float(poly.nth(m))
    return n_basis, n_segs, coeffs


@lru_cache(maxsize=4)
def _bspline_local_monomials(degree: int) -> tuple[int, int, FloatArray]:
    """Return `(n_basis, n_segs, local_coeffs)` in segment-local u = n_segs * t - seg in [0, 1]."""
    sp, R, t, n_basis, n_segs, seg_exprs = _bspline_sympy_polys(degree)
    u = sp.Symbol("u")
    coeffs = np.zeros((n_segs, n_basis, degree + 1), dtype=np.float64)
    for seg in range(n_segs):
        t_sub = (R(seg) + u) / n_segs
        for j in range(n_basis):
            poly = sp.Poly(sp.expand(seg_exprs[seg][j].subs(t, t_sub)), u)
            for m in range(degree + 1):
                coeffs[seg, j, m] = float(poly.nth(m))
    return n_basis, n_segs, coeffs


@lru_cache(maxsize=12)
def _shift_scale_matrix(max_deg: int, n_segs: int) -> FloatArray:
    """Return S[seg, m, r] mapping global t^m coeffs to local u^r (t = (seg + u) / n_segs)."""
    n = max_deg + 1
    S = np.zeros((n_segs, n, n), dtype=np.float64)
    inv_k = 1.0 / n_segs
    for seg in range(n_segs):
        a = seg * inv_k
        for m in range(n):
            for r in range(m + 1):
                S[seg, m, r] = math.comb(m, r) * (a ** (m - r)) * (inv_k**r)
    return S


@lru_cache(maxsize=4)
def _seg_local_vandermonde_inv(degree: int) -> tuple[FloatArray, FloatArray]:
    """Return Chebyshev nodes u_q in (0, 1) and V_inv[r, q] recovering local u^r coeffs up to degree-1."""
    m = degree  # degree of wn is degree - 1 -> m = degree coefficients
    k = np.arange(m, dtype=np.float64)
    u = 0.5 * (1.0 - np.cos(np.pi * (2.0 * k + 1.0) / (2.0 * m)))
    V = np.stack([u**r for r in range(m)], axis=1)
    return u, np.linalg.inv(V)


def _eval_1d_bspline(
    x: FloatArray, degree: int, max_deriv: int, seg_ids: IntArray | None = None
) -> tuple[FloatArray, FloatArray | None, FloatArray | None]:
    """Evaluate 1D Brenner-Sung Bernstein/B-spline basis (and 1st/2nd derivatives) at x in [0, 1]."""
    n_basis, n_segs, coeffs = _bspline_piecewise_monomials(degree)
    n_q = len(x)
    if seg_ids is None:
        seg_ids = np.clip(np.floor(x * n_segs).astype(np.int64), 0, n_segs - 1)

    val = np.zeros((n_q, n_basis), dtype=np.float64)
    d1 = np.zeros((n_q, n_basis), dtype=np.float64) if max_deriv >= 1 else None
    d2 = np.zeros((n_q, n_basis), dtype=np.float64) if max_deriv >= 2 else None

    for seg in range(n_segs):
        mask = seg_ids == seg
        if not np.any(mask):
            continue
        xs = x[mask]
        C_seg = coeffs[seg]  # (n_basis, degree + 1)
        pows = [np.ones_like(xs)]
        for _ in range(degree):
            pows.append(pows[-1] * xs)
        V0 = np.stack(pows, axis=1)  # (n_s, degree + 1)
        val[mask] = V0 @ C_seg.T
        if d1 is not None:
            V1 = np.stack([m * pows[m - 1] if m >= 1 else np.zeros_like(xs) for m in range(degree + 1)], axis=1)
            d1[mask] = V1 @ C_seg.T
        if d2 is not None:
            V2 = np.stack(
                [m * (m - 1) * pows[m - 2] if m >= 2 else np.zeros_like(xs) for m in range(degree + 1)], axis=1
            )
            d2[mask] = V2 @ C_seg.T

    return val, d1, d2


@lru_cache(maxsize=8)
def _monomial_to_bernstein_matrix(deg: int) -> FloatArray:
    """Return exact (deg+1, deg+1) upper-triangular matrix mapping u^r coeffs to Bernstein B_m^deg(u)."""
    T = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    for r in range(deg + 1):
        denom = math.comb(deg, r)
        for m in range(r, deg + 1):
            T[r, m] = math.comb(m, r) / denom
    return T


@lru_cache(maxsize=4)
def _bspline_local_bernstein(degree: int, ref_deg: int) -> FloatArray:
    """Return exact segment-local Bernstein coeffs of 1D B-splines elevated to degree `ref_deg`."""
    sp, R, t, n_basis, n_segs, seg_exprs = _bspline_sympy_polys(degree)
    u = sp.Symbol("u")
    T_sym = [
        [R(math.comb(m, r), math.comb(ref_deg, r)) if m >= r else R(0) for m in range(ref_deg + 1)]
        for r in range(degree + 1)
    ]
    coeffs_b = np.zeros((n_segs, n_basis, ref_deg + 1), dtype=np.float64)
    for seg in range(n_segs):
        t_sub = (R(seg) + u) / n_segs
        for j in range(n_basis):
            poly = sp.Poly(sp.expand(seg_exprs[seg][j].subs(t, t_sub)), u)
            row_r = [R(poly.nth(r)) for r in range(degree + 1)]
            for m in range(ref_deg + 1):
                coeffs_b[seg, j, m] = float(sum(row_r[r] * T_sym[r][m] for r in range(degree + 1)))
    return coeffs_b


def _eval_1d_bernstein(
    x: FloatArray, degree: int, max_deriv: int
) -> tuple[FloatArray, FloatArray | None, FloatArray | None]:
    """Evaluate 1D Bernstein basis B_m^degree(x) via de Casteljau (exact 0/1 endpoint vanishing)."""
    n_q = len(x)
    omx = 1.0 - x
    B = np.ones((n_q, 1), dtype=np.float64)
    B_m1 = None
    B_m2 = None
    for k in range(1, degree + 1):
        if k == degree - 1:
            B_m2 = B
        if k == degree:
            B_m1 = B
        B_next = np.zeros((n_q, k + 1), dtype=np.float64)
        B_next[:, :-1] += omx[:, None] * B
        B_next[:, 1:] += x[:, None] * B
        B = B_next

    d1 = None
    if max_deriv >= 1:
        assert B_m1 is not None
        d1 = np.zeros((n_q, degree + 1), dtype=np.float64)
        d1[:, 1:] += degree * B_m1
        d1[:, :-1] -= degree * B_m1

    d2 = None
    if max_deriv >= 2:
        assert B_m2 is not None
        c = float(degree * (degree - 1))
        d2 = np.zeros((n_q, degree + 1), dtype=np.float64)
        d2[:, 2:] += c * B_m2
        d2[:, 1:-1] -= 2.0 * c * B_m2
        d2[:, :-2] += c * B_m2

    return B, d1, d2


def _tensor_product_from_1d(
    b1: FloatArray,
    b1_d: FloatArray | None,
    b1_dd: FloatArray | None,
    b2: FloatArray,
    b2_d: FloatArray | None,
    b2_dd: FloatArray | None,
    max_deriv: int,
) -> Tabulation:
    """Assemble 2D tensor-product Tabulation from evaluated 1D basis & derivative arrays."""
    n_q, n1 = b1.shape
    n_ref = n1 * b2.shape[1]
    vals = (b1[:, :, None] * b2[:, None, :]).reshape(n_q, n_ref)

    grads = None
    if max_deriv >= 1:
        assert b1_d is not None and b2_d is not None
        gx = (b1_d[:, :, None] * b2[:, None, :]).reshape(n_q, n_ref)
        gy = (b1[:, :, None] * b2_d[:, None, :]).reshape(n_q, n_ref)
        grads = np.stack([gx, gy], axis=-1)

    hess = None
    if max_deriv >= 2:
        assert b1_d is not None and b2_d is not None and b1_dd is not None and b2_dd is not None
        hxx = (b1_dd[:, :, None] * b2[:, None, :]).reshape(n_q, n_ref)
        hxy = (b1_d[:, :, None] * b2_d[:, None, :]).reshape(n_q, n_ref)
        hyy = (b1[:, :, None] * b2_dd[:, None, :]).reshape(n_q, n_ref)
        hess = np.empty((n_q, n_ref, 2, 2), dtype=np.float64)
        hess[:, :, 0, 0] = hxx
        hess[:, :, 0, 1] = hxy
        hess[:, :, 1, 0] = hxy
        hess[:, :, 1, 1] = hyy

    return Tabulation(values=vals, grads=grads, hess=hess)


def _tabulate_tensor_bspline(
    ref_pts: ArrayLike, degree: int, max_deriv: int, subcell_ids: IntArray | None = None
) -> Tabulation:
    """Tabulate tensor-product 2D Brenner-Sung basis b_{j1}(xi1) * b_{j2}(xi2), flat idx = j1 * n + j2."""
    pts = np.asarray(ref_pts, dtype=np.float64)
    _, n_segs, _ = _bspline_piecewise_monomials(degree)
    if subcell_ids is not None and n_segs > 1:
        sub_arr = np.asarray(subcell_ids, dtype=np.int64)
        seg1 = sub_arr // n_segs
        seg2 = sub_arr % n_segs
    else:
        seg1 = None
        seg2 = None

    b1, b1_d, b1_dd = _eval_1d_bspline(pts[:, 0], degree, max_deriv, seg_ids=seg1)
    b2, b2_d, b2_dd = _eval_1d_bspline(pts[:, 1], degree, max_deriv, seg_ids=seg2)
    return _tensor_product_from_1d(b1, b1_d, b1_dd, b2, b2_d, b2_dd, max_deriv)


# ---------------------------------------------------------------------------
# Brenner-Sung Coefficient Matrices (Kapl, Sangalli & Takacs 2020, Sec. 4 & 5)
# ---------------------------------------------------------------------------


_BS_INTERIOR_COORDS_1D: dict[int, tuple[float, ...]] = {
    5: (2.0 / 5.0, 3.0 / 5.0),
    4: (1.0 / 4.0, 2.0 / 4.0, 3.0 / 4.0),
    3: (2.0 / 9.0, 4.0 / 9.0, 5.0 / 9.0, 7.0 / 9.0),
}


def _bs_interior_ref_coords(degree: int) -> tuple[tuple[float, float], ...]:
    pts1d = _BS_INTERIOR_COORDS_1D[degree]
    return tuple((float(x1), float(x2)) for x2 in pts1d for x1 in pts1d)


@lru_cache(maxsize=4)
def _bs_interior_nodalization(degree: int) -> tuple[FloatArray, IntArray, FloatArray]:
    """Precompute `(B_eval_all, bub_flat_indices, A_bub_inv_T)` for nodal face evaluation DOFs."""
    n = 11 - degree
    pts = np.asarray(_bs_interior_ref_coords(degree), dtype=np.float64)
    tab = _tabulate_tensor_bspline(pts, degree, max_deriv=0)
    B_all = tab.values  # (m_int, n*n)
    bub_indices = np.array([j1 * n + j2 for j2 in range(2, n - 2) for j1 in range(2, n - 2)], dtype=np.int64)
    A_bub = B_all[:, bub_indices]  # (m_int, m_int)
    # Row alpha of W_bub gives coefficients of interior nodal basis psi_alpha in terms of interior bubbles
    W_bub = np.linalg.inv(A_bub).T  # (m_int, m_int): A_bub @ W_bub.T = I
    return B_all, bub_indices, W_bub


def _rot_bs(C: FloatArray, v: int) -> FloatArray:
    """Apply Kapl-Sangalli-Takacs local rotation operator R_{v+1} on array of shape (N_c, n, n)."""
    if v == 0:
        return C
    return np.rot90(C, k=v, axes=(1, 2))


def _brenner_sung_M(mesh: Mesh, cell_indices: IntArray, degree: int) -> FloatArray:
    """Build vectorized Brenner-Sung basis coefficient matrix M_K of shape (N_c, 28 + (7-p)^2, (11-p)^2)."""
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    n_c = X.shape[0]
    n = 11 - degree  # 6 (p=5), 7 (p=4), 8 (p=3)
    n_ref = n * n
    m_int = (7 - degree) ** 2

    # Edge vectors t^{(v)} = v_{v+1} - v_v (0-indexed v = 0,1,2,3)
    t = np.stack([X[:, (v + 1) % 4] - X[:, v] for v in range(4)], axis=1)  # (N_c, 4, 2)
    t_len = np.linalg.norm(t, axis=-1)  # (N_c, 4)
    t_sq = t_len * t_len  # (N_c, 4)
    # Inward cell unit normals n^{(v)} = (-t_y, t_x) / ||t||
    n_in = np.stack([-t[:, :, 1], t[:, :, 0]], axis=-1) / t_len[:, :, None]  # (N_c, 4, 2)
    # a^{(v)} = det(t^{(v-1)}, t^{(v)})
    a_det = np.stack(
        [t[:, (v - 1) % 4, 0] * t[:, v, 1] - t[:, (v - 1) % 4, 1] * t[:, v, 0] for v in range(4)], axis=1
    )  # (N_c, 4)
    # q^{(v)} = v_v - v_{v+1} + v_{v+2} - v_{v+3}
    q_vec = np.stack(
        [X[:, v] - X[:, (v + 1) % 4] + X[:, (v + 2) % 4] - X[:, (v + 3) % 4] for v in range(4)], axis=1
    )  # (N_c, 4, 2)
    b0 = np.stack([np.sum(t[:, (v - 1) % 4] * t[:, v], axis=-1) / t_sq[:, v] for v in range(4)], axis=1)  # (N_c, 4)
    b1 = np.stack([np.sum(t[:, (v + 1) % 4] * t[:, v], axis=-1) / t_sq[:, v] for v in range(4)], axis=1)  # (N_c, 4)

    # Second-order symmetric tensors T, Q, N of shape (N_c, 4, 2, 2)
    T_ten = t[:, :, :, None] * t[:, :, None, :]
    t_prev_all = np.roll(t, 1, axis=1)
    Q_ten = t_prev_all[:, :, :, None] * t[:, :, None, :] + t_prev_all[:, :, None, :] * t[:, :, :, None]
    N_ten = n_in[:, :, :, None] * t[:, :, None, :] + n_in[:, :, None, :] * t[:, :, :, None]

    # 1. Edge basis functions D[beta_v^{1, in}] (inward normal convention)
    D_edge_in = np.zeros((4, n_c, n, n), dtype=np.float64)
    for v in range(4):
        C = np.zeros((n_c, n, n), dtype=np.float64)
        av = a_det[:, v]
        av1 = a_det[:, (v + 1) % 4]
        Lv = t_len[:, v]
        if degree == 5:
            scale = 8.0 / (25.0 * Lv)
            C[:, 2, 1] = scale * av
            C[:, 3, 1] = scale * av1
        elif degree == 4:
            scale = 1.0 / (32.0 * Lv)
            C[:, 2, 1] = scale * (2.0 * av)
            C[:, 3, 1] = scale * (3.0 * av + 3.0 * av1)
            C[:, 4, 1] = scale * (2.0 * av1)
        else:  # degree == 3
            scale = 2.0 / (81.0 * Lv)
            C[:, 2, 1] = scale * av
            C[:, 3, 1] = scale * (3.0 * av + 2.0 * av1)
            C[:, 4, 1] = scale * (2.0 * av + 3.0 * av1)
            C[:, 5, 1] = scale * av1
        D_edge_in[v] = _rot_bs(C, v)

    # Constant matrix X (independent of cell & vertex)
    X_mat = np.zeros((n, n), dtype=np.float64)
    if degree == 5:
        X_mat[0, 0] = 1.0
        X_mat[1, 0] = 0.5
        X_mat[0, 1] = 0.5
    else:  # p=4 and p=3 share the same corner X entries
        X_mat[0, 0] = 1.0
        X_mat[1, 0] = 2.0 / 3.0
        X_mat[2, 0] = 1.0 / 3.0
        X_mat[0, 1] = 2.0 / 3.0
        X_mat[1, 1] = 1.0 / 3.0
        X_mat[2, 1] = 1.0 / 3.0
        X_mat[0, 2] = 1.0 / 3.0
        X_mat[1, 2] = 1.0 / 3.0

    # Assemble the 28 boundary (vertex + edge) functions in Bernstein/B-spline basis
    M_bnd = np.zeros((n_c, 28, n_ref), dtype=np.float64)

    for v in range(4):
        vm1 = (v - 1) % 4
        vp1 = (v + 1) % 4
        vm2 = (v - 2) % 4
        b0_p = b0[:, vm1]
        b1_p = b1[:, vm1]
        b0_c = b0[:, v]
        b1_c = b1[:, v]

        M_L = np.zeros((n_c, n, n), dtype=np.float64)
        M_B = np.zeros((n_c, n, n), dtype=np.float64)

        if degree == 5:
            M_L[:, 0, 1] = 0.5
            M_L[:, 1, 1] = 0.5
            M_L[:, 0, 2] = 1.0
            M_L[:, 1, 2] = 1.0 + 0.6 * b1_p
            M_L[:, 1, 3] = -0.6 * b0_p

            M_B[:, 1, 0] = 0.5
            M_B[:, 2, 0] = 1.0
            M_B[:, 1, 1] = 0.5
            M_B[:, 2, 1] = 1.0 + 0.6 * b0_c
            M_B[:, 3, 1] = -0.6 * b1_c
        elif degree == 4:
            M_L[:, 0, 1] = 1.0 / 3.0
            M_L[:, 1, 1] = 1.0 / 3.0
            M_L[:, 0, 2] = 2.0 / 3.0
            M_L[:, 1, 2] = 2.0 / 3.0 + (1.0 / 8.0) * b1_p
            M_L[:, 0, 3] = 0.5
            M_L[:, 1, 3] = 0.5 + (3.0 / 16.0) * (b1_p - b0_p)
            M_L[:, 1, 4] = -(1.0 / 8.0) * b0_p

            M_B[:, 1, 0] = 1.0 / 3.0
            M_B[:, 2, 0] = 2.0 / 3.0
            M_B[:, 3, 0] = 0.5
            M_B[:, 1, 1] = 1.0 / 3.0
            M_B[:, 2, 1] = 2.0 / 3.0 + (1.0 / 8.0) * b0_c
            M_B[:, 3, 1] = 0.5 + (3.0 / 16.0) * (b0_c - b1_c)
            M_B[:, 4, 1] = -(1.0 / 8.0) * b1_c
        else:  # degree == 3
            M_L[:, 0, 1] = 1.0 / 3.0
            M_L[:, 1, 1] = 1.0 / 3.0
            M_L[:, 0, 2] = 2.0 / 3.0
            M_L[:, 1, 2] = 2.0 / 3.0 + (1.0 / 18.0) * b1_p
            M_L[:, 0, 3] = 2.0 / 3.0
            M_L[:, 1, 3] = 2.0 / 3.0 + (1.0 / 6.0) * b1_p - (1.0 / 9.0) * b0_p
            M_L[:, 0, 4] = 1.0 / 3.0
            M_L[:, 1, 4] = 1.0 / 3.0 + (1.0 / 9.0) * b1_p - (1.0 / 6.0) * b0_p
            M_L[:, 1, 5] = -(1.0 / 18.0) * b0_p

            M_B[:, 1, 0] = 1.0 / 3.0
            M_B[:, 2, 0] = 2.0 / 3.0
            M_B[:, 3, 0] = 2.0 / 3.0
            M_B[:, 4, 0] = 1.0 / 3.0
            M_B[:, 1, 1] = 1.0 / 3.0
            M_B[:, 2, 1] = 2.0 / 3.0 + (1.0 / 18.0) * b0_c
            M_B[:, 3, 1] = 2.0 / 3.0 + (1.0 / 6.0) * b0_c - (1.0 / 9.0) * b1_c
            M_B[:, 4, 1] = 1.0 / 3.0 + (1.0 / 9.0) * b0_c - (1.0 / 6.0) * b1_c
            M_B[:, 5, 1] = -(1.0 / 18.0) * b1_c

        # DOF 0: u(v)
        D0 = _rot_bs(M_L + M_B + X_mat[None, :, :], v)
        M_bnd[:, 6 * v, :] = D0.reshape(n_c, n_ref)

        # DOFs 1, 2: ux(v), uy(v)
        for i in range(2):
            Y = np.zeros((n_c, n, n), dtype=np.float64)
            qv_i = q_vec[:, v, i]
            tp1_i = t[:, vp1, i]
            tm2_i = t[:, vm2, i]
            if degree == 5:
                Y[:, 1, 1] = 0.1 * qv_i
                Y[:, 2, 1] = 0.2 * tp1_i
                Y[:, 1, 2] = -0.2 * tm2_i
                c_grad, c_edge = 2.0 / 5.0, 5.0 / 16.0
            elif degree == 4:
                Y[:, 1, 1] = (1.0 / 24.0) * qv_i
                Y[:, 2, 1] = 0.25 * tp1_i - (1.0 / 6.0) * qv_i
                Y[:, 3, 1] = (1.0 / 24.0) * tp1_i
                Y[:, 1, 2] = -0.25 * tm2_i - (1.0 / 6.0) * qv_i
                Y[:, 1, 3] = -(1.0 / 24.0) * tm2_i
                c_grad, c_edge = 3.0 / 8.0, 1.0 / 4.0
            else:  # degree == 3
                Y[:, 1, 1] = (1.0 / 27.0) * qv_i
                Y[:, 2, 1] = (5.0 / 18.0) * tp1_i - (11.0 / 54.0) * qv_i
                Y[:, 3, 1] = (1.0 / 18.0) * tp1_i - (1.0 / 54.0) * qv_i
                Y[:, 1, 2] = -(5.0 / 18.0) * tm2_i - (11.0 / 54.0) * qv_i
                Y[:, 1, 3] = -(1.0 / 18.0) * tm2_i - (1.0 / 54.0) * qv_i
                c_grad, c_edge = 1.0 / 3.0, 1.0 / 8.0

            inner = -t[:, vm1, i][:, None, None] * M_L + t[:, v, i][:, None, None] * M_B + Y
            Di = (
                c_grad * _rot_bs(inner, v)
                - c_edge * n_in[:, v, i][:, None, None] * D_edge_in[v]
                - c_edge * n_in[:, vm1, i][:, None, None] * D_edge_in[vm1]
            )
            M_bnd[:, 6 * v + 1 + i, :] = Di.reshape(n_c, n_ref)

        # DOFs 3, 4, 5: uxx(v), uxy(v), uyy(v)
        for slot, (i, j, lam) in enumerate(((0, 0, 1.0), (0, 1, 2.0), (1, 1, 1.0))):
            T_prev = T_ten[:, vm1, i, j]
            T_cur = T_ten[:, v, i, j]
            Q_cur = Q_ten[:, v, i, j]
            Q_prev = Q_ten[:, vm1, i, j]
            Q_next = Q_ten[:, vp1, i, j]
            N_cur = N_ten[:, v, i, j]
            N_prev = N_ten[:, vm1, i, j]

            Z = np.zeros((n_c, n, n), dtype=np.float64)
            if degree == 5:
                Z[:, 1, 0] = -0.5 * T_cur
                Z[:, 0, 1] = -0.5 * T_prev
                Z[:, 1, 1] = -0.4 * Q_cur - 0.5 * T_prev - 0.5 * T_cur
                Z[:, 2, 1] = 0.2 * Q_next
                Z[:, 1, 2] = 0.2 * Q_prev
                c_h, c_he = lam / 20.0, lam / 32.0
            elif degree == 4:
                Z[:, 1, 0] = -(1.0 / 3.0) * T_cur
                Z[:, 2, 0] = -(1.0 / 6.0) * T_cur
                Z[:, 0, 1] = -(1.0 / 3.0) * T_prev
                Z[:, 1, 1] = -(1.0 / 3.0) * T_prev - (1.0 / 3.0) * T_cur - (3.0 / 16.0) * Q_cur
                Z[:, 2, 1] = -(1.0 / 6.0) * T_cur - (1.0 / 8.0) * Q_cur + (1.0 / 16.0) * Q_next
                Z[:, 3, 1] = (1.0 / 32.0) * Q_next
                Z[:, 0, 2] = -(1.0 / 6.0) * T_prev
                Z[:, 1, 2] = -(1.0 / 6.0) * T_prev - (1.0 / 8.0) * Q_cur + (1.0 / 16.0) * Q_prev
                Z[:, 1, 3] = (1.0 / 32.0) * Q_prev
                c_h, c_he = lam / 24.0, lam / 48.0
            else:  # degree == 3
                Z[:, 1, 0] = -(1.0 / 3.0) * T_cur
                Z[:, 2, 0] = -(1.0 / 6.0) * T_cur
                Z[:, 0, 1] = -(1.0 / 3.0) * T_prev
                Z[:, 1, 1] = -(1.0 / 3.0) * T_cur - (1.0 / 3.0) * T_prev - (1.0 / 6.0) * Q_cur
                Z[:, 2, 1] = -(1.0 / 6.0) * T_cur - (11.0 / 72.0) * Q_cur + (1.0 / 18.0) * Q_next
                Z[:, 3, 1] = -(1.0 / 72.0) * Q_cur + (1.0 / 36.0) * Q_next
                Z[:, 0, 2] = -(1.0 / 6.0) * T_prev
                Z[:, 1, 2] = -(1.0 / 6.0) * T_prev - (11.0 / 72.0) * Q_cur + (1.0 / 18.0) * Q_prev
                Z[:, 1, 3] = -(1.0 / 72.0) * Q_cur + (1.0 / 36.0) * Q_prev
                c_h, c_he = lam / 27.0, lam / 96.0

            inner_h = T_prev[:, None, None] * M_L + T_cur[:, None, None] * M_B + Z
            Dh = (
                c_h * _rot_bs(inner_h, v)
                - c_he * N_cur[:, None, None] * D_edge_in[v]
                + c_he * N_prev[:, None, None] * D_edge_in[vm1]
            )
            M_bnd[:, 6 * v + 3 + slot, :] = Dh.reshape(n_c, n_ref)

    # Global edge normal alignment: sigma = sign(n_global . n_in) in {+1, -1}
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)
    n_glob = mesh.edge_normals[c2e]  # (N_c, 4, 2)
    sigma = np.where(np.sum(n_glob * n_in, axis=-1) >= 0.0, 1.0, -1.0)  # (N_c, 4)
    for e in range(4):
        M_bnd[:, 24 + e, :] = (sigma[:, e, None, None] * D_edge_in[e]).reshape(n_c, n_ref)

    # Convert interior bubble block to exact nodal evaluation DOFs at F_Q(eta_1, eta_2)
    B_all, bub_indices, W_bub = _bs_interior_nodalization(degree)
    M_full = np.zeros((n_c, 28 + m_int, n_ref), dtype=np.float64)
    # Interior nodal basis psi_alpha = sum_gamma W_bub[alpha, gamma] * b_gamma
    M_full[:, 28:, bub_indices] = W_bub[None, :, :]
    # Subtract interior face evaluations from the 28 vertex/edge functions
    # eval_bnd[c, r, alpha] = sum_j M_bnd[c, r, j] * B_all[alpha, j]
    eval_bnd = np.einsum("crj,aj->cra", M_bnd, B_all)  # (N_c, 28, m_int)
    bub_corr = np.einsum("cra,ag->crg", eval_bnd, W_bub)  # (N_c, 28, m_int)
    M_full[:, :28, :] = M_bnd
    M_full[:, :28, bub_indices] -= bub_corr
    return M_full


class _BaseBrennerSungQuad(FiniteElement):
    """Base class for Kapl-Sangalli-Takacs (2020) Brenner-Sung C1 quadrilateral elements."""

    reference_cell = REFERENCE_QUAD
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()
    bs_degree: int

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        return _tabulate_tensor_bspline(ref_pts, self.bs_degree, max_deriv, subcell_ids=subcell_ids)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _brenner_sung_M(mesh, cell_indices, self.bs_degree)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        M = self.transform_matrix(mesh, cell_indices)
        g_use = _ensure_bilinear_hess(geom, mesh, cell_indices) if tab.hess is not None else geom
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, g_use, M=M, is_affine=False)
        return PhysicalBasis(values=val, grads=grad, hess=hess)


class BrennerSungQ5(_BaseBrennerSungQuad):
    """Kapl-Sangalli-Takacs (2020) biquintic Brenner-Sung C1 quadrilateral (32 DOFs, P5-complete)."""

    name = "BSQ5"
    bs_degree = 5
    degree = 5
    default_quad_order = 12
    is_macro = False
    macro_mode = None
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("dn",),
        cell_dofs=tuple(f"u_{i}" for i in range(4)),
        cell_dof_ref_coords=_bs_interior_ref_coords(5),
    )


class BrennerSungQ4(_BaseBrennerSungQuad):
    """Kapl-Sangalli-Takacs (2020) 2x2 B-spline biquartic C1 macro-quadrilateral (37 DOFs, P4-complete)."""

    name = "BSQ4"
    bs_degree = 4
    degree = 4
    default_quad_order = 10
    is_macro = True
    macro_mode = "quad_grid_2"
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("dn",),
        cell_dofs=tuple(f"u_{i}" for i in range(9)),
        cell_dof_ref_coords=_bs_interior_ref_coords(4),
    )


class BrennerSungQ3(_BaseBrennerSungQuad):
    """Kapl-Sangalli-Takacs (2020) 3x3 B-spline bicubic C1 macro-quadrilateral (44 DOFs, P3-complete)."""

    name = "BSQ3"
    bs_degree = 3
    degree = 3
    default_quad_order = 8
    is_macro = True
    macro_mode = "quad_grid_3"
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("dn",),
        cell_dofs=tuple(f"u_{i}" for i in range(16)),
        cell_dof_ref_coords=_bs_interior_ref_coords(3),
    )


# ---------------------------------------------------------------------------
# Wu-Xing-Liu (2020) Single-Patch Hermite-Blending Quads: CQ24 & CQ28
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _tensor_monomial_basis(ref_deg: int) -> tuple[list[tuple[int, int]], FloatArray]:
    """Return cached tensor-product monomial exponents [(p, q)] and identity coefficient matrix."""
    n1d = ref_deg + 1
    exps = [(p, q) for p in range(n1d) for q in range(n1d)]
    return exps, np.eye(n1d * n1d, dtype=np.float64)


def _quad_curved_geom_terms(
    mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None, X: FloatArray, n_phys: int
) -> tuple[bool, BoolArray | None, FloatArray, FloatArray | None]:
    """Compute exact degree-5 transverse Jacobian dF/dnu_ref and corner reference DOF map for quad Coons-Gordon."""
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]
    curved_edge_mask = geometry_map.curved_edge_mask if isinstance(geometry_map, BernadouCurvedMap) else None
    has_any_curved = curved_edge_mask is not None and bool(np.any(curved_edge_mask[c2e]))

    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    A_eta = v3 - v0
    B_eta = (v2 - v1) - (v3 - v0)
    A_xi = v1 - v0
    B_xi = (v2 - v3) - (v1 - v0)

    d_nu_poly = np.zeros((4, n_c, 6, 2), dtype=np.float64)
    d_nu_poly[0, :, 0, :] = A_eta
    d_nu_poly[0, :, 1, :] = B_eta
    d_nu_poly[1, :, 0, :] = A_xi
    d_nu_poly[1, :, 1, :] = B_xi
    d_nu_poly[2, :, 0, :] = A_eta
    d_nu_poly[2, :, 1, :] = B_eta
    d_nu_poly[3, :, 0, :] = A_xi
    d_nu_poly[3, :, 1, :] = B_xi

    if not has_any_curved:
        return False, None, d_nu_poly, None

    assert isinstance(geometry_map, BernadouCurvedMap)
    qd = geometry_map._quad_delta[cell_indices]  # (N_c, 4, 2, 6)
    qd_t = np.swapaxes(qd, -1, -2)  # (N_c, 4, 6, 2)
    qd_d0 = qd_t[:, :, 1, :]
    qd_d1 = np.sum(qd_t[:, :, 1:, :] * np.arange(1, 6, dtype=np.float64)[None, None, :, None], axis=2)

    d_nu_poly[0, :, 0, :] += qd_d0[:, 3]
    d_nu_poly[0, :, 1, :] += qd_d0[:, 1] - qd_d0[:, 3]
    d_nu_poly[0] += qd_t[:, 2] - qd_t[:, 0]
    d_nu_poly[1, :, 0, :] += qd_d1[:, 0]
    d_nu_poly[1, :, 1, :] += qd_d1[:, 2] - qd_d1[:, 0]
    d_nu_poly[1] += qd_t[:, 1] - qd_t[:, 3]
    d_nu_poly[2, :, 0, :] += qd_d1[:, 3]
    d_nu_poly[2, :, 1, :] += qd_d1[:, 1] - qd_d1[:, 3]
    d_nu_poly[2] += qd_t[:, 2] - qd_t[:, 0]
    d_nu_poly[3, :, 0, :] += qd_d0[:, 0]
    d_nu_poly[3, :, 1, :] += qd_d0[:, 2] - qd_d0[:, 0]
    d_nu_poly[3] += qd_t[:, 1] - qd_t[:, 3]

    geom_v = geometry_map.evaluate(mesh, mesh.ref_cell.vertices, cell_indices, compute_hess=True)
    V_ref_v = np.zeros((n_c, 4, 6, n_phys), dtype=np.float64)
    for v in range(4):
        J_v = geom_v.J[:, v]
        JT_v = np.swapaxes(J_v, -1, -2)
        Theta_v = hessian_theta_fwd(J_v)
        r = 6 * v
        V_ref_v[:, v, 0, r] = 1.0
        V_ref_v[:, v, 1:3, r + 1 : r + 3] = JT_v
        V_ref_v[:, v, 3:6, r + 3 : r + 6] = Theta_v
        if geom_v.H_F is not None:
            Hv = geom_v.H_F[:, v]
            V_ref_v[:, v, 3, r + 1 : r + 3] = Hv[:, :, 0, 0]
            V_ref_v[:, v, 4, r + 1 : r + 3] = Hv[:, :, 0, 1]
            V_ref_v[:, v, 5, r + 1 : r + 3] = Hv[:, :, 1, 1]

    return True, curved_edge_mask, d_nu_poly, V_ref_v


def _quad_curved_side_hermite(
    mesh: Mesh,
    cell_indices: IntArray,
    geometry_map: GeometryMap,
    V_ref_v: FloatArray,
    c2e: IntArray,
    le: int,
    va: int,
    vb: int,
    tau_ref: tuple[float, float],
    nu_ref: tuple[float, float],
    cv_pos: IntArray,
    with_edge_dofs: bool,
    n_phys: int,
    C_p5: FloatArray,
    C_p5_der: FloatArray,
    C_p4: FloatArray,
    C_p3: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Compute reference quintic boundary value (fs_c) and normal-slope (gs_c) polynomials on curved edge `cv_pos`."""
    tx, ty = float(tau_ref[0]), float(tau_ref[1])
    nx_r, ny_r = float(nu_ref[0]), float(nu_ref[1])
    va_rows = V_ref_v[cv_pos, va]
    vb_rows = V_ref_v[cv_pos, vb]

    f_hat = np.zeros((len(cv_pos), 6, n_phys), dtype=np.float64)
    f_hat[:, 0] = va_rows[:, 0]
    f_hat[:, 1] = tx * va_rows[:, 1] + ty * va_rows[:, 2]
    f_hat[:, 2] = tx * tx * va_rows[:, 3] + 2.0 * tx * ty * va_rows[:, 4] + ty * ty * va_rows[:, 5]
    f_hat[:, 3] = vb_rows[:, 0]
    f_hat[:, 4] = tx * vb_rows[:, 1] + ty * vb_rows[:, 2]
    f_hat[:, 5] = tx * tx * vb_rows[:, 3] + 2.0 * tx * ty * vb_rows[:, 4] + ty * ty * vb_rows[:, 5]
    fs_c = np.einsum("ckp,km->cpm", f_hat, C_p5)

    n_g = 5 if with_edge_dofs else 4
    g_hat = np.zeros((len(cv_pos), n_g, n_phys), dtype=np.float64)
    g_hat[:, 0] = nx_r * va_rows[:, 1] + ny_r * va_rows[:, 2]
    g_hat[:, 1] = nx_r * tx * va_rows[:, 3] + (nx_r * ty + ny_r * tx) * va_rows[:, 4] + ny_r * ty * va_rows[:, 5]
    idx_b = 3 if with_edge_dofs else 2
    g_hat[:, idx_b] = nx_r * vb_rows[:, 1] + ny_r * vb_rows[:, 2]
    g_hat[:, idx_b + 1] = (
        nx_r * tx * vb_rows[:, 3] + (nx_r * ty + ny_r * tx) * vb_rows[:, 4] + ny_r * ty * vb_rows[:, 5]
    )
    if with_edge_dofs:
        mid_ref = 0.5 * (mesh.ref_cell.vertices[va] + mesh.ref_cell.vertices[vb])
        geom_m = geometry_map.evaluate(mesh, mid_ref[None, :], cell_indices[cv_pos], compute_hess=False)
        J_m = geom_m.J[:, 0]
        t_b = np.einsum("cab,b->ca", J_m, np.array([tx, ty], dtype=np.float64))
        t_b_sq = np.sum(t_b * t_b, axis=-1)
        d_b = np.einsum("cab,b->ca", J_m, np.array([nx_r, ny_r], dtype=np.float64))
        if isinstance(geometry_map, BernadouCurvedMap):
            n_b = geometry_map.curved_edge_midpoint_normals(c2e[cv_pos, le])
        else:
            n_b = mesh.edge_normals[c2e[cv_pos, le]]
        alpha_t = np.sum(d_b * t_b, axis=-1) / t_b_sq
        alpha_n = np.sum(d_b * n_b, axis=-1)
        t_mid_p = np.array([1.0, 0.5, 0.25, 0.125, 0.0625], dtype=np.float64)
        df_hat_mid = np.einsum("ckp,km,m->cp", f_hat, C_p5_der, t_mid_p)
        g_hat[:, 2, :] = alpha_t[:, None] * df_hat_mid
        g_hat[:, 2, 24 + le] += alpha_n

    gs_c = np.einsum("ckp,km->cpm", g_hat, C_p4 if with_edge_dofs else C_p3)
    return fs_c, gs_c


def _coons_gordon_corner_matrix(
    f1_lo: FloatArray,
    f1_hi: FloatArray,
    f3_lo: FloatArray,
    f3_hi: FloatArray,
    g1_lo: FloatArray,
    g1_hi: FloatArray,
    g3_lo: FloatArray,
    g3_hi: FloatArray,
    deriv_scale: float = 1.0,
) -> FloatArray:
    """Assemble 4x4 corner Hermite tensor matrix C_corner matching [h1, h2, h3, h4] x [h1, h2, h3, h4]."""
    n_c, n_phys, n1d = f1_lo.shape
    p_der = deriv_scale * np.arange(1, n1d, dtype=np.float64)
    C_corner = np.zeros((n_c, n_phys, 4, 4), dtype=np.float64)

    C_corner[:, :, 0, 0] = f1_lo[:, :, 0]
    C_corner[:, :, 0, 1] = g1_lo[:, :, 0]
    C_corner[:, :, 0, 2] = f3_lo[:, :, 0]
    C_corner[:, :, 0, 3] = g3_lo[:, :, 0]

    C_corner[:, :, 1, 0] = deriv_scale * f1_lo[:, :, 1]
    C_corner[:, :, 1, 1] = deriv_scale * g1_lo[:, :, 1]
    C_corner[:, :, 1, 2] = deriv_scale * f3_lo[:, :, 1]
    C_corner[:, :, 1, 3] = deriv_scale * g3_lo[:, :, 1]

    C_corner[:, :, 2, 0] = np.sum(f1_hi, axis=-1)
    C_corner[:, :, 2, 1] = np.sum(g1_hi, axis=-1)
    C_corner[:, :, 2, 2] = np.sum(f3_hi, axis=-1)
    C_corner[:, :, 2, 3] = np.sum(g3_hi, axis=-1)

    C_corner[:, :, 3, 0] = np.sum(f1_hi[:, :, 1:] * p_der[None, None, :], axis=-1)
    C_corner[:, :, 3, 1] = np.sum(g1_hi[:, :, 1:] * p_der[None, None, :], axis=-1)
    C_corner[:, :, 3, 2] = np.sum(f3_hi[:, :, 1:] * p_der[None, None, :], axis=-1)
    C_corner[:, :, 3, 3] = np.sum(g3_hi[:, :, 1:] * p_der[None, None, :], axis=-1)
    return C_corner


def _coons_gordon_blend_block(
    f1: FloatArray,
    f2: FloatArray,
    f3: FloatArray,
    f4: FloatArray,
    g1: FloatArray,
    g2: FloatArray,
    g3: FloatArray,
    g4: FloatArray,
    H_x: FloatArray,
    H_y: FloatArray,
    C_corner: FloatArray,
) -> FloatArray:
    """Assemble Coons-Gordon bivariate polynomial tensor P_xi + P_eta - P_xi P_eta."""
    return (
        H_x[0][None, None, :, None] * f4[:, :, None, :]
        + H_x[1][None, None, :, None] * g4[:, :, None, :]
        + H_x[2][None, None, :, None] * f2[:, :, None, :]
        + H_x[3][None, None, :, None] * g2[:, :, None, :]
        + f1[:, :, :, None] * H_y[0][None, None, None, :]
        + g1[:, :, :, None] * H_y[1][None, None, None, :]
        + f3[:, :, :, None] * H_y[2][None, None, None, :]
        + g3[:, :, :, None] * H_y[3][None, None, None, :]
        - np.einsum("cpab,am,bn->cpmn", C_corner, H_x, H_y)
    )


@lru_cache(maxsize=1)
def _cq_1d_polynomial_tables() -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return exact 1D monomial coeff tables padded to degree 5: (H_blend, C_p5, C_p5_der, C_p3, C_p4)."""
    # Cubic Hermite blending functions on [0, 1] in monomial basis [1, t, t^2, t^3, t^4, t^5]
    # h1 = (1-t)^2(1+2t) = 1 - 3 t^2 + 2 t^3
    # h2 = t(1-t)^2      = t - 2 t^2 + t^3
    # h3 = t^2(3-2t)     = 3 t^2 - 2 t^3
    # h4 = t^2(t-1)      = -t^2 + t^3
    H_blend = np.array(
        [
            [1.0, 0.0, -3.0, 2.0, 0.0, 0.0],
            [0.0, 1.0, -2.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, -2.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    # Quintic Hermite basis on [0, 1] for [f(0), f'(0), f''(0), f(1), f'(1), f''(1)]
    # Rows = basis index (0..5), cols = monomial power (0..5)
    C_p5 = np.array(
        [
            [1.0, 0.0, 0.0, -10.0, 15.0, -6.0],
            [0.0, 1.0, 0.0, -6.0, 8.0, -3.0],
            [0.0, 0.0, 0.5, -1.5, 1.5, -0.5],
            [0.0, 0.0, 0.0, 10.0, -15.0, 6.0],
            [0.0, 0.0, 0.0, -4.0, 7.0, -3.0],
            [0.0, 0.0, 0.0, 0.5, -1.0, 0.5],
        ],
        dtype=np.float64,
    )
    # Derivative of quintic Hermite basis (degree 4, columns 0..4)
    C_p5_der = np.zeros((6, 5), dtype=np.float64)
    for m in range(1, 6):
        C_p5_der[:, m - 1] = m * C_p5[:, m]

    # Cubic Hermite basis on [0, 1] for [g(0), g'(0), g(1), g'(1)] padded to degree 4 (columns 0..4)
    C_p3 = np.array(
        [
            [1.0, 0.0, -3.0, 2.0, 0.0],
            [0.0, 1.0, -2.0, 1.0, 0.0],
            [0.0, 0.0, 3.0, -2.0, 0.0],
            [0.0, 0.0, -1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    # Quartic 5-DOF Hermite basis on [0, 1] for [g(0), g'(0), g(1/2), g(1), g'(1)] (columns 0..4)
    # Bubble b4(t) = 16 t^2 (1 - t)^2 satisfies b4(1/2) = 1 and vanishes to 1st order at 0 and 1.
    # Starting from cubic Hermite c_k(t), subtract c_k(1/2) * b4(t):
    # c0(1/2)=1/2, c1(1/2)=1/8, c2(1/2)=1/2, c3(1/2)=-1/8
    b4 = np.array([0.0, 0.0, 16.0, -32.0, 16.0], dtype=np.float64)
    C_p4 = np.vstack([C_p3[0] - 0.5 * b4, C_p3[1] - 0.125 * b4, b4, C_p3[2] - 0.5 * b4, C_p3[3] + 0.125 * b4])
    return H_blend, C_p5, C_p5_der, C_p3, C_p4


def _wu_xing_liu_M(
    mesh: Mesh, cell_indices: IntArray, with_edge_dofs: bool, geometry_map: GeometryMap | None = None, ref_deg: int = 5
) -> FloatArray:
    """Build vectorized Coons-Gordon blending matrix M_K of shape (N_c, 24|28, (ref_deg+1)^2)."""
    H_blend_6, C_p5, C_p5_der, C_p3, C_p4 = _cq_1d_polynomial_tables()
    n1d = ref_deg + 1
    H_blend = np.zeros((4, n1d), dtype=np.float64)
    H_blend[:, :6] = H_blend_6

    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    n_c = X.shape[0]
    n_phys = 28 if with_edge_dofs else 24
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)

    has_any_curved, curved_edge_mask, d_nu_poly, V_ref_v = _quad_curved_geom_terms(
        mesh, cell_indices, geometry_map, X, n_phys
    )

    sides = (
        (0, 1, 0, (1.0, 0.0), (0.0, 1.0)),
        (1, 2, 1, (0.0, 1.0), (1.0, 0.0)),
        (3, 2, 2, (1.0, 0.0), (0.0, 1.0)),
        (0, 3, 3, (0.0, 1.0), (1.0, 0.0)),
    )

    f_poly = []
    g_poly = []

    for s_idx, (va, vb, le, tau_ref, nu_ref) in enumerate(sides):
        d_vec = X[:, vb] - X[:, va]
        L = np.linalg.norm(d_vec, axis=-1)
        tau = d_vec / L[:, None]
        n_glob = mesh.edge_normals[c2e[:, le]]

        dx, dy = d_vec[:, 0], d_vec[:, 1]
        d2 = np.stack([dx * dx, 2.0 * dx * dy, dy * dy], axis=-1)

        F_dat = np.zeros((n_c, 6, n_phys), dtype=np.float64)
        F_dat[:, 0, 6 * va] = 1.0
        F_dat[:, 1, 6 * va + 1 : 6 * va + 3] = d_vec
        F_dat[:, 2, 6 * va + 3 : 6 * va + 6] = d2
        F_dat[:, 3, 6 * vb] = 1.0
        F_dat[:, 4, 6 * vb + 1 : 6 * vb + 3] = d_vec
        F_dat[:, 5, 6 * vb + 3 : 6 * vb + 6] = d2

        fs = np.einsum("ckp,km->cpm", F_dat, C_p5)
        df_ds = np.einsum("ckp,km->cpm", F_dat, C_p5_der) / L[:, None, None]

        nx, ny = n_glob[:, 0], n_glob[:, 1]
        nd = np.stack([nx * dx, nx * dy + ny * dx, ny * dy], axis=-1)
        if with_edge_dofs:
            G_dat = np.zeros((n_c, 5, n_phys), dtype=np.float64)
            G_dat[:, 0, 6 * va + 1 : 6 * va + 3] = n_glob
            G_dat[:, 1, 6 * va + 3 : 6 * va + 6] = nd
            G_dat[:, 2, 24 + le] = 1.0
            G_dat[:, 3, 6 * vb + 1 : 6 * vb + 3] = n_glob
            G_dat[:, 4, 6 * vb + 3 : 6 * vb + 6] = nd
            wn = np.einsum("ckp,km->cpm", G_dat, C_p4)
        else:
            G_dat = np.zeros((n_c, 4, n_phys), dtype=np.float64)
            G_dat[:, 0, 6 * va + 1 : 6 * va + 3] = n_glob
            G_dat[:, 1, 6 * va + 3 : 6 * va + 6] = nd
            G_dat[:, 2, 6 * vb + 1 : 6 * vb + 3] = n_glob
            G_dat[:, 3, 6 * vb + 3 : 6 * vb + 6] = nd
            wn = np.einsum("ckp,km->cpm", G_dat, C_p3)

        fs_pad = np.zeros((n_c, n_phys, n1d), dtype=np.float64)
        fs_pad[:, :, :6] = fs
        grad_w = df_ds[:, :, :, None] * tau[:, None, None, :] + wn[:, :, :, None] * n_glob[:, None, None, :]

        gs = np.zeros((n_c, n_phys, n1d), dtype=np.float64)
        d_nu = d_nu_poly[s_idx]  # (N_c, 6, 2)
        k2_max = 6 if (has_any_curved and ref_deg >= 9) else 2
        for k1 in range(5):
            for k2 in range(k2_max):
                gs[:, :, k1 + k2] += np.einsum("cpa,ca->cp", grad_w[:, :, k1, :], d_nu[:, k2, :])

        if has_any_curved:
            assert geometry_map is not None and curved_edge_mask is not None and V_ref_v is not None
            cv_pos = np.where(curved_edge_mask[c2e[:, le]])[0]
            if len(cv_pos) > 0:
                fs_c, gs_c = _quad_curved_side_hermite(
                    mesh,
                    cell_indices,
                    geometry_map,
                    V_ref_v,
                    c2e,
                    le,
                    va,
                    vb,
                    tau_ref,
                    nu_ref,
                    cv_pos,
                    with_edge_dofs,
                    n_phys,
                    C_p5,
                    C_p5_der,
                    C_p4,
                    C_p3,
                )
                fs_pad[cv_pos, :, :6] = fs_c
                gs[cv_pos, :, :5] = gs_c
                gs[cv_pos, :, 5:] = 0.0

        f_poly.append(fs_pad)
        g_poly.append(gs)

    f1, f2, f3, f4 = f_poly
    g1, g2, g3, g4 = g_poly
    C_corner = _coons_gordon_corner_matrix(f1, f1, f3, f3, g1, g1, g3, g3, deriv_scale=1.0)
    W_mat = _coons_gordon_blend_block(f1, f2, f3, f4, g1, g2, g3, g4, H_blend, H_blend, C_corner)
    return W_mat.reshape(n_c, n_phys, n1d * n1d)


def _curved_brenner_sung_M(
    mesh: Mesh, cell_indices: IntArray, degree: int, geometry_map: GeometryMap | None = None
) -> FloatArray:
    """Build C1-compatible curved Brenner-Sung transition matrix M_K in local subcell coordinates."""
    from fem.elements.lagrange import LagrangeQ1

    H_blend_6, C_p5, C_p5_der, C_p3, C_p4 = _cq_1d_polynomial_tables()
    n_bs, n_segs, bs_local = _bspline_local_monomials(degree)
    bs_local_d = np.zeros((n_segs, n_bs, degree), dtype=np.float64)
    for m in range(1, degree + 1):
        bs_local_d[:, :, m - 1] = m * bs_local[:, :, m]

    ref_deg = degree + 4
    n1d = ref_deg + 1
    H_blend = np.zeros((4, n1d), dtype=np.float64)
    H_blend[:, :6] = H_blend_6

    S_full = _shift_scale_matrix(ref_deg, n_segs)  # (n_segs, n1d, n1d)
    S_6 = _shift_scale_matrix(5, n_segs)  # (n_segs, 6, 6)
    H_seg = np.einsum("am,smr->sar", H_blend, S_full)  # (n_segs, 4, n1d)

    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    n_c = X.shape[0]
    m_int = (7 - degree) ** 2
    n_phys = 28 + m_int
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)

    M_bs = _brenner_sung_M(mesh, cell_indices, degree)[:, :28, :].reshape(n_c, 28, n_bs, n_bs)
    M_bs_flat = M_bs.reshape(n_c, 28, n_bs * n_bs)
    bilin = IsoparametricMap(LagrangeQ1(), use_geo_cells=False)
    u_nodes, V_inv_u = _seg_local_vandermonde_inv(degree)

    has_any_curved, curved_edge_mask, d_nu_poly, V_ref_v = _quad_curved_geom_terms(
        mesh, cell_indices, geometry_map, X, n_phys
    )
    # Shift transverse Jacobian dF/dnu_ref(t) onto segment-local u in [0, 1] -> (4, n_segs, n_c, 6, 2)
    d_nu_seg = np.einsum("fcmk,smr->fscrk", d_nu_poly, S_6)

    sides = (
        (0, 1, 0, (1.0, 0.0), (0.0, 1.0), "eta0"),
        (1, 2, 1, (0.0, 1.0), (1.0, 0.0), "xi1"),
        (3, 2, 2, (1.0, 0.0), (0.0, 1.0), "eta1"),
        (0, 3, 3, (0.0, 1.0), (1.0, 0.0), "xi0"),
    )

    f_poly = []
    g_poly = []

    for s_idx, (va, vb, le, tau_ref, nu_ref, kind) in enumerate(sides):
        d_vec = X[:, vb] - X[:, va]
        L = np.linalg.norm(d_vec, axis=-1)
        tau = d_vec / L[:, None]
        n_glob = mesh.edge_normals[c2e[:, le]]

        if kind == "eta0":
            w_side = M_bs[:, :, :, 0]
        elif kind == "xi1":
            w_side = M_bs[:, :, -1, :]
        elif kind == "eta1":
            w_side = M_bs[:, :, :, -1]
        else:
            w_side = M_bs[:, :, 0, :]

        is_curved_e = (
            curved_edge_mask[c2e[:, le]]
            if (has_any_curved and curved_edge_mask is not None)
            else np.zeros(n_c, dtype=bool)
        )
        st_pos = np.where(~is_curved_e)[0]
        cv_pos = np.where(is_curved_e)[0]

        fs_segs = np.zeros((n_segs, n_c, n_phys, n1d), dtype=np.float64)
        gs_segs = np.zeros((n_segs, n_c, n_phys, n1d), dtype=np.float64)

        if len(st_pos) > 0:
            c_st = cell_indices[st_pos]
            L_st = L[st_pos]
            tau_st = tau[st_pos]
            n_st_glob = n_glob[st_pos]
            for seg in range(n_segs):
                fs_segs[seg, st_pos, :28, : degree + 1] = np.einsum("cpj,jm->cpm", w_side[st_pos], bs_local[seg])
                df_ds = (n_segs / L_st)[:, None, None] * np.einsum("cpj,jm->cpm", w_side[st_pos], bs_local_d[seg])

                ts = (seg + u_nodes) / n_segs
                if s_idx == 0:
                    ref_s = np.column_stack([ts, np.zeros_like(ts)])
                    sx_s, sy_s = seg, 0
                elif s_idx == 1:
                    ref_s = np.column_stack([np.ones_like(ts), ts])
                    sx_s, sy_s = n_segs - 1, seg
                elif s_idx == 2:
                    ref_s = np.column_stack([ts, np.ones_like(ts)])
                    sx_s, sy_s = seg, n_segs - 1
                else:
                    ref_s = np.column_stack([np.zeros_like(ts), ts])
                    sx_s, sy_s = 0, seg

                g_bil = bilin.evaluate(mesh, ref_s, c_st, compute_hess=False)
                s_x = np.full(len(ts), sx_s, dtype=np.int64)
                s_y = np.full(len(ts), sy_s, dtype=np.int64)
                b1, b1d, _ = _eval_1d_bspline(ref_s[:, 0], degree, 1, seg_ids=s_x)
                b2, b2d, _ = _eval_1d_bspline(ref_s[:, 1], degree, 1, seg_ids=s_y)
                assert b1d is not None and b2d is not None
                g_ref = np.stack(
                    [
                        (b1d[:, :, None] * b2[:, None, :]).reshape(len(ts), n_bs * n_bs),
                        (b1[:, :, None] * b2d[:, None, :]).reshape(len(ts), n_bs * n_bs),
                    ],
                    axis=-1,
                )
                grad_ref_bnd = np.einsum("cpr,qra->cqpa", M_bs_flat[st_pos], g_ref)
                grad_phys_bnd = np.einsum("cqba,cqpb->cqpa", g_bil.J_inv, grad_ref_bnd)
                dn_samples = np.einsum("cqpa,ca->cqp", grad_phys_bnd, n_st_glob)
                wn_loc = np.einsum("rq,cpq->cpr", V_inv_u, np.swapaxes(dn_samples, 1, 2))

                grad_w = (
                    df_ds[:, :, :, None] * tau_st[:, None, None, :]
                    + wn_loc[:, :, :, None] * n_st_glob[:, None, None, :]
                )
                d_nu = d_nu_seg[s_idx, seg, st_pos]
                for k1 in range(degree):
                    for k2 in range(6):
                        gs_segs[seg, st_pos, :28, k1 + k2] += np.einsum(
                            "cpa,ca->cp", grad_w[:, :, k1, :], d_nu[:, k2, :]
                        )

        if len(cv_pos) > 0:
            assert geometry_map is not None and V_ref_v is not None
            fs_c, gs_c = _quad_curved_side_hermite(
                mesh,
                cell_indices,
                geometry_map,
                V_ref_v,
                c2e,
                le,
                va,
                vb,
                tau_ref,
                nu_ref,
                cv_pos,
                True,
                n_phys,
                C_p5,
                C_p5_der,
                C_p4,
                C_p3,
            )
            for seg in range(n_segs):
                fs_segs[seg, cv_pos, :, :6] = np.einsum("cpm,mr->cpr", fs_c, S_6[seg])
                gs_segs[seg, cv_pos, :, :5] = np.einsum("cpm,mr->cpr", gs_c, S_6[seg, :5, :5])

        f_poly.append(fs_segs)
        g_poly.append(gs_segs)

    T_b = _monomial_to_bernstein_matrix(ref_deg)
    H_b = np.einsum("sam,mr->sar", H_seg, T_b)
    f_poly_b = [np.einsum("scpm,mr->scpr", fp, T_b) for fp in f_poly]
    g_poly_b = [np.einsum("scpm,mr->scpr", gp, T_b) for gp in g_poly]

    f1_all, f2_all, f3_all, f4_all = f_poly
    g1_all, g2_all, g3_all, g4_all = g_poly
    C_corner = _coons_gordon_corner_matrix(
        f1_all[0],
        f1_all[-1],
        f3_all[0],
        f3_all[-1],
        g1_all[0],
        g1_all[-1],
        g3_all[0],
        g3_all[-1],
        deriv_scale=float(n_segs),
    )

    f1_b, f2_b, f3_b, f4_b = f_poly_b
    g1_b, g2_b, g3_b, g4_b = g_poly_b
    n_sub = n_segs * n_segs
    W_sub = np.zeros((n_c, n_sub, n_phys, n1d, n1d), dtype=np.float64)
    for sx in range(n_segs):
        for sy in range(n_segs):
            sid = sx * n_segs + sy
            W_sub[:, sid] = _coons_gordon_blend_block(
                f1_b[sx],
                f2_b[sy],
                f3_b[sx],
                f4_b[sy],
                g1_b[sx],
                g2_b[sy],
                g3_b[sx],
                g4_b[sy],
                H_b[sx],
                H_b[sy],
                C_corner,
            )

    _, _, W_bub = _bs_interior_nodalization(degree)
    bs_bern = _bspline_local_bernstein(degree, ref_deg)  # (n_segs, n_bs, n1d)
    j_int = list(range(2, n_bs - 2))
    bub_poly = np.zeros((n_sub, m_int, n1d, n1d), dtype=np.float64)
    for sx in range(n_segs):
        for sy in range(n_segs):
            sid = sx * n_segs + sy
            ten_rows = np.array(
                [bs_bern[sx, j1, :, None] * bs_bern[sy, j2, None, :] for j2 in j_int for j1 in j_int], dtype=np.float64
            )
            bub_poly[sid] = np.einsum("ag,gmn->amn", W_bub, ten_rows)

    pts_int = np.asarray(_bs_interior_ref_coords(degree), dtype=np.float64)
    eval_bnd = np.zeros((n_c, 28, m_int), dtype=np.float64)
    for a in range(m_int):
        xi_a, eta_a = float(pts_int[a, 0]), float(pts_int[a, 1])
        sx_a = min(int(math.floor(xi_a * n_segs)), n_segs - 1)
        sy_a = min(int(math.floor(eta_a * n_segs)), n_segs - 1)
        sid_a = sx_a * n_segs + sy_a
        u_a = xi_a * n_segs - sx_a
        v_a = eta_a * n_segs - sy_a
        vx = _eval_1d_bernstein(np.array([u_a], dtype=np.float64), ref_deg, 0)[0][0]
        vy = _eval_1d_bernstein(np.array([v_a], dtype=np.float64), ref_deg, 0)[0][0]
        eval_bnd[:, :, a] = np.einsum("cpmn,m,n->cp", W_sub[:, sid_a, :28], vx, vy)

    for sid in range(n_sub):
        W_sub[:, sid, 28:, :, :] = bub_poly[sid][None, :, :, :]
        W_sub[:, sid, :28, :, :] -= np.einsum("cpa,amn->cpmn", eval_bnd, bub_poly[sid])

    return W_sub.transpose(0, 2, 1, 3, 4).reshape(n_c, n_phys, n_sub * n1d * n1d)


class _BaseWuXingLiuQuad(FiniteElement):
    """Base class for Wu-Xing-Liu (2020) single-patch Coons-Gordon Hermite-blending C1 quads."""

    reference_cell = REFERENCE_QUAD
    degree = 3  # P3-complete on general convex quads (P4/P5 on rectangles)
    default_quad_order = 10
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees: tuple[int, ...] | None = ()
    is_macro = False
    macro_mode = None
    uses_geometry_map_in_transform = True
    with_edge_dofs: bool
    ref_deg: int = 5

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        exps, eye = _tensor_monomial_basis(self.ref_deg)
        return _eval_monomial_basis_2d(np.asarray(ref_pts, dtype=np.float64), exps, eye, max_deriv)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _wu_xing_liu_M(
            mesh, cell_indices, with_edge_dofs=self.with_edge_dofs, geometry_map=geometry_map, ref_deg=self.ref_deg
        )

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        M = self.transform_matrix(mesh, cell_indices, geometry_map=geometry_map)
        g_use = _ensure_bilinear_hess(geom, mesh, cell_indices) if tab.hess is not None else geom
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, g_use, M=M, is_affine=False)
        return PhysicalBasis(values=val, grads=grad, hess=hess)


class WuXingLiuCQ24(_BaseWuXingLiuQuad):
    """Wu, Xing & Liu (2020) 24-DOF single-patch C1 conforming quadrilateral (Bell/TUBA18-compatible)."""

    name = "CQ24"
    with_edge_dofs = False
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"))


class WuXingLiuCQ28(_BaseWuXingLiuQuad):
    """Wu, Xing & Liu (2020) 28-DOF single-patch C1 conforming quadrilateral (Argyris/TUBA21-compatible)."""

    name = "CQ28"
    with_edge_dofs = True
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"), edge_dofs=("dn",))


class CurvedCQ24(_BaseWuXingLiuQuad):
    """Curved C1-compatible 24-DOF quad in P^{(9,9)} for BernadouCurvedMap."""

    name = "CurvedCQ24"
    straight_companion = WuXingLiuCQ24
    supported_curved_degrees = (3, 5)
    with_edge_dofs = False
    ref_deg = 9
    default_quad_order = 16
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"))


class CurvedCQ28(_BaseWuXingLiuQuad):
    """Curved C1-compatible 28-DOF quad in P^{(9,9)} for BernadouCurvedMap."""

    name = "CurvedCQ28"
    straight_companion = WuXingLiuCQ28
    supported_curved_degrees = (3, 5)
    with_edge_dofs = True
    ref_deg = 9
    default_quad_order = 16
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"), edge_dofs=("dn",))


class _BaseCurvedBrennerSungQuad(FiniteElement):
    """Base class for C1-compatible curved Brenner-Sung quadrilaterals for BernadouCurvedMap."""

    reference_cell = REFERENCE_QUAD
    max_supported_deriv = 2
    continuity_order = 1
    uses_geometry_map_in_transform = True
    supported_curved_degrees = (3, 5)
    bs_degree: int
    ref_deg: int
    n_segs: int

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        n_segs = self.n_segs
        if n_segs == 1:
            b1, b1_d, b1_dd = _eval_1d_bernstein(pts[:, 0], self.ref_deg, max_deriv)
            b2, b2_d, b2_dd = _eval_1d_bernstein(pts[:, 1], self.ref_deg, max_deriv)
            return _tensor_product_from_1d(b1, b1_d, b1_dd, b2, b2_d, b2_dd, max_deriv)

        if subcell_ids is None:
            sx = np.clip(np.floor(pts[:, 0] * n_segs).astype(np.int64), 0, n_segs - 1)
            sy = np.clip(np.floor(pts[:, 1] * n_segs).astype(np.int64), 0, n_segs - 1)
            sids = sx * n_segs + sy
        else:
            sids = np.asarray(subcell_ids, dtype=np.int64)
            sx = sids // n_segs
            sy = sids % n_segs

        u = pts[:, 0] * n_segs - sx
        v = pts[:, 1] * n_segs - sy
        b1, b1_d, b1_dd = _eval_1d_bernstein(u, self.ref_deg, max_deriv)
        b2, b2_d, b2_dd = _eval_1d_bernstein(v, self.ref_deg, max_deriv)
        base_tab = _tensor_product_from_1d(b1, b1_d, b1_dd, b2, b2_d, b2_dd, max_deriv)
        n_block = (self.ref_deg + 1) ** 2
        q_len = len(pts)
        n_tot = n_segs * n_segs * n_block

        vals = np.zeros((q_len, n_tot), dtype=np.float64)
        grads = np.zeros((q_len, n_tot, 2), dtype=np.float64) if max_deriv >= 1 else None
        hess = np.zeros((q_len, n_tot, 2, 2), dtype=np.float64) if max_deriv >= 2 else None
        for sid in range(n_segs * n_segs):
            mask = sids == sid
            if not np.any(mask):
                continue
            s0, s1 = sid * n_block, (sid + 1) * n_block
            vals[mask, s0:s1] = base_tab.values[mask]
            if grads is not None and base_tab.grads is not None:
                grads[mask, s0:s1] = n_segs * base_tab.grads[mask]
            if hess is not None and base_tab.hess is not None:
                hess[mask, s0:s1] = (n_segs * n_segs) * base_tab.hess[mask]
        return Tabulation(values=vals, grads=grads, hess=hess)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _curved_brenner_sung_M(mesh, cell_indices, self.bs_degree, geometry_map=geometry_map)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        M = self.transform_matrix(mesh, cell_indices, geometry_map=geometry_map)
        g_use = _ensure_bilinear_hess(geom, mesh, cell_indices) if tab.hess is not None else geom
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, g_use, M=M, is_affine=False)
        return PhysicalBasis(values=val, grads=grad, hess=hess)


class CurvedBSQ5(_BaseCurvedBrennerSungQuad):
    """Curved C1-compatible 32-DOF Brenner-Sung p=5 quad in P^{(9,9)} for BernadouCurvedMap."""

    name = "CurvedBSQ5"
    straight_companion = BrennerSungQ5
    bs_degree = 5
    degree = 5
    ref_deg = 9
    n_segs = 1
    default_quad_order = 16
    is_macro = False
    macro_mode = None
    dof_layout = BrennerSungQ5.dof_layout


class CurvedBSQ4(_BaseCurvedBrennerSungQuad):
    """Curved C1-compatible 37-DOF Brenner-Sung p=4 (2x2 macro) quad in S^{(8,8)} for BernadouCurvedMap."""

    name = "CurvedBSQ4"
    straight_companion = BrennerSungQ4
    bs_degree = 4
    degree = 4
    ref_deg = 8
    n_segs = 2
    default_quad_order = 12
    is_macro = True
    macro_mode = "quad_grid_2"
    dof_layout = BrennerSungQ4.dof_layout


class CurvedBSQ3(_BaseCurvedBrennerSungQuad):
    """Curved C1-compatible 44-DOF Brenner-Sung p=3 (3x3 macro) quad in S^{(7,7)} for BernadouCurvedMap."""

    name = "CurvedBSQ3"
    straight_companion = BrennerSungQ3
    bs_degree = 3
    degree = 3
    ref_deg = 7
    n_segs = 3
    default_quad_order = 10
    is_macro = True
    macro_mode = "quad_grid_3"
    dof_layout = BrennerSungQ3.dof_layout


# ---------------------------------------------------------------------------
# Fraeijs de Veubeke-Sander (FVS) 16-DOF C1 Cubic Macro-Quadrilateral
# ---------------------------------------------------------------------------

# Canonical order of the 10 cubic Bernstein triples (i, j, k) with i + j + k = 3
# on sub-triangle T_m = (v_m, v_{m+1}, O):
_FVS_BERN_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (3, 0, 0),  # 0: v_m
    (2, 1, 0),  # 1: edge v_m -> v_{m+1} near v_m
    (1, 2, 0),  # 2: edge v_m -> v_{m+1} near v_{m+1}
    (0, 3, 0),  # 3: v_{m+1}
    (2, 0, 1),  # 4: half-diagonal v_m -> O near v_m  (d_m)
    (1, 1, 1),  # 5: subtriangle interior point
    (0, 2, 1),  # 6: half-diagonal v_{m+1} -> O near v_{m+1} (d_{m+1})
    (1, 0, 2),  # 7: half-diagonal v_m -> O near O  (e_m)
    (0, 1, 2),  # 8: half-diagonal v_{m+1} -> O near O (e_{m+1})
    (0, 0, 3),  # 9: center O (c_O)
)
_FVS_BERN_MULT: tuple[float, ...] = tuple(
    float(math.factorial(3) // (math.factorial(i) * math.factorial(j) * math.factorial(k)))
    for i, j, k in _FVS_BERN_TRIPLES
)

# Linear barycentric coordinate derivatives d(l0, l1, l2)/d(xi, eta) on each ref sub-triangle m=0..3
_FVS_DL_DXI: tuple[FloatArray, ...] = (
    np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 2.0]], dtype=np.float64),  # m=0: 1-x-y, x-y, 2y
    np.array([[1.0, -1.0], [1.0, 1.0], [-2.0, 0.0]], dtype=np.float64),  # m=1: x-y, x+y-1, 2-2x
    np.array([[1.0, 1.0], [-1.0, 1.0], [0.0, -2.0]], dtype=np.float64),  # m=2: x+y-1, y-x, 2-2y
    np.array([[-1.0, 1.0], [-1.0, -1.0], [2.0, 0.0]], dtype=np.float64),  # m=3: y-x, 1-x-y, 2x
)


def _eval_cubic_bernstein_subtri(
    l0: FloatArray, l1: FloatArray, l2: FloatArray, dl_dxi: FloatArray, max_deriv: int
) -> tuple[FloatArray, FloatArray | None, FloatArray | None]:
    """Evaluate 10 cubic Bernstein polynomials and their (xi, eta) derivatives on one ref sub-triangle."""
    n_q = len(l0)
    ls = (l0, l1, l2)
    vals = np.empty((n_q, 10), dtype=np.float64)
    grads = np.empty((n_q, 10, 2), dtype=np.float64) if max_deriv >= 1 else None
    hess = np.empty((n_q, 10, 2, 2), dtype=np.float64) if max_deriv >= 2 else None

    for idx, ((i, j, k), coeff) in enumerate(zip(_FVS_BERN_TRIPLES, _FVS_BERN_MULT)):
        exps = (i, j, k)
        vals[:, idx] = coeff * (l0**i) * (l1**j) * (l2**k)

        if grads is not None:
            # dB/dl_r for r in {0, 1, 2}
            dB_dl = [
                coeff
                * exps[r]
                * (l0 ** max(i - (r == 0), 0))
                * (l1 ** max(j - (r == 1), 0))
                * (l2 ** max(k - (r == 2), 0))
                if exps[r] > 0
                else np.zeros(n_q, dtype=np.float64)
                for r in range(3)
            ]
            # Chain rule to (xi, eta)
            grads[:, idx, 0] = dB_dl[0] * dl_dxi[0, 0] + dB_dl[1] * dl_dxi[1, 0] + dB_dl[2] * dl_dxi[2, 0]
            grads[:, idx, 1] = dB_dl[0] * dl_dxi[0, 1] + dB_dl[1] * dl_dxi[1, 1] + dB_dl[2] * dl_dxi[2, 1]

        if hess is not None:
            d2B_dl = np.zeros((n_q, 3, 3), dtype=np.float64)
            for r in range(3):
                for s in range(3):
                    if r == s:
                        if exps[r] >= 2:
                            er = exps[r] * (exps[r] - 1)
                            p0 = i - 2 * (r == 0)
                            p1 = j - 2 * (r == 1)
                            p2 = k - 2 * (r == 2)
                            d2B_dl[:, r, s] = coeff * er * (l0**p0) * (l1**p1) * (l2**p2)
                    else:
                        if exps[r] >= 1 and exps[s] >= 1:
                            er = exps[r] * exps[s]
                            p0 = i - (r == 0) - (s == 0)
                            p1 = j - (r == 1) - (s == 1)
                            p2 = k - (r == 2) - (s == 2)
                            d2B_dl[:, r, s] = coeff * er * (l0**p0) * (l1**p1) * (l2**p2)
            # H_xi[q, p, t] = sum_{r,s} d2B_dl[q, r, s] * dl_dxi[r, p] * dl_dxi[s, t]
            hess[:, idx, :, :] = np.einsum("qrs,rp,st->qpt", d2B_dl, dl_dxi, dl_dxi)

    return vals, grads, hess


def _fvs_quad_M(mesh: Mesh, cell_indices: IntArray) -> FloatArray:
    """Build exact closed-form (N_c, 16, 40) Bernstein-Bezier coefficient matrix for FVS macro-quad."""
    cells = mesh.cells[cell_indices]
    X = mesh.points[cells]  # (N_c, 4, 2)
    diag_o, alpha, beta = quad_diagonal_intersections(mesh.points, cells)
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)
    n_glob = mesh.edge_normals[c2e]  # (N_c, 4, 2)

    # Physical DOFs (16): [v0(u,ux,uy), v1(u,ux,uy), v2(u,ux,uy), v3(u,ux,uy), dn0, dn1, dn2, dn3]
    # Bezier coeff array B_sub[c, sub_m, bez_idx(0..9), dof(0..15)]
    B = np.zeros((n_c, 4, 10, 16), dtype=np.float64)

    # Half-diagonal vertex jets d_m = u(v_m) + (1/3) * grad u(v_m) . (O - v_m)
    d_jet = np.zeros((n_c, 4, 16), dtype=np.float64)
    for m in range(4):
        d_jet[:, m, 3 * m] = 1.0
        d_jet[:, m, 3 * m + 1 : 3 * m + 3] = (diag_o - X[:, m]) / 3.0

    c111 = np.zeros((n_c, 4, 16), dtype=np.float64)

    for m in range(4):
        mp1 = (m + 1) % 4
        va = X[:, m]
        vb = X[:, mp1]
        edge_vec = vb - va
        L = np.linalg.norm(edge_vec, axis=-1)  # (N_c,)
        tau = edge_vec / L[:, None]  # (N_c, 2)
        n_m = n_glob[:, m]  # (N_c, 2)

        # c_{3,0,0}, c_{0,3,0}, c_{2,1,0}, c_{1,2,0}
        c300 = np.zeros((n_c, 16), dtype=np.float64)
        c300[:, 3 * m] = 1.0

        c030 = np.zeros((n_c, 16), dtype=np.float64)
        c030[:, 3 * mp1] = 1.0

        c210 = np.zeros((n_c, 16), dtype=np.float64)
        c210[:, 3 * m] = 1.0
        c210[:, 3 * m + 1 : 3 * m + 3] = edge_vec / 3.0

        c120 = np.zeros((n_c, 16), dtype=np.float64)
        c120[:, 3 * mp1] = 1.0
        c120[:, 3 * mp1 + 1 : 3 * mp1 + 3] = -edge_vec / 3.0

        c201 = d_jet[:, m]
        c021 = d_jet[:, mp1]

        # Midpoint vector O - M_AB = mu * tau + nu * n_m
        M_ab = 0.5 * (va + vb)
        v_mo = diag_o - M_ab
        mu = np.sum(v_mo * tau, axis=-1)  # (N_c,)
        nu = np.sum(v_mo * n_m, axis=-1)  # (N_c,)

        # Tangential derivative at midpoint: (3 / (4 L)) * (-c300 - c210 + c120 + c030)
        # (4/3) * mu * dt_mid = (mu / L) * (-c300 - c210 + c120 + c030)
        term_mu = (mu / L)[:, None] * (-c300 - c210 + c120 + c030)
        term_nu = np.zeros((n_c, 16), dtype=np.float64)
        term_nu[:, 12 + m] = (4.0 / 3.0) * nu

        c111_m = 0.5 * (term_mu + term_nu + 0.5 * (c300 + 3.0 * c210 + 3.0 * c120 + c030) - c201 - c021)
        c111[:, m] = c111_m

        B[:, m, 0] = c300
        B[:, m, 1] = c210
        B[:, m, 2] = c120
        B[:, m, 3] = c030
        B[:, m, 4] = c201
        B[:, m, 5] = c111_m
        B[:, m, 6] = c021

    # Exact closed-form Farin C1 interior Bezier points around diagonal intersection O:
    # O = (1-alpha)*v0 + alpha*v2 = (1-beta)*v1 + beta*v3
    a1 = (1.0 - alpha)[:, None]
    a2 = alpha[:, None]
    b1 = (1.0 - beta)[:, None]
    b2 = beta[:, None]

    e = np.empty((n_c, 4, 16), dtype=np.float64)
    e[:, 0] = b1 * c111[:, 0] + b2 * c111[:, 3]
    e[:, 1] = a1 * c111[:, 0] + a2 * c111[:, 1]
    e[:, 2] = b1 * c111[:, 1] + b2 * c111[:, 2]
    e[:, 3] = a1 * c111[:, 3] + a2 * c111[:, 2]
    c_O = a1 * e[:, 0] + a2 * e[:, 2]  # identically equals b1 * e[:, 1] + b2 * e[:, 3]

    for m in range(4):
        mp1 = (m + 1) % 4
        B[:, m, 7] = e[:, m]
        B[:, m, 8] = e[:, mp1]
        B[:, m, 9] = c_O

    # Reshape (N_c, 4, 10, 16) -> M_K of shape (N_c, 16, 40)
    return np.transpose(B.reshape(n_c, 40, 16), (0, 2, 1)).copy()


class FVSQuad(FiniteElement):
    """Fraeijs de Veubeke (1968) / Sander / Liu-Hong (2003) 16-DOF C1 cubic macro-quadrilateral."""

    name = "FVS"
    reference_cell = REFERENCE_QUAD
    degree = 3
    default_quad_order = 6
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()
    is_macro = True
    macro_mode = "quad_diag"
    dof_layout = DofLayout(vertex_dofs=("u", "ux", "uy"), edge_dofs=("dn",))

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        sids = classify_quad_diag_subtriangles(pts) if subcell_ids is None else np.asarray(subcell_ids, dtype=np.int64)
        n_q = pts.shape[0]
        vals = np.zeros((n_q, 40), dtype=np.float64)
        grads = np.zeros((n_q, 40, 2), dtype=np.float64) if max_deriv >= 1 else None
        hess = np.zeros((n_q, 40, 2, 2), dtype=np.float64) if max_deriv >= 2 else None

        xi = pts[:, 0]
        eta = pts[:, 1]
        for m in range(4):
            mask = sids == m
            if not np.any(mask):
                continue
            xm = xi[mask]
            ym = eta[mask]
            if m == 0:
                l0, l1, l2 = 1.0 - xm - ym, xm - ym, 2.0 * ym
            elif m == 1:
                l0, l1, l2 = xm - ym, xm + ym - 1.0, 2.0 - 2.0 * xm
            elif m == 2:
                l0, l1, l2 = xm + ym - 1.0, ym - xm, 2.0 - 2.0 * ym
            else:
                l0, l1, l2 = ym - xm, 1.0 - xm - ym, 2.0 * xm

            vm, gm, hm = _eval_cubic_bernstein_subtri(l0, l1, l2, _FVS_DL_DXI[m], max_deriv)
            col0 = 10 * m
            vals[mask, col0 : col0 + 10] = vm
            if grads is not None and gm is not None:
                grads[mask, col0 : col0 + 10, :] = gm
            if hess is not None and hm is not None:
                hess[mask, col0 : col0 + 10, :, :] = hm

        return Tabulation(values=vals, grads=grads, hess=hess)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _fvs_quad_M(mesh, cell_indices)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        """Push forward FVS sub-triangle cubics using exact per-subtriangle affine Jacobians (H_F = 0)."""
        M = self.transform_matrix(mesh, cell_indices)  # (N_c, 16, 40)
        n_c = M.shape[0]
        n_q = tab.values.shape[0]

        val = np.einsum("ckj,qj->cqk", M, tab.values)
        if tab.grads is None and tab.hess is None:
            return PhysicalBasis(values=val, grads=None, hess=None)

        _, J_inv_sub = FVSDiagonalMap.subtriangle_jacobians(mesh, cell_indices)  # (N_c, 4, 2, 2)

        grad = np.zeros((n_c, n_q, 16, 2), dtype=np.float64) if tab.grads is not None else None
        hess = np.zeros((n_c, n_q, 16, 2, 2), dtype=np.float64) if tab.hess is not None else None

        # Each block of 10 reference columns corresponds strictly to affine sub-triangle m (H_F == 0)
        for m in range(4):
            c0, c1 = 10 * m, 10 * (m + 1)
            Mm = M[:, :, c0:c1]  # (N_c, 16, 10)
            Jm_inv = J_inv_sub[:, m]  # (N_c, 2, 2)
            if grad is not None and tab.grads is not None:
                gm_ref = tab.grads[:, c0:c1, :]  # (N_q, 10, 2)
                if np.any(gm_ref):
                    g_hat = np.einsum("ckj,qjp->cqkp", Mm, gm_ref)
                    grad += np.einsum("cpa,cqkp->cqka", Jm_inv, g_hat)
            if hess is not None and tab.hess is not None:
                hm_ref = tab.hess[:, c0:c1, :, :]  # (N_q, 10, 2, 2)
                if np.any(hm_ref):
                    h_hat = np.einsum("ckj,qjpr->cqkpr", Mm, hm_ref)
                    hess += np.einsum("cpa,crb,cqkpr->cqkab", Jm_inv, Jm_inv, h_hat)

        return PhysicalBasis(values=val, grads=grad, hess=hess)
