"""C2-conforming (H3-conforming) quadrilateral and multi-patch finite elements.

Implements C2-conforming 2D quadrilateral elements from the literature:
- BiquinticHermiteQuad ("BiquinticHermite" / "BFSQ5", 36 DOFs, Q5):
  Cartesian-rectangle tensor-product biquintic Hermite (C2 BFS generalization).
- FerreiraBittencourtQ6 ("FBQ6", 49 DOFs, Q6):
  Ferreira & Bittencourt (2016) hierarchical C2-vertex tensor-product Q6 rectangle element.
- C2Quad60 ("C2Q60", 60 DOFs, Q9 ref, P5-complete):
  Single-patch G2-smooth Coons-Gordon C2 quadrilateral on arbitrary convex bilinear meshes
  (pure C4 vertex DOFs, zero edge/cell DOFs).
- C2Quad72 ("C2Q72", 72 DOFs, Q9 ref, P5-complete):
  Single-patch G2-smooth Coons-Gordon C2 quadrilateral with Zenisek-compatible edge DOFs.
- KaplVitrihQ9 ("KVQ9" / "C2Q88", 88 DOFs, Q9 ref, P9-complete):
  Kapl & Vitrih (2017, 2019) full G2-smooth Q9 multi-patch C2 quadrilateral on arbitrary
  convex bilinear meshes (60 vertex + 12 edge + 16 interior nodal C2 bubble DOFs).
- C2FVSQuad ("C2FVS", 65 DOFs, 4-subtriangle septic macro, P7-complete):
  Lai & Schumaker (S_7^{2,3}(Q_diag)) C2 septic macro-quadrilateral on the 4-subtriangle
  diagonal split (exact C2 counterpart to Fraeijs de Veubeke-Sander FVSQuad).
- KaplVitrihQ7 / CurvedKaplVitrihQ7 ("KVQ7" / "CurvedKVQ7", 133 DOFs, 2x2 B-spline macro, P7-complete):
  Kapl & Vitrih (2017, 2019) 2x2 C2-smooth biseptic B-spline macro-quadrilateral (`quad_grid_2`)
  with exact curved-boundary companion for `BernadouCurvedMap(degree=5)` (C2 counterpart to BSQ4 / CurvedBSQ4).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import mpmath as mp
import numpy as np

from fem.elements.base import DofLayout, FiniteElement, PhysicalBasis, Tabulation, validate_curved_geometry_map
from fem.elements.c1_quad import _FVS_DL_DXI, _ensure_bilinear_hess
from fem.elements.c2_elements import (
    _C3_VERTEX_DOFS,
    _C4_VERTEX_DOFS,
    _CT3_EDGE_DOFS,
    _CT3_EDGE_S,
    _PS12_EDGE_DOFS,
    _PS12_EDGE_FLIP_PERM,
    _PS12_EDGE_S,
)
from fem.reference.cells import REFERENCE_QUAD
from fem.transforms.dof_transform import pushforward_d3, pushforward_scalar
from fem.transforms.geometry import (
    BernadouCurvedMap,
    FVSDiagonalMap,
    classify_quad_diag_subtriangles,
    quad_diagonal_intersections,
)

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryData, GeometryMap
    from fem.typing import ArrayLike, BoolArray, FloatArray, IntArray

_BIQUINTIC_VERTEX_DOFS: tuple[str, ...] = ("u", "ux", "uy", "uxx", "uxy", "uyy", "uxxy", "uxyy", "uxxyy")
_BIQUINTIC_DERIV_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (2, 1),
    (1, 2),
    (2, 2),
)
_QUAD_CORNER_IXY: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (1, 1), (0, 1))


# ---------------------------------------------------------------------------
# 1D Bernstein Evaluation (up to 3rd derivative) & Exact Bernstein Algebra
# ---------------------------------------------------------------------------


def _eval_1d_bernstein_d3(
    t: ArrayLike, degree: int, max_deriv: int
) -> tuple[FloatArray, FloatArray | None, FloatArray | None, FloatArray | None]:
    """Evaluate degree-`degree` 1D Bernstein polynomials and derivatives up to order 3 on [0, 1]."""
    t_arr = np.asarray(t, dtype=np.float64)
    n_q = len(t_arr)
    om = 1.0 - t_arr

    def _bern_vals(d: int) -> FloatArray:
        if d < 0:
            return np.zeros((n_q, 0), dtype=np.float64)
        out = np.empty((n_q, d + 1), dtype=np.float64)
        for i in range(d + 1):
            out[:, i] = math.comb(d, i) * (t_arr**i) * (om ** (d - i))
        return out

    b0 = _bern_vals(degree)
    b1 = None
    b2 = None
    b3 = None
    if max_deriv >= 1:
        bm1 = _bern_vals(degree - 1)
        b1 = np.zeros((n_q, degree + 1), dtype=np.float64)
        if degree >= 1:
            b1[:, 1:] += degree * bm1
            b1[:, :-1] -= degree * bm1
    if max_deriv >= 2:
        bm2 = _bern_vals(degree - 2)
        b2 = np.zeros((n_q, degree + 1), dtype=np.float64)
        if degree >= 2:
            f2 = float(degree * (degree - 1))
            b2[:, 2:] += f2 * bm2
            b2[:, 1:-1] -= 2.0 * f2 * bm2
            b2[:, :-2] += f2 * bm2
    if max_deriv >= 3:
        bm3 = _bern_vals(degree - 3)
        b3 = np.zeros((n_q, degree + 1), dtype=np.float64)
        if degree >= 3:
            f3 = float(degree * (degree - 1) * (degree - 2))
            b3[:, 3:] += f3 * bm3
            b3[:, 2:-1] -= 3.0 * f3 * bm3
            b3[:, 1:-2] += 3.0 * f3 * bm3
            b3[:, :-3] -= f3 * bm3
    return b0, b1, b2, b3


def _tensor_product_from_1d_d3(
    b1_0: FloatArray,
    b1_1: FloatArray | None,
    b1_2: FloatArray | None,
    b1_3: FloatArray | None,
    b2_0: FloatArray,
    b2_1: FloatArray | None,
    b2_2: FloatArray | None,
    b2_3: FloatArray | None,
    max_deriv: int,
) -> Tabulation:
    """Assemble 2D tensor-product Tabulation up to `max_deriv=3` in flattened (i * n2 + j) order."""
    n_q = b1_0.shape[0]
    n_tot = b1_0.shape[1] * b2_0.shape[1]
    vals = (b1_0[:, :, None] * b2_0[:, None, :]).reshape(n_q, n_tot)
    grads = None
    hess = None
    d3 = None
    if max_deriv >= 1:
        assert b1_1 is not None and b2_1 is not None
        g0 = (b1_1[:, :, None] * b2_0[:, None, :]).reshape(n_q, n_tot)
        g1 = (b1_0[:, :, None] * b2_1[:, None, :]).reshape(n_q, n_tot)
        grads = np.stack([g0, g1], axis=-1)
    if max_deriv >= 2:
        assert b1_1 is not None and b2_1 is not None and b1_2 is not None and b2_2 is not None
        h00 = (b1_2[:, :, None] * b2_0[:, None, :]).reshape(n_q, n_tot)
        h01 = (b1_1[:, :, None] * b2_1[:, None, :]).reshape(n_q, n_tot)
        h11 = (b1_0[:, :, None] * b2_2[:, None, :]).reshape(n_q, n_tot)
        hess = np.empty((n_q, n_tot, 2, 2), dtype=np.float64)
        hess[:, :, 0, 0] = h00
        hess[:, :, 0, 1] = h01
        hess[:, :, 1, 0] = h01
        hess[:, :, 1, 1] = h11
    if max_deriv >= 3:
        assert (
            b1_1 is not None
            and b2_1 is not None
            and b1_2 is not None
            and b2_2 is not None
            and b1_3 is not None
            and b2_3 is not None
        )
        d000 = (b1_3[:, :, None] * b2_0[:, None, :]).reshape(n_q, n_tot)
        d001 = (b1_2[:, :, None] * b2_1[:, None, :]).reshape(n_q, n_tot)
        d011 = (b1_1[:, :, None] * b2_2[:, None, :]).reshape(n_q, n_tot)
        d111 = (b1_0[:, :, None] * b2_3[:, None, :]).reshape(n_q, n_tot)
        d3 = np.empty((n_q, n_tot, 2, 2, 2), dtype=np.float64)
        d3[:, :, 0, 0, 0] = d000
        d3[:, :, 0, 0, 1] = d3[:, :, 0, 1, 0] = d3[:, :, 1, 0, 0] = d001
        d3[:, :, 0, 1, 1] = d3[:, :, 1, 0, 1] = d3[:, :, 1, 1, 0] = d011
        d3[:, :, 1, 1, 1] = d111
    return Tabulation(values=vals, grads=grads, hess=hess, d3=d3)


@lru_cache(maxsize=16)
def _bernstein_elev_matrix(d_from: int, d_to: int) -> FloatArray:
    """Return `(d_from + 1, d_to + 1)` matrix elevating degree-`d_from` Bernstein coeffs to `d_to`."""
    if d_to < d_from:
        raise ValueError(f"Cannot elevate Bernstein degree from {d_from} to {d_to}.")
    E = np.zeros((d_from + 1, d_to + 1), dtype=np.float64)
    diff = d_to - d_from
    for i in range(d_from + 1):
        c_i = math.comb(d_from, i)
        for k in range(i, i + diff + 1):
            E[i, k] = (c_i * math.comb(diff, k - i)) / math.comb(d_to, k)
    return E


@lru_cache(maxsize=16)
def _bernstein_deriv_matrix(degree: int) -> FloatArray:
    """Return `(degree + 1, degree)` matrix differentiating degree-`degree` Bernstein coeffs."""
    D = np.zeros((degree + 1, degree), dtype=np.float64)
    for k in range(degree):
        D[k, k] = -float(degree)
        D[k + 1, k] = float(degree)
    return D


@lru_cache(maxsize=16)
def _bernstein_mul_tensor(d1: int, d2: int) -> FloatArray:
    """Return `(d1 + 1, d2 + 1, d1 + d2 + 1)` Bernstein polynomial multiplication tensor."""
    d_out = d1 + d2
    T = np.zeros((d1 + 1, d2 + 1, d_out + 1), dtype=np.float64)
    for i in range(d1 + 1):
        c1 = math.comb(d1, i)
        for j in range(d2 + 1):
            T[i, j, i + j] = (c1 * math.comb(d2, j)) / math.comb(d_out, i + j)
    return T


def _eval_1d_bernstein_mp(t: mp.mpf, degree: int, deriv: int) -> list[mp.mpf]:
    """Evaluate `deriv`-th derivative of all `degree + 1` 1D Bernstein polynomials at `t` in mpmath."""
    if deriv == 0:
        om = mp.mpf(1) - t
        return [mp.mpf(math.comb(degree, i)) * (t**i) * (om ** (degree - i)) for i in range(degree + 1)]
    if deriv > degree:
        return [mp.mpf(0)] * (degree + 1)
    prev = _eval_1d_bernstein_mp(t, degree - 1, deriv - 1)
    out = [mp.mpf(0)] * (degree + 1)
    d_mp = mp.mpf(degree)
    for i in range(degree):
        out[i + 1] += d_mp * prev[i]
        out[i] -= d_mp * prev[i]
    return out


@lru_cache(maxsize=16)
def _hermite_1d_bernstein(
    degree: int, n_left: int, n_right: int, interior_fracs: tuple[tuple[int, int], ...] = ()
) -> FloatArray:
    """Return `(n, n)` matrix whose rows are degree-`degree` Bernstein coeffs of 1D Hermite basis.

    DOF order:
        [f(0), f'(0), ..., f^{(n_left-1)}(0),
         f(1), f'(1), ..., f^{(n_right-1)}(1),
         f(s_0), f(s_1), ...]
    """
    n = degree + 1
    assert n_left + n_right + len(interior_fracs) == n
    with mp.workdps(55):
        rows: list[list[mp.mpf]] = []
        z = mp.mpf(0)
        o = mp.mpf(1)
        for d_ord in range(n_left):
            rows.append(_eval_1d_bernstein_mp(z, degree, d_ord))
        for d_ord in range(n_right):
            rows.append(_eval_1d_bernstein_mp(o, degree, d_ord))
        for num, den in interior_fracs:
            rows.append(_eval_1d_bernstein_mp(mp.mpf(num) / mp.mpf(den), degree, 0))
        C_mp = mp.matrix(rows) ** -1
        # Row r of returned matrix holds Bernstein coeffs of cardinal function r
        return np.array([[float(C_mp[m, r]) for m in range(n)] for r in range(n)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Cartesian Rectangle C2 Elements: BiquinticHermite (Q5, 36) & FBQ6 (Q6, 49)
# ---------------------------------------------------------------------------


def _validate_axis_aligned_rect(mesh: Mesh, cell_indices: IntArray, cls_name: str) -> tuple[FloatArray, FloatArray]:
    """Validate axis-aligned rectangular elements and return `(hx, hy)` of shape `(N_c,)`."""
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    off1 = np.max(np.abs(X[:, 1, 1] - X[:, 0, 1]))
    off2 = np.max(np.abs(X[:, 3, 0] - X[:, 0, 0]))
    off3 = np.max(np.abs((X[:, 2, 0] - X[:, 1, 0])))
    off4 = np.max(np.abs((X[:, 2, 1] - X[:, 3, 1])))
    if max(off1, off2, off3, off4) > 1e-11:
        raise ValueError(f"{cls_name} requires axis-aligned rectangular elements.")
    hx = X[:, 1, 0] - X[:, 0, 0]
    hy = X[:, 3, 1] - X[:, 0, 1]
    if np.any(hx <= 0.0) or np.any(hy <= 0.0):
        raise ValueError(f"{cls_name} requires positively oriented axis-aligned rectangles (hx > 0, hy > 0).")
    return hx, hy


def _biquintic_hermite_M(mesh: Mesh, cell_indices: IntArray) -> FloatArray:
    """Return `(N_c, 36, 36)` transformation matrix mapping Q5 Bernstein basis to physical biquintic DOFs."""
    hx, hy = _validate_axis_aligned_rect(mesh, cell_indices, "BiquinticHermiteQuad")
    n_c = len(hx)
    C5 = _hermite_1d_bernstein(5, 3, 3)  # (6, 6): rows = 1D Hermite funcs, cols = B5 modes
    M = np.empty((n_c, 36, 36), dtype=np.float64)
    for v, (ix, iy) in enumerate(_QUAD_CORNER_IXY):
        for k, (ax, ay) in enumerate(_BIQUINTIC_DERIV_PAIRS):
            ref_ten = np.outer(C5[3 * ix + ax], C5[3 * iy + ay]).ravel()  # (36,)
            scale = (hx**ax) * (hy**ay)  # (N_c,)
            M[:, 9 * v + k, :] = scale[:, None] * ref_ten[None, :]
    return M


def _ferreira_bittencourt_q6_M(mesh: Mesh, cell_indices: IntArray) -> FloatArray:
    """Return `(N_c, 49, 49)` transformation matrix mapping Q6 Bernstein basis to physical FBQ6 DOFs."""
    hx, hy = _validate_axis_aligned_rect(mesh, cell_indices, "FerreiraBittencourtQ6")
    n_c = len(hx)
    C6 = _hermite_1d_bernstein(6, 3, 3, ((1, 2),))  # (7, 7): 0..2 at 0, 3..5 at 1, 6 at 1/2
    M = np.empty((n_c, 49, 49), dtype=np.float64)

    # 36 vertex DOFs: 4 vertices x 9 biquintic Hermite DOFs
    for v, (ix, iy) in enumerate(_QUAD_CORNER_IXY):
        for k, (ax, ay) in enumerate(_BIQUINTIC_DERIV_PAIRS):
            ref_ten = np.outer(C6[3 * ix + ax], C6[3 * iy + ay]).ravel()  # (49,)
            scale = (hx**ax) * (hy**ay)
            M[:, 9 * v + k, :] = scale[:, None] * ref_ten[None, :]

    # 12 hierarchical edge midpoint DOFs: 4 edges x ("u_1/2", "dn", "d2n")
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)
    n_glob = mesh.edge_normals[c2e]  # (N_c, 4, 2)
    # Edge specs: (local_edge, axis_is_x_normal, corner_side_offset, coord_index_for_normal_sign)
    # le=0 (bot, eta=0): x-mid (6), y-side (0,1,2), normal along y (axis 1)
    # le=1 (right, xi=1): x-side (3,4,5), y-mid (6), normal along x (axis 0)
    # le=2 (top, eta=1): x-mid (6), y-side (3,4,5), normal along y (axis 1)
    # le=3 (left, xi=0): x-side (0,1,2), y-mid (6), normal along x (axis 0)
    edge_specs = ((0, False, 0, 1), (1, True, 3, 0), (2, False, 3, 1), (3, True, 0, 0))
    for le, normal_is_x, side_base, n_axis in edge_specs:
        sigma = np.where(n_glob[:, le, n_axis] >= 0.0, 1.0, -1.0)
        h_n = hx if normal_is_x else hy
        base_row = 36 + 3 * le
        for d_ord in range(3):
            if normal_is_x:
                ref_ten = np.outer(C6[side_base + d_ord], C6[6]).ravel()
            else:
                ref_ten = np.outer(C6[6], C6[side_base + d_ord]).ravel()
            scale = (h_n**d_ord) * (sigma if d_ord == 1 else 1.0)
            M[:, base_row + d_ord, :] = scale[:, None] * ref_ten[None, :]

    # 1 interior bubble DOF ("u_center") at (0.5, 0.5)
    bub_ten = np.outer(C6[6], C6[6]).ravel()
    M[:, 48, :] = bub_ten[None, :]
    return M


class _BaseTensorRectC2Quad(FiniteElement):
    """Base class for Cartesian-rectangle tensor-product C2 quadrilateral elements in Bernstein basis."""

    reference_cell = REFERENCE_QUAD
    max_supported_deriv = 3
    continuity_order = 2
    supported_curved_degrees = ()
    requires_cartesian_rect = True
    ref_deg: int

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        b1_0, b1_1, b1_2, b1_3 = _eval_1d_bernstein_d3(pts[:, 0], self.ref_deg, max_deriv)
        b2_0, b2_1, b2_2, b2_3 = _eval_1d_bernstein_d3(pts[:, 1], self.ref_deg, max_deriv)
        return _tensor_product_from_1d_d3(b1_0, b1_1, b1_2, b1_3, b2_0, b2_1, b2_2, b2_3, max_deriv)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = True,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        # On Cartesian rectangles, Q1 map is strictly affine (D^2 F == 0, D^3 F == 0).
        M = self.transform_matrix(mesh, cell_indices, geometry_map=geometry_map)
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, geom, M=M, is_affine=True)
        d3 = None
        if tab.d3 is not None:
            d3 = pushforward_d3(tab.d3, grad, hess, geom, M=M, is_affine=True)
        return PhysicalBasis(values=val, grads=grad, hess=hess, d3=d3)


class BiquinticHermiteQuad(_BaseTensorRectC2Quad):
    """Cartesian-rectangle C2 biquintic Hermite quadrilateral (Q5, 36 DOFs, C2 BFS generalization)."""

    name = "BiquinticHermite"
    degree = 5
    ref_deg = 5
    default_quad_order = 10
    dof_layout = DofLayout(vertex_dofs=_BIQUINTIC_VERTEX_DOFS)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _biquintic_hermite_M(mesh, cell_indices)


class FerreiraBittencourtQ6(_BaseTensorRectC2Quad):
    """Ferreira & Bittencourt (2016) hierarchical C2-vertex Q6 rectangle element (49 DOFs)."""

    name = "FBQ6"
    degree = 6
    ref_deg = 6
    default_quad_order = 12
    dof_layout = DofLayout(
        vertex_dofs=_BIQUINTIC_VERTEX_DOFS,
        edge_dofs=("u_1/2", "dn", "d2n"),
        cell_dofs=("u_center",),
        edge_dof_s=(0.5, 0.5, 0.5),
        edge_dof_flip_perm=(0, 1, 2),
        cell_dof_ref_coords=((0.5, 0.5),),
    )

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _ferreira_bittencourt_q6_M(mesh, cell_indices)


# ---------------------------------------------------------------------------
# 2. General Bilinear / Multi-Patch C2 Quads (Kapl-Vitrih & Coons-Gordon G2)
# ---------------------------------------------------------------------------


def _directional_jet_weights(u: FloatArray, v: FloatArray, p: int, q: int) -> FloatArray:
    """Compute weights for `(u . grad)^p (v . grad)^q` acting on degree-(p+q) partial derivatives.

    Parameters
    ----------
    u, v : (N_c, 2) ndarray
        Physical direction vectors per cell.
    p, q : int
        Differentiation orders along `u` and `v` (`m = p + q <= 4`).

    Returns
    -------
    w : (N_c, m + 1) ndarray
        Weights on `[d_x^m, d_x^{m-1} d_y, ..., d_y^m]`.
    """
    n_c = u.shape[0]
    w = np.ones((n_c, 1), dtype=np.float64)
    for vec, count in ((u, p), (v, q)):
        for _ in range(count):
            nxt = np.zeros((n_c, w.shape[1] + 1), dtype=np.float64)
            nxt[:, :-1] += w * vec[:, 0:1]
            nxt[:, 1:] += w * vec[:, 1:2]
            w = nxt
    return w


# Start offset of order-m partials in _C4_VERTEX_DOFS (lengths 1, 2, 3, 4, 5 -> total 15)
_C4_ORDER_OFFSET: tuple[int, ...] = (0, 1, 3, 6, 10)


@lru_cache(maxsize=1)
def _kv_q9_interior_ref_coords() -> tuple[tuple[float, float], ...]:
    """Return 4x4 interior nodal evaluation coordinates in (0, 1)^2 for KaplVitrihQ9 bubbles."""
    pts_1d = [i / 5.0 for i in range(1, 5)]
    return tuple((x, y) for y in pts_1d for x in pts_1d)


@lru_cache(maxsize=1)
def _kv_q9_interior_nodalization() -> tuple[FloatArray, IntArray, FloatArray]:
    """Return `(B_all, bub_indices, W_bub)` nodalizing the 16 C2-vanishing Q9 Bernstein bubbles."""
    pts = np.asarray(_kv_q9_interior_ref_coords(), dtype=np.float64)  # (16, 2)
    b1 = _eval_1d_bernstein_d3(pts[:, 0], 9, 0)[0]  # (16, 10)
    b2 = _eval_1d_bernstein_d3(pts[:, 1], 9, 0)[0]  # (16, 10)
    B_all = (b1[:, :, None] * b2[:, None, :]).reshape(16, 100)
    # 1D degree-9 Bernstein modes i in {3, 4, 5, 6} vanish to order C2 at both t=0 and t=1
    bub_indices = np.array([10 * i + j for j in range(3, 7) for i in range(3, 7)], dtype=np.int64)
    B_bub = B_all[:, bub_indices]  # (16, 16)
    W_bub = np.linalg.inv(B_bub).T  # psi_a = sum_g W_bub[a, g] * b_{bub_indices[g]}
    return B_all, bub_indices, W_bub


def _coons_gordon_c2_corner_matrix(
    f_bot: FloatArray, g_bot: FloatArray, h_bot: FloatArray, f_top: FloatArray, g_top: FloatArray, h_top: FloatArray
) -> FloatArray:
    """Extract `(N_c, N_phys, 6, 6)` corner tensor `[d_xi^a d_eta^b u_hat]` from B9 edge traces."""
    n_c, n_phys, n1d = f_bot.shape
    d = n1d - 1  # 9
    d1 = float(d)
    d2 = float(d * (d - 1))
    C = np.empty((n_c, n_phys, 6, 6), dtype=np.float64)
    for col, arr in enumerate((f_bot, g_bot, h_bot, f_top, g_top, h_top)):
        # At xi = 0: value, d/dxi, d^2/dxi^2 in degree-d Bernstein basis
        C[:, :, 0, col] = arr[:, :, 0]
        C[:, :, 1, col] = d1 * (arr[:, :, 1] - arr[:, :, 0])
        C[:, :, 2, col] = d2 * (arr[:, :, 2] - 2.0 * arr[:, :, 1] + arr[:, :, 0])
        # At xi = 1: value, d/dxi, d^2/dxi^2 in degree-d Bernstein basis
        C[:, :, 3, col] = arr[:, :, d]
        C[:, :, 4, col] = d1 * (arr[:, :, d] - arr[:, :, d - 1])
        C[:, :, 5, col] = d2 * (arr[:, :, d] - 2.0 * arr[:, :, d - 1] + arr[:, :, d - 2])
    return C


def _c2_quad_bilinear_M(
    mesh: Mesh, cell_indices: IntArray, with_edge_dofs: bool, with_interior_bubbles: bool
) -> FloatArray:
    """Build exact `(N_c, N_phys, 100)` Bernstein-Q9 transform matrix for C2Q60 / C2Q72 / KVQ9.

    Along every edge of an arbitrary convex bilinear quad, the physical traces
    `(f, g_n, h_nn)` depend only on shared vertex DOFs (and optional shared edge DOFs),
    and are pushed to reference transverse traces `(f_hat, g_hat, h_hat)` via the exact
    bilinear chain rule before quintic-Hermite Coons-Gordon blending in Q9 Bernstein basis.
    """
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)

    n_bnd_dofs = 72 if with_edge_dofs else 60
    n_phys = (n_bnd_dofs + 16) if with_interior_bubbles else n_bnd_dofs

    # Precomputed exact 1D Bernstein Hermite tables and operators
    C_p9 = _hermite_1d_bernstein(9, 5, 5)  # (10, 10) for f in P9
    C_g = _hermite_1d_bernstein(8, 4, 4, ((1, 2),)) if with_edge_dofs else _hermite_1d_bernstein(7, 4, 4)
    C_h = _hermite_1d_bernstein(7, 3, 3, ((1, 3), (2, 3))) if with_edge_dofs else _hermite_1d_bernstein(5, 3, 3)
    deg_g = 8 if with_edge_dofs else 7
    deg_h = 7 if with_edge_dofs else 5

    D9 = _bernstein_deriv_matrix(9)  # (10, 9): P9 -> P8
    D8 = _bernstein_deriv_matrix(8)  # (9, 8):  P8 -> P7
    D9_2 = D9 @ D8  # (10, 8): P9 -> P7
    Dg1 = _bernstein_deriv_matrix(deg_g)  # (deg_g + 1, deg_g)

    M_1_8 = _bernstein_mul_tensor(1, 8)  # deg 1 * deg 8 -> deg 9
    M_1_g = _bernstein_mul_tensor(1, deg_g)  # deg 1 * deg_g -> deg (deg_g + 1)
    M_1_1 = _bernstein_mul_tensor(1, 1)  # deg 1 * deg 1 -> deg 2
    M_2_7 = _bernstein_mul_tensor(2, 7)  # deg 2 * deg 7 -> deg 9
    M_2_gm1 = _bernstein_mul_tensor(2, deg_g - 1)  # deg 2 * (deg_g - 1) -> deg (deg_g + 1)
    M_2_h = _bernstein_mul_tensor(2, deg_h)  # deg 2 * deg_h -> deg (deg_h + 2)

    E_gp1_9 = _bernstein_elev_matrix(deg_g + 1, 9)
    E_hp2_9 = _bernstein_elev_matrix(deg_h + 2, 9)
    H5_in_B9 = _hermite_1d_bernstein(5, 3, 3) @ _bernstein_elev_matrix(5, 9)  # (6, 10)

    # Bilinear quad corner vectors and transverse derivative vectors dF/dnu at s=0 and s=1
    # In natural Coons-Gordon axes:
    #   bot   (eta=0, xi: 0->1): va=0, vb=1, le=0, same_dir=True,  dF/deta(0)=v3-v0, dF/deta(1)=v2-v1
    #   right (xi=1, eta: 0->1): va=1, vb=2, le=1, same_dir=True,  dF/dxi(0)=v1-v0,  dF/dxi(1)=v2-v3
    #   top   (eta=1, xi: 0->1): va=3, vb=2, le=2, same_dir=False, dF/deta(0)=v3-v0, dF/deta(1)=v2-v1
    #   left  (xi=0, eta: 0->1): va=0, vb=3, le=3, same_dir=False, dF/dxi(0)=v1-v0,  dF/dxi(1)=v2-v3
    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    side_specs = (
        ("bot", 0, 1, 0, True, v3 - v0, v2 - v1),
        ("right", 1, 2, 1, True, v1 - v0, v2 - v3),
        ("top", 3, 2, 2, False, v3 - v0, v2 - v1),
        ("left", 0, 3, 3, False, v1 - v0, v2 - v3),
    )

    traces: dict[str, tuple[FloatArray, FloatArray, FloatArray]] = {}
    for side_name, va, vb, le, same_dir, d_nu_0, d_nu_1 in side_specs:
        edge_vec = X[:, vb] - X[:, va]  # (N_c, 2) = L_e * tau_loc
        L_e = np.linalg.norm(edge_vec, axis=-1)  # (N_c,)
        tau_loc = edge_vec / L_e[:, None]  # (N_c, 2)
        n_glob = mesh.edge_normals[c2e[:, le]]  # (N_c, 2), shared globally across edge

        # Linear Bernstein coeffs [val(0), val(1)] of alpha(s) = d_nu(s) . tau_loc and beta(s) = d_nu(s) . n_glob
        alpha_b1 = np.stack([np.sum(d_nu_0 * tau_loc, axis=-1), np.sum(d_nu_1 * tau_loc, axis=-1)], axis=-1)  # (N_c, 2)
        beta_b1 = np.stack([np.sum(d_nu_0 * n_glob, axis=-1), np.sum(d_nu_1 * n_glob, axis=-1)], axis=-1)  # (N_c, 2)
        alpha_over_L = alpha_b1 / L_e[:, None]  # (N_c, 2)

        # Quadratic Bernstein coeffs of (alpha/L)^2, 2*(alpha/L)*beta, beta^2
        aL_sq_b2 = np.einsum("ci,cj,ijk->ck", alpha_over_L, alpha_over_L, M_1_1)
        two_aLb_b2 = 2.0 * np.einsum("ci,cj,ijk->ck", alpha_over_L, beta_b1, M_1_1)
        beta_sq_b2 = np.einsum("ci,cj,ijk->ck", beta_b1, beta_b1, M_1_1)

        # Build physical trace DOF maps for f (10), g_n (deg_g + 1), h_nn (deg_h + 1)
        # Shape: (N_c, n_bnd_dofs, n_trace_dofs)
        F_dofs = np.zeros((n_c, n_bnd_dofs, 10), dtype=np.float64)
        G_dofs = np.zeros((n_c, n_bnd_dofs, deg_g + 1), dtype=np.float64)
        H_dofs = np.zeros((n_c, n_bnd_dofs, deg_h + 1), dtype=np.float64)

        for end_idx, v_corner in enumerate((va, vb)):
            v_base = 15 * v_corner
            # f^{(k)}(end): k = 0..4, direction u = edge_vec = L_e * tau_loc
            for k in range(5):
                w = _directional_jet_weights(edge_vec, n_glob, k, 0)  # (N_c, k + 1)
                off = v_base + _C4_ORDER_OFFSET[k]
                F_dofs[:, off : off + k + 1, 5 * end_idx + k] = w
            # g_n^{(k)}(end): k = 0..3, u = edge_vec, v = n_glob (order k + 1)
            for k in range(4):
                w = _directional_jet_weights(edge_vec, n_glob, k, 1)  # (N_c, k + 2)
                off = v_base + _C4_ORDER_OFFSET[k + 1]
                G_dofs[:, off : off + k + 2, 4 * end_idx + k] = w
            # h_nn^{(k)}(end): k = 0..2, u = edge_vec, v = n_glob (order k + 2)
            for k in range(3):
                w = _directional_jet_weights(edge_vec, n_glob, k, 2)  # (N_c, k + 3)
                off = v_base + _C4_ORDER_OFFSET[k + 2]
                H_dofs[:, off : off + k + 3, 3 * end_idx + k] = w

        if with_edge_dofs:
            # Local edge DOF order in layout is ("d2n_1/3", "dn", "d2n_2/3") along local_edges[le]
            e_base = 60 + 3 * le
            # g_n(1/2) -> slot 1 ("dn")
            G_dofs[:, e_base + 1, 8] = 1.0
            # h_nn(1/3), h_nn(2/3) -> slots (0, 2) if same_dir else (2, 0)
            s_13 = e_base + (0 if same_dir else 2)
            s_23 = e_base + (2 if same_dir else 0)
            H_dofs[:, s_13, 6] = 1.0
            H_dofs[:, s_23, 7] = 1.0

        # Physical traces in 1D Bernstein basis:
        f_b9 = np.einsum("cpr,rm->cpm", F_dofs, C_p9)  # (N_c, n_bnd, 10)
        g_bg = np.einsum("cpr,rm->cpm", G_dofs, C_g)  # (N_c, n_bnd, deg_g + 1)
        h_bh = np.einsum("cpr,rm->cpm", H_dofs, C_h)  # (N_c, n_bnd, deg_h + 1)

        # Derivatives of physical traces in Bernstein basis:
        fp_b8 = np.einsum("cpm,mk->cpk", f_b9, D9)  # (N_c, n_bnd, 9)
        fpp_b7 = np.einsum("cpm,mk->cpk", f_b9, D9_2)  # (N_c, n_bnd, 8)
        gp_bgm1 = np.einsum("cpm,mk->cpk", g_bg, Dg1)  # (N_c, n_bnd, deg_g)

        # Reference transverse traces in degree-9 Bernstein basis:
        # f_hat = f
        f_hat = f_b9
        # g_hat = (alpha / L) * f' + beta * g_n
        g_t1 = np.einsum("ci,cpj,ijk->cpk", alpha_over_L, fp_b8, M_1_8)  # deg 9
        g_t2_raw = np.einsum("ci,cpj,ijk->cpk", beta_b1, g_bg, M_1_g)  # deg (deg_g + 1)
        g_t2 = g_t2_raw if deg_g == 8 else np.einsum("cpk,km->cpm", g_t2_raw, E_gp1_9)
        g_hat = g_t1 + g_t2

        # h_hat = (alpha / L)^2 * f'' + 2 * (alpha / L) * beta * g_n' + beta^2 * h_nn
        h_t1 = np.einsum("ci,cpj,ijk->cpk", aL_sq_b2, fpp_b7, M_2_7)  # deg 9
        h_t2_raw = np.einsum("ci,cpj,ijk->cpk", two_aLb_b2, gp_bgm1, M_2_gm1)  # deg (deg_g + 1)
        h_t2 = h_t2_raw if deg_g == 8 else np.einsum("cpk,km->cpm", h_t2_raw, E_gp1_9)
        h_t3_raw = np.einsum("ci,cpj,ijk->cpk", beta_sq_b2, h_bh, M_2_h)  # deg (deg_h + 2)
        h_t3 = h_t3_raw if deg_h == 7 else np.einsum("cpk,km->cpm", h_t3_raw, E_hp2_9)
        h_hat = h_t1 + h_t2 + h_t3

        traces[side_name] = (f_hat, g_hat, h_hat)

    f_bot, g_bot, h_bot = traces["bot"]
    f_right, g_right, h_right = traces["right"]
    f_top, g_top, h_top = traces["top"]
    f_left, g_left, h_left = traces["left"]

    C_corner = _coons_gordon_c2_corner_matrix(f_bot, g_bot, h_bot, f_top, g_top, h_top)
    W_bnd = (
        H5_in_B9[0][None, None, :, None] * f_left[:, :, None, :]
        + H5_in_B9[1][None, None, :, None] * g_left[:, :, None, :]
        + H5_in_B9[2][None, None, :, None] * h_left[:, :, None, :]
        + H5_in_B9[3][None, None, :, None] * f_right[:, :, None, :]
        + H5_in_B9[4][None, None, :, None] * g_right[:, :, None, :]
        + H5_in_B9[5][None, None, :, None] * h_right[:, :, None, :]
        + f_bot[:, :, :, None] * H5_in_B9[0][None, None, None, :]
        + g_bot[:, :, :, None] * H5_in_B9[1][None, None, None, :]
        + h_bot[:, :, :, None] * H5_in_B9[2][None, None, None, :]
        + f_top[:, :, :, None] * H5_in_B9[3][None, None, None, :]
        + g_top[:, :, :, None] * H5_in_B9[4][None, None, None, :]
        + h_top[:, :, :, None] * H5_in_B9[5][None, None, None, :]
        - np.einsum("cpab,am,bn->cpmn", C_corner, H5_in_B9, H5_in_B9)
    ).reshape(n_c, n_bnd_dofs, 100)

    if not with_interior_bubbles:
        return W_bnd

    B_all, bub_indices, W_bub = _kv_q9_interior_nodalization()
    M_full = np.zeros((n_c, n_phys, 100), dtype=np.float64)
    M_full[:, n_bnd_dofs:, bub_indices] = W_bub[None, :, :]
    eval_bnd = np.einsum("cpj,aj->cpa", W_bnd, B_all)  # (N_c, n_bnd_dofs, 16)
    bub_corr = np.einsum("cpa,ag->cpg", eval_bnd, W_bub)  # (N_c, n_bnd_dofs, 16)
    M_full[:, :n_bnd_dofs, :] = W_bnd
    M_full[:, :n_bnd_dofs, bub_indices] -= bub_corr
    return M_full


class _BaseBilinearC2Quad(FiniteElement):
    """Base class for general convex bilinear G2-smooth C2 quadrilaterals in Q9 Bernstein basis."""

    reference_cell = REFERENCE_QUAD
    max_supported_deriv = 3
    continuity_order = 2
    supported_curved_degrees: tuple[int, ...] | None = ()
    ref_deg: int = 9
    with_edge_dofs: bool
    with_interior_bubbles: bool

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        b1_0, b1_1, b1_2, b1_3 = _eval_1d_bernstein_d3(pts[:, 0], self.ref_deg, max_deriv)
        b2_0, b2_1, b2_2, b2_3 = _eval_1d_bernstein_d3(pts[:, 1], self.ref_deg, max_deriv)
        return _tensor_product_from_1d_d3(b1_0, b1_1, b1_2, b1_3, b2_0, b2_1, b2_2, b2_3, max_deriv)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _c2_quad_bilinear_M(
            mesh, cell_indices, with_edge_dofs=self.with_edge_dofs, with_interior_bubbles=self.with_interior_bubbles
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
        g_use = (
            _ensure_bilinear_hess(geom, mesh, cell_indices) if (tab.hess is not None or tab.d3 is not None) else geom
        )
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, g_use, M=M, is_affine=False)
        d3 = None
        if tab.d3 is not None:
            d3 = pushforward_d3(tab.d3, grad, hess, g_use, M=M, is_affine=False)
        return PhysicalBasis(values=val, grads=grad, hess=hess, d3=d3)


class C2Quad60(_BaseBilinearC2Quad):
    """Single-patch 60-DOF G2-smooth C2 quadrilateral on arbitrary convex quads (P5-complete)."""

    name = "C2Q60"
    degree = 5
    default_quad_order = 16
    with_edge_dofs = False
    with_interior_bubbles = False
    dof_layout = DofLayout(vertex_dofs=_C4_VERTEX_DOFS)


class C2Quad72(_BaseBilinearC2Quad):
    """Single-patch 72-DOF G2-smooth C2 quadrilateral with Zenisek-compatible edge DOFs (P5-complete)."""

    name = "C2Q72"
    degree = 5
    default_quad_order = 16
    with_edge_dofs = True
    with_interior_bubbles = False
    dof_layout = DofLayout(vertex_dofs=_C4_VERTEX_DOFS, edge_dofs=_CT3_EDGE_DOFS, edge_dof_s=_CT3_EDGE_S)


class KaplVitrihQ9(_BaseBilinearC2Quad):
    """Kapl & Vitrih (2017/2019) full 88-DOF G2-smooth Q9 C2 quadrilateral (P9-complete)."""

    name = "KVQ9"
    degree = 9
    default_quad_order = 20
    with_edge_dofs = True
    with_interior_bubbles = True
    dof_layout = DofLayout(
        vertex_dofs=_C4_VERTEX_DOFS,
        edge_dofs=_CT3_EDGE_DOFS,
        edge_dof_s=_CT3_EDGE_S,
        cell_dofs=tuple(f"u_{i}" for i in range(16)),
        cell_dof_ref_coords=_kv_q9_interior_ref_coords(),
    )


# ---------------------------------------------------------------------------
# 3. Curved C2 Quadrilaterals for BernadouCurvedMap (degree=5 -> B17 x B17)
# ---------------------------------------------------------------------------

_C4_EXPS_2D: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
    (4, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 4),
)
_C4_EXP_TO_IDX: dict[tuple[int, int], int] = {e: i for i, e in enumerate(_C4_EXPS_2D)}


@lru_cache(maxsize=8)
def _monomial_to_bernstein_1d(degree: int) -> FloatArray:
    """Return `(degree + 1, degree + 1)` matrix converting monomial coeffs `[1..t^d]` to Bernstein `B_d`."""
    T = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for m in range(degree + 1):
        cm = math.comb(degree, m)
        for k in range(m, degree + 1):
            T[m, k] = math.comb(k, m) / cm
    return T


def _poly2d_deg4_mul(a: FloatArray, b: FloatArray) -> FloatArray:
    """Multiply two batched 2D truncated degree-4 polynomials of shape `(N_c, 15)`."""
    out = np.zeros_like(a)
    for i, (r1, s1) in enumerate(_C4_EXPS_2D):
        for j, (r2, s2) in enumerate(_C4_EXPS_2D):
            if r1 + s1 + r2 + s2 <= 4:
                out[:, _C4_EXP_TO_IDX[(r1 + r2, s1 + s2)]] += a[:, i] * b[:, j]
    return out


def _quad_curved_c4_corner_pullback(X: FloatArray, qd: FloatArray) -> FloatArray:
    """Return exact `(N_c, 4, 15, 15)` 4-jet pullback matrices at the 4 quad corners.

    ``V_ref_v[c, v, row_ref, col_phys]`` maps physical `_C4_VERTEX_DOFS` at corner `v`
    to reference corner derivatives `[d_xi^r d_eta^s u_hat]` in `_C4_EXPS_2D` order.
    """
    n_c = X.shape[0]
    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    q_bilin = v0 - v1 + v2 - v3  # d^2 F_bilin / (dxi deta)

    # Shift matrix for degree-5 monomial polynomial at t0 = 1: c_shift[k] = sum_{m>=k} comb(m, k) * c[m]
    S1 = np.zeros((6, 5), dtype=np.float64)
    for k in range(5):
        for m in range(k, 6):
            S1[m, k] = float(math.comb(m, k))
    qd_at0 = qd[:, :, :, :5]  # (N_c, 4, 2, 5)
    qd_at1 = np.einsum("csam,mk->csak", qd, S1)  # (N_c, 4, 2, 5)

    V_ref_v = np.zeros((n_c, 4, 15, 15), dtype=np.float64)
    facts_rs = np.array([float(math.factorial(r) * math.factorial(s)) for r, s in _C4_EXPS_2D], dtype=np.float64)

    for v, (xi0, eta0) in enumerate(_QUAD_CORNER_IXY):
        # Build degree-4 Taylor polynomials of (dx, dy) around (xi0, eta0)
        dx = np.zeros((n_c, 15), dtype=np.float64)
        dy = np.zeros((n_c, 15), dtype=np.float64)

        def _add_term(r: int, s: int, vec: FloatArray) -> None:
            if r + s <= 4 and (r > 0 or s > 0):
                idx = _C4_EXP_TO_IDX[(r, s)]
                dx[:, idx] += vec[:, 0]
                dy[:, idx] += vec[:, 1]

        # Bilinear part
        _add_term(1, 0, (1.0 - eta0) * (v1 - v0) + eta0 * (v2 - v3))
        _add_term(0, 1, (1.0 - xi0) * (v3 - v0) + xi0 * (v2 - v1))
        _add_term(1, 1, q_bilin)

        # Curved edge perturbations: (1-eta)*d0(xi) + xi*d1(eta) + eta*d2(xi) + (1-xi)*d3(eta)
        c0 = qd_at0[:, 0] if xi0 == 0 else qd_at1[:, 0]  # (N_c, 2, 5)
        c2 = qd_at0[:, 2] if xi0 == 0 else qd_at1[:, 2]
        c1 = qd_at0[:, 1] if eta0 == 0 else qd_at1[:, 1]
        c3 = qd_at0[:, 3] if eta0 == 0 else qd_at1[:, 3]

        for k in range(1, 5):
            # (1 - eta) * d0(xi)
            if eta0 == 0:
                _add_term(k, 0, c0[:, :, k])
                _add_term(k, 1, -c0[:, :, k])
            else:
                _add_term(k, 1, -c0[:, :, k])
            # eta * d2(xi)
            if eta0 == 0:
                _add_term(k, 1, c2[:, :, k])
            else:
                _add_term(k, 0, c2[:, :, k])
                _add_term(k, 1, c2[:, :, k])
            # xi * d1(eta)
            if xi0 == 0:
                _add_term(1, k, c1[:, :, k])
            else:
                _add_term(0, k, c1[:, :, k])
                _add_term(1, k, c1[:, :, k])
            # (1 - xi) * d3(eta)
            if xi0 == 0:
                _add_term(0, k, c3[:, :, k])
                _add_term(1, k, -c3[:, :, k])
            else:
                _add_term(1, k, -c3[:, :, k])

        # Powers dx^p, dy^q up to order 4
        dx_p = [np.zeros((n_c, 15), dtype=np.float64) for _ in range(5)]
        dy_p = [np.zeros((n_c, 15), dtype=np.float64) for _ in range(5)]
        dx_p[0][:, 0] = 1.0
        dy_p[0][:, 0] = 1.0
        for k in range(1, 5):
            dx_p[k] = _poly2d_deg4_mul(dx_p[k - 1], dx)
            dy_p[k] = _poly2d_deg4_mul(dy_p[k - 1], dy)

        for col_i, (p, q) in enumerate(_C4_EXPS_2D):
            prod = _poly2d_deg4_mul(dx_p[p], dy_p[q]) / float(math.factorial(p) * math.factorial(q))
            V_ref_v[:, v, :, col_i] = prod * facts_rs[None, :]

    return V_ref_v


def _quad_curved_c2_geom_terms(
    mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None, X: FloatArray
) -> tuple[bool, BoolArray | None, FloatArray, FloatArray, FloatArray | None]:
    """Compute exact degree-5 transverse dF/dnu, degree-1 d^2F/dnu^2, and degree-4 corner pullback for curved quads."""
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]
    curved_edge_mask = geometry_map.curved_edge_mask if isinstance(geometry_map, BernadouCurvedMap) else None
    has_curved = curved_edge_mask is not None and bool(np.any(curved_edge_mask[c2e]))
    if not has_curved:
        return False, None, np.zeros((4, n_c, 6, 2)), np.zeros((4, n_c, 2, 2)), None

    assert isinstance(geometry_map, BernadouCurvedMap)
    qd = geometry_map._quad_delta[cell_indices]  # (N_c, 4, 2, 6)
    T_m2b_5 = _monomial_to_bernstein_1d(5)
    qd_b5 = np.einsum("csam,mk->cska", qd, T_m2b_5)
    qd_d1_0 = qd[:, :, :, 1]
    qd_d1_1 = np.sum(qd[:, :, :, 1:] * np.arange(1, 6, dtype=np.float64)[None, None, None, :], axis=-1)
    qd_d2_0 = 2.0 * qd[:, :, :, 2]
    qd_d2_1 = np.sum(
        qd[:, :, :, 2:] * (np.arange(2, 6, dtype=np.float64) * np.arange(1, 5, dtype=np.float64))[None, None, None, :],
        axis=-1,
    )
    E_1_5 = _bernstein_elev_matrix(1, 5)
    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]

    def _lin_to_b5(a0: FloatArray, a1: FloatArray) -> FloatArray:
        return np.einsum("cia,ik->cka", np.stack([a0, a1], axis=1), E_1_5)

    d_nu_b5 = np.stack(
        [
            _lin_to_b5((v3 - v0) + qd_d1_0[:, 3], (v2 - v1) + qd_d1_0[:, 1]) + (qd_b5[:, 2] - qd_b5[:, 0]),
            _lin_to_b5((v1 - v0) + qd_d1_1[:, 0], (v2 - v3) + qd_d1_1[:, 2]) + (qd_b5[:, 1] - qd_b5[:, 3]),
            _lin_to_b5((v3 - v0) + qd_d1_1[:, 3], (v2 - v1) + qd_d1_1[:, 1]) + (qd_b5[:, 2] - qd_b5[:, 0]),
            _lin_to_b5((v1 - v0) + qd_d1_0[:, 0], (v2 - v3) + qd_d1_0[:, 2]) + (qd_b5[:, 1] - qd_b5[:, 3]),
        ],
        axis=0,
    )  # (4, N_c, 6, 2)
    d2_nu_b1 = np.stack(
        [
            np.stack([qd_d2_0[:, 3], qd_d2_0[:, 1]], axis=1),
            np.stack([qd_d2_1[:, 0], qd_d2_1[:, 2]], axis=1),
            np.stack([qd_d2_1[:, 3], qd_d2_1[:, 1]], axis=1),
            np.stack([qd_d2_0[:, 0], qd_d2_0[:, 2]], axis=1),
        ],
        axis=0,
    )  # (4, N_c, 2, 2)
    V_ref_v = _quad_curved_c4_corner_pullback(X, qd)
    return True, curved_edge_mask, d_nu_b5, d2_nu_b1, V_ref_v


def _c2_quad_curved_M(
    mesh: Mesh,
    cell_indices: IntArray,
    geometry_map: GeometryMap | None,
    with_edge_dofs: bool,
    with_interior_bubbles: bool,
) -> FloatArray:
    """Build exact `(N_c, N_phys, 324)` Bernstein-Q17 transform matrix for CurvedC2Q60/72/KVQ9."""
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)

    n_bnd_dofs = 72 if with_edge_dofs else 60
    n_phys = (n_bnd_dofs + 16) if with_interior_bubbles else n_bnd_dofs

    curved_edge_mask = geometry_map.curved_edge_mask if isinstance(geometry_map, BernadouCurvedMap) else None
    qd = (
        geometry_map._quad_delta[cell_indices]
        if (isinstance(geometry_map, BernadouCurvedMap) and hasattr(geometry_map, "_quad_delta"))
        else np.zeros((n_c, 4, 2, 6), dtype=np.float64)
    )
    T_m2b_5 = _monomial_to_bernstein_1d(5)
    # qd_b5[c, s, k, a]: degree-5 Bernstein coeffs of delta_s(t)
    qd_b5 = np.einsum("csam,mk->cska", qd, T_m2b_5)
    qd_d1_0 = qd[:, :, :, 1]  # (N_c, 4, 2)
    qd_d1_1 = np.sum(qd[:, :, :, 1:] * np.arange(1, 6, dtype=np.float64)[None, None, None, :], axis=-1)
    qd_d2_0 = 2.0 * qd[:, :, :, 2]
    qd_d2_1 = np.sum(
        qd[:, :, :, 2:] * (np.arange(2, 6, dtype=np.float64) * np.arange(1, 5, dtype=np.float64))[None, None, None, :],
        axis=-1,
    )

    V_ref_v = _quad_curved_c4_corner_pullback(X, qd)  # (N_c, 4, 15, 15)

    # Precomputed exact 1D Bernstein Hermite tables and operators
    C_p9 = _hermite_1d_bernstein(9, 5, 5)
    C_g = _hermite_1d_bernstein(8, 4, 4, ((1, 2),)) if with_edge_dofs else _hermite_1d_bernstein(7, 4, 4)
    C_h = _hermite_1d_bernstein(7, 3, 3, ((1, 3), (2, 3))) if with_edge_dofs else _hermite_1d_bernstein(5, 3, 3)
    deg_g = 8 if with_edge_dofs else 7
    deg_h = 7 if with_edge_dofs else 5

    D9 = _bernstein_deriv_matrix(9)
    D8 = _bernstein_deriv_matrix(8)
    D9_2 = D9 @ D8
    Dg1 = _bernstein_deriv_matrix(deg_g)

    E_1_5 = _bernstein_elev_matrix(1, 5)
    E_9_17 = _bernstein_elev_matrix(9, 17)
    E_13_17 = _bernstein_elev_matrix(13, 17)
    E_gp5_17 = _bernstein_elev_matrix(deg_g + 5, 17)
    E_gp9_17 = _bernstein_elev_matrix(deg_g + 9, 17)
    E_hp10_17 = _bernstein_elev_matrix(deg_h + 10, 17)
    E_g_17 = _bernstein_elev_matrix(deg_g, 17)
    E_h_17 = _bernstein_elev_matrix(deg_h, 17)
    E_gp1_17 = _bernstein_elev_matrix(deg_g + 1, 17)

    M_5_8 = _bernstein_mul_tensor(5, 8)
    M_5_g = _bernstein_mul_tensor(5, deg_g)
    M_5_5 = _bernstein_mul_tensor(5, 5)
    M_10_7 = _bernstein_mul_tensor(10, 7)
    M_10_gm1 = _bernstein_mul_tensor(10, deg_g - 1)
    M_10_h = _bernstein_mul_tensor(10, deg_h)
    M_1_8 = _bernstein_mul_tensor(1, 8)
    M_1_g = _bernstein_mul_tensor(1, deg_g)

    H5_in_B17 = _hermite_1d_bernstein(5, 3, 3) @ _bernstein_elev_matrix(5, 17)  # (6, 18)

    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    # Exact transverse d_nu_b5 (N_c, 6, 2) and d_nu2_b1 (N_c, 2, 2) for each of the 4 sides
    d_nu_sides = []
    d_nu2_sides = []

    def _lin_to_b5(a0: FloatArray, a1: FloatArray) -> FloatArray:
        return np.einsum("cia,ik->cka", np.stack([a0, a1], axis=1), E_1_5)

    # Side 0 (bot): dF/deta(xi, 0), d^2F/deta^2(xi, 0)
    d_nu_sides.append(_lin_to_b5((v3 - v0) + qd_d1_0[:, 3], (v2 - v1) + qd_d1_0[:, 1]) + (qd_b5[:, 2] - qd_b5[:, 0]))
    d_nu2_sides.append(np.stack([qd_d2_0[:, 3], qd_d2_0[:, 1]], axis=1))
    # Side 1 (right): dF/dxi(1, eta), d^2F/dxi^2(1, eta)
    d_nu_sides.append(_lin_to_b5((v1 - v0) + qd_d1_1[:, 0], (v2 - v3) + qd_d1_1[:, 2]) + (qd_b5[:, 1] - qd_b5[:, 3]))
    d_nu2_sides.append(np.stack([qd_d2_1[:, 0], qd_d2_1[:, 2]], axis=1))
    # Side 2 (top): dF/deta(xi, 1), d^2F/deta^2(xi, 1)
    d_nu_sides.append(_lin_to_b5((v3 - v0) + qd_d1_1[:, 3], (v2 - v1) + qd_d1_1[:, 1]) + (qd_b5[:, 2] - qd_b5[:, 0]))
    d_nu2_sides.append(np.stack([qd_d2_1[:, 3], qd_d2_1[:, 1]], axis=1))
    # Side 3 (left): dF/dxi(0, eta), d^2F/dxi^2(0, eta)
    d_nu_sides.append(_lin_to_b5((v1 - v0) + qd_d1_0[:, 0], (v2 - v3) + qd_d1_0[:, 2]) + (qd_b5[:, 1] - qd_b5[:, 3]))
    d_nu2_sides.append(np.stack([qd_d2_0[:, 0], qd_d2_0[:, 2]], axis=1))

    side_specs = (
        ("bot", 0, 0, 1, 0, True, True),
        ("right", 1, 1, 2, 1, True, False),
        ("top", 2, 3, 2, 2, False, True),
        ("left", 3, 0, 3, 3, False, False),
    )

    traces: dict[str, tuple[FloatArray, FloatArray, FloatArray]] = {}
    for side_name, s_idx, va, vb, le, same_dir, is_horiz in side_specs:
        is_cv = curved_edge_mask[c2e[:, le]] if curved_edge_mask is not None else np.zeros(n_c, dtype=bool)
        st_pos = np.where(~is_cv)[0]
        cv_pos = np.where(is_cv)[0]

        f_hat_all = np.zeros((n_c, n_bnd_dofs, 18), dtype=np.float64)
        g_hat_all = np.zeros((n_c, n_bnd_dofs, 18), dtype=np.float64)
        h_hat_all = np.zeros((n_c, n_bnd_dofs, 18), dtype=np.float64)

        # ---- Straight edges of curved quads: exact degree-17 G2 gluing ----
        if len(st_pos) > 0:
            n_st = len(st_pos)
            edge_vec = X[st_pos, vb] - X[st_pos, va]
            L_e = np.linalg.norm(edge_vec, axis=-1)
            tau_loc = edge_vec / L_e[:, None]
            n_glob = mesh.edge_normals[c2e[st_pos, le]]

            d_nu_st = d_nu_sides[s_idx][st_pos]  # (n_st, 6, 2)
            d_nu2_st = d_nu2_sides[s_idx][st_pos]  # (n_st, 2, 2)

            alpha_b5 = np.einsum("cka,ca->ck", d_nu_st, tau_loc)
            beta_b5 = np.einsum("cka,ca->ck", d_nu_st, n_glob)
            alpha_over_L_b5 = alpha_b5 / L_e[:, None]

            mu_over_L_b1 = np.einsum("cka,ca->ck", d_nu2_st, tau_loc) / L_e[:, None]
            rho_b1 = np.einsum("cka,ca->ck", d_nu2_st, n_glob)

            aL_sq_b10 = np.einsum("ci,cj,ijk->ck", alpha_over_L_b5, alpha_over_L_b5, M_5_5)
            two_aLb_b10 = 2.0 * np.einsum("ci,cj,ijk->ck", alpha_over_L_b5, beta_b5, M_5_5)
            beta_sq_b10 = np.einsum("ci,cj,ijk->ck", beta_b5, beta_b5, M_5_5)

            F_dofs = np.zeros((n_st, n_bnd_dofs, 10), dtype=np.float64)
            G_dofs = np.zeros((n_st, n_bnd_dofs, deg_g + 1), dtype=np.float64)
            H_dofs = np.zeros((n_st, n_bnd_dofs, deg_h + 1), dtype=np.float64)

            for end_idx, v_corner in enumerate((va, vb)):
                v_base = 15 * v_corner
                for k in range(5):
                    w = _directional_jet_weights(edge_vec, n_glob, k, 0)
                    off = v_base + _C4_ORDER_OFFSET[k]
                    F_dofs[:, off : off + k + 1, 5 * end_idx + k] = w
                for k in range(4):
                    w = _directional_jet_weights(edge_vec, n_glob, k, 1)
                    off = v_base + _C4_ORDER_OFFSET[k + 1]
                    G_dofs[:, off : off + k + 2, 4 * end_idx + k] = w
                for k in range(3):
                    w = _directional_jet_weights(edge_vec, n_glob, k, 2)
                    off = v_base + _C4_ORDER_OFFSET[k + 2]
                    H_dofs[:, off : off + k + 3, 3 * end_idx + k] = w

            if with_edge_dofs:
                e_base = 60 + 3 * le
                G_dofs[:, e_base + 1, 8] = 1.0
                H_dofs[:, e_base + (0 if same_dir else 2), 6] = 1.0
                H_dofs[:, e_base + (2 if same_dir else 0), 7] = 1.0

            f_b9 = np.einsum("cpr,rm->cpm", F_dofs, C_p9)
            g_bg = np.einsum("cpr,rm->cpm", G_dofs, C_g)
            h_bh = np.einsum("cpr,rm->cpm", H_dofs, C_h)

            fp_b8 = np.einsum("cpm,mk->cpk", f_b9, D9)
            fpp_b7 = np.einsum("cpm,mk->cpk", f_b9, D9_2)
            gp_bgm1 = np.einsum("cpm,mk->cpk", g_bg, Dg1)

            f_hat_all[st_pos] = np.einsum("cpm,mk->cpk", f_b9, E_9_17)

            g_t1 = np.einsum("ci,cpj,ijk->cpk", alpha_over_L_b5, fp_b8, M_5_8)  # deg 13
            g_t2 = np.einsum("ci,cpj,ijk->cpk", beta_b5, g_bg, M_5_g)  # deg (deg_g + 5)
            g_hat_all[st_pos] = np.einsum("cpk,km->cpm", g_t1, E_13_17) + np.einsum("cpk,km->cpm", g_t2, E_gp5_17)

            h_t1 = np.einsum("ci,cpj,ijk->cpk", aL_sq_b10, fpp_b7, M_10_7)  # deg 17
            h_t2_raw = np.einsum("ci,cpj,ijk->cpk", two_aLb_b10, gp_bgm1, M_10_gm1)  # deg (deg_g + 9)
            h_t2 = h_t2_raw if deg_g == 8 else np.einsum("cpk,km->cpm", h_t2_raw, E_gp9_17)
            h_t3_raw = np.einsum("ci,cpj,ijk->cpk", beta_sq_b10, h_bh, M_10_h)  # deg (deg_h + 10)
            h_t3 = h_t3_raw if deg_h == 7 else np.einsum("cpk,km->cpm", h_t3_raw, E_hp10_17)
            # Second transverse map derivative term: (mu/L)*f' + rho*g_n (nonzero when adjacent side is curved)
            h_t4 = np.einsum("cpk,km->cpm", np.einsum("ci,cpj,ijk->cpk", mu_over_L_b1, fp_b8, M_1_8), E_9_17)
            h_t5 = np.einsum("cpk,km->cpm", np.einsum("ci,cpj,ijk->cpk", rho_b1, g_bg, M_1_g), E_gp1_17)
            h_hat_all[st_pos] = h_t1 + h_t2 + h_t3 + h_t4 + h_t5

        # ---- Curved boundary edges: exact corner C4 pullback + optional midpoint/trisection DOFs ----
        if len(cv_pos) > 0:
            n_cv = len(cv_pos)
            f_d_cv = np.zeros((n_cv, n_bnd_dofs, 10), dtype=np.float64)
            g_d_cv = np.zeros((n_cv, n_bnd_dofs, deg_g + 1), dtype=np.float64)
            h_d_cv = np.zeros((n_cv, n_bnd_dofs, deg_h + 1), dtype=np.float64)

            for end_idx, v_corner in enumerate((va, vb)):
                v_base = 15 * v_corner
                V_v = V_ref_v[cv_pos, v_corner]  # (n_cv, 15_ref, 15_phys)
                for k in range(5):
                    r_idx = _C4_EXP_TO_IDX[(k, 0) if is_horiz else (0, k)]
                    f_d_cv[:, v_base : v_base + 15, 5 * end_idx + k] = V_v[:, r_idx, :]
                for k in range(4):
                    r_idx = _C4_EXP_TO_IDX[(k, 1) if is_horiz else (1, k)]
                    g_d_cv[:, v_base : v_base + 15, 4 * end_idx + k] = V_v[:, r_idx, :]
                for k in range(3):
                    r_idx = _C4_EXP_TO_IDX[(k, 2) if is_horiz else (2, k)]
                    h_d_cv[:, v_base : v_base + 15, 3 * end_idx + k] = V_v[:, r_idx, :]

            f_cv_b9 = np.einsum("cpr,rm->cpm", f_d_cv, C_p9)  # (n_cv, n_bnd, 10)
            fp_cv_b8 = np.einsum("cpm,mk->cpk", f_cv_b9, D9)  # (n_cv, n_bnd, 9)
            fpp_cv_b7 = np.einsum("cpm,mk->cpk", f_cv_b9, D9_2)  # (n_cv, n_bnd, 8)

            if with_edge_dofs:
                assert geometry_map is not None
                e_base = 60 + 3 * le
                # Reference points along va -> vb at s = 0.5, 1/3, 2/3
                va_ref = mesh.ref_cell.vertices[va]
                vb_ref = mesh.ref_cell.vertices[vb]
                s_eval = np.array([0.5, 1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
                ref_q = (1.0 - s_eval[:, None]) * va_ref[None, :] + s_eval[:, None] * vb_ref[None, :]
                geom_q = geometry_map.evaluate(mesh, ref_q, cell_indices[cv_pos], compute_hess=True)
                chord_n = mesh.edge_normals[c2e[cv_pos, le]]  # (n_cv, 2)

                # Local axis indices in J: t_axis = 0 (xi) if horiz else 1 (eta), n_axis = 1 - t_axis
                t_ax = 0 if is_horiz else 1
                n_ax = 1 - t_ax

                # 1. Midpoint s = 0.5 -> g_d_cv[:, :, 8]
                t_m = geom_q.J[:, 0, :, t_ax]  # (n_cv, 2)
                d_m = geom_q.J[:, 0, :, n_ax]
                t_m_sq = np.sum(t_m * t_m, axis=-1)
                t_m_unit = t_m / np.sqrt(t_m_sq)[:, None]
                n_m_cand = np.stack([t_m_unit[:, 1], -t_m_unit[:, 0]], axis=-1)
                n_m = np.where(np.sum(n_m_cand * chord_n, axis=-1, keepdims=True) >= 0.0, n_m_cand, -n_m_cand)
                alpha_t_m = np.sum(d_m * t_m, axis=-1) / t_m_sq
                alpha_n_m = np.sum(d_m * n_m, axis=-1)

                b8_mid = _eval_1d_bernstein_d3(np.array([0.5]), 8, 0)[0][0]  # (9,)
                fp_mid = np.einsum("cpm,m->cp", fp_cv_b8, b8_mid)
                g_d_cv[:, :, 8] = alpha_t_m[:, None] * fp_mid
                g_d_cv[:, e_base + 1, 8] += alpha_n_m

            g_cv_bg = np.einsum("cpr,rm->cpm", g_d_cv, C_g)  # (n_cv, n_bnd, deg_g + 1)

            if with_edge_dofs:
                assert geom_q.H_F is not None
                gp_cv_bgm1 = np.einsum("cpm,mk->cpk", g_cv_bg, Dg1)  # (n_cv, n_bnd, deg_g)
                s_tri = np.array([1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
                b8_tri = _eval_1d_bernstein_d3(s_tri, 8, 0)[0]  # (2, 9)
                b7_tri = _eval_1d_bernstein_d3(s_tri, 7, 0)[0]  # (2, 8)
                bg_tri = _eval_1d_bernstein_d3(s_tri, deg_g, 0)[0]  # (2, deg_g + 1)
                bgm1_tri = _eval_1d_bernstein_d3(s_tri, deg_g - 1, 0)[0]  # (2, deg_g)

                for qi, (slot_local, h_slot) in enumerate(((0 if same_dir else 2, 6), (2 if same_dir else 0, 7))):
                    q_idx = qi + 1  # index in geom_q (0 was 0.5, 1 is 1/3, 2 is 2/3)
                    J_q = geom_q.J[:, q_idx]  # (n_cv, 2, 2)
                    J_inv_q = geom_q.J_inv[:, q_idx]  # (n_cv, 2, 2)
                    H_q = geom_q.H_F[:, q_idx]  # (n_cv, 2_phys, 2_ref, 2_ref)
                    t_q = J_q[:, :, t_ax]
                    d_q = J_q[:, :, n_ax]
                    tp_q = H_q[:, :, t_ax, t_ax]
                    dp_q = H_q[:, :, t_ax, n_ax]
                    d2_q = H_q[:, :, n_ax, n_ax]

                    t_q_sq = np.sum(t_q * t_q, axis=-1)
                    t_q_unit = t_q / np.sqrt(t_q_sq)[:, None]
                    n_q_cand = np.stack([t_q_unit[:, 1], -t_q_unit[:, 0]], axis=-1)
                    n_q = np.where(np.sum(n_q_cand * chord_n, axis=-1, keepdims=True) >= 0.0, n_q_cand, -n_q_cand)
                    alpha_t_q = np.sum(d_q * t_q, axis=-1) / t_q_sq
                    alpha_n_q = np.sum(d_q * n_q, axis=-1)

                    fp_q = np.einsum("cpm,m->cp", fp_cv_b8, b8_tri[qi])
                    fpp_q = np.einsum("cpm,m->cp", fpp_cv_b7, b7_tri[qi])
                    g_q = np.einsum("cpm,m->cp", g_cv_bg, bg_tri[qi])
                    gp_q = np.einsum("cpm,m->cp", gp_cv_bgm1, bgm1_tri[qi])

                    # Physical gradient at s_q: grad u = J^{-T} [du/dxi, du/deta]^T
                    grad_ref_q = np.empty((n_cv, n_bnd_dofs, 2), dtype=np.float64)
                    grad_ref_q[:, :, t_ax] = fp_q
                    grad_ref_q[:, :, n_ax] = g_q
                    grad_phys_q = np.einsum("cra,cpr->cpa", J_inv_q, grad_ref_q)

                    tHt = fpp_q - np.einsum("cpa,ca->cp", grad_phys_q, tp_q)
                    tHn = (gp_q - np.einsum("cpa,ca->cp", grad_phys_q, dp_q) - alpha_t_q[:, None] * tHt) / alpha_n_q[
                        :, None
                    ]
                    h_val_q = (
                        (alpha_t_q**2)[:, None] * tHt
                        + (2.0 * alpha_t_q * alpha_n_q)[:, None] * tHn
                        + np.einsum("cpa,ca->cp", grad_phys_q, d2_q)
                    )
                    h_d_cv[:, :, h_slot] = h_val_q
                    h_d_cv[:, e_base + slot_local, h_slot] += alpha_n_q**2

            h_cv_bh = np.einsum("cpr,rm->cpm", h_d_cv, C_h)
            f_hat_all[cv_pos] = np.einsum("cpm,mk->cpk", f_cv_b9, E_9_17)
            g_hat_all[cv_pos] = np.einsum("cpm,mk->cpk", g_cv_bg, E_g_17)
            h_hat_all[cv_pos] = np.einsum("cpm,mk->cpk", h_cv_bh, E_h_17)

        traces[side_name] = (f_hat_all, g_hat_all, h_hat_all)

    f_bot, g_bot, h_bot = traces["bot"]
    f_right, g_right, h_right = traces["right"]
    f_top, g_top, h_top = traces["top"]
    f_left, g_left, h_left = traces["left"]

    C_corner = _coons_gordon_c2_corner_matrix(f_bot, g_bot, h_bot, f_top, g_top, h_top)
    W_bnd = (
        H5_in_B17[0][None, None, :, None] * f_left[:, :, None, :]
        + H5_in_B17[1][None, None, :, None] * g_left[:, :, None, :]
        + H5_in_B17[2][None, None, :, None] * h_left[:, :, None, :]
        + H5_in_B17[3][None, None, :, None] * f_right[:, :, None, :]
        + H5_in_B17[4][None, None, :, None] * g_right[:, :, None, :]
        + H5_in_B17[5][None, None, :, None] * h_right[:, :, None, :]
        + f_bot[:, :, :, None] * H5_in_B17[0][None, None, None, :]
        + g_bot[:, :, :, None] * H5_in_B17[1][None, None, None, :]
        + h_bot[:, :, :, None] * H5_in_B17[2][None, None, None, :]
        + f_top[:, :, :, None] * H5_in_B17[3][None, None, None, :]
        + g_top[:, :, :, None] * H5_in_B17[4][None, None, None, :]
        + h_top[:, :, :, None] * H5_in_B17[5][None, None, None, :]
        - np.einsum("cpab,am,bn->cpmn", C_corner, H5_in_B17, H5_in_B17)
    ).reshape(n_c, n_bnd_dofs, 324)

    if not with_interior_bubbles:
        return W_bnd

    # Degree-elevate the 16 C2-vanishing Q9 bubbles to B17 x B17 and nodalize identically
    _, _, W_bub = _kv_q9_interior_nodalization()
    E_9_17_bub = E_9_17[3:7, :]  # (4, 18)
    bub_ten_17 = np.array(
        [np.outer(E_9_17_bub[i], E_9_17_bub[j]).ravel() for j in range(4) for i in range(4)], dtype=np.float64
    )  # (16, 324)
    bub_nodal_17 = W_bub @ bub_ten_17  # (16, 324)

    pts_int = np.asarray(_kv_q9_interior_ref_coords(), dtype=np.float64)
    b1_17 = _eval_1d_bernstein_d3(pts_int[:, 0], 17, 0)[0]  # (16, 18)
    b2_17 = _eval_1d_bernstein_d3(pts_int[:, 1], 17, 0)[0]  # (16, 18)
    B17_int = (b1_17[:, :, None] * b2_17[:, None, :]).reshape(16, 324)

    M_full = np.zeros((n_c, n_phys, 324), dtype=np.float64)
    M_full[:, n_bnd_dofs:, :] = bub_nodal_17[None, :, :]
    eval_bnd = np.einsum("cpj,aj->cpa", W_bnd, B17_int)  # (N_c, n_bnd_dofs, 16)
    M_full[:, :n_bnd_dofs, :] = W_bnd - np.einsum("cpa,aj->cpj", eval_bnd, bub_nodal_17)
    return M_full


class _BaseCurvedC2Quad(_BaseBilinearC2Quad):
    """Base class for curved C2-compatible quadrilaterals on BernadouCurvedMap (degree=5 -> B17 x B17)."""

    ref_deg = 17
    geo_degree = 5
    uses_geometry_map_in_transform = True
    supported_curved_degrees = (5,)
    default_quad_order = 26

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _c2_quad_curved_M(
            mesh,
            cell_indices,
            geometry_map=geometry_map,
            with_edge_dofs=self.with_edge_dofs,
            with_interior_bubbles=self.with_interior_bubbles,
        )


class CurvedC2Quad60(_BaseCurvedC2Quad):
    """Curved C2-compatible 60-DOF quadrilateral in B17 x B17 for BernadouCurvedMap (degree=5)."""

    name = "CurvedC2Q60"
    straight_companion = C2Quad60
    degree = 5
    with_edge_dofs = False
    with_interior_bubbles = False
    dof_layout = C2Quad60.dof_layout


class CurvedC2Quad72(_BaseCurvedC2Quad):
    """Curved C2-compatible 72-DOF quadrilateral in B17 x B17 for BernadouCurvedMap (degree=5)."""

    name = "CurvedC2Q72"
    straight_companion = C2Quad72
    degree = 5
    with_edge_dofs = True
    with_interior_bubbles = False
    dof_layout = C2Quad72.dof_layout


class CurvedKaplVitrihQ9(_BaseCurvedC2Quad):
    """Curved C2-compatible 88-DOF Kapl-Vitrih Q9 quadrilateral in B17 x B17 for BernadouCurvedMap (degree=5)."""

    name = "CurvedKVQ9"
    straight_companion = KaplVitrihQ9
    degree = 9
    with_edge_dofs = True
    with_interior_bubbles = True
    dof_layout = KaplVitrihQ9.dof_layout


# ---------------------------------------------------------------------------
# Lai-Schumaker C2 Septic 4-Subtriangle Diagonal-Split Macro-Quad (C2FVS, 65 DOFs)
# ---------------------------------------------------------------------------

_C2FVS_DEG: int = 7
_C2FVS_BERN_TRIPLES: tuple[tuple[int, int, int], ...] = tuple(
    (i, _C2FVS_DEG - k - i, k) for k in range(_C2FVS_DEG + 1) for i in range(_C2FVS_DEG - k, -1, -1)
)
_C2FVS_TRIPLE_IDX: dict[tuple[int, int, int], int] = {t: idx for idx, t in enumerate(_C2FVS_BERN_TRIPLES)}
_C2FVS_BERN_MULT: tuple[float, ...] = tuple(
    float(math.factorial(_C2FVS_DEG) // (math.factorial(i) * math.factorial(j) * math.factorial(k)))
    for i, j, k in _C2FVS_BERN_TRIPLES
)

_C2FVS_DERIV_ORDERS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
)

_C2FVS_INTERIOR_REF_COORDS: tuple[tuple[float, float], ...] = (
    # Diagonal intersection O
    (0.5, 0.5),
    # Inner half-diagonal ring (t = 0.25 toward v0, v1, v2, v3)
    (0.375, 0.375),
    (0.625, 0.375),
    (0.625, 0.625),
    (0.375, 0.625),
    # Outer half-diagonal ring (t = 0.55 toward v0, v1, v2, v3)
    (0.225, 0.225),
    (0.775, 0.225),
    (0.775, 0.775),
    (0.225, 0.775),
    # Four subtriangle interior nodes (barycentric (0.25, 0.25, 0.50) in T0..T3)
    (0.50, 0.25),
    (0.75, 0.50),
    (0.50, 0.75),
    (0.25, 0.50),
)


@lru_cache(maxsize=8)
def _bernstein_tri_tables(deg: int) -> tuple[IntArray, FloatArray]:
    """Return cached `(n_b, 3)` index array and `(n_b,)` trinomial multipliers for triangle Bernstein basis."""
    triples = [(i, deg - k - i, k) for k in range(deg + 1) for i in range(deg - k, -1, -1)]
    fact_d = math.factorial(deg)
    mult = np.array(
        [fact_d / (math.factorial(i) * math.factorial(j) * math.factorial(k)) for i, j, k in triples], dtype=np.float64
    )
    return np.asarray(triples, dtype=np.int64), mult


def _eval_septic_bernstein_subtri(
    l0: FloatArray, l1: FloatArray, l2: FloatArray, dl_dxi: FloatArray, max_deriv: int
) -> tuple[FloatArray, FloatArray | None, FloatArray | None, FloatArray | None]:
    """Evaluate all 36 degree-7 Bernstein polynomials and (xi, eta) derivatives up to order 3."""
    n_q = l0.shape[0]
    D = _C2FVS_DEG
    p0 = np.empty((D + 1, n_q), dtype=np.float64)
    p1 = np.empty((D + 1, n_q), dtype=np.float64)
    p2 = np.empty((D + 1, n_q), dtype=np.float64)
    p0[0] = 1.0
    p1[0] = 1.0
    p2[0] = 1.0
    for r in range(1, D + 1):
        p0[r] = p0[r - 1] * l0
        p1[r] = p1[r - 1] * l1
        p2[r] = p2[r - 1] * l2

    vals = np.empty((n_q, 36), dtype=np.float64)
    for idx, ((i, j, k), mult) in enumerate(zip(_C2FVS_BERN_TRIPLES, _C2FVS_BERN_MULT)):
        vals[:, idx] = mult * p0[i] * p1[j] * p2[k]

    grads = None
    hess = None
    d3 = None

    if max_deriv >= 1:
        # dB^7_{i,j,k} / dl_r = 7 * B^6_{i - delta_r0, ...}
        dB_dl = np.zeros((n_q, 36, 3), dtype=np.float64)
        f6 = float(math.factorial(6))
        for idx, (i, j, k) in enumerate(_C2FVS_BERN_TRIPLES):
            if i >= 1:
                m = 7.0 * (f6 / (math.factorial(i - 1) * math.factorial(j) * math.factorial(k)))
                dB_dl[:, idx, 0] = m * p0[i - 1] * p1[j] * p2[k]
            if j >= 1:
                m = 7.0 * (f6 / (math.factorial(i) * math.factorial(j - 1) * math.factorial(k)))
                dB_dl[:, idx, 1] = m * p0[i] * p1[j - 1] * p2[k]
            if k >= 1:
                m = 7.0 * (f6 / (math.factorial(i) * math.factorial(j) * math.factorial(k - 1)))
                dB_dl[:, idx, 2] = m * p0[i] * p1[j] * p2[k - 1]
        grads = np.einsum("qir,ra->qia", dB_dl, dl_dxi)

    if max_deriv >= 2:
        d2B_dl = np.zeros((n_q, 36, 3, 3), dtype=np.float64)
        f5 = float(math.factorial(5))
        for idx, (i, j, k) in enumerate(_C2FVS_BERN_TRIPLES):
            ijk = (i, j, k)
            for r in range(3):
                for s in range(r, 3):
                    ni = ijk[0] - (1 if r == 0 else 0) - (1 if s == 0 else 0)
                    nj = ijk[1] - (1 if r == 1 else 0) - (1 if s == 1 else 0)
                    nk = ijk[2] - (1 if r == 2 else 0) - (1 if s == 2 else 0)
                    if ni >= 0 and nj >= 0 and nk >= 0:
                        m = 42.0 * (f5 / (math.factorial(ni) * math.factorial(nj) * math.factorial(nk)))
                        val_rs = m * p0[ni] * p1[nj] * p2[nk]
                        d2B_dl[:, idx, r, s] = val_rs
                        if r != s:
                            d2B_dl[:, idx, s, r] = val_rs
        hess = np.einsum("qirs,ra,sb->qiab", d2B_dl, dl_dxi, dl_dxi)

    if max_deriv >= 3:
        d3B_dl = np.zeros((n_q, 36, 3, 3, 3), dtype=np.float64)
        f4 = float(math.factorial(4))
        for idx, (i, j, k) in enumerate(_C2FVS_BERN_TRIPLES):
            ijk = (i, j, k)
            for r in range(3):
                for s in range(r, 3):
                    for t in range(s, 3):
                        ni = ijk[0] - (1 if r == 0 else 0) - (1 if s == 0 else 0) - (1 if t == 0 else 0)
                        nj = ijk[1] - (1 if r == 1 else 0) - (1 if s == 1 else 0) - (1 if t == 1 else 0)
                        nk = ijk[2] - (1 if r == 2 else 0) - (1 if s == 2 else 0) - (1 if t == 2 else 0)
                        if ni >= 0 and nj >= 0 and nk >= 0:
                            m = 210.0 * (f4 / (math.factorial(ni) * math.factorial(nj) * math.factorial(nk)))
                            val_rst = m * p0[ni] * p1[nj] * p2[nk]
                            for a, b, c in {(r, s, t), (r, t, s), (s, r, t), (s, t, r), (t, r, s), (t, s, r)}:
                                d3B_dl[:, idx, a, b, c] = val_rst
        d3 = np.einsum("qirst,ra,sb,tc->qiabc", d3B_dl, dl_dxi, dl_dxi, dl_dxi)

    return vals, grads, hess, d3


def _eval_septic_bernstein_pt_phys(
    l0: float, l1: float, l2: float, dl_dx: FloatArray, max_ord: int
) -> tuple[FloatArray, FloatArray | None, FloatArray | None, FloatArray | None]:
    """Evaluate single-point degree-7 Bernstein values and physical (x, y) derivatives up to `max_ord`."""
    v, g, h, d3 = _eval_septic_bernstein_subtri(
        np.array([l0], dtype=np.float64),
        np.array([l1], dtype=np.float64),
        np.array([l2], dtype=np.float64),
        dl_dx,
        max_ord,
    )
    return (v[0], None if g is None else g[0], None if h is None else h[0], None if d3 is None else d3[0])


def _c2fvs_quad_M(mesh: Mesh, cell_indices: IntArray) -> FloatArray:
    """Build exact `(N_c, 65, 144)` Bernstein-Bezier transform matrix for Lai-Schumaker C2FVS septic macro-quad.

    Each strictly convex quadrilateral is split by its two diagonals intersecting at
    `O = (1 - alpha) v0 + alpha v2 = (1 - beta) v1 + beta v3` into 4 affine subtriangles.
    The 65-dimensional superspline space `S_7^{2,3}(Q_diag)` (C2 across internal diagonals,
    C3 at the 4 quad vertices) is constructed directly in the 144 subtriangle degree-7
    Bernstein-Bezier ordinates via exact Farin smoothness relations, yielding scale-invariant
    conditioning and exact P7 reproduction.
    """
    cells = mesh.cells[cell_indices]
    X = mesh.points[cells]  # (N_c, 4, 2)
    diag_o, alpha_all, beta_all = quad_diagonal_intersections(mesh.points, cells)
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 4)
    n_glob_all = mesh.edge_normals[c2e]  # (N_c, 4, 2)

    D = _C2FVS_DEG
    t_idx = _C2FVS_TRIPLE_IDX
    M_out = np.empty((n_c, 65, 144), dtype=np.float64)

    for c in range(n_c):
        Vc = X[c]  # (4, 2)
        Oc = diag_o[c]  # (2,)
        alpha = float(alpha_all[c])
        beta = float(beta_all[c])
        d02 = Vc[2] - Vc[0]
        d13 = Vc[3] - Vc[1]
        area = 0.5 * abs(float(d02[0] * d13[1] - d02[1] * d13[0]))
        h_char = math.sqrt(area)

        # Per-subtriangle constant barycentric gradients dl_i / dx_a of shape (3, 2)
        dl_dx_all = []
        for m in range(4):
            va, vb = Vc[m], Vc[(m + 1) % 4]
            T_mat = np.array([[va[0], vb[0], Oc[0]], [va[1], vb[1], Oc[1]], [1.0, 1.0, 1.0]], dtype=np.float64)
            dl_dx_all.append(np.linalg.inv(T_mat)[:, :2])

        # Exact Farin C0, C1, C2 smoothness equations across the 4 half-diagonals + 4 C3 vertex equations:
        # Along half-diagonal m (v_m -> O), shared by subtri m and subtri mp = (m - 1) % 4:
        # O = wc * v_{m+1} + wp * v_{m-1}.
        w_pairs = ((1.0 - beta, beta), (alpha, 1.0 - alpha), (beta, 1.0 - beta), (1.0 - alpha, alpha))
        S = np.zeros((88, 144), dtype=np.float64)
        r_ptr = 0
        for m in range(4):
            mp = (m - 1) % 4
            wc, wp = w_pairs[m]
            base_m = 36 * m
            base_mp = 36 * mp
            # C0 (8 eqs): c^(m)_{i,0,k} - c^(mp)_{0,i,k} = 0
            for k in range(D + 1):
                i = D - k
                S[r_ptr, base_m + t_idx[(i, 0, k)]] = 1.0
                S[r_ptr, base_mp + t_idx[(0, i, k)]] = -1.0
                r_ptr += 1
            # C1 (7 eqs): wc * c^(m)_{i,1,k} + wp * c^(mp)_{1,i,k} - c^(m)_{i,0,k+1} = 0
            for k in range(D):
                i = D - 1 - k
                S[r_ptr, base_m + t_idx[(i, 1, k)]] = wc
                S[r_ptr, base_mp + t_idx[(1, i, k)]] = wp
                S[r_ptr, base_m + t_idx[(i, 0, k + 1)]] = -1.0
                r_ptr += 1
            # C2 (6 eqs): wp^2 c^(mp)_{2,i,k} - wc^2 c^(m)_{i,2,k} + 2 wc c^(m)_{i,1,k+1} - c^(m)_{i,0,k+2} = 0
            for k in range(D - 1):
                i = D - 2 - k
                S[r_ptr, base_mp + t_idx[(2, i, k)]] = wp * wp
                S[r_ptr, base_m + t_idx[(i, 2, k)]] = -wc * wc
                S[r_ptr, base_m + t_idx[(i, 1, k + 1)]] = 2.0 * wc
                S[r_ptr, base_m + t_idx[(i, 0, k + 2)]] = -1.0
                r_ptr += 1
            # C3 at vertex v_m (1 eq, i = 4, k = 0)
            S[r_ptr, base_mp + t_idx[(3, D - 3, 0)]] = wp**3
            S[r_ptr, base_m + t_idx[(D - 3, 3, 0)]] = wc**3
            S[r_ptr, base_m + t_idx[(D - 3, 2, 1)]] = -3.0 * wc * wc
            S[r_ptr, base_m + t_idx[(D - 3, 1, 2)]] = 3.0 * wc
            S[r_ptr, base_m + t_idx[(D - 3, 0, 3)]] = -1.0
            r_ptr += 1

        # Orthonormal basis Z (144, 65) of S_7^{2,3}(Q_diag)
        _, _, Vt = np.linalg.svd(S, full_matrices=True)
        Z = Vt[79:, :].T  # (144, 65)

        # Build scaled 65 x 144 physical DOF functional matrix
        F_mat = np.zeros((65, 144), dtype=np.float64)
        scales = np.ones(65, dtype=np.float64)
        h1 = h_char
        h2 = h_char * h_char
        h3 = h2 * h_char

        # 0..39: 4 vertices x 10 C3 derivatives (u, ux, uy, uxx, uxy, uyy, uxxx, uxxy, uxyy, uyyy)
        for m in range(4):
            v0, g0, h0, d30 = _eval_septic_bernstein_pt_phys(1.0, 0.0, 0.0, dl_dx_all[m], 3)
            assert g0 is not None and h0 is not None and d30 is not None
            r0 = 10 * m
            c0, c1 = 36 * m, 36 * (m + 1)
            F_mat[r0 + 0, c0:c1] = v0
            F_mat[r0 + 1, c0:c1] = h1 * g0[:, 0]
            F_mat[r0 + 2, c0:c1] = h1 * g0[:, 1]
            F_mat[r0 + 3, c0:c1] = h2 * h0[:, 0, 0]
            F_mat[r0 + 4, c0:c1] = h2 * h0[:, 0, 1]
            F_mat[r0 + 5, c0:c1] = h2 * h0[:, 1, 1]
            F_mat[r0 + 6, c0:c1] = h3 * d30[:, 0, 0, 0]
            F_mat[r0 + 7, c0:c1] = h3 * d30[:, 0, 0, 1]
            F_mat[r0 + 8, c0:c1] = h3 * d30[:, 0, 1, 1]
            F_mat[r0 + 9, c0:c1] = h3 * d30[:, 1, 1, 1]
            scales[r0 + 1 : r0 + 3] = h1
            scales[r0 + 3 : r0 + 6] = h2
            scales[r0 + 6 : r0 + 10] = h3

        # 40..51: 4 edges x 3 ("d2n_1/3", "dn", "d2n_2/3") along global shared edge normal n_glob
        for m in range(4):
            nx, ny = float(n_glob_all[c, m, 0]), float(n_glob_all[c, m, 1])
            r0 = 40 + 3 * m
            c0, c1 = 36 * m, 36 * (m + 1)
            # slot 0: d2n at s = 1/3 -> (l0=2/3, l1=1/3, l2=0)
            _, _, h_13, _ = _eval_septic_bernstein_pt_phys(2.0 / 3.0, 1.0 / 3.0, 0.0, dl_dx_all[m], 2)
            assert h_13 is not None
            F_mat[r0 + 0, c0:c1] = h2 * (
                nx * nx * h_13[:, 0, 0] + 2.0 * nx * ny * h_13[:, 0, 1] + ny * ny * h_13[:, 1, 1]
            )
            scales[r0 + 0] = h2
            # slot 1: dn at s = 1/2 -> (l0=1/2, l1=1/2, l2=0)
            _, g_12, _, _ = _eval_septic_bernstein_pt_phys(0.5, 0.5, 0.0, dl_dx_all[m], 1)
            assert g_12 is not None
            F_mat[r0 + 1, c0:c1] = h1 * (nx * g_12[:, 0] + ny * g_12[:, 1])
            scales[r0 + 1] = h1
            # slot 2: d2n at s = 2/3 -> (l0=1/3, l1=2/3, l2=0)
            _, _, h_23, _ = _eval_septic_bernstein_pt_phys(1.0 / 3.0, 2.0 / 3.0, 0.0, dl_dx_all[m], 2)
            assert h_23 is not None
            F_mat[r0 + 2, c0:c1] = h2 * (
                nx * nx * h_23[:, 0, 0] + 2.0 * nx * ny * h_23[:, 0, 1] + ny * ny * h_23[:, 1, 1]
            )
            scales[r0 + 2] = h2

        # 52..64: 13 interior nodal DOFs (O + 4 inner diag + 4 outer diag + 4 subtriangle nodes)
        vO, _, _, _ = _eval_septic_bernstein_pt_phys(0.0, 0.0, 1.0, dl_dx_all[0], 0)
        F_mat[52, 0:36] = vO
        for m in range(4):
            c0, c1 = 36 * m, 36 * (m + 1)
            v_in, _, _, _ = _eval_septic_bernstein_pt_phys(0.25, 0.0, 0.75, dl_dx_all[m], 0)
            v_out, _, _, _ = _eval_septic_bernstein_pt_phys(0.55, 0.0, 0.45, dl_dx_all[m], 0)
            v_sub, _, _, _ = _eval_septic_bernstein_pt_phys(0.25, 0.25, 0.50, dl_dx_all[m], 0)
            F_mat[53 + m, c0:c1] = v_in
            F_mat[57 + m, c0:c1] = v_out
            F_mat[61 + m, c0:c1] = v_sub

        # Solve (F_mat @ Z) @ C_z = diag(scales) -> B_coeffs = Z @ C_z -> M_c = B_coeffs.T
        D_sys = F_mat @ Z  # (65, 65)
        C_z = np.linalg.solve(D_sys, np.diag(scales))  # (65, 65)
        M_out[c] = (Z @ C_z).T

    return M_out


class C2FVSQuad(FiniteElement):
    """Lai-Schumaker 65-DOF C2 septic 4-subtriangle diagonal-split macro-quadrilateral (S_7^{2,3}(Q_diag))."""

    name = "C2FVS"
    reference_cell = REFERENCE_QUAD
    degree = 7
    default_quad_order = 14
    max_supported_deriv = 3
    continuity_order = 2
    supported_curved_degrees = ()
    is_macro = True
    macro_mode = "quad_diag"
    dof_layout = DofLayout(
        vertex_dofs=_C3_VERTEX_DOFS,
        edge_dofs=_CT3_EDGE_DOFS,
        cell_dofs=("u_center",) + tuple(f"u_int{i}" for i in range(1, 13)),
        edge_dof_s=_CT3_EDGE_S,
        cell_dof_ref_coords=_C2FVS_INTERIOR_REF_COORDS,
    )

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        sids = classify_quad_diag_subtriangles(pts) if subcell_ids is None else np.asarray(subcell_ids, dtype=np.int64)
        n_q = pts.shape[0]
        vals = np.zeros((n_q, 144), dtype=np.float64)
        grads = np.zeros((n_q, 144, 2), dtype=np.float64) if max_deriv >= 1 else None
        hess = np.zeros((n_q, 144, 2, 2), dtype=np.float64) if max_deriv >= 2 else None
        d3 = np.zeros((n_q, 144, 2, 2, 2), dtype=np.float64) if max_deriv >= 3 else None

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

            vm, gm, hm, d3m = _eval_septic_bernstein_subtri(l0, l1, l2, _FVS_DL_DXI[m], max_deriv)
            col0 = 36 * m
            vals[mask, col0 : col0 + 36] = vm
            if grads is not None and gm is not None:
                grads[mask, col0 : col0 + 36, :] = gm
            if hess is not None and hm is not None:
                hess[mask, col0 : col0 + 36, :, :] = hm
            if d3 is not None and d3m is not None:
                d3[mask, col0 : col0 + 36, :, :, :] = d3m

        return Tabulation(values=vals, grads=grads, hess=hess, d3=d3)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _c2fvs_quad_M(mesh, cell_indices)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        """Push forward C2FVS sub-triangle septics using exact per-subtriangle affine Jacobians (H_F = D3_F = 0)."""
        M = self.transform_matrix(mesh, cell_indices)  # (N_c, 65, 144)
        n_c = M.shape[0]
        n_q = tab.values.shape[0]

        val = np.einsum("ckj,qj->cqk", M, tab.values)
        if tab.grads is None and tab.hess is None and tab.d3 is None:
            return PhysicalBasis(values=val, grads=None, hess=None, d3=None)

        _, J_inv_sub = FVSDiagonalMap.subtriangle_jacobians(mesh, cell_indices)  # (N_c, 4, 2, 2)

        grad = np.zeros((n_c, n_q, 65, 2), dtype=np.float64) if tab.grads is not None else None
        hess = np.zeros((n_c, n_q, 65, 2, 2), dtype=np.float64) if tab.hess is not None else None
        d3 = np.zeros((n_c, n_q, 65, 2, 2, 2), dtype=np.float64) if tab.d3 is not None else None

        # Each block of 36 reference columns belongs strictly to affine sub-triangle m (H_F = D3_F = 0)
        for m in range(4):
            c0, c1 = 36 * m, 36 * (m + 1)
            Mm = M[:, :, c0:c1]  # (N_c, 65, 36)
            Jm_inv = J_inv_sub[:, m]  # (N_c, 2, 2)
            if grad is not None and tab.grads is not None:
                gm_ref = tab.grads[:, c0:c1, :]
                if np.any(gm_ref):
                    g_hat = np.einsum("ckj,qjp->cqkp", Mm, gm_ref, optimize=True)
                    grad += np.einsum("cpa,cqkp->cqka", Jm_inv, g_hat, optimize=True)
            if hess is not None and tab.hess is not None:
                hm_ref = tab.hess[:, c0:c1, :, :]
                if np.any(hm_ref):
                    h_hat = np.einsum("ckj,qjpr->cqkpr", Mm, hm_ref, optimize=True)
                    hess += np.einsum("cpa,crb,cqkpr->cqkab", Jm_inv, Jm_inv, h_hat, optimize=True)
            if d3 is not None and tab.d3 is not None:
                d3m_ref = tab.d3[:, c0:c1, :, :, :]
                if np.any(d3m_ref):
                    d3_hat = np.einsum("ckj,qjprs->cqkprs", Mm, d3m_ref, optimize=True)
                    d3 += np.einsum("cpa,crb,csg,cqkprs->cqkabg", Jm_inv, Jm_inv, Jm_inv, d3_hat, optimize=True)

        return PhysicalBasis(values=val, grads=grad, hess=hess, d3=d3)


# ---------------------------------------------------------------------------
# Kapl-Vitrih 2x2 C2 Biseptic B-Spline Macro-Quad (KVQ7 & CurvedKVQ7, 133 DOFs)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _de_casteljau_half_split(deg: int) -> FloatArray:
    """Return `(2, deg+1, deg+1)` de Casteljau matrices splitting degree-`deg` Bernstein on [0, 1] at 1/2."""
    n = deg + 1
    S = np.zeros((2, n, n), dtype=np.float64)
    # Using exact mpmath for machine-precision binomial splits:
    # Left half [0, 1/2]: c_L[k] = sum_{i=0}^k C(k, i) 2^{-k} c[i]
    # Right half [1/2, 1]: c_R[k] = sum_{j=0}^{deg-k} C(deg-k, j) 2^{-(deg-k)} c[k+j]
    with mp.workdps(60):
        half = mp.mpf("0.5")
        for k in range(n):
            scale_l = half**k
            for i in range(k + 1):
                S[0, k, i] = float(mp.binomial(k, i) * scale_l)
            m = deg - k
            scale_r = half**m
            for j in range(m + 1):
                S[1, k, k + j] = float(mp.binomial(m, j) * scale_r)
    return S


@lru_cache(maxsize=8)
def _spline_2seg_hermite_bernstein(
    p: int, r: int, n_left: int, n_right: int, interior_pts: tuple[tuple[int, int], ...] = ()
) -> FloatArray:
    """Return exact `(n_dofs, 2, p+1)` 2-segment Bernstein coeffs of S_p^r([0, 1/2, 1]) Hermite+interior basis.

    Segment 0 covers t in [0, 1/2] with u = 2*t; segment 1 covers t in [1/2, 1] with u = 2*t - 1.
    Derivatives at endpoints are with respect to global t in [0, 1].
    """
    n1 = p + 1
    n_tot = 2 * n1
    n_dofs = n_left + n_right + len(interior_pts)
    assert n_dofs + (r + 1) == n_tot, f"Expected {n_tot} equations, got {n_dofs} + {r + 1}"

    with mp.workdps(80):
        A = mp.matrix(n_tot, n_tot)
        row = 0
        # 1. Left endpoint t = 0 (seg 0, u = 0), d^k/dt^k = 2^k d^k/du^k
        for k in range(n_left):
            pref = mp.mpf(2**k) * mp.factorial(p) / mp.factorial(p - k)
            for j in range(k + 1):
                A[row, j] = pref * ((-1) ** (k - j)) * mp.binomial(k, j)
            row += 1
        # 2. Right endpoint t = 1 (seg 1, u = 1), d^k/dt^k = 2^k d^k/du^k
        for k in range(n_right):
            pref = mp.mpf(2**k) * mp.factorial(p) / mp.factorial(p - k)
            for j in range(k + 1):
                A[row, n1 + p - k + j] = pref * ((-1) ** (k - j)) * mp.binomial(k, j)
            row += 1
        # 3. Interior point evaluations at rational t = num / den
        for num, den in interior_pts:
            t = mp.mpf(num) / mp.mpf(den)
            if t <= mp.mpf("0.5"):
                u = 2 * t
                off = 0
            else:
                u = 2 * t - 1
                off = n1
            om = 1 - u
            for i in range(n1):
                A[row, off + i] = mp.binomial(p, i) * (u**i) * (om ** (p - i))
            row += 1
        # 4. Exact C^r smoothness at t = 1/2 (u0 = 1 vs u1 = 0)
        for k in range(r + 1):
            for j in range(k + 1):
                w = ((-1) ** (k - j)) * mp.binomial(k, j)
                A[row, p - k + j] = w
                A[row, n1 + j] = -w
            row += 1

        A_inv = A**-1
        out = np.zeros((n_dofs, 2, n1), dtype=np.float64)
        for d_i in range(n_dofs):
            for seg in range(2):
                for m in range(n1):
                    out[d_i, seg, m] = float(A_inv[seg * n1 + m, d_i])
    return out


@lru_cache(maxsize=1)
def _kvq7_interior_ref_coords() -> tuple[tuple[float, float], ...]:
    """Return 7x7 uniform interior nodal evaluation coordinates in (0, 1)^2 for KVQ7 / CurvedKVQ7."""
    pts_1d = [i / 8.0 for i in range(1, 8)]
    return tuple((x, y) for y in pts_1d for x in pts_1d)


@lru_cache(maxsize=4)
def _kvq7_1d_nodal_bubbles(target_deg: int) -> FloatArray:
    """Return `(7, 2, target_deg+1)` 1D nodal C2-vanishing bubbles in S_7^2([0, 1/2, 1]) elevated to `target_deg`."""
    # Exact 7 bubbles in S_7^2([0, 1/2, 1]) vanishing to order 2 at t=0 and t=1,
    # nodalized at t = 1/8, 2/8, ..., 7/8 (cond = 14.0).
    p = 7
    n1 = p + 1
    with mp.workdps(80):
        A = mp.matrix(16, 16)
        # Rows 0..6: point evaluations at t = 1/8..7/8
        for a in range(7):
            t = mp.mpf(a + 1) / mp.mpf(8)
            if t <= mp.mpf("0.5"):
                u = 2 * t
                off = 0
            else:
                u = 2 * t - 1
                off = n1
            om = 1 - u
            for i in range(n1):
                A[a, off + i] = mp.binomial(p, i) * (u**i) * (om ** (p - i))
        # Rows 7..9: vanish to order 2 at t = 0 -> c0 = c1 = c2 = 0
        A[7, 0] = 1
        A[8, 1] = 1
        A[9, 2] = 1
        # Rows 10..12: vanish to order 2 at t = 1 -> d5 = d6 = d7 = 0
        A[10, n1 + 5] = 1
        A[11, n1 + 6] = 1
        A[12, n1 + 7] = 1
        # Rows 13..15: C^2 smoothness across t = 1/2
        for k in range(3):
            for j in range(k + 1):
                w = ((-1) ** (k - j)) * mp.binomial(k, j)
                A[13 + k, p - k + j] = w
                A[13 + k, n1 + j] = -w
        A_inv = A**-1
        B7 = np.zeros((7, 2, n1), dtype=np.float64)
        for a in range(7):
            for seg in range(2):
                for m in range(n1):
                    B7[a, seg, m] = float(A_inv[seg * n1 + m, a])
    if target_deg == 7:
        return B7
    E = _bernstein_elev_matrix(7, target_deg)
    return np.einsum("asm,mr->asr", B7, E)


def _coons_gordon_c2_corner_matrix_2seg(
    f_bot: FloatArray, g_bot: FloatArray, h_bot: FloatArray, f_top: FloatArray, g_top: FloatArray, h_top: FloatArray
) -> FloatArray:
    """Extract `(N_c, N_phys, 6, 6)` corner tensor `[d_xi^a d_eta^b u_hat]` from 2-segment Bernstein edge traces."""
    _, n_c, n_phys, n1d = f_bot.shape
    d = n1d - 1
    d1 = 2.0 * float(d)
    d2 = 4.0 * float(d * (d - 1))
    C = np.empty((n_c, n_phys, 6, 6), dtype=np.float64)
    for col, arr in enumerate((f_bot, g_bot, h_bot, f_top, g_top, h_top)):
        # xi = 0 (seg 0, u = 0)
        C[:, :, 0, col] = arr[0, :, :, 0]
        C[:, :, 1, col] = d1 * (arr[0, :, :, 1] - arr[0, :, :, 0])
        C[:, :, 2, col] = d2 * (arr[0, :, :, 2] - 2.0 * arr[0, :, :, 1] + arr[0, :, :, 0])
        # xi = 1 (seg 1, u = 1)
        C[:, :, 3, col] = arr[1, :, :, d]
        C[:, :, 4, col] = d1 * (arr[1, :, :, d] - arr[1, :, :, d - 1])
        C[:, :, 5, col] = d2 * (arr[1, :, :, d] - 2.0 * arr[1, :, :, d - 1] + arr[1, :, :, d - 2])
    return C


def _kvq7_nodalize_2x2_bubbles(W_sub: FloatArray, ref_deg: int) -> FloatArray:
    """Attach the 49 nodalized 2x2 C2 interior bubbles to boundary Coons-Gordon tensor `W_sub`."""
    n_c, _, n_bnd, n1d, _ = W_sub.shape
    n_phys = n_bnd + 49
    B1d = _kvq7_1d_nodal_bubbles(ref_deg)  # (7, 2, n1d)

    # Precompute 1D Bernstein evaluations at t_a = (a+1)/8 on its owning half-segment
    seg_of = [0, 0, 0, 0, 1, 1, 1]
    u_of = [0.25, 0.5, 0.75, 1.0, 0.25, 0.5, 0.75]
    E1d = np.array([_eval_1d_bernstein_d3(np.array([u_a], dtype=np.float64), ref_deg, 0)[0][0] for u_a in u_of])

    # Evaluate W_bnd at all 49 interior nodes (x_i, y_j) in row-major order (y outer, x inner)
    eval_bnd = np.empty((n_c, n_bnd, 49), dtype=np.float64)
    for j in range(7):
        sy_j = seg_of[j]
        ey = E1d[j]
        for i in range(7):
            sx_i = seg_of[i]
            sid_ij = sx_i * 2 + sy_j
            eval_bnd[:, :, 7 * j + i] = np.einsum("cpmn,m,n->cp", W_sub[:, sid_ij], E1d[i], ey)

    W_full = np.empty((n_c, 4, n_phys, n1d, n1d), dtype=np.float64)
    for sx in range(2):
        for sy in range(2):
            sid = sx * 2 + sy
            # 49 tensor-product 2D nodal bubbles on sub-quad (sx, sy)
            bub_2d = (B1d[:, sx, None, :, None] * B1d[None, :, sy, None, :]).transpose(1, 0, 2, 3).reshape(49, n1d, n1d)
            W_full[:, sid, n_bnd:, :, :] = bub_2d[None, :, :, :]
            W_full[:, sid, :n_bnd, :, :] = W_sub[:, sid] - np.einsum("cpa,amn->cpmn", eval_bnd, bub_2d, optimize=True)

    return W_full.transpose(0, 2, 1, 3, 4).reshape(n_c, n_phys, 4 * n1d * n1d)


def _kvq7_bilinear_M(mesh: Mesh, cell_indices: IntArray) -> FloatArray:
    """Build exact `(N_c, 133, 256)` 2x2 piecewise-Bernstein Q7 transform matrix for KaplVitrihQ7 (`KVQ7`)."""
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]
    n_bnd = 84  # 60 C4 vertex + 24 PS12-style edge DOFs

    # Exact 2-segment 1D spline Hermite+interior interpolation tables:
    # f in S_7^4 (11 DOFs), g_n in S_6^3 (10 DOFs), h_nn in S_5^2 (9 DOFs)
    C_f = _spline_2seg_hermite_bernstein(7, 4, 5, 5, ((1, 2),))  # (11, 2, 8)
    C_g = _spline_2seg_hermite_bernstein(6, 3, 4, 4, ((1, 4), (3, 4)))  # (10, 2, 7)
    C_h = _spline_2seg_hermite_bernstein(5, 2, 3, 3, ((1, 4), (1, 2), (3, 4)))  # (9, 2, 6)

    D7 = _bernstein_deriv_matrix(7)  # (8, 7)
    D6 = _bernstein_deriv_matrix(6)  # (7, 6)
    D7_2 = D7 @ D6  # (8, 6)

    M_1_6 = _bernstein_mul_tensor(1, 6)  # deg 1 * deg 6 -> deg 7
    M_1_1 = _bernstein_mul_tensor(1, 1)  # deg 1 * deg 1 -> deg 2
    M_2_5 = _bernstein_mul_tensor(2, 5)  # deg 2 * deg 5 -> deg 7

    S1 = _de_casteljau_half_split(1)  # (2, 2, 2)
    S2 = _de_casteljau_half_split(2)  # (2, 3, 3)
    H5_global = _hermite_1d_bernstein(5, 3, 3)  # (6, 6)
    H5_seg = np.einsum("am,skm,kr->sar", H5_global, _de_casteljau_half_split(5), _bernstein_elev_matrix(5, 7))

    v0, v1, v2, v3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    side_specs = (
        ("bot", 0, 1, 0, True, v3 - v0, v2 - v1),
        ("right", 1, 2, 1, True, v1 - v0, v2 - v3),
        ("top", 3, 2, 2, False, v3 - v0, v2 - v1),
        ("left", 0, 3, 3, False, v1 - v0, v2 - v3),
    )

    traces: dict[str, tuple[FloatArray, FloatArray, FloatArray]] = {}
    for side_name, va, vb, le, same_dir, d_nu_0, d_nu_1 in side_specs:
        edge_vec = X[:, vb] - X[:, va]
        L_e = np.linalg.norm(edge_vec, axis=-1)
        tau_loc = edge_vec / L_e[:, None]
        n_glob = mesh.edge_normals[c2e[:, le]]

        alpha_b1 = np.stack([np.sum(d_nu_0 * tau_loc, axis=-1), np.sum(d_nu_1 * tau_loc, axis=-1)], axis=-1)
        beta_b1 = np.stack([np.sum(d_nu_0 * n_glob, axis=-1), np.sum(d_nu_1 * n_glob, axis=-1)], axis=-1)
        alpha_over_L = alpha_b1 / L_e[:, None]
        aL_sq_b2 = np.einsum("ci,cj,ijk->ck", alpha_over_L, alpha_over_L, M_1_1)
        two_aLb_b2 = 2.0 * np.einsum("ci,cj,ijk->ck", alpha_over_L, beta_b1, M_1_1)
        beta_sq_b2 = np.einsum("ci,cj,ijk->ck", beta_b1, beta_b1, M_1_1)

        # Restrict global linear/quadratic geometric factors to the 2 half-segments
        aL_seg = np.einsum("skm,cm->sck", S1, alpha_over_L)  # (2, N_c, 2)
        b_seg = np.einsum("skm,cm->sck", S1, beta_b1)  # (2, N_c, 2)
        aL2_seg = np.einsum("skm,cm->sck", S2, aL_sq_b2)  # (2, N_c, 3)
        ab2_seg = np.einsum("skm,cm->sck", S2, two_aLb_b2)  # (2, N_c, 3)
        b2_seg = np.einsum("skm,cm->sck", S2, beta_sq_b2)  # (2, N_c, 3)

        F_dofs = np.zeros((n_c, n_bnd, 11), dtype=np.float64)
        G_dofs = np.zeros((n_c, n_bnd, 10), dtype=np.float64)
        H_dofs = np.zeros((n_c, n_bnd, 9), dtype=np.float64)

        for end_idx, v_corner in enumerate((va, vb)):
            v_base = 15 * v_corner
            for k in range(5):
                w = _directional_jet_weights(edge_vec, n_glob, k, 0)
                off = v_base + _C4_ORDER_OFFSET[k]
                F_dofs[:, off : off + k + 1, 5 * end_idx + k] = w
            for k in range(4):
                w = _directional_jet_weights(edge_vec, n_glob, k, 1)
                off = v_base + _C4_ORDER_OFFSET[k + 1]
                G_dofs[:, off : off + k + 2, 4 * end_idx + k] = w
            for k in range(3):
                w = _directional_jet_weights(edge_vec, n_glob, k, 2)
                off = v_base + _C4_ORDER_OFFSET[k + 2]
                H_dofs[:, off : off + k + 3, 3 * end_idx + k] = w

        # Edge DOF layout: ("d2n_1/4", "dn_1/4", "u_1/2", "d2n_1/2", "dn_3/4", "d2n_3/4")
        e_base = 60 + 6 * le
        F_dofs[:, e_base + 2, 10] = 1.0  # u_1/2
        G_dofs[:, e_base + (1 if same_dir else 4), 8] = 1.0  # dn at s = 1/4
        G_dofs[:, e_base + (4 if same_dir else 1), 9] = 1.0  # dn at s = 3/4
        H_dofs[:, e_base + (0 if same_dir else 5), 6] = 1.0  # d2n at s = 1/4
        H_dofs[:, e_base + 3, 7] = 1.0  # d2n at s = 1/2
        H_dofs[:, e_base + (5 if same_dir else 0), 8] = 1.0  # d2n at s = 3/4

        f_seg = np.einsum("cpr,rsm->scpm", F_dofs, C_f)  # (2, N_c, 84, 8)
        g_seg = np.einsum("cpr,rsm->scpm", G_dofs, C_g)  # (2, N_c, 84, 7)
        h_seg = np.einsum("cpr,rsm->scpm", H_dofs, C_h)  # (2, N_c, 84, 6)

        # Global t-derivatives on each half-segment (d/dt = 2 d/du, d^2/dt^2 = 4 d^2/du^2)
        fp_seg = 2.0 * np.einsum("scpm,mk->scpk", f_seg, D7)  # deg 6
        fpp_seg = 4.0 * np.einsum("scpm,mk->scpk", f_seg, D7_2)  # deg 5
        gp_seg = 2.0 * np.einsum("scpm,mk->scpk", g_seg, D6)  # deg 5

        f_hat = f_seg
        g_hat = np.einsum("sci,scpj,ijk->scpk", aL_seg, fp_seg, M_1_6) + np.einsum(
            "sci,scpj,ijk->scpk", b_seg, g_seg, M_1_6
        )
        h_hat = (
            np.einsum("sci,scpj,ijk->scpk", aL2_seg, fpp_seg, M_2_5)
            + np.einsum("sci,scpj,ijk->scpk", ab2_seg, gp_seg, M_2_5)
            + np.einsum("sci,scpj,ijk->scpk", b2_seg, h_seg, M_2_5)
        )
        traces[side_name] = (f_hat, g_hat, h_hat)

    f_bot, g_bot, h_bot = traces["bot"]
    f_right, g_right, h_right = traces["right"]
    f_top, g_top, h_top = traces["top"]
    f_left, g_left, h_left = traces["left"]

    C_corner = _coons_gordon_c2_corner_matrix_2seg(f_bot, g_bot, h_bot, f_top, g_top, h_top)
    W_sub = np.empty((n_c, 4, n_bnd, 8, 8), dtype=np.float64)
    for sx in range(2):
        Hx = H5_seg[sx]
        for sy in range(2):
            Hy = H5_seg[sy]
            sid = sx * 2 + sy
            W_sub[:, sid] = (
                Hx[0][None, None, :, None] * f_left[sy, :, :, None, :]
                + Hx[1][None, None, :, None] * g_left[sy, :, :, None, :]
                + Hx[2][None, None, :, None] * h_left[sy, :, :, None, :]
                + Hx[3][None, None, :, None] * f_right[sy, :, :, None, :]
                + Hx[4][None, None, :, None] * g_right[sy, :, :, None, :]
                + Hx[5][None, None, :, None] * h_right[sy, :, :, None, :]
                + f_bot[sx, :, :, :, None] * Hy[0][None, None, None, :]
                + g_bot[sx, :, :, :, None] * Hy[1][None, None, None, :]
                + h_bot[sx, :, :, :, None] * Hy[2][None, None, None, :]
                + f_top[sx, :, :, :, None] * Hy[3][None, None, None, :]
                + g_top[sx, :, :, :, None] * Hy[4][None, None, None, :]
                + h_top[sx, :, :, :, None] * Hy[5][None, None, None, :]
                - np.einsum("cpab,am,bn->cpmn", C_corner, Hx, Hy)
            )

    return _kvq7_nodalize_2x2_bubbles(W_sub, ref_deg=7)


def _kvq7_curved_M(mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None) -> FloatArray:
    """Build exact `(N_c, 133, 1024)` 2x2 piecewise-Bernstein Q15 transform matrix for CurvedKVQ7."""
    X = mesh.points[mesh.cells[cell_indices]]
    n_c = X.shape[0]
    c2e = mesh.cell_to_edges[cell_indices]
    n_bnd = 84

    has_curved, curved_edge_mask, d_nu_b5, d2_nu_b1, V_ref_v = _quad_curved_c2_geom_terms(
        mesh, cell_indices, geometry_map, X
    )
    if not has_curved:
        M_q7 = _kvq7_bilinear_M(mesh, cell_indices).reshape(n_c, 133, 4, 8, 8)
        E_7_15 = _bernstein_elev_matrix(7, 15)
        return np.einsum("cpsij,im,jn->cpsmn", M_q7, E_7_15, E_7_15, optimize=True).reshape(n_c, 133, 4 * 256)

    assert geometry_map is not None and curved_edge_mask is not None and V_ref_v is not None

    C_f = _spline_2seg_hermite_bernstein(7, 4, 5, 5, ((1, 2),))  # (11, 2, 8)
    C_g = _spline_2seg_hermite_bernstein(6, 3, 4, 4, ((1, 4), (3, 4)))  # (10, 2, 7)
    C_h = _spline_2seg_hermite_bernstein(5, 2, 3, 3, ((1, 4), (1, 2), (3, 4)))  # (9, 2, 6)

    D7 = _bernstein_deriv_matrix(7)
    D6 = _bernstein_deriv_matrix(6)
    D7_2 = D7 @ D6

    M_5_6 = _bernstein_mul_tensor(5, 6)  # deg 5 * deg 6 -> deg 11
    M_5_5 = _bernstein_mul_tensor(5, 5)  # deg 5 * deg 5 -> deg 10
    M_10_5 = _bernstein_mul_tensor(10, 5)  # deg 10 * deg 5 -> deg 15
    M_1_6 = _bernstein_mul_tensor(1, 6)  # deg 1 * deg 6 -> deg 7

    E_5_15 = _bernstein_elev_matrix(5, 15)
    E_6_15 = _bernstein_elev_matrix(6, 15)
    E_7_15 = _bernstein_elev_matrix(7, 15)
    E_11_15 = _bernstein_elev_matrix(11, 15)

    S1 = _de_casteljau_half_split(1)
    S5 = _de_casteljau_half_split(5)
    S10 = _de_casteljau_half_split(10)
    H5_global = _hermite_1d_bernstein(5, 3, 3)
    H5_seg = np.einsum("am,skm,kr->sar", H5_global, S5, E_5_15)  # (2, 6, 16)

    # Precompute 1D Bernstein evaluations at u = 0.5 and u = 1.0 for curved-edge lifting
    b6_half = _eval_1d_bernstein_d3(np.array([0.5]), 6, 0)[0][0]
    b6_one = _eval_1d_bernstein_d3(np.array([1.0]), 6, 0)[0][0]
    b5_half = _eval_1d_bernstein_d3(np.array([0.5]), 5, 0)[0][0]
    b5_one = _eval_1d_bernstein_d3(np.array([1.0]), 5, 0)[0][0]

    side_specs = (
        ("bot", 0, 0, 1, 0, True, True),
        ("right", 1, 1, 2, 1, True, False),
        ("top", 2, 3, 2, 2, False, True),
        ("left", 3, 0, 3, 3, False, False),
    )

    traces: dict[str, tuple[FloatArray, FloatArray, FloatArray]] = {}
    for side_name, s_idx, va, vb, le, same_dir, is_horiz in side_specs:
        is_cv = curved_edge_mask[c2e[:, le]]
        st_pos = np.where(~is_cv)[0]
        cv_pos = np.where(is_cv)[0]

        f_hat_all = np.zeros((2, n_c, n_bnd, 16), dtype=np.float64)
        g_hat_all = np.zeros((2, n_c, n_bnd, 16), dtype=np.float64)
        h_hat_all = np.zeros((2, n_c, n_bnd, 16), dtype=np.float64)

        # ---- Straight edges (exact C2 continuity with adjacent KVQ7 / CurvedKVQ7) ----
        if len(st_pos) > 0:
            edge_vec = X[st_pos, vb] - X[st_pos, va]
            L_e = np.linalg.norm(edge_vec, axis=-1)
            tau_loc = edge_vec / L_e[:, None]
            n_glob = mesh.edge_normals[c2e[st_pos, le]]

            d_nu_s = d_nu_b5[s_idx, st_pos]  # (n_st, 6, 2)
            d2_nu_s = d2_nu_b1[s_idx, st_pos]  # (n_st, 2, 2)
            alpha_over_L_b5 = np.einsum("cka,ca->ck", d_nu_s, tau_loc) / L_e[:, None]
            beta_b5 = np.einsum("cka,ca->ck", d_nu_s, n_glob)
            mu_over_L_b1 = np.einsum("cka,ca->ck", d2_nu_s, tau_loc) / L_e[:, None]
            rho_b1 = np.einsum("cka,ca->ck", d2_nu_s, n_glob)

            aL_sq_b10 = np.einsum("ci,cj,ijk->ck", alpha_over_L_b5, alpha_over_L_b5, M_5_5)
            two_aLb_b10 = 2.0 * np.einsum("ci,cj,ijk->ck", alpha_over_L_b5, beta_b5, M_5_5)
            beta_sq_b10 = np.einsum("ci,cj,ijk->ck", beta_b5, beta_b5, M_5_5)

            # Split geometric factors to the 2 half-segments
            aL_seg = np.einsum("skm,cm->sck", S5, alpha_over_L_b5)
            b_seg = np.einsum("skm,cm->sck", S5, beta_b5)
            mu_seg = np.einsum("skm,cm->sck", S1, mu_over_L_b1)
            rho_seg = np.einsum("skm,cm->sck", S1, rho_b1)
            aL2_seg = np.einsum("skm,cm->sck", S10, aL_sq_b10)
            ab2_seg = np.einsum("skm,cm->sck", S10, two_aLb_b10)
            b2_seg = np.einsum("skm,cm->sck", S10, beta_sq_b10)

            n_st = len(st_pos)
            F_dofs = np.zeros((n_st, n_bnd, 11), dtype=np.float64)
            G_dofs = np.zeros((n_st, n_bnd, 10), dtype=np.float64)
            H_dofs = np.zeros((n_st, n_bnd, 9), dtype=np.float64)

            for end_idx, v_corner in enumerate((va, vb)):
                v_base = 15 * v_corner
                for k in range(5):
                    w = _directional_jet_weights(edge_vec, n_glob, k, 0)
                    off = v_base + _C4_ORDER_OFFSET[k]
                    F_dofs[:, off : off + k + 1, 5 * end_idx + k] = w
                for k in range(4):
                    w = _directional_jet_weights(edge_vec, n_glob, k, 1)
                    off = v_base + _C4_ORDER_OFFSET[k + 1]
                    G_dofs[:, off : off + k + 2, 4 * end_idx + k] = w
                for k in range(3):
                    w = _directional_jet_weights(edge_vec, n_glob, k, 2)
                    off = v_base + _C4_ORDER_OFFSET[k + 2]
                    H_dofs[:, off : off + k + 3, 3 * end_idx + k] = w

            e_base = 60 + 6 * le
            F_dofs[:, e_base + 2, 10] = 1.0
            G_dofs[:, e_base + (1 if same_dir else 4), 8] = 1.0
            G_dofs[:, e_base + (4 if same_dir else 1), 9] = 1.0
            H_dofs[:, e_base + (0 if same_dir else 5), 6] = 1.0
            H_dofs[:, e_base + 3, 7] = 1.0
            H_dofs[:, e_base + (5 if same_dir else 0), 8] = 1.0

            f_seg = np.einsum("cpr,rsm->scpm", F_dofs, C_f)  # deg 7
            g_seg = np.einsum("cpr,rsm->scpm", G_dofs, C_g)  # deg 6
            h_seg = np.einsum("cpr,rsm->scpm", H_dofs, C_h)  # deg 5

            fp_seg = 2.0 * np.einsum("scpm,mk->scpk", f_seg, D7)  # deg 6
            fpp_seg = 4.0 * np.einsum("scpm,mk->scpk", f_seg, D7_2)  # deg 5
            gp_seg = 2.0 * np.einsum("scpm,mk->scpk", g_seg, D6)  # deg 5

            f_hat_all[:, st_pos] = np.einsum("scpm,mk->scpk", f_seg, E_7_15)

            g_11 = np.einsum("sci,scpj,ijk->scpk", aL_seg, fp_seg, M_5_6) + np.einsum(
                "sci,scpj,ijk->scpk", b_seg, g_seg, M_5_6
            )
            g_hat_all[:, st_pos] = np.einsum("scpk,km->scpm", g_11, E_11_15)

            h_15 = (
                np.einsum("sci,scpj,ijk->scpk", aL2_seg, fpp_seg, M_10_5)
                + np.einsum("sci,scpj,ijk->scpk", ab2_seg, gp_seg, M_10_5)
                + np.einsum("sci,scpj,ijk->scpk", b2_seg, h_seg, M_10_5)
            )
            h_7 = np.einsum("sci,scpj,ijk->scpk", mu_seg, fp_seg, M_1_6) + np.einsum(
                "sci,scpj,ijk->scpk", rho_seg, g_seg, M_1_6
            )
            h_hat_all[:, st_pos] = h_15 + np.einsum("scpk,km->scpm", h_7, E_7_15)

        # ---- Curved boundary edges: exact corner C4 pullback + 6 edge DOFs at s = 1/4, 1/2, 3/4 ----
        if len(cv_pos) > 0:
            n_cv = len(cv_pos)
            f_d_cv = np.zeros((n_cv, n_bnd, 11), dtype=np.float64)
            g_d_cv = np.zeros((n_cv, n_bnd, 10), dtype=np.float64)
            h_d_cv = np.zeros((n_cv, n_bnd, 9), dtype=np.float64)

            for end_idx, v_corner in enumerate((va, vb)):
                v_base = 15 * v_corner
                V_v = V_ref_v[cv_pos, v_corner]
                for k in range(5):
                    r_idx = _C4_EXP_TO_IDX[(k, 0) if is_horiz else (0, k)]
                    f_d_cv[:, v_base : v_base + 15, 5 * end_idx + k] = V_v[:, r_idx, :]
                for k in range(4):
                    r_idx = _C4_EXP_TO_IDX[(k, 1) if is_horiz else (1, k)]
                    g_d_cv[:, v_base : v_base + 15, 4 * end_idx + k] = V_v[:, r_idx, :]
                for k in range(3):
                    r_idx = _C4_EXP_TO_IDX[(k, 2) if is_horiz else (2, k)]
                    h_d_cv[:, v_base : v_base + 15, 3 * end_idx + k] = V_v[:, r_idx, :]

            e_base = 60 + 6 * le
            f_d_cv[:, e_base + 2, 10] = 1.0  # u_1/2 directly on curved boundary

            f_cv_seg = np.einsum("cpr,rsm->scpm", f_d_cv, C_f)  # (2, n_cv, 84, 8)
            fp_cv_seg = 2.0 * np.einsum("scpm,mk->scpk", f_cv_seg, D7)  # deg 6
            fpp_cv_seg = 4.0 * np.einsum("scpm,mk->scpk", f_cv_seg, D7_2)  # deg 5

            va_ref = mesh.ref_cell.vertices[va]
            vb_ref = mesh.ref_cell.vertices[vb]
            s_eval = np.array([0.25, 0.5, 0.75], dtype=np.float64)
            ref_q = (1.0 - s_eval[:, None]) * va_ref[None, :] + s_eval[:, None] * vb_ref[None, :]
            geom_q = geometry_map.evaluate(mesh, ref_q, cell_indices[cv_pos], compute_hess=True)
            chord_n = mesh.edge_normals[c2e[cv_pos, le]]
            t_ax = 0 if is_horiz else 1
            n_ax = 1 - t_ax

            # 1. Lift dn_1/4 (q_idx=0) and dn_3/4 (q_idx=2)
            for q_idx, seg_q, g_slot, slot_local in ((0, 0, 8, 1 if same_dir else 4), (2, 1, 9, 4 if same_dir else 1)):
                t_q = geom_q.J[:, q_idx, :, t_ax]
                d_q = geom_q.J[:, q_idx, :, n_ax]
                t_q_sq = np.sum(t_q * t_q, axis=-1)
                t_q_unit = t_q / np.sqrt(t_q_sq)[:, None]
                n_q_cand = np.stack([t_q_unit[:, 1], -t_q_unit[:, 0]], axis=-1)
                n_q = np.where(np.sum(n_q_cand * chord_n, axis=-1, keepdims=True) >= 0.0, n_q_cand, -n_q_cand)
                alpha_t_q = np.sum(d_q * t_q, axis=-1) / t_q_sq
                alpha_n_q = np.sum(d_q * n_q, axis=-1)

                fp_q = np.einsum("cpm,m->cp", fp_cv_seg[seg_q], b6_half)
                g_d_cv[:, :, g_slot] = alpha_t_q[:, None] * fp_q
                g_d_cv[:, e_base + slot_local, g_slot] += alpha_n_q

            g_cv_seg = np.einsum("cpr,rsm->scpm", g_d_cv, C_g)  # deg 6
            gp_cv_seg = 2.0 * np.einsum("scpm,mk->scpk", g_cv_seg, D6)  # deg 5

            # 2. Lift d2n_1/4 (q_idx=0), d2n_1/2 (q_idx=1), d2n_3/4 (q_idx=2)
            assert geom_q.H_F is not None
            for q_idx, seg_q, b6_w, b5_w, h_slot, slot_local in (
                (0, 0, b6_half, b5_half, 6, 0 if same_dir else 5),
                (1, 0, b6_one, b5_one, 7, 3),
                (2, 1, b6_half, b5_half, 8, 5 if same_dir else 0),
            ):
                J_q = geom_q.J[:, q_idx]
                J_inv_q = geom_q.J_inv[:, q_idx]
                H_q = geom_q.H_F[:, q_idx]
                t_q = J_q[:, :, t_ax]
                d_q = J_q[:, :, n_ax]
                tp_q = H_q[:, :, t_ax, t_ax]
                dp_q = H_q[:, :, t_ax, n_ax]
                d2_q = H_q[:, :, n_ax, n_ax]

                t_q_sq = np.sum(t_q * t_q, axis=-1)
                t_q_unit = t_q / np.sqrt(t_q_sq)[:, None]
                n_q_cand = np.stack([t_q_unit[:, 1], -t_q_unit[:, 0]], axis=-1)
                n_q = np.where(np.sum(n_q_cand * chord_n, axis=-1, keepdims=True) >= 0.0, n_q_cand, -n_q_cand)
                alpha_t_q = np.sum(d_q * t_q, axis=-1) / t_q_sq
                alpha_n_q = np.sum(d_q * n_q, axis=-1)

                fp_q = np.einsum("cpm,m->cp", fp_cv_seg[seg_q], b6_w)
                fpp_q = np.einsum("cpm,m->cp", fpp_cv_seg[seg_q], b5_w)
                g_q = np.einsum("cpm,m->cp", g_cv_seg[seg_q], b6_w)
                gp_q = np.einsum("cpm,m->cp", gp_cv_seg[seg_q], b5_w)

                grad_ref_q = np.empty((n_cv, n_bnd, 2), dtype=np.float64)
                grad_ref_q[:, :, t_ax] = fp_q
                grad_ref_q[:, :, n_ax] = g_q
                grad_phys_q = np.einsum("cra,cpr->cpa", J_inv_q, grad_ref_q)

                tHt = fpp_q - np.einsum("cpa,ca->cp", grad_phys_q, tp_q)
                tHn = (gp_q - np.einsum("cpa,ca->cp", grad_phys_q, dp_q) - alpha_t_q[:, None] * tHt) / alpha_n_q[
                    :, None
                ]
                h_val_q = (
                    (alpha_t_q**2)[:, None] * tHt
                    + (2.0 * alpha_t_q * alpha_n_q)[:, None] * tHn
                    + np.einsum("cpa,ca->cp", grad_phys_q, d2_q)
                )
                h_d_cv[:, :, h_slot] = h_val_q
                h_d_cv[:, e_base + slot_local, h_slot] += alpha_n_q**2

            h_cv_seg = np.einsum("cpr,rsm->scpm", h_d_cv, C_h)  # deg 5
            f_hat_all[:, cv_pos] = np.einsum("scpm,mk->scpk", f_cv_seg, E_7_15)
            g_hat_all[:, cv_pos] = np.einsum("scpm,mk->scpk", g_cv_seg, E_6_15)
            h_hat_all[:, cv_pos] = np.einsum("scpm,mk->scpk", h_cv_seg, E_5_15)

        traces[side_name] = (f_hat_all, g_hat_all, h_hat_all)

    f_bot, g_bot, h_bot = traces["bot"]
    f_right, g_right, h_right = traces["right"]
    f_top, g_top, h_top = traces["top"]
    f_left, g_left, h_left = traces["left"]

    C_corner = _coons_gordon_c2_corner_matrix_2seg(f_bot, g_bot, h_bot, f_top, g_top, h_top)
    W_sub = np.empty((n_c, 4, n_bnd, 16, 16), dtype=np.float64)
    for sx in range(2):
        Hx = H5_seg[sx]
        for sy in range(2):
            Hy = H5_seg[sy]
            sid = sx * 2 + sy
            W_sub[:, sid] = (
                Hx[0][None, None, :, None] * f_left[sy, :, :, None, :]
                + Hx[1][None, None, :, None] * g_left[sy, :, :, None, :]
                + Hx[2][None, None, :, None] * h_left[sy, :, :, None, :]
                + Hx[3][None, None, :, None] * f_right[sy, :, :, None, :]
                + Hx[4][None, None, :, None] * g_right[sy, :, :, None, :]
                + Hx[5][None, None, :, None] * h_right[sy, :, :, None, :]
                + f_bot[sx, :, :, :, None] * Hy[0][None, None, None, :]
                + g_bot[sx, :, :, :, None] * Hy[1][None, None, None, :]
                + h_bot[sx, :, :, :, None] * Hy[2][None, None, None, :]
                + f_top[sx, :, :, :, None] * Hy[3][None, None, None, :]
                + g_top[sx, :, :, :, None] * Hy[4][None, None, None, :]
                + h_top[sx, :, :, :, None] * Hy[5][None, None, None, :]
                - np.einsum("cpab,am,bn->cpmn", C_corner, Hx, Hy)
            )

    return _kvq7_nodalize_2x2_bubbles(W_sub, ref_deg=15)


class _BaseMacroBsplineC2Quad(FiniteElement):
    """Base class for 2x2 piecewise-Bernstein C2 B-spline macro-quadrilaterals (KVQ7 & CurvedKVQ7)."""

    reference_cell = REFERENCE_QUAD
    degree = 7
    max_supported_deriv = 3
    continuity_order = 2
    supported_curved_degrees: tuple[int, ...] | None = ()
    is_macro = True
    macro_mode = "quad_grid_2"
    n_segs: int = 2
    ref_deg: int
    dof_layout = DofLayout(
        vertex_dofs=_C4_VERTEX_DOFS,
        edge_dofs=_PS12_EDGE_DOFS,
        cell_dofs=tuple(f"u_{i}" for i in range(49)),
        edge_dof_s=_PS12_EDGE_S,
        edge_dof_flip_perm=_PS12_EDGE_FLIP_PERM,
        cell_dof_ref_coords=_kvq7_interior_ref_coords(),
    )

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        n_segs = self.n_segs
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
        b1, b1_d, b1_dd, b1_d3 = _eval_1d_bernstein_d3(u, self.ref_deg, max_deriv)
        b2, b2_d, b2_dd, b2_d3 = _eval_1d_bernstein_d3(v, self.ref_deg, max_deriv)
        base_tab = _tensor_product_from_1d_d3(b1, b1_d, b1_dd, b1_d3, b2, b2_d, b2_dd, b2_d3, max_deriv)

        n_block = (self.ref_deg + 1) ** 2
        q_len = len(pts)
        n_tot = n_segs * n_segs * n_block
        s1 = float(n_segs)
        s2 = s1 * s1
        s3 = s2 * s1

        vals = np.zeros((q_len, n_tot), dtype=np.float64)
        grads = np.zeros((q_len, n_tot, 2), dtype=np.float64) if max_deriv >= 1 else None
        hess = np.zeros((q_len, n_tot, 2, 2), dtype=np.float64) if max_deriv >= 2 else None
        d3 = np.zeros((q_len, n_tot, 2, 2, 2), dtype=np.float64) if max_deriv >= 3 else None

        for sid in range(n_segs * n_segs):
            mask = sids == sid
            if not np.any(mask):
                continue
            c0, c1 = sid * n_block, (sid + 1) * n_block
            vals[mask, c0:c1] = base_tab.values[mask]
            if grads is not None and base_tab.grads is not None:
                grads[mask, c0:c1] = s1 * base_tab.grads[mask]
            if hess is not None and base_tab.hess is not None:
                hess[mask, c0:c1] = s2 * base_tab.hess[mask]
            if d3 is not None and base_tab.d3 is not None:
                d3[mask, c0:c1] = s3 * base_tab.d3[mask]

        return Tabulation(values=vals, grads=grads, hess=hess, d3=d3)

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
        g_use = (
            _ensure_bilinear_hess(geom, mesh, cell_indices) if (tab.hess is not None or tab.d3 is not None) else geom
        )
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, g_use, M=M, is_affine=False)
        d3 = None
        if tab.d3 is not None:
            d3 = pushforward_d3(tab.d3, grad, hess, g_use, M=M, is_affine=False)
        return PhysicalBasis(values=val, grads=grad, hess=hess, d3=d3)


class KaplVitrihQ7(_BaseMacroBsplineC2Quad):
    """Kapl-Vitrih (2017, 2019) 2x2 C2 biseptic B-spline macro-quadrilateral (133 DOFs, P7-complete)."""

    name = "KVQ7"
    ref_deg = 7
    default_quad_order = 14

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _kvq7_bilinear_M(mesh, cell_indices)


class CurvedKaplVitrihQ7(_BaseMacroBsplineC2Quad):
    """Curved C2-compatible 133-DOF 2x2 biseptic B-spline macro-quad in S^{(15,15)} for BernadouCurvedMap (degree=5)."""

    name = "CurvedKVQ7"
    straight_companion = KaplVitrihQ7
    geo_degree = 5
    uses_geometry_map_in_transform = True
    supported_curved_degrees = (5,)
    ref_deg = 15
    default_quad_order = 20

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return _kvq7_curved_M(mesh, cell_indices, geometry_map=geometry_map)
