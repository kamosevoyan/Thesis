"""Distributional curve / line Dirac-delta linear forms (2D & 3D, straight & curved meshes)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from fem.forms.linear import LinearForm, eval_scalar_field
from fem.reference.quadrature import gauss_legendre_1d, validate_quad_order
from fem.transforms.curves import BoundaryCurve, CircleBoundary, EllipseBoundary, ParametricBoundary
from fem.transforms.geometry import AffineMap, FVSDiagonalMap, quad_diagonal_intersections

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import TypeAlias

    from fem.elements.base import FiniteElement, PhysicalBasis
    from fem.mesh.mesh import Mesh
    from fem.space.function_space import FunctionSpace
    from fem.typing import ArrayLike, FloatArray, ScalarOrFn

    ParametricCurveFn: TypeAlias = Callable[..., tuple[FloatArray, ...] | ArrayLike]


def _eval_curve_fn(fn: ParametricCurveFn, t_arr: FloatArray) -> FloatArray:
    """Evaluate a parametric curve or derivative callable at 1D array `t_arr`, returning `(N, dim)`."""
    t1d = np.asarray(t_arr, dtype=np.float64).ravel()
    n = len(t1d)
    if n == 0:
        raise ValueError("Cannot evaluate parametric curve on an empty parameter array.")

    try:
        raw = fn(t1d)
        if isinstance(raw, (tuple, list)) and len(raw) in (2, 3):
            cols = [np.broadcast_to(np.asarray(c, dtype=np.float64), (n,)) for c in raw]
            out = np.column_stack(cols)
            if out.ndim == 2 and out.shape[0] == n:
                return out.astype(np.float64, copy=False)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] in (2, 3):
            return arr
    except (TypeError, ValueError, IndexError):
        pass

    rows = [np.asarray(fn(float(ti)), dtype=np.float64).ravel() for ti in t1d]
    out = np.vstack(rows)
    if out.ndim != 2 or out.shape[0] != n or out.shape[1] not in (2, 3):
        raise ValueError(f"Parametric curve callable must return 2D or 3D coordinates, got shape {out.shape}.")
    return out


def _fd_curve_prime(gamma: ParametricCurveFn, t_arr: FloatArray, t0: float, t1: float) -> FloatArray:
    """4th-order finite-difference curve derivative `gamma'(t)` staying strictly within `[t0, t1]`."""
    t1d = np.asarray(t_arr, dtype=np.float64).ravel()
    span = float(t1 - t0)
    h = 1e-6 * span
    out = np.empty((len(t1d), _eval_curve_fn(gamma, t1d[:1]).shape[1]), dtype=np.float64)

    left = t1d < t0 + 2.0 * h
    right = (t1d > t1 - 2.0 * h) & (~left)
    mid = (~left) & (~right)

    if np.any(mid):
        tm = t1d[mid]
        g_m2 = _eval_curve_fn(gamma, tm - 2.0 * h)
        g_m1 = _eval_curve_fn(gamma, tm - h)
        g_p1 = _eval_curve_fn(gamma, tm + h)
        g_p2 = _eval_curve_fn(gamma, tm + 2.0 * h)
        out[mid] = (g_m2 - 8.0 * g_m1 + 8.0 * g_p1 - g_p2) / (12.0 * h)

    if np.any(left):
        tl = t1d[left]
        g0 = _eval_curve_fn(gamma, tl)
        g1 = _eval_curve_fn(gamma, tl + h)
        g2 = _eval_curve_fn(gamma, tl + 2.0 * h)
        g3 = _eval_curve_fn(gamma, tl + 3.0 * h)
        g4 = _eval_curve_fn(gamma, tl + 4.0 * h)
        out[left] = (-25.0 * g0 + 48.0 * g1 - 36.0 * g2 + 16.0 * g3 - 3.0 * g4) / (12.0 * h)

    if np.any(right):
        tr = t1d[right]
        g0 = _eval_curve_fn(gamma, tr)
        g1 = _eval_curve_fn(gamma, tr - h)
        g2 = _eval_curve_fn(gamma, tr - 2.0 * h)
        g3 = _eval_curve_fn(gamma, tr - 3.0 * h)
        g4 = _eval_curve_fn(gamma, tr - 4.0 * h)
        out[right] = (25.0 * g0 - 48.0 * g1 + 36.0 * g2 - 16.0 * g3 + 3.0 * g4) / (12.0 * h)

    return out


class _BatchPointLocator:
    """Precomputed bounding-box and affine/Newton batch point locator for a FunctionSpace."""

    def __init__(self, space: FunctionSpace, tol: float = 1e-9) -> None:
        self.space = space
        self.mesh = space.mesh
        self.tol = float(tol)
        mesh = self.mesh
        gmap = space.geometry_map

        if mesh.cell_type == "triangle" and gmap.is_affine:
            self._mode = "tri_affine"
            X = mesh.points[mesh.cells]
            self._X0 = X[:, 0]
            self._e1 = X[:, 1] - X[:, 0]
            self._e2 = X[:, 2] - X[:, 0]
            self._inv_det = 1.0 / (self._e1[:, 0] * self._e2[:, 1] - self._e1[:, 1] * self._e2[:, 0])
            self._bb_min = X.min(axis=1)
            self._bb_max = X.max(axis=1)
            self._pad = np.maximum(1e-7, 10.0 * self.tol)
        elif mesh.cell_type == "tetra" and gmap.is_affine:
            self._mode = "tet_affine"
            X = mesh.points[mesh.cells]
            self._X0 = X[:, 0]
            J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=-1)
            self._J_inv = np.linalg.inv(J)
            self._bb_min = X.min(axis=1)
            self._bb_max = X.max(axis=1)
            self._pad = np.maximum(1e-7, 10.0 * self.tol)
        elif mesh.cell_type == "quad" and isinstance(gmap, FVSDiagonalMap):
            self._mode = "quad_fvs"
            X = mesh.points[mesh.cells]
            centers, _, _ = quad_diagonal_intersections(mesh.points, mesh.cells)
            self._X = X
            self._O = centers
            self._bb_min = X.min(axis=1)
            self._bb_max = X.max(axis=1)
            self._pad = np.maximum(1e-7, 10.0 * self.tol)
        else:
            self._mode = "general"
            if mesh.geo_cells is not None:
                ctrl = mesh.points[mesh.geo_cells]
            elif (not gmap.is_affine) and (mesh.cell_type == "triangle"):
                sample_ref = np.array(
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.0]], dtype=np.float64
                )
                ctrl = gmap.evaluate(mesh, sample_ref).phys_pts
            elif (not gmap.is_affine) and (mesh.cell_type == "quad"):
                sample_ref = np.array(
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 0.5]],
                    dtype=np.float64,
                )
                ctrl = gmap.evaluate(mesh, sample_ref).phys_pts
            else:
                ctrl = mesh.points[mesh.cells]
            self._bb_min = ctrl.min(axis=1)
            self._bb_max = ctrl.max(axis=1)
            diag = np.linalg.norm(self._bb_max - self._bb_min, axis=1)
            self._pad = np.maximum(max(1e-4, 10.0 * self.tol), 0.15 * diag)

    def locate_many(self, pts: FloatArray) -> list[list[tuple[int, FloatArray]]]:
        """Locate all points `(Q, dim)` returning a list of `[(cell_id, ref_pt), ...]` per point."""
        pts_arr = np.asarray(pts, dtype=np.float64)
        n_q = pts_arr.shape[0]
        tol = self.tol
        results: list[list[tuple[int, FloatArray]]] = [[] for _ in range(n_q)]
        if n_q == 0:
            return results

        chunk_size = 256
        if self._mode == "tri_affine":
            for q0 in range(0, n_q, chunk_size):
                q1 = min(q0 + chunk_size, n_q)
                p_blk = pts_arr[q0:q1]
                cand = np.all(
                    (p_blk[:, None, :] >= self._bb_min[None, :, :] - self._pad)
                    & (p_blk[:, None, :] <= self._bb_max[None, :, :] + self._pad),
                    axis=2,
                )
                qi_arr, ci_arr = np.where(cand)
                if len(qi_arr) == 0:
                    continue
                rhs = p_blk[qi_arr] - self._X0[ci_arr]
                e1 = self._e1[ci_arr]
                e2 = self._e2[ci_arr]
                inv_d = self._inv_det[ci_arr]
                xi = (rhs[:, 0] * e2[:, 1] - rhs[:, 1] * e2[:, 0]) * inv_d
                eta = (e1[:, 0] * rhs[:, 1] - e1[:, 1] * rhs[:, 0]) * inv_d
                l0 = 1.0 - xi - eta
                ok = (xi >= -tol) & (eta >= -tol) & (l0 >= -tol)
                for q_loc, cid, x_v, e_v in zip(qi_arr[ok], ci_arr[ok], xi[ok], eta[ok]):
                    ref = self.space._clamp_ref_point("triangle", np.array([x_v, e_v], dtype=np.float64))
                    results[q0 + int(q_loc)].append((int(cid), ref))
            return results

        if self._mode == "tet_affine":
            for q0 in range(0, n_q, chunk_size):
                q1 = min(q0 + chunk_size, n_q)
                p_blk = pts_arr[q0:q1]
                cand = np.all(
                    (p_blk[:, None, :] >= self._bb_min[None, :, :] - self._pad)
                    & (p_blk[:, None, :] <= self._bb_max[None, :, :] + self._pad),
                    axis=2,
                )
                qi_arr, ci_arr = np.where(cand)
                if len(qi_arr) == 0:
                    continue
                rhs = p_blk[qi_arr] - self._X0[ci_arr]
                ref_all = np.einsum("kab,kb->ka", self._J_inv[ci_arr], rhs)
                l0 = 1.0 - np.sum(ref_all, axis=1)
                ok = (ref_all[:, 0] >= -tol) & (ref_all[:, 1] >= -tol) & (ref_all[:, 2] >= -tol) & (l0 >= -tol)
                for q_loc, cid, r_v in zip(qi_arr[ok], ci_arr[ok], ref_all[ok]):
                    results[q0 + int(q_loc)].append((int(cid), self.space._clamp_ref_point("tetra", r_v)))
            return results

        if self._mode == "quad_fvs":
            ref_verts = self.mesh.ref_cell.vertices
            ref_center = np.array([0.5, 0.5], dtype=np.float64)
            for q0 in range(0, n_q, chunk_size):
                q1 = min(q0 + chunk_size, n_q)
                p_blk = pts_arr[q0:q1]
                cand = np.all(
                    (p_blk[:, None, :] >= self._bb_min[None, :, :] - self._pad)
                    & (p_blk[:, None, :] <= self._bb_max[None, :, :] + self._pad),
                    axis=2,
                )
                qi_arr, ci_arr = np.where(cand)
                if len(qi_arr) == 0:
                    continue
                seen: set[tuple[int, int]] = set()
                for m in range(4):
                    va = self._X[ci_arr, m]
                    vb = self._X[ci_arr, (m + 1) % 4]
                    O_c = self._O[ci_arr]
                    e1 = vb - va
                    e2 = O_c - va
                    rhs = p_blk[qi_arr] - va
                    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                    l1 = (rhs[:, 0] * e2[:, 1] - rhs[:, 1] * e2[:, 0]) / det
                    l2 = (e1[:, 0] * rhs[:, 1] - e1[:, 1] * rhs[:, 0]) / det
                    l0 = 1.0 - l1 - l2
                    ok = (l0 >= -tol) & (l1 >= -tol) & (l2 >= -tol)
                    for q_loc, cid, w0, w1, w2 in zip(qi_arr[ok], ci_arr[ok], l0[ok], l1[ok], l2[ok]):
                        key = (q0 + int(q_loc), int(cid))
                        if key in seen:
                            continue
                        seen.add(key)
                        ref = w0 * ref_verts[m] + w1 * ref_verts[(m + 1) % 4] + w2 * ref_center
                        results[key[0]].append((key[1], self.space._clamp_ref_point("quad", ref)))
            return results

        # General curved / bilinear Newton inversion using precomputed bounding boxes
        mesh = self.mesh
        gmap = self.space.geometry_map
        ref_init = (
            np.array([0.5, 0.5], dtype=np.float64)
            if mesh.cell_type == "quad"
            else (
                np.array([0.25, 0.25, 0.25], dtype=np.float64)
                if mesh.cell_type == "tetra"
                else np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
            )
        )
        phys_tol = max(1e-7, 10.0 * tol)
        for q0 in range(0, n_q, chunk_size):
            q1 = min(q0 + chunk_size, n_q)
            p_blk = pts_arr[q0:q1]
            cand = np.all(
                (p_blk[:, None, :] >= self._bb_min[None, :, :] - self._pad[None, :, None])
                & (p_blk[:, None, :] <= self._bb_max[None, :, :] + self._pad[None, :, None]),
                axis=2,
            )
            qi_arr, ci_arr = np.where(cand)
            for q_loc, cid in zip(qi_arr, ci_arr):
                x_pt = p_blk[q_loc]
                c_arr = np.array([int(cid)], dtype=np.int64)
                ref = ref_init.copy()
                converged = True
                for _ in range(15):
                    geom = gmap.evaluate(mesh, ref[None, :], c_arr)
                    res = x_pt - geom.phys_pts[0, 0]
                    if float(np.linalg.norm(res)) < 1e-13:
                        break
                    try:
                        step = np.linalg.solve(geom.J[0, 0], res)
                    except np.linalg.LinAlgError:
                        converged = False
                        break
                    ref = ref + step
                    if not np.all(np.isfinite(ref)) or float(np.linalg.norm(ref)) > 10.0:
                        converged = False
                        break
                if not converged:
                    continue
                geom = gmap.evaluate(mesh, ref[None, :], c_arr)
                if float(np.linalg.norm(x_pt - geom.phys_pts[0, 0])) > phys_tol:
                    continue
                if mesh.cell_type == "quad":
                    is_in = (-tol <= ref[0] <= 1.0 + tol) and (-tol <= ref[1] <= 1.0 + tol)
                elif mesh.cell_type == "tetra":
                    is_in = (ref[0] >= -tol) and (ref[1] >= -tol) and (ref[2] >= -tol) and (1.0 - np.sum(ref) >= -tol)
                else:
                    is_in = (ref[0] >= -tol) and (ref[1] >= -tol) and (1.0 - ref[0] - ref[1] >= -tol)
                if is_in:
                    results[q0 + int(q_loc)].append((int(cid), self.space._clamp_ref_point(mesh.cell_type, ref)))
        return results


def _macro_internal_segments_2d(mesh: Mesh, el: FiniteElement) -> tuple[FloatArray, FloatArray]:
    """Return internal macro sub-cell split segments `(seg_a, seg_b)` on straight 2D meshes."""
    mode = getattr(el, "macro_mode", None)
    if not el.is_macro or mode is None:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty

    X = mesh.points[mesh.cells]
    a_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    if mode == "tri_bary":
        bary = X.mean(axis=1)
        for v in range(3):
            a_list.append(X[:, v])
            b_list.append(bary)
    elif mode == "quad_diag":
        a_list.extend([X[:, 0], X[:, 1]])
        b_list.extend([X[:, 2], X[:, 3]])
    elif mode == "quad_grid_2":
        m01 = 0.5 * (X[:, 0] + X[:, 1])
        m12 = 0.5 * (X[:, 1] + X[:, 2])
        m23 = 0.5 * (X[:, 2] + X[:, 3])
        m30 = 0.5 * (X[:, 3] + X[:, 0])
        a_list.extend([m01, m30])
        b_list.extend([m23, m12])
    elif mode == "quad_grid_3":
        for k in (1.0 / 3.0, 2.0 / 3.0):
            a_list.append((1.0 - k) * X[:, 0] + k * X[:, 1])
            b_list.append((1.0 - k) * X[:, 3] + k * X[:, 2])
            a_list.append((1.0 - k) * X[:, 0] + k * X[:, 3])
            b_list.append((1.0 - k) * X[:, 1] + k * X[:, 2])
    if not a_list:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty
    return np.concatenate(a_list, axis=0), np.concatenate(b_list, axis=0)


def _split_segment_2d_exact(p0: FloatArray, p1: FloatArray, seg_e0: FloatArray, seg_e1: FloatArray) -> FloatArray:
    """Return sorted unique split parameters `t in [0, 1]` where straight segment `(p0, p1)` crosses edges."""
    d = p1 - p0
    d_len = float(np.linalg.norm(d))
    if d_len <= 0.0:
        return np.array([0.0, 1.0], dtype=np.float64)

    r = seg_e1 - seg_e0
    w = seg_e0 - p0[None, :]
    r_len = np.linalg.norm(r, axis=1)
    denom = d[0] * r[:, 1] - d[1] * r[:, 0]
    scale = d_len * r_len

    ts: list[np.ndarray] = [np.array([0.0, 1.0], dtype=np.float64)]

    non_par = np.abs(denom) > 1e-13 * np.maximum(scale, 1e-30)
    if np.any(non_par):
        wn = w[non_par]
        rn = r[non_par]
        dn = denom[non_par]
        t_cross = (wn[:, 0] * rn[:, 1] - wn[:, 1] * rn[:, 0]) / dn
        u_cross = (wn[:, 0] * d[1] - wn[:, 1] * d[0]) / dn
        hit = (t_cross > 1e-12) & (t_cross < 1.0 - 1e-12) & (u_cross >= -1e-10) & (u_cross <= 1.0 + 1e-10)
        if np.any(hit):
            ts.append(t_cross[hit])

    # Collinear edges: split at projected edge endpoints falling inside (0, 1)
    par = ~non_par
    if np.any(par):
        wp = w[par]
        cross_wd = np.abs(wp[:, 0] * d[1] - wp[:, 1] * d[0])
        col = cross_wd <= 1e-11 * d_len * np.maximum(np.linalg.norm(wp, axis=1), 1.0)
        if np.any(col):
            e0_c = seg_e0[par][col]
            e1_c = seg_e1[par][col]
            inv_d2 = 1.0 / (d_len * d_len)
            t_a = np.sum((e0_c - p0[None, :]) * d[None, :], axis=1) * inv_d2
            t_b = np.sum((e1_c - p0[None, :]) * d[None, :], axis=1) * inv_d2
            t_col = np.concatenate([t_a, t_b])
            keep = (t_col > 1e-12) & (t_col < 1.0 - 1e-12)
            if np.any(keep):
                ts.append(t_col[keep])

    t_all = np.sort(np.concatenate(ts))
    dedup = [float(t_all[0])]
    for tv in t_all[1:]:
        if float(tv) - dedup[-1] > 1e-11:
            dedup.append(float(tv))
    if dedup[-1] < 1.0:
        dedup[-1] = 1.0
    return np.asarray(dedup, dtype=np.float64)


def _bisect_cell_crossings(
    gamma: ParametricCurveFn, t_knots: FloatArray, locator: _BatchPointLocator, max_iters: int = 38
) -> FloatArray:
    """Refine parameter knots `t_knots` by batched bisection at every mesh cell crossing."""
    t_span = float(t_knots[-1] - t_knots[0])
    if t_span <= 0.0 or len(t_knots) < 2:
        return t_knots

    pts0 = _eval_curve_fn(gamma, t_knots)
    m0 = locator.locate_many(pts0)
    cell_sets = [frozenset(cid for cid, _ in ml) for ml in m0]

    active: list[tuple[float, float, frozenset[int], frozenset[int]]] = []
    for k in range(len(t_knots) - 1):
        sL, sR = cell_sets[k], cell_sets[k + 1]
        # Straddles a cell boundary if endpoints share no common cell (and at least one is inside)
        if (sL or sR) and len(sL & sR) == 0:
            active.append((float(t_knots[k]), float(t_knots[k + 1]), sL, sR))

    extra_knots: list[float] = []
    tol_t = 1e-12 * t_span
    for _ in range(max_iters):
        if not active:
            break
        t_mids = np.array([0.5 * (a + b) for a, b, _, _ in active], dtype=np.float64)
        p_mids = _eval_curve_fn(gamma, t_mids)
        m_mids = locator.locate_many(p_mids)
        next_active: list[tuple[float, float, frozenset[int], frozenset[int]]] = []
        for (tL, tR, sL, sR), tM, ml in zip(active, t_mids, m_mids):
            sM = frozenset(cid for cid, _ in ml)
            if tR - tL <= tol_t:
                extra_knots.append(float(tM))
                continue
            shares_L = (len(sL & sM) > 0) or (not sL and not sM)
            shares_R = (len(sR & sM) > 0) or (not sR and not sM)
            if shares_L and shares_R:
                extra_knots.append(float(tM))
            elif shares_L:
                next_active.append((float(tM), tR, sM, sR))
            elif shares_R:
                next_active.append((tL, float(tM), sL, sM))
            else:
                # Curve crossed a third cell in between: split both sub-intervals
                extra_knots.append(float(tM))
                next_active.append((tL, float(tM), sL, sM))
                next_active.append((float(tM), tR, sM, sR))
        active = next_active

    for tL, tR, _, _ in active:
        extra_knots.append(0.5 * (tL + tR))

    if not extra_knots:
        return t_knots
    t_all = np.sort(np.concatenate([t_knots, np.asarray(extra_knots, dtype=np.float64)]))
    dedup = [float(t_all[0])]
    for tv in t_all[1:]:
        if float(tv) - dedup[-1] > 1e-11 * t_span:
            dedup.append(float(tv))
    dedup[-1] = float(t_knots[-1])
    return np.asarray(dedup, dtype=np.float64)


def _curve_to_parametric(
    curve: BoundaryCurve, t_span: tuple[float, float] | None
) -> tuple[ParametricCurveFn, ParametricCurveFn, tuple[float, float]]:
    """Extract `(gamma, gamma_prime, (t0, t1))` from a `BoundaryCurve` descriptor."""
    if isinstance(curve, CircleBoundary):
        c = curve.center
        r = curve.radius
        span = (0.0, 2.0 * math.pi) if t_span is None else (float(t_span[0]), float(t_span[1]))
        sgn = -1.0 if curve.inward else 1.0

        def _gamma_c(t: FloatArray) -> FloatArray:
            ang = sgn * t
            return np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)])

        def _dgamma_c(t: FloatArray) -> FloatArray:
            ang = sgn * t
            return np.column_stack([-sgn * r * np.sin(ang), sgn * r * np.cos(ang)])

        return _gamma_c, _dgamma_c, span

    if isinstance(curve, EllipseBoundary):
        c = curve.center
        rx, ry = curve.rx, curve.ry
        span = (0.0, 2.0 * math.pi) if t_span is None else (float(t_span[0]), float(t_span[1]))
        sgn = -1.0 if curve.inward else 1.0

        def _gamma_e(t: FloatArray) -> FloatArray:
            ang = sgn * t
            return np.column_stack([c[0] + rx * np.cos(ang), c[1] + ry * np.sin(ang)])

        def _dgamma_e(t: FloatArray) -> FloatArray:
            ang = sgn * t
            return np.column_stack([-sgn * rx * np.sin(ang), sgn * ry * np.cos(ang)])

        return _gamma_e, _dgamma_e, span

    if isinstance(curve, ParametricBoundary):
        if t_span is None:
            if curve.period is None:
                raise ValueError(
                    "ParametricBoundary without `period` requires specifying `t_span=(t0, t1)` "
                    "in CurveSourceLinearForm."
                )
            span = (0.0, float(curve.period))
        else:
            span = (float(t_span[0]), float(t_span[1]))
        return curve.chi, curve.dchi, span

    raise TypeError(
        f"Unsupported BoundaryCurve '{type(curve).__name__}' for CurveSourceLinearForm. "
        "Use CircleBoundary, EllipseBoundary, ParametricBoundary, or pass `gamma` directly."
    )


def _resolve_curve_deriv_spec(
    dim: int,
    deriv_order: int | None,
    multi_index: Sequence[int] | None,
    direction: Sequence[float] | str | None,
    normalize_direction: bool,
) -> tuple[str, int, tuple[int, ...] | None, FloatArray | None]:
    """Resolve curve distributional derivative specification.

    Returns ``(kind, order, multi_index, fixed_d_vec)`` where ``kind`` is one of
    ``"value"``, ``"multi_index"``, ``"direction"``, ``"curve_normal"``, ``"curve_tangent"``.
    """
    if multi_index is not None and direction is not None:
        raise ValueError("Specify at most one of `multi_index` and `direction`.")

    if isinstance(direction, str):
        key = direction.lower().strip()
        if key not in ("normal", "tangent"):
            raise ValueError(f"Unknown string direction '{direction}'. Use 'normal', 'tangent', or a {dim}D vector.")
        if key == "normal" and dim != 2:
            raise ValueError(
                "direction='normal' along a 1D curve is only uniquely defined in 2D; pass an explicit 3D vector."
            )
        n = 1 if deriv_order is None else int(deriv_order)
        if isinstance(deriv_order, bool) or n < 0:
            raise ValueError(f"deriv_order must be an integer >= 0, got {deriv_order!r}.")
        if n == 0:
            return "value", 0, None, None
        return ("curve_normal" if key == "normal" else "curve_tangent"), n, None, None

    from fem.transforms.jets import resolve_derivative_spec

    return resolve_derivative_spec(
        dim,
        deriv_order=deriv_order,
        multi_index=multi_index,
        direction=direction,
        normalize_direction=normalize_direction,
        allow_intrinsic_boundary=False,
    )


def _eval_directional_from_basis(
    basis: PhysicalBasis, kind: str, order: int, mi: tuple[int, ...] | None, d_vecs: FloatArray | None
) -> FloatArray:
    """Evaluate `L(phi_i)(x_q)` from a single-cell `PhysicalBasis` (`basis.values` shape `(1, Q, N_loc)`)."""
    if kind == "value" or order == 0:
        return basis.values[0]
    if kind == "multi_index":
        assert mi is not None
        axes: list[int] = []
        for ax, cnt in enumerate(mi):
            axes.extend([ax] * cnt)
        if order == 1:
            assert basis.grads is not None
            return basis.grads[0, :, :, axes[0]]
        if order == 2:
            assert basis.hess is not None
            return basis.hess[0, :, :, axes[0], axes[1]]
        if order == 3:
            assert basis.d3 is not None
            return basis.d3[0, :, :, axes[0], axes[1], axes[2]]
        raise ValueError(f"Unexpected order {order} for fast basis evaluator.")
    assert d_vecs is not None
    if order == 1:
        assert basis.grads is not None
        return np.einsum("qia,qa->qi", basis.grads[0], d_vecs)
    if order == 2:
        assert basis.hess is not None
        return np.einsum("qiab,qa,qb->qi", basis.hess[0], d_vecs, d_vecs)
    if order == 3:
        assert basis.d3 is not None
        return np.einsum("qiabc,qa,qb,qc->qi", basis.d3[0], d_vecs, d_vecs, d_vecs)
    raise ValueError(f"Unexpected order {order} for fast basis evaluator.")


class CurveSourceLinearForm(LinearForm):
    """Distributional curve/line Dirac-delta (and directional/normal derivative) linear form:

        <f, v> = (-1)^n * int_Gamma g(x) * (L v)(x) ds

    Specify the curve ``Gamma`` via exactly one of:
    - ``vertices``: array-like of shape ``(M, dim)`` (``M >= 2``) for a line segment or polyline.
    - ``gamma``: parametric curve callable ``gamma(t)`` on ``t_span=(t0, t1)`` (optional ``gamma_prime``).
    - ``curve``: ``CircleBoundary``, ``EllipseBoundary``, or ``ParametricBoundary``.
    - ``tag``: mesh facet tag in ``mesh.facet_tags`` (supports both **interior** and boundary edges in 2D).
    """

    def __init__(
        self,
        g: ScalarOrFn = 1.0,
        *,
        vertices: ArrayLike | None = None,
        gamma: ParametricCurveFn | None = None,
        gamma_prime: ParametricCurveFn | None = None,
        t_span: tuple[float, float] | None = None,
        curve: BoundaryCurve | None = None,
        tag: str | None = None,
        n_panels: int | None = None,
        quad_order: int | None = None,
        split_at_cells: bool = True,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
        allow_outside: bool = False,
    ) -> None:
        modes = sum(x is not None for x in (vertices, gamma, curve, tag))
        if modes != 1:
            raise ValueError(
                "CurveSourceLinearForm requires specifying exactly one of `vertices`, `gamma`, `curve`, or `tag`."
            )

        if n_panels is not None:
            if isinstance(n_panels, bool) or not isinstance(n_panels, (int, np.integer)) or int(n_panels) < 1:
                raise ValueError(f"n_panels must be an integer >= 1, got {n_panels!r}.")
            n_panels = int(n_panels)
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="CurveSourceLinearForm")
        if float(tol) <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol}.")

        self.g = g
        self.n_panels = n_panels
        self.quad_order = quad_order
        self.split_at_cells = bool(split_at_cells)
        self.tol = float(tol)
        self.deriv_order = deriv_order
        self.multi_index = tuple(int(v) for v in multi_index) if multi_index is not None else None
        self.direction = direction
        self.normalize_direction = bool(normalize_direction)
        self.allow_outside = bool(allow_outside)

        self.vertices: FloatArray | None = None
        self.gamma: ParametricCurveFn | None = None
        self.gamma_prime: ParametricCurveFn | None = None
        self.t_span: tuple[float, float] | None = None
        self.tag: str | None = None

        if vertices is not None:
            verts = np.asarray(vertices, dtype=np.float64)
            if verts.ndim != 2 or verts.shape[0] < 2 or verts.shape[1] not in (2, 3):
                raise ValueError(f"vertices must have shape (M, dim) with M >= 2 and dim in (2, 3), got {verts.shape}.")
            if not np.all(np.isfinite(verts)):
                raise ValueError("vertices contains NaN or Inf values.")
            if np.all(np.linalg.norm(np.diff(verts, axis=0), axis=1) <= 0.0):
                raise ValueError("vertices must define at least one nonzero-length segment.")
            self.vertices = verts
            self._mode = "polyline"
        elif gamma is not None:
            if not callable(gamma):
                raise TypeError("gamma must be callable.")
            if gamma_prime is not None and not callable(gamma_prime):
                raise TypeError("gamma_prime must be callable when provided.")
            span = (0.0, 1.0) if t_span is None else (float(t_span[0]), float(t_span[1]))
            if not (np.isfinite(span[0]) and np.isfinite(span[1]) and span[1] > span[0]):
                raise ValueError(f"t_span must satisfy t0 < t1 with finite values, got {span}.")
            self.gamma = gamma
            self.gamma_prime = gamma_prime
            self.t_span = span
            self._mode = "parametric"
        elif curve is not None:
            if not isinstance(curve, BoundaryCurve):
                raise TypeError(f"curve must be a BoundaryCurve instance, got {type(curve).__name__}.")
            g_fn, dg_fn, span = _curve_to_parametric(curve, t_span)
            if not (np.isfinite(span[0]) and np.isfinite(span[1]) and span[1] > span[0]):
                raise ValueError(f"t_span must satisfy t0 < t1 with finite values, got {span}.")
            self.gamma = g_fn
            self.gamma_prime = dg_fn
            self.t_span = span
            self._mode = "parametric"
        else:
            if not isinstance(tag, str) or len(tag) == 0:
                raise ValueError(f"tag must be a non-empty string, got {tag!r}.")
            self.tag = tag
            self._mode = "tag"

    @classmethod
    def from_segment(
        cls, p0: Sequence[float] | FloatArray, p1: Sequence[float] | FloatArray, g: ScalarOrFn = 1.0, **kwargs: Any
    ) -> CurveSourceLinearForm:
        """Create a line-segment curve delta load from `p0` to `p1`."""
        return cls(
            g=g, vertices=np.vstack([np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)]), **kwargs
        )

    @classmethod
    def from_polyline(cls, vertices: ArrayLike, g: ScalarOrFn = 1.0, **kwargs: Any) -> CurveSourceLinearForm:
        """Create a polyline curve delta load through `vertices` of shape `(M, dim)`."""
        return cls(g=g, vertices=vertices, **kwargs)

    @classmethod
    def from_parametric(
        cls,
        gamma: ParametricCurveFn,
        gamma_prime: ParametricCurveFn | None = None,
        t_span: tuple[float, float] = (0.0, 1.0),
        g: ScalarOrFn = 1.0,
        **kwargs: Any,
    ) -> CurveSourceLinearForm:
        """Create a parametric curve delta load along `gamma(t)` for `t in t_span`."""
        return cls(g=g, gamma=gamma, gamma_prime=gamma_prime, t_span=t_span, **kwargs)

    @classmethod
    def from_curve(
        cls, curve: BoundaryCurve, g: ScalarOrFn = 1.0, t_span: tuple[float, float] | None = None, **kwargs: Any
    ) -> CurveSourceLinearForm:
        """Create a curve delta load from a `CircleBoundary`, `EllipseBoundary`, or `ParametricBoundary`."""
        return cls(g=g, curve=curve, t_span=t_span, **kwargs)

    @classmethod
    def from_tag(cls, tag: str, g: ScalarOrFn = 1.0, **kwargs: Any) -> CurveSourceLinearForm:
        """Create a curve delta load along all 2D mesh edges carrying `mesh.facet_tags[tag]` (interior or boundary)."""
        return cls(g=g, tag=tag, **kwargs)

    def _effective_quad_order(self, space: FunctionSpace, quad_order: int | None) -> int:
        if quad_order is not None:
            return validate_quad_order(quad_order, min_order=1, context="CurveSourceLinearForm")
        if self.quad_order is not None:
            return self.quad_order
        return max(2 * space.element.degree + 2, 8)

    def _assemble_tag(
        self,
        space: FunctionSpace,
        b: FloatArray,
        q_order: int,
        kind: str,
        order: int,
        mi: tuple[int, ...] | None,
        d_vec: FloatArray | None,
    ) -> None:
        mesh = space.mesh
        if mesh.dim != 2:
            raise ValueError(
                "CurveSourceLinearForm(tag=...) requires a 2D mesh (1D edges); in 3D use `vertices` or `gamma`."
            )
        assert self.tag is not None
        if self.tag not in mesh.facet_tags:
            raise KeyError(f"Unknown facet tag '{self.tag}'. Available: {list(mesh.facet_tags)}")

        tagged_edges = np.where(mesh.facet_tags[self.tag])[0]
        if len(tagged_edges) == 0:
            raise ValueError(f"Facet tag '{self.tag}' matches no edges in the mesh.")

        groups = space.cell_groups()
        aff_map = AffineMap()
        sign = -1.0 if (order % 2 == 1) else 1.0
        need_hess = order >= 2
        need_d3 = order >= 3

        # Build (edge_id, cell_id, local_edge, side_weight) pairs across both sides of interior edges
        e_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        le_list: list[np.ndarray] = []
        sw_list: list[np.ndarray] = []

        c0 = mesh.edge_to_cells[tagged_edges, 0]
        le0 = mesh.edge_local_idx[tagged_edges, 0]
        c1 = mesh.edge_to_cells[tagged_edges, 1]
        le1 = mesh.edge_local_idx[tagged_edges, 1]
        is_int = c1 >= 0

        e_list.append(tagged_edges)
        c_list.append(c0)
        le_list.append(le0)
        sw_list.append(np.where(is_int, 0.5, 1.0))

        if np.any(is_int):
            e_list.append(tagged_edges[is_int])
            c_list.append(c1[is_int])
            le_list.append(le1[is_int])
            sw_list.append(np.full(int(np.sum(is_int)), 0.5, dtype=np.float64))

        all_e = np.concatenate(e_list)
        all_c = np.concatenate(c_list)
        all_le = np.concatenate(le_list)
        all_sw = np.concatenate(sw_list)

        grp_idx = space._cell_to_group[all_c, 0]
        grp_loc = space._cell_to_group[all_c, 1]
        sub_map = (1, 2, 0)
        ps12_edge_subs = ((2, 3), (5, 4), (0, 1))

        for gi, grp in enumerate(groups):
            g_mask = grp_idx == gi
            if not np.any(g_mask):
                continue
            el = grp.element
            q1d = gauss_legendre_1d(q_order)
            if el.macro_mode in ("quad_grid_2", "quad_grid_3"):
                k_split = 2 if el.macro_mode == "quad_grid_2" else 3
                s = np.concatenate([(q1d.points[:, 0] + m) / k_split for m in range(k_split)])
                w1d = np.concatenate([q1d.weights / k_split for _ in range(k_split)])
                sub_s_ids = None
            elif el.macro_mode == "tri_ps12":
                s = np.concatenate([0.5 * q1d.points[:, 0], 0.5 + 0.5 * q1d.points[:, 0]])
                w1d = np.concatenate([0.5 * q1d.weights, 0.5 * q1d.weights])
                sub_s_ids = (len(q1d.points), len(q1d.points))
            else:
                s = q1d.points[:, 0]
                w1d = q1d.weights
                sub_s_ids = None

            use_fast = order <= 3 and order <= el.max_supported_deriv
            for le in range(mesh.ref_cell.n_edges):
                mask = g_mask & (all_le == le)
                if not np.any(mask):
                    continue
                e_sub = all_e[mask]
                c_sub = all_c[mask]
                loc_sub = grp_loc[mask]
                sw_sub = all_sw[mask]
                ref_s = mesh.ref_cell.edge_map(le, s)

                if el.macro_mode == "tri_ps12":
                    assert sub_s_ids is not None
                    s0, s1 = ps12_edge_subs[le]
                    sub_id = np.concatenate(
                        [np.full(sub_s_ids[0], s0, dtype=np.int64), np.full(sub_s_ids[1], s1, dtype=np.int64)]
                    )
                elif mesh.cell_type == "triangle" and el.is_macro:
                    sub_id = np.full(len(s), sub_map[le], dtype=np.int64)
                elif el.macro_mode == "quad_diag":
                    sub_id = np.full(len(s), le, dtype=np.int64)
                else:
                    sub_id = None

                geom = (
                    aff_map.evaluate(mesh, ref_s, c_sub)
                    if grp.is_affine
                    else space.geometry_map.evaluate(mesh, ref_s, c_sub, compute_hess=need_hess, compute_d3=need_d3)
                )

                # Edge tangent and right-hand normal aligned consistently with mesh.edge_tangents
                t_edge = mesh.edge_tangents[e_sub]  # (N_sub, 2)
                if grp.is_affine:
                    ds_det = mesh.edge_lengths[e_sub][:, None]
                    t_hat = np.broadcast_to(t_edge[:, None, :], (len(c_sub), len(s), 2)).copy()
                else:
                    a_v, b_v = mesh.ref_cell.local_edges[le]
                    dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
                    dx_ds = np.einsum("cqab,b->cqa", geom.J, dxi_ds)
                    ds_det = np.linalg.norm(dx_ds, axis=-1)
                    t_cand = dx_ds / ds_det[..., None]
                    t_sign = np.where(np.sum(t_cand * t_edge[:, None, :], axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
                    t_hat = t_sign * t_cand
                n_hat = np.stack([t_hat[..., 1], -t_hat[..., 0]], axis=-1)

                g_vals = eval_scalar_field(self.g, geom.phys_pts)
                w_eff = sw_sub[:, None] * ds_det * w1d[None, :] * g_vals

                if use_fast:
                    tab = el.tabulate(ref_s, max_deriv=order, subcell_ids=sub_id)
                    basis = el.pushforward(
                        tab, geom, mesh, c_sub, is_affine=grp.is_affine, geometry_map=space.geometry_map
                    )
                    if kind == "value" or order == 0:
                        L_vals = basis.values
                    elif kind == "multi_index":
                        assert mi is not None
                        axes: list[int] = []
                        for ax, cnt in enumerate(mi):
                            axes.extend([ax] * cnt)
                        if order == 1:
                            assert basis.grads is not None
                            L_vals = basis.grads[..., axes[0]]
                        elif order == 2:
                            assert basis.hess is not None
                            L_vals = basis.hess[..., axes[0], axes[1]]
                        else:
                            assert basis.d3 is not None
                            L_vals = basis.d3[..., axes[0], axes[1], axes[2]]
                    else:
                        if kind == "curve_normal":
                            dv = n_hat
                        elif kind == "curve_tangent":
                            dv = t_hat
                        else:
                            assert d_vec is not None
                            dv = np.broadcast_to(d_vec[None, None, :], (len(c_sub), len(s), 2))
                        if order == 1:
                            assert basis.grads is not None
                            L_vals = np.einsum("cqia,cqa->cqi", basis.grads, dv)
                        elif order == 2:
                            assert basis.hess is not None
                            L_vals = np.einsum("cqiab,cqa,cqb->cqi", basis.hess, dv, dv)
                        else:
                            assert basis.d3 is not None
                            L_vals = np.einsum("cqiabc,cqa,cqb,cqc->cqi", basis.d3, dv, dv, dv)
                    local_vecs = sign * np.einsum("cq,cqi->ci", w_eff, L_vals)
                    np.add.at(b, grp.cell_dofs[loc_sub].ravel(), local_vecs.ravel())
                else:
                    from fem.transforms.jets import eval_interior_delta_basis

                    for ci_loc, cid in enumerate(c_sub):
                        for qi in range(len(s)):
                            if kind == "curve_normal":
                                dv_q = n_hat[ci_loc, qi]
                                k_use = "direction"
                            elif kind == "curve_tangent":
                                dv_q = t_hat[ci_loc, qi]
                                k_use = "direction"
                            else:
                                dv_q = d_vec
                                k_use = kind
                            vals_q, dofs_q = eval_interior_delta_basis(
                                space, int(cid), ref_s[qi], kind=k_use, order=order, multi_index=mi, d_vec=dv_q
                            )
                            np.add.at(b, dofs_q, float(w_eff[ci_loc, qi]) * vals_q)

    def _build_quadrature_points(
        self, space: FunctionSpace, locator: _BatchPointLocator, q_order: int
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return `(pts, w_ds, tangents)` for polyline or parametric curve modes."""
        mesh = space.mesh
        q1d = gauss_legendre_1d(q_order)
        s_ref = q1d.points[:, 0]
        w_ref = q1d.weights

        if self._mode == "polyline":
            assert self.vertices is not None
            if self.vertices.shape[1] != mesh.dim:
                raise ValueError(
                    f"CurveSourceLinearForm vertices have dimension {self.vertices.shape[1]}, "
                    f"expected {mesh.dim} matching mesh."
                )

            # Precompute mesh edge segments (plus macro internal lines) for exact 2D splitting
            use_exact_2d = self.split_at_cells and mesh.dim == 2
            seg_e0 = seg_e1 = None
            if use_exact_2d:
                e0 = mesh.points[mesh.edges[:, 0]]
                e1 = mesh.points[mesh.edges[:, 1]]
                ma, mb = _macro_internal_segments_2d(mesh, space.element)
                if len(ma) > 0:
                    seg_e0 = np.concatenate([e0, ma], axis=0)
                    seg_e1 = np.concatenate([e1, mb], axis=0)
                else:
                    seg_e0, seg_e1 = e0, e1

            pts_list: list[np.ndarray] = []
            w_list: list[np.ndarray] = []
            t_list: list[np.ndarray] = []

            for k in range(self.vertices.shape[0] - 1):
                p0 = self.vertices[k]
                p1 = self.vertices[k + 1]
                d = p1 - p0
                seg_len = float(np.linalg.norm(d))
                if seg_len <= 0.0:
                    continue
                t_hat = d / seg_len

                if use_exact_2d:
                    assert seg_e0 is not None and seg_e1 is not None
                    knots = _split_segment_2d_exact(p0, p1, seg_e0, seg_e1)
                    if not space.geometry_map.is_affine:
                        knots = _bisect_cell_crossings(
                            lambda tv, a=p0, dv=d: a[None, :] + tv[:, None] * dv[None, :], knots, locator
                        )
                elif self.split_at_cells:
                    h_avg = float(np.median(mesh.edge_lengths)) if len(mesh.edge_lengths) > 0 else seg_len
                    n_init = (
                        self.n_panels
                        if self.n_panels is not None
                        else max(4, min(256, int(math.ceil(3.0 * seg_len / max(h_avg, 1e-12)))))
                    )
                    knots = np.linspace(0.0, 1.0, n_init + 1)
                    knots = _bisect_cell_crossings(
                        lambda tv, a=p0, dv=d: a[None, :] + tv[:, None] * dv[None, :], knots, locator
                    )
                else:
                    n_pan = self.n_panels if self.n_panels is not None else 1
                    knots = np.linspace(0.0, 1.0, n_pan + 1)

                dt = np.diff(knots)
                t_q = (knots[:-1, None] + dt[:, None] * s_ref[None, :]).ravel()
                w_q = (dt[:, None] * w_ref[None, :]).ravel() * seg_len
                pts_k = p0[None, :] + t_q[:, None] * d[None, :]
                pts_list.append(pts_k)
                w_list.append(w_q)
                t_list.append(np.broadcast_to(t_hat[None, :], (len(t_q), mesh.dim)).copy())

            pts = np.concatenate(pts_list, axis=0)
            w_ds = np.concatenate(w_list, axis=0)
            tangents = np.concatenate(t_list, axis=0)
            return pts, w_ds, tangents

        # Parametric curve mode
        assert self.gamma is not None and self.t_span is not None
        t0, t1 = self.t_span
        t_probe = np.linspace(t0, t1, 65)
        p_probe = _eval_curve_fn(self.gamma, t_probe)
        if p_probe.shape[1] != mesh.dim:
            raise ValueError(
                f"CurveSourceLinearForm parametric curve returns {p_probe.shape[1]}D points, "
                f"expected {mesh.dim}D matching mesh."
            )
        arc_est = float(np.sum(np.linalg.norm(np.diff(p_probe, axis=0), axis=1)))
        h_avg = float(np.median(mesh.edge_lengths)) if len(mesh.edge_lengths) > 0 else max(arc_est, 1.0)
        n_init = (
            self.n_panels
            if self.n_panels is not None
            else max(16, min(512, int(math.ceil(3.0 * arc_est / max(h_avg, 1e-12)))))
        )
        knots = np.linspace(t0, t1, n_init + 1)
        if self.split_at_cells:
            knots = _bisect_cell_crossings(self.gamma, knots, locator)

        dt = np.diff(knots)
        t_q = (knots[:-1, None] + dt[:, None] * s_ref[None, :]).ravel()
        w_t = (dt[:, None] * w_ref[None, :]).ravel()
        pts = _eval_curve_fn(self.gamma, t_q)
        dpts = (
            _eval_curve_fn(self.gamma_prime, t_q)
            if self.gamma_prime is not None
            else _fd_curve_prime(self.gamma, t_q, t0, t1)
        )
        speed = np.linalg.norm(dpts, axis=1)
        safe_speed = np.where(speed > 0.0, speed, 1.0)
        tangents = dpts / safe_speed[:, None]
        w_ds = w_t * speed
        return pts, w_ds, tangents

    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        mesh = space.mesh
        q_order = self._effective_quad_order(space, quad_order)
        kind, order, mi, d_vec = _resolve_curve_deriv_spec(
            mesh.dim,
            deriv_order=self.deriv_order,
            multi_index=self.multi_index,
            direction=self.direction,
            normalize_direction=self.normalize_direction,
        )

        if self._mode == "tag":
            self._assemble_tag(space, b, q_order, kind, order, mi, d_vec)
            return

        locator = _BatchPointLocator(space, tol=self.tol)
        pts, w_ds, tangents = self._build_quadrature_points(space, locator, q_order)
        g_vals = eval_scalar_field(self.g, pts)
        w_total = w_ds * g_vals

        matches_all = locator.locate_many(pts)

        # Group matched quadrature points by cell id for vectorized evaluation
        cell_refs: dict[int, list[np.ndarray]] = {}
        cell_w: dict[int, list[float]] = {}
        cell_tan: dict[int, list[np.ndarray]] = {}
        for q, matches in enumerate(matches_all):
            if not matches:
                if not self.allow_outside:
                    raise ValueError(
                        f"Curve quadrature point {pts[q].tolist()} lies outside the mesh "
                        "(pass `allow_outside=True` to clip curve segments outside the domain)."
                    )
                continue
            w_eff = float(w_total[q]) / len(matches)
            tq = tangents[q]
            for cid, ref_pt in matches:
                cell_refs.setdefault(cid, []).append(ref_pt)
                cell_w.setdefault(cid, []).append(w_eff)
                cell_tan.setdefault(cid, []).append(tq)

        if not cell_refs:
            return

        aff_map = AffineMap()
        sign = -1.0 if (order % 2 == 1) else 1.0
        need_hess = order >= 2
        need_d3 = order >= 3

        for cid, r_list in cell_refs.items():
            grp, loc = space.cell_group_for(cid)
            el = grp.element
            dofs = grp.cell_dofs[loc]
            ref_arr = np.vstack(r_list)
            w_arr = np.asarray(cell_w[cid], dtype=np.float64)
            tan_arr = np.vstack(cell_tan[cid])

            if kind == "curve_normal":
                d_vecs_c = np.column_stack([tan_arr[:, 1], -tan_arr[:, 0]])
            elif kind == "curve_tangent":
                d_vecs_c = tan_arr
            elif kind == "direction":
                assert d_vec is not None
                d_vecs_c = np.broadcast_to(d_vec[None, :], (len(w_arr), mesh.dim))
            else:
                d_vecs_c = None

            if order <= 3 and order <= el.max_supported_deriv:
                c_arr = np.array([cid], dtype=np.int64)
                geom = (
                    aff_map.evaluate(mesh, ref_arr, c_arr)
                    if grp.is_affine
                    else space.geometry_map.evaluate(mesh, ref_arr, c_arr, compute_hess=need_hess, compute_d3=need_d3)
                )
                tab = el.tabulate(ref_arr, max_deriv=order, subcell_ids=None)
                basis = el.pushforward(tab, geom, mesh, c_arr, is_affine=grp.is_affine, geometry_map=space.geometry_map)
                L_vals = _eval_directional_from_basis(basis, kind, order, mi, d_vecs_c)
                contrib = sign * (w_arr @ L_vals)
                np.add.at(b, dofs, contrib)
            else:
                from fem.transforms.jets import eval_interior_delta_basis

                k_use = "direction" if kind in ("curve_normal", "curve_tangent") else kind
                for qi in range(len(w_arr)):
                    dv_q = None if d_vecs_c is None else d_vecs_c[qi]
                    vals_q, dofs_q = eval_interior_delta_basis(
                        space, cid, ref_arr[qi], kind=k_use, order=order, multi_index=mi, d_vec=dv_q
                    )
                    np.add.at(b, dofs_q, float(w_arr[qi]) * vals_q)
