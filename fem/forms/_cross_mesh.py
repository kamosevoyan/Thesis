"""General 2D cross-mesh polygon-clipping assembly for non-matching trial/test spaces.

Supports arbitrary combinations of triangular and quadrilateral meshes (including non-matching
refinements, rotated/unstructured grids, macro C1/C2 elements with internal subcell creases,
and curved-boundary domains mapped by `BernadouCurvedMap`, `IsoparametricMap`, or
`CubicHermiteBoundaryMap`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csc_matrix

from fem.reference.quadrature import gauss_legendre_1d, recommended_quad_order, triangle_quadrature, validate_quad_order
from fem.transforms.geometry import AffineMap, FVSDiagonalMap, IsoparametricMap, quad_diagonal_intersections

if TYPE_CHECKING:
    from fem.elements.base import FiniteElement
    from fem.mesh.mesh import Mesh
    from fem.reference.quadrature import QuadratureRule
    from fem.space.function_space import FunctionSpace
    from fem.transforms.geometry import GeometryMap
    from fem.typing import BoolArray, FloatArray, IntArray, ScalarOrFn


@dataclass
class _PolyEdge:
    """Directed CCW boundary edge (straight or curved parametric sub-arc on its parent cell)."""

    p0: FloatArray
    p1: FloatArray
    ref0: FloatArray | None = None
    ref1: FloatArray | None = None
    s0: float = 0.0
    s1: float = 1.0
    is_curved: bool = False
    is_exterior: bool = False


def _ref_subcell_polygons(
    cell_type: str, is_macro: bool, macro_mode: str | None
) -> list[tuple[int | None, FloatArray]]:
    """Return `(subcell_id, ref_vertices)` for each smooth polynomial subcell of a 2D reference cell."""
    if not is_macro:
        if cell_type == "triangle":
            return [(None, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64))]
        if cell_type == "quad":
            return [(None, np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64))]
        raise ValueError(f"Unsupported 2D cell_type '{cell_type}'.")

    if cell_type == "triangle":
        if macro_mode == "tri_ps12":
            from fem.reference.quadrature import ps12_ref_subtriangles

            subtris, _ = ps12_ref_subtriangles()
            return [(i, subtris[i].copy()) for i in range(subtris.shape[0])]
        bary = np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        return [
            (0, np.stack([verts[0], verts[1], bary])),
            (1, np.stack([verts[1], verts[2], bary])),
            (2, np.stack([verts[2], verts[0], bary])),
        ]

    if cell_type == "quad":
        if macro_mode == "quad_diag":
            center = np.array([0.5, 0.5], dtype=np.float64)
            verts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
            return [
                (0, np.stack([verts[0], verts[1], center])),
                (1, np.stack([verts[1], verts[2], center])),
                (2, np.stack([verts[2], verts[3], center])),
                (3, np.stack([verts[3], verts[0], center])),
            ]
        if macro_mode in ("quad_grid_2", "quad_grid_3"):
            k = 2 if macro_mode == "quad_grid_2" else 3
            out: list[tuple[int | None, np.ndarray]] = []
            for ix in range(k):
                for iy in range(k):
                    x0, x1 = ix / k, (ix + 1) / k
                    y0, y1 = iy / k, (iy + 1) / k
                    out.append((ix * k + iy, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)))
            return out

    raise ValueError(f"Unsupported macro cell layout ({cell_type!r}, {macro_mode!r}).")


def _cell_map_is_straight_edged(grp_is_affine: bool, gmap: GeometryMap) -> bool:
    """Return True if every cell & macro subcell edge under `gmap` is guaranteed straight."""
    if grp_is_affine or isinstance(gmap, FVSDiagonalMap):
        return True
    if isinstance(gmap, IsoparametricMap) and gmap.degree == 1:
        return True
    return False


def _ensure_ccw_poly(verts: FloatArray) -> FloatArray:
    """Return vertices ordered counter-clockwise (positive signed area)."""
    x = verts[:, 0]
    y = verts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return verts[::-1].copy() if area2 < 0.0 else verts


def _clip_convex_poly_straight(subject: FloatArray, clip: FloatArray, tol: float = 1e-13) -> FloatArray:
    """Exact Sutherland-Hodgman intersection of two CCW convex 2D polygons."""
    out = subject
    n_clip = len(clip)
    for i in range(n_clip):
        if len(out) == 0:
            return out
        a = clip[i]
        b = clip[(i + 1) % n_clip]
        ex = b[0] - a[0]
        ey = b[1] - a[1]
        elen = float(np.hypot(ex, ey))
        if elen == 0.0:
            continue
        nx = -ey / elen
        ny = ex / elen
        eps = tol * elen

        n_in = len(out)
        nxt: list[np.ndarray] = []
        s = out[-1]
        ds = nx * (s[0] - a[0]) + ny * (s[1] - a[1])
        for j in range(n_in):
            e = out[j]
            de = nx * (e[0] - a[0]) + ny * (e[1] - a[1])
            s_in = ds >= -eps
            e_in = de >= -eps
            if e_in:
                if not s_in:
                    denom = ds - de
                    if abs(denom) > 0.0:
                        t = ds / denom
                        nxt.append(s + t * (e - s))
                nxt.append(e)
            elif s_in:
                denom = ds - de
                if abs(denom) > 0.0:
                    t = ds / denom
                    nxt.append(s + t * (e - s))
            s = e
            ds = de
        if not nxt:
            return np.empty((0, 2), dtype=np.float64)
        out = np.asarray(nxt, dtype=np.float64)
    return out


def _eval_edge_curve(
    mesh: Mesh, gmap: GeometryMap, cid: int, ref0: FloatArray, ref1: FloatArray, s_arr: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Evaluate physical points and d(phys)/ds along reference segment `ref0 -> ref1` at `s_arr`."""
    s_1d = np.asarray(s_arr, dtype=np.float64)
    ref_s = (1.0 - s_1d[:, None]) * ref0[None, :] + s_1d[:, None] * ref1[None, :]
    c_arr = np.array([cid], dtype=np.int64)
    geom = gmap.evaluate(mesh, ref_s, c_arr, compute_hess=False)
    dref = ref1 - ref0
    dphys_ds = np.einsum("qab,b->qa", geom.J[0], dref)
    return geom.phys_pts[0], dphys_ds


def _ref_edge_lies_on_mesh_boundary(
    mesh: Mesh, cid: int, ref0: FloatArray, ref1: FloatArray, tol: float = 1e-11
) -> bool:
    """Return True if reference segment `ref0 -> ref1` lies along a boundary edge of cell `cid`."""
    c2e = mesh.cell_to_edges[cid]
    ref_verts = mesh.ref_cell.vertices
    for le, (va, vb) in enumerate(mesh.ref_cell.local_edges):
        if not mesh.is_boundary_edge[c2e[le]]:
            continue
        pa, pb = ref_verts[va], ref_verts[vb]
        d = pb - pa
        d2 = float(np.dot(d, d))
        # Check both ref0 and ref1 are collinear with and lie on [pa, pb]
        c0 = abs(float((ref0[0] - pa[0]) * d[1] - (ref0[1] - pa[1]) * d[0]))
        c1 = abs(float((ref1[0] - pa[0]) * d[1] - (ref1[1] - pa[1]) * d[0]))
        if c0 <= tol * d2 and c1 <= tol * d2:
            t0 = float(np.dot(ref0 - pa, d)) / d2
            t1 = float(np.dot(ref1 - pa, d)) / d2
            if -tol <= t0 <= 1.0 + tol and -tol <= t1 <= 1.0 + tol:
                return True
    return False


def _build_subcell_edges(
    mesh: Mesh, gmap: GeometryMap, cid: int, ref_verts: FloatArray, straight_only: bool
) -> tuple[list[_PolyEdge], bool]:
    """Map a reference subcell polygon to CCW physical `_PolyEdge`s, detecting curved edges automatically."""
    m = len(ref_verts)
    c_arr = np.array([cid], dtype=np.int64)
    if straight_only:
        geom_v = gmap.evaluate(mesh, ref_verts, c_arr, compute_hess=False)
        phys_v = geom_v.phys_pts[0]
        # Ensure CCW
        area2 = float(np.sum(phys_v[:, 0] * np.roll(phys_v[:, 1], -1) - np.roll(phys_v[:, 0], -1) * phys_v[:, 1]))
        if area2 < 0.0:
            phys_v = phys_v[::-1].copy()
            ref_v = ref_verts[::-1].copy()
        else:
            ref_v = ref_verts
        edges = [_PolyEdge(p0=phys_v[k], p1=phys_v[(k + 1) % m]) for k in range(m)]
        return edges, False

    # Evaluate vertices and edge midpoints in one batched call to detect curvature
    mids_ref = 0.5 * (ref_verts + np.roll(ref_verts, -1, axis=0))
    both_ref = np.vstack([ref_verts, mids_ref])
    geom_b = gmap.evaluate(mesh, both_ref, c_arr, compute_hess=False)
    phys_v = geom_b.phys_pts[0, :m]
    phys_m = geom_b.phys_pts[0, m:]

    # Ensure CCW using sampled polygon (vertices + midpoints interleaved)
    ring = np.empty((2 * m, 2), dtype=np.float64)
    ring[0::2] = phys_v
    ring[1::2] = phys_m
    area2 = float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))
    if area2 < 0.0:
        ref_v = ref_verts[::-1].copy()
        phys_v = phys_v[::-1].copy()
        # Re-index midpoints for reversed edges: edge k of reversed connects old (m-1-k) -> (m-2-k)
        phys_m = np.roll(phys_m[::-1], -1, axis=0)
    else:
        ref_v = ref_verts

    edges_out: list[_PolyEdge] = []
    any_curved = False
    for k in range(m):
        k_next = (k + 1) % m
        p0 = phys_v[k]
        p1 = phys_v[k_next]
        chord_mid = 0.5 * (p0 + p1)
        elen = float(np.linalg.norm(p1 - p0))
        dev = float(np.linalg.norm(phys_m[k] - chord_mid))
        curved = dev > 1e-11 * max(elen, 1e-30)
        if curved:
            any_curved = True
            is_ext = _ref_edge_lies_on_mesh_boundary(mesh, cid, ref_v[k], ref_v[k_next])
            edges_out.append(
                _PolyEdge(
                    p0=p0, p1=p1, ref0=ref_v[k], ref1=ref_v[k_next], s0=0.0, s1=1.0, is_curved=True, is_exterior=is_ext
                )
            )
        else:
            edges_out.append(_PolyEdge(p0=p0, p1=p1))
    return edges_out, any_curved


def _clip_curved_edges_by_halfplane(
    edges: list[_PolyEdge],
    mesh: Mesh,
    gmap: GeometryMap,
    cid: int,
    a_pt: FloatArray,
    b_pt: FloatArray,
    tol: float = 1e-12,
) -> list[_PolyEdge]:
    """Clip a CCW sequence of straight/curved `_PolyEdge`s against the left half-plane of `a_pt -> b_pt`."""
    if not edges:
        return []
    ex = float(b_pt[0] - a_pt[0])
    ey = float(b_pt[1] - a_pt[1])
    elen = float(np.hypot(ex, ey))
    if elen == 0.0:
        return edges
    n_in = np.array([-ey / elen, ex / elen], dtype=np.float64)
    eps = tol * elen

    def _signed_dist(pt: np.ndarray) -> float:
        return float((pt[0] - a_pt[0]) * n_in[0] + (pt[1] - a_pt[1]) * n_in[1])

    kept: list[_PolyEdge] = []
    for e in edges:
        if not e.is_curved:
            d0 = _signed_dist(e.p0)
            d1 = _signed_dist(e.p1)
            in0 = d0 >= -eps
            in1 = d1 >= -eps
            if in0 and in1:
                kept.append(e)
            elif in0 and not in1:
                t = d0 / (d0 - d1)
                pm = e.p0 + t * (e.p1 - e.p0)
                if float(np.linalg.norm(pm - e.p0)) > eps:
                    kept.append(_PolyEdge(p0=e.p0, p1=pm))
            elif not in0 and in1:
                t = d0 / (d0 - d1)
                pm = e.p0 + t * (e.p1 - e.p0)
                if float(np.linalg.norm(e.p1 - pm)) > eps:
                    kept.append(_PolyEdge(p0=pm, p1=e.p1))
        else:
            assert e.ref0 is not None and e.ref1 is not None
            # Sample curve at 7 points to catch single or shallow double crossings
            s_samp = np.linspace(e.s0, e.s1, 7)
            pts_s, _ = _eval_edge_curve(mesh, gmap, cid, e.ref0, e.ref1, s_samp)
            d_s = (pts_s - a_pt[None, :]) @ n_in

            def _f_curve(sv: float, r0: np.ndarray = e.ref0, r1: np.ndarray = e.ref1) -> float:
                pt = _eval_edge_curve(mesh, gmap, cid, r0, r1, np.array([sv], dtype=np.float64))[0][0]
                return float((pt[0] - a_pt[0]) * n_in[0] + (pt[1] - a_pt[1]) * n_in[1])

            ds_tol = 1e-13 * (e.s1 - e.s0)
            knots = [e.s0]

            def _add_knot(sv: float) -> None:
                if sv - knots[-1] > ds_tol and e.s1 - sv > ds_tol:
                    knots.append(sv)

            for k in range(len(s_samp) - 1):
                sk = float(s_samp[k])
                sk1 = float(s_samp[k + 1])
                dk, dk1 = float(d_s[k]), float(d_s[k + 1])
                if abs(dk) <= eps:
                    _add_knot(sk)
                if abs(dk1) <= eps:
                    _add_knot(sk1)
                if (dk < -eps and dk1 > eps) or (dk > eps and dk1 < -eps):
                    fa = _f_curve(sk)
                    fb = _f_curve(sk1)
                    if fa == 0.0:
                        _add_knot(sk)
                    elif fb == 0.0:
                        _add_knot(sk1)
                    elif (fa < 0.0 and fb > 0.0) or (fa > 0.0 and fb < 0.0):
                        r_val = float(brentq(_f_curve, sk, sk1, xtol=1e-14, rtol=1e-14))
                        _add_knot(r_val)
            knots.append(e.s1)

            k_arr = np.asarray(knots, dtype=np.float64)
            mids = 0.5 * (k_arr[:-1] + k_arr[1:])
            pts_k, _ = _eval_edge_curve(mesh, gmap, cid, e.ref0, e.ref1, k_arr)
            pts_m, _ = _eval_edge_curve(mesh, gmap, cid, e.ref0, e.ref1, mids)
            d_m = (pts_m - a_pt[None, :]) @ n_in

            for k in range(len(mids)):
                if float(d_m[k]) >= -eps:
                    p_start = e.p0 if k == 0 else pts_k[k]
                    p_end = e.p1 if k == len(mids) - 1 else pts_k[k + 1]
                    kept.append(
                        _PolyEdge(
                            p0=p_start,
                            p1=p_end,
                            ref0=e.ref0,
                            ref1=e.ref1,
                            s0=float(k_arr[k]),
                            s1=float(k_arr[k + 1]),
                            is_curved=True,
                            is_exterior=e.is_exterior,
                        )
                    )

    if not kept:
        return []

    # Stitch disconnected boundary pieces with straight segments along the clipping line
    stitched: list[_PolyEdge] = []
    n_k = len(kept)
    stitch_tol = 1e-11 * max(elen, 1.0)
    for k in range(n_k):
        cur = kept[k]
        nxt = kept[(k + 1) % n_k]
        stitched.append(cur)
        if float(np.linalg.norm(nxt.p0 - cur.p1)) > stitch_tol:
            stitched.append(_PolyEdge(p0=cur.p1, p1=nxt.p0))

    # A valid closed region needs >= 3 straight edges, or >= 2 edges if at least one is curved
    if len(stitched) < 2 or (len(stitched) == 2 and not any(e.is_curved for e in stitched)):
        return []
    return stitched


def _quadrature_on_straight_poly(
    verts: FloatArray, q_tri: QuadratureRule, area_tol: float = 1e-15
) -> tuple[FloatArray, FloatArray]:
    """Generate exact physical quadrature `(phys_pts, weights)` on a convex polygon via fan triangulation."""
    m = len(verts)
    if m < 3:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    u = q_tri.points[:, 0:1]
    v = q_tri.points[:, 1:2]
    l0 = 1.0 - u - v
    v0 = verts[0]
    pts_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    for k in range(1, m - 1):
        v1 = verts[k]
        v2 = verts[k + 1]
        area2 = float((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]))
        if abs(area2) <= area_tol:
            continue
        pts_list.append(l0 * v0[None, :] + u * v1[None, :] + v * v2[None, :])
        wts_list.append(abs(area2) * q_tri.weights)
    if not pts_list:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(pts_list, axis=0), np.concatenate(wts_list, axis=0)


def _quadrature_on_curved_edges(
    edges: list[_PolyEdge],
    mesh: Mesh,
    gmap: GeometryMap,
    cid: int,
    q_tri: QuadratureRule,
    q1d: QuadratureRule,
    area_tol: float = 1e-15,
) -> tuple[FloatArray, FloatArray]:
    """Generate exact high-order physical quadrature on a CCW straight+curved boundary region."""
    if not edges:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)

    if not any(e.is_curved for e in edges):
        verts = np.array([e.p0 for e in edges], dtype=np.float64)
        return _quadrature_on_straight_poly(verts, q_tri, area_tol=area_tol)

    # Interior star point: average of vertices and curved edge midpoints (strictly inside even 2-edge lenses)
    sample_pts: list[np.ndarray] = []
    for e in edges:
        sample_pts.append(e.p0)
        if e.is_curved:
            assert e.ref0 is not None and e.ref1 is not None
            mid_p, _ = _eval_edge_curve(mesh, gmap, cid, e.ref0, e.ref1, np.array([0.5 * (e.s0 + e.s1)]))
            sample_pts.append(mid_p[0])
    center = np.mean(np.asarray(sample_pts, dtype=np.float64), axis=0)

    u = q_tri.points[:, 0:1]
    v = q_tri.points[:, 1:2]
    l0 = 1.0 - u - v
    r_pts = q1d.points[:, 0]
    r_wts = q1d.weights * r_pts  # Jacobian factor r dr for radial sector (1-r)*c + r*gamma(s)

    pts_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    tot_area = 0.0

    for e in edges:
        if not e.is_curved:
            area2 = float((e.p0[0] - center[0]) * (e.p1[1] - center[1]) - (e.p0[1] - center[1]) * (e.p1[0] - center[0]))
            if abs(area2) <= area_tol:
                continue
            pts_list.append(l0 * center[None, :] + u * e.p0[None, :] + v * e.p1[None, :])
            wts_list.append(area2 * q_tri.weights)
            tot_area += 0.5 * area2
        else:
            assert e.ref0 is not None and e.ref1 is not None
            ds = e.s1 - e.s0
            if abs(ds) <= 1e-14:
                continue
            s_q = e.s0 + ds * q1d.points[:, 0]
            w_s = ds * q1d.weights
            g_pts, g_der = _eval_edge_curve(mesh, gmap, cid, e.ref0, e.ref1, s_q)
            cross = (g_pts[:, 0] - center[0]) * g_der[:, 1] - (g_pts[:, 1] - center[1]) * g_der[:, 0]
            phys_grid = (1.0 - r_pts[:, None, None]) * center[None, None, :] + r_pts[:, None, None] * g_pts[None, :, :]
            w_grid = r_wts[:, None] * (w_s * cross)[None, :]
            pts_list.append(phys_grid.reshape(-1, 2))
            wts_list.append(w_grid.ravel())
            tot_area += float(np.sum(w_grid))

    if not pts_list or tot_area <= area_tol:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(pts_list, axis=0), np.concatenate(wts_list, axis=0)


def _clamp_ref_batch(cell_type: str, ref: FloatArray) -> FloatArray:
    """Clamp `(N_q, 2)` reference coordinates slightly inside the reference cell to eliminate roundoff drift."""
    if cell_type == "quad":
        return np.clip(ref, 0.0, 1.0)
    out = np.maximum(0.0, ref)
    s = out[:, 0] + out[:, 1]
    over = s > 1.0
    if np.any(over):
        out[over] /= s[over, None]
    return out


def _inverse_map_cell_batch(
    mesh: Mesh,
    gmap: GeometryMap,
    is_affine: bool,
    cid: int,
    phys_pts: FloatArray,
    subcell_id: int | None = None,
    fvs_centers: FloatArray | None = None,
) -> FloatArray:
    """Vectorized physical -> reference inverse map for `(N_q, 2)` points inside cell `cid`."""
    n_q = phys_pts.shape[0]
    if n_q == 0:
        return np.empty((0, 2), dtype=np.float64)

    cell_verts = mesh.points[mesh.cells[cid]]

    # 1. Exact closed-form inverse for affine triangles
    if mesh.cell_type == "triangle" and is_affine:
        e1 = cell_verts[1] - cell_verts[0]
        e2 = cell_verts[2] - cell_verts[0]
        det = float(e1[0] * e2[1] - e1[1] * e2[0])
        dx = phys_pts - cell_verts[0][None, :]
        xi = (dx[:, 0] * e2[1] - dx[:, 1] * e2[0]) / det
        eta = (e1[0] * dx[:, 1] - e1[1] * dx[:, 0]) / det
        return _clamp_ref_batch("triangle", np.stack([xi, eta], axis=-1))

    # 2. Exact closed-form piecewise-affine inverse for FVSDiagonalMap quads
    if mesh.cell_type == "quad" and isinstance(gmap, FVSDiagonalMap):
        center_phys = (
            fvs_centers[cid]
            if fvs_centers is not None
            else quad_diagonal_intersections(mesh.points, mesh.cells[cid : cid + 1])[0][0]
        )
        ref_verts = mesh.ref_cell.vertices
        ref_c = np.array([0.5, 0.5], dtype=np.float64)

        def _inv_subtri(m_id: int, pts_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            va = cell_verts[m_id]
            vb = cell_verts[(m_id + 1) % 4]
            e1 = vb - va
            e2 = center_phys - va
            det = float(e1[0] * e2[1] - e1[1] * e2[0])
            dx = pts_sub - va[None, :]
            l1 = (dx[:, 0] * e2[1] - dx[:, 1] * e2[0]) / det
            l2 = (e1[0] * dx[:, 1] - e1[1] * dx[:, 0]) / det
            l0 = 1.0 - l1 - l2
            ref_m = (
                l0[:, None] * ref_verts[m_id][None, :]
                + l1[:, None] * ref_verts[(m_id + 1) % 4][None, :]
                + l2[:, None] * ref_c[None, :]
            )
            min_bary = np.minimum(np.minimum(l0, l1), l2)
            return ref_m, min_bary

        if subcell_id is not None:
            ref_m, _ = _inv_subtri(int(subcell_id), phys_pts)
            return _clamp_ref_batch("quad", ref_m)

        # Unknown subcell (e.g. boundary points): choose subtriangle with largest minimum barycentric coord
        best_ref = np.empty((n_q, 2), dtype=np.float64)
        best_score = np.full(n_q, -np.inf, dtype=np.float64)
        for m_id in range(4):
            ref_m, score_m = _inv_subtri(m_id, phys_pts)
            better = score_m > best_score
            best_ref[better] = ref_m[better]
            best_score[better] = score_m[better]
        return _clamp_ref_batch("quad", best_ref)

    # 3. Vectorized Newton iteration for bilinear quads and curved triangles/quads
    if mesh.cell_type == "triangle":
        e1 = cell_verts[1] - cell_verts[0]
        e2 = cell_verts[2] - cell_verts[0]
        det = float(e1[0] * e2[1] - e1[1] * e2[0])
        dx = phys_pts - cell_verts[0][None, :]
        ref = _clamp_ref_batch(
            "triangle",
            np.stack(
                [(dx[:, 0] * e2[1] - dx[:, 1] * e2[0]) / det, (e1[0] * dx[:, 1] - e1[1] * dx[:, 0]) / det], axis=-1
            ),
        )
    else:
        ref = np.full((n_q, 2), 0.5, dtype=np.float64)

    c_arr = np.array([cid], dtype=np.int64)
    scale = max(float(np.linalg.norm(cell_verts.max(axis=0) - cell_verts.min(axis=0))), 1e-12)
    tol_phys = 1e-13 * scale
    for _ in range(15):
        geom = gmap.evaluate(mesh, ref, c_arr, compute_hess=False)
        res = phys_pts - geom.phys_pts[0]
        if float(np.max(np.abs(res))) <= tol_phys:
            break
        step = np.einsum("qab,qb->qa", geom.J_inv[0], res)
        ref = ref + step
    return _clamp_ref_batch(mesh.cell_type, ref)


def _cell_bboxes(space: FunctionSpace) -> tuple[FloatArray, FloatArray]:
    """Compute tight 2D bounding boxes `(bb_min, bb_max)` of shape `(n_cells, 2)` including curved arcs."""
    mesh = space.mesh
    n_c = mesh.n_cells
    bb_min = np.empty((n_c, 2), dtype=np.float64)
    bb_max = np.empty((n_c, 2), dtype=np.float64)
    aff = AffineMap()
    if mesh.cell_type == "triangle":
        sample_ref = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.0],
                [0.5, 0.5],
                [0.0, 0.5],
                [0.25, 0.0],
                [0.75, 0.0],
                [0.75, 0.25],
                [0.25, 0.75],
                [0.0, 0.75],
                [0.0, 0.25],
            ],
            dtype=np.float64,
        )
    else:
        sample_ref = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
                [0.5, 0.0],
                [1.0, 0.5],
                [0.5, 1.0],
                [0.0, 0.5],
                [0.25, 0.0],
                [0.75, 0.0],
                [1.0, 0.25],
                [1.0, 0.75],
                [0.75, 1.0],
                [0.25, 1.0],
                [0.0, 0.75],
                [0.0, 0.25],
            ],
            dtype=np.float64,
        )

    for grp in space.cell_groups():
        cids = grp.cell_ids
        gmap = aff if grp.is_affine else space.geometry_map
        if _cell_map_is_straight_edged(grp.is_affine, gmap):
            X = mesh.points[mesh.cells[cids]]
            bb_min[cids] = X.min(axis=1)
            bb_max[cids] = X.max(axis=1)
        else:
            pts = gmap.evaluate(mesh, sample_ref, cids, compute_hess=False).phys_pts
            pmin = pts.min(axis=1)
            pmax = pts.max(axis=1)
            pad = 0.05 * np.linalg.norm(pmax - pmin, axis=1, keepdims=True)
            bb_min[cids] = pmin - pad
            bb_max[cids] = pmax + pad
    return bb_min, bb_max


def _overlapping_bbox_pairs(
    bb_v_min: FloatArray, bb_v_max: FloatArray, bb_u_min: FloatArray, bb_u_max: FloatArray, pad: float = 1e-11
) -> list[IntArray]:
    """Return for each index `iv` in `0..len(bb_v_min)-1` the array of overlapping `iu` indices."""
    n_v = bb_v_min.shape[0]
    n_u = bb_u_min.shape[0]
    if n_v == 0 or n_u == 0:
        return [np.empty(0, dtype=np.int64) for _ in range(n_v)]

    # Use spatial sort-and-sweep on x-intervals so large meshes stay O(N log N + K)
    if n_v * n_u <= 250_000:
        ov = (
            (bb_v_min[:, None, 0] <= bb_u_max[None, :, 0] + pad)
            & (bb_v_max[:, None, 0] >= bb_u_min[None, :, 0] - pad)
            & (bb_v_min[:, None, 1] <= bb_u_max[None, :, 1] + pad)
            & (bb_v_max[:, None, 1] >= bb_u_min[None, :, 1] - pad)
        )
        return [np.flatnonzero(ov[iv]) for iv in range(n_v)]

    order_u = np.argsort(bb_u_min[:, 0])
    u_xmin = bb_u_min[order_u, 0]
    u_xmax = bb_u_max[order_u, 0]
    u_ymin = bb_u_min[order_u, 1]
    u_ymax = bb_u_max[order_u, 1]
    # Prefix max of u_xmax lets us prune left entries cleanly
    max_u_width = float(np.max(u_xmax - u_xmin))
    out: list[np.ndarray] = []
    for iv in range(n_v):
        lo_x = float(bb_v_min[iv, 0]) - pad - max_u_width
        hi_x = float(bb_v_max[iv, 0]) + pad
        i0 = int(np.searchsorted(u_xmin, lo_x, side="left"))
        i1 = int(np.searchsorted(u_xmin, hi_x, side="right"))
        if i1 <= i0:
            out.append(np.empty(0, dtype=np.int64))
            continue
        sl = slice(i0, i1)
        m = (
            (u_xmax[sl] >= float(bb_v_min[iv, 0]) - pad)
            & (u_ymin[sl] <= float(bb_v_max[iv, 1]) + pad)
            & (u_ymax[sl] >= float(bb_v_min[iv, 1]) - pad)
        )
        out.append(order_u[i0:i1][m])
    return out


def _clip_pair_and_quadrature(
    mesh_v: Mesh,
    gmap_v: GeometryMap,
    cid_v: int,
    edges_v: list[_PolyEdge],
    curved_v: bool,
    mesh_u: Mesh,
    gmap_u: GeometryMap,
    cid_u: int,
    edges_u: list[_PolyEdge],
    curved_u: bool,
    q_tri: QuadratureRule,
    q1d: QuadratureRule,
    area_tol: float,
) -> tuple[FloatArray, FloatArray]:
    """Compute exact intersection quadrature `(phys_pts, weights)` for subcell pair `(edges_v, edges_u)`."""
    if not curved_v and not curved_u:
        pv = np.array([e.p0 for e in edges_v], dtype=np.float64)
        pu = np.array([e.p0 for e in edges_u], dtype=np.float64)
        inter = _clip_convex_poly_straight(pv, pu)
        return _quadrature_on_straight_poly(inter, q_tri, area_tol=area_tol)

    if curved_v and not curved_u:
        cur = edges_v
        for eu in edges_u:
            cur = _clip_curved_edges_by_halfplane(cur, mesh_v, gmap_v, cid_v, eu.p0, eu.p1)
            if not cur:
                return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
        return _quadrature_on_curved_edges(cur, mesh_v, gmap_v, cid_v, q_tri, q1d, area_tol=area_tol)

    if not curved_v and curved_u:
        cur = edges_u
        for ev in edges_v:
            cur = _clip_curved_edges_by_halfplane(cur, mesh_u, gmap_u, cid_u, ev.p0, ev.p1)
            if not cur:
                return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
        return _quadrature_on_curved_edges(cur, mesh_u, gmap_u, cid_u, q_tri, q1d, area_tol=area_tol)

    # Both subcells have at least one curved edge:
    # Clip the polygon with fewer curved interior edges against the straight interior edges of the other.
    # Shared exterior curved boundary edges (on the same domain boundary) already bound both cells.
    u_has_curved_int = any(e.is_curved and not e.is_exterior for e in edges_u)
    v_has_curved_int = any(e.is_curved and not e.is_exterior for e in edges_v)

    if u_has_curved_int and not v_has_curved_int:
        subj_edges, subj_mesh, subj_gmap, subj_cid = edges_u, mesh_u, gmap_u, cid_u
        clip_edges, clip_mesh, clip_gmap, clip_cid = edges_v, mesh_v, gmap_v, cid_v
    else:
        subj_edges, subj_mesh, subj_gmap, subj_cid = edges_v, mesh_v, gmap_v, cid_v
        clip_edges, clip_mesh, clip_gmap, clip_cid = edges_u, mesh_u, gmap_u, cid_u

    cur = subj_edges
    for ec in clip_edges:
        if not ec.is_curved:
            cur = _clip_curved_edges_by_halfplane(cur, subj_mesh, subj_gmap, subj_cid, ec.p0, ec.p1)
        elif not ec.is_exterior:
            # Rare curved-interior vs curved-interior case: clip against refined chord segments
            assert ec.ref0 is not None and ec.ref1 is not None
            s_c = np.linspace(ec.s0, ec.s1, 5)
            pts_c, _ = _eval_edge_curve(clip_mesh, clip_gmap, clip_cid, ec.ref0, ec.ref1, s_c)
            for k in range(len(pts_c) - 1):
                cur = _clip_curved_edges_by_halfplane(cur, subj_mesh, subj_gmap, subj_cid, pts_c[k], pts_c[k + 1])
                if not cur:
                    break
        if not cur:
            return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return _quadrature_on_curved_edges(cur, subj_mesh, subj_gmap, subj_cid, q_tri, q1d, area_tol=area_tol)


def assemble_cross_mesh_laplacian_and_mass(
    test_space: FunctionSpace,
    trial_space: FunctionSpace,
    *,
    quad_order: int | None = None,
    need_mass: bool = False,
    mass_coeff: ScalarOrFn = 1.0,
) -> tuple[csc_matrix, csc_matrix | None]:
    """Assemble cross-mesh `B[i, j] = int (-Delta psi_i) phi_j dx` and optional `M[i, j] = int psi_i phi_j dx`."""
    mesh_v = test_space.mesh
    mesh_u = trial_space.mesh
    aff = AffineMap()

    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="ultra_weak_cross_mesh_assemble")

    bb_v_min, bb_v_max = _cell_bboxes(test_space)
    bb_u_min, bb_u_max = _cell_bboxes(trial_space)

    # Quick domain overlap guard
    dom_v_min, dom_v_max = bb_v_min.min(axis=0), bb_v_max.max(axis=0)
    dom_u_min, dom_u_max = bb_u_min.min(axis=0), bb_u_max.max(axis=0)
    dom_scale = max(float(np.linalg.norm(dom_v_max - dom_v_min)), float(np.linalg.norm(dom_u_max - dom_u_min)), 1e-12)
    if np.any(dom_v_min > dom_u_max + 1e-9 * dom_scale) or np.any(dom_u_min > dom_v_max + 1e-9 * dom_scale):
        raise ValueError(
            "Cross-mesh ultra-weak assembly failed: trial_space and test_space meshes have disjoint bounding boxes."
        )

    candidates = _overlapping_bbox_pairs(bb_v_min, bb_v_max, bb_u_min, bb_u_max, pad=1e-10 * dom_scale)
    area_tol = 1e-14 * (dom_scale**2)

    # Precompute FVS centers if either mesh uses FVSDiagonalMap
    fvs_v = (
        quad_diagonal_intersections(mesh_v.points, mesh_v.cells)[0]
        if isinstance(test_space.geometry_map, FVSDiagonalMap)
        else None
    )
    fvs_u = (
        quad_diagonal_intersections(mesh_u.points, mesh_u.cells)[0]
        if isinstance(trial_space.geometry_map, FVSDiagonalMap)
        else None
    )

    v_groups = test_space.cell_groups()
    u_groups = trial_space.cell_groups()

    # Prebuild subcell polygons & edge descriptions once per cell
    v_subcells: list[list[tuple[int | None, list[_PolyEdge], bool]]] = [None] * mesh_v.n_cells  # type: ignore[list-item]
    for grp_v in v_groups:
        el_v = grp_v.element
        gmap_v = aff if grp_v.is_affine else test_space.geometry_map
        st_v = _cell_map_is_straight_edged(grp_v.is_affine, gmap_v)
        ref_subs_v = _ref_subcell_polygons(mesh_v.cell_type, el_v.is_macro, el_v.macro_mode)
        for cid_v in grp_v.cell_ids:
            ci = int(cid_v)
            v_subcells[ci] = [(sid, *_build_subcell_edges(mesh_v, gmap_v, ci, rv, st_v)) for sid, rv in ref_subs_v]

    u_subcells: list[list[tuple[int | None, list[_PolyEdge], bool]]] = [None] * mesh_u.n_cells  # type: ignore[list-item]
    for grp_u in u_groups:
        el_u = grp_u.element
        gmap_u = aff if grp_u.is_affine else trial_space.geometry_map
        st_u = _cell_map_is_straight_edged(grp_u.is_affine, gmap_u)
        ref_subs_u = _ref_subcell_polygons(mesh_u.cell_type, el_u.is_macro, el_u.macro_mode)
        for cid_u in grp_u.cell_ids:
            ci = int(cid_u)
            u_subcells[ci] = [(sid, *_build_subcell_edges(mesh_u, gmap_u, ci, ru, st_u)) for sid, ru in ref_subs_u]

    # Stage 1: Clip all overlapping subcell pairs and collect physical quadrature batches per (cv, cu)
    # Record per-cell point lists so each cell's basis is tabulated & pushed forward ONCE across all overlaps!
    v_pts_per_cell: list[list[np.ndarray]] = [[] for _ in range(mesh_v.n_cells)]
    v_sid_per_cell: list[list[np.ndarray]] = [[] for _ in range(mesh_v.n_cells)]
    v_counts = np.zeros(mesh_v.n_cells, dtype=np.int64)

    u_pts_per_cell: list[list[np.ndarray]] = [[] for _ in range(mesh_u.n_cells)]
    u_sid_per_cell: list[list[np.ndarray]] = [[] for _ in range(mesh_u.n_cells)]
    u_counts = np.zeros(mesh_u.n_cells, dtype=np.int64)

    # List of (cid_v, v_s0, v_s1, cid_u, u_s0, u_s1, weights, mass_weights)
    pair_records: list[tuple[int, int, int, int, int, int, np.ndarray, np.ndarray | None]] = []
    total_overlap_area = 0.0
    from fem.forms.linear import eval_scalar_field

    if callable(mass_coeff):
        m_is_callable = True
        m_const = 1.0
    else:
        m_is_callable = False
        m_const = float(mass_coeff)

    for cv in range(mesh_v.n_cells):
        cands_u = candidates[cv]
        if len(cands_u) == 0:
            continue
        gi_v = int(test_space._cell_to_group[cv, 0])
        grp_v = v_groups[gi_v]
        el_v = grp_v.element
        gmap_v = aff if grp_v.is_affine else test_space.geometry_map

        for cu_raw in cands_u:
            cu = int(cu_raw)
            gi_u = int(trial_space._cell_to_group[cu, 0])
            grp_u = u_groups[gi_u]
            el_u = grp_u.element
            gmap_u = aff if grp_u.is_affine else trial_space.geometry_map

            v_tot_deg = 2 * el_v.degree if mesh_v.cell_type == "quad" else el_v.degree
            u_tot_deg = 2 * el_u.degree if mesh_u.cell_type == "quad" else el_u.degree
            q_ord = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    el_v,
                    required_deriv=2,
                    geometry_map=gmap_v,
                    base_order=max((grp_v.default_quad_order + 1) // 2 + u_tot_deg + 2, v_tot_deg + u_tot_deg + 2, 4),
                )
            )
            q_tri = triangle_quadrature(q_ord)
            q1d = gauss_legendre_1d(max(q_ord, 6))

            pair_pts_list: list[np.ndarray] = []
            pair_wts_list: list[np.ndarray] = []
            pair_sv_list: list[np.ndarray] = []
            pair_su_list: list[np.ndarray] = []

            for sid_v, ev_list, cv_curved in v_subcells[cv]:
                for sid_u, eu_list, cu_curved in u_subcells[cu]:
                    pts_p, wts_p = _clip_pair_and_quadrature(
                        mesh_v,
                        gmap_v,
                        cv,
                        ev_list,
                        cv_curved,
                        mesh_u,
                        gmap_u,
                        cu,
                        eu_list,
                        cu_curved,
                        q_tri,
                        q1d,
                        area_tol,
                    )
                    if len(wts_p) == 0:
                        continue
                    n_p = len(wts_p)
                    pair_pts_list.append(pts_p)
                    pair_wts_list.append(wts_p)
                    pair_sv_list.append(np.full(n_p, -1 if sid_v is None else int(sid_v), dtype=np.int64))
                    pair_su_list.append(np.full(n_p, -1 if sid_u is None else int(sid_u), dtype=np.int64))

            if not pair_wts_list:
                continue
            pts_pair = np.concatenate(pair_pts_list, axis=0)
            wts_pair = np.concatenate(pair_wts_list, axis=0)
            sv_pair = np.concatenate(pair_sv_list, axis=0)
            su_pair = np.concatenate(pair_su_list, axis=0)
            n_pair = len(wts_pair)
            total_overlap_area += float(np.sum(wts_pair))

            v0 = int(v_counts[cv])
            v1 = v0 + n_pair
            v_counts[cv] = v1
            v_pts_per_cell[cv].append(pts_pair)
            v_sid_per_cell[cv].append(sv_pair)

            u0 = int(u_counts[cu])
            u1 = u0 + n_pair
            u_counts[cu] = u1
            u_pts_per_cell[cu].append(pts_pair)
            u_sid_per_cell[cu].append(su_pair)

            if need_mass:
                if m_is_callable:
                    w_m_pair: np.ndarray | None = wts_pair * eval_scalar_field(mass_coeff, pts_pair)
                elif m_const != 1.0:
                    w_m_pair = wts_pair * m_const
                else:
                    w_m_pair = wts_pair
            else:
                w_m_pair = None

            pair_records.append((cv, v0, v1, cu, u0, u1, wts_pair, w_m_pair))

    if total_overlap_area <= area_tol:
        raise ValueError(
            "Cross-mesh ultra-weak assembly failed: trial_space and test_space meshes have zero geometric overlap."
        )

    # Stage 2: Evaluate test basis (-Delta psi, and optionally psi) ONCE per test cell
    lap_v_all: list[np.ndarray | None] = [None] * mesh_v.n_cells
    val_v_all: list[np.ndarray | None] = [None] * mesh_v.n_cells
    for cv in range(mesh_v.n_cells):
        if v_counts[cv] == 0:
            continue
        pts_v = np.concatenate(v_pts_per_cell[cv], axis=0)
        sids_v_raw = np.concatenate(v_sid_per_cell[cv], axis=0)
        gi_v = int(test_space._cell_to_group[cv, 0])
        grp_v = v_groups[gi_v]
        el_v = grp_v.element
        gmap_v = aff if grp_v.is_affine else test_space.geometry_map

        # Inverse map per subcell for FVSDiagonalMap (or all at once otherwise)
        if isinstance(gmap_v, FVSDiagonalMap):
            ref_v = np.empty_like(pts_v)
            for s_id in np.unique(sids_v_raw):
                sm = sids_v_raw == s_id
                ref_v[sm] = _inverse_map_cell_batch(
                    mesh_v, gmap_v, False, cv, pts_v[sm], subcell_id=int(s_id), fvs_centers=fvs_v
                )
        else:
            ref_v = _inverse_map_cell_batch(mesh_v, gmap_v, grp_v.is_affine, cv, pts_v, fvs_centers=fvs_v)

        c_arr = np.array([cv], dtype=np.int64)
        geom_v = (
            aff.evaluate(mesh_v, ref_v, c_arr)
            if grp_v.is_affine
            else test_space.geometry_map.evaluate(mesh_v, ref_v, c_arr, compute_hess=True)
        )
        sub_arg_v = sids_v_raw if el_v.is_macro else None
        tab_v = el_v.tabulate(ref_v, max_deriv=2, subcell_ids=sub_arg_v)
        bas_v = el_v.pushforward(
            tab_v, geom_v, mesh_v, c_arr, is_affine=grp_v.is_affine, geometry_map=test_space.geometry_map
        )
        assert bas_v.hess is not None
        lap_v_all[cv] = -(bas_v.hess[0, :, :, 0, 0] + bas_v.hess[0, :, :, 1, 1])
        if need_mass:
            val_v_all[cv] = bas_v.values[0]

    # Stage 3: Evaluate trial basis (phi) ONCE per trial cell
    val_u_all: list[np.ndarray | None] = [None] * mesh_u.n_cells
    for cu in range(mesh_u.n_cells):
        if u_counts[cu] == 0:
            continue
        pts_u = np.concatenate(u_pts_per_cell[cu], axis=0)
        sids_u_raw = np.concatenate(u_sid_per_cell[cu], axis=0)
        gi_u = int(trial_space._cell_to_group[cu, 0])
        grp_u = u_groups[gi_u]
        el_u = grp_u.element
        gmap_u = aff if grp_u.is_affine else trial_space.geometry_map

        if isinstance(gmap_u, FVSDiagonalMap):
            ref_u = np.empty_like(pts_u)
            for s_id in np.unique(sids_u_raw):
                sm = sids_u_raw == s_id
                ref_u[sm] = _inverse_map_cell_batch(
                    mesh_u, gmap_u, False, cu, pts_u[sm], subcell_id=int(s_id), fvs_centers=fvs_u
                )
        else:
            ref_u = _inverse_map_cell_batch(mesh_u, gmap_u, grp_u.is_affine, cu, pts_u, fvs_centers=fvs_u)

        c_arr = np.array([cu], dtype=np.int64)
        geom_u = (
            aff.evaluate(mesh_u, ref_u, c_arr)
            if grp_u.is_affine
            else trial_space.geometry_map.evaluate(mesh_u, ref_u, c_arr, compute_hess=False)
        )
        sub_arg_u = sids_u_raw if el_u.is_macro else None
        tab_u = el_u.tabulate(ref_u, max_deriv=0, subcell_ids=sub_arg_u)
        bas_u = el_u.pushforward(
            tab_u, geom_u, mesh_u, c_arr, is_affine=grp_u.is_affine, geometry_map=trial_space.geometry_map
        )
        val_u_all[cu] = bas_u.values[0]

    # Stage 4: Contract local (B_el, M_el) blocks and assemble global CSC matrices
    rows_b: list[np.ndarray] = []
    cols_b: list[np.ndarray] = []
    vals_b: list[np.ndarray] = []
    vals_m: list[np.ndarray] = []

    for cv, v0, v1, cu, u0, u1, w_p, w_m in pair_records:
        gi_v, loc_v = int(test_space._cell_to_group[cv, 0]), int(test_space._cell_to_group[cv, 1])
        gi_u, loc_u = int(trial_space._cell_to_group[cu, 0]), int(trial_space._cell_to_group[cu, 1])
        dofs_v = v_groups[gi_v].cell_dofs[loc_v]
        dofs_u = u_groups[gi_u].cell_dofs[loc_u]
        lv = lap_v_all[cv]
        vu = val_u_all[cu]
        assert lv is not None and vu is not None
        B_el = np.einsum("qi,qj,q->ij", lv[v0:v1], vu[u0:u1], w_p)
        rows_b.append(np.repeat(dofs_v, len(dofs_u)))
        cols_b.append(np.tile(dofs_u, len(dofs_v)))
        vals_b.append(B_el.ravel())
        if need_mass:
            vv = val_v_all[cv]
            assert vv is not None and w_m is not None
            M_el = np.einsum("qi,qj,q->ij", vv[v0:v1], vu[u0:u1], w_m)
            vals_m.append(M_el.ravel())

    r_all = np.concatenate(rows_b)
    c_all = np.concatenate(cols_b)
    B_mat = csc_matrix(
        (np.concatenate(vals_b), (r_all, c_all)), shape=(test_space.n_dofs, trial_space.n_dofs), dtype=np.float64
    )
    M_mat = (
        csc_matrix(
            (np.concatenate(vals_m), (r_all, c_all)), shape=(test_space.n_dofs, trial_space.n_dofs), dtype=np.float64
        )
        if need_mass
        else None
    )
    return B_mat, M_mat


def _edge_macro_intervals(macro_mode: str | None) -> list[tuple[float, float, int]]:
    """Return `(s_a, s_b, slot_idx)` smooth parameter sub-intervals along a 1D boundary edge."""
    if macro_mode == "quad_grid_3":
        return [(0.0, 1.0 / 3.0, 0), (1.0 / 3.0, 2.0 / 3.0, 1), (2.0 / 3.0, 1.0, 2)]
    if macro_mode == "quad_grid_2":
        return [(0.0, 0.5, 0), (0.5, 1.0, 1)]
    if macro_mode == "tri_ps12":
        return [(0.0, 0.5, 0), (0.5, 1.0, 1)]
    return [(0.0, 1.0, 0)]


def _project_point_onto_facet_param(
    mesh: Mesh, gmap: GeometryMap, is_straight: bool, cid: int, le: int, pt: FloatArray
) -> tuple[float, float]:
    """Return `(s_clamped, phys_dist)` projecting physical `pt` onto local edge `le` of cell `cid` (`s in [0, 1]`)."""
    va, vb = mesh.ref_cell.local_edges[le]
    ref_a = mesh.ref_cell.vertices[va]
    ref_b = mesh.ref_cell.vertices[vb]
    if is_straight:
        pa = mesh.points[mesh.cells[cid, va]]
        pb = mesh.points[mesh.cells[cid, vb]]
        d = pb - pa
        d2 = float(np.dot(d, d))
        if d2 == 0.0:
            return 0.0, float(np.linalg.norm(pt - pa))
        s = float(np.clip(np.dot(pt - pa, d) / d2, 0.0, 1.0))
        proj = pa + s * d
        return s, float(np.linalg.norm(pt - proj))

    # Curved edge: coarse sample + damped Newton on g(s) = gamma'(s) . (gamma(s) - pt) = 0
    s_grid = np.linspace(0.0, 1.0, 9)
    pts_g, _ = _eval_edge_curve(mesh, gmap, cid, ref_a, ref_b, s_grid)
    dists2 = np.sum((pts_g - pt[None, :]) ** 2, axis=1)
    s = float(s_grid[int(np.argmin(dists2))])
    for _ in range(10):
        p_s, dp_s = _eval_edge_curve(mesh, gmap, cid, ref_a, ref_b, np.array([s]))
        diff = p_s[0] - pt
        tan = dp_s[0]
        denom = float(np.dot(tan, tan))
        if denom == 0.0:
            break
        step = -float(np.dot(diff, tan)) / denom
        s_new = float(np.clip(s + step, 0.0, 1.0))
        if abs(s_new - s) < 1e-13:
            s = s_new
            break
        s = s_new
    p_fin, _ = _eval_edge_curve(mesh, gmap, cid, ref_a, ref_b, np.array([s]))
    return s, float(np.linalg.norm(p_fin[0] - pt))


def assemble_cross_mesh_neumann_coupling_and_gram(
    test_space: FunctionSpace, trial_space: FunctionSpace, neu_mask: BoolArray, *, quad_order: int | None = None
) -> tuple[csc_matrix, csc_matrix]:
    """Assemble cross-mesh Neumann `B_neu[i, j] = int_{Gamma_N} (dpsi_i/dn) phi_j ds` and test-space `G_neu`."""
    mesh_v = test_space.mesh
    mesh_u = trial_space.mesh
    bnd_v = np.where(neu_mask & mesh_v.is_boundary_edge)[0]
    if len(bnd_v) == 0:
        return (
            csc_matrix((test_space.n_dofs, trial_space.n_dofs), dtype=np.float64),
            csc_matrix((test_space.n_dofs, test_space.n_dofs), dtype=np.float64),
        )

    aff = AffineMap()
    v_groups = test_space.cell_groups()
    u_groups = trial_space.cell_groups()
    sub_map = (1, 2, 0)
    ps12_edge_subs = ((2, 3), (5, 4), (0, 1))

    # 1. Assemble G_neu purely on test_space
    cp_v = mesh_v.edge_to_cells[bnd_v, 0]
    lep_v = mesh_v.edge_local_idx[bnd_v, 0]
    chord_n_v = mesh_v.facet_outward_normals[bnd_v]
    lengths_v = mesh_v.edge_lengths[bnd_v]
    h_all_v = (
        mesh_v.triangle_inradii()[cp_v] if mesh_v.cell_type == "triangle" else mesh_v.cell_measures[cp_v] / lengths_v
    )

    rows_g: list[np.ndarray] = []
    cols_g: list[np.ndarray] = []
    vals_g: list[np.ndarray] = []

    def _subcell_id_for_edge(mesh: Mesh, el: FiniteElement, le: int, slot: int, n_q: int) -> IntArray | None:
        if el.macro_mode == "tri_ps12":
            return np.full(n_q, ps12_edge_subs[le][slot], dtype=np.int64)
        if mesh.cell_type == "triangle" and el.is_macro:
            return np.full(n_q, sub_map[le], dtype=np.int64)
        if el.macro_mode == "quad_diag":
            return np.full(n_q, le, dtype=np.int64)
        return None

    # Compute boundary edge bounding boxes for broad-phase 1D matching
    def _facet_bboxes(space: FunctionSpace, facet_ids: IntArray) -> tuple[FloatArray, FloatArray]:
        m = space.mesh
        nf = len(facet_ids)
        bmin = np.empty((nf, 2), dtype=np.float64)
        bmax = np.empty((nf, 2), dtype=np.float64)
        s_s = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
        grps = space.cell_groups()
        for k, fid in enumerate(facet_ids):
            cid = int(m.edge_to_cells[fid, 0])
            le = int(m.edge_local_idx[fid, 0])
            gi = int(space._cell_to_group[cid, 0])
            grp = grps[gi]
            gmap = aff if grp.is_affine else space.geometry_map
            if _cell_map_is_straight_edged(grp.is_affine, gmap):
                pts_e = m.points[m.edges[fid]]
                bmin[k] = pts_e.min(axis=0)
                bmax[k] = pts_e.max(axis=0)
            else:
                ref_s = m.ref_cell.edge_map(le, s_s)
                pts_e = gmap.evaluate(m, ref_s, np.array([cid], dtype=np.int64), compute_hess=False).phys_pts[0]
                pmin, pmax = pts_e.min(axis=0), pts_e.max(axis=0)
                pad_e = 0.05 * float(np.linalg.norm(pmax - pmin))
                bmin[k] = pmin - pad_e
                bmax[k] = pmax + pad_e
        return bmin, bmax

    bnd_u = np.where(mesh_u.is_boundary_edge)[0]
    fb_v_min, fb_v_max = _facet_bboxes(test_space, bnd_v)
    fb_u_min, fb_u_max = _facet_bboxes(trial_space, bnd_u)
    dom_scale = max(
        float(np.linalg.norm(fb_v_max.max(axis=0) - fb_v_min.min(axis=0))),
        float(np.linalg.norm(fb_u_max.max(axis=0) - fb_u_min.min(axis=0))),
        1e-12,
    )
    facet_cands = _overlapping_bbox_pairs(fb_v_min, fb_v_max, fb_u_min, fb_u_max, pad=1e-4 * dom_scale)

    fvs_u = (
        quad_diagonal_intersections(mesh_u.points, mesh_u.cells)[0]
        if isinstance(trial_space.geometry_map, FVSDiagonalMap)
        else None
    )

    rows_b: list[np.ndarray] = []
    cols_b: list[np.ndarray] = []
    vals_b: list[np.ndarray] = []

    for kv, fid_v in enumerate(bnd_v):
        cv = int(cp_v[kv])
        le_v = int(lep_v[kv])
        gi_v, loc_v = int(test_space._cell_to_group[cv, 0]), int(test_space._cell_to_group[cv, 1])
        grp_v = v_groups[gi_v]
        el_v = grp_v.element
        gmap_v = aff if grp_v.is_affine else test_space.geometry_map
        st_v = _cell_map_is_straight_edged(grp_v.is_affine, gmap_v)
        dofs_v = grp_v.cell_dofs[loc_v]

        # G_neu contribution for facet fid_v
        q_ord_g = (
            quad_order
            if quad_order is not None
            else recommended_quad_order(
                el_v,
                required_deriv=1,
                geometry_map=gmap_v,
                base_order=max(2 * el_v.degree + 4, grp_v.default_quad_order, 4),
            )
        )
        q1d_g = gauss_legendre_1d(q_ord_g)
        c_arr_v = np.array([cv], dtype=np.int64)
        va_v, vb_v = mesh_v.ref_cell.local_edges[le_v]
        dxi_v = mesh_v.ref_cell.vertices[vb_v] - mesh_v.ref_cell.vertices[va_v]

        for sa_v, sb_v, slot_v in _edge_macro_intervals(el_v.macro_mode):
            ds_v = sb_v - sa_v
            s_q = sa_v + ds_v * q1d_g.points[:, 0]
            w_q = ds_v * q1d_g.weights
            ref_s = mesh_v.ref_cell.edge_map(le_v, s_q)
            geom_v = (
                aff.evaluate(mesh_v, ref_s, c_arr_v)
                if grp_v.is_affine
                else test_space.geometry_map.evaluate(mesh_v, ref_s, c_arr_v, compute_hess=False)
            )
            if grp_v.is_affine:
                ds_det = np.full(len(s_q), lengths_v[kv], dtype=np.float64)
                n_sub = np.broadcast_to(chord_n_v[kv][None, :], (len(s_q), 2)).copy()
            else:
                dx_ds = np.einsum("qab,b->qa", geom_v.J[0], dxi_v)
                ds_det = np.linalg.norm(dx_ds, axis=-1)
                t_hat = dx_ds / ds_det[:, None]
                n_cand = np.stack([t_hat[:, 1], -t_hat[:, 0]], axis=-1)
                dot = np.sum(n_cand * chord_n_v[kv][None, :], axis=-1, keepdims=True)
                n_sub = np.where(dot >= 0.0, n_cand, -n_cand)

            tab_v = el_v.tabulate(
                ref_s, max_deriv=1, subcell_ids=_subcell_id_for_edge(mesh_v, el_v, le_v, slot_v, len(s_q))
            )
            bas_v = el_v.pushforward(
                tab_v, geom_v, mesh_v, c_arr_v, is_affine=grp_v.is_affine, geometry_map=test_space.geometry_map
            )
            assert bas_v.grads is not None
            dnb = np.einsum("qia,qa->qi", bas_v.grads[0], n_sub)
            w_ds = ds_det * w_q
            G_loc = np.einsum("qi,qj,q->ij", dnb, dnb, w_ds) / float(h_all_v[kv])
            rows_g.append(np.repeat(dofs_v, len(dofs_v)))
            cols_g.append(np.tile(dofs_v, len(dofs_v)))
            vals_g.append(G_loc.ravel())

        # B_neu cross-mesh 1D segment intersection against overlapping boundary facets of trial_space
        v_intervals = _edge_macro_intervals(el_v.macro_mode)
        for ku_idx in facet_cands[kv]:
            fid_u = int(bnd_u[int(ku_idx)])
            cu = int(mesh_u.edge_to_cells[fid_u, 0])
            le_u = int(mesh_u.edge_local_idx[fid_u, 0])
            gi_u, loc_u = int(trial_space._cell_to_group[cu, 0]), int(trial_space._cell_to_group[cu, 1])
            grp_u = u_groups[gi_u]
            el_u = grp_u.element
            gmap_u = aff if grp_u.is_affine else trial_space.geometry_map
            dofs_u = grp_u.cell_dofs[loc_u]

            # Quick normal compatibility filter (skip opposite-facing boundary edges near thin tips)
            if float(np.dot(chord_n_v[kv], mesh_u.facet_outward_normals[fid_u])) < 0.25:
                continue

            q_ord_b = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    el_v,
                    required_deriv=1,
                    geometry_map=gmap_v,
                    base_order=max(
                        (grp_v.default_quad_order + 1) // 2 + el_u.degree + 2, el_v.degree + el_u.degree + 4, 4
                    ),
                )
            )
            q1d_b = gauss_legendre_1d(q_ord_b)
            u_intervals = _edge_macro_intervals(el_u.macro_mode)
            c_arr_u = np.array([cu], dtype=np.int64)
            dist_tol = max(1e-2 * float(lengths_v[kv]), 1e-2 * float(mesh_u.edge_lengths[fid_u]), 1e-8 * dom_scale)

            for sa_u, sb_u, slot_u in u_intervals:
                ref_u_ends = mesh_u.ref_cell.edge_map(le_u, np.array([sa_u, sb_u], dtype=np.float64))
                pts_u_ends = gmap_u.evaluate(mesh_u, ref_u_ends, c_arr_u, compute_hess=False).phys_pts[0]
                s0_p, _ = _project_point_onto_facet_param(mesh_v, gmap_v, st_v, cv, le_v, pts_u_ends[0])
                s1_p, _ = _project_point_onto_facet_param(mesh_v, gmap_v, st_v, cv, le_v, pts_u_ends[1])
                lo_u, hi_u = (s0_p, s1_p) if s0_p <= s1_p else (s1_p, s0_p)
                if hi_u - lo_u <= 1e-12:
                    continue

                for sa_v, sb_v, slot_v in v_intervals:
                    s_lo = max(sa_v, lo_u)
                    s_hi = min(sb_v, hi_u)
                    if s_hi - s_lo <= 1e-12:
                        continue

                    # Verify overlap midpoint actually lies on trial facet (rejects parallel non-coincident edges)
                    s_mid = 0.5 * (s_lo + s_hi)
                    p_mid = gmap_v.evaluate(
                        mesh_v, mesh_v.ref_cell.edge_map(le_v, np.array([s_mid])), c_arr_v, compute_hess=False
                    ).phys_pts[0, 0]
                    st_u = _cell_map_is_straight_edged(grp_u.is_affine, gmap_u)
                    _, d_mid = _project_point_onto_facet_param(mesh_u, gmap_u, st_u, cu, le_u, p_mid)
                    if d_mid > dist_tol:
                        continue

                    ds_sub = s_hi - s_lo
                    s_q = s_lo + ds_sub * q1d_b.points[:, 0]
                    w_q = ds_sub * q1d_b.weights
                    ref_sv = mesh_v.ref_cell.edge_map(le_v, s_q)
                    geom_v = (
                        aff.evaluate(mesh_v, ref_sv, c_arr_v)
                        if grp_v.is_affine
                        else test_space.geometry_map.evaluate(mesh_v, ref_sv, c_arr_v, compute_hess=False)
                    )
                    if grp_v.is_affine:
                        ds_det = np.full(len(s_q), lengths_v[kv], dtype=np.float64)
                        n_sub = np.broadcast_to(chord_n_v[kv][None, :], (len(s_q), 2)).copy()
                    else:
                        dx_ds = np.einsum("qab,b->qa", geom_v.J[0], dxi_v)
                        ds_det = np.linalg.norm(dx_ds, axis=-1)
                        t_hat = dx_ds / ds_det[:, None]
                        n_cand = np.stack([t_hat[:, 1], -t_hat[:, 0]], axis=-1)
                        dot = np.sum(n_cand * chord_n_v[kv][None, :], axis=-1, keepdims=True)
                        n_sub = np.where(dot >= 0.0, n_cand, -n_cand)

                    tab_v = el_v.tabulate(
                        ref_sv, max_deriv=1, subcell_ids=_subcell_id_for_edge(mesh_v, el_v, le_v, slot_v, len(s_q))
                    )
                    bas_v = el_v.pushforward(
                        tab_v, geom_v, mesh_v, c_arr_v, is_affine=grp_v.is_affine, geometry_map=test_space.geometry_map
                    )
                    assert bas_v.grads is not None
                    dnb = np.einsum("qia,qa->qi", bas_v.grads[0], n_sub)

                    # Pull physical boundary quadrature points back to trial cell cu
                    phys_q = geom_v.phys_pts[0]
                    ref_u = _inverse_map_cell_batch(
                        mesh_u, gmap_u, grp_u.is_affine, cu, phys_q, subcell_id=None, fvs_centers=fvs_u
                    )
                    geom_u = (
                        aff.evaluate(mesh_u, ref_u, c_arr_u)
                        if grp_u.is_affine
                        else trial_space.geometry_map.evaluate(mesh_u, ref_u, c_arr_u, compute_hess=False)
                    )
                    tab_u = el_u.tabulate(
                        ref_u, max_deriv=0, subcell_ids=_subcell_id_for_edge(mesh_u, el_u, le_u, slot_u, len(s_q))
                    )
                    bas_u = el_u.pushforward(
                        tab_u, geom_u, mesh_u, c_arr_u, is_affine=grp_u.is_affine, geometry_map=trial_space.geometry_map
                    )

                    w_ds = ds_det * w_q
                    B_loc = np.einsum("qi,qj,q->ij", dnb, bas_u.values[0], w_ds)
                    rows_b.append(np.repeat(dofs_v, len(dofs_u)))
                    cols_b.append(np.tile(dofs_u, len(dofs_v)))
                    vals_b.append(B_loc.ravel())

    B_neu = (
        csc_matrix(
            (np.concatenate(vals_b), (np.concatenate(rows_b), np.concatenate(cols_b))),
            shape=(test_space.n_dofs, trial_space.n_dofs),
            dtype=np.float64,
        )
        if vals_b
        else csc_matrix((test_space.n_dofs, trial_space.n_dofs), dtype=np.float64)
    )
    G_neu = csc_matrix(
        (np.concatenate(vals_g), (np.concatenate(rows_g), np.concatenate(cols_g))),
        shape=(test_space.n_dofs, test_space.n_dofs),
        dtype=np.float64,
    )
    return B_neu, G_neu
