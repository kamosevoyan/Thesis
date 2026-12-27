"""Curved C2-conforming triangular elements (Zenisek 1978 / Bernadou) in Proriol-Dubiner basis."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import mpmath as mp
import numpy as np

from fem.elements.base import DofLayout, FiniteElement, PhysicalBasis, Tabulation, validate_curved_geometry_map
from fem.elements.c2_elements import _C4_VERTEX_DOFS, _CT3_EDGE_DOFS, _CT3_EDGE_S, ZenisekP9
from fem.reference.cells import REFERENCE_TRIANGLE

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryData, GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray


def _eval_jacobi_table_f64(n_max: int, alpha: int, beta: float, x: FloatArray, deriv: int = 0) -> list[FloatArray]:
    """Evaluate 1D Jacobi polynomials P_n^{(alpha, beta)}(x) and derivatives 0..deriv."""
    out = [np.zeros((n_max + 1, *x.shape), dtype=np.float64) for _ in range(deriv + 1)]
    out[0][0] = 1.0
    if n_max >= 1:
        out[0][1] = 0.5 * (alpha - beta + (alpha + beta + 2.0) * x)
    for n in range(1, n_max):
        ab = alpha + beta
        a1 = 2.0 * (n + 1) * (n + ab + 1) * (2 * n + ab)
        a2 = (2 * n + ab + 1) * (alpha * alpha - beta * beta)
        a3 = (2 * n + ab) * (2 * n + ab + 1) * (2 * n + ab + 2)
        a4 = 2.0 * (n + alpha) * (n + beta) * (2 * n + ab + 2)
        out[0][n + 1] = ((a2 + a3 * x) * out[0][n] - a4 * out[0][n - 1]) / a1
    if deriv >= 1 and n_max >= 1:
        sub = _eval_jacobi_table_f64(n_max - 1, alpha + 1, beta + 1, x, deriv=deriv - 1)
        for d_ord in range(1, deriv + 1):
            for n in range(d_ord, n_max + 1):
                out[d_ord][n] = 0.5 * (n + alpha + beta + 1.0) * sub[d_ord - 1][n - 1]
    return out


def dubiner_derivs_batch(deg: int, ref_pts: ArrayLike, max_deriv: int = 3) -> dict[tuple[int, int], FloatArray]:
    """Evaluate L2-orthonormal Proriol-Dubiner basis on REFERENCE_TRIANGLE up to derivative order `max_deriv`.

    Uses the division-free polynomial 3-term recurrence in `(u, v)` so evaluation near
    the collapsed Duffy apex `(0, 1)` is exact and free of coordinate singularities.
    """
    pts = np.asarray(ref_pts, dtype=np.float64)
    u = pts[:, 0]
    v = pts[:, 1]
    z = 2.0 * u + v - 1.0
    w = 1.0 - v
    w2 = w * w
    n_pts = len(u)

    Q = {
        (a, b): np.zeros((deg + 1, n_pts), dtype=np.float64)
        for a in range(max_deriv + 1)
        for b in range(max_deriv + 1 - a)
    }
    Q[(0, 0)][0] = 1.0
    if deg >= 1:
        Q[(0, 0)][1] = z
        if max_deriv >= 1:
            Q[(1, 0)][1] = 2.0
            Q[(0, 1)][1] = 1.0

    for n in range(1, deg):
        inv_np1 = 1.0 / (n + 1.0)
        c1 = (2 * n + 1.0) * inv_np1
        c2 = float(n) * inv_np1
        Q[(0, 0)][n + 1] = c1 * z * Q[(0, 0)][n] - c2 * w2 * Q[(0, 0)][n - 1]
        for order in range(1, max_deriv + 1):
            for a in range(order, -1, -1):
                b = order - a
                t1 = z * Q[(a, b)][n]
                if a >= 1:
                    t1 = t1 + 2.0 * a * Q[(a - 1, b)][n]
                if b >= 1:
                    t1 = t1 + b * Q[(a, b - 1)][n]
                t2 = w2 * Q[(a, b)][n - 1]
                if b >= 1:
                    t2 = t2 - 2.0 * b * w * Q[(a, b - 1)][n - 1]
                if b >= 2:
                    t2 = t2 + (b * (b - 1)) * Q[(a, b - 2)][n - 1]
                Q[(a, b)][n + 1] = c1 * t1 - c2 * t2

    s = 2.0 * v - 1.0
    R_tbl = {
        i: [row * (2.0**k) for k, row in enumerate(_eval_jacobi_table_f64(deg - i, 2 * i + 1, 0.0, s, deriv=max_deriv))]
        for i in range(deg + 1)
    }
    n_modes = (deg + 1) * (deg + 2) // 2
    res = {
        (a, b): np.empty((n_pts, n_modes), dtype=np.float64)
        for a in range(max_deriv + 1)
        for b in range(max_deriv + 1 - a)
    }
    idx = 0
    for k_tot in range(deg + 1):
        for i in range(k_tot + 1):
            j = k_tot - i
            nf = math.sqrt((2 * i + 1) * (2 * i + 2 * j + 2))
            for a in range(max_deriv + 1):
                for b in range(max_deriv + 1 - a):
                    val = np.zeros(n_pts, dtype=np.float64)
                    for m in range(b + 1):
                        val += math.comb(b, m) * Q[(a, b - m)][i] * R_tbl[i][m][j]
                    res[(a, b)][:, idx] = nf * val
            idx += 1
    return res


def _eval_jacobi_table_mp(n_max: int, alpha: int, beta: int, x: mp.mpf, deriv: int = 0) -> list[list[mp.mpf]]:
    out = [[mp.mpf(0)] * (n_max + 1) for _ in range(deriv + 1)]
    out[0][0] = mp.mpf(1)
    if n_max >= 1:
        out[0][1] = mp.mpf("0.5") * (alpha - beta + (alpha + beta + 2) * x)
    for n in range(1, n_max):
        ab = alpha + beta
        a1 = 2 * (n + 1) * (n + ab + 1) * (2 * n + ab)
        a2 = (2 * n + ab + 1) * (alpha * alpha - beta * beta)
        a3 = (2 * n + ab) * (2 * n + ab + 1) * (2 * n + ab + 2)
        a4 = 2 * (n + alpha) * (n + beta) * (2 * n + ab + 2)
        out[0][n + 1] = ((a2 + a3 * x) * out[0][n] - a4 * out[0][n - 1]) / a1
    if deriv >= 1 and n_max >= 1:
        sub = _eval_jacobi_table_mp(n_max - 1, alpha + 1, beta + 1, x, deriv=deriv - 1)
        for d_ord in range(1, deriv + 1):
            for n in range(d_ord, n_max + 1):
                out[d_ord][n] = mp.mpf("0.5") * (n + alpha + beta + 1) * sub[d_ord - 1][n - 1]
    return out


def _dubiner_derivs_mp(deg: int, u: mp.mpf, v: mp.mpf, max_d: int) -> dict[tuple[int, int], list[mp.mpf]]:
    z = 2 * u + v - 1
    w = 1 - v
    w2 = w * w
    Q = {(a, b): [mp.mpf(0)] * (deg + 1) for a in range(max_d + 1) for b in range(max_d + 1 - a)}
    Q[(0, 0)][0] = mp.mpf(1)
    if deg >= 1:
        Q[(0, 0)][1] = z
        if max_d >= 1:
            Q[(1, 0)][1] = mp.mpf(2)
            Q[(0, 1)][1] = mp.mpf(1)
    for n in range(1, deg):
        c1 = mp.mpf(2 * n + 1) / mp.mpf(n + 1)
        c2 = mp.mpf(n) / mp.mpf(n + 1)
        Q[(0, 0)][n + 1] = c1 * z * Q[(0, 0)][n] - c2 * w2 * Q[(0, 0)][n - 1]
        for order in range(1, max_d + 1):
            for a in range(order, -1, -1):
                b = order - a
                t1 = z * Q[(a, b)][n]
                if a >= 1:
                    t1 += 2 * a * Q[(a - 1, b)][n]
                if b >= 1:
                    t1 += b * Q[(a, b - 1)][n]
                t2 = w2 * Q[(a, b)][n - 1]
                if b >= 1:
                    t2 += (-2 * b * w) * Q[(a, b - 1)][n - 1]
                if b >= 2:
                    t2 += (b * (b - 1)) * Q[(a, b - 2)][n - 1]
                Q[(a, b)][n + 1] = c1 * t1 - c2 * t2

    s = 2 * v - 1
    R_mp = {
        i: [
            [val * (mp.mpf(2) ** k) for val in row]
            for k, row in enumerate(_eval_jacobi_table_mp(deg - i, 2 * i + 1, 0, s, max_d))
        ]
        for i in range(deg + 1)
    }
    res: dict[tuple[int, int], list[mp.mpf]] = {(a, b): [] for a in range(max_d + 1) for b in range(max_d + 1 - a)}
    for k_tot in range(deg + 1):
        for i in range(k_tot + 1):
            j = k_tot - i
            nf = mp.sqrt(mp.mpf((2 * i + 1) * (2 * i + 2 * j + 2)))
            for a in range(max_d + 1):
                for b in range(max_d + 1 - a):
                    val = mp.mpf(0)
                    for m in range(b + 1):
                        val += mp.binomial(b, m) * Q[(a, b - m)][i] * R_mp[i][m][j]
                    res[(a, b)].append(nf * val)
    return res


def _dd_two_prod(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    split = 134217729.0  # 2^27 + 1 (Veltkamp split for IEEE 754 binary64)
    p = a * b
    ca = split * a
    ah = ca - (ca - a)
    al = a - ah
    cb = split * b
    bh = cb - (cb - b)
    bl = b - bh
    err = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, err


def _dd_two_sum(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_matmul(
    Ah: FloatArray, Al: FloatArray, Bh: FloatArray, Bl: FloatArray, block: int = 32
) -> tuple[FloatArray, FloatArray]:
    """Compensated 106-bit matrix multiply A @ B using pairwise tree reduction."""
    m, k = Ah.shape
    _, n = Bh.shape
    Ch = np.zeros((m, n), dtype=np.float64)
    Cl = np.zeros((m, n), dtype=np.float64)
    for i0 in range(0, m, block):
        i1 = min(i0 + block, m)
        ah = Ah[i0:i1, :, None]
        al = Al[i0:i1, :, None]
        bh = Bh[None, :, :]
        bl = Bl[None, :, :]
        sh, pl = _dd_two_prod(ah, bh)
        sl = pl + ah * bl + al * bh
        while sh.shape[1] > 1:
            half = sh.shape[1] // 2
            s_even, e = _dd_two_sum(sh[:, :half, :], sh[:, half : 2 * half, :])
            l_even = sl[:, :half, :] + sl[:, half : 2 * half, :] + e
            if sh.shape[1] % 2 == 1:
                sh = np.concatenate([s_even, sh[:, -1:, :]], axis=1)
                sl = np.concatenate([l_even, sl[:, -1:, :]], axis=1)
            else:
                sh = s_even
                sl = l_even
        rh, rl = _dd_two_sum(sh[:, 0, :], sl[:, 0, :])
        Ch[i0:i1] = rh
        Cl[i0:i1] = rl
    return Ch, Cl


def _interior_coords_for_deg(ref_degree: int) -> tuple[tuple[float, float], ...]:
    k_int = ref_degree - 9
    denom = float(k_int + 3)
    return tuple(
        (float(ii + 1) / denom, float(jj + 1) / denom) for ii in range(k_int + 1) for jj in range(k_int + 1 - ii)
    )


@lru_cache(maxsize=4)
def _basic_dubiner_c2_data(ref_degree: int) -> FloatArray:
    """Build C2-nodal Dubiner expansion matrix `C_dub` (`V_dub @ C_dub = I`) to full float64 precision."""
    if ref_degree < 9:
        raise ValueError(f"C2 triangle reference degree must be >= 9, got {ref_degree}.")
    with mp.workdps(42):
        rows: list[list[mp.mpf]] = []
        for vx, vy in ((0, 0), (1, 0), (0, 1)):
            dr = _dubiner_derivs_mp(ref_degree, mp.mpf(vx), mp.mpf(vy), 4)
            for order in range(5):
                for a in range(order, -1, -1):
                    rows.append(dr[(a, order - a)])

        edge_specs = (((1, 0), (-1, 1), (1, 1)), ((0, 0), (0, 1), (-1, 0)), ((0, 0), (1, 0), (0, -1)))
        n_u = ref_degree - 9
        n_dn = ref_degree - 8
        n_d2n = ref_degree - 7
        for x0, dx, nvec in edge_specs:
            nx, ny = mp.mpf(nvec[0]), mp.mpf(nvec[1])
            nlen = mp.sqrt(nx * nx + ny * ny)
            nx /= nlen
            ny /= nlen
            for k in range(1, n_u + 1):
                sv = mp.mpf("0.5") * (1 - mp.cos(mp.pi * k / (n_u + 1)))
                dr = _dubiner_derivs_mp(ref_degree, x0[0] + dx[0] * sv, x0[1] + dx[1] * sv, 0)
                rows.append(dr[(0, 0)])
            for k in range(1, n_dn + 1):
                sv = mp.mpf("0.5") * (1 - mp.cos(mp.pi * k / (n_dn + 1)))
                dr = _dubiner_derivs_mp(ref_degree, x0[0] + dx[0] * sv, x0[1] + dx[1] * sv, 1)
                rows.append([nx * u_v + ny * v_v for u_v, v_v in zip(dr[(1, 0)], dr[(0, 1)])])
            for k in range(1, n_d2n + 1):
                sv = mp.mpf("0.5") * (1 - mp.cos(mp.pi * k / (n_d2n + 1)))
                dr = _dubiner_derivs_mp(ref_degree, x0[0] + dx[0] * sv, x0[1] + dx[1] * sv, 2)
                rows.append(
                    [
                        nx * nx * uu + 2 * nx * ny * uv + ny * ny * vv
                        for uu, uv, vv in zip(dr[(2, 0)], dr[(1, 1)], dr[(0, 2)])
                    ]
                )

        k_int = ref_degree - 9
        for ii in range(k_int + 1):
            for jj in range(k_int + 1 - ii):
                dr = _dubiner_derivs_mp(
                    ref_degree, mp.mpf(ii + 1) / mp.mpf(k_int + 3), mp.mpf(jj + 1) / mp.mpf(k_int + 3), 0
                )
                rows.append(dr[(0, 0)])

        n = len(rows)
        V_hi = np.array([[float(val) for val in r] for r in rows], dtype=np.float64)
        V_lo = np.array(
            [[float(val - mp.mpf(V_hi[i, j])) for j, val in enumerate(r)] for i, r in enumerate(rows)], dtype=np.float64
        )

    # Equilibrated float64 seed + 3 Newton-Schulz refinement steps in 106-bit Dekker arithmetic
    rn = np.linalg.norm(V_hi, axis=1)
    V_r = V_hi / rn[:, None]
    cn = np.linalg.norm(V_r, axis=0)
    Ch = (np.linalg.inv(V_r / cn[None, :]) / cn[:, None]) / rn[None, :]
    Cl = np.zeros_like(Ch)
    I_mat = np.eye(n, dtype=np.float64)
    for _ in range(3):
        Ph, Pl = _dd_matmul(V_hi, V_lo, Ch, Cl)
        Rh, e = _dd_two_sum(I_mat, -Ph)
        Rl = -Pl + e
        Rh, Rl = _dd_two_sum(Rh, Rl)
        dh, dl = _dd_matmul(Ch, Cl, Rh, Rl)
        Ch, e2 = _dd_two_sum(Ch, dh)
        Cl = Cl + dl + e2
        Ch, Cl = _dd_two_sum(Ch, Cl)
    return Ch


@lru_cache(maxsize=4)
def _exact_1d_hermite_c2_mats(ref_degree: int) -> dict[str, FloatArray]:
    """High-precision 1D Hermite cardinal evaluators (P9, P8, P7) at Chebyshev edge nodes."""
    with mp.workdps(50):

        def _cheb(count: int) -> list[mp.mpf]:
            return [mp.mpf("0.5") * (1 - mp.cos(mp.pi * k / (count + 1))) for k in range(1, count + 1)]

        def _herm_eval(
            m_deg: int, v0: int, v1: int, pts_extra: list[mp.mpf], eval_s: list[mp.mpf], derivs: tuple[int, ...]
        ) -> dict[int, FloatArray]:
            rows: list[list[mp.mpf]] = []
            fact = [mp.mpf(math.factorial(k)) for k in range(m_deg + 1)]
            for k in range(v0):
                row = [mp.mpf(0)] * (m_deg + 1)
                row[k] = fact[k]
                rows.append(row)
            for k in range(v1):
                rows.append([fact[p] / fact[p - k] if p >= k else mp.mpf(0) for p in range(m_deg + 1)])
            for sv in pts_extra:
                rows.append([sv**p for p in range(m_deg + 1)])
            C1d = mp.matrix(rows) ** -1
            out: dict[int, FloatArray] = {}
            for d_ord in derivs:
                mat = np.zeros((len(eval_s), m_deg + 1), dtype=np.float64)
                for qi, sv in enumerate(eval_s):
                    s_vec = [
                        (fact[p] / fact[p - d_ord]) * (sv ** (p - d_ord)) if p >= d_ord else mp.mpf(0)
                        for p in range(m_deg + 1)
                    ]
                    for col in range(m_deg + 1):
                        mat[qi, col] = float(sum(s_vec[p] * C1d[p, col] for p in range(d_ord, m_deg + 1)))
                out[d_ord] = mat
            return out

        su = _cheb(ref_degree - 9)
        sdn = _cheb(ref_degree - 8)
        sd2 = _cheb(ref_degree - 7)

        f_u = _herm_eval(9, 5, 5, [], su, (0,))[0]
        f_dn = _herm_eval(9, 5, 5, [], sdn, (1,))[1]
        f_d2 = _herm_eval(9, 5, 5, [], sd2, (1, 2))
        g_dn = _herm_eval(8, 4, 4, [mp.mpf("0.5")], sdn, (0,))[0]
        g_d2 = _herm_eval(8, 4, 4, [mp.mpf("0.5")], sd2, (0, 1))
        h_d2 = _herm_eval(7, 3, 3, [mp.mpf(1) / 3, mp.mpf(2) / 3], sd2, (0,))[0]
        return {
            "su": np.array([float(x) for x in su], dtype=np.float64),
            "sdn": np.array([float(x) for x in sdn], dtype=np.float64),
            "sd2": np.array([float(x) for x in sd2], dtype=np.float64),
            "f_at_su": f_u,
            "fp_at_sdn": f_dn,
            "fp_at_sd2": f_d2[1],
            "fpp_at_sd2": f_d2[2],
            "g_at_sdn": g_dn,
            "g_at_sd2": g_d2[0],
            "gp_at_sd2": g_d2[1],
            "h_at_sd2": h_d2,
        }


class _BaseCurvedC2(FiniteElement):
    """Base class for Zenisek/Bernadou C2-compatible curvilinear elements (F_K* in (P_n)^2, n=5 or 7)."""

    reference_cell = REFERENCE_TRIANGLE
    degree = 9
    straight_companion = ZenisekP9
    max_supported_deriv = 3
    continuity_order = 2
    uses_geometry_map_in_transform = True
    geo_degree: int
    ref_degree: int

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        C_dub = _basic_dubiner_c2_data(self.ref_degree)
        dr = dubiner_derivs_batch(self.ref_degree, pts, max_deriv=max_deriv)
        values = dr[(0, 0)] @ C_dub
        grads = None
        if max_deriv >= 1:
            grads = np.stack([dr[(1, 0)] @ C_dub, dr[(0, 1)] @ C_dub], axis=-1)
        hess = None
        if max_deriv >= 2:
            n_q, n_ref = values.shape
            hess = np.empty((n_q, n_ref, 2, 2), dtype=np.float64)
            h_uu = dr[(2, 0)] @ C_dub
            h_uv = dr[(1, 1)] @ C_dub
            h_vv = dr[(0, 2)] @ C_dub
            hess[:, :, 0, 0] = h_uu
            hess[:, :, 0, 1] = h_uv
            hess[:, :, 1, 0] = h_uv
            hess[:, :, 1, 1] = h_vv
        d3 = None
        if max_deriv >= 3:
            n_q, n_ref = values.shape
            d3 = np.empty((n_q, n_ref, 2, 2, 2), dtype=np.float64)
            d_uuu = dr[(3, 0)] @ C_dub
            d_uuv = dr[(2, 1)] @ C_dub
            d_uvv = dr[(1, 2)] @ C_dub
            d_vvv = dr[(0, 3)] @ C_dub
            d3[:, :, 0, 0, 0] = d_uuu
            d3[:, :, 0, 0, 1] = d3[:, :, 0, 1, 0] = d3[:, :, 1, 0, 0] = d_uuv
            d3[:, :, 0, 1, 1] = d3[:, :, 1, 0, 1] = d3[:, :, 1, 1, 0] = d_uvv
            d3[:, :, 1, 1, 1] = d_vvv
        tab = Tabulation(values=values, grads=grads, hess=hess, d3=d3)
        setattr(tab, "_dubiner_dr", dr)
        return tab

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = True,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        """Push forward curved C2 Dubiner basis by pre-contracting `M_K @ C_dub^T` before `dr` evaluation."""
        from fem.transforms.dof_transform import pushforward_d3, pushforward_scalar

        dr = getattr(tab, "_dubiner_dr", None)
        if dr is None or dr[(0, 0)].shape[0] != tab.values.shape[0]:
            return super().pushforward(tab, geom, mesh, cell_indices, is_affine=is_affine, geometry_map=geometry_map)

        C_dub = _basic_dubiner_c2_data(self.ref_degree)
        M = self.transform_matrix(mesh, cell_indices, geometry_map=geometry_map)
        # Pre-contract M_K with C_dub^T before evaluating high-degree Dubiner derivatives so
        # alternating reference-DOF cancellation does not discard floating-point precision in d3.
        MC = np.matmul(M, C_dub.T)
        n_c, n_phys, _ = MC.shape
        n_q = tab.values.shape[0]

        deriv_keys: list[tuple[int, int]] = [(0, 0)]
        if tab.grads is not None:
            deriv_keys.extend([(1, 0), (0, 1)])
        if tab.hess is not None:
            deriv_keys.extend([(2, 0), (1, 1), (0, 2)])
        if tab.d3 is not None:
            deriv_keys.extend([(3, 0), (2, 1), (1, 2), (0, 3)])

        D_stack = np.concatenate([dr[k] for k in deriv_keys], axis=0).T
        comp = np.matmul(MC, D_stack).reshape(n_c, n_phys, len(deriv_keys), n_q).transpose(2, 0, 3, 1)

        idx = 0
        ref_val = comp[idx]
        idx += 1
        ref_grad = None
        if tab.grads is not None:
            ref_grad = np.stack([comp[idx], comp[idx + 1]], axis=-1)
            idx += 2
        ref_hess = None
        if tab.hess is not None:
            ref_hess = np.empty((n_c, n_q, n_phys, 2, 2), dtype=np.float64)
            ref_hess[..., 0, 0] = comp[idx]
            ref_hess[..., 0, 1] = ref_hess[..., 1, 0] = comp[idx + 1]
            ref_hess[..., 1, 1] = comp[idx + 2]
            idx += 3
        ref_d3 = None
        if tab.d3 is not None:
            ref_d3 = np.empty((n_c, n_q, n_phys, 2, 2, 2), dtype=np.float64)
            ref_d3[..., 0, 0, 0] = comp[idx]
            ref_d3[..., 0, 0, 1] = ref_d3[..., 0, 1, 0] = ref_d3[..., 1, 0, 0] = comp[idx + 1]
            ref_d3[..., 0, 1, 1] = ref_d3[..., 1, 0, 1] = ref_d3[..., 1, 1, 0] = comp[idx + 2]
            ref_d3[..., 1, 1, 1] = comp[idx + 3]

        val, grad, hess = pushforward_scalar(
            ref_val, ref_grad, ref_hess, geom, M=None, is_affine=is_affine, pre_transformed=True
        )
        d3 = (
            pushforward_d3(ref_d3, grad, hess, geom, M=None, is_affine=is_affine, pre_transformed=True)
            if ref_d3 is not None
            else None
        )
        return PhysicalBasis(values=val, grads=grad, hess=hess, d3=d3)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        from fem.transforms.dof_transform import bernadou_curved_c2_M

        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return bernadou_curved_c2_M(
            mesh, cell_indices, geometry_map, geo_degree=self.geo_degree, ref_degree=self.ref_degree
        )


class CurvedZenisekP5(_BaseCurvedC2):
    """Curved C2-compatible Zenisek element for F_K* in (P5)^2 (99 physical DOFs -> P17 Dubiner ref)."""

    name = "CurvedZenisekP5"
    geo_degree = 5
    supported_curved_degrees = (5,)
    ref_degree = 17
    default_quad_order = 34
    dof_layout = DofLayout(
        vertex_dofs=_C4_VERTEX_DOFS,
        edge_dofs=_CT3_EDGE_DOFS,
        cell_dofs=tuple(f"u_e{i}" for i in range(45)),
        edge_dof_s=_CT3_EDGE_S,
        cell_dof_ref_coords=_interior_coords_for_deg(17),
    )


class CurvedZenisekP7(_BaseCurvedC2):
    """Curved C2-compatible Zenisek element for F_K* in (P7)^2 (145 physical DOFs -> P21 Dubiner ref)."""

    name = "CurvedZenisekP7"
    geo_degree = 7
    supported_curved_degrees = (7,)
    ref_degree = 21
    default_quad_order = 42
    dof_layout = DofLayout(
        vertex_dofs=_C4_VERTEX_DOFS,
        edge_dofs=_CT3_EDGE_DOFS,
        cell_dofs=tuple(f"u_e{i}" for i in range(91)),
        edge_dof_s=_CT3_EDGE_S,
        cell_dof_ref_coords=_interior_coords_for_deg(21),
    )
