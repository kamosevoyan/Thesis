"""Exact physical Taylor-jet calculus and distributional evaluation for finite elements.

Provides arbitrary-order truncated multivariate and univariate power-series algebra,
exact polynomial reversion of reference-to-physical geometry maps, and distributional
evaluation of interior and boundary $n$-th derivatives of Dirac delta sources.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from fem.transforms.geometry import (
    _BERNADOU_A,
    _BERNADOU_B,
    AffineMap,
    BernadouCurvedMap,
    CubicHermiteBoundaryMap,
    FVSDiagonalMap,
    IsoparametricMap,
    _cubic_hermite_10_coeffs,
    classify_quad_diag_subtriangles,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fem.elements.base import FiniteElement
    from fem.mesh.mesh import Mesh
    from fem.space.function_space import FunctionSpace
    from fem.transforms.geometry import GeometryMap
    from fem.typing import FloatArray, IntArray


@dataclass(frozen=True)
class _PolySpec:
    """Cached exponent table and multiplication index structure for truncated Taylor series."""

    dim: int
    order: int
    n_terms: int
    exps: IntArray
    exp_to_idx: dict[tuple[int, ...], int]
    fact: FloatArray
    mul_i: IntArray
    mul_j: IntArray
    mul_k: IntArray
    deriv_src: tuple[IntArray, ...]
    deriv_dst: tuple[IntArray, ...]
    deriv_mult: tuple[FloatArray, ...]


@lru_cache(maxsize=64)
def _poly_spec(dim: int, order: int) -> _PolySpec:
    """Return cached truncated polynomial specification in `dim` variables up to total `order`."""
    exps_list: list[tuple[int, ...]] = []
    for deg in range(order + 1):
        # Generate tuples summing to `deg` in descending lexicographic order for canonical ordering
        if dim == 1:
            exps_list.append((deg,))
        elif dim == 2:
            for a in range(deg, -1, -1):
                exps_list.append((a, deg - a))
        elif dim == 3:
            for a in range(deg, -1, -1):
                for b in range(deg - a, -1, -1):
                    exps_list.append((a, b, deg - a - b))
        else:
            for comb in itertools.combinations_with_replacement(range(dim), deg):
                tup = [0] * dim
                for idx in comb:
                    tup[idx] += 1
                exps_list.append(tuple(tup))

    exps = np.asarray(exps_list, dtype=np.int64)
    n_terms = len(exps_list)
    exp_to_idx = {e: k for k, e in enumerate(exps_list)}
    fact = np.asarray([float(math.prod(math.factorial(a) for a in e)) for e in exps_list], dtype=np.float64)

    mul_i_list: list[int] = []
    mul_j_list: list[int] = []
    mul_k_list: list[int] = []
    for i, ea in enumerate(exps_list):
        da = sum(ea)
        for j, eb in enumerate(exps_list):
            if da + sum(eb) > order:
                continue
            ec = tuple(ea[d] + eb[d] for d in range(dim))
            mul_i_list.append(i)
            mul_j_list.append(j)
            mul_k_list.append(exp_to_idx[ec])

    deriv_src: list[IntArray] = []
    deriv_dst: list[IntArray] = []
    deriv_mult: list[FloatArray] = []
    for d in range(dim):
        srcs: list[int] = []
        dsts: list[int] = []
        mults: list[float] = []
        for k, e in enumerate(exps_list):
            if e[d] >= 1:
                e_sub = list(e)
                e_sub[d] -= 1
                srcs.append(k)
                dsts.append(exp_to_idx[tuple(e_sub)])
                mults.append(float(e[d]))
        deriv_src.append(np.asarray(srcs, dtype=np.int64))
        deriv_dst.append(np.asarray(dsts, dtype=np.int64))
        deriv_mult.append(np.asarray(mults, dtype=np.float64))

    return _PolySpec(
        dim=dim,
        order=order,
        n_terms=n_terms,
        exps=exps,
        exp_to_idx=exp_to_idx,
        fact=fact,
        mul_i=np.asarray(mul_i_list, dtype=np.int64),
        mul_j=np.asarray(mul_j_list, dtype=np.int64),
        mul_k=np.asarray(mul_k_list, dtype=np.int64),
        deriv_src=tuple(deriv_src),
        deriv_dst=tuple(deriv_dst),
        deriv_mult=tuple(deriv_mult),
    )


def _poly_mul(a: FloatArray, b: FloatArray, spec: _PolySpec) -> FloatArray:
    """Multiply two truncated multivariate polynomials of shape `(spec.n_terms,)`."""
    return np.bincount(spec.mul_k, weights=a[spec.mul_i] * b[spec.mul_j], minlength=spec.n_terms)


def _poly_diff(c: FloatArray, axis: int, spec_in: _PolySpec, spec_out: _PolySpec) -> FloatArray:
    """Differentiate batch of polynomials `c` (`(..., spec_in.n_terms)`) wrt `axis` to `spec_out`."""
    out = np.zeros((*c.shape[:-1], spec_out.n_terms), dtype=np.float64)
    src = spec_in.deriv_src[axis]
    mult = spec_in.deriv_mult[axis]
    # Keep only terms whose reduced exponent fits within spec_out.order
    for s_idx, m_val in zip(src, mult):
        e_sub = list(spec_in.exps[s_idx])
        e_sub[axis] -= 1
        t_sub = tuple(int(v) for v in e_sub)
        if sum(t_sub) <= spec_out.order:
            out[..., spec_out.exp_to_idx[t_sub]] += m_val * c[..., s_idx]
    return out


# ---------------------------------------------------------------------------
# Univariate truncated power series helpers (array length N represents deg N-1)
# ---------------------------------------------------------------------------


def _s1_mul(a: FloatArray, b: FloatArray) -> FloatArray:
    n = len(a)
    return np.convolve(a, b)[:n].astype(np.float64, copy=False)


def _s1_deriv(a: FloatArray) -> FloatArray:
    out = np.zeros_like(a)
    if len(a) > 1:
        out[:-1] = np.arange(1, len(a), dtype=np.float64) * a[1:]
    return out


def _s1_integrate(a: FloatArray) -> FloatArray:
    out = np.zeros(len(a) + 1, dtype=np.float64)
    out[1:] = a / np.arange(1, len(a) + 1, dtype=np.float64)
    return out


def _s1_sqrt(a: FloatArray) -> FloatArray:
    n = len(a)
    s = np.zeros(n, dtype=np.float64)
    s0 = math.sqrt(float(a[0]))
    s[0] = s0
    for m in range(1, n):
        inner = float(np.dot(s[1:m], s[m - 1 : 0 : -1])) if m > 1 else 0.0
        s[m] = (a[m] - inner) / (2.0 * s0)
    return s


def _s1_compose(p: FloatArray, q: FloatArray) -> FloatArray:
    """Evaluate `p(q(t))` modulo `t^len(q)` assuming `q[0] == 0`."""
    n = len(q)
    res = np.zeros(n, dtype=np.float64)
    res[0] = p[-1]
    for k in range(len(p) - 2, -1, -1):
        res = _s1_mul(res, q)
        res[0] += p[k]
    return res


def _s1_invert(sigma: FloatArray) -> FloatArray:
    """Invert 1D series `sigma(u)` with `sigma[0] == 0, sigma[1] != 0` to `u(sigma)`."""
    n = len(sigma)
    u = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return u
    inv_s1 = 1.0 / sigma[1]
    u[1] = inv_s1
    # Chord-Newton gains >= +1 exact degree per iteration up to degree n-1
    for _ in range(n - 2):
        res = _s1_compose(sigma, u)
        res[1] -= 1.0
        u = u - inv_s1 * res
    return u


# ---------------------------------------------------------------------------
# Shift & tensor-product builders
# ---------------------------------------------------------------------------


def _shift_1d_monomials(max_deg: int, x0: float, order: int) -> FloatArray:
    """Return `(max_deg + 1, order + 1)` matrix mapping `x^p` -> coeffs of `dx^a` at `x0`."""
    mat = np.zeros((max_deg + 1, order + 1), dtype=np.float64)
    pows = np.empty(max_deg + 1, dtype=np.float64)
    pows[0] = 1.0
    for r in range(1, max_deg + 1):
        pows[r] = pows[r - 1] * x0
    for p in range(max_deg + 1):
        a_max = min(p, order)
        for a in range(a_max + 1):
            mat[p, a] = math.comb(p, a) * pows[p - a]
    return mat


def _shift_1d_bernstein(deg: int, u0: float, scale: float, order: int) -> FloatArray:
    """Return `(deg + 1, order + 1)` matrix expanding `B_m^deg(u0 + scale*dxi)` in `dxi`."""
    lin_u = np.zeros(order + 1, dtype=np.float64)
    lin_u[0] = u0
    if order >= 1:
        lin_u[1] = scale
    lin_1mu = np.zeros(order + 1, dtype=np.float64)
    lin_1mu[0] = 1.0 - u0
    if order >= 1:
        lin_1mu[1] = -scale

    u_pow = [np.zeros(order + 1, dtype=np.float64) for _ in range(deg + 1)]
    omu_pow = [np.zeros(order + 1, dtype=np.float64) for _ in range(deg + 1)]
    u_pow[0][0] = 1.0
    omu_pow[0][0] = 1.0
    for k in range(1, deg + 1):
        u_pow[k] = _s1_mul(u_pow[k - 1], lin_u)
        omu_pow[k] = _s1_mul(omu_pow[k - 1], lin_1mu)

    out = np.zeros((deg + 1, order + 1), dtype=np.float64)
    for m in range(deg + 1):
        out[m] = math.comb(deg, m) * _s1_mul(u_pow[m], omu_pow[deg - m])
    return out


def _tensor_1d_jets_to_2d(j1: FloatArray, j2: FloatArray, spec: _PolySpec) -> FloatArray:
    """Combine `(n1, order+1)` and `(n2, order+1)` 1D jets into `(n1 * n2, spec.n_terms)`."""
    n1, n2 = j1.shape[0], j2.shape[0]
    out = np.zeros((n1 * n2, spec.n_terms), dtype=np.float64)
    for k, (a, b) in enumerate(spec.exps):
        out[:, k] = (j1[:, a : a + 1] * j2[None, :, b]).reshape(n1 * n2)
    return out


def _shift_monomials(exps_src: Sequence[tuple[int, ...]] | IntArray, xi0: FloatArray, spec: _PolySpec) -> FloatArray:
    """Return `(n_src, spec.n_terms)` shift matrix mapping `xi^beta` -> `(xi0 + dxi)^beta`."""
    exps_arr = np.asarray(exps_src, dtype=np.int64)
    n_src, dim = exps_arr.shape
    max_degs = exps_arr.max(axis=0)
    shifts_1d = [_shift_1d_monomials(int(max_degs[d]), float(xi0[d]), spec.order) for d in range(dim)]

    S = np.ones((n_src, spec.n_terms), dtype=np.float64)
    for d in range(dim):
        S *= shifts_1d[d][exps_arr[:, d : d + 1], spec.exps[None, :, d]]
    return S


# ---------------------------------------------------------------------------
# Geometry map Taylor jets and series reversion
# ---------------------------------------------------------------------------


def _geometry_taylor_jet(
    geom_map: GeometryMap,
    mesh: Mesh,
    cid: int,
    ref_pt: FloatArray,
    order: int,
    is_affine: bool = False,
    subcell_id: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return `(x0, J, F_rel_polys)` at `ref_pt` up to degree `order` with `F_rel[:, 0] == 0`."""
    dim = mesh.dim
    spec = _poly_spec(dim, order)
    c_arr = np.array([cid], dtype=np.int64)
    aff = AffineMap()

    if is_affine or isinstance(geom_map, AffineMap):
        geom = aff.evaluate(mesh, ref_pt[None, :], c_arr)
        return _linear_geom_jet(geom.phys_pts[0, 0], geom.J[0, 0], spec)

    if isinstance(geom_map, FVSDiagonalMap):
        sid = int(subcell_id) if subcell_id is not None else int(classify_quad_diag_subtriangles(ref_pt[None, :])[0])
        geom = geom_map.evaluate(mesh, ref_pt[None, :], c_arr, subcell_ids=np.array([sid], dtype=np.int64))
        return _linear_geom_jet(geom.phys_pts[0, 0], geom.J[0, 0], spec)

    if isinstance(geom_map, IsoparametricMap):
        from fem.elements.base import SympyPolynomialElement
        from fem.elements.lagrange import LagrangeQuad, LagrangeTetra, LagrangeTriangle

        cells = mesh.geo_cells if (geom_map.use_geo_cells and mesh.geo_cells is not None) else mesh.cells
        X = mesh.points[cells[cid]]  # (n_geo, dim)
        geo_el = geom_map.geo_element
        if not isinstance(geo_el, (LagrangeTriangle, LagrangeQuad, LagrangeTetra, SympyPolynomialElement)):
            raise NotImplementedError(
                f"Exact Taylor geometry jet not implemented for geo_element {type(geo_el).__name__}."
            )
        exps_g, C_g = geo_el._ensure_coeffs()
        ref_jet_g = C_g @ _shift_monomials(exps_g, ref_pt, spec)  # (n_geo, n_terms)
        phys_poly = X.T @ ref_jet_g  # (dim, n_terms)
        return _split_geom_poly(phys_poly, spec)

    if isinstance(geom_map, CubicHermiteBoundaryMap):
        C_10, exps_10 = _cubic_hermite_10_coeffs()
        ctrl = geom_map._cell_control_points(mesh, c_arr)[0]  # (10, 2)
        ref_jet_ch = C_10 @ _shift_monomials(exps_10, ref_pt, spec)
        phys_poly = ctrl.T @ ref_jet_ch
        return _split_geom_poly(phys_poly, spec)

    if isinstance(geom_map, BernadouCurvedMap):
        if mesh.cell_type == "quad":
            from fem.elements.lagrange import LagrangeQ1

            base_exps, base_C = LagrangeQ1()._ensure_coeffs()
            X_b = mesh.points[mesh.cells[cid]]  # (4, 2)
            phys_poly = X_b.T @ (base_C @ _shift_monomials(base_exps, ref_pt, spec))

            le_c = int(geom_map.curved_local_edge[cid])
            if le_c >= 0:
                xi0, eta0 = float(ref_pt[0]), float(ref_pt[1])
                delta = geom_map._quad_delta[cid]  # (4, 2, 6)
                xi_pows = np.asarray([_shift_1d_monomials(5, xi0, order)[m] for m in range(6)], dtype=np.float64)
                eta_pows = np.asarray([_shift_1d_monomials(5, eta0, order)[m] for m in range(6)], dtype=np.float64)
                d0 = delta[0] @ xi_pows  # (2, order + 1)
                d2 = delta[2] @ xi_pows
                d1 = delta[1] @ eta_pows
                d3 = delta[3] @ eta_pows

                phi0_y = np.zeros(order + 1, dtype=np.float64)
                phi0_y[0] = 1.0 - eta0
                phi1_y = np.zeros(order + 1, dtype=np.float64)
                phi1_y[0] = eta0
                phi0_x = np.zeros(order + 1, dtype=np.float64)
                phi0_x[0] = 1.0 - xi0
                phi1_x = np.zeros(order + 1, dtype=np.float64)
                phi1_x[0] = xi0
                if order >= 1:
                    phi0_y[1] = -1.0
                    phi1_y[1] = 1.0
                    phi0_x[1] = -1.0
                    phi1_x[1] = 1.0

                for a in range(2):
                    phys_poly[a] += _tensor_1d_jets_to_2d(d0[a : a + 1], phi0_y[None, :], spec)[0]
                    phys_poly[a] += _tensor_1d_jets_to_2d(d2[a : a + 1], phi1_y[None, :], spec)[0]
                    phys_poly[a] += _tensor_1d_jets_to_2d(phi1_x[None, :], d1[a : a + 1], spec)[0]
                    phys_poly[a] += _tensor_1d_jets_to_2d(phi0_x[None, :], d3[a : a + 1], spec)[0]
            return _split_geom_poly(phys_poly, spec)

        # Triangle Bernadou map
        le = int(geom_map.curved_local_edge[cid])
        if le < 0:
            geom = aff.evaluate(mesh, ref_pt[None, :], c_arr)
            return _linear_geom_jet(geom.phys_pts[0, 0], geom.J[0, 0], spec)

        A = _BERNADOU_A[le]
        b = _BERNADOU_B[le]
        u0, v0 = A @ ref_pt + b
        u_poly = np.zeros(spec.n_terms, dtype=np.float64)
        v_poly = np.zeros(spec.n_terms, dtype=np.float64)
        u_poly[0] = float(u0)
        v_poly[0] = float(v0)
        if order >= 1:
            idx_x = spec.exp_to_idx[(1, 0)]
            idx_y = spec.exp_to_idx[(0, 1)]
            u_poly[idx_x] = float(A[0, 0])
            u_poly[idx_y] = float(A[0, 1])
            v_poly[idx_x] = float(A[1, 0])
            v_poly[idx_y] = float(A[1, 1])

        n_poly = geom_map.degree - 1
        u_pows = [np.zeros(spec.n_terms, dtype=np.float64) for _ in range(n_poly)]
        v_pows = [np.zeros(spec.n_terms, dtype=np.float64) for _ in range(n_poly)]
        u_pows[0][0] = 1.0
        v_pows[0][0] = 1.0
        for l_idx in range(1, n_poly):
            u_pows[l_idx] = _poly_mul(u_pows[l_idx - 1], u_poly, spec)
            v_pows[l_idx] = _poly_mul(v_pows[l_idx - 1], v_poly, spec)
        u_pow_mat = np.stack(u_pows, axis=0)  # (n_poly, n_terms)
        v_pow_mat = np.stack(v_pows, axis=0)

        Q = geom_map._beta[cid] @ v_pow_mat  # (2, n_terms)
        Qt = geom_map._beta_tilde[cid] @ u_pow_mat  # (2, n_terms)
        uv_half = 0.5 * _poly_mul(u_poly, v_poly, spec)

        phys_poly = np.empty((2, spec.n_terms), dtype=np.float64)
        for a in range(2):
            base = (
                geom_map._dx1[cid, a] * u_poly + geom_map._dx2[cid, a] * v_poly + _poly_mul(uv_half, Q[a] + Qt[a], spec)
            )
            base[0] += geom_map._x3[cid, a]
            phys_poly[a] = base
        return _split_geom_poly(phys_poly, spec)

    raise NotImplementedError(f"Exact Taylor geometry jet not implemented for {type(geom_map).__name__}.")


def _linear_geom_jet(x0: FloatArray, J: FloatArray, spec: _PolySpec) -> tuple[FloatArray, FloatArray, FloatArray]:
    F_rel = np.zeros((spec.dim, spec.n_terms), dtype=np.float64)
    if spec.order >= 1:
        for d in range(spec.dim):
            e_d = tuple(1 if r == d else 0 for r in range(spec.dim))
            F_rel[:, spec.exp_to_idx[e_d]] = J[:, d]
    return x0, J, F_rel


def _split_geom_poly(phys_poly: FloatArray, spec: _PolySpec) -> tuple[FloatArray, FloatArray, FloatArray]:
    x0 = phys_poly[:, 0].copy()
    J = np.empty((spec.dim, spec.dim), dtype=np.float64)
    if spec.order >= 1:
        for d in range(spec.dim):
            e_d = tuple(1 if r == d else 0 for r in range(spec.dim))
            J[:, d] = phys_poly[:, spec.exp_to_idx[e_d]]
    else:
        raise ValueError("Cannot extract Jacobian when order == 0; use order >= 1 for Jacobian.")
    F_rel = phys_poly.copy()
    F_rel[:, 0] = 0.0
    return x0, J, F_rel


def _invert_geom_jet(F_rel_polys: FloatArray, J: FloatArray, spec: _PolySpec) -> FloatArray:
    """Invert `dx(dxi) = F_rel(dxi)` to `dxi(dx)` up to total degree `spec.order`."""
    dim = spec.dim
    dxi_lin = np.zeros((dim, spec.n_terms), dtype=np.float64)
    if spec.order == 0:
        return dxi_lin

    J_inv = np.linalg.inv(J)
    for a in range(dim):
        e_a = tuple(1 if r == a else 0 for r in range(dim))
        dxi_lin[:, spec.exp_to_idx[e_a]] = J_inv[:, a]

    if spec.order == 1:
        return dxi_lin

    nl_indices = [k for k, e in enumerate(spec.exps) if sum(e) >= 2]
    F_nl = F_rel_polys[:, nl_indices]
    if np.all(F_nl == 0.0):
        return dxi_lin

    dxi = dxi_lin.copy()
    for _ in range(spec.order - 1):
        # Evaluate monomials Phi_beta(dxi) only for 2 <= |beta| <= order
        pows = _monomial_powers_table(dxi, spec)
        res = F_nl @ pows[nl_indices]  # (dim, n_terms)
        dxi = dxi_lin - J_inv @ res
    return dxi


def _monomial_powers_table(var_polys: FloatArray, spec: _PolySpec) -> FloatArray:
    """Return `(spec.n_terms, spec.n_terms)` table whose k-th row is `var_polys^exps[k]`."""
    dim = spec.dim
    T = np.zeros((spec.n_terms, spec.n_terms), dtype=np.float64)
    T[0, 0] = 1.0
    for k in range(1, spec.n_terms):
        e = spec.exps[k]
        # Reduce by first nonzero axis
        for d in range(dim):
            if e[d] >= 1:
                prev = list(e)
                prev[d] -= 1
                p_idx = spec.exp_to_idx[tuple(int(v) for v in prev)]
                T[k] = _poly_mul(T[p_idx], var_polys[d], spec)
                break
    return T


# ---------------------------------------------------------------------------
# Element reference basis Taylor jets
# ---------------------------------------------------------------------------


def _element_transform_matrix(
    el: FiniteElement, mesh: Mesh, c_arr: IntArray, geometry_map: GeometryMap | None
) -> FloatArray | None:
    if getattr(el, "uses_geometry_map_in_transform", False):
        return el.transform_matrix(mesh, c_arr, geometry_map=geometry_map)
    return el.transform_matrix(mesh, c_arr)


def _reference_basis_phys_dof_jet(
    el: FiniteElement,
    mesh: Mesh,
    cid: int,
    ref_pt: FloatArray,
    order: int,
    geometry_map: GeometryMap | None = None,
    subcell_id: int | None = None,
) -> tuple[FloatArray, bool]:
    """Return `(C_ref_dofs, already_physical_flag)` at `ref_pt` up to degree `order`.

    `C_ref_dofs` has shape `(n_dof, spec.n_terms)` in reference increments `dxi`
    unless the fallback `tabulate` path already pushed forward (unlikely for order <= 2).
    """
    from fem.elements.base import SympyPolynomialElement
    from fem.elements.c1_curved import FullHepticP7, _BaseCurvedC1, _basic_p7_data, _basic_p9_data
    from fem.elements.c1_elements import _BaseHCT, _classify_subtriangles
    from fem.elements.c1_quad import (
        _FVS_BERN_MULT,
        _FVS_BERN_TRIPLES,
        _FVS_DL_DXI,
        FVSQuad,
        _BaseBrennerSungQuad,
        _BaseCurvedBrennerSungQuad,
        _BaseWuXingLiuQuad,
        _bspline_piecewise_monomials,
        _tensor_monomial_basis,
    )
    from fem.elements.c2_curved import _BaseCurvedC2, _basic_dubiner_c2_data, dubiner_derivs_batch
    from fem.elements.c2_elements import _BaseC2Macro
    from fem.elements.c2_quad import (
        _C2FVS_BERN_MULT,
        _C2FVS_BERN_TRIPLES,
        C2FVSQuad,
        _BaseBilinearC2Quad,
        _BaseMacroBsplineC2Quad,
        _BaseTensorRectC2Quad,
    )

    dim = mesh.dim
    spec = _poly_spec(dim, order)
    c_arr = np.array([cid], dtype=np.int64)

    from fem.elements.nonconforming import RannacherTurekQuad

    if isinstance(el, RannacherTurekQuad):
        geom = (
            AffineMap().evaluate(mesh, ref_pt[None, :], c_arr)
            if geometry_map is None
            else geometry_map.evaluate(mesh, ref_pt[None, :], c_arr)
        )
        tab = el.tabulate(ref_pt[None, :], max_deriv=min(order, 2))
        basis = el.pushforward(tab, geom, mesh, c_arr, is_affine=False, geometry_map=geometry_map)
        phys_jet = np.zeros((4, spec.n_terms), dtype=np.float64)
        phys_jet[:, 0] = basis.values[0, 0]
        if order >= 1 and basis.grads is not None:
            phys_jet[:, spec.exp_to_idx[(1, 0)]] = basis.grads[0, 0, :, 0]
            phys_jet[:, spec.exp_to_idx[(0, 1)]] = basis.grads[0, 0, :, 1]
        if order >= 2 and basis.hess is not None:
            phys_jet[:, spec.exp_to_idx[(2, 0)]] = 0.5 * basis.hess[0, 0, :, 0, 0]
            phys_jet[:, spec.exp_to_idx[(1, 1)]] = basis.hess[0, 0, :, 0, 1]
            phys_jet[:, spec.exp_to_idx[(0, 2)]] = 0.5 * basis.hess[0, 0, :, 1, 1]
        return phys_jet, True

    if isinstance(el, SympyPolynomialElement):
        exps_sym, C = el._ensure_coeffs()
        ref_jet = C @ _shift_monomials(exps_sym, ref_pt, spec)
        M = _element_transform_matrix(el, mesh, c_arr, geometry_map)
        return (M[0] @ ref_jet if M is not None else ref_jet), False

    if isinstance(el, _BaseHCT):
        sid = int(subcell_id) if subcell_id is not None else int(_classify_subtriangles(ref_pt[None, :])[0])
        exps_hct, C_sub = el._ensure_coeffs()
        ref_jet = C_sub[sid] @ _shift_monomials(exps_hct, ref_pt, spec)
        M = el.transform_matrix(mesh, c_arr)
        assert M is not None
        return M[0] @ ref_jet, False

    if isinstance(el, _BaseC2Macro):
        sid = int(subcell_id) if subcell_id is not None else int(el._classify_subcells(ref_pt[None, :])[0])
        exps_c2, C_loc, v0_sub, J_inv_sub = el._ensure_local_data()
        uv0 = J_inv_sub[sid] @ (ref_pt - v0_sub[sid])
        # Shift monomials around uv0 in local subtriangle coords (u, v) and substitute d(uv) = J_inv * d(xi)
        duv_polys = np.zeros((2, spec.n_terms), dtype=np.float64)
        for p_loc in range(2):
            for a_xi in range(2):
                if order >= 1:
                    e_a = (1, 0) if a_xi == 0 else (0, 1)
                    duv_polys[p_loc, spec.exp_to_idx[e_a]] = float(J_inv_sub[sid, p_loc, a_xi])
        T_sub = _monomial_powers_table(duv_polys, spec)
        ref_jet = C_loc[:, sid, :] @ (_shift_monomials(exps_c2, uv0, spec) @ T_sub)
        M = el.transform_matrix(mesh, c_arr)
        assert M is not None
        return M[0] @ ref_jet, False

    if isinstance(el, (FullHepticP7, _BaseCurvedC1)):
        use_p7 = isinstance(el, FullHepticP7) or el.geo_degree == 3
        ref_deg = 7 if use_p7 else 9
        _, C_dub = _basic_p7_data() if use_p7 else _basic_p9_data()
        dr = dubiner_derivs_batch(ref_deg, ref_pt[None, :], max_deriv=order)
        M = el.transform_matrix(mesh, c_arr, geometry_map=geometry_map)
        MC = M[0] @ C_dub.T
        ref_jet = np.empty((MC.shape[0], spec.n_terms), dtype=np.float64)
        for col_t, (a_e, b_e) in enumerate(spec.exps):
            ref_jet[:, col_t] = (MC @ dr[(int(a_e), int(b_e))][0]) / float(spec.fact[col_t])
        return ref_jet, False

    if isinstance(el, _BaseWuXingLiuQuad):
        exps_wxl, _ = _tensor_monomial_basis(el.ref_deg)
        ref_jet = _shift_monomials(exps_wxl, ref_pt, spec)
        M = el.transform_matrix(mesh, c_arr, geometry_map=geometry_map)
        return M[0] @ ref_jet, False

    if isinstance(el, _BaseBrennerSungQuad):
        _, n_segs, coeffs = _bspline_piecewise_monomials(el.bs_degree)
        if subcell_id is not None and n_segs > 1:
            sx, sy = divmod(int(subcell_id), n_segs)
        else:
            sx = int(np.clip(np.floor(ref_pt[0] * n_segs), 0, n_segs - 1))
            sy = int(np.clip(np.floor(ref_pt[1] * n_segs), 0, n_segs - 1))
        b1_jet = coeffs[sx] @ _shift_1d_monomials(el.bs_degree, float(ref_pt[0]), order)
        b2_jet = coeffs[sy] @ _shift_1d_monomials(el.bs_degree, float(ref_pt[1]), order)
        ref_jet = _tensor_1d_jets_to_2d(b1_jet, b2_jet, spec)
        M = el.transform_matrix(mesh, c_arr)
        return (M[0] @ ref_jet if M is not None else ref_jet), False

    if isinstance(el, _BaseCurvedC2):
        C_dub = _basic_dubiner_c2_data(el.ref_degree)
        dr = dubiner_derivs_batch(el.ref_degree, ref_pt[None, :], max_deriv=order)
        M = el.transform_matrix(mesh, c_arr, geometry_map=geometry_map)
        MC = M[0] @ C_dub.T
        ref_jet = np.empty((MC.shape[0], spec.n_terms), dtype=np.float64)
        for col_t, (a_e, b_e) in enumerate(spec.exps):
            ref_jet[:, col_t] = (MC @ dr[(int(a_e), int(b_e))][0]) / float(spec.fact[col_t])
        return ref_jet, False

    if isinstance(el, (_BaseTensorRectC2Quad, _BaseBilinearC2Quad)):
        b1_jet = _shift_1d_bernstein(el.ref_deg, float(ref_pt[0]), 1.0, order)
        b2_jet = _shift_1d_bernstein(el.ref_deg, float(ref_pt[1]), 1.0, order)
        block_jet = _tensor_1d_jets_to_2d(b1_jet, b2_jet, spec)
        M = el.transform_matrix(mesh, c_arr, geometry_map=geometry_map)
        assert M is not None
        return M[0] @ block_jet, False

    if isinstance(el, (_BaseCurvedBrennerSungQuad, _BaseMacroBsplineC2Quad)):
        n_segs = el.n_segs
        if n_segs == 1:
            sid, sx, sy = 0, 0, 0
        elif subcell_id is not None:
            sid = int(subcell_id)
            sx, sy = divmod(sid, n_segs)
        else:
            sx = int(np.clip(np.floor(ref_pt[0] * n_segs), 0, n_segs - 1))
            sy = int(np.clip(np.floor(ref_pt[1] * n_segs), 0, n_segs - 1))
            sid = sx * n_segs + sy
        u0 = float(ref_pt[0]) * n_segs - sx
        v0 = float(ref_pt[1]) * n_segs - sy
        b1_jet = _shift_1d_bernstein(el.ref_deg, u0, float(n_segs), order)
        b2_jet = _shift_1d_bernstein(el.ref_deg, v0, float(n_segs), order)
        block_jet = _tensor_1d_jets_to_2d(b1_jet, b2_jet, spec)
        M = el.transform_matrix(mesh, c_arr, geometry_map=geometry_map)
        assert M is not None
        n_block = (el.ref_deg + 1) ** 2
        return M[0, :, sid * n_block : (sid + 1) * n_block] @ block_jet, False

    if isinstance(el, (FVSQuad, C2FVSQuad)):
        sid = int(subcell_id) if subcell_id is not None else int(classify_quad_diag_subtriangles(ref_pt[None, :])[0])
        x0, y0 = float(ref_pt[0]), float(ref_pt[1])
        if sid == 0:
            l_vals = (1.0 - x0 - y0, x0 - y0, 2.0 * y0)
        elif sid == 1:
            l_vals = (x0 - y0, x0 + y0 - 1.0, 2.0 - 2.0 * x0)
        elif sid == 2:
            l_vals = (x0 + y0 - 1.0, y0 - x0, 2.0 - 2.0 * y0)
        else:
            l_vals = (y0 - x0, 1.0 - x0 - y0, 2.0 * x0)
        dl = _FVS_DL_DXI[sid]
        deg_b = el.degree
        triples_b = _FVS_BERN_TRIPLES if isinstance(el, FVSQuad) else _C2FVS_BERN_TRIPLES
        mult_b = _FVS_BERN_MULT if isinstance(el, FVSQuad) else _C2FVS_BERN_MULT
        n_b = len(triples_b)
        L_polys = []
        for r in range(3):
            lp = np.zeros(spec.n_terms, dtype=np.float64)
            lp[0] = l_vals[r]
            if order >= 1:
                lp[spec.exp_to_idx[(1, 0)]] = float(dl[r, 0])
                lp[spec.exp_to_idx[(0, 1)]] = float(dl[r, 1])
            pows = [np.zeros(spec.n_terms, dtype=np.float64) for _ in range(deg_b + 1)]
            pows[0][0] = 1.0
            for d_p in range(1, deg_b + 1):
                pows[d_p] = _poly_mul(pows[d_p - 1], lp, spec)
            L_polys.append(pows)

        block_jet = np.empty((n_b, spec.n_terms), dtype=np.float64)
        for b_idx, ((i, j, k), coeff) in enumerate(zip(triples_b, mult_b)):
            prod = _poly_mul(L_polys[0][i], L_polys[1][j], spec)
            block_jet[b_idx] = coeff * _poly_mul(prod, L_polys[2][k], spec)
        M = el.transform_matrix(mesh, c_arr)
        return M[0, :, n_b * sid : n_b * (sid + 1)] @ block_jet, False

    if order <= 2:
        sub_arg = np.array([subcell_id], dtype=np.int64) if subcell_id is not None else None
        tab = el.tabulate(ref_pt[None, :], max_deriv=order, subcell_ids=sub_arg)
        geom = (
            AffineMap().evaluate(mesh, ref_pt[None, :], c_arr)
            if geometry_map is None
            else geometry_map.evaluate(mesh, ref_pt[None, :], c_arr)
        )
        basis = el.pushforward(
            tab,
            geom,
            mesh,
            c_arr,
            is_affine=(geometry_map is None or geometry_map.is_affine),
            geometry_map=geometry_map,
        )
        n_dof = basis.values.shape[-1]
        C_phys = np.zeros((n_dof, spec.n_terms), dtype=np.float64)
        C_phys[:, 0] = basis.values[0, 0]
        if order >= 1 and basis.grads is not None:
            for d in range(dim):
                e_d = tuple(1 if r == d else 0 for r in range(dim))
                C_phys[:, spec.exp_to_idx[e_d]] = basis.grads[0, 0, :, d]
        if order >= 2 and basis.hess is not None:
            for k, e in enumerate(spec.exps):
                if sum(e) == 2:
                    axes = [r for r, cnt in enumerate(e) for _ in range(cnt)]
                    C_phys[:, k] = basis.hess[0, 0, :, axes[0], axes[1]] / spec.fact[k]
        return C_phys, True

    raise NotImplementedError(f"Exact Taylor jet of order {order} is not implemented for element {type(el).__name__}.")


def physical_basis_taylor_jet(
    el: FiniteElement,
    mesh: Mesh,
    cid: int,
    ref_pt: FloatArray,
    order: int,
    is_affine: bool,
    geometry_map: GeometryMap,
    subcell_id: int | None = None,
) -> tuple[FloatArray, _PolySpec]:
    """Return physical Taylor polynomial coefficients `C_phys` (`(n_dof, spec.n_terms)`) at `ref_pt`."""
    dim = mesh.dim
    spec = _poly_spec(dim, order)
    ref_jet, already_phys = _reference_basis_phys_dof_jet(
        el, mesh, cid, ref_pt, order, geometry_map=geometry_map, subcell_id=subcell_id
    )
    if already_phys or order == 0:
        return ref_jet, spec

    _, J, F_rel = _geometry_taylor_jet(
        geometry_map, mesh, cid, ref_pt, order=order, is_affine=is_affine, subcell_id=subcell_id
    )
    dxi_poly = _invert_geom_jet(F_rel, J, spec)
    T = _monomial_powers_table(dxi_poly, spec)
    return ref_jet @ T, spec


# ---------------------------------------------------------------------------
# Public derivative spec parsing & point-source evaluation
# ---------------------------------------------------------------------------


def resolve_derivative_spec(
    dim: int,
    deriv_order: int | None = None,
    multi_index: Sequence[int] | None = None,
    direction: Sequence[float] | FloatArray | str | None = None,
    normalize_direction: bool = False,
    allow_intrinsic_boundary: bool = False,
) -> tuple[str, int, tuple[int, ...] | None, FloatArray | None]:
    """Validate and normalize derivative specification.

    Returns `(kind, order, multi_index_tuple, dir_vec)` where `kind` is one of:
    `"value"`, `"multi_index"`, `"direction"`, `"normal"`, `"intrinsic_tangent"`.
    """
    if multi_index is not None and direction is not None:
        raise ValueError("Cannot specify both `multi_index` and `direction`.")

    if multi_index is not None:
        mi = tuple(int(v) for v in multi_index)
        if len(mi) != dim or any(v < 0 for v in mi):
            raise ValueError(f"Expected non-negative {dim}D multi_index, got {multi_index}.")
        n = sum(mi)
        if deriv_order is not None and int(deriv_order) != n:
            raise ValueError(f"deriv_order={deriv_order} disagrees with sum(multi_index)={n}.")
        if n == 0:
            return "value", 0, None, None
        return "multi_index", n, mi, None

    if isinstance(direction, str):
        key = direction.lower()
        n = 1 if deriv_order is None else int(deriv_order)
        if n < 0:
            raise ValueError(f"deriv_order must be >= 0, got {n}.")
        if key == "tangent":
            if not allow_intrinsic_boundary:
                raise ValueError("direction='tangent' is only valid on boundary forms/BCs.")
            if dim != 2:
                raise ValueError("Intrinsic tangential derivative requires a 2D domain (1D boundary curve).")
            return ("value", 0, None, None) if n == 0 else ("intrinsic_tangent", n, None, None)
        if key == "normal":
            if not allow_intrinsic_boundary:
                raise ValueError("direction='normal' is only valid on boundary forms/BCs.")
            return ("value", 0, None, None) if n == 0 else ("normal", n, None, None)
        raise ValueError(f"Unknown direction keyword '{direction}'. Expected vector or 'tangent'/'normal'.")

    if direction is not None:
        d_vec = np.asarray(direction, dtype=np.float64).ravel()
        if len(d_vec) != dim:
            raise ValueError(f"Expected {dim}D direction vector, got shape {d_vec.shape}.")
        nrm = float(np.linalg.norm(d_vec))
        if nrm == 0.0:
            raise ValueError("Direction vector must be nonzero.")
        if normalize_direction:
            d_vec = d_vec / nrm
        n = 1 if deriv_order is None else int(deriv_order)
        if n < 0:
            raise ValueError(f"deriv_order must be >= 0, got {n}.")
        return ("value", 0, None, None) if n == 0 else ("direction", n, None, d_vec)

    n = 0 if deriv_order is None else int(deriv_order)
    if n < 0:
        raise ValueError(f"deriv_order must be >= 0, got {n}.")
    if n == 0:
        return "value", 0, None, None
    if allow_intrinsic_boundary and dim == 2:
        return "intrinsic_tangent", n, None, None
    raise ValueError(
        f"deriv_order={n} > 0 requires `multi_index` or `direction`"
        + (" (on 3D surfaces no single intrinsic tangent exists)." if allow_intrinsic_boundary else ".")
    )


def eval_differential_operator(
    C_phys: FloatArray,
    spec: _PolySpec,
    kind: str,
    order: int,
    multi_index: tuple[int, ...] | None = None,
    d_vec: FloatArray | None = None,
) -> FloatArray:
    """Evaluate linear differential functional `D^alpha phi_i` or `(d . grad)^n phi_i` from `C_phys`."""
    if kind == "value" or order == 0:
        return C_phys[:, 0]
    if kind == "multi_index":
        assert multi_index is not None
        k = spec.exp_to_idx[multi_index]
        return spec.fact[k] * C_phys[:, k]
    if kind == "direction":
        assert d_vec is not None
        # (d . grad)^n f = n! * sum_{|alpha| == n} C_phys[alpha] * d^alpha
        out = np.zeros(C_phys.shape[0], dtype=np.float64)
        for k, e in enumerate(spec.exps):
            if sum(e) == order:
                w = 1.0
                for axis, p in enumerate(e):
                    if p:
                        w *= float(d_vec[axis]) ** p
                out += w * C_phys[:, k]
        return float(math.factorial(order)) * out
    raise ValueError(f"Unsupported differential kind '{kind}' for Euclidean evaluator.")


def eval_interior_delta_basis(
    space: FunctionSpace,
    cid: int,
    ref_pt: FloatArray,
    kind: str,
    order: int,
    multi_index: tuple[int, ...] | None = None,
    d_vec: FloatArray | None = None,
) -> tuple[FloatArray, IntArray]:
    """Evaluate `(-1)^order * L(phi_i)(x_k)` and matching global DOFs on cell `cid`."""
    grp, loc = space.cell_group_for(cid)
    C_phys, spec = physical_basis_taylor_jet(
        grp.element, space.mesh, cid, ref_pt, order=order, is_affine=grp.is_affine, geometry_map=space.geometry_map
    )
    vals = eval_differential_operator(C_phys, spec, kind=kind, order=order, multi_index=multi_index, d_vec=d_vec)
    sign = -1.0 if (order % 2 == 1) else 1.0
    return sign * vals, grp.cell_dofs[loc]


# ---------------------------------------------------------------------------
# Boundary point location & boundary distributional evaluation (Neumann / Dirichlet)
# ---------------------------------------------------------------------------


def locate_boundary_point(
    space: FunctionSpace, point: Sequence[float] | FloatArray, tag: str = "boundary", tol: float = 1e-9
) -> list[tuple[int, int, int, FloatArray, FloatArray]]:
    """Locate boundary facets on `tag` containing `point`.

    Returns list of `(facet_id, cell_id, local_facet, ref_facet_coords, ref_cell_coords)`.
    """
    mesh = space.mesh
    if tag not in mesh.facet_tags:
        raise KeyError(f"Unknown boundary tag '{tag}'. Available: {list(mesh.facet_tags)}")

    x_pt = np.asarray(point, dtype=np.float64).ravel()
    if len(x_pt) != mesh.dim:
        raise ValueError(f"Expected {mesh.dim}D point coordinates, got {len(x_pt)}D.")

    aff = AffineMap()
    phys_tol = max(1e-7, 10.0 * tol)
    matches: list[tuple[int, int, int, FloatArray, FloatArray]] = []

    if mesh.dim == 2:
        bnd_facets = np.where(mesh.facet_tags[tag] & mesh.is_boundary_edge)[0]
        if len(bnd_facets) == 0:
            raise ValueError(f"Boundary tag '{tag}' contains no boundary edges.")

        cp = mesh.edge_to_cells[bnd_facets, 0]
        lep = mesh.edge_local_idx[bnd_facets, 0]
        edge_nodes = mesh.edges[bnd_facets]
        X_a = mesh.points[edge_nodes[:, 0]]
        X_b = mesh.points[edge_nodes[:, 1]]
        chord = X_b - X_a
        chord_len = np.linalg.norm(chord, axis=1)
        # Prefilter within generous curved-sag envelope
        mid = 0.5 * (X_a + X_b)
        dists = np.linalg.norm(x_pt[None, :] - mid, axis=1)
        cand_idx = np.where(dists <= 0.75 * chord_len + max(0.05 * float(np.max(chord_len)), phys_tol))[0]

        for idx in cand_idx:
            f_id = int(bnd_facets[idx])
            cid = int(cp[idx])
            le = int(lep[idx])
            grp, _ = space.cell_group_for(cid)
            geom_use = aff if grp.is_affine else space.geometry_map
            a_v, b_v = mesh.ref_cell.local_edges[le]
            dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
            # Initial s guess from projection onto straight chord connecting local edge endpoints
            va_ref = mesh.ref_cell.vertices[a_v]
            c_arr = np.array([cid], dtype=np.int64)
            xa = geom_use.evaluate(mesh, va_ref[None, :], c_arr).phys_pts[0, 0]
            xb = geom_use.evaluate(mesh, mesh.ref_cell.vertices[b_v][None, :], c_arr).phys_pts[0, 0]
            ch = xb - xa
            denom = float(np.dot(ch, ch))
            s = float(np.clip(np.dot(x_pt - xa, ch) / denom, 0.0, 1.0)) if denom > 0.0 else 0.5

            for _ in range(12):
                ref_s = mesh.ref_cell.edge_map(le, np.array([s], dtype=np.float64))
                geom = geom_use.evaluate(mesh, ref_s, c_arr)
                res = x_pt - geom.phys_pts[0, 0]
                if float(np.linalg.norm(res)) < 1e-14:
                    break
                dx_ds = geom.J[0, 0] @ dxi_ds
                nrm2 = float(np.dot(dx_ds, dx_ds))
                if nrm2 < 1e-28:
                    break
                step = float(np.dot(dx_ds, res)) / nrm2
                s += step
                if abs(step) < 1e-13:
                    break

            if not (-tol <= s <= 1.0 + tol):
                continue
            s_clamped = float(np.clip(s, 0.0, 1.0))
            ref_clamped = mesh.ref_cell.edge_map(le, np.array([s_clamped], dtype=np.float64))[0]
            geom = geom_use.evaluate(mesh, ref_clamped[None, :], c_arr)
            if float(np.linalg.norm(x_pt - geom.phys_pts[0, 0])) <= phys_tol:
                matches.append((f_id, cid, le, np.array([s_clamped], dtype=np.float64), ref_clamped))
        return matches

    # 3D tetrahedral boundary faces
    bnd_facets = np.where(mesh.facet_tags[tag] & mesh.is_boundary_face)[0]
    if len(bnd_facets) == 0:
        raise ValueError(f"Boundary tag '{tag}' contains no boundary faces.")

    cp = mesh.face_to_cells[bnd_facets, 0]
    lfp = mesh.face_local_idx[bnd_facets, 0]
    grp = space.cell_groups()[0]
    geom_use = aff if grp.is_affine else space.geometry_map
    face_pts = mesh.points[mesh.faces[bnd_facets]]  # (N_f, 3, 3)
    bb_min = face_pts.min(axis=1)
    bb_max = face_pts.max(axis=1)
    pad = np.maximum(phys_tol, 0.15 * np.linalg.norm(bb_max - bb_min, axis=1))
    cand_mask = np.all((x_pt[None, :] >= bb_min - pad[:, None]) & (x_pt[None, :] <= bb_max + pad[:, None]), axis=1)

    for idx in np.where(cand_mask)[0]:
        f_id = int(bnd_facets[idx])
        cid = int(cp[idx])
        lf = int(lfp[idx])
        c_arr = np.array([cid], dtype=np.int64)
        fv = mesh.ref_cell.local_faces[lf]
        v0, v1, v2 = mesh.ref_cell.vertices[fv[0]], mesh.ref_cell.vertices[fv[1]], mesh.ref_cell.vertices[fv[2]]
        dxi_drs = np.stack([v1 - v0, v2 - v0], axis=-1)  # (3, 2)
        rs = np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        ok = True
        for _ in range(12):
            ref_rs = mesh.ref_cell.face_map(lf, rs[None, :])
            geom = geom_use.evaluate(mesh, ref_rs, c_arr)
            res = x_pt - geom.phys_pts[0, 0]
            if float(np.linalg.norm(res)) < 1e-13:
                break
            J_surf = geom.J[0, 0] @ dxi_drs  # (3, 2)
            try:
                step, *_ = np.linalg.lstsq(J_surf, res, rcond=None)
            except np.linalg.LinAlgError:
                ok = False
                break
            rs = rs + step
            if not np.all(np.isfinite(rs)):
                ok = False
                break
        if not ok:
            continue
        r, s = float(rs[0]), float(rs[1])
        if r < -tol or s < -tol or 1.0 - r - s < -tol:
            continue
        r = max(0.0, r)
        s = max(0.0, s)
        if r + s > 1.0:
            tot = r + s
            r /= tot
            s /= tot
        rs_clamped = np.array([r, s], dtype=np.float64)
        ref_clamped = mesh.ref_cell.face_map(lf, rs_clamped[None, :])[0]
        geom = geom_use.evaluate(mesh, ref_clamped[None, :], c_arr)
        if float(np.linalg.norm(x_pt - geom.phys_pts[0, 0])) <= phys_tol:
            matches.append((f_id, cid, lf, rs_clamped, ref_clamped))

    return matches


def _boundary_facet_h_and_subcell(
    mesh: Mesh, el: FiniteElement, facet_id: int, cid: int, lf: int
) -> tuple[float, int | None]:
    """Return `(h_facet, subcell_id)` matching `iter_boundary_facets` conventions."""
    if mesh.dim == 2:
        if mesh.cell_type == "triangle":
            h_facet = float(mesh.triangle_inradii()[cid])
        else:
            h_facet = float(mesh.cell_measures[cid] / mesh.edge_lengths[facet_id])
        sub_map = (1, 2, 0)
        sub_id: int | None
        if el.macro_mode == "tri_ps12":
            sub_id = None
        elif mesh.cell_type == "triangle" and el.is_macro:
            sub_id = sub_map[lf]
        elif el.macro_mode == "quad_diag":
            sub_id = lf
        else:
            sub_id = None
        return h_facet, sub_id

    h_facet = float(3.0 * mesh.cell_measures[cid] / mesh.face_areas[facet_id])
    return h_facet, None


def _legendre_1d_series(u_series: FloatArray, order_max: int) -> FloatArray:
    """Evaluate `sqrt(2m+1) * P_m(u_series)` modulo `sigma^(len(u_series))` for `m=0..order_max`."""
    n = len(u_series)
    out = np.zeros((order_max + 1, n), dtype=np.float64)
    P0 = np.zeros(n, dtype=np.float64)
    P0[0] = 1.0
    out[0] = P0
    if order_max >= 1:
        P1 = u_series.copy()
        out[1] = math.sqrt(3.0) * P1
        P_prev, P_curr = P0, P1
        for m in range(1, order_max):
            P_next = ((2.0 * m + 1.0) * _s1_mul(u_series, P_curr) - float(m) * P_prev) / float(m + 1)
            out[m + 1] = math.sqrt(2.0 * (m + 1) + 1.0) * P_next
            P_prev, P_curr = P_curr, P_next
    return out


def eval_boundary_delta_match(
    space: FunctionSpace,
    facet_id: int,
    cid: int,
    lf: int,
    ref_facet: FloatArray,
    ref_cell: FloatArray,
    kind: str,
    order: int,
    multi_index: tuple[int, ...] | None = None,
    d_vec: FloatArray | None = None,
    mode: str = "neumann",
    sym_sign: float = -1.0,
    penalty: float = 20.0,
    penalty_scale_p2: bool = True,
    multiplier_order: int | None = None,
) -> tuple[FloatArray, IntArray]:
    """Evaluate boundary distributional load vector on one matched boundary facet.

    Modes:
    - `"neumann"`: `(-1)^order * L(v)`
    - `"nitsche"`: `(-1)^order * L(sym_sign * grad(v).n + p_K * v)` (differentiates `n(sigma)` when intrinsic)
    - `"penalty"`: `(-1)^order * L(p_K * v)`
    - `"multiplier"`: `-(-1)^order * L(mu_m(s))` returning `(mu_loads, np.empty(0))`

    Returns `(local_vec, dofs)`.
    """
    mesh = space.mesh
    grp, loc = space.cell_group_for(cid)
    el = grp.element
    dofs = grp.cell_dofs[loc]
    h_facet, sub_id = _boundary_facet_h_and_subcell(mesh, el, facet_id, cid, lf)
    p_eff = max(el.degree, 1)
    pm = float(penalty) * ((p_eff**2) if penalty_scale_p2 else 1.0) / h_facet
    sign = -1.0 if (order % 2 == 1) else 1.0

    # Intrinsic 2D arc-length branch (handles curvature & rotating normal for Nitsche & multipliers)
    if kind == "intrinsic_tangent":
        assert mesh.dim == 2
        s0 = float(ref_facet[0])
        a_v, b_v = mesh.ref_cell.local_edges[lf]
        dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]

        # Build 1D curve jet x(s0 + ds) up to degree order + 1 for exact arc-length & normal n(sigma)
        curve_deg = order + 1
        spec_geom = _poly_spec(2, curve_deg)
        _, _, F_rel_c = _geometry_taylor_jet(
            space.geometry_map, mesh, cid, ref_cell, order=curve_deg, is_affine=grp.is_affine, subcell_id=sub_id
        )
        gamma_rel_s = np.zeros((2, curve_deg + 1), dtype=np.float64)
        for k, (ea, eb) in enumerate(spec_geom.exps):
            deg_k = int(ea + eb)
            if deg_k >= 1:
                w = (float(dxi_ds[0]) ** int(ea)) * (float(dxi_ds[1]) ** int(eb))
                gamma_rel_s[:, deg_k] += F_rel_c[:, k] * w

        dg_x = _s1_deriv(gamma_rel_s[0])
        dg_y = _s1_deriv(gamma_rel_s[1])
        speed = _s1_sqrt(_s1_mul(dg_x, dg_x) + _s1_mul(dg_y, dg_y))
        t_hat0 = np.array([dg_x[0], dg_y[0]], dtype=np.float64) / speed[0]
        n_cand = np.array([t_hat0[1], -t_hat0[0]], dtype=np.float64)
        chord_n = mesh.facet_outward_normals[facet_id]
        sign_ccw = 1.0 if float(np.dot(n_cand, chord_n)) >= 0.0 else -1.0

        sigma_s = sign_ccw * _s1_integrate(speed)[: curve_deg + 1]
        ds_sigma = _s1_invert(sigma_s)
        dx_sig = _s1_compose(gamma_rel_s[0], ds_sigma)
        dy_sig = _s1_compose(gamma_rel_s[1], ds_sigma)

        if mode == "multiplier":
            assert multiplier_order is not None
            u_series = 2.0 * ds_sigma[: order + 1].copy()
            u_series[0] += 2.0 * s0 - 1.0
            mu_sig = _legendre_1d_series(u_series, multiplier_order)
            # RHS vector D @ u_vec == g_term = -(-1)^n L(mu_m)
            vals = -sign * float(math.factorial(order)) * mu_sig[:, order]
            return vals, np.empty(0, dtype=np.int64)

        need_grad = mode == "nitsche"
        jet_order = order + 1 if need_grad else order
        C_phys, spec_v = physical_basis_taylor_jet(
            el,
            mesh,
            cid,
            ref_cell,
            order=jet_order,
            is_affine=grp.is_affine,
            geometry_map=space.geometry_map,
            subcell_id=sub_id,
        )
        spec_n = _poly_spec(2, order)

        # Monomial power table in 1D variable sigma up to degree order
        dx_n = dx_sig[: order + 1]
        dy_n = dy_sig[: order + 1]
        T_1d = np.zeros((spec_n.n_terms, order + 1), dtype=np.float64)
        T_1d[0, 0] = 1.0
        for k in range(1, spec_n.n_terms):
            ea, eb = int(spec_n.exps[k, 0]), int(spec_n.exps[k, 1])
            if ea >= 1:
                p_idx = spec_n.exp_to_idx[(ea - 1, eb)]
                T_1d[k] = _s1_mul(T_1d[p_idx], dx_n)
            else:
                p_idx = spec_n.exp_to_idx[(ea, eb - 1)]
                T_1d[k] = _s1_mul(T_1d[p_idx], dy_n)

        C_v_n = C_phys[:, : spec_n.n_terms]
        v_sig = C_v_n @ T_1d  # (n_dof, order + 1)

        if mode == "neumann":
            target_sig = v_sig
        elif mode == "penalty":
            target_sig = pm * v_sig
        elif mode == "nitsche":
            tx_sig = _s1_deriv(dx_sig)[: order + 1]
            ty_sig = _s1_deriv(dy_sig)[: order + 1]
            nx_sig = ty_sig
            ny_sig = -tx_sig
            dvx_sig = _poly_diff(C_phys, 0, spec_v, spec_n) @ T_1d
            dvy_sig = _poly_diff(C_phys, 1, spec_v, spec_n) @ T_1d
            dnv_sig = np.zeros((C_phys.shape[0], order + 1), dtype=np.float64)
            for i in range(C_phys.shape[0]):
                dnv_sig[i] = _s1_mul(dvx_sig[i], nx_sig) + _s1_mul(dvy_sig[i], ny_sig)
            target_sig = sym_sign * dnv_sig + pm * v_sig
        else:
            raise ValueError(f"Unknown boundary delta mode '{mode}'.")

        vals = sign * float(math.factorial(order)) * target_sig[:, order]
        return vals, dofs

    # Non-intrinsic Euclidean or normal boundary evaluation (2D or 3D)
    if mode == "multiplier":
        assert multiplier_order is not None
        if order == 0:
            s0 = float(ref_facet[0])
            u_val = np.array([2.0 * s0 - 1.0], dtype=np.float64)
            mu0 = _legendre_1d_series(u_val, multiplier_order)[:, 0]
            return -mu0, np.empty(0, dtype=np.int64)
        raise ValueError(
            "LagrangeMultiplierDirichletBC with deriv_order > 0 supports intrinsic 2D tangential "
            "arc-length derivatives (direction=None or 'tangent')."
        )

    need_grad = mode == "nitsche"
    jet_order = order + 1 if need_grad else order
    C_phys, spec_v = physical_basis_taylor_jet(
        el,
        mesh,
        cid,
        ref_cell,
        order=jet_order,
        is_affine=grp.is_affine,
        geometry_map=space.geometry_map,
        subcell_id=sub_id,
    )
    spec_n = _poly_spec(mesh.dim, order)

    # Resolve outward normal n0 at ref_cell when needed for Nitsche or direction='normal'
    if need_grad or kind == "normal":
        if mesh.dim == 2 and not grp.is_affine:
            a_v, b_v = mesh.ref_cell.local_edges[lf]
            dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
            geom0 = space.geometry_map.evaluate(mesh, ref_cell[None, :], np.array([cid], dtype=np.int64))
            dx_ds0 = geom0.J[0, 0] @ dxi_ds
            t_hat = dx_ds0 / np.linalg.norm(dx_ds0)
            n_cand = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
            n0 = n_cand if float(np.dot(n_cand, mesh.facet_outward_normals[facet_id])) >= 0.0 else -n_cand
        elif mesh.dim == 3 and not grp.is_affine:
            a_v, b_v, c_v = mesh.ref_cell.local_faces[lf]
            dxi_dr = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
            dxi_ds = mesh.ref_cell.vertices[c_v] - mesh.ref_cell.vertices[a_v]
            geom0 = space.geometry_map.evaluate(mesh, ref_cell[None, :], np.array([cid], dtype=np.int64))
            cross0 = np.cross(geom0.J[0, 0] @ dxi_dr, geom0.J[0, 0] @ dxi_ds)
            n_cand = cross0 / np.linalg.norm(cross0)
            n0 = n_cand if float(np.dot(n_cand, mesh.facet_outward_normals[facet_id])) >= 0.0 else -n_cand
        else:
            n0 = mesh.facet_outward_normals[facet_id].astype(np.float64, copy=False)
    else:
        n0 = None

    d_use = n0 if kind == "normal" else d_vec
    kind_eucl = "direction" if kind == "normal" else kind

    C_v_n = C_phys[:, : spec_n.n_terms]
    if mode == "neumann":
        target_poly = C_v_n
    elif mode == "penalty":
        target_poly = pm * C_v_n
    elif mode == "nitsche":
        assert n0 is not None
        dn_poly = np.zeros_like(C_v_n)
        for ax in range(mesh.dim):
            if n0[ax] != 0.0:
                dn_poly += float(n0[ax]) * _poly_diff(C_phys, ax, spec_v, spec_n)
        target_poly = sym_sign * dn_poly + pm * C_v_n
    else:
        raise ValueError(f"Unknown boundary delta mode '{mode}'.")

    vals = eval_differential_operator(
        target_poly, spec_n, kind=kind_eucl, order=order, multi_index=multi_index, d_vec=d_use
    )
    return sign * vals, dofs
