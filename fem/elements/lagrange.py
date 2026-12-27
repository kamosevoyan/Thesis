"""Unified arbitrary-degree scalar Lagrange finite elements: (DG_)?(P|Q){n} (2D) and (DG_)?P{n}_3D (3D)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast, overload

import mpmath as mp
import numpy as np

from fem.elements.base import (
    DofLayout,
    FiniteElement,
    PhysicalBasis,
    Tabulation,
    monomial_exponents_2d,
    monomial_exponents_3d,
)
from fem.reference.cells import REFERENCE_QUAD, REFERENCE_TETRAHEDRON, REFERENCE_TRIANGLE

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryData, GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray

# ---------------------------------------------------------------------------
# Canonical equispaced lattice nodes & orientation flip permutations
# ---------------------------------------------------------------------------


def _validate_lagrange_degree(degree: int, *, discontinuous: bool, family: str) -> int:
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TypeError(f"{family} degree must be an integer, got {type(degree).__name__} ({degree!r}).")
    deg = int(degree)
    if deg < 0:
        raise ValueError(f"{family} degree must be >= 0, got {deg}.")
    if deg == 0 and not discontinuous:
        raise ValueError(f"Continuous Lagrange element '{family}0' does not exist; use 'DG_{family}0' instead.")
    return deg


@lru_cache(maxsize=64)
def lagrange_triangle_lattice(degree: int) -> tuple[tuple[int, int, int], ...]:
    """Canonical integer barycentric lattice `(i0, i1, i2)` (sum == degree) on REFERENCE_TRIANGLE.

    Ordering matches `REFERENCE_TRIANGLE` vertices & `local_edges = ((1, 2), (0, 2), (0, 1))`:
    - Vertices: v0=(p,0,0), v1=(0,p,0), v2=(0,0,p)
    - Edges: e0 (v1->v2), e1 (v0->v2), e2 (v0->v1) for k = 1..p-1
    - Interior: (p-i-j, i, j) for i = 1..p-2, j = 1..p-1-i
    """
    if degree == 0:
        return ((0, 0, 0),)
    p = degree
    nodes: list[tuple[int, int, int]] = [(p, 0, 0), (0, p, 0), (0, 0, p)]
    # e0: v1 -> v2
    for k in range(1, p):
        nodes.append((0, p - k, k))
    # e1: v0 -> v2
    for k in range(1, p):
        nodes.append((p - k, 0, k))
    # e2: v0 -> v1
    for k in range(1, p):
        nodes.append((p - k, k, 0))
    # interior
    for i in range(1, p - 1):
        for j in range(1, p - i):
            nodes.append((p - i - j, i, j))
    return tuple(nodes)


@lru_cache(maxsize=64)
def lagrange_quad_lattice(degree: int) -> tuple[tuple[int, int], ...]:
    """Canonical integer tensor-product lattice `(i, j)` in `[0..p]^2` on REFERENCE_QUAD `[0, 1]^2`.

    Ordering matches `REFERENCE_QUAD` vertices & `local_edges = ((0, 1), (1, 2), (2, 3), (3, 0))`:
    - Vertices: (0,0), (p,0), (p,p), (0,p)
    - Edges: e0 (0->1), e1 (1->2), e2 (2->3), e3 (3->0) for k = 1..p-1
    - Interior: row-major (i, j) for j = 1..p-1, i = 1..p-1
    """
    if degree == 0:
        return ((0, 0),)
    p = degree
    nodes: list[tuple[int, int]] = [(0, 0), (p, 0), (p, p), (0, p)]
    for k in range(1, p):
        nodes.append((k, 0))
    for k in range(1, p):
        nodes.append((p, k))
    for k in range(1, p):
        nodes.append((p - k, p))
    for k in range(1, p):
        nodes.append((0, p - k))
    for j in range(1, p):
        for i in range(1, p):
            nodes.append((i, j))
    return tuple(nodes)


@lru_cache(maxsize=64)
def lagrange_tetra_lattice(degree: int) -> tuple[tuple[int, int, int, int], ...]:
    """Canonical integer barycentric lattice `(i0, i1, i2, i3)` (sum == degree) on REFERENCE_TETRAHEDRON.

    Ordering matches `REFERENCE_TETRAHEDRON` vertices, `local_edges`, and `local_faces`:
    - Vertices: v0, v1, v2, v3
    - Edges: ((0,1), (0,2), (0,3), (1,2), (1,3), (2,3)) for k = 1..p-1
    - Faces: ((1,2,3), (0,2,3), (0,1,3), (0,1,2)) interior triangle lattice `(fa, fb, fc)`
    - Interior: (p-i-j-k, i, j, k) for i, j, k >= 1, i + j + k <= p - 1
    """
    if degree == 0:
        return ((0, 0, 0, 0),)
    p = degree
    nodes: list[tuple[int, int, int, int]] = [(p, 0, 0, 0), (0, p, 0, 0), (0, 0, p, 0), (0, 0, 0, p)]
    for va, vb in REFERENCE_TETRAHEDRON.local_edges:
        for k in range(1, p):
            b = [0, 0, 0, 0]
            b[va] = p - k
            b[vb] = k
            nodes.append((b[0], b[1], b[2], b[3]))
    for f0, f1, f2 in REFERENCE_TETRAHEDRON.local_faces:
        for i in range(1, p - 1):
            for j in range(1, p - i):
                b = [0, 0, 0, 0]
                b[f0] = p - i - j
                b[f1] = i
                b[f2] = j
                nodes.append((b[0], b[1], b[2], b[3]))
    for i in range(1, p - 2):
        for j in range(1, p - 1 - i):
            for k in range(1, p - i - j):
                nodes.append((p - i - j - k, i, j, k))
    return tuple(nodes)


@lru_cache(maxsize=64)
def lagrange_reference_nodes(cell_type: str, degree: int) -> FloatArray:
    """Return canonical reference node coordinates `(N_nodes, dim)` for `(cell_type, degree)`."""
    if cell_type == "triangle":
        if degree == 0:
            return np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        lat_tri = lagrange_triangle_lattice(degree)
        return np.array([[i1 / degree, i2 / degree] for _, i1, i2 in lat_tri], dtype=np.float64)
    if cell_type == "quad":
        if degree == 0:
            return np.array([[0.5, 0.5]], dtype=np.float64)
        lat_quad = lagrange_quad_lattice(degree)
        return np.array([[i / degree, j / degree] for i, j in lat_quad], dtype=np.float64)
    if cell_type == "tetra":
        if degree == 0:
            return np.array([[0.25, 0.25, 0.25]], dtype=np.float64)
        lat_tet = lagrange_tetra_lattice(degree)
        return np.array([[i1 / degree, i2 / degree, i3 / degree] for _, i1, i2, i3 in lat_tet], dtype=np.float64)
    raise ValueError(f"Unsupported cell_type '{cell_type}' for Lagrange nodes.")


@lru_cache(maxsize=64)
def lagrange_orientation_flip_perm(cell_type: str, degree: int) -> IntArray:
    """Return exact node permutation corresponding to positive-orientation flip on `(cell_type, degree)`.

    - ``triangle``: swaps v1 <-> v2, i.e. ``(i0, i1, i2) -> (i0, i2, i1)``
    - ``quad``: reverses ``[0, 3, 2, 1]``, i.e. ``(i, j) -> (j, i)``
    - ``tetra``: swaps v2 <-> v3, i.e. ``(i0, i1, i2, i3) -> (i0, i1, i3, i2)``
    """
    if degree < 1:
        return np.array([0], dtype=np.int64)
    if cell_type == "triangle":
        lat_tri = lagrange_triangle_lattice(degree)
        idx_tri = {node: pos for pos, node in enumerate(lat_tri)}
        return np.array([idx_tri[(i0, i2, i1)] for i0, i1, i2 in lat_tri], dtype=np.int64)
    if cell_type == "quad":
        lat_quad = lagrange_quad_lattice(degree)
        idx_quad = {node: pos for pos, node in enumerate(lat_quad)}
        return np.array([idx_quad[(j, i)] for i, j in lat_quad], dtype=np.int64)
    if cell_type == "tetra":
        lat_tet = lagrange_tetra_lattice(degree)
        idx_tet = {node: pos for pos, node in enumerate(lat_tet)}
        return np.array([idx_tet[(i0, i1, i3, i2)] for i0, i1, i2, i3 in lat_tet], dtype=np.int64)
    raise ValueError(f"Unsupported cell_type '{cell_type}'.")


@lru_cache(maxsize=64)
def lagrange_tri_face_lattice(degree: int) -> tuple[tuple[int, int, int], ...]:
    """Canonical interior face barycentric lattice `(b0, b1, b2)` (sum == degree, all >= 1) on a 3D tet face."""
    p = degree
    return tuple((p - i - j, i, j) for i in range(1, p - 1) for j in range(1, p - i))


# ---------------------------------------------------------------------------
# Fast, exact, division-free Lagrange basis evaluators (up to 3rd derivatives)
# ---------------------------------------------------------------------------


def _eval_falling_factorial_table(p: int, z: FloatArray, max_deriv: int) -> FloatArray:
    """Evaluate `R_m^{(d)}(z)` for `m = 0..p`, `d = 0..max_deriv`, shape `(p + 1, max_deriv + 1, N_q)`.

    Here `R_m(z) = (1 / m!) * prod_{r=0}^{m-1} (z - r)`.
    """
    n_q = len(z)
    out = np.zeros((p + 1, max_deriv + 1, n_q), dtype=np.float64)
    out[0, 0, :] = 1.0
    if p == 0:
        return out

    f0 = np.ones(n_q, dtype=np.float64)
    f1 = np.zeros(n_q, dtype=np.float64)
    f2 = np.zeros(n_q, dtype=np.float64)
    f3 = np.zeros(n_q, dtype=np.float64)
    inv_fact = 1.0
    for m in range(1, p + 1):
        u = z - float(m - 1)
        if max_deriv >= 3:
            f3 = u * f3 + 3.0 * f2
        if max_deriv >= 2:
            f2 = u * f2 + 2.0 * f1
        if max_deriv >= 1:
            f1 = u * f1 + f0
        f0 = u * f0
        inv_fact /= float(m)
        out[m, 0, :] = f0 * inv_fact
        if max_deriv >= 1:
            out[m, 1, :] = f1 * inv_fact
        if max_deriv >= 2:
            out[m, 2, :] = f2 * inv_fact
        if max_deriv >= 3:
            out[m, 3, :] = f3 * inv_fact
    return out


def _eval_1d_equispaced_lagrange(p: int, x: FloatArray, max_deriv: int) -> FloatArray:
    """Evaluate 1D equispaced Lagrange basis `L_k^{(d)}(x)` on `[0, 1]` for `k = 0..p`, `d = 0..max_deriv`.

    Returns shape `(p + 1, max_deriv + 1, N_q)`.
    """
    n_q = len(x)
    out = np.zeros((p + 1, max_deriv + 1, n_q), dtype=np.float64)
    if p == 0:
        out[0, 0, :] = 1.0
        return out

    z = float(p) * x
    p_pows = [float(p) ** d for d in range(max_deriv + 1)]
    facts = [float(math.factorial(k)) for k in range(p + 1)]

    for k in range(p + 1):
        f0 = np.ones(n_q, dtype=np.float64)
        f1 = np.zeros(n_q, dtype=np.float64)
        f2 = np.zeros(n_q, dtype=np.float64)
        f3 = np.zeros(n_q, dtype=np.float64)
        for r in range(p + 1):
            if r == k:
                continue
            u = z - float(r)
            if max_deriv >= 3:
                f3 = u * f3 + 3.0 * f2
            if max_deriv >= 2:
                f2 = u * f2 + 2.0 * f1
            if max_deriv >= 1:
                f1 = u * f1 + f0
            f0 = u * f0
        scale = ((-1.0) ** (p - k)) / (facts[k] * facts[p - k])
        out[k, 0, :] = scale * f0
        if max_deriv >= 1:
            out[k, 1, :] = scale * p_pows[1] * f1
        if max_deriv >= 2:
            out[k, 2, :] = scale * p_pows[2] * f2
        if max_deriv >= 3:
            out[k, 3, :] = scale * p_pows[3] * f3
    return out


# ---------------------------------------------------------------------------
# Lazy high-precision monomial coefficient builders (for Taylor-jet calculus)
# ---------------------------------------------------------------------------


def _mp_poly_mul_1d(a: list[mp.mpf], b: list[mp.mpf]) -> list[mp.mpf]:
    out = [mp.mpf(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av:
            for j, bv in enumerate(b):
                if bv:
                    out[i + j] += av * bv
    return out


@lru_cache(maxsize=32)
def _mp_1d_lagrange_monomials(p: int) -> FloatArray:
    """Return `(p + 1, p + 1)` float64 monomial coefficients of 1D equispaced Lagrange basis on `[0, 1]`."""
    if p == 0:
        return np.ones((1, 1), dtype=np.float64)
    with mp.workdps(50):
        C = np.zeros((p + 1, p + 1), dtype=np.float64)
        pf = mp.mpf(p)
        facts = [mp.factorial(k) for k in range(p + 1)]
        for k in range(p + 1):
            poly = [mp.mpf(1)]
            for r in range(p + 1):
                if r != k:
                    poly = _mp_poly_mul_1d(poly, [-mp.mpf(r), pf])
            scale = (mp.mpf(-1) ** (p - k)) / (facts[k] * facts[p - k])
            for m, c in enumerate(poly):
                C[k, m] = float(scale * c)
        return C


@lru_cache(maxsize=32)
def _lagrange_triangle_monomial_coeffs(p: int) -> tuple[list[tuple[int, int]], FloatArray]:
    """Return `(exps, C)` monomial expansion of `LagrangeTriangle(p)` in 50-digit mpmath arithmetic."""
    exps = monomial_exponents_2d(p)
    if p == 0:
        return exps, np.ones((1, 1), dtype=np.float64)

    exp_to_idx = {e: k for k, e in enumerate(exps)}
    lat = lagrange_triangle_lattice(p)
    with mp.workdps(50):
        pf = mp.mpf(p)
        # Precompute 1D R_m(p * t) polynomials in t
        r1d: list[list[mp.mpf]] = [[mp.mpf(1)]]
        for m in range(1, p + 1):
            poly = _mp_poly_mul_1d(r1d[-1], [-mp.mpf(m - 1), pf])
            inv_m = mp.mpf(1) / mp.mpf(m)
            r1d.append([c * inv_m for c in poly])

        # Precompute bivariate R_m(p * (1 - x - y)) as dict {(a, b): coeff}
        r0_2d: list[dict[tuple[int, int], mp.mpf]] = [{(0, 0): mp.mpf(1)}]
        for m in range(1, p + 1):
            prev = r0_2d[-1]
            c_const = pf - mp.mpf(m - 1)
            inv_m = mp.mpf(1) / mp.mpf(m)
            nxt: dict[tuple[int, int], mp.mpf] = {}
            for (a, b), val in prev.items():
                if not val:
                    continue
                for (da, db), mult in (((0, 0), c_const), ((1, 0), -pf), ((0, 1), -pf)):
                    key = (a + da, b + db)
                    nxt[key] = nxt.get(key, mp.mpf(0)) + val * mult * inv_m
            r0_2d.append(nxt)

        C = np.zeros((len(lat), len(exps)), dtype=np.float64)
        for row, (i0, i1, i2) in enumerate(lat):
            p0 = r0_2d[i0]
            p1 = r1d[i1]
            p2 = r1d[i2]
            accum: dict[tuple[int, int], mp.mpf] = {}
            for (a0, b0), v0 in p0.items():
                if not v0:
                    continue
                for a1, v1 in enumerate(p1):
                    if not v1:
                        continue
                    v01 = v0 * v1
                    for b2, v2 in enumerate(p2):
                        if not v2:
                            continue
                        key = (a0 + a1, b0 + b2)
                        accum[key] = accum.get(key, mp.mpf(0)) + v01 * v2
            for key, val in accum.items():
                C[row, exp_to_idx[key]] = float(val)
        return exps, C


@lru_cache(maxsize=32)
def _lagrange_quad_monomial_coeffs(p: int) -> tuple[list[tuple[int, int]], FloatArray]:
    """Return `(exps, C)` tensor-product monomial expansion of `LagrangeQuad(p)`."""
    exps = [(a, b) for a in range(p + 1) for b in range(p + 1)]
    if p == 0:
        return exps, np.ones((1, 1), dtype=np.float64)
    c1d = _mp_1d_lagrange_monomials(p)
    lat = lagrange_quad_lattice(p)
    C = np.empty((len(lat), (p + 1) ** 2), dtype=np.float64)
    for row, (i, j) in enumerate(lat):
        C[row] = np.outer(c1d[i], c1d[j]).ravel()
    return exps, C


@lru_cache(maxsize=32)
def _lagrange_tetra_monomial_coeffs(p: int) -> tuple[list[tuple[int, int, int]], FloatArray]:
    """Return `(exps, C)` monomial expansion of `LagrangeTetra(p)` in 50-digit mpmath arithmetic."""
    exps = monomial_exponents_3d(p)
    if p == 0:
        return exps, np.ones((1, 1), dtype=np.float64)

    exp_to_idx = {e: k for k, e in enumerate(exps)}
    lat = lagrange_tetra_lattice(p)
    with mp.workdps(50):
        pf = mp.mpf(p)
        r1d: list[list[mp.mpf]] = [[mp.mpf(1)]]
        for m in range(1, p + 1):
            poly = _mp_poly_mul_1d(r1d[-1], [-mp.mpf(m - 1), pf])
            inv_m = mp.mpf(1) / mp.mpf(m)
            r1d.append([c * inv_m for c in poly])

        r0_3d: list[dict[tuple[int, int, int], mp.mpf]] = [{(0, 0, 0): mp.mpf(1)}]
        for m in range(1, p + 1):
            prev = r0_3d[-1]
            c_const = pf - mp.mpf(m - 1)
            inv_m = mp.mpf(1) / mp.mpf(m)
            nxt: dict[tuple[int, int, int], mp.mpf] = {}
            for (a, b, c), val in prev.items():
                if not val:
                    continue
                for (da, db, dc), mult in (((0, 0, 0), c_const), ((1, 0, 0), -pf), ((0, 1, 0), -pf), ((0, 0, 1), -pf)):
                    key = (a + da, b + db, c + dc)
                    nxt[key] = nxt.get(key, mp.mpf(0)) + val * mult * inv_m
            r0_3d.append(nxt)

        C = np.zeros((len(lat), len(exps)), dtype=np.float64)
        for row, (i0, i1, i2, i3) in enumerate(lat):
            p0 = r0_3d[i0]
            p1, p2, p3 = r1d[i1], r1d[i2], r1d[i3]
            accum: dict[tuple[int, int, int], mp.mpf] = {}
            for (a0, b0, c0), v0 in p0.items():
                if not v0:
                    continue
                for a1, v1 in enumerate(p1):
                    if not v1:
                        continue
                    v01 = v0 * v1
                    for b2, v2 in enumerate(p2):
                        if not v2:
                            continue
                        v012 = v01 * v2
                        for c3, v3 in enumerate(p3):
                            if not v3:
                                continue
                            key = (a0 + a1, b0 + b2, c0 + c3)
                            accum[key] = accum.get(key, mp.mpf(0)) + v012 * v3
            for key, val in accum.items():
                C[row, exp_to_idx[key]] = float(val)
        return exps, C


# ---------------------------------------------------------------------------
# Unified Parametric Lagrange Elements
# ---------------------------------------------------------------------------


def _build_dg_dof_names(degree: int, n_nodes: int) -> tuple[str, ...]:
    if degree == 0:
        return ("u",)
    if degree == 1:
        return tuple(f"u{i}" for i in range(n_nodes))
    return tuple(f"u_{i}" for i in range(n_nodes))


def _build_edge_dof_names(degree: int) -> tuple[str, ...]:
    if degree <= 1:
        return ()
    if degree == 2:
        return ("u",)
    return tuple(f"u_{k}/{degree}" for k in range(1, degree))


def _build_interior_dof_names(n_int: int) -> tuple[str, ...]:
    if n_int == 0:
        return ()
    if n_int == 1:
        return ("u_center",)
    return tuple(f"u_c{i}" for i in range(n_int))


class LagrangeTriangle(FiniteElement):
    """Unified arbitrary-degree scalar Lagrange element on triangle: `P{n}` (n >= 1) and `DG_P{n}` (n >= 0)."""

    reference_cell = REFERENCE_TRIANGLE

    def __init__(self, degree: int, *, discontinuous: bool = False) -> None:
        p = _validate_lagrange_degree(degree, discontinuous=discontinuous, family="P")
        self.degree = p
        self.discontinuous = bool(discontinuous)
        self.name = f"DG_P{p}" if self.discontinuous else f"P{p}"
        self.default_quad_order = max(1, 2 * p)
        self.max_supported_deriv = 1 if p == 0 else 3
        self.continuity_order = -1 if self.discontinuous else 0

        nodes = lagrange_reference_nodes("triangle", p)
        n_nodes = len(nodes)
        if self.discontinuous:
            self.dof_layout = DofLayout(
                cell_dofs=_build_dg_dof_names(p, n_nodes),
                discontinuous=True,
                cell_dof_ref_coords=tuple((float(pt[0]), float(pt[1])) for pt in nodes),
            )
        else:
            n_ve = 3 + 3 * max(p - 1, 0)
            int_coords = nodes[n_ve:]
            self.dof_layout = DofLayout(
                vertex_dofs=("u",),
                edge_dofs=_build_edge_dof_names(p),
                cell_dofs=_build_interior_dof_names(len(int_coords)),
                edge_dof_s=tuple(k / p for k in range(1, p)) if p >= 2 else None,
                cell_dof_ref_coords=tuple((float(pt[0]), float(pt[1])) for pt in int_coords)
                if len(int_coords) > 0
                else None,
            )

    def _ensure_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        return _lagrange_triangle_monomial_coeffs(self.degree)

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        n_q = pts.shape[0]
        p = self.degree
        if p == 0:
            val = np.ones((n_q, 1), dtype=np.float64)
            grads = np.zeros((n_q, 1, 2), dtype=np.float64) if max_deriv >= 1 else None
            hess = np.zeros((n_q, 1, 2, 2), dtype=np.float64) if max_deriv >= 2 else None
            d3 = np.zeros((n_q, 1, 2, 2, 2), dtype=np.float64) if max_deriv >= 3 else None
            return Tabulation(values=val, grads=grads, hess=hess, d3=d3)

        xi = pts[:, 0]
        eta = pts[:, 1]
        l0 = 1.0 - xi - eta

        R0 = _eval_falling_factorial_table(p, float(p) * l0, max_deriv)
        R1 = _eval_falling_factorial_table(p, float(p) * xi, max_deriv)
        R2 = _eval_falling_factorial_table(p, float(p) * eta, max_deriv)

        # Scale derivatives wrt (xi, eta): d/dxi(p*l0) = -p, d/deta(p*l0) = -p; d/dxi(p*xi) = p; d/deta(p*eta) = p
        for d in range(1, max_deriv + 1):
            R0[:, d, :] *= (-float(p)) ** d
            R1[:, d, :] *= float(p) ** d
            R2[:, d, :] *= float(p) ** d

        lat = lagrange_triangle_lattice(p)
        i0 = np.array([t[0] for t in lat], dtype=np.int64)
        i1 = np.array([t[1] for t in lat], dtype=np.int64)
        i2 = np.array([t[2] for t in lat], dtype=np.int64)

        A0, B0, C0 = R0[i0, 0, :].T, R1[i1, 0, :].T, R2[i2, 0, :].T
        values = A0 * B0 * C0

        grads = None
        if max_deriv >= 1:
            A1, B1, C1 = R0[i0, 1, :].T, R1[i1, 1, :].T, R2[i2, 1, :].T
            gx = (A1 * B0 + A0 * B1) * C0
            gy = (A1 * C0 + A0 * C1) * B0
            grads = np.stack([gx, gy], axis=-1)

        hess = None
        if max_deriv >= 2:
            A2, B2, C2 = R0[i0, 2, :].T, R1[i1, 2, :].T, R2[i2, 2, :].T
            hxx = (A2 * B0 + 2.0 * A1 * B1 + A0 * B2) * C0
            hxy = A2 * B0 * C0 + A1 * (B1 * C0 + B0 * C1) + A0 * B1 * C1
            hyy = (A2 * C0 + 2.0 * A1 * C1 + A0 * C2) * B0
            hess = np.empty((n_q, len(lat), 2, 2), dtype=np.float64)
            hess[:, :, 0, 0] = hxx
            hess[:, :, 0, 1] = hess[:, :, 1, 0] = hxy
            hess[:, :, 1, 1] = hyy

        d3 = None
        if max_deriv >= 3:
            A3, B3, C3 = R0[i0, 3, :].T, R1[i1, 3, :].T, R2[i2, 3, :].T
            dxxx = (A3 * B0 + 3.0 * A2 * B1 + 3.0 * A1 * B2 + A0 * B3) * C0
            dxxy = (A3 * B0 + 2.0 * A2 * B1 + A1 * B2) * C0 + (A2 * B0 + 2.0 * A1 * B1 + A0 * B2) * C1
            dxyy = (A3 * C0 + 2.0 * A2 * C1 + A1 * C2) * B0 + (A2 * C0 + 2.0 * A1 * C1 + A0 * C2) * B1
            dyyy = (A3 * C0 + 3.0 * A2 * C1 + 3.0 * A1 * C2 + A0 * C3) * B0
            d3 = np.empty((n_q, len(lat), 2, 2, 2), dtype=np.float64)
            d3[:, :, 0, 0, 0] = dxxx
            d3[:, :, 0, 0, 1] = d3[:, :, 0, 1, 0] = d3[:, :, 1, 0, 0] = dxxy
            d3[:, :, 0, 1, 1] = d3[:, :, 1, 0, 1] = d3[:, :, 1, 1, 0] = dxyy
            d3[:, :, 1, 1, 1] = dyyy

        return Tabulation(values=values, grads=grads, hess=hess, d3=d3)


class LagrangeQuad(FiniteElement):
    """Unified arbitrary-degree tensor-product Lagrange element on `[0, 1]^2` (`Q{n}` and `DG_Q{n}`)."""

    reference_cell = REFERENCE_QUAD

    def __init__(self, degree: int, *, discontinuous: bool = False) -> None:
        p = _validate_lagrange_degree(degree, discontinuous=discontinuous, family="Q")
        self.degree = p
        self.discontinuous = bool(discontinuous)
        self.name = f"DG_Q{p}" if self.discontinuous else f"Q{p}"
        self.default_quad_order = max(1, 2 * p + 1) if p >= 1 else 1
        self.max_supported_deriv = 1 if p == 0 else 3
        self.continuity_order = -1 if self.discontinuous else 0

        nodes = lagrange_reference_nodes("quad", p)
        n_nodes = len(nodes)
        if self.discontinuous:
            self.dof_layout = DofLayout(
                cell_dofs=_build_dg_dof_names(p, n_nodes),
                discontinuous=True,
                cell_dof_ref_coords=tuple((float(pt[0]), float(pt[1])) for pt in nodes),
            )
        else:
            n_ve = 4 + 4 * max(p - 1, 0)
            int_coords = nodes[n_ve:]
            self.dof_layout = DofLayout(
                vertex_dofs=("u",),
                edge_dofs=_build_edge_dof_names(p),
                cell_dofs=_build_interior_dof_names(len(int_coords)),
                edge_dof_s=tuple(k / p for k in range(1, p)) if p >= 2 else None,
                cell_dof_ref_coords=tuple((float(pt[0]), float(pt[1])) for pt in int_coords)
                if len(int_coords) > 0
                else None,
            )

    def _ensure_coeffs(self) -> tuple[list[tuple[int, int]], FloatArray]:
        return _lagrange_quad_monomial_coeffs(self.degree)

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        n_q = pts.shape[0]
        p = self.degree
        if p == 0:
            val = np.ones((n_q, 1), dtype=np.float64)
            grads = np.zeros((n_q, 1, 2), dtype=np.float64) if max_deriv >= 1 else None
            hess = np.zeros((n_q, 1, 2, 2), dtype=np.float64) if max_deriv >= 2 else None
            d3 = np.zeros((n_q, 1, 2, 2, 2), dtype=np.float64) if max_deriv >= 3 else None
            return Tabulation(values=val, grads=grads, hess=hess, d3=d3)

        Lx = _eval_1d_equispaced_lagrange(p, pts[:, 0], max_deriv)
        Ly = _eval_1d_equispaced_lagrange(p, pts[:, 1], max_deriv)
        lat = lagrange_quad_lattice(p)
        ix = np.array([t[0] for t in lat], dtype=np.int64)
        iy = np.array([t[1] for t in lat], dtype=np.int64)

        X0, Y0 = Lx[ix, 0, :].T, Ly[iy, 0, :].T
        values = X0 * Y0

        grads = None
        if max_deriv >= 1:
            X1, Y1 = Lx[ix, 1, :].T, Ly[iy, 1, :].T
            grads = np.stack([X1 * Y0, X0 * Y1], axis=-1)

        hess = None
        if max_deriv >= 2:
            X2, Y2 = Lx[ix, 2, :].T, Ly[iy, 2, :].T
            hess = np.empty((n_q, len(lat), 2, 2), dtype=np.float64)
            hess[:, :, 0, 0] = X2 * Y0
            hess[:, :, 0, 1] = hess[:, :, 1, 0] = X1 * Y1
            hess[:, :, 1, 1] = X0 * Y2

        d3 = None
        if max_deriv >= 3:
            X3, Y3 = Lx[ix, 3, :].T, Ly[iy, 3, :].T
            d3 = np.empty((n_q, len(lat), 2, 2, 2), dtype=np.float64)
            d3[:, :, 0, 0, 0] = X3 * Y0
            d3[:, :, 0, 0, 1] = d3[:, :, 0, 1, 0] = d3[:, :, 1, 0, 0] = X2 * Y1
            d3[:, :, 0, 1, 1] = d3[:, :, 1, 0, 1] = d3[:, :, 1, 1, 0] = X1 * Y2
            d3[:, :, 1, 1, 1] = X0 * Y3

        return Tabulation(values=values, grads=grads, hess=hess, d3=d3)

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = False,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        return super().pushforward(tab, geom, mesh, cell_indices, is_affine=False, geometry_map=geometry_map)


class LagrangeTetra(FiniteElement):
    """Unified arbitrary-degree scalar Lagrange element on tetrahedron: `P{n}_3D` (n >= 1) and `DG_P{n}_3D` (n >= 0)."""

    reference_cell = REFERENCE_TETRAHEDRON

    def __init__(self, degree: int, *, discontinuous: bool = False) -> None:
        p = _validate_lagrange_degree(degree, discontinuous=discontinuous, family="P")
        self.degree = p
        self.discontinuous = bool(discontinuous)
        self.name = f"DG_P{p}_3D" if self.discontinuous else f"P{p}_3D"
        self.default_quad_order = max(1, 2 * p)
        self.max_supported_deriv = 1 if p == 0 else 3
        self.continuity_order = -1 if self.discontinuous else 0

        nodes = lagrange_reference_nodes("tetra", p)
        n_nodes = len(nodes)
        if self.discontinuous:
            self.dof_layout = DofLayout(
                cell_dofs=_build_dg_dof_names(p, n_nodes),
                discontinuous=True,
                cell_dof_ref_coords=tuple((float(pt[0]), float(pt[1]), float(pt[2])) for pt in nodes),
            )
        else:
            n_f_per = max(0, (p - 1) * (p - 2) // 2)
            n_vef = 4 + 6 * max(p - 1, 0) + 4 * n_f_per
            int_coords = nodes[n_vef:]
            face_dofs = ("u_face",) if n_f_per == 1 else tuple(f"u_f{i}" for i in range(n_f_per))
            self.dof_layout = DofLayout(
                vertex_dofs=("u",),
                edge_dofs=_build_edge_dof_names(p),
                face_dofs=face_dofs,
                cell_dofs=_build_interior_dof_names(len(int_coords)),
                edge_dof_s=tuple(k / p for k in range(1, p)) if p >= 2 else None,
                cell_dof_ref_coords=(
                    tuple((float(pt[0]), float(pt[1]), float(pt[2])) for pt in int_coords)
                    if len(int_coords) > 0
                    else None
                ),
            )

    def _ensure_coeffs(self) -> tuple[list[tuple[int, int, int]], FloatArray]:
        return _lagrange_tetra_monomial_coeffs(self.degree)

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        n_q = pts.shape[0]
        p = self.degree
        if p == 0:
            val = np.ones((n_q, 1), dtype=np.float64)
            grads = np.zeros((n_q, 1, 3), dtype=np.float64) if max_deriv >= 1 else None
            hess = np.zeros((n_q, 1, 3, 3), dtype=np.float64) if max_deriv >= 2 else None
            d3 = np.zeros((n_q, 1, 3, 3, 3), dtype=np.float64) if max_deriv >= 3 else None
            return Tabulation(values=val, grads=grads, hess=hess, d3=d3)

        xi, eta, zeta = pts[:, 0], pts[:, 1], pts[:, 2]
        l0 = 1.0 - xi - eta - zeta

        R0 = _eval_falling_factorial_table(p, float(p) * l0, max_deriv)
        R1 = _eval_falling_factorial_table(p, float(p) * xi, max_deriv)
        R2 = _eval_falling_factorial_table(p, float(p) * eta, max_deriv)
        R3 = _eval_falling_factorial_table(p, float(p) * zeta, max_deriv)

        for d in range(1, max_deriv + 1):
            R0[:, d, :] *= (-float(p)) ** d
            R1[:, d, :] *= float(p) ** d
            R2[:, d, :] *= float(p) ** d
            R3[:, d, :] *= float(p) ** d

        lat = lagrange_tetra_lattice(p)
        i0 = np.array([t[0] for t in lat], dtype=np.int64)
        i1 = np.array([t[1] for t in lat], dtype=np.int64)
        i2 = np.array([t[2] for t in lat], dtype=np.int64)
        i3 = np.array([t[3] for t in lat], dtype=np.int64)

        A = [R0[i0, d, :].T for d in range(max_deriv + 1)]
        B = [R1[i1, d, :].T for d in range(max_deriv + 1)]
        C = [R2[i2, d, :].T for d in range(max_deriv + 1)]
        D = [R3[i3, d, :].T for d in range(max_deriv + 1)]

        def _deriv3(a: int, b: int, c: int) -> FloatArray:
            acc = np.zeros((n_q, len(lat)), dtype=np.float64)
            for r in range(a + 1):
                ca = math.comb(a, r)
                for s in range(b + 1):
                    cb = ca * math.comb(b, s)
                    for t in range(c + 1):
                        w = float(cb * math.comb(c, t))
                        acc += w * A[r + s + t] * B[a - r] * C[b - s] * D[c - t]
            return acc

        values = A[0] * B[0] * C[0] * D[0]

        grads = None
        if max_deriv >= 1:
            grads = np.stack([_deriv3(1, 0, 0), _deriv3(0, 1, 0), _deriv3(0, 0, 1)], axis=-1)

        hess = None
        if max_deriv >= 2:
            hess = np.empty((n_q, len(lat), 3, 3), dtype=np.float64)
            for ax0 in range(3):
                for ax1 in range(ax0, 3):
                    cnt = [0, 0, 0]
                    cnt[ax0] += 1
                    cnt[ax1] += 1
                    val_h = _deriv3(cnt[0], cnt[1], cnt[2])
                    hess[:, :, ax0, ax1] = val_h
                    hess[:, :, ax1, ax0] = val_h

        d3 = None
        if max_deriv >= 3:
            d3 = np.empty((n_q, len(lat), 3, 3, 3), dtype=np.float64)
            for ax0 in range(3):
                for ax1 in range(ax0, 3):
                    for ax2 in range(ax1, 3):
                        cnt = [0, 0, 0]
                        cnt[ax0] += 1
                        cnt[ax1] += 1
                        cnt[ax2] += 1
                        val_d3 = _deriv3(cnt[0], cnt[1], cnt[2])
                        for perm in {
                            (ax0, ax1, ax2),
                            (ax0, ax2, ax1),
                            (ax1, ax0, ax2),
                            (ax1, ax2, ax0),
                            (ax2, ax0, ax1),
                            (ax2, ax1, ax0),
                        }:
                            d3[:, :, perm[0], perm[1], perm[2]] = val_d3

        return Tabulation(values=values, grads=grads, hess=hess, d3=d3)


# ---------------------------------------------------------------------------
# Named canonical subclasses for backward compatibility & direct imports
# ---------------------------------------------------------------------------


if TYPE_CHECKING:

    class _FixedLagrangeTriangle(LagrangeTriangle):
        def __init__(self) -> None: ...

    class _FixedLagrangeQuad(LagrangeQuad):
        def __init__(self) -> None: ...

    class _FixedLagrangeTetra(LagrangeTetra):
        def __init__(self) -> None: ...


@overload
def _make_lagrange_subclass(
    cls_name: str, base_cls: type[LagrangeTriangle], degree: int, discontinuous: bool
) -> type[_FixedLagrangeTriangle]: ...


@overload
def _make_lagrange_subclass(
    cls_name: str, base_cls: type[LagrangeQuad], degree: int, discontinuous: bool
) -> type[_FixedLagrangeQuad]: ...


@overload
def _make_lagrange_subclass(
    cls_name: str, base_cls: type[LagrangeTetra], degree: int, discontinuous: bool
) -> type[_FixedLagrangeTetra]: ...


def _make_lagrange_subclass(
    cls_name: str,
    base_cls: type[LagrangeTriangle] | type[LagrangeQuad] | type[LagrangeTetra],
    degree: int,
    discontinuous: bool,
) -> type[FiniteElement]:
    proto = base_cls(degree, discontinuous=discontinuous)

    def _init(self: Any) -> None:
        base_cls.__init__(self, degree, discontinuous=discontinuous)

    ns = {
        "__init__": _init,
        "__doc__": f"Canonical {base_cls.__name__} subclass (degree={degree}, discontinuous={discontinuous}).",
        "name": proto.name,
        "degree": degree,
        "reference_cell": base_cls.reference_cell,
        "default_quad_order": proto.default_quad_order,
        "max_supported_deriv": proto.max_supported_deriv,
        "continuity_order": proto.continuity_order,
        "dof_layout": proto.dof_layout,
    }
    return cast("type[FiniteElement]", type(cls_name, (base_cls,), ns))


DiscontinuousLagrangeP0 = _make_lagrange_subclass("DiscontinuousLagrangeP0", LagrangeTriangle, 0, True)
LagrangeP1 = _make_lagrange_subclass("LagrangeP1", LagrangeTriangle, 1, False)
DiscontinuousLagrangeP1 = _make_lagrange_subclass("DiscontinuousLagrangeP1", LagrangeTriangle, 1, True)
LagrangeP2 = _make_lagrange_subclass("LagrangeP2", LagrangeTriangle, 2, False)
DiscontinuousLagrangeP2 = _make_lagrange_subclass("DiscontinuousLagrangeP2", LagrangeTriangle, 2, True)
LagrangeP3 = _make_lagrange_subclass("LagrangeP3", LagrangeTriangle, 3, False)
DiscontinuousLagrangeP3 = _make_lagrange_subclass("DiscontinuousLagrangeP3", LagrangeTriangle, 3, True)

DiscontinuousLagrangeQ0 = _make_lagrange_subclass("DiscontinuousLagrangeQ0", LagrangeQuad, 0, True)
LagrangeQ1 = _make_lagrange_subclass("LagrangeQ1", LagrangeQuad, 1, False)
DiscontinuousLagrangeQ1 = _make_lagrange_subclass("DiscontinuousLagrangeQ1", LagrangeQuad, 1, True)
LagrangeQ2 = _make_lagrange_subclass("LagrangeQ2", LagrangeQuad, 2, False)
DiscontinuousLagrangeQ2 = _make_lagrange_subclass("DiscontinuousLagrangeQ2", LagrangeQuad, 2, True)
LagrangeQ3 = _make_lagrange_subclass("LagrangeQ3", LagrangeQuad, 3, False)
DiscontinuousLagrangeQ3 = _make_lagrange_subclass("DiscontinuousLagrangeQ3", LagrangeQuad, 3, True)

LagrangeP1_3D = _make_lagrange_subclass("LagrangeP1_3D", LagrangeTetra, 1, False)
LagrangeP2_3D = _make_lagrange_subclass("LagrangeP2_3D", LagrangeTetra, 2, False)
LagrangeP3_3D = _make_lagrange_subclass("LagrangeP3_3D", LagrangeTetra, 3, False)
DiscontinuousLagrangeP0_3D = _make_lagrange_subclass("DiscontinuousLagrangeP0_3D", LagrangeTetra, 0, True)
DiscontinuousLagrangeP1_3D = _make_lagrange_subclass("DiscontinuousLagrangeP1_3D", LagrangeTetra, 1, True)
