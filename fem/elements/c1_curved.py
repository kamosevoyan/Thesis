"""High-order C1 elements: Boisserie's Full Heptic (P7) and Bernadou curvilinear C1 triangles."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from fem.elements.base import DofLayout, FiniteElement, Tabulation, validate_curved_geometry_map
from fem.elements.c1_elements import ArgyrisP5, BellP5
from fem.elements.c2_curved import _dubiner_derivs_mp, dubiner_derivs_batch
from fem.reference.cells import REFERENCE_TRIANGLE
from fem.transforms.dof_transform import bernadou_curved_M, kirby_heptic_M

if TYPE_CHECKING:
    from fem.mesh.mesh import Mesh
    from fem.transforms.geometry import GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray


def _invert_basic_ref_dubiner(
    degree: int, edge_specs: list[tuple[str, int, int]], interior_pts_frac: list[tuple[int, int, int]]
) -> tuple[list[tuple[int, int]], FloatArray]:
    """Build and invert (N, N) reference Vandermonde matrix in Proriol-Dubiner basis at 65-digit precision."""
    import mpmath

    modes = [(i, k - i) for k in range(degree + 1) for i in range(k + 1)]
    n = len(modes)
    with mpmath.workdps(65):
        mp = mpmath.mp
        zero = mp.mpf(0)
        one = mp.mpf(1)
        inv_sqrt2 = one / mpmath.sqrt(2)
        verts = [(zero, zero), (one, zero), (zero, one)]
        local_edges = ((1, 2), (0, 2), (0, 1))
        n_hats = [(inv_sqrt2, inv_sqrt2), (-one, zero), (zero, -one)]

        rows: list[list[mpmath.mpf]] = []
        # 18 vertex DOFs: (u, ux, uy, uxx, uxy, uyy) at each vertex
        for vx, vy in verts:
            d = _dubiner_derivs_mp(degree, vx, vy, 2)
            rows.extend([d[(0, 0)], d[(1, 0)], d[(0, 1)], d[(2, 0)], d[(1, 1)], d[(0, 2)]])

        # Edge DOFs along v_a -> v_b
        for e, (a, b) in enumerate(local_edges):
            va_x, va_y = verts[a]
            vb_x, vb_y = verts[b]
            n0, n1 = n_hats[e]
            for kind, num, den in edge_specs:
                s = mp.mpf(num) / mp.mpf(den)
                px = (one - s) * va_x + s * vb_x
                py = (one - s) * va_y + s * vb_y
                if kind == "u":
                    d = _dubiner_derivs_mp(degree, px, py, 0)
                    rows.append(d[(0, 0)])
                elif kind == "dn":
                    d = _dubiner_derivs_mp(degree, px, py, 1)
                    rows.append([n0 * gx + n1 * gy for gx, gy in zip(d[(1, 0)], d[(0, 1)])])
                else:
                    raise ValueError(f"Unknown edge DOF kind '{kind}'.")

        # Interior cell value DOFs
        for num_x, num_y, den in interior_pts_frac:
            px = mp.mpf(num_x) / mp.mpf(den)
            py = mp.mpf(num_y) / mp.mpf(den)
            d = _dubiner_derivs_mp(degree, px, py, 0)
            rows.append(d[(0, 0)])

        assert len(rows) == n
        C_mp = mpmath.matrix(rows) ** -1
        # Column j holds the Dubiner expansion coefficients of reference basis function j
        C_dub = np.array([[float(C_mp[m, j]) for j in range(n)] for m in range(n)], dtype=np.float64)
        return modes, C_dub


def _eval_dubiner_basis_2d(degree: int, C_dub: FloatArray, ref_pts: ArrayLike, max_deriv: int) -> Tabulation:
    """Evaluate 2D triangular reference basis and derivatives up to `max_deriv` in Proriol-Dubiner basis."""
    pts = np.asarray(ref_pts, dtype=np.float64)
    dr = dubiner_derivs_batch(degree, pts, max_deriv=max_deriv)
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
    return Tabulation(values=values, grads=grads, hess=hess)


_P7_EDGE_SPECS: list[tuple[str, int, int]] = [("u", 1, 4), ("dn", 1, 4), ("dn", 1, 2), ("dn", 3, 4), ("u", 3, 4)]
_P7_INTERIOR_FRAC: list[tuple[int, int, int]] = [(1, 1, 4), (2, 1, 4), (1, 2, 4)]

_P9_EDGE_SPECS: list[tuple[str, int, int]] = [
    ("u", 1, 6),
    ("dn", 1, 6),
    ("u", 2, 6),
    ("dn", 2, 6),
    ("dn", 1, 2),
    ("dn", 4, 6),
    ("u", 4, 6),
    ("dn", 5, 6),
    ("u", 5, 6),
]
_P9_INTERIOR_FRAC: list[tuple[int, int, int]] = [(i, j, 6) for i in range(1, 5) for j in range(1, 6 - i)]


@lru_cache(maxsize=1)
def _basic_p7_data() -> tuple[list[tuple[int, int]], FloatArray]:
    """Return cached (modes, C_dub) for 36-DOF Boisserie Full Heptic P7 reference element."""
    return _invert_basic_ref_dubiner(7, _P7_EDGE_SPECS, _P7_INTERIOR_FRAC)


@lru_cache(maxsize=1)
def _basic_p9_data() -> tuple[list[tuple[int, int]], FloatArray]:
    """Return cached (modes, C_dub) for 55-DOF Bernadou P9 reference element."""
    return _invert_basic_ref_dubiner(9, _P9_EDGE_SPECS, _P9_INTERIOR_FRAC)


class FullHepticP7(FiniteElement):
    """Boisserie (1989) C1-conforming straight full heptic P7 triangle (36 DOFs)."""

    name = "Heptic"
    reference_cell = REFERENCE_TRIANGLE
    degree = 7
    default_quad_order = 14
    max_supported_deriv = 2
    continuity_order = 1
    supported_curved_degrees = ()
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("u_1/4", "dn_1/4", "dn", "dn_3/4", "u_3/4"),
        cell_dofs=("u_e0", "u_e1", "u_e2"),
        edge_dof_s=(0.25, 0.25, 0.5, 0.75, 0.75),
        cell_dof_ref_coords=((0.25, 0.25), (0.5, 0.25), (0.25, 0.5)),
    )

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        _, C_dub = _basic_p7_data()
        return _eval_dubiner_basis_2d(7, C_dub, ref_pts, max_deriv)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        return kirby_heptic_M(mesh, cell_indices)


class _BaseCurvedC1(FiniteElement):
    """Base class for Bernadou C1-compatible curvilinear finite elements (F_K in (P_n)^2)."""

    reference_cell = REFERENCE_TRIANGLE
    max_supported_deriv = 2
    continuity_order = 1
    uses_geometry_map_in_transform = True
    geo_degree: int
    family: str  # "argyris" or "bell"

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        if self.geo_degree == 3:
            _, C_dub = _basic_p7_data()
            return _eval_dubiner_basis_2d(7, C_dub, ref_pts, max_deriv)
        _, C_dub = _basic_p9_data()
        return _eval_dubiner_basis_2d(9, C_dub, ref_pts, max_deriv)

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray:
        validate_curved_geometry_map(self, geometry_map, mesh=mesh, cell_indices=cell_indices)
        return bernadou_curved_M(mesh, cell_indices, geometry_map, degree=self.geo_degree, family=self.family)


class CurvedArgyrisP3(_BaseCurvedC1):
    """Bernadou C1-compatible curved Argyris element for F_K in (P3)^2 (24 physical DOFs -> P7 ref)."""

    name = "CurvedArgyrisP3"
    straight_companion = ArgyrisP5
    geo_degree = 3
    supported_curved_degrees = (3,)
    family = "argyris"
    degree = 5
    default_quad_order = 12
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("dn",),
        cell_dofs=tuple(f"u_e{i}" for i in range(3)),
        cell_dof_ref_coords=((0.25, 0.25), (0.5, 0.25), (0.25, 0.5)),
    )


class CurvedArgyrisP5(_BaseCurvedC1):
    """Bernadou C1-compatible curved Argyris element for F_K* in (P5)^2 (31 physical DOFs -> P9 ref)."""

    name = "CurvedArgyrisP5"
    straight_companion = ArgyrisP5
    geo_degree = 5
    supported_curved_degrees = (5,)
    family = "argyris"
    degree = 5
    default_quad_order = 16
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("dn",),
        cell_dofs=tuple(f"u_e{i}" for i in range(10)),
        cell_dof_ref_coords=tuple((i / 6.0, j / 6.0) for i, j, _ in _P9_INTERIOR_FRAC),
    )


class CurvedBellP3(_BaseCurvedC1):
    """Bernadou C1-compatible curved Bell element for F_K in (P3)^2 (21 physical DOFs -> P7 ref)."""

    name = "CurvedBellP3"
    straight_companion = BellP5
    geo_degree = 3
    supported_curved_degrees = (3,)
    family = "bell"
    degree = 4
    default_quad_order = 12
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        cell_dofs=tuple(f"u_e{i}" for i in range(3)),
        cell_dof_ref_coords=((0.25, 0.25), (0.5, 0.25), (0.25, 0.5)),
    )


class CurvedBellP5(_BaseCurvedC1):
    """Bernadou C1-compatible curved Bell element for F_K* in (P5)^2 (28 physical DOFs -> P9 ref)."""

    name = "CurvedBellP5"
    straight_companion = BellP5
    geo_degree = 5
    supported_curved_degrees = (5,)
    family = "bell"
    degree = 4
    default_quad_order = 16
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        cell_dofs=tuple(f"u_e{i}" for i in range(10)),
        cell_dof_ref_coords=tuple((i / 6.0, j / 6.0) for i, j, _ in _P9_INTERIOR_FRAC),
    )
