"""High-order C1 elements: Boisserie's Full Heptic (P7) and Bernadou curvilinear C1 triangles."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from fem.elements.base import DofLayout, FiniteElement, Tabulation, _eval_monomial_basis_2d, monomial_exponents_2d
from fem.elements.c1_elements import ArgyrisP5, BellP5
from fem.reference.cells import REFERENCE_TRIANGLE
from fem.transforms.dof_transform import bernadou_curved_M, kirby_heptic_M


def _invert_basic_ref_vandermonde(
    degree: int, edge_specs: list[tuple[str, int, int]], interior_pts_frac: list[tuple[int, int, int]]
):
    """Build and invert (N, N) reference Vandermonde matrix at 65-digit mpmath precision."""
    import mpmath

    exps = monomial_exponents_2d(degree)
    n = len(exps)
    with mpmath.workdps(65):
        mp = mpmath.mp
        zero = mp.mpf(0)
        one = mp.mpf(1)
        inv_sqrt2 = one / mpmath.sqrt(2)
        verts = [(zero, zero), (one, zero), (zero, one)]
        local_edges = ((1, 2), (0, 2), (0, 1))
        n_hats = [(inv_sqrt2, inv_sqrt2), (-one, zero), (zero, -one)]

        V = mpmath.zeros(n, n)

        def eval_mon(p: int, q: int, x, y):
            xp = one if p == 0 else x**p
            yq = one if q == 0 else y**q
            val = xp * yq
            dx = (mp.mpf(p) * (one if p == 1 else x ** (p - 1)) * yq) if p > 0 else zero
            dy = (mp.mpf(q) * xp * (one if q == 1 else y ** (q - 1))) if q > 0 else zero
            dxx = (mp.mpf(p * (p - 1)) * (one if p == 2 else x ** (p - 2)) * yq) if p > 1 else zero
            dxy = (
                mp.mpf(p * q) * (one if p == 1 else x ** (p - 1)) * (one if q == 1 else y ** (q - 1))
                if (p > 0 and q > 0)
                else zero
            )
            dyy = (mp.mpf(q * (q - 1)) * xp * (one if q == 2 else y ** (q - 2))) if q > 1 else zero
            return val, dx, dy, dxx, dxy, dyy

        for i, (p, q) in enumerate(exps):
            col = 0
            # 18 vertex DOFs
            for vx, vy in verts:
                v_vals = eval_mon(p, q, vx, vy)
                for offset, vv in enumerate(v_vals):
                    V[i, col + offset] = vv
                col += 6

            # Edge DOFs along v_a -> v_b
            for e, (a, b) in enumerate(local_edges):
                va_x, va_y = verts[a]
                vb_x, vb_y = verts[b]
                n0, n1 = n_hats[e]
                for kind, num, den in edge_specs:
                    s = mp.mpf(num) / mp.mpf(den)
                    px = (one - s) * va_x + s * vb_x
                    py = (one - s) * va_y + s * vb_y
                    val, dx, dy, _, _, _ = eval_mon(p, q, px, py)
                    if kind == "u":
                        V[i, col] = val
                    elif kind == "dn":
                        V[i, col] = n0 * dx + n1 * dy
                    else:
                        raise ValueError(f"Unknown edge DOF kind '{kind}'.")
                    col += 1

            # Interior cell value DOFs
            for num_x, num_y, den in interior_pts_frac:
                px = mp.mpf(num_x) / mp.mpf(den)
                py = mp.mpf(num_y) / mp.mpf(den)
                val, _, _, _, _, _ = eval_mon(p, q, px, py)
                V[i, col] = val
                col += 1

            assert col == n

        C_mp = V**-1
        C = np.array([[float(C_mp[j, i]) for i in range(n)] for j in range(n)], dtype=np.float64)
        return exps, C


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
def _basic_p7_data() -> tuple[list[tuple[int, int]], np.ndarray]:
    """Return cached (exps, C) for 36-DOF Boisserie Full Heptic P7 reference element."""
    return _invert_basic_ref_vandermonde(7, _P7_EDGE_SPECS, _P7_INTERIOR_FRAC)


@lru_cache(maxsize=1)
def _basic_p9_data() -> tuple[list[tuple[int, int]], np.ndarray]:
    """Return cached (exps, C) for 55-DOF Bernadou P9 reference element."""
    return _invert_basic_ref_vandermonde(9, _P9_EDGE_SPECS, _P9_INTERIOR_FRAC)


class FullHepticP7(FiniteElement):
    """Boisserie (1989) C1-conforming straight full heptic P7 triangle (36 DOFs)."""

    name = "Heptic"
    reference_cell = REFERENCE_TRIANGLE
    degree = 7
    default_quad_order = 14
    max_supported_deriv = 2
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        edge_dofs=("u_1/4", "dn_1/4", "dn", "dn_3/4", "u_3/4"),
        cell_dofs=("u_e0", "u_e1", "u_e2"),
        edge_dof_s=(0.25, 0.25, 0.5, 0.75, 0.75),
        cell_dof_ref_coords=((0.25, 0.25), (0.5, 0.25), (0.25, 0.5)),
    )

    def tabulate(self, ref_pts: np.ndarray, max_deriv: int = 1, subcell_ids: np.ndarray | None = None) -> Tabulation:
        exps, C = _basic_p7_data()
        return _eval_monomial_basis_2d(np.asarray(ref_pts, dtype=np.float64), exps, C, max_deriv)

    def transform_matrix(self, mesh, cell_indices: np.ndarray, geometry_map=None) -> np.ndarray:
        return kirby_heptic_M(mesh, cell_indices)


class _BaseCurvedC1(FiniteElement):
    """Base class for Bernadou C1-compatible curvilinear finite elements (F_K in (P_n)^2)."""

    reference_cell = REFERENCE_TRIANGLE
    max_supported_deriv = 2
    uses_geometry_map_in_transform = True
    geo_degree: int
    family: str  # "argyris" or "bell"

    def tabulate(self, ref_pts: np.ndarray, max_deriv: int = 1, subcell_ids: np.ndarray | None = None) -> Tabulation:
        exps, C = _basic_p7_data() if self.geo_degree == 3 else _basic_p9_data()
        return _eval_monomial_basis_2d(np.asarray(ref_pts, dtype=np.float64), exps, C, max_deriv)

    def transform_matrix(self, mesh, cell_indices: np.ndarray, geometry_map=None) -> np.ndarray:
        return bernadou_curved_M(mesh, cell_indices, geometry_map, degree=self.geo_degree, family=self.family)


class CurvedArgyrisP3(_BaseCurvedC1):
    """Bernadou C1-compatible curved Argyris element for F_K in (P3)^2 (24 physical DOFs -> P7 ref)."""

    name = "CurvedArgyrisP3"
    straight_companion = ArgyrisP5
    geo_degree = 3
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
    family = "bell"
    degree = 4
    default_quad_order = 16
    dof_layout = DofLayout(
        vertex_dofs=("u", "ux", "uy", "uxx", "uxy", "uyy"),
        cell_dofs=tuple(f"u_e{i}" for i in range(10)),
        cell_dof_ref_coords=tuple((i / 6.0, j / 6.0) for i, j, _ in _P9_INTERIOR_FRAC),
    )
