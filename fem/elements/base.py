"""Unified FiniteElement abstraction and exact SymPy-to-NumPy polynomial tabulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import sympy as sp

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fem.mesh.mesh import Mesh
    from fem.reference.cells import ReferenceCell
    from fem.transforms.geometry import GeometryData, GeometryMap
    from fem.typing import ArrayLike, FloatArray, IntArray


@dataclass(frozen=True)
class DofLayout:
    """Topological DOF layout attached to reference vertices, edges, faces, and cells."""

    vertex_dofs: tuple[str, ...] = ()
    edge_dofs: tuple[str, ...] = ()
    face_dofs: tuple[str, ...] = ()
    cell_dofs: tuple[str, ...] = ()
    discontinuous: bool = False
    edge_dof_s: tuple[float, ...] | None = None
    edge_dof_flip_perm: tuple[int, ...] | None = None
    cell_dof_ref_coords: tuple[tuple[float, ...], ...] | None = None

    def total_dofs(self, ref_cell: ReferenceCell) -> int:
        if self.discontinuous:
            return len(self.cell_dofs)
        return (
            ref_cell.n_vertices * len(self.vertex_dofs)
            + ref_cell.n_edges * len(self.edge_dofs)
            + (ref_cell.n_faces * len(self.face_dofs) if ref_cell.dim == 3 else 0)
            + len(self.cell_dofs)
        )


@dataclass
class Tabulation:
    """Reference basis values and derivatives at quadrature points."""

    values: FloatArray  # (N_q, N_ref) or (N_q, N_ref, val_dim)
    grads: FloatArray | None = None  # (N_q, N_ref, dim)
    hess: FloatArray | None = None  # (N_q, N_ref, dim, dim)
    d3: FloatArray | None = None  # (N_q, N_ref, dim, dim, dim)


@dataclass
class PhysicalBasis:
    """Physical basis values and derivatives pushed forward onto all cells."""

    values: FloatArray  # (N_c, N_q, N_dofs) or (N_c, N_q, N_dofs, val_dim)
    grads: FloatArray | None = None  # (N_c, N_q, N_dofs, dim)
    hess: FloatArray | None = None  # (N_c, N_q, N_dofs, dim, dim)
    d3: FloatArray | None = None  # (N_c, N_q, N_dofs, dim, dim, dim)


class FiniteElement(ABC):
    """Abstract base class for Ciarlet finite elements $(K, P, \\Sigma)$."""

    name: str
    reference_cell: ReferenceCell
    degree: int
    default_quad_order: int
    value_shape: tuple[int, ...] = ()
    dof_layout: DofLayout
    is_macro: bool = False
    macro_mode: str | None = None
    is_nonconforming: bool = False
    max_supported_deriv: int = 1
    continuity_order: int = 0  # 0: C0/H1 (or -1 if dof_layout.discontinuous), 1: C1/H2, 2: C2/H3
    straight_companion: type[FiniteElement] | None = None
    uses_geometry_map_in_transform: bool = False
    supported_curved_degrees: tuple[int, ...] | None = None
    requires_cartesian_rect: bool = False

    @property
    def is_h2_compatible(self) -> bool:
        """Return True if this element is valid for 4th-order (H2 / Biharmonic) variational forms."""
        return self.continuity_order >= 1

    @property
    def n_dofs(self) -> int:
        return self.dof_layout.total_dofs(self.reference_cell)

    @abstractmethod
    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        """Tabulate reference basis values (and derivatives) at ref_pts."""

    def transform_matrix(
        self, mesh: Mesh, cell_indices: IntArray, geometry_map: GeometryMap | None = None
    ) -> FloatArray | None:
        """Return per-cell Kirby/Hermite matrix M_K (N_c, N_phys, N_ref) or None if identity."""
        return None

    def pushforward(
        self,
        tab: Tabulation,
        geom: GeometryData,
        mesh: Mesh,
        cell_indices: IntArray,
        is_affine: bool = True,
        geometry_map: GeometryMap | None = None,
    ) -> PhysicalBasis:
        """Push forward reference tabulation onto physical cells."""
        from fem.transforms.dof_transform import pushforward_d3, pushforward_scalar

        if self.uses_geometry_map_in_transform:
            M = self.transform_matrix(mesh, cell_indices, geometry_map=geometry_map)
        else:
            M = self.transform_matrix(mesh, cell_indices)
        val, grad, hess = pushforward_scalar(tab.values, tab.grads, tab.hess, geom, M=M, is_affine=is_affine)
        d3 = None
        if tab.d3 is not None:
            d3 = pushforward_d3(tab.d3, grad, hess, geom, M=M, is_affine=is_affine)
        return PhysicalBasis(values=val, grads=grad, hess=hess, d3=d3)


def _eval_monomial_basis_2d(
    pts: FloatArray, exps: Sequence[tuple[int, int]], C: FloatArray, max_deriv: int
) -> Tabulation:
    """Evaluate 2D polynomial basis with exact coeff matrix C (N_ref, N_mon)."""
    x = pts[:, 0]
    y = pts[:, 1]
    n_q = len(x)

    max_p = max(p for p, _ in exps)
    max_q = max(q for _, q in exps)
    xp = [np.ones(n_q, dtype=np.float64)]
    yp = [np.ones(n_q, dtype=np.float64)]
    for _ in range(max_p):
        xp.append(xp[-1] * x)
    for _ in range(max_q):
        yp.append(yp[-1] * y)

    V0 = np.stack([xp[p] * yp[q] for p, q in exps], axis=1)
    values = V0 @ C.T

    grads = None
    if max_deriv >= 1:
        V_x = np.stack([p * xp[p - 1] * yp[q] if p > 0 else np.zeros(n_q) for p, q in exps], axis=1)
        V_y = np.stack([q * xp[p] * yp[q - 1] if q > 0 else np.zeros(n_q) for p, q in exps], axis=1)
        grads = np.stack([V_x @ C.T, V_y @ C.T], axis=-1)

    hess = None
    if max_deriv >= 2:
        V_xx = np.stack([p * (p - 1) * xp[p - 2] * yp[q] if p > 1 else np.zeros(n_q) for p, q in exps], axis=1)
        V_xy = np.stack(
            [p * q * xp[p - 1] * yp[q - 1] if (p > 0 and q > 0) else np.zeros(n_q) for p, q in exps], axis=1
        )
        V_yy = np.stack([q * (q - 1) * xp[p] * yp[q - 2] if q > 1 else np.zeros(n_q) for p, q in exps], axis=1)
        Hxx = V_xx @ C.T
        Hxy = V_xy @ C.T
        Hyy = V_yy @ C.T
        hess = np.empty((n_q, C.shape[0], 2, 2), dtype=np.float64)
        hess[:, :, 0, 0] = Hxx
        hess[:, :, 0, 1] = Hxy
        hess[:, :, 1, 0] = Hxy
        hess[:, :, 1, 1] = Hyy

    d3 = None
    if max_deriv >= 3:
        z = np.zeros(n_q, dtype=np.float64)
        V_xxx = np.stack([p * (p - 1) * (p - 2) * xp[p - 3] * yp[q] if p > 2 else z for p, q in exps], axis=1)
        V_xxy = np.stack([p * (p - 1) * q * xp[p - 2] * yp[q - 1] if (p > 1 and q > 0) else z for p, q in exps], axis=1)
        V_xyy = np.stack([p * q * (q - 1) * xp[p - 1] * yp[q - 2] if (p > 0 and q > 1) else z for p, q in exps], axis=1)
        V_yyy = np.stack([q * (q - 1) * (q - 2) * xp[p] * yp[q - 3] if q > 2 else z for p, q in exps], axis=1)
        Dxxx = V_xxx @ C.T
        Dxxy = V_xxy @ C.T
        Dxyy = V_xyy @ C.T
        Dyyy = V_yyy @ C.T
        d3 = np.empty((n_q, C.shape[0], 2, 2, 2), dtype=np.float64)
        d3[:, :, 0, 0, 0] = Dxxx
        d3[:, :, 0, 0, 1] = d3[:, :, 0, 1, 0] = d3[:, :, 1, 0, 0] = Dxxy
        d3[:, :, 0, 1, 1] = d3[:, :, 1, 0, 1] = d3[:, :, 1, 1, 0] = Dxyy
        d3[:, :, 1, 1, 1] = Dyyy

    return Tabulation(values=values, grads=grads, hess=hess, d3=d3)


def _eval_monomial_basis_3d(
    pts: FloatArray, exps: Sequence[tuple[int, int, int]], C: FloatArray, max_deriv: int
) -> Tabulation:
    """Evaluate 3D polynomial basis with exact coeff matrix C (N_ref, N_mon)."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    n_q = len(x)
    max_p = max(p for p, _, _ in exps)
    max_q = max(q for _, q, _ in exps)
    max_r = max(r for _, _, r in exps)

    xp = [np.ones(n_q, dtype=np.float64)]
    yp = [np.ones(n_q, dtype=np.float64)]
    zp = [np.ones(n_q, dtype=np.float64)]
    for _ in range(max_p):
        xp.append(xp[-1] * x)
    for _ in range(max_q):
        yp.append(yp[-1] * y)
    for _ in range(max_r):
        zp.append(zp[-1] * z)

    V0 = np.stack([xp[p] * yp[q] * zp[r] for p, q, r in exps], axis=1)
    values = V0 @ C.T

    grads = None
    if max_deriv >= 1:
        V_x = np.stack([p * xp[p - 1] * yp[q] * zp[r] if p > 0 else np.zeros(n_q) for p, q, r in exps], axis=1)
        V_y = np.stack([q * xp[p] * yp[q - 1] * zp[r] if q > 0 else np.zeros(n_q) for p, q, r in exps], axis=1)
        V_z = np.stack([r * xp[p] * yp[q] * zp[r - 1] if r > 0 else np.zeros(n_q) for p, q, r in exps], axis=1)
        grads = np.stack([V_x @ C.T, V_y @ C.T, V_z @ C.T], axis=-1)

    hess = None
    if max_deriv >= 2:
        raise NotImplementedError("3D Hessians not implemented.")

    return Tabulation(values=values, grads=grads, hess=hess)


class SympyPolynomialElement(FiniteElement):
    """Base for elements defined via exact SymPy rational Vandermonde inversion."""

    def __init__(self) -> None:
        self._exps: Sequence[tuple[int, ...]] | None = None
        self._coeffs: FloatArray | None = None

    @abstractmethod
    def _build_monomial_coeffs(self) -> tuple[Sequence[tuple[int, ...]], FloatArray]:
        """Return (monomial_exponents, exact float64 coefficient matrix C)."""

    def _ensure_coeffs(self) -> tuple[Sequence[tuple[int, ...]], FloatArray]:
        if self._coeffs is None or self._exps is None:
            self._exps, self._coeffs = self._build_monomial_coeffs()
        return self._exps, self._coeffs

    def tabulate(self, ref_pts: ArrayLike, max_deriv: int = 1, subcell_ids: IntArray | None = None) -> Tabulation:
        pts = np.asarray(ref_pts, dtype=np.float64)
        exps, C = self._ensure_coeffs()
        if self.reference_cell.dim == 2:
            return _eval_monomial_basis_2d(pts, cast("Sequence[tuple[int, int]]", exps), C, max_deriv)
        if self.reference_cell.dim == 3:
            return _eval_monomial_basis_3d(pts, cast("Sequence[tuple[int, int, int]]", exps), C, max_deriv)
        raise ValueError(f"Unsupported dim {self.reference_cell.dim}")


def monomial_exponents_2d(degree: int) -> list[tuple[int, int]]:
    return [(i, d - i) for d in range(degree + 1) for i in range(d, -1, -1)]


def monomial_exponents_3d(degree: int) -> list[tuple[int, int, int]]:
    return [(i, j, d - i - j) for d in range(degree + 1) for i in range(d, -1, -1) for j in range(d - i, -1, -1)]


def solve_vandermonde_2d(
    exps: Sequence[tuple[int, int]], functional_evals: Callable[[Any, Any, Any], Sequence[Any]]
) -> FloatArray:
    """Build exact SymPy Vandermonde V[m, dof] and return float64 C = V^{-1}."""
    rx, ry = sp.symbols("x y")
    mons = [rx**p * ry**q for p, q in exps]
    n = len(mons)
    V = sp.zeros(n, n)
    for i, m in enumerate(mons):
        vals = functional_evals(m, rx, ry)
        for j, v in enumerate(vals):
            V[i, j] = v
    return np.array(V.inv().evalf(30).tolist(), dtype=np.float64)


def solve_vandermonde_3d(
    exps: Sequence[tuple[int, int, int]], functional_evals: Callable[[Any, Any, Any, Any], Sequence[Any]]
) -> FloatArray:
    rx, ry, rz = sp.symbols("x y z")
    mons = [rx**p * ry**q * rz**r for p, q, r in exps]
    n = len(mons)
    V = sp.zeros(n, n)
    for i, m in enumerate(mons):
        vals = functional_evals(m, rx, ry, rz)
        for j, v in enumerate(vals):
            V[i, j] = v
    return np.array(V.inv().evalf(30).tolist(), dtype=np.float64)


def validate_curved_geometry_map(
    element: FiniteElement,
    geometry_map: GeometryMap | None,
    mesh: Mesh | None = None,
    cell_indices: IntArray | None = None,
) -> None:
    """Validate curved geometry-map type, mesh compatibility, and boundary polynomial degree for `element`.

    Rules enforced:
    - Straight/affine maps (`None`, `AffineMap`, `FVSDiagonalMap`, bilinear `Q1` with `degree == 1`) are
      accepted by all matching cell-type elements (including curved elements on straight reference meshes).
    - `IsoparametricMap` and `CubicHermiteBoundaryMap` validate mesh cell type / `geo_cells` consistency.
    - `BernadouCurvedMap` must match the exact `mesh` instance and element `reference_cell`.
    - Elements with `supported_curved_degrees == ()` (straight-only Hermite / C1 / C2 elements) reject any
      curved map (`BernadouCurvedMap`, `CubicHermiteBoundaryMap`, or curved `IsoparametricMap` with degree > 1),
      except when `cell_indices` is explicitly restricted to strictly straight interior cells of a mixed
      `BernadouCurvedMap` mesh.
    - Curved elements (`supported_curved_degrees` non-empty) require `BernadouCurvedMap` with
      `degree in supported_curved_degrees` on any curved geometry (degree > 1).
    """
    if geometry_map is None or getattr(geometry_map, "is_affine", False):
        return

    from fem.reference.quadrature import geometry_map_degree
    from fem.transforms.geometry import BernadouCurvedMap

    if mesh is not None and hasattr(geometry_map, "validate_mesh"):
        geometry_map.validate_mesh(mesh)

    is_bernadou = isinstance(geometry_map, BernadouCurvedMap)
    g_deg = geometry_map_degree(geometry_map)

    if isinstance(geometry_map, BernadouCurvedMap):
        if mesh is not None and geometry_map.mesh is not mesh:
            raise ValueError(
                "BernadouCurvedMap was constructed for a different Mesh instance than the one passed to FunctionSpace."
            )
        if geometry_map.mesh.cell_type != element.reference_cell.name:
            raise ValueError(
                f"BernadouCurvedMap cell type mismatch: map is defined on '{geometry_map.mesh.cell_type}' mesh, "
                f"but element '{element.name}' is defined on '{element.reference_cell.name}'."
            )

    supported = getattr(element, "supported_curved_degrees", None)
    if supported is None:
        return

    if len(supported) == 0:
        if isinstance(geometry_map, BernadouCurvedMap) and cell_indices is not None:
            c_idx = np.asarray(cell_indices, dtype=np.int64)
            if len(c_idx) == 0 or not bool(np.any(geometry_map.curved_cell_mask[c_idx])):
                return
        if is_bernadou or g_deg > 1:
            from fem.elements.registry import ELEMENTS

            companions = [
                cname
                for cname, cls in ELEMENTS.items()
                if cls.straight_companion is type(element)
                and (not is_bernadou or geometry_map.degree in (getattr(cls, "supported_curved_degrees", None) or ()))
            ]
            if not companions:
                companions = [cname for cname, cls in ELEMENTS.items() if cls.straight_companion is type(element)]
            if is_bernadou:
                hint = (
                    f" Use {', '.join(repr(c) for c in companions)} instead."
                    if companions
                    else " This element only supports straight-edged meshes."
                )
                raise ValueError(
                    f"Element '{element.name}' does not support curved BernadouCurvedMap(degree={geometry_map.degree})."
                    f"{hint}"
                )
            hint = (
                f" Use {', '.join(repr(c) for c in companions)} with BernadouCurvedMap instead."
                if companions
                else " This element only supports straight-edged meshes."
            )
            raise ValueError(
                f"Element '{element.name}' does not support curved {type(geometry_map).__name__} "
                f"(degree={g_deg}).{hint}"
            )
        return

    if is_bernadou:
        if geometry_map.degree not in supported:
            from fem.elements.registry import ELEMENTS

            alt = [
                cname
                for cname, cls in ELEMENTS.items()
                if element.straight_companion is not None
                and cls.straight_companion is element.straight_companion
                and geometry_map.degree in (getattr(cls, "supported_curved_degrees", None) or ())
            ]
            if alt:
                hint = f" Use {', '.join(repr(c) for c in alt)} for degree={geometry_map.degree}."
            elif len(supported) == 1:
                hint = f" Use BernadouCurvedMap(degree={supported[0]}) instead."
            else:
                hint = f" Use BernadouCurvedMap with degree in {supported}."
            req_str = f"degree={supported[0]}" if len(supported) == 1 else f"degree in {supported}"
            raise ValueError(
                f"Curved boundary degree mismatch: element '{element.name}' requires BernadouCurvedMap "
                f"{req_str}, got degree={geometry_map.degree}.{hint}"
            )
        return

    if g_deg > 1:
        req_str = f"degree={supported[0]}" if len(supported) == 1 else f"degree in {supported}"
        raise ValueError(
            f"Curved element '{element.name}' requires BernadouCurvedMap({req_str}) on curved geometries, "
            f"got {type(geometry_map).__name__} (degree={g_deg})."
        )
