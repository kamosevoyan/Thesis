"""Linear right-hand-side forms (volume source, boundary flux, weak Dirichlet, and point/distributional loads)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from fem.forms.boundary import iter_boundary_facets
from fem.typing import ScalarOrFn as ScalarOrFn

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fem.elements.base import PhysicalBasis
    from fem.space.function_space import FunctionSpace
    from fem.typing import ArrayLike, CoeffOrTensor, FloatArray, IntArray, NitscheVariant


def eval_scalar_field(fn_or_val: ScalarOrFn, phys_pts: FloatArray) -> FloatArray:
    """Evaluate a constant or callable f(x, y[, z]) at physical points (..., dim)."""
    if callable(fn_or_val):
        coords = [phys_pts[..., d] for d in range(phys_pts.shape[-1])]
        out = np.asarray(fn_or_val(*coords), dtype=np.float64)
        return np.broadcast_to(out, phys_pts.shape[:-1]).copy()
    return np.full(phys_pts.shape[:-1], float(fn_or_val), dtype=np.float64)


def _normalize_points_weights(
    points: ArrayLike, weights: float | int | Sequence[float] | FloatArray = 1.0
) -> tuple[FloatArray, FloatArray]:
    """Normalize point array `(N, dim)` and matching scalar/vector weights `(N,)`."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise ValueError(f"Expected non-empty point array of shape (dim,) or (N, dim), got {pts.shape}.")
    w_arr = np.asarray(weights, dtype=np.float64)
    if w_arr.ndim == 0:
        w_out = np.full(pts.shape[0], float(w_arr), dtype=np.float64)
    else:
        w_out = w_arr.ravel()
        if len(w_out) != pts.shape[0]:
            raise ValueError(f"weights length {len(w_out)} does not match points count {pts.shape[0]}.")
    return pts, w_out


def assemble_boundary_delta(
    space: FunctionSpace,
    target_vec: FloatArray,
    tag: str,
    points: FloatArray,
    weights: FloatArray,
    *,
    tol: float = 1e-9,
    deriv_order: int | None = None,
    multi_index: Sequence[int] | None = None,
    direction: Sequence[float] | str | None = None,
    normalize_direction: bool = False,
    mode: str = "neumann",
    sym_sign: float = -1.0,
    penalty: float = 20.0,
    penalty_scale_p2: bool = True,
    facet_dof_map: dict[int, IntArray] | None = None,
    multiplier_order: int | None = None,
) -> None:
    """Assemble distributional Dirac-delta / n-th derivative boundary load into `target_vec`."""
    from fem.transforms.jets import eval_boundary_delta_match, locate_boundary_point, resolve_derivative_spec

    dim = space.mesh.dim
    if points.shape[1] != dim:
        raise ValueError(f"Expected {dim}D point coordinates, got {points.shape[1]}D.")

    kind, order, mi, d_vec = resolve_derivative_spec(
        dim,
        deriv_order=deriv_order,
        multi_index=multi_index,
        direction=direction,
        normalize_direction=normalize_direction,
        allow_intrinsic_boundary=True,
    )

    for pt, w in zip(points, weights):
        matches = locate_boundary_point(space, pt, tag=tag, tol=tol)
        if not matches:
            raise ValueError(f"Boundary point {pt.tolist()} does not lie on boundary tag '{tag}'.")
        scale = float(w) / len(matches)
        for facet_id, cid, lf, ref_facet, ref_cell in matches:
            vals, dofs = eval_boundary_delta_match(
                space,
                facet_id=facet_id,
                cid=cid,
                lf=lf,
                ref_facet=ref_facet,
                ref_cell=ref_cell,
                kind=kind,
                order=order,
                multi_index=mi,
                d_vec=d_vec,
                mode=mode,
                sym_sign=sym_sign,
                penalty=penalty,
                penalty_scale_p2=penalty_scale_p2,
                multiplier_order=multiplier_order,
            )
            if mode == "multiplier":
                assert facet_dof_map is not None
                target_dofs = facet_dof_map[facet_id]
                np.add.at(target_vec, target_dofs, scale * vals)
            else:
                np.add.at(target_vec, dofs, scale * vals)


def _unpack_boundary_delta_source(
    field: ScalarOrFn | PointSourceLinearForm | None,
    points: ArrayLike | None,
    weights: float | int | Sequence[float] | FloatArray,
    tol: float,
    deriv_order: int | None,
    multi_index: Sequence[int] | None,
    direction: Sequence[float] | str | None,
    normalize_direction: bool,
) -> tuple[
    ScalarOrFn | None,
    FloatArray | None,
    FloatArray | None,
    float,
    int | None,
    Sequence[int] | None,
    Sequence[float] | str | None,
    bool,
]:
    """Extract smooth field and/or normalized point-delta specification for boundary forms."""
    if isinstance(field, PointSourceLinearForm):
        if points is not None:
            raise ValueError("Cannot pass both a PointSourceLinearForm and `points`.")
        return (
            None,
            field.points,
            field.weights,
            field.tol,
            field.deriv_order if deriv_order is None else deriv_order,
            field.multi_index if multi_index is None else multi_index,
            field.direction if direction is None else direction,
            field.normalize_direction or normalize_direction,
        )

    if points is None:
        if deriv_order is not None or multi_index is not None or direction is not None:
            raise ValueError("`deriv_order`/`multi_index`/`direction` require `points` to be specified.")
        if field is None:
            raise ValueError("Provide either a smooth boundary field `g` or `points`.")
        return field, None, None, float(tol), None, None, None, False

    pts, w_arr = _normalize_points_weights(points, weights)
    return (field, pts, w_arr, float(tol), deriv_order, multi_index, direction, normalize_direction)


class LinearForm(ABC):
    """Abstract linear functional assembled into global RHS vector."""

    @abstractmethod
    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        """Add contributions into global vector `b` in-place."""


class SourceLinearForm(LinearForm):
    """Volume and/or point-delta (arbitrary n-th derivative) forcing linear form.

    Supports smooth volume forcing ``int_Omega f(x) v(x) dx``, distributional point
    sources ``sum_k w_k <(-1)^n L delta(. - x_k), v>``, or both combined.
    """

    def __init__(
        self,
        f: ScalarOrFn | PointSourceLinearForm | None = None,
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | None = None,
        normalize_direction: bool = False,
    ) -> None:
        if isinstance(f, PointSourceLinearForm):
            if points is not None:
                raise ValueError("Cannot pass both a PointSourceLinearForm and `points`.")
            self.f: ScalarOrFn | None = None
            self._point_form: PointSourceLinearForm | None = f
        else:
            self.f = f
            if points is not None:
                self._point_form = PointSourceLinearForm(
                    points,
                    weights=weights,
                    tol=tol,
                    deriv_order=deriv_order,
                    multi_index=multi_index,
                    direction=direction,
                    normalize_direction=normalize_direction,
                )
            else:
                if deriv_order is not None or multi_index is not None or direction is not None:
                    raise ValueError("`deriv_order`/`multi_index`/`direction` require `points` in SourceLinearForm.")
                if f is None:
                    raise ValueError("Provide a volume source `f`, `points`, or a `PointSourceLinearForm`.")
                self._point_form = None

    @property
    def has_volume(self) -> bool:
        """Whether this form contains an area/volume integral term."""
        return self.f is not None

    @property
    def has_point_source(self) -> bool:
        """Whether this form contains interior Dirac delta / n-th derivative point terms."""
        return self._point_form is not None

    def element_vectors(self, basis: PhysicalBasis, phys_pts: FloatArray, weights_detJ: FloatArray) -> FloatArray:
        if self.f is None:
            return np.zeros((phys_pts.shape[0], basis.values.shape[-1]), dtype=np.float64)
        f_vals = eval_scalar_field(self.f, phys_pts)
        return np.einsum("cq,cqi,cq->ci", f_vals, basis.values, weights_detJ)

    def assemble_point_sources(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        """Assemble only the distributional point-delta contributions into `b`."""
        if self._point_form is not None:
            self._point_form.assemble(space, b, quad_order=quad_order)

    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        from fem.reference.quadrature import get_quadrature
        from fem.transforms.geometry import AffineMap

        if self.f is not None:
            mesh = space.mesh
            aff_map = AffineMap()
            for grp in space.cell_groups():
                el = grp.element
                q_order = quad_order if quad_order is not None else max(grp.default_quad_order + 2, el.degree + 4)
                qrule = get_quadrature(el.reference_cell.name, q_order, macro=el.is_macro, macro_mode=el.macro_mode)
                geom = (
                    aff_map.evaluate(mesh, qrule.points, grp.cell_ids)
                    if grp.is_affine
                    else space.geometry_map.evaluate(mesh, qrule.points, grp.cell_ids, compute_hess=False)
                )
                tab = el.tabulate(qrule.points, max_deriv=0, subcell_ids=qrule.subcell_ids)
                basis = el.pushforward(
                    tab, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map
                )
                w_det = geom.abs_det_J * qrule.weights[None, :]
                vecs = self.element_vectors(basis, geom.phys_pts, w_det)
                np.add.at(b, grp.cell_dofs.ravel(), vecs.ravel())

        if self._point_form is not None:
            self._point_form.assemble(space, b, quad_order=quad_order)


class NeumannLinearForm(LinearForm):
    """Neumann boundary flux linear form: int_{Gamma_N} g(x) v(x) ds, with optional delta / n-th derivative loads."""

    def __init__(
        self,
        g: ScalarOrFn | PointSourceLinearForm | None = None,
        tag: str = "neumann",
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        (
            self.g,
            self.points,
            self.weights,
            self.tol,
            self.deriv_order,
            self.multi_index,
            self.direction,
            self.normalize_direction,
        ) = _unpack_boundary_delta_source(
            g, points, weights, tol, deriv_order, multi_index, direction, normalize_direction
        )
        self.tag = tag
        self._rhs_cache: dict[tuple[int, int | None], list[tuple[FloatArray, FloatArray, IntArray]]] = {}

    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        if self.g is not None and (callable(self.g) or float(self.g) != 0.0):
            cache_key = (id(space), quad_order)
            cached = self._rhs_cache.get(cache_key)
            if cached is None:
                cached = [
                    (batch.geom.phys_pts, batch.basis.values * batch.weights_dS[..., None], batch.cell_dofs)
                    for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=quad_order)
                ]
                self._rhs_cache[cache_key] = cached
            for phys_pts, vw, cell_dofs in cached:
                g_vals = eval_scalar_field(self.g, phys_pts)
                local_vecs = np.einsum("cq,cqi->ci", g_vals, vw)
                np.add.at(b, cell_dofs.ravel(), local_vecs.ravel())

        if self.points is not None and self.weights is not None:
            assemble_boundary_delta(
                space,
                b,
                tag=self.tag,
                points=self.points,
                weights=self.weights,
                tol=self.tol,
                deriv_order=self.deriv_order,
                multi_index=self.multi_index,
                direction=self.direction,
                normalize_direction=self.normalize_direction,
                mode="neumann",
            )


class DirichletLinearForm(LinearForm):
    """Weak Dirichlet boundary RHS linear form (Nitsche or Penalty), including delta / n-th derivative data."""

    def __init__(
        self,
        g: ScalarOrFn | PointSourceLinearForm | None = None,
        tag: str = "boundary",
        *,
        variant: NitscheVariant | str = "nitsche",
        penalty: float | None = None,
        penalty_scale_p2: bool | None = None,
        kappa: CoeffOrTensor = 1.0,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        key = variant.lower()
        if key in ("nitsche", "nitsche_symmetric"):
            self.mode = "nitsche"
            self.sym_sign = -1.0
            self.penalty = 20.0 if penalty is None else float(penalty)
            self.penalty_scale_p2 = True if penalty_scale_p2 is None else bool(penalty_scale_p2)
        elif key == "nitsche_unsymmetric":
            self.mode = "nitsche"
            self.sym_sign = 1.0
            self.penalty = 20.0 if penalty is None else float(penalty)
            self.penalty_scale_p2 = True if penalty_scale_p2 is None else bool(penalty_scale_p2)
        elif key == "penalty":
            self.mode = "penalty"
            self.sym_sign = 0.0
            self.penalty = 1e6 if penalty is None else float(penalty)
            self.penalty_scale_p2 = False if penalty_scale_p2 is None else bool(penalty_scale_p2)
        else:
            raise ValueError(
                f"Unknown DirichletLinearForm variant '{variant}'. Use 'nitsche', 'nitsche_unsymmetric', or 'penalty'."
            )

        self.variant = key
        self.tag = tag
        self.kappa = kappa
        (
            self.g,
            self.points,
            self.weights,
            self.tol,
            self.deriv_order,
            self.multi_index,
            self.direction,
            self.normalize_direction,
        ) = _unpack_boundary_delta_source(
            g, points, weights, tol, deriv_order, multi_index, direction, normalize_direction
        )

    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        if self.g is not None:
            if self.mode == "nitsche":
                from fem.forms.bilinear import eval_normal_flux_and_kappa

                if space.element.max_supported_deriv < 1:
                    raise ValueError(f"Element '{space.element.name}' must support first derivatives for Nitsche.")
                for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=1, quad_order=quad_order):
                    assert batch.basis.grads is not None
                    q_n, k_n = eval_normal_flux_and_kappa(
                        self.kappa, batch.basis.grads, batch.normals, batch.geom.phys_pts
                    )
                    p_eff = max(space.element.degree, 1)
                    pm = (self.penalty * ((p_eff**2) if self.penalty_scale_p2 else 1.0) / batch.h_facet)[:, None] * k_n
                    g_vals = eval_scalar_field(self.g, batch.geom.phys_pts)
                    weights_v = self.sym_sign * q_n + pm[..., None] * batch.basis.values
                    local_vecs = np.einsum("cq,cqi,cq->ci", g_vals, weights_v, batch.weights_dS)
                    np.add.at(b, batch.cell_dofs.ravel(), local_vecs.ravel())
            else:
                for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=quad_order):
                    p_eff = max(space.element.degree, 1)
                    pm = self.penalty * ((p_eff**2) if self.penalty_scale_p2 else 1.0) / batch.h_facet
                    g_vals = eval_scalar_field(self.g, batch.geom.phys_pts)
                    local_vecs = pm[:, None] * np.einsum("cq,cqi,cq->ci", g_vals, batch.basis.values, batch.weights_dS)
                    np.add.at(b, batch.cell_dofs.ravel(), local_vecs.ravel())

        if self.points is not None and self.weights is not None:
            w_eff = (
                self.weights * float(self.kappa)
                if (
                    self.mode == "nitsche"
                    and isinstance(self.kappa, (float, int, np.floating, np.integer))
                    and float(self.kappa) != 1.0
                )
                else self.weights
            )
            assemble_boundary_delta(
                space,
                b,
                tag=self.tag,
                points=self.points,
                weights=w_eff,
                tol=self.tol,
                deriv_order=self.deriv_order,
                multi_index=self.multi_index,
                direction=self.direction,
                normalize_direction=self.normalize_direction,
                mode=self.mode,
                sym_sign=self.sym_sign,
                penalty=self.penalty,
                penalty_scale_p2=self.penalty_scale_p2,
            )


class BendingMomentLinearForm(LinearForm):
    """Kirchhoff-Love natural bending moment linear form: int_{Gamma_M} m_n(x) (du/dn) ds."""

    def __init__(self, m_n: ScalarOrFn, tag: str = "boundary") -> None:
        self.m_n = m_n
        self.tag = tag

    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        if space.element.max_supported_deriv < 1:
            raise ValueError(f"Element '{space.element.name}' must support first derivatives.")
        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=1, quad_order=quad_order):
            assert batch.basis.grads is not None
            dnb = np.einsum("cqia,cqa->cqi", batch.basis.grads, batch.normals)
            m_vals = eval_scalar_field(self.m_n, batch.geom.phys_pts)
            local_vecs = np.einsum("cq,cqi,cq->ci", m_vals, dnb, batch.weights_dS)
            np.add.at(b, batch.cell_dofs.ravel(), local_vecs.ravel())


class PointSourceLinearForm(LinearForm):
    """Dirac delta and n-th derivative point-source linear functional:
    sum_k w_k <(-1)^n L delta(. - x_k), v> = (-1)^n sum_k w_k (L v)(x_k).
    """

    def __init__(
        self,
        points: ArrayLike,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | None = None,
        normalize_direction: bool = False,
    ) -> None:
        self.points, self.weights = _normalize_points_weights(points, weights)
        self.tol = float(tol)
        self.deriv_order = deriv_order
        self.multi_index = tuple(int(v) for v in multi_index) if multi_index is not None else None
        self.direction = direction
        self.normalize_direction = bool(normalize_direction)

    def assemble(self, space: FunctionSpace, b: FloatArray, quad_order: int | None = None) -> None:
        from fem.transforms.jets import eval_interior_delta_basis, resolve_derivative_spec

        dim = space.mesh.dim
        if self.points.shape[1] != dim:
            raise ValueError(f"Expected {dim}D point coordinates, got {self.points.shape[1]}D.")

        kind, order, mi, d_vec = resolve_derivative_spec(
            dim,
            deriv_order=self.deriv_order,
            multi_index=self.multi_index,
            direction=self.direction,
            normalize_direction=self.normalize_direction,
            allow_intrinsic_boundary=False,
        )

        for pt, w in zip(self.points, self.weights):
            matches = space.locate_point(pt, tol=self.tol)
            if not matches:
                raise ValueError(f"Point source at {pt.tolist()} lies outside the mesh.")
            scale = float(w) / len(matches)
            for cid, ref_pt in matches:
                vals, dofs = eval_interior_delta_basis(
                    space, cid, ref_pt, kind=kind, order=order, multi_index=mi, d_vec=d_vec
                )
                np.add.at(b, dofs, scale * vals)


__all__ = [
    "ScalarOrFn",
    "eval_scalar_field",
    "assemble_boundary_delta",
    "LinearForm",
    "SourceLinearForm",
    "NeumannLinearForm",
    "DirichletLinearForm",
    "BendingMomentLinearForm",
    "PointSourceLinearForm",
]
