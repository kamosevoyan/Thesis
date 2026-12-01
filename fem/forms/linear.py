"""Linear right-hand-side forms (volume source and Neumann boundary flux)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Sequence, Union

import numpy as np

from fem.elements.base import PhysicalBasis
from fem.forms.boundary import iter_boundary_facets

ScalarOrFn = Union[float, int, Callable[..., np.ndarray]]


def eval_scalar_field(fn_or_val: ScalarOrFn, phys_pts: np.ndarray) -> np.ndarray:
    """Evaluate a constant or callable f(x, y[, z]) at physical points (..., dim)."""
    if callable(fn_or_val):
        coords = [phys_pts[..., d] for d in range(phys_pts.shape[-1])]
        out = np.asarray(fn_or_val(*coords), dtype=np.float64)
        return np.broadcast_to(out, phys_pts.shape[:-1]).copy()
    return np.full(phys_pts.shape[:-1], float(fn_or_val), dtype=np.float64)


class LinearForm(ABC):
    """Abstract linear functional assembled into global RHS vector."""

    @abstractmethod
    def assemble(self, space, b: np.ndarray, quad_order: int | None = None) -> None:
        """Add contributions into global vector `b` in-place."""


class SourceLinearForm(LinearForm):
    """Volume forcing linear form: int_Omega f(x) v(x) dx."""

    def __init__(self, f: ScalarOrFn) -> None:
        self.f = f

    def element_vectors(self, basis: PhysicalBasis, phys_pts: np.ndarray, weights_detJ: np.ndarray) -> np.ndarray:
        f_vals = eval_scalar_field(self.f, phys_pts)
        return np.einsum("cq,cqi,cq->ci", f_vals, basis.values, weights_detJ)

    def assemble(self, space, b: np.ndarray, quad_order: int | None = None) -> None:
        from fem.reference.quadrature import get_quadrature
        from fem.transforms.geometry import AffineMap

        mesh = space.mesh
        aff_map = AffineMap()
        for grp in space.cell_groups():
            el = grp.element
            q_order = quad_order if quad_order is not None else max(grp.default_quad_order, el.degree + 3)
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


class NeumannLinearForm(LinearForm):
    """Neumann boundary flux linear form: int_{Gamma_N} g(x) v(x) ds."""

    def __init__(self, g: ScalarOrFn, tag: str = "neumann") -> None:
        self.g = g
        self.tag = tag

    def assemble(self, space, b: np.ndarray, quad_order: int | None = None) -> None:
        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=quad_order):
            g_vals = eval_scalar_field(self.g, batch.geom.phys_pts)
            local_vecs = np.einsum("cq,cqi,cq->ci", g_vals, batch.basis.values, batch.weights_dS)
            np.add.at(b, batch.cell_dofs.ravel(), local_vecs.ravel())


class BendingMomentLinearForm(LinearForm):
    """Kirchhoff-Love natural bending moment linear form: int_{Gamma_M} m_n(x) (du/dn) ds."""

    def __init__(self, m_n: ScalarOrFn, tag: str = "boundary") -> None:
        self.m_n = m_n
        self.tag = tag

    def assemble(self, space, b: np.ndarray, quad_order: int | None = None) -> None:
        if space.element.max_supported_deriv < 1:
            raise ValueError(f"Element '{space.element.name}' must support first derivatives.")
        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=1, quad_order=quad_order):
            dnb = np.einsum("cqia,cqa->cqi", batch.basis.grads, batch.normals)
            m_vals = eval_scalar_field(self.m_n, batch.geom.phys_pts)
            local_vecs = np.einsum("cq,cqi,cq->ci", m_vals, dnb, batch.weights_dS)
            np.add.at(b, batch.cell_dofs.ravel(), local_vecs.ravel())


class PointSourceLinearForm(LinearForm):
    """Dirac delta point-source linear functional: sum_k w_k v(x_k)."""

    def __init__(
        self,
        points: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
        weights: float | int | Sequence[float] | np.ndarray = 1.0,
        tol: float = 1e-9,
    ) -> None:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[None, :]
        if pts.ndim != 2 or pts.shape[0] == 0:
            raise ValueError(f"Expected non-empty point array of shape (dim,) or (N, dim), got {pts.shape}.")
        self.points = pts
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim == 0:
            self.weights = np.full(pts.shape[0], float(w_arr), dtype=np.float64)
        else:
            w_arr = w_arr.ravel()
            if len(w_arr) != pts.shape[0]:
                raise ValueError(f"weights length {len(w_arr)} does not match points count {pts.shape[0]}.")
            self.weights = w_arr
        self.tol = float(tol)

    def assemble(self, space, b: np.ndarray, quad_order: int | None = None) -> None:
        from fem.transforms.geometry import AffineMap

        if self.points.shape[1] != space.mesh.dim:
            raise ValueError(f"Expected {space.mesh.dim}D point coordinates, got {self.points.shape[1]}D.")
        mesh = space.mesh
        aff_map = AffineMap()
        for pt, w in zip(self.points, self.weights):
            matches = space.locate_point(pt, tol=self.tol)
            if not matches:
                raise ValueError(f"Point source at {pt.tolist()} lies outside the mesh.")
            scale = float(w) / len(matches)
            for cid, ref_pt in matches:
                grp, loc = space.cell_group_for(cid)
                el = grp.element
                c_arr = np.array([cid], dtype=np.int64)
                geom = (
                    aff_map.evaluate(mesh, ref_pt[None, :], c_arr)
                    if grp.is_affine
                    else space.geometry_map.evaluate(mesh, ref_pt[None, :], c_arr)
                )
                tab = el.tabulate(ref_pt[None, :], max_deriv=0)
                basis = el.pushforward(tab, geom, mesh, c_arr, is_affine=grp.is_affine, geometry_map=space.geometry_map)
                np.add.at(b, grp.cell_dofs[loc], scale * basis.values[0, 0])
