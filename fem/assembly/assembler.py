"""Vectorized COO/CSC assembly in float64."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix

from fem.forms.bilinear import BilinearForm
from fem.forms.dg import DGPoissonRDGP0Form, DGPoissonSIPGForm
from fem.forms.linear import LinearForm, SourceLinearForm
from fem.reference.quadrature import get_quadrature
from fem.transforms.geometry import AffineMap


def assemble_matrix(space, bilinear_form: BilinearForm, quad_order: int | None = None) -> csc_matrix:
    """Assemble global sparse bilinear matrix in float64 CSC format."""

    if isinstance(bilinear_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form)):
        A, _ = bilinear_form.assemble(space, quad_order=quad_order)
        return A

    mesh = space.mesh
    aff_map = AffineMap()
    need_hess = bilinear_form.required_deriv >= 2
    need_d3 = bilinear_form.required_deriv >= 3
    rows_list, cols_list, vals_list = [], [], []

    for grp in space.cell_groups():
        el = grp.element
        q_order = quad_order if quad_order is not None else grp.default_quad_order
        qrule = get_quadrature(el.reference_cell.name, q_order, macro=el.is_macro, macro_mode=el.macro_mode)
        geom = (
            aff_map.evaluate(mesh, qrule.points, grp.cell_ids)
            if grp.is_affine
            else space.geometry_map.evaluate(
                mesh, qrule.points, grp.cell_ids, compute_hess=need_hess, compute_d3=need_d3
            )
        )
        tab = el.tabulate(qrule.points, max_deriv=bilinear_form.required_deriv, subcell_ids=qrule.subcell_ids)
        basis = el.pushforward(tab, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map)
        w_det = geom.abs_det_J * qrule.weights[None, :]
        K_elem = bilinear_form.element_matrices(basis, w_det)

        cdofs = grp.cell_dofs
        n_loc = el.n_dofs
        rows_list.append(np.repeat(cdofs, n_loc, axis=1).ravel())
        cols_list.append(np.tile(cdofs, (1, n_loc)).ravel())
        vals_list.append(K_elem.ravel())

    return csc_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(space.n_dofs, space.n_dofs),
        dtype=np.float64,
    )


def assemble_vector(space, linear_form: LinearForm, quad_order: int | None = None) -> np.ndarray:
    """Assemble global RHS load vector in float64."""
    b = np.zeros(space.n_dofs, dtype=np.float64)
    linear_form.assemble(space, b, quad_order=quad_order)
    return b


def assemble_system(
    space,
    bilinear_form: BilinearForm | DGPoissonSIPGForm,
    linear_form: LinearForm | list[LinearForm] | tuple[LinearForm, ...] | None = None,
    quad_order: int | None = None,
) -> tuple[csc_matrix, np.ndarray]:
    """Assemble global `(A, b)` linear system in float64."""
    if isinstance(bilinear_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form)):
        A, b = bilinear_form.assemble(space, quad_order=quad_order)
        if linear_form is not None:
            forms = list(linear_form) if isinstance(linear_form, (list, tuple)) else [linear_form]
            q_used = quad_order if quad_order is not None else max(2 * space.element.degree + 1, 4)
            for lf in forms:
                if isinstance(lf, SourceLinearForm):
                    if lf.has_volume:
                        mesh = space.mesh
                        el = space.element
                        q_vol = get_quadrature(
                            el.reference_cell.name, q_used, macro=el.is_macro, macro_mode=el.macro_mode
                        )
                        cell_idx = np.arange(mesh.n_cells, dtype=np.int64)
                        geom = space.geometry_map.evaluate(mesh, q_vol.points, cell_idx)
                        tab = el.tabulate(q_vol.points, max_deriv=0, subcell_ids=q_vol.subcell_ids)
                        basis = el.pushforward(
                            tab,
                            geom,
                            mesh,
                            cell_idx,
                            is_affine=space.geometry_map.is_affine,
                            geometry_map=space.geometry_map,
                        )
                        w_det = geom.abs_det_J * q_vol.weights[None, :]
                        b_elem = lf.element_vectors(basis, geom.phys_pts, w_det)
                        np.add.at(b, space.cell_dofs.ravel(), b_elem.ravel())
                    if lf.has_point_source:
                        lf.assemble_point_sources(space, b, quad_order=q_used)
                else:
                    lf.assemble(space, b, quad_order=q_used)
        return A, b

    mesh = space.mesh
    aff_map = AffineMap()
    need_hess = bilinear_form.required_deriv >= 2
    need_d3 = bilinear_form.required_deriv >= 3
    rows_list, cols_list, vals_list = [], [], []

    forms = (
        (list(linear_form) if isinstance(linear_form, (list, tuple)) else [linear_form])
        if linear_form is not None
        else []
    )
    source_forms = [lf for lf in forms if isinstance(lf, SourceLinearForm) and lf.has_volume]
    other_forms = [lf for lf in forms if not isinstance(lf, SourceLinearForm)]

    b = np.zeros(space.n_dofs, dtype=np.float64)
    max_q_used = 0
    for grp in space.cell_groups():
        el = grp.element
        q_order = quad_order if quad_order is not None else max(grp.default_quad_order, el.degree + 3)
        max_q_used = max(max_q_used, q_order)
        qrule = get_quadrature(el.reference_cell.name, q_order, macro=el.is_macro, macro_mode=el.macro_mode)
        geom = (
            aff_map.evaluate(mesh, qrule.points, grp.cell_ids)
            if grp.is_affine
            else space.geometry_map.evaluate(
                mesh, qrule.points, grp.cell_ids, compute_hess=need_hess, compute_d3=need_d3
            )
        )
        tab = el.tabulate(qrule.points, max_deriv=bilinear_form.required_deriv, subcell_ids=qrule.subcell_ids)
        basis = el.pushforward(tab, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map)
        w_det = geom.abs_det_J * qrule.weights[None, :]
        K_elem = bilinear_form.element_matrices(basis, w_det)

        cdofs = grp.cell_dofs
        n_loc = el.n_dofs
        rows_list.append(np.repeat(cdofs, n_loc, axis=1).ravel())
        cols_list.append(np.tile(cdofs, (1, n_loc)).ravel())
        vals_list.append(K_elem.ravel())

        for lf in source_forms:
            b_elem = lf.element_vectors(basis, geom.phys_pts, w_det)
            np.add.at(b, cdofs.ravel(), b_elem.ravel())

    A = csc_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(space.n_dofs, space.n_dofs),
        dtype=np.float64,
    )
    q_other = quad_order if quad_order is not None else max_q_used
    for lf in forms:
        if isinstance(lf, SourceLinearForm):
            if lf.has_point_source:
                lf.assemble_point_sources(space, b, quad_order=q_other)
        else:
            lf.assemble(space, b, quad_order=q_other)
    return A, b
