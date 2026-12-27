"""Vectorized COO/CSC assembly in float64."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csc_matrix

from fem.forms.bilinear import AdvectionDiffusionForm, BiharmonicForm, BilinearForm, PoissonForm
from fem.forms.curve_source import CurveSourceLinearForm
from fem.forms.dg import DGInterfaceJumpLinearForm, DGPoissonRDGP0Form, DGPoissonSIPGForm
from fem.forms.linear import LinearForm, SourceLinearForm
from fem.forms.ultra_weak import UltraWeakBiharmonicForm, UltraWeakPoissonForm
from fem.reference.quadrature import get_quadrature, minimum_quad_order, recommended_quad_order, validate_quad_order
from fem.transforms.geometry import AffineMap

if TYPE_CHECKING:
    from typing import TypeAlias

    from fem.bc.conditions import BoundaryCondition
    from fem.elements.base import FiniteElement
    from fem.space.function_space import FunctionSpace
    from fem.transforms.geometry import GeometryMap
    from fem.typing import FloatArray, SpaceSpec

    AssemblyBilinearForm: TypeAlias = (
        BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm | UltraWeakBiharmonicForm
    )
    UltraWeakForm: TypeAlias = UltraWeakPoissonForm | UltraWeakBiharmonicForm
    AssemblyBCSpec: TypeAlias = BoundaryCondition | Sequence[BoundaryCondition] | None


def _unpack_ultra_weak_spaces(
    space: SpaceSpec, bilinear_form: UltraWeakForm
) -> tuple[FunctionSpace, FunctionSpace, FunctionSpace | None]:
    """Unpack `(trial_space, test_space)` or `(u_trial_space, w_trial_space, test_space)` for ultra-weak forms."""
    if isinstance(bilinear_form, UltraWeakPoissonForm):
        if not isinstance(space, (tuple, list)) or len(space) != 2:
            raise ValueError("UltraWeakPoissonForm requires passing a 2-tuple `(trial_space, test_space)` as `space`.")
        return space[0], space[1], None
    if isinstance(bilinear_form, UltraWeakBiharmonicForm):
        if not isinstance(space, (tuple, list)) or len(space) not in (2, 3):
            raise ValueError(
                "UltraWeakBiharmonicForm requires passing `(trial_space, test_space)` or "
                "`(u_trial_space, w_trial_space, test_space)` as `space`."
            )
        if len(space) == 2:
            return space[0], space[1], None
        return space[0], space[2], space[1]
    raise TypeError(f"Expected an ultra-weak form, got {type(bilinear_form).__name__}.")


def validate_form_element_compatibility(space: SpaceSpec, bilinear_form: AssemblyBilinearForm) -> None:
    """Validate that `bilinear_form` is mathematically compatible with `space.element` and `space.mesh`."""
    if not isinstance(
        bilinear_form,
        (BilinearForm, DGPoissonSIPGForm, DGPoissonRDGP0Form, UltraWeakPoissonForm, UltraWeakBiharmonicForm),
    ):
        raise TypeError(
            "Expected a BilinearForm, DGPoissonSIPGForm, DGPoissonRDGP0Form, "
            f"UltraWeakPoissonForm, or UltraWeakBiharmonicForm, got {type(bilinear_form).__name__}."
        )
    if isinstance(
        bilinear_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form, UltraWeakPoissonForm, UltraWeakBiharmonicForm)
    ):
        return
    if isinstance(space, tuple):
        raise TypeError(f"{type(bilinear_form).__name__} expects a single FunctionSpace, got a tuple of spaces.")

    mesh = space.mesh
    for grp in space.cell_groups():
        el = grp.element
        if isinstance(bilinear_form, BiharmonicForm):
            if mesh.dim != 2:
                raise ValueError(f"BiharmonicForm requires a 2D mesh, got dim={mesh.dim}.")
            if not getattr(el, "is_h2_compatible", False) or el.max_supported_deriv < 2:
                raise ValueError(
                    f"BiharmonicForm requires an H2-compatible C1/C2 or nonconforming plate element "
                    f"(e.g. 'Argyris', 'Bell', 'HCT', 'Morley', 'Zienkiewicz', 'BSQ5', 'C2Q60', 'KVQ7', 'C2FVS'), "
                    f"got '{el.name}'."
                )
        elif isinstance(bilinear_form, (PoissonForm, AdvectionDiffusionForm)):
            if el.dof_layout.discontinuous:
                if el.degree == 0:
                    raise ValueError(
                        f"{type(bilinear_form).__name__} cannot be used with piecewise-constant discontinuous element "
                        f"'{el.name}' (piecewise gradients are identically zero); use 'DGPoissonRDGP0Form' instead."
                    )
                raise ValueError(
                    f"{type(bilinear_form).__name__} is a continuous H1 form and omits interior jump/penalty terms for "
                    f"discontinuous element '{el.name}'; use 'DGPoissonSIPGForm' instead."
                )
            if el.name == "Morley":
                raise ValueError(
                    f"{type(bilinear_form).__name__} cannot be used with element 'Morley' because Morley lacks "
                    "edge-mean H1 continuity and does not converge without interior edge-jump stabilization; "
                    "use 'DGPoissonSIPGForm' for 2nd-order problems on Morley "
                    "(or 'BiharmonicForm' for 4th-order plates)."
                )
        if bilinear_form.required_deriv > el.max_supported_deriv:
            raise ValueError(
                f"{type(bilinear_form).__name__} requires derivatives of order {bilinear_form.required_deriv}, "
                f"but element '{el.name}' only supports up to order {el.max_supported_deriv}."
            )


def _resolve_quad_order(
    el: FiniteElement,
    quad_order: int | None,
    *,
    default_order: int,
    required_deriv: int,
    geometry_map: GeometryMap,
    context: str,
) -> int:
    """Validate explicit `quad_order` (warning if under-integrated) or compute a safe default."""
    if quad_order is not None:
        q = validate_quad_order(quad_order, min_order=1, context=context)
        min_q = minimum_quad_order(el, required_deriv=required_deriv, geometry_map=geometry_map)
        if q < min_q:
            warnings.warn(
                f"{context}: quad_order={q} may under-integrate element '{el.name}' (recommended minimum >= {min_q}).",
                UserWarning,
                stacklevel=3,
            )
        return q
    return recommended_quad_order(
        el, required_deriv=required_deriv, geometry_map=geometry_map, base_order=default_order
    )


def assemble_matrix(
    space: SpaceSpec, bilinear_form: AssemblyBilinearForm, quad_order: int | None = None, *, bc: AssemblyBCSpec = None
) -> csc_matrix:
    """Assemble global sparse bilinear matrix in float64 CSC format."""
    validate_form_element_compatibility(space, bilinear_form)
    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="assemble_matrix")

    if isinstance(bilinear_form, UltraWeakPoissonForm):
        u_space, v_space, _ = _unpack_ultra_weak_spaces(space, bilinear_form)
        K, _, _ = bilinear_form.assemble(u_space, v_space, bc=bc, quad_order=quad_order)
        return K
    if isinstance(bilinear_form, UltraWeakBiharmonicForm):
        u_space, v_space, w_space = _unpack_ultra_weak_spaces(space, bilinear_form)
        K, _, _ = bilinear_form.assemble(u_space, v_space, bc=bc, w_trial_space=w_space, quad_order=quad_order)
        return K
    if bc is not None:
        raise ValueError(
            "assemble_matrix(..., bc=...) is only supported for ultra-weak forms; "
            "for Galerkin forms, apply BCs via `bc.apply(A, b)` or `bc.apply_matrix(A)`."
        )
    if isinstance(space, tuple):
        raise TypeError(f"{type(bilinear_form).__name__} expects a single FunctionSpace, got a tuple of spaces.")

    if isinstance(bilinear_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form)):
        A, _ = bilinear_form.assemble(space, quad_order=quad_order)
        return A

    mesh = space.mesh
    aff_map = AffineMap()
    need_hess = bilinear_form.required_deriv >= 2
    need_d3 = bilinear_form.required_deriv >= 3
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    for grp in space.cell_groups():
        el = grp.element
        gmap_grp = aff_map if grp.is_affine else space.geometry_map
        var_bump = 2 if getattr(bilinear_form, "needs_phys_pts", False) else 0
        q_order = _resolve_quad_order(
            el,
            quad_order,
            default_order=grp.default_quad_order + var_bump,
            required_deriv=bilinear_form.required_deriv,
            geometry_map=gmap_grp,
            context="assemble_matrix",
        )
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
        K_elem = (
            bilinear_form.element_matrices(basis, w_det, phys_pts=geom.phys_pts)
            if getattr(bilinear_form, "needs_phys_pts", False)
            else bilinear_form.element_matrices(basis, w_det)
        )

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


def assemble_vector(space: FunctionSpace, linear_form: LinearForm, quad_order: int | None = None) -> FloatArray:
    """Assemble global RHS load vector in float64."""
    if not isinstance(linear_form, LinearForm):
        raise TypeError(f"assemble_vector expects a LinearForm instance, got {type(linear_form).__name__}.")
    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="assemble_vector")
    b = np.zeros(space.n_dofs, dtype=np.float64)
    linear_form.assemble(space, b, quad_order=quad_order)
    return b


def assemble_system(
    space: SpaceSpec,
    bilinear_form: AssemblyBilinearForm,
    linear_form: LinearForm | Sequence[LinearForm] | None = None,
    quad_order: int | None = None,
    *,
    bc: AssemblyBCSpec = None,
) -> tuple[csc_matrix, FloatArray]:
    """Assemble global `(A, b)` linear system in float64."""
    validate_form_element_compatibility(space, bilinear_form)
    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="assemble_system")

    if isinstance(bilinear_form, UltraWeakPoissonForm):
        u_space, v_space, _ = _unpack_ultra_weak_spaces(space, bilinear_form)
        K, rhs, _ = bilinear_form.assemble(u_space, v_space, linear_forms=linear_form, bc=bc, quad_order=quad_order)
        return K, rhs
    if isinstance(bilinear_form, UltraWeakBiharmonicForm):
        u_space, v_space, w_space = _unpack_ultra_weak_spaces(space, bilinear_form)
        K, rhs, _ = bilinear_form.assemble(
            u_space, v_space, linear_forms=linear_form, bc=bc, w_trial_space=w_space, quad_order=quad_order
        )
        return K, rhs
    if bc is not None:
        raise ValueError(
            "assemble_system(..., bc=...) is only supported for ultra-weak forms; "
            "for Galerkin forms, apply BCs externally via `bc.apply(A, b)`."
        )
    if isinstance(space, tuple):
        raise TypeError(f"{type(bilinear_form).__name__} expects a single FunctionSpace, got a tuple of spaces.")

    forms: list[LinearForm] = (
        (
            list(linear_form)
            if isinstance(linear_form, Sequence) and not isinstance(linear_form, (str, bytes))
            else [linear_form]
        )
        if linear_form is not None
        else []
    )
    for lf in forms:
        if not isinstance(lf, LinearForm):
            raise TypeError(
                f"assemble_system linear_form entries must be LinearForm instances, got {type(lf).__name__}."
            )

    if isinstance(bilinear_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form)):
        A, b = bilinear_form.assemble(space, quad_order=quad_order)
        if forms:
            q_used = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    space.element,
                    required_deriv=bilinear_form.required_deriv,
                    geometry_map=space.geometry_map,
                    base_order=max(2 * space.element.degree + 1, 4),
                )
            )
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
                        assert space.cell_dofs is not None
                        np.add.at(b, space.cell_dofs.ravel(), b_elem.ravel())
                    if lf.has_point_source:
                        lf.assemble_point_sources(space, b, quad_order=q_used)
                elif isinstance(lf, DGInterfaceJumpLinearForm):
                    if isinstance(bilinear_form, DGPoissonSIPGForm):
                        lf.assemble(
                            space,
                            b,
                            quad_order=q_used,
                            penalty=bilinear_form.penalty,
                            length_measure=bilinear_form.length_measure,
                        )
                    else:
                        lf.assemble(space, b, quad_order=q_used)
                else:
                    lf.assemble(space, b, quad_order=quad_order if isinstance(lf, CurveSourceLinearForm) else q_used)
        return A, b

    mesh = space.mesh
    aff_map = AffineMap()
    need_hess = bilinear_form.required_deriv >= 2
    need_d3 = bilinear_form.required_deriv >= 3
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    source_forms = [lf for lf in forms if isinstance(lf, SourceLinearForm) and lf.has_volume]

    b = np.zeros(space.n_dofs, dtype=np.float64)
    max_q_used = 0
    for grp in space.cell_groups():
        el = grp.element
        gmap_grp = aff_map if grp.is_affine else space.geometry_map
        var_bump = 2 if getattr(bilinear_form, "needs_phys_pts", False) else 0
        q_order = _resolve_quad_order(
            el,
            quad_order,
            default_order=max(grp.default_quad_order + var_bump, el.degree + 3),
            required_deriv=bilinear_form.required_deriv,
            geometry_map=gmap_grp,
            context="assemble_system",
        )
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
        K_elem = (
            bilinear_form.element_matrices(basis, w_det, phys_pts=geom.phys_pts)
            if getattr(bilinear_form, "needs_phys_pts", False)
            else bilinear_form.element_matrices(basis, w_det)
        )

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
            lf.assemble(space, b, quad_order=quad_order if isinstance(lf, CurveSourceLinearForm) else q_other)
    return A, b
