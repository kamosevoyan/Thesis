"""Vectorized solution evaluation, L2/H1/H2/Linf error computation, and convergence studies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fem.reference.quadrature import geometry_map_degree, get_quadrature, recommended_quad_order, validate_quad_order
from fem.transforms.geometry import AffineMap

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from fem.space.function_space import FunctionSpace
    from fem.typing import (
        ArrayLike,
        ConvergenceStudyResult,
        FloatArray,
        IntArray,
        PointEvaluation,
        SolutionEvaluation,
        StationaryErrorMetrics,
    )


def _validate_solution_vector(space: FunctionSpace, u_h: ArrayLike, context: str) -> FloatArray:
    arr = np.asarray(u_h, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != space.n_dofs:
        raise ValueError(f"{context}: expected 1D DOF vector of length {space.n_dofs}, got shape {arr.shape}.")
    return arr


def evaluate_solution(
    space: FunctionSpace, u_h: ArrayLike, ref_pts: ArrayLike, max_deriv: int = 0, subcell_ids: IntArray | None = None
) -> SolutionEvaluation:
    """Evaluate finite element solution u_h (and optional gradients/Hessians) at ref_pts on all cells."""
    u_arr = _validate_solution_vector(space, u_h, "evaluate_solution")
    if isinstance(max_deriv, bool) or not isinstance(max_deriv, (int, np.integer)) or not (0 <= int(max_deriv) <= 3):
        raise ValueError(f"evaluate_solution max_deriv must be an integer in 0..3, got {max_deriv!r}.")
    max_deriv = int(max_deriv)
    mesh = space.mesh
    ref_arr = np.asarray(ref_pts, dtype=np.float64)
    if ref_arr.ndim != 2 or ref_arr.shape[1] != mesh.dim:
        raise ValueError(f"evaluate_solution expects ref_pts of shape (N_q, {mesh.dim}), got {ref_arr.shape}.")
    n_c = mesh.n_cells
    n_q = ref_arr.shape[0]
    dim = mesh.dim
    need_hess = max_deriv >= 2
    need_d3 = max_deriv >= 3
    aff_map = AffineMap()

    phys_pts = np.empty((n_c, n_q, dim), dtype=np.float64)
    values = np.empty((n_c, n_q), dtype=np.float64)
    grads = np.empty((n_c, n_q, dim), dtype=np.float64) if max_deriv >= 1 else None
    hess = np.empty((n_c, n_q, dim, dim), dtype=np.float64) if max_deriv >= 2 else None
    d3 = np.empty((n_c, n_q, dim, dim, dim), dtype=np.float64) if max_deriv >= 3 else None

    for grp in space.cell_groups():
        el = grp.element
        geom = (
            aff_map.evaluate(mesh, ref_arr, grp.cell_ids)
            if grp.is_affine
            else space.geometry_map.evaluate(mesh, ref_arr, grp.cell_ids, compute_hess=need_hess, compute_d3=need_d3)
        )
        tab = el.tabulate(ref_arr, max_deriv=max_deriv, subcell_ids=subcell_ids)
        basis = el.pushforward(tab, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map)
        u_loc = u_arr[grp.cell_dofs]
        phys_pts[grp.cell_ids] = geom.phys_pts
        values[grp.cell_ids] = np.einsum("ci,cqi->cq", u_loc, basis.values)
        if grads is not None and basis.grads is not None:
            grads[grp.cell_ids] = np.einsum("ci,cqia->cqa", u_loc, basis.grads)
        elif max_deriv >= 1:
            grads = None
        if hess is not None and basis.hess is not None:
            hess[grp.cell_ids] = np.einsum("ci,cqiab->cqab", u_loc, basis.hess)
        elif max_deriv >= 2:
            hess = None
        if d3 is not None and basis.d3 is not None:
            d3[grp.cell_ids] = np.einsum("ci,cqiabd->cqabd", u_loc, basis.d3)
        elif max_deriv >= 3:
            d3 = None

    out: SolutionEvaluation = {"phys_pts": phys_pts, "values": values}
    if grads is not None:
        out["grads"] = grads
    if hess is not None:
        out["hess"] = hess
    if d3 is not None:
        out["d3"] = d3
    return out


def evaluate_at_points(
    space: FunctionSpace,
    u_h: ArrayLike,
    phys_pts: ArrayLike,
    max_deriv: int = 0,
    tol: float = 1e-9,
    fill_value: float | None = None,
) -> PointEvaluation:
    """Evaluate finite element solution u_h at arbitrary physical coordinates `(N, dim)` or `(dim,)`."""
    u_arr = _validate_solution_vector(space, u_h, "evaluate_at_points")
    if isinstance(max_deriv, bool) or not isinstance(max_deriv, (int, np.integer)) or not (0 <= int(max_deriv) <= 3):
        raise ValueError(f"evaluate_at_points max_deriv must be an integer in 0..3, got {max_deriv!r}.")
    max_deriv = int(max_deriv)
    el = space.element
    mesh = space.mesh
    aff_map = AffineMap()
    pts = np.asarray(phys_pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != mesh.dim:
        raise ValueError(f"Expected points of shape ({mesh.dim},) or (N, {mesh.dim}), got {pts.shape}.")

    n_pts = pts.shape[0]
    has_grads = max_deriv >= 1 and el.max_supported_deriv >= 1
    has_hess = max_deriv >= 2 and el.max_supported_deriv >= 2
    has_d3 = max_deriv >= 3 and el.max_supported_deriv >= 3
    vals = np.zeros(n_pts, dtype=np.float64)
    grads = np.zeros((n_pts, mesh.dim), dtype=np.float64) if has_grads else None
    hess = np.zeros((n_pts, mesh.dim, mesh.dim), dtype=np.float64) if has_hess else None
    d3 = np.zeros((n_pts, mesh.dim, mesh.dim, mesh.dim), dtype=np.float64) if has_d3 else None
    req_deriv = 3 if has_d3 else (2 if has_hess else (1 if has_grads else 0))

    matches_all = space.locate_points(pts, tol=tol)
    cell_hits: dict[int, list[tuple[int, float, FloatArray]]] = {}
    for i, matches in enumerate(matches_all):
        if not matches:
            if fill_value is None:
                raise ValueError(f"Point {pts[i].tolist()} lies outside the mesh.")
            vals[i] = fill_value
            if grads is not None:
                grads[i] = fill_value
            if hess is not None:
                hess[i] = fill_value
            if d3 is not None:
                d3[i] = fill_value
            continue
        inv_m = 1.0 / len(matches)
        for cid, ref_pt in matches:
            cell_hits.setdefault(cid, []).append((i, inv_m, ref_pt))

    for cid, entries in cell_hits.items():
        grp, loc = space.cell_group_for(cid)
        el_c = grp.element
        c_arr = np.array([cid], dtype=np.int64)
        p_ids = np.array([e[0] for e in entries], dtype=np.int64)
        wts = np.array([e[1] for e in entries], dtype=np.float64)
        ref_arr = np.vstack([e[2] for e in entries])

        geom = (
            aff_map.evaluate(mesh, ref_arr, c_arr)
            if grp.is_affine
            else space.geometry_map.evaluate(
                mesh, ref_arr, c_arr, compute_hess=(req_deriv >= 2), compute_d3=(req_deriv >= 3)
            )
        )
        tab = el_c.tabulate(ref_arr, max_deriv=req_deriv)
        basis = el_c.pushforward(tab, geom, mesh, c_arr, is_affine=grp.is_affine, geometry_map=space.geometry_map)
        u_loc = u_arr[grp.cell_dofs[loc]]

        vals_c = basis.values[0] @ u_loc
        np.add.at(vals, p_ids, wts * vals_c)
        if grads is not None and basis.grads is not None:
            grads_c = np.einsum("i,qia->qa", u_loc, basis.grads[0])
            np.add.at(grads, p_ids, wts[:, None] * grads_c)
        if hess is not None and basis.hess is not None:
            hess_c = np.einsum("i,qiab->qab", u_loc, basis.hess[0])
            np.add.at(hess, p_ids, wts[:, None, None] * hess_c)
        if d3 is not None and basis.d3 is not None:
            d3_c = np.einsum("i,qiabd->qabd", u_loc, basis.d3[0])
            np.add.at(d3, p_ids, wts[:, None, None, None] * d3_c)

    out: PointEvaluation = {"values": vals}
    if grads is not None:
        out["grads"] = grads
    if hess is not None:
        out["hess"] = hess
    if d3 is not None:
        out["d3"] = d3
    return out


def compute_errors(
    space: FunctionSpace,
    u_h: ArrayLike,
    u_exact: Callable[..., Any],
    grad_exact: Callable[..., Any] | None = None,
    hess_exact: Callable[..., Any] | None = None,
    d3_exact: Callable[..., Any] | None = None,
    quad_order: int | None = None,
) -> StationaryErrorMetrics:
    """Compute exact L2, nodal Linf, and optional H1 / H2 / H3_semi errors via high-order quadrature."""
    u_arr = _validate_solution_vector(space, u_h, "compute_errors")
    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="compute_errors")
    max_deriv = 3 if d3_exact is not None else (2 if hess_exact is not None else (1 if grad_exact is not None else 0))
    mesh = space.mesh
    aff_map = AffineMap()

    l2_sq = 0.0
    linf_quad = 0.0
    h1_sq = 0.0
    h2_sq = 0.0
    h3_sq = 0.0
    has_grads = grad_exact is not None
    has_hess = hess_exact is not None
    has_d3 = d3_exact is not None

    for grp in space.cell_groups():
        el = grp.element
        gmap_grp = aff_map if grp.is_affine else space.geometry_map
        q_order = (
            quad_order
            if quad_order is not None
            else recommended_quad_order(
                el,
                required_deriv=max_deriv,
                geometry_map=gmap_grp,
                base_order=max(2 * el.degree + 4, grp.default_quad_order, 8),
            )
        )
        qrule = get_quadrature(el.reference_cell.name, q_order, macro=el.is_macro, macro_mode=el.macro_mode)
        geom = (
            aff_map.evaluate(mesh, qrule.points, grp.cell_ids)
            if grp.is_affine
            else space.geometry_map.evaluate(
                mesh, qrule.points, grp.cell_ids, compute_hess=(max_deriv >= 2), compute_d3=(max_deriv >= 3)
            )
        )
        tab = el.tabulate(qrule.points, max_deriv=max_deriv, subcell_ids=qrule.subcell_ids)
        basis = el.pushforward(tab, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map)
        w_det = geom.abs_det_J * qrule.weights[None, :]
        u_loc = u_arr[grp.cell_dofs]

        u_num = np.einsum("ci,cqi->cq", u_loc, basis.values)
        coords = [geom.phys_pts[..., d] for d in range(mesh.dim)]
        u_ex = np.broadcast_to(np.asarray(u_exact(*coords), dtype=np.float64), u_num.shape)
        l2_sq += float(np.sum((u_num - u_ex) ** 2 * w_det))
        linf_quad = max(linf_quad, float(np.max(np.abs(u_num - u_ex))))

        if has_grads and grad_exact is not None and basis.grads is not None:
            g_num = np.einsum("ci,cqia->cqa", u_loc, basis.grads)
            g_raw = grad_exact(*coords)
            if isinstance(g_raw, tuple):
                g_ex = np.stack(
                    [np.broadcast_to(np.asarray(gi, dtype=np.float64), u_num.shape) for gi in g_raw], axis=-1
                )
            else:
                g_ex = np.asarray(g_raw, dtype=np.float64)
            h1_sq += float(np.sum(np.sum((g_num - g_ex) ** 2, axis=-1) * w_det))
        else:
            has_grads = False

        if has_hess and hess_exact is not None and basis.hess is not None:
            h_num = np.einsum("ci,cqiab->cqab", u_loc, basis.hess)
            h_ex = np.asarray(hess_exact(*coords), dtype=np.float64)
            if h_ex.shape != h_num.shape:
                h_ex = np.broadcast_to(h_ex, h_num.shape)
            h2_sq += float(np.sum(np.sum((h_num - h_ex) ** 2, axis=(-2, -1)) * w_det))
        else:
            has_hess = False

        if has_d3 and d3_exact is not None and basis.d3 is not None:
            d3_num = np.einsum("ci,cqiabd->cqabd", u_loc, basis.d3)
            d3_raw = d3_exact(*coords)
            if isinstance(d3_raw, tuple) and len(d3_raw) == 4 and mesh.dim == 2:
                # 4-tuple (uxxx, uxxy, uxyy, uyyy) -> symmetric (..., 2, 2, 2) tensor
                c000, c001, c011, c111 = [
                    np.broadcast_to(np.asarray(ci, dtype=np.float64), u_num.shape) for ci in d3_raw
                ]
                d3_ex = np.empty_like(d3_num)
                d3_ex[..., 0, 0, 0] = c000
                d3_ex[..., 0, 0, 1] = d3_ex[..., 0, 1, 0] = d3_ex[..., 1, 0, 0] = c001
                d3_ex[..., 0, 1, 1] = d3_ex[..., 1, 0, 1] = d3_ex[..., 1, 1, 0] = c011
                d3_ex[..., 1, 1, 1] = c111
            else:
                d3_ex = np.asarray(d3_raw, dtype=np.float64)
                if d3_ex.shape != d3_num.shape:
                    d3_ex = np.broadcast_to(d3_ex, d3_num.shape)
            h3_sq += float(np.sum(np.sum((d3_num - d3_ex) ** 2, axis=(-3, -2, -1)) * w_det))
        else:
            has_d3 = False

    l2_err = float(np.sqrt(l2_sq))

    # Nodal Linf error on scalar 'u' DOFs
    if (
        getattr(space.element, "name", "") == "RannacherTurek"
        and getattr(space.element, "variant", "midpoint") == "mean"
    ):
        u_mask = np.zeros(space.n_dofs, dtype=bool)
    else:
        u_mask = np.array(
            [
                dt == "u"
                or str(dt).startswith("u_")
                or (len(str(dt)) >= 2 and str(dt)[0] == "u" and str(dt)[1:].isdigit())
                for dt in space.dof_types
            ]
        )
    if np.any(u_mask):
        pts_u = space.dof_coords[u_mask]
        u_ex_nodal = np.asarray(u_exact(*[pts_u[:, d] for d in range(mesh.dim)]), dtype=np.float64)
        linf_nodal = float(np.max(np.abs(u_arr[u_mask] - u_ex_nodal)))
    else:
        linf_nodal = linf_quad

    errors: StationaryErrorMetrics = {"L2": l2_err, "Linf_nodal": linf_nodal, "Linf_quad": linf_quad}

    if has_grads:
        h1_semi = float(np.sqrt(h1_sq))
        errors["H1_semi"] = h1_semi
        errors["H1"] = float(np.hypot(l2_err, h1_semi))

    if has_hess:
        errors["H2_semi"] = float(np.sqrt(h2_sq))

    if has_d3:
        errors["H3_semi"] = float(np.sqrt(h3_sq))

    return errors


def compute_domain_measure(space: FunctionSpace, quad_order: int | None = None) -> float:
    """Integrate 1 over the mapped mesh to measure geometric domain area/volume."""
    el = space.element
    if quad_order is None:
        geo_deg = geometry_map_degree(space.geometry_map)
        q_order = max(8, 2 * geo_deg + 2)
    else:
        q_order = validate_quad_order(quad_order, min_order=1, context="compute_domain_measure")
    qrule = get_quadrature(el.reference_cell.name, q_order, macro=False)
    cell_idx = np.arange(space.mesh.n_cells, dtype=np.int64)
    geom = space.geometry_map.evaluate(space.mesh, qrule.points, cell_idx)
    return float(np.sum(geom.abs_det_J * qrule.weights[None, :]))


def convergence_study(
    h_values: Sequence[float] | FloatArray, solve_at_h: Callable[[float], Mapping[str, Any]]
) -> ConvergenceStudyResult:
    """Run a mesh-refinement convergence study and compute empirical orders of convergence."""
    h_arr = np.asarray(h_values, dtype=np.float64)
    records = [solve_at_h(float(h)) for h in h_arr]
    keys = list(records[0].keys())
    series: dict[str, FloatArray] = {k: np.array([r[k] for r in records], dtype=np.float64) for k in keys}
    rates: dict[str, list[float]] = {}
    for k, vals in series.items():
        r_list: list[float] = []
        for i in range(len(h_arr) - 1):
            if vals[i] > 0 and vals[i + 1] > 0:
                r_list.append(float(np.log(vals[i] / vals[i + 1]) / np.log(h_arr[i] / h_arr[i + 1])))
            else:
                r_list.append(float("nan"))
        rates[k] = r_list
    result: ConvergenceStudyResult = {"h": h_arr, "errors": series, "rates": rates}
    return result
