"""Ultra-weak (very weak) Petrov-Galerkin / minimum-residual formulations for 2D Poisson and Biharmonic PDEs.

Implements optimal-test-norm (Berggren / DPG minimum-residual) ultra-weak discretizations where all
differential operators are moved onto a conforming H2 test space ``V_test`` (e.g. Argyris, Bell, HCT,
BSQ5, CurvedArgyrisP5, CurvedBSQ5, Zenisek, CurvedC2Q60), allowing arbitrary L2 trial spaces ``U_trial``
(including discontinuous ``DG_P0``, ``DG_P1``, ``DG_Q0``, ``DG_Q1``, continuous ``P1..Pn``, ``Q1..Qn``,
and nonconforming ``CR`` / ``RannacherTurek``) with zero boundary constraints on the trial space and
natural handling of rough (discontinuous L2 or Dirac-delta) boundary data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import splu

from fem.bc.conditions import (
    BendingMomentBC,
    BoundaryCondition,
    ClampedBC,
    CompositeBC,
    DirichletBC,
    NeumannBC,
    SimplySupportedBC,
    _compile_block_constraints,
    _eval_grad_field,
)
from fem.forms.bilinear import BiharmonicForm, MassForm, PoissonForm
from fem.forms.boundary import iter_boundary_facets
from fem.forms.linear import LinearForm, PointSourceLinearForm, assemble_boundary_delta, eval_scalar_field
from fem.reference.quadrature import gauss_legendre_1d, get_quadrature, recommended_quad_order, validate_quad_order
from fem.solvers.linear import precondition_system, solve_linear
from fem.transforms.geometry import AffineMap

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal, NoReturn

    from fem.elements.base import FiniteElement
    from fem.space.function_space import FunctionSpace
    from fem.typing import (
        BoolArray,
        FloatArray,
        IntArray,
        PreconditionerKind,
        RefineStepsSpec,
        ScalarOrFn,
        SolverBackend,
        TestNormKind,
    )


@dataclass
class UltraWeakResult:
    """Solution container returned by ultra-weak / very weak solvers.

    Attributes
    ----------
    u : np.ndarray
        Primal trial solution DOF vector in ``trial_space``.
    residual_norm : float
        Exact dual residual norm ``||ell - B u_h||_{G^{-1}} = ||e_h||_G`` (a-posteriori error indicator).
    error_rep : np.ndarray
        Riesz representer ``e_h`` in ``test_space`` (primary test field ``e_psi`` for Biharmonic).
    w : np.ndarray, optional
        Auxiliary variable ``w_h = -Delta u_h`` in ``w_trial_space`` (populated by ``UltraWeakBiharmonicForm``).
    w_error_rep : np.ndarray, optional
        Auxiliary Riesz representer ``e_phi`` in ``test_space`` (populated by ``UltraWeakBiharmonicForm``).
    """

    u: FloatArray
    residual_norm: float
    error_rep: FloatArray
    w: FloatArray | None = None
    w_error_rep: FloatArray | None = None


# ---------------------------------------------------------------------------
# Shared validation & cross-space assembly helpers
# ---------------------------------------------------------------------------


def _validate_ultra_weak_spaces(trial_space: FunctionSpace, test_space: FunctionSpace, context: str) -> None:
    """Validate 2D dimension, scalar trial space, and conforming H2 test space (supports non-matching meshes)."""
    if trial_space.mesh.dim != 2 or test_space.mesh.dim != 2:
        raise ValueError(
            f"{context} currently requires 2D meshes, got trial dim={trial_space.mesh.dim}, "
            f"test dim={test_space.mesh.dim}."
        )
    if trial_space.element.value_shape != ():
        raise ValueError(
            f"{context}: trial_space element '{trial_space.element.name}' must be scalar, "
            f"got value_shape={trial_space.element.value_shape}."
        )

    el_t = test_space.element
    if (
        el_t.dof_layout.discontinuous
        or el_t.is_nonconforming
        or el_t.continuity_order < 1
        or el_t.max_supported_deriv < 2
    ):
        raise ValueError(
            f"{context} requires a conforming C1/C2 H2 test space (e.g. 'Argyris', 'Bell', 'HCT', "
            f"'BSQ5', 'CurvedArgyrisP5', 'CurvedBSQ5', 'Zenisek', 'C2Q60', 'CurvedC2Q60'), "
            f"got '{el_t.name}'."
        )


def _validate_coupling_matrix(B: csc_matrix, context: str, trial_name: str, test_name: str) -> None:
    """Fast O(nnz) structural check that coupling matrix `B` has enough nonzero rows and no zero columns."""
    n_rows, n_cols = B.shape
    if n_cols == 0:
        return
    row_norms = np.sqrt(np.asarray(B.power(2).sum(axis=1)).ravel())
    col_norms = np.sqrt(np.asarray(B.power(2).sum(axis=0)).ravel())
    b_scale = float(max(col_norms.max(initial=0.0), row_norms.max(initial=0.0)))
    tol = 1e-12 * max(b_scale, 1.0)

    n_zero_cols = int(np.sum(col_norms <= tol))
    if b_scale == 0.0 or n_zero_cols > 0:
        raise ValueError(
            f"{context}: coupling matrix B between trial '{trial_name}' ({n_cols} DOFs) and "
            f"constrained test '{test_name}' ({n_rows} DOFs) has {n_zero_cols} zero trial column(s) "
            f"(not inf-sup stable). Use a richer conforming H2 test space (e.g. 'HCT', 'Argyris', 'Bell', 'BSQ5') "
            f"or check boundary/corner constraints."
        )

    n_active_rows = int(np.sum(row_norms > tol))
    if n_active_rows < n_cols:
        raise ValueError(
            f"{context}: coupling matrix B between trial '{trial_name}' ({n_cols} DOFs) and "
            f"constrained test '{test_name}' ({n_rows} free DOFs) is structurally rank-deficient: "
            f"only {n_active_rows} nonzero test rows for {n_cols} trial DOFs "
            "(for example, reduced elements like 'rHCT' have zero-mean Laplacian on vertex-value DOFs "
            "against 'DG_P0'). "
            f"Use a richer conforming H2 test element (e.g. 'HCT', 'Argyris', 'Bell', 'BSQ5', 'Zenisek') "
            f"or a lower-dimensional trial space (e.g. 'P1')."
        )


def _solve_saddle_system(
    K: csc_matrix,
    rhs: FloatArray,
    B_r: csc_matrix,
    n_tf: int,
    *,
    context: str,
    trial_name: str,
    test_name: str,
    backend: SolverBackend | str = "auto",
    preconditioner: PreconditionerKind | str | None = "auto",
    refine_steps: RefineStepsSpec = "auto",
    check_stability: bool = True,
    stability_tol: float = 1e-8,
) -> FloatArray:
    """Solve saddle-point system `K sol = rhs`, reusing the factorization for an O(nnz) inf-sup rank probe."""
    if not check_stability:
        return solve_linear(K, rhs, backend=backend, preconditioner=preconditioner, refine_steps=refine_steps)
    if float(stability_tol) <= 0.0:
        raise ValueError(f"stability_tol must be > 0, got {stability_tol}.")

    if refine_steps == "auto":
        max_refine = 3
    elif isinstance(refine_steps, bool) or not isinstance(refine_steps, (int, np.integer)) or int(refine_steps) < 0:
        raise ValueError(f"refine_steps must be 'auto' or an integer >= 0, got {refine_steps!r}.")
    else:
        max_refine = int(refine_steps)

    K_csc = K.tocsc().astype(np.float64, copy=False)
    rhs64 = np.asarray(rhs, dtype=np.float64)
    A_work, b_work, recover_pre = precondition_system(K_csc, rhs64, preconditioner=preconditioner)

    # Probe RHS `[0; g]` in preconditioned coordinates keeps the zero test block intact because
    # diagonal equilibration and block-Cholesky supernode preconditioning both preserve the 2x2
    # saddle block structure, so `u_p = -(B^T G^{-1} B)^{-1} g_scaled`.
    n_tr = B_r.shape[1]
    rng = np.random.default_rng(0)
    g = rng.standard_normal(n_tr)
    g /= float(np.linalg.norm(g))
    b_probe = np.zeros_like(b_work)
    b_probe[n_tf:] = g

    b_norm = float(np.linalg.norm(b_work))
    a_inf = float(np.max(np.abs(A_work.data))) if A_work.nnz > 0 else 0.0

    def _refine_one(y0: FloatArray, solve_fn: Callable[[FloatArray], FloatArray]) -> FloatArray:
        if max_refine <= 0 or b_norm == 0.0:
            return y0
        y_cur = y0
        r = b_work - A_work @ y_cur
        r_norm = float(np.linalg.norm(r))
        tol = 1e-13 * (b_norm + a_inf * float(np.linalg.norm(y_cur)))
        for _ in range(max_refine):
            if r_norm <= tol or not np.isfinite(r_norm):
                break
            dy = solve_fn(r)
            if not np.all(np.isfinite(dy)):
                break
            y_new = y_cur + dy
            r_new = b_work - A_work @ y_new
            r_new_norm = float(np.linalg.norm(r_new))
            if r_new_norm < r_norm:
                y_cur = y_new
                r = r_new
                r_norm = r_new_norm
            else:
                break
        return y_cur

    def _raise_singular(detail: str) -> NoReturn:
        raise ValueError(
            f"{context}: saddle-point system is singular or inf-sup rank-deficient for trial '{trial_name}' "
            f"({n_tr} DOFs) and test '{test_name}' ({n_tf} free DOFs) ({detail}). "
            f"Use a richer conforming H2 test element (e.g. 'HCT', 'Argyris', 'Bell', 'BSQ5', 'Zenisek'), "
            f"a smaller trial space (e.g. 'P1'/'P2'), or increase `corner_angle_deg` if a polygonal boundary "
            f"over-constrained boundary gradients. Pass `check_stability=False` to bypass this check."
        )

    eff_backend = backend
    y_pardiso: np.ndarray | None = None
    y_p_pardiso: np.ndarray | None = None
    r_pardiso: float = np.inf
    if eff_backend == "auto":
        try:
            from fem.solvers.linear import _create_pardiso_solver

            A_csr = A_work.tocsr()
            solver = _create_pardiso_solver()
            try:
                y = solver.solve(A_csr, b_work)
                y = _refine_one(y, lambda r_vec: solver.solve(A_csr, r_vec))
                y_p = solver.solve(A_csr, b_probe)
            finally:
                solver.free_memory(everything=True)
            rel_r = float(np.linalg.norm(b_work - A_work @ y)) / b_norm if b_norm > 0.0 else 0.0
            rel_p = float(np.linalg.norm(b_probe - A_work @ y_p))
            if np.isfinite(rel_r) and np.isfinite(rel_p) and max(rel_r, rel_p) <= 1e-10:
                eff_backend = "_done"
            else:
                # Static supernodal pivoting in PARDISO can perturb pivots on indefinite saddle blocks;
                # fall back to partial-pivoting SuperLU and keep whichever gives the smaller residual.
                y_pardiso, y_p_pardiso, r_pardiso = y, y_p, max(rel_r, rel_p)
                eff_backend = "scipy"
        except ImportError:
            eff_backend = "scipy"
        except Exception as exc:
            _raise_singular(f"Pardiso factorization failed: {exc}")

    if eff_backend == "scipy":
        try:
            lu = splu(A_work)
            y_lu = _refine_one(lu.solve(b_work), lu.solve)
            y_p_lu = lu.solve(b_probe)
            if y_pardiso is not None:
                rel_r_lu = float(np.linalg.norm(b_work - A_work @ y_lu)) / b_norm if b_norm > 0.0 else 0.0
                rel_p_lu = float(np.linalg.norm(b_probe - A_work @ y_p_lu))
                if not (np.isfinite(rel_r_lu) and np.isfinite(rel_p_lu)) or max(rel_r_lu, rel_p_lu) > r_pardiso:
                    assert y_p_pardiso is not None
                    y, y_p = y_pardiso, y_p_pardiso
                else:
                    y, y_p = y_lu, y_p_lu
            else:
                y, y_p = y_lu, y_p_lu
        except RuntimeError as exc:
            if y_pardiso is not None:
                assert y_p_pardiso is not None
                y, y_p = y_pardiso, y_p_pardiso
            else:
                _raise_singular(f"sparse LU failed: {exc}")
    elif eff_backend == "pardiso":
        import pypardiso

        A_csr = A_work.tocsr()
        solver = pypardiso.PyPardisoSolver()
        try:
            y = solver.solve(A_csr, b_work)
            y = _refine_one(y, lambda r_vec: solver.solve(A_csr, r_vec))
            y_p = solver.solve(A_csr, b_probe)
        except Exception as exc:
            _raise_singular(f"Pardiso factorization failed: {exc}")
        finally:
            solver.free_memory(everything=True)
    elif eff_backend == "dense":
        try:
            lu_piv = lu_factor(A_work.toarray())
            y = _refine_one(lu_solve(lu_piv, b_work), lambda r_vec: lu_solve(lu_piv, r_vec))
            y_p = lu_solve(lu_piv, b_probe)
        except np.linalg.LinAlgError as exc:
            _raise_singular(f"dense LU failed: {exc}")
    elif eff_backend != "_done":
        raise ValueError(f"Unknown solver backend '{backend}'.")

    sol = recover_pre(y)
    sol_p = recover_pre(y_p)
    if not (np.all(np.isfinite(sol)) and np.all(np.isfinite(sol_p))):
        _raise_singular("solve produced non-finite values")

    probe_res = float(np.linalg.norm(b_probe - A_work @ y_p))
    if not np.isfinite(probe_res) or probe_res > 1e-3:
        _raise_singular(f"saddle probe residual ||A y_p - b_p|| = {probe_res:.2e}")

    col_norms = np.sqrt(np.asarray(B_r.power(2).sum(axis=0)).ravel())
    b_col_max = max(float(col_norms.max(initial=0.0)), 1e-30)

    u_p = sol_p[n_tf:]
    u_p_norm = float(np.linalg.norm(u_p))
    rho_probe = float(np.linalg.norm(B_r @ u_p)) / (b_col_max * u_p_norm) if u_p_norm > 0.0 else 0.0
    if not np.isfinite(rho_probe) or rho_probe < float(stability_tol):
        _raise_singular(
            f"inf-sup coupling probe ratio ||B u_p||/(||B|| ||u_p||) = {rho_probe:.2e} < {stability_tol:.1e}"
        )

    u_h = sol[n_tf:]
    u_h_norm = float(np.linalg.norm(u_h))
    if u_h_norm > 0.0:
        rho_sol = float(np.linalg.norm(B_r @ u_h)) / (b_col_max * u_h_norm)
        if not np.isfinite(rho_sol) or rho_sol < 0.01 * float(stability_tol):
            _raise_singular(f"solution nullspace ratio ||B u_h||/(||B|| ||u_h||) = {rho_sol:.2e}")

    return sol


def _cell_dofs_for_subset(space: FunctionSpace, cell_ids: IntArray) -> IntArray:
    """Extract `(len(cell_ids), n_loc)` DOF array for uniform `space` (raises if mixed with varying sizes)."""
    if space.cell_dofs is not None:
        return space.cell_dofs[cell_ids]
    rows = [space.cell_dofs_of(int(cid)) for cid in cell_ids]
    n0 = len(rows[0])
    if any(len(r) != n0 for r in rows):
        raise ValueError("Trial space has heterogeneous per-cell DOF counts within a single test CellGroup.")
    return np.asarray(rows, dtype=np.int64)


def _assemble_cross_laplacian_and_mass(
    test_space: FunctionSpace,
    trial_space: FunctionSpace,
    *,
    quad_order: int | None = None,
    need_mass: bool = False,
    mass_coeff: ScalarOrFn = 1.0,
) -> tuple[csc_matrix, csc_matrix | None]:
    """Assemble `B_{ij} = int (-Delta psi_i) phi_j dx` and optional `M_{ij} = int c(x) psi_i phi_j dx`."""
    if trial_space.mesh is not test_space.mesh:
        from fem.forms._cross_mesh import assemble_cross_mesh_laplacian_and_mass

        return assemble_cross_mesh_laplacian_and_mass(
            test_space, trial_space, quad_order=quad_order, need_mass=need_mass, mass_coeff=mass_coeff
        )

    mesh = test_space.mesh
    aff = AffineMap()
    rows_b: list[np.ndarray] = []
    cols_b: list[np.ndarray] = []
    vals_b: list[np.ndarray] = []
    vals_m: list[np.ndarray] = []

    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="ultra_weak_assemble")

    for grp_v in test_space.cell_groups():
        el_v = grp_v.element
        cids = grp_v.cell_ids
        gmap_v = aff if grp_v.is_affine else test_space.geometry_map

        # Resolve trial element on this cell subset (supports both uniform and mixed curved trial spaces)
        if not trial_space.is_mixed:
            assert trial_space.cell_dofs is not None
            sub_pairs = [
                (
                    cids,
                    grp_v.cell_dofs,
                    trial_space.element,
                    trial_space.cell_dofs[cids],
                    trial_space.geometry_map.is_affine,
                )
            ]
        else:
            u_grp_idx = trial_space._cell_to_group[cids, 0]
            sub_pairs = []
            for gi_u, grp_u in enumerate(trial_space.cell_groups()):
                mask_u = u_grp_idx == gi_u
                if not np.any(mask_u):
                    continue
                sub_cids = cids[mask_u]
                sub_v_dofs = grp_v.cell_dofs[mask_u]
                sub_u_dofs = grp_u.cell_dofs[trial_space._cell_to_group[sub_cids, 1]]
                sub_pairs.append((sub_cids, sub_v_dofs, grp_u.element, sub_u_dofs, grp_u.is_affine))

        for sub_cids, dofs_v, el_u, dofs_u, u_is_affine in sub_pairs:
            q_ord = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    el_v,
                    required_deriv=2,
                    geometry_map=gmap_v,
                    base_order=max(grp_v.default_quad_order, el_v.degree + el_u.degree + 2, 4),
                )
            )
            use_macro = el_v.is_macro or el_u.is_macro
            macro_mode = el_v.macro_mode if el_v.is_macro else el_u.macro_mode
            qrule = get_quadrature(el_v.reference_cell.name, q_ord, macro=use_macro, macro_mode=macro_mode)

            geom_v = (
                aff.evaluate(mesh, qrule.points, sub_cids)
                if grp_v.is_affine
                else test_space.geometry_map.evaluate(mesh, qrule.points, sub_cids, compute_hess=True)
            )
            tab_v = el_v.tabulate(qrule.points, max_deriv=2, subcell_ids=qrule.subcell_ids if el_v.is_macro else None)
            bas_v = el_v.pushforward(
                tab_v, geom_v, mesh, sub_cids, is_affine=grp_v.is_affine, geometry_map=test_space.geometry_map
            )

            geom_u = (
                geom_v
                if (u_is_affine == grp_v.is_affine and trial_space.geometry_map is test_space.geometry_map)
                else (
                    aff.evaluate(mesh, qrule.points, sub_cids)
                    if u_is_affine
                    else trial_space.geometry_map.evaluate(mesh, qrule.points, sub_cids)
                )
            )
            tab_u = el_u.tabulate(qrule.points, max_deriv=0, subcell_ids=qrule.subcell_ids if el_u.is_macro else None)
            bas_u = el_u.pushforward(
                tab_u, geom_u, mesh, sub_cids, is_affine=u_is_affine, geometry_map=trial_space.geometry_map
            )

            assert bas_v.hess is not None
            lap_v = bas_v.hess[..., 0, 0] + bas_v.hess[..., 1, 1]
            w_det = geom_v.abs_det_J * qrule.weights[None, :]
            B_el = np.einsum("cqi,cqj,cq->cij", -lap_v, bas_u.values, w_det)

            rows_b.append(np.repeat(dofs_v, el_u.n_dofs, axis=1).ravel())
            cols_b.append(np.tile(dofs_u, (1, el_v.n_dofs)).ravel())
            vals_b.append(B_el.ravel())

            if need_mass:
                if callable(mass_coeff):
                    w_m = w_det * eval_scalar_field(mass_coeff, geom_v.phys_pts)
                elif float(mass_coeff) != 1.0:
                    w_m = w_det * float(mass_coeff)
                else:
                    w_m = w_det
                M_el = np.einsum("cqi,cqj,cq->cij", bas_v.values, bas_u.values, w_m)
                vals_m.append(M_el.ravel())

    r_all = np.concatenate(rows_b)
    c_all = np.concatenate(cols_b)
    B_mat = csc_matrix(
        (np.concatenate(vals_b), (r_all, c_all)), shape=(test_space.n_dofs, trial_space.n_dofs), dtype=np.float64
    )
    M_mat = (
        csc_matrix(
            (np.concatenate(vals_m), (r_all, c_all)), shape=(test_space.n_dofs, trial_space.n_dofs), dtype=np.float64
        )
        if need_mass
        else None
    )
    return B_mat, M_mat


def _assemble_mass_laplacian_cross(test_space: FunctionSpace, quad_order: int | None = None) -> csc_matrix:
    """Assemble `G_ml[i, j] = int_Omega psi_i * (Delta psi_j) dx` on `test_space`."""
    mesh = test_space.mesh
    aff = AffineMap()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    for grp in test_space.cell_groups():
        el = grp.element
        cids = grp.cell_ids
        gmap = aff if grp.is_affine else test_space.geometry_map
        q_ord = (
            quad_order
            if quad_order is not None
            else recommended_quad_order(el, required_deriv=2, geometry_map=gmap, base_order=grp.default_quad_order)
        )
        qrule = get_quadrature(el.reference_cell.name, q_ord, macro=el.is_macro, macro_mode=el.macro_mode)
        geom = (
            aff.evaluate(mesh, qrule.points, cids)
            if grp.is_affine
            else test_space.geometry_map.evaluate(mesh, qrule.points, cids, compute_hess=True)
        )
        tab = el.tabulate(qrule.points, max_deriv=2, subcell_ids=qrule.subcell_ids)
        bas = el.pushforward(tab, geom, mesh, cids, is_affine=grp.is_affine, geometry_map=test_space.geometry_map)
        assert bas.hess is not None
        lap = bas.hess[..., 0, 0] + bas.hess[..., 1, 1]
        w_det = geom.abs_det_J * qrule.weights[None, :]
        K_el = np.einsum("cqi,cqj,cq->cij", bas.values, lap, w_det)
        cdofs = grp.cell_dofs
        rows.append(np.repeat(cdofs, el.n_dofs, axis=1).ravel())
        cols.append(np.tile(cdofs, (1, el.n_dofs)).ravel())
        vals.append(K_el.ravel())

    return csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(test_space.n_dofs, test_space.n_dofs),
        dtype=np.float64,
    )


def _assemble_linear_forms_into(
    test_space: FunctionSpace,
    linear_forms: LinearForm | Sequence[LinearForm] | None,
    target: FloatArray,
    *,
    quad_order: int | None = None,
    context: str = "UltraWeak",
) -> None:
    """Assemble `None`, a single `LinearForm`, or a sequence of `LinearForm`s into `target` on `test_space`."""
    if linear_forms is None:
        return
    if isinstance(linear_forms, LinearForm):
        forms: list[LinearForm] = [linear_forms]
    elif isinstance(linear_forms, Sequence) and not isinstance(linear_forms, (str, bytes)):
        forms = list(linear_forms)
    else:
        raise TypeError(
            f"{context}: expected a LinearForm (e.g. SourceLinearForm(f), PointSourceLinearForm, "
            f"CurveSourceLinearForm) or sequence of LinearForms, got {type(linear_forms).__name__}."
        )
    for lf in forms:
        if not isinstance(lf, LinearForm):
            raise TypeError(f"{context}: every item in linear_forms must be a LinearForm, got {type(lf).__name__}.")
        lf.assemble(test_space, target, quad_order=quad_order)


def _flatten_bcs(bc: BoundaryCondition | Sequence[BoundaryCondition] | None, context: str) -> list[BoundaryCondition]:
    """Flatten `None`, a single BC, a `CompositeBC`, or a sequence of BCs into an ordered list."""
    if bc is None:
        return []
    if isinstance(bc, CompositeBC):
        out: list[BoundaryCondition] = []
        for sub in (*bc.strong_bcs, *bc.weak_bcs, *bc.saddle_bcs, *bc.periodic_bcs):
            out.extend(_flatten_bcs(sub, context))
        return out
    if isinstance(bc, Sequence) and not isinstance(bc, (str, bytes)):
        out = []
        for item in bc:
            out.extend(_flatten_bcs(item, context))
        return out
    if isinstance(bc, BoundaryCondition):
        return [bc]
    raise TypeError(
        f"{context}: expected a BoundaryCondition (e.g. DirichletBC, NeumannBC, ClampedBC, "
        f"SimplySupportedBC, BendingMomentBC, CompositeBC) or sequence of them, got {type(bc).__name__}."
    )


def _extract_dirichlet_terms(bc: DirichletBC) -> list[ScalarOrFn | PointSourceLinearForm]:
    """Extract smooth and/or distributional boundary data from a `DirichletBC`."""
    terms: list[ScalarOrFn | PointSourceLinearForm] = []
    weak = getattr(bc, "_weak_impl", None)
    if weak is not None and hasattr(weak, "_rhs_form"):
        rf = weak._rhs_form
        if getattr(rf, "g", None) is not None:
            terms.append(rf.g)
        if getattr(rf, "points", None) is not None and getattr(rf, "weights", None) is not None:
            terms.append(
                PointSourceLinearForm(
                    rf.points,
                    weights=rf.weights,
                    tol=rf.tol,
                    deriv_order=rf.deriv_order,
                    multi_index=rf.multi_index,
                    direction=rf.direction,
                    normalize_direction=rf.normalize_direction,
                )
            )
        return terms
    saddle = getattr(bc, "_saddle_impl", None)
    if saddle is not None:
        if getattr(saddle, "_g_smooth", None) is not None:
            terms.append(saddle._g_smooth)
        if getattr(saddle, "_delta_points", None) is not None and getattr(saddle, "_delta_weights", None) is not None:
            terms.append(
                PointSourceLinearForm(
                    saddle._delta_points,
                    weights=saddle._delta_weights,
                    tol=saddle._delta_tol,
                    deriv_order=saddle._delta_deriv_order,
                    multi_index=saddle._delta_multi_index,
                    direction=saddle._delta_direction,
                    normalize_direction=saddle._delta_normalize_direction,
                )
            )
        return terms
    if bc.value is not None:
        terms.append(bc.value)
    return terms


def _extract_neumann_terms(bc: NeumannBC) -> list[ScalarOrFn | PointSourceLinearForm]:
    """Extract smooth and/or distributional flux data from a `NeumannBC`."""
    terms: list[ScalarOrFn | PointSourceLinearForm] = []
    nf = getattr(bc, "_form", None)
    if nf is not None:
        if getattr(nf, "g", None) is not None:
            terms.append(nf.g)
        if getattr(nf, "points", None) is not None and getattr(nf, "weights", None) is not None:
            terms.append(
                PointSourceLinearForm(
                    nf.points,
                    weights=nf.weights,
                    tol=nf.tol,
                    deriv_order=nf.deriv_order,
                    multi_index=nf.multi_index,
                    direction=nf.direction,
                    normalize_direction=nf.normalize_direction,
                )
            )
        return terms
    if bc.value is not None:
        terms.append(bc.value)
    return terms


def _assemble_boundary_grad_dot_n_load(
    test_space: FunctionSpace,
    target: FloatArray,
    u_val: ScalarOrFn,
    grad_val: Callable[..., tuple[FloatArray, FloatArray] | FloatArray] | None,
    tag: str,
    *,
    sign: float = 1.0,
    quad_order: int | None = None,
) -> None:
    """Accumulate `sign * <grad_val . n, v>_{tag}` on `test_space`."""
    for batch in iter_boundary_facets(test_space, tag=tag, max_deriv=0, quad_order=quad_order):
        pts = batch.geom.phys_pts
        n_f, n_q = pts.shape[0], pts.shape[1]
        g_flat = _eval_grad_field(u_val, grad_val, pts.reshape(-1, 2), fd_if_missing=False).reshape(n_f, n_q, 2)
        gn = np.einsum("cqa,cqa->cq", g_flat, batch.normals)
        loc_v = sign * np.einsum("cq,cqi,cq->ci", gn, batch.basis.values, batch.weights_dS)
        np.add.at(target, batch.cell_dofs.ravel(), loc_v.ravel())


def _assemble_boundary_normal_deriv_load(
    test_space: FunctionSpace,
    target: FloatArray,
    data: ScalarOrFn | PointSourceLinearForm,
    tag: str,
    *,
    sign: float = -1.0,
    quad_order: int | None = None,
) -> None:
    """Accumulate `sign * <data, dv/dn>_{tag}` supporting smooth/discontinuous fields and boundary Dirac deltas."""
    if isinstance(data, PointSourceLinearForm):
        from fem.transforms.jets import locate_boundary_point

        mesh = test_space.mesh
        aff = AffineMap()
        for pt, w in zip(data.points, data.weights):
            matches = locate_boundary_point(test_space, pt, tag=tag, tol=data.tol)
            if not matches:
                raise ValueError(f"Boundary Dirac delta point {pt.tolist()} does not lie on tag '{tag}'.")
            scale = sign * float(w) / len(matches)
            for facet_id, cid, lf, _, ref_cell in matches:
                grp, loc = test_space.cell_group_for(cid)
                el = grp.element
                c_arr = np.array([cid], dtype=np.int64)
                geom = (
                    aff.evaluate(mesh, ref_cell[None, :], c_arr)
                    if grp.is_affine
                    else test_space.geometry_map.evaluate(mesh, ref_cell[None, :], c_arr)
                )
                if grp.is_affine:
                    n_out = mesh.facet_outward_normals[facet_id]
                else:
                    a_v, b_v = mesh.ref_cell.local_edges[lf]
                    dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
                    dx_ds = geom.J[0, 0] @ dxi_ds
                    t_hat = dx_ds / float(np.linalg.norm(dx_ds))
                    n_cand = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
                    n_out = n_cand if float(np.dot(n_cand, mesh.facet_outward_normals[facet_id])) >= 0.0 else -n_cand
                tab = el.tabulate(ref_cell[None, :], max_deriv=1)
                bas = el.pushforward(
                    tab, geom, mesh, c_arr, is_affine=grp.is_affine, geometry_map=test_space.geometry_map
                )
                assert bas.grads is not None
                dn_vals = bas.grads[0, 0] @ n_out
                np.add.at(target, grp.cell_dofs[loc], scale * dn_vals)
        return

    if not callable(data) and float(data) == 0.0:
        return
    for batch in iter_boundary_facets(test_space, tag=tag, max_deriv=1, quad_order=quad_order):
        assert batch.basis.grads is not None
        dnb = np.einsum("cqia,cqa->cqi", batch.basis.grads, batch.normals)
        g_vals = eval_scalar_field(data, batch.geom.phys_pts)
        loc_v = sign * np.einsum("cq,cqi,cq->ci", g_vals, dnb, batch.weights_dS)
        np.add.at(target, batch.cell_dofs.ravel(), loc_v.ravel())


def _assemble_boundary_value_load(
    test_space: FunctionSpace,
    target: FloatArray,
    data: ScalarOrFn | PointSourceLinearForm,
    tag: str,
    *,
    sign: float = 1.0,
    quad_order: int | None = None,
) -> None:
    """Accumulate `sign * <data, v>_{tag}` supporting smooth/discontinuous fields and boundary Dirac deltas."""
    if isinstance(data, PointSourceLinearForm):
        assemble_boundary_delta(
            test_space,
            target,
            tag=tag,
            points=data.points,
            weights=sign * data.weights,
            tol=data.tol,
            deriv_order=data.deriv_order,
            multi_index=data.multi_index,
            direction=data.direction,
            normalize_direction=data.normalize_direction,
            mode="neumann",
        )
        return

    if not callable(data) and float(data) == 0.0:
        return
    for batch in iter_boundary_facets(test_space, tag=tag, max_deriv=0, quad_order=quad_order):
        h_vals = eval_scalar_field(data, batch.geom.phys_pts)
        loc_v = sign * np.einsum("cq,cqi,cq->ci", h_vals, batch.basis.values, batch.weights_dS)
        np.add.at(target, batch.cell_dofs.ravel(), loc_v.ravel())


def _build_restriction_operator(n_dofs: int, Q: csc_matrix | None, bc_dofs: IntArray) -> tuple[csc_matrix, IntArray]:
    """Build orthogonal restriction `P_free` mapping full test DOFs -> free test subspace (`P_free @ P_free.T = I`)."""
    bc_mask = np.zeros(n_dofs, dtype=bool)
    if len(bc_dofs) > 0:
        bc_mask[np.asarray(bc_dofs, dtype=np.int64)] = True
    free = np.where(~bc_mask)[0]
    if len(free) == 0:
        raise ValueError("No free test DOFs remain after enforcing boundary conditions on test_space.")
    if Q is not None:
        P_free = Q.tocsr()[free, :].tocsc()
    else:
        P_free = csc_matrix(
            (np.ones(len(free), dtype=np.float64), (np.arange(len(free), dtype=np.int64), free)),
            shape=(len(free), n_dofs),
            dtype=np.float64,
        )
    return P_free, free


def _assemble_neumann_coupling_and_gram(
    test_space: FunctionSpace, trial_space: FunctionSpace, neu_mask: BoolArray, *, quad_order: int | None = None
) -> tuple[csc_matrix, csc_matrix]:
    """Assemble consistent Neumann boundary coupling `B_neu` and adjoint normal-slope Gram `G_neu`.

    For any conforming H2 test function `v` (with no strong normal-slope constraint on `Gamma_N`),
    Green's second identity yields the exact variational-crime-free boundary coupling

        B_neu[i, j] = int_{Gamma_N} (dpsi_i/dn) * phi_j ds,

    paired with the scale-invariant adjoint boundary norm contribution

        G_neu[i, j] = int_{Gamma_N} (1 / h_facet) * (dpsi_i/dn) * (dpsi_j/dn) ds.

    Evaluates `test_space` and `trial_space` at identical boundary quadrature points so arbitrary
    curved/straight mixed `CellGroup`s, non-matching meshes, and macro boundary splits
    (`tri_ps12`, `quad_grid_2/3`, `quad_diag`, HCT/C2HCT) are paired seamlessly.
    """
    if trial_space.mesh is not test_space.mesh:
        from fem.forms._cross_mesh import assemble_cross_mesh_neumann_coupling_and_gram

        return assemble_cross_mesh_neumann_coupling_and_gram(test_space, trial_space, neu_mask, quad_order=quad_order)

    mesh = test_space.mesh
    bnd_facets = np.where(neu_mask & mesh.is_boundary_edge)[0]
    if len(bnd_facets) == 0:
        return (
            csc_matrix((test_space.n_dofs, trial_space.n_dofs), dtype=np.float64),
            csc_matrix((test_space.n_dofs, test_space.n_dofs), dtype=np.float64),
        )

    aff = AffineMap()
    cp = mesh.edge_to_cells[bnd_facets, 0]
    lep = mesh.edge_local_idx[bnd_facets, 0]
    v_grp_idx = test_space._cell_to_group[cp, 0]
    v_grp_loc = test_space._cell_to_group[cp, 1]
    u_grp_idx = trial_space._cell_to_group[cp, 0]
    u_grp_loc = trial_space._cell_to_group[cp, 1]

    chord_normals = mesh.facet_outward_normals[bnd_facets]
    lengths = mesh.edge_lengths[bnd_facets]
    if mesh.cell_type == "triangle":
        h_all = mesh.triangle_inradii()[cp]
    else:
        h_all = mesh.cell_measures[cp] / lengths

    v_groups = test_space.cell_groups()
    u_groups = trial_space.cell_groups()
    sub_map = (1, 2, 0)
    ps12_edge_subs = ((2, 3), (5, 4), (0, 1))

    rows_b: list[np.ndarray] = []
    cols_b: list[np.ndarray] = []
    vals_b: list[np.ndarray] = []
    rows_g: list[np.ndarray] = []
    cols_g: list[np.ndarray] = []
    vals_g: list[np.ndarray] = []

    for gi_v, grp_v in enumerate(v_groups):
        mv = v_grp_idx == gi_v
        if not np.any(mv):
            continue
        el_v = grp_v.element
        gmap_v = aff if grp_v.is_affine else test_space.geometry_map

        for gi_u, grp_u in enumerate(u_groups):
            mvu = mv & (u_grp_idx == gi_u)
            if not np.any(mvu):
                continue
            el_u = grp_u.element
            q_ord = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    el_v,
                    required_deriv=1,
                    geometry_map=gmap_v,
                    base_order=max(2 * el_v.degree + 4, el_v.degree + el_u.degree + 4, grp_v.default_quad_order, 4),
                )
            )
            q1d = gauss_legendre_1d(q_ord)
            macro_modes = (el_v.macro_mode, el_u.macro_mode)
            if "quad_grid_2" in macro_modes and "quad_grid_3" in macro_modes:
                k_split = 6
                s = np.concatenate([(q1d.points[:, 0] + m) / k_split for m in range(k_split)])
                w1d = np.concatenate([q1d.weights / k_split for _ in range(k_split)])
                ps12_len: int | None = None
            elif "quad_grid_3" in macro_modes:
                k_split = 3
                s = np.concatenate([(q1d.points[:, 0] + m) / k_split for m in range(k_split)])
                w1d = np.concatenate([q1d.weights / k_split for _ in range(k_split)])
                ps12_len = None
            elif "quad_grid_2" in macro_modes:
                k_split = 2
                s = np.concatenate([(q1d.points[:, 0] + m) / k_split for m in range(k_split)])
                w1d = np.concatenate([q1d.weights / k_split for _ in range(k_split)])
                ps12_len = None
            elif "tri_ps12" in macro_modes:
                s = np.concatenate([0.5 * q1d.points[:, 0], 0.5 + 0.5 * q1d.points[:, 0]])
                w1d = np.concatenate([0.5 * q1d.weights, 0.5 * q1d.weights])
                ps12_len = len(q1d.points)
            else:
                s = q1d.points[:, 0]
                w1d = q1d.weights
                ps12_len = None

            def _subcell_ids(el: FiniteElement, le_i: int) -> IntArray | None:
                if el.macro_mode == "tri_ps12":
                    assert ps12_len is not None
                    s0, s1 = ps12_edge_subs[le_i]
                    return np.concatenate(
                        [np.full(ps12_len, s0, dtype=np.int64), np.full(ps12_len, s1, dtype=np.int64)]
                    )
                if mesh.cell_type == "triangle" and el.is_macro:
                    return np.full(len(s), sub_map[le_i], dtype=np.int64)
                if el.macro_mode == "quad_diag":
                    return np.full(len(s), le_i, dtype=np.int64)
                return None

            for le in range(mesh.ref_cell.n_edges):
                mask = mvu & (lep == le)
                if not np.any(mask):
                    continue
                c_sub = cp[mask]
                v_loc = v_grp_loc[mask]
                u_loc = u_grp_loc[mask]
                ref_s = mesh.ref_cell.edge_map(le, s)

                geom_v = (
                    aff.evaluate(mesh, ref_s, c_sub)
                    if grp_v.is_affine
                    else test_space.geometry_map.evaluate(mesh, ref_s, c_sub, compute_hess=False)
                )
                if grp_v.is_affine:
                    ds_det = lengths[mask][:, None]
                    n_sub = np.broadcast_to(chord_normals[mask][:, None, :], (len(c_sub), len(s), 2)).copy()
                else:
                    a_v, b_v = mesh.ref_cell.local_edges[le]
                    dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
                    dx_ds = np.einsum("cqab,b->cqa", geom_v.J, dxi_ds)
                    ds_det = np.linalg.norm(dx_ds, axis=-1)
                    t_hat = dx_ds / ds_det[..., None]
                    n_cand = np.stack([t_hat[..., 1], -t_hat[..., 0]], axis=-1)
                    dot = np.sum(n_cand * chord_normals[mask][:, None, :], axis=-1, keepdims=True)
                    n_sub = np.where(dot >= 0.0, n_cand, -n_cand)

                tab_v = el_v.tabulate(ref_s, max_deriv=1, subcell_ids=_subcell_ids(el_v, le))
                bas_v = el_v.pushforward(
                    tab_v, geom_v, mesh, c_sub, is_affine=grp_v.is_affine, geometry_map=test_space.geometry_map
                )

                geom_u = (
                    geom_v
                    if (grp_u.is_affine == grp_v.is_affine and trial_space.geometry_map is test_space.geometry_map)
                    else (
                        aff.evaluate(mesh, ref_s, c_sub)
                        if grp_u.is_affine
                        else trial_space.geometry_map.evaluate(mesh, ref_s, c_sub, compute_hess=False)
                    )
                )
                tab_u = el_u.tabulate(ref_s, max_deriv=0, subcell_ids=_subcell_ids(el_u, le))
                bas_u = el_u.pushforward(
                    tab_u, geom_u, mesh, c_sub, is_affine=grp_u.is_affine, geometry_map=trial_space.geometry_map
                )

                w_ds = ds_det * w1d[None, :]
                assert bas_v.grads is not None
                dnb = np.einsum("eqia,eqa->eqi", bas_v.grads, n_sub)
                B_loc = np.einsum("eqi,eqj,eq->eij", dnb, bas_u.values, w_ds)
                G_loc = np.einsum("eqi,eqj,eq,e->eij", dnb, dnb, w_ds, 1.0 / h_all[mask])

                vd = grp_v.cell_dofs[v_loc]
                ud = grp_u.cell_dofs[u_loc]
                rows_b.append(np.repeat(vd, el_u.n_dofs, axis=1).ravel())
                cols_b.append(np.tile(ud, (1, el_v.n_dofs)).ravel())
                vals_b.append(B_loc.ravel())

                rows_g.append(np.repeat(vd, el_v.n_dofs, axis=1).ravel())
                cols_g.append(np.tile(vd, (1, el_v.n_dofs)).ravel())
                vals_g.append(G_loc.ravel())

    B_neu = csc_matrix(
        (np.concatenate(vals_b), (np.concatenate(rows_b), np.concatenate(cols_b))),
        shape=(test_space.n_dofs, trial_space.n_dofs),
        dtype=np.float64,
    )
    G_neu = csc_matrix(
        (np.concatenate(vals_g), (np.concatenate(rows_g), np.concatenate(cols_g))),
        shape=(test_space.n_dofs, test_space.n_dofs),
        dtype=np.float64,
    )
    return B_neu, G_neu


# ---------------------------------------------------------------------------
# 1. Ultra-Weak / Very Weak Poisson Formulation
# ---------------------------------------------------------------------------


class UltraWeakPoissonForm:
    """Pure ultra-weak (very weak) Petrov-Galerkin / minimum-residual form for 2D Poisson:

        -Delta u = f   in Omega,
               u = g   on Gamma_D,
          du/dn  = h   on Gamma_N   (optional).

    Moves both derivatives onto a conforming H2 test space ``V_test_0 = {v in V_test : v|_{Gamma_D} = 0}``
    via exact Green's second identity (variational-crime-free on arbitrary curved and high-order C1/C2 elements):

        int_Omega u (-Delta v) dx + int_{Gamma_N} u (dv/dn) ds
            = <f, v>_Omega - <g, dv/dn>_{Gamma_D} + <h, v>_{Gamma_N}

    Follows the same external load & BC pattern as ``PoissonForm``: pass volume/point/curve loads
    via ``SourceLinearForm`` / ``PointSourceLinearForm`` / ``CurveSourceLinearForm`` and boundary
    conditions via ``DirichletBC`` / ``NeumannBC`` / ``CompositeBC`` to ``assemble_system((U, V), ...)``,
    ``assemble(...)``, or ``solve(...)``.

    Discretizes via the optimal-test-norm (DPG / Berggren minimum-residual) saddle-point system:

        [ G   B ] [ e_h ] = [ ell ]
        [ B^T 0 ] [ u_h ]   [  0  ]

    where ``G`` is the SPD adjoint Gram matrix on ``V_test_0`` (default ``(Delta v, Delta w)_Omega
    + (h^{-1} dv/dn, dw/dn)_{Gamma_N} + reg*(v, w)_Omega``), so ``u_h`` achieves optimal L2 approximation
    in ``trial_space`` across both straight and curved C1/C2 test elements and ``||e_h||_G`` is an exact
    a-posteriori dual residual error indicator.
    """

    def __init__(
        self, *, test_norm: TestNormKind | str = "adjoint", reg: float = 0.0, corner_angle_deg: float = 15.0
    ) -> None:
        if test_norm not in ("adjoint", "h2"):
            raise ValueError(f"Unknown test_norm '{test_norm}'. Use 'adjoint' or 'h2'.")
        if float(reg) < 0.0:
            raise ValueError(f"reg must be >= 0, got {reg}.")
        self.test_norm = test_norm
        self.reg = float(reg)
        self.corner_angle_deg = float(corner_angle_deg)

    def _parse_poisson_bcs(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        bc: BoundaryCondition | Sequence[BoundaryCondition] | None,
    ) -> tuple[
        list[tuple[str, list[ScalarOrFn | PointSourceLinearForm], float]],
        list[tuple[str, list[ScalarOrFn | PointSourceLinearForm]]],
    ]:
        """Parse external DirichletBC/NeumannBC/CompositeBC objects into `(dirichlet_specs, neumann_specs)`."""
        mesh = test_space.mesh
        valid_meshes = (mesh, trial_space.mesh)
        bc_list = _flatten_bcs(bc, "UltraWeakPoissonForm")
        if not bc_list:
            if "boundary" not in mesh.facet_tags:
                raise KeyError(
                    f"UltraWeakPoissonForm default Dirichlet tag 'boundary' not found. "
                    f"Pass `bc=DirichletBC(..., tag=...)`. Available: {list(mesh.facet_tags)}"
                )
            return [("boundary", [], self.corner_angle_deg)], []

        d_specs: list[tuple[str, list[ScalarOrFn | PointSourceLinearForm], float]] = []
        n_specs: list[tuple[str, list[ScalarOrFn | PointSourceLinearForm]]] = []
        for item in bc_list:
            bc_sp = getattr(item, "space", None)
            if bc_sp is not None and all(bc_sp.mesh is not m for m in valid_meshes):
                raise ValueError(f"UltraWeakPoissonForm: {type(item).__name__} was built on a different Mesh instance.")
            if isinstance(item, DirichletBC):
                if item.tag not in mesh.facet_tags:
                    raise KeyError(
                        f"Unknown boundary tag '{item.tag}' on test_space.mesh. Available: {list(mesh.facet_tags)}"
                    )
                c_ang = float(getattr(item, "corner_angle_deg", self.corner_angle_deg))
                if self.corner_angle_deg != 15.0 and c_ang == 15.0:
                    c_ang = self.corner_angle_deg
                d_specs.append((item.tag, _extract_dirichlet_terms(item), c_ang))
            elif isinstance(item, NeumannBC):
                if item.tag not in mesh.facet_tags:
                    raise KeyError(
                        f"Unknown boundary tag '{item.tag}' on test_space.mesh. Available: {list(mesh.facet_tags)}"
                    )
                n_specs.append((item.tag, _extract_neumann_terms(item)))
            else:
                raise TypeError(
                    f"UltraWeakPoissonForm supports DirichletBC, NeumannBC, and CompositeBC, got {type(item).__name__}."
                )
        return d_specs, n_specs

    def _build_test_subspace(
        self, test_space: FunctionSpace, d_specs: list[tuple[str, list[ScalarOrFn | PointSourceLinearForm], float]]
    ) -> tuple[csc_matrix, IntArray]:
        """Build orthogonal restriction `P_free` for `V_test_0 = {v in V_test : v|_{Gamma_D} = 0}`."""
        scalars: dict[int, float] = {}
        blocks: dict[tuple[int, ...], list[tuple[FloatArray, float]]] = {}

        seen_d: set[str] = set()
        for tag, _, c_ang in d_specs:
            if tag in seen_d:
                continue
            seen_d.add(tag)
            bc_d = SimplySupportedBC(test_space, 0.0, tag=tag, corner_angle_deg=c_ang, method="strong")
            sc_d, blk_d = bc_d._impl.collect_block_constraints()
            scalars.update(sc_d)
            for key, eqs in blk_d.items():
                blocks.setdefault(key, []).extend(eqs)

        Q, bc_dofs, _ = _compile_block_constraints(test_space.n_dofs, scalars, blocks)
        return _build_restriction_operator(test_space.n_dofs, Q, bc_dofs)

    def assemble(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        linear_forms: LinearForm | Sequence[LinearForm] | None = None,
        *,
        bc: BoundaryCondition | Sequence[BoundaryCondition] | None = None,
        quad_order: int | None = None,
    ) -> tuple[csc_matrix, FloatArray, dict[str, Any]]:
        """Assemble the symmetric saddle-point ultra-weak Poisson system `(K, rhs, info)`."""
        _validate_ultra_weak_spaces(trial_space, test_space, "UltraWeakPoissonForm")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="UltraWeakPoissonForm.assemble")

        d_specs, n_specs = self._parse_poisson_bcs(trial_space, test_space, bc)
        P_free, free_idx = self._build_test_subspace(test_space, d_specs)
        n_test_free = P_free.shape[0]
        if n_test_free < trial_space.n_dofs:
            raise ValueError(
                f"UltraWeakPoissonForm requires dim(V_test_0) >= dim(U_trial) for stability, "
                f"got {n_test_free} free test DOFs < {trial_space.n_dofs} trial DOFs. "
                "Use a richer conforming H2 test element (e.g. 'Argyris', 'BSQ5', 'Zenisek') or "
                "lower-degree trial space."
            )

        # Assemble test Gram matrix G on full test_space
        from fem.assembly.assembler import assemble_matrix

        if self.test_norm == "adjoint":
            G_full = assemble_matrix(test_space, BiharmonicForm("laplacian"), quad_order=quad_order)
            if self.reg > 0.0:
                G_full = (G_full + self.reg * assemble_matrix(test_space, MassForm(), quad_order=quad_order)).tocsc()
        else:
            G_full = (
                assemble_matrix(test_space, BiharmonicForm("hessian"), quad_order=quad_order)
                + assemble_matrix(test_space, PoissonForm(), quad_order=quad_order)
                + assemble_matrix(test_space, MassForm(), quad_order=quad_order)
            ).tocsc()

        B_full, _ = _assemble_cross_laplacian_and_mass(test_space, trial_space, quad_order=quad_order, need_mass=False)

        if n_specs:
            mesh = test_space.mesh
            neu_mask = np.zeros(mesh.n_edges, dtype=bool)
            for tag, _ in n_specs:
                neu_mask |= mesh.facet_tags[tag]
            if np.any(neu_mask & mesh.is_boundary_edge):
                B_neu, G_neu = _assemble_neumann_coupling_and_gram(
                    test_space, trial_space, neu_mask, quad_order=quad_order
                )
                B_full = (B_full + B_neu).tocsc()
                G_full = (G_full + G_neu).tocsc()

        ell_full = np.zeros(test_space.n_dofs, dtype=np.float64)
        _assemble_linear_forms_into(
            test_space, linear_forms, ell_full, quad_order=quad_order, context="UltraWeakPoissonForm"
        )
        for tag, terms, _ in d_specs:
            for g_val in terms:
                _assemble_boundary_normal_deriv_load(
                    test_space, ell_full, g_val, tag=tag, sign=-1.0, quad_order=quad_order
                )
        for tag, terms in n_specs:
            for h_val in terms:
                _assemble_boundary_value_load(test_space, ell_full, h_val, tag=tag, sign=1.0, quad_order=quad_order)

        G_r = (P_free @ G_full @ P_free.T).tocsc()
        B_r = (P_free @ B_full).tocsc()
        ell_r = P_free @ ell_full

        _validate_coupling_matrix(B_r, "UltraWeakPoissonForm", trial_space.element.name, test_space.element.name)

        K = bmat([[G_r, B_r], [B_r.T, None]], format="csc")
        rhs = np.concatenate([ell_r, np.zeros(trial_space.n_dofs, dtype=np.float64)])
        info = {
            "n_test_free": n_test_free,
            "n_trial": trial_space.n_dofs,
            "P_free": P_free,
            "free_test_dofs": free_idx,
            "G_r": G_r,
            "B_r": B_r,
            "ell_r": ell_r,
        }
        return K, rhs, info

    @staticmethod
    def extract(sol: FloatArray, trial_space: FunctionSpace) -> FloatArray:
        """Extract the primal trial DOF vector `u_h` from a saddle-point solution `sol = solve_linear(K, rhs)`."""
        sol_arr = np.asarray(sol, dtype=np.float64)
        if sol_arr.shape[0] < trial_space.n_dofs:
            raise ValueError(
                f"Saddle-point solution length {sol_arr.shape[0]} < trial_space.n_dofs ({trial_space.n_dofs})."
            )
        return sol_arr[-trial_space.n_dofs :]

    def solve(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        linear_forms: LinearForm | Sequence[LinearForm] | None = None,
        *,
        bc: BoundaryCondition | Sequence[BoundaryCondition] | None = None,
        quad_order: int | None = None,
        backend: SolverBackend | str = "auto",
        preconditioner: PreconditionerKind | str | None = "auto",
        refine_steps: RefineStepsSpec = "auto",
        check_stability: bool = True,
        stability_tol: float = 1e-8,
    ) -> UltraWeakResult:
        """Assemble and solve the ultra-weak Poisson system, returning `(u, residual_norm, error_rep)`."""
        K, rhs, info = self.assemble(trial_space, test_space, linear_forms=linear_forms, bc=bc, quad_order=quad_order)
        n_tf = info["n_test_free"]
        sol = _solve_saddle_system(
            K,
            rhs,
            info["B_r"],
            n_tf,
            context="UltraWeakPoissonForm",
            trial_name=trial_space.element.name,
            test_name=test_space.element.name,
            backend=backend,
            preconditioner=preconditioner,
            refine_steps=refine_steps,
            check_stability=check_stability,
            stability_tol=stability_tol,
        )
        e_r = sol[:n_tf]
        u_h = sol[n_tf:]
        res_sq = float(e_r @ (info["G_r"] @ e_r))
        error_rep = info["P_free"].T @ e_r
        return UltraWeakResult(u=u_h, residual_norm=float(np.sqrt(max(res_sq, 0.0))), error_rep=error_rep)


# ---------------------------------------------------------------------------
# 2. Ultra-Weak / Very Weak Biharmonic Formulation
# ---------------------------------------------------------------------------


class UltraWeakBiharmonicForm:
    """Pure ultra-weak (very weak) mixed form for 2D Biharmonic PDE `Delta^2 u = f`:

    Introduces ``w = -Delta u`` so ``(u, w) in L^2(Omega) x L^2(Omega)`` requires zero derivatives
    on trial functions and handles rough/distributional boundary data:

    - Clamped (``ClampedBC(V, u_val=g0, dn_val=g1)`` or ``grad_val=...``):
        int u (-Delta psi) - int w psi = <g1, psi> - <g0, dpsi/dn>    forall psi in V_test,
        int w (-Delta phi)             = <f, phi>                      forall phi in V_test_00 (H0^2).
    - Navier / simply-supported (``SimplySupportedBC(V, u_val=g0)`` + optional ``BendingMomentBC(V, m0)``):
        int u (-Delta psi) - int w psi = -<g0, dpsi/dn>                forall psi in V_test_0 (H^2 cap H0^1),
        int w (-Delta phi)             = <f, phi> - <m0, dphi/dn>      forall phi in V_test_0 (H^2 cap H0^1).

    Follows the same external load & BC pattern as ``BiharmonicForm``: pass loads via
    ``SourceLinearForm`` / ``PointSourceLinearForm`` / ``CurveSourceLinearForm`` and BCs via
    ``ClampedBC`` / ``SimplySupportedBC`` / ``BendingMomentBC`` / ``CompositeBC`` to
    ``assemble_system((U, V), ...)``, ``assemble(...)``, or ``solve(...)``.
    """

    def __init__(
        self,
        *,
        bc_type: Literal["auto", "clamped", "navier"] | str = "auto",
        reg: float = 0.0,
        corner_angle_deg: float = 15.0,
    ) -> None:
        if bc_type not in ("auto", "clamped", "navier"):
            raise ValueError(
                f"Unknown UltraWeakBiharmonicForm bc_type '{bc_type}'. Use 'auto', 'clamped', or 'navier'."
            )
        if float(reg) < 0.0:
            raise ValueError(f"reg must be >= 0, got {reg}.")
        self.bc_type = bc_type
        self.reg = float(reg)
        self.corner_angle_deg = float(corner_angle_deg)

    def _parse_biharmonic_bcs(
        self,
        trial_space: FunctionSpace,
        w_space: FunctionSpace,
        test_space: FunctionSpace,
        bc: BoundaryCondition | Sequence[BoundaryCondition] | None,
    ) -> tuple[str, list[ClampedBC], list[SimplySupportedBC], list[BendingMomentBC]]:
        """Validate external plate BCs and resolve effective `bc_type` (`'clamped'` or `'navier'`)."""
        mesh = test_space.mesh
        valid_meshes = (mesh, trial_space.mesh, w_space.mesh)
        bc_list = _flatten_bcs(bc, "UltraWeakBiharmonicForm")
        if not bc_list:
            if "boundary" not in mesh.facet_tags:
                raise KeyError(
                    f"UltraWeakBiharmonicForm default boundary tag 'boundary' not found. "
                    f"Pass `bc=ClampedBC(...)` or `bc=SimplySupportedBC(...)`. Available: {list(mesh.facet_tags)}"
                )
            eff = "navier" if self.bc_type == "navier" else "clamped"
            if eff == "clamped":
                return eff, [ClampedBC(test_space, 0.0, tag="boundary", corner_angle_deg=self.corner_angle_deg)], [], []
            return (
                eff,
                [],
                [SimplySupportedBC(test_space, 0.0, tag="boundary", corner_angle_deg=self.corner_angle_deg)],
                [],
            )

        clamped_bcs: list[ClampedBC] = []
        ss_bcs: list[SimplySupportedBC] = []
        bm_bcs: list[BendingMomentBC] = []
        for item in bc_list:
            bc_sp = getattr(item, "space", None)
            if bc_sp is not None and all(bc_sp.mesh is not m for m in valid_meshes):
                raise ValueError(
                    f"UltraWeakBiharmonicForm: {type(item).__name__} was built on a different Mesh instance."
                )
            if isinstance(item, ClampedBC):
                clamped_bcs.append(item)
            elif isinstance(item, SimplySupportedBC):
                ss_bcs.append(item)
            elif isinstance(item, BendingMomentBC):
                bm_bcs.append(item)
            else:
                raise TypeError(
                    f"UltraWeakBiharmonicForm supports ClampedBC, SimplySupportedBC, BendingMomentBC, "
                    f"and CompositeBC, got {type(item).__name__}."
                )

        if clamped_bcs and (ss_bcs or bm_bcs):
            raise ValueError(
                "UltraWeakBiharmonicForm cannot mix ClampedBC with SimplySupportedBC/BendingMomentBC in one call."
            )
        inferred = "clamped" if clamped_bcs else "navier"
        if self.bc_type != "auto" and self.bc_type != inferred:
            raise ValueError(
                f"UltraWeakBiharmonicForm(bc_type='{self.bc_type}') conflicts with supplied {inferred} BC objects."
            )
        return inferred, clamped_bcs, ss_bcs, bm_bcs

    def assemble(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        linear_forms: LinearForm | Sequence[LinearForm] | None = None,
        *,
        bc: BoundaryCondition | Sequence[BoundaryCondition] | None = None,
        w_trial_space: FunctionSpace | None = None,
        quad_order: int | None = None,
    ) -> tuple[csc_matrix, FloatArray, dict[str, Any]]:
        """Assemble the symmetric saddle-point ultra-weak Biharmonic system `(K, rhs, info)`."""
        w_space = trial_space if w_trial_space is None else w_trial_space
        _validate_ultra_weak_spaces(trial_space, test_space, "UltraWeakBiharmonicForm")
        if w_space is not trial_space:
            _validate_ultra_weak_spaces(w_space, test_space, "UltraWeakBiharmonicForm (w_trial_space)")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="UltraWeakBiharmonicForm.assemble")

        eff_bc_type, clamped_bcs, ss_bcs, bm_bcs = self._parse_biharmonic_bcs(trial_space, w_space, test_space, bc)
        n_v = test_space.n_dofs

        if eff_bc_type == "clamped":
            P_psi = csc_matrix(
                (np.ones(n_v, dtype=np.float64), (np.arange(n_v, dtype=np.int64), np.arange(n_v, dtype=np.int64))),
                shape=(n_v, n_v),
                dtype=np.float64,
            )
            scalars: dict[int, float] = {}
            blocks: dict[tuple[int, ...], list[tuple[np.ndarray, float]]] = {}
            seen_tags: set[str] = set()
            for cbc in clamped_bcs:
                if cbc.tag in seen_tags:
                    continue
                seen_tags.add(cbc.tag)
                c_ang = float(getattr(cbc, "corner_angle_deg", self.corner_angle_deg))
                if self.corner_angle_deg != 15.0 and c_ang == 15.0:
                    c_ang = self.corner_angle_deg
                bc_phi = ClampedBC(test_space, 0.0, tag=cbc.tag, corner_angle_deg=c_ang, method="strong")
                sc, blk = bc_phi.collect_block_constraints()
                scalars.update(sc)
                for key, eqs in blk.items():
                    blocks.setdefault(key, []).extend(eqs)
            Q_phi, bcd_phi, _ = _compile_block_constraints(n_v, scalars, blocks)
            P_phi, _ = _build_restriction_operator(n_v, Q_phi, bcd_phi)
        else:
            scalars = {}
            blocks = {}
            seen_tags = set()
            navier_tags = [(sbc.tag, float(getattr(sbc, "corner_angle_deg", self.corner_angle_deg))) for sbc in ss_bcs]
            for mbc in bm_bcs:
                navier_tags.append((mbc.tag, self.corner_angle_deg))
            for tag, c_ang in navier_tags:
                if tag in seen_tags:
                    continue
                seen_tags.add(tag)
                if self.corner_angle_deg != 15.0 and c_ang == 15.0:
                    c_ang = self.corner_angle_deg
                bc_ss = SimplySupportedBC(test_space, 0.0, tag=tag, corner_angle_deg=c_ang, method="strong")
                sc, blk = bc_ss._impl.collect_block_constraints()
                scalars.update(sc)
                for key, eqs in blk.items():
                    blocks.setdefault(key, []).extend(eqs)
            Q_ss, bcd_ss, _ = _compile_block_constraints(n_v, scalars, blocks)
            P_psi, _ = _build_restriction_operator(n_v, Q_ss, bcd_ss)
            P_phi = P_psi

        n_psi = P_psi.shape[0]
        n_phi = P_phi.shape[0]
        n_test_tot = n_psi + n_phi
        n_trial_tot = trial_space.n_dofs + w_space.n_dofs
        if n_psi < trial_space.n_dofs or n_phi < w_space.n_dofs:
            raise ValueError(
                f"UltraWeakBiharmonicForm requires dim(V_psi)={n_psi} >= dim(U)={trial_space.n_dofs} and "
                f"dim(V_phi)={n_phi} >= dim(W)={w_space.n_dofs}. Use a richer conforming H2 test element."
            )

        from fem.assembly.assembler import assemble_matrix

        G_ll = assemble_matrix(test_space, BiharmonicForm("laplacian"), quad_order=quad_order)
        G_mm = assemble_matrix(test_space, MassForm(), quad_order=quad_order)
        G_ml = _assemble_mass_laplacian_cross(test_space, quad_order=quad_order)

        G_11 = (P_psi @ (G_ll + (1.0 + self.reg) * G_mm) @ P_psi.T).tocsc()
        G_12 = (P_psi @ G_ml @ P_phi.T).tocsc()
        G_22 = (P_phi @ (G_ll + self.reg * G_mm) @ P_phi.T).tocsc()
        G_bih = bmat([[G_11, G_12], [G_12.T, G_22]], format="csc")

        B_u, M_vu = _assemble_cross_laplacian_and_mass(
            test_space, trial_space, quad_order=quad_order, need_mass=(w_space is trial_space)
        )
        if w_space is trial_space:
            B_w = B_u
            M_vw = M_vu
        else:
            B_w, M_vw = _assemble_cross_laplacian_and_mass(test_space, w_space, quad_order=quad_order, need_mass=True)
        assert M_vw is not None

        B_u_r = (P_psi @ B_u).tocsc()
        B_w_r = (P_phi @ B_w).tocsc()
        _validate_coupling_matrix(
            B_u_r, "UltraWeakBiharmonicForm (u-block)", trial_space.element.name, test_space.element.name
        )
        _validate_coupling_matrix(
            B_w_r, "UltraWeakBiharmonicForm (w-block)", w_space.element.name, test_space.element.name
        )
        B_bih = bmat([[B_u_r, -(P_psi @ M_vw)], [None, B_w_r]], format="csc")

        ell_psi_full = np.zeros(n_v, dtype=np.float64)
        ell_phi_full = np.zeros(n_v, dtype=np.float64)
        _assemble_linear_forms_into(
            test_space, linear_forms, ell_phi_full, quad_order=quad_order, context="UltraWeakBiharmonicForm"
        )

        if eff_bc_type == "clamped":
            for cbc in clamped_bcs:
                if cbc.u_val is not None:
                    _assemble_boundary_normal_deriv_load(
                        test_space, ell_psi_full, cbc.u_val, tag=cbc.tag, sign=-1.0, quad_order=quad_order
                    )
                dn_val = getattr(cbc, "dn_val", None)
                if dn_val is not None:
                    _assemble_boundary_value_load(
                        test_space, ell_psi_full, dn_val, tag=cbc.tag, sign=1.0, quad_order=quad_order
                    )
                elif cbc.grad_val is not None:
                    _assemble_boundary_grad_dot_n_load(
                        test_space, ell_psi_full, cbc.u_val, cbc.grad_val, tag=cbc.tag, sign=1.0, quad_order=quad_order
                    )
        else:
            for sbc in ss_bcs:
                u_val = getattr(sbc, "u_val", 0.0)
                if u_val is not None:
                    _assemble_boundary_normal_deriv_load(
                        test_space, ell_psi_full, u_val, tag=sbc.tag, sign=-1.0, quad_order=quad_order
                    )
            for mbc in bm_bcs:
                if mbc.value is not None:
                    _assemble_boundary_normal_deriv_load(
                        test_space, ell_phi_full, mbc.value, tag=mbc.tag, sign=-1.0, quad_order=quad_order
                    )

        ell_r = np.concatenate([P_psi @ ell_psi_full, P_phi @ ell_phi_full])
        K = bmat([[G_bih, B_bih], [B_bih.T, None]], format="csc")
        rhs = np.concatenate([ell_r, np.zeros(n_trial_tot, dtype=np.float64)])
        info = {
            "bc_type": eff_bc_type,
            "n_psi": n_psi,
            "n_phi": n_phi,
            "n_test_free": n_test_tot,
            "n_u": trial_space.n_dofs,
            "n_w": w_space.n_dofs,
            "P_psi": P_psi,
            "P_phi": P_phi,
            "G_r": G_bih,
            "B_r": B_bih,
            "ell_r": ell_r,
        }
        return K, rhs, info

    @staticmethod
    def extract(
        sol: FloatArray, trial_space: FunctionSpace, w_trial_space: FunctionSpace | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Extract `(u_h, w_h)` from a saddle-point solution `sol = solve_linear(K, rhs)`."""
        w_space = trial_space if w_trial_space is None else w_trial_space
        n_u = trial_space.n_dofs
        n_w = w_space.n_dofs
        sol_arr = np.asarray(sol, dtype=np.float64)
        if sol_arr.shape[0] < n_u + n_w:
            raise ValueError(f"Saddle-point solution length {sol_arr.shape[0]} < n_u + n_w ({n_u + n_w}).")
        tail = sol_arr[-(n_u + n_w) :]
        return tail[:n_u], tail[n_u:]

    def solve(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        linear_forms: LinearForm | Sequence[LinearForm] | None = None,
        *,
        bc: BoundaryCondition | Sequence[BoundaryCondition] | None = None,
        w_trial_space: FunctionSpace | None = None,
        quad_order: int | None = None,
        backend: SolverBackend | str = "auto",
        preconditioner: PreconditionerKind | str | None = "auto",
        refine_steps: RefineStepsSpec = "auto",
        check_stability: bool = True,
        stability_tol: float = 1e-8,
    ) -> UltraWeakResult:
        """Assemble and solve the ultra-weak Biharmonic system, returning `(u, w=-Delta u, residual_norm, ...)`."""
        w_space = trial_space if w_trial_space is None else w_trial_space
        K, rhs, info = self.assemble(
            trial_space,
            test_space,
            linear_forms=linear_forms,
            bc=bc,
            w_trial_space=w_trial_space,
            quad_order=quad_order,
        )
        n_tf = info["n_test_free"]
        trial_label = (
            trial_space.element.name
            if w_space is trial_space
            else f"{trial_space.element.name} x {w_space.element.name}"
        )
        sol = _solve_saddle_system(
            K,
            rhs,
            info["B_r"],
            n_tf,
            context="UltraWeakBiharmonicForm",
            trial_name=trial_label,
            test_name=test_space.element.name,
            backend=backend,
            preconditioner=preconditioner,
            refine_steps=refine_steps,
            check_stability=check_stability,
            stability_tol=stability_tol,
        )
        n_u = info["n_u"]
        n_psi = info["n_psi"]
        e_r = sol[:n_tf]
        u_h = sol[n_tf : n_tf + n_u]
        w_h = sol[n_tf + n_u :]
        res_sq = float(e_r @ (info["G_r"] @ e_r))
        e_psi_full = info["P_psi"].T @ e_r[:n_psi]
        e_phi_full = info["P_phi"].T @ e_r[n_psi:]
        return UltraWeakResult(
            u=u_h, w=w_h, residual_norm=float(np.sqrt(max(res_sq, 0.0))), error_rep=e_psi_full, w_error_rep=e_phi_full
        )


# Idiomatic aliases
VeryWeakPoissonForm = UltraWeakPoissonForm
VeryWeakBiharmonicForm = UltraWeakBiharmonicForm
