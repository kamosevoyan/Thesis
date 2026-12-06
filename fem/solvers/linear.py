"""Direct sparse solvers (float64) with block-Cholesky/Ruiz preconditioning, static condensation, and eigensolvers."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import eigsh, splu, spsolve

_VALID_PRECONDITIONERS = (None, "jacobi", "ruiz", "block_cholesky", "block_jacobi", "auto")


def _detect_supernode_blocks(A_csc: csc_matrix, max_block: int = 128) -> list[np.ndarray]:
    """Group columns with identical sparsity patterns (exact vertex/edge/cell supernodes) in O(nnz)."""
    A_sorted = A_csc if A_csc.has_sorted_indices else A_csc.sorted_indices()
    n = A_sorted.shape[0]
    indptr = A_sorted.indptr
    indices = A_sorted.indices
    pattern_map: dict[bytes, list[int]] = {}
    for j in range(n):
        pat = indices[indptr[j] : indptr[j + 1]].tobytes()
        pattern_map.setdefault(pat, []).append(j)
    blocks: list[np.ndarray] = []
    for cols in pattern_map.values():
        for start in range(0, len(cols), max_block):
            blocks.append(np.asarray(cols[start : start + max_block], dtype=np.int64))
    return blocks


def _entity_blocks_from_space(space, n_dofs: int) -> list[np.ndarray]:
    """Build exact `(entity_kind, entity_id)` DOF blocks from a FunctionSpace."""
    groups: dict[tuple[str, int], list[int]] = {}
    n_sp = min(n_dofs, space.n_dofs)
    kinds = space.dof_entity_kind
    eids = space.dof_entity_id
    for i in range(n_sp):
        groups.setdefault((str(kinds[i]), int(eids[i])), []).append(i)
    blocks = [np.asarray(idxs, dtype=np.int64) for idxs in groups.values()]
    for i in range(n_sp, n_dofs):
        blocks.append(np.array([i], dtype=np.int64))
    return blocks


def _is_nearly_symmetric(A_csc: csc_matrix, tol: float = 1e-10) -> bool:
    """Check whether sparse matrix `A_csc` is symmetric within relative infinity-norm `tol`."""
    diff = A_csc - A_csc.T
    if diff.nnz == 0:
        return True
    a_max = float(np.max(np.abs(A_csc.data))) if A_csc.nnz > 0 else 0.0
    if a_max == 0.0:
        return True
    return float(np.max(np.abs(diff.data))) <= tol * a_max


def _ruiz_equilibrate(
    A_csc: csc_matrix, b64: np.ndarray, max_iter: int = 15, tol: float = 1e-6
) -> tuple[csc_matrix, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Iterative Ruiz l_inf equilibration: scales rows/cols so every row and column max-norm approaches 1."""
    n = A_csc.shape[0]
    sym = _is_nearly_symmetric(A_csc)
    d_r = np.ones(n, dtype=np.float64)
    d_c = np.ones(n, dtype=np.float64)
    M = A_csc.copy()

    for _ in range(max_iter):
        M_abs = np.abs(M)
        r_inf = np.asarray(M_abs.max(axis=1).toarray()).ravel()
        r_safe = np.where(r_inf > 0.0, r_inf, 1.0)
        s_r = 1.0 / np.sqrt(r_safe)
        if sym:
            s_c = s_r
            err = float(np.max(np.abs(1.0 - r_safe)))
        else:
            c_inf = np.asarray(M_abs.max(axis=0).toarray()).ravel()
            c_safe = np.where(c_inf > 0.0, c_inf, 1.0)
            s_c = 1.0 / np.sqrt(c_safe)
            err = max(float(np.max(np.abs(1.0 - r_safe))), float(np.max(np.abs(1.0 - c_safe))))
        d_r *= s_r
        d_c *= s_c
        M = (diags(s_r, format="csc") @ M @ diags(s_c, format="csc")).tocsc()
        if err < tol:
            break

    b_work = d_r * b64
    return M, b_work, (lambda y, dc=d_c: dc * y)


def _block_cholesky_precondition(
    A_csc: csc_matrix, b64: np.ndarray, blocks: list[np.ndarray]
) -> tuple[csc_matrix, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Apply block-Cholesky congruence (symmetric) or block-Jacobi left inverse (unsymmetric)."""
    n = A_csc.shape[0]
    sym = _is_nearly_symmetric(A_csc)
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []

    for idx in blocks:
        m = len(idx)
        if m == 1:
            i = int(idx[0])
            d = float(A_csc[i, i])
            rows_l.append(np.array([i], dtype=np.int64))
            cols_l.append(np.array([i], dtype=np.int64))
            if sym:
                vals_l.append(np.array([1.0 / np.sqrt(abs(d)) if abs(d) > 0.0 else 1.0], dtype=np.float64))
            else:
                vals_l.append(np.array([1.0 / d if abs(d) > 0.0 else 1.0], dtype=np.float64))
            continue

        blk = A_csc[idx, :][:, idx].toarray()
        if sym:
            blk = 0.5 * (blk + blk.T)
            try:
                Li = np.linalg.inv(np.linalg.cholesky(blk))
            except np.linalg.LinAlgError:
                vals, vecs = np.linalg.eigh(blk)
                abs_vals = np.abs(vals)
                scale = float(np.max(abs_vals)) if len(abs_vals) > 0 else 0.0
                if scale == 0.0:
                    Li = np.eye(m, dtype=np.float64)
                else:
                    inv_sqrt = np.where(
                        abs_vals > 1e-14 * scale, 1.0 / np.sqrt(np.maximum(abs_vals, 1e-300)), 1.0 / np.sqrt(scale)
                    )
                    Li = (vecs * inv_sqrt[None, :]).T
        else:
            try:
                Li = np.linalg.inv(blk)
            except np.linalg.LinAlgError:
                U, s, Vt = np.linalg.svd(blk)
                scale = float(s[0]) if len(s) > 0 else 0.0
                if scale == 0.0:
                    Li = np.eye(m, dtype=np.float64)
                else:
                    s_inv = np.where(s > 1e-14 * scale, 1.0 / np.maximum(s, 1e-300), 1.0 / scale)
                    Li = (Vt.T * s_inv[None, :]) @ U.T

        rr, cc = np.meshgrid(idx, idx, indexing="ij")
        rows_l.append(rr.ravel())
        cols_l.append(cc.ravel())
        vals_l.append(Li.ravel())

    P_mat = csc_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, n), dtype=np.float64
    )
    if sym:
        A_work = (P_mat @ A_csc @ P_mat.T).tocsc()
        b_work = P_mat @ b64
        return A_work, b_work, (lambda y, Pt=P_mat.T: Pt @ y)
    A_work = (P_mat @ A_csc).tocsc()
    b_work = P_mat @ b64
    return A_work, b_work, (lambda y: y)


def precondition_system(
    A: csc_matrix, b: np.ndarray, preconditioner: str | None = "block_cholesky", *, space=None
) -> tuple[csc_matrix, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Precondition `(A, b)` returning `(A_pre, b_pre, recover_fn)` where `x = recover_fn(y)`.

    Supported preconditioners:
    - ``None``: no scaling.
    - ``"jacobi"``: symmetric diagonal scaling ``D A D`` with ``D_ii = |A_ii|^{-1/2}``.
    - ``"ruiz"``: iterative Ruiz l_inf row/column equilibration.
    - ``"block_cholesky"`` (alias ``"block_jacobi"``): entity-block Cholesky congruence
      ``L^{-1} A L^{-T}`` using ``space`` entity blocks or automatic O(nnz) supernode blocks.
    - ``"auto"``: selects ``"block_cholesky"`` when multi-DOF supernode blocks exist, else ``"jacobi"``.
    """
    if preconditioner not in _VALID_PRECONDITIONERS:
        raise ValueError(f"Unknown preconditioner '{preconditioner}'. Use one of {_VALID_PRECONDITIONERS}.")
    A_csc = A.tocsc().astype(np.float64, copy=False)
    b64 = np.asarray(b, dtype=np.float64)

    if preconditioner is None:
        return A_csc, b64, (lambda y: y)

    if preconditioner == "jacobi":
        diag = np.abs(A_csc.diagonal())
        d_inv_sqrt = np.ones_like(diag)
        pos = diag > 0.0
        d_inv_sqrt[pos] = 1.0 / np.sqrt(diag[pos])
        D = diags(d_inv_sqrt, format="csc")
        return (D @ A_csc @ D).tocsc(), D @ b64, (lambda y, d=d_inv_sqrt: d * y)

    if preconditioner == "ruiz":
        return _ruiz_equilibrate(A_csc, b64)

    blocks = (
        _entity_blocks_from_space(space, A_csc.shape[0])
        if (space is not None and A_csc.shape[0] == space.n_dofs)
        else _detect_supernode_blocks(A_csc)
    )
    if preconditioner == "auto":
        has_multi = any(len(bl) > 1 for bl in blocks)
        if not has_multi:
            return precondition_system(A_csc, b64, preconditioner="jacobi")
    return _block_cholesky_precondition(A_csc, b64, blocks)


def static_condense_system(
    A: csc_matrix, b: np.ndarray, space
) -> tuple[csc_matrix, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Eliminate strictly cell-interior DOFs via exact element-level Schur complement.

    Reduces `(A, b)` onto the skeleton DOFs (vertices, edges, faces) by inverting each
    decoupled cell-interior block `A_{I_c, I_c}` locally:
        S = A_ee - sum_c A_{e, I_c} A_{I_c, I_c}^{-1} A_{I_c, e},
        b_s = b_e - sum_c A_{e, I_c} A_{I_c, I_c}^{-1} b_{I_c}.
    Returns `(S, b_s, recover_fn)` where `u_full = recover_fn(u_s)` restores all DOFs.
    """
    A_csc = A.tocsc().astype(np.float64, copy=False)
    b64 = np.asarray(b, dtype=np.float64)
    n = A_csc.shape[0]
    if space.element.dof_layout.discontinuous or n != space.n_dofs:
        return A_csc, b64, (lambda u: u)

    kinds = space.dof_entity_kind
    eids = space.dof_entity_id
    is_int = np.array([k == "cell" for k in kinds], dtype=bool)
    if not np.any(is_int):
        return A_csc, b64, (lambda u: u)

    ext_dofs = np.where(~is_int)[0]
    n_ext = len(ext_dofs)
    g2ext = np.full(n, -1, dtype=np.int64)
    g2ext[ext_dofs] = np.arange(n_ext, dtype=np.int64)

    # Group interior DOFs by cell id
    cell_int_map: dict[int, list[int]] = {}
    for g_i in np.where(is_int)[0]:
        cell_int_map.setdefault(int(eids[g_i]), []).append(int(g_i))

    A_csr = A_csc.tocsr()
    A_ee = A_csc[ext_dofs, :][:, ext_dofs].tocsc()
    b_cond = b64[ext_dofs].copy()

    # Verify interior blocks are decoupled across cells and accumulate local Schur updates
    schur_rows: list[np.ndarray] = []
    schur_cols: list[np.ndarray] = []
    schur_vals: list[np.ndarray] = []
    recovery_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for cid in sorted(cell_int_map.keys()):
        ic = np.asarray(cell_int_map[cid], dtype=np.int64)
        # Find exterior DOFs coupled to ic via rows and cols of A
        col_nbrs = A_csc[:, ic].indices
        row_nbrs = A_csr[ic, :].indices
        all_nbrs = np.unique(np.concatenate([col_nbrs, row_nbrs]))
        ic_set = set(ic.tolist())
        # If an interior DOF couples to another cell's interior DOF, bail out cleanly without condensation
        if any(is_int[int(d)] and int(d) not in ic_set for d in all_nbrs):
            return A_csc, b64, (lambda u: u)
        ec_global = all_nbrs[~is_int[all_nbrs]]
        ec_loc = g2ext[ec_global]

        A_ii = A_csc[ic, :][:, ic].toarray()
        b_i = b64[ic]
        if len(ec_global) == 0:
            y_c = np.linalg.solve(A_ii, b_i)
            recovery_records.append((ic, ec_loc, y_c, np.zeros((len(ic), 0), dtype=np.float64)))
            continue

        A_ie = A_csc[ic, :][:, ec_global].toarray()
        A_ei = A_csc[ec_global, :][:, ic].toarray()
        # Solve A_ii [X_c, y_c] = [A_ie, b_i] together via one LU factorization
        rhs_blk = np.column_stack([A_ie, b_i])
        sol_blk = np.linalg.solve(A_ii, rhs_blk)
        X_c = sol_blk[:, :-1]
        y_c = sol_blk[:, -1]

        delta_S = -(A_ei @ X_c)
        b_cond[ec_loc] -= A_ei @ y_c
        rr, cc = np.meshgrid(ec_loc, ec_loc, indexing="ij")
        schur_rows.append(rr.ravel())
        schur_cols.append(cc.ravel())
        schur_vals.append(delta_S.ravel())
        recovery_records.append((ic, ec_loc, y_c, X_c))

    if schur_vals:
        S_delta = csc_matrix(
            (np.concatenate(schur_vals), (np.concatenate(schur_rows), np.concatenate(schur_cols))),
            shape=(n_ext, n_ext),
            dtype=np.float64,
        )
        A_cond = (A_ee + S_delta).tocsc()
    else:
        A_cond = A_ee

    def _recover(u_ext: np.ndarray) -> np.ndarray:
        u_full = np.empty(n, dtype=np.float64)
        u_full[ext_dofs] = u_ext
        for ic_arr, ec_arr, y_c_arr, X_c_arr in recovery_records:
            if len(ec_arr) == 0:
                u_full[ic_arr] = y_c_arr
            else:
                u_full[ic_arr] = y_c_arr - X_c_arr @ u_ext[ec_arr]
        return u_full

    return A_cond, b_cond, _recover


def _factor_and_solve(A_work: csc_matrix, b_work: np.ndarray, backend: str, max_refine: int) -> np.ndarray:
    """Factorize `A_work`, solve `A_work y = b_work`, and optionally apply iterative refinement."""
    b_norm = float(np.linalg.norm(b_work))
    a_inf = float(np.max(np.abs(A_work.data))) if A_work.nnz > 0 else 0.0

    def _refine(y0: np.ndarray, solve_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        if max_refine <= 0 or b_norm == 0.0:
            return y0
        y = y0
        r = b_work - A_work @ y
        r_norm = float(np.linalg.norm(r))
        tol = 1e-13 * (b_norm + a_inf * float(np.linalg.norm(y)))
        for _ in range(max_refine):
            if r_norm <= tol or not np.isfinite(r_norm):
                break
            dy = solve_fn(r)
            if not np.all(np.isfinite(dy)):
                break
            y_new = y + dy
            r_new = b_work - A_work @ y_new
            r_new_norm = float(np.linalg.norm(r_new))
            if r_new_norm < r_norm:
                y = y_new
                r = r_new
                r_norm = r_new_norm
            else:
                break
        return y

    if backend == "auto":
        try:
            import pypardiso

            A_csr = A_work.tocsr()
            solver = pypardiso.PyPardisoSolver()
            try:
                y = solver.solve(A_csr, b_work)
                y = _refine(y, lambda rhs: solver.solve(A_csr, rhs))
            finally:
                solver.free_memory(everything=True)
            return y
        except ImportError:
            backend = "scipy"

    if backend == "scipy":
        if max_refine > 0:
            try:
                lu = splu(A_work)
                y = lu.solve(b_work)
                return _refine(y, lu.solve)
            except RuntimeError:
                return spsolve(A_work, b_work)
        return spsolve(A_work, b_work)

    if backend == "pardiso":
        import pypardiso

        A_csr = A_work.tocsr()
        solver = pypardiso.PyPardisoSolver()
        try:
            y = solver.solve(A_csr, b_work)
            y = _refine(y, lambda rhs: solver.solve(A_csr, rhs))
        finally:
            solver.free_memory(everything=True)
        return y

    if backend == "dense":
        A_d = A_work.toarray()
        if max_refine > 0:
            lu_piv = lu_factor(A_d)
            y = lu_solve(lu_piv, b_work)
            return _refine(y, lambda rhs: lu_solve(lu_piv, rhs))
        return np.linalg.solve(A_d, b_work)

    raise ValueError(f"Unknown solver backend '{backend}'.")


def solve_linear(
    A: csc_matrix,
    b: np.ndarray,
    backend: str = "auto",
    preconditioner: str | None = None,
    *,
    space=None,
    static_condensation: bool = False,
    refine_steps: int | str = "auto",
) -> np.ndarray:
    """Solve linear system A x = b in float64.

    Parameters
    ----------
    A : scipy.sparse.spmatrix
        Square sparse system matrix.
    b : np.ndarray
        Right-hand-side vector matching ``A.shape[0]``.
    backend : {"auto", "scipy", "pardiso", "dense"}
        Direct solver backend.
    preconditioner : {None, "jacobi", "ruiz", "block_cholesky", "block_jacobi", "auto"}
        Optional preconditioning / equilibration. ``"block_cholesky"`` (and ``"auto"``)
        uses entity blocks from ``space`` or automatic O(nnz) supernode blocks, eliminating
        the mixed-derivative and curved-BC conditioning blowup of high-order C1/C2 elements.
    space : FunctionSpace, optional
        Optional function space providing exact vertex/edge/cell DOF grouping for
        ``"block_cholesky"`` and required when ``static_condensation=True``.
    static_condensation : bool, default False
        If True, locally eliminates strictly interior cell DOFs via exact element-level
        Schur complements before preconditioning and solving, then recovers them exactly.
    refine_steps : int or "auto", default "auto"
        Maximum iterative refinement steps reusing the sparse LU factorization.
        ``"auto"`` performs up to 3 steps only when the relative residual exceeds ``1e-13``.
    """
    A_csc = A.tocsc().astype(np.float64, copy=False)
    if A_csc.ndim != 2 or A_csc.shape[0] != A_csc.shape[1]:
        raise ValueError(f"solve_linear requires a square 2D matrix A, got shape {A_csc.shape}.")
    if A_csc.shape[0] == 0:
        raise ValueError("solve_linear cannot solve an empty 0x0 linear system.")
    b64 = np.asarray(b, dtype=np.float64)
    if b64.ndim != 1 or b64.shape[0] != A_csc.shape[0]:
        raise ValueError(f"RHS vector b has shape {b64.shape}, expected ({A_csc.shape[0]},) matching A.")
    if not np.all(np.isfinite(b64)):
        raise ValueError("RHS vector b contains NaN or Inf values.")

    if refine_steps == "auto":
        max_refine = 3
    elif isinstance(refine_steps, bool) or not isinstance(refine_steps, (int, np.integer)) or int(refine_steps) < 0:
        raise ValueError(f"refine_steps must be 'auto' or an integer >= 0, got {refine_steps!r}.")
    else:
        max_refine = int(refine_steps)

    if static_condensation:
        if space is None:
            raise ValueError("static_condensation=True requires passing `space=V` to solve_linear.")
        A_cur, b_cur, recover_cond = static_condense_system(A_csc, b64, space)
    else:
        A_cur, b_cur, recover_cond = A_csc, b64, (lambda u: u)

    A_work, b_work, recover_pre = precondition_system(
        A_cur, b_cur, preconditioner=preconditioner, space=None if static_condensation else space
    )

    y = _factor_and_solve(A_work, b_work, backend=backend, max_refine=max_refine)
    sol_cur = recover_pre(y)
    sol = recover_cond(sol_cur)

    if not np.all(np.isfinite(sol)):
        raise np.linalg.LinAlgError(
            "Linear solve produced non-finite values (NaN/Inf); matrix A may be singular or missing boundary conditions."
        )
    return sol


def solve_eigenproblem(
    A: csc_matrix, M: csc_matrix, bc_dofs: np.ndarray | None = None, k: int = 6, sigma: float = 0.0, bc=None
) -> tuple[np.ndarray, np.ndarray]:
    """Solve generalized eigenproblem A u = lambda M u with general weak, periodic, and essential BCs.

    Supports any single BC object, `CompositeBC`, or list/tuple of BCs (weak Robin / Nitsche /
    PlateRobin terms, `PeriodicBC` prolongation `P`, and strong rotated/restricted constraints `Q`).
    """
    if isinstance(bc, (list, tuple)):
        if len(bc) == 0:
            bc = None
        else:
            from fem.bc.conditions import CompositeBC

            bc = CompositeBC(bc[0].space, bc)

    A_work = A.tocsc()
    M_work = M.tocsc()
    if A_work.ndim != 2 or A_work.shape[0] != A_work.shape[1] or A_work.shape != M_work.shape:
        raise ValueError(
            f"solve_eigenproblem requires square matching matrices A and M, got {A_work.shape} and {M_work.shape}."
        )
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"solve_eigenproblem requires integer k >= 1, got {k!r}.")
    k = int(k)

    if bc is not None and hasattr(bc, "apply_matrix"):
        A_work = bc.apply_matrix(A_work)

    P = None
    if bc is not None and hasattr(bc, "build_prolongation"):
        P = bc.build_prolongation()[0]
        if P is not None:
            if bc_dofs is not None and len(bc_dofs) > 0:
                raise ValueError(
                    "Cannot mix raw full-space bc_dofs with PeriodicBC; wrap essential BCs in CompositeBC."
                )
            A_work = (P.T @ A_work @ P).tocsc()
            M_work = (P.T @ M_work @ P).tocsc()

    n_cur = A_work.shape[0]
    Q = None
    bc_mask = np.zeros(n_cur, dtype=bool)
    if bc is not None and hasattr(bc, "build_constraint_transform"):
        Q, bc_from_obj, _ = bc.build_constraint_transform()
        if len(bc_from_obj) > 0:
            bc_mask[np.asarray(bc_from_obj, dtype=np.int64)] = True
    if bc_dofs is not None and len(bc_dofs) > 0:
        bc_mask[np.asarray(bc_dofs, dtype=np.int64)] = True

    free = np.where(~bc_mask)[0]
    if len(free) == 0:
        raise ValueError("No interior DOFs remain after applying boundary conditions.")
    if k > len(free):
        raise ValueError(f"Requested k={k} eigenvalues, but only {len(free)} free DOFs remain after BCs.")

    if Q is not None:
        A_work = (Q @ A_work @ Q.T).tocsc()
        M_work = (Q @ M_work @ Q.T).tocsc()
    A_ff = A_work[free, :][:, free]
    M_ff = M_work[free, :][:, free]
    n_free = len(free)

    if k >= n_free - 1:
        evals, evecs_f = eigh(A_ff.toarray(), M_ff.toarray())
        order = np.argsort(evals)[:k]
        evals = evals[order]
        evecs_f = evecs_f[:, order].T
    else:
        evals, evecs_f = eigsh(A_ff, k=k, M=M_ff, sigma=sigma, which="LM")
        order = np.argsort(evals)
        evals = evals[order]
        evecs_f = evecs_f[:, order].T

    evecs = np.zeros((len(evals), n_cur), dtype=np.float64)
    evecs[:, free] = evecs_f
    if Q is not None:
        evecs = (Q.T @ evecs.T).T
    if P is not None:
        evecs = (P @ evecs.T).T
    return evals, evecs
