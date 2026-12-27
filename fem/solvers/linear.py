"""Direct sparse solvers (float64) with block-Cholesky/Ruiz preconditioning, static condensation, and eigensolvers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import eigsh, splu, spsolve

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from fem.bc.conditions import BoundaryCondition
    from fem.space.function_space import FunctionSpace
    from fem.typing import FloatArray, IntArray, PreconditionerKind, RefineStepsSpec, SolverBackend

_VALID_PRECONDITIONERS = (None, "jacobi", "ruiz", "block_cholesky", "block_jacobi", "auto")


def _create_pardiso_solver(mtype: int = 11) -> Any:
    """Instantiate `PyPardisoSolver` and cache resolved `PYPARDISO_MKL_RT` path to avoid repeated glob scans."""
    import pypardiso

    solver = pypardiso.PyPardisoSolver(mtype=mtype)
    if "PYPARDISO_MKL_RT" not in os.environ:
        mkl_name = getattr(getattr(solver, "libmkl", None), "_name", None)
        if isinstance(mkl_name, str) and mkl_name:
            os.environ["PYPARDISO_MKL_RT"] = mkl_name
    return solver


def _detect_supernode_blocks(A_csc: csc_matrix, max_block: int = 128) -> list[IntArray]:
    """Group columns with identical sparsity patterns (exact vertex/edge/cell supernodes) in O(nnz)."""
    A_sorted = A_csc if A_csc.has_sorted_indices else A_csc.sorted_indices()
    n = A_sorted.shape[0]
    indptr = A_sorted.indptr
    indices = A_sorted.indices
    pattern_map: dict[bytes, list[int]] = {}
    for j in range(n):
        pat = indices[indptr[j] : indptr[j + 1]].tobytes()
        pattern_map.setdefault(pat, []).append(j)
    blocks: list[IntArray] = []
    for cols in pattern_map.values():
        for start in range(0, len(cols), max_block):
            blocks.append(np.asarray(cols[start : start + max_block], dtype=np.int64))
    return blocks


def _entity_blocks_from_space(space: FunctionSpace, n_dofs: int) -> list[IntArray]:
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


def _ruiz_equilibrate_ops(
    A_csc: csc_matrix, max_iter: int = 15, tol: float = 1e-6
) -> tuple[csc_matrix, Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]:
    """Iterative Ruiz l_inf equilibration returning `(A_pre, scale_rhs_fn, recover_fn)`."""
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

    def _scale_rhs(b: FloatArray) -> FloatArray:
        return d_r * b

    def _recover(y: FloatArray) -> FloatArray:
        return d_c * y

    return M, _scale_rhs, _recover


def _ruiz_equilibrate(
    A_csc: csc_matrix, b64: FloatArray, max_iter: int = 15, tol: float = 1e-6
) -> tuple[csc_matrix, FloatArray, Callable[[FloatArray], FloatArray]]:
    """Iterative Ruiz l_inf equilibration: scales rows/cols so every row and column max-norm approaches 1."""
    M, scale_rhs, recover = _ruiz_equilibrate_ops(A_csc, max_iter=max_iter, tol=tol)
    return M, scale_rhs(b64), recover


def _extract_diagonal_blocks_csc(A_csc: csc_matrix, size_groups: list[tuple[int, IntArray]]) -> list[FloatArray]:
    """Extract dense `(k_m, m, m)` diagonal blocks for grouped multi-DOF blocks in a single O(nnz) pass."""
    n = A_csc.shape[0]
    block_of = np.full(n, -1, dtype=np.int32)
    pos_of = np.empty(n, dtype=np.int32)

    offsets: list[int] = []
    offset = 0
    total_dofs = 0
    for m, idx_mat in size_groups:
        k_m = idx_mat.shape[0]
        offsets.append(offset)
        block_of[idx_mat] = np.arange(offset, offset + k_m, dtype=np.int32)[:, None]
        pos_of[idx_mat] = np.arange(m, dtype=np.int32)[None, :]
        offset += k_m
        total_dofs += k_m * m

    # Defensive fallback if blocks overlap or contain duplicate indices
    if int(np.count_nonzero(block_of >= 0)) != total_dofs:
        A_csr = A_csc.tocsr()
        out_blocks: list[np.ndarray] = []
        for m, idx_mat in size_groups:
            k_m = idx_mat.shape[0]
            B = np.zeros((k_m, m, m), dtype=np.float64)
            for b in range(k_m):
                idx = idx_mat[b]
                B[b] = A_csr[idx, :].tocsc()[:, idx].toarray()
            out_blocks.append(B)
        return out_blocks

    # Single O(nnz) scan over CSC nonzeros: keep entries whose row and column share the same block
    col_counts = np.diff(A_csc.indptr)
    b_c = np.repeat(block_of, col_counts)
    row_nz = A_csc.indices
    b_r = block_of[row_nz]
    hit = (b_c >= 0) & (b_r == b_c)

    hit_b = b_c[hit]
    hit_rloc = pos_of[row_nz[hit]]
    hit_cloc = np.repeat(pos_of, col_counts)[hit]
    hit_v = A_csc.data[hit]

    n_groups = len(size_groups)
    if n_groups == 1:
        m, idx_mat = size_groups[0]
        B = np.zeros((idx_mat.shape[0], m, m), dtype=np.float64)
        B[hit_b, hit_rloc, hit_cloc] = hit_v
        return [B]

    if n_groups <= 8:
        out_blocks = []
        for (m, idx_mat), off in zip(size_groups, offsets):
            k_m = idx_mat.shape[0]
            B = np.zeros((k_m, m, m), dtype=np.float64)
            gmask = (hit_b >= off) & (hit_b < off + k_m)
            B[hit_b[gmask] - off, hit_rloc[gmask], hit_cloc[gmask]] = hit_v[gmask]
            out_blocks.append(B)
        return out_blocks

    # Many distinct block sizes: sort hits once by block id and slice each group in O(1)
    order = np.argsort(hit_b, kind="mergesort")
    hit_b_s = hit_b[order]
    hit_rloc_s = hit_rloc[order]
    hit_cloc_s = hit_cloc[order]
    hit_v_s = hit_v[order]
    bounds = np.searchsorted(hit_b_s, offsets + [offset], side="left")
    out_blocks = []
    for g, ((m, idx_mat), off) in enumerate(zip(size_groups, offsets)):
        k_m = idx_mat.shape[0]
        B = np.zeros((k_m, m, m), dtype=np.float64)
        s0, s1 = int(bounds[g]), int(bounds[g + 1])
        if s1 > s0:
            B[hit_b_s[s0:s1] - off, hit_rloc_s[s0:s1], hit_cloc_s[s0:s1]] = hit_v_s[s0:s1]
        out_blocks.append(B)
    return out_blocks


def _invert_sym_block_batch(B: np.ndarray) -> tuple[np.ndarray, bool]:
    """Compute batched Cholesky inverses `L^{-1}` for symmetric blocks `(k, m, m)` with `eigh` fallback."""
    k, m, _ = B.shape
    diag = np.diagonal(B, axis1=-2, axis2=-1)
    pos_diag = np.all(diag > 0.0, axis=1)

    if bool(np.all(pos_diag)):
        try:
            L = np.linalg.cholesky(B)
            return np.linalg.inv(L), True
        except np.linalg.LinAlgError:
            pass

    Li = np.empty_like(B)
    bad_indices: list[int] = np.flatnonzero(~pos_diag).tolist()
    cand = np.flatnonzero(pos_diag)

    # Try batched Cholesky in fixed chunks so isolated non-SPD blocks don't slow down SPD blocks
    chunk = 64
    for start in range(0, len(cand), chunk):
        sub = cand[start : start + chunk]
        try:
            Li[sub] = np.linalg.inv(np.linalg.cholesky(B[sub]))
        except np.linalg.LinAlgError:
            for t in sub:
                ti = int(t)
                try:
                    Li[ti] = np.linalg.inv(np.linalg.cholesky(B[ti]))
                except np.linalg.LinAlgError:
                    bad_indices.append(ti)

    if bad_indices:
        bad = np.asarray(bad_indices, dtype=np.int64)
        vals, vecs = np.linalg.eigh(B[bad])
        abs_vals = np.abs(vals)
        scale = np.max(abs_vals, axis=1)
        safe_scale = np.where(scale > 0.0, scale, 1.0)
        inv_sqrt = np.where(
            abs_vals > 1e-14 * scale[:, None],
            1.0 / np.sqrt(np.maximum(abs_vals, 1e-300)),
            1.0 / np.sqrt(safe_scale)[:, None],
        )
        Li_bad = np.swapaxes(vecs * inv_sqrt[:, None, :], -1, -2)
        zero_mask = scale == 0.0
        if np.any(zero_mask):
            Li_bad[zero_mask] = np.eye(m, dtype=np.float64)
        Li[bad] = Li_bad
        return Li, False

    return Li, True


def _invert_nonsym_block_batch(B: np.ndarray) -> np.ndarray:
    """Compute batched inverses for general blocks `(k, m, m)` with batched SVD fallback."""
    try:
        return np.linalg.inv(B)
    except np.linalg.LinAlgError:
        pass

    k, m, _ = B.shape
    Li = np.empty_like(B)
    bad_indices: list[int] = []
    chunk = 64
    for start in range(0, k, chunk):
        stop = min(start + chunk, k)
        try:
            Li[start:stop] = np.linalg.inv(B[start:stop])
        except np.linalg.LinAlgError:
            for ti in range(start, stop):
                try:
                    Li[ti] = np.linalg.inv(B[ti])
                except np.linalg.LinAlgError:
                    bad_indices.append(ti)

    if bad_indices:
        bad = np.asarray(bad_indices, dtype=np.int64)
        U, s, Vt = np.linalg.svd(B[bad])
        scale = s[:, 0]
        safe_scale = np.where(scale > 0.0, scale, 1.0)
        s_inv = np.where(s > 1e-14 * scale[:, None], 1.0 / np.maximum(s, 1e-300), 1.0 / safe_scale[:, None])
        Li_bad = (np.swapaxes(Vt, -1, -2) * s_inv[:, None, :]) @ np.swapaxes(U, -1, -2)
        zero_mask = scale == 0.0
        if np.any(zero_mask):
            Li_bad[zero_mask] = np.eye(m, dtype=np.float64)
        Li[bad] = Li_bad

    return Li


def _block_cholesky_precondition_ops(
    A_csc: csc_matrix, blocks: list[IntArray]
) -> tuple[csc_matrix, Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]:
    """Build block-Cholesky congruence (symmetric) or block-Jacobi left inverse (unsymmetric) operators."""
    if not A_csc.has_canonical_format:
        A_csc = A_csc.copy()
        A_csc.sum_duplicates()

    n = A_csc.shape[0]
    sym = _is_nearly_symmetric(A_csc)
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []

    single_list: list[int] = []
    groups_map: dict[int, list[np.ndarray]] = {}
    for idx in blocks:
        idx_arr = np.asarray(idx, dtype=np.int64)
        m = idx_arr.size
        if m == 0:
            continue
        if m == 1:
            i = int(idx_arr[0])
            single_list.append(i + n if i < 0 else i)
        else:
            if int(np.min(idx_arr)) < 0:
                idx_arr = np.where(idx_arr < 0, idx_arr + n, idx_arr)
            groups_map.setdefault(m, []).append(idx_arr)

    if single_list:
        single_idx = np.asarray(single_list, dtype=np.int64)
        d = A_csc.diagonal()[single_idx]
        abs_d = np.abs(d)
        nonzero = abs_d > 0.0
        if sym:
            v = np.where(nonzero, 1.0 / np.sqrt(np.where(nonzero, abs_d, 1.0)), 1.0)
        else:
            v = np.where(nonzero, 1.0 / np.where(nonzero, d, 1.0), 1.0)
        rows_l.append(single_idx)
        cols_l.append(single_idx)
        vals_l.append(v)

    if groups_map:
        size_groups = [(m, np.vstack(blks)) for m, blks in groups_map.items()]
        dense_batches = _extract_diagonal_blocks_csc(A_csc, size_groups)

        for (m, idx_mat), B in zip(size_groups, dense_batches):
            k_m = idx_mat.shape[0]
            if sym:
                B = 0.5 * (B + np.swapaxes(B, -1, -2))
                Li, is_lower = _invert_sym_block_batch(B)
            else:
                Li = _invert_nonsym_block_batch(B)
                is_lower = False

            if is_lower:
                tril_r, tril_c = np.tril_indices(m)
                rr = idx_mat[:, tril_r].ravel()
                cc = idx_mat[:, tril_c].ravel()
                vv = Li[:, tril_r, tril_c].ravel()
            else:
                rr = np.broadcast_to(idx_mat[:, :, None], (k_m, m, m)).ravel()
                cc = np.broadcast_to(idx_mat[:, None, :], (k_m, m, m)).ravel()
                vv = Li.ravel()

            nz = vv != 0.0
            if not bool(np.all(nz)):
                rr = rr[nz]
                cc = cc[nz]
                vv = vv[nz]
            rows_l.append(rr)
            cols_l.append(cc)
            vals_l.append(vv)

    if rows_l:
        P_mat = csc_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, n), dtype=np.float64
        )
    else:
        P_mat = csc_matrix((n, n), dtype=np.float64)

    if sym:
        P_t = P_mat.T
        A_work = (P_mat @ A_csc @ P_t.tocsc()).tocsc()

        def _scale_sym(b: FloatArray) -> FloatArray:
            return P_mat @ b

        def _recover_sym(y: FloatArray) -> FloatArray:
            return P_t @ y

        return A_work, _scale_sym, _recover_sym
    A_work = (P_mat @ A_csc).tocsc()

    def _scale_nonsym(b: FloatArray) -> FloatArray:
        return P_mat @ b

    def _recover_id(y: FloatArray) -> FloatArray:
        return y

    return A_work, _scale_nonsym, _recover_id


def _block_cholesky_precondition(
    A_csc: csc_matrix, b64: FloatArray, blocks: list[IntArray]
) -> tuple[csc_matrix, FloatArray, Callable[[FloatArray], FloatArray]]:
    """Apply block-Cholesky congruence (symmetric) or block-Jacobi left inverse (unsymmetric)."""
    A_work, scale_rhs, recover = _block_cholesky_precondition_ops(A_csc, blocks)
    return A_work, scale_rhs(b64), recover


def _build_preconditioner_ops(
    A_csc: csc_matrix,
    preconditioner: PreconditionerKind | str | None = "block_cholesky",
    *,
    space: FunctionSpace | None = None,
) -> tuple[csc_matrix, Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]:
    """Build reusable preconditioning operators `(A_pre, scale_rhs_fn, recover_fn)` for `A_csc`."""
    if preconditioner not in _VALID_PRECONDITIONERS:
        raise ValueError(f"Unknown preconditioner '{preconditioner}'. Use one of {_VALID_PRECONDITIONERS}.")

    if preconditioner is None:
        return A_csc, (lambda b: b), (lambda y: y)

    if preconditioner == "jacobi":
        diag = np.abs(A_csc.diagonal())
        d_inv_sqrt = np.ones_like(diag)
        pos = diag > 0.0
        d_inv_sqrt[pos] = 1.0 / np.sqrt(diag[pos])
        D = diags(d_inv_sqrt, format="csc")

        def _scale_jac(b: FloatArray) -> FloatArray:
            return d_inv_sqrt * b

        return (D @ A_csc @ D).tocsc(), _scale_jac, _scale_jac

    if preconditioner == "ruiz":
        return _ruiz_equilibrate_ops(A_csc)

    blocks = (
        _entity_blocks_from_space(space, A_csc.shape[0])
        if (space is not None and A_csc.shape[0] == space.n_dofs)
        else _detect_supernode_blocks(A_csc)
    )
    if preconditioner == "auto":
        has_multi = any(len(bl) > 1 for bl in blocks)
        if not has_multi:
            return _build_preconditioner_ops(A_csc, preconditioner="jacobi")
    return _block_cholesky_precondition_ops(A_csc, blocks)


def precondition_system(
    A: csc_matrix,
    b: FloatArray,
    preconditioner: PreconditionerKind | str | None = "block_cholesky",
    *,
    space: FunctionSpace | None = None,
) -> tuple[csc_matrix, FloatArray, Callable[[FloatArray], FloatArray]]:
    """Precondition `(A, b)` returning `(A_pre, b_pre, recover_fn)` where `x = recover_fn(y)`.

    Supported preconditioners:
    - ``None``: no scaling.
    - ``"jacobi"``: symmetric diagonal scaling ``D A D`` with ``D_ii = |A_ii|^{-1/2}``.
    - ``"ruiz"``: iterative Ruiz l_inf row/column equilibration.
    - ``"block_cholesky"`` (alias ``"block_jacobi"``): entity-block Cholesky congruence
      ``L^{-1} A L^{-T}`` using ``space`` entity blocks or automatic O(nnz) supernode blocks.
    - ``"auto"``: selects ``"block_cholesky"`` when multi-DOF supernode blocks exist, else ``"jacobi"``.
    """
    A_csc = A.tocsc().astype(np.float64, copy=False)
    b64 = np.asarray(b, dtype=np.float64)
    A_pre, scale_rhs, recover = _build_preconditioner_ops(A_csc, preconditioner=preconditioner, space=space)
    return A_pre, scale_rhs(b64), recover


def static_condense_system(
    A: csc_matrix, b: FloatArray, space: FunctionSpace
) -> tuple[csc_matrix, FloatArray, Callable[[FloatArray], FloatArray]]:
    """Eliminate strictly cell-interior DOFs via exact element-level Schur complement.

    Reduces `(A, b)` onto the skeleton DOFs (vertices, edges, faces) by inverting each
    decoupled cell-interior block `A_{I_c, I_c}` locally:
        S = A_ee - sum_c A_{e, I_c} A_{I_c, I_c}^{-1} A_{I_c, e},
        b_s = b_e - sum_c A_{e, I_c} A_{I_c, I_c}^{-1} b_{I_c}.
    Returns `(S, b_s, recover_fn)` where `u_full = recover_fn(u_s)` restores all DOFs.
    """
    A_csc = A.tocsc().astype(np.float64, copy=False)
    if not A_csc.has_canonical_format:
        A_csc = A_csc.copy()
        A_csc.sum_duplicates()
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
    cell_of_dof = np.full(n, -1, dtype=np.int64)
    for g_i in np.where(is_int)[0]:
        cid = int(eids[g_i])
        cell_int_map.setdefault(cid, []).append(int(g_i))
        cell_of_dof[g_i] = cid

    A_csr = A_csc.tocsr()
    A_ee = A_csr[ext_dofs, :].tocsc()[:, ext_dofs]
    b_cond = b64[ext_dofs].copy()

    csr_indptr = A_csr.indptr
    csr_indices = A_csr.indices
    csr_data = A_csr.data
    csc_indptr = A_csc.indptr
    csc_indices = A_csc.indices
    csc_data = A_csc.data

    work_int = np.full(n, -1, dtype=np.int64)
    work_ext = np.full(n, -1, dtype=np.int64)

    # Verify interior blocks are decoupled across cells and accumulate local Schur updates in O(nnz)
    schur_rows: list[np.ndarray] = []
    schur_cols: list[np.ndarray] = []
    schur_vals: list[np.ndarray] = []
    recovery_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for cid in sorted(cell_int_map.keys()):
        ic = np.asarray(cell_int_map[cid], dtype=np.int64)
        n_i = len(ic)

        # Direct O(nnz_cell) lookup into CSR rows ic and CSC cols ic (no sparse slicing)
        row_slices = [(int(csr_indptr[r]), int(csr_indptr[r + 1])) for r in ic]
        col_slices = [(int(csc_indptr[c]), int(csc_indptr[c + 1])) for c in ic]
        row_nbrs = np.concatenate([csr_indices[s:e] for s, e in row_slices])
        col_nbrs = np.concatenate([csc_indices[s:e] for s, e in col_slices])
        all_nbrs = np.concatenate([col_nbrs, row_nbrs])

        # If an interior DOF couples to another cell's interior DOF, bail out cleanly without condensation
        nbr_is_int = is_int[all_nbrs]
        if np.any(nbr_is_int & (cell_of_dof[all_nbrs] != cid)):
            return A_csc, b64, (lambda u: u)

        ec_global = np.unique(all_nbrs[~nbr_is_int])
        n_e = len(ec_global)
        ec_loc = g2ext[ec_global]

        work_int[ic] = np.arange(n_i, dtype=np.int64)
        A_ii = np.zeros((n_i, n_i), dtype=np.float64)
        b_i = b64[ic]

        if n_e == 0:
            for loc_r, (s, e) in enumerate(row_slices):
                cols_r = csr_indices[s:e]
                loc_ci = work_int[cols_r]
                m_i = loc_ci >= 0
                if np.any(m_i):
                    A_ii[loc_r, loc_ci[m_i]] = csr_data[s:e][m_i]
            work_int[ic] = -1
            y_c = np.linalg.solve(A_ii, b_i)
            recovery_records.append((ic, ec_loc, y_c, np.zeros((n_i, 0), dtype=np.float64)))
            continue

        work_ext[ec_global] = np.arange(n_e, dtype=np.int64)
        A_ie = np.zeros((n_i, n_e), dtype=np.float64)
        for loc_r, (s, e) in enumerate(row_slices):
            cols_r = csr_indices[s:e]
            vals_r = csr_data[s:e]
            loc_ci = work_int[cols_r]
            m_i = loc_ci >= 0
            if np.any(m_i):
                A_ii[loc_r, loc_ci[m_i]] = vals_r[m_i]
            loc_ce = work_ext[cols_r]
            m_e = loc_ce >= 0
            if np.any(m_e):
                A_ie[loc_r, loc_ce[m_e]] = vals_r[m_e]

        A_ei = np.zeros((n_e, n_i), dtype=np.float64)
        for loc_c, (s, e) in enumerate(col_slices):
            rows_c = csc_indices[s:e]
            vals_c = csc_data[s:e]
            loc_re = work_ext[rows_c]
            m_e = loc_re >= 0
            if np.any(m_e):
                A_ei[loc_re[m_e], loc_c] = vals_c[m_e]

        work_int[ic] = -1
        work_ext[ec_global] = -1

        # Solve A_ii [X_c, y_c] = [A_ie, b_i] together via one LU factorization
        rhs_blk = np.column_stack([A_ie, b_i])
        sol_blk = np.linalg.solve(A_ii, rhs_blk)
        X_c = sol_blk[:, :-1]
        y_c = sol_blk[:, -1]

        delta_S = -(A_ei @ X_c)
        b_cond[ec_loc] -= A_ei @ y_c
        rr = np.broadcast_to(ec_loc[:, None], (n_e, n_e)).ravel()
        cc = np.broadcast_to(ec_loc[None, :], (n_e, n_e)).ravel()
        schur_rows.append(rr)
        schur_cols.append(cc)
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


def _factor_and_solve(
    A_work: csc_matrix, b_work: FloatArray, backend: SolverBackend | str, max_refine: int
) -> FloatArray:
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

    y_pardiso: np.ndarray | None = None
    r_pardiso: float = np.inf
    if backend == "auto":
        try:
            A_csr = A_work.tocsr()
            solver = _create_pardiso_solver()
            try:
                y = solver.solve(A_csr, b_work)
                y = _refine(y, lambda rhs: solver.solve(A_csr, rhs))
            finally:
                solver.free_memory(everything=True)
            rel_r = float(np.linalg.norm(b_work - A_work @ y)) / b_norm if b_norm > 0.0 else 0.0
            if np.isfinite(rel_r) and rel_r <= 1e-10:
                return y
            y_pardiso, r_pardiso = y, rel_r
            backend = "scipy"
        except ImportError:
            backend = "scipy"

    if backend == "scipy":
        try:
            if max_refine > 0:
                try:
                    lu = splu(A_work)
                    y_lu = _refine(lu.solve(b_work), lu.solve)
                except RuntimeError:
                    y_lu = spsolve(A_work, b_work)
            else:
                y_lu = spsolve(A_work, b_work)
        except RuntimeError:
            if y_pardiso is not None:
                return y_pardiso
            raise
        if y_pardiso is not None:
            rel_lu = float(np.linalg.norm(b_work - A_work @ y_lu)) / b_norm if b_norm > 0.0 else 0.0
            if not np.isfinite(rel_lu) or rel_lu > r_pardiso:
                return y_pardiso
        return y_lu

    if backend == "pardiso":
        A_csr = A_work.tocsr()
        solver = _create_pardiso_solver()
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
    b: FloatArray,
    backend: SolverBackend | str = "auto",
    preconditioner: PreconditionerKind | str | None = None,
    *,
    space: FunctionSpace | None = None,
    static_condensation: bool = False,
    refine_steps: RefineStepsSpec = "auto",
) -> FloatArray:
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
            "Linear solve produced non-finite values (NaN/Inf); matrix A may be singular "
            "or missing boundary conditions."
        )
    return sol


class FactorizedLinearSolver:
    """Reusable factorized sparse direct solver with cached preconditioning and iterative refinement.

    Designed for time-stepping (parabolic/hyperbolic PDEs) and multi-RHS solves where the system
    matrix ``A`` stays constant across many solves. Factorizes ``A`` once on construction and
    reuses the sparse LU / PARDISO factor on every call to :meth:`solve`.
    """

    def __init__(
        self,
        A: csc_matrix,
        backend: SolverBackend | str = "auto",
        preconditioner: PreconditionerKind | str | None = None,
        *,
        space: FunctionSpace | None = None,
        refine_steps: RefineStepsSpec = "auto",
    ) -> None:
        A_csc = A.tocsc().astype(np.float64, copy=False)
        if A_csc.ndim != 2 or A_csc.shape[0] != A_csc.shape[1]:
            raise ValueError(f"FactorizedLinearSolver requires a square 2D matrix A, got shape {A_csc.shape}.")
        if A_csc.shape[0] == 0:
            raise ValueError("FactorizedLinearSolver cannot factorize an empty 0x0 linear system.")
        if backend not in ("auto", "scipy", "pardiso", "dense"):
            raise ValueError(f"Unknown solver backend '{backend}'.")

        if refine_steps == "auto":
            self._max_refine = 3
        elif isinstance(refine_steps, bool) or not isinstance(refine_steps, (int, np.integer)) or int(refine_steps) < 0:
            raise ValueError(f"refine_steps must be 'auto' or an integer >= 0, got {refine_steps!r}.")
        else:
            self._max_refine = int(refine_steps)

        self.shape = A_csc.shape
        self.backend_requested = backend
        self.preconditioner = preconditioner

        A_work, scale_rhs, recover = _build_preconditioner_ops(A_csc, preconditioner=preconditioner, space=space)
        self._A_work = A_work
        self._scale_rhs = scale_rhs
        self._recover = recover
        self._a_inf = float(np.max(np.abs(A_work.data))) if A_work.nnz > 0 else 0.0

        self._pardiso_solver: Any = None
        self._A_csr: Any = None
        self._pardiso_verified = False
        self._splu: Any = None
        self._dense_lu: tuple[FloatArray, IntArray] | None = None
        self._active_backend: str = ""
        self._closed = False

        self._init_factorization(backend)

    def _init_factorization(self, backend: SolverBackend | str) -> None:
        if backend in ("auto", "pardiso"):
            try:
                self._A_csr = self._A_work.tocsr()
                self._A_csr.sort_indices()
                solver = _create_pardiso_solver()
                if hasattr(solver, "factorize"):
                    solver.factorize(self._A_csr)
                    if hasattr(solver, "set_phase"):
                        solver.set_phase(33)
                self._pardiso_solver = solver
                self._active_backend = "pardiso"
                return
            except ImportError:
                if backend == "pardiso":
                    raise
                backend = "scipy"

        if backend == "scipy":
            self._splu = splu(self._A_work)
            self._active_backend = "scipy"
            return

        if backend == "dense":
            self._dense_lu = lu_factor(self._A_work.toarray())
            self._active_backend = "dense"
            return

        raise ValueError(f"Unknown solver backend '{backend}'.")

    def _pardiso_backsolve(self, rhs: np.ndarray) -> np.ndarray:
        """Fast phase-33 PARDISO backsolve reusing the pre-checked factorized CSR matrix."""
        assert self._pardiso_solver is not None and self._A_csr is not None
        solver = self._pardiso_solver
        if hasattr(solver, "_call_pardiso") and hasattr(solver, "_check_b"):
            b_checked = solver._check_b(self._A_csr, np.ascontiguousarray(rhs, dtype=np.float64))
            return np.asarray(solver._call_pardiso(self._A_csr, b_checked), dtype=np.float64).ravel()
        return solver.solve(self._A_csr, rhs)

    def _refine(
        self, b_work: np.ndarray, b_norm: float, y0: np.ndarray, solve_fn: Callable[[np.ndarray], np.ndarray]
    ) -> tuple[np.ndarray, float | None]:
        if self._max_refine <= 0 or b_norm == 0.0:
            return y0, None
        y = y0
        r = b_work - self._A_work @ y
        r_norm = float(np.linalg.norm(r))
        tol = 1e-13 * (b_norm + self._a_inf * float(np.linalg.norm(y)))
        for _ in range(self._max_refine):
            if r_norm <= tol or not np.isfinite(r_norm):
                break
            dy = solve_fn(r)
            if not np.all(np.isfinite(dy)):
                break
            y_new = y + dy
            r_new = b_work - self._A_work @ y_new
            r_new_norm = float(np.linalg.norm(r_new))
            if r_new_norm < r_norm:
                y = y_new
                r = r_new
                r_norm = r_new_norm
            else:
                break
        return y, r_norm / b_norm

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve `A x = b` reusing the cached preconditioner and factorization."""
        if self._closed:
            raise RuntimeError("FactorizedLinearSolver has already been closed.")
        b64 = np.asarray(b, dtype=np.float64)
        if b64.ndim != 1 or b64.shape[0] != self.shape[0]:
            raise ValueError(f"RHS vector b has shape {b64.shape}, expected ({self.shape[0]},) matching A.")
        if not np.all(np.isfinite(b64)):
            raise ValueError("RHS vector b contains NaN or Inf values.")

        b_work = self._scale_rhs(b64)
        b_norm = float(np.linalg.norm(b_work))
        if b_norm == 0.0:
            return np.zeros(self.shape[0], dtype=np.float64)

        if self._active_backend == "pardiso":
            assert self._pardiso_solver is not None and self._A_csr is not None
            y, rel_r = self._refine(b_work, b_norm, self._pardiso_backsolve(b_work), self._pardiso_backsolve)
            if self.backend_requested == "auto" and not self._pardiso_verified:
                if rel_r is None:
                    rel_r = float(np.linalg.norm(b_work - self._A_work @ y)) / b_norm
                if not np.isfinite(rel_r) or rel_r > 1e-10:
                    # Permanently switch to SuperLU for remaining solves if PARDISO loses accuracy
                    y_p, r_p = y, rel_r
                    self._release_pardiso()
                    self._splu = splu(self._A_work)
                    self._active_backend = "scipy"
                    y_lu, rel_lu = self._refine(b_work, b_norm, self._splu.solve(b_work), self._splu.solve)
                    if rel_lu is None:
                        rel_lu = float(np.linalg.norm(b_work - self._A_work @ y_lu)) / b_norm
                    y = y_lu if (np.isfinite(rel_lu) and rel_lu <= r_p) else y_p
                else:
                    self._pardiso_verified = True
        elif self._active_backend == "scipy":
            assert self._splu is not None
            y, _ = self._refine(b_work, b_norm, self._splu.solve(b_work), self._splu.solve)
        else:
            assert self._dense_lu is not None
            solve_d = lambda rhs: lu_solve(self._dense_lu, rhs)
            y, _ = self._refine(b_work, b_norm, solve_d(b_work), solve_d)

        sol = self._recover(y)
        if not np.all(np.isfinite(sol)):
            raise np.linalg.LinAlgError(
                "FactorizedLinearSolver produced non-finite values (NaN/Inf); matrix A may be singular."
            )
        return sol

    def _release_pardiso(self) -> None:
        if self._pardiso_solver is not None:
            try:
                self._pardiso_solver.free_memory(everything=True)
            except Exception:
                pass
            self._pardiso_solver = None
            self._A_csr = None

    def close(self) -> None:
        """Release underlying sparse factorization resources (including PyPardiso native memory)."""
        if not self._closed:
            self._release_pardiso()
            self._splu = None
            self._dense_lu = None
            self._closed = True

    def __enter__(self) -> FactorizedLinearSolver:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def solve_eigenproblem(
    A: csc_matrix,
    M: csc_matrix,
    bc_dofs: IntArray | None = None,
    k: int = 6,
    sigma: float = 0.0,
    bc: BoundaryCondition | Sequence[BoundaryCondition] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Solve generalized eigenproblem A u = lambda M u with general weak, periodic, and essential BCs.

    Supports any single BC object, `CompositeBC`, or list/tuple of BCs (weak Robin / Nitsche /
    PlateRobin terms, `PeriodicBC` prolongation `P`, and strong rotated/restricted constraints `Q`).
    """
    eff_bc: BoundaryCondition | None
    if isinstance(bc, Sequence):
        if len(bc) == 0:
            eff_bc = None
        else:
            from fem.bc.conditions import CompositeBC

            eff_bc = CompositeBC(bc[0].space, bc)
    else:
        eff_bc = bc

    A_work = A.tocsc()
    M_work = M.tocsc()
    if A_work.ndim != 2 or A_work.shape[0] != A_work.shape[1] or A_work.shape != M_work.shape:
        raise ValueError(
            f"solve_eigenproblem requires square matching matrices A and M, got {A_work.shape} and {M_work.shape}."
        )
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"solve_eigenproblem requires integer k >= 1, got {k!r}.")
    k = int(k)

    if eff_bc is not None and hasattr(eff_bc, "apply_matrix"):
        A_work = eff_bc.apply_matrix(A_work)

    P: csc_matrix | None = None
    if eff_bc is not None and hasattr(eff_bc, "build_prolongation"):
        P = getattr(eff_bc, "build_prolongation")()[0]
        if P is not None:
            if bc_dofs is not None and len(bc_dofs) > 0:
                raise ValueError(
                    "Cannot mix raw full-space bc_dofs with PeriodicBC; wrap essential BCs in CompositeBC."
                )
            A_work = (P.T @ A_work @ P).tocsc()
            M_work = (P.T @ M_work @ P).tocsc()

    n_cur = A_work.shape[0]
    Q: csc_matrix | None = None
    bc_mask = np.zeros(n_cur, dtype=bool)
    if eff_bc is not None and hasattr(eff_bc, "build_constraint_transform"):
        Q, bc_from_obj, _ = getattr(eff_bc, "build_constraint_transform")()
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

    # Extract optional homogeneous saddle constraints B u = 0 (e.g. LagrangeMultiplierDirichletBC)
    B_full: csc_matrix | None = None
    if eff_bc is not None:
        saddle_bcs = getattr(eff_bc, "saddle_bcs", None)
        if saddle_bcs:
            from scipy.sparse import vstack

            B_list = []
            for sbc in saddle_bcs:
                Bi, _ = sbc.build_constraint_system()
                if Bi.shape[0] > 0:
                    B_list.append(Bi)
            if B_list:
                B_full = vstack(B_list, format="csc")
        elif hasattr(eff_bc, "build_constraint_system"):
            Bi, _ = getattr(eff_bc, "build_constraint_system")()
            if Bi.shape[0] > 0:
                B_full = Bi.tocsc()

    P_ker: csc_matrix | None = None
    if B_full is not None and B_full.shape[0] > 0:
        B_cur = B_full
        if P is not None:
            B_cur = (B_cur @ P).tocsc()
        if Q is not None:
            B_cur = (B_cur @ Q.T).tocsc()
        B_ff = B_cur.tocsc()[:, free]
        col_nnz = np.diff(B_ff.indptr)
        act_cols = np.flatnonzero(col_nnz > 0)
        inact_cols = np.flatnonzero(col_nnz == 0)
        if len(act_cols) > 0:
            _, s_vals, Vt = np.linalg.svd(B_ff[:, act_cols].toarray(), full_matrices=True)
            rank = int(np.sum(s_vals > 1e-10 * s_vals[0])) if (len(s_vals) > 0 and s_vals[0] > 0.0) else 0
            Z_act = Vt[rank:].T  # (len(act_cols), n_null_act)
            n_inact = len(inact_cols)
            n_null_act = Z_act.shape[1]
            n_ker = n_inact + n_null_act
            if n_ker == 0:
                raise ValueError("No free DOFs remain after enforcing saddle-point constraints.")
            if k > n_ker:
                raise ValueError(f"Requested k={k} eigenvalues, but only {n_ker} DOFs remain in ker(B).")
            rows_p = [inact_cols]
            cols_p = [np.arange(n_inact, dtype=np.int64)]
            vals_p = [np.ones(n_inact, dtype=np.float64)]
            if n_null_act > 0:
                rr_z = np.repeat(act_cols, n_null_act)
                cc_z = n_inact + np.tile(np.arange(n_null_act, dtype=np.int64), len(act_cols))
                vv_z = Z_act.ravel()
                nz = vv_z != 0.0
                rows_p.append(rr_z[nz])
                cols_p.append(cc_z[nz])
                vals_p.append(vv_z[nz])
            P_ker = csc_matrix(
                (np.concatenate(vals_p), (np.concatenate(rows_p), np.concatenate(cols_p))),
                shape=(n_free, n_ker),
                dtype=np.float64,
            )
            A_ff = (P_ker.T @ A_ff @ P_ker).tocsc()
            M_ff = (P_ker.T @ M_ff @ P_ker).tocsc()
            n_free = n_ker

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

    if P_ker is not None:
        evecs_f = (P_ker @ evecs_f.T).T

    evecs = np.zeros((len(evals), n_cur), dtype=np.float64)
    evecs[:, free] = evecs_f
    if Q is not None:
        evecs = (Q.T @ evecs.T).T
    if P is not None:
        evecs = (P @ evecs.T).T
    return evals, evecs
