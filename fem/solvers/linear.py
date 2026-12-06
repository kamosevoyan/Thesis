"""Direct sparse solvers (float64) with symmetric preconditioning and interior eigensolvers."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import eigsh, spsolve


def solve_linear(A: csc_matrix, b: np.ndarray, backend: str = "auto", preconditioner: str | None = None) -> np.ndarray:
    """Solve linear system A x = b in float64."""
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

    if preconditioner == "jacobi":
        diag = np.abs(A_csc.diagonal())
        d_inv_sqrt = np.ones_like(diag)
        pos = diag > 0.0
        d_inv_sqrt[pos] = 1.0 / np.sqrt(diag[pos])
        D = diags(d_inv_sqrt, format="csc")
        A_work = (D @ A_csc @ D).tocsc()
        b_work = D @ b64
    elif preconditioner is None:
        A_work = A_csc
        b_work = b64
    else:
        raise ValueError(f"Unknown preconditioner '{preconditioner}'.")

    if backend == "auto":
        try:
            import pypardiso

            y = pypardiso.spsolve(A_work.tocsr(), b_work)
        except ImportError:
            y = spsolve(A_work, b_work)
    elif backend == "scipy":
        y = spsolve(A_work, b_work)
    elif backend == "pardiso":
        import pypardiso

        y = pypardiso.spsolve(A_work.tocsr(), b_work)
    elif backend == "dense":
        y = np.linalg.solve(A_work.toarray(), b_work)
    else:
        raise ValueError(f"Unknown solver backend '{backend}'.")

    sol = (d_inv_sqrt * y) if preconditioner == "jacobi" else y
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
