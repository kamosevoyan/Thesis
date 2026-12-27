"""L2 projection and mass lumping utilities for initial conditions and field transfer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components

from fem.assembly import assemble_matrix, assemble_vector
from fem.bc.conditions import BoundaryCondition, CompositeBC
from fem.forms.bilinear import MassForm
from fem.forms.linear import LinearForm, SourceLinearForm, eval_scalar_field
from fem.solvers.linear import solve_linear

if TYPE_CHECKING:
    from scipy.sparse import csc_matrix

    from fem.forms.bilinear import BilinearForm
    from fem.space.function_space import FunctionSpace
    from fem.typing import BCSpec, FloatArray, PreconditionerKind, RefineStepsSpec, ScalarOrFn, SolverBackend

_VALID_LUMPING_ELEMENTS = frozenset({"P1", "Q1", "P1_3D", "CR", "DG_P0", "DG_Q0"})


def lump_mass_matrix(M: csc_matrix, space: FunctionSpace | None = None) -> csc_matrix:
    """Compute row-sum lumped diagonal mass matrix, validating element compatibility and strict positivity."""
    if space is not None:
        el = space.element
        if el.name not in _VALID_LUMPING_ELEMENTS:
            raise ValueError(
                f"Row-sum mass lumping is not valid for element '{el.name}' (degree={el.degree}); "
                "supported elements are 'P1', 'Q1', 'P1_3D', 'CR', 'DG_P0', 'DG_Q0'."
            )

    M_csc = M.tocsc().astype(np.float64, copy=False)
    diag = np.asarray(M_csc.sum(axis=1)).ravel()
    if len(diag) == 0 or not np.all(np.isfinite(diag)):
        raise ValueError("lump_mass_matrix received an empty or non-finite mass matrix.")
    min_d = float(np.min(diag))
    max_d = float(np.max(diag))
    scale = max(abs(max_d), 1.0)
    if min_d <= 1e-14 * scale:
        raise ValueError(
            f"Row-sum mass lumping produced non-positive diagonal entries (min={min_d:.3e}); "
            "row-sum lumping is only valid for linear nodal Lagrange or piecewise-constant DG spaces "
            "(e.g. 'P1', 'Q1', 'P1_3D', 'CR', 'DG_P0', 'DG_Q0')."
        )
    if space is None:
        coo = M_csc.tocoo()
        off = coo.data[coo.row != coo.col]
        if len(off) > 0:
            min_off = float(np.min(off))
            if min_off < -1e-12 * scale:
                raise ValueError(
                    f"Row-sum mass lumping rejected mass matrix with negative off-diagonal entries "
                    f"(min_off={min_off:.3e}); row-sum lumping is only valid for linear nodal Lagrange or "
                    "piecewise-constant DG spaces (e.g. 'P1', 'Q1', 'P1_3D', 'CR', 'DG_P0', 'DG_Q0')."
                )
            row_nnz = np.diff(M_csc.indptr)
            n_comp, _ = connected_components(M_csc, directed=False)
            min_nnz = int(row_nnz.min())
            max_nnz = int(row_nnz.max())
            if n_comp >= 2 and min_nnz >= 2 and min_nnz == max_nnz and n_comp * min_nnz == M_csc.shape[0]:
                raise ValueError(
                    "Row-sum mass lumping is invalid on higher-degree discontinuous spaces (e.g. 'DG_P1', 'DG_Q1') "
                    "because lumping uncoupled element mass blocks distorts linear-mode inertia; "
                    "use consistent mass or 'DG_P0'/'DG_Q0'."
                )
    return diags(diag, format="csc")


def _extract_essential_bc(space: FunctionSpace, bc: BCSpec) -> CompositeBC | None:
    """Extract only essential (strong, periodic, saddle) constraints from `bc`, dropping weak flux terms."""
    if bc is None:
        return None
    if isinstance(bc, Sequence):
        if len(bc) == 0:
            return None
        comp = CompositeBC(space, bc)
    elif isinstance(bc, CompositeBC):
        comp = bc
    elif isinstance(bc, BoundaryCondition):
        comp = CompositeBC(space, [bc])
    else:
        raise TypeError(
            "project_l2 `bc` must be None, a BoundaryCondition, or a sequence of BoundaryConditions "
            f"(bind time-dependent BC factories before projecting); got {type(bc).__name__}."
        )

    if not comp.strong_bcs and not comp.periodic_bcs and not comp.saddle_bcs:
        return None
    essential = CompositeBC(space, [*comp.periodic_bcs, *comp.strong_bcs, *comp.saddle_bcs])
    return essential


def _weight_scalar_field(fn: ScalarOrFn, coeff: ScalarOrFn) -> ScalarOrFn:
    """Multiply a scalar/callable field `fn` by `MassForm` weight `coeff`."""
    if callable(coeff):

        def _weighted_fn(*coords: FloatArray) -> FloatArray:
            pts = np.stack([np.asarray(c, dtype=np.float64) for c in coords], axis=-1)
            return eval_scalar_field(coeff, pts) * eval_scalar_field(fn, pts)

        return _weighted_fn
    c_val = float(coeff)
    if c_val == 1.0:
        return fn
    if callable(fn):
        return lambda *coords, _f=fn, _c=c_val: _c * np.asarray(_f(*coords), dtype=np.float64)
    return c_val * float(fn)


def project_l2(
    space: FunctionSpace,
    fn: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray,
    *,
    mass_form: BilinearForm | None = None,
    bc: BCSpec = None,
    quad_order: int | None = None,
    mass_lumping: bool = False,
    backend: SolverBackend | str = "auto",
    preconditioner: PreconditionerKind | str | None = "auto",
    refine_steps: RefineStepsSpec = "auto",
) -> FloatArray:
    """Project a scalar, spatial callable `fn(x, y[, z])`, `LinearForm` (e.g. `SourceLinearForm` or
    `PointSourceLinearForm` Dirac pulse), or DOF vector onto `space`.

    Solves the (weighted) L2 projection ``int coeff(x) u_h v dx = <fn, v>``.
    When ``bc`` is provided, only essential constraints (strong Dirichlet/Hermite/Clamped,
    Periodic, and Lagrange-multiplier Dirichlet) are enforced so the projected initial
    condition lies in the constrained trial manifold; weak/natural flux BCs (Neumann, Robin,
    Nitsche, Penalty) are ignored during projection.
    """
    if isinstance(fn, np.ndarray):
        arr = np.asarray(fn, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != space.n_dofs:
            raise ValueError(f"project_l2 expected 1D DOF vector of length {space.n_dofs}, got shape {arr.shape}.")
        return arr.copy()

    m_form = MassForm() if mass_form is None else mass_form
    M = assemble_matrix(space, m_form, quad_order=quad_order)
    if mass_lumping:
        M = lump_mass_matrix(M, space=space)

    coeff = getattr(m_form, "coeff", 1.0)
    if isinstance(fn, (LinearForm, Sequence)):
        forms = [fn] if isinstance(fn, LinearForm) else list(fn)
        b = np.zeros(space.n_dofs, dtype=np.float64)
        for lf in forms:
            if not isinstance(lf, LinearForm):
                raise TypeError(f"project_l2 sequence entries must be LinearForm instances, got {type(lf).__name__}.")
            if isinstance(lf, SourceLinearForm):
                if lf.has_volume:
                    assert lf.f is not None
                    SourceLinearForm(_weight_scalar_field(lf.f, coeff)).assemble(space, b, quad_order=quad_order)
                if lf.has_point_source:
                    lf.assemble_point_sources(space, b, quad_order=quad_order)
            else:
                lf.assemble(space, b, quad_order=quad_order)
    else:
        rhs_fn = _weight_scalar_field(fn, coeff)
        b = assemble_vector(space, SourceLinearForm(rhs_fn), quad_order=quad_order)

    ess_bc = _extract_essential_bc(space, bc)
    if ess_bc is not None:
        M_bc, b_bc = ess_bc.apply(M, b)
        pre = "ruiz" if (ess_bc.saddle_bcs and preconditioner == "auto") else preconditioner
        sol = solve_linear(
            M_bc,
            b_bc,
            backend=backend,
            preconditioner=pre,
            space=space if M_bc.shape[0] == space.n_dofs else None,
            refine_steps=refine_steps,
        )
        return ess_bc.recover(sol)

    if mass_lumping:
        return b / M.diagonal()

    return solve_linear(M, b, backend=backend, preconditioner=preconditioner, space=space, refine_steps=refine_steps)
