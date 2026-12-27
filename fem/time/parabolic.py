"""Time-dependent parabolic PDE solvers (heat transfer, advection-diffusion-reaction, 4th-order diffusion).

Solves semi-discrete Method-of-Lines systems:

    M du/dt + A(t) u = b(t),   u(t_0) = u_0

with arbitrary spatial finite element spaces (Lagrange 2D/3D, Hermite, C1/C2 curved & straight,
nonconforming, DG SIPG/RDG-P0), general static or time-dependent boundary conditions (strong,
weak Nitsche/Penalty, Neumann, Robin, Periodic, Lagrange-multiplier, Composite), and reusable
preconditioned sparse factorizations.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from scipy.sparse import bmat, csc_matrix, diags, vstack

from fem.assembly import assemble_matrix, assemble_vector
from fem.bc.conditions import (
    BendingMomentBC,
    BoundaryCondition,
    ClampedBC,
    CompositeBC,
    DirichletBC,
    LagrangeMultiplierDirichletBC,
    NeumannBC,
    NitscheDirichletBC,
    NitscheNormalSlopeBC,
    PenaltyDirichletBC,
    PeriodicBC,
    PlateRobinBC,
    PoissonHermiteBC,
    RobinBC,
    SimplySupportedBC,
)
from fem.forms.bilinear import AdvectionDiffusionForm, BiharmonicForm, MassForm, PoissonForm
from fem.forms.dg import DGPoissonRDGP0Form, DGPoissonSIPGForm
from fem.forms.linear import LinearForm, SourceLinearForm, eval_scalar_field
from fem.forms.ultra_weak import (
    UltraWeakPoissonForm,
    _assemble_boundary_normal_deriv_load,
    _assemble_boundary_value_load,
    _assemble_cross_laplacian_and_mass,
    _assemble_linear_forms_into,
    _assemble_neumann_coupling_and_gram,
    _validate_coupling_matrix,
    _validate_ultra_weak_spaces,
)
from fem.reference.quadrature import get_quadrature, recommended_quad_order, validate_quad_order
from fem.solvers.linear import FactorizedLinearSolver
from fem.time.impulse import _assemble_impulse_vector, _partition_source_spec, _schedule_impulses_on_grid
from fem.time.projection import _extract_essential_bc, lump_mass_matrix, project_l2
from fem.time.result import TimeDependentResult, bind_space_time_field, classify_time_callable
from fem.transforms.geometry import AffineMap

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fem.forms.bilinear import BilinearForm
    from fem.space.function_space import FunctionSpace
    from fem.typing import (
        BCSpec,
        CoeffOrTensor,
        FloatArray,
        InitialProjectionKind,
        IntArray,
        ParabolicMethod,
        PreconditionerKind,
        RefineStepsSpec,
        ScalarOrFn,
        SolverBackend,
        SpacePair,
        TestNormKind,
        TimeSourceSpec,
        VectorCoeff,
    )

_METHOD_ALIASES: dict[str, str] = {
    "backward_euler": "backward_euler",
    "be": "backward_euler",
    "implicit_euler": "backward_euler",
    "bdf1": "backward_euler",
    "forward_euler": "forward_euler",
    "fe": "forward_euler",
    "explicit_euler": "forward_euler",
    "crank_nicolson": "crank_nicolson",
    "cn": "crank_nicolson",
    "trapezoidal": "crank_nicolson",
    "rannacher": "rannacher",
    "cn_rannacher": "rannacher",
    "tr_bdf2": "tr_bdf2",
    "trbdf2": "tr_bdf2",
    "bdf2": "bdf2",
    "bdf3": "bdf3",
    "theta": "theta",
}

_TR_BDF2_GAMMA = 2.0 - float(np.sqrt(2.0))
_TR_BDF2_D = 0.5 * _TR_BDF2_GAMMA  # 1 - sqrt(2)/2
_TR_BDF2_W_STAR = 1.0 / (_TR_BDF2_GAMMA * (2.0 - _TR_BDF2_GAMMA))
_TR_BDF2_W_N = -((1.0 - _TR_BDF2_GAMMA) ** 2) / (_TR_BDF2_GAMMA * (2.0 - _TR_BDF2_GAMMA))


def _normalize_method(method: ParabolicMethod | str, theta: float | None) -> tuple[str, float]:
    key = method.lower().strip()
    if key not in _METHOD_ALIASES:
        valid = ("backward_euler", "forward_euler", "crank_nicolson", "rannacher", "tr_bdf2", "bdf2", "bdf3", "theta")
        raise ValueError(f"Unknown parabolic time-integration method '{method}'. Expected one of {valid}.")
    canon = _METHOD_ALIASES[key]
    if canon == "theta":
        th = 0.5 if theta is None else float(theta)
        if not (0.0 <= th <= 1.0):
            raise ValueError(f"theta must satisfy 0.0 <= theta <= 1.0, got {th}.")
        return canon, th
    if theta is not None:
        raise ValueError(f"`theta` parameter is only valid when method='theta', got method='{method}'.")
    if canon == "backward_euler":
        return canon, 1.0
    if canon == "forward_euler":
        return canon, 0.0
    if canon in ("crank_nicolson", "rannacher"):
        return canon, 0.5
    return canon, 0.5


def _build_time_grid(
    t_span: tuple[float, float], dt: float | None, n_steps: int | None
) -> tuple[FloatArray, FloatArray]:
    """Construct monotonically increasing time grid `(times, dts)` hitting `t_span[1]` exactly."""
    if not isinstance(t_span, (tuple, list)) or len(t_span) != 2:
        raise ValueError(f"t_span must be a 2-tuple (t0, t1), got {t_span!r}.")
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
        raise ValueError(f"t_span=(t0, t1) must satisfy finite t1 > t0, got ({t0}, {t1}).")
    if (dt is None) == (n_steps is None):
        raise ValueError("Specify exactly one of `dt` or `n_steps`.")

    total = t1 - t0
    if n_steps is not None:
        if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)) or int(n_steps) < 1:
            raise ValueError(f"n_steps must be an integer >= 1, got {n_steps!r}.")
        n = int(n_steps)
        times = np.linspace(t0, t1, n + 1, dtype=np.float64)
        return times, np.diff(times)

    assert dt is not None
    dt_f = float(dt)
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt must be a finite positive float, got {dt!r}.")
    raw_n = total / dt_f
    n_round = int(round(raw_n))
    if n_round >= 1 and abs(raw_n - n_round) <= 1e-9 * max(1.0, raw_n):
        times = np.linspace(t0, t1, n_round + 1, dtype=np.float64)
    else:
        n_full = int(np.floor(raw_n))
        if n_full == 0:
            times = np.array([t0, t1], dtype=np.float64)
        else:
            times = np.concatenate([t0 + dt_f * np.arange(n_full + 1, dtype=np.float64), np.array([t1])])
    return times, np.diff(times)


def _bdf_coeffs(times_desc: Sequence[float]) -> tuple[float, FloatArray]:
    """Compute exact variable-step BDF coefficients `(alpha, weights)` for nodes `[t_{n+1}, t_n, ...]`.

    Satisfies ``M u^{n+1} + alpha * A u^{n+1} = M (sum_j weights[j] u^{n-j}) + alpha * b^{n+1}``.
    """
    tau = np.asarray(times_desc, dtype=np.float64)
    k = len(tau) - 1
    c0 = float(np.sum(1.0 / (tau[0] - tau[1:])))
    c_prev = np.empty(k, dtype=np.float64)
    for j in range(1, k + 1):
        num = 1.0
        den = 1.0
        for m in range(k + 1):
            if m != 0 and m != j:
                num *= tau[0] - tau[m]
            if m != j:
                den *= tau[j] - tau[m]
        c_prev[j - 1] = num / den
    return 1.0 / c0, -c_prev / c0


def _is_unit_scalar_kappa(kappa: CoeffOrTensor | None) -> bool:
    if kappa is None:
        return True
    if isinstance(kappa, (float, int, np.floating, np.integer)):
        return float(kappa) == 1.0
    return False


def _field_is_time_dependent(val: object, dim: int) -> bool:
    if val is None or not callable(val):
        return False
    return classify_time_callable(val, dim) in ("space_time", "time_factory")


def _bc_time_flags(bc_spec: BCSpec, dim: int) -> tuple[bool, bool]:
    """Return `(has_time_values, has_time_matrix)` for a BC spec (None, BC, sequence, or factory)."""
    if bc_spec is None:
        return False, False
    if callable(bc_spec):
        return True, True

    items = list(bc_spec) if isinstance(bc_spec, (list, tuple)) else [bc_spec]
    has_val = False
    has_mat = False

    def _inspect(obj: object) -> None:
        nonlocal has_val, has_mat
        if isinstance(obj, CompositeBC):
            for sub in (*obj.weak_bcs, *obj.periodic_bcs, *obj.strong_bcs, *obj.saddle_bcs):
                _inspect(sub)
            return
        if isinstance(obj, ClampedBC):
            if obj._composite_impl is not None:
                _inspect(obj._composite_impl)
            for attr in ("u_val", "grad_val", "hess_val"):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_val = True
            return
        if isinstance(obj, DirichletBC):
            for attr in ("value",):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_val = True
            if obj._weak_impl is not None:
                _inspect(obj._weak_impl)
            if obj._strong_impl is not None:
                _inspect(obj._strong_impl)
            if obj._saddle_impl is not None:
                _inspect(obj._saddle_impl)
            return
        if isinstance(obj, SimplySupportedBC):
            for attr in ("u_val", "grad_val", "hess_val"):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_val = True
            if getattr(obj, "_impl", None) is not None:
                _inspect(obj._impl)
            return
        if isinstance(obj, PoissonHermiteBC):
            for attr in ("u_val", "grad_val", "hess_val"):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_val = True
            return
        if isinstance(obj, RobinBC):
            if _field_is_time_dependent(obj.alpha, dim):
                has_mat = True
                has_val = True
            if _field_is_time_dependent(obj.value, dim):
                has_val = True
            return
        if isinstance(obj, PlateRobinBC):
            if _field_is_time_dependent(obj.k_w, dim) or _field_is_time_dependent(obj.k_theta, dim):
                has_mat = True
                has_val = True
            if _field_is_time_dependent(obj.shear, dim) or _field_is_time_dependent(obj.moment, dim):
                has_val = True
            return
        if isinstance(obj, NitscheNormalSlopeBC):
            if _field_is_time_dependent(obj.value, dim) or _field_is_time_dependent(obj.grad_val, dim):
                has_val = True
            return
        if isinstance(
            obj, (NeumannBC, BendingMomentBC, NitscheDirichletBC, PenaltyDirichletBC, LagrangeMultiplierDirichletBC)
        ):
            if _field_is_time_dependent(obj.value, dim):
                has_val = True
            return

    for it in items:
        _inspect(it)
    return has_val, has_mat


def _bc_essential_time_flag(bc_spec: BCSpec, dim: int) -> bool:
    """Return True only if strong essential or saddle BCs have time-varying values (or `bc_spec` is a factory)."""
    if bc_spec is None:
        return False
    if callable(bc_spec):
        return True

    items = list(bc_spec) if isinstance(bc_spec, (list, tuple)) else [bc_spec]
    has_ess = False

    def _inspect(obj: object) -> None:
        nonlocal has_ess
        if has_ess:
            return
        if isinstance(obj, CompositeBC):
            for sub in (*obj.strong_bcs, *obj.saddle_bcs):
                _inspect(sub)
            return
        if isinstance(obj, ClampedBC):
            if obj._composite_impl is not None:
                _inspect(obj._composite_impl)
                return
            for attr in ("u_val", "grad_val", "hess_val"):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_ess = True
            return
        if isinstance(obj, DirichletBC):
            if obj._is_weak:
                return
            if _field_is_time_dependent(obj.value, dim):
                has_ess = True
            if obj._strong_impl is not None:
                _inspect(obj._strong_impl)
            if obj._saddle_impl is not None:
                _inspect(obj._saddle_impl)
            return
        if isinstance(obj, SimplySupportedBC):
            if obj._is_weak:
                return
            for attr in ("u_val", "grad_val", "hess_val"):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_ess = True
            if getattr(obj, "_impl", None) is not None:
                _inspect(obj._impl)
            return
        if isinstance(obj, PoissonHermiteBC):
            for attr in ("u_val", "grad_val", "hess_val"):
                if _field_is_time_dependent(getattr(obj, attr, None), dim):
                    has_ess = True
            return
        if isinstance(obj, LagrangeMultiplierDirichletBC):
            if _field_is_time_dependent(obj.value, dim):
                has_ess = True
            return

    for it in items:
        _inspect(it)
    return has_ess


_BC_T = TypeVar("_BC_T", bound=BoundaryCondition)


def _bind_bc_instance(obj: _BC_T, t: float, dim: int, kappa: CoeffOrTensor | None) -> _BC_T:
    """Return a shallow time-bound clone of `obj` at time `t` with optional Nitsche/Penalty `kappa` propagation."""
    c = copy.copy(obj)

    if isinstance(c, CompositeBC):
        c.weak_bcs = [_bind_bc_instance(w, t, dim, kappa) for w in c.weak_bcs]
        c.strong_bcs = [_bind_bc_instance(s, t, dim, kappa) for s in c.strong_bcs]
        c.saddle_bcs = [_bind_bc_instance(s, t, dim, kappa) for s in c.saddle_bcs]
        c.periodic_bcs = list(c.periodic_bcs)
        return c

    if isinstance(c, DirichletBC):
        c.value = bind_space_time_field(c.value, t, dim)
        if c._weak_impl is not None:
            c._weak_impl = _bind_bc_instance(c._weak_impl, t, dim, kappa)
        if c._strong_impl is not None:
            c._strong_impl = _bind_bc_instance(c._strong_impl, t, dim, kappa)
        if c._saddle_impl is not None:
            c._saddle_impl = _bind_bc_instance(c._saddle_impl, t, dim, kappa)
        return c

    if isinstance(c, SimplySupportedBC):
        c.u_val = bind_space_time_field(c.u_val, t, dim)
        if getattr(c, "_impl", None) is not None:
            c._impl = _bind_bc_instance(c._impl, t, dim, kappa)
        return c

    if isinstance(c, ClampedBC):
        c.u_val = bind_space_time_field(c.u_val, t, dim)
        c.grad_val = bind_space_time_field(c.grad_val, t, dim) if c.grad_val is not None else None
        c.hess_val = bind_space_time_field(c.hess_val, t, dim) if c.hess_val is not None else None
        if c._composite_impl is not None:
            c._composite_impl = _bind_bc_instance(c._composite_impl, t, dim, kappa)
        return c

    if isinstance(c, PoissonHermiteBC):
        c.u_val = bind_space_time_field(c.u_val, t, dim)
        c.grad_val = bind_space_time_field(c.grad_val, t, dim) if c.grad_val is not None else None
        c.hess_val = bind_space_time_field(c.hess_val, t, dim) if c.hess_val is not None else None
        return c

    if isinstance(c, NeumannBC):
        c.value = bind_space_time_field(c.value, t, dim)
        f_clone = copy.copy(c._form)
        if f_clone.g is not None:
            f_clone.g = bind_space_time_field(f_clone.g, t, dim)
        c._form = f_clone
        return c

    if isinstance(c, BendingMomentBC):
        c.value = bind_space_time_field(c.value, t, dim)
        return c

    if isinstance(c, RobinBC):
        c.alpha = bind_space_time_field(c.alpha, t, dim)
        c.value = bind_space_time_field(c.value, t, dim)
        return c

    if isinstance(c, NitscheDirichletBC):
        c.value = bind_space_time_field(c.value, t, dim)
        rf = copy.copy(c._rhs_form)
        if rf.g is not None:
            rf.g = bind_space_time_field(rf.g, t, dim)
        if not getattr(c, "_kappa_explicit", False) and not _is_unit_scalar_kappa(kappa):
            assert kappa is not None
            c.kappa = kappa
            rf.kappa = kappa
        c._rhs_form = rf
        return c

    if isinstance(c, PenaltyDirichletBC):
        c.value = bind_space_time_field(c.value, t, dim)
        rf = copy.copy(c._rhs_form)
        if rf.g is not None:
            rf.g = bind_space_time_field(rf.g, t, dim)
        if isinstance(kappa, (float, int, np.floating, np.integer)) and float(kappa) > 0.0 and float(kappa) != 1.0:
            c.penalty = c.penalty * float(kappa)
            rf.penalty = rf.penalty * float(kappa)
        c._rhs_form = rf
        return c

    if isinstance(c, LagrangeMultiplierDirichletBC):
        c.value = bind_space_time_field(c.value, t, dim)
        if c._g_smooth is not None:
            c._g_smooth = bind_space_time_field(c._g_smooth, t, dim)
        return c

    if isinstance(c, NitscheNormalSlopeBC):
        c.value = bind_space_time_field(c.value, t, dim)
        c.grad_val = bind_space_time_field(c.grad_val, t, dim) if c.grad_val is not None else None
        return c

    if isinstance(c, PlateRobinBC):
        c.k_w = bind_space_time_field(c.k_w, t, dim)
        c.k_theta = bind_space_time_field(c.k_theta, t, dim)
        c.shear = bind_space_time_field(c.shear, t, dim)
        c.moment = bind_space_time_field(c.moment, t, dim)
        return c

    if isinstance(c, PeriodicBC):
        return c

    return c


def _resolve_bc_at_time(
    bc_spec: BCSpec, t: float, space: FunctionSpace, kappa: CoeffOrTensor | None
) -> CompositeBC | None:
    """Resolve `bc_spec` at time `t` into a normalized `CompositeBC` (or `None`)."""
    if bc_spec is None:
        return None
    raw = bc_spec(float(t)) if callable(bc_spec) else bc_spec
    if raw is None:
        return None
    dim = space.mesh.dim
    if isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            return None
        bound = [_bind_bc_instance(b, t, dim, kappa) for b in raw]
        return CompositeBC(space, bound)
    if isinstance(raw, BoundaryCondition):
        bound_one = _bind_bc_instance(raw, t, dim, kappa)
        return bound_one if isinstance(bound_one, CompositeBC) else CompositeBC(space, [bound_one])
    raise TypeError(
        f"bc must be None, a BoundaryCondition, a sequence of BoundaryConditions, or a callable(t); "
        f"got {type(raw).__name__}."
    )


def _csc_matrices_equal(A: csc_matrix | None, B: csc_matrix | None, tol: float = 1e-13) -> bool:
    if A is None and B is None:
        return True
    if A is None or B is None:
        return False
    if A.shape != B.shape:
        return False
    diff = (A - B).tocsc()
    if diff.nnz == 0:
        return True
    scale = max(
        float(np.max(np.abs(A.data))) if A.nnz > 0 else 0.0, float(np.max(np.abs(B.data))) if B.nnz > 0 else 0.0, 1.0
    )
    return float(np.max(np.abs(diff.data))) <= tol * scale


class _VolumeSourceCache:
    """Precomputed volume quadrature basis for fast repeated assembly of time-dependent `f(x, y, t)`."""

    def __init__(self, space: FunctionSpace, quad_order: int | None) -> None:
        mesh = space.mesh
        aff_map = AffineMap()
        self.n_dofs = space.n_dofs
        self.dim = mesh.dim
        self.groups: list[tuple[FloatArray, FloatArray, FloatArray, IntArray]] = []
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
            self.groups.append((geom.phys_pts, basis.values, w_det, grp.cell_dofs))

    def assemble(self, fn_or_val: ScalarOrFn) -> FloatArray:
        b = np.zeros(self.n_dofs, dtype=np.float64)
        if not callable(fn_or_val) and float(fn_or_val) == 0.0:
            return b
        for phys_pts, b_vals, w_det, cdofs in self.groups:
            f_vals = eval_scalar_field(fn_or_val, phys_pts)
            vecs = np.einsum("cq,cqi,cq->ci", f_vals, b_vals, w_det)
            np.add.at(b, cdofs.ravel(), vecs.ravel())
        return b


@dataclass
class _BCState:
    """Evaluated BC data at a single time instant `t` in full and transformed coordinates."""

    t: float
    A_w: csc_matrix | None
    b_w: FloatArray
    P: csc_matrix | None
    Q: csc_matrix | None
    bc_dofs: IntArray
    bc_vals: FloatArray
    B_full: csc_matrix | None
    d_rhs: FloatArray | None


def _alpha_key(alpha: float) -> float:
    """Relative (12 significant digit) cache key so tiny time steps never collide."""
    return float(f"{float(alpha):.12e}")


class _ParabolicOperatorEngine:
    """Manages transformed `(M_y, A_y)` matrices, BC states, and cached sparse factorizations."""

    def __init__(
        self,
        space: FunctionSpace,
        M_base: csc_matrix,
        A_base: csc_matrix,
        b_dg_static: FloatArray,
        source_spec: Any,
        bc_spec: BCSpec,
        kappa: CoeffOrTensor | None,
        *,
        static_forms: Sequence[LinearForm] = (),
        quad_order: int | None,
        mass_lumping: bool,
        backend: SolverBackend | str,
        preconditioner: PreconditionerKind | str | None,
        refine_steps: RefineStepsSpec,
    ) -> None:
        self.space = space
        self.dim = space.mesh.dim
        self.n_full = space.n_dofs
        self.M_base = M_base
        self.A_base = A_base
        self.b_dg_static = b_dg_static
        self.source_spec = source_spec
        self.static_forms = tuple(static_forms)
        self.bc_spec = bc_spec
        self.kappa = kappa
        self.quad_order = quad_order
        self.mass_lumping = mass_lumping
        self.backend = backend
        self.preconditioner = preconditioner
        self.refine_steps = refine_steps

        # Source precomputation
        self._vol_cache: _VolumeSourceCache | None = None
        self._src_kind: str = "none"
        self._b_src_static: FloatArray = b_dg_static.copy()
        self._init_source()

        # BC time-dependence classification
        self._bc_is_factory = callable(bc_spec)
        self._bc_has_time_vals, self._bc_has_time_mat = _bc_time_flags(bc_spec, self.dim)
        self._bc_has_time_essential = _bc_essential_time_flag(bc_spec, self.dim)
        self._static_bc_state: _BCState | None = None
        self._static_bc_vals: FloatArray = np.zeros(0, dtype=np.float64)
        self._static_d_rhs: FloatArray | None = None

        # Cached transformed matrices & factorized solvers (keyed by rounded alpha)
        self.P: csc_matrix | None = None
        self.Q: csc_matrix | None = None
        self.bc_dofs: IntArray = np.zeros(0, dtype=np.int64)
        self.A_w: csc_matrix | None = None
        self.B_full: csc_matrix | None = None
        self.B_y: csc_matrix | None = None
        self.B_elim: csc_matrix | None = None
        self.M_y: csc_matrix = M_base
        self.A_y: csc_matrix = A_base
        self._D_keep: csc_matrix | None = None
        self._D_bc: csc_matrix | None = None
        self._solvers: dict[float, tuple[csc_matrix, FactorizedLinearSolver | None]] = {}
        self._diag_mass_only: bool = False
        self._initialized: bool = False
        self._synced_state: _BCState | None = None

    def _init_source(self) -> None:
        if self.static_forms:
            b_st = np.zeros(self.n_full, dtype=np.float64)
            for lf in self.static_forms:
                lf.assemble(self.space, b_st, quad_order=self.quad_order)
            self._b_src_static = self._b_src_static + b_st
        src = self.source_spec
        if src is None:
            self._src_kind = "static"
            return
        if isinstance(src, LinearForm):
            self._src_kind = "static"
            self._b_src_static = self._b_src_static + assemble_vector(self.space, src, quad_order=self.quad_order)
            return
        if isinstance(src, (list, tuple)):
            self._src_kind = "static"
            b_add = np.zeros(self.n_full, dtype=np.float64)
            for lf in src:
                if not isinstance(lf, LinearForm):
                    raise TypeError(f"source sequence entries must be LinearForm instances, got {type(lf).__name__}.")
                lf.assemble(self.space, b_add, quad_order=self.quad_order)
            self._b_src_static = self._b_src_static + b_add
            return
        if not callable(src):
            self._src_kind = "static"
            if float(src) != 0.0:
                self._b_src_static = self._b_src_static + assemble_vector(
                    self.space, SourceLinearForm(float(src)), quad_order=self.quad_order
                )
            return

        kind = classify_time_callable(src, self.dim)
        if kind == "space_only":
            self._src_kind = "static"
            self._b_src_static = self._b_src_static + assemble_vector(
                self.space, SourceLinearForm(src), quad_order=self.quad_order
            )
        elif kind == "space_time":
            self._src_kind = "space_time"
            self._vol_cache = _VolumeSourceCache(self.space, self.quad_order)
        elif kind == "time_factory":
            self._src_kind = "time_factory"
        else:
            raise ValueError(f"Unsupported source callable classification '{kind}'.")

    def assemble_source_full(self, t: float) -> FloatArray:
        if self._src_kind == "static":
            return self._b_src_static
        if self._src_kind == "space_time":
            assert self._vol_cache is not None
            f_t = lambda *coords, _fn=self.source_spec, _t=float(t): _fn(*coords, _t)
            return self._b_src_static + self._vol_cache.assemble(f_t)
        # time_factory
        raw = self.source_spec(float(t))
        if raw is None:
            return self._b_src_static
        if isinstance(raw, LinearForm):
            return self._b_src_static + assemble_vector(self.space, raw, quad_order=self.quad_order)
        if isinstance(raw, (list, tuple)):
            b_add = np.zeros(self.n_full, dtype=np.float64)
            for lf in raw:
                if not isinstance(lf, LinearForm):
                    raise TypeError(
                        f"source(t) sequence entries must be LinearForm instances, got {type(lf).__name__}."
                    )
                lf.assemble(self.space, b_add, quad_order=self.quad_order)
            return self._b_src_static + b_add
        if self._vol_cache is None:
            self._vol_cache = _VolumeSourceCache(self.space, self.quad_order)
        return self._b_src_static + self._vol_cache.assemble(raw)

    def eval_bc_state(self, t: float) -> _BCState:
        if not self._bc_has_time_vals and not self._bc_has_time_mat and self._static_bc_state is not None:
            return self._static_bc_state

        comp = _resolve_bc_at_time(self.bc_spec, t, self.space, self.kappa)
        if comp is None:
            st = _BCState(
                t=float(t),
                A_w=None,
                b_w=np.zeros(self.n_full, dtype=np.float64),
                P=None,
                Q=None,
                bc_dofs=np.zeros(0, dtype=np.int64),
                bc_vals=np.zeros(0, dtype=np.float64),
                B_full=None,
                d_rhs=None,
            )
            if not self._bc_has_time_vals and not self._bc_has_time_mat:
                self._static_bc_state = st
            return st

        if comp.damping_bcs:
            raise ValueError(
                "AbsorbingBC is a second-order hyperbolic radiation boundary condition and cannot be used "
                "with ParabolicProblem / HeatEquation."
            )

        # Weak boundary terms (skip matrix assembly if A_w is known static and already cached!)
        if comp.weak_bcs:
            if self._initialized and not self._bc_has_time_mat and not self._bc_is_factory:
                A_w = self.A_w
                b_w = comp.build_boundary_rhs()
            else:
                A_w, b_w = comp.build_boundary_terms()
                if A_w.nnz == 0:
                    A_w = None
        else:
            A_w = None
            b_w = np.zeros(self.n_full, dtype=np.float64)

        if (
            self._initialized
            and not self._bc_has_time_essential
            and not self._bc_has_time_mat
            and not self._bc_is_factory
        ):
            P = self.P
            Q = self.Q
            bc_dofs = self.bc_dofs
            bc_vals = self._static_bc_vals
            B_full = self.B_full
            d_rhs = self._static_d_rhs
        else:
            P, _, _ = comp.build_prolongation()
            Q, bc_dofs, bc_vals = comp.build_constraint_transform()

            B_full = None
            d_rhs = None
            if comp.saddle_bcs:
                B_list, d_list = [], []
                for sbc in comp.saddle_bcs:
                    Bi, di = sbc.build_constraint_system()
                    if Bi.shape[0] > 0:
                        B_list.append(Bi)
                        d_list.append(di)
                if B_list:
                    B_full = vstack(B_list, format="csc")
                    d_rhs = np.concatenate(d_list)
            if not self._bc_has_time_essential and not self._bc_has_time_mat and not self._bc_is_factory:
                self._static_bc_vals = bc_vals
                self._static_d_rhs = d_rhs

        st = _BCState(
            t=float(t), A_w=A_w, b_w=b_w, P=P, Q=Q, bc_dofs=bc_dofs, bc_vals=bc_vals, B_full=B_full, d_rhs=d_rhs
        )
        if not self._bc_has_time_vals and not self._bc_has_time_mat:
            self._static_bc_state = st
        return st

    def _clear_solvers(self) -> None:
        for _, solver in self._solvers.values():
            if solver is not None:
                solver.close()
        self._solvers.clear()

    def close(self) -> None:
        self._clear_solvers()

    def sync_operators(self, st: _BCState, state_vectors: list[FloatArray] | None = None) -> None:
        """Ensure `(M_y, A_y, B_y, bc_dofs)` match `st`, clearing cached factorizations only on matrix change."""
        if self._initialized and st is self._synced_state:
            return
        self._synced_state = st
        if self._initialized:
            same_p = _csc_matrices_equal(self.P, st.P)
            same_q = _csc_matrices_equal(self.Q, st.Q)
            same_aw = _csc_matrices_equal(self.A_w, st.A_w)
            same_dofs = np.array_equal(self.bc_dofs, st.bc_dofs)
            same_b = _csc_matrices_equal(self.B_full, st.B_full)
            if same_p and same_q and same_aw and same_dofs and same_b:
                return

            # If Q or P changed (rare: user factory altered BC geometry), remap active state vectors!
            if state_vectors and (not same_p or not same_q):
                remapped = [self.to_full(y) for y in state_vectors]
                self._rebuild_operators(st)
                for idx, u_f in enumerate(remapped):
                    state_vectors[idx] = self.to_y(u_f)
                return

        self._rebuild_operators(st)

    def _rebuild_operators(self, st: _BCState) -> None:
        self._clear_solvers()
        self.P = st.P
        self.Q = st.Q
        self.A_w = st.A_w
        self.bc_dofs = st.bc_dofs.copy()
        self.B_full = st.B_full

        A_full = (self.A_base + self.A_w).tocsc() if self.A_w is not None else self.A_base
        M_cur = self.M_base
        A_cur = A_full
        B_cur = self.B_full

        if self.P is not None:
            M_cur = (self.P.T @ M_cur @ self.P).tocsc()
            A_cur = (self.P.T @ A_cur @ self.P).tocsc()
            if B_cur is not None:
                B_cur = (B_cur @ self.P).tocsc()

        if self.Q is not None:
            M_cur = (self.Q @ M_cur @ self.Q.T).tocsc()
            A_cur = (self.Q @ A_cur @ self.Q.T).tocsc()
            if B_cur is not None:
                B_cur = (B_cur @ self.Q.T).tocsc()

        self.M_y = M_cur
        self.A_y = A_cur
        self.B_y = B_cur

        n_y = self.M_y.shape[0]
        if len(self.bc_dofs) > 0:
            keep = np.ones(n_y, dtype=np.float64)
            keep[self.bc_dofs] = 0.0
            self._D_keep = diags(keep, format="csc")
            self._D_bc = diags(1.0 - keep, format="csc")
            self.B_elim = (self.B_y @ self._D_keep).tocsc() if self.B_y is not None else None
        else:
            self._D_keep = None
            self._D_bc = None
            self.B_elim = self.B_y

        self._diag_mass_only = self.mass_lumping and self.P is None and self.Q is None and self.B_y is None
        self._initialized = True

    def rhs_to_y(self, b_full: FloatArray) -> FloatArray:
        out = b_full
        if self.P is not None:
            out = self.P.T @ out
        if self.Q is not None:
            out = self.Q @ out
        return out

    def eval_total_rhs_y(self, t: float, st: _BCState) -> FloatArray:
        b_full = self.assemble_source_full(t) + st.b_w
        return self.rhs_to_y(b_full)

    def to_full(self, y: FloatArray) -> FloatArray:
        u = y
        if self.Q is not None:
            u = self.Q.T @ u
        if self.P is not None:
            u = self.P @ u
        return u.copy()

    def to_y(self, u_full: FloatArray) -> FloatArray:
        u = np.asarray(u_full, dtype=np.float64)
        if self.P is not None:
            ptp = np.asarray((self.P.T @ self.P).diagonal(), dtype=np.float64)
            u = (self.P.T @ u) / ptp
        if self.Q is not None:
            u = self.Q @ u
        return u.copy()

    def apply_M(self, y: FloatArray) -> FloatArray:
        return self.M_y @ y

    def apply_A(self, y: FloatArray) -> FloatArray:
        return self.A_y @ y

    def _get_solver(self, alpha: float) -> tuple[csc_matrix, FactorizedLinearSolver | None]:
        key = _alpha_key(alpha)
        cached = self._solvers.get(key)
        if cached is not None:
            self._solvers[key] = self._solvers.pop(key)
            return cached

        L = self.M_y if alpha == 0.0 else (self.M_y + alpha * self.A_y).tocsc()

        # Matrix-free fast path for explicit lumped mass
        if alpha == 0.0 and self._diag_mass_only:
            self._solvers[key] = (L, None)
            return L, None

        if self._D_keep is not None and self._D_bc is not None:
            L_elim = (self._D_keep @ L @ self._D_keep + self._D_bc).tocsc()
        else:
            L_elim = L

        if self.B_elim is not None:
            n_lam = self.B_elim.shape[0]
            Z = csc_matrix((n_lam, n_lam), dtype=np.float64)
            K_sys = bmat([[L_elim, self.B_elim.T], [self.B_elim, Z]], format="csc")
            pre = "ruiz" if self.preconditioner == "auto" else self.preconditioner
            sp_arg = None
        else:
            K_sys = L_elim
            pre = self.preconditioner
            sp_arg = self.space if (self.P is None and self.Q is None and K_sys.shape[0] == self.n_full) else None

        mass_key = _alpha_key(0.0)
        if len(self._solvers) >= 6:
            for old_k in list(self._solvers.keys()):
                if old_k != mass_key:
                    _, old_solver = self._solvers.pop(old_k)
                    if old_solver is not None:
                        old_solver.close()
                    break

        solver = FactorizedLinearSolver(
            K_sys, backend=self.backend, preconditioner=pre, space=sp_arg, refine_steps=self.refine_steps
        )
        self._solvers[key] = (L, solver)
        return L, solver

    def solve_impulse_jump(self, b_full: FloatArray) -> FloatArray:
        """Solve `M_y dy = rhs_to_y(b_full)` subject to homogeneous strong and saddle constraints."""
        rhs_y = self.rhs_to_y(b_full)
        _, solver = self._get_solver(0.0)
        r_mod = rhs_y.copy()
        if len(self.bc_dofs) > 0:
            r_mod[self.bc_dofs] = 0.0
        if solver is None:
            y_new = r_mod / self.M_y.diagonal()
            if len(self.bc_dofs) > 0:
                y_new[self.bc_dofs] = 0.0
            return y_new
        if self.B_elim is not None:
            z_d = np.zeros(self.B_elim.shape[0], dtype=np.float64)
            sol_aug = solver.solve(np.concatenate([r_mod, z_d]))
            return sol_aug[: self.M_y.shape[0]]
        return solver.solve(r_mod)

    def drop_solver(self, alpha: float) -> None:
        key = _alpha_key(alpha)
        entry = self._solvers.pop(key, None)
        if entry is not None and entry[1] is not None:
            entry[1].close()

    def solve_step(self, alpha: float, rhs_y: FloatArray, st: _BCState) -> FloatArray:
        """Solve `(M_y + alpha A_y) y = rhs_y` subject to `st`'s strong and saddle constraints."""
        L, solver = self._get_solver(alpha)
        n_y = self.M_y.shape[0]
        r_mod = rhs_y.copy()
        y_bc: FloatArray | None = None

        if len(self.bc_dofs) > 0:
            y_bc = np.zeros(n_y, dtype=np.float64)
            y_bc[self.bc_dofs] = st.bc_vals
            if not (alpha == 0.0 and self._diag_mass_only):
                r_mod = r_mod - L @ y_bc
            r_mod[self.bc_dofs] = st.bc_vals

        if solver is None:
            # Explicit diagonal lumped-mass solve
            diag_m = self.M_y.diagonal()
            y_new = r_mod / diag_m
            if len(self.bc_dofs) > 0:
                y_new[self.bc_dofs] = st.bc_vals
            return y_new

        if self.B_elim is not None:
            assert self.B_y is not None and st.d_rhs is not None
            d_mod = st.d_rhs.copy()
            if y_bc is not None:
                d_mod = d_mod - self.B_y @ y_bc
            rhs_aug = np.concatenate([r_mod, d_mod])
            sol_aug = solver.solve(rhs_aug)
            return sol_aug[:n_y]

        return solver.solve(r_mod)


@dataclass
class _UWBCState:
    """Evaluated ultra-weak BC specs at time `t`."""

    t: float
    d_specs: list[tuple[str, list[Any], float]]
    n_specs: list[tuple[str, list[Any]]]
    struct_sig: tuple[Any, ...]


class _UltraWeakParabolicEngine:
    """Ultra-weak Petrov-Galerkin parabolic engine for `(trial_space, test_space)`.

    Solves at each time step the minimum-residual saddle-point system:
        [[G_r, B_r(alpha)], [B_r(alpha)^T, 0]] [e_r; u^{n+1}] = [ell_r; 0]
    where ``B_r(alpha) = P_free (M_vu + alpha * kappa * (B_lap + B_neu))``.
    """

    def __init__(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        uw_form: UltraWeakPoissonForm,
        mass_form: MassForm,
        diffusivity: float,
        source_spec: Any,
        bc_spec: BCSpec,
        *,
        static_forms: Sequence[LinearForm] = (),
        quad_order: int | None,
        backend: SolverBackend | str,
        preconditioner: PreconditionerKind | str | None,
        refine_steps: RefineStepsSpec,
    ) -> None:
        self.trial_space = trial_space
        self.test_space = test_space
        self.uw_form = uw_form
        self.mass_form = mass_form
        self.kappa = float(diffusivity)
        self.dim = trial_space.mesh.dim
        self.source_spec = source_spec
        self.static_forms = tuple(static_forms)
        self.bc_spec = bc_spec
        self.quad_order = quad_order
        self.backend = backend
        self.preconditioner = "ruiz" if preconditioner == "auto" else preconditioner
        self.refine_steps = refine_steps

        # 1. Assemble stationary volume operators once
        if uw_form.test_norm == "adjoint":
            G_0 = assemble_matrix(test_space, BiharmonicForm("laplacian"), quad_order=quad_order)
            if uw_form.reg > 0.0:
                G_0 = (G_0 + uw_form.reg * assemble_matrix(test_space, MassForm(), quad_order=quad_order)).tocsc()
        else:
            G_0 = (
                assemble_matrix(test_space, BiharmonicForm("hessian"), quad_order=quad_order)
                + assemble_matrix(test_space, PoissonForm(), quad_order=quad_order)
                + assemble_matrix(test_space, MassForm(), quad_order=quad_order)
            ).tocsc()
        self.G_0 = G_0

        mass_coeff = getattr(mass_form, "coeff", 1.0)
        self.B_lap, M_vu = _assemble_cross_laplacian_and_mass(
            test_space, trial_space, quad_order=quad_order, need_mass=True, mass_coeff=mass_coeff
        )
        assert M_vu is not None
        self.M_vu_full = M_vu

        # 2. Source cache on test_space
        self._vol_cache: _VolumeSourceCache | None = None
        self._src_kind: str = "static"
        self._ell_src_static = np.zeros(test_space.n_dofs, dtype=np.float64)
        self._init_source()

        # 3. BC classification & cached structural operators
        self._bc_is_factory = callable(bc_spec)
        self._bc_has_time_vals, self._bc_has_time_mat = _bc_time_flags(bc_spec, self.dim)
        self._static_bc_state: _UWBCState | None = None

        self._struct_sig: tuple[Any, ...] | None = None
        self.P_free: csc_matrix | None = None
        self.G_r: csc_matrix | None = None
        self.M_vu_r: csc_matrix | None = None
        self.B_stiff_r: csc_matrix | None = None
        self._solvers: dict[float, FactorizedLinearSolver] = {}

    def _init_source(self) -> None:
        if self.static_forms:
            _assemble_linear_forms_into(
                self.test_space,
                self.static_forms,
                self._ell_src_static,
                quad_order=self.quad_order,
                context="ParabolicProblem",
            )
        src = self.source_spec
        if src is None:
            self._src_kind = "static"
            return
        if isinstance(src, (LinearForm, list, tuple)):
            self._src_kind = "static"
            _assemble_linear_forms_into(
                self.test_space, src, self._ell_src_static, quad_order=self.quad_order, context="ParabolicProblem"
            )
            return
        if not callable(src):
            self._src_kind = "static"
            if float(src) != 0.0:
                SourceLinearForm(float(src)).assemble(self.test_space, self._ell_src_static, quad_order=self.quad_order)
            return

        kind = classify_time_callable(src, self.dim)
        if kind == "space_only":
            self._src_kind = "static"
            SourceLinearForm(src).assemble(self.test_space, self._ell_src_static, quad_order=self.quad_order)
        elif kind == "space_time":
            self._src_kind = "space_time"
            self._vol_cache = _VolumeSourceCache(self.test_space, self.quad_order)
        elif kind == "time_factory":
            self._src_kind = "time_factory"
        else:
            raise ValueError(f"Unsupported source callable classification '{kind}'.")

    def _assemble_source_test_full(self, t: float) -> FloatArray:
        if self._src_kind == "static":
            return self._ell_src_static
        if self._src_kind == "space_time":
            assert self._vol_cache is not None
            f_t = lambda *coords, _fn=self.source_spec, _t=float(t): _fn(*coords, _t)
            return self._ell_src_static + self._vol_cache.assemble(f_t)
        raw = self.source_spec(float(t))
        if raw is None:
            return self._ell_src_static
        if isinstance(raw, (LinearForm, list, tuple)):
            ell = self._ell_src_static.copy()
            _assemble_linear_forms_into(
                self.test_space, raw, ell, quad_order=self.quad_order, context="ParabolicProblem"
            )
            return ell
        if self._vol_cache is None:
            self._vol_cache = _VolumeSourceCache(self.test_space, self.quad_order)
        return self._ell_src_static + self._vol_cache.assemble(raw)

    def eval_bc_state(self, t: float) -> _UWBCState:
        if not self._bc_has_time_vals and not self._bc_has_time_mat and self._static_bc_state is not None:
            return self._static_bc_state

        raw_bc = self.bc_spec(float(t)) if callable(self.bc_spec) else self.bc_spec
        bound_bc: BoundaryCondition | list[BoundaryCondition] | None
        if raw_bc is None:
            bound_bc = None
        elif isinstance(raw_bc, (list, tuple)):
            bound_bc = [_bind_bc_instance(b, t, self.dim, 1.0) for b in raw_bc]
        elif isinstance(raw_bc, BoundaryCondition):
            bound_bc = _bind_bc_instance(raw_bc, t, self.dim, 1.0)
        else:
            raise TypeError(
                f"bc must be None, BoundaryCondition, sequence, or callable(t); got {type(raw_bc).__name__}."
            )

        d_specs, n_specs = self.uw_form._parse_poisson_bcs(self.trial_space, self.test_space, bound_bc)
        sig = (tuple((tag, float(ca)) for tag, _, ca in d_specs), tuple(tag for tag, _ in n_specs))
        st = _UWBCState(t=float(t), d_specs=d_specs, n_specs=n_specs, struct_sig=sig)
        if not self._bc_has_time_vals and not self._bc_has_time_mat:
            self._static_bc_state = st
        return st

    def _clear_solvers(self) -> None:
        for solver in self._solvers.values():
            solver.close()
        self._solvers.clear()

    def close(self) -> None:
        self._clear_solvers()

    def sync_operators(self, st: _UWBCState, state_vectors: list[FloatArray] | None = None) -> None:
        if self._struct_sig == st.struct_sig:
            return
        self._clear_solvers()
        self._struct_sig = st.struct_sig

        P_free, _ = self.uw_form._build_test_subspace(self.test_space, st.d_specs)
        n_test_free = P_free.shape[0]
        if n_test_free < self.trial_space.n_dofs:
            raise ValueError(
                f"UltraWeakPoissonForm requires dim(V_test_0) >= dim(U_trial) for stability, "
                f"got {n_test_free} free test DOFs < {self.trial_space.n_dofs} trial DOFs. "
                "Use a richer conforming H2 test element (e.g. 'Argyris', 'BSQ5', 'Zenisek') "
                "or a lower-degree trial space."
            )

        G_full = self.G_0
        B_full = self.B_lap
        if st.n_specs:
            mesh_v = self.test_space.mesh
            neu_mask = np.zeros(mesh_v.n_edges, dtype=bool)
            for tag, _ in st.n_specs:
                neu_mask |= mesh_v.facet_tags[tag]
            if np.any(neu_mask & mesh_v.is_boundary_edge):
                B_neu, G_neu = _assemble_neumann_coupling_and_gram(
                    self.test_space, self.trial_space, neu_mask, quad_order=self.quad_order
                )
                B_full = (B_full + B_neu).tocsc()
                G_full = (G_full + (self.kappa**2) * G_neu).tocsc()

        if self.kappa != 1.0:
            B_full = (self.kappa * B_full).tocsc()

        self.P_free = P_free
        self.G_r = (P_free @ G_full @ P_free.T).tocsc()
        self.M_vu_r = (P_free @ self.M_vu_full).tocsc()
        self.B_stiff_r = (P_free @ B_full).tocsc()

    def eval_total_rhs_y(self, t: float, st: _UWBCState) -> FloatArray:
        assert self.P_free is not None
        ell_full = self._assemble_source_test_full(t).copy()
        for tag, terms, _ in st.d_specs:
            for g_val in terms:
                _assemble_boundary_normal_deriv_load(
                    self.test_space, ell_full, g_val, tag=tag, sign=-self.kappa, quad_order=self.quad_order
                )
        for tag, terms in st.n_specs:
            for h_val in terms:
                _assemble_boundary_value_load(
                    self.test_space, ell_full, h_val, tag=tag, sign=1.0, quad_order=self.quad_order
                )
        return self.P_free @ ell_full

    def apply_M(self, y: FloatArray) -> FloatArray:
        assert self.M_vu_r is not None
        return self.M_vu_r @ y

    def apply_A(self, y: FloatArray) -> FloatArray:
        assert self.B_stiff_r is not None
        return self.B_stiff_r @ y

    def to_full(self, y: FloatArray) -> FloatArray:
        return y.copy()

    def to_y(self, u_full: FloatArray) -> FloatArray:
        return np.asarray(u_full, dtype=np.float64).copy()

    def _get_solver(self, alpha: float) -> FactorizedLinearSolver:
        key = _alpha_key(alpha)
        cached = self._solvers.get(key)
        if cached is not None:
            self._solvers[key] = self._solvers.pop(key)
            return cached

        assert self.G_r is not None and self.M_vu_r is not None and self.B_stiff_r is not None
        B_r = self.M_vu_r if alpha == 0.0 else (self.M_vu_r + alpha * self.B_stiff_r).tocsc()
        _validate_coupling_matrix(
            B_r, "UltraWeakParabolic", self.trial_space.element.name, self.test_space.element.name
        )
        K_sys = bmat([[self.G_r, B_r], [B_r.T, None]], format="csc")
        mass_key = _alpha_key(0.0)
        if len(self._solvers) >= 6:
            for old_k in list(self._solvers.keys()):
                if old_k != mass_key:
                    self._solvers.pop(old_k).close()
                    break
        solver = FactorizedLinearSolver(
            K_sys, backend=self.backend, preconditioner=self.preconditioner, space=None, refine_steps=self.refine_steps
        )
        self._solvers[key] = solver
        return solver

    def solve_impulse_jump(self, ell_full: FloatArray) -> FloatArray:
        """Solve ultra-weak mass projection for trial-space state jump from test functional `ell_full`."""
        assert self.G_r is not None and self.P_free is not None
        rhs_y = self.P_free @ ell_full
        n_tf = self.G_r.shape[0]
        n_tr = self.trial_space.n_dofs
        solver = self._get_solver(0.0)
        sol_aug = solver.solve(np.concatenate([rhs_y, np.zeros(n_tr, dtype=np.float64)]))
        return sol_aug[n_tf:]

    def drop_solver(self, alpha: float) -> None:
        key = _alpha_key(alpha)
        solver = self._solvers.pop(key, None)
        if solver is not None:
            solver.close()

    def solve_step(self, alpha: float, rhs_y: FloatArray, st: _UWBCState) -> FloatArray:
        assert self.G_r is not None
        n_tf = self.G_r.shape[0]
        n_tr = self.trial_space.n_dofs
        solver = self._get_solver(alpha)
        rhs_aug = np.concatenate([rhs_y, np.zeros(n_tr, dtype=np.float64)])
        sol_aug = solver.solve(rhs_aug)
        return sol_aug[n_tf:]


class ParabolicProblem:
    """General linear parabolic PDE solver: ``M du/dt + A(t) u = b(t)``.

    Works with any 2D or 3D :class:`~fem.FunctionSpace`, any compatible spatial stiffness form
    (``PoissonForm``, ``AdvectionDiffusionForm``, ``DGPoissonSIPGForm``, ``DGPoissonRDGP0Form``,
    ``BiharmonicForm``), OR a 2-tuple ``(trial_space, test_space)`` with ``UltraWeakPoissonForm``,
    any weighted ``MassForm``, and arbitrary static or time-dependent sources and boundary conditions.
    """

    def __init__(
        self,
        space: FunctionSpace | SpacePair,
        *,
        stiffness_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm | None = None,
        mass_form: BilinearForm | None = None,
        source: TimeSourceSpec = None,
        bc: BCSpec = None,
        quad_order: int | None = None,
    ) -> None:
        self.space: FunctionSpace
        self.test_space: FunctionSpace | None
        if isinstance(space, (tuple, list)):
            if len(space) != 2:
                raise ValueError(
                    "ParabolicProblem with ultra-weak spaces expects a 2-tuple `(trial_space, test_space)`."
                )
            trial_sp, test_sp = space
            _validate_ultra_weak_spaces(trial_sp, test_sp, "ParabolicProblem")
            self._is_ultra_weak = True
            self.space = trial_sp
            self.test_space = test_sp
            if stiffness_form is None:
                self.stiffness_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm = (
                    UltraWeakPoissonForm()
                )
            elif isinstance(stiffness_form, UltraWeakPoissonForm):
                self.stiffness_form = stiffness_form
            else:
                raise TypeError(
                    f"Two-space ParabolicProblem((trial_space, test_space)) requires UltraWeakPoissonForm, "
                    f"got {type(stiffness_form).__name__}."
                )
            self._uw_diffusivity: float = 1.0
        else:
            if isinstance(stiffness_form, UltraWeakPoissonForm):
                raise ValueError(
                    "UltraWeakPoissonForm requires passing a 2-tuple `(trial_space, test_space)` as `space`."
                )
            self._is_ultra_weak = False
            self.space = space
            self.test_space = None
            self.stiffness_form = PoissonForm() if stiffness_form is None else stiffness_form
            self._uw_diffusivity = 1.0

        self.mass_form = MassForm() if mass_form is None else mass_form
        self.source = source
        self.bc = bc
        self.quad_order = (
            validate_quad_order(quad_order, min_order=1, context="ParabolicProblem") if quad_order is not None else None
        )

    def _assemble_base_matrices(
        self, quad_order: int | None, mass_lumping: bool
    ) -> tuple[csc_matrix, csc_matrix, FloatArray]:
        M_base = assemble_matrix(self.space, self.mass_form, quad_order=quad_order)
        if mass_lumping:
            M_base = lump_mass_matrix(M_base, space=self.space)

        if isinstance(self.stiffness_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form)):
            A_base, b_dg = self.stiffness_form.assemble(self.space, quad_order=quad_order)
        else:
            A_base = assemble_matrix(self.space, self.stiffness_form, quad_order=quad_order)
            b_dg = np.zeros(self.space.n_dofs, dtype=np.float64)
        return M_base, A_base, b_dg

    def solve(
        self,
        u0: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray,
        t_span: tuple[float, float] = (0.0, 1.0),
        *,
        dt: float | None = None,
        n_steps: int | None = None,
        method: ParabolicMethod | str = "bdf2",
        theta: float | None = None,
        save_every: int = 1,
        save_times: Sequence[float] | FloatArray | None = None,
        initial_projection: InitialProjectionKind = "l2_bc",
        mass_lumping: bool = False,
        backend: SolverBackend | str = "auto",
        preconditioner: PreconditionerKind | str | None = "auto",
        refine_steps: RefineStepsSpec = "auto",
        quad_order: int | None = None,
        callback: Callable[[int, float, FloatArray], None] | None = None,
    ) -> TimeDependentResult:
        """Integrate the parabolic PDE over ``t_span = (t0, T)``.

        Parameters
        ----------
        u0 : float, callable, LinearForm, sequence of LinearForm, or np.ndarray
            Initial condition: scalar constant, callable ``u0(x, y[, z])``, ``LinearForm``
            (e.g. ``SourceLinearForm`` or ``PointSourceLinearForm`` Dirac pulse), or DOF vector.
        t_span : (float, float)
            Time interval ``(t0, T)`` with ``T > t0``.
        dt : float, optional
            Time step size (mutually exclusive with ``n_steps``). If ``(T - t0) / dt`` is not
            an integer, the final step is shortened to land on ``T`` exactly.
        n_steps : int, optional
            Number of uniform time steps (mutually exclusive with ``dt``).
        method : str, default "bdf2"
            Time integrator: ``"backward_euler"`` (``"be"``), ``"forward_euler"`` (``"fe"``),
            ``"crank_nicolson"`` (``"cn"``), ``"rannacher"``, ``"tr_bdf2"``, ``"bdf2"``,
            ``"bdf3"``, or ``"theta"``.
        theta : float, optional
            Implicit weight in ``[0, 1]`` when ``method="theta"``.
        save_every : int, default 1
            Save every ``save_every``-th step (initial and final times are always saved).
        save_times : sequence of float, optional
            Explicit target times in ``[t0, T]`` to record (linearly interpolated if between
            grid points). Mutually exclusive with ``save_every != 1``.
        initial_projection : {"l2_bc", "l2"}, default "l2_bc"
            How callable/constant ``u0`` is projected onto ``space``: ``"l2_bc"`` enforces
            essential/periodic BCs at ``t0`` during L2 projection (eliminating step-1 impulse
            for smooth time-dependent BCs); ``"l2"`` uses unconstrained L2 projection.
        mass_lumping : bool, default False
            If True, applies row-sum mass lumping (valid for linear nodal/P0 spaces).
        backend : {"auto", "scipy", "pardiso", "dense"}, default "auto"
            Direct linear solver backend (reused via :class:`~fem.FactorizedLinearSolver`).
        preconditioner : {None, "jacobi", "ruiz", "block_cholesky", "block_jacobi", "auto"}
            Preconditioner cached inside the factorized linear solver.
        refine_steps : int or "auto", default "auto"
            Iterative refinement iterations per linear solve.
        quad_order : int, optional
            Optional quadrature order override for this solve.
        callback : callable(step_idx, t, u_full), optional
            Optional user hook invoked after each completed time step.
        """
        canon_method, th = _normalize_method(method, theta)
        if initial_projection not in ("l2_bc", "l2"):
            raise ValueError(f"initial_projection must be 'l2_bc' or 'l2', got {initial_projection!r}.")
        if isinstance(save_every, bool) or not isinstance(save_every, (int, np.integer)) or int(save_every) < 1:
            raise ValueError(f"save_every must be an integer >= 1, got {save_every!r}.")
        save_every_i = int(save_every)
        if save_times is not None and save_every_i != 1:
            raise ValueError("Cannot specify both `save_times` and `save_every != 1`.")

        static_forms, reg_source, impulse_events = _partition_source_spec(self.source, self.space.mesh.dim)
        times_grid, dts = _build_time_grid(t_span, dt, n_steps)
        times_grid, dts, impulse_schedule, inserted_mask = _schedule_impulses_on_grid(times_grid, impulse_events)
        t0, t_end = float(times_grid[0]), float(times_grid[-1])
        total_steps = len(dts)

        target_save_times: FloatArray | None = None
        if save_times is not None:
            target_save_times = np.asarray(save_times, dtype=np.float64).ravel()
            if len(target_save_times) == 0:
                raise ValueError("save_times must be non-empty.")
            tol_st = 1e-12 * max(1.0, t_end - t0)
            if float(np.min(target_save_times)) < t0 - tol_st or float(np.max(target_save_times)) > t_end + tol_st:
                raise ValueError(f"All save_times must lie inside [{t0}, {t_end}].")
            target_save_times = np.sort(target_save_times)

        q_eff = (
            validate_quad_order(quad_order, min_order=1, context="ParabolicProblem.solve")
            if quad_order is not None
            else self.quad_order
        )
        kappa = getattr(self.stiffness_form, "kappa", None)

        engine: Any
        if self._is_ultra_weak:
            if mass_lumping:
                raise ValueError("mass_lumping=True is not supported for ultra-weak parabolic formulations.")
            assert self.test_space is not None
            assert isinstance(self.stiffness_form, UltraWeakPoissonForm)
            assert isinstance(self.mass_form, MassForm)
            engine = _UltraWeakParabolicEngine(
                self.space,
                self.test_space,
                self.stiffness_form,
                self.mass_form,
                self._uw_diffusivity,
                reg_source,
                self.bc,
                static_forms=static_forms,
                quad_order=q_eff,
                backend=backend,
                preconditioner=preconditioner,
                refine_steps=refine_steps,
            )
            uw_diag_mode = True
        else:
            M_base, A_base, b_dg_static = self._assemble_base_matrices(q_eff, mass_lumping)
            engine = _ParabolicOperatorEngine(
                self.space,
                M_base,
                A_base,
                b_dg_static,
                reg_source,
                self.bc,
                kappa,
                static_forms=static_forms,
                quad_order=q_eff,
                mass_lumping=mass_lumping,
                backend=backend,
                preconditioner=preconditioner,
                refine_steps=refine_steps,
            )
            uw_diag_mode = False

        imp_cache: dict[int, FloatArray] = {}
        imp_target_space = self.test_space if (uw_diag_mode and self.test_space is not None) else self.space

        try:
            st_prev = engine.eval_bc_state(t0)
            engine.sync_operators(st_prev)

            # Project initial condition
            if isinstance(u0, np.ndarray):
                u0_full = np.asarray(u0, dtype=np.float64)
                if u0_full.ndim != 1 or u0_full.shape[0] != self.space.n_dofs:
                    raise ValueError(
                        f"Initial DOF vector u0 has shape {u0_full.shape}, expected ({self.space.n_dofs},)."
                    )
                u0_full = u0_full.copy()
            else:
                bc_t0 = (
                    None
                    if (uw_diag_mode or initial_projection != "l2_bc")
                    else _resolve_bc_at_time(self.bc, t0, self.space, kappa)
                )
                u0_full = project_l2(
                    self.space,
                    u0,
                    mass_form=self.mass_form,
                    bc=bc_t0,
                    quad_order=q_eff,
                    mass_lumping=mass_lumping,
                    backend=backend,
                    preconditioner=preconditioner,
                    refine_steps=refine_steps,
                )

            y_curr = engine.to_y(u0_full)
            # Enforce exact periodic consistency if u0 was a user array
            if not uw_diag_mode and getattr(engine, "P", None) is not None:
                u0_full = engine.to_full(y_curr)

            if 0 in impulse_schedule:
                imp_vec0 = _assemble_impulse_vector(imp_target_space, impulse_schedule[0], t0, q_eff, imp_cache)
                y_curr = y_curr + engine.solve_impulse_jump(imp_vec0)
                u0_full = engine.to_full(y_curr)

            saved_times: list[float] = []
            saved_sols: list[FloatArray] = []
            st_ptr = 0

            def _record_interval(
                ta: float,
                ua: FloatArray,
                tb: float,
                ub: FloatArray,
                step_idx: int,
                orig_idx: int = 0,
                strict_upper: bool = False,
            ) -> None:
                nonlocal st_ptr
                if target_save_times is None:
                    should_save = (
                        (save_every_i == 1)
                        or (not inserted_mask[step_idx] and orig_idx % save_every_i == 0)
                        or (step_idx == total_steps)
                    )
                    if should_save:
                        saved_times.append(tb)
                        saved_sols.append(ub)
                    return
                tol_t = 1e-12 * max(1.0, t_end - t0)
                while st_ptr < len(target_save_times) and (
                    target_save_times[st_ptr] < tb - tol_t if strict_upper else target_save_times[st_ptr] <= tb + tol_t
                ):
                    ts = float(target_save_times[st_ptr])
                    if abs(ts - ta) <= tol_t:
                        u_interp = ua.copy()
                    elif abs(ts - tb) <= tol_t:
                        u_interp = ub.copy()
                    else:
                        w = (ts - ta) / (tb - ta)
                        u_interp = (1.0 - w) * ua + w * ub
                    saved_times.append(ts)
                    saved_sols.append(u_interp)
                    st_ptr += 1

            if target_save_times is None:
                saved_times.append(t0)
                saved_sols.append(u0_full.copy())
            else:
                tol_t = 1e-12 * max(1.0, t_end - t0)
                while st_ptr < len(target_save_times) and target_save_times[st_ptr] <= t0 + tol_t:
                    saved_times.append(float(target_save_times[st_ptr]))
                    saved_sols.append(u0_full.copy())
                    st_ptr += 1

            if callback is not None:
                callback(0, t0, u0_full)

            # Helper: single TR-BDF2 step from (t_a, y_a, st_a, b_a) -> (t_b, y_b, st_b, b_b)
            def _tr_bdf2_step(
                t_a: float, t_b: float, y_a: FloatArray, st_a: Any, b_a: FloatArray | None
            ) -> tuple[FloatArray, Any, FloatArray]:
                dt_k = t_b - t_a
                t_star = t_a + _TR_BDF2_GAMMA * dt_k
                d_dt = _TR_BDF2_D * dt_k

                # Stage 1: Trapezoidal step t_a -> t_star
                if b_a is None:
                    b_a = engine.eval_total_rhs_y(t_a, st_a)
                rhs_1_base = engine.apply_M(y_a) - d_dt * engine.apply_A(y_a)

                st_star = engine.eval_bc_state(t_star)
                states_box = [y_a]
                engine.sync_operators(st_star, states_box)
                y_a_synced = states_box[0]
                if y_a_synced is not y_a:
                    rhs_1_base = engine.apply_M(y_a_synced) - d_dt * engine.apply_A(y_a_synced)
                b_star = engine.eval_total_rhs_y(t_star, st_star)
                rhs_1 = rhs_1_base + d_dt * (b_a + b_star)
                y_star = engine.solve_step(d_dt, rhs_1, st_star)

                # Stage 2: BDF2 step (t_a, t_star) -> t_b (same alpha = d_dt!)
                st_b = engine.eval_bc_state(t_b)
                states_box2 = [y_a_synced, y_star]
                engine.sync_operators(st_b, states_box2)
                y_a_s2, y_star_s2 = states_box2
                b_b = engine.eval_total_rhs_y(t_b, st_b)
                rhs_2 = engine.apply_M(_TR_BDF2_W_STAR * y_star_s2 + _TR_BDF2_W_N * y_a_s2) + d_dt * b_b
                y_b = engine.solve_step(d_dt, rhs_2, st_b)
                return y_b, st_b, b_b

            # History ring buffer for BDF2/BDF3 and cached previous RHS for theta/CN/TR-BDF2
            y_hist: list[FloatArray] = [y_curr]
            t_hist: list[float] = [t0]
            b_prev_y: FloatArray | None = None
            u_prev_full: FloatArray = u0_full
            startup_alpha_to_drop: float | None = None
            substep_age = 0
            orig_step_idx = 0

            for step in range(total_steps):
                t_n = float(times_grid[step])
                t_np1 = float(times_grid[step + 1])
                dt_n = t_np1 - t_n

                if canon_method == "backward_euler":
                    st_next = engine.eval_bc_state(t_np1)
                    box = [y_curr]
                    engine.sync_operators(st_next, box)
                    y_curr = box[0]
                    b_next = engine.eval_total_rhs_y(t_np1, st_next)
                    rhs = engine.apply_M(y_curr) + dt_n * b_next
                    y_next = engine.solve_step(dt_n, rhs, st_next)
                    st_prev = st_next

                elif canon_method == "forward_euler":
                    if b_prev_y is None:
                        b_prev_y = engine.eval_total_rhs_y(t_n, st_prev)
                    rhs = engine.apply_M(y_curr) - dt_n * engine.apply_A(y_curr) + dt_n * b_prev_y
                    st_next = engine.eval_bc_state(t_np1)
                    box = [y_curr]
                    engine.sync_operators(st_next, box)
                    if box[0] is not y_curr:
                        y_curr = box[0]
                        b_prev_y = engine.eval_total_rhs_y(t_n, st_prev)
                        rhs = engine.apply_M(y_curr) - dt_n * engine.apply_A(y_curr) + dt_n * b_prev_y
                    y_next = engine.solve_step(0.0, rhs, st_next)
                    st_prev = st_next
                    b_prev_y = None

                elif canon_method in ("crank_nicolson", "theta") or (canon_method == "rannacher" and substep_age >= 1):
                    if b_prev_y is None:
                        b_prev_y = engine.eval_total_rhs_y(t_n, st_prev)
                    one_m_th = 1.0 - th
                    rhs_base = engine.apply_M(y_curr) - (one_m_th * dt_n) * engine.apply_A(y_curr)
                    st_next = engine.eval_bc_state(t_np1)
                    box = [y_curr]
                    engine.sync_operators(st_next, box)
                    if box[0] is not y_curr:
                        y_curr = box[0]
                        b_prev_y = engine.eval_total_rhs_y(t_n, st_prev)
                        rhs_base = engine.apply_M(y_curr) - (one_m_th * dt_n) * engine.apply_A(y_curr)
                    b_next = engine.eval_total_rhs_y(t_np1, st_next)
                    rhs = rhs_base + dt_n * (th * b_next + one_m_th * b_prev_y)
                    y_next = engine.solve_step(th * dt_n, rhs, st_next)
                    st_prev = st_next
                    b_prev_y = b_next

                elif canon_method == "rannacher" and substep_age == 0:
                    # Two half-steps of Backward Euler with step dt_n / 2 (reuses CN matrix M + 0.5*dt*A!)
                    dt_half = 0.5 * dt_n
                    t_mid = t_n + dt_half

                    st_mid = engine.eval_bc_state(t_mid)
                    box1 = [y_curr]
                    engine.sync_operators(st_mid, box1)
                    y_curr = box1[0]
                    b_mid = engine.eval_total_rhs_y(t_mid, st_mid)
                    y_mid = engine.solve_step(dt_half, engine.apply_M(y_curr) + dt_half * b_mid, st_mid)

                    st_next = engine.eval_bc_state(t_np1)
                    box2 = [y_mid]
                    engine.sync_operators(st_next, box2)
                    y_mid = box2[0]
                    b_next = engine.eval_total_rhs_y(t_np1, st_next)
                    y_next = engine.solve_step(dt_half, engine.apply_M(y_mid) + dt_half * b_next, st_next)
                    st_prev = st_next
                    b_prev_y = b_next

                elif canon_method == "tr_bdf2":
                    y_next, st_prev, b_prev_y = _tr_bdf2_step(t_n, t_np1, y_curr, st_prev, b_prev_y)

                elif canon_method == "bdf2":
                    if substep_age == 0:
                        y_next, st_prev, b_prev_y = _tr_bdf2_step(t_n, t_np1, y_curr, st_prev, b_prev_y)
                        startup_alpha_to_drop = _TR_BDF2_D * dt_n
                    else:
                        if startup_alpha_to_drop is not None:
                            engine.drop_solver(startup_alpha_to_drop)
                            startup_alpha_to_drop = None
                        alpha_bdf, w_bdf = _bdf_coeffs([t_np1, t_hist[-1], t_hist[-2]])
                        st_next = engine.eval_bc_state(t_np1)
                        box = [y_hist[-1], y_hist[-2]]
                        engine.sync_operators(st_next, box)
                        y_hist[-1], y_hist[-2] = box
                        b_next = engine.eval_total_rhs_y(t_np1, st_next)
                        rhs = engine.apply_M(w_bdf[0] * y_hist[-1] + w_bdf[1] * y_hist[-2]) + alpha_bdf * b_next
                        y_next = engine.solve_step(alpha_bdf, rhs, st_next)
                        st_prev = st_next
                        b_prev_y = b_next

                elif canon_method == "bdf3":
                    if substep_age < 2:
                        y_next, st_prev, b_prev_y = _tr_bdf2_step(t_n, t_np1, y_curr, st_prev, b_prev_y)
                        startup_alpha_to_drop = _TR_BDF2_D * dt_n
                    else:
                        if startup_alpha_to_drop is not None:
                            engine.drop_solver(startup_alpha_to_drop)
                            startup_alpha_to_drop = None
                        alpha_bdf, w_bdf = _bdf_coeffs([t_np1, t_hist[-1], t_hist[-2], t_hist[-3]])
                        st_next = engine.eval_bc_state(t_np1)
                        box = [y_hist[-1], y_hist[-2], y_hist[-3]]
                        engine.sync_operators(st_next, box)
                        y_hist[-1], y_hist[-2], y_hist[-3] = box
                        b_next = engine.eval_total_rhs_y(t_np1, st_next)
                        rhs = (
                            engine.apply_M(w_bdf[0] * y_hist[-1] + w_bdf[1] * y_hist[-2] + w_bdf[2] * y_hist[-3])
                            + alpha_bdf * b_next
                        )
                        y_next = engine.solve_step(alpha_bdf, rhs, st_next)
                        st_prev = st_next
                        b_prev_y = b_next
                else:
                    raise RuntimeError(f"Unhandled method '{canon_method}'.")

                y_curr = y_next
                substep_age += 1
                if not inserted_mask[step + 1]:
                    orig_step_idx += 1

                if canon_method in ("bdf2", "bdf3"):
                    y_hist.append(y_curr)
                    t_hist.append(t_np1)
                    max_keep = 3 if canon_method == "bdf3" else 2
                    if len(y_hist) > max_keep:
                        y_hist.pop(0)
                        t_hist.pop(0)

                if (step + 1) in impulse_schedule:
                    if target_save_times is not None:
                        tol_t = 1e-12 * max(1.0, t_end - t0)
                        if st_ptr < len(target_save_times) and target_save_times[st_ptr] < t_np1 - tol_t:
                            u_pre_full = engine.to_full(y_curr)
                            _record_interval(
                                t_n, u_prev_full, t_np1, u_pre_full, step + 1, orig_step_idx, strict_upper=True
                            )
                    box_imp = [y_curr]
                    engine.sync_operators(st_prev, box_imp)
                    y_curr = box_imp[0]
                    imp_vec = _assemble_impulse_vector(
                        imp_target_space, impulse_schedule[step + 1], t_np1, q_eff, imp_cache
                    )
                    y_curr = y_curr + engine.solve_impulse_jump(imp_vec)
                    substep_age = 0
                    b_prev_y = None
                    if canon_method in ("bdf2", "bdf3"):
                        y_hist = [y_curr]
                        t_hist = [t_np1]

                should_save_step = (
                    (save_every_i == 1)
                    or (not inserted_mask[step + 1] and orig_step_idx % save_every_i == 0)
                    or ((step + 1) == total_steps)
                )
                need_full = (callback is not None) or (target_save_times is not None) or should_save_step
                if need_full:
                    u_curr_full = engine.to_full(y_curr)
                    _record_interval(t_n, u_prev_full, t_np1, u_curr_full, step + 1, orig_step_idx)
                    if callback is not None:
                        callback(step + 1, t_np1, u_curr_full)
                    u_prev_full = u_curr_full

            dt_out: float | FloatArray = (
                float(dts[0]) if np.allclose(dts, dts[0], rtol=1e-12, atol=1e-15) else dts.copy()
            )
            return TimeDependentResult(
                times=np.asarray(saved_times, dtype=np.float64),
                solutions=np.stack(saved_sols, axis=0),
                space=self.space,
                method=canon_method,
                n_steps=total_steps,
                dt=dt_out,
            )
        finally:
            engine.close()


class HeatEquation(ParabolicProblem):
    """Heat transfer / advection-diffusion-reaction parabolic PDE problem:

        capacity(x) * du/dt + velocity(x) . grad(u) - div(diffusivity(x) grad(u)) + reaction(x) * u = source(x, t)

    Automatically selects ``PoissonForm`` (pure conduction), ``AdvectionDiffusionForm``
    (with convection and/or reaction), or ``DGPoissonSIPGForm`` / ``DGPoissonRDGP0Form``
    for discontinuous Galerkin spaces.

    Boundary-condition physical conventions:
    - ``DirichletBC(V, T_wall, tag=...)``: prescribed temperature ``u = T_wall`` (automatically
      propagates ``diffusivity`` to weak Nitsche/Penalty Dirichlet methods).
    - ``NeumannBC(V, q_n, tag=...)``: prescribed normal heat flux ``(diffusivity grad u) . n = q_n``.
    - ``RobinBC(V, alpha=h, value=h * T_inf, tag=...)``: convective cooling
      ``(diffusivity grad u) . n + h u = h T_inf``.
    """

    def __init__(
        self,
        space: FunctionSpace | SpacePair,
        diffusivity: CoeffOrTensor = 1.0,
        *,
        capacity: ScalarOrFn = 1.0,
        velocity: VectorCoeff | None = None,
        reaction: ScalarOrFn = 0.0,
        source: TimeSourceSpec = None,
        bc: BCSpec = None,
        dg_penalty: float = 10.0,
        test_norm: TestNormKind = "h2",
        quad_order: int | None = None,
    ) -> None:
        self.diffusivity = diffusivity
        self.capacity = capacity
        self.velocity = velocity
        self.reaction = reaction

        has_vel = velocity is not None
        has_react = callable(reaction) or float(reaction) != 0.0

        if isinstance(space, (tuple, list)):
            if has_vel or has_react:
                raise ValueError(
                    "Ultra-weak HeatEquation((trial_space, test_space)) currently supports pure diffusion "
                    "(velocity=None, reaction=0.0)."
                )
            if not isinstance(diffusivity, (float, int, np.floating, np.integer)) or float(diffusivity) <= 0.0:
                raise ValueError(
                    f"Ultra-weak HeatEquation requires a positive scalar diffusivity, got {diffusivity!r}."
                )
            stiff_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm = (
                UltraWeakPoissonForm(test_norm=test_norm)
            )
            super().__init__(
                space,
                stiffness_form=stiff_form,
                mass_form=MassForm(coeff=capacity),
                source=source,
                bc=bc,
                quad_order=quad_order,
            )
            self._uw_diffusivity = float(diffusivity)
            return

        el = space.element
        if el.dof_layout.discontinuous or el.name == "Morley":
            if has_vel or has_react:
                raise ValueError(
                    f"HeatEquation with element '{el.name}' currently supports pure diffusion "
                    "(velocity=None, reaction=0.0); pass a custom stiffness_form to ParabolicProblem for DG advection."
                )
            if el.degree == 0:
                if not isinstance(diffusivity, (float, int, np.floating, np.integer)):
                    raise ValueError("DG_P0/DG_Q0 HeatEquation requires a positive scalar diffusivity.")
                stiff_form = DGPoissonRDGP0Form(penalty=dg_penalty, kappa=float(diffusivity))
            else:
                stiff_form = DGPoissonSIPGForm(penalty=dg_penalty, kappa=diffusivity)
        elif has_vel or has_react:
            stiff_form = AdvectionDiffusionForm(diffusivity=diffusivity, velocity=velocity, reaction=reaction)
        else:
            stiff_form = PoissonForm(kappa=diffusivity)

        super().__init__(
            space,
            stiffness_form=stiff_form,
            mass_form=MassForm(coeff=capacity),
            source=source,
            bc=bc,
            quad_order=quad_order,
        )


def solve_parabolic(
    space: FunctionSpace | SpacePair,
    u0: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray,
    t_span: tuple[float, float] = (0.0, 1.0),
    *,
    dt: float | None = None,
    n_steps: int | None = None,
    stiffness_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm | None = None,
    mass_form: BilinearForm | None = None,
    source: TimeSourceSpec = None,
    bc: BCSpec = None,
    method: ParabolicMethod | str = "bdf2",
    theta: float | None = None,
    save_every: int = 1,
    save_times: Sequence[float] | FloatArray | None = None,
    initial_projection: InitialProjectionKind = "l2_bc",
    mass_lumping: bool = False,
    backend: SolverBackend | str = "auto",
    preconditioner: PreconditionerKind | str | None = "auto",
    refine_steps: RefineStepsSpec = "auto",
    quad_order: int | None = None,
    callback: Callable[[int, float, FloatArray], None] | None = None,
) -> TimeDependentResult:
    """Functional shortcut for :class:`ParabolicProblem`."""
    prob = ParabolicProblem(
        space, stiffness_form=stiffness_form, mass_form=mass_form, source=source, bc=bc, quad_order=quad_order
    )
    return prob.solve(
        u0,
        t_span=t_span,
        dt=dt,
        n_steps=n_steps,
        method=method,
        theta=theta,
        save_every=save_every,
        save_times=save_times,
        initial_projection=initial_projection,
        mass_lumping=mass_lumping,
        backend=backend,
        preconditioner=preconditioner,
        refine_steps=refine_steps,
        quad_order=quad_order,
        callback=callback,
    )
