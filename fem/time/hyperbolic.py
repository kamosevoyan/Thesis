"""Time-dependent second-order hyperbolic PDE solvers (2D/3D wave equations, vibrating plates).

Solves semi-discrete Method-of-Lines systems:

    M d^2u/dt^2 + C du/dt + A(t) u = b(t),   u(t_0) = u_0,  du/dt(t_0) = v_0

with arbitrary spatial finite element spaces (Lagrange 2D/3D, Hermite, C1/C2 straight & curved,
nonconforming, DG SIPG/RDG-P0, and ultra-weak Petrov-Galerkin `(trial_space, test_space)` pairs),
general static or time-dependent boundary conditions (strong, weak Nitsche/Penalty, Neumann, Robin,
Sommerfeld `AbsorbingBC`, Periodic, Lagrange-multiplier, Clamped/SimplySupported, Composite), and
reusable preconditioned sparse factorizations.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from scipy.sparse import bmat, csc_matrix, diags, vstack
from scipy.sparse.linalg import eigsh

from fem.assembly import assemble_matrix, assemble_vector
from fem.bc.conditions import AbsorbingBC, BoundaryCondition, CompositeBC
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
from fem.reference.quadrature import validate_quad_order
from fem.solvers.linear import FactorizedLinearSolver
from fem.time.impulse import _assemble_impulse_vector, _partition_source_spec, _schedule_impulses_on_grid
from fem.time.parabolic import (
    _alpha_key,
    _bc_essential_time_flag,
    _bc_time_flags,
    _bind_bc_instance,
    _build_time_grid,
    _csc_matrices_equal,
    _field_is_time_dependent,
    _resolve_bc_at_time,
    _VolumeSourceCache,
)
from fem.time.projection import _extract_essential_bc, lump_mass_matrix, project_l2
from fem.time.result import TimeDependentResult, bind_space_time_field, classify_time_callable

if TYPE_CHECKING:
    from collections.abc import Callable

    from fem.forms.bilinear import BilinearForm
    from fem.space.function_space import FunctionSpace
    from fem.typing import (
        BCSpec,
        CoeffOrTensor,
        FloatArray,
        HyperbolicMethod,
        InitialProjectionKind,
        IntArray,
        PreconditionerKind,
        RefineStepsSpec,
        ScalarOrFn,
        SolverBackend,
        SpacePair,
        TestNormKind,
        TimeSourceSpec,
    )

_HYPERBOLIC_METHOD_ALIASES: dict[str, str] = {
    "newmark": "newmark",
    "trapezoidal": "newmark",
    "average_acceleration": "newmark",
    "crank_nicolson": "newmark",
    "generalized_alpha": "generalized_alpha",
    "gen_alpha": "generalized_alpha",
    "chung_hulbert": "generalized_alpha",
    "hht_alpha": "hht_alpha",
    "hht": "hht_alpha",
    "bathe": "bathe",
    "leapfrog": "leapfrog",
    "verlet": "leapfrog",
    "velocity_verlet": "leapfrog",
    "central_difference": "leapfrog",
    "explicit": "leapfrog",
    "rk4": "rk4",
}

_BATHE_GAMMA = 2.0 - float(np.sqrt(2.0))


@dataclass(frozen=True)
class _AlphaParams:
    """Normalized parameters for Newmark / Generalized-alpha / HHT-alpha."""

    alpha_m: float
    alpha_f: float
    gamma: float
    beta: float


def _normalize_hyperbolic_method(
    method: HyperbolicMethod | str,
    *,
    beta: float | None = None,
    gamma: float | None = None,
    rho_inf: float | None = None,
    alpha_f: float | None = None,
) -> tuple[str, _AlphaParams | None]:
    """Validate and resolve hyperbolic time-integration method and parameters."""
    key = method.lower().strip()
    if key not in _HYPERBOLIC_METHOD_ALIASES:
        valid = ("newmark", "generalized_alpha", "hht_alpha", "bathe", "leapfrog", "rk4")
        raise ValueError(f"Unknown hyperbolic time-integration method '{method}'. Expected one of {valid}.")
    canon = _HYPERBOLIC_METHOD_ALIASES[key]

    if canon == "newmark":
        if rho_inf is not None or alpha_f is not None:
            raise ValueError("`rho_inf` and `alpha_f` are not used with method='newmark'; pass `beta` and `gamma`.")
        b_val = 0.25 if beta is None else float(beta)
        g_val = 0.5 if gamma is None else float(gamma)
        if b_val < 0.0 or g_val < 0.0:
            raise ValueError(
                f"Newmark parameters must satisfy beta >= 0 and gamma >= 0, got beta={b_val}, gamma={g_val}."
            )
        if b_val == 0.0:
            if abs(g_val - 0.5) > 1e-14:
                raise ValueError(
                    f"Explicit Newmark (beta=0) requires gamma=0.5 (central difference / leapfrog), got gamma={g_val}."
                )
            return "leapfrog", None
        return "newmark", _AlphaParams(alpha_m=0.0, alpha_f=0.0, gamma=g_val, beta=b_val)

    if canon == "generalized_alpha":
        if beta is not None or gamma is not None or alpha_f is not None:
            raise ValueError("method='generalized_alpha' is parameterized by `rho_inf` in [0, 1].")
        r_val = 0.8 if rho_inf is None else float(rho_inf)
        if not (0.0 <= r_val <= 1.0):
            raise ValueError(f"rho_inf must satisfy 0.0 <= rho_inf <= 1.0, got {r_val}.")
        am = (2.0 * r_val - 1.0) / (r_val + 1.0)
        af = r_val / (r_val + 1.0)
        gam = 0.5 - am + af
        bet = 0.25 * (1.0 - am + af) ** 2
        return "generalized_alpha", _AlphaParams(alpha_m=am, alpha_f=af, gamma=gam, beta=bet)

    if canon == "hht_alpha":
        if beta is not None or gamma is not None or rho_inf is not None:
            raise ValueError("method='hht_alpha' is parameterized by `alpha_f` in [0, 1/3].")
        af_val = 0.05 if alpha_f is None else float(alpha_f)
        if not (0.0 <= af_val <= 1.0 / 3.0 + 1e-12):
            raise ValueError(f"HHT-alpha parameter alpha_f must satisfy 0.0 <= alpha_f <= 1/3, got {af_val}.")
        af_val = min(af_val, 1.0 / 3.0)
        gam = 0.5 + af_val
        bet = 0.25 * (1.0 + af_val) ** 2
        return "hht_alpha", _AlphaParams(alpha_m=0.0, alpha_f=af_val, gamma=gam, beta=bet)

    if beta is not None or gamma is not None or rho_inf is not None or alpha_f is not None:
        raise ValueError(f"Parameters beta/gamma/rho_inf/alpha_f are not applicable to method='{method}'.")
    return canon, None


def _pair_key(c_c: float, c_a: float) -> tuple[float, float]:
    """Relative cache key for `(M + c_C * C + c_A * A)` factorizations."""
    return (_alpha_key(c_c), _alpha_key(c_a))


def _bc_hyperbolic_time_flags(bc_spec: BCSpec, dim: int) -> tuple[bool, bool]:
    """Inspect BC spec for time-varying values or matrices, including `AbsorbingBC`."""
    has_val, has_mat = _bc_time_flags(bc_spec, dim)
    if bc_spec is None or callable(bc_spec):
        return has_val, has_mat

    items = list(bc_spec) if isinstance(bc_spec, (list, tuple)) else [bc_spec]

    def _inspect_abs(obj: object) -> None:
        nonlocal has_val, has_mat
        if isinstance(obj, CompositeBC):
            for sub in obj.damping_bcs:
                _inspect_abs(sub)
            return
        if isinstance(obj, AbsorbingBC):
            if _field_is_time_dependent(obj.coeff, dim):
                has_mat = True
                has_val = True
            if _field_is_time_dependent(obj.value, dim):
                has_val = True

    for it in items:
        _inspect_abs(it)
    return has_val, has_mat


_BC_T = TypeVar("_BC_T", bound=BoundaryCondition)


def _bind_hyperbolic_bc_instance(
    obj: _BC_T, t: float, dim: int, kappa: CoeffOrTensor | None, absorbing_coeff: ScalarOrFn | None
) -> _BC_T:
    """Bind time `t` and propagate `kappa` (Nitsche/Penalty) and `absorbing_coeff` (AbsorbingBC)."""
    if isinstance(obj, CompositeBC):
        c_comp = copy.copy(obj)
        c_comp.weak_bcs = [_bind_hyperbolic_bc_instance(w, t, dim, kappa, absorbing_coeff) for w in c_comp.weak_bcs]
        c_comp.damping_bcs = [
            _bind_hyperbolic_bc_instance(d, t, dim, kappa, absorbing_coeff) for d in c_comp.damping_bcs
        ]
        c_comp.strong_bcs = [_bind_hyperbolic_bc_instance(s, t, dim, kappa, absorbing_coeff) for s in c_comp.strong_bcs]
        c_comp.saddle_bcs = [_bind_hyperbolic_bc_instance(s, t, dim, kappa, absorbing_coeff) for s in c_comp.saddle_bcs]
        c_comp.periodic_bcs = list(c_comp.periodic_bcs)
        return c_comp

    if isinstance(obj, AbsorbingBC):
        c_abs = copy.copy(obj)
        if not getattr(c_abs, "_coeff_explicit", False) and absorbing_coeff is not None:
            c_abs.coeff = absorbing_coeff
        c_abs.coeff = bind_space_time_field(c_abs.coeff, t, dim)
        c_abs.value = bind_space_time_field(c_abs.value, t, dim)
        return c_abs

    return _bind_bc_instance(obj, t, dim, kappa)


def _resolve_hyperbolic_bc_at_time(
    bc_spec: BCSpec, t: float, space: FunctionSpace, kappa: CoeffOrTensor | None, absorbing_coeff: ScalarOrFn | None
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
        bound = [_bind_hyperbolic_bc_instance(b, t, dim, kappa, absorbing_coeff) for b in raw]
        return CompositeBC(space, bound)
    if isinstance(raw, BoundaryCondition):
        bound_one = _bind_hyperbolic_bc_instance(raw, t, dim, kappa, absorbing_coeff)
        return bound_one if isinstance(bound_one, CompositeBC) else CompositeBC(space, [bound_one])
    raise TypeError(
        f"bc must be None, a BoundaryCondition, a sequence of BoundaryConditions, or a callable(t); "
        f"got {type(raw).__name__}."
    )


def _is_diagonal_csc(mat: csc_matrix | None) -> bool:
    if mat is None or mat.nnz == 0:
        return True
    coo = mat.tocoo()
    return bool(np.all(coo.row == coo.col))


def _square_field(fn: ScalarOrFn) -> ScalarOrFn:
    if callable(fn):
        return lambda *coords, _f=fn: np.asarray(_f(*coords), dtype=np.float64) ** 2
    val = float(fn)
    return val * val


def _impedance_field(wave_speed: ScalarOrFn, density: ScalarOrFn) -> ScalarOrFn:
    """Compute outgoing acoustic impedance `c(x) * sqrt(density(x))`."""
    if not callable(wave_speed) and not callable(density):
        return float(wave_speed) * float(np.sqrt(float(density)))

    def _imp(*coords: FloatArray) -> FloatArray:
        pts = np.stack([np.asarray(c, dtype=np.float64) for c in coords], axis=-1)
        c_v = eval_scalar_field(wave_speed, pts)
        rho_v = eval_scalar_field(density, pts)
        return c_v * np.sqrt(rho_v)

    return _imp


def _has_zero_matrix(M: csc_matrix | None) -> bool:
    return M is None or M.nnz == 0


@dataclass
class _HyperbolicBCState:
    """Evaluated hyperbolic BC data at time `t` in full and transformed coordinates."""

    t: float
    A_w: csc_matrix | None
    C_w: csc_matrix | None
    b_w: FloatArray
    P: csc_matrix | None
    Q: csc_matrix | None
    bc_dofs: IntArray
    bc_vals: FloatArray
    B_full: csc_matrix | None
    d_rhs: FloatArray | None


class _HyperbolicOperatorEngine:
    """Manages transformed `(M_y, C_y, A_y)` matrices, BC states, and cached factorized solvers."""

    def __init__(
        self,
        space: FunctionSpace,
        M_base: csc_matrix,
        C_base: csc_matrix | None,
        A_base: csc_matrix,
        b_dg_static: FloatArray,
        source_spec: Any,
        bc_spec: BCSpec,
        kappa: CoeffOrTensor | None,
        absorbing_coeff: ScalarOrFn | None,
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
        self.C_base = None if _has_zero_matrix(C_base) else C_base
        self.A_base = A_base
        self.b_dg_static = b_dg_static
        self.source_spec = source_spec
        self.static_forms = tuple(static_forms)
        self.bc_spec = bc_spec
        self.kappa = kappa
        self.absorbing_coeff = absorbing_coeff
        self.quad_order = quad_order
        self.mass_lumping = mass_lumping
        self.backend = backend
        self.preconditioner = preconditioner
        self.refine_steps = refine_steps

        # Source cache
        self._vol_cache: _VolumeSourceCache | None = None
        self._src_kind: str = "static"
        self._b_src_static: FloatArray = b_dg_static.copy()
        self._init_source()

        # BC time-dependence flags
        self._bc_is_factory = callable(bc_spec)
        self._bc_has_time_vals, self._bc_has_time_mat = _bc_hyperbolic_time_flags(bc_spec, self.dim)
        self._bc_has_time_essential = _bc_essential_time_flag(bc_spec, self.dim)
        self._static_bc_state: _HyperbolicBCState | None = None
        self._static_bc_vals: FloatArray = np.zeros(0, dtype=np.float64)
        self._static_d_rhs: FloatArray | None = None

        # Cached transformed matrices & factorized solvers
        self.P: csc_matrix | None = None
        self.Q: csc_matrix | None = None
        self.bc_dofs: IntArray = np.zeros(0, dtype=np.int64)
        self.A_w: csc_matrix | None = None
        self.C_w: csc_matrix | None = None
        self.B_full: csc_matrix | None = None
        self.B_y: csc_matrix | None = None
        self.B_elim: csc_matrix | None = None
        self.M_y: csc_matrix = M_base
        self.C_y: csc_matrix | None = self.C_base
        self.A_y: csc_matrix = A_base
        self._D_keep: csc_matrix | None = None
        self._D_bc: csc_matrix | None = None
        self._solvers: dict[tuple[float, float], tuple[csc_matrix, FactorizedLinearSolver | None]] = {}
        self._diag_mass_only: bool = False
        self._diag_mass_damp: bool = False
        self._initialized: bool = False
        self._synced_state: _HyperbolicBCState | None = None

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

    def eval_bc_state(self, t: float) -> _HyperbolicBCState:
        if not self._bc_has_time_vals and not self._bc_has_time_mat and self._static_bc_state is not None:
            return self._static_bc_state

        comp = _resolve_hyperbolic_bc_at_time(self.bc_spec, t, self.space, self.kappa, self.absorbing_coeff)
        if comp is None:
            st = _HyperbolicBCState(
                t=float(t),
                A_w=None,
                C_w=None,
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

        b_w = np.zeros(self.n_full, dtype=np.float64)
        if comp.weak_bcs:
            if self._initialized and not self._bc_has_time_mat and not self._bc_is_factory:
                A_w = self.A_w
                b_w = b_w + comp.build_boundary_rhs()
            else:
                A_w, b_wi = comp.build_boundary_terms()
                if A_w.nnz == 0:
                    A_w = None
                b_w = b_w + b_wi
        else:
            A_w = None

        if comp.damping_bcs:
            if self._initialized and not self._bc_has_time_mat and not self._bc_is_factory:
                C_w = self.C_w
                b_w = b_w + comp.build_damping_rhs()
            else:
                C_w, b_di = comp.build_damping_terms()
                if C_w.nnz == 0:
                    C_w = None
                b_w = b_w + b_di
        else:
            C_w = None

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

        st = _HyperbolicBCState(
            t=float(t),
            A_w=A_w,
            C_w=C_w,
            b_w=b_w,
            P=P,
            Q=Q,
            bc_dofs=bc_dofs,
            bc_vals=bc_vals,
            B_full=B_full,
            d_rhs=d_rhs,
        )
        if not self._bc_has_time_vals and not self._bc_has_time_mat:
            self._static_bc_state = st
        return st

    def eval_bc_time_derivs(
        self, t: float, st_t: _HyperbolicBCState, dt_scale: float
    ) -> tuple[FloatArray, FloatArray, FloatArray | None, FloatArray | None]:
        """Compute `(v_bc, a_bc, d_dot, d_ddot)` for time-varying essential/saddle BCs at time `t`."""
        n_bc = len(st_t.bc_vals)
        d_zero = None if st_t.d_rhs is None else np.zeros_like(st_t.d_rhs)
        if not self._bc_has_time_essential or (n_bc == 0 and st_t.d_rhs is None):
            return np.zeros(n_bc, dtype=np.float64), np.zeros(n_bc, dtype=np.float64), d_zero, d_zero

        def _valid_st(cand: _HyperbolicBCState) -> bool:
            return (
                len(cand.bc_vals) == n_bc
                and bool(np.all(np.isfinite(cand.bc_vals)))
                and (
                    st_t.d_rhs is None
                    or (
                        cand.d_rhs is not None
                        and len(cand.d_rhs) == len(st_t.d_rhs)
                        and bool(np.all(np.isfinite(cand.d_rhs)))
                    )
                )
            )

        # 5-point O(eps^4) central stencil with optimal float64 step for 2nd derivatives (~1e-11 accuracy)
        eps = 2e-3
        try:
            st_m2 = self.eval_bc_state(t - 2.0 * eps)
            st_m1 = self.eval_bc_state(t - eps)
            st_p1 = self.eval_bc_state(t + eps)
            st_p2 = self.eval_bc_state(t + 2.0 * eps)
            if _valid_st(st_m2) and _valid_st(st_m1) and _valid_st(st_p1) and _valid_st(st_p2):
                v_bc = (st_m2.bc_vals - 8.0 * st_m1.bc_vals + 8.0 * st_p1.bc_vals - st_p2.bc_vals) / (12.0 * eps)
                a_bc = (
                    -st_m2.bc_vals + 16.0 * st_m1.bc_vals - 30.0 * st_t.bc_vals + 16.0 * st_p1.bc_vals - st_p2.bc_vals
                ) / (12.0 * eps * eps)
                d_dot: FloatArray | None
                d_ddot: FloatArray | None
                if st_t.d_rhs is not None:
                    assert st_m2.d_rhs is not None and st_m1.d_rhs is not None
                    assert st_p1.d_rhs is not None and st_p2.d_rhs is not None
                    d_dot = (st_m2.d_rhs - 8.0 * st_m1.d_rhs + 8.0 * st_p1.d_rhs - st_p2.d_rhs) / (12.0 * eps)
                    d_ddot = (
                        -st_m2.d_rhs + 16.0 * st_m1.d_rhs - 30.0 * st_t.d_rhs + 16.0 * st_p1.d_rhs - st_p2.d_rhs
                    ) / (12.0 * eps * eps)
                else:
                    d_dot, d_ddot = d_zero, d_zero
                return v_bc, a_bc, d_dot, d_ddot
        except Exception:
            pass

        # Fallback: 4-point O(eps^2) forward stencil when t - eps is outside domain (e.g. t0 = 0 with sqrt(t))
        eps_f = 1e-4 * max(1.0, min(1.0, abs(dt_scale)))
        try:
            st_1 = self.eval_bc_state(t + eps_f)
            st_2 = self.eval_bc_state(t + 2.0 * eps_f)
            st_3 = self.eval_bc_state(t + 3.0 * eps_f)
            if _valid_st(st_1) and _valid_st(st_2) and _valid_st(st_3):
                v_bc = (-11.0 * st_t.bc_vals + 18.0 * st_1.bc_vals - 9.0 * st_2.bc_vals + 2.0 * st_3.bc_vals) / (
                    6.0 * eps_f
                )
                a_bc = (2.0 * st_t.bc_vals - 5.0 * st_1.bc_vals + 4.0 * st_2.bc_vals - st_3.bc_vals) / (eps_f * eps_f)
                if st_t.d_rhs is not None:
                    assert st_1.d_rhs is not None and st_2.d_rhs is not None and st_3.d_rhs is not None
                    d_dot = (-11.0 * st_t.d_rhs + 18.0 * st_1.d_rhs - 9.0 * st_2.d_rhs + 2.0 * st_3.d_rhs) / (
                        6.0 * eps_f
                    )
                    d_ddot = (2.0 * st_t.d_rhs - 5.0 * st_1.d_rhs + 4.0 * st_2.d_rhs - st_3.d_rhs) / (eps_f * eps_f)
                else:
                    d_dot, d_ddot = d_zero, d_zero
                return v_bc, a_bc, d_dot, d_ddot
        except Exception:
            pass

        return np.zeros(n_bc, dtype=np.float64), np.zeros(n_bc, dtype=np.float64), d_zero, d_zero

    def _clear_solvers(self) -> None:
        for _, solver in self._solvers.values():
            if solver is not None:
                solver.close()
        self._solvers.clear()

    def close(self) -> None:
        self._clear_solvers()

    def sync_operators(self, st: _HyperbolicBCState, state_vectors: list[FloatArray] | None = None) -> None:
        """Ensure `(M_y, C_y, A_y, B_y, bc_dofs)` match `st`, rebuilding solvers only on matrix change."""
        if self._initialized and st is self._synced_state:
            return
        self._synced_state = st
        if self._initialized:
            same_p = _csc_matrices_equal(self.P, st.P)
            same_q = _csc_matrices_equal(self.Q, st.Q)
            same_aw = _csc_matrices_equal(self.A_w, st.A_w)
            same_cw = _csc_matrices_equal(self.C_w, st.C_w)
            same_dofs = np.array_equal(self.bc_dofs, st.bc_dofs)
            same_b = _csc_matrices_equal(self.B_full, st.B_full)
            if same_p and same_q and same_aw and same_cw and same_dofs and same_b:
                return

            if state_vectors and (not same_p or not same_q):
                remapped = [self.to_full(y) for y in state_vectors]
                self._rebuild_operators(st)
                for idx, u_f in enumerate(remapped):
                    state_vectors[idx] = self.to_y(u_f)
                return

        self._rebuild_operators(st)

    def _rebuild_operators(self, st: _HyperbolicBCState) -> None:
        self._clear_solvers()
        self.P = st.P
        self.Q = st.Q
        self.A_w = st.A_w
        self.C_w = st.C_w
        self.bc_dofs = st.bc_dofs.copy()
        self.B_full = st.B_full

        A_full = (self.A_base + self.A_w).tocsc() if self.A_w is not None else self.A_base
        if self.C_base is not None and self.C_w is not None:
            C_full: csc_matrix | None = (self.C_base + self.C_w).tocsc()
        elif self.C_base is not None:
            C_full = self.C_base
        elif self.C_w is not None:
            C_full = self.C_w
        else:
            C_full = None

        M_cur = self.M_base
        C_cur = C_full
        A_cur = A_full
        B_cur = self.B_full

        if self.P is not None:
            M_cur = (self.P.T @ M_cur @ self.P).tocsc()
            if C_cur is not None:
                C_cur = (self.P.T @ C_cur @ self.P).tocsc()
            A_cur = (self.P.T @ A_cur @ self.P).tocsc()
            if B_cur is not None:
                B_cur = (B_cur @ self.P).tocsc()

        if self.Q is not None:
            M_cur = (self.Q @ M_cur @ self.Q.T).tocsc()
            if C_cur is not None:
                C_cur = (self.Q @ C_cur @ self.Q.T).tocsc()
            A_cur = (self.Q @ A_cur @ self.Q.T).tocsc()
            if B_cur is not None:
                B_cur = (B_cur @ self.Q.T).tocsc()

        self.M_y = M_cur
        self.C_y = None if _has_zero_matrix(C_cur) else C_cur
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
        self._diag_mass_damp = self._diag_mass_only and _is_diagonal_csc(self.C_y)
        self._initialized = True

    @property
    def has_damping(self) -> bool:
        return self.C_y is not None

    def rhs_to_y(self, b_full: FloatArray) -> FloatArray:
        out = b_full
        if self.P is not None:
            out = self.P.T @ out
        if self.Q is not None:
            out = self.Q @ out
        return out

    def eval_total_rhs_y(self, t: float, st: _HyperbolicBCState) -> FloatArray:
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

    def apply_C(self, y: FloatArray) -> FloatArray:
        if self.C_y is None:
            return np.zeros_like(y)
        return self.C_y @ y

    def apply_A(self, y: FloatArray) -> FloatArray:
        return self.A_y @ y

    def compute_energy(self, y_u: FloatArray, y_v: FloatArray) -> float:
        """Compute discrete mechanical energy `0.5 * v^T M v + 0.5 * u^T A u`."""
        kin = 0.5 * float(np.dot(y_v, self.M_y @ y_v))
        pot = 0.5 * float(np.dot(y_u, self.A_y @ y_u))
        return kin + pot

    def _get_solver(self, c_c: float, c_a: float) -> tuple[csc_matrix, FactorizedLinearSolver | None]:
        eff_c = 0.0 if self.C_y is None else float(c_c)
        eff_a = float(c_a)
        key = _pair_key(eff_c, eff_a)
        cached = self._solvers.get(key)
        if cached is not None:
            self._solvers[key] = self._solvers.pop(key)
            return cached

        L = self.M_y
        if eff_c != 0.0 and self.C_y is not None:
            L = (L + eff_c * self.C_y).tocsc()
        if eff_a != 0.0:
            L = (L + eff_a * self.A_y).tocsc()

        # Matrix-free fast path for diagonal lumped mass (and optional diagonal damping)
        if eff_a == 0.0 and ((eff_c == 0.0 and self._diag_mass_only) or (eff_c != 0.0 and self._diag_mass_damp)):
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

        mass_key = _pair_key(0.0, 0.0)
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
        """Solve `M_y dy = rhs_to_y(b_full)` subject to homogeneous essential and saddle constraints."""
        rhs_y = self.rhs_to_y(b_full)
        z_bc = np.zeros(len(self.bc_dofs), dtype=np.float64)
        z_d = np.zeros(self.B_elim.shape[0], dtype=np.float64) if self.B_elim is not None else None
        return self.solve_linear_step(0.0, 0.0, rhs_y, z_bc, z_d)

    def solve_linear_step(
        self, c_c: float, c_a: float, rhs_y: FloatArray, bc_vals: FloatArray, d_rhs: FloatArray | None = None
    ) -> FloatArray:
        """Solve `(M_y + c_c C_y + c_a A_y) y = rhs_y` subject to strong `bc_vals` and optional saddle `d_rhs`."""
        L, solver = self._get_solver(c_c, c_a)
        n_y = self.M_y.shape[0]
        r_mod = rhs_y.copy()
        y_bc: FloatArray | None = None

        if len(self.bc_dofs) > 0:
            y_bc = np.zeros(n_y, dtype=np.float64)
            y_bc[self.bc_dofs] = bc_vals
            if solver is not None:
                r_mod = r_mod - L @ y_bc
            r_mod[self.bc_dofs] = bc_vals

        if solver is None:
            diag_l = L.diagonal()
            y_new = r_mod / diag_l
            if len(self.bc_dofs) > 0:
                y_new[self.bc_dofs] = bc_vals
            return y_new

        if self.B_elim is not None:
            assert self.B_y is not None and d_rhs is not None
            d_mod = d_rhs.copy()
            if y_bc is not None:
                d_mod = d_mod - self.B_y @ y_bc
            rhs_aug = np.concatenate([r_mod, d_mod])
            sol_aug = solver.solve(rhs_aug)
            return sol_aug[:n_y]

        return solver.solve(r_mod)


@dataclass
class _UWHyperbolicBCState:
    """Evaluated ultra-weak BC specs at time `t`."""

    t: float
    d_specs: list[tuple[str, list[Any], float]]
    n_specs: list[tuple[str, list[Any]]]
    struct_sig: tuple[Any, ...]


class _UltraWeakHyperbolicEngine:
    """Ultra-weak Petrov-Galerkin second-order hyperbolic engine for `(trial_space, test_space)`.

    Solves at each implicit step the minimum-residual saddle-point system:
        [[G_r, B_r(c_C, c_A)], [B_r(c_C, c_A)^T, 0]] [e_r; u^{n+1}] = [ell_r; 0]
    where ``B_r(c_C, c_A) = P_free (M_vu + c_C * C_vu + c_A * c^2 * (B_lap + B_neu))``.
    """

    def __init__(
        self,
        trial_space: FunctionSpace,
        test_space: FunctionSpace,
        uw_form: UltraWeakPoissonForm,
        mass_form: MassForm,
        damping_form: MassForm | None,
        rayleigh: tuple[float, float],
        wave_speed_sq: float,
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
        self.damping_form = damping_form
        self.alpha_M = float(rayleigh[0])
        self.beta_K = float(rayleigh[1])
        self.kappa = float(wave_speed_sq)
        self.dim = trial_space.mesh.dim
        self.source_spec = source_spec
        self.static_forms = tuple(static_forms)
        self.bc_spec = bc_spec
        self.quad_order = quad_order
        self.backend = backend
        self.preconditioner = "ruiz" if preconditioner == "auto" else preconditioner
        self.refine_steps = refine_steps

        # 1. Stationary test Gram matrix G_0 and cross operators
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

        if damping_form is not None:
            damp_coeff = getattr(damping_form, "coeff", 1.0)
            _, C_vu = _assemble_cross_laplacian_and_mass(
                test_space, trial_space, quad_order=quad_order, need_mass=True, mass_coeff=damp_coeff
            )
            self.C_vu_base: csc_matrix | None = C_vu
        else:
            self.C_vu_base = None

        # 2. Source cache on test_space
        self._vol_cache: _VolumeSourceCache | None = None
        self._src_kind: str = "static"
        self._ell_src_static = np.zeros(test_space.n_dofs, dtype=np.float64)
        self._init_source()

        # 3. BC flags & cached operators
        self._bc_is_factory = callable(bc_spec)
        self._bc_has_time_vals, self._bc_has_time_mat = _bc_hyperbolic_time_flags(bc_spec, self.dim)
        self._static_bc_state: _UWHyperbolicBCState | None = None

        self._struct_sig: tuple[Any, ...] | None = None
        self.P_free: csc_matrix | None = None
        self.G_r: csc_matrix | None = None
        self.M_vu_r: csc_matrix | None = None
        self.C_vu_r: csc_matrix | None = None
        self.B_stiff_r: csc_matrix | None = None
        self.bc_dofs: IntArray = np.zeros(0, dtype=np.int64)
        self.B_elim: csc_matrix | None = None
        self._solvers: dict[tuple[float, float], FactorizedLinearSolver] = {}

    @property
    def has_damping(self) -> bool:
        return self.C_vu_r is not None

    def _init_source(self) -> None:
        if self.static_forms:
            _assemble_linear_forms_into(
                self.test_space,
                self.static_forms,
                self._ell_src_static,
                quad_order=self.quad_order,
                context="HyperbolicProblem",
            )
        src = self.source_spec
        if src is None:
            self._src_kind = "static"
            return
        if isinstance(src, (LinearForm, list, tuple)):
            self._src_kind = "static"
            _assemble_linear_forms_into(
                self.test_space, src, self._ell_src_static, quad_order=self.quad_order, context="HyperbolicProblem"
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
                self.test_space, raw, ell, quad_order=self.quad_order, context="HyperbolicProblem"
            )
            return ell
        if self._vol_cache is None:
            self._vol_cache = _VolumeSourceCache(self.test_space, self.quad_order)
        return self._ell_src_static + self._vol_cache.assemble(raw)

    def eval_bc_state(self, t: float) -> _UWHyperbolicBCState:
        if not self._bc_has_time_vals and not self._bc_has_time_mat and self._static_bc_state is not None:
            return self._static_bc_state

        raw_bc = self.bc_spec(float(t)) if callable(self.bc_spec) else self.bc_spec
        bound_bc: BoundaryCondition | list[BoundaryCondition] | None
        if raw_bc is None:
            bound_bc = None
        elif isinstance(raw_bc, (list, tuple)):
            bound_bc = [_bind_hyperbolic_bc_instance(b, t, self.dim, 1.0, None) for b in raw_bc]
        elif isinstance(raw_bc, BoundaryCondition):
            bound_bc = _bind_hyperbolic_bc_instance(raw_bc, t, self.dim, 1.0, None)
        else:
            raise TypeError(
                f"bc must be None, BoundaryCondition, sequence, or callable(t); got {type(raw_bc).__name__}."
            )

        d_specs, n_specs = self.uw_form._parse_poisson_bcs(self.trial_space, self.test_space, bound_bc)
        sig = (tuple((tag, float(ca)) for tag, _, ca in d_specs), tuple(tag for tag, _ in n_specs))
        st = _UWHyperbolicBCState(t=float(t), d_specs=d_specs, n_specs=n_specs, struct_sig=sig)
        if not self._bc_has_time_vals and not self._bc_has_time_mat:
            self._static_bc_state = st
        return st

    def eval_bc_time_derivs(
        self, t: float, st_t: _UWHyperbolicBCState, dt_scale: float
    ) -> tuple[FloatArray, FloatArray, FloatArray | None, FloatArray | None]:
        z = np.zeros(0, dtype=np.float64)
        return z, z, None, None

    def _clear_solvers(self) -> None:
        for solver in self._solvers.values():
            solver.close()
        self._solvers.clear()

    def close(self) -> None:
        self._clear_solvers()

    def sync_operators(self, st: _UWHyperbolicBCState, state_vectors: list[FloatArray] | None = None) -> None:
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

        C_r: csc_matrix | None = None
        if self.C_vu_base is not None:
            C_r = (P_free @ self.C_vu_base).tocsc()
        if self.alpha_M != 0.0:
            C_r = (self.alpha_M * self.M_vu_r) if C_r is None else (C_r + self.alpha_M * self.M_vu_r).tocsc()
        if self.beta_K != 0.0:
            C_r = (self.beta_K * self.B_stiff_r) if C_r is None else (C_r + self.beta_K * self.B_stiff_r).tocsc()
        self.C_vu_r = None if _has_zero_matrix(C_r) else C_r

    def eval_total_rhs_y(self, t: float, st: _UWHyperbolicBCState) -> FloatArray:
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

    def apply_C(self, y: FloatArray) -> FloatArray:
        assert self.M_vu_r is not None
        if self.C_vu_r is None:
            return np.zeros(self.M_vu_r.shape[0], dtype=np.float64)
        return self.C_vu_r @ y

    def apply_A(self, y: FloatArray) -> FloatArray:
        assert self.B_stiff_r is not None
        return self.B_stiff_r @ y

    def to_full(self, y: FloatArray) -> FloatArray:
        return y.copy()

    def to_y(self, u_full: FloatArray) -> FloatArray:
        return np.asarray(u_full, dtype=np.float64).copy()

    def compute_energy(self, y_u: FloatArray, y_v: FloatArray) -> float | None:
        return None

    def _get_solver(self, c_c: float, c_a: float) -> FactorizedLinearSolver:
        eff_c = 0.0 if self.C_vu_r is None else float(c_c)
        eff_a = float(c_a)
        key = _pair_key(eff_c, eff_a)
        cached = self._solvers.get(key)
        if cached is not None:
            self._solvers[key] = self._solvers.pop(key)
            return cached

        assert self.G_r is not None and self.M_vu_r is not None and self.B_stiff_r is not None
        B_r = self.M_vu_r
        if eff_c != 0.0 and self.C_vu_r is not None:
            B_r = (B_r + eff_c * self.C_vu_r).tocsc()
        if eff_a != 0.0:
            B_r = (B_r + eff_a * self.B_stiff_r).tocsc()
        _validate_coupling_matrix(
            B_r, "UltraWeakHyperbolic", self.trial_space.element.name, self.test_space.element.name
        )
        K_sys = bmat([[self.G_r, B_r], [B_r.T, None]], format="csc")
        mass_key = _pair_key(0.0, 0.0)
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
        """Solve ultra-weak mass projection for trial-space velocity jump from test functional `ell_full`."""
        assert self.P_free is not None
        return self.solve_linear_step(0.0, 0.0, self.P_free @ ell_full, np.zeros(0, dtype=np.float64), None)

    def solve_linear_step(
        self, c_c: float, c_a: float, rhs_y: FloatArray, bc_vals: FloatArray, d_rhs: FloatArray | None = None
    ) -> FloatArray:
        assert self.G_r is not None
        n_tf = self.G_r.shape[0]
        n_tr = self.trial_space.n_dofs
        solver = self._get_solver(c_c, c_a)
        rhs_aug = np.concatenate([rhs_y, np.zeros(n_tr, dtype=np.float64)])
        sol_aug = solver.solve(rhs_aug)
        return sol_aug[n_tf:]


def _validate_rayleigh(rayleigh: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(rayleigh, (tuple, list)) or len(rayleigh) != 2:
        raise ValueError(f"rayleigh must be a 2-tuple (alpha_M, beta_K), got {rayleigh!r}.")
    am, bk = float(rayleigh[0]), float(rayleigh[1])
    if am < 0.0 or bk < 0.0:
        raise ValueError(f"Rayleigh damping coefficients must be >= 0, got ({am}, {bk}).")
    return am, bk


class HyperbolicProblem:
    """General linear second-order hyperbolic PDE solver: ``M u_tt + C u_t + A(t) u = b(t)``.

    Works with any 2D or 3D :class:`~fem.FunctionSpace`, any compatible spatial stiffness form
    (``PoissonForm``, ``BiharmonicForm``, ``DGPoissonSIPGForm``, ``DGPoissonRDGP0Form``,
    ``AdvectionDiffusionForm``), OR a 2-tuple ``(trial_space, test_space)`` with
    ``UltraWeakPoissonForm``, optional viscous/Rayleigh/absorbing damping, and arbitrary static
    or time-dependent sources and boundary conditions.
    """

    def __init__(
        self,
        space: FunctionSpace | SpacePair,
        *,
        stiffness_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm | None = None,
        mass_form: BilinearForm | None = None,
        damping_form: BilinearForm | None = None,
        rayleigh: tuple[float, float] = (0.0, 0.0),
        source: TimeSourceSpec = None,
        bc: BCSpec = None,
        quad_order: int | None = None,
    ) -> None:
        self.rayleigh = _validate_rayleigh(rayleigh)
        self.space: FunctionSpace
        self.test_space: FunctionSpace | None

        if isinstance(space, (tuple, list)):
            if len(space) != 2:
                raise ValueError(
                    "HyperbolicProblem with ultra-weak spaces expects a 2-tuple `(trial_space, test_space)`."
                )
            trial_sp, test_sp = space
            _validate_ultra_weak_spaces(trial_sp, test_sp, "HyperbolicProblem")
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
                    f"Two-space HyperbolicProblem((trial_space, test_space)) requires UltraWeakPoissonForm, "
                    f"got {type(stiffness_form).__name__}."
                )
            if damping_form is not None and not isinstance(damping_form, MassForm):
                raise TypeError(
                    "Ultra-weak HyperbolicProblem damping_form must be MassForm or None, "
                    f"got {type(damping_form).__name__}."
                )
            self._uw_wave_speed_sq: float = 1.0
        else:
            if isinstance(stiffness_form, UltraWeakPoissonForm):
                raise ValueError(
                    "UltraWeakPoissonForm requires passing a 2-tuple `(trial_space, test_space)` as `space`."
                )
            self._is_ultra_weak = False
            self.space = space
            self.test_space = None
            self.stiffness_form = PoissonForm() if stiffness_form is None else stiffness_form
            self._uw_wave_speed_sq = 1.0

        self.mass_form = MassForm() if mass_form is None else mass_form
        self.damping_form = damping_form
        self.source = source
        self.bc = bc
        self._absorbing_coeff: ScalarOrFn | None = None
        self.quad_order = (
            validate_quad_order(quad_order, min_order=1, context="HyperbolicProblem")
            if quad_order is not None
            else None
        )

    def _assemble_base_matrices(
        self, quad_order: int | None, mass_lumping: bool
    ) -> tuple[csc_matrix, csc_matrix | None, csc_matrix, FloatArray]:
        M_base = assemble_matrix(self.space, self.mass_form, quad_order=quad_order)
        if mass_lumping:
            M_base = lump_mass_matrix(M_base, space=self.space)

        if isinstance(self.stiffness_form, (DGPoissonSIPGForm, DGPoissonRDGP0Form)):
            A_base, b_dg = self.stiffness_form.assemble(self.space, quad_order=quad_order)
        else:
            A_base = assemble_matrix(self.space, self.stiffness_form, quad_order=quad_order)
            b_dg = np.zeros(self.space.n_dofs, dtype=np.float64)

        C_base: csc_matrix | None = None
        if self.damping_form is not None:
            C_d = assemble_matrix(self.space, self.damping_form, quad_order=quad_order)
            if mass_lumping and isinstance(self.damping_form, MassForm):
                try:
                    C_d = lump_mass_matrix(C_d, space=self.space)
                except ValueError:
                    pass
            C_base = C_d

        alpha_M, beta_K = self.rayleigh
        if alpha_M != 0.0:
            C_base = (alpha_M * M_base) if C_base is None else (C_base + alpha_M * M_base).tocsc()
        if beta_K != 0.0:
            C_base = (beta_K * A_base) if C_base is None else (C_base + beta_K * A_base).tocsc()

        return M_base, C_base, A_base, b_dg

    def solve(
        self,
        u0: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray,
        v0: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray = 0.0,
        t_span: tuple[float, float] = (0.0, 1.0),
        *,
        dt: float | None = None,
        n_steps: int | None = None,
        method: HyperbolicMethod | str = "newmark",
        beta: float | None = None,
        gamma: float | None = None,
        rho_inf: float | None = None,
        alpha_f: float | None = None,
        save_every: int = 1,
        save_times: Sequence[float] | FloatArray | None = None,
        initial_projection: InitialProjectionKind = "l2_bc",
        mass_lumping: bool = False,
        track_energy: bool = True,
        backend: SolverBackend | str = "auto",
        preconditioner: PreconditionerKind | str | None = "auto",
        refine_steps: RefineStepsSpec = "auto",
        quad_order: int | None = None,
        callback: Callable[[int, float, FloatArray, FloatArray], None] | None = None,
    ) -> TimeDependentResult:
        """Integrate the second-order hyperbolic PDE over ``t_span = (t0, T)``.

        Parameters
        ----------
        u0 : float, callable, LinearForm, sequence of LinearForm, or np.ndarray
            Initial displacement ``u(t0)``.
        v0 : float, callable, LinearForm, sequence of LinearForm, or np.ndarray, default 0.0
            Initial velocity ``du/dt(t0)``.
        t_span : (float, float)
            Time interval ``(t0, T)`` with ``T > t0``.
        dt : float, optional
            Time step size (mutually exclusive with ``n_steps``).
        n_steps : int, optional
            Number of uniform time steps (mutually exclusive with ``dt``).
        method : str, default "newmark"
            Time integrator:
            - ``"newmark"`` (aliases: ``"trapezoidal"``, ``"average_acceleration"``):
              unconditionally stable energy-conserving Newmark-beta (default ``beta=0.25, gamma=0.5``).
            - ``"generalized_alpha"`` (``"gen_alpha"``, ``"chung_hulbert"``):
              unconditionally stable 2nd-order with tunable high-frequency dissipation ``rho_inf in [0, 1]``.
            - ``"hht_alpha"`` (``"hht"``): Hilber-Hughes-Taylor alpha method (``alpha_f in [0, 1/3]``).
            - ``"bathe"``: unconditionally stable 2-substep composite L-stable scheme (single factorization).
            - ``"leapfrog"`` (``"verlet"``, ``"velocity_verlet"``, ``"central_difference"``):
              explicit 2nd-order symplectic scheme (matrix-free diagonal solves with ``mass_lumping=True``).
            - ``"rk4"``: classical explicit 4th-order Runge-Kutta on the first-order ``(u, v)`` system.
        beta, gamma : float, optional
            Newmark parameters (only valid when ``method="newmark"``).
        rho_inf : float, optional
            High-frequency spectral radius in ``[0, 1]`` for ``method="generalized_alpha"`` (default 0.8).
        alpha_f : float, optional
            HHT-alpha dissipation parameter in ``[0, 1/3]`` for ``method="hht_alpha"`` (default 0.05).
        save_every : int, default 1
            Save every ``save_every``-th step (initial and final snapshots are always saved).
        save_times : sequence of float, optional
            Explicit target times in ``[t0, T]`` to record (mutually exclusive with ``save_every != 1``).
        initial_projection : {"l2_bc", "l2"}, default "l2_bc"
            How callable/constant ``u0`` and ``v0`` are projected onto ``space``.
        mass_lumping : bool, default False
            If True, applies row-sum mass lumping (valid for linear nodal / P0 spaces).
        backend : {"auto", "scipy", "pardiso", "dense"}, default "auto"
            Direct linear solver backend (reused via :class:`~fem.FactorizedLinearSolver`).
        preconditioner : {None, "jacobi", "ruiz", "block_cholesky", "block_jacobi", "auto"}
            Preconditioner cached inside the factorized linear solver.
        refine_steps : int or "auto", default "auto"
            Iterative refinement iterations per linear solve.
        quad_order : int, optional
            Optional quadrature order override.
        callback : callable(step_idx, t, u_full, v_full), optional
            Optional user hook invoked after each completed time step.
        """
        canon_method, alpha_params = _normalize_hyperbolic_method(
            method, beta=beta, gamma=gamma, rho_inf=rho_inf, alpha_f=alpha_f
        )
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
            validate_quad_order(quad_order, min_order=1, context="HyperbolicProblem.solve")
            if quad_order is not None
            else self.quad_order
        )
        kappa = getattr(self.stiffness_form, "kappa", None)

        engine: Any
        if self._is_ultra_weak:
            if mass_lumping:
                raise ValueError("mass_lumping=True is not supported for ultra-weak hyperbolic formulations.")
            assert self.test_space is not None
            assert isinstance(self.stiffness_form, UltraWeakPoissonForm)
            assert isinstance(self.mass_form, MassForm)
            assert self.damping_form is None or isinstance(self.damping_form, MassForm)
            engine = _UltraWeakHyperbolicEngine(
                self.space,
                self.test_space,
                self.stiffness_form,
                self.mass_form,
                self.damping_form,
                self.rayleigh,
                self._uw_wave_speed_sq,
                reg_source,
                self.bc,
                static_forms=static_forms,
                quad_order=q_eff,
                backend=backend,
                preconditioner=preconditioner,
                refine_steps=refine_steps,
            )
            uw_mode = True
        else:
            M_base, C_base, A_base, b_dg_static = self._assemble_base_matrices(q_eff, mass_lumping)
            engine = _HyperbolicOperatorEngine(
                self.space,
                M_base,
                C_base,
                A_base,
                b_dg_static,
                reg_source,
                self.bc,
                kappa,
                self._absorbing_coeff,
                static_forms=static_forms,
                quad_order=q_eff,
                mass_lumping=mass_lumping,
                backend=backend,
                preconditioner=preconditioner,
                refine_steps=refine_steps,
            )
            uw_mode = False

        imp_cache: dict[int, FloatArray] = {}
        imp_target_space = self.test_space if (uw_mode and self.test_space is not None) else self.space

        try:
            st0 = engine.eval_bc_state(t0)
            engine.sync_operators(st0)

            if canon_method in ("leapfrog", "rk4") and engine.B_elim is not None:
                raise ValueError(
                    f"Explicit method '{canon_method}' does not support saddle-point LagrangeMultiplierDirichletBC; "
                    "use an implicit method ('newmark', 'generalized_alpha', 'hht_alpha', or 'bathe') "
                    "or strong/Nitsche BCs."
                )

            v_bc0, a_bc0, d_dot0, d_ddot0 = engine.eval_bc_time_derivs(t0, st0, float(dts[0]))

            # Project initial displacement u0
            if isinstance(u0, np.ndarray):
                u0_full = np.asarray(u0, dtype=np.float64)
                if u0_full.ndim != 1 or u0_full.shape[0] != self.space.n_dofs:
                    raise ValueError(
                        f"Initial displacement u0 has shape {u0_full.shape}, expected ({self.space.n_dofs},)."
                    )
                u0_full = u0_full.copy()
            else:
                bc_t0 = (
                    None
                    if (uw_mode or initial_projection != "l2_bc")
                    else _resolve_hyperbolic_bc_at_time(self.bc, t0, self.space, kappa, self._absorbing_coeff)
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

            # Project initial velocity v0
            if isinstance(v0, np.ndarray):
                v0_full = np.asarray(v0, dtype=np.float64)
                if v0_full.ndim != 1 or v0_full.shape[0] != self.space.n_dofs:
                    raise ValueError(f"Initial velocity v0 has shape {v0_full.shape}, expected ({self.space.n_dofs},).")
                v0_full = v0_full.copy()
            elif (
                not callable(v0)
                and not isinstance(v0, (LinearForm, Sequence))
                and float(v0) == 0.0
                and len(v_bc0) == 0
                and d_dot0 is None
            ):
                v0_full = np.zeros(self.space.n_dofs, dtype=np.float64)
            else:
                v0_raw = project_l2(
                    self.space,
                    v0,
                    mass_form=self.mass_form,
                    bc=None,
                    quad_order=q_eff,
                    mass_lumping=mass_lumping,
                    backend=backend,
                    preconditioner=preconditioner,
                    refine_steps=refine_steps,
                )
                if not uw_mode and initial_projection == "l2_bc":
                    assert isinstance(engine, _HyperbolicOperatorEngine)
                    if len(engine.bc_dofs) > 0 or engine.B_elim is not None:
                        rhs_v0 = engine.apply_M(engine.to_y(v0_raw))
                        y_v0_proj = engine.solve_linear_step(0.0, 0.0, rhs_v0, v_bc0, d_dot0)
                        v0_full = engine.to_full(y_v0_proj)
                    else:
                        v0_full = v0_raw
                else:
                    v0_full = v0_raw

            y_u = engine.to_y(u0_full)
            y_v = engine.to_y(v0_full)
            if not uw_mode and getattr(engine, "P", None) is not None:
                u0_full = engine.to_full(y_u)
                v0_full = engine.to_full(y_v)

            if 0 in impulse_schedule:
                imp_vec0 = _assemble_impulse_vector(imp_target_space, impulse_schedule[0], t0, q_eff, imp_cache)
                y_v = y_v + engine.solve_impulse_jump(imp_vec0)
                v0_full = engine.to_full(y_v)

            # Consistent initial acceleration a0: M a0 = b(t0) - C v0 - A u0
            b0_y = engine.eval_total_rhs_y(t0, st0)
            rhs_a0 = b0_y - engine.apply_C(y_v) - engine.apply_A(y_u)
            y_a = engine.solve_linear_step(0.0, 0.0, rhs_a0, a_bc0, d_ddot0)
            a0_full = engine.to_full(y_a)

            saved_times: list[float] = []
            saved_u: list[FloatArray] = []
            saved_v: list[FloatArray] = []
            saved_a: list[FloatArray] = []
            saved_e: list[float] = []
            eff_track_energy = bool(track_energy) and not uw_mode
            st_ptr = 0

            def _record_interval(
                ta: float,
                ua: FloatArray,
                va: FloatArray,
                aa: FloatArray,
                ea: float | None,
                tb: float,
                ub: FloatArray,
                vb: FloatArray,
                ab: FloatArray,
                eb: float | None,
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
                        saved_u.append(ub)
                        saved_v.append(vb)
                        saved_a.append(ab)
                        if eff_track_energy and eb is not None:
                            saved_e.append(eb)
                    return
                tol_t = 1e-12 * max(1.0, t_end - t0)
                while st_ptr < len(target_save_times) and (
                    target_save_times[st_ptr] < tb - tol_t if strict_upper else target_save_times[st_ptr] <= tb + tol_t
                ):
                    ts = float(target_save_times[st_ptr])
                    if abs(ts - ta) <= tol_t:
                        ui, vi, ai, ei = ua.copy(), va.copy(), aa.copy(), ea
                    elif abs(ts - tb) <= tol_t:
                        ui, vi, ai, ei = ub.copy(), vb.copy(), ab.copy(), eb
                    else:
                        w = (ts - ta) / (tb - ta)
                        ui = (1.0 - w) * ua + w * ub
                        vi = (1.0 - w) * va + w * vb
                        ai = (1.0 - w) * aa + w * ab
                        ei = None if (ea is None or eb is None) else (1.0 - w) * ea + w * eb
                    saved_times.append(ts)
                    saved_u.append(ui)
                    saved_v.append(vi)
                    saved_a.append(ai)
                    if eff_track_energy and ei is not None:
                        saved_e.append(ei)
                    st_ptr += 1

            e0 = engine.compute_energy(y_u, y_v) if eff_track_energy else None
            if target_save_times is None:
                saved_times.append(t0)
                saved_u.append(u0_full.copy())
                saved_v.append(v0_full.copy())
                saved_a.append(a0_full.copy())
                if eff_track_energy and e0 is not None:
                    saved_e.append(e0)
            else:
                tol_t = 1e-12 * max(1.0, t_end - t0)
                while st_ptr < len(target_save_times) and target_save_times[st_ptr] <= t0 + tol_t:
                    saved_times.append(float(target_save_times[st_ptr]))
                    saved_u.append(u0_full.copy())
                    saved_v.append(v0_full.copy())
                    saved_a.append(a0_full.copy())
                    if eff_track_energy and e0 is not None:
                        saved_e.append(e0)
                    st_ptr += 1

            if callback is not None:
                callback(0, t0, u0_full, v0_full)

            u_prev_full = u0_full
            v_prev_full = v0_full
            a_prev_full = a0_full
            e_prev = e0
            st_prev = st0

            def _rk4_rhs(
                t_s: float, y_u_s: FloatArray, y_v_s: FloatArray, dt_s: float
            ) -> tuple[FloatArray, FloatArray]:
                """Evaluate `(du/dt, dv/dt)` at RK4 stage time `t_s`."""
                st_s = engine.eval_bc_state(t_s)
                box = [y_u_s, y_v_s]
                engine.sync_operators(st_s, box)
                yu_loc, yv_loc = box
                v_bcs, a_bcs, _, d_dds = engine.eval_bc_time_derivs(t_s, st_s, dt_s)
                if len(engine.bc_dofs) > 0:
                    yu_loc = yu_loc.copy()
                    yv_loc = yv_loc.copy()
                    yu_loc[engine.bc_dofs] = st_s.bc_vals
                    yv_loc[engine.bc_dofs] = v_bcs
                b_s = engine.eval_total_rhs_y(t_s, st_s)
                rhs_acc = b_s - engine.apply_C(yv_loc) - engine.apply_A(yu_loc)
                y_a_s = engine.solve_linear_step(0.0, 0.0, rhs_acc, a_bcs, d_dds)
                return yv_loc, y_a_s

            def _bc_scatter(vals: FloatArray, n_y: int) -> FloatArray:
                vec = np.zeros(n_y, dtype=np.float64)
                if len(engine.bc_dofs) > 0:
                    vec[engine.bc_dofs] = vals
                return vec

            def _zero_bc(vec: FloatArray) -> FloatArray:
                if len(engine.bc_dofs) == 0:
                    return vec
                out = vec.copy()
                out[engine.bc_dofs] = 0.0
                return out

            def _interior_rhs(
                t_s: float, st_s: Any, dt_s: float
            ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
                """Return `(b_eff_y, u_bc_vec, v_bc_vec, a_bc_vec)` moving strong Dirichlet kinematics to RHS."""
                b_s = engine.eval_total_rhs_y(t_s, st_s)
                n_y = len(y_u)
                if len(engine.bc_dofs) == 0:
                    z = np.zeros(0, dtype=np.float64)
                    return b_s, z, z, z
                v_bcs, a_bcs, _, _ = engine.eval_bc_time_derivs(t_s, st_s, dt_s)
                u_bc_vec = _bc_scatter(st_s.bc_vals, n_y)
                v_bc_vec = _bc_scatter(v_bcs, n_y)
                a_bc_vec = _bc_scatter(a_bcs, n_y)
                b_eff = b_s - engine.apply_A(u_bc_vec)
                if getattr(engine, "_bc_has_time_essential", engine._bc_has_time_vals):
                    b_eff = b_eff - engine.apply_M(a_bc_vec)
                    if engine.has_damping:
                        b_eff = b_eff - engine.apply_C(v_bc_vec)
                return b_eff, u_bc_vec, v_bc_vec, a_bc_vec

            orig_step_idx = 0
            for step in range(total_steps):
                t_n = float(times_grid[step])
                t_np1 = float(times_grid[step + 1])
                dt_n = t_np1 - t_n
                n_bc = len(engine.bc_dofs)
                z_bc = np.zeros(n_bc, dtype=np.float64)

                if canon_method in ("newmark", "generalized_alpha", "hht_alpha"):
                    assert alpha_params is not None
                    am = alpha_params.alpha_m
                    af = alpha_params.alpha_f
                    gam = alpha_params.gamma
                    bet = alpha_params.beta

                    t_eval = t_n + (1.0 - af) * dt_n
                    st_eval = engine.eval_bc_state(t_eval)
                    st_next = st_eval if af == 0.0 else engine.eval_bc_state(t_np1)

                    box = [y_u, y_v, y_a]
                    engine.sync_operators(st_next, box)
                    y_u, y_v, y_a = box
                    n_bc = len(engine.bc_dofs)
                    z_bc = np.zeros(n_bc, dtype=np.float64)

                    u_I, v_I, a_I = _zero_bc(y_u), _zero_bc(y_v), _zero_bc(y_a)
                    u_tilde = u_I + dt_n * v_I + (dt_n * dt_n * (0.5 - bet)) * a_I
                    v_tilde = v_I + (dt_n * (1.0 - gam)) * a_I

                    one_m_am = 1.0 - am
                    one_m_af = 1.0 - af
                    s_m = (bet * dt_n * dt_n) / one_m_am
                    c_C = (one_m_af * gam * dt_n) / one_m_am
                    c_A = one_m_af * s_m

                    b_eff, u_bc_ev, v_bc_ev, a_bc_ev = _interior_rhs(t_eval, st_eval, dt_n)
                    m_vec = u_tilde if am == 0.0 else (u_tilde - (s_m * am) * a_I)
                    rhs = engine.apply_M(m_vec) + s_m * b_eff
                    if engine.has_damping:
                        c_vec = c_C * u_tilde - s_m * (one_m_af * v_tilde + af * v_I)
                        rhs = rhs + engine.apply_C(c_vec)
                    if af != 0.0:
                        rhs = rhs - (s_m * af) * engine.apply_A(u_I)

                    if n_bc > 0:
                        if af == 0.0:
                            u_bc_next, v_bc_next, a_bc_next = u_bc_ev, v_bc_ev, a_bc_ev
                        else:
                            v_bcn, a_bcn, _, _ = engine.eval_bc_time_derivs(t_np1, st_next, dt_n)
                            u_bc_next = _bc_scatter(st_next.bc_vals, len(y_u))
                            v_bc_next = _bc_scatter(v_bcn, len(y_u))
                            a_bc_next = _bc_scatter(a_bcn, len(y_u))
                    else:
                        u_bc_next = v_bc_next = a_bc_next = z_bc

                    d_rhs_next = getattr(st_next, "d_rhs", None)
                    if d_rhs_next is not None and n_bc > 0 and getattr(engine, "B_y", None) is not None:
                        d_rhs_next = d_rhs_next - engine.B_y @ u_bc_next

                    u_new_I = engine.solve_linear_step(c_C, c_A, rhs, z_bc, d_rhs_next)
                    a_new_I = (u_new_I - u_tilde) / (bet * dt_n * dt_n)
                    v_new_I = v_tilde + (gam * dt_n) * a_new_I
                    if n_bc > 0:
                        y_u = u_new_I + u_bc_next
                        y_v = v_new_I + v_bc_next
                        y_a = a_new_I + a_bc_next
                    else:
                        y_u, y_v, y_a = u_new_I, v_new_I, a_new_I
                    st_prev = st_next

                elif canon_method == "bathe":
                    d = 0.5 * _BATHE_GAMMA * dt_n
                    t_star = t_n + _BATHE_GAMMA * dt_n

                    # Stage 1: Trapezoidal substep t_n -> t_star
                    st_star = engine.eval_bc_state(t_star)
                    box1 = [y_u, y_v, y_a]
                    engine.sync_operators(st_star, box1)
                    y_u, y_v, y_a = box1
                    n_bc = len(engine.bc_dofs)
                    z_bc = np.zeros(n_bc, dtype=np.float64)

                    u_I, v_I, a_I = _zero_bc(y_u), _zero_bc(y_v), _zero_bc(y_a)
                    u_tilde_1 = u_I + (2.0 * d) * v_I + (d * d) * a_I
                    v_tilde_1 = v_I + d * a_I
                    b_eff_s, u_bc_s, _, _ = _interior_rhs(t_star, st_star, dt_n)
                    rhs_1 = engine.apply_M(u_tilde_1) + (d * d) * b_eff_s
                    if engine.has_damping:
                        rhs_1 = rhs_1 + engine.apply_C(d * u_tilde_1 - (d * d) * v_tilde_1)
                    d_rhs_s = getattr(st_star, "d_rhs", None)
                    if d_rhs_s is not None and n_bc > 0 and getattr(engine, "B_y", None) is not None:
                        d_rhs_s = d_rhs_s - engine.B_y @ u_bc_s
                    u_s_I = engine.solve_linear_step(d, d * d, rhs_1, z_bc, d_rhs_s)
                    v_s_I = (u_s_I - u_I) / d - v_I

                    # Stage 2: 3-point BDF2 substep (t_n, t_star) -> t_{n+1} (same matrix M + d C + d^2 A!)
                    st_next = engine.eval_bc_state(t_np1)
                    box2 = [u_I, v_I, u_s_I, v_s_I]
                    engine.sync_operators(st_next, box2)
                    u_I, v_I, u_s_I, v_s_I = box2
                    n_bc = len(engine.bc_dofs)
                    z_bc = np.zeros(n_bc, dtype=np.float64)

                    c0 = 1.0 / d
                    c1 = -1.0 / (_BATHE_GAMMA * (1.0 - _BATHE_GAMMA) * dt_n)
                    c2 = (1.0 - _BATHE_GAMMA) / (_BATHE_GAMMA * dt_n)
                    u_hist = c1 * u_s_I + c2 * u_I
                    v_hist = c1 * v_s_I + c2 * v_I

                    b_eff_n, u_bc_n, v_bc_n, a_bc_n = _interior_rhs(t_np1, st_next, dt_n)
                    rhs_2 = engine.apply_M(-d * u_hist - (d * d) * v_hist) + (d * d) * b_eff_n
                    if engine.has_damping:
                        rhs_2 = rhs_2 - (d * d) * engine.apply_C(u_hist)
                    d_rhs_n = getattr(st_next, "d_rhs", None)
                    if d_rhs_n is not None and n_bc > 0 and getattr(engine, "B_y", None) is not None:
                        d_rhs_n = d_rhs_n - engine.B_y @ u_bc_n
                    u_new_I = engine.solve_linear_step(d, d * d, rhs_2, z_bc, d_rhs_n)
                    v_new_I = c0 * u_new_I + u_hist
                    a_new_I = c0 * v_new_I + v_hist
                    if n_bc > 0:
                        y_u = u_new_I + u_bc_n
                        y_v = v_new_I + v_bc_n
                        y_a = a_new_I + a_bc_n
                    else:
                        y_u, y_v, y_a = u_new_I, v_new_I, a_new_I
                    st_prev = st_next

                elif canon_method == "leapfrog":
                    st_next = engine.eval_bc_state(t_np1)
                    box = [y_u, y_v, y_a]
                    engine.sync_operators(st_next, box)
                    y_u, y_v, y_a = box

                    v_half = y_v + (0.5 * dt_n) * y_a
                    y_u_new = y_u + dt_n * v_half
                    if len(engine.bc_dofs) > 0:
                        y_u_new[engine.bc_dofs] = st_next.bc_vals

                    v_bc_n, a_bc_n, _, d_dd_n = engine.eval_bc_time_derivs(t_np1, st_next, dt_n)
                    b_next = engine.eval_total_rhs_y(t_np1, st_next)
                    rhs_a = b_next - engine.apply_A(y_u_new)
                    if engine.has_damping:
                        rhs_a = rhs_a - engine.apply_C(v_half)
                    y_a_new = engine.solve_linear_step(0.5 * dt_n, 0.0, rhs_a, a_bc_n, d_dd_n)
                    y_v_new = v_half + (0.5 * dt_n) * y_a_new
                    if len(engine.bc_dofs) > 0:
                        y_v_new[engine.bc_dofs] = v_bc_n
                    y_u, y_v, y_a = y_u_new, y_v_new, y_a_new
                    st_prev = st_next

                elif canon_method == "rk4":
                    t_mid = t_n + 0.5 * dt_n
                    k1_u, k1_v = _rk4_rhs(t_n, y_u, y_v, dt_n)
                    k2_u, k2_v = _rk4_rhs(t_mid, y_u + 0.5 * dt_n * k1_u, y_v + 0.5 * dt_n * k1_v, dt_n)
                    k3_u, k3_v = _rk4_rhs(t_mid, y_u + 0.5 * dt_n * k2_u, y_v + 0.5 * dt_n * k2_v, dt_n)
                    k4_u, k4_v = _rk4_rhs(t_np1, y_u + dt_n * k3_u, y_v + dt_n * k3_v, dt_n)

                    y_u_new = y_u + (dt_n / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
                    y_v_new = y_v + (dt_n / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

                    st_next = engine.eval_bc_state(t_np1)
                    box = [y_u_new, y_v_new]
                    engine.sync_operators(st_next, box)
                    y_u_new, y_v_new = box
                    v_bc_n, a_bc_n, _, d_dd_n = engine.eval_bc_time_derivs(t_np1, st_next, dt_n)
                    if len(engine.bc_dofs) > 0:
                        y_u_new[engine.bc_dofs] = st_next.bc_vals
                        y_v_new[engine.bc_dofs] = v_bc_n
                    b_next = engine.eval_total_rhs_y(t_np1, st_next)
                    rhs_a = b_next - engine.apply_C(y_v_new) - engine.apply_A(y_u_new)
                    y_a_new = engine.solve_linear_step(0.0, 0.0, rhs_a, a_bc_n, d_dd_n)
                    y_u, y_v, y_a = y_u_new, y_v_new, y_a_new
                    st_prev = st_next
                else:
                    raise RuntimeError(f"Unhandled method '{canon_method}'.")

                if not inserted_mask[step + 1]:
                    orig_step_idx += 1

                if (step + 1) in impulse_schedule:
                    if target_save_times is not None:
                        tol_t = 1e-12 * max(1.0, t_end - t0)
                        if st_ptr < len(target_save_times) and target_save_times[st_ptr] < t_np1 - tol_t:
                            u_pre_full = engine.to_full(y_u)
                            v_pre_full = engine.to_full(y_v)
                            a_pre_full = engine.to_full(y_a)
                            e_pre = engine.compute_energy(y_u, y_v) if eff_track_energy else None
                            _record_interval(
                                t_n,
                                u_prev_full,
                                v_prev_full,
                                a_prev_full,
                                e_prev,
                                t_np1,
                                u_pre_full,
                                v_pre_full,
                                a_pre_full,
                                e_pre,
                                step + 1,
                                orig_step_idx,
                                strict_upper=True,
                            )
                    box_imp = [y_u, y_v, y_a]
                    engine.sync_operators(st_prev, box_imp)
                    y_u, y_v, y_a = box_imp
                    imp_vec = _assemble_impulse_vector(
                        imp_target_space, impulse_schedule[step + 1], t_np1, q_eff, imp_cache
                    )
                    y_v = y_v + engine.solve_impulse_jump(imp_vec)
                    _, a_bc_imp, _, d_dd_imp = engine.eval_bc_time_derivs(t_np1, st_prev, dt_n)
                    b_imp_rhs = engine.eval_total_rhs_y(t_np1, st_prev)
                    rhs_a_post = b_imp_rhs - engine.apply_C(y_v) - engine.apply_A(y_u)
                    y_a = engine.solve_linear_step(0.0, 0.0, rhs_a_post, a_bc_imp, d_dd_imp)

                should_save_step = (
                    (save_every_i == 1)
                    or (not inserted_mask[step + 1] and orig_step_idx % save_every_i == 0)
                    or ((step + 1) == total_steps)
                )
                need_full = (callback is not None) or (target_save_times is not None) or should_save_step
                if need_full:
                    u_curr_full = engine.to_full(y_u)
                    v_curr_full = engine.to_full(y_v)
                    a_curr_full = engine.to_full(y_a)
                    e_curr = engine.compute_energy(y_u, y_v) if eff_track_energy else None
                    _record_interval(
                        t_n,
                        u_prev_full,
                        v_prev_full,
                        a_prev_full,
                        e_prev,
                        t_np1,
                        u_curr_full,
                        v_curr_full,
                        a_curr_full,
                        e_curr,
                        step + 1,
                        orig_step_idx,
                    )
                    if callback is not None:
                        callback(step + 1, t_np1, u_curr_full, v_curr_full)
                    u_prev_full = u_curr_full
                    v_prev_full = v_curr_full
                    a_prev_full = a_curr_full
                    e_prev = e_curr

            dt_out: float | FloatArray = (
                float(dts[0]) if np.allclose(dts, dts[0], rtol=1e-12, atol=1e-15) else dts.copy()
            )
            return TimeDependentResult(
                times=np.asarray(saved_times, dtype=np.float64),
                solutions=np.stack(saved_u, axis=0),
                space=self.space,
                method=canon_method,
                n_steps=total_steps,
                dt=dt_out,
                velocities=np.stack(saved_v, axis=0),
                accelerations=np.stack(saved_a, axis=0),
                energies=np.asarray(saved_e, dtype=np.float64) if eff_track_energy else None,
            )
        finally:
            engine.close()


class WaveEquation(HyperbolicProblem):
    """Acoustic / scalar 2D & 3D wave equation (including damped / Klein-Gordon / anisotropic waves):

        density(x) * u_tt + damping(x) * u_t - div(c^2(x) grad(u)) + reaction(x) * u = source(x, t)

    Automatically selects ``PoissonForm`` (pure wave), ``AdvectionDiffusionForm`` (with Klein-Gordon
    ``reaction`` term), ``DGPoissonSIPGForm`` / ``DGPoissonRDGP0Form`` for discontinuous Galerkin
    spaces, or ``UltraWeakPoissonForm`` when passed a 2-tuple ``(trial_space, test_space)``.

    Boundary-condition physical conventions:
    - ``DirichletBC(V, g, tag=...)``: prescribed displacement ``u = g`` (propagates ``c^2`` to Nitsche/Penalty).
    - ``NeumannBC(V, h, tag=...)``: prescribed normal flux ``(c^2 grad u) . n = h`` (free / reflecting when ``h=0``).
    - ``AbsorbingBC(V, tag=...)``: first-order Sommerfeld radiation BC ``(c^2 grad u) . n + c sqrt(density) u_t = g``
      (auto-sets impedance ``c * sqrt(density)`` when ``coeff=None``).
    - ``RobinBC(V, alpha=k, value=g, tag=...)``: elastic boundary spring ``(c^2 grad u) . n + k u = g``.
    - ``PeriodicBC(V, ...)``: periodic domain wrap-around.
    """

    def __init__(
        self,
        space: FunctionSpace | SpacePair,
        wave_speed: ScalarOrFn = 1.0,
        *,
        stiffness_tensor: CoeffOrTensor | None = None,
        density: ScalarOrFn = 1.0,
        damping: ScalarOrFn = 0.0,
        rayleigh: tuple[float, float] = (0.0, 0.0),
        reaction: ScalarOrFn = 0.0,
        source: TimeSourceSpec = None,
        bc: BCSpec = None,
        dg_penalty: float = 10.0,
        test_norm: TestNormKind = "h2",
        quad_order: int | None = None,
    ) -> None:
        if stiffness_tensor is not None:
            if callable(wave_speed) or float(wave_speed) != 1.0:
                raise ValueError("Specify either `wave_speed` or `stiffness_tensor`, not both.")
            kappa: CoeffOrTensor = stiffness_tensor
            absorbing_coeff: ScalarOrFn | None = None
        else:
            if not callable(wave_speed) and float(wave_speed) <= 0.0:
                raise ValueError(f"wave_speed must be > 0, got {wave_speed}.")
            kappa = _square_field(wave_speed)
            absorbing_coeff = _impedance_field(wave_speed, density)

        if not callable(density) and float(density) <= 0.0:
            raise ValueError(f"density must be > 0, got {density}.")
        if not callable(damping) and float(damping) < 0.0:
            raise ValueError(f"damping must be >= 0, got {damping}.")

        self.wave_speed = wave_speed
        self.stiffness_tensor = stiffness_tensor
        self.density = density
        self.damping = damping
        self.reaction = reaction

        has_damp = callable(damping) or float(damping) != 0.0
        has_react = callable(reaction) or float(reaction) != 0.0
        damping_form = MassForm(coeff=damping) if has_damp else None

        if isinstance(space, (tuple, list)):
            if has_react:
                raise ValueError("Ultra-weak WaveEquation((trial_space, test_space)) currently supports reaction=0.0.")
            if stiffness_tensor is not None or callable(wave_speed):
                raise ValueError(f"Ultra-weak WaveEquation requires a positive scalar wave_speed, got {wave_speed!r}.")
            stiff_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm = (
                UltraWeakPoissonForm(test_norm=test_norm)
            )
            super().__init__(
                space,
                stiffness_form=stiff_form,
                mass_form=MassForm(coeff=density),
                damping_form=damping_form,
                rayleigh=rayleigh,
                source=source,
                bc=bc,
                quad_order=quad_order,
            )
            self._uw_wave_speed_sq = float(wave_speed) ** 2
            self._absorbing_coeff = absorbing_coeff
            return

        el = space.element
        if el.dof_layout.discontinuous or el.name == "Morley":
            if has_react:
                raise ValueError(
                    f"WaveEquation with element '{el.name}' currently supports reaction=0.0; "
                    "pass a custom stiffness_form to HyperbolicProblem for reaction terms."
                )
            if el.degree == 0:
                if not isinstance(kappa, (float, int, np.floating, np.integer)):
                    raise ValueError("DG_P0/DG_Q0 WaveEquation requires a positive scalar wave_speed.")
                stiff_form = DGPoissonRDGP0Form(penalty=dg_penalty, kappa=float(kappa))
            else:
                stiff_form = DGPoissonSIPGForm(penalty=dg_penalty, kappa=kappa)
        elif has_react:
            stiff_form = AdvectionDiffusionForm(diffusivity=kappa, velocity=None, reaction=reaction)
        else:
            stiff_form = PoissonForm(kappa=kappa)

        super().__init__(
            space,
            stiffness_form=stiff_form,
            mass_form=MassForm(coeff=density),
            damping_form=damping_form,
            rayleigh=rayleigh,
            source=source,
            bc=bc,
            quad_order=quad_order,
        )
        self._absorbing_coeff = absorbing_coeff


def estimate_cfl_dt(
    space: FunctionSpace,
    wave_speed: ScalarOrFn = 1.0,
    *,
    density: ScalarOrFn = 1.0,
    mass_lumping: bool = False,
    method: HyperbolicMethod | str = "leapfrog",
    safety: float = 0.9,
    exact: bool = False,
    bc: BCSpec = None,
    dg_penalty: float = 10.0,
) -> float:
    """Estimate a stable explicit time step `dt` for `leapfrog` or `rk4` on `space`.

    When ``exact=False`` (default), uses a fast geometric inverse-inequality estimate based on
    minimum element inradius / edge length and polynomial degree. When ``exact=True``, computes
    the exact largest generalized eigenvalue ``lambda_max`` of ``A phi = lambda M phi`` and
    returns ``safety * stability_limit / sqrt(lambda_max)``.
    """
    canon, _ = _normalize_hyperbolic_method(method)
    if canon not in ("leapfrog", "rk4"):
        raise ValueError(f"estimate_cfl_dt applies to explicit methods 'leapfrog' or 'rk4', got '{method}'.")
    if not (0.0 < float(safety) <= 1.0):
        raise ValueError(f"safety factor must satisfy 0 < safety <= 1, got {safety}.")

    stab_limit = 2.0 if canon == "leapfrog" else 2.0 * float(np.sqrt(2.0))

    if exact:
        prob = WaveEquation(space, wave_speed=wave_speed, density=density, dg_penalty=dg_penalty)
        M, _, A, _ = prob._assemble_base_matrices(quad_order=None, mass_lumping=mass_lumping)
        if bc is not None:
            comp = _resolve_hyperbolic_bc_at_time(bc, 0.0, space, getattr(prob.stiffness_form, "kappa", None), None)
            if comp is not None:
                if comp.weak_bcs:
                    Aw, _ = comp.build_boundary_terms()
                    A = (A + Aw).tocsc()
                P, _, _ = comp.build_prolongation()
                if P is not None:
                    A = (P.T @ A @ P).tocsc()
                    M = (P.T @ M @ P).tocsc()
                Q, bc_dofs, _ = comp.build_constraint_transform()
                if Q is not None:
                    A = (Q @ A @ Q.T).tocsc()
                    M = (Q @ M @ Q.T).tocsc()
                if len(bc_dofs) > 0:
                    free = np.setdiff1d(np.arange(A.shape[0], dtype=np.int64), bc_dofs)
                    A = A.tocsr()[free, :].tocsc()[:, free]
                    M = M.tocsr()[free, :].tocsc()[:, free]
        n = A.shape[0]
        if n <= 64:
            from scipy.linalg import eigh

            vals = eigh(A.toarray(), M.toarray(), eigvals_only=True)
            lam_max = float(np.max(vals))
        else:
            vals = eigsh(A, k=1, M=M, which="LM", return_eigenvectors=False)
            lam_max = float(np.max(np.real(vals)))
        if lam_max <= 0.0:
            raise ValueError(f"Non-positive largest eigenvalue lambda_max={lam_max}; cannot compute CFL step.")
        return float(safety) * stab_limit / float(np.sqrt(lam_max))

    mesh = space.mesh
    el = space.element
    if mesh.dim == 2:
        perim = mesh.edge_lengths[mesh.cell_to_edges].sum(axis=1)
        h_min = float(np.min(2.0 * mesh.cell_measures / perim))
    else:
        h_min = float(np.min(mesh.edge_lengths))

    sample_pts = mesh.points
    c_vals = eval_scalar_field(wave_speed, sample_pts)
    rho_vals = eval_scalar_field(density, sample_pts)
    c_eff_max = float(np.max(c_vals / np.sqrt(rho_vals)))
    if c_eff_max <= 0.0:
        raise ValueError(f"Effective wave speed must be positive, got max={c_eff_max}.")

    p = max(int(el.degree), 1)
    # Conservative inverse-inequality scaling for consistent vs lumped mass and element degree p
    mass_factor = 1.0 if mass_lumping else 1.75
    deg_factor = float(p * (p + 1)) if p >= 2 else 1.8
    omega_est = (c_eff_max / h_min) * deg_factor * mass_factor
    return float(safety) * stab_limit / omega_est


def solve_hyperbolic(
    space: FunctionSpace | SpacePair,
    u0: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray,
    v0: ScalarOrFn | LinearForm | Sequence[LinearForm] | FloatArray = 0.0,
    t_span: tuple[float, float] = (0.0, 1.0),
    *,
    dt: float | None = None,
    n_steps: int | None = None,
    stiffness_form: BilinearForm | DGPoissonSIPGForm | DGPoissonRDGP0Form | UltraWeakPoissonForm | None = None,
    mass_form: BilinearForm | None = None,
    damping_form: BilinearForm | None = None,
    rayleigh: tuple[float, float] = (0.0, 0.0),
    source: TimeSourceSpec = None,
    bc: BCSpec = None,
    method: HyperbolicMethod | str = "newmark",
    beta: float | None = None,
    gamma: float | None = None,
    rho_inf: float | None = None,
    alpha_f: float | None = None,
    save_every: int = 1,
    save_times: Sequence[float] | FloatArray | None = None,
    initial_projection: InitialProjectionKind = "l2_bc",
    mass_lumping: bool = False,
    track_energy: bool = True,
    backend: SolverBackend | str = "auto",
    preconditioner: PreconditionerKind | str | None = "auto",
    refine_steps: RefineStepsSpec = "auto",
    quad_order: int | None = None,
    callback: Callable[[int, float, FloatArray, FloatArray], None] | None = None,
) -> TimeDependentResult:
    """Functional shortcut for :class:`HyperbolicProblem`."""
    prob = HyperbolicProblem(
        space,
        stiffness_form=stiffness_form,
        mass_form=mass_form,
        damping_form=damping_form,
        rayleigh=rayleigh,
        source=source,
        bc=bc,
        quad_order=quad_order,
    )
    return prob.solve(
        u0,
        v0,
        t_span=t_span,
        dt=dt,
        n_steps=n_steps,
        method=method,
        beta=beta,
        gamma=gamma,
        rho_inf=rho_inf,
        alpha_f=alpha_f,
        save_every=save_every,
        save_times=save_times,
        initial_projection=initial_projection,
        mass_lumping=mass_lumping,
        track_energy=track_energy,
        backend=backend,
        preconditioner=preconditioner,
        refine_steps=refine_steps,
        quad_order=quad_order,
        callback=callback,
    )
