"""Result container and space-time postprocessing for time-dependent FEM solutions."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from fem.reference.quadrature import get_quadrature, recommended_quad_order, validate_quad_order
from fem.transforms.geometry import AffineMap

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fem.space.function_space import FunctionSpace
    from fem.typing import ArrayLike, FloatArray, SpaceTimeErrorMetrics, TimeSeriesPointEvaluation

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def classify_time_callable(fn: object, dim: int) -> Literal["static", "time_factory", "space_only", "space_time"]:
    """Classify a callable/value as `'static'`, `'time_factory'`, `'space_only'`, or `'space_time'`."""
    if not callable(fn):
        return "static"
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "space_only"

    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    n_req = sum(1 for p in pos_params if p.default is inspect.Parameter.empty)
    n_tot = len(pos_params)
    names = [p.name for p in pos_params]

    if not has_varargs:
        if n_tot == 1:
            return "time_factory"
        if n_tot == dim:
            return "space_only"
        if n_tot == dim + 1:
            return "space_time"
        if n_req <= dim + 1 <= n_tot and (len(names) > dim and names[dim] == "t" or "t" in names):
            return "space_time"
        if n_req <= dim <= n_tot:
            return "space_only"
        if n_req <= 1 <= n_tot and (len(names) >= 1 and names[0] == "t"):
            return "time_factory"
        raise ValueError(
            f"Callable has incompatible positional signature {sig} for {dim}D problem; "
            f"expected {dim} spatial args (x, y{', z' if dim == 3 else ''}), "
            f"{dim + 1} space-time args (..., t), or 1 time arg (t)."
        )

    # Has *args
    if n_tot == dim + 1 or "t" in names:
        return "space_time"
    if n_tot == 1 and names[0] == "t":
        return "time_factory"
    return "space_only"


def bind_space_time_field(fn: Any, t: float, dim: int) -> Any:
    """Bind time `t` into a static, `f(t)`, `f(x, y)`, or `f(x, y, t)` field."""
    kind = classify_time_callable(fn, dim)
    if kind in ("static", "space_only"):
        return fn
    if kind == "time_factory":
        return fn(float(t))
    return lambda *coords, _fn=fn, _t=float(t): _fn(*coords, _t)


@dataclass
class TimeDependentResult:
    """Solution history container returned by time-dependent PDE solvers.

    Attributes
    ----------
    times : np.ndarray
        1D array of saved time instants of shape ``(n_saved,)``.
    solutions : np.ndarray
        2D array of saved global DOF vectors of shape ``(n_saved, n_dofs)``.
    space : FunctionSpace
        Finite element function space.
    method : str
        Time integration method used (e.g. ``"bdf2"``, ``"crank_nicolson"``, ``"tr_bdf2"``).
    n_steps : int
        Total number of time steps executed.
    dt : float or np.ndarray
        Uniform step size or 1D array of step sizes of length ``n_steps``.
    velocities : np.ndarray, optional
        2D array of saved velocity DOF vectors ``du/dt`` of shape ``(n_saved, n_dofs)``
        (populated by second-order hyperbolic solvers).
    accelerations : np.ndarray, optional
        2D array of saved acceleration DOF vectors ``d^2u/dt^2`` of shape ``(n_saved, n_dofs)``
        (populated by second-order hyperbolic solvers).
    energies : np.ndarray, optional
        1D array of discrete mechanical energy ``0.5 * v^T M v + 0.5 * u^T A u`` at saved
        snapshots (populated by second-order hyperbolic solvers).
    """

    times: FloatArray
    solutions: FloatArray
    space: FunctionSpace
    method: str
    n_steps: int
    dt: float | FloatArray
    velocities: FloatArray | None = None
    accelerations: FloatArray | None = None
    energies: FloatArray | None = None

    @property
    def n_saved(self) -> int:
        """Number of saved time snapshots."""
        return int(len(self.times))

    @property
    def initial(self) -> FloatArray:
        """Initial DOF vector at ``times[0]``."""
        return self.solutions[0]

    @property
    def final(self) -> FloatArray:
        """Final DOF vector at ``times[-1]``."""
        return self.solutions[-1]

    @property
    def initial_velocity(self) -> FloatArray | None:
        """Initial velocity DOF vector ``du/dt`` at ``times[0]``, or ``None`` if unavailable."""
        return None if self.velocities is None else self.velocities[0]

    @property
    def final_velocity(self) -> FloatArray | None:
        """Final velocity DOF vector ``du/dt`` at ``times[-1]``, or ``None`` if unavailable."""
        return None if self.velocities is None else self.velocities[-1]

    def velocity_at(self, t: float) -> FloatArray:
        """Return velocity DOF vector ``du/dt`` at time `t` (exact snapshot or linear interpolation)."""
        if self.velocities is None:
            raise ValueError("This TimeDependentResult does not store velocity history.")
        return self.velocity_result().at(t)

    def velocity_result(self) -> TimeDependentResult:
        """Wrap saved velocity snapshots as a `TimeDependentResult` for error evaluation or plotting."""
        if self.velocities is None:
            raise ValueError("This TimeDependentResult does not store velocity history.")
        return TimeDependentResult(
            times=self.times,
            solutions=self.velocities,
            space=self.space,
            method=self.method,
            n_steps=self.n_steps,
            dt=self.dt,
        )

    def __len__(self) -> int:
        return int(len(self.times))

    def at(self, t: float) -> FloatArray:
        """Return DOF vector at time `t` (exact snapshot match or linear interpolation)."""
        t_val = float(t)
        t0, t1 = float(self.times[0]), float(self.times[-1])
        tol = 1e-12 * max(1.0, abs(t1 - t0))
        if t_val < t0 - tol or t_val > t1 + tol:
            raise ValueError(f"Requested time t={t_val} lies outside saved interval [{t0}, {t1}].")
        if t_val <= t0 + tol:
            return self.solutions[0].copy()
        if t_val >= t1 - tol:
            return self.solutions[-1].copy()

        idx = int(np.searchsorted(self.times, t_val, side="right")) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        ta, tb = float(self.times[idx]), float(self.times[idx + 1])
        if abs(t_val - ta) <= tol:
            return self.solutions[idx].copy()
        if abs(t_val - tb) <= tol:
            return self.solutions[idx + 1].copy()
        w = (t_val - ta) / (tb - ta)
        return (1.0 - w) * self.solutions[idx] + w * self.solutions[idx + 1]

    def evaluate_at_points(
        self,
        phys_pts: ArrayLike,
        *,
        times: FloatArray | Sequence[float] | None = None,
        max_deriv: int = 0,
        tol: float = 1e-9,
        fill_value: float | None = None,
    ) -> TimeSeriesPointEvaluation:
        """Evaluate solution history at probe coordinates `(N_p, dim)` across time snapshots.

        Locates and tabulates probe basis functions once and contracts across all requested
        time steps in a single vectorized pass.
        """
        if (
            isinstance(max_deriv, bool)
            or not isinstance(max_deriv, (int, np.integer))
            or not (0 <= int(max_deriv) <= 3)
        ):
            raise ValueError(f"evaluate_at_points max_deriv must be an integer in 0..3, got {max_deriv!r}.")
        max_deriv = int(max_deriv)

        if times is None:
            t_arr = self.times.copy()
            U_mat = self.solutions
        else:
            t_arr = np.atleast_1d(np.asarray(times, dtype=np.float64))
            U_mat = np.stack([self.at(float(tv)) for tv in t_arr], axis=0)

        space = self.space
        el = space.element
        mesh = space.mesh
        aff_map = AffineMap()

        pts = np.asarray(phys_pts, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[None, :]
        if pts.ndim != 2 or pts.shape[1] != mesh.dim:
            raise ValueError(f"Expected points of shape ({mesh.dim},) or (N, {mesh.dim}), got {pts.shape}.")

        n_t = U_mat.shape[0]
        n_pts = pts.shape[0]
        has_grads = max_deriv >= 1 and el.max_supported_deriv >= 1
        has_hess = max_deriv >= 2 and el.max_supported_deriv >= 2
        has_d3 = max_deriv >= 3 and el.max_supported_deriv >= 3
        req_deriv = 3 if has_d3 else (2 if has_hess else (1 if has_grads else 0))

        vals = np.zeros((n_t, n_pts), dtype=np.float64)
        grads = np.zeros((n_t, n_pts, mesh.dim), dtype=np.float64) if has_grads else None
        hess = np.zeros((n_t, n_pts, mesh.dim, mesh.dim), dtype=np.float64) if has_hess else None
        d3 = np.zeros((n_t, n_pts, mesh.dim, mesh.dim, mesh.dim), dtype=np.float64) if has_d3 else None

        matches_all = space.locate_points(pts, tol=tol)
        cell_hits: dict[int, list[tuple[int, float, FloatArray]]] = {}
        for p_i, matches in enumerate(matches_all):
            if not matches:
                if fill_value is None:
                    raise ValueError(f"Point {pts[p_i].tolist()} lies outside the mesh.")
                vals[:, p_i] = fill_value
                if grads is not None:
                    grads[:, p_i] = fill_value
                if hess is not None:
                    hess[:, p_i] = fill_value
                if d3 is not None:
                    d3[:, p_i] = fill_value
                continue
            inv_m = 1.0 / len(matches)
            for cid, ref_pt in matches:
                cell_hits.setdefault(cid, []).append((p_i, inv_m, ref_pt))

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
            U_loc = U_mat[:, grp.cell_dofs[loc]]  # (n_t, n_loc)

            vals_c = U_loc @ basis.values[0].T  # (n_t, n_q)
            for q_k, (pi_k, w_k) in enumerate(zip(p_ids, wts)):
                vals[:, pi_k] += w_k * vals_c[:, q_k]
            if grads is not None and basis.grads is not None:
                grads_c = np.einsum("ti,qia->tqa", U_loc, basis.grads[0])
                for q_k, (pi_k, w_k) in enumerate(zip(p_ids, wts)):
                    grads[:, pi_k] += w_k * grads_c[:, q_k]
            if hess is not None and basis.hess is not None:
                hess_c = np.einsum("ti,qiab->tqab", U_loc, basis.hess[0])
                for q_k, (pi_k, w_k) in enumerate(zip(p_ids, wts)):
                    hess[:, pi_k] += w_k * hess_c[:, q_k]
            if d3 is not None and basis.d3 is not None:
                d3_c = np.einsum("ti,qiabd->tqabd", U_loc, basis.d3[0])
                for q_k, (pi_k, w_k) in enumerate(zip(p_ids, wts)):
                    d3[:, pi_k] += w_k * d3_c[:, q_k]

        out: TimeSeriesPointEvaluation = {"times": t_arr, "values": vals}
        if grads is not None:
            out["grads"] = grads
        if hess is not None:
            out["hess"] = hess
        if d3 is not None:
            out["d3"] = d3
        return out

    def compute_errors(
        self,
        u_exact: Callable[..., Any],
        grad_exact: Callable[..., Any] | None = None,
        hess_exact: Callable[..., Any] | None = None,
        *,
        quad_order: int | None = None,
    ) -> SpaceTimeErrorMetrics:
        """Compute final-time and Bochner space-time errors (`Linf_L2`, `L2_L2`, `L2_H1_semi`).

        `u_exact` (and optional `grad_exact`, `hess_exact`) may take ``(x, y[, z], t)``,
        ``(t,) -> spatial_fn``, or ``(x, y[, z])`` for steady reference comparisons.
        """
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="TimeDependentResult.compute_errors")

        space = self.space
        mesh = space.mesh
        dim = mesh.dim
        aff_map = AffineMap()
        max_deriv = 2 if hess_exact is not None else (1 if grad_exact is not None else 0)
        n_t = len(self.times)

        # Precompute geometry and basis once per CellGroup across all saved times
        grp_cache = []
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
                    mesh, qrule.points, grp.cell_ids, compute_hess=(max_deriv >= 2), compute_d3=False
                )
            )
            tab = el.tabulate(qrule.points, max_deriv=max_deriv, subcell_ids=qrule.subcell_ids)
            basis = el.pushforward(
                tab, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map
            )
            w_det = geom.abs_det_J * qrule.weights[None, :]
            coords = [geom.phys_pts[..., d] for d in range(dim)]
            grp_cache.append((grp.cell_dofs, basis, w_det, coords))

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
        pts_u = space.dof_coords[u_mask] if np.any(u_mask) else None

        l2_steps = np.zeros(n_t, dtype=np.float64)
        linf_quad_steps = np.zeros(n_t, dtype=np.float64)
        linf_nodal_steps = np.zeros(n_t, dtype=np.float64)
        has_grads = grad_exact is not None and all(b.grads is not None for _, b, _, _ in grp_cache)
        has_hess = hess_exact is not None and all(b.hess is not None for _, b, _, _ in grp_cache)
        h1_semi_steps = np.zeros(n_t, dtype=np.float64) if has_grads else None
        h2_semi_steps = np.zeros(n_t, dtype=np.float64) if has_hess else None

        for k in range(n_t):
            tk = float(self.times[k])
            u_h = self.solutions[k]
            u_ex_t = bind_space_time_field(u_exact, tk, dim)
            g_ex_t = bind_space_time_field(grad_exact, tk, dim) if has_grads else None
            h_ex_t = bind_space_time_field(hess_exact, tk, dim) if has_hess else None

            l2_sq = 0.0
            linf_q = 0.0
            h1_sq = 0.0
            h2_sq = 0.0
            for cdofs, basis, w_det, coords in grp_cache:
                u_loc = u_h[cdofs]
                u_num = np.einsum("ci,cqi->cq", u_loc, basis.values)
                u_ex_vals = np.broadcast_to(np.asarray(u_ex_t(*coords), dtype=np.float64), u_num.shape)
                diff = u_num - u_ex_vals
                l2_sq += float(np.sum((diff**2) * w_det))
                linf_q = max(linf_q, float(np.max(np.abs(diff))))

                if has_grads and g_ex_t is not None:
                    assert basis.grads is not None
                    g_num = np.einsum("ci,cqia->cqa", u_loc, basis.grads)
                    g_raw = g_ex_t(*coords)
                    if isinstance(g_raw, tuple):
                        g_ex_vals = np.stack(
                            [np.broadcast_to(np.asarray(gi, dtype=np.float64), u_num.shape) for gi in g_raw], axis=-1
                        )
                    else:
                        g_ex_vals = np.broadcast_to(np.asarray(g_raw, dtype=np.float64), g_num.shape)
                    h1_sq += float(np.sum(np.sum((g_num - g_ex_vals) ** 2, axis=-1) * w_det))

                if has_hess and h_ex_t is not None:
                    assert basis.hess is not None
                    h_num = np.einsum("ci,cqiab->cqab", u_loc, basis.hess)
                    h_ex_vals = np.broadcast_to(np.asarray(h_ex_t(*coords), dtype=np.float64), h_num.shape)
                    h2_sq += float(np.sum(np.sum((h_num - h_ex_vals) ** 2, axis=(-2, -1)) * w_det))

            l2_steps[k] = float(np.sqrt(l2_sq))
            linf_quad_steps[k] = linf_q
            if pts_u is not None:
                u_ex_n = np.broadcast_to(
                    np.asarray(u_ex_t(*[pts_u[:, d] for d in range(dim)]), dtype=np.float64), (len(pts_u),)
                )
                linf_nodal_steps[k] = float(np.max(np.abs(u_h[u_mask] - u_ex_n)))
            else:
                linf_nodal_steps[k] = linf_q

            if h1_semi_steps is not None:
                h1_semi_steps[k] = float(np.sqrt(h1_sq))
            if h2_semi_steps is not None:
                h2_semi_steps[k] = float(np.sqrt(h2_sq))

        # Bochner space-time integrals via trapezoidal rule over saved times
        if n_t >= 2:
            l2_l2 = float(np.sqrt(_trapezoid(l2_steps**2, self.times)))
        else:
            l2_l2 = float(l2_steps[0])

        errors: SpaceTimeErrorMetrics = {
            "L2_final": float(l2_steps[-1]),
            "Linf_nodal_final": float(linf_nodal_steps[-1]),
            "Linf_quad_final": float(linf_quad_steps[-1]),
            "Linf_L2": float(np.max(l2_steps)),
            "L2_L2": l2_l2,
            "per_step_L2": l2_steps,
        }

        if h1_semi_steps is not None:
            h1_steps = np.hypot(l2_steps, h1_semi_steps)
            l2_h1_semi = (
                float(np.sqrt(_trapezoid(h1_semi_steps**2, self.times))) if n_t >= 2 else float(h1_semi_steps[0])
            )
            errors["H1_semi_final"] = float(h1_semi_steps[-1])
            errors["H1_final"] = float(h1_steps[-1])
            errors["L2_H1_semi"] = l2_h1_semi
            errors["Linf_H1"] = float(np.max(h1_steps))

        if h2_semi_steps is not None:
            errors["H2_semi_final"] = float(h2_semi_steps[-1])

        return errors
