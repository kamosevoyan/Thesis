"""Exact temporal Dirac-delta point sources and impulse scheduling for time-dependent PDEs."""

from __future__ import annotations

from bisect import bisect_left
from typing import TYPE_CHECKING, Any

import numpy as np

from fem.forms.linear import LinearForm, PointSourceLinearForm, SourceLinearForm
from fem.time.result import bind_space_time_field, classify_time_callable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fem.space.function_space import FunctionSpace
    from fem.typing import ArrayLike, BoolArray, FloatArray, ScalarOrFn, TimeSourceSpec


def _contains_bool(obj: object) -> bool:
    """Return True if scalar or nested sequence/array contains a Python/NumPy boolean."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def _normalize_times_and_weights(
    times: float | int | Sequence[float] | FloatArray, weights: float | int | Sequence[float] | FloatArray = 1.0
) -> tuple[FloatArray, FloatArray]:
    """Validate and normalize firing times `(K,)` and matching temporal weights `(K,)`."""
    if _contains_bool(times):
        raise TypeError("TemporalPointSource `times` must be numeric floats, not bool.")
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim == 0:
        t_arr = t_arr[None]
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError(f"Expected non-empty 1D array or scalar for `times`, got shape {t_arr.shape}.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("TemporalPointSource `times` must contain only finite values.")

    if _contains_bool(weights):
        raise TypeError("TemporalPointSource `weights` must be numeric floats, not bool.")
    w_arr = np.asarray(weights, dtype=np.float64)
    if w_arr.ndim == 0:
        w_out = np.full(t_arr.shape, float(w_arr), dtype=np.float64)
    elif w_arr.ndim == 1 and w_arr.shape[0] == t_arr.shape[0]:
        w_out = w_arr.copy()
    else:
        raise ValueError(f"weights shape {w_arr.shape} does not match times count {t_arr.shape[0]}.")
    if not np.all(np.isfinite(w_out)):
        raise ValueError("TemporalPointSource `weights` must contain only finite values.")
    return t_arr.copy(), w_out


class TemporalPointSource:
    """Exact temporal Dirac-delta impulse source ``sum_k w_k * spatial_k(x) * delta(t - t_k)``.

    Applied analytically across each firing instant ``t_k`` without temporal Gaussian
    smoothing or ``1 / dt`` discrete spike approximations:
    - For second-order hyperbolic PDEs (``M u_tt + C u_t + A u = b``), displacement is
      continuous at ``t_k`` while velocity jumps by ``M dv = w_k b_k`` subject to homogeneous
      essential/periodic/saddle constraints, followed by consistent acceleration update.
    - For first-order parabolic PDEs (``M u_t + A u = b``), the state jumps by
      ``M du = w_k b_k`` subject to homogeneous essential/periodic/saddle constraints,
      resetting multi-step history across the discontinuity.

    Parameters
    ----------
    times : float or sequence of float
        Firing time ``t_0`` or 1D sequence of firing times ``[t_1, ..., t_K]``.
    spatial : float, callable, LinearForm, or sequence of LinearForm, optional
        Spatial load applied at each firing instant (e.g. :class:`~fem.PointSourceLinearForm`,
        :class:`~fem.CurveSourceLinearForm`, :class:`~fem.SourceLinearForm`, spatial callable
        ``g(x, y[, z])``, space-time callable ``g(x, y[, z], t)``, or scalar constant).
        Mutually exclusive with ``points``.
    weights : float or sequence of float, default 1.0
        Temporal impulse weight(s) ``w_k`` multiplying ``delta(t - t_k)``.
    points : array-like of shape (dim,) or (M, dim), optional
        Convenience shortcut constructing ``PointSourceLinearForm(points, weights=point_weights, ...)``
        for pure space-time Dirac delta sources ``sum_k w_k sum_m p_m delta(x - x_m) delta(t - t_k)``.
    point_weights : float or sequence of float, default 1.0
        Spatial weights passed to :class:`~fem.PointSourceLinearForm` when ``points`` is set.
    tol : float, default 1e-9
        Spatial point-location tolerance when ``points`` is set.
    deriv_order, multi_index, direction, normalize_direction : optional
        Spatial derivative options forwarded to :class:`~fem.PointSourceLinearForm` when ``points`` is set.
    """

    def __init__(
        self,
        times: float | int | Sequence[float] | FloatArray,
        spatial: ScalarOrFn | LinearForm | Sequence[LinearForm] | None = None,
        *,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        points: ArrayLike | None = None,
        point_weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | None = None,
        normalize_direction: bool = False,
        _events: list[tuple[float, object, float]] | None = None,
    ) -> None:
        if _events is not None:
            self._events: list[tuple[float, object, float]] = [(float(t), sp, float(w)) for t, sp, w in _events]
            return

        t_arr, w_arr = _normalize_times_and_weights(times, weights)

        if spatial is not None and points is not None:
            raise ValueError("Cannot pass both `spatial` and `points` to TemporalPointSource.")

        if points is not None:
            eff_spatial: object = PointSourceLinearForm(
                points,
                weights=point_weights,
                tol=tol,
                deriv_order=deriv_order,
                multi_index=multi_index,
                direction=direction,
                normalize_direction=normalize_direction,
            )
        else:
            if deriv_order is not None or multi_index is not None or direction is not None:
                raise ValueError(
                    "`deriv_order`/`multi_index`/`direction` require `points` in TemporalPointSource "
                    "(or pass a PointSourceLinearForm as `spatial`)."
                )
            if spatial is None:
                raise ValueError(
                    "Provide either `spatial` (e.g. PointSourceLinearForm, CurveSourceLinearForm, "
                    "callable, or scalar) or `points` in TemporalPointSource."
                )
            if isinstance(spatial, TemporalPointSource):
                raise TypeError("Cannot nest a TemporalPointSource inside `spatial`; combine with `+` or a list.")
            if isinstance(spatial, (list, tuple)):
                if len(spatial) == 0 or not all(isinstance(lf, LinearForm) for lf in spatial):
                    raise TypeError(
                        "spatial sequence in TemporalPointSource must be a non-empty sequence of LinearForm instances."
                    )
                eff_spatial = tuple(spatial)
            elif isinstance(spatial, LinearForm) or callable(spatial):
                eff_spatial = spatial
            elif not isinstance(spatial, (bool, np.bool_)) and isinstance(
                spatial, (int, float, np.integer, np.floating)
            ):
                val = float(spatial)
                if not np.isfinite(val):
                    raise ValueError(f"Scalar spatial value in TemporalPointSource must be finite, got {spatial!r}.")
                eff_spatial = val
            else:
                raise TypeError(
                    f"Unsupported spatial specification of type {type(spatial).__name__} in TemporalPointSource."
                )

        self._events = [(float(tk), eff_spatial, float(wk)) for tk, wk in zip(t_arr, w_arr)]

    @property
    def times(self) -> FloatArray:
        """1D float64 array of firing times for all impulse events."""
        return np.array([ev[0] for ev in self._events], dtype=np.float64)

    @property
    def weights(self) -> FloatArray:
        """1D float64 array of temporal impulse weights for all impulse events."""
        return np.array([ev[2] for ev in self._events], dtype=np.float64)

    @property
    def events(self) -> tuple[tuple[float, object, float], ...]:
        """Immutable tuple of ``(time, spatial_spec, weight)`` impulse events."""
        return tuple(self._events)

    def __add__(self, other: object) -> TemporalPointSource:
        if isinstance(other, TemporalPointSource):
            return TemporalPointSource(0.0, 1.0, _events=self._events + other._events)
        return NotImplemented

    def __repr__(self) -> str:
        return f"TemporalPointSource(n_events={len(self._events)}, times={self.times.tolist()})"


def _partition_source_spec(
    source_spec: TimeSourceSpec, dim: int
) -> tuple[list[LinearForm], Any, list[tuple[float, object, float]]]:
    """Split `source_spec` into `(static_forms, dynamic_source_spec, impulse_events)`."""
    if source_spec is None:
        return [], None, []
    if isinstance(source_spec, TemporalPointSource):
        return [], None, list(source_spec._events)
    if not isinstance(source_spec, (list, tuple)):
        return [], source_spec, []

    static_forms: list[LinearForm] = []
    dyn_items: list[tuple[str, Callable[..., Any]]] = []
    impulse_events: list[tuple[float, object, float]] = []

    for item in source_spec:
        if item is None:
            continue
        if isinstance(item, TemporalPointSource):
            impulse_events.extend(item._events)
            continue
        if isinstance(item, LinearForm):
            static_forms.append(item)
            continue
        if not isinstance(item, (bool, np.bool_)) and isinstance(item, (int, float, np.integer, np.floating)):
            val = float(item)
            if not np.isfinite(val):
                raise ValueError(f"Scalar source entry must be finite, got {item!r}.")
            if val != 0.0:
                static_forms.append(SourceLinearForm(val))
            continue
        if callable(item):
            kind = classify_time_callable(item, dim)
            if kind == "space_only":
                static_forms.append(SourceLinearForm(item))
            elif kind in ("space_time", "time_factory"):
                dyn_items.append((kind, item))
            else:
                raise ValueError(f"Unsupported source callable classification '{kind}'.")
            continue
        raise TypeError(
            "source sequence entries must be LinearForm, TemporalPointSource, scalar, or callable, "
            f"got {type(item).__name__}."
        )

    if len(dyn_items) == 0:
        return static_forms, None, impulse_events
    if len(dyn_items) == 1:
        return static_forms, dyn_items[0][1], impulse_events

    if all(kind == "space_time" for kind, _ in dyn_items) and dim in (2, 3):
        fns: list[Callable[..., Any]] = [fn for _, fn in dyn_items]
        if dim == 2:

            def _sum_st_2d(x: FloatArray, y: FloatArray, t: float, _fns: list[Callable[..., Any]] = fns) -> FloatArray:
                out = np.asarray(_fns[0](x, y, t), dtype=np.float64)
                for fn in _fns[1:]:
                    out = out + np.asarray(fn(x, y, t), dtype=np.float64)
                return out

            return static_forms, _sum_st_2d, impulse_events

        def _sum_st_3d(
            x: FloatArray, y: FloatArray, z: FloatArray, t: float, _fns: list[Callable[..., Any]] = fns
        ) -> FloatArray:
            out = np.asarray(_fns[0](x, y, z, t), dtype=np.float64)
            for fn in _fns[1:]:
                out = out + np.asarray(fn(x, y, z, t), dtype=np.float64)
            return out

        return static_forms, _sum_st_3d, impulse_events

    items_copy: list[tuple[str, Callable[..., Any]]] = list(dyn_items)

    def _sum_factory(t: float, _items: list[tuple[str, Callable[..., Any]]] = items_copy) -> list[LinearForm] | None:
        t_f = float(t)
        forms: list[LinearForm] = []
        for kind, fn in _items:
            if kind == "space_time":
                forms.append(SourceLinearForm(lambda *coords, _fn=fn, _t=t_f: _fn(*coords, _t)))
            else:
                raw = fn(t_f)
                if raw is None:
                    continue
                if isinstance(raw, LinearForm):
                    forms.append(raw)
                elif isinstance(raw, (list, tuple)):
                    for lf in raw:
                        if not isinstance(lf, LinearForm):
                            raise TypeError(
                                f"source(t) sequence entries must be LinearForm instances, got {type(lf).__name__}."
                            )
                        forms.append(lf)
                elif not callable(raw):
                    val = float(raw)
                    if val != 0.0:
                        forms.append(SourceLinearForm(val))
                else:
                    forms.append(SourceLinearForm(raw))
        return forms if forms else None

    return static_forms, _sum_factory, impulse_events


def _schedule_impulses_on_grid(
    times_grid: FloatArray, impulse_events: Sequence[tuple[float, object, float]]
) -> tuple[FloatArray, FloatArray, dict[int, list[tuple[object, float]]], BoolArray]:
    """Align impulse times onto `times_grid`, splitting only off-grid intervals containing active impulses."""
    if not impulse_events:
        return times_grid, np.diff(times_grid), {}, np.zeros(len(times_grid), dtype=bool)

    t0 = float(times_grid[0])
    t_end = float(times_grid[-1])
    tol_t = 1e-12 * max(1.0, t_end - t0)

    active: list[tuple[float, object, float]] = []
    for t_raw, sp, w in impulse_events:
        w_f = float(w)
        if w_f == 0.0:
            continue
        t_f = float(t_raw)
        if t_f < t0 - tol_t or t_f > t_end + tol_t:
            continue
        t_clamped = float(np.clip(t_f, t0, t_end))
        active.append((t_clamped, sp, w_f))

    if not active:
        return times_grid, np.diff(times_grid), {}, np.zeros(len(times_grid), dtype=bool)

    active.sort(key=lambda ev: ev[0])

    grid_times: list[float] = [float(v) for v in times_grid]
    grid_inserted: list[bool] = [False] * len(grid_times)

    for t_ev, _, _ in active:
        pos = bisect_left(grid_times, t_ev)
        matched = False
        if pos < len(grid_times) and abs(grid_times[pos] - t_ev) <= tol_t:
            matched = True
        if pos > 0 and abs(grid_times[pos - 1] - t_ev) <= tol_t:
            matched = True
        if not matched:
            grid_times.insert(pos, t_ev)
            grid_inserted.insert(pos, True)

    new_times_grid = np.asarray(grid_times, dtype=np.float64)
    new_dts = np.diff(new_times_grid)
    inserted_mask = np.asarray(grid_inserted, dtype=bool)

    schedule: dict[int, list[tuple[object, float]]] = {}
    for t_ev, sp, w_f in active:
        pos = bisect_left(grid_times, t_ev)
        if pos == 0:
            idx = 0
        elif pos >= len(grid_times):
            idx = len(grid_times) - 1
        else:
            idx = pos if abs(grid_times[pos] - t_ev) <= abs(t_ev - grid_times[pos - 1]) else pos - 1
        schedule.setdefault(idx, []).append((sp, w_f))

    return new_times_grid, new_dts, schedule, inserted_mask


def _assemble_single_spatial_load(space: FunctionSpace, spec: Any, quad_order: int | None) -> FloatArray:
    """Assemble one bound spatial load specification (`None`, `LinearForm`, sequence, scalar, or callable)."""
    b = np.zeros(space.n_dofs, dtype=np.float64)
    if spec is None:
        return b
    if isinstance(spec, LinearForm):
        spec.assemble(space, b, quad_order=quad_order)
        return b
    if isinstance(spec, (list, tuple)):
        for lf in spec:
            if not isinstance(lf, LinearForm):
                raise TypeError(
                    f"TemporalPointSource spatial sequence entries must be LinearForm instances, "
                    f"got {type(lf).__name__}."
                )
            lf.assemble(space, b, quad_order=quad_order)
        return b
    if not callable(spec):
        val = float(spec)
        if val != 0.0:
            SourceLinearForm(val).assemble(space, b, quad_order=quad_order)
        return b
    SourceLinearForm(spec).assemble(space, b, quad_order=quad_order)
    return b


def _assemble_impulse_vector(
    space: FunctionSpace,
    node_events: Sequence[tuple[object, float]],
    t_node: float,
    quad_order: int | None,
    static_cache: dict[int, FloatArray],
) -> FloatArray:
    """Assemble summed spatial load vector for all impulse events firing at `t_node`."""
    total = np.zeros(space.n_dofs, dtype=np.float64)
    dim = space.mesh.dim

    for spatial_spec, w in node_events:
        w_f = float(w)
        if w_f == 0.0:
            continue
        is_static = (
            isinstance(spatial_spec, (LinearForm, list, tuple))
            or not callable(spatial_spec)
            or classify_time_callable(spatial_spec, dim) == "space_only"
        )
        if is_static:
            key = id(spatial_spec)
            vec = static_cache.get(key)
            if vec is None:
                vec = _assemble_single_spatial_load(space, spatial_spec, quad_order)
                static_cache[key] = vec
        else:
            bound = bind_space_time_field(spatial_spec, float(t_node), dim)
            vec = _assemble_single_spatial_load(space, bound, quad_order)
        total += w_f * vec

    return total
