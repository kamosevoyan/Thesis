"""General essential, weak (Robin / Nitsche), periodic, and composite boundary conditions."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import bmat, csc_matrix, diags, lil_matrix
from scipy.spatial import cKDTree

from fem.forms.boundary import iter_boundary_facets, validate_exterior_facet_tag
from fem.forms.linear import (
    DirichletLinearForm,
    NeumannLinearForm,
    PointSourceLinearForm,
    _unpack_boundary_delta_source,
    assemble_boundary_delta,
    eval_scalar_field,
)
from fem.reference.quadrature import validate_quad_order

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Literal, Protocol, TypeAlias

    from fem.mesh.mesh import Mesh
    from fem.space.function_space import FunctionSpace
    from fem.typing import ArrayLike, CoeffOrTensor, DirichletMethod, FloatArray, IntArray, ScalarOrFn

    GradFn: TypeAlias = Callable[..., tuple[FloatArray, FloatArray] | FloatArray]
    HessFn: TypeAlias = Callable[..., tuple[FloatArray, FloatArray, FloatArray] | FloatArray]

    class _WeakBCProtocol(Protocol):
        def build_boundary_terms(self) -> tuple[csc_matrix, FloatArray]: ...
        def build_boundary_rhs(self) -> FloatArray: ...

    class _StrongBCProtocol(Protocol):
        def collect_block_constraints(
            self,
        ) -> tuple[dict[int, float], dict[tuple[int, ...], list[tuple[FloatArray, float]]]]: ...


def _validate_bc_tag(space: FunctionSpace, tag: str, bc_name: str) -> None:
    if tag not in space.mesh.facet_tags:
        raise KeyError(f"{bc_name}: unknown boundary tag '{tag}'. Available: {list(space.mesh.facet_tags)}")


def _validate_plate_bc_space(space: FunctionSpace, bc_name: str) -> None:
    if space.mesh.dim != 2:
        raise ValueError(f"{bc_name} requires a 2D mesh, got dim={space.mesh.dim}.")
    el = space.element
    if not getattr(el, "is_h2_compatible", False) or el.max_supported_deriv < 2:
        raise ValueError(
            f"{bc_name} requires an H2-compatible C1/C2 or nonconforming plate element "
            f"(e.g. 'Argyris', 'Bell', 'HCT', 'Morley', 'Zienkiewicz', 'BSQ5', 'C2Q60', 'KVQ7', 'C2FVS'), "
            f"got '{el.name}'."
        )


def _bc_smooth_arg(
    value: ScalarOrFn | PointSourceLinearForm | None, points: ArrayLike | None
) -> ScalarOrFn | PointSourceLinearForm | None:
    """Drop default scalar 0.0 smooth field when distributional `points` are provided."""
    if (
        points is not None
        and value is not None
        and not callable(value)
        and not isinstance(value, PointSourceLinearForm)
    ):
        if float(value) == 0.0:
            return None
    return value


class BoundaryCondition:
    """Common interface for all essential, natural, weak, periodic, saddle-point, and composite BCs."""

    space: FunctionSpace

    def apply(self, A: csc_matrix, b: FloatArray) -> tuple[csc_matrix, FloatArray]:
        raise NotImplementedError

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        return A

    def recover(self, u: FloatArray) -> FloatArray:
        return u


def _apply_symmetric_elimination(
    A: csc_matrix, b: FloatArray, bc_dofs: IntArray, bc_vals: FloatArray
) -> tuple[csc_matrix, FloatArray]:
    """Enforce u[bc_dofs] = bc_vals symmetrically: zero rows & cols, diag = 1, lift RHS."""
    if len(bc_dofs) == 0:
        return A, b
    n = A.shape[0]
    u_bc = np.zeros(n, dtype=np.float64)
    u_bc[bc_dofs] = bc_vals

    b_mod = b - A @ u_bc
    b_mod[bc_dofs] = bc_vals

    keep = np.ones(n, dtype=np.float64)
    keep[bc_dofs] = 0.0
    D_keep = diags(keep, format="csc")
    D_bc = diags(1.0 - keep, format="csc")
    A_mod = (D_keep @ A @ D_keep + D_bc).tocsc()
    return A_mod, b_mod


def _apply_bc_transform(
    A: csc_matrix, b: FloatArray, Q: csc_matrix | None, bc_dofs: IntArray, bc_vals: FloatArray
) -> tuple[csc_matrix, FloatArray]:
    """Rotate (A, b) by optional orthogonal Q and symmetrically eliminate constrained DOFs."""
    A_cur = (Q @ A @ Q.T).tocsc() if Q is not None else A
    b_cur = (Q @ b) if Q is not None else b
    return _apply_symmetric_elimination(A_cur, b_cur, bc_dofs, bc_vals)


def _eval_grad_field(
    u_val: ScalarOrFn, grad_val: GradFn | None, pts: FloatArray, fd_if_missing: bool = True
) -> FloatArray:
    """Return (N, 2) gradient at points, with optional central-FD fallback from u_val."""
    if grad_val is not None:
        res = grad_val(pts[:, 0], pts[:, 1])
        if isinstance(res, tuple):
            return np.stack(
                [
                    np.broadcast_to(np.asarray(res[0], dtype=np.float64), (len(pts),)),
                    np.broadcast_to(np.asarray(res[1], dtype=np.float64), (len(pts),)),
                ],
                axis=1,
            )
        return np.asarray(res, dtype=np.float64)
    if not fd_if_missing or not callable(u_val):
        return np.zeros((len(pts), 2), dtype=np.float64)
    eps = 1e-7
    gx = (
        eval_scalar_field(u_val, pts + np.array([eps, 0.0])) - eval_scalar_field(u_val, pts - np.array([eps, 0.0]))
    ) / (2.0 * eps)
    gy = (
        eval_scalar_field(u_val, pts + np.array([0.0, eps])) - eval_scalar_field(u_val, pts - np.array([0.0, eps]))
    ) / (2.0 * eps)
    return np.stack([gx, gy], axis=1)


def _eval_hess_field(
    u_val: ScalarOrFn, grad_val: GradFn | None, hess_val: HessFn | None, pts: FloatArray, fd_from_u: bool = True
) -> FloatArray:
    """Return (N, 3) Hessian [uxx, uxy, uyy] at points."""
    if hess_val is not None:
        res = hess_val(pts[:, 0], pts[:, 1])
        if isinstance(res, tuple):
            return np.stack([np.broadcast_to(np.asarray(r, dtype=np.float64), (len(pts),)) for r in res], axis=1)
        arr = np.asarray(res, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-2:] == (2, 2):
            return np.stack([arr[:, 0, 0], arr[:, 0, 1], arr[:, 1, 1]], axis=1)
        return arr
    if grad_val is not None:
        eps = 1e-6
        gx_p = _eval_grad_field(u_val, grad_val, pts + np.array([eps, 0.0]), fd_if_missing=False)
        gx_m = _eval_grad_field(u_val, grad_val, pts - np.array([eps, 0.0]), fd_if_missing=False)
        gy_p = _eval_grad_field(u_val, grad_val, pts + np.array([0.0, eps]), fd_if_missing=False)
        gy_m = _eval_grad_field(u_val, grad_val, pts - np.array([0.0, eps]), fd_if_missing=False)
        uxx = (gx_p[:, 0] - gx_m[:, 0]) / (2.0 * eps)
        uxy = (gy_p[:, 0] - gy_m[:, 0]) / (2.0 * eps)
        uyy = (gy_p[:, 1] - gy_m[:, 1]) / (2.0 * eps)
        return np.stack([uxx, uxy, uyy], axis=1)
    if not fd_from_u or not callable(u_val):
        return np.zeros((len(pts), 3), dtype=np.float64)
    eps = 1e-4
    u0 = eval_scalar_field(u_val, pts)
    uxx = (
        eval_scalar_field(u_val, pts + np.array([eps, 0.0]))
        - 2.0 * u0
        + eval_scalar_field(u_val, pts - np.array([eps, 0.0]))
    ) / (eps**2)
    uyy = (
        eval_scalar_field(u_val, pts + np.array([0.0, eps]))
        - 2.0 * u0
        + eval_scalar_field(u_val, pts - np.array([0.0, eps]))
    ) / (eps**2)
    uxy = (
        eval_scalar_field(u_val, pts + np.array([eps, eps]))
        - eval_scalar_field(u_val, pts + np.array([eps, -eps]))
        - eval_scalar_field(u_val, pts + np.array([-eps, eps]))
        + eval_scalar_field(u_val, pts + np.array([-eps, -eps]))
    ) / (4.0 * eps**2)
    return np.stack([uxx, uxy, uyy], axis=1)


def _fd_tangential_scalar(u_val: ScalarOrFn, pt: FloatArray, t: FloatArray, order: int) -> float:
    """Evaluate 3rd or 4th tangential derivative along unit vector `t` at `pt` (`O(h^4)` stencil)."""
    if not callable(u_val):
        return 0.0
    h = 2.5e-2
    offsets = np.arange(-3, 4, dtype=np.float64)[:, None] * (h * t[None, :])
    vals = eval_scalar_field(u_val, pt[None, :] + offsets)
    if order == 3:
        w = np.array([1.0, -8.0, 13.0, 0.0, -13.0, 8.0, -1.0], dtype=np.float64) / (8.0 * h**3)
    elif order == 4:
        w = np.array([-1.0, 12.0, -39.0, 56.0, -39.0, 12.0, -1.0], dtype=np.float64) / (6.0 * h**4)
    else:
        raise ValueError(f"Unsupported tangential derivative order {order}.")
    return float(np.dot(w, vals))


def _fd_tangential_normal(
    u_val: ScalarOrFn, grad_val: GradFn | None, pt: FloatArray, t: FloatArray, n: FloatArray, order_t: int
) -> float:
    """Evaluate `d_t^{order_t} (n . grad u)` at `pt` using `grad_val` (with central-FD fallback)."""
    if grad_val is None and not callable(u_val):
        return 0.0
    h = 2.5e-2 if grad_val is None else 1.5e-2
    offsets = np.arange(-2, 3, dtype=np.float64)[:, None] * (h * t[None, :])
    pts_s = pt[None, :] + offsets
    g_s = _eval_grad_field(u_val, grad_val, pts_s, fd_if_missing=True)
    gn = g_s @ n
    if order_t == 2:
        w = np.array([-1.0, 16.0, -30.0, 16.0, -1.0], dtype=np.float64) / (12.0 * h**2)
    elif order_t == 3:
        w = np.array([-1.0, 2.0, 0.0, -2.0, 1.0], dtype=np.float64) / (2.0 * h**3)
    else:
        raise ValueError(f"Unsupported tangential normal order {order_t}.")
    return float(np.dot(w, gn))


def _vertex_tag_tangents(mesh: Mesh, tag: str, corner_angle_deg: float = 15.0) -> dict[int, list[FloatArray]]:
    """Map each vertex on `tag` to 1 smoothed unit tangent (smooth/endpoint) or multiple tangents (corner)."""
    if tag not in mesh.facet_tags:
        raise KeyError(f"Unknown boundary tag '{tag}'. Available: {list(mesh.facet_tags)}")
    mask = mesh.facet_tags[tag]
    edge_indices = np.where(mask)[0]
    bnd_edges = mesh.edges[mask]

    vert_to_edges: dict[int, list[int]] = {}
    for eidx, (u, v) in zip(edge_indices, bnd_edges):
        vert_to_edges.setdefault(int(u), []).append(int(eidx))
        vert_to_edges.setdefault(int(v), []).append(int(eidx))

    sin_tol = np.sin(np.radians(corner_angle_deg))
    vert_tangents: dict[int, list[np.ndarray]] = {}
    for vidx, elist in vert_to_edges.items():
        if len(elist) == 1:
            vert_tangents[vidx] = [mesh.edge_tangents[elist[0]]]
        elif len(elist) == 2:
            t1 = mesh.edge_tangents[elist[0]]
            t2 = mesh.edge_tangents[elist[1]]
            cross_mag = abs(float(t1[0] * t2[1] - t1[1] * t2[0]))
            if cross_mag > sin_tol:
                vert_tangents[vidx] = [t1, t2]
            else:
                t_avg = t1 + (t2 if float(np.dot(t1, t2)) >= 0.0 else -t2)
                nrm = float(np.linalg.norm(t_avg))
                vert_tangents[vidx] = [t_avg / nrm if nrm > 0.0 else t1]
        else:
            vert_tangents[vidx] = [mesh.edge_tangents[e] for e in elist]
    return vert_tangents


def _compile_block_constraints(
    n_dofs: int,
    scalar_constraints: dict[int, float],
    block_constraints: dict[tuple[int, ...], list[tuple[FloatArray, float]]],
    svd_tol: float = 1e-6,
) -> tuple[csc_matrix | None, IntArray, FloatArray]:
    """Compile scalar and rank-revealing SVD block equations into `(Q, bc_dofs, bc_vals)`.

    Automatically merges overlapping blocks via connected components so mixed straight/curved
    or multi-condition corner vertices combine cleanly into one local orthogonal rotation.
    """
    scalars = {int(k): float(v) for k, v in scalar_constraints.items()}
    raw_blocks = {tuple(int(d) for d in k): list(v) for k, v in block_constraints.items() if len(v) > 0}

    # Merge any overlapping block keys via union-find over participating DOF indices
    blocks: dict[tuple[int, ...], list[tuple[np.ndarray, float]]] = {}
    if raw_blocks:
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for key in raw_blocks:
            for d in key:
                parent.setdefault(d, d)
            d0 = key[0]
            for d in key[1:]:
                union(d0, d)

        comp_members: dict[int, list[int]] = {}
        for d in parent:
            comp_members.setdefault(find(d), []).append(d)
        root_to_key = {r: tuple(sorted(set(ds))) for r, ds in comp_members.items()}

        for r, mkey in root_to_key.items():
            blocks[mkey] = []

        for key, eqs in raw_blocks.items():
            mkey = root_to_key[find(key[0])]
            if mkey == key:
                blocks[mkey].extend(eqs)
            else:
                pos_map = [mkey.index(d) for d in key]
                m_len = len(mkey)
                for row, rhs in eqs:
                    r_exp = np.zeros(m_len, dtype=np.float64)
                    r_exp[pos_map] = np.asarray(row, dtype=np.float64)
                    blocks[mkey].append((r_exp, float(rhs)))

    dof_to_block = {d: key for key in blocks for d in key}

    for d in list(scalars.keys()):
        if d in dof_to_block:
            key = dof_to_block[d]
            val = scalars.pop(d)
            e_row = np.zeros(len(key), dtype=np.float64)
            e_row[key.index(d)] = 1.0
            blocks[key].append((e_row, val))

    bc_dofs: list[int] = []
    bc_vals: list[float] = []
    for d in sorted(scalars.keys()):
        bc_dofs.append(d)
        bc_vals.append(scalars[d])

    Q: lil_matrix | None = None
    for block_dofs in sorted(blocks.keys()):
        eqs = blocks[block_dofs]
        rows: list[np.ndarray] = []
        rhss: list[float] = []
        for row, rhs in eqs:
            r_arr = np.asarray(row, dtype=np.float64)
            nrm = float(np.linalg.norm(r_arr))
            if nrm > 0.0:
                rows.append(r_arr / nrm)
                rhss.append(float(rhs) / nrm)
        if not rows:
            continue

        R = np.vstack(rows)
        c = np.asarray(rhss, dtype=np.float64)
        m = len(block_dofs)

        # Fast path: if every equation constrains a single coordinate DOF directly (axis-aligned edge),
        # eliminate those scalar DOFs directly without introducing an orthogonal rotation matrix Q.
        axis_map: dict[int, list[float]] = {}
        all_pure_axis = True
        for row_r, rhs_r in zip(rows, rhss):
            nz = np.where(np.abs(row_r) > 1e-12)[0]
            if len(nz) != 1:
                all_pure_axis = False
                break
            j_ax = int(nz[0])
            axis_map.setdefault(int(block_dofs[j_ax]), []).append(float(rhs_r / row_r[j_ax]))
        if all_pure_axis and axis_map:
            for d_idx in sorted(axis_map.keys()):
                bc_dofs.append(d_idx)
                bc_vals.append(float(np.mean(axis_map[d_idx])))
            continue
        U, s, Vt = np.linalg.svd(R, full_matrices=True)
        rank = int(np.sum(s > svd_tol * s[0])) if len(s) > 0 and s[0] > 0.0 else 0
        if rank == 0:
            continue

        y_con = (U[:, :rank].T @ c) / s[:rank]
        if rank == m:
            x_d = Vt.T @ y_con
            for d_idx, val in zip(block_dofs, x_d):
                bc_dofs.append(int(d_idx))
                bc_vals.append(float(val))
        else:
            if Q is None:
                Q = lil_matrix((n_dofs, n_dofs), dtype=np.float64)
                Q.setdiag(1.0)
            for r_idx, dr in enumerate(block_dofs):
                for c_idx, dc in enumerate(block_dofs):
                    Q[dr, dc] = Vt[r_idx, c_idx]
            for j in range(rank):
                bc_dofs.append(int(block_dofs[j]))
                bc_vals.append(float(y_con[j]))

    Q_csc = Q.tocsc() if Q is not None else None
    return Q_csc, np.asarray(bc_dofs, dtype=np.int64), np.asarray(bc_vals, dtype=np.float64)


def _assemble_facet_coo(
    space: FunctionSpace, rows_list: list[IntArray], cols_list: list[IntArray], vals_list: list[FloatArray]
) -> csc_matrix:
    n = space.n_dofs
    if not vals_list:
        return csc_matrix((n, n), dtype=np.float64)
    return csc_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n, n),
        dtype=np.float64,
    )


def _can_use_strong_tangential(space: FunctionSpace, tag: str) -> bool:
    """Return True when boundary `tag` has straight axis-aligned parallel sides (so strong tangential
    constraints require no rotation matrix Q and incur zero polygonal corner locking/bulging).
    """
    mesh = space.mesh
    from fem.transforms.geometry import BernadouCurvedMap

    if (
        mesh.dim != 2
        or mesh.geo_order > 1
        or mesh.geo_cells is not None
        or isinstance(space.geometry_map, BernadouCurvedMap)
    ):
        return False
    if tag not in mesh.facet_tags:
        return False
    mask = mesh.facet_tags[tag] & mesh.is_boundary_edge
    e_ids = np.where(mask)[0]
    if len(e_ids) == 0:
        return True

    # Require every boundary edge on `tag` to be axis-aligned so strong tangential constraints yield Q = None
    tangents = mesh.edge_tangents[e_ids]
    is_axis_aligned = (np.abs(tangents[:, 0]) < 1e-10) | (np.abs(tangents[:, 1]) < 1e-10)
    if not np.all(is_axis_aligned):
        return False

    # Verify every 2-edge boundary vertex is either parallel (straight side) or a sharp ~90-deg corner
    vert_to_edges: dict[int, list[int]] = {}
    for eidx, (u, v) in zip(e_ids, mesh.edges[e_ids]):
        vert_to_edges.setdefault(int(u), []).append(int(eidx))
        vert_to_edges.setdefault(int(v), []).append(int(eidx))

    n_corners = 0
    for elist in vert_to_edges.values():
        if len(elist) == 2:
            t1 = mesh.edge_tangents[elist[0]]
            t2 = mesh.edge_tangents[elist[1]]
            cross_mag = abs(float(t1[0] * t2[1] - t1[1] * t2[0]))
            if cross_mag > 1e-6:
                if cross_mag < 0.7:  # intermediate polygonal curve bend (< ~45 deg)
                    return False
                n_corners += 1
    return n_corners < len(vert_to_edges)


def _eval_dirichlet_bc_dofs(
    space: FunctionSpace, value: ScalarOrFn, bc_dofs: IntArray, quad_order: int | None = None
) -> FloatArray:
    """Evaluate strong Dirichlet DOF values (exact edge averages for RannacherTurek mean variant)."""
    if len(bc_dofs) == 0:
        return np.zeros(0, dtype=np.float64)
    el = space.element
    if getattr(el, "name", "") == "RannacherTurek" and getattr(el, "variant", "midpoint") == "mean":
        if not callable(value):
            return np.full(len(bc_dofs), float(value), dtype=np.float64)
        from fem.reference.quadrature import gauss_legendre_1d

        mesh = space.mesh
        q1d = gauss_legendre_1d(quad_order if quad_order is not None else 6)
        s = q1d.points[:, 0]
        w = q1d.weights
        e_ids = space.dof_entity_id[bc_dofs]
        if space.geometry_map.is_affine:
            xa = mesh.points[mesh.edges[e_ids, 0]]
            xb = mesh.points[mesh.edges[e_ids, 1]]
            pts_q = (1.0 - s)[None, :, None] * xa[:, None, :] + s[None, :, None] * xb[:, None, :]
            return eval_scalar_field(value, pts_q) @ w
        out = np.empty(len(bc_dofs), dtype=np.float64)
        cp = mesh.edge_to_cells[e_ids, 0]
        lep = mesh.edge_local_idx[e_ids, 0]
        for le in range(mesh.ref_cell.n_edges):
            mask = lep == le
            if not np.any(mask):
                continue
            ref_s = mesh.ref_cell.edge_map(le, s)
            geom = space.geometry_map.evaluate(mesh, ref_s, cp[mask], compute_hess=False)
            a_v, b_v = mesh.ref_cell.local_edges[le]
            dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
            dx_ds = np.einsum("cqab,b->cqa", geom.J, dxi_ds)
            ds_det = np.linalg.norm(dx_ds, axis=-1)
            w_ds = ds_det * w[None, :]
            g_vals = eval_scalar_field(value, geom.phys_pts)
            out[mask] = np.sum(g_vals * w_ds, axis=1) / np.sum(w_ds, axis=1)
        return out
    return eval_scalar_field(value, space.dof_coords[bc_dofs])


class DirichletBC(BoundaryCondition):
    """Dirichlet boundary condition u = value on a boundary tag.

    With ``method="auto"`` (default), automatically selects the simplest accurate variant:
    - Lagrange / Crouzeix-Raviart elements (no vertex derivative DOFs): strong scalar nodal
      elimination on boundary ``'u'`` DOFs.
    - Discontinuous DG elements (``DG_P1``, ``DG_P2``, ``DG_Q1``) and higher-order nonconforming
      elements (``Morley`` when ``dof_types is None``): symmetric Nitsche enforcement
      (``NitscheDirichletBC``, ``penalty=10.0``), or Courant penalty for piecewise-constant
      ``DG_P0`` / ``DG_Q0``.
    - Hermite / C1 / C2 elements on straight axis-aligned boundaries with parallel adjacent edges
      (e.g. rectangles, squares, L-shapes): strong tangential-derivative elimination
      (``PoissonHermiteBC`` with ``Q = None``, leaving the normal derivative free).
    - Hermite / C1 / C2 elements on polygonal approximations of curved domains or angled/curved
      boundaries: symmetric Nitsche enforcement (``NitscheDirichletBC``, ``penalty=4.0``).

    Explicit ``method`` choices:
    ``"auto"``, ``"strong"``, ``"nitsche"``, ``"nitsche_unsymmetric"``,
    ``"penalty"``, ``"lagrange"``, or ``"nodal"``.
    """

    _DEFAULT_DOF_TYPES: tuple[str, ...] = ("u", "u_1/3", "u_1/2", "u_2/3", "u_1/4", "u_3/4")
    _VALID_METHODS: tuple[str, ...] = (
        "auto",
        "strong",
        "nitsche",
        "nitsche_unsymmetric",
        "penalty",
        "lagrange",
        "nodal",
    )

    def __init__(
        self,
        space: FunctionSpace,
        value: ScalarOrFn | PointSourceLinearForm | None = 0.0,
        tag: str = "boundary",
        dof_types: tuple[str, ...] | list[str] | None = None,
        method: DirichletMethod | str = "auto",
        penalty: float | None = None,
        grad_val: GradFn | None = None,
        hess_val: HessFn | None = None,
        corner_angle_deg: float = 15.0,
        quad_order: int | None = None,
        multiplier_order: int | None = None,
        kappa: CoeffOrTensor | None = None,
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        if method not in self._VALID_METHODS:
            raise ValueError(f"Unknown DirichletBC method '{method}'. Use one of {self._VALID_METHODS}.")
        _validate_bc_tag(space, tag, "DirichletBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="DirichletBC")
        if space.element.dof_layout.discontinuous and method in ("strong", "nodal"):
            raise ValueError(
                f"DirichletBC(method='{method}') cannot be used with discontinuous element '{space.element.name}'; "
                "use method='auto', 'nitsche', or 'penalty' instead."
            )
        self.space = space
        self.value = value
        self.tag = tag
        self.method = method
        self.quad_order = quad_order
        self.corner_angle_deg = float(corner_angle_deg)
        if dof_types is None:
            layout = space.element.dof_layout
            val_types = [
                dt
                for dt in (*layout.vertex_dofs, *layout.edge_dofs, *layout.face_dofs)
                if dt == "u" or str(dt).startswith("u_")
            ]
            self.dof_types = tuple(dict.fromkeys((*self._DEFAULT_DOF_TYPES, *val_types)))
        else:
            self.dof_types = tuple(dof_types)
        self.bc_dofs = space.boundary_dofs(tag=tag, dof_types=self.dof_types)

        has_delta = (points is not None) or isinstance(value, PointSourceLinearForm)
        if not has_delta and (deriv_order is not None or multi_index is not None or direction is not None):
            raise ValueError("`deriv_order`/`multi_index`/`direction` require `points` in DirichletBC.")

        eff_method = method
        if has_delta:
            if eff_method in ("strong", "nodal"):
                raise ValueError(
                    "Distributional boundary data (`points` / PointSourceLinearForm) requires a weak "
                    "Dirichlet method ('auto', 'nitsche', 'nitsche_unsymmetric', 'penalty', or 'lagrange')."
                )
            if eff_method == "auto":
                eff_method = "nitsche" if space.element.max_supported_deriv >= 1 else "penalty"

        has_deriv_dofs = "ux" in space.element.dof_layout.vertex_dofs
        if eff_method == "auto" and space.element.dof_layout.discontinuous:
            eff_method = "nitsche" if space.element.degree >= 1 else "penalty"
        elif (
            eff_method == "auto"
            and dof_types is None
            and space.element.is_nonconforming
            and space.element.degree >= 2
            and not has_deriv_dofs
        ):
            # Nonconforming elements like Morley (degree 2) have only vertex 'u' DOFs, so strong
            # nodal elimination leaves quadratic edge bubbles unconstrained on boundary edges.
            eff_method = "nitsche"

        is_dg_or_nc = space.element.dof_layout.discontinuous or space.element.is_nonconforming
        default_nitsche_pen = 10.0 if is_dg_or_nc else 4.0

        self._weak_impl: NitscheDirichletBC | PenaltyDirichletBC | None = None
        self._strong_impl: PoissonHermiteBC | None = None
        self._saddle_impl: LagrangeMultiplierDirichletBC | None = None

        if eff_method == "nitsche":
            self._weak_impl = NitscheDirichletBC(
                space,
                value=value,
                tag=tag,
                penalty=default_nitsche_pen if penalty is None else penalty,
                quad_order=quad_order,
                symmetric=True,
                kappa=kappa,
                points=points,
                weights=weights,
                tol=tol,
                deriv_order=deriv_order,
                multi_index=multi_index,
                direction=direction,
                normalize_direction=normalize_direction,
            )
        elif eff_method == "nitsche_unsymmetric":
            self._weak_impl = NitscheDirichletBC(
                space,
                value=value,
                tag=tag,
                penalty=1.0 if penalty is None else penalty,
                quad_order=quad_order,
                symmetric=False,
                kappa=kappa,
                points=points,
                weights=weights,
                tol=tol,
                deriv_order=deriv_order,
                multi_index=multi_index,
                direction=direction,
                normalize_direction=normalize_direction,
            )
        elif eff_method == "penalty":
            self._weak_impl = PenaltyDirichletBC(
                space,
                value=value,
                tag=tag,
                penalty=1e6 if penalty is None else penalty,
                quad_order=quad_order,
                points=points,
                weights=weights,
                tol=tol,
                deriv_order=deriv_order,
                multi_index=multi_index,
                direction=direction,
                normalize_direction=normalize_direction,
            )
        elif eff_method == "lagrange":
            self._saddle_impl = LagrangeMultiplierDirichletBC(
                space,
                value=value,
                tag=tag,
                multiplier_order=multiplier_order,
                quad_order=quad_order,
                points=points,
                weights=weights,
                tol=tol,
                deriv_order=deriv_order,
                multi_index=multi_index,
                direction=direction,
                normalize_direction=normalize_direction,
            )
        elif eff_method == "strong" and dof_types is None and has_deriv_dofs:
            assert value is not None and not isinstance(value, PointSourceLinearForm)
            self._strong_impl = PoissonHermiteBC(
                space, u_val=value, grad_val=grad_val, hess_val=hess_val, tag=tag, corner_angle_deg=corner_angle_deg
            )
        elif eff_method == "auto" and dof_types is None and has_deriv_dofs:
            if _can_use_strong_tangential(space, tag):
                assert value is not None and not isinstance(value, PointSourceLinearForm)
                self._strong_impl = PoissonHermiteBC(
                    space, u_val=value, grad_val=grad_val, hess_val=hess_val, tag=tag, corner_angle_deg=corner_angle_deg
                )
            else:
                self._weak_impl = NitscheDirichletBC(
                    space,
                    value=value,
                    tag=tag,
                    penalty=4.0 if penalty is None else penalty,
                    quad_order=quad_order,
                    symmetric=True,
                    kappa=kappa,
                )

    @property
    def _is_weak(self) -> bool:
        return self._weak_impl is not None

    @property
    def _is_saddle(self) -> bool:
        return self._saddle_impl is not None

    def build_constraint_system(self) -> tuple[csc_matrix, np.ndarray]:
        if self._saddle_impl is not None:
            return self._saddle_impl.build_constraint_system()
        return csc_matrix((0, self.space.n_dofs), dtype=np.float64), np.zeros(0, dtype=np.float64)

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        if self._weak_impl is not None:
            return self._weak_impl.build_boundary_terms()
        n = self.space.n_dofs
        return csc_matrix((n, n), dtype=np.float64), np.zeros(n, dtype=np.float64)

    def build_boundary_rhs(self) -> np.ndarray:
        if self._weak_impl is not None:
            return self._weak_impl.build_boundary_rhs()
        return np.zeros(self.space.n_dofs, dtype=np.float64)

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        if self._weak_impl is not None:
            return self._weak_impl.apply_matrix(A)
        return A

    def collect_block_constraints(
        self,
    ) -> tuple[dict[int, float], dict[tuple[int, ...], list[tuple[FloatArray, float]]]]:
        if self._weak_impl is not None or self._saddle_impl is not None:
            return {}, {}
        if self._strong_impl is not None:
            return self._strong_impl.collect_block_constraints()
        if len(self.bc_dofs) == 0:
            return {}, {}
        assert self.value is not None and not isinstance(self.value, PointSourceLinearForm)
        vals = _eval_dirichlet_bc_dofs(self.space, self.value, self.bc_dofs, quad_order=self.quad_order)
        return {int(d): float(v) for d, v in zip(self.bc_dofs, vals)}, {}

    def build_constraint_transform(self) -> tuple[csc_matrix | None, IntArray, FloatArray]:
        """Return `(Q, bc_dofs, bc_vals)` for uniform BC handling."""
        if self._weak_impl is not None or self._saddle_impl is not None:
            return None, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        if self._strong_impl is not None:
            return self._strong_impl.build_constraint_transform()
        if len(self.bc_dofs) == 0:
            return None, self.bc_dofs, np.zeros(0, dtype=np.float64)
        assert self.value is not None and not isinstance(self.value, PointSourceLinearForm)
        vals = _eval_dirichlet_bc_dofs(self.space, self.value, self.bc_dofs, quad_order=self.quad_order)
        return None, self.bc_dofs, vals

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        if self._saddle_impl is not None:
            return self._saddle_impl.apply(A, b)
        if self._weak_impl is not None:
            return self._weak_impl.apply(A, b)
        if self._strong_impl is not None:
            return self._strong_impl.apply(A, b)
        Q, bc_dofs, vals = self.build_constraint_transform()
        return _apply_bc_transform(A, b, Q, bc_dofs, vals)

    def recover(self, u: np.ndarray) -> np.ndarray:
        if self._saddle_impl is not None:
            return self._saddle_impl.recover(u)
        if self._strong_impl is not None:
            return self._strong_impl.recover(u)
        return u


def _curved_arc_c4_equations(
    v_types: list[str],
    curved_geom_c2: tuple[FloatArray, FloatArray, float, float, float],
    pt_v: FloatArray,
    u_val: ScalarOrFn,
    grad_val: GradFn | None,
    hess_val: HessFn | None,
    g_pt: FloatArray | None,
    h_pt: FloatArray | None,
    max_order: int,
    include_normal_slope: bool,
) -> tuple[list[int], list[tuple[FloatArray, float]]]:
    """Build coupled intrinsic curve C^k equations `(k=1..max_order)` at a curved boundary vertex."""
    import math

    t, n, kappa, kp, kpp = curved_geom_c2
    order_names = (
        ("ux", "uy"),
        ("uxx", "uxy", "uyy"),
        ("uxxx", "uxxy", "uxyy", "uyyy"),
        ("uxxxx", "uxxxy", "uxxyy", "uxyyy", "uyyyy"),
    )
    active_names: list[str] = []
    for o in range(1, max_order + 1):
        active_names.extend(order_names[o - 1])
    active_idx = [v_types.index(nm) for nm in active_names]
    n_cols = len(active_idx)

    exps = [(p, k - p) for k in range(1, max_order + 1) for p in range(k, -1, -1)]
    facts = [math.factorial(p) * math.factorial(q) for p, q in exps]

    # Unit-speed arc gamma(s) = gamma(0) + c1 s + c2 s^2 + c3 s^3 + c4 s^4
    c_g = np.zeros((2, 5), dtype=np.float64)
    c_g[:, 1] = t
    c_g[:, 2] = -0.5 * kappa * n
    c_g[:, 3] = (-kp * n - (kappa * kappa) * t) / 6.0
    c_g[:, 4] = (((kappa**3) - kpp) * n - 3.0 * kappa * kp * t) / 24.0

    # Unit outward normal n(s) = n0 + n1 s + n2 s^2 + n3 s^3
    n_s = np.zeros((2, 5), dtype=np.float64)
    n_s[:, 0] = n
    n_s[:, 1] = kappa * t
    n_s[:, 2] = 0.5 * (kp * t - (kappa * kappa) * n)
    n_s[:, 3] = ((kpp - kappa**3) * t - 3.0 * kappa * kp * n) / 6.0

    def _p1d_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros(5, dtype=np.float64)
        for i in range(5):
            for j in range(5 - i):
                out[i + j] += a[i] * b[j]
        return out

    dxp = [np.zeros(5, dtype=np.float64) for _ in range(max_order + 1)]
    dyp = [np.zeros(5, dtype=np.float64) for _ in range(max_order + 1)]
    dxp[0][0] = 1.0
    dyp[0][0] = 1.0
    for k in range(1, max_order + 1):
        dxp[k] = _p1d_mul(dxp[k - 1], c_g[0])
        dyp[k] = _p1d_mul(dyp[k - 1], c_g[1])

    facts_1d = [float(math.factorial(k)) for k in range(max_order + 1)]
    rows_u = np.zeros((max_order, n_cols), dtype=np.float64)
    rows_gn = np.zeros((max(0, max_order - 1), n_cols), dtype=np.float64) if include_normal_slope else None

    for col_i, (p, q) in enumerate(exps):
        u_1d = _p1d_mul(dxp[p], dyp[q]) / float(facts[col_i])
        for ord_k in range(1, max_order + 1):
            rows_u[ord_k - 1, col_i] = facts_1d[ord_k] * u_1d[ord_k]
        if rows_gn is not None:
            ux_1d = (
                _p1d_mul(dxp[p - 1], dyp[q]) / float(math.factorial(p - 1) * math.factorial(q))
                if p >= 1
                else np.zeros(5)
            )
            uy_1d = (
                _p1d_mul(dxp[p], dyp[q - 1]) / float(math.factorial(p) * math.factorial(q - 1))
                if q >= 1
                else np.zeros(5)
            )
            gn_1d = _p1d_mul(ux_1d, n_s[0]) + _p1d_mul(uy_1d, n_s[1])
            for ord_m in range(1, max_order):
                rows_gn[ord_m - 1, col_i] = facts_1d[ord_m] * gn_1d[ord_m]

    def _eval_arc_pts(s_arr: np.ndarray) -> np.ndarray:
        sp_p = np.stack([s_arr**m for m in range(1, 5)], axis=0)
        return pt_v[None, :] + (c_g[:, 1:] @ sp_p).T

    rhs_u = np.zeros(max_order, dtype=np.float64)
    if callable(u_val) or grad_val is not None or hess_val is not None:
        if max_order >= 1 and g_pt is not None:
            rhs_u[0] = float(np.dot(t, g_pt))
        if max_order >= 2 and g_pt is not None and h_pt is not None:
            tx, ty = float(t[0]), float(t[1])
            nx, ny = float(n[0]), float(n[1])
            rhs_u[1] = -kappa * (nx * float(g_pt[0]) + ny * float(g_pt[1])) + (
                tx * tx * float(h_pt[0]) + 2.0 * tx * ty * float(h_pt[1]) + ty * ty * float(h_pt[2])
            )
        if max_order >= 3 and callable(u_val):
            h_s = 2.0e-2
            s_st = np.arange(-3, 4, dtype=np.float64) * h_s
            vals_st = eval_scalar_field(u_val, _eval_arc_pts(s_st))
            w3 = np.array([1.0, -8.0, 13.0, 0.0, -13.0, 8.0, -1.0], dtype=np.float64) / (8.0 * h_s**3)
            rhs_u[2] = float(np.dot(w3, vals_st))
            if max_order >= 4:
                w4 = np.array([-1.0, 12.0, -39.0, 56.0, -39.0, 12.0, -1.0], dtype=np.float64) / (6.0 * h_s**4)
                rhs_u[3] = float(np.dot(w4, vals_st))

    eqs: list[tuple[np.ndarray, float]] = []
    start_k = 1 if include_normal_slope else 0
    for idx_r in range(start_k, max_order):
        eqs.append((rows_u[idx_r], float(rhs_u[idx_r])))

    if rows_gn is not None:
        rhs_gn = np.zeros(max(0, max_order - 1), dtype=np.float64)
        if callable(u_val) or grad_val is not None or hess_val is not None:
            if max_order >= 2 and g_pt is not None and h_pt is not None:
                H_mat = np.array([[h_pt[0], h_pt[1]], [h_pt[1], h_pt[2]]], dtype=np.float64)
                rhs_gn[0] = float(n @ H_mat @ t + kappa * np.dot(t, g_pt))
            if max_order >= 3:
                h_n = 2.5e-2 if grad_val is None else 1.5e-2
                s_st = np.arange(-2, 3, dtype=np.float64) * h_n
                pts_st = _eval_arc_pts(s_st)
                g_st = _eval_grad_field(u_val, grad_val, pts_st, fd_if_missing=True)
                sp_n = np.stack([s_st**m for m in range(4)], axis=0)
                n_st = (n_s[:, :4] @ sp_n).T
                gn_st = np.sum(g_st * n_st, axis=1)
                w2 = np.array([-1.0, 16.0, -30.0, 16.0, -1.0], dtype=np.float64) / (12.0 * h_n**2)
                rhs_gn[1] = float(np.dot(w2, gn_st))
                if max_order >= 4:
                    w3n = np.array([-1.0, 2.0, 0.0, -2.0, 1.0], dtype=np.float64) / (2.0 * h_n**3)
                    rhs_gn[2] = float(np.dot(w3n, gn_st))
        for idx_r in range(max(0, max_order - 1)):
            eqs.append((rows_gn[idx_r], float(rhs_gn[idx_r])))

    return active_idx, eqs


class PoissonHermiteBC(BoundaryCondition):
    """Proper 2nd-order Poisson (and polygonal simply-supported) Dirichlet BC for Hermite and C1 elements.

    Constrains u = g on boundary vertices on `tag`, ONLY tangential du/dt along single-edge
    endpoints and smooth boundary vertices (leaving du/dn free), full (ux, uy) at true corners,
    and tangential d^2u/dt^2 for quintic C1 elements (Argyris, Bell).
    """

    def __init__(
        self,
        space: FunctionSpace,
        u_val: ScalarOrFn = 0.0,
        grad_val: GradFn | None = None,
        hess_val: HessFn | None = None,
        tag: str = "boundary",
        corner_angle_deg: float = 15.0,
        constrain_tangential_hessian: bool = True,
    ) -> None:
        self.space = space
        self.u_val = u_val
        self.grad_val = grad_val
        self.hess_val = hess_val
        self.tag = tag
        self.corner_angle_deg = corner_angle_deg
        self.constrain_tangential_hessian = constrain_tangential_hessian
        self._Q: csc_matrix | None = None

    def collect_block_constraints(
        self,
    ) -> tuple[dict[int, float], dict[tuple[int, ...], list[tuple[np.ndarray, float]]]]:
        space = self.space
        mesh = space.mesh
        bnd_verts = mesh.boundary_vertices(tag=self.tag)
        layout = space.element.dof_layout

        scalars: dict[int, float] = {}
        blocks: dict[tuple[int, ...], list[tuple[np.ndarray, float]]] = {}

        if len(bnd_verts) > 0:
            vert_tangents = _vertex_tag_tangents(mesh, self.tag, self.corner_angle_deg)
            curved_vgeom = (
                space.geometry_map.boundary_vertex_geometry(self.tag)
                if hasattr(space.geometry_map, "boundary_vertex_geometry")
                else {}
            )
            curved_vgeom_c2: dict[int, tuple[FloatArray, FloatArray, float, float, float]] = (
                space.geometry_map.boundary_vertex_c2_geometry(self.tag)
                if hasattr(space.geometry_map, "boundary_vertex_c2_geometry")
                else {v_k: (vals[0], vals[1], float(vals[2]), 0.0, 0.0) for v_k, vals in curved_vgeom.items()}
            )
            v_map = space.vertex_dof_map
            d_types = list(layout.vertex_dofs)
            pts_v = mesh.points[bnd_verts]

            if "u" in d_types:
                i_u = d_types.index("u")
                u_vals = eval_scalar_field(self.u_val, pts_v)
                for v, val in zip(bnd_verts, u_vals):
                    scalars[int(v_map[v, i_u])] = float(val)

            has_grad = "ux" in d_types and "uy" in d_types
            has_hess = self.constrain_tangential_hessian and all(k in d_types for k in ("uxx", "uxy", "uyy"))
            has_d3 = all(k in d_types for k in ("uxxx", "uxxy", "uxyy", "uyyy"))
            has_d4 = all(k in d_types for k in ("uxxxx", "uxxxy", "uxxyy", "uxyyy", "uyyyy"))
            g_all = _eval_grad_field(self.u_val, self.grad_val, pts_v, fd_if_missing=True) if has_grad else None
            h_all = (
                _eval_hess_field(self.u_val, self.grad_val, self.hess_val, pts_v, fd_from_u=True) if has_hess else None
            )

            for k, v in enumerate(bnd_verts):
                v_i = int(v)
                if v_i in curved_vgeom_c2 and has_grad and has_hess:
                    assert g_all is not None and h_all is not None
                    max_ord = 4 if (has_d3 and has_d4) else (3 if has_d3 else 2)
                    act_idx, eqs_c = _curved_arc_c4_equations(
                        d_types,
                        curved_vgeom_c2[v_i],
                        pts_v[k],
                        self.u_val,
                        self.grad_val,
                        self.hess_val,
                        g_all[k],
                        h_all[k],
                        max_order=max_ord,
                        include_normal_slope=False,
                    )
                    key_c = tuple(int(v_map[v_i, i_d]) for i_d in act_idx)
                    blocks.setdefault(key_c, []).extend(eqs_c)
                else:
                    tangents = [curved_vgeom[v_i][0]] if v_i in curved_vgeom else vert_tangents[v_i]
                    if has_grad:
                        assert g_all is not None
                        key2 = (int(v_map[v_i, d_types.index("ux")]), int(v_map[v_i, d_types.index("uy")]))
                        eqs2 = blocks.setdefault(key2, [])
                        gx, gy = float(g_all[k, 0]), float(g_all[k, 1])
                        for t in tangents:
                            tx, ty = float(t[0]), float(t[1])
                            eqs2.append((np.array([tx, ty], dtype=np.float64), tx * gx + ty * gy))
                    if has_hess:
                        assert h_all is not None
                        key3 = (
                            int(v_map[v_i, d_types.index("uxx")]),
                            int(v_map[v_i, d_types.index("uxy")]),
                            int(v_map[v_i, d_types.index("uyy")]),
                        )
                        eqs3 = blocks.setdefault(key3, [])
                        hk = h_all[k]
                        for t in tangents:
                            tx, ty = float(t[0]), float(t[1])
                            r_tt = np.array([tx * tx, 2.0 * tx * ty, ty * ty], dtype=np.float64)
                            eqs3.append((r_tt, float(r_tt @ hk)))
                    if has_d3:
                        key4 = tuple(int(v_map[v_i, d_types.index(nm)]) for nm in ("uxxx", "uxxy", "uxyy", "uyyy"))
                        eqs4 = blocks.setdefault(key4, [])
                        pt_v = pts_v[k]
                        for t in tangents:
                            tx, ty = float(t[0]), float(t[1])
                            r_ttt = np.array([tx**3, 3.0 * tx**2 * ty, 3.0 * tx * ty**2, ty**3], dtype=np.float64)
                            eqs4.append((r_ttt, _fd_tangential_scalar(self.u_val, pt_v, t, order=3)))
                    if has_d4:
                        key5_d4 = tuple(
                            int(v_map[v_i, d_types.index(nm)]) for nm in ("uxxxx", "uxxxy", "uxxyy", "uxyyy", "uyyyy")
                        )
                        eqs5_d4 = blocks.setdefault(key5_d4, [])
                        pt_v = pts_v[k]
                        for t in tangents:
                            tx, ty = float(t[0]), float(t[1])
                            r_tttt = np.array(
                                [tx**4, 4.0 * tx**3 * ty, 6.0 * tx**2 * ty**2, 4.0 * tx * ty**3, ty**4],
                                dtype=np.float64,
                            )
                            eqs5_d4.append((r_tttt, _fd_tangential_scalar(self.u_val, pt_v, t, order=4)))

        # Edge scalar u DOFs (e.g. FullHeptic u_1/4, u_3/4 on boundary edges)
        if len(layout.edge_dofs) > 0:
            f_mask = mesh.facet_tags[self.tag]
            e_ids = np.where(f_mask)[0]
            if len(e_ids) > 0:
                for d_slot, dt_name in enumerate(layout.edge_dofs):
                    if dt_name == "u" or dt_name.startswith("u_"):
                        dofs_col = space.edge_dof_map[e_ids, d_slot]
                        vals_col = eval_scalar_field(self.u_val, space.dof_coords[dofs_col])
                        for dof_id, val in zip(dofs_col, vals_col):
                            scalars[int(dof_id)] = float(val)

        return scalars, blocks

    def build_constraint_transform(self) -> tuple[csc_matrix | None, np.ndarray, np.ndarray]:
        """Build orthogonal boundary rotation Q and constrained DOF indices/values."""
        scalars, blocks = self.collect_block_constraints()
        Q, bc_dofs, bc_vals = _compile_block_constraints(self.space.n_dofs, scalars, blocks)
        self._Q = Q
        return Q, bc_dofs, bc_vals

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        Q, bc_dofs, bc_vals = self.build_constraint_transform()
        return _apply_bc_transform(A, b, Q, bc_dofs, bc_vals)

    def recover(self, u_sol: np.ndarray) -> np.ndarray:
        """Transform rotated boundary derivatives back to physical coordinates."""
        if self._Q is None:
            return u_sol
        return self._Q.T @ u_sol


class SimplySupportedBC(BoundaryCondition):
    """Simply-supported (Navier / hinged) plate BC (u = g on boundary, bending moment free).

    Supports the same ``method`` options as ``DirichletBC`` (``"auto"``, ``"strong"``,
    ``"nitsche"``, ``"nitsche_unsymmetric"``, ``"penalty"``, ``"lagrange"``, ``"nodal"``).
    With ``method="auto"``, uses strong tangential constraints (``PoissonHermiteBC``) on
    straight axis-aligned parallel-edge boundaries, symmetric Nitsche on polygonal/curved
    boundaries, and nodal ``'u'`` elimination on Morley (leaving normal slope edge DOFs free).
    """

    def __init__(
        self,
        space: FunctionSpace,
        u_val: ScalarOrFn = 0.0,
        grad_val: GradFn | None = None,
        hess_val: HessFn | None = None,
        tag: str = "boundary",
        corner_angle_deg: float = 15.0,
        constrain_tangential_hessian: bool = True,
        method: DirichletMethod | str = "auto",
        penalty: float | None = None,
        quad_order: int | None = None,
        multiplier_order: int | None = None,
    ) -> None:
        _validate_plate_bc_space(space, "SimplySupportedBC")
        _validate_bc_tag(space, tag, "SimplySupportedBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="SimplySupportedBC")
        self.space = space
        self.u_val = u_val
        self.tag = tag
        self.method = method
        self.corner_angle_deg = float(corner_angle_deg)
        self._impl: PoissonHermiteBC | DirichletBC
        v_types = space.element.dof_layout.vertex_dofs
        if "ux" in v_types and "uy" in v_types:
            if method == "strong" or (method == "auto" and _can_use_strong_tangential(space, tag)):
                self._impl = PoissonHermiteBC(
                    space,
                    u_val=u_val,
                    grad_val=grad_val,
                    hess_val=hess_val,
                    tag=tag,
                    corner_angle_deg=corner_angle_deg,
                    constrain_tangential_hessian=constrain_tangential_hessian,
                )
            else:
                self._impl = DirichletBC(
                    space,
                    value=u_val,
                    tag=tag,
                    method=method,
                    penalty=penalty,
                    grad_val=grad_val,
                    hess_val=hess_val,
                    corner_angle_deg=corner_angle_deg,
                    quad_order=quad_order,
                    multiplier_order=multiplier_order,
                )
        else:
            if method in ("auto", "strong", "nodal"):
                self._impl = DirichletBC(space, value=u_val, tag=tag, dof_types=("u",))
            else:
                self._impl = DirichletBC(
                    space,
                    value=u_val,
                    tag=tag,
                    method=method,
                    penalty=penalty,
                    quad_order=quad_order,
                    multiplier_order=multiplier_order,
                )

    @property
    def _is_weak(self) -> bool:
        return bool(getattr(self._impl, "_is_weak", False))

    @property
    def _is_saddle(self) -> bool:
        return bool(getattr(self._impl, "_is_saddle", False))

    def build_boundary_terms(self) -> tuple[csc_matrix, FloatArray]:
        if isinstance(self._impl, DirichletBC):
            return self._impl.build_boundary_terms()
        n = self.space.n_dofs
        return csc_matrix((n, n), dtype=np.float64), np.zeros(n, dtype=np.float64)

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        return self._impl.apply_matrix(A)

    def collect_block_constraints(
        self,
    ) -> tuple[dict[int, float], dict[tuple[int, ...], list[tuple[FloatArray, float]]]]:
        return self._impl.collect_block_constraints()

    def build_constraint_transform(self) -> tuple[csc_matrix | None, IntArray, FloatArray]:
        return self._impl.build_constraint_transform()

    def build_constraint_system(self) -> tuple[csc_matrix, FloatArray]:
        if isinstance(self._impl, DirichletBC):
            return self._impl.build_constraint_system()
        return csc_matrix((0, self.space.n_dofs), dtype=np.float64), np.zeros(0, dtype=np.float64)

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        return self._impl.apply(A, b)

    def recover(self, u_sol: np.ndarray) -> np.ndarray:
        return self._impl.recover(u_sol)


class ClampedBC(BoundaryCondition):
    """Clamped plate boundary condition for Biharmonic problems (u = g, grad u = grad g on boundary).

    Automatically handles Argyris, Bell, HCT, rHCT, BicubicHermite (including `uxy` from
    `hess_val` or FD of `grad_val`), and Morley, plus optional `constrain_hessian=True`
    leaving only pure normal curvature u_nn free at smooth/single-edge vertices.
    """

    def __init__(
        self,
        space: FunctionSpace,
        u_val: ScalarOrFn = 0.0,
        grad_val: GradFn | None = None,
        tag: str = "boundary",
        constrain_hessian: bool = True,
        corner_angle_deg: float = 15.0,
        hess_val: HessFn | None = None,
        method: Literal["strong", "nitsche"] | str = "strong",
        nu: float = 0.0,
        penalty: float = 20.0,
        dn_val: ScalarOrFn | None = None,
        quad_order: int | None = None,
    ) -> None:
        if method not in ("strong", "nitsche"):
            raise ValueError(f"Unknown ClampedBC method '{method}'. Use 'strong' or 'nitsche'.")
        _validate_plate_bc_space(space, "ClampedBC")
        _validate_bc_tag(space, tag, "ClampedBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="ClampedBC")
        self.space = space
        self.u_val = u_val
        self.grad_val = grad_val
        self.hess_val = hess_val
        self.dn_val = dn_val
        self.tag = tag
        self.constrain_hessian = constrain_hessian
        self.corner_angle_deg = corner_angle_deg
        self.method = method
        self._Q: csc_matrix | None = None
        self._composite_impl: CompositeBC | None = None
        if method == "nitsche":
            ss = SimplySupportedBC(
                space,
                u_val=u_val,
                grad_val=grad_val,
                hess_val=hess_val,
                tag=tag,
                corner_angle_deg=corner_angle_deg,
                constrain_tangential_hessian=constrain_hessian,
            )
            slope = NitscheNormalSlopeBC(
                space,
                value=0.0 if dn_val is None else dn_val,
                grad_val=grad_val if dn_val is None else None,
                tag=tag,
                nu=nu,
                penalty=penalty,
                quad_order=quad_order,
            )
            self._composite_impl = CompositeBC(space, [ss, slope])

    def collect_block_constraints(
        self,
    ) -> tuple[dict[int, float], dict[tuple[int, ...], list[tuple[np.ndarray, float]]]]:
        space = self.space
        mesh = space.mesh
        layout = space.element.dof_layout
        v_types = list(layout.vertex_dofs)

        bnd_verts = mesh.boundary_vertices(tag=self.tag)
        v_map = space.vertex_dof_map
        pts_v = mesh.points[bnd_verts]

        scalars: dict[int, float] = {}
        blocks: dict[tuple[int, ...], list[tuple[np.ndarray, float]]] = {}

        if "u" in v_types and len(bnd_verts) > 0:
            i_u = v_types.index("u")
            for v, val in zip(bnd_verts, eval_scalar_field(self.u_val, pts_v)):
                scalars[int(v_map[v, i_u])] = float(val)

        if "ux" in v_types and "uy" in v_types and len(bnd_verts) > 0:
            i_ux, i_uy = v_types.index("ux"), v_types.index("uy")
            g_v = _eval_grad_field(self.u_val, self.grad_val, pts_v, fd_if_missing=False)
            for k, v in enumerate(bnd_verts):
                v_i = int(v)
                key = (int(v_map[v_i, i_ux]), int(v_map[v_i, i_uy]))
                eqs = blocks.setdefault(key, [])
                eqs.append((np.array([1.0, 0.0], dtype=np.float64), float(g_v[k, 0])))
                eqs.append((np.array([0.0, 1.0], dtype=np.float64), float(g_v[k, 1])))

        # Twist derivative DOF uxy exists as an independent nodal DOF on BicubicHermite (without uxx/uyy)
        if "uxy" in v_types and "uxx" not in v_types and len(bnd_verts) > 0:
            i_uxy = v_types.index("uxy")
            h_v = _eval_hess_field(self.u_val, self.grad_val, self.hess_val, pts_v, fd_from_u=False)
            for k, v in enumerate(bnd_verts):
                scalars[int(v_map[v, i_uxy])] = float(h_v[k, 1])

        if len(layout.edge_dofs) > 0:
            f_mask = mesh.facet_tags[self.tag]
            e_ids = np.where(f_mask)[0]
            if len(e_ids) > 0:
                n_mid = (
                    space.geometry_map.curved_edge_midpoint_normals(e_ids)
                    if hasattr(space.geometry_map, "curved_edge_midpoint_normals")
                    else mesh.edge_normals[e_ids]
                )
                edge_fracs = [
                    layout.edge_dof_s[d] if layout.edge_dof_s is not None else (d + 1.0) / (len(layout.edge_dofs) + 1.0)
                    for d in range(len(layout.edge_dofs))
                ]
                for d_slot, dt_name in enumerate(layout.edge_dofs):
                    e_dofs = space.edge_dof_map[e_ids, d_slot]
                    e_coords = space.dof_coords[e_dofs]
                    if dt_name == "u" or dt_name.startswith("u_"):
                        u_edge = eval_scalar_field(self.u_val, e_coords)
                        for dof_id, val in zip(e_dofs, u_edge):
                            scalars[int(dof_id)] = float(val)
                    elif dt_name == "dn" or dt_name.startswith("dn_"):
                        g_e = _eval_grad_field(self.u_val, self.grad_val, e_coords, fd_if_missing=False)
                        if hasattr(space.geometry_map, "curved_edge_unit_normals_at"):
                            n_edge = space.geometry_map.curved_edge_unit_normals_at(
                                e_ids, np.array([edge_fracs[d_slot]], dtype=np.float64)
                            )[:, 0, :]
                        else:
                            n_edge = n_mid if dt_name == "dn" else mesh.edge_normals[e_ids]
                        dn_vals = np.sum(g_e * n_edge, axis=1)
                        for dof_id, val in zip(e_dofs, dn_vals):
                            scalars[int(dof_id)] = float(val)

        if self.constrain_hessian and all(k in v_types for k in ("uxx", "uxy", "uyy")) and len(bnd_verts) > 0:
            vert_tangents = _vertex_tag_tangents(mesh, self.tag, self.corner_angle_deg)
            curved_vgeom = (
                space.geometry_map.boundary_vertex_geometry(self.tag)
                if hasattr(space.geometry_map, "boundary_vertex_geometry")
                else {}
            )
            curved_vgeom_c2: dict[int, tuple[FloatArray, FloatArray, float, float, float]] = (
                space.geometry_map.boundary_vertex_c2_geometry(self.tag)
                if hasattr(space.geometry_map, "boundary_vertex_c2_geometry")
                else {v_k: (vals[0], vals[1], float(vals[2]), 0.0, 0.0) for v_k, vals in curved_vgeom.items()}
            )
            has_d3 = all(nm in v_types for nm in ("uxxx", "uxxy", "uxyy", "uyyy"))
            has_d4 = all(nm in v_types for nm in ("uxxxx", "uxxxy", "uxxyy", "uxyyy", "uyyyy"))
            i_xx, i_xy, i_yy = v_types.index("uxx"), v_types.index("uxy"), v_types.index("uyy")
            g_all_c = _eval_grad_field(self.u_val, self.grad_val, pts_v, fd_if_missing=False)
            h_all = _eval_hess_field(self.u_val, self.grad_val, self.hess_val, pts_v, fd_from_u=False)

            straight_verts: list[tuple[int, int]] = []
            for k, v in enumerate(bnd_verts):
                v_i = int(v)
                if v_i in curved_vgeom_c2 and (has_d3 or has_d4 or self.grad_val is not None or callable(self.u_val)):
                    max_ord = 4 if (has_d3 and has_d4) else (3 if has_d3 else 2)
                    act_idx, eqs_c = _curved_arc_c4_equations(
                        v_types,
                        curved_vgeom_c2[v_i],
                        pts_v[k],
                        self.u_val,
                        self.grad_val,
                        self.hess_val,
                        g_all_c[k],
                        h_all[k],
                        max_order=max_ord,
                        include_normal_slope=True,
                    )
                    key_c = tuple(int(v_map[v_i, i_d]) for i_d in act_idx)
                    blocks.setdefault(key_c, []).extend(eqs_c)
                else:
                    straight_verts.append((k, v_i))

            for k, v_i in straight_verts:
                key3 = (int(v_map[v_i, i_xx]), int(v_map[v_i, i_xy]), int(v_map[v_i, i_yy]))
                eqs = blocks.setdefault(key3, [])
                hk = h_all[k]
                tangents = [curved_vgeom[v_i][0]] if v_i in curved_vgeom else vert_tangents[v_i]
                for t in tangents:
                    tx, ty = float(t[0]), float(t[1])
                    nx, ny = ty, -tx
                    r_tt = np.array([tx * tx, 2.0 * tx * ty, ty * ty], dtype=np.float64)
                    r_nt = np.array([nx * tx, nx * ty + ny * tx, ny * ty], dtype=np.float64)
                    eqs.append((r_tt, float(r_tt @ hk)))
                    eqs.append((r_nt, float(r_nt @ hk)))

            if has_d3:
                idx4 = tuple(v_types.index(nm) for nm in ("uxxx", "uxxy", "uxyy", "uyyy"))
                for k, v_i in straight_verts:
                    key4 = tuple(int(v_map[v_i, i]) for i in idx4)
                    eqs4 = blocks.setdefault(key4, [])
                    pt_v = pts_v[k]
                    tangents = [curved_vgeom[v_i][0]] if v_i in curved_vgeom else vert_tangents[v_i]
                    for t in tangents:
                        tx, ty = float(t[0]), float(t[1])
                        nx, ny = ty, -tx
                        r_ttt = np.array([tx**3, 3.0 * tx**2 * ty, 3.0 * tx * ty**2, ty**3], dtype=np.float64)
                        r_ttn = np.array(
                            [
                                tx * tx * nx,
                                tx * tx * ny + 2.0 * tx * ty * nx,
                                ty * ty * nx + 2.0 * tx * ty * ny,
                                ty * ty * ny,
                            ],
                            dtype=np.float64,
                        )
                        eqs4.append((r_ttt, _fd_tangential_scalar(self.u_val, pt_v, t, order=3)))
                        eqs4.append(
                            (
                                r_ttn,
                                _fd_tangential_normal(
                                    self.u_val, self.grad_val, pt_v, t, np.array([nx, ny]), order_t=2
                                ),
                            )
                        )

            if has_d4:
                idx5 = tuple(v_types.index(nm) for nm in ("uxxxx", "uxxxy", "uxxyy", "uxyyy", "uyyyy"))
                for k, v_i in straight_verts:
                    key5 = tuple(int(v_map[v_i, i]) for i in idx5)
                    eqs5 = blocks.setdefault(key5, [])
                    pt_v = pts_v[k]
                    tangents = [curved_vgeom[v_i][0]] if v_i in curved_vgeom else vert_tangents[v_i]
                    for t in tangents:
                        tx, ty = float(t[0]), float(t[1])
                        nx, ny = ty, -tx
                        r_tttt = np.array(
                            [tx**4, 4.0 * tx**3 * ty, 6.0 * tx**2 * ty**2, 4.0 * tx * ty**3, ty**4], dtype=np.float64
                        )
                        r_tttn = np.array(
                            [
                                tx**3 * nx,
                                tx**3 * ny + 3.0 * tx**2 * ty * nx,
                                3.0 * tx * ty**2 * nx + 3.0 * tx**2 * ty * ny,
                                ty**3 * nx + 3.0 * tx * ty**2 * ny,
                                ty**3 * ny,
                            ],
                            dtype=np.float64,
                        )
                        eqs5.append((r_tttt, _fd_tangential_scalar(self.u_val, pt_v, t, order=4)))
                        eqs5.append(
                            (
                                r_tttn,
                                _fd_tangential_normal(
                                    self.u_val, self.grad_val, pt_v, t, np.array([nx, ny]), order_t=3
                                ),
                            )
                        )

            # Tensor-product mixed derivatives (uxxy, uxyy) on BiquinticHermite / FBQ6 rectangles
            # Note: uxxyy at a 90-deg corner is NOT constrained by 4th-order clamped BCs (u = dn u = 0).
            if (not has_d3) and all(nm in v_types for nm in ("uxxy", "uxyy")):
                i_xxy = v_types.index("uxxy")
                i_xyy = v_types.index("uxyy")
                t_x = np.array([1.0, 0.0], dtype=np.float64)
                t_y = np.array([0.0, 1.0], dtype=np.float64)
                for k, v_i in straight_verts:
                    pt_v = pts_v[k]
                    tangents = vert_tangents[v_i]
                    has_horiz = any(abs(float(t[1])) < 1e-8 for t in tangents)
                    has_vert = any(abs(float(t[0])) < 1e-8 for t in tangents)
                    if has_horiz:
                        scalars[int(v_map[v_i, i_xxy])] = _fd_tangential_normal(
                            self.u_val, self.grad_val, pt_v, t_x, t_y, order_t=2
                        )
                    if has_vert:
                        scalars[int(v_map[v_i, i_xyy])] = _fd_tangential_normal(
                            self.u_val, self.grad_val, pt_v, t_y, t_x, order_t=2
                        )

        return scalars, blocks

    def build_constraint_transform(self) -> tuple[csc_matrix | None, np.ndarray, np.ndarray]:
        """Build optional orthogonal rotation Q and constrained DOF indices/values."""
        if self._composite_impl is not None:
            return self._composite_impl.build_constraint_transform()
        scalars, blocks = self.collect_block_constraints()
        Q, bc_dofs, bc_vals = _compile_block_constraints(self.space.n_dofs, scalars, blocks)
        self._Q = Q
        return Q, bc_dofs, bc_vals

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        if self._composite_impl is not None:
            return self._composite_impl.apply_matrix(A)
        return A

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        if self._composite_impl is not None:
            return self._composite_impl.apply(A, b)
        Q, bc_dofs, bc_vals = self.build_constraint_transform()
        return _apply_bc_transform(A, b, Q, bc_dofs, bc_vals)

    def recover(self, u_sol: np.ndarray) -> np.ndarray:
        if self._composite_impl is not None:
            return self._composite_impl.recover(u_sol)
        if self._Q is None:
            return u_sol
        return self._Q.T @ u_sol


class NeumannBC(BoundaryCondition):
    """Natural Neumann boundary flux BC: du/dn = value on `tag` (including delta / n-th derivative data)."""

    def __init__(
        self,
        space: FunctionSpace,
        value: ScalarOrFn | PointSourceLinearForm | None = 0.0,
        tag: str = "neumann",
        quad_order: int | None = None,
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        validate_exterior_facet_tag(space.mesh, tag, context="NeumannBC")
        self.space = space
        self.value = value
        self.tag = tag
        self.quad_order = quad_order
        g_use = _bc_smooth_arg(value, points)
        self._form = NeumannLinearForm(
            g_use,
            tag=tag,
            points=points,
            weights=weights,
            tol=tol,
            deriv_order=deriv_order,
            multi_index=multi_index,
            direction=direction,
            normalize_direction=normalize_direction,
        )

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        n = self.space.n_dofs
        b_n = self.build_boundary_rhs()
        return csc_matrix((n, n), dtype=np.float64), b_n

    def build_boundary_rhs(self) -> np.ndarray:
        b_n = np.zeros(self.space.n_dofs, dtype=np.float64)
        self._form.assemble(self.space, b_n, quad_order=self.quad_order)
        return b_n

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        _, b_n = self.build_boundary_terms()
        return A, b + b_n

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        return A

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class BendingMomentBC(BoundaryCondition):
    """Natural Kirchhoff-Love plate bending moment BC: M_nn = value on `tag` (adds int value * (du/dn) ds to RHS)."""

    def __init__(
        self, space: FunctionSpace, value: ScalarOrFn = 0.0, tag: str = "boundary", quad_order: int | None = None
    ) -> None:
        _validate_plate_bc_space(space, "BendingMomentBC")
        validate_exterior_facet_tag(space.mesh, tag, context="BendingMomentBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="BendingMomentBC")
        self.space = space
        self.value = value
        self.tag = tag
        self.quad_order = quad_order

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        n = self.space.n_dofs
        return csc_matrix((n, n), dtype=np.float64), self.build_boundary_rhs()

    def build_boundary_rhs(self) -> np.ndarray:
        from fem.forms.linear import BendingMomentLinearForm

        b_m = np.zeros(self.space.n_dofs, dtype=np.float64)
        BendingMomentLinearForm(self.value, tag=self.tag).assemble(self.space, b_m, quad_order=self.quad_order)
        return b_m

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        _, b_m = self.build_boundary_terms()
        return A, b + b_m

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        return A

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class RobinBC(BoundaryCondition):
    """Weak symmetric Robin / convective boundary condition: du/dn + alpha(x) * u = value(x)."""

    def __init__(
        self,
        space: FunctionSpace,
        alpha: ScalarOrFn = 1.0,
        value: ScalarOrFn = 0.0,
        tag: str = "boundary",
        quad_order: int | None = None,
    ) -> None:
        validate_exterior_facet_tag(space.mesh, tag, context="RobinBC")
        self.space = space
        self.alpha = alpha
        self.value = value
        self.tag = tag
        self.quad_order = quad_order
        self._rhs_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        """Assemble boundary mass matrix A_r and Robin RHS b_r."""
        space = self.space
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        b_r = np.zeros(space.n_dofs, dtype=np.float64)

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=self.quad_order):
            a_vals = eval_scalar_field(self.alpha, batch.geom.phys_pts)
            g_vals = eval_scalar_field(self.value, batch.geom.phys_pts)
            vb = batch.basis.values
            wm = batch.weights_dS

            K_r = np.einsum("eq,eqi,eqj,eq->eij", a_vals, vb, vb, wm, optimize=True)
            b_edge = np.einsum("eq,eqi,eq->ei", g_vals, vb, wm, optimize=True)

            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]
            rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
            vals_list.append(K_r.ravel())
            np.add.at(b_r, d_sub.ravel(), b_edge.ravel())

        return _assemble_facet_coo(space, rows_list, cols_list, vals_list), b_r

    def build_boundary_rhs(self) -> np.ndarray:
        """Assemble only the Robin boundary RHS vector (skips matrix assembly)."""
        space = self.space
        b_r = np.zeros(space.n_dofs, dtype=np.float64)
        if not callable(self.value) and float(self.value) == 0.0:
            return b_r
        if not self._rhs_cache:
            self._rhs_cache.extend(
                (batch.geom.phys_pts, batch.basis.values * batch.weights_dS[..., None], batch.cell_dofs)
                for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=self.quad_order)
            )
        for phys_pts, vw, cell_dofs in self._rhs_cache:
            g_vals = eval_scalar_field(self.value, phys_pts)
            b_edge = np.einsum("eq,eqi->ei", g_vals, vw)
            np.add.at(b_r, cell_dofs.ravel(), b_edge.ravel())
        return b_r

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        A_r, b_r = self.build_boundary_terms()
        return (A + A_r).tocsc(), b + b_r

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        A_r, _ = self.build_boundary_terms()
        return (A + A_r).tocsc()

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class AbsorbingBC(BoundaryCondition):
    """First-order Sommerfeld / Engquist-Majda absorbing (radiation) BC for hyperbolic waves:

        (kappa grad u) . n + coeff(x) * du/dt = value(x, t)   on `tag`

    Adds the symmetric positive semi-definite boundary damping matrix
    ``C_abc[i, j] = int_{tag} coeff(x) phi_i phi_j ds`` to the velocity term ``C du/dt``
    and ``b_abc[i] = int_{tag} value(x, t) phi_i ds`` to the RHS vector.

    When ``coeff=None`` (default) and used with :class:`~fem.WaveEquation`, ``coeff`` is
    automatically set to the exact outgoing-wave impedance ``c(x) * sqrt(density(x))``.
    """

    def __init__(
        self,
        space: FunctionSpace,
        coeff: ScalarOrFn | None = None,
        value: ScalarOrFn = 0.0,
        tag: str = "boundary",
        quad_order: int | None = None,
    ) -> None:
        validate_exterior_facet_tag(space.mesh, tag, context="AbsorbingBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="AbsorbingBC")
        if coeff is not None and not callable(coeff) and float(coeff) < 0.0:
            raise ValueError(f"AbsorbingBC coeff must be >= 0, got {coeff}.")
        self.space = space
        self.coeff = 1.0 if coeff is None else coeff
        self._coeff_explicit = coeff is not None
        self.value = value
        self.tag = tag
        self.quad_order = quad_order
        self._rhs_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def build_damping_terms(self) -> tuple[csc_matrix, np.ndarray]:
        """Assemble boundary damping matrix C_abc and incoming-wave RHS b_abc."""
        space = self.space
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        b_a = np.zeros(space.n_dofs, dtype=np.float64)

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=self.quad_order):
            c_vals = eval_scalar_field(self.coeff, batch.geom.phys_pts)
            g_vals = eval_scalar_field(self.value, batch.geom.phys_pts)
            vb = batch.basis.values
            wm = batch.weights_dS

            K_a = np.einsum("eq,eqi,eqj,eq->eij", c_vals, vb, vb, wm, optimize=True)
            b_edge = np.einsum("eq,eqi,eq->ei", g_vals, vb, wm, optimize=True)

            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]
            rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
            vals_list.append(K_a.ravel())
            np.add.at(b_a, d_sub.ravel(), b_edge.ravel())

        return _assemble_facet_coo(space, rows_list, cols_list, vals_list), b_a

    def build_damping_rhs(self) -> np.ndarray:
        """Assemble only the incoming-wave boundary RHS vector (skips matrix assembly)."""
        space = self.space
        b_a = np.zeros(space.n_dofs, dtype=np.float64)
        if not callable(self.value) and float(self.value) == 0.0:
            return b_a
        if not self._rhs_cache:
            self._rhs_cache.extend(
                (batch.geom.phys_pts, batch.basis.values * batch.weights_dS[..., None], batch.cell_dofs)
                for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=self.quad_order)
            )
        for phys_pts, vw, cell_dofs in self._rhs_cache:
            g_vals = eval_scalar_field(self.value, phys_pts)
            b_edge = np.einsum("eq,eqi->ei", g_vals, vw)
            np.add.at(b_a, cell_dofs.ravel(), b_edge.ravel())
        return b_a

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        raise ValueError(
            "AbsorbingBC is a velocity-dependent radiation boundary condition for second-order "
            "hyperbolic solvers (WaveEquation / HyperbolicProblem) and cannot be applied to a stationary system."
        )

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        raise ValueError(
            "AbsorbingBC is a velocity-dependent radiation boundary condition for second-order "
            "hyperbolic solvers (WaveEquation / HyperbolicProblem) and cannot be applied to a stationary matrix."
        )

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class NitscheDirichletBC(BoundaryCondition):
    """Weak symmetric/unsymmetric Nitsche Dirichlet BC u = g (including delta / n-th derivative data)."""

    def __init__(
        self,
        space: FunctionSpace,
        value: ScalarOrFn | PointSourceLinearForm | None = 0.0,
        tag: str = "boundary",
        penalty: float = 20.0,
        quad_order: int | None = None,
        symmetric: bool = True,
        kappa: CoeffOrTensor | None = None,
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        validate_exterior_facet_tag(space.mesh, tag, context="NitscheDirichletBC")
        self.space = space
        self.value = value
        self.tag = tag
        self.penalty = float(penalty)
        self.quad_order = quad_order
        self.symmetric = bool(symmetric)
        self._kappa_explicit = kappa is not None
        self.kappa: CoeffOrTensor = 1.0 if kappa is None else kappa
        g_use = _bc_smooth_arg(value, points)
        self._rhs_form = DirichletLinearForm(
            g_use,
            tag=tag,
            variant="nitsche" if self.symmetric else "nitsche_unsymmetric",
            penalty=self.penalty,
            penalty_scale_p2=True,
            kappa=self.kappa,
            points=points,
            weights=weights,
            tol=tol,
            deriv_order=deriv_order,
            multi_index=multi_index,
            direction=direction,
            normalize_direction=normalize_direction,
        )

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        """Assemble Nitsche boundary matrix A_n and boundary RHS b_n."""
        from fem.forms.bilinear import eval_normal_flux_and_kappa

        space = self.space
        el = space.element
        if el.max_supported_deriv < 1:
            raise ValueError(f"NitscheDirichletBC requires first derivatives; element '{el.name}' has none.")

        p_eff = max(el.degree, 1)
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=1, quad_order=self.quad_order):
            vb = batch.basis.values
            assert batch.basis.grads is not None
            q_n, k_n = eval_normal_flux_and_kappa(self.kappa, batch.basis.grads, batch.normals, batch.geom.phys_pts)
            wm = batch.weights_dS
            pm_w = (self.penalty * (p_eff**2) / batch.h_facet)[:, None] * k_n * wm

            sym_sign = -1.0 if self.symmetric else 1.0
            K_n = (
                sym_sign * np.einsum("eqi,eqj,eq->eij", q_n, vb, wm, optimize=True)
                - np.einsum("eqi,eqj,eq->eij", vb, q_n, wm, optimize=True)
                + np.einsum("eqi,eqj,eq->eij", vb, vb, pm_w, optimize=True)
            )

            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]
            rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
            vals_list.append(K_n.ravel())

        b_n = self.build_boundary_rhs()
        return _assemble_facet_coo(space, rows_list, cols_list, vals_list), b_n

    def build_boundary_rhs(self) -> np.ndarray:
        """Assemble only the Nitsche boundary RHS vector (skips matrix assembly)."""
        b_n = np.zeros(self.space.n_dofs, dtype=np.float64)
        self._rhs_form.assemble(self.space, b_n, quad_order=self.quad_order)
        return b_n

    build_nitsche_terms = build_boundary_terms

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        A_n, b_n = self.build_boundary_terms()
        return (A + A_n).tocsc(), b + b_n

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        A_n, _ = self.build_boundary_terms()
        return (A + A_n).tocsc()

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class PenaltyDirichletBC(BoundaryCondition):
    """Weak SPD penalty (Courant) Dirichlet BC: (penalty / h) * int (u - g) * v ds (including delta data)."""

    def __init__(
        self,
        space: FunctionSpace,
        value: ScalarOrFn | PointSourceLinearForm | None = 0.0,
        tag: str = "boundary",
        penalty: float = 1e6,
        quad_order: int | None = None,
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        validate_exterior_facet_tag(space.mesh, tag, context="PenaltyDirichletBC")
        self.space = space
        self.value = value
        self.tag = tag
        self.penalty = float(penalty)
        self.quad_order = quad_order
        g_use = _bc_smooth_arg(value, points)
        self._rhs_form = DirichletLinearForm(
            g_use,
            tag=tag,
            variant="penalty",
            penalty=self.penalty,
            penalty_scale_p2=False,
            points=points,
            weights=weights,
            tol=tol,
            deriv_order=deriv_order,
            multi_index=multi_index,
            direction=direction,
            normalize_direction=normalize_direction,
        )

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        space = self.space
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=self.quad_order):
            vb = batch.basis.values
            wm = batch.weights_dS
            pm = self.penalty / batch.h_facet
            K_p = pm[:, None, None] * np.einsum("eqi,eqj,eq->eij", vb, vb, wm, optimize=True)

            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]
            rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
            vals_list.append(K_p.ravel())

        b_p = self.build_boundary_rhs()
        return _assemble_facet_coo(space, rows_list, cols_list, vals_list), b_p

    def build_boundary_rhs(self) -> np.ndarray:
        """Assemble only the penalty boundary RHS vector (skips matrix assembly)."""
        b_p = np.zeros(self.space.n_dofs, dtype=np.float64)
        self._rhs_form.assemble(self.space, b_p, quad_order=self.quad_order)
        return b_p

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        A_p, b_p = self.build_boundary_terms()
        return (A + A_p).tocsc(), b + b_p

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        A_p, _ = self.build_boundary_terms()
        return (A + A_p).tocsc()

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class LagrangeMultiplierDirichletBC(BoundaryCondition):
    """Saddle-point Lagrange multiplier (Babuska) Dirichlet BC on 2D boundary facets.

    Enforces int_{Gamma} mu * (u - g) ds = 0 using piecewise orthonormal Legendre
    multipliers of degree `multiplier_order` on each boundary edge, supporting both
    smooth data `value` and boundary delta / tangential arc-length derivative data.
    """

    def __init__(
        self,
        space: FunctionSpace,
        value: ScalarOrFn | PointSourceLinearForm | None = 0.0,
        tag: str = "boundary",
        multiplier_order: int | None = None,
        quad_order: int | None = None,
        *,
        points: ArrayLike | None = None,
        weights: float | int | Sequence[float] | FloatArray = 1.0,
        tol: float = 1e-9,
        deriv_order: int | None = None,
        multi_index: Sequence[int] | None = None,
        direction: Sequence[float] | str | None = None,
        normalize_direction: bool = False,
    ) -> None:
        if space.mesh.dim != 2:
            raise NotImplementedError("LagrangeMultiplierDirichletBC currently supports 2D meshes.")
        if space.element.dof_layout.discontinuous and space.element.degree == 0:
            raise ValueError(
                f"LagrangeMultiplierDirichletBC is not inf-sup stable on piecewise-constant space "
                f"'{space.element.name}' where corner cells have multiple boundary facets per DOF; "
                "use method='auto' or 'penalty' instead."
            )
        validate_exterior_facet_tag(space.mesh, tag, context="LagrangeMultiplierDirichletBC")
        self.space = space
        self.value = value
        self.tag = tag
        self.multiplier_order = (
            (0 if space.element.degree <= 1 else 1) if multiplier_order is None else int(multiplier_order)
        )
        if self.multiplier_order < 0:
            raise ValueError(f"multiplier_order must be >= 0, got {self.multiplier_order}.")
        self.quad_order = quad_order

        g_use = _bc_smooth_arg(value, points)
        (
            self._g_smooth,
            self._delta_points,
            self._delta_weights,
            self._delta_tol,
            self._delta_deriv_order,
            self._delta_multi_index,
            self._delta_direction,
            self._delta_normalize_direction,
        ) = _unpack_boundary_delta_source(
            g_use, points, weights, tol, deriv_order, multi_index, direction, normalize_direction
        )

    def build_constraint_system(self) -> tuple[csc_matrix, np.ndarray]:
        """Build boundary coupling matrix B (n_lam, n_dofs) and RHS d (n_lam,)."""
        from numpy.polynomial.legendre import legval

        from fem.reference.quadrature import gauss_legendre_1d

        space = self.space
        mesh = space.mesh
        if self.tag not in mesh.facet_tags:
            raise KeyError(f"Unknown boundary tag '{self.tag}'. Available: {list(mesh.facet_tags)}")
        bnd_edges = np.where(mesh.facet_tags[self.tag] & mesh.is_boundary_edge)[0]
        n_m = self.multiplier_order + 1
        n_lam = len(bnd_edges) * n_m
        if n_lam == 0:
            return csc_matrix((0, space.n_dofs), dtype=np.float64), np.zeros(0, dtype=np.float64)

        edge_to_slot = {int(e): i for i, e in enumerate(bnd_edges)}
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        d_rhs = np.zeros(n_lam, dtype=np.float64)

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=0, quad_order=self.quad_order):
            n_q = batch.weights_dS.shape[1]
            s = gauss_legendre_1d(2 * n_q - 1).points[:, 0]
            xi = 2.0 * s - 1.0
            mu = np.stack([np.sqrt(2 * k + 1) * legval(xi, [0] * k + [1]) for k in range(n_m)], axis=0)

            vb = batch.basis.values
            wm = batch.weights_dS
            B_loc = -np.einsum("mq,eqj,eq->emj", mu, vb, wm, optimize=True)

            slots = np.array([edge_to_slot[int(f)] for f in batch.facet_ids], dtype=np.int64)
            lam_ids = slots[:, None] * n_m + np.arange(n_m, dtype=np.int64)[None, :]
            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]

            rows_list.append(np.repeat(lam_ids, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_m)).ravel())
            vals_list.append(B_loc.ravel())

            if self._g_smooth is not None:
                g_vals = eval_scalar_field(self._g_smooth, batch.geom.phys_pts)
                d_loc = -np.einsum("mq,eq,eq->em", mu, g_vals, wm, optimize=True)
                np.add.at(d_rhs, lam_ids.ravel(), d_loc.ravel())

        if self._delta_points is not None and self._delta_weights is not None:
            facet_dof_map = {
                int(edge_id): slot * n_m + np.arange(n_m, dtype=np.int64) for edge_id, slot in edge_to_slot.items()
            }
            assemble_boundary_delta(
                space,
                d_rhs,
                tag=self.tag,
                points=self._delta_points,
                weights=self._delta_weights,
                tol=self._delta_tol,
                deriv_order=self._delta_deriv_order,
                multi_index=self._delta_multi_index,
                direction=self._delta_direction,
                normalize_direction=self._delta_normalize_direction,
                mode="multiplier",
                facet_dof_map=facet_dof_map,
                multiplier_order=self.multiplier_order,
            )

        B = csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(n_lam, space.n_dofs),
            dtype=np.float64,
        )
        return B, d_rhs

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        B, d_rhs = self.build_constraint_system()
        n_lam = B.shape[0]
        if n_lam == 0:
            return A, b
        Z = csc_matrix((n_lam, n_lam), dtype=np.float64)
        A_aug = bmat([[A, B.T], [B, Z]], format="csc")
        b_aug = np.concatenate([np.asarray(b, dtype=np.float64), d_rhs])
        return A_aug, b_aug

    def recover(self, u_aug: np.ndarray) -> np.ndarray:
        """Extract the primal FEM solution from the augmented saddle-point vector."""
        return np.asarray(u_aug, dtype=np.float64)[: self.space.n_dofs]


class NitscheNormalSlopeBC(BoundaryCondition):
    """Weak symmetric Nitsche normal-slope BC du/dn = g1 for 4th-order Kirchhoff/Biharmonic plates.

    Designed to pair with `SimplySupportedBC` (via `CompositeBC`) so v|_Gamma = 0 eliminates the
    shear/corner trace terms cleanly, enforcing clamped du/dn = value weakly without derivative locking.
    """

    def __init__(
        self,
        space: FunctionSpace,
        value: ScalarOrFn = 0.0,
        tag: str = "boundary",
        nu: float = 0.0,
        penalty: float = 20.0,
        quad_order: int | None = None,
        grad_val: GradFn | None = None,
    ) -> None:
        if space.mesh.dim != 2:
            raise NotImplementedError("NitscheNormalSlopeBC supports 2D meshes only.")
        _validate_plate_bc_space(space, "NitscheNormalSlopeBC")
        validate_exterior_facet_tag(space.mesh, tag, context="NitscheNormalSlopeBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="NitscheNormalSlopeBC")
        if float(penalty) <= 0.0:
            raise ValueError(f"NitscheNormalSlopeBC penalty must be > 0, got {penalty}.")
        self.space = space
        self.value = value
        self.tag = tag
        self.nu = float(nu)
        self.penalty = float(penalty)
        self.quad_order = quad_order
        self.grad_val = grad_val

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        """Assemble symmetric 4th-order slope Nitsche matrix A_s and RHS b_s."""
        space = self.space
        el = space.element
        p_eff = 3 if el.is_macro else max(el.degree, 2)
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        b_s = np.zeros(space.n_dofs, dtype=np.float64)

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=2, quad_order=self.quad_order):
            assert batch.basis.grads is not None and batch.basis.hess is not None
            dnb = np.einsum("eqia,eqa->eqi", batch.basis.grads, batch.normals)
            u_nn = np.einsum("eqiab,eqa,eqb->eqi", batch.basis.hess, batch.normals, batch.normals, optimize=True)
            lap = batch.basis.hess[..., 0, 0] + batch.basis.hess[..., 1, 1]
            M_nn = (1.0 - self.nu) * u_nn + self.nu * lap

            h_eff = (batch.h_facet / 3.0) if el.is_macro else batch.h_facet
            pm = self.penalty * (p_eff**2) / h_eff
            wm = batch.weights_dS

            K_s = (
                -np.einsum("eqi,eqj,eq->eij", M_nn, dnb, wm, optimize=True)
                - np.einsum("eqi,eqj,eq->eij", dnb, M_nn, wm, optimize=True)
                + pm[:, None, None] * np.einsum("eqi,eqj,eq->eij", dnb, dnb, wm, optimize=True)
            )
            if self.grad_val is not None:
                pts_flat = batch.geom.phys_pts.reshape(-1, 2)
                g_flat = _eval_grad_field(0.0, self.grad_val, pts_flat, fd_if_missing=False).reshape(
                    batch.geom.phys_pts.shape
                )
                g1 = np.sum(g_flat * batch.normals, axis=-1)
            else:
                g1 = eval_scalar_field(self.value, batch.geom.phys_pts)
            b_edge = -np.einsum("eq,eqi,eq->ei", g1, M_nn, wm, optimize=True) + pm[:, None] * np.einsum(
                "eq,eqi,eq->ei", g1, dnb, wm, optimize=True
            )

            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]
            rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
            vals_list.append(K_s.ravel())
            np.add.at(b_s, d_sub.ravel(), b_edge.ravel())

        return _assemble_facet_coo(space, rows_list, cols_list, vals_list), b_s

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        A_s, b_s = self.build_boundary_terms()
        return (A + A_s).tocsc(), b + b_s

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        A_s, _ = self.build_boundary_terms()
        return (A + A_s).tocsc()

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class PlateRobinBC(BoundaryCondition):
    """Elastic plate boundary springs: V_n + k_w u = shear and M_nn + k_theta du/dn = moment."""

    def __init__(
        self,
        space: FunctionSpace,
        k_w: ScalarOrFn = 0.0,
        k_theta: ScalarOrFn = 0.0,
        shear: ScalarOrFn = 0.0,
        moment: ScalarOrFn = 0.0,
        tag: str = "boundary",
        quad_order: int | None = None,
    ) -> None:
        _validate_plate_bc_space(space, "PlateRobinBC")
        validate_exterior_facet_tag(space.mesh, tag, context="PlateRobinBC")
        if quad_order is not None:
            quad_order = validate_quad_order(quad_order, min_order=1, context="PlateRobinBC")
        self.space = space
        self.k_w = k_w
        self.k_theta = k_theta
        self.shear = shear
        self.moment = moment
        self.tag = tag
        self.quad_order = quad_order

    def build_boundary_terms(self) -> tuple[csc_matrix, np.ndarray]:
        """Assemble elastic spring boundary matrix and natural moment/shear RHS."""
        space = self.space
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        b_p = np.zeros(space.n_dofs, dtype=np.float64)

        for batch in iter_boundary_facets(space, tag=self.tag, max_deriv=1, quad_order=self.quad_order):
            vb = batch.basis.values
            assert batch.basis.grads is not None
            dnb = np.einsum("eqia,eqa->eqi", batch.basis.grads, batch.normals)
            wm = batch.weights_dS
            kw_vals = eval_scalar_field(self.k_w, batch.geom.phys_pts)
            kt_vals = eval_scalar_field(self.k_theta, batch.geom.phys_pts)
            q_vals = eval_scalar_field(self.shear, batch.geom.phys_pts)
            m_vals = eval_scalar_field(self.moment, batch.geom.phys_pts)

            K_b = np.einsum("eq,eqi,eqj,eq->eij", kw_vals, vb, vb, wm, optimize=True) + np.einsum(
                "eq,eqi,eqj,eq->eij", kt_vals, dnb, dnb, wm, optimize=True
            )
            b_edge = np.einsum("eq,eqi,eq->ei", q_vals, vb, wm, optimize=True) + np.einsum(
                "eq,eqi,eq->ei", m_vals, dnb, wm, optimize=True
            )

            d_sub = batch.cell_dofs
            n_loc = d_sub.shape[1]
            rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
            cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
            vals_list.append(K_b.ravel())
            np.add.at(b_p, d_sub.ravel(), b_edge.ravel())

        return _assemble_facet_coo(space, rows_list, cols_list, vals_list), b_p

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        A_p, b_p = self.build_boundary_terms()
        return (A + A_p).tocsc(), b + b_p

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        A_p, _ = self.build_boundary_terms()
        return (A + A_p).tocsc()

    def recover(self, u: np.ndarray) -> np.ndarray:
        return u


class PeriodicBC(BoundaryCondition):
    """Periodic DOF identification across matching translated boundary tag pairs via sparse P^T A P."""

    def __init__(
        self,
        space: FunctionSpace,
        pairs: tuple[str, str] | Sequence[tuple[str, str]],
        shifts: Sequence[FloatArray | None] | None = None,
        tol: float = 1e-7,
    ) -> None:
        if space.element.dof_layout.discontinuous:
            raise ValueError(
                "PeriodicBC cannot be applied to discontinuous spaces; periodic jumps require DG interface terms."
            )
        norm_pairs: list[tuple[str, str]]
        if isinstance(pairs, tuple) and len(pairs) == 2 and isinstance(pairs[0], str) and isinstance(pairs[1], str):
            norm_pairs = [(pairs[0], pairs[1])]
        else:
            norm_pairs = [(str(p[0]), str(p[1])) for p in pairs]
        if len(norm_pairs) == 0:
            raise ValueError("PeriodicBC requires at least one (master_tag, slave_tag) pair.")
        if shifts is not None and len(shifts) != len(norm_pairs):
            raise ValueError("`shifts` length must match `pairs` length.")

        self.space = space
        self.pairs = norm_pairs
        self.shifts: list[FloatArray | None] = (
            [None if s is None else np.asarray(s, dtype=np.float64) for s in shifts]
            if shifts is not None
            else [None] * len(norm_pairs)
        )
        self.tol = float(tol)
        self._P: csc_matrix | None = None
        self._root_col: IntArray | None = None
        self._root_sign: FloatArray | None = None

    @staticmethod
    def _dof_group_key(space: FunctionSpace, d: int) -> tuple[str, str]:
        dtype = str(space.dof_types[d])
        kind = str(space.dof_entity_kind[d])
        if kind == "edge":
            if dtype == "u" or dtype.startswith("u_"):
                return (kind, "edge_u_interior")
            if dtype == "dn" or dtype.startswith("dn_"):
                return (kind, "edge_dn_interior")
            if dtype == "d2n" or dtype.startswith("d2n_"):
                return (kind, "edge_d2n_interior")
        if kind == "face" and (dtype == "u" or dtype.startswith("u_")):
            return (kind, "face_u_interior")
        return (kind, dtype)

    def build_prolongation(self) -> tuple[csc_matrix, IntArray, FloatArray]:
        """Build prolongation `P` (n_full, n_reduced) and `(root_col, root_sign)` mappings."""
        if self._P is not None:
            assert self._root_col is not None and self._root_sign is not None
            return self._P, self._root_col, self._root_sign

        space = self.space
        mesh = space.mesh
        n = space.n_dofs
        parent = np.arange(n, dtype=np.int64)
        rel_sign = np.ones(n, dtype=np.float64)

        def find(x: int) -> tuple[int, float]:
            if parent[x] == x:
                return x, 1.0
            r, s = find(int(parent[x]))
            rel_sign[x] *= s
            parent[x] = r
            return r, float(rel_sign[x])

        def union(m_dof: int, s_dof: int, edge_sgn: float) -> None:
            rm, sm = find(m_dof)
            rs, ss = find(s_dof)
            if rm == rs:
                if abs(ss - edge_sgn * sm) > 1e-12:
                    raise ValueError("Inconsistent orientation cycle encountered in PeriodicBC.")
                return
            # u_s = edge_sgn * u_m -> (ss * u_rs) = edge_sgn * (sm * u_rm)
            parent[rs] = rm
            rel_sign[rs] = edge_sgn * sm / ss

        for (m_tag, s_tag), shift in zip(self.pairs, self.shifts):
            if shift is None:
                m_pts = mesh.points[mesh.boundary_vertices(m_tag)]
                s_pts = mesh.points[mesh.boundary_vertices(s_tag)]
                if len(m_pts) == 0 or len(s_pts) == 0:
                    raise ValueError(f"Empty periodic boundary tag pair ({m_tag}, {s_tag}).")
                shift_vec = s_pts.mean(axis=0) - m_pts.mean(axis=0)
            else:
                shift_vec = shift

            m_dofs = space.boundary_dofs(tag=m_tag)
            s_dofs = space.boundary_dofs(tag=s_tag)

            m_groups: dict[tuple[str, str], list[int]] = {}
            s_groups: dict[tuple[str, str], list[int]] = {}
            for d in m_dofs:
                m_groups.setdefault(self._dof_group_key(space, int(d)), []).append(int(d))
            for d in s_dofs:
                s_groups.setdefault(self._dof_group_key(space, int(d)), []).append(int(d))

            if set(m_groups.keys()) != set(s_groups.keys()):
                raise ValueError(f"Periodic DOF types differ between '{m_tag}' and '{s_tag}'.")

            for gkey, mg_list in m_groups.items():
                sg_list = s_groups[gkey]
                if len(mg_list) != len(sg_list):
                    raise ValueError(
                        f"Periodic DOF count mismatch for {gkey} between '{m_tag}' ({len(mg_list)}) "
                        f"and '{s_tag}' ({len(sg_list)})."
                    )
                mg_arr = np.asarray(mg_list, dtype=np.int64)
                sg_arr = np.asarray(sg_list, dtype=np.int64)
                tree = cKDTree(space.dof_coords[mg_arr] + shift_vec[None, :])
                dists, idx = tree.query(space.dof_coords[sg_arr], k=1)
                if np.max(dists) > self.tol or len(np.unique(idx)) != len(mg_arr):
                    raise ValueError(
                        f"Periodic boundary meshes '{m_tag}' <-> '{s_tag}' do not match within tol={self.tol}."
                    )
                dm_matched = mg_arr[idx]
                if gkey[1] in ("dn", "edge_dn_interior"):
                    e_m = space.dof_entity_id[dm_matched]
                    e_s = space.dof_entity_id[sg_arr]
                    dots = np.sum(mesh.edge_normals[e_m] * mesh.edge_normals[e_s], axis=1)
                    if not np.all(np.abs(dots) > 1.0 - 1e-5):
                        raise ValueError("Matched periodic edges do not have parallel normals.")
                    sgns = np.where(dots >= 0.0, 1.0, -1.0)
                elif gkey[1] in ("d2n", "edge_d2n_interior"):
                    e_m = space.dof_entity_id[dm_matched]
                    e_s = space.dof_entity_id[sg_arr]
                    dots = np.sum(mesh.edge_normals[e_m] * mesh.edge_normals[e_s], axis=1)
                    if not np.all(np.abs(dots) > 1.0 - 1e-5):
                        raise ValueError("Matched periodic edges do not have parallel normals.")
                    sgns = np.ones(len(sg_arr), dtype=np.float64)
                else:
                    sgns = np.ones(len(sg_arr), dtype=np.float64)

                for dm, ds, sg in zip(dm_matched, sg_arr, sgns):
                    union(int(dm), int(ds), float(sg))

        roots = np.empty(n, dtype=np.int64)
        signs = np.empty(n, dtype=np.float64)
        for i in range(n):
            r, s = find(i)
            roots[i] = r
            signs[i] = s

        _, root_col = np.unique(roots, return_inverse=True)
        root_col = root_col.astype(np.int64)
        n_red = int(np.max(root_col)) + 1 if n > 0 else 0
        P = csc_matrix((signs, (np.arange(n, dtype=np.int64), root_col)), shape=(n, n_red), dtype=np.float64)

        self._P = P
        self._root_col = root_col
        self._root_sign = signs
        return P, root_col, signs

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        P, _, _ = self.build_prolongation()
        return (P.T @ A @ P).tocsc(), P.T @ b

    def apply_eigen(self, A: csc_matrix, M: csc_matrix) -> tuple[csc_matrix, csc_matrix]:
        P, _, _ = self.build_prolongation()
        return (P.T @ A @ P).tocsc(), (P.T @ M @ P).tocsc()

    def recover(self, u_red: np.ndarray) -> np.ndarray:
        P, _, _ = self.build_prolongation()
        return P @ u_red


class CompositeBC(BoundaryCondition):
    """Compose natural, weak, periodic, strong essential, and saddle-point BCs in one unified operator."""

    def __init__(self, space: FunctionSpace, bcs: Sequence[BoundaryCondition]) -> None:
        self.space = space
        self.weak_bcs: list[BoundaryCondition] = []
        self.damping_bcs: list[AbsorbingBC] = []
        self.periodic_bcs: list[PeriodicBC] = []
        self.strong_bcs: list[BoundaryCondition] = []
        self.saddle_bcs: list[LagrangeMultiplierDirichletBC | DirichletBC | SimplySupportedBC] = []
        self._P: csc_matrix | None = None
        self._Q: csc_matrix | None = None
        self._n_primal: int | None = None

        def _ingest(item: BoundaryCondition) -> None:
            if isinstance(item, CompositeBC):
                if item.space is not space:
                    raise ValueError("All BCs in CompositeBC must share the same FunctionSpace.")
                self.weak_bcs.extend(item.weak_bcs)
                self.damping_bcs.extend(item.damping_bcs)
                self.periodic_bcs.extend(item.periodic_bcs)
                self.strong_bcs.extend(item.strong_bcs)
                self.saddle_bcs.extend(item.saddle_bcs)
                return
            if isinstance(item, ClampedBC) and item._composite_impl is not None:
                _ingest(item._composite_impl)
                return
            if item.space is not space:
                raise ValueError("All BCs in CompositeBC must share the same FunctionSpace.")
            if isinstance(item, AbsorbingBC):
                self.damping_bcs.append(item)
            elif isinstance(item, PeriodicBC):
                self.periodic_bcs.append(item)
            elif isinstance(item, LagrangeMultiplierDirichletBC):
                self.saddle_bcs.append(item)
            elif isinstance(item, (DirichletBC, SimplySupportedBC)):
                if item._is_saddle:
                    self.saddle_bcs.append(item)
                elif item._is_weak:
                    self.weak_bcs.append(item)
                else:
                    self.strong_bcs.append(item)
            elif hasattr(item, "build_boundary_terms"):
                self.weak_bcs.append(item)
            elif hasattr(item, "collect_block_constraints"):
                self.strong_bcs.append(item)
            else:
                raise TypeError(f"Unsupported boundary condition object of type {type(item).__name__}.")

        for bc in bcs:
            _ingest(bc)

    def build_boundary_terms(self) -> tuple[csc_matrix, FloatArray]:
        n = self.space.n_dofs
        A_w = csc_matrix((n, n), dtype=np.float64)
        b_w = np.zeros(n, dtype=np.float64)
        for wbc in self.weak_bcs:
            Ai, bi = cast("_WeakBCProtocol", wbc).build_boundary_terms()
            A_w = (A_w + Ai).tocsc()
            b_w = b_w + bi
        return A_w, b_w

    def build_boundary_rhs(self) -> FloatArray:
        b_w = np.zeros(self.space.n_dofs, dtype=np.float64)
        for wbc in self.weak_bcs:
            if hasattr(wbc, "build_boundary_rhs"):
                b_w = b_w + cast("_WeakBCProtocol", wbc).build_boundary_rhs()
            else:
                _, bi = cast("_WeakBCProtocol", wbc).build_boundary_terms()
                b_w = b_w + bi
        return b_w

    def build_damping_terms(self) -> tuple[csc_matrix, FloatArray]:
        n = self.space.n_dofs
        C_w = csc_matrix((n, n), dtype=np.float64)
        b_d = np.zeros(n, dtype=np.float64)
        for dbc in self.damping_bcs:
            Ci, bi = dbc.build_damping_terms()
            C_w = (C_w + Ci).tocsc()
            b_d = b_d + bi
        return C_w, b_d

    def build_damping_rhs(self) -> FloatArray:
        b_d = np.zeros(self.space.n_dofs, dtype=np.float64)
        for dbc in self.damping_bcs:
            b_d = b_d + dbc.build_damping_rhs()
        return b_d

    def apply_matrix(self, A: csc_matrix) -> csc_matrix:
        if self.damping_bcs:
            raise ValueError(
                "CompositeBC contains AbsorbingBC (velocity-dependent radiation BC), which requires a "
                "hyperbolic time-dependent solver (WaveEquation / HyperbolicProblem)."
            )
        if not self.weak_bcs:
            return A
        A_w, _ = self.build_boundary_terms()
        return (A + A_w).tocsc()

    def build_prolongation(self) -> tuple[csc_matrix | None, IntArray | None, FloatArray | None]:
        if not self.periodic_bcs:
            self._P = None
            return None, None, None
        # The periodic identification depends only on the (shared) PeriodicBC objects, so cache it on the first one
        # (survives `copy.copy` of this CompositeBC used by time-dependent solvers, avoiding per-step KD-tree rebuilds).
        key = tuple(id(p) for p in self.periodic_bcs)
        cache: dict[tuple[int, ...], tuple[csc_matrix, IntArray, FloatArray]] = self.periodic_bcs[
            0
        ].__dict__.setdefault("_merged_prolongation_cache", {})
        hit = cache.get(key)
        if hit is not None:
            self._P = hit[0]
            return hit
        all_pairs: list[tuple[str, str]] = []
        all_shifts: list[FloatArray | None] = []
        tol = min(pbc.tol for pbc in self.periodic_bcs)
        for pbc in self.periodic_bcs:
            all_pairs.extend(pbc.pairs)
            all_shifts.extend(pbc.shifts)
        merged = PeriodicBC(self.space, all_pairs, shifts=all_shifts, tol=tol)
        P, inv, signs = merged.build_prolongation()
        self._P = P
        cache[key] = (P, inv, signs)
        return P, inv, signs

    def build_constraint_transform(self) -> tuple[csc_matrix | None, IntArray, FloatArray]:
        P, inv, signs = self.build_prolongation()
        n_cur = P.shape[1] if P is not None else self.space.n_dofs

        merged_scalars: dict[int, float] = {}
        merged_blocks: dict[tuple[int, ...], list[tuple[FloatArray, float]]] = {}
        for sbc in self.strong_bcs:
            sc, blk = cast("_StrongBCProtocol", sbc).collect_block_constraints()
            if inv is not None and signs is not None:
                for d, val in sc.items():
                    merged_scalars[int(inv[d])] = float(val * signs[d])
                for key, eqs in blk.items():
                    m_key = tuple(int(inv[d]) for d in key)
                    s_vec = np.array([signs[d] for d in key], dtype=np.float64)
                    dst = merged_blocks.setdefault(m_key, [])
                    for row, rhs in eqs:
                        dst.append((np.asarray(row, dtype=np.float64) * s_vec, float(rhs)))
            else:
                merged_scalars.update(sc)
                for key, eqs in blk.items():
                    merged_blocks.setdefault(key, []).extend(eqs)

        Q, bc_dofs, bc_vals = _compile_block_constraints(n_cur, merged_scalars, merged_blocks)
        self._Q = Q
        return Q, bc_dofs, bc_vals

    def apply(self, A: csc_matrix, b: np.ndarray) -> tuple[csc_matrix, np.ndarray]:
        if self.damping_bcs:
            raise ValueError(
                "CompositeBC contains AbsorbingBC (velocity-dependent radiation BC), which requires a "
                "hyperbolic time-dependent solver (WaveEquation / HyperbolicProblem)."
            )
        A_cur, b_cur = A, b
        if self.weak_bcs:
            A_w, b_w = self.build_boundary_terms()
            A_cur = (A_cur + A_w).tocsc()
            b_cur = b_cur + b_w

        P, _, _ = self.build_prolongation()
        if P is not None:
            A_cur = (P.T @ A_cur @ P).tocsc()
            b_cur = P.T @ b_cur

        Q, bc_dofs, bc_vals = self.build_constraint_transform()
        A_cur, b_cur = _apply_bc_transform(A_cur, b_cur, Q, bc_dofs, bc_vals)
        self._n_primal = A_cur.shape[0]

        if self.saddle_bcs:
            B_list, d_list = [], []
            for sbc in self.saddle_bcs:
                Bi, di = sbc.build_constraint_system()
                if Bi.shape[0] > 0:
                    B_list.append(Bi)
                    d_list.append(di)
            if B_list:
                from scipy.sparse import vstack

                B = vstack(B_list, format="csc")
                d_rhs = np.concatenate(d_list)
                if P is not None:
                    B = (B @ P).tocsc()
                if Q is not None:
                    B = (B @ Q.T).tocsc()
                if len(bc_dofs) > 0:
                    u_bc = np.zeros(A_cur.shape[0], dtype=np.float64)
                    u_bc[bc_dofs] = bc_vals
                    d_rhs = d_rhs - B @ u_bc
                    keep = np.ones(A_cur.shape[0], dtype=np.float64)
                    keep[bc_dofs] = 0.0
                    B = (B @ diags(keep, format="csc")).tocsc()
                Z = csc_matrix((B.shape[0], B.shape[0]), dtype=np.float64)
                A_cur = bmat([[A_cur, B.T], [B, Z]], format="csc")
                b_cur = np.concatenate([b_cur, d_rhs])

        return A_cur, b_cur

    def recover(self, u_sol: np.ndarray) -> np.ndarray:
        u_cur = np.asarray(u_sol, dtype=np.float64)
        if self._n_primal is not None and len(u_cur) > self._n_primal:
            u_cur = u_cur[: self._n_primal]
        if self._Q is not None:
            u_cur = self._Q.T @ u_cur
        if self._P is not None:
            u_cur = self._P @ u_cur
        return u_cur
