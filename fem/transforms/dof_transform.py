"""Vectorized Kirby, Hermite, and Piola DOF transformations."""

from __future__ import annotations

import numpy as np


def _affine_J(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return constant Jacobian J (N_c, 2, 2) for 2D affine triangles: col0=v1-v0, col1=v2-v0."""
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 3, 2)
    return np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]], axis=-1)


def hessian_theta_fwd(J: np.ndarray) -> np.ndarray:
    """Map physical Hessian [u_xx, u_xy, u_yy] to reference [u_xixi, u_xieta, u_etaeta].

    Parameters
    ----------
    J : (..., 2, 2) ndarray
        Jacobian dx / dxi.
    """
    J00 = J[..., 0, 0]
    J01 = J[..., 0, 1]
    J10 = J[..., 1, 0]
    J11 = J[..., 1, 1]
    out = np.empty((*J.shape[:-2], 3, 3), dtype=np.float64)
    out[..., 0, 0] = J00 * J00
    out[..., 0, 1] = 2.0 * J00 * J10
    out[..., 0, 2] = J10 * J10
    out[..., 1, 0] = J00 * J01
    out[..., 1, 1] = J00 * J11 + J01 * J10
    out[..., 1, 2] = J10 * J11
    out[..., 2, 0] = J01 * J01
    out[..., 2, 1] = 2.0 * J01 * J11
    out[..., 2, 2] = J11 * J11
    return out


def _edge_geometry_for_cells(mesh, cell_indices: np.ndarray):
    """Gather global edge normals, local unit tangents, and edge lengths per cell."""
    c2e = mesh.cell_to_edges[cell_indices]  # (N_c, 3)
    signs = mesh.cell_edge_signs[cell_indices]  # (N_c, 3)
    lengths = mesh.edge_lengths[c2e]  # (N_c, 3)
    # Global canonical normal shared by adjacent cells (aligned with global edge orientation)
    n_global = mesh.edge_normals[c2e]  # (N_c, 3, 2)
    # Global canonical tangent vs local edge tangent (v_a -> v_b)
    t_global = mesh.edge_tangents[c2e]  # (N_c, 3, 2)
    t_local = t_global * signs[..., None]  # (N_c, 3, 2)
    return lengths, n_global, t_local, signs


def _edge_B_matrices(
    J: np.ndarray, n_global: np.ndarray, t_local: np.ndarray, ref_normals: np.ndarray, ref_tangents: np.ndarray
) -> np.ndarray:
    """Compute B_e = G_hat_e @ J^T @ G_phys_e^T of shape (N_c, 3, 2, 2).

    Maps [d/dn_global, d/dt_local]^T on physical edge e -> [d/dn_hat, d/dt_hat]^T on ref edge e.
    """
    # G_hat[e] has rows [n_hat[e], t_hat[e]] -> shape (3, 2, 2)
    G_hat = np.stack([ref_normals, ref_tangents], axis=1)
    # G_phys[c, e] has rows [n_global[c, e], t_local[c, e]] -> shape (N_c, 3, 2, 2)
    G_phys = np.stack([n_global, t_local], axis=2)
    # J^T[c, a, b] = J[c, b, a]; (G_hat @ J^T @ G_phys^T)[c, e, i, k]
    JT = np.swapaxes(J, -1, -2)  # (N_c, 2, 2)
    return np.einsum("eij,cjk,celk->ceil", G_hat, JT, G_phys)


def hermite_triangle_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 9, 9) transformation M_K = diag(1, J, 1, J, 1, J) for reduced cubic Hermite."""
    J = _affine_J(mesh, cell_indices)
    n_c = J.shape[0]
    M = np.zeros((n_c, 9, 9), dtype=np.float64)
    for v in range(3):
        s = 3 * v
        M[:, s, s] = 1.0
        M[:, s + 1 : s + 3, s + 1 : s + 3] = J
    return M


def bicubic_hermite_quad_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 16, 16) transformation M_K for bicubic Hermite rectangles."""
    X = mesh.points[mesh.cells[cell_indices]]  # (N_c, 4, 2)
    hx = X[:, 1, 0] - X[:, 0, 0]
    hy = X[:, 3, 1] - X[:, 0, 1]
    n_c = X.shape[0]
    M = np.zeros((n_c, 16, 16), dtype=np.float64)
    scales = np.stack([np.ones(n_c), hx, hy, hx * hy], axis=1)  # (N_c, 4)
    for v in range(4):
        for d in range(4):
            idx = 4 * v + d
            M[:, idx, idx] = scales[:, d]
    return M


def kirby_morley_M(mesh, cell_indices: np.ndarray, geometry_map=None) -> np.ndarray:
    """Return (N_c, 6, 6) Kirby transformation for Morley element (supports curved edges)."""
    ref_cell = mesh.ref_cell
    lengths, n_global, t_local, _ = _edge_geometry_for_cells(mesh, cell_indices)
    if geometry_map is None or geometry_map.is_affine:
        J = _affine_J(mesh, cell_indices)
        n_c = J.shape[0]
        B = _edge_B_matrices(J, n_global, t_local, ref_cell.edge_normals, ref_cell.edge_tangents)
    else:
        # Evaluate exact isoparametric Jacobian and curved unit tangent/normal at each edge midpoint
        verts = ref_cell.vertices
        ref_mids = np.array([0.5 * (verts[a] + verts[b]) for a, b in ref_cell.local_edges], dtype=np.float64)
        dxi = np.array([verts[b] - verts[a] for a, b in ref_cell.local_edges], dtype=np.float64)
        geom_mid = geometry_map.evaluate(mesh, ref_mids, cell_indices)
        J_mid = geom_mid.J  # (N_c, 3, 2, 2)
        n_c = J_mid.shape[0]
        dx_ds = np.einsum("ceab,eb->cea", J_mid, dxi)  # (N_c, 3, 2)
        lengths = np.linalg.norm(dx_ds, axis=-1)  # midpoint metric speed ||dx/ds||
        t_local = dx_ds / lengths[..., None]
        n_cand = np.stack([t_local[..., 1], -t_local[..., 0]], axis=-1)
        dot = np.sum(n_cand * n_global, axis=-1, keepdims=True)
        n_global = np.where(dot >= 0.0, n_cand, -n_cand)
        G_hat = np.stack([ref_cell.edge_normals, ref_cell.edge_tangents], axis=1)
        G_phys = np.stack([n_global, t_local], axis=2)
        JT_mid = np.swapaxes(J_mid, -1, -2)
        B = np.einsum("eij,cejk,celk->ceil", G_hat, JT_mid, G_phys)

    # Physical DOFs: [u0, u1, u2, dn0, dn1, dn2]
    # Extended physical vector has 9 entries:
    # [u0, u1, u2, dn0, dt0, dn1, dt1, dn2, dt2]
    # Note: dt_e along t_local (v_a -> v_b) = (u_b - u_a) / l_e
    D = np.zeros((n_c, 9, 6), dtype=np.float64)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = 1.0
    for e, (a, b) in enumerate(ref_cell.local_edges):
        D[:, 3 + 2 * e, 3 + e] = 1.0
        D[:, 3 + 2 * e + 1, a] = -1.0 / lengths[:, e]
        D[:, 3 + 2 * e + 1, b] = 1.0 / lengths[:, e]

    V_c = np.zeros((n_c, 9, 9), dtype=np.float64)
    V_c[:, 0, 0] = 1.0
    V_c[:, 1, 1] = 1.0
    V_c[:, 2, 2] = 1.0
    for e in range(3):
        V_c[:, 3 + 2 * e : 3 + 2 * e + 2, 3 + 2 * e : 3 + 2 * e + 2] = B[:, e]

    # E extracts reference DOFs [u0, u1, u2, dn_hat0, dn_hat1, dn_hat2] from 9-vec
    E = np.zeros((6, 9), dtype=np.float64)
    E[0, 0] = 1.0
    E[1, 1] = 1.0
    E[2, 2] = 1.0
    E[3, 3] = 1.0
    E[4, 5] = 1.0
    E[5, 7] = 1.0

    V = np.einsum("ij,cjk,ckl->cil", E, V_c, D)
    return np.swapaxes(V, -1, -2)  # M = V^T


def kirby_hct_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 12, 12) Kirby transformation for HCT macro-cubic element."""
    J = _affine_J(mesh, cell_indices)
    n_c = J.shape[0]
    ref_cell = mesh.ref_cell
    lengths, n_global, t_local, _ = _edge_geometry_for_cells(mesh, cell_indices)
    B = _edge_B_matrices(J, n_global, t_local, ref_cell.edge_normals, ref_cell.edge_tangents)
    JT = np.swapaxes(J, -1, -2)

    # Physical DOFs (12): [u0, ux0, uy0, u1, ux1, uy1, u2, ux2, uy2, dn0, dn1, dn2]
    # Extended vector (15): [9 vertex DOFs, dn0, dt0, dn1, dt1, dn2, dt2]
    D = np.zeros((n_c, 15, 12), dtype=np.float64)
    for i in range(9):
        D[:, i, i] = 1.0
    for e, (a, b) in enumerate(ref_cell.local_edges):
        row_dn = 9 + 2 * e
        row_dt = 9 + 2 * e + 1
        D[:, row_dn, 9 + e] = 1.0
        # Cubic Hermite midpoint derivative along edge v_a -> v_b:
        # l * p'(1/2) = 3/2 (u_b - u_a) - 1/4 l t_local . (grad_a + grad_b)
        D[:, row_dt, 3 * a] = -1.5 / lengths[:, e]
        D[:, row_dt, 3 * b] = 1.5 / lengths[:, e]
        D[:, row_dt, 3 * a + 1 : 3 * a + 3] = -0.25 * t_local[:, e]
        D[:, row_dt, 3 * b + 1 : 3 * b + 3] = -0.25 * t_local[:, e]

    V_c = np.zeros((n_c, 15, 15), dtype=np.float64)
    for v in range(3):
        s = 3 * v
        V_c[:, s, s] = 1.0
        V_c[:, s + 1 : s + 3, s + 1 : s + 3] = JT
    for e in range(3):
        s = 9 + 2 * e
        V_c[:, s : s + 2, s : s + 2] = B[:, e]

    E = np.zeros((12, 15), dtype=np.float64)
    for i in range(9):
        E[i, i] = 1.0
    E[9, 9] = 1.0
    E[10, 11] = 1.0
    E[11, 13] = 1.0

    V = np.einsum("ij,cjk,ckl->cil", E, V_c, D)
    return np.swapaxes(V, -1, -2)


def kirby_rhct_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 9, 12) Kirby transformation mapping 9 rHCT DOFs -> 12 ref basis functions."""
    J = _affine_J(mesh, cell_indices)
    n_c = J.shape[0]
    ref_cell = mesh.ref_cell
    lengths, n_global, t_local, _ = _edge_geometry_for_cells(mesh, cell_indices)
    B = _edge_B_matrices(J, n_global, t_local, ref_cell.edge_normals, ref_cell.edge_tangents)
    JT = np.swapaxes(J, -1, -2)

    # Physical DOFs (9): [u0, ux0, uy0, u1, ux1, uy1, u2, ux2, uy2]
    # Extended physical moments (15):
    # [9 vertex DOFs, int_e L2*dn (0), int_e L2*dt, ...]
    # Note: reference moment functional is int_0^1 L2(s) * d/dn_hat u_hat ds
    # = (1/l_e) * (B[e] @ [int_e L2 * dn, int_e L2 * dt])_0, because ds_phys = l_e * ds_hat
    # Wait: let's keep B_e WITHOUT 1/l_e and scale physical L2 moment of dt by l_e!
    # Check: int_0^1 L2(s) d/ds(u(gamma(s))) ds = l_e * int_0^1 L2(s) d/dt_phys u ds.
    # For cubic Hermite p(s) on [0,1], int_0^1 L2(s) p'(s) ds = (u_a - u_b)/5 + (du_a + du_b)/10
    # where du = l_e * (t_local . grad u).
    # Dividing by l_e: int_0^1 L2(s) d/dt_phys u ds = (u_a - u_b)/(5 l_e) + 1/10 * t_local.(grad_a + grad_b).
    # Then B_e maps [0, int L2 d/dt_phys u] -> [int L2 d/dn_hat u_hat, ...] with NO factor of l_e!
    D = np.zeros((n_c, 15, 9), dtype=np.float64)
    for i in range(9):
        D[:, i, i] = 1.0
    for e, (a, b) in enumerate(ref_cell.local_edges):
        row_dt = 9 + 2 * e + 1
        D[:, row_dt, 3 * a] = 0.2 / lengths[:, e]
        D[:, row_dt, 3 * b] = -0.2 / lengths[:, e]
        D[:, row_dt, 3 * a + 1 : 3 * a + 3] = 0.1 * t_local[:, e]
        D[:, row_dt, 3 * b + 1 : 3 * b + 3] = 0.1 * t_local[:, e]

    V_c = np.zeros((n_c, 15, 15), dtype=np.float64)
    for v in range(3):
        s = 3 * v
        V_c[:, s, s] = 1.0
        V_c[:, s + 1 : s + 3, s + 1 : s + 3] = JT
    for e in range(3):
        s = 9 + 2 * e
        V_c[:, s : s + 2, s : s + 2] = B[:, e]

    E = np.zeros((12, 15), dtype=np.float64)
    for i in range(9):
        E[i, i] = 1.0
    E[9, 9] = 1.0
    E[10, 11] = 1.0
    E[11, 13] = 1.0

    # V has shape (N_c, 12, 9): maps 9 physical DOFs -> 12 ref DOFs
    V = np.einsum("ij,cjk,ckl->cil", E, V_c, D)
    return np.swapaxes(V, -1, -2)  # (N_c, 9, 12)


def kirby_argyris_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 21, 21) Kirby transformation for quintic Argyris element."""
    J = _affine_J(mesh, cell_indices)
    n_c = J.shape[0]
    ref_cell = mesh.ref_cell
    lengths, n_global, t_local, _ = _edge_geometry_for_cells(mesh, cell_indices)
    B = _edge_B_matrices(J, n_global, t_local, ref_cell.edge_normals, ref_cell.edge_tangents)
    JT = np.swapaxes(J, -1, -2)
    Theta = hessian_theta_fwd(J)

    tau = np.stack(
        [t_local[..., 0] ** 2, 2.0 * t_local[..., 0] * t_local[..., 1], t_local[..., 1] ** 2], axis=-1
    )  # (N_c, 3, 3)

    # Physical DOFs (21): 3 vertices * 6 (u, ux, uy, uxx, uxy, uyy) + 3 edge normals (dn0, dn1, dn2)
    # Extended physical vector (24): 18 vertex DOFs + [dn0, dt0, dn1, dt1, dn2, dt2]
    D = np.zeros((n_c, 24, 21), dtype=np.float64)
    for i in range(18):
        D[:, i, i] = 1.0
    for e, (a, b) in enumerate(ref_cell.local_edges):
        row_dn = 18 + 2 * e
        row_dt = 18 + 2 * e + 1
        D[:, row_dn, 18 + e] = 1.0
        # Quintic Hermite midpoint derivative:
        # (-15/8)(u_a - u_b)/l - (7/16) t.(grad_a + grad_b) - (l/32) tau.(hess_a - hess_b)
        L = lengths[:, e]
        D[:, row_dt, 6 * a] = -15.0 / (8.0 * L)
        D[:, row_dt, 6 * b] = 15.0 / (8.0 * L)
        D[:, row_dt, 6 * a + 1 : 6 * a + 3] = -(7.0 / 16.0) * t_local[:, e]
        D[:, row_dt, 6 * b + 1 : 6 * b + 3] = -(7.0 / 16.0) * t_local[:, e]
        D[:, row_dt, 6 * a + 3 : 6 * a + 6] = -(L[:, None] / 32.0) * tau[:, e]
        D[:, row_dt, 6 * b + 3 : 6 * b + 6] = (L[:, None] / 32.0) * tau[:, e]

    V_c = np.zeros((n_c, 24, 24), dtype=np.float64)
    for v in range(3):
        s = 6 * v
        V_c[:, s, s] = 1.0
        V_c[:, s + 1 : s + 3, s + 1 : s + 3] = JT
        V_c[:, s + 3 : s + 6, s + 3 : s + 6] = Theta
    for e in range(3):
        s = 18 + 2 * e
        V_c[:, s : s + 2, s : s + 2] = B[:, e]

    E = np.zeros((21, 24), dtype=np.float64)
    for i in range(18):
        E[i, i] = 1.0
    E[18, 18] = 1.0
    E[19, 20] = 1.0
    E[20, 22] = 1.0

    V = np.einsum("ij,cjk,ckl->cil", E, V_c, D)
    return np.swapaxes(V, -1, -2)


def kirby_bell_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 18, 21) Kirby transformation mapping 18 Bell DOFs -> 21 ref basis functions."""
    J = _affine_J(mesh, cell_indices)
    n_c = J.shape[0]
    ref_cell = mesh.ref_cell
    lengths, n_global, t_local, _ = _edge_geometry_for_cells(mesh, cell_indices)
    B = _edge_B_matrices(J, n_global, t_local, ref_cell.edge_normals, ref_cell.edge_tangents)
    JT = np.swapaxes(J, -1, -2)
    Theta = hessian_theta_fwd(J)

    tau = np.stack([t_local[..., 0] ** 2, 2.0 * t_local[..., 0] * t_local[..., 1], t_local[..., 1] ** 2], axis=-1)

    # Physical DOFs (18): 3 vertices * 6 (u, ux, uy, uxx, uxy, uyy)
    # Reference Bell functionals: 18 vertex DOFs + 3 Legendre-4 normal moments int_0^1 L4(s) dn_hat ds
    # For cubic normal derivative along edge -> int L4 * dn_phys = 0
    # Quintic p5 along edge: (1/l) * int L4(s) p5'(s) ds
    # = -1/(21*l)*(u_a - u_b) - 1/42 * t.(grad_a + grad_b) - l/252 * tau.(hess_a - hess_b)
    D = np.zeros((n_c, 24, 18), dtype=np.float64)
    for i in range(18):
        D[:, i, i] = 1.0
    for e, (a, b) in enumerate(ref_cell.local_edges):
        row_dt = 18 + 2 * e + 1
        L = lengths[:, e]
        D[:, row_dt, 6 * a] = -1.0 / (21.0 * L)
        D[:, row_dt, 6 * b] = 1.0 / (21.0 * L)
        D[:, row_dt, 6 * a + 1 : 6 * a + 3] = -(1.0 / 42.0) * t_local[:, e]
        D[:, row_dt, 6 * b + 1 : 6 * b + 3] = -(1.0 / 42.0) * t_local[:, e]
        D[:, row_dt, 6 * a + 3 : 6 * a + 6] = -(L[:, None] / 252.0) * tau[:, e]
        D[:, row_dt, 6 * b + 3 : 6 * b + 6] = (L[:, None] / 252.0) * tau[:, e]

    V_c = np.zeros((n_c, 24, 24), dtype=np.float64)
    for v in range(3):
        s = 6 * v
        V_c[:, s, s] = 1.0
        V_c[:, s + 1 : s + 3, s + 1 : s + 3] = JT
        V_c[:, s + 3 : s + 6, s + 3 : s + 6] = Theta
    for e in range(3):
        s = 18 + 2 * e
        V_c[:, s : s + 2, s : s + 2] = B[:, e]

    E = np.zeros((21, 24), dtype=np.float64)
    for i in range(18):
        E[i, i] = 1.0
    E[18, 18] = 1.0
    E[19, 20] = 1.0
    E[20, 22] = 1.0

    V = np.einsum("ij,cjk,ckl->cil", E, V_c, D)
    return np.swapaxes(V, -1, -2)  # (N_c, 18, 21)


def _solve_1d_hermite_matrix(degree: int, functionals) -> np.ndarray:
    """Invert 1D polynomial Vandermonde exactly via SymPy to obtain coeff matrix C (N, N)."""
    import sympy as sp

    s = sp.Symbol("s")
    n = degree + 1
    V = sp.zeros(n, n)
    for m in range(n):
        poly = s**m
        vals = functionals(poly, s)
        for k, v in enumerate(vals):
            V[m, k] = v
    return np.array(V.inv().evalf(35).tolist(), dtype=np.float64)


def _eval_1d_hermite(s_vals: np.ndarray, C: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate 1D basis values (deriv=0) or derivatives (deriv=1) at s_vals -> (len(s_vals), N)."""
    s = np.asarray(s_vals, dtype=np.float64)
    n = C.shape[0]
    if deriv == 0:
        B = np.stack([s**m for m in range(n)], axis=1)
    elif deriv == 1:
        B = np.stack([m * (s ** (m - 1)) if m >= 1 else np.zeros_like(s) for m in range(n)], axis=1)
    else:
        raise ValueError("deriv must be 0 or 1")
    return B @ C.T


_H1D_P5_COEFFS: np.ndarray | None = None
_H1D_P4_COEFFS: np.ndarray | None = None
_H1D_P3_COEFFS: np.ndarray | None = None
_H1D_P7_COEFFS: np.ndarray | None = None


def _hermite_1d_p5_eval(s_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(W_val, W_der)` of shape `(len(s_vals), 6)` for [f(0), f'(0), f''(0), f(1), f'(1), f''(1)]."""
    global _H1D_P5_COEFFS
    if _H1D_P5_COEFFS is None:
        _H1D_P5_COEFFS = _solve_1d_hermite_matrix(
            5,
            lambda p, s: [
                p.subs(s, 0),
                p.diff(s).subs(s, 0),
                p.diff(s, 2).subs(s, 0),
                p.subs(s, 1),
                p.diff(s).subs(s, 1),
                p.diff(s, 2).subs(s, 1),
            ],
        )
    return _eval_1d_hermite(s_vals, _H1D_P5_COEFFS, deriv=0), _eval_1d_hermite(s_vals, _H1D_P5_COEFFS, deriv=1)


def _hermite_1d_p4_eval(s_vals: np.ndarray) -> np.ndarray:
    """Return `W_val` of shape `(len(s_vals), 5)` for [g(0), g'(0), g(1/2), g(1), g'(1)]."""
    global _H1D_P4_COEFFS
    if _H1D_P4_COEFFS is None:
        from sympy import Rational as R

        _H1D_P4_COEFFS = _solve_1d_hermite_matrix(
            4, lambda p, s: [p.subs(s, 0), p.diff(s).subs(s, 0), p.subs(s, R(1, 2)), p.subs(s, 1), p.diff(s).subs(s, 1)]
        )
    return _eval_1d_hermite(s_vals, _H1D_P4_COEFFS, deriv=0)


def _hermite_1d_p3_eval(s_vals: np.ndarray) -> np.ndarray:
    """Return `W_val` of shape `(len(s_vals), 4)` for [g(0), g'(0), g(1), g'(1)]."""
    global _H1D_P3_COEFFS
    if _H1D_P3_COEFFS is None:
        _H1D_P3_COEFFS = _solve_1d_hermite_matrix(
            3, lambda p, s: [p.subs(s, 0), p.diff(s).subs(s, 0), p.subs(s, 1), p.diff(s).subs(s, 1)]
        )
    return _eval_1d_hermite(s_vals, _H1D_P3_COEFFS, deriv=0)


def _hermite_1d_p7_der(s_vals: np.ndarray) -> np.ndarray:
    """Return `W_der` of shape `(len(s_vals), 8)` for [f(0), f'(0), f''(0), f(1/4), f(3/4), f(1), f'(1), f''(1)]."""
    global _H1D_P7_COEFFS
    if _H1D_P7_COEFFS is None:
        from sympy import Rational as R

        _H1D_P7_COEFFS = _solve_1d_hermite_matrix(
            7,
            lambda p, s: [
                p.subs(s, 0),
                p.diff(s).subs(s, 0),
                p.diff(s, 2).subs(s, 0),
                p.subs(s, R(1, 4)),
                p.subs(s, R(3, 4)),
                p.subs(s, 1),
                p.diff(s).subs(s, 1),
                p.diff(s, 2).subs(s, 1),
            ],
        )
    return _eval_1d_hermite(s_vals, _H1D_P7_COEFFS, deriv=1)


def kirby_heptic_M(mesh, cell_indices: np.ndarray) -> np.ndarray:
    """Return (N_c, 36, 36) Kirby transformation for Boisserie's straight Full Heptic P7 element."""
    J = _affine_J(mesh, cell_indices)
    n_c = J.shape[0]
    ref_cell = mesh.ref_cell
    lengths, n_global, t_local, _ = _edge_geometry_for_cells(mesh, cell_indices)
    B = _edge_B_matrices(J, n_global, t_local, ref_cell.edge_normals, ref_cell.edge_tangents)
    JT = np.swapaxes(J, -1, -2)
    Theta = hessian_theta_fwd(J)

    tau = np.stack([t_local[..., 0] ** 2, 2.0 * t_local[..., 0] * t_local[..., 1], t_local[..., 1] ** 2], axis=-1)
    s_dn = np.array([0.25, 0.5, 0.75], dtype=np.float64)
    W_der7 = _hermite_1d_p7_der(s_dn)  # (3, 8)

    # Physical DOFs (36): 18 vertex + 3*5 edge (u_1/4, dn_1/4, dn_1/2, dn_3/4, u_3/4) + 3 interior
    V = np.zeros((n_c, 36, 36), dtype=np.float64)
    for v in range(3):
        s = 6 * v
        V[:, s, s] = 1.0
        V[:, s + 1 : s + 3, s + 1 : s + 3] = JT
        V[:, s + 3 : s + 6, s + 3 : s + 6] = Theta

    for e, (a, b) in enumerate(ref_cell.local_edges):
        e_base = 18 + 5 * e
        L = lengths[:, e]
        t_e = t_local[:, e]  # (N_c, 2)
        tau_e = tau[:, e]  # (N_c, 3)

        # Value rows: u(1/4) -> e_base + 0, u(3/4) -> e_base + 4
        V[:, e_base + 0, e_base + 0] = 1.0
        V[:, e_base + 4, e_base + 4] = 1.0

        # Physical tangential derivative 1/L * f'(s_q) rows in terms of 36 physical DOFs
        # data order: [f(0), f'(0), f''(0), f(1/4), f(3/4), f(1), f'(1), f''(1)]
        dt_rows = np.zeros((n_c, 8, 36), dtype=np.float64)
        dt_rows[:, 0, 6 * a] = 1.0 / L
        dt_rows[:, 1, 6 * a + 1 : 6 * a + 3] = t_e
        dt_rows[:, 2, 6 * a + 3 : 6 * a + 6] = L[:, None] * tau_e
        dt_rows[:, 3, e_base + 0] = 1.0 / L
        dt_rows[:, 4, e_base + 4] = 1.0 / L
        dt_rows[:, 5, 6 * b] = 1.0 / L
        dt_rows[:, 6, 6 * b + 1 : 6 * b + 3] = t_e
        dt_rows[:, 7, 6 * b + 3 : 6 * b + 6] = L[:, None] * tau_e

        dt_vals = np.einsum("qk,ckj->cqj", W_der7, dt_rows)  # (N_c, 3, 36)
        alpha_n = B[:, e, 0, 0]  # (N_c,)
        alpha_t = B[:, e, 0, 1]  # (N_c,)
        for q in range(3):
            row_idx = e_base + 1 + q
            V[:, row_idx, :] = alpha_t[:, None] * dt_vals[:, q, :]
            V[:, row_idx, row_idx] += alpha_n

    V[:, 33, 33] = 1.0
    V[:, 34, 34] = 1.0
    V[:, 35, 35] = 1.0
    return np.swapaxes(V, -1, -2)


def _hermite_edge_f_rows_phys(t_vec: np.ndarray, a: int, b: int, n_c: int, n_phys: int) -> np.ndarray:
    """Build 6 linear functionals [f(0), f'(0), f''(0), f(1), f'(1), f''(1)] along t_vec = p_b - p_a."""
    tx, ty = t_vec[:, 0], t_vec[:, 1]
    t2 = np.stack([tx * tx, 2.0 * tx * ty, ty * ty], axis=-1)
    F = np.zeros((n_c, 6, n_phys), dtype=np.float64)
    F[:, 0, 6 * a] = 1.0
    F[:, 1, 6 * a + 1 : 6 * a + 3] = t_vec
    F[:, 2, 6 * a + 3 : 6 * a + 6] = t2
    F[:, 3, 6 * b] = 1.0
    F[:, 4, 6 * b + 1 : 6 * b + 3] = t_vec
    F[:, 5, 6 * b + 3 : 6 * b + 6] = t2
    return F


def _hermite_edge_g_rows_phys(
    n_vec: np.ndarray, t_vec: np.ndarray, a: int, b: int, mid_col: int | None, n_c: int, n_phys: int
) -> np.ndarray:
    """Build 5 (Argyris) or 4 (Bell) linear functionals for normal slope along straight edge."""
    nx, ny = n_vec[:, 0], n_vec[:, 1]
    tx, ty = t_vec[:, 0], t_vec[:, 1]
    nt = np.stack([nx * tx, nx * ty + ny * tx, ny * ty], axis=-1)
    n_g = 5 if mid_col is not None else 4
    G = np.zeros((n_c, n_g, n_phys), dtype=np.float64)
    G[:, 0, 6 * a + 1 : 6 * a + 3] = n_vec
    G[:, 1, 6 * a + 3 : 6 * a + 6] = nt
    if mid_col is not None:
        G[:, 2, mid_col] = 1.0
        G[:, 3, 6 * b + 1 : 6 * b + 3] = n_vec
        G[:, 4, 6 * b + 3 : 6 * b + 6] = nt
    else:
        G[:, 2, 6 * b + 1 : 6 * b + 3] = n_vec
        G[:, 3, 6 * b + 3 : 6 * b + 6] = nt
    return G


def bernadou_curved_M(
    mesh, cell_indices: np.ndarray, geom_map=None, degree: int = 3, family: str = "argyris"
) -> np.ndarray:
    """Build exact Bernadou transition matrix M_K (N_c, N_phys, N_ref) for curved C1 triangles.

    Directly constructs the C1-compatible mapping from physical Argyris (24/31 DOFs) or
    Bell (21/28 DOFs) data into the basic P7 (36 DOFs, degree=3) or P9 (55 DOFs, degree=5)
    reference space without collinearity divisions.
    """
    from fem.transforms.geometry import AffineMap

    if degree not in (3, 5):
        raise ValueError(f"Bernadou curved degree must be 3 or 5, got {degree}.")
    if family not in ("argyris", "bell"):
        raise ValueError(f"family must be 'argyris' or 'bell', got '{family}'.")

    ref_cell = mesh.ref_cell
    c_idx = np.asarray(cell_indices, dtype=np.int64)
    n_c = len(c_idx)
    active_map = geom_map if geom_map is not None else AffineMap()

    n_ref = 36 if degree == 3 else 55
    n_int = 3 if degree == 3 else 10
    is_argyris = family == "argyris"
    edge_offset = 21 if is_argyris else 18
    n_phys = edge_offset + n_int

    curved_le = getattr(active_map, "curved_local_edge", None)
    if curved_le is not None:
        cell_curved_le = curved_le[c_idx]
    else:
        cell_curved_le = np.full(n_c, -1, dtype=np.int64)

    V = np.zeros((n_c, n_ref, n_phys), dtype=np.float64)

    # Step A: 18 vertex rows including D^2 F_K coupling
    geom_v = active_map.evaluate(mesh, ref_cell.vertices, c_idx, compute_hess=True)
    H_v = geom_v.H_F
    for v in range(3):
        J_v = geom_v.J[:, v]  # (N_c, 2, 2)
        JT_v = np.swapaxes(J_v, -1, -2)
        Theta_v = hessian_theta_fwd(J_v)
        r = 6 * v
        V[:, r, r] = 1.0
        V[:, r + 1 : r + 3, r + 1 : r + 3] = JT_v
        V[:, r + 3 : r + 6, r + 3 : r + 6] = Theta_v
        if H_v is not None:
            # D^2 w_hat[p, r] += sum_a H_v[c, v, a, p, r] * dw/dx_a
            Hv_a = H_v[:, v]  # (N_c, 2, 2, 2) -> (N_c, a, p, r)
            V[:, r + 3, r + 1 : r + 3] = Hv_a[:, :, 0, 0]
            V[:, r + 4, r + 1 : r + 3] = Hv_a[:, :, 0, 1]
            V[:, r + 5, r + 1 : r + 3] = Hv_a[:, :, 1, 1]

    # Edge node layouts matching BasicP7 (degree=3) and BasicP9 (degree=5)
    if degree == 3:
        s_nodes = np.array([0.25, 0.5, 0.75], dtype=np.float64)
        # Edge DOF layout: [("u", 0), ("dn", 0), ("dn", 1), ("dn", 2), ("u", 2)]
        val_slots = [(0, 0), (4, 2)]  # (local_edge_slot, index into s_nodes)
        dn_slots = [(1, 0), (2, 1), (3, 2)]
        n_edge_ref = 5
    else:
        s_nodes = np.array([1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0], dtype=np.float64)
        val_slots = [(0, 0), (2, 1), (6, 3), (8, 4)]
        dn_slots = [(1, 0), (3, 1), (4, 2), (5, 3), (7, 4)]
        n_edge_ref = 9

    W_val5, W_der5 = _hermite_1d_p5_eval(s_nodes)  # (Q_e, 6)
    W_val_g = _hermite_1d_p4_eval(s_nodes) if is_argyris else _hermite_1d_p3_eval(s_nodes)  # (Q_e, 5|4)
    mid_q = int(np.argmin(np.abs(s_nodes - 0.5)))

    pts = mesh.points
    c2e = mesh.cell_to_edges[c_idx]

    # Step B: edge rows (straight edges vs curved edge)
    for e, (a, b) in enumerate(ref_cell.local_edges):
        e_base = 18 + n_edge_ref * e
        ref_e = ref_cell.edge_map(e, s_nodes)
        geom_e = active_map.evaluate(mesh, ref_e, c_idx, compute_hess=False)
        n_hat_e = ref_cell.edge_normals[e]
        tau_ref_e = ref_cell.vertices[b] - ref_cell.vertices[a]
        is_curved_e = cell_curved_le == e

        # Case B1: straight edge e
        st_pos = np.where(~is_curved_e)[0]
        if len(st_pos) > 0:
            c_st = c_idx[st_pos]
            tri_st = mesh.cells[c_st]
            t_vec = pts[tri_st[:, b]] - pts[tri_st[:, a]]  # p_b - p_a
            L = np.linalg.norm(t_vec, axis=1)
            t_unit = t_vec / L[:, None]
            n_glob = mesh.edge_normals[c2e[st_pos, e]]

            f_rows = _hermite_edge_f_rows_phys(t_vec, a, b, len(st_pos), n_phys)
            g_rows = _hermite_edge_g_rows_phys(
                n_glob, t_vec, a, b, (18 + e) if is_argyris else None, len(st_pos), n_phys
            )

            f_vals = np.einsum("qk,ckp->cqp", W_val5, f_rows)
            df_dt = np.einsum("qk,ckp->cqp", W_der5, f_rows) / L[:, None, None]
            g_vals = np.einsum("qk,ckp->cqp", W_val_g, g_rows)

            d_q = np.einsum("cqab,b->cqa", geom_e.J[st_pos], n_hat_e)  # (N_st, Q_e, 2)
            alpha_t = np.sum(d_q * t_unit[:, None, :], axis=-1)
            alpha_n = np.sum(d_q * n_glob[:, None, :], axis=-1)

            for slot, q_idx in val_slots:
                V[st_pos, e_base + slot, :] = f_vals[:, q_idx, :]
            for slot, q_idx in dn_slots:
                V[st_pos, e_base + slot, :] = (
                    alpha_t[:, q_idx, None] * df_dt[:, q_idx, :] + alpha_n[:, q_idx, None] * g_vals[:, q_idx, :]
                )

        # Case B2: curved boundary edge e
        cv_pos = np.where(is_curved_e)[0]
        if len(cv_pos) > 0:
            n_cv = len(cv_pos)
            va_rows = V[cv_pos, 6 * a : 6 * a + 6, :]  # (N_cv, 6, n_phys)
            vb_rows = V[cv_pos, 6 * b : 6 * b + 6, :]

            tx, ty = float(tau_ref_e[0]), float(tau_ref_e[1])
            nx, ny = float(n_hat_e[0]), float(n_hat_e[1])

            f_hat = np.zeros((n_cv, 6, n_phys), dtype=np.float64)
            f_hat[:, 0] = va_rows[:, 0]
            f_hat[:, 1] = tx * va_rows[:, 1] + ty * va_rows[:, 2]
            f_hat[:, 2] = tx * tx * va_rows[:, 3] + 2.0 * tx * ty * va_rows[:, 4] + ty * ty * va_rows[:, 5]
            f_hat[:, 3] = vb_rows[:, 0]
            f_hat[:, 4] = tx * vb_rows[:, 1] + ty * vb_rows[:, 2]
            f_hat[:, 5] = tx * tx * vb_rows[:, 3] + 2.0 * tx * ty * vb_rows[:, 4] + ty * ty * vb_rows[:, 5]

            f_vals = np.einsum("qk,ckp->cqp", W_val5, f_hat)

            n_g = 5 if is_argyris else 4
            g_hat = np.zeros((n_cv, n_g, n_phys), dtype=np.float64)
            g_hat[:, 0] = nx * va_rows[:, 1] + ny * va_rows[:, 2]
            g_hat[:, 1] = nx * tx * va_rows[:, 3] + (nx * ty + ny * tx) * va_rows[:, 4] + ny * ty * va_rows[:, 5]
            idx_b = 3 if is_argyris else 2
            g_hat[:, idx_b] = nx * vb_rows[:, 1] + ny * vb_rows[:, 2]
            g_hat[:, idx_b + 1] = (
                nx * tx * vb_rows[:, 3] + (nx * ty + ny * tx) * vb_rows[:, 4] + ny * ty * vb_rows[:, 5]
            )

            if is_argyris:
                J_mid = geom_e.J[cv_pos, mid_q]  # (N_cv, 2, 2)
                t_b = np.einsum("cab,b->ca", J_mid, tau_ref_e)
                t_b_sq = np.sum(t_b * t_b, axis=-1)
                d_b = np.einsum("cab,b->ca", J_mid, n_hat_e)
                if hasattr(active_map, "curved_edge_midpoint_normals"):
                    n_b = active_map.curved_edge_midpoint_normals(c2e[cv_pos, e])
                else:
                    n_b = mesh.edge_normals[c2e[cv_pos, e]]
                alpha_t = np.sum(d_b * t_b, axis=-1) / t_b_sq
                alpha_n = np.sum(d_b * n_b, axis=-1)
                df_hat_mid = np.einsum("k,ckp->cp", W_der5[mid_q], f_hat)
                g_hat[:, 2, :] = alpha_t[:, None] * df_hat_mid
                g_hat[:, 2, 18 + e] += alpha_n

            g_vals = np.einsum("qk,ckp->cqp", W_val_g, g_hat)

            for slot, q_idx in val_slots:
                V[cv_pos, e_base + slot, :] = f_vals[:, q_idx, :]
            for slot, q_idx in dn_slots:
                V[cv_pos, e_base + slot, :] = g_vals[:, q_idx, :]

    # Step C: interior cell value DOFs
    int_ref_start = n_ref - n_int
    for k in range(n_int):
        V[:, int_ref_start + k, edge_offset + k] = 1.0

    return np.swapaxes(V, -1, -2)


def pushforward_scalar(
    tab_values: np.ndarray,
    tab_grads: np.ndarray | None,
    tab_hess: np.ndarray | None,
    geom,
    M: np.ndarray | None = None,
    is_affine: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Push forward scalar reference basis values, gradients, and Hessians to physical cells.

    Parameters
    ----------
    tab_values : (N_q, N_ref)
    tab_grads : (N_q, N_ref, dim) or None
    tab_hess : (N_q, N_ref, dim, dim) or None
    geom : GeometryData
    M : (N_c, N_phys, N_ref) or None
    """
    n_c = geom.phys_pts.shape[0]
    val = np.broadcast_to(tab_values[None, :, :], (n_c, *tab_values.shape))
    if M is not None:
        val = np.einsum("ckj,cqj->cqk", M, val)
    else:
        val = val.copy()

    grad = None
    if tab_grads is not None:
        # dphi/dx_a = sum_p dxi_p/dx_a * dphi_hat/dxi_p = sum_p J_inv[..., p, a] * tab_grads[..., p]
        grad_ref = np.einsum("cqpa,qip->cqia", geom.J_inv, tab_grads)
        grad = np.einsum("ckj,cqja->cqka", M, grad_ref) if M is not None else grad_ref

    hess = None
    if tab_hess is not None:
        if is_affine:
            hess_ref = np.einsum("cqpa,cqrb,qipr->cqiab", geom.J_inv, geom.J_inv, tab_hess)
            hess = np.einsum("ckj,cqjab->cqkab", M, hess_ref) if M is not None else hess_ref
        else:
            if geom.H_F is None or grad is None:
                raise ValueError("Non-affine 2nd-derivative pushforward requires geom.H_F and tab_grads.")
            # H_ref[c, q, k, p, r] = d^2 phi_k / (dxi_p dxi_r)
            if M is not None:
                H_ref = np.einsum("ckj,qjpr->cqkpr", M, tab_hess)
            else:
                H_ref = np.broadcast_to(tab_hess[None, :, :, :, :], (n_c, *tab_hess.shape))
            # Subtract non-affine curvature term: sum_a (dphi_k / dx_a) * (d^2 F_a / dxi_p dxi_r)
            H_corr = H_ref - np.einsum("cqka,cqapr->cqkpr", grad, geom.H_F)
            hess = np.einsum("cqpa,cqrb,cqkpr->cqkab", geom.J_inv, geom.J_inv, H_corr)

    return val, grad, hess


def covariant_piola(ref_vals: np.ndarray, geom) -> np.ndarray:
    """Covariant Piola mapping u = J^{-T} u_hat for H(curl) elements (Nedelec)."""
    # J_inv[..., p, a] = dxi_p/dx_a = (J^{-1})_{pa} -> (J^{-T})_{ap} = J_inv[..., p, a]
    return np.einsum("cqpa,qip->cqia", geom.J_inv, ref_vals)


def contravariant_piola(ref_vals: np.ndarray, geom) -> np.ndarray:
    """Contravariant Piola mapping u = (1 / det(J)) * J u_hat for H(div) elements (RT, BDM)."""
    return np.einsum("cqap,qip->cqia", geom.J, ref_vals) / geom.det_J[:, :, None, None]
