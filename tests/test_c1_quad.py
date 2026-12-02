"""Comprehensive tests for C1-conforming quadrilateral finite elements (BSQ5, BSQ4, BSQ3, CQ24, CQ28, FVS)."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from fem import (
    BiharmonicForm,
    ClampedBC,
    FunctionSpace,
    MassForm,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
    assemble_system,
    compute_errors,
    create_element,
    evaluate_at_points,
    list_elements,
    solve_eigenproblem,
    solve_linear,
)
from fem.mesh import Mesh, gmsh_disk, structured_rectangle_quad, structured_rectangle_tri
from fem.reference.quadrature import get_quadrature

C1_QUAD_ELEMENTS = ("BSQ5", "BSQ4", "BSQ3", "CQ24", "CQ28", "FVS")


def _skewed_two_quad_mesh(cw_second: bool = False) -> Mesh:
    """Two non-parallelogram convex quadrilaterals sharing a skewed interior edge."""
    pts = np.array(
        [[0.05, 0.10], [1.15, 0.25], [2.30, 0.05], [0.18, 1.05], [1.32, 1.28], [2.12, 1.18]], dtype=np.float64
    )
    q0 = [0, 1, 4, 3]
    q1 = [1, 4, 5, 2] if cw_second else [1, 2, 5, 4]
    return Mesh(points=pts, cells=np.array([q0, q1], dtype=np.int64), cell_type="quad")


def _distorted_unit_square_quad(nx: int, ny: int, jitter: float = 0.22, seed: int = 42) -> Mesh:
    """Create a strictly convex distorted quadrilateral mesh on [0, 1]^2 preserving straight boundary sides."""
    base = structured_rectangle_quad(nx, ny)
    pts = base.points.copy()
    rng = np.random.default_rng(seed)
    hx = 1.0 / nx
    hy = 1.0 / ny
    for i in range(len(pts)):
        x, y = pts[i]
        if 1e-12 < x < 1.0 - 1e-12 and 1e-12 < y < 1.0 - 1e-12:
            pts[i, 0] += jitter * hx * rng.uniform(-1.0, 1.0)
            pts[i, 1] += jitter * hy * rng.uniform(-1.0, 1.0)
    return Mesh(points=pts, cells=base.cells.copy(), cell_type="quad", boundary_facets=base.boundary_facets)


def _kapl_fig8_mesh(level: int) -> Mesh:
    """Kapl-Sangalli-Takacs (2020) Fig. 8 distorted 4-quad unit square refined regularly `level` times."""
    # Coarse 2x2 quad mesh with interior vertex at (3/7, 5/9)
    pts_c = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [0.0, 0.5],
            [3.0 / 7.0, 5.0 / 9.0],
            [1.0, 0.5],
            [0.0, 1.0],
            [0.5, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    cells_c = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]], dtype=np.int64)
    n_sub = 2**level
    # Regularly subdivide each coarse bilinear patch into n_sub x n_sub quads
    t = np.linspace(0.0, 1.0, n_sub + 1)
    u, v = np.meshgrid(t, t, indexing="xy")

    pt_map: dict[tuple[int, int], int] = {}
    pts_list: list[np.ndarray] = []
    cells_list: list[list[int]] = []

    def add_pt(p: np.ndarray) -> int:
        key = (int(round(float(p[0]) * 1e10)), int(round(float(p[1]) * 1e10)))
        if key not in pt_map:
            pt_map[key] = len(pts_list)
            pts_list.append(p.copy())
        return pt_map[key]

    for c in cells_c:
        v0, v1, v2, v3 = pts_c[c]
        grid_ids = np.empty((n_sub + 1, n_sub + 1), dtype=np.int64)
        for jj in range(n_sub + 1):
            for ii in range(n_sub + 1):
                xi, eta = float(u[jj, ii]), float(v[jj, ii])
                p = (1.0 - xi) * (1.0 - eta) * v0 + xi * (1.0 - eta) * v1 + xi * eta * v2 + (1.0 - xi) * eta * v3
                grid_ids[jj, ii] = add_pt(p)
        for jj in range(n_sub):
            for ii in range(n_sub):
                cells_list.append(
                    [
                        int(grid_ids[jj, ii]),
                        int(grid_ids[jj, ii + 1]),
                        int(grid_ids[jj + 1, ii + 1]),
                        int(grid_ids[jj + 1, ii]),
                    ]
                )

    pts_arr = np.asarray(pts_list, dtype=np.float64)
    cells_arr = np.asarray(cells_list, dtype=np.int64)
    return Mesh(points=pts_arr, cells=cells_arr, cell_type="quad")


def _eval_poly_dofs(poly_expr, vars_xy, space: FunctionSpace) -> np.ndarray:
    """Evaluate exact global DOF vector of a SymPy polynomial p(x, y) on `space`."""
    x, y = vars_xy
    f = sp.lambdify((x, y), poly_expr, "numpy")
    fx = sp.lambdify((x, y), poly_expr.diff(x), "numpy")
    fy = sp.lambdify((x, y), poly_expr.diff(y), "numpy")
    fxx = sp.lambdify((x, y), poly_expr.diff(x, x), "numpy")
    fxy = sp.lambdify((x, y), poly_expr.diff(x, y), "numpy")
    fyy = sp.lambdify((x, y), poly_expr.diff(y, y), "numpy")

    mesh = space.mesh
    u = np.zeros(space.n_dofs, dtype=np.float64)
    for d in range(space.n_dofs):
        px, py = space.dof_coords[d]
        dt = str(space.dof_types[d])
        if dt == "u" or dt.startswith("u_"):
            u[d] = float(f(px, py))
        elif dt == "ux":
            u[d] = float(fx(px, py))
        elif dt == "uy":
            u[d] = float(fy(px, py))
        elif dt == "uxx":
            u[d] = float(fxx(px, py))
        elif dt == "uxy":
            u[d] = float(fxy(px, py))
        elif dt == "uyy":
            u[d] = float(fyy(px, py))
        elif dt == "dn":
            eid = int(space.dof_entity_id[d])
            nx, ny = mesh.edge_normals[eid]
            u[d] = float(nx * fx(px, py) + ny * fy(px, py))
        else:
            raise ValueError(f"Unhandled dof_type '{dt}'.")
    return u


def test_c1_quad_registry_and_aliases():
    names = set(list_elements())
    for name in C1_QUAD_ELEMENTS:
        assert name in names
    for name in ("CurvedCQ24", "CurvedCQ28", "CurvedBSQ5", "CurvedBSQ4", "CurvedBSQ3"):
        assert name in names
    assert create_element("BrennerSung").name == "BSQ5"
    assert create_element("Veubeke").name == "FVS"
    assert create_element("BSQ5").n_dofs == 32
    assert create_element("BSQ4").n_dofs == 37
    assert create_element("BSQ3").n_dofs == 44
    assert create_element("CurvedBSQ5").n_dofs == 32
    assert create_element("CurvedBSQ4").n_dofs == 37
    assert create_element("CurvedBSQ3").n_dofs == 44
    assert create_element("CQ24").n_dofs == 24
    assert create_element("CQ28").n_dofs == 28
    assert create_element("CurvedCQ24").n_dofs == 24
    assert create_element("CurvedCQ28").n_dofs == 28
    assert create_element("FVS").n_dofs == 16


@pytest.mark.parametrize("name", C1_QUAD_ELEMENTS)
def test_c1_quad_kronecker_duality_on_skewed_quad(name):
    """Verify every local basis function satisfies lambda_j(phi_i) = delta_{ij} on a skewed quad."""
    pts = np.array([[0.1, -0.2], [1.4, 0.15], [1.25, 1.35], [-0.15, 0.95]], dtype=np.float64)
    mesh = Mesh(points=pts, cells=np.array([[0, 1, 2, 3]], dtype=np.int64), cell_type="quad")
    el = create_element(name)
    V = FunctionSpace(mesh, el)
    layout = el.dof_layout
    n_dofs = el.n_dofs
    cidx = np.array([0], dtype=np.int64)

    # Evaluate basis at vertices (with exact subcell_ids for FVS)
    ref_verts = mesh.ref_cell.vertices
    sub_v = np.array([0, 1, 2, 3], dtype=np.int64) if el.macro_mode == "quad_diag" else None
    g_v = V.geometry_map.evaluate(mesh, ref_verts, cidx, compute_hess=True)
    b_v = el.pushforward(el.tabulate(ref_verts, max_deriv=2, subcell_ids=sub_v), g_v, mesh, cidx, is_affine=False)

    D_mat = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    row = 0
    for v in range(4):
        for dt in layout.vertex_dofs:
            if dt == "u":
                D_mat[row] = b_v.values[0, v]
            elif dt == "ux":
                D_mat[row] = b_v.grads[0, v, :, 0]
            elif dt == "uy":
                D_mat[row] = b_v.grads[0, v, :, 1]
            elif dt == "uxx":
                D_mat[row] = b_v.hess[0, v, :, 0, 0]
            elif dt == "uxy":
                D_mat[row] = b_v.hess[0, v, :, 0, 1]
            elif dt == "uyy":
                D_mat[row] = b_v.hess[0, v, :, 1, 1]
            row += 1

    if layout.edge_dofs:
        ref_mids = np.array([0.5 * (ref_verts[a] + ref_verts[b]) for a, b in mesh.ref_cell.local_edges])
        sub_e = np.array([0, 1, 2, 3], dtype=np.int64) if el.macro_mode == "quad_diag" else None
        g_e = V.geometry_map.evaluate(mesh, ref_mids, cidx, compute_hess=False)
        b_e = el.pushforward(el.tabulate(ref_mids, max_deriv=1, subcell_ids=sub_e), g_e, mesh, cidx, is_affine=False)
        for e in range(4):
            eid = int(mesh.cell_to_edges[0, e])
            nx, ny = mesh.edge_normals[eid]
            D_mat[row] = nx * b_e.grads[0, e, :, 0] + ny * b_e.grads[0, e, :, 1]
            row += 1

    if layout.cell_dofs and layout.cell_dof_ref_coords is not None:
        ref_c = np.asarray(layout.cell_dof_ref_coords, dtype=np.float64)
        g_c = V.geometry_map.evaluate(mesh, ref_c, cidx, compute_hess=False)
        b_c = el.pushforward(el.tabulate(ref_c, max_deriv=0), g_c, mesh, cidx, is_affine=False)
        for k in range(len(layout.cell_dofs)):
            D_mat[row] = b_c.values[0, k]
            row += 1

    assert row == n_dofs
    assert np.max(np.abs(D_mat - np.eye(n_dofs))) < 1e-11


@pytest.mark.parametrize(
    "name,max_poly_deg", [("BSQ5", 5), ("BSQ4", 4), ("BSQ3", 3), ("CQ24", 3), ("CQ28", 3), ("FVS", 3)]
)
@pytest.mark.parametrize("cw_second", [False, True])
def test_c1_quad_polynomial_reproduction_skewed(name, max_poly_deg, cw_second):
    """Verify exact polynomial reproduction (values, gradients, Hessians) on skewed non-parallelogram quads."""
    mesh = _skewed_two_quad_mesh(cw_second=cw_second)
    el = create_element(name)
    V = FunctionSpace(mesh, el)

    x, y = sp.symbols("x y")
    poly = sum(
        (0.29 * (p + 1) - 0.13 * q + 0.07) * x**p * y**q
        for d in range(max_poly_deg + 1)
        for p in range(d + 1)
        for q in [d - p]
    )
    u_dofs = _eval_poly_dofs(poly, (x, y), V)

    qrule = get_quadrature("quad", max(8, max_poly_deg + 3), macro=el.is_macro, macro_mode=el.macro_mode)
    cidx = np.arange(mesh.n_cells)
    geom = V.geometry_map.evaluate(mesh, qrule.points, cidx, compute_hess=True)
    tab = el.tabulate(qrule.points, max_deriv=2, subcell_ids=qrule.subcell_ids)
    basis = el.pushforward(tab, geom, mesh, cidx, is_affine=False)
    u_loc = u_dofs[V.cell_dofs]

    px = geom.phys_pts[..., 0]
    py = geom.phys_pts[..., 1]

    vals = np.einsum("ci,cqi->cq", u_loc, basis.values)
    f_true = sp.lambdify((x, y), poly, "numpy")(px, py)
    assert np.max(np.abs(vals - f_true)) < 1e-10

    grads = np.einsum("ci,cqia->cqa", u_loc, basis.grads)
    gx = sp.lambdify((x, y), poly.diff(x), "numpy")(px, py)
    gy = sp.lambdify((x, y), poly.diff(y), "numpy")(px, py)
    assert np.max(np.abs(grads[..., 0] - gx)) < 1e-10
    assert np.max(np.abs(grads[..., 1] - gy)) < 1e-10

    hess = np.einsum("ci,cqiab->cqab", u_loc, basis.hess)
    hxx = sp.lambdify((x, y), poly.diff(x, x), "numpy")(px, py)
    hxy = sp.lambdify((x, y), poly.diff(x, y), "numpy")(px, py)
    hyy = sp.lambdify((x, y), poly.diff(y, y), "numpy")(px, py)
    assert np.max(np.abs(hess[..., 0, 0] - hxx)) < 1e-9
    assert np.max(np.abs(hess[..., 0, 1] - hxy)) < 1e-9
    assert np.max(np.abs(hess[..., 1, 1] - hyy)) < 1e-9


@pytest.mark.parametrize("name,max_poly_deg", [("CQ24", 4), ("CQ28", 5)])
def test_wu_xing_liu_rectangular_supercompleteness(name, max_poly_deg):
    """Verify Wu-Xing-Liu (2020) Table 3: CQ24 is P4-complete and CQ28 is P5-complete on rectangles."""
    mesh = structured_rectangle_quad(2, 2, (0.2, 1.5), (-0.3, 0.9))
    el = create_element(name)
    V = FunctionSpace(mesh, el)

    x, y = sp.symbols("x y")
    poly = sum(
        (0.23 * (p + 1) - 0.19 * q + 0.05) * x**p * y**q
        for d in range(max_poly_deg + 1)
        for p in range(d + 1)
        for q in [d - p]
    )
    u_dofs = _eval_poly_dofs(poly, (x, y), V)
    qrule = get_quadrature("quad", 10)
    cidx = np.arange(mesh.n_cells)
    geom = V.geometry_map.evaluate(mesh, qrule.points, cidx, compute_hess=True)
    basis = el.pushforward(el.tabulate(qrule.points, max_deriv=2), geom, mesh, cidx, is_affine=False)
    u_loc = u_dofs[V.cell_dofs]

    px, py = geom.phys_pts[..., 0], geom.phys_pts[..., 1]
    vals = np.einsum("ci,cqi->cq", u_loc, basis.values)
    f_true = sp.lambdify((x, y), poly, "numpy")(px, py)
    assert np.max(np.abs(vals - f_true)) < 1e-11


@pytest.mark.parametrize("name", C1_QUAD_ELEMENTS)
def test_c1_quad_interelement_continuity_distorted_and_extraordinary(name):
    """Verify exact C0 value and C1 gradient continuity across all interior edges for random DOFs."""
    meshes = [
        _distorted_unit_square_quad(3, 3, jitter=0.25, seed=7),
        structured_rectangle_tri(2, 2, to_quads=True),  # contains extraordinary vertices (valency 3 and 6)
        gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True),
    ]
    s = np.array([0.08, 0.27, 0.5, 0.73, 0.92], dtype=np.float64)
    rng = np.random.default_rng(2025)

    for mesh in meshes:
        el = create_element(name)
        V = FunctionSpace(mesh, el)
        u_rand = rng.standard_normal(V.n_dofs)

        int_edges = np.where(~mesh.is_boundary_edge)[0]
        assert len(int_edges) > 0
        cp = mesh.edge_to_cells[int_edges, 0]
        cn = mesh.edge_to_cells[int_edges, 1]
        lep = mesh.edge_local_idx[int_edges, 0]
        len_ = mesh.edge_local_idx[int_edges, 1]
        flip = mesh.cell_edge_signs[cp, lep] != mesh.cell_edge_signs[cn, len_]

        for k in range(len(int_edges)):
            rp = mesh.ref_cell.edge_map(int(lep[k]), s)
            sn = (1.0 - s) if flip[k] else s
            rn = mesh.ref_cell.edge_map(int(len_[k]), sn)
            sub_p = np.full(len(s), int(lep[k]), dtype=np.int64) if el.macro_mode == "quad_diag" else None
            sub_n = np.full(len(s), int(len_[k]), dtype=np.int64) if el.macro_mode == "quad_diag" else None

            gp = V.geometry_map.evaluate(mesh, rp, np.array([cp[k]]))
            gn = V.geometry_map.evaluate(mesh, rn, np.array([cn[k]]))
            assert np.max(np.abs(gp.phys_pts - gn.phys_pts)) < 1e-12

            bp = el.pushforward(
                el.tabulate(rp, max_deriv=1, subcell_ids=sub_p), gp, mesh, np.array([cp[k]]), is_affine=False
            )
            bn = el.pushforward(
                el.tabulate(rn, max_deriv=1, subcell_ids=sub_n), gn, mesh, np.array([cn[k]]), is_affine=False
            )
            up = np.einsum("i,qi->q", u_rand[V.cell_dofs[cp[k]]], bp.values[0])
            un = np.einsum("i,qi->q", u_rand[V.cell_dofs[cn[k]]], bn.values[0])
            gradp = np.einsum("i,qia->qa", u_rand[V.cell_dofs[cp[k]]], bp.grads[0])
            gradn = np.einsum("i,qia->qa", u_rand[V.cell_dofs[cn[k]]], bn.grads[0])

            assert np.max(np.abs(up - un)) < 1e-12
            assert np.max(np.abs(gradp - gradn)) < 1e-11


@pytest.mark.parametrize("name", C1_QUAD_ELEMENTS)
def test_c1_quad_evaluate_at_points_including_diagonals(name):
    """Verify evaluate_at_points accurately recovers a cubic polynomial across distorted quads and FVS diagonals."""
    mesh = _distorted_unit_square_quad(2, 2, jitter=0.2, seed=11)
    el = create_element(name)
    V = FunctionSpace(mesh, el)
    x, y = sp.symbols("x y")
    poly = 0.5 + 1.2 * x - 0.7 * y + 0.4 * x**2 - 0.8 * x * y + 0.6 * y**2 + 0.3 * x**3 - 0.2 * x * y**2 + 0.5 * y**3
    u_dofs = _eval_poly_dofs(poly, (x, y), V)

    # Sample interior points, shared edges, and center vertex
    query = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.3], [0.5, 0.15], [0.82, 0.88]], dtype=np.float64)
    ev = evaluate_at_points(V, u_dofs, query, max_deriv=1)
    f_ex = sp.lambdify((x, y), poly, "numpy")(query[:, 0], query[:, 1])
    gx_ex = sp.lambdify((x, y), poly.diff(x), "numpy")(query[:, 0], query[:, 1])
    gy_ex = sp.lambdify((x, y), poly.diff(y), "numpy")(query[:, 0], query[:, 1])
    assert np.max(np.abs(ev["values"] - f_ex)) < 1e-10
    assert np.max(np.abs(ev["grads"][:, 0] - gx_ex)) < 1e-10
    assert np.max(np.abs(ev["grads"][:, 1] - gy_ex)) < 1e-10


@pytest.mark.parametrize(
    "name,min_l2_rate,min_h1_rate,min_h2_rate",
    [
        ("BSQ5", 5.6, 4.6, 3.6),
        ("BSQ4", 4.6, 3.6, 2.6),
        ("BSQ3", 3.6, 2.6, 1.7),
        ("CQ24", 3.6, 2.6, 1.7),
        ("CQ28", 3.6, 2.6, 1.7),
        ("FVS", 3.6, 2.6, 1.7),
    ],
)
def test_biharmonic_clamped_convergence_on_distorted_quads(name, min_l2_rate, min_h1_rate, min_h2_rate):
    """Verify optimal Biharmonic L2, H1, H2 convergence rates on Kapl-Sangalli-Takacs Fig. 8 distorted meshes."""
    x, y = sp.symbols("x y")
    # Exact clamped biharmonic solution from Kapl-Sangalli-Takacs (2020) Eq. (7.4)
    u_expr = 200 * (x * y * (1 - x) * (1 - y)) ** 2
    ux = sp.diff(u_expr, x)
    uy = sp.diff(u_expr, y)
    uxx = sp.diff(ux, x)
    uxy = sp.diff(ux, y)
    uyy = sp.diff(uy, y)
    lap = uxx + uyy
    f_expr = sp.diff(lap, x, 2) + sp.diff(lap, y, 2)

    u_fn = sp.lambdify((x, y), u_expr, "numpy")
    grad_fn = lambda px, py: (sp.lambdify((x, y), ux, "numpy")(px, py), sp.lambdify((x, y), uy, "numpy")(px, py))
    fxx_fn = sp.lambdify((x, y), uxx, "numpy")
    fxy_fn = sp.lambdify((x, y), uxy, "numpy")
    fyy_fn = sp.lambdify((x, y), uyy, "numpy")

    def hess_fn(px, py):
        a = np.broadcast_to(np.asarray(fxx_fn(px, py), dtype=np.float64), np.shape(px))
        b = np.broadcast_to(np.asarray(fxy_fn(px, py), dtype=np.float64), np.shape(px))
        c = np.broadcast_to(np.asarray(fyy_fn(px, py), dtype=np.float64), np.shape(px))
        return np.stack([np.stack([a, b], axis=-1), np.stack([b, c], axis=-1)], axis=-2)

    f_fn = sp.lambdify((x, y), f_expr, "numpy")

    el = create_element(name)
    errs = []
    for level in (0, 1, 2):
        mesh = _kapl_fig8_mesh(level)
        V = FunctionSpace(mesh, el)
        A, b = assemble_system(V, BiharmonicForm(variant="hessian"), SourceLinearForm(f_fn))
        bc = ClampedBC(V, u_val=0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        errs.append(compute_errors(V, u_h, u_fn, grad_exact=grad_fn, hess_exact=hess_fn))

    # Rate between level 1 and level 2 (h halves exactly)
    r_l2 = float(np.log2(errs[1]["L2"] / errs[2]["L2"]))
    r_h1 = float(np.log2(errs[1]["H1_semi"] / errs[2]["H1_semi"]))
    r_h2 = float(np.log2(errs[1]["H2_semi"] / errs[2]["H2_semi"]))
    assert r_l2 > min_l2_rate, f"{name} L2 rate {r_l2:.2f} <= {min_l2_rate}"
    assert r_h1 > min_h1_rate, f"{name} H1 rate {r_h1:.2f} <= {min_h1_rate}"
    assert r_h2 > min_h2_rate, f"{name} H2 rate {r_h2:.2f} <= {min_h2_rate}"


@pytest.mark.parametrize("name", ("CQ24", "CQ28", "FVS", "BSQ5"))
def test_kirchhoff_simply_supported_plate_wu_xing_liu_table4(name):
    """Verify Wu-Xing-Liu (2020) Sec. 5.1 Table 4 simply-supported square plate (nu=0.3) on distorted quad mesh."""
    E = 206e9
    nu = 0.3
    h_thick = 0.01
    D = E * h_thick**3 / (12.0 * (1.0 - nu**2))
    q0 = -2000.0  # -2 kN/m^2

    # Exact Navier solution: w*(x,y) = (q0 / (4 pi^4 D)) sin(pi x) sin(pi y)
    w_center_exact = q0 / (4.0 * np.pi**4 * D)  # ~ -2.7210e-4 m (paper reports magnitude 2.7210e-4)
    # Central bending moment Mx = -D * (w_xx + nu * w_yy) = (1 + nu) * q0 / (4 pi^2)
    mx_center_exact = (1.0 + nu) * q0 / (4.0 * np.pi**2)  # ~ -65.8588 N m/m (paper reports magnitude 65.8588)

    mesh = _distorted_unit_square_quad(6, 6, jitter=0.18, seed=17)
    el = create_element(name)
    V = FunctionSpace(mesh, el)
    q_fn = lambda x, y: (q0 / D) * np.sin(np.pi * x) * np.sin(np.pi * y)

    A, b = assemble_system(V, BiharmonicForm(variant="kirchhoff", nu=nu), SourceLinearForm(q_fn))
    bc = SimplySupportedBC(V, u_val=0.0)
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc))

    ev = evaluate_at_points(V, u_h, np.array([[0.5, 0.5]]), max_deriv=2)
    w_num = float(ev["values"][0])
    wxx = float(ev["hess"][0, 0, 0])
    wyy = float(ev["hess"][0, 1, 1])
    mx_num = -D * (wxx + nu * wyy)

    rel_w = abs(w_num - w_center_exact) / abs(w_center_exact)
    rel_mx = abs(mx_num - mx_center_exact) / abs(mx_center_exact)
    assert rel_w < (1e-2 if name == "FVS" else 2e-3)
    assert rel_mx < (5e-2 if name == "FVS" else 5e-3)


@pytest.mark.parametrize("name", ("BSQ5", "CQ24", "CQ28", "FVS"))
def test_plate_eigenproblem_simply_supported_and_clamped(name):
    """Verify fundamental simply-supported (4 pi^4) and clamped (~1294.93) square plate eigenvalues."""
    mesh = _distorted_unit_square_quad(4, 4, jitter=0.15, seed=99)
    el = create_element(name)
    V = FunctionSpace(mesh, el)
    K = assemble_matrix(V, BiharmonicForm(variant="hessian"))
    M = assemble_matrix(V, MassForm())

    # Simply-supported exact fundamental eigenvalue: (pi^2 + pi^2)^2 = 4 pi^4 ~= 389.636364
    evals_ss, _ = solve_eigenproblem(K, M, bc=SimplySupportedBC(V, 0.0), k=3)
    exact_ss = 4.0 * np.pi**4
    assert abs(evals_ss[0] - exact_ss) / exact_ss < (2e-2 if name == "FVS" else 2e-3)

    # Clamped unit square plate benchmark: lambda_1 ~= 1294.934 (omega = sqrt(lambda) ~= 35.985)
    evals_cl, _ = solve_eigenproblem(K, M, bc=ClampedBC(V, 0.0), k=2)
    assert abs(evals_cl[0] - 1294.934) / 1294.934 < (4e-2 if name == "FVS" else 5e-3)


def test_fvs_rejects_non_convex_quad():
    """Verify FVSQuad explicitly raises ValueError on a non-convex (dart) quadrilateral."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.25, 0.25], [0.0, 1.0]], dtype=np.float64)
    mesh = Mesh(points=pts, cells=np.array([[0, 1, 2, 3]], dtype=np.int64), cell_type="quad")
    el = create_element("FVS")
    with pytest.raises(ValueError, match="strictly convex"):
        V = FunctionSpace(mesh, el)
        assemble_matrix(V, MassForm())


@pytest.mark.parametrize("name", ("CurvedCQ24", "CurvedCQ28", "CurvedBSQ5", "CurvedBSQ4", "CurvedBSQ3"))
def test_curved_c1_quad_disk_continuity_and_biharmonic(name):
    """Verify BernadouCurvedMap + curved C1 quads on a disk: exact C1 continuity & clamped Biharmonic."""
    from fem import BernadouCurvedMap, CircleBoundary, compute_domain_measure

    mesh = gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True)
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=5, tag="outer")
    V = FunctionSpace(mesh, create_element(name), geometry_map=gmap)
    assert V.is_mixed

    # 1. Domain area should match pi to < 1e-4
    area_err = abs(compute_domain_measure(V, quad_order=10) - np.pi)
    assert area_err < 1e-4

    # 2. Exact C0 and C1 continuity across all interior edges (between curved boundary quads and interior quads)
    rng = np.random.default_rng(77)
    u_rand = rng.standard_normal(V.n_dofs)
    s = np.array([0.1, 0.35, 0.5, 0.65, 0.9], dtype=np.float64)
    int_edges = np.where(~mesh.is_boundary_edge)[0]
    for eid in int_edges:
        cp, cn = int(mesh.edge_to_cells[eid, 0]), int(mesh.edge_to_cells[eid, 1])
        lep, len_ = int(mesh.edge_local_idx[eid, 0]), int(mesh.edge_local_idx[eid, 1])
        flip = mesh.cell_edge_signs[cp, lep] != mesh.cell_edge_signs[cn, len_]
        rp = mesh.ref_cell.edge_map(lep, s)
        rn = mesh.ref_cell.edge_map(len_, (1.0 - s) if flip else s)
        gp = gmap.evaluate(mesh, rp, np.array([cp]))
        gn = gmap.evaluate(mesh, rn, np.array([cn]))
        grp_p, _ = V.cell_group_for(cp)
        grp_n, _ = V.cell_group_for(cn)
        bp = grp_p.element.pushforward(
            grp_p.element.tabulate(rp, max_deriv=1), gp, mesh, np.array([cp]), is_affine=False, geometry_map=gmap
        )
        bn = grp_n.element.pushforward(
            grp_n.element.tabulate(rn, max_deriv=1), gn, mesh, np.array([cn]), is_affine=False, geometry_map=gmap
        )
        up = np.einsum("i,qi->q", u_rand[V.cell_dofs_of(cp)], bp.values[0])
        un = np.einsum("i,qi->q", u_rand[V.cell_dofs_of(cn)], bn.values[0])
        gp_v = np.einsum("i,qia->qa", u_rand[V.cell_dofs_of(cp)], bp.grads[0])
        gn_v = np.einsum("i,qia->qa", u_rand[V.cell_dofs_of(cn)], bn.grads[0])
        assert np.max(np.abs(up - un)) < 1e-12
        assert np.max(np.abs(gp_v - gn_v)) < 1e-11

    # 3. Clamped Biharmonic on unit disk: u = (1 - r^2)^2, Delta^2 u = 64
    u_ex = lambda x, y: (1.0 - x**2 - y**2) ** 2
    A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(64.0))
    bc = ClampedBC(V, u_val=0.0, tag="outer")
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc))
    assert compute_errors(V, u_h, u_ex)["L2"] < 5e-4


@pytest.mark.parametrize("name", ("CurvedBSQ5", "CurvedBSQ4", "CurvedBSQ3"))
@pytest.mark.parametrize("geo_degree", (3, 5))
def test_curved_bsq_kronecker_and_internal_macro_c1(name, geo_degree):
    """Verify curved BSQ Kronecker duality (geo degree 3 & 5) and C1 continuity across internal macro grid lines."""
    from fem import BernadouCurvedMap, CircleBoundary

    mesh = gmsh_disk(radius=1.0, mesh_size=0.5, to_quads=True)
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=geo_degree, tag="outer")
    cid = int(gmap.curved_cell_ids[0])
    c_arr = np.array([cid], dtype=np.int64)
    el = create_element(name)
    layout = el.dof_layout
    n_dofs = el.n_dofs

    ref_verts = mesh.ref_cell.vertices
    g_v = gmap.evaluate(mesh, ref_verts, c_arr, compute_hess=True)
    b_v = el.pushforward(el.tabulate(ref_verts, max_deriv=2), g_v, mesh, c_arr, is_affine=False, geometry_map=gmap)

    D = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    row = 0
    for v in range(4):
        for dt in layout.vertex_dofs:
            if dt == "u":
                D[row] = b_v.values[0, v]
            elif dt == "ux":
                D[row] = b_v.grads[0, v, :, 0]
            elif dt == "uy":
                D[row] = b_v.grads[0, v, :, 1]
            elif dt == "uxx":
                D[row] = b_v.hess[0, v, :, 0, 0]
            elif dt == "uxy":
                D[row] = b_v.hess[0, v, :, 0, 1]
            elif dt == "uyy":
                D[row] = b_v.hess[0, v, :, 1, 1]
            row += 1

    ref_mids = np.array([0.5 * (ref_verts[a] + ref_verts[b]) for a, b in mesh.ref_cell.local_edges], dtype=np.float64)
    g_e = gmap.evaluate(mesh, ref_mids, c_arr, compute_hess=False)
    b_e = el.pushforward(el.tabulate(ref_mids, max_deriv=1), g_e, mesh, c_arr, is_affine=False, geometry_map=gmap)
    mid_normals = gmap.curved_edge_midpoint_normals(mesh.cell_to_edges[cid])
    for e in range(4):
        eid = int(mesh.cell_to_edges[cid, e])
        n_e = mid_normals[e] if gmap.curved_edge_mask[eid] else mesh.edge_normals[eid]
        D[row] = n_e[0] * b_e.grads[0, e, :, 0] + n_e[1] * b_e.grads[0, e, :, 1]
        row += 1

    ref_c = np.asarray(layout.cell_dof_ref_coords, dtype=np.float64)
    g_c = gmap.evaluate(mesh, ref_c, c_arr, compute_hess=False)
    b_c = el.pushforward(el.tabulate(ref_c, max_deriv=0), g_c, mesh, c_arr, is_affine=False, geometry_map=gmap)
    for k in range(len(layout.cell_dofs)):
        D[row] = b_c.values[0, k]
        row += 1

    assert row == n_dofs
    assert np.max(np.abs(D - np.eye(n_dofs))) < 1e-11

    if el.n_segs > 1:
        ts = np.linspace(0.05, 0.95, 9)
        sy = np.clip(np.floor(ts * el.n_segs).astype(np.int64), 0, el.n_segs - 1)
        for m in range(1, el.n_segs):
            pts_line = np.column_stack([np.full_like(ts, m / el.n_segs), ts])
            geom_l = gmap.evaluate(mesh, pts_line, c_arr, compute_hess=False)
            sl = (m - 1) * el.n_segs + sy
            sr = m * el.n_segs + sy
            bl = el.pushforward(
                el.tabulate(pts_line, max_deriv=1, subcell_ids=sl),
                geom_l,
                mesh,
                c_arr,
                is_affine=False,
                geometry_map=gmap,
            )
            br = el.pushforward(
                el.tabulate(pts_line, max_deriv=1, subcell_ids=sr),
                geom_l,
                mesh,
                c_arr,
                is_affine=False,
                geometry_map=gmap,
            )
            assert np.max(np.abs(bl.values - br.values)) < 1e-12
            assert np.max(np.abs(bl.grads - br.grads)) < 1e-11


@pytest.mark.parametrize(
    "name,min_l2_rate,min_h1_rate,min_h2_rate",
    [("CurvedBSQ5", 5.2, 4.3, 3.4), ("CurvedBSQ4", 4.5, 3.5, 2.5), ("CurvedBSQ3", 3.5, 2.5, 1.7)],
)
def test_curved_bsq_disk_biharmonic_convergence(name, min_l2_rate, min_h1_rate, min_h2_rate):
    """Verify optimal curved disk Biharmonic convergence rates for CurvedBSQ5, CurvedBSQ4, and CurvedBSQ3."""
    from fem import BernadouCurvedMap, CircleBoundary

    x, y = sp.symbols("x y")
    u_expr = (1 - x**2 - y**2) ** 2 * sp.cos(0.7 * x + 0.4 * y)
    ux, uy = sp.diff(u_expr, x), sp.diff(u_expr, y)
    uxx, uxy, uyy = sp.diff(ux, x), sp.diff(ux, y), sp.diff(uy, y)
    lap = uxx + uyy
    f_expr = sp.diff(lap, x, 2) + sp.diff(lap, y, 2)

    u_fn = sp.lambdify((x, y), u_expr, "numpy")
    grad_fn = lambda px, py: (sp.lambdify((x, y), ux, "numpy")(px, py), sp.lambdify((x, y), uy, "numpy")(px, py))
    fxx_fn = sp.lambdify((x, y), uxx, "numpy")
    fxy_fn = sp.lambdify((x, y), uxy, "numpy")
    fyy_fn = sp.lambdify((x, y), uyy, "numpy")

    def hess_fn(px, py):
        a = np.broadcast_to(np.asarray(fxx_fn(px, py), dtype=np.float64), np.shape(px))
        b = np.broadcast_to(np.asarray(fxy_fn(px, py), dtype=np.float64), np.shape(px))
        c = np.broadcast_to(np.asarray(fyy_fn(px, py), dtype=np.float64), np.shape(px))
        return np.stack([np.stack([a, b], axis=-1), np.stack([b, c], axis=-1)], axis=-2)

    f_fn = sp.lambdify((x, y), f_expr, "numpy")
    el = create_element(name)
    errs = []
    for h in (0.6, 0.3, 0.15):
        mesh = gmsh_disk(radius=1.0, mesh_size=h, to_quads=True)
        gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=5, tag="outer")
        V = FunctionSpace(mesh, el, geometry_map=gmap)
        A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(f_fn))
        bc = ClampedBC(V, u_val=0.0, tag="outer")
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        errs.append(compute_errors(V, u_h, u_fn, grad_exact=grad_fn, hess_exact=hess_fn, quad_order=16))

    r_l2 = float(np.log2(errs[1]["L2"] / errs[2]["L2"]))
    r_h1 = float(np.log2(errs[1]["H1_semi"] / errs[2]["H1_semi"]))
    r_h2 = float(np.log2(errs[1]["H2_semi"] / errs[2]["H2_semi"]))
    assert r_l2 > min_l2_rate, f"{name} L2 rate {r_l2:.2f} <= {min_l2_rate}"
    assert r_h1 > min_h1_rate, f"{name} H1 rate {r_h1:.2f} <= {min_h1_rate}"
    assert r_h2 > min_h2_rate, f"{name} H2 rate {r_h2:.2f} <= {min_h2_rate}"

    # Verify evaluate_at_points across interior straight cell & curved boundary cell
    pt_query = np.array([[0.05, 0.05], [0.85, 0.1]], dtype=np.float64)
    ev = evaluate_at_points(V, u_h, pt_query, max_deriv=1)
    assert np.max(np.abs(ev["values"] - u_fn(pt_query[:, 0], pt_query[:, 1]))) < 1e-5
