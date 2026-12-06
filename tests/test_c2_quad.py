"""Tests for C2-conforming (H3-conforming) quadrilateral and multi-patch finite elements.

Covers:
- BiquinticHermite ("BFSQ5", 36 DOFs, Q5) & FerreiraBittencourtQ6 ("FBQ6", 49 DOFs, Q6) on rectangles.
- C2Q60 (60 DOFs), C2Q72 (72 DOFs), and KaplVitrihQ9 ("KVQ9" / "C2Q88", 88 DOFs) on arbitrary convex bilinear quads.
- Exact polynomial reproduction up to 3rd derivatives, global C2 continuity across arbitrary shared edges,
  Taylor jets, H3_semi errors, d3 visualization, Poisson, and Biharmonic PDEs.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import sympy as sp

from fem import (
    BernadouCurvedMap,
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    DirichletBC,
    EllipseBoundary,
    FunctionSpace,
    NitscheDirichletBC,
    PoissonForm,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_at_points,
    evaluate_solution,
    list_elements,
    plot_basis_matplotlib,
    plot_basis_plotly,
    plot_solution_matplotlib,
    plot_solution_plotly,
    solve_linear,
)
from fem.mesh import Mesh, gmsh_disk, structured_rectangle_quad
from fem.reference.quadrature import get_quadrature
from fem.transforms.jets import eval_interior_delta_basis, physical_basis_taylor_jet
from tests.test_elements import _eval_poly_dofs_2d


def _skewed_quad_mesh(nx: int = 2, ny: int = 2, perturb: float = 0.22) -> Mesh:
    """Create a strictly convex non-parallelogram bilinear quad mesh on [0, 1]^2."""
    mesh = structured_rectangle_quad(nx, ny)
    pts = mesh.points.copy()
    hx = 1.0 / nx
    hy = 1.0 / ny
    for i, (px, py) in enumerate(pts):
        if 1e-12 < px < 1.0 - 1e-12 and 1e-12 < py < 1.0 - 1e-12:
            pts[i, 0] += perturb * hx * np.sin(2.0 * np.pi * py) * np.cos(np.pi * px)
            pts[i, 1] += perturb * hy * np.sin(2.0 * np.pi * px) * np.cos(np.pi * py)
    return Mesh(points=pts, cells=mesh.cells.copy(), cell_type="quad", boundary_facets=mesh.boundary_facets)


def _skewed_two_quad_mesh(rotate_second: int = 0) -> Mesh:
    """Two skewed non-parallelogram convex quads sharing one interior edge with optional vertex rotation."""
    pts = np.array(
        [[0.05, 0.10], [1.10, 0.00], [1.25, 1.15], [-0.10, 1.00], [2.30, 0.20], [2.15, 1.35]], dtype=np.float64
    )
    c1 = [1, 4, 5, 2]
    c1 = c1[rotate_second:] + c1[:rotate_second]
    return Mesh(points=pts, cells=np.array([[0, 1, 2, 3], c1], dtype=np.int64), cell_type="quad")


def _exact_trig_field():
    """Smooth analytic test function u(x,y) = sin(pi x) sin(pi y) and derivatives up to d3."""
    pi = np.pi
    u = lambda x, y: np.sin(pi * x) * np.sin(pi * y)
    ux = lambda x, y: pi * np.cos(pi * x) * np.sin(pi * y)
    uy = lambda x, y: pi * np.sin(pi * x) * np.cos(pi * y)
    uxx = lambda x, y: -(pi**2) * np.sin(pi * x) * np.sin(pi * y)
    uxy = lambda x, y: (pi**2) * np.cos(pi * x) * np.cos(pi * y)
    uyy = lambda x, y: -(pi**2) * np.sin(pi * x) * np.sin(pi * y)
    uxxx = lambda x, y: -(pi**3) * np.cos(pi * x) * np.sin(pi * y)
    uxxy = lambda x, y: -(pi**3) * np.sin(pi * x) * np.cos(pi * y)
    uxyy = lambda x, y: -(pi**3) * np.cos(pi * x) * np.sin(pi * y)
    uyyy = lambda x, y: -(pi**3) * np.sin(pi * x) * np.cos(pi * y)
    grad = lambda x, y: (ux(x, y), uy(x, y))
    hess = lambda x, y: np.stack(
        [np.stack([uxx(x, y), uxy(x, y)], axis=-1), np.stack([uxy(x, y), uyy(x, y)], axis=-1)], axis=-2
    )
    d3 = lambda x, y: (uxxx(x, y), uxxy(x, y), uxyy(x, y), uyyy(x, y))
    return u, grad, hess, d3


def test_c2_quad_metadata_aliases_and_validation():
    """Verify registry entries, aliases, quadrature weights, and rectangular-cell guard."""
    for name, n_dofs, deg in [
        ("BiquinticHermite", 36, 5),
        ("FBQ6", 49, 6),
        ("C2Q60", 60, 5),
        ("C2Q72", 72, 5),
        ("KVQ9", 88, 9),
        ("CurvedC2Q60", 60, 5),
        ("CurvedC2Q72", 72, 5),
        ("CurvedKVQ9", 88, 9),
    ]:
        assert name in list_elements()
        el = create_element(name)
        assert el.n_dofs == n_dofs
        assert el.degree == deg
        assert el.max_supported_deriv == 3
        assert el.reference_cell.name == "quad"
        qrule = get_quadrature("quad", el.default_quad_order, macro=el.is_macro, macro_mode=el.macro_mode)
        assert np.isclose(np.sum(qrule.weights), 1.0, atol=1e-14)

    # Aliases
    assert create_element("BFSQ5").name == "BiquinticHermite"
    assert create_element("C2Q88").name == "KVQ9"
    assert create_element("KaplVitrihQ9").name == "KVQ9"
    assert create_element("CurvedC2Q88").name == "CurvedKVQ9"
    assert create_element("CurvedKaplVitrihQ9").name == "CurvedKVQ9"

    # Cartesian-only elements must reject non-rectangular skewed quads
    skew = _skewed_two_quad_mesh()
    for rect_name in ("BiquinticHermite", "FBQ6"):
        V = FunctionSpace(skew, create_element(rect_name))
        with pytest.raises(ValueError, match="axis-aligned rectangular"):
            evaluate_solution(V, np.zeros(V.n_dofs), np.array([[0.5, 0.5]]), max_deriv=1)


@pytest.mark.parametrize("name,deg", [("BiquinticHermite", 5), ("FBQ6", 6)])
def test_c2_rect_exact_tensor_polynomial_reproduction_up_to_d3(name, deg):
    """BiquinticHermite (Q5) and FBQ6 (Q6) reproduce full Q_deg tensor polynomials up to 3rd derivatives."""
    mesh = structured_rectangle_quad(2, 2, x_bounds=(-0.3, 1.4), y_bounds=(0.1, 1.2))
    V = FunctionSpace(mesh, create_element(name))
    x, y = sp.symbols("x y")
    poly = (
        (x**deg) * (y**deg)
        - sp.Rational(2, 3) * (x ** (deg - 1)) * (y**2)
        + sp.Rational(1, 4) * x * (y ** (deg - 1))
        + sp.Rational(3, 5) * (x**3) * (y**2)
        - x
        + 2 * y
        + sp.Rational(1, 2)
    )
    u_dofs = _eval_poly_dofs_2d(poly, (x, y), V)
    ref_pts = np.array([[0.17, 0.29], [0.63, 0.41], [0.81, 0.77], [0.35, 0.88]], dtype=np.float64)
    ev = evaluate_solution(V, u_dofs, ref_pts, max_deriv=3)
    px, py = ev["phys_pts"][..., 0], ev["phys_pts"][..., 1]

    assert np.allclose(ev["values"], sp.lambdify((x, y), poly, "numpy")(px, py), atol=1e-11)
    assert np.allclose(ev["grads"][..., 0], sp.lambdify((x, y), poly.diff(x), "numpy")(px, py), atol=1e-10)
    assert np.allclose(ev["grads"][..., 1], sp.lambdify((x, y), poly.diff(y), "numpy")(px, py), atol=1e-10)
    assert np.allclose(ev["hess"][..., 0, 0], sp.lambdify((x, y), poly.diff(x, 2), "numpy")(px, py), atol=1e-9)
    assert np.allclose(ev["hess"][..., 0, 1], sp.lambdify((x, y), poly.diff(x, y), "numpy")(px, py), atol=1e-9)
    assert np.allclose(ev["hess"][..., 1, 1], sp.lambdify((x, y), poly.diff(y, 2), "numpy")(px, py), atol=1e-9)
    assert np.allclose(ev["d3"][..., 0, 0, 0], sp.lambdify((x, y), poly.diff(x, 3), "numpy")(px, py), atol=1e-8)
    assert np.allclose(ev["d3"][..., 0, 0, 1], sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")(px, py), atol=1e-8)
    assert np.allclose(ev["d3"][..., 0, 1, 1], sp.lambdify((x, y), poly.diff(x, 1, y, 2), "numpy")(px, py), atol=1e-8)
    assert np.allclose(ev["d3"][..., 1, 1, 1], sp.lambdify((x, y), poly.diff(y, 3), "numpy")(px, py), atol=1e-8)


@pytest.mark.parametrize("name,deg", [("C2Q60", 5), ("C2Q72", 5), ("KVQ9", 9)])
@pytest.mark.parametrize("rot", [0, 1, 2])
def test_c2_bilinear_quad_polynomial_reproduction_up_to_d3(name, deg, rot):
    """C2Q60 (P5), C2Q72 (P5), and KVQ9 (P9) reproduce P_deg exactly on skewed non-parallelogram quads."""
    mesh = _skewed_two_quad_mesh(rotate_second=rot)
    V = FunctionSpace(mesh, create_element(name))
    x, y = sp.symbols("x y")
    poly = (
        sum(((-1) ** k) * sp.Rational(1, k + 2) * (x ** (deg - k)) * (y**k) for k in range(deg + 1))
        + sp.Rational(1, 3) * (x - y) ** 4
        - 0.25 * x
        + 0.75
    )
    u_dofs = _eval_poly_dofs_2d(poly, (x, y), V)
    ref_pts = np.array([[0.19, 0.31], [0.73, 0.22], [0.47, 0.79]], dtype=np.float64)
    ev = evaluate_solution(V, u_dofs, ref_pts, max_deriv=3)
    px, py = ev["phys_pts"][..., 0], ev["phys_pts"][..., 1]

    tol_v = 1e-11 if deg <= 5 else 1e-10
    tol_g = 1e-10 if deg <= 5 else 1e-9
    tol_h = 1e-9 if deg <= 5 else 1e-8
    tol_d3 = 1e-8 if deg <= 5 else 1e-7
    assert np.allclose(ev["values"], sp.lambdify((x, y), poly, "numpy")(px, py), atol=tol_v)
    assert np.allclose(ev["grads"][..., 0], sp.lambdify((x, y), poly.diff(x), "numpy")(px, py), atol=tol_g)
    assert np.allclose(ev["grads"][..., 1], sp.lambdify((x, y), poly.diff(y), "numpy")(px, py), atol=tol_g)
    assert np.allclose(ev["hess"][..., 0, 0], sp.lambdify((x, y), poly.diff(x, 2), "numpy")(px, py), atol=tol_h)
    assert np.allclose(ev["hess"][..., 0, 1], sp.lambdify((x, y), poly.diff(x, y), "numpy")(px, py), atol=tol_h)
    assert np.allclose(ev["hess"][..., 1, 1], sp.lambdify((x, y), poly.diff(y, 2), "numpy")(px, py), atol=tol_h)
    assert np.allclose(ev["d3"][..., 0, 0, 0], sp.lambdify((x, y), poly.diff(x, 3), "numpy")(px, py), atol=tol_d3)
    assert np.allclose(ev["d3"][..., 0, 0, 1], sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")(px, py), atol=tol_d3)
    assert np.allclose(ev["d3"][..., 0, 1, 1], sp.lambdify((x, y), poly.diff(x, 1, y, 2), "numpy")(px, py), atol=tol_d3)
    assert np.allclose(ev["d3"][..., 1, 1, 1], sp.lambdify((x, y), poly.diff(y, 3), "numpy")(px, py), atol=tol_d3)


@pytest.mark.parametrize("name", ["BiquinticHermite", "FBQ6", "C2Q60", "C2Q72", "KVQ9"])
def test_c2_quad_interelement_continuity(name):
    """Random DOF vectors must match u, grad, and hess to machine precision across all interior edges."""
    if name in ("BiquinticHermite", "FBQ6"):
        mesh = structured_rectangle_quad(2, 2, x_bounds=(0.0, 1.3), y_bounds=(0.0, 0.9))
    else:
        mesh = _skewed_quad_mesh(2, 2, perturb=0.25)

    V = FunctionSpace(mesh, create_element(name))
    u_rand = np.random.default_rng(123).normal(size=V.n_dofs)
    s_vals = np.linspace(0.08, 0.92, 9)

    int_edges = np.where(~mesh.is_boundary_edge)[0]
    assert len(int_edges) >= 4
    max_d3_jump = 0.0
    for eid in int_edges:
        c0, c1 = int(mesh.edge_to_cells[eid, 0]), int(mesh.edge_to_cells[eid, 1])
        le0, le1 = int(mesh.edge_local_idx[eid, 0]), int(mesh.edge_local_idx[eid, 1])
        s_other = s_vals if mesh.cell_edge_signs[c0, le0] == mesh.cell_edge_signs[c1, le1] else (1.0 - s_vals)
        ev0 = evaluate_solution(V, u_rand, mesh.ref_cell.edge_map(le0, s_vals), max_deriv=3)
        ev1 = evaluate_solution(V, u_rand, mesh.ref_cell.edge_map(le1, s_other), max_deriv=3)

        assert np.allclose(ev0["phys_pts"][c0], ev1["phys_pts"][c1], atol=1e-12)
        assert np.allclose(ev0["values"][c0], ev1["values"][c1], atol=1e-11)
        assert np.allclose(ev0["grads"][c0], ev1["grads"][c1], atol=1e-10)
        assert np.allclose(ev0["hess"][c0], ev1["hess"][c1], atol=1e-9)
        max_d3_jump = max(max_d3_jump, float(np.max(np.abs(ev0["d3"][c0] - ev1["d3"][c1]))))
    # 3rd derivatives generically jump across element edges
    assert max_d3_jump > 1e-2


def test_c2_quad_unstructured_disk_continuity():
    """Verify exact C2 continuity on an unstructured multi-patch quadrilateral disk mesh."""
    disk_q = gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True)
    assert disk_q.cell_type == "quad"
    s_vals = np.linspace(0.1, 0.9, 7)
    int_edges = np.where(~disk_q.is_boundary_edge)[0]
    assert len(int_edges) > 5

    for name in ("C2Q60", "C2Q72", "KVQ9"):
        V = FunctionSpace(disk_q, create_element(name))
        u_rand = np.random.default_rng(77).normal(size=V.n_dofs)
        for eid in int_edges[:12]:
            c0, c1 = int(disk_q.edge_to_cells[eid, 0]), int(disk_q.edge_to_cells[eid, 1])
            le0, le1 = int(disk_q.edge_local_idx[eid, 0]), int(disk_q.edge_local_idx[eid, 1])
            s_other = s_vals if disk_q.cell_edge_signs[c0, le0] == disk_q.cell_edge_signs[c1, le1] else (1.0 - s_vals)
            ev0 = evaluate_solution(V, u_rand, disk_q.ref_cell.edge_map(le0, s_vals), max_deriv=2)
            ev1 = evaluate_solution(V, u_rand, disk_q.ref_cell.edge_map(le1, s_other), max_deriv=2)
            assert np.allclose(ev0["values"][c0], ev1["values"][c1], atol=1e-11)
            assert np.allclose(ev0["grads"][c0], ev1["grads"][c1], atol=1e-10)
            assert np.allclose(ev0["hess"][c0], ev1["hess"][c1], atol=1e-9)


@pytest.mark.parametrize("name", ["BiquinticHermite", "FBQ6", "C2Q60", "KVQ9"])
def test_c2_quad_evaluate_at_points_jets_and_viz_d3(name):
    """Verify point evaluation, order-3 Taylor jets, delta^(3) loads, H3_semi errors, and d3 viz."""
    mesh = structured_rectangle_quad(2, 2) if name in ("BiquinticHermite", "FBQ6") else _skewed_quad_mesh(2, 2)
    V = FunctionSpace(mesh, create_element(name))
    x, y = sp.symbols("x y")
    poly = x**4 - 2 * x**2 * y**2 + 3 * x * y**3 + y**3 - x + 0.5
    u_h = _eval_poly_dofs_2d(poly, (x, y), V)

    pts_phys = np.array([[0.27, 0.31], [0.73, 0.68]], dtype=np.float64)
    ev_pts = evaluate_at_points(V, u_h, pts_phys, max_deriv=3)
    assert "d3" in ev_pts and ev_pts["d3"].shape == (2, 2, 2, 2)
    ex_xxx = sp.lambdify((x, y), poly.diff(x, 3), "numpy")(pts_phys[:, 0], pts_phys[:, 1])
    ex_xxy = sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")(pts_phys[:, 0], pts_phys[:, 1])
    assert np.allclose(ev_pts["d3"][:, 0, 0, 0], ex_xxx, atol=1e-8)
    assert np.allclose(ev_pts["d3"][:, 0, 0, 1], ex_xxy, atol=1e-8)

    # Taylor jet order 3 & distributional delta^(3)
    cid, ref_pt = V.locate_point(pts_phys[0])[0]
    C_phys, spec = physical_basis_taylor_jet(
        V.element, mesh, cid, ref_pt, order=3, is_affine=False, geometry_map=V.geometry_map
    )
    jet_d3 = C_phys[:, spec.exp_to_idx[(3, 0)]] * 6.0
    assert np.isclose(float(np.dot(u_h[V.cell_dofs_of(cid)], jet_d3)), float(ex_xxx[0]), atol=1e-8)

    vals_pt, pt_dofs = eval_interior_delta_basis(V, cid, ref_pt, "multi_index", 3, multi_index=(3, 0))
    assert np.isclose(float(np.dot(u_h[pt_dofs], vals_pt)), -float(ex_xxx[0]), atol=1e-8)

    # H3_semi error on exact degree-4 polynomial
    u_fn = sp.lambdify((x, y), poly, "numpy")
    xxx_fn = sp.lambdify((x, y), poly.diff(x, 3), "numpy")
    xxy_fn = sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")
    xyy_fn = sp.lambdify((x, y), poly.diff(x, 1, y, 2), "numpy")
    yyy_fn = sp.lambdify((x, y), poly.diff(y, 3), "numpy")
    errs = compute_errors(
        V, u_h, u_fn, d3_exact=lambda xx, yy: (xxx_fn(xx, yy), xxy_fn(xx, yy), xyy_fn(xx, yy), yyy_fn(xx, yy))
    )
    assert errs["L2"] < 1e-11
    assert errs["H3_semi"] < 1e-7

    # 3rd-derivative Matplotlib & Plotly visualization
    pfig = plot_solution_plotly(V, u_h, subdivisions=3, component="grad_lap_norm")
    assert len(pfig.data) == 1
    mfig = plot_solution_matplotlib(V, u_h, subdivisions=3, kind="3d", component="dxxx")
    plt.close(mfig)
    if name in ("BiquinticHermite", "C2Q60"):
        bm = plot_basis_matplotlib(name, basis_indices=[0], subdivisions=3, cols=1, component="dxxx")
        plt.close(bm)
        bp = plot_basis_plotly(name, basis_indices=[0], subdivisions=3, cols=1, component="dxxx")
        assert len(bp.data) >= 2


@pytest.mark.parametrize(
    "name,skewed,tol",
    [
        ("BiquinticHermite", False, 2e-6),
        ("FBQ6", False, 1e-7),
        ("C2Q60", True, 5e-6),
        ("C2Q72", True, 5e-6),
        ("KVQ9", True, 1e-7),
    ],
)
def test_c2_quad_poisson_and_biharmonic_solves(name, skewed, tol):
    """Verify 2nd-order Poisson and 4th-order Biharmonic (simply supported + clamped) solves."""
    u_ex, grad_ex, hess_ex, d3_ex = _exact_trig_field()
    f_pois = lambda x, y: 2.0 * (np.pi**2) * u_ex(x, y)
    mesh = _skewed_quad_mesh(3, 3, perturb=0.18) if skewed else structured_rectangle_quad(3, 3)
    V = FunctionSpace(mesh, create_element(name))

    # 1. Poisson (strong + Nitsche)
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_pois))
    A_s, b_s = DirichletBC(V, 0.0, method="strong").apply(A, b)
    u_s = solve_linear(A_s, b_s)
    errs_s = compute_errors(V, u_s, u_ex, grad_exact=grad_ex, hess_exact=hess_ex, d3_exact=d3_ex)
    assert errs_s["L2"] < tol

    A_n, b_n = NitscheDirichletBC(V, 0.0).apply(A, b)
    u_n = solve_linear(A_n, b_n)
    assert compute_errors(V, u_n, u_ex)["L2"] < 2.0 * tol

    # 2. Simply supported Biharmonic: u = sin(pi x) sin(pi y), Delta^2 u = 4 pi^4 u
    f_ss = lambda x, y: 4.0 * (np.pi**4) * u_ex(x, y)
    Ab, bb = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_ss))
    bc_ss = SimplySupportedBC(V, 0.0)
    u_ss = bc_ss.recover(solve_linear(*bc_ss.apply(Ab, bb)))
    assert compute_errors(V, u_ss, u_ex, grad_exact=grad_ex)["L2"] < 5.0 * tol

    # 3. Clamped Biharmonic: u = (sin(pi x) sin(pi y))^2
    sx, sy = sp.symbols("x y")
    u_sym = (sp.sin(sp.pi * sx) ** 2) * (sp.sin(sp.pi * sy) ** 2)
    lap = lambda z: z.diff(sx, 2) + z.diff(sy, 2)
    u_cl = sp.lambdify((sx, sy), u_sym, "numpy")
    f_cl = sp.lambdify((sx, sy), lap(lap(u_sym)), "numpy")
    Ac, bc_v = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_cl))
    bc_cl = ClampedBC(V, 0.0)
    u_cl_h = bc_cl.recover(solve_linear(*bc_cl.apply(Ac, bc_v)))
    assert compute_errors(V, u_cl_h, u_cl)["L2"] < 50.0 * tol


def test_c2_quad_optimal_convergence_rates():
    """Verify optimal O(h^6) L2 and O(h^3) H3 convergence on Cartesian & skewed quad meshes."""
    u_ex, grad_ex, hess_ex, d3_ex = _exact_trig_field()
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * u_ex(x, y)

    for name, skewed in [("BiquinticHermite", False), ("C2Q60", True)]:

        def _solve_h(h: float, el_name=name, is_skew=skewed) -> dict[str, float]:
            n = int(round(1.0 / h))
            mesh = _skewed_quad_mesh(n, n, perturb=0.15) if is_skew else structured_rectangle_quad(n, n)
            V = FunctionSpace(mesh, create_element(el_name))
            A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
            bc = DirichletBC(V, 0.0, method="strong")
            u_h = bc.recover(solve_linear(*bc.apply(A, b)))
            return compute_errors(V, u_h, u_ex, grad_exact=grad_ex, hess_exact=hess_ex, d3_exact=d3_ex)

        study = convergence_study([0.5, 0.25, 0.125], _solve_h)
        # Degree-5 C2 quads: optimal rates L2 ~ 6, H1 ~ 5, H2 ~ 4, H3 ~ 3
        assert study["rates"]["L2"][-1] > 5.4
        assert study["rates"]["H1_semi"][-1] > 4.4
        assert study["rates"]["H2_semi"][-1] > 3.5
        assert study["rates"]["H3_semi"][-1] > 2.5


def test_curved_quad_bernadou_d3_and_c2_continuity():
    """Verify BernadouCurvedMap._eval_quad D3_F and exact straight-to-curved C2 continuity on a disk."""
    disk = gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True)
    gmap = BernadouCurvedMap(disk, CircleBoundary(1.0), degree=5, tag="outer")

    # 1. Exact D3_F finite-difference check on a curved boundary quad
    c_cv = int(gmap.curved_cell_ids[0])
    ref0 = np.array([[0.37, 0.43]], dtype=np.float64)
    gd0 = gmap.evaluate(disk, ref0, np.array([c_cv]), compute_hess=True, compute_d3=True)
    assert gd0.D3_F is not None
    eps = 1e-6
    for ax in (0, 1):
        d = np.zeros((1, 2), dtype=np.float64)
        d[0, ax] = eps
        gp = gmap.evaluate(disk, ref0 + d, np.array([c_cv]), compute_hess=True)
        gm = gmap.evaluate(disk, ref0 - d, np.array([c_cv]), compute_hess=True)
        assert np.max(np.abs(gd0.D3_F[..., ax] - (gp.H_F - gm.H_F) / (2.0 * eps))) < 1e-8

    # 2. Exact C0, C1, C2 continuity across straight-to-curved and curved-to-curved interior edges
    s_vals = np.linspace(0.08, 0.92, 9)
    int_edges = np.where(~disk.is_boundary_edge)[0]
    for name in ("CurvedC2Q60", "CurvedC2Q72", "CurvedKVQ9"):
        V = FunctionSpace(disk, create_element(name), geometry_map=gmap)
        assert V.is_mixed
        u_rand = np.random.default_rng(99).normal(size=V.n_dofs)
        checked_mixed = 0
        for eid in int_edges:
            c0, c1 = int(disk.edge_to_cells[eid, 0]), int(disk.edge_to_cells[eid, 1])
            g0, loc0 = V.cell_group_for(c0)
            g1, loc1 = V.cell_group_for(c1)
            if g0.element.name != g1.element.name:
                checked_mixed += 1
            le0, le1 = int(disk.edge_local_idx[eid, 0]), int(disk.edge_local_idx[eid, 1])
            s_other = s_vals if disk.cell_edge_signs[c0, le0] == disk.cell_edge_signs[c1, le1] else (1.0 - s_vals)
            r0 = disk.ref_cell.edge_map(le0, s_vals)
            r1 = disk.ref_cell.edge_map(le1, s_other)
            gm0 = gmap.evaluate(disk, r0, np.array([c0]), compute_hess=True)
            gm1 = gmap.evaluate(disk, r1, np.array([c1]), compute_hess=True)
            b0 = g0.element.pushforward(
                g0.element.tabulate(r0, max_deriv=2), gm0, disk, np.array([c0]), is_affine=False, geometry_map=gmap
            )
            b1 = g1.element.pushforward(
                g1.element.tabulate(r1, max_deriv=2), gm1, disk, np.array([c1]), is_affine=False, geometry_map=gmap
            )
            u0_loc = u_rand[g0.cell_dofs[loc0]]
            u1_loc = u_rand[g1.cell_dofs[loc1]]
            assert (
                np.max(np.abs(np.einsum("i,qi->q", u0_loc, b0.values[0]) - np.einsum("i,qi->q", u1_loc, b1.values[0])))
                < 1e-11
            )
            assert (
                np.max(
                    np.abs(np.einsum("i,qia->qa", u0_loc, b0.grads[0]) - np.einsum("i,qia->qa", u1_loc, b1.grads[0]))
                )
                < 1e-10
            )
            assert (
                np.max(
                    np.abs(np.einsum("i,qiab->qab", u0_loc, b0.hess[0]) - np.einsum("i,qiab->qab", u1_loc, b1.hess[0]))
                )
                < 1e-9
            )
        assert checked_mixed > 0


@pytest.mark.parametrize("name", ["CurvedC2Q60", "CurvedC2Q72", "CurvedKVQ7", "CurvedKVQ9"])
def test_curved_c2_quad_disk_poisson_and_biharmonic(name):
    """Solve Poisson and Clamped Biharmonic on a curved unit disk and verify order-3 curved Taylor jets."""
    disk = gmsh_disk(radius=1.0, mesh_size=0.42, to_quads=True)
    gmap = BernadouCurvedMap(disk, CircleBoundary(1.0), degree=5, tag="outer")
    V = FunctionSpace(disk, create_element(name), geometry_map=gmap)
    assert V.is_mixed

    # 1. Poisson: -Delta u = 1, u = 0 on circle -> u = (1 - r^2) / 4
    u_p = lambda x, y: 0.25 * (1.0 - x**2 - y**2)
    Ap, bp = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
    bc_p = DirichletBC(V, 0.0, tag="outer", method="strong")
    uh_p = bc_p.recover(solve_linear(*bc_p.apply(Ap, bp), preconditioner="jacobi"))
    assert compute_errors(V, uh_p, u_p)["L2"] < 5e-7

    # 2. Clamped Biharmonic: Delta^2 u = 64, u = dn u = 0 -> u = (1 - r^2)^2
    u_b = lambda x, y: (1.0 - x**2 - y**2) ** 2
    Ab, bb = assemble_system(V, BiharmonicForm(), SourceLinearForm(64.0))
    bc_b = ClampedBC(V, 0.0, tag="outer")
    uh_b = bc_b.recover(solve_linear(*bc_b.apply(Ab, bb), preconditioner="jacobi"))
    assert compute_errors(V, uh_b, u_b)["L2"] < 1e-6

    # Verify curved Taylor jet order 3 on a curved boundary quad cell
    cid_c = int(gmap.curved_cell_ids[0])
    ref_pt = np.array([0.4, 0.5], dtype=np.float64)
    C_jet, spec = physical_basis_taylor_jet(V.element, disk, cid_c, ref_pt, order=3, is_affine=False, geometry_map=gmap)
    grp_c, loc_c = V.cell_group_for(cid_c)
    jet_xxx = 6.0 * float(np.dot(uh_b[grp_c.cell_dofs[loc_c]], C_jet[:, spec.exp_to_idx[(3, 0)]]))
    px, _ = gmap.evaluate(disk, ref_pt[None, :], np.array([cid_c])).phys_pts[0, 0]
    # d^3/dx^3 (1 - x^2 - y^2)^2 = 24 x
    exact_xxx = 24.0 * px
    assert np.isclose(jet_xxx, exact_xxx, atol=5e-4)


def test_curved_c2_quad_ellipse_biharmonic():
    """Verify CurvedC2Q60 on a non-circular curved ellipse for Clamped Biharmonic."""
    rx, ry = 1.25, 0.85
    # Build a clean quad ellipse mesh with no degenerate 180-degree double-boundary quads
    disk = gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True)
    pts = disk.points.copy()
    pts[:, 0] *= rx
    pts[:, 1] *= ry
    ell = Mesh(pts, disk.cells, disk.cell_type, boundary_facets=disk.boundary_facets)
    gmap = BernadouCurvedMap(ell, EllipseBoundary(rx, ry), degree=5, tag="outer")
    V = FunctionSpace(ell, create_element("CurvedC2Q60"), geometry_map=gmap)

    sx, sy = sp.symbols("x y")
    u_sym = (1 - (sx / rx) ** 2 - (sy / ry) ** 2) ** 2
    lap = lambda z: z.diff(sx, 2) + z.diff(sy, 2)
    f_sym = sp.expand(lap(lap(u_sym)))
    u_fn = sp.lambdify((sx, sy), u_sym, "numpy")
    f_fn = sp.lambdify((sx, sy), f_sym, "numpy")

    A, b = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_fn))
    bc = ClampedBC(V, 0.0, tag="outer")
    uh = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
    assert compute_errors(V, uh, u_fn)["L2"] < 5e-7


def test_c2fvs_macro_continuity_p7_reproduction_and_jets():
    """Verify C2FVS (65-DOF septic macro-quad) C2 continuity (edges + internal diagonals), P7 reproduction, and jets."""
    from fem import FVSDiagonalMap

    el = create_element("C2FVS")
    assert el.n_dofs == 65
    assert el.degree == 7
    assert el.max_supported_deriv == 3
    assert el.is_macro and el.macro_mode == "quad_diag"

    # Perturbed non-rectangular quad mesh + unstructured Gmsh quad disk
    for mesh in (_skewed_quad_mesh(3, 3, perturb=0.18), gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True)):
        V = FunctionSpace(mesh, el)
        assert isinstance(V.geometry_map, FVSDiagonalMap)
        rng = np.random.default_rng(71)
        u_rand = rng.standard_normal(V.n_dofs)

        # 1. Inter-element C0, C1, C2 continuity across all interior edges
        s_vals = np.linspace(0.08, 0.92, 7)
        for eid in np.where(~mesh.is_boundary_edge)[0]:
            c0, c1 = int(mesh.edge_to_cells[eid, 0]), int(mesh.edge_to_cells[eid, 1])
            le0, le1 = int(mesh.edge_local_idx[eid, 0]), int(mesh.edge_local_idx[eid, 1])
            s_other = s_vals if mesh.cell_edge_signs[c0, le0] == mesh.cell_edge_signs[c1, le1] else (1.0 - s_vals)
            r0 = mesh.ref_cell.edge_map(le0, s_vals)
            r1 = mesh.ref_cell.edge_map(le1, s_other)
            sub0 = np.full(len(s_vals), le0, dtype=np.int64)
            sub1 = np.full(len(s_vals), le1, dtype=np.int64)
            gm0 = V.geometry_map.evaluate(mesh, r0, np.array([c0]), subcell_ids=sub0)
            gm1 = V.geometry_map.evaluate(mesh, r1, np.array([c1]), subcell_ids=sub1)
            b0 = el.pushforward(el.tabulate(r0, max_deriv=2, subcell_ids=sub0), gm0, mesh, np.array([c0]))
            b1 = el.pushforward(el.tabulate(r1, max_deriv=2, subcell_ids=sub1), gm1, mesh, np.array([c1]))
            u0, u1 = u_rand[V.cell_dofs[c0]], u_rand[V.cell_dofs[c1]]
            assert (
                np.max(np.abs(np.einsum("i,qi->q", u0, b0.values[0]) - np.einsum("i,qi->q", u1, b1.values[0]))) < 1e-11
            )
            assert (
                np.max(np.abs(np.einsum("i,qia->qa", u0, b0.grads[0]) - np.einsum("i,qia->qa", u1, b1.grads[0])))
                < 1e-10
            )
            assert (
                np.max(np.abs(np.einsum("i,qiab->qab", u0, b0.hess[0]) - np.einsum("i,qiab->qab", u1, b1.hess[0])))
                < 1e-8
            )

        # 2. Internal diagonal C0, C1, C2 continuity across all 4 half-diagonals
        t_diag = np.linspace(0.12, 0.88, 5)
        diag_pairs = (
            (0, 3, np.column_stack([0.5 * (1.0 - t_diag), 0.5 * (1.0 - t_diag)])),
            (1, 0, np.column_stack([0.5 * (1.0 + t_diag), 0.5 * (1.0 - t_diag)])),
            (2, 1, np.column_stack([0.5 * (1.0 + t_diag), 0.5 * (1.0 + t_diag)])),
            (3, 2, np.column_stack([0.5 * (1.0 - t_diag), 0.5 * (1.0 + t_diag)])),
        )
        for cid in range(min(mesh.n_cells, 6)):
            ul = u_rand[V.cell_dofs[cid]]
            for ma, mb, r_pts in diag_pairs:
                sa = np.full(len(t_diag), ma, dtype=np.int64)
                sb = np.full(len(t_diag), mb, dtype=np.int64)
                gma = V.geometry_map.evaluate(mesh, r_pts, np.array([cid]), subcell_ids=sa)
                gmb = V.geometry_map.evaluate(mesh, r_pts, np.array([cid]), subcell_ids=sb)
                ba = el.pushforward(el.tabulate(r_pts, max_deriv=2, subcell_ids=sa), gma, mesh, np.array([cid]))
                bb = el.pushforward(el.tabulate(r_pts, max_deriv=2, subcell_ids=sb), gmb, mesh, np.array([cid]))
                assert (
                    np.max(np.abs(np.einsum("i,qi->q", ul, ba.values[0]) - np.einsum("i,qi->q", ul, bb.values[0])))
                    < 1e-12
                )
                assert (
                    np.max(np.abs(np.einsum("i,qia->qa", ul, ba.grads[0]) - np.einsum("i,qia->qa", ul, bb.grads[0])))
                    < 1e-10
                )
                assert (
                    np.max(np.abs(np.einsum("i,qiab->qab", ul, ba.hess[0]) - np.einsum("i,qiab->qab", ul, bb.hess[0])))
                    < 1e-9
                )

    # 3. Exact P7 polynomial reproduction (L2, H1, H2, H3) + order-3 Taylor jet on perturbed mesh
    mesh = _skewed_quad_mesh(2, 2, perturb=0.20)
    V = FunctionSpace(mesh, el)
    sx, sy = sp.symbols("x y")
    p7 = sx**7 - 2 * sx**5 * sy**2 + 3 * sx**2 * sy**5 - sy**7 + sx**3 * sy - 2 * sy + 1
    u_ex = _eval_poly_dofs_2d(p7, (sx, sy), V)
    p7_fn = sp.lambdify((sx, sy), p7, "numpy")
    gx = sp.lambdify((sx, sy), p7.diff(sx), "numpy")
    gy = sp.lambdify((sx, sy), p7.diff(sy), "numpy")
    hxx = sp.lambdify((sx, sy), p7.diff(sx, 2), "numpy")
    hxy = sp.lambdify((sx, sy), p7.diff(sx, sy), "numpy")
    hyy = sp.lambdify((sx, sy), p7.diff(sy, 2), "numpy")
    dxxx = sp.lambdify((sx, sy), p7.diff(sx, 3), "numpy")
    dxxy = sp.lambdify((sx, sy), p7.diff(sx, 2, sy, 1), "numpy")
    dxyy = sp.lambdify((sx, sy), p7.diff(sx, 1, sy, 2), "numpy")
    dyyy = sp.lambdify((sx, sy), p7.diff(sy, 3), "numpy")
    g_fn = lambda x, y: (gx(x, y), gy(x, y))
    h_fn = lambda x, y: np.stack(
        [np.stack([hxx(x, y), hxy(x, y)], axis=-1), np.stack([hxy(x, y), hyy(x, y)], axis=-1)], axis=-2
    )
    d3_fn = lambda x, y: (dxxx(x, y), dxxy(x, y), dxyy(x, y), dyyy(x, y))
    errs = compute_errors(V, u_ex, p7_fn, grad_exact=g_fn, hess_exact=h_fn, d3_exact=d3_fn)
    assert errs["L2"] < 1e-12
    assert errs["H1_semi"] < 1e-11
    assert errs["H2_semi"] < 1e-10
    assert errs["H3_semi"] < 1e-8

    ref_pt = np.array([0.62, 0.25], dtype=np.float64)
    C_jet, spec = physical_basis_taylor_jet(el, mesh, 1, ref_pt, order=3, is_affine=False, geometry_map=V.geometry_map)
    px, py = V.geometry_map.evaluate(mesh, ref_pt[None, :], np.array([1])).phys_pts[0, 0]
    jet_xxy = 2.0 * float(np.dot(u_ex[V.cell_dofs[1]], C_jet[:, spec.exp_to_idx[(2, 1)]]))
    ex_xxy = float(p7.diff(sx, 2, sy, 1).subs({sx: px, sy: py}))
    assert np.isclose(jet_xxy, ex_xxy, atol=1e-9)


def test_c2fvs_poisson_and_biharmonic_convergence():
    """Verify C2FVS on Poisson and Clamped Biharmonic with optimal P7 convergence rates."""
    el = create_element("C2FVS")
    sx, sy = sp.symbols("x y")
    lap = lambda z: z.diff(sx, 2) + z.diff(sy, 2)

    # 1. Poisson on perturbed 3x3 mesh
    mesh = _skewed_quad_mesh(3, 3, perturb=0.15)
    V = FunctionSpace(mesh, el)

    u_p = sp.sin(sp.pi * sx) * sp.sin(sp.pi * sy)
    Ap, bp = assemble_system(V, PoissonForm(), SourceLinearForm(sp.lambdify((sx, sy), -lap(u_p), "numpy")))
    bc_p = DirichletBC(V, 0.0, method="strong")
    uh_p = bc_p.recover(solve_linear(*bc_p.apply(Ap, bp), preconditioner="jacobi"))
    assert compute_errors(V, uh_p, sp.lambdify((sx, sy), u_p, "numpy"))["L2"] < 1e-7

    # 2. Clamped Biharmonic optimal P7 convergence (L2 ~ 8, H1 ~ 7, H2 ~ 6, H3 ~ 5)
    u_b = (sp.sin(sp.pi * sx) * sp.sin(sp.pi * sy)) ** 2
    f_b = sp.expand(lap(lap(u_b)))
    u_fn = sp.lambdify((sx, sy), u_b, "numpy")
    f_fn = sp.lambdify((sx, sy), f_b, "numpy")
    gx = sp.lambdify((sx, sy), u_b.diff(sx), "numpy")
    gy = sp.lambdify((sx, sy), u_b.diff(sy), "numpy")
    hxx = sp.lambdify((sx, sy), u_b.diff(sx, 2), "numpy")
    hxy = sp.lambdify((sx, sy), u_b.diff(sx, sy), "numpy")
    hyy = sp.lambdify((sx, sy), u_b.diff(sy, 2), "numpy")
    dxxx = sp.lambdify((sx, sy), u_b.diff(sx, 3), "numpy")
    dxxy = sp.lambdify((sx, sy), u_b.diff(sx, 2, sy, 1), "numpy")
    dxyy = sp.lambdify((sx, sy), u_b.diff(sx, 1, sy, 2), "numpy")
    dyyy = sp.lambdify((sx, sy), u_b.diff(sy, 3), "numpy")
    g_fn = lambda x, y: (gx(x, y), gy(x, y))
    h_fn = lambda x, y: np.stack(
        [np.stack([hxx(x, y), hxy(x, y)], axis=-1), np.stack([hxy(x, y), hyy(x, y)], axis=-1)], axis=-2
    )
    d3_fn = lambda x, y: (dxxx(x, y), dxxy(x, y), dxyy(x, y), dyyy(x, y))

    def _solve_h(h):
        n = int(round(1.0 / h))
        mh = _skewed_quad_mesh(n, n, perturb=0.15)
        Vh = FunctionSpace(mh, el)
        Ab, bb = assemble_system(Vh, BiharmonicForm(), SourceLinearForm(f_fn))
        bcb = ClampedBC(Vh, 0.0)
        uh = bcb.recover(solve_linear(*bcb.apply(Ab, bb)))
        return compute_errors(Vh, uh, u_fn, grad_exact=g_fn, hess_exact=h_fn, d3_exact=d3_fn)

    study = convergence_study([1.0 / 3.0, 1.0 / 6.0], _solve_h)
    assert study["rates"]["L2"][-1] > 7.5
    assert study["rates"]["H1_semi"][-1] > 6.5
    assert study["rates"]["H2_semi"][-1] > 5.5
    assert study["rates"]["H3_semi"][-1] > 4.5


def test_kvq7_and_curved_kvq7_macro_continuity_p7_and_jets():
    """Verify KVQ7 and CurvedKVQ7 (133-DOF 2x2 C2 B-spline macro-quads) continuity, P7 reproduction, and curved jets."""
    el_st = create_element("KVQ7")
    el_cv = create_element("CurvedKVQ7")
    assert el_st.n_dofs == 133 and el_cv.n_dofs == 133
    assert el_st.degree == 7 and el_cv.degree == 7
    assert el_st.is_macro and el_st.macro_mode == "quad_grid_2"
    assert el_cv.is_macro and el_cv.macro_mode == "quad_grid_2"
    assert el_cv.straight_companion is type(el_st)
    assert create_element("C2BSQ7").name == "KVQ7"
    assert create_element("CurvedC2BSQ7").name == "CurvedKVQ7"

    # 1. Straight KVQ7 on skewed 2x2 quad mesh: internal grid C2, inter-element C2, exact P7 reproduction, order-3 jet
    mesh = _skewed_quad_mesh(2, 2, perturb=0.18)
    V = FunctionSpace(mesh, el_st)
    rng = np.random.default_rng(17)
    u_rand = rng.standard_normal(V.n_dofs)
    ts = np.linspace(0.08, 0.92, 9)

    for cid in range(mesh.n_cells):
        ul = u_rand[V.cell_dofs[cid]]
        for pts, s0, s1 in (
            (np.column_stack([np.full_like(ts, 0.5), ts]), np.where(ts < 0.5, 0, 1), np.where(ts < 0.5, 2, 3)),
            (np.column_stack([ts, np.full_like(ts, 0.5)]), np.where(ts < 0.5, 0, 2), np.where(ts < 0.5, 1, 3)),
        ):
            gm = V.geometry_map.evaluate(mesh, pts, np.array([cid]), compute_hess=True)
            b0 = el_st.pushforward(el_st.tabulate(pts, max_deriv=2, subcell_ids=s0), gm, mesh, np.array([cid]))
            b1 = el_st.pushforward(el_st.tabulate(pts, max_deriv=2, subcell_ids=s1), gm, mesh, np.array([cid]))
            assert (
                np.max(np.abs(np.einsum("i,qi->q", ul, b0.values[0]) - np.einsum("i,qi->q", ul, b1.values[0]))) < 1e-12
            )
            assert (
                np.max(np.abs(np.einsum("i,qia->qa", ul, b0.grads[0]) - np.einsum("i,qia->qa", ul, b1.grads[0])))
                < 1e-11
            )
            assert (
                np.max(np.abs(np.einsum("i,qiab->qab", ul, b0.hess[0]) - np.einsum("i,qiab->qab", ul, b1.hess[0])))
                < 1e-9
            )

    for eid in np.where(~mesh.is_boundary_edge)[0]:
        c0, c1 = int(mesh.edge_to_cells[eid, 0]), int(mesh.edge_to_cells[eid, 1])
        le0, le1 = int(mesh.edge_local_idx[eid, 0]), int(mesh.edge_local_idx[eid, 1])
        s_o = ts if mesh.cell_edge_signs[c0, le0] == mesh.cell_edge_signs[c1, le1] else (1.0 - ts)
        r0, r1 = mesh.ref_cell.edge_map(le0, ts), mesh.ref_cell.edge_map(le1, s_o)
        gm0 = V.geometry_map.evaluate(mesh, r0, np.array([c0]), compute_hess=True)
        gm1 = V.geometry_map.evaluate(mesh, r1, np.array([c1]), compute_hess=True)
        b0 = el_st.pushforward(el_st.tabulate(r0, max_deriv=2), gm0, mesh, np.array([c0]))
        b1 = el_st.pushforward(el_st.tabulate(r1, max_deriv=2), gm1, mesh, np.array([c1]))
        u0, u1 = u_rand[V.cell_dofs[c0]], u_rand[V.cell_dofs[c1]]
        assert np.max(np.abs(np.einsum("i,qi->q", u0, b0.values[0]) - np.einsum("i,qi->q", u1, b1.values[0]))) < 1e-12
        assert np.max(np.abs(np.einsum("i,qia->qa", u0, b0.grads[0]) - np.einsum("i,qia->qa", u1, b1.grads[0]))) < 1e-11
        assert (
            np.max(np.abs(np.einsum("i,qiab->qab", u0, b0.hess[0]) - np.einsum("i,qiab->qab", u1, b1.hess[0]))) < 1e-10
        )

    sx, sy = sp.symbols("x y")
    p7 = sx**7 - 2 * sx**5 * sy**2 + 3 * sx**2 * sy**5 - sy**7 + sx**3 * sy - 2 * sy + 1
    u_p7 = _eval_poly_dofs_2d(p7, (sx, sy), V)
    p7_fn = sp.lambdify((sx, sy), p7, "numpy")
    d3_fn = lambda x, y: tuple(sp.lambdify((sx, sy), p7.diff(sx, 3 - k, sy, k), "numpy")(x, y) for k in range(4))
    errs = compute_errors(V, u_p7, p7_fn, d3_exact=d3_fn)
    assert errs["L2"] < 1e-13
    assert errs["H3_semi"] < 1e-9

    ref_pt = np.array([0.62, 0.25], dtype=np.float64)
    C_jet, spec = physical_basis_taylor_jet(
        el_st, mesh, 1, ref_pt, order=3, is_affine=False, geometry_map=V.geometry_map
    )
    px, py = V.geometry_map.evaluate(mesh, ref_pt[None, :], np.array([1])).phys_pts[0, 0]
    jet_xxy = 2.0 * float(np.dot(u_p7[V.cell_dofs[1]], C_jet[:, spec.exp_to_idx[(2, 1)]]))
    assert np.isclose(jet_xxy, float(p7.diff(sx, 2, sy, 1).subs({sx: px, sy: py})), atol=1e-9)

    # 2. CurvedKVQ7 on curved unit disk: straight-to-curved & curved-to-curved C2 continuity + internal grid C2
    disk = gmsh_disk(radius=1.0, mesh_size=0.45, to_quads=True)
    gmap = BernadouCurvedMap(disk, CircleBoundary(1.0), degree=5, tag="outer")
    Vc = FunctionSpace(disk, el_cv, geometry_map=gmap)
    assert Vc.is_mixed
    uc_rand = rng.standard_normal(Vc.n_dofs)

    checked_mixed = 0
    for eid in np.where(~disk.is_boundary_edge)[0]:
        c0, c1 = int(disk.edge_to_cells[eid, 0]), int(disk.edge_to_cells[eid, 1])
        g0, l0 = Vc.cell_group_for(c0)
        g1, l1 = Vc.cell_group_for(c1)
        if g0.element.name != g1.element.name:
            checked_mixed += 1
        le0, le1 = int(disk.edge_local_idx[eid, 0]), int(disk.edge_local_idx[eid, 1])
        s_o = ts if disk.cell_edge_signs[c0, le0] == disk.cell_edge_signs[c1, le1] else (1.0 - ts)
        r0, r1 = disk.ref_cell.edge_map(le0, ts), disk.ref_cell.edge_map(le1, s_o)
        gm0 = gmap.evaluate(disk, r0, np.array([c0]), compute_hess=True)
        gm1 = gmap.evaluate(disk, r1, np.array([c1]), compute_hess=True)
        b0 = g0.element.pushforward(
            g0.element.tabulate(r0, max_deriv=2), gm0, disk, np.array([c0]), is_affine=False, geometry_map=gmap
        )
        b1 = g1.element.pushforward(
            g1.element.tabulate(r1, max_deriv=2), gm1, disk, np.array([c1]), is_affine=False, geometry_map=gmap
        )
        u0, u1 = uc_rand[g0.cell_dofs[l0]], uc_rand[g1.cell_dofs[l1]]
        assert np.max(np.abs(np.einsum("i,qi->q", u0, b0.values[0]) - np.einsum("i,qi->q", u1, b1.values[0]))) < 1e-11
        assert np.max(np.abs(np.einsum("i,qia->qa", u0, b0.grads[0]) - np.einsum("i,qia->qa", u1, b1.grads[0]))) < 1e-10
        assert (
            np.max(np.abs(np.einsum("i,qiab->qab", u0, b0.hess[0]) - np.einsum("i,qiab->qab", u1, b1.hess[0]))) < 1e-9
        )
    assert checked_mixed > 0

    cid_cv = int(gmap.curved_cell_ids[0])
    g_cv, loc_cv = Vc.cell_group_for(cid_cv)
    ul_cv = uc_rand[g_cv.cell_dofs[loc_cv]]
    for pts, s0, s1 in (
        (np.column_stack([np.full_like(ts, 0.5), ts]), np.where(ts < 0.5, 0, 1), np.where(ts < 0.5, 2, 3)),
        (np.column_stack([ts, np.full_like(ts, 0.5)]), np.where(ts < 0.5, 0, 2), np.where(ts < 0.5, 1, 3)),
    ):
        gm = gmap.evaluate(disk, pts, np.array([cid_cv]), compute_hess=True)
        b0 = g_cv.element.pushforward(
            g_cv.element.tabulate(pts, max_deriv=2, subcell_ids=s0),
            gm,
            disk,
            np.array([cid_cv]),
            is_affine=False,
            geometry_map=gmap,
        )
        b1 = g_cv.element.pushforward(
            g_cv.element.tabulate(pts, max_deriv=2, subcell_ids=s1),
            gm,
            disk,
            np.array([cid_cv]),
            is_affine=False,
            geometry_map=gmap,
        )
        assert (
            np.max(np.abs(np.einsum("i,qi->q", ul_cv, b0.values[0]) - np.einsum("i,qi->q", ul_cv, b1.values[0])))
            < 1e-12
        )
        assert (
            np.max(np.abs(np.einsum("i,qia->qa", ul_cv, b0.grads[0]) - np.einsum("i,qia->qa", ul_cv, b1.grads[0])))
            < 1e-11
        )
        assert (
            np.max(np.abs(np.einsum("i,qiab->qab", ul_cv, b0.hess[0]) - np.einsum("i,qiab->qab", ul_cv, b1.hess[0])))
            < 1e-9
        )
