"""Tests for C2 triangular finite elements (Zenisek P9, CT-3 septic, PS-12 quintic) and 3rd derivatives."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import sympy as sp

from fem import (
    BiharmonicForm,
    ClampedBC,
    CompositeBC,
    DirichletBC,
    FunctionSpace,
    LagrangeMultiplierDirichletBC,
    NitscheDirichletBC,
    NitscheNormalSlopeBC,
    PointSourceLinearForm,
    PoissonForm,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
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
from fem.mesh import Mesh, structured_rectangle_tri
from fem.reference.quadrature import get_quadrature
from fem.transforms.jets import eval_interior_delta_basis, physical_basis_taylor_jet
from tests.test_elements import _eval_poly_dofs_2d, _skewed_two_tri_mesh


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


def test_c2_element_metadata_and_quadrature():
    for name, n_dofs, deg, macro, mode in [
        ("Zenisek", 55, 9, False, None),
        ("C2HCT", 49, 7, True, "tri_bary"),
        ("C2PS12", 58, 5, True, "tri_ps12"),
    ]:
        assert name in list_elements()
        el = create_element(name)
        assert el.n_dofs == n_dofs
        assert el.degree == deg
        assert el.max_supported_deriv == 3
        assert el.is_macro is macro
        assert el.macro_mode == mode
        qrule = get_quadrature("triangle", el.default_quad_order, macro=el.is_macro, macro_mode=el.macro_mode)
        assert np.isclose(np.sum(qrule.weights), 0.5, atol=1e-14)


@pytest.mark.parametrize("name,deg", [("Zenisek", 9), ("C2HCT", 7), ("C2PS12", 5)])
@pytest.mark.parametrize("cw_second", [False, True])
def test_c2_exact_polynomial_reproduction_up_to_d3(name, deg, cw_second):
    mesh = _skewed_two_tri_mesh(cw_second=cw_second)
    V = FunctionSpace(mesh, create_element(name))
    x, y = sp.symbols("x y")
    # Rich polynomial of exact degree `deg` mixing x and y powers
    poly = sum(((-1) ** k) * sp.Rational(1, k + 1) * x ** (deg - k) * y**k for k in range(deg + 1)) + sp.Rational(
        1, 3
    ) * (x - y) ** min(deg, 4)

    u_dofs = _eval_poly_dofs_2d(poly, (x, y), V)
    rng = np.random.default_rng(17)
    ref_pts = rng.dirichlet([1.5, 1.5, 1.5], size=24) @ mesh.ref_cell.vertices
    ev = evaluate_solution(V, u_dofs, ref_pts, max_deriv=3)
    assert "d3" in ev

    pts = ev["phys_pts"]
    px, py = pts[..., 0], pts[..., 1]

    f_num = sp.lambdify((x, y), poly, "numpy")(px, py)
    gx_num = sp.lambdify((x, y), poly.diff(x), "numpy")(px, py)
    gy_num = sp.lambdify((x, y), poly.diff(y), "numpy")(px, py)
    hxx_num = sp.lambdify((x, y), poly.diff(x, 2), "numpy")(px, py)
    hxy_num = sp.lambdify((x, y), poly.diff(x, y), "numpy")(px, py)
    hyy_num = sp.lambdify((x, y), poly.diff(y, 2), "numpy")(px, py)
    xxx_num = sp.lambdify((x, y), poly.diff(x, 3), "numpy")(px, py)
    xxy_num = sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")(px, py)
    xyy_num = sp.lambdify((x, y), poly.diff(x, 1, y, 2), "numpy")(px, py)
    yyy_num = sp.lambdify((x, y), poly.diff(y, 3), "numpy")(px, py)

    assert np.allclose(ev["values"], f_num, atol=1e-11)
    assert np.allclose(ev["grads"][..., 0], gx_num, atol=1e-11)
    assert np.allclose(ev["grads"][..., 1], gy_num, atol=1e-11)
    assert np.allclose(ev["hess"][..., 0, 0], hxx_num, atol=1e-10)
    assert np.allclose(ev["hess"][..., 0, 1], hxy_num, atol=1e-10)
    assert np.allclose(ev["hess"][..., 1, 1], hyy_num, atol=1e-10)
    assert np.allclose(ev["d3"][..., 0, 0, 0], xxx_num, atol=5e-9)
    assert np.allclose(ev["d3"][..., 0, 0, 1], xxy_num, atol=5e-9)
    assert np.allclose(ev["d3"][..., 0, 1, 1], xyy_num, atol=5e-9)
    assert np.allclose(ev["d3"][..., 1, 1, 1], yyy_num, atol=5e-9)


@pytest.mark.parametrize("name", ["Zenisek", "C2HCT", "C2PS12"])
@pytest.mark.parametrize("cw_second", [False, True])
def test_c2_interelement_and_internal_crease_continuity(name, cw_second):
    """Random DOF vectors must match u, grad, hess across shared skewed edges AND internal creases."""
    mesh = _skewed_two_tri_mesh(cw_second=cw_second)
    V = FunctionSpace(mesh, create_element(name))
    rng = np.random.default_rng(42)
    u_h = rng.normal(size=V.n_dofs)

    # Locate shared interior edge between cell 0 and cell 1
    int_edges = np.where(~mesh.is_boundary_edge)[0]
    assert len(int_edges) == 1
    eid = int(int_edges[0])
    c0, c1 = int(mesh.edge_to_cells[eid, 0]), int(mesh.edge_to_cells[eid, 1])
    le0, le1 = int(mesh.edge_local_idx[eid, 0]), int(mesh.edge_local_idx[eid, 1])

    s_vals = np.linspace(0.08, 0.92, 9)
    s_other = s_vals if mesh.cell_edge_signs[c0, le0] == mesh.cell_edge_signs[c1, le1] else (1.0 - s_vals)
    ref0 = mesh.ref_cell.edge_map(le0, s_vals)
    ref1 = mesh.ref_cell.edge_map(le1, s_other)

    ev0 = evaluate_solution(V, u_h, ref0, max_deriv=3)
    ev1 = evaluate_solution(V, u_h, ref1, max_deriv=3)

    assert np.allclose(ev0["phys_pts"][c0], ev1["phys_pts"][c1], atol=1e-12)
    assert np.allclose(ev0["values"][c0], ev1["values"][c1], atol=1e-11)
    assert np.allclose(ev0["grads"][c0], ev1["grads"][c1], atol=1e-10)
    assert np.allclose(ev0["hess"][c0], ev1["hess"][c1], atol=1e-9)
    # 3rd derivatives are piecewise smooth and generically jump across element edges
    assert np.max(np.abs(ev0["d3"][c0] - ev1["d3"][c1])) > 1e-3

    # Also verify C2 continuity across internal macro-subtriangle creases (evaluated on cell 0)
    el = V.element
    if el.is_macro:
        if el.macro_mode == "tri_bary":
            # Segment from v0=(0,0) to bary=(1/3,1/3) separates subtris 0 and 2
            t_in = np.linspace(0.15, 0.85, 5)
            crease_pts = np.stack([t_in / 3.0, t_in / 3.0], axis=1)
            sid_pairs = (0, 2)
        else:
            # PS-12 mid-segment x+y=0.5 (between (1/4,1/4) and (1/2,0)) separates subtris 0 and 6
            t_in = np.linspace(0.15, 0.85, 5)
            crease_pts = np.stack([0.25 + 0.25 * t_in, 0.25 - 0.25 * t_in], axis=1)
            sid_pairs = (0, 6)
        eva = evaluate_solution(V, u_h, crease_pts, max_deriv=3, subcell_ids=np.full(len(t_in), sid_pairs[0]))
        evb = evaluate_solution(V, u_h, crease_pts, max_deriv=3, subcell_ids=np.full(len(t_in), sid_pairs[1]))
        assert np.allclose(eva["values"][0], evb["values"][0], atol=1e-11)
        assert np.allclose(eva["grads"][0], evb["grads"][0], atol=1e-10)
        assert np.allclose(eva["hess"][0], evb["hess"][0], atol=1e-9)
        assert np.max(np.abs(eva["d3"][0] - evb["d3"][0])) > 1e-3


@pytest.mark.parametrize("name", ["Zenisek", "C2HCT", "C2PS12"])
def test_c2_evaluate_at_points_jets_and_viz_d3(name):
    """Test point evaluation, H3_semi error norm, Taylor jets, and d3 Matplotlib/Plotly visualization."""
    mesh = _skewed_two_tri_mesh(cw_second=False)
    V = FunctionSpace(mesh, create_element(name))
    x, y = sp.symbols("x y")
    # Polynomial of degree 4 lies in all 3 C2 spaces
    poly = x**4 - 2 * x**2 * y**2 + 3 * x * y**3 + y**3 - x + 0.5
    u_h = _eval_poly_dofs_2d(poly, (x, y), V)

    # 1. evaluate_at_points up to d3 (including a point on shared interior edge)
    pts_phys = np.array([[0.35, 0.25], [0.75, 0.45], [0.5 * (1.2 + 0.2), 0.5 * (0.2 + 1.3)]])
    ev_pts = evaluate_at_points(V, u_h, pts_phys, max_deriv=3)
    assert "d3" in ev_pts and ev_pts["d3"].shape == (3, 2, 2, 2)
    ex_xxx = sp.lambdify((x, y), poly.diff(x, 3), "numpy")(pts_phys[:, 0], pts_phys[:, 1])
    ex_xxy = sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")(pts_phys[:, 0], pts_phys[:, 1])
    ex_xyy = sp.lambdify((x, y), poly.diff(x, 1, y, 2), "numpy")(pts_phys[:, 0], pts_phys[:, 1])
    ex_yyy = sp.lambdify((x, y), poly.diff(y, 3), "numpy")(pts_phys[:, 0], pts_phys[:, 1])
    assert np.allclose(ev_pts["d3"][:, 0, 0, 0], ex_xxx, atol=1e-9)
    assert np.allclose(ev_pts["d3"][:, 0, 0, 1], ex_xxy, atol=1e-9)
    assert np.allclose(ev_pts["d3"][:, 0, 1, 1], ex_xyy, atol=1e-9)
    assert np.allclose(ev_pts["d3"][:, 1, 1, 1], ex_yyy, atol=1e-9)

    # 2. Taylor jet order 3 & PointSourceLinearForm with d^3/dx^3 delta source
    matches = V.locate_point(pts_phys[0])
    cid, ref_pt = matches[0]
    C_phys, spec = physical_basis_taylor_jet(
        V.element, mesh, cid, ref_pt, order=3, is_affine=True, geometry_map=V.geometry_map
    )
    jet_d3 = C_phys[:, spec.exp_to_idx[(3, 0)]] * 6.0  # 3! * coeff = d3/dx3
    u_loc = u_h[V.cell_dofs_of(cid)]
    assert np.isclose(float(np.dot(u_loc, jet_d3)), float(ex_xxx[0]), atol=1e-9)

    vals_pt, pt_dofs = eval_interior_delta_basis(V, cid, ref_pt, "multi_index", 3, multi_index=(3, 0))
    # Integration by parts factor (-1)**order for distributional derivative delta^{(3)}
    assert np.isclose(float(np.dot(u_h[pt_dofs], vals_pt)), -float(ex_xxx[0]), atol=1e-9)

    # 3. compute_errors with H3_semi (both 4-tuple and tensor forms)
    u_fn = sp.lambdify((x, y), poly, "numpy")
    gx_fn = sp.lambdify((x, y), poly.diff(x), "numpy")
    gy_fn = sp.lambdify((x, y), poly.diff(y), "numpy")
    xxx_fn = sp.lambdify((x, y), poly.diff(x, 3), "numpy")
    xxy_fn = sp.lambdify((x, y), poly.diff(x, 2, y, 1), "numpy")
    xyy_fn = sp.lambdify((x, y), poly.diff(x, 1, y, 2), "numpy")
    yyy_fn = sp.lambdify((x, y), poly.diff(y, 3), "numpy")

    errs_tuple = compute_errors(
        V,
        u_h,
        u_fn,
        grad_exact=lambda xx, yy: (gx_fn(xx, yy), gy_fn(xx, yy)),
        d3_exact=lambda xx, yy: (xxx_fn(xx, yy), xxy_fn(xx, yy), xyy_fn(xx, yy), yyy_fn(xx, yy)),
    )
    assert errs_tuple["L2"] < 1e-12
    assert errs_tuple["H3_semi"] < 1e-8

    def _d3_tensor(xx, yy):
        t000 = np.broadcast_to(np.asarray(xxx_fn(xx, yy), dtype=np.float64), xx.shape)
        t001 = np.broadcast_to(np.asarray(xxy_fn(xx, yy), dtype=np.float64), xx.shape)
        t011 = np.broadcast_to(np.asarray(xyy_fn(xx, yy), dtype=np.float64), xx.shape)
        t111 = np.broadcast_to(np.asarray(yyy_fn(xx, yy), dtype=np.float64), xx.shape)
        out = np.empty((*xx.shape, 2, 2, 2), dtype=np.float64)
        out[..., 0, 0, 0] = t000
        out[..., 0, 0, 1] = out[..., 0, 1, 0] = out[..., 1, 0, 0] = t001
        out[..., 0, 1, 1] = out[..., 1, 0, 1] = out[..., 1, 1, 0] = t011
        out[..., 1, 1, 1] = t111
        return out

    errs_tensor = compute_errors(V, u_h, u_fn, d3_exact=_d3_tensor)
    assert np.isclose(errs_tensor["H3_semi"], errs_tuple["H3_semi"], rtol=1e-12, atol=1e-14)

    # 4. Visualization up to 3rd derivatives (Plotly & Matplotlib, solution & basis)
    for comp in ("dxx", "dxxx", "dxxy", "d_lap_x", "grad_lap_norm"):
        pfig = plot_solution_plotly(V, u_h, subdivisions=4, component=comp)
        assert len(pfig.data) == 1
        mfig = plot_solution_matplotlib(V, u_h, subdivisions=4, kind="3d", component=comp)
        plt.close(mfig)

    mfig2d = plot_solution_matplotlib(V, u_h, subdivisions=4, kind="2d", show_mesh=True, component="d_lap_y")
    plt.close(mfig2d)

    for comp in ("dxx", "dxxx", "d_lap_x", "grad_lap_norm"):
        b_m = plot_basis_matplotlib(name, basis_indices=[0, 6], subdivisions=4, cols=2, component=comp)
        plt.close(b_m)
        b_p = plot_basis_plotly(name, basis_indices=[0], subdivisions=4, cols=1, component=comp)
        assert len(b_p.data) >= 2


@pytest.mark.parametrize("name,expected_tol", [("C2PS12", 5e-5), ("C2HCT", 5e-7), ("Zenisek", 5e-8)])
def test_c2_poisson_strong_and_nitsche_accuracy(name, expected_tol):
    """Verify C2 elements solve Poisson problem accurately with both strong and Nitsche BCs."""
    u_ex, grad_ex, hess_ex, d3_ex = _exact_trig_field()
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * u_ex(x, y)

    mesh = structured_rectangle_tri(3, 3)
    V = FunctionSpace(mesh, create_element(name))
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))

    A_s, b_s = DirichletBC(V, 0.0, method="strong").apply(A, b)
    u_strong = solve_linear(A_s, b_s)
    errs_s = compute_errors(V, u_strong, u_ex, grad_exact=grad_ex, hess_exact=hess_ex, d3_exact=d3_ex)
    assert errs_s["L2"] < expected_tol
    assert errs_s["H3_semi"] < (2.5 if name == "C2PS12" else 0.15)

    A_n, b_n = NitscheDirichletBC(V, 0.0).apply(A, b)
    u_nitsche = solve_linear(A_n, b_n)
    errs_n = compute_errors(V, u_nitsche, u_ex, grad_exact=grad_ex)
    assert errs_n["L2"] < expected_tol


@pytest.mark.parametrize("name,tol_l2", [("C2PS12", 1e-4), ("C2HCT", 5e-6), ("Zenisek", 5e-7)])
def test_c2_biharmonic_clamped_and_simply_supported(name, tol_l2):
    """Solve fourth-order biharmonic plate problems with C2 elements."""
    pi = np.pi
    mesh = structured_rectangle_tri(3, 3)
    V = FunctionSpace(mesh, create_element(name))

    # Simply supported sinusoidal eigenmode u = sin(pi x) sin(pi y), Delta^2 u = 4 pi^4 u
    u_ss, grad_ss, hess_ss, d3_ss = _exact_trig_field()
    f_ss = lambda x, y: 4.0 * (pi**4) * u_ss(x, y)
    A, b = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_ss))
    bc_ss = SimplySupportedBC(V, 0.0)
    A_bc, b_bc = bc_ss.apply(A, b)
    u_h_ss = bc_ss.recover(solve_linear(A_bc, b_bc))
    errs_ss = compute_errors(V, u_h_ss, u_ss, grad_exact=grad_ss, hess_exact=hess_ss, d3_exact=d3_ss)
    assert errs_ss["L2"] < tol_l2
    assert errs_ss["H3_semi"] < (2.5 if name == "C2PS12" else 0.15)

    # Clamped exact sinusoidal square: u = (sin(pi x) sin(pi y))^2
    u_cl = lambda x, y: (np.sin(pi * x) ** 2) * (np.sin(pi * y) ** 2)
    f_cl = lambda x, y: (
        (pi**4)
        * (
            24.0 * (np.sin(pi * x) ** 2) * (np.sin(pi * y) ** 2)
            - 8.0 * (np.sin(pi * x) ** 2) * (np.cos(pi * y) ** 2)
            - 8.0 * (np.cos(pi * x) ** 2) * (np.sin(pi * y) ** 2)
            - 16.0 * (np.sin(pi * x) ** 2) * np.cos(2.0 * pi * y)
            - 16.0 * np.cos(2.0 * pi * x) * (np.sin(pi * y) ** 2)
            + 8.0 * np.cos(2.0 * pi * x) * np.cos(2.0 * pi * y)
        )
    )
    # Use sympy to ensure exact biharmonic RHS cleanly
    sx, sy = sp.symbols("x y")
    u_sym = sp.sin(sp.pi * sx) ** 2 * sp.sin(sp.pi * sy) ** 2
    lap = lambda z: z.diff(sx, 2) + z.diff(sy, 2)
    f_cl_fn = sp.lambdify((sx, sy), lap(lap(u_sym)), "numpy")

    A2, b2 = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_cl_fn))
    bc_cl = ClampedBC(V, 0.0)
    A_cl, b_cl = bc_cl.apply(A2, b2)
    u_h_cl = bc_cl.recover(solve_linear(A_cl, b_cl))
    assert compute_errors(V, u_h_cl, u_cl)["L2"] < 5.0 * tol_l2

    # Also verify weak Nitsche clamped BC matches cleanly on C2PS12
    if name == "C2PS12":
        bc_w = CompositeBC(V, [NitscheDirichletBC(V, 0.0, penalty=20.0), NitscheNormalSlopeBC(V, 0.0, penalty=20.0)])
        A_w, b_w = bc_w.apply(A2, b2)
        u_w = bc_w.recover(solve_linear(A_w, b_w))
        assert compute_errors(V, u_w, u_cl)["L2"] < 2e-3


def test_c2ps12_optimal_poisson_convergence_rates():
    """Verify optimal high-order convergence rates in L2, H1, H2, and H3 on C2PS12."""
    u_ex, grad_ex, hess_ex, d3_ex = _exact_trig_field()
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * u_ex(x, y)

    def _solve_h(h: float) -> dict[str, float]:
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("C2PS12"))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
        bc = DirichletBC(V, 0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex, grad_exact=grad_ex, hess_exact=hess_ex, d3_exact=d3_ex)

    study = convergence_study([0.5, 0.25, 0.125], _solve_h)
    # Quintic PS-12: optimal rates L2 ~ 6, H1 ~ 5, H2 ~ 4, H3 ~ 3
    assert study["rates"]["L2"][-1] > 5.3
    assert study["rates"]["H1_semi"][-1] > 4.4
    assert study["rates"]["H2_semi"][-1] > 3.5
    assert study["rates"]["H3_semi"][-1] > 2.5
