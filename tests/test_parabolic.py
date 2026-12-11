"""Comprehensive tests for time-dependent parabolic PDE solvers (heat transfer & general parabolic)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fem import (
    AdvectionDiffusionForm,
    BernadouCurvedMap,
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    CompositeBC,
    DirichletBC,
    FactorizedLinearSolver,
    FunctionSpace,
    HeatEquation,
    MassForm,
    NeumannBC,
    NitscheDirichletBC,
    ParabolicProblem,
    PeriodicBC,
    PointSourceLinearForm,
    PoissonForm,
    RobinBC,
    SourceLinearForm,
    TimeDependentResult,
    UltraWeakPoissonForm,
    assemble_matrix,
    assemble_vector,
    compute_errors,
    create_element,
    evaluate_at_points,
    lump_mass_matrix,
    plot_time_series_matplotlib,
    plot_time_series_plotly,
    project_l2,
    solve_linear,
    solve_parabolic,
)
from fem.mesh import (
    gmsh_disk,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)

# ---------------------------------------------------------------------------
# 1. FactorizedLinearSolver, L2 projection, and mass lumping
# ---------------------------------------------------------------------------


def test_factorized_linear_solver_and_projection():
    """Verify FactorizedLinearSolver reuse, project_l2 exactness, and lump_mass_matrix validation."""
    mesh = structured_rectangle_tri(6, 6)
    V = FunctionSpace(mesh, create_element("P2"))
    A = assemble_matrix(V, PoissonForm(kappa=1.5)) + assemble_matrix(V, MassForm(coeff=2.0))

    rng = np.random.default_rng(42)
    rhs_list = [rng.standard_normal(V.n_dofs) for _ in range(4)]

    for backend in ("auto", "scipy", "dense"):
        for pre in (None, "jacobi", "ruiz", "block_cholesky", "auto"):
            with FactorizedLinearSolver(A, backend=backend, preconditioner=pre, space=V) as solver:
                for b in rhs_list:
                    x_fac = solver.solve(b)
                    x_ref = solve_linear(A, b, backend="scipy", preconditioner=pre, space=V)
                    assert np.allclose(x_fac, x_ref, rtol=1e-12, atol=1e-12)
            with pytest.raises(RuntimeError, match="closed"):
                solver.solve(rhs_list[0])

    # L2 projection reproduces polynomials exactly on P2, Argyris, DG_P1, and weighted MassForm
    poly2 = lambda x, y: 1.5 - 2.0 * x + 0.7 * y + 0.4 * x**2 - 0.3 * x * y + 0.8 * y**2
    u_p2 = project_l2(V, poly2)
    assert compute_errors(V, u_p2, poly2)["L2"] < 1e-13

    u_w = project_l2(V, poly2, mass_form=MassForm(coeff=lambda x, y: 1.0 + x + 0.5 * y))
    assert compute_errors(V, u_w, poly2)["L2"] < 1e-13

    # LinearForm initial conditions: SourceLinearForm and PointSourceLinearForm (Dirac heat pulse)
    u_lf = project_l2(V, SourceLinearForm(poly2), mass_form=MassForm(coeff=lambda x, y: 1.0 + x + 0.5 * y))
    assert np.allclose(u_lf, u_w, atol=1e-13)

    # Heat kernel check: Dirac delta initial pulse at (0.5, 0.5) on insulated square conserves unit mass
    V_p1 = FunctionSpace(structured_rectangle_tri(10, 10), create_element("P1"))
    res_pulse = HeatEquation(V_p1, diffusivity=0.05, source=SourceLinearForm(0.0), bc=None).solve(
        u0=PointSourceLinearForm([0.5, 0.5], weights=1.0), t_span=(0.0, 0.2), n_steps=20, method="bdf2"
    )
    one_p1 = assemble_vector(V_p1, SourceLinearForm(1.0))
    assert abs(float(np.dot(one_p1, res_pulse.initial)) - 1.0) < 1e-12
    assert abs(float(np.dot(one_p1, res_pulse.final)) - 1.0) < 1e-12

    # SourceLinearForm with discontinuous np.sign(x - 0.5) initial condition works identically to raw callable
    res_sgn_lf = HeatEquation(V_p1, diffusivity=0.1, source=SourceLinearForm(0.0), bc=None).solve(
        u0=SourceLinearForm(lambda x, y: np.sign(x - 0.5)), t_span=(0.0, 0.1), n_steps=10, method="bdf2"
    )
    res_sgn_fn = HeatEquation(V_p1, diffusivity=0.1, source=0.0, bc=None).solve(
        u0=lambda x, y: np.sign(x - 0.5), t_span=(0.0, 0.1), n_steps=10, method="bdf2"
    )
    assert np.allclose(res_sgn_lf.final, res_sgn_fn.final, atol=1e-13)

    V_arg = FunctionSpace(structured_rectangle_tri(3, 3), create_element("Argyris"))
    u_arg = project_l2(V_arg, poly2)
    assert compute_errors(V_arg, u_arg, poly2)["L2"] < 1e-12

    V_dg = FunctionSpace(structured_rectangle_tri(4, 4), create_element("DG_P1"))
    lin = lambda x, y: 2.0 - 3.0 * x + 4.0 * y
    u_dg = project_l2(V_dg, lin)
    assert compute_errors(V_dg, u_dg, lin)["L2"] < 1e-13

    # Mass lumping succeeds on P1/Q1/DG_P0 and rejects P2 (zero vertex row-sums on P2 triangles)
    for el_name, m_fn in (
        ("P1", structured_rectangle_tri),
        ("Q1", structured_rectangle_quad),
        ("DG_P0", structured_rectangle_tri),
    ):
        V_l = FunctionSpace(m_fn(4, 4), create_element(el_name))
        M_l = lump_mass_matrix(assemble_matrix(V_l, MassForm()))
        assert np.all(M_l.diagonal() > 0.0)
        assert abs(float(np.sum(M_l.diagonal())) - 1.0) < 1e-13

    M_p2 = assemble_matrix(V, MassForm())
    with pytest.raises(ValueError, match="non-positive"):
        lump_mass_matrix(M_p2)


# ---------------------------------------------------------------------------
# 2. Exact temporal convergence orders across all 8 integrators (+ time-dep Dirichlet BCs)
# ---------------------------------------------------------------------------


def test_parabolic_temporal_convergence_all_methods_with_time_dependent_dirichlet():
    """Verify exact temporal orders (1, 2, 3) with nonzero time-dependent Dirichlet BCs and zero order reduction."""
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))
    kappa = 0.2
    omega = 2.0

    # Quadratic in space -> ZERO spatial error on P2! Nonzero time-varying Dirichlet BC on boundary!
    phi1 = lambda x, y: 1.0 + x**2 - 0.5 * y**2 + 0.3 * x * y
    phi2 = lambda x, y: x + 2.0 * y
    lap_phi1 = 1.0  # d2/dx2 (x^2) + d2/dy2 (-0.5 y^2) = 2 - 1 = 1

    u_ex = lambda x, y, t: np.cos(omega * t) * phi1(x, y) + np.sin(omega * t) * phi2(x, y)
    u0 = lambda x, y: phi1(x, y)
    f_src = lambda x, y, t: (
        -omega * np.sin(omega * t) * phi1(x, y)
        + omega * np.cos(omega * t) * phi2(x, y)
        - kappa * np.cos(omega * t) * lap_phi1
    )

    bc_td = DirichletBC(V, u_ex, tag="boundary")
    heat = HeatEquation(V, diffusivity=kappa, source=f_src, bc=bc_td)

    # Implicit methods: compare n_steps = 8 vs 16 vs 32 on t in [0, 0.8]
    method_specs = [
        ("backward_euler", None, (10, 20, 40), 0.95),
        ("theta", 0.75, (10, 20, 40), 0.95),
        ("crank_nicolson", None, (8, 16, 32), 1.95),
        ("rannacher", None, (10, 20, 40), 1.90),
        ("tr_bdf2", None, (8, 16, 32), 1.95),
        ("bdf2", None, (16, 32, 64), 1.90),
        ("bdf3", None, (8, 16, 32), 2.90),
    ]
    for method, th, step_counts, min_rate in method_specs:
        errs = []
        for ns in step_counts:
            res = heat.solve(u0, t_span=(0.0, 0.8), n_steps=ns, method=method, theta=th)
            err = res.compute_errors(u_ex)["L2_final"]
            errs.append(float(err))
        rate = float(np.log2(errs[-2] / errs[-1]))
        assert rate > min_rate, f"{method}: expected temporal rate > {min_rate}, got {rate:.3f} (errs={errs})"

    # Forward Euler (explicit): verify 1st-order convergence inside CFL stability limit
    mesh_c = structured_rectangle_tri(2, 2)
    V_c = FunctionSpace(mesh_c, create_element("P2"))
    heat_fe = HeatEquation(
        V_c,
        diffusivity=0.05,
        source=lambda x, y, t: (
            -omega * np.sin(omega * t) * phi1(x, y)
            + omega * np.cos(omega * t) * phi2(x, y)
            - 0.05 * np.cos(omega * t) * lap_phi1
        ),
        bc=DirichletBC(V_c, u_ex, tag="boundary"),
    )
    fe_errs = []
    for ns in (60, 120):
        res_fe = heat_fe.solve(u0, t_span=(0.0, 0.2), n_steps=ns, method="forward_euler")
        fe_errs.append(float(res_fe.compute_errors(u_ex)["L2_final"]))
    assert float(np.log2(fe_errs[0] / fe_errs[1])) > 0.95

    # Exact quadratic-in-time reproduction with fractional final dt (non-integer (T-t0)/dt)
    u_qt = lambda x, y, t: (1.0 + 0.5 * t + 2.0 * t**2) * (x**2 - y**2)
    f_qt = lambda x, y, t: (0.5 + 4.0 * t) * (x**2 - y**2)
    heat_qt = HeatEquation(V, diffusivity=0.3, source=f_qt, bc=DirichletBC(V, u_qt, tag="boundary"))
    for meth in ("tr_bdf2", "bdf2", "bdf3"):
        res_qt = heat_qt.solve(lambda x, y: x**2 - y**2, t_span=(0.0, 0.53), dt=0.1, method=meth)
        assert abs(float(res_qt.times[-1]) - 0.53) < 1e-15
        assert isinstance(res_qt.dt, np.ndarray)
        assert float(res_qt.compute_errors(u_qt)["Linf_L2"]) < 1e-11


# ---------------------------------------------------------------------------
# 3. Spatial convergence across Lagrange, CR, DG, Curved C1, and 3D Tets
# ---------------------------------------------------------------------------


def test_heat_equation_spatial_convergence_2d_dg_curved_and_3d():
    """Verify optimal spatial convergence on P1/P2/Q2/CR/DG_P1/DG_P0, CurvedArgyrisP5 disk, and 3D P1_tet."""
    kappa = 0.25
    lam2d = 2.0 * (np.pi**2) * kappa
    u_2d = lambda x, y, t: np.exp(-lam2d * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    grad_2d = lambda x, y, t: (
        np.pi * np.exp(-lam2d * t) * np.cos(np.pi * x) * np.sin(np.pi * y),
        np.pi * np.exp(-lam2d * t) * np.sin(np.pi * x) * np.cos(np.pi * y),
    )
    u0_2d = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    # P1, P2, CR, DG_P1 (auto-SIPG + auto-Nitsche kappa!), Q2
    for el_name, m_fn, ns_pair, min_l2_rate in (
        ("P1", structured_rectangle_tri, (6, 12), 1.9),
        ("P2", structured_rectangle_tri, (4, 8), 2.85),
        ("Q2", structured_rectangle_quad, (4, 8), 2.85),
        ("CR", structured_rectangle_tri, (6, 12), 1.9),
        ("DG_P1", structured_rectangle_tri, (5, 10), 1.9),
    ):
        l2_errs = []
        h1_errs = []
        for n in ns_pair:
            V = FunctionSpace(m_fn(n, n), create_element(el_name))
            heat = HeatEquation(V, diffusivity=kappa, bc=DirichletBC(V, 0.0, tag="boundary"))
            res = heat.solve(u0_2d, t_span=(0.0, 0.15), n_steps=30, method="bdf3")
            errs = res.compute_errors(u_2d, grad_exact=grad_2d)
            l2_errs.append(float(errs["L2_final"]))
            h1_errs.append(float(errs["L2_H1_semi"]))
        rate_l2 = float(np.log2(l2_errs[0] / l2_errs[1]))
        assert rate_l2 > min_l2_rate, f"{el_name}: L2 rate={rate_l2:.2f}, errs={l2_errs}"
        assert h1_errs[1] < h1_errs[0]

    # DG_P0 heat equation (auto RDG-P0 + scaled penalty Dirichlet): O(h) convergence
    p0_errs = []
    for n in (6, 12):
        V_p0 = FunctionSpace(structured_rectangle_tri(n, n), create_element("DG_P0"))
        res_p0 = HeatEquation(V_p0, diffusivity=kappa, bc=DirichletBC(V_p0, 0.0, tag="boundary")).solve(
            u0_2d, t_span=(0.0, 0.15), n_steps=20, method="bdf2"
        )
        p0_errs.append(float(res_p0.compute_errors(u_2d)["L2_final"]))
    assert float(np.log2(p0_errs[0] / p0_errs[1])) > 0.95 and p0_errs[-1] < 0.1

    # Curved unit disk with CurvedArgyrisP5 + auto-Nitsche kappa propagation (kappa=0.3 != 1.0)
    k_d = 0.3
    u_disk = lambda x, y, t: np.exp(-t) * (1.0 - x**2 - y**2) * np.cos(x)
    f_disk = lambda x, y, t: (
        np.exp(-t) * (-(1.0 - x**2 - y**2) * np.cos(x) - k_d * (-(5.0 - x**2 - y**2) * np.cos(x) + 4.0 * x * np.sin(x)))
    )
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.32), tag="outer")
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    V_c1 = FunctionSpace(m_d, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    res_d = HeatEquation(V_c1, diffusivity=k_d, source=f_disk, bc=DirichletBC(V_c1, 0.0, tag="outer")).solve(
        lambda x, y: (1.0 - x**2 - y**2) * np.cos(x), t_span=(0.0, 0.4), n_steps=20, method="bdf3"
    )
    assert float(res_d.compute_errors(u_disk)["Linf_L2"]) < 1e-4

    # 3D heat equation on unit cube with P2_3D
    lam3d = 3.0 * (np.pi**2) * kappa
    u_3d = lambda x, y, z, t: np.exp(-lam3d * t) * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
    u0_3d = lambda x, y, z: np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)

    V_3d = FunctionSpace(structured_box_tet(4, 4, 4), create_element("P2_3D"))
    res_3d = HeatEquation(V_3d, diffusivity=kappa, bc=DirichletBC(V_3d, 0.0, tag="boundary")).solve(
        u0_3d, t_span=(0.0, 0.1), n_steps=20, method="bdf3"
    )
    assert float(res_3d.compute_errors(u_3d)["L2_final"]) < 4e-3


# ---------------------------------------------------------------------------
# 4. Variable/anisotropic coefficients, advection-reaction, and all BC types
# ---------------------------------------------------------------------------


def test_heat_variable_anisotropic_convection_and_general_bcs():
    """Verify variable/anisotropic coeffs, advection-reaction, mixed time-dep BCs, periodic, and Lagrange BCs."""
    mesh = structured_rectangle_tri(8, 8)
    V = FunctionSpace(mesh, create_element("P2"))

    # 1. Variable capacity, conductivity, velocity, reaction + mixed time-dep Dirichlet/Neumann/Robin (incl. alpha(t))
    rho = lambda x, y: 1.0 + 0.5 * x
    kap = lambda x, y: 0.4 + 0.2 * y
    vel = lambda x, y: (0.6, -0.3 + 0.2 * x)
    react = lambda x, y: 0.5 + 0.3 * x * y

    # u(x, y, t) = exp(-0.5 t) * (1 + x^2 - 0.5 y^2 + 0.4 x y)  (exact in P2!)
    g_sp = lambda x, y: 1.0 + x**2 - 0.5 * y**2 + 0.4 * x * y
    u_ex = lambda x, y, t: np.exp(-0.5 * t) * g_sp(x, y)
    ux_sp = lambda x, y: 2.0 * x + 0.4 * y
    uy_sp = lambda x, y: -y + 0.4 * x
    # -div(kap grad u) = -kap * (2 - 1) - (dkap/dy) * uy = -(0.4 + 0.2 y) - 0.2 * (-y + 0.4 x) = -0.4 - 0.08 x
    f_var = lambda x, y, t: (
        np.exp(-0.5 * t)
        * (
            -0.5 * rho(x, y) * g_sp(x, y)
            + (-0.4 - 0.08 * x)
            + 0.6 * ux_sp(x, y)
            + (-0.3 + 0.2 * x) * uy_sp(x, y)
            + react(x, y) * g_sp(x, y)
        )
    )

    # Boundary fluxes: left (n=(-1,0)), right (n=(1,0)), top (n=(0,1))
    qn_left = lambda x, y, t: -kap(x, y) * np.exp(-0.5 * t) * ux_sp(x, y)
    alpha_right = lambda x, y, t: 1.5 + 0.4 * np.sin(2.0 * t)
    rob_right = lambda x, y, t: kap(x, y) * np.exp(-0.5 * t) * ux_sp(x, y) + alpha_right(x, y, t) * u_ex(x, y, t)
    rob_top = lambda x, y, t: kap(x, y) * np.exp(-0.5 * t) * uy_sp(x, y) + 2.0 * u_ex(x, y, t)

    bc_mix = CompositeBC(
        V,
        [
            DirichletBC(V, u_ex, tag="bottom"),
            NeumannBC(V, qn_left, tag="left"),
            RobinBC(V, alpha=alpha_right, value=rob_right, tag="right"),
            RobinBC(V, alpha=2.0, value=rob_top, tag="top"),
        ],
    )
    heat_var = HeatEquation(V, diffusivity=kap, capacity=rho, velocity=vel, reaction=react, source=f_var, bc=bc_mix)
    assert isinstance(heat_var.stiffness_form, AdvectionDiffusionForm)
    assert isinstance(heat_var, ParabolicProblem)
    res_var = heat_var.solve(g_sp, t_span=(0.0, 0.5), n_steps=25, method="bdf3")
    assert float(res_var.compute_errors(u_ex)["Linf_L2"]) < 1e-6

    # 2. Anisotropic tensor conductivity K with NitscheDirichletBC (auto-propagated tensor flux!)
    K_aniso = np.array([[1.6, 0.3], [0.3, 0.9]], dtype=np.float64)
    # -div(K grad g_sp) = -(1.6*2 + 2*0.3*0.4 + 0.9*(-1)) = -(3.2 + 0.24 - 0.9) = -2.54
    f_aniso = lambda x, y, t: np.exp(-0.5 * t) * (-0.5 * g_sp(x, y) - 2.54)
    res_aniso = HeatEquation(
        V, diffusivity=K_aniso, source=f_aniso, bc=NitscheDirichletBC(V, u_ex, tag="boundary", penalty=10.0)
    ).solve(g_sp, t_span=(0.0, 0.4), n_steps=20, method="bdf3")
    assert float(res_aniso.compute_errors(u_ex)["Linf_L2"]) < 1e-6

    # 3. Periodic heat decay on [0, 1]^2 torus
    m_per = structured_rectangle_quad(8, 8)
    V_per = FunctionSpace(m_per, create_element("Q2"))
    k_p = 0.05
    lam_p = 8.0 * (np.pi**2) * k_p
    u_per = lambda x, y, t: np.exp(-lam_p * t) * np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
    bc_per = PeriodicBC(V_per, [("left", "right"), ("bottom", "top")])
    res_per = HeatEquation(V_per, diffusivity=k_p, bc=bc_per).solve(
        lambda x, y: np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y), t_span=(0.0, 0.3), n_steps=20, method="bdf3"
    )
    assert float(res_per.compute_errors(u_per)["L2_final"]) < 2e-3

    # 4. Saddle-point LagrangeMultiplierDirichletBC with time-dependent Dirichlet data
    m_lm = structured_rectangle_tri(5, 5)
    V_lm = FunctionSpace(m_lm, create_element("P2"))
    res_lm = HeatEquation(
        V_lm,
        diffusivity=0.5,
        source=lambda x, y, t: np.exp(-0.5 * t) * (-0.5 * g_sp(x, y) - 0.5),
        bc=DirichletBC(V_lm, u_ex, tag="boundary", method="lagrange", multiplier_order=1),
    ).solve(g_sp, t_span=(0.0, 0.4), n_steps=20, method="bdf3")
    assert float(res_lm.compute_errors(u_ex)["Linf_L2"]) < 1e-5

    # 5. BC factory `lambda t: ...` + moving point heat source `lambda t: PointSourceLinearForm(...)`
    m_mv = structured_rectangle_tri(8, 8)
    V_mv = FunctionSpace(m_mv, create_element("P1"))
    moving_src = lambda t: PointSourceLinearForm(
        [0.5 + 0.15 * np.cos(2.0 * t), 0.5 + 0.15 * np.sin(2.0 * t)], weights=5.0
    )
    bc_fac = lambda t: DirichletBC(V_mv, 0.0, tag="boundary")
    res_mv = HeatEquation(V_mv, diffusivity=0.05, source=moving_src, bc=bc_fac).solve(
        0.0, t_span=(0.0, 0.5), n_steps=20, method="bdf2"
    )
    peak_mv = float(np.max(res_mv.final))
    assert peak_mv > 10.0
    assert float(np.min(res_mv.final)) >= -1e-2 * peak_mv
    # Peak follows the moving laser: hotter at final laser location t=0.5 than initial t=0.0
    p_start = np.array([0.65, 0.5])
    p_end = np.array([0.5 + 0.15 * np.cos(1.0), 0.5 + 0.15 * np.sin(1.0)])
    vals_mv = evaluate_at_points(V_mv, res_mv.final, np.vstack([p_start, p_end]))["values"]
    assert float(vals_mv[1]) > 2.0 * float(vals_mv[0])


# ---------------------------------------------------------------------------
# 5. Physics conservation, rough data / mass lumping DMP, and 4th-order parabolic
# ---------------------------------------------------------------------------


def test_heat_conservation_dmp_and_4th_order_biharmonic_parabolic():
    """Verify insulated heat conservation, lumped-mass discrete maximum principle, and 4th-order parabolic PDE."""
    mesh = structured_rectangle_tri(10, 10)
    V = FunctionSpace(mesh, create_element("P1"))

    # 1. Insulated domain (bc=None) conserves total thermal energy int_Omega u dx to machine precision
    u0_gauss = lambda x, y: np.exp(-30.0 * ((x - 0.35) ** 2 + (y - 0.6) ** 2))
    res_cons = HeatEquation(V, diffusivity=0.1, bc=None).solve(
        u0_gauss, t_span=(0.0, 0.5), n_steps=25, method="crank_nicolson"
    )
    one_vec = assemble_vector(V, SourceLinearForm(1.0))
    energy_0 = float(np.dot(one_vec, res_cons.initial))
    energy_T = float(np.dot(one_vec, res_cons.final))
    assert abs(energy_T - energy_0) / energy_0 < 1e-12
    # Variance shrinks as temperature equilibrates toward mean
    assert np.ptp(res_cons.final) < 0.25 * np.ptp(res_cons.initial)

    # 2. Incompatible step heat wall (u0=0, T_left=100) with mass lumping + Backward Euler satisfies DMP: 0 <= u <= 100
    res_dmp = HeatEquation(V, diffusivity=0.05, bc=DirichletBC(V, 100.0, tag="left")).solve(
        0.0, t_span=(0.0, 0.5), n_steps=25, method="backward_euler", initial_projection="l2", mass_lumping=True
    )
    assert float(np.min(res_dmp.solutions)) >= -1e-12
    assert float(np.max(res_dmp.solutions)) <= 100.0 + 1e-12
    assert float(np.mean(res_dmp.final)) > 15.0

    # 3. 4th-order parabolic biharmonic diffusion: u_t + Delta^2 u = f on curved unit disk (CurvedArgyrisP5 + ClampedBC)
    # u(x, y, t) = exp(-t) * (1 - r^2)^2 => Delta^2 ((1 - r^2)^2) = 64
    u_bi = lambda x, y, t: np.exp(-t) * (1.0 - x**2 - y**2) ** 2
    f_bi = lambda x, y, t: np.exp(-t) * (64.0 - (1.0 - x**2 - y**2) ** 2)
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    V_bi = FunctionSpace(m_d, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    res_bi = solve_parabolic(
        V_bi,
        u0=lambda x, y: (1.0 - x**2 - y**2) ** 2,
        t_span=(0.0, 0.2),
        n_steps=20,
        stiffness_form=BiharmonicForm("hessian"),
        source=f_bi,
        bc=ClampedBC(V_bi, 0.0, tag="outer"),
        method="bdf3",
    )
    assert float(res_bi.compute_errors(u_bi)["Linf_L2"]) < 2e-4


# ---------------------------------------------------------------------------
# 6. Result helpers, save_every/save_times/callback, visualization, and validation
# ---------------------------------------------------------------------------


def test_time_result_helpers_visualization_and_validation():
    """Verify save_every, save_times, callback, probe history, Plotly/Matplotlib viz, and error handling."""
    mesh = structured_rectangle_tri(6, 6)
    V = FunctionSpace(mesh, create_element("P1"))
    u0 = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    seen_steps: list[int] = []
    heat = HeatEquation(V, diffusivity=0.1, bc=DirichletBC(V, 0.0, tag="boundary"))
    res = heat.solve(
        u0,
        t_span=(0.0, 0.4),
        n_steps=10,
        method="bdf2",
        save_every=3,
        callback=lambda step, t, u: seen_steps.append(step),
    )
    assert isinstance(res, TimeDependentResult)
    assert seen_steps == list(range(11))
    # Saved at steps 0, 3, 6, 9, and final step 10
    assert len(res) == 5
    assert abs(float(res.times[-1]) - 0.4) < 1e-15

    # save_times explicit targets
    targets = [0.0, 0.13, 0.27, 0.4]
    res_st = heat.solve(u0, t_span=(0.0, 0.4), n_steps=10, method="tr_bdf2", save_times=targets)
    assert np.allclose(res_st.times, targets, atol=1e-12)

    # res.at(t) & vectorized probe history match evaluate_at_points exactly
    u_mid = res.at(0.2)
    assert u_mid.shape == (V.n_dofs,)
    probes = np.array([[0.5, 0.5], [0.25, 0.75]])
    hist = res.evaluate_at_points(probes, max_deriv=1)
    assert hist["values"].shape == (len(res), 2)
    assert hist["grads"].shape == (len(res), 2, 2)
    ref_final = evaluate_at_points(V, res.final, probes, max_deriv=1)
    assert np.allclose(hist["values"][-1], ref_final["values"], atol=1e-14)
    assert np.allclose(hist["grads"][-1], ref_final["grads"], atol=1e-14)

    # Visualization smoke tests (Plotly animation + Matplotlib snapshot grid)
    fig_p = plot_time_series_plotly(res, subdivisions=3, max_frames=4, title="Heat Test")
    assert len(fig_p.frames) == 4
    assert len(fig_p.layout.sliders[0].steps) == 4

    fig_m = plot_time_series_matplotlib(res, n_snapshots=3, subdivisions=3, show_mesh=True)
    assert len(fig_m.axes) >= 3
    plt.close(fig_m)

    fig_m2 = plot_time_series_matplotlib(res, times=[0.0, 0.2, 0.4], subdivisions=3)
    assert len(fig_m2.axes) >= 3
    plt.close(fig_m2)

    # Validation guards
    with pytest.raises(ValueError, match="exactly one"):
        heat.solve(u0, t_span=(0.0, 1.0))
    with pytest.raises(ValueError, match="exactly one"):
        heat.solve(u0, t_span=(0.0, 1.0), dt=0.1, n_steps=10)
    with pytest.raises(ValueError, match="Unknown parabolic"):
        heat.solve(u0, t_span=(0.0, 1.0), n_steps=5, method="rk99")
    with pytest.raises(ValueError, match="t1 > t0"):
        heat.solve(u0, t_span=(1.0, 0.5), n_steps=5)
    with pytest.raises(ValueError, match="outside saved interval"):
        res.at(0.9)


# ---------------------------------------------------------------------------
# 7. Ultra-weak parabolic / heat equations (same-mesh, cross-mesh, curved, deltas)
# ---------------------------------------------------------------------------


def test_ultra_weak_parabolic_heat_curved_cross_mesh_and_deltas():
    """Verify ultra-weak parabolic HeatEquation across temporal orders, DG spaces, cross-mesh, curved, and deltas."""
    # 1. Exact temporal convergence (1, 2, 3) on DG_P2 + Argyris with nonzero time-dependent Dirichlet & Neumann BCs
    m_u = structured_rectangle_tri(3, 3)
    m_v = structured_rectangle_tri(4, 4)
    U = FunctionSpace(m_u, create_element("DG_P2"))
    V = FunctionSpace(m_v, create_element("Argyris"))

    kappa = 0.25
    omega = 2.0
    rho = lambda x, y: 1.0 + 0.4 * x
    phi1 = lambda x, y: 1.0 + x**2 - 0.5 * y**2 + 0.3 * x * y
    phi2 = lambda x, y: x + 2.0 * y
    u_ex = lambda x, y, t: np.cos(omega * t) * phi1(x, y) + np.sin(omega * t) * phi2(x, y)
    f_src = lambda x, y, t: (
        rho(x, y) * (-omega * np.sin(omega * t) * phi1(x, y) + omega * np.cos(omega * t) * phi2(x, y))
        - kappa * np.cos(omega * t)
    )
    qn_right = lambda x, y, t: kappa * (np.cos(omega * t) * (2.0 * x + 0.3 * y) + np.sin(omega * t))

    bc_uw = CompositeBC(
        U,
        [
            DirichletBC(U, u_ex, tag="left"),
            DirichletBC(U, u_ex, tag="bottom"),
            DirichletBC(U, u_ex, tag="top"),
            NeumannBC(U, qn_right, tag="right"),
        ],
    )
    heat_uw = HeatEquation((U, V), diffusivity=kappa, capacity=rho, source=f_src, bc=bc_uw)

    for method, steps, min_rate in (
        ("backward_euler", (8, 16, 32), 0.95),
        ("crank_nicolson", (8, 16, 32), 1.95),
        ("tr_bdf2", (8, 16, 32), 1.95),
        ("bdf2", (16, 32, 64), 1.90),
        ("bdf3", (8, 16, 32), 2.90),
    ):
        errs = [
            float(heat_uw.solve(phi1, (0.0, 0.8), n_steps=ns, method=method).compute_errors(u_ex)["L2_final"])
            for ns in steps
        ]
        rate = float(np.log2(errs[-2] / errs[-1]))
        assert rate > min_rate, f"Ultra-weak {method}: rate={rate:.3f}, errs={errs}"

    # 2. Optimal O(h^{p+1}) spatial convergence for discontinuous DG_P1 + Argyris
    lam = 2.0 * (np.pi**2) * 0.2
    u_sin = lambda x, y, t: np.exp(-lam * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    u0_sin = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    errs_sp = []
    for n in (4, 8):
        m_n = structured_rectangle_tri(n, n)
        Un = FunctionSpace(m_n, create_element("DG_P1"))
        Vn = FunctionSpace(m_n, create_element("Argyris"))
        res_n = HeatEquation((Un, Vn), diffusivity=0.2, bc=DirichletBC(Un, 0.0, tag="boundary")).solve(
            u0_sin, t_span=(0.0, 0.15), n_steps=20, method="bdf3"
        )
        assert res_n.space is Un
        errs_sp.append(float(res_n.compute_errors(u_sin)["L2_final"]))
    assert float(np.log2(errs_sp[0] / errs_sp[1])) > 1.9

    # 3. Cross-mesh ultra-weak parabolic: Tri DG_P1 + Quad BSQ5 (via solve_parabolic + UltraWeakPoissonForm)
    U_cm = FunctionSpace(structured_rectangle_tri(4, 4), create_element("DG_P1"))
    V_cm = FunctionSpace(structured_rectangle_quad(5, 5), create_element("BSQ5"))
    res_cm = solve_parabolic(
        (U_cm, V_cm),
        u0=phi1,
        t_span=(0.0, 0.4),
        n_steps=16,
        stiffness_form=UltraWeakPoissonForm(),
        source=lambda x, y, t: (
            (-omega * np.sin(omega * t) * phi1(x, y) + omega * np.cos(omega * t) * phi2(x, y)) - np.cos(omega * t)
        ),
        bc=DirichletBC(U_cm, u_ex, tag="boundary"),
        method="bdf3",
    )
    assert float(res_cm.compute_errors(u_ex)["Linf_L2"]) < 2e-2

    # 4. Curved disk Quad DG_Q1 + Tri CurvedArgyrisP5 with boundary Dirac-delta Neumann flux & zero Dirichlet
    m_q = gmsh_disk(
        order=1,
        radius=1.0,
        transfinite_n=4,
        transfinite_radial_n=4,
        to_quads=True,
        boundary_split={"neu": [0, 1], "dir": [2, 3]},
    )
    m_t = split_double_boundary_cells(
        gmsh_disk(
            order=1,
            radius=1.0,
            transfinite_n=4,
            transfinite_radial_n=4,
            to_quads=False,
            boundary_split={"neu": [0, 1], "dir": [2, 3]},
        ),
        tag="boundary",
    )
    gm_q = BernadouCurvedMap(m_q, CircleBoundary(1.0), degree=5, tag="boundary")
    gm_t = BernadouCurvedMap(m_t, CircleBoundary(1.0), degree=5, tag="boundary")
    U_cd = FunctionSpace(m_q, create_element("DG_Q1"), geometry_map=gm_q)
    V_cd = FunctionSpace(m_t, create_element("CurvedArgyrisP5"), geometry_map=gm_t)

    bc_delta = [DirichletBC(U_cd, 0.0, tag="dir"), NeumannBC(U_cd, points=[0.0, 1.0], weights=1.0, tag="neu")]
    res_cd = HeatEquation((U_cd, V_cd), diffusivity=1.0, source=0.0, bc=bc_delta).solve(
        u0=0.0, t_span=(0.0, 1.5), dt=0.05, method="bdf2"
    )
    # Approaches stationary Green's function at t=1.5 (>0 everywhere interior, hotter near (0,1) than (0,-0.8))
    probes = np.array([[0.0, 0.8], [0.0, 0.0], [0.0, -0.8]])
    vals_cd = res_cd.evaluate_at_points(probes)["values"][-1]
    assert float(vals_cd[0]) > float(vals_cd[1]) > float(vals_cd[2]) > 0.0
