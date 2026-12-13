"""Comprehensive tests for time-dependent second-order hyperbolic PDE solvers (2D/3D wave & plates)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import j0, jn_zeros

from fem import (
    AbsorbingBC,
    BernadouCurvedMap,
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    CompositeBC,
    CurveSourceLinearForm,
    DirichletBC,
    FunctionSpace,
    HeatEquation,
    HyperbolicProblem,
    IsoparametricMap,
    MassForm,
    NeumannBC,
    ParabolicProblem,
    PeriodicBC,
    PointSourceLinearForm,
    PoissonForm,
    RobinBC,
    SimplySupportedBC,
    SourceLinearForm,
    TimeDependentResult,
    UltraWeakPoissonForm,
    WaveEquation,
    assemble_system,
    create_element,
    estimate_cfl_dt,
    plot_time_series_matplotlib,
    plot_time_series_plotly,
    solve_hyperbolic,
)
from fem.mesh import (
    gmsh_disk,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)

# ---------------------------------------------------------------------------
# 1. Temporal convergence for all integrators with time-dependent Dirichlet BC
# ---------------------------------------------------------------------------


def test_hyperbolic_temporal_convergence_all_methods_with_time_dependent_dirichlet():
    """Verify exact temporal convergence rates for Newmark, Generalized-alpha, HHT-alpha, Bathe, Leapfrog, and RK4."""
    c = 1.5
    u_ex = lambda x, y, t: (x**2 + y**2) * np.cos(2.0 * t) + (x - y) * np.sin(3.0 * t)
    v_ex = lambda x, y, t: -2.0 * (x**2 + y**2) * np.sin(2.0 * t) + 3.0 * (x - y) * np.cos(3.0 * t)
    f_ex = lambda x, y, t: (-4.0 * (x**2 + y**2) - 4.0 * c**2) * np.cos(2.0 * t) - 9.0 * (x - y) * np.sin(3.0 * t)
    u0 = lambda x, y: u_ex(x, y, 0.0)
    v0 = lambda x, y: v_ex(x, y, 0.0)

    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))
    bc = DirichletBC(V, u_ex, tag="boundary")
    prob = WaveEquation(V, wave_speed=c, source=f_ex, bc=bc)

    for method, kw, n_pair, min_rate in (
        ("newmark", {}, (20, 40), 1.85),
        ("generalized_alpha", {"rho_inf": 0.8}, (20, 40), 1.85),
        ("generalized_alpha", {"rho_inf": 0.0}, (80, 160), 1.80),
        ("hht_alpha", {"alpha_f": 0.1}, (30, 60), 1.80),
        ("bathe", {}, (20, 40), 1.90),
        ("leapfrog", {}, (80, 160), 1.95),
        ("rk4", {}, (60, 120), 3.85),
    ):
        errs_u, errs_v = [], []
        for ns in n_pair:
            res = prob.solve(u0, v0, (0.0, 1.0), n_steps=ns, method=method, **kw)
            assert isinstance(res, TimeDependentResult)
            assert res.velocities is not None and res.accelerations is not None
            errs_u.append(res.compute_errors(u_ex)["L2_final"])
            errs_v.append(res.velocity_result().compute_errors(v_ex)["L2_final"])
        assert np.log2(errs_u[0] / errs_u[1]) > min_rate, f"{method} u rate too low: {errs_u}"
        assert np.log2(errs_v[0] / errs_v[1]) > min_rate - 0.1, f"{method} v rate too low: {errs_v}"

    # Verify Fox-Goodwin custom Newmark (beta=1/12, gamma=0.5) achieves 4th-order when within its CFL limit (w_max*dt <= sqrt(6))
    V_s = FunctionSpace(structured_rectangle_tri(2, 2), create_element("P2"))
    prob_fg = WaveEquation(
        V_s,
        wave_speed=1.0,
        source=lambda x, y, t: (-9.0 * (x**2 + y**2) - 4.0) * np.cos(3.0 * t),
        bc=DirichletBC(V_s, lambda x, y, t: (x**2 + y**2) * np.cos(3.0 * t)),
    )
    u_fg = lambda x, y, t: (x**2 + y**2) * np.cos(3.0 * t)
    e_fg = [
        prob_fg.solve(
            lambda x, y: x**2 + y**2, 0.0, (0.0, 1.0), n_steps=ns, method="newmark", beta=1.0 / 12.0, gamma=0.5
        ).compute_errors(u_fg)["L2_final"]
        for ns in (50, 100)
    ]
    assert np.log2(e_fg[0] / e_fg[1]) > 3.7

    # Functional shortcut solve_hyperbolic matches HyperbolicProblem.solve identically
    res_class = HyperbolicProblem(V, stiffness_form=PoissonForm(kappa=c**2), source=f_ex, bc=bc).solve(
        u0, v0, (0.0, 0.4), n_steps=16, method="bathe"
    )
    res_fn = solve_hyperbolic(
        V, u0, v0, (0.0, 0.4), n_steps=16, stiffness_form=PoissonForm(kappa=c**2), source=f_ex, bc=bc, method="bathe"
    )
    assert np.allclose(res_fn.final, res_class.final, atol=1e-13)
    assert np.allclose(res_fn.final_velocity, res_class.final_velocity, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Spatial convergence: 2D tri/quad, DG SIPG/RDG-P0, curved disk, 3D cube, mass lumping & CFL
# ---------------------------------------------------------------------------


def test_wave_equation_spatial_convergence_2d_dg_curved_and_3d():
    """Verify optimal spatial convergence across CG, DG SIPG, DG RDG-P0, curved disk, 3D cube, and lumped leapfrog."""
    c = 1.2
    omega = c * np.pi * np.sqrt(2.0)
    u_ex = lambda x, y, t: np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(omega * t)
    v_ex = lambda x, y, t: -omega * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(omega * t)
    u0 = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    # 2D P1 (tri), Q1 (quad), DG_P1 (SIPG), DG_P0 (RDG-P0)
    for el_name, mesh_fn, n_pair, t_end, min_rate in (
        ("P1", structured_rectangle_tri, (4, 8), 0.4, 1.85),
        ("Q1", structured_rectangle_quad, (4, 8), 0.4, 1.85),
        ("DG_P1", structured_rectangle_tri, (4, 8), 0.4, 1.80),
        ("DG_P0", structured_rectangle_tri, (6, 12), 0.15, 0.85),
    ):
        errs = []
        for n in n_pair:
            m = mesh_fn(n, n)
            V = FunctionSpace(m, create_element(el_name))
            res = WaveEquation(V, wave_speed=c, bc=DirichletBC(V, 0.0)).solve(
                u0, 0.0, (0.0, t_end), n_steps=40, method="newmark"
            )
            errs.append(res.compute_errors(u_ex)["L2_final"])
        assert np.log2(errs[0] / errs[1]) > min_rate, f"{el_name} spatial rate too low: {errs}"

    # Explicit lumped-mass Leapfrog on Q1 with estimate_cfl_dt (geometric & exact)
    m10 = structured_rectangle_quad(10, 10)
    Vq10 = FunctionSpace(m10, create_element("Q1"))
    dt_est = estimate_cfl_dt(Vq10, wave_speed=c, mass_lumping=True, method="leapfrog", safety=0.8)
    dt_exact = estimate_cfl_dt(
        Vq10, wave_speed=c, mass_lumping=True, method="leapfrog", safety=0.9, exact=True, bc=DirichletBC(Vq10, 0.0)
    )
    assert dt_est > 0.0 and dt_exact > 0.0 and dt_est <= 1.5 * dt_exact
    res_lf = WaveEquation(Vq10, wave_speed=c, bc=DirichletBC(Vq10, 0.0)).solve(
        u0, 0.0, (0.0, 0.5), dt=min(dt_est, 0.8 * dt_exact), method="leapfrog", mass_lumping=True
    )
    assert res_lf.compute_errors(u_ex)["L2_final"] < 2.5e-2
    assert res_lf.velocity_result().compute_errors(v_ex)["L2_final"] < 1.2e-1

    # Curved unit disk: exact radial Bessel eigenmode J_0(alpha_1 * r) * cos(alpha_1 * c * t)
    alpha1 = float(jn_zeros(0, 1)[0])
    u_disk = lambda x, y, t: j0(alpha1 * np.hypot(x, y)) * np.cos(alpha1 * c * t)
    m_d = gmsh_disk(radius=1.0, mesh_size=0.35, order=2)
    V_d = FunctionSpace(m_d, create_element("P2"))
    res_d = WaveEquation(V_d, wave_speed=c, bc=DirichletBC(V_d, 0.0, tag="outer")).solve(
        lambda x, y: j0(alpha1 * np.hypot(x, y)), 0.0, (0.0, 0.5), n_steps=40, method="newmark"
    )
    assert res_d.compute_errors(u_disk)["L2_final"] < 5e-3

    # 3D unit cube wave equation: sin(pi x) sin(pi y) sin(pi z) cos(sqrt(3) pi t)
    w3 = np.pi * np.sqrt(3.0)
    u_3d = lambda x, y, z, t: np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z) * np.cos(w3 * t)
    m3 = structured_box_tet(4, 4, 4)
    V3 = FunctionSpace(m3, create_element("P1_3D"))
    res_3d = WaveEquation(V3, wave_speed=1.0, bc=DirichletBC(V3, 0.0)).solve(
        lambda x, y, z: np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z),
        0.0,
        (0.0, 0.3),
        n_steps=20,
        method="newmark",
    )
    assert res_3d.compute_errors(u_3d)["L2_final"] < 8e-2


# ---------------------------------------------------------------------------
# 3. Energy conservation, numerical dissipation, and Sommerfeld AbsorbingBC
# ---------------------------------------------------------------------------


def test_wave_energy_conservation_dissipation_and_absorbing_bc():
    """Verify exact energy conservation (Newmark), symplectic stability (Leapfrog), damping (Bathe/Gen-alpha), and AbsorbingBC."""
    mesh = structured_rectangle_tri(8, 8)
    V = FunctionSpace(mesh, create_element("P1"))
    u0_mode = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    prob = WaveEquation(V, wave_speed=1.0, bc=DirichletBC(V, 0.0))

    # 1. Exact discrete energy conservation for Average-Acceleration Newmark
    res_nm = prob.solve(u0_mode, 0.0, (0.0, 1.5), n_steps=60, method="newmark")
    assert res_nm.energies is not None
    assert np.max(np.abs(res_nm.energies - res_nm.energies[0])) / res_nm.energies[0] < 1e-13

    # 2. Bounded symplectic energy (no blowup or secular drift) for lumped Leapfrog
    dt_lf = estimate_cfl_dt(V, wave_speed=1.0, mass_lumping=True, exact=True, safety=0.8, bc=DirichletBC(V, 0.0))
    res_lf = prob.solve(u0_mode, 0.0, (0.0, 1.5), dt=dt_lf, method="leapfrog", mass_lumping=True)
    assert res_lf.energies is not None
    assert np.max(np.abs(res_lf.energies - res_lf.energies[0])) / res_lf.energies[0] < 5e-2

    # 3. Monotonic energy decay for Bathe and Generalized-alpha (rho_inf=0.0) on coarse steps
    u0_rough = lambda x, y: np.exp(-60.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    res_ga = prob.solve(u0_rough, 0.0, (0.0, 0.5), n_steps=10, method="generalized_alpha", rho_inf=0.0)
    res_ba = prob.solve(u0_rough, 0.0, (0.0, 0.5), n_steps=10, method="bathe")
    assert res_ga.energies is not None and res_ga.energies[-1] < res_ga.energies[0]
    assert res_ba.energies is not None and res_ba.energies[-1] < res_ba.energies[0]

    # 4. Sommerfeld AbsorbingBC: exact 1D-in-2D outgoing plane wave u = sin(2*pi*(x - c*t)) with ZERO reflection!
    c = 1.3
    k_w = 2.0 * np.pi
    u_pw = lambda x, y, t: np.sin(k_w * (x - c * t))
    v_pw = lambda x, y, t: -c * k_w * np.cos(k_w * (x - c * t))
    V_pw = FunctionSpace(structured_rectangle_quad(12, 4), create_element("Q2"))
    # On right (x=1, n=(1,0)): c^2 u_x + c u_t = c^2 k cos - c^2 k cos = 0 identically!
    bcs_pw = [
        DirichletBC(V_pw, u_pw, tag="left"),
        AbsorbingBC(V_pw, tag="right"),
        NeumannBC(V_pw, 0.0, tag="bottom"),
        NeumannBC(V_pw, 0.0, tag="top"),
    ]
    res_pw = WaveEquation(V_pw, wave_speed=c, bc=bcs_pw).solve(
        lambda x, y: u_pw(x, y, 0.0), lambda x, y: v_pw(x, y, 0.0), (0.0, 0.8), n_steps=64, method="newmark"
    )
    assert res_pw.compute_errors(u_pw)["L2_final"] < 5e-3

    # 5. 2D Gaussian pulse radiates >98% of its energy out through AbsorbingBC vs 100% conserved with reflecting walls
    res_ref = WaveEquation(V, wave_speed=1.0, bc=None).solve(u0_rough, 0.0, (0.0, 1.5), n_steps=60, method="newmark")
    res_abc = WaveEquation(V, wave_speed=1.0, bc=AbsorbingBC(V, tag="boundary")).solve(
        u0_rough, 0.0, (0.0, 1.5), n_steps=60, method="newmark"
    )
    assert res_ref.energies is not None and res_abc.energies is not None
    assert abs(res_ref.energies[-1] - res_ref.energies[0]) / res_ref.energies[0] < 1e-12
    assert res_abc.energies[-1] / res_abc.energies[0] < 0.02

    # 6. Single-slit diffraction on recombined quad mesh with embedded slit walls (triggers Gmsh quad fallback cleanly)
    from fem.mesh import gmsh_rectangle

    m_slit = gmsh_rectangle(
        x_bounds=(0.0, 1.5),
        y_bounds=(0.0, 1.0),
        mesh_size=0.08,
        embed_curves={"wall_b": ([(0.5, 0.0), (0.5, 0.45)], 0.04), "wall_t": ([(0.5, 0.55), (0.5, 1.0)], 0.04)},
        to_quads=True,
    )
    assert m_slit.cell_type == "quad"
    V_sl = FunctionSpace(m_slit, create_element("Q1"))
    bcs_sl = [
        DirichletBC(V_sl, lambda x, y, t: np.tanh(12.0 * t) ** 2 * np.sin(20.0 * t), tag="left"),
        DirichletBC(V_sl, 0.0, tag="wall_b"),
        DirichletBC(V_sl, 0.0, tag="wall_t"),
        AbsorbingBC(V_sl, tag="right"),
        AbsorbingBC(V_sl, tag="top"),
        AbsorbingBC(V_sl, tag="bottom"),
    ]
    res_sl = WaveEquation(V_sl, wave_speed=1.0, bc=bcs_sl).solve(0.0, 0.0, (0.0, 0.9), n_steps=30, method="newmark")
    vals_sl = res_sl.evaluate_at_points([[0.75, 0.5], [0.75, 0.75], [0.75, 0.25]], times=[0.9])["values"][0]
    assert np.all(np.isfinite(vals_sl)) and abs(float(vals_sl[0])) > 1e-2
    assert abs(float(vals_sl[1]) - float(vals_sl[2])) < 5e-2


# ---------------------------------------------------------------------------
# 4. Damped/telegrapher's, Klein-Gordon, variable/anisotropic, Periodic, Nitsche, Lagrange, Point/Curve sources
# ---------------------------------------------------------------------------


def test_wave_damping_variable_anisotropic_klein_gordon_and_general_bcs():
    """Verify viscous damping, Klein-Gordon, anisotropic tensor, PeriodicBC, Nitsche/Lagrange BCs, and delta sources."""
    mesh = structured_rectangle_tri(8, 8)
    V = FunctionSpace(mesh, create_element("P2"))

    # 1. Telegrapher's / viscously damped + Klein-Gordon wave:
    # rho u_tt + sigma u_t - c^2 Delta u + r u = 0, u = exp(-gamma_d t) cos(w_d t) sin(pi x) sin(pi y)
    rho, sigma, c, r = 1.5, 1.2, 1.0, 2.0
    gam_d = sigma / (2.0 * rho)
    w_d = float(np.sqrt((2.0 * np.pi**2 * c**2 + r) / rho - gam_d**2))
    u_kg = lambda x, y, t: np.exp(-gam_d * t) * np.cos(w_d * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    v_kg0 = lambda x, y: -gam_d * np.sin(np.pi * x) * np.sin(np.pi * y)

    res_kg = WaveEquation(
        V, wave_speed=c, density=rho, damping=sigma, reaction=r, bc=DirichletBC(V, 0.0, method="nitsche")
    ).solve(lambda x, y: u_kg(x, y, 0.0), v_kg0, (0.0, 0.6), n_steps=40, method="newmark")
    assert res_kg.compute_errors(u_kg)["L2_final"] < 3e-3

    # 2. Variable speed c(x,y) + variable density rho(x,y) + Rayleigh damping (alpha_M, beta_K) + Lagrange multiplier BC
    u_var = lambda x, y, t: np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(2.0 * t)
    v_var = lambda x, y, t: -2.0 * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(2.0 * t)
    rho_fn = lambda x, y: 1.0 + 0.5 * x
    c_fn = lambda x, y: 1.0 + 0.3 * y  # c^2 = (1 + 0.3 y)^2, d(c^2)/dy = 0.6 (1 + 0.3 y)

    def f_var(x, y, t):
        sxy = np.sin(np.pi * x) * np.sin(np.pi * y)
        u_t = -2.0 * sxy * np.sin(2.0 * t)
        u_tt = -4.0 * sxy * np.cos(2.0 * t)
        c2 = (1.0 + 0.3 * y) ** 2
        dc2_dy = 0.6 * (1.0 + 0.3 * y)
        div_c2_grad = c2 * (-2.0 * np.pi**2 * sxy) + dc2_dy * (np.pi * np.sin(np.pi * x) * np.cos(np.pi * y))
        a_u = -div_c2_grad * np.cos(2.0 * t)
        a_ut = -div_c2_grad * (-2.0 * np.sin(2.0 * t))
        # Rayleigh C = 0.2 M + 0.01 A
        return rho_fn(x, y) * (u_tt + 0.2 * u_t) + a_u + 0.01 * a_ut

    V_p1 = FunctionSpace(mesh, create_element("P1"))
    res_var = WaveEquation(
        V_p1,
        wave_speed=c_fn,
        density=rho_fn,
        rayleigh=(0.2, 0.01),
        source=f_var,
        bc=DirichletBC(V_p1, 0.0, method="lagrange"),
    ).solve(lambda x, y: u_var(x, y, 0.0), 0.0, (0.0, 0.5), n_steps=25, method="generalized_alpha", rho_inf=0.8)
    assert res_var.compute_errors(u_var)["L2_final"] < 3e-2

    # 3. Anisotropic stiffness tensor K = diag(1.0, 4.0) with PeriodicBC traveling wave on torus [0, 1]^2
    K_aniso = np.array([[1.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    # u = cos(2*pi*x + 2*pi*y - omega_p * t): omega_p^2 = 1*(2pi)^2 + 4*(2pi)^2 = 20*pi^2
    w_p = 2.0 * np.pi * np.sqrt(5.0)
    u_per = lambda x, y, t: np.cos(2.0 * np.pi * (x + y) - w_p * t)
    v_per0 = lambda x, y: w_p * np.sin(2.0 * np.pi * (x + y))
    bc_per = PeriodicBC(V, pairs=[("left", "right"), ("bottom", "top")])
    res_per = WaveEquation(V, stiffness_tensor=K_aniso, bc=bc_per).solve(
        lambda x, y: u_per(x, y, 0.0), v_per0, (0.0, 0.4), n_steps=40, method="newmark"
    )
    assert res_per.compute_errors(u_per)["L2_final"] < 2e-2

    # 4. Time-dependent PointSourceLinearForm & CurveSourceLinearForm wave excitation + RobinBC
    src_pulse = lambda t: PointSourceLinearForm([0.5, 0.5], weights=float(np.sin(4.0 * np.pi * t)))
    res_pt = WaveEquation(V_p1, wave_speed=1.0, source=src_pulse, bc=RobinBC(V_p1, alpha=2.0, value=0.0)).solve(
        0.0, CurveSourceLinearForm.from_segment([0.3, 0.5], [0.7, 0.5], g=1.0), (0.0, 0.3), n_steps=15, method="bathe"
    )
    assert np.all(np.isfinite(res_pt.final)) and np.max(np.abs(res_pt.final)) > 1e-3


# ---------------------------------------------------------------------------
# 5. 4th-order Kirchhoff-Love vibrating plate (straight & curved C1 elements)
# ---------------------------------------------------------------------------


def test_4th_order_vibrating_kirchhoff_plate():
    """Verify HyperbolicProblem with BiharmonicForm solves vibrating simply-supported & clamped plates accurately."""
    # Simply-supported rectangular plate: (1/D) u_tt + Delta^2 u = 0, u = sin(pi x) sin(pi y) cos(omega t)
    D = 0.05
    omega_pl = float(np.sqrt(D) * 2.0 * np.pi**2)
    u_pl = lambda x, y, t: np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(omega_pl * t)

    m4 = structured_rectangle_tri(4, 4)
    V_arg = FunctionSpace(m4, create_element("Argyris"))
    res_ss = HyperbolicProblem(
        V_arg,
        stiffness_form=BiharmonicForm("hessian"),
        mass_form=MassForm(coeff=1.0 / D),
        bc=SimplySupportedBC(V_arg, 0.0),
    ).solve(lambda x, y: u_pl(x, y, 0.0), 0.0, (0.0, 0.5), n_steps=40, method="newmark")
    assert res_ss.compute_errors(u_pl)["L2_final"] < 5e-3
    assert res_ss.energies is not None
    assert np.max(np.abs(res_ss.energies - res_ss.energies[0])) / res_ss.energies[0] < 1e-12

    # Clamped curved disk vibrating plate with manufactured mode u(x,y,t) = (1 - r^2)^2 cos(2 t)
    # (1/D_c) u_tt + Delta^2 u = f / D_c, Delta^2((1 - r^2)^2) = 64
    D_c = 0.1
    u_cd = lambda x, y, t: ((1.0 - x**2 - y**2) ** 2) * np.cos(2.0 * t)
    f_cd = lambda x, y, t: ((-4.0 / D_c) * ((1.0 - x**2 - y**2) ** 2) + 64.0) * np.cos(2.0 * t)
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.45), tag="outer")
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    V_cd = FunctionSpace(m_d, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    res_cd = HyperbolicProblem(
        V_cd,
        stiffness_form=BiharmonicForm("hessian"),
        mass_form=MassForm(coeff=1.0 / D_c),
        source=f_cd,
        bc=ClampedBC(V_cd, 0.0, tag="outer"),
    ).solve(lambda x, y: (1.0 - x**2 - y**2) ** 2, 0.0, (0.0, 0.4), n_steps=20, method="newmark")
    assert res_cd.compute_errors(u_cd)["L2_final"] < 2e-3


# ---------------------------------------------------------------------------
# 6. Ultra-weak (very weak) wave equation on straight, curved, and rough data
# ---------------------------------------------------------------------------


def test_ultra_weak_wave_equation_curved_and_rough_data():
    """Verify ultra-weak WaveEquation((U, V), ...) converges on straight & curved meshes with rough/inhomogeneous BCs."""
    c = 1.2
    omega = c * np.pi * np.sqrt(2.0)
    u_st = lambda x, y, t: np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(omega * t)
    u0 = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    # 1. Straight triangle mesh: DG_P1 trial + Argyris test (Newmark & Bathe)
    m6 = structured_rectangle_tri(6, 6)
    U1 = FunctionSpace(m6, create_element("DG_P1"))
    V_arg = FunctionSpace(m6, create_element("Argyris"))
    prob_uw = WaveEquation((U1, V_arg), wave_speed=c, bc=DirichletBC(U1, 0.0))
    res_nm = prob_uw.solve(u0, 0.0, (0.0, 0.4), n_steps=24, method="newmark")
    res_ba = prob_uw.solve(u0, 0.0, (0.0, 0.4), n_steps=24, method="bathe")
    assert res_nm.energies is None
    assert res_nm.compute_errors(u_st)["L2_final"] < 1.5e-2
    assert res_ba.compute_errors(u_st)["L2_final"] < 1.5e-2

    # 2. Damped ultra-weak wave with time-dependent inhomogeneous Dirichlet + Neumann BCs
    # u(x,y,t) = (x^2 + y) cos(2t) -> u_tt = -4(x^2+y)cos(2t), u_t = -2(x^2+y)sin(2t), -Delta u = -2 cos(2t)
    sigma = 0.5
    u_inh = lambda x, y, t: (x**2 + y) * np.cos(2.0 * t)
    f_inh = lambda x, y, t: (-4.0 * (x**2 + y) - 2.0) * np.cos(2.0 * t) - 2.0 * sigma * (x**2 + y) * np.sin(2.0 * t)
    m4 = structured_rectangle_tri(4, 4)
    U_p1 = FunctionSpace(m4, create_element("DG_P1"))
    V_a4 = FunctionSpace(m4, create_element("Argyris"))
    bcs_uw = [
        DirichletBC(U_p1, u_inh, tag="left"),
        DirichletBC(U_p1, u_inh, tag="bottom"),
        DirichletBC(U_p1, u_inh, tag="top"),
        NeumannBC(U_p1, lambda x, y, t: 2.0 * np.cos(2.0 * t), tag="right"),
    ]
    res_inh = WaveEquation((U_p1, V_a4), wave_speed=1.0, damping=sigma, source=f_inh, bc=bcs_uw).solve(
        lambda x, y: x**2 + y, 0.0, (0.0, 0.4), n_steps=24, method="newmark"
    )
    assert res_inh.compute_errors(u_inh)["L2_final"] < 2e-2

    # 3. Curved disk ultra-weak wave (DG_P1 + CurvedArgyrisP5) with exact Bessel eigenmode
    alpha1 = float(jn_zeros(0, 1)[0])
    u_disk = lambda x, y, t: j0(alpha1 * np.hypot(x, y)) * np.cos(alpha1 * t)
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    U_d = FunctionSpace(m_d, create_element("DG_P1"), geometry_map=gmap)
    V_d = FunctionSpace(m_d, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    res_cd = WaveEquation((U_d, V_d), wave_speed=1.0, bc=DirichletBC(U_d, 0.0, tag="outer")).solve(
        lambda x, y: j0(alpha1 * np.hypot(x, y)), 0.0, (0.0, 0.3), n_steps=18, method="newmark"
    )
    assert res_cd.compute_errors(u_disk)["L2_final"] < 2.5e-2


# ---------------------------------------------------------------------------
# 7. Result helpers, visualization, and validation / error handling
# ---------------------------------------------------------------------------


def test_hyperbolic_result_helpers_visualization_and_validation():
    """Verify TimeDependentResult velocity/energy/plotting helpers and comprehensive input validation."""
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P1"))
    prob = WaveEquation(V, wave_speed=1.0, bc=DirichletBC(V, 0.0))

    steps_seen: list[int] = []
    res = prob.solve(
        lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y),
        0.0,
        (0.0, 0.4),
        n_steps=10,
        save_every=2,
        method="newmark",
        callback=lambda k, t, u, v: steps_seen.append(k),
    )
    assert steps_seen == list(range(11))
    assert res.n_saved == 6
    assert res.initial_velocity is not None and res.final_velocity is not None
    v_mid = res.velocity_at(0.2)
    assert v_mid.shape == (V.n_dofs,)

    # save_times interpolation
    res_st = prob.solve(
        lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y),
        0.0,
        (0.0, 0.4),
        n_steps=8,
        save_times=[0.0, 0.125, 0.4],
        method="newmark",
    )
    assert np.allclose(res_st.times, [0.0, 0.125, 0.4])
    assert res_st.velocities is not None and res_st.velocities.shape == (3, V.n_dofs)

    # Probe evaluation & Plotly/Matplotlib animations work seamlessly on hyperbolic TimeDependentResult
    probe = res.evaluate_at_points([[0.5, 0.5], [0.25, 0.25]])
    assert probe["values"].shape == (res.n_saved, 2)
    fig_pl = plot_time_series_plotly(res, subdivisions=2, max_frames=4)
    assert len(fig_pl.frames) == 4
    fig_mpl = plot_time_series_matplotlib(res, subdivisions=2, n_snapshots=3)
    plt.close(fig_mpl)

    # Validation checks
    with pytest.raises(ValueError, match="Unknown hyperbolic"):
        prob.solve(0.0, 0.0, (0.0, 0.1), n_steps=2, method="bdf5")
    with pytest.raises(ValueError, match="rho_inf"):
        prob.solve(0.0, 0.0, (0.0, 0.1), n_steps=2, method="generalized_alpha", rho_inf=1.5)
    with pytest.raises(ValueError, match="alpha_f"):
        prob.solve(0.0, 0.0, (0.0, 0.1), n_steps=2, method="hht_alpha", alpha_f=0.5)
    with pytest.raises(ValueError, match="wave_speed must be > 0"):
        WaveEquation(V, wave_speed=-1.0)
    with pytest.raises(ValueError, match="Specify either"):
        WaveEquation(V, wave_speed=2.0, stiffness_tensor=np.eye(2))
    with pytest.raises(ValueError, match="Rayleigh"):
        HyperbolicProblem(V, rayleigh=(-0.1, 0.0))

    # AbsorbingBC rejected cleanly in stationary apply() and ParabolicProblem / HeatEquation
    abc = AbsorbingBC(V, tag="boundary")
    A_st, b_st = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
    with pytest.raises(ValueError, match="hyperbolic"):
        abc.apply(A_st, b_st)
    with pytest.raises(ValueError, match="hyperbolic"):
        CompositeBC(V, [abc]).apply(A_st, b_st)
    with pytest.raises(ValueError, match="AbsorbingBC"):
        HeatEquation(V, bc=abc).solve(0.0, (0.0, 0.1), n_steps=2)

    # Explicit leapfrog/rk4 reject LagrangeMultiplierDirichletBC cleanly
    prob_lag = WaveEquation(V, bc=DirichletBC(V, 0.0, method="lagrange"))
    with pytest.raises(ValueError, match="LagrangeMultiplierDirichletBC"):
        prob_lag.solve(0.0, 0.0, (0.0, 0.1), n_steps=2, method="leapfrog")

    # Ultra-weak hyperbolic rejects mass_lumping=True cleanly
    V_arg = FunctionSpace(mesh, create_element("Argyris"))
    U_dg = FunctionSpace(mesh, create_element("DG_P1"))
    with pytest.raises(ValueError, match="mass_lumping"):
        WaveEquation((U_dg, V_arg)).solve(0.0, 0.0, (0.0, 0.1), n_steps=2, mass_lumping=True)

    # Parabolic TimeDependentResult raises clearly on velocity_at / velocity_result
    res_heat = ParabolicProblem(V, bc=DirichletBC(V, 0.0)).solve(0.0, (0.0, 0.1), n_steps=2)
    with pytest.raises(ValueError, match="velocity history"):
        res_heat.velocity_result()
