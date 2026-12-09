"""Comprehensive tests for ultra-weak (very weak) Poisson and Biharmonic formulations."""

from __future__ import annotations

import numpy as np
import pytest

from fem import (
    BendingMomentBC,
    BernadouCurvedMap,
    CircleBoundary,
    ClampedBC,
    CompositeBC,
    CurveSourceLinearForm,
    DirichletBC,
    FunctionSpace,
    NeumannBC,
    PointSourceLinearForm,
    RobinBC,
    SimplySupportedBC,
    SourceLinearForm,
    UltraWeakBiharmonicForm,
    UltraWeakPoissonForm,
    UltraWeakResult,
    VeryWeakBiharmonicForm,
    VeryWeakPoissonForm,
    assemble_matrix,
    assemble_system,
    compute_errors,
    create_element,
    evaluate_at_points,
    solve_linear,
)
from fem.mesh import (
    gmsh_disk,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)

# ---------------------------------------------------------------------------
# 1. Ultra-Weak Poisson: optimal L2 rates, assemble_system & exact polynomials
# ---------------------------------------------------------------------------


def test_ultra_weak_poisson_optimal_l2_convergence_and_exactness():
    """Verify optimal O(h^{p+1}) L2 convergence across DG/CG/nonconforming trial spaces and exact reproduction."""
    assert VeryWeakPoissonForm is UltraWeakPoissonForm
    assert VeryWeakBiharmonicForm is UltraWeakBiharmonicForm

    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y) + 0.25 * (x**2 + y**2)
    f_ex = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y) - 1.0
    lf_ex = SourceLinearForm(f_ex)

    # Triangle meshes with Argyris H2 test space (DG_P0, DG_P1, P1, P2, CR)
    for u_name, min_rate in (("DG_P0", 0.9), ("DG_P1", 1.9), ("P1", 1.9), ("P2", 2.8), ("CR", 1.9)):
        errs = []
        res_norms = []
        for n in (4, 8):
            m = structured_rectangle_tri(n, n)
            V = FunctionSpace(m, create_element("Argyris"))
            U = FunctionSpace(m, create_element(u_name))
            bc = DirichletBC(U, u_ex, tag="boundary")
            res = UltraWeakPoissonForm().solve(U, V, lf_ex, bc=bc)
            assert isinstance(res, UltraWeakResult)
            errs.append(compute_errors(U, res.u, u_ex)["L2"])
            res_norms.append(res.residual_norm)
        assert np.log2(errs[0] / errs[1]) > min_rate
        assert res_norms[1] < res_norms[0]

    # Quad meshes with BSQ5 H2 test space (DG_Q0, DG_Q1, Q1, RannacherTurek)
    for u_name, min_rate in (("DG_Q0", 0.9), ("DG_Q1", 1.9), ("Q1", 1.9), ("RannacherTurek", 1.9)):
        errs = []
        for n in (4, 8):
            m = structured_rectangle_quad(n, n)
            V = FunctionSpace(m, create_element("BSQ5"))
            U = FunctionSpace(m, create_element(u_name))
            res = UltraWeakPoissonForm().solve(U, V, lf_ex, bc=DirichletBC(V, u_ex, tag="boundary"))
            errs.append(compute_errors(U, res.u, u_ex)["L2"])
        assert np.log2(errs[0] / errs[1]) > min_rate

    # Exact polynomial reproduction via BOTH form.solve() and assemble_system((U, V), ...) + solve_linear()
    m4 = structured_rectangle_tri(4, 4)
    V4 = FunctionSpace(m4, create_element("Argyris"))
    U_p2 = FunctionSpace(m4, create_element("P2"))
    u_poly = lambda x, y: 1.0 + 2.0 * x - 3.0 * y + x**2 - y**2 + 0.5 * x * y
    form_uw = UltraWeakPoissonForm()
    bc_poly = DirichletBC(U_p2, u_poly, tag="boundary")
    res_poly = form_uw.solve(U_p2, V4, bc=bc_poly)
    assert compute_errors(U_p2, res_poly.u, u_poly)["L2"] < 1e-12
    assert res_poly.residual_norm < 1e-11

    K_sys, rhs_sys = assemble_system((U_p2, V4), form_uw, None, bc=bc_poly)
    K_mat = assemble_matrix((U_p2, V4), form_uw, bc=bc_poly)
    assert (K_sys - K_mat).nnz == 0
    u_via_sys = form_uw.extract(solve_linear(K_sys, rhs_sys, preconditioner="ruiz"), U_p2)
    assert np.allclose(u_via_sys, res_poly.u, atol=1e-12)

    # Full H2 test norm and regularized adjoint norm also converge accurately
    U_p1 = FunctionSpace(m4, create_element("DG_P1"))
    bc_p1 = DirichletBC(U_p1, u_ex, tag="boundary")
    res_h2 = UltraWeakPoissonForm(test_norm="h2").solve(U_p1, V4, lf_ex, bc=bc_p1)
    res_reg = UltraWeakPoissonForm(test_norm="adjoint", reg=1e-2).solve(U_p1, V4, lf_ex, bc=bc_p1)
    assert compute_errors(U_p1, res_h2.u, u_ex)["L2"] < 3e-2
    assert compute_errors(U_p1, res_reg.u, u_ex)["L2"] < 3e-2


# ---------------------------------------------------------------------------
# 2. Singular & rough data: boundary Dirac delta (Poisson kernel), step BC, curve delta
# ---------------------------------------------------------------------------


def test_ultra_weak_poisson_boundary_delta_step_bc_and_curve_source():
    """Verify ultra-weak Poisson handles u not in H1 (boundary delta, step BC) and interior curve deltas."""
    # 1. Boundary Dirac delta on curved unit disk -> exact Poisson kernel u(x, y) = (1 - r^2) / (2pi |x - (1,0)|^2)
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.28), tag="outer")
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    V_d = FunctionSpace(m_d, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    U_d = FunctionSpace(m_d, create_element("DG_P1"), geometry_map=gmap)
    bc_delta = DirichletBC(U_d, points=[1.0, 0.0], weights=1.0, tag="outer")
    res_pk = UltraWeakPoissonForm().solve(U_d, V_d, bc=bc_delta)
    probe = np.array([[0.0, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.4, -0.3]])
    vals_pk = evaluate_at_points(U_d, res_pk.u, probe)["values"]
    exact_pk = (1.0 - probe[:, 0] ** 2 - probe[:, 1] ** 2) / (
        2.0 * np.pi * ((probe[:, 0] - 1.0) ** 2 + probe[:, 1] ** 2)
    )
    assert np.linalg.norm(vals_pk - exact_pk) / np.linalg.norm(exact_pk) < 1e-2
    assert abs(float(vals_pk[0]) - 1.0 / (2.0 * np.pi)) < 2e-3

    # Also verify PointSourceLinearForm passed directly to DirichletBC matches identically
    bc_delta2 = DirichletBC(V_d, PointSourceLinearForm([1.0, 0.0], weights=1.0), tag="outer")
    res_pk2 = UltraWeakPoissonForm().solve(U_d, V_d, bc=bc_delta2)
    assert np.allclose(res_pk2.u, res_pk.u, atol=1e-12)

    # 2. Discontinuous step Dirichlet BC via CompositeBC (u=1 on top, 0 elsewhere; u not in H^1!)
    def u_step(x, y):
        out = np.zeros_like(x, dtype=np.float64)
        for k in range(1, 120, 2):
            out += (4.0 / (k * np.pi)) * (np.sinh(k * np.pi * y) / np.sinh(k * np.pi)) * np.sin(k * np.pi * x)
        return out

    m_s = structured_rectangle_tri(8, 8)
    V_s = FunctionSpace(m_s, create_element("Argyris"))
    U_s = FunctionSpace(m_s, create_element("DG_P1"))
    bc_step = CompositeBC(
        U_s,
        [
            DirichletBC(U_s, 1.0, tag="top"),
            DirichletBC(U_s, 0.0, tag="bottom"),
            DirichletBC(U_s, 0.0, tag="left"),
            DirichletBC(U_s, 0.0, tag="right"),
        ],
    )
    res_st = UltraWeakPoissonForm().solve(U_s, V_s, bc=bc_step)
    pts_int = np.array([[0.5, 0.5], [0.25, 0.5], [0.5, 0.25], [0.5, 0.75]])
    v_st = evaluate_at_points(U_s, res_st.u, pts_int)["values"]
    e_st = u_step(pts_int[:, 0], pts_int[:, 1])
    assert abs(float(v_st[0]) - 0.25) < 1e-11
    assert np.linalg.norm(v_st - e_st) / np.linalg.norm(e_st) < 1e-2

    # 3. Interior curve delta load (circular ring r=0.5) on curved disk -> exact radial log solution
    R0 = 0.5
    u_ring = lambda x, y: np.where(np.hypot(x, y) <= R0, -R0 * np.log(R0), -R0 * np.log(np.maximum(np.hypot(x, y), R0)))
    ring_form = CurveSourceLinearForm.from_curve(CircleBoundary(R0))
    res_ring = UltraWeakPoissonForm().solve(U_d, V_d, ring_form, bc=DirichletBC(U_d, 0.0, tag="outer"))
    assert compute_errors(U_d, res_ring.u, u_ring)["L2"] < 1.5e-2


# ---------------------------------------------------------------------------
# 3. Mixed Dirichlet + Neumann Ultra-Weak Poisson
# ---------------------------------------------------------------------------


def test_ultra_weak_poisson_mixed_dirichlet_neumann():
    """Verify mixed Dirichlet/Neumann ultra-weak Poisson achieves optimal O(h^2) convergence."""
    u_m = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y) + x**2
    f_m = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y) - 2.0
    h_right = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y) + 2.0

    errs = []
    for n in (4, 8):
        m = structured_rectangle_tri(n, n)
        V = FunctionSpace(m, create_element("Argyris"))
        U = FunctionSpace(m, create_element("DG_P1"))
        bcs = [
            DirichletBC(U, u_m, tag="bottom"),
            DirichletBC(U, u_m, tag="top"),
            NeumannBC(U, 0.0, tag="left"),
            NeumannBC(U, h_right, tag="right"),
        ]
        res = UltraWeakPoissonForm().solve(U, V, SourceLinearForm(f_m), bc=bcs)
        errs.append(compute_errors(U, res.u, u_m)["L2"])
    assert np.log2(errs[0] / errs[1]) > 1.85 and errs[-1] < 5e-3


# ---------------------------------------------------------------------------
# 4. Ultra-Weak Biharmonic: Clamped, Navier, Curved Disk & Heterogeneous (U, W)
# ---------------------------------------------------------------------------


def test_ultra_weak_biharmonic_clamped_navier_and_curved():
    """Verify UltraWeakBiharmonicForm recovers both u and w = -Delta u accurately for clamped, navier, and curved."""
    # 1. Clamped inhomogeneous Biharmonic on triangle mesh (DG_P1 trial + Argyris test)
    u_c = lambda x, y: (x * (1.0 - x) * y * (1.0 - y)) ** 2 + 0.1 * (x**2 + y**2)
    w_c = lambda x, y: (
        -(
            2.0 * (6.0 * x**2 - 6.0 * x + 1.0) * (y * (1.0 - y)) ** 2
            + 2.0 * (6.0 * y**2 - 6.0 * y + 1.0) * (x * (1.0 - x)) ** 2
            + 0.4
        )
    )
    f_c = lambda x, y: (
        24.0 * (y * (1.0 - y)) ** 2
        + 24.0 * (x * (1.0 - x)) ** 2
        + 8.0 * (6.0 * x**2 - 6.0 * x + 1.0) * (6.0 * y**2 - 6.0 * y + 1.0)
    )
    g1_c = lambda x, y: np.where((np.isclose(x, 1.0)) | (np.isclose(y, 1.0)), 0.2, 0.0)
    grad_c = lambda x, y: (0.2 * x, 0.2 * y)

    errs_u, errs_w = [], []
    for n in (4, 8):
        m = structured_rectangle_tri(n, n)
        V = FunctionSpace(m, create_element("Argyris"))
        U = FunctionSpace(m, create_element("DG_P1"))
        bc_c = ClampedBC(V, u_val=u_c, dn_val=g1_c, tag="boundary")
        res = UltraWeakBiharmonicForm().solve(U, V, SourceLinearForm(f_c), bc=bc_c)
        assert res.w is not None
        errs_u.append(compute_errors(U, res.u, u_c)["L2"])
        errs_w.append(compute_errors(U, res.w, w_c)["L2"])
        if n == 4:
            # ClampedBC with grad_val= gives identical result to explicit dn_val=
            res_grad = UltraWeakBiharmonicForm().solve(
                U, V, SourceLinearForm(f_c), bc=ClampedBC(V, u_val=u_c, grad_val=grad_c, tag="boundary")
            )
            assert np.allclose(res_grad.u, res.u, atol=1e-11)
            assert np.allclose(res_grad.w, res.w, atol=1e-11)
    assert np.log2(errs_u[0] / errs_u[1]) > 1.85 and errs_u[-1] < 2e-4
    assert np.log2(errs_w[0] / errs_w[1]) > 1.85 and errs_w[-1] < 2e-3

    # 2. Navier (simply-supported) Biharmonic on quad mesh (BSQ5 test + DG_Q1 trial)
    u_n = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y) + 0.5 * (x**2 + y**2)
    w_n = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y) - 2.0
    f_n = lambda x, y: 4.0 * (np.pi**4) * np.sin(np.pi * x) * np.sin(np.pi * y)
    errs_nu, errs_nw = [], []
    for n in (4, 8):
        mq = structured_rectangle_quad(n, n)
        Vq = FunctionSpace(mq, create_element("BSQ5"))
        Uq = FunctionSpace(mq, create_element("DG_Q1"))
        bc_n = CompositeBC(Vq, [SimplySupportedBC(Vq, u_val=u_n), BendingMomentBC(Vq, w_n)])
        res_n = UltraWeakBiharmonicForm().solve(Uq, Vq, SourceLinearForm(f_n), bc=bc_n)
        errs_nu.append(compute_errors(Uq, res_n.u, u_n)["L2"])
        errs_nw.append(compute_errors(Uq, res_n.w, w_n)["L2"])
    assert np.log2(errs_nu[0] / errs_nu[1]) > 1.9
    assert np.log2(errs_nw[0] / errs_nw[1]) > 1.85

    # 3. Curved disk Clamped Biharmonic with separate (u in P2, w in DG_P1) via assemble_system((U_u, U_w, V), ...)
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    V_d = FunctionSpace(m_d, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    U_u = FunctionSpace(m_d, create_element("P2"), geometry_map=gmap)
    U_w = FunctionSpace(m_d, create_element("DG_P1"), geometry_map=gmap)
    u_cd = lambda x, y: (1.0 - x**2 - y**2) ** 2
    w_cd = lambda x, y: 8.0 - 16.0 * (x**2 + y**2)
    bc_cd = ClampedBC(V_d, u_val=0.0, tag="outer")
    form_bih = UltraWeakBiharmonicForm()
    res_cd = form_bih.solve(U_u, V_d, SourceLinearForm(64.0), bc=bc_cd, w_trial_space=U_w)
    assert compute_errors(U_u, res_cd.u, u_cd)["L2"] < 5e-3
    assert compute_errors(U_w, res_cd.w, w_cd)["L2"] < 2e-1

    K_b, rhs_b = assemble_system((U_u, U_w, V_d), form_bih, SourceLinearForm(64.0), bc=bc_cd)
    u_sys, w_sys = form_bih.extract(solve_linear(K_b, rhs_b, preconditioner="ruiz"), U_u, U_w)
    assert np.allclose(u_sys, res_cd.u, atol=1e-10)
    assert np.allclose(w_sys, res_cd.w, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. Error handling, validation & inf-sup stability guards
# ---------------------------------------------------------------------------


def test_ultra_weak_validation_and_error_handling():
    """Verify clear validation errors for invalid spaces, BCs, forms, tags, and rank-deficient pairs."""
    with pytest.raises(ValueError, match="Unknown test_norm"):
        UltraWeakPoissonForm(test_norm="l1")
    with pytest.raises(ValueError, match="reg must be >= 0"):
        UltraWeakPoissonForm(reg=-1.0)
    with pytest.raises(ValueError, match="Unknown UltraWeakBiharmonicForm bc_type"):
        UltraWeakBiharmonicForm(bc_type="robin")

    m1 = structured_rectangle_tri(3, 3)
    m2 = structured_rectangle_tri(3, 3)
    U1 = FunctionSpace(m1, create_element("DG_P1"))
    V_arg1 = FunctionSpace(m1, create_element("Argyris"))
    V_arg2 = FunctionSpace(m2, create_element("Argyris"))

    # Mismatched mesh instances
    with pytest.raises(ValueError, match="same Mesh instance"):
        UltraWeakPoissonForm().assemble(U1, V_arg2)
    with pytest.raises(ValueError, match="different Mesh instance"):
        UltraWeakPoissonForm().assemble(U1, V_arg1, bc=DirichletBC(V_arg2, 0.0))

    # Non-LinearForm passed as linear_forms rejected cleanly
    with pytest.raises(TypeError, match="LinearForm"):
        UltraWeakPoissonForm().assemble(U1, V_arg1, 1.0)  # type: ignore[arg-type]

    # Unsupported / conflicting BC types rejected cleanly
    with pytest.raises(TypeError, match="DirichletBC, NeumannBC"):
        UltraWeakPoissonForm().assemble(U1, V_arg1, bc=RobinBC(V_arg1, alpha=1.0, value=0.0))
    with pytest.raises(ValueError, match="cannot mix ClampedBC"):
        UltraWeakBiharmonicForm().assemble(U1, V_arg1, bc=[ClampedBC(V_arg1, 0.0), SimplySupportedBC(V_arg1, 0.0)])
    with pytest.raises(ValueError, match="conflicts with supplied navier"):
        UltraWeakBiharmonicForm(bc_type="clamped").assemble(U1, V_arg1, bc=SimplySupportedBC(V_arg1, 0.0))

    # assemble_system requires (U, V) tuple for ultra-weak forms
    with pytest.raises(ValueError, match="2-tuple"):
        assemble_system(V_arg1, UltraWeakPoissonForm())

    # Non-conforming / C0 / DG test spaces rejected
    for bad_test in ("P1", "P2", "DG_P1", "CR", "Morley", "Zienkiewicz"):
        V_bad = FunctionSpace(m1, create_element(bad_test))
        with pytest.raises(ValueError, match="conforming C1/C2 H2 test space"):
            UltraWeakPoissonForm().assemble(U1, V_bad)

    # Under-enriched test space (dim V_test_0 < dim U_trial) rejected cleanly
    U_rich = FunctionSpace(m1, create_element("DG_P5"))
    V_hct = FunctionSpace(m1, create_element("HCT"))
    with pytest.raises(ValueError, match="dim\\(V_test_0\\) >= dim\\(U_trial\\)"):
        UltraWeakPoissonForm().assemble(U_rich, V_hct)

    # 3D mesh rejected cleanly
    m3 = structured_box_tet(1, 1, 1)
    V3 = FunctionSpace(m3, create_element("P1_3D"))
    with pytest.raises(ValueError, match="2D mesh"):
        UltraWeakPoissonForm().assemble(V3, V3)

    # Structurally rank-deficient rHCT + DG_P0 caught in assemble() (zero-mean Laplacian on value DOFs)
    m_disk5 = gmsh_disk(order=1, radius=1.0, transfinite_n=5, transfinite_radial_n=5, to_quads=False)
    V_rhct5 = FunctionSpace(m_disk5, create_element("rHCT"))
    U_dg0_5 = FunctionSpace(m_disk5, create_element("DG_P0"))
    with pytest.raises(ValueError, match="structurally rank-deficient"):
        UltraWeakPoissonForm().assemble(U_dg0_5, V_rhct5, SourceLinearForm(1.0))

    # Algebraically rank-deficient rHCT + P1 when polygonal corners over-clamp boundary gradients
    # (caught by single-factorization stability probe; succeeds once corner_angle_deg is widened)
    U_p1_5 = FunctionSpace(m_disk5, create_element("P1"))
    lf_sgn = SourceLinearForm(lambda x, y: np.sign(x))
    with pytest.raises(ValueError, match="inf-sup rank-deficient"):
        UltraWeakPoissonForm(corner_angle_deg=15.0).solve(U_p1_5, V_rhct5, lf_sgn)
    res_rhct_ok = UltraWeakPoissonForm(corner_angle_deg=30.0).solve(U_p1_5, V_rhct5, lf_sgn)
    assert np.max(np.abs(res_rhct_ok.u)) < 0.2

    # Algebraically rank-deficient rHCT + DG_P0 where active rows >= trial DOFs caught in solve()
    m_disk10 = gmsh_disk(order=1, radius=1.0, transfinite_n=10, transfinite_radial_n=10, to_quads=False)
    V_rhct10 = FunctionSpace(m_disk10, create_element("rHCT"))
    U_dg0_10 = FunctionSpace(m_disk10, create_element("DG_P0"))
    with pytest.raises(ValueError, match="inf-sup rank-deficient"):
        UltraWeakPoissonForm().solve(U_dg0_10, V_rhct10, lf_sgn)

    # Algebraically rank-deficient Biharmonic pair (DG_P2 + DG_P1 on CurvedArgyrisP5) caught in solve()
    m_cd = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap_cd = BernadouCurvedMap(m_cd, CircleBoundary(1.0), degree=5, tag="outer")
    V_cd = FunctionSpace(m_cd, create_element("CurvedArgyrisP5"), geometry_map=gmap_cd)
    with pytest.raises(ValueError, match="inf-sup rank-deficient"):
        UltraWeakBiharmonicForm().solve(
            FunctionSpace(m_cd, create_element("DG_P2"), geometry_map=gmap_cd),
            V_cd,
            SourceLinearForm(64.0),
            bc=ClampedBC(V_cd, u_val=0.0, tag="outer"),
            w_trial_space=FunctionSpace(m_cd, create_element("DG_P1"), geometry_map=gmap_cd),
        )
