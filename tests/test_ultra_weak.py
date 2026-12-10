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
    EllipseBoundary,
    FunctionSpace,
    NeumannBC,
    PointSourceLinearForm,
    PoissonForm,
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
    Mesh,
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


def test_ultra_weak_poisson_curved_and_high_order_mixed_bc():
    """Verify mixed Dirichlet/Neumann ultra-weak Poisson across curved & high-order C1/C2 elements."""
    # 1. Curved unit disk with boundary Neumann Dirac delta at (0, 1) + homogeneous Dirichlet on lower arc
    probes = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 0.85], [0.5, 0.0], [0.0, -0.5], [0.0, -0.9]])
    m_ref = gmsh_disk(
        order=1,
        radius=1.0,
        transfinite_n=18,
        transfinite_radial_n=18,
        to_quads=False,
        boundary_split={"neu": [0, 1], "dir": [2, 3]},
    )
    V_ref = FunctionSpace(m_ref, create_element("P2"))
    bc_ref = CompositeBC(
        V_ref, [NeumannBC(V_ref, points=[0.0, 1.0], weights=[1.0], tag="neu"), DirichletBC(V_ref, 0.0, tag="dir")]
    )
    A_r, b_r = assemble_system(V_ref, PoissonForm(), None)
    A_r, b_r = bc_ref.apply(A_r, b_r)
    u_ref = bc_ref.recover(solve_linear(A_r, b_r))
    ref_vals = evaluate_at_points(V_ref, u_ref, probes)["values"]

    m_disk = gmsh_disk(
        order=1,
        radius=1.0,
        transfinite_n=5,
        transfinite_radial_n=5,
        to_quads=False,
        boundary_split={"neu": [0, 1], "dir": [2, 3]},
    )
    gmap_d = BernadouCurvedMap(m_disk, CircleBoundary(1.0), degree=5, tag="boundary")
    U_d = FunctionSpace(m_disk, create_element("DG_P2"), geometry_map=gmap_d)
    V_d = FunctionSpace(m_disk, create_element("CurvedZenisekP5"), geometry_map=gmap_d)
    bc_delta = CompositeBC(
        U_d, [NeumannBC(U_d, points=[0.0, 1.0], weights=[1.0], tag="neu"), DirichletBC(U_d, value=0.0, tag="dir")]
    )
    form_uw = UltraWeakPoissonForm()
    res_delta = form_uw.solve(U_d, V_d, SourceLinearForm(0.0), bc=bc_delta)
    uw_vals = evaluate_at_points(U_d, res_delta.u, probes)["values"]
    assert np.all(uw_vals > 0.0)
    assert np.linalg.norm(uw_vals - ref_vals) / np.linalg.norm(ref_vals) < 1.5e-2

    K_d, rhs_d = assemble_system((U_d, V_d), form_uw, SourceLinearForm(0.0), bc=bc_delta)
    u_sys = form_uw.extract(solve_linear(K_d, rhs_d, preconditioner="auto"), U_d)
    assert np.allclose(u_sys, res_delta.u, atol=1e-10)

    # 2. Curved ellipse (non-constant curvature) mixed Dirichlet/Neumann across curved C1/C2 tri & quad elements
    a_e, b_e = 1.4, 0.8
    u_ex = lambda x, y: np.sin(x) * np.cos(y) + x**2 - y**2
    f_ex = lambda x, y: 2.0 * np.sin(x) * np.cos(y)

    def h_neu_ell(x, y):
        nx, ny = x / (a_e**2), y / (b_e**2)
        nrm = np.hypot(nx, ny)
        gx = np.cos(x) * np.cos(y) + 2.0 * x
        gy = -np.sin(x) * np.sin(y) - 2.0 * y
        return (gx * nx + gy * ny) / nrm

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
    pts_et = m_t.points.copy()
    pts_et[:, 0] *= a_e
    pts_et[:, 1] *= b_e
    m_el_tri = Mesh(pts_et, m_t.cells.copy(), m_t.cell_type)
    m_el_tri.facet_tags = {k: v.copy() for k, v in m_t.facet_tags.items()}
    gmap_et = BernadouCurvedMap(m_el_tri, EllipseBoundary(a_e, b_e), degree=5, tag="boundary")

    for v_name, u_name, tol in (("CurvedArgyrisP5", "DG_P1", 5e-2), ("CurvedZenisekP5", "DG_P2", 3e-3)):
        V_e = FunctionSpace(m_el_tri, create_element(v_name), geometry_map=gmap_et)
        U_e = FunctionSpace(m_el_tri, create_element(u_name), geometry_map=gmap_et)
        bc_e = CompositeBC(U_e, [DirichletBC(U_e, u_ex, tag="dir"), NeumannBC(U_e, h_neu_ell, tag="neu")])
        res_e = form_uw.solve(U_e, V_e, SourceLinearForm(f_ex), bc=bc_e)
        assert compute_errors(U_e, res_e.u, u_ex)["L2"] < tol

    m_q = gmsh_disk(
        order=1,
        radius=1.0,
        transfinite_n=4,
        transfinite_radial_n=4,
        to_quads=True,
        boundary_split={"neu": [0, 1], "dir": [2, 3]},
    )
    pts_eq = m_q.points.copy()
    pts_eq[:, 0] *= a_e
    pts_eq[:, 1] *= b_e
    m_el_quad = Mesh(pts_eq, m_q.cells.copy(), m_q.cell_type)
    m_el_quad.facet_tags = {k: v.copy() for k, v in m_q.facet_tags.items()}
    gmap_eq = BernadouCurvedMap(m_el_quad, EllipseBoundary(a_e, b_e), degree=5, tag="boundary")

    for v_name in ("CurvedBSQ5", "CurvedC2Q60", "CurvedC2Q72"):
        V_q = FunctionSpace(m_el_quad, create_element(v_name), geometry_map=gmap_eq)
        U_q = FunctionSpace(m_el_quad, create_element("DG_Q2"), geometry_map=gmap_eq)
        bc_q = CompositeBC(U_q, [DirichletBC(U_q, u_ex, tag="dir"), NeumannBC(U_q, h_neu_ell, tag="neu")])
        res_q = form_uw.solve(U_q, V_q, SourceLinearForm(f_ex), bc=bc_q)
        assert compute_errors(U_q, res_q.u, u_ex)["L2"] < 1e-2

    # 3. Straight high-order tensor-product & macro elements (BiquinticHermite, FBQ6, C2Q60, C2PS12)
    #    plus overlapping Neumann tags deduplication
    u_m = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y) + x**2
    f_m = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y) - 2.0
    h_right = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y) + 2.0

    mq4 = structured_rectangle_quad(4, 4)
    for v_name, u_name, tol in (
        ("BiquinticHermite", "DG_Q1", 1.5e-2),
        ("FBQ6", "DG_Q2", 2e-3),
        ("C2Q60", "DG_Q2", 2e-3),
    ):
        Vq = FunctionSpace(mq4, create_element(v_name))
        Uq = FunctionSpace(mq4, create_element(u_name))
        bcs_q = [
            DirichletBC(Uq, u_m, tag="bottom"),
            DirichletBC(Uq, u_m, tag="top"),
            NeumannBC(Uq, 0.0, tag="left"),
            NeumannBC(Uq, h_right, tag="right"),
        ]
        res_sq = form_uw.solve(Uq, Vq, SourceLinearForm(f_m), bc=bcs_q)
        assert compute_errors(Uq, res_sq.u, u_m)["L2"] < tol

    mt4 = structured_rectangle_tri(4, 4)
    V_ps12 = FunctionSpace(mt4, create_element("C2PS12"))
    U_p2 = FunctionSpace(mt4, create_element("DG_P2"))
    bcs_t = [
        DirichletBC(U_p2, u_m, tag="bottom"),
        DirichletBC(U_p2, u_m, tag="top"),
        NeumannBC(U_p2, 0.0, tag="left"),
        NeumannBC(U_p2, h_right, tag="right"),
    ]
    res_ps12 = form_uw.solve(U_p2, V_ps12, SourceLinearForm(f_m), bc=bcs_t)
    assert compute_errors(U_p2, res_ps12.u, u_m)["L2"] < 2e-3

    # Overlapping NeumannBC tags on the same facet tag sum loads without duplicating B_neu/G_neu
    bcs_ov = [
        DirichletBC(U_p2, u_m, tag="bottom"),
        DirichletBC(U_p2, u_m, tag="top"),
        NeumannBC(U_p2, 0.0, tag="left"),
        NeumannBC(U_p2, lambda x, y: 0.4 * h_right(x, y), tag="right"),
        NeumannBC(U_p2, lambda x, y: 0.6 * h_right(x, y), tag="right"),
    ]
    res_ov = form_uw.solve(U_p2, V_ps12, SourceLinearForm(f_m), bc=bcs_ov)
    assert np.allclose(res_ov.u, res_ps12.u, atol=1e-11)


def test_ultra_weak_biharmonic_curved_c2_high_order():
    """Verify UltraWeakBiharmonicForm achieves full accuracy on curved C2 CurvedZenisekP5 (clamped & navier)."""
    m_d = split_double_boundary_cells(
        gmsh_disk(order=1, radius=1.0, transfinite_n=5, transfinite_radial_n=5, to_quads=False), tag="boundary"
    )
    gmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="boundary")
    V_cz = FunctionSpace(m_d, create_element("CurvedZenisekP5"), geometry_map=gmap)
    U_dg2 = FunctionSpace(m_d, create_element("DG_P2"), geometry_map=gmap)
    u_cd = lambda x, y: (1.0 - x**2 - y**2) ** 2
    w_cd = lambda x, y: 8.0 - 16.0 * (x**2 + y**2)

    res_cl = UltraWeakBiharmonicForm().solve(
        U_dg2, V_cz, SourceLinearForm(64.0), bc=ClampedBC(V_cz, 0.0, tag="boundary")
    )
    assert compute_errors(U_dg2, res_cl.u, u_cd)["L2"] < 2e-3
    assert compute_errors(U_dg2, res_cl.w, w_cd)["L2"] < 3e-3

    res_nav = UltraWeakBiharmonicForm().solve(
        U_dg2,
        V_cz,
        SourceLinearForm(64.0),
        bc=CompositeBC(
            V_cz, [SimplySupportedBC(V_cz, 0.0, tag="boundary"), BendingMomentBC(V_cz, -8.0, tag="boundary")]
        ),
    )
    assert compute_errors(U_dg2, res_nav.u, u_cd)["L2"] < 2e-3
    assert compute_errors(U_dg2, res_nav.w, w_cd)["L2"] < 3e-3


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

    # Disjoint mesh domains rejected cleanly; unrelated third mesh on BC rejected cleanly
    m_far = Mesh(m1.points + 5.0, m1.cells.copy(), m1.cell_type)
    m_far.facet_tags = {k: v.copy() for k, v in m1.facet_tags.items()}
    V_far = FunctionSpace(m_far, create_element("Argyris"))
    with pytest.raises(ValueError, match="disjoint bounding boxes"):
        UltraWeakPoissonForm().assemble(U1, V_far)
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


# ---------------------------------------------------------------------------
# 6. Cross-Mesh Assembly: Non-Matching Tri/Quad & Curved Domains
# ---------------------------------------------------------------------------


def test_ultra_weak_cross_mesh_tri_quad_and_curved():
    """Verify exact polygon-clipped cross-mesh assembly across tri/quad, macro, 3-mesh, and curved domains."""
    from fem.forms.ultra_weak import _assemble_cross_laplacian_and_mass

    # 1. Separate identical-geometry mesh copies produce identical B and M to machine precision
    m1 = structured_rectangle_tri(4, 4)
    m2 = structured_rectangle_tri(4, 4)
    U1 = FunctionSpace(m1, create_element("DG_P1"))
    V1 = FunctionSpace(m1, create_element("Argyris"))
    V2 = FunctionSpace(m2, create_element("Argyris"))
    B_same, M_same = _assemble_cross_laplacian_and_mass(V1, U1, need_mass=True)
    B_cross, M_cross = _assemble_cross_laplacian_and_mass(V2, U1, need_mass=True)
    assert M_same is not None and M_cross is not None
    assert float(np.max(np.abs((B_same - B_cross).data))) < 1e-13
    assert float(np.max(np.abs((M_same - M_cross).data))) < 1e-13

    # 2. Exact harmonic quadratic reproduction on non-matching Tri U + Quad V AND Quad U + Tri V
    u_poly = lambda x, y: 1.0 + 2.0 * x - 3.0 * y + x**2 - y**2 + 0.5 * x * y
    h_right = lambda x, y: 2.0 + 2.0 * x + 0.5 * y
    h_left = lambda x, y: -(2.0 + 2.0 * x + 0.5 * y)
    form_uw = UltraWeakPoissonForm()

    m_t3 = structured_rectangle_tri(3, 3)
    m_q4 = structured_rectangle_quad(4, 4)
    U_t = FunctionSpace(m_t3, create_element("DG_P2"))
    for v_name in ("BSQ5", "C2FVS"):
        V_q = FunctionSpace(m_q4, create_element(v_name))
        res_d = form_uw.solve(U_t, V_q, None, bc=DirichletBC(U_t, u_poly, tag="boundary"))
        assert compute_errors(U_t, res_d.u, u_poly)["L2"] < 1e-11
        bcs_m = [
            DirichletBC(U_t, u_poly, tag="bottom"),
            DirichletBC(U_t, u_poly, tag="top"),
            NeumannBC(U_t, h_left, tag="left"),
            NeumannBC(U_t, h_right, tag="right"),
        ]
        res_m = form_uw.solve(U_t, V_q, None, bc=bcs_m)
        assert compute_errors(U_t, res_m.u, u_poly)["L2"] < 1e-11
        if v_name == "BSQ5":
            K_cm, rhs_cm = assemble_system((U_t, V_q), form_uw, None, bc=bcs_m)
            u_cm = form_uw.extract(solve_linear(K_cm, rhs_cm, preconditioner="auto"), U_t)
            assert np.allclose(u_cm, res_m.u, atol=1e-11)

    m_q3 = structured_rectangle_quad(3, 3)
    m_t4 = structured_rectangle_tri(4, 4)
    U_q = FunctionSpace(m_q3, create_element("DG_Q2"))
    for v_name in ("Argyris", "C2PS12"):
        V_t = FunctionSpace(m_t4, create_element(v_name))
        bcs_q = [
            DirichletBC(U_q, u_poly, tag="bottom"),
            DirichletBC(U_q, u_poly, tag="top"),
            NeumannBC(U_q, h_left, tag="left"),
            NeumannBC(U_q, h_right, tag="right"),
        ]
        res_qm = form_uw.solve(U_q, V_t, None, bc=bcs_q)
        assert compute_errors(U_q, res_qm.u, u_poly)["L2"] < 1e-11

    # 3. Optimal O(h^3) h-refinement for non-matching Tri DG_P2 + Quad BSQ5 (mixed Dir/Neu)
    u_sm = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y) + x**2
    f_sm = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y) - 2.0
    h_r = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y) + 2.0
    errs_h = []
    for n_u, n_v in ((3, 4), (6, 8)):
        U_h = FunctionSpace(structured_rectangle_tri(n_u, n_u), create_element("DG_P2"))
        V_h = FunctionSpace(structured_rectangle_quad(n_v, n_v), create_element("BSQ5"))
        bcs_h = [
            DirichletBC(U_h, u_sm, tag="bottom"),
            DirichletBC(U_h, u_sm, tag="top"),
            NeumannBC(U_h, 0.0, tag="left"),
            NeumannBC(U_h, h_r, tag="right"),
        ]
        res_h = form_uw.solve(U_h, V_h, SourceLinearForm(f_sm), bc=bcs_h)
        errs_h.append(compute_errors(U_h, res_h.u, u_sm)["L2"])
    assert np.log2(errs_h[0] / errs_h[1]) > 2.85 and errs_h[-1] < 1e-3

    # 4. Curved disk (Tri DG_P2 + Quad CurvedBSQ5) and curved ellipse (Quad DG_Q2 + Tri CurvedZenisekP5)
    u_ex = lambda x, y: np.sin(x) * np.cos(y) + x**2 - y**2
    f_ex = lambda x, y: 2.0 * np.sin(x) * np.cos(y)
    grad_u = lambda x, y: (np.cos(x) * np.cos(y) + 2.0 * x, -np.sin(x) * np.sin(y) - 2.0 * y)
    h_circ = lambda x, y: grad_u(x, y)[0] * x + grad_u(x, y)[1] * y

    m_tri4 = split_double_boundary_cells(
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
    m_quad5 = gmsh_disk(
        order=1,
        radius=1.0,
        transfinite_n=5,
        transfinite_radial_n=5,
        to_quads=True,
        boundary_split={"neu": [0, 1], "dir": [2, 3]},
    )
    gm_t4 = BernadouCurvedMap(m_tri4, CircleBoundary(1.0), degree=5, tag="boundary")
    gm_q5 = BernadouCurvedMap(m_quad5, CircleBoundary(1.0), degree=5, tag="boundary")
    U_ct = FunctionSpace(m_tri4, create_element("DG_P2"), geometry_map=gm_t4)
    V_cq = FunctionSpace(m_quad5, create_element("CurvedBSQ5"), geometry_map=gm_q5)
    bc_circ = CompositeBC(U_ct, [DirichletBC(U_ct, u_ex, tag="dir"), NeumannBC(U_ct, h_circ, tag="neu")])
    res_circ = form_uw.solve(U_ct, V_cq, SourceLinearForm(f_ex), bc=bc_circ)
    assert compute_errors(U_ct, res_circ.u, u_ex)["L2"] < 5e-3

    # Curved ellipse: Quad DG_Q2 + Tri CurvedZenisekP5
    a_e, b_e = 1.4, 0.8

    def h_ell(x, y):
        nx, ny = x / (a_e**2), y / (b_e**2)
        gx, gy = grad_u(x, y)
        return (gx * nx + gy * ny) / np.hypot(nx, ny)

    m_q4 = gmsh_disk(
        order=1,
        radius=1.0,
        transfinite_n=4,
        transfinite_radial_n=4,
        to_quads=True,
        boundary_split={"neu": [0, 1], "dir": [2, 3]},
    )
    m_t5 = split_double_boundary_cells(
        gmsh_disk(
            order=1,
            radius=1.0,
            transfinite_n=5,
            transfinite_radial_n=5,
            to_quads=False,
            boundary_split={"neu": [0, 1], "dir": [2, 3]},
        ),
        tag="boundary",
    )
    pts_q4 = m_q4.points.copy()
    pts_q4[:, 0] *= a_e
    pts_q4[:, 1] *= b_e
    me_q4 = Mesh(pts_q4, m_q4.cells.copy(), m_q4.cell_type)
    me_q4.facet_tags = {k: v.copy() for k, v in m_q4.facet_tags.items()}

    pts_t5 = m_t5.points.copy()
    pts_t5[:, 0] *= a_e
    pts_t5[:, 1] *= b_e
    me_t5 = Mesh(pts_t5, m_t5.cells.copy(), m_t5.cell_type)
    me_t5.facet_tags = {k: v.copy() for k, v in m_t5.facet_tags.items()}

    gme_q4 = BernadouCurvedMap(me_q4, EllipseBoundary(a_e, b_e), degree=5, tag="boundary")
    gme_t5 = BernadouCurvedMap(me_t5, EllipseBoundary(a_e, b_e), degree=5, tag="boundary")
    U_eq = FunctionSpace(me_q4, create_element("DG_Q2"), geometry_map=gme_q4)
    V_et = FunctionSpace(me_t5, create_element("CurvedZenisekP5"), geometry_map=gme_t5)
    bc_ell = CompositeBC(U_eq, [DirichletBC(U_eq, u_ex, tag="dir"), NeumannBC(U_eq, h_ell, tag="neu")])
    res_ell = form_uw.solve(U_eq, V_et, SourceLinearForm(f_ex), bc=bc_ell)
    assert compute_errors(U_eq, res_ell.u, u_ex)["L2"] < 5e-3

    # Coinciding-vertex curved disk regression (n_q == n_t): Quad DG_Q1 + Tri CurvedArgyrisP5 with Neumann delta
    gm_q4 = BernadouCurvedMap(m_q4, CircleBoundary(1.0), degree=5, tag="boundary")
    gm_t5 = BernadouCurvedMap(m_t5, CircleBoundary(1.0), degree=5, tag="boundary")
    probes_nd = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 0.85], [0.5, 0.0], [0.0, -0.5], [0.0, -0.9]])
    ref_nd = np.array([0.2795, 0.5776, 1.0199, 0.2257, 0.1037, 0.0166])
    for mq_i, gmq_i, mt_i, gmt_i, max_rel in ((m_q4, gm_q4, m_tri4, gm_t4, 0.08), (m_quad5, gm_q5, m_t5, gm_t5, 0.03)):
        U_nd = FunctionSpace(mq_i, create_element("DG_Q1"), geometry_map=gmq_i)
        V_nd = FunctionSpace(mt_i, create_element("CurvedArgyrisP5"), geometry_map=gmt_i)
        bc_nd = CompositeBC(
            U_nd, [NeumannBC(U_nd, points=[0.0, 1.0], weights=[1.0], tag="neu"), DirichletBC(U_nd, 0.0, tag="dir")]
        )
        res_nd = form_uw.solve(U_nd, V_nd, SourceLinearForm(0.0), bc=bc_nd)
        vals_nd = evaluate_at_points(U_nd, res_nd.u, probes_nd)["values"]
        assert float(np.linalg.norm(vals_nd - ref_nd) / np.linalg.norm(ref_nd)) < max_rel

    # 5. 3-mesh UltraWeakBiharmonicForm (U=Tri DG_P2, W=Quad DG_Q2, V=finer Quad BSQ5) optimal O(h^3)
    u_n = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y) + 0.5 * (x**2 + y**2)
    w_n = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y) - 2.0
    f_n = lambda x, y: 4.0 * (np.pi**4) * np.sin(np.pi * x) * np.sin(np.pi * y)
    eu_3m, ew_3m = [], []
    for k in (1, 2):
        U_3 = FunctionSpace(structured_rectangle_tri(3 * k, 3 * k), create_element("DG_P2"))
        W_3 = FunctionSpace(structured_rectangle_quad(3 * k, 3 * k), create_element("DG_Q2"))
        V_3 = FunctionSpace(structured_rectangle_quad(4 * k, 4 * k), create_element("BSQ5"))
        bc_3 = CompositeBC(V_3, [SimplySupportedBC(V_3, u_val=u_n), BendingMomentBC(V_3, w_n)])
        res_3 = UltraWeakBiharmonicForm().solve(U_3, V_3, SourceLinearForm(f_n), bc=bc_3, w_trial_space=W_3)
        assert res_3.w is not None
        eu_3m.append(compute_errors(U_3, res_3.u, u_n)["L2"])
        ew_3m.append(compute_errors(W_3, res_3.w, w_n)["L2"])
    assert np.log2(eu_3m[0] / eu_3m[1]) > 2.8
    assert np.log2(ew_3m[0] / ew_3m[1]) > 2.8

    # 6. Curved disk Clamped Biharmonic across non-matching Tri DG_P2 + Quad CurvedBSQ5
    u_cd = lambda x, y: (1.0 - x**2 - y**2) ** 2
    w_cd = lambda x, y: 8.0 - 16.0 * (x**2 + y**2)
    res_cb = UltraWeakBiharmonicForm().solve(
        U_ct, V_cq, SourceLinearForm(64.0), bc=ClampedBC(V_cq, 0.0, tag="boundary")
    )
    assert res_cb.w is not None
    assert compute_errors(U_ct, res_cb.u, u_cd)["L2"] < 5e-3
    assert compute_errors(U_ct, res_cb.w, w_cd)["L2"] < 2e-2
