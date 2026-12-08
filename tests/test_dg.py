"""
DG-SIPG tests: penalty scaling (M3), outward normal orientation (M4), and mixed BC tagging (M5).
Reconstructed DG (P0-P1 RDG-SIPG) tests for DG_P0 with external boundary conditions.
"""

import numpy as np
import pytest

from fem import (
    BernadouCurvedMap,
    CircleBoundary,
    CompositeBC,
    DGInterfaceJumpLinearForm,
    DGPoissonRDGP0Form,
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    NeumannBC,
    RobinBC,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_at_points,
    solve_linear,
)
from fem.mesh import gmsh_disk, structured_rectangle_quad, structured_rectangle_tri
from fem.transforms.geometry import IsoparametricMap


def test_dg_sipg_linear_patch_mixed_bc_exact():
    """BC-agnostic DG-SIPG matrix has constant kernel and reproduces linear mixed-BC patch exactly."""
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.5
    # On right (x=1, normal=(1,0)): du/dn = 2.0
    # On top (y=1, normal=(0,1)): du/dn = -3.0
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("DG_P1"))

    A, b = assemble_system(V, DGPoissonSIPGForm(penalty=10.0))
    # Verify symmetry and BC-agnostic pure-Neumann constant kernel
    assert np.max(np.abs((A - A.T).toarray())) < 1e-11
    assert np.linalg.norm(A @ np.ones(V.n_dofs)) < 1e-11
    assert np.linalg.norm(b) == 0.0

    bc = CompositeBC(
        V,
        [
            DirichletBC(V, value=u_lin, tag="left"),
            DirichletBC(V, value=u_lin, tag="bottom"),
            NeumannBC(V, value=2.0, tag="right"),
            NeumannBC(V, value=-3.0, tag="top"),
        ],
    )
    A_bc, b_bc = bc.apply(A, b)
    assert np.max(np.abs((A_bc - A_bc.T).toarray())) < 1e-11
    u_h = bc.recover(solve_linear(A_bc, b_bc))
    errs = compute_errors(V, u_h, u_lin)
    assert errs["L2"] < 1e-12


def test_dg_sipg_mixed_bc_convergence_square_and_disk():
    """Verify optimal O(h^2) convergence on square and split-boundary Gmsh disk (fixes M3, M4, M5)."""
    u_ex = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    g_neu = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y)  # du/dx at x=1

    def run_sq(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("DG_P1"))
        A, b = assemble_system(V, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(f_rhs))
        bc = CompositeBC(
            V,
            [
                DirichletBC(V, value=u_ex, tag="bottom"),
                DirichletBC(V, value=u_ex, tag="top"),
                DirichletBC(V, value=u_ex, tag="left"),
                NeumannBC(V, value=g_neu, tag="right"),
            ],
        )
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_sq)
    assert study["rates"]["L2"][-1] >= 1.90

    # Split-arc disk with Neumann on arc 0 (first quadrant), Dirichlet on arcs 1, 2, 3
    # u = x^2 - y^2 -> -Delta u = 0; du/dn on unit circle = 2(x^2 - y^2)
    u_harm = lambda x, y: x**2 - y**2
    g_harm_n = lambda x, y: 2.0 * (x**2 - y**2)
    disk = gmsh_disk(radius=1.0, mesh_size=0.2, boundary_split={"neumann": [0], "dirichlet": [1, 2, 3]})
    Vd = FunctionSpace(disk, create_element("DG_P1"))
    Ad, bd = assemble_system(Vd, DGPoissonSIPGForm(penalty=10.0))
    bc_d = CompositeBC(
        Vd, [DirichletBC(Vd, value=u_harm, tag="dirichlet"), NeumannBC(Vd, value=g_harm_n, tag="neumann")]
    )
    Ad_bc, bd_bc = bc_d.apply(Ad, bd)
    ud = bc_d.recover(solve_linear(Ad_bc, bd_bc))
    errs_d = compute_errors(Vd, ud, u_harm)
    assert errs_d["L2"] < 0.02


def test_dg_sipg_crouzeix_raviart_patch_and_convergence():
    """CrouzeixRaviartP1 ('CR') must work on DGPoissonSIPGForm with exact linear patch and O(h^2) convergence."""
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.5
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("CR"))
    A, b = assemble_system(V, DGPoissonSIPGForm(penalty=10.0))
    assert np.max(np.abs((A - A.T).toarray())) < 1e-11
    bc = CompositeBC(
        V,
        [
            DirichletBC(V, value=u_lin, tag="left"),
            DirichletBC(V, value=u_lin, tag="bottom"),
            NeumannBC(V, value=2.0, tag="right"),
            NeumannBC(V, value=-3.0, tag="top"),
        ],
    )
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc))
    assert compute_errors(V, u_h, u_lin)["L2"] < 1e-12

    u_ex = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    g_neu = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y)

    def run_cr(h):
        n = int(round(1.0 / h))
        Vs = FunctionSpace(structured_rectangle_tri(n, n), create_element("CR"))
        A_, b_ = assemble_system(Vs, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(f_rhs))
        bc_ = CompositeBC(
            Vs,
            [
                DirichletBC(Vs, value=u_ex, tag="bottom"),
                DirichletBC(Vs, value=u_ex, tag="top"),
                DirichletBC(Vs, value=u_ex, tag="left"),
                NeumannBC(Vs, value=g_neu, tag="right"),
            ],
        )
        A_b, b_b = bc_.apply(A_, b_)
        return compute_errors(Vs, bc_.recover(solve_linear(A_b, b_b)), u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_cr)
    assert study["rates"]["L2"][-1] >= 1.90


def test_dg_rdg_p0_symmetry_and_constant_patch():
    """Assembled RDG-P0 matrix must be symmetric, have constant kernel, and reproduce constants exactly."""
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("DG_P0"))

    A, b = assemble_system(V, DGPoissonRDGP0Form(penalty=10.0))
    assert np.max(np.abs((A - A.T).toarray())) < 1e-11
    assert np.linalg.norm(A @ np.ones(V.n_dofs)) < 1e-11
    assert np.linalg.norm(b) == 0.0

    bc = DirichletBC(V, value=3.5)
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc))
    errs = compute_errors(V, u_h, lambda x, y: np.full_like(x, 3.5))
    assert errs["L2"] < 1e-10


def test_dg_rdg_p0_dirichlet_convergence_square():
    """Verify optimal O(h) L2 convergence for DG_P0 on unit square with external SourceLinearForm and DirichletBC."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (2.0 * np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    def run_sq(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("DG_P0"))
        A, b = assemble_system(V, DGPoissonRDGP0Form(penalty=10.0), SourceLinearForm(f_rhs))
        bc = DirichletBC(V, value=0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_sq)
    assert study["rates"]["L2"][-1] >= 0.90


def test_dg_rdg_p0_mixed_bc_convergence_square_and_disk():
    """Verify external CompositeBC (DirichletBC + NeumannBC) on square and split-boundary Gmsh disk."""
    u_ex = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    g_neu = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y)  # du/dx at x=1

    def run_sq(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("DG_P0"))
        A, b = assemble_system(V, DGPoissonRDGP0Form(penalty=10.0), SourceLinearForm(f_rhs))
        bc = CompositeBC(
            V,
            [
                DirichletBC(V, value=u_ex, tag="bottom"),
                DirichletBC(V, value=u_ex, tag="top"),
                DirichletBC(V, value=u_ex, tag="left"),
                NeumannBC(V, value=g_neu, tag="right"),
            ],
        )
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_sq)
    assert study["rates"]["L2"][-1] >= 0.90

    # Split-arc disk: u = x^2 - y^2 -> -Delta u = 0; du/dn on unit circle = 2(x^2 - y^2)
    u_harm = lambda x, y: x**2 - y**2
    g_harm_n = lambda x, y: 2.0 * (x**2 - y**2)
    disk = gmsh_disk(radius=1.0, mesh_size=0.15, boundary_split={"neumann": [0], "dirichlet": [1, 2, 3]})
    Vd = FunctionSpace(disk, create_element("DG_P0"))
    Ad, bd = assemble_system(Vd, DGPoissonRDGP0Form(penalty=10.0))
    bc_d = CompositeBC(
        Vd, [DirichletBC(Vd, value=u_harm, tag="dirichlet"), NeumannBC(Vd, value=g_harm_n, tag="neumann")]
    )
    Ad_bc, bd_bc = bc_d.apply(Ad, bd)
    ud = bc_d.recover(solve_linear(Ad_bc, bd_bc))
    errs_d = compute_errors(Vd, ud, u_harm)
    assert errs_d["L2"] < 0.15


def test_dg_rdg_p0_unit_disk_poisson():
    """Unit disk Poisson problem -Delta u = 1, u = 0 on boundary -> exact u = (1 - r^2) / 4."""
    u_ex = lambda x, y: 0.25 * (1.0 - x**2 - y**2)
    disk = gmsh_disk(order=1, radius=1.0, transfinite_n=15, transfinite_radial_n=15, to_quads=False)
    V = FunctionSpace(disk, create_element("DG_P0"))

    A, b = assemble_system(V, DGPoissonRDGP0Form(penalty=10.0), SourceLinearForm(1.0))
    bc = DirichletBC(V, value=0.0)
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc))
    errs = compute_errors(V, u_h, u_ex)
    assert errs["L2"] < 0.04


def test_dg_sipg_p2_dirichlet_convergence():
    """Verify optimal O(h^3) L2 convergence for DG_P2 with BC-agnostic DGPoissonSIPGForm + DirichletBC."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (2.0 * np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    def run_external(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("DG_P2"))
        A, b = assemble_system(V, DGPoissonSIPGForm(penalty=20.0), SourceLinearForm(f_rhs))
        bc = DirichletBC(V, value=0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex)

    study_ext = convergence_study([1 / 4, 1 / 8, 1 / 16], run_external)
    assert study_ext["rates"]["L2"][-1] >= 2.85


def test_dg_rdg_q0_quad_convergence_and_disk():
    """Verify RDG-P0 on DG_Q0 quads: symmetry, constants, O(h) square convergence, and quad disk."""
    mesh0 = structured_rectangle_quad(4, 4)
    V0 = FunctionSpace(mesh0, create_element("DG_Q0"))
    A0, b0 = assemble_system(V0, DGPoissonRDGP0Form(penalty=10.0))
    assert np.max(np.abs((A0 - A0.T).toarray())) < 1e-11
    assert np.linalg.norm(A0 @ np.ones(V0.n_dofs)) < 1e-11

    bc0 = DirichletBC(V0, value=2.5)
    u0 = bc0.recover(solve_linear(*bc0.apply(A0, b0)))
    assert compute_errors(V0, u0, lambda x, y: np.full_like(x, 2.5))["L2"] < 1e-10

    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (2.0 * np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    def run_sq(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_quad(n, n)
        V = FunctionSpace(mesh, create_element("DG_Q0"))
        A, b = assemble_system(V, DGPoissonRDGP0Form(penalty=10.0), SourceLinearForm(f_rhs))
        bc = DirichletBC(V, value=0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_sq)
    assert study["rates"]["L2"][-1] >= 0.90

    u_disk = lambda x, y: 0.25 * (1.0 - x**2 - y**2)
    disk_q = gmsh_disk(order=1, radius=1.0, transfinite_n=15, transfinite_radial_n=15, to_quads=True)
    Vd = FunctionSpace(disk_q, create_element("DG_Q0"))
    Ad, bd = assemble_system(Vd, DGPoissonRDGP0Form(penalty=10.0), SourceLinearForm(1.0))
    bcd = DirichletBC(Vd, value=0.0)
    ud = bcd.recover(solve_linear(*bcd.apply(Ad, bd)))
    assert compute_errors(Vd, ud, u_disk)["L2"] < 0.05


def test_dg_sipg_q1_quad_patch_convergence_and_curved_disk():
    """Verify DiscontinuousLagrangeQ1 ('DG_Q1'): symmetry, linear mixed-BC patch, O(h^2) rates, and curved disk."""
    mesh = structured_rectangle_quad(4, 4)
    V = FunctionSpace(mesh, create_element("DG_Q1"))
    assert V.n_dofs == 4 * mesh.n_cells

    A, b = assemble_system(V, DGPoissonSIPGForm(penalty=10.0))
    assert np.max(np.abs((A - A.T).toarray())) < 1e-11
    assert np.linalg.norm(A @ np.ones(V.n_dofs)) < 1e-11
    assert np.linalg.norm(b) == 0.0

    # Exact linear mixed Dirichlet/Neumann/Robin patch (also verifies 'u3' corner DOF in Linf_nodal)
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.5
    bc_mix = CompositeBC(
        V,
        [
            DirichletBC(V, value=u_lin, tag="left"),
            DirichletBC(V, value=u_lin, tag="bottom"),
            NeumannBC(V, value=2.0, tag="right"),
            RobinBC(V, alpha=2.0, value=lambda x, y: -3.0 + 2.0 * u_lin(x, y), tag="top"),
        ],
    )
    A_bc, b_bc = bc_mix.apply(A, b)
    assert np.max(np.abs((A_bc - A_bc.T).toarray())) < 1e-11
    u_patch = bc_mix.recover(solve_linear(A_bc, b_bc))
    errs_patch = compute_errors(V, u_patch, u_lin)
    assert errs_patch["L2"] < 1e-12
    assert errs_patch["Linf_nodal"] < 1e-12

    # Optimal O(h^2) L2 and O(h) H1_semi convergence on unit square
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    grad_ex = lambda x, y: (
        np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
        np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
    )
    f_rhs = lambda x, y: (2.0 * np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    def run_sq(h):
        n = int(round(1.0 / h))
        m_sq = structured_rectangle_quad(n, n)
        Vs = FunctionSpace(m_sq, create_element("DG_Q1"))
        As, bs = assemble_system(Vs, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(f_rhs))
        bcs = DirichletBC(Vs, value=0.0)
        us = bcs.recover(solve_linear(*bcs.apply(As, bs)))
        return compute_errors(Vs, us, u_ex, grad_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_sq)
    assert study["rates"]["L2"][-1] >= 1.90
    assert study["rates"]["H1_semi"][-1] >= 0.90

    # Curved quad disk with BernadouCurvedMap(degree=5): smooth Poisson & discontinuous Dirichlet boundary trace
    u_disk = lambda x, y: 0.25 * (1.0 - x**2 - y**2)
    disk_q = gmsh_disk(order=1, radius=1.0, transfinite_n=10, transfinite_radial_n=10, to_quads=True)
    gmap = BernadouCurvedMap(disk_q, CircleBoundary(1.0), degree=5, tag="boundary")
    Vd = FunctionSpace(disk_q, create_element("DG_Q1"), geometry_map=gmap)

    Ad, bd = assemble_system(Vd, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(1.0))
    bcd = DirichletBC(Vd, value=0.0)
    ud = bcd.recover(solve_linear(*bcd.apply(Ad, bd)))
    assert compute_errors(Vd, ud, u_disk)["L2"] < 3e-3

    Ad0, bd0 = assemble_system(Vd, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(0.0))
    bc_sign = DirichletBC(Vd, value=lambda x, y: np.sign(x), method="auto")
    u_sign = bc_sign.recover(solve_linear(*bc_sign.apply(Ad0, bd0), preconditioner="block_cholesky", space=Vd))
    thetas = np.array([0.0, 0.4, -0.4, np.pi, np.pi - 0.4, -np.pi + 0.4])
    pts = np.column_stack([0.999999 * np.cos(thetas), 0.999999 * np.sin(thetas)])
    vals = evaluate_at_points(Vd, u_sign, pts)["values"]
    assert np.allclose(vals, np.sign(pts[:, 0]), atol=1e-3)


def test_dg_interface_jump_exact_step_and_polynomial_patch():
    """Verify DGInterfaceJumpLinearForm reproduces exact step, flux jump, and piecewise-P2 jumps to machine zero."""
    # 1. Exact u(x, y) = sign(x) across embedded diameter on DG_P1, DG_P2 (tri) and DG_Q1 (quad)
    m_tri = gmsh_disk(radius=1.0, mesh_size=0.25, embed_curves={"diameter": ([(0.0, 1.0), (0.0, -1.0)], 0.1)})
    m_quad = gmsh_disk(
        radius=1.0, mesh_size=0.25, embed_curves={"diameter": ([(0.0, 1.0), (0.0, -1.0)], 0.12)}, to_quads="recombine"
    )

    for mesh, el_name, pen, lm in [
        (m_tri, "DG_P1", 10.0, "inradius"),
        (m_tri, "DG_P2", 25.0, "inradius"),
        (m_tri, "DG_P2", 15.0, "edge_length"),
        (m_quad, "DG_Q1", 18.0, "inradius"),
    ]:
        V = FunctionSpace(mesh, create_element(el_name))
        # penalty=None and length_measure=None inherit automatically from DGPoissonSIPGForm
        A, b = assemble_system(
            V, DGPoissonSIPGForm(penalty=pen, length_measure=lm), DGInterfaceJumpLinearForm("diameter", jump=2.0)
        )
        bc = DirichletBC(V, value=lambda x, y: np.sign(x), method="auto")
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="block_cholesky", space=V))
        assert compute_errors(V, u_h, lambda x, y: np.sign(x))["L2"] < 1e-12

    # Reversed explicit normal (-1, 0) with jump=-2.0 reproduces the exact same sign(x)
    V2 = FunctionSpace(m_tri, create_element("DG_P2"))
    A_r, b_r = assemble_system(
        V2, DGPoissonSIPGForm(penalty=12.0), DGInterfaceJumpLinearForm("diameter", jump=-2.0, normal=(-1.0, 0.0))
    )
    bc_r = DirichletBC(V2, value=lambda x, y: np.sign(x), method="auto")
    u_r = bc_r.recover(solve_linear(*bc_r.apply(A_r, b_r)))
    assert compute_errors(V2, u_r, lambda x, y: np.sign(x))["L2"] < 1e-12

    # 2. Pure normal-flux jump: u(x, y) = -0.5 * |x| (jump=0, flux_jump=-1, f=0) -> exact in DG_P1
    V1 = FunctionSpace(m_tri, create_element("DG_P1"))
    u_abs = lambda x, y: -0.5 * np.abs(x)
    A_f, b_f = assemble_system(
        V1, DGPoissonSIPGForm(penalty=10.0), DGInterfaceJumpLinearForm("diameter", jump=0.0, flux_jump=-1.0)
    )
    bc_f = DirichletBC(V1, value=u_abs, method="auto")
    u_hf = bc_f.recover(solve_linear(*bc_f.apply(A_f, b_f)))
    assert compute_errors(V1, u_hf, u_abs)["L2"] < 1e-12

    # 3. Combined spatially varying jump & flux jump: piecewise-P2 exact on DG_P2
    # u-(x,y) = x^2 + y (-Delta = -2), u+(x,y) = 2x^2 + 3x + y + 5 + y^2 (-Delta = -6)
    # On x=0 (n=(+1,0)): g_J = 5 + y^2, g_F = 3
    u_pw = lambda x, y: np.where(x < 0.0, x**2 + y, 2.0 * x**2 + 3.0 * x + y + 5.0 + y**2)
    f_pw = lambda x, y: np.where(x < 0.0, -2.0, -6.0)
    A_p, b_p = assemble_system(
        V2,
        DGPoissonSIPGForm(penalty=15.0),
        [SourceLinearForm(f_pw), DGInterfaceJumpLinearForm("diameter", jump=lambda x, y: 5.0 + y**2, flux_jump=3.0)],
    )
    bc_p = DirichletBC(V2, value=u_pw, method="auto")
    u_hp = bc_p.recover(solve_linear(*bc_p.apply(A_p, b_p)))
    assert compute_errors(V2, u_hp, u_pw)["L2"] < 1e-12


def test_dg_interface_jump_closed_ring_curved_and_validation():
    """Verify auto-outward closed-loop orientation, curved P2 ring interface, and validation errors."""
    ring = CircleBoundary(0.5)
    m_ring = gmsh_disk(radius=1.0, mesh_size=0.22, order=2, embed_curves={"ring": (ring, 0.12)})
    gmap = IsoparametricMap(create_element("P2"), use_geo_cells=True)
    V = FunctionSpace(m_ring, create_element("DG_P2"), geometry_map=gmap)

    # 1. Piecewise-constant radial step (u=-1 inside r<0.5, u=+2 outside r>0.5 => jump=+3 outward)
    # Verify auto shoelace orientation (normal=None), BoundaryCurve normal, and callable normal all match exactly
    u_step = lambda x, y: np.where(x**2 + y**2 < 0.25, -1.0, 2.0)
    for norm_spec in (None, ring, lambda x, y: (x, y)):
        A, b = assemble_system(
            V, DGPoissonSIPGForm(penalty=15.0), DGInterfaceJumpLinearForm("ring", jump=3.0, normal=norm_spec)
        )
        bc = DirichletBC(V, value=2.0, method="auto")
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="block_cholesky", space=V))
        assert compute_errors(V, u_h, u_step)["L2"] < 1e-12

    # 2. Curved radial interface with both value jump (2.25) and flux jump (+3.0):
    # u-(r) = 1 - r^2 (-Delta = 4) for r < 0.5; u+(r) = 3 + 2*(r^2 - 0.25) (-Delta = -8) for r > 0.5
    # Verify optimal O(h^3) curved isoparametric DG_P2 convergence across the curved jump interface
    u_rad = lambda x, y: np.where(x**2 + y**2 < 0.25, 1.0 - (x**2 + y**2), 3.0 + 2.0 * (x**2 + y**2 - 0.25))
    f_rad = lambda x, y: np.where(x**2 + y**2 < 0.25, 4.0, -8.0)

    def _run_curved_ring(h: float) -> float:
        m_c = gmsh_disk(radius=1.0, mesh_size=h, order=2, embed_curves={"ring": (ring, 0.6 * h)})
        V_c = FunctionSpace(m_c, create_element("DG_P2"), geometry_map=gmap)
        A_r, b_r = assemble_system(
            V_c,
            DGPoissonSIPGForm(penalty=20.0),
            [SourceLinearForm(f_rad), DGInterfaceJumpLinearForm("ring", jump=2.25, flux_jump=3.0)],
        )
        bc_r = DirichletBC(V_c, value=4.5, method="auto")
        u_hr = bc_r.recover(solve_linear(*bc_r.apply(A_r, b_r), preconditioner="block_cholesky", space=V_c))
        return compute_errors(V_c, u_hr, u_rad)["L2"]

    e_coarse = _run_curved_ring(0.28)
    e_fine = _run_curved_ring(0.14)
    rate_ring = float(np.log2(e_coarse / e_fine))
    assert e_fine < 5e-5
    assert rate_ring >= 2.7

    # 3. Validation errors
    with pytest.raises(ValueError, match="non-empty string"):
        DGInterfaceJumpLinearForm("")
    with pytest.raises(ValueError, match="penalty must be > 0"):
        DGInterfaceJumpLinearForm("ring", jump=1.0, penalty=0.0)
    with pytest.raises(ValueError, match="length_measure"):
        DGInterfaceJumpLinearForm("ring", jump=1.0, length_measure="bad")

    m_d = gmsh_disk(radius=1.0, mesh_size=0.3, embed_curves={"diameter": [(0.0, 1.0), (0.0, -1.0)]})
    V_p1 = FunctionSpace(m_d, create_element("P1"))
    V_dg0 = FunctionSpace(m_d, create_element("DG_P0"))
    V_dg1 = FunctionSpace(m_d, create_element("DG_P1"))

    with pytest.raises(ValueError, match="discontinuous DG element"):
        DGInterfaceJumpLinearForm("diameter", jump=1.0).assemble(V_p1, np.zeros(V_p1.n_dofs))
    with pytest.raises(ValueError, match="discontinuous DG element"):
        DGInterfaceJumpLinearForm("diameter", jump=1.0).assemble(V_dg0, np.zeros(V_dg0.n_dofs))
    with pytest.raises(KeyError, match="missing"):
        DGInterfaceJumpLinearForm("missing", jump=1.0).assemble(V_dg1, np.zeros(V_dg1.n_dofs))
    with pytest.raises(ValueError, match="exterior boundary edges"):
        DGInterfaceJumpLinearForm("outer", jump=1.0).assemble(V_dg1, np.zeros(V_dg1.n_dofs))
    with pytest.raises(ValueError, match="tangent"):
        DGInterfaceJumpLinearForm("diameter", jump=1.0, normal=(0.0, 1.0)).assemble(V_dg1, np.zeros(V_dg1.n_dofs))

    # Non-collinear open polyline requires explicit normal
    m_v = gmsh_disk(radius=1.0, mesh_size=0.3, embed_curves={"vpoly": [(-0.5, -0.3), (0.0, 0.3), (0.5, -0.3)]})
    V_v = FunctionSpace(m_v, create_element("DG_P1"))
    with pytest.raises(ValueError, match="non-collinear open interface"):
        DGInterfaceJumpLinearForm("vpoly", jump=1.0).assemble(V_v, np.zeros(V_v.n_dofs))
    b_v = np.zeros(V_v.n_dofs)
    DGInterfaceJumpLinearForm("vpoly", jump=1.0, normal=(0.0, 1.0)).assemble(V_v, b_v)
    assert np.linalg.norm(b_v) > 0.0
