"""
DG-SIPG tests: penalty scaling (M3), outward normal orientation (M4), and mixed BC tagging (M5).
Reconstructed DG (P0-P1 RDG-SIPG) tests for DG_P0 with external boundary conditions.
"""

import numpy as np

from fem import (
    CompositeBC,
    DGPoissonRDGP0Form,
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    NeumannBC,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    solve_linear,
)
from fem.mesh import gmsh_disk, structured_rectangle_quad, structured_rectangle_tri


def test_dg_sipg_linear_patch_mixed_bc_exact():
    """Linear solution with mixed Dirichlet/Neumann BCs must be exact to machine precision."""
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.5
    # On right (x=1, normal=(1,0)): du/dn = 2.0
    # On top (y=1, normal=(0,1)): du/dn = -3.0
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("DG_P1"))

    form = DGPoissonSIPGForm(
        penalty=10.0,
        f=0.0,
        dirichlet_tags=("left", "bottom"),
        neumann_tags=("right", "top"),
        g_dirichlet=u_lin,
        g_neumann=lambda x, y: np.where(np.isclose(x, 1.0), 2.0, -3.0),
    )
    A, b = assemble_system(V, form)
    # Verify symmetry of DG-SIPG matrix
    assert np.max(np.abs((A - A.T).toarray())) < 1e-11
    u_h = solve_linear(A, b)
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
        form = DGPoissonSIPGForm(
            penalty=10.0,
            f=f_rhs,
            dirichlet_tags=("bottom", "top", "left"),
            neumann_tags=("right",),
            g_dirichlet=u_ex,
            g_neumann=g_neu,
        )
        A, b = assemble_system(V, form)
        u_h = solve_linear(A, b)
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_sq)
    assert study["rates"]["L2"][-1] >= 1.90

    # Split-arc disk with Neumann on arc 0 (first quadrant), Dirichlet on arcs 1, 2, 3
    # u = x^2 - y^2 -> -Delta u = 0; du/dn on unit circle = 2(x^2 - y^2)
    u_harm = lambda x, y: x**2 - y**2
    g_harm_n = lambda x, y: 2.0 * (x**2 - y**2)
    disk = gmsh_disk(radius=1.0, mesh_size=0.2, boundary_split={"neumann": [0], "dirichlet": [1, 2, 3]})
    Vd = FunctionSpace(disk, create_element("DG_P1"))
    form_d = DGPoissonSIPGForm(
        penalty=10.0,
        f=0.0,
        dirichlet_tags=("dirichlet",),
        neumann_tags=("neumann",),
        g_dirichlet=u_harm,
        g_neumann=g_harm_n,
    )
    Ad, bd = assemble_system(Vd, form_d)
    ud = solve_linear(Ad, bd)
    errs_d = compute_errors(Vd, ud, u_harm)
    assert errs_d["L2"] < 0.02


def test_dg_sipg_crouzeix_raviart_patch_and_convergence():
    """CrouzeixRaviartP1 ('CR') must work on DGPoissonSIPGForm with exact linear patch and O(h^2) convergence."""
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.5
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("CR"))
    form = DGPoissonSIPGForm(
        penalty=10.0,
        f=0.0,
        dirichlet_tags=("left", "bottom"),
        neumann_tags=("right", "top"),
        g_dirichlet=u_lin,
        g_neumann=lambda x, y: np.where(np.isclose(x, 1.0), 2.0, -3.0),
    )
    A, b = assemble_system(V, form)
    assert np.max(np.abs((A - A.T).toarray())) < 1e-11
    u_h = solve_linear(A, b)
    assert compute_errors(V, u_h, u_lin)["L2"] < 1e-12

    u_ex = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (1.25 * np.pi**2) * np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    g_neu = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y)

    def run_cr(h):
        n = int(round(1.0 / h))
        Vs = FunctionSpace(structured_rectangle_tri(n, n), create_element("CR"))
        fm = DGPoissonSIPGForm(
            penalty=10.0,
            f=f_rhs,
            dirichlet_tags=("bottom", "top", "left"),
            neumann_tags=("right",),
            g_dirichlet=u_ex,
            g_neumann=g_neu,
        )
        A_, b_ = assemble_system(Vs, fm)
        return compute_errors(Vs, solve_linear(A_, b_), u_ex)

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
    """Verify optimal O(h^3) L2 convergence for DG_P2 with both internal and external DirichletBC."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (2.0 * np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    def run_internal(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("DG_P2"))
        A, b = assemble_system(
            V, DGPoissonSIPGForm(penalty=20.0, f=f_rhs, dirichlet_tags=("boundary",), g_dirichlet=0.0)
        )
        u_h = solve_linear(A, b)
        return compute_errors(V, u_h, u_ex)

    def run_external(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("DG_P2"))
        A, b = assemble_system(V, DGPoissonSIPGForm(penalty=20.0, dirichlet_tags=()), SourceLinearForm(f_rhs))
        bc = DirichletBC(V, value=0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, u_h, u_ex)

    study_int = convergence_study([1 / 4, 1 / 8, 1 / 16], run_internal)
    study_ext = convergence_study([1 / 4, 1 / 8, 1 / 16], run_external)
    assert study_int["rates"]["L2"][-1] >= 2.85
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
