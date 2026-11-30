"""DG-SIPG tests: penalty scaling (M3), outward normal orientation (M4), and mixed BC tagging (M5)."""

import numpy as np

from fem import (
    DGPoissonSIPGForm,
    FunctionSpace,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    solve_linear,
)
from fem.mesh import gmsh_disk, structured_rectangle_tri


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
