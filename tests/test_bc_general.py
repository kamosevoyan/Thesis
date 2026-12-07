"""Tests for general boundary conditions: Robin, 3D Nitsche, composite mixed BCs,
Kirchhoff simply-supported/cantilever/elastic plates, Nitsche slope, inhomogeneous ClampedBC,
periodic BCs, and weak/periodic/mixed eigenvalue problems.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from fem import (
    BendingMomentLinearForm,
    BiharmonicForm,
    ClampedBC,
    CompositeBC,
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    MassForm,
    NeumannLinearForm,
    NitscheDirichletBC,
    NitscheNormalSlopeBC,
    PeriodicBC,
    PlateRobinBC,
    PoissonForm,
    PoissonHermiteBC,
    RobinBC,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    solve_eigenproblem,
    solve_linear,
)
from fem.mesh import gmsh_disk, structured_box_tet, structured_rectangle_quad, structured_rectangle_tri


def test_robin_bc_2d_and_3d_patch_and_convergence():
    """Verify RobinBC across 2D Lagrange/macro-C1/Argyris/DG_P1/curved-P3 and 3D P1_3D."""
    # 1. All-Robin 2D quadratic patch on [0, 1]^2 (P2, HCT, Argyris)
    u_q = lambda x, y: x**2 + y**2 - 0.5 * x * y
    grad_q = lambda x, y: (2.0 * x - 0.5 * y, 2.0 * y - 0.5 * x)
    alpha = 2.0
    robin_bcs = lambda V: CompositeBC(
        V,
        [
            RobinBC(V, alpha=alpha, value=lambda x, y: 0.5 * y + 2.0 * y**2, tag="left"),
            RobinBC(V, alpha=alpha, value=lambda x, y: 4.0 - 1.5 * y + 2.0 * y**2, tag="right"),
            RobinBC(V, alpha=alpha, value=lambda x, y: 0.5 * x + 2.0 * x**2, tag="bottom"),
            RobinBC(V, alpha=alpha, value=lambda x, y: 4.0 - 1.5 * x + 2.0 * x**2, tag="top"),
        ],
    )
    mesh3 = structured_rectangle_tri(3, 3)
    for el_name in ("P2", "HCT", "Argyris"):
        V = FunctionSpace(mesh3, create_element(el_name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))
        bc = robin_bcs(V)
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        errs = compute_errors(V, u_h, u_q, grad_q)
        assert errs["L2"] < 1e-11
        assert errs["H1_semi"] < 1e-10

    # 2. Mixed Dirichlet (left, bottom) + Robin (right) + Neumann (top) convergence
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y) + 0.3 * x + 0.5
    grad_ex = lambda x, y: (
        np.pi * np.cos(np.pi * x) * np.sin(np.pi * y) + 0.3,
        np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
    )
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    for el_name, ns, min_rate in (("P2", [4, 8, 16], 2.90), ("HCT", [2, 4, 8], 3.50), ("Argyris", [2, 4, 8], 5.0)):

        def run_mix(h, name=el_name):
            n = int(round(1.0 / h))
            m = structured_rectangle_tri(n, n)
            V_sp = FunctionSpace(m, create_element(name))
            A_m, b_m = assemble_system(
                V_sp,
                PoissonForm(),
                [SourceLinearForm(f_rhs), NeumannLinearForm(lambda x, y: -np.pi * np.sin(np.pi * x), tag="top")],
            )
            bc_cls = PoissonHermiteBC if "ux" in V_sp.element.dof_layout.vertex_dofs else DirichletBC
            if bc_cls is PoissonHermiteBC:
                b_l = bc_cls(V_sp, u_val=u_ex, grad_val=grad_ex, tag="left")
                b_b = bc_cls(V_sp, u_val=u_ex, grad_val=grad_ex, tag="bottom")
            else:
                b_l = bc_cls(V_sp, value=u_ex, tag="left")
                b_b = bc_cls(V_sp, value=u_ex, tag="bottom")
            b_r = RobinBC(V_sp, alpha=2.0, value=lambda x, y: 1.9 - np.pi * np.sin(np.pi * y), tag="right")
            comp = CompositeBC(V_sp, [b_l, b_b, b_r])
            u_h = comp.recover(solve_linear(*comp.apply(A_m, b_m), preconditioner="jacobi"))
            return compute_errors(V_sp, u_h, u_ex, grad_ex)

        study = convergence_study([1.0 / n for n in ns], run_mix)
        assert study["rates"]["L2"][-1] >= min_rate

    # 3. Curved P3 Gmsh disk with pure RobinBC: -Delta u = 1, u = (1-r^2)/4 + 1 -> du/dn + 3u = 2.5
    u_disk = lambda x, y: (1.0 - x**2 - y**2) / 4.0 + 1.0
    disk = gmsh_disk(radius=1.0, mesh_size=0.2, order=3)
    V_p3 = FunctionSpace(disk, create_element("P3"))
    A_d, b_d = assemble_system(V_p3, PoissonForm(), SourceLinearForm(1.0))
    rb_d = RobinBC(V_p3, alpha=3.0, value=2.5, tag="outer")
    u_d = solve_linear(*rb_d.apply(A_d, b_d))
    assert compute_errors(V_p3, u_d, u_disk)["L2"] < 5e-4

    # 4. DG_P1 with DGPoissonSIPGForm + CompositeBC (Dirichlet + Robin) linear patch
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.0
    V_dg = FunctionSpace(mesh3, create_element("DG_P1"))
    A_dg, b_dg = assemble_system(V_dg, DGPoissonSIPGForm(penalty=10.0))
    bc_dg = CompositeBC(
        V_dg,
        [
            DirichletBC(V_dg, value=u_lin, tag="left"),
            DirichletBC(V_dg, value=u_lin, tag="bottom"),
            DirichletBC(V_dg, value=u_lin, tag="top"),
            RobinBC(V_dg, alpha=2.0, value=lambda x, y: 2.0 + 2.0 * u_lin(x, y), tag="right"),
        ],
    )
    u_dg = bc_dg.recover(solve_linear(*bc_dg.apply(A_dg, b_dg)))
    assert compute_errors(V_dg, u_dg, u_lin)["L2"] < 1e-12

    # 5. 3D P1_3D linear patch with Robin on x1 and Dirichlet on other 5 faces
    u_3d = lambda x, y, z: x + 2.0 * y - 3.0 * z + 0.5
    box = structured_box_tet(2, 2, 2)
    V_3d = FunctionSpace(box, create_element("P1_3D"))
    A_3, b_3 = assemble_system(V_3d, PoissonForm(), SourceLinearForm(0.0))
    bcs_3d = [DirichletBC(V_3d, value=u_3d, tag=t) for t in ("x0", "y0", "y1", "z0", "z1")]
    bcs_3d.append(RobinBC(V_3d, alpha=2.0, value=lambda x, y, z: 1.0 + 2.0 * u_3d(x, y, z), tag="x1"))
    comp_3d = CompositeBC(V_3d, bcs_3d)
    u_3h = solve_linear(*comp_3d.apply(A_3, b_3))
    assert compute_errors(V_3d, u_3h, u_3d)["L2"] < 1e-12


def test_robin_and_nitsche_eigenvalues():
    """Verify mixed Dirichlet+Robin eigenvalues, 2D weak Nitsche eigenvalues, and 3D Nitsche Poisson."""
    # Exact transcendental roots of k*cos(k) + alpha*sin(k) = 0 with alpha = 2.0
    alpha = 2.0
    ks = [
        brentq(lambda k: k * np.cos(k) + alpha * np.sin(k), (m + 0.5) * np.pi + 1e-4, (m + 1.0) * np.pi - 1e-4)
        for m in range(4)
    ]
    exact_mixed = np.sort([km**2 + (n * np.pi) ** 2 for km in ks for n in range(1, 5)])[:4]

    for el_name, n, tol in (("P2", 12, 1e-3), ("Argyris", 4, 1e-3)):
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element(el_name))
        A = assemble_matrix(V, PoissonForm())
        M = assemble_matrix(V, MassForm())
        cls = PoissonHermiteBC if "ux" in V.element.dof_layout.vertex_dofs else DirichletBC
        bcs = [cls(V, 0.0, tag=t) for t in ("left", "bottom", "top")] + [
            RobinBC(V, alpha=alpha, value=0.0, tag="right")
        ]
        evals, _ = solve_eigenproblem(A, M, k=4, bc=bcs)
        assert np.max(np.abs(evals - exact_mixed) / exact_mixed) < tol

    # Weak NitscheDirichletBC eigenvalues (including HCT macro and Argyris)
    exact_sq = (np.pi**2) * np.array([2.0, 5.0, 5.0, 8.0])
    for el_name, n in (("P2", 10), ("HCT", 6), ("Argyris", 4)):
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element(el_name))
        A = assemble_matrix(V, PoissonForm())
        M = assemble_matrix(V, MassForm())
        evals, _ = solve_eigenproblem(A, M, k=4, bc=NitscheDirichletBC(V, penalty=40.0))
        assert np.all(evals > 19.0)
        assert np.max(np.abs(evals - exact_sq) / exact_sq) < 5e-3

    # 3D NitscheDirichletBC linear patch & O(h^2) convergence
    u_3lin = lambda x, y, z: x - 2.0 * y + 3.0 * z + 1.0
    box2 = structured_box_tet(2, 2, 2)
    V2 = FunctionSpace(box2, create_element("P1_3D"))
    A2, b2 = assemble_system(V2, PoissonForm(), SourceLinearForm(0.0))
    u2 = solve_linear(*NitscheDirichletBC(V2, value=u_3lin, penalty=20.0).apply(A2, b2))
    assert compute_errors(V2, u2, u_3lin)["L2"] < 1e-12

    u_3sin = lambda x, y, z: np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
    f_3sin = lambda x, y, z: 3.0 * (np.pi**2) * u_3sin(x, y, z)
    study3 = convergence_study(
        [1.0 / 4, 1.0 / 8, 1.0 / 12],
        lambda h: compute_errors(
            V_3 := FunctionSpace(
                structured_box_tet(int(round(1.0 / h)), int(round(1.0 / h)), int(round(1.0 / h))),
                create_element("P1_3D"),
            ),
            solve_linear(
                *NitscheDirichletBC(V_3, value=0.0, penalty=20.0).apply(
                    *assemble_system(V_3, PoissonForm(), SourceLinearForm(f_3sin))
                )
            ),
            u_3sin,
        ),
    )
    assert study3["rates"]["L2"][-1] >= 1.85


def test_composite_mixed_c1_no_corner_overconstraint():
    """Partial-tag PoissonHermiteBC on 'left' ONLY leaves du/dn free at Dirichlet-Neumann corners."""
    u_q = lambda x, y: x**2 + 2.0 * x * y - y**2
    grad_q = lambda x, y: (2.0 * x + 2.0 * y, 2.0 * x - 2.0 * y)
    mesh = structured_rectangle_quad(3, 3)
    mesh_tri = structured_rectangle_tri(3, 3)

    for el_name in ("Hermite", "HCT", "BicubicHermite", "Argyris"):
        m = mesh if el_name == "BicubicHermite" else mesh_tri
        V = FunctionSpace(m, create_element(el_name))
        forms = [
            SourceLinearForm(0.0),
            NeumannLinearForm(lambda x, y: 2.0 * x + 2.0 * y, tag="right"),
            NeumannLinearForm(lambda x, y: -(2.0 * x - 2.0 * y), tag="bottom"),
            NeumannLinearForm(lambda x, y: 2.0 * x - 2.0 * y, tag="top"),
        ]
        A, b = assemble_system(V, PoissonForm(), forms)
        bc = PoissonHermiteBC(V, u_val=u_q, grad_val=grad_q, tag="left")
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        errs = compute_errors(V, u_h, u_q, grad_q)
        assert errs["L2"] < 1e-11
        assert errs["H1_semi"] < 1e-10


def test_simply_supported_kirchhoff_plate_static_and_eigenvalues():
    """Verify SimplySupportedBC + BiharmonicForm('kirchhoff', nu=0.3) across all 6 plate elements."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: 4.0 * (np.pi**4) * np.sin(np.pi * x) * np.sin(np.pi * y)
    exact_ev = (np.pi**4) * np.array([4.0, 25.0, 25.0, 64.0])

    # Static convergence across all 6 plate elements
    for el_name, ns, min_rate in (
        ("Morley", [4, 8, 16], 1.85),
        ("rHCT", [4, 8, 16], 1.95),
        ("HCT", [4, 8, 16], 3.50),
        ("BicubicHermite", [4, 8, 16], 3.80),
        ("Bell", [2, 4, 8], 4.40),
        ("Argyris", [2, 4], 5.50),
    ):

        def run_ss(h, name=el_name):
            n = int(round(1.0 / h))
            m = structured_rectangle_quad(n, n) if name == "BicubicHermite" else structured_rectangle_tri(n, n)
            V = FunctionSpace(m, create_element(name))
            A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=0.3), SourceLinearForm(f_rhs))
            bc = SimplySupportedBC(V, u_val=0.0)
            u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
            return compute_errors(V, u_h, u_ex)

        study = convergence_study([1.0 / n for n in ns], run_ss)
        assert study["rates"]["L2"][-1] >= min_rate

    # Eigenvalues across all 6 plate elements
    for el_name, n, tol in (
        ("Argyris", 4, 5e-4),
        ("Bell", 4, 1e-3),
        ("BicubicHermite", 6, 1.5e-3),
        ("HCT", 6, 4e-2),
        ("rHCT", 8, 6e-2),
        ("Morley", 8, 2.5e-1),
    ):
        m = structured_rectangle_quad(n, n) if el_name == "BicubicHermite" else structured_rectangle_tri(n, n)
        V = FunctionSpace(m, create_element(el_name))
        A = assemble_matrix(V, BiharmonicForm("kirchhoff", nu=0.3))
        M = assemble_matrix(V, MassForm())
        evals, _ = solve_eigenproblem(A, M, k=4, sigma=0.0, bc=SimplySupportedBC(V))
        assert np.all(evals > 250.0)
        assert np.max(np.abs(evals - exact_ev) / exact_ev) < tol


def test_cantilever_kirchhoff_plate_moment_and_shear_patch():
    """Exact cubic cantilever u = x^3/6 + x^2/2 with nu=0.3 using BendingMomentLinearForm & NeumannLinearForm."""
    u_ex = lambda x, y: (x**3) / 6.0 + 0.5 * (x**2)
    grad_ex = lambda x, y: (0.5 * x**2 + x, np.zeros_like(x))

    for el_name in ("HCT", "BicubicHermite", "Bell", "Argyris"):
        mesh = structured_rectangle_quad(3, 3) if el_name == "BicubicHermite" else structured_rectangle_tri(3, 3)
        V = FunctionSpace(mesh, create_element(el_name))
        forms = [
            BendingMomentLinearForm(2.0, tag="right"),
            NeumannLinearForm(-1.0, tag="right"),
            BendingMomentLinearForm(lambda x, y: 0.3 * (x + 1.0), tag="top"),
            BendingMomentLinearForm(lambda x, y: 0.3 * (x + 1.0), tag="bottom"),
        ]
        A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=0.3), forms)
        bc = ClampedBC(V, u_val=0.0, tag="left", constrain_hessian=(el_name in ("Argyris", "Bell")))
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        errs = compute_errors(V, u_h, u_ex, grad_ex)
        assert errs["L2"] < 1e-11
        assert errs["H1_semi"] < 1e-10


def test_inhomogeneous_clamped_bc_with_hessian():
    """Verify ClampedBC inhomogeneous hess_val (explicit & FD) on Argyris/Bell and uxy on BicubicHermite."""
    u_q = lambda x, y: ((1.0 - x**2 - y**2) ** 2) / 64.0
    grad_q = lambda x, y: (-x * (1.0 - x**2 - y**2) / 16.0, -y * (1.0 - x**2 - y**2) / 16.0)
    hess_q = lambda x, y: ((3.0 * x**2 + y**2 - 1.0) / 16.0, (2.0 * x * y) / 16.0, (x**2 + 3.0 * y**2 - 1.0) / 16.0)
    mesh_t = structured_rectangle_tri(3, 3)
    for el_name in ("Argyris", "Bell"):
        V = FunctionSpace(mesh_t, create_element(el_name))
        A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(1.0))
        for hv in (hess_q, None):
            bc = ClampedBC(V, u_val=u_q, grad_val=grad_q, constrain_hessian=True, hess_val=hv)
            u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
            errs = compute_errors(V, u_h, u_q, grad_q)
            assert errs["L2"] < 1e-10

    # Bicubic patch with nonzero uxy on boundary
    u_bi = lambda x, y: x**2 * y**2 + x**3 * y - 0.5 * x * y**3
    grad_bi = lambda x, y: (2.0 * x * y**2 + 3.0 * x**2 * y - 0.5 * y**3, 2.0 * x**2 * y + x**3 - 1.5 * x * y**2)
    f_bi = lambda x, y: 8.0
    V_bi = FunctionSpace(structured_rectangle_quad(3, 3), create_element("BicubicHermite"))
    A_bi, b_bi = assemble_system(V_bi, BiharmonicForm("hessian"), SourceLinearForm(f_bi))
    bc_bi = ClampedBC(V_bi, u_val=u_bi, grad_val=grad_bi)
    u_bih = solve_linear(*bc_bi.apply(A_bi, b_bi), preconditioner="jacobi")
    assert compute_errors(V_bi, u_bih, u_bi, grad_bi)["L2"] < 1e-11


def test_nitsche_normal_slope_and_plate_robin():
    """Verify 4th-order NitscheNormalSlopeBC (patch, convergence, eigenvalues) and PlateRobinBC."""
    # 1. Exact quartic patch with SimplySupportedBC + NitscheNormalSlopeBC on Argyris & Bell
    u_q = lambda x, y: ((1.0 - x**2 - y**2) ** 2) / 64.0
    grad_q = lambda x, y: (-x * (1.0 - x**2 - y**2) / 16.0, -y * (1.0 - x**2 - y**2) / 16.0)
    mesh3 = structured_rectangle_tri(3, 3)

    def dn_q(x, y):
        gx, gy = grad_q(x, y)
        # On unit square edges, outward normal is piecewise constant
        nx = np.where(np.isclose(x, 1.0), 1.0, np.where(np.isclose(x, 0.0), -1.0, 0.0))
        ny = np.where(np.isclose(y, 1.0), 1.0, np.where(np.isclose(y, 0.0), -1.0, 0.0))
        return gx * nx + gy * ny

    for el_name in ("Argyris", "Bell"):
        V = FunctionSpace(mesh3, create_element(el_name))
        A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=0.3), SourceLinearForm(1.0))
        bc = CompositeBC(
            V,
            [
                SimplySupportedBC(V, u_val=u_q, grad_val=grad_q),
                NitscheNormalSlopeBC(V, value=dn_q, nu=0.3, penalty=20.0),
            ],
        )
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        assert compute_errors(V, u_h, u_q, grad_q)["L2"] < 1e-10

    # 2. Optimal clamped convergence using weak NitscheNormalSlopeBC across C1 elements
    u_c = lambda x, y: (np.sin(np.pi * x) ** 2) * (np.sin(np.pi * y) ** 2)
    f_c = lambda x, y: (
        0.25
        * ((2.0 * np.pi) ** 4)
        * (
            -np.cos(2.0 * np.pi * x) * (1.0 - np.cos(2.0 * np.pi * y))
            - (1.0 - np.cos(2.0 * np.pi * x)) * np.cos(2.0 * np.pi * y)
            + 2.0 * np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        )
    )
    for el_name, ns, min_rate in (
        ("rHCT", [4, 8, 16], 1.95),
        ("HCT", [4, 8, 16], 3.40),
        ("BicubicHermite", [4, 8, 16], 3.70),
        ("Bell", [2, 4, 8], 4.20),
        ("Argyris", [2, 4], 5.50),
    ):

        def run_ns(h, name=el_name):
            n = int(round(1.0 / h))
            m = structured_rectangle_quad(n, n) if name == "BicubicHermite" else structured_rectangle_tri(n, n)
            V_sp = FunctionSpace(m, create_element(name))
            A_m, b_m = assemble_system(V_sp, BiharmonicForm("hessian"), SourceLinearForm(f_c))
            comp = CompositeBC(
                V_sp, [SimplySupportedBC(V_sp, u_val=0.0), NitscheNormalSlopeBC(V_sp, value=0.0, nu=0.0, penalty=30.0)]
            )
            u_h = comp.recover(solve_linear(*comp.apply(A_m, b_m), preconditioner="jacobi"))
            return compute_errors(V_sp, u_h, u_c)

        study = convergence_study([1.0 / n for n in ns], run_ns)
        assert study["rates"]["L2"][-1] >= min_rate

    # 3. Clamped Biharmonic eigenvalues via NitscheNormalSlopeBC (zero negative spurious modes!)
    for el_name, n in (("Argyris", 4), ("HCT", 6)):
        V = FunctionSpace(structured_rectangle_tri(n, n), create_element(el_name))
        A = assemble_matrix(V, BiharmonicForm("hessian"))
        M = assemble_matrix(V, MassForm())
        bc = CompositeBC(V, [SimplySupportedBC(V), NitscheNormalSlopeBC(V, nu=0.0, penalty=30.0)])
        evals, _ = solve_eigenproblem(A, M, k=4, sigma=0.0, bc=bc)
        assert np.all(evals > 800.0)
        assert abs(evals[0] - 1294.934) / 1294.934 < 3e-2

    # 4. PlateRobinBC static elastic cantilever patch + eigenvalue transition SS -> clamped
    u_cant = lambda x, y: (x**3) / 6.0 + 0.5 * (x**2)
    grad_cant = lambda x, y: (0.5 * x**2 + x, np.zeros_like(x))
    for el_name in ("Argyris", "HCT"):
        V = FunctionSpace(mesh3, create_element(el_name))
        forms = [
            BendingMomentLinearForm(lambda x, y: 0.3 * (x + 1.0), tag="top"),
            BendingMomentLinearForm(lambda x, y: 0.3 * (x + 1.0), tag="bottom"),
        ]
        A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=0.3), forms)
        bc = CompositeBC(
            V,
            [
                ClampedBC(V, tag="left", constrain_hessian=(el_name == "Argyris")),
                PlateRobinBC(V, k_w=3.0, k_theta=5.0, shear=1.0, moment=9.5, tag="right"),
            ],
        )
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        assert compute_errors(V, u_h, u_cant, grad_cant)["L2"] < 1e-11

    V_sw = FunctionSpace(structured_rectangle_tri(4, 4), create_element("Argyris"))
    A_sw = assemble_matrix(V_sw, BiharmonicForm("hessian"))
    M_sw = assemble_matrix(V_sw, MassForm())
    lam1 = []
    for k_theta in (0.0, 10.0, 1e6):
        bc_sw = CompositeBC(V_sw, [SimplySupportedBC(V_sw), PlateRobinBC(V_sw, k_theta=k_theta)])
        ev_sw, _ = solve_eigenproblem(A_sw, M_sw, k=2, sigma=0.0, bc=bc_sw)
        lam1.append(float(ev_sw[0]))
    assert abs(lam1[0] - 4.0 * (np.pi**4)) < 0.1
    assert lam1[0] < lam1[1] < lam1[2]
    assert abs(lam1[2] - 1294.934) / 1294.934 < 5e-3


def test_periodic_bc_1d_2d_3d_and_eigenvalues():
    """Verify doubly periodic torus (2D), periodic cylinder + Dirichlet eigenvalues, torus zero mode, and 3D periodic."""
    # 1. Doubly periodic torus: -Delta u + u = f on [0, 1]^2 across diverse elements
    u_per = lambda x, y: np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y) + 0.5 * np.sin(4.0 * np.pi * x)
    grad_per = lambda x, y: (
        -2.0 * np.pi * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y) + 2.0 * np.pi * np.cos(4.0 * np.pi * x),
        2.0 * np.pi * np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y),
    )
    f_per = lambda x, y: (
        (8.0 * np.pi**2 + 1.0) * np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)
        + (16.0 * np.pi**2 + 1.0) * 0.5 * np.sin(4.0 * np.pi * x)
    )
    for el_name, n, tol in (
        ("Q1", 16, 1e-1),
        ("CR", 16, 4e-2),
        ("P2", 12, 3e-3),
        ("P3", 8, 1e-3),
        ("Hermite", 8, 5e-3),
        ("BicubicHermite", 6, 4e-3),
        ("HCT", 6, 4e-3),
        ("Argyris", 4, 2e-3),
    ):
        mesh = (
            structured_rectangle_quad(n, n) if el_name in ("Q1", "BicubicHermite") else structured_rectangle_tri(n, n)
        )
        V = FunctionSpace(mesh, create_element(el_name))
        A = assemble_matrix(V, PoissonForm()) + assemble_matrix(V, MassForm())
        _, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_per))
        pbc = PeriodicBC(V, [("left", "right"), ("bottom", "top")])
        u_h = pbc.recover(solve_linear(*pbc.apply(A, b), preconditioner="jacobi"))
        errs = compute_errors(V, u_h, u_per, grad_per)
        assert errs["L2"] < tol

    # 2. Periodic cylinder eigenvalues: periodic left<->right + Dirichlet bottom/top -> (2*pi*m)^2 + (pi*n)^2
    # Sorted: (0,1)=1, (1,1)=5... wait m=0,n=1 -> 1; m=0,n=2 -> 4; m=+-1,n=1 -> 5, 5
    exact_cyl = (np.pi**2) * np.array([1.0, 4.0, 5.0, 5.0])
    for el_name, n in (("P2", 12), ("HCT", 6), ("Argyris", 4)):
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element(el_name))
        A = assemble_matrix(V, PoissonForm())
        M = assemble_matrix(V, MassForm())
        dir_cls = PoissonHermiteBC if "ux" in V.element.dof_layout.vertex_dofs else DirichletBC
        bc = CompositeBC(
            V, [PeriodicBC(V, ("left", "right")), dir_cls(V, 0.0, tag="bottom"), dir_cls(V, 0.0, tag="top")]
        )
        evals, _ = solve_eigenproblem(A, M, k=4, sigma=0.0, bc=bc)
        assert np.max(np.abs(evals - exact_cyl) / exact_cyl) < 1e-3

    # 3. Doubly periodic torus eigenvalues: lambda_0 = 0 (constant mode), lambda_{1..4} = 4*pi^2
    V_tor = FunctionSpace(structured_rectangle_tri(10, 10), create_element("P2"))
    A_t = assemble_matrix(V_tor, PoissonForm())
    M_t = assemble_matrix(V_tor, MassForm())
    evals_t, _ = solve_eigenproblem(
        A_t, M_t, k=5, sigma=-1.0, bc=PeriodicBC(V_tor, [("left", "right"), ("bottom", "top")])
    )
    assert abs(evals_t[0]) < 1e-10
    assert np.max(np.abs(evals_t[1:5] - 4.0 * np.pi**2) / (4.0 * np.pi**2)) < 2e-3

    # 4. 3D periodic box convergence
    u_3p = lambda x, y, z: np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y) * np.cos(2.0 * np.pi * z)
    f_3p = lambda x, y, z: (12.0 * (np.pi**2) + 1.0) * u_3p(x, y, z)

    def run_3p(h):
        n = int(round(1.0 / h))
        box = structured_box_tet(n, n, n)
        V3 = FunctionSpace(box, create_element("P1_3D"))
        A3 = assemble_matrix(V3, PoissonForm()) + assemble_matrix(V3, MassForm())
        _, b3 = assemble_system(V3, PoissonForm(), SourceLinearForm(f_3p))
        pbc3 = PeriodicBC(V3, [("x0", "x1"), ("y0", "y1"), ("z0", "z1")])
        u3h = pbc3.recover(solve_linear(*pbc3.apply(A3, b3)))
        return compute_errors(V3, u3h, u_3p)

    study_3p = convergence_study([1.0 / 6, 1.0 / 10, 1.0 / 14], run_3p)
    assert study_3p["rates"]["L2"][-1] >= 1.80


def test_unified_bc_api_neumann_bending_moment_lagrange_and_clamped_nitsche():
    """Verify NeumannBC, BendingMomentBC, ClampedBC(method='nitsche'), and mixed CompositeBC with Lagrange multipliers."""
    from fem import BendingMomentBC, BoundaryCondition, LagrangeMultiplierDirichletBC, NeumannBC, PenaltyDirichletBC

    # 1. Unified CompositeBC: strong Dirichlet (left) + Lagrange Dirichlet (bottom) + NeumannBC (top) + RobinBC (right)
    u_q = lambda x, y: x**2 + y**2 - 0.5 * x * y
    grad_q = lambda x, y: (2.0 * x - 0.5 * y, 2.0 * y - 0.5 * x)
    mesh = structured_rectangle_tri(3, 3)
    for el_name in ("P2", "rHCT", "HCT", "Argyris"):
        V = FunctionSpace(mesh, create_element(el_name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))
        bcs = [
            DirichletBC(V, u_q, tag="left"),
            DirichletBC(V, u_q, tag="bottom", method="lagrange"),
            NeumannBC(V, lambda x, y: 2.0 * y - 0.5 * x, tag="top"),
            RobinBC(V, alpha=2.0, value=lambda x, y: 4.0 - 1.5 * y + 2.0 * y**2, tag="right"),
        ]
        assert all(isinstance(bc_i, BoundaryCondition) for bc_i in bcs)
        comp = CompositeBC(V, bcs)
        u_h = comp.recover(solve_linear(*comp.apply(A, b)))
        errs = compute_errors(V, u_h, u_q, grad_q)
        assert errs["L2"] < 1e-10
        assert errs["H1_semi"] < 1e-9

    # 2. Cantilever Kirchhoff plate (nu=0.3) using unified ClampedBC + BendingMomentBC + NeumannBC in one CompositeBC
    u_cant = lambda x, y: (x**3) / 6.0 + 0.5 * (x**2)
    grad_cant = lambda x, y: (0.5 * (x**2) + x, np.zeros_like(x))
    for el_name in ("HCT", "Argyris"):
        V = FunctionSpace(mesh, create_element(el_name))
        A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=0.3), SourceLinearForm(0.0))
        comp = CompositeBC(
            V,
            [
                ClampedBC(V, u_val=0.0, tag="left", constrain_hessian=(el_name == "Argyris")),
                BendingMomentBC(V, 2.0, tag="right"),
                NeumannBC(V, -1.0, tag="right"),
                BendingMomentBC(V, lambda x, y: 0.3 * (x + 1.0), tag="top"),
                BendingMomentBC(V, lambda x, y: 0.3 * (x + 1.0), tag="bottom"),
            ],
        )
        u_h = comp.recover(solve_linear(*comp.apply(A, b), preconditioner="jacobi"))
        assert compute_errors(V, u_h, u_cant, grad_cant)["L2"] < 1e-10

    # 3. ClampedBC(method='nitsche') on inhomogeneous quadratic plate u = x^2 + y^2 (Delta^2 u = 0)
    u_p = lambda x, y: x**2 + y**2
    grad_p = lambda x, y: (2.0 * x, 2.0 * y)
    for el_name in ("HCT", "Argyris"):
        V = FunctionSpace(mesh, create_element(el_name))
        A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(0.0))
        bc_cn = ClampedBC(V, u_val=u_p, grad_val=grad_p, method="nitsche", nu=0.0, penalty=20.0)
        u_h = bc_cn.recover(solve_linear(*bc_cn.apply(A, b), preconditioner="jacobi"))
        assert compute_errors(V, u_h, u_p, grad_p)["L2"] < 1e-10
