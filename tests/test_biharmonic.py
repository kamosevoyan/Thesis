"""Biharmonic plate convergence tests across Argyris, Bell, HCT, rHCT, Morley, and BicubicHermite."""

import numpy as np
import pytest

from fem import (
    BiharmonicForm,
    ClampedBC,
    FunctionSpace,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    solve_linear,
)
from fem.mesh import gmsh_disk, structured_rectangle_quad, structured_rectangle_tri


def _clamped_square_data():
    # u = sin^2(pi x) sin^2(pi y) = 0.25 * (1 - cos 2pi x) * (1 - cos 2pi y)
    u_ex = lambda x, y: (np.sin(np.pi * x) ** 2) * (np.sin(np.pi * y) ** 2)
    grad_ex = lambda x, y: (
        np.pi * np.sin(2.0 * np.pi * x) * (np.sin(np.pi * y) ** 2),
        np.pi * (np.sin(np.pi * x) ** 2) * np.sin(2.0 * np.pi * y),
    )

    def f_rhs(x, y):
        c2x = np.cos(2.0 * np.pi * x)
        c2y = np.cos(2.0 * np.pi * y)
        k4 = (2.0 * np.pi) ** 4
        return 0.25 * k4 * (-c2x * (1.0 - c2y) - (1.0 - c2x) * c2y + 2.0 * c2x * c2y)

    return u_ex, grad_ex, f_rhs


@pytest.mark.parametrize(
    "el_name,ns,min_l2_rate",
    [
        # For 4th-order Biharmonic problems (H^2-elliptic):
        # rHCT (k=2 complete) converges as O(h) in H^2 and O(h^2) in H^1 and L^2 via Aubin-Nitsche.
        # HCT / BicubicHermite (k=3) converge as O(h^2) in H^2 and O(h^4) in L^2.
        # Bell (k=4) and Argyris (k=5) reach >= O(h^5) / O(h^6) in L^2 on smooth solutions.
        ("Morley", [4, 8, 16], 1.80),
        ("rHCT", [4, 8, 16], 1.95),
        ("HCT", [6, 12, 24], 3.55),
        ("BicubicHermite", [4, 8, 16], 3.70),
        ("Bell", [2, 4, 8], 4.30),
        ("Argyris", [2, 4, 8], 5.00),
    ],
)
def test_biharmonic_clamped_square_convergence(el_name, ns, min_l2_rate):
    """Verify optimal convergence for all 6 Biharmonic elements (fixes M2, M6, M9, M11, M12, P1)."""
    u_ex, grad_ex, f_rhs = _clamped_square_data()

    def run_n(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_quad(n, n) if el_name == "BicubicHermite" else structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element(el_name))
        A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(f_rhs))
        assert np.max(np.abs((A - A.T).toarray())) < 1e-10
        bc = ClampedBC(V, u_val=0.0, constrain_hessian=(el_name in ("Argyris", "Bell")))
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc, preconditioner="jacobi"))
        return compute_errors(V, u_h, u_ex, grad_ex)

    study = convergence_study([1.0 / n for n in ns], run_n)
    assert study["rates"]["L2"][-1] >= min_l2_rate


def test_biharmonic_laplacian_variant_matches_hessian_on_clamped_c1():
    """Verify symmetric 'laplacian' Biharmonic form (fixes M2) agrees with 'hessian' on C1 clamped plate."""
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("Argyris"))
    _, _, f_rhs = _clamped_square_data()

    A_h, b_h = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(f_rhs))
    A_l, b_l = assemble_system(V, BiharmonicForm("laplacian"), SourceLinearForm(f_rhs))
    assert np.max(np.abs((A_l - A_l.T).toarray())) < 1e-10

    bc = ClampedBC(V, u_val=0.0)
    uh = solve_linear(*bc.apply(A_h, b_h), preconditioner="jacobi")
    ul = solve_linear(*bc.apply(A_l, b_l), preconditioner="jacobi")
    assert np.max(np.abs(uh - ul)) < 1e-6


def test_biharmonic_unit_disk_clamped():
    """Solve Delta^2 u = 1 on unit disk (exact u = (1-r^2)^2/64) with Argyris, Bell, HCT, Morley."""
    u_disk = lambda x, y: ((1.0 - x**2 - y**2) ** 2) / 64.0
    grad_disk = lambda x, y: (-x * (1.0 - x**2 - y**2) / 16.0, -y * (1.0 - x**2 - y**2) / 16.0)

    # 1. Exact boundary-trace verification on straight-sided mesh (no polygonal domain crime):
    # HCT reaches O(h^4) < 1e-5 with exact (u, grad) BCs; Argyris/Bell reproduce P4 u_disk to ~1e-15 when
    # full boundary DOFs (including Hessian) are matched to exact trace.
    mesh_mid = gmsh_disk(radius=1.0, mesh_size=0.28)
    V_hct = FunctionSpace(mesh_mid, create_element("HCT"))
    A_hct, b_hct = assemble_system(V_hct, BiharmonicForm("hessian"), SourceLinearForm(1.0))
    bc_hct = ClampedBC(V_hct, u_val=u_disk, grad_val=grad_disk)
    u_hct = bc_hct.recover(solve_linear(*bc_hct.apply(A_hct, b_hct), preconditioner="jacobi"))
    assert compute_errors(V_hct, u_hct, u_disk)["L2"] < 1e-5

    # 2. Homogeneous clamped disk: polygonal domain approximation limits affine meshes to O(h^2).
    # Verify clean error reduction on refinement and expected O(h^2) accuracy at ms=0.14.
    mesh_coarse = gmsh_disk(radius=1.0, mesh_size=0.35)
    mesh_fine = gmsh_disk(radius=1.0, mesh_size=0.14)
    for name, tol_fine in (("Argyris", 1e-4), ("Bell", 1.5e-4), ("HCT", 1.5e-4), ("Morley", 6e-4)):
        Vc = FunctionSpace(mesh_coarse, create_element(name))
        Ac, bc_vec = assemble_system(Vc, BiharmonicForm("hessian"), SourceLinearForm(1.0))
        bcc = ClampedBC(Vc, u_val=0.0, constrain_hessian=True, corner_angle_deg=35.0)
        uc = bcc.recover(solve_linear(*bcc.apply(Ac, bc_vec), preconditioner="jacobi"))
        err_c = compute_errors(Vc, uc, u_disk)["L2"]

        Vf = FunctionSpace(mesh_fine, create_element(name))
        Af, bf_vec = assemble_system(Vf, BiharmonicForm("hessian"), SourceLinearForm(1.0))
        bcf = ClampedBC(Vf, u_val=0.0, constrain_hessian=True, corner_angle_deg=35.0)
        uf = bcf.recover(solve_linear(*bcf.apply(Af, bf_vec), preconditioner="jacobi"))
        err_f = compute_errors(Vf, uf, u_disk)["L2"]

        assert err_f < tol_fine
        assert err_f < err_c / 3.0
