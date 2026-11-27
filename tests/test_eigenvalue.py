"""Dirichlet Laplacian & clamped plate eigenvalue tests across Lagrange, Hermite, and C1 elements."""

import numpy as np
import pytest

from fem import (
    BiharmonicForm,
    ClampedBC,
    FunctionSpace,
    MassForm,
    PoissonForm,
    PoissonHermiteBC,
    assemble_matrix,
    create_element,
    evaluate_solution,
    solve_eigenproblem,
)
from fem.mesh import gmsh_disk, structured_rectangle_quad, structured_rectangle_tri


def test_dirichlet_laplacian_square_eigenvalues():
    mesh = structured_rectangle_tri(14, 14)
    V = FunctionSpace(mesh, create_element("P2"))
    A = assemble_matrix(V, PoissonForm())
    M = assemble_matrix(V, MassForm())
    bc_dofs = V.boundary_dofs()

    evals, evecs = solve_eigenproblem(A, M, bc_dofs, k=6)
    exact = (np.pi**2) * np.array([2.0, 5.0, 5.0, 8.0, 10.0, 10.0])

    # Zero spurious boundary lambda = 1 modes (all physical eigenvalues >= 2*pi^2 ~ 19.739)
    assert np.all(evals > 19.0)
    rel_err = np.abs(evals - exact) / exact
    assert np.max(rel_err) < 5e-4
    # Boundary DOFs in eigenvectors must be identically zero
    assert np.max(np.abs(evecs[:, bc_dofs])) == 0.0


@pytest.mark.parametrize(
    "el_name,n,tol_rel",
    [
        ("Hermite", 6, 2e-3),
        ("HermiteFull", 6, 1e-3),
        ("rHCT", 6, 2e-3),
        ("HCT", 6, 1e-3),
        ("BicubicHermite", 6, 1e-4),
        ("Bell", 4, 1e-4),
        ("Argyris", 4, 1e-4),
    ],
)
def test_dirichlet_laplacian_c1_and_hermite_eigenvalues(el_name, n, tol_rel):
    """Verify solve_eigenproblem with rotated PoissonHermiteBC on Hermite and C1 elements."""
    mesh = structured_rectangle_quad(n, n) if el_name == "BicubicHermite" else structured_rectangle_tri(n, n)
    V = FunctionSpace(mesh, create_element(el_name))
    A = assemble_matrix(V, PoissonForm())
    M = assemble_matrix(V, MassForm())

    bc = PoissonHermiteBC(V, u_val=0.0)
    evals, evecs = solve_eigenproblem(A, M, k=4, bc=bc)
    exact = (np.pi**2) * np.array([2.0, 5.0, 5.0, 8.0])

    assert np.all(evals > 19.0)
    assert np.max(np.abs(evals - exact) / exact) < tol_rel

    # Verify recovered eigenvector vanishes identically along boundary edges (u|_dOmega = 0)
    bnd_edge_ids = np.where(mesh.is_boundary_edge)[0]
    for le in range(mesh.ref_cell.n_edges):
        mask = mesh.edge_local_idx[bnd_edge_ids, 0] == le
        if not np.any(mask):
            continue
        cells_le = mesh.edge_to_cells[bnd_edge_ids[mask], 0]
        ref_pts = mesh.ref_cell.edge_map(le, np.array([0.25, 0.5, 0.75]))
        sub_id = None
        if V.element.is_macro:
            sub_id = np.full(len(ref_pts), {0: 1, 1: 2, 2: 0}[le], dtype=np.int64)
        ev_all = evaluate_solution(V, evecs[0], ref_pts, subcell_ids=sub_id)
        bnd_vals = ev_all["values"][cells_le]
        assert np.max(np.abs(bnd_vals)) < 1e-10


@pytest.mark.parametrize(
    "el_name,n,tol_rel1,tol_rel23",
    [
        ("Argyris", 4, 2e-3, 5e-3),
        ("Bell", 4, 5e-3, 1e-2),
        ("BicubicHermite", 6, 3e-3, 8e-3),
        ("HCT", 6, 4e-2, 6e-2),
        ("rHCT", 8, 6e-2, 1.1e-1),
        ("Morley", 8, 2.5e-1, 3.5e-1),
    ],
)
def test_clamped_biharmonic_square_eigenvalues(el_name, n, tol_rel1, tol_rel23):
    """Verify fourth-order clamped square plate eigenvalues across all 6 plate elements."""
    mesh = structured_rectangle_quad(n, n) if el_name == "BicubicHermite" else structured_rectangle_tri(n, n)
    V = FunctionSpace(mesh, create_element(el_name))
    A = assemble_matrix(V, BiharmonicForm("hessian"))
    M = assemble_matrix(V, MassForm())

    bc = ClampedBC(V, u_val=0.0, constrain_hessian=(el_name in ("Argyris", "Bell")))
    evals, _ = solve_eigenproblem(A, M, k=4, sigma=0.0, bc=bc)

    # Zero spurious modes, classical lambda_1 ~ 1294.934, symmetric degenerate pair lambda_{2,3} ~ 5386.656
    assert np.all(evals > 800.0)
    assert abs(evals[0] - 1294.934) / 1294.934 < tol_rel1
    assert abs(evals[1] - 5386.656) / 5386.656 < tol_rel23
    assert abs(evals[2] - 5386.656) / 5386.656 < tol_rel23


def test_clamped_biharmonic_disk_eigenvalues():
    """Verify clamped unit-disk Biharmonic eigenvalues against exact Bessel roots J_m I_m' - I_m J_m' = 0."""
    exact_disk = np.array([104.3631, 452.0045, 452.0045, 1216.4076])
    disk = gmsh_disk(radius=1.0, mesh_size=0.22)
    for name, tol in (("Argyris", 1.5e-2), ("Bell", 2.5e-2), ("HCT", 2.5e-2), ("rHCT", 5e-2), ("Morley", 2e-1)):
        V = FunctionSpace(disk, create_element(name))
        A = assemble_matrix(V, BiharmonicForm("hessian"))
        M = assemble_matrix(V, MassForm())
        bc = ClampedBC(V, u_val=0.0, constrain_hessian=(name in ("Argyris", "Bell")), corner_angle_deg=35.0)
        evals, _ = solve_eigenproblem(A, M, k=4, sigma=0.0, bc=bc)
        rel_err = np.max(np.abs(evals - exact_disk) / exact_disk)
        assert rel_err < tol
