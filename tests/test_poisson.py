"""2D and 3D Poisson convergence, inhomogeneous Dirichlet, mixed Neumann, and Hermite BC tests."""

import numpy as np
import pytest

from fem import (
    DirichletBC,
    FunctionSpace,
    NeumannLinearForm,
    NitscheDirichletBC,
    PoissonForm,
    PoissonHermiteBC,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_solution,
    solve_linear,
)
from fem.mesh import (
    gmsh_disk,
    gmsh_disk_quad,
    gmsh_sphere,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)


def _solve_square_poisson(el_name: str, n: int, u_ex, f_rhs, grad_ex=None, hess_ex=None):
    mesh = structured_rectangle_quad(n, n) if el_name in ("Q1", "BicubicHermite") else structured_rectangle_tri(n, n)
    V = FunctionSpace(mesh, create_element(el_name))
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
    if "ux" in V.element.dof_layout.vertex_dofs:
        bc = PoissonHermiteBC(V, u_val=u_ex, grad_val=grad_ex, hess_val=hess_ex)
    else:
        bc = DirichletBC(V, value=u_ex)
    A_bc, b_bc = bc.apply(A, b)
    precond = "jacobi" if el_name in ("Bell", "Argyris") else None
    u_h = bc.recover(solve_linear(A_bc, b_bc, preconditioner=precond))
    return compute_errors(V, u_h, u_ex, grad_ex)


@pytest.mark.parametrize(
    "el_name,ns,min_l2_rate",
    [
        ("P1", [4, 8, 16], 1.90),
        ("Q1", [4, 8, 16], 1.90),
        ("CR", [4, 8, 16], 1.90),
        ("P2", [4, 8, 16], 2.90),
        ("Hermite", [4, 8, 16], 2.85),
        ("HermiteFull", [4, 8, 16], 3.80),
        ("P3", [4, 8, 16], 3.80),
    ],
)
def test_poisson_2d_convergence_rates(el_name, ns, min_l2_rate):
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    grad_ex = lambda x, y: (
        np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
        np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
    )
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    study = convergence_study(
        [1.0 / n for n in ns], lambda h: _solve_square_poisson(el_name, int(round(1.0 / h)), u_ex, f_rhs, grad_ex)
    )
    assert study["rates"]["L2"][-1] >= min_l2_rate


@pytest.mark.parametrize(
    "el_name", ["P2", "P3", "Hermite", "HermiteFull", "rHCT", "HCT", "BicubicHermite", "Bell", "Argyris"]
)
def test_poisson_inhomogeneous_dirichlet_quadratic_patch(el_name):
    """Exact quadratic u = x^2 + y^2 - 0.5*x*y reproduced to machine precision (fixes M8, P2)."""
    u_ex = lambda x, y: x**2 + y**2 - 0.5 * x * y
    grad_ex = lambda x, y: (2.0 * x - 0.5 * y, 2.0 * y - 0.5 * x)
    f_rhs = -4.0

    # Leave hess_val=None to verify automatic FD Hessian extraction inside PoissonHermiteBC
    errs = _solve_square_poisson(el_name, 3, u_ex, f_rhs, grad_ex)
    assert errs["L2"] < 1e-11
    assert errs["H1_semi"] < 1e-10


@pytest.mark.parametrize(
    "el_name,ns,min_l2_rate",
    [
        ("rHCT", [2, 4, 8], 2.90),
        ("HCT", [2, 4, 8], 3.50),
        ("BicubicHermite", [2, 4, 8], 3.70),
        ("Bell", [2, 4, 8], 4.80),
        ("Argyris", [2, 4, 8], 5.50),
    ],
)
def test_poisson_2d_c1_elements_convergence(el_name, ns, min_l2_rate):
    """Verify optimal 2nd-order Poisson convergence across all C1 elements using PoissonHermiteBC."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    grad_ex = lambda x, y: (
        np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
        np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
    )
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    study = convergence_study(
        [1.0 / n for n in ns], lambda h: _solve_square_poisson(el_name, int(round(1.0 / h)), u_ex, f_rhs, grad_ex)
    )
    assert study["rates"]["L2"][-1] >= min_l2_rate


def test_poisson_disk_c1_elements():
    """Verify C1 elements achieve exact square edge traces and bulge-free Nitsche disk convergence."""
    # 1. Straight square edges: u|_dOmega vanishes to machine precision along entire boundary edges
    f_sq = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    m_sq = structured_rectangle_tri(4, 4)
    s_edge = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    sub_map = (1, 2, 0)
    for name in ("rHCT", "HCT", "Bell", "Argyris"):
        V = FunctionSpace(m_sq, create_element(name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_sq))
        bc = PoissonHermiteBC(V, u_val=0.0)
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc, preconditioner="jacobi"))
        bnd_e = np.where(m_sq.is_boundary_edge)[0]
        for le in range(3):
            mask = m_sq.edge_local_idx[bnd_e, 0] == le
            if not np.any(mask):
                continue
            cells_le = m_sq.edge_to_cells[bnd_e[mask], 0]
            rp = m_sq.ref_cell.edge_map(le, s_edge)
            sub_id = np.full(len(s_edge), sub_map[le], dtype=np.int64) if V.element.is_macro else None
            vals = evaluate_solution(V, u_h, rp, subcell_ids=sub_id)["values"][cells_le]
            assert np.max(np.abs(vals)) < 1e-13

    # 2. Curved disk polygon: NitscheDirichletBC keeps boundary rim small and converges cleanly
    u_disk = lambda x, y: (1.0 - x**2 - y**2) / 4.0
    grad_disk = lambda x, y: (-0.5 * x, -0.5 * y)
    for name in ("rHCT", "HCT", "Bell", "Argyris"):
        errs = []
        max_rim = []
        for ms in (0.35, 0.175):
            disk = gmsh_disk(radius=1.0, mesh_size=ms, order=1)
            V = FunctionSpace(disk, create_element(name))
            A, b = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
            bc = NitscheDirichletBC(V, value=0.0, penalty=20.0)
            A_bc, b_bc = bc.apply(A, b)
            u_h = solve_linear(A_bc, b_bc, preconditioner="jacobi")
            errs.append(compute_errors(V, u_h, u_disk, grad_disk)["L2"])

            bnd_e = np.where(disk.is_boundary_edge)[0]
            rim_err = 0.0
            for le in range(3):
                mask = disk.edge_local_idx[bnd_e, 0] == le
                if not np.any(mask):
                    continue
                cells_le = disk.edge_to_cells[bnd_e[mask], 0]
                rp = disk.ref_cell.edge_map(le, s_edge)
                sub_id = np.full(len(s_edge), sub_map[le], dtype=np.int64) if V.element.is_macro else None
                vals = evaluate_solution(V, u_h, rp, subcell_ids=sub_id)["values"][cells_le]
                rim_err = max(rim_err, float(np.max(np.abs(vals))))
            max_rim.append(rim_err)
        assert errs[1] < 6e-3
        assert errs[1] < errs[0] / 3.0
        assert max_rim[1] < 1.2e-3


def test_poisson_nitsche_inhomogeneous_quadratic_patch():
    """Verify NitscheDirichletBC reproduces quadratic u = x^2 + y^2 - 0.5xy cleanly on square."""
    u_ex = lambda x, y: x**2 + y**2 - 0.5 * x * y
    grad_ex = lambda x, y: (2.0 * x - 0.5 * y, 2.0 * y - 0.5 * x)
    mesh = structured_rectangle_tri(3, 3)
    for name in ("P2", "HCT", "Argyris"):
        V = FunctionSpace(mesh, create_element(name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))
        A_n, b_n = NitscheDirichletBC(V, value=u_ex, penalty=20.0).apply(A, b)
        u_h = solve_linear(A_n, b_n, preconditioner="jacobi")
        errs = compute_errors(V, u_h, u_ex, grad_ex)
        assert errs["L2"] < 1e-11
        assert errs["H1_semi"] < 1e-10


def test_poisson_mixed_dirichlet_and_neumann_bc():
    """Solve -Delta u = f with Dirichlet on left/bottom/top and nonzero Neumann on right."""
    # Exact u = x^2 + sin(pi y) -> -Delta u = -2 + pi^2 sin(pi y)
    # On right (x=1): du/dn = du/dx = 2.0
    u_ex = lambda x, y: x**2 + np.sin(np.pi * y)
    f_rhs = lambda x, y: -2.0 + (np.pi**2) * np.sin(np.pi * y)

    def run_n(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element("P2"))
        A, b = assemble_system(V, PoissonForm(), [SourceLinearForm(f_rhs), NeumannLinearForm(2.0, tag="right")])
        for tag in ("left", "bottom", "top"):
            A, b = DirichletBC(V, value=u_ex, tag=tag).apply(A, b)
        u_h = solve_linear(A, b)
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_n)
    assert study["rates"]["L2"][-1] >= 2.90


def test_poisson_3d_structured_and_gmsh_sphere():
    """Verify 3D P1_3D convergence on cube and ball (fixes M1 and R4)."""
    u_ex = lambda x, y, z: np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
    f_rhs = lambda x, y, z: 3.0 * (np.pi**2) * u_ex(x, y, z)

    def run_3d(h):
        n = int(round(1.0 / h))
        mesh = structured_box_tet(n, n, n)
        V = FunctionSpace(mesh, create_element("P1_3D"))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
        A, b = DirichletBC(V, 0.0).apply(A, b)
        u_h = solve_linear(A, b)
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 12], run_3d)
    assert study["rates"]["L2"][-1] >= 1.90

    # Also test Gmsh sphere refinement (verifies boundary physical group extraction fix R4 and O(h^2) convergence)
    u_ball = lambda x, y, z: (1.0 - x**2 - y**2 - z**2) / 6.0
    errs_list = []
    for ms in (0.35, 0.22):
        sphere = gmsh_sphere(radius=1.0, mesh_size=ms)
        Vs = FunctionSpace(sphere, create_element("P1_3D"))
        A_s, b_s = assemble_system(Vs, PoissonForm(), SourceLinearForm(1.0))
        A_s, b_s = DirichletBC(Vs, 0.0, tag="outer").apply(A_s, b_s)
        u_s = solve_linear(A_s, b_s)
        errs_list.append(compute_errors(Vs, u_s, u_ball)["L2"])
    assert errs_list[1] < 0.008
    assert errs_list[1] < errs_list[0] / 2.2


def test_gmsh_disk_quad_unstructured_and_structured():
    """Verify gmsh_disk_quad generates valid quadrilateral meshes on a circle and solves Poisson with Q1."""
    # 1. Unstructured Blossom quad disk
    m_unstr = gmsh_disk_quad(radius=1.0, mesh_size=0.25, structured=False)
    assert m_unstr.cell_type == "quad"
    assert m_unstr.n_cells > 0
    assert m_unstr.cells.shape[1] == 4
    assert "outer" in m_unstr.boundary_facets

    # 2. Structured 5-patch O-grid quad disk
    m_str = gmsh_disk_quad(radius=1.0, mesh_size=0.25, structured=True)
    assert m_str.cell_type == "quad"
    assert m_str.n_cells > 0
    assert m_str.cells.shape[1] == 4
    assert "outer" in m_str.boundary_facets

    # 3. gmsh_disk with recombine=True
    m_rec = gmsh_disk(radius=1.0, mesh_size=0.25, recombine=True)
    assert m_rec.cell_type == "quad"

    # 4. Center offset and custom boundary split
    bnd_split = {"top": [0, 1], "bottom": [2, 3]}
    m_off = gmsh_disk_quad(radius=2.0, center=(1.0, -1.0), mesh_size=0.4, boundary_split=bnd_split)
    assert m_off.cell_type == "quad"
    assert "top" in m_off.boundary_facets and "bottom" in m_off.boundary_facets

    # 5. Solve Poisson -Delta u = 4 with Q1 (exact u = 1 - r^2)
    for mesh in (m_unstr, m_str):
        V = FunctionSpace(mesh, create_element("Q1"))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(4.0))
        A, b = DirichletBC(V, 0.0, tag="outer").apply(A, b)
        u_h = solve_linear(A, b)
        u_exact = lambda x, y: 1.0 - (x**2 + y**2)
        err = compute_errors(V, u_h, u_exact)["L2"]
        assert err < 0.08


@pytest.mark.parametrize(
    "el_name",
    [
        "Hermite",
        "HermiteFull",
        "BicubicHermite",
        "rHCT",
        "HCT",
        "Bell",
        "Argyris",
        "Heptic",
        "CurvedArgyrisP3",
        "CurvedArgyrisP5",
        "CurvedBellP3",
        "CurvedBellP5",
    ],
)
def test_poisson_dirichlet_bc_auto_handles_higher_order_and_c1_elements(el_name):
    """Plain DirichletBC(V, value) must work directly on all Hermite/C1 elements without bc.recover()."""
    u_q = lambda x, y: x**2 + y**2 - 0.5 * x * y
    el = create_element(el_name)
    mesh = structured_rectangle_quad(3, 3) if el.reference_cell.name == "quad" else structured_rectangle_tri(3, 3)
    V = FunctionSpace(mesh, el)
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))
    A_bc, b_bc = DirichletBC(V, u_q).apply(A, b)
    u_h = solve_linear(A_bc, b_bc)
    assert compute_errors(V, u_h, u_q)["L2"] < 1e-10


def test_2d_mesh_to_quads_and_q1_poisson_convergence():
    """Verify Mesh.to_quads() and to_quads=True produce conforming quad meshes with O(h^2) Q1 convergence."""
    m_tri = structured_rectangle_tri(4, 3)
    m_q = m_tri.to_quads()
    assert m_q.cell_type == "quad"
    assert m_q.n_cells == 3 * m_tri.n_cells
    assert abs(m_q.cell_measures.sum() - m_tri.cell_measures.sum()) < 1e-13
    for tag in ("bottom", "top", "left", "right"):
        assert int(m_q.facet_tags[tag].sum()) == 2 * int(m_tri.facet_tags[tag].sum())

    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    def run_q(h):
        n = int(round(1.0 / h))
        mq = structured_rectangle_tri(n, n, to_quads=True)
        V = FunctionSpace(mq, create_element("Q1"))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
        A_bc, b_bc = DirichletBC(V, 0.0).apply(A, b)
        return compute_errors(V, solve_linear(A_bc, b_bc), u_ex)

    study = convergence_study([1 / 2, 1 / 4, 1 / 8], run_q)
    assert study["rates"]["L2"][-1] >= 1.90


def test_poisson_coarse_polygonal_disk_hct_rhct_no_overlocking():
    """Verify DirichletBC avoids polygonal corner over-locking on HCT/rHCT and preserves coercivity on stretched quads."""
    from fem.mesh import Mesh

    m_sq = structured_rectangle_tri(3, 3, x_bounds=(-1.0, 1.0), y_bounds=(-1.0, 1.0))
    u, v = m_sq.points[:, 0], m_sq.points[:, 1]
    pts_disk = np.stack(
        [u * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * v**2)), v * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * u**2))], axis=1
    )
    disk = Mesh(
        points=pts_disk,
        cells=m_sq.cells.copy(),
        cell_type="triangle",
        boundary_facets={"outer": np.concatenate(list(m_sq.boundary_facets.values()), axis=0)},
    )
    u_disk = lambda x, y: (1.0 - x**2 - y**2) / 4.0
    for name in ("rHCT", "HCT", "Hermite", "Bell", "Argyris"):
        V = FunctionSpace(disk, create_element(name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
        u_h = solve_linear(*DirichletBC(V, 0.0).apply(A, b))
        assert compute_errors(V, u_h, u_disk)["L2"] < 3.5e-2

    # Stretched 10x1 quad mesh coercivity for BicubicHermite
    m_skew = structured_rectangle_quad(10, 1)
    Vq = FunctionSpace(m_skew, create_element("BicubicHermite"))
    Aq, _ = assemble_system(Vq, PoissonForm(), SourceLinearForm(1.0))
    Aq_bc = DirichletBC(Vq, 0.0).apply_matrix(Aq)
    assert np.linalg.eigvalsh(Aq_bc.toarray())[0] > 0.0


def test_dirichlet_bc_auto_selection_and_all_alternatives():
    """Verify DirichletBC(method='auto') uses strong (Q=None) on parallel straight edges and all alternatives work."""
    from fem import LagrangeMultiplierDirichletBC, PenaltyDirichletBC
    from fem.mesh import Mesh

    m_sq = structured_rectangle_tri(3, 3)
    u_q = lambda x, y: x**2 + y**2 - 0.5 * x * y

    for name in ("rHCT", "HCT", "Argyris"):
        V = FunctionSpace(m_sq, create_element(name))
        bc_auto = DirichletBC(V, u_q)
        assert bc_auto._strong_impl is not None
        assert bc_auto.build_constraint_transform()[0] is None

        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))
        for meth, tol in (
            ("auto", 1e-10),
            ("strong", 1e-10),
            ("nitsche", 1e-10),
            ("nitsche_unsymmetric", 1e-10),
            ("penalty", 1e-4),
            ("lagrange", 1e-10),
        ):
            bc_m = DirichletBC(V, u_q, method=meth)
            u_m = bc_m.recover(solve_linear(*bc_m.apply(A, b)))
            assert compute_errors(V, u_m, u_q)["L2"] < tol

    # Standalone PenaltyDirichletBC and LagrangeMultiplierDirichletBC on coarse polygonal disk
    m_d0 = structured_rectangle_tri(3, 3, x_bounds=(-1.0, 1.0), y_bounds=(-1.0, 1.0))
    u, v = m_d0.points[:, 0], m_d0.points[:, 1]
    pts_disk = np.stack(
        [u * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * v**2)), v * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * u**2))], axis=1
    )
    disk = Mesh(
        points=pts_disk,
        cells=m_d0.cells.copy(),
        cell_type="triangle",
        boundary_facets={"outer": np.concatenate(list(m_d0.boundary_facets.values()), axis=0)},
    )
    u_disk = lambda x, y: (1.0 - x**2 - y**2) / 4.0
    Vd = FunctionSpace(disk, create_element("HCT"))
    assert DirichletBC(Vd, 0.0)._weak_impl is not None
    Ad, bd = assemble_system(Vd, PoissonForm(), SourceLinearForm(1.0))
    bc_lag = LagrangeMultiplierDirichletBC(Vd, 0.0)
    u_lag = bc_lag.recover(solve_linear(*bc_lag.apply(Ad, bd)))
    assert compute_errors(Vd, u_lag, u_disk)["L2"] < 2.2e-2
    u_pen = solve_linear(*PenaltyDirichletBC(Vd, 0.0, penalty=50.0).apply(Ad, bd))
    assert compute_errors(Vd, u_pen, u_disk)["L2"] < 4.5e-2
