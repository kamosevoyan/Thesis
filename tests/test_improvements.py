"""Comprehensive tests for higher-order Dirichlet BCs, unified BC API, CR on SIPG, 2D-to-quads, and Plotly 3D viz."""

import inspect

import numpy as np
import pytest

from fem import (
    BendingMomentBC,
    BiharmonicForm,
    BoundaryCondition,
    ClampedBC,
    CompositeBC,
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    LagrangeMultiplierDirichletBC,
    MassForm,
    NeumannBC,
    NitscheDirichletBC,
    PenaltyDirichletBC,
    PeriodicBC,
    PoissonForm,
    RobinBC,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_solution,
    plot_solution_plotly,
    solve_eigenproblem,
    solve_linear,
)
from fem.mesh import (
    Mesh,
    from_triangle,
    gmsh_disk,
    gmsh_ellipse,
    gmsh_lshape,
    gmsh_rectangle,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
    triangles_to_quads,
)
from fem.postprocess.viz import _distinct_element_colors, _subdivide_ref_cell


def _make_polygonal_disk(n_theta: int = 12, n_rings: int = 2) -> Mesh:
    """Create a pure-NumPy polygonal unit disk mesh without requiring Gmsh."""
    pts = [[0.0, 0.0]]
    for r_idx in range(1, n_rings + 1):
        r = r_idx / n_rings
        for k in range(n_theta):
            th = 2.0 * np.pi * k / n_theta
            pts.append([r * np.cos(th), r * np.sin(th)])
    pts_arr = np.asarray(pts, dtype=np.float64)
    tris = []
    for k in range(n_theta):
        tris.append([0, 1 + k, 1 + (k + 1) % n_theta])
    for r_idx in range(1, n_rings):
        b0 = 1 + (r_idx - 1) * n_theta
        b1 = 1 + r_idx * n_theta
        for k in range(n_theta):
            kn = (k + 1) % n_theta
            tris.append([b0 + k, b1 + k, b1 + kn])
            tris.append([b0 + k, b1 + kn, b0 + kn])
    outer_base = 1 + (n_rings - 1) * n_theta
    bnd = np.array([[outer_base + k, outer_base + (k + 1) % n_theta] for k in range(n_theta)], dtype=np.int64)
    return Mesh(
        points=pts_arr, cells=np.asarray(tris, dtype=np.int64), cell_type="triangle", boundary_facets={"outer": bnd}
    )


# ---------------------------------------------------------------------------
# 1. Higher-order & C1 elements on lower-order problems + smart DirichletBC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "el_name,ns,min_rate",
    [
        ("Hermite", [2, 4, 8], 2.85),
        ("HermiteFull", [2, 4, 8], 3.70),
        ("BicubicHermite", [2, 4, 8], 3.70),
        ("rHCT", [2, 4, 8], 2.90),
        ("HCT", [2, 4, 8], 3.50),
        ("Bell", [2, 4, 8], 4.80),
        ("Argyris", [2, 4, 8], 5.50),
    ],
)
def test_plain_dirichlet_bc_optimal_convergence_without_recover(el_name, ns, min_rate):
    """Plain DirichletBC(V, 0.0) without bc.recover() achieves optimal Poisson rates and exact edge traces."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * u_ex(x, y)

    def run_h(h):
        n = int(round(1.0 / h))
        mesh = structured_rectangle_quad(n, n) if el_name == "BicubicHermite" else structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element(el_name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
        bc = DirichletBC(V, 0.0)
        assert bc._strong_impl is not None
        assert bc.build_constraint_transform()[0] is None
        u_h = solve_linear(*bc.apply(A, b), preconditioner="jacobi")
        return compute_errors(V, u_h, u_ex)

    study = convergence_study([1.0 / n for n in ns], run_h)
    assert study["rates"]["L2"][-1] >= min_rate


@pytest.mark.parametrize("el_name", ["Hermite", "BicubicHermite", "rHCT", "HCT", "Bell", "Argyris", "Heptic"])
def test_plain_dirichlet_bc_laplacian_eigenvalues(el_name):
    """Plain DirichletBC(V, 0.0) works directly in solve_eigenproblem across Hermite/C1 elements."""
    mesh = structured_rectangle_quad(4, 4) if el_name == "BicubicHermite" else structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element(el_name))
    A = assemble_matrix(V, PoissonForm())
    M = assemble_matrix(V, MassForm())
    evals, _ = solve_eigenproblem(A, M, k=4, bc=DirichletBC(V, 0.0))
    exact = (np.pi**2) * np.array([2.0, 5.0, 5.0, 8.0])
    assert np.all(evals > 19.0)
    assert np.max(np.abs(evals - exact) / exact) < 2e-2


def test_rotated_square_auto_uses_nitsche_and_strong_works_with_recover():
    """On a rotated (non-axis-aligned) square, method='auto' uses Nitsche while method='strong'+recover is exact."""
    m0 = structured_rectangle_tri(3, 3)
    theta = np.radians(25.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts_rot = m0.points @ R.T
    m_rot = Mesh(points=pts_rot, cells=m0.cells.copy(), cell_type="triangle", boundary_facets=m0.boundary_facets)

    u_q = lambda x, y: x**2 + y**2 - 0.5 * x * y
    for name in ("rHCT", "HCT", "Argyris"):
        V = FunctionSpace(m_rot, create_element(name))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))

        # Auto falls back to Nitsche (safe without bc.recover())
        bc_auto = DirichletBC(V, u_q)
        assert bc_auto._weak_impl is not None
        u_auto = solve_linear(*bc_auto.apply(A, b), preconditioner="jacobi")
        assert compute_errors(V, u_auto, u_q)["L2"] < 1e-10

        # Explicit strong requires Q rotation + recover(), and is also exact
        bc_strong = DirichletBC(V, u_q, method="strong")
        assert bc_strong.build_constraint_transform()[0] is not None
        u_strong = bc_strong.recover(solve_linear(*bc_strong.apply(A, b), preconditioner="jacobi"))
        assert compute_errors(V, u_strong, u_q)["L2"] < 1e-10


def test_polygonal_disk_refinement_hct_rhct_nitsche_and_lagrange():
    """Verify polygonal disk Poisson error decreases under refinement for HCT/rHCT with Nitsche and Lagrange BCs."""
    u_disk = lambda x, y: (1.0 - x**2 - y**2) / 4.0
    d_coarse = _make_polygonal_disk(n_theta=12, n_rings=2)
    d_fine = _make_polygonal_disk(n_theta=24, n_rings=4)

    for name in ("rHCT", "HCT"):
        for meth in ("auto", "nitsche_unsymmetric", "lagrange"):
            errs = []
            for d_mesh in (d_coarse, d_fine):
                V = FunctionSpace(d_mesh, create_element(name))
                A, b = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
                bc = DirichletBC(V, 0.0, method=meth)
                u_h = bc.recover(solve_linear(*bc.apply(A, b)))
                errs.append(compute_errors(V, u_h, u_disk)["L2"])
            assert errs[1] < errs[0] / 3.0


def test_unsymmetric_nitsche_penalty_free_and_validation_errors():
    """Verify NIPG works even at penalty=0, is nonsymmetric, and invalid BC parameters raise ValueError."""
    mesh = structured_rectangle_tri(3, 3)
    V = FunctionSpace(mesh, create_element("HCT"))
    u_q = lambda x, y: x**2 + y**2 - 0.5 * x * y
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(-4.0))

    bc_nipg = NitscheDirichletBC(V, value=u_q, penalty=0.0, symmetric=False)
    A_n, b_n = bc_nipg.apply(A, b)
    assert np.max(np.abs((A_n - A_n.T).toarray())) > 1e-3  # genuinely nonsymmetric
    u_n = solve_linear(A_n, b_n)
    assert compute_errors(V, u_n, u_q)["L2"] < 1e-10

    with pytest.raises(ValueError):
        DirichletBC(V, 0.0, method="unknown_method")
    with pytest.raises(ValueError):
        ClampedBC(V, 0.0, method="unknown_method")
    with pytest.raises(ValueError):
        LagrangeMultiplierDirichletBC(V, 0.0, multiplier_order=-1)


# ---------------------------------------------------------------------------
# 2. Unified BC API & CompositeBC composability
# ---------------------------------------------------------------------------


def test_unified_composite_bc_mixed_poisson_convergence():
    """Verify CompositeBC(DirichletBC + NeumannBC + RobinBC) achieves optimal convergence on P2 and HCT."""
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y) + 0.3 * x + 0.5
    grad_ex = lambda x, y: (
        np.pi * np.cos(np.pi * x) * np.sin(np.pi * y) + 0.3,
        np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
    )
    f_rhs = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    for el_name, ns, min_rate in (("P2", [4, 8, 16], 2.90), ("HCT", [2, 4, 8], 3.50)):

        def run_mix(h, name=el_name):
            n = int(round(1.0 / h))
            V = FunctionSpace(structured_rectangle_tri(n, n), create_element(name))
            A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
            bc = CompositeBC(
                V,
                [
                    DirichletBC(V, u_ex, grad_val=grad_ex, tag="left"),
                    DirichletBC(V, u_ex, grad_val=grad_ex, tag="bottom"),
                    NeumannBC(V, lambda x, y: -np.pi * np.sin(np.pi * x), tag="top"),
                    RobinBC(V, alpha=2.0, value=lambda x, y: 1.9 - np.pi * np.sin(np.pi * y), tag="right"),
                ],
            )
            u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
            return compute_errors(V, u_h, u_ex, grad_ex)

        study = convergence_study([1.0 / n for n in ns], run_mix)
        assert study["rates"]["L2"][-1] >= min_rate


def test_unified_periodic_plus_dirichlet_auto_eigenvalues():
    """CompositeBC(PeriodicBC + DirichletBC) works seamlessly on P2 and Argyris without special-casing."""
    exact_cyl = (np.pi**2) * np.array([1.0, 4.0, 5.0, 5.0])
    for el_name, n, tol in (("P2", 8, 5e-3), ("Argyris", 4, 1e-3)):
        V = FunctionSpace(structured_rectangle_tri(n, n), create_element(el_name))
        A = assemble_matrix(V, PoissonForm())
        M = assemble_matrix(V, MassForm())
        bc = CompositeBC(
            V, [PeriodicBC(V, ("left", "right")), DirichletBC(V, 0.0, tag="bottom"), DirichletBC(V, 0.0, tag="top")]
        )
        evals, _ = solve_eigenproblem(A, M, k=4, bc=bc)
        assert np.max(np.abs(evals - exact_cyl) / exact_cyl) < tol


def test_simply_supported_and_clamped_nitsche_methods():
    """Verify SimplySupportedBC methods and ClampedBC(method='nitsche') convergence on Biharmonic plate."""
    u_ss = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_ss = lambda x, y: 4.0 * (np.pi**4) * u_ss(x, y)
    mesh = structured_rectangle_tri(4, 4)

    V_hct = FunctionSpace(mesh, create_element("HCT"))
    A_ss, b_ss = assemble_system(V_hct, BiharmonicForm("kirchhoff", nu=0.3), SourceLinearForm(f_ss))
    for meth in ("auto", "strong", "lagrange"):
        bc = SimplySupportedBC(V_hct, u_val=0.0, method=meth)
        assert isinstance(bc, BoundaryCondition)
        u_h = bc.recover(solve_linear(*bc.apply(A_ss, b_ss), preconditioner="jacobi"))
        assert compute_errors(V_hct, u_h, u_ss)["L2"] < 1e-2

    # ClampedBC(method='nitsche') convergence on clamped square plate
    u_cl = lambda x, y: (np.sin(np.pi * x) ** 2) * (np.sin(np.pi * y) ** 2)
    f_cl = lambda x, y: (
        0.25
        * ((2.0 * np.pi) ** 4)
        * (
            -np.cos(2.0 * np.pi * x) * (1.0 - np.cos(2.0 * np.pi * y))
            - (1.0 - np.cos(2.0 * np.pi * x)) * np.cos(2.0 * np.pi * y)
            + 2.0 * np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        )
    )

    def run_cl(h):
        n = int(round(1.0 / h))
        V = FunctionSpace(structured_rectangle_tri(n, n), create_element("HCT"))
        A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(f_cl))
        bc = ClampedBC(V, u_val=0.0, method="nitsche", nu=0.0, penalty=20.0)
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        return compute_errors(V, u_h, u_cl)

    study = convergence_study([1 / 4, 1 / 8, 1 / 12], run_cl)
    assert study["rates"]["L2"][-1] >= 3.0


# ---------------------------------------------------------------------------
# 3. CrouzeixRaviartP1 & MorleyP2 on DGPoissonSIPGForm
# ---------------------------------------------------------------------------


def test_dg_sipg_cr_edge_length_robin_and_morley_convergence():
    """Verify CR with edge_length & RobinBC, Morley O(h^3) on SIPG, and rejection of conforming elements."""
    mesh = structured_rectangle_tri(4, 4)
    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.0

    # CR with RobinBC + length_measure='edge_length'
    V_cr = FunctionSpace(mesh, create_element("CR"))
    A, b = assemble_system(V_cr, DGPoissonSIPGForm(penalty=10.0, length_measure="edge_length"))
    bc_cr = CompositeBC(
        V_cr,
        [
            DirichletBC(V_cr, value=u_lin, tag="left"),
            DirichletBC(V_cr, value=u_lin, tag="bottom"),
            DirichletBC(V_cr, value=u_lin, tag="top"),
            RobinBC(V_cr, alpha=2.0, value=lambda x, y: 2.0 + 2.0 * u_lin(x, y), tag="right"),
        ],
    )
    u_cr = bc_cr.recover(solve_linear(*bc_cr.apply(A, b)))
    assert compute_errors(V_cr, u_cr, u_lin)["L2"] < 1e-12

    # Morley O(h^3) convergence on DGPoissonSIPGForm
    u_ex = lambda x, y: np.cos(0.5 * np.pi * x) * np.sin(np.pi * y)
    f_rhs = lambda x, y: (1.25 * np.pi**2) * u_ex(x, y)
    g_neu = lambda x, y: -0.5 * np.pi * np.sin(np.pi * y)

    def run_morley(h):
        n = int(round(1.0 / h))
        V = FunctionSpace(structured_rectangle_tri(n, n), create_element("Morley"))
        A_, b_ = assemble_system(V, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(f_rhs))
        bc_m = CompositeBC(
            V,
            [
                DirichletBC(V, value=u_ex, tag="bottom"),
                DirichletBC(V, value=u_ex, tag="top"),
                DirichletBC(V, value=u_ex, tag="left"),
                NeumannBC(V, value=g_neu, tag="right"),
            ],
        )
        A_b, b_b = bc_m.apply(A_, b_)
        return compute_errors(V, bc_m.recover(solve_linear(A_b, b_b)), u_ex)

    study = convergence_study([1 / 4, 1 / 8, 1 / 16], run_morley)
    assert study["rates"]["L2"][-1] >= 2.90

    # Conforming elements must still be rejected by DGPoissonSIPGForm
    for conf_name in ("P1", "P2", "Argyris"):
        V_c = FunctionSpace(mesh, create_element(conf_name))
        with pytest.raises(ValueError):
            assemble_system(V_c, DGPoissonSIPGForm())


# ---------------------------------------------------------------------------
# 4. 2D Mesh -> Quad transformation
# ---------------------------------------------------------------------------


def test_mesh_to_quads_topology_curved_p2_and_generator_options():
    """Verify conformity, area/tag conservation, curved P2 midpoint preservation, idempotency, and 3D error."""
    # Non-rectangular polygonal disk -> quads
    disk_tri = _make_polygonal_disk(n_theta=10, n_rings=2)
    disk_q = disk_tri.to_quads()
    assert disk_q.cell_type == "quad"
    assert disk_q.n_cells == 3 * disk_tri.n_cells
    assert np.all(disk_q.cell_measures > 0.0)
    assert abs(disk_q.cell_measures.sum() - disk_tri.cell_measures.sum()) < 1e-13
    assert int(disk_q.facet_tags["outer"].sum()) == 2 * int(disk_tri.facet_tags["outer"].sum())
    # Every interior edge shared by exactly 2 quads, every boundary edge by 1
    int_e = np.where(~disk_q.is_boundary_edge)[0]
    bnd_e = np.where(disk_q.is_boundary_edge)[0]
    assert np.all(disk_q.edge_to_cells[int_e, 1] >= 0)
    assert np.all(disk_q.edge_to_cells[bnd_e, 1] == -1)

    # Curved P2 triangle preserves curved edge midpoint and compacts unused nodes
    pts_p2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.62, 0.58], [0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    m_p2 = Mesh(
        points=pts_p2,
        cells=np.array([[0, 1, 2]], dtype=np.int64),
        cell_type="triangle",
        boundary_facets={"hyp": np.array([[1, 2]], dtype=np.int64)},
        geo_cells=np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64),
        geo_order=2,
    )
    m_p2_q = m_p2.to_quads()
    assert m_p2_q.cell_type == "quad" and m_p2_q.n_cells == 3
    assert np.any(np.all(np.isclose(m_p2_q.points, [0.62, 0.58]), axis=1))
    assert int(m_p2_q.facet_tags["hyp"].sum()) == 2

    # from_triangle(..., to_quads=True) and triangles_to_quads()
    cndt = {
        "vertices": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        "triangles": np.array([[0, 1, 2], [0, 2, 3]]),
        "edges": np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]),
        "edge_markers": np.array([[1], [1], [1], [1], [0]]),
    }
    m_ft = from_triangle(cndt, to_quads=True)
    assert m_ft.cell_type == "quad" and m_ft.n_cells == 6
    assert triangles_to_quads(structured_rectangle_quad(2, 2)).n_cells == 4

    # 3D mesh must raise ValueError
    with pytest.raises(ValueError):
        structured_box_tet(2, 2, 2).to_quads()

    # All 2D mesh generators must expose to_quads
    for fn in (structured_rectangle_tri, gmsh_disk, gmsh_rectangle, gmsh_lshape, gmsh_ellipse, from_triangle):
        assert "to_quads" in inspect.signature(fn).parameters


# ---------------------------------------------------------------------------
# 5. Enriched Plotly 3D separate-element visualization
# ---------------------------------------------------------------------------


def test_plotly_separate_elements_shrink_colors_legend_and_errors():
    """Verify separate_elements geometry shrink, custom colors, large-mesh palette, legend threshold, and validation."""
    # Large quad mesh (96 cells > 30 -> showlegend=False, all 96 colors distinct)
    m_big = structured_rectangle_tri(4, 4, to_quads=True)
    assert m_big.n_cells == 96
    V_big = FunctionSpace(m_big, create_element("Q1"))
    u_big = np.sin(np.pi * V_big.dof_coords[:, 0]) * np.sin(np.pi * V_big.dof_coords[:, 1])

    fig_big = plot_solution_plotly(V_big, u_big, subdivisions=2, separate_elements=True)
    assert len(fig_big.data) == 96
    assert len({tr.color for tr in fig_big.data}) == 96
    assert all(tr.showlegend is False for tr in fig_big.data)

    # Small mesh with shrink, custom colors, and element edges
    m_sm = structured_rectangle_tri(2, 2)
    V_sm = FunctionSpace(m_sm, create_element("P2"))
    u_sm = np.sin(np.pi * V_sm.dof_coords[:, 0]) * np.sin(np.pi * V_sm.dof_coords[:, 1])

    fig_no_shrink = plot_solution_plotly(V_sm, u_sm, subdivisions=3, separate_elements=True)
    fig_shrunk = plot_solution_plotly(
        V_sm,
        u_sm,
        subdivisions=3,
        separate_elements=True,
        element_colors=["#ff0000", "#00ff00"],
        element_shrink=0.2,
        show_element_edges=True,
    )
    assert len(fig_shrunk.data) == m_sm.n_cells + 1
    assert all(tr.showlegend is True for tr in fig_shrunk.data[:-1])
    assert [tr.color for tr in fig_shrunk.data[:4]] == ["#ff0000", "#00ff00", "#ff0000", "#00ff00"]
    # Verify exact shrink factor 0.8 around centroid while z is preserved
    for cid in range(m_sm.n_cells):
        tr0 = fig_no_shrink.data[cid]
        tr1 = fig_shrunk.data[cid]
        cx0 = float(np.mean(tr0.x))
        assert np.allclose(tr1.x - cx0, 0.8 * (tr0.x - cx0))
        assert np.allclose(tr1.z, tr0.z)

    # Validation checks
    with pytest.raises(ValueError):
        plot_solution_plotly(V_sm, u_sm, separate_elements=True, element_shrink=-0.1)
    with pytest.raises(ValueError):
        plot_solution_plotly(V_sm, u_sm, separate_elements=True, element_shrink=1.0)
    with pytest.raises(ValueError):
        plot_solution_plotly(V_sm, u_sm, separate_elements=True, element_colors=[])
    assert len(set(_distinct_element_colors(120))) == 120
