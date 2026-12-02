"""Tests for solution, convergence, and finite element basis visualizations."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fem import (
    DirichletBC,
    FunctionSpace,
    PoissonForm,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    list_elements,
    plot_basis_matplotlib,
    plot_basis_plotly,
    plot_convergence_matplotlib,
    plot_solution_matplotlib,
    plot_solution_plotly,
    solve_linear,
)
from fem.mesh import Mesh, gmsh_disk, gmsh_lshape, structured_rectangle_quad, structured_rectangle_tri
from fem.postprocess.viz import _build_basis_plot_data, _subdivide_ref_cell, _triangulate_solution


def test_subdivide_ref_cell_counts():
    pts_t, tris_t, sub_t = _subdivide_ref_cell("triangle", subdivisions=4, macro=False)
    assert pts_t.shape == (15, 2)
    assert tris_t.shape == (16, 3)
    assert sub_t is None

    # macro=True with subdivisions=12 -> s_sub=6 -> 3 subtriangles * 28 pts, 3 * 36 tris
    pts_m, tris_m, sub_m = _subdivide_ref_cell("triangle", subdivisions=12, macro=True)
    assert pts_m.shape == (84, 2)
    assert tris_m.shape == (108, 3)
    assert sub_m is not None and np.array_equal(np.unique(sub_m), [0, 1, 2])

    pts_q, tris_q, sub_q = _subdivide_ref_cell("quad", subdivisions=3, macro=False)
    assert pts_q.shape == (16, 2)
    assert tris_q.shape == (18, 3)
    assert sub_q is None


def test_concave_lshape_no_bridging_triangles():
    """Verify per-cell sub-triangulation never bridges across the concave re-entrant corner."""
    mesh = gmsh_lshape(mesh_size=0.25)
    V = FunctionSpace(mesh, create_element("P2"))
    u_h = np.sin(np.pi * V.dof_coords[:, 0]) * np.sin(np.pi * V.dof_coords[:, 1])

    px, py, _, tris = _triangulate_solution(V, u_h, subdivisions=3)
    cx = px[tris].mean(axis=1)
    cy = py[tris].mean(axis=1)
    inside_cutout = (cx > 1.01) & (cy > 1.01)
    assert not np.any(inside_cutout)


@pytest.mark.parametrize("el_name", ["P1", "DG_P1", "Q1", "BicubicHermite", "HCT", "Argyris"])
def test_plot_solution_matplotlib_and_plotly_elements(el_name):
    if el_name in ("Q1", "BicubicHermite"):
        mesh = structured_rectangle_quad(2, 2)
    else:
        mesh = structured_rectangle_tri(2, 2)
    V = FunctionSpace(mesh, create_element(el_name))
    u_h = np.zeros(V.n_dofs, dtype=np.float64)
    u_mask = np.array([dt in ("u", "u0", "u1", "u2") for dt in V.dof_types])
    u_h[u_mask] = np.sin(np.pi * V.dof_coords[u_mask, 0])

    for kind in ("3d", "2d"):
        fig = plot_solution_matplotlib(V, u_h, subdivisions=4, kind=kind, show_mesh=(kind == "2d"))
        assert fig is not None
        plt.close(fig)

    pfig = plot_solution_plotly(V, u_h, subdivisions=4)
    assert len(pfig.data) == 1
    assert len(pfig.data[0].i) > 0


def test_plot_solution_curved_p3_disk():
    disk = gmsh_disk(radius=1.0, mesh_size=0.35, order=3)
    V = FunctionSpace(disk, create_element("P3"))
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
    A, b = DirichletBC(V, 0.0).apply(A, b)
    u_h = solve_linear(A, b)

    fig = plot_solution_matplotlib(V, u_h, subdivisions=4, kind="3d")
    pfig = plot_solution_plotly(V, u_h, subdivisions=4)
    assert len(pfig.data[0].i) == disk.n_cells * 16
    plt.close(fig)


@pytest.mark.parametrize("name", [n for n in list_elements() if n != "P1_3D"])
def test_basis_plot_data_all_2d_elements(name):
    el = create_element(name)
    data = _build_basis_plot_data(el, basis_indices=None, subdivisions=6, mesh=None, cell_index=0, component="value")
    assert data["fields"].shape[1] == el.n_dofs
    assert len(data["labels"]) == el.n_dofs
    if el.is_macro:
        expected_rays = {"tri_bary": 3, "tri_ps12": 6, "quad_diag": 4, "quad_grid_2": 2, "quad_grid_3": 4}.get(
            el.macro_mode, 3
        )
        assert len(data["macro_rays"]) == expected_rays


def test_plot_basis_matplotlib_and_plotly_features():
    # Reference HCT basis with macro rays
    fig_hct = plot_basis_matplotlib("HCT", basis_indices=[0, 1, 9], subdivisions=8, cols=3)
    assert len(fig_hct.axes) == 3
    plt.close(fig_hct)

    # Skewed physical Argyris basis & gradient magnitude
    skew = Mesh(
        points=np.array([[0.1, 0.2], [1.4, 0.35], [0.3, 1.2]], dtype=np.float64),
        cells=np.array([[0, 1, 2]], dtype=np.int64),
        cell_type="triangle",
    )
    fig_arg = plot_basis_matplotlib("Argyris", basis_indices=[0, 1, 18], mesh=skew, subdivisions=6, cols=3)
    fig_grad = plot_basis_matplotlib(
        "HCT", basis_indices=[0, 9], mesh=skew, component="grad_norm", subdivisions=8, cols=2
    )
    pfig = plot_basis_plotly("Bell", basis_indices=[0, 3], mesh=skew, subdivisions=6, cols=2)
    assert len(fig_arg.axes) == 3
    assert len(fig_grad.axes) == 2
    assert len(pfig.data) > 2
    plt.close(fig_arg)
    plt.close(fig_grad)


def test_welded_mesh_for_continuous_and_unwelded_for_dg():
    """Verify continuous & macro surfaces weld coincident vertices while DG stays un-welded."""
    mesh = structured_rectangle_tri(3, 3)
    for el_name in ("P2", "HCT", "Argyris"):
        V = FunctionSpace(mesh, create_element(el_name))
        u_h = np.zeros(V.n_dofs, dtype=np.float64)
        ref_pts, _, _ = _subdivide_ref_cell("triangle", subdivisions=6, macro=V.element.is_macro)
        px, py, _, tris = _triangulate_solution(V, u_h, subdivisions=6)
        assert len(px) < mesh.n_cells * len(ref_pts)
        assert len(tris) > 0

    V_dg = FunctionSpace(mesh, create_element("DG_P1"))
    ref_dg, _, _ = _subdivide_ref_cell("triangle", subdivisions=4, macro=False)
    px_dg, _, _, _ = _triangulate_solution(V_dg, np.zeros(V_dg.n_dofs), subdivisions=4)
    assert len(px_dg) == mesh.n_cells * len(ref_dg)


def test_plot_convergence_matplotlib():
    def solve_h(h):
        n = int(round(1.0 / h))
        V = FunctionSpace(structured_rectangle_tri(n, n), create_element("P1"))
        u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
        f_rhs = lambda x, y: 2.0 * (np.pi**2) * u_ex(x, y)
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
        A, b = DirichletBC(V, 0.0).apply(A, b)
        return compute_errors(V, solve_linear(A, b), u_ex)

    s = convergence_study([0.25, 0.125], solve_h)
    fig = plot_convergence_matplotlib({"P1": s}, norm="L2")
    assert len(fig.axes) == 1
    plt.close(fig)


@pytest.mark.parametrize("el_name", ["P1", "DG_P1", "CR", "Q1", "HCT", "Argyris"])
def test_plot_solution_plotly_separate_elements(el_name):
    """Verify separate_elements=True renders each element as an un-glued Mesh3d trace with a distinct color."""
    mesh = structured_rectangle_tri(2, 2, to_quads=True) if el_name == "Q1" else structured_rectangle_tri(2, 2)
    V = FunctionSpace(mesh, create_element(el_name))
    u_h = np.zeros(V.n_dofs, dtype=np.float64)
    u_mask = np.array([dt in ("u", "u0", "u1", "u2") for dt in V.dof_types])
    u_h[u_mask] = np.sin(np.pi * V.dof_coords[u_mask, 0])

    fig = plot_solution_plotly(V, u_h, subdivisions=3, separate_elements=True)
    assert len(fig.data) == mesh.n_cells
    colors = [tr.color for tr in fig.data]
    assert len(set(colors)) == mesh.n_cells
    ref_pts, local_tris, _ = _subdivide_ref_cell(mesh.cell_type, 3, macro=V.element.is_macro)
    for cid, tr in enumerate(fig.data):
        assert tr.name == f"Element {cid}"
        assert len(tr.x) == len(ref_pts)
        assert len(tr.i) == len(local_tris)

    fig_edges = plot_solution_plotly(
        V, u_h, subdivisions=3, separate_elements=True, element_shrink=0.05, show_element_edges=True
    )
    assert len(fig_edges.data) == mesh.n_cells + 1


@pytest.mark.parametrize("component", ["value", "dx", "dy", "grad_norm", "dxx", "dxy", "dyy", "laplacian"])
def test_plot_solution_plotly_derivative_components(component):
    from fem.postprocess.viz import _extract_solution_component

    mesh = structured_rectangle_tri(2, 2)
    V = FunctionSpace(mesh, create_element("P2"))
    u_h = V.dof_coords[:, 0] ** 2 + 2.0 * V.dof_coords[:, 1] ** 2
    px, py, pz, tris = _triangulate_solution(V, u_h, subdivisions=3, component=component)
    assert len(px) == len(pz) and len(tris) > 0
    if component == "dx":
        assert np.allclose(pz, 2.0 * px, atol=1e-12)
    elif component == "dy":
        assert np.allclose(pz, 4.0 * py, atol=1e-12)
    elif component == "laplacian":
        assert np.allclose(pz, 6.0, atol=1e-12)

    pts, vals, label = _extract_solution_component(V, u_h, np.array([[0.25, 0.25]]), None, component)
    assert pts.shape == (mesh.n_cells, 1, 2)
    assert vals.shape == (mesh.n_cells, 1)
    assert isinstance(label, str) and len(label) > 0
