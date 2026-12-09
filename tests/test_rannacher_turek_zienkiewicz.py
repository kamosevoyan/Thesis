"""Tests for nonconforming Rannacher-Turek (Q1rot) quad and Zienkiewicz (BCIZ) plate triangle elements."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fem import (
    BernadouCurvedMap,
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    CurveSourceLinearForm,
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    MassForm,
    PointSourceLinearForm,
    PoissonForm,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
    assemble_system,
    assemble_vector,
    compute_errors,
    create_element,
    evaluate_at_points,
    list_elements,
    plot_basis_matplotlib,
    solve_eigenproblem,
    solve_linear,
)
from fem.elements import RannacherTurekQuad, ZienkiewiczTriangle
from fem.mesh import (
    Mesh,
    gmsh_disk,
    gmsh_rectangle,
    split_double_boundary_cells,
    structured_rectangle_quad,
    structured_rectangle_tri,
)


def _skewed_quad_patch_mesh() -> Mesh:
    """4-cell non-parallelogram convex quadrilateral mesh on [0, 1]^2."""
    pts = np.array(
        [
            [0.0, 0.0],
            [0.45, 0.0],
            [1.0, 0.0],
            [0.0, 0.55],
            [0.58, 0.42],
            [1.0, 0.48],
            [0.0, 1.0],
            [0.52, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    cells = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]], dtype=np.int64)
    return Mesh(points=pts, cells=cells, cell_type="quad")


# ---------------------------------------------------------------------------
# 1. Registry, aliases, metadata & validation
# ---------------------------------------------------------------------------


def test_registry_aliases_and_validation():
    """Verify canonical registration, aliases, metadata, and curved/form validation."""
    assert "RannacherTurek" in list_elements()
    assert "Zienkiewicz" in list_elements()

    for alias in ("RannacherTurek", "Q1rot", "RTQ1", "NCQ1"):
        el = create_element(alias)
        assert isinstance(el, RannacherTurekQuad)
        assert el.variant == "mean" and el.n_dofs == 4 and el.is_nonconforming and not el.is_h2_compatible

    el_mid1 = create_element("RannacherTurek", variant="midpoint")
    el_mid2 = create_element("RannacherTurekMidpoint")
    assert isinstance(el_mid1, RannacherTurekQuad) and el_mid1.variant == "midpoint"
    assert isinstance(el_mid2, RannacherTurekQuad) and el_mid2.variant == "midpoint"

    with pytest.raises(ValueError, match="mean.*midpoint"):
        RannacherTurekQuad(variant="bogus")

    for alias in ("Zienkiewicz", "BCIZ", "BCIZTriangle"):
        el = create_element(alias)
        assert isinstance(el, ZienkiewiczTriangle)
        assert el.n_dofs == 9 and el.is_nonconforming and el.is_h2_compatible and el.continuity_order == 0

    # BiharmonicForm rejects RannacherTurek (H1-only) and accepts Zienkiewicz
    V_rt = FunctionSpace(structured_rectangle_quad(2, 2), create_element("RannacherTurek"))
    with pytest.raises(ValueError, match="H2-compatible"):
        assemble_matrix(V_rt, BiharmonicForm())
    V_bciz = FunctionSpace(structured_rectangle_tri(2, 2), create_element("BCIZ"))
    assert assemble_matrix(V_bciz, BiharmonicForm()).shape == (V_bciz.n_dofs, V_bciz.n_dofs)

    # Straight-only nonconforming elements reject BernadouCurvedMap
    m_tri = split_double_boundary_cells(gmsh_disk(1.0, 0.45), tag="outer")
    g_tri = BernadouCurvedMap(m_tri, CircleBoundary(1.0), degree=5, tag="outer")
    with pytest.raises(ValueError, match="straight-edged"):
        FunctionSpace(m_tri, create_element("Zienkiewicz"), geometry_map=g_tri)

    m_quad = gmsh_disk(1.0, 0.45, to_quads=True)
    g_quad = BernadouCurvedMap(m_quad, CircleBoundary(1.0), degree=5, tag="outer")
    with pytest.raises(ValueError, match="straight-edged"):
        FunctionSpace(m_quad, create_element("RannacherTurek"), geometry_map=g_quad)


# ---------------------------------------------------------------------------
# 2. Rannacher-Turek (Q1rot) quad element tests
# ---------------------------------------------------------------------------


def test_rannacher_turek_unisolvence_rotation_invariance_and_derivatives():
    """Verify exact edge-mean/midpoint Kronecker delta, PU, FD derivatives, and 45-degree rotation invariance."""
    # Single skewed quad rotated by 45 degrees (where axis-aligned x^2 - y^2 would be singular!)
    base = np.array([[0.0, 0.0], [1.1, 0.08], [1.25, 1.05], [0.05, 0.92]], dtype=np.float64)
    c45, s45 = np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)
    R45 = np.array([[c45, -s45], [s45, c45]])
    pts = base @ R45.T
    mesh = Mesh(points=pts, cells=np.array([[0, 1, 2, 3]], dtype=np.int64), cell_type="quad")

    for variant in ("mean", "midpoint"):
        el = RannacherTurekQuad(variant=variant)
        V = FunctionSpace(mesh, el)
        c_arr = np.array([0], dtype=np.int64)

        # Verify exact Kronecker delta on edge DOFs
        D_mat = np.zeros((4, 4), dtype=np.float64)
        for le in range(4):
            if variant == "midpoint":
                ref_e = mesh.ref_cell.edge_map(le, np.array([0.5]))
                geom = V.geometry_map.evaluate(mesh, ref_e, c_arr)
                tab = el.tabulate(ref_e, max_deriv=0)
                D_mat[le] = el.pushforward(tab, geom, mesh, c_arr).values[0, 0]
            else:
                s_gl = np.array([0.5 - 1.0 / (2.0 * np.sqrt(3.0)), 0.5 + 1.0 / (2.0 * np.sqrt(3.0))])
                ref_e = mesh.ref_cell.edge_map(le, s_gl)
                geom = V.geometry_map.evaluate(mesh, ref_e, c_arr)
                tab = el.tabulate(ref_e, max_deriv=0)
                D_mat[le] = 0.5 * np.sum(el.pushforward(tab, geom, mesh, c_arr).values[0], axis=0)
        assert np.max(np.abs(D_mat - np.eye(4))) < 1e-13

        # Partition of unity & physical FD check of grads and hess
        pt_ref = np.array([[0.37, 0.61]], dtype=np.float64)
        geom = V.geometry_map.evaluate(mesh, pt_ref, c_arr)
        tab = el.tabulate(pt_ref, max_deriv=2)
        b0 = el.pushforward(tab, geom, mesh, c_arr)
        assert abs(float(np.sum(b0.values)) - 1.0) < 1e-13
        assert float(np.max(np.abs(np.sum(b0.grads, axis=2)))) < 1e-13
        assert float(np.max(np.abs(np.sum(b0.hess, axis=2)))) < 1e-13

        # Perturb physical coordinates directly via fake GeometryData to check grads & hess
        eps = 1e-6
        x0 = geom.phys_pts.copy()
        for ax in range(2):
            gp = type(geom)(phys_pts=x0.copy(), J=geom.J, J_inv=geom.J_inv, det_J=geom.det_J, abs_det_J=geom.abs_det_J)
            gm = type(geom)(phys_pts=x0.copy(), J=geom.J, J_inv=geom.J_inv, det_J=geom.det_J, abs_det_J=geom.abs_det_J)
            gp.phys_pts[..., ax] += eps
            gm.phys_pts[..., ax] -= eps
            bp = el.pushforward(tab, gp, mesh, c_arr)
            bm = el.pushforward(tab, gm, mesh, c_arr)
            g_fd = (bp.values - bm.values) / (2.0 * eps)
            h_fd = (bp.grads - bm.grads) / (2.0 * eps)
            assert np.max(np.abs(g_fd - b0.grads[..., ax])) < 1e-7
            assert np.max(np.abs(h_fd - b0.hess[..., :, ax])) < 1e-7


def test_rannacher_turek_skewed_patch_test_and_poisson_convergence():
    """Verify exact linear patch test on skewed quads and optimal O(h^2)/O(h) Poisson convergence."""
    # 1. Exact linear patch test on distorted non-parallelogram quads (rotated by 30 deg too!)
    m_sk = _skewed_quad_patch_mesh()
    th = np.pi / 6.0
    R30 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    m_rot = Mesh(points=m_sk.points @ R30.T, cells=m_sk.cells.copy(), cell_type="quad")

    u_lin = lambda x, y: 1.5 - 2.3 * x + 3.1 * y
    for m_test in (m_sk, m_rot):
        V = FunctionSpace(m_test, create_element("RannacherTurek"))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(0.0))
        bc = DirichletBC(V, u_lin)
        u_h = bc.recover(solve_linear(*bc.apply(A, b)))
        assert compute_errors(V, u_h, u_lin)["L2"] < 1e-13

    # 2. Optimal O(h^2) L2 and O(h) H1 convergence on structured rectangles for both variants
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    g_ex = lambda x, y: (np.pi * np.cos(np.pi * x) * np.sin(np.pi * y), np.pi * np.sin(np.pi * x) * np.cos(np.pi * y))
    f_ex = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    for variant in ("mean", "midpoint"):
        l2_list, h1_list = [], []
        for n in (4, 8, 16):
            m = structured_rectangle_quad(n, n)
            V = FunctionSpace(m, RannacherTurekQuad(variant=variant))
            A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_ex))
            bc = DirichletBC(V, 0.0)
            u_h = bc.recover(solve_linear(*bc.apply(A, b)))
            errs = compute_errors(V, u_h, u_ex, grad_exact=g_ex)
            l2_list.append(errs["L2"])
            h1_list.append(errs["H1_semi"])
        assert np.log2(l2_list[-2] / l2_list[-1]) > 1.95
        assert np.log2(h1_list[-2] / h1_list[-1]) > 0.95

    # 3. Unstructured non-parallelogram quads + SIPG + PointSource + CurveSource + basis plot
    errs_unstruct = []
    for h in (0.3, 0.15):
        m_u = gmsh_rectangle(mesh_size=h, to_quads=True)
        V_u = FunctionSpace(m_u, create_element("RannacherTurek"))
        A_u, b_u = assemble_system(V_u, PoissonForm(), SourceLinearForm(f_ex))
        bc_u = DirichletBC(V_u, 0.0)
        u_u = bc_u.recover(solve_linear(*bc_u.apply(A_u, b_u)))
        errs_unstruct.append(compute_errors(V_u, u_u, u_ex)["L2"])
    assert errs_unstruct[-1] < errs_unstruct[0] * 0.35

    # DGPoissonSIPGForm + PointSourceLinearForm + CurveSourceLinearForm on RannacherTurek
    V_sk = FunctionSpace(m_sk, create_element("RannacherTurek"))
    A_dg, b_dg = assemble_system(V_sk, DGPoissonSIPGForm(penalty=10.0), SourceLinearForm(0.0))
    bc_dg = DirichletBC(V_sk, u_lin, method="nitsche", penalty=10.0)
    u_dg = bc_dg.recover(solve_linear(*bc_dg.apply(A_dg, b_dg)))
    assert compute_errors(V_sk, u_dg, u_lin)["L2"] < 1e-12

    u_lin_dofs = u_lin(V_sk.dof_coords[:, 0], V_sk.dof_coords[:, 1])
    b_pt = assemble_vector(V_sk, PointSourceLinearForm([0.33, 0.67], weights=1.0))
    assert abs(float(b_pt @ u_lin_dofs) - float(u_lin(0.33, 0.67))) < 1e-12
    b_dx = assemble_vector(V_sk, PointSourceLinearForm([0.33, 0.67], weights=1.0, multi_index=(1, 0)))
    assert abs(float(b_dx @ u_lin_dofs) - (2.3)) < 1e-12  # (-1)^1 * du/dx = -(-2.3) = +2.3
    b_seg = assemble_vector(V_sk, CurveSourceLinearForm.from_segment([0.1, 0.2], [0.9, 0.8], g=1.0))
    assert abs(float(b_seg @ u_lin_dofs) - 1.0 * float(u_lin(0.5, 0.5))) < 1e-12

    fig = plot_basis_matplotlib("RannacherTurek", subdivisions=4, cols=2)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Zienkiewicz (BCIZ) plate triangle element tests
# ---------------------------------------------------------------------------


def _interp_bciz_dofs(V: FunctionSpace, u_fn, grad_fn) -> np.ndarray:
    u = np.zeros(V.n_dofs, dtype=np.float64)
    for d in range(V.n_dofs):
        dt = V.dof_types[d]
        x, y = float(V.dof_coords[d, 0]), float(V.dof_coords[d, 1])
        if dt == "u":
            u[d] = float(u_fn(x, y))
        elif dt == "ux":
            u[d] = float(grad_fn(x, y)[0])
        elif dt == "uy":
            u[d] = float(grad_fn(x, y)[1])
        else:
            raise AssertionError(f"Unexpected BCIZ DOF type {dt}")
    return u


def test_zienkiewicz_p2_completeness_c0_continuity_and_h2_patch_test():
    """Verify P2-completeness, exact C0 edge continuity, H2 nonconformity, and 3-directional P2 patch test."""
    m = structured_rectangle_tri(4, 4)
    V = FunctionSpace(m, create_element("BCIZ"))

    # 1. Exact quadratic reproduction & H2 Biharmonic patch test on 3-directional mesh
    u_q = lambda x, y: 1.0 + 2.0 * x - 1.5 * y + 3.0 * x**2 - 1.2 * x * y + 2.5 * y**2
    g_q = lambda x, y: (2.0 + 6.0 * x - 1.2 * y, -1.5 - 1.2 * x + 5.0 * y)
    u_q_dofs = _interp_bciz_dofs(V, u_q, g_q)
    assert compute_errors(V, u_q_dofs, u_q)["L2"] < 1e-13

    # Exact Biharmonic P2 patch test (Delta^2 u_q = 0, ClampedBC with u_q & g_q)
    A, b = assemble_system(V, BiharmonicForm(), SourceLinearForm(0.0))
    bc = ClampedBC(V, u_q, grad_val=g_q)
    u_h = bc.recover(solve_linear(*bc.apply(A, b)))
    assert compute_errors(V, u_h, u_q)["L2"] < 1e-12

    # 2. Verify C0 continuity across an interior edge for a random DOF vector, while grad.n jumps
    rng = np.random.default_rng(42)
    u_rand = rng.standard_normal(V.n_dofs)
    int_edges = np.where(~m.is_boundary_edge)[0]
    eid = int(int_edges[0])
    c0, c1 = int(m.edge_to_cells[eid, 0]), int(m.edge_to_cells[eid, 1])
    le0, le1 = int(m.edge_local_idx[eid, 0]), int(m.edge_local_idx[eid, 1])
    s_pts = np.array([0.2, 0.5, 0.8])
    s1 = s_pts if (m.cell_edge_signs[c0, le0] == m.cell_edge_signs[c1, le1]) else (1.0 - s_pts)
    el = V.element
    r0 = m.ref_cell.edge_map(le0, s_pts)
    r1 = m.ref_cell.edge_map(le1, s1)
    b0 = el.pushforward(el.tabulate(r0, 1), V.geometry_map.evaluate(m, r0, np.array([c0])), m, np.array([c0]))
    b1 = el.pushforward(el.tabulate(r1, 1), V.geometry_map.evaluate(m, r1, np.array([c1])), m, np.array([c1]))
    val0 = b0.values[0] @ u_rand[V.cell_dofs[c0]]
    val1 = b1.values[0] @ u_rand[V.cell_dofs[c1]]
    assert np.max(np.abs(val0 - val1)) < 1e-13  # Strictly C0 continuous

    n_e = m.edge_normals[eid]
    dn0 = (b0.grads[0] @ n_e) @ u_rand[V.cell_dofs[c0]]
    dn1 = (b1.grads[0] @ n_e) @ u_rand[V.cell_dofs[c1]]
    assert np.max(np.abs(dn0 - dn1)) > 1e-2  # Nonconforming in normal slope


def test_zienkiewicz_biharmonic_clamped_navier_poisson_and_eigenvalue():
    """Verify optimal Biharmonic (Clamped & SimplySupported), Poisson, eigenvalue, and distributional loads on BCIZ."""
    # 1. Clamped Biharmonic on unit square: u = (x(1-x)y(1-y))^2
    u_c = lambda x, y: (x * (1.0 - x) * y * (1.0 - y)) ** 2
    f_c = lambda x, y: (
        24.0 * (y * (1.0 - y)) ** 2
        + 24.0 * (x * (1.0 - x)) ** 2
        + 8.0 * (6.0 * x**2 - 6.0 * x + 1.0) * (6.0 * y**2 - 6.0 * y + 1.0)
    )

    def hess_c(x, y):
        hxx = 2.0 * (6.0 * x**2 - 6.0 * x + 1.0) * (y * (1.0 - y)) ** 2
        hxy = 4.0 * x * (1.0 - x) * (1.0 - 2.0 * x) * y * (1.0 - y) * (1.0 - 2.0 * y)
        hyy = 2.0 * (6.0 * y**2 - 6.0 * y + 1.0) * (x * (1.0 - x)) ** 2
        return np.stack([np.stack([hxx, hxy], axis=-1), np.stack([hxy, hyy], axis=-1)], axis=-2)

    l2_c, h2_c = [], []
    for n in (4, 8, 16):
        m = structured_rectangle_tri(n, n)
        V = FunctionSpace(m, create_element("Zienkiewicz"))
        A, b = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_c))
        bc = ClampedBC(V, 0.0)
        u_h = bc.recover(solve_linear(*bc.apply(A, b)))
        errs = compute_errors(V, u_h, u_c, hess_exact=hess_c)
        l2_c.append(errs["L2"])
        h2_c.append(errs["H2_semi"])
    assert np.log2(l2_c[-2] / l2_c[-1]) > 1.75
    assert np.log2(h2_c[-2] / h2_c[-1]) > 0.95

    # 2. SimplySupported (Navier) Biharmonic: u = sin(pi x) sin(pi y), Delta^2 u = 4 pi^4 u
    u_s = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_s = lambda x, y: 4.0 * (np.pi**4) * np.sin(np.pi * x) * np.sin(np.pi * y)
    l2_s = []
    for n in (4, 8, 16):
        m = structured_rectangle_tri(n, n)
        V = FunctionSpace(m, create_element("BCIZ"))
        A, b = assemble_system(V, BiharmonicForm(), SourceLinearForm(f_s))
        bc = SimplySupportedBC(V, 0.0)
        u_h = bc.recover(solve_linear(*bc.apply(A, b)))
        l2_s.append(compute_errors(V, u_h, u_s)["L2"])
    assert np.log2(l2_s[-2] / l2_s[-1]) > 1.75 and l2_s[-1] < 3e-3

    # 3. PoissonForm with DirichletBC (uses strong tangential PoissonHermiteBC automatically): O(h^3) L2
    f_p = lambda x, y: 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    l2_p = []
    for n in (4, 8):
        m = structured_rectangle_tri(n, n)
        V = FunctionSpace(m, create_element("Zienkiewicz"))
        A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_p))
        bc = DirichletBC(V, 0.0)
        u_h = bc.recover(solve_linear(*bc.apply(A, b)))
        l2_p.append(compute_errors(V, u_h, u_s)["L2"])
    assert np.log2(l2_p[0] / l2_p[1]) > 2.7 and l2_p[-1] < 5e-4

    # 4. Clamped Biharmonic fundamental eigenvalue on [0, 1]^2 (exact lambda_1 ~= 1294.93)
    m_e = structured_rectangle_tri(8, 8)
    V_e = FunctionSpace(m_e, create_element("BCIZ"))
    A_e = assemble_matrix(V_e, BiharmonicForm())
    M_e = assemble_matrix(V_e, MassForm())
    evals, _ = solve_eigenproblem(A_e, M_e, bc=ClampedBC(V_e, 0.0), k=2)
    assert abs(float(evals[0]) - 1294.93) / 1294.93 < 0.05

    # 5. PointSourceLinearForm, CurveSourceLinearForm, evaluate_at_points, and basis plot
    u_q = lambda x, y: 1.0 + x - 2.0 * y + 0.5 * x**2 - x * y + 0.3 * y**2
    g_q = lambda x, y: (1.0 + x - y, -2.0 - x + 0.6 * y)
    u_d = _interp_bciz_dofs(V_e, u_q, g_q)
    b_pt = assemble_vector(V_e, PointSourceLinearForm([0.37, 0.63], weights=1.0))
    assert abs(float(b_pt @ u_d) - float(u_q(0.37, 0.63))) < 1e-12
    ev = evaluate_at_points(V_e, u_d, np.array([[0.37, 0.63]]))
    assert abs(float(ev["values"][0]) - float(u_q(0.37, 0.63))) < 1e-12

    fig = plot_basis_matplotlib("Zienkiewicz", basis_indices=[0, 1, 2], subdivisions=4, cols=3)
    plt.close(fig)
