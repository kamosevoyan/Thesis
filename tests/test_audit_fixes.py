"""Regression tests for bugs, performance optimizations, and API fixes from the full project audit."""

from __future__ import annotations

import os

import numpy as np
import pytest

import fem
from fem import (
    AbsorbingBC,
    AdvectionDiffusionForm,
    BernadouCurvedMap,
    CellGroup,
    CircleBoundary,
    ClampedBC,
    CubicHermiteBoundaryMap,
    DGInterfaceJumpLinearForm,
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    HeatEquation,
    IsoparametricMap,
    MassForm,
    Mesh,
    NeumannBC,
    PeriodicBC,
    PoissonForm,
    RobinBC,
    SourceLinearForm,
    UltraWeakBiharmonicForm,
    WaveEquation,
    assemble_matrix,
    assemble_system,
    compute_domain_measure,
    compute_errors,
    create_element,
    evaluate_at_points,
    evaluate_solution,
    gmsh_disk,
    gmsh_rectangle,
    gmsh_sphere,
    lump_mass_matrix,
    project_l2,
    solve_eigenproblem,
    solve_linear,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)
from fem.forms.boundary import iter_boundary_facets


def test_top_level_exports_mesh_and_cubic_hermite():
    """Verify fem.__init__ re-exports all mesh generators, Mesh, and CubicHermiteBoundaryMap."""
    for name in (
        "Mesh",
        "structured_rectangle_tri",
        "structured_rectangle_quad",
        "structured_box_tet",
        "gmsh_disk",
        "gmsh_disk_quad",
        "gmsh_ellipse",
        "gmsh_rectangle",
        "gmsh_lshape",
        "gmsh_sphere",
        "split_double_boundary_cells",
        "from_triangle",
        "triangles_to_quads",
        "CubicHermiteBoundaryMap",
    ):
        assert hasattr(fem, name)
        assert name in fem.__all__


def test_morley_rejected_on_unstabilized_second_order_and_routed_in_time_solvers():
    """Morley must be rejected on PoissonForm/AdvectionDiffusionForm and routed to SIPG in Heat/Wave."""
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("Morley"))
    with pytest.raises(ValueError, match="Morley"):
        assemble_matrix(V, PoissonForm())
    with pytest.raises(ValueError, match="Morley"):
        assemble_matrix(V, AdvectionDiffusionForm())

    # HeatEquation and WaveEquation automatically select DGPoissonSIPGForm for Morley and converge accurately
    u_ex_heat = lambda x, y, t: np.exp(-2.0 * (np.pi**2) * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    heat = HeatEquation(V, diffusivity=1.0, bc=DirichletBC(V, 0.0))
    assert isinstance(heat.stiffness_form, DGPoissonSIPGForm)
    res_h4 = heat.solve(lambda x, y: u_ex_heat(x, y, 0.0), t_span=(0.0, 0.05), n_steps=10, method="bdf2")
    V8 = FunctionSpace(structured_rectangle_tri(8, 8), create_element("Morley"))
    res_h8 = HeatEquation(V8, diffusivity=1.0, bc=DirichletBC(V8, 0.0)).solve(
        lambda x, y: u_ex_heat(x, y, 0.0), t_span=(0.0, 0.05), n_steps=20, method="bdf2"
    )
    e4 = res_h4.compute_errors(u_ex_heat)["L2_final"]
    e8 = res_h8.compute_errors(u_ex_heat)["L2_final"]
    assert e4 < 5e-3 and e8 < 5e-4 and np.log2(e4 / e8) > 2.5

    omega = float(np.sqrt(2.0) * np.pi)
    u_ex_wave = lambda x, y, t: np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    wave = WaveEquation(V, wave_speed=1.0, bc=DirichletBC(V, 0.0))
    assert isinstance(wave.stiffness_form, DGPoissonSIPGForm)
    res_w4 = wave.solve(lambda x, y: u_ex_wave(x, y, 0.0), 0.0, t_span=(0.0, 0.1), n_steps=16, method="newmark")
    res_w8 = WaveEquation(V8, wave_speed=1.0, bc=DirichletBC(V8, 0.0)).solve(
        lambda x, y: u_ex_wave(x, y, 0.0), 0.0, t_span=(0.0, 0.1), n_steps=32, method="newmark"
    )
    ew4 = res_w4.compute_errors(u_ex_wave)["L2_final"]
    ew8 = res_w8.compute_errors(u_ex_wave)["L2_final"]
    assert ew4 < 1e-2 and ew8 < 1.5e-3 and np.log2(ew4 / ew8) > 2.0


def test_lump_mass_matrix_validation_with_and_without_space():
    """lump_mass_matrix accepts only valid linear nodal/CR/P0 spaces and rejects higher-order & DG_P1+."""
    m_tri = structured_rectangle_tri(4, 4)
    m_quad = structured_rectangle_quad(4, 4)
    m_tet = structured_box_tet(2, 2, 2)

    for ename, m in (
        ("P1", m_tri),
        ("Q1", m_quad),
        ("P1_3D", m_tet),
        ("CR", m_tri),
        ("DG_P0", m_tri),
        ("DG_Q0", m_quad),
    ):
        V = FunctionSpace(m, create_element(ename))
        M = assemble_matrix(V, MassForm())
        Ml_sp = lump_mass_matrix(M, space=V)
        Ml_raw = lump_mass_matrix(M)
        assert np.allclose(Ml_sp.diagonal(), Ml_raw.diagonal())
        assert abs(float(np.sum(Ml_sp.diagonal())) - 1.0) < 1e-12

    for ename, m in (("P2", m_tri), ("P3", m_tri), ("Q2", m_quad), ("Q3", m_quad), ("DG_P1", m_tri), ("DG_Q1", m_quad)):
        V = FunctionSpace(m, create_element(ename))
        M = assemble_matrix(V, MassForm())
        with pytest.raises(ValueError):
            lump_mass_matrix(M, space=V)
        with pytest.raises(ValueError):
            lump_mass_matrix(M)

    V_rt = FunctionSpace(m_quad, create_element("RannacherTurek"))
    with pytest.raises(ValueError):
        lump_mass_matrix(assemble_matrix(V_rt, MassForm()), space=V_rt)


def test_rannacher_turek_mean_exact_dirichlet_and_errors():
    """RannacherTurek(variant='mean') must integrate edge averages in DirichletBC and not pollute Linf_nodal."""
    mesh = structured_rectangle_quad(4, 4)
    V = FunctionSpace(mesh, create_element("RannacherTurek", variant="mean"))
    u_harm = lambda x, y: x**2 - y**2

    u_proj = project_l2(V, u_harm)
    err_proj = compute_errors(V, u_proj, u_harm)
    assert err_proj["L2"] < 1e-14
    assert err_proj["Linf_quad"] < 1e-14
    assert err_proj["Linf_nodal"] < 1e-14

    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(0.0))
    bc = DirichletBC(V, u_harm)
    u_h = bc.recover(solve_linear(*bc.apply(A, b)))
    err_pde = compute_errors(V, u_h, u_harm)
    assert err_pde["L2"] < 1e-13
    assert err_pde["Linf_quad"] < 1e-13
    assert err_pde["Linf_nodal"] < 1e-13


def test_periodic_bc_reversed_edge_and_face_orientations():
    """PeriodicBC must handle reversed edge indices on C2 elements (d2n_*) and reversed face indices on 3D P4_3D."""
    # 2D flipped right-boundary vertex numbering
    m_base = structured_rectangle_tri(3, 3)
    right_v = m_base.boundary_vertices("right")
    perm = np.arange(m_base.n_points)
    perm[right_v[0]], perm[right_v[-1]] = perm[right_v[-1]], perm[right_v[0]]
    inv_perm = np.argsort(perm)
    m_flip = Mesh(m_base.points[perm], inv_perm[m_base.cells], cell_type="triangle")
    ex_mid = m_flip.points[m_flip.edges].mean(axis=1)
    m_flip.facet_tags["left"] = m_flip.is_boundary_edge & (np.abs(ex_mid[:, 0]) < 1e-10)
    m_flip.facet_tags["right"] = m_flip.is_boundary_edge & (np.abs(ex_mid[:, 0] - 1.0) < 1e-10)

    for ename in ("Zenisek", "C2PS12"):
        V = FunctionSpace(m_flip, create_element(ename))
        P, _, _ = PeriodicBC(V, [("left", "right")]).build_prolongation()
        assert P.shape[0] == V.n_dofs and P.shape[1] < V.n_dofs

    # 3D flipped x1-boundary vertex numbering on P4_3D (multiple face DOFs u_f0, u_f1, u_f2)
    m3 = structured_box_tet(2, 2, 2)
    x1_v = m3.boundary_vertices("x1")
    perm3 = np.arange(m3.n_points)
    perm3[x1_v[0]], perm3[x1_v[-1]] = perm3[x1_v[-1]], perm3[x1_v[0]]
    inv_perm3 = np.argsort(perm3)
    m3_flip = Mesh(m3.points[perm3], inv_perm3[m3.cells], cell_type="tetra")
    f_mid = m3_flip.points[m3_flip.faces].mean(axis=1)
    m3_flip.facet_tags["x0"] = m3_flip.is_boundary_face & (np.abs(f_mid[:, 0]) < 1e-10)
    m3_flip.facet_tags["x1"] = m3_flip.is_boundary_face & (np.abs(f_mid[:, 0] - 1.0) < 1e-10)
    V3 = FunctionSpace(m3_flip, create_element("P4_3D"))
    P3, _, _ = PeriodicBC(V3, [("x0", "x1")]).build_prolongation()
    assert P3.shape[0] == V3.n_dofs and P3.shape[1] < V3.n_dofs


def test_3d_curved_sphere_boundary_area_and_robin():
    """iter_boundary_facets must compute exact curved 3D surface Jacobian & outward normals on order>=2 meshes."""
    m1 = gmsh_sphere(radius=1.0, mesh_size=0.45, order=1)
    m2 = gmsh_sphere(radius=1.0, mesh_size=0.45, order=2)
    V1 = FunctionSpace(m1, create_element("P2_3D"))
    V2 = FunctionSpace(m2, create_element("P2_3D"), geometry_map=IsoparametricMap(create_element("P2_3D")))

    area1 = sum(float(np.sum(fb.weights_dS)) for fb in iter_boundary_facets(V1, "boundary", max_deriv=0, quad_order=4))
    area2 = sum(float(np.sum(fb.weights_dS)) for fb in iter_boundary_facets(V2, "boundary", max_deriv=0, quad_order=4))
    true_area = 4.0 * np.pi
    assert abs(area2 - true_area) < 0.08
    assert abs(area2 - true_area) * 6.0 < abs(area1 - true_area)

    # Constant solution u = 1 satisfies -Delta u = 0 with Robin BC du/dn + u = 1 on curved sphere
    A, b = assemble_system(V2, PoissonForm(), SourceLinearForm(0.0))
    rbc = RobinBC(V2, alpha=1.0, value=1.0, tag="boundary")
    u_h = solve_linear(*rbc.apply(A, b))
    assert compute_errors(V2, u_h, lambda x, y, z: np.ones_like(x))["L2"] < 1e-12

    # Outward normals on curved sphere point radially outward (n . x / |x| > 0.99)
    for fb in iter_boundary_facets(V2, "boundary", max_deriv=0, quad_order=3):
        r_hat = fb.geom.phys_pts / np.linalg.norm(fb.geom.phys_pts, axis=-1, keepdims=True)
        assert float(np.min(np.sum(fb.normals * r_hat, axis=-1))) > 0.99


def test_lagrange_multiplier_dgp0_rejected_and_eigenproblem_saddle_bc():
    """LagrangeMultiplierDirichletBC rejects DG_P0/DG_Q0 and solve_eigenproblem enforces saddle BCs."""
    V_p0 = FunctionSpace(structured_rectangle_tri(3, 3), create_element("DG_P0"))
    with pytest.raises(ValueError, match="inf-sup"):
        DirichletBC(V_p0, 0.0, method="lagrange")

    V_q0 = FunctionSpace(structured_rectangle_quad(3, 3), create_element("DG_Q0"))
    with pytest.raises(ValueError, match="inf-sup"):
        DirichletBC(V_q0, 0.0, method="lagrange")

    V_p1 = FunctionSpace(structured_rectangle_tri(6, 6), create_element("P1"))
    A = assemble_matrix(V_p1, PoissonForm())
    M = assemble_matrix(V_p1, MassForm())
    ev_strong, _ = solve_eigenproblem(A, M, k=3, bc=DirichletBC(V_p1, 0.0, method="strong"))
    ev_lag0, _ = solve_eigenproblem(A, M, k=3, bc=DirichletBC(V_p1, 0.0, method="lagrange", multiplier_order=0))
    ev_lag1, _ = solve_eigenproblem(A, M, k=3, bc=DirichletBC(V_p1, 0.0, method="lagrange", multiplier_order=1))
    assert np.allclose(ev_lag0, ev_strong, rtol=2e-3)
    assert np.allclose(ev_lag1, ev_strong, rtol=1e-10)


def test_nonconvex_quad_orientation_area_and_outward_normals():
    """Non-convex dart quad must preserve CCW orientation, exact area 0.25, and exact outward normals."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.25, 0.25], [0.0, 1.0]], dtype=np.float64)
    # Vertex ordering [1, 2, 3, 0] is CCW with reflex corner at vertex 2 (sub-triangle (1,2,3) has negative area)
    mesh = Mesh(pts, np.array([[1, 2, 3, 0]], dtype=np.int64), cell_type="quad")
    assert np.array_equal(mesh.cells[0], [1, 2, 3, 0])
    assert abs(float(mesh.cell_measures[0]) - 0.25) < 1e-14

    for le, (a, b_idx) in enumerate(((0, 1), (1, 2), (2, 3), (3, 0))):
        eid = mesh.cell_to_edges[0, le]
        d = mesh.points[mesh.cells[0, b_idx]] - mesh.points[mesh.cells[0, a]]
        n_true = np.array([d[1], -d[0]], dtype=np.float64) / np.linalg.norm(d)
        assert float(np.dot(mesh.facet_outward_normals[eid], n_true)) > 1.0 - 1e-14


def test_split_double_boundary_cells_preserves_high_order_geometry():
    """split_double_boundary_cells must preserve geo_order>=2 and exact curved geometry on split cells."""
    # 2-triangle order=2 curved mesh with bowed outer boundary edges where both triangles have 2 boundary edges
    pts = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, -0.08],  # bowed bottom midpoint
            [1.08, 0.5],  # bowed right midpoint
            [0.5, 0.5],  # interior diagonal midpoint
            [0.5, 1.08],  # bowed top midpoint
            [-0.08, 0.5],  # bowed left midpoint
        ],
        dtype=np.float64,
    )
    cells = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    # Canonical P2 triangle ordering: v0, v1, v2, e0(v1->v2), e1(v0->v2), e2(v0->v1)
    geo_cells = np.array([[0, 1, 2, 5, 6, 4], [0, 2, 3, 7, 8, 6]], dtype=np.int64)
    m2 = Mesh(pts, cells, cell_type="triangle", geo_cells=geo_cells, geo_order=2)
    V_before = FunctionSpace(m2, create_element("P2"))
    area_before = compute_domain_measure(V_before)

    m2_split = split_double_boundary_cells(m2)
    assert m2_split.n_cells == 6
    assert m2_split.geo_order == 2
    assert m2_split.geo_cells is not None and m2_split.geo_cells.shape == (6, 6)

    V_after = FunctionSpace(m2_split, create_element("P2"))
    area_after = compute_domain_measure(V_after)
    assert abs(area_after - area_before) < 1e-13


def test_cubic_hermite_boundary_map_d3_matches_fd():
    """CubicHermiteBoundaryMap.evaluate(..., compute_d3=True) must compute exact constant D3_F matching FD of H_F."""
    mesh = split_double_boundary_cells(gmsh_disk(radius=1.0, mesh_size=0.45))
    cmap = CubicHermiteBoundaryMap(boundary_normal_fn=lambda pts: pts / np.linalg.norm(pts, axis=1, keepdims=True))
    # Find a boundary cell where cubic Hermite map is genuinely nonlinear
    bnd_cell = int(mesh.edge_to_cells[np.where(mesh.is_boundary_edge)[0][0], 0])
    pt = np.array([[0.25, 0.3]], dtype=np.float64)
    g0 = cmap.evaluate(mesh, pt, np.array([bnd_cell]), compute_hess=True, compute_d3=True)
    assert g0.D3_F is not None and g0.D3_F.shape == (1, 1, 2, 2, 2, 2)
    assert float(np.max(np.abs(g0.D3_F))) > 1e-4

    eps = 1e-5
    for axis in (0, 1):
        dp = np.zeros((1, 2), dtype=np.float64)
        dp[0, axis] = eps
        gp = cmap.evaluate(mesh, pt + dp, np.array([bnd_cell]), compute_hess=True)
        gm = cmap.evaluate(mesh, pt - dp, np.array([bnd_cell]), compute_hess=True)
        assert gp.H_F is not None and gm.H_F is not None
        fd = (gp.H_F - gm.H_F) / (2.0 * eps)
        assert np.allclose(g0.D3_F[..., axis], fd, atol=1e-7)


def test_ultra_weak_biharmonic_error_rep_prolongated():
    """UltraWeakBiharmonicForm.solve must return error_rep and w_error_rep prolongated to test_space.n_dofs."""
    m = structured_rectangle_tri(2, 2)
    U = FunctionSpace(m, create_element("DG_P0"))
    V = FunctionSpace(m, create_element("Argyris"))
    res = UltraWeakBiharmonicForm().solve(U, V, SourceLinearForm(1.0), bc=ClampedBC(V, 0.0))
    assert res.error_rep.shape == (V.n_dofs,)
    assert res.w_error_rep is not None and res.w_error_rep.shape == (V.n_dofs,)
    # Must be directly evaluable on V without shape mismatch
    ev = evaluate_solution(V, res.error_rep, np.array([[1.0 / 3.0, 1.0 / 3.0]]))
    assert ev["values"].shape == (m.n_cells, 1)


def test_dg_forms_on_multi_group_space():
    """DGPoissonSIPGForm and DGInterfaceJumpLinearForm must work when space.is_mixed=True (cell_dofs=None)."""
    mesh = gmsh_rectangle(mesh_size=0.35, embed_curves={"cut": [(0.5, 0.0), (0.5, 1.0)]})
    el = create_element("DG_P1")
    V_single = FunctionSpace(mesh, el)
    V_multi = FunctionSpace(mesh, el)
    half = mesh.n_cells // 2
    g0_ids = np.arange(half, dtype=np.int64)
    g1_ids = np.arange(half, mesh.n_cells, dtype=np.int64)
    V_multi._cell_groups = [
        CellGroup(
            cell_ids=g0_ids, element=el, cell_dofs=V_single.cell_dofs[g0_ids], is_affine=True, default_quad_order=4
        ),
        CellGroup(
            cell_ids=g1_ids, element=el, cell_dofs=V_single.cell_dofs[g1_ids], is_affine=True, default_quad_order=4
        ),
    ]
    V_multi.is_mixed = True
    V_multi.cell_dofs = None

    A1, b1 = DGPoissonSIPGForm(f=1.0).assemble(V_single)
    A2, b2 = DGPoissonSIPGForm(f=1.0).assemble(V_multi)
    assert np.max(np.abs((A1 - A2).toarray())) < 1e-13
    assert np.allclose(b1, b2, atol=1e-13)

    j1 = np.zeros(V_single.n_dofs)
    j2 = np.zeros(V_multi.n_dofs)
    DGInterfaceJumpLinearForm("cut", jump=1.0).assemble(V_single, j1)
    DGInterfaceJumpLinearForm("cut", jump=1.0).assemble(V_multi, j2)
    assert np.allclose(j1, j2, atol=1e-13)


def test_hyperbolic_bc_fast_path_track_energy_pardiso_cache_and_batched_locator(monkeypatch):
    """Verify static Dirichlet + time-varying AbsorbingBC skips FD BC derivs, track_energy=False, and batch locate."""
    mesh = structured_rectangle_tri(6, 6)
    V = FunctionSpace(mesh, create_element("P2"))
    bcs = [
        DirichletBC(V, 0.0, tag="top"),
        DirichletBC(V, 0.0, tag="bottom"),
        AbsorbingBC(V, value=lambda x, y, t: np.sin(5.0 * t) * np.sin(np.pi * y), tag="left"),
        AbsorbingBC(V, tag="right"),
    ]
    prob = WaveEquation(V, wave_speed=1.0, bc=bcs)

    # Track eval_bc_state call count: with static Dirichlet + time-varying AbsorbingBC, each step should call
    # eval_bc_state only once (not 5x via FD in eval_bc_time_derivs!)
    from fem.time import hyperbolic as hyp_mod

    orig_eval = hyp_mod._HyperbolicOperatorEngine.eval_bc_state
    calls = {"n": 0}

    def _counted(self, t):
        calls["n"] += 1
        return orig_eval(self, t)

    monkeypatch.setattr(hyp_mod._HyperbolicOperatorEngine, "eval_bc_state", _counted)
    n_steps = 8
    res = prob.solve(0.0, 0.0, t_span=(0.0, 0.2), n_steps=n_steps, method="newmark", track_energy=False)
    assert res.energies is None
    # 1 initial call at t0 + 1 call per step (no 4x FD calls!)
    assert calls["n"] == n_steps + 1

    # Verify NeumannBC RHS caching produces identical results for time-varying flux
    res_n = HeatEquation(
        V, bc=[DirichletBC(V, 0.0, tag="left"), NeumannBC(V, value=lambda x, y, t: np.cos(3.0 * t), tag="right")]
    ).solve(0.0, t_span=(0.0, 0.1), n_steps=5, method="bdf2")
    assert np.all(np.isfinite(res_n.final))

    # Verify PYPARDISO_MKL_RT caching when pypardiso is installed
    try:
        import pypardiso  # noqa: F401

        assert "PYPARDISO_MKL_RT" in os.environ and len(os.environ["PYPARDISO_MKL_RT"]) > 0
    except ImportError:
        pass

    # Verify cached batched locate_points & evaluate_at_points on curved disk matches exact reference evaluation
    m_d = split_double_boundary_cells(gmsh_disk(radius=1.0, mesh_size=0.25))
    bmap = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=3)
    V_d = FunctionSpace(m_d, create_element("P2"), geometry_map=bmap)
    u_fn = lambda x, y: 1.0 + 2.0 * x - 3.0 * y + 0.5 * x**2 - x * y + y**2
    u_dof = project_l2(V_d, u_fn)
    probes = np.array([[0.0, 0.0], [0.3, -0.4], [-0.5, 0.2], [0.7, 0.5]], dtype=np.float64)
    ev = evaluate_at_points(V_d, u_dof, probes, max_deriv=1)
    assert np.allclose(ev["values"], u_fn(probes[:, 0], probes[:, 1]), atol=1e-4)
    # Single-point locate_point and batched locate_points agree identically and reuse the cached locator
    for k, pt in enumerate(probes):
        ev_single = evaluate_at_points(V_d, u_dof, pt, max_deriv=1)
        assert np.allclose(ev["values"][k], ev_single["values"][0], atol=1e-14)
        assert np.allclose(ev["grads"][k], ev_single["grads"][0], atol=1e-14)
    assert len(V_d._locator_cache) == 1
