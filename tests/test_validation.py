"""Validation tests for error handling, quadrature order, curved boundary order, and element-form correspondence."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from fem import (
    BendingMomentBC,
    BernadouCurvedMap,
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    DGPoissonRDGP0Form,
    DGPoissonSIPGForm,
    DirichletBC,
    EllipseBoundary,
    FunctionSpace,
    FVSDiagonalMap,
    MassForm,
    NitscheNormalSlopeBC,
    PlateRobinBC,
    PoissonForm,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
    assemble_system,
    assemble_vector,
    compute_domain_measure,
    compute_errors,
    create_element,
    evaluate_at_points,
    evaluate_solution,
    precondition_system,
    solve_eigenproblem,
    solve_linear,
    static_condense_system,
)
from fem.mesh import (
    gmsh_disk,
    gmsh_ellipse,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)
from fem.reference.quadrature import gauss_legendre_1d, get_quadrature, recommended_quad_order, validate_quad_order
from fem.transforms.geometry import AffineMap, CubicHermiteBoundaryMap, IsoparametricMap

# ---------------------------------------------------------------------------
# 1. Quadrature order validation & automatic curved defaults
# ---------------------------------------------------------------------------


def test_quadrature_order_validation_and_macro_modes():
    """Verify strict validation of quad_order and macro_mode across quadrature & assembly entrypoints."""
    with pytest.raises(TypeError):
        validate_quad_order(True)
    with pytest.raises(TypeError):
        validate_quad_order(2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_quad_order(-1)
    with pytest.raises(ValueError):
        gauss_legendre_1d(-2)
    with pytest.raises(ValueError, match="macro_mode"):
        get_quadrature("quad", 4, macro_mode="tri_bary")
    with pytest.raises(ValueError, match="macro_mode"):
        get_quadrature("triangle", 4, macro_mode="quad_diag")

    mesh = structured_rectangle_tri(2, 2)
    V = FunctionSpace(mesh, create_element("Argyris"))

    with pytest.raises(ValueError, match="quad_order must be >= 1"):
        assemble_matrix(V, PoissonForm(), quad_order=0)
    with pytest.raises(TypeError, match="quad_order must be an integer"):
        assemble_system(V, PoissonForm(), SourceLinearForm(1.0), quad_order=4.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="quad_order must be >= 1"):
        compute_errors(V, np.zeros(V.n_dofs), lambda x, y: np.zeros_like(x), quad_order=0)
    with pytest.raises(ValueError, match="quad_order must be >= 1"):
        compute_domain_measure(V, quad_order=0)

    # Under-integration emits a clear UserWarning instead of silently mis-integrating
    with pytest.warns(UserWarning, match="under-integrate"):
        assemble_matrix(V, PoissonForm(), quad_order=2)


def test_quadrature_order_auto_scales_for_curved_geometry():
    """Verify recommended_quad_order and compute_domain_measure automatically bump order on curved maps."""
    mesh = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap7 = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=7, tag="outer")
    el_p1 = create_element("P1")
    V7 = FunctionSpace(mesh, el_p1, geometry_map=gmap7)

    assert recommended_quad_order(el_p1, required_deriv=0, geometry_map=gmap7) >= 14
    # Default quad_order=None on compute_domain_measure must accurately integrate degree-7 curved disk area
    assert abs(compute_domain_measure(V7) - np.pi) < 1e-8


# ---------------------------------------------------------------------------
# 2. Curved boundary order & geometry-map correspondence checks
# ---------------------------------------------------------------------------


def test_curved_boundary_degree_and_companion_checks():
    """Verify exact curved boundary order checking on triangles and quads with companion hints."""
    m_tri = split_double_boundary_cells(gmsh_disk(1.0, 0.45), tag="outer")
    g3 = BernadouCurvedMap(m_tri, CircleBoundary(1.0), degree=3, tag="outer")
    g5 = BernadouCurvedMap(m_tri, CircleBoundary(1.0), degree=5, tag="outer")
    g7 = BernadouCurvedMap(m_tri, CircleBoundary(1.0), degree=7, tag="outer")

    # Curved triangle degree mismatches (all 6 curved triangles vs degrees 3, 5, 7)
    tri_expected = {
        "CurvedArgyrisP3": (3, {5: "CurvedArgyrisP5", 7: "degree=3"}),
        "CurvedArgyrisP5": (5, {3: "CurvedArgyrisP3", 7: "degree=5"}),
        "CurvedBellP3": (3, {5: "CurvedBellP5", 7: "degree=3"}),
        "CurvedBellP5": (5, {3: "CurvedBellP3", 7: "degree=5"}),
        "CurvedZenisekP5": (5, {3: "degree=5", 7: "CurvedZenisekP7"}),
        "CurvedZenisekP7": (7, {3: "degree=7", 5: "CurvedZenisekP5"}),
    }
    tri_maps = {3: g3, 5: g5, 7: g7}
    for el_name, (ok_deg, bad_map) in tri_expected.items():
        el = create_element(el_name)
        assert el.geo_degree == ok_deg
        assert FunctionSpace(m_tri, el, geometry_map=tri_maps[ok_deg]).n_dofs > 0
        for bad_deg, pattern in bad_map.items():
            with pytest.raises(ValueError, match=pattern):
                FunctionSpace(m_tri, el, geometry_map=tri_maps[bad_deg])
            with pytest.raises(ValueError, match=f"degree={ok_deg}"):
                el.transform_matrix(m_tri, np.array([0]), geometry_map=tri_maps[bad_deg])

    # Curved factory geo_degree type & value validation
    for family in ("CurvedArgyris", "CurvedBell", "CurvedZenisek"):
        with pytest.raises(TypeError, match="integer"):
            create_element(family, geo_degree=True)
        with pytest.raises(TypeError, match="integer"):
            create_element(family, geo_degree=5.0)
        with pytest.raises(ValueError, match="geo_degree"):
            create_element(family, geo_degree=4)
    assert create_element("CurvedArgyris", geo_degree=np.int64(5)).name == "CurvedArgyrisP5"
    assert create_element("CurvedZenisek", geo_degree=np.int64(7)).name == "CurvedZenisekP7"

    # Straight-only C1/C2 elements reject BernadouCurvedMap with curved companion hints
    with pytest.raises(ValueError, match="CurvedArgyrisP5"):
        FunctionSpace(m_tri, create_element("Argyris"), geometry_map=g5)
    with pytest.raises(ValueError, match="CurvedZenisekP7"):
        FunctionSpace(m_tri, create_element("Zenisek"), geometry_map=g7)
    with pytest.raises(ValueError, match="straight-edged"):
        FunctionSpace(m_tri, create_element("C2HCT"), geometry_map=g5)

    # Mismatched Mesh instance passed with BernadouCurvedMap
    m_tri2 = split_double_boundary_cells(gmsh_disk(1.0, 0.45), tag="outer")
    with pytest.raises(ValueError, match="different Mesh instance"):
        FunctionSpace(m_tri2, create_element("CurvedArgyrisP5"), geometry_map=g5)

    # BernadouCurvedMap constructor validation
    with pytest.raises(TypeError, match="integer"):
        BernadouCurvedMap(m_tri, CircleBoundary(1.0), degree=True, tag="outer")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="3, 5, or 7"):
        BernadouCurvedMap(m_tri, CircleBoundary(1.0), degree=4, tag="outer")

    # Curved quad checks
    m_quad = gmsh_disk(1.0, 0.45, to_quads=True)
    with pytest.raises(ValueError, match="only supported on triangular"):
        BernadouCurvedMap(m_quad, CircleBoundary(1.0), degree=7, tag="outer")

    gq3 = BernadouCurvedMap(m_quad, CircleBoundary(1.0), degree=3, tag="outer")
    gq5 = BernadouCurvedMap(m_quad, CircleBoundary(1.0), degree=5, tag="outer")

    # C1 curved quads accept both degree=3 and degree=5
    for el_name in ("CurvedCQ24", "CurvedCQ28", "CurvedBSQ3", "CurvedBSQ4", "CurvedBSQ5"):
        el = create_element(el_name)
        assert FunctionSpace(m_quad, el, geometry_map=gq3).n_dofs > 0
        assert FunctionSpace(m_quad, el, geometry_map=gq5).n_dofs > 0

    # C2 curved quads strictly require BernadouCurvedMap(degree=5) and reject degree=3
    for el_name in ("CurvedC2Q60", "CurvedC2Q72", "CurvedKVQ7", "CurvedKVQ9"):
        el = create_element(el_name)
        assert el.geo_degree == 5
        assert FunctionSpace(m_quad, el, geometry_map=gq5).n_dofs > 0
        with pytest.raises(ValueError, match="degree=5"):
            FunctionSpace(m_quad, el, geometry_map=gq3)
        with pytest.raises(ValueError, match="degree=5"):
            el.transform_matrix(m_quad, np.array([0]), geometry_map=gq3)

    # Straight quad companions reject BernadouCurvedMap in FunctionSpace and on curved cells in transform_matrix
    with pytest.raises(ValueError, match="CurvedKVQ9"):
        FunctionSpace(m_quad, create_element("KVQ9"), geometry_map=gq5)
    with pytest.raises(ValueError, match="CurvedKVQ7"):
        FunctionSpace(m_quad, create_element("KVQ7"), geometry_map=gq5)
    with pytest.raises(ValueError, match="FVSDiagonalMap"):
        FunctionSpace(m_quad, create_element("C2FVS"), geometry_map=gq5)
    cv_q = np.array([int(gq5.curved_cell_ids[0])], dtype=np.int64)
    st_q = np.array([int(gq5.straight_cell_ids[0])], dtype=np.int64)
    with pytest.raises(ValueError, match="CurvedCQ28"):
        create_element("CQ28").transform_matrix(m_quad, cv_q, geometry_map=gq5)
    assert create_element("CQ28").transform_matrix(m_quad, st_q, geometry_map=gq5).shape[0] == 1

    # Non-Bernadou curved maps (IsoparametricMap P2, CubicHermiteBoundaryMap) rejected on curved & straight C1/C2
    m_p2 = gmsh_disk(1.0, 0.5, order=2)
    iso_p2 = IsoparametricMap(create_element("P2"), use_geo_cells=True)
    ch_map = CubicHermiteBoundaryMap(boundary_tangent_fn=lambda p: np.stack([-p[:, 1], p[:, 0]], axis=1))
    for el_name in ("CurvedArgyrisP5", "CurvedBellP3", "CurvedZenisekP7"):
        el = create_element(el_name)
        with pytest.raises(ValueError, match="requires BernadouCurvedMap"):
            FunctionSpace(m_p2, el)  # default IsoparametricMap(P2)
        with pytest.raises(ValueError, match="requires BernadouCurvedMap"):
            FunctionSpace(m_tri, el, geometry_map=ch_map)
        with pytest.raises(ValueError, match="requires BernadouCurvedMap"):
            el.transform_matrix(m_p2, np.array([0]), geometry_map=iso_p2)
    for el_name in ("Argyris", "Zenisek", "HCT", "C2HCT", "Hermite"):
        with pytest.raises(ValueError, match="does not support curved"):
            FunctionSpace(m_p2, create_element(el_name))
        with pytest.raises(ValueError, match="does not support curved"):
            FunctionSpace(m_tri, create_element(el_name), geometry_map=ch_map)

    # General elements (P2, DG_P1, Morley) still accept high-order isoparametric maps
    for el_name in ("P2", "DG_P1", "Morley"):
        assert FunctionSpace(m_p2, create_element(el_name)).n_dofs > 0

    # Degenerate 180-degree double-boundary curved quad is rejected cleanly in BernadouCurvedMap.__init__
    m_ell_bad = gmsh_ellipse(rx=1.25, ry=0.85, mesh_size=0.45, to_quads=True)
    with pytest.raises(ValueError, match="Degenerate or inverted curved quad"):
        BernadouCurvedMap(m_ell_bad, EllipseBoundary(1.25, 0.85), degree=5, tag="outer")


def test_geometry_map_and_cartesian_rect_checks():
    """Verify FVSDiagonalMap, IsoparametricMap, and Cartesian-rectangle element checks in FunctionSpace."""
    m_tri = structured_rectangle_tri(2, 2)
    m_quad = structured_rectangle_quad(2, 2)
    pts = m_quad.points.copy()
    pts[4] += np.array([0.08, -0.06])
    from fem.mesh import Mesh

    m_skew = Mesh(pts, m_quad.cells.copy(), "quad", boundary_facets=m_quad.boundary_facets)

    # Cartesian-only elements fail immediately in FunctionSpace on skewed quads
    for name in ("BicubicHermite", "BiquinticHermite", "FBQ6"):
        with pytest.raises(ValueError, match="axis-aligned rectangular"):
            FunctionSpace(m_skew, create_element(name))

    # FVSDiagonalMap <-> quad_diag mismatch
    with pytest.raises(ValueError, match="FVSDiagonalMap"):
        FunctionSpace(m_quad, create_element("Q1"), geometry_map=FVSDiagonalMap())
    with pytest.raises(ValueError, match="FVSDiagonalMap"):
        FunctionSpace(
            m_quad, create_element("FVS"), geometry_map=IsoparametricMap(create_element("Q1"), use_geo_cells=False)
        )

    # IsoparametricMap(use_geo_cells=True) on linear mesh without geo_cells
    with pytest.raises(ValueError, match="mesh.geo_cells"):
        FunctionSpace(
            m_tri, create_element("P2"), geometry_map=IsoparametricMap(create_element("P2"), use_geo_cells=True)
        )

    # IsoparametricMap degree mismatch against curved P2 mesh
    m_p2 = gmsh_disk(1.0, 0.5, order=2)
    with pytest.raises(ValueError, match="geo_order=2"):
        FunctionSpace(
            m_p2, create_element("P3"), geometry_map=IsoparametricMap(create_element("P3"), use_geo_cells=True)
        )

    # IsoparametricMap degree < 1, use_geo_cells=False with degree > 1, and cell-type mismatch checks
    with pytest.raises(ValueError, match="degree >= 1"):
        IsoparametricMap(create_element("DG_P0"))
    with pytest.raises(ValueError, match="degree-1 geometry element"):
        IsoparametricMap(create_element("P2"), use_geo_cells=False)
    with pytest.raises(ValueError, match="cell type mismatch"):
        FunctionSpace(
            m_quad, create_element("Q1"), geometry_map=IsoparametricMap(create_element("P1"), use_geo_cells=False)
        )
    with pytest.raises(ValueError, match="triangular"):
        FunctionSpace(
            m_quad,
            create_element("Q1"),
            geometry_map=CubicHermiteBoundaryMap(boundary_tangent_fn=lambda p: np.stack([-p[:, 1], p[:, 0]], axis=1)),
        )

    # Consistent GeometryMap.degree across all built-in maps
    assert AffineMap().degree == 1
    assert FVSDiagonalMap().degree == 1
    assert IsoparametricMap(create_element("Q1"), use_geo_cells=False).degree == 1
    assert IsoparametricMap(create_element("P2"), use_geo_cells=True).degree == 2
    assert CubicHermiteBoundaryMap(boundary_tangent_fn=lambda p: p).degree == 3


# ---------------------------------------------------------------------------
# 3. Element <-> Form & BC correspondence checks
# ---------------------------------------------------------------------------


def test_element_form_correspondence_checks():
    """Verify assemble_matrix / assemble_system reject mathematically incompatible (element, form) pairs."""
    m_tri = structured_rectangle_tri(2, 2)
    m_quad = structured_rectangle_quad(2, 2)
    m_tet = structured_box_tet(1, 1, 1)

    # BiharmonicForm rejected on C0 / H1 / DG / 3D elements (including P2, P3, CR, Hermite, HermiteFull)
    for el_name in ("P1", "P2", "P3", "CR", "DG_P0", "DG_P1", "Hermite", "HermiteFull"):
        V = FunctionSpace(m_tri, create_element(el_name))
        with pytest.raises(ValueError, match="H2-compatible"):
            assemble_matrix(V, BiharmonicForm())
    for el_name in ("Q1", "DG_Q0", "DG_Q1"):
        V = FunctionSpace(m_quad, create_element(el_name))
        with pytest.raises(ValueError, match="H2-compatible"):
            assemble_matrix(V, BiharmonicForm())
    with pytest.raises(ValueError, match="2D mesh"):
        assemble_matrix(FunctionSpace(m_tet, create_element("P1_3D")), BiharmonicForm())

    # PoissonForm rejected on discontinuous elements (suggests DGPoissonRDGP0Form / DGPoissonSIPGForm)
    with pytest.raises(ValueError, match="DGPoissonRDGP0Form"):
        assemble_matrix(FunctionSpace(m_tri, create_element("DG_P0")), PoissonForm())
    with pytest.raises(ValueError, match="DGPoissonRDGP0Form"):
        assemble_matrix(FunctionSpace(m_quad, create_element("DG_Q0")), PoissonForm())
    with pytest.raises(ValueError, match="DGPoissonSIPGForm"):
        assemble_matrix(FunctionSpace(m_tri, create_element("DG_P1")), PoissonForm())
    with pytest.raises(ValueError, match="DGPoissonSIPGForm"):
        assemble_matrix(FunctionSpace(m_quad, create_element("DG_Q1")), PoissonForm())

    # MassForm IS valid on all DG elements, and PoissonForm IS valid on CR and Morley
    assert assemble_matrix(FunctionSpace(m_tri, create_element("DG_P0")), MassForm()).shape[0] == m_tri.n_cells
    assert assemble_matrix(FunctionSpace(m_quad, create_element("DG_Q1")), MassForm()).shape[0] == 4 * m_quad.n_cells
    assert assemble_matrix(FunctionSpace(m_tri, create_element("CR")), PoissonForm()).shape[0] > 0
    assert assemble_matrix(FunctionSpace(m_tri, create_element("Morley")), BiharmonicForm()).shape[0] > 0

    # DG form checks
    with pytest.raises(ValueError, match="DGPoissonRDGP0Form"):
        assemble_system(FunctionSpace(m_tri, create_element("DG_P0")), DGPoissonSIPGForm())
    with pytest.raises(ValueError, match="degree=0"):
        assemble_system(FunctionSpace(m_quad, create_element("DG_Q1")), DGPoissonRDGP0Form())
    with pytest.raises(ValueError, match="discontinuous or nonconforming"):
        assemble_system(FunctionSpace(m_tri, create_element("P1")), DGPoissonSIPGForm())
    with pytest.raises(ValueError, match="penalty"):
        DGPoissonSIPGForm(penalty=0.0)
    with pytest.raises(ValueError, match="penalty"):
        DGPoissonRDGP0Form(penalty=-5.0)
    # DGPoissonSIPGForm is BC-agnostic: rejects removed built-in BC kwargs and leaves constant kernel
    with pytest.raises(TypeError):
        DGPoissonSIPGForm(dirichlet_tags=("boundary",))  # type: ignore[call-arg]
    V_dg1 = FunctionSpace(m_tri, create_element("DG_P1"))
    A_dg_raw, b_dg_raw = assemble_system(V_dg1, DGPoissonSIPGForm())
    assert np.linalg.norm(A_dg_raw @ np.ones(V_dg1.n_dofs)) < 1e-11
    assert np.linalg.norm(b_dg_raw) == 0.0

    # DirichletBC(method="auto") selects Nitsche for Morley, while SimplySupportedBC preserves strong vertex 'u'
    V_mor = FunctionSpace(m_tri, create_element("Morley"))
    assert DirichletBC(V_mor, 0.0, method="auto")._is_weak
    assert not SimplySupportedBC(V_mor, 0.0)._is_weak


def test_bc_element_correspondence_checks():
    """Verify plate BCs and strong DirichletBC validate element compatibility and boundary tags early."""
    m_tri = structured_rectangle_tri(2, 2)
    V_p1 = FunctionSpace(m_tri, create_element("P1"))
    V_dg = FunctionSpace(m_tri, create_element("DG_P1"))
    V_arg = FunctionSpace(m_tri, create_element("Argyris"))

    # Strong / nodal DirichletBC rejected on discontinuous DG elements; auto selects Nitsche for DG_Q1
    with pytest.raises(ValueError, match="discontinuous"):
        DirichletBC(V_dg, 0.0, method="strong")
    with pytest.raises(ValueError, match="discontinuous"):
        DirichletBC(V_dg, 0.0, method="nodal")
    V_dgq1 = FunctionSpace(structured_rectangle_quad(2, 2), create_element("DG_Q1"))
    with pytest.raises(ValueError, match="discontinuous"):
        DirichletBC(V_dgq1, 0.0, method="strong")
    assert DirichletBC(V_dgq1, 0.0, method="auto")._is_weak

    # 4th-order plate BCs rejected on C0 / DG elements
    for bc_cls in (ClampedBC, SimplySupportedBC, BendingMomentBC, NitscheNormalSlopeBC, PlateRobinBC):
        with pytest.raises(ValueError, match="H2-compatible"):
            bc_cls(V_p1)
        with pytest.raises(ValueError, match="H2-compatible"):
            bc_cls(V_dg)

    # Unknown boundary tag rejected in constructor
    with pytest.raises(KeyError, match="missing_tag"):
        DirichletBC(V_p1, 0.0, tag="missing_tag")
    with pytest.raises(KeyError, match="missing_tag"):
        ClampedBC(V_arg, 0.0, tag="missing_tag")


# ---------------------------------------------------------------------------
# 4. Solver & postprocessing error handling
# ---------------------------------------------------------------------------


def test_solver_and_postprocessing_error_handling():
    """Verify clear errors for malformed linear systems, singular solves, eigenproblems, and evaluation vectors."""
    A_rect = csc_matrix(np.ones((3, 4)))
    with pytest.raises(ValueError, match="square"):
        solve_linear(A_rect, np.ones(3))
    with pytest.raises(ValueError, match="RHS vector b"):
        solve_linear(csc_matrix(np.eye(3)), np.ones(4))
    with pytest.raises(ValueError, match="NaN or Inf"):
        solve_linear(csc_matrix(np.eye(3)), np.array([1.0, np.nan, 0.0]))
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solve_linear(csc_matrix(np.zeros((3, 3))), np.ones(3), backend="scipy")
    with pytest.raises((np.linalg.LinAlgError, ValueError), match="singular"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solve_linear(csc_matrix(np.zeros((3, 3))), np.ones(3))

    with pytest.raises(ValueError, match="square matching"):
        solve_eigenproblem(csc_matrix(np.eye(3)), csc_matrix(np.eye(4)), k=1)
    with pytest.raises(ValueError, match="k >= 1"):
        solve_eigenproblem(csc_matrix(np.eye(3)), csc_matrix(np.eye(3)), k=0)
    with pytest.raises(ValueError, match="only 3 free DOFs"):
        solve_eigenproblem(csc_matrix(np.eye(3)), csc_matrix(np.eye(3)), k=5)

    mesh = structured_rectangle_tri(2, 2)
    V = FunctionSpace(mesh, create_element("P1"))
    with pytest.raises(ValueError, match="1D DOF vector"):
        evaluate_solution(V, np.zeros(V.n_dofs + 1), np.array([[0.25, 0.25]]))
    with pytest.raises(ValueError, match="max_deriv"):
        evaluate_solution(V, np.zeros(V.n_dofs), np.array([[0.25, 0.25]]), max_deriv=4)
    with pytest.raises(ValueError, match="1D DOF vector"):
        evaluate_at_points(V, np.zeros(2), np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError, match="1D DOF vector"):
        compute_errors(V, np.zeros(2), lambda x, y: np.zeros_like(x))

    # Preconditioning, static condensation, and iterative refinement argument checks
    I3 = csc_matrix(np.eye(3))
    with pytest.raises(ValueError, match="Unknown preconditioner"):
        precondition_system(I3, np.ones(3), preconditioner="bogus")
    with pytest.raises(ValueError, match="static_condensation=True requires"):
        solve_linear(I3, np.ones(3), static_condensation=True)
    for bad_ref in (-1, True, "bad"):
        with pytest.raises(ValueError, match="refine_steps"):
            solve_linear(I3, np.ones(3), refine_steps=bad_ref)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Block-Cholesky / Ruiz preconditioning, static condensation & refinement
# ---------------------------------------------------------------------------


def test_block_cholesky_preconditioning_curved_c2_biharmonic():
    """Verify block-Cholesky collapses curved C2 Biharmonic condition number by ~10^11x."""
    mesh = gmsh_disk(1.0, 0.45, to_quads=True)
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=5, tag="outer")
    V = FunctionSpace(mesh, create_element("CurvedC2Q60"), geometry_map=gmap)
    bc = ClampedBC(V)
    A_raw, b_raw = assemble_system(V, BiharmonicForm(), SourceLinearForm(lambda x, y: np.full_like(x, 64.0)))
    A, b = bc.apply(A_raw, b_raw)

    cond_raw = np.linalg.cond(A.toarray())
    A_jac, _, _ = precondition_system(A, b, preconditioner="jacobi")
    cond_jac = np.linalg.cond(A_jac.toarray())
    A_blk_auto, _, _ = precondition_system(A, b, preconditioner="block_cholesky")
    cond_blk_auto = np.linalg.cond(A_blk_auto.toarray())
    A_blk_sp, _, _ = precondition_system(A, b, preconditioner="block_cholesky", space=V)
    cond_blk_sp = np.linalg.cond(A_blk_sp.toarray())
    A_auto, _, _ = precondition_system(A, b, preconditioner="auto")
    cond_auto = np.linalg.cond(A_auto.toarray())

    assert cond_raw > 1e12
    assert cond_jac > 1e7
    assert cond_blk_auto < 2e3
    assert cond_blk_sp < 2e3
    assert cond_auto < 2e3

    u_exact = lambda x, y: (1.0 - x**2 - y**2) ** 2
    for backend in ("auto", "scipy", "dense"):
        u = solve_linear(A, b, backend=backend, preconditioner="block_cholesky", refine_steps="auto")
        errs = compute_errors(V, bc.recover(u), u_exact)
        assert errs["L2"] < 1e-6


def test_static_condensation_and_block_preconditioning():
    """Verify exact Schur static condensation shrinks DOFs, improves conditioning, and preserves accuracy."""
    # Curved C2 KVQ9 macro-like high-order quad with cell-interior DOFs
    mesh = gmsh_disk(1.0, 0.45, to_quads=True)
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=5, tag="outer")
    V = FunctionSpace(mesh, create_element("CurvedKVQ9"), geometry_map=gmap)
    bc = ClampedBC(V)
    A_raw, b_raw = assemble_system(V, BiharmonicForm(), SourceLinearForm(lambda x, y: np.full_like(x, 64.0)))
    A, b = bc.apply(A_raw, b_raw)

    A_cond, b_cond, _ = static_condense_system(A, b, V)
    assert A_cond.shape[0] < A.shape[0]

    A_cp, _, _ = precondition_system(A_cond, b_cond, preconditioner="block_cholesky")
    assert np.linalg.cond(A.toarray()) > 1e14
    assert np.linalg.cond(A_cp.toarray()) < 2e3

    u_ref = solve_linear(A, b, preconditioner="block_cholesky", space=V)
    u_sc = solve_linear(A, b, preconditioner="block_cholesky", space=V, static_condensation=True)
    u_sc_dense = solve_linear(A, b, backend="dense", preconditioner="block_cholesky", space=V, static_condensation=True)
    assert np.linalg.norm(u_sc - u_sc_dense) / np.linalg.norm(u_sc_dense) < 1e-10
    assert np.linalg.norm(u_sc - u_ref) / np.linalg.norm(u_ref) < 1e-6

    u_exact = lambda x, y: (1.0 - x**2 - y**2) ** 2
    assert compute_errors(V, bc.recover(u_sc), u_exact)["L2"] < 1e-6
    assert (
        abs(compute_errors(V, bc.recover(u_sc), u_exact)["L2"] - compute_errors(V, bc.recover(u_ref), u_exact)["L2"])
        < 1e-11
    )

    # Straight C2FVS macro-quad with cell-interior DOFs
    m_rect = structured_rectangle_quad(3, 3)
    Vf = FunctionSpace(m_rect, create_element("C2FVS"))
    bc_f = ClampedBC(Vf)
    u_sq = lambda x, y: (x * (1.0 - x) * y * (1.0 - y)) ** 2
    f_sq = lambda x, y: (
        24.0 * (y * (1.0 - y)) ** 2
        + 24.0 * (x * (1.0 - x)) ** 2
        + 8.0 * (6.0 * x**2 - 6.0 * x + 1.0) * (6.0 * y**2 - 6.0 * y + 1.0)
    )
    Af_raw, bf_raw = assemble_system(Vf, BiharmonicForm(), SourceLinearForm(f_sq))
    Af, bf = bc_f.apply(Af_raw, bf_raw)
    uf_ref = solve_linear(Af, bf, preconditioner="block_cholesky")
    uf_sc = solve_linear(Af, bf, preconditioner="block_cholesky", space=Vf, static_condensation=True)
    assert np.linalg.norm(uf_sc - uf_ref) / np.linalg.norm(uf_ref) < 1e-11
    assert compute_errors(Vf, bc_f.recover(uf_sc), u_sq)["L2"] < 1e-9

    # Spaces without interior DOFs (P1) or discontinuous spaces (DG_P1) pass through unchanged
    m_tri = structured_rectangle_tri(2, 2)
    for name in ("P1", "DG_P1"):
        V_nc = FunctionSpace(m_tri, create_element(name))
        M_nc = assemble_matrix(V_nc, MassForm())
        b_nc = np.ones(V_nc.n_dofs)
        A_out, _, rec = static_condense_system(M_nc, b_nc, V_nc)
        assert A_out.shape == M_nc.shape
        assert np.array_equal(rec(b_nc), b_nc)


def test_ruiz_and_block_preconditioning_unsymmetric_and_saddle_point():
    """Verify Ruiz equilibration and block-Cholesky handle unsymmetric Nitsche and saddle-point Lagrange BCs."""
    m_tri = structured_rectangle_tri(4, 4)
    V = FunctionSpace(m_tri, create_element("P2"))
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    f_ex = lambda x, y: 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(f_ex))

    for method in ("nitsche_unsymmetric", "lagrange"):
        bc = DirichletBC(V, 0.0, method=method)
        A_bc, b_bc = bc.apply(A, b)
        u_base = bc.recover(solve_linear(A_bc, b_bc))
        for pre in ("ruiz", "block_cholesky", "auto"):
            u = solve_linear(A_bc, b_bc, preconditioner=pre)
            rel_res = np.linalg.norm(A_bc @ u - b_bc) / np.linalg.norm(b_bc)
            assert rel_res < 1e-13
            u_primal = bc.recover(u)
            assert np.linalg.norm(u_primal - u_base) / np.linalg.norm(u_base) < 1e-12
            assert compute_errors(V, u_primal, u_ex)["L2"] < 1e-2


def test_iterative_refinement_improves_ill_conditioned_solve():
    """Verify iterative refinement reduces residual/error on an ill-conditioned system."""
    n = 8
    # Scaled Hilbert SPD matrix with condition number ~1e14
    i = np.arange(1, n + 1, dtype=np.float64)
    H = 1.0 / (i[:, None] + i[None, :] - 1.0)
    scale = 10.0 ** np.linspace(0.0, 2.0, n)
    A = csc_matrix((scale[:, None] * H) * scale[None, :])
    x_true = np.linspace(1.0, -1.0, n)
    b = A @ x_true

    for backend in ("scipy", "dense"):
        x0 = solve_linear(A, b, backend=backend, preconditioner=None, refine_steps=0)
        x_ref = solve_linear(A, b, backend=backend, preconditioner=None, refine_steps=3)
        res0 = np.linalg.norm(A @ x0 - b) / np.linalg.norm(b)
        res_ref = np.linalg.norm(A @ x_ref - b) / np.linalg.norm(b)
        assert res_ref <= res0 + 1e-16
        assert np.linalg.norm(x_ref - x_true) / np.linalg.norm(x_true) < 1e-4


def test_block_cholesky_precondition_edge_cases_and_large_matrix_scaling():
    """Verify O(nnz) vectorized block-Cholesky handles fallbacks, duplicates, many sizes, and large matrices."""
    import time

    from fem.solvers.linear import _block_cholesky_precondition

    rng = np.random.default_rng(123)

    # 1. Mixed SPD + negative-diag + positive-diag indefinite + zero + size-1 blocks across >64 chunk boundary
    n_blk, m = 140, 3
    n_sym = n_blk * m + 2
    rows, cols, vals = [], [], []
    blocks = []
    for bid in range(n_blk):
        idx = np.arange(bid * m, (bid + 1) * m, dtype=np.int64)
        blocks.append(idx)
        if bid == 10:
            B = np.array([[1.0, 5.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 2.0]])  # positive diag, indefinite
        elif bid == 95:
            B = -np.diag([2.0, 3.0, 4.0]) + 0.1 * np.ones((m, m))  # negative definite
        elif bid == 120:
            B = np.zeros((m, m))  # zero block
        else:
            X = rng.standard_normal((m, m))
            B = X @ X.T + 4.0 * np.eye(m)
        rr, cc = np.meshgrid(idx, idx, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(B.ravel())
    # Size-1 nonzero and size-1 zero blocks
    rows.append(np.array([n_blk * m]))
    cols.append(np.array([n_blk * m]))
    vals.append(np.array([9.0]))
    blocks.extend([np.array([n_blk * m]), np.array([n_blk * m + 1])])
    A_sym = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_sym, n_sym))
    b_sym = rng.standard_normal(n_sym)
    A_pre, b_pre, rec = _block_cholesky_precondition(A_sym, b_sym, blocks)
    # Verify exact congruence u^T A_pre v == rec(u)^T A rec(v) and u^T b_pre == rec(u)^T b
    u_r, v_r = rng.standard_normal(n_sym), rng.standard_normal(n_sym)
    assert np.isclose(u_r @ (A_pre @ v_r), rec(u_r) @ (A_sym @ rec(v_r)), rtol=1e-12, atol=1e-12)
    assert np.isclose(u_r @ b_pre, rec(u_r) @ b_sym, rtol=1e-12, atol=1e-12)
    # SPD blocks whitened to identity; nonzero size-1 block whitened to 1.0
    assert np.allclose(A_pre[:m, :m].toarray(), np.eye(m), atol=1e-12)
    assert np.isclose(A_pre[n_blk * m, n_blk * m], 1.0, atol=1e-12)

    # 2. Unsymmetric mixed regular + rank-1 singular + zero + size-1 blocks (SVD fallback)
    n_u = 11
    A_u_dense = 0.05 * rng.standard_normal((n_u, n_u))
    A_u_dense[0:3, 0:3] = rng.standard_normal((3, 3)) + 5.0 * np.eye(3)
    v_rk = np.array([1.0, 2.0, 3.0])
    A_u_dense[3:6, 3:6] = np.outer(v_rk, v_rk)
    A_u_dense[6:9, 6:9] = 0.0
    A_u_dense[9, 9] = -4.0
    A_u_dense[10, 10] = 0.0
    A_u = csc_matrix(A_u_dense)
    b_u = rng.standard_normal(n_u)
    u_blocks = [np.arange(0, 3), np.arange(3, 6), np.arange(6, 9), np.array([9]), np.array([10])]
    A_upre, b_upre, rec_u = _block_cholesky_precondition(A_u, b_u, u_blocks)
    assert np.allclose(A_upre[0:3, 0:3].toarray(), np.eye(3), atol=1e-12)
    assert np.isclose(A_upre[9, 9], 1.0, atol=1e-12)
    assert np.all(np.isfinite(A_upre.data)) and np.all(np.isfinite(b_upre))
    assert np.array_equal(rec_u(b_u), b_u)

    # 3. Non-canonical CSC with duplicate entries (caller matrix must remain unmodified) & >8 distinct block sizes
    A_dup = csc_matrix(
        (np.array([2.0, 3.0, 0.5, 0.5, 4.0, 1.0, 8.0]), np.array([0, 0, 1, 0, 1, 1, 2]), np.array([0, 3, 6, 7])),
        shape=(3, 3),
    )
    assert not A_dup.has_canonical_format
    A_dup_pre, b_dup_pre, rec_dup = _block_cholesky_precondition(
        A_dup, np.array([1.0, 2.0, 3.0]), [np.array([0, 1]), np.array([2])]
    )
    assert not A_dup.has_canonical_format
    assert np.allclose(A_dup_pre.toarray(), np.eye(3), atol=1e-12)
    x_dup = rec_dup(np.linalg.solve(A_dup_pre.toarray(), b_dup_pre))
    assert np.allclose(A_dup @ x_dup, np.array([1.0, 2.0, 3.0]), atol=1e-12)

    many_blocks = []
    cur = 0
    for s in range(2, 13):  # 11 distinct block sizes -> exercises sorted-slice path
        many_blocks.append(np.arange(cur, cur + s, dtype=np.int64))
        cur += s
    M_many = 0.05 * rng.standard_normal((cur, cur))
    A_many = csc_matrix(M_many @ M_many.T + 20.0 * np.eye(cur))
    A_many_pre, _, _ = _block_cholesky_precondition(A_many, rng.standard_normal(cur), many_blocks)
    assert np.allclose(A_many_pre.diagonal(), 1.0, atol=1e-12)

    # 4. Large sparse SPD matrix scaling check (n=24,000, 2,000 blocks of size 12, nnz > 1.3M)
    n_lg_blk, m_lg = 2000, 12
    n_lg = n_lg_blk * m_lg
    idx_all = np.arange(n_lg, dtype=np.int64).reshape(n_lg_blk, m_lg)
    lg_blocks = [idx_all[b] for b in range(n_lg_blk)]
    M_b = rng.standard_normal((n_lg_blk, m_lg, m_lg))
    B_diag = np.matmul(M_b, np.swapaxes(M_b, -1, -2)) + 2.0 * m_lg * np.eye(m_lg)[None, :, :]
    rr_d = np.broadcast_to(idx_all[:, :, None], (n_lg_blk, m_lg, m_lg)).ravel()
    cc_d = np.broadcast_to(idx_all[:, None, :], (n_lg_blk, m_lg, m_lg)).ravel()
    # Add nearest-neighbor block coupling (1D chain + 2D stride)
    side = int(np.sqrt(n_lg_blk))
    r_parts, c_parts, v_parts = [rr_d], [cc_d], [B_diag.ravel()]
    for off in (1, side):
        n_pairs = n_lg_blk - off
        C_off = 0.05 * rng.standard_normal((n_pairs, m_lg, m_lg))
        ri = np.broadcast_to(idx_all[:n_pairs, :, None], (n_pairs, m_lg, m_lg)).ravel()
        cj = np.broadcast_to(idx_all[off:, None, :], (n_pairs, m_lg, m_lg)).ravel()
        cv = C_off.ravel()
        r_parts.extend([ri, cj])
        c_parts.extend([cj, ri])
        v_parts.extend([cv, cv])
    A_lg = csc_matrix((np.concatenate(v_parts), (np.concatenate(r_parts), np.concatenate(c_parts))), shape=(n_lg, n_lg))
    b_lg = rng.standard_normal(n_lg)

    t0 = time.perf_counter()
    A_lg_pre, b_lg_pre, rec_lg = _block_cholesky_precondition(A_lg, b_lg, lg_blocks)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"_block_cholesky_precondition took {elapsed:.2f}s on n={n_lg} (expected O(nnz) < 2s)"
    assert np.allclose(A_lg_pre.diagonal(), 1.0, atol=1e-11)
    u_lg, v_lg = rng.standard_normal(n_lg), rng.standard_normal(n_lg)
    assert np.isclose(u_lg @ (A_lg_pre @ v_lg), rec_lg(u_lg) @ (A_lg @ rec_lg(v_lg)), rtol=1e-11, atol=1e-11)
    assert np.isclose(u_lg @ b_lg_pre, rec_lg(u_lg) @ b_lg, rtol=1e-11, atol=1e-11)


def test_high_order_mesh_ignored_geometry_warnings():
    """Warn when BernadouCurvedMap or other primary-corner maps ignore high-order `mesh.geo_cells`."""
    m_q2 = gmsh_disk(transfinite_n=4, transfinite_radial_n=4, order=2, to_quads=True)
    m_q1 = gmsh_disk(transfinite_n=4, transfinite_radial_n=4, order=1, to_quads=True)
    m_t2 = gmsh_disk(1.0, 0.5, order=2, to_quads=False)

    # 1. BernadouCurvedMap on order=2 quad mesh warns once at construction and does not duplicate in FunctionSpace
    with pytest.warns(UserWarning, match="geo_order=2"):
        gmap_q2 = BernadouCurvedMap(m_q2, CircleBoundary(1.0), degree=3, tag="boundary")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        V_q2_bern = FunctionSpace(m_q2, create_element("DG_Q1"), geometry_map=gmap_q2)
    assert V_q2_bern.n_dofs > 0
    assert len(caught) == 0

    # 2. Non-Bernadou maps ignoring geo_cells warn in FunctionSpace
    with pytest.warns(UserWarning, match="geo_order=2"):
        FunctionSpace(m_t2, create_element("P2"), geometry_map=AffineMap())
    with pytest.warns(UserWarning, match="geo_order=2"):
        FunctionSpace(
            m_q2, create_element("DG_Q1"), geometry_map=IsoparametricMap(create_element("Q1"), use_geo_cells=False)
        )
    with pytest.warns(UserWarning, match="geo_order=2"):
        FunctionSpace(m_q2, create_element("FVS"), geometry_map=FVSDiagonalMap())

    # 3. Clean pairings emit zero warnings: order=1 + BernadouCurvedMap, and order=2 + default IsoparametricMap
    with warnings.catch_warnings(record=True) as caught_clean:
        warnings.simplefilter("always")
        gmap_q1 = BernadouCurvedMap(m_q1, CircleBoundary(1.0), degree=3, tag="boundary")
        FunctionSpace(m_q1, create_element("DG_Q1"), geometry_map=gmap_q1)
        FunctionSpace(m_q2, create_element("DG_Q1"))
        FunctionSpace(m_t2, create_element("P2"))
    assert len(caught_clean) == 0
