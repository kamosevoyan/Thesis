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
    solve_eigenproblem,
    solve_linear,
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
from fem.transforms.geometry import AffineMap, IsoparametricMap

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

    # Curved triangle degree mismatches
    with pytest.raises(ValueError, match="CurvedArgyrisP5"):
        FunctionSpace(m_tri, create_element("CurvedArgyrisP3"), geometry_map=g5)
    with pytest.raises(ValueError, match="CurvedArgyrisP3"):
        FunctionSpace(m_tri, create_element("CurvedArgyrisP5"), geometry_map=g3)
    with pytest.raises(ValueError, match="CurvedBellP5"):
        FunctionSpace(m_tri, create_element("CurvedBellP3"), geometry_map=g5)
    with pytest.raises(ValueError, match="CurvedZenisekP7"):
        FunctionSpace(m_tri, create_element("CurvedZenisekP5"), geometry_map=g7)
    with pytest.raises(ValueError, match="CurvedZenisekP5"):
        FunctionSpace(m_tri, create_element("CurvedZenisekP7"), geometry_map=g5)

    # Direct transform_matrix call also checks geometry degree mismatch
    with pytest.raises(ValueError, match="degree=5"):
        create_element("CurvedArgyrisP5").transform_matrix(m_tri, np.array([0]), geometry_map=g3)
    with pytest.raises(ValueError, match="degree=7"):
        create_element("CurvedZenisekP7").transform_matrix(m_tri, np.array([0]), geometry_map=g5)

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

    gq5 = BernadouCurvedMap(m_quad, CircleBoundary(1.0), degree=5, tag="outer")
    with pytest.raises(ValueError, match="CurvedKVQ9"):
        FunctionSpace(m_quad, create_element("KVQ9"), geometry_map=gq5)
    with pytest.raises(ValueError, match="CurvedKVQ7"):
        FunctionSpace(m_quad, create_element("KVQ7"), geometry_map=gq5)
    with pytest.raises(ValueError, match="FVSDiagonalMap"):
        FunctionSpace(m_quad, create_element("C2FVS"), geometry_map=gq5)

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
    for el_name in ("Q1", "DG_Q0"):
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

    # MassForm IS valid on all DG elements, and PoissonForm IS valid on CR and Morley
    assert assemble_matrix(FunctionSpace(m_tri, create_element("DG_P0")), MassForm()).shape[0] == m_tri.n_cells
    assert assemble_matrix(FunctionSpace(m_tri, create_element("CR")), PoissonForm()).shape[0] > 0
    assert assemble_matrix(FunctionSpace(m_tri, create_element("Morley")), BiharmonicForm()).shape[0] > 0

    # DG form checks
    with pytest.raises(ValueError, match="DGPoissonRDGP0Form"):
        assemble_system(FunctionSpace(m_tri, create_element("DG_P0")), DGPoissonSIPGForm())
    with pytest.raises(ValueError, match="discontinuous or nonconforming"):
        assemble_system(FunctionSpace(m_tri, create_element("P1")), DGPoissonSIPGForm())
    with pytest.raises(ValueError, match="penalty"):
        DGPoissonSIPGForm(penalty=0.0)
    with pytest.raises(ValueError, match="penalty"):
        DGPoissonRDGP0Form(penalty=-5.0)
    with pytest.raises(KeyError, match="no_such_tag"):
        assemble_system(
            FunctionSpace(m_tri, create_element("DG_P1")), DGPoissonSIPGForm(dirichlet_tags=("no_such_tag",))
        )


def test_bc_element_correspondence_checks():
    """Verify plate BCs and strong DirichletBC validate element compatibility and boundary tags early."""
    m_tri = structured_rectangle_tri(2, 2)
    V_p1 = FunctionSpace(m_tri, create_element("P1"))
    V_dg = FunctionSpace(m_tri, create_element("DG_P1"))
    V_arg = FunctionSpace(m_tri, create_element("Argyris"))

    # Strong / nodal DirichletBC rejected on discontinuous DG elements
    with pytest.raises(ValueError, match="discontinuous"):
        DirichletBC(V_dg, 0.0, method="strong")
    with pytest.raises(ValueError, match="discontinuous"):
        DirichletBC(V_dg, 0.0, method="nodal")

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
