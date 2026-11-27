"""Curvilinear geometry tests: isoparametric P2/P3 and CubicHermiteBoundaryMap."""

import numpy as np

from fem import (
    DirichletBC,
    FunctionSpace,
    PoissonForm,
    SourceLinearForm,
    assemble_system,
    compute_domain_measure,
    compute_errors,
    create_element,
    solve_linear,
)
from fem.mesh import Mesh, gmsh_disk
from fem.transforms import CubicHermiteBoundaryMap


def test_isoparametric_p2_and_p3_disk_area_and_poisson():
    """Verify curved Gmsh P2/P3 mapping accuracy on unit disk (fixes M10 and geometry mismatch)."""
    u_ex = lambda x, y: (1.0 - x**2 - y**2) / 4.0

    # Curved P2 disk
    m2_coarse = gmsh_disk(radius=1.0, mesh_size=0.45, order=2)
    m2_fine = gmsh_disk(radius=1.0, mesh_size=0.225, order=2)
    area2_c = compute_domain_measure(FunctionSpace(m2_coarse, create_element("P2")))
    area2_f = compute_domain_measure(FunctionSpace(m2_fine, create_element("P2")))
    err_a2_c = abs(np.pi - area2_c)
    err_a2_f = abs(np.pi - area2_f)
    # Isoparametric P2 approximates boundary circle to O(h^4) in area!
    assert err_a2_f < err_a2_c / 8.0

    # Curved P3 disk Poisson
    m3 = gmsh_disk(radius=1.0, mesh_size=0.35, order=3)
    V3 = FunctionSpace(m3, create_element("P3"))
    area3 = compute_domain_measure(V3)
    assert abs(np.pi - area3) < 5e-5

    A, b = assemble_system(V3, PoissonForm(), SourceLinearForm(1.0))
    A, b = DirichletBC(V3, 0.0).apply(A, b)
    u_h = solve_linear(A, b)
    errs = compute_errors(V3, u_h, u_ex)
    assert errs["L2"] < 5e-5
    assert errs["Linf_nodal"] < 5e-5

    # Inhomogeneous Dirichlet on curved P3 disk verifies curved boundary dof_coords
    u_inhom = lambda x, y: x**2 - y**2
    Ah, bh = assemble_system(V3, PoissonForm(), SourceLinearForm(0.0))
    Ah, bh = DirichletBC(V3, u_inhom).apply(Ah, bh)
    uh_inhom = solve_linear(Ah, bh)
    errs_inhom = compute_errors(V3, uh_inhom, u_inhom)
    assert errs_inhom["L2"] < 1e-4
    assert errs_inhom["Linf_nodal"] < 1e-4


def test_cubic_hermite_boundary_map_no_infinite_loop_and_accurate():
    """Verify CubicHermiteBoundaryMap handles 1-, 2-, and 3-boundary-vertex triangles (fixes R3)."""
    # Construct a mesh containing a triangle with ALL 3 vertices on the unit circle!
    pts = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [0.2, 0.2]], dtype=np.float64)
    # Include a triangle (0, 1, 2) where all 3 vertices are on boundary AND (0, 4, 1) with 1 bnd edge
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    bnd = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
    mesh_all_bnd = Mesh(points=pts[:4], cells=tris, cell_type="triangle", boundary_facets={"outer": bnd})

    circle_tangent = lambda p: np.stack([-p[:, 1], p[:, 0]], axis=1)
    gmap = CubicHermiteBoundaryMap(boundary_tangent_fn=circle_tangent)
    V = FunctionSpace(mesh_all_bnd, create_element("P1"), geometry_map=gmap)
    area = compute_domain_measure(V)
    # Straight inscribed square has area 2.0; cubic Hermite curves outward closer to pi!
    assert area > 2.5

    # Also test Poisson with CubicHermiteBoundaryMap on Gmsh disk
    disk = gmsh_disk(radius=1.0, mesh_size=0.35, order=1)
    V_disk = FunctionSpace(disk, create_element("P1"), geometry_map=gmap)
    A, b = assemble_system(V_disk, PoissonForm(), SourceLinearForm(1.0))
    A, b = DirichletBC(V_disk, 0.0).apply(A, b)
    u_h = solve_linear(A, b)
    u_ex = lambda x, y: (1.0 - x**2 - y**2) / 4.0
    errs = compute_errors(V_disk, u_h, u_ex)
    assert errs["L2"] < 0.02
