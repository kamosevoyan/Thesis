"""Tests for CurveSourceLinearForm (line segments, polylines, parametric curves, tagged edges, 2D & 3D)."""

from __future__ import annotations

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
    EllipseBoundary,
    FunctionSpace,
    NeumannLinearForm,
    ParametricBoundary,
    PoissonForm,
    SourceLinearForm,
    assemble_system,
    assemble_vector,
    compute_errors,
    create_element,
    evaluate_at_points,
    solve_linear,
)
from fem.mesh import (
    gmsh_disk,
    gmsh_disk_quad,
    gmsh_ellipse,
    gmsh_rectangle,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)


def _nodal_vector(V: FunctionSpace, fn) -> np.ndarray:
    """Build exact DOF vector for scalar Lagrange/DG-Lagrange elements."""
    pts = V.dof_coords
    if pts.shape[1] == 2:
        return np.asarray(fn(pts[:, 0], pts[:, 1]), dtype=np.float64)
    return np.asarray(fn(pts[:, 0], pts[:, 1], pts[:, 2]), dtype=np.float64)


def _interp_c1_dofs(V: FunctionSpace, u_fn, grad_fn, hess_fn) -> np.ndarray:
    """Build exact global DOF vector for Argyris / BSQ5 / FVS elements."""
    u = np.zeros(V.n_dofs, dtype=np.float64)
    for d in range(V.n_dofs):
        dt = V.dof_types[d]
        x, y = float(V.dof_coords[d, 0]), float(V.dof_coords[d, 1])
        if dt == "u" or dt.startswith("u_"):
            u[d] = float(u_fn(x, y))
        elif dt == "ux":
            u[d] = float(grad_fn(x, y)[0])
        elif dt == "uy":
            u[d] = float(grad_fn(x, y)[1])
        elif dt == "uxx":
            u[d] = float(hess_fn(x, y)[0])
        elif dt == "uxy":
            u[d] = float(hess_fn(x, y)[1])
        elif dt == "uyy":
            u[d] = float(hess_fn(x, y)[2])
        elif dt.startswith("dn"):
            eid = int(V.dof_entity_id[d])
            n = V.mesh.edge_normals[eid]
            g = grad_fn(x, y)
            u[d] = float(n[0] * g[0] + n[1] * g[1])
        else:
            raise AssertionError(f"Unexpected DOF type {dt}")
    return u


# ---------------------------------------------------------------------------
# 1. Exact integration along oblique segments, collinear edges, and polylines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mesh_fn,el_name",
    [
        (lambda: structured_rectangle_tri(4, 4), "P3"),
        (lambda: structured_rectangle_tri(3, 3), "Argyris"),
        (lambda: structured_rectangle_tri(3, 3), "HCT"),
        (lambda: structured_rectangle_quad(4, 4), "Q1"),
        (lambda: structured_rectangle_quad(3, 3), "FVS"),
        (lambda: structured_rectangle_quad(3, 3), "BSQ5"),
    ],
)
def test_exact_oblique_segment_and_collinear_edge_integration(mesh_fn, el_name):
    """Exact cell-boundary splitting integrates polynomials to machine precision on triangles, quads, and macros."""
    mesh = mesh_fn()
    V = FunctionSpace(mesh, create_element(el_name))

    # Choose polynomial strictly inside V: bilinear for Q1, cubic for HCT/FVS/P3/Argyris/BSQ5
    if el_name == "Q1":
        u_fn = lambda x, y: 1.5 - 2.0 * x + 0.7 * y + 1.2 * x * y
        g_fn = lambda x, y: 1.0 + 0.5 * x - 0.3 * y
    else:
        u_fn = lambda x, y: 1.0 + 2.0 * x - 1.5 * y + 0.8 * x**2 - 0.6 * x * y + 0.4 * y**2 + 0.3 * x**2 * y
        g_fn = lambda x, y: 1.0 + 0.4 * x * y

    if el_name in ("P3", "Q1"):
        u_vec = _nodal_vector(V, u_fn)
    else:
        grad_fn = lambda x, y: (2.0 + 1.6 * x - 0.6 * y + 0.6 * x * y, -1.5 - 0.6 * x + 0.8 * y + 0.3 * x**2)
        hess_fn = lambda x, y: (1.6 + 0.6 * y, -0.6 + 0.6 * x, 0.8)
        u_vec = _interp_c1_dofs(V, u_fn, grad_fn, hess_fn)

    # Oblique interior segment crossing many elements & macro subcells
    p0 = np.array([0.13, 0.21])
    p1 = np.array([0.87, 0.79])
    lf = CurveSourceLinearForm.from_segment(p0, p1, g=g_fn)
    b = assemble_vector(V, lf)

    # Exact integral via high-order 1D Gauss-Legendre on [0, 1]
    from fem.reference.quadrature import gauss_legendre_1d

    q = gauss_legendre_1d(20)
    pts_ex = p0[None, :] + q.points[:, 0:1] * (p1 - p0)[None, :]
    seg_len = float(np.linalg.norm(p1 - p0))
    exact = float(np.sum(q.weights * seg_len * g_fn(pts_ex[:, 0], pts_ex[:, 1]) * u_fn(pts_ex[:, 0], pts_ex[:, 1])))
    assert abs(float(b @ u_vec) - exact) < 1e-12

    # Collinear segment running along interior shared mesh line x = 0.5 (or x = 0.5 on 4x4)
    if mesh.n_cells % 4 == 0:
        pa, pb = np.array([0.5, 0.1]), np.array([0.5, 0.9])
        b_col = assemble_vector(V, CurveSourceLinearForm.from_segment(pa, pb, g=g_fn))
        pts_c = pa[None, :] + q.points[:, 0:1] * (pb - pa)[None, :]
        exact_c = float(np.sum(q.weights * 0.8 * g_fn(pts_c[:, 0], pts_c[:, 1]) * u_fn(pts_c[:, 0], pts_c[:, 1])))
        assert abs(float(b_col @ u_vec) - exact_c) < 1e-12


def test_polyline_equals_sum_of_segments():
    """Verify multi-segment polyline matches sum of individual segments to machine precision."""
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))
    verts = np.array([[0.1, 0.2], [0.55, 0.35], [0.85, 0.8], [0.25, 0.75]])
    g = lambda x, y: np.exp(0.3 * x) + y**2

    b_poly = assemble_vector(V, CurveSourceLinearForm.from_polyline(verts, g=g))
    b_sum = np.zeros(V.n_dofs)
    for k in range(len(verts) - 1):
        b_sum += assemble_vector(V, CurveSourceLinearForm.from_segment(verts[k], verts[k + 1], g=g))
    assert np.linalg.norm(b_poly - b_sum) / np.linalg.norm(b_sum) < 1e-14


# ---------------------------------------------------------------------------
# 2. Parametric curves, BoundaryCurve descriptors, and FD derivative fallback
# ---------------------------------------------------------------------------


def test_parametric_curve_and_boundary_curve_modes():
    """Verify CircleBoundary, EllipseBoundary, ParametricBoundary, and FD gamma_prime fallback."""
    mesh = structured_rectangle_tri(5, 5)
    V = FunctionSpace(mesh, create_element("P3"))
    u_fn = lambda x, y: 1.0 + x - 2.0 * y + 0.5 * x**2 + x * y - 0.3 * y**2
    u_vec = _nodal_vector(V, u_fn)

    # Interior circle of radius 0.25 centered at (0.5, 0.5)
    circ = CircleBoundary(radius=0.25, center=(0.5, 0.5))
    b_circ = assemble_vector(V, CurveSourceLinearForm.from_curve(circ, g=1.0))

    # Same circle via parametric callable WITHOUT gamma_prime (tests 4th-order FD derivative)
    gamma_fn = lambda t: (0.5 + 0.25 * np.cos(t), 0.5 + 0.25 * np.sin(t))
    b_fd = assemble_vector(V, CurveSourceLinearForm.from_parametric(gamma_fn, t_span=(0.0, 2.0 * np.pi), g=1.0))

    # Analytical integral over circle of radius R=0.25 around (0.5, 0.5):
    # int_0^{2pi} u(0.5 + R cos t, 0.5 + R sin t) R dt = 2 pi R * (u(0.5,0.5) + (R^2/4)*(u_xx + u_yy))
    R = 0.25
    u_center = u_fn(0.5, 0.5)
    lap_u = 1.0 - 0.6  # u_xx = 1.0, u_yy = -0.6
    exact_circ = 2.0 * np.pi * R * (u_center + 0.25 * R**2 * lap_u)

    assert abs(float(b_circ @ u_vec) - exact_circ) < 1e-11
    assert abs(float(b_fd @ u_vec) - exact_circ) < 1e-10
    assert np.linalg.norm(b_circ - b_fd) / np.linalg.norm(b_circ) < 1e-9

    # EllipseBoundary and ParametricBoundary smoke + accuracy check
    ell = EllipseBoundary(rx=0.25, ry=0.18, center=(0.5, 0.5))
    b_ell = assemble_vector(V, CurveSourceLinearForm.from_curve(ell, g=1.0))
    # Periodic trapezoidal rule converges exponentially to machine precision on smooth periodic integrands
    th = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    xe, ye = 0.5 + 0.25 * np.cos(th), 0.5 + 0.18 * np.sin(th)
    spd = np.hypot(-0.25 * np.sin(th), 0.18 * np.cos(th))
    exact_ell = float(np.sum(spd * u_fn(xe, ye)) * (2.0 * np.pi / len(th)))
    assert abs(float(b_ell @ u_vec) - exact_ell) < 1e-11

    pb = ParametricBoundary(
        chi=lambda s: np.array([0.5 + 0.2 * np.cos(s), 0.5 + 0.2 * np.sin(s)]),
        dchi=lambda s: np.array([-0.2 * np.sin(s), 0.2 * np.cos(s)]),
        ddchi=lambda s: np.array([-0.2 * np.cos(s), -0.2 * np.sin(s)]),
        invert=lambda pt: float(np.arctan2(pt[1] - 0.5, pt[0] - 0.5)),
        period=2.0 * np.pi,
    )
    b_pb = assemble_vector(V, CurveSourceLinearForm.from_curve(pb, g=1.0))
    exact_pb = 2.0 * np.pi * 0.2 * (u_center + 0.25 * 0.2**2 * lap_u)
    assert abs(float(b_pb @ u_vec) - exact_pb) < 1e-11


# ---------------------------------------------------------------------------
# 3. Normal-derivative, tangent-derivative, and higher-order curve delta loads
# ---------------------------------------------------------------------------


def test_curve_normal_and_directional_derivative_loads():
    """Verify (-1)^n int_Gamma g (L v) ds for normal, tangent, fixed direction, and multi_index."""
    mesh = structured_rectangle_tri(4, 4)
    V_arg = FunctionSpace(mesh, create_element("Argyris"))
    V_p2 = FunctionSpace(mesh, create_element("P2"))

    # Quadratic test function u(x, y) = x^2 + 3 x y - 2 y^2
    u_fn = lambda x, y: x**2 + 3.0 * x * y - 2.0 * y**2
    grad_fn = lambda x, y: (2.0 * x + 3.0 * y, 3.0 * x - 4.0 * y)
    hess_fn = lambda x, y: (2.0, 3.0, -4.0)
    u_arg = _interp_c1_dofs(V_arg, u_fn, grad_fn, hess_fn)
    u_p2 = _nodal_vector(V_p2, u_fn)

    # 1) Normal derivative along interior circle r=0.25 around (0.5, 0.5):
    # Right-hand normal of CCW circle is outward radial n = (cos t, sin t).
    # By Gauss divergence theorem: int_{r=R} (du/dn) ds = int_{r<R} (Delta u) dx = pi * R^2 * (2 - 4) = -2 pi R^2.
    # Distributional sign (-1)^1 = -1 => < -d_n(delta_Gamma), u > = -(-2 pi R^2) = +2 pi R^2.
    R = 0.25
    circ = CircleBoundary(radius=R, center=(0.5, 0.5))
    b_dn = assemble_vector(V_arg, CurveSourceLinearForm.from_curve(circ, g=1.0, direction="normal", deriv_order=1))
    assert abs(float(b_dn @ u_arg) - (2.0 * np.pi * R**2)) < 1e-10

    # 2) Tangential derivative along closed circle integrates to 0 (fundamental theorem of calculus)
    b_dt = assemble_vector(V_arg, CurveSourceLinearForm.from_curve(circ, g=1.0, direction="tangent", deriv_order=1))
    assert abs(float(b_dt @ u_arg)) < 1e-11

    # 3) Second derivative multi_index=(2, 0) on P2 (order=2 > max_supported_deriv=1 -> Taylor jet fallback!):
    # (-1)^2 int_{seg} u_xx ds = 2.0 * seg_len
    p0, p1 = np.array([0.2, 0.3]), np.array([0.8, 0.7])
    seg_len = float(np.linalg.norm(p1 - p0))
    b_dxx = assemble_vector(V_p2, CurveSourceLinearForm.from_segment(p0, p1, g=1.0, multi_index=(2, 0)))
    assert abs(float(b_dxx @ u_p2) - 2.0 * seg_len) < 1e-11

    # 4) Fixed directional derivative along a segment on Argyris
    b_dir = assemble_vector(
        V_arg,
        CurveSourceLinearForm.from_segment(
            p0, p1, g=1.0, direction=(1.0, 2.0), deriv_order=2, normalize_direction=True
        ),
    )
    # unit d = (1, 2)/sqrt(5); d^T H d = (2*1 + 2*3*2 + (-4)*4)/5 = (2 + 12 - 16)/5 = -2/5
    assert abs(float(b_dir @ u_arg) - (-0.4 * seg_len)) < 1e-11


# ---------------------------------------------------------------------------
# 4. Tagged interior and exterior edges (including curved boundary & DG)
# ---------------------------------------------------------------------------


def test_tag_mode_interior_and_exterior_edges():
    """Verify CurveSourceLinearForm.from_tag works on both interior interfaces and exterior curved boundaries."""
    mesh = structured_rectangle_tri(4, 4)
    # Tag interior edges lying along x = 0.5
    emids = 0.5 * (mesh.points[mesh.edges[:, 0]] + mesh.points[mesh.edges[:, 1]])
    mesh.facet_tags["midline"] = np.isclose(emids[:, 0], 0.5, atol=1e-12)

    g = lambda x, y: 1.0 + 2.0 * y**2
    for el_name in ("P2", "DG_P1", "Argyris"):
        V = FunctionSpace(mesh, create_element(el_name))
        b_tag = assemble_vector(V, CurveSourceLinearForm.from_tag("midline", g=g))
        b_seg = assemble_vector(V, CurveSourceLinearForm.from_segment([0.5, 0.0], [0.5, 1.0], g=g))
        assert np.linalg.norm(b_tag - b_seg) / np.linalg.norm(b_seg) < 1e-13

    # Exterior boundary tag matches NeumannLinearForm on straight and curved boundaries
    V_p2 = FunctionSpace(mesh, create_element("P2"))
    b_ctag = assemble_vector(V_p2, CurveSourceLinearForm.from_tag("right", g=g))
    b_neu = assemble_vector(V_p2, NeumannLinearForm(g, tag="right"))
    assert np.linalg.norm(b_ctag - b_neu) / np.linalg.norm(b_neu) < 1e-14

    m_disk = split_double_boundary_cells(gmsh_disk(1.0, 0.4), tag="outer")
    gmap = BernadouCurvedMap(m_disk, CircleBoundary(1.0), degree=5, tag="outer")
    V_ca = FunctionSpace(m_disk, create_element("CurvedArgyrisP5"), geometry_map=gmap)
    g_d = lambda x, y: 1.0 + x - 0.5 * y**2
    b_cd_tag = assemble_vector(V_ca, CurveSourceLinearForm.from_tag("outer", g=g_d))
    b_cd_neu = assemble_vector(V_ca, NeumannLinearForm(g_d, tag="outer"))
    assert np.linalg.norm(b_cd_tag - b_cd_neu) / np.linalg.norm(b_cd_neu) < 1e-13


# ---------------------------------------------------------------------------
# 5. Closed-form PDE benchmarks: Poisson ring load & Biharmonic ring load
# ---------------------------------------------------------------------------


def test_poisson_disk_circular_ring_delta_exact_solution():
    """Solve -Delta u = delta_{r=R0} on unit disk (u=0 on r=1) and verify exact radial log solution."""
    R0 = 0.5
    u_exact = lambda x, y: np.where(
        np.hypot(x, y) <= R0, -R0 * np.log(R0), -R0 * np.log(np.maximum(np.hypot(x, y), R0))
    )

    errs = []
    for h in (0.28, 0.16):
        mesh = gmsh_disk(1.0, h)
        V = FunctionSpace(mesh, create_element("P2"))
        ring = CurveSourceLinearForm.from_curve(CircleBoundary(R0))
        A, b = assemble_system(V, PoissonForm(), ring)
        bc = DirichletBC(V, 0.0, tag="outer")
        A_bc, b_bc = bc.apply(A, b)
        u_h = bc.recover(solve_linear(A_bc, b_bc))
        errs.append(compute_errors(V, u_h, u_exact)["L2"])

    assert errs[-1] < 3.5e-3
    assert errs[-1] < errs[0] * 0.55

    # Also works cleanly with BC-agnostic DGPoissonSIPGForm + DirichletBC in assemble_system
    mesh_dg = gmsh_disk(1.0, 0.25)
    V_dg = FunctionSpace(mesh_dg, create_element("DG_P1"))
    A_dg, b_dg = assemble_system(
        V_dg, DGPoissonSIPGForm(penalty=20.0), CurveSourceLinearForm.from_curve(CircleBoundary(R0))
    )
    bc_dg = DirichletBC(V_dg, 0.0)
    u_dg = bc_dg.recover(solve_linear(*bc_dg.apply(A_dg, b_dg)))
    assert compute_errors(V_dg, u_dg, u_exact)["L2"] < 2.5e-2


def test_biharmonic_clamped_disk_ring_load_curved_c2():
    """Solve Delta^2 u = delta_{r=R0} on clamped unit disk with CurvedC2Q60 + block_cholesky."""
    # Exact C^2 radial solution of Delta^2 u = delta(r - R0), u(1) = u'(1) = 0:
    # For r <= R0: u(r) = A + B r^2
    # For r >= R0: u(r) = C + D r^2 + E ln(r) + F r^2 ln(r)
    # Matching u(1)=0, u'(1)=0, continuity of u, u', u'' at R0, and [(Delta u)']_{R0} = +1
    # gives F = R0/4, E = R0^3/4, D = -(R0/8)*(1 + R0^2), C = -D,
    # B = D + (R0/4)*(1 + ln(R0)), A = C + (R0^3/4)*(ln(R0) - 1) - (R0/4)*R0^2 ... let's solve the 6x6 system exactly:
    R0 = 0.5
    lnR = np.log(R0)
    # Unknowns: [A, B, C, D, E, F]
    M_sys = np.array(
        [
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],  # u(1) = 0
            [0.0, 0.0, 0.0, 2.0, 1.0, 1.0],  # u'(1) = 0
            [1.0, R0**2, -1.0, -(R0**2), -lnR, -(R0**2) * lnR],  # [u] = 0
            [0.0, 2 * R0, 0.0, -2 * R0, -1.0 / R0, -(2 * R0 * lnR + R0)],  # [u'] = 0
            [0.0, 2.0, 0.0, -2.0, 1.0 / R0**2, -(2 * lnR + 3.0)],  # [u''] = 0
            [0.0, 0.0, 0.0, 0.0, 0.0, 4.0 / R0],  # [(Delta u)'] = 1
        ],
        dtype=np.float64,
    )
    A_c, B_c, C_c, D_c, E_c, F_c = np.linalg.solve(M_sys, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))

    def u_plate(x, y):
        r = np.hypot(x, y)
        r_safe = np.maximum(r, R0)
        return np.where(
            r <= R0, A_c + B_c * r**2, C_c + D_c * r**2 + E_c * np.log(r_safe) + F_c * (r_safe**2) * np.log(r_safe)
        )

    mesh = gmsh_disk(1.0, 0.35, to_quads=True)
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=5, tag="outer")
    V = FunctionSpace(mesh, create_element("CurvedC2Q60"), geometry_map=gmap)
    ring = CurveSourceLinearForm.from_curve(CircleBoundary(R0))
    A, b = assemble_system(V, BiharmonicForm(), [SourceLinearForm(0.0), ring])
    bc = ClampedBC(V)
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc, preconditioner="block_cholesky"))
    err = compute_errors(V, u_h, u_plate)["L2"]
    # Solution has a C^2 jump in 3rd derivative along r=R0; CurvedC2Q60 achieves ~1e-4 on coarse mesh
    assert err < 5e-4
    # Center deflection matches exact value closely
    u0 = float(evaluate_at_points(V, u_h, np.array([[0.0, 0.0]]))["values"][0])
    assert abs(u0 - A_c) / abs(A_c) < 1e-3


# ---------------------------------------------------------------------------
# 6. 3D tetrahedral mesh curves & error handling
# ---------------------------------------------------------------------------


def test_3d_segment_and_parametric_curve_integration():
    """Verify exact 3D line-segment and parametric helix integration on tetrahedral meshes."""
    mesh = structured_box_tet(3, 3, 3)
    V = FunctionSpace(mesh, create_element("P1_3D"))
    u_fn = lambda x, y, z: 1.0 + 2.0 * x - 3.0 * y + 4.0 * z
    u_vec = _nodal_vector(V, u_fn)

    p0 = np.array([0.1, 0.2, 0.15])
    p1 = np.array([0.9, 0.85, 0.8])
    b_seg = assemble_vector(V, CurveSourceLinearForm.from_segment(p0, p1, g=1.0))
    mid = 0.5 * (p0 + p1)
    exact_seg = float(np.linalg.norm(p1 - p0)) * float(u_fn(mid[0], mid[1], mid[2]))
    assert abs(float(b_seg @ u_vec) - exact_seg) < 1e-12

    # 3D helix inside unit cube
    gamma_3d = lambda t: np.column_stack([0.5 + 0.2 * np.cos(t), 0.5 + 0.2 * np.sin(t), 0.2 + 0.6 * t / (2.0 * np.pi)])
    b_hel = assemble_vector(V, CurveSourceLinearForm.from_parametric(gamma_3d, t_span=(0.0, 2.0 * np.pi), g=1.0))
    # Speed is constant sqrt(0.2^2 + (0.6/(2pi))^2); avg x=0.5, y=0.5, z=0.5 => u_avg = 2.5
    speed_h = float(np.hypot(0.2, 0.6 / (2.0 * np.pi)))
    exact_hel = 2.0 * np.pi * speed_h * float(u_fn(0.5, 0.5, 0.5))
    assert abs(float(b_hel @ u_vec) - exact_hel) < 1e-10


def test_curve_source_error_handling_and_allow_outside():
    """Verify clear errors for malformed inputs, outside curves, and allow_outside clipping."""
    with pytest.raises(ValueError, match="exactly one"):
        CurveSourceLinearForm()
    with pytest.raises(ValueError, match="exactly one"):
        CurveSourceLinearForm(vertices=[[0, 0], [1, 1]], tag="left")
    with pytest.raises(ValueError, match="M >= 2"):
        CurveSourceLinearForm(vertices=[[0.0, 0.0]])
    with pytest.raises(ValueError, match="nonzero-length"):
        CurveSourceLinearForm(vertices=[[0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError, match="t_span"):
        CurveSourceLinearForm(gamma=lambda t: np.column_stack([t, t]), t_span=(1.0, 0.0))
    with pytest.raises(ValueError, match="n_panels"):
        CurveSourceLinearForm(vertices=[[0, 0], [1, 1]], n_panels=0)
    with pytest.raises(ValueError, match="tol must be > 0"):
        CurveSourceLinearForm(vertices=[[0, 0], [1, 1]], tol=0.0)

    mesh = structured_rectangle_tri(3, 3)
    V = FunctionSpace(mesh, create_element("P1"))
    with pytest.raises(KeyError, match="missing_tag"):
        assemble_vector(V, CurveSourceLinearForm.from_tag("missing_tag"))
    with pytest.raises(ValueError, match="lies outside the mesh"):
        assemble_vector(V, CurveSourceLinearForm.from_segment([0.5, 0.5], [1.5, 0.5]))

    # With allow_outside=True, only the portion inside [0, 1]^2 (length 0.5) is integrated
    u_ones = np.ones(V.n_dofs)
    b_clip = assemble_vector(V, CurveSourceLinearForm.from_segment([0.5, 0.5], [1.5, 0.5], allow_outside=True))
    assert abs(float(b_clip @ u_ones) - 0.5) < 1e-11

    # 3D mesh rejects tag mode and direction="normal"
    m3 = structured_box_tet(1, 1, 1)
    V3 = FunctionSpace(m3, create_element("P1_3D"))
    with pytest.raises(ValueError, match="2D mesh"):
        assemble_vector(V3, CurveSourceLinearForm.from_tag("boundary"))
    with pytest.raises(ValueError, match="only uniquely defined in 2D"):
        assemble_vector(V3, CurveSourceLinearForm.from_segment([0.2, 0.2, 0.2], [0.8, 0.8, 0.8], direction="normal"))


# ---------------------------------------------------------------------------
# 7. Gmsh embedded 1D curves (`embed_curves`) across 2D mesh generators
# ---------------------------------------------------------------------------


def test_gmsh_embed_curves_disk_diameter_chords_and_interfaces():
    """Verify gmsh_disk embed_curves conforms diameters, crosses, interior segments, polylines, and circles."""
    # 1. Diameter (0, 1) -> (0, -1) with local grading + exact agreement with CurveSourceLinearForm
    m_diam = gmsh_disk(radius=1.0, mesh_size=0.25, embed_curves={"diameter": ([(0.0, 1.0), (0.0, -1.0)], 0.08)})
    d_mask = m_diam.facet_tags["diameter"]
    assert int(np.sum(d_mask)) >= 18
    assert np.array_equal(m_diam.facet_tags["outer"], m_diam.facet_tags["boundary"])
    assert not np.any(d_mask & m_diam.facet_tags["boundary"])
    assert np.all(m_diam.edge_to_cells[d_mask, 1] >= 0)
    d_pts = m_diam.points[m_diam.edges[d_mask]]
    assert np.max(np.abs(d_pts[:, :, 0])) < 1e-13
    assert abs(float(m_diam.edge_lengths[d_mask].sum()) - 2.0) < 1e-12

    V_d = FunctionSpace(m_diam, create_element("P2"))
    g_fn = lambda x, y: 1.0 + 3.0 * y**2
    b_tag = assemble_vector(V_d, CurveSourceLinearForm.from_tag("diameter", g=g_fn))
    b_seg = assemble_vector(V_d, CurveSourceLinearForm.from_segment([0.0, 1.0], [0.0, -1.0], g=g_fn))
    assert np.linalg.norm(b_tag - b_seg) / np.linalg.norm(b_seg) < 1e-13

    # 2. Bare segment input auto-tagged "embedded_0"
    m_bare = gmsh_disk(mesh_size=0.25, embed_curves=[(0.0, 1.0), (0.0, -1.0)])
    assert "embedded_0" in m_bare.facet_tags
    assert abs(float(m_bare.edge_lengths[m_bare.facet_tags["embedded_0"]].sum()) - 2.0) < 1e-12

    # 3. Intersecting diameters + custom boundary_split + combined embed_points (interior, on-line, on-boundary)
    bx, by = float(np.cos(0.7)), float(np.sin(0.7))
    m_cross = gmsh_disk(
        mesh_size=0.25,
        boundary_split={"top": [0, 1], "bottom": [2, 3]},
        embed_curves={"vert": [(0.0, 1.0), (0.0, -1.0)], "horiz": [(-1.0, 0.0), (1.0, 0.0)]},
        embed_points=[(0.5, 0.5, 0.08), (0.0, 0.4, 0.08), (bx, by, 0.08)],
    )
    assert np.array_equal(m_cross.facet_tags["top"] | m_cross.facet_tags["bottom"], m_cross.facet_tags["boundary"])
    assert not np.any(m_cross.facet_tags["top"] & m_cross.facet_tags["bottom"])
    assert abs(float(m_cross.edge_lengths[m_cross.facet_tags["vert"]].sum()) - 2.0) < 1e-12
    assert abs(float(m_cross.edge_lengths[m_cross.facet_tags["horiz"]].sum()) - 2.0) < 1e-12
    for qpt in ([0.0, 0.0], [0.5, 0.5], [0.0, 0.4], [bx, by]):
        assert float(np.min(np.linalg.norm(m_cross.points - np.array(qpt), axis=1))) < 1e-12

    # 4. Strictly interior segment, half-radius slit, open polyline, and closed inner square
    m_multi = gmsh_disk(
        mesh_size=0.25,
        embed_curves=[
            ([(-0.4, 0.5), (0.4, 0.5)], "crack"),
            ([(0.0, 0.0), (1.0, 0.0)], 0.1, "slit"),
            ([(-0.5, -0.5), (0.0, -0.2), (0.5, -0.5)], "vpoly"),
        ],
    )
    assert abs(float(m_multi.edge_lengths[m_multi.facet_tags["crack"]].sum()) - 0.8) < 1e-12
    assert abs(float(m_multi.edge_lengths[m_multi.facet_tags["slit"]].sum()) - 1.0) < 1e-12
    expected_vlen = 2.0 * float(np.hypot(0.5, 0.3))
    assert abs(float(m_multi.edge_lengths[m_multi.facet_tags["vpoly"]].sum()) - expected_vlen) < 1e-12

    # 5. Embedded exact CircleBoundary at order=2 (mid-edge P2 nodes lie on exact circle) + quad modes
    m_ring = gmsh_disk(mesh_size=0.25, order=2, embed_curves={"ring": (CircleBoundary(0.5), 0.1)})
    assert m_ring.geo_order == 2 and m_ring.geo_cells is not None
    ring_edges = np.where(m_ring.facet_tags["ring"])[0]
    c0 = m_ring.edge_to_cells[ring_edges, 0]
    le0 = m_ring.edge_local_idx[ring_edges, 0]
    mid_nodes = m_ring.geo_cells[c0, 3 + le0]
    ring_radii = np.linalg.norm(m_ring.points[mid_nodes], axis=1)
    assert np.max(np.abs(ring_radii - 0.5)) < 1e-12

    for quad_mode in ("recombine", "split"):
        m_q = gmsh_disk(mesh_size=0.25, embed_curves={"diameter": [(0.0, 1.0), (0.0, -1.0)]}, to_quads=quad_mode)
        assert m_q.cell_type == "quad"
        assert np.array_equal(m_q.facet_tags["outer"], m_q.facet_tags["boundary"])
        assert abs(float(m_q.edge_lengths[m_q.facet_tags["diameter"]].sum()) - 2.0) < 1e-12


def test_gmsh_embed_curves_disk_quad_ellipse_rectangle_and_validation():
    """Verify embed_curves across gmsh_disk_quad, gmsh_ellipse, gmsh_rectangle, and clear validation errors."""
    # gmsh_disk_quad with shifted center and embedded diameter
    m_dq = gmsh_disk_quad(
        radius=1.0, center=(1.0, -0.5), mesh_size=0.25, embed_curves={"diameter": [(1.0, 0.5), (1.0, -1.5)]}
    )
    assert m_dq.cell_type == "quad"
    assert np.array_equal(m_dq.facet_tags["outer"], m_dq.facet_tags["boundary"])
    assert abs(float(m_dq.edge_lengths[m_dq.facet_tags["diameter"]].sum()) - 2.0) < 1e-12

    # gmsh_ellipse with ry > rx and embedded EllipseBoundary with swapped semi-axes
    m_ell = gmsh_ellipse(
        rx=0.8,
        ry=1.3,
        mesh_size=0.25,
        embed_curves={"axis": [(0.0, 1.3), (0.0, -1.3)], "inner": (EllipseBoundary(0.25, 0.5), 0.1)},
    )
    assert np.array_equal(m_ell.facet_tags["outer"], m_ell.facet_tags["boundary"])
    assert abs(float(m_ell.edge_lengths[m_ell.facet_tags["axis"]].sum()) - 2.6) < 1e-12
    iv = np.unique(m_ell.edges[m_ell.facet_tags["inner"]])
    pts_i = m_ell.points[iv]
    assert np.max(np.abs((pts_i[:, 0] / 0.25) ** 2 + (pts_i[:, 1] / 0.5) ** 2 - 1.0)) < 1e-12

    # gmsh_rectangle with diagonal and interior segment
    m_rect = gmsh_rectangle(
        x_bounds=(0.0, 2.0),
        y_bounds=(0.0, 1.0),
        mesh_size=0.25,
        embed_curves={"diag": [(0.0, 0.0), (2.0, 1.0)], "bar": ([(0.5, 0.7), (1.5, 0.7)], 0.1)},
    )
    side_union = (
        m_rect.facet_tags["bottom"] | m_rect.facet_tags["right"] | m_rect.facet_tags["top"] | m_rect.facet_tags["left"]
    )
    assert np.array_equal(side_union, m_rect.facet_tags["boundary"])
    assert abs(float(m_rect.edge_lengths[m_rect.facet_tags["diag"]].sum()) - float(np.hypot(2.0, 1.0))) < 1e-12
    assert abs(float(m_rect.edge_lengths[m_rect.facet_tags["bar"]].sum()) - 1.0) < 1e-12

    # Validation error checks
    with pytest.raises(ValueError, match="outside conic"):
        gmsh_disk(mesh_size=0.25, embed_curves={"bad": [(0.0, 1.5), (0.0, -1.5)]})
    with pytest.raises(ValueError, match="outside rectangle"):
        gmsh_rectangle(mesh_size=0.25, embed_curves={"bad": [(0.0, 0.5), (1.5, 0.5)]})
    with pytest.raises(ValueError, match="zero-length"):
        gmsh_disk(mesh_size=0.25, embed_curves={"bad": [(0.0, 0.0), (0.0, 0.0)]})
    with pytest.raises(ValueError, match="k >= 2"):
        gmsh_disk(mesh_size=0.25, embed_curves={"bad": [(0.0, 0.0)]})
    with pytest.raises(ValueError, match="h_loc must be > 0"):
        gmsh_disk(mesh_size=0.25, embed_curves={"bad": ([(0.0, 1.0), (0.0, -1.0)], -0.1)})
    with pytest.raises(ValueError, match="conflicts with reserved"):
        gmsh_disk(mesh_size=0.25, embed_curves={"boundary": [(0.0, 1.0), (0.0, -1.0)]})
    with pytest.raises(ValueError, match="conflicts with reserved"):
        gmsh_disk(mesh_size=0.25, embed_curves={"outer": [(0.0, 1.0), (0.0, -1.0)]})
    with pytest.raises(ValueError, match="incompatible with `embed_curves`"):
        gmsh_disk(mesh_size=0.25, transfinite_n=5, embed_curves=[(0.0, 1.0), (0.0, -1.0)])
    with pytest.raises(ValueError, match="incompatible with `embed_curves`"):
        gmsh_disk_quad(mesh_size=0.25, structured=True, embed_curves=[(0.0, 1.0), (0.0, -1.0)])
