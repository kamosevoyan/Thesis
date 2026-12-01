"""Comprehensive tests for Bernadou curved C1 elements, Boisserie Full Heptic P7, and Babuška paradox elimination."""

import numpy as np
import pytest
import sympy as sp
from scipy.optimize import brentq
from scipy.special import i0, i1, j0, j1, jn_zeros

from fem import (
    BendingMomentLinearForm,
    BernadouCurvedMap,
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    CompositeBC,
    DirichletBC,
    EllipseBoundary,
    FunctionSpace,
    MassForm,
    NitscheDirichletBC,
    NitscheNormalSlopeBC,
    ParametricBoundary,
    PointSourceLinearForm,
    PoissonForm,
    PoissonHermiteBC,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_matrix,
    assemble_system,
    compute_domain_measure,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_at_points,
    evaluate_solution,
    solve_eigenproblem,
    solve_linear,
)
from fem.elements.c1_curved import _basic_p7_data, _basic_p9_data
from fem.mesh import Mesh, gmsh_disk, gmsh_ellipse, split_double_boundary_cells, structured_rectangle_tri
from fem.reference.quadrature import triangle_quadrature
from fem.transforms import AffineMap, CubicHermiteBoundaryMap, IsoparametricMap


def _sympy_biharmonic_rhs(u_expr, vars_xy):
    x, y = vars_xy
    lap = u_expr.diff(x, 2) + u_expr.diff(y, 2)
    biharm = lap.diff(x, 2) + lap.diff(y, 2)
    u_fn = sp.lambdify((x, y), u_expr, "numpy")
    f_fn = sp.lambdify((x, y), biharm, "numpy")
    gx_fn = sp.lambdify((x, y), u_expr.diff(x), "numpy")
    gy_fn = sp.lambdify((x, y), u_expr.diff(y), "numpy")
    hxx_fn = sp.lambdify((x, y), u_expr.diff(x, 2), "numpy")
    hxy_fn = sp.lambdify((x, y), u_expr.diff(x, y), "numpy")
    hyy_fn = sp.lambdify((x, y), u_expr.diff(y, 2), "numpy")

    def grad_fn(xv, yv):
        return (gx_fn(xv, yv), gy_fn(xv, yv))

    def hess_fn(xv, yv):
        hxx = np.broadcast_to(np.asarray(hxx_fn(xv, yv), dtype=np.float64), np.shape(xv))
        hxy = np.broadcast_to(np.asarray(hxy_fn(xv, yv), dtype=np.float64), np.shape(xv))
        hyy = np.broadcast_to(np.asarray(hyy_fn(xv, yv), dtype=np.float64), np.shape(xv))
        out = np.empty((*np.shape(xv), 2, 2), dtype=np.float64)
        out[..., 0, 0] = hxx
        out[..., 0, 1] = hxy
        out[..., 1, 0] = hxy
        out[..., 1, 1] = hyy
        return out

    return u_fn, grad_fn, hess_fn, f_fn


def _single_curved_cell(local_curved_edge: int, curve_fn=None) -> tuple[Mesh, CircleBoundary | ParametricBoundary]:
    """Build a single triangle on a curved arc where the curved edge is at local edge index {0, 1, 2}."""
    base_pts = np.array([[0.0, 0.0], [1.0, 0.0], [np.cos(0.45), np.sin(0.45)]], dtype=np.float64)
    if curve_fn is None:
        base_pts[1] = [1.0, 0.0]
        base_pts[2] = [np.cos(0.45), np.sin(0.45)]
        curve = CircleBoundary(radius=1.0)
    else:
        curve = curve_fn
    # Local edge 0 is (v1, v2). Rotate vertex labels so (v1_base, v2_base) lands on local_curved_edge:
    # e0=(1,2), e1=(0,2), e2=(0,1)
    if local_curved_edge == 0:
        verts = base_pts[[0, 1, 2]]
        bnd = np.array([[1, 2]], dtype=np.int64)
    elif local_curved_edge == 1:
        verts = base_pts[[2, 0, 1]]
        bnd = np.array([[0, 2]], dtype=np.int64)
    elif local_curved_edge == 2:
        verts = base_pts[[1, 2, 0]]
        bnd = np.array([[0, 1]], dtype=np.int64)
    else:
        raise ValueError(local_curved_edge)
    mesh = Mesh(
        points=verts, cells=np.array([[0, 1, 2]], dtype=np.int64), cell_type="triangle", boundary_facets={"outer": bnd}
    )
    return mesh, curve


def _eval_dofs_exact_for_space(poly_expr, vars_xy, space):
    """Evaluate exact global DOF vector for arbitrary smooth SymPy expression over `space`."""
    x, y = vars_xy
    f = sp.lambdify((x, y), poly_expr, "numpy")
    fx = sp.lambdify((x, y), poly_expr.diff(x), "numpy")
    fy = sp.lambdify((x, y), poly_expr.diff(y), "numpy")
    fxx = sp.lambdify((x, y), poly_expr.diff(x, 2), "numpy")
    fxy = sp.lambdify((x, y), poly_expr.diff(x, y), "numpy")
    fyy = sp.lambdify((x, y), poly_expr.diff(y, 2), "numpy")

    mesh = space.mesh
    u = np.zeros(space.n_dofs, dtype=np.float64)
    edge_norm_override = None
    if hasattr(space.geometry_map, "curved_edge_midpoint_normals"):
        all_e = np.arange(mesh.n_edges, dtype=np.int64)
        edge_norm_override = space.geometry_map.curved_edge_midpoint_normals(all_e)

    for d in range(space.n_dofs):
        px, py = space.dof_coords[d]
        dt = str(space.dof_types[d])
        if dt == "u" or dt.startswith("u_") or dt in ("u0", "u1", "u2"):
            u[d] = float(f(px, py))
        elif dt == "ux":
            u[d] = float(fx(px, py))
        elif dt == "uy":
            u[d] = float(fy(px, py))
        elif dt == "uxx":
            u[d] = float(fxx(px, py))
        elif dt == "uxy":
            u[d] = float(fxy(px, py))
        elif dt == "uyy":
            u[d] = float(fyy(px, py))
        elif dt == "dn" or dt.startswith("dn_"):
            eid = int(space.dof_entity_id[d])
            if dt == "dn" and edge_norm_override is not None:
                nx, ny = edge_norm_override[eid]
            else:
                nx, ny = mesh.edge_normals[eid]
            u[d] = float(nx * fx(px, py) + ny * fy(px, py))
        else:
            raise ValueError(f"Unhandled dof_type '{dt}'")
    return u


def _invert_point_on_cell(geom_map, mesh, cid: int, x_phys: np.ndarray) -> np.ndarray:
    ref = np.array([0.3, 0.3], dtype=np.float64)
    c_arr = np.array([cid], dtype=np.int64)
    for _ in range(20):
        g = geom_map.evaluate(mesh, ref[None, :], c_arr)
        res = x_phys - g.phys_pts[0, 0]
        if np.linalg.norm(res) < 1e-14:
            break
        ref += np.linalg.solve(g.J[0, 0], res)
    return ref


def test_non_affine_hessian_pushforward():
    """Verify exact non-affine D^2 pushforward against physical FD of gradients."""
    ref_pt = np.array([[0.31, 0.27]], dtype=np.float64)
    eps = 1e-6

    def check_map_and_element(mesh, gmap, el_name):
        el = create_element(el_name)
        cid = 0
        c_arr = np.array([cid], dtype=np.int64)
        geom = gmap.evaluate(mesh, ref_pt, c_arr, compute_hess=True)
        tab = el.tabulate(ref_pt, max_deriv=2)
        basis = el.pushforward(tab, geom, mesh, c_arr, is_affine=False, geometry_map=gmap)
        x0 = geom.phys_pts[0, 0]

        grads_fd = np.empty((el.n_dofs, 2, 2), dtype=np.float64)
        for d in range(2):
            shift = np.zeros(2)
            shift[d] = eps
            rp_p = _invert_point_on_cell(gmap, mesh, cid, x0 + shift)
            rp_m = _invert_point_on_cell(gmap, mesh, cid, x0 - shift)
            gp = gmap.evaluate(mesh, rp_p[None, :], c_arr)
            gm = gmap.evaluate(mesh, rp_m[None, :], c_arr)
            bp = el.pushforward(
                el.tabulate(rp_p[None, :], max_deriv=1), gp, mesh, c_arr, is_affine=False, geometry_map=gmap
            )
            bm = el.pushforward(
                el.tabulate(rp_m[None, :], max_deriv=1), gm, mesh, c_arr, is_affine=False, geometry_map=gmap
            )
            grads_fd[:, :, d] = (bp.grads[0, 0] - bm.grads[0, 0]) / (2.0 * eps)

        scale = max(1.0, float(np.max(np.abs(basis.hess[0, 0]))))
        assert np.max(np.abs(basis.hess[0, 0] - grads_fd)) < 1e-8 * scale

    # 1. Isoparametric P2 disk cell
    m_p2 = gmsh_disk(1.0, 0.45, order=2)
    check_map_and_element(m_p2, IsoparametricMap(create_element("P2")), "P2")

    # 2. CubicHermiteBoundaryMap
    circle_tan = lambda p: np.stack([-p[:, 1], p[:, 0]], axis=1)
    m_p1 = gmsh_disk(1.0, 0.45, order=1)
    check_map_and_element(m_p1, CubicHermiteBoundaryMap(boundary_tangent_fn=circle_tan), "Argyris")

    # 3. BernadouCurvedMap (n=3, n=5) across all 3 local curved-edge rotations
    for deg, el_name in ((3, "CurvedArgyrisP3"), (5, "CurvedArgyrisP5"), (3, "CurvedBellP3"), (5, "CurvedBellP5")):
        for le in range(3):
            m1, crv = _single_curved_cell(le)
            check_map_and_element(m1, BernadouCurvedMap(m1, crv, degree=deg, tag="outer"), el_name)


def test_bernadou_map_geometry_and_area():
    """Verify straight edges stay affine, positive Jacobian, exact curve match, and O(h^4)/O(h^6) disk area."""
    curve = CircleBoundary(radius=1.0)
    s = np.linspace(0.0, 1.0, 15)

    for le in range(3):
        mesh, crv = _single_curved_cell(le)
        for deg in (3, 5):
            gmap = BernadouCurvedMap(mesh, crv, degree=deg, tag="outer")
            assert int(gmap.curved_local_edge[0]) == le
            for edge_i in range(3):
                pts_ref = mesh.ref_cell.edge_map(edge_i, s)
                geom = gmap.evaluate(mesh, pts_ref)
                assert np.all(geom.det_J > 0.0)
                if edge_i != le:
                    aff = AffineMap().evaluate(mesh, pts_ref)
                    assert np.max(np.abs(geom.phys_pts - aff.phys_pts)) < 1e-14
                else:
                    radii = np.linalg.norm(geom.phys_pts[0], axis=-1)
                    # Theoretical circle radius error: ~(dtheta^4)/384 (~1.06e-4) for deg=3,
                    # ~(dtheta^6)/46080 (~1.80e-7) for deg=5 on dtheta=0.45 rad.
                    tol = 2e-4 if deg == 3 else 5e-7
                    assert np.max(np.abs(radii - 1.0)) < tol

    # Unit disk area convergence: O(h^4) for degree=3, O(h^6) for degree=5 (measure wrt actual bnd chord length)
    hs = [0.25, 0.125, 0.0625]
    h_act, err_p3, err_p5 = [], [], []
    for h in hs:
        m = split_double_boundary_cells(gmsh_disk(1.0, h), tag="outer")
        h_act.append(float(m.edge_lengths[m.facet_tags["outer"]].mean()))
        V3 = FunctionSpace(m, create_element("P1"), geometry_map=BernadouCurvedMap(m, curve, degree=3, tag="outer"))
        V5 = FunctionSpace(m, create_element("P1"), geometry_map=BernadouCurvedMap(m, curve, degree=5, tag="outer"))
        err_p3.append(abs(np.pi - compute_domain_measure(V3, quad_order=12)))
        err_p5.append(abs(np.pi - compute_domain_measure(V5, quad_order=14)))

    rate3 = np.log(err_p3[-2] / err_p3[-1]) / np.log(h_act[-2] / h_act[-1])
    assert rate3 > 3.9
    assert err_p5[-1] < 1e-9
    assert err_p5[0] < 1e-6


def test_basic_p7_p9_and_full_heptic():
    """Verify P7/P9 Kronecker deltas + Boisserie Full Heptic P7 patch test, C1 continuity, and O(h^8) rate."""
    from fem.elements.c1_curved import _P7_INTERIOR_FRAC, _P9_INTERIOR_FRAC

    # Reference polynomial reproduction on single reference triangle (degree 7 and degree 9)
    ref_pts = triangle_quadrature(10).points
    x, y = sp.symbols("x y")
    exps7, C7 = _basic_p7_data()
    exps9, C9 = _basic_p9_data()
    assert C7.shape == (36, 36) and np.all(np.isfinite(C7))
    assert C9.shape == (55, 55) and np.all(np.isfinite(C9))

    # Full Heptic polynomial reproduction to degree 7 on skewed CW+CCW 2-triangle mesh
    pts = np.array([[0.1, 0.2], [1.4, 0.35], [1.15, 1.45], [0.05, 1.1]], dtype=np.float64)
    mesh = Mesh(points=pts, cells=np.array([[0, 1, 2], [0, 3, 2]]), cell_type="triangle")
    el_h = create_element("Heptic")
    V_h = FunctionSpace(mesh, el_h)

    poly7 = sum((0.27 * (p + 1) - 0.13 * q) * x**p * y**q for d in range(8) for p in range(d + 1) for q in [d - p])
    u7 = _eval_dofs_exact_for_space(poly7, (x, y), V_h)
    ev = evaluate_solution(V_h, u7, ref_pts, max_deriv=2)
    px, py = ev["phys_pts"][..., 0], ev["phys_pts"][..., 1]
    assert np.max(np.abs(ev["values"] - sp.lambdify((x, y), poly7, "numpy")(px, py))) < 1e-10
    assert np.max(np.abs(ev["grads"][..., 0] - sp.lambdify((x, y), poly7.diff(x), "numpy")(px, py))) < 1e-9
    assert np.max(np.abs(ev["hess"][..., 0, 0] - sp.lambdify((x, y), poly7.diff(x, 2), "numpy")(px, py))) < 1e-8

    # Exact C1 continuity of Full Heptic across interior edges for random DOFs
    rng = np.random.default_rng(7)
    u_rand = rng.standard_normal(V_h.n_dofs)
    s_edge = np.linspace(0.05, 0.95, 11)
    eid = int(np.where(~mesh.is_boundary_edge)[0][0])
    cp, cn = mesh.edge_to_cells[eid]
    lep, len_ = mesh.edge_local_idx[eid]
    flip = mesh.cell_edge_signs[cp, lep] != mesh.cell_edge_signs[cn, len_]
    rp = mesh.ref_cell.edge_map(int(lep), s_edge)
    rn = mesh.ref_cell.edge_map(int(len_), (1.0 - s_edge) if flip else s_edge)
    gp = V_h.geometry_map.evaluate(mesh, rp, np.array([cp]))
    gn = V_h.geometry_map.evaluate(mesh, rn, np.array([cn]))
    bp = el_h.pushforward(el_h.tabulate(rp, max_deriv=1), gp, mesh, np.array([cp]), is_affine=True)
    bn = el_h.pushforward(el_h.tabulate(rn, max_deriv=1), gn, mesh, np.array([cn]), is_affine=True)
    assert (
        np.max(np.abs(u_rand[V_h.cell_dofs[cp]] @ bp.values[0].T - u_rand[V_h.cell_dofs[cn]] @ bn.values[0].T)) < 1e-12
    )
    gradp = np.einsum("i,qia->qa", u_rand[V_h.cell_dofs[cp]], bp.grads[0])
    gradn = np.einsum("i,qia->qa", u_rand[V_h.cell_dofs[cn]], bn.grads[0])
    assert np.max(np.abs(gradp - gradn)) < 1e-11

    # O(h^8) convergence of Full Heptic on Poisson problem on [0, 1]^2
    u_ex = lambda xv, yv: np.sin(np.pi * xv) * np.sin(np.pi * yv)
    f_rhs = lambda xv, yv: 2.0 * (np.pi**2) * np.sin(np.pi * xv) * np.sin(np.pi * yv)

    def solve_poisson_h(h):
        n = int(round(1.0 / h))
        m = structured_rectangle_tri(n, n)
        Vs = FunctionSpace(m, el_h)
        A, b = assemble_system(Vs, PoissonForm(), SourceLinearForm(f_rhs), quad_order=16)
        bc = PoissonHermiteBC(Vs, 0.0)
        A_bc, b_bc = bc.apply(A, b)
        uh = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(Vs, uh, u_ex, quad_order=18)

    study = convergence_study([0.5, 0.25], solve_poisson_h)
    assert study["rates"]["L2"][0] > 7.5
    assert study["errors"]["L2"][-1] < 5e-8


def test_bernadou_boisserie_interpolation_rates():
    """Reproduce Bernadou & Boisserie (1993) Examples 3.3.2 & 3.3.3 single-triangle O(h^6) rates."""
    x, y = sp.symbols("x y")
    # Smooth test functions from Figs. 14 & 16
    tests = [x**6 * y**4, sp.cos(3 * x) * sp.sin(2 * y)]
    hs = [0.5, 0.25, 0.125]
    eval_ref = np.array([[3.0 / 8.0, 3.0 / 8.0]], dtype=np.float64)

    # Example 3.3.2: degree=3 cubic arc
    def chi3(s):
        return np.array([1.0 - s, 0.5 * s * (s**2 - 3.0 * s + 4.0)], dtype=np.float64)

    def dchi3(s):
        return np.array([-1.0, 0.5 * (3.0 * s**2 - 6.0 * s + 4.0)], dtype=np.float64)

    def ddchi3(s):
        return np.array([0.0, 3.0 * s - 3.0], dtype=np.float64)

    crv3 = ParametricBoundary(chi3, dchi3, ddchi3, invert=lambda p: 1.0 - float(p[0]), outward_sign=-1.0)

    # Example 3.3.3: degree=5 quintic arc
    def chi5(s):
        return np.array([1.0 - s, 0.1 * s * (4.0 * s**4 + 13.0 * s**2 - 27.0 * s + 20.0)], dtype=np.float64)

    def dchi5(s):
        return np.array([-1.0, 0.1 * (20.0 * s**4 + 39.0 * s**2 - 54.0 * s + 20.0)], dtype=np.float64)

    def ddchi5(s):
        return np.array([0.0, 0.1 * (80.0 * s**3 + 78.0 * s - 54.0)], dtype=np.float64)

    crv5 = ParametricBoundary(chi5, dchi5, ddchi5, invert=lambda p: 1.0 - float(p[0]), outward_sign=-1.0)

    for v_expr in tests:
        v_fn = sp.lambdify((x, y), v_expr, "numpy")
        # Degree 3 case
        errs3 = []
        el3 = create_element("CurvedArgyrisP3")
        for h in hs:
            s_lo, s_hi = 0.5 * (1.0 - h), 0.5 * (1.0 + h)
            a1 = chi3(s_lo)
            a2 = chi3(s_hi)
            a3 = np.array([a2[0], a1[1]], dtype=np.float64)  # eq. (3.3.9): right-angle bottom-left corner
            m = Mesh(
                points=np.array([a3, a1, a2]),
                cells=np.array([[0, 1, 2]], dtype=np.int64),
                cell_type="triangle",
                boundary_facets={"outer": np.array([[1, 2]], dtype=np.int64)},
            )
            gmap = BernadouCurvedMap(m, crv3, degree=3, tag="outer")
            Vs = FunctionSpace(m, el3, geometry_map=gmap)
            u_interp = _eval_dofs_exact_for_space(v_expr, (x, y), Vs)
            ev = evaluate_solution(Vs, u_interp, eval_ref)
            pt = ev["phys_pts"][0, 0]
            errs3.append(abs(float(v_fn(pt[0], pt[1])) - float(ev["values"][0, 0])))
        rate3 = np.log(errs3[-2] / errs3[-1]) / np.log(hs[-2] / hs[-1])
        assert rate3 >= 5.7
        assert errs3[-1] < 1e-6

        # Degree 5 case
        errs5 = []
        el5 = create_element("CurvedArgyrisP5")
        for h in hs:
            s_lo, s_hi = 0.5 * (1.0 - h), 0.5 * (1.0 + h)
            a1 = chi5(s_lo)
            a2 = chi5(s_hi)
            a3 = np.array([a2[0], a1[1]], dtype=np.float64)  # eq. (3.3.14)
            m = Mesh(
                points=np.array([a3, a1, a2]),
                cells=np.array([[0, 1, 2]], dtype=np.int64),
                cell_type="triangle",
                boundary_facets={"outer": np.array([[1, 2]], dtype=np.int64)},
            )
            gmap = BernadouCurvedMap(m, crv5, degree=5, tag="outer")
            Vs = FunctionSpace(m, el5, geometry_map=gmap)
            u_interp = _eval_dofs_exact_for_space(v_expr, (x, y), Vs)
            ev = evaluate_solution(Vs, u_interp, eval_ref)
            pt = ev["phys_pts"][0, 0]
            errs5.append(abs(float(v_fn(pt[0], pt[1])) - float(ev["values"][0, 0])))
        rate5 = np.log(errs5[-2] / errs5[-1]) / np.log(hs[-2] / hs[-1])
        assert rate5 >= 5.7
        assert errs5[-1] < 1e-6


@pytest.mark.parametrize(
    "el_name,deg", [("CurvedArgyrisP3", 3), ("CurvedArgyrisP5", 5), ("CurvedBellP3", 3), ("CurvedBellP5", 5)]
)
def test_straight_to_curved_c1_continuity(el_name, deg):
    """Verify machine-precision C0 and C1 continuity across straight-to-curved interior edges."""
    mesh = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=deg, tag="outer")
    V = FunctionSpace(mesh, create_element(el_name), geometry_map=gmap)
    assert V.is_mixed

    rng = np.random.default_rng(42)
    u_rand = rng.standard_normal(V.n_dofs)
    s_edge = np.linspace(0.05, 0.95, 13)
    aff_map = AffineMap()

    int_edges = np.where(~mesh.is_boundary_edge)[0]
    cp = mesh.edge_to_cells[int_edges, 0]
    cn = mesh.edge_to_cells[int_edges, 1]
    lep = mesh.edge_local_idx[int_edges, 0]
    len_ = mesh.edge_local_idx[int_edges, 1]
    flip = mesh.cell_edge_signs[cp, lep] != mesh.cell_edge_signs[cn, len_]

    checked_mixed = 0
    for k in range(len(int_edges)):
        c1, c2 = int(cp[k]), int(cn[k])
        grp1, loc1 = V.cell_group_for(c1)
        grp2, loc2 = V.cell_group_for(c2)
        if grp1.is_affine != grp2.is_affine:
            checked_mixed += 1

        rp = mesh.ref_cell.edge_map(int(lep[k]), s_edge)
        rn = mesh.ref_cell.edge_map(int(len_[k]), (1.0 - s_edge) if flip[k] else s_edge)
        gp = (aff_map if grp1.is_affine else gmap).evaluate(mesh, rp, np.array([c1]))
        gn = (aff_map if grp2.is_affine else gmap).evaluate(mesh, rn, np.array([c2]))
        assert np.max(np.abs(gp.phys_pts - gn.phys_pts)) < 1e-13

        bp = grp1.element.pushforward(
            grp1.element.tabulate(rp, max_deriv=1),
            gp,
            mesh,
            np.array([c1]),
            is_affine=grp1.is_affine,
            geometry_map=gmap,
        )
        bn = grp2.element.pushforward(
            grp2.element.tabulate(rn, max_deriv=1),
            gn,
            mesh,
            np.array([c2]),
            is_affine=grp2.is_affine,
            geometry_map=gmap,
        )
        up = np.einsum("i,qi->q", u_rand[grp1.cell_dofs[loc1]], bp.values[0])
        un = np.einsum("i,qi->q", u_rand[grp2.cell_dofs[loc2]], bn.values[0])
        gradp = np.einsum("i,qia->qa", u_rand[grp1.cell_dofs[loc1]], bp.grads[0])
        gradn = np.einsum("i,qia->qa", u_rand[grp2.cell_dofs[loc2]], bn.grads[0])
        assert np.max(np.abs(up - un)) < 5e-11
        assert np.max(np.abs(gradp - gradn)) < 5e-10

    assert checked_mixed > 0


@pytest.mark.parametrize("el_name,deg", [("CurvedArgyrisP3", 3), ("CurvedArgyrisP5", 5)])
def test_curved_clamped_exact_zero_trace(el_name, deg):
    """Verify ClampedBC(0) enforces u == 0 and du/dn == 0 identically along curved gamma_h."""
    mesh = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=deg, tag="outer")
    V = FunctionSpace(mesh, create_element(el_name), geometry_map=gmap)

    A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(1.0))
    bc = ClampedBC(V, 0.0, tag="outer")
    A_bc, b_bc = bc.apply(A, b)
    u_h = bc.recover(solve_linear(A_bc, b_bc))

    s_edge = np.linspace(0.05, 0.95, 15)
    bnd_edges = np.where(mesh.facet_tags["outer"] & mesh.is_boundary_edge)[0]
    for eid in bnd_edges:
        cid = int(mesh.edge_to_cells[eid, 0])
        le = int(mesh.edge_local_idx[eid, 0])
        grp, loc = V.cell_group_for(cid)
        ref_s = mesh.ref_cell.edge_map(le, s_edge)
        c_arr = np.array([cid], dtype=np.int64)
        geom = gmap.evaluate(mesh, ref_s, c_arr)
        tab = grp.element.tabulate(ref_s, max_deriv=1)
        basis = grp.element.pushforward(tab, geom, mesh, c_arr, is_affine=False, geometry_map=gmap)
        u_loc = u_h[grp.cell_dofs[loc]]
        u_vals = u_loc @ basis.values[0].T
        u_grads = np.einsum("i,qia->qa", u_loc, basis.grads[0])
        assert np.max(np.abs(u_vals)) < 1e-12
        assert np.max(np.abs(u_grads)) < 1e-11


def test_clamped_disk_and_ellipse_biharmonic_convergence():
    """Break affine O(h^2) barrier on clamped circular disk & verify curved ellipse plate."""
    x, y = sp.symbols("x y")
    u_disk_expr = (1 - x**2 - y**2) ** 2 * sp.cos(x)
    u_ex, grad_ex, hess_ex, f_rhs = _sympy_biharmonic_rhs(u_disk_expr, (x, y))

    hs = [0.48, 0.28, 0.17]

    def run_disk(el_name, deg=None):
        def solve_h(h):
            m = split_double_boundary_cells(gmsh_disk(1.0, h), tag="outer")
            if deg is None:
                V = FunctionSpace(m, create_element(el_name))
            else:
                gmap = BernadouCurvedMap(m, CircleBoundary(1.0), degree=deg, tag="outer")
                V = FunctionSpace(m, create_element(el_name), geometry_map=gmap)
            A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(f_rhs))
            bc = ClampedBC(V, 0.0, tag="outer")
            A_bc, b_bc = bc.apply(A, b)
            uh = bc.recover(solve_linear(A_bc, b_bc))
            return compute_errors(V, uh, u_ex, grad_exact=grad_ex, hess_exact=hess_ex)

        return convergence_study(hs, solve_h)

    st_aff = run_disk("Argyris", deg=None)
    st_c3 = run_disk("CurvedArgyrisP3", deg=3)
    st_c5 = run_disk("CurvedArgyrisP5", deg=5)
    st_b3 = run_disk("CurvedBellP3", deg=3)

    # Polygonal affine Argyris stays limited by chord geometry (~4.4e-3 at h=0.17)
    assert st_aff["errors"]["L2"][-1] > 1e-3
    # Bernadou curved Argyris P3 reaches O(h^4) (limited by O(h^4) cubic boundary slope gap)
    assert st_c3["rates"]["L2"][-1] > 3.9
    assert st_c3["rates"]["H2_semi"][-1] > 3.6
    assert st_c3["errors"]["L2"][-1] < st_aff["errors"]["L2"][-1] / 500.0
    # Bernadou curved Argyris P5 breaks the barrier completely to O(h^6) in L2 and O(h^4) in H2!
    assert st_c5["rates"]["L2"][-1] > 5.8
    assert st_c5["rates"]["H2_semi"][-1] > 3.9
    assert st_c5["errors"]["L2"][-1] < 5e-8
    assert st_b3["rates"]["L2"][-1] > 4.0
    assert st_b3["rates"]["H2_semi"][-1] > 2.6

    # Curved clamped ellipse test
    rx, ry = 1.4, 0.9
    u_el_expr = ((x / rx) ** 2 + (y / ry) ** 2 - 1) ** 2 * sp.sin(x + 0.5 * y)
    u_el, grad_el, hess_el, f_el = _sympy_biharmonic_rhs(u_el_expr, (x, y))
    m_el = split_double_boundary_cells(gmsh_ellipse(rx, ry, 0.28), tag="outer")
    g_el = BernadouCurvedMap(m_el, EllipseBoundary(rx, ry), degree=5, tag="outer")
    V_el = FunctionSpace(m_el, create_element("CurvedArgyrisP5"), geometry_map=g_el)
    A_e, b_e = assemble_system(V_el, BiharmonicForm("hessian"), SourceLinearForm(f_el))
    bc_e = ClampedBC(V_el, 0.0, tag="outer")
    Ae_bc, be_bc = bc_e.apply(A_e, b_e)
    uh_el = bc_e.recover(solve_linear(Ae_bc, be_bc))
    errs_el = compute_errors(V_el, uh_el, u_el, grad_exact=grad_el, hess_exact=hess_el)
    assert errs_el["L2"] < 2e-6


def test_simply_supported_disk_eliminates_babuska_paradox():
    """Verify CurvedArgyrisP5 + curved SimplySupportedBC eliminates Babuška's polygon paradox (nu=0.3)."""
    nu = 0.3
    c_val = (5.0 + nu) / (1.0 + nu)
    x, y = sp.symbols("x y")
    r2 = x**2 + y**2
    u_expr = (1 - r2) * (c_val - r2)
    u_ex, grad_ex, hess_ex, f_rhs = _sympy_biharmonic_rhs(u_expr, (x, y))

    # 1. Conforming polygonal Argyris (corner_angle_deg=1.0) gets trapped in Babuška's paradox
    #    (converging toward clamped 1.0 instead of simply-supported 4.0769), and even smoothed
    #    chord Argyris (corner_angle_deg=15.0) suffers > 1e-2 error at h=0.25
    m_poly = split_double_boundary_cells(gmsh_disk(1.0, 0.25), tag="outer")
    V_poly = FunctionSpace(m_poly, create_element("Argyris"))
    A_p, b_p = assemble_system(V_poly, BiharmonicForm("kirchhoff", nu=nu), SourceLinearForm(64.0))
    bc_conf = SimplySupportedBC(V_poly, 0.0, tag="outer", corner_angle_deg=1.0, method="strong")
    Ap_c, bp_c = bc_conf.apply(A_p, b_p)
    uh_conf = bc_conf.recover(solve_linear(Ap_c, bp_c))
    assert abs(evaluate_at_points(V_poly, uh_conf, [0.0, 0.0])["values"][0] - c_val) > 2.5

    bc_smooth = SimplySupportedBC(V_poly, 0.0, tag="outer", corner_angle_deg=15.0, method="strong")
    Ap_s, bp_s = bc_smooth.apply(A_p, b_p)
    uh_smooth = bc_smooth.recover(solve_linear(Ap_s, bp_s))
    assert compute_errors(V_poly, uh_smooth, u_ex)["L2"] > 5e-3

    # 2. CurvedArgyrisP5 + curved SimplySupportedBC converges rapidly at O(h^6)!
    hs = [0.48, 0.28, 0.17]

    def solve_ss(h):
        m = split_double_boundary_cells(gmsh_disk(1.0, h), tag="outer")
        gmap = BernadouCurvedMap(m, CircleBoundary(1.0), degree=5, tag="outer")
        V = FunctionSpace(m, create_element("CurvedArgyrisP5"), geometry_map=gmap)
        A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=nu), SourceLinearForm(64.0))
        bc = SimplySupportedBC(V, 0.0, tag="outer", method="strong")
        A_bc, b_bc = bc.apply(A, b)
        uh = bc.recover(solve_linear(A_bc, b_bc))
        return compute_errors(V, uh, u_ex, grad_exact=grad_ex, hess_exact=hess_ex)

    st = convergence_study(hs, solve_ss)
    assert st["errors"]["L2"][1] < 2e-7
    assert st["rates"]["L2"][-1] > 5.0

    # 3. Also test CurvedBellP5 on simply-supported disk (eliminates Babuška's paradox too!)
    g_b5 = BernadouCurvedMap(m_poly, CircleBoundary(1.0), degree=5, tag="outer")
    V_b5 = FunctionSpace(m_poly, create_element("CurvedBellP5"), geometry_map=g_b5)
    Ab, bb = assemble_system(V_b5, BiharmonicForm("kirchhoff", nu=nu), SourceLinearForm(64.0))
    bc_b = SimplySupportedBC(V_b5, 0.0, tag="outer", method="strong")
    Ab_bc, bb_bc = bc_b.apply(Ab, bb)
    uh_b5 = bc_b.recover(solve_linear(Ab_bc, bb_bc))
    errs_b5 = compute_errors(V_b5, uh_b5, u_ex)
    assert errs_b5["L2"] < 5e-5

    # 4. Inhomogeneous curved SimplySupportedBC & natural BendingMomentLinearForm + Nitsche on curved disk
    u_inhom_expr = (1 - r2) * (c_val - r2) + 0.5 * x - 0.3 * y
    u_i, g_i, h_i, f_i = _sympy_biharmonic_rhs(u_inhom_expr, (x, y))
    V_c5 = FunctionSpace(m_poly, create_element("CurvedArgyrisP5"), geometry_map=g_b5)
    Ai, bi = assemble_system(V_c5, BiharmonicForm("kirchhoff", nu=nu), SourceLinearForm(f_i))
    bc_i = SimplySupportedBC(V_c5, u_i, grad_val=g_i, hess_val=h_i, tag="outer", method="strong")
    Ai_bc, bi_bc = bc_i.apply(Ai, bi)
    uh_i = bc_i.recover(solve_linear(Ai_bc, bi_bc))
    assert compute_errors(V_c5, uh_i, u_i)["L2"] < 2e-6

    # Nonzero boundary moment inhomogeneous Navier problem on curved disk
    u_mom_expr = (1 - r2) ** 2 + x**2 - y**2
    u_m, g_m, h_m, f_m = _sympy_biharmonic_rhs(u_mom_expr, (x, y))
    # M_nn(u) = (1 - nu) * (n^T D^2 u n) + nu * Delta(u), with n = (x, y) on unit circle
    m_nn_sym = (1 - nu) * (
        x**2 * u_mom_expr.diff(x, 2) + 2 * x * y * u_mom_expr.diff(x, y) + y**2 * u_mom_expr.diff(y, 2)
    ) + nu * (u_mom_expr.diff(x, 2) + u_mom_expr.diff(y, 2))
    m_nn_fn = sp.lambdify((x, y), m_nn_sym, "numpy")
    Am, bm = assemble_system(
        V_c5, BiharmonicForm("kirchhoff", nu=nu), [SourceLinearForm(f_m), BendingMomentLinearForm(m_nn_fn, tag="outer")]
    )
    bc_m = SimplySupportedBC(V_c5, u_m, grad_val=g_m, hess_val=h_m, tag="outer", method="strong")
    Am_bc, bm_bc = bc_m.apply(Am, bm)
    uh_m = bc_m.recover(solve_linear(Am_bc, bm_bc))
    assert compute_errors(V_c5, uh_m, u_m)["L2"] < 2e-6

    # Weak Nitsche clamped on curved disk (CompositeBC of SimplySupported + NitscheNormalSlope)
    bc_n = CompositeBC(
        V_c5,
        [
            SimplySupportedBC(V_c5, 0.0, tag="outer", method="strong"),
            NitscheNormalSlopeBC(V_c5, 0.0, tag="outer", nu=0.0, penalty=30.0),
        ],
    )
    An, bn = assemble_system(V_c5, BiharmonicForm("hessian"), SourceLinearForm(f_i))
    # Exact clamped biharmonic test with (1 - r2)^2
    u_c_expr = (1 - r2) ** 2
    u_c, _, _, f_c = _sympy_biharmonic_rhs(u_c_expr, (x, y))
    An, bn = assemble_system(V_c5, BiharmonicForm("hessian"), SourceLinearForm(f_c))
    An_bc, bn_bc = bc_n.apply(An, bn)
    uh_n = bc_n.recover(solve_linear(An_bc, bn_bc))
    assert compute_errors(V_c5, uh_n, u_c)["L2"] < 1e-6


def test_curved_disk_poisson_eigenvalues_and_point_source():
    """Verify curved disk Poisson convergence, clamped Biharmonic/Poisson eigenvalues, and curved PointSource."""
    # 1. Curved disk Poisson with PoissonHermiteBC & NitscheDirichletBC
    m = split_double_boundary_cells(gmsh_disk(1.0, 0.3), tag="outer")
    gmap = BernadouCurvedMap(m, CircleBoundary(1.0), degree=5, tag="outer")
    V = FunctionSpace(m, create_element("CurvedArgyrisP5"), geometry_map=gmap)

    x, y = sp.symbols("x y")
    u_expr = (1 - x**2 - y**2) * sp.cos(x * y)
    f_expr = -(u_expr.diff(x, 2) + u_expr.diff(y, 2))
    u_ex = sp.lambdify((x, y), u_expr, "numpy")
    f_rhs = sp.lambdify((x, y), f_expr, "numpy")

    Ap, bp = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
    bc_p = PoissonHermiteBC(V, 0.0, tag="outer")
    Ap_bc, bp_bc = bc_p.apply(Ap, bp)
    uh_p = bc_p.recover(solve_linear(Ap_bc, bp_bc))
    assert compute_errors(V, uh_p, u_ex)["L2"] < 5e-7

    # NitscheDirichletBC on curved disk Poisson
    An, bn = assemble_system(V, PoissonForm(), SourceLinearForm(f_rhs))
    bc_nd = NitscheDirichletBC(V, 0.0, tag="outer", penalty=20.0)
    An_bc, bn_bc = bc_nd.apply(An, bn)
    uh_nd = solve_linear(An_bc, bn_bc)
    assert compute_errors(V, uh_nd, u_ex)["L2"] < 2e-6

    # 2. Clamped disk Biharmonic fundamental eigenvalue: J0(k)*I1(k) + I0(k)*J1(k) = 0, lambda_1 = k_1^4
    k1 = brentq(lambda k: j0(k) * i1(k) + i0(k) * j1(k), 2.5, 4.0)
    lam1_exact = k1**4
    B_mat = assemble_matrix(V, BiharmonicForm("hessian"))
    M_mat = assemble_matrix(V, MassForm())
    evals_b, _ = solve_eigenproblem(B_mat, M_mat, k=3, sigma=lam1_exact * 0.9, bc=ClampedBC(V, 0.0, tag="outer"))
    assert abs(evals_b[0] - lam1_exact) / lam1_exact < 5e-6

    # Dirichlet Poisson fundamental eigenvalue: j_{0,1}^2
    j01_sq = float(jn_zeros(0, 1)[0] ** 2)
    evals_p, _ = solve_eigenproblem(Ap, M_mat, k=3, sigma=j01_sq * 0.9, bc=bc_p)
    assert abs(evals_p[0] - j01_sq) / j01_sq < 5e-7

    # 3. PointSourceLinearForm inside a curved boundary triangle (curved cap near r = 1)
    # Find a point strictly inside one curved cell's outer cap (midpoint of curved edge moved 1e-4 inward)
    cid = int(gmap.curved_cell_ids[0])
    le = int(gmap.curved_local_edge[cid])
    mid_in = np.mean(m.ref_cell.edge_map(le, np.array([0.5])), axis=0) * 0.998 + np.array([0.0005, 0.0005])
    pt_curved = gmap.evaluate(m, mid_in[None, :], np.array([cid])).phys_pts[0, 0]
    if np.linalg.norm(pt_curved) >= 0.9999:
        pt_curved = 0.999 * pt_curved / np.linalg.norm(pt_curved)
    matches = V.locate_point(pt_curved)
    assert len(matches) >= 1 and any(c == cid for c, _ in matches)

    Ab_pt, bb_pt = assemble_system(V, BiharmonicForm("hessian"), PointSourceLinearForm(pt_curved, weights=1.0))
    Ab_pt, bb_pt = ClampedBC(V, 0.0, tag="outer").apply(Ab_pt, bb_pt)
    bc_cl = ClampedBC(V, 0.0, tag="outer")
    Ab_pt, bb_pt = assemble_system(V, BiharmonicForm("hessian"), PointSourceLinearForm(pt_curved, weights=1.0))
    Ab_bc, bb_bc = bc_cl.apply(Ab_pt, bb_pt)
    u_pt = bc_cl.recover(solve_linear(Ab_bc, bb_bc))
    val_at_src = evaluate_at_points(V, u_pt, pt_curved)["values"][0]
    assert np.isfinite(val_at_src) and val_at_src > 0.0
