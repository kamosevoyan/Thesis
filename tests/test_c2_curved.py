"""Comprehensive tests for Zenisek/Bernadou curved C2 elements (deg=5 & deg=7), D^3 maps, and curved PDEs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    ImplicitBoundary,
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
    create_element,
    evaluate_at_points,
    evaluate_solution,
    list_elements,
    plot_basis_matplotlib,
    plot_basis_plotly,
    plot_solution_matplotlib,
    plot_solution_plotly,
    solve_eigenproblem,
    solve_linear,
)
from fem.elements.c2_curved import _basic_dubiner_c2_data
from fem.elements.c2_elements import ZenisekP9
from fem.mesh import Mesh, gmsh_disk, gmsh_ellipse, split_double_boundary_cells
from fem.reference.quadrature import triangle_quadrature
from fem.transforms import AffineMap
from fem.transforms.jets import eval_interior_delta_basis, physical_basis_taylor_jet
from tests.test_c1_curved import _invert_point_on_cell, _single_curved_cell, _sympy_biharmonic_rhs


def _eval_dofs_exact_c2_curved(expr, vars_xy, space: FunctionSpace) -> np.ndarray:
    """Evaluate exact global C4+d2n/dn DOF vector for arbitrary smooth SymPy expression."""
    x, y = vars_xy
    mesh = space.mesh
    u = np.zeros(space.n_dofs, dtype=np.float64)

    deriv_map: dict[str, tuple[int, int]] = {
        "ux": (1, 0),
        "uy": (0, 1),
        "uxx": (2, 0),
        "uxy": (1, 1),
        "uyy": (0, 2),
        "uxxx": (3, 0),
        "uxxy": (2, 1),
        "uxyy": (1, 2),
        "uyyy": (0, 3),
        "uxxxx": (4, 0),
        "uxxxy": (3, 1),
        "uxxyy": (2, 2),
        "uxyyy": (1, 3),
        "uyyyy": (0, 4),
    }
    fns: dict[tuple[int, int], object] = {(0, 0): sp.lambdify((x, y), expr, "numpy")}
    for a, b in deriv_map.values():
        fns[(a, b)] = sp.lambdify((x, y), expr.diff(x, a, y, b), "numpy")

    edge_normals_3pt = None
    if hasattr(space.geometry_map, "curved_edge_unit_normals_at"):
        all_e = np.arange(mesh.n_edges, dtype=np.int64)
        edge_normals_3pt = space.geometry_map.curved_edge_unit_normals_at(
            all_e, np.array([1.0 / 3.0, 0.5, 2.0 / 3.0], dtype=np.float64)
        )

    for d in range(space.n_dofs):
        px, py = float(space.dof_coords[d, 0]), float(space.dof_coords[d, 1])
        dt = str(space.dof_types[d])
        if dt == "u" or dt.startswith("u_"):
            u[d] = float(fns[(0, 0)](px, py))
        elif dt in deriv_map:
            u[d] = float(fns[deriv_map[dt]](px, py))
        elif dt in ("dn", "d2n_1/3", "d2n_2/3"):
            eid = int(space.dof_entity_id[d])
            s_idx = {"d2n_1/3": 0, "dn": 1, "d2n_2/3": 2}[dt]
            if edge_normals_3pt is not None:
                nx, ny = float(edge_normals_3pt[eid, s_idx, 0]), float(edge_normals_3pt[eid, s_idx, 1])
            else:
                nx, ny = float(mesh.edge_normals[eid, 0]), float(mesh.edge_normals[eid, 1])
            if dt == "dn":
                u[d] = nx * float(fns[(1, 0)](px, py)) + ny * float(fns[(0, 1)](px, py))
            else:
                u[d] = (
                    (nx * nx) * float(fns[(2, 0)](px, py))
                    + (2.0 * nx * ny) * float(fns[(1, 1)](px, py))
                    + (ny * ny) * float(fns[(0, 2)](px, py))
                )
        else:
            raise ValueError(f"Unhandled dof_type '{dt}' in curved C2 test.")
    return u


def test_curved_zenisek_registry_and_dubiner_basis():
    """Verify CurvedZenisekP5/P7 metadata, registry alias, Dubiner delta precision, and reference D3 FD."""
    assert "CurvedZenisekP5" in list_elements()
    assert "CurvedZenisekP7" in list_elements()

    el_default = create_element("CurvedZenisek")
    assert isinstance(el_default, type(create_element("CurvedZenisekP7")))
    with pytest.raises(ValueError):
        create_element("CurvedZenisek", geo_degree=3)

    for el_name, n_dofs, d_ref, q_ord in (("CurvedZenisekP5", 99, 17, 34), ("CurvedZenisekP7", 145, 21, 42)):
        el = create_element(el_name)
        assert el.n_dofs == n_dofs
        assert el.degree == 9
        assert el.max_supported_deriv == 3
        assert el.default_quad_order == q_ord
        assert el.straight_companion is ZenisekP9
        C_dub = _basic_dubiner_c2_data(d_ref)
        assert C_dub.shape == ((d_ref + 1) * (d_ref + 2) // 2,) * 2
        assert np.all(np.isfinite(C_dub))

        # Reference tabulation D3 vs central FD of reference Hessians
        pt = np.array([[0.27, 0.31]], dtype=np.float64)
        tab0 = el.tabulate(pt, max_deriv=3)
        eps = 1e-5
        for ax in range(2):
            sft = np.zeros((1, 2), dtype=np.float64)
            sft[0, ax] = eps
            hp = el.tabulate(pt + sft, max_deriv=2).hess[0]
            hm = el.tabulate(pt - sft, max_deriv=2).hess[0]
            d3_fd = (hp - hm) / (2.0 * eps)
            scale = max(1.0, float(np.max(np.abs(tab0.d3[0, :, :, :, ax]))))
            assert np.max(np.abs(tab0.d3[0, :, :, :, ax] - d3_fd)) < 1e-7 * scale


def test_boundary_curves_c2_and_bernadou_deg7_area_d3():
    """Verify C2 curve Hermite/arc-curvature data, deg=7 map O(h^8) disk area, and non-affine D3 pushforward."""
    rx, ry = 1.4, 0.9
    el_b = EllipseBoundary(rx, ry)
    pt = np.array([rx * np.cos(0.7), ry * np.sin(0.7)], dtype=np.float64)
    _, _, kappa, kp, kpp = el_b.vertex_c2_geometry(pt)

    imp_e = ImplicitBoundary(
        lambda x, y: (x / rx) ** 2 + (y / ry) ** 2 - 1.0,
        lambda x, y: (2.0 * x / (rx**2), 2.0 * y / (ry**2)),
        lambda x, y: (2.0 / (rx**2), 0.0, 2.0 / (ry**2)),
    )
    _, _, k_i, kp_i, kpp_i = imp_e.vertex_c2_geometry(pt)
    assert abs(k_i - kappa) < 1e-13
    assert abs(kp_i - kp) < 1e-5
    assert abs(kpp_i - kpp) < 1e-4

    # ParametricBoundary with & without explicit dddchi
    par_exact = ParametricBoundary(
        lambda s: np.array([rx * np.cos(s), ry * np.sin(s)]),
        lambda s: np.array([-rx * np.sin(s), ry * np.cos(s)]),
        lambda s: np.array([-rx * np.cos(s), -ry * np.sin(s)]),
        lambda p: float(np.arctan2(p[1] / ry, p[0] / rx)),
        period=2.0 * np.pi,
        dddchi=lambda s: np.array([rx * np.sin(s), -ry * np.cos(s)]),
    )
    par_fd = ParametricBoundary(
        par_exact.chi, par_exact.dchi, par_exact.ddchi, par_exact.invert, period=par_exact.period
    )
    p1 = par_exact.chi(0.2)
    p2 = par_exact.chi(0.55)
    for arr_e, arr_f in zip(par_exact.edge_hermite_c2_data(p1, p2), par_fd.edge_hermite_c2_data(p1, p2)):
        assert np.max(np.abs(arr_e - arr_f)) < 1e-10

    # Degree-7 Bernadou map geometry across all 3 curved-edge rotations
    s = np.linspace(0.0, 1.0, 15)
    for le in range(3):
        mesh, crv = _single_curved_cell(le)
        gmap = BernadouCurvedMap(mesh, crv, degree=7, tag="outer")
        assert int(gmap.curved_local_edge[0]) == le
        for edge_i in range(3):
            pts_ref = mesh.ref_cell.edge_map(edge_i, s)
            geom = gmap.evaluate(mesh, pts_ref, compute_hess=True, compute_d3=True)
            assert np.all(geom.det_J > 0.0)
            assert geom.D3_F is not None
            if edge_i != le:
                aff = AffineMap().evaluate(mesh, pts_ref)
                assert np.max(np.abs(geom.phys_pts - aff.phys_pts)) < 1e-14
            else:
                radii = np.linalg.norm(geom.phys_pts[0], axis=-1)
                assert np.max(np.abs(radii - 1.0)) < 5e-10

    # O(h^8) unit disk area convergence for degree=7 BernadouCurvedMap
    hs = [0.4, 0.2, 0.1]
    h_act, errs = [], []
    curve = CircleBoundary(radius=1.0)
    for h in hs:
        m = split_double_boundary_cells(gmsh_disk(1.0, h), tag="outer")
        h_act.append(float(m.edge_lengths[m.facet_tags["outer"] & m.is_boundary_edge].mean()))
        V7 = FunctionSpace(m, create_element("P1"), geometry_map=BernadouCurvedMap(m, curve, degree=7, tag="outer"))
        errs.append(abs(np.pi - compute_domain_measure(V7, quad_order=16)))
    rate = float(np.log(errs[-2] / errs[-1]) / np.log(h_act[-2] / h_act[-1]))
    assert rate > 7.8
    assert errs[-1] < 1e-13

    # Non-affine D3 pushforward accuracy across all 3 curved local edges for P5 and P7
    ref_pt = np.array([[0.31, 0.27]], dtype=np.float64)
    eps = 1e-5
    c_arr = np.array([0], dtype=np.int64)
    for deg, el_name in ((5, "CurvedZenisekP5"), (7, "CurvedZenisekP7")):
        el = create_element(el_name)
        for le in range(3):
            m1, crv = _single_curved_cell(le)
            gmap = BernadouCurvedMap(m1, crv, degree=deg, tag="outer")
            geom = gmap.evaluate(m1, ref_pt, c_arr, compute_hess=True, compute_d3=True)
            tab = el.tabulate(ref_pt, max_deriv=3)
            basis = el.pushforward(tab, geom, m1, c_arr, is_affine=False, geometry_map=gmap)
            assert basis.d3 is not None
            x0 = geom.phys_pts[0, 0]

            d3_fd = np.empty((el.n_dofs, 2, 2, 2), dtype=np.float64)
            for ax in range(2):
                shift = np.zeros(2, dtype=np.float64)
                shift[ax] = eps
                rp_p = _invert_point_on_cell(gmap, m1, 0, x0 + shift)
                rp_m = _invert_point_on_cell(gmap, m1, 0, x0 - shift)
                gp = gmap.evaluate(m1, rp_p[None, :], c_arr, compute_hess=True)
                gm = gmap.evaluate(m1, rp_m[None, :], c_arr, compute_hess=True)
                bp = el.pushforward(
                    el.tabulate(rp_p[None, :], max_deriv=2), gp, m1, c_arr, is_affine=False, geometry_map=gmap
                )
                bm = el.pushforward(
                    el.tabulate(rp_m[None, :], max_deriv=2), gm, m1, c_arr, is_affine=False, geometry_map=gmap
                )
                d3_fd[:, :, :, ax] = (bp.hess[0, 0] - bm.hess[0, 0]) / (2.0 * eps)

            scale = max(1.0, float(np.max(np.abs(basis.d3[0, 0]))))
            assert np.max(np.abs(basis.d3[0, 0] - d3_fd)) < 2e-6 * scale


@pytest.mark.parametrize("el_name,deg,c2_tol", [("CurvedZenisekP5", 5, 5e-6), ("CurvedZenisekP7", 7, 5e-5)])
def test_straight_to_curved_c2_continuity_and_zero_trace(el_name, deg, c2_tol):
    """Verify global C0/C1/C2 continuity across curved-to-straight edges, linear exactness, and clamped zero trace."""
    mesh = split_double_boundary_cells(gmsh_disk(1.0, 0.42), tag="outer")
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=deg, tag="outer")
    V = FunctionSpace(mesh, create_element(el_name), geometry_map=gmap)
    assert V.is_mixed

    rng = np.random.default_rng(19)
    u_rand = rng.standard_normal(V.n_dofs)
    s_edge = np.linspace(0.06, 0.94, 11)
    aff_map = AffineMap()

    int_edges = np.where(~mesh.is_boundary_edge)[0]
    cp = mesh.edge_to_cells[int_edges, 0]
    cn = mesh.edge_to_cells[int_edges, 1]
    lep = mesh.edge_local_idx[int_edges, 0]
    len_ = mesh.edge_local_idx[int_edges, 1]
    flip = mesh.cell_edge_signs[cp, lep] != mesh.cell_edge_signs[cn, len_]

    checked_mixed = 0
    max_d3_jump = 0.0
    for k in range(len(int_edges)):
        c1, c2 = int(cp[k]), int(cn[k])
        grp1, loc1 = V.cell_group_for(c1)
        grp2, loc2 = V.cell_group_for(c2)
        if grp1.is_affine != grp2.is_affine:
            checked_mixed += 1

        rp = mesh.ref_cell.edge_map(int(lep[k]), s_edge)
        rn = mesh.ref_cell.edge_map(int(len_[k]), (1.0 - s_edge) if flip[k] else s_edge)
        gp = (aff_map if grp1.is_affine else gmap).evaluate(
            mesh, rp, np.array([c1]), compute_hess=True, compute_d3=True
        )
        gn = (aff_map if grp2.is_affine else gmap).evaluate(
            mesh, rn, np.array([c2]), compute_hess=True, compute_d3=True
        )
        assert np.max(np.abs(gp.phys_pts - gn.phys_pts)) < 1e-13

        bp = grp1.element.pushforward(
            grp1.element.tabulate(rp, max_deriv=3),
            gp,
            mesh,
            np.array([c1]),
            is_affine=grp1.is_affine,
            geometry_map=gmap,
        )
        bn = grp2.element.pushforward(
            grp2.element.tabulate(rn, max_deriv=3),
            gn,
            mesh,
            np.array([c2]),
            is_affine=grp2.is_affine,
            geometry_map=gmap,
        )
        u1_loc = u_rand[grp1.cell_dofs[loc1]]
        u2_loc = u_rand[grp2.cell_dofs[loc2]]

        up = np.einsum("i,qi->q", u1_loc, bp.values[0])
        un = np.einsum("i,qi->q", u2_loc, bn.values[0])
        gp_v = np.einsum("i,qia->qa", u1_loc, bp.grads[0])
        gn_v = np.einsum("i,qia->qa", u2_loc, bn.grads[0])
        hp_v = np.einsum("i,qiab->qab", u1_loc, bp.hess[0])
        hn_v = np.einsum("i,qiab->qab", u2_loc, bn.hess[0])
        d3p_v = np.einsum("i,qiabd->qabd", u1_loc, bp.d3[0])
        d3n_v = np.einsum("i,qiabd->qabd", u2_loc, bn.d3[0])

        assert np.max(np.abs(up - un)) < 1e-10
        assert np.max(np.abs(gp_v - gn_v)) < 1e-7
        assert np.max(np.abs(hp_v - hn_v)) < c2_tol
        max_d3_jump = max(max_d3_jump, float(np.max(np.abs(d3p_v - d3n_v))))

    assert checked_mixed > 0
    assert max_d3_jump > 1.0  # C2 element is only C2 across edges; d3 generically jumps

    # Exact linear function reproduction across mixed curved/straight mesh
    x, y = sp.symbols("x y")
    lin_expr = 1.25 + 2.5 * x - 3.75 * y
    u_lin = _eval_dofs_exact_c2_curved(lin_expr, (x, y), V)
    lin_errs = compute_errors(
        V,
        u_lin,
        lambda xv, yv: 1.25 + 2.5 * xv - 3.75 * yv,
        grad_exact=lambda xv, yv: (2.5 + 0.0 * xv, -3.75 + 0.0 * yv),
    )
    assert lin_errs["L2"] < 1e-11
    assert lin_errs["H1_semi"] < 1e-8

    # ClampedBC(0) enforces u == 0 and grad(u) == 0 identically along curved Gamma_h
    A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(1.0))
    bc = ClampedBC(V, 0.0, tag="outer")
    A_bc, b_bc = bc.apply(A, b)
    uh_cl = bc.recover(solve_linear(A_bc, b_bc, preconditioner="jacobi"))
    bnd_edges = np.where(mesh.facet_tags["outer"] & mesh.is_boundary_edge)[0]
    for eid in bnd_edges:
        cid = int(mesh.edge_to_cells[eid, 0])
        le = int(mesh.edge_local_idx[eid, 0])
        grp, loc = V.cell_group_for(cid)
        ref_s = mesh.ref_cell.edge_map(le, s_edge)
        c_arr = np.array([cid], dtype=np.int64)
        geom = gmap.evaluate(mesh, ref_s, c_arr)
        basis = grp.element.pushforward(
            grp.element.tabulate(ref_s, max_deriv=1), geom, mesh, c_arr, is_affine=False, geometry_map=gmap
        )
        u_loc = uh_cl[grp.cell_dofs[loc]]
        assert np.max(np.abs(u_loc @ basis.values[0].T)) < 1e-11
        assert np.max(np.abs(np.einsum("i,qia->qa", u_loc, basis.grads[0]))) < 5e-9


def test_curved_c2_single_edge_interpolation_rates():
    """Verify O(h^10) interior polynomial-degree approximation rates on Bernadou degree 5 and 7 cells."""
    x, y = sp.symbols("x y")
    u_expr = sp.cos(5.0 * x) * sp.sin(4.5 * y)
    u_fn = sp.lambdify((x, y), u_expr, "numpy")
    eval_ref = np.array([[0.35, 0.35]], dtype=np.float64)
    hs = [0.6, 0.35, 0.2]
    crv = CircleBoundary(radius=1.0)

    for deg, el_name, min_rate, max_err in ((5, "CurvedZenisekP5", 8.0, 1e-9), (7, "CurvedZenisekP7", 8.0, 1e-9)):
        el = create_element(el_name)
        errs = []
        for h in hs:
            t1, t2 = 0.4 - 0.5 * h, 0.4 + 0.5 * h
            a1 = np.array([np.cos(t1), np.sin(t1)], dtype=np.float64)
            a2 = np.array([np.cos(t2), np.sin(t2)], dtype=np.float64)
            a3 = 0.5 * (a1 + a2) * (1.0 - 0.8 * h)
            m = Mesh(
                points=np.array([a3, a1, a2]),
                cells=np.array([[0, 1, 2]], dtype=np.int64),
                cell_type="triangle",
                boundary_facets={"outer": np.array([[1, 2]], dtype=np.int64)},
            )
            gmap = BernadouCurvedMap(m, crv, degree=deg, tag="outer")
            Vs = FunctionSpace(m, el, geometry_map=gmap)
            u_interp = _eval_dofs_exact_c2_curved(u_expr, (x, y), Vs)
            ev = evaluate_solution(Vs, u_interp, eval_ref, max_deriv=3)
            pt = ev["phys_pts"][0, 0]
            errs.append(abs(float(u_fn(pt[0], pt[1])) - float(ev["values"][0, 0])))
        rate = float(np.log(errs[-2] / errs[-1]) / np.log(hs[-2] / hs[-1]))
        assert rate > min_rate
        assert errs[-1] < max_err


def test_curved_c2_clamped_disk_ellipse_and_babuska_paradox():
    """Verify optimal high-order convergence on clamped disk/ellipse and Babuška paradox elimination."""
    x, y = sp.symbols("x y")
    u_expr = (1 - x**2 - y**2) ** 2 * sp.sin(5 * x) * sp.cos(5 * y)
    u_ex, grad_ex, hess_ex, f_rhs = _sympy_biharmonic_rhs(u_expr, (x, y))
    d3_ex = lambda xx, yy: (
        sp.lambdify((x, y), u_expr.diff(x, 3), "numpy")(xx, yy),
        sp.lambdify((x, y), u_expr.diff(x, 2, y, 1), "numpy")(xx, yy),
        sp.lambdify((x, y), u_expr.diff(x, 1, y, 2), "numpy")(xx, yy),
        sp.lambdify((x, y), u_expr.diff(y, 3), "numpy")(xx, yy),
    )

    hs = [0.75, 0.45, 0.28]

    def run_disk(el_name: str, deg: int | None):
        h_bnd, l2_errs, h3_errs = [], [], []
        for h in hs:
            m = split_double_boundary_cells(gmsh_disk(1.0, h), tag="outer")
            h_bnd.append(float(m.edge_lengths[m.facet_tags["outer"] & m.is_boundary_edge].mean()))
            if deg is None:
                V = FunctionSpace(m, create_element(el_name))
            else:
                gmap = BernadouCurvedMap(m, CircleBoundary(1.0), degree=deg, tag="outer")
                V = FunctionSpace(m, create_element(el_name), geometry_map=gmap)
            A, b = assemble_system(V, BiharmonicForm("hessian"), SourceLinearForm(f_rhs))
            bc = ClampedBC(V, 0.0, tag="outer")
            A_bc, b_bc = bc.apply(A, b)
            uh = bc.recover(solve_linear(A_bc, b_bc, preconditioner="jacobi"))
            errs = compute_errors(V, uh, u_ex, grad_exact=grad_ex, hess_exact=hess_ex, d3_exact=d3_ex)
            l2_errs.append(errs["L2"])
            h3_errs.append(errs["H3_semi"])
        l2_rate = float(np.log(l2_errs[-2] / l2_errs[-1]) / np.log(h_bnd[-2] / h_bnd[-1]))
        h3_rate = float(np.log(h3_errs[-2] / h3_errs[-1]) / np.log(h_bnd[-2] / h_bnd[-1]))
        return l2_errs, h3_errs, l2_rate, h3_rate

    l2_aff, _, _, _ = run_disk("Zenisek", None)
    l2_c5, _, rate_c5, h3_rate_c5 = run_disk("CurvedZenisekP5", 5)
    l2_c7, _, rate_c7, h3_rate_c7 = run_disk("CurvedZenisekP7", 7)

    # Polygonal straight Zenisek stalls due to O(h^2) chord boundary mismatch (> 1e-3)
    assert l2_aff[-1] > 1e-3
    # Curved C2 triangles break the polygonal barrier completely to ~O(h^9+) in L2 and O(h^6+) in H3!
    assert rate_c5 > 8.0 and l2_c5[-1] < 5e-8 and h3_rate_c5 > 5.5
    assert rate_c7 > 8.0 and l2_c7[-1] < 5e-8 and h3_rate_c7 > 5.5

    # Clamped curved ellipse test with CurvedZenisekP7
    rx, ry = 1.4, 0.9
    u_el_expr = ((x / rx) ** 2 + (y / ry) ** 2 - 1) ** 2 * sp.sin(x + 0.5 * y)
    u_el, grad_el, hess_el, f_el = _sympy_biharmonic_rhs(u_el_expr, (x, y))
    m_el = split_double_boundary_cells(gmsh_ellipse(rx, ry, 0.35), tag="outer")
    g_el = BernadouCurvedMap(m_el, EllipseBoundary(rx, ry), degree=7, tag="outer")
    V_el = FunctionSpace(m_el, create_element("CurvedZenisekP7"), geometry_map=g_el)
    Ae, be = assemble_system(V_el, BiharmonicForm("hessian"), SourceLinearForm(f_el))
    bc_e = ClampedBC(V_el, 0.0, tag="outer")
    Ae_bc, be_bc = bc_e.apply(Ae, be)
    uh_el = bc_e.recover(solve_linear(Ae_bc, be_bc, preconditioner="jacobi"))
    errs_el = compute_errors(V_el, uh_el, u_el, grad_exact=grad_el, hess_exact=hess_el)
    assert errs_el["L2"] < 5e-9
    assert errs_el["H2_semi"] < 1e-6

    # SimplySupportedBC (Navier nu=0.3) eliminates Babuška's paradox cleanly
    nu = 0.3
    c_val = (5.0 + nu) / (1.0 + nu)
    r2 = x**2 + y**2
    u_ss_expr = (1 - r2) * (c_val - r2)
    u_ss, g_ss, h_ss, _ = _sympy_biharmonic_rhs(u_ss_expr, (x, y))
    m_d = split_double_boundary_cells(gmsh_disk(1.0, 0.35), tag="outer")
    V_poly = FunctionSpace(m_d, create_element("Zenisek"))
    A_p, b_p = assemble_system(V_poly, BiharmonicForm("kirchhoff", nu=nu), SourceLinearForm(64.0))
    bc_poly = SimplySupportedBC(V_poly, 0.0, tag="outer", corner_angle_deg=1.0, method="strong")
    Ap_c, bp_c = bc_poly.apply(A_p, b_p)
    uh_poly = bc_poly.recover(solve_linear(Ap_c, bp_c, preconditioner="jacobi"))
    assert abs(float(evaluate_at_points(V_poly, uh_poly, [0.0, 0.0])["values"][0]) - c_val) > 2.5

    for deg, el_name, tol in ((5, "CurvedZenisekP5", 5e-7), (7, "CurvedZenisekP7", 1e-7)):
        g_d = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=deg, tag="outer")
        V_ss = FunctionSpace(m_d, create_element(el_name), geometry_map=g_d)
        As, bs = assemble_system(V_ss, BiharmonicForm("kirchhoff", nu=nu), SourceLinearForm(64.0))
        bc_ss = SimplySupportedBC(V_ss, 0.0, tag="outer", method="strong")
        As_bc, bs_bc = bc_ss.apply(As, bs)
        uh_ss = bc_ss.recover(solve_linear(As_bc, bs_bc, preconditioner="jacobi"))
        assert compute_errors(V_ss, uh_ss, u_ss)["L2"] < tol

    # Inhomogeneous Navier + BendingMomentLinearForm + NitscheNormalSlope on curved disk
    u_mom_expr = (1 - r2) ** 2 + x**2 - y**2
    u_m, g_m, h_m, f_m = _sympy_biharmonic_rhs(u_mom_expr, (x, y))
    m_nn_sym = (1 - nu) * (
        x**2 * u_mom_expr.diff(x, 2) + 2 * x * y * u_mom_expr.diff(x, y) + y**2 * u_mom_expr.diff(y, 2)
    ) + nu * (u_mom_expr.diff(x, 2) + u_mom_expr.diff(y, 2))
    m_nn_fn = sp.lambdify((x, y), m_nn_sym, "numpy")
    g_d5 = BernadouCurvedMap(m_d, CircleBoundary(1.0), degree=5, tag="outer")
    V_m = FunctionSpace(m_d, create_element("CurvedZenisekP5"), geometry_map=g_d5)
    Am, bm = assemble_system(
        V_m, BiharmonicForm("kirchhoff", nu=nu), [SourceLinearForm(f_m), BendingMomentLinearForm(m_nn_fn, tag="outer")]
    )
    bc_m = SimplySupportedBC(V_m, u_m, grad_val=g_m, hess_val=h_m, tag="outer", method="strong")
    Am_bc, bm_bc = bc_m.apply(Am, bm)
    uh_m = bc_m.recover(solve_linear(Am_bc, bm_bc, preconditioner="jacobi"))
    assert compute_errors(V_m, uh_m, u_m)["L2"] < 5e-6


def test_curved_c2_poisson_eigenvalues_jets_point_source_and_viz():
    """Verify curved Poisson strong/Nitsche, eigenvalues, d3 jets, point sources, and D3 viz."""
    m = split_double_boundary_cells(gmsh_disk(1.0, 0.4), tag="outer")
    gmap7 = BernadouCurvedMap(m, CircleBoundary(1.0), degree=7, tag="outer")
    V7 = FunctionSpace(m, create_element("CurvedZenisekP7"), geometry_map=gmap7)

    x, y = sp.symbols("x y")
    u_expr = (1 - x**2 - y**2) * sp.cos(x * y)
    f_expr = -(u_expr.diff(x, 2) + u_expr.diff(y, 2))
    u_ex = sp.lambdify((x, y), u_expr, "numpy")
    f_rhs = sp.lambdify((x, y), f_expr, "numpy")
    d3_ex = lambda xx, yy: (
        sp.lambdify((x, y), u_expr.diff(x, 3), "numpy")(xx, yy),
        sp.lambdify((x, y), u_expr.diff(x, 2, y, 1), "numpy")(xx, yy),
        sp.lambdify((x, y), u_expr.diff(x, 1, y, 2), "numpy")(xx, yy),
        sp.lambdify((x, y), u_expr.diff(y, 3), "numpy")(xx, yy),
    )

    Ap, bp = assemble_system(V7, PoissonForm(), SourceLinearForm(f_rhs))
    bc_p = PoissonHermiteBC(V7, 0.0, tag="outer")
    Ap_bc, bp_bc = bc_p.apply(Ap, bp)
    uh_p = bc_p.recover(solve_linear(Ap_bc, bp_bc, preconditioner="jacobi"))
    errs_p = compute_errors(V7, uh_p, u_ex, d3_exact=d3_ex)
    assert errs_p["L2"] < 1e-9
    assert errs_p["H3_semi"] < 5e-4

    An, bn = NitscheDirichletBC(V7, 0.0, tag="outer", penalty=30.0).apply(Ap, bp)
    uh_n = solve_linear(An, bn, preconditioner="jacobi")
    assert compute_errors(V7, uh_n, u_ex)["L2"] < 1e-9

    # Degree-5 vs Degree-7 Poisson contrast: P7 gains ~1000x over P5 when boundary slope != 0
    gmap5 = BernadouCurvedMap(m, CircleBoundary(1.0), degree=5, tag="outer")
    V5 = FunctionSpace(m, create_element("CurvedZenisekP5"), geometry_map=gmap5)
    Ap5, bp5 = assemble_system(V5, PoissonForm(), SourceLinearForm(f_rhs))
    bc5 = PoissonHermiteBC(V5, 0.0, tag="outer")
    uh5 = bc5.recover(solve_linear(*bc5.apply(Ap5, bp5), preconditioner="jacobi"))
    err5 = compute_errors(V5, uh5, u_ex)["L2"]
    assert errs_p["L2"] < err5 / 100.0

    # Fundamental disk eigenvalues: Poisson j_{0,1}^2 & clamped Biharmonic k_1^4
    M_mat = assemble_matrix(V7, MassForm())
    j01_sq = float(jn_zeros(0, 1)[0] ** 2)
    evals_p, _ = solve_eigenproblem(Ap, M_mat, k=2, sigma=j01_sq * 0.9, bc=bc_p)
    assert abs(evals_p[0] - j01_sq) / j01_sq < 5e-8

    k1 = brentq(lambda k: j0(k) * i1(k) + i0(k) * j1(k), 2.5, 4.0)
    lam1 = k1**4
    B_mat = assemble_matrix(V7, BiharmonicForm("hessian"))
    evals_b, _ = solve_eigenproblem(B_mat, M_mat, k=2, sigma=lam1 * 0.9, bc=ClampedBC(V7, 0.0, tag="outer"))
    assert abs(evals_b[0] - lam1) / lam1 < 5e-8

    # Non-affine physical_basis_taylor_jet(order=3) & eval_interior_delta_basis on a curved cell
    cid_c = int(gmap7.curved_cell_ids[0])
    ref_pt = np.array([0.25, 0.25], dtype=np.float64)
    pt_phys = evaluate_solution(V7, uh_p, ref_pt[None, :])["phys_pts"][cid_c, 0]
    C_jet, spec = physical_basis_taylor_jet(V7.element, m, cid_c, ref_pt, order=3, is_affine=False, geometry_map=gmap7)
    grp_c, loc_c = V7.cell_group_for(cid_c)
    u_loc = uh_p[grp_c.cell_dofs[loc_c]]
    d3_jet = float(np.dot(u_loc, C_jet[:, spec.exp_to_idx[(3, 0)]] * 6.0))
    d3_ev = float(evaluate_at_points(V7, uh_p, pt_phys, max_deriv=3)["d3"][0, 0, 0, 0])
    d3_exact_val = float(sp.lambdify((x, y), u_expr.diff(x, 3), "numpy")(pt_phys[0], pt_phys[1]))
    assert abs(d3_jet - d3_ev) < 1e-8
    assert abs(d3_jet - d3_exact_val) < 2e-5
    assert abs(d3_ev - d3_exact_val) < 2e-5

    vals_delta, dofs_delta = eval_interior_delta_basis(V7, cid_c, ref_pt, "multi_index", 3, multi_index=(3, 0))
    assert abs(float(np.dot(uh_p[dofs_delta], vals_delta)) - (-d3_ev)) < 1e-8

    # Curved PointSourceLinearForm with Laplacian-free Green's check on CurvedZenisekP5
    ps_src = PointSourceLinearForm(np.array([0.2, -0.15]), weights=1.0, deriv_order=0)
    Ap5_ps, bp5_ps = assemble_system(V5, BiharmonicForm("hessian"), ps_src)
    uh_ps = ClampedBC(V5, 0.0, tag="outer").recover(
        solve_linear(*ClampedBC(V5, 0.0, tag="outer").apply(Ap5_ps, bp5_ps), preconditioner="jacobi")
    )
    assert np.isfinite(float(evaluate_at_points(V5, uh_ps, [0.2, -0.15])["values"][0]))

    # D3 visualization smoke tests on curved C2 solution & basis
    for comp in ("dxxx", "d_lap_x", "grad_lap_norm"):
        fig_p = plot_solution_plotly(V5, uh5, subdivisions=3, component=comp)
        assert len(fig_p.data) >= 1
        fig_m = plot_solution_matplotlib(V5, uh5, subdivisions=3, kind="2d", component=comp)
        plt.close(fig_m)

    b_m = plot_basis_matplotlib("CurvedZenisekP5", basis_indices=[0, 45], subdivisions=3, cols=2, component="dxxx")
    plt.close(b_m)
    b_p = plot_basis_plotly("CurvedZenisekP5", basis_indices=[0], subdivisions=3, cols=1, component="dxxx")
    assert len(b_p.data) >= 2
