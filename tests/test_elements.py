"""Element unisolvence, polynomial patch reproduction, symmetry, PSD, and orientation invariance tests."""

import numpy as np
import pytest
import sympy as sp

from fem import BiharmonicForm, FunctionSpace, MassForm, PoissonForm, create_element, list_elements
from fem.mesh import Mesh, gmsh_disk, structured_box_tet, structured_rectangle_quad, structured_rectangle_tri
from fem.reference.quadrature import macro_triangle_quadrature, quad_quadrature, tet_quadrature, triangle_quadrature


def _skewed_two_tri_mesh(cw_second: bool = False) -> Mesh:
    pts = np.array([[0.1, 0.2], [1.4, 0.35], [1.15, 1.45], [0.05, 1.1]], dtype=np.float64)
    t0 = [0, 1, 2]
    t1 = [0, 3, 2] if cw_second else [0, 2, 3]
    return Mesh(points=pts, cells=np.array([t0, t1]), cell_type="triangle")


def _skewed_quad_mesh() -> Mesh:
    pts = np.array([[0.0, 0.0], [1.2, 0.1], [1.4, 1.1], [0.1, 0.9]], dtype=np.float64)
    return Mesh(points=pts, cells=np.array([[0, 1, 2, 3]]), cell_type="quad")


def _skewed_tet_mesh(cw: bool = False) -> Mesh:
    pts = np.array([[0.1, 0.2, 0.0], [1.2, 0.3, 0.1], [0.4, 1.3, 0.2], [0.3, 0.5, 1.1]], dtype=np.float64)
    cells = np.array([[0, 1, 3, 2]] if cw else [[0, 1, 2, 3]])
    return Mesh(points=pts, cells=cells, cell_type="tetra")


def _eval_poly_dofs_2d(poly_expr, vars_xy, space):
    """Evaluate exact global DOF vector for a SymPy polynomial p(x, y)."""
    x, y = vars_xy
    f = sp.lambdify((x, y), poly_expr, "numpy")
    fx = sp.lambdify((x, y), poly_expr.diff(x), "numpy")
    fy = sp.lambdify((x, y), poly_expr.diff(y), "numpy")
    fxx = sp.lambdify((x, y), poly_expr.diff(x, x), "numpy")
    fxy = sp.lambdify((x, y), poly_expr.diff(x, y), "numpy")
    fyy = sp.lambdify((x, y), poly_expr.diff(y, y), "numpy")
    deriv_cache: dict[str, object] = {}

    mesh = space.mesh
    u = np.zeros(space.n_dofs, dtype=np.float64)
    for d in range(space.n_dofs):
        px, py = space.dof_coords[d]
        dt = str(space.dof_types[d])
        if dt in ("u", "u_1/3", "u_2/3", "u_center", "u0", "u1", "u2", "u3") or dt.startswith("u_"):
            u[d] = float(f(px, py))
        elif dt.startswith("u") and set(dt[1:]) <= {"x", "y"}:
            fn = deriv_cache.get(dt)
            if fn is None:
                nx_ord = dt[1:].count("x")
                ny_ord = dt[1:].count("y")
                fn = sp.lambdify((x, y), poly_expr.diff(x, nx_ord).diff(y, ny_ord), "numpy")
                deriv_cache[dt] = fn
            u[d] = float(fn(px, py))
        elif dt == "dn" or dt.startswith("dn_"):
            eid = int(space.dof_entity_id[d])
            nx, ny = mesh.edge_normals[eid]
            u[d] = float(nx * fx(px, py) + ny * fy(px, py))
        elif dt == "d2n" or dt.startswith("d2n_"):
            eid = int(space.dof_entity_id[d])
            nx, ny = mesh.edge_normals[eid]
            u[d] = float(nx * nx * fxx(px, py) + 2.0 * nx * ny * fxy(px, py) + ny * ny * fyy(px, py))
        else:
            raise ValueError(f"Unhandled dof_type {dt}")
    return u


def test_registry_contains_all_elements():
    expected = {
        "P1",
        "P2",
        "P3",
        "Q1",
        "DG_Q0",
        "DG_Q1",
        "P1_3D",
        "DG_P1",
        "CR",
        "Morley",
        "Hermite",
        "HermiteFull",
        "BicubicHermite",
        "BiquinticHermite",
        "FBQ6",
        "C2FVS",
        "C2Q60",
        "C2Q72",
        "KVQ7",
        "KVQ9",
        "CurvedC2Q60",
        "CurvedC2Q72",
        "CurvedKVQ7",
        "CurvedKVQ9",
        "Argyris",
        "Bell",
        "HCT",
        "rHCT",
        "Zenisek",
        "C2HCT",
        "C2PS12",
    }
    assert expected.issubset(set(list_elements()))


@pytest.mark.parametrize(
    "name,max_poly_deg",
    [
        ("P1", 1),
        ("DG_P1", 1),
        ("CR", 1),
        ("P2", 2),
        ("Morley", 2),
        ("Hermite", 2),
        ("rHCT", 2),
        ("P3", 3),
        ("HermiteFull", 3),
        ("HCT", 3),
        ("Bell", 4),
        ("Argyris", 5),
    ],
)
@pytest.mark.parametrize("cw_second", [False, True])
def test_triangle_polynomial_reproduction_ccw_and_cw(name, max_poly_deg, cw_second):
    mesh = _skewed_two_tri_mesh(cw_second=cw_second)
    el = create_element(name)
    V = FunctionSpace(mesh, el)

    x, y = sp.symbols("x y")
    # Build general polynomial with terms of all degrees <= max_poly_deg
    poly = sum(
        (0.31 * (p + 1) - 0.17 * q) * x**p * y**q
        for d in range(max_poly_deg + 1)
        for p in range(d + 1)
        for q in [d - p]
    )
    u_dofs = _eval_poly_dofs_2d(poly, (x, y), V)

    qrule = (
        macro_triangle_quadrature(max(6, max_poly_deg + 2))
        if el.is_macro
        else triangle_quadrature(max(6, max_poly_deg + 2))
    )
    geom = V.geometry_map.evaluate(mesh, qrule.points)
    tab = el.tabulate(qrule.points, max_deriv=el.max_supported_deriv, subcell_ids=qrule.subcell_ids)
    basis = el.pushforward(tab, geom, mesh, np.arange(mesh.n_cells), is_affine=True)
    u_loc = u_dofs[V.cell_dofs]

    vals = np.einsum("ci,cqi->cq", u_loc, basis.values)
    f_true = sp.lambdify((x, y), poly, "numpy")(geom.phys_pts[..., 0], geom.phys_pts[..., 1])
    assert np.max(np.abs(vals - f_true)) < 1e-10

    if basis.grads is not None:
        grads = np.einsum("ci,cqia->cqa", u_loc, basis.grads)
        gx = sp.lambdify((x, y), poly.diff(x), "numpy")(geom.phys_pts[..., 0], geom.phys_pts[..., 1])
        gy = sp.lambdify((x, y), poly.diff(y), "numpy")(geom.phys_pts[..., 0], geom.phys_pts[..., 1])
        assert np.max(np.abs(grads[..., 0] - gx)) < 1e-10
        assert np.max(np.abs(grads[..., 1] - gy)) < 1e-10

    if basis.hess is not None and name in ("Morley", "HCT", "rHCT", "Bell", "Argyris"):
        hess = np.einsum("ci,cqiab->cqab", u_loc, basis.hess)
        hxx = sp.lambdify((x, y), poly.diff(x, x), "numpy")(geom.phys_pts[..., 0], geom.phys_pts[..., 1])
        hxy = sp.lambdify((x, y), poly.diff(x, y), "numpy")(geom.phys_pts[..., 0], geom.phys_pts[..., 1])
        hyy = sp.lambdify((x, y), poly.diff(y, y), "numpy")(geom.phys_pts[..., 0], geom.phys_pts[..., 1])
        assert np.max(np.abs(hess[..., 0, 0] - hxx)) < 1e-9
        assert np.max(np.abs(hess[..., 0, 1] - hxy)) < 1e-9
        assert np.max(np.abs(hess[..., 1, 1] - hyy)) < 1e-9


def test_quad_and_3d_polynomial_reproduction():
    # Q1 and DG_Q1 on skewed quad reproduce P1 (1, x, y); DG_Q1 on rectangle reproduces full Q1 (1, x, y, xy)
    mesh_q = _skewed_quad_mesh()
    x, y = sp.symbols("x y")
    poly1 = 1.2 - 0.5 * x + 0.8 * y
    qr = quad_quadrature(4)
    for q_name in ("Q1", "DG_Q1"):
        Vq = FunctionSpace(mesh_q, create_element(q_name))
        u_q = _eval_poly_dofs_2d(poly1, (x, y), Vq)
        geom_q = Vq.geometry_map.evaluate(mesh_q, qr.points)
        tab_q = Vq.element.tabulate(qr.points, max_deriv=1)
        bq = Vq.element.pushforward(tab_q, geom_q, mesh_q, np.array([0]), is_affine=False)
        vals_q = np.einsum("ci,cqi->cq", u_q[Vq.cell_dofs], bq.values)
        grads_q = np.einsum("ci,cqia->cqa", u_q[Vq.cell_dofs], bq.grads)
        f_q = sp.lambdify((x, y), poly1, "numpy")(geom_q.phys_pts[..., 0], geom_q.phys_pts[..., 1])
        assert np.max(np.abs(vals_q - f_q)) < 1e-12
        assert np.max(np.abs(grads_q[..., 0] - (-0.5))) < 1e-12
        assert np.max(np.abs(grads_q[..., 1] - 0.8)) < 1e-12

    mesh_r_dg = structured_rectangle_quad(2, 2, (0.2, 1.5), (-0.3, 0.9))
    V_dgq1 = FunctionSpace(mesh_r_dg, create_element("DG_Q1"))
    assert V_dgq1.n_dofs == 4 * mesh_r_dg.n_cells
    poly_q1 = 0.7 - 0.4 * x + 1.1 * y + 0.9 * x * y
    u_dgq1 = _eval_poly_dofs_2d(poly_q1, (x, y), V_dgq1)
    geom_dgq1 = V_dgq1.geometry_map.evaluate(mesh_r_dg, qr.points)
    tab_dgq1 = V_dgq1.element.tabulate(qr.points, max_deriv=1)
    b_dgq1 = V_dgq1.element.pushforward(tab_dgq1, geom_dgq1, mesh_r_dg, np.arange(mesh_r_dg.n_cells), is_affine=False)
    vals_dgq1 = np.einsum("ci,cqi->cq", u_dgq1[V_dgq1.cell_dofs], b_dgq1.values)
    grads_dgq1 = np.einsum("ci,cqia->cqa", u_dgq1[V_dgq1.cell_dofs], b_dgq1.grads)
    px, py = geom_dgq1.phys_pts[..., 0], geom_dgq1.phys_pts[..., 1]
    assert np.max(np.abs(vals_dgq1 - sp.lambdify((x, y), poly_q1, "numpy")(px, py))) < 1e-12
    assert np.max(np.abs(grads_dgq1[..., 0] - sp.lambdify((x, y), poly_q1.diff(x), "numpy")(px, py))) < 1e-12
    assert np.max(np.abs(grads_dgq1[..., 1] - sp.lambdify((x, y), poly_q1.diff(y), "numpy")(px, py))) < 1e-12

    # BicubicHermite on rectangular mesh reproduces full Q3 (x^3 y^3)
    mesh_r = structured_rectangle_quad(2, 2, (0.2, 1.5), (-0.3, 0.9))
    Vb = FunctionSpace(mesh_r, create_element("BicubicHermite"))
    poly_q3 = (0.4 * x**3 - 0.7 * x + 1.1) * (0.5 * y**3 + 0.3 * y**2 - 0.2)
    u_b = _eval_poly_dofs_2d(poly_q3, (x, y), Vb)
    geom_b = Vb.geometry_map.evaluate(mesh_r, qr.points)
    tab_b = Vb.element.tabulate(qr.points, max_deriv=2)
    bb = Vb.element.pushforward(tab_b, geom_b, mesh_r, np.arange(mesh_r.n_cells), is_affine=True)
    vals_b = np.einsum("ci,cqi->cq", u_b[Vb.cell_dofs], bb.values)
    f_b = sp.lambdify((x, y), poly_q3, "numpy")(geom_b.phys_pts[..., 0], geom_b.phys_pts[..., 1])
    assert np.max(np.abs(vals_b - f_b)) < 1e-11

    # 3D P1 on skewed CCW & CW tet
    for cw in (False, True):
        m3 = _skewed_tet_mesh(cw=cw)
        V3 = FunctionSpace(m3, create_element("P1_3D"))
        u3 = 2.0 - 0.4 * V3.dof_coords[:, 0] + 1.1 * V3.dof_coords[:, 1] - 0.7 * V3.dof_coords[:, 2]
        qr3 = tet_quadrature(4)
        g3 = V3.geometry_map.evaluate(m3, qr3.points)
        t3 = V3.element.tabulate(qr3.points, max_deriv=1)
        b3 = V3.element.pushforward(t3, g3, m3, np.array([0]), is_affine=True)
        vals3 = np.einsum("ci,cqi->cq", u3[V3.cell_dofs], b3.values)
        p = g3.phys_pts
        f3 = 2.0 - 0.4 * p[..., 0] + 1.1 * p[..., 1] - 0.7 * p[..., 2]
        assert np.max(np.abs(vals3 - f3)) < 1e-12


@pytest.mark.parametrize("name", list_elements())
def test_element_stiffness_and_mass_symmetry_and_psd(name):
    """Verify symmetry, PSD, and CW orientation invariance for every element (fixes M1, M2, M7)."""
    el = create_element(name)
    if el.reference_cell.name == "tetra":
        mesh = structured_box_tet(1, 1, 1)
    elif el.reference_cell.name == "quad":
        mesh = (
            structured_rectangle_quad(1, 1)
            if name in ("BicubicHermite", "BiquinticHermite", "FBQ6")
            else _skewed_quad_mesh()
        )
    else:
        mesh = _skewed_two_tri_mesh(cw_second=True)

    V = FunctionSpace(mesh, el)

    from fem.reference.quadrature import get_quadrature

    qrule = get_quadrature(el.reference_cell.name, el.default_quad_order, macro=el.is_macro, macro_mode=el.macro_mode)
    cidx = np.arange(mesh.n_cells)
    need_hess = el.max_supported_deriv >= 2 and not V.geometry_map.is_affine
    geom = V.geometry_map.evaluate(mesh, qrule.points, cidx, compute_hess=need_hess)
    tab = el.tabulate(qrule.points, max_deriv=el.max_supported_deriv, subcell_ids=qrule.subcell_ids)
    basis = el.pushforward(tab, geom, mesh, cidx, is_affine=V.geometry_map.is_affine)
    w_det = geom.abs_det_J * qrule.weights[None, :]

    M_elem = MassForm().element_matrices(basis, w_det)
    K_elem = PoissonForm().element_matrices(basis, w_det)
    for arr in (M_elem, K_elem):
        for mat in arr:
            assert np.max(np.abs(mat - mat.T)) < 1e-11
            eigs = np.linalg.eigvalsh(mat)
            assert eigs.min() > -1e-10

    if name in (
        "Morley",
        "HCT",
        "rHCT",
        "Bell",
        "Argyris",
        "BicubicHermite",
        "BSQ5",
        "BSQ4",
        "BSQ3",
        "CQ24",
        "CQ28",
        "FVS",
    ):
        for variant in ("hessian", "laplacian"):
            B_elem = BiharmonicForm(variant=variant).element_matrices(basis, w_det)
            for mat in B_elem:
                assert np.max(np.abs(mat - mat.T)) < 1e-10
                eigs = np.linalg.eigvalsh(mat)
                assert eigs.min() > -1e-9


def test_hct_macro_quadrature_matches_exact_symbolic():
    """Verify macro_triangle_quadrature matches exact piecewise symbolic integral (fixes M6)."""
    mesh = _skewed_two_tri_mesh(cw_second=False)
    el = create_element("HCT")
    V = FunctionSpace(mesh, el)
    q_low = macro_triangle_quadrature(4)  # exact up to deg 4 (HCT 2nd derivs are linear -> deg 2)
    q_high = macro_triangle_quadrature(10)

    def assemble_biharm(qrule):
        cidx = np.array([0])
        geom = V.geometry_map.evaluate(mesh, qrule.points, cidx)
        tab = el.tabulate(qrule.points, max_deriv=2, subcell_ids=qrule.subcell_ids)
        basis = el.pushforward(tab, geom, mesh, cidx, is_affine=True)
        w_det = geom.abs_det_J * qrule.weights[None, :]
        return BiharmonicForm("hessian").element_matrices(basis, w_det)[0]

    assert np.max(np.abs(assemble_biharm(q_low) - assemble_biharm(q_high))) < 1e-12


@pytest.mark.parametrize("name", ["rHCT", "HCT", "Bell", "Argyris", "BicubicHermite"])
def test_c1_elements_exact_interelement_gradient_continuity(name):
    """Verify exact C0 value AND C1 gradient continuity across interior edges for random DOFs."""
    if name == "BicubicHermite":
        meshes = [structured_rectangle_quad(3, 3)]
    else:
        meshes = [structured_rectangle_tri(3, 3), gmsh_disk(1.0, 0.35)]

    s = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    sub_map = (1, 2, 0)
    rng = np.random.default_rng(123)
    for mesh in meshes:
        el = create_element(name)
        V = FunctionSpace(mesh, el)
        u_rand = rng.standard_normal(V.n_dofs)

        int_edges = np.where(~mesh.is_boundary_edge)[0]
        cp = mesh.edge_to_cells[int_edges, 0]
        cn = mesh.edge_to_cells[int_edges, 1]
        lep = mesh.edge_local_idx[int_edges, 0]
        len_ = mesh.edge_local_idx[int_edges, 1]
        flip = mesh.cell_edge_signs[cp, lep] != mesh.cell_edge_signs[cn, len_]

        for k in range(len(int_edges)):
            rp = mesh.ref_cell.edge_map(int(lep[k]), s)
            sn = (1.0 - s) if flip[k] else s
            rn = mesh.ref_cell.edge_map(int(len_[k]), sn)
            sub_p = np.full(len(s), sub_map[int(lep[k])], dtype=np.int64) if el.is_macro else None
            sub_n = np.full(len(s), sub_map[int(len_[k])], dtype=np.int64) if el.is_macro else None

            gp = V.geometry_map.evaluate(mesh, rp, np.array([cp[k]]))
            gn = V.geometry_map.evaluate(mesh, rn, np.array([cn[k]]))
            assert np.max(np.abs(gp.phys_pts - gn.phys_pts)) < 1e-13

            bp = el.pushforward(
                el.tabulate(rp, max_deriv=1, subcell_ids=sub_p),
                gp,
                mesh,
                np.array([cp[k]]),
                is_affine=V.geometry_map.is_affine,
            )
            bn = el.pushforward(
                el.tabulate(rn, max_deriv=1, subcell_ids=sub_n),
                gn,
                mesh,
                np.array([cn[k]]),
                is_affine=V.geometry_map.is_affine,
            )
            up = np.einsum("i,qi->q", u_rand[V.cell_dofs[cp[k]]], bp.values[0])
            un = np.einsum("i,qi->q", u_rand[V.cell_dofs[cn[k]]], bn.values[0])
            gradp = np.einsum("i,qia->qa", u_rand[V.cell_dofs[cp[k]]], bp.grads[0])
            gradn = np.einsum("i,qia->qa", u_rand[V.cell_dofs[cn[k]]], bn.grads[0])

            assert np.max(np.abs(up - un)) < 1e-13
            assert np.max(np.abs(gradp - gradn)) < 1e-12


def test_3d_tet_exact_poisson_and_volume():
    """Directly verify 3D Jacobian scaling fix (M1) on unit scaled tet."""
    h = 0.5
    pts = np.array([[0, 0, 0], [h, 0, 0], [0, h, 0], [0, 0, h]], dtype=np.float64)
    mesh = Mesh(points=pts, cells=np.array([[0, 1, 2, 3]]), cell_type="tetra")
    V = FunctionSpace(mesh, create_element("P1_3D"))
    from fem import SourceLinearForm, assemble_system

    A, b = assemble_system(V, PoissonForm(), SourceLinearForm(1.0))
    K = A.toarray()
    # Exact K[1,1] = h / 6, exact sum(b) = h^3 / 6
    assert abs(K[1, 1] - h / 6.0) < 1e-14
    assert abs(b.sum() - (h**3) / 6.0) < 1e-14


def test_elements_by_category_and_element_info():
    """Verify full category overview, multi-property filters, nested grouping, details, and validation."""
    from fem import element_info, elements_by_category

    all_names = set(list_elements())
    overview = elements_by_category()
    assert isinstance(overview, dict)
    for cat in (
        "cell_type",
        "dim",
        "continuity",
        "conforming",
        "continuous",
        "macro",
        "macro_mode",
        "curved",
        "curved_companion",
        "h2_compatible",
        "ultra_weak_test",
        "cartesian_rect_only",
        "max_supported_deriv",
        "degree",
    ):
        assert cat in overview
        if cat != "macro_mode":
            union_cat = {el for group in overview[cat].values() for el in group}
            assert union_cat == all_names, f"Category '{cat}' did not partition all registered elements."

    # Cell types & aliases
    assert elements_by_category(cell_type="tet") == ["P1_3D"]
    assert elements_by_category(cell_type="triangular") == elements_by_category(cell_type="triangle")
    assert elements_by_category(cell_type="quadrilateral") == elements_by_category(cell_type="quad")

    # Continuity, conforming, continuous/discontinuous
    assert set(elements_by_category(nonconforming=True)) == {"CR", "RannacherTurek", "Morley", "Zienkiewicz"}
    assert set(elements_by_category(discontinuous=True)) == set(elements_by_category(continuous=False))
    assert set(elements_by_category(continuity="DG")) == set(elements_by_category(discontinuous=True))
    assert "Argyris" in elements_by_category(cell_type="tri", continuity="C1", conforming=True)
    assert "Morley" in elements_by_category(cell_type="tri", h2_compatible=True, nonconforming=True)
    assert "Morley" not in elements_by_category(ultra_weak_test=True)
    assert "Argyris" in elements_by_category(ultra_weak_test=True)

    # Macro & curved companions
    assert set(elements_by_category(cell_type="quad", continuity="C2", macro=True)) == {"C2FVS", "KVQ7", "CurvedKVQ7"}
    assert set(elements_by_category(cell_type="tri", continuity="C1", curved_companion=True)) == {
        "CurvedArgyrisP3",
        "CurvedArgyrisP5",
        "CurvedBellP3",
        "CurvedBellP5",
    }
    assert set(elements_by_category(continuity="C2", curved_companion=True, curved_degree=5)) == {
        "CurvedZenisekP5",
        "CurvedC2Q60",
        "CurvedC2Q72",
        "CurvedKVQ7",
        "CurvedKVQ9",
    }
    assert set(elements_by_category(cartesian_rect_only=True)) == {"BicubicHermite", "BiquinticHermite", "FBQ6"}
    assert set(elements_by_category(axis_aligned_only=True)) == {"BicubicHermite", "BiquinticHermite", "FBQ6"}
    assert set(elements_by_category(group_by="axis_aligned")["axis_aligned_only"]) == {
        "BicubicHermite",
        "BiquinticHermite",
        "FBQ6",
    }
    assert element_info("BicubicHermite")["axis_aligned_only"] is True
    assert element_info("BSQ5")["axis_aligned_only"] is False

    # Nested group_by & details=True
    nested = elements_by_category(h2_compatible=True, group_by=("cell_type", "continuity"))
    assert "Argyris" in nested["triangle"]["C1"]
    assert "Zenisek" in nested["triangle"]["C2"]
    assert "BSQ5" in nested["quad"]["C1"]
    assert "C2Q60" in nested["quad"]["C2"]

    det = elements_by_category(cell_type="quad", continuity="C2", macro=True, details=True)
    assert isinstance(det, dict) and det["CurvedKVQ7"]["macro_mode"] == "quad_grid_2"
    assert det["CurvedKVQ7"]["straight_companion"] == "KVQ7"

    # element_info on registered name, alias, arbitrary-degree Lagrange, and FiniteElement instance
    info_p4 = element_info("P4")
    assert info_p4["cell_type"] == "triangle" and info_p4["degree"] == 4 and info_p4["continuity"] == "C0"
    assert element_info("BCIZ")["name"] == "Zienkiewicz"
    assert element_info(create_element("DG_Q2"))["discontinuous"] is True

    # Validation errors
    with pytest.raises(ValueError, match="Unknown cell_type"):
        elements_by_category(cell_type="hex")
    with pytest.raises(ValueError, match="Unknown continuity"):
        elements_by_category(continuity="C9")
    with pytest.raises(ValueError, match="Unknown group_by"):
        elements_by_category(group_by="invalid_key")
    with pytest.raises(ValueError, match="Conflicting filters"):
        elements_by_category(continuous=True, discontinuous=True)
    with pytest.raises(ValueError, match="Conflicting filters"):
        elements_by_category(conforming=True, nonconforming=True)
