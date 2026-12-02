"""Tests for Dirac delta PointSourceLinearForm, evaluate_at_points, and embedded Gmsh grading."""

import numpy as np
import pytest

from fem import (
    BiharmonicForm,
    CircleBoundary,
    ClampedBC,
    DGPoissonSIPGForm,
    DirichletBC,
    DirichletLinearForm,
    FunctionSpace,
    LagrangeMultiplierDirichletBC,
    NeumannBC,
    NeumannLinearForm,
    NitscheDirichletBC,
    PenaltyDirichletBC,
    PointSourceLinearForm,
    PoissonForm,
    PoissonHermiteBC,
    SimplySupportedBC,
    SourceLinearForm,
    assemble_system,
    assemble_vector,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_at_points,
    solve_linear,
)
from fem.mesh import (
    gmsh_disk,
    gmsh_disk_quad,
    gmsh_ellipse,
    gmsh_lshape,
    gmsh_rectangle,
    gmsh_sphere,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
)
from fem.reference.quadrature import get_quadrature
from fem.transforms.geometry import BernadouCurvedMap
from fem.transforms.jets import physical_basis_taylor_jet


def _greens_biharmonic_disk_clamped(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    r2 = x**2 + y**2
    r2_ln = np.where(r2 > 0.0, r2 * np.log(np.maximum(r2, 1e-300)), 0.0)
    return (1.0 - r2 + r2_ln) / (16.0 * np.pi)


def _greens_biharmonic_square_ss(x: np.ndarray, y: np.ndarray, x0: float, y0: float, n_terms: int = 45) -> np.ndarray:
    m = np.arange(1, n_terms + 1, dtype=np.float64)[:, None]
    n = np.arange(1, n_terms + 1, dtype=np.float64)[None, :]
    coeff = 4.0 * np.sin(m * np.pi * x0) * np.sin(n * np.pi * y0) / ((np.pi**4) * ((m**2 + n**2) ** 2))
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    sx = np.sin(np.pi * x_arr[..., None] * np.arange(1, n_terms + 1, dtype=np.float64))
    sy = np.sin(np.pi * y_arr[..., None] * np.arange(1, n_terms + 1, dtype=np.float64))
    return np.einsum("...m,mn,...n->...", sx, coeff, sy)


def _greens_poisson_disk(x: np.ndarray, y: np.ndarray, x0: tuple[float, float]) -> np.ndarray:
    dx = x - x0[0]
    dy = y - x0[1]
    d = np.hypot(dx, dy)
    r0_sq = x0[0] ** 2 + x0[1] ** 2
    if r0_sq < 1e-24:
        return -np.log(d) / (2.0 * np.pi)
    r0 = np.sqrt(r0_sq)
    d_img = np.hypot(x - x0[0] / r0_sq, y - x0[1] / r0_sq)
    return -np.log(d / (r0 * d_img)) / (2.0 * np.pi)


def _masked_l2_error(space, u_h: np.ndarray, exact_fn, centers: list[tuple[float, ...]], r_min: float) -> float:
    el = space.element
    qrule = get_quadrature(el.reference_cell.name, max(2 * el.degree + 4, 8), macro=el.is_macro)
    c_idx = np.arange(space.mesh.n_cells, dtype=np.int64)
    geom = space.geometry_map.evaluate(space.mesh, qrule.points, c_idx)
    tab = el.tabulate(qrule.points, max_deriv=0, subcell_ids=qrule.subcell_ids)
    basis = el.pushforward(tab, geom, space.mesh, c_idx, is_affine=space.geometry_map.is_affine)
    w_det = geom.abs_det_J * qrule.weights[None, :]
    u_num = np.einsum("ci,cqi->cq", u_h[space.cell_dofs], basis.values)

    pts = geom.phys_pts
    min_dist = np.full(pts.shape[:-1], np.inf, dtype=np.float64)
    for ctr in centers:
        c_arr = np.asarray(ctr, dtype=np.float64).reshape((1,) * (pts.ndim - 1) + (-1,))
        min_dist = np.minimum(min_dist, np.linalg.norm(pts - c_arr, axis=-1))

    mask = min_dist >= r_min
    valid_pts = pts[mask]
    ex_vals = exact_fn(*[valid_pts[:, d] for d in range(space.mesh.dim)])
    diff = u_num[mask] - ex_vals
    return float(np.sqrt(np.sum((diff**2) * w_det[mask])))


def test_point_source_partition_of_unity_and_off_node():
    """Verify exact partition of unity sum(b * 1) == w and off-node evaluation across all 2D/3D elements."""
    mesh_tri = structured_rectangle_tri(4, 4)
    mesh_quad = structured_rectangle_quad(4, 4)
    pts_test = [(0.5, 0.5), (0.37, 0.61)]

    all_2d = [
        "P1",
        "P2",
        "P3",
        "Q1",
        "CR",
        "DG_P1",
        "Morley",
        "Hermite",
        "BicubicHermite",
        "rHCT",
        "HCT",
        "Bell",
        "Argyris",
    ]
    for el_name in all_2d:
        m = mesh_quad if el_name in ("Q1", "BicubicHermite") else mesh_tri
        V = FunctionSpace(m, create_element(el_name))
        u_const = np.array(
            [1.0 if dt in ("u", "u_1/3", "u_2/3", "u_center", "u0", "u1", "u2") else 0.0 for dt in V.dof_types],
            dtype=np.float64,
        )
        b = np.zeros(V.n_dofs, dtype=np.float64)
        PointSourceLinearForm(pts_test, weights=[2.5, -1.25]).assemble(V, b)
        assert abs(float(np.dot(b, u_const)) - 1.25) < 1e-12

    # Off-node exact polynomial reproduction via evaluate_at_points on curved P3 disk & 3D P1_3D box
    disk = gmsh_disk(radius=1.0, mesh_size=0.3, order=3)
    V_p3 = FunctionSpace(disk, create_element("P3"))
    u_q = lambda x, y: x**2 - 0.5 * x * y + 2.0 * y + 1.0
    grad_q = lambda x, y: np.stack([2.0 * x - 0.5 * y, -0.5 * x + 2.0], axis=-1)
    from fem import SourceLinearForm

    A, b = assemble_system(V_p3, PoissonForm(), SourceLinearForm(-2.0))
    A_bc, b_bc = DirichletBC(V_p3, value=u_q).apply(A, b)
    u_h = solve_linear(A_bc, b_bc)
    probe = np.array([[0.13, -0.27], [-0.41, 0.52], [0.0, 0.0], [0.95, 0.0]], dtype=np.float64)
    ev = evaluate_at_points(V_p3, u_h, probe, max_deriv=1)
    assert np.max(np.abs(ev["values"] - u_q(probe[:, 0], probe[:, 1]))) < 1e-4
    assert np.max(np.abs(ev["grads"] - grad_q(probe[:, 0], probe[:, 1]))) < 1e-3

    # 3D P1_3D point source partition of unity + evaluate_at_points
    box = structured_box_tet(3, 3, 3)
    V_3d = FunctionSpace(box, create_element("P1_3D"))
    b3 = np.zeros(V_3d.n_dofs, dtype=np.float64)
    PointSourceLinearForm((0.37, 0.61, 0.44), weights=3.0).assemble(V_3d, b3)
    assert abs(float(np.sum(b3)) - 3.0) < 1e-12
    u3 = lambda x, y, z: 2.0 * x - y + 3.0 * z - 0.5
    u3_dof = u3(V_3d.dof_coords[:, 0], V_3d.dof_coords[:, 1], V_3d.dof_coords[:, 2])
    p3_pts = np.array([[0.37, 0.61, 0.44], [0.5, 0.5, 0.5]], dtype=np.float64)
    assert (
        np.max(
            np.abs(evaluate_at_points(V_3d, u3_dof, p3_pts)["values"] - u3(p3_pts[:, 0], p3_pts[:, 1], p3_pts[:, 2]))
        )
        < 1e-12
    )

    with pytest.raises(ValueError):
        PointSourceLinearForm((1.5, 0.0)).assemble(V_p3, b)


def test_biharmonic_disk_point_load_exact_greens():
    """Clamped disk Delta^2 u = delta(0) reproduces exact G(r) = (1 - r^2 + 2 r^2 ln r)/(16 pi)."""
    disk = gmsh_disk(radius=1.0, mesh_size=0.18, embed_points=[(0.0, 0.0, 0.06)])
    exact_peak = 1.0 / (16.0 * np.pi)

    for el_name, peak_tol, l2_tol in (
        ("Argyris", 2e-2, 5e-4),
        ("Bell", 2e-2, 5e-4),
        ("HCT", 2.5e-2, 5e-4),
        ("rHCT", 1e-1, 2e-3),
        ("Morley", 1.2e-1, 3e-3),
    ):
        V = FunctionSpace(disk, create_element(el_name))
        A, b = assemble_system(V, BiharmonicForm("hessian"), PointSourceLinearForm((0.0, 0.0), weights=1.0))
        bc = ClampedBC(V, u_val=0.0, constrain_hessian=(el_name in ("Argyris", "Bell")), corner_angle_deg=35.0)
        u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
        peak = float(evaluate_at_points(V, u_h, (0.0, 0.0))["values"][0])
        l2 = compute_errors(V, u_h, _greens_biharmonic_disk_clamped)["L2"]
        assert abs(peak - exact_peak) / exact_peak < peak_tol
        assert l2 < l2_tol

    # Refinement reduces L2 error by > 3x on Argyris and HCT
    for el_name in ("Argyris", "HCT"):
        errs = []
        for ms in (0.35, 0.16):
            d_m = gmsh_disk(radius=1.0, mesh_size=ms, embed_points=[(0.0, 0.0, ms / 3.0)])
            V = FunctionSpace(d_m, create_element(el_name))
            A, b = assemble_system(V, BiharmonicForm("hessian"), PointSourceLinearForm((0.0, 0.0)))
            bc = ClampedBC(V, u_val=0.0, constrain_hessian=(el_name == "Argyris"), corner_angle_deg=35.0)
            u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
            errs.append(compute_errors(V, u_h, _greens_biharmonic_disk_clamped)["L2"])
        assert errs[1] < errs[0] / 3.0


def test_biharmonic_square_ss_point_load_on_and_off_node():
    """Simply-supported unit square Delta^2 u = delta(x0) vs exact Navier Fourier series (center & off-node)."""
    for el_name, n in (("Argyris", 6), ("BicubicHermite", 8), ("HCT", 8)):
        mesh = structured_rectangle_quad(n, n) if el_name == "BicubicHermite" else structured_rectangle_tri(n, n)
        V = FunctionSpace(mesh, create_element(el_name))
        for pt in ((0.5, 0.5), (0.31, 0.63)):
            if el_name == "HCT" and pt != (0.5, 0.5):
                continue
            A, b = assemble_system(V, BiharmonicForm("kirchhoff", nu=0.3), PointSourceLinearForm(pt))
            bc = SimplySupportedBC(V, u_val=0.0)
            u_h = bc.recover(solve_linear(*bc.apply(A, b), preconditioner="jacobi"))
            peak_num = float(evaluate_at_points(V, u_h, pt)["values"][0])
            peak_ex = float(_greens_biharmonic_square_ss(np.array([pt[0]]), np.array([pt[1]]), pt[0], pt[1])[0])
            l2 = compute_errors(V, u_h, lambda x, y, p=pt: _greens_biharmonic_square_ss(x, y, p[0], p[1]))["L2"]
            assert abs(peak_num - peak_ex) / peak_ex < 2e-2
            assert l2 < 5e-4


def test_poisson_2d_point_source_log_blowup_and_dipole():
    """2D Poisson -Delta u = delta(0) shows ln(1/h)/(2pi) blow-up and O(h^2) exterior convergence, plus dipole."""
    ms_list = [0.30, 0.15, 0.075]
    peaks = []
    ext_errs = []
    for ms in ms_list:
        disk = gmsh_disk(radius=1.0, mesh_size=ms, embed_points=[(0.0, 0.0, ms)])
        V = FunctionSpace(disk, create_element("P2"))
        A, b = assemble_system(V, PoissonForm(), PointSourceLinearForm((0.0, 0.0)))
        u_h = solve_linear(*DirichletBC(V, 0.0).apply(A, b))
        peaks.append(float(evaluate_at_points(V, u_h, (0.0, 0.0))["values"][0]))
        ext_errs.append(
            _masked_l2_error(V, u_h, lambda x, y: _greens_poisson_disk(x, y, (0.0, 0.0)), [(0.0, 0.0)], 0.25)
        )

    assert peaks[0] < peaks[1] < peaks[2]
    dpeak = peaks[2] - peaks[1]
    theo_step = np.log(2.0) / (2.0 * np.pi)
    assert abs(dpeak - theo_step) / theo_step < 0.35
    ext_rate = np.log(ext_errs[1] / ext_errs[2]) / np.log(ms_list[1] / ms_list[2])
    assert ext_rate >= 1.70

    # Off-center dipole +delta(-0.4, 0) - delta(0.4, 0) on unit disk with P2 and Nitsche Argyris
    x_pos, x_neg = (-0.4, 0.0), (0.4, 0.0)
    u_dipole = lambda x, y: _greens_poisson_disk(x, y, x_pos) - _greens_poisson_disk(x, y, x_neg)
    disk_dip = gmsh_disk(radius=1.0, mesh_size=0.14, embed_points=[(-0.4, 0.0, 0.07), (0.4, 0.0, 0.07)])
    for el_name, use_nitsche in (("P2", False), ("Argyris", True)):
        V = FunctionSpace(disk_dip, create_element(el_name))
        A, b = assemble_system(V, PoissonForm(), PointSourceLinearForm([x_pos, x_neg], weights=[1.0, -1.0]))
        bc = NitscheDirichletBC(V, value=0.0, penalty=20.0) if use_nitsche else DirichletBC(V, 0.0)
        u_h = solve_linear(*bc.apply(A, b), preconditioner=("jacobi" if use_nitsche else None))
        err_ext = _masked_l2_error(V, u_h, u_dipole, [x_pos, x_neg], r_min=0.20)
        assert err_ext < 5e-3


def test_poisson_3d_point_source_unit_ball():
    """3D Poisson -Delta u = delta(0) on unit ball matches G_3D(r) = (1/r - 1)/(4pi) outside core and blows up ~1/h."""
    g3_ex = lambda x, y, z: (1.0 / np.sqrt(x**2 + y**2 + z**2) - 1.0) / (4.0 * np.pi)
    peaks = []
    ext_errs = []
    for h_loc in (0.18, 0.08):
        sphere = gmsh_sphere(radius=1.0, mesh_size=0.26, embed_points=[(0.0, 0.0, 0.0, h_loc)])
        V = FunctionSpace(sphere, create_element("P1_3D"))
        A, b = assemble_system(V, PoissonForm(), PointSourceLinearForm((0.0, 0.0, 0.0)))
        u_h = solve_linear(*DirichletBC(V, 0.0, tag="outer").apply(A, b))
        peaks.append(float(evaluate_at_points(V, u_h, (0.0, 0.0, 0.0))["values"][0]))
        ext_errs.append(_masked_l2_error(V, u_h, g3_ex, [(0.0, 0.0, 0.0)], r_min=0.35))

    assert ext_errs[1] < 0.03
    assert peaks[1] > 1.4 * peaks[0]


def test_source_linear_form_nth_derivatives_and_assembler():
    """Verify SourceLinearForm & PointSourceLinearForm up to 4th order across curved & distorted geometries."""
    # Exact Taylor jet differential identity on curved & distorted bases: <(-1)^n D^alpha delta(x0), v>
    # Check both SourceLinearForm(points=...) and PointSourceLinearForm(...) agree and match Taylor jet!
    m_tri = structured_rectangle_tri(nx=2, ny=2)
    V_arg = FunctionSpace(m_tri, create_element("Argyris"))
    pt_int = np.array([0.37, 0.29])

    for mi in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (3, 0), (2, 1), (4, 0), (2, 2)):
        n = sum(mi)
        b_slf = assemble_vector(V_arg, SourceLinearForm(points=pt_int, weights=2.5, multi_index=mi))
        b_psf = assemble_vector(V_arg, PointSourceLinearForm(pt_int, weights=2.5, multi_index=mi))
        assert np.allclose(b_slf, b_psf, atol=1e-13)

        # Verify against analytical derivative of a known smooth finite element combination (arbitrary u_vec)
        rng = np.random.default_rng(42 + n)
        u_vec = rng.standard_normal(V_arg.n_dofs)
        matches = V_arg.locate_point(pt_int)
        assert len(matches) == 1
        cid, ref_pt = matches[0]
        grp, loc = V_arg.cell_group_for(cid)
        C_phys, spec = physical_basis_taylor_jet(
            grp.element, m_tri, cid, ref_pt, order=n, is_affine=grp.is_affine, geometry_map=V_arg.geometry_map
        )
        k = spec.exp_to_idx[mi]
        ex = ((-1.0) ** n) * 2.5 * spec.fact[k] * float(np.dot(C_phys[:, k], u_vec[grp.cell_dofs[loc]]))
        assert np.isclose(float(np.dot(b_slf, u_vec)), ex, rtol=1e-12, atol=1e-12)

    # Check directional derivative + normalize_direction on curved triangles & curved quads & distorted BSQ5
    m_disk = split_double_boundary_cells(gmsh_disk(radius=1.0, mesh_size=0.45))
    bmap_t = BernadouCurvedMap(m_disk, CircleBoundary(radius=1.0), degree=5, tag="boundary")
    V_ct = FunctionSpace(m_disk, create_element("CurvedArgyrisP5"), geometry_map=bmap_t)

    m_dq = gmsh_disk_quad(radius=1.0, mesh_size=0.45)
    bmap_q = BernadouCurvedMap(m_dq, CircleBoundary(radius=1.0), degree=5, tag="boundary")
    V_cq = FunctionSpace(m_dq, create_element("CurvedBSQ5"), geometry_map=bmap_q)

    m_q = structured_rectangle_quad(nx=2, ny=2)
    pts_d = m_q.points.copy()
    pts_d[4] += np.array([0.07, -0.05])
    m_q.points = pts_d
    V_bs = FunctionSpace(m_q, create_element("BSQ5"))

    for V_cur, ref_test in ((V_ct, [0.22, 0.29]), (V_cq, [0.17, 0.13]), (V_bs, [0.17, 0.11])):
        gmap_use = V_cur.geometry_map
        cid = (
            int(np.where(bmap_t.curved_local_edge >= 0)[0][0])
            if V_cur is V_ct
            else (int(np.where(bmap_q.curved_local_edge >= 0)[0][0]) if V_cur is V_cq else 0)
        )
        x_phys = gmap_use.evaluate(V_cur.mesh, np.array([ref_test]), np.array([cid])).phys_pts[0, 0]
        # Verify directional linearity wrt vector scaling & binomial expansion (dx + 2 dy)^3
        lf_comb = SourceLinearForm(points=x_phys, weights=1.0, deriv_order=3, direction=[1.0, 2.0])
        lf_norm = SourceLinearForm(
            points=x_phys,
            weights=np.linalg.norm([1.0, 2.0]) ** 3,
            deriv_order=3,
            direction=[1.0, 2.0],
            normalize_direction=True,
        )
        b_dir = assemble_vector(V_cur, lf_comb)
        b_nrm = assemble_vector(V_cur, lf_norm)
        assert np.allclose(b_dir, b_nrm, rtol=1e-12, atol=1e-12)

        b_bin = (
            assemble_vector(V_cur, PointSourceLinearForm(x_phys, weights=1.0, multi_index=(3, 0)))
            + assemble_vector(V_cur, PointSourceLinearForm(x_phys, weights=6.0, multi_index=(2, 1)))
            + assemble_vector(V_cur, PointSourceLinearForm(x_phys, weights=12.0, multi_index=(1, 2)))
            + assemble_vector(V_cur, PointSourceLinearForm(x_phys, weights=8.0, multi_index=(0, 3)))
        )
        assert np.allclose(b_dir, b_bin, rtol=1e-11, atol=1e-11)

    # Combined volume + point source AND PointSourceLinearForm wrapper AND DGPoissonSIPGForm compatibility
    f_smooth = lambda x, y: np.sin(x) + np.cos(y)
    lf_both = SourceLinearForm(f_smooth, points=pt_int, weights=1.7, deriv_order=2, direction=[0.6, 0.8])
    A_p, b_both = assemble_system(V_arg, PoissonForm(), lf_both)
    _, b_split = assemble_system(
        V_arg,
        PoissonForm(),
        [SourceLinearForm(f_smooth), PointSourceLinearForm(pt_int, weights=1.7, deriv_order=2, direction=[0.6, 0.8])],
    )
    assert np.allclose(b_both, b_split, rtol=1e-13, atol=1e-13)
    assert np.allclose(
        assemble_vector(V_arg, SourceLinearForm(PointSourceLinearForm(pt_int, weights=1.7, multi_index=(1, 1)))),
        assemble_vector(V_arg, PointSourceLinearForm(pt_int, weights=1.7, multi_index=(1, 1))),
        atol=1e-13,
    )

    V_dg = FunctionSpace(m_tri, create_element("DG_P1"))
    lf_dg = SourceLinearForm(points=pt_int, weights=-1.2, deriv_order=1, direction=[1.0, 0.0])
    _, b_dg_s = assemble_system(V_dg, DGPoissonSIPGForm(), lf_dg)
    _, b_dg_p = assemble_system(
        V_dg, DGPoissonSIPGForm(), PointSourceLinearForm(pt_int, weights=-1.2, deriv_order=1, direction=[1.0, 0.0])
    )
    assert np.allclose(b_dg_s, b_dg_p, atol=1e-13)

    # 3D tetrahedral checks
    m_tet = structured_box_tet(nx=2, ny=2, nz=2)
    V_3d = FunctionSpace(m_tet, create_element("P1_3D"))
    b_3d = assemble_vector(V_3d, SourceLinearForm(points=[0.31, 0.42, 0.63], multi_index=(1, 0, 0)))
    assert np.linalg.norm(b_3d) > 0.1
    assert np.allclose(
        assemble_vector(V_3d, SourceLinearForm(points=[0.31, 0.42, 0.63], multi_index=(1, 1, 0))), 0.0, atol=1e-13
    )


def test_poisson_dipole_disk_source_linear_form():
    """Verify -Delta u = (d . grad) delta_0 on unit disk matches exact analytical dipole Green's function."""
    d_vec = np.array([0.6, 0.8])
    u_dipole_ex = lambda x, y: -(1.0 / (x**2 + y**2) - 1.0) * (d_vec[0] * x + d_vec[1] * y) / (2.0 * np.pi)

    errs = []
    for h_out, h_loc in ((0.35, 0.20), (0.16, 0.07)):
        mesh = gmsh_disk(radius=1.0, mesh_size=h_out, embed_points=[(0.0, 0.0, h_loc)])
        V = FunctionSpace(mesh, create_element("P2"))
        lf = SourceLinearForm(points=(0.0, 0.0), weights=1.0, deriv_order=1, direction=d_vec)
        A, b = assemble_system(V, PoissonForm(), lf)
        u_h = solve_linear(*DirichletBC(V, 0.0).apply(A, b))
        errs.append(_masked_l2_error(V, u_h, u_dipole_ex, [(0.0, 0.0)], r_min=0.35))

    assert errs[1] < 2e-3
    assert errs[1] < 0.35 * errs[0]


def test_boundary_dirichlet_delta_and_derivatives_curved_disk():
    """Verify Dirichlet boundary delta & tangential arc-length derivatives (n=0,1,2) against exact Poisson kernel."""
    theta0 = 0.4
    x0 = [float(np.cos(theta0)), float(np.sin(theta0))]

    def u_dir_exact(x, y, order: int):
        z = (x + 1j * y) * np.exp(-1j * theta0)
        if order == 0:
            return np.real((1.0 + z) / (1.0 - z)) / (2.0 * np.pi)
        if order == 1:
            return np.real(1j * z / (1.0 - z) ** 2) / np.pi
        if order == 2:
            return np.real(-z * (1.0 + z) / (1.0 - z) ** 3) / np.pi
        raise ValueError(order)

    sample_pts = np.array([[0.0, 0.0], [-0.2, 0.3], [-0.3, -0.4], [0.2, -0.2]])

    # n=1,2 refinement convergence with Nitsche & DirichletBC(method='auto') on Bernadou deg-5 CurvedArgyrisP5
    errs_n1, errs_n2 = [], []
    for ms in (0.18, 0.09):
        mesh = split_double_boundary_cells(gmsh_disk(radius=1.0, mesh_size=ms))
        bmap = BernadouCurvedMap(mesh, CircleBoundary(radius=1.0), degree=5, tag="boundary")
        V = FunctionSpace(mesh, create_element("CurvedArgyrisP5"), geometry_map=bmap)
        A, b = assemble_system(V, PoissonForm())

        for order, store in ((1, errs_n1), (2, errs_n2)):
            bc = DirichletBC(V, points=x0, deriv_order=order, method="auto")
            A_bc, b_bc = bc.apply(A, b)
            u_h = bc.recover(solve_linear(A_bc, b_bc, preconditioner="jacobi"))
            vals = evaluate_at_points(V, u_h, sample_pts)["values"]
            ex = u_dir_exact(sample_pts[:, 0], sample_pts[:, 1], order)
            store.append(float(np.max(np.abs(vals - ex))))

        if ms == 0.18:
            # Verify standalone DirichletLinearForm matches NitscheDirichletBC RHS bit-for-bit
            bc_nit = NitscheDirichletBC(V, points=x0, deriv_order=1, penalty=20.0)
            _, b_nit = bc_nit.build_boundary_terms()
            b_lf = assemble_vector(V, DirichletLinearForm(points=x0, deriv_order=1, variant="nitsche", penalty=20.0))
            assert np.allclose(b_nit, b_lf, atol=1e-13)

            # Verify LagrangeMultiplierDirichletBC and PenaltyDirichletBC match Poisson kernel for n=0
            ex0 = u_dir_exact(sample_pts[:, 0], sample_pts[:, 1], 0)
            for bc0, pre in (
                (NitscheDirichletBC(V, points=x0, penalty=20.0), "jacobi"),
                (PenaltyDirichletBC(V, points=x0, penalty=1e7), "jacobi"),
                (LagrangeMultiplierDirichletBC(V, points=x0, multiplier_order=1), None),
            ):
                A0, b0 = bc0.apply(A, b)
                u0 = bc0.recover(solve_linear(A0, b0, preconditioner=pre))
                v0 = evaluate_at_points(V, u0, sample_pts)["values"]
                assert float(np.max(np.abs(v0 - ex0))) < 5e-3

    assert errs_n1[1] < 1e-4 and errs_n1[1] < 0.05 * errs_n1[0]
    assert errs_n2[1] < 5e-4 and errs_n2[1] < 0.05 * errs_n2[0]


def test_boundary_neumann_delta_and_derivatives():
    """Verify NeumannLinearForm & NeumannBC for n-th arc-length & Euclidean boundary delta derivatives."""
    theta0 = 0.4
    x0 = [float(np.cos(theta0)), float(np.sin(theta0))]

    def u_neu_n1(x, y):
        z = (x + 1j * y) * np.exp(-1j * theta0)
        return np.real(1j * z / (1.0 - z)) / np.pi

    sample_pts = np.array([[0.0, 0.0], [-0.2, 0.3], [-0.3, -0.4], [0.2, -0.2]])
    ex = u_neu_n1(sample_pts[:, 0], sample_pts[:, 1])

    errs = []
    for ms in (0.20, 0.10):
        mesh = split_double_boundary_cells(
            gmsh_disk(radius=1.0, mesh_size=ms, boundary_split={"neu": [0], "dir": [1, 2, 3]})
        )
        bmap = BernadouCurvedMap(mesh, CircleBoundary(radius=1.0), degree=5, tag="boundary")
        V = FunctionSpace(mesh, create_element("CurvedArgyrisP5"), geometry_map=bmap)

        lf_neu = NeumannLinearForm(points=x0, tag="neu", deriv_order=1)
        A, b = assemble_system(V, PoissonForm(), lf_neu)
        bc_d = NitscheDirichletBC(V, value=u_neu_n1, tag="dir", penalty=20.0)
        u_form = solve_linear(*bc_d.apply(A, b), preconditioner="jacobi")
        errs.append(float(np.max(np.abs(evaluate_at_points(V, u_form, sample_pts)["values"] - ex))))

        if ms == 0.20:
            # NeumannBC must produce identical RHS and solution
            A0, b0 = assemble_system(V, PoissonForm())
            bc_n = NeumannBC(V, points=x0, tag="neu", deriv_order=1)
            _, b_n = bc_n.build_boundary_terms()
            assert np.allclose(b, b_n, atol=1e-13)
            _, b_comb = bc_n.apply(*bc_d.apply(A0, b0))
            assert np.allclose(b_comb, bc_d.apply(A, b)[1], atol=1e-13)

    assert errs[1] < 2e-4 and errs[1] < 0.25 * errs[0]

    # Straight boundary: check Euclidean 'normal' / multi_index vs Nitsche fixed-normal & 3D boundary delta
    m_sq = structured_rectangle_tri(nx=3, ny=3)
    V_sq = FunctionSpace(m_sq, create_element("Argyris"))
    pt_bot = [0.45, 0.0]
    b_nrm = assemble_vector(V_sq, NeumannLinearForm(points=pt_bot, tag="bottom", deriv_order=1, direction="normal"))
    b_my = assemble_vector(V_sq, NeumannLinearForm(points=pt_bot, tag="bottom", weights=-1.0, multi_index=(0, 1)))
    assert np.allclose(b_nrm, b_my, atol=1e-12)

    m_tet = structured_box_tet(nx=2, ny=2, nz=2)
    V_tet = FunctionSpace(m_tet, create_element("P1_3D"))
    b_t3 = assemble_vector(
        V_tet, NeumannLinearForm(points=[0.35, 0.45, 0.0], tag="boundary", deriv_order=1, direction="normal")
    )
    assert np.linalg.norm(b_t3) > 0.1
    A_3, b_3 = (
        DirichletLinearForm(points=[0.35, 0.45, 0.0], tag="boundary", variant="nitsche", multi_index=(1, 0, 0)),
        V_tet,
    )
    assert np.linalg.norm(assemble_vector(V_tet, A_3)) > 0.1


def test_delta_derivative_validation_errors():
    """Verify clear error handling on invalid derivative/boundary/BC specifications."""
    m = structured_rectangle_tri(nx=2, ny=2)
    V = FunctionSpace(m, create_element("P2"))

    with pytest.raises(ValueError, match="weak Dirichlet"):
        DirichletBC(V, points=[0.5, 0.0], method="strong")
    with pytest.raises(ValueError, match="weak Dirichlet"):
        DirichletBC(V, points=[0.5, 0.0], method="nodal")
    with pytest.raises(ValueError):
        SourceLinearForm()
    with pytest.raises(ValueError):
        SourceLinearForm(1.0, deriv_order=1)
    with pytest.raises(ValueError):
        PointSourceLinearForm([0.5, 0.5], multi_index=(1, 0), direction=[1.0, 0.0]).assemble(V, np.zeros(V.n_dofs))
    with pytest.raises(ValueError):
        NeumannLinearForm(points=[0.5, 0.5], tag="bottom").assemble(V, np.zeros(V.n_dofs))

    bc_lag_nrm = LagrangeMultiplierDirichletBC(V, points=[0.5, 0.0], deriv_order=1, direction="normal")
    with pytest.raises(ValueError):
        bc_lag_nrm.build_constraint_system()

    m_3d = structured_box_tet(nx=1, ny=1, nz=1)
    V_3d = FunctionSpace(m_3d, create_element("P1_3D"))
    with pytest.raises(ValueError, match="3D surfaces"):
        NeumannLinearForm(points=[0.4, 0.4, 0.0], tag="boundary", deriv_order=1).assemble(V_3d, np.zeros(V_3d.n_dofs))


def test_gmsh_embed_points_on_boundary_vertices_and_curves():
    """Verify gmsh_* generators embed interior, boundary-arc/edge, and corner/endpoint points without crashing."""
    x_arc = (float(np.cos(0.4)), float(np.sin(0.4)))
    m_tri = gmsh_disk(
        radius=1.0,
        mesh_size=0.18,
        to_quads=False,
        embed_points=[(1.0, 0.0, 0.03), (x_arc[0], x_arc[1], 0.03), (0.0, 0.0, 0.03)],
    )
    assert m_tri.cell_type == "triangle" and m_tri.n_cells > 0
    for px, py in ((1.0, 0.0), x_arc, (0.0, 0.0)):
        assert np.min(np.linalg.norm(m_tri.points - np.array([px, py]), axis=1)) < 1e-12

    # High-order and split modes with boundary embeds & custom boundary_split
    m_split = gmsh_disk(
        radius=1.0,
        mesh_size=0.2,
        to_quads="split",
        boundary_split={"neu": [0], "dir": [1, 2, 3]},
        embed_points=[(x_arc[0], x_arc[1], 0.04)],
    )
    assert m_split.cell_type == "quad"
    assert "neu" in m_split.facet_tags and "dir" in m_split.facet_tags

    m_quad = gmsh_disk_quad(radius=1.0, mesh_size=0.2, embed_points=[(1.0, 0.0, 0.04), (x_arc[0], x_arc[1], 0.04)])
    assert m_quad.cell_type == "quad" and m_quad.n_cells > 0

    m_ell = gmsh_ellipse(
        rx=1.5, ry=1.0, mesh_size=0.25, embed_points=[(1.5, 0.0, 0.04), (1.5 * np.cos(0.5), np.sin(0.5), 0.04)]
    )
    assert m_ell.n_cells > 0

    m_rect = gmsh_rectangle(
        mesh_size=0.25, embed_points=[(0.0, 0.0, 0.04), (0.5, 0.0, 0.04), (0.5, 0.5, 0.04)], to_quads="split"
    )
    assert m_rect.cell_type == "quad" and "bottom" in m_rect.facet_tags
    assert np.min(np.linalg.norm(m_rect.points - np.array([0.5, 0.0]), axis=1)) < 1e-12

    m_ls = gmsh_lshape(mesh_size=0.25, to_quads="split")
    assert m_ls.cell_type == "quad" and m_ls.n_cells > 0

    with pytest.raises(ValueError, match="outside"):
        gmsh_disk(radius=1.0, mesh_size=0.2, embed_points=[(1.5, 0.0, 0.05)])
    with pytest.raises(ValueError, match="transfinite_n"):
        gmsh_disk(radius=1.0, mesh_size=0.2, transfinite_n=6, embed_points=[(x_arc[0], x_arc[1], 0.05)])
