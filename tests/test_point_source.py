"""Tests for Dirac delta PointSourceLinearForm, evaluate_at_points, and embedded Gmsh grading."""

import numpy as np
import pytest

from fem import (
    BiharmonicForm,
    ClampedBC,
    DirichletBC,
    FunctionSpace,
    NitscheDirichletBC,
    PointSourceLinearForm,
    PoissonForm,
    PoissonHermiteBC,
    SimplySupportedBC,
    assemble_system,
    compute_errors,
    convergence_study,
    create_element,
    evaluate_at_points,
    solve_linear,
)
from fem.mesh import gmsh_disk, gmsh_sphere, structured_box_tet, structured_rectangle_quad, structured_rectangle_tri
from fem.reference.quadrature import get_quadrature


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
