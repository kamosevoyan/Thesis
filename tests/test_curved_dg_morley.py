"""Tests for curved-facet DGPoissonSIPGForm, curved MorleyP2 DOF transform, and DG linear forms."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import Delaunay

from fem import (
    DGPoissonSIPGForm,
    FunctionSpace,
    PointSourceLinearForm,
    SourceLinearForm,
    assemble_system,
    compute_errors,
    create_element,
    solve_linear,
)
from fem.mesh import Mesh, structured_rectangle_tri


def _make_curved_disk(n_rings: int, n_sec: int = 8) -> Mesh:
    """Build a conforming quadratic (geo_order=2) curved unit-disk triangulation."""
    pts = [[0.0, 0.0]]
    for r_idx in range(1, n_rings + 1):
        r = r_idx / n_rings
        n_theta = n_sec * r_idx
        for k in range(n_theta):
            th = 2.0 * np.pi * k / n_theta
            pts.append([r * np.cos(th), r * np.sin(th)])
    pts_arr = np.asarray(pts, dtype=np.float64)
    cells = Delaunay(pts_arr).simplices.copy()
    for idx, c in enumerate(cells):
        p0, p1, p2 = pts_arr[c[0]], pts_arr[c[1]], pts_arr[c[2]]
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]) < 0.0:
            cells[idx] = [c[0], c[2], c[1]]

    is_bdry_v = np.isclose(np.linalg.norm(pts_arr, axis=1), 1.0, atol=1e-12)
    pts_list = pts_arr.tolist()
    edge_mid: dict[tuple[int, int], int] = {}
    geo_cells = []
    for c in cells:
        v0, v1, v2 = int(c[0]), int(c[1]), int(c[2])
        mids = []
        for a, b in ((v1, v2), (v2, v0), (v0, v1)):
            key = (min(a, b), max(a, b))
            if key not in edge_mid:
                pm = 0.5 * (np.asarray(pts_list[a]) + np.asarray(pts_list[b]))
                if is_bdry_v[a] and is_bdry_v[b]:
                    pm = pm / np.linalg.norm(pm)
                edge_mid[key] = len(pts_list)
                pts_list.append(pm.tolist())
            mids.append(edge_mid[key])
        geo_cells.append([v0, v1, v2, mids[0], mids[1], mids[2]])

    return Mesh(
        np.asarray(pts_list, dtype=np.float64),
        cells.astype(np.int64),
        "triangle",
        geo_cells=np.asarray(geo_cells, dtype=np.int64),
        geo_order=2,
    )


def test_morley_curved_midpoint_normal_kronecker_delta():
    """MorleyP2 edge normal-derivative DOFs must satisfy exact Kronecker delta on curved edges."""
    mesh = _make_curved_disk(n_rings=1, n_sec=8)
    el = create_element("Morley")
    V = FunctionSpace(mesh, el)

    ref_verts = mesh.ref_cell.vertices
    ref_mids = np.array([0.5 * (ref_verts[a] + ref_verts[b]) for a, b in mesh.ref_cell.local_edges])
    dxi = np.array([ref_verts[b] - ref_verts[a] for a, b in mesh.ref_cell.local_edges])
    c_arr = np.arange(mesh.n_cells, dtype=np.int64)

    geom_mid = V.geometry_map.evaluate(mesh, ref_mids, c_arr)
    tab_mid = el.tabulate(ref_mids, max_deriv=1)
    basis_mid = el.pushforward(tab_mid, geom_mid, mesh, c_arr, is_affine=False, geometry_map=V.geometry_map)

    dx_ds = np.einsum("ceab,eb->cea", geom_mid.J, dxi)
    t_hat = dx_ds / np.linalg.norm(dx_ds, axis=-1, keepdims=True)
    n_cand = np.stack([t_hat[..., 1], -t_hat[..., 0]], axis=-1)
    n_chord = mesh.edge_normals[mesh.cell_to_edges[c_arr]]
    n_true = np.where(np.sum(n_cand * n_chord, axis=-1, keepdims=True) >= 0.0, n_cand, -n_cand)

    dn_vals = np.einsum("ceia,cea->cei", basis_mid.grads, n_true)
    expected = np.zeros((mesh.n_cells, 3, 6), dtype=np.float64)
    for e in range(3):
        expected[:, e, 3 + e] = 1.0
    assert np.max(np.abs(dn_vals - expected)) < 1e-13


@pytest.mark.parametrize("element_name,min_rate", [("DG_P1", 1.8), ("CR", 1.8), ("Morley", 3.2)])
def test_dg_sipg_curved_disk_convergence(element_name: str, min_rate: float):
    """DGPoissonSIPGForm with curved normals/arc lengths achieves optimal rates on order=2 disks."""
    u_exact = lambda x, y: (1.0 - x**2 - y**2) / 4.0
    grad_exact = lambda x, y: (-0.5 * x, -0.5 * y)

    errs = []
    for nr in (2, 4):
        mesh = _make_curved_disk(n_rings=nr, n_sec=8)
        V = FunctionSpace(mesh, create_element(element_name))
        dg_form = DGPoissonSIPGForm(penalty=10.0, f=1.0, dirichlet_tags=("boundary",), g_dirichlet=0.0)
        A, b = assemble_system(V, dg_form)
        u_h = solve_linear(A, b)
        errs.append(compute_errors(V, u_h, u_exact, grad_exact)["L2"])

    rate = np.log2(errs[0] / errs[1])
    assert rate >= min_rate, f"{element_name} curved disk L2 rate {rate:.2f} < {min_rate}"


def test_dg_sipg_curved_mixed_neumann_accuracy():
    """Curved Neumann and Dirichlet facets in DGPoissonSIPGForm stay accurate on order=2 disks."""
    mesh = _make_curved_disk(n_rings=2, n_sec=8)
    bdry_edges = np.where(mesh.is_boundary_edge)[0]
    mids_x = 0.5 * (mesh.points[mesh.edges[bdry_edges, 0], 0] + mesh.points[mesh.edges[bdry_edges, 1], 0])
    mesh.facet_tags["dir_half"] = np.zeros(mesh.n_edges, dtype=bool)
    mesh.facet_tags["neu_half"] = np.zeros(mesh.n_edges, dtype=bool)
    mesh.facet_tags["dir_half"][bdry_edges[mids_x >= 0.0]] = True
    mesh.facet_tags["neu_half"][bdry_edges[mids_x < 0.0]] = True

    u_lin = lambda x, y: 2.0 * x - 3.0 * y + 1.0
    g_neu = lambda x, y: 2.0 * x - 3.0 * y

    V = FunctionSpace(mesh, create_element("Morley"))
    dg_form = DGPoissonSIPGForm(
        penalty=10.0,
        f=0.0,
        dirichlet_tags=("dir_half",),
        neumann_tags=("neu_half",),
        g_dirichlet=u_lin,
        g_neumann=g_neu,
    )
    A, b = assemble_system(V, dg_form)
    u_h = solve_linear(A, b)
    err = compute_errors(V, u_h, u_lin)["L2"]
    assert err < 2e-4


@pytest.mark.parametrize("element_name", ["DG_P1", "CR", "Morley"])
def test_dg_sipg_assemble_system_accepts_linear_forms(element_name: str):
    """assemble_system(V, dg_form, linear_form) adds PointSourceLinearForm and SourceLinearForm to b."""
    mesh = structured_rectangle_tri(6, 6)
    V = FunctionSpace(mesh, create_element(element_name))
    dg_form = DGPoissonSIPGForm(penalty=10.0, f=0.0, dirichlet_tags=("boundary",), g_dirichlet=0.0)
    pt_lf = PointSourceLinearForm([0.5, 0.5], weights=2.5)

    A1, b1 = assemble_system(V, dg_form, pt_lf)
    A2, b2 = assemble_system(V, dg_form)
    pt_lf.assemble(V, b2)

    assert np.allclose(b1, b2)
    assert np.isclose(b1.sum(), 2.5)

    # Also verify combined [SourceLinearForm, PointSourceLinearForm]
    _, b_comb = assemble_system(V, dg_form, [SourceLinearForm(1.0), pt_lf])
    dg_f1 = DGPoissonSIPGForm(penalty=10.0, f=1.0, dirichlet_tags=("boundary",), g_dirichlet=0.0)
    _, b_ref = assemble_system(V, dg_f1)
    pt_lf.assemble(V, b_ref)
    assert np.allclose(b_comb, b_ref)
