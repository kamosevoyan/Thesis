"""Tests for unified (DG_)?(P|Q){n}(_3D)? Lagrange elements and high-order isoparametric Gmsh mappings."""

from __future__ import annotations

import numpy as np
import pytest

from fem import (
    DGPoissonSIPGForm,
    DirichletBC,
    FunctionSpace,
    IsoparametricMap,
    PointSourceLinearForm,
    PoissonForm,
    SourceLinearForm,
    assemble_system,
    assemble_vector,
    compute_domain_measure,
    compute_errors,
    create_element,
    evaluate_at_points,
    solve_linear,
)
from fem.elements import (
    DiscontinuousLagrangeP0,
    DiscontinuousLagrangeQ1,
    LagrangeP1,
    LagrangeP2,
    LagrangeP3,
    LagrangeQ1,
    LagrangeQuad,
    LagrangeTetra,
    LagrangeTriangle,
)
from fem.elements.lagrange import lagrange_orientation_flip_perm, lagrange_reference_nodes
from fem.mesh import (
    GMSH_MAX_ORDER,
    Mesh,
    gmsh_disk,
    gmsh_disk_quad,
    gmsh_ellipse,
    gmsh_lshape,
    gmsh_rectangle,
    gmsh_sphere,
)

# ---------------------------------------------------------------------------
# 1. Unified factory interface & basis properties for (DG_)?(P|Q){n}(_3D)?
# ---------------------------------------------------------------------------


def test_unified_lagrange_factory_and_validation():
    """Verify unified (DG_)?(P|Q){n}(_3D)? parsing, family-with-degree creation, and clear error messages."""
    # Direct regex names across degrees 0..10
    for n in range(1, 11):
        ep = create_element(f"P{n}")
        eq = create_element(f"Q{n}")
        et = create_element(f"P{n}_3D")
        assert isinstance(ep, LagrangeTriangle) and ep.degree == n and ep.name == f"P{n}"
        assert isinstance(eq, LagrangeQuad) and eq.degree == n and eq.name == f"Q{n}"
        assert isinstance(et, LagrangeTetra) and et.degree == n and et.name == f"P{n}_3D"
        assert ep.n_dofs == (n + 1) * (n + 2) // 2
        assert eq.n_dofs == (n + 1) ** 2
        assert et.n_dofs == (n + 1) * (n + 2) * (n + 3) // 6

    for n in range(0, 11):
        dp = create_element(f"DG_P{n}")
        dq = create_element(f"DG_Q{n}")
        dt = create_element(f"DG_P{n}_3D")
        assert dp.dof_layout.discontinuous and dp.degree == n and dp.name == f"DG_P{n}"
        assert dq.dof_layout.discontinuous and dq.degree == n and dq.name == f"DG_Q{n}"
        assert dt.dof_layout.discontinuous and dt.degree == n and dt.name == f"DG_P{n}_3D"

    # Family-with-degree interface
    assert create_element("P", degree=5).name == "P5"
    assert create_element("DG_P", degree=4).name == "DG_P4"
    assert create_element("Q", degree=6).name == "Q6"
    assert create_element("DG_Q", degree=0).name == "DG_Q0"
    assert create_element("P_3D", degree=3).name == "P3_3D"
    assert create_element("DG_P_3D", degree=2).name == "DG_P2_3D"

    # Backward-compatible subclass types
    assert isinstance(create_element("P1"), LagrangeP1)
    assert isinstance(create_element("P2"), LagrangeP2)
    assert isinstance(create_element("P3"), LagrangeP3)
    assert isinstance(create_element("Q1"), LagrangeQ1)
    assert isinstance(create_element("DG_P0"), DiscontinuousLagrangeP0)
    assert isinstance(create_element("DG_Q1"), DiscontinuousLagrangeQ1)

    # Validation errors
    for bad in ("P0", "Q0", "P0_3D"):
        with pytest.raises(ValueError, match="does not exist"):
            create_element(bad)
    with pytest.raises(ValueError, match="hexahedral"):
        create_element("Q2_3D")
    with pytest.raises(ValueError, match="requires specifying `degree="):
        create_element("P")
    with pytest.raises(TypeError, match="integer"):
        LagrangeTriangle(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        LagrangeQuad(-1, discontinuous=True)


def test_lagrange_kronecker_delta_derivatives_and_monomial_consistency():
    """Verify Kronecker delta, partition of unity, 1st..3rd FD derivatives, and `_ensure_coeffs()`."""
    for fam, ctype, max_p in (("P", "triangle", 10), ("Q", "quad", 10), ("P_3D", "tetra", 5)):
        for p in range(1, max_p + 1):
            name = f"P{p}_3D" if fam == "P_3D" else f"{fam}{p}"
            el = create_element(name)
            nodes = lagrange_reference_nodes(ctype, p)
            tab_n = el.tabulate(nodes, max_deriv=0)
            assert np.max(np.abs(tab_n.values - np.eye(len(nodes)))) < 1e-12

            pt = np.array([[0.21, 0.31, 0.17]]) if ctype == "tetra" else np.array([[0.23, 0.37]])
            t0 = el.tabulate(pt, max_deriv=3)
            assert abs(float(np.sum(t0.values)) - 1.0) < 1e-12
            assert float(np.max(np.abs(np.sum(t0.grads, axis=1)))) < 1e-11
            assert float(np.max(np.abs(np.sum(t0.hess, axis=1)))) < 1e-9

            # Finite-difference check for grads, hess, d3
            eps = 1e-6
            for a in range(pt.shape[1]):
                e = np.zeros_like(pt)
                e[0, a] = eps
                g_fd = (el.tabulate(pt + e, 0).values - el.tabulate(pt - e, 0).values) / (2.0 * eps)
                h_fd = (el.tabulate(pt + e, 1).grads - el.tabulate(pt - e, 1).grads) / (2.0 * eps)
                d3_fd = (el.tabulate(pt + e, 2).hess - el.tabulate(pt - e, 2).hess) / (2.0 * eps)
                assert np.max(np.abs(g_fd - t0.grads[..., a])) < 1e-5
                assert np.max(np.abs(h_fd - t0.hess[..., :, a])) < 1e-4
                assert np.max(np.abs(d3_fd - t0.d3[..., :, :, a])) < 1e-2

            # Verify lazy monomial expansion matches direct tabulation (for moderate degrees where monomials are stable)
            if p <= 6 and (ctype != "tetra" or p <= 4):
                exps, C = el._ensure_coeffs()
                if ctype == "tetra":
                    x, y, z = pt[0]
                    mon = np.array([(x**a) * (y**b) * (z**c) for a, b, c in exps], dtype=np.float64)
                else:
                    x, y = pt[0]
                    mon = np.array([(x**a) * (y**b) for a, b in exps], dtype=np.float64)
                assert np.max(np.abs(C @ mon - t0.values[0])) < 1e-10


# ---------------------------------------------------------------------------
# 2. IsoparametricMap unification & Mesh high-order orientation flip
# ---------------------------------------------------------------------------


def test_isoparametric_map_unified_interface_and_orientation_flip():
    """Verify IsoparametricMap string/for_mesh constructors, validation, and high-order orientation flipping."""
    # String constructor + auto use_geo_cells
    m_q1 = IsoparametricMap("Q1")
    assert m_q1.degree == 1 and m_q1.use_geo_cells is False
    m_q4 = IsoparametricMap("Q4")
    assert m_q4.degree == 4 and m_q4.use_geo_cells is True
    m_p5 = IsoparametricMap("P5")
    assert m_p5.degree == 5 and m_p5.use_geo_cells is True
    m_t3 = IsoparametricMap("P3_3D")
    assert m_t3.degree == 3 and m_t3.use_geo_cells is True

    with pytest.raises(ValueError, match="continuous"):
        IsoparametricMap("DG_P2")
    with pytest.raises(ValueError, match="degree >= 1"):
        IsoparametricMap("DG_Q0")

    # High-order CW orientation flip on triangle (order=4), quad (order=3), and tetra (order=3)
    for ctype, order in (("triangle", 4), ("quad", 3), ("tetra", 3)):
        ref_nodes = lagrange_reference_nodes(ctype, order)
        # Apply a mild nonlinear diffeomorphism so curved nodes are distinct from linear positions
        if ctype == "tetra":
            pts = ref_nodes.copy()
            pts[:, 0] += 0.05 * ref_nodes[:, 1] * ref_nodes[:, 2]
            cw_prim = np.array([[0, 1, 3, 2]], dtype=np.int64)
        elif ctype == "quad":
            pts = ref_nodes.copy()
            pts[:, 0] += 0.06 * ref_nodes[:, 1] * (1.0 - ref_nodes[:, 1])
            cw_prim = np.array([[0, 3, 2, 1]], dtype=np.int64)
        else:
            pts = ref_nodes.copy()
            pts[:, 0] += 0.05 * ref_nodes[:, 1] * (1.0 - ref_nodes[:, 0] - ref_nodes[:, 1])
            cw_prim = np.array([[0, 2, 1]], dtype=np.int64)

        flip = lagrange_orientation_flip_perm(ctype, order)
        geo_cw = flip[None, :].copy()
        m_flipped = Mesh(points=pts, cells=cw_prim, cell_type=ctype, geo_cells=geo_cw, geo_order=order)
        # After Mesh._ensure_positive_orientation(), geo_cells should recover canonical [0, 1, ..., N-1]
        assert np.array_equal(m_flipped.geo_cells[0], np.arange(len(ref_nodes)))
        gmap = IsoparametricMap.for_mesh(m_flipped)
        assert gmap.degree == order and gmap.use_geo_cells is True
        test_pt = np.array([[0.2, 0.25, 0.2]]) if ctype == "tetra" else np.array([[0.3, 0.35]])
        geom = gmap.evaluate(m_flipped, test_pt, compute_hess=True, compute_d3=True)
        assert float(geom.det_J[0, 0]) > 0.0
        assert geom.H_F is not None and geom.D3_F is not None


# ---------------------------------------------------------------------------
# 3. Gmsh high-order extraction (orders 1..10) & domain measure convergence
# ---------------------------------------------------------------------------


def test_gmsh_high_order_mesh_extraction_and_validation():
    """Verify Gmsh supports orders 1..10 on triangles & quads and 1..4 on spheres with rapid area/volume convergence."""
    assert GMSH_MAX_ORDER == 10

    # Triangles: orders 1..10
    tri_errs = {}
    for order in (1, 2, 4, 6, 8, 10):
        m = gmsh_disk(1.0, 0.55, order=order)
        assert m.geo_order == order
        assert (m.geo_cells is None) if order == 1 else (m.geo_cells.shape[1] == (order + 1) * (order + 2) // 2)
        V = FunctionSpace(m, create_element(f"P{order}"))
        assert (V.geometry_map.degree if not V.geometry_map.is_affine else 1) == order
        tri_errs[order] = abs(compute_domain_measure(V) - np.pi)
    assert tri_errs[2] < 5e-4
    assert tri_errs[4] < 5e-7
    assert tri_errs[8] < 1e-12
    assert tri_errs[10] < 1e-12

    # Quads: orders 1..10
    quad_errs = {}
    for order in (1, 2, 4, 6, 8, 10):
        m = gmsh_disk_quad(1.0, 0.5, order=order, structured=True, transfinite_n=4)
        assert m.geo_order == order
        assert (m.geo_cells is None) if order == 1 else (m.geo_cells.shape[1] == (order + 1) ** 2)
        V = FunctionSpace(m, create_element(f"Q{order}"))
        assert V.geometry_map.degree == order
        quad_errs[order] = abs(compute_domain_measure(V) - np.pi)
    assert quad_errs[2] < 1e-3
    assert quad_errs[4] < 1e-6
    assert quad_errs[8] < 1e-12
    assert quad_errs[10] < 1e-11

    # Ellipse (tri & quad order=4), rectangle (order=3), lshape (order=3)
    m_ell_t = gmsh_ellipse(1.4, 0.8, mesh_size=0.45, order=4)
    assert abs(compute_domain_measure(FunctionSpace(m_ell_t, create_element("P4"))) - np.pi * 1.4 * 0.8) < 1e-5
    m_ell_q = gmsh_ellipse(1.4, 0.8, mesh_size=0.45, order=4, transfinite_n=4, to_quads=True)
    assert abs(compute_domain_measure(FunctionSpace(m_ell_q, create_element("Q4"))) - np.pi * 1.4 * 0.8) < 5e-5
    m_rect = gmsh_rectangle(mesh_size=0.5, order=3, to_quads=True)
    assert m_rect.geo_order == 3 and m_rect.geo_cells is not None and m_rect.geo_cells.shape[1] == 16
    m_ls = gmsh_lshape(mesh_size=0.6, order=3)
    assert m_ls.geo_order == 3 and abs(compute_domain_measure(FunctionSpace(m_ls, create_element("P3"))) - 3.0) < 1e-12

    # 3D sphere: orders 1..4
    vol_exact = 4.0 * np.pi / 3.0
    m_s1 = gmsh_sphere(1.0, 0.85, order=1)
    m_s4 = gmsh_sphere(1.0, 0.85, order=4)
    err1 = abs(compute_domain_measure(FunctionSpace(m_s1, create_element("P1_3D"))) - vol_exact)
    err4 = abs(compute_domain_measure(FunctionSpace(m_s4, create_element("P4_3D"))) - vol_exact)
    assert err4 < 5e-3 and err4 < err1 * 1e-2

    # Order validation
    with pytest.raises(ValueError, match="1..10"):
        gmsh_disk(1.0, 0.5, order=0)
    with pytest.raises(ValueError, match="1..10"):
        gmsh_disk(1.0, 0.5, order=11)
    with pytest.raises(TypeError, match="integer"):
        gmsh_disk_quad(1.0, 0.5, order=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="to_quads='split'"):
        gmsh_disk(1.0, 0.5, order=2, to_quads="split")


# ---------------------------------------------------------------------------
# 4. High-order isoparametric PDE benchmarks (P{n}, Q{n}, DG_P{n}, DG_Q{n}, P{n}_3D)
# ---------------------------------------------------------------------------


def test_isoparametric_poisson_p_convergence_tri_quad_dg_and_3d():
    """Verify exponential p-convergence of curved P{n}, Q{n}, DG_P{n}, DG_Q{n}, and 3D P{n}_3D on curved domains."""
    u_2d = lambda x, y: 1.0 - x**2 - y**2

    # Continuous P2 -> P4 -> P6 and Q2 -> Q4 -> Q6 on curved unit disk
    errs_p = {}
    errs_q = {}
    for order in (2, 4, 6):
        mt = gmsh_disk(1.0, 0.45, order=order)
        Vt = FunctionSpace(mt, create_element(f"P{order}"))
        At, bt = assemble_system(Vt, PoissonForm(), SourceLinearForm(4.0))
        bct = DirichletBC(Vt, 0.0, tag="outer")
        ut = bct.recover(solve_linear(*bct.apply(At, bt)))
        errs_p[order] = compute_errors(Vt, ut, u_2d)["L2"]

        mq = gmsh_disk_quad(1.0, 0.45, order=order, structured=True, transfinite_n=4)
        Vq = FunctionSpace(mq, create_element(f"Q{order}"))
        Aq, bq = assemble_system(Vq, PoissonForm(), SourceLinearForm(4.0))
        bcq = DirichletBC(Vq, 0.0, tag="outer")
        uq = bcq.recover(solve_linear(*bcq.apply(Aq, bq)))
        errs_q[order] = compute_errors(Vq, uq, u_2d)["L2"]

    assert errs_p[2] < 1e-3 and errs_p[4] < 5e-6 and errs_p[6] < 5e-9
    assert errs_q[2] < 1e-3 and errs_q[4] < 2e-6 and errs_q[6] < 5e-9

    # Discontinuous DG_P3, DG_P5, DG_Q3, DG_Q5 on curved disk with Nitsche DirichletBC
    for name, m, tol in (
        ("DG_P3", gmsh_disk(1.0, 0.45, order=3), 3e-4),
        ("DG_P5", gmsh_disk(1.0, 0.45, order=5), 1e-6),
        ("DG_Q3", gmsh_disk_quad(1.0, 0.45, order=3, structured=True, transfinite_n=4), 2e-4),
        ("DG_Q5", gmsh_disk_quad(1.0, 0.45, order=5, structured=True, transfinite_n=4), 2e-7),
    ):
        Vd = FunctionSpace(m, create_element(name))
        Ad, bd = assemble_system(Vd, DGPoissonSIPGForm(penalty=30.0), SourceLinearForm(4.0))
        bcd = DirichletBC(Vd, 0.0, tag="outer", method="nitsche", penalty=30.0)
        ud = bcd.recover(solve_linear(*bcd.apply(Ad, bd)))
        assert compute_errors(Vd, ud, u_2d)["L2"] < tol

    # Subparametric (P2 on geo=4) and PointSourceLinearForm Taylor-jet consistency on curved Q4
    m_q4 = gmsh_disk_quad(1.0, 0.45, order=4, structured=True, transfinite_n=4)
    V_q4 = FunctionSpace(m_q4, create_element("Q4"))
    b_pt = assemble_vector(V_q4, PointSourceLinearForm([0.25, -0.35], weights=1.0))
    u_lin = 1.0 + 2.0 * V_q4.dof_coords[:, 0] - 3.0 * V_q4.dof_coords[:, 1]
    assert abs(float(b_pt @ u_lin) - (1.0 + 2.0 * 0.25 - 3.0 * (-0.35))) < 1e-11
    ev = evaluate_at_points(V_q4, u_lin, np.array([[0.25, -0.35]]))
    assert abs(float(ev["values"][0]) - (1.0 + 2.0 * 0.25 - 3.0 * (-0.35))) < 1e-11

    # 3D curved sphere Poisson with P2_3D, P3_3D, P4_3D (tests 3D edge & 6-way face DOF conformity)
    u_3d = lambda x, y, z: 1.0 - x**2 - y**2 - z**2
    errs_3d = {}
    for order in (2, 3, 4):
        ms = gmsh_sphere(1.0, 0.85, order=order)
        Vs = FunctionSpace(ms, create_element(f"P{order}_3D"))
        As, bs = assemble_system(Vs, PoissonForm(), SourceLinearForm(6.0))
        bcs = DirichletBC(Vs, 0.0, tag="outer")
        us = bcs.recover(solve_linear(*bcs.apply(As, bs)))
        errs_3d[order] = compute_errors(Vs, us, u_3d)["L2"]
    assert errs_3d[3] < errs_3d[2] * 0.35
    assert errs_3d[4] < errs_3d[3] * 0.40
    assert errs_3d[4] < 4e-3
