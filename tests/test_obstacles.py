"""Tests for Gmsh 2D physical obstacle cut-outs (`obstacles=...`) and interior-tag guards on weak BCs."""

from __future__ import annotations

import numpy as np
import pytest

from fem import (
    AbsorbingBC,
    CircleBoundary,
    CompositeBC,
    DGPoissonSIPGForm,
    DirichletBC,
    EllipseBoundary,
    FunctionSpace,
    IsoparametricMap,
    LagrangeMultiplierDirichletBC,
    NeumannBC,
    NitscheDirichletBC,
    PenaltyDirichletBC,
    PoissonForm,
    RobinBC,
    SourceLinearForm,
    WaveEquation,
    assemble_system,
    compute_errors,
    create_element,
    solve_linear,
)
from fem.forms import iter_boundary_facets
from fem.mesh import gmsh_disk, gmsh_disk_quad, gmsh_ellipse, gmsh_rectangle


def test_gmsh_rectangle_double_slit_obstacles_tri_and_quad():
    """Cut-out barrier walls on gmsh_rectangle produce exact areas and true exterior boundary edges."""
    x_wall = 0.7
    tw2 = 0.01
    sw2 = 0.02
    y1, y2 = 0.32, 0.68
    expected_area = 2.0 - 2.0 * tw2 * (1.0 - 4.0 * sw2)

    rects = [
        ((x_wall - tw2, x_wall + tw2), (0.0, y1 - sw2)),
        ((x_wall - tw2, x_wall + tw2), (y1 + sw2, y2 - sw2)),
        ((x_wall - tw2, x_wall + tw2), (y2 + sw2, 1.0)),
    ]

    # Shared tag ("wall") with triangle mesh
    m_tri = gmsh_rectangle(
        x_bounds=(0.0, 2.0),
        y_bounds=(0.0, 1.0),
        mesh_size=0.08,
        obstacles={"wall": (rects, 0.02)},
        recombine=False,
    )
    assert m_tri.cell_type == "triangle"
    assert abs(float(m_tri.cell_measures.sum()) - expected_area) < 1e-10
    w_mask = m_tri.facet_tags["wall"]
    assert int(w_mask.sum()) > 0
    assert bool(np.all(m_tri.is_boundary_edge[w_mask]))
    assert bool(np.all(m_tri.facet_tags["boundary"][w_mask]))
    for side in ("left", "right", "top", "bottom"):
        s_mask = m_tri.facet_tags[side]
        assert int(s_mask.sum()) > 0
        assert bool(np.all(m_tri.is_boundary_edge[s_mask]))

    # Separate tags with recombined quad mesh
    m_quad = gmsh_rectangle(
        x_bounds=(0.0, 2.0),
        y_bounds=(0.0, 1.0),
        mesh_size=0.08,
        obstacles={"wall_b": (rects[0], 0.02), "wall_m": (rects[1], 0.02), "wall_t": (rects[2], 0.02)},
        recombine=True,
    )
    assert m_quad.cell_type == "quad"
    assert abs(float(m_quad.cell_measures.sum()) - expected_area) < 1e-10
    for tag in ("wall_b", "wall_m", "wall_t", "left", "right", "top", "bottom"):
        mask = m_quad.facet_tags[tag]
        assert int(mask.sum()) > 0
        assert bool(np.all(m_quad.is_boundary_edge[mask]))

    # Bare obstacle shorthands (single rect, single circle, sequence of tuples)
    m_bare_rect = gmsh_rectangle((0.0, 1.0), (0.0, 1.0), mesh_size=0.15, obstacles=((0.3, 0.7), (0.3, 0.7)))
    assert abs(float(m_bare_rect.cell_measures.sum()) - (1.0 - 0.16)) < 1e-10
    assert bool(np.all(m_bare_rect.is_boundary_edge[m_bare_rect.facet_tags["obstacle_0"]]))

    m_seq = gmsh_rectangle(
        (0.0, 2.0),
        (0.0, 1.0),
        mesh_size=0.12,
        obstacles=[
            (CircleBoundary(0.15, center=(0.5, 0.5)), 0.05, "cyl"),
            ([(1.3, 0.3), (1.7, 0.5), (1.3, 0.7)], "wedge"),
        ],
    )
    assert int(m_seq.facet_tags["cyl"].sum()) > 0
    assert int(m_seq.facet_tags["wedge"].sum()) > 0
    assert bool(np.all(m_seq.is_boundary_edge[m_seq.facet_tags["cyl"]]))
    assert bool(np.all(m_seq.is_boundary_edge[m_seq.facet_tags["wedge"]]))


def test_gmsh_obstacles_combined_with_embeds_and_conic_domains():
    """Verify obstacles work on disk/disk_quad/ellipse and alongside embed_curves & embed_points."""
    # Combined rectangle with cut-out wall + interior embedded slit curve + embedded point
    m_comb = gmsh_rectangle(
        (0.0, 2.0),
        (0.0, 1.0),
        mesh_size=0.1,
        obstacles={"wall_b": ((0.68, 0.72), (0.0, 0.4)), "wall_t": ((0.68, 0.72), (0.6, 1.0))},
        embed_curves={"slit": ([(0.7, 0.4), (0.7, 0.6)], 0.04)},
        embed_points=[(1.4, 0.5, 0.04)],
    )
    assert bool(np.all(m_comb.is_boundary_edge[m_comb.facet_tags["wall_b"]]))
    assert bool(np.all(m_comb.is_boundary_edge[m_comb.facet_tags["wall_t"]]))
    assert int(m_comb.facet_tags["slit"].sum()) > 0
    assert bool(np.all(~m_comb.is_boundary_edge[m_comb.facet_tags["slit"]]))

    # Annulus via gmsh_disk with to_quads='split' keeps inner hole radius intact (not projected onto r=1)
    r_in, r_out = 0.4, 1.0
    m_ann_split = gmsh_disk(radius=r_out, mesh_size=0.18, obstacles={"inner": CircleBoundary(r_in)}, to_quads="split")
    assert m_ann_split.cell_type == "quad"
    rad_in = np.linalg.norm(m_ann_split.points[m_ann_split.boundary_vertices("inner")], axis=1)
    rad_out = np.linalg.norm(m_ann_split.points[m_ann_split.boundary_vertices("outer")], axis=1)
    assert np.max(np.abs(rad_out - r_out)) < 1e-12
    assert np.max(np.abs(rad_in - r_in)) < 0.03

    # gmsh_disk_quad with rectangular hole
    m_dq = gmsh_disk_quad(radius=1.0, mesh_size=0.2, obstacles={"slot": ((-0.3, 0.3), (-0.15, 0.15))})
    assert m_dq.cell_type == "quad"
    assert bool(np.all(m_dq.is_boundary_edge[m_dq.facet_tags["slot"]]))

    # gmsh_ellipse with vertical ellipse hole (rx < ry)
    m_ell = gmsh_ellipse(
        rx=1.5, ry=1.0, mesh_size=0.2, obstacles={"hole": EllipseBoundary(0.2, 0.45, center=(0.1, 0.0))}
    )
    assert int(m_ell.facet_tags["hole"].sum()) > 0
    assert bool(np.all(m_ell.is_boundary_edge[m_ell.facet_tags["hole"]]))


def test_curved_annulus_poisson_with_dg_and_isoparametric_p2():
    """Harmonic annulus problem u(r) = ln(r / r0) / ln(r1 / r0) converges accurately with DG_P1, DG_P2, and P2."""
    r0, r1 = 0.4, 1.0
    u_ex = lambda x, y: np.log(np.hypot(x, y) / r0) / np.log(r1 / r0)

    mesh = gmsh_disk(
        radius=r1,
        mesh_size=0.14,
        order=2,
        obstacles={"inner": (CircleBoundary(r0), 0.08)},
    )
    gmap = IsoparametricMap(create_element("P2"))

    errs: dict[str, float] = {}
    for name in ("P2", "DG_P1", "DG_P2"):
        V = FunctionSpace(mesh, create_element(name), geometry_map=gmap)
        form = PoissonForm() if name == "P2" else DGPoissonSIPGForm(penalty=12.0)
        A, b = assemble_system(V, form, SourceLinearForm(0.0))
        bc = CompositeBC(V, [DirichletBC(V, 0.0, tag="inner"), DirichletBC(V, 1.0, tag="outer")])
        A_bc, b_bc = bc.apply(A, b)
        u = bc.recover(solve_linear(A_bc, b_bc, backend="scipy"))
        errs[name] = float(compute_errors(V, u, u_ex)["L2"])

    assert errs["DG_P1"] < 5e-3
    assert errs["DG_P2"] < 2e-4
    assert errs["P2"] < 2e-4
    assert errs["DG_P2"] < 0.1 * errs["DG_P1"]


def test_gmsh_obstacles_validation_errors():
    """Invalid obstacle geometries, tags, disjoint placements, and conflicts raise clear ValueErrors."""
    with pytest.raises(ValueError, match="x1 > x0"):
        gmsh_rectangle((0, 1), (0, 1), mesh_size=0.2, obstacles={"bad": ((0.6, 0.4), (0.2, 0.8))})
    with pytest.raises(ValueError, match="zero area|degenerate|collinear"):
        gmsh_rectangle((0, 1), (0, 1), mesh_size=0.2, obstacles={"bad": [(0.2, 0.2), (0.5, 0.5), (0.8, 0.8)]})
    with pytest.raises(ValueError, match="h_loc must be > 0"):
        gmsh_rectangle((0, 1), (0, 1), mesh_size=0.2, obstacles={"bad": (((0.3, 0.6), (0.3, 0.6)), -0.05)})
    with pytest.raises(ValueError, match="conflicts with reserved"):
        gmsh_rectangle((0, 1), (0, 1), mesh_size=0.2, obstacles={"left": ((0.3, 0.6), (0.3, 0.6))})
    with pytest.raises(ValueError, match="conflicts with reserved"):
        gmsh_rectangle(
            (0, 1),
            (0, 1),
            mesh_size=0.2,
            embed_curves={"mid": [(0.5, 0.0), (0.5, 1.0)]},
            obstacles={"mid": ((0.2, 0.3), (0.2, 0.3))},
        )
    with pytest.raises(ValueError, match="does not overlap"):
        gmsh_rectangle((0, 1), (0, 1), mesh_size=0.2, obstacles={"out": ((1.5, 1.8), (0.2, 0.8))})
    with pytest.raises(ValueError, match="does not overlap"):
        gmsh_rectangle(
            (0, 1),
            (0, 1),
            mesh_size=0.2,
            obstacles={"wall": [((0.4, 0.5), (0.0, 0.4)), ((2.0, 2.2), (0.0, 0.4))]},
        )
    with pytest.raises(ValueError, match="remove the entire domain"):
        gmsh_rectangle((0, 1), (0, 1), mesh_size=0.2, obstacles={"all": ((-0.1, 1.1), (-0.1, 1.1))})
    with pytest.raises(ValueError, match="strictly inside cut-out obstacle"):
        gmsh_rectangle(
            (0, 1),
            (0, 1),
            mesh_size=0.2,
            obstacles={"box": ((0.3, 0.7), (0.3, 0.7))},
            embed_points=[(0.5, 0.5, 0.05)],
        )
    with pytest.raises(ValueError, match="completely inside cut-out obstacles"):
        gmsh_rectangle(
            (0, 1),
            (0, 1),
            mesh_size=0.2,
            obstacles={"box": ((0.3, 0.7), (0.3, 0.7))},
            embed_curves={"inside": [(0.4, 0.5), (0.6, 0.5)]},
        )
    with pytest.raises(ValueError, match="incompatible with `embed_curves` / `obstacles`"):
        gmsh_disk(mesh_size=0.2, transfinite_n=5, obstacles={"hole": CircleBoundary(0.3)})
    with pytest.raises(ValueError, match="incompatible with `embed_curves` / `obstacles`"):
        gmsh_disk_quad(mesh_size=0.2, structured=True, obstacles={"hole": CircleBoundary(0.3)})
    with pytest.raises(ValueError, match="incompatible with `embed_curves` / `obstacles`"):
        gmsh_ellipse(mesh_size=0.2, transfinite_n=5, obstacles={"hole": CircleBoundary(0.3)})


def test_interior_tag_guard_on_weak_bcs_and_iter_boundary_facets():
    """Weak BCs and iter_boundary_facets reject interior-only embedded tags instead of silently ignoring them."""
    mesh = gmsh_rectangle((0.0, 1.0), (0.0, 1.0), mesh_size=0.2, embed_curves={"wall": [(0.5, 0.0), (0.5, 1.0)]})

    # Continuous P1 strong nodal DirichletBC still works on embedded interior curves
    V_p1 = FunctionSpace(mesh, create_element("P1"))
    bc_strong = DirichletBC(V_p1, 0.0, tag="wall")
    assert len(bc_strong.bc_dofs) > 0

    # All exterior-boundary weak BCs and iter_boundary_facets must fail loudly on interior-only tags
    for el_name in ("DG_P0", "DG_P1", "DG_P2"):
        V_dg = FunctionSpace(mesh, create_element(el_name))
        with pytest.raises(ValueError, match="only interior"):
            DirichletBC(V_dg, 0.0, tag="wall")
        with pytest.raises(ValueError, match="only interior"):
            list(iter_boundary_facets(V_dg, tag="wall"))

    with pytest.raises(ValueError, match="only interior"):
        NitscheDirichletBC(V_p1, 0.0, tag="wall")
    with pytest.raises(ValueError, match="only interior"):
        PenaltyDirichletBC(V_p1, 0.0, tag="wall")
    with pytest.raises(ValueError, match="only interior"):
        NeumannBC(V_p1, 0.0, tag="wall")
    with pytest.raises(ValueError, match="only interior"):
        RobinBC(V_p1, alpha=1.0, value=0.0, tag="wall")
    with pytest.raises(ValueError, match="only interior"):
        AbsorbingBC(V_p1, tag="wall")
    with pytest.raises(ValueError, match="only interior"):
        LagrangeMultiplierDirichletBC(V_p1, 0.0, tag="wall")


def test_dg_double_slit_diffraction_blocks_wall_and_forms_young_fringes():
    """DG_P1 and DG_P2 on a physical cut-out double-slit mesh block the barrier and match Young's fringes."""
    x_wall = 0.7
    tw2 = 0.015
    slit_width = 0.05
    slit_sep = 0.36
    y1 = 0.5 - slit_sep / 2.0
    y2 = 0.5 + slit_sep / 2.0
    sw2 = slit_width / 2.0

    mesh = gmsh_rectangle(
        x_bounds=(0.0, 2.0),
        y_bounds=(0.0, 1.0),
        mesh_size=0.055,
        obstacles={
            "wall": (
                [
                    ((x_wall - tw2, x_wall + tw2), (0.0, y1 - sw2)),
                    ((x_wall - tw2, x_wall + tw2), (y1 + sw2, y2 - sw2)),
                    ((x_wall - tw2, x_wall + tw2), (y2 + sw2, 1.0)),
                ],
                0.018,
            )
        },
        recombine=False,
    )

    omega = 35.0
    wavelength = 2.0 * np.pi / omega
    amp = 0.1
    ramp = 12.0

    def wave_drive_dt(x, y, t):
        th = np.tanh(ramp * t)
        sech2 = 1.0 - th * th
        return amp * (2.0 * ramp * th * sech2 * np.sin(omega * t) + (th * th) * omega * np.cos(omega * t))

    x_screen = 1.8
    L = x_screen - x_wall
    ys = np.linspace(0.18, 0.82, 33)
    pts_screen = np.column_stack([np.full_like(ys, x_screen), ys])
    delta_r = np.hypot(L, ys - y1) - np.hypot(L, ys - y2)
    young = np.cos(np.pi * delta_r / wavelength) ** 2
    i_center = int(np.argmin(np.abs(ys - 0.5)))
    i_min = int(np.argmin(np.abs(delta_r - 0.5 * wavelength)))

    for el_name in ("DG_P1", "DG_P2"):
        V = FunctionSpace(mesh, create_element(el_name))
        bcs = [
            AbsorbingBC(V, value=lambda x, y, t: 2.0 * wave_drive_dt(x, y, t), tag="left"),
            DirichletBC(V, 0.0, tag="wall"),
            AbsorbingBC(V, tag="right"),
            AbsorbingBC(V, tag="top"),
            AbsorbingBC(V, tag="bottom"),
        ]
        res = WaveEquation(V, wave_speed=1.0, bc=bcs).solve(
            u0=0.0, v0=0.0, t_span=(0.0, 2.6), n_steps=160, save_every=2, method="newmark", backend="scipy"
        )
        steady = res.times[res.times >= 1.8]

        # 0. Transparent left source keeps cavity amplitude bounded (~2 * amp, no Fabry-Perot blow-up)
        assert float(np.max(np.abs(res.solutions))) < 0.30

        # 1. Verify strong wall blocking: shadow amplitude behind the barrier is << incident amplitude
        inc = res.evaluate_at_points([[0.35, 0.5]], times=steady)["values"]
        shd = res.evaluate_at_points([[x_wall + 0.06, 0.5]], times=steady)["values"]
        assert float(np.sqrt(np.mean(shd**2))) < 0.25 * float(np.sqrt(np.mean(inc**2)))

        # 2. Verify Young's interference fringes on the detector screen
        vals = res.evaluate_at_points(pts_screen, times=steady)["values"]
        intensity = np.mean(vals**2, axis=0)
        intensity_norm = intensity / float(np.max(intensity))
        corr = float(np.corrcoef(intensity_norm, young)[0, 1])
        assert intensity_norm[i_center] > 0.85, f"{el_name}: missing central constructive peak"
        assert intensity_norm[i_min] < 0.15, f"{el_name}: missing first destructive minimum"
        assert corr > 0.90, f"{el_name}: poor Young fringe correlation ({corr:.3f})"
