"""Tests for exact TemporalPointSource impulses in hyperbolic and parabolic PDE solvers."""

from __future__ import annotations

import numpy as np
import pytest

from fem import (
    AbsorbingBC,
    BernadouCurvedMap,
    CircleBoundary,
    CurveSourceLinearForm,
    DirichletBC,
    FunctionSpace,
    HeatEquation,
    PointSourceLinearForm,
    TemporalPointSource,
    WaveEquation,
    create_element,
    gmsh_disk,
    project_l2,
    structured_rectangle_tri,
)

# ---------------------------------------------------------------------------
# 1. API ergonomics & input validation
# ---------------------------------------------------------------------------


def test_temporal_point_source_api_and_validation():
    pt_lf = PointSourceLinearForm(points=[[0.0, 0.0]])
    tps1 = TemporalPointSource([0.5, 1.0], pt_lf)
    assert np.allclose(tps1.times, [0.5, 1.0])
    assert np.allclose(tps1.weights, [1.0, 1.0])
    assert len(tps1.events) == 2

    tps2 = TemporalPointSource([0.5, 1.0], points=[[0.0, 0.0]], weights=[1.0, -0.5])
    assert np.allclose(tps2.times, [0.5, 1.0])
    assert np.allclose(tps2.weights, [1.0, -0.5])
    assert isinstance(tps2.events[0][1], PointSourceLinearForm)

    tps_sum = tps1 + tps2
    assert isinstance(tps_sum, TemporalPointSource)
    assert len(tps_sum.events) == 4
    assert np.allclose(tps_sum.times, [0.5, 1.0, 0.5, 1.0])
    assert np.allclose(tps_sum.weights, [1.0, 1.0, 1.0, -0.5])
    assert "TemporalPointSource" in repr(tps_sum)

    # Scalar time and curve / callable / scalar spatial loads
    tps_curve = TemporalPointSource(0.25, CurveSourceLinearForm.from_segment([0.2, 0.2], [0.8, 0.8]))
    assert np.allclose(tps_curve.times, [0.25])

    # Validation errors
    with pytest.raises(TypeError, match="not bool"):
        TemporalPointSource(True, pt_lf)
    with pytest.raises(TypeError, match="not bool"):
        TemporalPointSource([0.5], pt_lf, weights=False)
    with pytest.raises(ValueError, match="non-empty 1D"):
        TemporalPointSource([], pt_lf)
    with pytest.raises(ValueError, match="finite"):
        TemporalPointSource([0.5, np.nan], pt_lf)
    with pytest.raises(ValueError, match="does not match times count"):
        TemporalPointSource([0.5, 1.0], pt_lf, weights=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        TemporalPointSource([0.5], pt_lf, weights=np.inf)
    with pytest.raises(ValueError, match="Cannot pass both"):
        TemporalPointSource([0.5], pt_lf, points=[[0.0, 0.0]])
    with pytest.raises(ValueError, match="Provide either"):
        TemporalPointSource([0.5])
    with pytest.raises(ValueError, match="require `points`"):
        TemporalPointSource([0.5], pt_lf, multi_index=[1, 0])
    with pytest.raises(TypeError, match="nest"):
        TemporalPointSource([0.5], tps1)
    with pytest.raises(TypeError, match="Unsupported spatial"):
        TemporalPointSource([0.5], {"bad": 1})
    with pytest.raises(TypeError, match="LinearForm"):
        TemporalPointSource([0.5], [pt_lf, "not_a_form"])


# ---------------------------------------------------------------------------
# 2. Exact equivalence to analytical piecewise velocity-jump restarts (Wave)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "kw", "n_steps"),
    [
        ("newmark", {}, 40),
        ("generalized_alpha", {"rho_inf": 0.8}, 40),
        ("hht_alpha", {"alpha_f": 0.05}, 40),
        ("bathe", {}, 40),
        ("leapfrog", {}, 160),
        ("rk4", {}, 120),
    ],
)
def test_wave_temporal_point_source_matches_piecewise_restarts_all_methods(method, kw, n_steps):
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))
    bc = DirichletBC(V, 0.0, tag="boundary")
    pt_lf = PointSourceLinearForm(points=[[0.5, 0.5]])
    w1, w2 = 1.2, -0.7

    tps = TemporalPointSource([0.5, 1.0], pt_lf, weights=[w1, w2])
    wave_imp = WaveEquation(V, wave_speed=1.0, bc=bc, source=tps)
    res_imp = wave_imp.solve(u0=0.0, v0=0.0, t_span=(0.0, 2.0), n_steps=n_steps, method=method, **kw)

    # Strict causality before t = 0.5
    pre_mask = res_imp.times < 0.5 - 1e-12
    assert np.all(pre_mask[:2])
    assert np.max(np.abs(res_imp.solutions[pre_mask])) == 0.0
    assert res_imp.velocities is not None
    assert np.max(np.abs(res_imp.velocities[pre_mask])) == 0.0

    # Piecewise reference: [0, 0.5], [0.5, 1.0], [1.0, 2.0] with exact project_l2 velocity jumps
    wave_free = WaveEquation(V, wave_speed=1.0, bc=bc)
    dv1 = project_l2(V, PointSourceLinearForm(points=[[0.5, 0.5]], weights=w1), bc=bc)
    dv2 = project_l2(V, PointSourceLinearForm(points=[[0.5, 0.5]], weights=w2), bc=bc)

    n1 = n_steps // 4
    n2 = n_steps // 4
    n3 = n_steps - n1 - n2
    r1 = wave_free.solve(u0=0.0, v0=0.0, t_span=(0.0, 0.5), n_steps=n1, method=method, **kw)
    r2 = wave_free.solve(u0=r1.final, v0=r1.final_velocity + dv1, t_span=(0.5, 1.0), n_steps=n2, method=method, **kw)
    r3 = wave_free.solve(u0=r2.final, v0=r2.final_velocity + dv2, t_span=(1.0, 2.0), n_steps=n3, method=method, **kw)

    assert np.linalg.norm(res_imp.final - r3.final) < 1e-12 * max(1.0, np.linalg.norm(r3.final))
    assert res_imp.final_velocity is not None and r3.final_velocity is not None
    assert np.linalg.norm(res_imp.final_velocity - r3.final_velocity) < 1e-12 * max(
        1.0, np.linalg.norm(r3.final_velocity)
    )


def test_wave_temporal_point_source_causality_with_interpolated_save_times():
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P1"))
    bc = DirichletBC(V, 0.0, tag="boundary")
    tps = TemporalPointSource([0.5], points=[[0.5, 0.5]], weights=2.0)

    res = WaveEquation(V, wave_speed=1.0, bc=bc, source=tps).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.0), n_steps=20, save_times=[0.0, 0.475, 0.499, 0.5, 0.525, 1.0], method="newmark"
    )
    assert np.allclose(res.times, [0.0, 0.475, 0.499, 0.5, 0.525, 1.0])
    assert res.velocities is not None
    # Interpolated times strictly before t=0.5 must remain identically zero (no acausal pre-jump leak)
    assert np.max(np.abs(res.solutions[:3])) == 0.0
    assert np.max(np.abs(res.velocities[:3])) == 0.0
    # At t=0.5+, u is still 0 (continuous displacement) while v jumped strictly nonzero
    assert np.max(np.abs(res.solutions[3])) == 0.0
    assert np.linalg.norm(res.velocities[3]) > 0.1
    assert np.linalg.norm(res.solutions[4]) > 0.0


def test_wave_damping_absorbing_and_inhomogeneous_dirichlet_impulse():
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))

    # Time-dependent inhomogeneous Dirichlet on left + AbsorbingBC on right/top/bottom + viscous damping
    g_left = lambda x, y, t: 0.25 * np.sin(2.0 * t)
    bcs = [
        DirichletBC(V, g_left, tag="left"),
        AbsorbingBC(V, tag="right"),
        AbsorbingBC(V, tag="top"),
        AbsorbingBC(V, tag="bottom"),
    ]
    pt_lf = PointSourceLinearForm(points=[[0.5, 0.5]])
    tps = TemporalPointSource([0.4, 0.8], pt_lf, weights=[1.5, -0.5])

    prob_imp = WaveEquation(V, wave_speed=1.2, damping=0.3, bc=bcs, source=tps)
    res_imp = prob_imp.solve(u0=0.0, v0=0.0, t_span=(0.0, 1.2), n_steps=30, method="newmark")

    # Verify exact boundary velocity & displacement on left Dirichlet DOFs after impulses
    left_dofs = DirichletBC(V, 0.0, tag="left").bc_dofs
    assert res_imp.velocities is not None
    for idx in (10, 20, 30):
        t_val = float(res_imp.times[idx])
        assert np.allclose(res_imp.solutions[idx, left_dofs], 0.25 * np.sin(2.0 * t_val), atol=1e-12)
        assert np.allclose(res_imp.velocities[idx, left_dofs], 0.5 * np.cos(2.0 * t_val), atol=1e-6)

    # Compare against piecewise restarts with homogeneous essential jump
    prob_free = WaveEquation(V, wave_speed=1.2, damping=0.3, bc=bcs)
    bc_homog = DirichletBC(V, 0.0, tag="left")
    dv1 = project_l2(V, PointSourceLinearForm(points=[[0.5, 0.5]], weights=1.5), bc=bc_homog)
    dv2 = project_l2(V, PointSourceLinearForm(points=[[0.5, 0.5]], weights=-0.5), bc=bc_homog)

    r1 = prob_free.solve(u0=0.0, v0=0.0, t_span=(0.0, 0.4), n_steps=10, method="newmark")
    r2 = prob_free.solve(u0=r1.final, v0=r1.final_velocity + dv1, t_span=(0.4, 0.8), n_steps=10, method="newmark")
    r3 = prob_free.solve(u0=r2.final, v0=r2.final_velocity + dv2, t_span=(0.8, 1.2), n_steps=10, method="newmark")

    assert np.linalg.norm(res_imp.final - r3.final) < 1e-11 * max(1.0, np.linalg.norm(r3.final))
    assert np.linalg.norm(res_imp.final_velocity - r3.final_velocity) < 1e-11 * max(
        1.0, np.linalg.norm(r3.final_velocity)
    )


def test_wave_combined_smooth_and_temporal_point_source():
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))
    bc = DirichletBC(V, 0.0, tag="boundary")
    f_smooth = lambda x, y, t: np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(3.0 * t)
    tps = TemporalPointSource([0.5, 1.0], PointSourceLinearForm(points=[[0.5, 0.5]]), weights=[0.8, 0.4])

    # Superposition linearity: smooth + impulse == solve(smooth) + solve(impulse)
    res_both = WaveEquation(V, wave_speed=1.0, bc=bc, source=[f_smooth, tps]).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.5), n_steps=30, method="newmark"
    )
    res_smooth = WaveEquation(V, wave_speed=1.0, bc=bc, source=f_smooth).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.5), n_steps=30, method="newmark"
    )
    res_imp = WaveEquation(V, wave_speed=1.0, bc=bc, source=tps).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.5), n_steps=30, method="newmark"
    )

    assert np.linalg.norm(res_both.final - (res_smooth.final + res_imp.final)) < 1e-12 * np.linalg.norm(res_both.final)


def test_wave_offgrid_t0_and_out_of_range_impulses():
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P1"))
    bc = DirichletBC(V, 0.0, tag="boundary")
    pt_lf = PointSourceLinearForm(points=[[0.5, 0.5]], weights=1.3)

    # 1. Impulse at t = t0 matches v0 = PointSourceLinearForm to machine precision
    res_t0 = WaveEquation(V, wave_speed=1.0, bc=bc, source=TemporalPointSource(0.0, pt_lf)).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 0.5), n_steps=20, method="newmark"
    )
    res_v0 = WaveEquation(V, wave_speed=1.0, bc=bc).solve(
        u0=0.0, v0=pt_lf, t_span=(0.0, 0.5), n_steps=20, method="newmark"
    )
    assert np.linalg.norm(res_t0.final - res_v0.final) < 1e-13 * np.linalg.norm(res_v0.final)

    # 2. Out-of-range impulses (t < t0 or t > T) have zero effect
    res_oob = WaveEquation(V, wave_speed=1.0, bc=bc, source=TemporalPointSource([-0.2, 2.5], pt_lf)).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.0), n_steps=10, method="newmark"
    )
    assert np.max(np.abs(res_oob.solutions)) == 0.0

    # 3. Off-grid impulse time t=0.37 splits only the containing interval [0.36, 0.38]
    res_off = WaveEquation(V, wave_speed=1.0, bc=bc, source=TemporalPointSource(0.37, pt_lf)).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.0), n_steps=50, method="newmark"
    )
    assert len(res_off.times) == 52  # 51 original nodes + 1 inserted node at 0.37
    assert np.any(np.isclose(res_off.times, 0.37, atol=1e-13))
    assert np.max(np.abs(res_off.solutions[res_off.times < 0.37 - 1e-12])) == 0.0

    # Exact piecewise reference with matching split sub-steps:
    # 18 steps to 0.36 + 1 step to 0.37 + 1 step to 0.38 + 31 steps to 1.0
    dv = project_l2(V, pt_lf, bc=bc)
    wave_free = WaveEquation(V, wave_speed=1.0, bc=bc)
    r_a = wave_free.solve(u0=0.0, v0=dv, t_span=(0.37, 0.38), n_steps=1, method="newmark")
    r_b = wave_free.solve(u0=r_a.final, v0=r_a.final_velocity, t_span=(0.38, 1.0), n_steps=31, method="newmark")
    assert np.linalg.norm(res_off.final - r_b.final) < 1e-12 * np.linalg.norm(r_b.final)

    # save_every > 1 stays aligned to original uniform stride even with off-grid split
    res_stride = WaveEquation(V, wave_speed=1.0, bc=bc, source=TemporalPointSource(0.37, pt_lf)).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 1.0), n_steps=50, save_every=10, method="newmark"
    )
    assert np.allclose(res_stride.times, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def test_wave_analytical_green_eigenmode_impulse():
    """Exact closed-form Green's response: u_tt - Delta u = sin(pi x) sin(pi y) delta(t - t*)."""
    t_star = 0.25
    omega = float(np.sqrt(2.0) * np.pi)
    mode = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    def u_exact(x, y, t):
        if t < t_star:
            return np.zeros_like(x, dtype=np.float64)
        return (np.sin(omega * (t - t_star)) / omega) * mode(x, y)

    mesh = structured_rectangle_tri(8, 8)
    V = FunctionSpace(mesh, create_element("P2"))
    bc = DirichletBC(V, 0.0, tag="boundary")

    res = WaveEquation(V, wave_speed=1.0, bc=bc, source=TemporalPointSource(t_star, mode)).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 0.75), n_steps=150, method="newmark"
    )
    errs = res.compute_errors(u_exact)
    assert errs["L2_final"] < 1e-3
    assert errs["Linf_L2"] < 1e-3


def test_wave_curved_bsq4_disk_user_workflow():
    """Verify user's CurvedBSQ4 + BernadouCurvedMap disk setup with impulses at t=0.5 and t=1.0 on (0, 0)."""
    mesh = gmsh_disk(transfinite_n=4, transfinite_radial_n=4, order=1, to_quads=True)
    gmap = BernadouCurvedMap(mesh, CircleBoundary(1.0), degree=3, tag="boundary")
    V = FunctionSpace(mesh, create_element("CurvedBSQ4"), geometry_map=gmap)
    bc = DirichletBC(V, tag="boundary")

    tps = TemporalPointSource([0.5, 1.0], PointSourceLinearForm(points=[[0.0, 0.0]]))
    wave = WaveEquation(V, wave_speed=1.0, bc=bc, source=tps)
    res = wave.solve(u0=0, v0=0, t_span=(0.0, 1.5), n_steps=30, method="newmark")

    assert res.solutions.shape == (31, V.n_dofs)
    assert np.max(np.abs(res.solutions[res.times <= 0.5 + 1e-12])) == 0.0
    assert res.velocities is not None
    assert np.max(np.abs(res.velocities[res.times < 0.5 - 1e-12])) == 0.0
    assert np.linalg.norm(res.velocities[10]) > 0.0  # t = 0.5+
    assert np.linalg.norm(res.final) > 0.0

    # Combined with smooth sin(...) forcing
    wave_comb = WaveEquation(
        V,
        wave_speed=1.0,
        bc=bc,
        source=[lambda x, y, t: np.sin(4 * 2 * np.pi * (x**2 + y**2) + 3 * 2 * np.pi * t), tps],
    )
    res_comb = wave_comb.solve(u0=0, v0=0, t_span=(0.0, 1.5), n_steps=30, method="newmark")
    assert np.all(np.isfinite(res_comb.solutions))
    assert np.linalg.norm(res_comb.final - res.final) > 1e-3


def test_wave_ultra_weak_temporal_point_source():
    mesh = structured_rectangle_tri(3, 3)
    U = FunctionSpace(mesh, create_element("DG_P0"))
    V = FunctionSpace(mesh, create_element("Argyris"))
    bc = DirichletBC(U, 0.0, tag="boundary")

    tps = TemporalPointSource([0.25, 0.5], PointSourceLinearForm(points=[[0.5, 0.5]]), weights=[1.0, 0.5])
    res = WaveEquation((U, V), wave_speed=1.0, bc=bc, source=tps).solve(
        u0=0.0, v0=0.0, t_span=(0.0, 0.75), n_steps=15, method="newmark"
    )
    assert np.all(np.isfinite(res.solutions))
    assert np.max(np.abs(res.solutions[res.times <= 0.25 + 1e-12])) == 0.0
    assert res.velocities is not None
    assert np.max(np.abs(res.velocities[res.times < 0.25 - 1e-12])) == 0.0
    assert np.linalg.norm(res.velocities[5]) > 0.0
    assert np.linalg.norm(res.final) > 0.0


# ---------------------------------------------------------------------------
# 3. Exact equivalence in HeatEquation / ParabolicProblem
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["backward_euler", "crank_nicolson", "rannacher", "tr_bdf2", "bdf2", "bdf3"])
def test_heat_temporal_point_source_matches_piecewise_restarts(method):
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P2"))
    # Include non-zero Dirichlet BC to verify homogeneous jump preserves boundary values (no double counting)
    bc = DirichletBC(V, 1.0, tag="boundary")
    bc_homog = DirichletBC(V, 0.0, tag="boundary")
    pt_lf = PointSourceLinearForm(points=[[0.5, 0.5]])
    w1, w2 = 0.8, 0.4

    tps = TemporalPointSource([0.3, 0.7], pt_lf, weights=[w1, w2])
    heat_imp = HeatEquation(V, diffusivity=0.2, bc=bc, source=tps)
    res_imp = heat_imp.solve(u0=1.0, t_span=(0.0, 1.0), n_steps=20, method=method)

    # Boundary values stay exactly 1.0 throughout
    bdofs = bc_homog.bc_dofs
    assert np.allclose(res_imp.solutions[:, bdofs], 1.0, atol=1e-12)

    # Piecewise restarts on [0, 0.3], [0.3, 0.7], [0.7, 1.0] with exact homogeneous state jumps
    heat_free = HeatEquation(V, diffusivity=0.2, bc=bc)
    du1 = project_l2(V, PointSourceLinearForm(points=[[0.5, 0.5]], weights=w1), bc=bc_homog)
    du2 = project_l2(V, PointSourceLinearForm(points=[[0.5, 0.5]], weights=w2), bc=bc_homog)

    r1 = heat_free.solve(u0=1.0, t_span=(0.0, 0.3), n_steps=6, method=method)
    r2 = heat_free.solve(u0=r1.final + du1, t_span=(0.3, 0.7), n_steps=8, method=method)
    r3 = heat_free.solve(u0=r2.final + du2, t_span=(0.7, 1.0), n_steps=6, method=method)

    assert np.linalg.norm(res_imp.final - r3.final) < 1e-12 * max(1.0, np.linalg.norm(r3.final))


def test_heat_temporal_point_source_causality_and_t0():
    mesh = structured_rectangle_tri(4, 4)
    V = FunctionSpace(mesh, create_element("P1"))
    bc = DirichletBC(V, 0.0, tag="boundary")
    pt_lf = PointSourceLinearForm(points=[[0.5, 0.5]], weights=1.0)

    # Impulse at t=0 matches u0=PointSourceLinearForm
    res_t0 = HeatEquation(V, diffusivity=0.1, bc=bc, source=TemporalPointSource(0.0, pt_lf)).solve(
        u0=0.0, t_span=(0.0, 0.2), n_steps=10, method="bdf2"
    )
    res_u0 = HeatEquation(V, diffusivity=0.1, bc=bc).solve(u0=pt_lf, t_span=(0.0, 0.2), n_steps=10, method="bdf2")
    assert np.linalg.norm(res_t0.final - res_u0.final) < 1e-13 * np.linalg.norm(res_u0.final)

    # Causality with interpolated save_times before an impulse at t=0.5
    res_st = HeatEquation(V, diffusivity=0.1, bc=bc, source=TemporalPointSource(0.5, pt_lf)).solve(
        u0=0.0, t_span=(0.0, 1.0), n_steps=20, save_times=[0.0, 0.48, 0.5, 0.6], method="tr_bdf2"
    )
    assert np.max(np.abs(res_st.solutions[:2])) == 0.0
    assert np.linalg.norm(res_st.solutions[2]) > 0.1
    assert np.linalg.norm(res_st.solutions[3]) > 0.0
