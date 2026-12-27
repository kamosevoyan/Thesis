"""Analytical, parametric, and implicit C2 boundary curve descriptors for curved C1 elements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from fem.typing import ArrayLike, FloatArray, Point2DLike


class BoundaryCurve(ABC):
    """Smooth C2 boundary curve descriptor providing exact Hermite arc and curvature data."""

    @abstractmethod
    def edge_hermite_data(self, p1: ArrayLike, p2: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return `(psi'(0), psi'(1), psi''(0), psi''(1))` for arc psi: [0, 1] -> R^2 from p1 to p2."""

    @abstractmethod
    def vertex_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float]:
        """Return `(unit_tangent, unit_outward_normal, signed_curvature)` at boundary point `pt`.

        Uses the sign convention `d(tau)/ds = -kappa * n`, so `kappa > 0` for a convex
        outward boundary such as the outer boundary of a disk (`kappa = +1/R`).
        """

    def edge_hermite_c2_data(
        self, p1: ArrayLike, p2: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return `(psi'(0), psi'(1), psi''(0), psi''(1), psi'''(0), psi'''(1))` for arc psi: [0, 1] -> R^2."""
        dp1, dp2, ddp1, ddp2 = self.edge_hermite_data(p1, p2)
        _, n1, k1 = self.vertex_geometry(p1)
        _, n2, k2 = self.vertex_geometry(p2)
        s1 = float(np.linalg.norm(dp1))
        s2 = float(np.linalg.norm(dp2))
        s_avg = 0.5 * (s1 + s2)
        kp_avg = (k2 - k1) / s_avg if s_avg > 0.0 else 0.0
        t1 = dp1 / s1 if s1 > 0.0 else np.zeros(2, dtype=np.float64)
        t2 = dp2 / s2 if s2 > 0.0 else np.zeros(2, dtype=np.float64)
        dddp1 = (s1**3) * (-kp_avg * n1 - (k1 * k1) * t1)
        dddp2 = (s2**3) * (-kp_avg * n2 - (k2 * k2) * t2)
        return dp1, dp2, ddp1, ddp2, dddp1, dddp2

    def vertex_c2_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float, float, float]:
        """Return `(tau, n, kappa, dkappa_ds, d2kappa_ds2)` wrt arc length at boundary point `pt`."""
        tau, n, kappa = self.vertex_geometry(pt)
        return tau, n, kappa, 0.0, 0.0


class CircleBoundary(BoundaryCurve):
    """Exact circular boundary arc of given radius and center."""

    def __init__(self, radius: float = 1.0, center: Point2DLike = (0.0, 0.0), inward: bool = False) -> None:
        if radius <= 0.0:
            raise ValueError(f"Circle radius must be positive, got {radius}.")
        self.radius = float(radius)
        self.center: FloatArray = np.asarray(center, dtype=np.float64)
        self.inward = bool(inward)

    def _angles(self, p: ArrayLike) -> float:
        d = np.asarray(p, dtype=np.float64) - self.center
        return float(np.arctan2(d[1], d[0]))

    def edge_hermite_data(self, p1: ArrayLike, p2: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        t1 = self._angles(p1)
        t2 = self._angles(p2)
        dt = float((t2 - t1 + np.pi) % (2.0 * np.pi) - np.pi)
        r = self.radius
        dp1 = dt * r * np.array([-np.sin(t1), np.cos(t1)], dtype=np.float64)
        dp2 = dt * r * np.array([-np.sin(t2), np.cos(t2)], dtype=np.float64)
        ddp1 = (dt * dt) * r * np.array([-np.cos(t1), -np.sin(t1)], dtype=np.float64)
        ddp2 = (dt * dt) * r * np.array([-np.cos(t2), -np.sin(t2)], dtype=np.float64)
        return dp1, dp2, ddp1, ddp2

    def edge_hermite_c2_data(
        self, p1: ArrayLike, p2: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        t1 = self._angles(p1)
        t2 = self._angles(p2)
        dt = float((t2 - t1 + np.pi) % (2.0 * np.pi) - np.pi)
        r = self.radius
        dp1 = dt * r * np.array([-np.sin(t1), np.cos(t1)], dtype=np.float64)
        dp2 = dt * r * np.array([-np.sin(t2), np.cos(t2)], dtype=np.float64)
        ddp1 = (dt * dt) * r * np.array([-np.cos(t1), -np.sin(t1)], dtype=np.float64)
        ddp2 = (dt * dt) * r * np.array([-np.cos(t2), -np.sin(t2)], dtype=np.float64)
        dt3 = dt * dt * dt
        dddp1 = dt3 * r * np.array([np.sin(t1), -np.cos(t1)], dtype=np.float64)
        dddp2 = dt3 * r * np.array([np.sin(t2), -np.cos(t2)], dtype=np.float64)
        return dp1, dp2, ddp1, ddp2, dddp1, dddp2

    def vertex_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float]:
        d = np.asarray(pt, dtype=np.float64) - self.center
        r_hat = d / float(np.linalg.norm(d))
        if self.inward:
            n = -r_hat
            tau = np.array([r_hat[1], -r_hat[0]], dtype=np.float64)
            kappa = -1.0 / self.radius
        else:
            n = r_hat
            tau = np.array([-r_hat[1], r_hat[0]], dtype=np.float64)
            kappa = 1.0 / self.radius
        return tau, n, kappa


class EllipseBoundary(BoundaryCurve):
    """Exact elliptical boundary `(x - cx)^2 / rx^2 + (y - cy)^2 / ry^2 = 1`."""

    def __init__(self, rx: float, ry: float, center: Point2DLike = (0.0, 0.0), inward: bool = False) -> None:
        if rx <= 0.0 or ry <= 0.0:
            raise ValueError(f"Ellipse semi-axes must be positive, got ({rx}, {ry}).")
        self.rx = float(rx)
        self.ry = float(ry)
        self.center: FloatArray = np.asarray(center, dtype=np.float64)
        self.inward = bool(inward)

    def _angle(self, p: ArrayLike) -> float:
        d = np.asarray(p, dtype=np.float64) - self.center
        return float(np.arctan2(d[1] / self.ry, d[0] / self.rx))

    def edge_hermite_data(self, p1: ArrayLike, p2: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        t1 = self._angle(p1)
        t2 = self._angle(p2)
        dt = float((t2 - t1 + np.pi) % (2.0 * np.pi) - np.pi)
        dp1 = dt * np.array([-self.rx * np.sin(t1), self.ry * np.cos(t1)], dtype=np.float64)
        dp2 = dt * np.array([-self.rx * np.sin(t2), self.ry * np.cos(t2)], dtype=np.float64)
        ddp1 = (dt * dt) * np.array([-self.rx * np.cos(t1), -self.ry * np.sin(t1)], dtype=np.float64)
        ddp2 = (dt * dt) * np.array([-self.rx * np.cos(t2), -self.ry * np.sin(t2)], dtype=np.float64)
        return dp1, dp2, ddp1, ddp2

    def edge_hermite_c2_data(
        self, p1: ArrayLike, p2: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        t1 = self._angle(p1)
        t2 = self._angle(p2)
        dt = float((t2 - t1 + np.pi) % (2.0 * np.pi) - np.pi)
        dp1 = dt * np.array([-self.rx * np.sin(t1), self.ry * np.cos(t1)], dtype=np.float64)
        dp2 = dt * np.array([-self.rx * np.sin(t2), self.ry * np.cos(t2)], dtype=np.float64)
        ddp1 = (dt * dt) * np.array([-self.rx * np.cos(t1), -self.ry * np.sin(t1)], dtype=np.float64)
        ddp2 = (dt * dt) * np.array([-self.rx * np.cos(t2), -self.ry * np.sin(t2)], dtype=np.float64)
        dt3 = dt * dt * dt
        dddp1 = dt3 * np.array([self.rx * np.sin(t1), -self.ry * np.cos(t1)], dtype=np.float64)
        dddp2 = dt3 * np.array([self.rx * np.sin(t2), -self.ry * np.cos(t2)], dtype=np.float64)
        return dp1, dp2, ddp1, ddp2, dddp1, dddp2

    def vertex_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float]:
        t = self._angle(pt)
        d = np.asarray(pt, dtype=np.float64) - self.center
        tangent_raw = np.array([-self.rx * np.sin(t), self.ry * np.cos(t)], dtype=np.float64)
        speed = float(np.linalg.norm(tangent_raw))
        tau = tangent_raw / speed
        n = np.array([tau[1], -tau[0]], dtype=np.float64)  # points outward for CCW outer ellipse
        if float(np.dot(n, d)) < 0.0:
            n = -n
        if self.inward:
            n = -n
            tau = -tau
        kappa_mag = (self.rx * self.ry) / (speed**3)
        kappa = -kappa_mag if self.inward else kappa_mag
        return tau, n, kappa

    def vertex_c2_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float, float, float]:
        tau, n, kappa = self.vertex_geometry(pt)
        t = self._angle(pt)
        w = (self.rx * np.sin(t)) ** 2 + (self.ry * np.cos(t)) ** 2
        wp = (self.rx**2 - self.ry**2) * np.sin(2.0 * t)
        wpp = 2.0 * (self.rx**2 - self.ry**2) * np.cos(2.0 * t)
        s_tau = -1.0 if self.inward else 1.0
        dkappa_ds = -1.5 * self.rx * self.ry * wp / (w**3)
        d2kappa_ds2 = -1.5 * s_tau * self.rx * self.ry * (wpp / (w**3.5) - 3.0 * (wp**2) / (w**4.5))
        return tau, n, kappa, float(dkappa_ds), float(d2kappa_ds2)


class ParametricBoundary(BoundaryCurve):
    """General parametric C2 boundary curve `chi(s) -> (2,)` with parameter inversion."""

    def __init__(
        self,
        chi: Callable[[float], ArrayLike],
        dchi: Callable[[float], ArrayLike],
        ddchi: Callable[[float], ArrayLike],
        invert: Callable[[FloatArray], float],
        period: float | None = None,
        outward_sign: float = 1.0,
        dddchi: Callable[[float], ArrayLike] | None = None,
    ) -> None:
        self.chi = chi
        self.dchi = dchi
        self.ddchi = ddchi
        self.invert = invert
        self.period = period
        self.outward_sign = float(outward_sign)
        self.dddchi = dddchi

    def _param_diff(self, s1: float, s2: float) -> float:
        ds = float(s2 - s1)
        if self.period is not None:
            half = 0.5 * self.period
            ds = float((ds + half) % self.period - half)
        return ds

    def edge_hermite_data(self, p1: ArrayLike, p2: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        s1 = float(self.invert(np.asarray(p1, dtype=np.float64)))
        s2 = float(self.invert(np.asarray(p2, dtype=np.float64)))
        ds = self._param_diff(s1, s2)
        c1p = np.asarray(self.dchi(s1), dtype=np.float64)
        c2p = np.asarray(self.dchi(s2), dtype=np.float64)
        c1pp = np.asarray(self.ddchi(s1), dtype=np.float64)
        c2pp = np.asarray(self.ddchi(s2), dtype=np.float64)
        return ds * c1p, ds * c2p, (ds * ds) * c1pp, (ds * ds) * c2pp

    def _eval_dddchi(self, s: float) -> FloatArray:
        if self.dddchi is not None:
            return np.asarray(self.dddchi(s), dtype=np.float64)
        h = 1e-4
        f_m2 = np.asarray(self.ddchi(s - 2.0 * h), dtype=np.float64)
        f_m1 = np.asarray(self.ddchi(s - h), dtype=np.float64)
        f_p1 = np.asarray(self.ddchi(s + h), dtype=np.float64)
        f_p2 = np.asarray(self.ddchi(s + 2.0 * h), dtype=np.float64)
        return (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)

    def edge_hermite_c2_data(
        self, p1: ArrayLike, p2: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        s1 = float(self.invert(np.asarray(p1, dtype=np.float64)))
        s2 = float(self.invert(np.asarray(p2, dtype=np.float64)))
        ds = self._param_diff(s1, s2)
        c1p = np.asarray(self.dchi(s1), dtype=np.float64)
        c2p = np.asarray(self.dchi(s2), dtype=np.float64)
        c1pp = np.asarray(self.ddchi(s1), dtype=np.float64)
        c2pp = np.asarray(self.ddchi(s2), dtype=np.float64)
        c1ppp = self._eval_dddchi(s1)
        c2ppp = self._eval_dddchi(s2)
        ds2 = ds * ds
        ds3 = ds2 * ds
        return ds * c1p, ds * c2p, ds2 * c1pp, ds2 * c2pp, ds3 * c1ppp, ds3 * c2ppp

    def vertex_c2_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float, float, float]:
        s0 = float(self.invert(np.asarray(pt, dtype=np.float64)))
        tau, n, kappa = self.vertex_geometry(pt)

        def _kappa_and_speed(sv: float) -> tuple[float, float]:
            cp = np.asarray(self.dchi(sv), dtype=np.float64)
            cpp = np.asarray(self.ddchi(sv), dtype=np.float64)
            spd = float(np.linalg.norm(cp))
            t_vec = cp / spd
            n_vec = self.outward_sign * np.array([t_vec[1], -t_vec[0]], dtype=np.float64)
            return -float(np.dot(cpp, n_vec)) / (spd * spd), spd

        h = 1e-3
        ks, vs = [], []
        for off in (-2, -1, 0, 1, 2):
            ki, vi = _kappa_and_speed(s0 + off * h)
            ks.append(ki)
            vs.append(vi)
        v0 = vs[2]
        dk_ds_param = (ks[0] - 8.0 * ks[1] + 8.0 * ks[3] - ks[4]) / (12.0 * h)
        d2k_ds_param = (-ks[0] + 16.0 * ks[1] - 30.0 * ks[2] + 16.0 * ks[3] - ks[4]) / (12.0 * h * h)
        dv_ds_param = (vs[0] - 8.0 * vs[1] + 8.0 * vs[3] - vs[4]) / (12.0 * h)
        dk_arc = dk_ds_param / v0
        d2k_arc = (d2k_ds_param - dv_ds_param * dk_arc) / (v0 * v0)
        return tau, n, kappa, float(dk_arc), float(d2k_arc)

    def vertex_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float]:
        s = float(self.invert(np.asarray(pt, dtype=np.float64)))
        cp = np.asarray(self.dchi(s), dtype=np.float64)
        cpp = np.asarray(self.ddchi(s), dtype=np.float64)
        speed = float(np.linalg.norm(cp))
        tau = cp / speed
        # Default outward normal to the right of CCW curve (or flipped by outward_sign)
        n = self.outward_sign * np.array([tau[1], -tau[0]], dtype=np.float64)
        # d(tau)/ds_arc = (cpp - <cpp, tau> tau) / speed^2 = -kappa * n
        kappa = -float(np.dot(cpp, n)) / (speed * speed)
        return tau, n, kappa


class ImplicitBoundary(BoundaryCurve):
    """Implicit C2 zero-level-set boundary `outward_sign * phi(x, y) < 0` inside domain."""

    def __init__(
        self,
        phi: Callable[[float, float], float],
        grad_phi: Callable[[float, float], ArrayLike],
        hess_phi: Callable[[float, float], ArrayLike],
        outward_sign: float = 1.0,
    ) -> None:
        self.phi = phi
        self.grad_phi = grad_phi
        self.hess_phi = hess_phi
        self.outward_sign = float(outward_sign)

    def vertex_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float]:
        p = np.asarray(pt, dtype=np.float64)
        x, y = float(p[0]), float(p[1])
        g = self.outward_sign * np.asarray(self.grad_phi(x, y), dtype=np.float64).ravel()
        h_raw = self.hess_phi(x, y)
        if isinstance(h_raw, tuple) and len(h_raw) == 3:
            hxx, hxy, hyy = h_raw
            H = np.array([[hxx, hxy], [hxy, hyy]], dtype=np.float64) * self.outward_sign
        else:
            H = np.asarray(h_raw, dtype=np.float64).reshape(2, 2) * self.outward_sign
        gnorm = float(np.linalg.norm(g))
        n = g / gnorm
        tau = np.array([-n[1], n[0]], dtype=np.float64)
        kappa = float(tau @ H @ tau) / gnorm
        return tau, n, kappa

    def edge_hermite_data(self, p1: ArrayLike, p2: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        p1_arr = np.asarray(p1, dtype=np.float64)
        p2_arr = np.asarray(p2, dtype=np.float64)
        chord = p2_arr - p1_arr
        L = float(np.linalg.norm(chord))
        tau1, n1, k1 = self.vertex_geometry(p1_arr)
        tau2, n2, k2 = self.vertex_geometry(p2_arr)
        if float(np.dot(tau1, chord)) < 0.0:
            tau1 = -tau1
        if float(np.dot(tau2, chord)) < 0.0:
            tau2 = -tau2
        # Arc-length estimate matching chord length to O(h^5): L_arc = L * theta / (2 sin(theta))
        cos_a = float(np.clip(np.dot(tau1, tau2), -1.0, 1.0))
        half_theta = 0.5 * float(np.arccos(cos_a))
        arc_factor = (half_theta / np.sin(half_theta)) if half_theta > 1e-6 else 1.0
        L_arc = L * arc_factor
        # Constant-speed arc parametrization wrt t in [0, 1]: d/ds_arc = (1/L_arc) d/dt
        # Vector curvature k = d(tau)/ds_arc = -kappa * n
        dp1 = L_arc * tau1
        dp2 = L_arc * tau2
        ddp1 = (L_arc * L_arc) * (-k1 * n1)
        ddp2 = (L_arc * L_arc) * (-k2 * n2)
        return dp1, dp2, ddp1, ddp2

    def _project_to_level_set(self, p_init: ArrayLike) -> FloatArray:
        p = np.asarray(p_init, dtype=np.float64).copy()
        for _ in range(5):
            val = float(self.phi(float(p[0]), float(p[1])))
            g = np.asarray(self.grad_phi(float(p[0]), float(p[1])), dtype=np.float64).ravel()
            gn2 = float(np.dot(g, g))
            if gn2 <= 0.0 or abs(val) < 1e-14:
                break
            p -= (val / gn2) * g
        return p

    def vertex_c2_geometry(self, pt: ArrayLike) -> tuple[FloatArray, FloatArray, float, float, float]:
        tau0, n0, k0 = self.vertex_geometry(pt)
        p0 = np.asarray(pt, dtype=np.float64)
        step = 2e-3
        pts_arc = [p0]
        p_cur, t_cur = p0, tau0
        for _ in range(2):
            p_cur = self._project_to_level_set(p_cur + step * t_cur)
            t_cur, _, _ = self.vertex_geometry(p_cur)
            if float(np.dot(t_cur, tau0)) < 0.0:
                t_cur = -t_cur
            pts_arc.append(p_cur)
        pts_neg = []
        p_cur, t_cur = p0, tau0
        for _ in range(2):
            p_cur = self._project_to_level_set(p_cur - step * t_cur)
            t_cur, _, _ = self.vertex_geometry(p_cur)
            if float(np.dot(t_cur, tau0)) < 0.0:
                t_cur = -t_cur
            pts_neg.append(p_cur)
        pts_5 = [pts_neg[1], pts_neg[0], p0, pts_arc[1], pts_arc[2]]
        ks = [self.vertex_geometry(q)[2] for q in pts_5]
        s_coords = np.zeros(5, dtype=np.float64)
        for i in range(1, 5):
            s_coords[i] = s_coords[i - 1] + float(np.linalg.norm(pts_5[i] - pts_5[i - 1]))
        s_coords -= s_coords[2]
        c_poly = np.linalg.solve(np.vander(s_coords, 5, increasing=True), np.asarray(ks, dtype=np.float64))
        return tau0, n0, k0, float(c_poly[1]), float(2.0 * c_poly[2])

    def edge_hermite_c2_data(
        self, p1: ArrayLike, p2: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        p1_arr = np.asarray(p1, dtype=np.float64)
        p2_arr = np.asarray(p2, dtype=np.float64)
        chord = p2_arr - p1_arr
        L = float(np.linalg.norm(chord))
        tau1, n1, k1, kp1, _ = self.vertex_c2_geometry(p1_arr)
        tau2, n2, k2, kp2, _ = self.vertex_c2_geometry(p2_arr)
        if float(np.dot(tau1, chord)) < 0.0:
            tau1 = -tau1
            kp1 = -kp1
        if float(np.dot(tau2, chord)) < 0.0:
            tau2 = -tau2
            kp2 = -kp2
        cos_a = float(np.clip(np.dot(tau1, tau2), -1.0, 1.0))
        half_theta = 0.5 * float(np.arccos(cos_a))
        arc_factor = (half_theta / np.sin(half_theta)) if half_theta > 1e-6 else 1.0
        L_arc = L * arc_factor
        dp1 = L_arc * tau1
        dp2 = L_arc * tau2
        ddp1 = (L_arc * L_arc) * (-k1 * n1)
        ddp2 = (L_arc * L_arc) * (-k2 * n2)
        L3 = L_arc**3
        dddp1 = L3 * (-kp1 * n1 - (k1 * k1) * tau1)
        dddp2 = L3 * (-kp2 * n2 - (k2 * k2) * tau2)
        return dp1, dp2, ddp1, ddp2, dddp1, dddp2
