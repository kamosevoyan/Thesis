"""Analytical, parametric, and implicit C2 boundary curve descriptors for curved C1 elements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class BoundaryCurve(ABC):
    """Smooth C2 boundary curve descriptor providing exact Hermite arc and curvature data."""

    @abstractmethod
    def edge_hermite_data(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(psi'(0), psi'(1), psi''(0), psi''(1))` for arc psi: [0, 1] -> R^2 from p1 to p2."""

    @abstractmethod
    def vertex_geometry(self, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Return `(unit_tangent, unit_outward_normal, signed_curvature)` at boundary point `pt`.

        Uses the sign convention `d(tau)/ds = -kappa * n`, so `kappa > 0` for a convex
        outward boundary such as the outer boundary of a disk (`kappa = +1/R`).
        """


class CircleBoundary(BoundaryCurve):
    """Exact circular boundary arc of given radius and center."""

    def __init__(self, radius: float = 1.0, center: tuple[float, float] = (0.0, 0.0), inward: bool = False) -> None:
        if radius <= 0.0:
            raise ValueError(f"Circle radius must be positive, got {radius}.")
        self.radius = float(radius)
        self.center = np.asarray(center, dtype=np.float64)
        self.inward = bool(inward)

    def _angles(self, p: np.ndarray) -> float:
        d = np.asarray(p, dtype=np.float64) - self.center
        return float(np.arctan2(d[1], d[0]))

    def edge_hermite_data(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t1 = self._angles(p1)
        t2 = self._angles(p2)
        dt = float((t2 - t1 + np.pi) % (2.0 * np.pi) - np.pi)
        r = self.radius
        dp1 = dt * r * np.array([-np.sin(t1), np.cos(t1)], dtype=np.float64)
        dp2 = dt * r * np.array([-np.sin(t2), np.cos(t2)], dtype=np.float64)
        ddp1 = (dt * dt) * r * np.array([-np.cos(t1), -np.sin(t1)], dtype=np.float64)
        ddp2 = (dt * dt) * r * np.array([-np.cos(t2), -np.sin(t2)], dtype=np.float64)
        return dp1, dp2, ddp1, ddp2

    def vertex_geometry(self, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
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

    def __init__(self, rx: float, ry: float, center: tuple[float, float] = (0.0, 0.0), inward: bool = False) -> None:
        if rx <= 0.0 or ry <= 0.0:
            raise ValueError(f"Ellipse semi-axes must be positive, got ({rx}, {ry}).")
        self.rx = float(rx)
        self.ry = float(ry)
        self.center = np.asarray(center, dtype=np.float64)
        self.inward = bool(inward)

    def _angle(self, p: np.ndarray) -> float:
        d = np.asarray(p, dtype=np.float64) - self.center
        return float(np.arctan2(d[1] / self.ry, d[0] / self.rx))

    def edge_hermite_data(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t1 = self._angle(p1)
        t2 = self._angle(p2)
        dt = float((t2 - t1 + np.pi) % (2.0 * np.pi) - np.pi)
        dp1 = dt * np.array([-self.rx * np.sin(t1), self.ry * np.cos(t1)], dtype=np.float64)
        dp2 = dt * np.array([-self.rx * np.sin(t2), self.ry * np.cos(t2)], dtype=np.float64)
        ddp1 = (dt * dt) * np.array([-self.rx * np.cos(t1), -self.ry * np.sin(t1)], dtype=np.float64)
        ddp2 = (dt * dt) * np.array([-self.rx * np.cos(t2), -self.ry * np.sin(t2)], dtype=np.float64)
        return dp1, dp2, ddp1, ddp2

    def vertex_geometry(self, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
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


class ParametricBoundary(BoundaryCurve):
    """General parametric C2 boundary curve `chi(s) -> (2,)` with parameter inversion."""

    def __init__(
        self,
        chi: Callable[[float], np.ndarray],
        dchi: Callable[[float], np.ndarray],
        ddchi: Callable[[float], np.ndarray],
        invert: Callable[[np.ndarray], float],
        period: float | None = None,
        outward_sign: float = 1.0,
    ) -> None:
        self.chi = chi
        self.dchi = dchi
        self.ddchi = ddchi
        self.invert = invert
        self.period = period
        self.outward_sign = float(outward_sign)

    def _param_diff(self, s1: float, s2: float) -> float:
        ds = float(s2 - s1)
        if self.period is not None:
            half = 0.5 * self.period
            ds = float((ds + half) % self.period - half)
        return ds

    def edge_hermite_data(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s1 = float(self.invert(np.asarray(p1, dtype=np.float64)))
        s2 = float(self.invert(np.asarray(p2, dtype=np.float64)))
        ds = self._param_diff(s1, s2)
        c1p = np.asarray(self.dchi(s1), dtype=np.float64)
        c2p = np.asarray(self.dchi(s2), dtype=np.float64)
        c1pp = np.asarray(self.ddchi(s1), dtype=np.float64)
        c2pp = np.asarray(self.ddchi(s2), dtype=np.float64)
        return ds * c1p, ds * c2p, (ds * ds) * c1pp, (ds * ds) * c2pp

    def vertex_geometry(self, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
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
        grad_phi: Callable[[float, float], np.ndarray | tuple[float, float]],
        hess_phi: Callable[[float, float], np.ndarray | tuple[float, float, float]],
        outward_sign: float = 1.0,
    ) -> None:
        self.phi = phi
        self.grad_phi = grad_phi
        self.hess_phi = hess_phi
        self.outward_sign = float(outward_sign)

    def vertex_geometry(self, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        x, y = float(pt[0]), float(pt[1])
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

    def edge_hermite_data(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p1 = np.asarray(p1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        chord = p2 - p1
        L = float(np.linalg.norm(chord))
        tau1, n1, k1 = self.vertex_geometry(p1)
        tau2, n2, k2 = self.vertex_geometry(p2)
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
