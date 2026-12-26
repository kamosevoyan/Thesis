"""Time-dependent PDE solvers (parabolic & hyperbolic), L2 projection, and space-time results."""

from fem.time.hyperbolic import HyperbolicProblem, WaveEquation, estimate_cfl_dt, solve_hyperbolic
from fem.time.impulse import TemporalPointSource
from fem.time.parabolic import HeatEquation, ParabolicProblem, solve_parabolic
from fem.time.projection import lump_mass_matrix, project_l2
from fem.time.result import TimeDependentResult

__all__ = [
    "TimeDependentResult",
    "TemporalPointSource",
    "ParabolicProblem",
    "HeatEquation",
    "solve_parabolic",
    "HyperbolicProblem",
    "WaveEquation",
    "solve_hyperbolic",
    "estimate_cfl_dt",
    "project_l2",
    "lump_mass_matrix",
]
