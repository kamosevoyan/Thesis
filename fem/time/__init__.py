"""Time-dependent PDE solvers, L2 initial-condition projection, and space-time results."""

from fem.time.parabolic import HeatEquation, ParabolicProblem, solve_parabolic
from fem.time.projection import lump_mass_matrix, project_l2
from fem.time.result import TimeDependentResult

__all__ = [
    "TimeDependentResult",
    "ParabolicProblem",
    "HeatEquation",
    "solve_parabolic",
    "project_l2",
    "lump_mass_matrix",
]
