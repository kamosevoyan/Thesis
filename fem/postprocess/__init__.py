"""Postprocessing, field evaluation, error norms, convergence studies, and visualization."""

from fem.postprocess.evaluate import (
    compute_domain_measure,
    compute_errors,
    convergence_study,
    evaluate_at_points,
    evaluate_solution,
)
from fem.postprocess.viz import (
    plot_basis_matplotlib,
    plot_basis_plotly,
    plot_convergence_matplotlib,
    plot_solution_matplotlib,
    plot_solution_plotly,
    plot_time_series_matplotlib,
    plot_time_series_plotly,
)

__all__ = [
    "evaluate_solution",
    "evaluate_at_points",
    "compute_errors",
    "convergence_study",
    "compute_domain_measure",
    "plot_solution_plotly",
    "plot_solution_matplotlib",
    "plot_basis_plotly",
    "plot_basis_matplotlib",
    "plot_convergence_matplotlib",
    "plot_time_series_plotly",
    "plot_time_series_matplotlib",
]
