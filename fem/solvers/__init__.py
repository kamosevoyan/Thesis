"""Linear system solvers and interior-DOF generalized eigensolvers."""

from fem.solvers.linear import solve_eigenproblem, solve_linear

__all__ = ["solve_linear", "solve_eigenproblem"]
