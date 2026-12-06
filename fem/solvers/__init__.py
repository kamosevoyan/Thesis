"""Linear system solvers and interior-DOF generalized eigensolvers."""

from fem.solvers.linear import precondition_system, solve_eigenproblem, solve_linear, static_condense_system

__all__ = ["solve_linear", "solve_eigenproblem", "precondition_system", "static_condense_system"]
