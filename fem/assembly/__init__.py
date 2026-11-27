"""Vectorized sparse matrix and RHS vector assembly."""

from fem.assembly.assembler import assemble_matrix, assemble_system, assemble_vector

__all__ = ["assemble_matrix", "assemble_vector", "assemble_system"]
