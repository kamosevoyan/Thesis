"""Vectorized sparse matrix and RHS vector assembly."""

from fem.assembly.assembler import (
    assemble_matrix,
    assemble_system,
    assemble_vector,
    validate_form_element_compatibility,
)

__all__ = ["assemble_matrix", "assemble_vector", "assemble_system", "validate_form_element_compatibility"]
