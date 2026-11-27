"""Reference cells and numerical quadrature rules."""

from fem.reference.cells import (
    REFERENCE_QUAD,
    REFERENCE_TETRAHEDRON,
    REFERENCE_TRIANGLE,
    ReferenceCell,
    ReferenceQuad,
    ReferenceTetrahedron,
    ReferenceTriangle,
    get_reference_cell,
)
from fem.reference.quadrature import (
    QuadratureRule,
    gauss_legendre_1d,
    get_quadrature,
    macro_triangle_quadrature,
    quad_quadrature,
    tet_quadrature,
    triangle_quadrature,
)

__all__ = [
    "ReferenceCell",
    "ReferenceTriangle",
    "ReferenceQuad",
    "ReferenceTetrahedron",
    "REFERENCE_TRIANGLE",
    "REFERENCE_QUAD",
    "REFERENCE_TETRAHEDRON",
    "get_reference_cell",
    "QuadratureRule",
    "gauss_legendre_1d",
    "triangle_quadrature",
    "macro_triangle_quadrature",
    "quad_quadrature",
    "tet_quadrature",
    "get_quadrature",
]
