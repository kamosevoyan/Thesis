"""Unified mesh representation, canonical topology, and mesh generators."""

from fem.mesh.generators import (
    GMSH_MAX_ORDER,
    from_triangle,
    gmsh_disk,
    gmsh_disk_quad,
    gmsh_ellipse,
    gmsh_lshape,
    gmsh_rectangle,
    gmsh_sphere,
    split_double_boundary_cells,
    structured_box_tet,
    structured_rectangle_quad,
    structured_rectangle_tri,
    triangles_to_quads,
)
from fem.mesh.mesh import Mesh

__all__ = [
    "GMSH_MAX_ORDER",
    "Mesh",
    "structured_rectangle_tri",
    "structured_rectangle_quad",
    "structured_box_tet",
    "gmsh_disk",
    "gmsh_disk_quad",
    "gmsh_ellipse",
    "gmsh_rectangle",
    "gmsh_lshape",
    "gmsh_sphere",
    "split_double_boundary_cells",
    "from_triangle",
    "triangles_to_quads",
]
