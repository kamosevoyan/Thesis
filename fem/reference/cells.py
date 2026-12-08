"""Canonical reference cells with consistent outward normals and edge parameterizations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReferenceCell:
    """Base description of a reference polytope."""

    name: str
    dim: int
    vertices: np.ndarray
    local_edges: tuple[tuple[int, int], ...]
    local_faces: tuple[tuple[int, ...], ...]
    edge_tangents: np.ndarray | None = None
    edge_normals: np.ndarray | None = None

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_edges(self) -> int:
        return len(self.local_edges)

    @property
    def n_faces(self) -> int:
        return len(self.local_faces)

    @property
    def local_facets(self) -> tuple[tuple[int, ...], ...]:
        return self.local_edges if self.dim == 2 else self.local_faces


class ReferenceTriangle(ReferenceCell):
    """Reference triangle {(x, y): x >= 0, y >= 0, x + y <= 1}."""

    def __init__(self) -> None:
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        # Edge e is opposite vertex e, oriented from lower local vertex to higher local vertex:
        # e0: v1 -> v2, e1: v0 -> v2, e2: v0 -> v1
        edges = ((1, 2), (0, 2), (0, 1))
        # Unit tangents along v_a -> v_b
        t0 = np.array([-1.0, 1.0]) / np.sqrt(2.0)
        t1 = np.array([0.0, 1.0])
        t2 = np.array([1.0, 0.0])
        # Outward unit normals
        n0 = np.array([1.0, 1.0]) / np.sqrt(2.0)
        n1 = np.array([-1.0, 0.0])
        n2 = np.array([0.0, -1.0])
        super().__init__(
            name="triangle",
            dim=2,
            vertices=verts,
            local_edges=edges,
            local_faces=((0, 1, 2),),
            edge_tangents=np.stack([t0, t1, t2]),
            edge_normals=np.stack([n0, n1, n2]),
        )

    def edge_map(self, local_edge: int, s: np.ndarray) -> np.ndarray:
        """Map 1D parameter s in [0, 1] along local edge v_a -> v_b to (N_q, 2) ref coords."""
        s = np.asarray(s, dtype=np.float64)
        a, b = self.local_edges[local_edge]
        va = self.vertices[a]
        vb = self.vertices[b]
        return (1.0 - s[:, None]) * va[None, :] + s[:, None] * vb[None, :]


class ReferenceQuad(ReferenceCell):
    """Reference unit square [0, 1]^2 with CCW vertex ordering."""

    def __init__(self) -> None:
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        edges = ((0, 1), (1, 2), (2, 3), (3, 0))
        tangents = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
        normals = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
        super().__init__(
            name="quad",
            dim=2,
            vertices=verts,
            local_edges=edges,
            local_faces=((0, 1, 2, 3),),
            edge_tangents=tangents,
            edge_normals=normals,
        )

    def edge_map(self, local_edge: int, s: np.ndarray) -> np.ndarray:
        """Map 1D parameter s in [0, 1] along local edge v_a -> v_b to (N_q, 2) ref coords."""
        s = np.asarray(s, dtype=np.float64)
        a, b = self.local_edges[local_edge]
        va = self.vertices[a]
        vb = self.vertices[b]
        return (1.0 - s[:, None]) * va[None, :] + s[:, None] * vb[None, :]


class ReferenceTetrahedron(ReferenceCell):
    """Reference tetrahedron {(x, y, z): x, y, z >= 0, x + y + z <= 1}."""

    def __init__(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        faces = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
        super().__init__(
            name="tetra",
            dim=3,
            vertices=verts,
            local_edges=edges,
            local_faces=faces,
            edge_tangents=None,
            edge_normals=None,
        )

    def edge_map(self, local_edge: int, s: np.ndarray) -> np.ndarray:
        """Map 1D parameter s in [0, 1] along local edge v_a -> v_b to (N_q, 3) ref coords."""
        s = np.asarray(s, dtype=np.float64)
        a, b = self.local_edges[local_edge]
        va = self.vertices[a]
        vb = self.vertices[b]
        return (1.0 - s[:, None]) * va[None, :] + s[:, None] * vb[None, :]

    def face_map(self, local_face: int, xi_eta: np.ndarray) -> np.ndarray:
        """Map 2D ref triangle points (N_q, 2) onto local face (N_q, 3)."""
        xi_eta = np.asarray(xi_eta, dtype=np.float64)
        a, b, c = self.local_faces[local_face]
        va, vb, vc = self.vertices[a], self.vertices[b], self.vertices[c]
        l1 = xi_eta[:, 0:1]
        l2 = xi_eta[:, 1:2]
        l0 = 1.0 - l1 - l2
        return l0 * va[None, :] + l1 * vb[None, :] + l2 * vc[None, :]


REFERENCE_TRIANGLE = ReferenceTriangle()
REFERENCE_QUAD = ReferenceQuad()
REFERENCE_TETRAHEDRON = ReferenceTetrahedron()


def get_reference_cell(name: str) -> ReferenceCell:
    """Return the singleton ReferenceCell for 'triangle', 'quad', or 'tetra'."""
    mapping = {"triangle": REFERENCE_TRIANGLE, "quad": REFERENCE_QUAD, "tetra": REFERENCE_TETRAHEDRON}
    if name not in mapping:
        raise ValueError(f"Unknown reference cell '{name}'. Expected one of {list(mapping)}.")
    return mapping[name]
