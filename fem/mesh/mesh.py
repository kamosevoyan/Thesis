"""Unified Mesh class with guaranteed positive cell orientation and canonical topology."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from fem.reference.cells import get_reference_cell

if TYPE_CHECKING:
    from fem.reference.cells import ReferenceCell
    from fem.typing import BoolArray, CellType, FloatArray, IntArray


@dataclass
class Mesh:
    """Polytopal finite element mesh in 2D or 3D.

    Parameters
    ----------
    points : (N_pts, dim) float64 array
        Vertex coordinates (may also contain high-order geometry nodes if geo_cells is set).
    cells : (N_cells, n_verts) int64 array
        Primary topological vertex indices per cell.
    cell_type : {"triangle", "quad", "tetra"}
        Cell topology type.
    boundary_facets : dict[str, ndarray]
        Mapping from tag name to (N_f, n_facet_verts) array of boundary facet vertex indices.
    geo_cells : (N_cells, n_geo_nodes) int64 array, optional
        High-order geometry node indices per cell (e.g., P2/P3 curved Gmsh elements).
    geo_order : int
        Geometric polynomial order (1 for affine/bilinear, 2 or 3 for curved).
    """

    points: FloatArray
    cells: IntArray
    cell_type: CellType | str
    boundary_facets: dict[str, IntArray] = field(default_factory=dict)
    geo_cells: IntArray | None = None
    geo_order: int = 1

    dim: int = field(init=False, repr=False, compare=False)
    ref_cell: ReferenceCell = field(init=False, repr=False, compare=False)
    edges: IntArray = field(init=False, repr=False, compare=False)
    cell_to_edges: IntArray = field(init=False, repr=False, compare=False)
    cell_edge_signs: IntArray = field(init=False, repr=False, compare=False)
    edge_lengths: FloatArray = field(init=False, repr=False, compare=False)
    edge_tangents: FloatArray = field(init=False, repr=False, compare=False)
    edge_normals: FloatArray = field(init=False, repr=False, compare=False)
    edge_to_cells: IntArray = field(init=False, repr=False, compare=False)
    edge_local_idx: IntArray = field(init=False, repr=False, compare=False)
    is_boundary_edge: BoolArray = field(init=False, repr=False, compare=False)
    faces: IntArray = field(init=False, repr=False, compare=False)
    cell_to_faces: IntArray = field(init=False, repr=False, compare=False)
    face_to_cells: IntArray = field(init=False, repr=False, compare=False)
    face_local_idx: IntArray = field(init=False, repr=False, compare=False)
    is_boundary_face: BoolArray = field(init=False, repr=False, compare=False)
    face_areas: FloatArray = field(init=False, repr=False, compare=False)
    is_boundary_vertex: BoolArray = field(init=False, repr=False, compare=False)
    facet_outward_normals: FloatArray = field(init=False, repr=False, compare=False)
    facet_tags: dict[str, BoolArray] = field(init=False, repr=False, compare=False)
    cell_measures: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        self.cells = np.asarray(self.cells, dtype=np.int64)
        if self.points.ndim != 2:
            raise ValueError(f"points must be 2D, got shape {self.points.shape}")
        self.dim = self.points.shape[1]
        self.ref_cell = get_reference_cell(self.cell_type)
        if self.dim != self.ref_cell.dim:
            raise ValueError(
                f"Point dimension {self.dim} does not match cell_type '{self.cell_type}' (dim={self.ref_cell.dim})."
            )
        if self.cells.shape[1] != self.ref_cell.n_vertices:
            raise ValueError(
                f"Expected {self.ref_cell.n_vertices} primary vertices per '{self.cell_type}', "
                f"got {self.cells.shape[1]}."
            )
        if self.geo_cells is not None:
            self.geo_cells = np.asarray(self.geo_cells, dtype=np.int64)
            if self.geo_cells.ndim != 2 or self.geo_cells.shape[0] != self.cells.shape[0]:
                raise ValueError(
                    f"geo_cells must have shape ({self.cells.shape[0]}, n_geo_nodes), got {self.geo_cells.shape}."
                )
        self.boundary_facets = {
            k: np.asarray(v, dtype=np.int64).reshape(-1, self.dim) for k, v in self.boundary_facets.items()
        }
        self._ensure_positive_orientation()
        self._build_topology()

    @property
    def n_points(self) -> int:
        return self.points.shape[0]

    @property
    def n_cells(self) -> int:
        return self.cells.shape[0]

    @property
    def n_edges(self) -> int:
        return self.edges.shape[0]

    @property
    def n_facets(self) -> int:
        return self.edges.shape[0] if self.dim == 2 else self.faces.shape[0]

    def _ensure_positive_orientation(self) -> None:
        """Ensure every cell has positive orientation without sorting vertex IDs globally."""
        from fem.elements.lagrange import lagrange_orientation_flip_perm

        pts = self.points[self.cells]
        if self.cell_type == "triangle":
            v1 = pts[:, 1] - pts[:, 0]
            v2 = pts[:, 2] - pts[:, 0]
            signed = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
            neg = signed < 0.0
            if np.any(neg):
                self.cells[neg, 1], self.cells[neg, 2] = (self.cells[neg, 2].copy(), self.cells[neg, 1].copy())
                if self.geo_cells is not None and self.geo_order >= 2:
                    perm = lagrange_orientation_flip_perm("triangle", self.geo_order)
                    if self.geo_cells.shape[1] == len(perm):
                        self.geo_cells[neg] = self.geo_cells[neg][:, perm]
        elif self.cell_type == "quad":
            d0 = pts[:, 2] - pts[:, 0]
            d1 = pts[:, 3] - pts[:, 1]
            signed = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
            neg = signed < 0.0
            if np.any(neg):
                self.cells[neg] = self.cells[neg][:, [0, 3, 2, 1]]
                if self.geo_cells is not None and self.geo_order >= 2:
                    perm = lagrange_orientation_flip_perm("quad", self.geo_order)
                    if self.geo_cells.shape[1] == len(perm):
                        self.geo_cells[neg] = self.geo_cells[neg][:, perm]
        elif self.cell_type == "tetra":
            d1 = pts[:, 1] - pts[:, 0]
            d2 = pts[:, 2] - pts[:, 0]
            d3 = pts[:, 3] - pts[:, 0]
            dets = np.linalg.det(np.stack([d1, d2, d3], axis=-1))
            neg = dets < 0.0
            if np.any(neg):
                self.cells[neg, 2], self.cells[neg, 3] = (self.cells[neg, 3].copy(), self.cells[neg, 2].copy())
                if self.geo_cells is not None and self.geo_order >= 2:
                    perm = lagrange_orientation_flip_perm("tetra", self.geo_order)
                    if self.geo_cells.shape[1] == len(perm):
                        self.geo_cells[neg] = self.geo_cells[neg][:, perm]

    def _build_topology(self) -> None:
        """Build canonical edge/face incidence tables, signs, normals, and facet tags."""
        local_edges = np.asarray(self.ref_cell.local_edges, dtype=np.int64)
        n_le = len(local_edges)
        raw_edges = self.cells[:, local_edges].reshape(-1, 2)
        sorted_edges = np.sort(raw_edges, axis=1)
        unique_edges, inv = np.unique(sorted_edges, axis=0, return_inverse=True)

        self.edges = unique_edges
        self.cell_to_edges = inv.reshape(self.n_cells, n_le).astype(np.int64, copy=False)
        # +1 if local edge (a, b) matches global edge (min, max), else -1
        self.cell_edge_signs = np.where(raw_edges[:, 0] < raw_edges[:, 1], np.int64(1), np.int64(-1)).reshape(
            self.n_cells, n_le
        )

        # Edge geometry
        ev0 = self.points[self.edges[:, 0]]
        ev1 = self.points[self.edges[:, 1]]
        ediff = ev1 - ev0
        self.edge_lengths = np.linalg.norm(ediff, axis=1)
        self.edge_tangents = ediff / self.edge_lengths[:, None]

        if self.dim == 2:
            # Canonical global edge normal: CW rotation [[0, 1], [-1, 0]] @ tangent = (ty, -tx)
            self.edge_normals = np.stack([self.edge_tangents[:, 1], -self.edge_tangents[:, 0]], axis=1)
            self._build_2d_facet_incidence()
        else:
            self._build_3d_facet_incidence()

        # Cell measures (areas in 2D, volumes in 3D)
        self.cell_measures = self._compute_cell_measures()

    def _build_2d_facet_incidence(self) -> None:
        n_edges = self.n_edges
        n_le = self.ref_cell.n_edges
        edge_to_cells = np.full((n_edges, 2), -1, dtype=np.int64)
        edge_local_idx = np.full((n_edges, 2), -1, dtype=np.int64)

        flat_edges = self.cell_to_edges.ravel()
        flat_cells = np.repeat(np.arange(self.n_cells, dtype=np.int64), n_le)
        flat_local = np.tile(np.arange(n_le, dtype=np.int64), self.n_cells)

        order = np.argsort(flat_edges, kind="mergesort")
        fe = flat_edges[order]
        fc = flat_cells[order]
        fl = flat_local[order]

        is_first = np.empty(len(fe), dtype=bool)
        is_first[0] = True
        is_first[1:] = fe[1:] != fe[:-1]

        edge_to_cells[fe[is_first], 0] = fc[is_first]
        edge_local_idx[fe[is_first], 0] = fl[is_first]
        if np.any(~is_first):
            edge_to_cells[fe[~is_first], 1] = fc[~is_first]
            edge_local_idx[fe[~is_first], 1] = fl[~is_first]

        self.edge_to_cells = edge_to_cells
        self.edge_local_idx = edge_local_idx
        self.is_boundary_edge = edge_to_cells[:, 1] == -1

        self.is_boundary_vertex = np.zeros(self.n_points, dtype=bool)
        bnd_verts = self.edges[self.is_boundary_edge].ravel()
        self.is_boundary_vertex[bnd_verts] = True

        # Guaranteed outward normal from edge_to_cells[:, 0] via exact topological orientation
        c0 = edge_to_cells[:, 0]
        le0 = edge_local_idx[:, 0]
        local_ccw = (
            np.array([1, -1, 1], dtype=np.int64)
            if self.cell_type == "triangle"
            else np.array([1, 1, 1, 1], dtype=np.int64)
        )
        out_sign = (local_ccw[le0] * self.cell_edge_signs[c0, le0]).astype(np.float64)
        self.facet_outward_normals = out_sign[:, None] * self.edge_normals

        # Exact facet tags
        self.facet_tags = {"boundary": self.is_boundary_edge.copy()}
        self._match_boundary_facet_tags(self.edges, self.facet_tags)

    def _build_3d_facet_incidence(self) -> None:
        local_faces = np.asarray(self.ref_cell.local_faces, dtype=np.int64)
        n_lf = len(local_faces)
        raw_faces = self.cells[:, local_faces].reshape(-1, 3)
        sorted_faces = np.sort(raw_faces, axis=1)
        unique_faces, inv = np.unique(sorted_faces, axis=0, return_inverse=True)

        self.faces = unique_faces
        self.cell_to_faces = inv.reshape(self.n_cells, n_lf).astype(np.int64, copy=False)
        n_faces = unique_faces.shape[0]

        face_to_cells = np.full((n_faces, 2), -1, dtype=np.int64)
        face_local_idx = np.full((n_faces, 2), -1, dtype=np.int64)

        flat_faces = self.cell_to_faces.ravel()
        flat_cells = np.repeat(np.arange(self.n_cells, dtype=np.int64), n_lf)
        flat_local = np.tile(np.arange(n_lf, dtype=np.int64), self.n_cells)

        order = np.argsort(flat_faces, kind="mergesort")
        ff = flat_faces[order]
        fc = flat_cells[order]
        fl = flat_local[order]

        is_first = np.empty(len(ff), dtype=bool)
        is_first[0] = True
        is_first[1:] = ff[1:] != ff[:-1]

        face_to_cells[ff[is_first], 0] = fc[is_first]
        face_local_idx[ff[is_first], 0] = fl[is_first]
        if np.any(~is_first):
            face_to_cells[ff[~is_first], 1] = fc[~is_first]
            face_local_idx[ff[~is_first], 1] = fl[~is_first]

        self.face_to_cells = face_to_cells
        self.face_local_idx = face_local_idx
        self.is_boundary_face = face_to_cells[:, 1] == -1

        self.is_boundary_vertex = np.zeros(self.n_points, dtype=bool)
        bnd_verts = self.faces[self.is_boundary_face].ravel()
        self.is_boundary_vertex[bnd_verts] = True

        # Face areas and outward normals from face_to_cells[:, 0]
        fp = self.points[self.faces]
        cross = np.cross(fp[:, 1] - fp[:, 0], fp[:, 2] - fp[:, 0])
        norms = np.linalg.norm(cross, axis=1)
        self.face_areas = 0.5 * norms
        unit_n = cross / norms[:, None]
        cell0_centroids = self.points[self.cells[face_to_cells[:, 0]]].mean(axis=1)
        face_centroids = fp.mean(axis=1)
        dot = np.sum((face_centroids - cell0_centroids) * unit_n, axis=1)
        self.facet_outward_normals = np.where(dot[:, None] >= 0.0, unit_n, -unit_n)

        self.facet_tags = {"boundary": self.is_boundary_face.copy()}
        self._match_boundary_facet_tags(self.faces, self.facet_tags)

    def _match_boundary_facet_tags(self, canonical_facets: IntArray, facet_tags: dict[str, BoolArray]) -> None:
        """Match user-supplied boundary facets strictly against canonical sorted facets."""
        if not self.boundary_facets:
            return
        # Map sorted tuple -> canonical facet index via vectorized 1D structured view
        n_f, k = canonical_facets.shape
        canon_view = (
            np.ascontiguousarray(canonical_facets)
            .view(np.dtype((np.void, canonical_facets.dtype.itemsize * k)))
            .ravel()
        )
        order = np.argsort(canon_view)
        canon_sorted = canon_view[order]

        for tag, f_arr in self.boundary_facets.items():
            mask = np.zeros(n_f, dtype=bool)
            if len(f_arr) > 0:
                f_sorted = np.sort(f_arr, axis=1)
                q_view = np.ascontiguousarray(f_sorted).view(canon_view.dtype).ravel()
                pos = np.searchsorted(canon_sorted, q_view)
                valid = pos < n_f
                pos_clipped = np.where(valid, pos, 0)
                matched = valid & (canon_sorted[pos_clipped] == q_view)
                mask[order[pos_clipped[matched]]] = True
            facet_tags[tag] = mask

    def _compute_cell_measures(self) -> FloatArray:
        pts = self.points[self.cells]
        if self.cell_type == "triangle":
            v1 = pts[:, 1] - pts[:, 0]
            v2 = pts[:, 2] - pts[:, 0]
            return np.asarray(0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]), dtype=np.float64)
        if self.cell_type == "quad":
            d0 = pts[:, 2] - pts[:, 0]
            d1 = pts[:, 3] - pts[:, 1]
            return np.asarray(0.5 * np.abs(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]), dtype=np.float64)
        if self.cell_type == "tetra":
            d1 = pts[:, 1] - pts[:, 0]
            d2 = pts[:, 2] - pts[:, 0]
            d3 = pts[:, 3] - pts[:, 0]
            return np.asarray(np.abs(np.linalg.det(np.stack([d1, d2, d3], axis=-1))) / 6.0, dtype=np.float64)
        raise ValueError(f"Unsupported cell_type '{self.cell_type}'.")

    def triangle_inradii(self) -> FloatArray:
        """Exact triangle inradius r = Area / semiperimeter = 2 * Area / perimeter."""
        if self.cell_type != "triangle":
            raise ValueError("triangle_inradii() is only defined for triangular meshes.")
        perim = self.edge_lengths[self.cell_to_edges].sum(axis=1)
        return np.asarray(2.0 * self.cell_measures / perim, dtype=np.float64)

    def boundary_vertices(self, tag: str = "boundary") -> IntArray:
        """Return sorted unique vertex indices belonging to facets with the given tag."""
        if tag not in self.facet_tags:
            raise KeyError(f"Unknown facet tag '{tag}'. Available: {list(self.facet_tags)}")
        facets = self.edges if self.dim == 2 else self.faces
        return np.unique(facets[self.facet_tags[tag]].ravel())

    def corner_vertices(
        self, tag: str = "boundary", angle_tol_deg: float = 15.0
    ) -> tuple[BoolArray, dict[int, FloatArray]]:
        """Detect corner vs smooth boundary vertices using normalized edge tangents (2D).

        Returns
        -------
        is_corner : (N_pts,) bool array
        smooth_tangents : dict mapping smooth boundary vertex index -> unit tangent vector
        """
        if self.dim != 2:
            raise NotImplementedError("corner_vertices is only defined for 2D meshes.")
        mask = self.facet_tags[tag]
        bnd_edges = self.edges[mask]
        sin_tol = np.sin(np.radians(angle_tol_deg))

        vert_to_edges: dict[int, list[int]] = {}
        edge_indices = np.where(mask)[0]
        for eidx, (u, v) in zip(edge_indices, bnd_edges):
            vert_to_edges.setdefault(int(u), []).append(int(eidx))
            vert_to_edges.setdefault(int(v), []).append(int(eidx))

        is_corner = np.zeros(self.n_points, dtype=bool)
        smooth_tangents: dict[int, FloatArray] = {}
        for vidx, elist in vert_to_edges.items():
            if len(elist) != 2:
                is_corner[vidx] = True
                continue
            t1 = self.edge_tangents[elist[0]]
            t2 = self.edge_tangents[elist[1]]
            cross_mag = abs(t1[0] * t2[1] - t1[1] * t2[0])
            if cross_mag > sin_tol:
                is_corner[vidx] = True
            else:
                # Orient t2 consistently with t1 before averaging
                t_avg = t1 + (t2 if np.dot(t1, t2) >= 0.0 else -t2)
                nrm = float(np.linalg.norm(t_avg))
                smooth_tangents[vidx] = np.asarray(t_avg / nrm if nrm > 0 else t1, dtype=np.float64)
        return is_corner, smooth_tangents

    def to_quads(self) -> Mesh:
        """Transform a 2D mesh into a conforming quadrilateral mesh.

        - If already ``cell_type == "quad"``, returns a copy of the mesh.
        - If ``cell_type == "triangle"``, subdivides each triangle into 3 convex,
          positively oriented quadrilaterals by inserting every edge midpoint and
          every triangle centroid (Catmull-Clark / barycentric subdivision).
          All boundary facet tags are preserved (each boundary edge splits into 2).
          If quadratic curved geometry (``geo_order == 2``) is present, curved
          edge midpoints are reused so curved boundaries are preserved.
        """
        if self.dim != 2:
            raise ValueError(f"to_quads() is only supported for 2D meshes, got dim={self.dim}.")
        if self.cell_type == "quad":
            return Mesh(
                points=self.points.copy(),
                cells=self.cells.copy(),
                cell_type="quad",
                boundary_facets={k: v.copy() for k, v in self.boundary_facets.items()},
                geo_cells=self.geo_cells.copy() if self.geo_cells is not None else None,
                geo_order=self.geo_order,
            )
        if self.cell_type != "triangle":
            raise ValueError(f"to_quads() unsupported for cell_type '{self.cell_type}'.")

        n_pts = self.n_points
        n_edges = self.n_edges
        n_cells = self.n_cells

        if self.geo_cells is not None and self.geo_order >= 2 and self.geo_order % 2 == 0:
            p_g = self.geo_order
            if self.geo_cells.shape[1] == (p_g + 1) * (p_g + 2) // 2:
                c0 = self.edge_to_cells[:, 0]
                le0 = self.edge_local_idx[:, 0]
                mid_offset = p_g // 2 - 1
                mid_nodes = self.geo_cells[c0, 3 + le0 * (p_g - 1) + mid_offset]
                edge_mids = self.points[mid_nodes]
            else:
                edge_mids = 0.5 * (self.points[self.edges[:, 0]] + self.points[self.edges[:, 1]])
        else:
            edge_mids = 0.5 * (self.points[self.edges[:, 0]] + self.points[self.edges[:, 1]])

        centroids = self.points[self.cells].mean(axis=1)
        new_points = np.vstack([self.points, edge_mids, centroids])

        edge_mid_ids = n_pts + np.arange(n_edges, dtype=np.int64)
        centroid_ids = n_pts + n_edges + np.arange(n_cells, dtype=np.int64)

        v0 = self.cells[:, 0]
        v1 = self.cells[:, 1]
        v2 = self.cells[:, 2]
        # Canonical REFERENCE_TRIANGLE.local_edges: e0=(v1,v2), e1=(v0,v2), e2=(v0,v1)
        m0 = edge_mid_ids[self.cell_to_edges[:, 0]]
        m1 = edge_mid_ids[self.cell_to_edges[:, 1]]
        m2 = edge_mid_ids[self.cell_to_edges[:, 2]]
        c = centroid_ids

        q0 = np.stack([v0, m2, c, m1], axis=1)
        q1 = np.stack([v1, m0, c, m2], axis=1)
        q2 = np.stack([v2, m1, c, m0], axis=1)
        new_cells = np.concatenate([q0, q1, q2], axis=0)

        new_bnd: dict[str, IntArray] = {}
        for tag in self.boundary_facets:
            e_ids = np.where(self.facet_tags[tag])[0]
            if len(e_ids) == 0:
                new_bnd[tag] = np.zeros((0, 2), dtype=np.int64)
            else:
                ea = self.edges[e_ids, 0]
                eb = self.edges[e_ids, 1]
                em = n_pts + e_ids
                new_bnd[tag] = np.concatenate([np.stack([ea, em], axis=1), np.stack([em, eb], axis=1)], axis=0)

        if self.geo_cells is not None:
            # Compact away unused high-order geometry nodes from the original triangle mesh
            used = np.unique(new_cells)
            old_to_new = np.full(new_points.shape[0], -1, dtype=np.int64)
            old_to_new[used] = np.arange(len(used), dtype=np.int64)
            new_points = new_points[used]
            new_cells = old_to_new[new_cells]
            new_bnd = {k: (old_to_new[v] if len(v) > 0 else v) for k, v in new_bnd.items()}

        return Mesh(points=new_points, cells=new_cells, cell_type="quad", boundary_facets=new_bnd)
