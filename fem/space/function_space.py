"""Unified FunctionSpace managing global DOF numbering, coordinates, and boundary lookups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fem.elements.base import FiniteElement
from fem.elements.lagrange import LagrangeQuad, LagrangeTetra, LagrangeTriangle, lagrange_tri_face_lattice
from fem.mesh.mesh import Mesh
from fem.transforms.geometry import (
    AffineMap,
    BernadouCurvedMap,
    FVSDiagonalMap,
    GeometryMap,
    IsoparametricMap,
    quad_diagonal_intersections,
)


@dataclass(frozen=True)
class CellGroup:
    """Homogeneous batch of mesh cells sharing one finite element and affine/curved flag."""

    cell_ids: np.ndarray
    element: FiniteElement
    cell_dofs: np.ndarray
    is_affine: bool
    default_quad_order: int


class FunctionSpace:
    """Global finite element function space $V_h$ over a `Mesh`."""

    def __init__(self, mesh: Mesh, element: FiniteElement, geometry_map: GeometryMap | None = None) -> None:
        if not isinstance(mesh, Mesh):
            raise TypeError(f"FunctionSpace expects a Mesh instance, got {type(mesh).__name__}.")
        if mesh.n_cells == 0:
            raise ValueError("FunctionSpace cannot be built on an empty mesh (n_cells == 0).")
        if not isinstance(element, FiniteElement):
            raise TypeError(f"FunctionSpace expects a FiniteElement instance, got {type(element).__name__}.")
        if geometry_map is not None and not isinstance(geometry_map, GeometryMap):
            raise TypeError(f"FunctionSpace expects a GeometryMap instance or None, got {type(geometry_map).__name__}.")
        if mesh.cell_type != element.reference_cell.name:
            raise ValueError(
                f"Element '{element.name}' expects '{element.reference_cell.name}' cells, "
                f"got mesh with '{mesh.cell_type}'."
            )
        self.mesh = mesh
        self.element = element
        self.geometry_map = geometry_map or self._default_geometry_map(mesh, element)
        self._validate_geometry_compatibility()
        self._build_dofmap()

    def _validate_geometry_compatibility(self) -> None:
        """Validate element <-> mesh <-> geometry_map correspondence (curved order, Cartesian rects, FVS map)."""
        mesh = self.mesh
        el = self.element
        gmap = self.geometry_map

        # 1. Cartesian-only tensor-product rectangle elements
        if getattr(el, "requires_cartesian_rect", False):
            X = mesh.points[mesh.cells]
            off1 = float(np.max(np.abs(X[:, 1, 1] - X[:, 0, 1])))
            off2 = float(np.max(np.abs(X[:, 3, 0] - X[:, 0, 0])))
            off3 = float(np.max(np.abs(X[:, 2, 0] - X[:, 1, 0])))
            off4 = float(np.max(np.abs(X[:, 2, 1] - X[:, 3, 1])))
            if max(off1, off2, off3, off4) > 1e-11:
                raise ValueError(
                    f"Element '{el.name}' requires axis-aligned rectangular elements; "
                    "use a general convex quad element (e.g. 'BSQ5', 'C2Q60', 'KVQ7', 'KVQ9', or 'C2FVS') instead."
                )

        # 2. FVSDiagonalMap <-> quad_diag macro elements (FVS, C2FVS)
        is_quad_diag = el.macro_mode == "quad_diag"
        is_fvs_map = isinstance(gmap, FVSDiagonalMap)
        if is_quad_diag and not is_fvs_map:
            raise ValueError(
                f"Element '{el.name}' uses 4-subtriangle diagonal-split geometry and requires FVSDiagonalMap, "
                f"got {type(gmap).__name__}. For curved boundaries, use a curved quad element "
                "(e.g. 'CurvedBSQ4', 'CurvedKVQ7', or 'CurvedKVQ9')."
            )
        if is_fvs_map and not is_quad_diag:
            raise ValueError(
                f"FVSDiagonalMap is only compatible with diagonal-split macro elements ('FVS', 'C2FVS'), "
                f"got '{el.name}'."
            )

        # 3 & 4. High-order / curved geometry map consistency & curved boundary degree verification
        from fem.elements.base import validate_curved_geometry_map

        validate_curved_geometry_map(el, gmap, mesh=mesh)

    @staticmethod
    def _default_geometry_map(mesh: Mesh, element: FiniteElement | None = None) -> GeometryMap:
        if mesh.cell_type == "quad":
            if element is not None and getattr(element, "macro_mode", None) == "quad_diag":
                return FVSDiagonalMap()
            if mesh.geo_cells is not None and mesh.geo_order >= 2:
                return IsoparametricMap(LagrangeQuad(mesh.geo_order), use_geo_cells=True)
            return IsoparametricMap(LagrangeQuad(1), use_geo_cells=False)
        if mesh.geo_cells is not None and mesh.geo_order >= 2:
            if mesh.cell_type == "triangle":
                return IsoparametricMap(LagrangeTriangle(mesh.geo_order), use_geo_cells=True)
            if mesh.cell_type == "tetra":
                return IsoparametricMap(LagrangeTetra(mesh.geo_order), use_geo_cells=True)
        return AffineMap()

    def _build_dofmap(self) -> None:
        mesh = self.mesh
        layout = self.element.dof_layout
        n_cells = mesh.n_cells
        n_local = self.element.n_dofs
        dim = mesh.dim

        if layout.discontinuous:
            self.cell_dofs = np.arange(n_cells * n_local, dtype=np.int64).reshape(n_cells, n_local)
            self.n_dofs = n_cells * n_local
            self.dof_types = np.tile(np.array(layout.cell_dofs, dtype=object), n_cells)

            if layout.cell_dof_ref_coords is not None:
                ref_c = np.asarray(layout.cell_dof_ref_coords, dtype=np.float64)
                self.dof_coords = self.geometry_map.evaluate(mesh, ref_c).phys_pts.reshape(-1, dim)
            elif n_local == mesh.ref_cell.n_vertices:
                self.dof_coords = mesh.points[mesh.cells].reshape(-1, dim)
            else:
                if not self.geometry_map.is_affine:
                    c_ref = mesh.ref_cell.vertices.mean(axis=0, keepdims=True)
                    centroids = self.geometry_map.evaluate(mesh, c_ref).phys_pts[:, 0, :]
                else:
                    centroids = mesh.points[mesh.cells].mean(axis=1)
                self.dof_coords = (
                    np.broadcast_to(centroids[:, None, :], (n_cells, n_local, dim)).reshape(-1, dim).copy()
                )

            self.dof_entity_kind = np.full(self.n_dofs, "cell", dtype=object)
            self.dof_entity_id = np.repeat(np.arange(n_cells, dtype=np.int64), n_local)
            self.vertex_dof_map = np.full((mesh.n_points, 0), -1, dtype=np.int64)
            self.edge_dof_map = np.full((mesh.n_edges, 0), -1, dtype=np.int64)
            n_faces_0 = mesh.faces.shape[0] if dim == 3 else 0
            self.face_dof_map = np.full((n_faces_0, 0), -1, dtype=np.int64)
            self.active_vertices = np.unique(mesh.cells)
            self.is_mixed = False
            self._cell_to_group = np.zeros((n_cells, 2), dtype=np.int64)
            self._cell_to_group[:, 1] = np.arange(n_cells, dtype=np.int64)
            self._cell_groups = [
                CellGroup(
                    cell_ids=np.arange(n_cells, dtype=np.int64),
                    element=self.element,
                    cell_dofs=self.cell_dofs,
                    is_affine=self.geometry_map.is_affine,
                    default_quad_order=self.element.default_quad_order,
                )
            ]
            return

        # Active primary vertices (important when mesh.points holds extra high-order geo nodes)
        active_verts = np.unique(mesh.cells)
        self.active_vertices = active_verts
        vert_to_slot = np.full(mesh.n_points, -1, dtype=np.int64)
        vert_to_slot[active_verts] = np.arange(len(active_verts), dtype=np.int64)

        k_v = len(layout.vertex_dofs)
        k_e = len(layout.edge_dofs)
        k_f = len(layout.face_dofs) if dim == 3 else 0
        k_c = len(layout.cell_dofs)

        is_mixed_curved = (
            self.element.straight_companion is not None
            and isinstance(self.geometry_map, BernadouCurvedMap)
            and len(self.geometry_map.straight_cell_ids) > 0
            and len(self.geometry_map.curved_cell_ids) > 0
        )

        n_v_dofs = len(active_verts) * k_v
        n_e_dofs = mesh.n_edges * k_e
        n_f_dofs = (mesh.faces.shape[0] * k_f) if (dim == 3 and k_f > 0) else 0
        if is_mixed_curved:
            curved_ids = self.geometry_map.curved_cell_ids
            straight_ids = self.geometry_map.straight_cell_ids
            companion = self.element.straight_companion()
            k_c_straight = len(companion.dof_layout.cell_dofs)
            n_c_dofs = len(curved_ids) * k_c + len(straight_ids) * k_c_straight
        else:
            curved_ids = None
            straight_ids = None
            companion = None
            k_c_straight = 0
            n_c_dofs = n_cells * k_c

        e_base = n_v_dofs
        f_base = e_base + n_e_dofs
        c_base = f_base + n_f_dofs
        self.n_dofs = c_base + n_c_dofs

        self.dof_types = np.empty(self.n_dofs, dtype=object)
        self.dof_coords = np.zeros((self.n_dofs, dim), dtype=np.float64)
        self.dof_entity_kind = np.empty(self.n_dofs, dtype=object)
        self.dof_entity_id = np.zeros(self.n_dofs, dtype=np.int64)

        self.vertex_dof_map = np.full((mesh.n_points, k_v), -1, dtype=np.int64)
        self.edge_dof_map = np.full((mesh.n_edges, k_e), -1, dtype=np.int64)
        self.face_dof_map = np.full((mesh.faces.shape[0] if dim == 3 else 0, k_f), -1, dtype=np.int64)

        ve_cols = []

        # 1. Vertex DOFs
        if k_v > 0:
            v_slots = np.arange(len(active_verts), dtype=np.int64)
            v_dofs = v_slots[:, None] * k_v + np.arange(k_v, dtype=np.int64)[None, :]
            self.vertex_dof_map[active_verts] = v_dofs
            for d, dtype_name in enumerate(layout.vertex_dofs):
                idx = v_dofs[:, d]
                self.dof_types[idx] = dtype_name
                self.dof_coords[idx] = mesh.points[active_verts]
                self.dof_entity_kind[idx] = "vertex"
                self.dof_entity_id[idx] = active_verts
            cell_v_slots = vert_to_slot[mesh.cells]  # (N_c, n_verts)
            cell_v_dofs = (cell_v_slots[:, :, None] * k_v + np.arange(k_v, dtype=np.int64)[None, None, :]).reshape(
                n_cells, -1
            )
            ve_cols.append(cell_v_dofs)

        # 2. Edge DOFs (respecting cell_edge_signs for multi-DOF edges)
        if k_e > 0:
            e_ids = np.arange(mesh.n_edges, dtype=np.int64)
            e_dofs = e_base + e_ids[:, None] * k_e + np.arange(k_e, dtype=np.int64)[None, :]
            self.edge_dof_map = e_dofs
            ep0 = mesh.points[mesh.edges[:, 0]]
            ep1 = mesh.points[mesh.edges[:, 1]]
            edge_fracs = [
                layout.edge_dof_s[d] if layout.edge_dof_s is not None else (d + 1.0) / (k_e + 1.0) for d in range(k_e)
            ]
            for d, dtype_name in enumerate(layout.edge_dofs):
                idx = e_dofs[:, d]
                frac = edge_fracs[d]
                self.dof_types[idx] = dtype_name
                self.dof_coords[idx] = (1.0 - frac) * ep0 + frac * ep1
                self.dof_entity_kind[idx] = "edge"
                self.dof_entity_id[idx] = e_ids

            if not self.geometry_map.is_affine:
                # Update edge DOF coordinates using physical curvilinear mapping (2D & 3D)
                if dim == 2:
                    c0 = mesh.edge_to_cells[:, 0]
                    le0 = mesh.edge_local_idx[:, 0]
                else:
                    # Pick one incident (cell, local_edge) per global 3D edge
                    c0 = np.empty(mesh.n_edges, dtype=np.int64)
                    le0 = np.empty(mesh.n_edges, dtype=np.int64)
                    n_le = mesh.ref_cell.n_edges
                    flat_e = mesh.cell_to_edges.ravel()
                    flat_c = np.repeat(np.arange(n_cells, dtype=np.int64), n_le)
                    flat_le = np.tile(np.arange(n_le, dtype=np.int64), n_cells)
                    c0[flat_e] = flat_c
                    le0[flat_e] = flat_le
                signs0 = mesh.cell_edge_signs[c0, le0]
                for le in range(mesh.ref_cell.n_edges):
                    mask_le = le0 == le
                    if not np.any(mask_le):
                        continue
                    for sgn in (1, -1):
                        mask = mask_le & (signs0 == sgn)
                        if not np.any(mask):
                            continue
                        c_sub = c0[mask]
                        e_sub = e_ids[mask]
                        s_vals = np.array(
                            [edge_fracs[d] if sgn > 0 else (1.0 - edge_fracs[d]) for d in range(k_e)], dtype=np.float64
                        )
                        ref_pts = mesh.ref_cell.edge_map(le, s_vals)
                        phys = self.geometry_map.evaluate(mesh, ref_pts, c_sub).phys_pts
                        for d in range(k_e):
                            self.dof_coords[e_dofs[e_sub, d]] = phys[:, d, :]

            c2e = mesh.cell_to_edges  # (N_c, n_le)
            signs = mesh.cell_edge_signs  # (N_c, n_le)
            d_pos = np.arange(k_e, dtype=np.int64)[None, None, :]
            if layout.edge_dof_flip_perm is not None:
                d_neg = np.asarray(layout.edge_dof_flip_perm, dtype=np.int64)[None, None, :]
            else:
                d_neg = d_pos[:, :, ::-1]
            local_offsets = np.where(signs[:, :, None] > 0, d_pos, d_neg)
            cell_e_dofs = (e_base + c2e[:, :, None] * k_e + local_offsets).reshape(n_cells, -1)
            ve_cols.append(cell_e_dofs)

        # 3. Face DOFs (3D)
        if k_f > 0 and dim == 3:
            n_faces = mesh.faces.shape[0]
            f_ids = np.arange(n_faces, dtype=np.int64)
            f_dofs = f_base + f_ids[:, None] * k_f + np.arange(k_f, dtype=np.int64)[None, :]
            self.face_dof_map = f_dofs
            p_el = self.element.degree
            face_lat = lagrange_tri_face_lattice(p_el) if k_f == max(0, (p_el - 1) * (p_el - 2) // 2) else ()
            if len(face_lat) == k_f and k_f > 0:
                fp = mesh.points[mesh.faces]  # (N_f, 3, 3)
                for d, dtype_name in enumerate(layout.face_dofs):
                    b0, b1, b2 = face_lat[d]
                    idx = f_dofs[:, d]
                    self.dof_types[idx] = dtype_name
                    self.dof_coords[idx] = (b0 * fp[:, 0] + b1 * fp[:, 1] + b2 * fp[:, 2]) / float(p_el)
                    self.dof_entity_kind[idx] = "face"
                    self.dof_entity_id[idx] = f_ids

                # Compute exact 6-way orientation permutation from local face vertices to canonical sorted global face
                lat_idx = {tup: pos for pos, tup in enumerate(face_lat)}
                n_lf = mesh.ref_cell.n_faces
                local_faces_arr = np.asarray(mesh.ref_cell.local_faces, dtype=np.int64)
                face_offsets = np.empty((n_cells, n_lf, k_f), dtype=np.int64)
                perm_cache: dict[tuple[int, int, int], np.ndarray] = {}
                for r0 in range(3):
                    for r1 in range(3):
                        for r2 in range(3):
                            if len({r0, r1, r2}) == 3:
                                perm_arr = np.empty(k_f, dtype=np.int64)
                                for d, (b0, b1, b2) in enumerate(face_lat):
                                    gb = [0, 0, 0]
                                    gb[r0], gb[r1], gb[r2] = b0, b1, b2
                                    perm_arr[d] = lat_idx[(gb[0], gb[1], gb[2])]
                                perm_cache[(r0, r1, r2)] = perm_arr

                for lf in range(n_lf):
                    lv = mesh.cells[:, local_faces_arr[lf]]  # (N_c, 3)
                    r0 = (lv[:, 0] > lv[:, 1]).astype(np.int64) + (lv[:, 0] > lv[:, 2]).astype(np.int64)
                    r1 = (lv[:, 1] > lv[:, 0]).astype(np.int64) + (lv[:, 1] > lv[:, 2]).astype(np.int64)
                    r2 = 3 - r0 - r1
                    for key, perm_arr in perm_cache.items():
                        mask = (r0 == key[0]) & (r1 == key[1]) & (r2 == key[2])
                        if np.any(mask):
                            face_offsets[mask, lf, :] = perm_arr[None, :]

                cell_f_dofs = (f_base + mesh.cell_to_faces[:, :, None] * k_f + face_offsets).reshape(n_cells, -1)

                if not self.geometry_map.is_affine:
                    fc0 = mesh.face_to_cells[:, 0]
                    flf0 = mesh.face_local_idx[:, 0]
                    xi_eta_face = np.array(
                        [[b1 / float(p_el), b2 / float(p_el)] for _, b1, b2 in face_lat], dtype=np.float64
                    )
                    for lf in range(n_lf):
                        mask = flf0 == lf
                        if not np.any(mask):
                            continue
                        c_sub = fc0[mask]
                        f_sub = f_ids[mask]
                        ref_pts = mesh.ref_cell.face_map(lf, xi_eta_face)
                        phys = self.geometry_map.evaluate(mesh, ref_pts, c_sub).phys_pts  # (N_sub, k_f, 3)
                        offs = face_offsets[c_sub, lf, :]  # (N_sub, k_f)
                        for d in range(k_f):
                            self.dof_coords[f_dofs[f_sub, offs[:, d]]] = phys[:, d, :]
            else:
                f_centroids = mesh.points[mesh.faces].mean(axis=1)
                for d, dtype_name in enumerate(layout.face_dofs):
                    idx = f_dofs[:, d]
                    self.dof_types[idx] = dtype_name
                    self.dof_coords[idx] = f_centroids
                    self.dof_entity_kind[idx] = "face"
                    self.dof_entity_id[idx] = f_ids
                cell_f_dofs = (f_base + mesh.cell_to_faces[:, :, None] * k_f + np.arange(k_f)[None, None, :]).reshape(
                    n_cells, -1
                )
            ve_cols.append(cell_f_dofs)

        ve_cell_dofs = np.concatenate(ve_cols, axis=1) if ve_cols else np.zeros((n_cells, 0), dtype=np.int64)

        # 4. Cell DOFs + CellGroup construction
        self._cell_to_group = np.zeros((n_cells, 2), dtype=np.int64)
        self._cell_to_group[:, 1] = np.arange(n_cells, dtype=np.int64)

        def _assign_group_cell_dofs(offset: int, c_ids: np.ndarray, grp_layout) -> np.ndarray:
            k_grp = len(grp_layout.cell_dofs)
            if k_grp == 0:
                return ve_cell_dofs[c_ids]
            if grp_layout.cell_dof_ref_coords is not None:
                ref_c = np.asarray(grp_layout.cell_dof_ref_coords, dtype=np.float64)
                c_phys = self.geometry_map.evaluate(mesh, ref_c, c_ids).phys_pts
            elif (not self.geometry_map.is_affine) and (k_grp == 1):
                c_ref = mesh.ref_cell.vertices.mean(axis=0, keepdims=True)
                c_phys = self.geometry_map.evaluate(mesh, c_ref, c_ids).phys_pts
            else:
                centroids = mesh.points[mesh.cells[c_ids]].mean(axis=1)
                c_phys = np.broadcast_to(centroids[:, None, :], (len(c_ids), k_grp, dim))
            local_idx = np.arange(len(c_ids), dtype=np.int64)
            for d, dtype_name in enumerate(grp_layout.cell_dofs):
                idx = offset + local_idx * k_grp + d
                self.dof_types[idx] = dtype_name
                self.dof_coords[idx] = c_phys[:, d, :]
                self.dof_entity_kind[idx] = "cell"
                self.dof_entity_id[idx] = c_ids
            cell_c_dofs = offset + local_idx[:, None] * k_grp + np.arange(k_grp, dtype=np.int64)[None, :]
            return np.concatenate([ve_cell_dofs[c_ids], cell_c_dofs], axis=1)

        if is_mixed_curved:
            assert curved_ids is not None and straight_ids is not None and companion is not None
            curved_dofs = _assign_group_cell_dofs(c_base, curved_ids, layout)
            straight_offset = c_base + len(curved_ids) * k_c
            straight_dofs = _assign_group_cell_dofs(straight_offset, straight_ids, companion.dof_layout)
            grp_straight = CellGroup(
                cell_ids=straight_ids,
                element=companion,
                cell_dofs=straight_dofs,
                is_affine=(mesh.cell_type != "quad"),
                default_quad_order=companion.default_quad_order,
            )
            grp_curved = CellGroup(
                cell_ids=curved_ids,
                element=self.element,
                cell_dofs=curved_dofs,
                is_affine=False,
                default_quad_order=self.element.default_quad_order,
            )
            self.is_mixed = True
            self.cell_dofs = None
            self._cell_groups = [grp_straight, grp_curved]
            self._cell_to_group[straight_ids, 0] = 0
            self._cell_to_group[straight_ids, 1] = np.arange(len(straight_ids), dtype=np.int64)
            self._cell_to_group[curved_ids, 0] = 1
            self._cell_to_group[curved_ids, 1] = np.arange(len(curved_ids), dtype=np.int64)
        else:
            c_ids = np.arange(n_cells, dtype=np.int64)
            self.cell_dofs = _assign_group_cell_dofs(c_base, c_ids, layout)
            self.is_mixed = False
            self._cell_groups = [
                CellGroup(
                    cell_ids=c_ids,
                    element=self.element,
                    cell_dofs=self.cell_dofs,
                    is_affine=self.geometry_map.is_affine,
                    default_quad_order=self.element.default_quad_order,
                )
            ]

    def cell_groups(self) -> list[CellGroup]:
        """Return list of CellGroup objects partitioning mesh cells."""
        return self._cell_groups

    def cell_group_for(self, cell_id: int) -> tuple[CellGroup, int]:
        """Return `(CellGroup, local_row_index)` containing `cell_id`."""
        gi, loc = self._cell_to_group[int(cell_id)]
        return self._cell_groups[int(gi)], int(loc)

    def cell_dofs_of(self, cell_id: int) -> np.ndarray:
        """Return 1D global DOF array for `cell_id` (works for both uniform and mixed spaces)."""
        grp, loc = self.cell_group_for(cell_id)
        return grp.cell_dofs[loc]

    def boundary_dofs(self, tag: str = "boundary", dof_types: tuple[str, ...] | list[str] | None = None) -> np.ndarray:
        """Return sorted global DOF indices lying on boundary facets matching `tag`."""
        mesh = self.mesh
        if tag not in mesh.facet_tags:
            raise KeyError(f"Unknown boundary tag '{tag}'. Available: {list(mesh.facet_tags)}")
        f_mask = mesh.facet_tags[tag]
        dofs: list[np.ndarray] = []

        # Vertex DOFs on boundary facets
        if self.vertex_dof_map.shape[1] > 0:
            verts = mesh.boundary_vertices(tag)
            vd = self.vertex_dof_map[verts]
            vd = vd[vd >= 0]
            dofs.append(vd.ravel())

        # Edge DOFs on boundary edges (2D facets) or 3D edges touching boundary faces
        if self.edge_dof_map.shape[1] > 0:
            if mesh.dim == 2:
                ed = self.edge_dof_map[f_mask]
                dofs.append(ed.ravel())
            else:
                bnd_faces = mesh.faces[f_mask]
                bnd_pairs = np.sort(bnd_faces[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)
                # Match against mesh.edges
                e_view = (
                    np.ascontiguousarray(mesh.edges).view(np.dtype((np.void, mesh.edges.dtype.itemsize * 2))).ravel()
                )
                order = np.argsort(e_view)
                e_sorted = e_view[order]
                q_view = np.ascontiguousarray(bnd_pairs).view(e_view.dtype).ravel()
                pos = np.searchsorted(e_sorted, q_view)
                valid = (pos < len(e_sorted)) & (e_sorted[np.minimum(pos, len(e_sorted) - 1)] == q_view)
                e_ids = np.unique(order[pos[valid]])
                dofs.append(self.edge_dof_map[e_ids].ravel())

        # Face DOFs on 3D boundary faces
        if mesh.dim == 3 and self.face_dof_map.shape[1] > 0:
            fd = self.face_dof_map[f_mask]
            dofs.append(fd.ravel())

        if not dofs:
            return np.zeros(0, dtype=np.int64)
        all_dofs = np.unique(np.concatenate(dofs))
        if dof_types is not None:
            allowed = set(dof_types)
            mask = np.array([self.dof_types[d] in allowed for d in all_dofs], dtype=bool)
            all_dofs = all_dofs[mask]
        return all_dofs

    @staticmethod
    def _clamp_ref_point(cell_type: str, ref: np.ndarray) -> np.ndarray:
        if cell_type == "quad":
            return np.clip(ref, 0.0, 1.0).astype(np.float64)
        out = np.maximum(0.0, ref).astype(np.float64)
        s = float(np.sum(out))
        if s > 1.0:
            out /= s
        return out

    def locate_point(self, point: np.ndarray | list | tuple, tol: float = 1e-9) -> list[tuple[int, np.ndarray]]:
        """Return all `(cell_id, ref_pt)` pairs containing physical `point` within `tol`."""
        mesh = self.mesh
        x_pt = np.asarray(point, dtype=np.float64).ravel()
        if len(x_pt) != mesh.dim:
            raise ValueError(f"Expected a {mesh.dim}D point, got shape {np.asarray(point).shape}.")

        matches: list[tuple[int, np.ndarray]] = []
        if mesh.cell_type == "triangle" and self.geometry_map.is_affine:
            X = mesh.points[mesh.cells]
            e1 = X[:, 1] - X[:, 0]
            e2 = X[:, 2] - X[:, 0]
            rhs = x_pt[None, :] - X[:, 0]
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            xi = (rhs[:, 0] * e2[:, 1] - rhs[:, 1] * e2[:, 0]) / det
            eta = (e1[:, 0] * rhs[:, 1] - e1[:, 1] * rhs[:, 0]) / det
            l0 = 1.0 - xi - eta
            inside = np.where((xi >= -tol) & (eta >= -tol) & (l0 >= -tol))[0]
            for cid in inside:
                ref = self._clamp_ref_point("triangle", np.array([xi[cid], eta[cid]], dtype=np.float64))
                matches.append((int(cid), ref))
            return matches

        if mesh.cell_type == "tetra" and self.geometry_map.is_affine:
            X = mesh.points[mesh.cells]
            J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=-1)
            ref_all = np.linalg.solve(J, (x_pt[None, :] - X[:, 0])[..., None])[..., 0]
            l0 = 1.0 - np.sum(ref_all, axis=1)
            inside = np.where(
                (ref_all[:, 0] >= -tol) & (ref_all[:, 1] >= -tol) & (ref_all[:, 2] >= -tol) & (l0 >= -tol)
            )[0]
            for cid in inside:
                matches.append((int(cid), self._clamp_ref_point("tetra", ref_all[cid])))
            return matches

        if mesh.cell_type == "quad" and isinstance(self.geometry_map, FVSDiagonalMap):
            X = mesh.points[mesh.cells]  # (N_c, 4, 2)
            O, _, _ = quad_diagonal_intersections(mesh.points, mesh.cells)
            ref_verts = mesh.ref_cell.vertices
            ref_center = np.array([0.5, 0.5], dtype=np.float64)
            found_cells: set[int] = set()
            for m in range(4):
                va = X[:, m]
                vb = X[:, (m + 1) % 4]
                e1 = vb - va
                e2 = O - va
                rhs = x_pt[None, :] - va
                det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                l1 = (rhs[:, 0] * e2[:, 1] - rhs[:, 1] * e2[:, 0]) / det
                l2 = (e1[:, 0] * rhs[:, 1] - e1[:, 1] * rhs[:, 0]) / det
                l0 = 1.0 - l1 - l2
                inside = np.where((l0 >= -tol) & (l1 >= -tol) & (l2 >= -tol))[0]
                for cid in inside:
                    cid_i = int(cid)
                    if cid_i in found_cells:
                        continue
                    found_cells.add(cid_i)
                    ref = l0[cid] * ref_verts[m] + l1[cid] * ref_verts[(m + 1) % 4] + l2[cid] * ref_center
                    matches.append((cid_i, self._clamp_ref_point("quad", ref)))
            return matches

        if mesh.geo_cells is not None:
            ctrl = mesh.points[mesh.geo_cells]
        elif (not self.geometry_map.is_affine) and (mesh.cell_type == "triangle"):
            sample_ref = np.array(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.0]], dtype=np.float64
            )
            ctrl = self.geometry_map.evaluate(mesh, sample_ref).phys_pts
        else:
            ctrl = mesh.points[mesh.cells]
        bb_min = ctrl.min(axis=1)
        bb_max = ctrl.max(axis=1)
        diag = np.linalg.norm(bb_max - bb_min, axis=1)
        pad = np.maximum(max(1e-4, 10.0 * tol), 0.15 * diag)
        cand_mask = np.all((x_pt[None, :] >= bb_min - pad[:, None]) & (x_pt[None, :] <= bb_max + pad[:, None]), axis=1)
        cand_ids = np.where(cand_mask)[0]

        ref_init = (
            np.array([0.5, 0.5], dtype=np.float64)
            if mesh.cell_type == "quad"
            else (
                np.array([0.25, 0.25, 0.25], dtype=np.float64)
                if mesh.cell_type == "tetra"
                else np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
            )
        )
        phys_tol = max(1e-7, 10.0 * tol)
        for cid in cand_ids:
            ref = ref_init.copy()
            c_arr = np.array([cid], dtype=np.int64)
            ok = True
            for _ in range(15):
                geom = self.geometry_map.evaluate(mesh, ref[None, :], c_arr)
                res = x_pt - geom.phys_pts[0, 0]
                if float(np.linalg.norm(res)) < 1e-13:
                    break
                try:
                    step = np.linalg.solve(geom.J[0, 0], res)
                except np.linalg.LinAlgError:
                    ok = False
                    break
                ref = ref + step
                if not np.all(np.isfinite(ref)) or float(np.linalg.norm(ref)) > 10.0:
                    ok = False
                    break
            if not ok:
                continue
            geom = self.geometry_map.evaluate(mesh, ref[None, :], c_arr)
            if float(np.linalg.norm(x_pt - geom.phys_pts[0, 0])) > phys_tol:
                continue
            if mesh.cell_type == "quad":
                is_in = (-tol <= ref[0] <= 1.0 + tol) and (-tol <= ref[1] <= 1.0 + tol)
            elif mesh.cell_type == "tetra":
                is_in = (ref[0] >= -tol) and (ref[1] >= -tol) and (ref[2] >= -tol) and (1.0 - np.sum(ref) >= -tol)
            else:
                is_in = (ref[0] >= -tol) and (ref[1] >= -tol) and (1.0 - ref[0] - ref[1] >= -tol)
            if is_in:
                matches.append((int(cid), self._clamp_ref_point(mesh.cell_type, ref)))
        return matches
