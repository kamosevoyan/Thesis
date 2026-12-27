"""Shared boundary-facet quadrature and basis pushforward evaluator (2D & 3D, straight & curved)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fem.reference.quadrature import gauss_legendre_1d, recommended_quad_order, triangle_quadrature, validate_quad_order
from fem.transforms.geometry import AffineMap

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fem.elements.base import PhysicalBasis
    from fem.mesh.mesh import Mesh
    from fem.space.function_space import FunctionSpace
    from fem.transforms.geometry import GeometryData
    from fem.typing import FloatArray, IntArray


@dataclass
class BoundaryFacetBatch:
    """Evaluated basis, geometry, outward normals, and weights on boundary facets sharing a local facet index."""

    facet_ids: IntArray
    cell_ids: IntArray
    local_facet: int
    basis: PhysicalBasis
    geom: GeometryData
    weights_dS: FloatArray
    normals: FloatArray
    tangents: FloatArray | None
    h_facet: FloatArray
    cell_dofs: IntArray


def validate_exterior_facet_tag(mesh: Mesh, tag: str, context: str = "Boundary integral / weak BC") -> None:
    """Validate that `tag` exists on `mesh` and is not an interior-only (non-boundary) facet tag."""
    if tag not in mesh.facet_tags:
        raise KeyError(f"Unknown boundary tag '{tag}'. Available: {list(mesh.facet_tags)}")
    tag_mask = mesh.facet_tags[tag]
    if not np.any(tag_mask):
        return
    is_ext = mesh.is_boundary_edge if mesh.dim == 2 else mesh.is_boundary_face
    if not np.any(tag_mask & is_ext):
        kind_word = "edges" if mesh.dim == 2 else "faces"
        n_int = int(np.sum(tag_mask))
        raise ValueError(
            f"{context}: facet tag '{tag}' contains only interior (non-boundary) {kind_word} "
            f"({n_int} interior, 0 exterior boundary), so exterior boundary integrals / weak BCs "
            f"cannot be applied on it. For physical walls or obstacles (including DG/Nitsche/Neumann/"
            f"Robin/Absorbing BCs), cut them out of the domain with `obstacles=...` so their facets "
            f"are true exterior boundaries, or use `DGInterfaceJumpLinearForm` / `CurveSourceLinearForm` "
            f"for interior curves."
        )


def iter_boundary_facets(
    space: FunctionSpace, tag: str = "boundary", max_deriv: int = 0, quad_order: int | None = None
) -> Iterator[BoundaryFacetBatch]:
    """Yield vectorized BoundaryFacetBatch objects grouped by (CellGroup, local_facet) for `tag`."""
    mesh = space.mesh
    validate_exterior_facet_tag(mesh, tag, context="iter_boundary_facets")
    if max_deriv < 0 or max_deriv > 3:
        raise ValueError(f"iter_boundary_facets max_deriv must be in 0..3, got {max_deriv}.")
    if quad_order is not None:
        quad_order = validate_quad_order(quad_order, min_order=1, context="iter_boundary_facets")

    groups = space.cell_groups()
    aff_map = AffineMap()
    need_hess = max_deriv >= 2
    need_d3 = max_deriv >= 3

    if mesh.dim == 2:
        bnd_facets = np.where(mesh.facet_tags[tag] & mesh.is_boundary_edge)[0]
        if len(bnd_facets) == 0:
            return

        cp = mesh.edge_to_cells[bnd_facets, 0]
        lep = mesh.edge_local_idx[bnd_facets, 0]
        grp_idx = space._cell_to_group[cp, 0]
        grp_loc = space._cell_to_group[cp, 1]
        chord_normals = mesh.facet_outward_normals[bnd_facets]
        lengths = mesh.edge_lengths[bnd_facets]
        if mesh.cell_type == "triangle":
            h_all = mesh.triangle_inradii()[cp]
        else:
            # Normal thickness (Area / edge_length) ensures Nitsche coercivity on stretched quads
            h_all = mesh.cell_measures[cp] / lengths
        sub_map = (1, 2, 0)

        for gi, grp in enumerate(groups):
            g_mask = grp_idx == gi
            if not np.any(g_mask):
                continue
            el = grp.element
            if max_deriv > el.max_supported_deriv:
                raise ValueError(
                    f"iter_boundary_facets requested max_deriv={max_deriv}, but element '{el.name}' "
                    f"only supports up to max_supported_deriv={el.max_supported_deriv}."
                )
            gmap_grp = aff_map if grp.is_affine else space.geometry_map
            q_order_g = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    el,
                    required_deriv=max_deriv,
                    geometry_map=gmap_grp,
                    base_order=max(2 * el.degree + 4, grp.default_quad_order, 4),
                )
            )
            q1d = gauss_legendre_1d(q_order_g)
            if el.macro_mode in ("quad_grid_2", "quad_grid_3"):
                k_split = 2 if el.macro_mode == "quad_grid_2" else 3
                s = np.concatenate([(q1d.points[:, 0] + m) / k_split for m in range(k_split)])
                w1d = np.concatenate([q1d.weights / k_split for _ in range(k_split)])
                sub_s_ids = None
            elif el.macro_mode == "tri_ps12":
                # Each exterior PS-12 edge is split at s = 0.5 into two C2-smooth halves
                s = np.concatenate([0.5 * q1d.points[:, 0], 0.5 + 0.5 * q1d.points[:, 0]])
                w1d = np.concatenate([0.5 * q1d.weights, 0.5 * q1d.weights])
                sub_s_ids = (len(q1d.points), len(q1d.points))
            else:
                s = q1d.points[:, 0]
                w1d = q1d.weights
                sub_s_ids = None

            ps12_edge_subs = ((2, 3), (5, 4), (0, 1))
            for le in range(mesh.ref_cell.n_edges):
                mask = g_mask & (lep == le)
                if not np.any(mask):
                    continue
                f_sub = bnd_facets[mask]
                c_sub = cp[mask]
                loc_sub = grp_loc[mask]
                ref_s = mesh.ref_cell.edge_map(le, s)
                if el.macro_mode == "tri_ps12":
                    assert sub_s_ids is not None
                    s0, s1 = ps12_edge_subs[le]
                    sub_id = np.concatenate(
                        [np.full(sub_s_ids[0], s0, dtype=np.int64), np.full(sub_s_ids[1], s1, dtype=np.int64)]
                    )
                elif mesh.cell_type == "triangle" and el.is_macro:
                    sub_id = np.full(len(s), sub_map[le], dtype=np.int64)
                elif el.macro_mode == "quad_diag":
                    sub_id = np.full(len(s), le, dtype=np.int64)
                else:
                    sub_id = None
                geom = (
                    aff_map.evaluate(mesh, ref_s, c_sub)
                    if grp.is_affine
                    else space.geometry_map.evaluate(mesh, ref_s, c_sub, compute_hess=need_hess, compute_d3=need_d3)
                )

                if grp.is_affine:
                    ds_det = lengths[mask][:, None]
                    n_sub = np.broadcast_to(chord_normals[mask][:, None, :], (len(c_sub), len(s), 2)).copy()
                else:
                    a_v, b_v = mesh.ref_cell.local_edges[le]
                    dxi_ds = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
                    dx_ds = np.einsum("cqab,b->cqa", geom.J, dxi_ds)
                    ds_det = np.linalg.norm(dx_ds, axis=-1)
                    t_hat = dx_ds / ds_det[..., None]
                    n_cand = np.stack([t_hat[..., 1], -t_hat[..., 0]], axis=-1)
                    dot = np.sum(n_cand * chord_normals[mask][:, None, :], axis=-1, keepdims=True)
                    n_sub = np.where(dot >= 0.0, n_cand, -n_cand)

                t_sub = np.stack([-n_sub[..., 1], n_sub[..., 0]], axis=-1)
                tab = el.tabulate(ref_s, max_deriv=max_deriv, subcell_ids=sub_id)
                basis = el.pushforward(tab, geom, mesh, c_sub, is_affine=grp.is_affine, geometry_map=space.geometry_map)
                yield BoundaryFacetBatch(
                    facet_ids=f_sub,
                    cell_ids=c_sub,
                    local_facet=le,
                    basis=basis,
                    geom=geom,
                    weights_dS=ds_det * w1d[None, :],
                    normals=n_sub,
                    tangents=t_sub,
                    h_facet=h_all[mask],
                    cell_dofs=grp.cell_dofs[loc_sub],
                )
    else:
        bnd_facets = np.where(mesh.facet_tags[tag] & mesh.is_boundary_face)[0]
        if len(bnd_facets) == 0:
            return

        cp = mesh.face_to_cells[bnd_facets, 0]
        lfp = mesh.face_local_idx[bnd_facets, 0]
        grp_idx = space._cell_to_group[cp, 0]
        grp_loc = space._cell_to_group[cp, 1]
        face_areas = mesh.face_areas[bnd_facets]
        face_normals = mesh.facet_outward_normals[bnd_facets]
        h_all = 3.0 * mesh.cell_measures[cp] / face_areas

        for gi, grp in enumerate(groups):
            g_mask = grp_idx == gi
            if not np.any(g_mask):
                continue
            el = grp.element
            gmap_grp = aff_map if grp.is_affine else space.geometry_map
            q_order = (
                quad_order
                if quad_order is not None
                else recommended_quad_order(
                    el, required_deriv=max_deriv, geometry_map=gmap_grp, base_order=max(2 * el.degree + 2, 4)
                )
            )
            q2d = triangle_quadrature(q_order)

            for lf in range(mesh.ref_cell.n_faces):
                mask = g_mask & (lfp == lf)
                if not np.any(mask):
                    continue
                f_sub = bnd_facets[mask]
                c_sub = cp[mask]
                loc_sub = grp_loc[mask]
                ref_pts = mesh.ref_cell.face_map(lf, q2d.points)
                geom = (
                    aff_map.evaluate(mesh, ref_pts, c_sub)
                    if grp.is_affine
                    else space.geometry_map.evaluate(mesh, ref_pts, c_sub, compute_hess=need_hess, compute_d3=need_d3)
                )
                tab = el.tabulate(ref_pts, max_deriv=max_deriv)
                basis = el.pushforward(tab, geom, mesh, c_sub, is_affine=grp.is_affine, geometry_map=space.geometry_map)
                if grp.is_affine:
                    w_da = (2.0 * face_areas[mask][:, None]) * q2d.weights[None, :]
                    n_sub = np.broadcast_to(face_normals[mask][:, None, :], (len(c_sub), len(q2d.weights), 3)).copy()
                else:
                    a_v, b_v, c_v = mesh.ref_cell.local_faces[lf]
                    dxi_dr = mesh.ref_cell.vertices[b_v] - mesh.ref_cell.vertices[a_v]
                    dxi_ds = mesh.ref_cell.vertices[c_v] - mesh.ref_cell.vertices[a_v]
                    dx_dr = np.einsum("cqab,b->cqa", geom.J, dxi_dr)
                    dx_ds = np.einsum("cqab,b->cqa", geom.J, dxi_ds)
                    cross = np.cross(dx_dr, dx_ds)
                    da_det = np.linalg.norm(cross, axis=-1)
                    n_cand = cross / da_det[..., None]
                    dot = np.sum(n_cand * face_normals[mask][:, None, :], axis=-1, keepdims=True)
                    n_sub = np.where(dot >= 0.0, n_cand, -n_cand)
                    w_da = da_det * q2d.weights[None, :]
                yield BoundaryFacetBatch(
                    facet_ids=f_sub,
                    cell_ids=c_sub,
                    local_facet=lf,
                    basis=basis,
                    geom=geom,
                    weights_dS=w_da,
                    normals=n_sub,
                    tangents=None,
                    h_facet=h_all[mask],
                    cell_dofs=grp.cell_dofs[loc_sub],
                )
