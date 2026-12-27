"""Structured NumPy mesh generators, safe Gmsh builders, and triangle adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fem.mesh.mesh import Mesh

if TYPE_CHECKING:
    from collections.abc import Callable

    from fem.typing import EmbedCurveSpec, FloatArray, IntArray, ObstacleSpec, ToQuadsMode, TransfiniteArrangement

GMSH_MAX_ORDER: int = 10


def _validate_gmsh_order(order: int) -> int:
    """Validate that geometric mesh `order` is an integer supported by Gmsh (`1..10`)."""
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise TypeError(f"Gmsh mesh `order` must be an integer in 1..{GMSH_MAX_ORDER}, got {type(order).__name__}.")
    ord_i = int(order)
    if ord_i < 1 or ord_i > GMSH_MAX_ORDER:
        raise ValueError(f"Gmsh supports geometric element orders 1..{GMSH_MAX_ORDER}, got order={ord_i}.")
    return ord_i


def _generate_gmsh_2d_mesh(gmsh: Any, recombine: bool) -> None:
    """Generate a 2D Gmsh mesh, falling back to all-quad subdivision if Blossom full-quad cannot bisect a 1D curve."""
    if not recombine:
        gmsh.model.mesh.generate(2)
        return
    try:
        gmsh.model.mesh.generate(2)
    except Exception as exc:
        if "cannot be divided by 2" not in str(exc):
            raise
        gmsh.model.mesh.clear()
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
        gmsh.model.mesh.generate(2)


def _apply_gmsh_high_order(gmsh: Any, order: int, cell_type: str) -> None:
    """Elevate an active Gmsh mesh to geometric `order > 1` with fast high-order curving optimization."""
    if order <= 1:
        return
    gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
    gmsh.model.mesh.setOrder(order)
    use_full_opt = (
        (cell_type == "triangle" and order <= 5)
        or (cell_type == "quad" and order <= 4)
        or (cell_type == "tetra" and order <= 2)
    )
    gmsh.model.mesh.optimize("HighOrder" if use_full_opt else "HighOrderFastCurving")


def _gmsh_to_canonical_perm(gmsh: Any, cell_type: str, order: int) -> tuple[int, int, IntArray]:
    """Return `(gmsh_etype, n_nodes, perm)` mapping Gmsh node ordering to canonical Lagrange ordering."""
    from fem.elements.lagrange import lagrange_reference_nodes

    fam_map = {"triangle": "Triangle", "quad": "Quadrangle", "tetra": "Tetrahedron"}
    if cell_type not in fam_map:
        raise ValueError(f"Unsupported Gmsh cell_type '{cell_type}'.")
    etype = int(gmsh.model.mesh.getElementType(fam_map[cell_type], order))
    _, dim, _, n_nodes, coords, _ = gmsh.model.mesh.getElementProperties(etype)
    gmsh_pts = np.asarray(coords, dtype=np.float64).reshape(int(n_nodes), int(dim))
    if cell_type == "quad":
        gmsh_pts = 0.5 * (gmsh_pts + 1.0)

    gmsh_key_to_idx: dict[tuple[int, ...], int] = {}
    for idx, pt in enumerate(gmsh_pts):
        key = tuple(int(round(float(v) * order)) for v in pt)
        gmsh_key_to_idx[key] = idx

    canon_pts = lagrange_reference_nodes(cell_type, order)
    perm = np.empty(len(canon_pts), dtype=np.int64)
    for c_idx, pt in enumerate(canon_pts):
        key = tuple(int(round(float(v) * order)) for v in pt)
        if key not in gmsh_key_to_idx:
            raise RuntimeError(
                f"Failed to match canonical {cell_type} order-{order} node {key} against Gmsh etype {etype}."
            )
        perm[c_idx] = gmsh_key_to_idx[key]
    return etype, int(n_nodes), perm


def structured_rectangle_tri(
    nx: int,
    ny: int,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
    to_quads: bool = False,
) -> Mesh:
    """Create a structured triangular mesh on [x0, x1] x [y0, y1] (optionally transformed into quads)."""
    x = np.linspace(x_bounds[0], x_bounds[1], nx + 1)
    y = np.linspace(y_bounds[0], y_bounds[1], ny + 1)
    X, Y = np.meshgrid(x, y, indexing="xy")
    points = np.stack([X.ravel(), Y.ravel()], axis=1)

    stride = nx + 1
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.int64), np.arange(nx, dtype=np.int64), indexing="ij")
    v00 = (jj * stride + ii).ravel()
    v10 = v00 + 1
    v01 = v00 + stride
    v11 = v01 + 1

    # Alternating diagonal (Union-Jack-like / symmetric) or consistent CCW split:
    t1 = np.stack([v00, v10, v11], axis=1)
    t2 = np.stack([v00, v11, v01], axis=1)
    cells = np.concatenate([t1, t2], axis=0)

    bnd = _rect_boundary_edges(nx, ny, stride)
    mesh = Mesh(points=points, cells=cells, cell_type="triangle", boundary_facets=bnd)
    return mesh.to_quads() if to_quads else mesh


def structured_rectangle_quad(
    nx: int, ny: int, x_bounds: tuple[float, float] = (0.0, 1.0), y_bounds: tuple[float, float] = (0.0, 1.0)
) -> Mesh:
    """Create a structured quadrilateral mesh on [x0, x1] x [y0, y1]."""
    x = np.linspace(x_bounds[0], x_bounds[1], nx + 1)
    y = np.linspace(y_bounds[0], y_bounds[1], ny + 1)
    X, Y = np.meshgrid(x, y, indexing="xy")
    points = np.stack([X.ravel(), Y.ravel()], axis=1)

    stride = nx + 1
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.int64), np.arange(nx, dtype=np.int64), indexing="ij")
    v00 = (jj * stride + ii).ravel()
    v10 = v00 + 1
    v11 = v00 + stride + 1
    v01 = v00 + stride
    cells = np.stack([v00, v10, v11, v01], axis=1)

    bnd = _rect_boundary_edges(nx, ny, stride)
    return Mesh(points=points, cells=cells, cell_type="quad", boundary_facets=bnd)


def _rect_boundary_edges(nx: int, ny: int, stride: int) -> dict[str, IntArray]:
    ix = np.arange(nx, dtype=np.int64)
    iy = np.arange(ny, dtype=np.int64)
    bottom = np.stack([ix, ix + 1], axis=1)
    top = np.stack([ny * stride + ix, ny * stride + ix + 1], axis=1)
    left = np.stack([iy * stride, (iy + 1) * stride], axis=1)
    right = np.stack([iy * stride + nx, (iy + 1) * stride + nx], axis=1)
    return {"bottom": bottom, "right": right, "top": top, "left": left}


def structured_box_tet(
    nx: int,
    ny: int,
    nz: int,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
    z_bounds: tuple[float, float] = (0.0, 1.0),
) -> Mesh:
    """Create a structured tetrahedral mesh (6 Kuhn tets per hexahedron) on a 3D box."""
    x = np.linspace(x_bounds[0], x_bounds[1], nx + 1)
    y = np.linspace(y_bounds[0], y_bounds[1], ny + 1)
    z = np.linspace(z_bounds[0], z_bounds[1], nz + 1)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    sy = nz + 1
    sx = (ny + 1) * (nz + 1)

    def idx(i: int | IntArray, j: int | IntArray, k: int | IntArray) -> IntArray:
        return np.asarray(i * sx + j * sy + k, dtype=np.int64)

    ii_grid, jj_grid, kk_grid = np.meshgrid(
        np.arange(nx, dtype=np.int64), np.arange(ny, dtype=np.int64), np.arange(nz, dtype=np.int64), indexing="ij"
    )
    ii, jj, kk = ii_grid.ravel(), jj_grid.ravel(), kk_grid.ravel()

    v000 = idx(ii, jj, kk)
    v100 = idx(ii + 1, jj, kk)
    v010 = idx(ii, jj + 1, kk)
    v110 = idx(ii + 1, jj + 1, kk)
    v001 = idx(ii, jj, kk + 1)
    v101 = idx(ii + 1, jj, kk + 1)
    v011 = idx(ii, jj + 1, kk + 1)
    v111 = idx(ii + 1, jj + 1, kk + 1)

    # 6 Kuhn tetrahedra sharing main diagonal (v000, v111)
    tets = [
        np.stack([v000, v100, v110, v111], axis=1),
        np.stack([v000, v110, v010, v111], axis=1),
        np.stack([v000, v010, v011, v111], axis=1),
        np.stack([v000, v011, v001, v111], axis=1),
        np.stack([v000, v001, v101, v111], axis=1),
        np.stack([v000, v101, v100, v111], axis=1),
    ]
    cells = np.concatenate(tets, axis=0)

    def quad_face_tris(a: IntArray, b: IntArray, c: IntArray, d: IntArray) -> IntArray:
        return np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)], axis=0)

    # Face boundary tags
    jy_grid, kz_grid = np.meshgrid(np.arange(ny, dtype=np.int64), np.arange(nz, dtype=np.int64), indexing="ij")
    jy, kz = jy_grid.ravel(), kz_grid.ravel()
    f_x0 = quad_face_tris(idx(0, jy, kz), idx(0, jy + 1, kz), idx(0, jy + 1, kz + 1), idx(0, jy, kz + 1))
    f_x1 = quad_face_tris(idx(nx, jy, kz), idx(nx, jy + 1, kz), idx(nx, jy + 1, kz + 1), idx(nx, jy, kz + 1))

    ix_grid, kz2_grid = np.meshgrid(np.arange(nx, dtype=np.int64), np.arange(nz, dtype=np.int64), indexing="ij")
    ix, kz2 = ix_grid.ravel(), kz2_grid.ravel()
    f_y0 = quad_face_tris(idx(ix, 0, kz2), idx(ix + 1, 0, kz2), idx(ix + 1, 0, kz2 + 1), idx(ix, 0, kz2 + 1))
    f_y1 = quad_face_tris(idx(ix, ny, kz2), idx(ix + 1, ny, kz2), idx(ix + 1, ny, kz2 + 1), idx(ix, ny, kz2 + 1))

    ix2_grid, jy2_grid = np.meshgrid(np.arange(nx, dtype=np.int64), np.arange(ny, dtype=np.int64), indexing="ij")
    ix2, jy2 = ix2_grid.ravel(), jy2_grid.ravel()
    f_z0 = quad_face_tris(idx(ix2, jy2, 0), idx(ix2 + 1, jy2, 0), idx(ix2 + 1, jy2 + 1, 0), idx(ix2, jy2 + 1, 0))
    f_z1 = quad_face_tris(idx(ix2, jy2, nz), idx(ix2 + 1, jy2, nz), idx(ix2 + 1, jy2 + 1, nz), idx(ix2, jy2 + 1, nz))

    return Mesh(
        points=points,
        cells=cells,
        cell_type="tetra",
        boundary_facets={"x0": f_x0, "x1": f_x1, "y0": f_y0, "y1": f_y1, "z0": f_z0, "z1": f_z1},
    )


def _extract_gmsh_2d_mesh(
    physical_curve_groups: dict[str, int], surface_group: int, order: int = 1, recombine: bool = False
) -> Mesh:
    """Safely extract 2D Mesh (orders 1..10, triangles or quads) from active Gmsh model."""
    import gmsh

    order = _validate_gmsh_order(order)
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords_all = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)[:, :2]
    tag_to_global = {int(t): i for i, t in enumerate(node_tags)}

    element_types, _, element_node_tags = gmsh.model.mesh.getElements(dim=2)
    cell_type = "quad" if recombine else "triangle"
    n_primary = 4 if recombine else 3
    target_etype, n_nodes, perm = _gmsh_to_canonical_perm(gmsh, cell_type, order)

    if target_etype not in element_types:
        raise RuntimeError(
            f"Expected Gmsh {cell_type} elements (etype {target_etype}, order={order}), got {list(element_types)}."
        )
    raw = next(nodes for et, nodes in zip(element_types, element_node_tags) if int(et) == target_etype)
    raw = np.asarray([tag_to_global[int(t)] for t in raw], dtype=np.int64).reshape(-1, n_nodes)
    cells = raw[:, :n_primary].copy()
    geo_cells = raw[:, perm].copy() if order > 1 else None

    # Compact point array so unused points (e.g., circle center geo point) are removed cleanly
    used_indices = np.unique(geo_cells if geo_cells is not None else cells)
    old_to_new = np.full(coords_all.shape[0], -1, dtype=np.int64)
    old_to_new[used_indices] = np.arange(len(used_indices), dtype=np.int64)
    points = coords_all[used_indices]
    cells = old_to_new[cells]
    if geo_cells is not None:
        geo_cells = old_to_new[geo_cells]

    # Extract 1D boundary line facets per physical group using primary vertex endpoints (works for all orders 1..10)
    boundary_facets: dict[str, IntArray] = {}
    for name, pg_tag in physical_curve_groups.items():
        entities = gmsh.model.getEntitiesForPhysicalGroup(dim=1, tag=pg_tag)
        segs = []
        for ent in entities:
            etypes, _, enodes = gmsh.model.mesh.getElements(dim=1, tag=ent)
            for et, nodes in zip(etypes, enodes):
                _, d_e, _, stride, _, n_prim_e = gmsh.model.mesh.getElementProperties(int(et))
                if int(d_e) != 1 or int(n_prim_e) != 2:
                    continue
                arr = np.asarray([tag_to_global[int(t)] for t in nodes], dtype=np.int64).reshape(-1, int(stride))
                segs.append(old_to_new[arr[:, :2]])
        boundary_facets[name] = np.concatenate(segs, axis=0) if segs else np.zeros((0, 2), dtype=np.int64)

    return Mesh(
        points=points,
        cells=cells,
        cell_type=cell_type,
        boundary_facets=boundary_facets,
        geo_cells=geo_cells,
        geo_order=order,
    )


def _extract_gmsh_3d_mesh(bnd_face_entities: dict[str, list[int]], order: int = 1) -> Mesh:
    """Safely extract 3D tetrahedral Mesh (orders 1..10) from active Gmsh model."""
    import gmsh

    order = _validate_gmsh_order(order)
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords_all = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
    tag_to_global = {int(t): i for i, t in enumerate(node_tags)}

    etypes3, _, enodes3 = gmsh.model.mesh.getElements(dim=3)
    target_etype, n_nodes, perm = _gmsh_to_canonical_perm(gmsh, "tetra", order)
    if target_etype not in etypes3:
        raise RuntimeError(f"Expected Gmsh tetra elements (etype {target_etype}, order={order}), got {list(etypes3)}.")
    raw = next(nodes for et, nodes in zip(etypes3, enodes3) if int(et) == target_etype)
    raw = np.asarray([tag_to_global[int(t)] for t in raw], dtype=np.int64).reshape(-1, n_nodes)
    cells = raw[:, :4].copy()
    geo_cells = raw[:, perm].copy() if order > 1 else None

    used_indices = np.unique(geo_cells if geo_cells is not None else cells)
    old_to_new = np.full(coords_all.shape[0], -1, dtype=np.int64)
    old_to_new[used_indices] = np.arange(len(used_indices), dtype=np.int64)
    points = coords_all[used_indices]
    cells = old_to_new[cells]
    if geo_cells is not None:
        geo_cells = old_to_new[geo_cells]

    boundary_facets: dict[str, IntArray] = {}
    for name, surf_tags in bnd_face_entities.items():
        faces = []
        for s_tag in surf_tags:
            etypes2, _, enodes2 = gmsh.model.mesh.getElements(dim=2, tag=s_tag)
            for et, nodes in zip(etypes2, enodes2):
                _, d_f, _, stride, _, n_prim_f = gmsh.model.mesh.getElementProperties(int(et))
                if int(d_f) != 2 or int(n_prim_f) != 3:
                    continue
                arr = np.asarray([tag_to_global[int(t)] for t in nodes], dtype=np.int64).reshape(-1, int(stride))
                faces.append(old_to_new[arr[:, :3]])
        boundary_facets[name] = np.concatenate(faces, axis=0) if faces else np.zeros((0, 3), dtype=np.int64)

    return Mesh(
        points=points,
        cells=cells,
        cell_type="tetra",
        boundary_facets=boundary_facets,
        geo_cells=geo_cells,
        geo_order=order,
    )


def _dedup_embed_points(
    embed_points: Sequence[tuple[float, float, float]] | None, tol: float = 1e-11
) -> list[tuple[float, float, float]]:
    """Deduplicate (x, y, h_loc) entries keeping the tightest local mesh size."""
    if not embed_points:
        return []
    merged: list[tuple[float, float, float]] = []
    for raw in embed_points:
        px, py, h_loc = float(raw[0]), float(raw[1]), float(raw[2])
        if h_loc <= 0.0:
            raise ValueError(f"Embedded point mesh size h_loc must be > 0, got {h_loc}.")
        for idx, (ex, ey, eh) in enumerate(merged):
            if np.hypot(px - ex, py - ey) <= tol:
                merged[idx] = (ex, ey, min(eh, h_loc))
                break
        else:
            merged.append((px, py, h_loc))
    return merged


def _build_conic_gmsh_surface(
    gmsh: Any,
    xc: float,
    yc: float,
    rx: float,
    ry: float,
    mesh_size: float,
    embed_points: Sequence[tuple[float, float, float]] | None,
) -> tuple[int, list[list[int]], list[int], dict[int, float]]:
    """Build conic (circle/ellipse) Gmsh plane surface handling interior, vertex, and boundary embeds."""
    scale = max(float(rx), float(ry), 1.0)
    is_circle = abs(rx - ry) <= 1e-13 * scale
    c_size = float(mesh_size)
    corner_sizes = [float(mesh_size)] * 4
    quad_splits: list[list[tuple[float, float, float, float]]] = [[] for _ in range(4)]
    interior_coords: list[tuple[float, float, float]] = []
    embed_center = False

    for px, py, h_loc in _dedup_embed_points(embed_points, tol=1e-11 * scale):
        dx = px - xc
        dy = py - yc
        if np.hypot(dx, dy) <= 1e-11 * scale:
            c_size = min(c_size, h_loc)
            embed_center = True
            continue
        rn = float(np.hypot(dx / rx, dy / ry))
        if rn > 1.0 + 1e-8:
            raise ValueError(f"Embedded point ({px}, {py}) lies outside conic boundary (r_norm={rn:.6f} > 1).")
        if abs(rn - 1.0) <= 1e-8:
            theta = float(np.arctan2(dy / ry, dx / rx) % (2.0 * np.pi))
            if abs(theta - 2.0 * np.pi) <= 1e-9:
                theta = 0.0
            q_near = int(np.round(theta / (0.5 * np.pi))) % 4
            ang_diff = abs(((theta - q_near * 0.5 * np.pi + np.pi) % (2.0 * np.pi)) - np.pi)
            if ang_diff <= 1e-9:
                corner_sizes[q_near] = min(corner_sizes[q_near], h_loc)
            else:
                q_arc = min(3, int(theta // (0.5 * np.pi)))
                quad_splits[q_arc].append(
                    (theta, float(xc + rx * np.cos(theta)), float(yc + ry * np.sin(theta)), h_loc)
                )
        else:
            interior_coords.append((px, py, h_loc))

    c = gmsh.model.geo.addPoint(xc, yc, 0.0, c_size)
    p_base = [
        gmsh.model.geo.addPoint(xc + rx, yc, 0.0, corner_sizes[0]),
        gmsh.model.geo.addPoint(xc, yc + ry, 0.0, corner_sizes[1]),
        gmsh.model.geo.addPoint(xc - rx, yc, 0.0, corner_sizes[2]),
        gmsh.model.geo.addPoint(xc, yc - ry, 0.0, corner_sizes[3]),
    ]
    size_overrides: dict[int, float] = {}
    if c_size != mesh_size:
        size_overrides[c] = c_size
    for q in range(4):
        if corner_sizes[q] != mesh_size:
            size_overrides[p_base[q]] = corner_sizes[q]

    maj_pt = p_base[0] if rx >= ry else p_base[1]
    arc_chains: list[list[int]] = []
    for q in range(4):
        pts_q = [p_base[q]]
        for _, bx, by, bh in sorted(quad_splits[q], key=lambda item: item[0]):
            bp = gmsh.model.geo.addPoint(bx, by, 0.0, bh)
            size_overrides[bp] = bh
            pts_q.append(bp)
        pts_q.append(p_base[(q + 1) % 4])
        chain: list[int] = []
        for a_pt, b_pt in zip(pts_q[:-1], pts_q[1:]):
            if is_circle:
                chain.append(gmsh.model.geo.addCircleArc(a_pt, c, b_pt))
            else:
                chain.append(gmsh.model.geo.addEllipseArc(a_pt, c, maj_pt, b_pt))
        arc_chains.append(chain)

    loop = gmsh.model.geo.addCurveLoop([crv for ch in arc_chains for crv in ch])
    plane = gmsh.model.geo.addPlaneSurface([loop])

    interior_tags: list[int] = [c] if embed_center else []
    for ix, iy, ih in interior_coords:
        ipt = gmsh.model.geo.addPoint(ix, iy, 0.0, ih)
        size_overrides[ipt] = ih
        interior_tags.append(ipt)

    return plane, arc_chains, interior_tags, size_overrides


def _finalize_gmsh_embeds(gmsh: Any, plane: int, interior_tags: list[int], size_overrides: dict[int, float]) -> None:
    """Apply post-synchronize point sizes and surface-embed strictly interior points."""
    for pt_tag, h_loc in size_overrides.items():
        gmsh.model.mesh.setSize([(0, pt_tag)], h_loc)
    if interior_tags:
        gmsh.model.mesh.embed(0, interior_tags, 2, plane)


def _is_real_scalar(val: Any) -> bool:
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool)


def _is_point_2d(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return obj.ndim == 1 and obj.shape == (2,) and np.issubdtype(obj.dtype, np.number) and obj.dtype != np.bool_
    if isinstance(obj, (list, tuple)) and len(obj) == 2:
        return _is_real_scalar(obj[0]) and _is_real_scalar(obj[1])
    return False


def _is_rect_bounds(obj: Any) -> bool:
    """Return True if `obj` is a pair of 2-element real intervals `((x0, x1), (y0, y1))`."""
    if isinstance(obj, np.ndarray):
        return False
    if isinstance(obj, (list, tuple)) and len(obj) == 2:
        return _is_point_2d(obj[0]) and _is_point_2d(obj[1])
    return False


def _is_polygon_points(obj: Any) -> bool:
    """Return True if `obj` is a `(k, 2)` array or sequence of `k >= 3` 2D points."""
    if isinstance(obj, np.ndarray):
        return (
            obj.ndim == 2
            and obj.shape[1] == 2
            and obj.shape[0] >= 3
            and np.issubdtype(obj.dtype, np.number)
            and obj.dtype != np.bool_
        )
    if isinstance(obj, (list, tuple)) and len(obj) >= 3:
        return all(_is_point_2d(el) for el in obj)
    return False


def _is_single_obstacle_geom(obj: Any) -> bool:
    from fem.transforms.curves import CircleBoundary, EllipseBoundary

    return isinstance(obj, (CircleBoundary, EllipseBoundary)) or _is_rect_bounds(obj) or _is_polygon_points(obj)


def _validate_obstacle_h(h_loc: Any) -> float | None:
    if h_loc is None:
        return None
    if not _is_real_scalar(h_loc):
        raise ValueError(f"Obstacle mesh size h_loc must be a positive real number, got {h_loc!r}.")
    hf = float(h_loc)
    if not np.isfinite(hf) or hf <= 0.0:
        raise ValueError(f"Obstacle mesh size h_loc must be > 0, got {hf}.")
    return hf


def _validate_obstacle_tag(tag: Any, reserved_tags: set[str]) -> str:
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(f"Obstacle tag must be a non-empty string, got {tag!r}.")
    if tag == "boundary" or tag in reserved_tags:
        blocked = sorted(reserved_tags | {"boundary"})
        raise ValueError(f"Obstacle tag '{tag}' conflicts with reserved/outer/embedded tags {blocked}.")
    return tag


def _parse_obstacle_geom(geom: Any) -> tuple[str, Any]:
    """Parse obstacle geometry into rect, circle, ellipse, or polygon `(kind, payload)`."""
    from fem.transforms.curves import CircleBoundary, EllipseBoundary

    if isinstance(geom, CircleBoundary):
        return "circle", (float(geom.center[0]), float(geom.center[1]), float(geom.radius))
    if isinstance(geom, EllipseBoundary):
        return "ellipse", (float(geom.center[0]), float(geom.center[1]), float(geom.rx), float(geom.ry))
    if _is_rect_bounds(geom):
        ox0, ox1 = float(geom[0][0]), float(geom[0][1])
        oy0, oy1 = float(geom[1][0]), float(geom[1][1])
        if not all(np.isfinite((ox0, ox1, oy0, oy1))):
            raise ValueError(f"Rectangle obstacle bounds contain NaN or Inf: {geom!r}.")
        if ox1 <= ox0 or oy1 <= oy0:
            raise ValueError(
                f"Rectangle obstacle bounds ((x0, x1), (y0, y1)) must satisfy x1 > x0 and y1 > y0, got {geom!r}."
            )
        return "rect", (ox0, ox1, oy0, oy1)

    try:
        arr = np.asarray(geom, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Obstacle geometry must be a rectangle `((x0, x1), (y0, y1))`, a (k, 2) polygon (k >= 3), "
            "`CircleBoundary`, or `EllipseBoundary`."
        ) from exc
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(
            "Obstacle geometry must be a rectangle `((x0, x1), (y0, y1))`, a (k, 2) polygon (k >= 3), "
            f"`CircleBoundary`, or `EllipseBoundary`; got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Polygon obstacle vertices contain NaN or Inf values.")
    scale = max(float(np.max(np.abs(arr))), 1.0)
    if float(np.hypot(*(arr[0] - arr[-1]))) <= 1e-12 * scale:
        arr = arr[:-1]
    if arr.shape[0] < 3:
        raise ValueError("Polygon obstacle must have at least 3 distinct vertices.")
    closed = np.vstack([arr, arr[:1]])
    seg_lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if np.any(seg_lens <= 1e-12 * scale):
        raise ValueError("Polygon obstacle contains a zero-length edge (duplicate consecutive vertices).")
    area2 = float(np.sum(closed[:-1, 0] * closed[1:, 1] - closed[1:, 0] * closed[:-1, 1]))
    if abs(area2) <= 1e-12 * (scale**2):
        raise ValueError("Polygon obstacle has zero area (collinear/degenerate vertices).")
    return "polygon", arr


def _normalize_obstacles(
    obstacles: ObstacleSpec | None, reserved_tags: set[str]
) -> list[tuple[str, str, Any, float | None]]:
    """Normalize `obstacles` into a list of `(tag, kind, payload, h_loc)` cut-out entries.

    Accepted forms:
    - ``None`` or empty container -> ``[]``
    - ``dict[str, spec]`` mapping boundary tag name to:
      - a single obstacle ``geom`` or ``(geom, h_loc)``
      - a list of obstacles ``[geom_1, geom_2, ...]`` (each optionally ``(geom_i, h_i)``)
      - ``([geom_1, geom_2, ...], h_loc)`` sharing one tag and default local mesh size
    - a single bare obstacle ``((x0, x1), (y0, y1))``, polygon ``[(x0, y0), ...]``,
      ``CircleBoundary``, ``EllipseBoundary``, or tuple ``(geom, h_loc)`` / ``(geom, tag)`` / ``(geom, h_loc, tag)``
    - a sequence of obstacles, each ``geom``, ``(geom, h_loc)``, ``(geom, tag)``, or ``(geom, h_loc, tag)``.
    """
    if obstacles is None:
        return []

    out: list[tuple[str, str, Any, float | None]] = []

    if isinstance(obstacles, Mapping):
        for raw_tag, spec in obstacles.items():
            tag = _validate_obstacle_tag(raw_tag, reserved_tags)
            if isinstance(spec, tuple) and len(spec) == 2 and (spec[1] is None or _is_real_scalar(spec[1])):
                geom_or_list, h_default = spec[0], _validate_obstacle_h(spec[1])
            else:
                geom_or_list, h_default = spec, None

            if _is_single_obstacle_geom(geom_or_list):
                kind, payload = _parse_obstacle_geom(geom_or_list)
                out.append((tag, kind, payload, h_default))
            elif isinstance(geom_or_list, Sequence) and not isinstance(geom_or_list, (str, bytes)):
                if len(geom_or_list) == 0:
                    raise ValueError(f"Obstacle list for tag '{tag}' must be non-empty.")
                for sub in geom_or_list:
                    sub_geom: Any
                    if isinstance(sub, tuple) and len(sub) == 2 and (sub[1] is None or _is_real_scalar(sub[1])):
                        sub_geom, sub_h = sub[0], _validate_obstacle_h(sub[1])
                    else:
                        sub_geom, sub_h = sub, h_default
                    kind, payload = _parse_obstacle_geom(sub_geom)
                    out.append((tag, kind, payload, sub_h))
            else:
                kind, payload = _parse_obstacle_geom(geom_or_list)
                out.append((tag, kind, payload, h_default))
        return out

    if isinstance(obstacles, np.ndarray):
        if obstacles.size == 0:
            return []
        kind, payload = _parse_obstacle_geom(obstacles)
        return [(_validate_obstacle_tag("obstacle_0", reserved_tags), kind, payload, None)]

    if _is_single_obstacle_geom(obstacles):
        kind, payload = _parse_obstacle_geom(obstacles)
        return [(_validate_obstacle_tag("obstacle_0", reserved_tags), kind, payload, None)]

    if not isinstance(obstacles, Sequence) or isinstance(obstacles, (str, bytes)):
        raise ValueError(f"Unsupported obstacles specification of type {type(obstacles).__name__}.")

    if len(obstacles) == 0:
        return []

    if (
        isinstance(obstacles, tuple)
        and len(obstacles) in (2, 3)
        and (isinstance(obstacles[1], str) or obstacles[1] is None or _is_real_scalar(obstacles[1]))
    ):
        items: Sequence[Any] = [obstacles]
    else:
        items = obstacles

    for idx, item in enumerate(items):
        default_tag = f"obstacle_{idx}"
        if isinstance(item, tuple) and len(item) == 3:
            geom, h_raw, tag_raw = item
            tag = _validate_obstacle_tag(tag_raw, reserved_tags)
            h_loc = _validate_obstacle_h(h_raw)
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and (isinstance(item[1], str) or item[1] is None or _is_real_scalar(item[1]))
        ):
            geom, second = item
            if isinstance(second, str):
                tag = _validate_obstacle_tag(second, reserved_tags)
                h_loc = None
            else:
                tag = _validate_obstacle_tag(default_tag, reserved_tags)
                h_loc = _validate_obstacle_h(second)
        else:
            geom = item
            tag = _validate_obstacle_tag(default_tag, reserved_tags)
            h_loc = None
        kind, payload = _parse_obstacle_geom(geom)
        out.append((tag, kind, payload, h_loc))
    return out


def _obstacle_bbox(kind: str, payload: Any) -> tuple[float, float, float, float]:
    if kind == "rect":
        ox0, ox1, oy0, oy1 = payload
        return ox0, ox1, oy0, oy1
    if kind == "circle":
        cx, cy, r = payload
        return cx - r, cx + r, cy - r, cy + r
    if kind == "ellipse":
        cx, cy, erx, ery = payload
        return cx - erx, cx + erx, cy - ery, cy + ery
    xs, ys = payload[:, 0], payload[:, 1]
    return float(np.min(xs)), float(np.max(xs)), float(np.min(ys)), float(np.max(ys))


def _points_on_obstacle_boundary(pts: FloatArray, kind: str, payload: Any, tol: float) -> bool:
    """Return True if every 2D sample point in `pts` lies on the boundary of the obstacle within `tol`."""
    x = pts[:, 0]
    y = pts[:, 1]
    if kind == "rect":
        ox0, ox1, oy0, oy1 = payload
        in_box = (x >= ox0 - tol) & (x <= ox1 + tol) & (y >= oy0 - tol) & (y <= oy1 + tol)
        d_edge = np.minimum(np.minimum(np.abs(x - ox0), np.abs(x - ox1)), np.minimum(np.abs(y - oy0), np.abs(y - oy1)))
        return bool(np.all(in_box & (d_edge <= tol)))
    if kind == "circle":
        cx, cy, r = payload
        return bool(np.all(np.abs(np.hypot(x - cx, y - cy) - r) <= tol))
    if kind == "ellipse":
        cx, cy, erx, ery = payload
        r_norm = np.hypot((x - cx) / erx, (y - cy) / ery)
        return bool(np.all(np.abs(r_norm - 1.0) * min(erx, ery) <= tol))

    # Polygon: minimum Euclidean distance to any edge segment
    verts = payload
    a = verts
    b = np.roll(verts, -1, axis=0)
    ab = b - a  # (k, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (k,)
    ap = pts[:, None, :] - a[None, :, :]  # (m, k, 2)
    t = np.clip(np.sum(ap * ab[None, :, :], axis=-1) / ab_len2[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(pts[:, None, :] - proj, axis=-1)  # (m, k)
    return bool(np.all(np.min(dists, axis=1) <= tol))


def _point_strictly_inside_obstacle(px: float, py: float, kind: str, payload: Any, tol: float) -> bool:
    """Return True if `(px, py)` lies strictly in the interior of the obstacle (not on its boundary)."""
    if kind == "rect":
        ox0, ox1, oy0, oy1 = payload
        return (px > ox0 + tol) and (px < ox1 - tol) and (py > oy0 + tol) and (py < oy1 - tol)
    if kind == "circle":
        cx, cy, r = payload
        return float(np.hypot(px - cx, py - cy)) < r - tol
    if kind == "ellipse":
        cx, cy, erx, ery = payload
        return float(np.hypot((px - cx) / erx, (py - cy) / ery)) < 1.0 - tol / max(min(erx, ery), 1e-12)
    if _points_on_obstacle_boundary(np.array([[px, py]], dtype=np.float64), kind, payload, tol):
        return False
    # Ray-casting point-in-polygon test
    verts = payload
    n = len(verts)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(verts[i, 0]), float(verts[i, 1])
        xj, yj = float(verts[j, 0]), float(verts[j, 1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _add_occ_obstacle_surface(gmsh: Any, kind: str, payload: Any) -> int:
    """Create a 2D OCC surface for a single obstacle and return its tag."""
    if kind == "rect":
        ox0, ox1, oy0, oy1 = payload
        return int(gmsh.model.occ.addRectangle(ox0, oy0, 0.0, ox1 - ox0, oy1 - oy0))
    if kind == "circle":
        cx, cy, r = payload
        return int(gmsh.model.occ.addDisk(cx, cy, 0.0, r, r))
    if kind == "ellipse":
        cx, cy, erx, ery = payload
        if erx >= ery:
            return int(gmsh.model.occ.addDisk(cx, cy, 0.0, erx, ery))
        crv = gmsh.model.occ.addEllipse(cx, cy, 0.0, ery, erx, zAxis=[0.0, 0.0, 1.0], xAxis=[0.0, 1.0, 0.0])
        loop = gmsh.model.occ.addCurveLoop([crv])
        return int(gmsh.model.occ.addPlaneSurface([loop]))
    verts = payload
    pts_v = [gmsh.model.occ.addPoint(float(x), float(y), 0.0) for x, y in verts]
    lines = [gmsh.model.occ.addLine(pts_v[k], pts_v[(k + 1) % len(pts_v)]) for k in range(len(pts_v))]
    loop = gmsh.model.occ.addCurveLoop(lines)
    return int(gmsh.model.occ.addPlaneSurface([loop]))


def _validate_curve_h(h_loc: Any) -> float | None:
    if h_loc is None:
        return None
    if not _is_real_scalar(h_loc):
        raise ValueError(f"Embedded curve mesh size h_loc must be a positive real number, got {h_loc!r}.")
    hf = float(h_loc)
    if not np.isfinite(hf) or hf <= 0.0:
        raise ValueError(f"Embedded curve mesh size h_loc must be > 0, got {hf}.")
    return hf


def _validate_curve_tag(tag: Any, reserved_tags: set[str]) -> str:
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(f"Embedded curve tag must be a non-empty string, got {tag!r}.")
    if tag == "boundary" or tag in reserved_tags:
        blocked = sorted(reserved_tags | {"boundary"})
        raise ValueError(f"Embedded curve tag '{tag}' conflicts with reserved/outer boundary tags {blocked}.")
    return tag


def _parse_embed_curve_geom(geom: Any) -> tuple[str, Any]:
    """Parse curve geometry into `('polyline', ndarray)`, `('circle', (cx, cy, r))`, or `('ellipse', ...)`."""
    from fem.transforms.curves import CircleBoundary, EllipseBoundary

    if isinstance(geom, CircleBoundary):
        return "circle", (float(geom.center[0]), float(geom.center[1]), float(geom.radius))
    if isinstance(geom, EllipseBoundary):
        return "ellipse", (float(geom.center[0]), float(geom.center[1]), float(geom.rx), float(geom.ry))

    try:
        arr = np.asarray(geom, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Embedded curve geometry must be a (k, 2) array of vertices (k >= 2), CircleBoundary, or EllipseBoundary."
        ) from exc
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
        raise ValueError(f"Embedded curve polyline must have shape (k, 2) with k >= 2, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedded curve vertices contain NaN or Inf values.")
    seg_lens = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    scale = max(float(np.max(np.abs(arr))), 1.0)
    if np.any(seg_lens <= 1e-12 * scale):
        raise ValueError("Embedded curve contains a zero-length segment (duplicate consecutive vertices).")
    return "polyline", arr


def _normalize_embed_curves(
    embed_curves: EmbedCurveSpec | None, reserved_tags: set[str]
) -> list[tuple[str, str, Any, float | None]]:
    """Normalize `embed_curves` into a list of `(tag, kind, payload, h_loc)` entries.

    Accepted forms:
    - ``None`` or empty container -> ``[]``
    - ``dict[str, spec]`` mapping facet tag name to ``geom`` or ``(geom, h_loc)``
    - single bare curve ``[(x0, y0), (x1, y1), ...]``, ``CircleBoundary``, ``EllipseBoundary``,
      or single tuple ``(geom, h_loc)`` / ``(geom, tag)`` / ``(geom, h_loc, tag)``
    - sequence of items where each item is ``geom``, ``(geom, h_loc)``, ``(geom, tag)``, or ``(geom, h_loc, tag)``
    """
    if embed_curves is None:
        return []

    from fem.transforms.curves import CircleBoundary, EllipseBoundary

    out: list[tuple[str, str, Any, float | None]] = []

    if isinstance(embed_curves, Mapping):
        for raw_tag, spec in embed_curves.items():
            tag = _validate_curve_tag(raw_tag, reserved_tags)
            if isinstance(spec, tuple) and len(spec) == 2 and (spec[1] is None or _is_real_scalar(spec[1])):
                geom, h_raw = spec
            else:
                geom, h_raw = spec, None
            kind, payload = _parse_embed_curve_geom(geom)
            out.append((tag, kind, payload, _validate_curve_h(h_raw)))
        return out

    # Single bare BoundaryCurve
    if isinstance(embed_curves, (CircleBoundary, EllipseBoundary)):
        kind, payload = _parse_embed_curve_geom(embed_curves)
        return [(_validate_curve_tag("embedded_0", reserved_tags), kind, payload, None)]

    # Single bare polyline (2D array or sequence of >=2 2D points)
    if isinstance(embed_curves, np.ndarray):
        if embed_curves.size == 0:
            return []
        kind, payload = _parse_embed_curve_geom(embed_curves)
        return [(_validate_curve_tag("embedded_0", reserved_tags), kind, payload, None)]

    if not isinstance(embed_curves, Sequence) or isinstance(embed_curves, (str, bytes)):
        raise ValueError(f"Unsupported embed_curves specification of type {type(embed_curves).__name__}.")

    if len(embed_curves) == 0:
        return []

    if len(embed_curves) >= 2 and all(_is_point_2d(el) for el in embed_curves):
        kind, payload = _parse_embed_curve_geom(embed_curves)
        return [(_validate_curve_tag("embedded_0", reserved_tags), kind, payload, None)]

    # Single bare tuple (geom, h_loc), (geom, tag), or (geom, h_loc, tag)
    if (
        isinstance(embed_curves, tuple)
        and len(embed_curves) in (2, 3)
        and (isinstance(embed_curves[1], str) or embed_curves[1] is None or _is_real_scalar(embed_curves[1]))
    ):
        items: Sequence[Any] = [embed_curves]
    else:
        items = embed_curves

    for idx, item in enumerate(items):
        default_tag = f"embedded_{idx}"
        if isinstance(item, tuple) and len(item) == 3:
            geom, h_raw, tag_raw = item
            tag = _validate_curve_tag(tag_raw, reserved_tags)
            h_loc = _validate_curve_h(h_raw)
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and (isinstance(item[1], str) or item[1] is None or _is_real_scalar(item[1]))
        ):
            geom, second = item
            if isinstance(second, str):
                tag = _validate_curve_tag(second, reserved_tags)
                h_loc = None
            else:
                tag = _validate_curve_tag(default_tag, reserved_tags)
                h_loc = _validate_curve_h(second)
        else:
            geom = item
            tag = _validate_curve_tag(default_tag, reserved_tags)
            h_loc = None
        kind, payload = _parse_embed_curve_geom(geom)
        out.append((tag, kind, payload, h_loc))
    return out


def _validate_embed_curves_in_conic(
    norm_curves: list[tuple[str, str, Any, float | None]], xc: float, yc: float, rx: float, ry: float
) -> None:
    """Ensure every embedded curve lies inside or on the closed conic `(x-xc)^2/rx^2 + (y-yc)^2/ry^2 <= 1`."""
    tol = 1e-8
    thetas = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    for tag, kind, payload, _ in norm_curves:
        if kind == "polyline":
            pts = payload
        elif kind == "circle":
            cx, cy, r = payload
            pts = np.column_stack([cx + r * ct, cy + r * st])
        else:
            cx, cy, erx, ery = payload
            pts = np.column_stack([cx + erx * ct, cy + ery * st])
        rn = np.hypot((pts[:, 0] - xc) / rx, (pts[:, 1] - yc) / ry)
        max_rn = float(np.max(rn))
        if max_rn > 1.0 + tol:
            raise ValueError(f"Embedded curve '{tag}' extends outside conic boundary (max r_norm={max_rn:.6f} > 1).")


def _validate_embed_curves_in_rect(
    norm_curves: list[tuple[str, str, Any, float | None]], x0: float, x1: float, y0: float, y1: float
) -> None:
    """Ensure every embedded curve lies inside or on the closed rectangle `[x0, x1] x [y0, y1]`."""
    tol = 1e-8 * max(abs(x1 - x0), abs(y1 - y0), 1.0)
    for tag, kind, payload, _ in norm_curves:
        if kind == "polyline":
            xs, ys = payload[:, 0], payload[:, 1]
            min_x, max_x = float(np.min(xs)), float(np.max(xs))
            min_y, max_y = float(np.min(ys)), float(np.max(ys))
        elif kind == "circle":
            cx, cy, r = payload
            min_x, max_x = cx - r, cx + r
            min_y, max_y = cy - r, cy + r
        else:
            cx, cy, erx, ery = payload
            min_x, max_x = cx - erx, cx + erx
            min_y, max_y = cy - ery, cy + ery
        if min_x < x0 - tol or max_x > x1 + tol or min_y < y0 - tol or max_y > y1 + tol:
            raise ValueError(f"Embedded curve '{tag}' extends outside rectangle [{x0}, {x1}] x [{y0}, {y1}].")


def _fragment_occ_surface_with_embeds(
    gmsh: Any,
    outer_surf: int,
    norm_curves: list[tuple[str, str, Any, float | None]],
    embed_points: Sequence[tuple[float, float, float]] | None,
    mesh_size: float,
    domain_scale: float,
    recombine: bool = False,
    recombination_algorithm: int = 3,
    norm_obstacles: list[tuple[str, str, Any, float | None]] | None = None,
    is_outer_curve_fn: Callable[[FloatArray], bool] | None = None,
) -> tuple[list[int], list[int], dict[str, list[int]], dict[str, list[int]]]:
    """Cut `norm_obstacles` from an OCC 2D surface, fragment with embedded curves/points, apply sizing/recombination."""
    obs_list = norm_obstacles or []
    tol_geo = 1e-6 * max(domain_scale, 1.0)

    dedup_pts = _dedup_embed_points(embed_points, tol=1e-11 * domain_scale)
    if obs_list and dedup_pts:
        for px, py, _ in dedup_pts:
            for tag, kind, payload, _ in obs_list:
                if _point_strictly_inside_obstacle(px, py, kind, payload, tol=1e-9 * max(domain_scale, 1.0)):
                    raise ValueError(f"Embedded point ({px}, {py}) lies strictly inside cut-out obstacle '{tag}'.")

    # 1. Boolean-cut physical obstacles out of outer_surf
    if obs_list:
        obs_surfs = [_add_occ_obstacle_surface(gmsh, kind, payload) for _, kind, payload, _ in obs_list]
        cut_out, _ = gmsh.model.occ.cut(
            [(2, outer_surf)], [(2, s) for s in obs_surfs], removeObject=True, removeTool=True
        )
        base_surfs = sorted({t for d, t in cut_out if d == 2})
        if not base_surfs:
            raise ValueError("Cut-out obstacles remove the entire domain surface.")
    else:
        base_surfs = [outer_surf]

    # 2. Fragment surviving surface(s) with embedded curves / points
    tools: list[tuple[int, int]] = []
    tool_meta: list[tuple[str, str | None, float | None]] = []

    for tag, kind, payload, h_loc in norm_curves:
        if kind == "circle":
            cx, cy, r = payload
            crv = gmsh.model.occ.addCircle(cx, cy, 0.0, r)
            tools.append((1, crv))
            tool_meta.append(("curve", tag, h_loc))
        elif kind == "ellipse":
            cx, cy, erx, ery = payload
            if erx >= ery:
                crv = gmsh.model.occ.addEllipse(cx, cy, 0.0, erx, ery)
            else:
                crv = gmsh.model.occ.addEllipse(cx, cy, 0.0, ery, erx, zAxis=[0.0, 0.0, 1.0], xAxis=[0.0, 1.0, 0.0])
            tools.append((1, crv))
            tool_meta.append(("curve", tag, h_loc))
        else:
            verts = payload
            closed = len(verts) >= 4 and float(np.hypot(*(verts[0] - verts[-1]))) <= 1e-12 * domain_scale
            pts_src = verts[:-1] if closed else verts
            pts_v = [gmsh.model.occ.addPoint(float(x), float(y), 0.0) for x, y in pts_src]
            n_seg = len(pts_v) if closed else len(pts_v) - 1
            for k in range(n_seg):
                ln = gmsh.model.occ.addLine(pts_v[k], pts_v[(k + 1) % len(pts_v)])
                tools.append((1, ln))
                tool_meta.append(("curve", tag, h_loc))

    for px, py, hp in dedup_pts:
        pt = gmsh.model.occ.addPoint(px, py, 0.0)
        tools.append((0, pt))
        tool_meta.append(("point", None, hp))

    embed_curve_tags: dict[str, list[int]] = {}
    sized_curves: list[tuple[list[int], float]] = []
    sized_points: list[tuple[list[int], float]] = []

    if tools:
        _, out_map = gmsh.model.occ.fragment([(2, s) for s in base_surfs], tools)
        n_base = len(base_surfs)
        surf_tags = sorted({t for k in range(n_base) for d, t in out_map[k] if d == 2})

        # Remove any dangling 1D/0D fragments outside surviving surfaces (e.g. embedded curve crossing a cut-out)
        if obs_list:
            gmsh.model.occ.synchronize()
            surf_bnd_all = gmsh.model.getBoundary(
                [(2, s) for s in surf_tags], combined=False, oriented=False, recursive=False
            )
            valid_curves = {abs(t) for d, t in surf_bnd_all if d == 1}
            dangling_1d = [(1, t) for _, t in gmsh.model.getEntities(1) if t not in valid_curves]
            if dangling_1d:
                gmsh.model.occ.remove(dangling_1d, recursive=True)
        else:
            valid_curves = None

        gmsh.model.occ.synchronize()
        if valid_curves is not None:
            surf_bnd_all = gmsh.model.getBoundary(
                [(2, s) for s in surf_tags], combined=False, oriented=False, recursive=False
            )
            valid_curves = {abs(t) for d, t in surf_bnd_all if d == 1}

        for idx, (tool_kind, tool_tag, h_loc) in enumerate(tool_meta):
            children = out_map[n_base + idx]
            if tool_kind == "curve":
                c_ids = [t for d, t in children if d == 1 and (valid_curves is None or abs(t) in valid_curves)]
                assert tool_tag is not None
                embed_curve_tags.setdefault(tool_tag, []).extend(c_ids)
                if h_loc is not None and c_ids:
                    sized_curves.append((c_ids, h_loc))
            else:
                p_ids = [t for d, t in children if d == 0]
                if h_loc is not None and p_ids:
                    sized_points.append((p_ids, h_loc))
        if obs_list:
            for tag, c_ids in embed_curve_tags.items():
                if not c_ids:
                    raise ValueError(f"Embedded curve '{tag}' lies completely inside cut-out obstacles.")
    else:
        gmsh.model.occ.synchronize()
        surf_tags = base_surfs

    # 3. Classify exterior boundary curves into outer domain curves vs obstacle boundary curves
    ext_bnd = gmsh.model.getBoundary([(2, s) for s in surf_tags], combined=True, oriented=False, recursive=False)
    ext_curve_ids = sorted({abs(t) for d, t in ext_bnd if d == 1})

    obstacle_curve_tags: dict[str, list[int]] = {}
    if obs_list:
        outer_curve_ids: list[int] = []
        obs_tag_order = list(dict.fromkeys(tag for tag, _, _, _ in obs_list))
        for tag in obs_tag_order:
            obstacle_curve_tags[tag] = []
        obs_sized_buckets: dict[int, list[int]] = {}
        for cid in ext_curve_ids:
            umin, umax = gmsh.model.getParametrizationBounds(1, cid)
            u0_c, u1_c = float(umin[0]), float(umax[0])
            pts_c = np.array(
                [gmsh.model.getValue(1, cid, [u0_c + frac * (u1_c - u0_c)])[:2] for frac in (0.25, 0.5, 0.75)],
                dtype=np.float64,
            )
            if is_outer_curve_fn is not None and is_outer_curve_fn(pts_c):
                outer_curve_ids.append(cid)
                continue
            matched = False
            for oi, (tag, kind, payload, h_loc) in enumerate(obs_list):
                if _points_on_obstacle_boundary(pts_c, kind, payload, tol_geo):
                    obstacle_curve_tags[tag].append(cid)
                    if h_loc is not None:
                        obs_sized_buckets.setdefault(oi, []).append(cid)
                    matched = True
            if not matched:
                # Fallback: assign to outer if caller didn't supply a strict predicate
                outer_curve_ids.append(cid)
        for tag in obs_tag_order:
            if not obstacle_curve_tags[tag]:
                raise ValueError(
                    f"Cut-out obstacle '{tag}' does not intersect the domain (produced 0 boundary curves)."
                )
        for oi, c_ids in obs_sized_buckets.items():
            h_loc = obs_list[oi][3]
            if h_loc is not None:
                sized_curves.append((c_ids, h_loc))
    else:
        outer_curve_ids = ext_curve_ids

    # 4. Uniform baseline sizing plus smooth Distance/Threshold grading for curves/points with explicit h_loc
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)
    thr_fields: list[int] = []
    for c_ids, h_loc in sized_curves:
        if not c_ids or abs(h_loc - mesh_size) <= 1e-14 * max(mesh_size, 1.0):
            continue
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", c_ids)
        n_samp = min(400, max(50, int(np.ceil(2.0 * domain_scale / min(h_loc, mesh_size)))))
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", n_samp)
        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", h_loc)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", mesh_size)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", h_loc)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", max(3.0 * h_loc, 0.35 * domain_scale))
        thr_fields.append(f_thr)

    for p_ids, h_loc in sized_points:
        if not p_ids or abs(h_loc - mesh_size) <= 1e-14 * max(mesh_size, 1.0):
            continue
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "PointsList", p_ids)
        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", h_loc)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", mesh_size)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", h_loc)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", max(3.0 * h_loc, 0.35 * domain_scale))
        thr_fields.append(f_thr)

    if thr_fields:
        if len(thr_fields) == 1:
            bg = thr_fields[0]
        else:
            bg = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(bg, "FieldsList", thr_fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(bg)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)

    if recombine:
        for s in surf_tags:
            gmsh.model.mesh.setRecombine(2, s)
        # Algorithm 3 (Blossom full-quad) avoids leftover triangles on fragmented sub-surfaces
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", recombination_algorithm)

    dedup_embed = {tag: sorted(set(c_ids)) for tag, c_ids in embed_curve_tags.items()}
    dedup_obs = {tag: sorted(set(c_ids)) for tag, c_ids in obstacle_curve_tags.items()}
    return surf_tags, outer_curve_ids, dedup_embed, dedup_obs


def _validate_obstacles_overlap_bbox(
    norm_obstacles: list[tuple[str, str, Any, float | None]] | None,
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    domain_desc: str,
) -> None:
    if not norm_obstacles:
        return
    tol = 1e-10 * max(abs(bx1 - bx0), abs(by1 - by0), 1.0)
    for tag, kind, payload, _ in norm_obstacles:
        ox0, ox1, oy0, oy1 = _obstacle_bbox(kind, payload)
        if ox1 <= bx0 + tol or ox0 >= bx1 - tol or oy1 <= by0 + tol or oy0 >= by1 - tol:
            raise ValueError(f"Cut-out obstacle '{tag}' does not overlap {domain_desc}.")


def _build_conic_occ_surfaces(
    gmsh: Any,
    xc: float,
    yc: float,
    rx: float,
    ry: float,
    mesh_size: float,
    embed_points: Sequence[tuple[float, float, float]] | None,
    norm_curves: list[tuple[str, str, Any, float | None]],
    recombine: bool = False,
    recombination_algorithm: int = 3,
    norm_obstacles: list[tuple[str, str, Any, float | None]] | None = None,
) -> tuple[list[int], list[list[int]], dict[str, list[int]], dict[str, list[int]]]:
    """Build an OCC conic (disk/ellipse) with optional cut-out `norm_obstacles`, `norm_curves`, and `embed_points`."""
    scale = max(float(rx), float(ry), 1.0)
    is_circle = abs(rx - ry) <= 1e-13 * scale
    _validate_embed_curves_in_conic(norm_curves, xc, yc, rx, ry)
    _validate_obstacles_overlap_bbox(norm_obstacles, xc - rx, xc + rx, yc - ry, yc + ry, "conic domain")
    for px, py, _ in _dedup_embed_points(embed_points, tol=1e-11 * scale):
        rn = float(np.hypot((px - xc) / rx, (py - yc) / ry))
        if rn > 1.0 + 1e-8:
            raise ValueError(f"Embedded point ({px}, {py}) lies outside conic boundary (r_norm={rn:.6f} > 1).")

    c = gmsh.model.occ.addPoint(xc, yc, 0.0)
    p_base = [
        gmsh.model.occ.addPoint(xc + rx, yc, 0.0),
        gmsh.model.occ.addPoint(xc, yc + ry, 0.0),
        gmsh.model.occ.addPoint(xc - rx, yc, 0.0),
        gmsh.model.occ.addPoint(xc, yc - ry, 0.0),
    ]
    maj_pt = p_base[0] if rx >= ry else p_base[1]
    arcs = [
        (
            gmsh.model.occ.addCircleArc(p_base[q], c, p_base[(q + 1) % 4])
            if is_circle
            else gmsh.model.occ.addEllipseArc(p_base[q], c, maj_pt, p_base[(q + 1) % 4])
        )
        for q in range(4)
    ]
    outer_surf = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(arcs)])
    gmsh.model.occ.remove([(0, c)], recursive=False)

    tol_outer = 1e-6 * scale

    def _is_on_outer_conic(pts: FloatArray) -> bool:
        rn = np.hypot((pts[:, 0] - xc) / rx, (pts[:, 1] - yc) / ry)
        return bool(np.all(np.abs(rn - 1.0) * min(rx, ry) <= tol_outer))

    surf_tags, outer_curve_ids, embed_curve_tags, obstacle_curve_tags = _fragment_occ_surface_with_embeds(
        gmsh,
        outer_surf,
        norm_curves,
        embed_points,
        mesh_size,
        domain_scale=max(float(rx), float(ry)),
        recombine=recombine,
        recombination_algorithm=recombination_algorithm,
        norm_obstacles=norm_obstacles,
        is_outer_curve_fn=_is_on_outer_conic,
    )

    quad_curves: list[list[int]] = [[] for _ in range(4)]
    for cid in outer_curve_ids:
        umin, umax = gmsh.model.getParametrizationBounds(1, cid)
        um = 0.5 * (float(umin[0]) + float(umax[0]))
        mx, my, _ = gmsh.model.getValue(1, cid, [um])
        theta = float(np.arctan2((my - yc) / ry, (mx - xc) / rx) % (2.0 * np.pi))
        q = min(3, int(theta // (0.5 * np.pi)))
        quad_curves[q].append(cid)

    return surf_tags, quad_curves, embed_curve_tags, obstacle_curve_tags


def _build_rect_occ_surfaces(
    gmsh: Any,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    mesh_size: float,
    embed_points: Sequence[tuple[float, float, float]] | None,
    norm_curves: list[tuple[str, str, Any, float | None]],
    recombine: bool = False,
    norm_obstacles: list[tuple[str, str, Any, float | None]] | None = None,
) -> tuple[list[int], dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]]:
    """Build an OCC rectangle `[x0, x1] x [y0, y1]` with optional cut-outs and embedded curves/points."""
    dx_b, dy_b = x1 - x0, y1 - y0
    scale = max(abs(dx_b), abs(dy_b), 1.0)
    tol = 1e-8 * scale
    tol_outer = 1e-6 * scale
    _validate_embed_curves_in_rect(norm_curves, x0, x1, y0, y1)
    _validate_obstacles_overlap_bbox(norm_obstacles, x0, x1, y0, y1, f"rectangle [{x0}, {x1}] x [{y0}, {y1}]")
    for px, py, _ in _dedup_embed_points(embed_points, tol=1e-11 * scale):
        if px < x0 - tol or px > x1 + tol or py < y0 - tol or py > y1 + tol:
            raise ValueError(f"Embedded point ({px}, {py}) lies outside rectangle [{x0}, {x1}] x [{y0}, {y1}].")

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    p_base = [gmsh.model.occ.addPoint(cx, cy, 0.0) for cx, cy in corners]
    edges = [gmsh.model.occ.addLine(p_base[i], p_base[(i + 1) % 4]) for i in range(4)]
    outer_surf = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(edges)])

    def _is_on_outer_rect(pts: FloatArray) -> bool:
        xs, ys = pts[:, 0], pts[:, 1]
        return bool(
            np.all(np.abs(ys - y0) <= tol_outer)
            or np.all(np.abs(xs - x1) <= tol_outer)
            or np.all(np.abs(ys - y1) <= tol_outer)
            or np.all(np.abs(xs - x0) <= tol_outer)
        )

    surf_tags, outer_curve_ids, embed_curve_tags, obstacle_curve_tags = _fragment_occ_surface_with_embeds(
        gmsh,
        outer_surf,
        norm_curves,
        embed_points,
        mesh_size,
        domain_scale=max(abs(dx_b), abs(dy_b)),
        recombine=recombine,
        recombination_algorithm=3,
        norm_obstacles=norm_obstacles,
        is_outer_curve_fn=_is_on_outer_rect,
    )

    side_curves: dict[str, list[int]] = {"bottom": [], "right": [], "top": [], "left": []}
    for cid in outer_curve_ids:
        umin, umax = gmsh.model.getParametrizationBounds(1, cid)
        um = 0.5 * (float(umin[0]) + float(umax[0]))
        mx, my, _ = gmsh.model.getValue(1, cid, [um])
        if abs(my - y0) <= tol_outer:
            side_curves["bottom"].append(cid)
        elif abs(mx - x1) <= tol_outer:
            side_curves["right"].append(cid)
        elif abs(my - y1) <= tol_outer:
            side_curves["top"].append(cid)
        elif abs(mx - x0) <= tol_outer:
            side_curves["left"].append(cid)

    return surf_tags, side_curves, embed_curve_tags, obstacle_curve_tags


def _build_conic_ogrid_gmsh_surfaces(
    gmsh: Any,
    xc: float,
    yc: float,
    rx: float,
    ry: float,
    mesh_size: float,
    transfinite_n: int,
    transfinite_radial_n: int | None = None,
    inner_ratio: float = 0.55,
    arrangement: TransfiniteArrangement | str = "Alternate",
    recombine: bool = False,
) -> tuple[list[int], list[int]]:
    """Build a 5-patch O-grid transfinite conic (circle/ellipse) surface without 180-degree corner singularities."""
    if transfinite_n < 2:
        raise ValueError(f"transfinite_n must be >= 2, got {transfinite_n}.")
    if not (0.15 < inner_ratio < 0.85):
        raise ValueError(f"inner_ratio must lie in (0.15, 0.85), got {inner_ratio}.")

    scale = max(float(rx), float(ry), 1.0)
    is_circle = abs(rx - ry) <= 1e-13 * scale
    r_in_x = inner_ratio * rx
    r_in_y = inner_ratio * ry

    if transfinite_radial_n is None:
        avg_rad = 0.5 * ((rx - r_in_x) + (ry - r_in_y))
        inner_side = float(np.hypot(r_in_x, r_in_y))
        outer_arc = 0.25 * np.pi * (3.0 * (rx + ry) - np.sqrt((3.0 * rx + ry) * (rx + 3.0 * ry)))
        avg_tan = 0.5 * (inner_side + outer_arc)
        n_rad = max(2, int(round(1.0 + (transfinite_n - 1) * avg_rad / avg_tan)))
    else:
        if transfinite_radial_n < 2:
            raise ValueError(f"transfinite_radial_n must be >= 2, got {transfinite_radial_n}.")
        n_rad = int(transfinite_radial_n)

    c = gmsh.model.geo.addPoint(xc, yc, 0.0, mesh_size)
    p = [
        gmsh.model.geo.addPoint(xc + rx, yc, 0.0, mesh_size),
        gmsh.model.geo.addPoint(xc, yc + ry, 0.0, mesh_size),
        gmsh.model.geo.addPoint(xc - rx, yc, 0.0, mesh_size),
        gmsh.model.geo.addPoint(xc, yc - ry, 0.0, mesh_size),
    ]
    q = [
        gmsh.model.geo.addPoint(xc + r_in_x, yc, 0.0, mesh_size),
        gmsh.model.geo.addPoint(xc, yc + r_in_y, 0.0, mesh_size),
        gmsh.model.geo.addPoint(xc - r_in_x, yc, 0.0, mesh_size),
        gmsh.model.geo.addPoint(xc, yc - r_in_y, 0.0, mesh_size),
    ]

    l_c = [gmsh.model.geo.addLine(q[i], q[(i + 1) % 4]) for i in range(4)]
    l_r = [gmsh.model.geo.addLine(q[i], p[i]) for i in range(4)]
    maj_pt = p[0] if rx >= ry else p[1]
    arcs = [
        (
            gmsh.model.geo.addCircleArc(p[i], c, p[(i + 1) % 4])
            if is_circle
            else gmsh.model.geo.addEllipseArc(p[i], c, maj_pt, p[(i + 1) % 4])
        )
        for i in range(4)
    ]

    s_center = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(l_c)])
    surfs = [s_center] + [
        gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l_r[i], arcs[i], -l_r[(i + 1) % 4], -l_c[i]])])
        for i in range(4)
    ]

    gmsh.model.geo.synchronize()
    for crv in l_c + arcs:
        gmsh.model.mesh.setTransfiniteCurve(crv, transfinite_n)
    for crv in l_r:
        gmsh.model.mesh.setTransfiniteCurve(crv, n_rad)
    for srf in surfs:
        gmsh.model.mesh.setTransfiniteSurface(srf, arrangement=arrangement)
        if recombine:
            gmsh.model.mesh.setRecombine(2, srf)

    return surfs, arcs


def gmsh_disk(
    radius: float = 1.0,
    mesh_size: float = 0.2,
    order: int = 1,
    transfinite_n: int | None = None,
    boundary_split: dict[str, list[int]] | None = None,
    embed_points: Sequence[tuple[float, float, float]] | None = None,
    embed_curves: EmbedCurveSpec | None = None,
    obstacles: ObstacleSpec | None = None,
    to_quads: ToQuadsMode = False,
    transfinite_radial_n: int | None = None,
    transfinite_arrangement: TransfiniteArrangement | str = "Alternate",
) -> Mesh:
    """Generate a triangular (or recombined/split quad) disk mesh centered at origin using Gmsh.

    Parameters
    ----------
    transfinite_n : int, optional
        If provided, generates a 5-patch O-grid transfinite mesh with `transfinite_n` nodes
        along each quarter-circle arc and inner square edge (avoiding 180-degree corner slivers).
    boundary_split : dict[str, list[int]], optional
        Map tag names to subsets of quarter-circle arc indices in {0, 1, 2, 3}.
        Default labels all 4 arcs as "outer".
    embed_points : list of (x, y, local_size), optional
        Points (interior, boundary arc points, or arc endpoints) with local target element size.
    embed_curves : dict, sequence, ndarray, or BoundaryCurve, optional
        1D curves (segments, polylines, closed polygons, `CircleBoundary`, `EllipseBoundary`) to embed
        as conforming mesh edges via OpenCASCADE fragmentation. Accepts:
        - ``{"tag": [(x0, y0), (x1, y1), ...]}`` or ``{"tag": (geom, h_loc)}``
        - a bare polyline ``[(x0, y0), (x1, y1)]`` or ``BoundaryCurve`` (auto-tagged ``"embedded_0"``)
        - a list of ``geom``, ``(geom, h_loc)``, ``(geom, tag)``, or ``(geom, h_loc, tag)``.
        Embedded edges are exposed in ``mesh.facet_tags[tag]`` without altering ``mesh.facet_tags["boundary"]``.
    obstacles : dict, sequence, ndarray, or BoundaryCurve, optional
        2D physical cut-out obstacles/holes removed from the domain via ``gmsh.model.occ.cut`` so their
        edges become true exterior boundary facets (``mesh.is_boundary_edge == True``, tagged in both
        ``mesh.facet_tags[tag]`` and ``mesh.facet_tags["boundary"]``). Accepts rectangles
        ``((x0, x1), (y0, y1))``, polygons ``[(x0, y0), ...]`` (k >= 3), ``CircleBoundary``,
        ``EllipseBoundary``, or dicts mapping a tag to a single obstacle, ``(geom, h_loc)``, or a list
        of obstacles sharing that tag. Incompatible with ``transfinite_n``.
    to_quads : bool or {"recombine", "split"}, optional
        If True/"recombine", recombines into quads in Gmsh; if "split", splits triangles into quads.
    transfinite_radial_n : int, optional
        Number of nodes along each O-grid radial spoke when `transfinite_n` is set.
        Defaults to an aspect-ratio-matched count.
    transfinite_arrangement : str, optional
        Gmsh transfinite triangulation arrangement ("Alternate", "Left", or "Right"). Default "Alternate".
    """
    import gmsh

    order = _validate_gmsh_order(order)
    if boundary_split is None:
        boundary_split = {"outer": [0, 1, 2, 3]}

    norm_curves = _normalize_embed_curves(embed_curves, reserved_tags=set(boundary_split.keys()))
    norm_obstacles = _normalize_obstacles(
        obstacles, reserved_tags=set(boundary_split.keys()) | {t for t, _, _, _ in norm_curves}
    )
    if transfinite_n is not None and (norm_curves or norm_obstacles):
        raise ValueError("`transfinite_n` O-grid structured meshing is incompatible with `embed_curves` / `obstacles`.")

    use_recombine = to_quads is True or to_quads == "recombine"
    use_split = to_quads == "split"
    if use_split and order > 1:
        raise ValueError(
            f"gmsh_disk(..., order={order}, to_quads='split') is unsupported; use to_quads=True ('recombine') "
            "or gmsh_disk_quad(..., order=...) for high-order curved quads."
        )

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("disk")

        if transfinite_n is not None:
            if embed_points:
                raise ValueError("`transfinite_n` O-grid structured meshing is incompatible with `embed_points`.")
            surfs, arcs = _build_conic_ogrid_gmsh_surfaces(
                gmsh,
                0.0,
                0.0,
                float(radius),
                float(radius),
                float(mesh_size),
                int(transfinite_n),
                transfinite_radial_n=transfinite_radial_n,
                arrangement=transfinite_arrangement,
                recombine=use_recombine,
            )
            curve_groups = {
                name: gmsh.model.addPhysicalGroup(1, [arcs[i] for i in idxs], name=name)
                for name, idxs in boundary_split.items()
            }
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
        elif norm_curves or norm_obstacles:
            surfs, quad_curves, embed_curve_tags, obstacle_curve_tags = _build_conic_occ_surfaces(
                gmsh,
                0.0,
                0.0,
                float(radius),
                float(radius),
                float(mesh_size),
                embed_points,
                norm_curves,
                recombine=use_recombine,
                recombination_algorithm=3,
                norm_obstacles=norm_obstacles,
            )
            curve_groups = {}
            for name, idxs in boundary_split.items():
                c_list = [crv for i in idxs for crv in quad_curves[i]]
                if c_list:
                    curve_groups[name] = gmsh.model.addPhysicalGroup(1, c_list, name=name)
            for tag, c_ids in embed_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            for tag, c_ids in obstacle_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
        else:
            plane, arc_chains, interior_tags, size_overrides = _build_conic_gmsh_surface(
                gmsh, 0.0, 0.0, float(radius), float(radius), float(mesh_size), embed_points
            )
            gmsh.model.geo.synchronize()
            _finalize_gmsh_embeds(gmsh, plane, interior_tags, size_overrides)
            if use_recombine:
                gmsh.model.mesh.setRecombine(2, plane)
                gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

            curve_groups = {
                name: gmsh.model.addPhysicalGroup(1, [crv for i in idxs for crv in arc_chains[i]], name=name)
                for name, idxs in boundary_split.items()
            }
            surf_group = gmsh.model.addPhysicalGroup(2, [plane], name="surface")

        _generate_gmsh_2d_mesh(gmsh, use_recombine)
        _apply_gmsh_high_order(gmsh, order, "quad" if use_recombine else "triangle")

        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
            # Project newly inserted chord midpoints on the outer circle (not interior obstacle holes)
            outer_bvs = [mesh.boundary_vertices(name) for name in boundary_split if name in mesh.facet_tags]
            if outer_bvs:
                bv = np.unique(np.concatenate(outer_bvs))
                norms = np.linalg.norm(mesh.points[bv], axis=1, keepdims=True)
                mesh.points[bv] = mesh.points[bv] * (radius / np.where(norms > 0, norms, 1.0))
        return mesh
    finally:
        gmsh.finalize()


def gmsh_disk_quad(
    radius: float = 1.0,
    mesh_size: float = 0.2,
    order: int = 1,
    center: tuple[float, float] = (0.0, 0.0),
    transfinite_n: int | None = None,
    boundary_split: dict[str, list[int]] | None = None,
    embed_points: Sequence[tuple[float, float, float]] | None = None,
    embed_curves: EmbedCurveSpec | None = None,
    obstacles: ObstacleSpec | None = None,
    structured: bool = False,
    recombination_algorithm: int = 1,
    transfinite_radial_n: int | None = None,
) -> Mesh:
    """Generate a quadrilateral mesh for a circular disk using Gmsh.

    Supports both high-quality unstructured quad recombination (using Blossom algorithm)
    and symmetric 5-patch transfinite structured quad meshing (O-grid).

    Parameters
    ----------
    radius : float
        Radius of the circular disk. Default 1.0.
    mesh_size : float
        Target element size. Default 0.2.
    order : int
        Geometric order of elements (1 for standard 4-node quads, 2 for 9-node quads). Default 1.
    center : tuple of float
        (x, y) coordinates of the disk center. Default (0.0, 0.0).
    transfinite_n : int, optional
        Number of subdivision points along boundary curves / radial segments.
    boundary_split : dict[str, list[int]], optional
        Map tag names to subsets of quarter-circle arc indices in {0, 1, 2, 3}.
        Default labels all 4 arcs as "outer".
    embed_points : list of (x, y, local_size), optional
        Interior points to embed into the mesh with local target size.
        (Applies to unstructured quad meshing).
    embed_curves : dict, sequence, ndarray, or BoundaryCurve, optional
        1D curves to embed as conforming quad edges (see `gmsh_disk`). Incompatible with
        `structured=True` or `transfinite_n`.
    obstacles : dict, sequence, ndarray, or BoundaryCurve, optional
        2D physical cut-out obstacles/holes removed from the disk (see `gmsh_disk`).
        Incompatible with `structured=True` or `transfinite_n`.
    structured : bool
        If True, generates a symmetric 5-patch transfinite structured quad mesh (O-grid).
        If False (default), generates an unstructured quad mesh via Gmsh Blossom recombination.
    recombination_algorithm : int
        Gmsh recombination algorithm (1: Blossom, 2: simple, 3: Blossom full-quad). Default 1.

    Returns
    -------
    Mesh
        The generated quadrilateral Mesh object with cell_type="quad".
    """
    import gmsh

    order = _validate_gmsh_order(order)
    if boundary_split is None:
        boundary_split = {"outer": [0, 1, 2, 3]}

    norm_curves = _normalize_embed_curves(embed_curves, reserved_tags=set(boundary_split.keys()))
    norm_obstacles = _normalize_obstacles(
        obstacles, reserved_tags=set(boundary_split.keys()) | {t for t, _, _, _ in norm_curves}
    )
    if (norm_curves or norm_obstacles) and (structured or transfinite_n is not None):
        raise ValueError(
            "`structured=True` / `transfinite_n` meshing is incompatible with `embed_curves` / `obstacles`."
        )

    xc, yc = center
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("disk_quad")

        if structured:
            if embed_points:
                raise ValueError("`structured=True` O-grid meshing is incompatible with `embed_points`.")
            n = (
                int(transfinite_n)
                if transfinite_n is not None
                else max(3, int(np.ceil((0.5 * np.pi * radius) / mesh_size)) + 1)
            )
            surfs, arcs = _build_conic_ogrid_gmsh_surfaces(
                gmsh,
                float(xc),
                float(yc),
                float(radius),
                float(radius),
                float(mesh_size),
                n,
                transfinite_radial_n=transfinite_radial_n,
                recombine=True,
            )
            curve_groups = {
                name: gmsh.model.addPhysicalGroup(1, [arcs[i] for i in idxs], name=name)
                for name, idxs in boundary_split.items()
            }
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
        elif norm_curves or norm_obstacles:
            recomb_algo = 3 if recombination_algorithm == 1 else recombination_algorithm
            surfs, quad_curves, embed_curve_tags, obstacle_curve_tags = _build_conic_occ_surfaces(
                gmsh,
                float(xc),
                float(yc),
                float(radius),
                float(radius),
                float(mesh_size),
                embed_points,
                norm_curves,
                recombine=True,
                recombination_algorithm=recomb_algo,
                norm_obstacles=norm_obstacles,
            )
            curve_groups = {}
            for name, idxs in boundary_split.items():
                c_list = [crv for i in idxs for crv in quad_curves[i]]
                if c_list:
                    curve_groups[name] = gmsh.model.addPhysicalGroup(1, c_list, name=name)
            for tag, c_ids in embed_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            for tag, c_ids in obstacle_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
        else:
            plane, arc_chains, interior_tags, size_overrides = _build_conic_gmsh_surface(
                gmsh, float(xc), float(yc), float(radius), float(radius), float(mesh_size), embed_points
            )
            all_arcs = [crv for ch in arc_chains for crv in ch]
            if transfinite_n is not None and len(all_arcs) != 4:
                raise ValueError("`transfinite_n` structured meshing is incompatible with boundary `embed_points`.")

            gmsh.model.geo.synchronize()

            if transfinite_n is not None:
                for arc in all_arcs:
                    gmsh.model.mesh.setTransfiniteCurve(arc, transfinite_n)

            _finalize_gmsh_embeds(gmsh, plane, interior_tags, size_overrides)

            gmsh.model.mesh.setRecombine(2, plane)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", recombination_algorithm)

            curve_groups = {
                name: gmsh.model.addPhysicalGroup(1, [crv for i in idxs for crv in arc_chains[i]], name=name)
                for name, idxs in boundary_split.items()
            }
            surf_group = gmsh.model.addPhysicalGroup(2, [plane], name="surface")

        _generate_gmsh_2d_mesh(gmsh, True)
        _apply_gmsh_high_order(gmsh, order, "quad")

        return _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=True)
    finally:
        gmsh.finalize()


def gmsh_rectangle(
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
    mesh_size: float = 0.2,
    recombine: bool = False,
    embed_points: Sequence[tuple[float, float, float]] | None = None,
    embed_curves: EmbedCurveSpec | None = None,
    obstacles: ObstacleSpec | None = None,
    to_quads: ToQuadsMode = False,
    order: int = 1,
) -> Mesh:
    """Generate a 2D unstructured/recombined/split mesh on a rectangle using Gmsh (orders 1..10).

    Parameters
    ----------
    obstacles : dict, sequence, ndarray, or BoundaryCurve, optional
        2D physical obstacles/walls cut out of the rectangle via ``gmsh.model.occ.cut`` so their
        boundaries are true exterior facets (``mesh.is_boundary_edge == True``, included in both
        ``mesh.facet_tags[tag]`` and ``mesh.facet_tags["boundary"]``). Supports rectangles
        ``((x0, x1), (y0, y1))``, polygons ``[(x0, y0), ...]`` (k >= 3), ``CircleBoundary``,
        ``EllipseBoundary``, or dicts mapping a tag to a single obstacle, ``(geom, h_loc)``, or a
        list of obstacles sharing that tag (e.g. ``{"wall": [rect1, rect2, rect3]}``).
    """
    import gmsh

    order = _validate_gmsh_order(order)
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    outer_tags = {"bottom", "right", "top", "left"}
    norm_curves = _normalize_embed_curves(embed_curves, reserved_tags=outer_tags)
    norm_obstacles = _normalize_obstacles(obstacles, reserved_tags=outer_tags | {t for t, _, _, _ in norm_curves})
    use_recombine = recombine or (to_quads is True) or (to_quads == "recombine")
    use_split = to_quads == "split"
    if use_split and order > 1:
        raise ValueError(
            f"gmsh_rectangle(..., order={order}, to_quads='split') is unsupported; "
            "use to_quads=True ('recombine') instead."
        )

    if norm_curves or norm_obstacles:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("rectangle")
            surfs, side_curves, embed_curve_tags, obstacle_curve_tags = _build_rect_occ_surfaces(
                gmsh,
                x0,
                x1,
                y0,
                y1,
                float(mesh_size),
                embed_points,
                norm_curves,
                recombine=use_recombine,
                norm_obstacles=norm_obstacles,
            )
            curve_groups: dict[str, int] = {}
            for name in ("bottom", "right", "top", "left"):
                if side_curves[name]:
                    curve_groups[name] = gmsh.model.addPhysicalGroup(1, side_curves[name], name=name)
            for tag, c_ids in embed_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            for tag, c_ids in obstacle_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
            _generate_gmsh_2d_mesh(gmsh, use_recombine)
            _apply_gmsh_high_order(gmsh, order, "quad" if use_recombine else "triangle")
            mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=use_recombine)
            if use_split:
                mesh = mesh.to_quads()
            return mesh
        finally:
            gmsh.finalize()

    dx_b, dy_b = x1 - x0, y1 - y0
    tol = 1e-9 * max(abs(dx_b), abs(dy_b), 1.0)

    corner_coords = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    corner_sizes = [float(mesh_size)] * 4
    edge_splits: list[list[tuple[float, float, float, float]]] = [[] for _ in range(4)]
    interior_coords: list[tuple[float, float, float]] = []

    for px, py, h_loc in _dedup_embed_points(embed_points, tol=1e-11 * max(dx_b, dy_b, 1.0)):
        if px < x0 - tol or px > x1 + tol or py < y0 - tol or py > y1 + tol:
            raise ValueError(f"Embedded point ({px}, {py}) lies outside rectangle [{x0}, {x1}] x [{y0}, {y1}].")
        hit_corner = False
        for ci, (cx, cy) in enumerate(corner_coords):
            if np.hypot(px - cx, py - cy) <= tol:
                corner_sizes[ci] = min(corner_sizes[ci], h_loc)
                hit_corner = True
                break
        if hit_corner:
            continue
        if abs(py - y0) <= tol:
            edge_splits[0].append(((px - x0) / dx_b, px, y0, h_loc))
        elif abs(px - x1) <= tol:
            edge_splits[1].append(((py - y0) / dy_b, x1, py, h_loc))
        elif abs(py - y1) <= tol:
            edge_splits[2].append(((x1 - px) / dx_b, px, y1, h_loc))
        elif abs(px - x0) <= tol:
            edge_splits[3].append(((y1 - py) / dy_b, x0, py, h_loc))
        else:
            interior_coords.append((px, py, h_loc))

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("rectangle")

        p_base = [gmsh.model.geo.addPoint(cx, cy, 0.0, corner_sizes[ci]) for ci, (cx, cy) in enumerate(corner_coords)]
        size_overrides: dict[int, float] = {
            p_base[ci]: corner_sizes[ci] for ci in range(4) if corner_sizes[ci] != mesh_size
        }
        edge_chains: list[list[int]] = []
        for ei in range(4):
            pts_e = [p_base[ei]]
            for _, bx, by, bh in sorted(edge_splits[ei], key=lambda item: item[0]):
                bp = gmsh.model.geo.addPoint(bx, by, 0.0, bh)
                size_overrides[bp] = bh
                pts_e.append(bp)
            pts_e.append(p_base[(ei + 1) % 4])
            edge_chains.append([gmsh.model.geo.addLine(a_pt, b_pt) for a_pt, b_pt in zip(pts_e[:-1], pts_e[1:])])

        loop = gmsh.model.geo.addCurveLoop([ln for ch in edge_chains for ln in ch])
        plane = gmsh.model.geo.addPlaneSurface([loop])

        interior_tags: list[int] = []
        for ix, iy, ih in interior_coords:
            ipt = gmsh.model.geo.addPoint(ix, iy, 0.0, ih)
            size_overrides[ipt] = ih
            interior_tags.append(ipt)

        gmsh.model.geo.synchronize()

        use_recombine = recombine or (to_quads is True) or (to_quads == "recombine")
        use_split = to_quads == "split"
        if use_recombine:
            gmsh.model.mesh.setRecombine(2, plane)

        _finalize_gmsh_embeds(gmsh, plane, interior_tags, size_overrides)

        curve_groups = {
            name: gmsh.model.addPhysicalGroup(1, edge_chains[idx], name=name)
            for idx, name in enumerate(("bottom", "right", "top", "left"))
        }
        surf_group = gmsh.model.addPhysicalGroup(2, [plane], name="surface")

        _generate_gmsh_2d_mesh(gmsh, use_recombine)
        _apply_gmsh_high_order(gmsh, order, "quad" if use_recombine else "triangle")
        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
        return mesh
    finally:
        gmsh.finalize()


def gmsh_lshape(
    mesh_size: float = 0.15, recombine: bool = False, to_quads: ToQuadsMode = False, order: int = 1
) -> Mesh:
    r"""Generate an L-shaped domain [0,2]^2 \ (1,2]^2 using Gmsh (optionally as quads, orders 1..10)."""
    import gmsh

    order = _validate_gmsh_order(order)
    use_recombine = recombine or (to_quads is True) or (to_quads == "recombine")
    use_split = to_quads == "split"
    if use_split and order > 1:
        raise ValueError(
            f"gmsh_lshape(..., order={order}, to_quads='split') is unsupported; "
            "use to_quads=True ('recombine') instead."
        )

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("lshape")
        pts_coords = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
        pts = [gmsh.model.geo.addPoint(x, y, 0.0, mesh_size) for x, y in pts_coords]
        lines = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        loop = gmsh.model.geo.addCurveLoop(lines)
        plane = gmsh.model.geo.addPlaneSurface([loop])
        gmsh.model.geo.synchronize()

        if use_recombine:
            gmsh.model.mesh.setRecombine(2, plane)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

        curve_groups = {"outer": gmsh.model.addPhysicalGroup(1, lines, name="outer")}
        surf_group = gmsh.model.addPhysicalGroup(2, [plane], name="surface")
        _generate_gmsh_2d_mesh(gmsh, use_recombine)
        _apply_gmsh_high_order(gmsh, order, "quad" if use_recombine else "triangle")
        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
        return mesh
    finally:
        gmsh.finalize()


def gmsh_sphere(
    radius: float = 1.0,
    mesh_size: float = 0.35,
    embed_points: Sequence[tuple[float, float, float, float]] | None = None,
    order: int = 1,
) -> Mesh:
    """Generate a 3D tetrahedral mesh of a ball of given radius using Gmsh (orders 1..10)."""
    import gmsh

    order = _validate_gmsh_order(order)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("sphere")
        sphere = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, radius)
        embed_entries: list[tuple[int, float]] = []
        if embed_points is not None:
            for px, py, pz, h_loc in embed_points:
                pt_tag = gmsh.model.occ.addPoint(float(px), float(py), float(pz), float(h_loc))
                embed_entries.append((pt_tag, float(h_loc)))
        gmsh.model.occ.synchronize()

        boundary = gmsh.model.getBoundary([(3, sphere)], combined=False, oriented=False, recursive=False)
        bnd_tags = [tag for dim, tag in boundary if dim == 2]
        gmsh.model.addPhysicalGroup(2, bnd_tags, name="outer")
        gmsh.model.addPhysicalGroup(3, [sphere], name="volume")

        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)
        if embed_entries:
            gmsh.model.mesh.embed(0, [pt for pt, _ in embed_entries], 3, sphere)
            thr_fields = []
            for pt_tag, h_loc in embed_entries:
                f_dist = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(f_dist, "PointsList", [pt_tag])
                f_thr = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
                gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", h_loc)
                gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", mesh_size)
                gmsh.model.mesh.field.setNumber(f_thr, "DistMin", h_loc)
                gmsh.model.mesh.field.setNumber(f_thr, "DistMax", max(3.0 * h_loc, 0.5 * radius))
                thr_fields.append(f_thr)
            if len(thr_fields) == 1:
                bg = thr_fields[0]
            else:
                bg = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(bg, "FieldsList", thr_fields)
            gmsh.model.mesh.field.setAsBackgroundMesh(bg)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.model.mesh.generate(3)
        _apply_gmsh_high_order(gmsh, order, "tetra")
        return _extract_gmsh_3d_mesh({"outer": bnd_tags}, order=order)
    finally:
        gmsh.finalize()


def gmsh_ellipse(
    rx: float = 1.5,
    ry: float = 1.0,
    mesh_size: float = 0.25,
    order: int = 1,
    transfinite_n: int | None = None,
    embed_points: Sequence[tuple[float, float, float]] | None = None,
    embed_curves: EmbedCurveSpec | None = None,
    obstacles: ObstacleSpec | None = None,
    to_quads: ToQuadsMode = False,
    transfinite_radial_n: int | None = None,
    transfinite_arrangement: TransfiniteArrangement | str = "Alternate",
) -> Mesh:
    """Generate a triangular (or quad) ellipse mesh `(x/rx)^2 + (y/ry)^2 <= 1` using Gmsh (orders 1..10)."""
    import gmsh

    order = _validate_gmsh_order(order)
    norm_curves = _normalize_embed_curves(embed_curves, reserved_tags={"outer"})
    norm_obstacles = _normalize_obstacles(obstacles, reserved_tags={"outer"} | {t for t, _, _, _ in norm_curves})
    if transfinite_n is not None and (norm_curves or norm_obstacles):
        raise ValueError("`transfinite_n` O-grid structured meshing is incompatible with `embed_curves` / `obstacles`.")

    use_recombine = to_quads is True or to_quads == "recombine"
    use_split = to_quads == "split"
    if use_split and order > 1:
        raise ValueError(
            f"gmsh_ellipse(..., order={order}, to_quads='split') is unsupported; "
            "use to_quads=True ('recombine') instead."
        )

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("ellipse")

        if transfinite_n is not None:
            if embed_points:
                raise ValueError("`transfinite_n` O-grid structured meshing is incompatible with `embed_points`.")
            surfs, arcs = _build_conic_ogrid_gmsh_surfaces(
                gmsh,
                0.0,
                0.0,
                float(rx),
                float(ry),
                float(mesh_size),
                int(transfinite_n),
                transfinite_radial_n=transfinite_radial_n,
                arrangement=transfinite_arrangement,
                recombine=use_recombine,
            )
            curve_groups = {"outer": gmsh.model.addPhysicalGroup(1, arcs, name="outer")}
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
        elif norm_curves or norm_obstacles:
            surfs, quad_curves, embed_curve_tags, obstacle_curve_tags = _build_conic_occ_surfaces(
                gmsh,
                0.0,
                0.0,
                float(rx),
                float(ry),
                float(mesh_size),
                embed_points,
                norm_curves,
                recombine=use_recombine,
                recombination_algorithm=3,
                norm_obstacles=norm_obstacles,
            )
            all_arcs = [crv for q_list in quad_curves for crv in q_list]
            curve_groups = {}
            if all_arcs:
                curve_groups["outer"] = gmsh.model.addPhysicalGroup(1, all_arcs, name="outer")
            for tag, c_ids in embed_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            for tag, c_ids in obstacle_curve_tags.items():
                curve_groups[tag] = gmsh.model.addPhysicalGroup(1, c_ids, name=tag)
            surf_group = gmsh.model.addPhysicalGroup(2, surfs, name="surface")
        else:
            plane, arc_chains, interior_tags, size_overrides = _build_conic_gmsh_surface(
                gmsh, 0.0, 0.0, float(rx), float(ry), float(mesh_size), embed_points
            )
            all_arcs = [crv for ch in arc_chains for crv in ch]
            gmsh.model.geo.synchronize()
            _finalize_gmsh_embeds(gmsh, plane, interior_tags, size_overrides)
            if use_recombine:
                gmsh.model.mesh.setRecombine(2, plane)
                gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

            curve_groups = {"outer": gmsh.model.addPhysicalGroup(1, all_arcs, name="outer")}
            surf_group = gmsh.model.addPhysicalGroup(2, [plane], name="surface")
        _generate_gmsh_2d_mesh(gmsh, use_recombine)
        _apply_gmsh_high_order(gmsh, order, "quad" if use_recombine else "triangle")
        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
            # Project newly inserted chord midpoints on the outer ellipse (not interior obstacle holes)
            if "outer" in mesh.facet_tags:
                bv = mesh.boundary_vertices("outer")
                bx, by = mesh.points[bv, 0], mesh.points[bv, 1]
                scale = 1.0 / np.sqrt((bx / rx) ** 2 + (by / ry) ** 2)
                mesh.points[bv, 0] = bx * scale
                mesh.points[bv, 1] = by * scale
        return mesh
    finally:
        gmsh.finalize()


def split_double_boundary_cells(mesh: Mesh, tag: str = "boundary") -> Mesh:
    """Split any triangle having >= 2 boundary edges on `tag` into 3 centroid subtriangles.

    Ensures Bernadou's requirement that each curved triangle has at most 1 curved edge.
    """
    if mesh.cell_type != "triangle":
        raise ValueError(f"split_double_boundary_cells requires a triangular mesh, got '{mesh.cell_type}'.")
    if tag not in mesh.facet_tags:
        raise KeyError(f"Unknown boundary tag '{tag}'. Available: {list(mesh.facet_tags)}")

    bnd_mask = mesh.facet_tags[tag] & mesh.is_boundary_edge
    counts = np.sum(bnd_mask[mesh.cell_to_edges], axis=1)
    split_ids = np.where(counts > 1)[0]
    if len(split_ids) == 0:
        return mesh

    split_set = set(int(c) for c in split_ids)
    new_pts = [mesh.points]
    next_v = mesh.n_points
    new_cells = []
    extra_pts = []

    if mesh.geo_cells is None or mesh.geo_order < 2:
        for cid in range(mesh.n_cells):
            tri = mesh.cells[cid]
            if cid not in split_set:
                new_cells.append(tri)
            else:
                vc = next_v
                next_v += 1
                extra_pts.append(mesh.points[tri].mean(axis=0))
                v0, v1, v2 = int(tri[0]), int(tri[1]), int(tri[2])
                new_cells.append(np.array([v0, v1, vc], dtype=np.int64))
                new_cells.append(np.array([v1, v2, vc], dtype=np.int64))
                new_cells.append(np.array([v2, v0, vc], dtype=np.int64))

        points_out = np.vstack(new_pts + [np.asarray(extra_pts, dtype=np.float64)])
        cells_out = np.asarray(new_cells, dtype=np.int64)
        return Mesh(
            points=points_out,
            cells=cells_out,
            cell_type="triangle",
            boundary_facets={k: v.copy() for k, v in mesh.boundary_facets.items()},
        )

    from fem.elements.lagrange import LagrangeTriangle
    from fem.transforms.geometry import IsoparametricMap

    p = int(mesh.geo_order)
    gmap = IsoparametricMap(LagrangeTriangle(p), use_geo_cells=True)
    v_hat = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    b_hat = np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

    # Build reference query points for one split cell:
    # [barycenter (1), ray0 (p-1), ray1 (p-1), ray2 (p-1), sub0_int, sub1_int, sub2_int]
    ref_list = [b_hat]
    for m in range(3):
        for k in range(1, p):
            t = k / p
            ref_list.append((1.0 - t) * v_hat[m] + t * b_hat)
    sub_verts_ref = ((v_hat[0], v_hat[1], b_hat), (v_hat[1], v_hat[2], b_hat), (v_hat[2], v_hat[0], b_hat))
    int_ij = [(i, j) for i in range(1, p - 1) for j in range(1, p - i)]
    n_int = len(int_ij)
    for a_h, b_h, c_h in sub_verts_ref:
        for i, j in int_ij:
            i0 = p - i - j
            ref_list.append((i0 / p) * a_h + (i / p) * b_h + (j / p) * c_h)
    ref_query = np.asarray(ref_list, dtype=np.float64)
    phys_split = gmap.evaluate(mesh, ref_query, split_ids, compute_hess=False).phys_pts  # (N_split, n_q, 2)
    split_pos = {int(cid): pos for pos, cid in enumerate(split_ids)}

    n_edge = p - 1
    new_geo_cells = []
    for cid in range(mesh.n_cells):
        tri = mesh.cells[cid]
        if cid not in split_set:
            new_cells.append(tri)
            new_geo_cells.append(mesh.geo_cells[cid])
        else:
            row = mesh.geo_cells[cid]
            v0, v1, v2 = int(tri[0]), int(tri[1]), int(tri[2])
            e0_nodes = row[3 : 3 + n_edge]  # v1 -> v2
            e1_nodes = row[3 + n_edge : 3 + 2 * n_edge]  # v0 -> v2
            e2_nodes = row[3 + 2 * n_edge : 3 + 3 * n_edge]  # v0 -> v1

            pts_c = phys_split[split_pos[cid]]
            base_id = next_v
            next_v += len(pts_c)
            extra_pts.append(pts_c)

            vc = base_id
            off = base_id + 1
            ray0 = np.arange(off, off + n_edge, dtype=np.int64)
            off += n_edge
            ray1 = np.arange(off, off + n_edge, dtype=np.int64)
            off += n_edge
            ray2 = np.arange(off, off + n_edge, dtype=np.int64)
            off += n_edge
            sub_ints = [np.arange(off + s_i * n_int, off + (s_i + 1) * n_int, dtype=np.int64) for s_i in range(3)]

            # Sub 0: (v0, v1, vc) -> e0: v1->vc (ray1), e1: v0->vc (ray0), e2: v0->v1 (e2_nodes)
            new_cells.append(np.array([v0, v1, vc], dtype=np.int64))
            new_geo_cells.append(np.concatenate(([v0, v1, vc], ray1, ray0, e2_nodes, sub_ints[0])).astype(np.int64))
            # Sub 1: (v1, v2, vc) -> e0: v2->vc (ray2), e1: v1->vc (ray1), e2: v1->v2 (e0_nodes)
            new_cells.append(np.array([v1, v2, vc], dtype=np.int64))
            new_geo_cells.append(np.concatenate(([v1, v2, vc], ray2, ray1, e0_nodes, sub_ints[1])).astype(np.int64))
            # Sub 2: (v2, v0, vc) -> e0: v0->vc (ray0), e1: v2->vc (ray2), e2: v2->v0 (e1_nodes[::-1])
            new_cells.append(np.array([v2, v0, vc], dtype=np.int64))
            new_geo_cells.append(
                np.concatenate(([v2, v0, vc], ray0, ray2, e1_nodes[::-1], sub_ints[2])).astype(np.int64)
            )

    points_out = np.vstack(new_pts + extra_pts)
    cells_out = np.asarray(new_cells, dtype=np.int64)
    geo_cells_out = np.asarray(new_geo_cells, dtype=np.int64)
    return Mesh(
        points=points_out,
        cells=cells_out,
        cell_type="triangle",
        boundary_facets={k: v.copy() for k, v in mesh.boundary_facets.items()},
        geo_cells=geo_cells_out,
        geo_order=p,
    )


def triangles_to_quads(mesh: Mesh) -> Mesh:
    """Convert any 2D triangular mesh into a conforming quadrilateral mesh (alias for `mesh.to_quads()`)."""
    return mesh.to_quads()


def from_triangle(cndt: Mapping[str, Any], to_quads: bool = False) -> Mesh:
    """Adapt an output dictionary from `triangle.triangulate` into a unified `Mesh` (optionally as quads)."""
    points = np.asarray(cndt["vertices"], dtype=np.float64)
    tris = np.asarray(cndt["triangles"], dtype=np.int64)[:, :3]
    bnd_edges = np.zeros((0, 2), dtype=np.int64)
    if "edges" in cndt and "edge_markers" in cndt:
        em = np.asarray(cndt["edge_markers"]).ravel().astype(bool)
        bnd_edges = np.asarray(cndt["edges"], dtype=np.int64)[em]
    mesh = Mesh(points=points, cells=tris, cell_type="triangle", boundary_facets={"outer": bnd_edges})
    return mesh.to_quads() if to_quads else mesh
