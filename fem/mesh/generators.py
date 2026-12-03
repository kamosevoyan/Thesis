"""Structured NumPy mesh generators, safe Gmsh builders, and triangle adapters."""

from __future__ import annotations

import numpy as np

from fem.mesh.mesh import Mesh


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
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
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
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    v00 = (jj * stride + ii).ravel()
    v10 = v00 + 1
    v11 = v00 + stride + 1
    v01 = v00 + stride
    cells = np.stack([v00, v10, v11, v01], axis=1)

    bnd = _rect_boundary_edges(nx, ny, stride)
    return Mesh(points=points, cells=cells, cell_type="quad", boundary_facets=bnd)


def _rect_boundary_edges(nx: int, ny: int, stride: int) -> dict[str, np.ndarray]:
    ix = np.arange(nx)
    iy = np.arange(ny)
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

    def idx(i, j, k):
        return i * sx + j * sy + k

    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()

    v000 = idx(I, J, K)
    v100 = idx(I + 1, J, K)
    v010 = idx(I, J + 1, K)
    v110 = idx(I + 1, J + 1, K)
    v001 = idx(I, J, K + 1)
    v101 = idx(I + 1, J, K + 1)
    v011 = idx(I, J + 1, K + 1)
    v111 = idx(I + 1, J + 1, K + 1)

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

    def quad_face_tris(a, b, c, d):
        return np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)], axis=0)

    # Face boundary tags
    jy, kz = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
    jy, kz = jy.ravel(), kz.ravel()
    f_x0 = quad_face_tris(idx(0, jy, kz), idx(0, jy + 1, kz), idx(0, jy + 1, kz + 1), idx(0, jy, kz + 1))
    f_x1 = quad_face_tris(idx(nx, jy, kz), idx(nx, jy + 1, kz), idx(nx, jy + 1, kz + 1), idx(nx, jy, kz + 1))

    ix, kz2 = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    ix, kz2 = ix.ravel(), kz2.ravel()
    f_y0 = quad_face_tris(idx(ix, 0, kz2), idx(ix + 1, 0, kz2), idx(ix + 1, 0, kz2 + 1), idx(ix, 0, kz2 + 1))
    f_y1 = quad_face_tris(idx(ix, ny, kz2), idx(ix + 1, ny, kz2), idx(ix + 1, ny, kz2 + 1), idx(ix, ny, kz2 + 1))

    ix2, jy2 = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ix2, jy2 = ix2.ravel(), jy2.ravel()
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
    """Safely extract 2D Mesh from active Gmsh model using explicit node-tag mapping."""
    import gmsh

    # Extract all nodes belonging to the surface physical group (or entire mesh for high order)
    # Note: gmsh.model.mesh.getNodes() includes geometry-only nodes if unused; filter via elements!
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords_all = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)[:, :2]
    tag_to_global = {int(t): i for i, t in enumerate(node_tags)}

    element_types, _, element_node_tags = gmsh.model.mesh.getElements(dim=2)

    if recombine:
        target_etype = {1: 3, 2: 10}[order] if order in (1, 2) else 3
        if target_etype not in element_types and 3 in element_types:
            target_etype = 3
        if target_etype not in element_types:
            raise RuntimeError(f"Expected quads (etype {target_etype}) from recombined Gmsh mesh, got {element_types}.")
        raw = next(nodes for et, nodes in zip(element_types, element_node_tags) if et == target_etype)
        n_nodes = 9 if target_etype == 10 else 4
        raw = np.asarray([tag_to_global[int(t)] for t in raw], dtype=np.int64).reshape(-1, n_nodes)
        cell_type = "quad"
        cells = raw[:, :4].copy()
        geo_cells = raw if target_etype == 10 else None
    else:
        target_etype = {1: 2, 2: 9, 3: 21}[order]
        if target_etype not in element_types:
            raise RuntimeError(f"Expected Gmsh element type {target_etype} for order={order}, got {element_types}.")
        raw = next(nodes for et, nodes in zip(element_types, element_node_tags) if et == target_etype)
        n_nodes = {1: 3, 2: 6, 3: 10}[order]
        raw = np.asarray([tag_to_global[int(t)] for t in raw], dtype=np.int64).reshape(-1, n_nodes)
        cell_type = "triangle"
        cells = raw[:, :3].copy()
        if order == 1:
            geo_cells = None
        elif order == 2:
            # Gmsh tri6: [0,1,2, 3:(0.5,0), 4:(0.5,0.5), 5:(0,0.5)]
            # Canonical: [0,1,2, e0(4), e1(5), e2(3)]
            geo_cells = raw[:, [0, 1, 2, 4, 5, 3]].copy()
        elif order == 3:
            # Gmsh tri10: [0,1,2, 3:(1/3,0), 4:(2/3,0), 5:(2/3,1/3), 6:(1/3,2/3), 7:(0,2/3), 8:(0,1/3), 9:(1/3,1/3)]
            # Canonical: [0,1,2, e0a(5), e0b(6), e1a(8), e1b(7), e2a(3), e2b(4), center(9)]
            geo_cells = raw[:, [0, 1, 2, 5, 6, 8, 7, 3, 4, 9]].copy()

    # Compact point array so unused points (e.g., circle center geo point) are removed cleanly
    used_indices = np.unique(geo_cells if geo_cells is not None else cells)
    old_to_new = np.full(coords_all.shape[0], -1, dtype=np.int64)
    old_to_new[used_indices] = np.arange(len(used_indices), dtype=np.int64)
    points = coords_all[used_indices]
    cells = old_to_new[cells]
    if geo_cells is not None:
        geo_cells = old_to_new[geo_cells]

    # Extract 1D boundary line facets per physical group using primary vertex endpoints
    boundary_facets: dict[str, np.ndarray] = {}
    for name, pg_tag in physical_curve_groups.items():
        entities = gmsh.model.getEntitiesForPhysicalGroup(dim=1, tag=pg_tag)
        segs = []
        for ent in entities:
            etypes, _, enodes = gmsh.model.mesh.getElements(dim=1, tag=ent)
            for et, nodes in zip(etypes, enodes):
                # et=1: 2-node line, et=8: 3-node line, et=26: 4-node line -> first 2 nodes are endpoints
                stride = {1: 2, 8: 3, 26: 4}.get(int(et))
                if stride is None:
                    continue
                arr = np.asarray([tag_to_global[int(t)] for t in nodes], dtype=np.int64).reshape(-1, stride)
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


def _dedup_embed_points(
    embed_points: list[tuple[float, float, float]] | None, tol: float = 1e-11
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
    gmsh,
    xc: float,
    yc: float,
    rx: float,
    ry: float,
    mesh_size: float,
    embed_points: list[tuple[float, float, float]] | None,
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


def _finalize_gmsh_embeds(gmsh, plane: int, interior_tags: list[int], size_overrides: dict[int, float]) -> None:
    """Apply post-synchronize point sizes and surface-embed strictly interior points."""
    for pt_tag, h_loc in size_overrides.items():
        gmsh.model.mesh.setSize([(0, pt_tag)], h_loc)
    if interior_tags:
        gmsh.model.mesh.embed(0, interior_tags, 2, plane)


def _build_conic_ogrid_gmsh_surfaces(
    gmsh,
    xc: float,
    yc: float,
    rx: float,
    ry: float,
    mesh_size: float,
    transfinite_n: int,
    transfinite_radial_n: int | None = None,
    inner_ratio: float = 0.55,
    arrangement: str = "Alternate",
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
    embed_points: list[tuple[float, float, float]] | None = None,
    to_quads: bool | str = False,
    transfinite_radial_n: int | None = None,
    transfinite_arrangement: str = "Alternate",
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
    to_quads : bool or {"recombine", "split"}, optional
        If True/"recombine", recombines into quads in Gmsh; if "split", splits triangles into quads.
    transfinite_radial_n : int, optional
        Number of nodes along each O-grid radial spoke when `transfinite_n` is set.
        Defaults to an aspect-ratio-matched count.
    transfinite_arrangement : str, optional
        Gmsh transfinite triangulation arrangement ("Alternate", "Left", or "Right"). Default "Alternate".
    """
    import gmsh

    if boundary_split is None:
        boundary_split = {"outer": [0, 1, 2, 3]}

    use_recombine = to_quads is True or to_quads == "recombine"
    use_split = to_quads == "split"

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

        if order > 1:
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
        gmsh.model.mesh.generate(2)
        if order > 1:
            gmsh.model.mesh.setOrder(order)
            gmsh.model.mesh.optimize("HighOrder")

        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
            # Project newly inserted chord midpoints onto exact circle of radius `radius`
            bv = mesh.boundary_vertices("boundary")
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
    embed_points: list[tuple[float, float, float]] | None = None,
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

    if boundary_split is None:
        boundary_split = {"outer": [0, 1, 2, 3]}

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

        if order > 1:
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
        gmsh.model.mesh.generate(2)
        if order > 1:
            gmsh.model.mesh.setOrder(order)
            gmsh.model.mesh.optimize("HighOrder")

        return _extract_gmsh_2d_mesh(curve_groups, surf_group, order=order, recombine=True)
    finally:
        gmsh.finalize()


def gmsh_rectangle(
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
    mesh_size: float = 0.2,
    recombine: bool = False,
    embed_points: list[tuple[float, float, float]] | None = None,
    to_quads: bool | str = False,
) -> Mesh:
    """Generate a 2D unstructured/recombined/split mesh on a rectangle using Gmsh."""
    import gmsh

    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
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

        gmsh.model.mesh.generate(2)
        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=1, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
        return mesh
    finally:
        gmsh.finalize()


def gmsh_lshape(mesh_size: float = 0.15, recombine: bool = False, to_quads: bool | str = False) -> Mesh:
    r"""Generate an L-shaped domain [0,2]^2 \ (1,2]^2 using Gmsh (optionally as quads)."""
    import gmsh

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

        use_recombine = recombine or (to_quads is True) or (to_quads == "recombine")
        use_split = to_quads == "split"
        if use_recombine:
            gmsh.model.mesh.setRecombine(2, plane)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

        curve_groups = {"outer": gmsh.model.addPhysicalGroup(1, lines, name="outer")}
        surf_group = gmsh.model.addPhysicalGroup(2, [plane], name="surface")
        gmsh.model.mesh.generate(2)
        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=1, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
        return mesh
    finally:
        gmsh.finalize()


def gmsh_sphere(
    radius: float = 1.0, mesh_size: float = 0.35, embed_points: list[tuple[float, float, float, float]] | None = None
) -> Mesh:
    """Generate a 3D tetrahedral mesh of a ball of given radius using Gmsh."""
    import gmsh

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

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        points = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

        etypes3, _, enodes3 = gmsh.model.mesh.getElements(dim=3)
        raw_tets = next(nodes for et, nodes in zip(etypes3, enodes3) if et == 4)
        cells = np.asarray([tag_to_idx[int(t)] for t in raw_tets], dtype=np.int64).reshape(-1, 4)

        bnd_faces = []
        for tag in bnd_tags:
            etypes2, _, enodes2 = gmsh.model.mesh.getElements(dim=2, tag=tag)
            for et, nodes in zip(etypes2, enodes2):
                if et == 2:
                    arr = np.asarray([tag_to_idx[int(t)] for t in nodes], dtype=np.int64).reshape(-1, 3)
                    bnd_faces.append(arr)

        return Mesh(
            points=points,
            cells=cells,
            cell_type="tetra",
            boundary_facets={
                "outer": np.concatenate(bnd_faces, axis=0) if bnd_faces else np.zeros((0, 3), dtype=np.int64)
            },
        )
    finally:
        gmsh.finalize()


def gmsh_ellipse(
    rx: float = 1.5,
    ry: float = 1.0,
    mesh_size: float = 0.25,
    transfinite_n: int | None = None,
    embed_points: list[tuple[float, float, float]] | None = None,
    to_quads: bool | str = False,
    transfinite_radial_n: int | None = None,
    transfinite_arrangement: str = "Alternate",
) -> Mesh:
    """Generate a triangular (or quad) ellipse mesh `(x/rx)^2 + (y/ry)^2 <= 1` using Gmsh."""
    import gmsh

    use_recombine = to_quads is True or to_quads == "recombine"
    use_split = to_quads == "split"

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
        gmsh.model.mesh.generate(2)
        mesh = _extract_gmsh_2d_mesh(curve_groups, surf_group, order=1, recombine=use_recombine)
        if use_split:
            mesh = mesh.to_quads()
            # Project newly inserted chord midpoints onto exact ellipse (x/rx)^2 + (y/ry)^2 = 1
            bv = mesh.boundary_vertices("boundary")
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


def triangles_to_quads(mesh: Mesh) -> Mesh:
    """Convert any 2D triangular mesh into a conforming quadrilateral mesh (alias for `mesh.to_quads()`)."""
    return mesh.to_quads()


def from_triangle(cndt: dict, to_quads: bool = False) -> Mesh:
    """Adapt an output dictionary from `triangle.triangulate` into a unified `Mesh` (optionally as quads)."""
    points = np.asarray(cndt["vertices"], dtype=np.float64)
    tris = np.asarray(cndt["triangles"], dtype=np.int64)[:, :3]
    bnd_edges = np.zeros((0, 2), dtype=np.int64)
    if "edges" in cndt and "edge_markers" in cndt:
        em = np.asarray(cndt["edge_markers"]).ravel().astype(bool)
        bnd_edges = np.asarray(cndt["edges"], dtype=np.int64)[em]
    mesh = Mesh(points=points, cells=tris, cell_type="triangle", boundary_facets={"outer": bnd_edges})
    return mesh.to_quads() if to_quads else mesh
