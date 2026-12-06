"""Visualization helpers (Plotly and Matplotlib) for FEM solutions, bases, and convergence."""

from __future__ import annotations

import colorsys
import math
from typing import TYPE_CHECKING, Iterable

import numpy as np

from fem.postprocess.evaluate import evaluate_solution

if TYPE_CHECKING:
    from fem.elements.base import FiniteElement


def _subdivide_triangle_grid(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate uniform barycentric points and sub-triangle connectivity on the reference triangle."""
    s = max(1, int(subdivisions))
    pts = []
    row_starts = []
    idx = 0
    for i in range(s + 1):
        row_starts.append(idx)
        for j in range(s + 1 - i):
            pts.append((j / s, i / s))
            idx += 1

    tris = []
    for i in range(s):
        r0 = row_starts[i]
        r1 = row_starts[i + 1]
        n_seg = s - i
        for j in range(n_seg):
            tris.append((r0 + j, r0 + j + 1, r1 + j))
            if j + 1 < n_seg:
                tris.append((r0 + j + 1, r1 + j + 1, r1 + j))

    return np.asarray(pts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def _macro_subcell_polygons(cell_type: str, macro_mode: str | None) -> list[np.ndarray]:
    """Return reference vertex polygons for each subcell of a 2D macro element."""
    if cell_type == "triangle":
        if macro_mode == "tri_ps12":
            from fem.reference.quadrature import ps12_ref_subtriangles

            subtris, _ = ps12_ref_subtriangles()
            return [subtris[i] for i in range(subtris.shape[0])]
        bary = np.array([1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        return [
            np.stack([verts[0], verts[1], bary]),
            np.stack([verts[1], verts[2], bary]),
            np.stack([verts[2], verts[0], bary]),
        ]
    if cell_type == "quad":
        if macro_mode == "quad_diag":
            center = np.array([0.5, 0.5], dtype=np.float64)
            verts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
            return [
                np.stack([verts[0], verts[1], center]),
                np.stack([verts[1], verts[2], center]),
                np.stack([verts[2], verts[3], center]),
                np.stack([verts[3], verts[0], center]),
            ]
        if macro_mode in ("quad_grid_2", "quad_grid_3"):
            k = 2 if macro_mode == "quad_grid_2" else 3
            polys = []
            for ix in range(k):
                for iy in range(k):
                    x0, x1 = ix / k, (ix + 1) / k
                    y0, y1 = iy / k, (iy + 1) / k
                    polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
            return polys
    raise ValueError(f"Unsupported macro cell layout ({cell_type!r}, {macro_mode!r}).")


def _subdivide_ref_subtriangles(subtris: list[np.ndarray], s_sub: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tile a reference triangle grid independently across each macro subtriangle."""
    base_pts, base_tris = _subdivide_triangle_grid(s_sub)
    u = base_pts[:, 0:1]
    v = base_pts[:, 1:2]
    l0 = 1.0 - u - v
    n_pts_sub = len(base_pts)
    all_pts, all_tris, all_ids = [], [], []
    for sid, poly in enumerate(subtris):
        p0, p1, p2 = poly[0], poly[1], poly[2]
        all_pts.append(l0 * p0[None, :] + u * p1[None, :] + v * p2[None, :])
        all_tris.append(base_tris + sid * n_pts_sub)
        all_ids.append(np.full(n_pts_sub, sid, dtype=np.int64))
    return (np.concatenate(all_pts, axis=0), np.concatenate(all_tris, axis=0), np.concatenate(all_ids, axis=0))


def _closed_polygon_ref_samples(verts: np.ndarray, subdivisions: int) -> np.ndarray:
    """Sample a closed reference polygon boundary for 3D edge overlay."""
    s_edge = np.linspace(0.0, 1.0, max(2, int(subdivisions) + 1))
    n_v = len(verts)
    edge_ref_list = []
    for iv in range(n_v):
        va = verts[iv]
        vb = verts[(iv + 1) % n_v]
        seg = (1.0 - s_edge[:, None]) * va[None, :] + s_edge[:, None] * vb[None, :]
        edge_ref_list.append(seg if iv == 0 else seg[1:])
    return np.concatenate(edge_ref_list, axis=0)


def _subdivide_ref_cell(
    cell_type: str, subdivisions: int, macro: bool = False, macro_mode: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Build sub-triangulated visualization sampling points and local triangle indices."""
    s = max(1, int(subdivisions))
    if cell_type == "triangle":
        if not macro:
            pts, tris = _subdivide_triangle_grid(s)
            return pts, tris, None

        # Subdivide each macro-subtriangle independently (12 for PS-12, 3 for HCT/rHCT/C2HCT)
        s_sub = max(2, s // 2)
        return _subdivide_ref_subtriangles(_macro_subcell_polygons("triangle", macro_mode), s_sub)

    if cell_type == "quad":
        if macro_mode == "quad_diag":
            s_sub = max(2, s // 2)
            return _subdivide_ref_subtriangles(_macro_subcell_polygons("quad", "quad_diag"), s_sub)

        if macro_mode in ("quad_grid_2", "quad_grid_3"):
            k = 2 if macro_mode == "quad_grid_2" else 3
            s_sub = max(2, math.ceil(s / k))
            t_loc = np.linspace(0.0, 1.0, s_sub + 1)
            gx, gy = np.meshgrid(t_loc, t_loc, indexing="ij")
            base_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
            stride = s_sub + 1
            base_tris = []
            for ii in range(s_sub):
                for jj in range(s_sub):
                    v00 = ii * stride + jj
                    v10 = (ii + 1) * stride + jj
                    v11 = (ii + 1) * stride + jj + 1
                    v01 = ii * stride + jj + 1
                    base_tris.append((v00, v10, v11))
                    base_tris.append((v00, v11, v01))
            base_tris_arr = np.asarray(base_tris, dtype=np.int64)
            n_pts_sub = len(base_pts)
            all_pts, all_tris, all_ids = [], [], []
            for ix in range(k):
                for iy in range(k):
                    sid = ix * k + iy
                    pts_s = np.empty_like(base_pts)
                    pts_s[:, 0] = (ix + base_pts[:, 0]) / k
                    pts_s[:, 1] = (iy + base_pts[:, 1]) / k
                    all_pts.append(pts_s)
                    all_tris.append(base_tris_arr + sid * n_pts_sub)
                    all_ids.append(np.full(n_pts_sub, sid, dtype=np.int64))
            return (np.concatenate(all_pts, axis=0), np.concatenate(all_tris, axis=0), np.concatenate(all_ids, axis=0))

        t = np.linspace(0.0, 1.0, s + 1)
        gx, gy = np.meshgrid(t, t, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        stride = s + 1
        tris = []
        for i in range(s):
            for j in range(s):
                v00 = i * stride + j
                v10 = (i + 1) * stride + j
                v11 = (i + 1) * stride + j + 1
                v01 = i * stride + j + 1
                tris.append((v00, v10, v11))
                tris.append((v00, v11, v01))
        return pts.astype(np.float64), np.asarray(tris, dtype=np.int64), None

    raise ValueError(f"2D visualization unsupported for cell_type '{cell_type}'.")


def _weld_surface_mesh(
    px: np.ndarray, py: np.ndarray, tris: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weld coincident 2D vertices via cKDTree so continuous FEM/macro surfaces share smooth vertex normals."""
    from scipy.spatial import cKDTree

    n_pts = len(px)
    if n_pts == 0:
        return px, py, tris, values
    scale = max(1.0, float(np.ptp(px)), float(np.ptp(py)))
    pts = np.stack([px, py], axis=1)
    pairs = cKDTree(pts).query_pairs(r=1e-10 * scale, output_type="ndarray")
    if len(pairs) == 0:
        return px, py, tris, values

    parent = np.arange(n_pts, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([_find(i) for i in range(n_pts)], dtype=np.int64)
    _, keep_idx, inv = np.unique(roots, return_index=True, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)

    if values.ndim == 1:
        vals_w = np.bincount(inv, weights=values) / counts
    else:
        vals_w = np.zeros((len(keep_idx), values.shape[1]), dtype=np.float64)
        np.add.at(vals_w, inv, values)
        vals_w /= counts[:, None]

    return px[keep_idx], py[keep_idx], inv[tris], vals_w


_SOLUTION_COMPONENT_LABELS: dict[str, tuple[int, str]] = {
    "value": (0, "u_h"),
    "dx": (1, "du_h/dx"),
    "dy": (1, "du_h/dy"),
    "grad_norm": (1, "|grad u_h|"),
    "dxx": (2, "d2u_h/dx2"),
    "dxy": (2, "d2u_h/dxdy"),
    "dyy": (2, "d2u_h/dy2"),
    "laplacian": (2, "Delta u_h"),
    "dxxx": (3, "d3u_h/dx3"),
    "dxxy": (3, "d3u_h/dx2dy"),
    "dxyy": (3, "d3u_h/dxdy2"),
    "dyyy": (3, "d3u_h/dy3"),
    "d_lap_x": (3, "d(Delta u_h)/dx"),
    "d_lap_y": (3, "d(Delta u_h)/dy"),
    "grad_lap_norm": (3, "|grad(Delta u_h)|"),
}


def _extract_component_array(
    component: str, values: np.ndarray, grads: np.ndarray | None, hess: np.ndarray | None, d3: np.ndarray | None
) -> np.ndarray:
    """Slice requested scalar/derivative component from leading-dims `(..., )` fields."""
    if component == "value":
        return values
    if component == "dx":
        assert grads is not None
        return grads[..., 0]
    if component == "dy":
        assert grads is not None
        return grads[..., 1]
    if component == "grad_norm":
        assert grads is not None
        return np.linalg.norm(grads, axis=-1)
    if component == "dxx":
        assert hess is not None
        return hess[..., 0, 0]
    if component == "dxy":
        assert hess is not None
        return hess[..., 0, 1]
    if component == "dyy":
        assert hess is not None
        return hess[..., 1, 1]
    if component == "laplacian":
        assert hess is not None
        return hess[..., 0, 0] + hess[..., 1, 1]
    assert d3 is not None
    if component == "dxxx":
        return d3[..., 0, 0, 0]
    if component == "dxxy":
        return d3[..., 0, 0, 1]
    if component == "dxyy":
        return d3[..., 0, 1, 1]
    if component == "dyyy":
        return d3[..., 1, 1, 1]
    if component == "d_lap_x":
        return d3[..., 0, 0, 0] + d3[..., 0, 1, 1]
    if component == "d_lap_y":
        return d3[..., 0, 0, 1] + d3[..., 1, 1, 1]
    # grad_lap_norm
    return np.hypot(d3[..., 0, 0, 0] + d3[..., 0, 1, 1], d3[..., 0, 0, 1] + d3[..., 1, 1, 1])


def _extract_solution_component(
    space, u_h: np.ndarray, ref_pts: np.ndarray, subcell_ids: np.ndarray | None, component: str
) -> tuple[np.ndarray, np.ndarray, str]:
    """Evaluate `u_h` or a requested derivative component on all cells."""
    if component not in _SOLUTION_COMPONENT_LABELS:
        raise ValueError(f"Unknown component '{component}'. Expected one of {tuple(_SOLUTION_COMPONENT_LABELS)}.")
    max_deriv, label = _SOLUTION_COMPONENT_LABELS[component]
    if space.element.max_supported_deriv < max_deriv:
        raise ValueError(
            f"Element '{space.element.name}' supports up to derivative order {space.element.max_supported_deriv}, "
            f"cannot plot component '{component}' (requires order {max_deriv})."
        )
    ev = evaluate_solution(space, u_h, ref_pts, max_deriv=max_deriv, subcell_ids=subcell_ids)
    vals = _extract_component_array(component, ev["values"], ev.get("grads"), ev.get("hess"), ev.get("d3"))
    return ev["phys_pts"], vals, label


def _triangulate_solution(
    space, u_h: np.ndarray, subdivisions: int, weld: bool | None = None, component: str = "value"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate u_h (or derivative component) on per-cell sub-triangulation."""
    if space.mesh.dim != 2:
        raise ValueError("Solution surface visualization only supports 2D meshes.")

    mesh = space.mesh
    el = space.element
    ref_pts, local_tris, subcell_ids = _subdivide_ref_cell(
        mesh.cell_type, subdivisions, macro=el.is_macro, macro_mode=el.macro_mode
    )
    phys_pts, vals, _ = _extract_solution_component(space, u_h, ref_pts, subcell_ids, component)
    px = phys_pts[..., 0].ravel()
    py = phys_pts[..., 1].ravel()
    pz = vals.ravel()

    n_pts_cell = ref_pts.shape[0]
    offsets = (np.arange(mesh.n_cells, dtype=np.int64) * n_pts_cell)[:, None, None]
    tris = (local_tris[None, :, :] + offsets).reshape(-1, 3)

    comp_order = _SOLUTION_COMPONENT_LABELS[component][0]
    is_continuous = (not el.dof_layout.discontinuous) and (not el.is_nonconforming) and (comp_order < 3)
    do_weld = is_continuous if weld is None else bool(weld)
    if do_weld:
        px, py, tris, pz = _weld_surface_mesh(px, py, tris, pz)

    return px, py, pz, tris


_QUALITATIVE_PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#aec7e8",
    "#ffbb78",
    "#98df8a",
    "#ff9896",
    "#c5b0d5",
    "#c49c94",
    "#f7b6d2",
    "#c7c7c7",
    "#dbdb8d",
    "#9edae5",
)


def _distinct_element_colors(n_cells: int, element_colors: Iterable[str] | None = None) -> list[str]:
    """Return `n_cells` visually distinct hex/CSS colors for per-element plotting."""
    if element_colors is not None:
        custom = list(element_colors)
        if not custom:
            raise ValueError("element_colors must be non-empty when provided.")
        return [custom[i % len(custom)] for i in range(n_cells)]

    colors: list[str] = list(_QUALITATIVE_PALETTE[:n_cells])
    if n_cells > len(colors):
        phi = 0.6180339887498949
        for i in range(len(colors), n_cells):
            h = (0.13 + i * phi) % 1.0
            l = 0.52 if (i % 2 == 0) else 0.40
            s = 0.72
            r, g, b = colorsys.hls_to_rgb(h, l, s)
            colors.append(f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}")
    return colors


def _local_dof_labels(el: "FiniteElement") -> list[str]:
    """Return human-readable local DOF labels in canonical element order."""
    layout = el.dof_layout
    if layout.discontinuous:
        return [f"cell: {dt}" for dt in layout.cell_dofs]
    labels: list[str] = []
    for v in range(el.reference_cell.n_vertices):
        for dt in layout.vertex_dofs:
            labels.append(f"v{v}: {dt}")
    for e in range(el.reference_cell.n_edges):
        for dt in layout.edge_dofs:
            labels.append(f"e{e}: {dt}")
    for dt in layout.cell_dofs:
        labels.append(f"cell: {dt}")
    return labels


def _resolve_element(element: "str | FiniteElement") -> "FiniteElement":
    if isinstance(element, str):
        from fem.elements.registry import create_element

        return create_element(element)
    return element


def _cell_wireframe_coords(space, cell_index: int, samples_per_edge: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return physical closed boundary polyline (x, y) of cell_index."""
    mesh = space.mesh
    ref_cell = mesh.ref_cell
    s = np.linspace(0.0, 1.0, samples_per_edge)
    c_arr = np.array([cell_index], dtype=np.int64)

    xs, ys = [], []
    # Trace cell boundary consecutively around vertices
    v_order = list(range(ref_cell.n_vertices))
    verts = ref_cell.vertices
    for i in range(len(v_order)):
        va = verts[v_order[i]]
        vb = verts[v_order[(i + 1) % len(v_order)]]
        ref_edge = (1.0 - s[:, None]) * va[None, :] + s[:, None] * vb[None, :]
        phys = space.geometry_map.evaluate(mesh, ref_edge, c_arr).phys_pts[0]
        xs.append(phys[:, 0])
        ys.append(phys[:, 1])
    return np.concatenate(xs), np.concatenate(ys)


def _build_basis_plot_data(
    element: "str | FiniteElement",
    basis_indices: Iterable[int] | None,
    subdivisions: int,
    mesh,
    cell_index: int,
    component: str,
):
    from fem.mesh.mesh import Mesh
    from fem.space.function_space import FunctionSpace

    el = _resolve_element(element)
    if el.reference_cell.dim != 2:
        raise ValueError("Basis plotting only supports 2D elements.")
    if component not in _SOLUTION_COMPONENT_LABELS:
        raise ValueError(f"Unknown component '{component}'. Expected one of {tuple(_SOLUTION_COMPONENT_LABELS)}.")

    if mesh is None:
        ref = el.reference_cell
        mesh = Mesh(
            points=ref.vertices.copy(), cells=np.arange(ref.n_vertices, dtype=np.int64)[None, :], cell_type=ref.name
        )
        cell_index = 0

    space = FunctionSpace(mesh, el)
    grp, loc = space.cell_group_for(cell_index)
    el_c = grp.element
    ref_pts, local_tris, subcell_ids = _subdivide_ref_cell(
        mesh.cell_type, subdivisions, macro=el_c.is_macro, macro_mode=el_c.macro_mode
    )
    max_deriv = _SOLUTION_COMPONENT_LABELS[component][0]
    c_arr = np.array([cell_index], dtype=np.int64)
    geom = space.geometry_map.evaluate(
        mesh,
        ref_pts,
        c_arr,
        compute_hess=(max_deriv >= 2 and not grp.is_affine),
        compute_d3=(max_deriv >= 3 and not grp.is_affine),
    )
    tab = el_c.tabulate(ref_pts, max_deriv=max_deriv, subcell_ids=subcell_ids)
    basis = el_c.pushforward(tab, geom, mesh, c_arr, is_affine=grp.is_affine, geometry_map=space.geometry_map)
    if max_deriv >= 2 and basis.hess is None:
        raise ValueError(f"Element '{el_c.name}' did not produce 2nd derivatives needed for '{component}'.")
    if max_deriv >= 3 and basis.d3 is None:
        raise ValueError(f"Element '{el_c.name}' did not produce 3rd derivatives needed for '{component}'.")

    px = geom.phys_pts[0, :, 0]
    py = geom.phys_pts[0, :, 1]

    indices = list(range(el_c.n_dofs)) if basis_indices is None else [int(i) for i in basis_indices]
    labels = _local_dof_labels(el_c)
    cell_dof_pts = space.dof_coords[grp.cell_dofs[loc]]

    fields = _extract_component_array(
        component,
        basis.values[0],
        basis.grads[0] if basis.grads is not None else None,
        basis.hess[0] if basis.hess is not None else None,
        basis.d3[0] if basis.d3 is not None else None,
    )

    if el_c.is_macro and max_deriv < 3:
        # Weld internal macro-cell vertices for smooth lighting on continuous derivatives
        px, py, local_tris, fields = _weld_surface_mesh(px, py, local_tris, fields)

    wire_x, wire_y = _cell_wireframe_coords(space, cell_index)

    macro_rays = []
    if el_c.is_macro:
        if mesh.cell_type == "triangle":
            verts_c = mesh.points[mesh.cells[cell_index]]
            if el_c.macro_mode == "tri_ps12":
                v0, v1, v2 = verts_c
                m0, m1, m2 = 0.5 * (v1 + v2), 0.5 * (v2 + v0), 0.5 * (v0 + v1)
                for p_a, p_b in ((v0, m0), (v1, m1), (v2, m2), (m0, m1), (m1, m2), (m2, m0)):
                    macro_rays.append((np.array([p_a[0], p_b[0]]), np.array([p_a[1], p_b[1]])))
            else:
                bary = verts_c.mean(axis=0)
                for v_pt in verts_c:
                    macro_rays.append((np.array([v_pt[0], bary[0]]), np.array([v_pt[1], bary[1]])))
        elif el_c.macro_mode == "quad_diag":
            from fem.transforms.geometry import quad_diagonal_intersections

            O_pt = quad_diagonal_intersections(mesh.points, mesh.cells[c_arr])[0][0]
            for v_pt in mesh.points[mesh.cells[cell_index]]:
                macro_rays.append((np.array([v_pt[0], O_pt[0]]), np.array([v_pt[1], O_pt[1]])))
        elif el_c.macro_mode in ("quad_grid_2", "quad_grid_3"):
            k = 2 if el_c.macro_mode == "quad_grid_2" else 3
            s_line = np.linspace(0.0, 1.0, 16)
            for m in range(1, k):
                pos = m / k
                r_x = np.stack([np.full_like(s_line, pos), s_line], axis=1)
                r_y = np.stack([s_line, np.full_like(s_line, pos)], axis=1)
                p_x = space.geometry_map.evaluate(mesh, r_x, c_arr).phys_pts[0]
                p_y = space.geometry_map.evaluate(mesh, r_y, c_arr).phys_pts[0]
                macro_rays.append((p_x[:, 0], p_x[:, 1]))
                macro_rays.append((p_y[:, 0], p_y[:, 1]))

    return {
        "element": el,
        "px": px,
        "py": py,
        "tris": local_tris,
        "fields": fields,
        "indices": indices,
        "labels": labels,
        "dof_coords": cell_dof_pts,
        "wire": (wire_x, wire_y),
        "macro_rays": macro_rays,
    }


def plot_solution_plotly(
    space,
    u_h: np.ndarray,
    subdivisions: int = 8,
    title: str = "FEM Solution",
    colorscale: str = "Viridis",
    separate_elements: bool = False,
    separate_subtriangles: bool = False,
    element_colors: Iterable[str] | None = None,
    element_shrink: float = 0.0,
    subtriangle_shrink: float = 0.0,
    show_element_edges: bool = False,
    component: str = "value",
    aspect: str | dict[str, float] = "auto",
    projection: str = "orthographic",
):
    """Create an interactive Plotly 3D Mesh3d surface using exact per-cell sub-triangulation.

    Parameters
    ----------
    space : FunctionSpace
        2D finite element function space.
    u_h : ndarray
        Global DOF coefficient vector.
    subdivisions : int
        Per-cell subdivision count for smooth curved/high-order rendering.
    title : str
        Figure title.
    colorscale : str
        Plotly colorscale used when ``separate_elements=False`` and
        ``separate_subtriangles=False``.
    separate_elements : bool
        If True, plots each mesh element as an independent, un-glued ``go.Mesh3d``
        trace with its own distinct color so individual elements and inter-element
        jumps/boundaries are clearly visible. Default False.
    separate_subtriangles : bool
        If True (or when ``subtriangle_shrink > 0``), plots each macro subtriangle/subcell
        separately as an independent colored ``go.Mesh3d`` trace (e.g. 3 subtriangles for
        HCT/rHCT/C2HCT, 12 for C2PS12, 4 for FVS). For non-macro elements, behaves like
        ``separate_elements=True``. Default False.
    element_colors : iterable of str, optional
        Custom color sequence cycled across plotted pieces when separated plotting is active.
        If omitted, generates visually distinct colors automatically.
    element_shrink : float
        Optional shrink factor in ``[0, 1)`` pulling each global element toward its
        element centroid (automatically enables ``separate_elements`` when > 0). Default 0.0.
    subtriangle_shrink : float
        Optional shrink factor in ``[0, 1)`` pulling each macro subtriangle/subcell toward
        its own subcell centroid before ``element_shrink`` is applied (automatically enables
        ``separate_subtriangles`` when > 0). Combines hierarchically with ``element_shrink``
        to control global inter-element and internal macro gaps independently. Default 0.0.
    show_element_edges : bool
        If True (and ``separate_elements=True`` or ``separate_subtriangles=True``),
        overlays each piece's 3D boundary curves on the solution surface. Default False.
    component : str
        Field or derivative to plot (up to 3rd order for C2 elements):
        ``"value"``, ``"dx"``, ``"dy"``, ``"grad_norm"``, ``"dxx"``, ``"dxy"``,
        ``"dyy"``, ``"laplacian"``, ``"dxxx"``, ``"dxxy"``, ``"dxyy"``, ``"dyyy"``,
        ``"d_lap_x"``, ``"d_lap_y"``, or ``"grad_lap_norm"``.
    aspect : str or dict
        Plotly 3D scene aspect mode (e.g. ``"auto"``, ``"data"``, ``"cube"``) or
        explicit ``{"x": ..., "y": ..., "z": ...}`` ratio dictionary.
    projection : {"orthographic", "perspective"}
        3D camera projection type. Default ``"orthographic"``.
    """
    import plotly.graph_objects as go

    if component not in _SOLUTION_COMPONENT_LABELS:
        raise ValueError(f"Unknown component '{component}'. Expected one of {tuple(_SOLUTION_COMPONENT_LABELS)}.")
    if projection not in ("orthographic", "perspective"):
        raise ValueError(f"Unknown projection '{projection}'. Expected 'orthographic' or 'perspective'.")
    if not (0.0 <= element_shrink < 1.0):
        raise ValueError(f"element_shrink must satisfy 0 <= element_shrink < 1, got {element_shrink}.")
    if not (0.0 <= subtriangle_shrink < 1.0):
        raise ValueError(f"subtriangle_shrink must satisfy 0 <= subtriangle_shrink < 1, got {subtriangle_shrink}.")
    comp_label = _SOLUTION_COMPONENT_LABELS[component][1]
    eff_sep_sub = bool(separate_subtriangles or subtriangle_shrink > 0.0)
    eff_sep_el = bool(separate_elements or eff_sep_sub or element_shrink > 0.0)

    if not eff_sep_el:
        px, py, pz, tris = _triangulate_solution(space, u_h, subdivisions, component=component)
        traces = [
            go.Mesh3d(
                x=px,
                y=py,
                z=pz,
                i=tris[:, 0],
                j=tris[:, 1],
                k=tris[:, 2],
                intensity=pz,
                colorscale=colorscale,
                flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.75, specular=0.2, roughness=0.6),
                colorbar=dict(title=comp_label),
            )
        ]
    else:
        if space.mesh.dim != 2:
            raise ValueError("Solution surface visualization only supports 2D meshes.")

        mesh = space.mesh
        el = space.element
        ref_pts, local_tris, subcell_ids = _subdivide_ref_cell(
            mesh.cell_type, subdivisions, macro=el.is_macro, macro_mode=el.macro_mode
        )
        phys_pts, vals, comp_label = _extract_solution_component(space, u_h, ref_pts, subcell_ids, component)

        split_subcells = bool(eff_sep_sub and subcell_ids is not None)
        if split_subcells:
            assert subcell_ids is not None
            n_sub = int(subcell_ids.max()) + 1
            patch_specs = []
            for sid in range(n_sub):
                pt_mask = subcell_ids == sid
                tri_mask = subcell_ids[local_tris[:, 0]] == sid
                old_to_new = np.cumsum(pt_mask) - 1
                tris_sub = old_to_new[local_tris[tri_mask]]
                patch_specs.append((sid, pt_mask, tris_sub))
        else:
            patch_specs = [(None, slice(None), local_tris)]

        n_patches = mesh.n_cells * len(patch_specs)
        colors = _distinct_element_colors(n_patches, element_colors)
        show_leg = n_patches <= 30
        traces = []
        el_centroids = np.stack([phys_pts[:, :, 0].mean(axis=1), phys_pts[:, :, 1].mean(axis=1)], axis=1)
        sub_centroids: dict[tuple[int, int | None], tuple[float, float]] = {}
        eff_sub_shrink = subtriangle_shrink if split_subcells else 0.0

        def _shrink_xy(x_arr: np.ndarray, y_arr: np.ndarray, cid: int, sid: int | None):
            sx, sy = x_arr.copy(), y_arr.copy()
            if eff_sub_shrink > 0.0:
                scx, scy = sub_centroids[(cid, sid)]
                sx = scx + (1.0 - eff_sub_shrink) * (sx - scx)
                sy = scy + (1.0 - eff_sub_shrink) * (sy - scy)
            if element_shrink > 0.0:
                ecx, ecy = float(el_centroids[cid, 0]), float(el_centroids[cid, 1])
                sx = ecx + (1.0 - element_shrink) * (sx - ecx)
                sy = ecy + (1.0 - element_shrink) * (sy - ecy)
            return sx, sy

        patch_idx = 0
        for cid in range(mesh.n_cells):
            for sid, pt_mask, tris_sub in patch_specs:
                px_raw = phys_pts[cid, pt_mask, 0]
                py_raw = phys_pts[cid, pt_mask, 1]
                pz_c = vals[cid, pt_mask]
                sub_centroids[(cid, sid)] = (float(px_raw.mean()), float(py_raw.mean()))
                px_c, py_c = _shrink_xy(px_raw, py_raw, cid, sid)

                label_c = f"Element {cid}.{sid}" if split_subcells else f"Element {cid}"
                traces.append(
                    go.Mesh3d(
                        x=px_c,
                        y=py_c,
                        z=pz_c,
                        i=tris_sub[:, 0],
                        j=tris_sub[:, 1],
                        k=tris_sub[:, 2],
                        color=colors[patch_idx],
                        name=label_c,
                        hovertemplate=(
                            f"{label_c}<br>x: %{{x:.4g}}<br>y: %{{y:.4g}}<br>{comp_label}: %{{z:.4g}}<extra></extra>"
                        ),
                        flatshading=False,
                        lighting=dict(ambient=0.55, diffuse=0.75, specular=0.2, roughness=0.6),
                        showscale=False,
                        showlegend=show_leg,
                    )
                )
                patch_idx += 1

        if show_element_edges:
            if split_subcells:
                sub_polys = _macro_subcell_polygons(mesh.cell_type, el.macro_mode)
                border_specs = [
                    (sid, _closed_polygon_ref_samples(poly, max(2, int(subdivisions) // 2)))
                    for sid, poly in enumerate(sub_polys)
                ]
            else:
                border_specs = [(None, _closed_polygon_ref_samples(mesh.ref_cell.vertices, subdivisions))]

            ex_all, ey_all, ez_all = [], [], []
            for sid, border_ref in border_specs:
                sub_arg = np.full(len(border_ref), sid, dtype=np.int64) if sid is not None else None
                edge_phys, edge_vals, _ = _extract_solution_component(space, u_h, border_ref, sub_arg, component)
                for cid in range(mesh.n_cells):
                    ex, ey = _shrink_xy(edge_phys[cid, :, 0], edge_phys[cid, :, 1], cid, sid)
                    ez = edge_vals[cid]
                    ex_all.extend(ex.tolist())
                    ey_all.extend(ey.tolist())
                    ez_all.extend(ez.tolist())
                    ex_all.append(None)
                    ey_all.append(None)
                    ez_all.append(None)
            traces.append(
                go.Scatter3d(
                    x=ex_all,
                    y=ey_all,
                    z=ez_all,
                    mode="lines",
                    line=dict(color="black", width=2),
                    name="Subtriangle edges" if split_subcells else "Element edges",
                    showlegend=False,
                )
            )

    scene_cfg: dict = dict(xaxis_title="x", yaxis_title="y", zaxis_title=comp_label)
    if isinstance(aspect, dict):
        scene_cfg["aspectmode"] = "manual"
        scene_cfg["aspectratio"] = dict(aspect)
    else:
        scene_cfg["aspectmode"] = aspect
    fig = go.Figure(data=traces)

    scene_cfg["camera"] = dict(projection=dict(type=projection))

    fig.update_layout(title=title, scene=scene_cfg, margin=dict(l=10, r=10, b=10, t=45))
    return fig


def plot_solution_matplotlib(
    space,
    u_h: np.ndarray,
    subdivisions: int = 6,
    title: str = "FEM Solution",
    kind: str = "3d",
    cmap: str = "viridis",
    show_mesh: bool = False,
    component: str = "value",
    ax=None,
):
    """Create a Matplotlib 3D trisurf or 2D tripcolor plot using exact per-cell sub-triangulation."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    if kind not in ("3d", "2d"):
        raise ValueError(f"Unknown plot kind '{kind}'. Use '3d' or '2d'.")
    if component not in _SOLUTION_COMPONENT_LABELS:
        raise ValueError(f"Unknown component '{component}'. Expected one of {tuple(_SOLUTION_COMPONENT_LABELS)}.")

    px, py, pz, tris = _triangulate_solution(space, u_h, subdivisions, component=component)
    comp_label = _SOLUTION_COMPONENT_LABELS[component][1]

    created_fig = ax is None
    if created_fig:
        fig = plt.figure(figsize=(6.8, 5.4))
        ax = fig.add_subplot(111, projection="3d" if kind == "3d" else None)
    else:
        fig = ax.get_figure()

    if kind == "3d":
        surf = ax.plot_trisurf(px, py, pz, triangles=tris, cmap=cmap, edgecolor="none", antialiased=True)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel(comp_label)
        if created_fig:
            fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.1)
    else:
        tpc = ax.tripcolor(px, py, pz, triangles=tris, shading="gouraud", cmap=cmap)
        if show_mesh:
            if space.geometry_map.is_affine:
                segs = space.mesh.points[space.mesh.edges]
            else:
                mesh = space.mesh
                int_e = np.where(~mesh.is_boundary_edge)[0]
                segs = [mesh.points[mesh.edges[int_e]]]
                s_sample = np.linspace(0.0, 1.0, 14)
                bnd_e = np.where(mesh.is_boundary_edge)[0]
                cp = mesh.edge_to_cells[bnd_e, 0]
                lep = mesh.edge_local_idx[bnd_e, 0]
                for le in range(mesh.ref_cell.n_edges):
                    m = lep == le
                    if not np.any(m):
                        continue
                    pts_b = space.geometry_map.evaluate(mesh, mesh.ref_cell.edge_map(le, s_sample), cp[m]).phys_pts
                    for row in pts_b:
                        segs.append(np.stack([row[:-1], row[1:]], axis=1))
                segs = np.concatenate(segs, axis=0)
            ax.add_collection(LineCollection(segs, colors="k", linewidths=0.45, alpha=0.45))
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(tpc, ax=ax, shrink=0.82)

    ax.set_title(title)
    if created_fig:
        fig.tight_layout()
    return fig


def plot_basis_matplotlib(
    element: "str | FiniteElement",
    basis_indices: Iterable[int] | None = None,
    subdivisions: int = 12,
    cols: int = 3,
    mesh=None,
    cell_index: int = 0,
    component: str = "value",
    cmap: str = "coolwarm",
    title: str | None = None,
):
    """Plot finite element basis functions in a 3D Matplotlib grid."""
    import matplotlib.pyplot as plt

    data = _build_basis_plot_data(element, basis_indices, subdivisions, mesh, cell_index, component)
    el = data["element"]
    indices = data["indices"]
    n_plots = len(indices)
    ncols = min(max(1, cols), n_plots)
    nrows = math.ceil(n_plots / ncols)

    fig = plt.figure(figsize=(4.2 * ncols, 3.6 * nrows))
    px, py, tris = data["px"], data["py"], data["tris"]
    wx, wy = data["wire"]

    for slot, k in enumerate(indices):
        ax = fig.add_subplot(nrows, ncols, slot + 1, projection="3d")
        z = data["fields"][:, k]
        ax.plot_trisurf(px, py, z, triangles=tris, cmap=cmap, edgecolor="none", alpha=0.92)
        ax.plot(wx, wy, np.zeros_like(wx), color="black", linewidth=1.2)
        for rx, ry in data["macro_rays"]:
            ax.plot(rx, ry, np.zeros_like(rx), color="black", linestyle="--", linewidth=0.9)
        dx, dy = data["dof_coords"][k]
        ax.scatter([dx], [dy], [0.0], color="black", s=24, depthshade=False)
        ax.set_title(f"$\\phi_{{{k}}}$ ({data['labels'][k]})", fontsize=10)
        ax.tick_params(labelsize=7)

    comp_label = "" if component == "value" else f" [{component}]"
    fig.suptitle(title or f"{el.name} Basis Functions (degree {el.degree}){comp_label}", fontsize=13)
    fig.tight_layout()
    return fig


def plot_basis_plotly(
    element: "str | FiniteElement",
    basis_indices: Iterable[int] | None = None,
    subdivisions: int = 12,
    cols: int = 3,
    mesh=None,
    cell_index: int = 0,
    component: str = "value",
    colorscale: str = "RdBu",
    title: str | None = None,
):
    """Plot interactive 3D Plotly subplots of finite element basis functions."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    data = _build_basis_plot_data(element, basis_indices, subdivisions, mesh, cell_index, component)
    el = data["element"]
    indices = data["indices"]
    n_plots = len(indices)
    ncols = min(max(1, cols), n_plots)
    nrows = math.ceil(n_plots / ncols)

    subplot_titles = [f"phi_{k} ({data['labels'][k]})" for k in indices]
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        specs=[[{"type": "scene"} for _ in range(ncols)] for _ in range(nrows)],
        subplot_titles=subplot_titles,
    )

    px, py, tris = data["px"], data["py"], data["tris"]
    wx, wy = data["wire"]

    for slot, k in enumerate(indices):
        r = slot // ncols + 1
        c = slot % ncols + 1
        z = data["fields"][:, k]
        fig.add_trace(
            go.Mesh3d(
                x=px,
                y=py,
                z=z,
                i=tris[:, 0],
                j=tris[:, 1],
                k=tris[:, 2],
                intensity=z,
                colorscale=colorscale,
                flatshading=False,
                lighting=dict(ambient=0.55, diffuse=0.75, specular=0.2, roughness=0.6),
                showscale=False,
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter3d(
                x=wx, y=wy, z=np.zeros_like(wx), mode="lines", line=dict(color="black", width=3), showlegend=False
            ),
            row=r,
            col=c,
        )
        for rx, ry in data["macro_rays"]:
            fig.add_trace(
                go.Scatter3d(
                    x=rx,
                    y=ry,
                    z=np.zeros_like(rx),
                    mode="lines",
                    line=dict(color="black", width=2, dash="dash"),
                    showlegend=False,
                ),
                row=r,
                col=c,
            )

    comp_label = "" if component == "value" else f" [{component}]"
    fig.update_layout(
        title=title or f"{el.name} Basis Functions (degree {el.degree}){comp_label}",
        height=max(380, 340 * nrows),
        margin=dict(l=10, r=10, b=10, t=60),
    )
    return fig


def plot_convergence_matplotlib(studies: dict[str, dict], norm: str = "L2", title: str = "Convergence Study", ax=None):
    """Plot log-log error vs mesh size h across multiple convergence_study dictionaries."""
    import matplotlib.pyplot as plt

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
    else:
        fig = ax.get_figure()

    for label, study in studies.items():
        h = np.asarray(study["h"], dtype=np.float64)
        errs = np.asarray(study["errors"][norm], dtype=np.float64)
        rates = study["rates"].get(norm, [])
        rate_str = f" (rate={rates[-1]:.2f})" if rates else ""
        ax.loglog(h, errs, marker="o", linewidth=1.8, label=f"{label}{rate_str}")

    ax.invert_xaxis()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.set_xlabel("Mesh size h")
    ax.set_ylabel(f"{norm} error")
    ax.set_title(title)
    ax.legend(fontsize=9)
    if created_fig:
        fig.tight_layout()
    return fig
