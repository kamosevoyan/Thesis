"""Discontinuous Galerkin Poisson formulations (SIPG and P0-P1 RDG-SIPG) for 2D triangles and quads."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix

from fem.forms.bilinear import PoissonForm
from fem.forms.linear import ScalarOrFn, SourceLinearForm, eval_scalar_field
from fem.reference.quadrature import gauss_legendre_1d, get_quadrature, recommended_quad_order, validate_quad_order


def _cell_inradii_2d(mesh) -> np.ndarray:
    """Characteristic 2D cell length 2 * Area / Perimeter (exact inradius on triangles)."""
    perim = mesh.edge_lengths[mesh.cell_to_edges].sum(axis=1)
    return 2.0 * mesh.cell_measures / perim


def _facet_geometry_2d(
    geom,
    local_edge: int,
    ref_cell,
    chord_normals: np.ndarray,
    chord_lengths: np.ndarray,
    w1d: np.ndarray,
    is_affine: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-quadrature-point outward unit normals, arc-length weights, and arc lengths."""
    if is_affine:
        n_q = np.broadcast_to(chord_normals[:, None, :], (len(chord_lengths), len(w1d), 2))
        w_ds = chord_lengths[:, None] * w1d[None, :]
        return n_q, w_ds, chord_lengths

    a_v, b_v = ref_cell.local_edges[local_edge]
    dxi_ds = ref_cell.vertices[b_v] - ref_cell.vertices[a_v]
    dx_ds = np.einsum("cqab,b->cqa", geom.J, dxi_ds)
    ds_det = np.linalg.norm(dx_ds, axis=-1)
    t_hat = dx_ds / ds_det[..., None]
    n_cand = np.stack([t_hat[..., 1], -t_hat[..., 0]], axis=-1)
    dot = np.sum(n_cand * chord_normals[:, None, :], axis=-1, keepdims=True)
    n_q = np.where(dot >= 0.0, n_cand, -n_cand)
    w_ds = ds_det * w1d[None, :]
    arc_lengths = np.sum(w_ds, axis=1)
    return n_q, w_ds, arc_lengths


class DGPoissonSIPGForm:
    """Symmetric Interior Penalty Galerkin (SIPG) solver form for 2D triangular and quad Poisson problems."""

    required_deriv: int = 1

    def __init__(
        self,
        penalty: float = 10.0,
        f: ScalarOrFn = 0.0,
        dirichlet_tags: tuple[str, ...] = ("boundary",),
        neumann_tags: tuple[str, ...] = (),
        g_dirichlet: ScalarOrFn = 0.0,
        g_neumann: ScalarOrFn = 0.0,
        length_measure: str = "inradius",
    ) -> None:
        if float(penalty) <= 0.0:
            raise ValueError(f"DGPoissonSIPGForm penalty must be > 0, got {penalty}.")
        if length_measure not in ("inradius", "edge_length"):
            raise ValueError(f"Unknown length_measure '{length_measure}'. Use 'inradius' or 'edge_length'.")
        self.penalty = float(penalty)
        self.f = f
        self.dirichlet_tags = tuple(dirichlet_tags)
        self.neumann_tags = tuple(neumann_tags)
        self.g_dirichlet = g_dirichlet
        self.g_neumann = g_neumann
        self.length_measure = length_measure

    def assemble(self, space, quad_order: int | None = None) -> tuple[csc_matrix, np.ndarray]:
        mesh = space.mesh
        el = space.element
        if mesh.dim != 2 or mesh.cell_type not in ("triangle", "quad"):
            raise NotImplementedError("DGPoissonSIPGForm currently supports 2D triangles and quads.")
        if not (el.dof_layout.discontinuous or el.is_nonconforming):
            raise ValueError(
                f"DGPoissonSIPGForm requires a discontinuous or nonconforming element "
                f"(e.g. 'DG_P1', 'DG_P2', 'CR', 'Morley'), got '{el.name}'."
            )
        if el.degree < 1:
            raise ValueError(
                f"DGPoissonSIPGForm requires element degree >= 1 (got '{el.name}' with degree={el.degree}); "
                "use 'DGPoissonRDGP0Form' for piecewise-constant DG elements."
            )
        for tag in (*self.dirichlet_tags, *self.neumann_tags):
            if tag not in mesh.facet_tags:
                raise KeyError(f"Unknown boundary tag '{tag}' in DGPoissonSIPGForm. Available: {list(mesh.facet_tags)}")

        is_affine = space.geometry_map.is_affine
        q_order = (
            validate_quad_order(quad_order, min_order=1, context="DGPoissonSIPGForm.assemble")
            if quad_order is not None
            else recommended_quad_order(
                el, required_deriv=1, geometry_map=space.geometry_map, base_order=max(2 * el.degree + 1, 4)
            )
        )
        q_vol = get_quadrature(mesh.cell_type, q_order, macro=False)
        cell_idx = np.arange(mesh.n_cells, dtype=np.int64)

        geom = space.geometry_map.evaluate(mesh, q_vol.points, cell_idx)
        tab = el.tabulate(q_vol.points, max_deriv=1)
        basis = el.pushforward(tab, geom, mesh, cell_idx, is_affine=is_affine, geometry_map=space.geometry_map)
        w_det = geom.abs_det_J * q_vol.weights[None, :]

        # 1. Volume stiffness + volume source
        K_vol = PoissonForm().element_matrices(basis, w_det)
        b_vol = SourceLinearForm(self.f).element_vectors(basis, geom.phys_pts, w_det)

        n_loc = el.n_dofs
        cdofs = space.cell_dofs
        rows_list = [np.repeat(cdofs, n_loc, axis=1).ravel()]
        cols_list = [np.tile(cdofs, (1, n_loc)).ravel()]
        vals_list = [K_vol.ravel()]

        b = np.zeros(space.n_dofs, dtype=np.float64)
        np.add.at(b, cdofs.ravel(), b_vol.ravel())

        # Characteristic length per cell for penalty scaling
        if self.length_measure == "inradius":
            inradii = _cell_inradii_2d(mesh)
        elif self.length_measure == "edge_length":
            inradii = None
        else:
            raise ValueError(f"Unknown length_measure '{self.length_measure}'.")

        # 2. Interior facets (consistent outward normal from cell_p = edge_to_cells[:, 0])
        q1d = gauss_legendre_1d(q_order)
        s = q1d.points[:, 0]
        w1d = q1d.weights
        ref_cell = mesh.ref_cell
        n_le = ref_cell.n_edges

        int_edges = np.where(~mesh.is_boundary_edge)[0]
        if len(int_edges) > 0:
            cp = mesh.edge_to_cells[int_edges, 0]
            cn = mesh.edge_to_cells[int_edges, 1]
            lep = mesh.edge_local_idx[int_edges, 0]
            len_ = mesh.edge_local_idx[int_edges, 1]
            chord_normals = mesh.facet_outward_normals[int_edges]
            chord_lengths = mesh.edge_lengths[int_edges]

            # Align 1D quadrature parameter s on cn so F_p(s_p) == F_n(s_n)
            sp_sign = mesh.cell_edge_signs[cp, lep]
            sn_sign = mesh.cell_edge_signs[cn, len_]
            flip_n = sp_sign != sn_sign

            n_int = len(int_edges)
            n_q1 = len(s)
            vp = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
            gp = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
            vn = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
            gn = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
            n_q = np.empty((n_int, n_q1, 2), dtype=np.float64)
            w_ds = np.empty((n_int, n_q1), dtype=np.float64)
            arc_lengths = np.empty(n_int, dtype=np.float64)

            for le in range(n_le):
                ref_s = ref_cell.edge_map(le, s)
                ref_s_rev = ref_cell.edge_map(le, 1.0 - s)

                mp = lep == le
                if np.any(mp):
                    c_sub = cp[mp]
                    g_p = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                    t_p = el.tabulate(ref_s, max_deriv=1)
                    bp = el.pushforward(t_p, g_p, mesh, c_sub, is_affine=is_affine, geometry_map=space.geometry_map)
                    vp[mp] = bp.values
                    gp[mp] = bp.grads
                    n_sub, w_sub, arc_sub = _facet_geometry_2d(
                        g_p, le, ref_cell, chord_normals[mp], chord_lengths[mp], w1d, is_affine
                    )
                    n_q[mp] = n_sub
                    w_ds[mp] = w_sub
                    arc_lengths[mp] = arc_sub

                for flipped, r_pts in ((False, ref_s), (True, ref_s_rev)):
                    mn = (len_ == le) & (flip_n == flipped)
                    if np.any(mn):
                        c_sub = cn[mn]
                        g_n = space.geometry_map.evaluate(mesh, r_pts, c_sub)
                        t_n = el.tabulate(r_pts, max_deriv=1)
                        bn = el.pushforward(t_n, g_n, mesh, c_sub, is_affine=is_affine, geometry_map=space.geometry_map)
                        vn[mn] = bn.values
                        gn[mn] = bn.grads

            h_e = np.minimum(inradii[cp], inradii[cn]) if inradii is not None else arc_lengths
            dnp = np.einsum("eqia,eqa->eqi", gp, n_q)
            dnn = np.einsum("eqia,eqa->eqi", gn, n_q)
            pen = self.penalty / h_e

            K_pp = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vp, w_ds)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnp, w_ds)
                + pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vp, vp, w_ds)
            )
            K_pn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vn, w_ds)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnn, w_ds)
                - pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vp, vn, w_ds)
            )
            K_np = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vp, w_ds)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnp, w_ds)
                - pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vn, vp, w_ds)
            )
            K_nn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vn, w_ds)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnn, w_ds)
                + pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vn, vn, w_ds)
            )

            dp = cdofs[cp]
            dn = cdofs[cn]
            for r_d, c_d, blk in ((dp, dp, K_pp), (dp, dn, K_pn), (dn, dp, K_np), (dn, dn, K_nn)):
                rows_list.append(np.repeat(r_d, n_loc, axis=1).ravel())
                cols_list.append(np.tile(c_d, (1, n_loc)).ravel())
                vals_list.append(blk.ravel())

        # 3. Dirichlet boundary facets
        dir_mask = np.zeros(mesh.n_edges, dtype=bool)
        for tag in self.dirichlet_tags:
            if tag not in mesh.facet_tags:
                raise KeyError(f"Unknown Dirichlet facet tag '{tag}'.")
            dir_mask |= mesh.facet_tags[tag] & mesh.is_boundary_edge
        dir_edges = np.where(dir_mask)[0]

        if len(dir_edges) > 0:
            cp = mesh.edge_to_cells[dir_edges, 0]
            lep = mesh.edge_local_idx[dir_edges, 0]
            chord_normals = mesh.facet_outward_normals[dir_edges]
            chord_lengths = mesh.edge_lengths[dir_edges]

            for le in range(n_le):
                m = lep == le
                if not np.any(m):
                    continue
                c_sub = cp[m]
                ref_s = ref_cell.edge_map(le, s)
                geom_b = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                tab_b = el.tabulate(ref_s, max_deriv=1)
                bb = el.pushforward(tab_b, geom_b, mesh, c_sub, is_affine=is_affine, geometry_map=space.geometry_map)
                n_sub, wm, arc_sub = _facet_geometry_2d(
                    geom_b, le, ref_cell, chord_normals[m], chord_lengths[m], w1d, is_affine
                )
                hm = inradii[c_sub] if inradii is not None else arc_sub
                pm = self.penalty / hm

                vb = bb.values
                dnb = np.einsum("eqia,eqa->eqi", bb.grads, n_sub)

                K_dir = (
                    -np.einsum("eqi,eqj,eq->eij", dnb, vb, wm)
                    - np.einsum("eqi,eqj,eq->eij", vb, dnb, wm)
                    + pm[:, None, None] * np.einsum("eqi,eqj,eq->eij", vb, vb, wm)
                )
                g_vals = eval_scalar_field(self.g_dirichlet, geom_b.phys_pts)
                b_dir = -np.einsum("eq,eqi,eq->ei", g_vals, dnb, wm) + pm[:, None] * np.einsum(
                    "eq,eqi,eq->ei", g_vals, vb, wm
                )
                d_sub = cdofs[c_sub]
                rows_list.append(np.repeat(d_sub, n_loc, axis=1).ravel())
                cols_list.append(np.tile(d_sub, (1, n_loc)).ravel())
                vals_list.append(K_dir.ravel())
                np.add.at(b, d_sub.ravel(), b_dir.ravel())

        # 4. Neumann boundary facets
        neu_mask = np.zeros(mesh.n_edges, dtype=bool)
        for tag in self.neumann_tags:
            if tag not in mesh.facet_tags:
                raise KeyError(f"Unknown Neumann facet tag '{tag}'.")
            neu_mask |= mesh.facet_tags[tag] & mesh.is_boundary_edge
        neu_edges = np.where(neu_mask)[0]

        if len(neu_edges) > 0:
            cp = mesh.edge_to_cells[neu_edges, 0]
            lep = mesh.edge_local_idx[neu_edges, 0]
            chord_normals = mesh.facet_outward_normals[neu_edges]
            chord_lengths = mesh.edge_lengths[neu_edges]
            for le in range(n_le):
                m = lep == le
                if not np.any(m):
                    continue
                c_sub = cp[m]
                ref_s = ref_cell.edge_map(le, s)
                geom_b = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                tab_b = el.tabulate(ref_s, max_deriv=0)
                bb = el.pushforward(tab_b, geom_b, mesh, c_sub, is_affine=is_affine, geometry_map=space.geometry_map)
                _, wm, _ = _facet_geometry_2d(geom_b, le, ref_cell, chord_normals[m], chord_lengths[m], w1d, is_affine)
                gn_vals = eval_scalar_field(self.g_neumann, geom_b.phys_pts)
                b_neu = np.einsum("eq,eqi,eq->ei", gn_vals, bb.values, wm)
                np.add.at(b, cdofs[c_sub].ravel(), b_neu.ravel())

        A = csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(space.n_dofs, space.n_dofs),
            dtype=np.float64,
        )
        return A, b


class DGPoissonRDGP0Form:
    """BC-agnostic Reconstructed DG (P0-P1 SIPG) Poisson form for 2D triangular and quad DG_P0 spaces.

    Reconstructs a piecewise-linear function u_tilde_T(x) = u_T + g_T . (x - x_T) purely
    from interior cell neighbors, then projects the volume and interior-facet P1 SIPG
    operator onto DG_P0:
        A = P^T A_1 P,   b = P^T b_1
    External linear forms (SourceLinearForm, NeumannBC) and boundary conditions
    (DirichletBC with method="penalty" or "auto") can be applied directly to (A, b).
    """

    required_deriv: int = 0

    def __init__(self, penalty: float = 10.0, f: ScalarOrFn = 0.0) -> None:
        if float(penalty) <= 0.0:
            raise ValueError(f"DGPoissonRDGP0Form penalty must be > 0, got {penalty}.")
        self.penalty = float(penalty)
        self.f = f

    def assemble(self, space, quad_order: int | None = None) -> tuple[csc_matrix, np.ndarray]:
        mesh = space.mesh
        el = space.element
        if mesh.dim != 2 or mesh.cell_type not in ("triangle", "quad"):
            raise NotImplementedError("DGPoissonRDGP0Form currently supports 2D triangles and quads.")
        if not el.dof_layout.discontinuous or el.degree != 0 or el.n_dofs != 1:
            raise ValueError(
                f"DGPoissonRDGP0Form requires a scalar piecewise-constant DG element "
                f"('DG_P0'/'DG_Q0' with degree=0, n_dofs=1), got '{el.name}' (degree={el.degree})."
            )

        is_affine = space.geometry_map.is_affine
        q_order = (
            validate_quad_order(quad_order, min_order=1, context="DGPoissonRDGP0Form.assemble")
            if quad_order is not None
            else recommended_quad_order(el, required_deriv=0, geometry_map=space.geometry_map, base_order=4)
        )
        q_vol = get_quadrature(mesh.cell_type, q_order, macro=False)
        n_c = mesh.n_cells
        n_d = space.n_dofs
        cell_idx = np.arange(n_c, dtype=np.int64)
        cdofs = space.cell_dofs[:, 0]
        ref_cell = mesh.ref_cell
        n_le = ref_cell.n_edges

        geom = space.geometry_map.evaluate(mesh, q_vol.points, cell_idx)
        w_det = geom.abs_det_J * q_vol.weights[None, :]
        cell_areas = np.sum(w_det, axis=1)
        centroids = np.einsum("cq,cqa->ca", w_det, geom.phys_pts) / cell_areas[:, None]

        # ------------------------------------------------------------------
        # 1. Interior-only weighted least-squares gradient reconstruction:
        #    g_T = G_T u   (exact for all P1 functions, independent of BCs)
        # ------------------------------------------------------------------
        int_edges = np.where(~mesh.is_boundary_edge)[0]
        adj: list[list[int]] = [[] for _ in range(n_c)]
        if len(int_edges) > 0:
            cp_all = mesh.edge_to_cells[int_edges, 0]
            cn_all = mesh.edge_to_cells[int_edges, 1]
            for c0, c1 in zip(cp_all, cn_all):
                adj[int(c0)].append(int(c1))
                adj[int(c1)].append(int(c0))

        p_rows: list[np.ndarray] = [3 * cell_idx]
        p_cols: list[np.ndarray] = [cdofs]
        p_vals: list[np.ndarray] = [np.ones(n_c, dtype=np.float64)]

        # Fast path: interior cells with full n_le edge neighbors (3 for tri, 4 for quad)
        is_full_int = np.array([len(a) == n_le for a in adj], dtype=bool)
        if np.any(is_full_int):
            c_int = cell_idx[is_full_int]
            nbrs = np.array([adj[c] for c in c_int], dtype=np.int64)  # (N_i, n_le)
            dx = centroids[nbrs] - centroids[c_int, None, :]  # (N_i, n_le, 2)
            dist = np.linalg.norm(dx, axis=-1, keepdims=True)
            D = dx / dist
            w_scale = 1.0 / dist[..., 0]

            DTD = np.einsum("cki,ckj->cij", D, D)
            det = DTD[:, 0, 0] * DTD[:, 1, 1] - DTD[:, 0, 1] * DTD[:, 1, 0]
            inv_DTD = np.zeros_like(DTD)
            good = np.abs(det) > 1e-14
            inv_DTD[good, 0, 0] = DTD[good, 1, 1] / det[good]
            inv_DTD[good, 1, 1] = DTD[good, 0, 0] / det[good]
            inv_DTD[good, 0, 1] = -DTD[good, 0, 1] / det[good]
            inv_DTD[good, 1, 0] = -DTD[good, 1, 0] / det[good]
            R = np.einsum("cab,ckb->cak", inv_DTD, D)  # (N_i, 2, n_le)

            d_self = cdofs[c_int]
            for k in range(n_le):
                d_nbr = cdofs[nbrs[:, k]]
                ws = w_scale[:, k]
                for a in (0, 1):
                    coef = R[:, a, k] * ws
                    row = 3 * c_int + (a + 1)
                    p_rows.extend([row, row])
                    p_cols.extend([d_nbr, d_self])
                    p_vals.extend([coef, -coef])

        # Boundary / corner cells: augment with 2nd-ring neighbors so stencil has >= 3 cells
        bnd_cells = cell_idx[~is_full_int]
        if len(bnd_cells) > 0:
            b_rows, b_cols, b_vals = [], [], []
            for c in bnd_cells:
                c_int_id = int(c)
                stencil = list(adj[c_int_id])
                if len(stencil) < 3:
                    seen = {c_int_id, *stencil}
                    for n1 in list(stencil):
                        for n2 in adj[n1]:
                            if n2 not in seen:
                                seen.add(n2)
                                stencil.append(n2)
                if len(stencil) < 2:
                    continue
                nbrs = np.asarray(stencil, dtype=np.int64)
                dx = centroids[nbrs] - centroids[c_int_id]
                dist = np.linalg.norm(dx, axis=1, keepdims=True)
                D = dx / dist
                DTD = D.T @ D
                det = DTD[0, 0] * DTD[1, 1] - DTD[0, 1] * DTD[1, 0]
                if abs(det) <= 1e-14:
                    continue
                inv_DTD = np.array([[DTD[1, 1], -DTD[0, 1]], [-DTD[1, 0], DTD[0, 0]]]) / det
                R = inv_DTD @ D.T
                ws = 1.0 / dist[:, 0]
                d_self = int(cdofs[c_int_id])
                for k, nb in enumerate(nbrs):
                    d_nb = int(cdofs[nb])
                    for a in (0, 1):
                        coef = float(R[a, k] * ws[k])
                        row = 3 * c_int_id + (a + 1)
                        b_rows.extend([row, row])
                        b_cols.extend([d_nb, d_self])
                        b_vals.extend([coef, -coef])
            if b_vals:
                p_rows.append(np.asarray(b_rows, dtype=np.int64))
                p_cols.append(np.asarray(b_cols, dtype=np.int64))
                p_vals.append(np.asarray(b_vals, dtype=np.float64))

        P = coo_matrix(
            (np.concatenate(p_vals), (np.concatenate(p_rows), np.concatenate(p_cols))),
            shape=(3 * n_c, n_d),
            dtype=np.float64,
        ).tocsc()

        # ------------------------------------------------------------------
        # 2. Assemble volume + interior-facet P1 SIPG (A1, b1)
        # ------------------------------------------------------------------
        n_p1 = 3 * n_c
        p1_dofs = np.stack([3 * cell_idx, 3 * cell_idx + 1, 3 * cell_idx + 2], axis=1)

        rows1 = [3 * cell_idx + 1, 3 * cell_idx + 2]
        cols1 = [3 * cell_idx + 1, 3 * cell_idx + 2]
        vals1 = [cell_areas, cell_areas]

        b1 = np.zeros(n_p1, dtype=np.float64)
        if self.f != 0.0:
            f_vals = np.broadcast_to(
                np.asarray(eval_scalar_field(self.f, geom.phys_pts), dtype=np.float64), w_det.shape
            )
            dx_vol = geom.phys_pts - centroids[:, None, :]
            phi_vol = np.concatenate([np.ones((*w_det.shape, 1)), dx_vol], axis=-1)
            b1_elem = np.einsum("cq,cqi,cq->ci", f_vals, phi_vol, w_det)
            np.add.at(b1, p1_dofs.ravel(), b1_elem.ravel())

        inradii = _cell_inradii_2d(mesh)
        q1d = gauss_legendre_1d(q_order)
        s = q1d.points[:, 0]
        w1d = q1d.weights

        if len(int_edges) > 0:
            cp = mesh.edge_to_cells[int_edges, 0]
            cn = mesh.edge_to_cells[int_edges, 1]
            lep = mesh.edge_local_idx[int_edges, 0]
            chord_normals = mesh.facet_outward_normals[int_edges]
            chord_lengths = mesh.edge_lengths[int_edges]

            n_int = len(int_edges)
            n_q1 = len(s)
            pts_q = np.empty((n_int, n_q1, 2), dtype=np.float64)
            n_q = np.empty((n_int, n_q1, 2), dtype=np.float64)
            w_ds = np.empty((n_int, n_q1), dtype=np.float64)

            for le in range(n_le):
                mp = lep == le
                if np.any(mp):
                    c_sub = cp[mp]
                    ref_s = ref_cell.edge_map(le, s)
                    g_p = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                    pts_q[mp] = g_p.phys_pts
                    n_sub, w_sub, _ = _facet_geometry_2d(
                        g_p, le, ref_cell, chord_normals[mp], chord_lengths[mp], w1d, is_affine
                    )
                    n_q[mp] = n_sub
                    w_ds[mp] = w_sub

            vp = np.concatenate([np.ones((n_int, n_q1, 1)), pts_q - centroids[cp, None, :]], axis=-1)
            vn = np.concatenate([np.ones((n_int, n_q1, 1)), pts_q - centroids[cn, None, :]], axis=-1)
            dnp = np.concatenate([np.zeros((n_int, n_q1, 1)), n_q], axis=-1)
            dnn = dnp

            h_e = np.minimum(inradii[cp], inradii[cn])
            pen = self.penalty / h_e

            K_pp = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vp, w_ds)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnp, w_ds)
                + pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vp, vp, w_ds)
            )
            K_pn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vn, w_ds)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnn, w_ds)
                - pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vp, vn, w_ds)
            )
            K_np = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vp, w_ds)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnp, w_ds)
                - pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vn, vp, w_ds)
            )
            K_nn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vn, w_ds)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnn, w_ds)
                + pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vn, vn, w_ds)
            )

            dp = p1_dofs[cp]
            dn = p1_dofs[cn]
            for r_d, c_d, blk in ((dp, dp, K_pp), (dp, dn, K_pn), (dn, dp, K_np), (dn, dn, K_nn)):
                rows1.append(np.repeat(r_d, 3, axis=1).ravel())
                cols1.append(np.tile(c_d, (1, 3)).ravel())
                vals1.append(blk.ravel())

        A1 = coo_matrix(
            (np.concatenate(vals1), (np.concatenate(rows1), np.concatenate(cols1))),
            shape=(n_p1, n_p1),
            dtype=np.float64,
        ).tocsc()

        # 3. Project onto DG_P0
        A = (P.T @ A1 @ P).tocsc()
        b = P.T @ b1
        return A, b
