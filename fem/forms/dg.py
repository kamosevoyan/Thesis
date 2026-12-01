"""Symmetric Interior Penalty Discontinuous Galerkin (SIPG) Poisson formulation."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix

from fem.forms.bilinear import PoissonForm
from fem.forms.linear import ScalarOrFn, SourceLinearForm, eval_scalar_field
from fem.reference.quadrature import gauss_legendre_1d, get_quadrature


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
    """Symmetric Interior Penalty Galerkin (SIPG) solver form for 2D triangular Poisson problems.

    Fixes M3 (true inradius r = 2*Area/Perimeter), M4 (guaranteed consistent outward normals
    and matched facet quadrature points), and M5 (exact facet-tag classification), and uses
    exact curved facet normals and arc-length Jacobians on isoparametric meshes (order >= 2).
    """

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
        if mesh.dim != 2 or mesh.cell_type != "triangle":
            raise NotImplementedError("DGPoissonSIPGForm currently supports 2D triangles.")
        if not (el.dof_layout.discontinuous or el.is_nonconforming):
            raise ValueError(
                f"DGPoissonSIPGForm requires a discontinuous or nonconforming element "
                f"(e.g. 'DG_P1', 'CR', 'Morley'), got '{el.name}'."
            )

        is_affine = space.geometry_map.is_affine
        q_order = quad_order if quad_order is not None else max(2 * el.degree + 1, 4)
        q_vol = get_quadrature("triangle", q_order, macro=False)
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
            inradii = mesh.triangle_inradii()
        elif self.length_measure == "edge_length":
            inradii = None
        else:
            raise ValueError(f"Unknown length_measure '{self.length_measure}'.")

        # 2. Interior facets (consistent outward normal from cell_p = edge_to_cells[:, 0])
        q1d = gauss_legendre_1d(q_order)
        s = q1d.points[:, 0]
        w1d = q1d.weights
        ref_cell = mesh.ref_cell

        int_edges = np.where(~mesh.is_boundary_edge)[0]
        if len(int_edges) > 0:
            cp = mesh.edge_to_cells[int_edges, 0]
            cn = mesh.edge_to_cells[int_edges, 1]
            lep = mesh.edge_local_idx[int_edges, 0]
            len_ = mesh.edge_local_idx[int_edges, 1]
            chord_normals = mesh.facet_outward_normals[int_edges]  # outward from cp!
            chord_lengths = mesh.edge_lengths[int_edges]

            # Align 1D quadrature parameter s on cn so F_p(s_p) == F_n(s_n)
            sp_sign = mesh.cell_edge_signs[cp, lep]
            sn_sign = mesh.cell_edge_signs[cn, len_]
            flip_n = sp_sign != sn_sign

            # Evaluate physical basis, gradients, curved normals, and arc-length weights
            n_int = len(int_edges)
            n_q1 = len(s)
            vp = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
            gp = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
            vn = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
            gn = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
            n_q = np.empty((n_int, n_q1, 2), dtype=np.float64)
            w_ds = np.empty((n_int, n_q1), dtype=np.float64)
            arc_lengths = np.empty(n_int, dtype=np.float64)

            for le in range(3):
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

            if inradii is not None:
                h_e = np.minimum(inradii[cp], inradii[cn])
            else:
                h_e = arc_lengths

            # Normal derivatives along point-varying outward normal n^+ from cell_p
            dnp = np.einsum("eqia,eqa->eqi", gp, n_q)
            dnn = np.einsum("eqia,eqa->eqi", gn, n_q)
            pen = self.penalty / h_e

            # Bilinear blocks (trial i, test j):
            # -0.5 * {{du/dn}} [[v]] - 0.5 * [[u]] {{dv/dn}} + pen * [[u]][[v]]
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

        # 3. Dirichlet boundary facets (matched strictly via mesh.facet_tags!)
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

            for le in range(3):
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
            for le in range(3):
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
