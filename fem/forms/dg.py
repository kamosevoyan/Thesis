"""Symmetric Interior Penalty Discontinuous Galerkin (SIPG) Poisson formulation."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix

from fem.forms.bilinear import PoissonForm
from fem.forms.linear import ScalarOrFn, SourceLinearForm, eval_scalar_field
from fem.reference.quadrature import gauss_legendre_1d, get_quadrature


class DGPoissonSIPGForm:
    """Symmetric Interior Penalty Galerkin (SIPG) solver form for 2D triangular Poisson problems.

    Fixes M3 (true inradius r = 2*Area/Perimeter), M4 (guaranteed consistent outward normals
    and matched facet quadrature points), and M5 (exact facet-tag classification).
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

        q_order = quad_order if quad_order is not None else max(2 * el.degree + 1, 4)
        q_vol = get_quadrature("triangle", q_order, macro=False)
        cell_idx = np.arange(mesh.n_cells, dtype=np.int64)

        geom = space.geometry_map.evaluate(mesh, q_vol.points, cell_idx)
        tab = el.tabulate(q_vol.points, max_deriv=1)
        basis = el.pushforward(tab, geom, mesh, cell_idx, is_affine=space.geometry_map.is_affine)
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
            normals = mesh.facet_outward_normals[int_edges]  # outward from cp!
            lengths = mesh.edge_lengths[int_edges]

            if inradii is not None:
                h_e = np.minimum(inradii[cp], inradii[cn])
            else:
                h_e = lengths

            # Align 1D quadrature parameter s on cn so F_p(s_p) == F_n(s_n)
            sp_sign = mesh.cell_edge_signs[cp, lep]
            sn_sign = mesh.cell_edge_signs[cn, len_]
            flip_n = sp_sign != sn_sign

            # Evaluate physical basis & gradients along each interior edge
            n_int = len(int_edges)
            n_q1 = len(s)
            vp = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
            gp = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
            vn = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
            gn = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)

            for le in range(3):
                ref_s = ref_cell.edge_map(le, s)
                ref_s_rev = ref_cell.edge_map(le, 1.0 - s)

                mp = lep == le
                if np.any(mp):
                    c_sub = cp[mp]
                    g_p = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                    t_p = el.tabulate(ref_s, max_deriv=1)
                    bp = el.pushforward(t_p, g_p, mesh, c_sub, is_affine=space.geometry_map.is_affine)
                    vp[mp] = bp.values
                    gp[mp] = bp.grads

                for flipped, r_pts in ((False, ref_s), (True, ref_s_rev)):
                    mn = (len_ == le) & (flip_n == flipped)
                    if np.any(mn):
                        c_sub = cn[mn]
                        g_n = space.geometry_map.evaluate(mesh, r_pts, c_sub)
                        t_n = el.tabulate(r_pts, max_deriv=1)
                        bn = el.pushforward(t_n, g_n, mesh, c_sub, is_affine=space.geometry_map.is_affine)
                        vn[mn] = bn.values
                        gn[mn] = bn.grads

            # Normal derivatives along outward normal n^+ from cell_p
            dnp = np.einsum("eqia,ea->eqi", gp, normals)
            dnn = np.einsum("eqia,ea->eqi", gn, normals)
            w_ds = lengths[:, None] * w1d[None, :]
            pen = self.penalty / h_e

            # Bilinear blocks (trial i, test j):
            # -0.5 * {{du/dn}} [[v]] - 0.5 * [[u]] {{dv/dn}} + pen * [[u]][[v]]
            # ++ (cp, cp): -0.5 dnp*vp - 0.5 vp*dnp + pen vp*vp
            K_pp = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vp, w_ds)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnp, w_ds)
                + pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vp, vp, w_ds)
            )
            # +- (cp, cn): u on cp, v on cn -> [[v]] = -vn, {{dv/dn}} = +0.5 dnn
            # consistency: -0.5 * dnp * (-vn) = +0.5 dnp * vn
            # symmetry:    -0.5 * vp * dnn
            # penalty:     -pen * vp * vn
            K_pn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vn, w_ds)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnn, w_ds)
                - pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vp, vn, w_ds)
            )
            # -+ (cn, cp): u on cn, v on cp -> [[u]] = -un, {{du/dn}} = +0.5 dnn
            K_np = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vp, w_ds)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnp, w_ds)
                - pen[:, None, None] * np.einsum("eqi,eqj,eq->eij", vn, vp, w_ds)
            )
            # -- (cn, cn): u on cn, v on cn -> +0.5 dnn*vn + 0.5 vn*dnn + pen vn*vn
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
            normals = mesh.facet_outward_normals[dir_edges]
            lengths = mesh.edge_lengths[dir_edges]
            h_e = inradii[cp] if inradii is not None else lengths
            pen = self.penalty / h_e
            w_ds = lengths[:, None] * w1d[None, :]

            for le in range(3):
                m = lep == le
                if not np.any(m):
                    continue
                c_sub = cp[m]
                ref_s = ref_cell.edge_map(le, s)
                geom_b = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                tab_b = el.tabulate(ref_s, max_deriv=1)
                bb = el.pushforward(tab_b, geom_b, mesh, c_sub, is_affine=space.geometry_map.is_affine)

                vb = bb.values
                dnb = np.einsum("eqia,ea->eqi", bb.grads, normals[m])
                wm = w_ds[m]
                pm = pen[m]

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
            lengths = mesh.edge_lengths[neu_edges]
            w_ds = lengths[:, None] * w1d[None, :]
            for le in range(3):
                m = lep == le
                if not np.any(m):
                    continue
                c_sub = cp[m]
                ref_s = ref_cell.edge_map(le, s)
                geom_b = space.geometry_map.evaluate(mesh, ref_s, c_sub)
                tab_b = el.tabulate(ref_s, max_deriv=0)
                bb = el.pushforward(tab_b, geom_b, mesh, c_sub, is_affine=space.geometry_map.is_affine)
                gn_vals = eval_scalar_field(self.g_neumann, geom_b.phys_pts)
                b_neu = np.einsum("eq,eqi,eq->ei", gn_vals, bb.values, w_ds[m])
                np.add.at(b, cdofs[c_sub].ravel(), b_neu.ravel())

        A = csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(space.n_dofs, space.n_dofs),
            dtype=np.float64,
        )
        return A, b
