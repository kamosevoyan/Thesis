"""Discontinuous Galerkin Poisson formulations (SIPG and P0-P1 RDG-SIPG) for 2D triangles and quads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix

from fem.forms.bilinear import PoissonForm, eval_normal_flux_and_kappa
from fem.forms.linear import LinearForm, SourceLinearForm, eval_scalar_field
from fem.reference.quadrature import gauss_legendre_1d, get_quadrature, recommended_quad_order, validate_quad_order

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Literal, TypeAlias

    from fem.elements.base import FiniteElement
    from fem.mesh.mesh import Mesh
    from fem.reference.cells import ReferenceCell
    from fem.space.function_space import FunctionSpace
    from fem.transforms.curves import BoundaryCurve
    from fem.transforms.geometry import GeometryData
    from fem.typing import CoeffOrTensor, FloatArray, IntArray, ScalarOrFn

    InterfaceNormalSpec: TypeAlias = (
        Sequence[float] | FloatArray | Callable[..., tuple[FloatArray, FloatArray] | FloatArray] | BoundaryCurve | None
    )


def _cell_inradii_2d(mesh: Mesh) -> FloatArray:
    """Characteristic 2D cell length 2 * Area / Perimeter (exact inradius on triangles)."""
    perim = mesh.edge_lengths[mesh.cell_to_edges].sum(axis=1)
    return 2.0 * mesh.cell_measures / perim


def _facet_geometry_2d(
    geom: GeometryData,
    local_edge: int,
    ref_cell: ReferenceCell,
    chord_normals: FloatArray,
    chord_lengths: FloatArray,
    w1d: FloatArray,
    is_affine: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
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


def _resolve_dg_cell_dofs(space: FunctionSpace, el: FiniteElement, context: str) -> IntArray:
    """Resolve uniform `(n_cells, n_loc)` cell DOF map even on multi-group `FunctionSpace`s."""
    if space.cell_dofs is not None:
        return space.cell_dofs
    groups = space.cell_groups()
    if all(g.element.n_dofs == el.n_dofs and type(g.element) is type(el) for g in groups):
        cdofs = np.empty((space.mesh.n_cells, el.n_dofs), dtype=np.int64)
        for g in groups:
            cdofs[g.cell_ids] = g.cell_dofs
        return cdofs
    raise ValueError(f"{context} requires a uniform discontinuous/nonconforming element across all cells.")


class DGPoissonSIPGForm:
    """BC-agnostic Symmetric Interior Penalty Galerkin (SIPG) Poisson form for 2D triangles and quads.

    Assembles the volume stiffness and interior-facet consistency, symmetry, and penalty terms
    for discontinuous (`DG_P1`, `DG_P2`, `DG_Q1`) or nonconforming (`CR`, `Morley`) elements.
    Apply boundary conditions externally via `DirichletBC`, `NeumannBC`, `RobinBC`, or `CompositeBC`,
    and load functionals via `SourceLinearForm` / `PointSourceLinearForm` / `CurveSourceLinearForm`
    (or optional volume load `f`).
    """

    required_deriv: int = 1

    def __init__(
        self,
        penalty: float = 10.0,
        f: ScalarOrFn = 0.0,
        length_measure: Literal["inradius", "edge_length"] | str = "inradius",
        kappa: CoeffOrTensor = 1.0,
    ) -> None:
        if float(penalty) <= 0.0:
            raise ValueError(f"DGPoissonSIPGForm penalty must be > 0, got {penalty}.")
        if length_measure not in ("inradius", "edge_length"):
            raise ValueError(f"Unknown length_measure '{length_measure}'. Use 'inradius' or 'edge_length'.")
        self._poisson = PoissonForm(kappa=kappa)
        self.kappa: CoeffOrTensor = self._poisson.kappa
        self.penalty = float(penalty)
        self.f = f
        self.length_measure = length_measure

    def assemble(self, space: FunctionSpace, quad_order: int | None = None) -> tuple[csc_matrix, FloatArray]:
        mesh = space.mesh
        el = space.element
        if mesh.dim != 2 or mesh.cell_type not in ("triangle", "quad"):
            raise NotImplementedError("DGPoissonSIPGForm currently supports 2D triangles and quads.")
        if not (el.dof_layout.discontinuous or el.is_nonconforming):
            raise ValueError(
                f"DGPoissonSIPGForm requires a discontinuous or nonconforming element "
                f"(e.g. 'DG_P1', 'DG_P2', 'DG_Q1', 'CR', 'Morley'), got '{el.name}'."
            )
        if el.degree < 1:
            raise ValueError(
                f"DGPoissonSIPGForm requires element degree >= 1 (got '{el.name}' with degree={el.degree}); "
                "use 'DGPoissonRDGP0Form' for piecewise-constant DG elements."
            )

        from fem.transforms.geometry import AffineMap

        is_affine = space.geometry_map.is_affine
        q_order = (
            validate_quad_order(quad_order, min_order=1, context="DGPoissonSIPGForm.assemble")
            if quad_order is not None
            else recommended_quad_order(
                el, required_deriv=1, geometry_map=space.geometry_map, base_order=max(2 * el.degree + 1, 4)
            )
        )
        q_vol = get_quadrature(mesh.cell_type, q_order, macro=False)
        cdofs = _resolve_dg_cell_dofs(space, el, "DGPoissonSIPGForm")
        n_loc = el.n_dofs

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        b = np.zeros(space.n_dofs, dtype=np.float64)

        aff_map = AffineMap()
        tab_vol = el.tabulate(q_vol.points, max_deriv=1)
        src_form = SourceLinearForm(self.f)
        for grp in space.cell_groups():
            gmap_grp = aff_map if grp.is_affine else space.geometry_map
            geom = gmap_grp.evaluate(mesh, q_vol.points, grp.cell_ids)
            basis = el.pushforward(
                tab_vol, geom, mesh, grp.cell_ids, is_affine=grp.is_affine, geometry_map=space.geometry_map
            )
            w_det = geom.abs_det_J * q_vol.weights[None, :]
            K_vol = self._poisson.element_matrices(basis, w_det, phys_pts=geom.phys_pts)
            b_vol = src_form.element_vectors(basis, geom.phys_pts, w_det)
            rows_list.append(np.repeat(grp.cell_dofs, n_loc, axis=1).ravel())
            cols_list.append(np.tile(grp.cell_dofs, (1, n_loc)).ravel())
            vals_list.append(K_vol.ravel())
            np.add.at(b, grp.cell_dofs.ravel(), b_vol.ravel())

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
            pts_q = np.empty((n_int, n_q1, 2), dtype=np.float64)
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
                    assert bp.grads is not None
                    vp[mp] = bp.values
                    gp[mp] = bp.grads
                    pts_q[mp] = g_p.phys_pts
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
                        assert bn.grads is not None
                        vn[mn] = bn.values
                        gn[mn] = bn.grads

            h_e = np.minimum(inradii[cp], inradii[cn]) if inradii is not None else arc_lengths
            dnp, kn_q = eval_normal_flux_and_kappa(self.kappa, gp, n_q, pts_q)
            dnn, _ = eval_normal_flux_and_kappa(self.kappa, gn, n_q, pts_q)
            pen_w = (self.penalty / h_e)[:, None] * kn_q * w_ds

            K_pp = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vp, w_ds, optimize=True)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnp, w_ds, optimize=True)
                + np.einsum("eqi,eqj,eq->eij", vp, vp, pen_w, optimize=True)
            )
            K_pn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnp, vn, w_ds, optimize=True)
                - 0.5 * np.einsum("eqi,eqj,eq->eij", vp, dnn, w_ds, optimize=True)
                - np.einsum("eqi,eqj,eq->eij", vp, vn, pen_w, optimize=True)
            )
            K_np = (
                -0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vp, w_ds, optimize=True)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnp, w_ds, optimize=True)
                - np.einsum("eqi,eqj,eq->eij", vn, vp, pen_w, optimize=True)
            )
            K_nn = (
                +0.5 * np.einsum("eqi,eqj,eq->eij", dnn, vn, w_ds, optimize=True)
                + 0.5 * np.einsum("eqi,eqj,eq->eij", vn, dnn, w_ds, optimize=True)
                + np.einsum("eqi,eqj,eq->eij", vn, vn, pen_w, optimize=True)
            )

            dp = cdofs[cp]
            dn = cdofs[cn]
            for r_d, c_d, blk in ((dp, dp, K_pp), (dp, dn, K_pn), (dn, dp, K_np), (dn, dn, K_nn)):
                rows_list.append(np.repeat(r_d, n_loc, axis=1).ravel())
                cols_list.append(np.tile(c_d, (1, n_loc)).ravel())
                vals_list.append(blk.ravel())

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

    def __init__(self, penalty: float = 10.0, f: ScalarOrFn = 0.0, kappa: float = 1.0) -> None:
        if float(penalty) <= 0.0:
            raise ValueError(f"DGPoissonRDGP0Form penalty must be > 0, got {penalty}.")
        if float(kappa) <= 0.0:
            raise ValueError(f"DGPoissonRDGP0Form kappa must be > 0, got {kappa}.")
        self.penalty = float(penalty)
        self.f = f
        self.kappa = float(kappa)

    def assemble(self, space: FunctionSpace, quad_order: int | None = None) -> tuple[csc_matrix, FloatArray]:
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
        assert space.cell_dofs is not None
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
            b_rows: list[int] = []
            b_cols: list[int] = []
            b_vals: list[float] = []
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
        if self.kappa != 1.0:
            A = (self.kappa * A).tocsc()
        b = P.T @ b1
        return A, b


def _orient_interface_normals(
    mesh: Mesh, tagged_edges: IntArray, chord_normals: FloatArray, normal: InterfaceNormalSpec, tag: str
) -> FloatArray:
    """Return per-edge sign `s_e in {+1.0, -1.0}` so `n_Gamma = s_e * chord_normals` points from `-` to `+`."""
    from fem.transforms.curves import BoundaryCurve

    n_e = len(tagged_edges)
    ev = mesh.edges[tagged_edges]
    mids = 0.5 * (mesh.points[ev[:, 0]] + mesh.points[ev[:, 1]])

    if normal is not None:
        if isinstance(normal, BoundaryCurve):
            n_ref = np.empty((n_e, 2), dtype=np.float64)
            for k in range(n_e):
                _, n_k, _ = normal.vertex_geometry(mids[k])
                n_ref[k] = n_k
        elif callable(normal):
            raw = normal(mids[:, 0], mids[:, 1])
            if isinstance(raw, tuple) and len(raw) == 2:
                nx = np.broadcast_to(np.asarray(raw[0], dtype=np.float64), (n_e,))
                ny = np.broadcast_to(np.asarray(raw[1], dtype=np.float64), (n_e,))
                n_ref = np.column_stack([nx, ny])
            else:
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == (2,):
                    n_ref = np.broadcast_to(arr[None, :], (n_e, 2))
                elif arr.shape == (n_e, 2):
                    n_ref = arr
                elif arr.shape == (2, n_e) and n_e != 2:
                    n_ref = arr.T
                else:
                    raise ValueError(
                        f"Callable `normal(x, y)` for tag '{tag}' must return (nx, ny) or shape ({n_e}, 2), "
                        f"got shape {arr.shape}."
                    )
        else:
            vec = np.asarray(normal, dtype=np.float64)
            if vec.shape != (2,) or not np.all(np.isfinite(vec)) or float(np.linalg.norm(vec)) <= 0.0:
                raise ValueError(
                    f"`normal` must be a non-zero 2D vector, callable(x, y), BoundaryCurve, or None; got {normal!r}."
                )
            n_ref = np.broadcast_to(vec[None, :], (n_e, 2))

        if not np.all(np.isfinite(n_ref)):
            raise ValueError(f"Interface normal on tag '{tag}' contains NaN or Inf values.")
        norms = np.linalg.norm(n_ref, axis=1)
        if np.any(norms <= 0.0):
            raise ValueError(f"Interface normal on tag '{tag}' has zero magnitude on at least one edge.")
        dots = np.sum(chord_normals * n_ref, axis=1)
        if np.any(np.abs(dots) <= 1e-10 * norms):
            raise ValueError(
                f"Reference `normal` is tangent to at least one edge of interface '{tag}', "
                "making the +/- side orientation ambiguous."
            )
        return np.where(dots > 0.0, 1.0, -1.0)

    # Automatic orientation when `normal is None`:
    # 1. Straight / collinear interface: canonical half-plane normal (+x, or +y if horizontal)
    tangents = mesh.edge_tangents[tagged_edges]
    cross = np.abs(tangents[:, 0] * tangents[0, 1] - tangents[:, 1] * tangents[0, 0])
    if bool(np.all(cross <= 1e-8)):
        n0 = chord_normals[0].copy()
        if n0[0] < -1e-12 or (abs(n0[0]) <= 1e-12 and n0[1] < 0.0):
            n0 = -n0
        dots = chord_normals @ n0
        return np.where(dots >= 0.0, 1.0, -1.0)

    # 2. Disjoint simple closed loop(s): orient strictly outward via exact signed shoelace area
    adj: dict[int, list[tuple[int, int]]] = {}
    for loc_k, (u, v) in enumerate(ev):
        ui, vi = int(u), int(v)
        adj.setdefault(ui, []).append((vi, loc_k))
        adj.setdefault(vi, []).append((ui, loc_k))

    if all(len(nbrs) == 2 for nbrs in adj.values()):
        visited_edges = np.zeros(n_e, dtype=bool)
        side_sign = np.ones(n_e, dtype=np.float64)
        for start_k in range(n_e):
            if visited_edges[start_k]:
                continue
            cyc_verts: list[int] = [int(ev[start_k, 0])]
            cyc_edges: list[int] = [start_k]
            visited_edges[start_k] = True
            cur = int(ev[start_k, 1])
            while cur != cyc_verts[0]:
                cyc_verts.append(cur)
                nxt_v, nxt_k = next((nb, ek) for nb, ek in adj[cur] if not visited_edges[ek])
                visited_edges[nxt_k] = True
                cyc_edges.append(nxt_k)
                cur = nxt_v
            pts_cyc = mesh.points[cyc_verts]
            xs, ys = pts_cyc[:, 0], pts_cyc[:, 1]
            area2 = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
            if abs(area2) <= 1e-14:
                break
            ccw = area2 > 0.0
            n_cyc = len(cyc_verts)
            for idx_c, loc_k in enumerate(cyc_edges):
                d = pts_cyc[(idx_c + 1) % n_cyc] - pts_cyc[idx_c]
                n_out = np.array([d[1], -d[0]], dtype=np.float64) if ccw else np.array([-d[1], d[0]], dtype=np.float64)
                side_sign[loc_k] = 1.0 if float(np.dot(chord_normals[loc_k], n_out)) >= 0.0 else -1.0
        else:
            return side_sign

    raise ValueError(
        f"Cannot automatically infer a unique normal orientation for non-collinear open interface '{tag}'. "
        "Pass `normal=(nx, ny)`, a callable `normal(x, y)`, or a `BoundaryCurve`."
    )


class DGInterfaceJumpLinearForm(LinearForm):
    """Consistent SIPG interior-interface jump functional for discontinuous Galerkin Poisson problems.

    Prescribes value and/or normal-flux jumps across a tagged interior interface ``Gamma`` with
    unit normal ``n_Gamma`` pointing from side ``-`` into side ``+``:

        u^+ - u^- = jump,      (grad u^+ - grad u^-) . n_Gamma = flux_jump

    Assembles the exact SIPG interface RHS functional:

        b_Gamma(v) = int_Gamma [ -flux_jump * {{v}}
                                 + jump * {{grad v . n_Gamma}}
                                 + (penalty / h_e) * jump * (v^+ - v^-) ] ds

    When passed to `assemble_system(V, DGPoissonSIPGForm(...), jump_form)` with ``penalty=None``
    or ``length_measure=None`` (defaults), those parameters are automatically inherited from
    `DGPoissonSIPGForm` so the jump penalty matches the bilinear form exactly.

    Parameters
    ----------
    tag : str
        Interior facet tag name present in ``mesh.facet_tags`` (e.g. from ``gmsh_disk(..., embed_curves=...)``).
    jump : float or callable(x, y), default 0.0
        Prescribed solution jump ``g_J = u^+ - u^-`` across the interface along ``+n_Gamma``.
    flux_jump : float or callable(x, y), default 0.0
        Prescribed normal-flux jump ``g_F = (grad u^+ - grad u^-) . n_Gamma`` across the interface.
    normal : tuple[float, float], callable(x, y), BoundaryCurve, or None, default None
        Reference orientation vector/field defining the ``- -> +`` normal direction ``n_Gamma``.
        When ``None``, automatically orients straight lines toward ``+x`` (or ``+y`` if horizontal)
        and simple closed loops strictly outward (``-`` inside, ``+`` outside).
    penalty : float, optional
        SIPG penalty parameter matching `DGPoissonSIPGForm.penalty`. Defaults to inheriting from
        `DGPoissonSIPGForm` in `assemble_system`, or ``10.0`` when assembled standalone.
    length_measure : {"inradius", "edge_length"}, optional
        Characteristic edge length measure matching `DGPoissonSIPGForm.length_measure`. Defaults
        to inheriting from `DGPoissonSIPGForm` in `assemble_system`, or ``"inradius"`` standalone.
    """

    def __init__(
        self,
        tag: str,
        jump: ScalarOrFn = 0.0,
        flux_jump: ScalarOrFn = 0.0,
        *,
        normal: InterfaceNormalSpec = None,
        penalty: float | None = None,
        length_measure: Literal["inradius", "edge_length"] | str | None = None,
    ) -> None:
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"DGInterfaceJumpLinearForm tag must be a non-empty string, got {tag!r}.")
        if penalty is not None and (isinstance(penalty, bool) or float(penalty) <= 0.0):
            raise ValueError(f"DGInterfaceJumpLinearForm penalty must be > 0, got {penalty!r}.")
        if length_measure is not None and length_measure not in ("inradius", "edge_length"):
            raise ValueError(f"Unknown length_measure '{length_measure}'. Use 'inradius' or 'edge_length'.")
        self.tag = tag
        self.jump = jump
        self.flux_jump = flux_jump
        self.normal = normal
        self.penalty = None if penalty is None else float(penalty)
        self.length_measure = length_measure

    def assemble(
        self,
        space: FunctionSpace,
        b: FloatArray,
        quad_order: int | None = None,
        *,
        penalty: float | None = None,
        length_measure: Literal["inradius", "edge_length"] | str | None = None,
    ) -> None:
        mesh = space.mesh
        el = space.element
        if mesh.dim != 2 or mesh.cell_type not in ("triangle", "quad"):
            raise NotImplementedError("DGInterfaceJumpLinearForm currently supports 2D triangles and quads.")
        if not el.dof_layout.discontinuous or el.degree < 1:
            raise ValueError(
                f"DGInterfaceJumpLinearForm requires a discontinuous DG element of degree >= 1 "
                f"(e.g. 'DG_P1', 'DG_P2', 'DG_Q1') paired with DGPoissonSIPGForm, got '{el.name}'."
            )
        if self.tag not in mesh.facet_tags:
            raise KeyError(f"Unknown facet tag '{self.tag}'. Available: {list(mesh.facet_tags)}")

        tagged_edges = np.where(mesh.facet_tags[self.tag])[0]
        if len(tagged_edges) == 0:
            raise ValueError(f"Facet tag '{self.tag}' matches no edges in the mesh.")
        if np.any(mesh.is_boundary_edge[tagged_edges]):
            raise ValueError(
                f"DGInterfaceJumpLinearForm tag '{self.tag}' contains exterior boundary edges; "
                "use interior interface edges (and DirichletBC/NeumannBC for exterior boundaries)."
            )

        eff_penalty = self.penalty if self.penalty is not None else (float(penalty) if penalty is not None else 10.0)
        eff_measure = (
            self.length_measure
            if self.length_measure is not None
            else (length_measure if length_measure is not None else "inradius")
        )
        if eff_penalty <= 0.0:
            raise ValueError(f"DGInterfaceJumpLinearForm penalty must be > 0, got {eff_penalty}.")
        if eff_measure not in ("inradius", "edge_length"):
            raise ValueError(f"Unknown length_measure '{eff_measure}'. Use 'inradius' or 'edge_length'.")

        is_affine = space.geometry_map.is_affine
        q_order = (
            validate_quad_order(quad_order, min_order=1, context="DGInterfaceJumpLinearForm.assemble")
            if quad_order is not None
            else recommended_quad_order(
                el, required_deriv=1, geometry_map=space.geometry_map, base_order=max(2 * el.degree + 1, 4)
            )
        )
        q1d = gauss_legendre_1d(q_order)
        s = q1d.points[:, 0]
        w1d = q1d.weights
        ref_cell = mesh.ref_cell
        n_le = ref_cell.n_edges
        n_loc = el.n_dofs
        cdofs = _resolve_dg_cell_dofs(space, el, "DGInterfaceJumpLinearForm")

        cp = mesh.edge_to_cells[tagged_edges, 0]
        cn = mesh.edge_to_cells[tagged_edges, 1]
        lep = mesh.edge_local_idx[tagged_edges, 0]
        len_ = mesh.edge_local_idx[tagged_edges, 1]
        chord_normals = mesh.facet_outward_normals[tagged_edges]
        chord_lengths = mesh.edge_lengths[tagged_edges]
        side_sign = _orient_interface_normals(mesh, tagged_edges, chord_normals, self.normal, self.tag)

        sp_sign = mesh.cell_edge_signs[cp, lep]
        sn_sign = mesh.cell_edge_signs[cn, len_]
        flip_n = sp_sign != sn_sign

        n_int = len(tagged_edges)
        n_q1 = len(s)
        vp = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
        gp = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
        vn = np.empty((n_int, n_q1, n_loc), dtype=np.float64)
        gn = np.empty((n_int, n_q1, n_loc, 2), dtype=np.float64)
        pts_q = np.empty((n_int, n_q1, 2), dtype=np.float64)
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
                assert bp.grads is not None
                vp[mp] = bp.values
                gp[mp] = bp.grads
                pts_q[mp] = g_p.phys_pts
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
                    assert bn.grads is not None
                    vn[mn] = bn.values
                    gn[mn] = bn.grads

        if eff_measure == "inradius":
            inradii = _cell_inradii_2d(mesh)
            h_e = np.minimum(inradii[cp], inradii[cn])
        else:
            h_e = arc_lengths

        pen = eff_penalty / h_e
        dnp = np.einsum("eqia,eqa->eqi", gp, n_q)
        dnn = np.einsum("eqia,eqa->eqi", gn, n_q)

        g_j = np.broadcast_to(np.asarray(eval_scalar_field(self.jump, pts_q), dtype=np.float64), (n_int, n_q1))
        g_f = np.broadcast_to(np.asarray(eval_scalar_field(self.flux_jump, pts_q), dtype=np.float64), (n_int, n_q1))
        sg_j = side_sign[:, None] * g_j

        # b_e(v) = int_e [ -g_F * 0.5*(v_p + v_n)
        #                  + 0.5 * s_e * g_J * (dnp + dnn)
        #                  - pen * s_e * g_J * (v_p - v_n) ] ds
        bp_loc = np.einsum("eq,eqi,eq->ei", -0.5 * g_f - pen[:, None] * sg_j, vp, w_ds, optimize=True) + np.einsum(
            "eq,eqi,eq->ei", 0.5 * sg_j, dnp, w_ds, optimize=True
        )
        bn_loc = np.einsum("eq,eqi,eq->ei", -0.5 * g_f + pen[:, None] * sg_j, vn, w_ds, optimize=True) + np.einsum(
            "eq,eqi,eq->ei", 0.5 * sg_j, dnn, w_ds, optimize=True
        )

        np.add.at(b, cdofs[cp].ravel(), bp_loc.ravel())
        np.add.at(b, cdofs[cn].ravel(), bn_loc.ravel())
