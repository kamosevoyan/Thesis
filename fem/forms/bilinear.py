"""Bilinear forms for 2nd-order (diffusion, advection-diffusion, mass) and 4th-order PDEs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

import numpy as np

from fem.forms.linear import eval_scalar_field
from fem.typing import CoeffOrTensor as CoeffOrTensor
from fem.typing import VectorCoeff as VectorCoeff

if TYPE_CHECKING:
    from fem.elements.base import PhysicalBasis
    from fem.typing import BiharmonicVariant, FloatArray, ScalarOrFn


def eval_diffusivity(
    kappa: CoeffOrTensor, phys_pts: FloatArray
) -> tuple[Literal["const_scalar"], float] | tuple[Literal["field_scalar", "const_tensor", "field_tensor"], FloatArray]:
    """Evaluate scalar or tensor diffusivity at `phys_pts` of shape `(..., dim)`.

    Returns `(kind, val)` where `kind` is one of:
    - `"const_scalar"`: float
    - `"field_scalar"`: ndarray of shape `phys_pts.shape[:-1]`
    - `"const_tensor"`: ndarray of shape `(dim, dim)`
    - `"field_tensor"`: ndarray of shape `phys_pts.shape[:-1] + (dim, dim)`
    """
    dim = phys_pts.shape[-1]
    batch_shape = phys_pts.shape[:-1]
    if callable(kappa):
        coords = [phys_pts[..., d] for d in range(dim)]
        raw = np.asarray(kappa(*coords), dtype=np.float64)
        if raw.ndim == 0:
            return "const_scalar", float(raw)
        if raw.shape == batch_shape:
            return "field_scalar", raw
        if raw.shape == (dim, dim):
            return "const_tensor", raw
        if raw.shape == (*batch_shape, dim, dim):
            return "field_tensor", raw
        try:
            return "field_scalar", np.broadcast_to(raw, batch_shape).copy()
        except ValueError:
            return "field_tensor", np.broadcast_to(raw, (*batch_shape, dim, dim)).copy()

    if isinstance(kappa, (float, int, np.floating, np.integer)):
        return "const_scalar", float(kappa)

    arr = np.asarray(kappa, dtype=np.float64)
    if arr.ndim == 0:
        return "const_scalar", float(arr)
    if arr.shape == (dim, dim):
        return "const_tensor", arr
    raise ValueError(
        f"Diffusivity kappa must be a scalar, a ({dim}, {dim}) tensor, or a callable; got shape {arr.shape}."
    )


def eval_vector_field(vec: VectorCoeff, phys_pts: FloatArray) -> FloatArray:
    """Evaluate a constant or callable vector field `beta(x, y[, z])` to shape `phys_pts.shape`."""
    dim = phys_pts.shape[-1]
    batch_shape = phys_pts.shape[:-1]
    if callable(vec):
        coords = [phys_pts[..., d] for d in range(dim)]
        raw = vec(*coords)
        if isinstance(raw, tuple):
            if len(raw) != dim:
                raise ValueError(f"Vector field tuple length {len(raw)} does not match mesh dim={dim}.")
            comps = [np.broadcast_to(np.asarray(c, dtype=np.float64), batch_shape) for c in raw]
            return np.stack(comps, axis=-1)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape == (dim,):
            return np.broadcast_to(arr, (*batch_shape, dim)).copy()
        return np.broadcast_to(arr, (*batch_shape, dim)).copy()

    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (dim,):
        raise ValueError(f"Constant vector field must have shape ({dim},), got {arr.shape}.")
    return np.broadcast_to(arr, (*batch_shape, dim)).copy()


def _diffusion_element_matrices(
    grads: FloatArray, weights_detJ: FloatArray, kappa: CoeffOrTensor, phys_pts: FloatArray | None
) -> FloatArray:
    """Compute element diffusion matrices `int (kappa grad u) . grad v dx`."""
    if isinstance(kappa, (float, int, np.floating, np.integer)):
        k_val = float(kappa)
        K = np.einsum("cqia,cqja,cq->cij", grads, grads, weights_detJ, optimize=True)
        return K if k_val == 1.0 else (k_val * K)

    if phys_pts is None:
        if isinstance(kappa, np.ndarray) and kappa.ndim == 2:
            return np.einsum("ab,cqjb,cqia,cq->cij", kappa, grads, grads, weights_detJ, optimize=True)
        raise ValueError("Spatially varying diffusivity kappa requires `phys_pts` during assembly.")

    kind, val = eval_diffusivity(kappa, phys_pts)
    if kind == "const_scalar":
        assert isinstance(val, float)
        K = np.einsum("cqia,cqja,cq->cij", grads, grads, weights_detJ, optimize=True)
        return K if val == 1.0 else (val * K)
    if kind == "field_scalar":
        return np.einsum("cq,cqia,cqja,cq->cij", val, grads, grads, weights_detJ, optimize=True)
    if kind == "const_tensor":
        return np.einsum("ab,cqjb,cqia,cq->cij", val, grads, grads, weights_detJ, optimize=True)
    return np.einsum("cqab,cqjb,cqia,cq->cij", val, grads, grads, weights_detJ, optimize=True)


def eval_normal_flux_and_kappa(
    kappa: CoeffOrTensor, grads: FloatArray, normals: FloatArray, phys_pts: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Compute normal diffusive flux `(K grad phi) . n` and normal diffusivity `n^T K n` on facets.

    Parameters
    ----------
    kappa : scalar, (dim, dim) tensor, or callable
        Diffusivity / conductivity coefficient.
    grads : ndarray, shape `(..., n_dofs, dim)`
        Physical basis gradients on facet quadrature points.
    normals : ndarray, shape `(..., dim)`
        Unit facet normals.
    phys_pts : ndarray, shape `(..., dim)`
        Physical coordinates of facet quadrature points.

    Returns
    -------
    q_n : ndarray, shape `(..., n_dofs)`
        Normal flux `(K grad phi_i) . n` at each quadrature point.
    k_n : ndarray, shape `(...)`
        Normal diffusivity scale `n^T K n` at each quadrature point.
    """
    kind, val = eval_diffusivity(kappa, phys_pts)
    if kind == "const_scalar":
        assert isinstance(val, float)
        dnb = np.einsum("...ia,...a->...i", grads, normals)
        k_val = float(val)
        q_n = dnb if k_val == 1.0 else (k_val * dnb)
        k_n = np.full(normals.shape[:-1], k_val, dtype=np.float64)
        return q_n, k_n
    assert isinstance(val, np.ndarray)
    if kind == "field_scalar":
        dnb = np.einsum("...ia,...a->...i", grads, normals)
        return val[..., None] * dnb, val
    if kind == "const_tensor":
        q_n = np.einsum("ab,...ib,...a->...i", val, grads, normals, optimize=True)
        k_n = np.einsum("...a,ab,...b->...", normals, val, normals, optimize=True)
        return q_n, k_n
    q_n = np.einsum("...ab,...ib,...a->...i", val, grads, normals, optimize=True)
    k_n = np.einsum("...a,...ab,...b->...", normals, val, normals, optimize=True)
    return q_n, k_n


class BilinearForm(ABC):
    """Abstract cell-wise bilinear form integrand producing (N_cells, N_dofs, N_dofs)."""

    required_deriv: int = 1
    needs_phys_pts: bool = False

    @abstractmethod
    def element_matrices(
        self, basis: PhysicalBasis, weights_detJ: FloatArray, phys_pts: FloatArray | None = None
    ) -> FloatArray:
        """Compute local stiffness/mass matrices for all cells."""


class PoissonForm(BilinearForm):
    """Weak diffusion / Laplacian bilinear form: int (kappa(x) grad(u)) . grad(v) dx."""

    required_deriv = 1

    def __init__(self, kappa: CoeffOrTensor = 1.0) -> None:
        if isinstance(kappa, (float, int, np.floating, np.integer)):
            if float(kappa) <= 0.0:
                raise ValueError(f"PoissonForm diffusivity kappa must be > 0, got {kappa}.")
            self.kappa: CoeffOrTensor = float(kappa)
            self.needs_phys_pts = False
        elif callable(kappa):
            self.kappa = kappa
            self.needs_phys_pts = True
        else:
            arr = np.asarray(kappa, dtype=np.float64)
            if arr.ndim == 0:
                if float(arr) <= 0.0:
                    raise ValueError(f"PoissonForm diffusivity kappa must be > 0, got {float(arr)}.")
                self.kappa = float(arr)
                self.needs_phys_pts = False
            elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                self.kappa = arr.copy()
                self.needs_phys_pts = True
            else:
                raise ValueError(f"PoissonForm kappa must be a scalar, square tensor, or callable; got {arr.shape}.")

    def element_matrices(
        self, basis: PhysicalBasis, weights_detJ: FloatArray, phys_pts: FloatArray | None = None
    ) -> FloatArray:
        if basis.grads is None:
            raise ValueError("PoissonForm requires 1st derivatives.")
        return _diffusion_element_matrices(basis.grads, weights_detJ, self.kappa, phys_pts)


class MassForm(BilinearForm):
    """Weighted L2 mass bilinear form: int coeff(x) * u * v dx."""

    required_deriv = 0

    def __init__(self, coeff: ScalarOrFn = 1.0) -> None:
        if callable(coeff):
            self.coeff: ScalarOrFn = coeff
            self.needs_phys_pts = True
        else:
            self.coeff = float(coeff)
            self.needs_phys_pts = False

    def element_matrices(
        self, basis: PhysicalBasis, weights_detJ: FloatArray, phys_pts: FloatArray | None = None
    ) -> FloatArray:
        if not callable(self.coeff):
            c_val = float(self.coeff)
            M = np.einsum("cqi,cqj,cq->cij", basis.values, basis.values, weights_detJ, optimize=True)
            return M if c_val == 1.0 else (c_val * M)
        if phys_pts is None:
            raise ValueError("Spatially varying MassForm coeff requires `phys_pts` during assembly.")
        c_vals = eval_scalar_field(self.coeff, phys_pts)
        return np.einsum("cq,cqi,cqj,cq->cij", c_vals, basis.values, basis.values, weights_detJ, optimize=True)


class AdvectionDiffusionForm(BilinearForm):
    """General 2nd-order advection-diffusion-reaction bilinear form:

    a(u, v) = int (kappa(x) grad(u)) . grad(v) + (beta(x) . grad(u)) v + c(x) u v dx.
    """

    required_deriv = 1

    def __init__(
        self, diffusivity: CoeffOrTensor = 1.0, velocity: VectorCoeff | None = None, reaction: ScalarOrFn = 0.0
    ) -> None:
        if isinstance(diffusivity, (float, int, np.floating, np.integer)):
            if float(diffusivity) < 0.0:
                raise ValueError(f"AdvectionDiffusionForm diffusivity must be >= 0, got {diffusivity}.")
            self.diffusivity: CoeffOrTensor = float(diffusivity)
        elif callable(diffusivity):
            self.diffusivity = diffusivity
        else:
            arr = np.asarray(diffusivity, dtype=np.float64)
            if arr.ndim == 0:
                if float(arr) < 0.0:
                    raise ValueError(f"AdvectionDiffusionForm diffusivity must be >= 0, got {float(arr)}.")
                self.diffusivity = float(arr)
            elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                self.diffusivity = arr.copy()
            else:
                raise ValueError(
                    f"AdvectionDiffusionForm diffusivity must be a scalar, square tensor, or callable; got {arr.shape}."
                )

        self.velocity: VectorCoeff | None = velocity
        self.reaction: ScalarOrFn = reaction if callable(reaction) else float(reaction)
        self.needs_phys_pts = (
            callable(self.diffusivity)
            or isinstance(self.diffusivity, np.ndarray)
            or callable(self.velocity)
            or callable(self.reaction)
        )

    @property
    def kappa(self) -> CoeffOrTensor:
        """Alias for `diffusivity` (uniform interface with `PoissonForm`)."""
        return self.diffusivity

    def element_matrices(
        self, basis: PhysicalBasis, weights_detJ: FloatArray, phys_pts: FloatArray | None = None
    ) -> FloatArray:
        if basis.grads is None:
            raise ValueError("AdvectionDiffusionForm requires 1st derivatives.")
        n_c, _, n_d = basis.values.shape
        K = np.zeros((n_c, n_d, n_d), dtype=np.float64)

        has_diff = callable(self.diffusivity) or isinstance(self.diffusivity, np.ndarray) or self.diffusivity != 0.0
        if has_diff:
            K += _diffusion_element_matrices(basis.grads, weights_detJ, self.diffusivity, phys_pts)

        if self.velocity is not None:
            if phys_pts is None:
                if callable(self.velocity):
                    raise ValueError("Spatially varying velocity requires `phys_pts` during assembly.")
                dim = basis.grads.shape[-1]
                beta_vec = np.asarray(self.velocity, dtype=np.float64)
                if beta_vec.shape != (dim,):
                    raise ValueError(f"Constant velocity must have shape ({dim},), got {beta_vec.shape}.")
                K += np.einsum("a,cqja,cqi,cq->cij", beta_vec, basis.grads, basis.values, weights_detJ, optimize=True)
            else:
                beta = eval_vector_field(self.velocity, phys_pts)
                K += np.einsum("cqa,cqja,cqi,cq->cij", beta, basis.grads, basis.values, weights_detJ, optimize=True)

        if callable(self.reaction):
            if phys_pts is None:
                raise ValueError("Spatially varying reaction requires `phys_pts` during assembly.")
            r_vals = eval_scalar_field(self.reaction, phys_pts)
            K += np.einsum("cq,cqi,cqj,cq->cij", r_vals, basis.values, basis.values, weights_detJ, optimize=True)
        elif float(self.reaction) != 0.0:
            K += float(self.reaction) * np.einsum(
                "cqi,cqj,cq->cij", basis.values, basis.values, weights_detJ, optimize=True
            )

        return K


class BiharmonicForm(BilinearForm):
    """Symmetric Biharmonic bilinear form: 'hessian' (nu=0), 'laplacian' (nu=1), or 'kirchhoff'."""

    required_deriv = 2

    def __init__(self, variant: BiharmonicVariant | str = "hessian", nu: float | None = None) -> None:
        if variant not in ("hessian", "laplacian", "kirchhoff"):
            raise ValueError(f"Unknown BiharmonicForm variant '{variant}'. Use 'hessian', 'laplacian', or 'kirchhoff'.")
        self.variant = variant
        if variant == "laplacian":
            self.nu = 1.0 if nu is None else float(nu)
        elif variant == "kirchhoff":
            self.nu = 0.3 if nu is None else float(nu)
        else:
            self.nu = 0.0 if nu is None else float(nu)
        if not (-1.0 < self.nu <= 1.0):
            raise ValueError(f"Poisson's ratio nu must satisfy -1 < nu <= 1, got {self.nu}.")

    def element_matrices(
        self, basis: PhysicalBasis, weights_detJ: FloatArray, phys_pts: FloatArray | None = None
    ) -> FloatArray:
        if basis.hess is None:
            raise ValueError("BiharmonicForm requires 2nd derivatives.")
        if self.variant == "hessian" and self.nu == 0.0:
            return np.einsum("cqiab,cqjab,cq->cij", basis.hess, basis.hess, weights_detJ, optimize=True)
        lap = basis.hess[..., 0, 0] + basis.hess[..., 1, 1]
        if self.variant == "laplacian" and self.nu == 1.0:
            return np.einsum("cqi,cqj,cq->cij", lap, lap, weights_detJ, optimize=True)
        hess_part = np.einsum("cqiab,cqjab,cq->cij", basis.hess, basis.hess, weights_detJ, optimize=True)
        lap_part = np.einsum("cqi,cqj,cq->cij", lap, lap, weights_detJ, optimize=True)
        return (1.0 - self.nu) * hess_part + self.nu * lap_part


__all__ = [
    "CoeffOrTensor",
    "VectorCoeff",
    "eval_diffusivity",
    "eval_vector_field",
    "eval_normal_flux_and_kappa",
    "BilinearForm",
    "PoissonForm",
    "MassForm",
    "AdvectionDiffusionForm",
    "BiharmonicForm",
]
