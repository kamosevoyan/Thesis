"""Symmetric bilinear forms for 2nd- and 4th-order elliptic PDEs."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from fem.elements.base import PhysicalBasis


class BilinearForm(ABC):
    """Abstract cell-wise bilinear form integrand producing (N_cells, N_dofs, N_dofs)."""

    required_deriv: int = 1

    @abstractmethod
    def element_matrices(self, basis: PhysicalBasis, weights_detJ: np.ndarray) -> np.ndarray:
        """Compute local stiffness/mass matrices for all cells."""


class PoissonForm(BilinearForm):
    """Weak Laplacian bilinear form: int grad(u) . grad(v) dx."""

    required_deriv = 1

    def element_matrices(self, basis: PhysicalBasis, weights_detJ: np.ndarray) -> np.ndarray:
        if basis.grads is None:
            raise ValueError("PoissonForm requires 1st derivatives.")
        return np.einsum("cqia,cqja,cq->cij", basis.grads, basis.grads, weights_detJ)


class MassForm(BilinearForm):
    """L2 mass bilinear form: int u * v dx."""

    required_deriv = 0

    def element_matrices(self, basis: PhysicalBasis, weights_detJ: np.ndarray) -> np.ndarray:
        return np.einsum("cqi,cqj,cq->cij", basis.values, basis.values, weights_detJ)


class BiharmonicForm(BilinearForm):
    """Symmetric Biharmonic bilinear form: 'hessian' (nu=0), 'laplacian' (nu=1), or 'kirchhoff'."""

    required_deriv = 2

    def __init__(self, variant: str = "hessian", nu: float | None = None) -> None:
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

    def element_matrices(self, basis: PhysicalBasis, weights_detJ: np.ndarray) -> np.ndarray:
        if basis.hess is None:
            raise ValueError("BiharmonicForm requires 2nd derivatives.")
        if self.variant == "hessian" and self.nu == 0.0:
            return np.einsum("cqiab,cqjab,cq->cij", basis.hess, basis.hess, weights_detJ)
        lap = basis.hess[..., 0, 0] + basis.hess[..., 1, 1]
        if self.variant == "laplacian" and self.nu == 1.0:
            return np.einsum("cqi,cqj,cq->cij", lap, lap, weights_detJ)
        hess_part = np.einsum("cqiab,cqjab,cq->cij", basis.hess, basis.hess, weights_detJ)
        lap_part = np.einsum("cqi,cqj,cq->cij", lap, lap, weights_detJ)
        return (1.0 - self.nu) * hess_part + self.nu * lap_part
