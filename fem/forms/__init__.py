"""Variational bilinear, linear, boundary, and DG-SIPG forms."""

from fem.forms.bilinear import BiharmonicForm, BilinearForm, MassForm, PoissonForm
from fem.forms.boundary import BoundaryFacetBatch, iter_boundary_facets
from fem.forms.dg import DGPoissonSIPGForm
from fem.forms.linear import (
    BendingMomentLinearForm,
    LinearForm,
    NeumannLinearForm,
    PointSourceLinearForm,
    SourceLinearForm,
)

__all__ = [
    "BilinearForm",
    "PoissonForm",
    "MassForm",
    "BiharmonicForm",
    "BoundaryFacetBatch",
    "iter_boundary_facets",
    "LinearForm",
    "SourceLinearForm",
    "NeumannLinearForm",
    "BendingMomentLinearForm",
    "PointSourceLinearForm",
    "DGPoissonSIPGForm",
]
