"""Variational bilinear, linear, boundary, and DG-SIPG forms."""

from fem.forms.bilinear import AdvectionDiffusionForm, BiharmonicForm, BilinearForm, MassForm, PoissonForm
from fem.forms.boundary import BoundaryFacetBatch, iter_boundary_facets
from fem.forms.curve_source import CurveSourceLinearForm
from fem.forms.dg import DGInterfaceJumpLinearForm, DGPoissonRDGP0Form, DGPoissonSIPGForm
from fem.forms.linear import (
    BendingMomentLinearForm,
    DirichletLinearForm,
    LinearForm,
    NeumannLinearForm,
    PointSourceLinearForm,
    SourceLinearForm,
)
from fem.forms.ultra_weak import (
    UltraWeakBiharmonicForm,
    UltraWeakPoissonForm,
    UltraWeakResult,
    VeryWeakBiharmonicForm,
    VeryWeakPoissonForm,
)

__all__ = [
    "BilinearForm",
    "PoissonForm",
    "AdvectionDiffusionForm",
    "MassForm",
    "BiharmonicForm",
    "BoundaryFacetBatch",
    "iter_boundary_facets",
    "LinearForm",
    "SourceLinearForm",
    "NeumannLinearForm",
    "DirichletLinearForm",
    "BendingMomentLinearForm",
    "PointSourceLinearForm",
    "CurveSourceLinearForm",
    "DGInterfaceJumpLinearForm",
    "DGPoissonSIPGForm",
    "DGPoissonRDGP0Form",
    "UltraWeakResult",
    "UltraWeakPoissonForm",
    "UltraWeakBiharmonicForm",
    "VeryWeakPoissonForm",
    "VeryWeakBiharmonicForm",
]
