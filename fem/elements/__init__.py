"""Unified Ciarlet finite element spaces and element registry."""

from fem.elements.base import DofLayout, FiniteElement, PhysicalBasis, Tabulation
from fem.elements.c1_curved import CurvedArgyrisP3, CurvedArgyrisP5, CurvedBellP3, CurvedBellP5, FullHepticP7
from fem.elements.c1_elements import ArgyrisP5, BellP5, HCTMacroCubic, ReducedHCTMacroCubic
from fem.elements.c1_quad import (
    BrennerSungQ3,
    BrennerSungQ4,
    BrennerSungQ5,
    CurvedBSQ3,
    CurvedBSQ4,
    CurvedBSQ5,
    CurvedCQ24,
    CurvedCQ28,
    FVSQuad,
    WuXingLiuCQ24,
    WuXingLiuCQ28,
)
from fem.elements.c2_curved import CurvedZenisekP5, CurvedZenisekP7
from fem.elements.c2_elements import C2HCTMacroSeptic, C2PS12Quintic, ZenisekP9
from fem.elements.hermite import BicubicHermiteQuad, CubicHermiteTriangle, CubicHermiteTriangleFull
from fem.elements.lagrange import (
    DiscontinuousLagrangeP0,
    DiscontinuousLagrangeP1,
    DiscontinuousLagrangeP2,
    DiscontinuousLagrangeQ0,
    LagrangeP1,
    LagrangeP1_3D,
    LagrangeP2,
    LagrangeP3,
    LagrangeQ1,
)
from fem.elements.nonconforming import CrouzeixRaviartP1, MorleyP2
from fem.elements.registry import ELEMENTS, create_element, list_elements

__all__ = [
    "DofLayout",
    "Tabulation",
    "PhysicalBasis",
    "FiniteElement",
    "LagrangeP1",
    "LagrangeP2",
    "LagrangeP3",
    "LagrangeQ1",
    "LagrangeP1_3D",
    "DiscontinuousLagrangeP0",
    "DiscontinuousLagrangeP1",
    "DiscontinuousLagrangeP2",
    "DiscontinuousLagrangeQ0",
    "CrouzeixRaviartP1",
    "MorleyP2",
    "CubicHermiteTriangle",
    "CubicHermiteTriangleFull",
    "BicubicHermiteQuad",
    "ArgyrisP5",
    "BellP5",
    "HCTMacroCubic",
    "ReducedHCTMacroCubic",
    "ZenisekP9",
    "CurvedZenisekP5",
    "CurvedZenisekP7",
    "C2HCTMacroSeptic",
    "C2PS12Quintic",
    "FullHepticP7",
    "CurvedArgyrisP3",
    "CurvedArgyrisP5",
    "CurvedBellP3",
    "CurvedBellP5",
    "BrennerSungQ5",
    "BrennerSungQ4",
    "BrennerSungQ3",
    "CurvedBSQ5",
    "CurvedBSQ4",
    "CurvedBSQ3",
    "WuXingLiuCQ24",
    "WuXingLiuCQ28",
    "CurvedCQ24",
    "CurvedCQ28",
    "FVSQuad",
    "ELEMENTS",
    "create_element",
    "list_elements",
]
