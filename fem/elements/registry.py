"""Element registry and factory."""

from __future__ import annotations

import numbers

from fem.elements.base import FiniteElement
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
from fem.elements.c2_quad import (
    BiquinticHermiteQuad,
    C2FVSQuad,
    C2Quad60,
    C2Quad72,
    CurvedC2Quad60,
    CurvedC2Quad72,
    CurvedKaplVitrihQ7,
    CurvedKaplVitrihQ9,
    FerreiraBittencourtQ6,
    KaplVitrihQ7,
    KaplVitrihQ9,
)
from fem.elements.hermite import BicubicHermiteQuad, CubicHermiteTriangle, CubicHermiteTriangleFull
from fem.elements.lagrange import (
    DiscontinuousLagrangeP0,
    DiscontinuousLagrangeP1,
    DiscontinuousLagrangeP2,
    DiscontinuousLagrangeQ0,
    DiscontinuousLagrangeQ1,
    LagrangeP1,
    LagrangeP1_3D,
    LagrangeP2,
    LagrangeP3,
    LagrangeQ1,
)
from fem.elements.nonconforming import CrouzeixRaviartP1, MorleyP2

ELEMENTS: dict[str, type[FiniteElement]] = {
    "P1": LagrangeP1,
    "P2": LagrangeP2,
    "P3": LagrangeP3,
    "Q1": LagrangeQ1,
    "DG_Q0": DiscontinuousLagrangeQ0,
    "DG_Q1": DiscontinuousLagrangeQ1,
    "P1_3D": LagrangeP1_3D,
    "DG_P0": DiscontinuousLagrangeP0,
    "DG_P1": DiscontinuousLagrangeP1,
    "DG_P2": DiscontinuousLagrangeP2,
    "CR": CrouzeixRaviartP1,
    "Morley": MorleyP2,
    "Hermite": CubicHermiteTriangle,
    "HermiteFull": CubicHermiteTriangleFull,
    "BicubicHermite": BicubicHermiteQuad,
    "BiquinticHermite": BiquinticHermiteQuad,
    "FBQ6": FerreiraBittencourtQ6,
    "Argyris": ArgyrisP5,
    "Bell": BellP5,
    "HCT": HCTMacroCubic,
    "rHCT": ReducedHCTMacroCubic,
    "Zenisek": ZenisekP9,
    "CurvedZenisekP5": CurvedZenisekP5,
    "CurvedZenisekP7": CurvedZenisekP7,
    "C2HCT": C2HCTMacroSeptic,
    "C2PS12": C2PS12Quintic,
    "Heptic": FullHepticP7,
    "CurvedArgyrisP3": CurvedArgyrisP3,
    "CurvedArgyrisP5": CurvedArgyrisP5,
    "CurvedBellP3": CurvedBellP3,
    "CurvedBellP5": CurvedBellP5,
    "BSQ5": BrennerSungQ5,
    "BSQ4": BrennerSungQ4,
    "BSQ3": BrennerSungQ3,
    "CurvedBSQ5": CurvedBSQ5,
    "CurvedBSQ4": CurvedBSQ4,
    "CurvedBSQ3": CurvedBSQ3,
    "CQ24": WuXingLiuCQ24,
    "CQ28": WuXingLiuCQ28,
    "CurvedCQ24": CurvedCQ24,
    "CurvedCQ28": CurvedCQ28,
    "FVS": FVSQuad,
    "C2FVS": C2FVSQuad,
    "C2Q60": C2Quad60,
    "C2Q72": C2Quad72,
    "KVQ7": KaplVitrihQ7,
    "KVQ9": KaplVitrihQ9,
    "CurvedC2Q60": CurvedC2Quad60,
    "CurvedC2Q72": CurvedC2Quad72,
    "CurvedKVQ7": CurvedKaplVitrihQ7,
    "CurvedKVQ9": CurvedKaplVitrihQ9,
}

_ELEMENT_ALIASES: dict[str, str] = {
    "BrennerSung": "BSQ5",
    "Veubeke": "FVS",
    "BFSQ5": "BiquinticHermite",
    "C2BSQ7": "KVQ7",
    "KaplVitrihQ7": "KVQ7",
    "CurvedC2BSQ7": "CurvedKVQ7",
    "CurvedKaplVitrihQ7": "CurvedKVQ7",
    "C2Q88": "KVQ9",
    "KaplVitrihQ9": "KVQ9",
    "CurvedC2Q88": "CurvedKVQ9",
    "CurvedKaplVitrihQ9": "CurvedKVQ9",
}


def create_element(name: str, **kwargs) -> FiniteElement:
    """Instantiate a finite element by canonical registry name."""
    if name in ("CurvedArgyris", "CurvedBell"):
        geo_degree = kwargs.pop("geo_degree", 5)
        if isinstance(geo_degree, bool) or not isinstance(geo_degree, numbers.Integral):
            raise TypeError(
                f"Curved C1 element `geo_degree` must be an integer (3 or 5), got {type(geo_degree).__name__}."
            )
        deg_i = int(geo_degree)
        if deg_i not in (3, 5):
            raise ValueError(f"Curved C1 element `geo_degree` must be 3 or 5, got {deg_i}.")
        cls_name = f"{name}P{deg_i}"
        return ELEMENTS[cls_name](**kwargs)
    if name == "CurvedZenisek":
        geo_degree = kwargs.pop("geo_degree", 7)
        if isinstance(geo_degree, bool) or not isinstance(geo_degree, numbers.Integral):
            raise TypeError(f"CurvedZenisek `geo_degree` must be an integer (5 or 7), got {type(geo_degree).__name__}.")
        deg_i = int(geo_degree)
        if deg_i not in (5, 7):
            raise ValueError(f"CurvedZenisek `geo_degree` must be 5 or 7, got {deg_i}.")
        cls_name = f"{name}P{deg_i}"
        return ELEMENTS[cls_name](**kwargs)
    canonical = _ELEMENT_ALIASES.get(name, name)
    if canonical not in ELEMENTS:
        raise KeyError(f"Unknown finite element '{name}'. Available: {list_elements()}")
    return ELEMENTS[canonical](**kwargs)


def list_elements() -> list[str]:
    """Return all registered finite element names."""
    return list(ELEMENTS.keys())
