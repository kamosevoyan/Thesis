"""Element registry and factory."""

from __future__ import annotations

import numbers
import re
from typing import TYPE_CHECKING, Any, Literal, cast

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
    DiscontinuousLagrangeP3,
    DiscontinuousLagrangeQ0,
    DiscontinuousLagrangeQ1,
    DiscontinuousLagrangeQ2,
    DiscontinuousLagrangeQ3,
    LagrangeP1,
    LagrangeP1_3D,
    LagrangeP2,
    LagrangeP3,
    LagrangeQ1,
    LagrangeQ2,
    LagrangeQ3,
    LagrangeQuad,
    LagrangeTetra,
    LagrangeTriangle,
)
from fem.elements.nonconforming import CrouzeixRaviartP1, MorleyP2, RannacherTurekQuad, ZienkiewiczTriangle

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fem.typing import ElementInfo

_LAGRANGE_NAME_RE = re.compile(r"^(DG_)?([PQ])(\d+)(_3D)?$")
_LAGRANGE_FAMILY_RE = re.compile(r"^(DG_)?([PQ])(_3D)?$")

ELEMENTS: dict[str, type[FiniteElement]] = {
    "P1": LagrangeP1,
    "P2": LagrangeP2,
    "P3": LagrangeP3,
    "Q1": LagrangeQ1,
    "Q2": LagrangeQ2,
    "Q3": LagrangeQ3,
    "DG_Q0": DiscontinuousLagrangeQ0,
    "DG_Q1": DiscontinuousLagrangeQ1,
    "DG_Q2": DiscontinuousLagrangeQ2,
    "DG_Q3": DiscontinuousLagrangeQ3,
    "P1_3D": LagrangeP1_3D,
    "DG_P0": DiscontinuousLagrangeP0,
    "DG_P1": DiscontinuousLagrangeP1,
    "DG_P2": DiscontinuousLagrangeP2,
    "DG_P3": DiscontinuousLagrangeP3,
    "CR": CrouzeixRaviartP1,
    "RannacherTurek": RannacherTurekQuad,
    "Morley": MorleyP2,
    "Zienkiewicz": ZienkiewiczTriangle,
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
    "Q1rot": "RannacherTurek",
    "RTQ1": "RannacherTurek",
    "NCQ1": "RannacherTurek",
    "BCIZ": "Zienkiewicz",
    "BCIZTriangle": "Zienkiewicz",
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


def create_element(name: str, **kwargs: Any) -> FiniteElement:
    """Instantiate a finite element by canonical registry name or unified `(DG_)?(P|Q){n}(_3D)?` spec.

    Also supports family-with-degree form:
    - ``create_element("P", degree=4)`` / ``create_element("DG_P", degree=4)``
    - ``create_element("Q", degree=3)`` / ``create_element("DG_Q", degree=3)``
    - ``create_element("P_3D", degree=2)`` / ``create_element("DG_P_3D", degree=2)``
    """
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

    # Family-with-degree form: ("P", degree=4), ("DG_Q", degree=2), ("P_3D", degree=2)
    m_fam = _LAGRANGE_FAMILY_RE.match(name)
    if m_fam is not None:
        if "degree" not in kwargs:
            raise ValueError(
                f"Lagrange family '{name}' requires specifying `degree=<int>` (or use e.g. '{name}1', '{name}2')."
            )
        deg = kwargs.pop("degree")
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for '{name}': {list(kwargs)}")
        disc = m_fam.group(1) is not None
        fam = m_fam.group(2)
        is_3d = m_fam.group(3) is not None
        if is_3d:
            if fam != "P":
                raise ValueError(f"3D hexahedral elements '{name}' are not implemented; use 'P_3D' or 'DG_P_3D'.")
            return LagrangeTetra(deg, discontinuous=disc)
        if fam == "P":
            return LagrangeTriangle(deg, discontinuous=disc)
        return LagrangeQuad(deg, discontinuous=disc)

    if name == "RannacherTurekMidpoint":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for '{name}': {list(kwargs)}")
        return RannacherTurekQuad(variant="midpoint")

    canonical = _ELEMENT_ALIASES.get(name, name)
    if canonical in ELEMENTS:
        return ELEMENTS[canonical](**kwargs)

    # Unified arbitrary-degree (DG_)?(P|Q){n}(_3D)? parser
    m_lag = _LAGRANGE_NAME_RE.match(canonical)
    if m_lag is not None:
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for '{name}': {list(kwargs)}")
        disc = m_lag.group(1) is not None
        fam = m_lag.group(2)
        deg = int(m_lag.group(3))
        is_3d = m_lag.group(4) is not None
        if is_3d:
            if fam != "P":
                raise ValueError(
                    f"3D hexahedral element '{name}' is not implemented; use 'P{deg}_3D' or 'DG_P{deg}_3D'."
                )
            return LagrangeTetra(deg, discontinuous=disc)
        if fam == "P":
            return LagrangeTriangle(deg, discontinuous=disc)
        return LagrangeQuad(deg, discontinuous=disc)

    raise KeyError(f"Unknown finite element '{name}'. Available: {list_elements()} (plus any (DG_)?(P|Q){{n}}[_3D])")


def list_elements() -> list[str]:
    """Return all registered finite element names."""
    return list(ELEMENTS.keys())


_CELL_TYPE_ALIASES: dict[str, str] = {
    "triangle": "triangle",
    "tri": "triangle",
    "triangular": "triangle",
    "quad": "quad",
    "quadrilateral": "quad",
    "tetra": "tetra",
    "tet": "tetra",
    "tetrahedron": "tetra",
    "tetrahedral": "tetra",
}

_CONTINUITY_ALIASES: dict[str | int, str] = {
    -1: "DG",
    0: "C0",
    1: "C1",
    2: "C2",
    "dg": "DG",
    "c-1": "DG",
    "c^-1": "DG",
    "l2": "DG",
    "discontinuous": "DG",
    "c0": "C0",
    "c^0": "C0",
    "h1": "C0",
    "c1": "C1",
    "c^1": "C1",
    "h2": "C1",
    "c2": "C2",
    "c^2": "C2",
    "h3": "C2",
}

_ELEMENT_CATALOG_CACHE: dict[str, ElementInfo] | None = None


def _build_element_record(name: str, el: FiniteElement) -> ElementInfo:
    """Extract normalized property metadata dictionary for a `FiniteElement` instance."""
    layout = el.dof_layout
    discontinuous = bool(layout.discontinuous)
    nonconforming = bool(el.is_nonconforming)
    conforming = (not discontinuous) and (not nonconforming)
    c_ord = -1 if discontinuous else int(el.continuity_order)
    cont_label = "DG" if c_ord < 0 else f"C{c_ord}"
    supp_curv = el.supported_curved_degrees
    supports_curved = (supp_curv is None) or (len(supp_curv) > 0)
    curved_companion = el.straight_companion is not None
    straight_comp_name: str | None = None
    if el.straight_companion is not None:
        for reg_name, reg_cls in ELEMENTS.items():
            if reg_cls is el.straight_companion:
                straight_comp_name = reg_name
                break
        if straight_comp_name is None:
            straight_comp_name = getattr(el.straight_companion, "name", el.straight_companion.__name__)

    ultra_weak_test = bool(conforming and c_ord >= 1 and int(el.max_supported_deriv) >= 2)
    conforming_kind: Literal["conforming", "nonconforming", "discontinuous"] = (
        "discontinuous" if discontinuous else ("nonconforming" if nonconforming else "conforming")
    )
    return {
        "name": name,
        "cell_type": el.reference_cell.name,
        "dim": int(el.reference_cell.dim),
        "degree": int(el.degree),
        "n_dofs": int(el.n_dofs),
        "default_quad_order": int(el.default_quad_order),
        "value_shape": tuple(el.value_shape),
        "continuity_order": c_ord,
        "continuity": cont_label,
        "continuous": not discontinuous,
        "discontinuous": discontinuous,
        "conforming": conforming,
        "nonconforming": nonconforming,
        "conforming_kind": conforming_kind,
        "macro": bool(el.is_macro),
        "macro_mode": el.macro_mode,
        "curved": supports_curved,
        "curved_companion": curved_companion,
        "straight_companion": straight_comp_name,
        "supported_curved_degrees": supp_curv,
        "h2_compatible": bool(el.is_h2_compatible),
        "ultra_weak_test": ultra_weak_test,
        "max_supported_deriv": int(el.max_supported_deriv),
        "cartesian_rect_only": bool(el.requires_cartesian_rect),
        "axis_aligned_only": bool(el.requires_cartesian_rect),
        "uses_geometry_map_in_transform": bool(el.uses_geometry_map_in_transform),
        "has_vertex_dofs": bool(layout.vertex_dofs) and not discontinuous,
        "has_edge_dofs": bool(layout.edge_dofs) and not discontinuous,
        "has_face_dofs": bool(layout.face_dofs) and not discontinuous,
        "has_cell_dofs": bool(layout.cell_dofs),
    }


def _get_element_catalog() -> dict[str, ElementInfo]:
    global _ELEMENT_CATALOG_CACHE
    if _ELEMENT_CATALOG_CACHE is None:
        _ELEMENT_CATALOG_CACHE = {name: _build_element_record(name, cls()) for name, cls in ELEMENTS.items()}
    return _ELEMENT_CATALOG_CACHE


def element_info(element: str | FiniteElement) -> ElementInfo:
    """Return a property metadata dictionary for any registered/dynamic element name or `FiniteElement` instance."""
    if isinstance(element, FiniteElement):
        return _build_element_record(element.name, element)
    if not isinstance(element, str):
        raise TypeError(f"element_info expects a str or FiniteElement, got {type(element).__name__}.")
    canonical = _ELEMENT_ALIASES.get(element, element)
    catalog = _get_element_catalog()
    if canonical in catalog:
        return cast("ElementInfo", dict(catalog[canonical]))
    el = create_element(element)
    return _build_element_record(element, el)


def _normalize_cell_type_filter(val: str | Sequence[str]) -> set[str]:
    items = [val] if isinstance(val, str) else list(val)
    out: set[str] = set()
    for it in items:
        if not isinstance(it, str):
            raise TypeError(f"cell_type filter entries must be str, got {type(it).__name__}.")
        key = it.lower().strip()
        if key not in _CELL_TYPE_ALIASES:
            raise ValueError(f"Unknown cell_type '{it}'. Expected one of ('triangle', 'quad', 'tetra').")
        out.add(_CELL_TYPE_ALIASES[key])
    return out


def _normalize_continuity_filter(val: str | int | Sequence[str | int]) -> set[str]:
    if isinstance(val, bool):
        raise TypeError("continuity filter cannot be a bool; use 'DG'/'C0'/'C1'/'C2' or -1/0/1/2.")
    items: list[str | int]
    if isinstance(val, str):
        items = [val]
    elif isinstance(val, (int, numbers.Integral)):
        items = [int(val)]
    else:
        items = list(val)
    out: set[str] = set()
    for it in items:
        if isinstance(it, bool):
            raise TypeError("continuity filter cannot be a bool; use 'DG'/'C0'/'C1'/'C2' or -1/0/1/2.")
        key: str | int = int(it) if isinstance(it, numbers.Integral) else str(it).lower().strip()
        if key not in _CONTINUITY_ALIASES:
            raise ValueError(f"Unknown continuity '{it}'. Expected one of ('DG', 'C0', 'C1', 'C2') or (-1, 0, 1, 2).")
        out.add(_CONTINUITY_ALIASES[key])
    return out


_GROUP_BY_EXTRACTORS: dict[str, Callable[[ElementInfo], Any]] = {
    "cell_type": lambda r: r["cell_type"],
    "dim": lambda r: r["dim"],
    "continuity": lambda r: r["continuity"],
    "continuity_order": lambda r: r["continuity_order"],
    "conforming": lambda r: r["conforming_kind"],
    "continuous": lambda r: "continuous" if r["continuous"] else "discontinuous",
    "discontinuous": lambda r: "discontinuous" if r["discontinuous"] else "continuous",
    "nonconforming": lambda r: "nonconforming" if r["nonconforming"] else "not_nonconforming",
    "macro": lambda r: "macro" if r["macro"] else "non_macro",
    "macro_mode": lambda r: "none" if r["macro_mode"] is None else r["macro_mode"],
    "curved": lambda r: "curved" if r["curved"] else "straight_only",
    "curved_companion": lambda r: "curved_companion" if r["curved_companion"] else "standard",
    "h2_compatible": lambda r: "h2_compatible" if r["h2_compatible"] else "not_h2_compatible",
    "ultra_weak_test": lambda r: "ultra_weak_test" if r["ultra_weak_test"] else "not_ultra_weak_test",
    "cartesian_rect_only": lambda r: "cartesian_rect_only" if r["cartesian_rect_only"] else "general_geometry",
    "axis_aligned_only": lambda r: "axis_aligned_only" if r["axis_aligned_only"] else "general_geometry",
    "axis_aligned": lambda r: "axis_aligned_only" if r["axis_aligned_only"] else "general_geometry",
    "max_supported_deriv": lambda r: r["max_supported_deriv"],
    "degree": lambda r: r["degree"],
    "n_dofs": lambda r: r["n_dofs"],
}


def _group_records(records: list[ElementInfo], keys: list[str], details: bool) -> dict[Any, Any]:
    key = keys[0]
    fn = _GROUP_BY_EXTRACTORS[key]
    buckets: dict[Any, list[ElementInfo]] = {}
    for rec in records:
        buckets.setdefault(fn(rec), []).append(rec)
    if len(keys) == 1:
        if details:
            return {k: {r["name"]: dict(r) for r in v} for k, v in buckets.items()}
        return {k: [r["name"] for r in v] for k, v in buckets.items()}
    return {k: _group_records(v, keys[1:], details) for k, v in buckets.items()}


def elements_by_category(
    *,
    cell_type: str | Sequence[str] | None = None,
    dim: int | Sequence[int] | None = None,
    continuity: str | int | Sequence[str | int] | None = None,
    conforming: bool | None = None,
    nonconforming: bool | None = None,
    continuous: bool | None = None,
    discontinuous: bool | None = None,
    macro: bool | None = None,
    macro_mode: str | Sequence[str] | None = None,
    curved: bool | None = None,
    curved_companion: bool | None = None,
    curved_degree: int | None = None,
    h2_compatible: bool | None = None,
    ultra_weak_test: bool | None = None,
    cartesian_rect_only: bool | None = None,
    axis_aligned_only: bool | None = None,
    degree: int | Sequence[int] | None = None,
    min_degree: int | None = None,
    max_degree: int | None = None,
    max_supported_deriv: int | Sequence[int] | None = None,
    min_supported_deriv: int | None = None,
    min_dofs: int | None = None,
    max_dofs: int | None = None,
    group_by: str | Sequence[str] | None = None,
    details: bool = False,
) -> dict[Any, Any] | list[str]:
    """Query or categorize all registered finite elements by geometry, continuity, and element properties.

    Modes
    -----
    1. **Full category overview** (no filter arguments and ``group_by=None``):
       Returns a nested dictionary grouping all registered elements under every standard category:
       ``"cell_type"``, ``"dim"``, ``"continuity"``, ``"conforming"``, ``"continuous"``,
       ``"macro"``, ``"macro_mode"``, ``"curved"``, ``"h2_compatible"``, ``"ultra_weak_test"``,
       ``"cartesian_rect_only"``, ``"max_supported_deriv"``, and ``"degree"``.
    2. **Filtered query** (one or more filter keyword arguments, ``group_by=None``):
       Returns a ``list[str]`` of matching element names (or ``dict[str, dict]`` if ``details=True``).
    3. **Grouped query** (``group_by="continuity"`` or nested ``group_by=("cell_type", "continuity")``):
       Applies any supplied filters first, then groups matching elements by the requested key(s).

    Examples
    --------
    >>> elements_by_category()  # full categorized overview
    >>> elements_by_category(cell_type="quad", continuity="C2", macro=True)
    ['C2FVS', 'KVQ7', 'CurvedKVQ7']
    >>> elements_by_category(cell_type="triangle", continuity="C1", curved=True)
    ['CurvedArgyrisP3', 'CurvedArgyrisP5', 'CurvedBellP3', 'CurvedBellP5']
    >>> elements_by_category(group_by=("cell_type", "continuity"))
    """
    if continuous is not None and discontinuous is not None and bool(continuous) == bool(discontinuous):
        raise ValueError(
            "Conflicting filters: `continuous` and `discontinuous` cannot both have the same boolean value."
        )
    if conforming is True and (nonconforming is True or discontinuous is True or continuous is False):
        raise ValueError("Conflicting filters: `conforming=True` excludes nonconforming and discontinuous elements.")
    if (
        cartesian_rect_only is not None
        and axis_aligned_only is not None
        and bool(cartesian_rect_only) != bool(axis_aligned_only)
    ):
        raise ValueError("Conflicting filters: `cartesian_rect_only` and `axis_aligned_only` disagree.")
    eff_axis_aligned = axis_aligned_only if axis_aligned_only is not None else cartesian_rect_only

    catalog = _get_element_catalog()
    records = list(catalog.values())

    has_filter = any(
        v is not None
        for v in (
            cell_type,
            dim,
            continuity,
            conforming,
            nonconforming,
            continuous,
            discontinuous,
            macro,
            macro_mode,
            curved,
            curved_companion,
            curved_degree,
            h2_compatible,
            ultra_weak_test,
            eff_axis_aligned,
            degree,
            min_degree,
            max_degree,
            max_supported_deriv,
            min_supported_deriv,
            min_dofs,
            max_dofs,
        )
    )

    if cell_type is not None:
        ct_set = _normalize_cell_type_filter(cell_type)
        records = [r for r in records if r["cell_type"] in ct_set]

    if dim is not None:
        if isinstance(dim, bool):
            raise TypeError("dim filter cannot be a bool.")
        if isinstance(dim, (int, numbers.Integral)):
            dim_set = {int(dim)}
        else:
            dim_set = {int(d) for d in dim}
        records = [r for r in records if r["dim"] in dim_set]

    if continuity is not None:
        cont_set = _normalize_continuity_filter(continuity)
        records = [r for r in records if r["continuity"] in cont_set]

    if conforming is not None:
        records = [r for r in records if r["conforming"] is bool(conforming)]

    if nonconforming is not None:
        records = [r for r in records if r["nonconforming"] is bool(nonconforming)]

    if continuous is not None:
        records = [r for r in records if r["continuous"] is bool(continuous)]

    if discontinuous is not None:
        records = [r for r in records if r["discontinuous"] is bool(discontinuous)]

    if macro is not None:
        records = [r for r in records if r["macro"] is bool(macro)]

    if macro_mode is not None:
        mm_set = {macro_mode} if isinstance(macro_mode, str) else set(macro_mode)
        records = [r for r in records if r["macro_mode"] in mm_set]

    if curved is not None:
        records = [r for r in records if r["curved"] is bool(curved)]

    if curved_companion is not None:
        records = [r for r in records if r["curved_companion"] is bool(curved_companion)]

    if curved_degree is not None:
        if isinstance(curved_degree, bool) or not isinstance(curved_degree, numbers.Integral) or int(curved_degree) < 1:
            raise ValueError(f"curved_degree must be an integer >= 1, got {curved_degree!r}.")
        cd = int(curved_degree)
        records = [r for r in records if r["supported_curved_degrees"] is None or cd in r["supported_curved_degrees"]]

    if h2_compatible is not None:
        records = [r for r in records if r["h2_compatible"] is bool(h2_compatible)]

    if ultra_weak_test is not None:
        records = [r for r in records if r["ultra_weak_test"] is bool(ultra_weak_test)]

    if eff_axis_aligned is not None:
        records = [r for r in records if r["axis_aligned_only"] is bool(eff_axis_aligned)]

    if degree is not None:
        if isinstance(degree, bool):
            raise TypeError("degree filter cannot be a bool.")
        if isinstance(degree, (int, numbers.Integral)):
            deg_set = {int(degree)}
        else:
            deg_set = {int(d) for d in degree}
        records = [r for r in records if r["degree"] in deg_set]

    if min_degree is not None:
        records = [r for r in records if r["degree"] >= int(min_degree)]

    if max_degree is not None:
        records = [r for r in records if r["degree"] <= int(max_degree)]

    if max_supported_deriv is not None:
        if isinstance(max_supported_deriv, bool):
            raise TypeError("max_supported_deriv filter cannot be a bool.")
        if isinstance(max_supported_deriv, (int, numbers.Integral)):
            d_set = {int(max_supported_deriv)}
        else:
            d_set = {int(d) for d in max_supported_deriv}
        records = [r for r in records if r["max_supported_deriv"] in d_set]

    if min_supported_deriv is not None:
        records = [r for r in records if r["max_supported_deriv"] >= int(min_supported_deriv)]

    if min_dofs is not None:
        records = [r for r in records if r["n_dofs"] >= int(min_dofs)]

    if max_dofs is not None:
        records = [r for r in records if r["n_dofs"] <= int(max_dofs)]

    if group_by is not None:
        keys = [group_by] if isinstance(group_by, str) else list(group_by)
        if not keys:
            raise ValueError("group_by must be a non-empty category name or sequence of category names.")
        for k in keys:
            if k not in _GROUP_BY_EXTRACTORS:
                raise ValueError(f"Unknown group_by key '{k}'. Valid keys: {tuple(_GROUP_BY_EXTRACTORS)}.")
        return _group_records(records, keys, details=details)

    if not has_filter:
        overview_keys = (
            "cell_type",
            "dim",
            "continuity",
            "conforming",
            "continuous",
            "macro",
            "macro_mode",
            "curved",
            "curved_companion",
            "h2_compatible",
            "ultra_weak_test",
            "cartesian_rect_only",
            "max_supported_deriv",
            "degree",
        )
        out: dict[str, Any] = {}
        for key in overview_keys:
            grouped = _group_records(records, [key], details=details)
            if key == "degree":
                grouped = dict(sorted(grouped.items()))
            elif key == "continuity":
                order = ("DG", "C0", "C1", "C2")
                grouped = {k: grouped[k] for k in order if k in grouped}
            elif key == "macro_mode":
                grouped = {k: v for k, v in grouped.items() if k != "none"}
            out[key] = grouped
        return out

    if details:
        return {r["name"]: dict(r) for r in records}
    return [r["name"] for r in records]
