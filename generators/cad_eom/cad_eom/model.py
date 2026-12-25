"""Результат генератора: 3D-полилинии трасс, приборы, щиты, квартиры, замечания.

Координаты внутри генератора — локальные мм модели листа cad_mep (мм DXF вида минус (fx0, fy0)),
z — от чистого пола этажа. В выход (output.py) уходят мм DXF вида.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cad_mep.issues import Issue

Pt = tuple[float, float]
Pt3 = tuple[float, float, float]

# слои выхода: ЭОМ и СС (контракт eom_routes3d.json) и цвет ACI в eom_routes.dxf
EO_LAYERS: dict[str, int] = {
    "E-EO-FEED": 1,
    "E-EO-LT": 2,
    "E-EO-MOP": 30,
    "E-EO-PE": 3,
    "E-EO-RISER": 6,
    "E-EO-DEV": 7,
    "E-EO-EM": 240,
}
SS_LAYERS: dict[str, int] = {
    "E-SS-TRAY": 5,
    "E-SS-OPT": 40,
    "E-SS-UTP": 150,
    "E-SS-RAD": 130,
    "E-SS-RISER": 210,
    "E-SS-DEV": 4,
}
LAYERS: dict[str, int] = {**EO_LAYERS, **SS_LAYERS}

# ключи семейств (families.py plangeom-ss): subtype приборов
SUBTYPES = (
    "panel_floor",
    "panel_shell",
    "light_temp",
    "switch_temp",
    "junction_box",
    "bonding_box",
    "light_mop",
    "light_em",
    "switch_mop",
    "motion_sensor",
    "exit_sign",
    "ss_floor_cabinet",
    "ss_optical_socket",
    "ss_radio_socket",
    "ss_intercom_outlet",
    "doorbell_leads",
    "ss_alert_speaker",
    "sleeve_32",
    "sleeve_50",
)


@dataclass
class Poly:
    layer: str
    pts: list[Pt3]
    shape: str  # round | rect
    dn_mm: int | None
    w_mm: int | None
    h_mm: int | None
    item: str
    apt: str | None = None
    tree: str | None = None  # дерево для проверки топологии (в выход не идёт)


@dataclass
class Elem:
    type: str  # device | box | sleeve
    subtype: str
    layer: str
    pos: Pt3
    axis: Pt3
    w_mm: int
    h_mm: int
    d_mm: int
    name: str
    apt: str | None = None
    outer_d_mm: int | None = None
    length_mm: int | None = None


@dataclass
class Line:
    """Кабельная линия для ведомости: длины по трассе (мм) и правило запаса."""

    system: str
    item: str
    apt: str | None
    rise_mm: float
    line_mm: float
    drop_mm: float
    termination: bool = True

    @property
    def route_mm(self) -> float:
        return self.rise_mm + self.line_mm + self.drop_mm


@dataclass
class Carrier:
    """Трасса-носитель (лоток, труба вне кабельной линии): длина по геометрии, мм."""

    system: str
    item: str
    apt: str | None
    length_mm: float


@dataclass
class Count:
    system: str
    item: str
    apt: str | None
    qty: int = 1


@dataclass
class FloorPanel:
    """Этажный щит: место на лицевой грани ниши и свои квартиры."""

    name: str
    face: Pt
    node: int
    riser: Pt  # стояк ЭО этого щита в шахте
    apts: list[int] = field(default_factory=list)
    width_mm: int | None = None
    width_source: str | None = None  # operator | table; None — ширина не определена


@dataclass
class Niche:
    """Ниша шахт ЭО: щиты в ряд, один шкаф СС и начало сети освещения МОП на нишу."""

    shaft_id: str
    shaft_ids: list[str]
    face: Pt
    normal: Pt  # в МОП
    node: int
    apts: list[int] = field(default_factory=list)
    panels: list[FloorPanel] = field(default_factory=list)
    row_center: Pt = (0.0, 0.0)
    row_half_mm: float = 0.0
    cabinet_face: Pt | None = None
    cabinet_normal: Pt | None = None
    cabinet_node: int | None = None
    cabinet_shaft: str | None = None

    @property
    def name(self) -> str:
        return ", ".join(fp.name for fp in self.panels)


@dataclass
class Result:
    polys: list[Poly] = field(default_factory=list)
    elems: list[Elem] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    carriers: list[Carrier] = field(default_factory=list)
    counts: list[Count] = field(default_factory=list)
    apts: dict[int, dict[str, object]] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    # деревья для проверки: имя -> (слой, корень, концевые точки приборов)
    trees: dict[str, tuple[str, Pt, list[Pt]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def issue(self, code: str, message: str, apt: str | None = None) -> None:
        self.issues.append(Issue(code, message, apt))
