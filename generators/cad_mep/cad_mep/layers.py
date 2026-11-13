"""Слои выходного DXF: имена, цвета AutoCAD (ACI) и принадлежность системам."""

from __future__ import annotations

# слой -> (система, цвет ACI)
ROUTE_LAYERS: dict[str, tuple[str, int]] = {
    "M-OV-T1": ("heating", 1),
    "M-OV-T2": ("heating", 5),
    "M-PT-VPV": ("fire", 6),
    "M-PT-AUP": ("fire", 30),
    "M-VK-V1": ("water", 3),
    "M-VK-T3": ("water", 40),
    "M-VK-T4": ("water", 150),
    "M-VK-K1": ("sewer", 2),
    "M-VK-K2": ("storm", 130),
    "M-VK-K4": ("drain", 54),
    "M-KV-DR": ("drain", 132),
    "M-OV-VZH": ("vent", 94),
    "M-OV-MO": ("vent", 52),
    "M-OV-VMOP": ("vent", 114),
    "M-OV-PMOP": ("vent", 142),
    "M-OV-TR": ("vent", 8),
    "M-PD-DU": ("smoke", 10),
    "M-PD-KDU": ("smoke", 210),
    "M-PD-DP": ("smoke", 170),
    "M-KV-FR": ("cooling", 4),
}
MARK_LAYERS: dict[str, int] = {"M-NODE": 4, "M-RISER": 7}
# приборы санузлов и кухонь: класс прибора -> слой значка в плане (один цвет ACI на все M-SAN-*)
SAN_LAYERS: dict[str, str] = {
    "bath": "M-SAN-BATH",
    "shower_tray": "M-SAN-SHOWER",
    "wc": "M-SAN-WC",
    "basin": "M-SAN-BASIN",
    "kitchen_sink": "M-SAN-KSINK",
    "washer": "M-SAN-WASHER",
    "mop_sink": "M-SAN-MOPSINK",
}
SAN_ACI = 14
WALL_LAYER = "A-WALL"
WALL_PDF_LAYER = "A-WALL-PDF"
ANNO_LAYER = "M-ANNO"
# контур прибора отопления в плане (v16): прямоугольник по оси прибора, ширина — корпус
DEVICE_LAYER = "M-OV-DEV"
DEVICE_ACI = 6

SYSTEM_OF_LAYER: dict[str, str] = {k: v[0] for k, v in ROUTE_LAYERS.items()}
SYSTEMS = ("heating", "fire", "water", "sewer", "vent", "smoke", "storm", "drain", "cooling")
