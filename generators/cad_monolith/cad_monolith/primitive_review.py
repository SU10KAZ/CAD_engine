"""Локальная сверка кандидатов с примитивами PDF. Не меняет рабочие кольца."""

from __future__ import annotations

import re
from itertools import pairwise

import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith import page_cache
from cad_monolith.axes import Window

_VOID = re.compile(r"^(?:отв(?:\.|ерстие)?|шахта|про[её]м|лестница|opening|shaft)$", re.I)


class PrimitiveReview:
    """Поиск только среди исходных рёбер и слов того же вида, без синтеза координат."""

    @staticmethod
    def has_label(page: pymupdf.Page, allowed: BaseGeometry) -> bool:
        return any(
            _VOID.fullmatch(word) and allowed.covers(Point((x + u) / 2, (y + v) / 2))
            for x, y, u, v, word, *_ in page_cache.words(page)
        )

    def __init__(self, page: pymupdf.Page, win: Window, allowed: BaseGeometry) -> None:
        self.allowed = allowed
        self.edges: list[LineString] = []
        self.ids: list[str] = []
        self.labels: list[str] = []
        self.points: list[Point] = []
        for x, y, u, v, word, block, line, index in page_cache.words(page):
            if _VOID.fullmatch(word):
                center = Point((x + u) / 2, (y + v) / 2)
                if allowed.covers(center):
                    self.points.append(center)
                    self.labels.append(f"{page.number + 1}:{block}:{line}:{index}")
        self.words = STRtree(self.points)
        self.frames: list[Polygon] = []
        region = pymupdf.Rect(win)
        clips: list[int] = []
        for path in page_cache.drawings(page, extended=True):
            while clips and clips[-1] >= path["level"]:
                clips.pop()
            if path["type"] == "clip":
                clips.append(path["level"])
            if clips or path["type"] not in ("s", "fs") or not path.get("stroke_opacity"):
                continue
            bounds = path["rect"]
            if bounds.x1 < region.x0 or bounds.x0 > region.x1:
                continue
            if bounds.y1 < region.y0 or bounds.y0 > region.y1:
                continue
            for i, item in enumerate(path["items"]):
                if item[0] == "l":
                    points = [tuple(item[1]), tuple(item[2])]
                elif item[0] == "re":
                    frame = box(*item[1])
                    points = list(frame.exterior.coords)
                    if self.labels and frame.area and allowed.contains_properly(frame):
                        self.frames.append(frame)
                else:
                    continue
                for j, (a, b) in enumerate(pairwise(points)):
                    edge = LineString([a, b])
                    if edge.length > 0 and allowed.intersects(edge):
                        self.edges.append(edge)
                        self.ids.append(f"{page.number + 1}:{path['seqno']}:{i}:{j}")
        self.strokes = STRtree(self.edges)

    def missing(self, material: BaseGeometry, vertical: BaseGeometry) -> list[Polygon]:
        """Однозначная рамка подписи внутри сплошной плиты — только вопрос инженеру."""
        if not self.frames:
            return []
        tree = STRtree(self.frames)
        result = []
        for point in self.points:
            ids = tree.query(point, predicate="within")
            if len(ids) != 1:
                continue
            frame = self.frames[int(ids[0])]
            if (
                material.contains_properly(frame)
                and vertical.disjoint(frame)
                and len(self.words.query(frame, predicate="contains")) == 1
            ):
                result.append(frame)
        return result

    def evidence(self, shape: Polygon, tolerance: float) -> dict[str, object]:
        """Для каждой стороны — единственная параллельная опора либо отказ."""
        hits = []
        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        supported = 0.0
        ambiguous = 0
        ring = shape.exterior
        for side, (a, b) in enumerate(pairwise(ring.coords)):
            line = LineString([a, b])
            if not line.length:
                continue
            near = self.strokes.query(line, predicate="dwithin", distance=tolerance)
            choices = []
            for idx in near:
                edge = self.edges[int(idx)]
                # Оба конца должны лежать в коридоре одного и того же отрезка.
                error = max(edge.distance(Point(p)) for p in (a, b))
                if error > min(tolerance, line.length * 0.05):
                    continue
                choices.append((error, int(idx)))
            if len(choices) > 1:
                ambiguous += 1
            elif choices:
                error, index = choices[0]
                primitive = self.ids[index]
                hits.append({"side": side, "primitive": primitive, "offset_pt": round(error, 4)})
                supported += line.length
                if side < 64:
                    u, v = self.edges[index].coords
                    if Point(a).distance(Point(u)) > Point(a).distance(Point(v)):
                        u, v = v, u
                    if max(Point(a).distance(Point(u)), Point(b).distance(Point(v))) <= tolerance:
                        segments.append((u, v))
        labels = sorted(
            self.labels[int(i)]
            for i in self.words.query(shape, predicate="dwithin", distance=tolerance * 2)
        )
        share = supported / ring.length if ring.length else 0
        strong = share >= 0.9 and not ambiguous
        # Только целые рёбра с общими концами. Никаких продолжений прямых,
        # замыкания разрывов или потери внутренних колец при предпросмотре.
        source_ring = None
        if (
            not shape.interiors
            and strong
            and len(segments) == len(ring.coords) - 1
            and all(b == segments[(i + 1) % len(segments)][0] for i, (_, b) in enumerate(segments))
        ):
            candidate = Polygon([a for a, _ in segments])
            if candidate.is_valid and candidate.area > 0 and self.allowed.covers(candidate):
                source_ring = list(candidate.exterior.coords)[:-1]
        return {
            "schema": "cad_monolith.primitive_review.v1",
            "source_ring_pt": source_ring,
            "edges": hits[:64],
            "edge_count": len(hits),
            "ambiguous": ambiguous,
            "support": round(share, 4),
            "labels": labels[:8],
            "edge_match": strong,
            "suggestion": "possible_opening" if strong and len(labels) == 1 else "review",
        }
