"""Свидетельства для локальной проверки фрагментов, без изменения исходных масок."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from cad_monolith.plan_masks import Fragment

Matrix = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class Match:
    index: int
    score: float


def section_changes(
    lower: Sequence[Polygon], upper_aligned: Sequence[Polygon],
) -> dict[int, Match]:
    """Вложенные сечения в одной системе. Оставить разветвления для проверки."""
    candidates: dict[int, list[Match]] = {}
    owners: Counter[int] = Counter()
    tree = STRtree(upper_aligned)
    for i, shape in enumerate(lower):
        for pos in tree.query(shape):
            j = int(pos)
            other = upper_aligned[j]
            overlap = shape.intersection(other).area
            small = min(shape.area, other.area)
            if small <= 0 or overlap < .05 * small:
                continue
            owners[j] += 1
            candidates.setdefault(i, []).append(Match(j, float(overlap / small)))
    changes = {}
    for i, hits in candidates.items():
        if len(hits) != 1:
            continue
        hit = hits[0]
        if owners[hit.index] != 1 or hit.score < .93:
            continue
        a, b = lower[i].area, upper_aligned[hit.index].area
        if .35 <= min(a, b) / max(a, b) < .80:
            changes[i] = hit
    return changes


def paired_voids(fragments: Sequence[Fragment], threshold: float = 0.75) -> dict[int, Match]:
    """Возможная вставка в вырез: только взаимно однозначное площадное совпадение."""
    if not 0.5 < threshold <= 1:
        raise ValueError("invalid_pair_threshold")
    rings = [i for i, f in enumerate(fragments) if f.reason == "small_ring" and f.origin == "ring"]
    tree = STRtree([fragments[i].shape for i in rings])
    hits: dict[int, list[Match]] = {}
    for i, f in enumerate(fragments):
        if f.origin not in {"vertical", "slab"} or f.reason != "small_component":
            continue
        for pos in tree.query(f.shape):
            j = rings[int(pos)]
            ring = fragments[j].shape
            score = float(f.shape.intersection(ring).area / max(f.shape.area, ring.area))
            if score >= threshold:
                hits.setdefault(i, []).append(Match(j, score))
                hits.setdefault(j, []).append(Match(i, score))
    return {
        i: matches[0]
        for i, matches in hits.items()
        if len(matches) == 1 and len(hits[matches[0].index]) == 1
    }


def aligned_matches(
    subjects: Sequence[Polygon],
    references: Sequence[Polygon],
    matrices: Sequence[Matrix],
    threshold: float = 0.8,
) -> dict[int, Match]:
    """Один и тот же полигон другого вида должен совпасть по всем общим сеткам."""
    if not matrices or not 0.5 < threshold <= 1:
        raise ValueError("invalid_alignment")
    if not subjects or not references:
        return {}
    common: dict[tuple[int, int], float] = {}
    tree = STRtree(subjects)
    for step, (a, b, c, d, x, y) in enumerate(matrices):
        scores: dict[tuple[int, int], float] = {}
        for j, ref in enumerate(references):
            moved = affine_transform(ref, [a, c, b, d, x, y])
            for pos in tree.query(moved):
                i = int(pos)
                shape = subjects[i]
                overlap = shape.intersection(moved).area
                iou = float(overlap / (shape.area + moved.area - overlap))
                if iou >= threshold and (step == 0 or (i, j) in common):
                    scores[i, j] = min(iou, common.get((i, j), 1.0))
        common = scores
        if not common:
            break
    left = Counter(i for i, _ in common)
    right = Counter(j for _, j in common)
    return {
        i: Match(j, score)
        for (i, j), score in common.items()
        if left[i] == right[j] == 1
    }
