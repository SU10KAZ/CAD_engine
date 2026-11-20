"""Координационные оси здания по маркам-кружкам листа: текстовый слой и векторные пути PDF.

На плане оси подписаны кружками с маркой («3.1», «3.А», «12», «Б/2»; общая ось соседних секций —
«4/5.1», ось на несколько секций — «12-14.Г», ось паркинга — «05», «0Е»). Линии осей не примыкают к
кружкам, поэтому положение оси берётся из центров кружков, а не из линий. Кружок принимается, если
это замкнутый почти круговой путь (ломаная из ≥10 отрезков или ≥4 кривых Безье) диаметром в
заданных пределах и в нём ровно одна марка допустимого вида. Кружки одного диаметра, выстроенные в
ряд (одинаковый y), задают вертикальные оси (положение — x центра); в колонку (одинаковый x) —
горизонтальные (положение — y центра). Длина ряда — число разных марок в нём: два кружка одной оси
на её концах ряда не образуют. Диаметр, дающий больше всего выстроенных кружков, — марки осей;
группа кружков другого диаметра с рядом и колонкой (оси паркинга и соседних секций на сводном
плане) добавляет марки, которых ещё нет; прочие кружки с текстом (выноски, узлы) — в `rejected`.

Подтверждение линией: кружок, через центр которого проходит прямая (сумма отрезков одного
направления на линии через центр не короче `axis_line_min_len_ratio` диаметров, допуск
`axis_line_tol_pt`), — марка оси наверняка. Группа выбирается сначала по числу подтверждённых
кружков (если их не меньше `axis_line_min_proven`), потом по числу выстроенных: номера квартир и
помещений в кружках того же вида (лист 31 АР1 объекта 393) больше не перебивают оси, а группа
другого диаметра без линий к осям с линиями не добавляется. Без линий на листе выбор прежний.

Оси под углом к листу (секция, повёрнутая на плане; диагональные оси): кружок, линия через центр
которого отклонена от горизонтали и вертикали не меньше чем на `axis_oblique_min_deg`, в ряды и
колонки не идёт. Такие кружки собираются в семьи по углу линии (допуск
`axis_oblique_family_tol_deg`); ось семьи — запись с `orient: "oblique"`, углом `angle_deg`
(направление линии на отображаемой странице, x вправо, y вниз, 0…180), точкой на оси `point_pt` и
положением `pos_pt` — смещением вдоль нормали (−sin, cos). Семья — от `axis_min_in_line` разных
марок. У вертикальных и горизонтальных осей поля прежние.

Марка — обычный текст PDF; если его в кружке нет, — аннотации «AutoCAD SHX Text»: AutoCAD рисует
шрифты SHX линиями, а текст кладёт скрытыми аннотациями (комплект 228-24 АР2: марки только так).

Кружок, разрезанный на пути по одному отрезку (объект 346, листы корпусов 2, 7, 8: 24 пути на
кружок, под ним белый квадрат), склеивается по общим концам отрезков и проверяется как один путь
(`_split_rings`). Группа кружков другого диаметра добавляется к осям, только если её диаметр
отличается от основного не больше чем в `axis_odd_diameter_ratio` раз: мелкие кружки схемы
расположения корпусов в углу листа (13,4 пт при 22,7 пт у осей корпуса) — не оси плана.

Координаты — в точках PDF, начало в левом верхнем углу ОТОБРАЖАЕМОЙ страницы (как у `heights.py` и
у привязки кадра чертежа). PyMuPDF отдаёт пути и слова в системе неповёрнутой страницы, поэтому
центры кружков переводятся матрицей `page.rotation_matrix`; сопоставление марок и кружков идёт до
перевода, в одной системе. Скрипт ничего не измеряет: оси — только привязка этажей друг к другу.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pymupdf

from cad_walls.errors import WallsError
from cad_walls.params import Params

LABEL = re.compile(
    # секция впереди: «3.1», «4/5.1», «12-14.Г», «0Е», «Б/2»
    r"(?:(?:\d{1,2}(?:[/\-]\d{1,2})?[.\-])?(?:\d{1,3}|0?[А-ЯЁA-Z]{1,2})(?:/\d{1,2})?"
    # секция после оси: «А.2», «11/3.2», «А/3.1», «1/4.1» (листы 393 и 20-1-2022)
    r"|(?:\d{1,3}|[А-ЯЁA-Z]{1,2})(?:/\d{1,2})?\.\d{1,2}"
    # корпус и буквенная ось: «1/Ж», «2/Е» (объект 346)
    r"|\d{1,2}/[А-ЯЁA-Z]{1,2}"
    # ось с одной строчной буквой: подземная часть «2п», «21п», «Цх», «Юп» (объект 346)
    r"|(?:\d{1,3}|[А-ЯЁA-Z]{1,2})[а-яё])"
    # штрих или звёздочка у дополнительной оси: «1*», «А'», «9′»
    r"[*'′’]?"
)
LINE_OPS = frozenset({"l", "c"})
SHX_TITLE = "AutoCAD SHX Text"
# Допуск совпадения концов отрезков, склеиваемых в кружок (`_split_rings`), пт.
SNAP_PT = 0.05


@dataclass(frozen=True)
class Bubble:
    """Кружок с маркой: центр и диаметр в системе страницы до поворота."""

    label: str
    cx: float
    cy: float
    d: float
    # Через центр проходит прямая оси (см. `_line_through`) и её угол, градусы 0…180.
    proven: bool = False
    angle: float | None = None


def is_axis_label(text: str) -> bool:
    """Марка оси: необязательный номер секции («3.», «4/5.», «12-14.»), затем номер или буква(ы)
    (у паркинга — с нулём впереди: «0Е»), доля через «/»; или секция после оси («А.2», «11/3.2»);
    корпус и буква («1/Ж»); ось со строчной буквой («2п», «Цх»);
    в конце — штрих или звёздочка дополнительной оси («1*», «А'»)."""
    return LABEL.fullmatch(text) is not None


def _missing(message: str) -> dict[str, object]:
    return {
        "status": "missing",
        "message": message,
        "diameter_pt": None,
        "items": [],
        "conflicts": [],
        "rejected": 0,
    }


def _r2(v: float) -> float:
    return round(v, 2)


def _circle_center(drawing: dict[str, object], p: Params) -> tuple[float, float, float] | None:
    """Центр и диаметр, если путь — замкнутый круг подходящего размера; иначе None."""
    rect = cast(pymupdf.Rect, drawing["rect"])
    w, h = rect.width, rect.height
    d = (w + h) / 2
    if not p.num("axis_bubble_min_d_pt") <= d <= p.num("axis_bubble_max_d_pt"):
        return None
    if abs(w - h) > p.num("axis_square_tol") * max(w, h):
        return None
    items = cast(Sequence[Sequence[object]], drawing["items"])
    if not items or any(it[0] not in LINE_OPS for it in items):
        return None
    n_line = sum(1 for it in items if it[0] == "l")
    n_curve = len(items) - n_line
    if n_line < p.count("axis_min_segments") and n_curve < p.count("axis_min_beziers"):
        return None
    points: list[pymupdf.Point] = []
    for it in items:
        points.append(cast(pymupdf.Point, it[1]))
        points.append(cast(pymupdf.Point, it[-1]))
    closed = bool(drawing.get("closePath")) or (
        math.dist((points[0].x, points[0].y), (points[-1].x, points[-1].y)) <= 0.05 * d
    )
    if not closed:
        return None
    cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
    radius = d / 2
    tol = p.num("axis_circle_dev") * radius
    if any(abs(math.dist((pt.x, pt.y), (cx, cy)) - radius) > tol for pt in points):
        return None
    return cx, cy, d


def _split_rings(drawings: Sequence[dict[str, object]], p: Params) -> list[dict[str, object]]:
    """Замкнутые ломаные, разрезанные на пути по одному отрезку, — как пути для `_circle_center`.

    Берутся пути ровно из одного отрезка не длиннее хорды кружка наибольшего диаметра при
    `axis_min_segments` сторонах (с запасом 1,5); отрезки склеиваются по концам, совпадающим с
    допуском `SNAP_PT`. Связка, где у каждого конца ровно один сосед, — замкнутый путь.
    """
    n_min = p.count("axis_min_segments")
    longest = math.pi * p.num("axis_bubble_max_d_pt") / n_min * 1.5
    segs: list[tuple[pymupdf.Point, pymupdf.Point]] = []
    for drawing in drawings:
        items = cast(Sequence[Sequence[object]], drawing["items"])
        if len(items) != 1 or items[0][0] != "l":
            continue
        a, b = cast(pymupdf.Point, items[0][1]), cast(pymupdf.Point, items[0][2])
        if 0 < math.dist((a.x, a.y), (b.x, b.y)) <= longest:
            segs.append((a, b))
    if len(segs) < n_min:
        return []
    ends = [pt for a, b in segs for pt in (a, b)]
    cells: dict[tuple[int, int], list[int]] = {}
    for k, pt in enumerate(ends):
        cells.setdefault((math.floor(pt.x / SNAP_PT), math.floor(pt.y / SNAP_PT)), []).append(k)
    # Соседи каждого конца: концы других отрезков в допуске `SNAP_PT`.
    near: list[list[int]] = [[] for _ in ends]
    for k, pt in enumerate(ends):
        gx, gy = math.floor(pt.x / SNAP_PT), math.floor(pt.y / SNAP_PT)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cells.get((gx + dx, gy + dy), ()):
                    if j // 2 == k // 2:
                        continue
                    q = ends[j]
                    if abs(q.x - pt.x) <= SNAP_PT and abs(q.y - pt.y) <= SNAP_PT:
                        near[k].append(j)
    # Выносы оси (одиночный отрезок штрихпунктира, начинающийся в вершине кружка) - висячие
    # отрезки: у них конец без соседей. Их снимают, пока такие есть, - иначе вершина кружка,
    # где они примыкают, получает трёх соседей и кружок не склеивается (листы 346: выносы
    # 12-17 пт короче хорды-предела, листы корпусов 1 и 5).
    alive = set(range(len(segs)))

    def dangling(i: int) -> bool:
        return any(not any(j // 2 in alive for j in near[e]) for e in (2 * i, 2 * i + 1))

    queue = [i for i in range(len(segs)) if dangling(i)]
    while queue:
        i = queue.pop()
        if i not in alive or not dangling(i):
            continue
        alive.discard(i)
        queue.extend(j // 2 for e in (2 * i, 2 * i + 1) for j in near[e] if j // 2 in alive)
    parent = list(range(len(segs)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    partners = [0] * len(ends)
    for k in range(len(ends)):
        if k // 2 not in alive:
            continue
        for j in near[k]:
            if j // 2 in alive:
                partners[k] += 1
                ri, rj = root(k // 2), root(j // 2)
                if ri != rj:
                    parent[ri] = rj
    rings: dict[int, list[int]] = {}
    for i in sorted(alive):
        rings.setdefault(root(i), []).append(i)
    out: list[dict[str, object]] = []
    for members in rings.values():
        if len(members) < n_min:
            continue
        if any(partners[2 * i] != 1 or partners[2 * i + 1] != 1 for i in members):
            continue
        xs = [pt.x for i in members for pt in segs[i]]
        ys = [pt.y for i in members for pt in segs[i]]
        out.append(
            {
                "rect": pymupdf.Rect(min(xs), min(ys), max(xs), max(ys)),
                "items": [("l", segs[i][0], segs[i][1]) for i in members],
                "closePath": True,
            }
        )
    return out


def _label_at(words: Sequence[Sequence[object]], cx: float, cy: float, reach: float) -> str | None:
    """Марка кружка: слова с центром не дальше `reach` от центра кружка, склеенные без пробелов."""
    inside: list[tuple[float, float, str]] = []
    for word in words:
        x0, y0, x1, y1 = (float(cast(float, v)) for v in word[:4])
        if math.dist(((x0 + x1) / 2, (y0 + y1) / 2), (cx, cy)) <= reach:
            inside.append((round(y0, 0), x0, str(word[4])))
    if not inside:
        return None
    text = "".join(t for _, _, t in sorted(inside))
    return text if is_axis_label(text) else None


def _shx_words(page: pymupdf.Page) -> list[tuple[float, float, float, float, str]]:
    """Текст аннотаций «AutoCAD SHX Text» в виде слов: прямоугольник и строка."""
    out: list[tuple[float, float, float, float, str]] = []
    for annot in page.annots() or []:
        info = annot.info
        text = " ".join(str(info.get("content") or "").split())
        if str(info.get("title") or "") != SHX_TITLE or not text:
            continue
        r = annot.rect
        out.append((r.x0, r.y0, r.x1, r.y1, text))
    return out


def _segments(drawings: Sequence[dict[str, object]], min_len: float) -> list[tuple[float, ...]]:
    """Прямые отрезки путей листа длиннее `min_len`: из них проверяется линия оси."""
    out: list[tuple[float, ...]] = []
    for drawing in drawings:
        for it in cast(Sequence[Sequence[object]], drawing["items"]):
            if it[0] != "l":
                continue
            a, b = cast(pymupdf.Point, it[1]), cast(pymupdf.Point, it[2])
            if math.dist((a.x, a.y), (b.x, b.y)) >= min_len:
                out.append((a.x, a.y, b.x, b.y))
    return out


def _line_through(
    segments: Sequence[tuple[float, ...]], cx: float, cy: float, d: float, p: Params
) -> float | None:
    """Угол прямой через центр кружка (градусы 0…180) или None: отрезки, чья линия ближе
    `axis_line_tol_pt` к центру, одного направления (до градуса) и вне кружка, вместе не короче
    `axis_line_min_len_ratio`·d.

    Линии осей к кружкам не примыкают и рвутся штрихпунктиром, поэтому считается сумма кусков на
    одной прямой, а не один отрезок от кружка.
    """
    tol = p.num("axis_line_tol_pt")
    need = p.num("axis_line_min_len_ratio") * d
    by_angle: dict[int, float] = {}
    for x0, y0, x1, y1 in segments:
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if abs((cx - x0) * dy - (cy - y0) * dx) / length > tol:
            continue
        # отрезок целиком внутри кружка (черта в самой марке) — не линия оси
        if max(math.dist((x0, y0), (cx, cy)), math.dist((x1, y1), (cx, cy))) <= d / 2:
            continue
        key = round(math.degrees(math.atan2(dy, dx))) % 180
        by_angle[key] = by_angle.get(key, 0.0) + length
    if not by_angle:
        return None
    # соседние градусы — одна прямая; угол - среднее двух соседних градусов по длине
    best_k = max(by_angle, key=lambda k: by_angle[k] + by_angle.get((k + 1) % 180, 0.0))
    low, high = by_angle[best_k], by_angle.get((best_k + 1) % 180, 0.0)
    if low + high < need:
        return None
    return (best_k + high / (low + high)) % 180


def _chains(values: Sequence[float], tol: float) -> list[list[int]]:
    """Индексы значений, сгруппированные цепочками: соседи в отсортированном ряду ближе `tol`."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and values[i] - values[groups[-1][-1]] <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _by_diameter(bubbles: Sequence[Bubble], rel_tol: float) -> list[list[Bubble]]:
    """Группы кружков одного диаметра: от наименьшего, отклонение от первого в группе ≤ rel_tol."""
    out: list[list[Bubble]] = []
    for b in sorted(bubbles, key=lambda x: x.d):
        if out and b.d - out[-1][0].d <= rel_tol * out[-1][0].d:
            out[-1].append(b)
        else:
            out.append([b])
    return out


@dataclass(frozen=True)
class Aligned:
    """Кружок, выстроенный в ряд (vertical, положение — x) или в колонку (horizontal — y)."""

    bubble: Bubble
    orient: str
    pos: float


def _align(group: Sequence[Bubble], p: Params) -> list[Aligned]:
    """Ряды и колонки группы; кружок — к большему из своих ряда и колонки (равны — к ряду).

    Длина ряда и колонки — число разных марок: кружки одной оси на обоих её концах лежат на одной
    линии поперёк оси и ряда не образуют (у паркинга без ряда вертикальных осей они иначе
    перетягивали горизонтальную ось в вертикальные).
    """
    d = sum(b.d for b in group) / len(group)
    tol = p.num("axis_align_tol_ratio") * d
    need = p.count("axis_min_in_line")
    rows: dict[int, int] = {}
    cols: dict[int, int] = {}
    for chain in _chains([b.cy for b in group], tol):
        distinct = len({group[i].label for i in chain})
        for i in chain:
            rows[i] = distinct
    for chain in _chains([b.cx for b in group], tol):
        distinct = len({group[i].label for i in chain})
        for i in chain:
            cols[i] = distinct
    out: list[Aligned] = []
    for i, b in enumerate(group):
        n_row, n_col = rows[i], cols[i]
        if max(n_row, n_col) < need:
            continue
        if n_row >= n_col:
            out.append(Aligned(b, "vertical", b.cx))
        else:
            out.append(Aligned(b, "horizontal", b.cy))
    return out


def _absorb(
    best: Sequence[Aligned], bubbles: Sequence[Bubble], best_d: float, p: Params
) -> list[Aligned]:
    """Кружки другого диаметра на уже найденных осевых линиях: 3.Б и 3.В крупнее остальных.

    Кружок присоединяется, если его диаметр отличается от диаметра группы не более чем в
    `axis_odd_diameter_ratio` раз, центр лежит на линии (в ряду или колонке) найденных кружков
    с допуском `axis_align_tol_ratio` и такой марки в этой ориентации ещё нет. Новых рядов и
    колонок присоединённые кружки не создают.
    """
    tol = p.num("axis_align_tol_ratio") * best_d
    ratio = p.num("axis_odd_diameter_ratio")
    used = {(a.bubble.label, a.orient) for a in best}
    taken = {id(a.bubble) for a in best}
    rows = [a.bubble.cy for a in best if a.orient == "vertical"]
    cols = [a.bubble.cx for a in best if a.orient == "horizontal"]
    row_y = sum(rows) / len(rows) if rows else None
    col_x = sum(cols) / len(cols) if cols else None
    out: list[Aligned] = []
    for b in bubbles:
        if id(b) in taken or not best_d / ratio <= b.d <= best_d * ratio:
            continue
        on_row = row_y is not None and abs(b.cy - row_y) <= tol
        on_col = col_x is not None and abs(b.cx - col_x) <= tol
        if on_row == on_col:
            continue
        orient = "vertical" if on_row else "horizontal"
        if (b.label, orient) in used:
            continue
        used.add((b.label, orient))
        out.append(Aligned(b, orient, b.cx if on_row else b.cy))
    return out


def _other_diameters(
    best: Sequence[Aligned],
    groups: Sequence[Sequence[Aligned]],
    by_lines: bool,
    best_d: float = 0.0,
    ratio: float = 0.0,
) -> list[Aligned]:
    """Оси из групп другого диаметра: на сводном плане паркинг и секции подписаны кружками разного
    размера (лист 8 АР1.2 объекта 342: секции 16-20 — 22,7 пт, паркинг и секции 8-10 — 16,9 пт).

    Группа берётся, только если в ней есть и ряд, и колонка (выноски и узлы в одну линию осями не
    становятся), и только марками, которых в этой ориентации ещё нет: основную группу она не
    перебивает и конфликтов с ней не создаёт. Если основная группа подтверждена линиями
    (`by_lines`), другая берётся, только когда линиями подтверждена хотя бы половина её кружков:
    номера помещений в кружках стоят рядами и колонками, но линий осей через них нет.

    Группа с диаметром, отличным от `best_d` больше чем в `ratio` раз, не берётся (v1.23): схема
    расположения корпусов в углу листа объекта 346 (13,4 пт при 22,7 пт у осей корпуса) несёт марки
    других корпусов, и они садились на этаж как его оси.
    """
    used = {(a.bubble.label, a.orient) for a in best}
    out: list[Aligned] = []
    for aligned in groups:
        if aligned is best or {a.orient for a in aligned} != {"vertical", "horizontal"}:
            continue
        group_d = sum(a.bubble.d for a in aligned) / len(aligned)
        if best_d and ratio and not best_d / ratio <= group_d <= best_d * ratio:
            continue
        if by_lines and 2 * sum(1 for a in aligned if a.bubble.proven) < len(aligned):
            continue
        fresh = [a for a in aligned if (a.bubble.label, a.orient) not in used]
        used.update((a.bubble.label, a.orient) for a in fresh)
        out.extend(fresh)
    return out


def _nearest_cluster(
    found: Sequence[Aligned], tol: float, zone: tuple[float, float] | None
) -> tuple[list[Aligned], float] | None:
    """Кружки одной марки в расхождении: те, что у вида плана, если они однозначно ближе всех, и
    смещение до ближайшего из остальных положений.

    На листе два плана с одной сеткой (корпус 3 объекта 346: «План выхода на кровлю» над «Планом
    кровли») - одна марка подписана дважды, на каждом плане. Положения дальше `tol` друг от друга
    образуют кластеры; `zone` - отрезок вида плана вдоль оси марки (x для вертикальных, y для
    горизонтальных). Берётся кластер, ближайший к виду, при условии что остальные дальше от него
    не меньше чем на `tol`.
    """
    if zone is None:
        return None
    order = sorted(found, key=lambda a: a.pos)
    clusters: list[list[Aligned]] = []
    for a in order:
        if clusters and a.pos - clusters[-1][-1].pos <= tol:
            clusters[-1].append(a)
        else:
            clusters.append([a])
    lo, hi = zone

    def mean(cluster: Sequence[Aligned]) -> float:
        return sum(a.pos for a in cluster) / len(cluster)

    def gap(cluster: Sequence[Aligned]) -> float:
        return max(lo - mean(cluster), mean(cluster) - hi, 0.0)

    ranked = sorted(clusters, key=gap)
    if len(ranked) < 2 or gap(ranked[1]) - gap(ranked[0]) < tol:
        return None
    return ranked[0], mean(ranked[1]) - mean(ranked[0])


def _merge(
    aligned: Sequence[Aligned],
    tol: float,
    zone: tuple[float, float, float, float] | None = None,
) -> tuple[list[dict[str, object]], list[str]]:
    """Одна запись на (марка, ориентация); дубли дальше `tol` - конфликт, марка выпадает.

    Исключение - лист с двумя планами одной сетки: `zone` (прямоугольник вида, пт) выбирает план,
    но только целиком - все расходящиеся марки выбраны однозначно, а второй план у всех смещён на
    один и тот же вектор (копия плана). Иначе (вид захватывает оба плана, марки выбираются
    вразнобой) - конфликты, как без `zone`.
    """
    keyed: dict[tuple[str, str], list[Aligned]] = {}
    for a in aligned:
        keyed.setdefault((a.bubble.label, a.orient), []).append(a)
    picks: dict[tuple[str, str], tuple[list[Aligned], float]] = {}
    split = [
        key
        for key, found in keyed.items()
        if max(a.pos for a in found) - min(a.pos for a in found) > tol
    ]
    if zone is not None and split:
        for key in split:
            span = (zone[0], zone[2]) if key[1] == "vertical" else (zone[1], zone[3])
            chosen = _nearest_cluster(keyed[key], tol, span)
            if chosen is not None:
                picks[key] = chosen
        shifts: dict[str, list[float]] = {"vertical": [], "horizontal": []}
        for (_label, orient), (_found, shift) in picks.items():
            shifts[orient].append(shift)
        agreed = len(picks) == len(split) and all(
            max(v) - min(v) <= tol for v in shifts.values() if v
        )
        if not agreed:
            picks = {}
    items: list[dict[str, object]] = []
    conflicts: set[str] = set()
    for (label, orient), found in keyed.items():
        if (label, orient) in picks:
            found = picks[(label, orient)][0]
        positions = [a.pos for a in found]
        if max(positions) - min(positions) > tol:
            conflicts.add(label)
            continue
        centers = sorted({(_r2(a.bubble.cx), _r2(a.bubble.cy)) for a in found})
        items.append(
            {
                "label": label,
                "orient": orient,
                "pos_pt": _r2(sum(positions) / len(positions)),
                "bubbles_pt": [[x, y] for x, y in centers],
            }
        )
    items.sort(key=lambda it: (it["orient"] != "vertical", cast(float, it["pos_pt"])))
    return items, sorted(conflicts)


def _to_display(page: pymupdf.Page, bubbles: Sequence[Bubble]) -> list[Bubble]:
    """Центры кружков — в системе отображаемой страницы (с учётом /Rotate)."""
    if not page.rotation:
        return list(bubbles)
    turn = pymupdf.Matrix(page.rotation_matrix)
    turn.e = turn.f = 0
    out: list[Bubble] = []
    for b in bubbles:
        pt = pymupdf.Point(b.cx, b.cy) * page.rotation_matrix
        angle = b.angle
        if angle is not None:
            u = pymupdf.Point(math.cos(math.radians(angle)), math.sin(math.radians(angle))) * turn
            angle = math.degrees(math.atan2(u.y, u.x)) % 180
        out.append(Bubble(b.label, pt.x, pt.y, b.d, b.proven, angle))
    return out


def _find_bubbles(page: pymupdf.Page, p: Params) -> list[Bubble]:
    words = cast(Sequence[Sequence[object]], page.get_text("words"))
    shx: list[tuple[float, float, float, float, str]] | None = None
    drawings = page.get_drawings()
    circles: list[tuple[float, float, float, str]] = []
    for drawing in [*drawings, *_split_rings(drawings, p)]:
        circle = _circle_center(drawing, p)
        if circle is None:
            continue
        cx, cy, d = circle
        reach = p.num("axis_label_reach_ratio") * d / 2
        label = _label_at(words, cx, cy, reach)
        if label is None:
            if shx is None:
                shx = _shx_words(page)
            label = _label_at(shx, cx, cy, reach) if shx else None
        if label is not None:
            circles.append((cx, cy, d, label))
    if not circles:
        return []
    segments = _segments(drawings, p.num("axis_line_min_seg_pt"))
    out: list[Bubble] = []
    for cx, cy, d, label in circles:
        angle = _line_through(segments, cx, cy, d, p)
        out.append(Bubble(label, cx, cy, d, angle is not None, angle))
    return out


def _off_grid(angle: float) -> float:
    """Отклонение направления от горизонтали или вертикали листа, градусы 0…45."""
    a = angle % 90
    return min(a, 90 - a)


def _oblique(
    bubbles: Sequence[Bubble], p: Params, plan_d: float | None
) -> tuple[list[dict[str, object]], list[str], int]:
    """Оси под углом: семьи кружков по углу линии; записи осей, конфликты, число взятых кружков.

    `plan_d` - диаметр кружков осей плана по сетке листа: семья с кружками крупнее или мельче в
    `axis_odd_diameter_ratio` раз - схема расположения корпусов в углу листа (объект 346: 13,4 пт
    при 22,7 пт у осей корпуса), а не оси этого плана.
    """
    if not bubbles:
        return [], [], 0
    ratio = p.num("axis_odd_diameter_ratio")
    family_tol = p.num("axis_oblique_family_tol_deg")
    need = p.count("axis_min_in_line")
    order = sorted(bubbles, key=lambda b: cast(float, b.angle))
    families: list[list[Bubble]] = []
    for b in order:
        if families and cast(float, b.angle) - cast(float, families[-1][-1].angle) <= family_tol:
            families[-1].append(b)
        else:
            families.append([b])
    items: list[dict[str, object]] = []
    conflicts: set[str] = set()
    used = 0
    for family in families:
        if len({b.label for b in family}) < need:
            continue
        family_d = sum(b.d for b in family) / len(family)
        if plan_d and not plan_d / ratio <= family_d <= plan_d * ratio:
            continue
        # средний угол по длине семьи; все углы семьи далеко от 0 и 180 (см. `_off_grid`)
        angle = sum(cast(float, b.angle) for b in family) / len(family)
        a = math.radians(angle)
        ux, uy = math.cos(a), math.sin(a)
        nx, ny = -uy, ux
        d = sum(b.d for b in family) / len(family)
        tol = p.num("axis_align_tol_ratio") * d
        by_label: dict[str, list[Bubble]] = {}
        for b in family:
            by_label.setdefault(b.label, []).append(b)
        found: list[dict[str, object]] = []
        for label, marks in by_label.items():
            offsets = [b.cx * nx + b.cy * ny for b in marks]
            if max(offsets) - min(offsets) > tol:
                conflicts.add(label)
                continue
            pos = sum(offsets) / len(offsets)
            first = marks[0]
            shift = first.cx * nx + first.cy * ny - pos
            found.append(
                {
                    "label": label,
                    "orient": "oblique",
                    "angle_deg": _r2(angle),
                    "pos_pt": _r2(pos),
                    "point_pt": [_r2(first.cx - shift * nx), _r2(first.cy - shift * ny)],
                    "bubbles_pt": sorted([[_r2(b.cx), _r2(b.cy)] for b in marks]),
                }
            )
        if len(found) >= need:
            items.extend(sorted(found, key=lambda it: cast(float, it["pos_pt"])))
            used += sum(len(by_label[str(it["label"])]) for it in found)
    return items, sorted(conflicts), used


_CORPS_PREFIX = re.compile(r"^(\d+)/")


def _scheme_bubbles(found: Sequence[Bubble], page: pymupdf.Page, p: Params) -> set[int]:
    """Кружки схемы расположения корпусов в углу листа (`id` кружков).

    Схема - группа кружков одного диаметра, марки которой принадлежат не меньше чем
    `axis_scheme_min_prefixes` разным корпусам («N/X»), а габарит центров не больше доли
    `axis_scheme_max_extent_ratio` меньшей стороны листа. План несёт оси одного-двух корпусов
    и занимает лист. Оси плана, повёрнутые к листу, в ряды и колонки не идут, и без этого отбора
    схема (37 кружков в квадрате 274 на 253 пт) выигрывала у них по числу выстроенных кружков:
    стилобат ЖД4 объекта 346, листы 9, 10, 17, 18, 25, 26, 31.
    """
    need = p.count("axis_scheme_min_prefixes")
    limit = p.num("axis_scheme_max_extent_ratio") * min(page.rect.width, page.rect.height)
    out: set[int] = set()
    for group in _by_diameter(found, p.num("axis_diameter_tol")):
        prefixes = {m.group(1) for b in group if (m := _CORPS_PREFIX.match(b.label))}
        xs = [b.cx for b in group]
        ys = [b.cy for b in group]
        if len(prefixes) >= need and max(max(xs) - min(xs), max(ys) - min(ys)) <= limit:
            out.update(id(b) for b in group)
    return out


def read_axes_page(
    page: pymupdf.Page,
    p: Params,
    zone: tuple[float, float, float, float] | None = None,
) -> dict[str, object]:
    """Блок `axes` по открытой странице (см. `read_axes`)."""
    found = _to_display(page, _find_bubbles(page, p))
    scheme = _scheme_bubbles(found, page, p)
    found = [b for b in found if id(b) not in scheme]
    if not found:
        return _missing("На листе не найдены марки осей (кружки с номером или буквой)")
    min_off = p.num("axis_oblique_min_deg")
    slanted = [b for b in found if b.angle is not None and _off_grid(b.angle) >= min_off]
    bubbles = [b for b in found if not (b.angle is not None and _off_grid(b.angle) >= min_off)]
    main: list[Aligned] = []
    best_d = 0.0
    groups: list[list[Aligned]] = []
    best_score = (0, 0)
    for group in _by_diameter(bubbles, p.num("axis_diameter_tol")):
        aligned = _align(group, p)
        groups.append(aligned)
        # сначала подтверждённые линией, потом все выстроенные; без линий на листе - как прежде
        # меньше `axis_line_min_proven` подтверждённых - случайные совпадения, а не линии осей
        proven = sum(1 for a in aligned if a.bubble.proven)
        score = (proven if proven >= p.count("axis_line_min_proven") else 0, len(aligned))
        if aligned and score > best_score:
            main, best_d, best_score = aligned, sum(b.d for b in group) / len(group), score
    o_items, o_conflicts, o_used = _oblique(slanted, p, best_d if main else None)
    if not main and not o_items:
        return _missing("Кружки с марками есть, но не выстроены в ряды или колонки: оси не найдены")
    by_lines = best_score[0] > 0
    ratio = p.num("axis_odd_diameter_ratio")
    best = [*main, *_other_diameters(main, groups, by_lines, best_d, ratio)] if main else []
    tol = p.num("axis_align_tol_ratio") * best_d
    items, conflicts = _merge(best, tol, zone)
    if items:
        # Присоединяются только к осям основной группы, прошедшим слияние: конфликтные марки линию
        # не задают; уже взятые кружки и марки повторно не берутся
        kept = {(str(it["label"]), str(it["orient"])) for it in items}
        solid = [a for a in main if (a.bubble.label, a.orient) in kept]
        taken = {id(a.bubble) for a in best}
        used = {(a.bubble.label, a.orient) for a in best}
        # при осях, подтверждённых линиями, присоединяются только подтверждённые кружки
        rest = [b for b in bubbles if id(b) not in taken and (b.proven or not by_lines)]
        extra = [
            a for a in _absorb(solid, rest, best_d, p) if (a.bubble.label, a.orient) not in used
        ]
        if extra:
            best = [*best, *extra]
            items, conflicts = _merge(best, tol, zone)
    rejected = len(found) - len(best) - o_used
    n_v = sum(1 for it in items if it["orient"] == "vertical")
    n_h = len(items) - n_v
    # направления: вертикаль, горизонталь и семьи осей под углом (по углу)
    directions = int(n_v > 0) + int(n_h > 0) + len({it["angle_deg"] for it in o_items})
    conflicts = sorted({*conflicts, *o_conflicts})
    if o_items:
        if not best_d:
            best_d = sum(b.d for b in slanted) / len(slanted)
        items = [*items, *o_items]
    message: str | None = None
    status = "found"
    if directions < 2:
        status = "partial" if items else "missing"
        if not items:
            message = "Все найденные оси конфликтуют по положению"
        elif o_items:
            message = "Найдены только оси одного направления (под углом к листу)"
        else:
            side = "горизонтальные" if n_v else "вертикальные"
            message = f"Найдены только оси одного направления: не найдены {side}"
    if conflicts:
        tail = f"Марки с конфликтом положения исключены: {', '.join(conflicts)}"
        message = f"{message}. {tail}" if message else tail
    return {
        "status": status,
        "message": message,
        "diameter_pt": _r2(best_d) if items else None,
        "items": items,
        "conflicts": conflicts,
        "rejected": rejected,
    }


def read_axes(
    pdf: Path | None,
    page: int | None,
    p: Params,
    zone: tuple[float, float, float, float] | None = None,
) -> dict[str, object]:
    """Блок `axes`; без PDF — статус `missing` с текстом, нечитаемый PDF — ошибка входа."""
    if pdf is None or page is None:
        return _missing("PDF плана не передан: оси не определены")
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise WallsError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if not 0 <= page < doc.page_count:
            raise WallsError("bad_page", f"в PDF нет страницы с индексом {page}")
        return read_axes_page(doc[page], p, zone)
    finally:
        doc.close()
