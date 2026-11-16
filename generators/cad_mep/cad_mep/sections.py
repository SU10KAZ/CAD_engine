"""Разрезы АР по текстовому слою PDF: чистый пол → низ плиты по размерной цепочке этажей.

Кандидат, не факт: уровни `observed` из текста листа разреза (заголовок «Корпус 9. Секция 3.
Разрез 4-4», горизонтальные отметки «+87,200», повёрнутые размерные числа «3 000» / «300»).
В расчёт значение идёт только после принятия человеком на стороне потребителя
(`run_mep.py --clear-height-mm`).

Масштаб и перевод pt в мм не используются: длина звена — число с листа. Положение текста — только
расклад по местам (v16.5): столбец отметок даёт шкалу листа «y надписи ↔ отметка» (прямая по самим
отметкам; абсолютные и чужие отметки выпадают), звено размера попадает в интервал между соседними
отметками, где стоит центр его текста. Текст отметки стоит на полке над линией уровня: сдвиг
находится по звеньям, полоса уровня — между линиями уровня, а не между надписями. Интервал сходится,
когда набор его звеньев (до 4) даёт разность отметок точно, а опорное звено стоит на своём месте;
так разбираются и несколько параллельных размерных линий в одном столбце (высота этажа, плита и
чистая, окна). Векторная геометрия не читается; допуски компоновки (pt) — в params/v1.json.

Высоты окон (v3): набор ровно из 4 звеньев одной размерной линии — плита, подоконник, окно,
надоконная часть. Плита — единственное наименьшее звено (не больше section_structure_max_mm),
остальные три снизу вверх — подоконник, окно, остаток. Иначе роли other и замечание
section_window_chain_unclear. Набор из 3 звеньев окном не считается (section_chain_complex). Окно
меряется от чистого пола (нижняя отметка интервала).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pymupdf

from cad_mep import elevations
from cad_mep.elevations import fmt_mark
from cad_mep.errors import MepError
from cad_mep.params import Params, load_params
from cad_mep.version import GENERATOR_VERSION

SECTIONS_SCHEMA = "cad_sections.v3"
_DIRECTION_EPS = 0.1
_MINUS_SIGNS = ("-", "−")
_COORD_DIGITS = 6
# Раскладка по положению (доли, не масштаб и не pt): звеньев в интервале на перебор, допуск места
# опорного звена (доля интервала), предел и шаг сдвига текста отметки (доли шага отметок и высоты
# текста), число проверяемых сдвигов, запас длины размера над длиной его текста.
_MAX_INSIDE = 16
_ANCHOR_TOL = 0.08
_DELTA_MIN = 0.0  # текст отметки стоит на полке над линией уровня: сдвиг не отрицателен
_DELTA_MAX = 0.6
_DELTA_TEXT_H = 4.0  # линия уровня не дальше четырёх высот текста отметки от центра надписи
_DELTA_BIN = 0.02
_DELTA_CANDIDATES = 10
_TEXT_FIT = 1.2

# Прямоугольник текста: (x0, y0, x1, y1) в системе страницы до поворота, pt (как отдаёт get_text).
_Box = tuple[float, float, float, float]
# Нормализованный прямоугольник разметки: [x0, y0, x1, y1] в 0..1 от левого верхнего угла
# отображаемой страницы.
_NormRect = list[float]


@dataclass(frozen=True)
class _Line:
    text: str
    cx: float
    cy: float
    horizontal: bool
    vertical: bool
    box: _Box


@dataclass(frozen=True)
class _Item:
    """Отметка или размерное число: значение в мм, исходный текст, центр на листе."""

    mm: int
    text: str
    cx: float
    cy: float
    box: _Box


@dataclass(frozen=True)
class _Scale:
    """Столбец отметок как шкала листа: y центра текста отметки = a + b·мм (b < 0).

    Текст отметки стоит на полке над линией уровня, поэтому линия уровня ниже текста на постоянный
    сдвиг: он находится по размерным звеньям (`_Geo.delta`). Отметки, не легшие на шкалу
    (абсолютные, из соседнего вида), из столбца выпадают.
    """

    a: float
    b: float
    marks: tuple[_Item, ...]  # сверху вниз, отметки строго убывают
    cx: float
    y0: float
    y1: float
    text_h: float  # медианная высота текста отметки, pt

    def y(self, mm: float) -> float:
        return self.a + self.b * mm

    def mm(self, y: float) -> float:
        return (y - self.a) / self.b


# Интервал листа: (разрез, нижняя отметка, верхняя отметка).
_Interval = tuple[str | None, int, int]


@dataclass(frozen=True)
class _Geo:
    """Раскладка цепочки по шкале: звено — в интервал, где лежит центр его текста."""

    delta: float  # мм: истинная отметка центра звена = отметка по шкале текста + delta
    tilings: dict[int, list[tuple[_Item, ...]]]  # интервал → наборы звеньев (сверху вниз)
    loose: tuple[int, ...]  # интервалы со звеньями цепочки, но без набора с точной суммой
    score: int


@dataclass(frozen=True)
class _WindowSplit:
    """Раскладка 4 звеньев интервала: плита, подоконник, окно, остаток."""

    structure: int
    clear: int
    sill: int
    window: int
    above: int
    roles: tuple[str, ...]  # по звеньям сверху вниз


@dataclass(frozen=True)
class _Issue:
    code: str
    message: str
    page_index: int
    bbox: _NormRect | None = None  # место на листе (нормализованный прямоугольник); None — нет
    interval: tuple[str | None, int, int] | None = None  # интервал листа; в JSON не выдаётся

    def out(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "page_index": self.page_index,
            "bbox": self.bbox,
        }


@dataclass(frozen=True)
class _Markup:
    """Разметка интервала на листе: страница, подсветка, номер разреза, отметки U и L."""

    page: pymupdf.Page
    band: _NormRect
    cut: str | None
    upper: _NormRect
    lower: _NormRect


@dataclass(frozen=True)
class _Rules:
    title: re.Pattern[str]
    cut: re.Pattern[str]
    corps: re.Pattern[str]
    section: re.Pattern[str]
    mark: re.Pattern[str]
    dim: re.Pattern[str]
    dim_min: int
    dim_max: int
    chain_x_tol: float
    chain_min_links: int
    marks_x_tol: float
    marks_max_dx: float
    max_links: int
    clear_min: int
    clear_max: int
    structure_max: int

    @staticmethod
    def of(params: Params) -> _Rules:
        flags = re.IGNORECASE
        return _Rules(
            title=re.compile(params.text("section_title_regex"), flags),
            cut=re.compile(params.text("section_cut_regex"), flags),
            corps=re.compile(params.text("title_corps_regex"), flags),
            section=re.compile(params.text("title_section_regex"), flags),
            mark=re.compile(params.text("section_mark_regex")),
            dim=re.compile(params.text("section_dim_regex")),
            dim_min=params.count("section_dim_min_mm"),
            dim_max=params.count("section_dim_max_mm"),
            chain_x_tol=params.num("section_chain_x_tol_pt"),
            chain_min_links=params.count("section_chain_min_links"),
            marks_x_tol=params.num("section_marks_x_tol_pt"),
            marks_max_dx=params.num("section_marks_max_dx_pt"),
            max_links=params.count("section_interval_max_links"),
            clear_min=params.count("section_clear_min_mm"),
            clear_max=params.count("section_clear_max_mm"),
            structure_max=params.count("section_structure_max_mm"),
        )


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _page_lines(page: pymupdf.Page) -> list[_Line]:
    """Строки текста страницы с направлением; картинки и векторы не читаются."""
    out: list[_Line] = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            text = _clean("".join(str(span["text"]) for span in line["spans"]))
            if not text:
                continue
            dx, dy = line["dir"]
            x0, y0, x1, y1 = line["bbox"]
            out.append(
                _Line(
                    text,
                    (x0 + x1) / 2,
                    (y0 + y1) / 2,
                    abs(dy) < _DIRECTION_EPS and dx > 0,
                    abs(dx) < _DIRECTION_EPS,
                    (x0, y0, x1, y1),
                )
            )
    return out


def _norm_rect(page: pymupdf.Page, box: _Box) -> _NormRect:
    """Текст страницы → [x0, y0, x1, y1] в 0..1 от левого верхнего угла отображаемой страницы.

    get_text отдаёт координаты до поворота страницы: к отображаемому виду (с учётом /Rotate)
    их приводит `page.rotation_matrix`, размер отображаемой страницы — `page.rect`.
    """
    shown = pymupdf.Rect(*box) * page.rotation_matrix
    shown.normalize()
    w, h = float(page.rect.width), float(page.rect.height)

    def unit(value: float, size: float) -> float:
        return round(min(max(value / size, 0.0), 1.0), _COORD_DIGITS)

    return [unit(shown.x0, w), unit(shown.y0, h), unit(shown.x1, w), unit(shown.y1, h)]


def _union(rects: Sequence[_NormRect]) -> _NormRect:
    return [
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    ]


def _cut_name(raw: str) -> str:
    return re.sub(r"\s*[–-]\s*", "-", raw).upper()


def _cut_headings(page: pymupdf.Page, lines: list[_Line], rules: _Rules) -> list[tuple[str, float]]:
    """Заголовки разрезов страницы: (номер, x центра на отображаемой странице, 0..1).

    Строка штампа с несколькими номерами («Разрез 5-5. Разрез 6-6») положения не даёт; если есть
    строки, начинающиеся с «Разрез», берутся только они.
    """
    found: list[tuple[str, float, bool]] = []
    for ln in lines:
        matches = list(rules.cut.finditer(ln.text))
        if len(matches) != 1:
            continue
        rect = _norm_rect(page, ln.box)
        found.append(
            (_cut_name(matches[0].group(1)), (rect[0] + rect[2]) / 2, matches[0].start() == 0)
        )
    pure = [(name, x) for name, x, starts in found if starts]
    return pure or [(name, x) for name, x, _ in found]


def _marks_of(lines: list[_Line], rules: _Rules) -> list[_Item]:
    out: list[_Item] = []
    for ln in lines:
        m = rules.mark.match(ln.text) if ln.horizontal else None
        if m is None:
            continue
        sign, whole, frac = m.groups()
        mm = int(whole) * 1000 + int(frac)
        out.append(_Item(-mm if sign in _MINUS_SIGNS else mm, ln.text, ln.cx, ln.cy, ln.box))
    return out


def _dims_of(lines: list[_Line], rules: _Rules) -> list[_Item]:
    out: list[_Item] = []
    for ln in lines:
        if not ln.vertical or rules.dim.match(ln.text) is None:
            continue
        mm = int(re.sub(r"\s+", "", ln.text))
        if rules.dim_min <= mm <= rules.dim_max:
            out.append(_Item(mm, ln.text, ln.cx, ln.cy, ln.box))
    return out


def _cluster_x(items: list[_Item], tol: float) -> list[list[_Item]]:
    """Слияние по x: соседние (по возрастанию x) ближе допуска — один столбец."""
    groups: list[list[_Item]] = []
    for item in sorted(items, key=lambda i: i.cx):
        if groups and item.cx - groups[-1][-1].cx <= tol:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _mean_x(items: Sequence[_Item]) -> float:
    return sum(i.cx for i in items) / len(items)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _height(item: _Item) -> float:
    return item.box[3] - item.box[1]


def _line_fit(items: Sequence[_Item]) -> tuple[float, float] | None:
    """МНК y = a + b·мм; меньше двух разных отметок или b ≥ 0 — None."""
    n = len(items)
    mean_x = sum(i.mm for i in items) / n
    mean_y = sum(i.cy for i in items) / n
    sxx = sum((i.mm - mean_x) ** 2 for i in items)
    if sxx == 0:
        return None
    b = sum((i.mm - mean_x) * (i.cy - mean_y) for i in items) / sxx
    return (mean_y - b * mean_x, b) if b < 0 else None


def _scale_of(group: list[_Item]) -> tuple[_Scale | None, list[_Item]]:
    """Шкала столбца отметок и выпавшие отметки.

    Прямая подбирается по парам отметок (наибольшее число отметок в пределах половины высоты
    текста), затем уточняется МНК. Отметка остаётся, если отстоит от прямой не больше чем на
    половину шага отметок столбца: текст, сдвинутый проектировщиком, остаётся, абсолютная отметка
    или отметка другого вида — выпадает. Одинаковые отметки — одна, ближайшая к прямой.
    """
    tol = 0.5 * _median([_height(i) for i in group])
    best: tuple[int, float, float, float] | None = None  # (число, -невязка, a, b)
    for i, p in enumerate(group):
        for q in group[i + 1 :]:
            if p.mm == q.mm:
                continue
            b = (q.cy - p.cy) / (q.mm - p.mm)
            if b >= 0:
                continue
            a = p.cy - b * p.mm
            inl = [r for r in (abs(m.cy - a - b * m.mm) for m in group) if r <= tol]
            key = (len(inl), -sum(inl), a, b)
            if best is None or key[:2] > best[:2]:
                best = key
    if best is None:
        return None, group
    _, _, a, b = best
    fitted = _line_fit([m for m in group if abs(m.cy - a - b * m.mm) <= tol])
    if fitted is not None:
        a, b = fitted
    by_mm: dict[int, _Item] = {}
    for m in group:
        cur = by_mm.get(m.mm)
        if cur is None or abs(m.cy - a - b * m.mm) < abs(cur.cy - a - b * cur.mm):
            by_mm[m.mm] = m
    ordered = sorted(by_mm.values(), key=lambda m: -m.mm)
    steps = [ordered[k].mm - ordered[k + 1].mm for k in range(len(ordered) - 1)]
    pitch = abs(b) * _median(steps) if steps else 0.0
    kept = [m for m in ordered if abs(m.cy - a - b * m.mm) <= max(tol, 0.5 * pitch)]
    dropped = [m for m in group if m not in kept]
    if len(kept) < 2:
        return None, group
    scale = _Scale(
        a,
        b,
        tuple(kept),
        _mean_x(kept),
        min(m.box[1] for m in kept),
        max(m.box[3] for m in kept),
        _median([_height(m) for m in kept]),
    )
    return scale, dropped


def _anchor(combo: Sequence[_Item], low: int, scale: _Scale, delta: float) -> tuple[_Item, float]:
    """Опорное звено набора и отметка его центра, если набор лежит от нижней отметки вверх.

    Опорное — наибольшее звено (из равных — нижнее на листе): его текст стоит посередине размера.
    Место — по порядку звеньев на листе снизу вверх; у двух звеньев ещё и «чистая высота снизу,
    плита сверху» (текст мелкого размера часто вынесен в сторону) — берётся ближайшее к тексту.
    """
    anchor = max(combo, key=lambda ln: (ln.mm, ln.cy))
    below = 0
    for ln in sorted(combo, key=lambda ln: -ln.cy):  # снизу вверх
        if ln is anchor:
            break
        below += ln.mm
    options = [low + below + anchor.mm / 2]
    if len(combo) == 2:
        options.append(low + anchor.mm / 2)
    at = scale.mm(anchor.cy) + delta
    return anchor, min(options, key=lambda e: abs(e - at))


def _one_line(combo: Sequence[_Item], rules: _Rules) -> bool:
    """Звенья на одной размерной линии: центры текста по x в пределах четверти допуска цепочки
    у всех, кроме, может быть, одного (текст мелкого размера вынесен в сторону)."""
    xs = sorted(ln.cx for ln in combo)
    need = len(xs) - 1
    return any(xs[i + need - 1] - xs[i] <= rules.chain_x_tol / 4 for i in range(len(xs) - need + 1))


def _geo_at(links: Sequence[_Item], scale: _Scale, delta: float, rules: _Rules) -> _Geo:
    """Звенья по интервалам при сдвиге delta и наборы с точной суммой в каждом интервале.

    Набор годится, если его опорное звено стоит там, где ему положено (в пределах пятой части
    интервала); четыре звена — только с одной размерной линии (окно).
    """
    marks = scale.marks
    tilings: dict[int, list[tuple[_Item, ...]]] = {}
    loose: list[int] = []
    for i in range(len(marks) - 1):
        up, low = marks[i].mm, marks[i + 1].mm
        target = up - low
        inside = [ln for ln in links if low < scale.mm(ln.cy) + delta < up and ln.mm <= target]
        if not inside:
            continue
        mid = (up + low) / 2
        inside = sorted(inside, key=lambda ln: abs(scale.mm(ln.cy) + delta - mid))[:_MAX_INSIDE]
        found: dict[tuple[int, ...], tuple[float, tuple[_Item, ...]]] = {}
        for k in range(1, rules.max_links + 1):
            for combo in combinations(inside, k):
                if sum(ln.mm for ln in combo) != target or (k == 4 and not _one_line(combo, rules)):
                    continue
                anchor, expected = _anchor(combo, low, scale, delta)
                if abs(scale.mm(anchor.cy) + delta - expected) > _ANCHOR_TOL * target:
                    continue
                spread = max(ln.cx for ln in combo) - min(ln.cx for ln in combo)
                key = tuple(sorted(ln.mm for ln in combo))
                if key not in found or spread < found[key][0]:
                    found[key] = (spread, tuple(sorted(combo, key=lambda ln: ln.cy)))
        if found:
            tilings[i] = [combo for _, combo in found.values()]
        else:
            loose.append(i)
    return _Geo(delta, tilings, tuple(loose), len(tilings))


def _geo_fit(links: Sequence[_Item], scale: _Scale, rules: _Rules) -> _Geo:
    """Сдвиг текста отметки над линией уровня и раскладка цепочки при нём.

    Кандидаты сдвига — положения, при которых звено начинается или кончается на отметке; из них
    берётся дающий больше интервалов с точной суммой (при равенстве — меньший по модулю). Затем
    сдвиг уточняется медианой по опорным звеньям, текст которых умещается в размер.
    """
    marks = scale.marks
    pitch = _median([marks[i].mm - marks[i + 1].mm for i in range(len(marks) - 1)])
    low_d = _DELTA_MIN * pitch
    high_d = min(_DELTA_MAX * pitch, _DELTA_TEXT_H * scale.text_h / abs(scale.b))
    step = max(_DELTA_BIN * pitch, 1.0)
    bins: dict[int, list[float]] = {}
    for ln in links:
        at = scale.mm(ln.cy)
        for m in marks:
            for d in (m.mm + ln.mm / 2 - at, m.mm - ln.mm / 2 - at):
                if low_d <= d <= high_d:
                    bins.setdefault(round(d / step), []).append(d)
    ranked = sorted(bins.values(), key=len, reverse=True)[:_DELTA_CANDIDATES]
    best = _geo_at(links, scale, 0.0, rules)
    for group in ranked:
        geo = _geo_at(links, scale, sum(group) / len(group), rules)
        if (geo.score, -abs(geo.delta)) > (best.score, -abs(best.delta)):
            best = geo
    shifts: list[float] = []
    for i, found in best.tilings.items():
        anchor, expected = _anchor(found[0], marks[i + 1].mm, scale, best.delta)
        if anchor.mm * abs(scale.b) >= _TEXT_FIT * _height(anchor):
            shifts.append(expected - scale.mm(anchor.cy))
    refined = _median(shifts) if shifts else best.delta
    if not shifts or not low_d <= refined <= high_d:
        return best
    geo = _geo_at(links, scale, refined, rules)
    return geo if geo.score >= best.score else best


def _section_numbers(raw: str) -> set[int]:
    nums = [int(n) for n in re.findall(r"\d+", raw)]
    if len(nums) == 2 and nums[0] <= nums[1]:
        return set(range(nums[0], nums[1] + 1))
    return set(nums)


def _same_building(corps: str | None, section: str | None, t: elevations.Title) -> bool:
    """Корпус и секция плана не противоречат разрезу, и хотя бы одно из них известно и совпало."""
    known = False
    if corps is not None and t.corps is not None:
        if corps != t.corps:
            return False
        known = True
    if section is not None and t.section is not None:
        if not (_section_numbers(section) & _section_numbers(t.section)):
            return False
        known = True
    return known


def _floor_by_mark(
    titles: list[elevations.Title], corps: str | None, section: str | None
) -> dict[int, int]:
    """Отметка → этаж по заголовкам планов того же корпуса/секции; неоднозначные выпадают."""
    found: dict[int, set[int]] = {}
    for t in titles:
        if t.pairs and _same_building(corps, section, t):
            for floor, mark in t.pairs:
                found.setdefault(mark, set()).add(floor)
    return {mark: next(iter(fl)) for mark, fl in found.items() if len(fl) == 1}


def _evidence(page: int, links: Sequence[_Item], low: _Item, up: _Item) -> str:
    texts = " + ".join(f'"{ln.text}"' for ln in links)
    return f'стр. {page + 1}: звенья {texts} мм между отметками "{low.text}" и "{up.text}"'


def _role(mm: int, clear: int | None, structure: int | None) -> str:
    """Роль звена в интервале: чистая высота, плита с полом, прочее (одно звено на этаж)."""
    if clear is None or structure is None:
        return "other"
    return "structure" if mm == structure else "clear"


def _window_split(links: Sequence[_Item], rules: _Rules) -> _WindowSplit | None:
    """Четыре звена сверху вниз → плита/подоконник/окно/остаток; неоднозначно — None.

    Плита — единственное наименьшее звено (не больше section_structure_max_mm); три остальных по
    положению на листе снизу вверх — подоконник, окно, остаток.
    """
    low = min(ln.mm for ln in links)
    found = [i for i, ln in enumerate(links) if ln.mm == low]
    if len(links) != 4 or len(found) != 1 or low > rules.structure_max:
        return None
    plate = found[0]
    rest = [i for i in range(len(links)) if i != plate]
    above, window, sill = rest  # сверху вниз: остаток, окно, подоконник
    roles = ["other"] * len(links)
    roles[above], roles[window], roles[sill] = "above_window", "window", "sill"
    roles[plate] = "structure"
    return _WindowSplit(
        links[plate].mm,
        sum(links[i].mm for i in rest),
        links[sill].mm,
        links[window].mm,
        links[above].mm,
        tuple(roles),
    )


def _slab_ok(
    page: int,
    where: str,
    structure: int,
    clear: int,
    rules: _Rules,
    issues: list[_Issue],
    mark: _Markup,
) -> bool:
    """Плита и чистая высота допустимы; иначе замечание и False (уровень не выдаётся)."""
    if structure >= clear or structure > rules.structure_max:
        issues.append(
            _Issue(
                "section_structure_suspicious",
                f"стр. {page + 1}, {where}: пол с плитой {structure} мм при чистой высоте "
                f"{clear} мм (допустимо до {rules.structure_max} мм), уровень не выдан",
                page,
                mark.band,
            )
        )
        return False
    if not (rules.clear_min <= clear <= rules.clear_max):
        issues.append(
            _Issue(
                "section_clear_out_of_range",
                f"стр. {page + 1}, {where}: чистая высота {clear} мм вне "
                f"{rules.clear_min}…{rules.clear_max} мм, уровень не выдан",
                page,
                mark.band,
            )
        )
        return False
    return True


def _interval_level(
    page: int,
    links: Sequence[_Item],
    low: _Item,
    up: _Item,
    floors: dict[int, int],
    rules: _Rules,
    issues: list[_Issue],
    mark: _Markup,
) -> dict[str, object] | None:
    where = f"{fmt_mark(low.mm)} … {fmt_mark(up.mm)}"
    clear: int | None = None
    structure: int | None = None
    split: _WindowSplit | None = None
    roles: tuple[str, ...] | None = None
    if len(links) == 1:
        issues.append(
            _Issue(
                "section_no_slab_split",
                f"стр. {page + 1}, {where}: один размер {links[0].mm} мм на этаж, плита от чистой "
                "высоты не отделена",
                page,
                mark.band,
                (mark.cut, low.mm, up.mm),
            )
        )
    elif len(links) == 2:
        # порядок «верх/низ» по тексту ненадёжен (мелкий размер вынесен вбок): плита — меньшее звено
        structure, clear = sorted(ln.mm for ln in links)
        if not _slab_ok(page, where, structure, clear, rules, issues, mark):
            return None
    elif len(links) == 4 and up.mm - low.mm <= rules.clear_max + rules.structure_max:
        # интервал выше этажа (подземная часть, шахта, пакет этажей) окном не раскладывается
        split = _window_split(links, rules)
        if split is None:
            sizes = " + ".join(str(ln.mm) for ln in links)
            issues.append(
                _Issue(
                    "section_window_chain_unclear",
                    f"стр. {page + 1}, {where}: цепочка из {len(links)} звеньев ({sizes} мм) не "
                    "раскладывается на плиту, подоконник, окно и остаток однозначно",
                    page,
                    _union([_norm_rect(mark.page, ln.box) for ln in links]),
                )
            )
            roles = ("other",) * len(links)
        else:
            structure, clear = split.structure, split.clear
            if not _slab_ok(page, where, structure, clear, rules, issues, mark):
                return None
            roles = split.roles
    else:
        sizes = " + ".join(str(ln.mm) for ln in links)
        issues.append(
            _Issue(
                "section_chain_complex",
                f"стр. {page + 1}, {where}: интервал из {len(links)} звеньев ({sizes} мм), "
                "уровень не выдан",
                page,
                mark.band,
            )
        )
        return None
    dims = [
        {
            "value_mm": ln.mm,
            "role": roles[i] if roles is not None else _role(ln.mm, clear, structure),
            "bbox": _norm_rect(mark.page, ln.box),
        }
        for i, ln in enumerate(links)
    ]
    windows: list[dict[str, object]] = []
    if split is not None:
        idx = [i for i, r in enumerate(split.roles) if r in ("sill", "window", "above_window")]
        order = {"sill": 0, "window": 1, "above_window": 2}
        idx.sort(key=lambda i: order[split.roles[i]])
        windows.append(
            {
                "sill_mm": split.sill,
                "height_mm": split.window,
                "head_mm": split.sill + split.window,
                "source": "observed",
                "dims": idx,
                "bbox": _union([_norm_rect(mark.page, links[i].box) for i in idx]),
                "cut": mark.cut,
            }
        )
    return {
        "elevation_mm": low.mm,
        "upper_elevation_mm": up.mm,
        "floor": floors.get(low.mm),
        "clear_height_mm": clear,
        "structure_mm": structure,
        "source": "observed",
        "evidence": _evidence(page, links, low, up),
        "cut": mark.cut,
        "windows": windows,
        "markup": {
            "upper_mark": mark.upper,
            "lower_mark": mark.lower,
            "dims": dims,
            "band": mark.band,
        },
    }


def _geo_levels(
    pg: pymupdf.Page,
    headings: list[tuple[str, float]],
    chain: list[_Item],
    scale: _Scale,
    geo: _Geo,
    floors: dict[int, int],
    rules: _Rules,
    issues: list[_Issue],
    pending: list[tuple[_Interval, _Issue]],
) -> list[dict[str, object]]:
    """Уровни по раскладке цепочки по положению.

    Интервал: наборы из двух звеньев (плита + чистая) — уровни (разные значения — разные уровни,
    разногласие решает человек); набор из четырёх звеньев одной линии — оконная цепочка; иначе одно
    звено — уровень без разделения; три звена — замечание. Полоса — между линиями уровня (текст
    отметки сдвинут на `geo.delta`), не между центрами надписей. Несхождение интервала откладывается
    в `pending`: оно выдаётся, только если интервал не закрыла другая цепочка листа.
    """
    page = pg.number
    marks = scale.marks
    raw_x = [*(ln.box[0] for ln in chain), *(m.box[0] for m in marks)]
    raw_x1 = [*(ln.box[2] for ln in chain), *(m.box[2] for m in marks)]
    x0, x1 = min(raw_x), max(raw_x1)
    chain_x = _union([_norm_rect(pg, ln.box) for ln in chain])
    cut = _nearest_cut(headings, (chain_x[0] + chain_x[2]) / 2)
    out: list[dict[str, object]] = []
    for i in sorted({*geo.tilings, *geo.loose}):
        up, low = marks[i], marks[i + 1]
        y_up, y_low = scale.y(up.mm - geo.delta), scale.y(low.mm - geo.delta)
        band = _norm_rect(pg, (x0, min(y_up, y_low), x1, max(y_up, y_low)))
        mark = _Markup(pg, band, cut, _norm_rect(pg, up.box), _norm_rect(pg, low.box))
        found = geo.tilings.get(i, [])
        if not found:
            seen = sorted(
                (ln for ln in chain if low.mm < scale.mm(ln.cy) + geo.delta < up.mm),
                key=lambda ln: ln.cy,
            )
            issue = _Issue(
                "section_chain_mismatch",
                f"стр. {page + 1}: интервал {fmt_mark(low.mm)} … {fmt_mark(up.mm)} = "
                f"{up.mm - low.mm} мм не сходится со звеньями цепочки "
                f"({', '.join(str(ln.mm) for ln in seen[: rules.max_links * 2])})",
                page,
                mark.band,
            )
            pending.append(((cut, low.mm, up.mm), issue))
            continue
        sized = {k: [t for t in found if len(t) == k] for k in range(1, rules.max_links + 1)}
        chosen = [*sized.get(2, []), *sized.get(4, [])] or sized[1][:1] or sized.get(3, [])[:1]
        for links in chosen:
            level = _interval_level(page, links, low, up, floors, rules, issues, mark)
            if level is not None:
                out.append(level)
    return out


def _pick_scales(
    chain: list[_Item], scales: list[_Scale], rules: _Rules
) -> tuple[list[tuple[_Scale, _Geo]], bool]:
    """Шкалы для цепочки и есть ли шкалы рядом вообще.

    Кандидаты — рядом по x и перекрываются по y; выбираются по числу сошедшихся интервалов (при
    равенстве — ближайшая), несколько — если не перекрываются по y (виды друг под другом).
    """
    cx = _mean_x(chain)
    y0, y1 = min(ln.box[1] for ln in chain), max(ln.box[3] for ln in chain)
    near = [s for s in scales if abs(s.cx - cx) <= rules.marks_max_dx and s.y0 <= y1 and y0 <= s.y1]
    if not near:
        return [], False
    ranked = sorted(
        ((s, _geo_fit(chain, s, rules)) for s in near),
        key=lambda sg: (-sg[1].score, abs(sg[0].cx - cx)),
    )
    picked: list[tuple[_Scale, _Geo]] = []
    for s, geo in ranked:
        if geo.score and all(s.y1 < p.y0 or p.y1 < s.y0 for p, _ in picked):
            picked.append((s, geo))
    return picked, True


def _nearest_cut(headings: list[tuple[str, float]], x: float) -> str | None:
    """Номер разреза по ближайшему по x заголовку разреза страницы; заголовков нет — None."""
    return min(headings, key=lambda h: abs(h[1] - x))[0] if headings else None


def _unmatched(pg: pymupdf.Page, chain: list[_Item], issues: list[_Issue]) -> None:
    """Цепочка не легла по положению ни на одну шкалу рядом: одно замечание на цепочку, уровней нет.

    Раскладки по порядку звеньев нет: на чужом столбце (отметки площадок, соседний вид) сумма
    звеньев сходится случайно и дала бы правдоподобный, но неверный уровень.
    """
    ordered = sorted(chain, key=lambda ln: ln.cy)
    sizes = [ln.mm for ln in ordered]
    box = _union([_norm_rect(pg, ln.box) for ln in chain])
    if len(sizes) == 4:  # цепочка одного этажа с окном
        issues.append(
            _Issue(
                "section_window_chain_unclear",
                f"стр. {pg.number + 1}: цепочка из 4 звеньев ({' + '.join(map(str, sizes))} мм) "
                "не сходится ни с одним интервалом отметок, окно не выдано",
                pg.number,
                box,
            )
        )
    shown = ", ".join(str(mm) for mm in sizes[:8]) + (", …" if len(sizes) > 8 else "")
    issues.append(
        _Issue(
            "section_chain_mismatch",
            f"стр. {pg.number + 1}: размерная цепочка из {len(sizes)} звеньев ({shown}) не "
            "сходится ни с одним интервалом отметок рядом, уровни не выданы",
            pg.number,
            box,
        )
    )


def _section_page(
    page: pymupdf.Page,
    lines: list[_Line],
    titles: list[elevations.Title],
    rules: _Rules,
    issues: list[_Issue],
    explicit: bool,
) -> dict[str, object] | None:
    """Разрез страницы; None — в автопоиске страница без размерных цепочек (ведомость и т.п.)."""
    index = page.number
    start = len(issues)
    head = next(ln.text for ln in lines if rules.title.search(ln.text))
    cuts = list(
        dict.fromkeys(_cut_name(m.group(1)) for ln in lines for m in rules.cut.finditer(ln.text))
    )
    corps = _only(rules.corps, head, lines, 1)
    section = _only(rules.section, head, lines, 1)
    section = re.sub(r"\s+", "", section) if section else None
    floors = _floor_by_mark(titles, corps, section)
    headings = _cut_headings(page, lines, rules)

    scales: list[_Scale] = []
    for grp in _cluster_x(_marks_of(lines, rules), rules.marks_x_tol):
        if len(grp) < 2:
            continue
        scale, dropped = _scale_of(grp)
        if scale is not None:
            scales.append(scale)
        for item in dropped:
            issues.append(
                _Issue(
                    "section_mark_ignored",
                    f'стр. {index + 1}: отметка "{item.text}" не ложится на шкалу столбца '
                    "отметок (абсолютная, из другого вида или повтор), не использована",
                    index,
                )
            )
    chains = [
        grp
        for grp in _cluster_x(_dims_of(lines, rules), rules.chain_x_tol)
        if len(grp) >= rules.chain_min_links
    ]
    if not explicit and not chains:
        return None
    levels: dict[tuple[str | None, int, int, int | None, int | None], dict[str, object]] = {}
    window_levels: list[dict[str, object]] = []
    pending: list[tuple[_Interval, _Issue]] = []
    for chain in chains:
        picked, has_near = _pick_scales(chain, scales, rules)
        if not has_near:
            issues.append(
                _Issue(
                    "section_chain_without_marks",
                    f"стр. {index + 1}: размерная цепочка из {len(chain)} звеньев "
                    f"({chain[0].text} … {chain[-1].text}) без столбца отметок рядом, "
                    "уровни не выданы",
                    index,
                    _union([_norm_rect(page, ln.box) for ln in chain]),
                )
            )
            continue
        found = [
            level
            for scale, geo in picked
            for level in _geo_levels(
                page, headings, chain, scale, geo, floors, rules, issues, pending
            )
        ]
        if not picked:
            _unmatched(page, chain, issues)
        for level in found:
            if _dim_count(level) == 4:
                window_levels.append(level)  # оконная цепочка: сводится с уровнями основной после
            else:
                # дубль — та же отметка того же разреза; соседний разрез размечается отдельно
                levels.setdefault(_level_key(level), level)
    for level in window_levels:
        _add_window_level(levels, level)
    split = {key[:3] for key in levels if key[3] is not None}
    for key in [k for k in levels if k[3] is None and k[:3] in split]:
        del levels[key]  # высота этажа одним размером при разложенном другой цепочкой интервале
    issues[start:] = [
        i for i in issues[start:] if i.code != "section_no_slab_split" or i.interval not in split
    ]
    closed = {key[:3] for key in levels}
    reported: set[_Interval] = set()
    for interval, issue in pending:
        if interval not in closed and interval not in reported:
            reported.add(interval)
            issues.append(issue)
    if not levels:
        issues.append(
            _Issue(
                "section_levels_not_found",
                f"стр. {index + 1}: на листе разреза не выдано ни одного уровня",
                index,
            )
        )
    return {
        "page_index": index,
        "title": head,
        "corps": corps,
        "section": section,
        "cuts": cuts,
        "page_size_pt": [round(float(page.rect.width), 2), round(float(page.rect.height), 2)],
        "rotation": int(page.rotation),
        "levels": sorted(levels.values(), key=lambda lv: int(str(lv["elevation_mm"]))),
    }


def _level_key(level: dict[str, object]) -> tuple[str | None, int, int, int | None, int | None]:
    cut = level["cut"]
    return (
        cut if isinstance(cut, str) else None,
        int(str(level["elevation_mm"])),
        int(str(level["upper_elevation_mm"])),
        _opt_int(level["clear_height_mm"]),
        _opt_int(level["structure_mm"]),
    )


def _list_of(level: dict[str, object], key: str) -> list[object]:
    """Список из поля уровня (windows) или из markup (dims); иначе пустой."""
    holder: object = level.get("markup") if key == "dims" else level
    value = holder.get(key) if isinstance(holder, dict) else None
    return value if isinstance(value, list) else []


def _dim_count(level: dict[str, object]) -> int:
    return len(_list_of(level, "dims"))


def _add_window_level(
    levels: dict[tuple[str | None, int, int, int | None, int | None], dict[str, object]],
    level: dict[str, object],
) -> None:
    """Уровень оконной цепочки: тот же интервал того же разреза уже есть — звенья и окна
    дописываются в него (индексы dims сдвигаются), иначе уровень добавляется как есть."""
    key = _level_key(level)
    same = next((lv for k, lv in levels.items() if k[:3] == key[:3]), None)
    if same is None:
        levels[key] = level
        return
    windows, mine = _list_of(same, "windows"), _list_of(level, "windows")
    if windows or not mine:
        return  # окна интервала уже выданы другой цепочкой или в этой их нет (звенья — other)
    dims = _list_of(same, "dims")
    shift = len(dims)
    dims.extend(_list_of(level, "dims"))
    for window in mine:
        if isinstance(window, dict):
            window["dims"] = [int(str(i)) + shift for i in window["dims"]]
            windows.append(window)


def _opt_int(value: object) -> int | None:
    return None if value is None else int(str(value))


def _only(rx: re.Pattern[str], head: str, lines: list[_Line], group: int) -> str | None:
    """Значение из строки заголовка, иначе из страницы, если оно там однозначно."""
    m = rx.search(head)
    if m:
        return m.group(group)
    found = {mm.group(group) for ln in lines for mm in rx.finditer(ln.text)}
    return next(iter(found)) if len(found) == 1 else None


def extract_sections(
    pdf: Path, pages: Sequence[int] | None, params_path: Path | None
) -> dict[str, object]:
    """Кандидаты уровней по разрезам: JSON `cad_sections.v3`."""
    if not pdf.is_file():
        raise MepError("pdf_unreadable", f"нет файла {pdf.name}")
    params = load_params(params_path)
    rules = _Rules.of(params)
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MepError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    issues: list[_Issue] = []
    candidates: list[int] = []
    try:
        if pages is None:
            for index in range(doc.page_count):
                if rules.title.search(doc[index].get_text("text")):
                    candidates.append(index)
        else:
            for index in dict.fromkeys(pages):
                if not 0 <= index < doc.page_count:
                    raise MepError(
                        "page_invalid", f"страница {index}: в PDF {doc.page_count} страниц"
                    )
                if rules.title.search(doc[index].get_text("text")):
                    candidates.append(index)
                else:
                    issues.append(
                        _Issue(
                            "section_title_not_found",
                            f"стр. {index + 1}: заголовок разреза не найден, страница пропущена",
                            index,
                        )
                    )
        if not candidates:
            raise MepError("sections_not_found", "в PDF не найдено страниц с заголовком разреза")
        titles = elevations.parse_titles(elevations.read_lines(pdf, params), params)
        sections = [
            sec
            for index in candidates
            if (
                sec := _section_page(
                    doc[index], _page_lines(doc[index]), titles, rules, issues, pages is not None
                )
            )
            is not None
        ]
        if not sections:
            raise MepError("sections_not_found", "в PDF не найдено листов разрезов с отметками")
    finally:
        doc.close()
    return {
        "schema": SECTIONS_SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "source": {
            "pdf_sha256": _sha256(pdf),
            "pages": [int(str(s["page_index"])) for s in sections],
        },
        "sections": sections,
        "issues": [i.out() for i in issues],
    }


def write_sections(out: Path, data: dict[str, object]) -> None:
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
