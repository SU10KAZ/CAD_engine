"""Разрезы АР по текстовому слою PDF: чистый пол → низ плиты по размерной цепочке этажей.

Кандидат, не факт: уровни `observed` из текста листа разреза (заголовок «Корпус 9. Секция 3.
Разрез 4-4», горизонтальные отметки «+87,200», повёрнутые размерные числа «3 000» / «300»).
В расчёт значение идёт только после принятия человеком на стороне потребителя
(`run_mep.py --clear-height-mm`).

Масштаб и перевод pt в мм не используются: длина звена — число с листа, положение текста по y —
только порядок и привязка к столбцу отметок, допуски компоновки (pt) лежат в params/v1.json.
Звенья цепочки раскладываются по интервалам между соседними отметками по сумме: интервал
сходится, когда сумма звеньев равна разности отметок точно. Векторная геометрия не читается.

Высоты окон (v3): интервал из 3–4 звеньев — подоконник, окно, надоконная часть (и плита, если она
выделена). Раскладка только по тому, что видно на листе: плита — единственное наименьшее звено
(не больше section_structure_max_mm) из четырёх, остальные три снизу вверх — подоконник, окно,
остаток; три звена без плиты — те же роли. Иначе роли other и замечание
section_window_chain_unclear. Окно меряется от чистого пола (нижняя отметка интервала).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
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
class _Column:
    cx: float
    marks: tuple[_Item, ...]  # сверху вниз, отметки строго убывают


@dataclass(frozen=True)
class _Fit:
    start: int
    count: int  # 0 — интервал не сошёлся


@dataclass(frozen=True)
class _WindowSplit:
    """Раскладка 3–4 звеньев интервала: плита (если выделена), подоконник, окно, остаток."""

    structure: int | None
    clear: int | None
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
    max_shift: int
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
            max_shift=params.count("section_chain_max_shift"),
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


def _band(
    up: _NormRect, low: _NormRect, chain: Sequence[_NormRect], marks: Sequence[_NormRect]
) -> _NormRect:
    """Интервал для подсветки: по y — от центра верхней отметки до центра нижней, по x — звенья
    цепочки и отметки столбца (охватывает и то, и другое)."""
    ys = sorted([(up[1] + up[3]) / 2, (low[1] + low[3]) / 2])
    xs = _union([*chain, *marks])
    return [
        xs[0],
        round(ys[0], _COORD_DIGITS),
        xs[2],
        round(ys[1], _COORD_DIGITS),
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


def _decreasing(marks: list[_Item]) -> list[_Item]:
    """Наибольшая цепочка строго убывающих сверху вниз отметок; прочие (абсолютные) выпадают."""
    ordered = sorted(marks, key=lambda i: i.cy)
    best = [1] * len(ordered)
    prev = [-1] * len(ordered)
    for i, cur in enumerate(ordered):
        for j in range(i):
            if ordered[j].mm > cur.mm and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    if not ordered:
        return []
    end = max(range(len(ordered)), key=lambda i: (best[i], -i))
    chain: list[_Item] = []
    while end != -1:
        chain.append(ordered[end])
        end = prev[end]
    return chain[::-1]


def _try(links: Sequence[int], start: int, target: int, max_links: int) -> int | None:
    """Сколько звеньев с `start` дают сумму ровно `target` (не больше max_links), иначе None."""
    total = 0
    for k in range(1, max_links + 1):
        if start + k > len(links):
            return None
        total += links[start + k - 1]
        if total == target:
            return k
        if total > target:
            return None
    return None


def _fit(links: Sequence[int], targets: Sequence[int], shift: int, rules: _Rules) -> list[_Fit]:
    """Раскладка звеньев сверху вниз по интервалам; после несошедшегося — повторная привязка."""
    out: list[_Fit] = []
    pos = shift
    for i, target in enumerate(targets):
        k = _try(links, pos, target, rules.max_links)
        if k is not None:
            out.append(_Fit(pos, k))
            pos += k
            continue
        out.append(_Fit(pos, 0))
        step = 1
        if i + 1 < len(targets):
            for j in range(1, rules.max_shift + 1):
                if _try(links, pos + j, targets[i + 1], rules.max_links) is not None:
                    step = j
                    break
        pos += step
    return out


def _best_fit(links: Sequence[int], targets: Sequence[int], rules: _Rules) -> list[_Fit]:
    """Сдвиг начала (звенья выше верхней отметки пропускаются): сошлось больше интервалов."""
    best: list[_Fit] = []
    best_score = -1
    for shift in range(min(rules.max_shift, max(len(links) - 1, 0)) + 1):
        fit = _fit(links, targets, shift, rules)
        score = sum(1 for f in fit if f.count)
        if score > best_score:
            best, best_score = fit, score
    return best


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
    """Звенья сверху вниз (3 или 4) → плита/подоконник/окно/остаток; неоднозначно — None.

    Четыре звена: плита — единственное наименьшее (не больше section_structure_max_mm); три
    остальных по положению на листе снизу вверх — подоконник, окно, остаток. Три звена: плиты
    нет, снизу вверх — подоконник, окно, остаток.
    """
    plate: int | None = None
    if len(links) == 4:
        low = min(ln.mm for ln in links)
        found = [i for i, ln in enumerate(links) if ln.mm == low]
        if len(found) != 1 or low > rules.structure_max:
            return None
        plate = found[0]
    rest = [i for i in range(len(links)) if i != plate]
    above, window, sill = rest  # сверху вниз: остаток, окно, подоконник
    roles = ["other"] * len(links)
    roles[above], roles[window], roles[sill] = "above_window", "window", "sill"
    structure: int | None = None
    clear: int | None = None
    if plate is not None:
        roles[plate] = "structure"
        structure = links[plate].mm
        clear = sum(links[i].mm for i in rest)
    return _WindowSplit(
        structure,
        clear,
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
            )
        )
    elif len(links) == 2:
        # порядок «верх/низ» по тексту ненадёжен (мелкий размер вынесен вбок): плита — меньшее звено
        structure, clear = sorted(ln.mm for ln in links)
        if not _slab_ok(page, where, structure, clear, rules, issues, mark):
            return None
    elif len(links) in (3, 4) and up.mm - low.mm <= rules.clear_max + rules.structure_max:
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
            if clear is None or structure is None:
                issues.append(
                    _Issue(
                        "section_no_slab_split",
                        f"стр. {page + 1}, {where}: {len(links)} звена без плиты, плита от "
                        "чистой высоты не отделена",
                        page,
                        mark.band,
                    )
                )
            elif not _slab_ok(page, where, structure, clear, rules, issues, mark):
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


def _nearest_cut(headings: list[tuple[str, float]], x: float) -> str | None:
    """Номер разреза по ближайшему по x заголовку разреза страницы; заголовков нет — None."""
    return min(headings, key=lambda h: abs(h[1] - x))[0] if headings else None


def _chain_levels(
    pg: pymupdf.Page,
    headings: list[tuple[str, float]],
    chain: list[_Item],
    column: _Column,
    floors: dict[int, int],
    rules: _Rules,
    issues: list[_Issue],
) -> list[dict[str, object]]:
    page = pg.number
    links = sorted(chain, key=lambda i: i.cy)  # сверху вниз
    marks = column.marks
    link_rects = [_norm_rect(pg, ln.box) for ln in links]
    mark_rects = [_norm_rect(pg, m.box) for m in marks]
    chain_x = _union(link_rects)
    cut = _nearest_cut(headings, (chain_x[0] + chain_x[2]) / 2)
    targets = [marks[i].mm - marks[i + 1].mm for i in range(len(marks) - 1)]
    sizes = [ln.mm for ln in links]
    out: list[dict[str, object]] = []
    fits = _best_fit(sizes, targets, rules)
    for i, fit in enumerate(fits):
        up, low = marks[i], marks[i + 1]
        mark = _Markup(
            pg,
            _band(mark_rects[i], mark_rects[i + 1], link_rects, mark_rects),
            cut,
            mark_rects[i],
            mark_rects[i + 1],
        )
        if fit.count == 0:
            seen = ", ".join(str(s) for s in sizes[fit.start : fit.start + rules.max_links])
            issues.append(
                _Issue(
                    "section_chain_mismatch",
                    f"стр. {page + 1}: интервал {fmt_mark(low.mm)} … {fmt_mark(up.mm)} = "
                    f"{targets[i]} мм не сходится со звеньями цепочки ({seen or 'звеньев нет'})",
                    page,
                    mark.band,
                )
            )
            continue
        level = _interval_level(
            page, links[fit.start : fit.start + fit.count], low, up, floors, rules, issues, mark
        )
        if level is not None:
            out.append(level)
    if len(sizes) in (3, 4) and not any(f.count for f in fits):
        # короткая цепочка (одно окно на этаже) не даёт суммы ни одного интервала: порядок не ясен
        issues.append(
            _Issue(
                "section_window_chain_unclear",
                f"стр. {page + 1}: цепочка из {len(sizes)} звеньев ({' + '.join(map(str, sizes))} "
                "мм) не сходится ни с одним интервалом отметок, окно не выдано",
                page,
                chain_x,
            )
        )
    return out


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
    head = next(ln.text for ln in lines if rules.title.search(ln.text))
    cuts = list(
        dict.fromkeys(_cut_name(m.group(1)) for ln in lines for m in rules.cut.finditer(ln.text))
    )
    corps = _only(rules.corps, head, lines, 1)
    section = _only(rules.section, head, lines, 1)
    section = re.sub(r"\s+", "", section) if section else None
    floors = _floor_by_mark(titles, corps, section)
    headings = _cut_headings(page, lines, rules)

    columns = [
        grp for grp in _cluster_x(_marks_of(lines, rules), rules.marks_x_tol) if len(grp) >= 2
    ]
    chains = [
        grp
        for grp in _cluster_x(_dims_of(lines, rules), rules.chain_x_tol)
        if len(grp) >= rules.chain_min_links
    ]
    if not explicit and not chains:
        return None
    levels: dict[tuple[str | None, int, int, int | None, int | None], dict[str, object]] = {}
    window_levels: list[dict[str, object]] = []
    for chain in chains:
        cx = _mean_x(chain)
        near = min(columns, key=lambda g: abs(_mean_x(g) - cx), default=None)
        if near is None or abs(_mean_x(near) - cx) > rules.marks_max_dx:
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
        marks = _decreasing(near)
        for dropped in (m for m in near if m not in marks):
            issues.append(
                _Issue(
                    "section_mark_ignored",
                    f'стр. {index + 1}: отметка "{dropped.text}" нарушает порядок столбца '
                    "(не убывает сверху вниз), не использована",
                    index,
                )
            )
        if len(marks) < 2:
            continue
        for level in _chain_levels(
            page, headings, chain, _Column(_mean_x(marks), tuple(marks)), floors, rules, issues
        ):
            if _dim_count(level) >= 3:
                window_levels.append(level)  # оконная цепочка: сводится с уровнями основной после
            else:
                # дубль — та же отметка того же разреза; соседний разрез размечается отдельно
                levels.setdefault(_level_key(level), level)
    for level in window_levels:
        _add_window_level(levels, level)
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
