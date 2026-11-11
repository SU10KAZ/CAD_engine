"""Разрезы АР по текстовому слою PDF: чистый пол → низ плиты по размерной цепочке этажей.

Кандидат, не факт: уровни `observed` из текста листа разреза (заголовок «Корпус 9. Секция 3.
Разрез 4-4», горизонтальные отметки «+87,200», повёрнутые размерные числа «3 000» / «300»).
В расчёт значение идёт только после принятия человеком на стороне потребителя
(`run_mep.py --clear-height-mm`).

Масштаб и перевод pt в мм не используются: длина звена — число с листа, положение текста по y —
только порядок и привязка к столбцу отметок, допуски компоновки (pt) лежат в params/v1.json.
Звенья цепочки раскладываются по интервалам между соседними отметками по сумме: интервал
сходится, когда сумма звеньев равна разности отметок точно. Векторная геометрия не читается.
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

SECTIONS_SCHEMA = "cad_sections.v1"
_DIRECTION_EPS = 0.1
_MINUS_SIGNS = ("-", "−")


@dataclass(frozen=True)
class _Line:
    text: str
    cx: float
    cy: float
    horizontal: bool
    vertical: bool


@dataclass(frozen=True)
class _Item:
    """Отметка или размерное число: значение в мм, исходный текст, центр на листе."""

    mm: int
    text: str
    cx: float
    cy: float


@dataclass(frozen=True)
class _Column:
    cx: float
    marks: tuple[_Item, ...]  # сверху вниз, отметки строго убывают


@dataclass(frozen=True)
class _Fit:
    start: int
    count: int  # 0 — интервал не сошёлся


@dataclass(frozen=True)
class _Issue:
    code: str
    message: str
    page_index: int

    def out(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message, "page_index": self.page_index}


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
                )
            )
    return out


def _marks_of(lines: list[_Line], rules: _Rules) -> list[_Item]:
    out: list[_Item] = []
    for ln in lines:
        m = rules.mark.match(ln.text) if ln.horizontal else None
        if m is None:
            continue
        sign, whole, frac = m.groups()
        mm = int(whole) * 1000 + int(frac)
        out.append(_Item(-mm if sign in _MINUS_SIGNS else mm, ln.text, ln.cx, ln.cy))
    return out


def _dims_of(lines: list[_Line], rules: _Rules) -> list[_Item]:
    out: list[_Item] = []
    for ln in lines:
        if not ln.vertical or rules.dim.match(ln.text) is None:
            continue
        mm = int(re.sub(r"\s+", "", ln.text))
        if rules.dim_min <= mm <= rules.dim_max:
            out.append(_Item(mm, ln.text, ln.cx, ln.cy))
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


def _interval_level(
    page: int,
    links: Sequence[_Item],
    low: _Item,
    up: _Item,
    floors: dict[int, int],
    rules: _Rules,
    issues: list[_Issue],
) -> dict[str, object] | None:
    where = f"{fmt_mark(low.mm)} … {fmt_mark(up.mm)}"
    clear: int | None = None
    structure: int | None = None
    if len(links) == 1:
        issues.append(
            _Issue(
                "section_no_slab_split",
                f"стр. {page + 1}, {where}: один размер {links[0].mm} мм на этаж, плита от чистой "
                "высоты не отделена",
                page,
            )
        )
    elif len(links) == 2:
        # порядок «верх/низ» по тексту ненадёжен (мелкий размер вынесен вбок): плита — меньшее звено
        structure, clear = sorted(ln.mm for ln in links)
        if structure >= clear or structure > rules.structure_max:
            issues.append(
                _Issue(
                    "section_structure_suspicious",
                    f"стр. {page + 1}, {where}: пол с плитой {structure} мм при чистой высоте "
                    f"{clear} мм (допустимо до {rules.structure_max} мм), уровень не выдан",
                    page,
                )
            )
            return None
        if not (rules.clear_min <= clear <= rules.clear_max):
            issues.append(
                _Issue(
                    "section_clear_out_of_range",
                    f"стр. {page + 1}, {where}: чистая высота {clear} мм вне "
                    f"{rules.clear_min}…{rules.clear_max} мм, уровень не выдан",
                    page,
                )
            )
            return None
    else:
        sizes = " + ".join(str(ln.mm) for ln in links)
        issues.append(
            _Issue(
                "section_chain_complex",
                f"стр. {page + 1}, {where}: интервал из {len(links)} звеньев ({sizes} мм), "
                "уровень не выдан",
                page,
            )
        )
        return None
    return {
        "elevation_mm": low.mm,
        "upper_elevation_mm": up.mm,
        "floor": floors.get(low.mm),
        "clear_height_mm": clear,
        "structure_mm": structure,
        "source": "observed",
        "evidence": _evidence(page, links, low, up),
    }


def _chain_levels(
    page: int,
    chain: list[_Item],
    column: _Column,
    floors: dict[int, int],
    rules: _Rules,
    issues: list[_Issue],
) -> list[dict[str, object]]:
    links = sorted(chain, key=lambda i: i.cy)  # сверху вниз
    marks = column.marks
    targets = [marks[i].mm - marks[i + 1].mm for i in range(len(marks) - 1)]
    sizes = [ln.mm for ln in links]
    out: list[dict[str, object]] = []
    for i, fit in enumerate(_best_fit(sizes, targets, rules)):
        up, low = marks[i], marks[i + 1]
        if fit.count == 0:
            seen = ", ".join(str(s) for s in sizes[fit.start : fit.start + rules.max_links])
            issues.append(
                _Issue(
                    "section_chain_mismatch",
                    f"стр. {page + 1}: интервал {fmt_mark(low.mm)} … {fmt_mark(up.mm)} = "
                    f"{targets[i]} мм не сходится со звеньями цепочки ({seen or 'звеньев нет'})",
                    page,
                )
            )
            continue
        level = _interval_level(
            page, links[fit.start : fit.start + fit.count], low, up, floors, rules, issues
        )
        if level is not None:
            out.append(level)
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
        dict.fromkeys(
            re.sub(r"\s*[–-]\s*", "-", m.group(1)).upper()
            for ln in lines
            for m in rules.cut.finditer(ln.text)
        )
    )
    corps = _only(rules.corps, head, lines, 1)
    section = _only(rules.section, head, lines, 1)
    section = re.sub(r"\s+", "", section) if section else None
    floors = _floor_by_mark(titles, corps, section)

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
    levels: dict[tuple[int, int, int | None, int | None], dict[str, object]] = {}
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
            index, chain, _Column(_mean_x(marks), tuple(marks)), floors, rules, issues
        ):
            key = (
                int(str(level["elevation_mm"])),
                int(str(level["upper_elevation_mm"])),
                _opt_int(level["clear_height_mm"]),
                _opt_int(level["structure_mm"]),
            )
            levels.setdefault(key, level)  # та же отметка на соседнем разрезе страницы — не дубль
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
        "levels": sorted(levels.values(), key=lambda lv: int(str(lv["elevation_mm"]))),
    }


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
    """Кандидаты уровней по разрезам: JSON `cad_sections.v1`."""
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
