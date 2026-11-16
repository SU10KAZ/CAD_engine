"""Исходные величины для высоты стены: отметка пола и высота этажа из заголовков планов.

Отметка и высота разбираются теми же правилами, что у генератора трасс (cad_mep.elevations),
без значений человека. Объём считает API: скрипт отдаёт исходные величины, не итог.

Отметка листа АР — чистый пол, а не верх плиты: `floor_finish_mm` (допущение) — конструкция пола,
`slab_top_elevation_mm` = отметка − `floor_finish_mm`. У плана кровли отметка — верх кровли:
`floor_elevation_basis = roof_top`, вычитается кровельный пирог `roof_build_up_mm` (допущение).

Заголовок без однозначной пары «этаж — отметка» (v1.15): план кровли, выхода на кровлю, техуровня
(«План кровли на отм. +99,300») или этаж с несколькими отметками («План 1 этажа на отм. +1.250 -
+2,550») — отметка листа нижняя из отметок заголовка, высота этажа выводится от неё по заголовкам
соседних планов. Разные уровни внутри листа — блок `levels` (`levels.py`).

Z стен и плит считает потребитель: низ стен и верх плиты этажа — `slab_top_elevation_mm`, низ плиты
перекрытия над этажом — отметка + высота этажа − `floor_finish_mm` − толщина плиты (как
`slab_bottom_mm` генератора трасс).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pymupdf

from cad_walls.errors import WallsError
from cad_walls.params import Params

if TYPE_CHECKING:
    from cad_mep.elevations import TextLine
    from cad_mep.params import Params as MepParams

# Заголовок оборван на «… на отм.»: отметка стоит строкой ниже отдельным текстовым блоком.
_OPEN_MARK = re.compile(r"отм\.?\s*$", re.IGNORECASE)
_CENTER_TOL_PT = 0.01
Block = tuple[float, float, float, float, str]


def _base(p: Params) -> dict[str, object]:
    return {
        "floor_elevation_mm": None,
        "floor_height_mm": None,
        "elevation_status": "missing",
        "height_status": "missing",
        "evidence": None,
        "message": None,
        "slab_thickness_mm": p.count("slab_thickness_mm"),
        "slab_status": "assumption",
        # Отметка листа АР — чистый пол; верх плиты ниже на конструкцию пола (пирог).
        "floor_elevation_basis": "clean_floor",
        "floor_finish_mm": p.count("floor_finish_mm"),
        "floor_finish_status": "assumption",
        "slab_top_elevation_mm": None,
        "door_height_mm": p.count("door_height_mm"),
        "door_height_status": "assumption",
        "title": None,
    }


KIND_FLOOR = "floor"
KIND_ROOF = "roof"
KIND_ROOF_EXIT = "roof_exit"
KIND_TECHNICAL = "technical"


@dataclass(frozen=True)
class SheetTitle:
    """Заголовок плана листа: вид уровня, этажи, отметки заголовка (мм), корпус и секция."""

    kind: str
    text: str
    floors: tuple[int, ...]
    marks: tuple[int, ...]
    corps: str | None
    section: str | None
    cx: float
    cy: float

    def to_json(self) -> dict[str, object]:
        return {
            "corps": self.corps,
            "section": self.section,
            "floors": list(self.floors),
            "text": self.text,
            "kind": self.kind,
            "marks_mm": list(self.marks),
        }


def _level_kind(text: str, p: Params) -> str | None:
    """Вид плана без номера этажа по заголовку; не заголовок уровня — None."""
    for name, kind in (
        ("roof_exit_title_regex", KIND_ROOF_EXIT),
        ("roof_title_regex", KIND_ROOF),
        ("technical_title_regex", KIND_TECHNICAL),
    ):
        if re.search(p.text(name), text, re.IGNORECASE) is not None:
            return kind
    return None


def _page_blocks(pdf: Path, page: int) -> list[Block]:
    """Текстовые блоки страницы: рамка в пт и текст; PDF не читается — пусто."""
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError):
        return []
    try:
        if not 0 <= page < doc.page_count:
            return []
        return [
            (float(x0), float(y0), float(x1), float(y1), str(raw))
            for x0, y0, x1, y1, raw, _no, kind in doc[page].get_text("blocks")
            if kind == 0
        ]
    finally:
        doc.close()


def _rows(text: str) -> list[str]:
    return [row.strip() for row in text.split("\n") if row.strip()]


def _marks_below(blocks: list[Block], ln: TextLine, mep: MepParams) -> tuple[int, ...]:
    """Отметки заголовка «… на отм.» из текстового блока строкой ниже.

    Заголовок в штампе и его отметка бывают разными блоками текста («Секция 4-5. Корпус 6. План
    тех. пространства на отм.» и ниже «+10,350»): склейка строк внутри блока их не соединяет.
    Берётся ближайший блок под заголовком (пересекается с ним по X, начинается не ниже одной
    строки от его низа), первая строка которого начинается с отметки.
    """
    from cad_mep import elevations

    own = next(
        (
            b
            for b in blocks
            if abs((b[0] + b[2]) / 2 - ln.cx) <= _CENTER_TOL_PT
            and abs((b[1] + b[3]) / 2 - ln.cy) <= _CENTER_TOL_PT
        ),
        None,
    )
    if own is None:
        return ()
    line_h = (own[3] - own[1]) / max(1, len(_rows(own[4])))
    mark_re = re.compile(mep.text("title_mark_regex"))
    found: list[tuple[float, float, tuple[int, ...]]] = []
    for b in blocks:
        rows = _rows(b[4])
        below = (b[1] + b[3]) / 2 > ln.cy and b[1] <= own[3] + line_h
        if b is own or not rows or not below or b[2] <= own[0] or b[0] >= own[2]:
            continue
        if mark_re.match(rows[0]) is None:
            continue
        marks = elevations.parse_marks(rows[0], mep)
        if marks:
            found.append((b[1], abs((b[0] + b[2]) / 2 - ln.cx), marks))
    return min(found)[2] if found else ()


def _page_titles(pdf: Path, page: int, mep: MepParams, p: Params) -> list[SheetTitle]:
    """Заголовки планов страницы: этажи (как у cad_mep) и уровни без номера этажа.

    Корпус и секция, однозначные на странице, наследуются заголовком без них (подпись вида
    «План выхода на кровлю в осях …» берёт их из штампа листа).
    """
    from cad_mep import elevations
    from cad_mep.errors import MepError

    try:
        lines = [ln for ln in elevations.read_lines(pdf, mep) if ln.page == page]
    except MepError:
        return []
    corps_re = re.compile(mep.text("title_corps_regex"), re.IGNORECASE)
    section_re = re.compile(mep.text("title_section_regex"), re.IGNORECASE)
    floor_titles = {(t.text, t.cx, t.cy): t for t in elevations.parse_titles(lines, mep)}
    raw: list[SheetTitle] = []
    blocks: list[Block] | None = None
    for ln in lines:
        title = floor_titles.get((ln.text, ln.cx, ln.cy))
        floors: tuple[int, ...] = ()
        marks: tuple[int, ...]
        if title is not None and title.floors:
            kind, floors, marks = KIND_FLOOR, title.floors, title.marks
        else:
            level = _level_kind(ln.text, p)
            if level is None:
                continue
            om = re.search(r"отм\.?", ln.text, re.IGNORECASE)
            marks = elevations.parse_marks(ln.text[om.end() :], mep) if om else ()
            kind = level
        if not marks and _OPEN_MARK.search(ln.text) is not None:
            if blocks is None:
                blocks = _page_blocks(pdf, page)
            marks = _marks_below(blocks, ln, mep)
        cm, sm = corps_re.search(ln.text), section_re.search(ln.text)
        raw.append(
            SheetTitle(
                kind,
                ln.text,
                floors,
                marks,
                cm.group(1) if cm else None,
                re.sub(r"\s+", "", sm.group(1)) if sm else None,
                ln.cx,
                ln.cy,
            )
        )
    keys = {(t.corps, t.section) for t in raw if t.corps or t.section}
    if len(keys) == 1:
        corps, section = next(iter(keys))
        raw = [
            t
            if t.corps or t.section
            else SheetTitle(t.kind, t.text, t.floors, t.marks, corps, section, t.cx, t.cy)
            for t in raw
        ]
    return raw


def _pick_title(titles: list[SheetTitle], at: tuple[float, float]) -> SheetTitle | None:
    """Заголовок листа.

    Есть заголовки этажей — как прежде: однозначный «План N этажа на отм. …» ближе к `at`, иначе
    ближайший с этажами. Нет — ближайший заголовок уровня с отметкой, иначе ближайший уровень.
    """

    def dist(t: SheetTitle) -> float:
        return (t.cx - at[0]) ** 2 + (t.cy - at[1]) ** 2

    floors = [t for t in titles if t.kind == KIND_FLOOR]
    if floors:
        single = [t for t in floors if len(t.floors) == 1 and len(t.marks) == 1]
        return min(single or floors, key=dist)
    marked = [t for t in titles if t.marks]
    pool = marked or titles
    return min(pool, key=dist) if pool else None


def resolve_heights(
    pdf: Path | None,
    page: int | None,
    p: Params,
    view_zone: tuple[float, float, float, float] | None = None,
) -> dict[str, object]:
    """Блок `heights` результата; без PDF или при ошибке разбора — статус `missing` с текстом.

    `view_zone` — прямоугольник вида (x0, y0, x1, y1) в пунктах страницы pymupdf, как `plan.zone`
    у cad_mep: заголовок плана и отметка выбираются по его центру. Не задан — по центру листа.
    """
    out = _base(p)
    if pdf is None or page is None:
        out["message"] = "PDF плана не передан: отметка пола и высота этажа не определены"
        return out
    from cad_mep import elevations
    from cad_mep.errors import MepError
    from cad_mep.params import load_params

    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise WallsError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if not 0 <= page < doc.page_count:
            raise WallsError("bad_page", f"в PDF нет страницы с индексом {page}")
        if view_zone is not None:
            x0, y0, x1, y1 = view_zone
        else:
            rect = doc[page].rect
            x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
        at = ((x0 + x1) / 2, (y0 + y1) / 2)
    finally:
        doc.close()
    mep = load_params(None)
    title = _pick_title(_page_titles(pdf, page, mep, p), at)
    out["title"] = title.to_json() if title is not None else None
    finish = p.count("floor_finish_mm")
    if title is not None and title.kind == KIND_ROOF:
        finish = p.count("roof_build_up_mm")
        out["floor_elevation_basis"] = "roof_top"
        out["floor_finish_mm"] = finish
    basis = "по центру вида" if view_zone is not None else "по центру листа"
    try:
        resolved = elevations.resolve(pdf, page, at, mep, None, None)
    except MepError as exc:
        if title is None or not title.marks:
            out["message"] = exc.message
            return out
        return _from_title_marks(out, title, pdf, page, at, mep, finish, basis)
    out["floor_elevation_mm"] = resolved.elevation.value_mm
    out["slab_top_elevation_mm"] = resolved.elevation.value_mm - finish
    out["floor_height_mm"] = resolved.height.value_mm
    out["elevation_status"] = resolved.elevation.source
    out["height_status"] = resolved.height.source
    out["evidence"] = (
        f"{resolved.elevation.evidence}; {resolved.height.evidence}; заголовок выбран {basis}"
    )
    return out


def _from_title_marks(
    out: dict[str, object],
    title: SheetTitle,
    pdf: Path,
    page: int,
    at: tuple[float, float],
    mep: MepParams,
    finish: int,
    basis: str,
) -> dict[str, object]:
    """Отметка листа — нижняя из отметок заголовка (кровля, техуровень, этаж в нескольких уровнях).

    Высота этажа выводится от неё по заголовкам соседних планов тем же правилом cad_mep; не
    выводится — `missing` (у плана кровли высоты этажа нет).
    """
    from cad_mep import elevations
    from cad_mep.errors import MepError

    mark = min(title.marks)
    marks = ", ".join(elevations.fmt_mark(m) for m in title.marks)
    text = title.text if len(title.text) <= 160 else title.text[:160] + "…"
    note = "нижняя из отметок заголовка" if len(title.marks) > 1 else "отметка заголовка"
    evidence = f'стр. {page + 1}: "{text}" — {note} ({marks})'
    out["floor_elevation_mm"] = mark
    out["slab_top_elevation_mm"] = mark - finish
    out["elevation_status"] = "observed"
    if title.kind == KIND_FLOOR:
        try:
            height = elevations.resolve(pdf, page, at, mep, mark, None).height
        except MepError as exc:
            out["message"] = exc.message
        else:
            if height.source == "derived":
                out["floor_height_mm"] = height.value_mm
                out["height_status"] = "derived"
                evidence = f"{evidence}; {height.evidence}"
    out["evidence"] = f"{evidence}; заголовок выбран {basis}"
    return out
