"""Оси листа: метки (цифры рядом, буквы колонкой), окно основного плана, положение осей.

Поддерживает:
- обычные оси (`1..N`, `А..Я` по ГОСТ 21.101);
- составные оси по корпусам (`1/1..5/1`, `А/1..Ж/1`, `1/2..7/2`, `А/2..Г/2`);
- листы с поворотом 0° и 90° (в MediaBox-координатах PyMuPDF);
- мультикорпусные листы (несколько корпусов на одном листе стилобата).

Только текст и векторы страницы. Масштаб здесь не определяется: оси дают положения в пунктах PDF
и начало системы координат листа (первая найденная цифровая и буквенная ось).
"""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Final

import pymupdf

from cad_monolith.params import Params

Word = tuple[float, float, float, float, str]
Window = tuple[float, float, float, float]
DashTracks = dict[tuple[bool, float, float], set[tuple[float, float]]]

# Полный алфавит буквенных осей по ГОСТ 21.101 (без Ё, З, Й, О, Х, Ц, Ч, Щ, Ъ, Ы, Ь) + латиница.
GOST_AXIS_LETTERS: Final = "АБВГДЕЖИКЛМНПРСТУФШЭЮЯ"
MIN_ADAPTIVE_AXES: Final = 3

_COMPOSITE_DIGIT_RE: Final = re.compile(r"^(\d{1,2})/([A-Za-zА-Яа-я0-9]{1,3})$")
_COMPOSITE_LETTER_RE: Final = re.compile(r"^([А-ЯA-Z])/([A-Za-zА-Яа-я0-9]{1,3})$")


class PlanNotFoundError(Exception):
    """На листе нет рядов меток осей: основной план не найден."""


@dataclass(frozen=True)
class Axes:
    x_by_num: dict[int, float]
    y_by_let: dict[str, float]
    row_ys: list[float]
    col_xs: list[float]
    adaptive_fallback: bool = False
    rotation_deg: int = 0
    building_suffix: str | None = None
    x_labels: dict[int, str] = field(default_factory=dict)
    y_labels: dict[str, str] = field(default_factory=dict)

    def digit_label(self, n: int) -> str:
        return self.x_labels.get(n, str(n))

    def letter_label(self, lt: str) -> str:
        return self.y_labels.get(lt, lt)


@dataclass(frozen=True)
class Frame:
    """Система координат листа в мм: X — вдоль цифровых осей, Y — вдоль буквенных осей."""

    x_label: str
    y_label: str
    x0: float
    y0: float
    k: float | None
    rotation_deg: int = 0
    sx: float = 1.0
    sy: float = -1.0

    def to_mm(self, x: float, y: float) -> tuple[float, float]:
        if self.k is None:
            raise ValueError("масштаб не подтверждён")
        if self.rotation_deg == 90:
            return self.sx * (y - self.x0) * self.k, self.sy * (x - self.y0) * self.k
        return self.sx * (x - self.x0) * self.k, self.sy * (y - self.y0) * self.k


def words(page: pymupdf.Page) -> list[Word]:
    return [(w[0], w[1], w[2], w[3], str(w[4])) for w in page.get_text("words")]


def _cx(w: Word) -> float:
    return (w[0] + w[2]) / 2


def _cy(w: Word) -> float:
    return (w[1] + w[3]) / 2


def plan_words(page: pymupdf.Page, region_norm: Window | None) -> list[Word]:
    ws = words(page)
    if region_norm is None:
        return ws
    left, top, right, bottom = region_norm
    rect, matrix = page.rect, page.rotation_matrix
    selected = []
    for w in ws:
        center = pymupdf.Point(_cx(w), _cy(w)) * matrix
        if left <= center.x / rect.width <= right and top <= center.y / rect.height <= bottom:
            selected.append(w)
    return selected


def _parse_digit_axis(text: str, p: Params, suffix: str | None = None) -> tuple[int, str] | None:
    """Парсит цифровую ось: `1` (suffix=None) или `1/1` (suffix='1')."""
    if suffix is None:
        if (
            text.isascii()
            and text.isdigit()
            and len(text) <= 2
            and 1 <= int(text) <= p.count("axis_digit_max")
        ):
            return int(text), text
        return None
    m = _COMPOSITE_DIGIT_RE.fullmatch(text)
    if not m or m.group(2) != suffix:
        return None
    num = int(m.group(1))
    if 1 <= num <= p.count("axis_digit_max"):
        return num, text
    return None


def _parse_letter_axis(
    text: str, letters: set[str], suffix: str | None = None
) -> tuple[str, str] | None:
    """Парсит буквенную ось: `А` (suffix=None) или `А/1` (suffix='1')."""
    if suffix is None:
        if text in letters:
            return text, text
        return None
    m = _COMPOSITE_LETTER_RE.fullmatch(text)
    if not m or m.group(2) != suffix:
        return None
    ch = m.group(1)
    if ch in letters:
        return ch, text
    return None


def _is_digit_axis(text: str, p: Params) -> bool:
    return _parse_digit_axis(text, p, suffix=None) is not None


def _composite_suffixes(ws: list[Word], p: Params, letters: set[str]) -> list[str]:
    """Возвращает суффиксы составных осей (`/1`, `/2`, ...), у которых >= 3 цифр и >= 3 букв."""
    digs: dict[str, set[int]] = defaultdict(set)
    lets: dict[str, set[str]] = defaultdict(set)
    dmax = p.count("axis_digit_max")
    for w in ws:
        t = w[4]
        if "/" not in t:
            continue
        md = _COMPOSITE_DIGIT_RE.fullmatch(t)
        if md:
            num = int(md.group(1))
            if 1 <= num <= dmax:
                digs[md.group(2)].add(num)
            continue
        ml = _COMPOSITE_LETTER_RE.fullmatch(t)
        if ml and ml.group(1) in letters:
            lets[ml.group(2)].add(ml.group(1))
    valid = [
        s
        for s in sorted(set(digs) & set(lets))
        if len(digs[s]) >= MIN_ADAPTIVE_AXES and len(lets[s]) >= MIN_ADAPTIVE_AXES
    ]
    return valid


def _find_axes_with(
    ws: list[Word],
    p: Params,
    *,
    digit_min: int,
    letter_min: int,
    letters: set[str],
    adaptive_fallback: bool,
    rotation_deg: int = 0,
    suffix: str | None = None,
) -> Axes:
    """Поиск рядов цифр и колонок букв в ориентации `0°` (normal) или `90°` (rot90).

    При `rotation_deg == 0`: цифры лежат в горизонтальном ряду (группировка по Y, значение X),
    буквы — в вертикальной колонке (группировка по X, значение Y).
    При `rotation_deg == 90`: цифры лежат в вертикальной колонке (группировка по X, значение Y),
    буквы — в горизонтальном ряду (группировка по Y, значение X).
    """
    bin_pt = p.num("axis_row_bin_pt")
    rows: dict[int, list[tuple[Word, int, str]]] = defaultdict(list)
    for w in ws:
        parsed = _parse_digit_axis(w[4], p, suffix=suffix)
        if parsed is not None:
            key_coord = _cx(w) if rotation_deg == 90 else _cy(w)
            rows[round(key_coord / bin_pt)].append((w, parsed[0], parsed[1]))
    good: list[tuple[int, float, list[tuple[Word, int, str]]]] = []
    for v in rows.values():
        nums = {item[1] for item in v}
        if len(nums) >= digit_min:
            pos = statistics.median(
                (_cx(item[0]) if rotation_deg == 90 else _cy(item[0])) for item in v
            )
            good.append((len(nums), pos, v))
    good.sort(key=lambda t: (-t[0], -t[1]))
    if not good:
        raise PlanNotFoundError("не найден ряд меток осей")
    slack = p.count("axis_digit_row_slack")
    digit_rows_ = [(g[1], g[2]) for g in good if g[0] >= good[0][0] - slack]
    xs: dict[int, list[float]] = defaultdict(list)
    x_labels: dict[int, str] = {}
    for _, v in digit_rows_:
        for w, num, lbl in v:
            val_coord = _cy(w) if rotation_deg == 90 else _cx(w)
            xs[num].append(val_coord)
            x_labels[num] = lbl
    x_by_num = {n: statistics.median(v) for n, v in xs.items()}
    row_ys = sorted(y for y, _ in digit_rows_)

    lw_parsed: list[tuple[Word, str, str]] = []
    for w in ws:
        pl = _parse_letter_axis(w[4], letters, suffix=suffix)
        if pl is not None:
            lw_parsed.append((w, pl[0], pl[1]))
    lw_parsed.sort(key=lambda item: _cy(item[0]) if rotation_deg == 90 else _cx(item[0]))

    cols: list[list[tuple[Word, str, str]]] = []
    cur: list[tuple[Word, str, str]] = []
    gap = p.num("axis_letter_cluster_gap_pt")
    for item in lw_parsed:
        c_pos = _cy(item[0]) if rotation_deg == 90 else _cx(item[0])
        if cur:
            prev_pos = _cy(cur[-1][0]) if rotation_deg == 90 else _cx(cur[-1][0])
            if c_pos - prev_pos > gap:
                cols.append(cur)
                cur = []
        cur.append(item)
    if cur:
        cols.append(cur)

    letter_cols: list[tuple[float, list[tuple[Word, str, str]]]] = []
    for letter_group in cols:
        if len({item[1] for item in letter_group}) >= letter_min:
            pos = statistics.median(
                (_cy(item[0]) if rotation_deg == 90 else _cx(item[0])) for item in letter_group
            )
            letter_cols.append((pos, letter_group))
    letter_cols.sort(key=lambda t: t[0])
    if not letter_cols:
        raise PlanNotFoundError("не найдена колонка букв осей")
    y_acc: dict[str, list[float]] = {}
    y_labels: dict[str, str] = {}
    for _, letter_group in letter_cols:
        for w, ch, lbl in letter_group:
            val_coord = _cx(w) if rotation_deg == 90 else _cy(w)
            y_acc.setdefault(ch, []).append(val_coord)
            y_labels[ch] = lbl
    y_by_let = {k: statistics.median(v) for k, v in y_acc.items()}
    return Axes(
        x_by_num=x_by_num,
        y_by_let=y_by_let,
        row_ys=row_ys,
        col_xs=[c[0] for c in letter_cols],
        adaptive_fallback=adaptive_fallback,
        rotation_deg=rotation_deg,
        building_suffix=suffix,
        x_labels=x_labels if suffix is not None else {},
        y_labels=y_labels if suffix is not None else {},
    )


def _try_find_with_rotations(
    ws: list[Word],
    p: Params,
    *,
    digit_min: int,
    letter_min: int,
    letters: set[str],
    adaptive_fallback: bool,
    suffix: str | None,
    prefer_rot90: bool,
) -> Axes:
    rot_order = (90, 0) if prefer_rot90 else (0, 90)
    last_err: PlanNotFoundError | None = None
    for rot in rot_order:
        try:
            return _find_axes_with(
                ws,
                p,
                digit_min=digit_min,
                letter_min=letter_min,
                letters=letters,
                adaptive_fallback=adaptive_fallback,
                rotation_deg=rot,
                suffix=suffix,
            )
        except PlanNotFoundError as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    raise PlanNotFoundError("не найден ряд меток осей")


def find_axes_for_suffix(
    page: pymupdf.Page,
    p: Params,
    suffix: str,
    ybox: tuple[float, float] | None = None,
    *,
    ws: list[Word] | None = None,
) -> Axes:
    """Поиск составных осей конкретного корпуса (`N/<suffix>`, `Буква/<suffix>`)."""
    if ws is None:
        ws = words(page)
    if ybox:
        ws = [w for w in ws if ybox[0] <= _cy(w) <= ybox[1]]
    expanded_letters = set(p.text("axis_letters")) | set(GOST_AXIS_LETTERS)
    prefer_rot90 = page.rotation in (90, 270)
    return _try_find_with_rotations(
        ws,
        p,
        digit_min=min(p.count("axis_digit_row_min"), MIN_ADAPTIVE_AXES),
        letter_min=min(p.count("axis_letter_col_min"), MIN_ADAPTIVE_AXES),
        letters=expanded_letters,
        adaptive_fallback=True,
        suffix=suffix,
        prefer_rot90=prefer_rot90,
    )


def find_axes(
    page: pymupdf.Page,
    p: Params,
    ybox: tuple[float, float] | None = None,
    *,
    adaptive: bool = True,
    ws: list[Word] | None = None,
    building_plans: list[tuple[str, Axes, Window]] | None = None,
) -> Axes:
    """Метки осей основного плана. `ybox=(y0, y1)` — только этот план листа.

    Сначала выполняется строгий поиск по параметрам `p` (совместимость с базовым томом).
    Если он не нашёл оси, при `adaptive=True` включается универсальный поиск (от >=3 осей,
    полный алфавит ГОСТ 21.101, автоопределение поворота 0°/90° и составные оси `N/K`, `Буква/K`).
    """
    if ws is None:
        ws = words(page)
    if ybox:
        ws = [w for w in ws if ybox[0] <= _cy(w) <= ybox[1]]
    try:
        return _find_axes_with(
            ws,
            p,
            digit_min=p.count("axis_digit_row_min"),
            letter_min=p.count("axis_letter_col_min"),
            letters=set(p.text("axis_letters")),
            adaptive_fallback=False,
            rotation_deg=0,
            suffix=None,
        )
    except PlanNotFoundError:
        if not adaptive:
            raise

    expanded_letters = set(p.text("axis_letters")) | set(GOST_AXIS_LETTERS)
    prefer_rot90 = page.rotation in (90, 270)

    # Сначала пробуем составные оси корпусов (`1/1..5/1`, `А/1..Ж/1`), если они есть на листе.
    if building_plans:
        return max((ax for _, ax, _ in building_plans),
                   key=lambda ax: len(ax.x_by_num) + len(ax.y_by_let))
    suffixes = _composite_suffixes(ws, p, expanded_letters) if building_plans is None else []
    best_comp: Axes | None = None
    for sfx in suffixes:
        try:
            cand = _try_find_with_rotations(
                ws,
                p,
                digit_min=min(p.count("axis_digit_row_min"), MIN_ADAPTIVE_AXES),
                letter_min=min(p.count("axis_letter_col_min"), MIN_ADAPTIVE_AXES),
                letters=expanded_letters,
                adaptive_fallback=True,
                suffix=sfx,
                prefer_rot90=prefer_rot90,
            )
            if best_comp is None or (len(cand.x_by_num) + len(cand.y_by_let)) > (
                len(best_comp.x_by_num) + len(best_comp.y_by_let)
            ):
                best_comp = cand
        except PlanNotFoundError:
            continue
    if best_comp is not None:
        return best_comp

    return _try_find_with_rotations(
        ws,
        p,
        digit_min=min(p.count("axis_digit_row_min"), MIN_ADAPTIVE_AXES),
        letter_min=min(p.count("axis_letter_col_min"), MIN_ADAPTIVE_AXES),
        letters=expanded_letters,
        adaptive_fallback=True,
        suffix=None,
        prefer_rot90=prefer_rot90,
    )


def digit_rows(
    page: pymupdf.Page, p: Params, *, digit_min: int | None = None, ws: list[Word] | None = None
) -> list[tuple[float, int, float, float]]:
    """Ряды цифр осей: [(y, число разных цифр, xmin, xmax)]."""
    min_n = p.count("axis_digit_row_min") if digit_min is None else digit_min
    bin_pt = p.num("axis_row_bin_pt")
    rows: dict[int, list[Word]] = defaultdict(list)
    if ws is None:
        ws = words(page)
    for w in ws:
        if _is_digit_axis(w[4], p):
            rows[round(_cy(w) / bin_pt)].append(w)
    out = []
    for v in rows.values():
        n = {w[4] for w in v}
        if len(n) >= min_n:
            out.append(
                (
                    statistics.median(_cy(w) for w in v),
                    len(n),
                    min(_cx(w) for w in v),
                    max(_cx(w) for w in v),
                )
            )
    return sorted(out)


def _page_bounds(page: pymupdf.Page) -> tuple[float, float]:
    """Пределы координат `words`/`drawings` страницы (MediaBox при rot90, rect при rot0)."""
    mb = page.mediabox
    if mb is not None and mb.width > 0 and mb.height > 0:
        return float(mb.width), float(mb.height)
    return float(page.rect.width), float(page.rect.height)


def plan_window(page: pymupdf.Page, ax: Axes, p: Params) -> Window:
    pw, ph = _page_bounds(page)
    if ax.rotation_deg == 90:
        # В MediaBox при rot=90: буквы вдоль X (`y_by_let`), цифры вдоль Y (`x_by_num`).
        # `row_ys` — X-координаты рядов цифр; `col_xs` — Y-координаты колонок букв.
        bx = list(ax.y_by_let.values())
        dy = list(ax.x_by_num.values())
        x0 = min(min(bx), min(ax.row_ys)) - p.num("plan_window_bottom_pt")
        x1 = max(max(bx), max(ax.row_ys)) + p.num("plan_window_bottom_pt")
        y0 = min(min(dy), min(ax.col_xs)) - p.num("plan_window_left_pt")
        y1 = max(max(dy), max(ax.col_xs)) + p.num("plan_window_right_digits_pt")
        return (max(0.0, x0), max(0.0, y0), min(pw, x1), min(ph, y1))

    xs = list(ax.x_by_num.values())
    x0 = min(ax.col_xs) - p.num("plan_window_left_pt")
    if max(ax.col_xs) > max(xs) + p.num("plan_letters_right_gap_pt"):
        x1 = max(ax.col_xs) + p.num("plan_window_right_letters_pt")
    else:
        x1 = max(xs) + p.num("plan_window_right_digits_pt")
    y1 = max(ax.row_ys) + p.num("plan_window_bottom_pt")
    return (max(0.0, x0), 0.0, min(pw, x1), min(ph, y1))


def locate_building_plans(
    page: pymupdf.Page, p: Params, *, ws: list[Word] | None = None
) -> list[tuple[str, Axes, Window]]:
    """Находит все корпуса с составными осями (`N/K`, `Буква/K`) на листе.

    Возвращает `[(suffix, Axes, Window), ...]`. Пустой список, если составных осей нет.
    """
    if ws is None:
        ws = words(page)
    expanded_letters = set(p.text("axis_letters")) | set(GOST_AXIS_LETTERS)
    suffixes = _composite_suffixes(ws, p, expanded_letters)
    found: list[tuple[str, Axes, Window]] = []
    for sfx in suffixes:
        try:
            ax = find_axes_for_suffix(page, p, sfx, ws=ws)
            win = plan_window(page, ax, p)
            found.append((sfx, ax, win))
        except PlanNotFoundError:
            continue
    return found


def locate_plan(
    page: pymupdf.Page, p: Params, *, region_norm: tuple[float, float, float, float] | None = None
) -> tuple[Axes, Window, dict[str, Any]]:
    """Окно основного плана.

    - Если на листе >= 2 корпусов с составными осями (стилобат К1+К2), возвращает оси первого
      корпуса, объединённое окно всего плана и метаданные всех корпусов в `info["buildings"]`.
    - Если два ряда цифр и колонки букв только слева (обычный лист) — два плана друг под другом:
      берётся нижний (маркировочный).
    - Иначе — единственный план листа.

    region_norm ограничивает слова по центру в нормализованных визуальных координатах
    (слева, сверху, справа, снизу). Оси и окно остаются в исходных координатах листа.
    """
    ws = plan_words(page, region_norm)
    buildings = locate_building_plans(page, p, ws=ws)
    if len(buildings) >= 2:
        # Мультикорпусный лист (напр. стилобат К1 + К2): объединяем окна всех корпусов.
        ux0 = min(w[0] for _, _, w in buildings)
        uy0 = min(w[1] for _, _, w in buildings)
        ux1 = max(w[2] for _, _, w in buildings)
        uy1 = max(w[3] for _, _, w in buildings)
        primary_sfx, primary_ax, _ = buildings[0]
        info: dict[str, Any] = {
            "plans": 1,
            "multi_building": True,
            "primary_building": primary_sfx,
            "buildings": {
                sfx: {
                    "rotation_deg": bax.rotation_deg,
                    "digits": sorted(bax.x_by_num),
                    "letters": sorted(bax.y_by_let),
                    "window_pt": [round(v, 1) for v in bwin],
                }
                for sfx, bax, bwin in buildings
            },
            "rotation_deg": primary_ax.rotation_deg,
            "adaptive_axes": True,
        }
        return primary_ax, (ux0, uy0, ux1, uy1), info

    return _single_plan(page, p, ws, find_axes(page, p, ws=ws))


def _single_plan(
    page: pymupdf.Page, p: Params, ws: list[Word], ax: Axes,
) -> tuple[Axes, Window, dict[str, object]]:
    info: dict[str, object] = {
        "plans": 1,
        "adaptive_axes": ax.adaptive_fallback,
        "rotation_deg": ax.rotation_deg,
    }
    if ax.building_suffix is not None:
        info["building_suffix"] = ax.building_suffix
        return ax, plan_window(page, ax, p), info

    if ax.rotation_deg == 0:
        min_n = MIN_ADAPTIVE_AXES if ax.adaptive_fallback else p.count("axis_digit_row_min")
        rows = digit_rows(page, p, digit_min=min_n, ws=ws)
        if (
            len(rows) == 2
            and max(ax.col_xs) < min(r[2] for r in rows)
            and rows[1][0] - rows[0][0] > p.num("two_plans_gap_pt")
        ):
            yb = (rows[0][0] + p.num("two_plans_offset_pt"), float(page.rect.height))
            ax = find_axes(page, p, yb, ws=ws)
            win = plan_window(page, ax, p)
            win = (win[0], yb[0], win[2], win[3])
            info = {
                "plans": 2,
                "chosen": "bottom",
                "ybox": [round(v) for v in yb],
                "adaptive_axes": ax.adaptive_fallback,
                "rotation_deg": ax.rotation_deg,
            }
            return ax, win, info
    return ax, plan_window(page, ax, p), info


def locate_region_axes(
    page: pymupdf.Page, p: Params, *, region_norm: Window, ws: list[Word] | None = None,
) -> tuple[Axes, dict[str, Axes]]:
    """Основная сетка вида и все сетки с явным суффиксом в той же выборке слов."""
    if ws is None:
        ws = plan_words(page, region_norm)
    buildings = locate_building_plans(page, p, ws=ws)
    by_suffix = {suffix: ax for suffix, ax, _ in buildings}
    if len(buildings) >= 2:
        return buildings[0][1], by_suffix
    ax = find_axes(page, p, ws=ws, building_plans=buildings)
    primary, _, _ = _single_plan(page, p, ws, ax)
    if primary.building_suffix is not None:
        by_suffix[primary.building_suffix] = primary
    return primary, by_suffix


def _pick_axis_line(totals: dict[float, float], pos: float, p: Params) -> float | None:
    """Линия оси у метки: из линий в пределах допуска — ближайшая к центру метки, если её суммарная
    длина не меньше доли от наибольшей; иначе самая длинная."""
    c = [k for k in totals if abs(k - pos) < p.num("axis_pick_tol_pt")]
    if not c:
        return None
    mx = max(totals[k] for k in c)
    ok = [k for k in c if totals[k] >= p.num("axis_pick_near_frac") * mx]
    return min(ok, key=lambda k: abs(k - pos))


def _segment_interval(a: pymupdf.Point, b: pymupdf.Point, clip: Window) -> tuple[float, float]:
    """Интервал t на отрезке a + t(b-a), попадающий в обе полосы прямоугольника."""
    start, end = 0.0, 1.0
    for pos, delta, low, high in (
        (a.x, b.x - a.x, clip[0], clip[2]), (a.y, b.y - a.y, clip[1], clip[3]),
    ):
        if delta == 0:
            if not low <= pos <= high:
                return 0.0, 0.0
            continue
        t0, t1 = (low - pos) / delta, (high - pos) / delta
        start, end = max(start, min(t0, t1)), min(end, max(t0, t1))
        if end <= start:
            return 0.0, 0.0
    return start, end


def snap_axes(
    ax: Axes, drawings: list[dict[str, Any]], p: Params, *, clip_pt: Window | None = None,
    matched: set[str] | None = None,
    tracks: DashTracks | None = None,
) -> tuple[dict[int, float], dict[str, float]]:
    """Уточнить положение осей по длинным штрихпунктирным линиям (с учётом поворота 0°/90°)."""
    vx: dict[float, list[float]] = defaultdict(list)
    hy: dict[float, list[float]] = defaultdict(list)
    q = p.num("axis_snap_round_div")
    for d in drawings:
        if d["type"] != "s" or d["width"] > p.num("axis_snap_pen_max"):
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            dx, dy = b.x - a.x, b.y - a.y
            length = math.hypot(dx, dy)
            x, y = a.x, a.y
            if clip_pt is not None:
                start, end = _segment_interval(a, b, clip_pt)
                if end <= start:
                    continue
                x += start * dx
                y += start * dy
                fraction = end - start
                length *= fraction
                dx *= fraction
                dy *= fraction
            if length < p.num("axis_snap_min_len_pt"):
                continue
            tol = p.num("axis_snap_straight_tol_pt")
            if abs(dx) < tol:
                vx[round(x * q) / q].append(length)
                if tracks is not None:
                    tracks.setdefault((False, round(x*q)/q, d["width"]), set()).add(
                        (min(y, y+dy), length))
            elif abs(dy) < tol:
                hy[round(y * q) / q].append(length)
                if tracks is not None:
                    tracks.setdefault((True, round(y*q)/q, d["width"]), set()).add(
                        (min(x, x+dx), length))
    tmin = p.num("axis_snap_total_min_pt")
    vx_t = {k: sum(v) for k, v in vx.items() if sum(v) > tmin}
    hy_t = {k: sum(v) for k, v in hy.items() if sum(v) > tmin}

    def pick(totals: dict[float, float], pos: float, label: str) -> float:
        line = _pick_axis_line(totals, pos, p)
        if line is None:
            return pos
        if matched is not None:
            matched.add(label)
        return line

    tx, ty = (hy_t, vx_t) if ax.rotation_deg == 90 else (vx_t, hy_t)
    out_x = {n: pick(tx, x, ax.digit_label(n)) for n, x in ax.x_by_num.items()}
    out_y = {lt: pick(ty, y, ax.letter_label(lt)) for lt, y in ax.y_by_let.items()}
    return out_x, out_y


def make_frame(
    ax_x: dict[int, float],
    ax_y: dict[str, float],
    k: float | None,
    p: Params,
    *,
    rotation_deg: int = 0,
    x_labels: dict[int, str] | None = None,
    y_labels: dict[str, str] | None = None,
) -> Frame | None:
    """Начало координат — первая цифровая ось и первая по алфавиту оси.

    Знаки `sx`, `sy` определяются автоматически по направлению роста цифровых и буквенных осей.
    """
    if not ax_x or not ax_y:
        return None
    nums_sorted = sorted(ax_x)
    x_first, x_last = nums_sorted[0], nums_sorted[-1]
    order = p.text("axis_letters")
    full_order = order + "".join(ch for ch in GOST_AXIS_LETTERS if ch not in order)
    lets_sorted = sorted(
        ax_y, key=lambda lt: full_order.index(lt) if lt in full_order else len(full_order)
    )
    y_first, y_last = lets_sorted[0], lets_sorted[-1]

    sx = 1.0
    if x_last != x_first and ax_x[x_last] < ax_x[x_first]:
        sx = -1.0
    sy = -1.0
    if y_last != y_first and ax_y[y_last] > ax_y[y_first]:
        sy = 1.0

    xlbl = x_labels.get(x_first, str(x_first)) if x_labels else str(x_first)
    ylbl = y_labels.get(y_first, y_first) if y_labels else y_first
    return Frame(
        x_label=xlbl,
        y_label=ylbl,
        x0=ax_x[x_first],
        y0=ax_y[y_first],
        k=k,
        rotation_deg=rotation_deg,
        sx=sx,
        sy=sy,
    )
