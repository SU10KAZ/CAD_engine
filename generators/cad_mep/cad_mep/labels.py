"""Текст листа: марки помещений, подписи шахт, экспликация, отметки, номера квартир."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from cad_mep.frame import Frame
from cad_mep.params import Params
from cad_mep.pdfsrc import WordPt


@dataclass(frozen=True)
class Word:
    text: str
    x0: float  # локальные мм
    y0: float
    x1: float
    y1: float
    pt: tuple[float, float, float, float]

    @property
    def c(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)


def to_word(w: WordPt, frame: Frame) -> Word:
    ax, ay = frame.pt_to_local(w.x0, w.y1)
    bx, by = frame.pt_to_local(w.x1, w.y0)
    return Word(w.text, ax, ay, bx, by, (w.x0, w.y0, w.x1, w.y1))


@dataclass(frozen=True)
class ShaftLabel:
    word: Word
    systems: list[str]


@dataclass(frozen=True)
class RoomLabel:
    word: Word
    room_id: str
    section: str
    apt_index: int | None  # номер квартиры в секции; None для МОП
    mop: bool
    assigned: bool = False  # марки на плане нет: комната отнесена к помещению по площади


@dataclass(frozen=True)
class ExplRow:
    room_id: str
    name: str
    area_m2: float


@dataclass(frozen=True)
class RoomCircle:
    """Резервный режим: номер комнаты в кружке («3») с площадью под ним («2,1»)."""

    word: Word  # рамка номера вместе с площадью, центр — между ними
    n: int
    area_m2: float


@dataclass
class Labels:
    shafts: list[ShaftLabel] = field(default_factory=list)
    rooms: list[RoomLabel] = field(default_factory=list)
    expl: dict[str, ExplRow] = field(default_factory=dict)
    pk: list[Word] = field(default_factory=list)
    apt_numbers: list[str] = field(default_factory=list)
    elevation_marks_mm: list[int] = field(default_factory=list)
    ac_sources: list[Word] = field(default_factory=list)  # подписи источника фреона на плане
    fallback: bool = False  # резервный режим: марок по room_id_regex на плане нет
    circles: list[RoomCircle] = field(default_factory=list)  # только резервный режим
    plan_areas: dict[str, float] = field(default_factory=dict)  # «14/3» -> площадь с плана, м²
    lifts: list[Word] = field(default_factory=list)  # подписи лифтов на плане («Л5»), v16.2


WHOLE_PART_CODES = ("ПД",)  # шифр только целым токеном: «ПД», «ПД/ОВ»; не «ПД-3», «ПДx», «ОВПД»


def split_shaft_text(text: str, codes: tuple[str, ...]) -> list[str] | None:
    """«ОВВК» -> [ОВ, ВК]; «ЭО/СС» -> [ЭО, СС]; не шифр — None. Длинные коды — раньше коротких."""
    out: list[str] = []
    for part in (p for p in text.split("/") if p):
        rest = part
        while rest:
            for c in codes:
                if rest.startswith(c) and (c not in WHOLE_PART_CODES or part == c):
                    out.append(c)
                    rest = rest[len(c) :]
                    break
            else:
                return None
    return out or None


def parse_plan(words: list[Word], params: Params) -> Labels:
    room_re = re.compile(params.text("room_id_regex"))
    lift_re = re.compile(params.text("lift_label_regex"))
    codes = tuple(sorted(params.texts("shaft_codes"), key=lambda c: (-len(c), c)))
    labels = Labels()
    for w in words:
        if lift_re.match(w.text):
            labels.lifts.append(w)
            continue
        m = room_re.match(w.text)
        if m:
            mop = m.group(3) == "."
            labels.rooms.append(
                RoomLabel(w, w.text, m.group(1), None if mop else int(m.group(2)), mop)
            )
            continue
        systems = split_shaft_text(w.text, codes)
        if systems:
            labels.shafts.append(ShaftLabel(w, systems))
            if "ПК" in systems:
                labels.pk.append(w)
    return labels


def parse_explication(words: list[Word], params: Params) -> dict[str, ExplRow]:
    """Строки экспликации: «1-1/1 Спальня 18,54»; название и площадь — правее номера в строке."""
    room_re = re.compile(params.text("room_id_regex"))
    area_re = re.compile(params.text("area_regex"))
    y_tol = params.num("expl_row_y_tol_pt")
    max_dx = params.num("expl_row_max_dx_pt")
    rows: dict[str, ExplRow] = {}
    for idw in words:
        if not room_re.match(idw.text):
            continue
        yc = (idw.pt[1] + idw.pt[3]) / 2
        line = [
            w
            for w in words
            if w is not idw
            and abs((w.pt[1] + w.pt[3]) / 2 - yc) < y_tol
            and idw.pt[0] < w.pt[0] < idw.pt[0] + max_dx
            and not room_re.match(w.text)
        ]
        line.sort(key=lambda w: w.pt[0])
        if len(line) < 2 or not area_re.match(line[-1].text):
            continue
        rows[idw.text] = ExplRow(
            idw.text, " ".join(w.text for w in line[:-1]), float(line[-1].text.replace(",", "."))
        )
    return rows


def parse_elevations(words: list[WordPt], params: Params) -> list[int]:
    """Отметки вида «+47,600» на листе, мм (без повторов, по возрастанию)."""
    mark_re = re.compile(params.text("elevation_mark_regex"))
    found: set[int] = set()
    for w in words:
        if mark_re.match(w.text):
            found.add(round(float(w.text.replace(",", ".")) * 1000))
    return sorted(found)


def parse_apt_numbers(words: list[WordPt], params: Params) -> list[str]:
    """Номера квартир из подписей «Кв 3141» (метка и число — рядом на одной строке)."""
    tag_re = re.compile(params.text("apartment_tag_regex"))
    num_re = re.compile(params.text("apartment_number_regex"))
    max_gap = params.num("apartment_tag_gap_pt")
    line_tol = params.num("expl_row_y_tol_pt")
    out: set[str] = set()
    for tag in words:
        if not tag_re.match(tag.text):
            continue
        for w in words:
            same_line = abs((w.y0 + w.y1) / 2 - (tag.y0 + tag.y1) / 2) < line_tol
            if same_line and 0 <= w.x0 - tag.x1 < max_gap and num_re.match(w.text):
                out.add(w.text)
    return sorted(out)


# --- резервный режим: на плане нет марок по room_id_regex (лист вида «Квартира №14», МОП «2501»)


def is_apartment_word_mark(rl: RoomLabel) -> bool:
    """Метка квартиры резервного режима: секции нет (у марок «1-1/1» секция всегда непустая)."""
    return rl.section == "" and rl.apt_index is not None and "/" not in rl.room_id


def _yc(w: Word) -> float:
    return (w.pt[1] + w.pt[3]) / 2


def _apt_word_label(a: Word, b: Word, num: str) -> RoomLabel:
    box = Word(
        f"{a.text} {b.text}" if a is not b else a.text,
        min(a.x0, b.x0),
        min(a.y0, b.y0),
        max(a.x1, b.x1),
        max(a.y1, b.y1),
        (
            min(a.pt[0], b.pt[0]),
            min(a.pt[1], b.pt[1]),
            max(a.pt[2], b.pt[2]),
            max(a.pt[3], b.pt[3]),
        ),
    )
    return RoomLabel(box, f"Кв {num}", "", int(num), False)


def parse_apartment_words(words: list[Word], params: Params) -> list[RoomLabel]:
    """Метки квартир из слов «Квартира» + «№14» (рядом на одной строке) или одного «Квартира№14»."""
    word_re = re.compile(params.text("apartment_word_regex"))
    num_re = re.compile(params.text("apartment_word_number_regex"))
    max_gap = params.num("apartment_word_gap_pt")
    line_tol = params.num("expl_row_y_tol_pt")
    out: list[RoomLabel] = []
    for w in words:
        head, sep, tail = w.text.partition("№")
        if sep and head:  # слитно: «Квартира№14»
            glued = num_re.match(sep + tail)
            if glued and word_re.match(head):
                out.append(_apt_word_label(w, w, glued.group(1)))
            continue
        if not word_re.match(w.text):
            continue
        best: tuple[float, Word, str] | None = None
        for n in words:
            m = num_re.match(n.text)
            gap = n.pt[0] - w.pt[2]
            if (
                n is not w
                and m
                and abs(_yc(n) - _yc(w)) < line_tol
                and -1.0 <= gap < max_gap
                and (best is None or gap < best[0])
            ):
                best = (gap, n, m.group(1))
        if best:
            out.append(_apt_word_label(w, best[1], best[2]))
    return out


def parse_mop_expl_rows(words: list[Word], params: Params) -> dict[str, ExplRow]:
    """Строки экспликации МОП «2501 Лифтовый холл / ПБЗ 19,8»: номер -> строка экспликации.

    Берутся только строки, где название содержит одно из mop_room_names (без учёта регистра).
    """
    num_re = re.compile(params.text("mop_number_regex"))
    area_re = re.compile(params.text("mop_area_regex"))
    names = tuple(n.lower() for n in params.texts("mop_room_names"))
    y_tol = params.num("expl_row_y_tol_pt")
    max_dx = params.num("mop_expl_row_max_dx_pt")
    rows: dict[str, ExplRow] = {}
    for idw in words:
        if not num_re.match(idw.text):
            continue
        line = sorted(
            (
                w
                for w in words
                if w is not idw
                and abs(_yc(w) - _yc(idw)) < y_tol
                and idw.pt[0] < w.pt[0] < idw.pt[0] + max_dx
            ),
            key=lambda w: w.pt[0],
        )
        cut = next((i for i, w in enumerate(line) if area_re.match(w.text)), 0)
        name = " ".join(w.text for w in line[:cut])
        if cut and any(n in name.lower() for n in names):
            rows.setdefault(
                idw.text, ExplRow(idw.text, name, float(line[cut].text.replace(",", ".")))
            )
    return rows


def parse_mop_explication(words: list[Word], params: Params) -> dict[str, str]:
    """Строки экспликации МОП: номер -> название."""
    return {k: r.name for k, r in parse_mop_expl_rows(words, params).items()}


def parse_apartment_dot_marks(words: list[Word], params: Params) -> list[RoomLabel]:
    """Метки квартир вида «1.1», «2.4» (секция.квартира без ведущего нуля)."""
    mark_re = re.compile(params.text("apartment_dot_mark_regex"))
    out: list[RoomLabel] = []
    for w in words:
        if not mark_re.match(w.text):
            continue
        sec_s, num_s = w.text.split(".", 1)
        out.append(RoomLabel(w, f"Кв {w.text}", "", int(sec_s) * 100 + int(num_s), False))
    return out


def fallback_room_labels(
    plan_words: list[Word], expl_words: list[Word], params: Params
) -> list[RoomLabel]:
    """Метки квартир («Квартира №14» или «1.1» с таблицей экспликации) и МОП.

    Размерные и уклонные числа без строки в экспликации метками не становятся.
    """
    out = parse_apartment_words(plan_words, params)
    if not out:
        apt_expl = parse_apartment_explication(expl_words, params)
        known_apts = {rid.split("/", 1)[0] for rid in apt_expl}
        if known_apts:
            out = [
                rl
                for rl in parse_apartment_dot_marks(plan_words, params)
                if rl.room_id.removeprefix("Кв ") in known_apts
            ]
    num_re = re.compile(params.text("mop_number_regex"))
    rows = parse_mop_explication(expl_words, params)
    for w in plan_words:
        if num_re.match(w.text) and w.text in rows:
            out.append(RoomLabel(w, w.text, "", None, True))
    return out


def parse_room_circles(words: list[Word], params: Params) -> list[RoomCircle]:
    """Номера комнат в кружках: число `room_number_regex` с площадью строго под ним на плане."""
    num_re = re.compile(params.text("room_number_regex"))
    area_re = re.compile(params.text("room_area_regex"))
    max_dx = params.num("room_mark_area_dx_pt")
    max_dy = params.num("room_mark_area_dy_pt")
    out: list[RoomCircle] = []
    for n in words:
        if not num_re.match(n.text):
            continue
        cand = [
            (a, (a.pt[0] + a.pt[2]) / 2 - (n.pt[0] + n.pt[2]) / 2, _yc(a) - _yc(n))
            for a in words
            if area_re.match(a.text)
        ]
        below = [(dy, a) for a, dx, dy in cand if abs(dx) <= max_dx and 0 < dy <= max_dy]
        if not below:
            continue  # число без площади под ним — не марка
        a = min(below, key=lambda t: t[0])[1]
        box = _apt_word_label(n, a, "0").word
        out.append(RoomCircle(box, int(n.text), float(a.text.replace(",", "."))))
    return out


def parse_apartment_explication(words: list[Word], params: Params) -> dict[str, ExplRow]:
    """Таблица «Квартира №14» + строки «1 Кухня 19,1»: ключ «14/1».

    Строка принадлежит ближайшему заголовку выше в том же столбце; «Итого» и общие площади
    (без номера в начале строки) пропускаются.
    """
    num_re = re.compile(params.text("room_number_regex"))
    area_re = re.compile(params.text("room_area_regex"))
    y_tol = params.num("expl_row_y_tol_pt")
    col_tol = params.num("expl_col_tol_pt")
    max_dx = params.num("apt_expl_row_max_dx_pt")
    heads = parse_apartment_words(words, params)
    if not heads:
        heads = parse_apartment_dot_marks(words, params)
    rows: dict[str, ExplRow] = {}
    for nw in words:
        if not num_re.match(nw.text):
            continue
        above = [
            h
            for h in heads
            if abs(h.word.pt[0] - nw.pt[0]) <= col_tol and h.word.pt[3] <= nw.pt[1] + y_tol
        ]
        if not above:
            continue
        head = max(above, key=lambda h: h.word.pt[1])
        line = sorted(
            (
                w
                for w in words
                if w is not nw
                and abs(_yc(w) - _yc(nw)) < y_tol
                and nw.pt[0] < w.pt[0] < nw.pt[0] + max_dx
            ),
            key=lambda w: w.pt[0],
        )
        cut = next((i for i, w in enumerate(line) if area_re.match(w.text)), 0)
        if not cut:
            continue
        rid = f"{head.room_id.removeprefix('Кв ')}/{int(nw.text)}"
        rows.setdefault(
            rid,
            ExplRow(
                rid,
                " ".join(w.text for w in line[:cut]),
                float(line[cut].text.replace(",", ".")),
            ),
        )
    return rows


def fallback_explication(words: list[Word], params: Params) -> dict[str, ExplRow]:
    """Экспликация резервного режима: комнаты квартир «14/1» и помещения МОП «2501»."""
    return {**parse_apartment_explication(words, params), **parse_mop_expl_rows(words, params)}
