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
    """Строки экспликации: «1-1/1 Спальня 18,54»; название и площадь — правее номера в строке.

    Строка, не прочитанная по обычным допускам, читается ещё раз (`_wide_row`): таблица шире, название
    в две строки. У лоджии с двумя площадями («1,4 / 2,8») берётся вторая — полная.
    """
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
            wide = _wide_row(idw, words, params, room_re, area_re)
            if wide is not None and idw.text not in rows:
                rows[idw.text] = wide
            continue
        name = line[:-1]
        while len(name) > 1 and _SECOND_AREA.match(name[-1].text):
            name.pop()  # «Лоджия 1,4 / 2,8»: первая площадь с коэффициентом, вторая — полная
        rows[idw.text] = ExplRow(
            idw.text, " ".join(w.text for w in name), float(line[-1].text.replace(",", "."))
        )
    return rows


_SECOND_AREA = re.compile(r"^/?\s*(?:\d+,\d{1,2})?$")


def _wide_row(
    idw: Word,
    words: list[Word],
    params: Params,
    room_re: re.Pattern[str],
    area_re: re.Pattern[str],
) -> ExplRow | None:
    """Строка широкой таблицы: площадь — первое число правее номера до следующей марки строки."""
    y_tol = params.num("expl_row_y_tol_pt")
    limit = idw.pt[0] + params.num("expl_row_wide_dx_pt")
    yc = (idw.pt[1] + idw.pt[3]) / 2
    row = sorted(
        (
            w
            for w in words
            if w is not idw
            and abs((w.pt[1] + w.pt[3]) / 2 - yc) < y_tol
            and idw.pt[0] < w.pt[0] < limit
        ),
        key=lambda w: w.pt[0],
    )
    stop = next((k for k, w in enumerate(row) if room_re.match(w.text)), len(row))
    row = row[:stop]
    at = next((k for k, w in enumerate(row) if area_re.match(w.text)), None)
    if at is None or any(not _SECOND_AREA.match(w.text) for w in row[at + 1 :]):
        return None
    name = row[:at]
    if not name:  # название в две строки: номер и площадь стоят между ними
        tall = params.num("expl_row_tall_y_pt")
        name = sorted(
            (
                w
                for w in words
                if idw.pt[2] < w.pt[0] < row[at].pt[0] and abs((w.pt[1] + w.pt[3]) / 2 - yc) < tall
            ),
            key=lambda w: (round(w.pt[1]), w.pt[0]),
        )
        if not name or any(room_re.match(w.text) or area_re.match(w.text) for w in name):
            return None
    # «1,4 / 2,8»: первая площадь с коэффициентом лоджии, вторая — полная; помещение равно полной
    areas = [
        float(m.replace(",", ".")) for w in row[at:] for m in re.findall(r"\d+,\d{1,2}", w.text)
    ]
    return ExplRow(idw.text, " ".join(w.text for w in name), max(areas))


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


def _union_word(a: Word, b: Word) -> Word:
    return Word(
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


def _apt_word_label(a: Word, b: Word, num: str) -> RoomLabel:
    return RoomLabel(_union_word(a, b), f"Кв {num}", "", int(num), False)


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


def _numbered_mark_words(words: list[Word], params: Params) -> list[tuple[Word, Word, str]]:
    """Слова-марки «№1.12» (слитно или «№» + «1.12» рядом): (начало, конец, «1.12»)."""
    mark_re = re.compile(params.text("apartment_numbered_mark_regex"))
    dot_re = re.compile(params.text("apartment_dot_mark_regex"))
    max_gap = params.num("apartment_word_gap_pt")
    line_tol = params.num("expl_row_y_tol_pt")
    out: list[tuple[Word, Word, str]] = []
    for w in words:
        m = mark_re.match(w.text)
        if m:
            out.append((w, w, m.group(1)))
        elif w.text == "№":
            nxt = [
                n
                for n in words
                if n is not w
                and dot_re.match(n.text)
                and abs(_yc(n) - _yc(w)) < line_tol
                and -1.0 <= n.pt[0] - w.pt[2] < max_gap
            ]
            if nxt:
                n = min(nxt, key=lambda x: x.pt[0])
                out.append((w, n, n.text))
    return out


def numbered_mark_ids(words: list[Word], params: Params) -> set[str]:
    """Номера «1.12» всех марок «№1.12» среди слов (лист целиком или его часть)."""
    return {num for _a, _b, num in _numbered_mark_words(words, params)}


def parse_apartment_numbered_marks(words: list[Word], params: Params) -> list[RoomLabel]:
    """Метки квартир «№1.12» с необязательным типом («3К», «Ст») под номером или правее.

    Префикс «№» — сильный признак квартиры. Тип входит в рамку метки, если он найден рядом.
    """
    type_re = re.compile(params.text("apartment_type_regex"))
    max_gap = params.num("apartment_word_gap_pt")
    line_tol = params.num("expl_row_y_tol_pt")
    max_dx = params.num("apartment_type_dx_pt")
    max_dy = params.num("apartment_type_dy_pt")
    out: list[RoomLabel] = []
    for first, last, num in _numbered_mark_words(words, params):
        mark = _union_word(first, last) if first is not last else first
        cx = (mark.pt[0] + mark.pt[2]) / 2
        best: tuple[float, Word] | None = None
        for t in words:
            if t is first or t is last or not type_re.match(t.text):
                continue
            gap_right = t.pt[0] - mark.pt[2]
            below = t.pt[1] - mark.pt[3]
            if abs(_yc(t) - _yc(mark)) < line_tol and -1.0 <= gap_right < max_gap:
                dist = gap_right
            elif abs((t.pt[0] + t.pt[2]) / 2 - cx) <= max_dx and -2.0 <= below <= max_dy:
                dist = max(below, 0.0)
            else:
                continue
            if best is None or dist < best[0]:
                best = (dist, t)
        box = _union_word(mark, best[1]) if best else mark
        sec_s, k_s = num.split(".", 1)
        out.append(RoomLabel(box, f"Кв {num}", "", int(sec_s) * 100 + int(k_s), False))
    return out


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
    """Метки квартир («Квартира №14», «№1.12 3К» или «1.1» с таблицей экспликации) и МОП.

    Размерные и уклонные числа без строки в экспликации метками не становятся.
    """
    out = parse_apartment_words(plan_words, params)
    if not out and numbered_mark_ids([*plan_words, *expl_words], params):
        # «№1.12»: сильный признак; голые «N.M» на листе — площади, квартирами не считаются
        out = parse_apartment_numbered_marks(plan_words, params)
    elif not out:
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


def parse_apartment_table_heads(
    words: list[Word], params: Params, plan_ids: set[str]
) -> list[RoomLabel]:
    """Заголовки таблиц квартир «1.12» формата «№N.M»: номер марки «№N.M» листа либо ячейка таблицы.

    Площади «8.00», «42.10» устроены так же, как «N.M», но стоят в строке с названием помещения.
    Совпавшее с маркой слово — заголовок; иначе слово должно быть одиноким в строке своей таблицы
    (окно `apt_expl_row_max_dx_pt` вправо: соседние таблицы стоят на тех же строках) и стоять над
    строкой помещения «1 Прихожая…» (номер строки в столбце заголовка, ближе `apt_expl_head_dy_pt`).
    """
    dot_re = re.compile(params.text("apartment_dot_mark_regex"))
    num_re = re.compile(params.text("room_number_regex"))
    y_tol = params.num("expl_row_y_tol_pt")
    col_tol = params.num("expl_col_tol_pt")
    head_dx = params.num("apt_expl_head_dx_pt")
    head_dy = params.num("apt_expl_head_dy_pt")
    win = params.num("apt_expl_row_max_dx_pt")
    out: list[RoomLabel] = []
    for w in words:
        if not dot_re.match(w.text):
            continue
        if w.text not in plan_ids:
            alone = not any(
                o is not w
                and abs(_yc(o) - _yc(w)) < y_tol
                and w.pt[0] - col_tol <= o.pt[0] < w.pt[0] + win
                for o in words
            )
            above_row = any(
                num_re.match(n.text)
                and -col_tol <= n.pt[0] - w.pt[0] <= head_dx
                and -y_tol <= n.pt[1] - w.pt[3] <= head_dy
                for n in words
            )
            if not (alone and above_row):
                continue
        sec_s, k_s = w.text.split(".", 1)
        out.append(RoomLabel(w, f"Кв {w.text}", "", int(sec_s) * 100 + int(k_s), False))
    return out


def parse_apartment_explication(
    words: list[Word], params: Params, numbered_ids: set[str] | None = None
) -> dict[str, ExplRow]:
    """Таблица «Квартира №14» + строки «1 Кухня 19,1»: ключ «14/1».

    Строка принадлежит ближайшему заголовку выше в том же столбце; «Итого» и общие площади
    (без номера в начале строки) пропускаются. `numbered_ids` — номера марок «№N.M» листа: если
    они есть, заголовок квартиры — «N.M» отдельной ячейкой слева от номеров строк (формат
    «№1.12 3К»), а голые «N.M» в строках с названием — площади.
    """
    num_re = re.compile(params.text("room_number_regex"))
    area_re = re.compile(params.text("room_area_regex"))
    y_tol = params.num("expl_row_y_tol_pt")
    col_tol = params.num("expl_col_tol_pt")
    max_dx = params.num("apt_expl_row_max_dx_pt")
    head_dx = params.num("apt_expl_head_dx_pt")
    heads = parse_apartment_words(words, params)
    ids = numbered_ids if numbered_ids is not None else numbered_mark_ids(words, params)
    table_heads = False
    if not heads and ids:
        heads = parse_apartment_table_heads(words, params, ids)
        table_heads = True
    elif not heads:
        heads = parse_apartment_dot_marks(words, params)
    rows: dict[str, ExplRow] = {}
    for nw in words:
        if not num_re.match(nw.text):
            continue
        above = [
            h
            for h in heads
            if (
                -col_tol <= nw.pt[0] - h.word.pt[0] <= head_dx
                if table_heads
                else abs(h.word.pt[0] - nw.pt[0]) <= col_tol
            )
            and h.word.pt[3] <= nw.pt[1] + y_tol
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


def fallback_explication(
    words: list[Word], params: Params, numbered_ids: set[str] | None = None
) -> dict[str, ExplRow]:
    """Экспликация резервного режима: комнаты квартир «14/1» и помещения МОП «2501».

    `numbered_ids` — номера марок «№N.M» всего листа (марки вне рамки плана в `words` не входят).
    """
    return {
        **parse_apartment_explication(words, params, numbered_ids),
        **parse_mop_expl_rows(words, params),
    }
