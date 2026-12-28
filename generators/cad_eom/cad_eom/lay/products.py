"""Карточки изделий для формата расчёта (`products[]` вида, ADR-0072 портала).

Ключ строится из свойств изделия, поэтому одинаковые изделия получают одну карточку. Каждая карточка
называет источник: каталог, норма, рабочая документация или допущение.
"""

from __future__ import annotations

from typing import Any

from cad_mep.errors import MepError

from .cables import Cable
from .trays import Pipe, Tray, fire_box, params

Product = dict[str, Any]

FORMS = {
    "tray_ladder": "Лоток лестничный",
    "tray_perforated": "Лоток перфорированный",
    "tray_sheet": "Лоток неперфорированный",
}
BENDS = {
    "bend_h": "Поворот горизонтальный",
    "bend_in": "Поворот вертикальный внутренний",
    "bend_out": "Поворот вертикальный наружный",
}


def _num(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def _props(**kw: str) -> list[dict[str, str]]:
    return [{"name": k.replace("_", " "), "value": v} for k, v in kw.items() if v]


def _coat(t: Tray) -> str:
    return "hdz" if "горяч" in t.coating else "s"


def tray(t: Tray, extra_source: str = "") -> Product:
    name = FORMS[t.form]
    title = f"{name} {t.w}×{t.h}×3000 мм, сталь {_num(t.t)} мм"
    coat = _coat(t)
    p: Product = {
        "key": f"{t.form}.{t.w}x{t.h}.{t.t:g}.{coat}.{t.place}",
        "form": t.form,
        "title": title,
        "material": "сталь",
        "coating": t.coating,
        "thickness_mm": t.t,
        "w_mm": t.w,
        "h_mm": t.h,
        "basis": "working_docs",
        "source": "; ".join(x for x in (t.source, extra_source) if x)[:300],
        "props": _props(
            Масса=f"{_num(t.kg_m)} кг/м",
            Назначение=params_title(t.place),
            Предел_заполнения=t.notes[0] if t.notes else "",
            Опоры=f"через {t.step} мм; {t.notes[1]}" if len(t.notes) > 1 else f"через {t.step} мм",
        ),
    }
    if t.article:
        p["article"] = t.article
        p["maker"] = "ДКС или аналог"
    if t.pitch:
        p["pitch_mm"] = t.pitch
    if t.place.startswith("corridor"):
        p["basis"] = "calc"
    return _cut(p)


def params_title(place: str) -> str:
    return next((str(r["title"]) for r in params()["rules"] if r["place"] == place), place)


def cover(t: Tray) -> Product:
    coat = _coat(t)
    art = {200: "35524", 300: "35525"}.get(t.w) if coat == "s" else None
    p: Product = {
        "key": f"cover.{t.w}.{t.t:g}.{coat}",
        "form": "cover",
        "title": f"Крышка лотка {t.w}×15×3000 мм, сталь {_num(t.t)} мм",
        "material": "сталь",
        "coating": t.coating,
        "thickness_mm": t.t,
        "w_mm": t.w,
        "h_mm": 15,
        "basis": "working_docs",
        "source": "РД: крышка на лотках стояка СПЗ и кровли, высота 15 мм",
        "props": _props(Заземление="с заземляющим контактом"),
    }
    if art:
        p["article"] = art
        p["maker"] = "ДКС или аналог"
    return p


def partition(t: Tray) -> Product:
    return {
        "key": f"partition.{t.h}.{_coat(t)}",
        "form": "partition",
        "title": f"Перегородка лотка, высота {t.h} мм, L=3000 мм",
        "material": "сталь",
        "coating": t.coating,
        "thickness_mm": 1.0,
        "h_mm": t.h,
        "article": "36510" if t.h == 100 else "36480",
        "maker": "ДКС или аналог",
        "basis": "working_docs",
        "source": "РД кабеленесущих систем: перегородка между линиями разного назначения",
        "props": [],
    }


def bend_angle(angle: int) -> int | None:
    """Угол стандартной детали; None - нужен регулируемый поворот."""
    b = params()["bends"]
    return next((int(a) for a in b["standard"] if abs(a - angle) <= b["tolerance"]), None)


def bend_title(kind: str, angle: int) -> str:
    a = bend_angle(angle)
    return f"{BENDS[kind]} {a}°" if a else f"{BENDS[kind]} регулируемый"


def joint(t: Tray, kind: str, angle: int) -> Product:
    r = params()["bend_radius"][t.form]
    return {
        "key": f"{kind}.{t.form}.{t.w}x{t.h}.{t.t:g}.{_coat(t)}.{bend_angle(angle) or 0}",
        "form": "bend",
        "title": f"{bend_title(kind, angle)} для лотка {t.w}×{t.h} мм",
        "material": "сталь",
        "coating": t.coating,
        "thickness_mm": t.t,
        "w_mm": t.w,
        "h_mm": t.h,
        "basis": "working_docs",
        "source": "РД: фасонные детали считаются поштучно в спецификации",
        "props": _props(Внутренний_радиус=f"{r} мм", К_какому_лотку=FORMS[t.form].lower()),
    }


def tee(t: Tray, other: int) -> Product:
    return {
        "key": f"tee.{t.form}.{t.w}x{t.h}.{t.t:g}.{_coat(t)}.{other}",
        "form": "tee",
        "title": f"Ответвитель Т-образный {t.w}/{t.h} — {other}/{t.h} мм",
        "material": "сталь",
        "coating": t.coating,
        "thickness_mm": t.t,
        "w_mm": t.w,
        "h_mm": t.h,
        "basis": "working_docs",
        "source": "РД: Т-образные соединения считаются поштучно в спецификации",
        "props": [],
    }


def _cable_title(c: Cable) -> str:
    text = c.title.replace(".", ",")
    if c.brand.startswith("Кабель"):
        return text
    return f"Провод {text}" if c.brand.startswith("ПуГ") else f"Кабель {text}"


def _cores(c: Cable) -> dict[str, str]:
    """Жилы: у силовых - сечение, мм²; у слаботочных в марке бывает и сечение, и диаметр жилы."""
    size = c.size.replace(".", ",")
    if "ОВ" in size or "опт" in c.brand.lower() or c.brand.startswith("ОМВ"):
        return {"Волокна": size}
    if c.brand.startswith(("ППГ", "ПуГ")):
        return {"Сечение": f"{size} мм²"}
    return {"Состав жил": size}


def cable(c: Cable) -> Product:
    key = f"cable.{c.brand}.{c.size}".lower()
    for a, b in (
        ("нг(а)", "ng"),
        ("ппг", "ppg"),
        ("пугп", "pugp"),
        ("×", "x"),
        (",", "."),
        ("(", ""),
        (")", ""),
    ):
        key = key.replace(a, b)
    key = "".join(
        ch if ch.isascii() and (ch.isalnum() or ch in "_.-") else _latin(ch) for ch in key
    )
    fire = "FRHF" in c.brand
    return {
        "key": key[:64],
        "form": "cable",
        "title": _cable_title(c),
        "material": "медь",
        "od_mm": c.od,
        "basis": "assumption" if c.assumed else "calc",
        "source": "Марка по однотипным кабелям: П её не называет; диаметр уточнить по изготовителю"
        if c.assumed
        else "Сечение — схема П; диаметр и масса — каталог завода «Цветлит», 1 кВ, ГОСТ 31996",
        "props": _props(
            **_cores(c),
            Масса=f"{_num(round(c.kg_m, 3))} кг/м",
            Огнестойкость="огнестойкий" if fire else "",
        ),
    }


_LATIN = {
    **dict(zip("абвгдезийклмнопрстуфхцъыьэ", "abvgdezijklmnoprstufhc_y_e", strict=True)),
    "ё": "e", "ж": "zh", "ч": "ch", "ш": "sh", "щ": "sch", "ю": "yu", "я": "ya", " ": "_", "/": "-",
}  # fmt: skip


def _latin(ch: str) -> str:
    return _LATIN.get(ch, "")


def pipe(p: Pipe, given: str = "", rigid: bool = False) -> Product:
    """Труба электропроводки. `given` - чем задан диаметр, если его дал проект."""
    form = "pipe_smooth" if rigid else "pipe_corrugated"
    name = "Труба ПВХ жёсткая гладкая" if rigid else "Труба ПВХ гофрированная"
    k = params()["pipes"]["k"]
    return {
        "key": f"{form}.{p.od:g}" + (".p" if given else ""),
        "form": form,
        "title": f"{name} Ø{p.od:g} мм, не распространяющая горение",
        "material": "ПВХ",
        "od_mm": p.od,
        "id_mm": p.id,
        "thickness_mm": round((p.od - p.id) / 2, 1),
        "basis": "project" if given else "working_docs",
        "source": (given or f"РД: внутренний диаметр не меньше {_num(k)} диаметра кабеля")[:300],
        "props": _props(Крепление="держателями к плите"),
    }


def clip(od: float, fire: bool, step: int) -> Product:
    return {
        "key": f"clip.{od:g}.{'m' if fire else 'p'}",
        "form": "clip",
        "title": (
            f"Держатель стальной однолапковый для трубы Ø{od:g} мм"
            if fire
            else f"Держатель с защёлкой и дюбелем для трубы Ø{od:g} мм"
        ),
        "material": "сталь оцинкованная" if fire else "пластик",
        "w_mm": od,
        "basis": "working_docs" if fire else "norm",
        "source": "РД: огнестойкая линия — металлические держатели с анкером не реже 350 мм"
        if fire
        else "СП 76.13330.2016, табл. 3: шаг крепления гофрированных труб",
        "props": _props(Шаг=f"{step} мм"),
    }


def clip_step(od: float, fire: bool) -> int:
    """Шаг держателей гофрированной трубы: огнестойкая линия - инструкция ОКЛ, прочие - СП 76."""
    p = params()["pipes"]
    if fire:
        return int(p["clip_step"])
    found = next((s for d, s in p["steps"] if od <= d), None)
    if found is None:
        raise MepError("clip_step_unknown", f"шага держателей для трубы Ø{od:g} мм в таблице нет")
    return int(found)


def hanger(w: int, rod: int) -> Product:
    """Подвес: П-профиль на двух шпильках. Длина шпильки округляется до 50 мм."""
    h = params()["hanger"]
    r = -(-rod // 50) * 50
    n = 3 if w > params()["fire_box"]["third_rod_from"] else 2
    return {
        "key": f"hanger.{w}.{r}",
        "form": "hanger",
        "title": f"Подвес на шпильках М{h['rod']}, П-профиль {w} мм",
        "material": "сталь",
        "coating": "оцинковка",
        "w_mm": w,
        "h_mm": r,
        "thickness_mm": 2.5,
        "basis": "working_docs",
        "source": h["source"],
        "props": _props(
            Состав=(
                f"П-профиль 30×20×{w} мм — 1 шт.; шпилька М{h['rod']} длиной {r} мм — {n} шт.; "
                f"анкер забивной М8 — {n} шт.; гайки {n * 2}, шайбы {n * 2}"
            ),
        ),
    }


def bracket(w: int, form: str) -> Product:
    return {
        "key": f"bracket.{w}.{form}",
        "form": "bracket",
        "title": f"Скоба настенная для вертикального лотка, планка {w} мм",
        "material": "сталь",
        "coating": "оцинковка",
        "w_mm": w,
        "basis": "working_docs",
        "source": "РД: стеновое крепление лотка, анкер забивной М8×30, не реже 1,0 м",
        "props": _props(
            Состав="планка — 1 шт.; анкер забивной М8×30 — 2 шт.; болт М8 с шайбой — 2 шт."
        ),
    }


def box(w: float, h: float, count: int = 1) -> Product:
    b = params()["fire_box"]
    ow, oh, wall = fire_box(w, h)
    area = 2 * (ow + oh - 2 * wall) / 1000 * b["layers"]
    return {
        "key": f"fire_box.{ow}x{oh}",
        "form": "fire_box",
        "title": f"Короб огнезащитный EI 180, {ow}×{oh} мм",
        "material": "плита огнестойкая, 2 слоя по 30 мм",
        "thickness_mm": wall,
        "w_mm": ow,
        "h_mm": oh,
        "basis": "working_docs",
        "source": b["source"],
        "props": _props(
            Стенка=f"{wall} мм плиты и {b['frame']} мм каркаса",
            Плита=f"{_num(round(area, 2))} м² на метр короба (два слоя)",
            Каркас="профиль 27×28×0,6 и 60×27×0,6 мм, оцинкованный",
            Подвес=f"шпильки М8, траверса 40×20×1,5 мм через {b['hanger_step']} мм"
            + ("; при ширине больше 1000 мм — третья шпилька" if ow > b["third_rod_from"] else ""),
            Внутри=f"лотков: {count}" if count > 1 else "",
        ),
    }


def busbar(title: str, w: int, h: int, source: str) -> Product:
    return {
        "key": f"busbar.{w}x{h}",
        "form": "busbar",
        "title": title[:200],
        "w_mm": w,
        "h_mm": h,
        "basis": "assumption",
        "source": source[:300],
        "props": _props(Габарит="принят: изготовителя П не называет"),
    }


def _cut(p: Product) -> Product:
    p["props"] = [{"name": q["name"][:80], "value": q["value"][:200]} for q in p["props"]]
    return p
