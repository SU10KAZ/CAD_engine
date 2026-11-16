# CLAUDE.md — CAD_engine

Встраиваемый CAD-движок: векторный PDF архитектурного раздела → DXF и JSON-кандидаты (конструкции, зоны,
трассы инженерных систем). Отдельный продукт: не знает, кто его вызывает. Первый потребитель — портал
Quantor (`github.com/baldmaxim/Quantor`, ADR-0044 там же), но движок не зависит от него ни в коде, ни в данных.

## Состав

- `engine/` — преобразование PDF → DXF (`АР_Обработка/90_Пайплайн/`), сборка архива `scripts/build_archive.py`.
- `generators/cad_walls/` — конструкции: кладка, монолит, плиты, перемычки, 3D DXF этажа (`run_walls.py`,
  `run_floor3d_dxf.py`). Использует `generators/cad_mep` (`cad_mep.elevations`) — каталоги лежат рядом.
- `generators/cad_mep/` — авторазметка зон (квартиры, помещения, МОП, машино-места; `run_zones.py`) и трассы
  инженерных систем (`run_mep.py`).
- `generators/cad_facades/` — фасады АР по векторам и тексту PDF: виды, марки осей, отметки, этажи, окна
  (`run_facades.py`, схема `cad_facades.v1`). Самостоятелен, других генераторов не подключает.
- `engine/requirements.linux-cp312.lock.txt` — единое окружение для всех частей (Python 3.12).

## Правила

- Никаких импортов, путей, настроек, БД и API потребителя. Вход — файлы (PDF, DXF, params JSON), выход —
  файлы (DXF, JSON). Вызов — CLI отдельным процессом.
- Контракт выхода версионируется: `GENERATOR_VERSION` в `*/version.py` и `schema` в JSON. Любое изменение
  результата при тех же входах — новая версия генератора. Параметры — `params/v*.json`, их sha256 пинует
  потребитель.
- Модель не выдаёт физических величин: длины и площади — только геометрия DXF и масштаб из калибровки.
- Тесты — синтетика в `generators/*/tests/` и `engine/source/…/tests/`. Клиентские чертежи, ВОР, данные
  объектов в git не попадают.
- Все доработки движка коммитятся и пушатся сюда (remote `origin`, ветка `main`). Потребитель обновляет
  только свой пин (в Quantor — `tools/cad_engine/pin_engine.py` и коммит `pins.json` там).
- Коммиты на русском, кратко. В индекс — только свои файлы поимённо.

## Проверка

```bash
cd generators/cad_mep && <python движка> -m pytest -q
cd generators/cad_walls && <python движка> -m pytest -q
cd generators/cad_facades && <python движка> -m pytest -q
```
