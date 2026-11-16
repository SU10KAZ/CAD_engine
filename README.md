# CAD-движок PDF → DXF для Quantor

Движок распознаёт векторный план архитектурного раздела в PDF и строит DXF-кандидат. Результат
всегда требует проверки человеком. Движок запускает внешний раннер портала Quantor
(`tools/cad_engine/quantor_cad_runner.py`), код движка в портал не копируется.

## Генераторы

- `generators/cad_walls/` — конструкции (кладка, монолит, плиты, перемычки) и 3D DXF этажа по DXF вида.
- `generators/cad_mep/` — авторазметка зон (квартиры, помещения, МОП, машино-места) и трассы инженерных систем. Разрезы АР (`run_sections.py`) —
  уровни и высоты окон по размерным цепочкам, схема `cad_sections.v3` ([INTEGRATION_CONTRACT.md](INTEGRATION_CONTRACT.md), п. 13).
- `generators/cad_facades/` — фасады АР (`run_facades.py`): виды, марки осей, отметки, этажи и окна по векторам и тексту PDF,
  схема `cad_facades.v1` ([INTEGRATION_CONTRACT.md](INTEGRATION_CONTRACT.md), п. 28).

Перенесены из Quantor (`tools/cad_*`) с историей 2026-11-11 (ADR-0044 Quantor). Запуск — тем же
интерпретатором, что и движок; `cad_walls` подключает соседний `generators/cad_mep`. Потребитель пинует коммит
этого репозитория, версии генераторов и sha256 их `params/v*.json`.

## Структура

- `engine/source/` — исходники движка (`АР_Обработка/90_Пайплайн/`), синтетическая QA
  (`smoke.py`, `smoke_operator.py`, `tests/`), `MANIFEST.json` (происхождение исходников,
  `cad-engine-public-source-v1`).
- `engine/dist/` — собранные архивы `Quantor_CAD_source_<version>_<snapshot12>.zip` и
  `<имя>.json` с значениями для `pins.json` раннера.
- `engine/requirements.linux-cp312.lock.txt` — зависимости с хешами (Linux x86-64, CPython 3.12).
- `scripts/build_archive.py` — детерминированная сборка архива.
- `rules/`, `INTEGRATION_CONTRACT.md`, `QA_RUNBOOK.md`, `QA_BASELINE.json` — справка и история QA.
- `SHA256SUMS` — контрольные суммы файлов, кроме `engine/source`.

## Сборка архива

```sh
python scripts/build_archive.py [VERSION]   # по умолчанию 2026.11.09; только стандартная библиотека
sha256sum engine/dist/*.zip                 # два прогона подряд дают один sha256
```

Пути отсортированы, `ZIP_STORED`, время записей 1980-01-01, права 0644; без `__pycache__`,
`.pyc`, `.engine.lock`, `.gitignore`, `.gitattributes`. `MANIFEST.json` архива
(`quantor.cad_engine.source_handoff.v1`): `files[]` с `bytes`/`file`/`sha256`,
`source_snapshot_sha256` — sha256 канонического манифеста (только `schema` и `files`, ключи
отсортированы, компактные разделители), `version` = `<VERSION>+<snapshot12>`. В `<имя>.json` —
`archive_sha256`, `archive_entries`, `unpacked_bytes`, `manifest_sha256`,
`source_snapshot_sha256`: их переносят в `tools/cad_engine/pins.json` портала
(`max_unpacked_bytes` должен быть не меньше `unpacked_bytes`). Скрипт заодно обновляет хеши в
`engine/source/MANIFEST.json`.

## Контракт `job.json`

Раннер пишет `job.json` в каталог задания и запускает
`pdf_job_monitor/worker.py <input.pdf> <attempt_dir> <pages через запятую>` с
`CAD_JOB_MONITOR_OPERATOR_ROOT`. Страницы — `pdf_page` с 1. Необязательные поля:

- `operator_pages: true` — принимаются любые страницы PDF (1..число страниц), а не только листы
  планов из перечня intake. Без поля — прежняя проверка («Задание содержит страницы вне перечня…»).
- `operator_scales: {"<pdf_page>": {"mm_per_pt": <число > 0>, "calibration_id": "<строка>"}}` —
  масштаб листа от человека. `mm_per_pt` — реальные мм здания на 1 pt пространства страницы PDF
  (1/72 дюйма); та же величина, что `mm_per_pdf_point` движка. Масштаб оператора и есть масштаб
  вида, DXF строится в нём. Размерные цепочки считаются как раньше и только сверяются:
  `deviation = |mm_per_pt_оператора / mm_per_pt_цепочек − 1|`.

`Масштаб.json` вида при масштабе оператора:

| `status` | условие | DXF |
|---|---|---|
| `passed` | `deviation ≤ 0.01` | да |
| `needs_review` | `0.01 < deviation ≤ 0.05`, либо цепочек нет («Калибровка не подтверждена размерами») | да |
| `failed` | `deviation > 0.05` («Калибровка расходится с размерами чертежа — проверьте калибровку») | нет |

Поля: `source` (`operator_calibration` | `dimension_chains`), `operator_mm_per_pt`,
`calibration_id`, `dimension_mm_per_pt` (или `null`), `deviation` (или `null`),
`tolerances {review, reject}`, `reason`, `dimension_status` (вердикт цепочек),
`operator_scale_denominator` (информационно; надпись «М 1:…» на решение не влияет).
Пороги — `CALIBRATION_REVIEW_TOLERANCE` и `CALIBRATION_REJECT_TOLERANCE` в `scale_validation.py`.
Без `operator_scales` поведение прежнее: `source = "dimension_chains"`, `status` —
`dimension_checks_passed | needs_review | unknown`, DXF только при `dimension_checks_passed`.

## Синтетическая QA

Нужны Python 3.12 и зависимости из lock-файла; запускать в копии `engine/source` (тесты создают
временные каталоги внутри дерева). Клиентских данных нет, PDF генерируются на лету.

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python --require-hashes \
  --only-binary :all: -r engine/requirements.linux-cp312.lock.txt
cp -r engine/source /tmp/engine-qa && cd /tmp/engine-qa
python -B smoke.py              # прежний прогон: калибровка по цепочкам, только масштаб, заливки, битый PDF
python -B smoke_operator.py     # масштаб и листы оператора, заголовок «Корпус 9. Секция 3. План 14 этажа…»
python -B -m unittest discover -s "АР_Обработка/90_Пайплайн/tests" -q
```
