"""Isolated engine worker for the local PDF job monitor."""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from html import escape
from urllib.parse import quote
from pathlib import Path
from engine_version import manifest_revision

ENGINE = Path(__file__).resolve().parents[1]
QUOTA_ENV = 'CAD_JOB_MONITOR_QUOTA_RECEIPT'
OPERATOR_ENV = 'CAD_JOB_MONITOR_OPERATOR_ROOT'


def authorize_attempt(upload, attempt, pages_text):
    """Direct operator submissions use the running local monitor; automation still uses a quota receipt."""
    root = os.environ.get(OPERATOR_ENV)
    if not root:
        verify_quota()
        return
    job_folder = upload.parent
    directory = Path(root).resolve(strict=True) / 'jobs'
    job = json.loads((job_folder / 'job.json').read_text(encoding='utf-8'))
    if (job_folder.parent != directory or job['id'] != job_folder.name
            or job['status'] != 'running' or attempt.parent != job_folder
            or attempt.name != f"attempt-{job['attempt']}" or pages_text != ','.join(map(str, job['pages']))):
        raise ValueError('Локальный допуск применим только к выбранному заданию в очереди.')


def verify_quota():
    path = os.environ.get(QUOTA_ENV)
    if not path:
        raise ValueError('Для запуска нужна свежая проверка квоты Codex.')
    try:
        receipt = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        checked = datetime.fromisoformat(receipt['checked_at'])
        age = datetime.now(timezone.utc) - checked
        remaining = receipt['remaining_pct']
        allowed = (receipt['limit_id'] == 'codex' and receipt['ordinary_usage_allowed'] is True
                   and type(remaining) is int and 40 <= remaining <= 100
                   and timedelta(0) <= age <= timedelta(minutes=5))
    except (OSError, ValueError, TypeError, KeyError):
        allowed = False
    if not allowed:
        raise ValueError('Запуск требует подтверждённого остатка Codex от 40% и проверки не старше пяти минут.')


def write_events(root, event):
    from monitor_http import atomic_write
    atomic_write(root / 'events.json', event, allow_nan=False)


def view_events(jobs):
    return [
        {'page': job['pdf_page'], 'view': job['view'], 'status': job['status'],
         'stage': job.get('current_stage', ''), 'ready': job.get('final_report_ready', False), 'stages': [
             {k: step[k] for k in ('key', 'title', 'status', 'elapsed_seconds', 'detail',
                                    'completed_items', 'total_items') if k in step}
             for step in job.get('stages', [])]}
        for job in jobs
    ]


def available_artifacts(root, jobs):
    files = []
    for job in jobs:
        if not job.get('folder'):
            continue
        prefix = f"PDF {job['pdf_page']}/{job['view']}"
        scope = [
            ('Масштаб.json', 'проверка масштаба'),
        ]
        if job['status'] != 'error' and job.get('final_report_ready'):
            scope += [('План_кандидаты.dxf', 'DXF'), ('Контроль_CAD.json', 'проверка DXF')]
        for name, label in scope:
            path = (root / job['folder'] / name).resolve()
            if path.is_relative_to(root) and path.is_file():
                files.append({'path': path.relative_to(root).as_posix(), 'label': f'{prefix} · {label}'})
    return files


def write_attempt_report(root, views):
    rows = []
    for view in views:
        page, number = view['page'], view['view']
        folder = root / f'PDF_{page:03}_Вид_{number:02}'
        report = next((folder / name for name in ('Проверка_ошибок.html', 'Проверка.html')
                       if (folder / name).is_file()), None)
        status = escape(view['stage'] or view['status'])
        if report is not None:
            link = quote(report.relative_to(root).as_posix())
            status = f'<a href="{link}">{status}</a>'
        rows.append(f'<li>PDF {page}/{number} · {status}</li>')
    body = ('<!doctype html><html lang="ru"><meta charset="utf-8">'
            '<title>Результаты локального задания PDF</title>'
            '<h1>Результаты локального задания PDF</h1>'
            '<p>Результат требует проверки.</p><ul>' + ''.join(rows) + '</ul></html>')
    (root / 'Проверка_переноса.html').write_text(body, encoding='utf-8')


def read_operator_scales(job):
    """Optional job.json field: {"<pdf_page from 1>": {"mm_per_pt": float > 0, "calibration_id": str}}.

    mm_per_pt is real building millimetres per PDF user-space point, the same unit as mm_per_pdf_point.
    """
    raw = job.get('operator_scales')
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError('Калибровка масштаба: operator_scales должен быть объектом.')
    result = {}
    for key, row in raw.items():
        if not (isinstance(key, str) and key.isascii() and key.isdigit() and int(key) >= 1):
            raise ValueError('Калибровка масштаба: ключ operator_scales — номер страницы PDF с 1.')
        value = row.get('mm_per_pt') if isinstance(row, dict) else None
        ident = row.get('calibration_id') if isinstance(row, dict) else None
        if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                or not isinstance(ident, str) or not 0 < len(ident) <= 200):
            raise ValueError('Калибровка масштаба: нужны mm_per_pt > 0 и calibration_id.')
        result[int(key)] = {'mm_per_pt': float(value), 'calibration_id': ident}
    return result


def read_operator_style_profile(job):
    """Optional job.json field operator_style_profile: a cad_engine.style_profile.v1 object; None when absent."""
    raw = job.get('operator_style_profile')
    if raw is None:
        return None
    import material_profiles
    material_profiles.validate_operator_profile(raw)
    return raw


def read_operator_convert_hints(job):
    """Optional job.json field operator_convert_hints: a quantor.cad_convert_hints.v1 object; None when absent."""
    raw = job.get('operator_convert_hints')
    if raw is None:
        return None
    import convert_hints
    return convert_hints.validate(raw)


def page_records(inventory, pages, operator_pages):
    """Records for run_view. Operator-chosen pages may be any page of the PDF, not only plan sheets."""
    listed = {r['pdf_page']: r for r in inventory['pages']}
    if not operator_pages:
        eligible = {n: r for n, r in listed.items() if r['selected']}
        if not pages or len(set(pages)) != len(pages) or not set(pages) <= eligible.keys():
            raise ValueError('Задание содержит страницы вне перечня плановых листов этого PDF.')
        return eligible
    if not pages or len(set(pages)) != len(pages) or not all(1 <= n <= inventory['page_count'] for n in pages):
        raise ValueError('Задание содержит страницы вне документа.')
    return {n: {'pdf_page': n, 'title': '', 'kind': 'unknown', 'selected': False, 'scale_labels': [],
                **listed.get(n, {})} for n in pages}


def run_attempt(upload, attempt, pages_text):
    authorize_attempt(upload, attempt, pages_text)
    sys.path.insert(0, str(ENGINE))
    import architecture_transfer as transfer
    import pipeline

    baseline = json.loads((transfer.BASE / 'Контрольная_версия.json').read_text(encoding='utf-8'))
    from document_inventory import document_inventory
    source_sha = pipeline.digest(upload)
    manifest = upload.parent / 'inventory.json'
    inventory = (json.loads(manifest.read_bytes()) if manifest.is_file()
                 else document_inventory(upload, source_sha))
    if inventory['source_sha256'] != source_sha or inventory['schema'] != 'local-pdf-inventory-v1':
        raise ValueError('Перечень листов не соответствует SHA256 загруженного PDF.')
    pages = [int(v) for v in pages_text.split(',')]
    job = json.loads((upload.parent / 'job.json').read_bytes())
    operator_pages = job.get('operator_pages')
    if operator_pages is not None and type(operator_pages) is not bool:
        raise ValueError('Задание содержит неверное поле operator_pages.')
    eligible = page_records(inventory, pages, operator_pages is True)
    operator_scales = read_operator_scales(job)
    style_profile = read_operator_style_profile(job)
    convert_hints = read_operator_convert_hints(job)
    if convert_hints is not None and convert_hints['page'] not in pages:
        raise ValueError('Подсказки преобразования: страница подсказок не входит в задание.')
    pipeline.write_json(attempt / 'Перечень_листов.json', inventory)

    protected_before = transfer.protected_checks(baseline)
    engine = transfer.engine_manifest()
    expected = job.get('revision')
    if expected is not None and expected != manifest_revision(engine):
        raise ValueError('Версия движка изменилась после постановки в очередь. Повторите обработку.')
    pipeline.write_json(attempt / 'Версия_движка.json', engine)
    run = {'schema': 'local-pdf-monitor-run-v1', 'run_id': attempt.parent.name + '-' + attempt.name,
           'source_sha256': source_sha, 'baseline_version': baseline['version'],
           'engine_manifest_sha256': transfer.fingerprint(engine), 'jobs': [],
           'require_dimension_verified_scale': True, 'require_nonempty_dxf': True,
           'quantity_release_allowed': False}
    if operator_scales:
        run['operator_scales'] = {n: operator_scales[n] for n in pages if n in operator_scales}
    if style_profile is not None:
        import material_profiles
        run['operator_style_profile'] = material_profiles.operator_profile_info(style_profile)
    if convert_hints is not None:
        run['operator_convert_hints'] = convert_hints
    review_scopes = json.loads(Path(__file__).with_name('upload_review_scopes.json').read_bytes())
    run['upload_review_scopes'] = review_scopes.get(source_sha, {})
    scale_scope = run['upload_review_scopes'].get('scale_controls')
    if scale_scope:
        from scale_validation import load_approved_exclusion
        run['upload_scale_exclusion'] = load_approved_exclusion(pipeline.ROOT, scale_scope, source_sha)
    pipeline.source = lambda: upload

    def publish_stage(current, root):
        views = view_events(current['jobs'])
        stage = views[-1]['stage'] if views else 'Исходный PDF и реестр сверены по SHA256'
        write_events(root, {'stage': stage, 'status': 'running', 'source_sha256': source_sha,
                            'views': views, 'artifacts': []})

    transfer.save_run = publish_stage
    publish_stage(run, attempt)
    import material_profiles
    if style_profile is not None:
        material_profiles.set_operator_profile(style_profile)
    try:
        with pipeline.fitz.open(upload) as pdf:
            if len(pdf) != inventory['page_count']:
                raise ValueError('Число страниц PDF отличается от перечня листов.')
            for n in pages:
                record = eligible[n]
                try:
                    page = pdf[n - 1]
                    drawings = page.get_drawings()
                    if not drawings:
                        raise ValueError('На странице нет векторной графики для распознавания.')
                    regions = transfer.locate_regions(page, drawings, split='антресоли' in record['title'].lower())
                    if not regions:
                        raise ValueError('Не выделена область плана.')
                    for view, region in enumerate(regions, 1):
                        transfer.run_view(page, drawings, record, region, view, run, attempt)
                except Exception as error:
                    import traceback
                    traceback.print_exc()
                    expected = ('На странице нет векторной графики', 'Не выделена область плана')
                    message = str(error) if isinstance(error, ValueError) and str(error).startswith(expected) else 'Ошибка обработки листа'
                    run['jobs'].append({'pdf_page': n, 'view': 0, 'status': 'error',
                                        'current_stage': message, 'stages': []})
                    publish_stage(run, attempt)

    finally:
        material_profiles.clear_operator_profile()

    if transfer.engine_manifest() != engine or transfer.protected_checks(baseline) != protected_before:
        raise RuntimeError('Контроль версии движка или защищённой базы не пройден.')
    if pipeline.digest(upload) != source_sha:
        raise RuntimeError('Исходный PDF изменился во время обработки.')
    artifacts = available_artifacts(attempt, run['jobs'])
    errors = sum(job['status'] == 'error' for job in run['jobs'])
    event = {'status': 'needs_review' if artifacts else 'error',
             'stage': 'Требуется проверка результатов' if artifacts else 'Нет пригодных результатов',
             'source_sha256': source_sha, 'views': view_events(run['jobs']), 'artifacts': artifacts}
    scale_held = any(v['status'] == 'needs_review' and
                     any(s.get('key') == 'scale' and s['status'] == 'needs_review' for s in v['stages'])
                     for v in event['views'])
    if scale_held and not errors and not any(item['path'].endswith('.dxf') for item in artifacts):
        event['stage'] = 'Нужна проверка масштаба · DXF не создан'
        rejected = [j['scale_reason'] for j in run['jobs'] if j.get('scale_status') == 'failed']
        if rejected:
            event['stage'] = rejected[0] + ' · DXF не создан'
    if errors:
        error_stages = [j['current_stage'] for j in run['jobs'] if j['status'] == 'error']
        event['error'] = f'Видов с ошибкой: {errors}. {error_stages[0]}'
    if not artifacts and not errors:
        event['error'] = 'Движок завершился без доступных файлов.'
    write_attempt_report(attempt, event['views'])
    write_events(attempt, event)
    return 0 if artifacts else 1


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: worker.py INPUT_PDF ATTEMPT_DIR PAGES_CSV')
    source = Path(sys.argv[1]).resolve(strict=True)
    output = Path(sys.argv[2]).resolve(strict=True)
    if not source.is_file() or not output.is_dir() or source.parent != output.parent or source.name != 'input.pdf':
        raise SystemExit('Неверная изоляция входа и выходной папки.')
    try:
        authorize_attempt(source, output, sys.argv[3])
        from monitor_http import RootLock
        lock = RootLock(ENGINE / 'pdf_job_monitor', '.engine.lock')
        try:
            exit_code = run_attempt(source, output, sys.argv[3])
        finally:
            lock.close()
    except Exception as error:
        import traceback
        traceback.print_exc()
        previous = output / 'events.json'
        views = json.loads(previous.read_bytes()).get('views', []) if previous.is_file() else []
        safe_error = str(error) if type(error) is ValueError and str(error).startswith(
            ('Для запуска', 'Запуск требует', 'Перечень листов', 'Задание содержит', 'Число страниц',
             'Локальный допуск', 'Версия движка изменилась', 'Калибровка масштаба', 'Подсказки преобразования')) else 'Обработка прервана. Проверьте журнал задания.'
        write_events(output, {'status': 'error', 'stage': 'Задание остановлено', 'error': safe_error,
                              'views': views, 'artifacts': []})
        exit_code = 1
    raise SystemExit(exit_code)
