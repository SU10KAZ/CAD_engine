"""Build a separate review-panel edition from the published, frozen reports."""

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

from review_user_state import initial_numbers, load_review_seeds, status_updates


CONFIG = re.compile(r'(<script>\s*window\.AR_ERROR_REVIEW\s*=\s*)(.*?)(;</script>)', re.S)
STYLE = re.compile(r'(<link rel="stylesheet" href=")Отметки_ошибок\.css(?:\?[^"]*)?(">)')
SCRIPT = re.compile(r'(<script src=")Отметки_ошибок\.js(?:\?[^"]*)?("></script>)')
ASSETS = ('Отметки_ошибок.css', 'Отметки_ошибок.js')
CHARSET = '<meta charset="utf-8">'
RETURN_ORIGINAL = 'new URL(projectRoot,location.href)'
RETURN_WITH_BASE = 'new URL(projectRoot,document.baseURI)'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def relative_url(target, start):
    return quote(Path(os.path.relpath(target, start)).as_posix(), safe='/')


def replace_once(pattern, replacement, text):
    changed, count = pattern.subn(replacement, text)
    if count != 1:
        raise ValueError(f'Expected exactly one {pattern.pattern[:45]} tag, found {count}')
    return changed


def with_panel(raw, source, target, groups, assets):
    text = raw.decode('utf-8')
    if (text.count(CHARSET) != 1 or re.search(r'<base\b', text, re.I) or
            text.count(RETURN_ORIGINAL) != 1):
        raise ValueError(f'Unexpected report layout: {source.name}')
    base = f'<base href="{html.escape(relative_url(source.parent, target.parent))}/">'
    config = {}

    def add_decisions(match):
        config.update(json.loads(match[2]))
        matching = [
            group for group in groups
            if all(group[key] == config[key] for key in ('source_sha256', 'pdf_page', 'view'))
            and group.get('user_review_revision', {}).get('export_sha256')
            == config.get('initial_user_review', {}).get('export_sha256')
        ]
        updates = {
            row['record_sha256']: row for row in config.get('initial_user_status_updates', [])
        }
        for group in matching:
            updates.update({row['record_sha256']: row for row in status_updates(group)})
        if not updates:
            return match[0]
        config['initial_user_status_updates'] = list(updates.values())
        numbers = initial_numbers(config['initial_errors'], updates.values())
        if numbers:
            config['initial_issue_numbers'] = numbers
        encoded = json.dumps(config, ensure_ascii=False).replace('</', '<\\/')
        return match[1] + encoded + match[3]

    result = replace_once(CONFIG, add_decisions, text)
    result = result.replace(CHARSET, CHARSET + base, 1)
    result = result.replace(RETURN_ORIGINAL, RETURN_WITH_BASE, 1)
    for pattern, name in zip((STYLE, SCRIPT), ASSETS):
        url = relative_url(target.parent / name, source.parent) + '?v=' + assets[name][:16]
        result = replace_once(pattern, lambda m: m[1] + url + m[2], result)
    return result.encode('utf-8'), config


def build(project, edition):
    pointer = project / '16_Все_планы/Последний_прогон.json'
    pointer_bytes = pointer.read_bytes()
    run = json.loads(pointer_bytes)
    if (run['status'] not in ('completed', 'completed_requires_review')
            or run.get('publication_status') == 'QA_PENDING'):
        raise ValueError('The run is not published')
    run_id = run['run_id']
    tools = project / 'Инструменты_проверки'
    out = tools / 'Версии_панели' / edition
    if out.exists():
        raise FileExistsError(out)
    groups = load_review_seeds(project / '90_Пайплайн/review_issue_seeds.json')
    asset_bytes = {name: (tools / name).read_bytes() for name in ASSETS}
    asset_shas = {name: digest(data) for name, data in asset_bytes.items()}
    files = dict(asset_bytes)
    views = {}
    for job in run['jobs']:
        target = job.get('review_target') or {}
        if (target.get('review_ready') is not True or target.get('previous_completed')
                or target.get('review_run_id') != run_id):
            continue
        source = (project / target['project_relative_path']).resolve()
        expected = ((project / run['report']).parent / job['error_review_report']).resolve()
        if source != expected or not source.is_relative_to(project):
            raise ValueError('The review target does not match its published report')
        pdf, view = job['pdf_page'], job['view']
        name = f'PDF_{pdf:03}_Вид_{view:02}.html'
        if name in files:
            raise ValueError(f'Duplicate view {pdf}:{view}')
        raw = source.read_bytes()
        data, config = with_panel(raw, source, out / name, groups, asset_shas)
        if (config['pdf_page'], config['view'], config['dataset_id']) != (
                pdf, view, target['dataset_id']):
            raise ValueError(f'Viewer identity mismatch for {pdf}:{view}')
        files[name] = data
        views[f'{pdf}:{view}'] = {
            'source': source.relative_to(project).as_posix(),
            'source_sha256': digest(raw),
            'panel': (out / name).relative_to(project).as_posix(),
            'panel_sha256': digest(data),
            'direct_user_numbers': sorted(
                row['review_number'] for row in config.get('initial_user_status_updates', [])
                if 'review_number' in row
            ),
        }
    if not views:
        raise ValueError('No published reviews to update')
    if pointer.read_bytes() != pointer_bytes:
        raise RuntimeError('The published run changed while building the review edition')
    manifest = {
        'schema': 'ar-review-panel-edition-v1',
        'at': datetime.now(timezone.utc).isoformat(),
        'run_id': run_id,
        'run_pointer_sha256': digest(pointer_bytes),
        'asset_sha256': asset_shas,
        'views': views,
    }
    files['Манифест.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode()
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    for name, data in files.items():
        if (out / name).read_bytes() != data:
            raise IOError(f'Cannot verify {name}')
    return out, manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('edition', help='Unique directory name for the review edition')
    options = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', options.edition):
        parser.error('Invalid edition name')
    folder, result = build(Path(__file__).resolve().parent.parent, options.edition)
    print(f'{result["run_id"]}: {len(result["views"])} views, {folder.name}')
