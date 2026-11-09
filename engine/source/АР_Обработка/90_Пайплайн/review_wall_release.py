"""Render a verified wall source layer over one published review-panel view."""

import argparse
from datetime import datetime, timezone
import gzip
import html
import json
from pathlib import Path
import re
import sys

from review_panel_release import digest, read_json
from review_user_state import effective_errors, load_review_seeds


def bound(project_root, ref):
    path = (project_root / ref['path']).resolve()
    if not path.is_relative_to(project_root) or digest(path.read_bytes()) != ref['sha256']:
        raise ValueError('SHA mismatch or path outside the project: ' + ref['path'])
    return path


def compressed_json(path):
    with gzip.open(path, 'rt', encoding='utf-8') as file:
        return json.load(file)


def compose_layer(project, rebase, comparison, pdf, view):
    from source_architectural_review import CANDIDATES, REFERENCES, digest_value, open_review_scope, reconcile

    workspace = project.parent
    for name, ref in rebase['runtime'].items():
        staged = bound(workspace, ref)
        installed = project / '90_Пайплайн' / name
        if digest(installed.read_bytes()) != digest(staged.read_bytes()):
            raise ValueError(f'Installed wall runtime differs from the checked version: {name}')

    gate = read_json(bound(workspace, rebase['inputs']['source_gate']))
    native = compressed_json(bound(workspace, rebase['inputs']['cached_source']))
    if gate['source_sha256'] != native['source_sha256'] or not native['no_saved_geometry_CAD_pilot_raster_input']:
        raise ValueError('Wall candidates must be bound to the independent source extraction')
    groups = load_review_seeds(project / '90_Пайплайн/review_issue_seeds.json')
    group, = [
        group for group in groups
        if (group['source_sha256'], group['pdf_page'], group['view']) == (gate['source_sha256'], pdf, view)
        and group.get('user_review_revision', {}).get('export_sha256') == gate['review_sha256']
    ]
    issues = effective_errors(group)
    numbers = {row['id']: number for number, row in enumerate(issues, 1)}
    selected = open_review_scope([
        {**row, 'evidence_variant': 'native_filled_body', 'native_geometry': row['geometry']}
        for row in gate['candidates']
    ], issues)

    core = compressed_json(bound(workspace, comparison['actual32_core_comparison']))
    if core['summary']['source_sha256'] != gate['source_sha256'] or core.get(CANDIDATES) or core.get(REFERENCES):
        raise ValueError('The published comparison scene does not match the wall source scope')
    layers = reconcile(selected, {'source_only_detection': True, 'reused_unchanged_certified_source_gate': True},
                       core, native['strokes'], pdf_page=pdf, source_sha256=gate['source_sha256'])
    if digest_value(layers) != comparison['wall_layer_sha256']:
        raise ValueError('The published source layer differs from the comparison')
    return layers[CANDIDATES], numbers


def wall_markup(page, candidates, numbers):
    title = 'Стены из PDF'
    polylines = []
    frames = set()
    for row in candidates:
        issue_numbers = sorted(numbers[issue] for issue in row['open_review_issue_ids'])
        frames.update(issue_numbers)
        label = 'Рамки ' + ', '.join(map(str, issue_numbers))
        for ink in row['display_native_ink']:
            points = ' '.join(f'{x:.8f},{y:.8f}' for x, y in ink['points'])
            polylines.append(f'<polyline vector-effect="non-scaling-stroke" points="{points}">'
                             f'<title>{html.escape(label)}</title></polyline>')

    opening, = re.finditer(r'<svg\b[^>]*\bid="drawing"[^>]*>', page, re.I)
    close = page.index('</svg>', opening.end())
    if '<svg' in page[opening.end():close].lower() or 'id="ar-wall-source-review"' in page:
        raise ValueError('Unexpected drawing structure')
    ink = ('<g id="ar-wall-source-review" fill="none" stroke="#8452a3" '
           'stroke-width="1.5">' + ''.join(polylines) + '</g>')
    frame_text = ', '.join(map(str, sorted(frames)))
    controls = (
        '<p><label><input id="ar-show-wall-source-review" type="checkbox" checked> '
        f'{title}</label> · Рамки № {frame_text}. Материал требует проверки.</p>'
    )
    script = (
        '<script>document.getElementById("ar-show-wall-source-review").onchange = event => {'
        'document.getElementById("ar-wall-source-review").style.display = '
        'event.target.checked ? "" : "none";};</script>'
    )
    rendered = (page[:opening.start()] + controls + page[opening.start():close] + ink +
                page[close:close + 6] + script + page[close + 6:])
    return rendered, len(polylines), sorted(frames)


def build(project, panel_manifest, comparison_path, edition, pdf, view):
    workspace = project.parent
    panel = read_json(panel_manifest)
    comparison = read_json(comparison_path)
    rebase = read_json(bound(workspace, comparison['rebase']))
    pointer = bound(workspace, comparison['current_run_pointer'])
    if (read_json(pointer)['run_id'] != panel['run_id'] or
            comparison['status'] != 'PASS_SCOPED_RECONCILIATION_QA_PENDING' or
            rebase['status'] != 'PASS_SCOPED_REBASE_ONLY'):
        raise ValueError('A verified panel base and wall comparison are required')
    key = f'{pdf}:{view}'
    entry = panel['views'][key]
    page = project / entry['panel']
    original = project / entry['source']
    if (digest(page.read_bytes()) != entry['panel_sha256'] or
            digest(original.read_bytes()) != entry['source_sha256']):
        raise ValueError('The checked review page changed')
    candidates, numbers = compose_layer(project, rebase, comparison, pdf, view)
    rendered, intervals, frames = wall_markup(page.read_bytes().decode('utf-8'), candidates, numbers)
    expected = {int(frame) for frame in comparison['open_wall_numbers']}
    if set(frames) != expected:
        raise ValueError('The wall layer is missing open review frames')
    out = panel_manifest.parent.parent / edition
    target = out / page.name
    data = rendered.encode('utf-8')
    result = {
        'schema': 'ar-review-wall-edition-v1',
        'status': 'QA_PENDING',
        'at': datetime.now(timezone.utc).isoformat(),
        'run_id': panel['run_id'],
        'base_panel_manifest_sha256': digest(panel_manifest.read_bytes()),
        'wall_comparison_sha256': digest(comparison_path.read_bytes()),
        'wall_layer_sha256': comparison['wall_layer_sha256'],
        'open_wall_frames': frames,
        'source_components': len(candidates),
        'visible_intervals': intervals,
        'views': {key: {**entry, 'panel': target.relative_to(project).as_posix(),
                        'panel_sha256': digest(data)}},
    }
    out.mkdir()
    target.write_bytes(data)
    manifest = out / 'Манифест.json'
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if target.read_bytes() != data or read_json(manifest) != result:
        raise IOError('The wall review edition failed readback')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel_manifest', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('edition')
    parser.add_argument('--pdf', type=int, required=True)
    parser.add_argument('--view', type=int, required=True)
    options = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', options.edition):
        parser.error('Invalid edition name')
    project = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project.parent / '_work/.deps'))
    manifest = build(project, options.panel_manifest.resolve(), options.comparison.resolve(),
                     options.edition, options.pdf, options.view)
    print(f'{manifest["source_components"]} wall candidates, {manifest["visible_intervals"]} source intervals')
