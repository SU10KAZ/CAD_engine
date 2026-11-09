"""Publish source-backed wall body candidates alongside the frozen stroke review."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from os.path import relpath
from pathlib import Path
import re
from urllib.parse import quote

from shapely import union_all
from shapely.geometry import box, shape

from review_panel_release import digest, read_json
from review_wall_release import bound, compressed_json


def wall_bodies(gate, review, core, frames):
    marks = {}
    for number in frames:
        issue = review['errors'][number - 1]
        if issue['status'] != 'open' or issue['error_type'] != 'missing_wall':
            raise ValueError(f'Frame {number} must refer to an open missing-wall issue')
        marks[number] = (issue['id'], box(*issue['bbox_pdf_display_pt']))

    material = union_all([
        shape(row['geometry'])
        for name in ('monolith', 'masonry', 'insulation', 'cladding', 'compound_core', 'compound_boards')
        for row in core.get(name, []) if row.get('geometry')
    ])
    records = []
    shapes = []
    for row in gate['candidates']:
        geometry = shape(row['geometry'])
        if (row['tier'] != 'architecture_unknown_native_shape' or
                row['material'] is not None or row['status'] != 'REQUIRES_REVIEW' or
                not row['source_polygon_unchanged'] or row['geometry_expanded'] or
                geometry.geom_type not in ('Polygon', 'MultiPolygon') or
                not geometry.is_valid or geometry.area <= 0 or
                geometry.intersection(material).area > 0 or
                any(geometry.intersection(prior).area > 0 for prior in shapes)):
            raise ValueError('Invalid, overlapping or classified wall body candidate')
        issue_numbers = [number for number, (_, region) in marks.items()
                         if geometry.intersection(region).area > 0]
        if not issue_numbers:
            raise ValueError('A wall body is outside the open review scope')
        records.append({
            'source_path': row['source_path'],
            'native_component_index': row['native_component_index'],
            'review_numbers': issue_numbers,
            'review_issue_ids': [marks[number][0] for number in issue_numbers],
            'geometry': row['geometry'],
            'classification': row['classification'],
            'status': 'REQUIRES_REVIEW',
            'material': None,
        })
        shapes.append(geometry)
    return records


def svg_path(geometry):
    polygons = ([geometry['coordinates']] if geometry['type'] == 'Polygon'
                else geometry['coordinates'])
    subpaths = []
    for polygon in polygons:
        for ring in polygon:
            start, *points = ring[:-1]
            subpaths.append('M' + ','.join(map(str, start)) + 'L' +
                            ' '.join(','.join(map(str, point)) for point in points) + 'Z')
    return ' '.join(subpaths)


def add_bodies(page, records, data_href):
    paths = []
    for row in records:
        frames = ','.join(map(str, row['review_numbers']))
        key = f"{row['source_path']}:{row['native_component_index']}"
        paths.append(f'<path data-wall-frames="{frames}" data-source-component="{key}" '
                     f'd="{svg_path(row["geometry"])}"><title>Тело стены из PDF · '
                     f'рамка {frames} · материал на проверке</title></path>')

    overlay = '<g id="ar-wall-source-review"'
    label = 'Стены из PDF</label>'
    control = '<p><label><input id="ar-show-wall-source-review"'
    script = '<script>document.getElementById("ar-show-wall-source-review")'
    if any(page.count(anchor) != 1 for anchor in (overlay, label, control, script)):
        raise ValueError('Unexpected structure of the published stroke review')
    body_layer = ('<g id="ar-wall-body-review" fill="#007f86" fill-opacity=".58" '
                  'fill-rule="evenodd" stroke="none">' + ''.join(paths) + '</g>')
    controls = (
        '<p><label><input id="ar-show-wall-body-review" type="checkbox" checked> '
        '<b>Тела стен из PDF</b></label> · Бирюзовым показаны заполненные области. '
        'Материал и полный контур стен требуют проверки. '
        f'<a href="{data_href}">Данные тел</a></p>'
    )
    handler = (
        '<script>document.getElementById("ar-show-wall-body-review").onchange = event => {'
        'document.getElementById("ar-wall-body-review").style.display = '
        'event.target.checked ? "" : "none";};</script>'
    )
    return (page.replace(overlay, body_layer + overlay)
            .replace(label, 'Исходные штрихи PDF</label>')
            .replace(control, controls + control)
            .replace(script, handler + script))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build(project, publication_path, comparison_path, review_path, edition):
    publication = read_json(publication_path)
    refs = publication['references']
    previous = bound(project, refs['active_view'])
    previous_manifest = read_json(bound(project, refs['wall_manifest']))
    run_pointer = bound(project, refs['run_pointer'])
    bound(project, refs['active_pointer'])
    run = read_json(run_pointer)
    if (publication['status'] != 'PUBLISHED_REQUIRES_REVIEW' or
            run['run_id'] != publication['run_id'] or
            digest(comparison_path.read_bytes()) != previous_manifest['wall_comparison_sha256']):
        raise ValueError('The comparison must belong to the currently published stroke review')

    comparison = read_json(comparison_path)
    rebase = read_json(bound(project.parent, comparison['rebase']))
    gate_ref = rebase['inputs']['source_gate']
    gate = read_json(bound(project.parent, gate_ref))
    core = compressed_json(bound(project.parent, comparison['actual32_core_comparison']))
    review = read_json(review_path)
    route = publication['active_route']
    if (digest(review_path.read_bytes()) != gate['review_sha256'] or
            review['source_sha256'] != gate['source_sha256'] or
            core['summary']['source_sha256'] != gate['source_sha256'] or
            (review['pdf_page'], review['view']) != (route['pdf'], route['view'])):
        raise ValueError('The source, published core and review must share the same binding')

    records = wall_bodies(gate, review, core, previous_manifest['open_wall_frames'])
    counts = Counter(number for row in records for number in row['review_numbers'])
    expected = {int(number): row['review_candidates']
                for number, row in comparison['open_wall_numbers'].items()}
    if counts != expected or len(records) != previous_manifest['source_components']:
        raise ValueError('The source bodies differ from the published scoped comparison')

    out = previous.parent.parent / edition
    viewer = out / previous.name
    data = out / 'Распознанные_тела_стен.json'
    manifest = out / 'Манифест.json'
    payload = {
        'schema': 'ar-source-wall-bodies-v1',
        'pdf_page': review['pdf_page'],
        'view': review['view'],
        'run_id': run['run_id'],
        'coordinate_system': review['coordinate_system'],
        'source_sha256': gate['source_sha256'],
        'source_gate_sha256': gate_ref['sha256'],
        'material_core_sha256': comparison['actual32_core_comparison']['sha256'],
        'review_sha256': gate['review_sha256'],
        'engineering_acceptance': False,
        'quantity_release_allowed': False,
        'bodies': records,
    }
    source_view = previous_manifest['views'][f"{route['pdf']}:{route['view']}"]
    original = bound(project, {'path': source_view['source'], 'sha256': source_view['source_sha256']})
    data_href = quote(Path(relpath(data, original.parent)).as_posix())
    rendered = add_bodies(previous.read_bytes().decode('utf-8'), records, data_href).encode('utf-8')
    out.mkdir()
    viewer.write_bytes(rendered)
    write_json(data, payload)
    receipt = {
        'schema': 'ar-wall-body-review-edition-v1',
        'status': 'QA_PENDING',
        'at': datetime.now(timezone.utc).isoformat(),
        'run_id': run['run_id'],
        'previous_view': refs['active_view'],
        'previous_manifest': refs['wall_manifest'],
        'previous_panel_pointer': refs['active_pointer'],
        'review_body_counts': dict(sorted(counts.items())),
        'view': {'path': viewer.relative_to(project).as_posix(), 'sha256': digest(rendered)},
        'bodies': {'path': data.relative_to(project).as_posix(), 'sha256': digest(data.read_bytes())},
    }
    write_json(manifest, receipt)
    saved_manifest = read_json(manifest)
    if (viewer.read_bytes() != rendered or read_json(data) != payload or
            saved_manifest['view'] != receipt['view'] or saved_manifest['bodies'] != receipt['bodies']):
        raise IOError('The wall body edition failed readback')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('publication', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('edition')
    options = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', options.edition):
        parser.error('Invalid edition name')
    print(build(Path(__file__).resolve().parent.parent, options.publication,
                options.comparison, options.review, options.edition).name)
