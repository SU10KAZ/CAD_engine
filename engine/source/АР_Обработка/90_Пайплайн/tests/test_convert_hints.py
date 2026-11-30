"""Подсказки проверяющего в преобразовании PDF -> DXF: вход, поиск пар линий, дверей и сквозной прогон worker."""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PIPELINE.parents[1]
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(SOURCE_ROOT))

import convert_hints as ch
from shapely.geometry import Polygon,box

K = 100 * 25.4 / 72  # мм на пункт при 1:100


def hints(*items, page=1):
    return {'schema': ch.SCHEMA, 'page': page, 'hints': list(items)}


def hint(ident='h1', kind='missing_wall', bbox=(0, 0, 100, 100)):
    return {'id': ident, 'type': kind, 'bbox_pt': list(bbox), 'comment': ''}


def stroke(a, b, path=1):
    return {'source_path': path, 'part': 0, 'points': [a, b], 'closed': False}


class ValidationTests(unittest.TestCase):
    def test_good_file_passes(self):
        data = hints(hint(), hint('h2', 'missing_door'))
        self.assertIs(ch.validate(data), data)

    def test_unknown_type_is_not_a_format_error(self):
        ch.validate(hints(hint(kind='missing_window')))

    def test_bad_files_raise_value_error_with_prefix(self):
        good = hints(hint())
        def mutate(fn):
            data = copy.deepcopy(good)
            fn(data)
            return data
        bad = [
            'мусор', [], None,
            mutate(lambda d: d.update(schema='x')),
            mutate(lambda d: d.update(page=0)),
            mutate(lambda d: d.update(page=True)),
            mutate(lambda d: d.update(extra=1)),
            mutate(lambda d: d.update(hints=[])),
            mutate(lambda d: d.update(hints='нет')),
            mutate(lambda d: d['hints'][0].update(bbox_pt=[1, 2, 3])),
            mutate(lambda d: d['hints'][0].update(bbox_pt=[10, 0, 5, 9])),
            mutate(lambda d: d['hints'][0].update(bbox_pt=[0, 0, float('nan'), 9])),
            mutate(lambda d: d['hints'][0].update(id='')),
            mutate(lambda d: d['hints'][0].update(type=5)),
            mutate(lambda d: d['hints'][0].update(comment=5)),
            mutate(lambda d: d['hints'].append(copy.deepcopy(d['hints'][0]))),
        ]
        for item in bad:
            with self.subTest(item=str(item)[:60]):
                with self.assertRaisesRegex(ValueError, '^' + ch.ERROR_PREFIX):
                    ch.validate(item)


class WallPairTests(unittest.TestCase):
    def lines(self, gap_mm, length_pt=100, y=50):
        gap = gap_mm / K
        return [stroke((10, y), (10 + length_pt, y), 1), stroke((10, y + gap), (10 + length_pt, y + gap), 2)]

    def test_pair_of_nominal_thickness_is_found_without_hatch(self):
        found = ch.find_wall_pairs(self.lines(200), K, box(20, 40, 60, 70), Polygon())
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['nominal_mm'], 200)
        self.assertAlmostEqual(found[0]['geometry'].area * K * K, 200 * 100 * K, delta=1)

    def test_thickness_outside_nominals_is_rejected(self):
        self.assertEqual(ch.find_wall_pairs(self.lines(150), K, box(0, 0, 200, 200), Polygon()), [])
        self.assertEqual(ch.find_wall_pairs(self.lines(400), K, box(0, 0, 200, 200), Polygon()), [])

    def test_short_pair_is_rejected(self):
        self.assertEqual(ch.find_wall_pairs(self.lines(200, length_pt=2), K, box(0, 0, 200, 200), Polygon()), [])

    def test_lines_outside_the_box_are_not_used(self):
        self.assertEqual(ch.find_wall_pairs(self.lines(200), K, box(300, 300, 400, 400), Polygon()), [])

    def test_polygon_is_not_clipped_by_the_box(self):
        found = ch.find_wall_pairs(self.lines(200), K, box(20, 40, 30, 70), Polygon())
        self.assertAlmostEqual(found[0]['geometry'].bounds[2] - found[0]['geometry'].bounds[0], 100, places=6)

    def test_already_claimed_area_is_not_duplicated(self):
        claimed = box(0, 0, 200, 200)
        self.assertEqual(ch.find_wall_pairs(self.lines(200), K, box(0, 0, 200, 200), claimed), [])

    def test_tilted_pair_is_found(self):
        angle = math.radians(30)
        ux, uy = math.cos(angle), math.sin(angle)
        gap = 100 / K
        rows = [stroke((10, 10), (10 + 80 * ux, 10 + 80 * uy), 1),
                stroke((10 - uy * gap, 10 + ux * gap), (10 - uy * gap + 80 * ux, 10 + ux * gap + 80 * uy), 2)]
        found = ch.find_wall_pairs(rows, K, box(0, 0, 200, 200), Polygon())
        self.assertEqual([q['nominal_mm'] for q in found], [100])


class BoxLimitTests(unittest.TestCase):
    def pairs(self, count, step_pt=12):
        rows = []
        gap = 100 / K
        for i in range(count):
            y = 20 + i * step_pt
            rows += [stroke((10, y), (110, y), 2 * i + 1), stroke((10, y + gap), (110, y + gap), 2 * i + 2)]
        return rows

    def run_walls(self, rows, bbox):
        data = hints(hint('a', bbox=bbox))
        state = ch.new_state(data, (0, 0, 2000, 2000))
        return ch.apply_walls(state, data, rows, K, Polygon()), state['rows'][0]

    def test_normal_box_with_one_wall_gets_a_candidate(self):
        result, row = self.run_walls(self.pairs(1), (20, 10, 60, 50))
        self.assertEqual(len(result), 1)
        self.assertEqual((row['added'], row['pending']), (1, True))

    def test_long_box_is_too_large(self):
        result, row = self.run_walls(self.pairs(1), (0, 0, 400, 20))
        self.assertEqual(result, [])
        self.assertEqual((row['status'], row['added']), ('too_large', 0))
        self.assertIn('мм', row['reason'])

    def test_large_area_with_short_sides_is_too_large(self):
        # 160 x 160 пт = 5.6 x 5.6 м: стороны допустимы, площадь 31 м2 нет
        result, row = self.run_walls(self.pairs(1), (0, 0, 160, 160))
        self.assertEqual(result, [])
        self.assertEqual(row['status'], 'too_large')

    def test_eight_candidates_are_ambiguous_and_nothing_is_added(self):
        result, row = self.run_walls(self.pairs(8), (0, 0, 50, 110))
        self.assertEqual(result, [])
        self.assertEqual((row['status'], row['added']), ('ambiguous', 0))
        self.assertIn('8', row['reason'])

    def test_six_candidates_are_still_added(self):
        result, row = self.run_walls(self.pairs(6), (0, 0, 50, 80))
        self.assertEqual((len(result), row['added']), (6, 6))

    def test_loose_thickness_tolerance_is_gone(self):
        # 120 мм от номинала 100 - это ±20 мм: раньше проходило (±25), теперь нет (±12)
        gap = 120 / K
        rows = [stroke((10, 50), (110, 50), 1), stroke((10, 50 + gap), (110, 50 + gap), 2)]
        self.assertEqual(ch.find_wall_pairs(rows, K, box(0, 0, 200, 200), Polygon()), [])

    def test_pair_shorter_than_300_mm_is_rejected(self):
        self.assertEqual(ch.find_wall_pairs(
            [stroke((10, 50), (18, 50), 1), stroke((10, 52.8), (18, 52.8), 2)], K, box(0, 0, 200, 200), Polygon()), [])


class StateTests(unittest.TestCase):
    def test_unsupported_and_out_of_view_rows(self):
        data = hints(hint('a'), hint('b', 'missing_window'), hint('c', bbox=(900, 900, 950, 950)))
        rows = ch.new_state(data, (0, 0, 500, 500))['rows']
        self.assertEqual([q['status'] for q in rows], ['no_candidate', 'unsupported', 'no_candidate'])
        self.assertEqual(rows[0]['reason'], '')
        self.assertIn('вне области', rows[2]['reason'])

    def test_empty_box_gives_no_candidate_with_reason(self):
        data = hints(hint('a', bbox=(0, 0, 50, 50)))
        state = ch.new_state(data, (0, 0, 500, 500))
        self.assertEqual(ch.apply_walls(state, data, [], K, Polygon()), [])
        self.assertEqual(state['rows'][0]['status'], 'no_candidate')
        self.assertTrue(state['rows'][0]['reason'])


class DoorTests(unittest.TestCase):
    def build_elements(self, sweep):
        import pymupdf
        import door_detector as dd
        with pymupdf.open() as doc:
            page = doc.new_page(width=300, height=300)
            r = 900 / K
            hx, hy = 100, 100
            arc = [(hx + r * math.cos(math.radians(sweep * i / 24)), hy + r * math.sin(math.radians(sweep * i / 24))) for i in range(25)]
            page.draw_polyline(arc, color=(0, 0, 0), width=.3, closePath=False)
            e = math.radians(sweep)
            ux, uy = math.cos(e), math.sin(e)
            th = 40 / K
            leaf = [(hx, hy), (hx + r * ux, hy + r * uy), (hx + r * ux - th * uy, hy + r * uy + th * ux), (hx - th * uy, hy + th * ux)]
            page.draw_polyline(leaf, color=(0, 0, 0), width=.3, closePath=True)
            drawings = page.get_drawings()
            return dd.extract_elements(page, drawings, pymupdf.Rect(page.rect), K, None), dd

    def test_door_under_the_sweep_threshold_needs_the_hint(self):
        elements, dd = self.build_elements(78)
        self.assertEqual(dd.detect(elements), [])
        data = hints(hint('d', 'missing_door', (90, 90, 140, 140)))
        state = ch.new_state(data, (0, 0, 300, 300))
        found = ch.apply_doors(state, data, elements, K, None, [], 1)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['hint_id'], 'd')
        self.assertEqual(found[0]['id'], 'DOOR_LEAF_001')

    def test_box_far_from_the_door_finds_nothing(self):
        elements, _ = self.build_elements(78)
        data = hints(hint('d', 'missing_door', (250, 250, 290, 290)))
        state = ch.new_state(data, (0, 0, 300, 300))
        self.assertEqual(ch.apply_doors(state, data, elements, K, None, [], 1), [])
        self.assertEqual(state['rows'][0]['status'], 'no_candidate')

    def test_arc_without_leaf_is_not_a_door(self):
        elements, _ = self.build_elements(78)
        arcs_only = [e for e in elements if not e.closed]
        data = hints(hint('d', 'missing_door', (90, 90, 140, 140)))
        state = ch.new_state(data, (0, 0, 300, 300))
        self.assertEqual(ch.apply_doors(state, data, arcs_only, K, None, [], 1), [])


def make_fixture(path, rotate=0, thin=False):
    import smoke
    import pymupdf
    smoke.make_pdf(path, dimensions=True, linework=True)
    with pymupdf.open(path) as doc:
        page = doc[0]
        t = 200 / K
        page.draw_line((120, 460), (400, 460), color=(0, 0, 0), width=.5)
        page.draw_line((120, 460 + t), (400, 460 + t), color=(0, 0, 0), width=.5)
        if thin:  # пара тонких линий (мебель, размеры): не стеновой класс пера
            page.draw_line((120, 520), (400, 520), color=(0, 0, 0), width=.1)
            page.draw_line((120, 520 + t), (400, 520 + t), color=(0, 0, 0), width=.1)
        r = 900 / K
        th = 40 / K
        hx, hy = 560, 370
        arc = [(hx + r * math.cos(math.radians(78 * i / 24)), hy + r * math.sin(math.radians(78 * i / 24))) for i in range(25)]
        page.draw_polyline(arc, color=(0, 0, 0), width=.3, closePath=False)
        e = math.radians(78)
        ux, uy = math.cos(e), math.sin(e)
        page.draw_polyline([(hx, hy), (hx + r * ux, hy + r * uy), (hx + r * ux - th * uy, hy + r * uy + th * ux),
                            (hx - th * uy, hy + th * ux)], color=(0, 0, 0), width=.3, closePath=True)
        if rotate:
            page.set_rotation(rotate)
        out = path.with_name('fixture.pdf')
        doc.save(out, garbage=4, deflate=True)
    out.replace(path)


def run_worker(root, name, hint_data=None, rotate=0, raw_hints=None, thin=False):
    directory = root / 'jobs' / name
    attempt = directory / 'attempt-1'
    attempt.mkdir(parents=True)
    make_fixture(directory / 'input.pdf', rotate, thin)
    job = {'id': name, 'status': 'running', 'attempt': 1, 'pages': [1],
           'operator_scales': {'1': {'mm_per_pt': K, 'calibration_id': 'cal'}}}
    if hint_data is not None:
        job['operator_convert_hints'] = hint_data
    if raw_hints is not None:
        job['operator_convert_hints'] = raw_hints
    (directory / 'job.json').write_text(json.dumps(job, ensure_ascii=False), encoding='utf-8')
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONUTF8'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['CAD_JOB_MONITOR_OPERATOR_ROOT'] = str(root)
    worker = PIPELINE / 'pdf_job_monitor' / 'worker.py'
    process = subprocess.run([sys.executable, '-B', str(worker), str(directory / 'input.pdf'), str(attempt), '1'],
                             cwd=SOURCE_ROOT, env=env, capture_output=True, text=True, encoding='utf-8', timeout=240)
    return process, attempt


def dxf_layers(attempt):
    import ezdxf
    doc = ezdxf.readfile(attempt / 'PDF_001_Вид_01' / 'План_кандидаты.dxf')
    layers = {}
    for entity in doc.modelspace():
        layers[entity.dxf.layer] = layers.get(entity.dxf.layer, 0) + 1
    return layers


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def checks(self, attempt):
        return json.loads((attempt / 'PDF_001_Вид_01' / 'Контроль.json').read_text(encoding='utf-8'))

    def test_without_hints_nothing_is_built_and_no_report_key(self):
        process, attempt = run_worker(self.root, 'plain')
        self.assertEqual(process.returncode, 0, process.stderr[-1500:])
        self.assertNotIn('hints_applied', self.checks(attempt))
        layers = dxf_layers(attempt)
        self.assertNotIn('01_КЛАДКА_200', layers)
        self.assertNotIn('operator_convert_hints', (attempt / 'Версия_движка.json').read_text(encoding='utf-8'))

    def test_hints_build_wall_and_door_and_report_them(self):
        data = hints(hint('w', 'missing_wall', (200, 450, 260, 475)),
                     hint('d', 'missing_door', (555, 365, 600, 400)),
                     hint('e', 'missing_wall', (50, 350, 100, 380)),
                     hint('u', 'missing_window', (50, 350, 100, 380)))
        process, attempt = run_worker(self.root, 'hinted', data)
        self.assertEqual(process.returncode, 0, process.stderr[-1500:])
        report = {q['id']: q for q in self.checks(attempt)['hints_applied']}
        self.assertEqual({k: (v['status'], v['added']) for k, v in report.items()},
                         {'w': ('applied', 1), 'd': ('applied', 1), 'e': ('no_candidate', 0), 'u': ('unsupported', 0)})
        layers = dxf_layers(attempt)
        # стена из подсказки (пары линий без штриховки) пишется на свой слой, не в слои толщин
        self.assertEqual(layers.get('01_КЛАДКА_ПО_ПОДСКАЗКЕ'), 1)
        self.assertNotIn('01_КЛАДКА_200', layers)
        self.assertEqual(layers.get('03_ДВЕРИ_БЛОКИ'), 1)

    def test_thin_pen_lines_are_not_taken_and_big_box_is_too_large(self):
        data = hints(hint('thin', 'missing_wall', (200, 510, 260, 535)),
                     hint('big', 'missing_wall', (100, 300, 560, 560)),
                     hint('w', 'missing_wall', (200, 450, 260, 475)))
        process, attempt = run_worker(self.root, 'thin', data, thin=True)
        self.assertEqual(process.returncode, 0, process.stderr[-1500:])
        report = {q['id']: (q['status'], q['added']) for q in self.checks(attempt)['hints_applied']}
        self.assertEqual(report, {'thin': ('no_candidate', 0), 'big': ('too_large', 0), 'w': ('applied', 1)})
        layers = dxf_layers(attempt)
        self.assertEqual(layers.get('01_КЛАДКА_ПО_ПОДСКАЗКЕ'), 1)
        self.assertNotIn('01_КЛАДКА_200', layers)

    def test_rotated_page_uses_displayed_coordinates(self):
        data = hints(hint('w', 'missing_wall', (325, 200, 350, 260)),
                     hint('raw', 'missing_wall', (200, 450, 260, 475)))
        process, attempt = run_worker(self.root, 'rotated', data, rotate=90)
        self.assertEqual(process.returncode, 0, process.stderr[-1500:])
        report = {q['id']: q['status'] for q in self.checks(attempt)['hints_applied']}
        self.assertEqual(report, {'w': 'applied', 'raw': 'no_candidate'})

    def test_garbage_hints_stop_the_job_with_input_error(self):
        process, attempt = run_worker(self.root, 'garbage', raw_hints='мусор')
        self.assertEqual(process.returncode, 1)
        events = json.loads((attempt / 'events.json').read_text(encoding='utf-8'))
        self.assertEqual(events['status'], 'error')
        self.assertTrue(events['error'].startswith(ch.ERROR_PREFIX), events['error'])
        self.assertFalse(list(attempt.rglob('*.dxf')))

    def test_hints_for_another_page_stop_the_job(self):
        process, attempt = run_worker(self.root, 'otherpage', hints(hint(), page=2))
        self.assertEqual(process.returncode, 1)
        events = json.loads((attempt / 'events.json').read_text(encoding='utf-8'))
        self.assertTrue(events['error'].startswith(ch.ERROR_PREFIX), events['error'])


if __name__ == '__main__':
    unittest.main()
