import json
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))

import material_profiles as mp
import style_samples as ss

W, H = 600, 400
SCALE = 35.28
GRAY_BLACK = (0, 0, 0)


def bezier_mid(p1, p2, p3, p4):
    return tuple(.125 * a + .375 * b + .375 * c + .125 * d for a, b, c, d in zip(p1, p2, p3, p4))


DOOR = ((100, 300), (100, 280), (120, 260), (140, 260))
THICK_DOOR = ((300, 380), (300, 360), (320, 340), (340, 340))


def build_pdf(path, rotate=0):
    document = fitz.open()
    page = document.new_page(width=W, height=H)

    def rect(r, fill):
        page.draw_rect(fitz.Rect(*r), color=None, fill=fill)
    rect((50, 50, 150, 100), (.42, .42, .42))      # monolith
    rect((50, 150, 150, 200), (.42, .42, .42))     # second monolith
    rect((200, 50, 250, 100), (.754, .754, .754))  # shaft
    rect((300, 50, 350, 100), (1, 0, 0))           # coloured fill
    rect((300, 150, 340, 190), (.6, .6, .6))       # unclassified gray fill
    rect((450, 150, 500, 200), (.43, .43, .43))    # gray close to the monolith one
    for step in range(5):                          # masonry hatch
        x = 400 + step * 4
        page.draw_line((x, 50), (x, 70), color=(.5, .5, .5), width=.3)
    page.draw_bezier(*[fitz.Point(*p) for p in DOOR], color=GRAY_BLACK, width=.25)
    page.draw_bezier(*[fitz.Point(*p) for p in THICK_DOOR], color=GRAY_BLACK, width=.6)
    if rotate:
        page.set_rotation(rotate)
    document.save(str(path))
    document.close()
    return path


def displayed(path, x, y):
    """Source point -> normalized displayed coordinates, computed independently of the module."""
    with fitz.open(str(path)) as document:
        page = document[0]
        point = fitz.Point(x, y) * page.rotation_matrix
        return round(point.x / page.rect.width, 6), round(point.y / page.rect.height, 6)


def sample(name, x, y, negative=False):
    return {'class': name, 'x': x / W, 'y': y / H, 'negative': negative}


def samples_doc(items, **extra):
    return {'schema': ss.SAMPLES_SCHEMA, 'page_index': 0, 'profile_id': 'tom-1', 'profile_version': 1,
            'samples': items, **extra}


class StyleSamplesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.pdf = build_pdf(self.dir / 'sheet.pdf')

    def run_samples(self, items, base=None, **extra):
        return ss.run(str(self.pdf), samples_doc(items, **extra), base)

    def test_every_class_signature_and_valid_profile(self):
        door = bezier_mid(*DOOR)
        style, preview = self.run_samples([
            sample('monolith', 100, 75), sample('shaft', 225, 75), sample('masonry', 410, 60), sample('door', *door)],
            mm_per_pt=SCALE)
        body = style['profile']
        self.assertEqual(body['monolith_fill_gray'], [.42])
        self.assertEqual(body['shaft_fill_gray'], [.754])
        self.assertEqual(body['masonry_hatch_gray'], [.5])
        self.assertEqual(body['door_pen_max_width'], .3)
        self.assertEqual(style['schema'], mp.STYLE_SCHEMA)
        self.assertEqual(mp.validate_operator_profile(style)['id'], 'operator:tom-1@v1')
        self.assertEqual(preview['schema'], ss.PREVIEW_SCHEMA)
        self.assertEqual(preview['rejected_samples'], [])
        self.assertEqual(preview['warnings'], [])

    def test_preview_numbers(self):
        door = bezier_mid(*DOOR)
        _, preview = self.run_samples([
            sample('monolith', 100, 75), sample('shaft', 225, 75), sample('masonry', 410, 60), sample('door', *door)],
            mm_per_pt=SCALE)
        classes = preview['classes']
        self.assertEqual(classes['monolith']['fills'], 3)  # .43 is within the engine tolerance of .42
        self.assertAlmostEqual(classes['monolith']['area_pt2'], 12500)
        self.assertAlmostEqual(classes['monolith']['area_m2'], 12500 * SCALE * SCALE / 1e6, places=3)
        self.assertEqual(classes['shaft']['fills'], 1)
        self.assertAlmostEqual(classes['shaft']['area_pt2'], 2500)
        self.assertEqual(classes['masonry']['hatch_segments'], 5)
        self.assertEqual(classes['door']['candidates_not_doors'], 1)
        # gray fills: .42 x2 (10000) + .754 (2500) + .6 (1600) + .43 (2500); classified: 12500 + 2500 (.43 is within tolerance)
        self.assertAlmostEqual(preview['unclassified_fill_share'], round(1600 / 16600, 4))

    def test_area_is_null_without_scale(self):
        _, preview = self.run_samples([sample('monolith', 100, 75)])
        self.assertIsNone(preview['classes']['monolith']['area_m2'])
        self.assertIsNone(preview['mm_per_pt'])

    def test_rotated_page_uses_displayed_normalized_coordinates(self):
        rotated = build_pdf(self.dir / 'rotated.pdf', rotate=90)
        mx, my = displayed(rotated, 100, 75)
        hx, hy = displayed(rotated, 410, 60)
        data = samples_doc([{'class': 'monolith', 'x': mx, 'y': my}, {'class': 'masonry', 'x': hx, 'y': hy}])
        style, preview = ss.run(str(rotated), data)
        self.assertEqual(preview['rejected_samples'], [])
        self.assertEqual(style['profile']['monolith_fill_gray'], [.42])
        self.assertEqual(style['profile']['masonry_hatch_gray'], [.5])

    def test_rejections(self):
        style, preview = self.run_samples([
            sample('monolith', 100, 75), sample('monolith', 550, 350), sample('shaft', 325, 75),
            sample('masonry', 100, 350), sample('door', 500, 350)])
        reasons = {row['sample']['index']: row['reason'] for row in preview['rejected_samples']}
        self.assertEqual(reasons, {1: 'no_fill_at_point', 2: 'color_fill_unsupported',
                                   3: 'no_hatch_at_point', 4: 'no_arc_at_point'})
        self.assertIn('monolith_fill_gray', style['profile'])

    def test_unsupported_classes_do_not_change_profile(self):
        style, preview = self.run_samples([
            sample('monolith', 100, 75), sample('insulation', 10, 10), sample('dimension_tick', 20, 20)])
        self.assertEqual([row['reason'] for row in preview['unsupported_samples']], ['engine_has_no_field_v1'] * 2)
        self.assertEqual(preview['field_sources']['masonry_hatch_gray'], f'base:{mp.default_profile()["id"]}')
        self.assertEqual(style['profile']['masonry_hatch_gray'], mp.default_profile()['masonry_hatch_gray'])

    def test_negative_conflicts(self):
        _, preview = self.run_samples([
            sample('monolith', 100, 75), sample('monolith', 100, 175, negative=True), sample('shaft', 475, 175)])
        conflicts = [w for w in preview['warnings'] if w['code'] == 'conflict']
        self.assertEqual(sorted(w['klass'] for w in conflicts), ['monolith', 'monolith/shaft'])

    def test_negative_without_conflict_is_silent(self):
        _, preview = self.run_samples([sample('monolith', 100, 75), sample('monolith', 320, 170, negative=True)])
        self.assertEqual(preview['warnings'], [])

    def test_field_sources_and_base_profile(self):
        base = {'schema': mp.STYLE_SCHEMA, 'id': 'osnova', 'version': 3, 'profile': {
            'monolith_fill_gray': [.1], 'shaft_fill_gray': [.2], 'masonry_hatch_gray': [.3], 'concrete_hatch_gray': [],
            'alternate_boundary_gray': [], 'door_pen_max_width': .5, 'door_stitch_segments': True,
            'door_grid_tolerance': True, 'masonry_acceptance': mp.default_profile()['masonry_acceptance'],
            'shaft_labels': ['ВК']}}
        style, preview = self.run_samples([sample('monolith', 100, 75)], base=base, title='Том 1')
        sources = preview['field_sources']
        self.assertEqual(sources['monolith_fill_gray'], 'samples')
        self.assertEqual(sources['shaft_fill_gray'], 'base:osnova')
        self.assertEqual(set(sources), set(mp.OPERATOR_FIELDS))
        self.assertEqual(style['profile']['shaft_labels'], ['ВК'])
        self.assertTrue(style['profile']['door_grid_tolerance'])
        self.assertEqual(style['profile']['title'], 'Том 1')

    def test_door_stitch_unknown_for_thick_pen(self):
        style, preview = self.run_samples([sample('door', *bezier_mid(*THICK_DOOR))])
        self.assertEqual(style['profile']['door_pen_max_width'], .65)
        self.assertEqual([w['code'] for w in preview['warnings']], ['door_stitch_unknown'])
        base = mp.default_profile()
        self.assertEqual(style['profile']['door_stitch_segments'], base['door_stitch_segments'])
        self.assertEqual(style['profile']['door_grid_tolerance'], base['door_grid_tolerance'])

    def test_bad_samples_raise_value_error(self):
        good = samples_doc([sample('monolith', 1, 1)])
        for mutate in (
            lambda d: d.update(schema='x'), lambda d: d.update(page_index=-1), lambda d: d.update(page_index=5),
            lambda d: d.update(profile_id='a b'), lambda d: d.update(profile_version=0),
            lambda d: d.update(mm_per_pt=0), lambda d: d.update(samples=[]), lambda d: d.update(extra=1),
            lambda d: d['samples'].append({'class': 'wall', 'x': .5, 'y': .5}),
            lambda d: d['samples'].append({'class': 'door', 'x': 2, 'y': .5}),
            lambda d: d['samples'].append({'class': 'door', 'x': .5, 'y': .5, 'negative': 1}),
        ):
            data = json.loads(json.dumps(good))
            mutate(data)
            with self.assertRaises(ValueError):
                ss.validate_samples(data, 1)

    def cli(self, data, *extra):
        samples = self.dir / 'samples.json'
        samples.write_text(json.dumps(data), encoding='utf-8')
        out = self.dir / 'out'
        code = ss.main(['--pdf', str(self.pdf), '--samples', str(samples), '--out', str(out), *extra])
        return code, out

    def test_cli_writes_files(self):
        code, out = self.cli(samples_doc([sample('monolith', 100, 75)], mm_per_pt=SCALE))
        self.assertEqual(code, 0)
        style = json.loads((out / 'style_profile.json').read_text(encoding='utf-8'))
        preview = json.loads((out / 'preview.json').read_text(encoding='utf-8'))
        mp.validate_operator_profile(style)
        self.assertEqual(preview['schema'], ss.PREVIEW_SCHEMA)

    def test_cli_no_signature_exit_2_without_profile(self):
        code, out = self.cli(samples_doc([sample('monolith', 550, 350), sample('insulation', 10, 10)]))
        self.assertEqual(code, 2)
        self.assertFalse((out / 'style_profile.json').exists())
        preview = json.loads((out / 'preview.json').read_text(encoding='utf-8'))
        self.assertEqual(preview['rejected_samples'][0]['reason'], 'no_fill_at_point')

    def test_cli_bad_input_exit_1(self):
        data = samples_doc([sample('monolith', 100, 75)])
        data['schema'] = 'wrong'
        code, out = self.cli(data)
        self.assertEqual(code, 1)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
