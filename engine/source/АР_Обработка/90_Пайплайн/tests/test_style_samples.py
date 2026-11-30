import json
import math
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
        self.assertEqual(preview['outline_only_samples'], [])
        self.assertEqual(body['concrete_hatch_signatures'], [])
        self.assertFalse(body['door_stitch_segments'])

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
        self.assertEqual(reasons, {1: 'no_fill_or_hatch_at_point', 2: 'color_fill_unsupported',
                                   3: 'no_hatch_at_point', 4: 'no_arc_at_point'})
        self.assertIn('monolith_fill_gray', style['profile'])

    def test_unsupported_classes_do_not_change_profile(self):
        style, preview = self.run_samples([
            sample('monolith', 100, 75), sample('insulation', 10, 10), sample('dimension_tick', 20, 20)])
        self.assertEqual([row['reason'] for row in preview['unsupported_samples']], ['engine_has_no_field_v1'] * 2)
        self.assertEqual(preview['field_sources']['masonry_hatch_gray'], f'base:{mp.default_profile()["id"]}')
        self.assertEqual(style['profile']['masonry_hatch_gray'], mp.default_profile()['masonry_hatch_gray'])

    def test_glazing_sample_is_known_but_unsupported(self):
        style, preview = self.run_samples([sample('monolith', 100, 75), sample('glazing', 10, 10)])
        self.assertEqual([row['reason'] for row in preview['unsupported_samples']], ['engine_has_no_field_v1'])
        self.assertEqual(preview['unsupported_samples'][0]['class'], 'glazing')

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
            'concrete_hatch_signatures': [],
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
        self.assertEqual(style['profile']['concrete_hatch_signatures'], [])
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
        self.assertEqual(preview['rejected_samples'][0]['reason'], 'no_fill_or_hatch_at_point')

    def test_cli_bad_input_exit_1(self):
        data = samples_doc([sample('monolith', 100, 75)])
        data['schema'] = 'wrong'
        code, out = self.cli(data)
        self.assertEqual(code, 1)
        self.assertFalse(out.exists())



def hatch_page(page, x0, y0, x1, y1, color, pen, angle_deg, pitch, length=30.0):
    """Short parallel lines (white underlay + hatch) in a box; angle in page space, pitch perpendicular."""
    page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=None, fill=(1, 1, 1))
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    nx, ny = -sa, ca
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for k in range(-6, 7):
        px, py = cx + nx * k * pitch, cy + ny * k * pitch
        page.draw_line((px - ca * length / 2, py - sa * length / 2), (px + ca * length / 2, py + sa * length / 2),
                       color=color, width=pen)


class MonolithHatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        document = fitz.open()
        page = document.new_page(width=W, height=H)
        hatch_page(page, 40, 40, 140, 100, (.145, 0, .29), .28, 135, 3.0)      # violet, pitch 3
        hatch_page(page, 40, 140, 140, 200, (0, 0, 0), .28, 45, 1.6)           # black
        hatch_page(page, 240, 40, 340, 100, (.15, 0, .29), .28, 134, 3.2)      # near duplicate of the violet one
        hatch_page(page, 240, 140, 340, 200, (.145, 0, .29), .28, 90, 3.0)     # same colour, other angle
        page.draw_rect(fitz.Rect(440, 40, 500, 100), color=None, fill=(.42, .42, .42))
        page.draw_line((400, 300), (420, 300), color=(0, 0, 0), width=.28)     # two lines only
        page.draw_line((400, 303), (420, 303), color=(0, 0, 0), width=.28)
        self.pdf = self.dir / 'hatch.pdf'
        document.save(str(self.pdf))
        document.close()

    def run_samples(self, items, **extra):
        return ss.run(str(self.pdf), samples_doc(items, **extra))

    def test_violet_and_black_signatures(self):
        style, preview = self.run_samples([sample('monolith', 90, 70), sample('monolith', 90, 170)])
        signatures = style['profile']['concrete_hatch_signatures']
        self.assertEqual(len(signatures), 2)
        violet, black = signatures
        self.assertEqual(violet, {'color': [.145, 0, .29], 'pen': .28, 'angle_deg': 135.0, 'pitch_pt': 3.0})
        self.assertEqual(black['color'], [0, 0, 0])
        self.assertAlmostEqual(black['angle_deg'], 45.0, places=1)
        self.assertAlmostEqual(black['pitch_pt'], 1.6, places=2)
        mp.validate_operator_profile(style)
        self.assertEqual(style['profile']['monolith_fill_gray'], mp.default_profile()['monolith_fill_gray'])
        self.assertEqual(preview['rejected_samples'], [])
        self.assertEqual([w['code'] for w in preview['warnings']], ['concrete_hatch_black'])
        self.assertEqual(preview['field_sources']['concrete_hatch_signatures'], 'samples')
        monolith = preview['classes']['monolith']
        self.assertEqual(monolith['hatch_signatures'], signatures)
        # 13 lines per hatch page: violet 13 + near duplicate 13 (same signature by tolerance); black 13
        self.assertEqual(monolith['hatch_segments'], 13 * 3)

    def test_nearby_signatures_are_deduplicated(self):
        style, _ = self.run_samples([sample('monolith', 90, 70), sample('monolith', 290, 70)])
        self.assertEqual(len(style['profile']['concrete_hatch_signatures']), 1)

    def test_other_angle_is_another_signature(self):
        style, _ = self.run_samples([sample('monolith', 90, 70), sample('monolith', 290, 170)])
        self.assertEqual(sorted(s['angle_deg'] for s in style['profile']['concrete_hatch_signatures']), [90.0, 135.0])

    def test_fill_and_hatch_together(self):
        style, preview = self.run_samples([sample('monolith', 90, 70), sample('monolith', 470, 70)])
        self.assertEqual(style['profile']['monolith_fill_gray'], [.42])
        self.assertEqual(len(style['profile']['concrete_hatch_signatures']), 1)
        self.assertEqual(preview['warnings'], [])

    def test_too_few_lines_is_rejected_with_new_reason(self):
        style, preview = self.run_samples([sample('monolith', 410, 300), sample('monolith', 90, 70)])
        self.assertEqual([r['reason'] for r in preview['rejected_samples']], ['no_fill_or_hatch_at_point'])
        self.assertEqual(len(style['profile']['concrete_hatch_signatures']), 1)

    def test_negative_with_same_signature_conflicts(self):
        _, preview = self.run_samples([sample('monolith', 90, 70), sample('monolith', 290, 70, negative=True)])
        self.assertEqual([w['code'] for w in preview['warnings']], ['conflict'])

    def test_only_hatch_sample_builds_profile_and_exit_code(self):
        samples = self.dir / 's.json'
        samples.write_text(json.dumps(samples_doc([sample('monolith', 90, 70)])), encoding='utf-8')
        self.assertEqual(ss.main(['--pdf', str(self.pdf), '--samples', str(samples), '--out', str(self.dir / 'o')]), 0)

    def test_more_than_eight_signatures_are_truncated_with_warning(self):
        document = fitz.open()
        page = document.new_page(width=W, height=H)
        items = []
        for k in range(9):
            hatch_page(page, 10 + k * 60, 20, 60 + k * 60, 80, (k / 10, 0, 0), .28, 20 * k, 1.5 + .35 * k, length=20)
            items.append(sample('monolith', 35 + k * 60, 50))
        path = self.dir / 'many.pdf'
        document.save(str(path))
        document.close()
        style, preview = ss.run(str(path), samples_doc(items))
        self.assertEqual(len(style['profile']['concrete_hatch_signatures']), 8)
        self.assertIn('concrete_hatch_truncated', [w['code'] for w in preview['warnings']])


class HatchSignatureFieldTests(unittest.TestCase):
    @staticmethod
    def check(value):
        body = {'concrete_hatch_signatures': value}
        mp.check_hatch_signatures(body, 'профиль')

    def test_good_values(self):
        self.check([])
        self.check([{'color': [0, 0, 0], 'pen': .28, 'angle_deg': 0.0, 'pitch_pt': 1.6}])
        self.check([{'color': [.1, .2, .3], 'pen': 1, 'angle_deg': 179.9, 'pitch_pt': 4}] * 8)

    def test_bad_values(self):
        good = {'color': [0, 0, 0], 'pen': .28, 'angle_deg': 45.0, 'pitch_pt': 1.6}
        bad = [None, {}, [good] * 9, ['x'], [{**good, 'extra': 1}], [{k: v for k, v in good.items() if k != 'pen'}],
               [{**good, 'color': [0, 0]}], [{**good, 'color': [0, 0, 1.2]}], [{**good, 'color': 'black'}],
               [{**good, 'pen': 0}], [{**good, 'pen': True}], [{**good, 'angle_deg': 180}], [{**good, 'angle_deg': -1}],
               [{**good, 'pitch_pt': 0}], [{**good, 'pitch_pt': float('nan')}]]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check(value)

    def test_operator_profile_requires_field_and_templates_have_it(self):
        template = mp.load_template()
        for profile in template['profiles']:
            self.assertEqual(profile['concrete_hatch_signatures'], [])
        self.assertIn('concrete_hatch_signatures', mp.OPERATOR_FIELDS)


class ShaftOutlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        document = fitz.open()
        page = document.new_page(width=W, height=H)
        page.draw_rect(fitz.Rect(50, 50, 100, 100), color=(0, 0, 0), fill=None, width=.5)       # 2500 pt2 outline
        page.draw_rect(fitz.Rect(300, 300, 301, 301), color=(0, 0, 0), fill=None, width=.5)     # too small
        page.draw_polyline([(200, 50), (250, 50), (250, 100), (200, 100), (200.2, 50.1)], color=(0, 0, 0), width=.5)
        page.draw_polyline([(400, 50), (450, 50), (450, 100)], color=(0, 0, 0), width=.5)       # open
        page.draw_rect(fitz.Rect(50, 200, 100, 250), color=None, fill=(.754, .754, .754))
        self.pdf = self.dir / 'shaft.pdf'
        document.save(str(self.pdf))
        document.close()

    def test_outline_only_is_not_a_signature(self):
        style, preview = ss.run(str(self.pdf), samples_doc([sample('shaft', 75, 75), sample('shaft', 225, 75),
                                                             sample('shaft', 75, 225)]))
        self.assertEqual([row['sample']['index'] for row in preview['outline_only_samples']], [0, 1])
        self.assertEqual({row['reason'] for row in preview['outline_only_samples']}, {'shaft_outline_only'})
        self.assertAlmostEqual(preview['outline_only_samples'][0]['area_pt2'], 2500)
        self.assertEqual(preview['rejected_samples'], [])
        self.assertEqual(style['profile']['shaft_fill_gray'], [.754])
        self.assertEqual([w['code'] for w in preview['warnings']], ['shaft_outline_only'])

    def test_only_outline_gives_no_profile(self):
        samples = samples_doc([sample('shaft', 75, 75)])
        style, preview = ss.run(str(self.pdf), samples)
        self.assertIsNone(style)
        self.assertEqual(len(preview['outline_only_samples']), 1)

    def test_no_contour_keeps_no_fill_at_point(self):
        for point in ((425, 80), (300.5, 300.5), (550, 350)):
            _, preview = ss.run(str(self.pdf), samples_doc([sample('shaft', *point), sample('shaft', 75, 225)]))
            self.assertEqual([r['reason'] for r in preview['rejected_samples']], ['no_fill_at_point'], point)
            self.assertEqual(preview['outline_only_samples'], [])


def arc_points(cx, cy, r, start_deg, end_deg, count):
    return [(cx + r * math.cos(math.radians(start_deg + (end_deg - start_deg) * i / (count - 1))),
             cy + r * math.sin(math.radians(start_deg + (end_deg - start_deg) * i / (count - 1)))) for i in range(count)]


class DoorSegmentsTests(unittest.TestCase):
    HINGE = (200.0, 300.0)
    RADIUS = 40.0

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        document = fitz.open()
        page = document.new_page(width=W, height=H)
        # quarter arc, every segment is its own path, pen .25, not a single curve
        points = arc_points(*self.HINGE, self.RADIUS, -90, 0, 12)
        for a, b in zip(points, points[1:]):
            page.draw_line(a, b, color=(0, 0, 0), width=.25)
        page.draw_line(self.HINGE, (self.HINGE[0], self.HINGE[1] - self.RADIUS), color=(0, 0, 0), width=.25)  # leaf
        # colinear short pieces: never an arc
        for k in range(6):
            page.draw_line((400 + k * 10, 100), (410 + k * 10, 100), color=(0, 0, 0), width=.25)
        self.pdf = self.dir / 'door.pdf'
        document.save(str(self.pdf))
        document.close()

    def run_samples(self, items):
        return ss.run(str(self.pdf), samples_doc(items))

    def test_arc_from_segments_of_different_paths(self):
        mid = arc_points(*self.HINGE, self.RADIUS, -90, 0, 3)[1]
        style, preview = self.run_samples([sample('door', *mid)])
        self.assertEqual(preview['rejected_samples'], [])
        self.assertTrue(style['profile']['door_stitch_segments'])
        self.assertEqual(style['profile']['door_pen_max_width'], .3)
        self.assertEqual(preview['warnings'], [])

    def test_click_near_hinge_inside_sector(self):
        click = (self.HINGE[0] + 8, self.HINGE[1] - 8)
        style, preview = self.run_samples([sample('door', *click)])
        self.assertEqual(preview['rejected_samples'], [])
        self.assertTrue(style['profile']['door_stitch_segments'])

    def test_hit_kinds(self):
        with fitz.open(str(self.pdf)) as document:
            sheet = ss.Sheet(document[0])
        on_arc = arc_points(*self.HINGE, self.RADIUS, -90, 0, 3)[1]
        self.assertEqual(ss._sample_door(sheet, *on_arc)['hit'], 'arc')
        inside = ss._sample_door(sheet, self.HINGE[0] + 8, self.HINGE[1] - 8)
        self.assertEqual((inside['hit'], inside['arc']), ('sector', 'segments'))

    def test_click_outside_sector_is_rejected(self):
        for point in ((self.HINGE[0] - 15, self.HINGE[1] + 15), (self.HINGE[0] + 70, self.HINGE[1] - 70),
                      (self.HINGE[0] - 30, self.HINGE[1] - 8), (420, 100)):
            _, preview = self.run_samples([sample('door', *point), sample('monolith', 10, 10)])
            self.assertEqual([r['reason'] for r in preview['rejected_samples']][:1], ['no_arc_at_point'], point)

    def test_sector_margin_is_ten_degrees(self):
        angle = math.radians(5)       # 5 deg past the end of the arc (0 deg), inside the margin
        inside = (self.HINGE[0] + 20 * math.cos(angle), self.HINGE[1] + 20 * math.sin(angle))
        angle = math.radians(15)      # beyond the margin
        outside = (self.HINGE[0] + 20 * math.cos(angle), self.HINGE[1] + 20 * math.sin(angle))
        with fitz.open(str(self.pdf)) as document:
            sheet = ss.Sheet(document[0])
        self.assertEqual(ss._sample_door(sheet, *inside)['hit'], 'sector')
        with self.assertRaises(ss.Reject):
            ss._sample_door(sheet, *outside)

    def test_thick_pen_still_warns(self):
        document = fitz.open()
        page = document.new_page(width=W, height=H)
        points = arc_points(100, 100, 40, 0, 90, 12)
        for a, b in zip(points, points[1:]):
            page.draw_line(a, b, color=(0, 0, 0), width=.6)
        path = self.dir / 'thick.pdf'
        document.save(str(path))
        document.close()
        mid = arc_points(100, 100, 40, 0, 90, 3)[1]
        style, preview = ss.run(str(path), samples_doc([sample('door', *mid)]))
        self.assertTrue(style['profile']['door_stitch_segments'])
        self.assertEqual([w['code'] for w in preview['warnings']], ['door_stitch_unknown'])


if __name__ == '__main__':
    unittest.main()