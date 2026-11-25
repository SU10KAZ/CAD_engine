import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(PIPELINE / "pdf_job_monitor"))

import material_profiles as mp
import worker


def style(**changes):
    body = {
        "title": "Образец",
        "monolith_fill_gray": [0.42], "shaft_fill_gray": [], "masonry_hatch_gray": [0.5],
        "concrete_hatch_gray": [], "alternate_boundary_gray": [0.668],
        "concrete_hatch_signatures": [],
        "door_pen_max_width": 0.5, "door_stitch_segments": True, "door_grid_tolerance": False,
        "masonry_acceptance": {"min_area_mm2": 3000, "min_effective_width_mm": 35, "min_hatch_lines": 2,
                               "min_hatch_density": 0.002, "min_boundary_fraction": 0.45,
                               "max_effective_width_mm": None},
        "shaft_labels": ["ОВ"],
    }
    result = {"schema": "cad_engine.style_profile.v1", "id": "tom-ar1.1", "version": 2, "profile": body}
    result.update(changes)
    return result


class OperatorProfileValidationTests(unittest.TestCase):
    def test_good_profile_gets_internal_id(self):
        profile = mp.validate_operator_profile(style())
        self.assertEqual(profile["id"], "operator:tom-ar1.1@v2")
        self.assertEqual(profile["monolith_fill_gray"], [0.42])
        self.assertIsNone(profile["selection"])

    def test_hatch_signatures_are_accepted(self):
        data = style()
        data["profile"]["concrete_hatch_signatures"] = [
            {"color": [0.145, 0, 0.29], "pen": 0.28, "angle_deg": 135.0, "pitch_pt": 4.5}]
        profile = mp.validate_operator_profile(data)
        self.assertEqual(profile["concrete_hatch_signatures"][0]["pitch_pt"], 4.5)

    def test_title_is_optional(self):
        data = style()
        del data["profile"]["title"]
        self.assertEqual(mp.validate_operator_profile(data)["id"], "operator:tom-ar1.1@v2")

    def test_bad_profiles_raise_value_error(self):
        def mutate(fn):
            data = copy.deepcopy(style())
            fn(data)
            return data
        bad = [
            mutate(lambda d: d.update(schema="other")),
            mutate(lambda d: d.update(id="")),
            mutate(lambda d: d.update(id="a" * 65)),
            mutate(lambda d: d.update(id="a b")),
            mutate(lambda d: d.update(id=5)),
            mutate(lambda d: d.update(version=0)),
            mutate(lambda d: d.update(version=True)),
            mutate(lambda d: d.update(version="1")),
            mutate(lambda d: d.update(profile=[])),
            mutate(lambda d: d.update(extra=1)),
            mutate(lambda d: d["profile"].pop("monolith_fill_gray")),
            mutate(lambda d: d["profile"].pop("shaft_labels")),
            mutate(lambda d: d["profile"].pop("concrete_hatch_signatures")),
            mutate(lambda d: d["profile"].update(concrete_hatch_signatures=[{"color": [0, 0, 0]}])),
            mutate(lambda d: d["profile"].update(concrete_hatch_signatures=[
                {"color": [0, 0, 0], "pen": 0.3, "angle_deg": 45, "pitch_pt": 2, "x": 1}])),
            mutate(lambda d: d["profile"].update(concrete_hatch_signatures=[
                {"color": [0, 0, 0], "pen": 0.3, "angle_deg": 180, "pitch_pt": 2}])),
            mutate(lambda d: d["profile"].update(monolith_fill_gray=[1.5])),
            mutate(lambda d: d["profile"].update(monolith_fill_gray=[-0.1])),
            mutate(lambda d: d["profile"].update(monolith_fill_gray=[True])),
            mutate(lambda d: d["profile"].update(door_pen_max_width=0)),
            mutate(lambda d: d["profile"].update(door_stitch_segments=1)),
            mutate(lambda d: d["profile"]["masonry_acceptance"].pop("min_area_mm2")),
            mutate(lambda d: d["profile"].update(shaft_labels=[1])),
            mutate(lambda d: d["profile"].update(selection=None)),
            mutate(lambda d: d["profile"].update(title=3)),
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                mp.validate_operator_profile(data)
        with self.assertRaises(ValueError):
            mp.validate_operator_profile("profile")


class ActiveOperatorProfileTests(unittest.TestCase):
    def tearDown(self):
        mp.clear_operator_profile()

    def test_without_profile_selection_is_unchanged(self):
        profile, evidence = mp.select_profile([], [], None, (0, 0, 10, 10))
        self.assertEqual(profile["id"], mp.default_profile()["id"])
        self.assertTrue(evidence["default"])
        self.assertNotIn("source", evidence)
        self.assertIsNone(mp.active_operator_profile())

    def test_active_profile_wins_and_evidence_carries_hash(self):
        data = style()
        mp.set_operator_profile(data)
        profile, evidence = mp.select_profile([], [], None, (0, 0, 10, 10))
        canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(profile["id"], "operator:tom-ar1.1@v2")
        self.assertEqual(evidence, {
            "selected": "operator:tom-ar1.1@v2", "default": False, "source": "operator",
            "operator_profile": {"id": "tom-ar1.1", "version": 2,
                                 "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()},
            "candidates": {}})

    def test_clear_restores_default(self):
        mp.set_operator_profile(style())
        mp.clear_operator_profile()
        self.assertTrue(mp.select_profile([], [], None, (0, 0, 10, 10))[1]["default"])

    def test_invalid_profile_is_not_activated(self):
        with self.assertRaises(ValueError):
            mp.set_operator_profile(style(version=0))
        self.assertIsNone(mp.active_operator_profile())

    def test_profile_for_data_finds_active_profile(self):
        data = {"summary": {"material_profile": {"id": "operator:tom-ar1.1@v2"}}}
        with self.assertRaises(KeyError):
            mp.profile_for_data(data)
        active = mp.set_operator_profile(style())
        self.assertIs(mp.profile_for_data(data), active)
        builtin = {"summary": {"material_profile": {"id": mp.default_profile()["id"]}}}
        self.assertEqual(mp.profile_for_data(builtin)["id"], mp.default_profile()["id"])


class WorkerStyleProfileTests(unittest.TestCase):
    def test_absent_field(self):
        self.assertIsNone(worker.read_operator_style_profile({}))

    def test_field_is_read(self):
        data = style()
        self.assertEqual(worker.read_operator_style_profile({"operator_style_profile": data}), data)

    def test_bad_field_raises_value_error(self):
        for raw in ("x", [], style(version=0), style(schema="x")):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                worker.read_operator_style_profile({"operator_style_profile": raw})


if __name__ == "__main__":
    unittest.main()
