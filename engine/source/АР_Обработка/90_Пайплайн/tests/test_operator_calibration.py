import sys
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
MONITOR = PIPELINE / "pdf_job_monitor"
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(MONITOR))

import scale_validation as sv
import intake_profile as intake
import worker

SCALE = 100 * 25.4 / 72


class OperatorCalibrationTests(unittest.TestCase):
    def test_tolerances_are_named_constants(self):
        self.assertEqual(sv.CALIBRATION_REVIEW_TOLERANCE, 0.01)
        self.assertEqual(sv.CALIBRATION_REJECT_TOLERANCE, 0.05)

    def test_match_passes(self):
        result = sv.operator_calibration(SCALE, "c1", SCALE * 1.005)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["source"], "operator_calibration")
        self.assertEqual(result["calibration_id"], "c1")
        self.assertEqual(result["tolerances"], {"review": 0.01, "reject": 0.05})

    def test_review_band_needs_review(self):
        for factor in (1.03, 0.97, 1.0499):
            self.assertEqual(sv.operator_calibration(SCALE * factor, "c", SCALE)["status"], "needs_review", factor)

    def test_beyond_reject_fails(self):
        for factor in (1.10, 0.90):
            result = sv.operator_calibration(SCALE * factor, "c", SCALE)
            self.assertEqual(result["status"], "failed", factor)
            self.assertEqual(result["reason"], sv.CALIBRATION_REJECTED_REASON)

    def test_no_dimension_scale_needs_review(self):
        for missing in (None, float("nan"), 0, -1):
            result = sv.operator_calibration(SCALE, "c", missing)
            self.assertEqual(result["status"], "needs_review")
            self.assertEqual(result["reason"], sv.CALIBRATION_UNCONFIRMED_REASON)
            self.assertIsNone(result["deviation"])
            self.assertIsNone(result["dimension_mm_per_pt"])

    def test_invalid_operator_scale_is_refused(self):
        for bad in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                sv.operator_calibration(bad, "c", SCALE)


class WorkerOptionsTests(unittest.TestCase):
    INVENTORY = {"page_count": 3, "pages": [
        {"pdf_page": 1, "title": "План 1 этажа", "selected": True, "scale_labels": [100]},
        {"pdf_page": 2, "title": "", "selected": False, "scale_labels": []}]}

    def test_scales_parsed(self):
        parsed = worker.read_operator_scales({"operator_scales": {"2": {"mm_per_pt": 35, "calibration_id": "x"}}})
        self.assertEqual(parsed, {2: {"mm_per_pt": 35.0, "calibration_id": "x"}})
        self.assertEqual(worker.read_operator_scales({}), {})

    def test_bad_scales_refused(self):
        good = {"mm_per_pt": 35, "calibration_id": "x"}
        for raw in ([], {"0": good}, {"a": good}, {"1": {"mm_per_pt": 0, "calibration_id": "x"}},
                    {"1": {"mm_per_pt": True, "calibration_id": "x"}}, {"1": {"mm_per_pt": 35}},
                    {"1": {"mm_per_pt": float("nan"), "calibration_id": "x"}}, {"1": "35"}):
            with self.assertRaises(ValueError, msg=raw):
                worker.read_operator_scales({"operator_scales": raw})

    def test_pages_need_flag_outside_inventory_selection(self):
        with self.assertRaises(ValueError):
            worker.page_records(self.INVENTORY, [2], False)
        self.assertEqual(sorted(worker.page_records(self.INVENTORY, [1], False)), [1])
        records = worker.page_records(self.INVENTORY, [2, 3], True)
        self.assertEqual(sorted(records), [2, 3])
        self.assertEqual(records[3]["title"], "")
        self.assertEqual(records[3]["scale_labels"], [])
        with self.assertRaises(ValueError):
            worker.page_records(self.INVENTORY, [4], True)
        with self.assertRaises(ValueError):
            worker.page_records(self.INVENTORY, [1, 1], True)


class IntakeTitleTests(unittest.TestCase):
    def classify(self, *texts):
        return intake._classify([(text, 14.0) for text in texts])

    def test_prefixed_plan_title_is_a_plan(self):
        kind, title, _ = self.classify("Корпус 9. Секция 3. План 14 этажа на отм. +47,600")
        self.assertEqual(kind, "floor_plan")
        self.assertIn("План 14 этажа", title)

    def test_prefixed_roof_and_technical_titles(self):
        self.assertEqual(self.classify("Корпус 2. План кровли")[0], "roof_plan")
        self.assertEqual(self.classify("Секция 1. План техэтажа")[0], "technical_plan")

    def test_reference_sheets_stay_excluded(self):
        for text in ("Разрез 1-1", "Фасад 1-7. План 1 этажа", "Узел 5 к плану 1 этажа",
                     "Корпус 9. Разрез 2-2. План 3 этажа"):
            self.assertEqual(self.classify(text)[0], "reference" if intake._REFERENCE.match(text) else "unknown", text)

    def test_mentions_are_not_titles(self):
        for text in ("см. план 1 этажа", "Привязку выполнить согласно план 2 этажа"):
            self.assertEqual(self.classify(text)[0], "unknown", text)

    def test_long_lines_are_not_title_candidates(self):
        long_line = "Корпус 9. " + "Пояснительный текст. " * 8 + "План 14 этажа"
        self.assertGreater(len(long_line), intake.MAX_CANDIDATE_LEN)
        self.assertEqual(self.classify(long_line)[0], "unknown")


if __name__ == "__main__":
    unittest.main()
