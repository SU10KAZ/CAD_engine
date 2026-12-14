"""Диагностический CLI: проверка всего файла до поиска, изоляция результатов видов."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pymupdf

from cad_monolith import pipeline
from cad_monolith.axes import Axes, PlanNotFoundError, locate_plan, snap_axes
from cad_monolith.cli import main
from cad_monolith.params import Params
from cad_monolith.plan_regions import MAX_BYTES, SCHEMA, Region
from tests import synth


class TestPlanRegions(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdf = self.root / "test.pdf"
        self.regions = self.root / "regions.json"
        self.out = self.root / pipeline.OUT_NAME

    def write_regions(self, pages: object) -> None:
        self.regions.write_text(json.dumps({"schema": SCHEMA, "pages": pages}), encoding="utf-8")

    def run_cli(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = main(["--pdf", str(self.pdf), "--out", str(self.out), *args])
        return code, err.getvalue()

    def test_isolated_candidates(self) -> None:
        synth.slab_pdf(self.pdf)
        bounds = [(0.0, 0.0, 0.4, 1.0), (0.4, 0.0, 0.8, 1.0), (0.8, 0.0, 1.0, 1.0)]
        self.write_regions({"1": bounds})
        calls: list[Region] = []

        def locate(
            page: object, p: Params, *, region_norm: Region, ws: object,
        ) -> tuple[Axes, dict[str, Axes]]:
            calls.append(region_norm)
            if region_norm == bounds[2]:
                raise PlanNotFoundError("нет осей в виде")
            n = bounds.index(region_norm) + 1
            ax = Axes({n: n * 100.0}, {"А": 50.0}, [], [], rotation_deg=(n - 1) * 90)
            return ax, {}

        with (
            patch.object(pipeline, "locate_region_axes", side_effect=locate),
            patch.object(pipeline, "snap_axes", wraps=snap_axes) as snap,
        ):
            args = ["--axes-only", "--pages", "1", "--plan-regions", str(self.regions)]
            assert self.run_cli(*args) == (0, "")
            assert calls == bounds and snap.call_count == 2
            assert snap.call_args_list[0].args[1] is snap.call_args_list[1].args[1]
            (page,) = json.loads(self.out.read_text(encoding="utf-8"))["pages"]
            assert page["axes"] is None and page["status"] == "scale_unconfirmed"
            assert (page["elements"], page["totals"], page["assumptions"]) == ([], {}, [])
            rows = page["diagnostics"]["region_candidates"]
            assert [r["roi"] for r in rows] == [1, 2, 3]
            assert [r["bounds_norm"] for r in rows] == list(map(list, bounds))
            for n, row in enumerate(rows[:2], 1):
                axes = row["axes"]
                assert set(axes) == {"x_pt", "y_pt", "rotation_deg"}
                assert list(axes["x_pt"]) == [str(n)] and axes["rotation_deg"] == (n - 1) * 90
            assert rows[2]["axes"] is None and rows[2]["reason"]
            assert all(row["building_axes"] == {} for row in rows)

            self.write_regions({"1": bounds[2:]})
            assert self.run_cli(*args) == (0, "")
            (empty,) = json.loads(self.out.read_text(encoding="utf-8"))["pages"]
            assert empty["status"] == "no_plan" and empty["axes"] is None

    def test_cli_two_grids(self) -> None:
        with pymupdf.open() as doc:
            sheet = doc.new_page(width=1000, height=400)
            for x, y, start in ((50, 30, 1), (650, 200, 4)):
                for i, letter in enumerate("АБВ", 1):
                    synth.text(sheet, x + 30 * i, y + 120, str(start + i - 1))
                    synth.text(sheet, x, y + 30 * i, letter)
            doc.save(str(self.pdf))

        bounds = [[0, 0, 0.5, 1], [0.5, 0, 1, 1]]
        self.write_regions({"1": bounds})
        cli = Path(__file__).resolve().parents[1] / "run_monolith.py"
        subprocess.run(
            [sys.executable, "-I", "-B", str(cli), "--pdf", str(self.pdf), "--pages", "1",
             "--axes-only", "--plan-regions", str(self.regions), "--out", str(self.out)],
            check=True, capture_output=True,
        )
        (page,) = json.loads(self.out.read_text(encoding="utf-8"))["pages"]
        assert page["axes"] is None and page["status"] == "scale_unconfirmed"
        left, right = page["diagnostics"]["region_candidates"]
        assert [left["roi"], right["roi"]] == [1, 2]
        assert [left["bounds_norm"], right["bounds_norm"]] == bounds
        assert left["building_axes"] == right["building_axes"] == {}
        assert set(left["axes"]["x_pt"]) == {"1", "2", "3"}
        assert set(right["axes"]["x_pt"]) == {"4", "5", "6"}
        assert max(left["axes"]["y_pt"].values()) < min(right["axes"]["y_pt"].values())

    def test_single_roi_multiple_buildings(self) -> None:
        with pymupdf.open() as doc:
            sheet = doc.new_page(width=1000, height=400)
            for x, suffix, start, letters in ((40, "1", 1, "АБВ"), (250, "2", 4, "ГДЕ"),
                                               (650, "2", 7, "ИКЛ")):
                for i, letter in enumerate(letters, 1):
                    digit = f"{start + i - 1}/{suffix}"
                    if suffix == "2":
                        synth.text(sheet, x, 30 * i, digit)
                        synth.text(sheet, x + 30 * i, 150, f"{letter}/{suffix}")
                    else:
                        synth.text(sheet, x + 30 * i, 150, digit)
                        synth.text(sheet, x, 30 + 30 * i, f"{letter}/{suffix}")
            doc.save(str(self.pdf))

        self.write_regions({"1": [[0, 0, 0.5, 1]]})
        assert self.run_cli("--axes-only", "--pages", "1", "--plan-regions", str(self.regions)) == (
            0, "",
        )
        (page,) = json.loads(self.out.read_text(encoding="utf-8"))["pages"]
        assert page["axes"] is None and page["status"] == "scale_unconfirmed"
        (candidate,) = page["diagnostics"]["region_candidates"]
        assert candidate["multi_building"] is True
        assert candidate["axes_scope"] == "primary_building_only"
        assert set(candidate["building_suffixes"]) == {"1", "2"}
        primary = candidate["primary_building"]
        assert primary in candidate["building_suffixes"]
        assert set(candidate["axes"]["x_pt"]) == {f"{n}/{primary}" for n in (1, 2, 3)}
        assert set(candidate["axes"]["y_pt"]) == {f"{letter}/{primary}" for letter in "АБВ"}
        grids = candidate["building_axes"]
        assert set(grids) == {"1", "2"} and grids[primary] == candidate["axes"]
        assert grids["1"]["rotation_deg"] == 0 and grids["2"]["rotation_deg"] == 90
        assert set(grids["2"]["x_pt"]) == {"4/2", "5/2", "6/2"}
        assert set(grids["2"]["y_pt"]) == {"Г/2", "Д/2", "Е/2"}

        self.write_regions({"1": [[0.5, 0, 1, 1]]})
        code, err = self.run_cli("--axes-only", "--pages", "1", "--plan-regions", str(self.regions))
        assert (code, err) == (0, "")
        (page,) = json.loads(self.out.read_text(encoding="utf-8"))["pages"]
        (single,) = page["diagnostics"]["region_candidates"]
        assert single["building_axes"] == {"2": page["axes"]} and single["axes"] == page["axes"]
        assert set(single["axes"]["x_pt"]) == {"7/2", "8/2", "9/2"}
        assert set(single["axes"]["y_pt"]) == {"И/2", "К/2", "Л/2"}

    def test_existing_axes_only_uses_whole_sheet(self) -> None:
        synth.slab_pdf(self.pdf)
        with patch.object(pipeline, "locate_plan", wraps=locate_plan) as locate:
            assert self.run_cli("--axes-only", "--pages", "1") == (0, "")
        assert locate.call_count == 1 and not locate.call_args.kwargs
        (page,) = json.loads(self.out.read_text(encoding="utf-8"))["pages"]
        assert page["axes"] and "region_candidates" not in page["diagnostics"]

    def test_invalid_args(self) -> None:
        for args in (
            ["--pages", "1"], ["--axes-only"],
            ["--pages", "1", "--axes-only", "--coord-base", "base.json"],
            ["--pages", "1", "--axes-only", "--scale", "1=scale.json"],
        ):
            with self.subTest(args=args):
                code, err = self.run_cli("--plan-regions", str(self.regions), *args)
                assert code == 2 and json.loads(err)["code"] == "bad_arguments"
                assert not self.out.exists()

    def test_invalid_document(self) -> None:
        rect = [0, 0, 1, 1]
        good = {"1": [rect], "2": [rect]}
        invalid: list[object] = [
            {}, {"1": [rect]}, good | {"0": [rect]}, good | {"02": [rect]},
            good | {"2": []}, good | {"2": [rect] * 65},
            *(good | {"2": [rect, bad]} for bad in (
                [False, 0, 1, 1], [float("nan"), 0, 1, 1], [0, 0, float("inf"), 1],
                [1, 0, 1, 1], [0, 1, 1, 0], [-1, 0, 1, 1], [0, 0, 2, 1], [0, 0, 1],
            )),
        ]
        payloads = [json.dumps({"schema": SCHEMA, "pages": d}).encode() for d in invalid]
        payloads.extend([b'{}', b'\xff', b'{', b' ' * (MAX_BYTES + 1),
                         json.dumps({"schema": "other", "pages": good}).encode()])
        for blob in payloads:
            with self.subTest(blob=blob[:180]):
                self.regions.write_bytes(blob)
                code, err = self.run_cli(
                    "--axes-only", "--pages", "1", "2", "--plan-regions", str(self.regions),
                )
                assert code == 2 and json.loads(err)["code"] == "bad_plan_regions"
                assert not self.out.exists()
