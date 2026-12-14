from itertools import pairwise

import pymupdf
import pytest
from shapely.geometry import Polygon

from cad_monolith.plan_masks import MaskProfile, directed_layers
from cad_monolith.scale import ScaleInfo


@pytest.mark.parametrize("mode", ["ok", "missing_line", "repeated", "open", "large", "second"])
def test_slab_corner_needs_independent_outline_and_numbered_key(mode: str) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=800, height=700)
        points = [(40, 40), (620, 40), (40, 620), (40, 40)]
        page.draw_polyline(points, color=None, fill=(0.9, 0.9, 0.9))
        if mode != "missing_line":
            page.draw_line(points[1], points[2], width=0.6)
        for n in range(3):
            x = 430 + n * 90
            points_cell = [(x, 420), (x + 90, 420), (x + 90, 550), (x, 550), (x, 420)]
            for a, b in pairwise(points_cell):
                if mode != "open" or n != 2 or a[1] != b[1]:
                    page.draw_line(a, b, width=2)
            page.insert_text((x + 40, 490), str(n + 1 if mode != "repeated" else 1))
        ex = [(240.0 if mode == "large" else 310.0, 320.0, 740.0, 600.0)]
        if mode == "second":
            ex.append((50.0, 50.0, 90.0, 90.0))

        def run() -> None:
            layers, _ = directed_layers(
                page,
                (0.0, 0.0, 770.0, 650.0),
                ex,
                (50.0, 50.0, 550.0, 550.0),
                ScaleInfo("confirmed", 35.0, "dimension_chains", "dimension_checks_passed", None),
                "horizontal",
                MaskProfile(),
            )
            assert layers.key_corner and layers.key_corner.cells == 3
            assert layers.slab[0].equals(Polygon(points))

        if mode == "ok":
            run()
        else:
            with pytest.raises(ValueError, match="incomplete_layers"):
                run()
