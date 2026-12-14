import pymupdf
import pytest

from cad_monolith.geometry_source import probe
from cad_monolith.legend_hatch import match_hatch


@pytest.mark.parametrize(
    "mode", ["ok", "wrong_pen", "missing", "stray", "bad_foreground", "duplicate"]
)
def test_hatch_proof_is_bidirectional_and_only_tolerates_invalid_light_fill(mode: str) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        # Самопересечение светлого фона, два крупных независимых контура.
        gray = 0.4 if mode == "bad_foreground" else 0.95
        stream = pdf.get_new_xref()
        pdf.update_object(stream, "<<>>")
        pdf.update_stream(
            stream, f"{gray} g 10 385 m 270 200 l 270 385 l 10 200 l 9 250 l 10 385 l f*".encode()
        )
        page.set_contents(stream)
        for x in (40, 180, 360, 470):
            page.draw_rect((x, 50, x + 80, 130), color=None, fill=(0.42,) * 3)
            if (x == 470 and mode != "duplicate") or (x == 180 and mode == "missing"):
                continue
            for k in range(4, 160, 4):
                a, b = max(k - 80, 0), min(k, 80)
                page.draw_line(
                    (x + a, 50 + b),
                    (x + b, 50 + a),
                    width=0.5 if mode == "wrong_pen" and x == 360 else 0.4,
                )
        if mode == "stray":
            page.draw_line((12, 60), (25, 47), width=0.4)
        win = (0.0, 0.0, 300.0, 250.0)
        source = probe(page, win)
        assert source.unsupported == 1
        samples = [(192, (360.0, 50.0, 440.0, 130.0)), (97, (470.0, 50.0, 550.0, 130.0))]
        if mode == "ok":
            match = match_hatch(page, win, source, samples, 60.0)
            assert (match.sample_gray, match.color_sample_gray, match.plan_gray) == (192, 97, 107)
            assert len(match.component_densities) == 2
        else:
            with pytest.raises(ValueError, match=r"weak_hatch|unsupported_graphics"):
                match_hatch(page, win, source, samples, 60.0)
