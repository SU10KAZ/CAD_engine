"""Общие фикстуры: синтетические IFC собираются один раз на сеанс тестов."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("ifcopenshell")
pytest.importorskip("trimesh")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synth_ifc import make_arch_ifc, make_pl_ifc


@pytest.fixture(scope="session")
def arch_ifc(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ifc") / "00_SYNTH_UD_ARCH_1 (20261116).ifc"
    make_arch_ifc(path)
    return path


@pytest.fixture(scope="session")
def pl_ifc(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ifc_pl") / "01_SYNTH_UD_PL.ifc"
    make_pl_ifc(path)
    return path
