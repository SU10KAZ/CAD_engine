"""Точка входа: <python движка> -I generators/cad_eom/run_eom.py --pdf … (контракт — cad_eom/cli.py).

В изолированном режиме (-I) каталог скрипта не попадает в sys.path, поэтому добавляем его сами.
Модель листа (помещения, квартиры, шахты, сетка трассировки) берётся из generators/cad_mep: ЭОМ и СС
ложатся в ту же геометрию, что трассы механики.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "cad_mep"))

from cad_eom.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
