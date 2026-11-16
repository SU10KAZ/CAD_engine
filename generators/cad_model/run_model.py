"""Точка входа: <python> -I run_model.py --ifc … --params … --out … (контракт: cad_model/cli.py).

В изолированном режиме (-I) каталог скрипта не попадает в sys.path, поэтому добавляем его сами.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cad_model.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
