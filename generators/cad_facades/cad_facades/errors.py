"""Ошибки скрипта с кодами выхода CLI и замечания результата."""

from __future__ import annotations

from dataclasses import dataclass

EXIT_INPUT = 2


class FacadesError(Exception):
    """Остановка скрипта: `code` уходит в stderr строкой JSON, `exit_code` — код процесса."""

    def __init__(self, code: str, message: str, exit_code: int = EXIT_INPUT) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code


@dataclass(frozen=True)
class Issue:
    """Замечание: код, текст, страница и, если есть, область в долях отображаемой страницы."""

    code: str
    message: str
    page_index: int | None = None
    bbox: tuple[float, float, float, float] | None = None

    def out(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "page_index": self.page_index,
            "bbox": None if self.bbox is None else [round(v, 5) for v in self.bbox],
        }
