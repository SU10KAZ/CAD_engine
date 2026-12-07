"""Ошибки входа скрипта: код выхода CLI 2 и причина строкой JSON в stderr."""

from __future__ import annotations

EXIT_INPUT = 2


class MonolithError(Exception):
    """Остановка скрипта: `code` уходит в stderr строкой JSON, `exit_code` — код процесса."""

    def __init__(self, code: str, message: str, exit_code: int = EXIT_INPUT) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
