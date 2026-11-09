"""Start the local PDF upload and monitoring page."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from monitor_http import serve
from document_inventory import document_inventory
from engine_version import current_revision
from worker import OPERATOR_ENV, QUOTA_ENV, verify_quota


def main():
    here = Path(__file__).resolve().parent
    project = here.parents[1]
    parser = argparse.ArgumentParser(description='Локальная загрузка PDF и очередь проекта.')
    parser.add_argument('--port', type=int, default=8765, help='Порт localhost. 0 выбирает свободный порт.')
    parser.add_argument('--jobs-dir', type=Path, default=project / 'Задания_PDF')
    parser.add_argument('--quota-receipt', type=Path, help='Свежая проверка Codex для допуска CAD-обработки.')
    parser.add_argument('--operator-uploads', action='store_true',
                        help='Запускать обработку только по локальной загрузке или кнопке пользователя.')
    args = parser.parse_args()
    if args.quota_receipt and args.operator_uploads:
        parser.error('Выберите один режим допуска.')
    if not 0 <= args.port <= 65535:
        parser.error('Порт должен быть в диапазоне 0–65535.')
    os.environ.pop(QUOTA_ENV, None)
    os.environ.pop(OPERATOR_ENV, None)
    if args.operator_uploads:
        os.environ[OPERATOR_ENV] = str(args.jobs_dir.resolve())
    if args.quota_receipt:
        os.environ[QUOTA_ENV] = str(args.quota_receipt.resolve())
        try:
            verify_quota()
        except ValueError as error:
            parser.error(str(error))
    serve(args.jobs_dir.resolve(), here / 'worker.py', args.port,
          processing_enabled=bool(args.quota_receipt or args.operator_uploads), inspect_document=document_inventory,
          revision=current_revision)


if __name__ == '__main__':
    main()
