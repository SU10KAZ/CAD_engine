from hashlib import sha256
from pathlib import Path
import json
import sys

AR = Path(__file__).resolve().parents[2]


def document_inventory(path, source_sha, *, ar=AR):
    """Return page records bound to this document. Old registered inputs keep their plan registry."""
    origin = json.loads((ar / '00_Исходники/Происхождение.json').read_text(encoding='utf-8-sig'))
    if source_sha == origin['source_sha256']:
        rows = json.loads((ar / '01_Реестр/Реестр.json').read_text(encoding='utf-8-sig'))
        if not all(row['source_sha256'] == source_sha for row in rows):
            raise ValueError('Реестр зарегистрированного PDF относится к другой редакции.')
        pages = [{k: row[k] for k in ('pdf_page', 'title', 'kind', 'selected', 'scale_labels', 'printed_sheet') if k in row}
                 for row in rows]
        return {'schema':'local-pdf-inventory-v1', 'source_sha256': source_sha,
                'source_kind':'registered', 'page_count':len(pages), 'pages':pages}

    dependency_dir = str(ar.parent / '_work/.deps')
    if dependency_dir not in sys.path:
        sys.path.insert(0, dependency_dir)
    from intake_profile import inspect_pdf
    result = inspect_pdf(Path(path))
    return {**result, 'schema':'local-pdf-inventory-v1', 'source_sha256':source_sha, 'source_kind':'native_text'}


def selected_pages(inventory):
    return [r['pdf_page'] for r in inventory['pages'] if r['selected']]
