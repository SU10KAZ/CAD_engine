"""Local format serialization only; no remote conversion or recognition."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
from pipeline import ROOT, REGISTER, digest, render_catalog, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pages', nargs='*', type=int)
    parser.add_argument('--converter', type=Path, default=Path('C:/Program Files/ODA/ODAFileConverter 27.1.0/ODAFileConverter.exe'))
    parser.add_argument('--no-register-update', action='store_true')
    args = parser.parse_args()
    pilot=json.loads((ROOT/'90_Пайплайн'/'Пилот.json').read_text(encoding='utf-8'))
    if not pilot['batch_enabled']:
        if args.pages and any(n!=pilot['active_pdf_page'] for n in args.pages):
            raise RuntimeError('Batch processing paused; only pilot is allowed')
        args.pages=[pilot['active_pdf_page']]
    if not args.converter.is_file():
        raise FileNotFoundError('Installed local DWG format converter not found')
    records = json.loads(REGISTER.read_text(encoding='utf-8'))
    selected = [(r,v) for r in records if r['selected'] and (not args.pages or r['pdf_page'] in args.pages) for v in r.get('views', [])]
    stage = ROOT / '90_Пайплайн' / '_dwg_batch'
    incoming, outgoing = stage / 'in', stage / 'out'
    incoming.mkdir(parents=True, exist_ok=True)
    outgoing.mkdir(parents=True, exist_ok=True)
    jobs = []
    for record, view in selected:
        source = ROOT / view['paths']['dxf']
        if digest(source) != view['dxf_sha256']:
            raise RuntimeError(f'DXF changed after verification: {source}')
        stem = f"p{record['pdf_page']:03}_v{view['view']:02}"
        copy = incoming / (stem + '.dxf')
        if not copy.exists() or digest(copy) != view['dxf_sha256']:
            shutil.copy2(source, copy)
        jobs.append((record, view, stem))
    if not jobs:
        raise RuntimeError('No completed DXF views to convert')
    command = [str(args.converter), str(incoming), str(outgoing), 'ACAD2018', 'DWG', '0', '1', '*.dxf']
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    started = time.monotonic()
    log = ROOT / '04_Контроль' / 'DWG_конвертация.log'
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, startupinfo=startup,
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=1200)
    results = []
    for record, view, stem in jobs:
        converted = outgoing / (stem + '.dwg')
        if not converted.is_file():
            results.append({'pdf_page': record['pdf_page'], 'view': view['view'], 'status': 'missing'})
            continue
        signature = converted.open('rb').read(6).decode('ascii', errors='replace')
        if signature != 'AC1032':
            raise RuntimeError(f'Unexpected DWG signature: {signature}')
        destination = ROOT / view['paths']['folder'] / 'План_слои.dwg'
        shutil.copy2(converted, destination)
        view['paths']['dwg'] = str(destination.relative_to(ROOT))
        view['dwg_sha256'] = digest(destination)
        view['dwg_status'] = 'format_created_roundtrip_pending'
        results.append({'pdf_page': record['pdf_page'], 'view': view['view'], 'status': 'created',
                        'sha256': view['dwg_sha256'], 'path': str(destination.relative_to(ROOT))})
        if not args.no_register_update:
            write_json(ROOT / view['paths']['folder'] / 'Проверка.json', view)
            write_json(ROOT / record['paths']['folder'] / 'Лист.json', record)
    report = {'purpose': 'local DXF to DWG format conversion; no recognition', 'command': command,
              'converter_exit_code': result.returncode, 'elapsed_seconds': round(time.monotonic()-started,2), 'files': results}
    write_json(ROOT / '04_Контроль' / 'Преобразование_DWG.json', report)
    if not args.no_register_update:
        write_json(REGISTER, records)
        render_catalog(records)
    print(json.dumps({'returncode': result.returncode, 'files': len(results), 'created': sum(r['status']=='created' for r in results),
                      'seconds': report['elapsed_seconds']}, ensure_ascii=False), flush=True)
    if result.returncode or any(r['status'] != 'created' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
