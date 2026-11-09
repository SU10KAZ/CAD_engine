"""Independent file/geometry checks. Never approves semantic quantities."""
from __future__ import annotations
import collections
import gzip
import json
from pathlib import Path
import time
from pipeline import ROOT, REGISTER, LAYERS, digest, fitz, ezdxf, render_catalog, write_json
import numpy as np


def main():
    started = time.monotonic()
    records = json.loads(REGISTER.read_text(encoding='utf-8'))
    provenance = json.loads((ROOT / '00_Исходники' / 'Происхождение.json').read_text(encoding='utf-8'))
    source = ROOT / '00_Исходники' / Path(provenance['actual_read_source']).name
    if digest(source) != provenance['source_sha256']:
        raise RuntimeError('Source hash mismatch')
    original = fitz.open(source)
    errors, sheet_results, cad_results = [], [], []
    for record in records:
        if not record['paths'].get('pdf'):
            continue
        path = ROOT / record['paths']['pdf']
        doc = fitz.open(path)
        base = original[record['pdf_page'] - 1]
        result = {'pdf_page': record['pdf_page'], 'single_page': len(doc) == 1,
                  'rotation_preserved': doc[0].rotation == base.rotation,
                  'size_preserved': list(doc[0].rect) == list(base.rect),
                  'native_text_preserved': doc[0].get_text() == base.get_text()}
        factor = 480 / max(base.rect.width, base.rect.height)
        before = base.get_pixmap(matrix=fitz.Matrix(factor, factor), alpha=False)
        after = doc[0].get_pixmap(matrix=fitz.Matrix(factor, factor), alpha=False)
        if before.width != after.width or before.height != after.height:
            result['render_identical'] = False
        else:
            a, b = np.frombuffer(before.samples, dtype=np.uint8), np.frombuffer(after.samples, dtype=np.uint8)
            result['render_identical'] = bool(np.array_equal(a, b))
            result['render_changed_channel_fraction'] = float(np.count_nonzero(a != b) / a.size)
        if not all(result[k] for k in ('single_page','rotation_preserved','size_preserved','native_text_preserved','render_identical')):
            errors.append({'stage':'pdf_split', **result})
        sheet_results.append(result)
        doc.close()
        for view in record.get('views', []):
            cad_path = ROOT / view['paths']['dxf']
            cad = ezdxf.readfile(cad_path)
            audit = cad.audit()
            with gzip.open(ROOT / view['paths']['folder'] / 'Связь_с_PDF.json.gz','rt',encoding='utf-8') as stream:
                mapping = json.load(stream)
            missing, wrong_layer = [], []
            for item in mapping['paths']:
                expected_layer = LAYERS[item['candidate_class']][0]
                for handle in item['handles']:
                    if handle not in cad.entitydb:
                        missing.append(handle)
                    elif cad.entitydb[handle].dxf.layer != expected_layer:
                        wrong_layer.append(handle)
            check = {'pdf_page':record['pdf_page'], 'view':view['view'],
                     'dxf_hash_matches':digest(cad_path)==view['dxf_sha256'], 'audit_errors':len(audit.errors),
                     'audit_fixes':len(audit.fixes), 'missing_source_handles':len(missing),
                     'wrong_source_layers':len(wrong_layer), 'entity_count_matches':len(cad.modelspace())==view['dxf_entities'],
                     'units_match':cad.units==(4 if view['units']=='mm' else 0),
                     'quantities_blocked':view['quantity_release_allowed'] is False,
                     'conversion_error_count':len(view['conversion_errors'])}
            if (not all(check[k] for k in ('dxf_hash_matches','entity_count_matches','units_match','quantities_blocked'))
                    or check['audit_errors'] or check['missing_source_handles'] or check['wrong_source_layers'] or check['conversion_error_count']):
                errors.append({'stage':'cad',**check})
            cad_results.append(check)
            status = ['ПРЕДВАРИТЕЛЬНЫЙ РЕЗУЛЬТАТ', '', record['title'],
                      f"Страница PDF: {record['pdf_page']}; вид: {view['view']}",
                      f"Единицы: {view['units']}; масштаб: {view['calibration']['status']}",
                      'Слои со словом КАНДИДАТЫ требуют проверки принадлежности объектов.',
                      'Ведомости строительных объемов не выпущены.', '', 'Замечания:'] + ['- '+s for s in view['issues']]
            (ROOT / view['paths']['folder'] / 'Статус.txt').write_text('\n'.join(status),encoding='utf-8')
        if len(sheet_results) % 15 == 0:
            print(f'verified PDF {len(sheet_results)}/99, CAD {len(cad_results)}', flush=True)
    number_pages = collections.defaultdict(list)
    for record in records:
        if record['printed_sheet']:
            number_pages[record['printed_sheet']].append(record['pdf_page'])
    duplicates = {k:v for k,v in number_pages.items() if len(v)>1}
    for record in records:
        record['duplicate_printed_sheet_pages'] = duplicates.get(record['printed_sheet'],[])
    selected = [r for r in records if r['selected']]
    views = [v for r in selected for v in r.get('views',[])]
    summary = {'pipeline_version':'0.1.1','source_sha256':provenance['source_sha256'],
               'source_pages':len(records),'selected_plan_sheets':len(selected),
               'completed_plan_sheets':sum(r['status']=='draft_requires_review' for r in selected),
               'plan_views':len(views),'reference_graphic_sheets':len(sheet_results)-len(selected),
               'split_pdf_checks':len(sheet_results),'pdf_pixel_identical':sum(r['render_identical'] for r in sheet_results),
               'dxf_checks':len(cad_results),'dxf_entities_total':sum(v['dxf_entities'] for v in views),
               'cad_conversion_errors':sum(len(v['conversion_errors']) for v in views),
               'calibration_statuses':dict(collections.Counter(v['calibration']['status'] for v in views)),
               'unknown_scale_pages':[r['pdf_page'] for r in selected if any(v['calibration']['status']=='unknown' for v in r.get('views',[]))],
               'failed_pages':[{'pdf_page':r['pdf_page'],'error':r.get('processing_error')} for r in selected if r['status']=='processing_failed'],
               'source_title_caption_conflict_pages':[r['pdf_page'] for r in selected if r.get('source_title_caption_conflict')],
               'duplicate_printed_sheet_numbers':duplicates,
               'quantity_release_allowed':False,'verification_errors':errors,
               'files_and_source_links_verified':not errors and len(cad_results)==len(views),
               'elapsed_seconds':round(time.monotonic()-started,2)}
    write_json(ROOT / '04_Контроль' / 'Проверка_файлов.json', {'summary':summary,'pdf_checks':sheet_results,'cad_checks':cad_results})
    write_json(ROOT / '04_Контроль' / 'Итоги.json',summary)
    write_json(REGISTER,records)
    render_catalog(records)
    lines = ['РЕЗУЛЬТАТ ПЕРВОГО ПРОХОДА АР', '',
             f"Исходник: {summary['source_pages']} страниц. Планов: {len(selected)} листов, {len(views)} видов.",
             f"Созданы DXF: {len(cad_results)}. Сверены отдельные PDF: {len(sheet_results)}.",
             f"Совпадение PDF с исходником при повторном рендере: {summary['pdf_pixel_identical']}/{len(sheet_results)}.",
             f"Ошибки переноса векторных путей: {summary['cad_conversion_errors']}.",
             'Статусы масштаба: '+json.dumps(summary['calibration_statuses'],ensure_ascii=False),
             'Неопределенный масштаб, страницы PDF: '+str(summary['unknown_scale_pages']),
             'Конфликты подписи и штампа, страницы PDF: '+str(summary['source_title_caption_conflict_pages']),
             'Повторяющиеся номера листов исходника: '+json.dumps(duplicates,ensure_ascii=False),
             '', 'СЛОИ ПРЕДВАРИТЕЛЬНЫЕ. ВЫПУСК СТРОИТЕЛЬНЫХ ОБЪЕМОВ ЗАБЛОКИРОВАН.',
             'Техническая целостность CAD не подтверждает строительную классификацию.',
             'Сетевой исходник не удалось сверить. Использована локальная копия, SHA256 указан в Происхождение.json.']
    (ROOT / '04_Контроль' / 'Итоги.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if errors or summary['failed_pages'] or len(selected)!=79 or len(views)!=80:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
