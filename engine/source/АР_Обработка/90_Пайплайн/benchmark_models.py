"""Score the approved four-image pilot, never send additional material."""
from __future__ import annotations
import collections
import hashlib
import json
from pathlib import Path
import re
from pipeline import ROOT, write_json

EXPECTED = {
    51: {'kind': 'notes', 'boxes': [], 'floor': None, 'heights': []},
    54: {'kind': 'floor_plan', 'boxes': [[.10,.14,.39,.70],[.46,.14,.74,.70]], 'floor': 1, 'heights': [1.0,1.05,5.55]},
    57: {'kind': 'floor_plan', 'boxes': [[.14,.10,.32,.86]], 'floor': 2, 'heights': [9.0,9.3]},
    69: {'kind': 'floor_plan', 'boxes': [[.16,.07,.66,.45]], 'floor': 2, 'heights': [8.0]},
}


def iou(a, b):
    intersection = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0


def main():
    reports = []
    for path in sorted((ROOT / '04_Контроль' / 'Нейросеть').glob('*/*/run.json')):
        run = json.loads(path.read_text(encoding='utf-8'))
        if run['status'] != 'completed':
            continue
        answer = json.loads((ROOT / run['answer']).read_text(encoding='utf-8'))
        correct_kinds, counts, overlaps, issues = 0, 0, [], []
        for result in answer['sheets']:
            expected = EXPECTED[result['pdf_page']]
            correct_kinds += result['kind'] == expected['kind']
            counts += len(result['plan_regions']) == len(expected['boxes'])
            for box in expected['boxes']:
                overlaps.append(max((iou(box, b) for b in result['plan_regions']), default=0))
            for value in re.findall(r'\+\s*(\d+[,.]\d+)', result['title']):
                if not any(abs(float(value.replace(',','.')) - n) < .001 for n in expected['heights']):
                    issues.append({'pdf_page': result['pdf_page'], 'type': 'incorrect_height_in_model_title', 'value': value})
            floor = re.search(r'План\s+(\d+)\s+этажа', result['title'], re.I)
            if floor and int(floor.group(1)) != expected['floor']:
                issues.append({'pdf_page': result['pdf_page'], 'type': 'incorrect_floor_in_model_title', 'value': floor.group(1)})
        reports.append({'model': run['model'], 'sample_size': len(EXPECTED), 'kind_correct': correct_kinds,
                        'region_count_correct': counts, 'mean_region_iou_against_coarse_human_boxes': sum(overlaps)/len(overlaps),
                        'elapsed_seconds': run['elapsed_seconds'], 'critical_text_issues': issues,
                        'run_manifest': str(path.relative_to(ROOT))})
    eligible = [r for r in reports if r['kind_correct'] == 4 and r['region_count_correct'] == 4]
    primary = min(eligible, key=lambda r:r['elapsed_seconds'])['model'] if eligible else None
    report = {'scope': 'four_approved_thumbnails_only', 'human_reference': EXPECTED, 'models': reports,
              'provisional_triage_model': primary, 'selection_rule': 'all four sheet kinds and region counts correct, then lower measured latency',
              'exact_text_source': 'native PDF text; conflicts remain unresolved',
              'limitations': ['Четыре миниатюры не являются статистически достаточным тестом.',
                             'IoU использует приблизительные, вручную проверенные области.',
                             'Обе модели ошиблись в мелком тексте; выпуск точных величин по ответу модели запрещен.']}
    write_json(ROOT / '04_Контроль' / 'Сравнение_моделей.json', report)
    approval = {'approved_by_user': True, 'purpose': 'compare gpt-6-luna and gpt-6.1-sol on four thumbnails',
                'destination': 'OpenAI via authenticated Codex CLI', 'approved_models': ['gpt-6-luna','gpt-6.1-sol'],
                'images': [{'pdf_page': n, 'path': f'01_Реестр/Миниатюры/p{n:03}.png',
                            'sha256': hashlib.sha256((ROOT / f'01_Реестр/Миниатюры/p{n:03}.png').read_bytes()).hexdigest()} for n in EXPECTED]}
    write_json(ROOT / '04_Контроль' / 'Нейросеть' / 'Разрешенные_изображения.json', approval)
    text = ['СРАВНЕНИЕ МОДЕЛЕЙ: ПИЛОТ', '', 'Материал: только четыре разрешенные миниатюры PDF 51, 54, 57, 69.',
            'Проверено человеком: тип листа, число основных планов, приблизительные границы.', '']
    for r in reports:
        text.extend([f"{r['model']}: типы {r['kind_correct']}/4, число областей {r['region_count_correct']}/4, время {r['elapsed_seconds']} с.",
                     f"Критичные ошибки мелкого текста: {len(r['critical_text_issues'])}."])
    text.extend(['', f'Предварительный выбор для грубой классификации: {primary}.',
                 'Геометрию извлекает локальный код. Точные подписи берутся из PDF.',
                 'Выбор модели предварительный: требуется отдельный эталонный набор для каждой следующей задачи.',
                 'Другие изображения автоматически не передаются.'])
    (ROOT / '04_Контроль' / 'Сравнение_моделей.txt').write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
