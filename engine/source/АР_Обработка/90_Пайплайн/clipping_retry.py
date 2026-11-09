"""Repeat user-reported parking and ground-floor views with native PDF clips."""
import json
import pipeline as p
from architecture_retry import main as retry


def main():
    latest=json.loads((p.ROOT/'16_Все_планы/Последний_прогон.json').read_text(encoding='utf-8'))
    root=(p.ROOT/latest['report']).parent;base=json.loads((root/'Прогон.json').read_text(encoding='utf-8'))
    plan={'base_run_id':base['run_id'],'source_sha256':base['source_sha256'],
        'views':[{'page':j['pdf_page'],'view':j['view'],'retry':j['pdf_page']in(49,50,52,54),
            'reasons':['actual_pdf_clip_geometry_and_source_quantized_door_symbols']if j['pdf_page']in(49,50,52,54)else[]}
            for j in base['jobs']]}
    return retry(workers=2,retry_plan=plan,output_name='22_Клиппинг_и_двери',
        scope_label='PDF 49, 50, 52, 54: обрезка PDF и двери',
        retry_reason='учёта реальных обрезающих контуров PDF и точности исходных дверных дуг')


if __name__=='__main__':main()
