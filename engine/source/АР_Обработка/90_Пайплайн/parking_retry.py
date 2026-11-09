"""PDF-only repair of the parking drawing conventions reported by the reviewer."""
import json
import pipeline as p
from architecture_retry import main as retry


def main():
    latest=json.loads((p.ROOT/'16_Все_планы/Последний_прогон.json').read_text(encoding='utf-8'))
    root=(p.ROOT/latest['report']).parent
    base=json.loads((root/'Прогон.json').read_text(encoding='utf-8'))
    plan={'base_run_id':base['run_id'],'source_sha256':base['source_sha256'],
        'views':[{'page':q['pdf_page'],'view':q['view'],'retry':q['pdf_page']in(49,50),
            'reasons':['reviewer_reported_missing_partitions_storage_doors_gates_and_false_walls']if q['pdf_page']in(49,50)else[]}
            for q in base['jobs']]}
    return retry(workers=2,retry_plan=plan,output_name='21_Паркинги_полнота_ядер',
        scope_label='PDF 49 и 50: монолит, центральные перегородки и двери',
        retry_reason='повторных замечаний: монолит в просмотрщике, перегородки ядер и пропущенные двери')


if __name__=='__main__':main()
