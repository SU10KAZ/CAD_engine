"""Source-bound repair plan for door frames, apertures and unresolved public rooms."""
import json
import pipeline as p
from architecture_retry import main as retry


def main():
    plan=json.loads((p.PROJECT/'_work/openings39/retry_plan.json').read_text(encoding='utf-8'))
    return retry(workers=3,retry_plan=plan,output_name='19_Коробки_проемы_МОП',
        scope_label='коробки, проёмы и границы МОП',
        retry_reason='уточнения коробок, контуров проёмов и границ МОП')


if __name__=='__main__':main()
