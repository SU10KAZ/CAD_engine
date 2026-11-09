"""Version-bound human review of element examples; no implicit batch approval."""
from __future__ import annotations
import hashlib
import json
import re

DECISIONS={'accept','wrong_type','wrong_boundary','not_object','unsure'}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
                                    separators=(',',':')).encode('utf-8')).hexdigest()


def case_digest(case):
    return fingerprint({k:v for k,v in case.items() if k not in ('digest','images','preview','sequence','preview_rotation_deg','variant_occurrences')})


def validate_review(bundle, dataset, cases, class_ids):
    """Validate the entire import before writing any decisions."""
    if bundle.get('schema')!='ar-element-review-v1' or bundle.get('dataset_id')!=dataset['id']:
        raise ValueError('Файл подтверждений относится к другому набору карточек')
    if bundle.get('source_sha256')!=dataset['source_sha256']:
        raise ValueError('Исходный PDF изменился')
    by_id={case['id']:case for case in cases}
    rows=bundle.get('decisions')
    if not isinstance(rows,list):
        raise ValueError('Нет списка решений')
    seen=set()
    for row in rows:
        case=by_id.get(row.get('case_id'))
        if not case or row['case_id'] in seen or row.get('case_digest')!=case['digest']:
            raise ValueError('Неизвестная, повторная или устаревшая карточка')
        seen.add(row['case_id'])
        if row.get('decision') not in DECISIONS or not isinstance(row.get('reviewer'),str) or not row['reviewer'].strip():
            raise ValueError('Нужно решение и имя проверяющего')
        checks=row.get('checks',{})
        if not isinstance(checks,dict) or any(type(checks.get(k)) is not bool for k in ('type','boundary','composition')):
            raise ValueError('Нужны три отдельных признака проверки')
        if row['decision']=='accept' and not checks['type']:
            raise ValueError('Подтверждение требует проверки типа')
        if case['scope'] in ('context_only','text_only') and (checks['boundary'] or checks['composition']):
            raise ValueError('Карточка показывает только контекст/надпись, а не границы целого объекта')
        if row.get('target_class') and row['target_class'] not in class_ids:
            raise ValueError('Неизвестный исправленный класс')
        if row['decision']=='wrong_type' and not row.get('target_class') and not row.get('note','').strip():
            raise ValueError('Укажите правильный тип или пояснение')
    return rows


def readiness(classes,cases,decisions,validation_runs,policy):
    by_case={case['id']:case for case in cases}
    valid={row['case_id']:row for row in decisions if row['case_id'] in by_case and
           row.get('case_digest')==by_case[row['case_id']]['digest']}
    output=[]
    for item in classes:
        own=[case for case in cases if case['class_id']==item['id']]
        accepted=[case for case in own if case['id'] in valid and valid[case['id']]['decision']=='accept']
        full=[case for case in accepted if all(valid[case['id']]['checks'].values()) and
              case['scope'] not in ('context_only','text_only')]
        defects=[case['id'] for case in own if case['id'] in valid and
                 valid[case['id']]['decision'] in ('wrong_type','wrong_boundary','not_object')]
        # Held-out results must refer to exactly this revision and reviewed ground truth.
        runs=[r for r in validation_runs if r.get('template_id')==item['id'] and
              r.get('template_digest')==item['digest'] and r.get('reviewed_ground_truth') is True and
              r.get('reviewer') and r.get('false_positives')==0 and r.get('false_negatives')==0 and
              r.get('boundary_errors')==0 and r.get('cases_passed',0)>0 and r.get('source_sha256') and r.get('project_id') and
              re.fullmatch('[0-9a-f]{64}',str(r.get('report_sha256','')))]
        runs=list({r['report_sha256']:r for r in runs}.values())
        docs={c['source_sha256'] for c in full}|{r['source_sha256'] for r in runs}
        projects={c['project_id'] for c in full}|{r['project_id'] for r in runs}
        negatives=sum(r.get('negative_cases_passed',0) for r in runs)
        positive_count=len(full)+sum(r.get('positive_cases_passed',0) for r in runs)
        variants={c.get('variant',item['id']) for c in own if c['scope'] not in ('context_only','text_only')}
        covered={c.get('variant',item['id']) for c in full}|{v for r in runs for v in r.get('covered_variants',[])}
        pending_variants=sorted(variants-covered)
        reasons=[]
        if not item['scanner_implemented']:reasons.append('Нужен сканер границ целого объекта')
        if positive_count<policy['minimum_fully_reviewed_examples']:reasons.append('Не подтверждены тип, границы и состав примеров')
        if len(docs)<policy['minimum_distinct_pdfs']:reasons.append('Нет проверки на другом PDF')
        if len(projects)<policy['minimum_distinct_projects']:reasons.append('Нет проверки на другом объекте')
        if negatives<policy['minimum_held_out_negatives']:reasons.append('Нет пройденных отрицательных примеров')
        if pending_variants:reasons.append('Не подтверждены наблюдаемые варианты')
        if defects:reasons.append('Есть неустраненные замечания к текущей версии')
        output.append({'class_id':item['id'],'examples':len(own),'accepted_types':len(accepted),
                       'fully_reviewed_examples':positive_count,'unresolved_defects':defects,
                       'distinct_pdfs':len(docs),'distinct_projects':len(projects),
                       'held_out_negative_passes':negatives,'batch_ready':not reasons,'reasons':reasons})
    return output
