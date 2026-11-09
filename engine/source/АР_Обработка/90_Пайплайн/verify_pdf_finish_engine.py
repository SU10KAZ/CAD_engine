"""Separate evaluation. Reference labels are loaded only after PDF predictions exist."""
from __future__ import annotations
import argparse
import collections
import gzip
import json
import sys
from pathlib import Path
import pipeline as p
from catalog_review import fingerprint
from verify_dwg import canonical_line
from plan_layers import OUT,analyze
from report_layout import artifact_path


def evaluate(run=False):
    guard={'active':False,'blocked_reads':[],'input_paths':set()}
    def audit(event,args):
        if event!='open'or not guard['active']or not args or not isinstance(args[0],(str,bytes)):return
        path=str(args[0]);lower=path.lower()
        mode=args[1]if len(args)>1 else None
        reading=mode is None or 'r'in str(mode)or '+'in str(mode)
        if not reading:return
        if lower.endswith(('.dwg','.dxf'))or '05_разбор_тонких_слоев'in lower:
            guard['blocked_reads'].append(path);raise PermissionError('Reference CAD/labels are forbidden during recognition')
        if str(p.ROOT).lower()in lower:guard['input_paths'].add(path)
    if run:
        sys.addaudithook(audit);guard['active']=True
        try:data=analyze()
        finally:guard['active']=False
    else:
        with gzip.open(artifact_path(OUT,'Геометрия_и_происхождение.json.gz'),'rt',encoding='utf-8')as stream:data=json.load(stream)
    prediction_digest=fingerprint(data['finish_detection'])
    reference_path=p.ROOT/'07_Полный_проход_пилота/05_Разбор_тонких_слоев/Разбор_53_контуров.json'
    reference=json.loads(reference_path.read_text(encoding='utf-8'))
    def key(row):return row['source_path'],row['part'],canonical_line(row['points'])
    expected={key(row):row for row in reference['thin_contours']}
    results=data['finish_detection']['classified'];errors=[];matrix=collections.Counter()
    for row in results:
        truth=expected.get(key(row));actual=row['classification'];target=truth['proposed_class']if truth else'missing_reference'
        matrix[(target,actual)]+=1
        if target!=actual:errors.append({'candidate':row['candidate_id'],'expected':target,'actual':actual})
    missing=set(expected)-{key(row)for row in results}
    with gzip.open(p.ROOT/'07_Полный_проход_пилота/Геометрия_и_происхождение.json.gz','rt',encoding='utf-8')as stream:before=json.load(stream)
    unchanged={key:fingerprint(before[key])==fingerprint(data[key])for key in('cladding','insulation','monolith','masonry','wall_contours','profiles','screens','shared','doors','door_lines','openings')}
    overlaps={key:data['summary'][key]for key in('plaster_inside_host_mm2','boards_inside_host_mm2','core_inside_insulation_mm2')}
    report={'evaluation_kind':'regression against 53 previously reviewed candidates; not independent new-project validation',
        'source_sha256':data['summary']['source_sha256'],'prediction_sha256':prediction_digest,
        'reference_sha256':p.digest(reference_path),'reference_loaded_after_prediction':True,
        'candidates':len(results),'matched':len(results)-len(errors),'mismatches':errors,'missing_reference_candidates':len(missing),
        'confusion_matrix':[{'expected':a,'actual':b,'count':n}for(a,b),n in sorted(matrix.items())],
        'unchanged_existing_geometry':unchanged,'material_area_overlap_mm2':overlaps,
        'reference_reads_forbidden_during_run':run,'blocked_reference_reads':guard['blocked_reads'],
        'runtime_project_input_paths':sorted(guard['input_paths']),
        'new_project_validation_passed':False,'quantity_release_allowed':False}
    p.write_json(artifact_path(OUT,'Проверка_PDF_движка.json'),report)
    if errors or missing or not all(unchanged.values())or any(value>.001 for value in overlaps.values()):raise RuntimeError('PDF engine regression failed; inspect report')
    print(json.dumps({'matched':report['matched'],'candidates':len(results),'existing_geometry_unchanged':all(unchanged.values()),
                      'native_reference_reads_forbidden':run,'new_project_validation_passed':False},ensure_ascii=False),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-guarded',action='store_true')
    evaluate(parser.parse_args().run_guarded)
