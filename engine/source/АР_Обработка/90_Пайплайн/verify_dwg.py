"""Reopen DWG through local reverse conversion and compare CAD geometry."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import time
from pipeline import ROOT, REGISTER, digest, ezdxf, render_catalog, write_json


def rounded_point(values):
    return tuple(round(float(v),3) for v in values)


def canonical_line(points, closed=False):
    points = tuple(rounded_point(tuple(p)[:2]) for p in points)
    if len(points)>1 and points[0]==points[-1]:
        points = points[:-1]
        closed = True
    if not points:
        return ()
    if not closed:
        return min(points, points[::-1])
    variants = []
    for seq in (points,points[::-1]):
        minimum = min(seq)
        for index,p in enumerate(seq):
            if p==minimum:
                variants.append(seq[index:]+seq[:index])
    return min(variants)


def geometry_counter(doc,ignore_layers=False):
    result = collections.Counter()
    def primitives(entities):
        for entity in entities:
            if entity.dxftype()=='INSERT':
                yield from primitives(entity.virtual_entities())
            else:
                yield entity
    for entity in primitives(doc.modelspace()):
        kind = entity.dxftype()
        if kind=='LINE':
            data = canonical_line([entity.dxf.start,entity.dxf.end])
        elif kind=='LWPOLYLINE':
            data = canonical_line(list(entity.get_points('xy')),entity.closed)
        elif kind=='HATCH':
            data = tuple(sorted(canonical_line(list(path.vertices),True) for path in entity.paths))
        elif kind=='TEXT':
            data = (entity.dxf.text,rounded_point(entity.dxf.insert),round(entity.dxf.height,3),round(entity.dxf.rotation % 360,3))
        else:
            raise ValueError(f'Unexpected modelspace entity type: {kind}')
        encoded = json.dumps([kind,'' if ignore_layers else entity.dxf.layer,data],ensure_ascii=False,separators=(',',':')).encode('utf-8')
        result[hashlib.sha256(encoded).hexdigest()] += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pages',nargs='*',type=int)
    parser.add_argument('--no-register-update',action='store_true')
    args = parser.parse_args()
    pilot=json.loads((ROOT/'90_Пайплайн'/'Пилот.json').read_text(encoding='utf-8'))
    if not pilot['batch_enabled']:
        args.pages=[pilot['active_pdf_page']]
    records = json.loads(REGISTER.read_text(encoding='utf-8'))
    stage = ROOT / '90_Пайплайн' / '_dwg_batch'
    output = stage / 'roundtrip'
    output.mkdir(parents=True,exist_ok=True)
    converter = Path('C:/Program Files/ODA/ODAFileConverter 27.1.0/ODAFileConverter.exe')
    command = [str(converter),str(stage/'out'),str(output),'ACAD2018','DXF','0','1','*.dwg']
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    started = time.monotonic()
    with (ROOT/'04_Контроль'/'DWG_обратная_проверка.log').open('w',encoding='utf-8') as stream:
        result = subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,startupinfo=startup,
                                creationflags=subprocess.CREATE_NO_WINDOW,timeout=1200)
    if result.returncode:
        raise RuntimeError(f'DWG reverse conversion failed: {result.returncode}')
    checks, errors = [], []
    for record in records:
        if not record['selected'] or (args.pages and record['pdf_page'] not in args.pages):
            continue
        for view in record.get('views',[]):
            original_path = ROOT/view['paths']['dxf']
            dwg_path = ROOT/view['paths']['folder']/'План_слои.dwg'
            reversed_path = output/f"p{record['pdf_page']:03}_v{view['view']:02}.dxf"
            if not dwg_path.exists() or not reversed_path.exists():
                errors.append({'pdf_page':record['pdf_page'],'view':view['view'],'error':'DWG or reversed DXF missing'})
                continue
            original, reopened = ezdxf.readfile(original_path), ezdxf.readfile(reversed_path)
            audit = reopened.audit()
            a, b = geometry_counter(original), geometry_counter(reopened)
            check = {'pdf_page':record['pdf_page'],'view':view['view'],
                     'entity_count_preserved':len(original.modelspace())==len(reopened.modelspace()),
                     'geometry_and_layers_preserved_to_0_001mm':a==b,
                     'unmatched_original_entities':sum((a-b).values()),'unmatched_reopened_entities':sum((b-a).values()),
                     'units_preserved':original.units==reopened.units,
                     'source_handles_preserved':{e.dxf.handle for e in original.modelspace()}=={e.dxf.handle for e in reopened.modelspace()},
                     'audit_errors':len(audit.errors),'audit_fixes':len(audit.fixes),
                     'dwg_sha256':digest(dwg_path),'quantity_release_allowed':False}
            passed = all(check[k] for k in ('entity_count_preserved','geometry_and_layers_preserved_to_0_001mm','units_preserved','source_handles_preserved')) and not audit.errors
            if not passed:
                errors.append(check)
            view['dwg_roundtrip'] = check
            view['dwg_status'] = 'roundtrip_geometry_checked_semantics_unverified' if passed else 'roundtrip_needs_review'
            checks.append(check)
            if not args.no_register_update:
                write_json(ROOT/view['paths']['folder']/'Проверка.json',view)
        if not args.no_register_update:
            write_json(ROOT/record['paths']['folder']/'Лист.json',record)
        if len(checks) and len(checks)%15==0:
            print(f'DWG verified {len(checks)}',flush=True)
    report = {'files':len(checks),'all_passed':not errors,'errors':errors,'checks':checks,
              'comparison_tolerance_mm':.001,'note':'Serialization comparison tolerance, not accuracy of the source drawing',
              'elapsed_seconds':round(time.monotonic()-started,2)}
    write_json(ROOT/'04_Контроль'/'Проверка_DWG.json',report)
    if not args.no_register_update:
        write_json(REGISTER,records)
        render_catalog(records)
    print(json.dumps({'files':len(checks),'errors':len(errors),'seconds':report['elapsed_seconds']},ensure_ascii=False),flush=True)
    if errors:
        print(json.dumps(errors[:3],ensure_ascii=False,indent=2))
        raise SystemExit(1)


if __name__=='__main__':
    main()
