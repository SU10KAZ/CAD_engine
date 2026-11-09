"""Retry only uncalibrated views and retain all other corpus artifacts unchanged."""
from __future__ import annotations
import concurrent.futures as futures
import copy
import datetime
import json
import os
import shutil
from pathlib import Path
import pipeline as p
import architecture_transfer as t
from full_corpus import process_sheet

OUT=p.ROOT/'17_Подтверждение_масштаба'


def main(workers=2):
    previous=json.loads((p.ROOT/'16_Все_планы/Последний_прогон.json').read_text(encoding='utf-8'))
    base_root=(p.ROOT/previous['report']).parent
    base=json.loads((base_root/'Прогон.json').read_text(encoding='utf-8'))
    target_jobs=[q for q in base['jobs']if q.get('current_stage')=='Требуется масштаб']
    pages=sorted({q['pdf_page']for q in target_jobs})
    if not pages:raise RuntimeError('No uncalibrated views in the selected corpus run')
    baseline=json.loads((t.BASE/'Контрольная_версия.json').read_text(encoding='utf-8'))
    before=t.protected_checks(baseline)
    source_sha=p.digest(p.source())
    if source_sha!=base['source_sha256']or source_sha!=baseline['source_sha256']:raise RuntimeError('Source PDF changed')
    run_id=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');root=OUT/run_id;root.mkdir(parents=True)
    engine=t.engine_manifest();p.write_json(root/'Версия_движка.json',engine)
    for relative in engine:
        target=root/'Движок_прогона'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(t.CODE/relative,target)
    retained=[];prefix=Path(os.path.relpath(base_root,root)).as_posix()
    retained_hashes=[]
    for job in base['jobs']:
        if job['pdf_page']in pages:continue
        q=copy.deepcopy(job);q.update(folder=prefix+'/'+q['folder'],reused_unchanged=True,
            source_run_id=base['run_id'],source_engine_manifest_sha256=base['engine_manifest_sha256'])
        retained.append(q)
        for file in (base_root/job['folder']).rglob('*'):
            if file.is_file():retained_hashes.append({'path':file.relative_to(p.ROOT).as_posix(),'sha256':p.digest(file)})
    p.write_json(root/'Сохранённые_результаты.json',retained_hashes)
    records={q['pdf_page']:q for q in json.loads(p.REGISTER.read_text(encoding='utf-8'))}
    metadata={'schema':'ar-scale-recovery-run-v1','run_id':run_id,'started_at':t.now(),'status':'running',
        'pdf_pages':base['pdf_pages'],'computed_pdf_pages':pages,'source_sha256':source_sha,
        'baseline_version':baseline['version'],'engine_manifest_sha256':t.fingerprint(engine),'engine_snapshot':'Движок_прогона',
        'base_run':previous['report'],'base_run_id':base['run_id'],'base_engine_manifest_sha256':base['engine_manifest_sha256'],
        'full_corpus_run':True,'recognition_scope':'only previously uncalibrated views; other views retained by hash',
        'scope_label':f'Повтор {len(target_jobs)} видов · масштаб по размерам PDF',
        'latest_folder':OUT.name,'quantity_release_allowed':False,'require_dimension_verified_scale':True,
        'baseline_check_before':before}
    states={n:[{'pdf_page':n,'view':next(q['view']for q in target_jobs if q['pdf_page']==n),
        'title':records[n]['title'],'folder':'','status':'queued','current_stage':'В очереди','stages':[],'issues':[]}]for n in pages}
    run={**metadata,'jobs':[],'progress':{}};completed=set();base_pages={q['pdf_page']for q in retained}
    def publish():
        for n in states:
            state=root/f'Состояние_PDF_{n:03}.json'
            if state.exists():
                try:states[n]=json.loads(state.read_text(encoding='utf-8'))['jobs']
                except (OSError,json.JSONDecodeError):pass
        recovery=[q for n in sorted(states)for q in states[n]]
        run['jobs']=sorted(retained+recovery,key=lambda q:(q['pdf_page'],q['view']))
        run['progress']={'total_sheets':len(base['pdf_pages']),'completed_sheets':len(base_pages)+len(completed),
            'recovery_total_sheets':len(pages),'recovery_completed_sheets':len(completed),
            'completed_views':len(retained)+sum(q['status']not in('running','queued')for q in recovery)}
        t.save_run(run,root)
    publish()
    try:
        with futures.ProcessPoolExecutor(max_workers=max(1,min(workers,3)))as pool:
            pending={pool.submit(process_sheet,n,records[n],metadata,str(root)):n for n in pages}
            while pending:
                done,_=futures.wait(pending,timeout=3,return_when=futures.FIRST_COMPLETED)
                for future in done:
                    n=pending.pop(future)
                    try:states[n]=future.result()['jobs']
                    except Exception as error:
                        states[n]=[{'pdf_page':n,'view':0,'title':records[n]['title'],'folder':'','status':'error',
                            'current_stage':'Ошибка процесса','error':str(error),'issues':[str(error)],'stages':[]}]
                        p.write_json(root/f'Состояние_PDF_{n:03}.json',{'pdf_page':n,'jobs':states[n]})
                    completed.add(n);print(f'Повтор завершён {len(completed)}/{len(pages)} · PDF {n}',flush=True)
                publish()
        run['baseline_check_after']=t.protected_checks(baseline)
        if any(p.digest(p.ROOT/q['path'])!=q['sha256']for q in retained_hashes):raise RuntimeError('Retained corpus artifacts changed')
        if t.engine_manifest()!=engine:raise RuntimeError('Engine changed during retry')
        recovery=[q for q in run['jobs']if not q.get('reused_unchanged')]
        all_confirmed=True
        for q in recovery:
            file=root/q['folder']/'Масштаб.json'if q.get('folder')else None
            if not file or not file.exists():all_confirmed=False;continue
            certificate=json.loads(file.read_text(encoding='utf-8'))
            if certificate['status']!='dimension_checks_passed':all_confirmed=False
        run['retained_results_unchanged']=True;run['recovered_views_dimension_verified']=all_confirmed
        run['status']='completed_with_errors'if any(q['status']=='error'for q in recovery)else'completed_requires_review'
    except Exception:
        run['status']='error';raise
    finally:
        run['completed_at']=t.now();publish()
    print(json.dumps({'run_id':run_id,'report':str(root/'Проверка_переноса.html'),
        'retried_sheets':len(completed),'all_target_scales_confirmed':run.get('recovered_views_dimension_verified'),
        'corpus_cad_views':sum('dataset_id'in q for q in run['jobs']),
        'remaining_scale_views':sum(q.get('current_stage')=='Требуется масштаб'for q in run['jobs']),
        'errors':sum(q['status']=='error'for q in run['jobs'])},ensure_ascii=False),flush=True)
    return run


if __name__=='__main__':main()
