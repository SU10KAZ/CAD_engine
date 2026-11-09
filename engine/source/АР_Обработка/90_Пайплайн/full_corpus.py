"""All registered plan sheets, isolated workers and real per-view event states."""
from __future__ import annotations
import contextlib
import concurrent.futures as futures
import datetime
import json
import shutil
import traceback
import faulthandler
from pathlib import Path
import pipeline as p
import architecture_transfer as t

OUT=p.ROOT/'16_Все_планы'


def process_sheet(number,record,metadata,root_string):
    root=Path(root_string);run={**metadata,'jobs':[],'_worker_page':number}
    with (root/f'Журнал_PDF_{number:03}.txt').open('w',encoding='utf-8')as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        if metadata.get('profile_long_stages'):faulthandler.dump_traceback_later(60,repeat=True,file=log)
        try:
            with p.fitz.open(p.source())as pdf:
                page=pdf[number-1];drawings=page.get_drawings()
                regions=t.locate_regions(page,drawings,split='антресоли'in record['title'].lower())
                for view,region in enumerate(regions,1):t.run_view(page,drawings,record,region,view,run,root)
        except Exception as error:
            traceback.print_exc()
            run['jobs'].append({'pdf_page':number,'view':0,'title':record['title'],'folder':'','status':'error',
                'current_stage':'Выделение области','error':str(error),'issues':[str(error)],
                'stages':[{'key':'regions','title':'Область плана','status':'error'}]})
        if metadata.get('profile_long_stages'):faulthandler.cancel_dump_traceback_later()
        t.save_run(run,root)
    return {'pdf_page':number,'jobs':run['jobs']}


def main(workers=2):
    config=json.loads((t.CODE/'Пилот.json').read_text(encoding='utf-8'))
    if not config['transfer_validation'].get('full_corpus_run_enabled'):raise RuntimeError('Full corpus validation is disabled')
    records=[q for q in json.loads(p.REGISTER.read_text(encoding='utf-8'))if q['selected']]
    if not records:raise RuntimeError('No selected plan sheets')
    baseline=json.loads((t.BASE/'Контрольная_версия.json').read_text(encoding='utf-8'));before=t.protected_checks(baseline)
    run_id=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');root=OUT/run_id;root.mkdir(parents=True)
    engine=t.engine_manifest();p.write_json(root/'Версия_движка.json',engine)
    for relative in engine:
        target=root/'Движок_прогона'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(t.CODE/relative,target)
    metadata={'schema':'ar-full-corpus-run-v1','run_id':run_id,'started_at':t.now(),'status':'running',
        'pdf_pages':[q['pdf_page']for q in records],'source_sha256':p.digest(p.source()),
        'baseline_version':baseline['version'],'engine_manifest_sha256':t.fingerprint(engine),
        'engine_snapshot':'Движок_прогона','quantity_release_allowed':False,'full_corpus_run':True,
        'latest_folder':OUT.name,'baseline_check_before':before}
    if metadata['source_sha256']!=baseline['source_sha256']:raise RuntimeError('Source differs from accepted project PDF')
    states={q['pdf_page']:[{'pdf_page':q['pdf_page'],'view':0,'title':q['title'],'folder':'','status':'queued',
                          'current_stage':'В очереди','stages':[],'issues':[]}]for q in records}
    run={**metadata,'jobs':[],'progress':{'total_sheets':len(records),'completed_sheets':0}}
    completed=set()
    def publish():
        for n in states:
            state=root/f'Состояние_PDF_{n:03}.json'
            if state.exists():
                try:states[n]=json.loads(state.read_text(encoding='utf-8'))['jobs']
                except (OSError,json.JSONDecodeError):pass
        run['jobs']=[job for n in sorted(states)for job in states[n]]
        run['progress'].update(completed_sheets=len(completed),completed_views=sum(j['status']not in('running','queued')for j in run['jobs']))
        t.save_run(run,root)
    publish()
    try:
        with futures.ProcessPoolExecutor(max_workers=max(1,min(workers,3)))as pool:
            pending={pool.submit(process_sheet,q['pdf_page'],q,metadata,str(root)):q for q in records}
            while pending:
                done,_=futures.wait(pending,timeout=3,return_when=futures.FIRST_COMPLETED)
                for future in done:
                    record=pending.pop(future);n=record['pdf_page']
                    try:states[n]=future.result()['jobs']
                    except Exception as error:
                        states[n]=[{'pdf_page':n,'view':0,'title':record['title'],'folder':'','status':'error',
                            'current_stage':'Ошибка процесса','error':str(error),'issues':[str(error)],'stages':[]}]
                        p.write_json(root/f'Состояние_PDF_{n:03}.json',{'pdf_page':n,'jobs':states[n]})
                    completed.add(n);print(f'Завершено листов {len(completed)}/{len(records)} · PDF {n}',flush=True)
                publish()
        run['baseline_check_after']=t.protected_checks(baseline)
        if t.engine_manifest()!=engine:raise RuntimeError('Engine changed during full corpus run')
        run['status']='completed_with_errors'if any(q['status']=='error'for q in run['jobs'])else'completed_requires_review'
    except Exception:
        run['status']='error';raise
    finally:
        run['completed_at']=t.now();publish()
    summary={'run_id':run_id,'report':str((root/'Проверка_переноса.html').relative_to(p.ROOT)),
        'sheets_attempted':len(completed),'selected_sheets':len(records),'views':len(run['jobs']),
        'views_with_cad':sum('dataset_id'in q for q in run['jobs']),'errors':sum(q['status']=='error'for q in run['jobs']),
        'requires_scale':sum(q.get('current_stage')=='Требуется масштаб'for q in run['jobs']),
        'quantity_release_allowed':False,'all_selected_sheets_attempted':len(completed)==len(records),
        'baseline_preserved':run.get('baseline_check_after',{}).get('unchanged',False)}
    p.write_json(root/'Итог_всех_планов.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
    return run


if __name__=='__main__':main()
