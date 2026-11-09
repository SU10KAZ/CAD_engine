"""Repeat affected source views after a corpus-wide template audit."""
from __future__ import annotations
import concurrent.futures as futures
import copy,datetime,gzip,json,os,shutil
from pathlib import Path
import pipeline as p
import architecture_transfer as t
from full_corpus import process_sheet
OUT=p.ROOT/'18_Полнота_архитектуры'


def main(workers=2,*,retry_plan=None,output_name=None,scope_label=None,retry_reason=None):
    previous=json.loads((p.ROOT/'16_Все_планы/Последний_прогон.json').read_text(encoding='utf-8'))
    if retry_plan and retry_plan.get('base_report'):
        previous={**previous,'report':retry_plan['base_report']}
    base_root=(p.ROOT/previous['report']).parent
    base=json.loads((base_root/'Прогон.json').read_text(encoding='utf-8'))
    if retry_plan and retry_plan.get('base_report'):
        if base['status']!='completed_requires_review'or len(base['jobs'])!=80:
            raise RuntimeError('An explicit retry base must have 80 completed source views')
    if retry_plan and retry_plan['base_run_id']!=base['run_id']:raise RuntimeError('Retry plan belongs to another corpus revision')
    preflight=retry_plan['views']if retry_plan else json.loads((p.PROJECT/'_work/audit80/template_preflight.json').read_text(encoding='utf-8'))
    pages=sorted({q['page']for q in preflight if q.get('retry')or any(q.get(k)for k in('room_ids_added','wall_fragments_added','door_leaves_added'))})
    if not pages or 57 in pages:raise RuntimeError('Affected views required; frozen pilot is tested independently')
    source_sha=p.digest(p.source());baseline=json.loads((t.BASE/'Контрольная_версия.json').read_text(encoding='utf-8'))
    if source_sha!=base['source_sha256']or source_sha!=baseline['source_sha256']:raise RuntimeError('Source PDF changed')
    before=t.protected_checks(baseline)
    run_id=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).strftime('%Y%m%d_%H%M%S')
    root=(p.ROOT/output_name if output_name else OUT)/run_id;root.mkdir(parents=True)
    p.write_json(root/'Предварительная_проверка_80_видов.json',preflight)
    p.write_json(root/'Исходный_реестр_80_видов.json',retry_plan['views']if retry_plan else json.loads((p.PROJECT/'_work/audit80/inventory.json').read_text(encoding='utf-8')))
    if retry_plan:p.write_json(root/'План_повтора.json',retry_plan)
    engine=t.engine_manifest();p.write_json(root/'Версия_движка.json',engine)
    for relative in engine:
        target=root/'Движок_прогона'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(t.CODE/relative,target)
    retained=[];all_hashes=[];fixed={};targets=[];previous_reviews={}
    from review_navigation import completed_target
    for job in base['jobs']:
        folder=(base_root/job['folder']).resolve()
        ready=completed_target(p.ROOT,base_root,job,base['run_id'])
        if ready:
            ready['publication_status']=base.get('publication_status')
            previous_reviews[job['pdf_page'],job['view']]=ready
        all_hashes.extend({'path':f.relative_to(p.ROOT).as_posix(),'sha256':p.digest(f)}for f in folder.rglob('*')if f.is_file())
        if job['pdf_page']in pages:
            targets.append(job)
            with gzip.open(folder/'Геометрия.json.gz','rt',encoding='utf-8')as stream:summary=json.load(stream)['summary']
            fixed[f'{job["pdf_page"]}:{job["view"]}']={'source_sha256':source_sha,
                'mm_per_pdf_point':summary['mm_per_pdf_point'],'analysis_crop':summary['crop_pdf_display_pt'],
                'scale_certificate_sha256':p.digest(folder/'Масштаб.json'),
                'scale_certificate':(folder/'Масштаб.json').relative_to(p.ROOT).as_posix(),
                'source_region':job['source_region']}
        else:
            q=copy.deepcopy(job);q.update(folder=Path(os.path.relpath(folder,root)).as_posix(),reused_unchanged=True)
            q.setdefault('source_run_id',base['run_id']);q.setdefault('source_engine_manifest_sha256',base['engine_manifest_sha256'])
            review=next((folder/name for name in('Проверка_ошибок.html','Паркинг_детально.html','Проверка.html')if(folder/name).exists()))
            q['error_review_report']=Path(os.path.relpath(review,root)).as_posix()
            retained.append(q)
    p.write_json(root/'Хеши_предыдущих_80_видов.json',all_hashes)
    p.write_json(root/'Входы_повторных_видов.json',fixed)
    records={q['pdf_page']:q for q in json.loads(p.REGISTER.read_text(encoding='utf-8'))}
    metadata={'schema':'ar-architecture-template-retry-v1','run_id':run_id,'started_at':t.now(),'status':'running',
        'pdf_pages':base['pdf_pages'],'computed_pdf_pages':pages,'source_sha256':source_sha,
        'source_view_inputs':fixed,'baseline_version':baseline['version'],'engine_manifest_sha256':t.fingerprint(engine),
        'engine_snapshot':'Движок_прогона','base_run':previous['report'],'base_run_id':base['run_id'],
        'full_corpus_run':True,'recognition_scope':'affected source views only; other views retained by SHA256',
        'scope_label':f'Повтор {len(targets)} видов · '+(scope_label or 'стены, двери, помещения'),
        'retry_reason_label':retry_reason or 'доработки шаблонов стен, дверей и помещений','latest_folder':root.parent.name,
        'quantity_release_allowed':False,'baseline_check_before':before,
        'scale_confirmation_report':previous.get('scale_confirmation_report')}
    states={n:[{'pdf_page':n,'view':q['view'],'title':q['title'],'folder':'','status':'queued',
        'current_stage':'В очереди','stages':[],'issues':[]}for q in targets if q['pdf_page']==n]for n in pages}
    run={**metadata,'jobs':[],'progress':{}};completed=set();base_pages={q['pdf_page']for q in retained}
    def publish():
        for n in states:
            f=root/f'Состояние_PDF_{n:03}.json'
            if f.exists():
                try:
                    incoming=json.loads(f.read_text(encoding='utf-8'))['jobs'];by={q['view']:q for q in incoming}
                    # A worker starts the second view only after the first one.
                    # Keep that queued view visible instead of dropping its row.
                    expected=[q for q in targets if q['pdf_page']==n]
                    old={q['view']:q for q in states[n]}
                    states[n]=[by.get(q['view'],old.get(q['view'],{'pdf_page':n,'view':q['view'],'title':q['title'],
                        'folder':'','status':'queued','current_stage':'В очереди','stages':[],'issues':[]}))for q in expected]
                    states[n]+=[q for q in incoming if q['view']not in{r['view']for r in expected}]
                except(OSError,json.JSONDecodeError):pass
        current=[q for n in sorted(states)for q in states[n]]
        for q in current:
            prior=previous_reviews.get((q['pdf_page'],q['view']))
            if prior:q['previous_completed_review']=prior
        run['jobs']=sorted(retained+current,key=lambda q:(q['pdf_page'],q['view']))
        run['progress']={'total_sheets':len(base['pdf_pages']),'completed_sheets':len(base_pages)+len(completed),
            'recovery_total_sheets':len(pages),'recovery_completed_sheets':len(completed),
            'completed_views':len(retained)+sum(q['status']not in('running','queued')for q in current)}
        t.save_run(run,root)
    publish();print('START',run_id,'sheets',len(pages),'views',len(targets),flush=True)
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
                    completed.add(n);print('COMPLETE',len(completed),'/',len(pages),'PDF',n,flush=True)
                publish()
        run['baseline_check_after']=t.protected_checks(baseline)
        if any(p.digest(p.ROOT/q['path'])!=q['sha256']for q in all_hashes):raise RuntimeError('Previous corpus artifacts changed')
        if t.engine_manifest()!=engine:raise RuntimeError('Engine changed during template retry')
        run['previous_80_results_unchanged']=True
        run['status']='completed_with_errors'if any(q['status']=='error'for q in run['jobs'])else'completed_requires_review'
    except Exception:
        run['status']='error';raise
    finally:run['completed_at']=t.now();publish()
    print(json.dumps({'run_id':run_id,'computed_views':len(targets),'retained_views':len(retained),
        'views_with_cad':sum('dataset_id'in q for q in run['jobs']),'errors':sum(q['status']=='error'for q in run['jobs'])},ensure_ascii=False),flush=True)
    return run


if __name__=='__main__':main()
