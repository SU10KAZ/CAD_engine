"""Offline error marks bound to a source PDF, view and recognition revision."""
import json,os,gzip,html,hashlib
from pathlib import Path
import pipeline as p

def attach(folder,job,summary,filenames=None):
    for name in('Отметки_ошибок.js','Отметки_ошибок.css'):
        p.atomic_text(folder/name,(p.ROOT/'Инструменты_проверки'/name).read_text(encoding='utf-8'))
    p.write_json(folder/'Инструмент_замечаний.json',{'schema':'ar-error-review-tool-version-v1',
        'files':{name:p.digest(folder/name)for name in('Отметки_ошибок.js','Отметки_ошибок.css')},
        'pdf_page':job['pdf_page'],'view':job['view'],'source_sha256':summary['source_sha256'],
        'local_browser_storage':True,'json_export_import':True,'annotations_change_geometry':False})
    from review_user_state import status_updates,effective_errors,load_review_seeds,initial_numbers
    seeds=load_review_seeds(Path(__file__).parent/'review_issue_seeds.json')
    matching=[group for group in seeds if group['source_sha256']==summary['source_sha256']and group['pdf_page']==job['pdf_page']and group['view']==job['view']]
    initial=[r for group in matching for r in effective_errors(group)]
    for filename in filenames or('Паркинг_детально.html','Предварительно.html','Проверка.html','Проверка_ошибок.html'):
        file=folder/filename
        if not file.exists():continue
        text=file.read_text(encoding='utf-8')
        if 'AR_ERROR_REVIEW='in text:continue
        cfg={k:summary.get(k)for k in('source_sha256','dataset_id','engine_manifest_sha256','crop_pdf_display_pt')}
        if not cfg['dataset_id']:
            binding={**cfg,'pdf_page':job['pdf_page'],'view':job['view'],'stage':'preview'}
            cfg['dataset_id']='preview_'+hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]
        report_root=p.ROOT if file.is_relative_to(p.ROOT)else folder.parent
        cfg.update(pdf_page=job['pdf_page'],view=job['view'],report_path=file.relative_to(report_root).as_posix())
        cfg['initial_errors']=initial
        upload_review=job.get('initial_review')
        if upload_review:
            explicit={row['id']:row for row in initial}
            for row in upload_review['errors']:
                explicit.setdefault(row['id'],row)
            cfg['initial_errors']=list(explicit.values())
            cfg['initial_issue_numbers']=upload_review['issue_numbers']
        revisions=[group['user_review_revision']for group in matching if group.get('user_review_revision')]
        if revisions:cfg['initial_user_review']=revisions[-1]
        updates=[row for group in matching for row in status_updates(group)]
        if updates:
            cfg['initial_user_status_updates']=updates
            numbers=initial_numbers(initial,updates)
            if numbers:cfg['initial_issue_numbers']=numbers
            effective=[row for group in matching for row in effective_errors(group)]
            cfg['effective_user_review_counts']={key:sum(row['status']==key for row in effective)for key in('resolved','open')}
        from review_issue_qa import load_for_view
        technical=load_for_view(folder,summary,job['view'])
        if technical is not None:cfg['technical_issue_review']=technical
        config=json.dumps(cfg,ensure_ascii=False).replace('</','<\\/')
        asset_version=p.digest(folder/'Отметки_ошибок.js')[:16]
        tags=f'<link rel="stylesheet" href="Отметки_ошибок.css"><script>window.AR_ERROR_REVIEW={config};</script><script src="Отметки_ошибок.js?v={asset_version}"></script>'
        position=text.rfind('</main>')
        if position<0:position=len(text)
        p.atomic_text(file,text[:position]+tags+text[position:])

def write_wrapper(root,job,source_folder):
    from architecture_transfer import html_doc
    with gzip.open(source_folder/'Геометрия.json.gz','rt',encoding='utf-8')as stream:summary=json.load(stream)['summary']
    relative=Path(os.path.relpath(source_folder,root)).as_posix();name=f'Замечания_PDF_{job["pdf_page"]:03}_Вид_{job["view"]:02}.html'
    body=f'''<p><a href="../../Пайплайн_проекта.html">← Пайплайн</a> · <a href="{relative}/Проверка.html">Исходный отчёт</a> · <a href="{relative}/План_кандидаты.dxf">DXF</a></p><h1>PDF {job['pdf_page']} · вид {job['view']}: отметки ошибок</h1><p>{html.escape(job['title'])}</p><p>Проверяется сохранённая редакция {html.escape(summary['dataset_id'])}. Отметки не меняют геометрию и не означают её приёмку.</p><section><button id="toggle">Исходник</button><a id="image-link" href="{relative}/Распознано.png"><img id="plan" loading="eager" src="{relative}/Распознано.png" alt="Распознанный план"></a><img id="source" loading="eager" src="{relative}/Исходник.png" alt="Исходный PDF" hidden></section><script>let source=false;document.getElementById('toggle').onclick=()=>{{source=!source;document.getElementById('plan').src='{relative}/'+(source?'Исходник.png':'Распознано.png');document.getElementById('toggle').textContent=source?'Слои':'Исходник';}};</script>'''
    p.atomic_text(root/name,html_doc('Замечания к архитектуре',body));attach(root,job,summary,filenames=[name]);return name
