"""Detailed local parking viewer; every recognized architecture layer is visible."""
import json,html
from pathlib import Path
from shapely.geometry import shape,LineString,Polygon
from shapely.ops import unary_union
from shapely import get_parts
import pipeline as p
import full_plan_pass as fp


def path(g):
    parts=[]
    for poly in fp.polygon_parts(g):
        for ring in(poly.exterior,*poly.interiors):parts.append('M'+'L'.join(f'{x:.8f},{y:.8f}'for x,y in ring.coords)+'Z')
    return ''.join(parts)


def write(folder,data,job,page,strokes,*,preview=False):
    from architecture_transfer import html_doc
    e=html.escape;s=data['summary'];scale=s['mm_per_pdf_point'];x0,y0,x1,y1=s['crop_pdf_display_pt'];groups=[];marks=[]
    import os
    pipeline_url=Path(os.path.relpath(p.ROOT/'Пайплайн_проекта.html',folder)).as_posix()
    def bookmark(title,g,margin_mm=500):
        b=g.buffer(margin_mm/scale).bounds
        if b:marks.append({'title':title,'bounds':list(b)})
    for key,items,color in [('monolith',data['monolith'],'#9b2dbe'),('walls',data['masonry'],'#008d82'),
                            ('insulation',data.get('insulation',[]),'#c98719'),('cladding',data.get('cladding',[]),'#a94b37'),('boards',data.get('compound_boards',[]),'#2d5fd2'),
                            ('frame-zone',data.get('compound_core',[]),'#c39b00')]:
        paths=[]
        for i,row in enumerate(items):
            g=shape(row['geometry'])if row.get('geometry')else Polygon(row['points']);source=row.get('source_path',row.get('source_fill','исходные интерфейсы'))
            paths.append(f'<path data-source="{source}" d="{path(g)}"><title>PDF {source}; {e(row.get("geometry_source","native filled region"))}</title></path>')
            if row.get('template_id')in('source-hatched-cells-v2','door-supported-partition-v1'):bookmark(f'Дополненная перегородка {i+1}',g)
        groups.append(f'<g id="{key}" fill="{color}" fill-opacity=".45" stroke="{color}" stroke-width="1" fill-rule="evenodd">'+''.join(paths)+'</g>')
    from glazing_review import model as glazing_model,focus_marks,extra_groups,extra_controls
    vm=glazing_model(data)
    marks+=focus_marks(vm['glazing'],scale)
    entrance_ids={q['opening_id']for q in data.get('entrance_review_candidates',[])}
    glazing=vm['glazing']
    for key,items,color in [('profiles',vm['profiles'],'#6f7b87'),('screens',vm['screens'],'#a75b00'),
                            ('shared',vm['shared'],'#7950b4')]:
        groups.append(f'<g id="{key}" fill="none" stroke="{color}" stroke-width="1.5">'+''.join(
            '<polyline points="'+' '.join(f'{x:.8f},{y:.8f}'for x,y in row['points'])+'"/>'for row in items)+'</g>')
    wall_contours=data.get('wall_contours',[])
    groups.append('<g id="wall-contours" fill="none" stroke="#234155" stroke-width="1">'+''.join(
        '<polyline points="'+' '.join(f'{x:.8f},{y:.8f}'for x,y in row['points'])+'"/>'for row in wall_contours)+'</g>')
    room_shapes=[shape(q['geometry'])for q in data.get('common_rooms',[])if q.get('geometry')]
    groups.append('<g id="room-boundaries" fill="none" stroke="#006ebe" stroke-width="1" stroke-dasharray="5 3">'+''.join('<path d="'+path(g)+'"/>'for g in room_shapes)+'</g>')
    if glazing:
        groups.append('<g id="glazing" fill="none" stroke="#007cbf" stroke-width="1.8">'+''.join(
            '<polyline points="'+' '.join(f'{x:.8f},{y:.8f}'for x,y in row['points'])+'"/>'for row in glazing)+'</g>')
    groups.append(extra_groups(vm))
    upload_controls=''
    if s.get('upload_source_review'):
        technical=data.get('technical_niche_review',[])
        facade=data.get('facade_review_candidates',[])
        if technical:
            color='#68409b'
            ink=''.join('<polyline points="'+' '.join(f'{x:.8f},{y:.8f}' for x,y in q['points'])+'"/>' for q in technical)
            groups.append(f'<g id="technical-niche" fill="none" stroke="{color}" stroke-width="1.5">{ink}</g>')
            upload_controls+=f'<label style="color:{color}"><input type="checkbox" data-layer="technical-niche" checked>Техническая ниша: исходные контуры</label>'
        if facade:
            color='#a94b37'
            geometry=''.join('<path d="'+path(shape(q['geometry']))+'"/>' for q in facade)
            groups.append(f'<g id="facade-candidates" fill="{color}" fill-opacity=".45" stroke="{color}" stroke-width="1">{geometry}</g>')
            upload_controls+=f'<label style="color:{color}"><input type="checkbox" data-layer="facade-candidates" checked>Облицовка / заполнение: кандидаты · {len(facade)}</label>'
    for key,blocks,color in [('doors',data['door_assemblies'],'#006fe0'),('gates',data.get('gate_assemblies',[]),'#d67b00'),('closures',data.get('closure_assemblies',[]),'#bc5600')]:
        parts=[]
        for block in blocks:
            entrance=block.get('opening_id')in entrance_ids
            style=' stroke="#d34a16"'if entrance else''
            display_parts=([{'points':q['points']}for q in block.get('native_source_display_intervals',[])]
                if block.get('native_source_reference_only')else block['leaf_and_swing_parts'])
            lines=[LineString(row['points'])for row in display_parts]
            if lines:bookmark(('Входная дверь: кандидат 'if entrance else'Дверь 'if key=='doors'else'Ворота / штора: тип проверить ')+block['id'],unary_union(lines),350)
            coordinate_format='.17g'if block.get('native_source_reference_only')else'.8f'
            parts +=['<polyline'+style+' points="'+' '.join(format(x,coordinate_format)+','+format(y,coordinate_format)for x,y in row['points'])+'"/>'for row in display_parts]
            parts +=[f'<path{style} d="{path(shape(row["geometry"]))}"/>'for row in block['frame_parts']]
        groups.append(f'<g id="{key}" fill="none" stroke="{color}" stroke-width="2">'+''.join(parts)+'</g>')
    by={(row['source_path'],row['part']):row for row in strokes};pending=[]
    for row in data['unmatched_door_arcs']:
        source=by.get(tuple(row['arc_source']))
        if not source:continue
        line=LineString(source['points']);bookmark('Не подтверждено полотно: PDF '+str(row['arc_source']),line)
        pending.append('<polyline points="'+' '.join(f'{x:.8f},{y:.8f}'for x,y in source['points'])+'"/>')
    groups.append('<g id="pending" fill="none" stroke="#ce247f" stroke-width="2" stroke-dasharray="5 3">'+''.join(pending)+'</g>')
    source_candidates=data.get('architectural_source_candidates',[])
    source_references=data.get('architectural_source_candidate_references',[])
    source_review_table=''
    if source_candidates or source_references:
        native_ink=[];source_rows=[]
        roles={'full_new_native':'Новый исходный компонент',
               'partial_reference':'Частично уже покрыт: только ссылка',
               'reference_only':'Уже покрыт: только ссылка'}
        for row in source_candidates+source_references:
            source=row['source_path'];index=row['native_component_index']
            title=f'PDF {source}/{index}: '+roles[row['ownership']]
            bookmark(title,shape(row['native_geometry']))
            # Polygon boundaries and diagnostic residuals are never stroked.
            # These are only real source ink intervals, with no added caps.
            for ink in row.get('display_native_ink',[]):
                points=' '.join(f'{x:.8f},{y:.8f}'for x,y in ink['points'])
                native_ink.append(f'<polyline data-source="{source}" data-component="{index}" data-ink-source="{ink["source_path"]}:{ink["part"]}" points="{points}"><title>{e(title)}; материал неизвестен</title></polyline>')
            source_rows.append(f'<tr><td>{source}/{index}</td><td>{e(roles[row["ownership"]])}</td><td>{row["covered_core_area_mm2"]:.2f}</td><td>{row["uncovered_area_mm2"]:.2f}</td></tr>')
        for ink in data.get('compact_attached_wall_review',[]):
            points=' '.join(f'{x:.8f},{y:.8f}'for x,y in ink['points'])
            native_ink.append(f'<polyline points="{points}"><title>Исходный штрих у подтверждённого примыкания стены</title></polyline>')
        groups.append('<g id="source-review" fill="none" stroke="#8452a3" stroke-width="1.5">'+''.join(native_ink)+'</g>')
        source_review_table='<section><h2>Исходные компоненты: материал неизвестен</h2><p>Фиолетовым показаны только реальные исходные штрихи новых компонентов. Частично покрытые и уже покрытые компоненты доступны в списке участков как ссылки; второе тело стены не создаётся. Остаточная площадь — диагностика покрытия PDF, не строительный объём. CAD и материалы прежнего результата сохранены.</p><table><tr><th>Источник / часть</th><th>Роль</th><th>Уже покрыто, мм²</th><th>Не покрыто, мм²</th></tr>'+''.join(source_rows)+'</table></section>'
    source_diagnostics=data.get('architectural_source_candidate_diagnostics',{})
    if s.get('upload_source_review') and source_diagnostics.get('CAD_modified'):
        source_review_table=source_review_table.replace('CAD и материалы прежнего результата сохранены.',
            'В DXF исходные штрихи вынесены на отдельный слой проверки. Материальный слой стен сохранён.')
    correction=source_diagnostics.get('scoped_material_correction',{})
    if correction.get('corrections'):
        source_review_table=source_review_table.replace('CAD и материалы прежнего результата сохранены.',
            'В прежнем материальном слое исключены только доказанные ложные кандидаты в двух дверях; остальные исходные контуры сохранены.')
        source_review_table+='<section><h2>Перепроверка ложного материала</h2><p>Линии коробки и закрытого положения двери больше не служат штриховкой стены. Исключены два целых неподтверждённых компонента; исходные створки, дуги, коробки и соседние стены сохранены. Привязки проёмов пересчитаны, неподтверждённые грани остаются на проверке.</p><p><a href="Перепроверка_исходного_материала.json">Исходные доказательства и точный состав изменений</a></p></section>'
    material_evidence=source_diagnostics.get('unknown_material_evidence',[])
    if material_evidence:
        material_lines=[];material_rows=[]
        for row in material_evidence:
            source=row['source_fill'];bookmark(f'Материал неизвестен: исходная штриховка PDF {source}',shape(row['native_fill_geometry']))
            for ink in row['source_hatch_parts']:
                points=' '.join(f'{x:.8f},{y:.8f}'for x,y in ink['points'])
                material_lines.append(f'<polyline data-source="{source}" data-ink-source="{ink["source_path"]}:{ink["part"]}" points="{points}"/>')
            role='Контур уже учтён: ссылка на исходного владельца'if row['ownership']=='reference_existing'else'Исходное свидетельство: материал не установлен'
            material_rows.append(f'<tr><td>{source}</td><td>{e(role)}</td><td>{row["metrics"]["spatially_independent_crossings"]}</td></tr>')
        groups.append('<g id="material-evidence" fill="none" stroke="#7253a8" stroke-width="1">'+''.join(material_lines)+'</g>')
        source_review_table+='<section><h2>Материал исходной полосы требует подтверждения</h2><p>Показаны реальные полилинии двух направлений штриховки. Существующий контур сохраняет своего владельца: повторное тело не создаётся. Материал, изделие и номинальная толщина не назначены по комментариям или ширине.</p><table><tr><th>Источник</th><th>Роль</th><th>Независимых пересечений</th></tr>'+''.join(material_rows)+'</table></section>'
    # Core inspection bookmarks come from actual monolith groups / room tags.
    # They do not define recognition ROIs or substitute geometry in the engine.
    core_marks=[];monolith=unary_union([shape(row['geometry'])for row in data['monolith']])
    for group in get_parts(monolith.buffer(800/scale)):
        b=group.bounds;actual=group.intersection(monolith)
        if actual.area*scale**2>=10e6 and max(b[2]-b[0],b[3]-b[1])*scale<50000:
            core_marks.append({'title':f'Группа монолита {len(core_marks)+1}','bounds':list(group.buffer(1200/scale).bounds)})
    for room in data.get('common_rooms',[]):
        x,y=room['label_pdf'];m=6500/scale
        core_marks.append({'title':f'МОП {room["id"]}: {room["name"]}','bounds':[x-m,y-m,x+m,y+m]})
    from vector_review import source_svg,room_targets,component
    targets=room_targets(page,s)
    marks=targets+core_marks+marks
    source_svg(folder,page,s)
    shortcuts=''.join(f'<button data-room-focus="{i}">{e(q["title"])}</button>'for i,q in enumerate(targets))
    options='<option value="-1">Весь план</option>'+''.join(f'<option value="{i}">{e(mark["title"])}</option>'for i,mark in enumerate(marks))
    counts={'monolith':len(data['monolith']),'walls':len(data['masonry']),'doors':len(data['door_assemblies']),
        'gates':len(data.get('gate_assemblies',[])),'pending':len(data['unmatched_door_arcs']),'glazing':len(glazing)}
    counts.update({key:len(data.get(key,[]))for key in('insulation','cladding')})
    counts.update({key:len(vm[key])for key in('profiles','screens','shared')})
    counts['closures']=len(data.get('closure_assemblies',[]))
    counts.update({'boards':len(data.get('compound_boards',[])),'frame-zone':len(data.get('compound_core',[])),
                   'wall-contours':len(wall_contours),'room-boundaries':len(room_shapes)})
    controls=''.join(f'<label style="color:{color}"><input type="checkbox" data-layer="{key}" checked>{title}: {counts[key]}</label>'for key,title,color in[
        ('monolith','Монолит','#9b2dbe'),('walls','Перегородки','#008d82'),('doors','Дверные блоки','#006fe0'),('gates','Распашные ворота','#d67b00'),('closures','Ворота / шторы: тип проверить','#bc5600'),('pending','Не подтверждено','#ce247f')])
    if glazing:controls+=f'<label style="color:#007cbf"><input type="checkbox" data-layer="glazing" checked>Оконные / витражные профили: кандидаты · {len(glazing)} фрагм.</label>'
    else:controls+='<span id="glazing-empty">Оконные профили не выделены; полнота по PDF не подтверждена.</span>'
    controls+=extra_controls(vm)+upload_controls
    controls+=''.join(f'<label style="color:{color}"><input type="checkbox" data-layer="{key}" checked>{title}: {counts[key]}</label>'
        for key,title,color in [('insulation','Утеплитель','#c98719'),('cladding','Облицовка','#a94b37'),
            ('profiles','Исходные профили: класс не установлен','#6f7b87'),('screens','Ламели','#a75b00'),('shared','Общие профили','#7950b4'),('boards','Обшивки каркасных перегородок','#2d5fd2'),
            ('frame-zone','Каркасная зона','#c39b00'),('wall-contours','Исходные контуры стен','#234155'),
            ('room-boundaries','Границы МОП: проверка','#006ebe')]if counts[key])
    if entrance_ids:controls+=f'<span style="color:#d34a16">Входные двери: {len(entrance_ids)} кандидатов · оранжевый</span>'
    if source_candidates or source_references:
        controls+=f'<label style="color:#8452a3"><input type="checkbox" data-layer="source-review" checked>Исходные линии: материал неизвестен · {len(source_candidates)} новых компонентов</label>'
    if material_evidence:
        controls+=f'<label style="color:#7253a8"><input type="checkbox" data-layer="material-evidence" checked>Материал неизвестен: исходная штриховка · {len(material_evidence)} ссылок</label>'
    body=f'''<p><a href="../Проверка_переноса.html">← Прогон</a> · <a href="Проверка.html">Полный отчёт</a> · <a href="План_кандидаты.dxf">DXF</a></p><h1>PDF {job['pdf_page']}: проверка архитектуры</h1><p>{e(job['title'])}</p><p>Включены все распознанные слои, в том числе монолит. Контуры остаются кандидатами до приёмки. Количество исходных заливок и фрагментов не является количеством строительных изделий.</p><section><div class="toolbar">{controls}</div><div class="toolbar"><label><input type="checkbox" id="source-toggle" checked>Исходный PDF</label><button id="source-only">Исходник без наложения</button><button id="recognized-only">Только распознано</button><button id="glazing-only" {'disabled'if not glazing else''}>Окна / остекление отдельно</button><button id="review-lower">Нижняя часть</button>{shortcuts}<button id="reset">Весь план</button><output id="zoom">100%</output><select id="focus" aria-label="Участок плана">{options}</select></div><p class="muted">Колесо мыши — увеличение, перетаскивание — перемещение. В списке есть группы монолита, МОП, дополненные перегородки и неподтверждённые двери.</p><svg id="drawing" viewBox="{x0} {y0} {x1-x0} {y1-y0}" xmlns="http://www.w3.org/2000/svg"><image id="source-image" href="Исходник_вектор.svg" x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}"/>{''.join(groups)}</svg><img loading="eager" src="Исходник_вектор.svg" alt="Исходный PDF для увеличения" hidden></section><section><h2>Что ещё требует проверки</h2><p>Розовым выделены {counts['pending']} дуг без достаточного подтверждения полотна или независимых опор. Они не включены в количество дверных блоков. Счётчик относится к текущим геометрическим шаблонам и не подтверждает распознавание всех систем дверей.</p><p>Материал и состав новых перегородок, коробки и строительные проёмы части блоков, отметки и назначение помещений проверяются отдельно. Масштаб сохранён из исходного вида; метрические размеры предварительные.</p><p><a href="Геометрия.json.gz">Геометрия и происхождение</a> · <a href="Контроль.json">Контроль</a> · <a href="Масштаб.json">Размерные привязки</a></p></section><style>.toolbar{{display:flex;align-items:center;gap:12px 18px;flex-wrap:wrap;margin-bottom:12px}}label{{cursor:pointer}}select{{max-width:100%;padding:7px}}#drawing{{width:100%;height:72vh;min-height:380px;background:white;border:1px solid #dbe4ea;touch-action:none;cursor:grab}}#drawing path,#drawing polyline{{vector-effect:non-scaling-stroke}}output{{font-variant-numeric:tabular-nums}}@media(max-width:600px){{#drawing{{min-height:340px}}}}</style>'''
    body+=source_review_table
    script='''<script>const svg=document.getElementById('drawing'),initial=INITIAL,marks=MARKS;let view=[...initial],drag=null;const boxes=[...document.querySelectorAll('[data-layer]')];function set(v){view=v;svg.setAttribute('viewBox',v.join(' '));document.getElementById('zoom').textContent=Math.round(initial[2]/v[2]*100)+'%';}function point(e){return new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());}function layers(){boxes.forEach(i=>document.getElementById(i.dataset.layer).style.display=i.checked?'inline':'none');}boxes.forEach(i=>i.onchange=layers);const source=document.getElementById('source-toggle');source.onchange=()=>document.getElementById('source-image').style.display=source.checked?'inline':'none';document.getElementById('source-only').onclick=()=>{source.checked=true;source.onchange();boxes.forEach(i=>i.checked=false);layers();};document.getElementById('recognized-only').onclick=()=>{source.checked=false;source.onchange();boxes.forEach(i=>i.checked=true);layers();};document.getElementById('glazing-only').onclick=()=>{source.checked=false;source.onchange();boxes.forEach(i=>i.checked=i.dataset.layer==='glazing');layers();};document.getElementById('reset').onclick=()=>{set([...initial]);document.getElementById('focus').value='-1';};function focusMark(index){const b=marks[index]?.bounds;set(b?[b[0],b[1],b[2]-b[0],b[3]-b[1]]:[...initial]);}document.getElementById('focus').onchange=e=>focusMark(+e.target.value);document.querySelectorAll('[data-room-focus]').forEach(b=>b.onclick=()=>focusMark(+b.dataset.roomFocus));document.getElementById('review-lower').onclick=()=>set([initial[0],initial[1]+initial[3]/2,initial[2],initial[3]/2]);svg.addEventListener('wheel',e=>{e.preventDefault();const p=point(e),k=e.deltaY>0?1.2:1/1.2,w=view[2]*k,h=view[3]*k;if(w<initial[2]/100||w>initial[2]*2)return;set([p.x-(p.x-view[0])*k,p.y-(p.y-view[1])*k,w,h]);},{passive:false});svg.onpointerdown=e=>{const p=point(e);drag={x:p.x,y:p.y};svg.setPointerCapture(e.pointerId);};svg.onpointermove=e=>{if(!drag)return;const p=point(e);set([view[0]+drag.x-p.x,view[1]+drag.y-p.y,view[2],view[3]]);};svg.onpointerup=svg.onpointercancel=()=>drag=null;</script>'''
    script=script.replace('INITIAL',json.dumps([x0,y0,x1-x0,y1-y0])).replace('MARKS',json.dumps(marks,ensure_ascii=False).replace('</','<\\/'))
    if preview:
        body=body.replace('проверка архитектуры паркинга','предварительное распознавание')
        body=body.replace('<a href="Проверка.html">Полный отчёт</a> · <a href="План_кандидаты.dxf">DXF</a>','<b>Сборка коробок, проёмов и помещений ещё выполняется</b>')
        body=body.replace('Дверные блоки','Дверные узлы: сборка проверяется')
        body=body.replace('<a href="Геометрия.json.gz">Геометрия и происхождение</a> · <a href="Контроль.json">Контроль</a>',
            '<a href="Промежуточная_геометрия.json.gz">Промежуточная исходная геометрия</a>')
    import os
    live=Path(os.path.relpath(p.ROOT/'Данные_пайплайна.js',folder)).as_posix()
    root_url=Path(os.path.relpath(p.ROOT,folder)).as_posix()+'/'
    polling='''<aside style="padding:12px;background:#fff1cf;border-radius:8px"><b id="live-progress">Читаю статус прогона…</b> <a id="latest-result" hidden>Открыть готовую редакцию</a></aside><script>const liveUrl=LIVE_URL,projectRoot=PROJECT_ROOT,sourcePage=SOURCE_PAGE,sourceView=SOURCE_VIEW;function pollRecognition(){const tag=document.createElement('script');tag.src=liveUrl+'?_live='+Date.now();tag.onload=()=>{const run=window.PROJECT_RUN,j=run?.jobs?.find(q=>q.pdf_page===sourcePage&&q.view===sourceView),note=document.getElementById('live-progress'),link=document.getElementById('latest-result');if(j){note.textContent=j.status==='running'?'Выполняется: '+j.current_stage:j.status==='queued'?'В очереди':j.status==='error'?'Прогон прерван: '+j.current_stage:'Обработка вида завершена · результат требует проверки';if(j.dataset_id&&j.final_report_ready!==false){link.href=new URL(run.report.slice(0,run.report.lastIndexOf('/')+1)+j.folder+'/Проверка.html',new URL(projectRoot,location.href)).href;link.hidden=false;}}tag.remove();};tag.onerror=()=>tag.remove();document.head.append(tag);}pollRecognition();setInterval(pollRecognition,2000);</script>'''
    polling=polling.replace('LIVE_URL',json.dumps(live)).replace('PROJECT_ROOT',json.dumps(root_url)).replace('SOURCE_PAGE',str(job['pdf_page'])).replace('SOURCE_VIEW',str(job['view']))
    body=body.replace('<p><a href="../Проверка_переноса.html">← Прогон</a>',
        f'<p><a class="back-to-pipeline" href="{pipeline_url}">← Назад к пайплайну</a> · <a href="../Проверка_переноса.html">К списку планов</a>')
    document=html_doc('Архитектура: проверка ошибок',polling+body+script)
    (folder/('Предварительно.html'if preview else'Паркинг_детально.html')).write_text(document,encoding='utf-8')
    if not preview:
        (folder/'Проверка_ошибок.html').write_text(document.replace('проверка архитектуры паркинга','проверка ошибок'),encoding='utf-8')
    p.write_json(folder/'Контроль_просмотрщика.json',{'schema':'ar-parking-viewer-layer-coverage-v1','source_counts':counts,
        'rendered_monolith_source_ids':[row['source_path']for row in data['monolith']],
        'all_recognized_layers_enabled_initially':True,'core_and_room_bookmarks':len(core_marks),
        'all_user_issues_independently_accepted':False,'source_underlay_is_vector':True,
        'unknown_source_candidate_components':len(source_candidates),
        'unknown_source_reference_components':len(source_references),
        'source_review_draws_actual_ink_only':True,
        'unknown_material_evidence_references':len(material_evidence),
        'control_rooms':targets})
    return component(body,script)


def write_preview(folder,data,job,page,strokes):
    draft={**data,'common_rooms':[],'door_assemblies':[{'id':q['id'],'frame_parts':[],
        'leaf_and_swing_parts':[row for row in data['door_lines']if row['opening_id']==q['id']]}
        for q in data['openings']]}
    write(folder,draft,job,page,strokes,preview=True)
