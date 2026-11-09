"""New revision of opening voids and public-room topology; accepted v10 is immutable."""
from __future__ import annotations
import copy
import gzip
import html
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import pipeline as p
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import shape,LineString,box
from shapely.ops import unary_union
from shapely.strtree import STRtree
import architecture_pass as arch
import architecture_audit as audit
import full_plan_pass as fp
from architectural_geometry import source_strokes,mm_geometry
from pdf_finish_engine import PDFContext
from door_openings import opening_components
from door_assemblies import build_door_assemblies,write_door_schedule
from room_topology import detect_lift_portals,refine_public_rooms
from catalog_review import fingerprint
from report_layout import artifact_path
from image_viewer import write_report

OUT=p.ROOT/'12_Проемы_и_границы_МОП'
CODE=Path(__file__).resolve().parent
RULE_FILES=['topology_pass.py','room_topology.py','door_openings.py','door_assemblies.py','full_plan_pass.py']


def crop_around(geometry,margin):
    x0,y0,x1,y1=geometry.bounds
    return [x0-margin,y0-margin,x1+margin,y1+margin]


def apply_topology(baseline,context):
    data=copy.deepcopy(baseline);data.pop('analysis_digest',None)
    data['door_frames']=opening_components(data,data['door_frames'],context.scale)
    portal_result=detect_lift_portals(data,context)
    rooms=refine_public_rooms(data,context,portal_result['portals'])
    source_rooms={q['room_id']:q for q in rooms if q['source_geometry_checks_passed']}
    changed_openings=[]
    old_frames={q['opening_id']:q for q in baseline['door_frames']}
    for frame in data['door_frames']:
        before=old_frames[frame['opening_id']]
        if fingerprint(frame['opening']['geometry'])!=fingerprint(before['opening']['geometry']):
            changed_openings.append({'opening_id':frame['opening_id'],'before':before['opening'],'after':frame['opening']})
    for room in data['common_rooms']:
        if room['id']not in source_rooms:continue
        q=source_rooms[room['id']]
        room.update(geometry=q['geometry'],topology_status=q['status'],topology_area_m2=q['topology_area_m2'],
            cell_label_ids=[room['id']],topology_method='source_lift_profiles_wall_contacts_and_existing_separate_public_cells',
            source_geometry_checks_passed=True,engineer_approved=False,topology_evidence=q)
    from room_opening_topology import refine as refine_from_opening_voids
    opening_rooms=refine_from_opening_voids(data,context,portal_result['portals'])
    return data,{'portals':portal_result,'room_candidates':rooms,'opening_supported_room_candidates':opening_rooms,'changed_openings':changed_openings}


def nodes(data,baseline,delta):
    result=[];scale=data['summary']['mm_per_pdf_point']
    for row in delta['changed_openings']:
        frame=next(q for q in data['door_frames']if q['opening_id']==row['opening_id'])
        geometries=[shape(q['geometry'])for q in frame['jambs']]
        if row['after']['geometry']:geometries.append(shape(row['after']['geometry']))
        crop=crop_around(unary_union(geometries),300/scale)
        result.append({'id':f'Т{len(result)+1:02}','kind':'door_opening','opening_id':row['opening_id'],
            'title':row['opening_id'].replace('DOOR_OPENING_','DOOR_BLOCK_')+' · полный контур проёма',
            'crop':crop,'evidence':row,
            'check':'Проверить полный контур пустоты по двум граням стен. Короткий соосный фрагмент сохранён; проём, коробка и полотна входят в один дверной блок.'})
    previous={q['id']:q for q in baseline['common_rooms']}
    for room in delta['room_candidates']:
        crop=crop_around(shape(previous[room['room_id']]['geometry']),250/scale)
        result.append({'id':f'Т{len(result)+1:02}','kind':'room','room_id':room['room_id'],
            'title':room['room_id']+' · '+room['name'],'crop':crop,'evidence':room,
            'check':f"Проверить контур без лифтовых шахт и соседнего тамбура. По границам: {room['topology_area_m2']:.3f} м²; в экспликации: {room['scheduled_area_m2']:.2f} м². Контур не подгонялся по площади; требуется новая проверка."})
    for row in result:
        row['digest']=fingerprint({'source':data['summary']['source_sha256'],'crop':row['crop'],'evidence':row['evidence']})
        row['image']=f'03_Измененные_узлы/{row["id"]}_сравнение.png'
        row['source_image']=f'03_Измененные_узлы/{row["id"]}_источник.png'
        row['after_image']=f'03_Измененные_узлы/{row["id"]}_после.png'
    return result


def paint_polygon(image,geometry,crop,factor,color):
    overlay=Image.new('RGBA',image.size);pen=ImageDraw.Draw(overlay)
    for poly in fp.polygon_parts(geometry):
        coords=lambda ring:[((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in ring.coords]
        pen.polygon(coords(poly.exterior),fill=(*color,45));pen.line(coords(poly.exterior),fill=(*color,255),width=3)
        for ring in poly.interiors:pen.polygon(coords(ring),fill=(0,0,0,0));pen.line(coords(ring),fill=(*color,255),width=3)
    return Image.alpha_composite(image.convert('RGBA'),overlay).convert('RGB')


def render(page,data,baseline,specs,before_scene,after_scene,portals):
    folder=OUT/'03_Измененные_узлы';folder.mkdir(parents=True,exist_ok=True)
    for row in specs:
        crop=p.fitz.Rect(row['crop']);source,factor=fp.source_image(page,crop,900)
        if row['kind']=='door_opening':
            before=Image.alpha_composite(source.convert('RGBA'),before_scene.paint('doors',crop,source.size,factor)).convert('RGB')
            after=Image.alpha_composite(source.convert('RGBA'),after_scene.paint('doors',crop,source.size,factor)).convert('RGB')
        else:
            old=next(q for q in baseline['common_rooms']if q['id']==row['room_id'])
            new=next(q for q in data['common_rooms']if q['id']==row['room_id'])
            before=paint_polygon(source,shape(old['geometry']),crop,factor,(165,90,30))
            after=paint_polygon(source,shape(new['geometry']),crop,factor,(0,110,190))
            pen=ImageDraw.Draw(after)
            for portal in portals:
                if portal['room_id']!=row['room_id']:continue
                pts=[((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in shape(portal['geometry']).coords]
                pen.line(pts,fill=(175,35,155),width=4)
        canvas=Image.new('RGB',(1860,source.height+140),'white');pen=ImageDraw.Draw(canvas)
        pen.text((20,12),row['id']+' · '+row['title'],font=ImageFont.truetype(fp.FONT,24),fill='#173449')
        pen.text((20,53),'Версия 10: исходный результат',font=ImageFont.truetype(fp.FONT,21),fill='#526879')
        pen.text((950,53),'Версия 12: новый контур для проверки',font=ImageFont.truetype(fp.FONT,21),fill='#526879')
        canvas.paste(before,(20,90));canvas.paste(after,(950,90));canvas.save(OUT/row['image'])
        source.save(OUT/row['source_image']);after.save(OUT/row['after_image'])


def webpage(data,parent,specs,checks,delta):
    e=html.escape
    cards=''
    for row in specs:
        cards+=f'''<article class="node" id="{row['id']}" data-node="{row['id']}" data-decision="pending"><h2>{row['id']} · {e(row['title'])}</h2><p>{e(row['check'])}</p><a href="{row['image']}"><img loading="eager" src="{row['image']}" alt="{e(row['title'])}: до и после"></a><p><a href="{row['source_image']}">Исходник крупно</a> · <a href="{row['after_image']}">Новый контур крупно</a></p><textarea aria-label="Замечание {row['id']}" placeholder="Замечание к изменённому узлу"></textarea><div class="controls"><button data-action="correct">Узел верный</button><button data-action="missing">Есть пропуск</button><button data-action="mixed">Слои смешаны</button><button data-action="unclear">Нужен разбор</button></div><p class="result">Новый контур ещё не принят</p></article>'''
    rooms=''.join(f'<tr><td>{e(q["room_id"])}</td><td>{q["topology_area_m2"]:.3f}</td><td>{q["scheduled_area_m2"]:.2f}</td><td>{q["area_relative_difference"]*100:.2f}%</td><td>Требует проверки</td></tr>'for q in delta['room_candidates'])
    document=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Проёмы и границы МОП · версия 12</title><style>
    *{{box-sizing:border-box}}body{{font:18px/1.55 Arial;background:#eef3f5;color:#173449;margin:0}}header,main{{max-width:1480px;margin:auto;padding:25px}}header{{padding-bottom:0}}h1{{font-size:32px}}nav,.controls{{display:flex;gap:13px;flex-wrap:wrap}}section,article{{padding:22px;background:white;border-radius:12px;margin:20px 0}}a{{color:#006497}}img{{width:100%;cursor:zoom-in}}textarea{{display:block;width:100%;min-height:85px;font:inherit;margin:16px 0;padding:10px}}button,input{{font:inherit;padding:9px}}.notice{{background:#fff1d2;padding:18px;border-left:5px solid #c38516}}.node[data-decision="correct"]{{border:3px solid #238551}}.result{{font-weight:bold}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;text-align:left;border-bottom:1px solid #d5e0e6}}dialog{{width:min(95vw,1000px)}}#export-json{{height:55vh}}@media(max-width:700px){{header,main{{padding:14px}}h1{{font-size:26px}}article,section{{padding:15px}}}}
    </style></head><body><header><h1>Проёмы и границы МОП · версия 12</h1><p>Тот же пилот PDF 57 / лист 9. Принятые версии 10 и 11 сохранены.</p><nav><a href="../10_Архитектура_пилот/Проверка_плана.html">Принятые 24 узла версии 10</a><a href="../11_Контроль_архитектуры/Проверка_архитектуры.html">Масштаб и полнота</a><a href="04_CAD/План_распознанные_слои.dwg">Новый DWG со слоями</a><a href="04_CAD/План_с_исходной_подложкой.dwg">Новый DWG с подложкой</a></nav></header><main>
    <p class="notice">Изменены только контур проёма 020 и два контура-кандидата холлов. Ваши прежние решения остаются привязанными к версии 10 и не принимают эти изменения автоматически. Отделка приостановлена; объёмы не выпускаются.</p>
    <section><h2>Проёмы: 65 контуров вместо 64</h2><p>У проёма 020 грань стены состояла из соосных отрезков 68,48 и 11,52 мм. Короткая часть отсекалась порогом длины. Теперь соосные части объединяются до проверки длины, а обе грани выбираются совместно. Т-образные примыкания не подменяют толщину стены длинной соседней гранью.</p><p>Геометрическая ширина проёма 020 — около 810 мм, глубина по стене — около 80 мм. Высота и номинальная марка не назначены. Остальные 64 контура проёмов не изменились. В CAD остаются 65 BLOCK/INSERT с проёмом, коробкой и всеми полотнами.</p></section>
    <section><h2>Холлы отделены от шахт и тамбуров</h2><p>Найдены четыре границы у входов в лифтовые шахты: марки лифтов, парные исходные линии, связные соосные участки и контакты со стенами. Это границы топологии, не новый материал и не дополнительные дверные блоки. Шесть прежних отдельных зон МОП не изменены.</p><p>Синий — новый контур холла. Пурпурный — границы у лифтовых входов. Площадь экспликации использована только для сопоставления после построения; по ней контур не достраивался.</p><table><tr><th>Холл</th><th>По контуру, м²</th><th>Экспликация, м²</th><th>Расхождение</th><th>Статус</th></tr>{rooms}</table><p>Из-за расхождения площадей новые границы остаются кандидатами. Материалы, полная высота или маячный ряд перегородок и фасадные системы продолжают требовать увязки по проекту.</p></section>
    <section><label>Проверяющий <input id="reviewer" placeholder="Имя проверяющего"></label><button id="export">Сохранить замечания JSON</button><p id="status" role="status"></p></section>{cards}
    <section><h2>Данные и проверки</h2><p>Монолит, кладка, утеплитель, фасадные элементы, коробки и полотна сохранены. В CAD добавлены только проверяемые контуры проёма и QA-границы комнат; QA-линии не являются материалом.</p><p><a href="06_Данные/Изменения_геометрии.json">Все изменения и исходные ссылки</a> · <a href="06_Данные/Границы_МОП.json">Границы МОП</a> · <a href="06_Данные/Дверные_блоки.json">Дверные блоки</a> · <a href="06_Данные/Ведомость_дверных_блоков.csv">Ведомость дверей</a> · <a href="07_Проверки/Итоговые_проверки.json">Итоговые проверки</a></p></section>
    <dialog id="export-dialog"><h2>Замечания к версии 12</h2><textarea id="export-json" readonly></textarea><button id="download">Скачать JSON</button><button id="close">Закрыть</button></dialog>
    </main><script src="08_Ресурсы_страницы/Данные_плана.js"></script><script src="08_Ресурсы_страницы/Проверка_плана.js"></script></body></html>'''
    payload={'schema':'ar-topology-review-v1','summary':data['summary'],'dataset_id':fingerprint({'source':data['summary']['source_sha256'],'parent':parent['dataset_id'],'nodes':[(q['id'],q['digest'])for q in specs]})[:24],
        'parent_dataset_id':parent['dataset_id'],'parent_reviewed_nodes':len(parent['nodes']),'nodes':specs}
    path=artifact_path(OUT,'Данные_плана.js');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('window.PLAN_REVIEW='+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    artifact_path(OUT,'Проверка_плана.js').write_text((CODE/'topology_ui.js').read_text(encoding='utf-8'),encoding='utf-8')
    write_report(OUT/'Проверка_плана.html',document)
    return payload


def main():
    acceptance=OUT/'07_Проверки/Приемка_узлов.json'
    if acceptance.exists():raise RuntimeError('Reviewed topology revision is immutable; create a new revision')
    OUT.mkdir(exist_ok=True)
    baseline,parent=audit.read_accepted()
    protected={str(path):p.digest(path)for root in (audit.BASE,audit.OUT)for path in root.rglob('*')if path.is_file()}
    certificate=audit.OUT/'06_Данные/Контроль_масштаба.json'
    scale_report=json.loads(certificate.read_text(encoding='utf-8'))
    certificate_checks=json.loads((audit.OUT/'07_Проверки/Итоговые_проверки.json').read_text(encoding='utf-8'))
    if certificate_checks['source_sha256']!=baseline['summary']['source_sha256']or not scale_report['existing_cad_scale_validated']:
        raise RuntimeError('Scale certificate/source mismatch')
    config=json.loads((CODE/'Пилот.json').read_text(encoding='utf-8'))
    if p.digest(certificate)!=config['calibration_validation']['certificate_sha256']or scale_report['existing_cad_mm_per_pdf_point']!=baseline['summary']['mm_per_pdf_point']:
        raise RuntimeError('Scale certificate or the source geometry scale changed')
    blocked=[];phase='recognition'
    def guard(event,args):
        if phase=='recognition'and event=='open'and isinstance(args[0],(str,bytes))and str(args[0]).lower().endswith(('.dwg','.dxf')):
            blocked.append(str(args[0]));raise RuntimeError('CAD read forbidden during topology recognition')
    sys.addaudithook(guard)
    with ExitStack()as stack:
        for name in ('pdf_finish_engine.recognize','common_finish.recognize_common_finish','common_finish.complete_junctions','plaster_returns.recognize_short_returns'):
            stack.enter_context(patch(name,side_effect=RuntimeError('Finish stage forbidden: '+name)))
        with p.fitz.open(p.source())as pdf:
            page=pdf[baseline['summary']['pdf_page']-1];scale=baseline['summary']['mm_per_pdf_point']
            context=PDFContext(source_strokes(page,baseline['summary']['crop_pdf_display_pt']),p.native_spans(page,page.rect),scale)
            data,delta=apply_topology(baseline,context)
            data['summary'].update(calibration_status='dimension_checks_passed',architecture_version='pdf-architecture-topology-v2',
                processing_stage='source_openings_and_lift_portals',parent_reviewed_dataset_id=parent['dataset_id'],
                topology_rules_sha256={name:p.digest(CODE/name)for name in RULE_FILES})
            data['door_assemblies']=build_door_assemblies(data)
            checks=arch.verification(data,baseline)
            checks.update(changed_opening_voids=[q['opening_id']for q in delta['changed_openings']],
                unchanged_previously_closed_opening_voids=sum(q['opening']['geometry']is not None for q in baseline['door_frames'])-sum(q['before']['geometry']is not None for q in delta['changed_openings']),
                source_supported_lift_portals=len(delta['portals']['portals']),new_room_candidates=sum(q['source_geometry_checks_passed']for q in delta['room_candidates']),
                preexisting_single_room_cells_preserved=all(fingerprint(q)==fingerprint(next(r for r in data['common_rooms']if r['id']==q['id']))for q in baseline['common_rooms']if q['topology_status']=='single_public_room_cell'),
                active_finish_objects=0,architecture_accepted=False,changed_geometry_engineer_approved=False)
            if checks['source_supported_opening_voids']!=len(data['openings'])or not checks['preexisting_single_room_cells_preserved']:
                raise RuntimeError('Opening completeness or accepted room preservation failed')
            if len(delta['changed_openings'])!=1 or checks['new_room_candidates']!=2:
                raise RuntimeError('Pilot revision differs from its three-node review scope; inspect diagnostics')
            data['summary']['architecture']=checks;data['topology_delta']=delta
            data['analysis_digest']=fingerprint(data)
            specs=nodes(data,baseline,delta)
            arch.configure_rendering();fp.OUT=OUT
            fp.STYLES['room_candidates']=('МОП: границы-кандидаты',(0,110,190),'QA_ГРАНИЦЫ_МОП_НЕ_МАТЕРИАЛ',150)
            fp.STYLES['lift_topology']=('Лифтовые входы: границы топологии',(175,35,155),'QA_ЛИФТЫ_ТОПОЛОГИЯ_НЕ_МАТЕРИАЛ',210)
            before_scene=arch.ArchitectureScene(baseline);after_scene=arch.ArchitectureScene(data)
            after_scene.layers['room_candidates']['lines']=[LineString(ring.coords)for q in delta['room_candidates']if q['source_geometry_checks_passed']for ring in [shape(q['geometry']).exterior,*shape(q['geometry']).interiors]]
            after_scene.layers['lift_topology']['lines']=[shape(q['geometry'])for q in delta['portals']['portals']]
            for key in ('room_candidates','lift_topology'):
                after_scene.layers[key]['line_tree']=STRtree(after_scene.layers[key]['lines'])
            render(page,data,baseline,specs,before_scene,after_scene,delta['portals']['portals'])
    target=OUT/'06_Данные';target.mkdir(exist_ok=True)
    with gzip.open(target/'Геометрия_и_происхождение.json.gz','wt',encoding='utf-8')as stream:json.dump(data,stream,ensure_ascii=False,separators=(',',':'))
    p.write_json(target/'Изменения_геометрии.json',delta)
    p.write_json(target/'Границы_МОП.json',{'rooms':data['common_rooms'],'candidates':delta['room_candidates'],'quantity_release_allowed':False})
    p.write_json(target/'Дверные_блоки.json',{'quantity_unit':'door_block','frames_counted_separately':False,'openings_counted_separately':False,'door_blocks':data['door_assemblies'],'quantity_release_allowed':False})
    write_door_schedule(target/'Ведомость_дверных_блоков.csv',data['door_assemblies'])
    p.write_json(target/'Сложные_узлы.json',specs)
    p.write_json(OUT/'07_Проверки/Проверка_PDF_входа.json',{'source_sha256':data['summary']['source_sha256'],
        'attempted_native_cad_reads':blocked,'runtime_native_cad_reads_forbidden':True,'finish_stage_calls_forbidden':True,
        'result_digest':fingerprint({'frames':data['door_frames'],'rooms':data['common_rooms'],'delta':delta})})
    phase='export'
    print('topology: exporting verified architecture and QA boundary lines',flush=True)
    cad=fp.semantic_cad(data,after_scene)
    payload=webpage(data,parent,specs,checks,delta)
    changed=[path for path,sha in protected.items()if not Path(path).exists()or p.digest(path)!=sha]
    if changed:raise RuntimeError('Accepted/history artifacts changed: '+str(changed))
    final={'source_sha256':data['summary']['source_sha256'],'dataset_id':payload['dataset_id'],
        'parent_dataset_id':parent['dataset_id'],'checks':checks,'cad':cad,
        'protected_v10_v11_files':len(protected),'protected_files_changed':changed,
        'changed_nodes_require_review':len(specs),'old_node_approval_not_applied_to_new_geometry':True,
        'scale_certificate_sha256':p.digest(certificate),'finish_processing_enabled':False,'batch_enabled':False,
        'quantity_release_allowed':False,'architecture_accepted':False}
    p.write_json(OUT/'07_Проверки/Итоговые_проверки.json',final)
    print(json.dumps({'checks':checks,'dataset_id':payload['dataset_id'],'review_nodes':len(specs),
        'protected_files_changed':changed},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
