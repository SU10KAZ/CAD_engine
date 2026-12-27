"""Read-only architectural quality stages for the accepted single PDF pilot.

Never changes v10 geometry, never calls finish detectors or reads native CAD.
Vector coverage is reported separately from semantic completeness acceptance.
"""
from __future__ import annotations
import argparse
import collections
import gzip
import html
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
import pipeline as p
from PIL import ImageDraw,ImageFont
from shapely.geometry import Point,LineString,Polygon,box,shape,mapping
from shapely import covers,intersects,prepare
from shapely.ops import unary_union
from shapely.strtree import STRtree
from plan_layers import pdf_fill_region,polygon_parts,sheet_background
from architectural_geometry import source_strokes,mm_geometry
from pdf_finish_engine import PDFContext
from report_layout import artifact_path
from catalog_review import fingerprint
from image_viewer import write_report
import scale_validation

BASE=p.ROOT/'10_Архитектура_пилот'
OUT=p.ROOT/'11_Контроль_архитектуры'
CODE=Path(__file__).resolve().parent
FONT='C:/Windows/Fonts/arial.ttf'
DOC_ROOT = p.ROOT / '00_Исходники' / 'external-documents-unavailable'


def line_parts(value):
    if value.geom_type=='LineString':return [value]if value.length>1e-10 else[]
    return [line for part in getattr(value,'geoms',[])for line in line_parts(part)]


def read_accepted():
    payload=json.loads(artifact_path(BASE,'Данные_плана.js').read_text(encoding='utf-8').split('=',1)[1].rstrip(';'))
    bundle=payload.get('current_review',{})
    nodes={q['id']:q for q in payload['nodes']}
    if bundle.get('dataset_id')!=payload['dataset_id']or bundle.get('source_sha256')!=payload['summary']['source_sha256']:
        raise RuntimeError('Acceptance bundle is missing or belongs to another revision')
    if len(bundle['decisions'])!=len(nodes)or{q['node_id']for q in bundle['decisions']}!=set(nodes):raise RuntimeError('Incomplete/duplicate node acceptance')
    for row in bundle['decisions']:
        if row['decision']!='correct'or row['node_digest']!=nodes[row['node_id']]['digest']:raise RuntimeError('Stale/unaccepted node')
    with gzip.open(artifact_path(BASE,'Геометрия_и_происхождение.json.gz'),'rt',encoding='utf-8')as stream:data=json.load(stream)
    if data['summary']['source_sha256']!=p.digest(p.source()):raise RuntimeError('PDF source changed')
    if fingerprint({'source':data['summary']['source_sha256'],'geometry':data['analysis_digest']})[:24]!=payload['dataset_id']:
        raise RuntimeError('Acceptance and geometry are different revisions')
    return data,payload


def source_inventory(page,drawings,crop,scale,profile=None):
    from pdf_graphics_state import fill_region as clipped_fill,clip_strokes
    from material_profiles import default_profile
    hatch_grays=(profile or default_profile())['masonry_hatch_gray']
    fills=[];hatches=[];errors=[]
    for sid,d in enumerate(drawings):
        if not p.overlaps(crop,p.displayed_rect(page,d['rect'])):continue
        parts=None
        if d['type']in ('f','fs'):
            parts=[[(v.x,-v.y)for v in path.flattening(.2/scale,segments=3)]for path in p.path_parts(page,d,1,(0,0))]
            try:
                region=pdf_fill_region(parts,d.get('even_odd',False))
                region,evidence=clipped_fill(page,sid,region);region=region.intersection(box(*crop))
            except ValueError as error:errors.append({'source_path':sid,'error':str(error)});continue
            if not region.is_empty:fills.append({'source_path':sid,'fill':list(d['fill']),'geometry':mapping(region),
                **({'source_clip_evidence':evidence}if evidence else{})})
        if d['type']in ('s','fs')and any(p.isgray(d.get('color'),value)for value in hatch_grays):
            if parts is None:parts=[[(v.x,-v.y)for v in path.flattening(.2/scale,segments=3)]for path in p.path_parts(page,d,1,(0,0))]
            for row in clip_strokes(page,sid,[{'part':part,'points':points,'closed':False}for part,points in enumerate(parts)],mm_scale=scale):
                part=row['part'];points=row['points']
                if len(points)<2:continue
                for line in line_parts(LineString(points).intersection(box(*crop))):
                    hatches.append({'source_path':sid,'part':part,'points':list(line.coords)})
    return fills,hatches,errors


def fill_coverage(data,fills,hatches):
    scale=data['summary']['mm_per_pdf_point']
    from material_profiles import profile_for_data
    monolith_grays=profile_for_data(data)['monolith_fill_gray']
    raw_concrete={q['source_path']for q in fills if any(p.isgray(q['fill'],value)for value in monolith_grays)}
    concrete={q['source_path']for q in data['monolith']}
    claimed={q['source_path']for key in ('monolith','masonry','insulation','cladding')for q in data[key]}
    claimed.update(q['source_fill']for q in data['compound_stacks'])
    array=np.array([LineString(q['points'])for q in hatches],dtype=object);tree=STRtree(array)
    unknown=[];white=0
    for fill in fills:
        if not p.isgray(fill['fill'],1):continue
        white+=1
        if fill['source_path']in claimed:continue
        poly=shape(fill['geometry'])
        if sheet_background(poly,scale):continue    # the paper of the whole sheet: every hatch lies on it
        # As in StrokeIndex.clips: a straight hatch inside the fill is taken as drawn, the overlay is left for hatches on its outline.
        prepare(poly);near=array[tree.query(poly)]
        hits=[line if whole and len(line.coords)==2 else line.intersection(poly)
              for line,touches,whole in zip(near,intersects(poly,near),covers(poly,near))if touches]
        ink=unary_union(hits).length*scale if hits else 0
        if sum(not q.is_empty for q in hits)>=2 and ink>=20:
            unknown.append({**fill,'hatch_ink_length_mm':ink,'classification':'unassigned_hatched_underlay_requires_review',
                'material':None,'quantity_release_allowed':False})
    return {'source_fill_count':len(fills),'source_white_fill_count':white,
        'source_monolith_fill_count':len(raw_concrete),'recognized_monolith_fill_count':len(concrete),
        'missing_monolith_source_paths':sorted(raw_concrete-concrete),'unexpected_monolith_source_paths':sorted(concrete-raw_concrete),
        'unassigned_hatched_white_fills':unknown,'scope':'source fill and hatch candidates; not all architectural systems',
        'independent_semantic_completeness_confirmed':False,'quantity_release_allowed':False}


def hatch_coverage(data,hatches):
    scale=data['summary']['mm_per_pdf_point']
    host=unary_union([shape(q['geometry'])for key in ('monolith','masonry','insulation','compound_boards','compound_core')for q in data[key]])
    all_ink=unary_union([LineString(q['points'])for q in hatches])
    residual=all_ink.difference(host.buffer(.00002))
    pieces=[q for q in line_parts(residual)if q.length*scale>1]
    reportable=unary_union(pieces)
    total=all_ink.length*scale
    near_length=reportable.intersection(host.buffer(.2/scale)).length*scale
    groups=[]
    components=polygon_parts(unary_union([q.buffer(250/scale)for q in pieces]))
    raw_lines=[LineString(q['points'])for q in hatches];tree=STRtree(raw_lines)
    for index,component in enumerate(sorted(components,key=lambda q:(q.centroid.y,q.centroid.x)),1):
        members=[q for q in pieces if component.intersects(q)]
        geometry=unary_union(members);points=[pt for line in members for pt in line.coords]
        refs=[]
        for i in tree.query(geometry.buffer(.02/scale)):
            i=int(i)
            if raw_lines[i].intersection(geometry.buffer(.02/scale)).length*scale>.1:
                refs.append({'source_path':hatches[i]['source_path'],'part':hatches[i]['part']})
        maximum=max(Point(q).distance(host)*scale for q in points)
        groups.append({'id':f'О{index:02}','geometry':mapping(geometry),'bounds':list(geometry.bounds),
            'source_parts':refs,'hatch_ink_length_mm':geometry.length*scale,'maximum_endpoint_distance_to_host_mm':maximum,
            'status':'near_face_numerical_residual'if maximum<=.2 else'hatch_tips_outside_fill_require_review',
            'material':None,'generated_wall_geometry':False})
    return {'total_unique_hatch_ink_length_mm':total,'unassigned_ink_length_mm_all':residual.length*scale,
        'reportable_pieces_over_1mm':len(pieces),'reportable_ink_length_mm':reportable.length*scale,
        'reportable_ink_within_point2mm_of_host_mm':near_length,
        'covered_ink_fraction':1-residual.length/max(all_ink.length,1e-12),
        'previous_residual_pieces_over_1mm':len(data['unresolved_hatches']),
        'previous_residual_ink_length_mm':sum(LineString(q).length*scale for q in data['unresolved_hatches']),
        'checked_host_categories':['monolith','masonry','insulation','compound_boards','compound_core'],
        'residual_groups':groups,'ink_length_is_wall_quantity':False,'quantity_release_allowed':False}


def door_arc_coverage(page,drawings,data):
    import door_detector as dd
    scale=data['summary']['mm_per_pdf_point']
    from material_profiles import profile_for_data
    elements=dd.extract_elements(page,drawings,p.fitz.Rect(data['summary']['crop_pdf_display_pt']),scale,profile_for_data(data))
    templates=[json.loads((CODE/'templates'/name).read_text(encoding='utf-8'))for name in ('door-swing-v1.json','door-wide-opening-v1.json')]
    candidates={}
    for element in elements:
        for template in templates:
            arc=dd.circle_arc(element,template['circle'])
            if arc:candidates[element.key]={'source_part':list(element.key),'template_id':template['id'],**arc};break
    for row in data.get('source_quantized_arc_candidates',[]):candidates[tuple(row['source_part'])]={'template_id':'source-quantized-swing-v1',**row}
    for row in data['doors']:
        if not row.get('native_source_family'):continue
        for key in row.get('arc_sources',[]):
            candidates[tuple(key)]={'source_part':key,'template_id':'whole-native-chain-member',
                'chain_sources':row['arc_sources'],'individual_member_is_not_an_inferred_quarter':True,
                'source_vertices_replaced':False}
    known={tuple(k)for q in data['doors']for k in q.get('arc_sources',[q['arc_source']])}
    nested={(q['source_path'],q['part'])for q in data.get('source_panel_systems',{}).get('source_parts',[])
        if any('embedded_wicket_actual_swing'in roles for roles in q['evidence_references'].values())}
    assigned=known|nested
    return {'candidate_arc_count':len(candidates),'assigned_leaf_arc_count':len(known),
        'assigned_nested_wicket_arc_parts':len(nested),
        'unassigned_arc_candidates':[value for key,value in candidates.items()if key not in assigned],
        'assigned_arcs_not_reproduced':[list(q)for q in sorted(known-candidates.keys())],
        'door_block_count':len(data['door_assemblies']),'double_leaf_blocks':sum(q['leaf_count']==2 for q in data['door_assemblies']),
        'scope':'existing swing-arc templates only; sliding doors, elevator doors and other opening systems are not certified by this check',
        'independent_semantic_completeness_confirmed':False,'quantity_release_allowed':False}


def room_diagnostics(data,context):
    scale=context.scale;result=[]
    excluded={(q['source_path'],q['part'])for q in data['door_lines']}|context.tag_keys
    excluded.update(tuple(q)for frame in data['door_frames']for j in frame['jambs']for q in j['source_parts'])
    for room in data['common_rooms']:
        if room['topology_status']=='single_public_room_cell':continue
        cell=mm_geometry(shape(room['geometry']),scale);label=Point([x*scale for x in room['label_pdf']])
        options=[]
        for low,high in ((.23,1),(.35,1)):
            network=unary_union([line.intersection(cell)for row,line in context.near(cell)
                if row['key']not in excluded and low<=context.raw[row['key']].get('width_pdf_pt',0)<=high])
            split=cell.difference(network.buffer(.5,cap_style=2,join_style=2))
            cells=[q for q in polygon_parts(split)if q.covers(label)]
            options.append({'source_line_width_range_pdf_pt':[low,high],
                'label_cell_areas_m2':[q.area/1e6 for q in cells],
                'scheduled_area_m2':room['scheduled_area_m2'],
                'accepted_as_room_boundary':False})
        result.append({'id':room['id'],'name':room['name'],'label_pdf':room['label_pdf'],
            'source_geometry':room['geometry'],'merged_label_ids':room['cell_label_ids'],
            'merged_area_m2':room['topology_area_m2'],'scheduled_area_m2':room['scheduled_area_m2'],
            'subdivision_diagnostics':options,'status':'boundary_requires_independent_source_check',
            'reason':'Thin PDF lines include elevator equipment and annotations; neither an oversized merged cell nor an undersized raw-line cell is accepted.'})
    return result


def category_inventory(data):
    return [
        {'category':'Монолит','count':len(data['monolith']),'unit':'исходных заливок','status':'Геометрия узлов принята; сверяется источник'},
        {'category':'Кладка и перегородки','count':len(data['masonry']),'unit':'фрагментов заливок','status':'Материал и состав требуют связи с легендой/маркой'},
        {'category':'C112','count':len(data['compound_stacks']),'unit':'геометрических стеков','status':'Четыре обшивки и каркасная зона; заполнение не назначено'},
        {'category':'Двери','count':len(data['door_assemblies']),'unit':'единых блоков','status':'Проём + коробка + все полотна; высоты и марки требуют ведомости'},
        {'category':'Фасадные пролёты','count':len(data['facade_bays']),'unit':'геометрических пролётов','status':'Не количество оконных изделий'},
        {'category':'Ламельные экраны','count':sum(q['status']=='lamella_screen_candidate'for q in data['facade_bays']),'unit':'кандидатов экранов','status':'Ламели и крепления отдельно от дверей/окон'},
        {'category':'Обозначение облицовки','count':len(data['cladding']),'unit':'исходных обозначений','status':'Два фрагмента К04 остаются кандидатами глухого заполнения / облицовки'},
        {'category':'Утеплитель','count':len(data['insulation']),'unit':'геометрических участков','status':'Материал и марка требуют проектной спецификации'},
        {'category':'МОП','count':len(data['common_rooms']),'unit':'помещений по экспликации','status':'Шесть отдельных ячеек, две границы требуют разбора'}]


def material_legend(page,drawings):
    spans=p.native_spans(page,page.rect)
    headings=[q for q in spans if re.fullmatch(r'Условные обозначения\s*:?',q['text'].strip(),re.I)]
    entries=[]
    for heading in headings:
        h=p.fitz.Rect(heading['bbox']);font=heading['size']
        nearby=[q for q in spans if h.x0-font*3<=q['bbox'][0]<=h.x1+font*20 and abs(q['bbox'][1]-h.y1)<=font*20]
        for row in nearby:
            if not re.search(r'^\s*[-–].*(?:конструкци|стены.*блок|утеплител|перегород)',row['text'],re.I):continue
            continuations=sorted([q for q in nearby if abs(q['bbox'][0]-row['bbox'][0])<row['size'] and
                0<q['bbox'][1]-row['bbox'][1]<row['size']*2.5 and
                re.match(r'^(?:D\d|ГОСТ)',q['text'].strip())],key=lambda q:q['bbox'][1])
            parts=[row,*continuations]
            overlaps=[sid for sid,d in enumerate(drawings)if d.get('color')and d['color'][0]>.6 and d['color'][1]<.4 and d['color'][2]<.4
                and any(p.overlaps(p.fitz.Rect(q['bbox']),p.displayed_rect(page,d['rect']))for q in parts)]
            entries.append({'text':' '.join(q['text'].strip()for q in parts),'source_spans':parts,
                'heading_bbox':heading['bbox'],'red_overlay_bbox_candidates':overlaps,
                'automatic_material_assignment_allowed':False})
    result={'entries':entries,'instance_materials_changed':False,
        'scope':'Literal declarations from the pilot legend; no material inference from thickness alone.'}
    if entries:
        boxes=[q['bbox']for entry in entries for q in entry['source_spans']]
        boxes.extend(q['heading_bbox']for q in entries)
        crop=[min(q[0]for q in boxes)-8,min(q[1]for q in boxes)-8,max(q[2]for q in boxes)+8,max(q[3]for q in boxes)+8]
        target=OUT/'01_Контрольные_фрагменты/Легенда_материалов.png';target.parent.mkdir(parents=True,exist_ok=True)
        image(page,crop,target);result['image']='01_Контрольные_фрагменты/Легенда_материалов.png'
    return result


def documentation_access():
    manifest=OUT/'06_Данные/Источники_документации.json'
    if manifest.exists():
        data=json.loads(manifest.read_text(encoding='utf-8'))
        if data.get('primary_ar_network_sha256')!=p.digest(p.source()):raise RuntimeError('Network source certificate belongs to a different PDF')
        root=manifest.parent.resolve()
        for source in data['sources']:
            if source['network_pdf_sha256_verified']!=source['ocr_source_pdf_sha256']:raise RuntimeError('OCR/source PDF mismatch')
            for file in source['files']:
                path=(root/file['path']).resolve()
                if not path.is_relative_to(root)or p.digest(path)!=file['sha256']:raise RuntimeError('Cached source changed')
        return {**data,'cached_source_hashes_verified':True}
    try:return {'path':str(DOC_ROOT),'available':DOC_ROOT.is_dir(),'cached_source_hashes_verified':False}
    except OSError as error:return {'path':str(DOC_ROOT),'available':False,'error':str(error),'cached_source_hashes_verified':False}


def reference_material_evidence(pdf,data):
    widths=collections.Counter(str(q['nominal_width_mm'])for q in data['masonry'])
    return {'source_sha256':data['summary']['source_sha256'],'native_pdf_evidence':[],
        'masonry_width_counts':dict(widths),'wall_roles_requiring_context_binding':[],
        'project_door_schedule_linked_to_blocks':False,'door_heights_assigned':False,
        'facade_system_names_are_project_context_not_instance_assignments':True,
        'finish_processing_enabled':False,'quantity_release_allowed':False}


def image(page,crop,path,lines=(),color=(220,40,60)):
    rect=p.fitz.Rect(crop)&page.rect
    factor=1100/max(rect.width,rect.height)
    pix=page.get_pixmap(matrix=p.fitz.Matrix(factor,factor),clip=rect,alpha=False)
    from PIL import Image
    result=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    draw=ImageDraw.Draw(result)
    for line in lines:
        points=[((x-rect.x0)*factor,(y-rect.y0)*factor)for x,y in line.coords]
        draw.line(points,fill=color,width=3)
        for x,y in (points[0],points[-1]):draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
    result.save(path)


def render_evidence(page,data,scale_report,coverage,rooms):
    images=OUT/'01_Контрольные_фрагменты';images.mkdir(parents=True,exist_ok=True)
    selected=[]
    for role in ('fit','held_out'):
        rows=[q for q in scale_report['controls']if q['role']==role]
        for predicate in (lambda q:q['label_mm']==1050,lambda q:q['axis_angle_deg']<45,
                          lambda q:q['axis_angle_deg']>=45,lambda q:q['label_mm']>=12000):
            choices=[q for q in rows if predicate(q)and q not in selected]
            if choices:selected.append(max(choices,key=lambda q:q['label_mm']))
    for index,row in enumerate(selected,1):
        line=LineString(row['endpoints_pt']);x0,y0,x1,y1=line.bounds;b=row['label_bbox']
        crop=[min(x0,b[0])-4,min(y0,b[1])-4,max(x1,b[2])+4,max(y1,b[3])+4]
        name=f'М{index:02}.png';image(page,crop,images/name,[line],(0,135,130)if row['role']=='fit'else(180,45,150))
        row['image']='01_Контрольные_фрагменты/'+name
    scale=data['summary']['mm_per_pdf_point']
    for row in coverage['residual_groups']:
        x0,y0,x1,y1=row['bounds'];crop=[x0-250/scale,y0-250/scale,x1+250/scale,y1+250/scale]
        name=row['id']+'.png';image(page,crop,images/name,line_parts(shape(row['geometry'])))
        row['image']='01_Контрольные_фрагменты/'+name
    for index,row in enumerate(rooms,1):
        x,y=row['label_pdf'];name=f'Х{index:02}.png'
        image(page,[x-40,y-45,x+55,y+20],images/name)
        row['image']='01_Контрольные_фрагменты/'+name


def report(payload,result):
    esc=html.escape;scale=result['scale'];coverage=result['hatch_coverage'];fills=result['fill_coverage']
    controls=''.join(f'<tr><td>{index+1}</td><td>{q["label_mm"]}</td><td>{q["axis_angle_deg"]:.1f}°</td><td>{"Контроль"if q["role"]=="held_out"else"Подбор"}</td><td>{q["chain_id"]}</td><td>{q["existing_cad_residual_mm"]:+.4f}</td><td>{q["tolerance_mm"]:.1f}</td></tr>'for index,q in enumerate(scale['controls']))
    categories=''.join(f'<tr><td>{esc(q["category"])}</td><td>{q["count"]} {esc(q["unit"])}</td><td>{esc(q["status"])}</td></tr>'for q in result['categories'])
    legend=result['material_legend']
    legend_rows=''.join('<li>'+esc(q['text'])+'</li>'for q in legend['entries'])
    legend_image=f'<a href="{legend["image"]}"><img loading="eager" src="{legend["image"]}" alt="Условные обозначения материалов на листе 9"></a>'if legend.get('image')else''
    document_access='Актуальная сетевая папка сейчас не открывается. Сверку с её спецификациями завершить не удалось.'if not result['documentation']['available']else'Сетевая папка открыта проверкой вне ограниченной среды. SHA256 текущего АР совпал с локальным пилотом; SHA256 оригиналов приложений №14 и №27 совпали с происхождением OCR. Прочитаны тексты из действующих папок «Распознано». Числа из OCR-таблиц не назначены отдельным дверям.'
    if result['documentation']['available']and not result['documentation'].get('cached_source_hashes_verified'):
        document_access='Сетевая папка доступна; проверенные копии текста и сертификаты SHA256 ещё не включены в этот протокол.'
    samples=''.join(f'<article><h3>{q["label_mm"]} мм · {"контроль"if q["role"]=="held_out"else"подбор"}</h3><a href="{q["image"]}"><img loading="eager" src="{q["image"]}" alt="Размер {q["label_mm"]} мм по засечкам PDF"></a></article>'for q in scale['controls']if 'image'in q)
    residual=''.join(f'<article><h3>{q["id"]} · {"Остаток у грани"if q["status"]=="near_face_numerical_residual"else"Концы штрихов за заливкой"}</h3><a href="{q["image"]}"><img loading="eager" src="{q["image"]}" alt="{q["id"]}: остаток штриховки"></a><p>Длина штрихов {q["hatch_ink_length_mm"]:.2f} мм; наибольшее удаление концов от материала {q["maximum_endpoint_distance_to_host_mm"]:.3f} мм. Новый материал по этим линиям не создан.</p></article>'for q in coverage['residual_groups'])
    rooms=''.join(f'<article><h3>{esc(q["id"])} · {esc(q["name"])}</h3><a href="{q["image"]}"><img loading="eager" src="{q["image"]}" alt="Граница лифтового холла {esc(q["id"])}"></a><p>Экспликация: {q["scheduled_area_m2"]:.2f} м². Общая ячейка: {q["merged_area_m2"]:.2f} м². Разрезание по тонким линиям даёт {q["subdivision_diagnostics"][0]["label_cell_areas_m2"][0]:.2f} м². Оба варианта границы оставлены на проверку.</p></article>'for q in result['rooms'])
    max_error=max((abs(q['existing_cad_residual_mm'])for q in scale['controls']),default=0)
    scale_ok=scale['status']=='dimension_checks_passed'and scale['existing_cad_scale_validated']
    if not scale_ok:raise RuntimeError('Scale validation did not pass; retain the diagnostic JSON and investigate before publishing a success report')
    document=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Контроль масштаба и полноты архитектуры</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#eef3f5;color:#173449;font:17px/1.55 Arial}}header,main{{max-width:1440px;margin:auto;padding:26px}}header{{padding-bottom:0}}h1{{font-size:32px;margin:0 0 10px}}h2{{font-size:25px}}a{{color:#006595}}section,article{{background:white;border-radius:12px;padding:22px;margin:20px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:15px}}.metric{{background:#e0f0ed;padding:16px;border-radius:8px}}.metric b{{display:block;font-size:28px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:18px}}.grid article{{margin:0}}img{{width:100%;max-height:450px;object-fit:contain;cursor:zoom-in}}.notice{{background:#fff0cf;border-left:5px solid #c68a20;padding:16px}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #dae3e8}}.table{{overflow:auto}}nav{{display:flex;gap:18px;flex-wrap:wrap}}small{{color:#59707d}}@media(max-width:600px){{header,main{{padding:15px}}h1{{font-size:25px}}section{{padding:15px}}}}
    </style></head><body><header><h1>Контроль масштаба и полноты архитектуры</h1><p>PDF 57 · лист 9 · корпус 8, секции 1–2 · второй этаж</p><nav><a href="../10_Архитектура_пилот/Проверка_плана.html">Принятый план: 24 узла</a><a href="#scale">Масштаб</a><a href="#coverage">Полнота вектора</a><a href="#open">Открытые вопросы</a><a href="07_Проверки/Итоговые_проверки.json">Протокол</a></nav></header><main>
    <div class="metrics"><div class="metric"><b>{len(payload['nodes'])}</b>узла приняты пользователем</div><div class="metric"><b>{len(scale['controls'])}</b>размеров по исходным засечкам</div><div class="metric"><b>{scale['heldout_controls']}</b>контрольных размеров вне подбора</div><div class="metric"><b>{100*coverage['covered_ink_fraction']:.4f}%</b>штриховки связано с геометрией</div></div>
    <p class="notice">Масштаб прошёл геометрическую проверку. Полнота категорий и состав конструкций ещё требуют проверки. Отделка приостановлена, строительные объёмы не выпускаются.</p>
    <section id="scale"><h2>Масштаб CAD подтверждён контрольными размерами</h2><p>В размерных цепочках измеряется расстояние между центрами засечек. Привязка текста выполняется по геометрии до сравнения численных масштабов. Соседняя стеновая линия, пересекающая текст, не становится размером.</p><p>Подбор: {scale['fit_controls']} размеров на {scale['fit_chains']} цепочках. Контроль: {scale['heldout_controls']} размеров на {scale['heldout_chains']} других цепочках. Есть обе оси; цепочки подбора и контроля не пересекаются.</p><p>Существующий CAD: {scale['existing_cad_mm_per_pdf_point']:.9f} мм/пункт PDF. Независимый подбор: {scale['mm_per_pdf_point_fitted']:.9f}. Обозначение на листе — 1:200. Максимальное расхождение существующего CAD с размерами: {max_error:.4f} мм. Дробные остатки показывают численную согласованность PDF и не задают точность строительных измерений.</p><p>Старая проверка ошибочно привязала два размера 1050 мм к концам соседних линий. Новая привязка использует центры засечек и проходит без изменения принятой геометрии. <a href="06_Данные/Контроль_масштаба.json">Все исходные ссылки и проверки JSON</a>.</p><div class="grid">{samples}</div><details><summary>Все {len(scale['controls'])} контрольных привязок</summary><div class="table"><table><tr><th>№</th><th>Размер, мм</th><th>Направление</th><th>Роль</th><th>Цепочка</th><th>Ошибка CAD, мм</th><th>Допуск, мм</th></tr>{controls}</table></div></details></section>
    <section id="coverage"><h2>Полнота по исходным заливкам и штриховке</h2><p>Все {fills['source_monolith_fill_count']} исходных заливок монолита присутствуют в распознанном наборе. Неучтённых белых подложек с достаточной штриховкой: {len(fills['unassigned_hatched_white_fills'])}. Это проверка охвата заданных признаков, а не подтверждение всех типов архитектуры.</p><p>Проверены все {result['door_arcs']['candidate_arc_count']} дуг действующих дверных шаблонов; непривязанных кандидатов: {len(result['door_arcs']['unassigned_arc_candidates'])}. Два полотна двупольной двери остаются одним блоком. Эта проверка не подтверждает полноту раздвижных и лифтовых дверей.</p><p>Прежний остаток: {coverage['previous_residual_pieces_over_1mm']} фрагмента / {coverage['previous_residual_ink_length_mm']:.2f} мм штрихов. Дополнительная сверка учитывает также уже найденные монолит и обшивки C112. Вне всех этих геометрий остались {coverage['reportable_pieces_over_1mm']} фрагмента штрихов длиннее 1 мм, суммарно {coverage['reportable_ink_length_mm']:.2f} мм. Из них {coverage['reportable_ink_within_point2mm_of_host_mm']:.2f} мм лежат в пределах 0,2 мм от грани. Длина штриха не является длиной стены или строительным объёмом.</p><div class="table"><table><tr><th>Категория</th><th>Найдено на пилоте</th><th>Граница подтверждения</th></tr>{categories}</table></div><p><a href="06_Данные/Охват_исходного_PDF.json">Охват исходного PDF и все остатки JSON</a></p><div class="grid">{residual}</div></section>
    <section id="open"><h2>Что мешает завершить приёмку архитектуры</h2><p>DOOR_BLOCK_020: исходные грани дают глубины около 80,0 и 68,5 мм. Неравномерная глубина сохранена как вопрос к проёму; единая глубина не назначена. Два фасадных фрагмента К04 остаются альтернативами «глухое заполнение / облицовка». Типы профилей, материалы стен, марки и высоты изделий требуют проектных оснований.</p><p>Для холлов нельзя использовать произвольные линии оборудования лифта как границы помещений. Ниже показана проверяемая причина незамкнутой топологии; площадь по экспликации не используется для придумывания контура.</p><div class="grid">{rooms}</div><p><a href="06_Данные/Границы_МОП.json">Диагностика границ МОП</a> · <a href="06_Данные/Условия_готовности.json">Условия готовности архитектуры</a></p></section>
    <section id="materials"><h2>Материалы</h2>{legend_image}<ul>{legend_rows}</ul><p>{document_access}</p></section>
    <footer><p>Принятая версия 10, её 24 решения, CAD и PDF сохранены без изменения. Проверка выполнена только на странице 57; исходный DWG/DXF и отделочные стадии при распознавании не использовались.</p></footer></main></body></html>'''
    write_report(OUT/'Проверка_архитектуры.html',document)


def main():
    OUT.mkdir(exist_ok=True)
    data,payload=read_accepted()
    protected={str(path):p.digest(path)for path in BASE.rglob('*')if path.is_file()}
    blocked=[]
    recognition_active=True
    def guard(event,args):
        if recognition_active and event=='open'and isinstance(args[0],(str,bytes))and str(args[0]).lower().endswith(('.dwg','.dxf')):
            blocked.append(str(args[0]));raise RuntimeError('CAD read forbidden in architecture quality stages')
    sys.addaudithook(guard)
    from contextlib import ExitStack
    from unittest.mock import patch
    with ExitStack()as stack:
        for name in ('pdf_finish_engine.recognize','common_finish.recognize_common_finish',
                     'common_finish.complete_junctions','plaster_returns.recognize_short_returns'):
            stack.enter_context(patch(name,side_effect=RuntimeError('Finish stage forbidden: '+name)))
        record=json.loads(p.REGISTER.read_text(encoding='utf-8'))[data['summary']['pdf_page']-1]
        with p.fitz.open(p.source())as pdf:
            page=pdf[data['summary']['pdf_page']-1];drawings=page.get_drawings()
            crop=p.fitz.Rect(record['views'][0]['crop_pdf_display_pt'])
            scale_report=scale_validation.analyze(page,drawings,crop,scale_validation.native_spans(page,crop),
                record['scale_labels'],data['summary']['mm_per_pdf_point'])
            from material_profiles import profile_for_data
            fills,hatches,errors=source_inventory(page,drawings,p.fitz.Rect(data['summary']['crop_pdf_display_pt']),data['summary']['mm_per_pdf_point'],profile_for_data(data))
            fill_report=fill_coverage(data,fills,hatches);hatch_report=hatch_coverage(data,hatches)
            door_report=door_arc_coverage(page,drawings,data)
            context=PDFContext(source_strokes(page,data['summary']['crop_pdf_display_pt']),p.native_spans(page,page.rect),data['summary']['mm_per_pdf_point'])
            rooms=room_diagnostics(data,context)
            render_evidence(page,data,scale_report,hatch_report,rooms)
            legend=material_legend(page,drawings)
            reference_materials=reference_material_evidence(pdf,data)
    recognition_active=False
    documentation=documentation_access()
    gates={'node_geometry_reviewed':True,'accepted_node_count':len(payload['nodes']),
        'scale_dimensions_passed':scale_report['status']=='dimension_checks_passed',
        'existing_cad_scale_validated':scale_report['existing_cad_scale_validated'],
        'network_documentation_available':documentation['available'],
        'cached_documentation_hashes_verified':documentation.get('cached_source_hashes_verified',False),
        'source_monolith_fills_accounted_for':not fill_report['missing_monolith_source_paths']and not fill_report['unexpected_monolith_source_paths'],
        'swing_template_arcs_accounted_for':not door_report['unassigned_arc_candidates']and not door_report['assigned_arcs_not_reproduced'],
        'room_boundaries_complete':not rooms,'all_opening_voids_complete':all(q['opening']['geometry']is not None for q in data['door_assemblies']),
        'facade_product_types_confirmed':False,'wall_materials_and_build_ups_confirmed':False,
        'independent_semantic_completeness_confirmed':False,'architecture_accepted':False,
        'finish_processing_enabled':False,'quantity_release_allowed':False,'batch_enabled':False}
    result={'source_sha256':data['summary']['source_sha256'],'pdf_page':data['summary']['pdf_page'],
        'reviewed_dataset_id':payload['dataset_id'],'scale':scale_report,'fill_coverage':fill_report,
        'hatch_coverage':hatch_report,'door_arcs':door_report,'rooms':rooms,'categories':category_inventory(data),
        'material_legend':legend,'reference_materials':reference_materials,'documentation':documentation,'gates':gates}
    target=OUT/'06_Данные';target.mkdir(exist_ok=True)
    for name,value in [('Контроль_масштаба.json',scale_report),('Охват_исходного_PDF.json',{'fills':fill_report,'hatches':hatch_report}),
                       ('Охват_дверных_дуг.json',door_report),
                       ('Легенда_материалов.json',legend),('Доступность_документации.json',documentation),
                       ('Сверка_архитектурных_источников.json',reference_materials),
                       ('Границы_МОП.json',rooms),('Условия_готовности.json',gates)]:p.write_json(target/name,value)
    report(payload,result)
    changed=[path for path,sha in protected.items()if not Path(path).exists()or p.digest(path)!=sha]
    if changed or errors:raise RuntimeError('Source/accepted-artifact verification failed: '+str((changed,errors)))
    final={'source_sha256':data['summary']['source_sha256'],'reviewed_dataset_id':payload['dataset_id'],
        'accepted_files_preserved':len(protected),'accepted_files_changed':changed,
        'runtime_native_cad_reads_forbidden':True,'attempted_native_cad_reads':blocked,'finish_stage_calls_forbidden':True,
        'source_fill_conversion_errors':errors,'scale_status':scale_report['status'],
        'scale_controls':len(scale_report['controls']),'heldout_controls':scale_report['heldout_controls'],
        'existing_cad_scale_validated':scale_report['existing_cad_scale_validated'],
        'rules_sha256':{name:p.digest(CODE/name)for name in ('architecture_audit.py','scale_validation.py')},
        'architecture_accepted':False,'quantity_release_allowed':False}
    p.write_json(OUT/'07_Проверки/Итоговые_проверки.json',final)
    print(json.dumps({'checks':final,'gates':gates,'hatch_groups':len(hatch_report['residual_groups']),
        'unassigned_hatched_white_fills':len(fill_report['unassigned_hatched_white_fills'])},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    argparse.ArgumentParser().parse_args();main()
