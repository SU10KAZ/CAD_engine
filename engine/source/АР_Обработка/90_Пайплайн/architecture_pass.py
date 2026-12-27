"""One PDF pilot: architecture, independent of all plaster/finish stages."""
from __future__ import annotations
import argparse
import copy
import gzip
import json
from pathlib import Path
import pipeline as p
from PIL import ImageDraw
from shapely.geometry import shape, LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree
import plan_layers
import full_plan_pass as fp
from architectural_geometry import (source_strokes, detect_frames, extract_common_rooms,
    room_domains, mm_geometry)
from pdf_finish_engine import PDFContext
from door_openings import opening_components
from door_assemblies import build_door_assemblies, write_door_schedule
from facade_systems import classify_systems
from construction_sequence import build_sequence, outline_order, OUTLINE_STAGES
from catalog_review import fingerprint
from plan_review_history import read_history
from report_layout import artifact_path

CODE=Path(__file__).resolve().parent
BASE=p.ROOT/'08_PDF_проход_v2'
PREVIOUS=p.ROOT/'09_Очередность_и_примыкания'
OUT=p.ROOT/'10_Архитектура_пилот'
RULE_FILES=['architecture_pass.py','architectural_geometry.py','plan_layers.py','door_detector.py','full_plan_pass.py',
    'door_openings.py','door_assemblies.py','facade_systems.py','construction_sequence.py',
    'templates/c112-layer-stack-v1.json','templates/construction-sequence-v1.json']
FINISH_KEYS=('plaster','plaster_returns','finish_detection','common_finish_paths',
    'common_finish_surfaces','common_finish_summary','finish_junction_qa')
CORE_KEYS=('monolith','masonry','insulation','cladding','doors','door_lines','openings',
    'compound_stacks','compound_boards','compound_core')


def without_finishes(data):
    data=copy.deepcopy(data)
    for key in FINISH_KEYS:data.pop(key,None)
    for key in ('common_finish','finish_rules_sha256','existing_plaster_20_contours',
                'plaster_inside_host_mm2','thin_contour_classes','review_revision'):
        data['summary'].pop(key,None)
    # Cached finish decisions cannot define the architecture QA remainder.
    data['thin_contours']=copy.deepcopy(data.get('thin_candidates',[]))
    data['summary']['thin_parallel_contours_requiring_review']=len(data['thin_contours'])
    return data


def recognize_architecture(data,strokes,spans,bays):
    data=without_finishes(data)
    scale=data['summary']['mm_per_pdf_point'];crop=data['summary']['crop_pdf_display_pt']
    context=PDFContext(strokes,spans,scale)
    data.update(classify_systems(data,bays))
    data['door_frames']=opening_components(data,detect_frames(data,context),scale)
    gate_data={**data,'doors':data.get('gate_leaves',[]),'openings':data.get('gate_openings',[]),'door_lines':data.get('gate_lines',[])}
    data['gate_frames']=opening_components(gate_data,detect_frames(gate_data,context),scale,width_max_mm=12000)
    gate_data['door_frames']=data['gate_frames'];data['gate_assemblies']=build_door_assemblies(gate_data)
    for gate in data['gate_assemblies']:
        gate.update(id=gate['id'].replace('GATE_OPENING_','GATE_BLOCK_'),quantity_unit='gate_block',status='source_gate_candidate_requires_review')
    from source_system_integration import panel_assemblies
    data['closure_assemblies']=panel_assemblies(data.get('source_panel_systems',{}),scale,data['summary']['calibration_status'])
    data['summary']['source_closure_systems']=len(data['closure_assemblies'])
    rooms=extract_common_rooms(spans,crop)
    working={**data,'_plan_spans':[q for q in spans if box(*crop).covers(Point(q['origin']))]}
    room_domains(working,rooms,data['door_frames'],scale,crop,context,include_finishes=False)
    from room_schedule import validate_repeated_labels
    validate_repeated_labels(rooms)
    data['common_rooms']=rooms
    data['door_assemblies']=build_door_assemblies(data)
    data['summary']['gate_blocks']=len(data['gate_assemblies'])
    data['construction_sequence']=build_sequence(data,mode='architecture')
    data['summary'].update(processing_mode='architecture',finish_processing_enabled=False,
        architecture_version='pdf-architecture-v1',analysis_version='pdf-architecture-v1',door_blocks=len(data['door_assemblies']),
        door_frames_are_separate_elements=False,
        door_scope='one block = opening void + frame + all leaves',quantity_release_allowed=False)
    return data


def review_context():
    history={};scopes=[]
    for report in (BASE,PREVIOUS):
        for id,rows in read_history(report).items():history.setdefault(id,[]).extend(rows)
        payload=json.loads(artifact_path(report,'Данные_плана.js').read_text(encoding='utf-8').split('=',1)[1].rstrip(';'))
        nodes={q['id']:q for q in payload['nodes']}
        for file in sorted((report/'07_Проверки/Отзывы').glob('*.json')):
            bundle=json.loads(file.read_text(encoding='utf-8'))
            for q in bundle.get('decisions',[]):
                # This is a reviewer-scoped hypothesis, never a universal detector.
                note=q.get('note','').lower()
                if q['decision'] in ('mixed','unclear') and 'глух' in note and 'заполн' in note:
                    scopes.append({'node_id':q['node_id'],'crop':nodes[q['node_id']]['crop'],
                        'source_dataset_id':bundle['dataset_id'],'source_node_digest':q['node_digest'],
                        'source_report':report.name,'note':q['note'],'reviewer':q['reviewer']})
    return history,scopes


def apply_review_hypotheses(data,scopes):
    candidates=[]
    for row in data['cladding']:
        poly=Polygon(row['points'])
        related=[q for q in scopes if poly.intersection(box(*q['crop'])).area>poly.area*.5]
        if related:
            candidates.append({**row,'category_status':'requires_review',
                'candidate_types':['opaque_facade_infill','facade_cladding'],
                'review_scopes':related,'material':None,'quantity_release_allowed':False})
    data['facade_review_candidates']=candidates


def review_dispositions(data):
    rows=[]
    for id,history in data['review_history'].items():
        for row in history:
            if row.get('source_report')!=PREVIOUS.name or 'decision'not in row:continue
            note=row.get('note','').lower()
            if 'штукатур' in note or 'смотри к13' in note:
                action='finish_work_paused';detail='Сохранено для будущей отделки; активная архитектура не меняется по этому замечанию.'
            elif any(q.get('node_id')==id for c in data['facade_review_candidates']for q in c['review_scopes']):
                action='facade_category_requires_review';detail='Геометрия сохранена в отдельном слое кандидатов: глухое заполнение / облицовка. Тип не утверждён.'
            elif 'ламели' in note or 'оранжевая' in note:
                action='layer_explanation_added';detail='Разделены цвета ламелей, утеплителя и подсистемы; добавлен отдельный переключатель ламелей и креплений.'
            elif row['decision']=='correct':
                action='accepted_for_source_revision_only';detail='Решение относится к проверенной версии 09; текущий набор требует новой проверки.'
            elif 'часть двери' in note or 'смотри п01' in note:
                action='one_door_block_presentation';detail='Проём, коробка и все полотна объединены в один красный слой и BLOCK/INSERT; отдельного количества частей нет. Требует повторной проверки.'
            else:
                action='unresolved_review_requested';detail='Сохранено замечание о смешении слоёв. В архитектурном представлении отделка отключена; точная причина без пояснения не считается устранённой.'
            rows.append({'node_id':id,'source_dataset_id':row['source_dataset_id'],
                'source_node_digest':row['node_digest'],'reviewer':row['reviewer'],
                'decision':row['decision'],'note':row.get('note',''),'action':action,
                'response':detail,'new_geometry_approved':False})
    return rows


def verification(data,baseline):
    preserved={key:fingerprint(data[key])==fingerprint(baseline[key]) for key in CORE_KEYS}
    blocks=data['door_assemblies'];leaves=[id for q in blocks for id in q['leaf_ids']]
    voids=[q for q in blocks if q['opening']['geometry'] is not None]
    host=unary_union([shape(q['geometry'])for key in ('monolith','masonry','compound_boards','compound_core')for q in data[key]])
    scale=data['summary']['mm_per_pdf_point']
    core=host.buffer(-.1/scale)
    intrusion=max((shape(q['opening']['geometry']).intersection(core).area*scale**2 for q in voids),default=0)
    result={'processing_mode':'architecture','finish_processing_enabled':False,
        'base_architecture_preserved':preserved,'all_base_architecture_preserved':all(preserved.values()),
        'active_finish_objects':sum(len(data.get(key,[])) for key in FINISH_KEYS),
        'door_blocks':len(blocks),'door_leaf_components':len(leaves),
        'one_block_per_opening':len(blocks)==len(data['openings']),
        'every_leaf_owned_once':len(leaves)==len(set(leaves))==len(data['doors']),
        'door_frames_counted_separately':any(q['frame_is_separate_quantity'] for q in blocks),
        'openings_counted_separately':any(q['opening_is_separate_quantity'] for q in blocks),
        'source_supported_opening_voids':len(voids),'opening_voids_requiring_review':len(blocks)-len(voids),
        'opening_intrusion_into_structural_host_max_mm2':intrusion,
        'guessed_door_heights':any(q['sizes']['height_mm']is not None for q in blocks),
        'single_public_room_cells':sum(q['topology_status']=='single_public_room_cell' for q in data['common_rooms']),
        'rooms_requiring_review':sum(q['topology_status']!='single_public_room_cell' for q in data['common_rooms']),
        'calibration_status':data['summary']['calibration_status'],
        'facade_systems':data['facade_system_checks'],
        'opaque_infill_or_cladding_candidates':len(data.get('facade_review_candidates',[])),
        'independent_completeness_confirmed':False,'architecture_accepted':False,
        'quantity_release_allowed':False,'scope':'one PDF pilot; geometric QA, not engineering acceptance'}
    if not all(preserved.values()) or result['active_finish_objects'] or not result['one_block_per_opening'] or not result['every_leaf_owned_once']:
        raise RuntimeError('Architecture preservation/ownership check failed')
    if result['door_frames_counted_separately'] or result['openings_counted_separately'] or intrusion>.5:
        raise RuntimeError('Opening void / door block semantics failed')
    if result['facade_systems']['door_parts_in_lamella_band']:raise RuntimeError('Door parts in lamella band')
    return result


def remaining_questions(data):
    openings=[]
    for block in data['door_assemblies']:
        op=block['opening']
        if op['geometry'] is not None:continue
        faces=op.get('jamb_faces',[])
        openings.append({'door_block_id':block['id'],'opening_id':block['opening_id'],
            'status':op['status'],'jamb_faces':faces,
            'measured_side_depths_mm':[q['normal_interval_mm'][1]-q['normal_interval_mm'][0] for q in faces],
            'depth_difference_mm':abs((faces[0]['normal_interval_mm'][1]-faces[0]['normal_interval_mm'][0])-
                (faces[1]['normal_interval_mm'][1]-faces[1]['normal_interval_mm'][0])) if len(faces)==2 else None,
            'resolution':'Keep both PDF wall faces; do not force one depth or fabricate a closed void.'})
    rooms=[q for q in data['common_rooms']if q['topology_status']!='single_public_room_cell']
    return {'openings':openings,'rooms':rooms,'facade_categories':data.get('facade_review_candidates',[]),
        'facade_profile_types':'candidate subsystem and glazing profiles; product system requires confirmation',
        'calibration_status':data['summary']['calibration_status'],
        'completeness':{'unresolved_hatch_pieces':len(data['unresolved_hatches']),
            'unresolved_hatch_length_mm':data['summary']['unassigned_wall_hatch_length_mm'],
            'independent_reference_checked':False},
        'paused_finish_reviews':[{'node_id':id,'rows':rows}for id,rows in data.get('review_history',{}).items()
            if any('штукатур' in q.get('note','').lower() or 'смотри к13' in q.get('note','').lower() for q in rows)],
        'quantity_release_allowed':False}


def architecture_nodes(data):
    result=[]
    for index,row in enumerate(data['architecture_questions']['openings'],1):
        frame=next(q for q in data['door_frames']if q['opening_id']==row['opening_id'])
        bounds=unary_union([shape(q['geometry']) for q in frame['jambs']]).bounds
        x0,y0,x1,y1=bounds
        depths=', '.join(f'{q:.1f}' for q in row['measured_side_depths_mm'])
        result.append({'id':f'А{index:02}','title':row['door_block_id']+': разные грани проёма',
            'crop':[x0-8,y0-8,x1+8,y1+8],
            'check':f'Глубины по двум исходным граням: {depths} мм (масштаб не принят). Сохранены обе грани; замкнутый контур не придуман.'})
    offset=len(result)
    for index,room in enumerate(data['architecture_questions']['rooms'],offset+1):
        x,y=room['label_pdf'];bounds=shape(room['geometry']).bounds if room.get('geometry')else(x-10,y-10,x+10,y+10)
        # Room candidates can cover a large merged cell; keep a readable review around its label.
        crop=[max(bounds[0]-3,x-45),max(bounds[1]-3,y-45),min(bounds[2]+3,x+45),min(bounds[3]+3,y+45)]
        result.append({'id':f'А{index:02}','title':room['id']+' · '+room['name'],
            'crop':crop,'check':'Граница зоны требует проверки: '+room['topology_status']+'. Метки в общей ячейке: '+', '.join(room.get('cell_label_ids',[]))+'. Не делить по догадке.'})
    # Preserve door review locations from v09, with architecture-only instructions.
    previous=json.loads((PREVIOUS/'Сложные_узлы.json').read_text(encoding='utf-8'))
    result.extend({**{k:q[k]for k in ('id','title','crop')},
        'check':'Проём, коробка и все полотна показаны одним красным дверным блоком. Отдельный прямоугольник как самостоятельный материал или количество не добавляется. Отделка приостановлена.'}
        for q in previous if q['id'].startswith('П'))
    return result


def configure_rendering():
    fp.OUT=OUT
    styles={key:value for key,value in fp.STYLES.items()if key not in ('plaster','finish_surfaces','finish_returns')}
    styles['doors']=('Дверной блок: проём, коробка, все полотна',(220,35,35),'03_ДВЕРИ_БЛОКИ',1)
    styles['profiles']=('Оконные / витражные профили: кандидаты',(0,150,150),'04_ОКОННЫЕ_ПРОФИЛИ_КАНДИДАТЫ',4)
    styles['screens']=('Ламели: фиолетовые штрихи',(90,65,200),'08_ЛАМЕЛИ_ТЕХНИШ',8)
    styles['insulation']=('Утеплитель: золотистый контур и штриховка',(190,140,15),'05_УТЕПЛИТЕЛЬ',30)
    styles['subsystem']=('Крепления / подсистема: коричневые кандидаты',(135,80,20),'04_ПОДСИСТЕМА_КАНДИДАТЫ',34)
    styles['facade_candidates']=('Глухое заполнение / облицовка: тип проверить',(0,90,140),'QA_ФАСАД_ГЛУХОЕ_ИЛИ_ОБЛИЦОВКА',140)
    OUTLINE_STAGES['facade_candidates']='assembly_layers'
    fp.STYLES={key:styles[key] for key in outline_order(list(styles))}


class ArchitectureScene(fp.Scene):
    def __init__(self,data):
        super().__init__(data)
        self.layers['doors']['polygons']=[shape(q['geometry'])for frame in data['door_frames']for q in frame['jambs']]
        if data.get('source_native_swing_display_intervals'):
            from source_native_swing import display_rows
            rows=display_rows(data)
            prior=self.unique_lines([LineString(q['points'])for q in rows if q.get('role')!='native_source_interval'])
            native=[LineString(q['points'])for q in rows if q.get('role')=='native_source_interval']
            self.layers['doors']['lines']=prior+[line for line in native if line.length>0]
        if 'gates'in self.layers:
            self.layers['gates']['polygons']=[shape(q['geometry'])for frame in data.get('gate_frames',[])for q in frame['jambs']]
            self.layers['gates']['lines']=self.unique_lines([LineString(q['points'])for q in data.get('gate_lines',[])])
        if 'closures'in self.layers:
            self.layers['closures']['lines']=self.unique_lines([LineString(q['points'])for block in data.get('closure_assemblies',[])for q in block['leaf_and_swing_parts']])
        self.layers['profiles']['lines']=self.unique_lines([LineString(q['points'])for q in data['window_profiles']])
        self.layers['subsystem']['lines']=self.unique_lines([LineString(q['points'])for q in data['facade_subsystem_profiles']])
        candidate_ids={q['source_path']for q in data['facade_review_candidates']}
        self.layers['cladding']['polygons']=[Polygon(q['points'])for q in data['cladding']if q['source_path']not in candidate_ids]
        self.layers['facade_candidates']['polygons']=[Polygon(q['points'])for q in data['facade_review_candidates']]
        self.layers['qa']['lines']=self.unique_lines([LineString(q['points'])for q in data['display_shared']]+
            [LineString(q)for q in data['unresolved_hatches']])
        for layer in self.layers.values():
            layer['polygon_tree']=STRtree(layer['polygons']);layer['line_tree']=STRtree(layer['lines'])

    def paint(self,key,crop,size,factor):
        image=super().paint(key,crop,size,factor)
        if key=='doors':
            pen=ImageDraw.Draw(image)
            for block in self.data['door_assemblies']:
                op=block['opening']
                lines=[shape(op['geometry']).boundary]if op['geometry']else[shape(q['geometry'])for q in op['jamb_faces']]
                for line in lines:
                    if line.intersects(box(*crop)):
                        pen.line([((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in line.coords],fill=(220,35,35,170),width=2)
        return image


def main(reuse_base=False):
    acceptance=OUT/'07_Проверки/Приемка_узлов.json'
    if acceptance.exists()and json.loads(acceptance.read_text(encoding='utf-8')).get('accepted_nodes',0):
        raise RuntimeError('Reviewed architecture is immutable. Run architecture_audit.py for the remaining checks; create a new revision before changing geometry.')
    OUT.mkdir(exist_ok=True)
    if reuse_base:
        from construction_pass import load_base
        baseline=load_base()
    else:
        plan_layers.OUT=p.ROOT.parent/'_work/architecture_base'
        baseline=plan_layers.analyze(include_finishes=False)
    with p.fitz.open(p.source())as pdf:
        page=pdf[baseline['summary']['pdf_page']-1]
        windows=json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8'))
        data=recognize_architecture(baseline,source_strokes(page,baseline['summary']['crop_pdf_display_pt']),
            p.native_spans(page,page.rect),windows['bays'])
        data['review_history'],scopes=review_context();apply_review_hypotheses(data,scopes)
        data['review_dispositions']=review_dispositions(data)
        checks=verification(data,baseline)
        data['summary']['architecture']=checks
        data['summary']['construction_rules_sha256']={q:p.digest(CODE/q)for q in RULE_FILES}
        data['architecture_questions']=remaining_questions(data)
        data['architecture_nodes']=architecture_nodes(data)
        data['analysis_digest']=fingerprint(data)
        path=artifact_path(OUT,'Геометрия_и_происхождение.json.gz');path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wt',encoding='utf-8')as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'))
        for name,value in [('Архитектурная_проверка.json',checks),('История_замечаний.json',data['review_history']),
            ('Разбор_замечаний_редакции09.json',data['review_dispositions']),
            ('Последовательность_строительства.json',data['construction_sequence']),
            ('Вопросы_архитектуры.json',data['architecture_questions']),('Проверка_классификации.json',data['summary'])]:
            path=artifact_path(OUT,name);path.parent.mkdir(parents=True,exist_ok=True);p.write_json(path,value)
        schedule=OUT/'06_Данные';schedule.mkdir(exist_ok=True)
        p.write_json(schedule/'Дверные_блоки.json',{'quantity_unit':'door_block','frames_counted_separately':False,
            'openings_counted_separately':False,'door_blocks':data['door_assemblies'],'quantity_release_allowed':False})
        write_door_schedule(schedule/'Ведомость_дверных_блоков.csv',data['door_assemblies'])
        configure_rendering();scene=ArchitectureScene(data)
        specs=fp.make_images(data,scene,page)
        cad=fp.semantic_cad(data,scene)
        fp.webpage(data,specs,cad)
        p.write_json(artifact_path(OUT,'Итог_прохода.json'),{'summary':data['summary'],'checks':checks,'cad':cad,
            'quantity_release_allowed':False,'batch_enabled':False})
        print(json.dumps(checks,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-base',action='store_true')
    main(parser.parse_args().reuse_base)
