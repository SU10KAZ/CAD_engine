"""Local illustrated element reference, candidates, and versioned human review."""
from __future__ import annotations
import argparse
import collections
import gzip
import html
import json
import math
import re
import shutil
from pathlib import Path
import pipeline as p
from PIL import Image,ImageDraw
from shapely.geometry import LineString,box
from shapely.strtree import STRtree
from catalog_review import fingerprint,case_digest,validate_review,readiness

OUT=p.ROOT/'06_Справочник_элементов'
PILOT=p.ROOT/'Пилот_Лист_9'
RECIPE_PATH=Path(__file__).resolve().parent/'templates'/'element-reference-v1.json'
RECIPE=json.loads(RECIPE_PATH.read_text(encoding='utf-8'))
POLICY={'minimum_fully_reviewed_examples':2,'minimum_distinct_pdfs':2,
        'minimum_distinct_projects':2,'minimum_held_out_negatives':1,
        'designer_diversity_required':False}


def definitions():
    # Coordinates belong to examples. Portable class definitions contain only rules.
    rows=[
     ('door_leaf','Дверное полотно и дуга','Проемы','Дуга, ось вращения, стороны полотна и торец','Стены и коробка не входят в полотно',True),
     ('door_double','Двупольная дверь: две створки','Проемы','Две створки сходятся в закрытом положении; общий проем','Две соседние независимые двери',True),
     ('door_frame','Дверная коробка и примыкания','Проемы','Профиль по краям проема и связь с петлей/полотном','Фрагменты стены рядом с проемом',False),
     ('door_hardware','Дверные ручки и фурнитура','Проемы','Малая геометрия на полотне или коробке','Штриховка и размерные засечки',False),
     ('window','Оконный / витражный элемент','Фасад','Продольные и поперечные профили; узел через зону утеплителя','Глухое/открывающееся пока неизвестно; утеплитель отдельный материал',True),
     ('lamella','Ламели / решетка технической ниши','Фасад','Ряд одинаковых поперечных элементов с регулярным шагом','Оконные импосты и ограждения',True),
     ('shared_junction','Общий узел окна и ламелей','Фасад','Один исходный штрих принадлежит двум соседним группам','До приемки хранится на слое QA',False),
     ('concrete','Монолит: стены, пилоны, колонны','Стены и материалы','Заливка связана с монолитом в легенде проекта','Разделение на колонну и стену требует отдельной проверки',True),
     ('concrete_hatch','Штриховка монолита','Стены и материалы','Штрихи внутри контура серой монолитной заливки','Рисунок штриховки без контекста материала',True),
     ('wall_200','Стена 200 мм: гипсовые блоки по легенде','Стены и материалы','Парные контуры, толщина около 200 мм, штриховка и легенда','Материал не переносится на другой проект по одной толщине',True),
     ('wall_80','Перегородка 80 мм: гипсовые блоки по легенде','Стены и материалы','Парные контуры, толщина около 80 мм и штриховка','Тонкий профиль двери или окна',True),
     ('wall_100','Перегородка 100 мм: газобетон по легенде','Стены и материалы','Парные контуры, толщина около 100 мм и штриховка','Отделка и слой утеплителя',True),
     ('wall_outline','Контуры стен: состав не определен','Стены и материалы','Толстые строительные контуры; связь с материалом пока не установлена','Толщина линии на печати не равна толщине стены',True),
     ('insulation','Минераловатный утеплитель','Стены и материалы','Рисунок, положение в наружной стене и легенда проекта','Профиль перед утеплителем остается в оконной конструкции',False),
     ('finish','Существующая штукатурка / отделка','Стены и материалы','Самостоятельная полоса и связь с типом стены / ведомостью отделки','Не добавлять 10 мм по умолчанию; материала на пилоте не подтверждено',False),
     ('bath','Ванна','Оборудование','Продолговатая чаша, контур и слив','Раковина, душевая и объединенная группа приборов',True),
     ('wc','Унитаз','Оборудование','Замкнутый округлый контур чаши и внутренние контуры','Биде и другой похожий прибор требуют отдельного варианта',True),
     ('basin','Умывальник','Оборудование','Чаша, слив, контур; типичный отдельный символ','Кухонная мойка и смешанная группа',True),
     ('kitchen_sink','Кухонная мойка','Оборудование','Чаша с боковой зоной и смесителем в кухонном контексте','Умывальник похожего размера',True),
     ('hob','Варочная панель','Оборудование','Компактный контур и четыре круглых нагревательных элемента','Четыре соседних круглых обозначения',True),
     ('fridge_symbol','Холодильник: условный знак','Оборудование','Повторяющиеся знаки снежинок в кухонной зоне','Условный знак не подтверждает весь корпус прибора',True),
     ('dishwasher_symbol','Посуда / капли: условный знак','Оборудование','Символ посуды и капель; назначение уточнить','Не считать автоматически подтвержденной посудомоечной машиной',True),
     ('round_equipment','Круглый знак оборудования: тип уточнить','Оборудование','Повторяемый круглый знак с внутренними элементами','Не приписывать назначение без легенды',True),
     ('equipment_assembly','Составная группа оборудования','Оборудование','Связная группа из нескольких приборов или деталей','Группу нужно разделить перед поштучным подсчетом',True),
     ('stairs','Лестница: ступени и контуры','Вертикальные связи','Ряд параллельных ступеней с повторяющимся шагом','Ламели, решетки, размерная сетка',True),
     ('railing','Ограждение / поручень','Вертикальные связи','Продольные линии у края лестницы или площадки','Контур стены и границы ступеней',False),
     ('lift','Лифт: кабина и вход','Вертикальные связи','Марка Лф и контуры кабины / дверей в шахте','Марка лифта сама по себе не определяет границу кабины',False),
     ('shaft','Шахта / инженерный канал','Вертикальные связи','Метки ОВ, ВК, ПД и замкнутый строительный контур','Надпись не подтверждает площадь или состав стен шахты',False),
     ('room_tag','Марка помещения','Обозначения','Текст номера помещения и рамка','Контур помещения строится отдельно',False),
     ('apartment_tag','Марка квартиры','Обозначения','Номер квартиры и табличка площадей','Площади из таблички не заменяют геометрию помещений',False),
     ('dimension','Размерная цепь / контрольный размер','Обозначения','Число, размерная линия и две засечки','Выносная линия и длинная ось',True),
     ('axis','Координационная ось','Обозначения','Длинная штрихпунктирная линия и марка оси','Линия разреза или условная граница зоны',True),
     ('level','Отметка высоты','Обозначения','Знак отметки и значение со знаком плюс/минус','Площадь, номер или высота из другого вида',False),
     ('section','Обозначение разреза','Обозначения','Утолщенный конец, стрелка и номер разреза','Ось, засечка размера, дверь',False),
     ('fire_tag','Пожарная марка EI / EIS','Обозначения','Печатная марка EI/EIS и числовое значение','Привязку марки к конкретной двери проверить отдельно',False),
     ('zone','Пунктирная граница зоны','Обозначения','Замкнутые/связанные цветные штриховые контуры','Контур стены или граница помещения',True),
     ('text','Прочие надписи','Обозначения','Настоящий PDF-текст с исходной позицией и поворотом','Текст не превращается в строительный объект',True),
     ('legend','Условные обозначения и материалы','Оформление','Образец, подпись, связь с составом стены','Образцы в этом PDF частично растровые',False),
     ('table','Экспликация / таблица','Оформление','Сетка, заголовок, ячейки и текст','Разрозненные размерные линии',False),
     ('stamp','Рамка и штамп','Оформление','Область основной надписи и рамка листа','Не включать в расчетный план',False),
     ('section_key','Схема расположения секций','Оформление','Малая схема здания с выделенной секцией','Не считать вторым расчетным планом',False),
     ('mask','Белые маски PDF','Техническое','Белая заливка с самостоятельным контуром','Маска не означает пустоту или проем',True),
     ('raster','Растровые фрагменты PDF','Техническое','Встроенное изображение и область его размещения','Пустые повторяющиеся фоновые плитки исключать из примеров',False),
     ('unknown','Неопределенная геометрия','Техническое','Сохраняется исходная геометрия и ее адрес в PDF','Не присваивать материал или тип по соседству',False),
     ('furniture','Мебель: дополнительные варианты','Дополнить справочник','Замкнутый символ и детали предмета','На пилоте отдельный надежный образец еще не выделен',False),
     ('other_opening','Раздвижная дверь / ворота / иной проем','Дополнить справочник','Собственный вариант топологии и проверенные примеры','На пилоте отдельный образец еще не выделен',False),
    ]
    result=[]
    for key,name,group,required,exclude,implemented in rows:
        item={'id':key,'version':1,'name':name,'group':group,'required_evidence':required,
              'exclusions':exclude,'scanner_implemented':implemented,
              'scanner_scope':'Кандидаты векторного пилота; переносимость требует проверки',
              'approval_state':'awaiting_human_review','quantity_release_allowed':False,
              'normalization':['translation','90-degree rotation for orthogonal pilot families','mirror where geometry permits'],
              'project_material_binding_required':key in ('concrete','concrete_hatch','wall_200','wall_80','wall_100','insulation','finish')}
        item['detector_parameters']=next((r for r in RECIPE['equipment_rules']if r['class_id']==key),
            RECIPE['wall_pairs']if key.startswith('wall_')else RECIPE['stairs']if key=='stairs'else {})
        item['project_style_binding']=RECIPE['project_style_binding']
        implementation=Path(__file__).resolve()
        item['implementation_sha256']=p.digest(implementation)
        detector_files={'door_leaf':'door-swing-v1.json','door_double':'door-pair-v1.json',
                        'window':'facade-glazing-profile-v1.json','lamella':'lamella-screen-v1.json'}
        if key in detector_files:
            item['specialized_template']=json.loads((implementation.parent/'templates'/detector_files[key]).read_text(encoding='utf-8'))
            item['specialized_engine_sha256']=p.digest(implementation.parent/('door_detector.py'if key.startswith('door_')else'window_pilot.py'))
        item['digest']=fingerprint(item)
        result.append(item)
    return result


def classify_equipment(width,height,paths,tread_count=0):
    short,long=sorted((width,height))
    stairs=RECIPE['stairs']
    if tread_count>=stairs['minimum_repeated_treads'] and long>stairs['minimum_long_mm'] and short>stairs['minimum_short_mm']:return 'stairs'
    for rule in RECIPE['equipment_rules']:
        if all(lo<=value<=hi for value,(lo,hi) in zip((short,long,paths),(rule['short_mm'],rule['long_mm'],rule['paths']))):
            return rule['class_id']
    return 'equipment_assembly'


def connected_groups(ids,rects,distance):
    if not ids:return []
    shapes=[box(*rects[i]) for i in ids];tree=STRtree(shapes);parents=list(range(len(ids)))
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,shape in enumerate(shapes):
        for j in tree.query(shape.buffer(distance),predicate='intersects'):
            a,b=root(i),root(int(j))
            if a!=b:parents[b]=a
    groups=collections.defaultdict(list)
    for index,source_id in enumerate(ids):groups[root(index)].append(source_id)
    return list(groups.values())


def tread_count(drawings,ids,scale):
    coordinates=collections.defaultdict(list)
    params=RECIPE['stairs'];minimum,maximum=params['tread_length_mm']
    for i in ids:
        for item in drawings[i]['items']:
            if item[0]!='l':continue
            a,b=item[1:]
            if abs(a.x-b.x)*scale<1 and minimum<abs(a.y-b.y)*scale<maximum:
                coordinates['x',round((a.y+b.y)*scale/400)].append(a.x*scale)
            if abs(a.y-b.y)*scale<1 and minimum<abs(a.x-b.x)*scale<maximum:
                coordinates['y',round((a.x+b.x)*scale/400)].append(a.y*scale)
    best=0
    for values in coordinates.values():
        values=sorted(set(round(v,1) for v in values));run=1
        for a,b in zip(values,values[1:]):
            run=run+1 if params['tread_spacing_mm'][0]<=b-a<=params['tread_spacing_mm'][1] else 1
            best=max(best,run)
    return best


def build():
    for directory in ('01_Изображения','02_Данные','03_Подтверждения','04_Переносимость','05_CAD','00_Шаблоны'):
        (OUT/directory).mkdir(parents=True,exist_ok=True)
    record=json.loads(p.REGISTER.read_text(encoding='utf-8'))[56];view=record['views'][0]
    source=p.source();pdf=p.fitz.open(source);page=pdf[56];drawings=page.get_drawings()
    scale=view['calibration']['mm_per_pdf_point'];core=p.fitz.Rect(view['core_pdf_display_pt'])
    rects=[p.displayed_rect(page,d['rect']) for d in drawings]
    source_sha=p.digest(source)
    dataset={'id':fingerprint({'source':source_sha,'page':57,'catalog_version':1})[:24],
             'source_sha256':source_sha,'pdf_page':57,'printed_sheet':'9','project_id':'MLDGV-KAM0925',
             'designer_id':'source_title_block_unverified','scope':'Один пилотный план и его оформление',
             'scale_mm_per_pdf_pt':scale,'calibration_status':view['calibration']['status']}
    classes=definitions();by_class={c['id']:c for c in classes};inventory=[]
    style=RECIPE['project_style_binding'];walls=RECIPE['wall_pairs']
    geometry_cache={}
    def geometry(source_id):
        if source_id not in geometry_cache:
            paths=p.path_parts(page,drawings[source_id],1,(0,0));segments=[]
            for part in paths:
                points=[(v.x,-v.y) for v in part.flattening(distance=.2/scale,segments=3)]
                if len(points)>1:segments.append(points)
            geometry_cache[source_id]=segments
        return geometry_cache[source_id]
    def add(class_id,ids=(),bounds=None,lines=None,scope='selected_geometry',variant=None,note='',texts=None,existing=None,pdf_page=57):
        ids=sorted(set(ids));r=p.fitz.Rect(bounds) if bounds else None
        if r is None:
            if not ids:return
            r=p.fitz.Rect(rects[ids[0]])
            for i in ids[1:]:r|=rects[i]
        if r.is_empty:r=p.fitz.Rect(r.x0-.02,r.y0-.02,r.x1+.02,r.y1+.02)
        item={'class_id':class_id,'template_digest':by_class[class_id]['digest'],'source_sha256':source_sha,
              'project_id':dataset['project_id'],'pdf_page':pdf_page,'scope':scope,'source_paths':ids,
              'bbox_pdf_display_pt':list(r),'selection_lines_pdf_pt':lines,'texts':texts or [],
              'variant':variant or class_id,'note':note,'existing_review':existing,
              'material_binding':'project_legend_hypothesis' if by_class[class_id]['project_material_binding_required'] else None}
        item['id']='EL_'+fingerprint(item)[:16];item['digest']=case_digest(item);inventory.append(item)
    print('catalog: physical elements',flush=True)
    # Existing tested components retain their exact membership and stable source references.
    doors=json.loads((PILOT/'Двери_геометрия.json').read_text(encoding='utf-8'))
    door_by_id={d['id']:d for d in doors}
    def door_lines(selected):
        result=[]
        for d in selected:
            for component in d['components']:
                sid,part=component['source']
                paths=geometry(sid)
                if part<len(paths):result.append(paths[part])
        return result
    for door in doors:
        lines=door_lines([door]);points=[q for part in lines for q in part]
        r=[min(q[0]for q in points),min(q[1]for q in points),max(q[0]for q in points),max(q[1]for q in points)]
        variant=f"leaf_{round(door['radius_mm']/100)*100}"
        add('door_leaf',[c['source'][0]for c in door['components']],r,lines,'component',variant,
            'Полотно и дуга; коробка и ручки проверяются отдельно.',existing={'file':'../Пилот_Лист_9/Проверка_дверей.html','anchor':door['id']})
    openings=json.loads((PILOT/'Дверные_проемы.json').read_text(encoding='utf-8'))
    for opening in openings:
        if opening['kind']!='double_leaf':continue
        selected=[door_by_id[i] for i in opening['leaf_ids']];lines=door_lines(selected);pts=[q for a in lines for q in a]
        r=[min(q[0]for q in pts),min(q[1]for q in pts),max(q[0]for q in pts),max(q[1]for q in pts)]
        add('door_double',[c['source'][0]for d in selected for c in d['components']],r,lines,'component','double',
            'Две створки одного проема. Коробка не включена.')
    # Context cards intentionally do not claim exact frame/hardware membership.
    for door in doors[:4]:
        r=next(c['bbox_pdf_display_pt']for c in inventory if c['existing_review'] and c['existing_review']['anchor']==door['id'])
        add('door_frame',bounds=r,scope='context_only',variant='frame_context',note='Контекст двери; состав коробки пока не выделен.')
        add('door_hardware',bounds=r,scope='context_only',variant='hardware_context',note='Контекст двери; ручку нужно отделить от коробки и стены.')
    bays=json.loads((PILOT/'Окна_проверка.json').read_text(encoding='utf-8'))['bays']
    for bay in bays:
        class_id='lamella' if bay['status']=='lamella_screen_candidate' else 'window'
        lines=[part['points_pdf_pt'] for part in bay['parts'] if part['physical_role']!='shared_window_screen_junction']
        all_pts=[q for part in bay['parts']for q in part['points_pdf_pt']]
        if not all_pts:continue
        r=[min(q[0]for q in all_pts),min(q[1]for q in all_pts),max(q[0]for q in all_pts),max(q[1]for q in all_pts)]
        ids=[sid for part in bay['parts']for sid,sub in part['source_parts']]
        add(class_id,ids,r,lines,'component',bay['side']+'_'+bay['boundary_method'],
            'Открывание и заполнение неизвестны. Пролет может включать несколько изделий.' if class_id=='window' else 'Экран технической ниши.',
            existing={'file':'../Пилот_Лист_9/Проверка_окон.html','anchor':bay['id']})
        shared=[a['points_pdf_pt']for a in bay['parts']if a['physical_role']=='shared_window_screen_junction']
        if shared:add('shared_junction',ids,r,shared,'component','shared','Принадлежность общего узла требует приемки.')
    # Structural fills are exact PDF paths. Their object/material name remains a hypothesis.
    concrete=[i for i,d in enumerate(drawings)if d['type'] in ('f','fs') and p.isgray(d.get('fill'),style['concrete_fill_gray']) and core.contains(rects[i])]
    for i in concrete:
        r=rects[i];short,long=sorted((r.width*scale,r.height*scale))
        add('concrete',[i],variant=f'concrete_{round(short/100)*100}_{"long" if long>1200 else "compact"}',
            note='Серая заливка; монолит по легенде. Стена/пилон/колонна пока объединены.')
        hids=[j for j,d in enumerate(drawings)if d['type']=='s' and p.isgray(d.get('color'),style['concrete_hatch_gray']) and r.contains(rects[j])]
        if hids:add('concrete_hatch',hids,list(r),variant='concrete_hatch')
    # Equipment components use proximity only within the source equipment style.
    equipment=[i for i,d in enumerate(drawings)if d['type']=='s' and any(p.isgray(d.get('color'),v) for v in style['equipment_gray']) and core.contains(rects[i])]
    # A wider neighborhood is accepted only when it forms one known symbol;
    # mixed groups fall back to tightly connected components.
    accepted_groups=[];claimed=set()
    for ids in connected_groups(equipment,rects,RECIPE['project_style_binding']['equipment_complete_symbol_join_mm']/scale):
        r=p.fitz.Rect(rects[ids[0]])
        for i in ids[1:]:r|=rects[i]
        label=classify_equipment(r.width*scale,r.height*scale,len(ids),tread_count(drawings,ids,scale))
        if label!='equipment_assembly':accepted_groups.append(ids);claimed.update(ids)
    accepted_groups+=connected_groups([i for i in equipment if i not in claimed],rects,RECIPE['project_style_binding']['equipment_component_join_mm']/scale)
    for ids in accepted_groups:
        r=p.fitz.Rect(rects[ids[0]])
        for i in ids[1:]:r|=rects[i]
        w,h=r.width*scale,r.height*scale
        if max(w,h)<250:continue
        treads=tread_count(drawings,ids,scale);class_id=classify_equipment(w,h,len(ids),treads)
        short,long=sorted((w,h));variant=f'{class_id}_{round(short/40)*40}_{round(long/40)*40}_{round(len(ids)/20)*20}'
        add(class_id,ids,list(r),variant=variant,note='Геометрическая гипотеза; подтвердите тип и полноту состава.')
        if class_id=='stairs':add('railing',bounds=list(r),scope='context_only',variant='railing_context',note='Контекст лестницы. Поручень отдельно не выделен.')
    print('catalog: wall pairs and material evidence',flush=True)
    # Parallel contour pairs with actual hatch strokes between them, not bbox membership.
    strokes={'x':[],'y':[]}
    door_path_ids={component['source'][0]for d in doors for component in d['components']}
    for i,d in enumerate(drawings):
        if d['type']!='s' or not p.isgray(d.get('color'),0) or (d.get('width')or 0)<RECIPE['project_style_binding']['wall_contour_minimum_width_pdf_pt'] or not core.contains(rects[i]):continue
        if max(rects[i].width,rects[i].height)*scale>500 and i not in door_path_ids:
            add('wall_outline',[i],variant='wall_outline_'+('long' if max(rects[i].width,rects[i].height)*scale>2000 else 'short'),
                note='Строительный контур-кандидат. Материал и принадлежность требуют проверки.')
        for part in geometry(i):
            for a,b in zip(part,part[1:]):
                if abs(a[1]-b[1])*scale<.2 and abs(a[0]-b[0])*scale>500:strokes['x'].append((a[1],min(a[0],b[0]),max(a[0],b[0]),i))
                if abs(a[0]-b[0])*scale<.2 and abs(a[1]-b[1])*scale>500:strokes['y'].append((a[0],min(a[1],b[1]),max(a[1],b[1]),i))
    hatch_ids=[i for i,d in enumerate(drawings)if d['type']=='s' and p.isgray(d.get('color'),style['wall_hatch_gray']) and core.contains(rects[i])]
    hshapes=[box(*rects[i])for i in hatch_ids];htree=STRtree(hshapes)
    pair_seen=set()
    for axis,segments in strokes.items():
        segments.sort()
        for n,(normal,lo,hi,sid) in enumerate(segments):
            for normal2,lo2,hi2,sid2 in segments[n+1:]:
                thickness=(normal2-normal)*scale
                if thickness>max(walls['nominal_thickness_mm'])+walls['thickness_tolerance_mm']:break
                nominal=min(walls['nominal_thickness_mm'],key=lambda v:abs(v-thickness))
                if abs(nominal-thickness)>walls['thickness_tolerance_mm']:continue
                start,end=max(lo,lo2),min(hi,hi2)
                if (end-start)*scale<walls['minimum_overlap_mm']:continue
                bounds=[start,normal,end,normal2] if axis=='x' else [normal,start,normal2,end]
                key=tuple(round(v,3)for v in bounds)
                if key in pair_seen:continue
                region=box(*bounds)
                if any(region.intersection(box(*rects[i])).area>region.area*walls['maximum_monolith_area_fraction'] for i in concrete):continue
                selected=[];sources=[sid,sid2]
                for index in htree.query(region):
                    hid=hatch_ids[int(index)]
                    for pts in geometry(hid):
                        cut=LineString(pts).intersection(region)
                        lines=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
                        for line in lines:
                            if line.length*scale>.2:selected.append(list(line.coords));sources.append(hid)
                if len(selected)<walls['minimum_hatch_parts']:continue
                pair_seen.add(key)
                selected.extend([[(start,normal),(end,normal)],[(start,normal2),(end,normal2)]]if axis=='x'else
                                [[(normal,start),(normal,end)],[(normal2,start),(normal2,end)]])
                add('wall_'+str(nominal),sources,bounds,selected,'component',f'wall_{nominal}_{axis}',
                    note=f'Контрольная толщина {thickness:.1f} мм. Материал — гипотеза по легенде этого проекта; примыкания не включены.')
    # Insulation exemplars are explicitly context-only until hatch boundaries are verified.
    for bay in bays[:6]:
        if bay['status']!='profile_template_matched':continue
        plane=bay['host_plane_pdf_pt'];r=p.fitz.Rect(bay['region_pdf_pt']);pad=450/scale
        pos=(r.y0 if bay['axis']=='y'else r.x0)
        bounds=([plane-4,pos-pad,plane+4,pos+pad]if bay['axis']=='y'else[pos-pad,plane-4,pos+pad,plane+4])
        add('insulation',bounds=bounds,scope='context_only',variant='insulation_facade',
            note='Контекст стыка: утеплитель показан за фасадным профилем. Контур материала еще не подтвержден.')
    # Dimension examples use the source associations already checked by calibration.
    spans=p.native_spans(page,page.rect)
    for control in view['calibration']['controls']:
        ids=[control['source_pdf_path'],*control.get('dimension_tick_paths',[])]
        if not ids:continue
        r=p.fitz.Rect(control['label_bbox'])
        for i in ids:r|=rects[i]
        add('dimension',ids,list(r),scope='component',variant='dim_'+control['axis'],
            note='Размер, линия и засечки по сохраненной связи калибровки.',texts=[{'text':str(control['label_mm']),'bbox':control['label_bbox']}])
    print('catalog: symbols and sheet references',flush=True)
    # Labels are honest text-only cards, without invented whole-object boundaries.
    for span in spans:
        text=span['text'].strip();r=p.fitz.Rect(span['bbox']);inside=p.overlaps(core,r)
        if not text:continue
        cid=None
        if inside and re.fullmatch(r'[12]-\d+[/.]\d+',text):cid='room_tag'
        elif re.match(r'Кв\.?\s*\d',text):cid='apartment_tag'
        elif inside and re.match(r'Лф[- ]?\d',text,re.I):cid='lift'
        elif inside and text in ('ОВ','ВК','ПД'):cid='shaft'
        elif re.fullmatch(r'EI[SС]?\s*\d+',text,re.I):cid='fire_tag'
        elif inside and re.fullmatch(r'[+−-]\d+[,.]\d{3}',text):cid='level'
        elif not inside and r.x0<600 and re.fullmatch(r'[12][./][А-ЯA-ZК\d]+(?:[./]\d+)?',text):cid='axis'
        elif inside and not text.replace(' ','').isdigit():cid='text'
        if cid:
            context=cid in ('lift','shaft','level','apartment_tag')
            bounds=[r.x0-12,r.y0-12,r.x1+12,r.y1+12]if context else list(r)
            add(cid,bounds=bounds,scope='text_only',variant=cid+'_'+(text if cid in ('shaft','fire_tag')else 'label'),
                note='Выделена надпись. Геометрия всего объекта/рамки не подтверждена.',texts=[{'text':text,'bbox':list(r)}])
    for i,d in enumerate(drawings):
        r=rects[i]
        if d['type']=='s' and core.contains(r) and d.get('color') and not p.isgray(d['color'],d['color'][0]):
            add('zone',[i],variant='zone_'+str(tuple(round(v,2)for v in d['color'])),note='Цветной контур; назначение и границу зоны нужно подтвердить.')
        if d['type']=='s' and p.isgray(d.get('color'),0) and d.get('dashes') not in (None,'[] 0','[ ] 0') and max(r.width,r.height)*scale>2000 and r.x1<600:
            add('axis',[i],variant='axis_line',note='Длинная штриховая линия — кандидат оси. Марка и связь требуют проверки.')
        if d['type'] in ('f','fs') and p.isgray(d.get('fill'),1) and core.contains(r):
            add('mask',[i],variant='mask_'+('large'if max(r.width,r.height)*scale>1000 else 'small'),note='Исходная белая маска; не является подтвержденным проемом.')
    # Sheet-level reference crops are exemplars, not automated region detectors.
    refs=[('legend',[714,510,1020,665],'Легенда исходного листа: образцы частично растровые.'),
          ('table',[1160,28,1488,295],'Пример экспликации; распознавание ячеек пока не реализовано.'),
          ('stamp',[1140,1015,1670,1185],'Исходный штамп. Это область оформления.'),
          ('section_key',[1488,795,1645,935],'Схема секций из исходника.'),
          ('section',[373,108,420,180],'Контекст верхнего конца обозначения разреза 1–1.')]
    for cid,bounds,note in refs:add(cid,bounds=bounds,scope='context_only',variant=cid+'_reference',note=note)
    for cid,needles in [('wall_200',['гипсовых блоков 200']),('wall_80',['гипсовых блоков 80']),('wall_100',['газобетонных блоков 100']),('concrete',['Монолитные железобетонные']),('insulation',['Минераловатный'])]:
        span=next((s for s in spans if any(t in s['text']for t in needles)),None)
        if span:
            y=p.fitz.Rect(span['bbox']).y0
            add(cid,bounds=[720,y-2,1018,y+22],scope='context_only',variant='legend_evidence',note='Доказательство из легенды проекта. Не является выделенным объектом плана.')
    for image in page.get_image_info(xrefs=True):
        if image['xref']==315:
            add('raster',bounds=image['bbox'],scope='context_only',variant='legend_raster',note='Растровая плитка легенды. Исходные данные сохраняются.')
            break
    reference_page=pdf[50]
    finish_span=next((s for s in p.native_spans(reference_page,reference_page.rect)
                      if 'штукатур' in s['text'].lower() and s['bbox'][0]<1000),None)
    if finish_span:
        x,y=finish_span['bbox'][:2]
        add('finish',bounds=[x-8,max(0,y-40),x+430,y+42],scope='context_only',variant='wall_type_text',
            note='Опорный лист PDF 51: текст состава конструкции. Связь с конкретной стеной пилота еще не установлена.',pdf_page=51)
    # Preserve a residual registry. Referenced paths are not necessarily fully classified.
    referenced={i for c in inventory for i in c['source_paths']}
    in_plan={i for i,r in enumerate(rects)if p.overlaps(core,r)}
    residual=sorted(in_plan-referenced)
    by_style=collections.defaultdict(list)
    for i in residual:
        d=drawings[i];key=(d['type'],tuple(round(v,2)for v in(d.get('color')or d.get('fill')or())),round(d.get('width')or 0,2))
        by_style[key].append(i)
    for style,ids in sorted(by_style.items(),key=lambda q:-len(q[1]))[:8]:
        sid=next((i for i in ids if max(rects[i].width,rects[i].height)<20),ids[0])
        add('unknown',[sid],variant=str(style),note='Пример неразобранной геометрии; остальные адреса сохранены в реестре остатка.')
    # Deterministic representatives: each observed variant, then more examples for common types.
    grouped=collections.defaultdict(list)
    for case in inventory:grouped[(case['class_id'],case['variant'])].append(case)
    samples=[]
    for key,items in sorted(grouped.items()):
        items.sort(key=lambda c:(c['bbox_pdf_display_pt'][1],c['bbox_pdf_display_pt'][0],c['id']))
        pick=[items[0]]
        if len(items)>3:pick.append(items[-1])
        for item in pick:
            item['variant_occurrences']=len(items);item['digest']=case_digest(item);samples.append(item)
    # Keep material contexts adjacent to the geometric examples in the reference.
    samples.sort(key=lambda c:(list(by_class).index(c['class_id']),c['variant'],c['id']))
    print(f'catalog: {len(inventory)} candidates; rendering {len(samples)} reference cards',flush=True)
    context_thumbnails={}
    for number,case in enumerate(samples,1):
        render_page=pdf[case['pdf_page']-1]
        r=p.fitz.Rect(case['bbox_pdf_display_pt']);pad=max(.8,min(5,max(r.width,r.height)*.12))
        crop=p.fitz.Rect(r.x0-pad,r.y0-pad,r.x1+pad,r.y1+pad)&render_page.rect
        zoom=min(18,860/max(crop.width,crop.height))
        pix=render_page.get_pixmap(matrix=p.fitz.Matrix(zoom,zoom),clip=crop,alpha=False)
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);overlay=im.copy();pen=ImageDraw.Draw(overlay)
        selected=case['selection_lines_pdf_pt']
        if selected is None and case['scope'] not in ('context_only','text_only'):
            selected=[part for i in case['source_paths']for part in geometry(i)]
        for line in selected or []:
            coords=[((x-crop.x0)*zoom,(y-crop.y0)*zoom)for x,y in line]
            pen.line(coords,fill=(0,135,205),width=3)
        for text in case['texts']:
            tr=p.fitz.Rect(text['bbox'])
            pen.rectangle(((tr.x0-crop.x0)*zoom,(tr.y0-crop.y0)*zoom,(tr.x1-crop.x0)*zoom,(tr.y1-crop.y0)*zoom),outline=(0,135,205),width=2)
        if case['scope']=='context_only':
            pen.rectangle((2,2,overlay.width-3,overlay.height-3),outline=(205,135,0),width=3)
        rotation=90 if r.height>r.width*2.5 and case['scope'] in ('component','selected_geometry') else 0
        if rotation:im=im.rotate(rotation,expand=True);overlay=overlay.rotate(rotation,expand=True)
        case['preview_rotation_deg']=rotation
        stem='01_Изображения/'+case['id']
        im.save(OUT/(stem+'_источник.png'));overlay.save(OUT/(stem+'_выделение.png'))
        # Locate the crop on an independent full-plan thumbnail; no guess about object bounds.
        if case['pdf_page']==57 and core.contains(r):context=p.fitz.Rect(core)
        else:context=p.fitz.Rect(render_page.rect)
        z=360/max(context.width,context.height);context_key=(case['pdf_page'],tuple(context))
        if context_key not in context_thumbnails:
            px=render_page.get_pixmap(matrix=p.fitz.Matrix(z,z),clip=context,alpha=False)
            context_thumbnails[context_key]=Image.frombytes('RGB',(px.width,px.height),px.samples)
        ctx=context_thumbnails[context_key].copy();dr=ImageDraw.Draw(ctx)
        dr.rectangle(((r.x0-context.x0)*z,(r.y0-context.y0)*z,(r.x1-context.x0)*z,(r.y1-context.y0)*z),outline=(220,30,25),width=2)
        ctx.save(OUT/(stem+'_положение.png'))
        case['images']={'source':stem+'_источник.png','overlay':stem+'_выделение.png','context':stem+'_положение.png'}
        case['sequence']=number
        if number%30==0:print(f'catalog: images {number}/{len(samples)}',flush=True)
    # CAD reference gallery: translations preserve source scale; fills are outline examples.
    cad=p.ezdxf.new('R2018');cad.units=4
    cad.styles.new('SOURCE_ARIAL',dxfattribs={'font':'arial.ttf'});cad.appids.new('AR_CATALOG')
    cad.layers.new('REFERENCE_LABELS',dxfattribs={'color':8})
    gallery=[];x=y=row_height=0
    for case in samples:
        if case['scope'] in ('context_only','text_only'):continue
        lines=case['selection_lines_pdf_pt']
        if lines is None:lines=[part for i in case['source_paths']for part in geometry(i)]
        if not lines:continue
        r=p.fitz.Rect(case['bbox_pdf_display_pt']);width,height=r.width*scale,r.height*scale
        if x+width+2000>100000:x=0;y-=row_height+2500;row_height=0
        layer='C_'+case['class_id']
        if layer not in cad.layers:cad.layers.new(layer,dxfattribs={'color':4})
        block=cad.blocks.new(case['id'])
        for pts in lines:
            coords=[((px-r.x0)*scale,(r.y1-py)*scale)for px,py in pts]
            block.add_lwpolyline(coords,dxfattribs={'layer':layer,'lineweight':0})
        ref=cad.modelspace().add_blockref(case['id'],(x,y),dxfattribs={'layer':layer})
        ref.set_xdata('AR_CATALOG',[(1000,case['id']),(1000,case['digest']),(1071,case['pdf_page'])])
        cad.modelspace().add_text(case['id']+' / '+by_class[case['class_id']]['name'],
            dxfattribs={'layer':'REFERENCE_LABELS','height':100,'style':'SOURCE_ARIAL','insert':(x,y+height+200)})
        gallery.append({'case_id':case['id'],'block':case['id'],'insert_handle':ref.dxf.handle,
                        'layer':layer,'translation_only':True,'fills_shown_as_contours':True})
        x+=max(width,6000)+2000;row_height=max(row_height,height+500)
    cad.ezdxf_metadata()['STATUS']='REFERENCE CANDIDATES; translated examples; not quantities; fills as outlines'
    if cad.audit().errors:raise RuntimeError('Catalog CAD audit failed')
    cad.saveas(OUT/'05_CAD'/'Образцы_по_типам.dxf')
    from pilot import convert_files
    cad_checks=convert_files({'catalog':'Образцы_по_типам'},OUT/'05_CAD')
    p.write_json(OUT/'05_CAD'/'Проверка_образцов.json',{'roundtrip':cad_checks,'blocks':gallery,
        'source_curve_flattening_tolerance_mm':.2,'quantity_release_allowed':False})
    # Review state is never copied from model output or from informal assistant inspection.
    saved=OUT/'03_Подтверждения'/'Принятые_решения.json'
    decisions=[]
    if saved.exists():
        old=json.loads(saved.read_text(encoding='utf-8'))
        if old.get('dataset_id')==dataset['id']:
            valid={c['id']:c['digest']for c in samples}
            decisions=[r for r in old.get('decisions',[])if valid.get(r['case_id'])==r.get('case_digest')]
    validation_file=OUT/'04_Переносимость'/'Проверки_на_других_объектах.json'
    if not validation_file.exists():p.write_json(validation_file,{'policy':POLICY,'datasets':[dataset],'validation_runs':[],
        'next_action':'Добавить чертеж другого объекта, подтвердить эталоны и проиграть положительные/отрицательные примеры текущей версии шаблона.'})
    validation=json.loads(validation_file.read_text(encoding='utf-8'))
    checks=readiness(classes,samples,decisions,validation['validation_runs'],POLICY)
    for item in classes:
        item['candidate_occurrences']=sum(c['class_id']==item['id']for c in inventory)
        item['reference_cards']=sum(c['class_id']==item['id']for c in samples)
        p.write_json(OUT/'00_Шаблоны'/(item['id']+'.json'),item)
    coverage={'source_plan_paths':len(in_plan),'paths_referenced_in_candidate_examples':len(referenced&in_plan),
              'unreferenced_plan_paths':len(residual),'residual_path_ids':residual,
              'path_reference_is_not_complete_classification':True,'whole_plan_completeness_confirmed':False,
              'types_registered':len(classes),'types_with_examples':len({c['class_id']for c in samples}),
              'candidate_occurrences':len(inventory),'reference_cards':len(samples),'quantity_release_allowed':False}
    payload={'schema':'ar-element-catalog-v1','dataset':dataset,'classes':classes,'cases':samples,
             'decisions':decisions,'readiness':checks,'policy':POLICY,'coverage':{k:v for k,v in coverage.items()if k!='residual_path_ids'}}
    p.write_json(OUT/'02_Данные'/'Каталог.json',payload)
    p.write_json(OUT/'02_Данные'/'Все_кандидаты.json',inventory)
    p.write_json(OUT/'02_Данные'/'Покрытие_и_остаток.json',coverage)
    p.write_json(OUT/'03_Подтверждения'/'Принятые_решения.json',{'schema':'ar-element-review-v1','dataset_id':dataset['id'],
                 'source_sha256':source_sha,'decisions':decisions})
    records=json.loads(p.REGISTER.read_text(encoding='utf-8'))
    rollout=[{'pdf_page':r['pdf_page'],'sheet_number':r.get('printed_sheet'),'title':r.get('title'),
              'folder':r['paths']['folder'],'state':'awaiting_template_validation'}for r in records if r['selected']]
    p.write_json(OUT/'04_Переносимость'/'Очередь_планов_АР.json',{'batch_enabled':False,'stages':['review_pilot_examples','validate_other_projects','freeze_template_revision','process_original_AR'],
                 'plans':rollout,'templates':checks,'batch_ready':False})
    (OUT/'Данные.js').write_text('window.ELEMENT_CATALOG='+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    for name in ('Справочник.html','Справочник.js','Справочник.css','Инструкция.txt'):
        shutil.copy2(Path(__file__).resolve().parent/'catalog_ui'/name,OUT/name)
    shutil.copy2(RECIPE_PATH,OUT/'00_Шаблоны'/'Профиль_ПРОЕКТ.json')
    print(json.dumps({k:v for k,v in coverage.items()if k!='residual_path_ids'},ensure_ascii=False,indent=2),flush=True)


def apply_review(path):
    payload=json.loads((OUT/'02_Данные'/'Каталог.json').read_text(encoding='utf-8'))
    bundle=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    rows=validate_review(bundle,payload['dataset'],payload['cases'],{c['id']for c in payload['classes']})
    stored=OUT/'03_Подтверждения'/'Принятые_решения.json'
    previous=json.loads(stored.read_text(encoding='utf-8'))
    merged={r['case_id']:r for r in previous['decisions']};merged.update({r['case_id']:r for r in rows})
    bundle={**bundle,'decisions':list(merged.values())}
    validate_review(bundle,payload['dataset'],payload['cases'],{c['id']for c in payload['classes']})
    p.write_json(OUT/'03_Подтверждения'/('Импорт_'+fingerprint(bundle)[:16]+'.json'),bundle)
    p.write_json(stored,bundle)
    payload['decisions']=bundle['decisions']
    runs=json.loads((OUT/'04_Переносимость'/'Проверки_на_других_объектах.json').read_text(encoding='utf-8'))['validation_runs']
    payload['readiness']=readiness(payload['classes'],payload['cases'],bundle['decisions'],runs,POLICY)
    queue_file=OUT/'04_Переносимость'/'Очередь_планов_АР.json'
    queue=json.loads(queue_file.read_text(encoding='utf-8'));queue['templates']=payload['readiness']
    p.write_json(queue_file,queue)
    p.write_json(OUT/'02_Данные'/'Каталог.json',payload)
    (OUT/'Данные.js').write_text('window.ELEMENT_CATALOG='+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    print(json.dumps({'imported_decisions':len(rows),'total_decisions':len(merged),'batch_enabled':False},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['build','apply-review']);parser.add_argument('--file')
    args=parser.parse_args()
    if args.command=='build':build()
    elif args.file:apply_review(args.file)
    else:parser.error('--file is required for apply-review')
