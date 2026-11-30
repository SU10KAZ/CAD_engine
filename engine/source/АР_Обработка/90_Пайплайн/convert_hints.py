"""Подсказки проверяющего: рамки на листе, где стена или дверь есть на чертеже, но движок её не построил.

Формат `quantor.cad_convert_hints.v1`::

    {"schema": "quantor.cad_convert_hints.v1", "page": 1,
     "hints": [{"id": "ai-1", "type": "missing_wall|missing_door", "bbox_pt": [x0, y0, x1, y1], "comment": "..."}],
     "hatch_classes": [{"signature_id": "a1b2c3", "color": [r, g, b], "pen_pt": 0.28, "angle_deg": 135, "pitch_pt": 4.5,
                        "class": "monolith|masonry|insulation|glazing|ignore"}]}

`hatch_classes` (необязательно, до 20) — классы подписей штриховки белой заливки; при них `hints` может быть пустым.

`bbox_pt` лежит в пространстве отображаемой страницы PDF (пункты, начало слева сверху, с учётом поворота страницы):
в том же, что `crop_pdf_display_pt` вида и рамки замечаний портала. Рамка задаёт только область поиска: в ней
повторяется распознавание с ослабленными порогами, геометрия строится только из примитивов PDF и рамкой не
обрезается. Без подсказок ничего из этого модуля не вызывается.
"""
from __future__ import annotations
import math
from itertools import combinations
from shapely.geometry import LineString,Point,Polygon,box,mapping,shape
from shapely.ops import unary_union

SCHEMA='quantor.cad_convert_hints.v1'
ERROR_PREFIX='Подсказки преобразования'
HINT_TYPES=('missing_wall','missing_door')
MAX_HINTS=200
# Источник геометрии строк кладки из подсказки missing_wall: архитектурный перенос пишет их на отдельный слой DXF.
HINT_WALL_GEOMETRY_SOURCE='operator_hint_parallel_source_lines_without_hatch'
MAX_HATCH_CLASSES=20
HATCH_CLASSES=('monolith','masonry','insulation','glazing','ignore')
HATCH_CLASS_FIELDS={'signature_id','color','pen_pt','angle_deg','pitch_pt','class'}
MAX_ID_LENGTH=100
MAX_COMMENT_LENGTH=2000
MARGIN_PT=5.0

# Обычные пороги (для сравнения): contour_walls.py — длина от 350 мм, номиналы 80/100/200 ±12 мм, штриховка обязательна
# (подсказка: тот же допуск ±12 мм, длина от 300 мм, только линии «стенового» класса — см. apply_walls);
# door-swing-v1 — дуга 84..96 градусов, радиус 330..1850 мм, остаточное отклонение 1.5 мм / 0.3 %.
WALL_RULES={
    'nominal_thickness_mm':(80,100,200),
    'thickness_tolerance_mm':12.0,
    'minimum_length_mm':300.0,
    'parallel_tolerance_deg':3.0,
    'minimum_area_mm2':3000.0,
    'claimed_overlap_limit':.3,
    'template_id':'convert-hint-wall-pair-v1',
    'box_max_long_side_mm':6000.0,
    'box_max_area_mm2':12_000_000.0,
    'max_candidates_per_box':6,
}
DOOR_CIRCLE={
    'radius_min_mm':250,
    'radius_max_mm':2100,
    'sweep_min_deg':60,
    'sweep_max_deg':120,
    'max_residual_mm':3.0,
    'max_relative_residual':0.006,
    'minimum_samples':4,
    'maximum_samples':200,
}
DOOR_TEMPLATE={'id':'convert-hint-door-swing-v1','circle':DOOR_CIRCLE}


def _fail(text):
    raise ValueError(f'{ERROR_PREFIX}: {text}')


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _validate_hatch_classes(values):
    """hatch_classes: до 20 объектов {signature_id?, color, pen_pt, angle_deg, pitch_pt, class}; без поля — пустой список."""
    if values is None:return[]
    if not isinstance(values,list) or not 1<=len(values)<=MAX_HATCH_CLASSES:_fail(f'hatch_classes — список из 1..{MAX_HATCH_CLASSES} классов.')
    for item in values:
        if not isinstance(item,dict) or set(item)-HATCH_CLASS_FIELDS:_fail('класс подписи — объект с полями signature_id, color, pen_pt, angle_deg, pitch_pt, class.')
        color=item.get('color')
        if not isinstance(color,list) or len(color)!=3 or not all(_number(v) and 0<=v<=1 for v in color):_fail('color — три числа 0..1.')
        if not(_number(item.get('pen_pt')) and item['pen_pt']>0):_fail('pen_pt — число больше 0.')
        if not(_number(item.get('angle_deg')) and 0<=item['angle_deg']<180):_fail('angle_deg — число 0..<180.')
        if not(_number(item.get('pitch_pt')) and item['pitch_pt']>0):_fail('pitch_pt — число больше 0.')
        if item.get('class') not in HATCH_CLASSES:_fail('class — monolith, masonry, insulation, glazing или ignore.')
        ident=item.get('signature_id')
        if ident is not None and(not isinstance(ident,str) or not 0<len(ident)<=MAX_ID_LENGTH):_fail('signature_id — строка до 100 символов.')
    return values


def validate(raw):
    """Проверяет файл подсказок; возвращает его как есть. Любое нарушение — ValueError с префиксом ERROR_PREFIX."""
    if not isinstance(raw,dict):_fail('ожидается объект.')
    if raw.get('schema')!=SCHEMA:_fail(f'schema должна быть {SCHEMA}.')
    if set(raw)-{'schema','page','hints','hatch_classes'}:_fail('лишние поля верхнего уровня.')
    page=raw.get('page')
    if type(page) is not int or page<1:_fail('page — номер страницы PDF с 1.')
    classes=_validate_hatch_classes(raw.get('hatch_classes'))
    hints=raw.get('hints',[]if classes else None)
    if not isinstance(hints,list) or not(0 if classes else 1)<=len(hints)<=MAX_HINTS:
        _fail(f'hints — список из {0 if classes else 1}..{MAX_HINTS} рамок.')
    seen=set()
    for item in hints:
        if not isinstance(item,dict):_fail('рамка должна быть объектом.')
        if set(item)-{'id','type','bbox_pt','comment'}:_fail('лишние поля рамки.')
        ident=item.get('id')
        if not isinstance(ident,str) or not 0<len(ident)<=MAX_ID_LENGTH or ident in seen:_fail('id — непустая уникальная строка.')
        seen.add(ident)
        if not isinstance(item.get('type'),str):_fail('type — строка.')
        comment=item.get('comment','')
        if not isinstance(comment,str) or len(comment)>MAX_COMMENT_LENGTH:_fail('comment — строка до 2000 символов.')
        bbox=item.get('bbox_pt')
        if not isinstance(bbox,list) or len(bbox)!=4 or not all(_number(v) for v in bbox):_fail('bbox_pt — четыре числа.')
        if not(bbox[0]<bbox[2] and bbox[1]<bbox[3]):_fail('bbox_pt: x0<x1 и y0<y1.')
    return raw


def hint_box(hint):
    x0,y0,x1,y1=hint['bbox_pt']
    return box(x0-MARGIN_PT,y0-MARGIN_PT,x1+MARGIN_PT,y1+MARGIN_PT)


def new_state(hints,crop):
    """Состояние применения подсказок к одному виду: строка отчёта на каждую рамку страницы."""
    view=box(*crop);rows=[]
    for hint in hints.get('hints',[]):
        row={'id':hint['id'],'type':hint['type'],'status':'no_candidate','added':0,'reason':''}
        if hint['type'] not in HINT_TYPES:
            row.update(status='unsupported',reason=f'тип {hint["type"]} не поддерживается')
        elif not hint_box(hint).intersects(view):
            row['reason']='рамка вне области плана этого вида'
        rows.append(row)
    # Строка на каждый класс подписи: сколько регионов страницы и какая площадь взята (заполняет plan_layers).
    classes=[{'id':f'hatch_class:{number}','type':'hatch_class','signature_id':item.get('signature_id'),'class':item['class'],
              'status':'no_candidate','added':0,'area_mm2':0.0,'reason':''}
             for number,item in enumerate(hints.get('hatch_classes')or[],1)]
    return {'rows':rows,'walls':[],'doors':[],'classes':classes}


def _report_row(state,hint):
    return next(row for row in state['rows']if row['id']==hint['id'])


def _active(state,hints,kind):
    for hint in hints.get('hints',[]):
        if hint['type']==kind and _report_row(state,hint)['status']=='no_candidate' and not _report_row(state,hint)['reason']:
            yield hint


def find_wall_pairs(strokes,scale,region,claimed,rules=WALL_RULES):
    """Пары параллельных исходных линий без штриховки: полоса между ними — кандидат в стену.

    Номинал толщины — тот же набор, что у классов кладки, допуск тот же, что у обычного прохода. Линии берутся целиком, рамка отбирает
    только те из них, что в неё попадают; полоса — общая часть двух линий по их оси.
    """
    segments=[]
    for row in strokes:
        pts=row['points']
        for a,b in zip(pts,pts[1:]):
            length=math.dist(a,b)*scale
            if length<rules['minimum_length_mm']:continue
            if not LineString([a,b]).intersects(region):continue
            segments.append((row,a,b,length))
    tolerance=math.radians(rules['parallel_tolerance_deg']);candidates=[]
    for (row_a,a1,a2,len_a),(row_b,b1,b2,len_b) in combinations(segments,2):
        ux,uy=(a2[0]-a1[0])/math.dist(a1,a2),(a2[1]-a1[1])/math.dist(a1,a2)
        vx,vy=(b2[0]-b1[0])/math.dist(b1,b2),(b2[1]-b1[1])/math.dist(b1,b2)
        if abs(ux*vy-uy*vx)>math.sin(tolerance):continue
        if ux*vx+uy*vy<0:b1,b2=b2,b1
        nx,ny=-uy,ux
        gap=((b1[0]+b2[0])/2-a1[0])*nx+((b1[1]+b2[1])/2-a1[1])*ny
        nominal=min(rules['nominal_thickness_mm'],key=lambda value:abs(abs(gap)*scale-value))
        if abs(abs(gap)*scale-nominal)>rules['thickness_tolerance_mm']:continue
        pa=sorted((a1[0]*ux+a1[1]*uy,a2[0]*ux+a2[1]*uy));pb=sorted((b1[0]*ux+b1[1]*uy,b2[0]*ux+b2[1]*uy))
        start,end=max(pa[0],pb[0]),min(pa[1],pb[1])
        if (end-start)*scale<rules['minimum_length_mm']:continue
        def at(origin,s):
            t=s-(origin[0]*ux+origin[1]*uy);return (origin[0]+ux*t,origin[1]+uy*t)
        polygon=Polygon([at(a1,start),at(a1,end),at(b1,end),at(b1,start)])
        if not polygon.is_valid or polygon.area<=0 or not polygon.intersects(region):continue
        candidates.append({'polygon':polygon,'overlap_mm':(end-start)*scale,'nominal_mm':nominal,'gap_mm':abs(gap)*scale,
                           'rows':(row_a,row_b),'support':min(1.0,(end-start)*scale/min(len_a,len_b))})
    accepted=[];taken=claimed
    for item in sorted(candidates,key=lambda q:(-q['overlap_mm'],q['polygon'].bounds)):
        polygon=item['polygon']
        if taken.is_empty or polygon.intersection(taken).area<=rules['claimed_overlap_limit']*polygon.area:
            rest=polygon.difference(taken)
            if rest.is_empty or rest.area*scale*scale<rules['minimum_area_mm2']:continue
            accepted.append({**item,'geometry':rest});taken=unary_union([taken,polygon])
    return accepted


def box_size_mm(hint,scale):
    """Размер рамки подсказки (без запаса MARGIN_PT) в мм модели: (длинная сторона, площадь)."""
    x0,y0,x1,y1=hint['bbox_pt'];width,height=(x1-x0)*scale,(y1-y0)*scale
    return max(width,height),width*height


def apply_walls(state,hints,strokes,scale,claimed):
    """Строки кладки для рамок missing_wall. Возвращает список строк `masonry` (в порядке рамок и найденных полос).

    `strokes` — только линии «стенового» класса вида (чёрные сплошные, как у границ стен: перо 0,27..1 пт плюс тонкие
    грани профиля). Крупная рамка (длинная сторона больше 6 м или площадь больше 12 м2) — `too_large`; больше 6 найденных
    полос в рамке — `ambiguous`; в обоих случаях ничего не добавляется.
    """
    result=[]
    for hint in _active(state,hints,'missing_wall'):
        region=hint_box(hint)
        report=_report_row(state,hint);long_side,area=box_size_mm(hint,scale)
        if long_side>WALL_RULES['box_max_long_side_mm']or area>WALL_RULES['box_max_area_mm2']:
            report.update(status='too_large',reason=f'рамка {long_side:.0f} мм по длинной стороне, {area/1e6:.1f} м2: допустимо не больше '
                f'{WALL_RULES["box_max_long_side_mm"]:.0f} мм и {WALL_RULES["box_max_area_mm2"]/1e6:.0f} м2; сузьте рамку до одной стены');continue
        found=find_wall_pairs(strokes,scale,region,unary_union([claimed,*[shape(q['geometry'])for q in result]])if result else claimed)
        if len(found)>WALL_RULES['max_candidates_per_box']:
            report.update(status='ambiguous',reason=f'в рамке {len(found)} кандидатов-полос (допустимо не больше '
                f'{WALL_RULES["max_candidates_per_box"]}): рамка охватывает мебель, штриховку или несколько стен; сузьте рамку');continue
        if not found:
            report['reason']='парных параллельных линий нужной толщины в рамке нет';continue
        ids=[]
        for item in found:
            row_a,row_b=item['rows'];wall_id=f'HINT_WALL_{len(state["walls"])+1:03}';ids.append(wall_id)
            row={'source_path':row_a['source_path'],
                 'source_boundary_parts':[[q['source_path'],q['part']]for q in sorted(item['rows'],key=lambda r:(r['source_path'],r['part']))],
                 'geometry':mapping(item['geometry']),'fill':None,'hatch_lines':[],
                 'boundary_support_fraction':item['support'],
                 'geometry_source':HINT_WALL_GEOMETRY_SOURCE,
                 'nominal_width_mm':item['nominal_mm'],'measured_short_side_mm':item['gap_mm'],
                 'material':'masonry_or_partition_candidate; project material not independently confirmed',
                 'template_id':WALL_RULES['template_id'],'hint_id':hint['id'],'hint_row_id':wall_id,
                 'quantity_release_allowed':False}
            result.append(row);state['walls'].append({'hint_id':hint['id'],'row_id':wall_id,'geometry':item['geometry']})
        report.update(added=len(ids),ids=ids,reason='кандидат построен из парных линий PDF; итог проверяется по DXF')
        report['pending']=True
    return result


def apply_doors(state,hints,elements,scale,linked,doors,id_start):
    """Двери для рамок missing_door: повтор поиска дуги и полотна с ослабленным сектором и радиусом.

    `elements` — элементы двери вида, уже за вычетом занятых; `linked` — хосты линейного полотна; `detect` — из door_detector.
    Возвращает найденные створки с полотном (дуги без полотна не добавляются).
    """
    import door_detector as dd
    found=[]
    for hint in _active(state,hints,'missing_door'):
        region=hint_box(hint);x0,y0,x1,y1=region.bounds
        # Рамка в мм: x*scale, -y*scale; для выбора элементов — с запасом на радиус створки.
        pad=DOOR_CIRCLE['radius_max_mm']
        mm=box(x0*scale-pad,-y1*scale-pad,x1*scale+pad,-y0*scale+pad)
        near=[e for e in elements if box(*e.bounds).intersects(mm)]
        report=_report_row(state,hint)
        results=dd.detect(near,circle_template=DOOR_TEMPLATE,id_start=id_start+len(found),linear_leaf_hosts=linked)if near else[]
        inside=[]
        for door in results:
            cx,cy=door['center_mm']
            if door.get('leaf_source') and region.contains(Point(cx/scale,-cy/scale)):inside.append(door)
        taken={tuple(c['source'])for d in doors+found for c in d['components']}
        inside=[d for d in inside if not any(tuple(c['source'])in taken for c in d['components'])]
        if not inside:
            report['reason']='дуги с полотном в рамке нет (проверены сектор 60..120 градусов, радиус 250..2100 мм)';continue
        for door in inside:
            door['template_id']=DOOR_TEMPLATE['id'];door['hint_id']=hint['id']
            door['id']=f'DOOR_LEAF_{id_start+len(found):03}';found.append(door)
            state['doors'].append({'hint_id':hint['id'],'door_id':door['id']})
        report.update(added=len(inside),ids=[d['id']for d in inside],reason='створка найдена; итог проверяется по блокам и DXF',pending=True)
    return found


def finalize(state,data,scene):
    """Итог по рамкам: `applied` — если найденное дошло до блоков дверей и до слоёв кладки DXF. Возвращает список для отчёта."""
    blocks={leaf for block in data['door_assemblies']for leaf in block['leaf_ids']}
    masonry=scene.layers['masonry']['polygons'];union=unary_union(masonry)if masonry else None
    for row in state['rows']:
        if not row.pop('pending',False):continue
        added=row.get('ids',[])
        if row['type']=='missing_door':
            kept=[i for i in added if i in blocks]
        else:
            alive={q['row_id']for q in state['walls']if q['hint_id']==row['id']
                   and union is not None and q['geometry'].intersection(union).area>=.5*q['geometry'].area}
            kept=[i for i in added if i in alive]
        row['added']=len(kept)
        if kept:
            row.update(status='applied',ids=kept,reason='')
        else:
            row.pop('ids',None)
            row.update(status='no_candidate',
                       reason='найденное не вошло в итоговую геометрию (блок двери или слой кладки)')
    for row in state['classes']:
        if row['added']:row['status']='applied'
        else:row['reason']='регион с такой штриховкой на этом виде не найден'
    return [{k:v for k,v in row.items()}for row in state['rows']]+[dict(row)for row in state['classes']]
