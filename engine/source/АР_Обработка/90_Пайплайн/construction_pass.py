"""One-pilot PDF pass; architecture by default, historical finishes are paused.

python construction_pass.py [--reuse-base] [--images-only]
Recognition never reads native source CAD. CAD is used only by the final export.
"""
from __future__ import annotations
import argparse
import gzip
import html
import json
from pathlib import Path
import pipeline as p
from shapely.geometry import shape,LineString,Point,box
from shapely.ops import unary_union
from shapely.strtree import STRtree
from PIL import Image,ImageDraw,ImageFont
import plan_layers
import full_plan_pass as fp
from common_finish import recognize_common_finish,source_strokes,mm_geometry
from construction_sequence import build_sequence,outline_order
from catalog_review import fingerprint
from image_viewer import write_report
from door_assemblies import build_door_assemblies,write_door_schedule
from report_layout import artifact_path
from facade_systems import classify_systems
from plan_review_history import read_history
from door_openings import near_frame_target,beyond_frame_length,across_opening_length

OUT=p.ROOT/'09_Очередность_и_примыкания'
BASE=p.ROOT/'08_PDF_проход_v2'
CODE=Path(__file__).resolve().parent
RULE_FILES=['common_finish.py','door_openings.py','plaster_returns.py','facade_systems.py','construction_sequence.py','door_assemblies.py','templates/construction-sequence-v1.json']
EXTRA_STYLES={
 'subsystem':('Подсистема облицовки / ламелей: кандидаты',(135,80,20),'04_ПОДСИСТЕМА_ОБЛИЦОВКИ_КАНДИДАТЫ',34),
 'finish_surfaces':('МОП: поверхность отделки — проверить',(0,145,95),'QA_МОП_ПОВЕРХНОСТЬ_ОТДЕЛКИ',3),
 'finish_returns':('Отделка откоса с загибом до коробки',(245,105,0),'QA_МОП_ПРИМЫКАНИЯ_К_КОРОБКЕ',30)
}
LARGE_CASES=[('П01','Двупольная дверь, первая секция','DOOR_OPENING_019',0),
             ('П02','Двупольная дверь, вторая секция','DOOR_OPENING_043',0),
             ('П03','Угол и откос у тамбура','DOOR_OPENING_048',0),
             ('П04','Вход из коридора: обычная коробка','DOOR_OPENING_012',0)]


class ConstructionScene(fp.Scene):
    def __init__(self,data):
        super().__init__(data)
        self.layers['doors']['polygons']=[shape(j['geometry'])for op in data.get('door_frames',[])for j in op['jambs']]
        if 'window_profiles'in data:
            self.layers['profiles']['lines']=self.unique_lines([LineString(q['points'])for q in data['window_profiles']])
            self.layers['subsystem']['lines']=self.unique_lines([LineString(q['points'])for q in data['facade_subsystem_profiles']])
            self.layers['plaster']['polygons']=fp.polygon_parts(unary_union([shape(q['geometry'])for k in('plaster','plaster_returns')for q in data.get(k,[])]))
            self.layers['plaster']['lines']=self.unique_lines([LineString(q['points'])for k in('plaster','plaster_returns')for q in data.get(k,[])])
            self.layers['qa']['lines']=self.unique_lines([LineString(q['points'])for q in data['display_shared']]+
                 [LineString(q)for q in data['unresolved_hatches']]+[LineString(q['points'])for q in data['thin_contours']])
        self.layers['finish_surfaces']['lines']=self.unique_lines([shape(q['geometry'])for q in data.get('common_finish_surfaces',[])])
        self.layers['finish_returns']['lines']=self.unique_lines([shape(q['geometry'])for q in data.get('common_finish_paths',[])])
        for key in [*EXTRA_STYLES,'doors','profiles','plaster','qa']:
            layer=self.layers[key];layer['polygon_tree']=STRtree(layer['polygons']);layer['line_tree']=STRtree(layer['lines'])

    def paint(self,key,crop,size,factor):
        image=super().paint(key,crop,size,factor)
        if key=='doors':
            pen=ImageDraw.Draw(image)
            for block in self.data.get('door_assemblies',[]):
                opening=block.get('opening',{});outline=opening.get('geometry')
                shapes=[shape(outline).boundary]if outline else[shape(q['geometry'])for q in opening.get('jamb_faces',[])]
                for line in shapes:
                    if not line.intersects(box(*crop)):continue
                    pen.line([((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in line.coords],fill=(220,35,35,170),width=2)
        if key in('finish_surfaces','finish_returns'):
            pen=ImageDraw.Draw(image);color=fp.STYLES[key][1]
            for index in self.layers[key]['line_tree'].query(box(*crop)):
                line=self.layers[key]['lines'][int(index)]
                pen.line([((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in line.coords],fill=(*color,255),width=max(3,round(factor*.09)))
        return image


def load_base():
    with gzip.open(artifact_path(BASE,'Геометрия_и_происхождение.json.gz'),'rt',encoding='utf-8')as f:data=json.load(f)
    if data['summary']['source_sha256']!=p.digest(p.source()):raise RuntimeError('Source PDF changed')
    for name,value in data['summary']['finish_rules_sha256'].items():
        if p.digest(CODE/name)!=value:raise RuntimeError('Base recognizer changed: '+name)
    return data


def verify(data,baseline):
    unchanged={key:fingerprint(data[key])==fingerprint(baseline[key])for key in baseline if key not in('summary','analysis_digest')}
    scale=data['summary']['mm_per_pdf_point']
    frame_lookup={(q['opening_id'],j['end']):mm_geometry(shape(j['geometry']),scale)for q in data['door_frames']for j in q['jambs']}
    frame_union=unary_union(list(frame_lookup.values()))
    endpoint_errors=[];overlaps=[];unsupported=[];behind=[];across=[];surface_behind=[]
    host=unary_union([mm_geometry(shape(q['geometry']),scale)for key in('monolith','masonry','plaster','plaster_returns','compound_boards','compound_core')for q in data.get(key,[])])
    for row in data['common_finish_paths']:
        line=mm_geometry(shape(row['geometry']),scale);frame=frame_lookup[(row['opening_id'],row['jamb_end'])]
        endpoint_errors.append(Point(line.coords[-1]).distance(frame.boundary))
        overlaps.append(line.intersection(frame_union.buffer(-.1)).length)
        unsupported.append(line.difference(host.boundary.buffer(.5).union(frame.buffer(60))).length)
        op=next(q for q in data['door_frames']if q['opening_id']==row['opening_id'])
        jamb=next(q for q in op['jambs']if q['end']==row['jamb_end'])
        room=next(q for q in data['common_rooms']if q['id']==row['room_id'])
        target=near_frame_target(op,jamb,mm_geometry(shape(room['geometry']),scale),scale)
        behind.append(beyond_frame_length(line,target));across.append(across_opening_length(line,op,jamb,target,scale))
    for row in data.get('common_finish_surfaces',[]):
        room=next(q for q in data['common_rooms']if q['id']==row['room_id']);domain=mm_geometry(shape(room['geometry']),scale)
        line=mm_geometry(shape(row['geometry']),scale)
        for op in data['door_frames']:
            void=op.get('opening',{}).get('geometry')
            if void is None or domain.distance(mm_geometry(LineString(op['axis_pdf']),scale))>200:continue
            clipped=line.intersection(mm_geometry(shape(void),scale).buffer(.2))
            if clipped.is_empty:continue
            target=near_frame_target(op,op['jambs'][0],domain,scale)
            if target:
                surface_behind.extend(beyond_frame_length(q,target)for q in getattr(clipped,'geoms',[clipped])if q.geom_type=='LineString')
    report={'base_geometry_preserved':unchanged,'all_base_geometry_preserved':all(unchanged.values()),
            'frame_contact_max_error_mm':max(endpoint_errors,default=0),
            'finish_inside_frame_max_length_mm':max(overlaps,default=0),
            'unsupported_finish_path_max_length_mm':max(unsupported,default=0),
            'finish_behind_room_facing_frame_mm':max(behind,default=0),
            'finish_across_opening_clear_span_mm':max(across,default=0),
            'surface_finish_behind_room_facing_frame_mm':max(surface_behind,default=0),
            'inferred_finish_has_material_or_thickness':any(q['material']is not None or q['thickness_mm']is not None for q in data['common_finish_paths']),
            'all_inferred_paths_require_review':all(q['geometry_status']=='inferred_surface_path_requires_review'for q in data['common_finish_paths']),
            'runtime_native_cad_required':False,'quantity_release_allowed':False,
            'scope':'one existing pilot; automatic geometric checks, not engineer acceptance'}
    blocks=data['door_assemblies'];leaves=[q for block in blocks for q in block['leaf_ids']]
    report.update(door_block_count=len(blocks),door_leaf_component_count=len(leaves),
        one_block_per_opening=len(blocks)==len(data['openings']),
        every_leaf_owned_once=len(leaves)==len(set(leaves))==len(data['doors']),
        frame_is_separate_quantity=any(q['frame_is_separate_quantity']for q in blocks),
        opening_is_separate_quantity=any(q['opening_is_separate_quantity']for q in blocks),
        opening_voids=sum(q['opening']['geometry']is not None for q in blocks),
        opening_voids_requiring_review=sum(q['opening']['geometry']is None for q in blocks),
        guessed_door_heights=any(q['sizes']['height_mm']is not None for q in blocks))
    if not report['all_base_geometry_preserved']or max(endpoint_errors,default=0)>.1 or max(overlaps,default=0)>.5 or max(unsupported,default=0)>.5 or max(behind,default=0)>.5 or max(across,default=0)>.5 or max(surface_behind,default=0)>.5:
        raise RuntimeError('Construction interface verification failed: '+json.dumps(report,ensure_ascii=False))
    if not report['one_block_per_opening']or not report['every_leaf_owned_once']or report['frame_is_separate_quantity']or report['opening_is_separate_quantity']:
        raise RuntimeError('Door assembly ownership/count verification failed')
    if data.get('facade_system_checks',{}).get('door_parts_in_lamella_band'):
        raise RuntimeError('Door parts leak into the periodic lamella band')
    report['facade_systems']=data.get('facade_system_checks')
    return report


def large_nodes(data,scene,page):
    directory=OUT/'06_Отделка_до_коробки';directory.mkdir(exist_ok=True)
    keys=['monolith','masonry','plaster','doors','finish_surfaces','finish_returns']
    result=[]
    for id,title,opening,end in LARGE_CASES:
        op=next(q for q in data['door_frames']if q['opening_id']==opening)
        poly=shape(next(q for q in op['jambs']if q['end']==end)['geometry'])
        x0,y0,x1,y1=poly.bounds;crop=p.fitz.Rect(x0-7,y0-8,x1+7,y1+8)
        source,zoom=fp.source_image(page,crop,950)
        before=source.convert('RGBA');after=source.convert('RGBA')
        for key in('monolith','masonry','plaster'):before=Image.alpha_composite(before,scene.paint(key,crop,source.size,zoom))
        # Show the old leaves/arcs without frames in the comparison only.
        old_scene=fp.Scene(data)
        before=Image.alpha_composite(before,old_scene.paint('doors',crop,source.size,zoom))
        for key in keys:after=Image.alpha_composite(after,scene.paint(key,crop,source.size,zoom))
        canvas=Image.new('RGB',(source.width*2+60,source.height+140),'white');pen=ImageDraw.Draw(canvas)
        pen.text((20,12),id+' · '+title,font=ImageFont.truetype(fp.FONT,25),fill='#163344')
        pen.text((20,49),'Ранее: исходные распознанные материалы',font=ImageFont.truetype(fp.FONT,21),fill='#344b58')
        pen.text((source.width+40,49),'Красный — дверной блок; оранжевый — отделка до него',font=ImageFont.truetype(fp.FONT,20),fill='#344b58')
        canvas.paste(before.convert('RGB'),(20,85));canvas.paste(after.convert('RGB'),(source.width+40,85))
        pen.text((20,source.height+100),'Поверхность отделки по правилу МОП. Материал и толщина не назначены; требуется проверка.',font=ImageFont.truetype(fp.FONT,20),fill='#7b4a08')
        target=directory/f'{id}.png';canvas.save(target)
        result.append({'id':id,'title':title,'opening_id':opening,'image':str(target.relative_to(OUT)).replace('\\','/'),'crop':list(crop)})
    return result


def review_comparison_specs(data):
    changed={id for id,rows in data.get('review_history',{}).items()if any(
        q.get('decision')in('missing','mixed')or q.get('status')in('correction_requested','system_hypothesis_requires_confirmation')for q in rows)}
    return [{'id':q['id'],'title':q['id']+' · по замечаниям пользователя: '+q['title'],'crop':q['crop'],
             'image':f'07_Разбор_замечаний/{q["id"]}_до_после.png'}for q in fp.node_specs(data)if q['id']in changed]


def render_review_comparisons(data,scene,page):
    folder=OUT/'07_Разбор_замечаний';folder.mkdir(exist_ok=True)
    before=fp.Scene(load_base())
    for row in data.get('review_comparisons',[]):
        crop=p.fitz.Rect(row['crop']);source,zoom=fp.source_image(page,crop,900)
        left=Image.alpha_composite(source.convert('RGBA'),before.overlays(crop,source.size,zoom)).convert('RGB')
        right=Image.alpha_composite(source.convert('RGBA'),scene.overlays(crop,source.size,zoom)).convert('RGB')
        image=Image.new('RGB',(1860,source.height+145),'white');pen=ImageDraw.Draw(image)
        pen.text((20,12),row['title'],font=ImageFont.truetype(fp.FONT,23),fill='#163448')
        pen.text((20,52),'До: проверенная вами версия v2',font=ImageFont.truetype(fp.FONT,21),fill='#526879')
        pen.text((950,52),'После: текущие исправления — проверить',font=ImageFont.truetype(fp.FONT,21),fill='#526879')
        image.paste(left,(20,95));image.paste(right,(950,95));image.save(OUT/row['image'])


def opening_review_specs(data):
    result=[]
    cases=[('УП01','Двупольная дверь: весь блок с проёмом','DOOR_OPENING_019',None),
           ('УП02','Откос: загиб до ближней грани коробки','DOOR_OPENING_048',0),
           ('УП03','Дверь у лестницы: отделка с двух сторон','DOOR_OPENING_064',0)]
    for id,title,opening,end in cases:
        block=next(q for q in data['door_assemblies']if q['opening_id']==opening)
        if end is None:
            points=[point for row in block['leaf_and_swing_parts']for point in row['points']]
            points.extend(point for j in block['frame_parts']for point in shape(j['geometry']).exterior.coords)
            if block['opening']['geometry']:points.extend(shape(block['opening']['geometry']).exterior.coords)
            crop=[min(x for x,y in points)-4,min(y for x,y in points)-4,max(x for x,y in points)+4,max(y for x,y in points)+4]
        else:
            x0,y0,x1,y1=shape(next(j for j in block['frame_parts']if j['end']==end)['geometry']).bounds
            crop=[x0-7,y0-8,x1+7,y1+8]
        result.append({'id':id,'title':title,'opening_id':opening,'crop':crop,
                       'image':f'08_Проем_и_граница_отделки/{id}.png'})
    return result


def render_opening_review(data,scene,page):
    folder=OUT/'08_Проем_и_граница_отделки';folder.mkdir(exist_ok=True)
    previous=folder/'Предыдущая_геометрия.json.gz'
    if previous.exists():
        with gzip.open(previous,'rt',encoding='utf-8')as f:before=ConstructionScene(json.load(f))
    else:before=fp.Scene(load_base())
    for row in data.get('opening_review',[]):
        crop=p.fitz.Rect(row['crop']);source,zoom=fp.source_image(page,crop,900)
        left=Image.alpha_composite(source.convert('RGBA'),before.overlays(crop,source.size,zoom)).convert('RGB')
        right=Image.alpha_composite(source.convert('RGBA'),scene.overlays(crop,source.size,zoom)).convert('RGB')
        image=Image.new('RGB',(1860,source.height+160),'white');pen=ImageDraw.Draw(image)
        pen.text((20,12),row['id']+' · '+row['title'],font=ImageFont.truetype(fp.FONT,25),fill='#173449')
        pen.text((20,52),'Предыдущий проход',font=ImageFont.truetype(fp.FONT,21),fill='#526879')
        pen.text((950,52),'Проём + коробка + полотна; откос до коробки',font=ImageFont.truetype(fp.FONT,20),fill='#526879')
        image.paste(left,(20,95));image.paste(right,(950,95))
        pen.text((20,source.height+116),'Оранжевый: отделка по грани откоса с загибом до ближней грани коробки со стороны помещения.',font=ImageFont.truetype(fp.FONT,20),fill='#8b4906')
        image.save(OUT/row['image'])


def report(data,nodes,checks):
    sequence=data['construction_sequence'];summary=data['common_finish_summary']
    esc=html.escape
    passes={q['id']:q for q in sequence['recognition_passes']}
    cards=''.join(f'<div class="step"><b>{n+1}. {esc(passes[id]["title"])}</b><small>После: {esc("; ".join(passes[k]["title"]for k in passes[id]["after"])or "исходные данные")}</small></div>'for n,id in enumerate(sequence['recognition_order']))
    assembly_names={'common_wall':'Стена коридора / МОП','wet_floor_on_slab':'Пол мокрого помещения по плите',
                    'facade':'Фасад','c112_partition':'Каркасная перегородка C112'}
    assemblies=''.join('<details open><summary>'+esc(assembly_names.get(name,name))+'</summary><ol>'+''.join('<li>'+esc(q['title'])+'</li>'for q in value['stages'])+'</ol></details>'for name,value in sequence['assemblies'].items())
    room_rows=''.join(f'<tr><td>{esc(r["id"])}</td><td>{esc(r["name"])}</td><td>{esc({"single_public_room_cell":"Отдельная зона МОП", "multiple_public_rooms_require_review":"Соседние зоны объединены — проверить", "leaks_outside_or_private":"Разрыв границ — проверить"}.get(r.get("topology_status"),"Проверить"))}</td></tr>'for r in data['common_rooms'])
    samples=''.join(f'<article><h3>{esc(q["id"])} · {esc(q["title"])}</h3><a href="{q["image"]}"><img src="{q["image"]}" alt="{esc(q["title"])}"></a></article>'for q in nodes)
    reviews=''.join(f'<article><h3>{esc(q["title"])}</h3><a href="{q["image"]}"><img loading="eager" decoding="async" src="{q["image"]}" alt="{esc(q["title"])}"></a></article>'for q in data.get('review_comparisons',[]))
    opening_reviews=''.join(f'<article><h3>{esc(q["title"])}</h3><a href="{q["image"]}"><img loading="eager" decoding="async" src="{q["image"]}" alt="{esc(q["title"])}"></a></article>'for q in data.get('opening_review',[]))
    document=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Очередность и примыкания МОП</title>
    <style>body{{font:18px/1.55 Arial;background:#edf2f4;color:#173449;margin:0}}main{{max-width:1500px;margin:auto;padding:28px}}h1{{font-size:32px}}section,article,details{{background:white;padding:20px;margin:18px 0;border-radius:12px}}.flow{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}}.step{{padding:14px;border-left:5px solid #007e8a;background:#e4f1f2}}small{{display:block;color:#4b6575}}img{{width:100%;cursor:zoom-in}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #dbe4e8}}a{{color:#005daa}}.flag{{background:#fff2d6;padding:14px;border-radius:8px}}</style><main>
    <h1>Порядок построения обводок и отделка до коробки</h1>
    <p>Пилот: PDF 57 / лист 9. Основания → проемы → составы узлов → отделка → проверка.</p>
    <p><a href="Проверка_плана.html">Открыть весь план и отдельные слои</a> · <a href="04_CAD/План_с_исходной_подложкой.dwg">DWG с подложкой</a> · <a href="Последовательность_строительства.json">Правила и зависимости JSON</a></p>
    <section id="opening-review"><h2>Проём входит в дверной блок. Отделка ограничена коробкой</h2><p>Один блок содержит проём, коробку и все полотна. Проём хранится как пустота для вычетов и привязки откосов. Чистовая отделка имеет отдельную связь с этим блоком и выполняется по грани откоса с загибом до ближней грани коробки со стороны помещения.</p></section>{opening_reviews}
    <section><h2>Исправления по вашим замечаниям</h2><p>Дверные коробки входят в дверные блоки. Короткие участки штукатурки распознаны дополнительно по PDF. Профили у облицовки и ламелей выделены как кандидаты фасадной подсистемы; тип требует подтверждения. В полосе ламелей дверных частей нет. Дверь в соседней стене сохраняется.</p><p>В <a href="Проверка_плана.html#nodes">карточках узлов</a> показана история отметок пользователя. Новая геометрия автоматически принятой не считается.</p></section>
    <section><h2>Порядок проходов движка</h2><div class="flow">{cards}</div>
    <p>Монтажная очередность определяется составом узла. Тип коробки может менять момент ее установки; граница контакта с отделкой сохраняется в обоих вариантах.</p></section>
    <section><h2>Технологические цепочки</h2>{assemblies}
    <p>Для гидроизоляции мокрого пола в АР указаны 4 мм, один слой и заход на стены не менее 200 мм (PDF 42 / ПЗ 38). На этом плане контур гидроизоляции не подтвержден и не создан.</p></section>
    <section><h2>Двери считаются блоками вместе с проёмами</h2><p>{len(data['door_assemblies'])} дверных блоков: строительный проём, коробка и все полотна объединены в один блок AutoCAD. Двупольная дверь считается одной дверью. Проём и коробка отдельно не считаются.</p>
    <p>Проём — пустота, показанная тонким контуром внутри блока. Он не является материалом. В {summary['source_supported_opening_voids']} случаях контур определен по граням стен PDF; ещё {summary['opening_voids_requiring_review']} требует проверки.</p>
    <p><a href="Ведомость_дверных_блоков.csv">Ведомость количества и размеров CSV</a> · <a href="Дверные_блоки.json">Блоки и происхождение размеров JSON</a></p><p>Ширина измерена по наружному контуру коробки. Номинальная ширина, ширина прохода и высота требуют марки/ведомости. Высота на плане не определена.</p></section>
    <section><h2>Что показано в отделке</h2><p>Красный: дверной блок с проёмом, коробкой и полотнами. Малиновый: начерченная штукатурка 20 мм. Зеленый: предполагаемая поверхность чистовой отделки МОП. Оранжевый: путь отделки по грани откоса с загибом к ближней грани коробки со стороны помещения.</p>
    <p>Отделка заканчивается у ближней грани коробки. Через свободную ширину проёма и за коробку она не продолжается; вся глубина проёма автоматически отделкой не заполняется.</p>
    <p>{summary['two_jamb_openings']} из {summary['total_openings']} проемов имеют два найденных профиля коробки. Это геометрические кандидаты. Отдельных зон МОП — {summary['single_public_room_cells']}; примыканий для проверки — {summary['inferred_returns']}; неразобранных примыканий — {summary['junctions_requiring_review']}.</p>
    <p>По исходным линиям PDF дополнительно выделено {summary.get('source_supported_plaster_returns',0)} коротких участков штукатурки 20 мм на углах и откосах. Их нужно проверить вместе с прежними протяженными полосами.</p>
    <p class="flag">Новые пути требуют ручной проверки. Толщина и материал чистовой отделки не назначены. Коробка остается отдельным элементом. Объемы по этим путям не выдаются.</p>
    <table><tr><th>Номер</th><th>Помещение из экспликации МОП</th><th>Проверка границ</th></tr>{room_rows}</table></section>
    {reviews}{samples}<section><h2>Проверки</h2><p>Базовая геометрия сохранена: {checks['all_base_geometry_preserved']}. Максимальный разрыв до коробки: {checks['frame_contact_max_error_mm']:.4f} мм. Заход пути внутрь коробки: {checks['finish_inside_frame_max_length_mm']:.4f} мм.</p>
    <p><a href="Проверка_примыканий.json">Подробный протокол</a> · <a href="Примыкания_требующие_проверки.json">Оставшиеся узлы</a></p></section></main></html>'''
    write_report(OUT/'Очередность_и_примыкания.html',document)


def configure_rendering():
    fp.OUT=OUT
    styles={**fp.STYLES,**EXTRA_STYLES}
    styles['doors']=('Дверной блок: проём, коробка, полотна',(220,35,35),'03_ДВЕРИ_БЛОКИ',1)
    styles['profiles']=('Оконные / витражные профили: кандидаты',(0,150,150),'04_ОКОННЫЕ_ПРОФИЛИ_КАНДИДАТЫ',4)
    fp.STYLES={key:styles[key]for key in outline_order(list(styles))}


def finish_export():
    """Resume after a failed CAD serialization without repeating PDF recognition."""
    with gzip.open(OUT/'Геометрия_и_происхождение.json.gz','rt',encoding='utf-8')as f:data=json.load(f)
    if data['summary']['source_sha256']!=p.digest(p.source()):raise RuntimeError('Cached source changed')
    if any(p.digest(CODE/q)!=v for q,v in data['summary']['construction_rules_sha256'].items()):
        raise RuntimeError('Cached recognition rules changed')
    checks=verify(data,load_base());configure_rendering();scene=ConstructionScene(data)
    specs=json.loads((OUT/'Сложные_узлы.json').read_text(encoding='utf-8'))
    if any(q['digest']!=fingerprint({'crop':q['crop'],'source':data['summary']['source_sha256'],
            'classification':data['analysis_digest']})for q in specs):raise RuntimeError('Rendered nodes are stale')
    cad=fp.semantic_cad(data,scene);fp.webpage(data,specs,cad)
    page=p.fitz.open(p.source())[56];nodes=large_nodes(data,scene,page);report(data,nodes,checks)
    p.write_json(OUT/'Итог_прохода.json',{'summary':data['summary'],'checks':checks,'cad':cad,'large_nodes':nodes,
                                      'quantity_release_allowed':False,'batch_enabled':False})
    print('CAD and review reports completed from verified geometry',flush=True)


def main(reuse_base=False,images_only=False):
    OUT.mkdir(exist_ok=True)
    previous=OUT/'08_Проем_и_граница_отделки/Предыдущая_геометрия.json.gz'
    if not previous.exists()and(OUT/'Геометрия_и_происхождение.json.gz').exists():
        previous.parent.mkdir(exist_ok=True);previous.write_bytes((OUT/'Геометрия_и_происхождение.json.gz').read_bytes())
    if reuse_base:base=load_base()
    else:
        plan_layers.OUT=OUT;base=plan_layers.analyze()
    baseline=json.loads(json.dumps(base))
    if base['summary']['source_sha256']!=p.digest(p.source()):raise RuntimeError('Source changed')
    page=p.fitz.open(p.source())[56]
    print('construction pass: PDF frames, public room scope and finish returns',flush=True)
    windows=json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8'))
    base.update(classify_systems(base,windows['bays']))
    base.update(recognize_common_finish(base,source_strokes(page,base['summary']['crop_pdf_display_pt']),p.native_spans(page,page.rect)))
    base['door_assemblies']=build_door_assemblies(base)
    base['review_history']=read_history(BASE)
    base['construction_sequence']=build_sequence(base)
    base['summary']['construction_version']='construction-sequence-v1'
    base['summary']['construction_rules_sha256']={q:p.digest(CODE/q)for q in RULE_FILES}
    base['summary']['common_finish']=base['common_finish_summary']
    base['summary']['door_scope']='One door block includes opening void, frame and all leaves; finish follows jamb only up to room-facing frame face'
    base['summary']['door_blocks']=len(base['door_assemblies'])
    base['summary']['door_frames_are_separate_elements']=False
    base['summary']['review_revision']='Пользователь: дверной блок с проёмом и отделка откоса с загибом до ближней грани коробки'
    base['construction_nodes']=[]
    for id,title,opening,end in LARGE_CASES:
        op=next(q for q in base['door_frames']if q['opening_id']==opening)
        x0,y0,x1,y1=shape(next(q for q in op['jambs']if q['end']==end)['geometry']).bounds
        base['construction_nodes'].append({'id':id,'title':title,'crop':[x0-7,y0-8,x1+7,y1+8],
            'check':'Проём, коробка и полотна — один дверной блок. Оранжевый путь идёт по грани откоса и загибается до ближней грани коробки со стороны помещения. Через ширину проёма и за коробку отделка не продолжается.'})
    base['review_comparisons']=review_comparison_specs(base)
    base['opening_review']=opening_review_specs(base)
    checks=verify(base,baseline)
    p.write_json(OUT/'Проверка_примыканий.json',checks)
    p.write_json(OUT/'История_замечаний.json',base['review_history'])
    p.write_json(OUT/'Последовательность_строительства.json',base['construction_sequence'])
    p.write_json(OUT/'Дверные_блоки.json',{'quantity_unit':'door_block','frames_counted_separately':False,'openings_counted_separately':False,
            'door_blocks':base['door_assemblies'],'quantity_release_allowed':False})
    write_door_schedule(OUT/'Ведомость_дверных_блоков.csv',base['door_assemblies'])
    p.write_json(OUT/'Примыкания_требующие_проверки.json',{'junctions':base['finish_junction_qa'],
                'opening_voids':[{'door_block_id':q['id'],'opening_id':q['opening_id'],'opening':q['opening']}for q in base['door_assemblies']if q['opening']['geometry']is None],
                'rooms':[r for r in base['common_rooms']if r.get('topology_status')!='single_public_room_cell']})
    base['analysis_digest']=fingerprint(base)
    with gzip.open(OUT/'Геометрия_и_происхождение.json.gz','wt',encoding='utf-8')as f:json.dump(base,f,ensure_ascii=False,separators=(',',':'))
    # Drawing/export order follows support dependencies; inferred finish stays QA.
    configure_rendering()
    scene=ConstructionScene(base)
    specs=fp.make_images(base,scene,page)
    render_review_comparisons(base,scene,page)
    render_opening_review(base,scene,page)
    cad=json.loads((OUT/'04_CAD/Проверка_CAD.json').read_text(encoding='utf-8'))if images_only else fp.semantic_cad(base,scene)
    fp.webpage(base,specs,cad)
    nodes=large_nodes(base,scene,page);report(base,nodes,checks)
    p.write_json(OUT/'Итог_прохода.json',{'summary':base['summary'],'checks':checks,'cad':cad,'large_nodes':nodes,
                                         'quantity_release_allowed':False,'batch_enabled':False})
    print(json.dumps(base['common_finish_summary'],ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-base',action='store_true');parser.add_argument('--images-only',action='store_true');parser.add_argument('--finish-export',action='store_true')
    parser.add_argument('--mode',choices=('architecture','architecture_quality','architecture_topology','architecture_transfer','finishes'))
    args=parser.parse_args()
    config=json.loads((CODE/'Пилот.json').read_text(encoding='utf-8'))
    mode=args.mode or config.get('processing_mode','architecture')
    if mode=='architecture_transfer':
        if args.reuse_base or args.images_only or args.finish_export:parser.error('Transfer validation reads each source PDF view independently')
        from architecture_transfer import main as transfer_main
        transfer_main()
    elif mode=='architecture_topology':
        if args.reuse_base or args.images_only or args.finish_export:parser.error('Topology revision uses its verified parent snapshot without legacy reconstruction flags')
        from topology_pass import main as topology_main
        topology_main()
    elif mode=='architecture_quality':
        if args.reuse_base or args.images_only or args.finish_export:parser.error('Quality checks use the accepted architecture snapshot; reconstruction/export flags are unavailable')
        from architecture_audit import main as audit_main
        audit_main()
    elif mode=='architecture':
        if args.images_only or args.finish_export:parser.error('Architecture mode requires a verified full export; historical export flags are unavailable')
        from architecture_pass import main as architecture_main
        architecture_main(args.reuse_base)
    else:
        if not config.get('finish_processing_enabled',False):parser.error('Finish processing is paused until architecture is accepted')
        if args.finish_export:finish_export()
        else:main(args.reuse_base,args.images_only)
