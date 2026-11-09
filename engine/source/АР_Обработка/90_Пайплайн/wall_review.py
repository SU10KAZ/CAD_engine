"""Large source comparisons for walls, insulation and revised finish evidence."""
from __future__ import annotations
import collections
import html
import json
import math
from pathlib import Path
import pipeline as p
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import LineString,Polygon,box
from shapely.ops import unary_union

OUT=p.ROOT/'06_Справочник_элементов'/'Ревью_стен'
FONT='C:/Windows/Fonts/arial.ttf'
BLUE=(0,125,205);AMBER=(220,125,0);PURPLE=(155,45,190);CYAN=(0,150,150)
RED=(220,35,35)
CLADDING=(25,115,225)


def color_rgb(value):
    return ((value>>16)&255,(value>>8)&255,value&255)


def revision_spans(page):
    """Detect explicit strike geometry, not deletion from red text color alone."""
    drawings=page.get_drawings();crossings=[]
    for i,d in enumerate(drawings):
        r=p.displayed_rect(page,d['rect'])
        color=d.get('fill') or d.get('color')
        if not color or r.width<20 or r.height>1.5:continue
        # Long colored filled strips crossing text are revisions on this source.
        if color[0]>.75 and color[1]<.25 and color[2]<.25:
            crossings.append((i,r))
    result=[]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                r=p.displayed_rect(page,span['bbox'])
                ids=[i for i,q in crossings if r.y0+r.height*.25<q.y0<r.y0+r.height*.8 and
                     min(q.x1,r.x1)-max(q.x0,r.x0)>r.width*.65]
                result.append({'text':span['text'],'bbox':list(r),'rgb':color_rgb(span['color']),
                    'visual_status':'struck_out' if ids else 'not_struck_out',
                    'strike_source_paths':ids})
    return result


def source_lines(page,drawings,source_ids,clip=None):
    lines=[]
    for sid in source_ids:
        for path in p.path_parts(page,drawings[sid],1,(0,0)):
            points=[(v.x,-v.y) for v in path.flattening(distance=.0025,segments=3)]
            if len(points)<2:continue
            if clip is None:lines.append(points);continue
            cut=LineString(points).intersection(clip)
            pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
            lines.extend([list(piece.coords)for piece in pieces if piece.length>1e-8])
    return lines


def render(page,crop,width=1380):
    factor=width/crop.width
    pix=page.get_pixmap(matrix=p.fitz.Matrix(factor,factor),clip=crop,alpha=False)
    return Image.frombytes('RGB',(pix.width,pix.height),pix.samples),factor


def overlay(base,crop,factor,groups,fill_polygons=()):
    im=base.convert('RGBA');shade=Image.new('RGBA',im.size);pen=ImageDraw.Draw(shade)
    for points,color in fill_polygons:
        pen.polygon([((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in points],fill=(*color,55))
    im=Image.alpha_composite(im,shade);pen=ImageDraw.Draw(im)
    for lines,color in groups:
        for points in lines:
            pen.line([((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in points],fill=(*color,255),width=4)
    return im.convert('RGB')


def label(canvas,xy,text,size=25,color='#15334a'):
    ImageDraw.Draw(canvas).text(xy,text,font=ImageFont.truetype(FONT,size),fill=color)


def paired(original,selected,title,subtitle,filename):
    width=max(original.width,selected.width)+40
    height=original.height+selected.height+210
    im=Image.new('RGB',(width,height),'white')
    label(im,(20,12),title,29);label(im,(20,52),subtitle,21)
    label(im,(20,90),'ИСХОДНЫЙ PDF',21)
    im.paste(original,(20,122))
    y=122+original.height+22;label(im,(20,y),'ВЫДЕЛЕНИЕ',21)
    im.paste(selected,(20,y+34));im.save(OUT/filename)


def parallel_finish_candidates(page,drawings,case,scale,door_ids):
    r=p.fitz.Rect(case['bbox_pdf_display_pt']);axis='x'if r.width>=r.height else'y'
    lo,hi=(r.x0,r.x1)if axis=='x'else(r.y0,r.y1)
    faces=(r.y0,r.y1)if axis=='x'else(r.x0,r.x1)
    results=[];seen=set()
    for sid,d in enumerate(drawings):
        if sid in door_ids or d['type']not in('s','fs')or not p.isgray(d.get('color'),0):continue
        if d.get('dashes')not in(None,'[] 0','[ ] 0'):continue
        pad=40/scale+.01
        region=p.fitz.Rect(r.x0-pad,r.y0-pad,r.x1+pad,r.y1+pad)
        if not p.overlaps(region,p.displayed_rect(page,d['rect'])):continue
        for part in source_lines(page,drawings,[sid]):
            for a,b in zip(part,part[1:]):
                along=(a[0],b[0])if axis=='x'else(a[1],b[1]);normal=(a[1],b[1])if axis=='x'else(a[0],b[0])
                if abs(normal[0]-normal[1])*scale>.2:continue
                start,end=max(lo,min(along)),min(hi,max(along));length=(end-start)*scale
                if length<400:continue
                value=sum(normal)/2
                if faces[0]-.001<=value<=faces[1]+.001:continue
                gap=min(abs(value-face)for face in faces)*scale
                if not 4<=gap<=40:continue
                key=(round(value,5),round(start,5),round(end,5))
                if key in seen:continue
                seen.add(key);results.append({'source_path':sid,'gap_mm':gap,'overlap_mm':length,
                    'points_pdf_pt':[(start,value),(end,value)]if axis=='x'else[(value,start),(value,end)],
                    'material':'unidentified','status':'candidate_only_not_proof_of_plaster'})
    return results


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=p.source();sha=p.digest(source);pdf=p.fitz.open(source);page=pdf[56];drawings=page.get_drawings()
    register=json.loads(p.REGISTER.read_text(encoding='utf-8'));scale=register[56]['views'][0]['calibration']['mm_per_pdf_point']
    catalog=json.loads((OUT.parent/'02_Данные/Каталог.json').read_text(encoding='utf-8'))
    by_sequence={c['sequence']:c for c in catalog['cases']}
    doors=json.loads((p.ROOT/'Пилот_Лист_9/Двери_геометрия.json').read_text(encoding='utf-8'))
    door_ids={c['source'][0]for d in doors for c in d['components']}
    cards=[];checks=[]
    for key,sequence,nominal in [('С200',41,200),('С80',46,80),('С100',50,100)]:
        case=by_sequence[sequence]
        if case['class_id']!='wall_'+str(nominal):raise RuntimeError('Reference IDs changed; select exemplars again')
        r=p.fitz.Rect(case['bbox_pdf_display_pt']);crop=p.fitz.Rect(r.x0-2,r.y0-3.3,r.x1+2,r.y1+3.3)
        im,factor=render(page,crop)
        selected=[];clip=box(*crop)
        for points in case['selection_lines_pdf_pt']:
            cut=LineString(points).intersection(clip)
            pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
            selected.extend([list(piece.coords)for piece in pieces if piece.length>1e-8])
        thin=parallel_finish_candidates(page,drawings,case,scale,door_ids)
        highlighted=overlay(im,crop,factor,[(selected,BLUE),([q['points_pdf_pt']for q in thin],RED)])
        filename=f'{key}_сравнение.png'
        subtitle=('Синий: стена. Красный: дополнительная линия около 20 мм; назначение не определено.'if thin else
                  'Синий: контуры и штриховка выбранного участка. Соседние приборы и проемы не выделены.')
        paired(im,highlighted,f'{key}. Стена {nominal} мм — пример Э{sequence:03}',
               subtitle,filename)
        im.save(OUT/f'{key}_источник.png');highlighted.save(OUT/f'{key}_выделение.png')
        region=box(*r);outside=sum(LineString(points).difference(region.buffer(1e-7)).length for points in selected)*scale
        selected_hatch=[sid for sid in case['source_paths']if p.isgray(drawings[sid].get('color'),.408)]
        other_styles=[sid for sid in case['source_paths']if sid not in selected_hatch and not p.isgray(drawings[sid].get('color'),0)]
        checks.append({'id':key,'catalog_case_id':case['id'],'catalog_case_digest':case['digest'],
                       'selection_outside_wall_strip_mm':outside,'other_stroke_styles_in_membership':other_styles,
                       'nearby_4_to_40mm_parallel_bands':thin,'finish_presence_confirmed':False})
        cards.append({'id':key,'title':f'Стена {nominal} мм · Э{sequence:03}','image':filename,
                      'source':f'{key}_источник.png','overlay':f'{key}_выделение.png',
                      'note':f'Выделен участок {nominal} мм. Материал пока связан с легендой плана как гипотеза. Отделка не добавлена.'+
                             (' Красным отдельно показан дополнительный контур с отступом около 20 мм: это кандидат для разбора, не подтвержденная штукатурка.'if thin else ''),
                      'link':f'../Справочник.html?class={case["class_id"]}#{case["id"]}'})
    print('wall review: corner insulation / concrete / frame',flush=True)
    # Local, visually inspected L-shaped corner specimen, not a universal material detector.
    crop=p.fitz.Rect(269.6,162.9,283.4,175.9);clip=box(*crop)
    concrete_id=next(i for i,d in enumerate(drawings)if d['type']in('f','fs')and p.isgray(d.get('fill'),.753)
                     and abs(d['rect'].x0-274.9112548828125)<.01 and abs(d['rect'].y0-167.9864501953125)<.01)
    concrete_shapes=source_lines(page,drawings,[concrete_id]);concrete_region=Polygon(concrete_shapes[0])
    ins_ids=[i for i,d in enumerate(drawings)if d['type']=='s'and p.isgray(d.get('color'),.408)and crop.contains(p.displayed_rect(page,d['rect']))]
    con_hatch_ids=[i for i,d in enumerate(drawings)if d['type']=='s'and p.isgray(d.get('color'),.306)and p.overlaps(crop,p.displayed_rect(page,d['rect']))]
    ins_lines=source_lines(page,drawings,ins_ids,clip)
    con_hatches=source_lines(page,drawings,con_hatch_ids,clip)
    window_report=json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8'))
    profiles={};profile_source_ids=set()
    for bay in window_report['bays']:
        if bay['status']!='profile_template_matched':continue
        for part in bay['parts']:
            cut=LineString(part['points_pdf_pt']).intersection(clip)
            pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
            for line in pieces:
                if line.length>.0001:
                    profiles[line.normalize().wkb]=list(line.coords)
                    profile_source_ids.update(sid for sid,sub in part['source_parts'])
    profile_lines=list(profiles.values())
    from facade_cladding import detect as detect_cladding,TEMPLATE as CLADDING_TEMPLATE
    cladding=detect_cladding(page,drawings,crop,ins_lines,profile_lines,scale)
    if {item['orientation']for item in cladding}!={'horizontal','vertical'}:
        raise RuntimeError('U1 requires both the upper and left cladding strips')
    cladding_lines=[item['points']for item in cladding]
    im,factor=render(page,crop,width=880)
    colored=overlay(im,crop,factor,[(concrete_shapes+con_hatches,PURPLE),(ins_lines,AMBER),(profile_lines,CYAN),(cladding_lines,CLADDING)],
                    [(concrete_shapes[0],PURPLE),*[(points,CLADDING)for points in cladding_lines]])
    # Side-by-side corner view, with enough pixel height to inspect individual source strokes.
    canvas=Image.new('RGB',(im.width*2+60,im.height+145),'white')
    label(canvas,(20,12),'У1. Облицовка выделена слева и сверху; утеплитель и монолит отдельно',29)
    label(canvas,(20,55),'Синий: облицовка. Бирюзовый: профиль. Оранжевый: утеплитель. Фиолетовый: монолит.',22)
    label(canvas,(20,95),'Исходник',20);label(canvas,(im.width+40,95),'Выделение',20)
    canvas.paste(im,(20,128));canvas.paste(colored,(im.width+40,128));canvas.save(OUT/'У1_раздельные_материалы.png')
    canvas.save(OUT/'У1_раздельные_материалы_v2.png')
    im.save(OUT/'У1_источник.png');colored.save(OUT/'У1_выделение.png')
    for name,groups,fills in [('монолит',[(concrete_shapes+con_hatches,PURPLE)],[(concrete_shapes[0],PURPLE)]),
                             ('утеплитель',[(ins_lines,AMBER)],[]),('профиль',[(profile_lines,CYAN)],[]),
                             ('облицовка',[(cladding_lines,CLADDING)],[(points,CLADDING)for points in cladding_lines])]:
        overlay(im,crop,factor,groups,fills).save(OUT/f'У1_{name}.png')
    intrusion=sum(LineString(pts).intersection(concrete_region.buffer(-1e-6)).length for pts in ins_lines)*scale
    cladding_intrusion=sum(Polygon(item['points']).intersection(concrete_region).area for item in cladding)*scale*scale
    if cladding_intrusion>.01:raise RuntimeError('Cladding overlaps the monolith material')
    cladding_record={'template_id':CLADDING_TEMPLATE['id'],'template_version':CLADDING_TEMPLATE['version'],
                     'source_sha256':sha,'pdf_page':57,'scope':'local_U1_example','components':cladding,
                     'both_corner_orientations_selected':True,'cross_project_validated':False}
    p.write_json(OUT/'У1_облицовка_геометрия.json',cladding_record)
    p.write_json(OUT.parent/'00_Шаблоны/opaque-facade-cladding-v1.json',CLADDING_TEMPLATE)
    # A local CAD specimen stores the two original fill polygons on their own layer.
    cad=p.ezdxf.new('R2018');cad.units=4;cad.appids.new('AR_U1')
    layers={'monolith':('02_МОНОЛИТ_У1',6),'insulation':('05_УТЕПЛИТЕЛЬ_У1',30),
            'profile':('04_ПРОФИЛЬ_У1',4),'cladding':('04_ОБЛИЦОВКА_ФАСАДА_У1',5)}
    for name,color in layers.values():cad.layers.new(name,dxfattribs={'color':color,'lineweight':0})
    def model(points):return [((x-crop.x0)*scale,(crop.y1-y)*scale)for x,y in points]
    for kind,lines in [('monolith',con_hatches),('insulation',ins_lines),('profile',profile_lines)]:
        for points in lines:cad.modelspace().add_lwpolyline(model(points),dxfattribs={'layer':layers[kind][0]})
    for points,kind,sid in [(concrete_shapes[0],'monolith',concrete_id),*[(item['points'],'cladding',item['source_path'])for item in cladding]]:
        hatch=cad.modelspace().add_hatch(dxfattribs={'layer':layers[kind][0]})
        hatch.paths.add_polyline_path(model(points),is_closed=True)
        hatch.set_xdata('AR_U1',[(1071,57),(1071,sid),(1000,kind)])
    if cad.audit().errors:raise RuntimeError('U1 CAD audit failed')
    cad.ezdxf_metadata()['STATUS']='LOCAL U1 REVIEW; cladding, frame, insulation, monolith; not quantities'
    cad.saveas(OUT/'У1_состав_узла.dxf')
    from pilot import convert_files
    cladding_record['cad_roundtrip_checks']=convert_files({'u1_materials':'У1_состав_узла'},OUT)
    p.write_json(OUT/'У1_облицовка_геометрия.json',cladding_record)
    checks.append({'id':'У1','scope':'one_manually_reviewed_source_corner','concrete_source_paths':[concrete_id],
                   'concrete_hatch_source_paths':con_hatch_ids,'insulation_hatch_source_paths':ins_ids,
                   'frame_source_paths':sorted(profile_source_ids),
                   'insulation_path_ids_also_used_as_frame':sorted(set(ins_ids)&profile_source_ids),
                   'insulation_hatch_inside_monolith_mm':intrusion,'material_thickness_approved':False,
                   'cladding_source_paths':[item['source_path']for item in cladding],
                   'cladding_inside_monolith_mm2':cladding_intrusion,'both_corner_orientations_selected':True,
                   'general_insulation_scanner_validated':False})
    cards.append({'id':'У1','title':'Угловой узел: облицовка слева и сверху','image':'У1_раздельные_материалы_v2.png',
        'source':'У1_источник.png','overlay':'У1_выделение.png',
        'note':'Синим выделены обе исходные полосы облицовки: вертикальная слева и горизонтальная сверху. Бирюзовым — профиль, оранжевым — утеплитель. Облицовка хранится отдельно; ее материал и физическая толщина не определяются по ширине условного знака.'})
    # The source really contains red deletions. Plain PDF text extraction retains them.
    revision=revision_spans(pdf[41]);deleted=[s for s in revision if s['visual_status']=='struck_out' and 360<s['bbox'][1]<430]
    active=next(s for s in revision if 'Без отделки' in s['text'] and s['visual_status']=='not_struck_out')
    r42=p.fitz.Rect(66,333,561,429);im42,_=render(pdf[41],r42,width=1380);im42.save(OUT/'О1_исправление_штукатурки.png')
    # Active requirement for a different wall context, not a rule for every wall.
    spans36=p.native_spans(pdf[35],pdf[35].rect)
    refs36=[s for s in spans36 if 'В стенах с основанием' in s['text']or'штукатурный слой' in s['text']]
    y0=min(s['bbox'][1]for s in refs36);y1=max(s['bbox'][3]for s in refs36)
    r36=p.fitz.Rect(66,y0-.7,572,y1+.7);im36,_=render(pdf[35],r36,width=1380);im36.save(OUT/'О2_действующее_указание_20мм.png')
    spans43=p.native_spans(pdf[42],pdf[42].rect);mop=next(s for s in spans43 if 'МОП (места' in s['text'])
    floor43=next(s for s in spans43 if 'Пол:'in s['text']and s['bbox'][1]>mop['bbox'][1])
    r43=p.fitz.Rect(66,mop['bbox'][1]-.5,575,floor43['bbox'][1]-1)
    im43,_=render(pdf[42],r43,width=1380);im43.save(OUT/'О3_отделка_МОП.png')
    composite=Image.new('RGB',(1420,im42.height+im36.height+210),'white')
    label(composite,(20,12),'О1. PDF 42: для межквартирных стен оставлено «Без отделки»',26)
    composite.paste(im42,(20,58));y=im42.height+90
    label(composite,(20,y),'О2. PDF 36: другое основание стены — действующий текст про 20 мм',25)
    composite.paste(im36,(20,y+45));composite.save(OUT/'Отделка_действующее_и_зачеркнутое.png')
    evidence={'source_sha256':sha,'struck_out_paragraph_pdf_page':42,'struck_out_text':deleted,
              'active_interapartment_instruction':active,
              'active_20mm_requirement_pdf_page':36,'active_20mm_requirement':refs36,
              'mop_finish_pdf_page':43,'mop_finish_scope':'design_project; no universal plaster thickness assigned',
              'finish_rule':'Do not count deleted requirements. Keep an active specification-based finish separate from a geometrically traced existing band.',
              'finish_geometry_confirmed_on_selected_plan_examples':False,'new_finish_geometry_added':False}
    p.write_json(OUT/'Отделка_доказательства.json',evidence)
    for key,title,image,note in [
        ('О1','ПЗ: зачеркнутое требование и действующий текст','О1_исправление_штукатурки.png',
         'PDF 42, печатный лист 38: абзац про 20 мм зачеркнут красным. Оставлено «Без отделки». Это относится к указанным здесь межквартирным стенам.'),
        ('О2','ПЗ: действующее требование для другого основания','О2_действующее_указание_20мм.png',
         'PDF 36, печатный лист 32: 20 мм ЦП-штукатурки с внутренней стороны стен с основанием из газобетонных блоков 200. Не переносим это на все стены 200 мм.'),
        ('О3','МОП: нужна связь с дизайн-проектом','О3_отделка_МОП.png',
         'PDF 43, печатный лист 39: отделка лифтовых холлов и коридоров по дизайн-проекту. Универсальная толщина здесь не задана.')]:
        cards.append({'id':key,'title':title,'image':image,'note':note})
    if any(c.get('selection_outside_wall_strip_mm',0)>.01 or c.get('other_stroke_styles_in_membership') for c in checks):
        raise RuntimeError('A selected wall sample contains off-strip or equipment-style geometry')
    if intrusion>.01 or set(ins_ids)&profile_source_ids:raise RuntimeError('Insulation sample mixed with monolith or frame')
    p.write_json(OUT/'Проверка_разделения.json',{'source_sha256':sha,'checks':checks,'source_unchanged':p.digest(source)==sha,
        'new_finish_added':False,'all_material_types_verified':False,'engineer_signoff':False,'quantity_release_allowed':False})
    text='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Стены, утеплитель, штукатурка — крупное ревью</title><style>body{font:18px Arial;background:#eef3f6;color:#173449;margin:0}header,main{padding:25px max(20px,4vw)}header{background:#173449;color:white}p{line-height:1.55}article{background:white;padding:22px;margin:22px 0;border-radius:9px}h1{font-size:29px}h2{font-size:23px}img{max-width:100%;height:auto;display:block;margin:14px auto}a{color:#075ba5}header a{color:#d0eaff}.tools{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0}.note{background:#fff3dd;padding:14px}button{font:inherit;padding:10px;cursor:pointer}.single{max-height:700px;object-fit:contain}</style><header><h1>Стены, утеплитель и отделка: проверяем раздельно</h1><p>Один пилотный план: PDF 57, лист 9. Цвета показывают выделенную исходную геометрию. Новые слои отделки не добавлены.</p><p><a href="../Справочник.html">Справочник</a> · <a href="#О1">Правки штукатурки</a> · <a href="Проверка_разделения.json">Проверка состава</a></p></header><main><p class="note">Важно: отсутствие отдельной полосы на плане не доказывает отсутствие отделки. Действующие текстовые требования, зачеркнутые правки и реально начерченная геометрия учитываются отдельно.</p>CARDS</main></html>'''
    rows=[]
    for card in cards:
        controls=''
        if card.get('source'):
            controls=f'<div class="tools"><a href="{card["source"]}">Исходник крупно</a><a href="{card["overlay"]}">Выделение крупно</a>'
            if card.get('link'):controls+=f'<a href="{html.escape(card["link"])}">Подтвердить пример в справочнике</a>'
            controls+='</div>'
        if card['id']=='У1':
            controls+='<div class="tools">Только один слой: <a href="У1_монолит.png">Монолит</a><a href="У1_утеплитель.png">Утеплитель</a><a href="У1_профиль.png">Профиль</a><a href="У1_облицовка.png">Облицовка</a><a href="У1_состав_узла.dwg">Узел DWG</a><a href="../Ревью_фасада/Проверка_других_узлов.html">Проверка других углов и примыканий</a></div>'
        rows.append(f'<article id="{card["id"]}"><h2>{card["id"]}. {html.escape(card["title"])}</h2><p>{html.escape(card["note"])}</p>{controls}<a href="{card["image"]}"><img loading="eager" src="{card["image"]}" alt="{html.escape(card["title"])}"></a></article>')
    from image_viewer import write_report
    write_report(OUT/'Крупные_примеры.html',text.replace('CARDS',''.join(rows)))
    print(json.dumps({'wall_samples':3,'corner_insulation_paths':len(ins_ids),'red_struck_out_finish_lines':len(deleted),
                     'checks_passed':True,'source_unchanged':p.digest(source)==sha},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
