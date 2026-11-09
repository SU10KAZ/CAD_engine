"""Held-out facade specimens from pilot PDF 57; compare frozen and current rules."""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import pipeline as p
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Polygon,LineString,box
from shapely.ops import unary_union
from facade_cladding import match_panels,TEMPLATE
from wall_review import source_lines,render,overlay,label,CLADDING,AMBER,PURPLE,CYAN,RED

OUT=p.ROOT/'06_Справочник_элементов/Ревью_фасада'
SPECIMENS=[
 {'id':'У2','title':'Верхний правый угол','crop':[500.3,162.9,514.8,176.7],'expected':[493,641]},
 {'id':'У3','title':'Нижний правый угол','crop':[500.3,982.5,514.8,998.3],'expected':[514,631]},
 {'id':'У4','title':'Нижний левый угол','crop':[269.6,982.5,283.4,998.3],'expected':[394,465]},
 {'id':'П1','title':'Верхний фасад: стык длинной и короткой вставок','crop':[312,161.8,330,176],'expected':[435,437]},
 {'id':'П2','title':'Левый фасад: облицовка перед опорой','crop':[269.6,523.5,284.5,539.5],'expected':[503]},
 {'id':'П3','title':'Правый фасад: короткая вставка у примыкания','crop':[504.5,472.5,515.6,490],'expected':[410,484]},
 {'id':'П4','title':'Нижний фасад: три вставки и два стыка','crop':[360,983,385,998.3],'expected':[508,446,448],
  'stage':'additional_check_after_v2_rule_freeze'},
]


def geometry(page,drawings,sid):
    paths=source_lines(page,drawings,[sid])
    return paths[0]if len(paths)==1 else None


def insulation_regions(fills,opaque_candidates,raw_hatches,scale):
    """White source underlays next to opaque strips, supported by cross-hatch."""
    result=[]
    for item in fills:
        if not p.isgray(item['fill'],1):continue
        shape=Polygon(item['points'])
        if not shape.is_valid or shape.area<=0:continue
        r=shape.minimum_rotated_rectangle
        if shape.area/r.area<.98:continue
        near=False
        for panel in opaque_candidates:
            q=Polygon(panel['points'])
            if shape.distance(q)*scale>35:continue
            bounds=q.bounds;axis=0 if bounds[2]-bounds[0]>bounds[3]-bounds[1]else 1
            a,b=bounds[axis],bounds[axis+2];c,d=shape.bounds[axis],shape.bounds[axis+2]
            # At a corner one strip spans two adjacent insulation underlays.
            if min(b,d)-max(a,c)>=(b-a)*.5 and d-c<=(b-a)*1.2:near=True;break
        if not near:continue
        lines=[];sources=[]
        slopes=set()
        for sid,points in raw_hatches:
            cut=LineString(points).intersection(shape)
            pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
            for piece in pieces:
                if piece.length*scale<3:continue
                coords=list(piece.coords);lines.append(coords);sources.append(sid)
                for a,b in zip(coords,coords[1:]):
                    dx,dy=b[0]-a[0],b[1]-a[1]
                    if min(abs(dx),abs(dy))*scale>10:slopes.add(1 if dx*dy>0 else -1)
        if len(lines)>=4 and slopes=={-1,1}:
            result.append({'source_path':item['source_path'],'points':item['points'],'hatch_lines':lines,
                           'hatch_source_paths':sorted(set(sources))})
    return result


def fill_metrics(selected,expected,ins_regions):
    selected_shapes=[Polygon(item['points'])for item in selected]
    a=unary_union(selected_shapes);b=unary_union([Polygon(item['points'])for item in expected])
    ins=unary_union([Polygon(item['points'])for item in ins_regions])
    selected_ids={item['source_path']for item in selected};expected_ids={item['source_path']for item in expected}
    return {'expected_components':len(expected_ids),'selected_components':len(selected_ids),
            'missing_source_paths':sorted(expected_ids-selected_ids),'unexpected_source_paths':sorted(selected_ids-expected_ids),
            'cladding_area_recall':a.intersection(b).area/b.area if b.area else None,
            'cladding_inside_insulation_area_pdf_pt2':a.intersection(ins).area,
            'geometry_unchanged':all(item['points']==next(e['points']for e in expected if e['source_path']==item['source_path'])for item in selected if item['source_path']in expected_ids)}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=OUT/'Шаблон_v1_до_проверки.json'
    if not frozen.exists():p.write_json(frozen,copy.deepcopy(TEMPLATE))
    baseline=json.loads(frozen.read_text(encoding='utf-8'))
    pdf=p.fitz.open(p.source());page=pdf[56];drawings=page.get_drawings()
    reg=json.loads(p.REGISTER.read_text(encoding='utf-8'));scale=reg[56]['views'][0]['calibration']['mm_per_pdf_point']
    fills=[i for i,d in enumerate(drawings)if d['type']in('f','fs')and d.get('fill')]
    hatch_ids=[i for i,d in enumerate(drawings)if d['type']=='s'and p.isgray(d.get('color'),.408)]
    concrete_hatch_ids=[i for i,d in enumerate(drawings)if d['type']=='s'and p.isgray(d.get('color'),.306)]
    bays=json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8'))['bays']
    report=[]
    core=p.fitz.Rect(reg[56]['views'][0]['core_pdf_display_pt']);z=900/max(core.width,core.height)
    pix=page.get_pixmap(matrix=p.fitz.Matrix(z,z),clip=core,alpha=False)
    plan=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);pen=ImageDraw.Draw(plan)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for spec in SPECIMENS:
        crop=p.fitz.Rect(spec['crop']);clip=box(*crop)
        local=[]
        for sid in fills:
            if not crop.contains(p.displayed_rect(page,drawings[sid]['rect'])):continue
            points=geometry(page,drawings,sid)
            if points:local.append({'source_path':sid,'points':points,'fill':list(drawings[sid]['fill'])})
        dark=[item for item in local if .05<max(item['fill'])<.65]
        expected=[item for item in local if item['source_path']in spec['expected']]
        if len(expected)!=len(spec['expected']):raise RuntimeError('A reference polygon was cut by a specimen boundary')
        raw_hatches=[]
        for sid in hatch_ids:
            if p.overlaps(crop,p.displayed_rect(page,drawings[sid]['rect'])):
                raw_hatches.extend((sid,points)for points in source_lines(page,drawings,[sid],clip))
        # Source context uses all dark candidates, not the expected answer IDs.
        regions=insulation_regions(local,dark,raw_hatches,scale)
        ins_lines=[line for region in regions for line in region['hatch_lines']]
        profiles={}
        for bay in bays:
            if bay['status']!='profile_template_matched':continue
            for part in bay['parts']:
                xs=[q[0]for q in part['points_pdf_pt']];ys=[q[1]for q in part['points_pdf_pt']]
                if max(xs)<crop.x0 or min(xs)>crop.x1 or max(ys)<crop.y0 or min(ys)>crop.y1:continue
                cut=LineString(part['points_pdf_pt']).intersection(clip)
                pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
                for line in pieces:
                    if line.length>1e-7:profiles[line.normalize().wkb]=list(line.coords)
        profile_lines=list(profiles.values())
        old=match_panels(local,ins_lines,profile_lines,scale,baseline)
        selected=match_panels(local,ins_lines,profile_lines,scale,TEMPLATE)
        old_metric=fill_metrics(old,expected,regions);current=fill_metrics(selected,expected,regions)
        for metric in(old_metric,current):
            metric['cladding_inside_insulation_mm2']=metric.pop('cladding_inside_insulation_area_pdf_pt2')*scale*scale
        concrete=[item for item in local if p.isgray(item['fill'],.753)]
        concrete_lines=[item['points']for item in concrete]
        for sid in concrete_hatch_ids:
            if p.overlaps(crop,p.displayed_rect(page,drawings[sid]['rect'])):
                concrete_lines+=source_lines(page,drawings,[sid],clip)
        mono=unary_union([Polygon(item['points'])for item in concrete])
        current['cladding_inside_monolith_mm2']=unary_union([Polygon(item['points'])for item in selected]).intersection(mono).area*scale*scale
        current['insulation_hatch_inside_monolith_mm']=sum(LineString(line).intersection(mono.buffer(-1e-6)).length for line in ins_lines)*scale
        im,factor=render(page,crop,width=820)
        groups=[(concrete_lines,PURPLE),(ins_lines,AMBER),(profile_lines,CYAN),([item['points']for item in selected],CLADDING)]
        missed=[item['points']for item in expected if item['source_path']in current['missing_source_paths']]
        if missed:groups.append((missed,RED))
        colored=overlay(im,crop,factor,groups,[(item['points'],PURPLE)for item in concrete]+[(item['points'],CLADDING)for item in selected])
        canvas=Image.new('RGB',(im.width*2+60,im.height+175),'white')
        label(canvas,(20,12),spec['id']+'. '+spec['title'],27)
        label(canvas,(20,53),'Синий: облицовка. Оранжевый: утеплитель. Фиолетовый: монолит. Бирюзовый: профиль.',20)
        status=f"Облицовка: {current['selected_components']}/{current['expected_components']} частей; пропусков: {len(current['missing_source_paths'])}."
        label(canvas,(20,85),status,22,color='#9b3020'if missed else'#226c47')
        label(canvas,(20,119),'Исходник',20);label(canvas,(im.width+40,119),'Выделение',20)
        canvas.paste(im,(20,151));canvas.paste(colored,(im.width+40,151))
        im.save(OUT/f'{spec["id"]}_источник.png');colored.save(OUT/f'{spec["id"]}_выделение.png')
        filename=f'{spec["id"]}_сравнение_v{TEMPLATE["version"]}.png';canvas.save(OUT/filename)
        overlay(im,crop,factor,[([item['points']for item in selected],CLADDING)],[(item['points'],CLADDING)for item in selected]).save(OUT/f'{spec["id"]}_только_облицовка.png')
        rect=((crop.x0-core.x0)*z,(crop.y0-core.y0)*z,(crop.x1-core.x0)*z,(crop.y1-core.y0)*z)
        pen.rectangle(rect,outline='#e03732',width=2);pen.text((max(1,min(plan.width-30,rect[0])),max(1,min(plan.height-20,rect[1]))),spec['id'],fill='#d02020',font=font)
        report.append({**spec,'image':filename,'baseline_v1':old_metric,'current':current,
                       'insulation_underlay_source_paths':[item['source_path']for item in regions],
                       'insulation_hatch_source_paths':sorted({sid for region in regions for sid in region['hatch_source_paths']}),
                       'selected_cladding':selected,'source_cladding_reference':expected,
                       'insulation_regions':regions,'concrete':concrete,'concrete_lines':concrete_lines,'profile_lines':profile_lines,
                       'whole_material_type_and_thickness_confirmed':False})
        print(spec['id'],json.dumps({'v1':old_metric,'current':current},ensure_ascii=False),flush=True)
    plan.save(OUT/'Положение_примеров.png')
    # Review gallery: source geometry is translated into seven separate blocks.
    cad=p.ezdxf.new('R2018');cad.units=4;cad.appids.new('AR_FACADE_REVIEW')
    cad.styles.new('SOURCE_ARIAL',dxfattribs={'font':'arial.ttf'})
    layers={'cladding':('04_ОБЛИЦОВКА_ФАСАДА',5),'insulation':('05_УТЕПЛИТЕЛЬ',30),
            'monolith':('02_МОНОЛИТ',6),'profile':('04_ПРОФИЛЬ',4),'labels':('ПОДПИСИ',8)}
    for name,color in layers.values():cad.layers.new(name,dxfattribs={'color':color,'lineweight':0})
    for n,item in enumerate(report):
        crop=p.fitz.Rect(item['crop']);block=cad.blocks.new('FACADE_'+item['id'])
        def model(points):return [((x-crop.x0)*scale,(crop.y1-y)*scale)for x,y in points]
        for role,lines in [('insulation',[line for r in item['insulation_regions']for line in r['hatch_lines']]),
                           ('profile',item['profile_lines']),('monolith',item['concrete_lines'])]:
            for points in lines:block.add_lwpolyline(model(points),dxfattribs={'layer':layers[role][0]})
        for role,polygons in [('cladding',item['selected_cladding']),('monolith',item['concrete'])]:
            for polygon in polygons:
                hatch=block.add_hatch(dxfattribs={'layer':layers[role][0]})
                hatch.paths.add_polyline_path(model(polygon['points']),is_closed=True)
                hatch.set_xdata('AR_FACADE_REVIEW',[(1071,57),(1071,polygon['source_path']),(1000,role)])
        x,y=(n%3)*2300,-(n//3)*2300
        cad.modelspace().add_blockref(block.name,(x,y))
        cad.modelspace().add_text(item['id']+' '+item['title'],dxfattribs={
            'layer':layers['labels'][0],'style':'SOURCE_ARIAL','height':45,'insert':(x,y+crop.height*scale+90)})
    if cad.audit().errors:raise RuntimeError('Facade review CAD audit failed')
    cad.ezdxf_metadata()['STATUS']='LOCAL REVIEW SPECIMENS; translation only; not quantities'
    cad.saveas(OUT/'Фасад_проверочные_узлы.dxf')
    from pilot import convert_files
    cad_checks=convert_files({'facade_holdout':'Фасад_проверочные_узлы'},OUT)
    summary={'pdf_page':57,'source_sha256':p.digest(p.source()),'template_id':TEMPLATE['id'],'template_version':TEMPLATE['version'],
             'baseline_template_sha256':p.digest(frozen),'active_template_sha256':p.digest(p.ROOT/'90_Пайплайн/templates/opaque-facade-cladding-v1.json'),
             'specimens':len(report),'expected_source_polygons':sum(len(s['expected'])for s in SPECIMENS),
             'v1_missing_components':sum(len(s['baseline_v1']['missing_source_paths'])for s in report),
             'current_missing_components':sum(len(s['current']['missing_source_paths'])for s in report),
             'current_unexpected_components':sum(len(s['current']['unexpected_source_paths'])for s in report),
             'additional_checks_after_rule_freeze':[s['id']for s in SPECIMENS if s.get('stage')=='additional_check_after_v2_rule_freeze'],
             'development_examples_reused_for_confirmation':True,
             'cladding_inside_insulation_mm2':sum(s['current']['cladding_inside_insulation_mm2']for s in report),
             'cladding_inside_monolith_mm2':sum(s['current']['cladding_inside_monolith_mm2']for s in report),
             'insulation_hatch_inside_monolith_mm':sum(s['current']['insulation_hatch_inside_monolith_mm']for s in report),
             'source_geometry_preserved':all(s['current']['geometry_unchanged']for s in report),'cad_roundtrip_checks':cad_checks,
             'reference_method':'Selected source polygons reviewed visually by Codex; needs user acceptance; not independent engineering signoff',
             'cross_project_validated':False,'engineer_signoff':False,'quantity_release_allowed':False}
    p.write_json(OUT/'Проверка_фасада.json',{'summary':summary,'specimens':report})
    text='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Проверка облицовки на других узлах</title><style>body{font:18px Arial;color:#173449;background:#eff3f7;margin:0}header,main{padding:24px 4vw}header{background:#173449;color:white}h1{font-size:28px}h2{font-size:23px}p{line-height:1.5}article{background:white;padding:22px;margin:24px 0;border-radius:8px}img{max-width:100%;height:auto}a{color:#075ba5}header a{color:#ceebff}.note{padding:16px;background:#fff0d5}nav{display:flex;gap:20px;flex-wrap:wrap}</style><header><h1>Облицовка фасада: другие углы и примыкания</h1><p>Пилот: PDF 57, лист 9. Семь узлов за пределами исходного У1. П4 добавлен после фиксации уточненного правила.</p><nav><a href="../Ревью_стен/Крупные_примеры.html#У1">Исходный У1</a><a href="Проверка_фасада.json">Данные проверки</a><a href="Положение_примеров.png">Положение на плане</a><a href="Фасад_проверочные_узлы.dwg">Узлы DWG</a></nav></header><main><p class="note">STATUS</p>CARDS<p>Проверены выбранные примеры этого плана. Назначение и толщина материалов требуют связи с типами конструкций; выпуск объемов не разрешен.</p></main></html>'''
    rows=[]
    for item in report:
        current=item['current'];old=item['baseline_v1'];id=item['id']
        rows.append(f'<article id="{id}"><h2>{id}. {item["title"]}</h2><p>Исходных частей облицовки: {current["expected_components"]}; выделено: {current["selected_components"]}. Пропусков: {len(current["missing_source_paths"])}. В исходной версии v1 пропущено: {len(old["missing_source_paths"])}.</p><nav><a href="{id}_источник.png">Исходник крупно</a><a href="{id}_выделение.png">Выделение крупно</a><a href="{id}_только_облицовка.png">Только облицовка</a></nav><a href="{item["image"]}"><img src="{item["image"]}" alt="{id}: исходник и выделение"></a></article>')
    status=(f'Версия v1: пропущено {summary["v1_missing_components"]} частей. Текущая версия v{TEMPLATE["version"]}: пропущено {summary["current_missing_components"]}, лишних {summary["current_unexpected_components"]}. Синий — облицовка; оранжевый — утеплитель. Красный контур, если есть, обозначает пропущенный образец.')
    from image_viewer import write_report
    write_report(OUT/'Проверка_других_узлов.html',text.replace('STATUS',status).replace('CARDS',''.join(rows)))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
