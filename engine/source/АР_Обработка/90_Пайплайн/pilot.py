"""One-plan acceptance workbench: exact door subpaths and wall-layer evidence."""
from __future__ import annotations
import collections
import base64
import gzip
import html
import json
import math
from pathlib import Path
import shutil
import subprocess
import pipeline as p
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import door_detector as dd
from verify_dwg import canonical_line,geometry_counter

OUT=p.ROOT/'Пилот_Лист_9'
DOOR_LAYER='03_ДВЕРИ_ПОЛОТНА_И_ДУГИ'
JOINT_LAYER='QA_ПРИМЫКАНИЯ_ДВЕРЕЙ'


def element_signature(entity):
    if entity.dxftype()=='LINE':
        return canonical_line([entity.dxf.start,entity.dxf.end])
    if entity.dxftype()=='LWPOLYLINE':
        return canonical_line(list(entity.get_points('xy')),entity.closed)
    return None


def wall_bands(page,drawings,core,scale,door_sources):
    segments={}
    for source_id,d in enumerate(drawings):
        if not p.isgray(d.get('color'),0) or not .27<=(d.get('width') or 0)<=1.0:
            continue
        for part_index,path in enumerate(p.path_parts(page,d,scale,(0,0))):
            if (source_id,part_index) in door_sources:
                continue
            points=[(v.x,v.y) for v in path.flattening(distance=.2,segments=3)]
            for a,b in zip(points,points[1:]):
                if math.dist(a,b)<1500:
                    continue
                native=[(x/scale,-y/scale) for x,y in (a,b)]
                if not all(core.contains(p.fitz.Point(*point)) for point in native):
                    continue
                middle=((native[0][0]+native[1][0])/2,(native[0][1]+native[1][1])/2)
                if min(middle[0]-core.x0,core.x1-middle[0],middle[1]-core.y0,core.y1-middle[1])*scale<300:
                    continue
                if abs(a[1]-b[1])<.15:
                    axis,normal,lo,hi='x',(a[1]+b[1])/2,min(a[0],b[0]),max(a[0],b[0])
                elif abs(a[0]-b[0])<.15:
                    axis,normal,lo,hi='y',(a[0]+b[0])/2,min(a[1],b[1]),max(a[1],b[1])
                else:
                    continue
                key=(axis,round(normal,1),round(lo,1),round(hi,1))
                segments.setdefault(key,dict(axis=axis,normal=normal,lo=lo,hi=hi,source=[source_id,part_index]))
    result=[]
    for axis in ('x','y'):
        lines=sorted((s for s in segments.values() if s['axis']==axis),key=lambda s:s['normal'])
        for index,a in enumerate(lines):
            for b in lines[index+1:]:
                gap=b['normal']-a['normal']
                if gap>40:
                    break
                overlap=min(a['hi'],b['hi'])-max(a['lo'],b['lo'])
                if gap<4 or overlap<1200:
                    continue
                result.append(dict(axis=axis,boundary_sources=[a['source'],b['source']],thickness_mm=gap,
                                   length_mm=overlap,normal_coordinates_mm=[a['normal'],b['normal']],
                                   overlap_interval_mm=[max(a['lo'],b['lo']),min(a['hi'],b['hi'])],
                                   material='not_identified',status='thin_parallel_boundaries_not_proof_of_plaster'))
    return result


def images_and_catalog(page,doors,elements,scale,record,summary):
    images=OUT/'Двери_по_одной'
    images.mkdir(exist_ok=True)
    lookup={e.key:e for e in elements}
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    cards=[]
    contact=[]
    by_id={door['id']:door for door in doors}
    for door in doors:
        own_keys={tuple(component['source']) for component in door['components']}
        visible=[door]+[by_id[n] for n in door.get('partner_leaf_ids',[])]
        parts=[lookup[tuple(component['source'])] for item in visible for component in item['components']]
        if not parts:
            parts=[lookup[tuple(door['arc_source'])]]
        points=[(x/scale,-y/scale) for element in parts for x,y in element.points]
        crop=p.fitz.Rect(min(x for x,y in points)-3,min(y for x,y in points)-3,max(x for x,y in points)+3,max(y for x,y in points)+3)
        factor=min(30,420/max(crop.width,crop.height))
        pix=page.get_pixmap(matrix=p.fitz.Matrix(factor,factor),clip=crop,alpha=False)
        original=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        over=original.copy()
        pen=ImageDraw.Draw(over)
        for element in parts:
            coords=[((x/scale-crop.x0)*factor,(-y/scale-crop.y0)*factor) for x,y in element.points]
            pen.line(coords,fill=(0,155,45) if element.key in own_keys else (0,120,210),width=3)
        original.save(images/f"{door['id']}_источник.png")
        over.save(images/f"{door['id']}_выделение.png")
        door['review_images']={'source':str((images/f"{door['id']}_источник.png").relative_to(OUT)),
                               'overlay':str((images/f"{door['id']}_выделение.png").relative_to(OUT))}
        copy=over.copy()
        copy.thumbnail((480,345))
        contact.append((door,copy))
        source='data:image/png;base64,'+base64.b64encode((images/f"{door['id']}_источник.png").read_bytes()).decode('ascii')
        overlay='data:image/png;base64,'+base64.b64encode((images/f"{door['id']}_выделение.png").read_bytes()).decode('ascii')
        pair_text=('Двупольная дверь: '+', '.join(door['partner_leaf_ids']+[door['id']])) if door.get('partner_leaf_ids') else 'Однопольная дверь'
        cards.append(f'<article id="{door["id"]}"><h2>{door["id"]}</h2><p><b>{pair_text}</b></p><img loading="eager" src="{overlay}" data-source="{source}" data-overlay="{overlay}" alt="Исходник и выделение {door["id"]}"><p>Зеленым — эта створка; синим — вторая створка той же двери, если есть.</p><small>Радиус {door["radius_mm"]:.1f} мм. Коробка и примыкание проверяются отдельно.</small></article>')
    for start in range(0,len(contact),12):
        canvas=Image.new('RGB',(1500,1600),'#edf0f2')
        pen=ImageDraw.Draw(canvas)
        for n,(door,im) in enumerate(contact[start:start+12]):
            x,y=(n%3)*500,(n//3)*400
            canvas.paste(im,(x+(500-im.width)//2,y+35))
            pen.text((x+12,y+8),f"{door['id']} / {len(door['components'])} частей",font=font,fill='#152531')
        canvas.save(OUT/f'Двери_обзор_{start//12+1:02}.jpg',quality=92)
    page_copy=OUT/'Лист_9_исходный.pdf'
    if not page_copy.exists():
        shutil.copy2(p.ROOT/record['paths']['pdf'],page_copy)
    rendered='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Пилот: двери листа 9</title><style>body{font:16px Arial;margin:24px;background:#f1f4f6;color:#172c3b}h1{font-size:28px}p{line-height:1.5}#cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}article{background:white;padding:16px;border-radius:8px}h2{font-size:17px}img{width:100%;height:350px;object-fit:contain}small{line-height:1.5;display:block}a{color:#075ba9}header{max-width:1000px}label{display:block;padding:16px 0;font-weight:bold}</style><header><h1>Один план: проверка дверных полотен и дуг</h1><p>Корпус 8, секции 1–2, 2-й этаж. PDF 57, лист 9.</p><p>65 дуг сопоставлены с контурами полотен. Это число створок на рисунке; число дверных проемов отдельно не подтверждено. Зеленым показаны только выбранные части. Коробки, ручки и примыкания пока не включены в подтвержденный состав двери.</p><p><a href="План_пилот.dwg">План DWG</a> · <a href="План_пилот.dxf">План DXF</a> · <a href="Двери_полотна_дуги.dwg">Двери DWG</a> · <a href="Двери_полотна_дуги.dxf">Двери DXF</a> · <a href="Лист_9_исходный.pdf">Исходный лист</a> · <a href="Проверка.json">Проверки и ограничения</a></p><label><input type="checkbox" id="overlay" checked> Показывать выделенные компоненты</label></header><main id="cards">CARDS</main><script>document.getElementById('overlay').addEventListener('change',event=>{for(const image of document.querySelectorAll('article img'))image.src=event.target.checked?image.dataset.overlay:image.dataset.source;});</script></html>'''
    rendered=rendered.replace('65 дуг сопоставлены с контурами полотен.',f"{len(doors)} створок сгруппированы в {summary['door_openings']} дверных проемов; двупольных — {summary['double_leaf_openings']}.")
    rendered=rendered.replace('Это число створок на рисунке; число дверных проемов отдельно не подтверждено.','Группировка выполнена по геометрии; инженерная приемка не завершена.')
    rendered=rendered.replace('Зеленым показаны только выбранные части.','Зеленым показана текущая створка, синим — парная. Изображения встроены в эту страницу.')
    rendered=rendered.replace('<main id="cards">','<p><a href="#DOOR_LEAF_045">Перейти к 045</a> · <a href="#DOOR_LEAF_065">Перейти к 065</a></p><main id="cards">')
    from image_viewer import write_report
    write_report(OUT/'Проверка_дверей.html',rendered.replace('CARDS','\n'.join(cards)))


def convert_files(names=None,out_dir=None):
    destination=Path(out_dir) if out_dir is not None else OUT
    incoming,outgoing,reopened=destination/'_проверка_CAD'/'in',destination/'_проверка_CAD'/'out',destination/'_проверка_CAD'/'roundtrip'
    for path in (incoming,outgoing,reopened):
        path.mkdir(parents=True,exist_ok=True)
    names=names or {'pilot_plan':'План_пилот','pilot_doors':'Двери_полотна_дуги'}
    for stem,name in names.items():
        shutil.copy2(destination/(name+'.dxf'),incoming/(stem+'.dxf'))
    converter='C:/Program Files/ODA/ODAFileConverter 27.1.0/ODAFileConverter.exe'
    startup=subprocess.STARTUPINFO()
    startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow=0
    for first,second,format,pattern in [(incoming,outgoing,'DWG','*.dxf'),(outgoing,reopened,'DXF','*.dwg')]:
        completed=subprocess.run([converter,str(first),str(second),'ACAD2018',format,'0','1',pattern],
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,startupinfo=startup,
                                 creationflags=subprocess.CREATE_NO_WINDOW,timeout=180)
        if completed.returncode:
            raise RuntimeError('Local CAD format conversion failed')
    checks=[]
    for stem,name in names.items():
        shutil.copy2(outgoing/(stem+'.dwg'),destination/(name+'.dwg'))
        original,again=p.ezdxf.readfile(incoming/(stem+'.dxf')),p.ezdxf.readfile(reopened/(stem+'.dxf'))
        audit=again.audit()
        check={'file':name,'geometry_and_layers_preserved':geometry_counter(original)==geometry_counter(again),
               'units_preserved':original.units==again.units,'audit_errors':len(audit.errors)}
        if not check['geometry_and_layers_preserved'] or not check['units_preserved'] or audit.errors:
            raise RuntimeError(f'CAD roundtrip failed: {check}')
        checks.append(check)
    return checks


def main():
    OUT.mkdir(exist_ok=True)
    records=json.loads(p.REGISTER.read_text(encoding='utf-8'))
    record=records[56]
    view=record['views'][0]
    source=p.fitz.open(p.source())
    page=source[56]
    drawings=page.get_drawings()
    scale=view['calibration']['mm_per_pdf_point']
    if not scale:
        raise RuntimeError('Pilot scale must be established before geometric recognition')
    crop=p.fitz.Rect(view['crop_pdf_display_pt'])
    origin=(crop.x0,crop.y1)
    elements=dd.extract_elements(page,drawings,crop,scale)
    lookup={e.key:e for e in elements}
    doors=dd.detect(elements)
    openings=dd.group_openings(doors)
    cad=p.ezdxf.readfile(p.ROOT/view['paths']['dxf'])
    before=geometry_counter(cad,ignore_layers=True)
    for name,color in [(DOOR_LAYER,3),(JOINT_LAYER,30)]:
        if name not in cad.layers:
            cad.layers.new(name,dxfattribs={'color':color,'lineweight':0})
    if 'AR_PDF_ID' not in cad.appids:
        cad.appids.new('AR_PDF_ID')
    old_handles={e.dxf.handle for e in cad.modelspace() if e.dxf.layer==p.LAYERS['doors'][0]}
    for handle in old_handles:
        cad.entitydb[handle].dxf.layer=JOINT_LAYER
    with gzip.open(p.ROOT/view['paths']['folder']/'Связь_с_PDF.json.gz','rt',encoding='utf-8') as stream:
        mapping=json.load(stream)
    path_mapping={item['pdf_path']:item for item in mapping['paths']}
    selected={}
    matched_entities={}
    failures=[]
    for door in doors:
        entities=[]
        for component in door['components']:
            key=tuple(component['source'])
            element=lookup[key]
            model_points=[(x-origin[0]*scale,y+origin[1]*scale) for x,y in element.points]
            signature=canonical_line(model_points,element.closed)
            choices=[cad.entitydb[h] for h in path_mapping[element.source_path]['handles']
                     if element_signature(cad.entitydb[h])==signature]
            if len(choices)!=1:
                failures.append({'door':door['id'],'source':list(key),'matching_entities':len(choices)})
                continue
            entity=choices[0]
            if entity.dxf.handle in selected:
                failures.append({'door':door['id'],'source':list(key),'error':'component assigned twice'})
                continue
            entity.dxf.layer=DOOR_LAYER
            entity.set_xdata('AR_PDF_ID',[(1000,door['id']),(1071,57),(1071,key[0]),(1071,key[1]),(1000,component['role'])])
            selected[entity.dxf.handle]={'door_id':door['id'],'pdf_path':key[0],'part':key[1],'role':component['role']}
            entities.append(entity)
        if entities:
            cad.groups.new(name=door['id'],description='Geometrically matched leaf and swing arc; jambs excluded').extend(entities)
        matched_entities[door['id']]=entities
    for opening in openings:
        if opening['kind']=='double_leaf':
            cad.groups.new(name=opening['id'],description='Double-leaf opening, both leaf IDs retained').extend(
                [entity for leaf_id in opening['leaf_ids'] for entity in matched_entities[leaf_id]])
    if failures or any(len(matched_entities[d['id']])!=len(d['components']) for d in doors):
        p.write_json(OUT/'Ошибки_сопоставления.json',failures)
        raise RuntimeError('Door component-to-DXF mapping is incomplete')
    if geometry_counter(cad,ignore_layers=True)!=before:
        raise RuntimeError('Layer correction changed source geometry')
    cad.ezdxf_metadata()['PILOT_STATUS']='Leaf/arc components geometrically matched; jamb and finish review pending'
    audit=cad.audit()
    if audit.errors:
        raise RuntimeError('Corrected plan DXF audit failed')
    cad.saveas(OUT/'План_пилот.dxf')
    baseline=OUT/'_проверка_CAD'/'План_после_дверей.dxf'
    baseline.parent.mkdir(exist_ok=True)
    shutil.copy2(OUT/'План_пилот.dxf',baseline)
    extracted=p.ezdxf.new('R2018')
    extracted.units=4
    extracted.layers.new(DOOR_LAYER,dxfattribs={'color':3,'lineweight':0})
    extracted.appids.new('AR_PDF_ID')
    for door in doors:
        center=(door['center_mm'][0]-origin[0]*scale,door['center_mm'][1]+origin[1]*scale,0)
        block=extracted.blocks.new(door['id'],base_point=center)
        for entity in matched_entities[door['id']]:
            if entity.dxftype()=='LINE':
                copy=block.add_line(entity.dxf.start,entity.dxf.end,dxfattribs={'layer':DOOR_LAYER})
            else:
                copy=block.add_lwpolyline(entity.get_points('xy'),close=entity.closed,dxfattribs={'layer':DOOR_LAYER})
            copy.set_xdata('AR_PDF_ID',entity.get_xdata('AR_PDF_ID'))
    by_id={d['id']:d for d in doors}
    for opening in openings:
        block=extracted.blocks.new(opening['id'])
        for leaf_id in opening['leaf_ids']:
            door=by_id[leaf_id]
            center=(door['center_mm'][0]-origin[0]*scale,door['center_mm'][1]+origin[1]*scale,0)
            reference=block.add_blockref(leaf_id,center,dxfattribs={'layer':DOOR_LAYER})
            reference.set_xdata('AR_PDF_ID',[(1000,leaf_id),(1071,57)])
        reference=extracted.modelspace().add_blockref(opening['id'],(0,0),dxfattribs={'layer':DOOR_LAYER})
        reference.set_xdata('AR_PDF_ID',[(1000,opening['id']),(1071,57)])
    if extracted.audit().errors:
        raise RuntimeError('Extracted door DXF audit failed')
    extracted.saveas(OUT/'Двери_полотна_дуги.dxf')
    door_sources={tuple(c['source']) for d in doors for c in d['components']}
    bands=wall_bands(page,drawings,p.fitz.Rect(view['core_pdf_display_pt']),scale,door_sources)
    legend=page.get_text()
    legend=legend[legend.find('- Монолитные'):legend.find('Условные обозначения:')]
    evidence={'plan_legend':legend,'source_plan_pdf_page':57,'wall_types_pdf_page':51,
              'finish_10mm_confirmed_for_this_plan':False,
              'new_finish_geometry_added':False,'thin_parallel_bands':bands,
              'interpretation':'Геометрия тонкой полосы не подтверждает штукатурку. Нужна связь с типом стены и описанием отделки.'}
    p.write_json(OUT/'Стены_состав_и_тонкие_полосы.json',evidence)
    p.write_json(OUT/'Связь_дверей_с_PDF.json',{'source_sha256':record['source_sha256'],'pdf_page':57,'origin_pdf_pt':origin,
                                               'mm_per_pdf_point':scale,'components_by_dxf_handle':selected})
    pdf=p.fitz.open(p.ROOT/record['paths']['pdf'])
    a,b=page.get_pixmap(matrix=p.fitz.Matrix(.5,.5),alpha=False),pdf[0].get_pixmap(matrix=p.fitz.Matrix(.5,.5),alpha=False)
    pixel_equal=a.width==b.width and a.height==b.height and a.samples==b.samples
    summary={'scope':'one_plan_only','pdf_page':57,'printed_sheet':'9','source_sha256':record['source_sha256'],
             'network_source_sha256_verified':True,'batch_paused':True,'source_pdf_render_identical':pixel_equal,
             'arc_candidates':len(doors),'arc_and_leaf_matches':sum(d['leaf_source'] is not None for d in doors),
             'door_openings':len(openings),'double_leaf_openings':sum(o['kind']=='double_leaf' for o in openings),
             'selected_source_components':len(selected),'bbox_only_parts_moved_to_joint_review':len(old_handles-set(selected)),
             'all_source_geometry_preserved':True,'dxf_audit_errors':len(audit.errors),
             'calibration':view['calibration'],'thin_parallel_band_candidates':len(bands),
             'plaster_10mm_confirmed':False,'new_plaster_added':False,'quantity_release_allowed':False,
             'source_height_conflict':record.get('source_title_caption_conflict'),
             'remaining_work':['Инженерная проверка коробок и фурнитуры.',
                               'Инженерная приемка геометрически сгруппированных дверных проемов.',
                               'Связать тонкие слои и штриховки с типами стен и отделочной документацией.']}
    images_and_catalog(page,doors,elements,scale,record,summary)
    p.write_json(OUT/'Двери_геометрия.json',doors)
    p.write_json(OUT/'Дверные_проемы.json',openings)
    summary['cad_roundtrip_checks']=convert_files()
    p.write_json(OUT/'Проверка.json',summary)
    text=['ПИЛОТ: ОДИН ЧЕРТЕЖ','Корпус 8, секции 1–2, 2-й этаж. PDF 57, лист 9.',
          f"Дуг: {len(doors)}; дуг с геометрически подтвержденным контуром полотна: {summary['arc_and_leaf_matches']}.",
          f"В дверной слой включено {len(selected)} исходных компонентов.",
          f"В отдельную очередь проверки примыканий перенесено {summary['bbox_only_parts_moved_to_joint_review']} соседних компонентов из прежнего отбора по рамке.",
          f"Створки сгруппированы в {len(openings)} кандидата дверных проемов, включая {summary['double_leaf_openings']} двупольных. Состав коробок требует приемки.",
          f"Кандидатов тонких полос внутри стен: {len(bands)}. Материал не подтвержден.",
          'Штукатурка 10 мм не добавлялась. Исходные слои стен не объединялись.',
          'Выпуск строительных объемов заблокирован до проверки состава объектов.',
          'Откройте Проверка_дверей.html для сопоставления с PDF.']
    (OUT/'Результат.txt').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='calibration'},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
