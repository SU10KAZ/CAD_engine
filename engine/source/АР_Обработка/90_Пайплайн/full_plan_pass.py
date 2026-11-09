"""Review artifacts and CAD for the full pilot plan; original geometry retained."""
from __future__ import annotations
import argparse
import collections
import gzip
import html
import json
import math
import shutil
from pathlib import Path
import pipeline as p
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import shape,Polygon,LineString,box,mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from plan_layers import OUT,polygon_parts,analyze
from catalog_review import fingerprint
from verify_dwg import geometry_counter,canonical_line
from report_layout import artifact_path,organize_report,COMPACT_REPORT,COMPACT_REPORTS

FONT='C:/Windows/Fonts/arial.ttf'
STYLES={
 'cladding':('Облицовка фасада',(25,115,225),'04_ОБЛИЦОВКА_ФАСАДА',5),
 'insulation':('Утеплитель',(220,125,0),'05_УТЕПЛИТЕЛЬ',30),
 'profiles':('Фасадный профиль',(0,150,150),'04_ПРОФИЛИ_ФАСАДА',4),
 'masonry':('Кладка и перегородки',(35,150,65),'01_КЛАДКА_И_ПЕРЕГОРОДКИ',3),
 'monolith':('Монолит',(155,45,190),'02_МОНОЛИТ',6),
 'doors':('Двери: полотна и дуги',(220,35,35),'03_ДВЕРИ_ПОЛОТНА_И_ДУГИ',1),
 'walls':('Контуры стен',(35,65,85),'01_КОНТУРЫ_СТЕН',7),
 'screens':('Ламели технических ниш',(105,105,120),'08_ЛАМЕЛИ_ТЕХНИШ',8),
 'plaster':('Штукатурка 20 мм: существующая',(205,40,115),'06_ШТУКАТУРКА_20_СУЩЕСТВУЮЩАЯ',200),
 'boards':('C112: обшивки ГКЛВ',(45,95,210),'07_C112_ОБШИВКИ_ГКЛВ',150),
 'frame_zone':('C112: каркасная зона 50 мм',(195,155,0),'07_C112_КАРКАСНАЯ_ЗОНА_50',50),
 'qa':('Спорные участки для проверки',(235,0,150),'QA_МАРКЕРЫ_НЕ_УЧИТЫВАТЬ',210),
}


def load():
    with gzip.open(artifact_path(OUT,'Геометрия_и_происхождение.json.gz'),'rt',encoding='utf-8')as stream:return json.load(stream)


class Scene:
    def __init__(self,data):
        self.data=data;self.layers={key:{'polygons':[],'lines':[]}for key in STYLES}
        for key in('insulation','masonry','monolith'):
            union=unary_union([shape(item['geometry'])for item in data[key]])
            self.layers[key]['polygons']=polygon_parts(union)
            if key!='monolith':
                lines=[LineString(line['points'])for item in data[key]for line in item['hatch_lines']]
                self.layers[key]['lines']=self.unique_lines(lines)
        self.layers['cladding']['polygons']=[Polygon(item['points'])for item in data['cladding']]
        if 'plaster' in self.layers:
            self.layers['plaster']['polygons']=polygon_parts(unary_union([shape(item['geometry'])for item in data.get('plaster',[])]))
            self.layers['plaster']['lines']=self.unique_lines([LineString(item['points'])for item in data.get('plaster',[])])
        self.layers['boards']['polygons']=[shape(item['geometry'])for item in data.get('compound_boards',[])]
        self.layers['frame_zone']['polygons']=[shape(item['geometry'])for item in data.get('compound_core',[])]
        self.layers['frame_zone']['lines']=self.unique_lines([LineString(line['points'])for item in data.get('compound_core',[])for line in item['hatch_lines']])
        for key,input_key in [('profiles','profiles'),('doors','door_lines'),('walls','wall_contours'),('screens','screens')]:
            self.layers[key]['lines']=self.unique_lines([LineString(item['points'])for item in data[input_key]])
        self.layers['qa']['polygons']=[shape(item['geometry'])for item in data['masonry_underlays_requiring_review']]
        self.layers['qa']['lines']=self.unique_lines([LineString(item['points'])for item in data['thin_contours']]+
            [LineString(points)for points in data['unresolved_hatches']]+[LineString(item['points'])for item in data['shared']])
        for layer in self.layers.values():
            layer['polygon_tree']=STRtree(layer['polygons']);layer['line_tree']=STRtree(layer['lines'])

    @staticmethod
    def unique_lines(lines):
        # Source line duplicates are display/CAD duplicates, not separate quantities.
        seen={}
        for line in lines:
            if not line.is_empty and line.length>1e-8:seen[line.normalize().wkb]=line
        return list(seen.values())

    def paint(self,key,crop,size,factor):
        color=STYLES[key][1];layer=self.layers[key];region=box(*crop)
        output=Image.new('RGBA',size);pen=ImageDraw.Draw(output)
        def coords(points):return [((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in points]
        for index in layer['polygon_tree'].query(region):
            for polygon in polygon_parts(layer['polygons'][int(index)].intersection(region)):
                pen.polygon(coords(polygon.exterior.coords),fill=(*color,95))
                for ring in polygon.interiors:pen.polygon(coords(ring.coords),fill=(0,0,0,0))
                pen.line(coords(polygon.exterior.coords),fill=(*color,255),width=2)
                for ring in polygon.interiors:pen.line(coords(ring.coords),fill=(*color,255),width=2)
        for index in layer['line_tree'].query(region):
            line=layer['lines'][int(index)];points=coords(line.coords)
            pen.line(points,fill=(*color,240),width=3 if key=='qa'else 2)
        return output

    def overlays(self,crop,size,factor,keys=None):
        result=Image.new('RGBA',size)
        for key in keys or STYLES:result=Image.alpha_composite(result,self.paint(key,crop,size,factor))
        return result


def source_image(page,crop,width):
    zoom=width/crop.width;pix=page.get_pixmap(matrix=p.fitz.Matrix(zoom,zoom),clip=crop,alpha=False)
    # Use the renderer's integer pixel origin for exact raster/vector alignment.
    crop.x0=pix.x/zoom;crop.y0=pix.y/zoom
    crop.x1=(pix.x+pix.width)/zoom;crop.y1=(pix.y+pix.height)/zoom
    return Image.frombytes('RGB',(pix.width,pix.height),pix.samples),zoom


def legend():
    image=Image.new('RGB',(1600,54*((len(STYLES)+2)//3)+3),'white');pen=ImageDraw.Draw(image)
    font=ImageFont.truetype(FONT,20)
    for n,(key,(name,color,layer,aci))in enumerate(STYLES.items()):
        x,y=(n%3)*530,(n//3)*54+6
        pen.rectangle((x+10,y+5,x+32,y+27),fill=color);pen.text((x+44,y+3),name,font=font,fill='#173449')
    return image


def node_specs(data):
    result=[
      {'id':'К01','title':'Фасад: угловое примыкание и облицовка','crop':[269.6,162.9,283.4,175.9],
       'check':'Обе полосы облицовки, профиль через утеплитель и граница монолита.'},
      {'id':'К02','title':'Фасад: короткая вставка и два стыка','crop':[312,161.8,330,176],
       'check':'Короткая вставка 250 мм должна оставаться в облицовке.'},
      {'id':'К03','title':'Нижний угол фасада','crop':[500.3,982.5,514.8,998.3],
       'check':'Переход утеплителя и облицовки через угол, без включения монолита.'},
      {'id':'К04','title':'Короткая вставка правого фасада','crop':[504.5,472.5,515.6,490],
       'check':'Вставка 180 мм и профили примыкания.'},
      {'id':'К07','title':'Шахты, тамбур и дополнительный контур около 20 мм','crop':[350,780,398,815],
       'check':'Кладка 100 мм, монолит, двери и тонкий контур. Не назначать штукатурку по зазору.'},
      {'id':'К08','title':'Санузел: полоса 50 мм с неопределенным составом','crop':[434,525,454,558],
       'check':'Розовая полоса и ее тонкие обрамления требуют определения материала. Не считать утеплителем или штукатуркой автоматически.'},
      {'id':'К09','title':'Примыкание кладки 200 мм и перегородок','crop':[366,211,402,239],
       'check':'Границы кладки, проемы, разворот стены и примыкания приборов.'},
      {'id':'К10','title':'Техническая ниша: внутреннее утепление и монолит','crop':[270,379,306,447],
       'check':'Перекрестная штриховка вокруг ниши должна быть в утеплителе; прилегающая кладка — отдельно.'},
      {'id':'К11','title':'Перегородки санузла, дверь и примыкание кладки','crop':[400,203,450,240],
       'check':'Полотна и дуги без стен; границы перегородок и скрытые тонкие полосы.'},
      {'id':'К12','title':'Лестница, шахты и монолит второй секции','crop':[289,760,385,809],
       'check':'Монолит, кладка, внутреннее утепление и дверные примыкания. Отделка МОП не добавляется.'},
    ]
    for opening,id in zip([o for o in data['openings']if o['kind']=='double_leaf'],('К05','К06')):
        lines=[line['points']for line in data['door_lines']if line['opening_id']==opening['id']]
        points=[point for line in lines for point in line]
        result.append({'id':id,'title':'Двупольная дверь '+', '.join(opening['leaf_ids']),
            'crop':[min(x for x,y in points)-9,min(y for x,y in points)-9,max(x for x,y in points)+9,max(y for x,y in points)+9],
            'check':'Две створки одного проема. Коробка, ручки и стеновые примыкания пока требуют отдельной приемки.'})
    wide=[door for door in data['doors']if door['template_id']=='door-wide-opening-v1']
    for door,id in zip(wide,('К13','К14')):
        points=[point for line in data['door_lines']if line['door_id']==door['id']for point in line['points']]
        result.append({'id':id,'title':'Дверь у лестницы: открывание около 170° · '+door['id'],
            'crop':[min(x for x,y in points)-4,min(y for x,y in points)-4,max(x for x,y in points)+4,max(y for x,y in points)+4],
            'check':'Дополнительный шаблон: круговая дуга 170°, две стороны полотна и замкнутый торец. Стеновые линии и соседняя фурнитура отдельно.'})
    if data['summary'].get('analysis_version') in ('pdf-finish-engine-v2','pdf-architecture-v1'):
        for item in result:
            if item['id']=='К08':item.update(title='C112-100: четыре обшивки и каркасная зона 50 мм',
                check='Все пять полос извлечены из PDF. Соседняя перегородка 80 мм отдельно; заполнение каркаса не назначено.')
            if item['id']=='К07':item['check']='Начерченная штукатурка 20 мм отделена от кладки, монолита и дверей. Состав смеси и объем работ не подтверждены.'
        result.extend([
          {'id':'К15','title':'Профиль лифта исключен из штукатурки','crop':[346,405,357,414],
           'check':'Парный профиль распознан в контексте надписи лифта. Он сохранен в исходнике и исключен из отделки.'},
          {'id':'К16','title':'Ось с зазором 15 мм исключена из отделки','crop':[423,376,444,384],
           'check':'Проверена общая последовательность длинных и коротких штрихов по PDF.'},
          {'id':'К17','title':'Рамка номера помещения исключена из отделки','crop':[339.5,248.5,348,261.5],
           'check':'Замкнутая рамка с идентификатором помещения не становится строительным слоем.'}])
    if data.get('door_assemblies'):
        for item in result:
            if item['id']in('К01','К03'):
                item['check']='Профиль, непосредственно примыкающий к облицовке, показан как кандидат фасадной подсистемы. Точный тип требует подтверждения; автоматически витражным он не считается.'
            if item['id']=='К10':
                item['check']='Ламели и их подсистема отдельно от оконных профилей. В полосе ламелей дверных частей нет. Дверь EIS30 в соседней стене сохраняется отдельным дверным блоком.'
            if item['id']in('К05','К06'):
                item['check']='Один двупольный дверной блок: проём, коробка и две створки. Отделка откоса загибается до ближней грани коробки со стороны помещения; свободная ширина проёма отделкой не закрывается.'
            if item['id']=='К12':
                item['check']='Основания и дверные блоки. Отделочные поверхности МОП показаны в QA-слоях только для зон без утечки в квартиры.'
        result.extend(data.get('construction_nodes',[]))
    if data['summary'].get('processing_mode')=='architecture':
        for item in result:
            if item['id']=='К04':
                item.update(title='Фасад: глухое заполнение или облицовка — проверить',
                    check='По замечанию пользователя элементы в этом фрагменте вынесены из слоя облицовки в отдельный слой кандидатов: глухое заполнение / облицовка. Геометрия сохранена; тип и состав не утверждены.')
            if item['id']=='К10':
                item['check']='Фиолетовые штрихи — ламели. Золотистый контур и штриховка — утеплитель. Коричневые штрихи — кандидаты креплений/подсистемы. Каждый слой можно включить отдельно. Оранжевых путей отделки здесь нет; соседняя дверь EIS30 сохранена.'
            if item['id'] in ('К05','К06','К07','К12','К13','К14'):
                item['check']='Проверить границы оснований и дверной блок: строительный проём, коробка и все полотна. Отделка приостановлена.'
            if item['id'] in ('К15','К16','К17'):
                item['check']='Профили лифта, оси и рамки марок сохраняются в исходнике. Эти линии не назначены материалом стены. Проверка отделки приостановлена.'
        result.extend(data.get('architecture_nodes',[]))
    return sorted(result,key=lambda item:item['id'])


def make_images(data,scene,page):
    (OUT/'01_Общий_вид').mkdir(exist_ok=True);(OUT/'02_Слои').mkdir(exist_ok=True);(OUT/'03_Сложные_узлы').mkdir(exist_ok=True)
    crop=p.fitz.Rect(data['summary']['crop_pdf_display_pt']);source,zoom=source_image(page,crop,2000);size=source.size
    source.save(OUT/'01_Общий_вид/Исходный_план.png')
    preview_size=(1000,round(source.height*1000/source.width))
    source.resize(preview_size,Image.Resampling.LANCZOS).save(OUT/'01_Общий_вид/Исходник_превью.png')
    legend().save(artifact_path(OUT,'Легенда.png'))
    composite=source.convert('RGBA')
    for key,(name,color,layer,aci)in STYLES.items():
        painted=scene.paint(key,crop,size,zoom);painted.save(OUT/f'02_Слои/{key}_прозрачный.png')
        painted.resize(preview_size,Image.Resampling.LANCZOS).save(OUT/f'02_Слои/{key}_превью.png')
        white=Image.new('RGBA',size,'white');Image.alpha_composite(white,painted).convert('RGB').save(OUT/f'02_Слои/{key}_только.png')
        Image.alpha_composite(source.convert('RGBA'),painted).convert('RGB').save(OUT/f'02_Слои/{key}_на_исходнике.png')
        composite=Image.alpha_composite(composite,painted)
        print('full plan: image layer '+key,flush=True)
    composite.convert('RGB').save(OUT/'01_Общий_вид/План_общий.png')
    for filename,keys in [('Фасад_три_слоя.png',['cladding','insulation','profiles']),
                          ('Отделка_и_C112.png',['plaster','boards','frame_zone']),
                          ('Стены_кладка_монолит_двери.png',['walls','masonry','monolith','doors'])]:
        keys=[key for key in keys if key in STYLES]
        if not keys:continue
        if data['summary'].get('processing_mode')=='architecture' and filename=='Отделка_и_C112.png':filename='Перегородка_C112.png'
        column_width=620 if len(keys)==3 else 480
        mini_height=round(size[1]*column_width/size[0])
        sheet=Image.new('RGB',((column_width+30)*len(keys)+20,mini_height+105),'white');pen=ImageDraw.Draw(sheet)
        for n,key in enumerate(keys):
            im=Image.open(OUT/f'02_Слои/{key}_только.png');im=im.resize((column_width,mini_height),Image.Resampling.LANCZOS)
            x=20+n*(column_width+30)
            pen.text((x,15),STYLES[key][0],font=ImageFont.truetype(FONT,22),fill=STYLES[key][1])
            sheet.paste(im,(x,70))
        sheet.save(OUT/'01_Общий_вид'/filename)
    # Two side-by-side halves keep the full plan readable in a single overview.
    midpoint=580
    halves=[]
    for title,r in [('Верхняя часть: секция 1',p.fitz.Rect(268,160,516,midpoint)),
                    ('Нижняя часть: секция 2',p.fitz.Rect(268,midpoint,516,1000))]:
        im,z=source_image(page,r,1100);im=Image.alpha_composite(im.convert('RGBA'),scene.overlays(r,im.size,z)).convert('RGB')
        halves.append((title,im))
    lg=legend();header_height=55+lg.height+35
    canvas=Image.new('RGB',(2260,max(im.height for t,im in halves)+header_height),'white');pen=ImageDraw.Draw(canvas)
    pen.text((20,14),'Полный проход: стены, кладка, монолит, двери и фасад',font=ImageFont.truetype(FONT,31),fill='#153449')
    canvas.paste(lg,(20,55))
    for n,(title,im)in enumerate(halves):
        x=20+n*1120;pen.text((x,header_height-32),title,font=ImageFont.truetype(FONT,25),fill='#153449');canvas.paste(im,(x,header_height))
    canvas.save(OUT/'01_Общий_вид/План_две_секции.png')
    specs=node_specs(data)
    for item in specs:
        r=p.fitz.Rect(item['crop']);im,z=source_image(page,r,900)
        colored=Image.alpha_composite(im.convert('RGBA'),scene.overlays(r,im.size,z)).convert('RGB')
        height=im.height+160;canvas=Image.new('RGB',(1860,height),'white');pen=ImageDraw.Draw(canvas)
        pen.text((20,12),item['id']+'. '+item['title'],font=ImageFont.truetype(FONT,25),fill='#173449')
        pen.text((20,57),'Исходник',font=ImageFont.truetype(FONT,21),fill='#173449')
        pen.text((950,57),'Выделение; розовым — вопросы для проверки',font=ImageFont.truetype(FONT,21),fill='#173449')
        canvas.paste(im,(20,95));canvas.paste(colored,(950,95))
        filename=f'03_Сложные_узлы/{item["id"]}_сравнение.png';canvas.save(OUT/filename)
        im.save(OUT/f'03_Сложные_узлы/{item["id"]}_источник.png');colored.save(OUT/f'03_Сложные_узлы/{item["id"]}_выделение.png')
        item['image']=filename;item['digest']=fingerprint({'crop':item['crop'],'source':data['summary']['source_sha256'],
            'classification':data['analysis_digest']})
    p.write_json(artifact_path(OUT,'Сложные_узлы.json'),specs)
    make_delta(data,scene,page)
    return specs


def make_delta(data,scene,page):
    if data['summary'].get('processing_mode')=='architecture':
        p.write_json(artifact_path(OUT,'До_после.json'),[])
        return
    before_path=p.ROOT/'07_Полный_проход_пилота/Геометрия_и_происхождение.json.gz'
    with gzip.open(before_path,'rt',encoding='utf-8')as stream:before=Scene(json.load(stream))
    folder=OUT/'05_До_после';folder.mkdir(exist_ok=True)
    cases=[('Д01','C112-100: вместо неопределенной полосы',[440,536,447,545]),
           ('Д02','Начерченная штукатурка 20 мм: отдельный слой',[349,788,390,810]),
           ('Д03','Профиль лифта исключен из отделки',[346,405,357,414]),
           ('Д04','Ось исключена из отделки',[423,376,444,384])]
    manifest=[]
    for id,title,coordinates in cases:
        crop=p.fitz.Rect(coordinates);im,z=source_image(page,crop,900)
        left=Image.alpha_composite(im.convert('RGBA'),before.overlays(crop,im.size,z)).convert('RGB')
        right=Image.alpha_composite(im.convert('RGBA'),scene.overlays(crop,im.size,z)).convert('RGB')
        canvas=Image.new('RGB',(1860,im.height+145),'white');pen=ImageDraw.Draw(canvas)
        pen.text((20,12),title,font=ImageFont.truetype(FONT,25),fill='#173449')
        pen.text((20,58),'До: спорные участки',font=ImageFont.truetype(FONT,21),fill='#173449')
        pen.text((950,58),'После: результат PDF-движка',font=ImageFont.truetype(FONT,21),fill='#173449')
        canvas.paste(left,(20,95));canvas.paste(right,(950,95));canvas.save(folder/f'{id}.png')
        manifest.append({'id':id,'title':title,'image':f'05_До_после/{id}.png'})
    p.write_json(artifact_path(OUT,'До_после.json'),manifest)


def clean_cad_ring(points,tolerance_mm=.0001):
    """Remove coincident Boolean-operation vertices before HATCH serialization."""
    result=[]
    for point in points:
        if not result or math.dist(point,result[-1])>tolerance_mm:result.append(point)
    if len(result)>1 and math.dist(result[0],result[-1])<=tolerance_mm:result.pop()
    return result


def semantic_cad(data,scene):
    folder=OUT/'04_CAD';folder.mkdir(exist_ok=True)
    doc=p.ezdxf.new('R2018');doc.units=4;doc.appids.new('AR_PLAN_PASS')
    scale=data['summary']['mm_per_pdf_point']
    reg=json.loads(p.REGISTER.read_text(encoding='utf-8'))[56]['views'][0]
    origin=(reg['crop_pdf_display_pt'][0],reg['crop_pdf_display_pt'][3])
    def model(points):return [((x-origin[0])*scale,(origin[1]-y)*scale)for x,y in points]
    handles=collections.defaultdict(list)
    for key,(name,color,layer,aci)in STYLES.items():
        attributes={'color':aci,'lineweight':0}
        if data['summary'].get('processing_mode')=='architecture':attributes['true_color']=(color[0]<<16)|(color[1]<<8)|color[2]
        doc.layers.new(layer,dxfattribs=attributes)
        if key=='doors'and data.get('door_assemblies'):
            from door_assemblies import add_cad_door_blocks
            handles[key]=add_cad_door_blocks(doc,data['door_assemblies'],layer,model)
            continue
        for polygon in scene.layers[key]['polygons']:
            hatch=doc.modelspace().add_hatch(dxfattribs={'layer':layer})
            hatch.paths.add_polyline_path(clean_cad_ring(model(polygon.exterior.coords)),is_closed=True,flags=1)
            for ring in polygon.interiors:hatch.paths.add_polyline_path(clean_cad_ring(model(ring.coords)),is_closed=True,flags=0)
            hatch.set_xdata('AR_PLAN_PASS',[(1000,key),(1071,57)]);handles[key].append(hatch.dxf.handle)
        for line in scene.layers[key]['lines']:
            points=model(line.coords)
            ent=doc.modelspace().add_line(points[0],points[1],dxfattribs={'layer':layer})if len(points)==2 else doc.modelspace().add_lwpolyline(points,dxfattribs={'layer':layer})
            ent.set_xdata('AR_PLAN_PASS',[(1000,key),(1071,57)]);handles[key].append(ent.dxf.handle)
    doc.ezdxf_metadata()['STATUS']='ONE PILOT; semantic candidates; QA markers excluded from quantities; no new finishes'
    doc.ezdxf_metadata()['SOURCE_SHA256']=data['summary']['source_sha256']
    if doc.audit().errors:raise RuntimeError('Semantic plan CAD audit failed')
    doc.saveas(folder/'План_распознанные_слои.dxf')
    print('full plan: preserving original source entities on an optional reference layer',flush=True)
    # Keep the original entities and handles; no block transformation is applied.
    original=p.ezdxf.readfile(p.ROOT/'Пилот_Лист_9/План_пилот.dxf')
    if 'AR_PLAN_PASS'not in original.appids:original.appids.new('AR_PLAN_PASS')
    before=geometry_counter(original,ignore_layers=True)
    reference='00_ИСХОДНИК_ВКЛЮЧИТЬ_ПРИ_ПРОВЕРКЕ'
    if reference not in original.layers:original.layers.new(reference,dxfattribs={'color':8})
    old_entities=list(original.modelspace());remap={}
    for entity in old_entities:
        old_layer=original.layers.get(entity.dxf.layer)
        if entity.dxf.get('color',256)==256:entity.dxf.color=abs(old_layer.dxf.color)
        if entity.dxf.get('linetype','BYLAYER')=='BYLAYER':entity.dxf.linetype=old_layer.dxf.linetype
        entity.dxf.layer=reference;remap[entity.dxf.handle]=entity.dxf.handle
    if geometry_counter(original,ignore_layers=True)!=before:raise RuntimeError('Original reference geometry was changed')
    original.layers.get(reference).off()
    for key,(name,color,layer,aci)in STYLES.items():
        if layer not in original.layers:original.layers.new(layer,dxfattribs={'color':aci,'lineweight':0})
        else:original.layers.get(layer).dxf.color=aci
        if data['summary'].get('processing_mode')=='architecture':original.layers.get(layer).dxf.true_color=(color[0]<<16)|(color[1]<<8)|color[2]
    # Door assemblies are true INSERTs; copy their definitions as well.
    for source_block in doc.blocks:
        if not source_block.name.startswith('AR_DOOR_BLOCK_'):continue
        if source_block.name in original.blocks:raise RuntimeError('Source already contains generated door block: '+source_block.name)
        target_block=original.blocks.new(source_block.name,base_point=source_block.base_point)
        for entity in source_block:target_block.add_entity(entity.copy())
    for entity in doc.modelspace():original.modelspace().add_entity(entity.copy())
    original.ezdxf_metadata()['FULL_PLAN_PASS']='original source entities and handles preserved; semantic layers added; no new finish'
    if original.audit().errors:raise RuntimeError('Combined reference CAD audit failed')
    original.saveas(folder/'План_с_исходной_подложкой.dxf')
    with gzip.open(folder/'Переназначение_исходных_handles.json.gz','wt',encoding='utf-8')as stream:json.dump(remap,stream)
    from pilot import convert_files
    checks=convert_files({'semantic':'План_распознанные_слои','with_source':'План_с_исходной_подложкой'},folder)
    report={'cad_roundtrip_checks':checks,'source_reference_geometry_preserved':True,
            'source_reference_translation_mm':[0,0],'source_handles_preserved':True,
            'reference_layer':reference,'reference_layer_initially_off':True,
            'layers':{key:{'layer':STYLES[key][2],'entities':len(value)}for key,value in handles.items()},
            'semantic_material_faces_unioned_to_avoid_area_double_counting':True,'quantity_release_allowed':False}
    report['coincident_hatch_vertex_cleanup_tolerance_mm']=.0001
    if data.get('door_assemblies'):
        report['door_block_inserts']=len(data['door_assemblies'])
        report['door_frame_and_leaves_in_one_block']=True
        expected={'AR_'+q['id']for q in data['door_assemblies']}
        block_checks=[]
        for stem in('semantic','with_source'):
            reopened=p.ezdxf.readfile(folder/'_проверка_CAD/roundtrip'/f'{stem}.dxf')
            inserts=[e for e in reopened.modelspace()if e.dxftype()=='INSERT'and e.dxf.name.startswith('AR_DOOR_BLOCK_')]
            passed=len(inserts)==len(expected)and{e.dxf.name for e in inserts}==expected
            block_checks.append({'file':stem,'door_block_inserts':len(inserts),'block_assembly_preserved':passed})
            if not passed:raise RuntimeError('DWG roundtrip changed door assembly blocks')
            if data['summary'].get('processing_mode')=='architecture':
                colors_preserved=all(reopened.layers.get(layer).dxf.get('true_color')==((color[0]<<16)|(color[1]<<8)|color[2])
                    for name,color,layer,aci in STYLES.values())
                block_checks[-1]['layer_colors_preserved']=colors_preserved
                if not colors_preserved:raise RuntimeError('DWG roundtrip changed architecture layer colors')
        report['door_block_roundtrip_checks']=block_checks
    p.write_json(folder/'Проверка_CAD.json',report)
    return report


def webpage(data,specs,cad_report):
    for name in('Проверка_плана.html','Проверка_плана.js','Проверка_плана.css'):
        target=artifact_path(OUT,name);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(Path(__file__).resolve().parent/'plan_ui'/name,target)
    if data.get('door_assemblies'):
        entry=OUT/'Проверка_плана.html';text=entry.read_text(encoding='utf-8')
        text=text.replace('В дверях выделены полотна и дуги; коробки и фурнитура требуют отдельной приемки.',
            'Дверной блок включает проём, коробку и все полотна. Отделка откоса загибается до ближней грани коробки со стороны помещения и заканчивается на ней. Короткие участки штукатурки выделены по линиям PDF и требуют проверки.')
        entry.write_text(text,encoding='utf-8')
    if data['summary'].get('processing_mode')=='architecture':
        entry=OUT/'Проверка_плана.html';text=entry.read_text(encoding='utf-8')
        intro_start=text.index('<p>Распознавание работает');intro_end=text.index('</p>',intro_start)+4
        text=text[:intro_start]+'<p>Архитектурный режим: монолит, кладка и перегородки, проёмы и дверные блоки, фасадные системы и утеплитель. Отделка приостановлена; результаты версий 08 и 09 сохранены как история. Геометрия проёмов, масштаб и категории требуют проверки.</p>'+text[intro_end:]
        text=text.replace('Штукатурка и C112','Перегородка C112').replace('id="finishes"','id="partitions"')
        text=text.replace('<button id="facade">Только фасад</button>',
            '<button id="facade">Только фасад</button><button id="lamellae">Ламели и крепления</button>')
        text=text.replace('Изменения после обновления PDF-правил','Приоритетные вопросы архитектуры')
        text=text.replace('Слева предыдущий проход, справа распознавание по PDF. Оси, марки и профили лифта сохранены в исходнике и исключены из отделки.',
            '<a href="07_Проверки/Архитектурная_проверка.json">Протокол архитектуры</a> · <a href="../09_Очередность_и_примыкания/Проверка_плана.html">Историческая версия 09</a>. Вопросы А01–А03 вынесены в карточки ниже.')
        text=text.replace('Протокол архитектуры</a>',
            'Протокол архитектуры</a> · <a href="07_Проверки/Разбор_замечаний_редакции09.json">Разбор всех 21 замечаний</a>')
        text=text.replace('href="Проверка_классификации.json"','href="07_Проверки/Проверка_классификации.json"')
        text=text.replace('href="Итог_прохода.json"','href="07_Проверки/Итог_прохода.json"')
        text=text.replace('PDF-движок v2: конструкции и существующая отделка','Архитектура пилота: проверка по PDF')
        entry.write_text(text,encoding='utf-8')
    payload={'summary':data['summary'],'nodes':specs,'layers':[{ 'id':key,'name':value[0],'color':'#'+''.join(f'{v:02x}'for v in value[1]),
        'image':f'02_Слои/{key}_превью.png','isolated':f'02_Слои/{key}_только.png','context':f'02_Слои/{key}_на_исходнике.png'}for key,value in STYLES.items()],
        'cad':cad_report,'dataset_id':fingerprint({'source':data['summary']['source_sha256'],'geometry':data['analysis_digest']})[:24]}
    payload['preview_size']=list(Image.open(OUT/'01_Общий_вид/Исходник_превью.png').size)
    payload['review_history']=data.get('review_history',{})
    payload['comparison']=data.get('opening_review',[])+json.loads(artifact_path(OUT,'До_после.json').read_text(encoding='utf-8'))+data.get('review_comparisons',[])
    artifact_path(OUT,'Данные_плана.js').write_text('window.PLAN_REVIEW='+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    if OUT.name in COMPACT_REPORTS:organize_report(OUT)


def main(cached=False,images_only=False):
    data=load()if cached else analyze()
    if p.digest(p.source())!=data['summary']['source_sha256']:raise RuntimeError('Source changed')
    if cached:
        hashes=data['summary'].get('finish_rules_sha256',{})
        if not hashes or any(p.digest(Path(__file__).resolve().parent/name)!=value for name,value in hashes.items()):
            raise RuntimeError('Cached finish rules are obsolete; run full_plan_pass.py without --cached')
    data['analysis_digest']=fingerprint(data)
    page=p.fitz.open(p.source())[56];scene=Scene(data)
    specs=make_images(data,scene,page)
    cad=json.loads((OUT/'04_CAD/Проверка_CAD.json').read_text(encoding='utf-8'))if images_only else semantic_cad(data,scene)
    webpage(data,specs,cad)
    p.write_json(artifact_path(OUT,'Итог_прохода.json'),{'summary':data['summary'],'cad':cad,'complex_nodes':len(specs),
                                       'source_sha256_rechecked':True,'quantity_release_allowed':False})
    print('full plan: review artifacts complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cached',action='store_true');parser.add_argument('--images-only',action='store_true')
    parser.add_argument('--mode',choices=('architecture','architecture_quality','architecture_topology','architecture_transfer','finishes'))
    args=parser.parse_args()
    config=json.loads((Path(__file__).resolve().parent/'Пилот.json').read_text(encoding='utf-8'))
    mode=args.mode or config.get('processing_mode','architecture')
    if mode=='architecture_transfer':
        if args.cached or args.images_only:parser.error('Transfer validation reads each source PDF view independently')
        from architecture_transfer import main as transfer_main
        transfer_main()
    elif mode=='architecture_topology':
        if args.cached or args.images_only:parser.error('Topology revision uses its verified parent snapshot without legacy reconstruction flags')
        from topology_pass import main as topology_main
        topology_main()
    elif mode=='architecture_quality':
        if args.cached or args.images_only:parser.error('Quality checks use the accepted architecture snapshot without reconstruction flags')
        from architecture_audit import main as audit_main
        audit_main()
    elif mode=='architecture':
        if args.images_only:parser.error('Use a complete architecture export to verify CAD and review bindings')
        from architecture_pass import main as architecture_main
        architecture_main(reuse_base=args.cached)
    else:
        if not config.get('finish_processing_enabled',False):parser.error('Finish processing is paused until architecture is accepted')
        main(args.cached,args.images_only)
