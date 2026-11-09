"""Local native SVG underlay and source-text review destinations."""
import json,re
from pathlib import Path
import pipeline as p


def source_svg(folder,page,summary):
    target=folder/'Исходник_вектор.svg';crop=summary['crop_pdf_display_pt']
    shifted_native_origin=any(abs(v)>1e-5 for rect in(page.mediabox,page.cropbox)for v in(rect.x0,rect.y0))
    legacy_wrong_crop=False
    if target.exists()and(folder/'Векторный_просмотр.json').exists():
        old_proof=json.loads((folder/'Векторный_просмотр.json').read_text(encoding='utf-8'))
        legacy_wrong_crop=shifted_native_origin and old_proof.get('source_mode')=='cropped_pdf_page_svg'
    if not target.exists()or legacy_wrong_crop:
        # A separate in-memory document avoids changing the caller's page or
        # the original PDF, including its rotated crop coordinate system.
        source_document=(p.fitz.open(page.parent.name)if page.parent.name else
                         p.fitz.open(stream=page.parent.tobytes(),filetype='pdf'))
        with source_document as document:
            source=document[page.number]
            try:
                if shifted_native_origin:raise ValueError('Use display-coordinate SVG for nonzero native MediaBox/CropBox origin')
                source.set_cropbox(p.fitz.Rect(crop)*source.derotation_matrix)
                vector=source.get_svg_image(text_as_path=True);mode='cropped_pdf_page_svg'
            except ValueError:
                vector=source.get_svg_image(text_as_path=True)
                width,height=crop[2]-crop[0],crop[3]-crop[1]
                opening=re.search(r'<svg\b[^>]*>',vector).group(0)
                changed=re.sub(r'\bviewBox="[^"]*"',f'viewBox="{crop[0]} {crop[1]} {width} {height}"',opening)
                changed=re.sub(r'\bwidth="[^"]*"',f'width="{width}pt"',changed)
                changed=re.sub(r'\bheight="[^"]*"',f'height="{height}pt"',changed)
                vector=vector.replace(opening,changed,1);mode='native_source_svg_with_display_crop_viewbox'
        p.atomic_text(target,vector)
        p.write_json(folder/'Векторный_просмотр.json',{'schema':'ar-vector-review-generator-v1',
            'source_svg':target.name,'source_svg_sha256':p.digest(target),'source_mode':mode,
            'crop_pdf_display_pt':crop,'coordinate_frame_version':2,'source_glyphs_are_vector_paths':True,
            'main_report_uses_vector_recognition_overlay':True,'source_pdf_unchanged':True,
            'source_images_transmitted':False})
    return target.name


def room_targets(page,summary):
    config=json.loads((Path(__file__).parent/'review_targets.json').read_text(encoding='utf-8'))
    wanted=[q for q in config if q['source_sha256']==summary['source_sha256']and q['pdf_page']==summary['pdf_page']]
    if not wanted:return []
    crop=p.fitz.Rect(summary['crop_pdf_display_pt']);spans=p.native_spans(page,page.rect);result=[]
    for target in wanted:
        for identifier in target['room_ids']:
            labels=[q for q in spans if q['text'].strip()==identifier and crop.contains(p.fitz.Point(q['origin']))]
            if len(labels)!=1:continue
            label=labels[0];m=4000/summary['mm_per_pdf_point'];b=label['bbox']
            result.append({'title':'Помещение '+identifier,'room_id':identifier,
                           'bounds':[b[0]-m,b[1]-m,b[2]+m,b[3]+m],'source_label_bbox':b})
    return result


def component(body,script):
    section=re.search(r'<section><div class="toolbar">.*?</section>',body,re.S).group(0)
    style=re.search(r'<style>\.toolbar.*?</style>',body,re.S).group(0)
    return '<h2>Интерактивный векторный план</h2>'+section+style+script
