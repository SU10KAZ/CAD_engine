"""Source coverage evidence for every selected view, separate from acceptance."""
import collections,re
from shapely.geometry import Point,box,shape
from room_schedule import diagnostics as room_diagnostics,valid_id,normalized


def other_schedule_rows(spans,crop):
    domain=box(*crop)
    headers=[q for q in spans if re.fullmatch(r'№\s*Пом\.?',q['text'].strip(),re.I)]
    result=[]
    for tag in spans:
        if not valid_id(tag['text'])or domain.covers(Point(tag['origin'])):continue
        x,y=tag['bbox'][:2]
        above=[h for h in headers if abs(h['bbox'][0]-x)<20 and h['bbox'][3]<y]
        if not above:continue
        h=max(above,key=lambda q:q['bbox'][1])
        row=sorted([q for q in spans if abs(q['bbox'][1]-y)<1.5 and tag['bbox'][2]+4<q['bbox'][0]<x+280],key=lambda q:q['bbox'][0])
        names=[q for q in row if re.search('[А-Яа-яA-Za-z]',q['text'])and q['bbox'][0]-tag['bbox'][2]<55]
        if not names:continue
        name=names[0];areas=[q for q in row if q['bbox'][0]>name['bbox'][2]and re.fullmatch(r'\d+[,.]\d+',q['text'].strip())]
        if not areas:continue
        id=normalized(tag['text']);labels=[q['bbox']for q in spans if normalized(q['text'])==id and domain.covers(Point(q['origin']))]
        result.append({'id':id,'name':name['text'],'scheduled_area_m2':float(areas[0]['text'].replace(',','.')),
            'table_bbox':tag['bbox'],'table_header_bbox':h['bbox'],'plan_labels':labels,
            'scope':'schedule_row_only; public/private/technical/level scope not inferred',
            'boundary_generated':False,'engineer_approved':False})
    return result


def audit_view(data,checks,cad,spans,drawings=()):
    s=data['summary'];scale=s['mm_per_pdf_point'];public=room_diagnostics(data,spans)
    fills=[]
    for row in checks['fills']['unassigned_hatched_white_fills']:
        g=shape(row['geometry']);fills.append({'source_path':row['source_path'],'bounds_pdf':list(g.bounds),
            'area_mm2':g.area*scale*scale,'effective_width_mm':2*g.area/g.length*scale if g.length else 0,
            'hatch_ink_length_mm':row['hatch_ink_length_mm'],'material':None,'generated_wall_geometry':False})
    frame_status=collections.Counter(q['opening']['status']for q in data['door_assemblies'])
    room_status=collections.Counter(q['topology_status']for q in data['common_rooms'])
    other=other_schedule_rows(spans,s['crop_pdf_display_pt'])
    public_keys={(q['id'],tuple(q['scope_evidence']['table_id_bbox']))for q in public['rows']}
    other=[q for q in other if(q['id'],tuple(q['table_bbox']))not in public_keys]
    muted=sum(q['type']in('s','fs')and q.get('color')is not None and max(q['color'])-min(q['color'])<.01
        and .45<sum(q['color'])/3<.55 and(q.get('width')or 0)>.27 for q in drawings)
    counts={k:len(data.get(k,[]))for k in('monolith','masonry','compound_stacks','doors','door_assemblies','common_rooms')}
    return {'schema':'ar-corpus-source-coverage-audit-v1','pdf_page':s['pdf_page'],'view':s.get('source_view',1),
        'source_sha256':s['source_sha256'],'dataset_id':s['dataset_id'],'counts':counts,
        'walls':{'missing_source_monolith_fills':checks['fills']['missing_monolith_source_paths'],
            'unassigned_hatched_underlays':fills,'source_fill_errors':checks['source_fill_errors'],
            'unassigned_hatch_length_mm':s['unassigned_wall_hatch_length_mm'],
            'muted_outline_style_paths_on_sheet':muted,'muted_outline_floor_scope_confirmed':False,
            'wall_fragments_new_template':sum(q.get('template_id')=='source-wall-remainder-v1'for q in data['masonry'])},
        'doors':{'unassigned_arc_candidates':checks['doors']['unassigned_arc_candidates'],
            'opening_statuses':dict(frame_status),'incomplete_openings':checks['incomplete_opening_voids'],
            'offset_leaf_template_matches':sum(q.get('leaf_geometry',{}).get('template_id')=='door-offset-leaf-v1'for q in data['doors']),
            'other_opening_systems_certified':False},
        'rooms':{**public,'topology_statuses':dict(room_status),'other_schedule_rows':other},
        'integrity':{'door_source_parts_unique':checks['door_source_parts_unique'],'cad_audit_errors':cad['audit_errors'],
            'native_cad_read_during_recognition':checks['native_cad_read_during_recognition'],
            'finish_detector_called':checks['finish_detector_called']},
        'independent_semantic_completeness_confirmed':False,'engineer_approved':False,'quantity_release_allowed':False}
