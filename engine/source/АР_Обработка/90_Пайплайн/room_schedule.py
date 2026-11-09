"""Explicit public-space schedule rows, including integer and dashed room IDs.

Ambiguous or missing plan labels remain evidence; no room is positioned by area.
"""
import re
from shapely.geometry import Point,box,shape


def normalized(text):return re.sub(r'\s+','',text).replace('–','-').replace('−','-')


def valid_id(text):
    return bool(re.fullmatch(r'\d{1,4}|\d+(?:/\d+)?(?:-\d+)+(?:[/.]\d+)?',normalized(text)))


def public_schedule(spans,crop):
    plan=box(*crop);headings=[q for q in spans if re.fullmatch(r'МОП|Места общего пользования',q['text'].strip(),re.I)]
    result=[]
    for heading in headings:
        x,y=heading['bbox'][:2];previous=y
        column=sorted([q for q in spans if q['text'].strip()and abs(q['bbox'][0]-x)<15 and q['bbox'][1]>heading['bbox'][3]
            and not plan.covers(Point(q['origin']))],key=lambda q:q['bbox'][1])
        for tag in column:
            if tag['bbox'][1]-previous>32:break
            if not valid_id(tag['text']):break
            previous=tag['bbox'][1];id=normalized(tag['text'])
            row=sorted([q for q in spans if abs(q['bbox'][1]-tag['bbox'][1])<1.5 and tag['bbox'][2]+4<q['bbox'][0]<x+280],key=lambda q:q['bbox'][0])
            names=[q for q in row if re.search('[А-Яа-яA-Za-z]',q['text'])and q['bbox'][0]-tag['bbox'][2]<55]
            if not names:continue
            name=names[0];areas=[q for q in row if q['bbox'][0]>name['bbox'][2]and re.fullmatch(r'\d+[,.]\d+',q['text'].strip())]
            if not areas:continue
            labels=[q for q in spans if normalized(q['text'])==id and plan.covers(Point(q['origin']))]
            evidence={'heading':heading['text'],'heading_bbox':heading['bbox'],'table_id_bbox':tag['bbox'],
                'table_name_bbox':name['bbox'],'table_area_bbox':areas[0]['bbox']}
            result.append({'id':id,'name':name['text'],'scheduled_area_m2':float(areas[0]['text'].replace(',','.')),
                'scope_evidence':evidence,'plan_labels':[q['bbox']for q in labels],
                'status':'missing_plan_label'if not labels else'multiple_plan_labels'if len(labels)>1 else'linked_unique_label'})
    return result


def additional_public_rooms(spans,crop,existing):
    used={q['id']for q in existing};rows=public_schedule(spans,crop);counts={}
    for row in rows:counts[row['id']]=counts.get(row['id'],0)+1
    result=[]
    for row in rows:
        if row['id']in used or not row['plan_labels']or counts[row['id']]!=1:continue
        # Plain numbers can also be dimensions/grid labels. Multiple unrelated
        # numeric labels must never produce a guessed room location.
        if row['id'].isdigit()and len(row['plan_labels'])!=1:continue
        b=row['plan_labels'][0]
        result.append({k:row[k]for k in('id','name','scheduled_area_m2','scope_evidence')})
        result[-1].update(label_pdf=[(b[0]+b[2])/2,(b[1]+b[3])/2],
            label_candidates_pdf=[[(r[0]+r[2])/2,(r[1]+r[3])/2]for r in row['plan_labels']],
            template_id='explicit-public-schedule-room-id-v2')
    return result


def validate_repeated_labels(rooms):
    for room in rooms:
        labels=room.get('label_candidates_pdf',[])
        if len(labels)<=1:continue
        geometry=shape(room['geometry'])if room.get('geometry')else None
        if geometry is None or not all(geometry.covers(Point(q))for q in labels):
            room['topology_status']='repeated_identifier_in_different_cells_requires_review'
        else:room['repeated_labels_share_same_source_cell']=True


def diagnostics(data,spans):
    rooms={q['id']:q for q in data['common_rooms']};result=[]
    for row in public_schedule(spans,data['summary']['crop_pdf_display_pt']):
        room=rooms.get(row['id']);item={**row,'recognized':room is not None,'geometry_status':room.get('topology_status')if room else None}
        if room and room.get('geometry'):
            area=room.get('topology_area_m2');item['geometry_area_m2']=area
            item['area_relative_difference']=abs(area/row['scheduled_area_m2']-1)if area is not None and row['scheduled_area_m2']else None
            item['boundary_crosscheck_passed']=room.get('topology_status')in('single_public_room_cell','source_supported_room_cell_requires_review')and item['area_relative_difference']is not None and item['area_relative_difference']<=.15
        else:item['boundary_crosscheck_passed']=False
        result.append(item)
    return {'template_id':'explicit-public-schedule-room-id-v2','rows':result,
        'schedule_rows':len(result),'recognized_rows':sum(q['recognized']for q in result),
        'missing_plan_labels':sum(q['status']=='missing_plan_label'for q in result),
        'repeated_plan_identifiers':sum(q['status']=='multiple_plan_labels'for q in result),
        'boundaries_requiring_review':sum(not q['boundary_crosscheck_passed']for q in result),
        'area_used_to_generate_boundary':False,'other_room_scopes_certified':False,'quantity_release_allowed':False}
