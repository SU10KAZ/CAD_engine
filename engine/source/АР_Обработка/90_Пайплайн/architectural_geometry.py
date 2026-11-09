"""PDF-only architectural geometry shared by architecture and historical finishes.

No plaster recognition or finish path creation is performed here.
"""
from __future__ import annotations
import re
import pipeline as p
import numpy as np
from shapely.geometry import Point, LineString, box, shape, mapping
from shapely import prepare
from recognition_progress import report
from shapely.affinity import scale as scale_shape
from shapely.ops import unary_union, polygonize, nearest_points
from pdf_finish_engine import PDFContext
from door_openings import mm as mm_geometry, opening_components

def pdf_geometry(value,scale):return mapping(scale_shape(value,xfact=1/scale,yfact=1/scale,origin=(0,0)))


def extract_common_rooms(spans,crop):
    """Link rows below explicit МОП headings to matching labels inside plan.

    No room IDs, project coordinates or naming convention for public IDs is
    hardcoded. Without a common-space table heading no corridor is assumed public.
    """
    headings=[q for q in spans if re.fullmatch(r'МОП|Места общего пользования',q['text'].strip(),re.I)]
    room_id=re.compile(r'^\d+[-–]\d+[/.]\d+$')
    tables=[q for q in spans if room_id.fullmatch(q['text'].replace(' ',''))and not box(*crop).covers(Point(q['origin']))]
    result=[]
    for heading in headings:
        x,y=heading['bbox'][:2]
        column=sorted([q for q in tables if abs(q['bbox'][0]-x)<15 and q['bbox'][1]>y],key=lambda q:q['bbox'][1])
        previous=y
        for tag in column:
            if tag['bbox'][1]-previous>32:break
            previous=tag['bbox'][1]
            row=[q for q in spans if abs(q['bbox'][1]-tag['bbox'][1])<1 and q['bbox'][0]>tag['bbox'][2]+4]
            if not row:continue
            name=min(row,key=lambda q:q['bbox'][0]);id=tag['text'].replace(' ','')
            labels=[q for q in spans if q['text'].replace(' ','')==id and box(*crop).covers(Point(q['origin']))]
            areas=[q for q in row if q['bbox'][0]>name['bbox'][2]and re.fullmatch(r'\d+[,.]\d+',q['text'])]
            if len(labels)!=1:continue
            label=labels[0];b=label['bbox']
            result.append({'id':id,'name':name['text'],'label_pdf':[(b[0]+b[2])/2,(b[1]+b[3])/2],
                'scope_evidence':{'heading':heading['text'],'heading_bbox':heading['bbox'],
                    'table_id_bbox':tag['bbox'],'table_name_bbox':name['bbox'],'plan_label_bbox':b},
                'scheduled_area_m2':float(areas[0]['text'].replace(',','.'))if areas else None})
    from room_schedule import additional_public_rooms
    result.extend(additional_public_rooms(spans,crop,result))
    return result


def opening_axes(data,context):
    scale=context.scale;doors={d['id']:d for d in data['doors']};result=[]
    for opening in data['openings']:
        members=[doors[k]for k in opening['leaf_ids']]
        source=next((q['axis_evidence']for q in members if q.get('axis_evidence',{}).get('axis_mm')),None)
        if source:
            axis=source.get('hinge_to_hinge_axis_mm',source['axis_mm'])if len(members)==2 else source['axis_mm']
            a,b=np.array(axis)*[1,-1]
            result.append({**opening,'a':a,'b':b,'u':(b-a)/np.linalg.norm(b-a)});continue
        a=np.array(members[0]['center_mm'])*[1,-1]
        if len(members)==2:b=np.array(members[1]['center_mm'])*[1,-1]
        else:
            d=members[0]
            leaves=[LineString(context.raw[tuple(q)]['points_mm'])for q in d.get('leaf_sources',[d['leaf_source']])if tuple(q)in context.raw]
            if not leaves:continue
            tips=[np.array(q)*[1,-1]for q in d['endpoints_mm']]
            b=max(tips,key=lambda q:unary_union(leaves).distance(Point(q)))
        result.append({**opening,'a':a,'b':b,'u':(b-a)/np.linalg.norm(b-a)})
    return result


def frame_at(point,u,context,excluded):
    neighborhood=Point(point).buffer(180);lines=[];rows=[]
    for row,line in context.near(neighborhood):
        if row['key']in excluded or row['length']>210 or not neighborhood.covers(line):continue
        if abs(abs(float(row['direction']@u))-1)>.001 and abs(float(row['direction']@u))>.001:continue
        lines.append(line);rows.append(row)
    if not lines:return None
    candidates=[]
    for poly in polygonize(unary_union(lines)):
        rectangle=poly.minimum_rotated_rectangle
        pts=list(rectangle.exterior.coords);sides=[np.linalg.norm(np.array(b)-a)for a,b in zip(pts,pts[1:])]
        # Ordinary frames include a rebate: six/eight orthogonal corners rather
        # than a solid rectangle. Preserve that notch instead of filling it.
        if not 20<=min(sides)<=110 or not 30<=max(sides)<=180 or poly.area/rectangle.area<.5:continue
        simplified=poly.simplify(.2,preserve_topology=True)
        if len(simplified.exterior.coords)>9 or poly.interiors:continue
        if poly.distance(Point(point))>35:continue
        sources=[row for row,line in zip(rows,lines)if line.difference(poly.boundary.buffer(.2)).length<.4]
        # A single closed room tag/rectangle is not independent frame evidence.
        if len({q['key']for q in sources})<3:continue
        candidates.append((poly.distance(Point(point)),poly.area,poly,sources))
    if not candidates:return None
    _,_,poly,sources=min(candidates,key=lambda q:(q[0],q[1]))
    return {'polygon':poly,'source_parts':[list(q)for q in sorted({r['key']for r in sources})],
            'method':'closed_rectangular_or_rebated_jamb_at_pdf_door_endpoint'}


def detect_frames(data,context):
    excluded={(q['source_path'],q['part'])for q in data['door_lines']}|context.tag_keys
    result=[]
    axes=opening_axes(data,context)
    for index,op in enumerate(axes,1):
        report('Коробки дверей',index,len(axes))
        from source_system_integration import source_axis_frame
        source_frame=source_axis_frame(op,[q for q in data['doors']if q['id']in op['leaf_ids']],context.scale)
        if source_frame is not None:
            result.append(source_frame);continue
        jambs=[frame_at(op[k],op['u'],context,excluded)for k in('a','b')]
        axis_evidence=None
        if not all(jambs):
            members=[q for q in data['doors']if q['id']in op['leaf_ids']]
            # Preserve every successful legacy frame. Fallback needs an
            # independently recognized source leaf, never a bare swing arc.
            from source_frame_pair import source_leaf_axis
            opened=source_leaf_axis(members[0],context)if len(members)==1 else None
            if opened is not None:
                u=np.array([-opened[1],opened[0]])
                if float(u@op['u'])<0:u=-u
                if float(u@op['u'])>=.9986:
                    a=op['a'];b=a+u*float((op['b']-a)@u)
                    fixed=[frame_at(pt,u,context,excluded)for pt in(a,b)]
                    if not all(fixed):
                        from source_frame_pair import match as paired_source_frames
                        fixed=paired_source_frames(a,b,u,context,excluded)
                    if fixed and all(fixed):
                        axis_evidence={'method':'original_parallel_leaf_faces_perpendicular_closed_axis',
                            'source_leaf_parts':members[0].get('leaf_sources',[members[0]['leaf_source']]),
                            'circle_axis_was_used_for_orientation':False}
                        op.update(a=a,b=b,u=u);jambs=fixed
        result.append({'opening_id':op['id'],'kind':op['kind'],'leaf_ids':op['leaf_ids'],
            'axis_pdf':[(op[k]/context.scale).tolist()for k in('a','b')],
            'jambs':[{'end':n,'geometry':pdf_geometry(q['polygon'],context.scale),'source_parts':q['source_parts'],
                      'method':q['method'],**{k:q[k]for k in('template_id','source_faces','profile_gaps_filled','maximum_mirror_error_mm')if k in q}}for n,q in enumerate(jambs)if q],
            **({'axis_evidence':axis_evidence}if axis_evidence else{}),
            'status':'two_pdf_jamb_profiles'if all(jambs)else'frame_incomplete_requires_review',
            'engineer_approved':False})
    return result


def room_domains(data,rooms,frames,scale,crop,context=None,include_finishes=True,*,use_source_opening_voids=False,extra_source_barriers=(),area_gated_subdivision=True):
    keys=('monolith','masonry','compound_boards','compound_core')
    if include_finishes:keys+=('plaster','plaster_returns')
    host=unary_union([mm_geometry(shape(q['geometry']),scale)for k in keys for q in data.get(k,[])])
    barriers=[]
    for op in frames:
        a,b=np.array(op['axis_pdf'])*scale;u=(b-a)/np.linalg.norm(b-a)
        barriers.append(LineString([a-u*130,b+u*130]).buffer(.5,cap_style=2))
        closure=op.get('opening',{}).get('frame_closure_geometry')
        if closure:barriers.append(mm_geometry(shape(closure),scale))
        opening=op.get('opening',{})
        if use_source_opening_voids and opening.get('geometry')and opening.get('status')in('two_pdf_jamb_faces','two_source_frame_faces_without_structural_jamb_confirmation'):
            barriers.append(mm_geometry(shape(opening['geometry']),scale))
        for jamb in op['jambs']:
            frame=mm_geometry(shape(jamb['geometry']),scale)
            start,finish=nearest_points(frame,host)
            if start.distance(finish)<=85:
                barriers.append(LineString([start,finish]).buffer(1,cap_style=3))
    # Source-derived facade openings are topology barriers, not plaster hosts.
    for bay in data.get('facade_bays',[]):
        r=bay['original_region_pdf_pt'];plane=bay['host_plane_pdf_pt']
        a,b=np.array([(plane,r[1]),(plane,r[3])]if bay['axis']=='y'else[(r[0],plane),(r[2],plane)])*scale
        u=(b-a)/np.linalg.norm(b-a)
        barriers.append(LineString([a-u*5,b+u*5]).buffer(1,cap_style=2))
    for assembly in data.get('ground_floor_glazing_assemblies',[]):
        if assembly.get('facade_context')=='facade_two_sided':
            barriers.append(mm_geometry(LineString(assembly['axis_pdf']),scale).buffer(1,cap_style=2))
    barriers.extend(mm_geometry(shape(g),scale).buffer(.5,cap_style=3)for g in extra_source_barriers)
    extent=mm_geometry(box(*crop),scale)
    frame_shapes=[mm_geometry(shape(j['geometry']),scale)for op in frames for j in op['jambs']]
    obstacle=unary_union([host,*barriers,*frame_shapes])
    free=extent.difference(obstacle.buffer(.2,join_style=2))
    prepare(host);prepare(extent)
    cells=[q for q in getattr(free,'geoms',[free])if q.geom_type=='Polygon']
    for cell in cells:prepare(cell)
    from room_schedule import valid_id,normalized
    public_ids={r['id']for r in rooms}
    all_labels={}
    for row in data.get('_plan_spans',[]):
        id=normalized(row['text'])
        if (valid_id(id)and not id.isdigit())or id in public_ids:
            b=row['bbox'];all_labels.setdefault(id,[]).append(Point((b[0]+b[2])/2*scale,(b[1]+b[3])/2*scale))
    subdivision=[];structural_subdivision=[]
    if context:
        excluded={(r['source_path'],r['part'])for r in data['door_lines']}|context.tag_keys
        excluded.update(tuple(q)for op in frames for jamb in op['jambs']for q in jamb['source_parts'])
        for index,(row,line)in enumerate(zip(context.items,context.lines),1):
            if index%500==0:report('Отбор исходных границ',index,len(context.items))
            width=context.raw[row['key']].get('width_pdf_pt',0)
            if row['key']in excluded or not .23<=width<=1:continue
            # A line wholly covered by material cannot subdivide the free
            # space (which already excludes a larger .2 mm host buffer).
            # This removes hatch work without changing any room boundary.
            if host.covers(line)or not extent.intersects(line):continue
            subdivision.append(line)
            if width>=.27:structural_subdivision.append(line)
    subdivision_cache={};label_cache={};exterior_cache={}
    for room_index,room in enumerate(rooms,1):
        report('Границы помещений',room_index,len(rooms))
        matched=[q for q in cells if q.covers(Point(np.array(room['label_pdf'])*scale))]
        if len(matched)!=1:room.update(topology_status='missing_room_cell');continue
        cell=matched[0];key=cell.wkb
        if key not in label_cache:
            label_cache[key]=[k for k,points in all_labels.items()if any(cell.covers(point)for point in points)]
            exterior_cache[key]=cell.distance(extent.boundary)<.5
        labels=label_cache[key]
        method='material_faces_door_blocks_and_pdf_facade_barriers'
        # An exterior component is not an established room. Thin annotation
        # or furniture strokes cannot manufacture a room inside that leak.
        source_lines=structural_subdivision if exterior_cache[key]else subdivision
        if len(labels)>1 and source_lines and room.get('scheduled_area_m2'):
            key=cell.wkb
            if key not in subdivision_cache:
                prepare(cell)
                clipped=[]
                for line_index,q in enumerate(source_lines,1):
                    if line_index%500==0:report('Проверка линий границ',line_index,len(source_lines))
                    if cell.intersects(q):clipped.append(q.intersection(cell))
                report('Объединение исходных границ',len(source_lines),len(source_lines))
                network=unary_union(clipped)
                split=cell.difference(network.buffer(.5,cap_style=2,join_style=2))
                subdivision_cache[key]=[q for q in getattr(split,'geoms',[split])if q.geom_type=='Polygon']
            alternatives=[q for q in subdivision_cache[key]if q.covers(Point(np.array(room['label_pdf'])*scale))]
            if len(alternatives)==1 and(not area_gated_subdivision or abs(alternatives[0].area/1e6-room['scheduled_area_m2'])<=room['scheduled_area_m2']*.15):
                cell=alternatives[0];labels=[k for k,points in all_labels.items()if any(cell.covers(point)for point in points)]
                method='source_wall_line_subdivision_with_explication_area_crosscheck'
        private=[k for k in labels if k not in public_ids]
        exterior=cell.distance(extent.boundary)<.5
        room.update(geometry=pdf_geometry(cell,scale),cell_label_ids=labels,
                    topology_status='leaks_outside_or_private'if exterior or private else
                      'multiple_public_rooms_require_review'if len(labels)>1 else'single_public_room_cell',
                    topology_area_m2=cell.area/1e6,topology_method=method)
    return host


def source_strokes(page,crop):
    from pdf_graphics_state import clip_strokes
    rows=[];region=p.fitz.Rect(crop)
    for sid,d in enumerate(page.get_drawings()):
        if d['type']not in('s','fs')or not p.isgray(d.get('color'),0)or not p.overlaps(region,p.displayed_rect(page,d['rect'])):continue
        native=[]
        for part,path in enumerate(p.path_parts(page,d,1,(0,0))):
            pts=[(v.x,-v.y)for v in path.flattening(.001)]
            if len(pts)>1:native.append({'source_path':sid,'part':part,'points':pts,'closed':path.is_closed,'width_pdf_pt':d['width']})
        rows.extend(clip_strokes(page,sid,native))
    return rows
