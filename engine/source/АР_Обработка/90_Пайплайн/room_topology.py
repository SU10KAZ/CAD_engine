"""Source-supported topology closures at elevator portals, never new material.

Lift identifiers, paired source profiles and two actual wall contacts are required.
Area schedules cross-check the resulting rooms; they never generate a boundary.
"""
from __future__ import annotations
import math
import re
import pipeline
import numpy as np
from shapely.geometry import Point,LineString,shape,mapping
from shapely import prepare
from recognition_progress import report
from shapely.ops import unary_union
from shapely.strtree import STRtree
from architectural_geometry import mm_geometry,pdf_geometry


def polygons(value):
    if value.geom_type=='Polygon':return [value]
    return [q for part in getattr(value,'geoms',[])for q in polygons(part)]


def lines(value):
    if value.geom_type=='LineString':return [value]if value.length>1e-8 else[]
    return [q for part in getattr(value,'geoms',[])for q in lines(part)]


def paired_profile(key,raw,context):
    a,b=np.array(raw.coords[0]),np.array(raw.coords[-1]);u=(b-a)/raw.length;n=np.array([-u[1],u[0]])
    options=[]
    for row,line in context.near(raw.buffer(251)):
        if row['key']==key or abs(float(row['direction']@n))>.001:continue
        preliminary_gap=abs(float((np.array(line.coords[0])-a)@n))
        if not 5<=preliminary_gap<=250:continue
        line,parts=collinear_profile_run(line,context)
        first,last=np.array(line.coords[0]),np.array(line.coords[-1])
        normal=[float((q-a)@n)for q in (first,last)]
        gap=abs(sum(normal)/2);projection=sorted(float((q-a)@u)for q in (first,last))
        if not 5<=gap<=250 or max(normal)-min(normal)>.5:continue
        overlap=min(raw.length,projection[1])-max(0,projection[0])
        if overlap<max(900,raw.length*.5):continue
        options.append((gap,list(row['key']),line,parts))
    return min(options,key=lambda q:(q[0],q[1]))if options else None


def collinear_profile_run(raw,context):
    a,b=np.array(raw.coords[0]),np.array(raw.coords[-1]);u=(b-a)/raw.length;n=np.array([-u[1],u[0]])
    rows=[]
    ray=LineString([a-u*700,b+u*700])
    for row,line in context.near(ray.buffer(.5)):
        if row['key']in context.tag_keys:continue
        if abs(float(row['direction']@n))>.001 or max(abs(float((row[k]-a)@n))for k in ('a','b'))>.5:continue
        lo,hi=sorted(float((row[k]-a)@u)for k in ('a','b'))
        rows.append((lo,hi,row['key']))
    intervals=[]
    for lo,hi,key in sorted(rows):
        if intervals and lo<=intervals[-1][1]+.5:
            prev=intervals[-1];prev[1]=max(prev[1],hi);prev[2].add(key)
        else:intervals.append([lo,hi,{key}])
    matches=[q for q in intervals if q[0]<=.5 and q[1]>=raw.length-.5]
    if len(matches)!=1:return raw,[]
    lo,hi,keys=matches[0]
    if hi-lo>3600:return raw,[]
    return LineString([a+u*lo,a+u*hi]),[list(q)for q in sorted(keys)]


def source_gap(raw,host,max_extension_mm=300,*,host_inner=None):
    a,b=np.array(raw.coords[0]),np.array(raw.coords[-1]);middle=(a+b)/2;u=(b-a)/raw.length
    if host_inner is None:host_inner=host.buffer(-.1)
    if host_inner.covers(Point(middle)):return None
    radius=raw.length/2+max_extension_mm
    ray=LineString([middle-u*radius,middle+u*radius])
    intervals=[sorted(float((np.array(q)-middle)@u)for q in line.coords)for line in lines(ray.intersection(host))]
    left=max((q[-1]for q in intervals if q[-1]<=.1),default=None)
    right=min((q[0]for q in intervals if q[0]>=-.1),default=None)
    if left is None or right is None or not 600<=right-left<=3000:return None
    overlap=min(raw.length/2,right)-max(-raw.length/2,left)
    if overlap<(right-left)*.85:return None
    closure=LineString([middle+u*left,middle+u*right])
    if host_inner.intersects(closure)and closure.intersection(host_inner).length>.5:return None
    return closure


def detect_lift_portals(data,context):
    scale=context.scale;regions=[];refs=[]
    for layer in ('monolith','masonry','compound_boards','compound_core'):
        for row in data.get(layer,[]):
            regions.append(mm_geometry(shape(row['geometry']),scale));refs.append({'layer':layer,**({'source_path':row['source_path']}if 'source_path'in row else{})})
    host=unary_union(regions);tree=STRtree(regions)
    public_labels=[Point(np.array(q['label_pdf'])*scale)for q in data['common_rooms']]
    all_room_labels=[q['polygon'].centroid for q in context.spans if re.fullmatch(r'\d+[-–]\d+[/.]\d+',q['text'].replace(' ',''))]
    results=[];diagnostics=[];host_inner=None
    for room_index,room in enumerate(data['common_rooms'],1):
        report('Лифтовые входы и границы МОП',room_index,len(data['common_rooms']))
        if 'geometry'not in room or room['topology_status']=='single_public_room_cell':continue
        cell=mm_geometry(shape(room['geometry']),scale);room_label=Point(np.array(room['label_pdf'])*scale)
        accepted_others=[mm_geometry(shape(q['geometry']),scale)for q in data['common_rooms']
            if q['id']!=room['id']and q.get('topology_status')=='single_public_room_cell'and 'geometry'in q]
        # The baseline can merge a shaft with an already separate vestibule.
        # Preserve that source-supported vestibule, rather than rejecting the
        # lift portal because its old component also contains the vestibule tag.
        if accepted_others:cell=cell.difference(unary_union(accepted_others))
        lift_labels=[q for q in context.lift_labels if cell.covers(q['polygon'].centroid)]
        for label in lift_labels:
            center=label['polygon'].centroid;candidates=[];counts={};gap_diagnostics=[]
            keys={row['key']for row,line in context.near(center.buffer(2000))}
            for key in sorted(keys):
                raw=context.straight_raw(key)
                if raw is None:continue
                raw,run_sources=collinear_profile_run(raw,context)
                if not 900<=raw.length<=3000:continue
                a,b=np.array(raw.coords[0]),np.array(raw.coords[-1]);u=(b-a)/raw.length
                along=float((np.array(center.coords[0])-a)@u)
                if not 60<along<raw.length-60 or raw.distance(center)>2000:continue
                pair=paired_profile(key,raw,context)
                if pair is None:continue
                pa,pb=np.array(pair[2].coords[0]),np.array(pair[2].coords[-1])
                pair_u=(pb-pa)/pair[2].length
                label_along_pair=float((np.array(center.coords[0])-pa)@pair_u)
                if not 60<label_along_pair<pair[2].length-60:continue
                counts['paired_profiles']=counts.get('paired_profiles',0)+1
                if host_inner is None:
                    host_inner=host.buffer(-.1);prepare(host_inner)
                closure=source_gap(raw,host,host_inner=host_inner)
                if closure is None:continue
                counts['wall_supported_gaps']=counts.get('wall_supported_gaps',0)+1
                split=polygons(cell.difference(closure.buffer(.5,cap_style=3)))
                shafts=[q for q in split if q.covers(center)]
                gap_diagnostics.append({'source_profile_part':list(key),'closure':pdf_geometry(closure,scale),
                    'component_areas_m2':[q.area/1e6 for q in split],
                    'label_component_area_m2':shafts[0].area/1e6 if len(shafts)==1 else None,
                    'public_labels_in_lift_component':[r['id']for r,pt in zip(data['common_rooms'],public_labels)if len(shafts)==1 and shafts[0].covers(pt)],
                    'lift_labels_in_component':[q['text']for q in lift_labels if len(shafts)==1 and shafts[0].covers(q['polygon'].centroid)]})
                if len(shafts)!=1:continue
                shaft=shafts[0]
                if any(shaft.covers(q)for q in [*public_labels,*all_room_labels]):continue
                if sum(shaft.covers(q['polygon'].centroid)for q in lift_labels)!=1:continue
                if not 1<=shaft.area/1e6<=20:continue
                if not any(q.covers(room_label)for q in split if q is not shaft):continue
                contacts=[]
                for endpoint in closure.coords:
                    point=Point(endpoint)
                    contacts.append([refs[int(i)]for i in tree.query(point.buffer(.5))if regions[int(i)].boundary.distance(point)<=.5])
                if not all(contacts):continue
                counts['isolates_lift_only']=counts.get('isolates_lift_only',0)+1
                candidates.append({'room_id':room['id'],'lift_label':label['text'],'label_bbox':label['bbox'],
                    'geometry':pdf_geometry(closure,scale),'source_profile_part':list(key),'paired_profile_part':pair[1],
                    'collinear_source_parts':run_sources,
                    'paired_collinear_source_parts':pair[3],
                    'profile_gap_mm':pair[0],'closure_span_mm':closure.length,'wall_contacts':contacts,
                    'isolated_lift_cell_area_m2':shaft.area/1e6,
                    'distance_to_public_room_label_mm':closure.distance(room_label),
                    'role':'topology_closure_at_elevator_portal','material':None,'separate_door_block_quantity':False,
                    'source_supported':True,'engineer_approved':False})
            diagnostics.append({'room_id':room['id'],'lift_label':label['text'],'candidate_counts':counts,'gap_diagnostics':gap_diagnostics})
            if candidates:
                # Prefer the profile facing the public room, after all source
                # and separation tests. This does not use the scheduled area.
                results.append(min(candidates,key=lambda q:(q['distance_to_public_room_label_mm'],q['profile_gap_mm'],q['source_profile_part'])))
    return {'portals':results,'diagnostics':diagnostics}


def refine_public_rooms(data,context,portals):
    scale=context.scale;results=[]
    for room in data['common_rooms']:
        if room.get('topology_status')=='single_public_room_cell'or'geometry'not in room:continue
        relevant=[q for q in portals if q['room_id']==room['id']]
        if not relevant:continue
        base=mm_geometry(shape(room['geometry']),scale)
        excluded=[q for q in data['common_rooms']if q['id']!=room['id']and q.get('topology_status')=='single_public_room_cell'and 'geometry'in q]
        domain=base.difference(unary_union([mm_geometry(shape(q['geometry']),scale)for q in excluded]))
        barriers=unary_union([mm_geometry(shape(q['geometry']),scale).buffer(.5,cap_style=3)for q in relevant])
        cells=polygons(domain.difference(barriers));label=Point(np.array(room['label_pdf'])*scale)
        selected=[q for q in cells if q.covers(label)]
        if len(selected)!=1:continue
        cell=selected[0]
        extra_public=[q['id']for q in data['common_rooms']if q['id']!=room['id']and cell.covers(Point(np.array(q['label_pdf'])*scale))]
        extra_lifts=[q['text']for q in context.lift_labels if cell.covers(q['polygon'].centroid)]
        other_room_labels=[q['text'].replace(' ','')for q in context.spans
            if re.fullmatch(r'\d+[-–]\d+[/.]\d+',q['text'].replace(' ',''))and q['text'].replace(' ','')!=room['id']and cell.covers(q['polygon'].centroid)]
        area=cell.area/1e6;scheduled=room.get('scheduled_area_m2')
        relative=abs(area/scheduled-1)if scheduled else None
        source_lifts=[q['text']for q in context.lift_labels if base.covers(q['polygon'].centroid)]
        all_portals={q['lift_label']for q in relevant}==set(source_lifts)
        passed=not extra_public and not other_room_labels and not extra_lifts and all_portals and relative is not None and relative<=.15
        results.append({'room_id':room['id'],'name':room['name'],'geometry':pdf_geometry(cell,scale),
            'source_topology_portals':relevant,'source_supported_other_room_exclusions':[q['id']for q in excluded if base.intersects(mm_geometry(shape(q['geometry']),scale))],
            'topology_area_m2':area,'scheduled_area_m2':scheduled,'area_relative_difference':relative,
            'area_was_used_to_generate_or_choose_boundary':False,
            'other_public_labels_in_cell':extra_public,'lift_labels_in_cell':extra_lifts,
            'other_room_labels_in_cell':other_room_labels,
            'all_source_lifts_have_portal_closures':all_portals,
            'source_geometry_checks_passed':passed,'status':'source_supported_room_cell_requires_review'if passed else'room_cell_diagnostics_only',
            'engineer_approved':False,'quantity_release_allowed':False,'material':None})
    return results
