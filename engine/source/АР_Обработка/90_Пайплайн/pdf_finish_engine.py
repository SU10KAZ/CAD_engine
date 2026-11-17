"""PDF-only layer-stack and existing-finish recognition. No CAD teacher at runtime."""
from __future__ import annotations
import collections
import json
import math
import re
from pathlib import Path
import pipeline  # Configures the project's local geometry dependencies.
import numpy as np
from shapely.geometry import LineString,Point,Polygon,shape,mapping
from shapely.affinity import scale as scale_shape
from shapely.ops import unary_union,nearest_points
from shapely.strtree import STRtree
from shapely import get_parts

TEMPLATE_DIR=Path(__file__).resolve().parent/'templates'
STACK=json.loads((TEMPLATE_DIR/'c112-layer-stack-v1.json').read_text(encoding='utf-8'))
FINISH=json.loads((TEMPLATE_DIR/'existing-plaster-20-v1.json').read_text(encoding='utf-8'))
CONTEXT=json.loads((TEMPLATE_DIR/'thin-contour-context-v1.json').read_text(encoding='utf-8'))


def unit(a,b):
    v=np.array(b,dtype=float)-a;return v/np.linalg.norm(v)


def frame_polygon(u,n,start,end,low,high):
    return Polygon([u*a+n*b for a,b in((start,low),(end,low),(end,high),(start,high))])


def pdf_geometry(geometry,scale):
    return mapping(scale_shape(geometry,xfact=1/scale,yfact=1/scale,origin=(0,0)))


class PDFContext:
    def __init__(self,strokes,spans,scale):
        self.scale=scale;self.raw={};self.items=[];self.tag_keys=set();self.axis_cache={};self.door_hinges=[]
        self.spans=[{**s,'polygon':scale_shape(Polygon([(s['bbox'][0],s['bbox'][1]),(s['bbox'][2],s['bbox'][1]),
                       (s['bbox'][2],s['bbox'][3]),(s['bbox'][0],s['bbox'][3])]),xfact=scale,yfact=scale,origin=(0,0))}for s in spans]
        self.lift_labels=[s for s in self.spans if re.search(r'Лф\s*[-–]',s['text'],re.I)]
        room_labels=[s for s in self.spans if re.fullmatch(r'\d+[-–]\d+[/.]\d+',s['text'].replace(' ',''))]
        for row in strokes:
            key=(row['source_path'],row['part']);pts=np.array(row['points'],dtype=float)*scale
            self.raw[key]={**row,'points_mm':pts}
            if row.get('closed')and len(pts)>=4:
                poly=Polygon(pts)
                if poly.is_valid and poly.area>0 and max(poly.bounds[2]-poly.bounds[0],poly.bounds[3]-poly.bounds[1])<=CONTEXT['room_mark_max_size_mm']:
                    if poly.area/poly.minimum_rotated_rectangle.area>.98 and any(poly.covers(s['polygon'].centroid)for s in room_labels):self.tag_keys.add(key)
            for segment,(a,b)in enumerate(zip(pts,pts[1:])):
                length=float(np.linalg.norm(b-a))
                if length<4:continue
                self.items.append({'key':key,'segment':segment,'a':a,'b':b,'length':length,'direction':(b-a)/length})
        self.lines=[LineString([q['a'],q['b']])for q in self.items];self.tree=STRtree(self.lines)
        endpoints=np.array([q[k]for q in self.items for k in('a','b')]);self.bounds=(*endpoints.min(axis=0),*endpoints.max(axis=0))

    def near(self,geometry):
        return [(self.items[int(i)],self.lines[int(i)])for i in self.tree.query(geometry)]

    def straight_raw(self,key):
        row=self.raw.get(key)
        if not row:return None
        pts=row['points_mm']
        if row.get('closed')or np.linalg.norm(pts[-1]-pts[0])<1:return None
        line=LineString([pts[0],pts[-1]])
        if max(line.distance(Point(q))for q in pts)>.5:return None
        return line

    def axis_dash(self,key):
        raw=self.straight_raw(key)
        if raw is None:return None
        a,b=np.array(raw.coords[0]),np.array(raw.coords[-1]);u=unit(a,b)
        if u[0]<-1e-8 or(abs(u[0])<1e-8 and u[1]<0):u=-u
        n=np.array([-u[1],u[0]]);offset=float(a@n)
        cache=(round(math.atan2(u[1],u[0]),5),round(offset/.5))
        if cache not in self.axis_cache:
            corners=[(x,y)for x in(self.bounds[0],self.bounds[2])for y in(self.bounds[1],self.bounds[3])]
            lo=min(np.array(q)@u for q in corners);hi=max(np.array(q)@u for q in corners)
            full=LineString([u*lo+n*offset,u*hi+n*offset]);intervals={}
            for row,line in self.near(full.buffer(.5)):
                if abs(float(row['direction']@n))>.0002 or max(abs(float(row[k]@n)-offset)for k in('a','b'))>.5:continue
                first,last=sorted((float(row['a']@u),float(row['b']@u)))
                token=(round(first/.5),round(last/.5));intervals.setdefault(token,{'a':first,'b':last,'length':last-first,'keys':set()})['keys'].add(row['key'])
            intervals=list(intervals.values());members=set()
            long=[r for r in intervals if r['length']>=CONTEXT['axis_long_dash_min_mm']]
            tried=[]
            for seed in long:
                length=seed['length']
                if any(abs(length-v)<length*.015 for v in tried):continue
                tried.append(length);group=sorted([r for r in long if abs(r['length']-length)<length*.015],key=lambda r:r['a'])
                for first,second,third in zip(group,group[1:],group[2:]):
                    periods=[second['a']-first['a'],third['a']-second['a']]
                    if min(periods)<=length or abs(periods[0]-periods[1])>max(periods)*CONTEXT['axis_period_relative_tolerance']:continue
                    short_pairs=[]
                    for left,right in((first,second),(second,third)):
                        choices=[s for s in intervals if .01*length<=s['length']<=.15*length and s['a']>left['b']+50 and s['b']<right['a']-50
                                 and abs((s['a']-left['b'])-(right['a']-s['b']))<length*.03]
                        if not choices:break
                        short_pairs.append(min(choices,key=lambda s:abs(s['a']-left['b']-right['a']+s['b'])))
                    if len(short_pairs)==2 and abs(short_pairs[0]['length']-short_pairs[1]['length'])<length*.02:
                        for row in(first,second,third,*short_pairs):members.update(row['keys'])
            self.axis_cache[cache]=members
        if key in self.axis_cache[cache]:return {'method':'collinear_long_short_dash_sequence','source_parts':[list(q)for q in sorted(self.axis_cache[cache])]}
        return None

    def lift_profile(self,key,host=None):
        raw=self.straight_raw(key)
        if raw is None or not CONTEXT['lift_profile_length_mm'][0]<=raw.length<=CONTEXT['lift_profile_length_mm'][1]:return None
        a,b=np.array(raw.coords[0]),np.array(raw.coords[-1]);u=unit(a,b);n=np.array([-u[1],u[0]])
        for label in self.lift_labels:
            center=np.array(label['polygon'].centroid.coords[0]);along=float((center-a)@u)
            if not 60<along<raw.length-60 or raw.distance(Point(center))>CONTEXT['lift_label_max_distance_mm']:continue
            for row,line in self.near(raw.buffer(101)):
                if row['key']==key or abs(float(row['direction']@n))>.001:continue
                if host is not None and line.intersection(host.buffer(1)).length>line.length*.1:continue
                offsets=[float((row[k]-a)@n)for k in('a','b')]
                gap=abs(sum(offsets)/2)
                if not 5<=gap<=100 or max(offsets)-min(offsets)>.5:continue
                overlap=sorted(float((row[k]-a)@u)for k in('a','b'))
                if overlap[0]<80 and overlap[1]>raw.length-80:
                    return {'method':'lift_identifier_and_paired_full_width_profile','text':label['text'],
                            'parallel_source_part':list(row['key']),'profile_gap_mm':gap}
        return None

    def terminal_support(self,key):
        raw=self.straight_raw(key)
        if raw is None:return []
        u=unit(np.array(raw.coords[0]),np.array(raw.coords[-1]));evidence=[]
        for point in(raw.coords[0],raw.coords[-1]):
            hits=[]
            for row,line in self.near(Point(point).buffer(FINISH['junction_tolerance_mm'])):
                if row['key']==key or abs(float(row['direction']@u))>.4:continue
                distance=line.distance(Point(point))
                if distance<=FINISH['junction_tolerance_mm']:hits.append((distance,row['key']))
            if hits:evidence.append({'endpoint':list(point),'junction_source_part':list(min(hits)[1]),'distance_mm':min(hits)[0]})
            else:
                hinges=[(math.dist(point,q['point_mm']),q)for q in self.door_hinges]
                if hinges and min(d for d,q in hinges)<=FINISH['opening_termination_max_hinge_distance_mm']:
                    distance,hinge=min(hinges,key=lambda q:q[0])
                    evidence.append({'endpoint':list(point),'method':'recognized_pdf_door_opening','door_id':hinge['door_id'],
                                     'arc_source':hinge.get('arc_source'),'distance_mm':distance})
        return evidence


def covered_length(intervals,lo,hi):
    """Length of [lo, hi] covered by the union of the intervals."""
    parts=[(max(a,lo),min(b,hi))for a,b in intervals if min(b,hi)>max(a,lo)]
    return unary_union([LineString([(a,0),(b,0)])for a,b in parts]).length if parts else 0.0


def stack_spans(interfaces,start,end):
    """Spans of a 50 mm core (positions along it, mm) to test as a C112 stack.

    The whole core when each of the six interfaces covers it (minimum_interface_coverage). Otherwise a door or another
    opening cuts the boards: the runs where all six interfaces are drawn at once, gaps up to segment_gap_mm closed (path
    fragmentation, a crossing line), each at least minimum_length_mm long. A run is then tested like a whole core, with
    the same gaps closed in its interface coverage (detect_stacks)."""
    if all(covered_length(rows,start,end)>=STACK['minimum_interface_coverage']*(end-start)for rows in interfaces):return [(start,end)]
    common=None
    for rows in interfaces:
        line=unary_union([LineString([(max(a,start),0),(min(b,end),0)])for a,b in rows if min(b,end)>max(a,start)])
        common=line if common is None else common.intersection(line)
        if common.is_empty:return []
    gap=STACK['segment_gap_mm']/2;runs=[]
    merged=common.buffer(gap,cap_style='square')
    for part in getattr(merged,'geoms',[merged]):
        if part.is_empty:continue
        lo,hi=max(part.bounds[0]+gap,start),min(part.bounds[2]-gap,end)
        if hi-lo>=STACK['minimum_length_mm']:runs.append((lo,hi))
    return sorted(runs)


def detect_stacks(white_fills,hatch_index,context,scale):
    assemblies=[];used=set()
    for fill in white_fills:
        # One source path may hold several cores (subpaths of one fill on both sides of a door): each part is tested as a
        # core. The fill is a C112 fill only when every part of it is one; otherwise it stays what it was (masonry tests).
        parts=get_parts(shape(fill['geometry']));found=[];keys=set();cores=set()
        for part_index,source in enumerate(parts):
            poly=scale_shape(source,xfact=scale,yfact=scale,origin=(0,0))
            if poly.geom_type!='Polygon' or poly.area<=0:continue
            rectangle=poly.minimum_rotated_rectangle
            if poly.area/rectangle.area<.98:continue
            corners=list(rectangle.exterior.coords);edges=[(np.array(a),np.array(b),math.dist(a,b))for a,b in zip(corners,corners[1:])]
            long=max(edges,key=lambda e:e[2]);width=min(e[2]for e in edges)
            if abs(width-STACK['core_width_mm'])>STACK['width_tolerance_mm']or long[2]<STACK['minimum_length_mm']:continue
            u=(long[1]-long[0])/long[2]
            if u[0]<-1e-8 or(abs(u[0])<1e-8 and u[1]<0):u=-u
            n=np.array([-u[1],u[0]]);pts=np.array(poly.exterior.coords);along=pts@u;across=pts@n
            start,end=float(min(along)),float(max(along));low,high=float(min(across)),float(max(across))
            expected=[low-25,low-12.5,low,high,high+12.5,high+25]
            near=context.near(frame_polygon(u,n,start-2,end+2,expected[0]-2,expected[-1]+2));supports=[]
            for value in expected:
                rows=[]
                for row,line in near:
                    projected=[float(row[k]@n)for k in('a','b')]
                    if abs(float(row['direction']@n))>.001 or max(abs(v-value)for v in projected)>.5:continue
                    a,b=sorted(float(row[k]@u)for k in('a','b'));a,b=max(a,start),min(b,end)
                    if b>a:rows.append({'key':row['key'],'interval':(a,b),'value':sum(projected)/2})
                supports.append(rows)
            part_found=[];part_keys=set();spanned=0.0
            for lo,hi in stack_spans([[s['interval']for s in rows]for rows in supports],start,end):
                interfaces=[];whole=(lo,hi)==(start,end);close=0 if whole else STACK['segment_gap_mm']/2
                for rows in supports:
                    inside=[s for s in rows if s['interval'][1]>lo and s['interval'][0]<hi]
                    # A run of a split core closes the same small gaps that did not split it (stack_spans).
                    coverage=covered_length([(s['interval'][0]-close,s['interval'][1]+close)for s in inside],lo,hi)/max(hi-lo,1e-8)
                    if coverage<STACK['minimum_interface_coverage']:break
                    interfaces.append({'position_mm':float(np.median([s['value']for s in inside])),
                                       'coverage':coverage,'source_parts':[list(s['key'])for s in inside]})
                if len(interfaces)!=6:continue
                observed=[b['position_mm']-a['position_mm']for a,b in zip(interfaces,interfaces[1:])]
                if any(abs(a-b)>STACK['width_tolerance_mm']for a,b in zip(observed,[12.5,12.5,50,12.5,12.5])):continue
                core=source if whole else source.intersection(shape(pdf_geometry(frame_polygon(u,n,lo,hi,low-1,high+1),scale)))
                hatch=hatch_index.clips(core,1/scale)
                if len(hatch)<2:continue
                bands=[]
                for index,(left,right)in enumerate(zip(interfaces,interfaces[1:])):
                    bands.append({'role':'frame_zone'if index==2 else'board','geometry':pdf_geometry(frame_polygon(u,n,lo,hi,left['position_mm'],right['position_mm']),scale),
                                  'width_mm':observed[index],'source_interfaces':interfaces[index:index+2]})
                part_keys.update(tuple(k)for interface in interfaces for k in interface['source_parts']);spanned+=hi-lo
                part_found.append({'template_id':STACK['id'],'source_fill':fill['source_path'],
                                   'interfaces':interfaces,'bands':bands,'length_mm':hi-lo,'hatch_lines':hatch,
                                   'infill_material':None,'core_role':'frame zone','quantity_release_allowed':False,
                                   **({}if whole else{'core_span_mm':[lo-start,hi-start],'core_length_mm':end-start}),
                                   **({'source_fill_part':part_index}if len(parts)>1 else{})})
            # The runs must cover the core but for openings and corners: a core with C112 on a small part of it is
            # something else on the rest, and the whole fill keeps its former classification.
            if part_found and spanned>=STACK['min_core_coverage']*(end-start):
                found+=part_found;keys|=part_keys;cores.add(part_index)
        if len(cores)<len(parts):continue
        used.update(keys)
        for stack in found:assemblies.append({'id':f'PDF_STACK_{len(assemblies)+1:03}',**stack})
    return assemblies,used


def recognize(white_fills,hatch_index,black_strokes,wall_region,thin_candidates,spans,scale,prepared=None,door_hinges=()):
    if prepared is None:
        context=PDFContext(black_strokes,spans,scale)
        assemblies,stack_keys=detect_stacks(white_fills,hatch_index,context,scale)
    else:context,assemblies,stack_keys=prepared
    context.door_hinges=list(door_hinges)
    host=scale_shape(wall_region,xfact=scale,yfact=scale,origin=(0,0));boundary=host.boundary
    classified=[];plaster=[];remaining=[];excluded=[]
    for index,row in enumerate(thin_candidates,1):
        key=(row['source_path'],row['part']);line=LineString(np.array(row['points'])*scale)
        result={**row,'candidate_id':f'Т{index:02}','pdf_evidence':{},'classification':'unresolved'}
        if key in stack_keys:result.update(classification='c112_board_interfaces',pdf_evidence={'method':'member_of_six_interface_compound_stack'})
        elif key in context.tag_keys:result.update(classification='room_tag_not_finish',pdf_evidence={'method':'closed_frame_enclosing_room_identifier'})
        else:
            axis=context.axis_dash(key)
            if axis:result.update(classification='grid_annotation_not_finish',pdf_evidence=axis)
            else:
                lift=context.lift_profile(key,host)
                if lift:result.update(classification='lift_profile_not_finish',pdf_evidence=lift)
        if result['classification']=='unresolved'and abs(row['gap_mm']-FINISH['thickness_mm'])<=FINISH['thickness_tolerance_mm']:
            center=line.interpolate(.5,normalized=True);base=nearest_points(center,boundary)[1]
            vector=np.array(base.coords[0])-center.coords[0];normal_gap=float(np.linalg.norm(vector))
            source=np.array(line.coords);shifted=LineString(source+vector)
            coverage=1-shifted.difference(boundary.buffer(FINISH['base_tolerance_mm'])).length/line.length
            terminals=context.terminal_support(key)
            if abs(normal_gap-20)<=1 and coverage>=FINISH['minimum_base_coverage']and len(terminals)==2:
                region=Polygon([source[0],source[-1],source[-1]+vector,source[0]+vector]).difference(host)
                result.update(classification='plaster_20',pdf_evidence={'method':'parallel_host_boundary_and_two_source_junctions',
                    'base_coverage':coverage,'gap_mm':normal_gap,'terminals':terminals},template_id=FINISH['id'])
                plaster.append({**result,'geometry':pdf_geometry(region,scale),'binder':None,'work_scope_confirmed':False})
        classified.append(result)
        if result['classification']=='unresolved':remaining.append(row)
        elif result['classification']in('room_tag_not_finish','grid_annotation_not_finish','lift_profile_not_finish'):excluded.append(result)
    return {'assemblies':assemblies,'plaster':plaster,'classified':classified,'remaining':remaining,'excluded':excluded,
            'counts':dict(collections.Counter(row['classification']for row in classified)),
            'runtime_inputs':['PDF vectors','PDF text','PDF-derived host geometry','PDF dimension calibration','local geometric templates'],
            'native_cad_required':False}
