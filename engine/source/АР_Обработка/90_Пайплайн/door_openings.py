"""PDF-supported opening voids and side-specific finish limits at door frames.

An opening is a void component of one door assembly, never wall/finish material.
All calculations use millimetres with y down. Stored geometries use PDF points.
"""
from __future__ import annotations
import math
import numpy as np
import pipeline
from shapely import make_valid
from shapely.geometry import Polygon,LineString,Point,shape,mapping
from shapely.affinity import scale as scale_shape
from shapely.ops import unary_union,nearest_points
from shapely.prepared import prep
from shapely.strtree import STRtree
from source_frame_pair import frame_vertices,polygons as frame_polygons
from recognition_progress import report


def mm(geometry,scale):
    region=scale_shape(geometry,xfact=scale,yfact=scale,origin=(0,0))
    if region.geom_type not in ('Polygon','MultiPolygon') or region.is_valid or not geometry.is_valid:
        return region
    # Scaling can collapse vertices separated by less than one machine
    # step. Repair only the millimetre working copy.
    polygonal=unary_union(frame_polygons(make_valid(region)))
    coordinate_step=max(math.ulp(value)for value in region.bounds)
    if polygonal.is_empty or abs(polygonal.area-geometry.area*scale**2)>8*coordinate_step*region.length:
        raise ValueError('Working polygon changed area during coordinate conversion')
    return polygonal
def pdf(geometry,scale):return mapping(scale_shape(geometry,xfact=1/scale,yfact=1/scale,origin=(0,0)))


def basis(op,scale):
    a,b=np.array(op['axis_pdf'],dtype=float)*scale;u=(b-a)/np.linalg.norm(b-a)
    return a,u,np.array([-u[1],u[0]])


def local_rectangle(a,u,n,lo,hi,low,high):
    return Polygon([a+u*x+n*y for x,y in((lo,low),(hi,low),(hi,high),(lo,high))])


def project(points,a,u,n):
    pts=np.array(points)-a
    return pts@u,pts@n


def source_frame_aperture(op,scale,host):
    """Gap between actual opposed frame faces, distinct from a wall rough hole."""
    if len(op['jambs'])!=2 or op.get('status')!='two_pdf_jamb_profiles':return None
    if not op.get('axis_evidence')and not all(j.get('method')=='closed_rectangular_or_rebated_jamb_at_pdf_door_endpoint'for j in op['jambs']):return None
    a,u,n=basis(op,scale);frames={j['end']:mm(shape(j['geometry']),scale)for j in op['jambs']}
    options={0:[],1:[]}
    for jamb in op['jambs']:
        end=jamb['end'];frame=frames[end];inward=u if end==0 else-u
        for poly in frame_polygons(frame):
            for ring in(poly.exterior,*poly.interiors):
                for p0,p1 in zip(ring.coords,list(ring.coords)[1:]):
                    line=LineString([p0,p1]);direction=(np.array(p1)-p0)/line.length if line.length else u
                    if line.length<4 or abs(float(direction@u))>.001:continue
                    mid=np.mean([p0,p1],axis=0)
                    if frame.covers(Point(mid+inward*.1))or not frame.covers(Point(mid-inward*.1)):continue
                    x,y=project(line.coords,a,u,n)
                    options[end].append((float(np.mean(x)),float(min(y)),float(max(y)),line,jamb['source_parts']))
    if not options[0]or not options[1]:return None
    pairs=[];inside=unary_union([host,*frames.values()]).buffer(-.1);inside_near=prep(inside)
    for left in options[0]:
        for right in options[1]:
            if max(abs(left[1]-right[1]),abs(left[2]-right[2]))>3:continue
            width=right[0]-left[0];depth=min(left[2],right[2])-max(left[1],right[1])
            if not 300<=width<=4000 or not 4<=depth<=300:continue
            ends=[sorted(row[3].coords,key=lambda q:float((np.array(q)-a)@n))for row in(left,right)]
            void=Polygon([ends[0][0],ends[1][0],ends[1][-1],ends[0][-1]])
            if not void.is_valid or inside_near.intersects(void)and void.intersection(inside).area>.5:continue
            pairs.append((-depth,width,left,right,void))
    if not pairs:return None
    _,width,left,right,void=min(pairs,key=lambda q:q[:2])
    low=(left[1]+right[1])/2;high=(left[2]+right[2])/2
    return {'role':'opening_void','material':None,'separate_quantity':False,'geometry':pdf(void,scale),
        'status':'two_source_frame_faces_without_structural_jamb_confirmation',
        'opening_basis':'source_frame_aperture; structural rough opening not inferred',
        'structural_jambs_confirmed':False,'rough_width_mm':None,'wall_depth_mm':None,
        'frame_aperture_width_mm':width,'frame_aperture_depth_mm':high-low,
        'local_u_interval_mm':[left[0],right[0]],'local_n_interval_mm':[low,high],
        'jamb_faces':[{'end':i,'geometry':pdf(row[3],scale),'source_frame_parts':row[4],
            'method':'original_frame_face_facing_the_clear_aperture'}for i,row in enumerate((left,right))],
        'method':'opposed_source_frame_faces_and_empty_gap; not a wall-depth assumption'}


def opening_components(data,frames,scale,*,width_max_mm=4000):
    material=[];source_regions=[]
    for key in('monolith','masonry','compound_boards','compound_core'):
        for row in data.get(key,[]):
            region=mm(shape(row['geometry']),scale);material.append(region)
            source_regions.append((key,row,region))
    source_tree=STRtree(material)
    host=unary_union(material);edges=[]
    core=host.buffer(-.1);core_near=prep(core)    # the inside of all walls: one for every pair of jambs
    for poly in getattr(host,'geoms',[host]):
        if poly.geom_type!='Polygon':continue
        # Boolean/PDF export can split one straight jamb into a long and a
        # sub-20-mm edge. Merge collinear vertices BEFORE filtering length.
        # This is only a search boundary; the original host remains unchanged
        # for provenance and for the void/material intersection check below.
        boundary=poly.simplify(.01,preserve_topology=True)
        for candidate in (poly,boundary):
            for ring in [candidate.exterior,*candidate.interiors]:
                edges.extend(LineString([a,b])for a,b in zip(ring.coords,list(ring.coords)[1:])if Point(a).distance(Point(b))>=20)
    tree=STRtree(edges);result=[]
    for index,op in enumerate(frames,1):
        report('Грани проёмов',index,len(frames))
        a,u,n=basis(op,scale);jambs=[];options=[]
        for jamb in op['jambs']:
            # This supplement proves frames, not the structural wall jambs.
            if op.get('source_closed_axis_evidence'):continue
            frame=mm(shape(jamb['geometry']),scale);fu,fn=project(frame_vertices(frame),a,u,n)
            outer=min(fu)if jamb['end']==0 else max(fu);candidates=[]
            for idx in tree.query(frame.buffer(180)):
                line=edges[int(idx)];pts=np.array(line.coords);direction=(pts[-1]-pts[0])/line.length
                if abs(float(direction@u))>.001:continue
                x,y=project(pts,a,u,n);value=float(np.mean(x))
                if (jamb['end']==0 and value>outer+1)or(jamb['end']==1 and value<outer-1):continue
                if abs(value-outer)>180 or max(y)-min(y)<50:continue
                overlap=min(max(y),max(fn))-max(min(y),min(fn))
                if overlap<15:continue
                candidates.append((frame.distance(line),abs(value-outer),-line.length,line,value,float(min(y)),float(max(y))))
            options.append((jamb,candidates))
        selected={jamb['end']:min(rows,key=lambda q:q[:3])for jamb,rows in options if rows}
        if len(options)==2 and all(rows for jamb,rows in options):
            by_end={jamb['end']:rows for jamb,rows in options}
            pairs=[]
            for left in by_end[0]:
                for right in by_end[1]:
                    low0,high0=left[5:7];low1,high1=right[5:7]
                    if max(abs(low0-low1),abs(high0-high1))>3:continue
                    if not 300<=right[4]-left[4]<=width_max_mm or not 50<=((high0-low0)+(high1-low1))/2<=1000:continue
                    ends=[]
                    for row in (left,right):ends.append(sorted(row[3].coords,key=lambda q:float((np.array(q)-a)@n)))
                    void=Polygon([ends[0][0],ends[1][0],ends[1][-1],ends[0][-1]])
                    if core_near.intersects(void)and void.intersection(core).area>.5:continue
                    # Keep material/junction breakpoints as alternatives: a
                    # long collinear T-junction is not the jamb's wall depth.
                    pairs.append((sum(q[0]for q in (left,right)),sum(q[1]for q in (left,right)),
                                  abs(low0-low1)+abs(high0-high1),left,right))
            if pairs:
                best=min(pairs,key=lambda q:q[:3]);selected={0:best[3],1:best[4]}
        for jamb,rows in options:
            if jamb['end']not in selected:continue
            _,_,_,line,value,low,high=selected[jamb['end']]
            source_refs=[]
            for idx in source_tree.query(line.buffer(.2)):
                layer,row,region=source_regions[int(idx)]
                if region.boundary.intersection(line.buffer(.2)).length<line.length*.5:continue
                ref={'layer':layer}
                if 'source_path'in row:ref['source_path']=row['source_path']
                if 'source_interfaces'in row:ref['source_interfaces']=row['source_interfaces']
                source_refs.append(ref)
            jambs.append({'end':jamb['end'],'geometry':pdf(line,scale),'position_u_mm':value,
                          'normal_interval_mm':[low,high],'source_wall_parts':source_refs,
                          'collinear_boundary_merge_tolerance_mm':.01,
                          'method':'external_pdf_host_face_parallel_to_opening_depth'})
        component={'role':'opening_void','material':None,'separate_quantity':False,'jamb_faces':jambs,
                   'geometry':None,'status':'jamb_faces_require_review','rough_width_mm':None,'wall_depth_mm':None}
        if len(jambs)==2:
            first,last=sorted(jambs,key=lambda q:q['end']);low0,high0=first['normal_interval_mm'];low1,high1=last['normal_interval_mm']
            width=last['position_u_mm']-first['position_u_mm'];low,high=(low0+low1)/2,(high0+high1)/2
            if max(abs(low0-low1),abs(high0-high1))>3:component['status']='unequal_wall_faces_require_review'
            elif not 300<=width<=width_max_mm or not 50<=high-low<=1000:component['status']='opening_dimensions_require_review'
            else:
                first_pts=sorted(np.array(shape(first['geometry']).coords)*scale,key=lambda q:float((q-a)@n))
                last_pts=sorted(np.array(shape(last['geometry']).coords)*scale,key=lambda q:float((q-a)@n))
                void=Polygon([first_pts[0],last_pts[0],last_pts[-1],first_pts[-1]])
                if core_near.intersects(void)and void.intersection(core).area>.5:component['status']='opening_crosses_host_requires_review'
                else:
                    component.update(geometry=pdf(void,scale),status='two_pdf_jamb_faces',rough_width_mm=width,
                        wall_depth_mm=high-low,local_u_interval_mm=[first['position_u_mm'],last['position_u_mm']],
                        local_n_interval_mm=[low,high],method='paired_parallel_source_jamb_faces_and_empty_structural_void')
        if component['geometry']is None and component['status']=='jamb_faces_require_review':
            aperture=source_frame_aperture(op,scale,host)
            if aperture:
                aperture['structural_jamb_evidence']={'status':component['status'],'jamb_faces':component['jamb_faces']}
                component=aperture
        if len(op['jambs'])==2:
            pts=[q for j in op['jambs']for q in frame_vertices(mm(shape(j['geometry']),scale))]
            fu,fn=project(pts,a,u,n)
            by_end={q['end']:q for q in jambs}
            lo=by_end.get(0,{}).get('position_u_mm',float(min(fu)))
            hi=by_end.get(1,{}).get('position_u_mm',float(max(fu)))
            # A functional closure across the opening separates the two room
            # sides. It is topology metadata, not a physical filled door panel.
            component['frame_closure_geometry']=pdf(local_rectangle(a,u,n,lo,hi,float(min(fn)),float(max(fn))),scale)
        result.append({**op,'opening':component})
    return result


def room_side(op,domain,scale):
    a,u,n=basis(op,scale)
    points=[q for j in op['jambs']for q in frame_vertices(mm(shape(j['geometry']),scale))]
    if not points:return None
    _,fn=project(points,a,u,n);center=(min(fn)+max(fn))/2
    middle=np.mean(np.array(op['axis_pdf'])*scale,axis=0)
    near=nearest_points(domain,Point(middle))[0]
    value=float((np.array(near.coords[0])-a)@n)
    if abs(value-center)<.5:value=float((np.array(domain.representative_point().coords[0])-a)@n)
    if abs(value-center)<.5:return None
    return -1 if value<center else 1


def near_frame_target(op,jamb,domain,scale):
    """Corner on the frame face visible from THIS room, never the far face."""
    side=room_side(op,domain,scale)
    if side is None:return None
    a,u,n=basis(op,scale);frame=mm(shape(jamb['geometry']),scale)
    pts=np.array(frame_vertices(frame));fu,fn=project(pts,a,u,n)
    front=float(min(fn)if side<0 else max(fn))
    indices=[i for i,v in enumerate(fn)if abs(v-front)<.01]
    index=min(indices,key=lambda i:fu[i])if jamb['end']==0 else max(indices,key=lambda i:fu[i])
    return {'point':Point(pts[index]),'side':side,'normal_limit_mm':front,'a':a,'u':u,'n':n,
            'frame_face':'room_facing','finish_rule':'follow_jamb_then_bend_to_near_frame_corner'}


def beyond_frame_length(line,target,tolerance_mm=.5):
    a,u,n=target['a'],target['u'],target['n'];pts=np.array(line.coords)
    xs,ys=project(pts,a,u,n);lo,hi=float(min(xs))-1,float(max(xs))+1
    limit=target['normal_limit_mm']
    if target['side']<0:
        low,high=limit+tolerance_mm,max(limit+tolerance_mm+1,float(max(ys))+1)
    else:
        low,high=min(limit-tolerance_mm-1,float(min(ys))-1),limit-tolerance_mm
    return line.intersection(local_rectangle(a,u,n,lo,hi,low,high)).length


def across_opening_length(line,op,jamb,target,scale,tolerance_mm=.5):
    opening=op.get('opening',{});void=opening.get('geometry')
    if void is None:return 0
    a,u,n=target['a'],target['u'],target['n']
    contact_u=float((np.array(target['point'].coords[0])-a)@u)
    lo,hi=opening['local_u_interval_mm'];low,high=opening['local_n_interval_mm']
    if jamb['end']==0:region=local_rectangle(a,u,n,contact_u+tolerance_mm,hi+1,low-1,high+1)
    else:region=local_rectangle(a,u,n,lo-1,contact_u-tolerance_mm,low-1,high+1)
    return line.intersection(region.intersection(mm(shape(void),scale).buffer(.5))).length


def clip_finish_surfaces(geometry,room,frames,scale):
    """Remove the part of a reveal behind the near frame face, per room side."""
    domain=mm(shape(room['geometry']),scale);result=geometry
    for op in frames:
        opening=op.get('opening',{});void=opening.get('geometry')
        if void is None or len(op['jambs'])!=2:continue
        if domain.distance(mm(LineString(op['axis_pdf']),scale))>200:continue
        side=room_side(op,domain,scale)
        if side is None:continue
        a,u,n=basis(op,scale);lo,hi=opening['local_u_interval_mm'];low,high=opening['local_n_interval_mm']
        pts=[q for j in op['jambs']for q in frame_vertices(mm(shape(j['geometry']),scale))];_,values=project(pts,a,u,n)
        front=float(min(values)if side<0 else max(values))
        if side<0:forbidden=local_rectangle(a,u,n,lo-1,hi+1,front+.5,max(high,front+1)+1)
        else:forbidden=local_rectangle(a,u,n,lo-1,hi+1,min(low,front-1)-1,front-.5)
        result=result.difference(forbidden.intersection(mm(shape(void),scale).buffer(1)))
    return result
