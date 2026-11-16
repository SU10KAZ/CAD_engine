"""Recover source hatched wall strips from their two actual longitudinal faces.

Interior grid/hatch fragments cannot cut material into artificial holes. Door
gaps remain gaps where either source face is absent. New ends need an original
cap or independently recognized source material boundary.
"""
import math
import numpy as np
from shapely.geometry import LineString,shape,mapping,Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts
from area_geometry import area_part


def merge(intervals,tol):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]+tol:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out


def detect(underlays,strokes,scale,excluded,skip_ids=(),grid_mm=0):
    # No monolith or insulation on the sheet is an empty area with an empty boundary, not a collection without one.
    excluded,_=area_part(excluded);excluded_boundary=excluded.boundary
    lines=[];refs=[];all_segments=[]
    for row in strokes:
        black=row.get('color')is None or max(abs(v)for v in row['color'])<.018
        for segment,(a,b)in enumerate(zip(row['points'],row['points'][1:])):
            line=LineString([a,b]);length=line.length*scale
            if length<5:continue
            all_segments.append((row,line))
            if black:lines.append(line);refs.append([row['source_path'],row['part']])
    if not lines:return [],{'status':'no_source_outline'}
    tree=STRtree(lines);tex_tree=STRtree([g for row,g in all_segments]);skip=set(skip_ids);result=[]
    tol=max(.25,min(5,grid_mm*.75))/scale
    for row in underlays:
        if row['source_path']in skip:continue
        domain=shape(row['geometry']).difference(excluded);selected=[];hatches=[];sources=set()
        for g in get_parts(domain):
            if g.geom_type!='Polygon'or g.area*scale**2<3000:continue
            rect=g.minimum_rotated_rectangle
            if rect.area==0 or g.area/rect.area<.985:continue
            pts=list(rect.exterior.coords);edges=[(np.array(b)-a,math.dist(a,b))for a,b in zip(pts,pts[1:])]
            vec,L=max(edges,key=lambda q:q[1]);short=min(q[1]for q in edges)
            if not 30<=short*scale<=600 or L*scale<350:continue
            u=vec/L;n=np.array([-u[1],u[0]]);a=np.array(pts[0]);coords=np.array(pts)-a
            lo,hi=float(min(coords@u)),float(max(coords@u));low,high=float(min(coords@n)),float(max(coords@n))
            contained=[]
            for i in tex_tree.query(g):
                r,line=all_segments[int(i)];v=np.array(line.coords[-1])-line.coords[0];length=line.length*scale
                if not 10<=length<=1000:continue
                angle=math.degrees(math.acos(min(1,abs(float(v@u))/line.length)))
                if not 35<=angle<=55 or line.intersection(g).length<line.length*.9:continue
                normal=(np.array(line.coords)-a)@n
                if float(np.ptp(normal))<short*.6:continue
                contained.append((r,line))
            if len(contained)<3 or sum(line.length*scale for r,line in contained)/(g.area*scale**2)<.002:continue
            intervals=[]
            for normal in(low,high):
                face=LineString([a+u*lo+n*normal,a+u*hi+n*normal]);covered=[]
                for i in tree.query(face.buffer(tol)):
                    line=lines[int(i)];v=np.array(line.coords[-1])-line.coords[0]
                    if abs(float(v@u))/line.length<.9999:continue
                    xy=np.array(line.coords)-a
                    if max(abs(xy@n-normal))>tol:continue
                    left,right=max(lo,float(min(xy@u))),min(hi,float(max(xy@u)))
                    if right>left:covered.append((left,right));sources.add(tuple(refs[int(i)]))
                intervals.append(merge(covered,tol))
            for first in intervals[0]:
                for last in intervals[1]:
                    left,right=max(first[0],last[0]),min(first[1],last[1])
                    if (right-left)*scale<150:continue
                    caps=[]
                    for x in(left,right):
                        cap=LineString([a+u*x+n*low,a+u*x+n*high]);ink=[excluded_boundary.intersection(cap.buffer(tol)),g.boundary.intersection(cap.buffer(tol))]
                        for i in tree.query(cap.buffer(tol)):
                            line=lines[int(i)];v=np.array(line.coords[-1])-line.coords[0]
                            if abs(float(v@u))/line.length>.025:continue
                            ink.append(line.intersection(cap.buffer(tol)));sources.add(tuple(refs[int(i)]))
                        caps.append(cap.intersection(unary_union(ink).buffer(tol)).length/max(cap.length,1e-12))
                    if min(caps)<.8:continue
                    strip=Polygon([a+u*x+n*y for x,y in((left,low),(right,low),(right,high),(left,high))]).intersection(g)
                    if strip.area*scale**2<3000:continue
                    clipped=[{**r,'points':list(cut.coords)}for r,line in contained for cut in get_parts(line.intersection(strip))if cut.geom_type=='LineString'and cut.length*scale>.5]
                    if not clipped:continue
                    selected.append(strip);hatches+=clipped
        if not selected:continue
        material=unary_union(selected)
        result.append({**row,'geometry':mapping(material),'hatch_lines':hatches,'source_boundary_parts':[list(q)for q in sorted(sources)],
            'nominal_width_mm':None,'measured_short_side_mm':None,'boundary_support_fraction':1,
            'geometry_source':'native_white_strip_with_two_source_faces_and_original_end_caps',
            'template_id':'source-hatched-strip-v1','material':'partition_candidate; project type and composition require confirmation',
            'source_grid_tolerance_mm':tol*scale,'quantity_release_allowed':False})
    return result,{'status':'source_longitudinal_wall_face_intervals','candidates':len(result),'door_gaps_bridged':False}
