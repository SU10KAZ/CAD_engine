"""Opposed source jamb cross-sections for offset-leaf swing symbols.

Every face retains its PDF boundary. Disconnected profile pieces remain separate;
no bounding rectangle, dilation or convex hull is exported as frame material.
"""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np
from shapely.geometry import Point,Polygon
from shapely.ops import unary_union,polygonize,transform
RULES=json.loads((Path(__file__).parent/'templates/door-source-frame-pair-v1.json').read_text(encoding='utf-8'))


def source_leaf_axis(leaf,context):
    known=leaf.get('leaf_geometry',{}).get('source_axis')
    if known is not None:return np.array(known)*[1,-1]
    if not 84<=leaf.get('sweep_deg',0)<=96:return None
    keys=leaf.get('leaf_sources',[leaf.get('leaf_source')]);segments=[]
    for key in keys:
        if key is None or tuple(key)not in context.raw:continue
        pts=context.raw[tuple(key)]['points_mm']
        for a,b in zip(pts,pts[1:]):
            v=b-a;length=np.linalg.norm(v)
            if length>=leaf['radius_mm']*.6:segments.append((a,b,v/length,length))
    center=np.array(leaf['center_mm'])*[1,-1]
    for first in sorted(segments,key=lambda q:-q[3]):
        for second in segments:
            u=first[2];n=np.array([-u[1],u[0]])
            if abs(float(second[2]@n))>.001:continue
            distance=abs(float((second[0]-first[0])@n))
            if not 8<=distance<=85:continue
            tip=max((np.array(q)*[1,-1]for q in leaf['endpoints_mm']),key=lambda q:abs(float((q-center)@u)))
            if float((tip-center)@u)<0:u=-u
            return u
    # A single radial leaf already required two independent host contacts.
    if leaf.get('leaf_geometry',{}).get('method')=='single_source_radial_line_and_two_host_contacts'and segments:
        u=segments[0][2];tip=max((np.array(q)*[1,-1]for q in leaf['endpoints_mm']),key=lambda q:abs(float((q-center)@u)))
        return u if float((tip-center)@u)>=0 else-u
    return None


def polygons(g):
    if g.geom_type=='Polygon':return [g]
    return [p for c in getattr(g,'geoms',[])for p in polygons(c)]


def frame_vertices(g):
    return [q for poly in polygons(g)for q in poly.exterior.coords]


def candidates(point,u,context,excluded):
    near=Point(point).buffer(RULES['search_radius_mm']);lines=[];rows=[]
    for row,line in context.near(near):
        if row['key']in excluded or row['length']>240 or not near.covers(line):continue
        dot=abs(float(row['direction']@u))
        if dot>.001 and abs(dot-1)>.001:continue
        lines.append(line);rows.append(row)
    result=[]
    for poly in polygonize(unary_union(lines)):
        rect=poly.minimum_rotated_rectangle;pts=list(rect.exterior.coords)
        sizes=sorted(math.dist(a,b)for a,b in zip(pts,pts[1:]))
        if not RULES['minimum_short_side_mm']<=sizes[0]<=110 or not RULES['minimum_long_side_mm']<=sizes[-1]<=180:continue
        if poly.area<RULES['minimum_face_area_mm2']or poly.area/rect.area<.45 or poly.interiors:continue
        if poly.distance(Point(point))>RULES['maximum_profile_distance_mm']:continue
        sources=[row['key']for row,line in zip(rows,lines)if line.difference(poly.boundary.buffer(.2)).length<.4]
        sources=sorted(set(sources))
        # A consolidated closed PDF outline is equivalent to several source
        # strokes only when it actually traces this face's boundary.
        closed=[k for k in sources if context.raw[k].get('closed')and
            Polygon(context.raw[k]['points_mm']).is_valid and
            Polygon(context.raw[k]['points_mm']).boundary.hausdorff_distance(poly.boundary)<.3]
        if len(sources)<3 and not closed:continue
        result.append({'polygon':poly,'source_parts':[list(k)for k in sources],
            'single_closed_source_outline':bool(closed),'distance_mm':poly.distance(Point(point))})
    return result


def match(a,b,u,context,excluded):
    n=np.array([-u[1],u[0]])
    first=candidates(a,u,context,excluded);last=candidates(b,u,context,excluded);pairs=[]
    def local(poly,origin,mirror):
        def tx(x,y,z=None):
            x=np.asarray(x)-origin[0];y=np.asarray(y)-origin[1]
            return mirror*(x*u[0]+y*u[1]),x*n[0]+y*n[1]
        return transform(tx,poly)
    for i,left in enumerate(first):
        l=local(left['polygon'],a,1)
        for j,right in enumerate(last):
            if set(map(tuple,left['source_parts']))&set(map(tuple,right['source_parts'])):continue
            r=local(right['polygon'],b,-1);error=l.hausdorff_distance(r)
            if error>RULES['mirror_hausdorff_tolerance_mm']:continue
            if abs(l.area-r.area)/max(l.area,r.area)>RULES['mirror_area_relative_tolerance']:continue
            pairs.append((error,left['distance_mm']+right['distance_mm'],i,j))
    selected=[];used_left=set();used_right=set()
    for error,distance,i,j in sorted(pairs):
        if i in used_left or j in used_right:continue
        selected.append((i,j,error));used_left.add(i);used_right.add(j)
    if not selected:return None
    output=[]
    for end,items,indices in((0,first,[i for i,j,e in selected]),(1,last,[j for i,j,e in selected])):
        faces=[items[i]for i in indices];g=unary_union([q['polygon']for q in faces])
        output.append({'polygon':g,'source_parts':[list(k)for k in sorted({tuple(k)for q in faces for k in q['source_parts']})],
            'method':'paired_source_profile_faces_reflected_across_opening',
            'template_id':RULES['id'],'source_faces':len(faces),'profile_gaps_filled':False,
            'maximum_mirror_error_mm':max(v[2]for v in selected)})
    return output
