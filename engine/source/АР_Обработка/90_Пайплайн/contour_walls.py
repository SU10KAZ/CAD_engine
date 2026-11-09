"""Wall candidates from closed source contours with black diagonal texture.

For PDF conventions without white wall underlays / grey hatch paths. Faces are
polygonized from source ink, never invented between arbitrary parallel lines.
"""
from __future__ import annotations
import math
import json
from pathlib import Path
from shapely.geometry import LineString,Polygon,box,mapping
from shapely.ops import unary_union,polygonize
from shapely.strtree import STRtree
import pipeline as p
RULES=json.loads((Path(__file__).resolve().parent/'templates/black-hatched-closed-wall-v1.json').read_text(encoding='utf-8'))


def detect(strokes,scale,excluded):
    orth=[];refs=[];texture=[]
    for row in strokes:
        points=row['points']
        if len(points)==2:
            a,b=points;dx,dy=abs(a[0]-b[0]),abs(a[1]-b[1]);length=math.dist(a,b)*scale
            if min(dx,dy)>0 and abs(dx/dy-1)<.05 and 10<length<400:
                texture.append((row,LineString(points)))
        for a,b in zip(points,points[1:]):
            if math.dist(a,b)*scale>=20 and min(abs(a[0]-b[0]),abs(a[1]-b[1]))*scale<.2:
                orth.append(LineString([a,b]));refs.append((row['source_path'],row['part']))
    if not texture or not orth:return [],{'status':'no_source_contour_texture'}
    tree=STRtree(orth);ink=STRtree([q[1]for q in texture]);result=[]
    for polygon in polygonize(unary_union(orth)):
        area=polygon.area*scale*scale;effective=2*polygon.area/polygon.length*scale
        if area<RULES['minimum_area_mm2']or not RULES['effective_width_min_mm']<effective<RULES['effective_width_max_mm']:continue
        rectangle=polygon.minimum_rotated_rectangle;pts=list(rectangle.exterior.coords)
        sides=[math.dist(a,b)*scale for a,b in zip(pts,pts[1:])];short,long=min(sides),max(sides)
        if long<RULES['minimum_length_mm']:continue
        rectangular=polygon.area/rectangle.area>.85
        if rectangular and min(abs(short-value)for value in(80,100,200))>12:continue
        if polygon.intersection(excluded).area>polygon.area*.05:continue
        lines=[]
        for i in ink.query(polygon):
            row,line=texture[int(i)];cut=line.intersection(polygon)
            for part in [cut]if cut.geom_type=='LineString'else getattr(cut,'geoms',[]):
                if part.geom_type=='LineString'and part.length*scale>.5:
                    lines.append({**row,'points':list(part.coords)})
        length=sum(LineString(q['points']).length for q in lines)*scale
        if len(lines)<RULES['minimum_texture_parts']or length/area<.002:continue
        sources=set();support=[]
        for i in tree.query(polygon.boundary.buffer(.2/scale)):
            i=int(i);cut=orth[i].intersection(polygon.boundary.buffer(.2/scale))
            if cut.length*scale>1:sources.add(refs[i]);support.append(cut)
        fraction=min(1,unary_union(support).length/max(polygon.length,1e-9))
        if fraction<RULES['minimum_boundary_support_fraction']:continue
        result.append({'source_path':min(sources)[0],'source_boundary_parts':[list(q)for q in sorted(sources)],
            'geometry':mapping(polygon),'fill':None,'hatch_lines':lines,'boundary_support_fraction':fraction,
            'geometry_source':'closed_source_black_contour_face_with_diagonal_ink',
            'nominal_width_mm':None,'measured_short_side_mm':short if rectangular else None,
            'material':'masonry_or_partition_candidate; project material not independently confirmed',
            'template_id':'black-hatched-closed-wall-v1','quantity_release_allowed':False})
    return result,{'status':'source_contour_candidates','candidates':len(result),'texture_parts':len(texture),
                   'boundaries_are_source_ink':True,'material_assignment_verified':False}
