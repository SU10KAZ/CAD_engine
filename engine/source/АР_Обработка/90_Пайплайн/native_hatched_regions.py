import math
import numpy as np
from shapely.geometry import shape,LineString,mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts
def detect(underlays,strokes,scale,excluded,skip_ids=()):
    black=[];references=[]
    for row in strokes:
        if row.get('color')is not None and max(abs(v)for v in row['color'])>.018:continue
        for a,b in zip(row['points'],row['points'][1:]):
            g=LineString([a,b])
            if g.length*scale>=5:black.append(g);references.append(row)
    tree=STRtree(black);out=[];skip=set(skip_ids);tol=.75/scale
    for row in underlays:
        if row['source_path']in skip:continue
        domain=shape(row['geometry']).difference(excluded);accepted=[];ink=[];sources=set();proofs=[]
        for g in get_parts(domain):
            if g.geom_type!='Polygon'or g.area*scale**2<3000:continue
            rect=g.minimum_rotated_rectangle;pts=list(rect.exterior.coords)
            edges=[(np.array(b)-a,math.dist(a,b))for a,b in zip(pts,pts[1:])]
            vec,L=max(edges,key=lambda q:q[1]);width=min(q[1]for q in edges)
            if not 60<=width*scale<=600 or L*scale<350 or 2*g.area/g.length*scale<35:continue
            u=vec/L;n=np.array([-u[1],u[0]]);hatches=[];outline=[]
            for i in tree.query(g.buffer(tol)):
                i=int(i);line=black[i];v=np.array(line.coords[-1])-line.coords[0]
                angle=math.degrees(math.acos(min(1,abs(float(v@u))/line.length)))
                if 35<=angle<=55 and 10<=line.length*scale<=1000 and line.intersection(g).length>=.85*line.length:
                    if np.ptp(np.array(line.coords)@n)>=width*.45:hatches.append((references[i],line))
                outline.append(line)
            if len(hatches)<3 or sum(q.length*scale for r,q in hatches)/(g.area*scale**2)<.002:continue
            boundary=g.boundary;fraction=boundary.intersection(unary_union(outline).buffer(tol)).length/boundary.length
            if fraction<.9:continue
            accepted.append(g);proofs.append(fraction)
            ink.extend({**r,'points':list(line.intersection(g).coords)}for r,line in hatches if line.intersection(g).geom_type=='LineString')
            sources.update((r['source_path'],r['part'])for r,line in hatches)
        if accepted:out.append({**row,'geometry':mapping(unary_union(accepted)),'hatch_lines':ink,
            'template_id':'native-hatched-region-v1','boundary_support_fraction':min(proofs),
            'source_hatch_parts':[list(q)for q in sorted(sources)],'nominal_width_mm':None,'measured_short_side_mm':None,
            'geometry_source':'native_clipped_white_region_with_source_hatch_and_full_boundary_support',
            'material':'partition_candidate; project type and composition require confirmation','quantity_release_allowed':False})
    return out,{'candidates':len(out),'invented_material':False}
