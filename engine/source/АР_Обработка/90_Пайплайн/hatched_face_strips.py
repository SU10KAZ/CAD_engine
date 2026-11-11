"""Wall strips between two parallel black source faces with diagonal black hatching, at any angle.

For plans where masonry is printed as black faces and black diagonal strokes without a white
underlay of the wall shape and without ink at the ends (tilted parts of a plan). A strip is the
band between two parallel faces whose length is bounded by the extreme hatch strokes; every
counted stroke runs from one face to the other. Quantities are never released here.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from shapely.geometry import LineString,Point,Polygon,mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts

RULES=json.loads((Path(__file__).resolve().parent/'templates/black-hatched-face-strips-v1.json').read_text(encoding='utf-8'))
SOLID=(None,'[] 0','[ ] 0')


def is_black(row):
    return row.get('color')is None or max(abs(v)for v in row['color'])<.018


def detect(strokes,scale,excluded,skip_ids=(),rules=None):
    """strokes: rows with points (pdf pt, y as stored) and color; returns (rows, variant)."""
    R=rules or RULES;skip=set(skip_ids)
    ratio=1/math.tan(math.radians(R['hatch_angle_deg']))
    texture=[];faces=[]
    for row in strokes:
        if not is_black(row)or row.get('dashes')not in SOLID or row['source_path']in skip:continue
        for a,b in zip(row['points'],row['points'][1:]):
            dx,dy=abs(b[0]-a[0]),abs(b[1]-a[1]);length=math.hypot(dx,dy)*scale
            if min(dx,dy)>0 and abs(dx/dy-ratio)<R['hatch_ratio_tolerance']and R['hatch_min_length_mm']<length<R['hatch_max_length_mm']:
                texture.append((row,LineString([a,b])))
            elif length>=R['face_min_length_mm']:faces.append((row,a,b))
    if not texture or not faces:return [],{'status':'no_source_face_strips','candidates':0}
    tlines=[t[1]for t in texture];ttree=STRtree(tlines)
    flines=[LineString([a,b])for _,a,b in faces];ftree=STRtree(flines)
    tol=R['face_touch_tolerance_mm']/scale;smin=R['width_min_mm']/scale;smax=R['width_max_mm']/scale
    excluded_empty=excluded is None or excluded.is_empty
    result=[];seen=set()
    for i,(_,a,b)in enumerate(faces):
        length=math.hypot(b[0]-a[0],b[1]-a[1]);ux,uy=(b[0]-a[0])/length,(b[1]-a[1])/length;nx,ny=-uy,ux
        for j in sorted(int(k)for k in ftree.query(flines[i].buffer(smax))):
            if j<=i:continue
            c,d=faces[j][1],faces[j][2];vx,vy=d[0]-c[0],d[1]-c[1];other=math.hypot(vx,vy)
            if abs(ux*vy-uy*vx)/other>R['parallel_sin_tolerance']:continue
            s=(c[0]-a[0])*nx+(c[1]-a[1])*ny
            if not smin<=abs(s)<=smax:continue
            def proj(q):return(q[0]-a[0])*ux+(q[1]-a[1])*uy
            lo=max(0,min(proj(c),proj(d)));hi=min(length,max(proj(c),proj(d)))
            if(hi-lo)*scale<R['overlap_min_mm']:continue
            def band(start,end):
                return Polygon([(a[0]+ux*start,a[1]+uy*start),(a[0]+ux*end,a[1]+uy*end),
                                (a[0]+ux*end+nx*s,a[1]+uy*end+ny*s),(a[0]+ux*start+nx*s,a[1]+uy*start+ny*s)])
            quad=band(lo,hi);zone=quad.buffer(tol);fa=flines[i];fc=flines[j];hits=[]
            for k in sorted(int(q)for q in ttree.query(quad)):
                t=tlines[k]
                if t.intersection(zone).length<.9*t.length:continue
                e0,e1=Point(t.coords[0]),Point(t.coords[-1])
                if(e0.distance(fa)<tol and e1.distance(fc)<tol)or(e0.distance(fc)<tol and e1.distance(fa)<tol):hits.append(k)
            if len(hits)<R['min_hatch_strokes']:continue
            along=[proj(q)for k in hits for q in tlines[k].coords]
            lo2,hi2=max(lo,min(along)),min(hi,max(along))
            if(hi2-lo2)*scale<R['overlap_min_mm']:continue
            spacing=(hi2-lo2)*scale/max(len(hits)-1,1)
            if spacing>R['max_hatch_spacing_mm']:continue
            body=band(lo2,hi2);key=tuple(round(v,1)for v in body.bounds)
            if key in seen:continue
            seen.add(key)
            region=body if excluded_empty else body.difference(excluded)
            if region.is_empty or region.area*scale*scale<R['min_strip_area_mm2']:continue
            lines=[{**texture[k][0],'points':list(cut.coords)}for k in hits
                   for cut in get_parts(tlines[k].intersection(region))if cut.geom_type=='LineString'and cut.length*scale>.5]
            if not lines:continue
            sources={(faces[i][0]['source_path'],faces[i][0]['part']),(faces[j][0]['source_path'],faces[j][0]['part'])}
            result.append({'source_path':min(sources)[0],'source_boundary_parts':[list(q)for q in sorted(sources)],
                'geometry':mapping(region),'fill':None,'hatch_lines':lines,'boundary_support_fraction':1,
                'geometry_source':'source_black_parallel_faces_with_diagonal_strokes_between_faces',
                'nominal_width_mm':None,'measured_short_side_mm':abs(s)*scale,
                'strip_length_mm':(hi2-lo2)*scale,'strip_angle_deg':math.degrees(math.atan2(uy,ux))%180,
                'hatch_strokes':len(hits),'hatch_spacing_mm':spacing,
                'material':'masonry_or_partition_candidate; project material not independently confirmed',
                'template_id':R['id'],'quantity_release_allowed':False})
    return result,{'status':'source_black_face_pair_strips','candidates':len(result),'texture_parts':len(texture),
                   'face_parts':len(faces),'hatch_angle_deg':R['hatch_angle_deg'],'white_underlay_required':False,
                   'material_assignment_verified':False}
