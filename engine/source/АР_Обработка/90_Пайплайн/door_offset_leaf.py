"""Offset swing symbols: two source leaf faces, two caps and two jamb contacts."""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np
from shapely.geometry import Point,LineString
from shapely.ops import unary_union
from door_linear_leaf import LinearContext
RULES=json.loads((Path(__file__).parent/'templates/door-offset-leaf-v1.json').read_text(encoding='utf-8'))


def match(elements,arc,hosts,assigned=()):
    c=np.array(arc['center_mm']);radius=arc['radius_mm'];assigned=set(assigned)
    rows=[e for e in elements if e.key not in assigned and len(e.points)==2 and not e.closed]
    context=LinearContext(elements);options=[]
    for endpoint in arc['endpoints_mm']:
        radial=(np.array(endpoint)-c)/radius
        for first in rows:
            pts=np.array(first.points);u=(pts[1]-pts[0]);length=np.linalg.norm(u)
            if length<radius*RULES['minimum_leaf_radius_fraction']:continue
            u=u/length
            if float(u@radial)<0:u=-u
            if float(u@radial)<math.cos(math.radians(RULES['maximum_radial_angle_deg'])):continue
            n=np.array([-u[1],u[0]]);along=(pts-c)@u;normal=(pts-c)@n
            lo,hi=float(min(along)),float(max(along));offset=float(np.mean(normal))
            if abs(lo)>RULES['hinge_offset_max_mm']or abs(hi-radius)>RULES['tip_offset_max_mm']or abs(offset)>RULES['normal_offset_max_mm']:continue
            for second in rows:
                if second.key<=first.key:continue
                p=np.array(second.points);aa=(p-c)@u;nn=(p-c)@n
                if np.ptp(nn)>RULES['parallel_deviation_mm']:continue
                thickness=abs(float(np.mean(nn))-offset)
                if not 8<=thickness<=85:continue
                if max(abs(float(min(aa))-lo),abs(float(max(aa))-hi))>RULES['cap_tolerance_mm']:continue
                low,high=sorted((offset,float(np.mean(nn))));caps=[];valid=True
                for x in(lo,hi):
                    cap=LineString([c+u*x+n*low,c+u*x+n*high]);sources=[];ink=[]
                    for e in rows:
                        if e.key in(first.key,second.key):continue
                        coords=np.array(e.points);xx=(coords-c)@u;yy=(coords-c)@n
                        if max(abs(xx-x))>RULES['cap_tolerance_mm']:continue
                        if max(yy)<low-2 or min(yy)>high+2:continue
                        cut=LineString(e.points).intersection(cap.buffer(RULES['cap_tolerance_mm'],cap_style=3))
                        if cut.length>.5:sources.append(e);ink.append(cut)
                    if not ink or cap.difference(unary_union(ink).buffer(RULES['cap_tolerance_mm'])).length>thickness*.05:valid=False;break
                    caps.extend(sources)
                if not valid:continue
                parts={e.key:e for e in(first,second,*caps)}
                # Independent closed-position contacts exclude the leaf itself.
                closed=max(arc['endpoints_mm'],key=lambda tip:abs(float((np.array(tip)-c)@n)))
                axis=(np.array(closed)-c)/radius;across=np.array([-axis[1],axis[0]])
                contacts=[]
                for point in(c,np.array(closed)):
                    if hosts is not None and not hosts.is_empty and hosts.distance(Point(point))<=100:
                        contacts.append({'kind':'recognized_host_contact','distance_mm':hosts.distance(Point(point))});continue
                    hits=[]
                    for e,index,direction,line in context.near_hosts(point,60):
                        if e.key in parts or abs(float(direction@across))<.998:continue
                        if line.distance(Point(point))<=60:hits.append((e.key,index))
                    if not hits:break
                    key,index=min(hits);contacts.append({'kind':'source_jamb_line','source_part':list(key),'segment':index})
                if len(contacts)!=2:continue
                score=abs(lo)+abs(hi-radius)+abs((low+high)/2)
                options.append((score,list(parts.values()),{'length_mm':hi-lo,'thickness_mm':thickness,
                    'hinge_offset_mm':lo,'score':score,'method':'two_source_leaf_faces_two_closed_caps_and_independent_jambs',
                    'source_axis':u.tolist(),'source_end_caps':True,'host_contacts':contacts,
                    'template_id':RULES['id'],'nominal_size_and_height':None}))
    return min(options,key=lambda q:(q[0],[e.key for e in q[1]]))if options else None
