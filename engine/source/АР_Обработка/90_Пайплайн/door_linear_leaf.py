"""Single-line door leaf convention; arc, hinge and two host contacts required."""
from __future__ import annotations
import math
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Point,LineString,box
from shapely.strtree import STRtree
RULES=json.loads((Path(__file__).resolve().parent/'templates/door-linear-leaf-v1.json').read_text(encoding='utf-8'))


class LinearContext:
    """Spatial candidate selection; all original geometric tests still apply."""
    def __init__(self,elements,include_complex_jambs=False):
        self.leaves=[];leaf_shapes=[];self.hosts=[];host_shapes=[];self.points={}
        for element in elements:
            if not element.closed and len(element.points)==2:
                self.leaves.append(element);leaf_shapes.append(LineString(element.points))
                self.points[element.key]=np.array(element.points)
            if not include_complex_jambs and len(element.points)!=2 and not(element.closed and 4<=len(element.points)<=12):continue
            for index,(a,b)in enumerate(zip(element.points,element.points[1:])):
                vec=np.array(b)-a;length=np.linalg.norm(vec)
                if 30<=length<=1200:
                    line=LineString([a,b]);self.hosts.append((element,index,vec/length,line));host_shapes.append(line)
        self.leaf_tree=STRtree(leaf_shapes);self.host_tree=STRtree(host_shapes)

    def radial(self,a,b,tolerance):
        padding=2*tolerance+1
        region=box(min(a[0],b[0])-padding,min(a[1],b[1])-padding,max(a[0],b[0])+padding,max(a[1],b[1])+padding)
        return [self.leaves[i]for i in sorted(map(int,self.leaf_tree.query(region)))]

    def near_hosts(self,point,tolerance):
        x,y=point;region=box(x-tolerance,y-tolerance,x+tolerance,y+tolerance)
        return [self.hosts[i]for i in sorted(map(int,self.host_tree.query(region)))]


def match(elements,arc,arcs,hosts,support_elements=None,search=None,assigned=(),allow_frame_offset=False):
    c=np.array(arc['center_mm']);radius=arc['radius_mm'];candidates=[]
    support=elements if support_elements is None else support_elements
    search=search or LinearContext(support)
    def host_contact(point,axis,excluded):
        if hosts is not None and not hosts.is_empty and hosts.distance(Point(point))<=RULES['recognised_host_contact_tolerance_mm']:
            return {'kind':'recognized_host_contact','distance_mm':hosts.distance(Point(point))}
        normal=np.array([-axis[1],axis[0]])
        tolerance=RULES['source_jamb_contact_tolerance_mm']
        for element,index,direction,line in search.near_hosts(point,tolerance):
            if element.key in excluded:continue
            if abs(float(direction@normal))<.998:continue
            if line.distance(Point(point))<=tolerance:
                return {'kind':'source_jamb_line','source_part':list(element.key),'segment':index}
        return None
    for endpoint_index,endpoint in enumerate(arc['endpoints_mm']):
        u=(np.array(endpoint)-c)/radius;n=np.array([-u[1],u[0]])
        closed=np.array(arc['endpoints_mm'][1-endpoint_index]);axis=(closed-c)/radius
        tolerance=max(RULES['hinge_tip_tolerance_mm'],radius*RULES['hinge_tip_relative_tolerance'])
        if allow_frame_offset:tolerance=60
        for element in search.radial(c,endpoint,tolerance):
            if element.key in assigned:continue
            pts=search.points[element.key];along=(pts-c)@u;across=(pts-c)@n
            if allow_frame_offset:
                if not 8<=float(along.min())<=min(60,radius*.1)or abs(float(along.max())-radius)>max(6,radius*.006):continue
                if float(np.max(abs(across)))>max(12,radius*.015)or float(np.ptp(across))>max(12,radius*.015):continue
            else:
                if abs(float(along.min()))>tolerance or abs(float(along.max())-radius)>tolerance:continue
                if float(np.max(abs(across)))>tolerance or float(np.ptp(across))>tolerance:continue
            excluded={element.key}
            hinge_contact=host_contact(c,axis,excluded)
            if not hinge_contact:continue
            opposite_contact=host_contact(closed,axis,excluded)
            if not opposite_contact:
                # A paired leaf must have its own radial symbol and supported
                # hinge; its open leaf cannot act as its own host evidence.
                for other in arcs:
                    oc=np.array(other['center_mm'])
                    if np.linalg.norm(oc-c)<100:continue
                    for tip_index,tip in enumerate(other['endpoints_mm']):
                        tip=np.array(tip);ou=(tip-oc)/other['radius_mm']
                        if np.linalg.norm(tip-closed)>RULES['paired_meeting_edge_tolerance_mm']or float(ou@axis)>-.998:continue
                        opened=np.array(other['endpoints_mm'][1-tip_index]);direction=(opened-oc)/other['radius_mm']
                        normal=np.array([-direction[1],direction[0]])
                        for paired in search.radial(oc,opened,6):
                            if paired.key==element.key:continue
                            pts=search.points[paired.key];aa=(pts-oc)@direction;bb=(pts-oc)@normal
                            if abs(float(aa.min()))>6 or abs(float(aa.max())-other['radius_mm'])>6 or float(np.max(abs(bb)))>6:continue
                            if host_contact(oc,ou,{element.key,paired.key}):
                                opposite_contact={'kind':'paired_leaf_meeting_edge','other_hinge_mm':oc.tolist(),'paired_leaf_source':list(paired.key)};break
                        if opposite_contact:break
                    if opposite_contact:break
            if not opposite_contact:continue
            score=abs(float(along.min()))+abs(float(along.max())-radius)+float(np.max(abs(across)))
            evidence={'length_mm':float(np.ptp(along)),'thickness_mm':None,
                'hinge_offset_mm':abs(float(along.min())),'score':score,'method':'single_source_radial_line_and_two_host_contacts',
                'hinge_contact':hinge_contact,'opposite_contact':opposite_contact,'closed_endpoint_mm':closed.tolist()}
            if allow_frame_offset:
                source_axis=(pts[-1]-pts[0])/np.linalg.norm(pts[-1]-pts[0])
                if float(source_axis@u)<0:source_axis=-source_axis
                evidence.update(method='source_radial_line_with_hinge_clearance_and_two_host_contacts',
                    template_id='door-linear-frame-clearance-v1',source_axis=source_axis.tolist())
            candidates.append((score,element,evidence))
    return min(candidates,key=lambda q:q[0])if candidates else None
