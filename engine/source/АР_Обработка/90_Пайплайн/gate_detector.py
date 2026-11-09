"""Large parking swing gates: source arcs, leaves and independent hinge supports."""
import math
import numpy as np
from shapely.geometry import Point,Polygon
import door_detector as dd
from door_linear_leaf import LinearContext


def detect(elements,hosts,diagnostics=None):
    limits={**dd.CIRCLE,'radius_min_mm':1850.01,'radius_max_mm':6500}
    arcs=[(e,a)for e in elements if(a:=dd.circle_arc(e,limits))]
    search=LinearContext(elements);spatial=dd.ElementIndex(elements);candidates=[]
    def hinge_contact(center,closed,leaf):
        axis=closed-center;axis=axis/np.linalg.norm(axis);across=np.array([-axis[1],axis[0]])
        if hosts is not None and not hosts.is_empty and hosts.distance(Point(center))<=100:
            return {'kind':'recognized_host_at_gate_hinge','distance_mm':hosts.distance(Point(center))}
        for host,segment,unit,line in search.near_hosts(center,60):
            if host.key==leaf.key or abs(float(unit@across))<.998:continue
            if line.distance(Point(center))<=60:return {'kind':'source_jamb_at_gate_hinge','source_part':list(host.key),'segment':segment}
        return None
    for element,arc in arcs:
        center=np.array(arc['center_mm']);r=arc['radius_mm'];options=[]
        for index,tip in enumerate(arc['endpoints_mm']):
            direction=(np.array(tip)-center)/r;n=np.array([-direction[1],direction[0]])
            for leaf in search.radial(center,tip,70):
                pts=search.points[leaf.key];along=(pts-center)@direction;normal=(pts-center)@n
                if not-15<=float(along.min())<=60 or abs(float(along.max())-r)>max(12,r*.006):continue
                if float(np.max(abs(normal)))>max(12,r*.006):continue
                closed=np.array(arc['endpoints_mm'][1-index]);axis=(closed-center)/r;across=np.array([-axis[1],axis[0]])
                contact=hinge_contact(center,closed,leaf)
                if contact:
                    score=abs(float(along.min()))+abs(float(along.max())-r)+float(np.max(abs(normal)))
                    source_axis=(pts[-1]-pts[0])/np.linalg.norm(pts[-1]-pts[0])
                    if float(source_axis@direction)<0:source_axis=-source_axis
                    options.append((score,leaf,closed,contact,source_axis,None))
            for leaf in spatial.near_arc(arc,120):
                if not leaf.closed or not 4<=len(leaf.points)<=12:continue
                poly=Polygon(leaf.points)
                if not poly.is_valid or poly.area<=0:continue
                coords=list(poly.exterior.coords);segments=[(np.array(b)-a,math.dist(a,b))for a,b in zip(coords,coords[1:])]
                vector,length=max(segments,key=lambda q:q[1])
                if length<r*.9 or length>r+100:continue
                own=vector/length
                if float(own@direction)<0:own=-own
                if float(own@direction)<.9986:continue
                normal=np.array([-own[1],own[0]]);pts=np.array(leaf.points);along=(pts-center)@own;across=(pts-center)@normal
                thickness=float(np.ptp(across))
                if not 8<=thickness<=120 or poly.area/(float(np.ptp(along))*thickness)<.92:continue
                if not-70<=float(along.min())<=70 or abs(float(along.max())-r)>80 or float(max(abs(across)))>100:continue
                closed=np.array(arc['endpoints_mm'][1-index]);contact=hinge_contact(center,closed,leaf)
                if contact:options.append((abs(float(along.min()))+abs(float(along.max())-r)+float(max(abs(across))),leaf,closed,contact,own,thickness))
        if diagnostics is not None:diagnostics.append({'arc_source':list(element.key),'options':[{'score':o[0],'leaf_source':list(o[1].key),'closed':o[2].tolist(),'contact':o[3]}for o in options]})
        if options:
            score,leaf,closed,contact,source_axis,thickness=min(options,key=lambda q:q[0])
            candidates.append({'arc_element':element,'leaf_element':leaf,'arc':arc,'closed':closed,
                'contact':contact,'score':score,'source_axis':source_axis,'thickness_mm':thickness})
    pairs=[]
    for i,a in enumerate(candidates):
        for j,b in enumerate(candidates[i+1:],i+1):
            if a['leaf_element'].key==b['leaf_element'].key:continue
            meeting=np.linalg.norm(a['closed']-b['closed'])
            span=math.dist(a['arc']['center_mm'],b['arc']['center_mm'])
            residual=abs(span-a['arc']['radius_mm']-b['arc']['radius_mm'])
            if meeting<=25 and residual<=30:pairs.append((meeting+residual,i,j))
    leaves=[];groups=[];used=set()
    for score,i,j in sorted(pairs):
        if i in used or j in used:continue
        used.update((i,j));group_id=f'GATE_OPENING_{len(groups)+1:03}';ids=[]
        for index in(i,j):
            q=candidates[index];id=f'GATE_LEAF_{len(leaves)+1:03}';ids.append(id)
            leaves.append({'id':id,'template_id':'gate-swing-source-v1',**q['arc'],
                'arc_source':list(q['arc_element'].key),'leaf_source':list(q['leaf_element'].key),
                'status':'arc_and_leaf_geometrically_matched','opening_id':group_id,'opening_kind':'double_leaf',
                'leaf_geometry':{'method':'gate_leaf_and_independently_supported_partner','source_axis':q['source_axis'].tolist(),
                    'hinge_contact':q['contact'],'thickness_mm':q['thickness_mm'],'score':q['score']},
                'components':[{'source':list(q['arc_element'].key),'role':'gate_swing_arc'},
                              {'source':list(q['leaf_element'].key),'role':'gate_leaf_symbol_line'}]})
        groups.append({'id':group_id,'kind':'double_leaf','leaf_ids':ids,'template_id':'gate-swing-source-v1',
            'geometry_matched':True,'engineer_approved':False,'assembly_object_type':'gate'})
    return leaves,groups
