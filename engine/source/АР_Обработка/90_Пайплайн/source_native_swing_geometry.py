"""Isolated source-only observations; no page/ROI/ID rules or physical completion.

Only an endpoint adjacency between WHOLE native parts may have a small negative
angular step. Its measured chord bounds that step analytically. Internal native
edges remain monotone. Both vertices and every original part remain unchanged.
Leaf/frame cycles are reference topology, never new filled/material geometry.
"""
import math,itertools,collections
import numpy as np
from shapely.geometry import LineString,Point,Polygon
from shapely.strtree import STRtree
from shapely.ops import polygonize
import door_detector as dd
import source_swing_doors as sw

def fit_parts(parts,precision):
    points=[];joins=[]
    for source,pts in parts:
        if points:
            gap=math.dist(points[-1],pts[0])
            if gap>precision:return None
            joins.append({'between_vertex_indices':[len(points)-1,len(points)],'gap_mm':gap,'from_source':parts[len(joins)][0],'to_source':source,'exported_edge':False})
        points.extend(pts)
    ps=np.array(points);middle=ps.mean(0);local=ps-middle;center=middle+np.linalg.lstsq(2*local,(local*local).sum(1),rcond=None)[0]
    distances=np.linalg.norm(ps-center,axis=1);radius=float(np.median(distances));residual=float(max(abs(distances-radius)))
    angles=np.unwrap(np.arctan2(ps[:,1]-center[1],ps[:,0]-center[0]));total=float(angles[-1]-angles[0]);sweep=abs(math.degrees(total))
    if not 200<=radius<=1850 or not 84<=sweep<=96 or residual>6:return None
    joinby={q['between_vertex_indices'][0]:q for q in joins};reversals=[]
    for i,d in enumerate(np.diff(angles)):
        if d*total>=0:continue
        if i not in joinby:return None
        witness=joinby[i];bound=2*math.asin(min(1,witness['gap_mm']/(2*float(min(distances)))))+128*math.ulp(1.)
        if abs(float(d))>bound:return None
        reversals.append({**witness,'actual_negative_angle_rad':abs(float(d)),'source_gap_analytic_angle_bound_rad':bound})
    return {'arc':{'center_mm':center.tolist(),'radius_mm':radius,'endpoints_mm':[points[0],points[-1]],'sweep_deg':sweep,'fit_max_residual_mm':residual},
        'native_parts':[{'source':list(k),'points_mm_y_up':pts}for k,pts in parts],'join_witnesses':joins,
        'negative_steps_only_at_source_precision_joins':reversals,'native_points_retained':len(points),'physical_join_edges_created':0}

def arc_chains(elements,precision):
    pool=[e for e in elements if not e.closed and 2<=len(e.points)<=200 and LineString(e.points).length<=4625]
    tree=STRtree([Point(e.points[j])for e in pool for j in(0,-1)]);seen=set();out=[]
    def visit(parts):
        token=tuple(sorted(k for k,pts in parts))
        if token in seen:return
        seen.add(token);observation=fit_parts(parts,precision)
        if observation:out.append(observation)
        if len(parts)>=4 or sum(len(p)for k,p in parts)>190:return
        for reverse in(False,True):
            current=[(k,p[::-1])for k,p in parts[::-1]]if reverse else parts;last=current[-1][1]
            v=np.array(last[-1])-last[-2];length=np.linalg.norm(v)
            if not length:continue
            for idx in sorted(map(int,tree.query(Point(last[-1]).buffer(precision)))):
                e=pool[idx//2]
                if any(k==e.key for k,p in current):continue
                tail=e.points if idx%2==0 else e.points[::-1]
                if math.dist(last[-1],tail[0])>precision:continue
                w=np.array(tail[1])-tail[0]
                if np.linalg.norm(w)==0 or float(v@w)/(length*np.linalg.norm(w))<math.cos(math.radians(35)):continue
                visit(current+[(e.key,tail)])
    for e in pool:
        if len(e.points)>=4 and dd.circle_arc(e,sw._limits()):visit([(e.key,e.points)])
    return out

def four_native_sides(elements,arc,precision):
    center=np.array(arc['center_mm']);radius=arc['radius_mm'];lines=[e for e in elements if not e.closed and len(e.points)==2];out=[]
    for a,b in itertools.combinations(lines,2):
        aa=np.array(a.points);bb=np.array(b.points);v=aa[1]-aa[0];L=np.linalg.norm(v)
        if not radius*.7<=L<=radius*1.15 or abs(L-radius)>max(65.,radius*.075):continue
        u=v/L;n=np.array([-u[1],u[0]]);w=bb[1]-bb[0]
        if np.linalg.norm(w)==0 or abs(float(u@w))/np.linalg.norm(w)<.99999:continue
        bx=sorted(float((p-aa[0])@u)for p in bb);sep=abs(float((bb[0]-aa[0])@n))
        if not 8<=sep<=85 or abs(bx[0])>precision or abs(bx[1]-L)>precision:continue
        if min(np.linalg.norm(p-center)for p in aa)>100:continue
        ends=[]
        for endpoint in(0,1):
            pa=aa[endpoint];pb=min(bb,key=lambda q:abs(float((q-pa)@u)));caps=[]
            for cap in lines:
                if cap.key in(a.key,b.key):continue
                for reverse in(False,True):
                    cp=cap.points[::-1]if reverse else cap.points;gaps=[math.dist(cp[0],pa),math.dist(cp[1],pb)]
                    if max(gaps)<=precision:caps.append((max(gaps),cap,gaps))
            ends.append(min(caps,key=lambda q:(q[0],q[1].key))if caps else None)
        if not all(ends)or ends[0][1].key==ends[1][1].key:continue
        source=[a,b,ends[0][1],ends[1][1]];openmatches=[]
        for j,p in enumerate(arc['endpoints_mm']):
            gap=min(LineString(e.points).distance(Point(p))for e in source)
            if gap<=precision:openmatches.append((gap,j))
        if not openmatches:continue
        out.append({'parts':source,'open_endpoint_index':min(openmatches)[1],'source_cycle_type':'four_whole_native_sides_with_source_precision_contacts',
            'contact_gaps_mm':[g for end in ends for g in end[2]],'closed_material_contour_proved':False,'material':None})
    return out

def own_leaf(elements,observation,precision):
    keys={tuple(q['source'])for q in observation['native_parts']};parts=[e for e in elements if e.key in keys]
    candidate={'parts':parts,'arc':observation['arc'],'points':[p for q in observation['native_parts']for p in q['points_mm_y_up']]}
    closed=[];out=[]
    for e in elements:
        if not e.closed or not 4<=len(e.points)<=20 or e.key in keys:continue
        poly=Polygon(e.points)
        if not poly.is_valid or poly.area<=0:continue
        match=sw._leaf_measure(poly,observation['arc'])
        if match:closed.append((match['score'],[e],match,poly))
    for score,body,measure,poly in closed:
        if len(body)!=1 or not body[0].closed or any(e.key in keys for e in body):continue
        gaps=[min(LineString(e.points).distance(Point(p))for e in body)for p in observation['arc']['endpoints_mm']]
        if gaps[measure['open_endpoint_index']]>precision:continue
        out.append({'parts':body,'open_endpoint_index':measure['open_endpoint_index'],'source_cycle_type':'real_existing_closed_native_leaf',
            'contact_gaps_mm':[],'closed_material_contour_proved':False,'material':None})
    if not out:out=four_native_sides(elements,observation['arc'],precision)
    if not out:return None
    out.sort(key=lambda q:(len(q['parts']),[e.key for e in q['parts']]))
    result=out[0];vertices=[p for e in result['parts']for p in e.points];center=observation['arc']['center_mm'];result['own_hinge_native_point_mm_y_up']=min(vertices,key=lambda p:math.dist(p,center))
    return result

def frame_cycles(elements,precision):
    selected=[];direct=[]
    for e in elements:
        line=LineString(e.points)
        if e.closed and len(e.points)>=4:
            poly=Polygon(e.points)
            if poly.is_valid and poly.area>0:
                rect=list(poly.minimum_rotated_rectangle.exterior.coords);sizes=[math.dist(a,b)for a,b in zip(rect,rect[1:])]
                if 8<=min(sizes)<=100 and 20<=max(sizes)<=200 and poly.area/poly.minimum_rotated_rectangle.area>=.78:direct.append({'parts':[e],'actual_native_vertices':e.points,'source_cycle_kind':'existing_native_closed_profile','contact_gaps_mm':[]})
        elif 2<=len(e.points)<=6 and line.length<=500 and all(math.dist(a,b)<=200 for a,b in zip(e.points,e.points[1:])):selected.append(e)
    segments=[(e,i,[a,b])for e in selected for i,(a,b)in enumerate(zip(e.points,e.points[1:]))if a!=b];pts=[p for e,i,ps in segments for p in ps]
    tree=STRtree([Point(p)for p in pts]);parent=list(range(len(pts)));members={i:[i]for i in range(len(pts))}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,p in enumerate(pts):
        for j in sorted(map(int,tree.query(Point(p).buffer(precision)))):
            if j<=i or math.dist(p,pts[j])>precision:continue
            a,b=root(i),root(j)
            if a==b or any(math.dist(pts[x],pts[y])>precision for x in members[a]for y in members[b]):continue
            lo,hi=min(a,b),max(a,b);parent[hi]=lo;members[lo]+=members.pop(hi)
    edges=collections.defaultdict(list)
    for i,row in enumerate(segments):
        a,b=root(2*i),root(2*i+1)
        if a!=b:edges[tuple(sorted((a,b)))].append(i)
    vertex={tuple(pts[i]):i for key in edges for i in key}
    for poly in polygonize([LineString([pts[a],pts[b]])for a,b in edges]):
        if not poly.is_valid or poly.area<=0 or poly.interiors or not 4<=len(poly.exterior.coords)-1<=10:continue
        rect=list(poly.minimum_rotated_rectangle.exterior.coords);sizes=[math.dist(a,b)for a,b in zip(rect,rect[1:])]
        if not 8<=min(sizes)<=100 or not 20<=max(sizes)<=200 or poly.area/poly.minimum_rotated_rectangle.area<.78:continue
        boundary_edges=[edges[tuple(sorted((vertex[tuple(a)],vertex[tuple(b)])))]for a,b in zip(poly.exterior.coords,list(poly.exterior.coords)[1:])]
        ids={i for edge in boundary_edges for i in edge}
        keys={segments[i][0].key for i in ids};whole={e.key for e in selected if e.key in keys and all(j in ids for j,(el,seg,ps)in enumerate(segments)if el.key==e.key)}
        if not whole or any(not any(segments[i][0].key in whole for i in edge)for edge in boundary_edges):continue
        body=[e for e in selected if e.key in whole];gaps=[math.dist(pts[x],pts[y])for rootid,m in members.items()for x,y in itertools.combinations(m,2)if any(segments[i][0].key in whole and (2*i in m or 2*i+1 in m)for i in ids)]
        direct.append({'parts':body,'actual_native_vertices':[p for e in body for p in e.points],'source_cycle_kind':'whole_native_profile_cycle_at_source_precision','contact_gaps_mm':gaps})
    unique={tuple(sorted(e.key for e in q['parts'])):q for q in direct};return list(unique.values())

def arc_does_not_borrow_frame(observation,frames):
    framekeys={e.key for frame in frames for e in frame['parts']}
    return not any(tuple(q['source'])in framekeys for q in observation['native_parts'])

def nearest_frame(frames,native_landmark,excluded,precision):
    choices=[]
    for frame in frames:
        if any(e.key in excluded for e in frame['parts']):continue
        p=min(frame['actual_native_vertices'],key=lambda q:math.dist(q,native_landmark));gap=math.dist(p,native_landmark)
        if gap<=precision:choices.append((gap,len(frame['parts']),[e.key for e in frame['parts']],frame,p))
    if not choices:return None
    gap,_,_,frame,p=min(choices,key=lambda q:q[:3]);return {'profile':frame,'actual_native_corner_mm_y_up':p,'actual_landmark_to_corner_gap_mm':gap,'reference_only':True,'physical_owner':None,'material':None}
