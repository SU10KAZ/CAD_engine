"""Conservative source-only supplement; no site, page or source-ID rules.

Requires pipeline on sys.path, as the existing door modules do. Coordinates are
calibrated mm, Y up. PDFContext is Y down. Every exported stroke is native.
"""
from __future__ import annotations
import itertools
import math
import pipeline  # Configure local dependencies before numpy/shapely.
import numpy as np
from shapely.geometry import LineString,Point,Polygon,box,mapping
from shapely.ops import polygonize,unary_union,transform
from shapely.strtree import STRtree
import door_detector as dd
from quantized_door_arcs import grid_certificate
from pdf_finish_engine import PDFContext
from source_frame_pair import match as frame_pair,frame_vertices,candidates as frame_candidates

RULES={
    'ordinary_radius_min_mm':330.,'paired_radius_min_mm':200.,'radius_max_mm':1850.,
    'sweep_min_deg':30.,'sweep_max_deg':120.,'maximum_parts_per_arc':4,
    'native_join_tolerance_mm':.12,'native_meeting_tolerance_mm':.20,
    'maximum_join_turn_deg':35.,'axis_corner_alignment_mm':.2,
    'frame_axis_seed_radius_mm':120.,'maximum_physical_hinge_offset_mm':35.,
}


def _unit(v):
    v=np.array(v,dtype=float);length=float(np.linalg.norm(v))
    return v/length if length else None


def _limits():
    return {**dd.CIRCLE,'radius_min_mm':RULES['paired_radius_min_mm'],
        'radius_max_mm':RULES['radius_max_mm'],'sweep_min_deg':RULES['sweep_min_deg'],
        'sweep_max_deg':RULES['sweep_max_deg'],'max_residual_mm':6.}


def _cert(parts,scale):
    # The existing certificate measures differences on BOTH native axes.
    # Combining vertices also checks the grid phase across independent parts.
    pts=[p for e in parts for p in e.points]
    cert=grid_certificate(dd.Element(-1,0,pts,False),scale)
    if cert:
        cert={**cert,'method':'joint_native_coordinate_quantum_and_phase_on_both_pdf_axes',
            'source_parts':[list(e.key)for e in parts],
            'unique_vertices':len(set(map(tuple,pts))),'native_axes_only':True}
    return cert


def _fit_allowed(arc,cert):
    tolerance=max(dd.CIRCLE['max_residual_mm'],arc['radius_mm']*dd.CIRCLE['max_relative_residual'])
    if cert:tolerance=max(tolerance,cert['maximum_circle_residual_mm'])
    return arc['fit_max_residual_mm']<=tolerance


def arc_candidates(elements,scale):
    """Join only real near-coincident ends, preserving both original vertices.

    A joined chain still has to pass all independent leaf/frame tests. Ordinary
    branch points cannot be used to replace a missing arc section with a chord.
    """
    pool=[e for e in elements if not e.closed and 2<=len(e.points)<=200
          and LineString(e.points).length<=RULES['radius_max_mm']*2.5]
    endpoints=[Point(e.points[end])for e in pool for end in(0,-1)]
    tree=STRtree(endpoints);seen=set();output=[]
    def visit(parts,points):
        token=tuple(sorted(e.key for e in parts))
        if token in seen:return
        seen.add(token)
        proxy=dd.Element(-1,0,points,False)
        arc=dd.circle_arc(proxy,_limits())
        if arc:
            cert=_cert(parts,scale)
            output.append({'parts':parts,'points':points,'arc':arc,'certificate':cert,
                'fit_allowed':_fit_allowed(arc,cert)})
        if len(parts)>=RULES['maximum_parts_per_arc']or len(points)>190:return
        for reverse in(False,True):
            current=points[::-1]if reverse else points
            previous=_unit(np.array(current[-1])-current[-2])
            if previous is None:continue
            region=Point(current[-1]).buffer(RULES['native_join_tolerance_mm'])
            for idx in sorted(map(int,tree.query(region))):
                e=pool[idx//2]
                if any(e.key==p.key for p in parts):continue
                tail=e.points if idx%2==0 else e.points[::-1]
                if math.dist(current[-1],tail[0])>RULES['native_join_tolerance_mm']:continue
                direction=_unit(np.array(tail[1])-tail[0])
                if direction is None or float(previous@direction)<math.cos(math.radians(RULES['maximum_join_turn_deg'])):continue
                # Do not snap, drop or replace an imperfectly coincident point.
                combined=current+tail[1:]if tail[0]==current[-1]else current+tail
                if len(combined)<=200:visit(parts+[e],combined)
    # Curved native paths seed the search. Two/three-point connector paths may
    # extend a seed, but a collection of equipment/line corners is not a seed.
    for e in pool:
        if len(e.points)>=4:visit([e],e.points)
    return output


def _leaf_measure(poly,arc):
    if not poly.is_valid or poly.interiors or poly.area<=0:return None
    pts=np.array(poly.exterior.coords)[:-1]
    edges=[(np.array(b)-a,math.dist(a,b))for a,b in zip(poly.exterior.coords,list(poly.exterior.coords)[1:])]
    if not edges:return None
    vector,length=max(edges,key=lambda q:q[1]);own=vector/length
    center=np.array(arc['center_mm']);radius=arc['radius_mm'];choices=[]
    for index,endpoint in enumerate(arc['endpoints_mm']):
        radial=_unit(np.array(endpoint)-center)
        u=own if float(own@radial)>0 else-own;n=np.array([-u[1],u[0]])
        if float(u@radial)<.9986:continue
        along=(pts-center)@u;across=(pts-center)@n
        length=float(np.ptp(along));thickness=float(np.ptp(across))
        if not 8<=thickness<=85 or not 200<=length<=1950:continue
        if abs(length-radius)>max(65,radius*.075)or not-70<=min(along)<=70:continue
        if abs(max(along)-radius)>80 or max(abs(across))>85:continue
        if poly.area/(length*thickness)<=.92:continue
        score=abs(length-radius)+abs(float(min(along)))+float(max(abs(across)))
        choices.append((score,{'length_mm':length,'thickness_mm':thickness,
            'hinge_offset_mm':abs(float(min(along))),'score':score,
            'source_axis':u.tolist(),'open_endpoint_index':index,
            'method':'real_closed_source_boundary_measured_on_its_own_long_face',
            'circle_endpoint_axis_used_for_thickness':False,
            'invented_closing_edges':False,'source_geometry_was_closed_before_matching':True}))
    return min(choices,key=lambda q:q[0])[1]if choices else None


def leaf_candidates(elements,candidate):
    arc=candidate['arc'];c=np.array(arc['center_mm']);r=arc['radius_mm']
    excluded={e.key for e in candidate['parts']};choices=[]
    nearby=[e for e in elements if e.key not in excluded and len(e.points)>=2
        and e.bounds[0]>=c[0]-r-120 and e.bounds[2]<=c[0]+r+120
        and e.bounds[1]>=c[1]-r-120 and e.bounds[3]<=c[1]+r+120]
    for e in nearby:
        if not e.closed or not 4<=len(e.points)<=20:continue
        poly=Polygon(e.points);match=_leaf_measure(poly,arc)
        if match:choices.append((match['score'],[e],match,poly))
    for tip in arc['endpoints_mm']:
        u=_unit(np.array(tip)-c);n=np.array([-u[1],u[0]]);parts=[]
        for e in nearby:
            if e.closed or len(e.points)>20:continue
            pts=np.array(e.points)-c;a=pts@u;b=pts@n
            if min(a)<-80 or max(a)>r+100 or max(abs(b))>85:continue
            parts.append(e)
        if len(parts)<2:continue
        lines=[LineString(e.points)for e in parts]
        for poly in polygonize(unary_union(lines)):
            match=_leaf_measure(poly,arc)
            if not match:continue
            # Every selected native part must really trace this closed cycle.
            source=[e for e,line in zip(parts,lines)if line.difference(poly.boundary.buffer(.02)).length<.04]
            if len(source)<2:continue
            if poly.boundary.difference(unary_union([LineString(e.points)for e in source]).buffer(.02)).length>.04:continue
            match={**match,'method':'real_cycle_polygonized_from_all_native_sides_and_caps'}
            choices.append((match['score'],source,match,poly))
    unique={}
    for row in choices:
        key=tuple(sorted(e.key for e in row[1]))
        if key not in unique or row[0]<unique[key][0]:unique[key]=row
    return sorted(unique.values(),key=lambda q:q[0])


def _directions(context,point,excluded):
    output=[]
    for row,line in context.near(Point(point).buffer(RULES['frame_axis_seed_radius_mm'])):
        if row['key']in excluded or not 20<=row['length']<=180:continue
        for u in(row['direction'],-row['direction']):
            if not any(float(u@v)>.999999 for v in output):output.append(u)
    return output


def _source_axis_from_faces(first,last,c,r,u):
    candidates=[]
    for a in frame_vertices(first['polygon']):
        a=np.array(a)
        if np.linalg.norm(a-c)>RULES['maximum_physical_hinge_offset_mm']:continue
        for b in frame_vertices(last['polygon']):
            b=np.array(b);v=b-a;along=float(v@u);normal=abs(float(v@np.array([-u[1],u[0]])))
            if along<=0 or abs(along-r)>80 or normal>RULES['axis_corner_alignment_mm']:continue
            candidates.append((float(np.linalg.norm(a-c))+abs(along-r),a,b))
    return min(candidates,key=lambda q:q[0])if candidates else None


def independent_axis(context,c,r,excluded,other_hinge=None):
    """Orientation and contacts come from actual opposed closed source profiles.

    The fitted radius supplies a search neighborhood only. It supplies neither
    the final axis direction nor the final axis endpoints.
    """
    c=np.array(c)*[1,-1];choices=[]
    for u in _directions(context,c,excluded):
        b=c+u*r if other_hinge is None else np.array(other_hinge)*[1,-1]
        if other_hinge is not None and float(_unit(b-c)@u)<.9986:continue
        first=frame_candidates(c,u,context,excluded)
        last=frame_candidates(b,u,context,excluded)
        for left,right in itertools.product(first,last):
            if set(map(tuple,left['source_parts']))&set(map(tuple,right['source_parts'])):continue
            measured=_source_axis_from_faces(left,right,c,r,u)
            if not measured:continue
            score,a,actual_b=measured;n=np.array([-u[1],u[0]])
            def local(poly,origin,mirror):
                def tx(x,y,z=None):
                    x=np.asarray(x)-origin[0];y=np.asarray(y)-origin[1]
                    return mirror*(x*u[0]+y*u[1]),x*n[0]+y*n[1]
                return transform(tx,poly)
            lp=local(left['polygon'],a,1);rp=local(right['polygon'],actual_b,-1)
            error=lp.hausdorff_distance(rp)
            if error>3 or abs(lp.area-rp.area)/max(lp.area,rp.area)>.15:continue
            pair=[{**j,'method':'opposed_original_profiles_mirrored_at_measured_native_contact_corners',
                'mirror_error_mm':error}for j in(left,right)]
            choices.append((score,a*[1,-1],actual_b*[1,-1],pair))
    if not choices:return None
    _,a,b,pair=min(choices,key=lambda q:q[0])
    return {'method':'axis_between_aligned_real_opposed_source_profile_corners',
        'axis_mm':[a.tolist(),b.tolist()],
        'jamb_end_reference':'axis_mm',
        'direction_from_arc_endpoint':False,'direction_from_open_leaf_perpendicular':False,
        'closed_endpoint_from_arc_radius':False,
        'jambs':[{'end':i,'source_parts':j['source_parts'],
            'geometry_mm_y_down':mapping(j['polygon']),'method':j['method'],
            'mirror_error_mm':j['mirror_error_mm'],
            'profile_gaps_filled':False}for i,j in enumerate(pair)],
        'opening_status':'source_frame_aperture_only_structural_opening_unknown',
        'rough_opening_geometry':None,'rough_opening_width_mm':None,'wall_depth_mm':None}


def _record(candidate,leaf,axis,index,kind='ordinary'):
    _,parts,geometry,poly=leaf;arcs=candidate['parts'];arc=candidate['arc']
    axis_points=axis['axis_mm'];closed=axis_points[1]
    observation=min(math.dist(closed,p)for p in arc['endpoints_mm'])
    arc_tolerance=max(8.,candidate['certificate']['vertex_quantum_mm']*2 if candidate['certificate']else 8.)
    complete=observation<=arc_tolerance
    row={'id':f'DOOR_LEAF_SOURCE_{index:03}','template_id':'source-closed-leaf-native-swing-v1',
        **arc,'arc_source':list(arcs[0].key),'arc_sources':[list(e.key)for e in arcs],
        'leaf_source':list(parts[0].key),'leaf_sources':[list(e.key)for e in parts],
        'leaf_geometry':geometry,'status':'arc_and_leaf_geometrically_matched',
        'source_quantum_certificate':candidate['certificate'],
        'closed_endpoint_mm':closed,'physical_hinge_mm':axis_points[0],
        'axis_evidence':axis,'arc_observation_status':'observed_to_closed_endpoint'if complete else'partial_native_swing_arc',
        'closed_endpoint_observed_on_arc':complete,'arc_closed_endpoint_gap_mm':observation,
        'source_vertices_replaced':False,'arc_geometry_method':'native_parts_in_source_order',
        'arc_completed_to_90_degrees':False,'frame_or_leaf_thickness_inferred':False,
        'opening_status':axis['opening_status'],'rough_opening_geometry':None,
        'quantity_release_allowed':False,'review_status':'open','detection_kind':kind,
        'components':[{'source':list(e.key),'role':'swing_arc'}for e in arcs]+[
            {'source':list(e.key),'role':'leaf_contour'}for e in parts],
        'source_parts_mm':[{'source':list(e.key),'points':e.points,'closed':e.closed,
            'role':'swing_arc'if e in arcs else'leaf_contour'}for e in arcs+parts]}
    return row


def detect(elements,scale,*,context=None,reserved=(),id_start=1):
    """Return (door_records, candidate_audit); does not mutate inputs.

    reserved excludes source parts already owned by an unrelated detector. To
    compare/replace a known leaf representation, pass its local source parts
    unreserved and reconcile by source ownership, never append by count.
    """
    reserved=set(map(tuple,reserved));elements=[e for e in elements if e.key not in reserved]
    if context is None:
        strokes=[{'source_path':e.source_path,'part':e.part,'closed':e.closed,
            'points':[(x/scale,-y/scale)for x,y in e.points]}for e in elements]
        context=PDFContext(strokes,[],scale)
    candidates=arc_candidates(elements,scale);audit=[];proposals=[];with_leaves=[]
    for c in candidates:
        entry={'arc_sources':[list(e.key)for e in c['parts']],**c['arc'],
            'circle_fit_allowed_by_source_evidence':c['fit_allowed'],
            'source_quantum_certificate':c['certificate'],'decision':'rejected',
            'reason':'no_real_closed_leaf'}
        audit.append(entry);leaves=leaf_candidates(elements,c)
        if not leaves:continue
        with_leaves.append((c,leaves,entry))
        if not c['fit_allowed']:
            entry['reason']='circle_residual_requires_joint_partner_grid_certificate';continue
        if c['arc']['radius_mm']<RULES['ordinary_radius_min_mm']:
            entry['reason']='small_leaf_requires_independent_ordinary_partner';continue
        entry['reason']='independent_opposed_source_profiles_not_proved'
        for leaf in leaves:
            excluded={e.key for e in c['parts']+leaf[1]}
            axis=independent_axis(context,c['arc']['center_mm'],c['arc']['radius_mm'],excluded)
            if not axis:continue
            # A profile pair on the open leaf direction is not a closed axis.
            u=_unit(np.array(axis['axis_mm'][1])-axis['axis_mm'][0])
            if abs(float(u@np.array(leaf[2]['source_axis'])))>.97:continue
            row=_record(c,leaf,axis,0)
            proposals.append((abs(c['arc']['sweep_deg']-90),-len(c['parts']),[row],[entry]))
            break
    # A small leaf can only be added with its own real cycle, a separately
    # certified ordinary quarter-swing/closed leaf, a true common endpoint,
    # and independent opposed frame profiles at the two physical hinges.
    for small,small_leaves,se in with_leaves:
        if not RULES['paired_radius_min_mm']<=small['arc']['radius_mm']<RULES['ordinary_radius_min_mm']:continue
        for large,large_leaves,le in with_leaves:
            la=large['arc'];sa=small['arc']
            if not la['radius_mm']>=RULES['ordinary_radius_min_mm']or not 84<=la['sweep_deg']<=96:continue
            if not large['fit_allowed']or {e.key for e in small['parts']}&{e.key for e in large['parts']}:continue
            for sl,ll in itertools.product(small_leaves,large_leaves):
                if {e.key for e in sl[1]}&{e.key for e in ll[1]}:continue
                # Meeting must be the non-open end of EACH independently closed leaf.
                sp=sa['endpoints_mm'][1-sl[2]['open_endpoint_index']]
                lp=la['endpoints_mm'][1-ll[2]['open_endpoint_index']]
                if math.dist(sp,lp)>RULES['native_meeting_tolerance_mm']:continue
                span=math.dist(sa['center_mm'],la['center_mm'])
                if abs(span-sa['radius_mm']-la['radius_mm'])>30:continue
                joint_parts=small['parts']+sl[1]+large['parts']+ll[1]
                cert=_cert(joint_parts,scale)
                if not cert or not _fit_allowed(sa,cert)or not _fit_allowed(la,cert):
                    se['reason']='incompatible_joint_native_coordinate_grid';continue
                excluded={e.key for e in joint_parts}
                axis=independent_axis(context,sa['center_mm'],span,excluded,la['center_mm'])
                if not axis:se['reason']='two_independent_hinge_source_profiles_not_proved';continue
                a,b=np.array(axis['axis_mm']);u=_unit(b-a);n=np.array([-u[1],u[0]])
                meeting=np.array(sp);along=float((meeting-a)@u)
                if not 0<along<math.dist(a,b)or abs(float((meeting-a)@n))>max(8.,cert['vertex_quantum_mm']*2):continue
                pair_rows=[];pair_entries=[]
                for c,leaf,entry,start,end,partner in((small,sl,se,a,meeting,large),(large,ll,le,b,meeting,small)):
                    own_axis={**axis,'axis_mm':[start.tolist(),end.tolist()],
                        'method':'independent_hinge_profile_pair_and_shared_real_closed_arc_endpoint',
                        'hinge_to_hinge_axis_mm':[a.tolist(),b.tolist()],
                        'jamb_end_reference':'hinge_to_hinge_axis_mm',
                        'shared_closed_endpoint_is_native_vertex':True,
                        'partner_arc_sources':[list(e.key)for e in partner['parts']],
                        'opening_status':'paired_source_hinges_and_native_meeting_edge_structural_opening_unknown'}
                    own={**c,'certificate':cert};row=_record(own,leaf,own_axis,0,'paired_small_leaf'if c is small else'paired_independent_ordinary_leaf')
                    row['partner_arc_sources']=[list(e.key)for e in partner['parts']]
                    row['paired_large_leaf_independently_certified']=bool(large['certificate']or dd.circle_arc(dd.Element(-1,0,large['points'],False)))
                    pair_rows.append(row);pair_entries.append(entry)
                # Source ownership commits both independently proved leaves as
                # one atomic proposal. A competing proposal cannot orphan one.
                proposals.append((-1.,-len(joint_parts),pair_rows,pair_entries))
    result=[];used=set()
    for _,_,rows,entries in sorted(proposals,key=lambda q:(q[0],q[1],q[2][0]['arc_sources'])):
        keys={tuple(q['source'])for row in rows for q in row['components']}
        if keys&used:continue
        used.update(keys)
        for row,entry in zip(rows,entries):
            row['id']=f'DOOR_LEAF_SOURCE_{len(result)+id_start:03}'
            result.append(row);entry.update(decision='accepted',reason='independent_source_geometry_proved',record_id=row['id'])
    # Every accepted source stroke has exactly one owner. Smaller subarcs remain
    # diagnostic observations, never extra leaves or extra issue resolutions.
    for entry in audit:
        if entry['decision']=='rejected'and any(tuple(k)in used for k in entry['arc_sources']):
            entry.update(decision='superseded_by_source_owner',reason='native_part_in_accepted_source_chain_or_pair')
    return result,audit
