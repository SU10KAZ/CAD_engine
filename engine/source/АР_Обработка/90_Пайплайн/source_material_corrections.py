"""Reject whole unsupported candidate components in independently native doors.

This is a post-detection reconciliation against the saved candidate core. The
actual source polygon, closed leaf, arc and two source-proven frame ends must
all agree. Review locations select scope only, never subtraction geometry.
No source IDs, page numbers or issue coordinates are encoded here.
"""
import copy
import math
import numpy as np
from shapely import get_parts
from shapely.geometry import LineString, Polygon, box, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from connected_hatched_regions import straight, interior_hatch_length


def native_door_proof(block,component,registry,scale):
    frames=block.get('frame_parts',[])
    if len(frames)!=2:return None
    frame_shapes=[];frame_keys=[];frame_comparisons=[]
    for frame in frames:
        refs=[tuple(k)for k in frame.get('source_parts',[])]
        if not refs or any(k not in registry for k in refs):return None
        g=shape(frame['geometry'])
        ink=unary_union([LineString(registry[k]['points'])for k in refs])
        if g.boundary.difference(ink.buffer(.1/scale)).length*scale>.1:return None
        # Display coordinates come from native float32 PDF extraction. Existing
        # frame reconstruction can differ by one source-coordinate quantum.
        # This is a comparison budget only; neither shape is expanded/trimmed.
        magnitude=max(abs(v)for v in g.bounds)
        quantum=float(np.spacing(np.float32(magnitude)))
        overlap=g.intersection(component).area*scale**2
        budget=max(.01,g.length*quantum*scale**2)
        if overlap>budget:return None
        frame_comparisons.append({'existing_frame_overlap_mm2':overlap,
                                  'native_coordinate_quantum_pdf_pt':quantum,
                                  'comparison_budget_mm2':budget,'geometry_modified':False})
        frame_shapes.append(g);frame_keys.extend(refs)
    axis=LineString([g.centroid for g in frame_shapes])
    if axis.length*scale<300 or axis.intersection(component).length<.5*axis.length:return None
    leaves=[];arcs=[];all_keys=[]
    for part in block.get('leaf_and_swing_parts',[]):
        key=part['source_path'],part['part'];source=registry.get(key)
        if source is None:return None
        actual=LineString(source['points']);saved=LineString(part['points'])
        if actual.hausdorff_distance(saved)*scale>.1:return None
        all_keys.append(key)
        if part['role']=='leaf_contour'and actual.is_ring:
            g=Polygon(actual.coords)
            if not g.is_valid or g.area<=0:continue
            pts=list(g.minimum_rotated_rectangle.exterior.coords)
            lengths=[math.dist(a,b)*scale for a,b in zip(pts,pts[1:])]
            if 20<=min(lengths)<=100 and 330<=max(lengths)<=1850:leaves.append((key,max(lengths)))
        if part['role']=='swing_arc'and len(source['points'])>=4:
            points=np.asarray(source['points'],dtype=float)*scale;origin=points.mean(axis=0);local=points-origin
            fit=np.linalg.lstsq(np.column_stack((2*local,np.ones(len(local)))),np.sum(local**2,axis=1),rcond=None)[0]
            center=fit[:2];distances=np.linalg.norm(local-center,axis=1);radius=float(distances.mean())
            residual=float(np.max(abs(distances-radius)))
            angles=np.unwrap(np.arctan2(local[:,1]-center[1],local[:,0]-center[0]));sweep=abs(float(angles[-1]-angles[0]))*180/math.pi
            if 330<=radius<=1850 and residual<=6 and 30<=sweep<=145:arcs.append((key,radius,residual))
    pair=next(((leaf,arc)for leaf in leaves for arc in arcs if abs(leaf[1]-arc[1])<=10),None)
    if pair is None:return None
    return {'kind':'existing_door_revalidated_against_fresh_native_parts',
            'door_block_id':block['id'],'leaf_source_part':list(pair[0][0]),
            'arc_source_part':list(pair[1][0]),'arc_fit_residual_mm':pair[1][2],
            'native_frame_source_parts':[list(k)for k in sorted(set(frame_keys))],
            'frame_coordinate_comparisons':frame_comparisons,
            'frame_end_axis_geometry':mapping(axis),'frame_end_axis_in_component_fraction':axis.intersection(component).length/axis.length,
            'native_leaf_and_arc_unchanged':True,'two_native_frame_ends_preserved':True,
            'structural_opening_geometry_inferred':False}


def native_wall_end_proof(component,block,fills,strokes,scale):
    """Two actual native host caps independently bound a source door gap.

    Frame ends alone cannot justify deleting a material candidate. White host
    parts also need their own interior transverse texture. Gray structural
    source fills and all real material in the gap are preserved as conflicts.
    """
    frames=[shape(f['geometry'])for f in block.get('frame_parts',[])]
    if len(frames)!=2:return None
    centers=np.array([[g.centroid.x,g.centroid.y]for g in frames]);a,b=centers
    delta=b-a;length=float(np.linalg.norm(delta));u=delta/length
    black=[r for r in strokes if r.get('color')is None or max(abs(v)for v in r['color'])<=.018]
    ink=[LineString(r['points'])for r in black];tree=STRtree(ink)
    straight_ink=[(r,line)for r in black if(line:=straight(r,scale))is not None and line.length*scale<=1000]
    grays=[(r['source_path'],i,g)for r in fills
           if r.get('fill')is not None and max(abs(v-.753)for v in r['fill'])<=.018
           for i,g in enumerate(get_parts(shape(r['geometry'])))if g.geom_type=='Polygon']
    neighborhood=component.buffer(180/scale);ends={0:[],1:[]}
    for row in fills:
        color=row.get('fill',row.get('fill_color'))
        if color is None:continue
        gray=max(abs(v-.753)for v in color)<=.018
        white=max(abs(v-1)for v in color)<=.018
        if not(gray or white):continue
        for index,host in enumerate(get_parts(shape(row['geometry']))):
            if host.geom_type!='Polygon'or not host.intersects(neighborhood):continue
            if host.intersection(component).area*scale**2>.01:continue
            rectangle=host.minimum_rotated_rectangle;vertices=list(rectangle.exterior.coords)
            vector,side=max(((np.array(d)-c,math.dist(c,d))for c,d in zip(vertices,vertices[1:])),key=lambda q:q[1])
            if side<=0:continue
            direction=vector/side;own_hatches=[];gray_joint=None
            if not gray:
                for source,line in straight_ink:
                    if not host.intersects(line)or line.intersection(host).length<.9*line.length:continue
                    v=np.array(line.coords[-1])-line.coords[0]
                    angle=math.degrees(math.acos(min(1,abs(float(v@direction))/line.length)))
                    if 35<=angle<=55 and interior_hatch_length(line,host,source,scale)>=max(1,.1*line.length*scale):
                        own_hatches.append([source['source_path'],source.get('native_part',source['part'])])
                if len(set(map(tuple,own_hatches)))<2:
                    for gray_sid,gray_index,gray_shape in grays:
                        magnitude=max(abs(v)for v in(*host.bounds,*gray_shape.bounds))
                        quantum=float(np.spacing(np.float32(magnitude)))
                        distance=host.distance(gray_shape)
                        if distance>quantum*1.01:continue
                        joint=host.boundary.intersection(gray_shape.boundary.buffer(quantum*1.01))
                        if joint.length*scale>=40:
                            gray_joint={'source_path':gray_sid,'native_component_index':gray_index,
                                        'native_gray_geometry':mapping(gray_shape),
                                        'coordinate_comparison_contact_on_host_boundary':mapping(joint),
                                        'source_boundary_contact_length_mm':joint.length*scale,
                                        'native_distance_mm':distance*scale,
                                        'native_coordinate_quantum_pdf_pt':quantum,
                                        'comparison_only_no_geometry_expansion':True}
                            break
                    if gray_joint is None:continue
            for ring in(host.exterior,*host.interiors):
                for c,d in zip(ring.coords,list(ring.coords)[1:]):
                    cap=LineString([c,d]);v=np.array(d)-c
                    if cap.length*scale<50 or abs(float(v@u))/cap.length>math.sin(math.radians(2)):continue
                    if cap.intersection(component.boundary.buffer(.1/scale)).length*scale<40:continue
                    position=float((np.array(cap.centroid.coords[0])-a)@u)
                    end=0 if position<length*.25 else 1 if position>length*.75 else None
                    if end is None or cap.distance(frames[end])*scale>180:continue
                    local=[int(i)for i in tree.query(cap.buffer(.1/scale))]
                    real=unary_union([ink[i]for i in local])
                    if cap.difference(real.buffer(.1/scale)).length*scale>.1:continue
                    refs=[[black[i]['source_path'],black[i]['part']]for i in local if ink[i].intersection(cap.buffer(.1/scale)).length*scale>.1]
                    ends[end].append({'end':end,'source_path':row['source_path'],'native_component_index':index,
                        'native_host_geometry':mapping(host),'cap_geometry':mapping(cap),'source_cap_parts':refs,
                        'independent_host_hatch_parts':own_hatches,'native_gray_structural_fill':gray,
                        'independent_native_gray_joint':gray_joint,
                        'host_does_not_overlap_rejected_candidate':True,'cap_distance_to_frame_mm':cap.distance(frames[end])*scale})
    if not all(ends.values()):return None
    return {'kind':'two_independent_native_structural_caps_with_real_source_ink',
            'ends':[min(ends[i],key=lambda q:q['cap_distance_to_frame_mm'])for i in(0,1)],
            'review_bbox_used_as_geometry':False,'native_host_geometry_modified':False}


def opening_from_native_caps(frame,proof,data,scale):
    """A void bounded by the two checked native caps, never new wall material."""
    from door_openings import basis,project,pdf,mm,local_rectangle
    a,u,n=basis(frame,scale);ends=sorted(proof['ends'],key=lambda row:row['end'])
    coordinates=[];faces=[];positions=[];normal_ranges=[]
    for end in ends:
        cap=shape(end['cap_geometry']);points=np.array(cap.coords)*scale
        along,normal=project(points,a,u,n)
        coordinates.append(sorted(points,key=lambda point:float((point-a)@n)))
        positions.append(float(np.mean(along)));normal_ranges.append((float(min(normal)),float(max(normal))))
        faces.append({'end':end['end'],'geometry':end['cap_geometry'],'position_u_mm':positions[-1],
                      'normal_interval_mm':list(normal_ranges[-1]),
                      'source_wall_parts':[{'source_path':end['source_path'],'native_component_index':end['native_component_index']}],
                      'source_cap_parts':end['source_cap_parts'],'method':'independent_native_source_fill_cap_with_real_ink'})
    if max(abs(x-y)for x,y in zip(*normal_ranges))>3:return None
    void=Polygon([coordinates[0][0],coordinates[1][0],coordinates[1][-1],coordinates[0][-1]])
    host=unary_union([mm(shape(row['geometry']),scale)for key in('monolith','masonry','compound_boards','compound_core')for row in data.get(key,[])])
    width=positions[1]-positions[0];low=sum(q[0]for q in normal_ranges)/2;high=sum(q[1]for q in normal_ranges)/2
    if not void.is_valid or not 300<=width<=4000 or not 50<=high-low<=1000 or void.intersection(host.buffer(-.1)).area>.5:return None
    opening={'role':'opening_void','material':None,'separate_quantity':False,'geometry':pdf(void,scale),
             'status':'two_pdf_jamb_faces','jamb_faces':faces,'rough_width_mm':width,'wall_depth_mm':high-low,
             'local_u_interval_mm':positions,'local_n_interval_mm':[low,high],
             'method':'paired_independent_native_caps_and_empty_source_void',
             'opening_basis':'native_fill_caps_and_real_source_ink; nominal size and engineering approval unknown',
             'native_structural_jamb_source_checked':True,'engineer_approved':False}
    points=[point for jamb in frame['jambs']for poly in get_parts(mm(shape(jamb['geometry']),scale))
            if poly.geom_type=='Polygon'for point in poly.exterior.coords]
    _,frame_normal=project(points,a,u,n)
    opening['frame_closure_geometry']=pdf(local_rectangle(a,u,n,*positions,float(min(frame_normal)),float(max(frame_normal))),scale)
    return opening


def correct(core,fills,strokes,issues):
    """Use fresh source evidence to reject candidate bodies, never carve walls."""
    result=copy.deepcopy(core);scale=core['summary']['mm_per_pdf_point']
    registry={(r['source_path'],r['part']):r for r in strokes}
    native={}
    for row in fills:
        for index,g in enumerate(get_parts(shape(row['geometry']))):
            if g.geom_type=='Polygon':native.setdefault(row['source_path'],[]).append((index,g))
    opened=[(r['id'],box(*r['bbox_pdf_display_pt']))for r in issues if r['status']=='open']
    black=[(r,straight(r,scale))for r in strokes if r.get('color')is None or max(abs(v)for v in r['color'])<=.018]
    black=[(r,line)for r,line in black if line is not None and line.length*scale<=1000]
    gray_material=unary_union([shape(row['geometry'])for row in fills if row.get('fill')is not None and max(abs(v-.753)for v in row['fill'])<=.018])
    changes=[];conflicts=[];masonry=[];affected=set()
    for row in result['masonry']:
        color=row.get('fill')
        if not row.get('template_id','').startswith('native-connected-hatched-region-')or color is None or max(abs(v-1)for v in color)>.018:
            masonry.append(row);continue
        original=list(get_parts(shape(row['geometry'])));kept=[]
        for g in original:
            scoped=[uuid for uuid,region in opened if g.intersection(region).area>0]
            actual=next(((index,p)for index,p in native.get(row['source_path'],[])if p.symmetric_difference(g).area<=1e-12 and p.boundary.hausdorff_distance(g.boundary)<=1e-9),None)
            if not scoped or actual is None:
                kept.append(g);continue
            native_gray_overlap=g.intersection(gray_material).area*scale**2
            if native_gray_overlap>.01:
                conflicts.append({'source_path':row['source_path'],'native_component_index':actual[0],
                                  'status':'NATIVE_MATERIAL_CONFLICT_REQUIRES_REVIEW',
                                  'native_gray_overlap_mm2':native_gray_overlap,'geometry_preserved':True,
                                  'open_review_issue_ids':scoped})
                kept.append(g);continue
            hits=[(r,line)for r,line in black if line.intersection(g).length>=.9*line.length]
            interior=sum(interior_hatch_length(line,g,r,scale)for r,line in hits)
            # A positive physical texture keeps the candidate; this repair
            # handles the precisely demonstrated boundary-only false host.
            if interior>1e-8:
                kept.append(g);continue
            proof=next((p for block in core['door_assemblies']if(p:=native_door_proof(block,g,registry,scale))),None)
            if proof is None:
                kept.append(g);continue
            block=next(b for b in core['door_assemblies']if b['id']==proof['door_block_id'])
            structural=native_wall_end_proof(g,block,fills,strokes,scale)
            if structural is None:
                kept.append(g);continue
            affected.add(proof['door_block_id'])
            changes.append({'source_path':row['source_path'],'native_component_index':actual[0],
                            'rejected_geometry':mapping(g),'rejected_candidate_area_mm2':g.area*scale**2,
                            'open_review_issue_ids':scoped,'status':'REJECTED_FALSE_MATERIAL_CANDIDATE',
                            'reason':'no interior hatch; boundary door ink was counted as wall texture',
                            'fresh_native_component_exact':True,'interior_hatch_length_mm':interior,
                            'door_source_proof':proof,'structural_source_gap_proof':structural,
                            'material_source_fill_deleted':False,
                            'bbox_used_as_subtraction_geometry':False,'quantity_release_allowed':False})
        if len(kept)==len(original):
            masonry.append(row);continue
        if not kept:continue
        retained=unary_union(kept);updated=copy.deepcopy(row);updated['geometry']=mapping(retained)
        updated['hatch_lines']=[h for h in row.get('hatch_lines',[])if LineString(h['points']).intersection(retained).length*scale>.1]
        for field in('source_hatch_parts','source_boundary_parts'):
            updated[field]=[k for k in row.get(field,[])if tuple(k)in registry and LineString(registry[tuple(k)]['points']).intersection(retained.buffer(.1/scale)).length*scale>.1]
        updated['prior_component_proofs_before_user_review']=updated.pop('native_component_proofs',[])
        updated['native_component_proofs']=[{'geometry':mapping(g),'prior_geometry_retained_exactly':True,
                                            'native_component_index':next((i for i,p in native[row['source_path']]if p.symmetric_difference(g).area<=1e-12),None)}for g in kept]
        updated['source_material_revalidation']='whole boundary-only false candidate components rejected; all other components exact'
        masonry.append(updated)
    result['masonry']=masonry
    if affected:
        from door_openings import opening_components
        from door_assemblies import build_door_assemblies
        selected=[f for f in result['door_frames']if f['opening_id'].replace('DOOR_OPENING_','DOOR_BLOCK_')in affected]
        rebuilt={f['opening_id']:f for f in opening_components(result,selected,scale)}
        for change in changes:
            opening_id=change['door_source_proof']['door_block_id'].replace('DOOR_BLOCK_','DOOR_OPENING_')
            frame=rebuilt[opening_id]
            source_opening=opening_from_native_caps(frame,change['structural_source_gap_proof'],result,scale)
            if source_opening is not None:frame['opening']=source_opening
        result['door_frames']=[rebuilt.get(f['opening_id'],f)for f in result['door_frames']]
        assemblies={b['id']:b for b in build_door_assemblies(result)}
        # Keep every unrelated record, including neighboring accepted doors,
        # byte-for-byte at the JSON-value level.
        result['door_assemblies']=[assemblies[b['id']]if b['id']in affected else b for b in core['door_assemblies']]
    return result,{'schema':'whole-native-false-material-correction-v1','corrections':changes,'source_conflicts':conflicts,
                   'changed_door_opening_associations':sorted(affected),
                   'native_material_deleted':False,'native_door_leaf_arc_frame_geometry_modified':False,
                   'room_geometry_or_topology_recomputed':False,'user_issue_status_modified':False,
                   'quantity_release_allowed':False}
