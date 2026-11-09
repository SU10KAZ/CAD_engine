"""Experimental gray-anchored native boundary network with float32 joints.

Input is native fills/strokes and source scale only; no page, source keys, issue
coordinates, old geometry or CAD is consulted. This keeps all frozen variants.
Only whole native short polygons are returned, never a peer wall, envelope,
snapped vertex, connecting strip, closing cap or material/quantity assignment.
The sole new relation is a parallel, opposite-sided native boundary pair at no
more than one native float32 coordinate quantum. Both original edges are kept
in the proof, and the numerical gap/overlap remains in the output geometry.
Every surviving node still needs >=99.5% external-boundary proof and <=2mm gap.
"""
import math,re
import numpy as np
from shapely import get_parts
from shapely.geometry import shape,LineString,Point,mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from short_native_review import Evidence,color_is,rectangle_sides
from shared_native_review import ink_proof,missing_stats,crossing_texture,hatch_angle,curved_symbols

TEMPLATE='native-float32-joint-gray-anchored-network-review-v2'

def edges(g):
    for ring in (g.exterior,*g.interiors):
        for a,b in zip(ring.coords,list(ring.coords)[1:]):
            if a!=b:yield tuple(a),tuple(b)

def quantum_for(points):
    return max(float(abs(np.spacing(np.float32(abs(v)))))for p in points for v in p)

def native_float32(points):
    return all(float(np.float32(v))==v for p in points for v in p)

def boundary_contacts(g,h,scale,minimum_mm):
    """Return original paired boundary intervals, without joining polygons."""
    result=[]
    for a,b in edges(g):
        ax,ay=b[0]-a[0],b[1]-a[1];length=math.hypot(ax,ay);u=(ax/length,ay/length);normal=(-u[1],u[0])
        for c,d in edges(h):
            vx,vy=d[0]-c[0],d[1]-c[1];peer_length=math.hypot(vx,vy)
            if abs(ax*vy-ay*vx)/(length*peer_length)>math.sin(math.radians(.01)):continue
            distances=[abs((p[0]-a[0])*normal[0]+(p[1]-a[1])*normal[1])for p in (c,d)]
            separation=max(distances);quantum=quantum_for((a,b,c,d))
            exact=separation<=1e-12
            if not exact and (separation>quantum+1e-12 or not native_float32((a,b,c,d))):continue
            values=[(p[0]-a[0])*u[0]+(p[1]-a[1])*u[1]for p in (c,d)]
            lo=max(0,min(values));hi=min(length,max(values))
            if (hi-lo)*scale<minimum_mm:continue
            start=(a[0]+lo*u[0],a[1]+lo*u[1]);end=(a[0]+hi*u[0],a[1]+hi*u[1]);middle=((start[0]+end[0])/2,(start[1]+end[1])/2)
            offset=max(.1/scale,2*quantum)
            plus=Point(middle[0]+normal[0]*offset,middle[1]+normal[1]*offset)
            minus=Point(middle[0]-normal[0]*offset,middle[1]-normal[1]*offset)
            if not((g.covers(plus)and h.covers(minus))or(g.covers(minus)and h.covers(plus))):continue
            target=LineString((start,end));peer_edge=LineString((c,d))
            peer=LineString((peer_edge.interpolate(peer_edge.project(Point(start))),peer_edge.interpolate(peer_edge.project(Point(end)))))
            # A broad material overlap cannot masquerade as a coordinate alias.
            overlap=g.intersection(h).area
            if overlap>target.length*quantum*1.01+1e-12:continue
            result.append({'candidate_source_edge':[a,b],'peer_source_edge':[c,d],
                'candidate_boundary_interval':mapping(target),'peer_boundary_interval':mapping(peer),
                'kind':'exact_native_shared_boundary'if exact else'one_native_float32_quantum_parallel_boundary_pair',
                'source_coordinate_quantum_pdf_pt':quantum,'maximum_edge_separation_pdf_pt':separation,
                'native_polygon_overlap_pdf_pt2':overlap,'extracted_native_polygon_gap_pdf_pt':g.distance(h),
                'paired_boundary_span_pdf_pt':target.length,'near_pair_is_not_exact_contact':not exact,
                'native_fill_boundary_is_black_ink':False,'black_ink_emitted':False,'opposite_native_interiors_checked':True,
                'output_geometry_snapped_or_joined':False})
    return result

def contact_support(contacts,field):return unary_union([shape(q[field])for q in contacts])

def source_segment_provenance(g,strokes,refs,scale):
    """Separate actual native centerline ink from print-width proof queries.

    Whole part keys are context references. Every usable interval carries its
    original segment index, segment t and full-part arclength t. Neither result
    assigns primary ownership of a shared native part or creates any edge.
    """
    refs=set(map(tuple,refs));registry={}
    for row in strokes:
        k=row['source_path'],row.get('part',0)
        if k not in refs:continue
        if k in registry and registry[k]['points']!=row['points']:raise ValueError('Ambiguous native source part points; segment ownership cannot be assigned')
        registry[k]=row
    ink=[];queries=[]
    fill_edges=[(ring_index,edge_index,c,d)for ring_index,ring in enumerate((g.exterior,*g.interiors))for edge_index,(c,d)in enumerate(zip(ring.coords,list(ring.coords)[1:]))if c!=d]
    for k,row in sorted(registry.items()):
        points=row['points'];lengths=[math.dist(a,b)for a,b in zip(points,points[1:])];total=sum(lengths);cumulative=0.
        if total<=0:continue
        tolerance=min(15/scale,max(.75/scale,(row.get('width_pdf_pt')or 0)/2+.1/scale))
        for segment_index,(a,b,length)in enumerate(zip(points,points[1:],lengths)):
            if length<=0:continue
            segment=LineString((a,b));vx,vy=b[0]-a[0],b[1]-a[1]
            def record(piece,role):
                t0,t1=sorted((segment.project(Point(piece.coords[0]))/length,segment.project(Point(piece.coords[-1]))/length))
                return {'source_path':k[0],'part':k[1],'segment_index':segment_index,
                    'source_part_points':points,'source_segment_points':[a,b],
                    'source_segment_t_range':[t0,t1],
                    'source_part_arclength_t_range':[(cumulative+t0*length)/total,(cumulative+t1*length)/total],
                    'points':list(piece.coords),'native_interval_length_pdf_pt':piece.length,
                    'role':role,'primary_ownership_of_whole_part_claimed':False,
                    'primary_owner_assignment':'deferred_to_atomic_source_registry',
                    'new_closing_edge':False,'native_fill_boundary_stroked_as_ink':False}
            for piece in get_parts(segment.intersection(g)):
                if piece.geom_type=='LineString'and piece.length>1e-12:
                    item=record(piece,'actual_native_ink_inside_source_polygon')
                    item['display_threshold_passed']=piece.length*scale>=.1;ink.append(item)
            for ring_index,edge_index,c,d in fill_edges:
                wx,wy=d[0]-c[0],d[1]-c[1];edge=LineString((c,d))
                if abs(vx*wy-vy*wx)/(length*edge.length)>math.sin(math.radians(2)):continue
                if edge.intersection(segment.buffer(tolerance)).length*scale<=.1:continue
                for piece in get_parts(segment.intersection(edge.buffer(tolerance))):
                    if piece.geom_type!='LineString'or piece.length<=1e-12:continue
                    item=record(piece,'print_width_boundary_support_query_only')
                    item.update(native_fill_edge_index=[ring_index,edge_index],native_fill_edge_points=[c,d],
                        proof_query_tolerance_pdf_pt=tolerance,physical_ink_export_allowed=False)
                    queries.append(item)
            cumulative+=length
    return {'source_part_refs_role':'context_only_not_whole_part_ownership',
        'parameterization':'segment t in[0,1];full-part t is normalized arclength of complete extracted native points',
        'actual_native_ink_intervals':ink,'boundary_print_support_query_intervals':queries}

def detect(fills,strokes,scale,spans=()):
    if not math.isfinite(scale)or scale<=0:raise ValueError('positive source-bound diagnostic scale required')
    identities=[r['source_path']for r in fills]
    if len(identities)!=len(set(identities)):raise ValueError('Each source fill path must appear once with all of its native components')
    ev=Evidence(strokes,scale);curves,curve_refs=curved_symbols(strokes,scale);curve_tree=STRtree(curves)
    gray=[(r,i,g)for r in fills if color_is(r,.753)for i,g in enumerate(get_parts(shape(r['geometry'])))if g.geom_type=='Polygon'and g.is_valid and g.area*scale**2>=30000]
    gray_tree=STRtree([g for r,i,g in gray]);gray_union=unary_union([g for r,i,g in gray])
    equipment=[]
    for label in spans:
        if not re.fullmatch(r'Лф\s*[-–]\s*\d+',label['text'].strip(),re.I):continue
        point=Point((label['bbox'][0]+label['bbox'][2])/2,(label['bbox'][1]+label['bbox'][3])/2)
        equipment.extend(shape(r['geometry'])for r in fills if color_is(r,1)and shape(r['geometry']).area*scale**2>=1e6 and shape(r['geometry']).covers(point))
    nodes=[];rejected=[]
    for row in fills:
        if not color_is(row,1):continue
        for index,g in enumerate(get_parts(shape(row['geometry']))):
            if g.geom_type!='Polygon'or not g.is_valid or g.interiors or g.area*scale**2<3000:continue
            dims=rectangle_sides(g,scale)
            if dims is None:continue
            width,length,u=dims
            if not 50<=width<=300 or length<60:continue
            hs=ev.hatch(g,width,u)
            # This separate mode never inherits texture from a parent fill.
            if len(hs)<2 or(length>650 and len(hs)<3):continue
            if crossing_texture(g,ev)or any(g.intersection(domain).area>g.area*.05 for domain in equipment):continue
            interior=g.buffer(-.5/scale)
            if any(curves[int(i)].intersection(interior).length*scale>=10 for i in curve_tree.query(interior)):continue
            ink=unary_union([h[3]for h in hs]);density=ink.length*scale/(g.area*scale**2)
            if density<.002 or g.difference(ink.buffer(300/scale)).area>max(1/scale**2,g.area*.005):continue
            if g.intersection(gray_union).area*scale**2>.01:continue
            support,refs=ink_proof(g.boundary,ev);missing,fraction,gap=missing_stats(g.boundary,support,scale)
            nodes.append({'row':row,'index':index,'g':g,'width':width,'length':length,'hatches':hs,'angle':hatch_angle(hs),
                'ink':support,'ink_refs':refs,'missing':missing,'ink_fraction':fraction,'ink_gap':gap,'density':density})
    tree=STRtree([n['g']for n in nodes]);adj={i:[]for i in range(len(nodes))};links={};anchors={i:[]for i in range(len(nodes))}
    max_quantum=max((quantum_for(n['g'].exterior.coords)for n in nodes),default=1e-9)
    for i,n in enumerate(nodes):
        for value in tree.query(n['g'],predicate='dwithin',distance=max_quantum+1e-12):
            j=int(value)
            if j<=i or nodes[j]['row']['source_path']==n['row']['source_path']:continue
            if abs(math.sin(n['angle']-nodes[j]['angle']))>math.sin(math.radians(7)):continue
            contacts=boundary_contacts(n['g'],nodes[j]['g'],scale,max(40,min(n['width'],nodes[j]['width'])*.45))
            if contacts:links[i,j]=contacts;adj[i].append(j);adj[j].append(i)
        for value in gray_tree.query(n['g'],predicate='dwithin',distance=max_quantum+1e-12):
            r,index,g=gray[int(value)]
            contacts=boundary_contacts(n['g'],g,scale,max(40,n['width']*.45))
            if contacts:anchors[i].append({'source_path':r['source_path'],'native_component_index':index,'native_gray_geometry':mapping(g),
                'source_gray_fill':r['fill'],'gray_source_area_pdf_pt2':g.area,'contacts':contacts,
                'evidence_role':'actual_native_gray_paint_boundary_not_material_or_engineering_acceptance'})
    active=set(range(len(nodes)));removed=[];metrics={}
    while active:
        failed=[]
        for i in active:
            n=nodes[i];support=[n['ink']]
            for j in adj[i]:
                if j not in active:continue
                field='candidate_boundary_interval'if i<j else'peer_boundary_interval'
                support.append(contact_support(links[min(i,j),max(i,j)],field).buffer(.000001/scale))
            support.extend(contact_support(a['contacts'],'candidate_boundary_interval').buffer(.000001/scale)for a in anchors[i])
            missing,fraction,gap=missing_stats(n['g'].boundary,unary_union(support),scale)
            metrics[i]={'external_boundary_support_fraction':fraction,'maximum_unsupported_external_boundary_pdf_pt':gap/scale,'remaining_missing_geometry':mapping(missing)}
            if fraction<.995 or gap>2:failed.append(i)
        if not failed:break
        removed.extend({'source_path':nodes[i]['row']['source_path'],'native_component_index':nodes[i]['index'],**metrics[i]}for i in failed)
        active.difference_update(failed)
    out=[]
    for start in sorted(active):
        n=nodes[start]
        if n['length']>650:continue
        visited=set();queue=[(start,[start])];path=None
        while queue:
            i,route=queue.pop(0)
            if i in visited or i not in active:continue
            visited.add(i)
            if anchors[i]and any(len(nodes[k]['hatches'])>=3 and nodes[k]['length']>=350 for k in route if k!=start):path=route;break
            queue.extend((j,route+[j])for j in adj[i]if j not in visited and j in active)
        if path is None:continue
        # Keep the entire proven dependency component, not only an anchor path.
        component=set();queue=[start]
        while queue:
            i=queue.pop()
            if i in component or i not in active:continue
            component.add(i);queue.extend(adj[i])
        dependencies=[]
        for i in sorted(component):
            q=nodes[i]
            dependencies.append({'source_path':q['row']['source_path'],'native_component_index':q['index'],
                'native_geometry':mapping(q['g']),'source_hatch_parts':[list(h[0])for h in q['hatches']],
                'source_boundary_parts':[list(k)for k in q['ink_refs']],
                'source_ink_support_fraction_before_joints':q['ink_fraction'],'source_ink_max_gap_before_joints_pdf_pt':q['ink_gap']/scale,
                'source_segment_provenance':source_segment_provenance(q['g'],strokes,q['ink_refs'],scale),
                'gray_source_anchors':anchors[i],**metrics[i]})
        network_links=[{'first_source_key':[nodes[i]['row']['source_path'],nodes[i]['index']],
            'second_source_key':[nodes[j]['row']['source_path'],nodes[j]['index']],'contacts':contacts}
            for (i,j),contacts in links.items()if i in component and j in component]
        out.append({'source_path':n['row']['source_path'],'native_component_index':n['index'],'geometry':mapping(n['g']),
            'template_id':TEMPLATE,'status':'REQUIRES_REVIEW','classification':'unknown_architectural_source_candidate',
            'material':None,'nominal_width_mm':None,'material_confirmed':False,'engineer_approved':False,'quantity_release_allowed':False,'export_to_masonry':False,
            'source_hatch_parts':[list(h[0])for h in n['hatches']],'source_boundary_parts':[list(k)for k in n['ink_refs']],
            'measured_short_side_pdf_pt':n['width']/scale,'measured_long_side_pdf_pt':n['length']/scale,
            'measurement_units':'pdf_display_pt','certified_mm_output':None,'mm_output_requires_bound_accepted_certificate':True,
            'source_segment_provenance':source_segment_provenance(n['g'],strokes,[*n['ink_refs'],*[h[0]for h in n['hatches']]],scale),
            'geometry_expanded':False,'source_polygon_unchanged':True,
            'proof':{'kind':'whole_boundary_proven_native_float32_joint_network_with_native_gray_anchor',
                'nodes':dependencies,'native_boundary_pairs':network_links,'independent_gray_anchor_path':[[nodes[i]['row']['source_path'],nodes[i]['index']]for i in path],
                'all_nodes_checked_to_fixed_point':True,'query_intervals_never_exported_as_physical_edges':True,
                'coordinate_quantum_does_not_modify_output':True,'new_closing_edges':[]}})
    return out,{'template_id':TEMPLATE,'eligible_independent_nodes':len(nodes),'native_boundary_links':len(links),
        'fixed_point_nodes':len(active),'removed_unsupported_nodes':removed,'candidates':len(out),
        'no_frozen_variant_modified':True,'no_page_source_ID_or_ROI_inputs':True,'material_acceptance':False,'quantity_release_allowed':False}
