"""Native filled-body proof, explicitly separate from complete black-ink proof.

An exact native filled boundary closes a source body, not a physical ink edge.
Bodies need their own independent interior texture and genuine opposite ink
witnesses. Short bodies additionally need an independent real source anchor.
An anchor is actual outlined gray paint or a different hatched body's remote
window with both physical longitudinal faces and >=3 independent hatch parts.
No proof query, minimum rectangle, clip edge, cap or joining strip is output.
"""
import math,re
from shapely.geometry import shape,mapping,LineString,Point
from shapely.ops import unary_union
from shapely import get_parts
from shapely.strtree import STRtree
from short_native_review import Evidence,color_is
from shared_native_review import ink_proof,missing_stats,curved_symbols,long_faces
from native_crossed_texture_evidence import crossing_texture
from source_native_joint_network import boundary_contacts,quantum_for,source_segment_provenance
from native_global_hatch_evidence import family_model,global_hatch,difference
from shared_native_review import hatch_angle

TEMPLATE='native-filled-body-independent-global-hatch-and-real-anchor-unknown-v2'

def project(line,origin,u):
    return LineString([(sum((p[j]-origin[j])*u[j] for j in (0,1)),0) for p in line.coords])

def detect(fills,strokes,scale,spans=(),crop=None,include_provenance=True):
    if not math.isfinite(scale) or scale<=0:raise ValueError('positive diagnostic scale required')
    if len({r['source_path'] for r in fills})!=len(fills):raise ValueError('source fill path must be unique')
    ev=Evidence(strokes,scale);families=family_model(fills,ev)
    curves,crefs=curved_symbols(strokes,scale);ctree=STRtree(curves)
    gray=[(r,i,g) for r in fills if color_is(r,.753) for i,g in enumerate(get_parts(shape(r['geometry']))) if g.geom_type=='Polygon' and g.area*scale**2>=30000]
    gtree=STRtree([g for r,i,g in gray]);nodes=[];inventory=[]
    # A legend domain is an actual enclosing native closed contour containing
    # an explicit source legend heading, never a hand drawn ROI.
    markers=[r for r in spans if re.search(r'условн\w*\s+обознач|legend|symbol\s+key',r['text'],re.I)]
    legends=[]
    from shapely.geometry import Polygon
    for line in ev.closed:
        if len(line.coords)<4:continue
        domain=Polygon(line)
        if not domain.is_valid:continue
        if any(domain.covers(Point((r['bbox'][0]+r['bbox'][2])/2,(r['bbox'][1]+r['bbox'][3])/2)) for r in markers):legends.append(domain)
    equipment=[]
    for label in spans:
        if re.fullmatch(r'Лф\s*[-–]\s*\d+',label['text'].strip(),re.I):
            point=Point((label['bbox'][0]+label['bbox'][2])/2,(label['bbox'][1]+label['bbox'][3])/2)
            equipment += [shape(r['geometry']) for r in fills if color_is(r,1) and shape(r['geometry']).area*scale**2>=1e6 and shape(r['geometry']).covers(point)]
    for row in fills:
        if not color_is(row,1):continue
        for index,g in enumerate(get_parts(shape(row['geometry']))):
            if g.geom_type!='Polygon' or not g.is_valid:continue
            rect=g.minimum_rotated_rectangle;pts=list(rect.exterior.coords)
            L,vec=max((math.dist(a,b),(b[0]-a[0],b[1]-a[1])) for a,b in zip(pts,pts[1:]))
            if L==0:continue
            W=min(math.dist(a,b) for a,b in zip(pts,pts[1:]));u=(vec[0]/L,vec[1]/L)
            reasons=[]
            if g.interiors:reasons.append('native_body_has_holes')
            if g.area*scale**2<3000 or not 50<=W*scale<=300 or L*scale<60:reasons.append('outside_existing_thin_native_body_domain')
            hs,hr=global_hatch(g,W*scale,u,ev,families)
            if len(hs)<2 or (L*scale>650 and len(hs)<3):reasons.append('insufficient_local_independent_hatches')
            texture=unary_union([h[3] for h in hs]);density=texture.length*scale/(g.area*scale**2)
            if density<.002 or g.difference(texture.buffer(300/scale)).area>max(1/scale**2,g.area*.005):reasons.append('insufficient_distributed_local_interior_texture')
            if crossing_texture(g,ev):reasons.append('crossed_insulation_texture')
            if any(g.intersection(x).area>g.area*.05 for x in equipment):reasons.append('explicit_lift_domain')
            if any(x.covers(g.representative_point()) for x in legends):reasons.append('explicit_native_legend_container')
            if crop is not None and g.intersects(crop.boundary):reasons.append('source_view_crop_boundary_is_not_a_native_body_closure')
            interior=g.buffer(-.5/scale)
            if any(curves[int(j)].intersection(interior).length*scale>=10 for j in ctree.query(interior)):reasons.append('curved_opening_symbol_in_native_body')
            faces=long_faces(g,scale);origin=pts[0];side_records=[];projected=[];refs=set()
            for face in faces:
                support,parts=ink_proof(face,ev);cuts=face.intersection(support)
                _,fraction,gap=missing_stats(face,support,scale)
                side_records.append({'reference_long_face_query':mapping(face),'reference_is_physical_ink':False,
                    'actual_source_ink_parts':[list(p) for p in parts],
                    'printed_source_support_span_pdf_pt':cuts.length,'support_fraction':fraction,
                    'max_unwitnessed_span_pdf_pt':gap/scale,'support_query_geometry':mapping(cuts),
                    'query_geometry_export_allowed':False})
                projected.append(unary_union([project(q,origin,u) for q in get_parts(cuts) if q.geom_type=='LineString' and not q.is_empty]))
                refs.update(parts)
                if cuts.length*scale<max(40,W*scale*.45):reasons.append('missing_genuine_opposite_longitudinal_ink_witness')
            windows=[]
            if len(projected)==2:
                both=projected[0].intersection(projected[1])
                for interval in get_parts(both):
                    if interval.geom_type!='LineString' or interval.is_empty or interval.length*scale<350:continue
                    lo,hi=interval.bounds[0],interval.bounds[2]
                    contained=[h for h in hs if all(lo<=sum((p[j]-origin[j])*u[j] for j in (0,1))<=hi for p in h[3].coords)]
                    if len(contained)>=3:windows.append({'axis_interval_pdf_pt':[lo,hi],'real_two_face_span_pdf_pt':interval.length,
                        'independent_local_hatch_parts':[list(h[0]) for h in contained],
                        'axis_origin_pdf_pt':origin,'axis_unit_vector':u,'reference_window_export_allowed':False})
            own_ink,irefs=ink_proof(g.boundary,ev);_,ifrac,igap=missing_stats(g.boundary,own_ink,scale)
            record={'source_key':[row['source_path'],index],'geometry':mapping(g),'eligibility_failures':sorted(set(reasons)),
                'native_body_rectangle_occupancy_diagnostic_only':g.area/rect.area,
                'local_independent_hatch_parts':[list(h[0]) for h in hs],
                'local_hatch_aliases':[{'source_path':h[2]['source_path'],'native_part':h[2].get('native_part',h[2]['part']),
                    'extracted_part':h[2]['part'],'points':h[2]['points']} for h in hs],
                'global_hatch_rejections':hr,'longitudinal_ink_witnesses':side_records,'independent_real_host_windows':windows,
                'native_filled_body_boundary_is_physical_ink':False,
                'old_complete_boundary_ink_fraction_diagnostic_only':ifrac,'old_complete_boundary_ink_gap_pdf_pt':igap/scale,
                'source_body_closure':'actual_native_filled_polygon_not_a_black_stroke','material':None}
            inventory.append(record)
            if reasons:continue
            nodes.append({'row':row,'key':(row['source_path'],index),'g':g,'width':W*scale,'length':L*scale,
                'hatches':hs,'angle':hatch_angle(hs),'refs':refs|set(irefs),'windows':windows,'record':record})
    tree=STRtree([n['g'] for n in nodes]);adj={i:[] for i in range(len(nodes))};links={};anchors={i:[] for i in range(len(nodes))}
    maxq=max((quantum_for(n['g'].exterior.coords) for n in nodes),default=1e-9)
    for i,n in enumerate(nodes):
        for hit in tree.query(n['g'],predicate='dwithin',distance=maxq+1e-12):
            j=int(hit);peer=nodes[j]
            if j<=i or peer['key'][0]==n['key'][0] or difference(n['angle'],peer['angle'])>7:continue
            pairs=boundary_contacts(n['g'],peer['g'],scale,max(40,min(n['width'],peer['width'])*.45))
            if pairs:links[i,j]=pairs;adj[i].append(j);adj[j].append(i)
        for hit in gtree.query(n['g'],predicate='dwithin',distance=maxq+1e-12):
            r,j,g=gray[int(hit)];outline=ev.explicit_closed_outline(g)
            if not outline:continue
            overlap=n['g'].intersection(g);pairs=boundary_contacts(n['g'],g,scale,max(40,n['width']*.45))
            if pairs or overlap.area>0:
                anchors[i].append({'source_key':[r['source_path'],j],'native_gray_geometry':mapping(g),
                    'actual_closed_black_outline_parts':[list(q) for q in outline],
                    'native_filled_area_overlap_pdf_pt2':overlap.area,'native_boundary_pairs':pairs,
                    'anchor_does_not_confirm_material':True})
    out=[]
    for start,n in enumerate(nodes):
        visited=set();pending=[(start,[start])];chosen=None
        while pending:
            i,path=pending.pop(0)
            if i in visited:continue
            visited.add(i);host=nodes[i]
            if anchors[i]:chosen={'kind':'native_gray_paint_with_actual_closed_black_outline','path':path,'anchors':anchors[i]};break
            # A short component cannot use itself as an independent host.
            if host['windows'] and (i!=start or n['length']>650):
                chosen={'kind':('intrinsic_real_two_face_hatched_source_window' if i==start else 'independent_real_two_face_hatched_source_window'),
                    'path':path,'host_source_key':list(host['key']),'windows':host['windows'],
                    'ink_anchor_is_independent_of_interior_hatch':'opposite actual native ink parts; no fill/clip/query edge used as physical ink'};break
            pending += [(j,path+[j]) for j in adj[i] if j not in visited]
        n['record']['native_body_peers']=[list(nodes[j]['key']) for j in adj[start]]
        n['record']['real_anchor']=chosen
        if chosen is None:
            n['record']['eligibility_failures'].append('no_independent_real_source_anchor');continue
        # Broad gray overlap is source anchor context, not a second output body.
        if any(n['g'].intersection(g).area*scale**2>.01 for r,j,g in gray):
            n['record']['output_role']='anchor_context_only_native_gray_overlap';continue
        route=chosen['path'];pair_rows=[{'first':list(nodes[a]['key']),'second':list(nodes[b]['key']),
            'contacts':links[min(a,b),max(a,b)]} for a,b in zip(route,route[1:])]
        proof={'tier':'architecture_unknown_native_shape','local_body_evidence':n['record'],
            'anchor_kind':chosen['kind'],'anchor_source_path':[list(nodes[i]['key']) for i in route],
            'anchor_evidence':chosen,'native_body_boundary_pairs':pair_rows,
            'closed_native_shape_is_not_complete_black_ink_or_material_proof':True}
        row={'source_path':n['key'][0],'native_component_index':n['key'][1],'geometry':mapping(n['g']),
            'template_id':TEMPLATE,'tier':'architecture_unknown_native_shape','classification':'unknown_architectural_source_candidate',
            'status':'REQUIRES_REVIEW','material':None,'nominal_width_mm':None,'engineer_approved':False,
            'export_to_masonry':False,'quantity_release_allowed':False,'geometry_expanded':False,'source_polygon_unchanged':True,
            'native_body_boundary_stroked_as_black_ink':False,'new_closing_edges':[],'snap_or_bridge':False,
            'source_hatch_parts':[list(h[0]) for h in n['hatches']],'source_boundary_parts':[list(q) for q in sorted(n['refs'])],
            'proof':proof}
        if include_provenance:row['source_segment_provenance']=source_segment_provenance(n['g'],strokes,[*n['refs'],*[(h[2]['source_path'],h[2]['part']) for h in n['hatches']]],scale)
        out.append(row)
    return out,{'template_id':TEMPLATE,'global_hatch_families':families,'inventory':inventory,
        'qualified_body_nodes':len(nodes),'native_body_links':len(links),'candidates':len(out),
        'complete_black_ink_gate_thresholds_changed':False,'native_shape_tier_does_not_claim_complete_ink':True,
        'native_body_criteria':{'minimum_local_independent_hatches':2,'long_body_minimum_hatches':3,
            'hatch_minimum_density_per_internal_mm':.002,'hatch_local_coverage_radius_internal_mm':300,
            'opposite_real_ink_witness_minimum_span_internal_mm':40,'opposite_witness_minimum_width_fraction':.45,
            'independent_host_real_two_face_window_internal_mm':350,'independent_host_window_hatches':3},
        'material_acceptance':False,'quantity_release_allowed':False}
