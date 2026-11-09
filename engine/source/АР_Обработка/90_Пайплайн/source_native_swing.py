"""Whole-native-source swing family and post-topology review reconciliation.

No page/ROI/source-ID allowlist. Detection reads only the authoritative full PDF
vector context and candidate source parts. Existing classified geometry is read
AFTER proposals, solely to preserve owners and reconcile physical display ink.
Jamb cycles/axis are references, not material/void geometry or room barriers.
"""
import copy,hashlib,json,math,re,collections,itertools
import numpy as np
from shapely.geometry import LineString,Point
from shapely.strtree import STRtree
from shapely.ops import unary_union
import door_detector as dd
import source_swing_doors as sw
from source_native_swing_geometry import arc_chains,fit_parts,own_leaf,frame_cycles,nearest_frame,arc_does_not_borrow_frame

_FRAME_MODELS={}

def canon(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):return hashlib.sha256(canon(value).encode()).hexdigest()
def frame_model_key(binding):return digest([binding['native_vectors_sha256'],binding['scale'],binding['operator_kinds'],binding['precision_mm']])
def make_binding(strokes,scale,source_sha256,page_rect,operator_kinds,pdf_page=None,view=None):
    extent=max(abs(x)for x in page_rect)
    precision=2*math.sqrt(2)*2**(math.floor(math.log2(extent))-23)*scale
    return {'schema':'full-native-swing-context-v1','strokes':strokes,'scale':scale,'source_sha256':source_sha256,
        'page_rect':list(page_rect),'pdf_page':pdf_page,'view':view,'operator_kinds':operator_kinds,
        'precision_mm':precision,'full_page_scope':True,'native_vectors_sha256':digest(strokes)}

def binding_from_page(page,drawings,scale,source_sha256,view=None):
    from architectural_geometry import source_strokes
    strokes=source_strokes(page,list(page.rect))
    return make_binding(strokes,scale,source_sha256,list(page.rect),
        {str(i):sorted({q[0]for q in row['items']})for i,row in enumerate(drawings)},page.number+1,view)

def detect(elements,scale,binding,*,reserved=()):
    if binding.get('schema')!='full-native-swing-context-v1'or binding.get('full_page_scope')is not True or binding.get('scale')!=scale or digest(binding['strokes'])!=binding.get('native_vectors_sha256'):
        raise ValueError('authoritative full native PDF context required')
    expected=2*math.sqrt(2)*2**(math.floor(math.log2(max(abs(x)for x in binding['page_rect'])))-23)*scale
    if binding.get('precision_mm')!=expected:raise ValueError('unproved extraction precision')
    precision=expected;registry={(q['source_path'],q['part']):q for q in binding['strokes']};excluded=set(map(tuple,reserved));candidate_keys={e.key for e in elements}
    full=[]
    for key,q in registry.items():
        if float(q.get('width_pdf_pt',0)or 0)>.4:continue
        kinds=binding['operator_kinds'].get(str(key[0]),[])
        if not kinds or any(k not in('l','qu','re')for k in kinds):continue
        full.append(dd.Element(*key,[[x*scale,-y*scale]for x,y in q['points']],q['closed']))
    by={e.key:e for e in full};index=dd.ElementIndex(full);frames=frame_cycles(full,precision)
    _FRAME_MODELS.clear();_FRAME_MODELS[frame_model_key(binding)]=(frames,by)
    observations=arc_chains([e for e in full if e.key not in excluded],precision);eligible=[];audit=[]
    for obs in observations:
        keys={tuple(q['source'])for q in obs['native_parts']}
        if not keys<=candidate_keys:continue
        item={'arc_sources':[list(k)for k in sorted(keys)],'decision':'rejected','reason':'no_own_native_leaf'};audit.append(item)
        if not arc_does_not_borrow_frame(obs,frames):item['reason']='arc_borrows_real_fixed_jamb_source';continue
        local=index.near_arc(obs['arc'],220);leaf=own_leaf(local,obs,precision)
        if leaf is None:continue
        if not {e.key for e in leaf['parts']}<=candidate_keys or any(e.key in excluded for e in leaf['parts']): item['reason']='own_native_leaf_not_in_candidate_view_or_reserved';continue
        # Whole native geometry, not a clipped or inferred proxy.
        if any(canon(e.points)!=canon([[x*scale,-y*scale]for x,y in registry[e.key]['points']])for e in leaf['parts']):item['reason']='own_leaf_not_exact_whole_native_part';continue
        eligible.append((obs,leaf,item))
    # Keep one complete source chain per real own leaf; no subarc quantities.
    chosen={}
    for obs,leaf,item in eligible:
        token=tuple(sorted(e.key for e in leaf['parts']));old=chosen.get(token)
        if old is None or len(obs['native_parts'])>len(old[0]['native_parts']):chosen[token]=(obs,leaf,item)
    eligible=list(chosen.values());groups=[]
    def sources(row):return {tuple(q['source'])for q in row[0]['native_parts']}|{e.key for e in row[1]['parts']}
    def frame_ref(frame):
        return {'source_parts':[list(e.key)for e in frame['profile']['parts']],
            'native_parts':[{'source':list(e.key),'points_mm_y_up':e.points,'closed':e.closed}for e in frame['profile']['parts']],
            'native_anchor_mm_y_up':frame['actual_native_corner_mm_y_up'],
            'native_vertex_refs':[{'source':list(e.key),'vertex':i}for e in frame['profile']['parts']for i,p in enumerate(e.points)if p==frame['actual_native_corner_mm_y_up']],
            'contact_gap_mm':frame['actual_landmark_to_corner_gap_mm'],'cycle_contact_gaps_mm':frame['profile']['contact_gaps_mm'],
            'method':frame['profile']['source_cycle_kind'],'reference_only':True,'render':False,'material':None,'physical_owner':None}
    def prove(rows,paired):
        own=set().union(*(sources(q)for q in rows));cert=sw._cert([by[k]for k in sorted(own)],scale)
        for obs,leaf,item in rows:
            limit=max(dd.CIRCLE['max_residual_mm'],obs['arc']['radius_mm']*dd.CIRCLE['max_relative_residual'],cert['maximum_circle_residual_mm']if cert else 0.)
            if obs['arc']['fit_max_residual_mm']>limit:item['reason']='own_source_grid_does_not_bound_fit';return None
        if paired:
            if sources(rows[0])&sources(rows[1]):return None
            closed=[q[0]['arc']['endpoints_mm'][1-q[1]['open_endpoint_index']]for q in rows]
            if math.dist(*closed)>precision:return None
            refs=[nearest_frame(frames,q[1]['own_hinge_native_point_mm_y_up'],own,precision)for q in rows]
        else:
            obs,leaf,item=rows[0];closed=obs['arc']['endpoints_mm'][1-leaf['open_endpoint_index']]
            refs=[nearest_frame(frames,leaf['own_hinge_native_point_mm_y_up'],own,precision),nearest_frame(frames,closed,own,precision)]
        if not all(refs):
            for q in rows:q[2]['reason']='independent_actual_native_jamb_cycles_not_proved'
            return None
        fk=[{e.key for e in q['profile']['parts']}for q in refs]
        if fk[0]&fk[1]or any(k in own for ks in fk for k in ks):return None
        if paired:
            a,b=[np.array(q['actual_native_corner_mm_y_up'])for q in refs];v=b-a;length=float(np.linalg.norm(v))
            if length==0:return None
            meeting=np.array(closed[0]);along=float((meeting-a)@v/length);normal=abs(float(np.cross(np.r_[v/length,0.],np.r_[meeting-a,0.])[2]))
            bound=(cert['vertex_quantum_mm']*math.sqrt(2)if cert else 0.)+precision
            if not 0<along<length or normal>bound:return None
        return cert,[frame_ref(q)for q in refs]
    for i,a in enumerate(eligible):
        for b in eligible[i+1:]:
            if math.dist(a[0]['arc']['endpoints_mm'][1-a[1]['open_endpoint_index']],b[0]['arc']['endpoints_mm'][1-b[1]['open_endpoint_index']])>precision:continue
            proof=prove([a,b],True)
            if proof:groups.append((0,[a,b],proof))
    for a in eligible:
        proof=prove([a],False)
        if proof:groups.append((1,[a],proof))
    accepted=[];used=set()
    for priority,group,(grid,jambs)in sorted(groups,key=lambda q:(q[0],tuple(sorted(k for row in q[1]for k in sources(row))))):
        keys=set().union(*(sources(q)for q in group))
        if keys&used:continue
        used|=keys;axis=[q['native_anchor_mm_y_up']for q in jambs];signature=digest(sorted(keys));paired=len(group)==2
        for number,(obs,leaf,item)in enumerate(group):
            arcparts=[by[tuple(q['source'])]for q in obs['native_parts']];parts=leaf['parts'];arc=obs['arc']
            row={'id':'NATIVE_SOURCE_'+signature[:14]+'_'+str(number),'template_id':'whole-native-grid-swing-family-v1',**arc,
                'arc_source':list(arcparts[0].key),'arc_sources':[list(e.key)for e in arcparts],
                'leaf_source':list(parts[0].key),'leaf_sources':[list(e.key)for e in parts],
                'components':[{'source':list(e.key),'role':'swing_arc'}for e in arcparts]+[{'source':list(e.key),'role':'leaf_graphic_native_source'}for e in parts],
                'source_parts_mm':[{'source':list(e.key),'points':e.points,'closed':e.closed,'role':'swing_arc'if e in arcparts else'leaf_graphic_native_source'}for e in arcparts+parts],
                'leaf_geometry':{'method':leaf['source_cycle_type'],'invented_closing_edges':False,'material_contour_proved':False},
                'status':'arc_and_leaf_geometrically_matched','review_status':'open','native_source_family':True,'native_group_signature':signature,
                'source_quantum_certificate':grid,'native_arc_join_witnesses':obs['join_witnesses'],
                'source_precision_angular_reversals':obs['negative_steps_only_at_source_precision_joins'],
                'native_leaf_contact_gaps_mm':leaf['contact_gaps_mm'],
                'axis_evidence':{'axis_mm':axis,'hinge_to_hinge_axis_mm':axis,'jambs':jambs,'reference_only':True,
                    'method':'two_existing_independent_native_jamb_vertices','direction_from_arc_endpoint':False,'direction_from_open_leaf_perpendicular':False,
                    'closed_endpoint_from_arc_radius':False,'source_binding_sha256':binding['native_vectors_sha256']},
                'source_binding':{k:binding[k]for k in('schema','source_sha256','pdf_page','view','precision_mm','native_vectors_sha256')},
                'material':None,'nominal_width_mm':None,'height_mm':None,'engineer_approved':False,'quantity_release_allowed':False,
                'arc_completed_to_90_degrees':False,'source_vertices_replaced':False,'frame_or_leaf_thickness_inferred':False,
                'new_physical_join_edges':0,'whole_native_context_parts':len(registry)}
            if paired:row['partner_arc_sources']=[q['source']for q in group[1-number][0]['native_parts']]
            accepted.append(row);item.update(decision='source_proved_review_only',reason='whole_native_parts_and_two_independent_jamb_cycles',group=signature)
    return accepted,audit

def component_keys(row):return {tuple(q['source'])for q in row['components']}
def arc_keys(row):return set(map(tuple,row.get('arc_sources',[row['arc_source']])))
def next_id(rows,prefix):
    values=[int(q['id'][len(prefix):])for q in rows if q['id'].startswith(prefix)and q['id'][len(prefix):].isdigit()]
    return prefix+f'{max(values,default=0)+1:03}'

def validate_proposals(proposals,binding):
    """Fail closed on stale/edited refs, dummy frames, lost caps or fake joins."""
    if binding.get('schema')!='full-native-swing-context-v1'or binding.get('full_page_scope')is not True or digest(binding['strokes'])!=binding.get('native_vectors_sha256'):
        raise ValueError('full authoritative source binding mismatch')
    scale=binding['scale'];precision=2*math.sqrt(2)*2**(math.floor(math.log2(max(abs(v)for v in binding['page_rect'])))-23)*scale
    if precision!=binding.get('precision_mm'):raise ValueError('source precision cannot be increased')
    native={(q['source_path'],q['part']):q for q in binding['strokes']}
    model=_FRAME_MODELS.get(frame_model_key(binding))
    if model is None:
        by={k:dd.Element(*k,[[x*scale,-y*scale]for x,y in q['points']],q['closed'])for k,q in native.items()
            if float(q.get('width_pdf_pt',0)or 0)<=.4 and binding['operator_kinds'].get(str(k[0]))and all(v in('l','qu','re')for v in binding['operator_kinds'][str(k[0])])}
        model=(frame_cycles(list(by.values()),precision),by);_FRAME_MODELS.clear();_FRAME_MODELS[frame_model_key(binding)]=model
    frames,by=model
    validated_leaves={}
    for row in proposals:
        if row.get('native_source_family')is not True or row.get('engineer_approved')is not False or row.get('quantity_release_allowed')is not False:
            raise ValueError('source evidence cannot approve an engineering product')
        if any(k not in row or row[k]is not None for k in('material','nominal_width_mm','height_mm')):raise ValueError('unknown material/nominal/height must remain null')
        if any(row.get(k)is not False for k in('arc_completed_to_90_degrees','source_vertices_replaced','frame_or_leaf_thickness_inferred'))or row.get('new_physical_join_edges')!=0:raise ValueError('synthetic curves/closures or inferred material are forbidden')
        if canon(row.get('source_binding'))!=canon({k:binding[k]for k in('schema','source_sha256','pdf_page','view','precision_mm','native_vectors_sha256')}):
            raise ValueError('proposal source SHA mismatch')
        refs={tuple(q['source']):q for q in row.get('source_parts_mm',[])};owned=component_keys(row)
        if set(refs)!=owned or owned!=arc_keys(row)|set(map(tuple,row['leaf_sources'])):raise ValueError('complete original native source parts required')
        for key,q in refs.items():
            if key not in by or q['closed']!=native[key]['closed']or canon(q['points'])!=canon(by[key].points):raise ValueError('native source points/closure changed or missing')
        variants=[]
        arcparts=[by[tuple(k)]for k in row['arc_sources']]
        for reversals in itertools.product((False,True),repeat=len(arcparts)):
            observation=fit_parts([(e.key,e.points[::-1]if rev else e.points)for e,rev in zip(arcparts,reversals)],precision)
            if observation and all(math.dist(a,b)<1e-7 for a,b in zip(observation['arc']['endpoints_mm'],row['endpoints_mm'])):
                variants.append(observation)
        if not variants:raise ValueError('real monotone native chain/precision joins not reproduced')
        observation=min(variants,key=lambda q:abs(q['arc']['radius_mm']-row['radius_mm']))
        if any(abs(observation['arc'][k]-row[k])>1e-7 for k in('radius_mm','sweep_deg','fit_max_residual_mm'))or math.dist(observation['arc']['center_mm'],row['center_mm'])>1e-7:
            raise ValueError('fitted observation does not reproduce actual source vertices')
        if canon(observation['join_witnesses'])!=canon(row.get('native_arc_join_witnesses',[])):raise ValueError('source gaps/join provenance changed')
        if canon(observation['negative_steps_only_at_source_precision_joins'])!=canon(row.get('source_precision_angular_reversals',[])):raise ValueError('source precision angular proof changed')
        if not arc_does_not_borrow_frame(observation,frames):raise ValueError('arc source borrowed from a real fixed jamb')
        leaf=own_leaf([by[tuple(k)]for k in row['leaf_sources']],observation,precision)
        if leaf is None or {e.key for e in leaf['parts']}!=set(map(tuple,row['leaf_sources'])):raise ValueError('missing own source profile/cap or foreign leaf')
        if canon(leaf['contact_gaps_mm'])!=canon(row.get('native_leaf_contact_gaps_mm')):raise ValueError('source leaf contact gaps changed')
        validated_leaves[id(row)]=leaf
        axis=row.get('axis_evidence',{});jambs=axis.get('jambs',[])
        if len(jambs)!=2 or axis.get('reference_only')is not True:raise ValueError('two source-only independent jamb proofs required')
        if axis.get('source_binding_sha256')!=binding['native_vectors_sha256']or any(axis.get(k)is not False for k in('direction_from_arc_endpoint','direction_from_open_leaf_perpendicular','closed_endpoint_from_arc_radius')):raise ValueError('axis must bind original native source without inferred construction')
        if axis.get('axis_mm')!=axis.get('hinge_to_hinge_axis_mm'):raise ValueError('changed reference axis')
        keys=[]
        for end,jamb in enumerate(jambs):
            partkeys=set(map(tuple,jamb['source_parts']));keys.append(partkeys)
            nativeparts=jamb.get('native_parts',[])
            if not partkeys or len(jamb['source_parts'])!=len(partkeys)or len(nativeparts)!=len(partkeys)or {tuple(q['source'])for q in nativeparts}!=partkeys:raise ValueError('complete nonempty native jamb cycle payload required')
            if partkeys&owned:raise ValueError('jamb/leaf source ownership conflict')
            if any(k not in by for k in partkeys):raise ValueError('missing or non-linear native jamb profile')
            for part in nativeparts:
                key=tuple(part['source'])
                if key not in partkeys or canon(part['points_mm_y_up'])!=canon(by[key].points)or part.get('closed')!=native[key]['closed']:raise ValueError('changed native jamb points/closure/source binding')
            cycles=frame_cycles([by[k]for k in partkeys],precision)
            if not cycles or not all(any(k in{e.key for e in cycle['parts']}for cycle in cycles)for k in partkeys):raise ValueError('incomplete actual native jamb cycle')
            anchor=jamb['native_anchor_mm_y_up']
            if anchor!=axis['hinge_to_hinge_axis_mm'][end]or not any(p==anchor for k in partkeys for p in by[k].points):raise ValueError('axis anchor is not its actual native jamb vertex')
            if not jamb.get('native_vertex_refs')or any(tuple(q['source'])not in partkeys or not 0<=q['vertex']<len(by[tuple(q['source'])].points)or by[tuple(q['source'])].points[q['vertex']]!=anchor for q in jamb['native_vertex_refs']):raise ValueError('wrong native jamb vertex reference')
            expected_refs={(key,i)for key in partkeys for i,p in enumerate(by[key].points)if p==anchor}
            actual_refs=[(tuple(q['source']),q['vertex'])for q in jamb['native_vertex_refs']]
            if len(actual_refs)!=len(expected_refs)or set(actual_refs)!=expected_refs:raise ValueError('incomplete native anchor vertex references')
            if jamb.get('reference_only')is not True or jamb.get('physical_owner')is not None or jamb.get('material')is not None:raise ValueError('jamb provenance is reference-only, not material ownership')
            if jamb.get('render',False)is not False:raise ValueError('jamb proof payload cannot request physical rendering')
        if keys[0]&keys[1]:raise ValueError('opposed jambs are not independent')
        if not row.get('partner_arc_sources'):
            closed=row['endpoints_mm'][1-leaf['open_endpoint_index']]
            if math.dist(leaf['own_hinge_native_point_mm_y_up'],axis['axis_mm'][0])>precision or math.dist(closed,axis['axis_mm'][1])>precision:
                raise ValueError('single-door jambs do not contact its actual own hinge/closed endpoint')
    # Common grid is recomputed from OWN complete source group, never a supplied
    # scalar tolerance or unrelated neighbor geometry.
    groups=collections.defaultdict(list)
    for row in proposals:groups[row['native_group_signature']].append(row)
    for rows in groups.values():
        keys=set().union(*(component_keys(q)for q in rows));grid=sw._cert([by[k]for k in sorted(keys)],scale)
        if any(q['native_group_signature']!=digest(sorted(keys))for q in rows):raise ValueError('native source group identity does not match its complete source parts')
        if any(canon(q['axis_evidence'])!=canon(rows[0]['axis_evidence'])for q in rows):raise ValueError('one common opposed jamb/hinge-axis proof required for the atomic group')
        axis=rows[0]['axis_evidence'];axispoints=axis['hinge_to_hinge_axis_mm']
        if len(rows)==2:
            for q,other in((rows[0],rows[1]),(rows[1],rows[0])):
                if set(map(tuple,q.get('partner_arc_sources',[])))!=arc_keys(other):raise ValueError('reciprocal partner source proof required')
            landmarks=[validated_leaves[id(q)]['own_hinge_native_point_mm_y_up']for q in rows]
        else:
            q=rows[0];leaf=validated_leaves[id(q)]
            landmarks=[leaf['own_hinge_native_point_mm_y_up'],q['endpoints_mm'][1-leaf['open_endpoint_index']]]
        reconstructed=[nearest_frame(frames,p,keys,precision)for p in landmarks]
        if not all(reconstructed):raise ValueError('independent actual source jambs cannot be reconstructed at own leaf landmarks')
        expected={tuple(q['actual_native_corner_mm_y_up']):q for q in reconstructed}
        if len(expected)!=2:raise ValueError('opposed native jamb anchors are not independent')
        for anchor,jamb in zip(axispoints,axis['jambs']):
            actual=expected.get(tuple(anchor))
            if actual is None or set(map(tuple,jamb['source_parts']))!={e.key for e in actual['profile']['parts']}:raise ValueError('foreign real jamb is not the actual own-leaf/opposed source profile')
            if abs(jamb.get('contact_gap_mm',-1)-actual['actual_landmark_to_corner_gap_mm'])>1e-7 or canon(jamb.get('cycle_contact_gaps_mm'))!=canon(actual['profile']['contact_gaps_mm']):raise ValueError('native jamb contact proof differs from original source')
        if any(q.get('partner_arc_sources')for q in rows):
            if len(rows)!=2:raise ValueError('atomic pair lost a partner')
            closed=[];hingeends=[]
            for q in rows:
                leaf=validated_leaves[id(q)]
                closed.append(q['endpoints_mm'][1-leaf['open_endpoint_index']])
                axis=q['axis_evidence']['hinge_to_hinge_axis_mm'];gaps=[math.dist(leaf['own_hinge_native_point_mm_y_up'],p)for p in axis]
                if min(gaps)>precision:raise ValueError('independent jamb does not contact its own leaf hinge')
                hingeends.append(gaps.index(min(gaps)))
            if math.dist(*closed)>precision:raise ValueError('actual partner endpoints do not meet at source precision')
            if set(hingeends)!={0,1}:raise ValueError('two leaves do not have independent own hinge profiles')
            a,b=map(np.array,axispoints);v=b-a;length=float(np.linalg.norm(v))
            if length==0:raise ValueError('zero opposed hinge axis')
            meeting=np.array(closed[0]);along=float((meeting-a)@v/length)
            normal=abs(float(np.cross(np.r_[v/length,0.],np.r_[meeting-a,0.])[2]))
            bound=(grid['vertex_quantum_mm']*math.sqrt(2)if grid else 0.)+precision
            if not 0<along<length or normal>bound:raise ValueError('actual closed meeting does not lie between opposed own source jambs')
        for q in rows:
            if canon(q.get('source_quantum_certificate'))!=canon(grid):raise ValueError('own-source grid provenance changed')
            allowed=max(dd.CIRCLE['max_residual_mm'],q['radius_mm']*dd.CIRCLE['max_relative_residual'],grid['maximum_circle_residual_mm']if grid else 0.)
            if q['fit_max_residual_mm']>allowed:raise ValueError('source grid does not bound circle residual')
    return True

def reconcile(data,proposals):
    """Atomic groups, stable prior leaf/opening IDs; only post-detection roles."""
    result=copy.deepcopy(data);baseline=copy.deepcopy(data);changes=[];updated=set();processed=set()
    groups=collections.defaultdict(list)
    for row in proposals:groups[row['native_group_signature']].append(row)
    for token,rows in groups.items():
        pair=any(r.get('partner_arc_sources')for r in rows)
        if pair and(len(rows)!=2 or arc_keys(rows[0])!=set(map(tuple,rows[1].get('partner_arc_sources',[])))or arc_keys(rows[1])!=set(map(tuple,rows[0].get('partner_arc_sources',[])))):
            raise ValueError('atomic reciprocal native source pair required')
        keys=set().union(*(component_keys(r)for r in rows));arcs=set().union(*(arc_keys(r)for r in rows))
        matches=[q for q in result['doors']if arc_keys(q)&arcs]
        from source_system_integration import source_keys_from_rows
        exclusive=source_keys_from_rows([q for layer in('window_profiles','facade_subsystem_profiles','gate_lines')for q in result.get(layer,[])])
        if keys&exclusive:
            changes.append({'action':'rejected_existing_window_facade_or_gate_part_owner','group':token});continue
        if any(q not in matches and component_keys(q)&keys for q in result['doors']):
            changes.append({'action':'rejected_foreign_native_part_owner','group':token});continue
        prior_ids={q.get('opening_id')for q in matches}
        physical_frames=[q for q in result.get('door_frames',[])if q.get('opening_id')in prior_ids and
            (any(j.get('geometry')for j in q.get('jambs',[]))or q.get('opening',{}).get('geometry')or
             any(j.get('geometry')for j in q.get('opening',{}).get('jamb_faces',[])))]
        physical_blocks=[q for q in result.get('door_assemblies',[])if q.get('opening_id')in prior_ids and
            any(j.get('geometry')for j in q.get('frame_parts',[]))]
        if physical_frames or physical_blocks:
            changes.append({'action':'rejected_existing_physical_frame_requires_explicit_delta_review','group':token});continue
        from native_interval_adapter import _positive_collinear_overlap
        proposed_edges=[{'points':[a,b],'references':[{'native_points':[a,b]}]}
            for row in rows for part in row['source_parts_mm']for a,b in zip(part['points'],part['points'][1:])if a!=b]
        foreign_ids={q['id']for q in result['doors']if q not in matches}
        foreign_ink=False
        scale=result['summary']['mm_per_pdf_point']
        for line in result.get('door_lines',[]):
            if line.get('door_id')not in foreign_ids:continue
            pts=[[x*scale,-y*scale]for x,y in line['points']]
            if any(_positive_collinear_overlap({'points':[a,b],'references':[{'native_points':[a,b]}]},edge)
                for a,b in zip(pts,pts[1:])if a!=b for edge in proposed_edges):foreign_ink=True;break
        if foreign_ink:
            changes.append({'action':'rejected_foreign_physical_ink_owner','group':token});continue
        if len(rows)==1 and matches and all((component_keys(q)==component_keys(rows[0])or
                (len(arc_keys(rows[0]))==1 and q.get('leaf_geometry',{}).get('method')!='single_source_radial_line_and_two_host_contacts'))for q in matches):continue
        if pair and len(matches)==2 and component_keys(matches[0])|component_keys(matches[1])==keys and len({q.get('opening_id')for q in matches})==1 and all(q.get('opening_kind')=='double_leaf'for q in matches):continue
        old_openings={q['opening_id']for q in matches if q.get('opening_id')};members=[]
        for row in rows:
            prior=[q for q in matches if arc_keys(q)&arc_keys(row)]
            if len(prior)>1:raise ValueError('ambiguous previous native leaf owner')
            incoming=copy.deepcopy(row)
            if prior:
                old=prior[0];incoming['id']=old['id']
                if component_keys(old)==component_keys(row):
                    saved=copy.deepcopy(old)
                    proof_fields=('axis_evidence','partner_arc_sources','native_source_family','native_group_signature','source_binding',
                        'source_parts_mm','source_quantum_certificate','native_arc_join_witnesses','native_leaf_contact_gaps_mm',
                        'source_precision_angular_reversals','whole_native_context_parts','new_physical_join_edges',
                        'engineer_approved','quantity_release_allowed','material','nominal_width_mm','height_mm',
                        'arc_completed_to_90_degrees','source_vertices_replaced','frame_or_leaf_thickness_inferred')
                    saved.update({k:incoming[k]for k in proof_fields if k in incoming});incoming=saved
                result['doors']=[q for q in result['doors']if q['id']!=old['id']]
            else:incoming['id']=next_id(result['doors']+members,'DOOR_LEAF_')
            members.append(incoming)
        opening_id=min(old_openings)if old_openings else next_id(result['openings'],'DOOR_OPENING_')
        if any(q.get('opening_id')in old_openings and q not in matches for q in result['doors']):raise ValueError('native proposal would orphan an existing opening member')
        for row in members:row.update(opening_id=opening_id,opening_kind='double_leaf'if pair else'single_leaf',partner_leaf_ids=[r['id']for r in members if r['id']!=row['id']])
        result['doors'].extend(members);result['openings']=[q for q in result['openings']if q['id']not in old_openings]
        opening={'id':opening_id,'kind':'double_leaf'if pair else'single_leaf','leaf_ids':[q['id']for q in members],
            'template_id':'whole-native-grid-swing-family-v1','geometry_matched':True,'engineer_approved':False,
            'native_source_reference_only':True,'previous_opening_aliases':sorted(old_openings-{opening_id})}
        result['openings'].append(opening);updated.add(opening_id);processed|=old_openings
        axis=rows[0]['axis_evidence'];scale=result['summary']['mm_per_pdf_point']
        frame={'opening_id':opening_id,'kind':opening['kind'],'leaf_ids':opening['leaf_ids'],'axis_pdf':[[x/scale,-y/scale]for x,y in axis['hinge_to_hinge_axis_mm']],
            'jambs':[],'source_jamb_reference_cycles':copy.deepcopy(axis['jambs']),'axis_evidence':axis,
            'native_source_reference_only':True,'status':'native_jamb_source_references_only','engineer_approved':False,
            'opening':{'role':'opening_void','geometry':None,'jamb_faces':[],'material':None,'separate_quantity':False,
                'status':'native_source_reference_only_structural_opening_unknown','structural_jambs_confirmed':False}}
        result.setdefault('source_native_swing_prior_frames',[]).extend(copy.deepcopy([q for q in result.get('door_frames',[])if q['opening_id']in old_openings]))
        result['door_frames']=[q for q in result.get('door_frames',[])if q['opening_id']not in old_openings];result['door_frames'].append(frame)
        result['door_assemblies']=[q for q in result.get('door_assemblies',[])if q['opening_id']not in old_openings]
        changes.append({'action':'native_atomic_pair'if pair else'native_whole_chain_leaf','opening_id':opening_id,
            'previous_leaf_ids':[q['id']for q in matches],'leaf_ids':opening['leaf_ids'],'prior_opening_ids':sorted(old_openings),
            'arc_sources':sorted(arcs),'source_group_signature':token,'engineering_acceptance':False})
    if not updated:return data,changes
    lookup={tuple(q['source']):q for row in proposals for q in row['source_parts_mm']};line_owner={tuple(c['source']):q for q in result['doors']for c in q['components']}
    old_lines={(q['source_path'],q['part']):q for q in result['door_lines']if q.get('opening_id')in processed}
    result['door_lines']=[q for q in result['door_lines']if q.get('opening_id')not in processed]
    for key,row in line_owner.items():
        if row['opening_id']not in updated:continue
        q=lookup[key];scale=result['summary']['mm_per_pdf_point'];role=next(c['role']for c in row['components']if tuple(c['source'])==key)
        if key in old_lines:
            saved=copy.deepcopy(old_lines[key]);saved.update(door_id=row['id'],opening_id=row['opening_id']);result['door_lines'].append(saved)
        else:
            result['door_lines'].append({'source_path':key[0],'part':key[1],'points':[[x/scale,-y/scale]for x,y in q['points']],
                'door_id':row['id'],'opening_id':row['opening_id'],'role':role})
    # Keep every original complete source part. Physical intervals are a
    # separate display representation and do not manufacture closing segments.
    result['source_native_swing_updated_openings']=sorted(updated)
    result['source_native_swing_reconciliation']=changes
    assert {q['id']for q in baseline['doors']}<={q['id']for q in result['doors']}
    assert len(result['doors'])==len({q['id']for q in result['doors']})
    return result,changes

def enrich(data,proposals,binding):
    validate_proposals(proposals,binding)
    result,changes=reconcile(data,proposals)
    if result is data:return data
    from native_interval_adapter import source_index
    from source_native_swing_intervals import normalize_source_ink,target_emission_rows
    from door_assemblies import build_door_assemblies
    raw=source_index(binding['strokes']);updated=set(result['source_native_swing_updated_openings']);ledgers={}
    prior_display=data.get('source_native_swing_display_intervals',{})
    prior_cad=data.get('source_native_swing_cad_display_intervals',prior_display)
    display={k:copy.deepcopy(v)for k,v in prior_display.items()if k not in updated}
    cad_display={k:copy.deepcopy(v)for k,v in prior_cad.items()if k not in updated}
    original_keys={(q['source_path'],q['part'])for q in data['door_lines']}
    for row in result['door_lines']:
        key=(row['source_path'],row['part'])
        if row.get('opening_id')in updated and key not in original_keys:row['points']=copy.deepcopy(raw[key][0]['points'])
    owned=[];prior_openings={q['id']for q in data['openings']};prior_leaf_ids={q['id']for q in data['doors']}
    for frame in result['door_frames']:
        opening=frame['opening_id']
        if opening not in updated:continue
        new=[{**q,'owners':[q['door_id']],'priority':0 if q['door_id']in prior_leaf_ids else 1}for q in result['door_lines']if q['opening_id']==opening]
        for cycle in frame['source_jamb_reference_cycles']:
            for q in cycle['native_parts']:
                key=q['source'];native=raw[tuple(key)][0]
                new.append({'source_path':key[0],'part':key[1],'points':native['points'],'owners':[opening],
                    'priority':2 if opening in prior_openings else 3,'role':'native_jamb_ink_review','opening_id':opening})
        for ordinal,row in enumerate(new):
            row['id']=opening+':owned-source-row:'+str(ordinal);owned.append(row)
    normalized=normalize_source_ink(owned,result,binding['strokes'],updated)
    result['source_native_swing_global_interval_ledger']=normalized
    target_rows={target:target_emission_rows(normalized,target)for target in('scene','cad')}
    for opening in sorted(updated):
        belongs=lambda atom:any(q.get('original_record_id')==opening and not q['legacy']for q in atom['claims'])
        emitted=[q for q in target_rows['scene']if q['display_owner'].get('original_record_id')==opening]
        cad_display[opening]=[q for q in target_rows['cad']if q['display_owner'].get('original_record_id')==opening]
        peer=[q for q in target_rows['scene']if belongs(q)and q['display_owner'].get('original_record_id')!=opening]
        covered=[q for q in normalized['covered_by_legacy']if belongs(q)]
        display[opening]=emitted;ledgers[opening]={'supplemental':emitted,'covered_by_legacy':covered,'covered_by_native_peer':peer,
            'legacy_conflicts':normalized['legacy_conflicts'],'legacy_conflict_scope':'global_updated_openings',
            'global_checks':normalized['checks'],'all_native_part_refs_retained':True}
    result['source_native_swing_display_intervals']=display;result['source_native_swing_interval_ledger']=ledgers
    # Existing display schema remains the Scene/viewer branch. An explicit
    # empty CAD override must not fall back to Scene rows.
    result.pop('source_native_swing_cad_display_intervals',None)
    if cad_display!=display:result['source_native_swing_cad_display_intervals']=cad_display
    generated=build_door_assemblies(result);newby={q['opening_id']:q for q in generated}
    result['door_assemblies'].extend(newby[k]for k in sorted(updated))
    result['source_native_swing_binding']={k:binding[k]for k in('schema','source_sha256','pdf_page','view','precision_mm','native_vectors_sha256')}
    result['summary'].update(strict_door_leaves=len(result['doors']),door_opening_groups=len(result['openings']),door_blocks=len(result['door_assemblies']),
        double_door_groups=sum(q['kind']=='double_leaf'for q in result['openings']),quantity_release_allowed=False)
    return result

def display_rows(data):
    updated=set(data.get('source_native_swing_display_intervals',{}))
    return [q for q in data['door_lines']if q.get('opening_id')not in updated]+[
        {'points':q['points'],'opening_id':opening,'role':'native_source_interval','native_references':q['references']}for opening,rows in data.get('source_native_swing_display_intervals',{}).items()for q in rows]

def enrich_from_page(data,page,drawings,title,source_sha256,view=None,*,enabled=False):
    # Title is presentation metadata. A bounded runner explicitly enables the
    # capability for a view; no page/title/ROI rule enters geometric detection.
    if not isinstance(enabled,bool):raise ValueError('native swing capability must be an explicit boolean')
    if not enabled:return data
    scale=data['summary']['mm_per_pdf_point'];binding=binding_from_page(page,drawings,scale,source_sha256,view)
    elements=dd.extract_elements(page,drawings,__import__('pipeline').fitz.Rect(data['summary']['crop_pdf_display_pt']),scale)
    reserved=[(q['source_path'],q['part'])for q in data.get('source_panel_systems',{}).get('suppress_standalone_door_parts',[])]
    proposals,audit=detect(elements,scale,binding,reserved=reserved)
    result=enrich(data,proposals,binding)
    if result is not data:result['source_native_swing_candidates']=audit
    return result
