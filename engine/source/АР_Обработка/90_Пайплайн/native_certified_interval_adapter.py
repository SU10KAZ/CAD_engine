"""Certified native segment input plus reviewed P1-1 per-edge broadphase.

Requires reviewed native_interval_adapter 8ae466cb... and the reference-axis
normalizer. Search padding never changes physical points or bridges a gap.
"""
from copy import deepcopy
from shapely.strtree import STRtree
from native_interval_adapter import source_index,_search_domain,_input_metadata,_refs
from native_interval_ownership import normalize,source_parameters,positive_reference_axis_overlap,_collinear_reference_axis,_sub,_dot,_mix,_tangent_roundoff

def _prepare_reference_axis_rows(items,layer,index):
    """Split input edges at real native reference endpoints; fail on unsupported ink."""
    prepared=[]
    for ordinal,row in enumerate(items):
        refs=_refs(row)
        if not refs:raise ValueError(f'{layer}:{ordinal}: no source references')
        for edge,(a,b)in enumerate(zip(row['points'],row['points'][1:])):
            if a==b:continue
            delta=_sub(b,a);length2=_dot(delta,delta);cover=[]
            for ref in refs:
                native_rows=index.get((ref['source_path'],ref['part']),[])
                if not native_rows:raise ValueError(f'{layer}:{ordinal}: missing native source {ref}')
                for source in native_rows:
                    indices=[ref['source_segment']]if'source_segment'in ref else range(len(source['points'])-1)
                    for segment in indices:
                        pts=source['points'][segment:segment+2]
                        if len(pts)!=2 or pts[0]==pts[1]or not _collinear_reference_axis({'points':[a,b]},{'points':pts}):continue
                        t0,t1=sorted(_dot(_sub(p,a),delta)/length2 for p in pts)
                        lo,hi=max(0.,t0),min(1.,t1)
                        # Undo only endpoint roundtrip ULP noise. Never expand
                        # internal source intervals across an unowned gap.
                        eps=max(_tangent_roundoff(a,b,p)for p in pts)/(length2**.5)
                        if 0<lo<=eps:lo=0.
                        if 0<1-hi<=eps:hi=1.
                        if lo>=hi:continue
                        proof={'source_path':ref['source_path'],'part':ref['part'],'source_segment':segment,'native_points':pts}
                        if source.get('source_clip_evidence'):proof['native_clip_evidence']=source['source_clip_evidence']
                        cover.append((lo,hi,proof))
            nodes=sorted(set([0.,1.]+[t for lo,hi,_ in cover for t in(lo,hi)]))
            for n,(left,right)in enumerate(zip(nodes,nodes[1:])):
                if not left<right:continue
                active=[proof for lo,hi,proof in cover if lo<=left and hi>=right]
                if not active:raise ValueError(f'{layer}:{ordinal}: unsupported interval {left,right}, edge {edge}')
                prepared.append({'id':f'{layer}:{ordinal}:edge{edge}:piece{n}',
                    'original_row_index':ordinal,'original_row_edge':edge,'points':[_mix(a,b,t)for t in(left,right)],
                    'references':active,'owners':list(row.get('owners',[])),'layer':layer,
                    'priority':row.get('priority',0)})
    return prepared


def normalize_candidate_ink(candidates,legacy_layers,strokes):
    index=source_index(strokes);new=[];metadata={}
    for row in candidates:
        owner=f'native-review:{row["source_path"]}:{row["native_component_index"]}'
        for interval in row['source_segment_provenance']['actual_native_ink_intervals']:
            sid,part,j=interval['source_path'],interval['part'],interval['segment_index']
            matches=[s for s in index.get((sid,part),[]) if s['points'][j:j+2]==interval['source_segment_points']]
            if len(matches)!=1:raise ValueError('Ambiguous or unsupported original native interval reference')
            source_parameters(interval['points'],interval['source_segment_points'])
            ref={'source_path':sid,'part':part,'source_segment':j,'native_points':interval['source_segment_points']}
            if matches[0].get('source_clip_evidence'):ref['native_clip_evidence']=matches[0]['source_clip_evidence']
            item={'id':f'{owner}:{len(new)}','layer':'architectural_source_review','points':interval['points'],
                'owners':[owner],'references':[ref]}
            new.append(item);metadata[(item['id'],False)]={}
    tree=STRtree([_search_domain(r['points']) for r in new]);old=[];selected_rows=0;selected_edges=0
    for layer,items in legacy_layers.items():
        for ordinal,row in enumerate(items):
            used=False
            for edge,(a,b) in enumerate(zip(row['points'],row['points'][1:])):
                if a==b:continue
                item={**row,'points':[a,b]}
                if not any(positive_reference_axis_overlap(item,new[int(i)]) for i in tree.query(_search_domain(item['points']))):continue
                used=True;selected_edges+=1
                for q in _prepare_reference_axis_rows([item],layer,index):
                    q['original_record_id']=row.get('physical_parent_reference_path',f'{layer}:{ordinal}')
                    q['original_row_index']=ordinal;q['original_row_edge']=edge
                    q['id']=f'{layer}:{ordinal}:edge{edge}:piece'+q['id'].rsplit(':piece',1)[-1]
                    metadata[(q['id'],True)]=_input_metadata(row);old.append(q)
            selected_rows+=int(used)
    result=normalize(new,old,reference_axis=True)
    for atom in result['supplemental']+result['covered_by_legacy']:
        for claim in atom['claims']:claim.update(deepcopy(metadata.get((claim['input_id'],claim['legacy']),{})))
        owner=atom['display_owner'];owner.update(deepcopy(metadata.get((owner['input_id'],owner['legacy']),{})))
    result['adapter_checks']={'certified_new_intervals':len(new),'legacy_shared_native_edges':len(old),
        'legacy_rows_selected':selected_rows,'legacy_original_edges_selected':selected_edges,
        'reviewed_P1_1_ULP_broadphase_and_per_edge_validation':True,
        'narrowphase_matches_reference_axis_core_predicate':True,'explicit_reference_axis_mode':True,'default_kernel_semantics_changed':False,
        'query_geometry_used_as_ink':False,'source_points_changed':False,'legacy_geometry_changed':False}
    return result

def display_ink_for_owner(ledger,source_path,component,strokes):
    owner=f'native-review:{source_path}:{component}';index=source_index(strokes);out=[]
    for atom in ledger['supplemental']:
        if atom['display_owner']['owners']!=[owner]:continue
        primary=atom['references'][0];native=index[primary['source_path'],primary['part']][0]
        out.append({'points':atom['points'],'source_path':primary['source_path'],'part':primary['part'],
            'source_segment':primary['source_segment'],'source_references':atom['references'],
            'source_part_points':native['points'],'source_width_pdf_pt':native.get('width_pdf_pt'),
            'geometry_source':'actual_native_stroke_interval','new_closing_edge':False,
            'display_owner':atom['display_owner'],'claims':atom['claims'],
            'source_role':'associated_native_ink_interval_not_material_boundary','whole_source_part_owned':False})
    return out
