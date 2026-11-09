"""Schema adapter for source intervals, independent of pages/source IDs."""
from collections import defaultdict
from copy import deepcopy
from shapely.geometry import LineString,box
from shapely.strtree import STRtree
from native_interval_ownership import _collinear,_sub,_dot,_mix,_tangent_roundoff,_roundoff,normalize

def source_index(strokes):
    result=defaultdict(list)
    for row in strokes:result[(row['source_path'],row['part'])].append(row)
    return result

def _refs(row):
    refs=[]
    for q in row.get('source_references',[]):refs.append(q)
    if 'source_path'in row and 'part'in row:
        refs.append({k:row[k]for k in('source_path','part','source_segment')if k in row})
    for q in row.get('source_parts',[]):
        refs.append(q if isinstance(q,dict)else{'source_path':q[0],'part':q[1]})
    seen=set();out=[]
    for ref in refs:
        key=(ref['source_path'],ref['part'],ref.get('source_segment'))
        if key not in seen:seen.add(key);out.append(ref)
    return out

def prepare_rows(items,layer,index):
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
                        if len(pts)!=2 or pts[0]==pts[1]or not _collinear({'points':[a,b]},{'points':pts}):continue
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

def _search_domain(points):
    """ULP padding is for candidate search only, never returned as source ink."""
    bounds=LineString(points).bounds;eps=_roundoff(points)
    return box(bounds[0]-eps,bounds[1]-eps,bounds[2]+eps,bounds[3]+eps)


def _positive_collinear_overlap(first,second):
    # Match the core's coordinate-first anchor ordering and collinearity policy.
    anchor,other=sorted((first,second),key=lambda row:tuple(sorted(map(tuple,row['points']))))
    if not _collinear(anchor,other):return False
    a,b=anchor['points'];v=_sub(b,a);length=_dot(v,v)**.5
    u=(v[0]/length,v[1]/length)
    intervals=[sorted(_dot(_sub(p,a),u)for p in row['points'])for row in(anchor,other)]
    # Strictly positive overlap: no epsilon expansion of a real gap or endpoint.
    return max(q[0]for q in intervals)<min(q[1]for q in intervals)


def _input_metadata(row):
    return {key:deepcopy(row[source])for key,source in(
        ('input_record_id','id'),('input_role','role'),('input_roles','roles'))if source in row}


def normalize_view(supplemental,legacy_layers,strokes, *, supplemental_layer='stepped_glazing_profiles'):
    """Pure adapter: no data or legacy geometry is rewritten.

    Process only legacy edges sharing positive-length ink with supplemental
    input. Noncollinear crossings and unrelated legacy curves stay untouched.
    Returns native supplemental atoms + legacy-owned interval annotations.
    """
    index=source_index(strokes);new=prepare_rows(supplemental,supplemental_layer,index)
    tree=STRtree([_search_domain(r['points'])for r in new]);old=[]
    metadata={(q['id'],False):_input_metadata(supplemental[q['original_row_index']])for q in new}
    selected_rows=0;selected_edges=0
    for layer,items in legacy_layers.items():
        for ordinal,row in enumerate(items):
            used=False
            for edge,(a,b)in enumerate(zip(row['points'],row['points'][1:])):
                if a==b:continue
                item={**row,'points':[a,b]}
                if not any(_positive_collinear_overlap(item,new[int(i)])for i in tree.query(_search_domain(item['points']))):continue
                selected_edges+=1;used=True
                # Validate only this participating edge. Unsupported selected
                # ink still fails; unrelated edges are never passed to prepare_rows.
                for q in prepare_rows([item],layer,index):
                    q['original_record_id']=f'{layer}:{ordinal}'
                    q['original_row_index']=ordinal;q['original_row_edge']=edge
                    q['id']=f'{layer}:{ordinal}:edge{edge}:piece'+q['id'].rsplit(':piece',1)[-1]
                    metadata[(q['id'],True)]=_input_metadata(row);old.append(q)
            selected_rows+=int(used)
    result=normalize(new,old)
    for atom in result['supplemental']+result['covered_by_legacy']:
        for claim in atom['claims']:claim.update(deepcopy(metadata.get((claim['input_id'],claim['legacy']),{})))
        owner=atom['display_owner'];owner.update(deepcopy(metadata.get((owner['input_id'],owner['legacy']),{})))
    result['adapter_checks']={'supplemental_rows':len(supplemental),'prepared_new_native_edges':len(new),
        'legacy_native_edges_sharing_ink':len(old),'native_source_inventory_keys':len(index),
        'legacy_rows_selected':selected_rows,'legacy_original_edges_selected':selected_edges,
        'ULP_padding_used_only_for_search':True,
        'legacy_geometry_changed':False,'data_input_mutated':False}
    return result
