"""Local facade profiles and entrances with native geometry provenance."""
from collections import Counter
from shapely.geometry import shape,LineString
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts
from shapely.affinity import scale as scaling
from local_source_glazing import detect
from glazing_context import classify
from recognition_progress import report
from verify_dwg import canonical_line

def enrich(data,strokes):
    scale=data['summary']['mm_per_pdf_point']
    material=unary_union([shape(r['geometry'])for key in('monolith','masonry','insulation','compound_boards','compound_core')for r in data.get(key,[])])
    material=scaling(material,xfact=scale,yfact=scale,origin=(0,0))
    excluded=[r['source']for q in data['doors']for r in q['components']]
    report('Локальные профили остекления',0,len(strokes))
    candidates=detect(strokes,material,scale,excluded)
    glazing,entrances=classify(data,candidates)
    existing=[LineString(q['points'])for q in data.get('window_profiles',[])];tree=STRtree(existing)
    physical={};eps=.000001
    for index,g in enumerate(glazing,1):
        report('Привязка остекления к фасаду',index,len(glazing))
        if g['facade_context']!='facade_two_sided':continue
        for part in g['parts']:
            line=LineString(part['points']);hits=tree.query(line,predicate='dwithin',distance=eps)
            if len(hits):line=line.difference(unary_union([existing[int(i)]for i in hits]).buffer(eps))
            for piece in get_parts(line):
                if piece.geom_type!='LineString'or piece.length*scale<.5:continue
                key=canonical_line([(x*scale,y*scale)for x,y in piece.coords])
                row=physical.setdefault(key,{**part,'points':list(piece.coords),'owners':[]})
                row['owners'].append(g['id'])
    data.update(ground_floor_glazing_assemblies=glazing,ground_floor_glazing_profiles=list(physical.values()),
        entrance_review_candidates=entrances)
    counts=dict(Counter(q['facade_context']for q in glazing))
    data['summary'].update(local_glazing_context_counts=counts,entrance_door_candidates=len(entrances),
        additional_source_glazing_profile_parts=len(physical),glazing_height_or_product_system_confirmed=False)
    return data


def enrich_stepped(data,strokes=None):
    """Expose independently supported source sections on every floor.

    Topology and a product/material designation remain separate from the native
    geometry evidence. Existing accepted profiles keep their classification.
    """
    from source_system_integration import source_keys_from_rows
    excluded=source_keys_from_rows(q for key in('facade_subsystem_profiles','screens')for q in data.get(key,[]))
    physical={};scale=data['summary']['mm_per_pdf_point']
    for index,bay in enumerate(data.get('source_stepped_glazing',{}).get('bays',[]),1):
        bay['id']=f'SOURCE_PROFILE_BAY_{index:03}'
        if bay['status']!='source_framed_glazing_candidate_requires_review':continue
        if any(tuple(k)in excluded for contour in bay['support_contour_sources']for k in contour):continue
        for part in bay['parts']:
            if(part['source_path'],part['part'])in excluded:continue
            # Only exact duplicate rows are coalesced here. Native interval
            # ownership below handles partial coincidences without rounding.
            key=tuple(sorted(tuple(p)for p in part['points']))
            row=physical.setdefault(key,{**part,'owners':[],'source_references':[],'system':'stepped_source_profile_candidate'})
            row['owners'].append(bay['id']);row['source_references'].append({k:part[k]for k in('source_path','part','source_segment')})
    candidates=list(physical.values())
    if candidates:
        if strokes is None:raise ValueError('Fresh native strokes are required for physical profile interval ownership')
        from native_interval_adapter import normalize_view
        ledger=normalize_view(candidates,{key:data.get(key,[])for key in(
            'window_profiles','ground_floor_glazing_profiles','facade_subsystem_profiles','screens','shared')},strokes)
        if ledger['legacy_conflicts']:raise RuntimeError('Ambiguous existing physical profile ownership')
        profiles=[]
        for atom in ledger['supplemental']:
            references=atom['references'];primary=references[0]
            profiles.append({'points':atom['points'],'source_path':primary['source_path'],'part':primary['part'],
                'source_segment':primary['source_segment'],'source_references':references,
                'owners':atom['owners'],'display_owner':atom['display_owner'],
                'system':'stepped_source_profile_candidate','geometry_method':'native_source_subinterval_with_unique_physical_owner',
                'native_ink_only':True,'invented_closing_edges':False})
    else:
        profiles=[];ledger={'supplemental':[],'covered_by_legacy':[],'legacy_conflicts':[],
            'checks':{'input_rows':0,'invented_geometry':False,'legacy_geometry_rewritten':False}}
    data['stepped_glazing_profiles']=profiles
    data['stepped_glazing_interval_ownership']=ledger
    data['summary']['stepped_source_profile_parts']=len(profiles)
    data['summary']['stepped_source_profile_units_confirmed']=False
    return data
