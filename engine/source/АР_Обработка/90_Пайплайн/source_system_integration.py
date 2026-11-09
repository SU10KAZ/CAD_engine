"""Reconcile source-only supplements by actual source membership, never an ROI."""
from __future__ import annotations
import copy
from shapely.geometry import LineString,shape
from shapely.affinity import scale as scaling


def source_keys_from_rows(rows):
    """Read native part provenance on direct and consolidated physical rows."""
    keys=set()
    for row in rows:
        if 'source_path'in row and 'part'in row:
            keys.add((row['source_path'],row['part']))
        for reference in row.get('source_parts',[]):
            if isinstance(reference,dict):
                keys.add((reference['source_path'],reference['part']))
            else:
                keys.add(tuple(reference[:2]))
        for reference in row.get('source_references',[]):
            keys.add((reference['source_path'],reference['part']))
    return keys


def component_keys(door):
    return {tuple(c['source'])for c in door['components']}


def reconcile_doors(existing,proposals,panel_parts=()):
    suppressed=set(map(tuple,panel_parts));kept=[];changes=[]
    for old in existing:
        if component_keys(old)&suppressed:
            changes.append({'action':'nested_in_source_panel_system','old_leaf_id':old['id'],
                'arc_source':old['arc_source'],'source_parts':sorted(component_keys(old)&suppressed)})
        else:kept.append(old)
    # An accepted explicit pair is atomic. Its ordinary partner may already
    # exist; replace that representation before adding its small companion.
    groups={}
    for row in proposals:
        sources={tuple(k)for k in row.get('arc_sources',[row['arc_source']])}
        partners={tuple(k)for k in row.get('partner_arc_sources',[])}
        key=tuple(sorted(sources|partners))
        groups.setdefault(key,[]).append(row)
    for _,rows in groups.items():
        if any(r.get('partner_arc_sources')for r in rows)and len(rows)!=2:
            raise RuntimeError('Source pair proposal is incomplete')
        keys=set().union(*(component_keys(r)for r in rows))
        arcs={tuple(k)for r in rows for k in r.get('arc_sources',[r['arc_source']])}
        matches=[q for q in kept if tuple(q['arc_source'])in arcs]
        foreign=[q for q in kept if q not in matches and component_keys(q)&keys]
        if foreign:
            changes.append({'action':'rejected_foreign_source_ownership','arc_sources':sorted(arcs)});continue
        # Keep a successful complete legacy leaf unless this proposal adds a
        # real source chain/pair. The single-line fallback may be corrected by
        # a fully supported real closed leaf and independent source profiles.
        if len(rows)==1 and matches and all(q.get('leaf_geometry',{}).get('method')!='single_source_radial_line_and_two_host_contacts'
                and len(rows[0].get('arc_sources',[]))==1
                and set(map(tuple,q.get('leaf_sources',[q['leaf_source']])))==set(map(tuple,rows[0]['leaf_sources']))for q in matches):
            continue
        index=min((kept.index(q)for q in matches),default=len(kept))
        kept=[q for q in kept if q not in matches]
        kept[index:index]=copy.deepcopy(rows)
        changes.append({'action':'replace_source_representation'if matches else'add_source_proved_leaf',
            'old_leaf_ids':[q['id']for q in matches],'arc_sources':sorted(arcs),
            'new_leaf_sources':[q['leaf_sources']for q in rows]})
    claimed=[]
    for index,row in enumerate(kept,1):
        row['id']=f'DOOR_LEAF_{index:03}';claimed.extend(component_keys(row))
    if len(claimed)!=len(set(claimed)):raise RuntimeError('Door source part has more than one owner')
    if set(claimed)&suppressed:raise RuntimeError('Embedded wicket exported as a standalone door')
    return kept,changes


def panel_assemblies(result,scale,calibration):
    """One source closure BLOCK; context is referenced, not guessed as a frame."""
    assemblies=[];registry=result.get('source_parts',[])
    for system in result.get('systems',[]):
        sid=system['id'];direct=[]
        for row in registry:
            roles=row['evidence_references'].get(sid,[])
            if not any(r.startswith(('parent_panel','embedded_wicket'))for r in roles):continue
            if row['owner']!=sid:raise RuntimeError('Direct source panel part has a foreign owner')
            direct.append({'points':row['points_original_units'],'source_path':row['source_path'],'part':row['part'],
                'role':'+'.join(roles),'owner':sid,'synthetic_geometry':False})
        parent=[row for row in direct if'parent_panel_source'in row['role']]
        if not parent:raise RuntimeError('Closure system has no original parent source')
        # Axis is only an insertion anchor; it is never an opening boundary.
        first=parent[0]['points'][0];last=parent[0]['points'][1]
        assemblies.append({'id':sid,'opening_id':sid+'_OPENING_UNKNOWN','kind':'source_closure_type_unknown',
            'axis_pdf':[first,last],'axis_role':'cad_insertion_anchor_only',
            'leaf_ids':[],'parent_panel_leaf_count_status':'unknown',
            'embedded_pedestrian_leaf_count':len(system['embedded_wickets']),
            'quantity_unit':'source_closure_system_candidate','quantity':1,'quantity_release_allowed':False,
            'frame_is_separate_quantity':False,'opening_is_separate_quantity':False,
            'frame_parts':[],'leaf_and_swing_parts':direct,
            'opening':{'role':'opening_void','geometry':None,'jamb_faces':[],'material':None,
                'status':'partial_source_panel_context_construction_opening_unknown','separate_quantity':False},
            'sizes':{'frame_outer_width_mm_measured':None,'rough_opening_width_mm_measured':None,
                'wall_depth_at_opening_mm':None,'frame_aperture_width_mm_measured':None,
                'nominal_width_mm':None,'clear_passage_width_mm':None,'height_mm':None},
            'source_system_evidence':system,'context_source_references':[{'source_path':q['source_path'],'part':q['part'],
                'owner':q['owner'],'roles':q['evidence_references'][sid]}for q in registry if sid in q['evidence_references']
                and not any(r.startswith(('parent_panel','embedded_wicket'))for r in q['evidence_references'][sid])],
            'calibration_status':calibration,'status':'source_closure_type_unknown_requires_review'})
    return assemblies


def source_axis_frame(opening,members,scale):
    evidence=next((q['axis_evidence']for q in members if q.get('axis_evidence',{}).get('axis_mm')),None)
    if evidence is None:return None
    axis=evidence.get('hinge_to_hinge_axis_mm',evidence['axis_mm'])if len(members)==2 else evidence['axis_mm']
    jambs=[]
    for jamb in evidence['jambs']:
        g=scaling(shape(jamb['geometry_mm_y_down']),xfact=1/scale,yfact=1/scale,origin=(0,0))
        from shapely.geometry import mapping
        jambs.append({**{k:v for k,v in jamb.items()if k!='geometry_mm_y_down'},'geometry':mapping(g)})
    return {'opening_id':opening['id'],'kind':opening['kind'],'leaf_ids':opening['leaf_ids'],
        'axis_pdf':[[x/scale,-y/scale]for x,y in axis],'jambs':jambs,
        'axis_evidence':evidence,'source_closed_axis_evidence':True,
        'status':'two_pdf_jamb_profiles','engineer_approved':False}
