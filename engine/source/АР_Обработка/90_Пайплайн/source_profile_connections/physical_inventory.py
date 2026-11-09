"""Candidate native provenance pool. Actual configured Scene decides physical presence.

The contract is bound to full_plan_pass.Scene, ArchitectureScene and door block
export. Filled material/frame/opening/room/portal polygon boundaries are not
native black ink. Thin-contour QA lines are replaced by ArchitectureScene's QA
lines; they are not silently imported from the older full-plan scene contract.
"""
import copy,json
from shapely.geometry import LineString
from native_interval_adapter import _refs

LINE_FIELDS=('wall_contours','window_profiles','facade_subsystem_profiles','screens',
    'display_shared','ground_floor_glazing_profiles','stepped_glazing_profiles')
MATERIAL_HATCH_FIELDS=('masonry','insulation','compound_core')

def physical(row):
    if not isinstance(row,dict) or len(row.get('points',[]))<2:return False
    return any(k in row for k in ('source_path','source_parts','source_references'))

# Ref-form equivalence only; constraint values are not widened or interpreted.
DIRECT_INTERVAL_FIELDS=('native_interval_t','source_parameter_interval',
    'source_parameters_at_output_endpoints','source_subspan')


def source_reference_identity(row):
    references=[]
    # Normalize each declared binding independently through the approved adapter.
    # Calling once on the whole row would discard same-ID bindings with different
    # explicit subspan constraints before this identity check can distinguish them.
    for field in ('source_references','source_parts'):
        for value in row.get(field,[]):
            references.extend(_refs({field:[value]}))
    if 'source_path' in row and 'part' in row:
        direct=_refs({key:row[key] for key in ('source_path','part','source_segment') if key in row})[0]
        direct.update({key:copy.deepcopy(row[key]) for key in DIRECT_INTERVAL_FIELDS if key in row})
        references.append(direct)
    return tuple(sorted({json.dumps(ref,sort_keys=True,separators=(',',':'),allow_nan=False) for ref in references}))


def physical_legacy_inventory(core, *, eligible=None):
    result={};seen={}
    def add(layer,source,path,parent):
        if not physical(source):return
        row=copy.deepcopy(source)
        row.update(physical_parent_reference_path=path,physical_parent_reference=parent,physical_alias_paths=[path],
            owners=list(row.get('owners') or ['legacy:'+path]),inventory_basis='actual ArchitectureScene/cad_export source-line contract')
        # Eligibility is evaluated for every provenance alias before coalescing.
        # A non-rendered alias must never consume an active alias or its owner.
        if eligible is not None and not eligible(layer,row):return
        alias={'logical_layer':layer,'parent_reference_path':path,'parent_reference':copy.deepcopy(parent),
            'owners':copy.deepcopy(row['owners']),
            **{key:copy.deepcopy(row[key]) for key in ('id','role','roles','actual_scene_entities') if key in row},
            'raw_source_binding':{key:copy.deepcopy(value) for key,value in source.items()
                if key.startswith('source_') or key in ('part','native_interval_t')}}
        row['physical_alias_records']=[alias]
        token=(LineString(row['points']).normalize().wkb,source_reference_identity(row))
        if token in seen:
            kept=seen[token]
            kept['physical_alias_paths'].append(path)
            kept['physical_alias_records'].append(alias)
            kept['owners']=sorted(set(kept['owners']+row['owners']))
            # Preserve scalar/list roles and each role/owner association above.
            roles=[]
            for item in kept['physical_alias_records']:
                values=([item['role']] if 'role' in item else [])+list(item.get('roles',[]))
                for value in values:
                    if value not in roles:roles.append(copy.deepcopy(value))
            if roles:kept['roles']=roles
            if 'actual_scene_entities' in row:
                for entity in row['actual_scene_entities']:
                    if entity not in kept['actual_scene_entities']:kept['actual_scene_entities'].append(copy.deepcopy(entity))
            return
        result.setdefault(layer,[]).append(row);seen[token]=row
    for field,fallback in (('door_assemblies','door_lines'),('gate_assemblies','gate_lines'),('closure_assemblies',None)):
        blocks=core.get(field,[])
        if blocks:
            for i,block in enumerate(blocks):
                for j,row in enumerate(block.get('leaf_and_swing_parts',[])):
                    add(field,row,f'{field}/{i}/leaf_and_swing_parts/{j}',{'field':field,'block_index':i,'block_id':block.get('id'),'part_index':j})
        if fallback:
            # Scene renders all native door/gate rows, including rows outside
            # some other assembled block. Exact aliases are deduplicated above.
            for i,row in enumerate(core.get(fallback,[])):add(fallback,row,f'{fallback}/{i}',{'field':fallback,'row':i,'render_target':'scene_native_line'})
    for field in LINE_FIELDS:
        for i,row in enumerate(core.get(field,[])):add(field,row,f'{field}/{i}',{'field':field,'row':i})
    for field in MATERIAL_HATCH_FIELDS:
        for i,body in enumerate(core.get(field,[])):
            for j,row in enumerate(body.get('hatch_lines',[])):
                add(field+'_native_hatch_ink',row,f'{field}/{i}/hatch_lines/{j}',
                    {'field':field,'body_index':i,'body_source_path':body.get('source_path'),'hatch_index':j})
    for field in ('architectural_source_candidates',):
        for i,body in enumerate(core.get(field,[])):
            for j,row in enumerate(body.get('display_native_ink',[])):
                add(field+'_native_ink',row,f'{field}/{i}/display_native_ink/{j}',{'field':field,'candidate_index':i,'ink_index':j})
    # These actual QA scene polylines have no source IDs in the old schema. If
    # one participates, P1-1 must fail source validation rather than silently
    # invent an owner or return duplicate new ink. Unrelated QA rows are skipped.
    unbound=[]
    for i,points in enumerate(core.get('unresolved_hatches',[])):
        if len(points)>=2:unbound.append({'points':copy.deepcopy(points),'owners':[f'legacy:unresolved_hatches/{i}'],
            'physical_parent_reference_path':f'unresolved_hatches/{i}','native_source_binding_required':True})
    if eligible is not None:unbound=[row for row in unbound if eligible('unresolved_hatches_unbound_native_namespace',row)]
    if unbound:result['unresolved_hatches_unbound_native_namespace']=unbound
    return result

def inventory_contract():
    return {'namespace':'candidate native provenance pool; actual Scene alone decides visibility','native_line_fields':list(LINE_FIELDS),
        'material_hatch_fields':list(MATERIAL_HATCH_FIELDS),'assembled_native_parts':['door_assemblies','gate_assemblies','closure_assemblies'],
        'excluded_non_native_ink':['material polygon boundaries','frame_parts filled polygon boundaries','opening void boundaries',
            'room and portal derived boundaries','clip/crop/query boundaries','thin_contours replaced in ArchitectureScene',
            'fields absent from the source provenance schema'],'metadata_flags_are_not_visibility_rules':True,'actual_eligibility_before_alias_coalescing':True,'active_alias_owners_roles_and_provenance_retained':True,'reference_form_identity':'approved adapter extraction with exact source_segment and declared interval constraints; raw bindings retained','unattributed_rendered_QA_line_policy':'fail if selected; never invent source ownership'}
