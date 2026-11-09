"""Native line inputs of configured ArchitectureScene and transfer cad_export.

Scene keeps loose door/gate rows even when CAD exports assembly blocks.
Flags are honored only where the renderer reads them. Derived polygon
boundaries and viewer-only source evidence are excluded.
"""
import copy,json
from shapely.geometry import LineString

LINE_FIELDS=('wall_contours','window_profiles','facade_subsystem_profiles','screens',
    'display_shared','ground_floor_glazing_profiles','stepped_glazing_profiles')
MATERIAL_HATCH_FIELDS=('masonry','insulation','compound_core')
SCENE_LAYERS={'wall_contours':'walls','window_profiles':'profiles',
    'facade_subsystem_profiles':'subsystem','screens':'screens','display_shared':'qa',
    'ground_floor_glazing_profiles':'qa_glazing','stepped_glazing_profiles':'qa_glazing'}

def physical(row, *, minimum_length=1e-8):
    """Actual eligibility, independent of source binding and unused flags."""
    if not isinstance(row,dict) or len(row.get('points',[]))<2:return False
    line=LineString(row['points'])
    return not line.is_empty and line.length>minimum_length

def physical_legacy_inventory(core):
    result={};seen={}
    def add(layer,source,path,parent,targets,minimum_length=1e-8,emitted_points=None):
        row=copy.deepcopy(source)
        if emitted_points is not None:row['points']=copy.deepcopy(emitted_points)
        if not physical(row,minimum_length=minimum_length):return
        if 'references'in row and not any(k in row for k in('source_path','source_parts','source_references')):
            row['source_references']=copy.deepcopy(row['references'])
        refs={k:row[k]for k in('source_path','part','source_parts','source_references')if k in row}
        claim={'layer':layer,'physical_parent_reference_path':path,
            'physical_parent_reference':copy.deepcopy(parent),
            'owners':list(source.get('owners')or['legacy:'+path]),'physical_render_targets':list(targets)}
        if emitted_points is not None:claim['physical_emitted_points']=copy.deepcopy(emitted_points)
        token=(LineString(row['points']).normalize().wkb,json.dumps(refs,sort_keys=True))
        if token in seen:
            existing=next((q for q in seen[token]['physical_alias_contexts']if q['physical_parent_reference_path']==path),None)
            if existing is not None:
                existing['physical_render_targets']=sorted(set(existing['physical_render_targets'])|set(targets));return
            seen[token]['physical_alias_paths'].append(path)
            seen[token]['physical_alias_contexts'].append(claim);return
        row.update({k:v for k,v in claim.items()if k!='layer'})
        row.update(physical_alias_paths=[path],physical_alias_contexts=[claim],
            inventory_basis='configured ArchitectureScene + transfer cad_export native line branches',
            native_source_binding_required=not bool(refs))
        result.setdefault(layer,[]).append(row);seen[token]=row
    display=core.get('source_native_swing_display_intervals',{})
    updated=set(display)
    # Scene line selection is independent of the CAD assembly selection below.
    for field in('door_lines','gate_lines'):
        for i,row in enumerate(core.get(field,[])):
            if field=='door_lines'and row.get('opening_id')in updated:continue
            add(field,row,f'{field}/{i}',{'field':field,'row':i},['scene'])
    for opening,rows in display.items():
        for i,row in enumerate(rows):
            add('door_native_display',row,f'source_native_swing_display_intervals/{opening}/{i}',
                {'field':'source_native_swing_display_intervals','opening_id':opening,'row':i},['scene'],0.)
    for field in('door_assemblies','gate_assemblies','closure_assemblies'):
        for i,block in enumerate(core.get(field,[])):
            cad_parts=('native_source_cad_display_intervals'if'native_source_cad_display_intervals'in block else'native_source_display_intervals')if block.get('native_source_reference_only')else'leaf_and_swing_parts'
            for j,row in enumerate(block.get(cad_parts,[])):
                add(field,row,f'{field}/{i}/{cad_parts}/{j}',
                    {'field':field,'block_index':i,'block_id':block.get('id'),'part_index':j,'parts_field':cad_parts},['cad'],0.,
                    row['points'][:2]if block.get('native_source_reference_only')else None)
            # Scene.closures still reads leaf parts in a native-only CAD block.
            if field=='closure_assemblies':
                for j,row in enumerate(block.get('leaf_and_swing_parts',[])):
                    add(field,row,f'{field}/{i}/leaf_and_swing_parts/{j}',
                        {'field':field,'block_index':i,'block_id':block.get('id'),'part_index':j,'parts_field':'leaf_and_swing_parts'},['scene'])
    for field in LINE_FIELDS:
        for i,row in enumerate(core.get(field,[])):
            add(field,row,f'{field}/{i}',{'field':field,'row':i},['scene','cad'])
    for field in MATERIAL_HATCH_FIELDS:
        for i,body in enumerate(core.get(field,[])):
            for j,row in enumerate(body.get('hatch_lines',[])):
                add(field+'_native_hatch_ink',row,f'{field}/{i}/hatch_lines/{j}',
                    {'field':field,'body_index':i,'body_source_path':body.get('source_path'),'hatch_index':j},['scene','cad'])
    for i,points in enumerate(core.get('unresolved_hatches',[])):
        add('unresolved_hatches_unbound_native_namespace',{'points':points},f'unresolved_hatches/{i}',
            {'field':'unresolved_hatches','row':i},['scene','cad'])
    return result

def inventory_contract():
    return {'scene':'ArchitectureScene + configure_transfer_styles + transfer qa_glazing assignment',
        'cad':'architecture_transfer.cad_export: doors/gates/closures always use assembly blocks',
        'native_line_fields':list(LINE_FIELDS),'material_hatch_fields':list(MATERIAL_HATCH_FIELDS),
        'scene_layers':SCENE_LAYERS,
        'assembled_native_parts':['door_assemblies','gate_assemblies','closure_assemblies'],
        'scene_minimum_length_exclusive':1e-8,'native_door_display_and_CAD_block_minimum_exclusive':0.,
        'flags':'render/physical_export_allowed/role and body render do not filter these renderer branches',
        'aliases':'deduplicated geometry/source with per-path parent/owner/target contexts',
        'excluded_non_native_ink':['material polygon boundaries','frame_parts filled polygon boundaries','opening void boundaries',
            'room and portal derived boundaries','clip/crop/query boundaries','thin_contours replaced in ArchitectureScene',
            'architectural_source_candidates viewer-only evidence'],
        'unattributed_rendered_line_policy':'retain; selected edges fail canonical prepare_rows; unrelated edges ignored'}
