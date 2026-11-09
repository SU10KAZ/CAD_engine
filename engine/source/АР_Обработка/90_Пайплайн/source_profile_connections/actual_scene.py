"""Read the configured Scene actually supplied to export; never infer display from fields."""
import hashlib,json,copy
from .physical_inventory import physical_legacy_inventory

STYLE_LAYER = {
 'window_profiles':'profiles','wall_contours':'walls','screens':'screens',
 'facade_subsystem_profiles':'subsystem','display_shared':'qa',
 'door_assemblies':'doors','door_lines':'doors','gate_assemblies':'gates','gate_lines':'gates',
 'closure_assemblies':'closures','masonry_native_hatch_ink':'masonry',
 'insulation_native_hatch_ink':'insulation','compound_core_native_hatch_ink':'frame_zone',
 'ground_floor_glazing_profiles':'qa_glazing','stepped_glazing_profiles':'qa_glazing',
 'unresolved_hatches_unbound_native_namespace':'qa',
 'architectural_source_candidates_native_ink':'architectural_source_candidates',
}


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def capture(scene):
    import full_plan_pass as fp
    excluded='qa_profile_connections'
    active={key:value for key,value in fp.STYLES.items() if key in scene.layers and key!=excluded}
    entities=[];fingerprint=[]
    for key in sorted(active):
        layer=scene.layers[key]
        for kind,geometries in [('line',layer['lines']),('polygon',layer['polygons'])]:
            for index,geometry in enumerate(geometries):
                token={'layer':key,'kind':kind,'index':index,'geometry_sha256':_sha(geometry.wkb)}
                fingerprint.append(token)
                rendered=geometry if kind=='line' else geometry.boundary
                if not rendered.is_empty and rendered.length>0:
                    entities.append({**token,'geometry':rendered})
    digest=_sha(json.dumps({'styles':active,'entities':fingerprint},sort_keys=True,separators=(',',':')).encode())
    return {'digest':digest,'entities':entities,'active_layers':sorted(active),
            'entity_inventory':fingerprint,'scene':scene}


def native_inventory(data,snapshot):
    from shapely.geometry import LineString
    line_targets={}
    for entity in snapshot['entities']:
        if entity['kind']!='line':continue
        line_targets.setdefault(entity['layer'],{}).setdefault(entity['geometry'].normalize().wkb,[]).append({k:v for k,v in entity.items() if k!='geometry'})
    def eligible(logical,row):
        targets=line_targets.get(STYLE_LAYER.get(logical),{})
        hits=targets.get(LineString(row['points']).normalize().wkb)
        if not hits:return False
        row['actual_scene_entities']=copy.deepcopy(hits)
        row['inventory_basis']='exact membership in actual configured Scene line inventory'
        return True
    # Test every original alias against the actual configured Scene first.
    # Only active aliases may then coalesce and contribute native ownership.
    return physical_legacy_inventory(data,eligible=eligible)
