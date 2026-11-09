"""Separate rendered-body coverage from native black-ink ownership.

A material HATCH boundary may already display a positive part of an actual
native stroke. It is not admitted to the native ink registry as a fake source.
The full native ownership ledger remains unchanged. Only display/export routing
is split at exact positive representation intersections, with native t retained.
No epsilon, query edge, endpoint extension, source gap filling or snap is used.
"""
from copy import deepcopy
import math
from shapely.geometry import shape,LineString
from shapely.ops import unary_union
from shapely import get_parts
from native_interval_adapter import source_index
from native_interval_ownership import source_parameters

def _lines(g):
    if g.geom_type=='LineString':return [g] if not g.is_empty and g.length>0 else []
    return [line for child in getattr(g,'geoms',[]) for line in _lines(child)]

def apply_render_coverage(candidate,snapshot,strokes):
    index=source_index(strokes);boundaries=snapshot['entities'];visible=[];covered=[]
    def bound(ink,piece):
        row=deepcopy(ink);row['points']=list(piece.coords)
        def updated(ref):
            native=index[ref['source_path'],ref['part']][0]['points'][ref['source_segment']:ref['source_segment']+2]
            ts,error=source_parameters(row['points'],native);value=deepcopy(ref)
            value.update(source_parameter_interval=sorted(ts),source_parameters_at_output_endpoints=ts,maximum_perpendicular_residual=error,
                maximum_endpoint_reconstruction_residual=max(math.dist(p,[native[0][j]+t*(native[1][j]-native[0][j]) for j in (0,1)]) for p,t in zip(row['points'],ts)))
            return value
        row['source_references']=[updated(ref) for ref in ink['source_references']]
        row['parent_native_interval_claims']=deepcopy(ink.get('claims',[]))
        for claim in row.get('claims',[]):claim['references']=[updated(ref) for ref in claim['references']]
        return row
    for ink in candidate.get('display_native_ink',[]):
        source=LineString(ink['points']);hits=[]
        for body in boundaries:
            hit=source.intersection(body['geometry'])
            for piece in _lines(hit):hits.append((body,piece))
        union=unary_union([p for f,p in hits])
        for piece in _lines(source.difference(union)):visible.append(bound(ink,piece))
        for piece in _lines(source.intersection(union)):
            row=bound(ink,piece)
            row.update(render=False,role='render_covered_actual_native_interval',
                representation_cover_fields=sorted({target['layer'] for target,p in hits if p.intersection(piece).length>0}),
                actual_representation_targets=[{**{key:value for key,value in target.items() if key!='geometry'},
                    'covered_interval_points':list(interval.coords),
                    'source_references':bound(ink,interval)['source_references']}
                    for target,hit in hits for interval in _lines(hit.intersection(piece))],
                actual_configured_scene_sha256=snapshot['digest'],
                native_source_interval_owner_retained=deepcopy(ink.get('display_owner')),
                covered_by_legacy_native_owner=False,body_boundary_promoted_to_native_ink=False,
                native_proof_and_ownership_ledger_unchanged=True)
            covered.append(row)
    candidate['display_native_ink']=visible
    candidate['render_covered_native_intervals']=covered
    candidate['native_render_coverage_policy']={
        'native_ink_and_rendered_body_namespaces_separate':True,'exact_positive_representation_overlap_only':True,
        'native_ownership_ledger_changed':False,'source_body_changed':False,'source_or_query_boundary_made_into_black_ink':False}
    return candidate
