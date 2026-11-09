"""Record rendered-body correspondence without changing native ink.

A colored body outline is a different representation namespace. Exact positive
coincidence is annotated, not made an old native owner. Native geometry, native
interval ledger, display/export ink and all real gaps remain unchanged.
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

def rendered_body_boundaries(core):
    # This is the actual union-per-material Scene polygon contract. It is a
    # representation namespace, not a fabricated native black-stroke reference.
    rows=[]
    for field in ('monolith','masonry','insulation','compound_boards','compound_core','plaster'):
        union=unary_union([shape(r['geometry']) for r in core.get(field,[]) if r.get('geometry')])
        if not union.is_empty:rows.append({'field':field,'geometry':union.boundary})
    return rows

def annotate_render_correspondence(candidate,core,strokes):
    boundaries=rendered_body_boundaries(core);annotations=[]
    for ink in candidate.get('display_native_ink',[]):
        source=LineString(ink['points'])
        for body in boundaries:
            for piece in _lines(source.intersection(body['geometry'])):
                annotations.append({'source_path':ink['source_path'],'part':ink['part'],
                    'actual_native_interval_points':list(piece.coords),'overlap_pdf_pt':piece.length,
                    'rendered_body_field':body['field'],'role':'body_render_correspondence_only',
                    'native_old_owner_claimed':False,'new_native_ink_removed_or_trimmed':False,
                    'native_coordinates_changed':False})
    candidate['rendered_body_correspondences']=annotations
    candidate['native_render_correspondence_policy']={'native_black_ink_and_rendered_body_namespaces_separate':True,
        'no_subtraction_due_to_colored_body_outline':True,'old_native_owner_requires_actual_source_proof':True}
    return candidate
