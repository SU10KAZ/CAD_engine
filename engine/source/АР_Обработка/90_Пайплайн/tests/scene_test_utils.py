"""Complete synthetic fixtures for the real configured Scene interface."""
import copy
import architecture_transfer as at
from shapely.geometry import mapping,Polygon

def scene_for(data):
    keys=('monolith','masonry','insulation','cladding','doors','common_rooms','door_lines','door_assemblies',
          'door_frames','profiles','window_profiles','facade_subsystem_profiles','wall_contours','screens',
          'masonry_underlays_requiring_review','thin_contours','unresolved_hatches','shared','display_shared','facade_review_candidates')
    full={**{key:[] for key in keys},**data}
    for key in ('monolith','masonry','insulation','compound_core','compound_boards'):
        full[key]=[{**row,'geometry':row.get('geometry',mapping(Polygon()))}for row in full.get(key,[])]
    return at.build_transfer_scene(full,{'portals':{'portals':[]}})

def attach_actual(data,prepared):
    from source_profile_connections import runtime as r
    return r.attach_to_data(data,prepared,scene=scene_for(data) if prepared is not None else None)
