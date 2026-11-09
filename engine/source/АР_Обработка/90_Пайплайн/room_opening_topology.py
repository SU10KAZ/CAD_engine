"""Refine unresolved public rooms with source-supported opening voids.

Previously separate, checked rooms are preserved. Areas only validate the unique
source-derived cell; no offset, room position or missing wall is fitted to area.
"""
import copy
import numpy as np
from shapely.geometry import Point,box,shape
from architectural_geometry import room_domains,mm_geometry
from room_schedule import validate_repeated_labels


def checked(room):
    area=room.get('topology_area_m2');scheduled=room.get('scheduled_area_m2')
    return bool(room.get('geometry')and room.get('topology_status')in('single_public_room_cell','source_supported_room_cell_requires_review')
        and area is not None and scheduled and abs(area/scheduled-1)<=.15)


def refine(data,context,portals):
    unresolved=[r for r in data['common_rooms']if not checked(r)]
    if not unresolved:return []
    scale=context.scale;crop=data['summary']['crop_pdf_display_pt']
    candidates=copy.deepcopy(data['common_rooms'])
    source_spans=[q for q in context.spans if box(*crop).covers(Point(q['origin']))]
    working={**data,'_plan_spans':source_spans}
    room_domains(working,candidates,data['door_frames'],scale,crop,context,include_finishes=False,
        use_source_opening_voids=True,extra_source_barriers=[q['geometry']for q in portals],area_gated_subdivision=False)
    validate_repeated_labels(candidates)
    by={r['id']:r for r in candidates};preserved=[r for r in data['common_rooms']if checked(r)];result=[]
    for old in unresolved:
        new=by[old['id']];g=shape(new['geometry'])if new.get('geometry')else None
        if g is None:continue
        overlaps=[r['id']for r in preserved if g.intersection(shape(r['geometry'])).area*scale*scale>.5]
        related=[q['opening_id']for q in data['door_frames']if q.get('opening',{}).get('geometry')
            and g.distance(shape(q['opening']['geometry']))*scale<=1]
        passed=checked(new)and not overlaps and bool(related)
        evidence={'room_id':old['id'],'geometry':new['geometry'],'topology_status':new.get('topology_status'),
            'topology_area_m2':new.get('topology_area_m2'),'scheduled_area_m2':old.get('scheduled_area_m2'),
            'source_opening_ids':related,'preserved_room_overlaps':overlaps,
            'area_was_used_to_generate_or_choose_boundary':False,'source_geometry_checks_passed':passed,
            'engineer_approved':False,'quantity_release_allowed':False}
        result.append(evidence)
        if passed:
            old.update(geometry=new['geometry'],topology_status='source_supported_room_cell_requires_review',
                topology_area_m2=new['topology_area_m2'],cell_label_ids=new.get('cell_label_ids',[]),
                topology_method='source_opening_voids_frame_profiles_and_verified_portals',
                source_geometry_checks_passed=True,engineer_approved=False,topology_evidence=evidence)
    return result
