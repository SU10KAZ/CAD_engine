"""PDF-supported door jambs and common-space finish surface continuity.

Surface paths have no assumed finish material/thickness. Inferred returns are
review candidates, not replacements for observed plaster polygons.
Coordinates inside calculations are millimetres, y down; stored geometry is PDF.
"""
from __future__ import annotations
import re
import numpy as np
import pipeline as p
from shapely.geometry import Point,LineString,Polygon,box,shape,mapping
from shapely.affinity import scale as scale_shape
from shapely.ops import unary_union,polygonize,nearest_points,substring
from shapely.strtree import STRtree
from pdf_finish_engine import PDFContext
from door_openings import opening_components,near_frame_target,beyond_frame_length,across_opening_length,clip_finish_surfaces


from architectural_geometry import (mm_geometry,pdf_geometry,extract_common_rooms,
    opening_axes,frame_at,detect_frames,room_domains)


def boundary_route(poly,start,finish):
    """Shortest path ALONG one host ring, preserving corners and reveals."""
    candidates=[]
    for ring in [poly.exterior,*poly.interiors]:
        line=LineString(ring.coords)
        if line.distance(start)>1 or line.distance(finish)>1:continue
        a,b=sorted((line.project(start),line.project(finish)))
        direct=substring(line,a,b)
        wrap=LineString([*substring(line,b,line.length).coords,*list(substring(line,0,a).coords)[1:]])
        candidates.append(min((direct,wrap),key=lambda q:q.length))
    if not candidates:return None
    route=min(candidates,key=lambda q:q.length)
    if Point(route.coords[0]).distance(start)>Point(route.coords[-1]).distance(start):
        route=LineString(list(route.coords)[::-1])
    return route


def complete_junctions(data,rooms,frames,host,scale):
    hosts=[q for q in getattr(host,'geoms',[host])if q.geom_type=='Polygon']
    source_surfaces=unary_union([mm_geometry(LineString(q['points']),scale)for q in [*data['plaster'],*data.get('plaster_returns',[])]])
    # Already drawn plaster is a substrate surface; keep its provenance separate.
    paths=[];qa=[]
    for op in frames:
        axis=mm_geometry(LineString(op['axis_pdf']),scale)
        adjacent=[r for r in rooms if 'geometry'in r and r['topology_status']=='single_public_room_cell'
                  and mm_geometry(shape(r['geometry']),scale).distance(axis)<200]
        if not adjacent:continue
        if op['status']!='two_pdf_jamb_profiles':
            qa.append({'opening_id':op['opening_id'],'reason':'frame_missing_no_guessed_finish','room_ids':[r['id']for r in adjacent]});continue
        for room in adjacent:
            domain=mm_geometry(shape(room['geometry']),scale)
            for jamb in op['jambs']:
                frame=mm_geometry(shape(jamb['geometry']),scale)
                target=near_frame_target(op,jamb,domain,scale)
                if target is None:
                    qa.append({'opening_id':op['opening_id'],'jamb_end':jamb['end'],'room_id':room['id'],
                               'reason':'room_facing_frame_side_ambiguous'});continue
                # Work only at the jamb, never bridge across the opening/leaf.
                region=frame.buffer(520)
                choices=[]
                for poly in hosts:
                    if poly.distance(frame)>130:continue
                    observed=source_surfaces.intersection(region).intersection(domain.buffer(3))
                    pieces=[q for q in getattr(observed,'geoms',[observed])if q.geom_type=='LineString'and q.length>80]
                    origin='observed_substrate_surface'
                    if not pieces:
                        # Clean finish can also be specified over a bare base face.
                        # This creates a surface requirement, never a guessed
                        # plaster band or thickness.
                        observed=poly.boundary.intersection(region).intersection(domain.buffer(3))
                        pieces=[q for q in getattr(observed,'geoms',[observed])if q.geom_type=='LineString'and q.length>80]
                        origin='pdf_host_face_no_finish_thickness_assumed'
                    for source in pieces:
                        # A crop may end far around a corner. Sample the actual
                        # supported polyline as well as its endpoints, otherwise
                        # only a tiny connector at the frame would survive.
                        anchors=[Point(q)for q in source.coords]
                        anchors.extend(source.interpolate(t)for t in np.arange(150,source.length,150))
                        for endpoint in anchors:
                            if endpoint.distance(frame)>521:continue
                            contact_on_frame=target['point']
                            contact_on_host=nearest_points(poly.boundary,contact_on_frame)[0]
                            # A bounded connector can represent an installation gap,
                            # but must not substitute for an absent reveal/host.
                            if contact_on_host.distance(contact_on_frame)>60:continue
                            anchor=nearest_points(poly.boundary,endpoint)[0]
                            if anchor.distance(endpoint)>1:continue
                            route=boundary_route(poly,anchor,contact_on_host)
                            if route is None or route.length>550:continue
                            route=LineString([*route.coords,contact_on_frame.coords[0]]).simplify(.01)
                            if route.length<1 or route.intersection(poly.buffer(-.2)).length>.5:continue
                            if not route.is_simple or beyond_frame_length(route,target)>.5:continue
                            if across_opening_length(route,op,jamb,target,scale)>.5:continue
                            # The room must touch the approach to this reveal; this
                            # rules out adding the apartment side of an entrance.
                            allowed=domain.buffer(3)
                            void=op.get('opening',{}).get('geometry')
                            allowed=allowed.union(mm_geometry(shape(void),scale).buffer(1))if void else domain.buffer(65)
                            if route.difference(allowed).length>1:continue
                            if route.intersection(frame.buffer(-.1)).length>.2:continue
                            novel=route.difference(source_surfaces.buffer(.5))
                            if novel.length<2:continue
                            choices.append((route.length,route,source,origin))
                if not choices:
                    qa.append({'opening_id':op['opening_id'],'jamb_end':jamb['end'],'room_id':room['id'],
                               'reason':'no_unique_supported_return_to_frame'});continue
                # Preserve the supported local return, including its corners.
                # A tiny connector alone would hide the missing reveal.
                long=[q for q in choices if q[0]>80]
                _,route,source,origin=max(long or choices,key=lambda q:q[0])
                paths.append({'id':f'МОП_ПРИМЫКАНИЕ_{len(paths)+1:03}','opening_id':op['opening_id'],
                    'room_id':room['id'],'jamb_end':jamb['end'],'geometry':pdf_geometry(route,scale),
                    'door_block_id':op['opening_id'].replace('DOOR_OPENING_','DOOR_BLOCK_'),
                    'room_side':target['side'],'frame_normal_limit_mm':target['normal_limit_mm'],
                    'termination_face':'room_facing_frame_face','finish_extent':'jamb_face_only_with_bend_to_frame',
                    'crosses_full_opening':False,'finish_is_door_material':False,
                    'frame_source_parts':jamb['source_parts'],'evidence':'user_finish_continuity_rule_plus_pdf_host_and_jamb',
                    'support_origin':origin,
                    'geometry_status':'inferred_surface_path_requires_review','material':None,'thickness_mm':None,
                    'quantity_release_allowed':False,'frame_is_finish_material':False})
    return paths,qa


def recognize_common_finish(data,strokes,spans):
    scale=data['summary']['mm_per_pdf_point'];crop=data['summary']['crop_pdf_display_pt']
    context=PDFContext(strokes,spans,scale)
    rooms=extract_common_rooms(spans,crop);frames=detect_frames(data,context)
    frames=opening_components(data,frames,scale)
    context.door_hinges=[{'point_mm':[d['center_mm'][0],-d['center_mm'][1]],'door_id':d['id'],'arc_source':d['arc_source']}for d in data['doors']]
    from plaster_returns import recognize_short_returns
    additions=recognize_short_returns({**data,'door_frames':frames},context)
    working={**data,'plaster_returns':additions,'_plan_spans':[q for q in spans if box(*crop).covers(Point(q['origin']))]}
    host=room_domains(working,rooms,frames,scale,crop,context)
    paths,qa=complete_junctions(working,rooms,frames,host,scale)
    faces=[]
    for room in rooms:
        if room.get('topology_status')!='single_public_room_cell':continue
        domain=mm_geometry(shape(room['geometry']),scale)
        accessible=host.boundary.intersection(domain.buffer(.5))
        accessible=clip_finish_surfaces(accessible,room,frames,scale)
        for line in getattr(accessible,'geoms',[accessible]):
            if line.geom_type!='LineString'or line.length<20:continue
            faces.append({'room_id':room['id'],'geometry':pdf_geometry(line,scale),
                'geometry_status':'inferred_finish_surface_on_pdf_host','material':None,'thickness_mm':None,
                'quantity_release_allowed':False})
    return {'common_rooms':rooms,'door_frames':frames,'plaster_returns':additions,'common_finish_paths':paths,'common_finish_surfaces':faces,'finish_junction_qa':qa,
            'common_finish_summary':{'common_rooms_from_explication':len(rooms),
                 'single_public_room_cells':sum(r.get('topology_status')=='single_public_room_cell'for r in rooms),
                 'two_jamb_openings':sum(q['status']=='two_pdf_jamb_profiles'for q in frames),
                 'total_openings':len(frames),'inferred_returns':len(paths),'junctions_requiring_review':len(qa),
                 'source_supported_opening_voids':sum(q['opening']['geometry']is not None for q in frames),
                 'opening_voids_requiring_review':sum(q['opening']['geometry']is None for q in frames),
                 'finish_surface_paths':len(faces),
                 'source_supported_plaster_returns':len(additions),
                 'clean_finish_material':None,'clean_finish_thickness_mm':None,
                 'existing_plaster_polygons_changed':False,'quantity_release_allowed':False}}


from architectural_geometry import source_strokes
