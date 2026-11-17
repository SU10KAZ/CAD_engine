"""Unhatched source wall faces connected to structure and a recognized door.

Both a native closed face and two independent architectural contacts are needed:
existing material at one part and an actual swing/leaf opening at another.
Floor paint, disconnected furniture and the door leaf itself are not hosts.
"""
import math,re
import numpy as np
from shapely.geometry import LineString,Point,Polygon,box,mapping,shape
from shapely.ops import unary_union,polygonize
from shapely import get_parts


def detect(strokes,scale,material,doors,spans=()):
    excluded={tuple(q['source'])for door in doors for q in door['components']}
    outlines=[];sources=[]
    for row in strokes:
        key=row['source_path'],row['part']
        if key in excluded:continue
        color=row.get('color')
        if color is not None and max(abs(v)for v in color)>.018:continue
        if not .23<=row.get('width_pdf_pt',0)<=1:continue
        for a,b in zip(row['points'],row['points'][1:]):
            if math.dist(a,b)*scale<20:continue
            # These drawing conventions have orthogonal material contours;
            # short diagonals are hatch evidence, not invented wall caps.
            if min(abs(a[0]-b[0]),abs(a[1]-b[1]))*scale>.2:continue
            outlines.append(LineString([a,b]));sources.append(key)
    if not outlines:return [],{'status':'no_source_door_supported_contours'}
    from shapely.strtree import STRtree
    tree=STRtree(outlines);anchors=[]
    for door in doors:
        center=np.array(door['center_mm'])*[1,-1]/scale
        axis=door.get('leaf_geometry',{}).get('source_axis')
        if axis is None:
            # A closed source leaf can also be measured from its original edge.
            keys={tuple(q)for q in door.get('leaf_sources',[door['leaf_source']])}
            rows=[row for row in strokes if(row['source_path'],row['part'])in keys]
            segments=[(np.array(b)-a,math.dist(a,b))for row in rows for a,b in zip(row['points'],row['points'][1:])]
            if not segments:continue
            vector,length=max(segments,key=lambda q:q[1]);opened=vector/length
        else:opened=np.array(axis)*[1,-1]
        closed=np.array([-opened[1],opened[0]])
        tip=min((np.array(q)*[1,-1]/scale for q in door['endpoints_mm']),key=lambda q:abs(float((q-center)@opened)))
        anchors.append((door['id'],center,tip,closed))
    cells=[]
    for face in polygonize(unary_union([*outlines,material.boundary])):
        if face.intersection(material).area>face.area*.05:continue
        for g in get_parts(face.difference(material)):
            if g.geom_type!='Polygon':continue
            area=g.area*scale**2;eff=2*g.area/g.length*scale
            if area<30000 or not 70<=eff<=350:continue
            rect=g.minimum_rotated_rectangle;pts=list(rect.exterior.coords);segments=[(np.array(b)-a,math.dist(a,b)*scale)for a,b in zip(pts,pts[1:])]
            vector,long=max(segments,key=lambda q:q[1]);short=min(q[1]for q in segments)
            if long<750 or g.area/rect.area>.85 and short>400:continue
            cells.append(g)
    result=[];equipment=[]
    # Consecutive stair treads are adjacent narrow cells, but their joined
    # footprint is a broad stair flight. Reject that footprint as wall material.
    for g in get_parts(unary_union(cells)):
        if g.geom_type!='Polygon'or not 70<=2*g.area/g.length*scale<=350:continue
        if g.interiors:
            shell=Polygon(g.exterior)
            labels=[q for q in spans if re.fullmatch(r'Лф\s*[-–]\s*\d+',q['text'].strip(),re.I)
                    and shell.covers(box(*q['bbox']).centroid)]
            if labels and sum(Polygon(ring).area for ring in g.interiors)*scale**2>=1e6:
                equipment.append({'bounds':list(g.bounds),'source_equipment_labels':labels,
                    'reason':'unhatched_hollow_enclosure_contains_explicit_native_lift_mark',
                    'excluded_from_wall_candidates':True})
                continue
        # The free space of a lift shaft behind the car is a U-shaped cell, not a ring: the lift mark lies in the opening
        # of the U. A cell whose convex hull holds the mark, is as large as a shaft and wraps it (at least 3/4 of the hull
        # outline is the cell's own outline; an L partition at the corner of a shaft has about 0.6) is that space.
        hull=g.convex_hull
        labels=[q for q in spans if re.fullmatch(r'Лф\s*[-–]\s*\d+',q['text'].strip(),re.I)
                and hull.covers(box(*q['bbox']).centroid)]
        wraps=bool(labels)and hull.boundary.intersection(g.boundary.buffer(1/scale)).length>=.75*hull.length
        if wraps and hull.area*scale**2>=1e6:
            equipment.append({'bounds':list(g.bounds),'source_equipment_labels':labels,
                'reason':'unhatched_open_enclosure_hull_contains_explicit_native_lift_mark',
                'excluded_from_wall_candidates':True})
            continue
        rect=g.minimum_rotated_rectangle;pts=list(rect.exterior.coords);vectors=[(np.array(b)-a,math.dist(a,b))for a,b in zip(pts,pts[1:])]
        vector,long=max(vectors,key=lambda q:q[1]);direction=vector/np.linalg.norm(vector);related=[]
        for id,c,t,u in anchors:
            if abs(float(direction@u))<.9986:continue
            if min(g.boundary.distance(Point(c)),g.boundary.distance(Point(t)))*scale<=120:related.append(id)
        contact_geometry=g.boundary.intersection(material.buffer(3/scale));contact=contact_geometry.length*scale
        patches=[q for q in get_parts(contact_geometry.buffer(3/scale))if q.area>0]
        two_contacts=any(a.distance(b)*scale>=500 for i,a in enumerate(patches)for b in patches[i+1:])
        if contact<70 or not(two_contacts or related):continue
        search=g.boundary.buffer(.5/scale);near=[int(i)for i in tree.query(search)]
        ink=unary_union([outlines[i].intersection(search)for i in near]+[material.boundary.intersection(search)])
        support=g.boundary.intersection(ink.buffer(.5/scale)).length/g.length
        if support<.95:continue
        refs=sorted({sources[i]for i in near if outlines[i].intersection(search).length*scale>.5})
        if not refs:continue
        result.append({'source_path':refs[0][0],'geometry':mapping(g),'fill':None,'hatch_lines':[],
                'source_boundary_parts':[list(q)for q in refs],'boundary_support_fraction':support,
                'source_structure_contact_mm':contact,'source_door_contacts':related,'two_independent_structure_contacts':two_contacts,
                'nominal_width_mm':None,'measured_short_side_mm':None,
                'geometry_source':'native_closed_wall_face_with_independent_structure_and_door_contacts',
                'template_id':'door-supported-partition-v1','material':'partition_candidate; type and composition require confirmation',
                'quantity_release_allowed':False})
    return result,{'status':'native_unhatched_door_supported_wall_candidates','candidates':len(result),
                   'excluded_equipment_enclosures':equipment}
