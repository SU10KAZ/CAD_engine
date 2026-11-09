"""Door membership from quarter-circle + hinge + leaf geometry, not a bbox."""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import math
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon,box,LineString
from shapely.ops import unary_union,polygonize
from shapely.strtree import STRtree
from pipeline import fitz, isgray, overlaps, path_parts

TEMPLATE=json.loads((Path(__file__).resolve().parent/'templates'/'door-swing-v1.json').read_text(encoding='utf-8'))
CIRCLE=TEMPLATE['circle']
LEAF=TEMPLATE['leaf']


@dataclass
class Element:
    source_path: int
    part: int
    points: list
    closed: bool
    source_clip_evidence: dict|None=None

    @property
    def key(self):
        return self.source_path,self.part

    @cached_property
    def bounds(self):
        return (min(p[0] for p in self.points),min(p[1] for p in self.points),max(p[0] for p in self.points),max(p[1] for p in self.points))


class ElementIndex:
    def __init__(self,elements):
        self.elements=elements
        self.tree=STRtree([box(*e.bounds)for e in elements])

    def near_arc(self,arc,padding):
        x,y=arc['center_mm'];distance=arc['radius_mm']+padding
        return [self.elements[i]for i in sorted(map(int,self.tree.query(box(x-distance,y-distance,x+distance,y+distance))))]


def circle_arc(element, limits=None):
    limits=CIRCLE if limits is None else limits
    points = np.array(element.points, dtype=float)
    if element.closed or len(points)<limits['minimum_samples'] or len(points)>limits['maximum_samples']:
        return None
    width,height = np.ptp(points,axis=0)
    if math.hypot(width,height)<limits['radius_min_mm']*.8 or max(width,height)>limits['radius_max_mm']*1.6:
        return None
    middle = points.mean(axis=0)
    local = points-middle
    center_local = np.linalg.lstsq(2*local,(local*local).sum(axis=1),rcond=None)[0]
    center = middle+center_local
    radii = np.linalg.norm(points-center,axis=1)
    radius = float(np.median(radii))
    if not limits['radius_min_mm'] <= radius <= limits['radius_max_mm'] or float(np.max(abs(radii-radius))) > max(limits['max_residual_mm'],radius*limits['max_relative_residual']):
        return None
    angles = np.unwrap(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))
    sweep = abs(math.degrees(float(angles[-1]-angles[0])))
    if not limits['sweep_min_deg']<=sweep<=limits['sweep_max_deg']:
        return None
    deltas = np.diff(angles)
    if np.any(deltas*deltas.sum() < -1e-5):
        return None
    return {'center_mm':center.tolist(),'radius_mm':radius,'endpoints_mm':[points[0].tolist(),points[-1].tolist()],
            'sweep_deg':sweep,'fit_max_residual_mm':float(np.max(abs(radii-radius)))}


def leaf_match(element, arc, *, source_axis_fallback=False):
    if not element.closed or len(element.points)<4 or len(element.points)>12:
        return None
    points = np.array(element.points,dtype=float)
    if len(points)>1 and np.linalg.norm(points[0]-points[-1])<.01:
        points=points[:-1]
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area<=0:
        return None
    center = np.array(arc['center_mm'])
    radius = arc['radius_mm']
    for endpoint in arc['endpoints_mm']:
        direction=(np.array(endpoint)-center)/radius
        normal=np.array([-direction[1],direction[0]])
        along=(points-center)@direction
        across=(points-center)@normal
        length=float(np.ptp(along))
        thickness=float(np.ptp(across))
        if (LEAF['thickness_min_mm']<=thickness<=LEAF['thickness_max_mm'] and abs(length-radius)<=max(65,radius*.075)
                and -70<=float(along.min())<=70 and abs(float(along.max())-radius)<=80
                and float(np.max(abs(across)))<=85
                and polygon.area/(length*thickness)>.92):
            return {'length_mm':length,'thickness_mm':thickness,
                    'hinge_offset_mm':float(abs(along.min())),
                    'score':abs(length-radius)+float(np.max(abs(across)))+float(abs(along.min()))}
    if not source_axis_fallback:return None
    # The exported swing's first chord may be slightly tilted relative to the
    # physical leaf. Measure a closed rectangle on its own original long face,
    # rather than inflating its thickness with the fitted circle endpoint axis.
    edges=[(np.array(b)-a,math.dist(a,b))for a,b in zip(points,np.roll(points,-1,axis=0))]
    vector,longest=max(edges,key=lambda q:q[1])
    if longest<=0:return None
    own=vector/longest;normal=np.array([-own[1],own[0]])
    for endpoint in arc['endpoints_mm']:
        direction=np.array(endpoint)-center;direction=direction/np.linalg.norm(direction)
        u=own if float(own@direction)>=0 else-own;n=np.array([-u[1],u[0]])
        if float(u@direction)<.9986:continue
        along=(points-center)@u;across=(points-center)@n
        length=float(np.ptp(along));thickness=float(np.ptp(across))
        if not LEAF['thickness_min_mm']<=thickness<=LEAF['thickness_max_mm']:continue
        if abs(length-radius)>max(65,radius*.075)or not-70<=float(along.min())<=70 or abs(float(along.max())-radius)>80:continue
        if float(np.max(abs(across)))>85 or polygon.area/(length*thickness)<=.92:continue
        return {'length_mm':length,'thickness_mm':thickness,'hinge_offset_mm':float(abs(along.min())),
            'score':abs(length-radius)+float(np.max(abs(across)))+float(abs(along.min())),
            'method':'closed_original_leaf_faces_with_independent_source_axis',
            'template_id':'door-leaf-source-axis-v1','source_axis':u.tolist(),
            'circle_endpoint_axis_used_for_thickness':False}
    return None


def assembled_leaf(elements,arc):
    """Recognize a leaf whose outline was exported as independent PDF paths.

    Require two long parallel sides plus a short end closure. Nearby wall
    fragments alone cannot satisfy this topology/hinge/radius relationship.
    """
    center=np.array(arc['center_mm'])
    radius=arc['radius_mm']
    nearby=[]
    for element in elements:
        x0,y0,x1,y1=element.bounds
        if x0>=center[0]-radius-100 and x1<=center[0]+radius+100 and y0>=center[1]-radius-100 and y1<=center[1]+radius+100:
            nearby.append(element)
    proposals=[]
    for endpoint in arc['endpoints_mm']:
        direction=(np.array(endpoint)-center)/radius
        normal=np.array([-direction[1],direction[0]])
        projected=[]
        for element in nearby:
            points=np.array(element.points)
            along=(points-center)@direction
            across=(points-center)@normal
            if along.min() < -85 or along.max()>radius+90 or np.max(abs(across))>100:
                continue
            projected.append((element,along,across))
        sides=[q for q in projected if np.ptp(q[1])>=radius*LEAF['minimum_side_fraction_of_radius'] and np.ptp(q[2])<LEAF['parallel_side_deviation_mm']
               and LEAF['hinge_start_min_mm']<=q[1].min()<=LEAF['hinge_start_max_mm'] and abs(q[1].max()-radius)<LEAF['outer_end_tolerance_mm']]
        for index,a in enumerate(sides):
            for b in sides[index+1:]:
                offset_a,offset_b=float(np.mean(a[2])),float(np.mean(b[2]))
                thickness=abs(offset_a-offset_b)
                if not LEAF['thickness_min_mm']<=thickness<=LEAF['thickness_max_mm']:
                    continue
                low,high=sorted((offset_a,offset_b))
                start=max(float(a[1].min()),float(b[1].min()))
                end=min(float(a[1].max()),float(b[1].max()))
                if end-start<radius*LEAF['minimum_side_fraction_of_radius']:
                    continue
                caps=[q for q in projected if np.ptp(q[1])<LEAF['parallel_side_deviation_mm'] and np.ptp(q[2])>=thickness*.8
                      and abs(float(q[2].min())-low)<LEAF['cap_coordinate_tolerance_mm'] and abs(float(q[2].max())-high)<LEAF['cap_coordinate_tolerance_mm']
                      and min(abs(float(np.mean(q[1]))-start),abs(float(np.mean(q[1]))-end))<LEAF['cap_end_tolerance_mm']]
                if not caps:
                    continue
                components={a[0].key:a[0],b[0].key:b[0]}
                for cap in caps:
                    components[cap[0].key]=cap[0]
                # Connected details at the outer end of a leaf can be included;
                # connectivity through the hinge into the wall is forbidden.
                endpoints=[np.array(point) for q in components.values() for point in (q.points[0],q.points[-1])]
                changed=True
                while changed:
                    changed=False
                    for element,along,across in projected:
                        if element.key in components or along.min()<max(LEAF['connection_hinge_exclusion_mm'],radius*LEAF['connection_hinge_exclusion_radius_fraction']):
                            continue
                        if any(np.linalg.norm(np.array(point)-known)<LEAF['connection_tolerance_mm'] for point in (element.points[0],element.points[-1]) for known in endpoints):
                            components[element.key]=element
                            endpoints.extend([np.array(element.points[0]),np.array(element.points[-1])])
                            changed=True
                score=abs(end-radius)+abs(start)+abs((offset_a+offset_b)/2)
                proposals.append((score,list(components.values()),{'length_mm':end-start,'thickness_mm':thickness,
                                                                  'hinge_offset_mm':start,'score':score,'method':'parallel_sides_and_end_closure'}))
    return min(proposals,key=lambda q:q[0]) if proposals else None


def assembled_polyline_leaf(elements,arc,assigned=()):
    """Two exported L-shaped paths can form one real closed leaf rectangle."""
    center=np.array(arc['center_mm'],dtype=float);radius=arc['radius_mm'];proposals=[]
    for endpoint in arc['endpoints_mm']:
        direction=np.array(endpoint)-center;direction/=np.linalg.norm(direction);normal=np.array([-direction[1],direction[0]])
        parts=[]
        for element in elements:
            if element.key in assigned or element.closed or not 2<=len(element.points)<=12:continue
            pts=np.array(element.points);along=(pts-center)@direction;across=(pts-center)@normal
            if float(min(along))< -85 or float(max(along))>radius+100 or float(max(abs(across)))>100:continue
            if not any(math.dist(a,b)>=radius*.65 for a,b in zip(element.points,element.points[1:])):continue
            parts.append((element,LineString(element.points)))
        if len(parts)<2:continue
        for poly in polygonize(unary_union([line for el,line in parts])):
            if not poly.is_valid or poly.interiors:continue
            source=[el for el,line in parts if line.difference(poly.boundary.buffer(.2)).length<.4]
            if len(source)<2:continue
            proxy=Element(source[0].source_path,source[0].part,list(poly.exterior.coords),True)
            match=leaf_match(proxy,arc,source_axis_fallback=True)
            if not match:continue
            coords=list(poly.exterior.coords);v,length=max(((np.array(b)-a,math.dist(a,b))for a,b in zip(coords,coords[1:])),key=lambda q:q[1]);u=v/length
            if float(u@direction)<0:u=-u
            match.update(method='closed_leaf_polygonized_from_original_open_polylines',template_id='door-polyline-leaf-v1',
                source_axis=u.tolist(),source_geometry_was_closed_before_matching=True,invented_closing_edges=False)
            proposals.append((match['score'],source,match))
    return min(proposals,key=lambda q:q[0])if proposals else None


def extract_elements(page,drawings,crop,scale):
    from pdf_graphics_state import clip_strokes
    elements=[]
    for source_id,d in enumerate(drawings):
        if d['type'] not in ('s','fs') or not isgray(d.get('color'),0) or (d.get('width') or 0)>.4:
            continue
        if not overlaps(crop,fitz.Rect(d['rect'])*page.rotation_matrix):
            continue
        for index,path in enumerate(path_parts(page,d,scale,(0,0))):
            points=[(v.x,v.y) for v in path.flattening(distance=.2,segments=3)]
            if len(points)<2:
                continue
            # The full subpath must belong to the selected plan, even when its
            # parent PDF path also contains distant symbols elsewhere on a sheet.
            native=[(x/scale,-y/scale) for x,y in points]
            rows=clip_strokes(page,source_id,[{'part':index,'points':native,'closed':path.is_closed}],mm_scale=scale)
            for row in rows:
                if not all(crop.x0<=x<=crop.x1 and crop.y0<=y<=crop.y1 for x,y in row['points']):continue
                output=points if row.get('source_clip_evidence')is None else[(x*scale,-y*scale)for x,y in row['points']]
                elements.append(Element(source_id,row['part'],output,row['closed'],row.get('source_clip_evidence')))
    return elements


def detect(elements, *, circle_template=None, id_start=1,linear_leaf_hosts=None):
    active=TEMPLATE if circle_template is None else circle_template
    leaves=[]
    for element in elements:
        if not element.closed or not 4<=len(element.points)<=12:
            continue
        points=np.array(element.points)
        polygon=Polygon(points)
        if not polygon.is_valid or polygon.area<=0:
            continue
        rectangle=list(polygon.minimum_rotated_rectangle.exterior.coords)
        sides=[math.dist(a,b) for a,b in zip(rectangle,rectangle[1:])]
        if LEAF['thickness_min_mm']<=min(sides)<=LEAF['thickness_max_mm'] and 300<=max(sides)<=1950:
            leaves.append(element)
    arcs=[]
    from recognition_progress import report as report_progress
    for element_index,element in enumerate(elements,1):
        if element_index%2000==0:report_progress('Поиск исходных дуг дверей',element_index,len(elements))
        arc=circle_arc(element,active['circle'])
        if arc:
            arcs.append((element,arc))
    results=[]
    assigned=set()
    linear_search=None
    spatial=ElementIndex(elements)if arcs else None
    leaf_keys={q.key for q in leaves}
    for arc_index,(element,arc)in enumerate(sorted(arcs,key=lambda item:(-item[1]['center_mm'][1],item[1]['center_mm'][0])),1):
        if arc_index%10==0:report_progress('Полотна и опоры дверей',arc_index,len(arcs))
        choices=[]
        for leaf in spatial.near_arc(arc,200):
            if leaf.key not in leaf_keys:continue
            if leaf.key in assigned:
                continue
            match=leaf_match(leaf,arc)
            if match:
                choices.append((match['score'],leaf,match))
        result={'id':f'DOOR_LEAF_{len(results)+id_start:03}','template_id':active['id'],'arc_source':list(element.key),**arc,
                'leaf_source':None,'status':'arc_without_confirmed_leaf','components':[]}
        if choices:
            _,leaf,match=min(choices,key=lambda item:item[0])
            assigned.add(leaf.key)
            result.update(leaf_source=list(leaf.key),leaf_geometry=match,status='arc_and_leaf_geometrically_matched',
                          components=[{'source':list(element.key),'role':'swing_arc'}, {'source':list(leaf.key),'role':'leaf_contour'}])
        else:
            assembly=assembled_leaf(spatial.near_arc(arc,100),arc)
            if assembly:
                _,parts,match=assembly
                if not any(part.key in assigned for part in parts):
                    assigned.update(part.key for part in parts)
                    result.update(leaf_source=list(parts[0].key),leaf_sources=[list(part.key) for part in parts],
                                  leaf_geometry=match,status='arc_and_leaf_geometrically_matched',
                                  components=[{'source':list(element.key),'role':'swing_arc'}]+[
                                      {'source':list(part.key),'role':'leaf_contour_or_connected_detail'} for part in parts])
        if not result['leaf_source'] and linear_leaf_hosts is not None:
            from door_linear_leaf import match as match_linear_leaf,LinearContext
            if linear_search is None:linear_search=LinearContext(elements)
            linear=match_linear_leaf(elements,arc,[a for e,a in arcs],linear_leaf_hosts,search=linear_search,assigned=assigned)
            if not linear:linear=match_linear_leaf(elements,arc,[a for e,a in arcs],linear_leaf_hosts,search=linear_search,assigned=assigned,allow_frame_offset=True)
            if linear:
                _,leaf,match=linear;assigned.add(leaf.key)
                result.update(leaf_source=list(leaf.key),leaf_geometry=match,status='arc_and_leaf_geometrically_matched',
                    leaf_representation='single_line_without_inferred_thickness',
                    components=[{'source':list(element.key),'role':'swing_arc'},{'source':list(leaf.key),'role':'leaf_symbol_line'}])
        if not result['leaf_source'] and linear_leaf_hosts is not None:
            from door_offset_leaf import match as match_offset_leaf
            offset=match_offset_leaf(spatial.near_arc(arc,150),arc,linear_leaf_hosts,assigned)
            if offset:
                _,parts,match=offset;assigned.update(part.key for part in parts)
                result.update(leaf_source=list(parts[0].key),leaf_sources=[list(part.key)for part in parts],
                    leaf_geometry=match,status='arc_and_leaf_geometrically_matched',leaf_representation='closed_source_leaf_offset_from_swing_radius',
                    components=[{'source':list(element.key),'role':'swing_arc'}]+[
                        {'source':list(part.key),'role':'leaf_contour'}for part in parts])
        results.append(result)
    # New source-axis matches are considered after every established template,
    # so an extra candidate cannot take a leaf already assigned by older rules.
    for result in results:
        if result['leaf_source']:continue
        choices=[]
        for leaf in spatial.near_arc(result,200):
            if leaf.key not in leaf_keys or leaf.key in assigned:continue
            match=leaf_match(leaf,result,source_axis_fallback=True)
            if match:choices.append((match['score'],leaf,match))
        if choices:
            _,leaf,match=min(choices,key=lambda row:row[0]);assigned.add(leaf.key)
            result.update(leaf_source=list(leaf.key),leaf_geometry=match,status='arc_and_leaf_geometrically_matched',
                components=[{'source':result['arc_source'],'role':'swing_arc'},{'source':list(leaf.key),'role':'leaf_contour'}])
    for result in results:
        if result['leaf_source']:continue
        assembly=assembled_polyline_leaf(spatial.near_arc(result,150),result,assigned)
        if assembly:
            _,parts,match=assembly;assigned.update(part.key for part in parts)
            result.update(leaf_source=list(parts[0].key),leaf_sources=[list(part.key)for part in parts],leaf_geometry=match,
                status='arc_and_leaf_geometrically_matched',components=[{'source':result['arc_source'],'role':'swing_arc'}]+
                    [{'source':list(part.key),'role':'leaf_contour_or_connected_detail'}for part in parts])
    # Some source jambs belong to a continuous open frame polyline. Preserve
    # the established assignments, then inspect its actual short segments.
    if linear_leaf_hosts is not None and any(not q['leaf_source']for q in results):
        from door_linear_leaf import LinearContext,match as match_linear_leaf
        complex_search=LinearContext(elements,include_complex_jambs=True)
        for result in results:
            if result['leaf_source']:continue
            linear=match_linear_leaf(elements,result,[a for e,a in arcs],linear_leaf_hosts,
                search=complex_search,assigned=assigned)
            if not linear:linear=match_linear_leaf(elements,result,[a for e,a in arcs],linear_leaf_hosts,
                search=complex_search,assigned=assigned,allow_frame_offset=True)
            if not linear:continue
            _,leaf,match=linear;assigned.add(leaf.key)
            match.update(template_id='door-complex-source-jamb-v1',source_jamb_segments_not_invented=True)
            result.update(leaf_source=list(leaf.key),leaf_geometry=match,status='arc_and_leaf_geometrically_matched',
                leaf_representation='single_line_without_inferred_thickness',
                components=[{'source':result['arc_source'],'role':'swing_arc'},{'source':list(leaf.key),'role':'leaf_symbol_line'}])
    return results


def group_openings(doors):
    template=json.loads((Path(__file__).resolve().parent/'templates'/'door-pair-v1.json').read_text(encoding='utf-8'))
    proposals=[]
    for index,a in enumerate(doors):
        if not a['leaf_source']:
            continue
        for b in doors[index+1:]:
            if not b['leaf_source']:
                continue
            if a.get('axis_evidence')or b.get('axis_evidence'):
                apart={tuple(k)for k in a.get('arc_sources',[a['arc_source']])}
                bpart={tuple(k)for k in b.get('arc_sources',[b['arc_source']])}
                if (bpart and bpart==set(map(tuple,a.get('partner_arc_sources',[])))
                        and apart==set(map(tuple,b.get('partner_arc_sources',[])))):
                    proposals.append((-1,a,b))
                continue
            meeting=min(math.dist(x,y) for x in a['endpoints_mm'] for y in b['endpoints_mm'])
            residual=abs(math.dist(a['center_mm'],b['center_mm'])-a['radius_mm']-b['radius_mm'])
            if meeting<=template['maximum_closed_endpoint_gap_mm'] and residual<=template['maximum_hinge_span_residual_mm']:
                proposals.append((meeting+residual,a,b))
    paired={}
    for score,a,b in sorted(proposals,key=lambda q:q[0]):
        if a['id'] not in paired and b['id'] not in paired:
            paired[a['id']]=b['id']
            paired[b['id']]=a['id']
    by_id={door['id']:door for door in doors}
    used=set()
    openings=[]
    for door in doors:
        if door['id'] in used:
            continue
        ids=[door['id']]
        if door['id'] in paired:
            ids.append(paired[door['id']])
        ids.sort()
        opening={'id':f'DOOR_OPENING_{len(openings)+1:03}','kind':'double_leaf' if len(ids)==2 else 'single_leaf',
                 'leaf_ids':ids,'template_id':template['id'] if len(ids)==2 else door.get('template_id',TEMPLATE['id']),
                 'geometry_matched':True,'engineer_approved':False}
        openings.append(opening)
        used.update(ids)
        for leaf_id in ids:
            by_id[leaf_id].update(opening_id=opening['id'],opening_kind=opening['kind'],
                                 partner_leaf_ids=[n for n in ids if n!=leaf_id])
    return openings
