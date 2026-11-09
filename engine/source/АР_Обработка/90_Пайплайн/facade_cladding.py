"""Complete opaque facade strips from a seed, without choosing an orientation."""
from __future__ import annotations
import json
import math
from pathlib import Path
import pipeline as p
from shapely.geometry import Polygon,LineString,Point
from shapely.ops import unary_union

TEMPLATE=json.loads((Path(__file__).resolve().parent/'templates/opaque-facade-cladding-v1.json').read_text(encoding='utf-8'))


def match_panels(candidates,insulation_lines,profile_lines,scale,template=TEMPLATE):
    profiles=unary_union([LineString(points)for points in profile_lines])
    contacts={tuple(point)for line in insulation_lines for point in (line[0],line[-1])}
    matches=[]
    for candidate in candidates:
        if not template['fill_intensity_min']<max(candidate['fill'])<template['fill_intensity_max']:continue
        shape=Polygon(candidate['points'])
        if not shape.is_valid or shape.area<=0:continue
        rect=shape.minimum_rotated_rectangle
        corners=list(rect.exterior.coords)
        edges=[(math.dist(a,b),a,b)for a,b in zip(corners,corners[1:])]
        length,a,b=max(edges,key=lambda item:item[0]);width=min(item[0]for item in edges)
        if (width*scale<template['symbol_band_width_min_mm'] or width*scale>template['symbol_band_width_max_mm']
                or length*scale<template['symbol_length_min_mm'] or length/width<template['minimum_aspect_ratio']
                or shape.area/rect.area<template['minimum_rectangle_area_ratio']):continue
        direction=((b[0]-a[0])/length,(b[1]-a[1])/length)
        close=[point for point in contacts if shape.distance(Point(point))*scale<=template['maximum_insulation_gap_mm']]
        projected=[(point[0]-a[0])*direction[0]+(point[1]-a[1])*direction[1]for point in close]
        if (len(close)<template['minimum_insulation_contact_points'] or
                max(projected)-min(projected)<length*template['minimum_contact_span_fraction']):continue
        seed_length=profiles.intersection(shape.boundary.buffer(template['boundary_match_tolerance_mm']/scale)).length
        matches.append({**candidate,'symbol_length_mm':length*scale,'symbol_band_width_mm':width*scale,
                        'contact_points':len(close),'seed':seed_length>=length*template['seed_profile_boundary_fraction_of_length'],
                        'orientation':'horizontal'if abs(direction[0])>=abs(direction[1])else'vertical'})
    seed_fills=[item['fill']for item in matches if item['seed']]
    return [item for item in matches if any(max(abs(a-b)for a,b in zip(item['fill'],fill))<=template['fill_channel_tolerance']for fill in seed_fills)]


def detect(page,drawings,crop,insulation_lines,profile_lines,scale):
    candidates=[]
    for sid,d in enumerate(drawings):
        fill=d.get('fill')
        if d['type']not in('f','fs')or not fill or not crop.contains(p.displayed_rect(page,d['rect'])):continue
        paths=p.path_parts(page,d,1,(0,0))
        if len(paths)!=1:continue
        points=[(v.x,-v.y)for v in paths[0].flattening(distance=.0025,segments=3)]
        if len(points)>=4:candidates.append({'source_path':sid,'points':points,'fill':list(fill)})
    return match_panels(candidates,insulation_lines,profile_lines,scale)
