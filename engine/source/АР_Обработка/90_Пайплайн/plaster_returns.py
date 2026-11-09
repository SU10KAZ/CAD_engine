"""Recognize short source-drawn 20 mm returns connected to known plaster.

No fixed source IDs or added arbitrary finish thickness. Existing long-band
predictions stay immutable; additional source-supported pieces remain reviewable.
"""
from __future__ import annotations
import numpy as np
from shapely.geometry import Polygon,LineString,Point,shape
from shapely.ops import unary_union,nearest_points
from common_finish import mm_geometry,pdf_geometry


def recognize_short_returns(data,context):
    scale=context.scale
    host=unary_union([mm_geometry(shape(q['geometry']),scale)for k in('monolith','masonry')for q in data[k]])
    seed=unary_union([mm_geometry(shape(q['geometry']),scale)for q in data['plaster']])
    frames=unary_union([mm_geometry(shape(j['geometry']),scale)for op in data['door_frames']for j in op['jambs']])
    excluded={(q['source_path'],q['part'])for q in data['door_lines']}|context.tag_keys
    excluded.update((q['source_path'],q['part'])for q in data['finish_detection']['classified']if q['classification']!='plaster_20')
    candidates=[];seen=set()
    for polygon in getattr(host,'geoms',[host]):
        if polygon.geom_type!='Polygon':continue
        for ring in [polygon.exterior,*polygon.interiors]:
            pts=list(ring.coords)
            for a,b in zip(pts,pts[1:]):
                a,b=np.array(a),np.array(b);length=np.linalg.norm(b-a)
                if length<25:continue
                u=(b-a)/length;n=np.array([-u[1],u[0]])
                for row,line in context.near(LineString([a,b]).buffer(21)):
                    if row['key']in excluded or abs(float(row['direction']@n))>.001:continue
                    values=[float((row[k]-a)@n)for k in('a','b')]
                    gap=sum(values)/2
                    if abs(abs(gap)-20)>1:continue
                    start,end=sorted(float((row[k]-a)@u)for k in('a','b'));start,end=max(0,start),min(length,end)
                    if end-start<25:continue
                    first,last=a+u*start+n*gap,a+u*end+n*gap
                    surface=LineString([first,last])
                    if surface.intersection(host.buffer(-.2)).length>1:continue
                    if len(context.terminal_support(row['key']))!=2:continue
                    region=Polygon([first,last,a+u*end,a+u*start]).difference(host).difference(frames).difference(seed)
                    if region.area<20:continue
                    token=(row['key'],round(start,1),round(end,1),round(gap,1))
                    if token in seen:continue
                    seen.add(token);candidates.append((row,region,surface))
    results=[];remaining=candidates
    # Grow from trusted source plaster through its short returns/corners only.
    for iteration in range(12):
        accepted=[];deferred=[]
        for row,region,surface in remaining:
            if region.distance(seed)>2:deferred.append((row,region,surface));continue
            accepted.append(region)
            results.append({'source_path':row['key'][0],'part':row['key'][1],
                'geometry':pdf_geometry(region,scale),'points':[(x/scale,y/scale)for x,y in surface.coords],
                'thickness_mm':20,'binder':None,'classification':'source_connected_plaster_return_20',
                'evidence':'pdf_parallel_base_boundary_20mm_two_junctions_connected_to_existing_plaster',
                'work_scope_confirmed':False,'quantity_release_allowed':False})
        if not accepted:break
        seed=unary_union([seed,*accepted]);remaining=deferred
    return results
