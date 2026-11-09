"""Actual native PDF clipping scopes; a scissor bbox is never the clip shape.

Source draw indices remain those of get_drawings(extended=False). The extended
graphics stream supplies hierarchical clip paths, evaluated with its fill rule.
Native paths fully inside their clip are returned verbatim to preserve geometry.
"""
import weakref
from shapely.geometry import LineString,shape,mapping
from shapely.ops import unary_union
from shapely import get_parts,prepare
import pipeline as p

_CACHE=weakref.WeakKeyDictionary()


def states(page):
    if not hasattr(page,'get_drawings'):return {}
    if page in _CACHE:return _CACHE[page]
    from plan_layers import pdf_fill_region
    stack=[];result={};clip_index=0;source_index=0
    for row in page.get_drawings(extended=True):
        level=row.get('level',0)
        stack=[q for q in stack if q['level']<level]
        if row['type']=='clip':
            paths=[[(v.x,-v.y)for v in path.flattening(.001,segments=3)]for path in p.path_parts(page,row,1,(0,0))]
            region=pdf_fill_region(paths,row.get('even_odd',False));parents=[]
            if stack:
                region=region.intersection(stack[-1]['geometry']);parents=stack[-1]['clip_path_ordinals']
            prepare(region)
            stack.append({'level':level,'geometry':region,'clip_path_ordinals':[*parents,clip_index]})
            clip_index+=1
        elif row['type']=='group':
            continue
        else:
            if stack:result[source_index]={'geometry':stack[-1]['geometry'],
                'clip_path_ordinals':stack[-1]['clip_path_ordinals'],'paint_seqno':row.get('seqno')}
            source_index+=1
    _CACHE[page]=result
    return result


def fill_region(page,source_index,region):
    state=states(page).get(source_index)
    if state is None or state['geometry'].covers(region):return region,None
    clipped=region.intersection(state['geometry'])
    if clipped.equals(region):return region,None
    return clipped,{'method':'native_pdf_clip_path_intersection','clip_path_ordinals':state['clip_path_ordinals'],
        'paint_seqno':state['paint_seqno'],'scissor_bbox_used_as_geometry':False,
        'unclipped_area_pdf_pt2':region.area,'clipped_area_pdf_pt2':clipped.area}


def clip_strokes(page,source_index,rows,*,mm_scale=1):
    """Clip actual source strokes; never stroke a newly created clip boundary.

    Rows use display PDF x/y coordinates. mm_scale only controls the harmless
    minimum fragment filter, not endpoint movement or geometry reconstruction.
    """
    state=states(page).get(source_index)
    if state is None:return rows
    result=[];domain=state['geometry']
    if domain.is_empty:return []
    for row in rows:
        if len(row['points'])<2:continue
        line=LineString(row['points'])
        if domain.covers(line):result.append(row);continue
        intersection=line.intersection(domain)
        if intersection.equals(line):result.append(row);continue
        pieces=[q for q in get_parts(intersection)if q.geom_type=='LineString'and q.length*mm_scale>.01]
        pieces.sort(key=lambda q:line.project(q.interpolate(.5,normalized=True)))
        for index,piece in enumerate(pieces):
            native=row['part'];part=native
            if len(pieces)>1:part=1_000_000+(native+index)*(native+index+1)//2+index
            result.append({**row,'part':part,'native_part':native,'points':list(piece.coords),'closed':piece.is_ring,
                'source_clip_evidence':{'method':'native_stroke_intersected_with_actual_clip_paths',
                    'clip_path_ordinals':state['clip_path_ordinals'],'paint_seqno':state['paint_seqno'],
                    'piece':index,'native_part':native,'new_clip_boundary_stroked':False}})
    return result
