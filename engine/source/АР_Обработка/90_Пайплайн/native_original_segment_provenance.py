"""Original native segment parameters, distinct from extracted clip aliases.

No query boundary or fill edge is made physical. This returns only intervals
of an actual original stroke segment that are present in an extracted alias
and inside the unchanged native component. Whole-part ownership is deferred.
"""
import math
from shapely.geometry import LineString,Point

def lines(g):
    if g.geom_type=='LineString':return [g] if g.length>0 else []
    return [z for q in getattr(g,'geoms',[]) for z in lines(q)]

def intervals(g,alias,original):
    if (alias['source_path'],alias.get('native_part',alias['part'])) != (original['source_path'],original['part']):
        raise ValueError('clip alias does not bind to the original native part')
    pts=original['points'];segments=[LineString([a,b]) for a,b in zip(pts,pts[1:])]
    lengths=[s.length for s in segments];total=sum(lengths);alias_line=LineString(alias['points']);alias_total=alias_line.length
    if not total or not alias_total:return []
    # Query tolerance is float64 endpoint arithmetic only, never a physical
    # overlap/door-gap tolerance. Original intervals are not snapped to alias.
    ulp=max(math.ulp(v) for p in (*pts,*alias['points']) for v in p);eps=8*ulp
    actual=lines(alias_line.intersection(g));result=[];cumulative=0.
    for j,(segment,L) in enumerate(zip(segments,lengths)):
        if not L:continue
        a,b=segment.coords
        for piece in actual:
            # A clipped alias may contain several original segments. Trim it
            # by the actual original segment's endpoint projections.
            for c,d in zip(piece.coords,list(piece.coords)[1:]):
                observed=LineString((c,d));endpoints=[Point(c),Point(d)]
                if max(segment.distance(p) for p in endpoints)>eps:continue
                t=sorted(segment.project(p)/L for p in endpoints)
                if t[0]<0 or t[1]>1 or t[1]-t[0]<=0:continue
                reconstructed=[(a[0]+v*(b[0]-a[0]),a[1]+v*(b[1]-a[1])) for v in t]
                if min(max(math.dist(p,q) for p,q in zip((c,d),reconstructed)),max(math.dist(p,q) for p,q in zip((c,d),reversed(reconstructed))))>eps:continue
                result.append({'source_path':alias['source_path'],'extracted_part':alias['part'],
                    'native_part':original['part'],'original_segment_index':j,'original_segment_points':[a,b],
                    'original_segment_t':t,'original_full_part_arclength_t':[(cumulative+t[0]*L)/total,(cumulative+t[1]*L)/total],
                    'extracted_alias_arclength_t':sorted(alias_line.project(p)/alias_total for p in endpoints),
                    'actual_interval_points':[c,d],'source_clip_evidence':alias.get('source_clip_evidence'),
                    'whole_native_part_primary_owner_claimed':False,'new_edge_created':False,
                    'native_fill_or_clip_boundary_stroked':False,'parameter_arithmetic_tolerance_pdf_pt':eps})
        cumulative+=L
    # Do not silently assign a retraced source segment to one of its aliases.
    for i,x in enumerate(result):
        lx=LineString(x['actual_interval_points'])
        x['original_parameterization_ambiguous']=any(y['original_segment_index']!=x['original_segment_index'] and
            lx.intersection(LineString(y['actual_interval_points'])).length>eps for y in result[:i]+result[i+1:])
    return result
