"""Nonemitting actual native ink context omitted by proof-part selection.

No interval here is classified as a hatch, assigned a physical owner, or sent
to the renderer. Exact positive native intervals, including subprecision ones,
are retained so review cannot silently round them away or claim a whole part.
"""
from shapely.geometry import LineString,Point,shape
from shapely.strtree import STRtree
from shapely import get_parts

def collect_context_intervals(candidates,strokes):
    actual=[r for r in strokes if len(r['points'])>=2]
    lines=[LineString(r['points']) for r in actual];tree=STRtree(lines);out=[]
    for candidate in candidates:
        g=shape(candidate.get('native_geometry') or candidate['geometry'])
        primary={(r['source_path'],r['part']) for r in candidate.get('source_segment_provenance',{}).get('actual_native_ink_intervals',[])}
        rows=[]
        for hit in tree.query(g):
            row=actual[int(hit)]
            if (row['source_path'],row['part']) in primary:continue
            for j,(a,b) in enumerate(zip(row['points'],row['points'][1:])):
                source=LineString((a,b))
                if not source.length:continue
                for cut in get_parts(source.intersection(g)):
                    if cut.geom_type!='LineString' or cut.is_empty or cut.length==0:continue
                    ts=sorted(source.project(Point(p))/source.length for p in (cut.coords[0],cut.coords[-1]))
                    rows.append({'source_path':row['source_path'],'part':row['part'],'native_part':row.get('native_part',row['part']),
                        'source_segment':j,'source_segment_points':[a,b],'source_segment_t_range':ts,
                        'points':list(cut.coords),'native_interval_length_pdf_pt':cut.length,
                        'parameterization':'complete_extracted_native_part; native parent remap required for clipped aliases',
                        'source_clip_evidence':row.get('source_clip_evidence'),'role':'source_context_only',
                        'render':False,'physical_owner':None,'physical_owner_verified':False,
                        'covered_by_legacy_claimed':False,'whole_source_part_owned':False,
                        'new_closing_edge':False,'geometry_rounded_or_snapped':False})
        out.append({'source_path':candidate['source_path'],'native_component_index':candidate['native_component_index'],
            'native_context_intervals':rows,'context_is_not_primary_physical_ownership':True})
    return out
