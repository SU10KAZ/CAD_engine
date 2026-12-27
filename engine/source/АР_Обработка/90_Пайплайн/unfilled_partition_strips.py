"""Partitions drawn as two parallel black lines with an empty interior: no fill, no hatch.

The masonry detectors need a fill or a hatch. A partition printed as a bare pair of black faces (a thin wall of 80-120 mm)
has neither, so they find nothing. A strip here is the band between two parallel black solid faces of one pen, 60-125 mm
apart (axis to axis), over their overlap of at least 250 mm. It is accepted when the interior holds no other ink (one grey axis
is allowed), nothing of another class lies on it (claimed monolith, masonry, insulation, a filled object of the strip shape,
window profile faces) and it touches a structure at one end: a free standing rectangle is
furniture or equipment. All thresholds are in templates/unfilled-partition-strips-v1.json. Quantities are never released here.

Short closed strips (a pier between a wall and a door jamb, 100-250 mm long) are drawn as a closed rectangle of four black lines
of the wall pen and are too short for the pair test above. They are accepted by `_short_closed` only when all four sides are drawn,
the interior is empty, and an end touches claimed material or an accepted long strip (gap up to short_closed_contact_mm).

A stepped contour at a doorway (an L- or T-shaped closed outline of 5-8 right-angle vertices) is not a rectangle and is found by
`_short_polygons`: faces of the black wall-pen lines (`polygonize`, line ends extended by short_closed_tolerance_mm because the
corners are drawn with a gap), accepted under the same evidence plus contact with claimed material or an accepted strip.
"""
from __future__ import annotations
import collections
import json
import math
from pathlib import Path
from shapely.geometry import LineString,Polygon,mapping,shape
from shapely.ops import polygonize,unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree
from shapely import get_parts

RULES=json.loads((Path(__file__).resolve().parent/'templates/unfilled-partition-strips-v1.json').read_text(encoding='utf-8'))
SOLID=(None,'[] 0','[ ] 0')


def _is_black(color,rules):
    return color is None or max(abs(v)for v in color)<rules['face_black_max_channel']


def sheet_wall_pens(strokes,claimed,scale,rules=None):
    """Pens of the black solid strokes that run along the boundary of the material already found on this sheet.

    The wall pen differs from sheet to sheet (0.51 and 0.37 on one plan, 0.71 and 0.99 on another), so the template range is
    widened by the pens the sheet itself uses for the faces of its monolith and masonry. A pen counts when it carries at least
    sheet_pen_min_share of that boundary ink; a sheet with less than sheet_pen_min_boundary_m of it keeps the template range."""
    R=rules or RULES
    if claimed is None or claimed.is_empty:return []
    # The zone is a set of separate rings, one or more per wall: a stroke is measured on the rings it meets, not on the outline of the whole sheet.
    parts=[q for q in get_parts(claimed.boundary.buffer(R['sheet_pen_boundary_mm']/scale))if not q.is_empty]
    tree=STRtree(parts);by_pen=collections.Counter()
    for row in strokes:
        if row.get('dashes')not in SOLID or not _is_black(row.get('color'),R):continue
        pen=round(row.get('width_pdf_pt')or 0,2)
        if not R['sheet_pen_floor_pt']<=pen<=R['sheet_pen_ceiling_pt']or len(row['points'])<2:continue
        line=LineString(row['points'])
        for index in tree.query(line,predicate='intersects'):by_pen[pen]+=line.intersection(parts[int(index)]).length*scale
    total=sum(by_pen.values())
    if total<R['sheet_pen_min_boundary_m']*1000:return []
    return sorted(pen for pen,length in by_pen.items()if length>=R['sheet_pen_min_share']*total)


def _lines(strokes,scale,rules,excluded_parts,sheet_pens=(),line_min_mm=None):
    """Black solid wall-pen segments merged into maximal collinear lines: dicts with the frame (u, n), offset c, span t0..t1.

    Lines shorter than line_min_mm (default: the template line_min_mm) are dropped."""
    shortest=rules['line_min_mm']if line_min_mm is None else line_min_mm
    cut=math.radians(rules['axis_cut_angle_deg']);segments=[]
    for row in strokes:
        if row.get('dashes')not in SOLID or not _is_black(row.get('color'),rules):continue
        pen=row.get('width_pdf_pt')or 0
        if not(rules['pen_min_pt']<=pen<=rules['pen_max_pt']or any(abs(pen-q)<=rules['sheet_pen_tolerance_pt']for q in sheet_pens)):continue
        key=(row['source_path'],row['part'])
        if key in excluded_parts:continue
        for a,b in zip(row['points'],row['points'][1:]):
            length=math.dist(a,b)
            if length*scale<rules['face_segment_min_mm']:continue
            # The cut of the angle circle sits off the axes, so horizontal and vertical faces never straddle it.
            segments.append(((math.atan2(b[1]-a[1],b[0]-a[0])-cut)%math.pi,a,b,key,pen,length))
    segments.sort(key=lambda q:q[0]);clusters=[]
    for q in segments:
        if clusters and q[0]-clusters[-1][0][0]<=rules['angle_cluster_rad']:clusters[-1].append(q)
        else:clusters.append([q])
    lines=[];offset_tolerance=rules['merge_offset_mm']/scale;gap=rules['merge_gap_mm']/scale
    for cluster in clusters:
        theta=sum(q[0]for q in cluster)/len(cluster)+cut
        u=(math.cos(theta),math.sin(theta));n=(-u[1],u[0])
        rows=[]
        for _,a,b,key,pen,length in cluster:
            ta,tb=a[0]*u[0]+a[1]*u[1],b[0]*u[0]+b[1]*u[1]
            rows.append(((a[0]*n[0]+a[1]*n[1]+b[0]*n[0]+b[1]*n[1])/2,min(ta,tb),max(ta,tb),key,pen,length))
        rows.sort(key=lambda q:q[0]);groups=[]
        for q in rows:
            if groups and q[0]-groups[-1][-1][0]<=offset_tolerance:groups[-1].append(q)
            else:groups.append([q])
        for group in groups:
            group.sort(key=lambda q:q[1]);spans=[]
            for q in group:
                if spans and q[1]-spans[-1][-1][2]<=gap:spans[-1].append(q)
                else:spans.append([q])
            for span in spans:
                t0=min(q[1]for q in span);t1=max(q[2]for q in span)
                if(t1-t0)*scale<shortest:continue
                weight=sum(q[5]for q in span)
                c=sum(q[0]*q[5]for q in span)/weight;pen=sum(q[4]*q[5]for q in span)/weight
                lines.append({'u':u,'n':n,'c':c,'t0':t0,'t1':t1,'pen':pen,'keys':{q[3]for q in span},
                              'geometry':LineString([(u[0]*t0+n[0]*c,u[1]*t0+n[1]*c),(u[0]*t1+n[0]*c,u[1]*t1+n[1]*c)])})
    return lines


def _point(frame,t,o):
    u,n=frame
    return (u[0]*t+n[0]*o,u[1]*t+n[1]*o)


def _pairs(lines,scale,rules):
    """Parallel line pairs at a wall thickness that overlap long enough: (i, j, lo, hi, d_lo, d_hi) in the frame of line i."""
    tree=STRtree([line['geometry']for line in lines]);reach=rules['thickness_max_mm']/scale
    result=[]
    for i,first in enumerate(lines):
        u,n=first['u'],first['n']
        for j in sorted(int(q)for q in tree.query(first['geometry'].buffer(reach))):
            if j<=i:continue
            second=lines[j]
            if abs(u[0]*second['u'][1]-u[1]*second['u'][0])>rules['parallel_sin_tolerance']:continue
            if abs(first['pen']-second['pen'])>rules['pen_max_difference_pt']:continue
            ends=[(p[0]*u[0]+p[1]*u[1],p[0]*n[0]+p[1]*n[1])for p in second['geometry'].coords]
            (ta,oa),(tb,ob)=ends[0],ends[-1]
            if abs(tb-ta)<1e-9:continue
            lo=max(first['t0'],min(ta,tb));hi=min(first['t1'],max(ta,tb))
            if(hi-lo)*scale<rules['overlap_min_mm']:continue
            offset=lambda t:oa+(ob-oa)*(t-ta)/(tb-ta)
            d_lo=offset(lo)-first['c'];d_hi=offset(hi)-first['c']
            if d_lo*d_hi<=0 or abs(d_lo-d_hi)*scale>rules['thickness_drift_max_mm']:continue
            thickness=abs(d_lo+d_hi)/2*scale
            if not rules['thickness_min_mm']<=thickness<=rules['thickness_max_mm']:continue
            result.append((i,j,lo,hi,d_lo,d_hi))
    return result


def _interior_reason(band_frame,band,lo,hi,c,d_lo,d_hi,ink,ink_tree,scale,rules):
    """None when the interior is empty enough; otherwise the reason it is not."""
    inset=rules['interior_inset_mm']/scale;end=rules['end_inset_mm']/scale
    if hi-lo<=2*end:return None
    sign=1 if d_lo>0 else-1
    d=lambda t:d_lo+(d_hi-d_lo)*(t-lo)/(hi-lo)
    a,b=lo+end,hi-end
    inner=Polygon([_point(band_frame,a,c+sign*inset),_point(band_frame,b,c+sign*inset),
                   _point(band_frame,b,c+d(b)-sign*inset),_point(band_frame,a,c+d(a)-sign*inset)])
    if not inner.is_valid or inner.is_empty:return None
    wide=band.buffer(rules['passing_ink_margin_mm']/scale);parallel_offsets=[];zone=rules['end_cut_zone_mm']/scale
    u,n=band_frame
    for index in sorted(int(q)for q in ink_tree.query(inner)):
        geometry,color=ink[index]
        if not geometry.intersects(inner):continue
        for part in get_parts(geometry.intersection(inner)):
            if part.geom_type!='LineString'or part.length*scale<rules['ink_min_length_mm']:continue
            if _is_black(color,rules):
                # A short black line across the strip near its end is the jamb of a doorway or a seam of the partition, not a third face.
                p,q=part.coords[0],part.coords[-1];length=math.dist(p,q)
                if length>1e-12 and abs((q[0]-p[0])*u[1]-(q[1]-p[1])*u[0])/length>=rules['end_cut_perpendicular_sin_min']\
                        and geometry.length*scale<=rules['end_cut_length_factor_max']*abs(d_lo+d_hi)/2*scale+2*rules['contact_tolerance_mm']:
                    at=(p[0]*u[0]+p[1]*u[1]+q[0]*u[0]+q[1]*u[1])/2
                    if at-lo<=zone or hi-at<=zone:continue
                return 'inner_black_ink'
            if geometry.difference(wide).length*scale>=rules['passing_ink_min_mm']:continue
            p,q=part.coords[0],part.coords[-1];length=math.dist(p,q)
            if length<1e-12:continue
            cross=abs((q[0]-p[0])*u[1]-(q[1]-p[1])*u[0])/length
            if cross>rules['axis_parallel_sin_tolerance']:return 'inner_hatch_ink'
            parallel_offsets.append((p[0]*n[0]+p[1]*n[1]-c)/(d_lo+d_hi)*2)
    if not parallel_offsets:return None
    parallel_offsets.sort();clusters=1
    for x,y in zip(parallel_offsets,parallel_offsets[1:]):
        if(y-x)*abs(d_lo+d_hi)/2*scale>rules['axis_ink_cluster_mm']:clusters+=1
    if clusters>rules['axis_ink_max_clusters']:return 'inner_parallel_ink'
    if abs(sum(parallel_offsets)/len(parallel_offsets)-.5)>rules['axis_ink_center_share_max']:return 'inner_parallel_ink'
    return None


def _cap_positions(frame,band_c,lo,hi,d_lo,d_hi,pen,lines,line_tree,scale,rules):
    """Positions t (in the frame of the pair) of the lines that close the band across its thickness, sorted and merged.

    A cap is a black line of the wall pen perpendicular to the faces that covers the whole thickness at its position (it may run on
    past the faces: the face of a crossing wall closes the strip as well)."""
    u,n=frame;tolerance=rules['short_closed_tolerance_mm']/scale
    band=Polygon([_point(frame,lo,band_c),_point(frame,hi,band_c),_point(frame,hi,band_c+d_hi),_point(frame,lo,band_c+d_lo)])
    positions=[]
    for index in sorted(int(q)for q in line_tree.query(band.buffer(tolerance))):
        other=lines[index]
        if abs(u[0]*other['u'][0]+u[1]*other['u'][1])>rules['short_closed_perpendicular_cos_max']:continue
        if abs(pen-other['pen'])>rules['pen_max_difference_pt']:continue
        p,q=other['geometry'].coords[0],other['geometry'].coords[-1]
        t=(p[0]*u[0]+p[1]*u[1]+q[0]*u[0]+q[1]*u[1])/2
        if not lo-tolerance<=t<=hi+tolerance:continue
        t=min(max(t,lo),hi)
        d=d_lo+(d_hi-d_lo)*(t-lo)/(hi-lo)
        reach=sorted((p[0]*n[0]+p[1]*n[1],q[0]*n[0]+q[1]*n[1]))
        side=sorted((band_c,band_c+d))
        if reach[0]<=side[0]+tolerance and reach[1]>=side[1]-tolerance:positions.append((t,other))
    positions.sort(key=lambda q:q[0]);merged=[]
    for t,other in positions:
        if merged and t-merged[-1][0]<=tolerance:merged[-1][1].append(other)
        else:merged.append((t,[other]))
    return merged


def _short_closed(lines,ink_rows,ink_tree,fill_geometries,fill_tree,claimed,accepted_bands,scale,rules,trace=None):
    """Closed black rectangles 100-250 mm long between two parallel faces of the wall pen: piers between a wall and a door jamb.

    lines: black wall-pen lines down to short_closed_cap_min_mm (caps are as short as the thickness).
    Returns (rows shaped like the long strips, diagnostics). Every rectangle needs four drawn sides, an empty interior, no fill,
    no claimed material and no accepted strip under it, and an end within short_closed_contact_mm of claimed material or of an
    accepted long strip. Free standing rectangles are furniture or equipment and are rejected."""
    R=rules;rejected=collections.Counter();rows=[]
    shortest=R['short_closed_min_length_mm']-.01  # a drawn length of exactly the minimum may come out a hair short after the float arithmetic
    faces=[q for q in lines if(q['t1']-q['t0'])*scale>=shortest]
    short_rules={**R,'overlap_min_mm':shortest,'thickness_min_mm':R['short_closed_thickness_min_mm'],
                 'thickness_max_mm':R['short_closed_thickness_max_mm']}
    pairs=_pairs(faces,scale,short_rules)
    line_tree=STRtree([q['geometry']for q in lines])
    claimed_prepared=prep(claimed)if claimed is not None and not claimed.is_empty else None
    claimed_near=claimed.buffer(R['face_along_material_mm']/scale)if claimed_prepared is not None else None
    claimed_near_prepared=prep(claimed_near)if claimed_near is not None else None
    accepted_union=unary_union(accepted_bands)if accepted_bands else None
    contact=R['short_closed_contact_mm']/scale;inset=R['short_closed_interior_inset_mm']/scale
    pieces=[]
    for i,j,lo,hi,d_lo,d_hi in pairs:
        first=faces[i];frame=(first['u'],first['n']);c=first['c']
        caps=_cap_positions(frame,c,lo,hi,d_lo,d_hi,first['pen'],lines,line_tree,scale,R)
        # The overlap ends of the pair are ends too: one without a cap is an elbow (the wall turns away there), allowed only on a rectangle
        # that is closed at the other end and leans on a structure there.
        bounds=[(lo,None),*caps,(hi,None)]if caps else[]
        for (a,cap_a),(b,cap_b) in zip(bounds,bounds[1:]):
            length=(b-a)*scale
            if length<shortest or length>=R['short_closed_max_length_mm']:continue
            if cap_a is None and cap_b is None:continue
            d=lambda t:d_lo+(d_hi-d_lo)*(t-lo)/(hi-lo)
            band=Polygon([_point(frame,a,c),_point(frame,b,c),_point(frame,b,c+d(b)),_point(frame,a,c+d(a))])
            if not band.is_valid or band.is_empty:continue
            pieces.append({'i':i,'j':j,'a':a,'b':b,'da':d(a),'db':d(b),'band':band,'caps':(cap_a or[])+(cap_b or[]),'open_ends':[cap_a is None,cap_b is None],'length':length,'frame':frame,'c':c})
    # The same rectangle reached through a doubled face is kept once.
    pieces.sort(key=lambda q:(-q['length'],q['a']));kept=[];taken=None
    for item in pieces:
        if taken is not None and item['band'].intersection(taken).area>.5*item['band'].area:rejected['duplicate']+=1;continue
        kept.append(item);taken=item['band']if taken is None else taken.union(item['band'])
    nominals=R['nominal_thickness_mm'];length_by_thickness=collections.Counter();total=0
    for item in kept:
        band=item['band'];frame=item['frame'];c=item['c'];a,b=item['a'],item['b']
        def reject(reason):
            rejected[reason]+=1
            if trace is not None:trace.append((band,'short_'+reason))
        thickness=abs(item['da']+item['db'])/2*scale
        if band.area*scale*scale<R['short_closed_min_area_mm2']:reject('too_small');continue
        # Any ink inside is a third line or a hatch: the strip is another object. Only a line that runs through (a grid axis) is not its own.
        inner=band.buffer(-inset,join_style=2)
        if inner.is_empty:reject('too_small');continue
        wide=band.buffer(R['passing_ink_margin_mm']/scale);inked=False
        for index in sorted(int(q)for q in ink_tree.query(inner)):
            geometry,_=ink_rows[index]
            if not geometry.intersects(inner)or geometry.intersection(inner).length*scale<R['ink_min_length_mm']:continue
            if geometry.difference(wide).length*scale>=R['passing_ink_min_mm']:continue
            inked=True;break
        if inked:reject('inner_ink');continue
        if fill_tree is not None and any(g.area<=R['filled_area_ratio_max']*band.area and band.intersection(g).area>=R['filled_overlap_min']*band.area
                                         for g in(fill_geometries[int(q)]for q in fill_tree.query(band))):
            reject('filled');continue
        if claimed_prepared is not None and claimed_prepared.intersects(band)and band.intersection(claimed).area>R['claimed_overlap_max']*band.area:
            reject('overlaps_claimed');continue
        if accepted_union is not None and band.intersection(accepted_union).area>.5*band.area:reject('overlaps_accepted_strip');continue
        if claimed_near is not None:
            sides=(LineString([_point(frame,a,c),_point(frame,b,c)]),LineString([_point(frame,a,c+item['da']),_point(frame,b,c+item['db'])]))
            if any(claimed_near_prepared.intersects(side)and side.intersection(claimed_near).length>R['face_along_material_share_max']*side.length for side in sides):
                reject('face_along_material');continue
        region=band if claimed_prepared is None else band.difference(claimed)
        if region.is_empty or region.area*scale*scale<R['short_closed_min_area_mm2']or region.buffer(-R['added_min_width_mm']/2/scale).is_empty:
            reject('too_small');continue
        ends=[LineString([_point(frame,t,c),_point(frame,t,c+d)])for t,d in((a,item['da']),(b,item['db']))]
        supported=[None,None]
        for end,segment in enumerate(ends):
            if claimed_prepared is not None and claimed.distance(segment)<=contact:supported[end]='material'
            elif accepted_union is not None and accepted_union.distance(segment)<=contact:supported[end]='strip'
        if not any(supported)or any(end_open and not how for end_open,how in zip(item['open_ends'],supported)):reject('no_contact');continue
        if trace is not None:trace.append((band,'short_accepted'))
        sources=sorted(faces[item['i']]['keys']|faces[item['j']]['keys']|{key for cap in item['caps']for key in cap['keys']})
        nearest=min(nominals,key=lambda q:abs(q-thickness))
        nominal=nearest if abs(nearest-thickness)<=R['nominal_tolerance_mm']else None
        rows.append({'source_path':sources[0][0],'source_boundary_parts':[list(q)for q in sources],
            'geometry':mapping(region),'fill':None,'hatch_lines':[],'boundary_support_fraction':1,
            'nominal_width_mm':nominal,'measured_short_side_mm':thickness,'strip_length_mm':item['length'],
            'strip_angle_deg':math.degrees(math.atan2(frame[0][1],frame[0][0]))%180,'contact_ends':supported,
            'geometry_source':'source_black_closed_short_rectangle_without_fill_or_hatch','template_id':R['id'],
            'material':R['material'],'quantity_release_allowed':False})
        length_by_thickness[str(nominal if nominal is not None else round(thickness))]+=item['length'];total+=item['length']
    return rows,{'status':'source_black_closed_short_rectangles','candidates':len(rows),'face_lines':len(faces),'face_pairs':len(pairs),
                 'rectangles_between_caps':len(pieces),'rejected':dict(rejected),'length_mm':total,'length_mm_by_thickness':dict(length_by_thickness)}


def _short_polygons(lines,ink_rows,ink_tree,fill_geometries,fill_tree,claimed,taken,scale,rules,trace=None):
    """Closed stepped outlines (5-8 right-angle vertices) of black wall-pen lines at a doorway: a jamb step drawn without fill.

    lines: black wall-pen lines down to short_polygon_line_min_mm. taken: polygons of the accepted strips (long, short rectangles).
    Returns (rows shaped like the long strips, diagnostics). Free standing outlines (furniture, equipment) have no contact and are rejected."""
    R=rules;rejected=collections.Counter();rows=[]
    if not lines:return rows,{'status':'source_black_closed_stepped_outlines','candidates':0,'faces':0,'rejected':{},'length_mm':0,'length_mm_by_thickness':{}}
    reach=R['short_closed_tolerance_mm']/scale
    segments=[]
    for line in lines:
        (ax,ay),(bx,by)=line['geometry'].coords[0],line['geometry'].coords[-1];u=line['u']
        segments.append(LineString([(ax-u[0]*reach,ay-u[1]*reach),(bx+u[0]*reach,by+u[1]*reach)]))
    line_tree=STRtree([q['geometry']for q in lines])
    claimed_prepared=prep(claimed)if claimed is not None and not claimed.is_empty else None
    taken_union=unary_union(taken)if taken else None
    contact=R['short_polygon_contact_mm']/scale;inset=R['short_polygon_interior_inset_mm']/scale
    area_min=R['short_polygon_area_min_mm2']/scale/scale;area_max=R['short_polygon_area_max_mm2']/scale/scale
    shrink_min=R['short_polygon_width_min_mm']/2/scale;shrink_max=R['short_polygon_width_max_mm']/2/scale
    simplify=.5/scale;ortho=math.radians(R['short_polygon_ortho_deg']);faces=list(polygonize(unary_union(segments)))
    total=0;length_by_thickness=collections.Counter()
    for face in faces:
        if face.area<area_min or face.area>area_max:continue
        def reject(reason):
            rejected[reason]+=1
            if trace is not None:trace.append((face,'polygon_'+reason))
        outline=face.simplify(simplify,preserve_topology=True)
        if outline.geom_type!='Polygon'or outline.interiors:reject('has_holes');continue
        corners=list(outline.exterior.coords)[:-1]
        if len(corners)<=4:continue  # a rectangle is the short_closed path
        if len(corners)>R['short_polygon_max_vertices']:reject('too_many_vertices');continue
        edges=[(corners[i],corners[(i+1)%len(corners)])for i in range(len(corners))]
        longest=max(edges,key=lambda e:math.dist(*e));base=math.atan2(longest[1][1]-longest[0][1],longest[1][0]-longest[0][0])
        off_axis=lambda a,b:abs((math.atan2(b[1]-a[1],b[0]-a[0])-base+math.pi/4)%(math.pi/2)-math.pi/4)
        if any(off_axis(a,b)>ortho for a,b in edges):reject('not_right_angled');continue
        if face.buffer(-shrink_min,join_style=2).is_empty:reject('too_thin');continue
        if not face.buffer(-shrink_max,join_style=2).is_empty:reject('too_wide');continue
        inner=face.buffer(-inset,join_style=2)
        if inner.is_empty:reject('too_thin');continue
        wide=face.buffer(R['passing_ink_margin_mm']/scale);inked=False
        for index in sorted(int(q)for q in ink_tree.query(inner)):
            geometry,_=ink_rows[index]
            if not geometry.intersects(inner)or geometry.intersection(inner).length*scale<R['ink_min_length_mm']:continue
            if geometry.difference(wide).length*scale>=R['passing_ink_min_mm']:continue
            inked=True;break
        if inked:reject('inner_ink');continue
        if fill_tree is not None and any(g.area<=R['filled_area_ratio_max']*face.area and face.intersection(g).area>=R['filled_overlap_min']*face.area
                                         for g in(fill_geometries[int(q)]for q in fill_tree.query(face))):
            reject('filled');continue
        if claimed_prepared is not None and claimed_prepared.intersects(face)and face.intersection(claimed).area>R['claimed_overlap_max']*face.area:reject('overlaps_claimed');continue
        if taken_union is not None and face.intersection(taken_union).area>.5*face.area:reject('overlaps_accepted_strip');continue
        region=face if claimed_prepared is None else face.difference(claimed)
        if region.is_empty or region.area<area_min or region.geom_type!='Polygon':reject('too_small');continue
        touches=None
        if claimed_prepared is not None and claimed.distance(face)<=contact:touches='material'
        elif taken_union is not None and taken_union.distance(face)<=contact:touches='strip'
        if touches is None:reject('no_contact');continue
        sources=sorted({key for index in line_tree.query(face.buffer(reach))for key in lines[int(index)]['keys']if lines[int(index)]['geometry'].distance(face.exterior)<=reach})
        if not sources:reject('no_source');continue
        width=2*region.area/max(region.length,1e-9)*scale;length=region.area*scale*scale/max(width,1e-9)
        nearest=min(R['nominal_thickness_mm'],key=lambda q:abs(q-width))
        nominal=nearest if abs(nearest-width)<=R['nominal_tolerance_mm']else None
        if trace is not None:trace.append((face,'polygon_accepted'))
        rows.append({'source_path':sources[0][0],'source_boundary_parts':[list(q)for q in sources],
            'geometry':mapping(region),'fill':None,'hatch_lines':[],'boundary_support_fraction':1,
            'nominal_width_mm':nominal,'measured_short_side_mm':width,'strip_length_mm':length,
            'strip_angle_deg':math.degrees(base)%180,'contact_ends':[touches,None],
            'geometry_source':'source_black_closed_stepped_outline_without_fill_or_hatch','template_id':R['id'],
            'material':R['material'],'quantity_release_allowed':False})
        length_by_thickness[str(nominal if nominal is not None else round(width))]+=length;total+=length
    return rows,{'status':'source_black_closed_stepped_outlines','candidates':len(rows),'faces':len(faces),'rejected':dict(rejected),
                 'length_mm':total,'length_mm_by_thickness':dict(length_by_thickness)}


def detect(strokes,ink,fills,scale,claimed,window_parts=(),rules=None,trace=None):
    """Strips of unfilled double-line partitions.

    strokes: black stroke rows of the sheet with `color` and `dashes` added (as for hatched_face_strips).
    ink: every straight stroke of the crop (any colour) as {'points','color'}: what the interior is checked against.
    fills: non-white filled shapes of the crop (shapely geometries).
    claimed: geometry already taken as monolith, masonry or insulation.
    window_parts: (source_path, part) keys of window profile lines: they are not wall faces.
    trace: optional list that receives (band polygon, outcome) of every pair tested (for offline analysis of a sheet).
    Returns (rows shaped like hatched_face_strips rows, diagnostics)."""
    R=rules or RULES
    rejected=collections.Counter()
    sheet_pens=sheet_wall_pens(strokes,claimed,scale,R)if R['sheet_pen_statistics']else[]
    short_enabled=R.get('short_closed_enabled',False)
    all_lines=_lines(strokes,scale,R,set(window_parts),sheet_pens,min(R['line_min_mm'],R['short_closed_cap_min_mm'])if short_enabled else None)
    lines=[q for q in all_lines if(q['t1']-q['t0'])*scale>=R['line_min_mm']]if short_enabled else all_lines
    pairs=_pairs(lines,scale,R)
    ink_rows=[(LineString(row['points']),row.get('color'))for row in ink if len(row['points'])>=2]
    ink_rows=[(g,c)for g,c in ink_rows if g.length>0 and not(c is not None and min(c)>.95)]
    ink_tree=STRtree([g for g,_ in ink_rows])
    fill_geometries=list(fills);fill_tree=STRtree(fill_geometries)if fill_geometries else None
    claimed_prepared=prep(claimed)if claimed is not None and not claimed.is_empty else None
    claimed_near=claimed.buffer(R['face_along_material_mm']/scale)if claimed_prepared is not None else None
    claimed_near_prepared=prep(claimed_near)if claimed_near is not None else None
    candidates=[]
    for i,j,lo,hi,d_lo,d_hi in pairs:
        first=lines[i];frame=(first['u'],first['n']);c=first['c']
        band=Polygon([_point(frame,lo,c),_point(frame,hi,c),_point(frame,hi,c+d_hi),_point(frame,lo,c+d_lo)])
        if not band.is_valid or band.area*scale*scale<R['min_strip_area_mm2']:rejected['too_small']+=1;continue
        reason=_interior_reason(frame,band,lo,hi,c,d_lo,d_hi,ink_rows,ink_tree,scale,R)
        if reason:
            rejected[reason]+=1
            if trace is not None:trace.append((band,reason))
            continue
        if fill_tree is not None and any(g.area<=R['filled_area_ratio_max']*band.area and band.intersection(g).area>=R['filled_overlap_min']*band.area
                                         for g in(fill_geometries[int(q)]for q in fill_tree.query(band))):
            rejected['filled']+=1
            if trace is not None:trace.append((band,'filled'))
            continue
        if claimed_prepared is not None and claimed_prepared.intersects(band) and band.intersection(claimed).area>R['claimed_overlap_max']*band.area:
            rejected['overlaps_claimed']+=1
            if trace is not None:trace.append((band,'overlaps_claimed'))
            continue
        # A face that runs along claimed material is the gap between a wall and a lining or an enclosure, not a free partition.
        if claimed_near is not None:
            sides=(LineString([_point(frame,lo,c),_point(frame,hi,c)]),LineString([_point(frame,lo,c+d_lo),_point(frame,hi,c+d_hi)]))
            if any(claimed_near_prepared.intersects(side)and side.intersection(claimed_near).length>R['face_along_material_share_max']*side.length for side in sides):
                rejected['face_along_material']+=1
                if trace is not None:trace.append((band,'face_along_material'))
                continue
        region=band if claimed_prepared is None else band.difference(claimed)
        if region.is_empty or region.area*scale*scale<R['min_strip_area_mm2']or region.buffer(-R['added_min_width_mm']/2/scale).is_empty:
            rejected['too_small']+=1;continue
        ends=[LineString([_point(frame,t,c),_point(frame,t,c+d)])for t,d in((lo,d_lo),(hi,d_hi))]
        candidates.append({'i':i,'j':j,'lo':lo,'hi':hi,'band':band,'region':region,'ends':ends,
                           'thickness':abs(d_lo+d_hi)/2*scale,'length':(hi-lo)*scale,'angle':math.degrees(math.atan2(first['u'][1],first['u'][0]))%180})
    # The same band reached through a doubled face is kept once: the longer one first.
    candidates.sort(key=lambda q:-q['length']);kept=[];taken=None
    for item in candidates:
        if taken is not None and item['band'].intersection(taken).area>.5*item['band'].area:rejected['duplicate']+=1;continue
        kept.append(item);taken=item['band']if taken is None else taken.union(item['band'])
    tolerance=R['contact_tolerance_mm']/scale
    claimed_zone=prep(claimed.buffer(tolerance))if claimed_prepared is not None else None
    line_tree=STRtree([line['geometry']for line in lines])
    support=collections.Counter()
    for item in kept:
        item['supported']=[None,None];own={item['i'],item['j']};zone=item['band'].buffer(tolerance)
        for end,segment in enumerate(item['ends']):
            reach=segment.buffer(tolerance)
            if claimed_zone is not None and claimed_zone.intersects(segment):item['supported'][end]='material';continue
            if R['contact_by_black_faces']:
                for q in line_tree.query(reach):
                    other=lines[int(q)]
                    if int(q)in own or other['geometry'].length*scale<R['contact_face_min_mm']or not other['geometry'].intersects(reach):continue
                    if other['geometry'].difference(zone).length*scale>=R['contact_face_beyond_mm']:item['supported'][end]='black_face';break
    # A strip leaning on an accepted neighbour is supported too: partitions of a flat touch each other more than they touch the walls.
    changed=True
    def accepted(item):
        return any(q is not None for q in item['supported'])
    while changed:
        changed=False
        neighbours=[q for q in kept if accepted(q)]
        if not neighbours:break
        tree=STRtree([q['band']for q in neighbours])
        for item in kept:
            if accepted(item):continue
            for end,segment in enumerate(item['ends']):
                if item['supported'][end]is not None:continue
                if any(neighbours[int(q)]is not item and neighbours[int(q)]['band'].distance(segment)<=tolerance for q in tree.query(segment.buffer(tolerance))):
                    item['supported'][end]='strip';changed=True
    rows=[];length_by_thickness=collections.Counter();total=0
    nominals=R['nominal_thickness_mm']
    for item in kept:
        if not accepted(item):
            rejected['no_contact']+=1
            if trace is not None:trace.append((item['band'],'no_contact'))
            continue
        if trace is not None:trace.append((item['band'],'accepted'))
        for how in item['supported']:
            if how:support[how]+=1
        first,second=lines[item['i']],lines[item['j']]
        sources=sorted(first['keys']|second['keys'])
        nearest=min(nominals,key=lambda q:abs(q-item['thickness']))
        nominal=nearest if abs(nearest-item['thickness'])<=R['nominal_tolerance_mm']else None
        rows.append({'source_path':sources[0][0],'source_boundary_parts':[list(q)for q in sources],
            'geometry':mapping(item['region']),'fill':None,'hatch_lines':[],'boundary_support_fraction':1,
            'nominal_width_mm':nominal,'measured_short_side_mm':item['thickness'],'strip_length_mm':item['length'],
            'strip_angle_deg':item['angle'],'contact_ends':item['supported'],
            'geometry_source':'source_black_parallel_faces_without_fill_or_hatch','template_id':R['id'],
            'material':R['material'],'quantity_release_allowed':False})
        length_by_thickness[str(nominal if nominal is not None else round(item['thickness']))]+=item['length']
        total+=item['length']
    short_variant=None
    if short_enabled:
        short_rows,short_variant=_short_closed(all_lines,ink_rows,ink_tree,fill_geometries,fill_tree,claimed,
            [item['band']for item in kept if accepted(item)],scale,R,trace)
        rows.extend(short_rows);total+=short_variant['length_mm']
        for key,length in short_variant['length_mm_by_thickness'].items():length_by_thickness[key]+=length
    diagnostics={'status':'source_black_unfilled_face_pair_strips','candidates':len(rows),'face_lines':len(lines),'face_pairs':len(pairs),
                 'strips_with_empty_interior':len(kept)+rejected['duplicate'],'rejected':dict(rejected),'contact_ends':dict(support),
                 'length_mm':total,'length_mm_by_thickness':dict(length_by_thickness),'window_part_faces_skipped':len(set(window_parts)),'sheet_wall_pens_pt':sheet_pens,
                 'material_assignment_verified':False}
    if short_variant is not None:diagnostics['short_closed']=short_variant
    if short_enabled and R.get('short_polygon_enabled',False):
        polygon_lines=_lines(strokes,scale,R,set(window_parts),sheet_pens,R['short_polygon_line_min_mm'])
        taken=[item['band']for item in kept if accepted(item)]+[shape(row['geometry'])for row in rows]
        polygon_rows,polygon_variant=_short_polygons(polygon_lines,ink_rows,ink_tree,fill_geometries,fill_tree,claimed,taken,scale,R,trace)
        rows.extend(polygon_rows)
        diagnostics['short_polygons']=polygon_variant;diagnostics['candidates']=len(rows)
        diagnostics['length_mm']+=polygon_variant['length_mm']
        for key,length in polygon_variant['length_mm_by_thickness'].items():diagnostics['length_mm_by_thickness'][key]=diagnostics['length_mm_by_thickness'].get(key,0)+length
    return rows,diagnostics


def drop_closed_door_leaves(rows,doors,scale,variant,rules=None):
    """Rows without the strips that are a closed door leaf; the diagnostics `variant` is updated in place.

    Doors are found after the strips (their hosts include the strips), so this runs once the doors are known. The closed leaf
    of a swing door runs from the hinge to the far end of the swing arc and is as long as the arc radius: a strip that covers that
    segment and is as long as the radius is the leaf drawn as a pair of faces. A partition beside a door is longer or shorter."""
    R=rules or RULES
    leaves=[]
    for door in doors:
        hinge=(door['center_mm'][0]/scale,-door['center_mm'][1]/scale)
        for end in door['endpoints_mm']:
            leaves.append((LineString([hinge,(end[0]/scale,-end[1]/scale)]),door['radius_mm']))
    if not leaves:return list(rows),0
    tree=STRtree([q[0]for q in leaves]);reach=R['door_leaf_cover_mm']/scale;kept=[]
    for row in rows:
        region=shape(row['geometry']);wide=region.buffer(reach)
        is_leaf=any(abs(row['strip_length_mm']-leaves[int(q)][1])<=R['door_leaf_length_tolerance_mm']
                    and wide.intersection(leaves[int(q)][0]).length>=R['door_leaf_cover_share_min']*leaves[int(q)][0].length
                    for q in tree.query(wide))
        if not is_leaf:kept.append(row)
    dropped=len(rows)-len(kept)
    if dropped:
        variant['rejected']['closed_door_leaf']=variant['rejected'].get('closed_door_leaf',0)+dropped
        variant['candidates']=len(kept)
        by_thickness=collections.Counter()
        for row in kept:by_thickness[str(row['nominal_width_mm']if row['nominal_width_mm']is not None else round(row['measured_short_side_mm']))]+=row['strip_length_mm']
        variant['length_mm_by_thickness']=dict(by_thickness);variant['length_mm']=sum(by_thickness.values())
    return kept,dropped
