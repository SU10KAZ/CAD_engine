"""Source-bound semantic candidates for one full vector plan, without new finishes."""
from __future__ import annotations
import collections
import gzip
import json
import math
from pathlib import Path
import pipeline as p
from report_layout import artifact_path
from shapely.geometry import Polygon,LineString,Point,box,mapping,shape
from shapely.ops import unary_union,polygonize
from shapely.strtree import STRtree
from shapely import get_parts
from facade_cladding import match_panels,TEMPLATE
from area_geometry import area_part

OUT=p.ROOT/'08_PDF_проход_v2'


def polygon_parts(geometry):
    if geometry.is_empty:return []
    if geometry.geom_type=='Polygon':return [geometry]
    return [part for part in getattr(geometry,'geoms',[])if part.geom_type=='Polygon'and part.area>1e-10]


def pdf_fill_region(paths,even_odd=False):
    """Honor compound fill winding; a nested hole must not become wall material."""
    rings=[];invalid=False
    for points in paths:
        if len(points)<4:continue
        if any(not math.isfinite(v)for pt in points for v in pt):raise ValueError('Non-finite source fill coordinates')
        poly=Polygon(points)
        if not poly.is_valid:invalid=True;continue
        if poly.area<1e-10:continue
        signed=sum(a[0]*b[1]-b[0]*a[1]for a,b in zip(points,points[1:]+points[:1]))
        rings.append((poly,1 if signed>0 else -1))
    if invalid:return winding_fill_faces(paths,even_odd)
    if not rings:return Polygon()
    # Most source underlays have disjoint paths. Preserve them exactly.
    if len(rings)==1:return rings[0][0]
    result=[]
    for face in polygonize(unary_union([poly.boundary for poly,sign in rings])):
        point=face.representative_point();owners=[sign for poly,sign in rings if poly.covers(point)]
        if (len(owners)%2 if even_odd else sum(owners)!=0):result.append(face)
    return unary_union(result)


def winding_fill_faces(paths,even_odd=False):
    """Node source segments and retain only faces selected by source winding.

    No coordinate is offset, snapped or buffered. Crossing/self-touching paths
    are evaluated as drawn, rather than repaired into an arbitrary polygon.
    """
    closed=[]
    for points in paths:
        if len(points)<4:continue
        ring=list(points)
        if ring[0]!=ring[-1]:ring.append(ring[0])
        closed.append(ring)
    segments=[LineString([a,b])for ring in closed for a,b in zip(ring,ring[1:])if a!=b]
    result=[]
    for face in polygonize(unary_union(segments)):
        pnt=face.representative_point();x,y=pnt.x,pnt.y;winding=0
        for ring in closed:
            for (ax,ay),(bx,by)in zip(ring,ring[1:]):
                cross=(bx-ax)*(y-ay)-(x-ax)*(by-ay)
                if ay<=y<by and cross>0:winding+=1
                elif by<=y<ay and cross<0:winding-=1
        if (winding%2!=0)if even_odd else(winding!=0):result.append(face)
    return unary_union(result)


class StrokeIndex:
    def __init__(self,items):
        self.items=items
        self.shapes=[LineString(item['points'])for item in items]
        self.tree=STRtree(self.shapes)

    def clips(self,region,minimum_length=1e-8):
        output=[]
        for index in self.tree.query(region):
            index=int(index);item=self.items[index];cut=self.shapes[index].intersection(region)
            pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
            for piece in pieces:
                if piece.length>=minimum_length:output.append({**item,'points':list(piece.coords)})
        return output

    def support(self,boundary,tolerance):
        if boundary is None:raise ValueError('Boundary is missing: pass the boundary of an area (area_geometry.area_part)')
        pieces=self.clips(boundary.buffer(tolerance))
        return unary_union([LineString(item['points'])for item in pieces]).length if pieces else 0


class WallCore:
    """Wall region shrunk by .0001 once, with an index over its polygons: length of a line inside it without scanning the whole region."""
    def __init__(self,wall_region):
        self.parts=[part for part in get_parts(wall_region.buffer(-.0001))if part.geom_type=='Polygon']
        self.tree=STRtree(self.parts)

    def inside_length(self,line):
        return sum(line.intersection(self.parts[int(i)]).length for i in self.tree.query(line))


def thin_contour_candidates(wall_region,contour_tree,scale):
    """Source contours 4..40 mm outside a long axis-parallel face of the wall region: uncertain candidates, never plaster."""
    thin_candidates=[];seen=set();material_edges=[];core=None
    from verify_dwg import canonical_line
    for region in polygon_parts(wall_region):
        for ring in [region.exterior,*region.interiors]:
            pts=list(ring.coords)
            for a,b in zip(pts,pts[1:]):
                if math.dist(a,b)*scale<400:continue
                if abs(a[0]-b[0])*scale<.2 or abs(a[1]-b[1])*scale<.2:material_edges.append((a,b))
    for a,b in material_edges:
        axis=0 if abs(a[0]-b[0])>=abs(a[1]-b[1])else 1;normal=1-axis
        lo,hi=sorted((a[axis],b[axis]));face=(a[normal]+b[normal])/2
        band=LineString([a,b]).buffer(41/scale)
        for index in contour_tree.tree.query(band):
            item=contour_tree.items[int(index)]
            for first,second in zip(item['points'],item['points'][1:]):
                if abs(first[normal]-second[normal])*scale>.2:continue
                value=(first[normal]+second[normal])/2;gap=abs(value-face)*scale
                start,end=max(lo,min(first[axis],second[axis])),min(hi,max(first[axis],second[axis]))
                if not 4<=gap<=40 or(end-start)*scale<400:continue
                points=([(start,value),(end,value)]if axis==0 else[(value,start),(value,end)])
                line=LineString(points)
                if core is None:core=WallCore(wall_region)
                if core.inside_length(line)>line.length*.1:continue
                # Keep the uncertainty; a parallel contour does not identify plaster.
                key=canonical_line([(x*scale,y*scale)for x,y in points])
                if key in seen:continue
                seen.add(key);thin_candidates.append({'points':points,'gap_mm':gap,'source_path':item['source_path'],
                    'part':item['part'],'material':'unidentified','assign_as_plaster':False})
    return thin_candidates


def cross_hatch(lines,scale):
    positive=negative=0
    for item in lines:
        pts=item['points']if isinstance(item,dict)else item
        for a,b in zip(pts,pts[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1]
            if min(abs(dx),abs(dy))*scale>10:
                if dx*dy>0:positive+=1
                else:negative+=1
    return positive>=2 and negative>=2


def balanced_cross_hatch(lines,scale):
    lengths=[0.0,0.0];counts=[0,0];segments=[[],[]]
    for item in lines:
        points=item['points']
        for a,b in zip(points,points[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)*scale
            if length>=30 and min(abs(dx),abs(dy))>0 and .8<abs(dx/dy)<1.25:
                k=int(dx*dy>0);lengths[k]+=length;counts[k]+=1;segments[k].append(LineString([a,b]))
    fraction=min(lengths)/max(sum(lengths),1)
    if not(min(counts)>=2 and min(lengths)>=80 and fraction>=.2):return False
    # Masonry texture triangles meet at endpoints. Insulation diagonals cross
    # in their interiors; color and two directions alone are insufficient.
    tree=STRtree(segments[0])
    crossings=sum(len(tree.query(line,predicate='crosses'))for line in segments[1])
    return crossings>=3


def select_insulation(white_fills,opaque_candidates,hatch_index,scale):
    panels=[]
    for item in opaque_candidates:
        poly=shape(item['geometry'])
        if poly.geom_type!='Polygon':continue
        r=poly.minimum_rotated_rectangle
        pts=list(r.exterior.coords);length=max(math.dist(a,b)for a,b in zip(pts,pts[1:]))
        width=min(math.dist(a,b)for a,b in zip(pts,pts[1:]))
        if 30<=width*scale<=120 and length*scale>=150 and length/width>=3:panels.append(poly)
    panel_tree=STRtree(panels);result=[]
    for item in white_fills:
        poly=shape(item['geometry'])
        near=False
        for index in panel_tree.query(poly.buffer(35/scale)):
            panel=panels[int(index)]
            if poly.distance(panel)*scale>35:continue
            bounds=panel.bounds;axis=0 if bounds[2]-bounds[0]>=bounds[3]-bounds[1]else 1
            a,b=bounds[axis],bounds[axis+2];c,d=poly.bounds[axis],poly.bounds[axis+2]
            if min(b,d)-max(a,c)>=(b-a)*.5 and d-c<=(b-a)*1.2:near=True;break
        lines=hatch_index.clips(poly,3/scale)
        effective_width=2*poly.area/max(poly.length,1e-9)*scale
        balanced=35<=effective_width<=300 and balanced_cross_hatch(lines,scale)
        if len(lines)>=4 and((near and cross_hatch(lines,scale))or balanced):
            result.append({**item,'hatch_lines':lines,
                           'classification_evidence':'facade_cladding_adjacency_and_cross_hatch'if near else'balanced_cross_hatch_in_internal_wall_underlay'})
    return result


def analyze(include_finishes=True, *, view_context=None, window_bays=None, persist=True):
    """Analyze a source view; transfer calls must supply its own facade evidence.

    The legacy no-argument entry keeps its historical pilot inputs. New views
    never inherit pilot coordinates, facade geometry, reviews or CAD files.
    """
    if view_context is not None and window_bays is None:
        raise ValueError('A new view requires independently detected window_bays')
    source=p.source();source_sha=p.digest(source);pdf=p.fitz.open(source)
    context=view_context or {}
    page_number=context.get('pdf_page',57);page=pdf[page_number-1]
    crop_values=context.get('crop_pdf_display_pt',tuple(page.rect))
    drawings=page.get_drawings();crop=p.fitz.Rect(crop_values);crop_shape=box(*crop_values)
    if view_context is None:
        record=json.loads(p.REGISTER.read_text(encoding='utf-8'))[56];view=record['views'][0]
    else:
        view=context
    scale=view['calibration']['mm_per_pdf_point']
    if not math.isfinite(scale) or scale<=0:raise ValueError('A positive source-bound scale is required')
    from material_profiles import select_profile,shaft_labels
    words=page.get_text('words');profile,profile_evidence=select_profile(drawings,words,page,crop,scale)
    def gray_in(color,values):return any(p.isgray(color,value)for value in values)
    hatch_grays=profile['masonry_hatch_gray'];concrete_hatch_grays=profile['concrete_hatch_gray'];alternate_grays=profile['alternate_boundary_gray']
    from pdf_graphics_state import fill_region as clipped_fill,clip_strokes
    fills=[];errors=[];hatches=[];concrete_hatches=[];wall_strokes=[];black_strokes=[];alternate_boundary_strokes=[];winding_resolved=[];fill_clip_corrections=[];degenerate_geometry=[]
    geometry={}
    def paths(sid):
        if sid not in geometry:
            geometry[sid]=[{'points':[(v.x,-v.y)for v in path.flattening(distance=.2/scale,segments=3)],
                            'part':n,'closed':path.is_closed}for n,path in enumerate(p.path_parts(page,drawings[sid],1,(0,0)))]
        return geometry[sid]
    print('full plan: indexing source fills and strokes',flush=True)
    from recognition_progress import report as report_progress
    for sid,d in enumerate(drawings):
        if sid%1000==0:report_progress('Чтение контуров PDF',sid,len(drawings))
        rect=p.displayed_rect(page,d['rect'])
        if not p.overlaps(crop,rect):continue
        if d['type']in('f','fs'):
            try:
                raw_paths=[part['points']for part in paths(sid)]
                winding=any(len(points)>=4 and not Polygon(points).is_valid for points in raw_paths)
                region=pdf_fill_region(raw_paths,d.get('even_odd',False))
                region,clip_evidence=clipped_fill(page,sid,region)
                region=region.intersection(crop_shape)
                if clip_evidence:fill_clip_corrections.append({'source_path':sid,**clip_evidence})
                if winding:winding_resolved.append(sid)
                region,dropped=area_part(region)
                if dropped:degenerate_geometry.append({'stage':'source_fill','source_path':sid,'dropped_parts':dropped,
                    'kept_area_pdf_pt2':region.area,'action':'zero_area_parts_dropped'if not region.is_empty else'fill_skipped_no_area'})
                if not region.is_empty:
                    fills.append({'source_path':sid,'fill':list(d['fill']),'geometry':mapping(region),
                                  **({'source_fill_evaluation':'source_segment_noding_and_winding_rule'}if winding else{}),
                                  **({'source_clip_evidence':clip_evidence}if clip_evidence else{}),
                                  'source_crosses_crop':not crop.contains(rect)})
            except ValueError as error:errors.append({'source_path':sid,'error':str(error)})
        if d['type']not in('s','fs'):continue
        color=d.get('color');width=d.get('width')or 0
        if not gray_in(color,(0,*hatch_grays,*concrete_hatch_grays,*alternate_grays)):continue
        for part in clip_strokes(page,sid,paths(sid),mm_scale=scale):
            if len(part['points'])<2:continue
            item={'source_path':sid,'part':part['part'],'points':part['points'],'closed':part['closed'],'width_pdf_pt':width,
                **{k:part[k]for k in('source_clip_evidence','native_part')if k in part}}
            if gray_in(color,hatch_grays):hatches.append(item)
            elif gray_in(color,concrete_hatch_grays):concrete_hatches.append(item)
            elif gray_in(color,alternate_grays):alternate_boundary_strokes.append(item)
            elif p.isgray(color,0):
                black_strokes.append(item)
                if .27<=width<=1 and d.get('dashes')in(None,'[] 0','[ ] 0'):wall_strokes.append(item)
    hatch_index=StrokeIndex(hatches);wall_index=StrokeIndex(wall_strokes)
    white=[item for item in fills if p.isgray(item['fill'],1)]
    concrete=[item for item in fills if gray_in(item['fill'],profile['monolith_fill_gray'])]
    shaft_items=[item for item in fills if gray_in(item['fill'],profile['shaft_fill_gray'])and not gray_in(item['fill'],profile['monolith_fill_gray'])]
    # Monolith and shaft fills are structure/service marks, never facade cladding or insulation candidates.
    structural_ids={id(item)for item in concrete}|{id(item)for item in shaft_items}
    opaque=[item for item in fills if .05<max(item['fill'])<.65 and id(item)not in structural_ids]
    shafts=[{**item,'labels':shaft_labels(shape(item['geometry']).bounds,words,page,profile)}for item in shaft_items]
    concrete_union,_=area_part(unary_union([shape(item['geometry'])for item in concrete]))
    print(f'full plan: {len(white)} white underlays; {len(concrete)} monolith fills; facade classification',flush=True)
    insulation=select_insulation(white,opaque,hatch_index,scale)
    if not hatches:
        # The same crossed insulation convention is printed in black on
        # underground plans. Triangular masonry strokes only meet at their
        # endpoints and must not pass balanced_cross_hatch's interior test.
        black_insulation=select_insulation(white,[],StrokeIndex(black_strokes),scale)
        known={q['source_path']for q in insulation}
        for q in black_insulation:
            if q['source_path']in known:continue
            g,dropped=area_part(shape(q['geometry']).difference(concrete_union))
            if dropped:degenerate_geometry.append({'stage':'black_insulation_region','source_path':q['source_path'],'dropped_parts':dropped,
                'kept_area_pdf_pt2':g.area,'action':'zero_area_parts_dropped'if not g.is_empty else'region_skipped_no_area'})
            ink=unary_union([LineString(r['points'])for r in q['hatch_lines']])
            if g.is_empty or ink.length*scale/max(g.area*scale**2,1e-12)<.002:continue
            if g.difference(ink.buffer(300/scale)).area>max(1/scale**2,g.area*.005):continue
            insulation.append({**q,'geometry':mapping(g),'classification_evidence':'independent_black_diagonals_cross_in_interiors; native_white_insulation_candidate',
                'template_id':'native-black-crossed-insulation-v1','material_confirmed':False,'quantity_release_allowed':False})
    insulation_union,_=area_part(unary_union([shape(item['geometry'])for item in insulation]))
    # Monolith and insulation already claimed; detectors below exclude them. Empty area is Polygon(), never a collection without boundary.
    excluded_material,_=area_part(unary_union([concrete_union,insulation_union]))
    window=({'bays':window_bays}if window_bays is not None else
            json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8')))
    profiles={};screens={};shared={}
    from verify_dwg import canonical_line
    for bay in window['bays']:
        if bay['status']not in('profile_template_matched','lamella_screen_candidate'):continue
        for part in bay['parts']:
            points=part['points_pdf_pt'];key=canonical_line([(x*scale,y*scale)for x,y in points])
            target=(shared if part['physical_role']=='shared_window_screen_junction'else
                    screens if bay['status']=='lamella_screen_candidate'else profiles)
            entry=target.setdefault(key,{'points':points,'owners':[],'source_parts':[],'role':part['physical_role']})
            entry['owners'].append(bay['id']);entry['source_parts']+=part['source_parts']
    ins_lines=[item['points']for region in insulation for item in region['hatch_lines']]
    candidates=[]
    for item in opaque:
        region=shape(item['geometry'])
        if region.geom_type=='Polygon':candidates.append({'source_path':item['source_path'],'fill':item['fill'],'points':list(region.exterior.coords)})
    cladding=match_panels(candidates,ins_lines,[item['points']for item in profiles.values()],scale,TEMPLATE)
    cladding_union=unary_union([Polygon(item['points'])for item in cladding])
    seed_color=(context['cladding_reference_color']if view_context is not None else
        json.loads((p.ROOT/'06_Справочник_элементов/Ревью_стен/У1_облицовка_геометрия.json').read_text(encoding='utf-8'))['components'][0]['fill'])
    references=[item for item in opaque if max(abs(a-b)for a,b in zip(item['fill'],seed_color))<.02]
    cladding_missing=sorted({item['source_path']for item in references}-{item['source_path']for item in cladding})
    print(f'full plan: cladding {len(cladding)}/{len(references)}; insulation {len(insulation)}; masonry classification',flush=True)
    from pdf_finish_engine import PDFContext,detect_stacks,recognize
    spans=p.native_spans(page,crop)
    pdf_context=PDFContext(black_strokes,spans,scale)
    assemblies,stack_keys=detect_stacks(white,hatch_index,pdf_context,scale)
    stack_fill_ids={assembly['source_fill']for assembly in assemblies}
    ins_ids={item['source_path']for item in insulation};masonry=[];white_rejected=[];acceptance=profile['masonry_acceptance']
    for white_index,item in enumerate(white,1):
        if white_index%100==0:report_progress('Перегородки и штриховки',white_index,len(white))
        if item['source_path']in ins_ids or item['source_path']in stack_fill_ids:continue
        original=shape(item['geometry']);region,dropped=area_part(original.difference(concrete_union).difference(insulation_union))
        if dropped:degenerate_geometry.append({'stage':'masonry_region','source_path':item['source_path'],'dropped_parts':dropped,
            'kept_area_pdf_pt2':region.area,'action':'zero_area_parts_dropped'if not region.is_empty else'region_skipped_no_area'})
        if region.is_empty:continue
        area_mm2=region.area*scale*scale;perimeter_mm=region.length*scale
        effective_width=2*area_mm2/perimeter_mm if perimeter_mm else 0
        lines=hatch_index.clips(region,1/scale)
        length_mm=sum(LineString(line['points']).length for line in lines)*scale
        support=wall_index.support(region.boundary,.004)
        boundary_fraction=min(1,support/max(region.length,1e-9))
        density=length_mm/max(area_mm2,1e-9)
        accepted=(area_mm2>=acceptance['min_area_mm2'] and effective_width>=acceptance['min_effective_width_mm']
                  and(acceptance['max_effective_width_mm']is None or effective_width<=acceptance['max_effective_width_mm'])and len(lines)>=acceptance['min_hatch_lines']
                  and density>=acceptance['min_hatch_density'] and boundary_fraction>=acceptance['min_boundary_fraction'])
        fragment=None
        if not accepted:
            from wall_fragments import supported_remainder
            external=region.boundary.difference(concrete_union.buffer(.2/scale))
            external_fraction=min(1,wall_index.support(external,.004)/external.length)if external.length else 0
            fragment=supported_remainder(original,region,concrete_union,scale,area_mm2,effective_width,lines,density,boundary_fraction,external_fraction)
            accepted=fragment is not None
        if not accepted:
            if lines:white_rejected.append({'source_path':item['source_path'],'area_mm2':area_mm2,'effective_width_mm':effective_width,
                'hatch_parts':len(lines),'density':density,'boundary_fraction':boundary_fraction,'geometry':mapping(region)})
            continue
        short=None;nominal=None
        if region.geom_type=='Polygon':
            rect=region.minimum_rotated_rectangle;pts=list(rect.exterior.coords)
            if rect.area and region.area/rect.area>.98:
                short=min(math.dist(a,b)for a,b in zip(pts,pts[1:]))*scale
                nearest=min((80,100,200),key=lambda n:abs(n-short))
                if abs(nearest-short)<=10:nominal=nearest
        masonry.append({**item,'geometry':mapping(region),'hatch_lines':lines,
                        'geometry_source':'source_white_fill_supported_by_wall_hatch_and_boundary',
                        'nominal_width_mm':nominal,'measured_short_side_mm':short,'boundary_support_fraction':boundary_fraction,
                        'material':'masonry_or_partition_candidate; project material not independently confirmed'})
        if fragment:masonry[-1].update(fragment)
    contour_variant={'status':'not_required'};source_cells_variant={'status':'not_required'};unhatched_variant={'status':'not_required'}
    if not masonry and not hatches:
        from black_hatched_underlays import detect as detect_black_underlays
        additional,underlay_variant=detect_black_underlays(white,black_strokes+alternate_boundary_strokes,scale,
            excluded_material,stack_fill_ids)
        masonry.extend(additional)
        if additional:contour_variant=underlay_variant
        if additional:
            from source_hatched_cells_global import detect as source_hatched_cells
            colored=[{**row,'color':drawings[row['source_path']].get('color')}for row in black_strokes+alternate_boundary_strokes]
            recovered,source_cells_variant=source_hatched_cells(white,colored,scale,excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),'retained_existing_source_wall_geometry':True})
            from source_hatched_strips import detect as source_hatched_strips
            recovered,strip_variant=source_hatched_strips(white,colored,scale,
                excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),
                    'retained_existing_source_wall_geometry':True})
            source_cells_variant['source_face_strips']=strip_variant
            from native_hatched_regions import detect as native_hatched_regions
            recovered,native_variant=native_hatched_regions(white,colored,scale,
                excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),
                    'retained_existing_source_wall_geometry':True})
            source_cells_variant['native_clipped_regions']=native_variant
            from connected_hatched_regions import detect as connected_hatched_regions
            recovered,connected_variant=connected_hatched_regions(white,colored,scale,
                excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),
                    'retained_existing_source_wall_geometry':True})
            source_cells_variant['connected_native_regions']=connected_variant
    if not masonry and not hatches:
        from contour_walls import detect as detect_contour_walls
        additional,contour_variant=detect_contour_walls(black_strokes,scale,excluded_material)
        masonry.extend(additional)
    # Tilted masonry printed as black parallel faces with black diagonal hatching has no white underlay of its
    # shape, so the branches above never see it. Runs on every sheet and adds only what is not already claimed.
    from hatched_face_strips import detect as detect_hatched_face_strips,is_thick_enough
    face_strips,face_strip_variant=detect_hatched_face_strips(
        [{**row,'color':drawings[row['source_path']].get('color'),'dashes':drawings[row['source_path']].get('dashes')}for row in black_strokes],
        scale,excluded_material,stack_fill_ids)
    claimed=unary_union([shape(row['geometry'])for row in masonry]);strips_added=0
    for row in face_strips:
        missing=shape(row['geometry']).difference(claimed)
        if row.get('junction_fill'):
            # Proven through a face joined across a crossing wall: only pockets that touch claimed material and stay small.
            missing=unary_union([part for part in get_parts(missing)if part.geom_type=='Polygon'
                and part.area*scale*scale<=row['added_area_cap_mm2']and part.distance(claimed)*scale<=40])
        if not missing.is_empty and missing.area*scale*scale>=row.get('added_area_floor_mm2',3000)and is_thick_enough(missing,scale):
            masonry.append({**row,'geometry':mapping(missing),'retained_existing_source_wall_geometry':True})
            claimed=claimed.union(missing);strips_added+=1
    source_cells_variant['hatched_face_strips']={**face_strip_variant,'added_after_claimed_difference':strips_added}
    masonry_union=unary_union([shape(item['geometry'])for item in masonry])
    material_union=unary_union([masonry_union,insulation_union,concrete_union])
    wall_region,dropped=area_part(unary_union([masonry_union,concrete_union]))
    if dropped:degenerate_geometry.append({'stage':'wall_region','source_path':None,'dropped_parts':dropped,
        'kept_area_pdf_pt2':wall_region.area,'action':'zero_area_parts_dropped'})
    # Actual black source strokes adjacent to the material boundary, not the whole bounding box.
    wall_contours=wall_index.clips(wall_region.boundary.buffer(.005),.5/scale)
    all_hatch_union=unary_union([LineString(item['points']).intersection(crop_shape)for item in hatches])
    residual_hatch=all_hatch_union.difference(unary_union([masonry_union,insulation_union]).buffer(.00002))
    unresolved_hatches=[list(line.coords)for line in get_parts(residual_hatch)if line.geom_type=='LineString'and line.length*scale>1]
    print(f'full plan: masonry fills {len(masonry)}, unresolved hatch pieces {len(unresolved_hatches)}; doors',flush=True)
    # Reapply the door template on this full calibrated plan.
    import door_detector as dd
    elements=dd.extract_elements(page,drawings,p.fitz.Rect(view['crop_pdf_display_pt']),scale,profile)
    from shapely.affinity import scale as scale_geometry
    linear_hosts=scale_geometry(wall_region,xfact=scale,yfact=-scale,origin=(0,0))
    proposals=dd.detect(elements,linear_leaf_hosts=linear_hosts)
    unmatched_door_arcs=[door for door in proposals if not door.get('leaf_source')]
    doors=[door for door in proposals if door.get('leaf_source')]
    for index,door in enumerate(doors,1):door['id']=f'DOOR_LEAF_{index:03}'
    reserved={tuple(component['source'])for door in doors for component in door['components']}
    wide_template=json.loads((Path(__file__).resolve().parent/'templates'/'door-wide-opening-v1.json').read_text(encoding='utf-8'))
    extra=dd.detect([e for e in elements if e.key not in reserved],circle_template=wide_template,id_start=len(doors)+1,linear_leaf_hosts=linear_hosts)
    extra=[door for door in extra if door['status']=='arc_and_leaf_geometrically_matched']
    for index,door in enumerate(extra,len(doors)+1):door['id']=f'DOOR_LEAF_{index:03}'
    doors+=extra
    from quantized_door_arcs import detect as source_quantized_doors
    reserved={tuple(component['source'])for door in doors for component in door['components']}
    quantized,quantized_candidates=source_quantized_doors(elements,scale,linear_hosts,reserved)
    for door in quantized:
        if door['leaf_source']:
            door['id']=f'DOOR_LEAF_{len(doors)+1:03}';doors.append(door)
        else:unmatched_door_arcs.append(door)
    assigned_arcs={tuple(door['arc_source'])for door in doors}
    unmatched_door_arcs=[door for door in unmatched_door_arcs if tuple(door['arc_source'])not in assigned_arcs]
    if 'автостоян'in context.get('plan_title','').lower():
        from door_supported_partitions import detect as source_unhatched_partitions
        recovered,unhatched_variant=source_unhatched_partitions(black_strokes,scale,wall_region,doors,spans)
        masonry.extend(recovered)
        if recovered:
            masonry_union=unary_union([shape(row['geometry'])for row in masonry])
            wall_region,dropped=area_part(unary_union([masonry_union,concrete_union]));material_union=unary_union([wall_region,insulation_union])
            if dropped:degenerate_geometry.append({'stage':'wall_region_with_unhatched_partitions','source_path':None,'dropped_parts':dropped,
                'kept_area_pdf_pt2':wall_region.area,'action':'zero_area_parts_dropped'})
            wall_contours=wall_index.clips(wall_region.boundary.buffer(.005),.5/scale)
            linear_hosts=scale_geometry(wall_region,xfact=scale,yfact=-scale,origin=(0,0))
            reserved={tuple(c['source'])for door in doors for c in door['components']}
            recovered_doors=dd.detect([el for el in elements if el.key not in reserved],linear_leaf_hosts=linear_hosts,id_start=len(doors)+1)
            doors +=[q for q in recovered_doors if q['leaf_source']]
            for index,door in enumerate(doors,1):door['id']=f'DOOR_LEAF_{index:03}'
            assigned_arcs={tuple(door['arc_source'])for door in doors}
            unmatched_door_arcs=[door for door in unmatched_door_arcs if tuple(door['arc_source'])not in assigned_arcs]
    panel_systems={};source_swing_candidates=[];source_door_reconciliation=[]
    if 'автостоян'in context.get('plan_title','').lower():
        from source_panel_systems import detect as detect_source_panels
        from source_swing_doors import detect as detect_source_swing
        from source_system_integration import reconcile_doors
        panel_systems=detect_source_panels(black_strokes,mm_per_unit=scale,spans=spans)
        panel_parts=[(q['source_path'],q['part'])for q in panel_systems['suppress_standalone_door_parts']]
        direct_parts=[(q['source_path'],q['part'])for q in panel_systems['source_parts']
            if any(r.startswith(('parent_panel','embedded_wicket'))for roles in q['evidence_references'].values()for r in roles)]
        source_doors,source_swing_candidates=detect_source_swing(elements,scale,context=pdf_context,reserved=direct_parts)
        doors,source_door_reconciliation=reconcile_doors(doors,source_doors,panel_parts)
        assigned={tuple(k)for d in doors for k in d.get('arc_sources',[d['arc_source']])}|set(panel_parts)
        unmatched_door_arcs=[d for d in unmatched_door_arcs if tuple(d['arc_source'])not in assigned]
    openings=dd.group_openings(doors);lookup={element.key:element for element in elements}
    gate_leaves=[];gate_openings=[];gate_lines=[]
    if 'автостоян'in context.get('plan_title','').lower():
        from gate_detector import detect as detect_gates
        gate_leaves,gate_openings=detect_gates(elements,linear_hosts)
        for gate in gate_leaves:
            for component in gate['components']:
                key=tuple(component['source']);el=lookup[key]
                gate_lines.append({'points':[(x/scale,-y/scale)for x,y in el.points],
                    'door_id':gate['id'],'opening_id':gate['opening_id'],'source_path':key[0],'part':key[1],'role':component['role'],
                    **({'source_clip_evidence':el.source_clip_evidence}if el.source_clip_evidence else{})})
    door_lines=[];door_keys=set()
    for door in doors:
        for component in door['components']:
            key=tuple(component['source']);element=lookup[key]
            # A swing arc joined from exported fragments is drawn, and kept out of wall contours, fragment by fragment.
            for part_key,part_points in element.fragments or((key,element.points),):
                door_keys.add(part_key)
                door_lines.append({'points':[(x/scale,-y/scale)for x,y in part_points],
                                   'door_id':door['id'],'opening_id':door['opening_id'],'source_path':part_key[0],'part':part_key[1],'role':component['role'],
                                   **({'source_clip_evidence':element.source_clip_evidence}if element.source_clip_evidence else{})})
    wall_contours=[item for item in wall_contours if(item['source_path'],item['part'])not in door_keys]
    # Source contour candidates 4..40 mm outside a recognized wall face.
    print('full plan: ambiguous thin contours and coverage',flush=True)
    contour_tree=StrokeIndex([item for item in black_strokes if(item['source_path'],item['part'])not in door_keys and
                             drawings[item['source_path']].get('dashes')in(None,'[] 0','[ ] 0')])
    thin_candidates=thin_contour_candidates(wall_region,contour_tree,scale)
    if include_finishes:
        print('full plan: PDF layer stacks and existing finishes',flush=True)
        finishes=recognize(white,hatch_index,black_strokes,wall_region,thin_candidates,spans,scale,
                          prepared=(pdf_context,assemblies,stack_keys),
                          door_hinges=[{'point_mm':[door['center_mm'][0],-door['center_mm'][1]],'door_id':door['id'],
                                        'arc_source':door['arc_source']}for door in doors if door['leaf_source']])
    else:
        # C112 is a structural partition; plaster and finish detectors are paused.
        finishes={'plaster':[],'remaining':thin_candidates,'counts':{},'status':'paused'}
    boards=[band for assembly in assemblies for band in assembly['bands']if band['role']=='board']
    cores=[{**band,'hatch_lines':assembly['hatch_lines'],'infill_material':None}for assembly in assemblies for band in assembly['bands']if band['role']=='frame_zone']
    core_union=unary_union([shape(band['geometry'])for band in cores])
    residual_hatch=residual_hatch.difference(core_union.buffer(.00002))
    unresolved_hatches=[list(line.coords)for line in get_parts(residual_hatch)if line.geom_type=='LineString'and line.length*scale>1]
    plaster_union=unary_union([shape(row['geometry'])for row in finishes['plaster']])
    board_union=unary_union([shape(row['geometry'])for row in boards])
    summary={'pdf_page':page_number,'printed_sheet':context.get('printed_sheet','9'),'source_sha256':source_sha,'crop_pdf_display_pt':list(crop_values),
             'mm_per_pdf_point':scale,'source_fill_errors':errors,
             'cladding_symbol_references':len(references),'cladding_matches':len(cladding),'cladding_unmatched_source_paths':cladding_missing,
             'insulation_underlays':len(insulation),'monolith_source_fills':len(concrete),'shaft_fills':len(shafts),'masonry_source_fills':len(masonry),
             'material_profile':{'id':profile['id'],'evidence':profile_evidence},
             'masonry_width_counts':dict(collections.Counter(str(item['nominal_width_mm'])for item in masonry)),
             'white_hatched_underlays_requiring_review':len(white_rejected),
             'wall_hatch_total_length_mm':all_hatch_union.length*scale,
             'unassigned_wall_hatch_length_mm':sum(LineString(line).length for line in unresolved_hatches)*scale,
             'strict_door_leaves':len(doors),'unmatched_door_arcs':len(unmatched_door_arcs),'door_opening_groups':len(openings),'double_door_groups':sum(o['kind']=='double_leaf'for o in openings),
             'wide_opening_door_leaves':len(extra),
             'door_scope':'leaves and swing arcs; frames and hardware require review',
             'door_source_parts_in_wall_contours':sum((i['source_path'],i['part'])in door_keys for i in wall_contours),
             'unique_profile_parts':len(profiles),'shared_window_screen_parts':len(shared),'lamella_screen_parts':len(screens),
             'thin_parallel_contours_candidates':len(thin_candidates),'thin_contour_classes':finishes['counts'],
             'thin_parallel_contours_requiring_review':len(finishes['remaining']),
             'existing_plaster_20_contours':len(finishes['plaster']),'compound_stacks':len(assemblies),
             'compound_board_bands':len(boards),'frame_zones_with_unspecified_infill':len(cores),
             'native_cad_required_for_recognition':False,'analysis_version':'pdf-finish-engine-v2',
             'finish_rules_sha256':{name:p.digest(Path(__file__).resolve().parent/name)for name in(
                 'pdf_finish_engine.py','templates/c112-layer-stack-v1.json','templates/existing-plaster-20-v1.json','templates/thin-contour-context-v1.json')},
             'plaster_inside_host_mm2':plaster_union.intersection(wall_region).area*scale*scale,
             'boards_inside_host_mm2':board_union.intersection(wall_region).area*scale*scale,
             'core_inside_insulation_mm2':core_union.intersection(insulation_union).area*scale*scale,
             'cladding_inside_insulation_mm2':cladding_union.intersection(insulation_union).area*scale*scale,
             'cladding_inside_monolith_mm2':cladding_union.intersection(concrete_union).area*scale*scale,
             'masonry_inside_monolith_mm2':masonry_union.intersection(concrete_union).area*scale*scale,
             'masonry_inside_insulation_mm2':masonry_union.intersection(insulation_union).area*scale*scale,
             'new_finish_added':False,'independent_completeness_confirmed':False,'quantity_release_allowed':False,
             'calibration_status':view['calibration']['status'],'batch_enabled':False}
    summary['processing_mode']='finishes' if include_finishes else 'architecture'
    summary['contour_wall_variant']=contour_variant
    summary['source_wall_cell_variant']=source_cells_variant
    summary['unhatched_source_wall_variant']=unhatched_variant
    summary['source_winding_reconstructed_fill_paths']=winding_resolved
    summary['native_pdf_clipping_applied']=True
    summary['source_fill_clip_corrections']=fill_clip_corrections
    summary['degenerate_source_geometry']=degenerate_geometry
    summary['single_line_door_leaves']=sum(q.get('leaf_geometry',{}).get('method')=='single_source_radial_line_and_two_host_contacts'for q in doors)
    summary['finish_processing_enabled']=include_finishes
    from stepped_source_glazing import detect as detect_stepped_glazing
    from source_system_integration import source_keys_from_rows
    glazing_excluded=door_keys|{(q['source_path'],q['part'])for q in gate_lines}
    glazing_excluded|=source_keys_from_rows([*screens.values(),*shared.values(),*cladding])
    stepped_glazing=detect_stepped_glazing(black_strokes,fills,hatches,scale,glazing_excluded)
    data={'summary':summary,'cladding':cladding,'cladding_reference':references,'insulation':insulation,'monolith':concrete,'shafts':shafts,
          'masonry':masonry,'masonry_underlays_requiring_review':white_rejected,'wall_contours':wall_contours,
          'profiles':list(profiles.values()),'screens':list(screens.values()),'shared':list(shared.values()),
          'doors':doors,'unmatched_door_arcs':unmatched_door_arcs,'door_lines':door_lines,'openings':openings,
          'source_quantized_arc_candidates':quantized_candidates,
          'source_panel_systems':panel_systems,'source_swing_candidates':source_swing_candidates,
          'source_door_reconciliation':source_door_reconciliation,
          'source_stepped_glazing':stepped_glazing,
          'gate_leaves':gate_leaves,'gate_openings':gate_openings,'gate_lines':gate_lines,
          'unresolved_hatches':unresolved_hatches,'thin_contours':finishes['remaining'],
          'thin_candidates':thin_candidates,'finish_detection':finishes,'plaster':finishes['plaster'],
          'compound_stacks':assemblies,'compound_boards':boards,'compound_core':cores}
    pdf.close()
    if persist:
        cache=artifact_path(OUT,'Геометрия_и_происхождение.json.gz');cache.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(cache,'wt',encoding='utf-8')as stream:json.dump(data,stream,ensure_ascii=False,separators=(',',':'))
        p.write_json(artifact_path(OUT,'Проверка_классификации.json'),summary)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return data


if __name__=='__main__':analyze()
