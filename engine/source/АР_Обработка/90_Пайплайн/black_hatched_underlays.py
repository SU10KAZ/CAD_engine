"""Partitions from actual white PDF underlays with contained black hatching."""
import math,json
from pathlib import Path
from shapely.geometry import LineString,shape,mapping
from shapely.ops import unary_union,polygonize
from shapely.strtree import STRtree
from recognition_progress import report
from source_outline_support import coverage
RULES=json.loads((Path(__file__).parent/'templates/black-hatched-underlay-v1.json').read_text(encoding='utf-8'))


def detect(underlays,strokes,scale,excluded,skip_ids=()):
    ink=[];texture=[];edges=[]
    for r in strokes:
        if len(r['points'])<2:continue
        for segment,(a,b)in enumerate(zip(r['points'],r['points'][1:])):
            ink.append((r,LineString([a,b])))
            dx,dy=abs(b[0]-a[0]),abs(b[1]-a[1]);length=math.dist(a,b)*scale
            diagonal=min(dx,dy)>0 and abs(dx/dy-1)<.05 and 10<length<600
            if diagonal:
                texture.append(({**r,'points':[a,b],'segment':segment},LineString([a,b])))
            else:edges.append(LineString([a,b]))
    if not ink or not texture:return [],{'status':'no_source_underlay_texture'}
    itree=STRtree([g for r,g in ink]);ttree=STRtree([g for r,g in texture]);etree=STRtree(edges);result=[]
    skip=set(skip_ids);ink_lines=[line for r,line in ink];buffer_cache={}
    for underlay_index,underlay in enumerate(underlays,1):
        report('Исходные штрихованные перегородки',underlay_index,len(underlays))
        if underlay['source_path']in skip:continue
        g=shape(underlay['geometry']).difference(excluded);area=g.area*scale*scale
        effective=2*g.area/g.length*scale if g.length else 0
        if area<3000 or not RULES['minimum_effective_width_mm']<=effective<=RULES['maximum_effective_width_mm']:continue
        parent_texture=[texture[int(i)]for i in ttree.query(g)
            if texture[int(i)][1].intersection(g).length>=texture[int(i)][1].length*.9]
        if len(parent_texture)<3:continue
        # A white wipeout can run through a doorway. Split it only at actual
        # source edges, then retain textured cells with their own outline.
        # The blank opening cell is never made into wall material.
        cuts=[edges[int(i)].intersection(g)for i in etree.query(g)]
        cells=[cell for cell in polygonize(unary_union([g.boundary,*cuts]))if g.covers(cell.representative_point())]
        near=[];sources=[];tolerance=.2/scale
        boundary=g.boundary
        for i in itree.query(boundary,predicate='dwithin',distance=tolerance):
            # Only source boundary pieces within 2t of this line can affect
            # its intersection with a t-buffer. Avoid buffering an entire
            # complex clipped building for every local source line.
            r,line=ink[int(i)]
            local=boundary.intersection(line.envelope.buffer(tolerance*2))
            cut=line.intersection(local.buffer(tolerance))
            if cut.length*scale>.5:near.append(cut);sources.append([r['source_path'],r['part']])
        if not near:continue
        selected=[];contained=[]
        for cell in cells:
            cell_area=cell.area*scale*scale
            if cell_area<3000:continue
            cell_texture=[r for r,line in parent_texture if line.intersection(cell).length>=line.length*.9]
            length=sum(LineString(r['points']).length*scale for r in cell_texture)
            support=coverage(cell.boundary,itree,ink_lines,tolerance,buffer_cache)
            if len(cell_texture)>=3 and length/max(cell_area,1)>=.002 and support>=RULES['minimum_source_boundary_fraction']:
                selected.append(cell);contained+=cell_texture
        if not selected:continue
        material=unary_union(selected)
        support=coverage(material.boundary,itree,ink_lines,tolerance,buffer_cache)
        result.append({**underlay,'geometry':mapping(material),'hatch_lines':contained,
            'source_boundary_parts':sorted(set(map(tuple,sources))),
            'boundary_support_fraction':support,'nominal_width_mm':None,'measured_short_side_mm':None,
            'geometry_source':'native_white_underlay_source_edge_cells_with_contained_diagonal_ink',
            'source_edge_cells':len(selected),'untextured_or_unoutlined_underlay_area_excluded_mm2':(g.area-material.area)*scale*scale,
            'template_id':RULES['id'],'material':'partition_candidate; material and composition require project confirmation',
            'quantity_release_allowed':False})
    if len(result)<RULES['minimum_convention_instances']:return [],{'status':'insufficient_source_convention_instances','candidates':len(result)}
    return result,{'status':'native_underlay_convention_matched','candidates':len(result),'wall_geometry_was_polygonized_from_floor_lines':False}
