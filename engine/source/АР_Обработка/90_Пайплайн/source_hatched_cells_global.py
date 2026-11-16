"""Source-bounded partition cells inside narrow fills and large PDF wipeouts.

White masks are search domains, never wall material by themselves. Native ink
and fill boundaries are noded once. Textured cells need a black source outline;
cells in broad masks additionally need a connection to recognized structure.
"""
import math
from shapely.geometry import LineString,shape,mapping
from shapely.ops import unary_union,polygonize
from shapely.strtree import STRtree
from shapely import get_parts
from area_geometry import area_part
from source_outline_support import coverage
from recognition_progress import report


def detect(underlays,strokes,scale,excluded,skip_ids=()):
    excluded,_=area_part(excluded)
    texture=[];edges=[];ink=[];black=[]
    for row in strokes:
        if len(row['points'])<2:continue
        color=row.get('color');is_black=color is None or max(abs(v)for v in color)<.018
        for segment,(a,b)in enumerate(zip(row['points'],row['points'][1:])):
            line=LineString([a,b]);ink.append((row,line))
            if is_black:black.append(line)
            dx,dy=abs(b[0]-a[0]),abs(b[1]-a[1]);length=math.dist(a,b)*scale
            if min(dx,dy)>0 and abs(dx/dy-1)<.05 and 10<length<600:
                texture.append(({**row,'points':[a,b],'segment':segment},LineString([a,b])))
            else:edges.append(LineString([a,b]))
    if not texture or not black:return [],{'status':'no_source_underlay_texture'}
    skip=set(skip_ids);domains=[]
    for row in underlays:
        if row['source_path']in skip:continue
        g,_=area_part(shape(row['geometry']).difference(excluded))
        if not g.is_empty and g.area*scale**2>=3000:domains.append((row,g))
    if not domains:return [],{'status':'no_source_white_underlays'}
    ttree=STRtree([g for row,g in texture]);dtree=STRtree([g for row,g in domains]);itree=STRtree([g for row,g in ink]);btree=STRtree(black)
    network=unary_union([*edges,*[g.boundary for row,g in domains],excluded.boundary])
    print('full plan: source underlay cells; native edge network ready',flush=True)
    host_segments=[LineString([a,b])for ring in get_parts(excluded.boundary)for a,b in zip(ring.coords, list(ring.coords)[1:])]
    ink_lines=[line for row,line in ink];all_ink=ink_lines+host_segments;all_black=black+host_segments
    support_tree=STRtree(all_ink);black_support_tree=STRtree(all_black);ink_cache={};black_cache={}
    tolerance=.2/scale;proposals=[];rejected=[];cells=list(polygonize(network))
    for cell_index,cell in enumerate(cells,1):
        if cell_index%100==0:report('Ячейки исходных перегородок',cell_index,len(cells))
        area=cell.area*scale**2;effective=2*cell.area/cell.length*scale
        if area<3000 or not 25<=effective<=600:continue
        hits=[int(i)for i in ttree.query(cell)]
        if len(hits)<3:continue
        parents=sorted([int(i)for i in dtree.query(cell)if domains[int(i)][1].covers(cell.representative_point())],key=lambda i:domains[i][1].area)
        parent=None;clipped=[]
        for i in parents:
            domain=domains[i][1]
            if cell.difference(domain).area>max(.01/scale**2,cell.area*.00001):continue
            parts=[]
            for j in hits:
                row,line=texture[j]
                if line.intersection(domain).length<line.length*.9:continue
                for cut in get_parts(line.intersection(cell)):
                    if cut.geom_type=='LineString'and cut.length*scale>=5:parts.append({**row,'points':list(cut.coords)})
            length=sum(LineString(row['points']).length*scale for row in parts)
            if len(parts)>=3 and length/max(area,1)>=.002:parent=i;clipped=parts;break
        if parent is None:continue
        boundary=cell.boundary
        near=[int(i)for i in itree.query(boundary,predicate='dwithin',distance=tolerance)]
        support=coverage(boundary,support_tree,all_ink,tolerance,ink_cache)
        black_support=coverage(boundary,black_support_tree,all_black,tolerance,black_cache)
        if support<.9 or black_support<.85:continue
        row,domain=domains[parent];width=2*domain.area/domain.length*scale
        refs=sorted({(ink[i][0]['source_path'],ink[i][0]['part'])for i in near if ink[i][1].length*scale>.5})
        proposals.append({'parent':parent,'geometry':cell,'hatch_lines':clipped,'source_boundary_parts':refs,
            'parent_width_mm':width,'boundary_support_fraction':support})
    print('full plan: source underlay cells',len(proposals),'outlined textured cells',flush=True)
    narrow=[q['geometry']for q in proposals if q['parent_width_mm']<=300]
    anchors=unary_union([excluded,*narrow]);broad=[q['geometry']for q in proposals if q['parent_width_mm']>300]
    # Buffer is a connectivity query only. Stored wall geometry stays on the
    # actual native source cells, without snapped or offset material faces.
    connectivity=unary_union([g.buffer(1.5/scale)for g in broad])
    supported=unary_union([g for g in get_parts(connectivity)if g.distance(anchors)<=3/scale])
    groups={}
    for q in proposals:
        if q['parent_width_mm']>300 and q['geometry'].distance(supported)>2/scale:
            rejected.append({'source_path':domains[q['parent']][0]['source_path'],'bounds':list(q['geometry'].bounds),'reason':'broad_mask_cell_has_no_structure_connection'});continue
        groups.setdefault(q['parent'],[]).append(q)
    result=[]
    for parent,items in sorted(groups.items()):
        row,domain=domains[parent];material=unary_union([q['geometry']for q in items]);width=items[0]['parent_width_mm']
        result.append({**row,'geometry':mapping(material),'hatch_lines':[r for q in items for r in q['hatch_lines']],
            'source_boundary_parts':sorted({ref for q in items for ref in q['source_boundary_parts']}),
            'boundary_support_fraction':min(q['boundary_support_fraction']for q in items),'nominal_width_mm':None,'measured_short_side_mm':None,
            'geometry_source':'native_white_underlay_cells_bounded_by_source_ink_and_hatch; broad_masks_structure_connected',
            'source_edge_cells':len(items),'source_parent_effective_width_mm':width,'parent_was_broad_wipeout':width>300,
            'untextured_or_unoutlined_underlay_area_excluded_mm2':(domain.area-material.area)*scale**2,
            'template_id':'source-hatched-cells-v2','material':'partition_candidate; material and composition require project confirmation',
            'quantity_release_allowed':False})
    if sum(q['source_edge_cells']for q in result)<3:return [],{'status':'insufficient_source_convention_instances','candidates':len(result)}
    return result,{'status':'native_underlay_source_cells_matched','candidates':len(result),
        'source_edge_cells':sum(q['source_edge_cells']for q in result),
        'broad_source_underlays':sum(q['parent_was_broad_wipeout']for q in result),
        'wall_geometry_was_polygonized_from_floor_lines':False,'unresolved_cells':rejected}
