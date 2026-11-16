"""Thin connected native fills, proven by straight hatch ink and source edges.

Morphology and stroke buffers are queries only. Exported polygons are original
clipped fill components. Mutually touching proven fills may support an internal
joint, but an unoutlined cap or a hatch-free opening cannot become material.
"""
import math
import numpy as np
from shapely.geometry import shape,LineString,mapping
from shapely.ops import unary_union,linemerge
from shapely.strtree import STRtree
from shapely import get_parts
from area_geometry import area_part


def straight(row,scale):
    points=row['points']
    if len(points)<2:return None
    line=LineString(points);chord=LineString([points[0],points[-1]])
    if chord.length*scale<10:return None
    # A sampled curve is one curved source part, never many independent hatches.
    if (line.length-chord.length)*scale>.01 or line.hausdorff_distance(chord)*scale>.1:return None
    return line


def max_gap(boundary,support,scale):
    missing=boundary.difference(support)
    if missing.is_empty:return 0,1
    parts=list(get_parts(missing))
    if len(parts)>1:
        # Join across original vertices and the ring origin before measuring.
        missing=linemerge(unary_union(parts))
    return max((q.length*scale for q in get_parts(missing)),default=0),1-missing.length/max(boundary.length,1e-15)


def interior_hatch_length(line,component,row,scale):
    """Boundary/frame ink is never independent texture inside a component.

    The printed half-width is an evidence query only. Neither this band nor
    its complement changes an exported native polygon.
    """
    tolerance=max(.75/scale,(row.get('width_pdf_pt')or 0)/2+.1/scale)
    return line.intersection(component).difference(component.boundary.buffer(tolerance)).length*scale


def detect(underlays,strokes,scale,excluded,skip_ids=()):
    excluded,_=area_part(excluded)
    lines=[];refs=[];hatch_lines=[];hatch_refs=[];widths=[]
    for row in strokes:
        color=row.get('color')
        if color is not None and max(abs(v)for v in color)>.018:continue
        width=max(0,row.get('width_pdf_pt')or 0);widths.append(width)
        for a,b in zip(row['points'],row['points'][1:]):
            line=LineString([a,b])
            if line.length*scale>=5:lines.append(line);refs.append(row)
        line=straight(row,scale)
        if line is not None and line.length*scale<=1000:hatch_lines.append(line);hatch_refs.append(row)
    if not lines or not hatch_lines:return [],{'status':'no_independent_straight_hatch_parts'}
    tree=STRtree(lines);htree=STRtree(hatch_lines);skip=set(skip_ids)
    # Actual printed half-width; it affects proof, never material coordinates.
    joint_tolerance=max(.75/scale,float(np.median(widths))/2+.1/scale)
    search_tolerance=max(joint_tolerance,max(widths,default=0)/2+.1/scale)
    candidates=[];rejected=[]
    for row in underlays:
        if row['source_path']in skip:continue
        domain=shape(row['geometry']).difference(excluded)
        parent_hits=[]
        for value in htree.query(domain):
            i=int(value);line=hatch_lines[i]
            if line.intersection(domain).length<.9*line.length:continue
            a,b=line.coords[0],line.coords[-1]
            parent_hits.append((i,math.atan2(b[1]-a[1],b[0]-a[0])%math.pi))
        if len(parent_hits)<3:continue
        for g in get_parts(domain):
            if g.geom_type!='Polygon' or g.area*scale**2<3000:continue
            effective=2*g.area/max(g.length,1e-15)*scale
            if not 35<=effective<=600 or g.length*scale<700:continue
            # A thin L/T network has no broad interior, however large its bbox.
            if not g.buffer(-300/scale).is_empty:continue
            rectangle=g.minimum_rotated_rectangle;vertices=list(rectangle.exterior.coords)
            local_axis=max(((np.array(b)-a,math.dist(a,b))for a,b in zip(vertices,vertices[1:])),key=lambda q:q[1])
            axis=local_axis[0]/local_axis[1]
            hits=parent_hits
            groups=[]
            for i,angle in hits:
                group=next((q for q in groups if abs(math.sin(angle-q[0]))<math.sin(math.radians(2))),None)
                if group is None:groups.append([angle,[i]])
                else:group[1].append(i)
            valid=[]
            for angle,indices in groups:
                # Distinct source parts and transverse offsets, not coincident
                # duplicates or fragments of the same native hatch part.
                selected={}
                normal=np.array([-math.sin(angle),math.cos(angle)])
                for i in indices:
                    r=hatch_refs[i];key=(r['source_path'],r.get('native_part',r['part']))
                    if key not in selected or hatch_lines[i].length>hatch_lines[selected[key]].length:selected[key]=i
                indices=list(selected.values());offsets=sorted(float(np.array(hatch_lines[i].coords[0])@normal)*scale for i in indices)
                independent=1+sum(b-a>=2 for a,b in zip(offsets,offsets[1:]))if offsets else 0
                if independent<3:continue
                # Native clipping/host subtraction can divide one source wall
                # into small components. Every part still needs real hatch;
                # independence is certified by its original source fill.
                indices=[i for i in indices if hatch_lines[i].intersection(g).length>=.9*hatch_lines[i].length
                         and 35<=math.degrees(math.acos(min(1,abs(float((np.array(hatch_lines[i].coords[-1])-hatch_lines[i].coords[0])@axis))/hatch_lines[i].length)))<=55
                         and interior_hatch_length(hatch_lines[i],g,hatch_refs[i],scale)>=max(1,.1*hatch_lines[i].length*scale)]
                if not indices:continue
                if sum(hatch_lines[i].length*scale for i in indices)/(g.area*scale**2)<.002:continue
                # Require nearby hatch evidence throughout the candidate.
                # A long white doorway bridging hatched wall ends fails here.
                reach=300 / scale
                ink=unary_union([hatch_lines[i]for i in indices])
                if g.difference(ink.buffer(reach)).area*scale**2>max(1,g.area*scale**2*.005):continue
                valid.append(indices)
            if not valid:continue
            indices=max(valid,key=len)
            support=[];boundary_refs=set()
            for value in tree.query(g.boundary,predicate='dwithin',distance=search_tolerance):
                i=int(value);r=refs[i];tol=max(.75/scale,(r.get('width_pdf_pt')or 0)/2+.1/scale)
                cut=g.boundary.intersection(lines[i].buffer(tol))
                if not cut.is_empty:support.append(cut.buffer(.000001/scale));boundary_refs.add((r['source_path'],r['part']))
            local_host=excluded.boundary.intersection(g.envelope.buffer(joint_tolerance*2))
            support.append(local_host.buffer(joint_tolerance))
            candidates.append({'row':row,'geometry':g,'hatch_indices':indices,'support':unary_union(support),
                               'boundary_refs':boundary_refs,'effective':effective})
    # Remove unsupported components to a fixed point, so rejected wipeouts
    # cannot remain as boundary evidence for another candidate.
    active=list(range(len(candidates)))
    proofs={}
    while active:
        geometries=[candidates[i]['geometry']for i in active];ctree=STRtree(geometries);failed=[]
        for position,i in enumerate(active):
            q=candidates[i];g=q['geometry'];peers=[];peer_ids=[]
            for value in ctree.query(g,predicate='dwithin',distance=joint_tolerance):
                j=int(value)
                if j==position:continue
                peer=geometries[j]
                # Only shared/abutting native boundary counts, never a remote bbox.
                peers.append(peer.intersection(g.envelope.buffer(joint_tolerance*2)).buffer(joint_tolerance))
                peer_ids.append(candidates[active[j]]['row']['source_path'])
            gap,fraction=max_gap(g.boundary,unary_union([q['support'],*peers]),scale)
            proofs[i]={'maximum_unsupported_boundary_mm':gap,'boundary_support_fraction':fraction,
                       'joint_source_paths':sorted(set(peer_ids))}
            if fraction<.98 or gap>40:failed.append(i)
        if not failed:break
        rejected.extend({'source_path':candidates[i]['row']['source_path'],'reason':'unsupported_native_boundary',**proofs[i]}for i in failed)
        active=[i for i in active if i not in set(failed)]
    groups={}
    for i in active:groups.setdefault(candidates[i]['row']['source_path'],[]).append(i)
    result=[]
    for ids in groups.values():
        selected=[candidates[i]for i in ids];row=selected[0]['row'];geometry=unary_union([q['geometry']for q in selected])
        ink=[];sources=set()
        for q in selected:
            for i in q['hatch_indices']:
                r=hatch_refs[i];sources.add((r['source_path'],r['part']))
                ink.extend({**r,'points':list(cut.coords)}for cut in get_parts(hatch_lines[i].intersection(q['geometry']))if cut.geom_type=='LineString')
        result.append({**row,'geometry':mapping(geometry),'hatch_lines':ink,
            'source_hatch_parts':[list(q)for q in sorted(sources)],
            'source_boundary_parts':[list(q)for q in sorted(set().union(*(q['boundary_refs']for q in selected)))],
            'template_id':'native-connected-hatched-region-v3','nominal_width_mm':None,'measured_short_side_mm':None,
            'boundary_support_fraction':min(proofs[i]['boundary_support_fraction']for i in ids),
            'maximum_unsupported_boundary_mm':max(proofs[i]['maximum_unsupported_boundary_mm']for i in ids),
            'native_component_proofs':[proofs[i]for i in ids],
            'geometry_source':'unchanged_native_clipped_thin_components_with_independent_parallel_hatch_and_source_boundary',
            'interior_hatch_required_for_each_native_component':True,
            'material':'partition_candidate; project type and composition require confirmation','quantity_release_allowed':False})
    return result,{'status':'thin_connected_native_source_components','candidates':len(result),
        'rejected_boundary_components':rejected,'invented_material':False,'door_gaps_bridged':False,
        'stroke_half_width_used_for_proof_only':True}
