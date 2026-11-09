"""Describe source cross-hatching; never assign an unconfirmed material."""
import copy,math
import numpy as np
from shapely.geometry import shape,LineString,Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

def audit_layers(fills,strokes,*,scale):
    """Native inputs only. No issue IDs, page or absolute-coordinate selectors.

    Measurement intersections are diagnostic. Exported source polylines and
    native fill geometry are unchanged; no wall/material body is generated.
    """
    if not math.isfinite(scale)or scale<=0:raise ValueError('Positive source-bound scale required')
    result=[];eligible=[];lines=[]
    for row in strokes:
        color=row.get('stroke_color',row.get('color'))
        if color is None or min(max(abs(float(c)-v)for c in color)for v in(0,.408))>.018:continue
        if len(row['points'])<2:continue
        eligible.append(row);lines.append(LineString(row['points']))
    tree=STRtree(lines)
    for fill in fills:
        color=fill.get('fill_color',fill.get('fill'))
        if color is None or max(abs(float(v)-1)for v in color)>.018:continue
        if not fill.get('raw_native_paths'):continue
        g=shape(fill['geometry'])
        if g.is_empty or not g.is_valid or g.area<=0:continue
        rect=g.minimum_rotated_rectangle;pts=list(rect.exterior.coords)
        v,length=max(((np.array(b)-a,math.dist(a,b))for a,b in zip(pts,pts[1:])),key=lambda p:p[1]);u=v/length;n=np.array([-u[1],u[0]])
        width=2*g.area/max(g.length,1e-30)*scale
        if not 35<=width<=300:continue
        diagonals={};owners={}
        local=[int(i)for i in tree.query(g)]
        for i in local:
            row=eligible[i];line=lines[i];cut=line.intersection(g)
            pieces=[cut]if cut.geom_type=='LineString'else[p for p in getattr(cut,'geoms',[])if p.geom_type=='LineString']
            for piece in pieces:
                for a,b in zip(piece.coords,list(piece.coords)[1:]):
                    delta=np.array(b)-a;along=float(delta@u);across=float(delta@n)
                    if math.dist(a,b)*scale<30 or not across or not .8<abs(along/across)<1.25:continue
                    key=tuple(sorted((tuple(a),tuple(b))))
                    diagonals[key]=(LineString([a,b]),int(along*across>0))
                    owners.setdefault(key,set()).add((row['source_path'],row.get('part',0)))
        groups=[[key for key,(line,family)in diagonals.items()if family==i]for i in(0,1)]
        lengths=[sum(diagonals[k][0].length*scale for k in group)for group in groups]
        crossings=[];pairs=0
        for ka in groups[0]:
            a=diagonals[ka][0]
            for kb in groups[1]:
                b=diagonals[kb][0]
                if not a.crosses(b):continue
                point=a.intersection(b);pairs+=1
                if all(point.distance(q)*scale>=25 for q in crossings):crossings.append(point)
        balanced=min(lengths,default=0)>=80 and min(lengths,default=0)/max(sum(lengths),1)>=.2
        if min(map(len,groups),default=0)<2 or not balanced or len(crossings)<3:continue
        keys=set().union(*(owners[k]for k in diagonals))
        source=[copy.deepcopy(eligible[i])for i in sorted(local)if(eligible[i]['source_path'],eligible[i].get('part',0))in keys]
        support=unary_union([lines[i]for i in local if max(abs(float(x))for x in eligible[i].get('stroke_color',eligible[i].get('color')))<=.018])
        missing=g.boundary.difference(support.buffer(.05/scale)).length*scale
        result.append({'source_fill':fill['source_path'],'status':'source_cross_hatched_layer_material_unconfirmed','pattern_family':'two_independent_diagonal_families_with_interior_crossings',
            'material':None,'product':None,'nominal_thickness_mm':None,'hydro_or_insulation_assigned':False,
            'native_fill_geometry':copy.deepcopy(fill['geometry']),'raw_native_paths':copy.deepcopy(fill['raw_native_paths']),
            'source_clip_evidence':copy.deepcopy(fill.get('source_clip_evidence')),'source_hatch_parts':source,
            'metrics':{'native_fill_area_mm2':g.area*scale*scale,'observed_effective_width_mm':width,'observed_maximum_width_mm':min(math.dist(a,b)for a,b in zip(pts,pts[1:]))*scale,
                'rectangle_area_fraction':g.area/rect.area,'native_fill_components':len(getattr(g,'geoms',[g])),'diagonal_family_counts':[len(q)for q in groups],'diagonal_family_lengths_mm':lengths,'interior_crossing_pairs':pairs,'spatially_independent_crossings':len(crossings),'black_boundary_missing_length_mm_at_0_05mm':missing},
            'export':{'role':'unknown_review_evidence','native_fill_mode':'outline_or_source_evidence_only','hatch_mode':'original_source_polylines_only','existing_source_owner_reference_only':True,'wall_or_material_geometry_created':False,'geometry_expanded_or_closed':False},
            'quantity_release_allowed':False,'engineering_acceptance':False})
    return {'layers':result,'material_assignment_performed':False,'source_geometry_modified':False,'new_wall_geometry':[]}
