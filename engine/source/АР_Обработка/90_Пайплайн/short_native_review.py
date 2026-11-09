"""Conservative short native hatched fill candidates, source vectors only.

No PDF/page/source ID/issue coordinates, CAD, prior detector output or pilot is
an input. Buffering proves ink support/contact only; output is an unchanged
    native fill component with gray structural candidate overlap subtracted,
    never a new rectangle. A gray source convention does not confirm material.
Returned objects require review. Material, nominal width and quantities stay off.
"""
import math
from shapely.geometry import shape, LineString, mapping
from shapely.ops import unary_union, linemerge
from shapely.strtree import STRtree
from shapely import get_parts

TEMPLATE = 'short-native-hatched-source-candidate-v1'

def color_is(row,value):
    color=row.get('fill')
    return color is not None and len(color)>=3 and max(abs(v-value)for v in color)<.018

def rectangle_sides(g,scale):
    r=g.minimum_rotated_rectangle
    if r.is_empty or r.area<=0 or g.area/r.area<.985:return None
    pts=list(r.exterior.coords)
    edges=[(math.dist(a,b),(b[0]-a[0],b[1]-a[1]))for a,b in zip(pts,pts[1:])]
    length,vec=max(edges)
    short=min(q[0]for q in edges)
    return short*scale,length*scale,(vec[0]/length,vec[1]/length)

class Evidence:
    def __init__(self,strokes,scale):
        self.scale=scale;self.rows=[];self.lines=[];self.straight=[];self.refs=[];self.closed=[];self.closed_refs=[]
        for row in strokes:
            if row.get('color')is not None and max(abs(v)for v in row['color'])>.018:continue
            points=row['points']
            if len(points)<2:continue
            for a,b in zip(points,points[1:]):
                line=LineString([a,b])
                if line.length*scale>=.5:self.rows.append(row);self.lines.append(line)
            line=LineString(points);chord=LineString([points[0],points[-1]])
            if line.is_ring:
                self.closed.append(line);self.closed_refs.append(row)
            # Never count flattened arc segments as independent hatch sources.
            if not row.get('closed') and chord.length*scale>=10 and (line.length-chord.length)*scale<=.01 and line.hausdorff_distance(chord)*scale<=.1:
                self.straight.append(line);self.refs.append(row)
        self.tree=STRtree(self.lines);self.htree=STRtree(self.straight);self.ctree=STRtree(self.closed)

    def explicit_closed_outline(self,g):
        refs=[];tol=.1/self.scale
        for value in self.ctree.query(g.boundary,predicate='dwithin',distance=tol):
            i=int(value);line=self.closed[i]
            # Both directions are checked: a larger enclosing rectangle is
            # not an outline for a smaller component, and no cap is appended.
            if line.hausdorff_distance(g.boundary)<=tol and line.difference(g.boundary.buffer(tol)).length<=tol and g.boundary.difference(line.buffer(tol)).length<=tol:
                r=self.closed_refs[i];refs.append((r['source_path'],r['part']))
        return sorted(refs)

    def hatch(self,g,short,u):
        hits=[];s=self.scale
        for value in self.htree.query(g):
            i=int(value);line=self.straight[i];row=self.refs[i]
            if not 30<=line.length*s<=1000 or line.intersection(g).length<.9*line.length:continue
            a,b=line.coords[0],line.coords[-1];v=(b[0]-a[0],b[1]-a[1])
            angle=math.degrees(math.acos(min(1,abs((v[0]*u[0]+v[1]*u[1])/line.length))))
            transverse=abs(-v[0]*u[1]+v[1]*u[0])*s
            if not 35<=angle<=55 or transverse<short*.45:continue
            hits.append((row,line,math.atan2(v[1],v[0])%math.pi))
        groups=[]
        for row,line,angle in hits:
            group=next((q for q in groups if abs(math.sin(angle-q[0]))<=math.sin(math.radians(7))),None)
            if group is None:groups.append([angle,[(row,line)]])
            else:group[1].append((row,line))
        independent=[]
        if groups:
            angle,group=max(groups,key=lambda q:len(q[1]));normal=(-math.sin(angle),math.cos(angle))
            for row,line in sorted(group,key=lambda q:q[1].coords[0][0]*normal[0]+q[1].coords[0][1]*normal[1]):
                key=row['source_path'],row.get('native_part',row['part'])
                offset=(line.coords[0][0]*normal[0]+line.coords[0][1]*normal[1])*s
                if any(key==p[0]or abs(offset-p[1])<2 for p in independent):continue
                independent.append((key,offset,row,line))
        return independent

    def boundary(self,g):
        s=self.scale;cuts=[];refs=set()
        for value in self.tree.query(g.boundary,predicate='dwithin',distance=.51):
            i=int(value);row=self.rows[i]
            # Cap the printed half-width proof at 15 mm. Thick schematic ink
            # must not justify a long missing edge on a short fragment.
            tol=min(15/s,max(.75/s,(row.get('width_pdf_pt')or 0)/2+.1/s))
            cut=g.boundary.intersection(self.lines[i].buffer(tol))
            if cut.length*s>.1:cuts.append(cut);refs.add((row['source_path'],row['part']))
        missing=g.boundary.difference(unary_union(cuts).buffer(.000001/s))
        pieces=list(get_parts(missing))
        if len(pieces)>1:missing=linemerge(unary_union(pieces))
        gap=max((p.length*s for p in get_parts(missing)),default=0)
        return 1-missing.length/max(g.length,1e-15),gap,sorted(refs)

def crossed(hatches):
    # Triangular masonry endpoints do not cross in the interior.
    lines=[q[3]for q in hatches]
    return sum(a.crosses(b)for i,a in enumerate(lines)for b in lines[i+1:])>=3

def detect(fills,strokes,scale):
    if not math.isfinite(scale)or scale<=0:raise ValueError('source-bound positive scale required')
    ev=Evidence(strokes,scale)
    concrete=unary_union([shape(r['geometry'])for r in fills if color_is(r,.753)])
    anchors=[]
    for row in fills:
        if not color_is(row,.753):continue
        for host in get_parts(shape(row['geometry'])):
            if host.geom_type!='Polygon':continue
            sides=rectangle_sides(host,scale)
            if sides is not None and sides[0]>=150 and sides[1]>=150 and ev.explicit_closed_outline(host):
                anchors.append((row['source_path'],'native_gray_structural_fill_candidate',host))
    short_items=[];rejected=[]
    for row in fills:
        if not color_is(row,1):continue
        for index,g in enumerate(get_parts(shape(row['geometry']))):
            if g.geom_type!='Polygon'or g.interiors or g.area*scale**2<3000:continue
            sides=rectangle_sides(g,scale)
            if sides is None:continue
            width,length,u=sides
            if not 50<=width<=300 or length<60:continue
            hs=ev.hatch(g,width,u)
            if not hs:continue
            # Check both diagonal families before selecting a parallel group.
            all_diagonals=[ev.straight[int(i)]for i in ev.htree.query(g)if ev.straight[int(i)].intersection(g).length>=.9*ev.straight[int(i)].length]
            if sum(a.crosses(b)for j,a in enumerate(all_diagonals)for b in all_diagonals[j+1:])>=3:continue
            density=sum(q[3].length*scale for q in hs)/(g.area*scale**2)
            if density<.002:continue
            if length<=650:
                ink=unary_union([h[3]for h in hs])
                if g.difference(ink.buffer(250/scale)).area>max(1/scale**2,g.area*.005):continue
            support,gap,refs=ev.boundary(g)
            if support<.98 or gap>10:
                if length<=650:rejected.append({'source_path':row['source_path'],'component':index,'reason':'incomplete_source_outline','support':support,'gap_mm':gap})
                continue
            if length>650:
                if len(hs)>=3 and 2*g.area/g.length*scale>=35:
                    anchors.append((row['source_path'],'independently_hatched_native_fill',g))
                continue
            explicit=ev.explicit_closed_outline(g)
            if not explicit:
                rejected.append({'source_path':row['source_path'],'component':index,'reason':'no_explicit_closed_native_stroke_outline'});continue
            short_items.append({'row':row,'component':index,'geometry':g,'hatches':hs,'width':width,'length':length,
                                'density':density,'support':support,'gap':gap,'refs':refs,'explicit':explicit})
    tree=STRtree([q[2]for q in anchors]);proposals=[]
    parent_count={}
    for q in short_items:
        parent_count.setdefault(q['row']['source_path'],set()).update(h[0]for h in q['hatches'])
    for q in short_items:
        sid=q['row']['source_path'];g=q['geometry'];contacts=[]
        # Every separate component needs two independent hatch parts. A sibling
        # component does not lend its evidence across a native white gap.
        if len(q['hatches'])<2:
            rejected.append({'source_path':sid,'component':q['component'],'reason':'insufficient_independent_hatch_parts'});continue
        for value in tree.query(g,predicate='dwithin',distance=1/scale):
            i=int(value);aid,kind,host=anchors[i]
            if aid==sid:continue
            contact=g.boundary.intersection(host.buffer(1/scale)).length*scale
            if contact>=40:contacts.append({'source_path':aid,'kind':kind,'contact_length_mm':contact})
        if not contacts:
            rejected.append({'source_path':sid,'component':q['component'],'reason':'no_independent_native_structure_contact'});continue
        out=g.difference(concrete)
        if out.area*scale**2<3000:continue
        proposals.append({'source_path':sid,'native_component_index':q['component'],'geometry':mapping(out),
                          'template_id':TEMPLATE,'classification':'short_hatched_partition_candidate_requires_review',
                          'source_boundary_parts':[list(k)for k in q['refs']],
                          'explicit_closed_source_outline_parts':[list(k)for k in q['explicit']],
                          'source_hatch_parts':[list(h[0])for h in q['hatches']],
                          'parent_independent_hatch_parts':len(parent_count[sid]),
                          'native_structure_contacts':contacts,'boundary_support_fraction':q['support'],
                          'maximum_unsupported_boundary_mm':q['gap'],'hatch_density_per_mm':q['density'],
                          'measured_rectangle_short_side_mm':q['width'],'measured_rectangle_long_side_mm':q['length'],
                          'nominal_width_mm':None,'material':None,'material_confirmed':False,'quantity_release_allowed':False,
                          'geometry_source':'unchanged_closed_native_fill_component_minus_native_gray_structural_fill_candidates',
                          'status':'requires_review'})
    return proposals,{'template_id':TEMPLATE,'native_anchors':len(anchors),'eligible_short_components':len(short_items),
                      'proposed_components':len(proposals),'rejected_components':rejected,
                      'material_expanded':False,'invented_caps':False,'prior_result_input':False}
