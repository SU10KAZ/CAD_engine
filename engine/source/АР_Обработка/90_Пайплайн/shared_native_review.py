"""Experimental native shared-joint / real multi-part cycle candidates.

Source only. Never changes the frozen short-component prototype or its rules.
Native component coordinates remain exact. Ink buffers are proof queries only.
Shared joints need independent transverse texture in a narrow confirmed peer,
matching hatch family, and ink support of both components' external boundary.
A real closed source cycle plus an independent gray painted host may support
a tiny one-hatch component. Neither mode confirms wall material or quantities.
"""
import math, re
import numpy as np
from shapely.geometry import shape, LineString, Point, mapping
from shapely.ops import unary_union, polygonize, linemerge
from shapely.strtree import STRtree
from shapely import get_parts
from short_native_review import Evidence, color_is, rectangle_sides

TEMPLATE='native-shared-joint-or-source-cycle-review-v1'

def ink_proof(boundary,ev):
    scale=ev.scale;parts=[];refs=set()
    for value in ev.tree.query(boundary,predicate='dwithin',distance=15/scale):
        i=int(value);r=ev.rows[i]
        tol=min(15/scale,max(.75/scale,(r.get('width_pdf_pt')or 0)/2+.1/scale))
        source_line=ev.lines[i];a,b=source_line.coords[0],source_line.coords[-1]
        vx,vy=b[0]-a[0],b[1]-a[1]
        cut=boundary.intersection(source_line.buffer(tol));accepted=[]
        for piece in get_parts(cut):
            if piece.geom_type!='LineString':continue
            pts=list(piece.coords)
            for c,d in zip(pts,pts[1:]):
                wx,wy=d[0]-c[0],d[1]-c[1];length=math.hypot(wx,wy)
                if length*scale<=.1:continue
                # A transverse hatch endpoint is not an independent material
                # boundary, even when dense ink covers a printed edge.
                if abs(vx*wy-vy*wx)/(source_line.length*length)>math.sin(math.radians(2)):continue
                accepted.append(LineString([c,d]))
        if accepted:parts.extend(accepted);refs.add((r['source_path'],r['part']))
    ink=unary_union(parts).buffer(.000001/scale)
    return ink,sorted(refs)

def missing_stats(boundary,support,scale):
    missing=boundary.difference(support)
    parts=list(get_parts(missing))
    if len(parts)>1:missing=linemerge(unary_union(parts))
    return missing,1-missing.length/max(boundary.length,1e-15),max((q.length*scale for q in get_parts(missing)),default=0)

def crossing_texture(g,ev):
    lines=[]
    for value in ev.htree.query(g):
        line=ev.straight[int(value)]
        if line.intersection(g).length<line.length*.9:continue
        a,b=line.coords[0],line.coords[-1];dx,dy=abs(b[0]-a[0]),abs(b[1]-a[1])
        if min(dx,dy)>0 and .7<dx/dy<1.4:lines.append(line)
    return sum(a.crosses(b)for j,a in enumerate(lines)for b in lines[j+1:])>=3

def hatch_angle(hatches):
    line=max(hatches,key=lambda q:q[3].length)[3]
    a,b=line.coords[0],line.coords[-1]
    return math.atan2(b[1]-a[1],b[0]-a[0])%math.pi

def long_faces(g,scale):
    pts=list(g.minimum_rotated_rectangle.exterior.coords)
    lengths=[math.dist(a,b)for a,b in zip(pts,pts[1:])];long=max(lengths)
    return [LineString([a,b])for a,b,L in zip(pts,pts[1:],lengths)if L>=long*.999]

def curved_symbols(strokes,scale):
    curves=[];refs=[]
    for row in strokes:
        pts=row['points']
        if len(pts)<4 or row.get('closed')or pts[0]==pts[-1]:continue
        xy=np.asarray(pts,dtype=float)*scale
        chord=np.linalg.norm(xy[-1]-xy[0])
        if chord<100:continue
        line=LineString(pts)
        if line.hausdorff_distance(LineString([pts[0],pts[-1]]))*scale<5:continue
        center0=xy.mean(axis=0);local=xy-center0
        fit=np.linalg.lstsq(np.column_stack((2*local,np.ones(len(local)))),np.sum(local**2,axis=1),rcond=None)[0]
        center=fit[:2]+center0;dist=np.linalg.norm(xy-center,axis=1);radius=float(dist.mean())
        angles=np.unwrap(np.arctan2(xy[:,1]-center[1],xy[:,0]-center[0]));sweep=abs(float(angles[-1]-angles[0]))*180/math.pi
        if 200<=radius<=6500 and 35<=sweep<=145 and float(np.max(abs(dist-radius)))<=6:
            curves.append(line);refs.append((row['source_path'],row['part']))
    return curves,refs

def source_cycle(g,ev):
    """Exact source noding, with complete original segments, never new caps."""
    direct=ev.explicit_closed_outline(g)
    if direct:return {'kind':'single_native_closed_stroke','source_parts':[list(k)for k in direct],
                       'source_cycle_geometry':mapping(g),'cycle_vs_native_area_mm2':0}
    scale=ev.scale;tol=.05/scale;segments=[];refs=[]
    dims=rectangle_sides(g,scale)
    if dims is None:return None
    u=dims[2];n=(-u[1],u[0])
    for value in ev.tree.query(g.boundary,predicate='dwithin',distance=tol):
        i=int(value);line=ev.lines[i]
        a,b=line.coords[0],line.coords[-1];v=(b[0]-a[0],b[1]-a[1]);L=line.length
        if min(abs(v[0]*u[1]-v[1]*u[0]),abs(v[0]*n[1]-v[1]*n[0]))/L>.00001:continue
        if line.intersection(g.boundary.buffer(tol)).length*scale<1:continue
        segments.append(line);r=ev.rows[i];refs.append((r['source_path'],r['part']))
    for face in polygonize(unary_union(segments)):
        if face.boundary.hausdorff_distance(g.boundary)*scale>.05:continue
        if face.symmetric_difference(g).area*scale**2>max(.01,g.area*scale**2*.001):continue
        sources=sorted({ref for line,ref in zip(segments,refs)if line.intersection(face.boundary).length*scale>.1})
        if len(sources)<3:continue
        return {'kind':'exact_closed_cycle_of_independent_native_parts','source_parts':[list(k)for k in sources],
                'source_cycle_geometry':mapping(face),'cycle_vs_native_area_mm2':face.symmetric_difference(g).area*scale**2}
    return None

def shared_network(nodes,scale):
    """Fixed-point external ink proof on real native shared-edge components.

Each node has its own independent contained hatch, thinness and local density.
Longitudinal ink is evaluated outside actual shared joints; an internal joint
does not require an extra physical stroke. Failed peers are removed and cannot
lend their unsupported edge to any surviving candidate.
"""
    tree=STRtree([q['g']for q in nodes]);adj={i:[]for i in range(len(nodes))};links={}
    for i,q in enumerate(nodes):
        for value in tree.query(q['g'],predicate='intersects'):
            j=int(value)
            if j<=i:continue
            peer=nodes[j]
            if peer['row']['source_path']==q['row']['source_path']:continue
            if abs(math.sin(q['hatch_angle']-peer['hatch_angle']))>math.sin(math.radians(7)):continue
            joint=q['g'].boundary.intersection(peer['g'].boundary)
            if joint.length*scale<max(40,min(q['width'],peer['width'])*.45):continue
            links[i,j]=joint;adj[i].append(j);adj[j].append(i)
    active=set(range(len(nodes)));metrics={};removed=[]
    while active:
        failed=[]
        for i in active:
            q=nodes[i];joints=[links[min(i,j),max(i,j)]for j in adj[i]if j in active]
            support=unary_union([q['ink_support'],*[g.buffer(.000001/scale)for g in joints]])
            missing,fraction,gap=missing_stats(q['g'].boundary,support,scale)
            metrics[i]={'external_boundary_support_fraction':fraction,'maximum_unsupported_external_boundary_mm':gap}
            if fraction<.995 or gap>2:failed.append(i)
        if not failed:break
        removed +=[{'source_path':nodes[i]['row']['source_path'],'component':nodes[i]['index'],**metrics[i]}for i in failed]
        active.difference_update(failed)
    def anchor_path(start,excluded):
        seen={excluded};pending=[(start,[start])]
        while pending:
            i,path=pending.pop(0)
            if i in seen or i not in active:continue
            seen.add(i);q=nodes[i]
            if len(q['hatches'])>=3 and q['length']>=350:return path
            pending +=[(j,path+[j])for j in adj[i]if j not in seen]
        return None
    proof_by_key={}
    for i in active:
        q=nodes[i]
        if q['length']>650:continue
        proofs=[]
        for j in adj[i]:
            if j not in active:continue
            peer=nodes[j];shared=links[min(i,j),max(i,j)]
            added=q['missing'].intersection(shared.buffer(.000001/scale))
            if added.length*scale<1:continue
            path=anchor_path(j,i)
            if path is None:continue
            dependencies=[]
            for k in adj[j]:
                if k not in active or k==i:continue
                r=nodes[k];joint=links[min(j,k),max(j,k)]
                dependencies.append({'source_path':r['row']['source_path'],'native_component_index':r['index'],
                                     'geometry':mapping(r['g']),'source_hatch_parts':[list(h[0])for h in r['hatches']],
                                     'shared_boundary_geometry':mapping(joint),**metrics[k]})
            proofs.append({'kind':'true_shared_native_boundary_in_fixed_point_hatched_source_network',
                'peer_source_path':peer['row']['source_path'],'peer_native_component_index':peer['index'],
                'peer_geometry':mapping(peer['g']),'peer_source_hatch_parts':[list(h[0])for h in peer['hatches']],
                'peer_source_boundary_parts':[list(k)for k in peer['ink_refs']],
                'shared_boundary_geometry':mapping(shared),'exact_shared_boundary_length_mm':shared.length*scale,
                'newly_supported_candidate_boundary_geometry':mapping(added),'newly_supported_candidate_boundary_mm':added.length*scale,
                'candidate_boundary_proof':metrics[i],'peer_boundary_proof':metrics[j],
                'independent_hatched_host_path':[{'source_path':nodes[k]['row']['source_path'],'native_component_index':nodes[k]['index'],
                    'independent_hatch_count':len(nodes[k]['hatches']),'measured_long_side_mm':nodes[k]['length']}for k in path],
                'peer_external_joint_dependencies':dependencies,'unsupported_peers_removed_to_fixed_point':True,
                'hatch_family_difference_deg':math.degrees(math.asin(min(1,abs(math.sin(q['hatch_angle']-peer['hatch_angle']))))),
                'material_confirmed':False})
        if proofs:proof_by_key[q['row']['source_path'],q['index']]=proofs
    return proof_by_key,{'native_links':len(links),'fixed_point_nodes':len(active),'removed_unsupported_nodes':removed}

def detect(fills,strokes,scale,spans=()):
    if not math.isfinite(scale)or scale<=0:raise ValueError('positive source-bound diagnostic scale required')
    ev=Evidence(strokes,scale);curves,curve_refs=curved_symbols(strokes,scale);curve_tree=STRtree(curves)
    equipment=[]
    for label in spans:
        if not re.fullmatch(r'Лф\s*[-–]\s*\d+',label['text'].strip(),re.I):continue
        point=Point((label['bbox'][0]+label['bbox'][2])/2,(label['bbox'][1]+label['bbox'][3])/2)
        for row in fills:
            g=shape(row['geometry'])
            if color_is(row,1)and g.area*scale**2>=1e6 and g.covers(point):equipment.append((row['source_path'],g,label))
    grays=[(r,index,g)for r in fills if color_is(r,.753)for index,g in enumerate(get_parts(shape(r['geometry'])))if g.geom_type=='Polygon'and g.area*scale**2>=30000]
    gray_tree=STRtree([q[2]for q in grays]);gray_union=unary_union([q[2]for q in grays])
    peers=[];shorts=[];rejected=[]
    for row in fills:
        if not color_is(row,1):continue
        for index,g in enumerate(get_parts(shape(row['geometry']))):
            if g.geom_type!='Polygon'or g.interiors or g.area*scale**2<3000:continue
            dims=rectangle_sides(g,scale)
            if dims is None:continue
            width,length,u=dims
            if not 50<=width<=300 or length<60:continue
            hatches=ev.hatch(g,width,u)
            if not hatches:continue
            if crossing_texture(g,ev):
                if length<=650:rejected.append({'source_path':row['source_path'],'component':index,'reason':'crossed_insulation_texture'})
                continue
            if any(g.intersection(domain).area>g.area*.05 for sid,domain,label in equipment):
                rejected.append({'source_path':row['source_path'],'component':index,'reason':'explicit_native_lift_domain'});continue
            interior=g.buffer(-.5/scale)
            curved=[curve_refs[int(i)]for i in curve_tree.query(interior)if curves[int(i)].intersection(interior).length*scale>=10]
            if curved:
                rejected.append({'source_path':row['source_path'],'component':index,'reason':'curved_native_opening_symbol_in_component','source_parts':[list(q)for q in curved]});continue
            ink=unary_union([h[3]for h in hatches]);density=ink.length*scale/(g.area*scale**2)
            if density<.002 or g.difference(ink.buffer(300/scale)).area>max(1/scale**2,g.area*.005):continue
            support,refs=ink_proof(g.boundary,ev)
            missing,fraction,gap=missing_stats(g.boundary,support,scale)
            item={'row':row,'index':index,'g':g,'width':width,'length':length,'u':u,'hatches':hatches,'hatch_angle':hatch_angle(hatches),
                  'ink_support':support,'ink_refs':refs,'missing':missing,'ink_fraction':fraction,'ink_gap':gap,'density':density}
            if length>650:
                faces=long_faces(g,scale)
                long_support=[missing_stats(face,support,scale)[1]for face in faces]
                # Peer independence is established by multiple native hatches,
                # full longitudinal faces and local texture across its length.
                if len(hatches)>=3:
                    item['long_face_support']=long_support;peers.append(item)
            else:shorts.append(item)
    nodes=[q for q in shorts+peers if q['g'].intersection(gray_union).area*scale**2<=.01]
    network_proofs,network_diagnostics=shared_network(nodes,scale)
    out=[]
    for q in shorts:
        sid=q['row']['source_path'];g=q['g'];proofs=[]
        if g.intersection(gray_union).area*scale**2>.01:
            rejected.append({'source_path':sid,'component':q['index'],'reason':'native_component_overlaps_gray_host_geometry'});continue
        proofs.extend(network_proofs.get((sid,q['index']),[]))
        cycle=None;hosts=[]
        if not proofs and q['ink_fraction']>=.995 and q['ink_gap']<=2:
            cycle=source_cycle(g,ev)
            if cycle:
                # 0.05 mm is a numeric adjacency query only. It accommodates
                # independent native float coordinates; it does not bridge or
                # add that interval to output geometry. Larger gaps fail.
                for value in gray_tree.query(g,predicate='dwithin',distance=.05/scale):
                    r,index,host=grays[int(value)]
                    contact=g.boundary.intersection(host.boundary.buffer(.05/scale))
                    if contact.length*scale<max(40,q['width']*.45):continue
                    hi,hr=ink_proof(contact,ev)
                    if missing_stats(contact,hi,scale)[1]<.995:continue
                    hosts.append({'source_path':r['source_path'],'native_component_index':index,'source_fill':r['fill'],
                                  'source_host_geometry':mapping(host),'native_distance_mm':g.distance(host)*scale,
                                  'query_tolerance_mm':.05,'supported_contact_geometry':mapping(contact),
                                  'contact_length_mm':contact.length*scale,'source_ink_parts':[list(k)for k in hr],
                                  'query_used_to_expand_geometry':False,'material_confirmed':False})
                if hosts:proofs.append({'kind':'actual_closed_source_cycle_and_independent_gray_painted_host','cycle':cycle,'native_hosts':hosts})
        if not proofs:
            rejected.append({'source_path':sid,'component':q['index'],'reason':'no_fully_proven_shared_joint_or_real_cycle_with_host',
                             'source_ink_fraction':q['ink_fraction'],'source_ink_max_gap_mm':q['ink_gap']});continue
        out.append({'source_path':sid,'native_component_index':q['index'],'geometry':mapping(g),
                    'template_id':TEMPLATE,'status':'REQUIRES_REVIEW','classification':'unknown_architectural_source_candidate',
                    'material':None,'nominal_width_mm':None,'engineer_approved':False,'quantity_release_allowed':False,
                    'source_hatch_parts':[list(h[0])for h in q['hatches']],
                    'source_boundary_parts':[list(k)for k in q['ink_refs']],
                    'source_ink_support_fraction_before_joint':q['ink_fraction'],
                    'source_ink_max_gap_before_joint_mm':q['ink_gap'],
                    'source_ink_unsupported_boundary_before_joint':mapping(q['missing']),
                    'measured_short_side_mm':q['width'],'measured_long_side_mm':q['length'],
                    'hatch_density_per_mm':q['density'],'proofs':proofs,
                    'geometry_source':'unchanged_native_fill_component_no_snap_no_new_caps',
                    'geometry_expanded':False,'source_polygon_unchanged':True})
    return out,{'template_id':TEMPLATE,'qualified_independent_peers':len(peers),'eligible_short_components':len(shorts),
                'candidates':len(out),'rejected_components':rejected,'native_network':network_diagnostics,'proof_queries_never_change_geometry':True,
                'existing_short_prototype_modified':False,'material_acceptance':False}
