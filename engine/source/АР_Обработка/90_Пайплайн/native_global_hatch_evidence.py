"""Source-global hatch evidence with independent native local parts."""
import math,json,hashlib
from shapely.geometry import shape
from shapely import get_parts
from short_native_review import color_is,rectangle_sides
from native_crossed_texture_evidence import crossing_texture

def angle(line):
    a,b=line.coords[0],line.coords[-1]
    return math.atan2(b[1]-a[1],b[0]-a[0])%math.pi

def difference(a,b):return math.degrees(math.asin(min(1,abs(math.sin(a-b)))))

def key(r):return r['source_path'],r.get('native_part',r['part'])

def family_model(fills,ev):
    """Global modes require many actual hatches in independent native fills.

    Existing wall-relative rules supply seeds; source IDs/coordinates/boxes
    never specify a family. This model alone cannot qualify a local component.
    """
    groups=[]
    for r in fills:
        if not color_is(r,1):continue
        for index,g in enumerate(get_parts(shape(r['geometry']))):
            if g.geom_type!='Polygon' or g.interiors:continue
            dims=rectangle_sides(g,ev.scale)
            if not dims or not 50<=dims[0]<=300 or dims[1]<60:continue
            hs=ev.hatch(g,dims[0],dims[2])
            if len(hs)<2 or crossing_texture(g,ev):continue
            for ref,offset,row,line in hs:
                a=angle(line)
                group=next((z for z in groups if difference(a,z['angle'])<=7),None)
                if group is None:group={'angle':a,'parts':set(),'fills':set()};groups.append(group)
                group['parts'].add(tuple(ref));group['fills'].add((r['source_path'],index))
    return [{'angle':q['angle'],'angle_deg':math.degrees(q['angle']),
        'independent_seed_parts':len(q['parts']),'independent_seed_fills':len(q['fills']),
        'seed_parts_sha256':hashlib.sha256(json.dumps(sorted(q['parts'])).encode()).hexdigest()}
        for q in groups if len(q['parts'])>=20 and len(q['fills'])>=5]

def global_hatch(g,width,u,ev,families):
    groups=[[] for _ in families];rejected=[];s=ev.scale
    interior=g.buffer(-.5/s)
    for hit in ev.htree.query(g):
        i=int(hit);line=ev.straight[i];r=ev.refs[i]
        if not 30<=line.length*s<=1000 or line.intersection(g).length<line.length*.9:continue
        a,b=line.coords[0],line.coords[-1];dx,dy=b[0]-a[0],b[1]-a[1]
        transverse=abs(-dx*u[1]+dy*u[0])*s
        local_interior=line.intersection(interior).length/line.length
        rel=math.degrees(math.acos(min(1,abs((dx*u[0]+dy*u[1])/line.length))))
        group=next((j for j,f in enumerate(families) if difference(angle(line),f['angle'])<=7),None)
        reasons=[]
        if transverse<width*.45:reasons.append('insufficient_local_transverse_span')
        if local_interior<.5:reasons.append('boundary_only_or_no_local_interior_ink')
        if group is None:reasons.append('not_supported_by_source_global_hatch_family')
        if reasons:rejected.append({'source_part':list(key(r)),'reasons':reasons,'relative_angle_deg':rel});continue
        normal=(-math.sin(families[group]['angle']),math.cos(families[group]['angle']))
        offset=(a[0]*normal[0]+a[1]*normal[1])*s
        groups[group].append((key(r),offset,r,line))
    independent=[]
    for group in groups:
        rows=[]
        for item in sorted(group,key=lambda v:v[1]):
            if any(item[0]==v[0] or abs(item[1]-v[1])<2 for v in rows):continue
            rows.append(item)
        if len(rows)>len(independent):independent=rows
    return independent,rejected
