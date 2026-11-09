"""Conservative native stepped-profile bays, without facade extrema or sheet IDs.

Input: fresh clipped native PDF strokes/fills/hatches in display points, and mm/pt.
Output: source-backed linear candidates only. No material, nominal size, or product
classification is generated. Known door/cladding source keys must be supplied by
the caller. This is a separate variant, not a relaxation of bare parallel lines.
"""
import math
import numpy as np
from shapely.geometry import Polygon, LineString, Point, shape
from shapely.ops import unary_union
from shapely.affinity import scale as scaling
from shapely.strtree import STRtree

EPS = .20  # numerical PDF vertex tolerance, mm

def _unit(v):
    v=np.asarray(v,dtype=float);v=v/np.linalg.norm(v)
    return -v if v[0]<-1e-7 or abs(v[0])<1e-7 and v[1]<0 else v

def _parts(g):
    return [g] if g.geom_type=='LineString' else [x for x in getattr(g,'geoms',[])if x.geom_type=='LineString']

def _segments(strokes,scale):
    result=[]
    for r in strokes:
        if r.get('width_pdf_pt',0)*scale>35:continue
        for segment,(a,b) in enumerate(zip(r['points'],r['points'][1:])):
            a=np.array(a)*scale;b=np.array(b)*scale;length=float(np.linalg.norm(b-a))
            if length<.05:continue
            result.append({'key':(r['source_path'],r['part']),'segment':segment,'a':a,'b':b,
                'line':LineString([a,b]),'length':length,'u':_unit(b-a),'row':r})
    return result

def _stepped_section(g):
    """An actual closed narrow silhouette with two symmetric side notches."""
    if g.geom_type!='Polygon' or not g.is_valid or g.interiors:return None
    coords=np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
    sides=[(np.linalg.norm(b-a),b-a)for a,b in zip(coords,np.roll(coords,-1,axis=0))]
    width,vector=min(sides,key=lambda z:z[0]);depth=max(z[0]for z in sides)
    if not 20<=width<=100 or not 120<=depth<=400 or not 2.5<=depth/width<=12:return None
    if not .60<=g.area/(width*depth)<=.97:return None
    u=_unit(vector);v=np.array([-u[1],u[0]])
    points=np.array(g.exterior.coords);xs=points@u;ys=points@v
    if any(min(abs(float((b-a)@u)),abs(float((b-a)@v)))>EPS for a,b in zip(points,points[1:])):return None
    lo,hi=float(xs.min()),float(xs.max());bot,top=float(ys.min()),float(ys.max())
    levels=[]
    for y in sorted(ys):
        if not levels or y-levels[-1]>EPS:levels.append(float(y))
    bands=[]
    for y0,y1 in zip(levels,levels[1:]):
        if y1-y0<=EPS:continue
        y=(y0+y1)/2;cut=g.intersection(LineString([u*(lo-1)+v*y,u*(hi+1)+v*y]))
        lines=_parts(cut)
        if len(lines)!=1:return None
        pr=np.array(lines[0].coords)@u;left,right=float(pr.min()),float(pr.max())
        band={'lo':y0,'hi':y1,'left':left,'right':right,'width':right-left}
        if bands and abs(bands[-1]['left']-left)<EPS and abs(bands[-1]['right']-right)<EPS:bands[-1]['hi']=y1
        else:bands.append(band)
    if len(bands)!=3:return None
    a,b,c=bands
    if max(abs(a['width']-width),abs(c['width']-width))>EPS:return None
    if not .2<=b['width']/width<=.7:return None
    if min(b['left']-lo,hi-b['right'])<width*.12:return None
    if not .05<=(b['hi']-b['lo'])/depth<=.7:return None
    if abs((b['left']+b['right'])/2-(lo+hi)/2)>EPS:return None
    return {'u':u,'v':v,'lo':lo,'hi':hi,'bot':bot,'top':top,'width':float(width),'depth':float(depth),
            'bands':bands,'geometry':g}

def detect(strokes,fills,hatches,scale,excluded_source_keys=()):
    forbidden=set(map(tuple,excluded_source_keys));segments=_segments(strokes,scale)
    if not segments:return {'supports':[],'bays':[],'rejected':[]}
    tree=STRtree([s['line']for s in segments]);supports=[]
    for f in fills:
        if not f.get('fill') or min(f['fill'])<.99 or f.get('source_clip_evidence'):continue
        g=scaling(shape(f['geometry']),xfact=scale,yfact=scale,origin=(0,0));section=_stepped_section(g)
        if section is None:continue
        # Every edge has existing black native ink. No closing chord is invented.
        boundary=g.boundary;contour=[]
        for idx in tree.query(boundary.buffer(EPS)):
            s=segments[int(idx)]
            if s['key']in forbidden:continue
            covered=s['line'].intersection(boundary.buffer(EPS)).length
            if covered>=s['length']*.98:contour.append(s)
        ink=unary_union([s['line']for s in contour])
        missing=boundary.difference(ink.buffer(EPS)).length
        if missing>EPS:continue
        supports.append({**section,'source_fill':f['source_path'],'contour':contour,'uncovered_boundary_mm':missing})
    opaque=[]
    for f in fills:
        if f.get('fill') and min(f['fill'])<.98:
            opaque.append((f['source_path'],scaling(shape(f['geometry']),xfact=scale,yfact=scale,origin=(0,0))))
    hatchlines=[(r,LineString(np.array(r['points'])*scale))for r in hatches if len(r['points'])>1]
    bays=[];rejected=[]
    for first in supports:
        u,v=first['u'],first['v'];neighbors=[]
        for second in supports:
            if first is second or abs(float(second['u']@u))<.99999:continue
            pts=np.array(second['geometry'].exterior.coords);xs=pts@u;ys=pts@v
            if max(abs(float(ys.min())-first['bot']),abs(float(ys.max())-first['top']))>EPS:continue
            gap=float(xs.min())-first['hi']
            if 0<gap<=10000:neighbors.append((gap,second,float(xs.min())))
        if not neighbors:continue
        gap,second,end=min(neighbors,key=lambda x:x[0]);start=first['hi']
        if gap<200:continue
        core=Polygon([u*x+v*y for x,y in((start,first['bot']),(end,first['bot']),(end,first['top']),(start,first['top']))])
        interior=core.buffer(-1)
        pair=[first['source_fill'],second['source_fill']]
        obstacles=[sid for sid,g in opaque if g.intersection(interior).area>max(1,interior.area*.005)]
        hatchhits=[r for r,g in hatchlines if g.intersection(interior).length>=10]
        black_diagonal=[]
        for idx in tree.query(interior):
            s=segments[int(idx)];direction=abs(float(s['u']@u))
            if .1<direction<.99 and 20<=s['length']<=400 and interior.intersection(s['line']).length>=s['length']*.8:
                black_diagonal.append(s)
        if obstacles or len(hatchhits)>=2 or len(black_diagonal)>=4:
            rejected.append({'support_fills':pair,'reason':'opaque_or_hatched_native_infill','opaque_fills':obstacles,
                'hatch_sources':sorted(set((r['source_path'],r['part'])for r in hatchhits)),
                'black_diagonal_sources':sorted(set(s['key']for s in black_diagonal))});continue
        rails=[]
        for idx in tree.query(core.buffer(EPS)):
            s=segments[int(idx)]
            if abs(float(s['u']@u))<.99999:continue
            xs=[float(q@u)for q in(s['a'],s['b'])];ys=[float(q@v)for q in(s['a'],s['b'])]
            if max(ys)-min(ys)>EPS:continue
            if abs(min(xs)-start)>EPS or abs(max(xs)-end)>EPS:continue
            y=sum(ys)/2
            if first['bot']-EPS<=y<=first['top']+EPS:rails.append((y,s))
        if any(s['key']in forbidden for _,s in rails):
            rejected.append({'support_fills':pair,'reason':'known_door_or_excluded_source'});continue
        groups=[]
        for y,s in sorted(rails,key=lambda q:q[0]):
            if groups and abs(groups[-1][0]-y)<=EPS:groups[-1][1].append(s)
            else:groups.append([y,[s]])
        if len(groups)<3:continue
        if groups[0][0]-first['bot']>EPS or first['top']-groups[-1][0]>EPS:continue
        narrow=[(a,b) for i,a in enumerate(groups)for b in groups[i+1:]
            if 4<=b[0]-a[0]<=25 and a[0]-first['bot']>2 and first['top']-b[0]>2]
        # Require the thin internal strip to be an actual native white polygon,
        # bounded by two rails and the two real profiles, not a constructed box.
        strips=[]
        for lower,upper in narrow:
            strip=Polygon([u*x+v*y for x,y in((start,lower[0]),(end,lower[0]),(end,upper[0]),(start,upper[0]))])
            for f in fills:
                if not f.get('fill')or min(f['fill'])<.99:continue
                g=scaling(shape(f['geometry']),xfact=scale,yfact=scale,origin=(0,0))
                if g.geom_type=='Polygon' and g.symmetric_difference(strip).area<=strip.area*.003:
                    strips.append({'source_fill':f['source_path'],'rail_sources':[[*s['key']]for gr in(lower,upper)for s in gr[1]],
                                   'measured_strip_thickness_mm':upper[0]-lower[0]})
        # Screen bars must not turn into glass. Probe full native segments only.
        bars=[]
        for idx in tree.query(interior):
            s=segments[int(idx)]
            if abs(float(s['u']@u))>.025 or not 80<=s['length']<=400:continue
            x=float((s['a']+s['b'])@u/2)
            if start+30<x<end-30 and interior.intersection(s['line']).length>=s['length']*.7:bars.append(x)
        stations=[]
        for x in sorted(bars):
            if not stations or x-stations[-1]>20:stations.append(x)
        gaps=np.diff(stations)
        periodic=len(gaps)>=4 and float(np.median(gaps))<450 and float(np.mean(np.abs(gaps-np.median(gaps))<=.2*np.median(gaps)))>=.8
        if periodic:
            rejected.append({'support_fills':pair,'reason':'periodic_screen_bars','bar_stations_mm':stations});continue
        parts={}
        for role,ss in [('longitudinal_profile',[s for _,s in rails]),('native_end_profile',first['contour']+second['contour'])]:
            for s in ss:
                key=(s['key'],s['segment']);parts[key]={'source_path':s['key'][0],'part':s['key'][1],
                    'source_segment':s['segment'],'points':[(s['a']/scale).tolist(),(s['b']/scale).tolist()],'role':role}
        bays.append({'support_fills':pair,'support_contour_sources':[
            sorted(set(s['key']for s in q['contour']))for q in(first,second)],
            'axis_pdf':[(u*x+v*(first['bot']+first['top'])/2).tolist()for x in(start,end)],
            'axis_units':'mm_display','measured_profile_gap_mm':gap,'measured_profile_depth_mm':first['depth'],
            'rail_offsets_from_profile_front_mm':[y-first['bot']for y,_ in groups],
            'native_thin_infill_strips':strips,'parts':list(parts.values()),
            'status':'source_framed_glazing_candidate_requires_review'if strips else'source_framed_bay_infill_unknown',
            'two_independent_native_profile_supports':True,'facade_context':'not_inferred_from_sheet_extrema',
            'glass_material_confirmed':False,'complete_window_unit_confirmed':False,
            'nominal_width_mm':None,'nominal_height_mm':None,'product_system':None,
            'quantity_release_allowed':False,'material_geometry_created':False})
    return {'supports':[{'source_fill':q['source_fill'],'contour_sources':sorted(set(s['key']for s in q['contour'])),
        'width_mm':q['width'],'depth_mm':q['depth'],'uncovered_boundary_mm':q['uncovered_boundary_mm']}for q in supports],
        'bays':bays,'rejected':rejected}
