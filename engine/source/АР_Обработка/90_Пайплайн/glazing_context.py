"""Source topology classification, never creates opaque material or door geometry."""
import numpy as np
from shapely.geometry import shape,LineString,Point,box,mapping
from shapely.ops import unary_union
from shapely.affinity import scale as sc
from shapely import get_parts,prepare

def classify(data,candidates):
    scale=data['summary']['mm_per_pdf_point'];crop=data['summary']['crop_pdf_display_pt']
    polygons=[shape(r['geometry'])for key in('monolith','masonry','insulation','compound_boards','compound_core')for r in data.get(key,[])]
    host=sc(unary_union(polygons),xfact=scale,yfact=scale,origin=(0,0))
    barriers=[LineString(q['axis_pdf']).buffer(2,cap_style=3)for q in candidates]
    for f in data.get('door_frames',[]):
        a,b=np.array(f['axis_pdf'])*scale;u=(b-a)/np.linalg.norm(b-a)
        barriers.append(LineString([a-u*130,b+u*130]).buffer(2,cap_style=3))
    for b in data.get('facade_bays',[]):
        r=b['original_region_pdf_pt'];plane=b['host_plane_pdf_pt']
        axis=[(plane,r[1]),(plane,r[3])]if b['axis']=='y'else[(r[0],plane),(r[2],plane)]
        barriers.append(LineString(np.array(axis)*scale).buffer(2,cap_style=3))
    extent=sc(box(*crop),xfact=scale,yfact=scale,origin=(0,0))
    free=extent.difference(unary_union([host,*barriers]).buffer(.5,join_style=2))
    cells=[g for g in get_parts(free)if g.geom_type=='Polygon']
    outside=unary_union([g for g in cells if g.distance(extent.boundary)<1]);prepare(outside)
    inside=unary_union([g for g in cells if g.distance(extent.boundary)>=1]);prepare(inside)
    def boundary(axis):
        a,b=np.array(axis.coords);u=(b-a)/axis.length;n=np.array([-u[1],u[0]])
        probes=[np.array(axis.interpolate(t,normalized=True).coords[0])for t in(.15,.35,.5,.65,.85)]
        sides=[]
        for sign in(-1,1):
            sides.append([('outside'if outside.covers(Point(q+n*sign*300))else'inside'if inside.covers(Point(q+n*sign*300))else'host')for q in probes])
        external=max(sum(x=='outside'for x in s)for s in sides)
        internal=max(sum(x=='inside'for x in s)for s in sides)
        status='facade_two_sided'if external>=3 and internal>=3 else'exterior_both_sides'if all(sum(x=='outside'for x in s)>=3 for s in sides)else'interior'if all(sum(x=='inside'for x in s)>=3 for s in sides)else'unresolved'
        return status,sides
    glazing=[]
    for c in candidates:
        status,sides=boundary(LineString(c['axis_pdf']))
        glazing.append({**c,'facade_context':status,'side_probes':sides,'axis_pdf':(np.array(c['axis_pdf'])/scale).tolist(),
            'axis_units':'pdf_display_pt','nominal_height_mm':None,'window_or_full_height_glazing':None})
    doors=[]
    for f in data.get('door_frames',[]):
        axis=LineString(np.array(f['axis_pdf'])*scale);status,sides=boundary(axis)
        if status=='facade_two_sided':
            links=[g['id']for g,c in zip(glazing,candidates)if axis.distance(LineString(c['axis_pdf']))<=150]
            doors.append({'opening_id':f['opening_id'],'classification':'entrance_door_candidate',
                'source':'existing_source_door_block_and_two_sided_facade_context','facade_context':status,
                'glazing_assembly_candidates':links,'side_probes':sides,'height_mm':None,'type_confirmed':False})
    return glazing,doors
