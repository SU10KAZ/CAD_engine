"""Pilot facade-profile scanner. No window-unit counts are released."""
from __future__ import annotations
import json
import base64
import math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import pipeline as p
from shapely.geometry import LineString,box
from shapely.ops import unary_union
from shapely.strtree import STRtree
import door_detector as dd
from verify_dwg import canonical_line
from pilot import OUT,convert_files

T=json.loads((Path(__file__).resolve().parent/'templates'/'facade-glazing-profile-v1.json').read_text(encoding='utf-8'))
LAMELLA=json.loads((Path(__file__).resolve().parent/'templates'/'lamella-screen-v1.json').read_text(encoding='utf-8'))
LAYER='04_ОКОННЫЕ_И_ВИТРАЖНЫЕ_ПРОФИЛИ'
ATTACHMENT_LAYER='04_ПРОФИЛИ_У_УТЕПЛИТЕЛЯ'
LAMELLA_LAYER='08_ЛАМЕЛИ_ТЕХНИШ_КАНДИДАТЫ'
COMMON_LAYER='QA_ОБЩИЕ_УЗЛЫ_ОКОН_И_ЛАМЕЛЕЙ'


def merged(intervals):
    result=[]
    for lo,hi in sorted(intervals):
        if result and lo<=result[-1][1]+.02:
            result[-1][1]=max(hi,result[-1][1])
        else:
            result.append([lo,hi])
    return result


HOST_THICKNESS_TOL_MM=2.0
EDGE_TOL_PT=.05


def host_thickness_mm(solids,side,plane,lo,hi,scale):
    """Thickness of the wall that hosts a bay: depth (normal to the facade plane) of the monolith supports that end exactly at the bay edges.

    The supports touching the facade plane whose along-interval ends at `lo` (before) or starts at `hi` (after) must agree within
    HOST_THICKNESS_TOL_MM; any disagreement, or no support at either edge, leaves the host undetermined (None): nothing is guessed.
    Supports deeper than host_thickness_max_mm are not the piers of a window: the gap between them is a passage between
    building blocks or a stair and lift core, so the host stays undetermined and no window is written for the bay."""
    vertical=side in('left','right')
    touching={'left':lambda r:r.x0<=plane+.03,'right':lambda r:r.x1>=plane-.03,'top':lambda r:r.y0<=plane+.03,'bottom':lambda r:r.y1>=plane-.03}[side]
    along=(lambda r:(r.y0,r.y1))if vertical else(lambda r:(r.x0,r.x1))
    depth=(lambda r:r.x1-r.x0)if vertical else(lambda r:r.y1-r.y0)
    values=[depth(r)*scale for r in solids if touching(r)and(abs(along(r)[1]-lo)<=EDGE_TOL_PT or abs(along(r)[0]-hi)<=EDGE_TOL_PT)]
    if not values or max(values)-min(values)>HOST_THICKNESS_TOL_MM:return None
    thickness=sum(values)/len(values)
    return thickness if thickness<=T['host_thickness_max_mm']else None


def find_bays(drawings,core,scale,solid_grays=(.753,)):
    # Facade supports are the monolith fills; their gray comes from the sheet's material profile (default: the first project's .753).
    solids=[p.fitz.Rect(d['rect']) for d in drawings if d['type'] in ('f','fs') and any(p.isgray(d.get('fill'),gray) for gray in solid_grays) and core.contains(d['rect'])]
    x0,y0=min(r.x0 for r in solids),min(r.y0 for r in solids)
    x1,y1=max(r.x1 for r in solids),max(r.y1 for r in solids)
    depth0,depth1=T['profile_outward_offset_min_mm']/scale,T['profile_outward_offset_max_mm']/scale
    contexts=[('left','y',x0,[(r.y0,r.y1) for r in solids if r.x0<=x0+.03 and r.x1>=x0-.03]),
              ('right','y',x1,[(r.y0,r.y1) for r in solids if r.x0<=x1+.03 and r.x1>=x1-.03]),
              ('top','x',y0,[(r.x0,r.x1) for r in solids if r.y0<=y0+.03 and r.y1>=y0-.03]),
              ('bottom','x',y1,[(r.x0,r.x1) for r in solids if r.y0<=y1+.03 and r.y1>=y1-.03])]
    bays=[]
    for side,axis,plane,intervals in contexts:
        barriers=merged(intervals)
        for previous,following in zip(barriers,barriers[1:]):
            lo,hi=previous[1],following[0]
            if not T['opening_length_min_mm']<=(hi-lo)*scale<=T['opening_length_max_mm']:
                continue
            if side=='left':
                region=[plane-depth1,lo,plane-depth0,hi]
            elif side=='right':
                region=[plane+depth0,lo,plane+depth1,hi]
            elif side=='top':
                region=[lo,plane-depth1,hi,plane-depth0]
            else:
                region=[lo,plane+depth0,hi,plane+depth1]
            bays.append({'id':f'GLAZING_BAY_{len(bays)+1:03}','side':side,'axis':axis,'host_plane_pdf_pt':plane,
                         'length_mm':(hi-lo)*scale,'region_pdf_pt':region,'parts':[],
                         'support_before_pdf_pt':previous,'support_after_pdf_pt':following,
                         'host_thickness_mm':host_thickness_mm(solids,side,plane,lo,hi,scale)})
    return bays


def projection(points,side,plane,scale):
    along=[(y if side in ('left','right') else x)*scale for x,y in points]
    if side=='left':
        normal=[(plane-x)*scale for x,y in points]
    elif side=='right':
        normal=[(x-plane)*scale for x,y in points]
    elif side=='top':
        normal=[(plane-y)*scale for x,y in points]
    else:
        normal=[(y-plane)*scale for x,y in points]
    return along,normal


def cap_rows(entries,side,plane,scale):
    rows={}
    for element,points in entries:
        along,normal=projection(points,side,plane,scale)
        if (max(along)-min(along)<.25 and abs(min(normal))<8 and 140<=max(normal)<=250):
            coordinate=sum(along)/len(along)
            rows.setdefault(round(coordinate,1),{'coordinate_mm':coordinate,'source_parts':[]})['source_parts'].append(list(element.key))
    return sorted(rows.values(),key=lambda q:q['coordinate_mm'])


def profile_joints(rows):
    groups=[]
    for row in rows:
        coordinate=row['coordinate_mm']
        if groups and coordinate-groups[-1]['hi']<=12 and coordinate-groups[-1]['lo']<=25:
            groups[-1]['hi']=coordinate
            groups[-1]['rows'].append(row)
        else:
            groups.append({'lo':coordinate,'hi':coordinate,'rows':[row]})
    joints=[]
    used=set()
    proposals=[]
    for index,(a,b) in enumerate(zip(groups,groups[1:])):
        span=b['hi']-a['lo']
        if T['joint_profile_min_span_mm']<=span<=T['joint_profile_max_span_mm']:
            proposals.append((abs(span-T['joint_profile_typical_span_mm']),index,a,b))
    for _,index,a,b in sorted(proposals):
        if index in used or index+1 in used:
            continue
        joints.append({'lo_mm':a['lo'],'hi_mm':b['hi'],'center_mm':(a['lo']+b['hi'])/2,
                       'rows':a['rows']+b['rows']})
        used.update([index,index+1])
    return sorted(joints,key=lambda j:j['center_mm'])


def frame_bridges(rows,bay,scale):
    result=[]
    for support in (bay.get('support_before_pdf_pt'),bay.get('support_after_pdf_pt')):
        if not support:
            continue
        start,end=support[0]*scale,support[1]*scale
        before=max((r for r in rows if r['coordinate_mm']<=start+1),key=lambda r:r['coordinate_mm'],default=None)
        after=min((r for r in rows if r['coordinate_mm']>=end-1),key=lambda r:r['coordinate_mm'],default=None)
        if (before and after and start-before['coordinate_mm']<=T['joint_face_search_mm']
                and after['coordinate_mm']-end<=T['joint_face_search_mm']):
            lo,hi=before['coordinate_mm'],after['coordinate_mm']
            if 0<hi-lo<2000:
                result.append({'lo_mm':lo,'hi_mm':hi,'support_mm':[start,end],
                               'rows':[r for r in rows if lo-1<=r['coordinate_mm']<=hi+1],
                               'role':'shared_profile_in_front_of_insulation'})
    return result


def lamella_evidence(entries,bay,scale):
    side=bay.get('side','left')
    plane=bay.get('host_plane_pdf_pt',0)
    region=p.fitz.Rect(bay.get('original_region_pdf_pt',bay['region_pdf_pt']))
    lo,hi=(region.y0*scale,region.y1*scale) if bay['axis']=='y' else (region.x0*scale,region.x1*scale)
    coordinates=[]
    for element,points in entries:
        along,normal=projection(points,side,plane,scale)
        depth=max(normal)-min(normal)
        if (max(along)-min(along)<.3 and lo<=min(along)<=hi and min(normal)>=-1 and max(normal)<=350
                and LAMELLA['minimum_bar_depth_mm']<=depth<=LAMELLA['maximum_bar_depth_mm']):
            coordinates.append(sum(along)/len(along))
    clusters=[]
    for coordinate in sorted(set(round(v,1) for v in coordinates)):
        if clusters and coordinate-clusters[-1][-1]<=LAMELLA['bar_edge_merge_mm'] and coordinate-clusters[-1][0]<=LAMELLA['bar_edge_merge_mm']:
            clusters[-1].append(coordinate)
        else:
            clusters.append([coordinate])
    centers=[sum(c)/len(c) for c in clusters]
    differences=[b-a for a,b in zip(centers,centers[1:])]
    if not differences:
        return {'matched':False,'bar_groups':len(centers)}
    median=sorted(differences)[len(differences)//2]
    regular=sum(abs(d-median)<=median*LAMELLA['spacing_relative_tolerance'] for d in differences)/len(differences)
    return {'matched':len(centers)>=LAMELLA['minimum_repeated_bar_groups'] and regular>=LAMELLA['minimum_regular_spacing_fraction'],
            'bar_groups':len(centers),'median_spacing_mm':median,'regular_spacing_fraction':regular}


def detect(bays,elements,scale):
    entries=[(element,[(x/scale,-y/scale) for x,y in element.points]) for element in elements]
    context={}
    for bay in bays:
        side=bay.get('side')
        if side and 'host_plane_pdf_pt' in bay:
            key=(side,bay['host_plane_pdf_pt'])
            if key not in context:
                rows=cap_rows(entries,side,bay['host_plane_pdf_pt'],scale)
                context[key]=(rows,profile_joints(rows))
            rows,joints=context[key]
            original=list(bay['region_pdf_pt'])
            bay['original_region_pdf_pt']=original
            start,end=(original[1]*scale,original[3]*scale) if bay['axis']=='y' else (original[0]*scale,original[2]*scale)
            first=min(joints,key=lambda j:abs(j['center_mm']-start),default=None)
            last=min(joints,key=lambda j:abs(j['center_mm']-end),default=None)
            first=first if first and abs(first['center_mm']-start)<=T['joint_face_search_mm'] else None
            last=last if last and abs(last['center_mm']-end)<=T['joint_face_search_mm'] else None
            new_start=first['hi_mm'] if first else start
            new_end=last['lo_mm'] if last else end
            if new_end-new_start>max(250,(end-start)*.25):
                if bay['axis']=='y':
                    bay['region_pdf_pt'][1],bay['region_pdf_pt'][3]=new_start/scale,new_end/scale
                else:
                    bay['region_pdf_pt'][0],bay['region_pdf_pt'][2]=new_start/scale,new_end/scale
            bay['end_joints']=[j for j in (first,last) if j]
            bay['frame_bridges']=frame_bridges(rows,bay,scale)
            bay['boundary_method']='profile_joint_faces' if first and last else 'profile_joints_with_structural_fallback'
        else:
            rows=[]
        region=p.fitz.Rect(bay['region_pdf_pt'])
        clip=box(region.x0,region.y0,region.x1,region.y1)
        seen={}
        for element,points in entries:
            bounds=p.fitz.Rect(min(x for x,y in points),min(y for x,y in points),max(x for x,y in points),max(y for x,y in points))
            if not p.overlaps(region,bounds):
                continue
            if T['require_complete_normal_profile']:
                # A gridline passing through a window does not become a frame
                # crosspiece merely because clipping creates short endpoints.
                normal_min,normal_max=(bounds.x0,bounds.x1) if bay['axis']=='y' else (bounds.y0,bounds.y1)
                allowed_min,allowed_max=(region.x0,region.x1) if bay['axis']=='y' else (region.y0,region.y1)
                if normal_min<allowed_min-.03 or normal_max>allowed_max+.03:
                    continue
            geometry=LineString(points).intersection(clip)
            pieces=[geometry] if geometry.geom_type=='LineString' else [g for g in getattr(geometry,'geoms',[]) if g.geom_type=='LineString']
            for piece in pieces:
                if piece.is_empty or piece.length*scale<.2:
                    continue
                coords=list(piece.coords)
                key=canonical_line([(x*scale,y*scale) for x,y in coords])
                if key in seen:
                    seen[key]['source_parts'].append(list(element.key))
                else:
                    seen[key]={'source_parts':[list(element.key)],'points_pdf_pt':coords,'role':'frame_profile'}
        parts=list(seen.values())
        long=[]
        cross=[]
        for part in parts:
            xs=[q[0] for q in part['points_pdf_pt']]
            ys=[q[1] for q in part['points_pdf_pt']]
            normal,along=(xs,ys) if bay['axis']=='y' else (ys,xs)
            extent=(max(along)-min(along))*scale
            thickness=(max(normal)-min(normal))*scale
            if thickness<T['normal_alignment_tolerance_mm'] and extent>=T['longitudinal_line_min_mm']:
                long.append(sum(normal)/len(normal)*scale)
            if thickness>=10 and extent<250:
                cross.append(part)
        distinct=sorted(set(round(v,1) for v in long))
        parallel=any(T['parallel_profile_separation_min_mm']<=b-a<=T['parallel_profile_separation_max_mm'] for n,a in enumerate(distinct) for b in distinct[n+1:])
        bay.update(template_id=T['id'],parts=parts,longitudinal_profile_offsets_mm=distinct,short_cross_profiles=len(cross),
                   status='profile_template_matched' if parallel and len(cross)>=T['minimum_short_cross_profiles'] else 'profile_needs_review',
                   complete_window_unit_confirmed=False,element_class='window_or_curtainwall_element',
                   infill_and_operability='not_determined_stage_2')
        if not side:
            continue
        screen=lamella_evidence(entries,bay,scale)
        bay['lamella_evidence']=screen
        if screen['matched']:
            bay.update(status='lamella_screen_candidate',element_class='lamella_or_grille_screen',is_window=False,
                       template_id=LAMELLA['id'])
            continue
        bay['is_window']=bay['status']=='profile_template_matched'
        if not bay['is_window']:
            continue
        along_lo,along_hi=(region.y0*scale,region.y1*scale) if bay['axis']=='y' else (region.x0*scale,region.x1*scale)
        centers=[r['coordinate_mm'] for r in rows if along_lo-50<=r['coordinate_mm']<=along_hi+50]
        for joint in bay.get('end_joints',[]):
            centers.extend(r['coordinate_mm'] for r in joint['rows'])
        for bridge in bay.get('frame_bridges',[]):
            centers.extend(r['coordinate_mm'] for r in bridge['rows'])
        for element,points in entries:
            along,normal=projection(points,side,bay['host_plane_pdf_pt'],scale)
            if (min(normal)>=T['profile_outward_offset_min_mm']-1 and max(normal)<=T['profile_outward_offset_max_mm']+1):
                for bridge in bay.get('frame_bridges',[]):
                    lo,hi=bridge['lo_mm']/scale,bridge['hi_mm']/scale
                    rectangle=(box(region.x0,lo,region.x1,hi) if bay['axis']=='y' else box(lo,region.y0,hi,region.y1))
                    clipped=LineString(points).intersection(rectangle)
                    pieces=[clipped] if clipped.geom_type=='LineString' else [g for g in getattr(clipped,'geoms',[]) if g.geom_type=='LineString']
                    for piece in pieces:
                        if piece.is_empty or piece.length*scale<.2:
                            continue
                        coords=list(piece.coords)
                        key=canonical_line([(x*scale,y*scale) for x,y in coords])
                        if key not in seen:
                            seen[key]={'source_parts':[list(element.key)],'points_pdf_pt':coords,'role':'attachment_profile'}
            if (min(normal)<-T['wall_plane_tolerance_mm'] or max(normal)>T['attachment_normal_max_mm']
                    or max(along)-min(along)>T['attachment_along_max_mm']
                    or not centers or min(abs(sum(along)/len(along)-c) for c in centers)>T['attachment_search_mm']):
                continue
            segments=[(abs((b[0]-a[0])*scale),abs((b[1]-a[1])*scale)) for a,b in zip(points,points[1:])]
            if any(min(dx,dy)>.5 and math.hypot(dx,dy)>15 for dx,dy in segments):
                continue
            key=canonical_line([(x*scale,y*scale) for x,y in points])
            if key in seen:
                if list(element.key) not in seen[key]['source_parts']:
                    seen[key]['source_parts'].append(list(element.key))
                continue
            seen[key]={'source_parts':[list(element.key)],'points_pdf_pt':points,'role':'attachment_profile'}
        bay['parts']=list(seen.values())
        bay['attachment_profile_parts']=sum(part['role']=='attachment_profile' for part in bay['parts'])
    return bays


def normalize_physical_parts(bays):
    """Node overlaps before export so shared frame geometry is stored once."""
    chosen=[b for b in bays if b['status'] in ('lamella_screen_candidate','profile_template_matched')]
    entries=[(b,part,LineString(part['points_pdf_pt'])) for b in chosen for part in b['parts']]
    if not entries:
        return bays
    shapes=[item[2] for item in entries]
    tree=STRtree(shapes)
    union=unary_union(shapes)
    pieces=[union] if union.geom_type=='LineString' else [g for g in getattr(union,'geoms',[]) if g.geom_type=='LineString']
    replacement={b['id']:[] for b in chosen}
    for piece in pieces:
        if piece.length<1e-8:
            continue
        middle=piece.interpolate(.5,normalized=True)
        owners={}
        for index in tree.query(piece):
            bay,part,shape=entries[int(index)]
            if shape.distance(middle)>1e-8:
                continue
            owner=owners.setdefault(bay['id'],{'source_parts':set(),'roles':set(),
                                              'screen':bay['status']=='lamella_screen_candidate'})
            owner['roles'].add(part['role'])
            owner['source_parts'].update(tuple(q) for q in part['source_parts'])
        if not owners:
            raise RuntimeError('Physical frame segment lost its source provenance')
        categories={o['screen'] for o in owners.values()}
        physical_role=('shared_window_screen_junction' if len(categories)>1 else
                       ('lamella_screen' if True in categories else
                        ('frame_profile' if any('frame_profile' in o['roles'] for o in owners.values()) else 'attachment_profile')))
        sources=sorted(set().union(*(o['source_parts'] for o in owners.values())))
        for owner_id,owner in owners.items():
            replacement[owner_id].append({'points_pdf_pt':list(piece.coords),'source_parts':[list(q) for q in sources],
                                         'role':'lamella_screen' if owner['screen'] else ('frame_profile' if 'frame_profile' in owner['roles'] else 'attachment_profile'),
                                         'physical_role':physical_role,'shared_owner_ids':sorted(owners)})
    for bay in chosen:
        bay['parts']=replacement[bay['id']]
    return bays


def screen_parts(entries,bay,scale):
    region=p.fitz.Rect(bay['original_region_pdf_pt'])
    lo,hi=(region.y0,region.y1) if bay['axis']=='y' else (region.x0,region.x1)
    plane=bay['host_plane_pdf_pt']
    depth=350/scale
    if bay['side']=='left':
        region=p.fitz.Rect(plane-depth,lo,plane,hi)
    elif bay['side']=='right':
        region=p.fitz.Rect(plane,lo,plane+depth,hi)
    elif bay['side']=='top':
        region=p.fitz.Rect(lo,plane-depth,hi,plane)
    else:
        region=p.fitz.Rect(lo,plane,hi,plane+depth)
    seen={}
    clip=box(*region)
    for element in entries:
        points=[(x/scale,-y/scale) for x,y in element.points]
        along,normal=projection(points,bay['side'],plane,scale)
        if min(normal)<-1 or max(normal)>350:
            continue
        geometry=LineString(points).intersection(clip)
        pieces=[geometry] if geometry.geom_type=='LineString' else [g for g in getattr(geometry,'geoms',[]) if g.geom_type=='LineString']
        for piece in pieces:
            if piece.is_empty or piece.length*scale<.2:
                continue
            coords=list(piece.coords)
            key=canonical_line([(x*scale,y*scale) for x,y in coords])
            seen.setdefault(key,{'points_pdf_pt':coords,'source_parts':[],'role':'lamella_screen'})['source_parts'].append(list(element.key))
    return list(seen.values())


def main():
    OUT.mkdir(exist_ok=True)
    record=json.loads(p.REGISTER.read_text(encoding='utf-8'))[56]
    view=record['views'][0]
    scale=view['calibration']['mm_per_pdf_point']
    source=p.fitz.open(p.source())
    page=source[56]
    drawings=page.get_drawings()
    elements=dd.extract_elements(page,drawings,p.fitz.Rect(view['crop_pdf_display_pt']),scale)
    bays=detect(find_bays(drawings,p.fitz.Rect(view['core_pdf_display_pt']),scale),elements,scale)
    for bay in bays:
        if bay['status']=='lamella_screen_candidate':
            bay['parts']=screen_parts(elements,bay,scale)
    bays=normalize_physical_parts(bays)
    output=p.ezdxf.new('R2018')
    output.units=4
    output.layers.new(LAYER,dxfattribs={'color':4,'lineweight':0})
    output.layers.new(ATTACHMENT_LAYER,dxfattribs={'color':30,'lineweight':0})
    output.layers.new(COMMON_LAYER,dxfattribs={'color':40,'lineweight':0})
    output.appids.new('AR_PDF_ID')
    screens=p.ezdxf.new('R2018')
    screens.units=4
    screens.layers.new(LAMELLA_LAYER,dxfattribs={'color':6,'lineweight':0})
    screens.layers.new(COMMON_LAYER,dxfattribs={'color':40,'lineweight':0})
    screens.appids.new('AR_PDF_ID')
    origin=(view['crop_pdf_display_pt'][0],view['crop_pdf_display_pt'][3])
    cards=[]
    images=OUT/'Окна_по_пролетам'
    images.mkdir(exist_ok=True)
    contacts=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    physical={}
    physical_sources={}
    for bay in bays:
        region=p.fitz.Rect(bay['region_pdf_pt'])
        all_points=[point for part in bay['parts'] for point in part['points_pdf_pt']]
        review=(p.fitz.Rect(min(x for x,y in all_points)-4,min(y for x,y in all_points)-4,
                            max(x for x,y in all_points)+4,max(y for x,y in all_points)+4) if all_points else
                p.fitz.Rect(region.x0-4,region.y0-4,region.x1+4,region.y1+4))
        factor=min(30,1100/max(review.width,review.height))
        pix=page.get_pixmap(matrix=p.fitz.Matrix(factor,factor),clip=review,alpha=False)
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        over=im.copy()
        pen=ImageDraw.Draw(over)
        is_window=bay['status']=='profile_template_matched'
        is_screen=bay['status']=='lamella_screen_candidate'
        if is_window or is_screen:
            target=output if is_window else screens
            entities=[]
            for part in bay['parts']:
                coords=[((x-review.x0)*factor,(y-review.y0)*factor) for x,y in part['points_pdf_pt']]
                color=((170,125,0) if part['physical_role']=='shared_window_screen_junction' else
                       ((145,30,185) if is_screen else ((230,115,0) if part['role']=='attachment_profile' else (0,135,205))))
                pen.line(coords,fill=color,width=3)
                model=[((x-origin[0])*scale,(origin[1]-y)*scale) for x,y in part['points_pdf_pt']]
                key=(is_screen,canonical_line(model))
                if key in physical:
                    entity=physical[key]
                    physical_sources[key]['owner_ids'].append(bay['id'])
                    physical_sources[key]['source_parts']=[list(q) for q in sorted(
                        set(map(tuple,physical_sources[key]['source_parts'])) | set(map(tuple,part['source_parts'])))]
                else:
                    layer=(COMMON_LAYER if part['physical_role']=='shared_window_screen_junction' else
                           (LAMELLA_LAYER if is_screen else (ATTACHMENT_LAYER if part['physical_role']=='attachment_profile' else LAYER)))
                    if len(model)==2:
                        entity=target.modelspace().add_line(model[0],model[1],dxfattribs={'layer':layer})
                    else:
                        entity=target.modelspace().add_lwpolyline(model,dxfattribs={'layer':layer})
                    physical[key]=entity
                    physical_sources[key]={'dxf_handle':entity.dxf.handle,'owner_ids':[bay['id']],
                                            'source_parts':part['source_parts'],'role':part['physical_role'],'is_screen':is_screen}
                part['dxf_handle']=entity.dxf.handle
                entities.append(entity)
            target.groups.new(name=bay['id']).extend(list({e.dxf.handle:e for e in entities}.values()))
        if bay['axis']=='y':
            im=im.rotate(90,expand=True)
            over=over.rotate(90,expand=True)
        im.save(images/f"{bay['id']}_источник.png")
        over.save(images/f"{bay['id']}_выделение.png")
        plane=bay['host_plane_pdf_pt']
        if bay['side']=='left':
            context=p.fitz.Rect(plane-9,review.y0-3,plane+65,review.y1+3)
        elif bay['side']=='right':
            context=p.fitz.Rect(plane-65,review.y0-3,plane+9,review.y1+3)
        elif bay['side']=='top':
            context=p.fitz.Rect(review.x0-3,plane-9,review.x1+3,plane+65)
        else:
            context=p.fitz.Rect(review.x0-3,plane-65,review.x1+3,plane+9)
        context=context & page.rect
        zoom=min(8,900/max(context.width,context.height))
        context_pix=page.get_pixmap(matrix=p.fitz.Matrix(zoom,zoom),clip=context,alpha=False)
        context_im=Image.frombytes('RGB',(context_pix.width,context_pix.height),context_pix.samples)
        context_pen=ImageDraw.Draw(context_im)
        context_pen.rectangle(((review.x0-context.x0)*zoom,(review.y0-context.y0)*zoom,
                               (review.x1-context.x0)*zoom,(review.y1-context.y0)*zoom),outline=(210,40,35),width=3)
        context_im.save(images/f"{bay['id']}_контекст.png")
        thumb=over.copy()
        thumb.thumbnail((680,190))
        contacts.append((bay,thumb))
        src='data:image/png;base64,'+base64.b64encode((images/f"{bay['id']}_источник.png").read_bytes()).decode('ascii')
        overlay='data:image/png;base64,'+base64.b64encode((images/f"{bay['id']}_выделение.png").read_bytes()).decode('ascii')
        context_uri='data:image/png;base64,'+base64.b64encode((images/f"{bay['id']}_контекст.png").read_bytes()).decode('ascii')
        description='Ламели/решетка технической ниши. Это не окно.' if is_screen else 'Оконный/витражный элемент. Заполнение и открывание пока не определяем.'
        boundary='Граница по торцам профильного стыка.' if bay.get('boundary_method')=='profile_joint_faces' else 'Часть крайних границ пока требует проверки.'
        opened=' open' if bay['id'] in ('GLAZING_BAY_005','GLAZING_BAY_006') else ''
        cards.append(f'<article id="{bay["id"]}"><h2>{bay["id"]} · {bay["side"]}</h2><p><b>{description}</b></p><img loading="eager" src="{overlay}" data-overlay="{overlay}" data-source="{src}"><p>{boundary} Оранжевым — полный узел профиля у утеплителя, в том числе общий с соседним элементом. Утеплитель не включен.</p><details{opened}><summary>Положение на плане</summary><img class="context" src="{context_uri}" alt="Положение {bay["id"]} на плане"></details></article>')
    for key,entity in physical.items():
        info=physical_sources[key]
        entity.set_xdata('AR_PDF_ID',[(1000,';'.join(sorted(set(info['owner_ids'])))),(1071,57),(1000,info['role']),
                                     (1000,'Full source parts: Окна_физические_компоненты.json by dxf_handle')])
    audit=output.audit()
    if audit.errors:
        raise RuntimeError('Window extraction DXF invalid')
    output.ezdxf_metadata()['STATUS']='Facade profile candidates only, not verified complete window units'
    output.saveas(OUT/'Окна_профили.dxf')
    if screens.audit().errors:
        raise RuntimeError('Lamella-screen extraction DXF invalid')
    screens.saveas(OUT/'Ламели_техниш.dxf')
    for start in range(0,len(contacts),8):
        canvas=Image.new('RGB',(1400,1000),'#edf0f2')
        pen=ImageDraw.Draw(canvas)
        for n,(bay,im) in enumerate(contacts[start:start+8]):
            x,y=(n%2)*700,(n//2)*250
            pen.text((x+10,y+6),f"{bay['id']} / {bay['side']}",font=font,fill='#163343')
            canvas.paste(im,(x+(700-im.width)//2,y+35))
        canvas.save(OUT/f'Окна_обзор_{start//8+1:02}.jpg',quality=94)
    from integrate_windows import integrate
    combined_check=integrate(record,view,elements,bays,{
        'frame':(LAYER,4),'attachment':(ATTACHMENT_LAYER,30),'screen':(LAMELLA_LAYER,6),'shared':(COMMON_LAYER,40)})
    checks=convert_files({'pilot_windows':'Окна_профили','pilot_screens':'Ламели_техниш','pilot_plan':'План_пилот'})
    summary={'template_id':T['id'],'template_version':T['version'],'scope':'facade profile bays on one pilot plan',
             'bays_tested':len(bays),'matched_bays':sum(b['status']=='profile_template_matched' for b in bays),
             'lamella_screen_bays':sum(b['status']=='lamella_screen_candidate' for b in bays),
             'extracted_profile_parts':sum(not key[0] for key in physical),
             'attachment_profile_parts':sum(not key[0] and item['role']=='attachment_profile' for key,item in physical_sources.items()),
             'shared_junction_parts':sum(len(set(item['owner_ids']))>1 for item in physical_sources.values()),
             'shared_window_screen_junctions':len({key[1] for key,item in physical_sources.items() if item['role']=='shared_window_screen_junction'}),
             'overlapping_geometry_noded_and_deduplicated':True,
             'combined_plan_updated':True,'combined_plan_check':combined_check,
             'additional_source_references_for_shared_segments':sum(sum(len(part['source_parts'])-1 for part in b['parts']) for b in bays),
             'complete_window_units_confirmed':False,'quantity_release_allowed':False,'dxf_audit_errors':len(audit.errors),
             'cad_roundtrip_checks':checks,'limitations':['Шаблон относится к профилю фасадной системы пилота.',
                                                        'Один пролет может включать несколько оконных или витражных элементов.',
                                                        'Для окон других систем нужны отдельные варианты шаблонов.']}
    p.write_json(OUT/'Окна_проверка.json',{'summary':summary,'bays':bays})
    p.write_json(OUT/'Окна_физические_компоненты.json',list(physical_sources.values()))
    text='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Пилот: профили окон</title><style>body{font:16px Arial;background:#eef2f5;color:#163343;margin:25px}article{background:white;padding:15px;margin:15px 0;border-radius:8px;max-width:1200px}img{width:100%;height:210px;object-fit:contain}h2{font-size:18px}p{line-height:1.5}</style><h1>Профили фасадного остекления: пилот</h1><p>Голубым выделены части, совпавшие с шаблоном. Монолитные простенки и прилегающие стены исключены контекстом опор. Это участки профиля; число полных оконных изделий не подтверждено.</p><p><a href="Окна_профили.dwg">DWG</a> · <a href="Окна_профили.dxf">DXF</a> · <a href="Окна_проверка.json">Данные и ограничения</a></p><label><input id="overlay" type="checkbox" checked> Показывать выделение</label>CARDS<script>document.getElementById('overlay').addEventListener('change',e=>{for(const i of document.querySelectorAll('img'))i.src=e.target.checked?i.dataset.overlay:i.dataset.source;});</script></html>'''
    text=text.replace('Профили фасадного остекления: пилот','Оконные и витражные элементы: исправление примыканий')
    text=text.replace('Голубым выделены части, совпавшие с шаблоном. Монолитные простенки и прилегающие стены исключены контекстом опор. Это участки профиля; число полных оконных изделий не подтверждено.',
                      'Голубым — основной профиль, оранжевым — профиль через ширину утеплителя к стене, фиолетовым — ламели/решетки, охрой — общие узлы окна и экрана, требующие приемки. Утеплитель и монолит не относятся к оконному слою. Глухое, открывающееся или непрозрачное заполнение — отдельный следующий атрибут. В общем плане общие профили стыков хранятся один раз; отдельные файлы содержат их как контекст на слое QA.')
    text=text.replace('<label><input id="overlay"', '<p><a href="Ламели_техниш.dwg">Ламели отдельно DWG</a> · <a href="#GLAZING_BAY_005">005</a> · <a href="#GLAZING_BAY_006">006</a></p><label><input id="overlay"')
    text=text.replace("document.querySelectorAll('img')","document.querySelectorAll('img[data-overlay]')")
    text=text.replace('img{width:100%;height:210px;object-fit:contain}','img{width:100%;height:210px;object-fit:contain}.context{height:330px}')
    from image_viewer import write_report
    write_report(OUT/'Проверка_окон.html',text.replace('CARDS',''.join(cards)))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
