"""Local source-profile bays independent of the four global facade extrema."""
import math
import numpy as np
from shapely.geometry import LineString,Point,Polygon,mapping,shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts


def detect(strokes,material,scale,excluded_keys=()):
    forbidden=set(map(tuple,excluded_keys));long=[];cross=[];all_lines=[]
    for row in strokes:
        if(row['source_path'],row['part'])in forbidden or row.get('width_pdf_pt',0)>1:continue
        pts=np.array(row['points'])*scale
        for segment,(a,b)in enumerate(zip(pts,pts[1:])):
            v=b-a;length=float(np.linalg.norm(v))
            if length<10:continue
            u=v/length
            if u[0]<-1e-8 or abs(u[0])<=1e-8 and u[1]<0:u=-u
            item={'row':row,'segment':segment,'a':a,'b':b,'u':u,'line':LineString([a,b]),'length':length}
            all_lines.append(item)
            if 500<=length<=50000:long.append(item)
            if 10<=length<=350:cross.append(item)
    if not long or not cross:return []
    ltree=STRtree([q['line']for q in long]);ctree=STRtree([q['line']for q in cross]);alltree=STRtree([q['line']for q in all_lines]);proposals=[]
    for i,first in enumerate(long):
        a=first['a'];u=first['u'];n=np.array([-u[1],u[0]]);x0,x1=sorted(float((p-a)@u)for p in(first['a'],first['b']))
        for index in ltree.query(first['line'].buffer(190)):
            index=int(index)
            if index<=i:continue
            second=long[index]
            if abs(float(second['u']@u))<.99999:continue
            normals=[float((p-a)@n)for p in(second['a'],second['b'])];offset=sum(normals)/2
            if max(normals)-min(normals)>.5 or not 12<=abs(offset)<=180:continue
            bx0,bx1=sorted(float((p-a)@u)for p in(second['a'],second['b']));lo,hi=max(x0,bx0),min(x1,bx1)
            if not 500<=hi-lo<=50000:continue
            low,high=sorted((0,offset));core=Polygon([a+u*x+n*y for x,y in((lo,low),(hi,low),(hi,high),(lo,high))])
            if core.intersection(material).area>core.area*.12:continue
            region=Polygon([a+u*x+n*y for x,y in((lo-150,low-100),(hi+150,low-100),(hi+150,high+100),(lo-150,high+100))])
            caps=[]
            for ci in ctree.query(region):
                q=cross[int(ci)]
                if abs(float(q['u']@u))>.025:continue
                xs=[float((p-a)@u)for p in(q['a'],q['b'])];ys=[float((p-a)@n)for p in(q['a'],q['b'])]
                if not lo-150<=sum(xs)/2<=hi+150:continue
                if min(ys)>low+5 or max(ys)<high-5:continue
                if min(ys)<low-120 or max(ys)>high+120:continue
                caps.append((sum(xs)/2,q))
            groups=[]
            for x,q in sorted(caps,key=lambda t:t[0]):
                if groups and x-groups[-1][-1][0]<=65:groups[-1].append((x,q))
                else:groups.append([(x,q)])
            if len(groups)<2:continue
            centers=[sum(x for x,q in g)/len(g)for g in groups]
            if centers[-1]-centers[0]<400:continue
            gaps=[b-a for a,b in zip(centers,centers[1:])]
            if len(gaps)>=4:
                median=sorted(gaps)[len(gaps)//2];regular=sum(abs(x-median)<=median*.2 for x in gaps)/len(gaps)
                if median<450 and regular>=.8:continue
            ends=[min(group,key=lambda t:t[1]['line'].distance(material))[1]for group in(groups[0],groups[-1])]
            distances=[q['line'].distance(material)for q in ends]
            if max(distances)>450:continue
            native_parts=[];jamb_parts=[]
            for ai in alltree.query(region):
                q=all_lines[int(ai)];parallel=abs(float(q['u']@u))>.99999
                if not parallel and not any(q is cap for x,cap in caps):continue
                xs=[float((p-a)@u)for p in(q['a'],q['b'])];ys=[float((p-a)@n)for p in(q['a'],q['b'])]
                if min(ys)<low-100 or max(ys)>high+100:continue
                if parallel and q['length']>50000:continue
                cut=q['line'].intersection(region)
                for line in get_parts(cut):
                    if line.geom_type!='LineString'or line.length<1:continue
                    row={'points':[(x/scale,y/scale)for x,y in line.coords],
                        'source_parts':[[q['row']['source_path'],q['row']['part']]],'source_segment':q['segment'],
                        'role':'ground_floor_glazing_profile_candidate'}
                    native_parts.append(row)
                    if not parallel:jamb_parts.append(row)
            proposals.append({'axis_a_mm':a,'u':u,'n':n,'lo':lo,'hi':hi,'low':low,'high':high,'region_mm':region,
                'core_mm':core,'parts':native_parts,'jamb_parts':jamb_parts,'support_distances_mm':distances,
                'cross_profile_groups':len(groups),'source_profile_pair':[[first['row']['source_path'],first['row']['part']],[second['row']['source_path'],second['row']['part']]]})
    chosen=[]
    for q in sorted(proposals,key=lambda q:(-q['cross_profile_groups'],-(q['hi']-q['lo']))):
        if any(abs(float(q['u']@r['u']))>.99999 and q['core_mm'].intersection(r['region_mm']).area>=q['core_mm'].area*.8 for r in chosen):continue
        chosen.append(q)
    result=[]
    for q in chosen:
        a=q['axis_a_mm'];u=q['u'];n=q['n'];middle=(q['low']+q['high'])/2
        result.append({'id':f'LOCAL_GLAZING_{len(result)+1:03}','template_id':'local-source-glazing-v1',
            'axis_pdf':[(a+u*x+n*middle).tolist()for x in(q['lo'],q['hi'])],
            'axis_units':'mm_display','region_mm':mapping(q['region_mm']),'parts':q['parts'],'jamb_parts':q['jamb_parts'],
            'source_profile_pair':q['source_profile_pair'],'support_distances_mm':q['support_distances_mm'],
            'cross_profile_groups':q['cross_profile_groups'],'nominal_height_mm':None,'material_confirmed':False,
            'status':'source_glazing_assembly_candidate_requires_review','quantity_release_allowed':False})
    return result
