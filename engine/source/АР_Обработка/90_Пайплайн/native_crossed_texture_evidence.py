"""Rotation-invariant independent local crossing hatch families.

Only actual native straight parent parts crossing a local interior contribute.
Opposite boundary lines, repeated aliases, coincident fragments and reference
rectangle/query edges are never independent texture. The existing >=3 proper
interior-crossing threshold is unchanged; no page angle or source ID is used.
"""
import math
from shapely.geometry import LineString
from shapely.strtree import STRtree
from collections import defaultdict

def crossing_texture(g,ev):
    s=ev.scale;rect=g.minimum_rotated_rectangle
    if rect.is_empty or rect.area==0:return False
    ps=list(rect.exterior.coords)
    long,vec=max((math.dist(a,b),(b[0]-a[0],b[1]-a[1])) for a,b in zip(ps,ps[1:]))
    width=min(math.dist(a,b) for a,b in zip(ps,ps[1:]));u=(vec[0]/long,vec[1]/long)
    interior=g.buffer(-.5/s);groups=[]
    for hit in ev.htree.query(g):
        i=int(hit);line=ev.straight[i];row=ev.refs[i]
        if not 30<=line.length*s<=1000 or line.intersection(g).length<line.length*.9:continue
        if line.intersection(interior).length<line.length*.5:continue
        a,b=line.coords[0],line.coords[-1];v=(b[0]-a[0],b[1]-a[1])
        if abs(-v[0]*u[1]+v[1]*u[0])<width*.45:continue
        angle=math.atan2(v[1],v[0])%math.pi
        family=next((z for z in groups if abs(math.sin(angle-z['angle']))<=math.sin(math.radians(7))),None)
        if family is None:family={'angle':angle,'rows':[]};groups.append(family)
        parent=row['source_path'],row.get('native_part',row['part'])
        normal=(-math.sin(family['angle']),math.cos(family['angle']))
        offset=(a[0]*normal[0]+a[1]*normal[1])*s
        family['rows'].append((parent,offset,line))
    parent_families=defaultdict(set)
    for j,family in enumerate(groups):
        for parent,offset,line in family['rows']:parent_families[parent].add(j)
    qualified=[]
    for family in groups:
        independent=[]
        for parent,offset,line in sorted(family['rows'],key=lambda z:z[1]):
            if len(parent_families[parent])!=1:continue
            if any(parent==p or abs(offset-o)<2 for p,o,_ in independent):continue
            independent.append((parent,offset,line))
        if len(independent)>=2:qualified.append(independent)
    crossings=0
    for j,first in enumerate(qualified):
        for second in qualified[j+1:]:
            tree=STRtree([r[2] for r in second])
            for parent,offset,line in first:
                for hit in tree.query(line,predicate='crosses'):
                    other=second[int(hit)]
                    if parent==other[0]:continue
                    p=line.intersection(other[2])
                    if p.geom_type=='Point' and interior.covers(p):
                        crossings+=1
                        if crossings>=3:return True
    return False
