"""Separate cladding/screen attachments from window profiles, preserving ink.

Adjacency yields a system candidate, not an approved aluminium profile type.
Door swing geometry in another wall must not be removed by a broad node crop.
"""
from __future__ import annotations
import pipeline
from shapely.geometry import Polygon,LineString,box,mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree


def line_parts(geometry):
    return [q for q in getattr(geometry,'geoms',[geometry])if q.geom_type=='LineString'and q.length>1e-8]


def screen_region(bay,scale,with_supports=False):
    r=bay['original_region_pdf_pt'];plane=bay['host_plane_pdf_pt']
    lo,hi=(r[1],r[3])if bay['axis']=='y'else(r[0],r[2])
    if with_supports:lo,hi=bay['support_before_pdf_pt'][0],bay['support_after_pdf_pt'][1]
    outer,inner=350/scale,1/scale
    if bay['side']=='left':return box(plane-outer,lo,plane+inner,hi)
    if bay['side']=='right':return box(plane-inner,lo,plane+outer,hi)
    if bay['side']=='top':return box(lo,plane-outer,hi,plane+inner)
    return box(lo,plane-inner,hi,plane+outer)


def classify_systems(data,bays):
    scale=data['summary']['mm_per_pdf_point']
    cladding=unary_union([Polygon(q['points'])for q in data['cladding']])
    # Only the immediate panel contact, not a broad 200 mm proximity band.
    contacts=[q.buffer(3/scale)for q in getattr(cladding,'geoms',[cladding])]
    tree=STRtree(contacts)
    screens=[b for b in bays if b['status']=='lamella_screen_candidate']
    screen_bands=unary_union([screen_region(b,scale,True)for b in screens])
    windows=[];subsystem=[];shared=[];difference=0
    for row in data['profiles']:
        line=LineString(row['points'])
        nearby=tree.query(line)
        if not len(nearby):windows.append({**row,'system':'window_profile_candidate'});continue
        contact=unary_union([contacts[int(i)]for i in nearby]);selected=line.intersection(contact)
        remainder=line.difference(contact)
        difference+=abs(line.length-selected.length-remainder.length)*scale
        for piece in line_parts(selected):
            subsystem.append({**row,'points':list(piece.coords),'system':'cladding_subsystem_candidate',
                'evidence':'direct_contact_with_pdf_cladding_panel','profile_type_confirmed':False})
        for piece in line_parts(remainder):
            windows.append({**row,'points':list(piece.coords),'system':'window_profile_candidate'})
    for row in data['shared']:
        line=LineString(row['points']);selected=line.intersection(screen_bands)
        remainder=line.difference(screen_bands)
        difference+=abs(line.length-selected.length-remainder.length)*scale
        for piece in line_parts(selected):
            subsystem.append({**row,'points':list(piece.coords),'system':'lamella_screen_subsystem_candidate',
                'evidence':'profile_shared_with_periodic_lamella_screen','profile_type_confirmed':False})
        for piece in line_parts(remainder):shared.append({**row,'points':list(piece.coords)})
    core=unary_union([screen_region(b,scale)for b in screens])
    collisions=[]
    for row in data['door_lines']:
        length=LineString(row['points']).intersection(core).length*scale
        if length>1:collisions.append({'door_id':row['door_id'],'source_path':row['source_path'],'length_inside_screen_mm':length})
    # Entire profile ink is partitioned, never erased or counted twice.
    if difference>.01:raise RuntimeError('Facade system classification lost profile ink')
    return {'window_profiles':windows,'facade_subsystem_profiles':subsystem,'display_shared':shared,
            'facade_bays':[{k:v for k,v in b.items()if k in('id','axis','side','host_plane_pdf_pt','original_region_pdf_pt',
                 'support_before_pdf_pt','support_after_pdf_pt','status')}for b in bays],
            'facade_system_checks':{'profile_partition_length_error_mm':difference,'comparison_tolerance_mm':.001,
                  'door_parts_in_lamella_band':collisions,'lamella_is_door':False,
                  'window_profile_parts':len(windows),'subsystem_candidate_parts':len(subsystem),
                  'profile_type_confirmed':False,'quantity_release_allowed':False}}
