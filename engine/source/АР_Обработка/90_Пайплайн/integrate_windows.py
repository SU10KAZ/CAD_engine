"""Replace selected source strokes in the combined plan, retaining remainders."""
from __future__ import annotations
import gzip
import json
import shutil
import time
from shapely.geometry import LineString
from shapely.ops import unary_union
import pipeline as p
from pilot import OUT,DOOR_LAYER,element_signature
from verify_dwg import canonical_line


def remaining_strokes(original,cuts,tolerance=1e-5):
    selected=unary_union(cuts)
    if selected.difference(original.buffer(.005)).length>.005:
        raise ValueError('Selected profile is outside its source stroke')
    remainder=original.difference(selected.buffer(tolerance,cap_style=2,join_style=2))
    return ([remainder] if remainder.geom_type=='LineString' else
            [g for g in getattr(remainder,'geoms',[]) if g.geom_type=='LineString' and g.length>1e-7])


def integrate(record,view,elements,bays,layers):
    started=time.monotonic()
    baseline=OUT/'_проверка_CAD'/'План_после_дверей.dxf'
    baseline.parent.mkdir(exist_ok=True)
    if not baseline.exists():
        shutil.copy2(OUT/'План_пилот.dxf',baseline)
    cad=p.ezdxf.readfile(baseline)
    if cad.ezdxf_metadata().get('WINDOW_REFINEMENT'):
        raise RuntimeError('A clean after-door baseline is required; rerun pilot.py')
    for name,color in layers.values():
        if name not in cad.layers:
            cad.layers.new(name,dxfattribs={'color':color,'lineweight':0})
    unknown='QA_ФАСАД_ОСТАТОК_ПЕРВОГО_ПРОХОДА'
    if unknown not in cad.layers:
        cad.layers.new(unknown,dxfattribs={'color':8,'lineweight':0})
    for entity in cad.modelspace():
        if entity.dxf.layer==p.LAYERS['windows'][0]:
            entity.dxf.layer=unknown
    with gzip.open(p.ROOT/view['paths']['folder']/'Связь_с_PDF.json.gz','rt',encoding='utf-8') as stream:
        mapping=json.load(stream)
    by_path={item['pdf_path']:item for item in mapping['paths']}
    by_key={element.key:element for element in elements}
    origin=(view['crop_pdf_display_pt'][0],view['crop_pdf_display_pt'][3])
    scale=view['calibration']['mm_per_pdf_point']
    to_model=lambda points:[((x-origin[0])*scale,(origin[1]-y)*scale) for x,y in points]
    cuts={}
    physical={}
    for bay in bays:
        if bay['status'] not in ('profile_template_matched','lamella_screen_candidate'):
            continue
        for part in bay['parts']:
            model=to_model(part['points_pdf_pt'])
            signature=canonical_line(model)
            item=physical.setdefault(signature,{'model':model,'owners':set(),'parts':set(),
                                               'role':part['physical_role'],'is_screen':bay['status']=='lamella_screen_candidate'})
            if item['is_screen']!=(bay['status']=='lamella_screen_candidate') and item['role']!='shared_window_screen_junction':
                raise RuntimeError('The same source geometry was classified as both window and screen')
            # Use exactly the representative that will be written to CAD.
            geometry=LineString(item['model'])
            item['owners'].add(bay['id'])
            for source_key in map(tuple,part['source_parts']):
                item['parts'].add(source_key)
                cuts.setdefault(source_key,[]).append(geometry)
    maximum_deviation=0.0
    replacements=[]
    handled=set()
    for index,(key,selected) in enumerate(cuts.items(),1):
        element=by_key[key]
        model=[(x-origin[0]*scale,y+origin[1]*scale) for x,y in element.points]
        signature=canonical_line(model,element.closed)
        handles=by_path[element.source_path]['handles']
        candidates=[cad.entitydb[h] for h in handles if h in cad.entitydb and element_signature(cad.entitydb[h])==signature]
        if len(candidates)!=1:
            raise RuntimeError(f'Window source-to-CAD mapping is not unique: {key}, {len(candidates)}')
        entity=candidates[0]
        if entity.dxf.handle in handled:
            raise RuntimeError(f'Source entity processed twice: {key}')
        if entity.dxf.layer==DOOR_LAYER:
            raise RuntimeError('Window refinement attempted to consume a door component')
        handled.add(entity.dxf.handle)
        original=LineString(model)
        pieces=remaining_strokes(original,selected)
        # A bound for every source partition is also a bound for their union.
        # This avoids a quadratic all-plan Hausdorff comparison.
        distance=original.hausdorff_distance(unary_union([*pieces,*selected]))
        maximum_deviation=max(maximum_deviation,distance)
        if distance>.005:
            raise RuntimeError(f'Source partition {key} changed by {distance} mm')
        layer=entity.dxf.layer
        old_handle=entity.dxf.handle
        # Bulk deletion avoids an O(n) layout unlink for every PDF fragment.
        # Layout and entity database are purged once after all replacements.
        cad.entitydb.delete_entity(entity)
        new_handles=[]
        for piece in pieces:
            points=list(piece.coords)
            if len(points)==2:
                new=cad.modelspace().add_line(points[0],points[1],dxfattribs={'layer':layer,'lineweight':0})
            else:
                new=cad.modelspace().add_lwpolyline(points,dxfattribs={'layer':layer,'lineweight':0})
            new.set_xdata('AR_PDF_ID',[(1000,'SOURCE_REMAINDER'),(1071,57),(1071,key[0]),(1071,key[1])])
            new_handles.append(new.dxf.handle)
        replacements.append({'source_part':list(key),'old_handle':old_handle,'remainder_handles':new_handles})
        if index%5000==0:
            print(f'combined source strokes {index}/{len(cuts)} in {time.monotonic()-started:.1f}s',flush=True)
    cad.modelspace().purge()
    cad.entitydb.purge()
    groups={}
    for item in physical.values():
        role=('shared' if item['role']=='shared_window_screen_junction' else
              ('screen' if item['is_screen'] else ('attachment' if item['role']=='attachment_profile' else 'frame')))
        layer=layers[role][0]
        points=item['model']
        if len(points)==2:
            entity=cad.modelspace().add_line(points[0],points[1],dxfattribs={'layer':layer,'lineweight':0})
        else:
            entity=cad.modelspace().add_lwpolyline(points,dxfattribs={'layer':layer,'lineweight':0})
        owners=sorted(item['owners'])
        entity.set_xdata('AR_PDF_ID',[(1000,';'.join(owners)),(1071,57),(1000,role)])
        for owner in owners:
            groups.setdefault(owner,[]).append(entity)
    for name,entities in groups.items():
        cad.groups.new(name='WINDOW_'+name,description='Refined source components, shared junctions retained once').extend(entities)
    audit=cad.audit()
    if audit.errors:
        raise RuntimeError('Combined-plan CAD audit failed')
    cad.ezdxf_metadata()['WINDOW_REFINEMENT']='source stroke partition; window frames, full-depth attachments and lamella screens'
    cad.saveas(OUT/'План_пилот.dxf')
    report={'baseline_sha256':p.digest(baseline),'reclassified_source_entities':len(handled),
            'unique_refined_profile_entities':len(physical),'maximum_geometry_union_deviation_bound_mm':maximum_deviation,
            'shared_window_screen_junctions':sum(item['role']=='shared_window_screen_junction' for item in physical.values()),
            'geometry_check_method':'per-source Hausdorff bounds using actual exported components; implies union bound',
            'dxf_audit_errors':len(audit.errors),'quantity_release_allowed':False,
            'source_remainders_retained':True,'source_replacements':replacements,
            'elapsed_seconds':round(time.monotonic()-started,2)}
    p.write_json(OUT/'Общий_план_окна_сверка.json',report)
    return {k:v for k,v in report.items() if k!='source_replacements'}
