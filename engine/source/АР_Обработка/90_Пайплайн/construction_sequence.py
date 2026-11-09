"""Project-specific construction DAGs and mandatory geometry dependency checks.

Execution order is a partial order, not one universal list of materials.
These rules never create geometry for a layer absent from the drawing.
"""
from __future__ import annotations
import json
from pathlib import Path

RULE_PATH=Path(__file__).resolve().parent/'templates/construction-sequence-v1.json'
RULES=json.loads(RULE_PATH.read_text(encoding='utf-8'))
OUTLINE_STAGES={
    'monolith':'structure','masonry':'infill','walls':'infill','frame_zone':'infill','boards':'infill',
    'doors':'openings','door_frames':'openings','profiles':'openings','plaster':'substrates',
    'insulation':'assembly_layers','cladding':'assembly_layers','screens':'assembly_layers','subsystem':'assembly_layers',
    'finish_surfaces':'finish_junctions','finish_returns':'finish_junctions','qa':'verification'}


def topological_order(nodes):
    lookup={q['id']:q for q in nodes}
    if len(lookup)!=len(nodes):raise ValueError('Duplicate construction stage')
    for row in nodes:
        if any(q not in lookup for q in row.get('after',[])):raise ValueError('Unknown predecessor: '+row['id'])
    ordered=[];pending=list(lookup)
    while pending:
        ready=[k for k in pending if all(q in ordered for q in lookup[k].get('after',[]))]
        if not ready:raise ValueError('Cyclic construction dependencies')
        ordered.extend(ready);pending=[k for k in pending if k not in ready]
    return ordered


def door_execution_order(variant=None):
    if variant is None:return {'status':'requires_door_system','order':None}
    edges=RULES['door_installation_variants'][variant]
    nodes=[{'id':q,'after':[a for a,b in edges if b==q]}for q in dict.fromkeys(v for e in edges for v in e)]
    return {'status':'conditional_variant','order':topological_order(nodes)}


def outline_order(available):
    unknown=set(available)-OUTLINE_STAGES.keys()
    if unknown:raise ValueError('Outline layers without construction support rules: '+', '.join(sorted(unknown)))
    stages=topological_order(RULES['recognition_passes'])
    return sorted(available,key=lambda k:(stages.index(OUTLINE_STAGES[k]),list(OUTLINE_STAGES).index(k)))


def build_sequence(data,mode='finishes'):
    if mode not in ('architecture','finishes'):raise ValueError('Unknown processing mode')
    passes=RULES['recognition_passes']
    if mode=='architecture':
        removed={'substrates','finish_junctions'}
        lookup={q['id']:q for q in passes}
        def active_predecessors(id):
            return [p for k in lookup[id].get('after',[]) for p in
                    (active_predecessors(k) if k in removed else [k])]
        passes=[{**q,'after':list(dict.fromkeys(active_predecessors(q['id'])))}for q in passes if q['id']not in removed]
    assemblies={name:{'stages':rows,'order':topological_order(rows),'project_assembly_approval_required':True}
                for name,rows in RULES['assemblies'].items()}
    if mode=='architecture':assemblies={k:v for k,v in assemblies.items()if k in ('facade','c112_partition')}
    bindings=[]
    contracts={'monolith':('structure','self','host'), 'masonry':('infill','structure_or_floor','host'),
               'plaster':('substrates','wall_face','substrate'), 'compound_boards':('infill','c112_frame','board'),
               'compound_core':('infill','c112_assembly','frame_zone'), 'insulation':('assembly_layers','facade_or_local_niche','insulation'),
               'cladding':('assembly_layers','facade_subsystem','cladding'), 'doors':('openings','wall_opening','leaf'),
               'common_finish_paths':('finish_junctions','common_room_wall_face_and_frame_contact','finish_surface')}
    for key,(stage,host,role)in contracts.items():
        if mode=='architecture' and stage in ('substrates','finish_junctions'):continue
        if key=='doors'and data.get('door_assemblies'):
            key='door_assemblies';role='door_block'
        bindings.append({'layer':key,'recognition_pass':stage,'required_support':host,'role':role,
                         'objects':len(data.get(key,[])), 'installation_order_from_assembly':True})
    result={'rule_id':RULES['id'],'processing_mode':mode,'recognition_passes':passes,'recognition_order':topological_order(passes),
            'assemblies':assemblies,'layer_contracts':bindings,'door_installation':door_execution_order(),
            'finish_contract':RULES['contracts']['finish_at_door'],
            'wet_floor_evidence':{'pdf_page':42,'printed_page':'ПЗ 38','sheet_thickness_mm':4,'layers':1,
                 'wall_upturn_min_mm':200,'scope':'wet_room_floor_on_slab',
                 'geometry_status':'not_shown_on_this_floor_plan','generated_geometry':False,
                 'applicable_assembly':'wet_floor_on_slab','quantity_release_allowed':False},
            'limits':['Порядок монтажа утверждается по конкретному узлу/ППР; универсальная очередность не назначена.',
                      'Порядок распознавания не означает, что все работы выполняются последовательно на всем объекте.',
                      'Неизвестный материал, толщина или отсутствующий слой требуют проверки; площадь не достраивается по очередности.'],
            'outline_layer_order':outline_order(list(OUTLINE_STAGES)),
            'quantity_release_allowed':False}
    if mode=='architecture':
        result.pop('finish_contract');result.pop('wet_floor_evidence')
        result['outline_layer_order']=[k for k in result['outline_layer_order']if OUTLINE_STAGES[k]not in ('substrates','finish_junctions')]
        result['paused_stages']=['substrates','finish_junctions']
    return result
