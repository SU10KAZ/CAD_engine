"""One countable door block = opening void + frame + all leaves.

The swing arc is display evidence. Measured outer frame width is not a nominal
door designation or clear passage width. Height requires elevation/schedule data.
"""
from __future__ import annotations
import csv
import numpy as np
from shapely.geometry import shape
from source_frame_pair import polygons,frame_vertices


def build_door_assemblies(data):
    scale=data['summary']['mm_per_pdf_point'];doors={d['id']:d for d in data['doors']}
    result=[]
    for frame in data['door_frames']:
        a,b=np.array(frame['axis_pdf'])*scale;u=(b-a)/np.linalg.norm(b-a)
        points=[np.array(q)*scale for j in frame['jambs']for q in frame_vertices(shape(j['geometry']))]
        width=max(float(q@u)for q in points)-min(float(q@u)for q in points)if frame['status']=='two_pdf_jamb_profiles'else None
        leaves=[doors[k]for k in frame['leaf_ids']]
        result.append({'id':frame['opening_id'].replace('DOOR_OPENING_','DOOR_BLOCK_'),
            'opening_id':frame['opening_id'],'kind':frame['kind'],'leaf_ids':frame['leaf_ids'],'leaf_count':len(leaves),
            'quantity_unit':'door_block','quantity':1,'frame_is_separate_quantity':False,
            'axis_pdf':frame['axis_pdf'],'frame_parts':frame['jambs'],
            'assembly_components':['opening_void','frame','all_leaves'],
            'opening':frame.get('opening',{'role':'opening_void','geometry':None,'status':'requires_review','separate_quantity':False,'material':None}),
            'opening_is_separate_quantity':False,
            'finish_interfaces':[{'finish_path_id':q['id'],'room_id':q['room_id'],'jamb_end':q['jamb_end'],
                  'extent':'jamb_face_to_room_facing_frame_with_bend','finish_is_door_material':False}
                 for q in data.get('common_finish_paths',[])if q['opening_id']==frame['opening_id']],
            'leaf_and_swing_parts':[q for q in data['door_lines']if q['opening_id']==frame['opening_id']],
            'sizes':{'frame_outer_width_mm_measured':width,'width_basis':'outer_extent_of_pdf_jamb_profiles_along_closed_door_axis',
                     'rough_opening_width_mm_measured':frame.get('opening',{}).get('rough_width_mm'),
                     'wall_depth_at_opening_mm':frame.get('opening',{}).get('wall_depth_mm'),
                     'frame_aperture_width_mm_measured':frame.get('opening',{}).get('frame_aperture_width_mm'),
                     'frame_aperture_depth_mm_measured':frame.get('opening',{}).get('frame_aperture_depth_mm'),
                     'nominal_width_mm':None,'clear_passage_width_mm':None,'height_mm':None,
                     'height_status':'requires_door_mark_and_schedule_or_elevation'},
            'calibration_status':data['summary']['calibration_status'],
            'status':'pdf_door_block_candidate_requires_review','quantity_release_allowed':False})
        if frame.get('native_source_reference_only'):
            result[-1].update(native_source_reference_only=True,
                assembly_components=['native_leaf_and_swing_ink','source_jamb_references'],
                native_source_display_intervals=data.get('source_native_swing_display_intervals',{}).get(frame['opening_id'],[]),
                source_jamb_reference_cycles=frame.get('source_jamb_reference_cycles',[]),
                status='native_source_graphic_candidate_requires_review',quantity_release_allowed=False)
            if 'source_native_swing_cad_display_intervals'in data:
                result[-1]['native_source_cad_display_intervals']=data['source_native_swing_cad_display_intervals'].get(frame['opening_id'],[])
    return result


def write_door_schedule(path,assemblies):
    fields=['Блок','Проем','Тип','Количество_блоков','Створок_в_блоке','Ширина_по_наружной_коробке_мм_из_PDF',
            'Ширина_строительного_проема_мм_из_PDF','Глубина_проема_мм_из_PDF',
            'Номинальная_ширина_мм','Высота_мм','Статус','Основание_контура_проема','Ширина_между_исходными_профилями_мм']
    with path.open('w',encoding='utf-8-sig',newline='')as stream:
        writer=csv.writer(stream,delimiter=';');writer.writerow(fields)
        for row in assemblies:
            width=row['sizes']['frame_outer_width_mm_measured']
            opening_width=row['sizes']['rough_opening_width_mm_measured'];depth=row['sizes']['wall_depth_at_opening_mm']
            writer.writerow([row['id'],row['opening_id'],'двупольная'if row['leaf_count']==2 else'однопольная',1,row['leaf_count'],
                f'{width:.1f}'.replace('.',',')if width is not None else'',
                f'{opening_width:.1f}'.replace('.',',')if opening_width is not None else'',
                f'{depth:.1f}'.replace('.',',')if depth is not None else'','','','Черновик; высота и марка требуют ведомости',
                row['opening'].get('opening_basis',row['opening']['status']),
                f"{row['sizes']['frame_aperture_width_mm_measured']:.1f}".replace('.',',')if row['sizes'].get('frame_aperture_width_mm_measured')is not None else''])


def add_cad_door_blocks(doc,assemblies,layer,model):
    """Actual DXF BLOCK/INSERT objects, not a visual grouping of loose lines."""
    handles=[]
    for row in assemblies:
        block=doc.blocks.new('AR_'+row['id']);anchor=np.array(model([row['axis_pdf'][0]])[0])
        opening=row.get('opening',{})
        def local(points):return [tuple(np.array(q)-anchor)for q in model(points)]
        if row.get('native_source_reference_only'):
            for atom in row.get('native_source_cad_display_intervals',row.get('native_source_display_intervals',[])):
                points=local(atom['points'])
                entity=block.add_line(points[0],points[1],dxfattribs={'layer':layer,'color':0})
                reference=atom['references'][0]
                entity.set_xdata('AR_PLAN_PASS',[(1000,row['id']),(1000,'native_interval_no_added_closure'),
                    (1071,reference['source_path']),(1071,reference['part']),(1071,reference['source_segment'])])
        else:
            for item in row['leaf_and_swing_parts']:
                pts=local(item['points'])
                attributes={'layer':layer,'color':0}
                entity=block.add_line(pts[0],pts[1],dxfattribs=attributes)if len(pts)==2 else block.add_lwpolyline(pts,dxfattribs=attributes)
                entity.set_xdata('AR_PLAN_PASS',[(1000,row['id']),(1000,item['role']),(1071,item['source_path']),(1071,item['part'])])
            for item in row['frame_parts']:
                for poly in polygons(shape(item['geometry'])):
                    hatch=block.add_hatch(dxfattribs={'layer':layer,'color':0})
                    hatch.paths.add_polyline_path(local(poly.exterior.coords),is_closed=True,flags=1)
                    for ring in poly.interiors:hatch.paths.add_polyline_path(local(ring.coords),is_closed=True,flags=0)
                    hatch.set_xdata('AR_PLAN_PASS',[(1000,row['id']),(1000,'frame_component_not_separate_item')])
            opening=row.get('opening',{});outline=opening.get('geometry')
            if outline:
                poly=shape(outline)
                entity=block.add_lwpolyline(local(poly.exterior.coords),close=True,dxfattribs={'layer':layer,'color':0,'lineweight':5})
                entity.set_xdata('AR_PLAN_PASS',[(1000,row['id']),(1000,'opening_void_boundary_not_material')])
            else:
                for face in opening.get('jamb_faces',[]):
                    entity=block.add_lwpolyline(local(shape(face['geometry']).coords),dxfattribs={'layer':layer,'color':0,'lineweight':5})
                    entity.set_xdata('AR_PLAN_PASS',[(1000,row['id']),(1000,'opening_jamb_face_partial_geometry')])
        insert=doc.modelspace().add_blockref(block.name,tuple(anchor),dxfattribs={'layer':layer})
        metadata=[(1000,row.get('quantity_unit','door_block')),(1000,row['id'])]
        if row.get('quantity_unit')=='source_closure_system_candidate':
            metadata.append((1000,'PARENT_PANEL_LEAF_COUNT_UNKNOWN'))
        else:metadata.append((1071,row['leaf_count']))
        metadata.append((1000,'COMPONENTS:SOURCE_PANEL+NESTED_WICKET;OPENING_AND_TYPE_UNKNOWN'
            if row.get('quantity_unit')=='source_closure_system_candidate'else'COMPONENTS:OPENING+FRAME+LEAVES'))
        if 'embedded_pedestrian_leaf_count'in row:
            metadata.extend([(1000,'NESTED_PEDESTRIAN_LEAVES'),(1071,row['embedded_pedestrian_leaf_count'])])
        width=row['sizes']['frame_outer_width_mm_measured']
        if width is not None:metadata.append((1040,width))
        metadata.append((1000,'HEIGHT_NOT_VERIFIED'))
        if row.get('native_source_reference_only'):metadata.append((1000,'SOURCE_REVIEW_ONLY;NO_FRAME_MATERIAL_OR_VOID'))
        if opening.get('structural_jambs_confirmed')is False:metadata.append((1000,'FRAME_APERTURE_ONLY;STRUCTURAL_JAMBS_UNCONFIRMED'))
        insert.set_xdata('AR_PLAN_PASS',metadata);handles.append(insert.dxf.handle)
    return handles
