"""Incremental source review with explicit, source-proven candidate corrections.

Fresh detection and saved-core reconciliation are separate phases. The former
can only see source PDF vectors and same-source crop/calibration metadata.
This module never invokes room search, material recognition or CAD import.
"""
import copy
import datetime
import gzip
import json
import math
import re
import shutil
from pathlib import Path
from shapely.geometry import shape,box,LineString
from shapely.ops import unary_union
from shapely import get_parts
from shapely.strtree import STRtree
import pipeline as p
import architecture_transfer as t
from architectural_geometry import source_strokes
from architecture_audit import source_inventory
from source_architectural_review import detect, reconcile, core_digest, digest_value, open_review_scope, FIELDS, VOLATILE_SUMMARY
from source_material_review import audit_layers
from source_material_corrections import correct as correct_false_material


def read(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8'))


def changed_protected_fields(core, data):
    """Review fields may change; source scale and all other core fields may not."""
    changed = [name for name in set(core) | set(data)
               if name not in (*FIELDS, 'summary') and digest_value(core.get(name)) != digest_value(data.get(name))]
    old, new = core['summary'], data['summary']
    changed += ['summary.' + name for name in set(old) | set(new)
                if name not in VOLATILE_SUMMARY and digest_value(old.get(name)) != digest_value(new.get(name))]
    return sorted(changed)


def write_gzip(path, value):
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def viewer_assets():
    names = ('Инструменты_проверки/Отметки_ошибок.js',
             'Инструменты_проверки/Отметки_ошибок.css', 'Пайплайн_проекта.html')
    return {name: p.digest(p.ROOT / name) for name in names}


def freeze():
    return {'engine_manifest': t.engine_manifest(), 'viewer_assets': viewer_assets()}


def geometry_summary(path):
    # Only crop, calibration and source binding are used by detection. The full
    # previous dataset is re-opened for comparison after all detection finishes.
    return read(path)['summary']


def material_vectors(page,drawings,crop,fills,scale):
    """Full native source paths and black/gray ink; no issue ROI extraction."""
    from pdf_graphics_state import clip_strokes
    region=p.fitz.Rect(crop);fill_by_id={r['source_path']:r for r in fills};ink=[]
    for sid,drawing in enumerate(drawings):
        if not p.overlaps(region,p.displayed_rect(page,drawing['rect'])):continue
        color=drawing.get('color')
        wanted_ink=drawing['type']in('s','fs')and color is not None and min(max(abs(c-v)for c in color)for v in(0,.408))<.018
        if sid not in fill_by_id and not wanted_ink:continue
        parts=[{'points':[(v.x,-v.y)for v in path.flattening(distance=.2/scale,segments=3)],
                'part':index,'closed':path.is_closed}
               for index,path in enumerate(p.path_parts(page,drawing,1,(0,0)))]
        if sid in fill_by_id:fill_by_id[sid]['raw_native_paths']=parts
        if wanted_ink:
            ink.extend({'source_path':sid,**part,'stroke_color':color,'color':color,
                        'width_pdf_pt':drawing.get('width'),'clipped_to_issue_bbox':False}
                       for part in clip_strokes(page,sid,parts,mm_scale=scale)if len(part['points'])>=2)
    return ink


def source_scene(data,topology):
    """Match the existing semantic export, including unchanged QA line layers."""
    import architecture_pass as arch
    scene=arch.ArchitectureScene(data)
    boundaries=[part for room in data['common_rooms']if room.get('topology_status')in('single_public_room_cell','source_supported_room_cell_requires_review')and room.get('geometry')
                for part in get_parts(shape(room['geometry']).boundary)if part.geom_type=='LineString']
    portals=[shape(row['geometry'])for row in topology['portals']['portals']]
    glazing=[LineString(row['points'])for key in('ground_floor_glazing_profiles','stepped_glazing_profiles')for row in data.get(key,[])]
    for key,lines in [('qa_rooms',boundaries),('qa_portals',portals),('qa_glazing',glazing)]:
        scene.layers[key]['lines']=scene.unique_lines(lines)
        scene.layers[key]['line_tree']=STRtree(scene.layers[key]['lines'])
    return scene


def source_inputs(base_root, jobs, source_sha):
    inputs = {}
    for job in jobs:
        folder = base_root / job['folder']
        summary = geometry_summary(folder / 'Геометрия.json.gz')
        scale = summary['mm_per_pdf_point']
        if summary['source_sha256'] != source_sha or not math.isfinite(scale) or scale <= 0:
            raise ValueError('Crop/calibration must belong to this exact source PDF')
        inputs[job['folder']] = {
            'pdf_page': job['pdf_page'], 'view': job['view'],
            'source_sha256': source_sha, 'crop': summary['crop_pdf_display_pt'],
            'mm_per_pdf_point': scale, 'scale_status': job.get('scale_status'),
            'scale_certificate_sha256': p.digest(folder / 'Масштаб.json'),
            'scale_semantic_approval_inferred': False,
            'metadata_only_before_detection': True}
    return inputs


def clone_view(base_root, root, job):
    old, folder = base_root / job['folder'], root / job['folder']
    folder.mkdir()
    names = ('Геометрия.json.gz', 'Промежуточная_геометрия.json.gz',
             'Контроль.json', 'Контроль_CAD.json', 'Масштаб.json', 'Топология.json',
             'План_кандидаты.dxf', 'Дверные_блоки.csv', 'Ворота.csv',
             'Ворота_шторы_исходные_системы.json', 'Исходник_вектор.svg',
             'Векторный_просмотр.json', 'Контроль_просмотрщика.json',
             'Проверка.html', 'Паркинг_детально.html', 'Проверка_ошибок.html',
             'Техническая_проверка_дверных_отметок.json')
    for name in names:
        if (old / name).is_file():
            shutil.copy2(old / name, folder / name)
    intermediate = folder / 'Промежуточная_геометрия.json.gz'
    if not intermediate.exists() and job.get('source_geometry_folder'):
        source = p.ROOT / job['source_geometry_folder'] / intermediate.name
        if source.is_file():
            shutil.copy2(source, intermediate)
    return folder


def refresh_wrapper(folder, job, summary):
    """Rebind copied HTML to its actual location without changing user records."""
    from review_annotations import attach
    pattern = re.compile(r'window\.AR_ERROR_REVIEW=(\{.*?\});</script>', re.S)
    for name in ('Проверка.html', 'Паркинг_детально.html', 'Проверка_ошибок.html'):
        file = folder / name
        text = file.read_text(encoding='utf-8')
        match = pattern.search(text)
        if not match:
            raise ValueError('Final source view has no review binding: ' + str(file))
        cfg = json.loads(match.group(1))
        for field in ('source_sha256', 'dataset_id', 'engine_manifest_sha256'):
            if cfg[field] != summary[field]:
                raise ValueError('Copied review binding differs from actual geometry')
        cfg['report_path'] = file.relative_to(p.ROOT).as_posix()
        cfg['viewer_engine_manifest_sha256'] = t.fingerprint(t.engine_manifest())
        encoded = json.dumps(cfg, ensure_ascii=False).replace('</', '<\\/')
        text = text[:match.start(1)] + encoded + text[match.end(1):]
        # attach copies the current JS/CSS even when an existing config is kept.
        p.atomic_text(file, text)
    attach(folder, job, summary)
    version = p.digest(folder / 'Отметки_ошибок.js')[:16]
    for name in ('Проверка.html', 'Паркинг_детально.html', 'Проверка_ошибок.html'):
        file = folder / name
        text = file.read_text(encoding='utf-8')
        text, count = re.subn(r'(<script src=")Отметки_ошибок\.js(?:\?[^"]*)?(\"></script>)',
                              lambda m: m[1] + 'Отметки_ошибок.js?v=' + version + m[2], text)
        if count != 1:
            raise ValueError('Exactly one annotation script is required')
        p.atomic_text(file, text)


def main(base_root, selected_pages, output_parent, pilot_gate, *, review_export=None):
    base_root = Path(base_root).resolve()
    base = read(base_root / 'Прогон.json')
    if base['status'] != 'completed_requires_review' or len(base['jobs']) != 80:
        raise ValueError('A completed 80-view baseline is required')
    selected_pages = set(selected_pages)
    targets = [q for q in base['jobs'] if q['pdf_page'] in selected_pages]
    if not targets or {q['pdf_page'] for q in targets} != selected_pages:
        raise ValueError('Selected source views must exist in the baseline')
    source_sha = p.digest(p.source())
    if source_sha != base['source_sha256']:
        raise ValueError('Source PDF changed')
    before = freeze()
    if not pilot_gate['passed'] or pilot_gate['after'] != before:
        raise ValueError('A successful exact pilot bound to this code/assets is required')
    inputs = source_inputs(base_root, targets, source_sha)
    review = read(review_export) if review_export else None
    if review:
        from review_user_state import effective_review,load_review_seeds
        review=effective_review(review,load_review_seeds(t.CODE/'review_issue_seeds.json'),p.digest(Path(review_export)))
        if review['source_sha256'] != source_sha or selected_pages != {review['pdf_page']}:
            raise ValueError('The explicit user-review scope must bind to the selected source page')
        if review.get('engineer_acceptance') is not False or review.get('quantity_release_allowed') is not False:
            raise ValueError('A review must not release architecture or quantities')
    run_id = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).strftime('%Y%m%d_%H%M%S')
    root = p.ROOT / output_parent / run_id
    root.mkdir(parents=True)
    for name, value in [('Версия_движка.json', before['engine_manifest']),
                        ('Пилот_перед_прогоном.json', pilot_gate),
                        ('Входы_исходного_слоя.json', inputs)]:
        p.write_json(root / name, value)
    for name in before['engine_manifest']:
        target = root / 'Движок_прогона' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(t.CODE / name, target)
    run = {k: copy.deepcopy(base[k]) for k in ('pdf_pages', 'baseline_version', 'scale_confirmation_report') if k in base}
    run.update(schema='ar-incremental-native-source-review-v1', run_id=run_id,
               started_at=t.now(), status='running', publication_status='QA_PENDING',
               jobs=[], full_corpus_run=True, computed_pdf_pages=sorted(selected_pages),
               source_sha256=source_sha, engine_manifest_sha256=t.fingerprint(before['engine_manifest']),
               base_run=(base_root/'Проверка_переноса.html').relative_to(p.ROOT).as_posix(),
               base_run_id=base['run_id'], latest_folder=output_parent,
               scope_label='Исходные кандидаты выбранных открытых замечаний; прежние материалы и CAD сохранены',
               retry_reason_label='отдельного слоя исходных компонентов неизвестного материала',
               recognition_scope='fresh native source detection; saved core used only in later coverage reconciliation',
               full_core_recognition_recomputed=False, room_topology_recomputed=False,
               quantity_release_allowed=False)
    if review:
        run.update(user_review_export_sha256=p.digest(Path(review_export)),
                   review_scope_open_issue_ids=[q['id'] for q in review['errors'] if q['status']=='open'],
                   user_resolved_issues_preserved=[q['id'] for q in review['errors'] if q['status']=='resolved'])
    proposals = {}
    records = []
    try:
        # No baseline geometry/CAD is read in this phase. All native vectors are
        # extracted afresh across the complete selected crop, not issue ROIs.
        with p.fitz.open(p.source()) as pdf, t.recognition_only():
            for job in targets:
                item = inputs[job['folder']]
                page = pdf[job['pdf_page'] - 1]
                drawings=page.get_drawings()
                fills, _, errors = source_inventory(page, drawings, p.fitz.Rect(item['crop']), item['mm_per_pdf_point'])
                if errors:
                    raise ValueError('Native fill extraction errors: ' + str(errors))
                strokes = source_strokes(page, item['crop'])
                spans = p.native_spans(page, page.rect)
                found, diag = detect(fills, strokes, item['mm_per_pdf_point'], spans)
                material_ink=material_vectors(page,drawings,item['crop'],fills,item['mm_per_pdf_point'])
                material_evidence=audit_layers(fills,material_ink,scale=item['mm_per_pdf_point'])
                raw = {'source_sha256': source_sha, 'pdf_page': job['pdf_page'], 'view': job['view'],
                       'scale': item['mm_per_pdf_point'], 'crop': item['crop'],
                       'fills': fills, 'strokes': strokes, 'spans': spans,'material_source_ink':material_ink,
                       'fresh_source_extraction': True}
                raw_file = root / ('Native_' + job['folder'] + '.json.gz')
                write_gzip(raw_file, raw)
                diag['fresh_native_bundle_sha256'] = p.digest(raw_file)
                proposals[job['folder']] = found, diag, strokes, fills, material_evidence
                print('SOURCE_ONLY', job['pdf_page'], 'candidates', len(found), flush=True)
        # Detection is complete. Prior results below are ownership comparison
        # inputs and preserved outputs, never recognition evidence.
        from parking_review import write
        from review_annotations import attach
        t.configure_transfer_styles()
        with p.fitz.open(p.source()) as pdf:
            for number, old_job in enumerate(base['jobs'], 1):
                job = copy.deepcopy(old_job)
                folder = clone_view(base_root, root, job)
                old_geo = base_root / job['folder'] / 'Геометрия.json.gz'
                core = read(old_geo)
                core_hash = core_digest(core)
                if job['folder'] in proposals:
                    found, diag, strokes, fills, material_evidence = proposals[job['folder']]
                    if review:
                        complete_count = len(found)
                        found = open_review_scope(found, review['errors'])
                        diag.update(review_scope_policy='open_user_issues_after_full_source_detection',
                                    full_source_proposals_before_scope=complete_count,
                                    source_proposals_in_open_review_scope=len(found),
                                    review_boxes_used_to_clip_geometry=False)
                    corrected,correction=correct_false_material(core,fills,strokes,review['errors']if review else[])
                    layers = reconcile(found, diag, corrected, strokes, pdf_page=job['pdf_page'], source_sha256=source_sha)
                    diagnostic=layers[FIELDS[2]]
                    diagnostic.update(core_comparison_sha256=core_hash,corrected_core_sha256=core_digest(corrected),
                        material_core_modified=bool(correction['corrections']),CAD_modified=bool(correction['corrections']),
                        scoped_material_correction=correction)
                    evidence=[]
                    for row in material_evidence['layers']:
                        g=shape(row['native_fill_geometry'])
                        issue_ids=[q['id']for q in review['errors']if q['status']=='open'and g.intersection(box(*q['bbox_pdf_display_pt'])).area>0]if review else[]
                        if not issue_ids:continue
                        source_rows=[r for name in('monolith','masonry','insulation')for r in core.get(name,[])if r['source_path']==row['source_fill']]
                        own=unary_union([shape(r['geometry'])for r in source_rows])
                        missing=g.difference(own).area*core['summary']['mm_per_pdf_point']**2
                        # This release references existing fully covered source
                        # layers only. A page-wide clipped white underlay must
                        # not collect unrelated textures into a new body.
                        if missing>.01:continue
                        row.update(pdf_page=job['pdf_page'],source_pdf_sha256=source_sha,geometry=None,
                            ownership='reference_existing',
                            same_source_uncovered_area_mm2=missing,open_review_issue_ids=issue_ids,
                            existing_source_layers=[name for name in('monolith','masonry','insulation')if any(r['source_path']==row['source_fill']for r in core.get(name,[]))],
                            source_owner_preserved=True)
                        evidence.append(row)
                    diagnostic['unknown_material_evidence']=evidence
                    data = {**corrected, **layers, 'summary': dict(core['summary'])}
                    data['summary']['engine_manifest_sha256'] = run['engine_manifest_sha256']
                    data['summary']['dataset_id'] = digest_value({'source': source_sha, 'core': core_hash,
                        'source_review': layers, 'engine': run['engine_manifest_sha256']})[:24]
                    changed_core=changed_protected_fields(core,data)
                    if not set(changed_core)<={'masonry','door_frames','door_assemblies'}:
                        raise RuntimeError('Unapproved protected core change: '+str(changed_core))
                    write_gzip(folder/'Геометрия.json.gz', data)
                    if correction['corrections']:
                        from door_assemblies import write_door_schedule
                        topology=read(folder/'Топология.json')
                        cad=t.cad_export(data,source_scene(data,topology),folder)
                        p.write_json(folder/'Контроль_CAD.json',cad)
                        write_door_schedule(folder/'Дверные_блоки.csv',data['door_assemblies'])
                        topology['source_material_revalidation']=correction
                        topology['changed_openings']+=[{'door_block_id':block['id'],
                            'opening_after_source_material_revalidation':block['opening']}
                            for block in data['door_assemblies']if block['id']in correction['changed_door_opening_associations']]
                        p.write_json(folder/'Топология.json',topology)
                        checks=read(folder/'Контроль.json')
                        checks['incomplete_opening_voids']=sum(b['opening']['status']!='two_pdf_jamb_faces'for b in data['door_assemblies'])
                        checks['source_material_revalidation']=correction
                        p.write_json(folder/'Контроль.json',checks)
                    p.write_json(folder/'Перепроверка_исходного_материала.json',correction)
                    # Old positive technical metadata cannot be reused for a new
                    # dataset. A fresh independent output QA must provide it.
                    technical = folder/'Техническая_проверка_дверных_отметок.json'
                    if technical.exists():
                        technical.unlink()
                    viewer = write(folder, data, job, pdf[job['pdf_page']-1], strokes)
                    t.view_report(folder, job, data, read(folder/'Контроль.json'), read(folder/'Контроль_CAD.json'), viewer)
                    attach(folder, job, data['summary'])
                    refresh_wrapper(folder, job, data['summary'])
                    job.pop('source_geometry_folder', None)
                    job.update(reused_unchanged=False, geometry_reused_unchanged=False,
                        source_core_geometry_folder=(base_root/old_job['folder']).relative_to(p.ROOT).as_posix(),
                        source_core_dataset_id=core['summary']['dataset_id'],
                        source_core_engine_manifest_sha256=core['summary']['engine_manifest_sha256'],
                        dataset_id=data['summary']['dataset_id'],
                        source_review_counts=data[FIELDS[2]]['counts'],
                        scoped_material_correction_count=len(correction['corrections']),
                        incremental_source_review=True)
                    if correction['corrections']:
                        job['issues']=[q for q in job['issues']if not q.startswith('Незамкнутые пустоты проёмов:')]
                        incomplete=read(folder/'Контроль.json')['incomplete_opening_voids']
                        if incomplete:job['issues'].append(f'Незамкнутые пустоты проёмов: {incomplete}.')
                        job['issues'].append('Два ложных материальных кандидата исключены по исходным дверным деталям; проёмы требуют проверки.')
                else:
                    data = core
                    refresh_wrapper(folder, job, data['summary'])
                    job.update(reused_unchanged=True, geometry_reused_unchanged=True,
                        source_geometry_folder=old_job.get('source_geometry_folder')or(base_root/old_job['folder']).relative_to(p.ROOT).as_posix())
                # Verify the protected DXF only after detection is over.
                protected = {name: p.digest(folder/name) for name in ('План_кандидаты.dxf','Контроль_CAD.json','Топология.json')}
                corrected_material=job.get('scoped_material_correction_count',0)>0
                if not corrected_material and any(sha != p.digest(base_root/old_job['folder']/name) for name, sha in protected.items()):
                    raise RuntimeError('CAD/topology changed')
                job.update(folder=folder.name, status='needs_review', final_report_ready=True,
                           error_review_report=folder.name+'/Проверка_ошибок.html',
                           preview_report=folder.name+'/Проверка_ошибок.html')
                proof = {'pdf_page': job['pdf_page'], 'view': job['view'],
                         'core_before_sha256': core_hash, 'core_after_sha256': core_digest(data),
                         'whole_geometry_bytes_unchanged': p.digest(old_geo) == p.digest(folder/'Геометрия.json.gz'),
                         'geometry_before_sha256': p.digest(old_geo),
                         'geometry_after_sha256': p.digest(folder/'Геометрия.json.gz'),
                         'protected_exact_hashes': protected,
                         'old_core_dataset_id': core['summary']['dataset_id'],
                         'current_dataset_id': data['summary']['dataset_id'],
                         'no_material_added': True,'room_geometry_unchanged':data.get('common_rooms')==core.get('common_rooms'),
                         'scoped_material_correction_count':job.get('scoped_material_correction_count',0),
                         'CAD_and_topology_byte_unchanged':not corrected_material}
                p.write_json(folder/'Сохранность_ядра_и_CAD.json', proof)
                records.append(proof)
                run['jobs'].append(job)
                if job['pdf_page'] in selected_pages:
                    p.write_json(root/f'Состояние_PDF_{job["pdf_page"]:03}.json', {'jobs': [job]})
                if number % 20 == 0:
                    print('VIEWS', number, '/80', flush=True)
        after = freeze()
        if before != after:
            raise RuntimeError('Engine/static viewer changed during source run')
        p.write_json(root/'Неизменность_движка_и_просмотра_в_прогоне.json', {
            'before': before, 'after': after, 'passed': True})
        p.write_json(root/'Сохранность_80_видов.json', {'views': records,
            'core_geometry_exact_views':sum(q['core_before_sha256']==q['core_after_sha256']for q in records),
            'CAD_byte_exact_views':sum(q['CAD_and_topology_byte_unchanged']for q in records),
            'whole_geometry_byte_exact_views': sum(q['whole_geometry_bytes_unchanged'] for q in records)})
        p.write_json(root/'Версия_движка_просмотра.json', before['engine_manifest'])
        p.write_json(root/'Манифест_просмотра_и_зависимостей.json', {
            'recognition_code_manifest': before['engine_manifest'],
            'viewer_code_manifest': before['engine_manifest'], 'viewer_dependencies': before['viewer_assets'],
            'retained_geometry_keeps_original_recognition_engine': True})
        for name, sha in before['viewer_assets'].items():
            target = root/'Движок_просмотра'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p.ROOT/name, target)
        for name in before['engine_manifest']:
            target = root/'Движок_просмотра'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(t.CODE/name, target)
        run.update(status='completed_requires_review', completed_at=t.now(),
                   progress={'total_sheets': len(run['pdf_pages']), 'completed_sheets': len(run['pdf_pages']),
                             'completed_views': len(records)}, vector_views=len(records))
        t.save_run(run, root)
    except Exception as exc:
        run.update(status='error', completed_at=t.now(), error=str(exc))
        p.write_json(root/'Прогон.json', run)
        raise
    return root, run
