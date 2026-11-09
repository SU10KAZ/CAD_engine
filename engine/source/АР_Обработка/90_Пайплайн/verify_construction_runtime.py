"""Evaluate the current construction pass with all native CAD reads forbidden."""
import sys,json,time,argparse
import pipeline as p
from construction_pass import load_base,verify,OUT
from common_finish import recognize_common_finish,source_strokes
from facade_systems import classify_systems
from door_assemblies import build_door_assemblies
from construction_sequence import build_sequence
from catalog_review import fingerprint

def historical_finish_check():
    baseline=load_base();data=json.loads(json.dumps(baseline));blocked=[]
    def guard(event,args):
        if event=='open'and isinstance(args[0],(str,bytes)):
            path=str(args[0]).lower()
            if path.endswith(('.dwg','.dxf'))or'05_разбор_тонких_слоев'in path:
                blocked.append(path);raise RuntimeError('Native CAD/teacher dependency during PDF recognition')
    sys.addaudithook(guard)
    started=time.monotonic();page=p.fitz.open(p.source())[data['summary']['pdf_page']-1]
    windows=json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8'))
    data.update(classify_systems(data,windows['bays']))
    data.update(recognize_common_finish(data,source_strokes(page,data['summary']['crop_pdf_display_pt']),p.native_spans(page,page.rect)))
    data['door_assemblies']=build_door_assemblies(data);data['construction_sequence']=build_sequence(data)
    report=verify(data,baseline)
    keys=('common_rooms','door_frames','plaster_returns','common_finish_paths','common_finish_surfaces','finish_junction_qa',
          'window_profiles','facade_subsystem_profiles','display_shared','facade_system_checks','door_assemblies','construction_sequence')
    report.update(runtime_native_cad_reads_blocked=True,attempted_native_cad_reads=blocked,source_sha256=p.digest(p.source()),
        construction_result_digest=fingerprint({k:data[k]for k in keys}),
        construction_result_keys=list(keys),elapsed_seconds=round(time.monotonic()-started,2))
    p.write_json(OUT/'Проверка_PDF_входа.json',report)
    print(json.dumps({'summary':data['common_finish_summary'],'checks':report},ensure_ascii=False))

def main():
    """Run the fresh architecture path with native CAD and finish calls forbidden."""
    from unittest.mock import patch
    from contextlib import ExitStack
    import plan_layers
    import architecture_pass as arch
    blocked=[]
    def guard(event,args):
        if event=='open'and isinstance(args[0],(str,bytes)):
            path=str(args[0]).lower()
            if path.endswith(('.dwg','.dxf'))or'05_разбор_тонких_слоев'in path:
                blocked.append(path);raise RuntimeError('Native CAD/teacher dependency during PDF recognition')
    sys.addaudithook(guard)
    started=time.monotonic()
    with ExitStack()as stack:
        for name in ('pdf_finish_engine.recognize','common_finish.recognize_common_finish',
                     'common_finish.complete_junctions','plaster_returns.recognize_short_returns'):
            stack.enter_context(patch(name,side_effect=RuntimeError('Finish stage executed: '+name)))
        # A verifier must never replace the published architecture cache with
        # the intermediate base recognizer output.
        plan_layers.OUT=p.ROOT.parent/'_work/architecture_runtime'
        baseline=plan_layers.analyze(include_finishes=False)
        with p.fitz.open(p.source())as pdf:
            page=pdf[baseline['summary']['pdf_page']-1]
            windows=json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8'))
            data=arch.recognize_architecture(baseline,arch.source_strokes(page,baseline['summary']['crop_pdf_display_pt']),
                p.native_spans(page,page.rect),windows['bays'])
        data['review_history'],scopes=arch.review_context();arch.apply_review_hypotheses(data,scopes)
        report=arch.verification(data,baseline)
    keys=(*arch.CORE_KEYS,'door_frames','door_assemblies','common_rooms','window_profiles',
        'facade_subsystem_profiles','display_shared','facade_system_checks','facade_review_candidates','construction_sequence')
    report.update(runtime_native_cad_reads_blocked=True,attempted_native_cad_reads=blocked,
        finish_stage_calls_forbidden=True,source_sha256=p.digest(p.source()),
        construction_result_digest=fingerprint({k:data[k]for k in keys}),construction_result_keys=list(keys),
        elapsed_seconds=round(time.monotonic()-started,2))
    target=arch.artifact_path(arch.OUT,'Проверка_PDF_входа.json');target.parent.mkdir(parents=True,exist_ok=True)
    if (arch.OUT/'07_Проверки/Приемка_узлов.json').exists():
        target=p.ROOT.parent/'_work/architecture_runtime/Проверка_PDF_входа.json'
    p.write_json(target,report);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--historical-finishes',action='store_true')
    args=parser.parse_args()
    if args.historical_finishes:parser.error('Historical finish processing is paused')
    main()
