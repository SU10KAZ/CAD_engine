"""Completed per-view review targets; no previews or partial export targets."""
from pathlib import Path


def completed_target(project,run_root,job,run_id):
    if job.get('final_report_ready')is not True or not job.get('dataset_id'):
        return None
    if job.get('status')in('running','queued','error'):
        return None
    report=job.get('error_review_report')
    if not report:return None
    project=Path(project).resolve();folder=(Path(run_root)/job['folder']).resolve()
    target=(Path(run_root)/report).resolve()
    try:relative=target.relative_to(project).as_posix()
    except ValueError:return None
    if not all(f.exists()for f in(target,folder/'Геометрия.json.gz',folder/'План_кандидаты.dxf')):
        return None
    return {'project_relative_path':relative,'review_run_id':folder.parent.name,
        'source_run_id':job.get('source_run_id',run_id),'dataset_id':job['dataset_id'],
        'review_ready':True,'previous_completed':False}


def review_target(project,run_root,job,run_id):
    current=completed_target(project,run_root,job,run_id)
    if current:return current
    previous=job.get('previous_completed_review')
    if not previous or not previous.get('review_ready'):return None
    project=Path(project).resolve();target=(project/previous['project_relative_path']).resolve()
    try:target.relative_to(project)
    except ValueError:return None
    folder=target.parent
    if not all(f.exists()for f in(target,folder/'Геометрия.json.gz',folder/'План_кандидаты.dxf')):
        return None
    return {**previous,'previous_completed':True}
