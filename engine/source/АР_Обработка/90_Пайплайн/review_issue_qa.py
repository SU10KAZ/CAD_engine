"""Display-only technical issue evidence, bound to an exact geometry subject."""
from __future__ import annotations
import gzip,json,hashlib
from pathlib import Path

BINDING_KEYS=('source_sha256','pdf_page','view','dataset_id','engine_manifest_sha256')
LABEL='Дверные исходные детали перенесены; тип/полный проём требуют проверки'

def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def binding(summary,view):
    if not isinstance(summary,dict):return {}
    return {'source_sha256':summary.get('source_sha256'),'pdf_page':summary.get('pdf_page'),
        'view':view,'dataset_id':summary.get('dataset_id'),'engine_manifest_sha256':summary.get('engine_manifest_sha256')}

def valid_records(rows):
    if not isinstance(rows,dict)or not rows:return False
    for key,row in rows.items():
        if not isinstance(key,str)or not key or not isinstance(row,dict):return False
        if row.get('technical_status')!='source_parts_transferred_requires_review':return False
        if row.get('scope')!='native_door_components_only'or row.get('text')!=LABEL:return False
        if row.get('user_issue_status_modified')is not False or row.get('wall_part_status')!='not_checked':return False
        if not isinstance(row.get('scope_note'),str):return False
    return True

def matches(envelope,summary,view,geometry_file=None):
    if not isinstance(envelope,dict)or envelope.get('status')!='source_transfer_checked_partial_unknown':return False
    if envelope.get('user_issue_status_modified')is not False or envelope.get('quantity_release_allowed')is not False:return False
    if not valid_records(envelope.get('issues')):return False
    want=binding(summary,view);got=envelope.get('source_binding',{})
    if not isinstance(got,dict):return False
    if not all(want.get(k)is not None and type(got.get(k))is type(want[k])and got.get(k)==want[k]for k in BINDING_KEYS):return False
    sha=envelope.get('candidate_geometry_sha256')
    if not isinstance(sha,str)or len(sha)!=64 or any(c not in'0123456789abcdef'for c in sha):return False
    if geometry_file is not None:
        try:
            if sha!=digest(geometry_file):return False
        except (OSError,TypeError,ValueError):return False
    return True

def from_candidate_review(qa,geometry_file,summary,view,issue_notes=None):
    if not isinstance(qa,dict)or qa.get('required_transfer_checks_passed')is not True:return None
    if qa.get('status','partial_unknown')!='partial_unknown':return None
    if any(key in qa and qa[key]is not False for key in('user_issue_status_modified','quantity_release_allowed')):return None
    rows=qa.get('issues')
    if not isinstance(rows,list)or not rows:return None
    if not all(isinstance(q,dict)and isinstance(q.get('id'),str)and q['id']and q.get('required_source_transfer_passed')is True for q in rows):return None
    if len({q['id']for q in rows})!=len(rows):return None
    notes=issue_notes or{}
    if not isinstance(notes,dict)or any(not isinstance(v,str)for v in notes.values()):return None
    try:
        file=Path(geometry_file);subject=Path(qa.get('candidate_file',''))
        if not subject.is_file()or not file.is_file():return None
        sha=qa.get('candidate_sha256')
        if not sha or digest(file)!=sha or digest(subject)!=sha:return None
        with gzip.open(subject,'rt',encoding='utf-8')as stream:subject_data=json.load(stream)
        if not isinstance(subject_data,dict)or not isinstance(subject_data.get('summary'),dict):return None
        actual=subject_data['summary'];subject_view=actual.get('source_view',actual.get('view',1))
        expected=binding(summary,view);observed=binding(actual,subject_view)
        if not all(expected.get(k)is not None and type(expected[k])is type(observed.get(k))and expected[k]==observed.get(k)for k in BINDING_KEYS):return None
        qa_sha=hashlib.sha256(json.dumps(qa,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    except (OSError,TypeError,ValueError,EOFError):return None
    envelope={'status':'source_transfer_checked_partial_unknown','source_binding':observed,
        'candidate_geometry_sha256':sha,'QA_report_sha256':qa_sha,
        'user_issue_status_modified':False,'quantity_release_allowed':False,
        'issues':{q['id']:{'technical_status':'source_parts_transferred_requires_review','text':LABEL,
            'scope':'native_door_components_only','scope_note':notes.get(q['id'],''),
            'wall_part_status':'not_checked','user_issue_status_modified':False}for q in rows}}
    return envelope if matches(envelope,summary,view,file)else None

def load_for_view(folder,summary,view):
    file=Path(folder)/'Техническая_проверка_дверных_отметок.json'
    if not file.exists():return None
    try:envelope=json.loads(file.read_text(encoding='utf-8'))
    except (OSError,TypeError,ValueError):return None
    return envelope if matches(envelope,summary,view,Path(folder)/'Геометрия.json.gz')else None
