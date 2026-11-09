"""Explicit user status decisions, independent of recognition and QA results."""
import copy
import json
from datetime import datetime


def timestamp(value):
    try:return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
    except (ValueError,TypeError,AttributeError):return None


def valid_status_update(row,source,page,view,base_sha):
    if not isinstance(row,dict)or row.get('schema')!='ar-user-review-status-override-v1':return False
    if row.get('source_pdf_sha256')!=source or row.get('pdf_page')!=page or row.get('view')!=view:return False
    if row.get('original_review_sha256')!=base_sha or row.get('status_only')is not True:return False
    if row.get('engineer_acceptance')is not False or row.get('quantity_release_allowed')is not False:return False
    fields=row.get('fields')
    if not isinstance(fields,dict)or set(fields)!={'status'}or fields['status']not in('open','resolved'):return False
    sha=row.get('record_sha256')
    return isinstance(row.get('issue_id'),str)and timestamp(row.get('recorded_at'))is not None and isinstance(sha,str)and len(sha)==64 and all(c in'0123456789abcdef'for c in sha)


def status_updates(group):
    revision=group.get('user_review_revision',{})
    return [row for row in group.get('user_status_updates',[])if valid_status_update(row,
        group['source_sha256'],group['pdf_page'],group['view'],revision.get('export_sha256'))]


def load_review_seeds(path):
    """Combine frozen review records with separately recorded user decisions."""
    groups = json.loads(path.read_text(encoding='utf-8'))
    overrides_path = path.with_name('review_issue_status_updates.json')
    if not overrides_path.is_file():
        return groups
    overrides = json.loads(overrides_path.read_text(encoding='utf-8'))
    for group in groups:
        revision = group.get('user_review_revision', {})
        records = {row['id'] for row in group['errors']}
        additions = [
            row for row in overrides
            if row.get('issue_id') in records and valid_status_update(
                row, group['source_sha256'], group['pdf_page'], group['view'],
                revision.get('export_sha256')
            )
        ]
        if additions:
            group.setdefault('user_status_updates', []).extend(additions)
    return groups


def initial_numbers(errors, updates):
    """Use the reviewed numbering when it is corroborated by a direct receipt."""
    numbers = {row['id']: number for number, row in enumerate(errors, 1)}
    numbered = [row for row in updates if 'review_number' in row]
    if numbered and all(numbers.get(row['issue_id']) == row['review_number'] for row in numbered):
        return numbers
    return {}


def effective_errors(group):
    rows=copy.deepcopy(group['errors']);by_id={row['id']:row for row in rows}
    for patch in sorted(status_updates(group),key=lambda p:timestamp(p['recorded_at'])):
        row=by_id.get(patch['issue_id'])
        if row is not None:
            old=timestamp(row.get('updated_at'))
            if old is None or timestamp(patch['recorded_at'])>old:row['status']=patch['fields']['status']
    return rows


def effective_review(review,groups,base_sha):
    """Future run priority uses current registered decisions, not an old count."""
    result=copy.deepcopy(review)
    matching=[g for g in groups if g['source_sha256']==review['source_sha256']and g['pdf_page']==review['pdf_page']and g['view']==review['view']
              and g.get('user_review_revision',{}).get('export_sha256')==base_sha]
    for group in matching:
        source={row['id']:row for row in effective_errors(group)}
        for row in result['errors']:
            if row['id']in source:row['status']=source[row['id']]['status']
    return result
