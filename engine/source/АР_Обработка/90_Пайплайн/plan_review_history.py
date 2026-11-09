"""Validate the user's source review; show its history without accepting new geometry."""
import json
from report_layout import artifact_path


def read_history(base):
    text=artifact_path(base,'Данные_плана.js').read_text(encoding='utf-8')
    payload=json.loads(text.split('=',1)[1].rstrip(';'))
    nodes={q['id']:q for q in payload['nodes']};history={}
    files=sorted((base/'07_Проверки/Отзывы').glob('*.json'))
    for path in files:
        bundle=json.loads(path.read_text(encoding='utf-8'))
        if bundle['dataset_id']!=payload['dataset_id']or bundle['source_sha256']!=payload['summary']['source_sha256']:
            raise ValueError('Review refers to a different source dataset: '+path.name)
        if bundle['schema']=='ar-plan-node-review-v1':
            seen=set()
            for row in bundle['decisions']:
                id=row['node_id']
                if id in seen or id not in nodes or row['node_digest']!=nodes[id]['digest']:
                    raise ValueError('Stale, duplicate or unknown reviewed node: '+id)
                if row['decision']not in('correct','missing','mixed','unclear')or not row['reviewer'].strip():
                    raise ValueError('Invalid review decision: '+id)
                seen.add(id)
                history.setdefault(id,[]).append({**row,'source_dataset_id':bundle['dataset_id'],
                    'source_report':base.name,'applies_to':'reviewed_source_geometry_only','new_geometry_approved':False})
        elif bundle['schema']=='ar-plan-review-followup-v1':
            for row in bundle['notes']:
                if row['node_id']not in nodes:raise ValueError('Unknown follow-up node')
                history.setdefault(row['node_id'],[]).append({**row,'reviewer':bundle['reviewer'],
                    'source_dataset_id':bundle['dataset_id'],'source_report':base.name,'applies_to':'user_followup',
                    'new_geometry_approved':False})
    return history
