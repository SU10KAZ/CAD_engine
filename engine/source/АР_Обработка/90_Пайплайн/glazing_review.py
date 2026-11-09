"""Pure view model: no PDF recognition and no change to geometry ownership."""
from collections import defaultdict
from html import escape

def model(data):
    semantic_keys=('window_profiles','ground_floor_glazing_profiles','stepped_glazing_profiles','local_facade_glazing_profiles')
    # A raw profile is unclassified until the enrichment has supplied its field,
    # including an intentionally empty semantic list. Empty never falls back.
    raw=data.get('profiles',[]) if not any(key in data for key in semantic_keys) else []
    result={'glazing':[r for k in semantic_keys for r in data.get(k,[])],
            'profiles':raw,'subsystem':data.get('facade_subsystem_profiles',[]),
            'screens':data.get('screens',[]),
            'shared':data.get('display_shared',data.get('shared',[])),
            'panel-candidates':data.get('source_profile_panel_review_parts',[])}
    for key,rows in result.items():
        for row in rows:
            points=row.get('points',[])
            if len(points)<2:raise ValueError('Physical profile row has no source ink: '+key)
            if key=='panel-candidates' and (row.get('native_ink_only') is not True or row.get('invented_closing_edges') is not False):
                raise ValueError('Unproved panel geometry cannot be drawn')
    return result

def focus_marks(rows,scale):
    """Camera destinations from actual physical ink; never exports a bbox edge."""
    owners=defaultdict(list)
    for row in rows:
        for owner in row.get('owners',[]):owners[str(owner)].extend(row['points'])
    margin=350/scale
    return [{'title':'Оконные профили: кандидат '+owner,'bounds':[
        min(p[0]for p in pts)-margin,min(p[1]for p in pts)-margin,
        max(p[0]for p in pts)+margin,max(p[1]for p in pts)+margin],
        'camera_only':True,'window_unit_confirmed':False}for owner,pts in sorted(owners.items())]

def extra_groups(vm):
    groups=[]
    for key,color in (('subsystem','#8b531e'),('panel-candidates','#a55b00')):
        rows=vm[key]
        if not rows:continue
        lines=[]
        for row in rows:
            points=' '.join(f'{x:.8f},{y:.8f}'for x,y in row['points'])
            label='Подсистема: кандидат'if key=='subsystem'else'Исходная профильная панель: заполнение и роль не установлены'
            lines.append('<polyline points="'+points+'"><title>'+escape(label)+'</title></polyline>')
        groups.append(f'<g id="{key}" fill="none" stroke="{color}" stroke-width="1.5">'+''.join(lines)+'</g>')
    return ''.join(groups)

def extra_controls(vm):
    return ''.join(f'<label style="color:{color}"><input type="checkbox" data-layer="{key}" checked>{title}: {len(vm[key])} фрагм.</label>'
        for key,color,title in (('subsystem','#8b531e','Подсистема: кандидаты'),('panel-candidates','#a55b00','Профильные панели: заполнение и роль неизвестны'))if vm[key])
