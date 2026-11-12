"""Drawing-convention profiles for plan materials (fill and hatch grays), chosen from the sheet itself.

The profiles are data (templates/material-profiles-v1.json); this module loads them and selects one from
source evidence. Selection is conservative: a non-default profile is chosen only when every rule of its
`selection` block holds, otherwise the default (historical) profile is used.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
import pymupdf as fitz

TEMPLATE=Path(__file__).resolve().parent/'templates'/'material-profiles-v1.json'
GRAY_FIELDS=('monolith_fill_gray','shaft_fill_gray','masonry_hatch_gray','concrete_hatch_gray','alternate_boundary_gray')
ACCEPTANCE_FIELDS=('min_area_mm2','min_effective_width_mm','min_hatch_lines','min_hatch_density','min_boundary_fraction','max_effective_width_mm')


def load_template(path=TEMPLATE):
    template=json.loads(Path(path).read_text(encoding='utf-8'))
    profiles=template.get('profiles')
    if not profiles:raise ValueError('Material profile template has no profiles')
    ids=[profile['id']for profile in profiles]
    if len(set(ids))!=len(ids):raise ValueError('Material profile ids must be unique')
    if template.get('default_profile')not in ids:raise ValueError('Default material profile is not defined')
    for profile in profiles:
        for field in GRAY_FIELDS:
            if not isinstance(profile.get(field),list)or any(not isinstance(v,(int,float))for v in profile[field]):
                raise ValueError(f'Material profile {profile["id"]}: {field} must be a list of grays')
        pen=profile.get('door_pen_max_width')
        if isinstance(pen,bool)or not isinstance(pen,(int,float))or pen<=0:raise ValueError(f'Material profile {profile["id"]}: door_pen_max_width must be a positive number')
        for flag in('door_stitch_segments','door_grid_tolerance'):
            if not isinstance(profile.get(flag),bool):raise ValueError(f'Material profile {profile["id"]}: {flag} must be a boolean')
        acceptance=profile.get('masonry_acceptance')or{}
        if set(acceptance)!=set(ACCEPTANCE_FIELDS):raise ValueError(f'Material profile {profile["id"]}: masonry_acceptance fields')
    return template


def default_profile(template=None):
    template=template or load_template()
    return profile_by_id(template['default_profile'],template)


def door_settings(profile=None):
    """(max source pen width, stitch arc fragments, widen door tolerances by the source vertex grid) for door strokes;
    no profile means the default one."""
    profile=profile or default_profile()
    return float(profile['door_pen_max_width']),bool(profile['door_stitch_segments']),bool(profile['door_grid_tolerance'])


def profile_by_id(profile_id,template=None):
    template=template or load_template()
    for profile in template['profiles']:
        if profile['id']==profile_id:return profile
    raise KeyError(f'Unknown material profile: {profile_id}')


def is_gray_in(color,values,tolerance=.018):
    """Same test as pipeline.isgray, against any gray of the list."""
    return color is not None and any(max(abs(x-value)for x in color)<tolerance for value in values)


def label_tokens(text):
    return [token for token in re.split(r'[\s/,;:()]+',text.strip().casefold())if token]


def _displayed(page,rect):
    return fitz.Rect(rect)*page.rotation_matrix


def _overlaps(a,b):
    return a.x0<=b.x1 and a.x1>=b.x0 and a.y0<=b.y1 and a.y1>=b.y0


def evaluate_selection(profile,drawings,words,page,crop,scale,tolerance=.018):
    """Counters and failed rules for one profile's `selection` block; drawings and words in source (unrotated) space."""
    rule=profile['selection'];crop=fitz.Rect(crop)
    shafts=[];monolith=0;forbidden=0
    for drawing in drawings:
        kind=drawing['type']
        if kind in('f','fs')and drawing.get('fill')is not None:
            fill=drawing['fill']
            is_shaft=is_gray_in(fill,profile['shaft_fill_gray'],tolerance)
            is_monolith=is_gray_in(fill,profile['monolith_fill_gray'],tolerance)
            if is_shaft or is_monolith:
                rect=_displayed(page,drawing['rect'])
                if _overlaps(crop,rect):
                    if is_shaft:shafts.append(rect)
                    if is_monolith:monolith+=1
        if kind in('s','fs')and is_gray_in(drawing.get('color'),rule['forbidden_masonry_hatch_gray'],tolerance):
            if _overlaps(crop,_displayed(page,drawing['rect'])):forbidden+=1
    size_checked=scale is not None
    limit=rule['shaft_small_side_mm']
    small=[r for r in shafts if not size_checked or(r.width*scale<=limit and r.height*scale<=limit)]
    labels={token.casefold()for token in profile['shaft_labels']}
    label_rects=[]
    for word in words:
        if any(token in labels for token in label_tokens(word[4])):label_rects.append(_displayed(page,word[:4]))
    margin=rule['label_touch_tolerance_pt']
    labeled=sum(any(_overlaps(rect+(-margin,-margin,margin,margin),label)for label in label_rects)for rect in small)
    small_fraction=len(small)/len(shafts)if shafts else 0.0
    label_fraction=labeled/len(small)if small else 0.0
    failed=[]
    if small_fraction<rule['shaft_small_fraction']:failed.append('shaft_small_fraction')
    if label_fraction<rule['shaft_label_fraction']:failed.append('shaft_label_fraction')
    if monolith<rule['min_monolith_fills']:failed.append('min_monolith_fills')
    if forbidden:failed.append('forbidden_masonry_hatch_gray')
    return {'shaft_fills':len(shafts),'shaft_small_fills':len(small),'shaft_small_fraction':round(small_fraction,4),
            'shaft_labeled_fills':labeled,'shaft_label_fraction':round(label_fraction,4),
            'monolith_fills':monolith,'forbidden_hatch_strokes':forbidden,
            'size_checked':size_checked,'failed_rules':failed}


def select_profile(drawings,words,page,crop,scale=None,template=None):
    """(profile, evidence). `scale` is mm per PDF point; None skips the shaft size rule (region search, scale unknown)."""
    template=template or load_template();tolerance=template.get('gray_tolerance',.018)
    candidates={}
    for profile in template['profiles']:
        if not profile.get('selection'):continue
        evidence=evaluate_selection(profile,drawings,words,page,crop,scale,tolerance)
        candidates[profile['id']]=evidence
        if not evidence['failed_rules']:
            return profile,{'selected':profile['id'],'default':False,'candidates':candidates}
    chosen=default_profile(template)
    return chosen,{'selected':chosen['id'],'default':True,'candidates':candidates}


def shaft_labels(bounds,words,page,profile,tolerance=None):
    """Service-mark words (profile `shaft_labels`) touching a shaft fill; bounds are displayed PDF points (x0,y0,x1,y1)."""
    labels={token.casefold()for token in profile['shaft_labels']}
    if not labels:return []
    margin=(profile.get('selection')or{}).get('label_touch_tolerance_pt',3)if tolerance is None else tolerance
    rect=fitz.Rect(*bounds)+(-margin,-margin,margin,margin);found=set()
    for word in words:
        if any(token in labels for token in label_tokens(word[4]))and _overlaps(rect,_displayed(page,word[:4])):found.add(word[4])
    return sorted(found)


def profile_for_data(data,template=None):
    """Profile recorded by plan_layers.analyze in the data summary; data without one predate profiles (default)."""
    template=template or load_template()
    recorded=(data.get('summary')or{}).get('material_profile')
    return profile_by_id(recorded['id'],template)if recorded else default_profile(template)
