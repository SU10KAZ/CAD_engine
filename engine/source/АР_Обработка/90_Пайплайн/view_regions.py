"""Source-bound reference inputs and structural fill extents for plan regions."""
from __future__ import annotations
import copy
import re
import pipeline as p

ISOLATED_MAX_AREA_SHARE=.05   # an isolated group is a key plan or a mark only while it is a small part of the main group
LEGEND_ITEM=re.compile(r'^\s*[-–—]\s*(?:стен|перегород|монолит|колонн|пилон)',re.I)
LEGEND_TEXT_GAP_PT=60


def reference_regions(page_number,source_sha,entries):
    return sorted([copy.deepcopy(q)for q in entries if q['pdf_page']==page_number
                   and q['source_sha256']==source_sha and q.get('input_fixed_to_baseline')],key=lambda q:q['view'])


def annotation_fills(solids,spans,gap):
    """Indexes of structural-coloured fills that are not the plan: legend samples (a fill with «- Стены …» on its right, for
    sheets whose legend has no heading) and small groups farther than `gap` points from the main group (a key plan at the
    title block). The second building of a sheet is a large group and stays."""
    items=[q['bbox']for q in spans if LEGEND_ITEM.match(q['text'])]
    found={n for n,r in enumerate(solids)if any(0<=box[0]-r.x1<=LEGEND_TEXT_GAP_PT and r.y0<=box[3]and r.y1>=box[1]for box in items)}
    rest=[n for n in range(len(solids))if n not in found];groups=[]
    near=lambda a,b:max(a.x0-b.x1,b.x0-a.x1,a.y0-b.y1,b.y0-a.y1)<=gap
    while rest:
        group=[rest.pop()];queue=list(group)
        while queue:
            seed=solids[queue.pop()];hit=[n for n in rest if near(seed,solids[n])]
            rest=[n for n in rest if n not in hit];group+=hit;queue+=hit
        groups.append(group)
    area=lambda group:sum(solids[n].width*solids[n].height for n in group)
    if groups:
        main=max(groups,key=lambda group:(len(group),area(group)));limit=ISOLATED_MAX_AREA_SHARE*area(main)
        for group in groups:
            if group is not main and area(group)<=limit:found.update(group)
    return found


def structural_fill_region(page,drawings):
    from material_profiles import select_profile
    # Scale is unknown while the region is located: the shaft size rule is skipped, labels and sheet-wide rules decide.
    profile,_=select_profile(drawings,page.get_text('words'),page,page.rect,None)
    structural_grays=[*profile['monolith_fill_gray'],*profile['shaft_fill_gray']]
    spans=p.native_spans(page,page.rect)
    legends=[q for q in spans if 'условные обозначения'in q['text'].lower()]
    solids=[];excluded=[];sources=[]
    for sid,drawing in enumerate(drawings):
        if drawing['type']not in('f','fs')or not any(p.isgray(drawing.get('fill'),value)for value in structural_grays):continue
        rect=p.displayed_rect(page,drawing['rect'])
        if rect.width<=0 or rect.height<=0:continue
        # The symbol column sits left of its text heading. This is an
        # annotation exclusion only, never a rule assigning wall material.
        if any(rect.y0>=q['bbox'][1]-5 and rect.x0>=q['bbox'][0]-100 for q in legends):
            excluded.append(sid);continue
        solids.append(rect);sources.append(sid)
    if profile.get('isolated_fill_gap_pt'):
        aside=annotation_fills(solids,spans,profile['isolated_fill_gap_pt']);excluded+=[sources[n]for n in sorted(aside)]
        solids=[rect for n,rect in enumerate(solids)if n not in aside]
    if len(solids)<8:return None
    core=p.fitz.Rect(min(r.x0 for r in solids),min(r.y0 for r in solids),max(r.x1 for r in solids),max(r.y1 for r in solids))
    crop=(core+(-96,-96,96,96))&page.rect
    return {'crop':list(crop),'core':list(core),'scale_crop':list(page.rect),
            'method':'source_structural_fill_extent_excluding_text_located_legend','approved':False,
            'source_structural_fills':len(solids),'legend_symbol_source_paths_excluded':excluded}
