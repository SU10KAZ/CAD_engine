"""Source-bound reference inputs and structural fill extents for plan regions."""
from __future__ import annotations
import copy
import pipeline as p


def reference_regions(page_number,source_sha,entries):
    return sorted([copy.deepcopy(q)for q in entries if q['pdf_page']==page_number
                   and q['source_sha256']==source_sha and q.get('input_fixed_to_baseline')],key=lambda q:q['view'])


def structural_fill_region(page,drawings):
    from material_profiles import select_profile
    # Scale is unknown while the region is located: the shaft size rule is skipped, labels and sheet-wide rules decide.
    profile,_=select_profile(drawings,page.get_text('words'),page,page.rect,None)
    structural_grays=[*profile['monolith_fill_gray'],*profile['shaft_fill_gray']]
    spans=p.native_spans(page,page.rect)
    legends=[q for q in spans if 'условные обозначения'in q['text'].lower()]
    solids=[];excluded=[]
    for sid,drawing in enumerate(drawings):
        if drawing['type']not in('f','fs')or not any(p.isgray(drawing.get('fill'),value)for value in structural_grays):continue
        rect=p.displayed_rect(page,drawing['rect'])
        if rect.width<=0 or rect.height<=0:continue
        # The symbol column sits left of its text heading. This is an
        # annotation exclusion only, never a rule assigning wall material.
        if any(rect.y0>=q['bbox'][1]-5 and rect.x0>=q['bbox'][0]-100 for q in legends):
            excluded.append(sid);continue
        solids.append(rect)
    if len(solids)<8:return None
    core=p.fitz.Rect(min(r.x0 for r in solids),min(r.y0 for r in solids),max(r.x1 for r in solids),max(r.y1 for r in solids))
    crop=(core+(-96,-96,96,96))&page.rect
    return {'crop':list(crop),'core':list(core),'scale_crop':list(page.rect),
            'method':'source_structural_fill_extent_excluding_text_located_legend','approved':False,
            'source_structural_fills':len(solids),'legend_symbol_source_paths_excluded':excluded}
