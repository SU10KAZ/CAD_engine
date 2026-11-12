"""Source-grid-aware swing arcs, after the established door templates.

Coarse CAD polylines have real coordinate rounding. Its measured grid bounds
circle residual tolerance; a bare arc never becomes a door without a source leaf.
Original vertices are exported, never replaced by a fitted ideal circle.
"""
import math
import numpy as np
import door_detector as dd


def grid_quantum(element,scale,maximum=.1):
    """Common coordinate step of the element's vertices on both native PDF axes: (quantum, grid residual, float epsilon) or None."""
    if element.closed or not 6<=len(element.points)<=200:return None
    pts=np.array(element.points)/scale;epsilon=max(2e-5,float(np.max(abs(pts)))*2**-22)
    differences=[]
    for axis in range(2):
        values=sorted(set(float(v)for v in pts[:,axis]));d=[b-a for a,b in zip(values,values[1:])if b-a>epsilon*2]
        if len(d)<4:return None
        differences+=d
    minimum=min(differences);candidates=[]
    for divisor in range(1,33):
        q=minimum/divisor
        if not epsilon*10<q<=maximum:continue
        for _ in range(2):
            multiples=[max(1,round(v/q))for v in differences]
            q=sum(k*v for k,v in zip(multiples,differences))/sum(k*k for k in multiples)
        residual=max(abs(v-round(v/q)*q)for v in differences)
        if residual<=epsilon*2:candidates.append((q,residual))
    if not candidates:return None
    quantum,residual=max(candidates)
    return quantum,residual,epsilon


def grid_certificate(element,scale):
    found=grid_quantum(element,scale)
    if found is None:return None
    quantum,residual,epsilon=found
    tolerance=max(dd.CIRCLE['max_residual_mm'],min(6,quantum*scale*.75))
    if tolerance<=dd.CIRCLE['max_residual_mm']:return None
    return {'method':'common_vertex_coordinate_quantum_on_both_native_pdf_axes',
        'vertex_quantum_pdf_pt':quantum,'vertex_quantum_mm':quantum*scale,
        'maximum_grid_residual_pdf_pt':residual,'native_float_tolerance_pdf_pt':epsilon*2,
        'maximum_circle_residual_mm':tolerance,'source_vertices_replaced':False}


def detect(elements,scale,hosts,reserved=()):
    reserved=set(map(tuple,reserved));available=[e for e in elements if e.key not in reserved];certificates={};candidates=[]
    for element in available:
        if dd.circle_arc(element):continue
        cert=grid_certificate(element,scale)
        if cert is None:continue
        arc=dd.circle_arc(element,{**dd.CIRCLE,'max_residual_mm':cert['maximum_circle_residual_mm'],'grid_allowance':False})
        if not arc:continue
        certificates[element.key]=cert;candidates.append({'source_part':list(element.key),**arc,'source_quantum_certificate':cert})
    if not certificates:return [],[]
    template={**dd.TEMPLATE,'id':'source-quantized-swing-v1','circle':{**dd.CIRCLE,'max_residual_mm':max(c['maximum_circle_residual_mm']for c in certificates.values()),'grid_allowance':False}}
    # Do not let an unsupported relaxed arc compete for source leaf ownership.
    permitted=[e for e in available if e.key in certificates or dd.circle_arc(e,template['circle'])is None]
    results=[]
    for row in dd.detect(permitted,circle_template=template,linear_leaf_hosts=hosts):
        cert=certificates.get(tuple(row['arc_source']))
        if cert is None:continue
        row.update(source_quantum_certificate=cert,arc_geometry_method='native_quantized_polyline_with_source_leaf',source_vertices_replaced=False)
        results.append(row)
    return results,candidates
