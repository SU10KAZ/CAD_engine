"""Physical ownership of straight, source-supported native ink intervals.

No snapping, buffering of output, endpoint extension or gap closing is performed.
The only collinearity tolerance is directional floating-point roundoff in ULPs.
Rows: points[2], references[{source_path,part,source_segment,native_points[2]}],
owners[], layer, optional id/priority. Geometry units are caller-defined.
Legacy rows retain their display/classification: covered atoms are annotations,
never additional rendered supplemental strokes. References carry native t bounds.
"""
import math
import json
from collections import defaultdict
from shapely.geometry import LineString
from shapely.strtree import STRtree

def _sub(a,b):return (a[0]-b[0],a[1]-b[1])
def _dot(a,b):return a[0]*b[0]+a[1]*b[1]
def _cross(a,b):return a[0]*b[1]-a[1]*b[0]
def _length(v):return math.hypot(*v)
def _mix(a,b,t):return [a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t]
def _roundoff(points):return 32*max(math.ulp(float(v))for p in points for v in p)
def _normal_roundoff(a,b,p):
    v=_sub(b,a);length=_length(v);ux,uy=v[0]/length,v[1]/length
    # An enormous X origin must not merge two genuinely different horizontal Y
    # planes. Only coordinate uncertainty projected onto the normal is relevant.
    return 8*(abs(uy)*sum(math.ulp(float(q[0]))for q in(a,b,p))+
              abs(ux)*sum(math.ulp(float(q[1]))for q in(a,b,p)))
def _tangent_roundoff(a,b,p):
    v=_sub(b,a);length=_length(v);ux,uy=v[0]/length,v[1]/length
    return 2*(abs(ux)*max(math.ulp(float(q[0]))for q in(a,b,p))+
              abs(uy)*max(math.ulp(float(q[1]))for q in(a,b,p)))
def _key(ref):return (ref['source_path'],ref['part'],ref['source_segment'])
def _dedup(rows):
    out={json.dumps(r,sort_keys=True,separators=(',',':')):r for r in rows}
    return [out[k]for k in sorted(out)]

def source_parameters(points,native_points):
    """Certify the two endpoints lie within one actual native linear segment."""
    a,b=native_points;v=_sub(b,a);length=_length(v)
    if length==0:raise ValueError('zero-length native source segment')
    ts=[];residual=0
    for p in points:
        delta=_sub(p,a);distance=abs(_cross(delta,v))/length
        t=_dot(delta,v)/(length*length)
        parameter_roundoff=_tangent_roundoff(a,b,p)/length+8*math.ulp(max(1.,abs(t)))
        if distance>_normal_roundoff(a,b,p) or t < -parameter_roundoff or t > 1+parameter_roundoff:
            raise ValueError('output/input edge is not a subinterval of its native source')
        ts.append(min(1.,max(0.,t)));residual=max(residual,distance)
    return ts,residual

def _collinear(first,second):
    a,b=first['points'];v=_sub(b,a);length=_length(v)
    return all(abs(_cross(_sub(p,a),v))/length<=_normal_roundoff(a,b,p) for p in second['points'])

def _reference_axis_points(rows):
    # A deterministic geometry key; source IDs, row/ref order and direction
    # never select the axis. Native parameters keep their original direction.
    candidates=[ref['native_points'] for row in rows for ref in row.get('references',[])
                if len(ref.get('native_points',[]))==2 and ref['native_points'][0]!=ref['native_points'][1]]
    if not candidates:candidates=[row['points'] for row in rows]
    normalized=[tuple(sorted(tuple(float(v) for v in p) for p in pts)) for pts in candidates]
    return max(normalized,key=lambda pts:(_length(_sub(pts[1],pts[0])),pts))


def _collinear_reference_axis(first,second):
    a,b=_reference_axis_points((first,second));v=_sub(b,a);length=_length(v)
    # A short rounded edge can lie within the endpoint ULP corridor of an
    # unrelated perpendicular source. Both original physical axes must agree;
    # choosing one global axis from the short endpoints alone loses real ink.
    native=[p for row in (first,second) for ref in row.get('references',[])
            for p in ref.get('native_points',[])]
    return all(abs(_cross(_sub(p,a),v))/length<=_normal_roundoff(a,b,p)
               for p in native+[p for row in (first,second) for p in row['points']])


def positive_reference_axis_overlap(first,second):
    if not _collinear_reference_axis(first,second):return False
    from fractions import Fraction
    a,b=_reference_axis_points((first,second));v=_sub(b,a)
    axis=0 if abs(v[0])>=abs(v[1]) else 1
    if all(row['points'][0][axis]!=row['points'][1][axis] for row in (first,second)):
        spans=[sorted(Fraction(float(p[axis])) for p in row['points']) for row in (first,second)]
    else:
        length=_length(v);u=(v[0]/length,v[1]/length)
        spans=[sorted(sum((Fraction(float(p[j]))-Fraction(float(a[j])))*Fraction(float(u[j]))
                          for j in (0,1)) for p in row['points']) for row in (first,second)]
    return max(q[0] for q in spans)<min(q[1] for q in spans)


def normalize(supplemental,legacy=(), *, reference_axis=False):
    """Return disjoint native atoms and explicit legacy-owned overlap annotations.

    supplemental: new source segments; legacy: already rendered window/subsystem
    rows. All input refs must specify original native segment points. Each output
    source reference records the directed native t endpoints and undirected span.
    A legacy-covered atom goes only to covered_by_legacy, with render=False.
    Legacy conflicts are reported, never silently reclassified or erased.

    reference_axis=True is an explicit prepared-row API: each alias must have
    a finite positive native parameter span, and all aliases on one row must
    describe the same collinear original physical axis. Incompatible aliases
    raise ValueError. The default False keeps the historical behavior.
    """
    collinear=_collinear_reference_axis if reference_axis else _collinear
    rows=[]
    for is_legacy,items in((False,supplemental),(True,legacy)):
        for row in items:
            if len(row['points'])!=2:raise ValueError('normalize requires straight two-point input rows')
            pts=[[float(v)for v in p]for p in row['points']]
            if not all(math.isfinite(v)for p in pts for v in p):raise ValueError('nonfinite coordinate')
            if _length(_sub(pts[1],pts[0]))==0:raise ValueError('zero-length input row')
            refs=row.get('references',[])
            if not refs:raise ValueError('missing native source references')
            for ref in refs:
                _key(ref);source_parameters(pts,ref['native_points'])
            if reference_axis:
                for ref in refs:
                    ts,_=source_parameters(pts,ref['native_points'])
                    if ts[0]==ts[1]:
                        raise ValueError('native reference axis has no positive source parameter span')
                if not _collinear_reference_axis(row,row):
                    raise ValueError('incompatible native reference axes on one prepared row')
            rows.append({**row,'points':pts,'references':refs,'legacy':is_legacy,
                'owners':sorted(set(row.get('owners',[]))),'layer':row.get('layer','legacy'if is_legacy else'supplemental')})
    rows.sort(key=lambda r:(tuple(sorted(map(tuple,r['points']))),r['legacy'],r['layer'],
        tuple(sorted(_key(q)for q in r['references'])),str(r.get('id',''))))
    if not rows:return {'supplemental':[],'covered_by_legacy':[],'legacy_conflicts':[],'checks':{'input_rows':0,'invented_geometry':False}}
    lines=[LineString(r['points'])for r in rows];tree=STRtree(lines);parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    # Group only collinear neighboring/overlapping rows. An actual empty interval
    # is still empty after grouping: it receives no active owner below.
    for i,row in enumerate(rows):
        eps=_roundoff(row['points'])
        for j in tree.query(lines[i].buffer(eps)):
            j=int(j)
            if j>i and collinear(row,rows[j]):parent[root(j)]=root(i)
    components=defaultdict(list)
    for i in range(len(rows)):components[root(i)].append(i)
    groups=[]
    for component in components.values():
        pending=list(component)
        while pending:
            anchor=pending[0];group=[i for i in pending if collinear(rows[anchor],rows[i])]
            groups.append(group);chosen=set(group);pending=[i for i in pending if i not in chosen]
    emitted=[];covered=[];conflicts=[];input_coverage=0;output_coverage=0
    for group in groups:
        # Legacy-only components are unchanged and need no supplemental ledger.
        if all(rows[i]['legacy']for i in group):continue
        anchor=rows[group[0]];origin=anchor['points'][0]
        axis_points=_reference_axis_points([rows[i] for i in group]) if reference_axis else anchor['points']
        v=_sub(axis_points[1],axis_points[0]);length=_length(v)
        u=(v[0]/length,v[1]/length)
        if u[0]<0 or u[0]==0 and u[1]<0:u=(-u[0],-u[1])
        intervals=[]
        coordinate=0 if abs(u[0])>=abs(u[1]) else 1
        # Usually the dominant coordinate gives an exact gap-preserving order.
        # If a genuine positive native subinterval rounds only in the other
        # coordinate, use exact tangent projection for the entire group instead
        # of silently collapsing it to zero. No point is moved or extended.
        use_coordinate=all(rows[i]['points'][0][coordinate]!=rows[i]['points'][1][coordinate] for i in group)
        for index in group:
            r=rows[index]
            if reference_axis:
                from fractions import Fraction
                if use_coordinate:
                    x0,x1=((Fraction(float(p[coordinate]))-Fraction(float(origin[coordinate])))/Fraction(float(u[coordinate])) for p in r['points'])
                else:
                    x0,x1=(sum((Fraction(float(p[j]))-Fraction(float(origin[j])))*Fraction(float(u[j])) for j in (0,1)) for p in r['points'])
            else:x0,x1=(_dot(_sub(p,origin),u)for p in r['points'])
            intervals.append({'index':index,'x0':x0,'x1':x1,'lo':min(x0,x1),'hi':max(x0,x1)})
        nodes=sorted(set(x for q in intervals for x in(q['lo'],q['hi'])))
        for left,right in zip(nodes,nodes[1:]):
            if not left<right:continue
            # No epsilon expansion: even a tiny real source gap stays unowned.
            active=[q for q in intervals if q['lo']<=left and q['hi']>=right]
            new=[q for q in active if not rows[q['index']]['legacy']]
            if not new:continue
            old=[q for q in active if rows[q['index']]['legacy']]
            candidates=old or new
            selected=min(candidates,key=lambda q:(rows[q['index']].get('priority',0),
                rows[q['index']]['layer'],*( (tuple(sorted(map(tuple,rows[q['index']]['points']))),) if reference_axis else () ),tuple(sorted(_key(r)for r in rows[q['index']]['references'])),str(rows[q['index']].get('id',''))))
            host=rows[selected['index']];span=selected['x1']-selected['x0']
            pts=[_mix(*host['points'],(x-selected['x0'])/span)for x in(left,right)]
            if reference_axis and pts[0]==pts[1]:
                raise ValueError('reference_axis_unrepresentable_positive_interval: rounded output endpoints coincide; no ledger returned')
            refs=[];claims=[]
            for q in active:
                row=rows[q['index']];native_refs=[]
                for ref in row['references']:
                    ts,error=source_parameters(pts,ref['native_points'])
                    if reference_axis and ts[0]==ts[1]:
                        raise ValueError('reference_axis_unrepresentable_positive_interval: native output parameter span collapsed; no ledger returned')
                    proof={k:ref[k]for k in('source_path','part','source_segment')}
                    proof.update(source_parameter_interval=sorted(ts),source_parameters_at_output_endpoints=ts,
                        maximum_perpendicular_residual=error,
                        maximum_endpoint_reconstruction_residual=max(_length(_sub(p,_mix(*ref['native_points'],t)))for p,t in zip(pts,ts)))
                    if 'native_clip_evidence'in ref:proof['native_clip_evidence']=ref['native_clip_evidence']
                    native_refs.append(proof);refs.append(proof)
                claim={'input_id':row.get('id'),'layer':row['layer'],'legacy':row['legacy'],
                    'owners':row['owners'],'references':_dedup(native_refs)}
                claim.update({key:row[key]for key in('original_record_id','original_row_index','original_row_edge')if key in row})
                claims.append(claim)
            atom={'points':pts,'references':_dedup(refs),'claims':_dedup(claims),
                'owners':sorted(set(o for c in claims for o in c['owners'])),
                'display_owner':{'input_id':host.get('id'),'layer':host['layer'],'owners':host['owners'],'legacy':host['legacy']},
                'render':not bool(old),'role':'legacy_owned_native_interval'if old else'supplemental_native_interval',
                'native_ink_only':True,'invented_closing_edges':False}
            atom['display_owner'].update({key:host[key]for key in('original_record_id','original_row_index','original_row_edge')if key in host})
            if old:covered.append(atom)
            else:emitted.append(atom)
            if len(old)>1:conflicts.append({'points':pts,'legacy_claims':[c for c in atom['claims']if c['legacy']]})
            input_coverage+=(float(right-left) if reference_axis else right-left);output_coverage+=_length(_sub(pts[1],pts[0]))
    return {'supplemental':emitted,'covered_by_legacy':covered,'legacy_conflicts':conflicts,
        'checks':{'input_rows':len(rows),'collinear_groups_with_new_ink':sum(any(not rows[i]['legacy']for i in g)for g in groups),
            'new_ink_union_length_including_legacy_coverage':input_coverage,
            'output_ledger_length':output_coverage,'length_error':abs(input_coverage-output_coverage),
            'invented_geometry':False,'output_uses_native_subintervals':True,
            'legacy_geometry_rewritten':False,'legacy_conflicts_require_caller_review':bool(conflicts)}}
