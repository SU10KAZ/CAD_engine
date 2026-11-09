"""Canonical physical normalization; logical native aliases are a post-pass.

Only genuine owned and already rendered Scene rows enter public normalize_view.
Aliases never become physical inputs, owners, axes, cuts or normalizer nodes.
Exact rational interval metadata retains one-float-step positive logical spans.
"""
import copy,hashlib,json,math
from fractions import Fraction
from shapely.strtree import STRtree
from native_interval_adapter import normalize_view,source_index,_search_domain
from native_interval_ownership import _collinear,source_parameters
from native_physical_legacy_inventory import physical_legacy_inventory,inventory_contract

def _expanded_physical_inventory(core):
    """Retain each original class/owner path behind a deduplicated Scene line."""
    inventory=physical_legacy_inventory(core);expanded={};metadata={}
    for layer,rows in inventory.items():
        for row in rows:
            contexts=row['physical_alias_contexts']
            for context in contexts:
                path=context['physical_parent_reference_path']
                original=core
                for key in path.split('/'):
                    original=original[int(key)]if isinstance(original,list)else original[key]
                item={**copy.deepcopy(row),**(copy.deepcopy(original)if isinstance(original,dict)else{})}
                # Each alias has its own parent, fallback owner and target.
                item.update({k:copy.deepcopy(v)for k,v in context.items()if k!='layer'})
                if 'physical_emitted_points'in context:item['points']=copy.deepcopy(context['physical_emitted_points'])
                item['id']=path
                expanded.setdefault(context['layer'],[]).append(item)
                metadata[path]={k:copy.deepcopy(item[k])for k in('physical_parent_reference_path','physical_parent_reference','physical_alias_paths','physical_render_targets')if k in item}
                metadata[path].update(inventory_record_id=path,input_record_id=original.get('id',path)if isinstance(original,dict)else path)
    return expanded,metadata

def _fraction(value):return Fraction.from_float(float(value))
def _exact(value):return {'numerator':str(value.numerator),'denominator':str(value.denominator)}
def _fingerprint(result):
    fields=('points','references','claims','display_owner','render','role')
    payload={key:[{f:q.get(f)for f in fields}for q in result[key]]for key in('supplemental','covered_by_legacy')}
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def _target_emission_index(atoms,owned_by_id):
    """Reference the single native proof; suppress only in a matching target.

    Global covered_by_legacy is a physical source atlas, not an emission list.
    Each target selects one existing native claim when its legacy coverage is
    absent. No second normalizer, endpoint interpolation or alias pass is used.
    """
    result={target:{'emitted':[],'covered_by_legacy':[]}for target in('scene','cad')}
    for ordinal,atom in enumerate(atoms):
        native=[q for q in atom['claims']if not q['legacy']]
        if not native:raise ValueError('native proof atom has no new source claim')
        for claim in atom['claims']:
            if claim['legacy']and(not claim.get('physical_render_targets')or set(claim['physical_render_targets'])-set(result)):
                raise ValueError('legacy claim has no supported physical render target')
        def rank(q):
            source=owned_by_id[q['input_record_id']]
            refs=tuple(sorted((r['source_path'],r['part'],r['source_segment'])for r in q['references']))
            return source.get('priority',0),q['layer'],refs,str(q.get('input_id',''))
        selected=min(native,key=rank)
        native_owner={k:copy.deepcopy(selected[k])for k in('input_id','layer','owners','legacy','original_record_id',
            'original_row_index','original_row_edge','input_record_id','input_role','input_roles')if k in selected}
        for target,items in result.items():
            legacy=[q for q in atom['claims']if q['legacy']and target in q['physical_render_targets']]
            if legacy:items['covered_by_legacy'].append({'physical_atom_index':ordinal,
                'legacy_claim_indices':[i for i,q in enumerate(atom['claims'])if q in legacy]})
            else:items['emitted'].append({'physical_atom_index':ordinal,'display_owner':copy.deepcopy(native_owner)})
    return result

def target_emission_rows(result,target):
    """Materialize a render view of proof atoms, never another counted object."""
    if target not in('scene','cad'):raise ValueError('unsupported native emission target')
    atoms=result['supplemental']+result['covered_by_legacy'];rows=[]
    for view in result['target_emission_index'][target]['emitted']:
        atom=atoms[view['physical_atom_index']]
        if atom['render']and atom['display_owner']==view['display_owner']:rows.append(atom)
        else:rows.append({**atom,'display_owner':copy.deepcopy(view['display_owner']),
            'render':True,'role':'supplemental_native_interval'})
    return rows

def annotate_native_aliases(atoms,strokes,reference_rows=None,contact_diagnostics=None):
    """Return nonemitting subinterval annotations without changing any atom.

    Full native segments condition ONLY this logical association calculation;
    the canonical physical normalizer has already finished before this call.
    Fractions avoid a positive one-step interval collapsing in normalized t.
    """
    index=source_index(strokes);segments=[]
    for source in strokes:
        for segment,(a,b)in enumerate(zip(source['points'],source['points'][1:])):
            if a!=b:segments.append({'source_path':source['source_path'],'part':source['part'],'source_segment':segment,
                'points':[a,b],'native_points':[a,b],'source_clip_evidence':source.get('source_clip_evidence')})
    if reference_rows is not None:
        selected=[]
        for row in reference_rows:
            key=row['source_path'],row['part'];j=row['source_segment']
            for source in index[key]:
                native=source['points'][j:j+2]
                if len(native)!=2 or native[0]==native[1]:continue
                source_parameters(row['points'],native)
                selected.append({**row,'native_points':native,'source_clip_evidence':source.get('source_clip_evidence')})
        segments=selected
    tree=STRtree([_search_domain(q['points'])for q in segments]);out=[]
    for atom_index,atom in enumerate(atoms):
        own={(q['source_path'],q['part'],q['source_segment'])for q in atom['references']}
        originals=[]
        for sid,part,j in own:
            originals.extend(q['points'][j:j+2]for q in index[(sid,part)]if len(q['points'][j:j+2])==2 and q['points'][j]!=q['points'][j+1])
        if not originals:raise ValueError('physical atom has no complete original native reference')
        for hit in tree.query(_search_domain(atom['points'])):
            row=segments[int(hit)];key=row['source_path'],row['part'],row['source_segment']
            if reference_rows is None and key in own:continue
            native=row['native_points'];axis=max(originals+[native],key=lambda ps:math.dist(*ps))
            if not _collinear({'points':axis},{'points':atom['points']})or not _collinear({'points':axis},{'points':native}):continue
            coordinate=max(range(2),key=lambda j:abs(axis[1][j]-axis[0][j]))
            if atom['points'][0][coordinate]==atom['points'][1][coordinate]:coordinate=1-coordinate
            a,b=[_fraction(p[coordinate])for p in atom['points']]
            c,d=[_fraction(p[coordinate])for p in row['points']]
            e,f=[_fraction(p[coordinate])for p in native]
            if a==b or e==f:continue
            # Clamp to the exact UNION of actual original physical source
            # support. An affine endpoint can extend by roundoff; that cannot
            # manufacture a positive native contact. A second genuine parent
            # can still support real ink beyond the first parent's endpoint.
            base_lo=max(min(a,b),min(c,d),min(e,f));base_hi=min(max(a,b),max(c,d),max(e,f))
            spans=[];contacts=[]
            for parent in originals:
                bounds=sorted(_fraction(p[coordinate])for p in parent)
                lo=max(base_lo,bounds[0]);hi=min(base_hi,bounds[1])
                if lo<hi:spans.append((lo,hi))
                elif lo==hi:contacts.append(lo)
            merged=[]
            for lo,hi in sorted(spans):
                if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
                else:merged.append((lo,hi))
            if not merged:
                if contacts and contact_diagnostics is not None:
                    for point in sorted(set(contacts)):
                        contact_diagnostics.append({'physical_atom_index':atom_index,'source_path':key[0],'part':key[1],'source_segment':key[2],
                            'role':'native_endpoint_contact_only','strictly_positive_interval':False,'contact_coordinate_exact':_exact(point),
                            'render':False,'physical_owner':None,'acquires_whole_part':False})
                continue
            for lo,hi in merged:
                atom_ts=sorted(((lo-a)/(b-a),(hi-a)/(b-a)))
                coords=[a+t*(b-a)for t in atom_ts];source_ts=[(v-e)/(f-e)for v in coords]
                points=[[float(_fraction(atom['points'][0][j])+t*(_fraction(atom['points'][1][j])-_fraction(atom['points'][0][j])))for j in(0,1)]for t in atom_ts]
                _,residual=source_parameters(points,native)
                proof={'source_path':key[0],'part':key[1],'source_segment':key[2],
                    'source_parameter_interval':sorted(map(float,source_ts)),
                    'source_parameters_at_output_endpoints':list(map(float,source_ts)),
                    'source_parameter_interval_exact':[_exact(v)for v in sorted(source_ts)],
                    'source_parameters_at_output_endpoints_exact':[_exact(v)for v in source_ts],
                    'maximum_perpendicular_residual':residual}
                if row.get('source_clip_evidence'):proof['native_clip_evidence']=copy.deepcopy(row['source_clip_evidence'])
                out.append({'physical_atom_index':atom_index,'points':points,'atom_points':copy.deepcopy(atom['points']),
                    'references':[proof],'atom_parameter_interval':list(map(float,atom_ts)),
                    'atom_parameter_interval_exact':[_exact(v)for v in atom_ts],
                    'strictly_positive_exact_interval':True,'role':'logical_native_source_alias',
                    'owners':copy.deepcopy(row.get('owners',[])),'input_record_id':row.get('id'),
                    'input_role':row.get('role'),'input_roles':copy.deepcopy(row.get('roles',[])),
                    'input_aliases':copy.deepcopy(row.get('aliases',[])),
                    'parameterization':'exact rational coefficients of existing atom/native-segment endpoints; float t fields are approximations',
                    'floating_atom_t_collapsed':float(atom_ts[0])==float(atom_ts[1]),
                    'render':False,'physical_owner':None,'acquires_whole_part':False,
                    'owned_opening_refs':sorted({q['original_record_id']for q in atom['claims']if not q['legacy']and 'original_record_id'in q})})
    return out

def normalize_source_ink(owned,core,strokes,updated_openings=()):
    updated=set(updated_openings)
    physical_core={**core,'door_lines':[q for q in core.get('door_lines',[])if q.get('opening_id')not in updated],
        'door_assemblies':[q for q in core.get('door_assemblies',[])if q.get('opening_id')not in updated],
        'source_native_swing_display_intervals':{k:v for k,v in core.get('source_native_swing_display_intervals',{}).items()if k not in updated}}
    legacy,physical_metadata=_expanded_physical_inventory(physical_core)
    result=normalize_view(owned,legacy,strokes,supplemental_layer='native_door_review')
    by_id={q['id']:q for q in owned};conflicts=[]
    atoms=result['supplemental']+result['covered_by_legacy']
    for atom in atoms:
        for claim in atom['claims']:
            if claim['legacy']:claim.update(copy.deepcopy(physical_metadata.get(claim.get('input_record_id'),{})))
            else:claim['original_record_id']=by_id[claim['input_record_id']]['opening_id']
        owner=atom['display_owner']
        if owner['legacy']:owner.update(copy.deepcopy(physical_metadata.get(owner.get('input_record_id'),{})))
        else:owner['original_record_id']=by_id[owner['input_record_id']]['opening_id']
        physical=[q for q in atom['claims']if q['legacy']]
        if len(physical)>1:conflicts.append({'points':copy.deepcopy(atom['points']),'legacy_claims':copy.deepcopy(physical)})
    fingerprint=_fingerprint(result)
    contacts=[];aliases=annotate_native_aliases(atoms,strokes,contact_diagnostics=contacts)
    for alias in aliases:atoms[alias['physical_atom_index']].setdefault('logical_native_aliases',[]).append(alias)
    if _fingerprint(result)!=fingerprint:raise AssertionError('logical aliases changed canonical physical atoms')
    result.update(legacy_conflicts=conflicts,unclassified_native_role_alias_rows=aliases,native_source_contacts_reference_only=contacts,
        physical_inventory_contract=inventory_contract(),physical_inventory_rows={k:len(v)for k,v in legacy.items()},
        physical_main_fingerprint_before_annotations=fingerprint,physical_main_fingerprint_after_annotations=_fingerprint(result),
        target_emission_index=_target_emission_index(atoms,by_id))
    result['checks'].update(legacy_conflicts_require_caller_review=bool(conflicts),
        reference_only_aliases_are_not_physical_owners=True,whole_alias_context_exported=False,
        physical_normalization='unmodified canonical cb495d1d kernel + public reviewed8ae normalize_view',
        logical_aliases_never_enter_physical_normalizer=True,logical_positive_intervals_use_exact_rational_metadata=True,
        reviewed_adapter_used_without_local_GEOS_prefilter=True,
        target_coverage_suppresses_only_matching_renderer=True,
        global_supplemental_is_source_atlas_not_target_emission=True,
        target_emissions_reference_one_canonical_native_proof=True,
        target_views_are_not_separate_quantities=True)
    return result
