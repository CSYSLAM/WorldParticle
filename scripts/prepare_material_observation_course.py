"""Certify interior VBD observables and append them as explicitly partial labels.

Whole-state convergence is neither asserted nor required by this schema.
No body or contact-neighborhood target is exported or supervised.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


_DIGESTS={}


def digest(path):
    path=Path(path).resolve();stat=path.stat()
    identity=(str(path),stat.st_ino,stat.st_size,stat.st_mtime_ns)
    if identity not in _DIGESTS:
        with path.open('rb') as f:value=hashlib.file_digest(f,'sha256').hexdigest()
        current=path.stat()
        if (current.st_ino,current.st_size,current.st_mtime_ns)!=identity[1:]:
            raise ValueError('Reference changed during hashing: '+str(path))
        _DIGESTS[identity]=value
    return _DIGESTS[identity]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('lower','higher','base-manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--source-id',default='own_held_material_observations')
    p.add_argument('--training-reference',type=Path,
                   help='Declare a new training-material augmentation through an audited complete pure-VBD reference')
    p.add_argument('--training-reference-audit',type=Path)
    p.add_argument('--refinement-pairs',type=Path,
                   help='Explicit per-query higher-accuracy label pairs; every original query and tolerance must still pass')
    p.add_argument('--expected-queries',type=int,required=True)
    p.add_argument('--admit-certified-subset',action='store_true',
                   help='Audit every requested input; export only individually converged observations and explicitly retain all rejected input identities')
    a=p.parse_args();sys.modules['warp']=sys.modules['newton']=None
    if bool(a.training_reference)!=bool(a.training_reference_audit):
        p.error('A new training-material declaration requires both its reference and independent audit')
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,device_values
    from wp_vbd.contact_correction_cache import restore,supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as D
    from wp_vbd.free_material_observations import SCHEMA,SCOPE,convergence
    from wp_vbd.franka_cloth_corner_scene import recorded_build_options
    from audit_surface_teacher_convergence import same_input,query_key
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False)
    lower=torch.load(a.lower,map_location='cpu',weights_only=True,mmap=True)
    higher=torch.load(a.higher,map_location='cpu',weights_only=True,mmap=True)
    base=json.loads(a.base_manifest.read_text())
    if base['status']!='COMPLETE':raise ValueError('Complete existing Native/replay course required')
    for data in (lower,higher):
        if (data['schema']!='own_input_native_endpoint_v43' or data.get('training_prohibited')
                or not data['valid_for_training'] or any(not r['valid'] for r in data['endpoint_audits'])):
            raise ValueError('Unprohibited, geometrically valid independent VBD observations required')
    for field in ('parent_checkpoint_sha256','run','reference_pose_contract','reference_numerical_adaptation','reference_refinement'):
        same_input(lower[field],higher[field],field)
    if lower['native_iterations']>=higher['native_iterations']:
        raise ValueError('An independent higher-iteration observation is required')
    run=json.loads(Path(higher['run']).read_text())
    if run['status']!='COMPLETE' or any(run['forbidden_solver_calls'].values()):
        raise ValueError('Inputs must come from completed autonomous model inference')
    material=recorded_build_options(run)
    # New augmentation materials are allowed, but the reserved validation
    # material parameters remain excluded even if asset/friction varies.
    reserved=[]
    original=json.loads((ROOT/'outputs/cloth_v46/course/manifest.json').read_text())
    for item in original['items']:
        if item['case']=='cloth' and item['split']!='training':
            reserved.append(json.loads((ROOT/item['reference']/'run.json').read_text()))
    reserved.extend(json.loads((Path(s['reference'])/'run.json').read_text()) for s in base['sources']
                    if s['group']=='grasp' and s.get('reference') and s.get('split')=='development')
    fields=('membrane_stiffness','bending_stiffness','membrane_damping','bending_damping')
    if any(all(run['physical_parameters'][key]==candidate['physical_parameters'][key] for key in fields)
           for candidate in reserved):
        raise ValueError('Reserved validation material parameters cannot become training observations')
    references={s['reference'] for s in base['sources'] if s['group']=='grasp' and s.get('reference')}
    matched=[]
    for reference in references:
        candidate=json.loads((Path(reference)/'run.json').read_text())
        if recorded_build_options(candidate)==material:
            splits={s.get('split') for s in base['sources'] if s.get('reference')==reference}
            matched.extend(splits)
    declaration=None
    if not matched and a.training_reference:
        reference=a.training_reference.resolve();reference_run=json.loads((reference/'run.json').read_text())
        audit=json.loads(a.training_reference_audit.read_text())
        if (reference_run['mode']!='continuous_pure_vbd_teacher' or reference_run['status']!='COMPLETE'
                or not reference_run['endpoint_audit']['valid'] or reference_run.get('nn_backbone_calls',-1)!=0
                or reference_run.get('native_dynamics_calls',0)<=0 or recorded_build_options(reference_run)!=material):
            raise ValueError('New training material requires a matched, complete, independent pure-VBD reference')
        if (audit['status']!='PASS' or audit.get('recording_backend')!='pure_vbd_reference'
                or Path(audit['recording']).resolve()!=reference
                or audit['trajectory_sha256']!=digest(reference/'trajectory.npz')):
            raise ValueError('New training reference audit does not certify its immutable trajectory')
        declaration=dict(reference=str(reference),split='training',native_run_sha256=digest(reference/'run.json'),
            audit=str(a.training_reference_audit.resolve()),audit_sha256=digest(a.training_reference_audit),
            trajectory_sha256=audit['trajectory_sha256'],reserved_validation_materials_excluded=True)
        matched=['training']
    if not matched or any(s!='training' for s in matched):
        raise ValueError('Observed material/asset must match audited training references, never held-out materials')
    parent=Path(higher['parent_checkpoint'])
    if digest(parent)!=higher['parent_checkpoint_sha256']:raise ValueError('Observed input parent changed')
    saved=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
    frozen=torch.load(base['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    for name,value in frozen['model'].items():
        if not name.startswith(('direct_response.surface_additive.','direct_response.surface_position.',
                                'direct_response.surface_velocity.')) and not torch.equal(value,saved['model'][name]):
            raise ValueError('Frozen input representation differs: '+name)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False);model.load_state_dict(saved['model'])
    def forbid(*args,**kw):raise AssertionError('No spatial encoder or Native dynamics in observation certification')
    model.protected_response.hierarchy.forward=forbid
    by_key={query_key(s):s for s in lower['samples']}
    keys=[query_key(s) for s in higher['samples']]
    if len(keys)!=a.expected_queries or len(set(keys))!=len(keys) or set(keys)!=set(by_key):
        raise ValueError('Certify the full exact requested query set; do not drop inconvenient observations')
    overrides={};refinement_evidence=[]
    if a.refinement_pairs:
        files={str(a.lower.resolve()):lower,str(a.higher.resolve()):higher}
        for entry in json.loads(a.refinement_pairs.read_text())['pairs']:
            key=tuple(entry['query_key'])
            if key not in keys or key in overrides:raise ValueError('A refinement must name one unique original query')
            pair=[]
            for role in ('lower','higher'):
                path=Path(entry[role]).resolve()
                if str(path) not in files:files[str(path)]=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                data=files[str(path)]
                if not data['valid_for_training'] or any(not r['valid'] for r in data['endpoint_audits']):
                    raise ValueError('Refined observations require valid independent Native endpoints')
                for field in ('parent_checkpoint_sha256','run','reference_pose_contract','reference_numerical_adaptation'):
                    same_input(data[field],higher[field],field)
                if (not isinstance(data['reference_refinement'],int)
                        or data['reference_refinement']<higher['reference_refinement']):
                    raise ValueError('Refined observations cannot use a coarser offline time step')
                matches=[sample for sample in data['samples'] if query_key(sample)==key]
                if len(matches)!=1:raise ValueError('Refined pair does not contain its exact original query')
                pair.append((data,matches[0],path))
            if pair[0][0]['native_iterations']>=pair[1][0]['native_iterations']:
                raise ValueError('Refined observations need an independent higher iteration count')
            same_input(pair[0][0]['reference_refinement'],pair[1][0]['reference_refinement'],'reference_refinement')
            overrides[key]=pair
            refinement_evidence.append(dict(query_key=list(key),lower=str(pair[0][2]),higher=str(pair[1][2]),
                lower_sha256=digest(pair[0][2]),higher_sha256=digest(pair[1][2]),
                lower_iterations=pair[0][0]['native_iterations'],higher_iterations=pair[1][0]['native_iterations'],
                lower_device=pair[0][0]['reference_device'],higher_device=pair[1][0]['reference_device'],
                offline_microsteps=pair[0][0]['reference_refinement']))
    samples=[];records=[];rows=[];parity=[]
    with torch.no_grad():
        for index,right in enumerate(higher['samples']):
            left=by_key[query_key(right)]
            original_left,original_right=left,right
            key=query_key(right)
            if key in overrides:
                pair=overrides[key];left,right=pair[0][1],pair[1][1]
                for previous,current in ((original_left,left),(original_right,right)):
                    for field in ('dt','start','seed','scene'):same_input(previous['frame'][field],current['frame'][field],field)
                    for field in ('native_joint_target','contact_packet','history','spatial_latent'):
                        same_input(previous[field],current[field],field)
            for field in ('dt','start','seed','scene'):same_input(left['frame'][field],right['frame'][field],field)
            for field in ('native_joint_target','contact_packet','history','spatial_latent'):
                same_input(left[field],right[field],field)
            frame=right['frame'];h=frame['dt'];hi=frame['target']
            batch,ids,row=convergence(left,right)
            row.update(query_key=list(key),source_index=index,
                lower_iterations=left['frame']['provenance']['native_iterations'],
                higher_iterations=right['frame']['provenance']['native_iterations'],
                offline_microsteps=right['frame']['provenance']['native_refinement'])
            rows.append(row)
            if max(row['velocity_ratio'],row['motion_ratio'])>1:continue
            sample={key:right[key] for key in ('key','frame','history','spatial_latent','contact_packet','native_joint_target','context_frames')}
            sample['frame']=dict(frame,target=frame['seed'],provenance=dict(frame['provenance'],
                label_kind='CERTIFIED_NATIVE_INTERIOR_MATERIAL_OBSERVATIONS',
                target_state_role='seed_placeholder_for_forward_packing_not_supervision'))
            sample['frame']['provenance'].pop('endpoint_audit',None)
            sample['material_observations']=dict(ids=ids.clone(),position=hi['x'][:,ids].clone(),velocity=hi['v'][:,ids].clone())
            final,_=model.direct_response.temporal(right['spatial_latent'],batch.features,batch.start,h,
                device_values(right['history'],'cpu'))
            if index in (0,len(keys)//2,len(keys)-1):
                before=supervised_loss(model,right,final_latent=final,proposal_only=True)['proposal']
                after=supervised_loss(model,sample,final_latent=final,proposal_only=True)['proposal']
                if not all(torch.equal(getattr(before,k),getattr(after,k)) for k in ('x','q','v','omega')):
                    raise ValueError('A target value leaked into the production input forward')
                parity.append(dict(query=index,target_placeholder_forward_exact=True))
            samples.append(sample);records.append(dict(locator=dict(sample_index=len(samples)-1),split='training',final_latent=final.clone()))
    failures=[row for row in rows if max(row['velocity_ratio'],row['motion_ratio'])>1]
    if failures:
        failed=dict(status=('INCOMPLETE_REQUESTED_SET_CERTIFIED_SUBSET_REQUESTED' if a.admit_certified_subset
                            else 'FAIL_MATERIAL_OBSERVATIONS_NO_DATA_EXPORTED'),requested_queries=len(keys),
            failed_queries=len(failures),failures=failures,rows=rows,refinement_evidence=refinement_evidence,
            tolerance=dict(absolute_speed_m_s=.001,relative=.05),contact_exclusion_rings=3,candidate_margin_m=.004,
            lower=str(a.lower.resolve()),higher=str(a.higher.resolve()))
        (a.output/'observation_failure_audit.json').write_text(json.dumps(failed,indent=2)+'\n')
        print(json.dumps({k:v for k,v in failed.items() if k not in ('rows','failures')},indent=2))
        if not a.admit_certified_subset:raise SystemExit(1)
        if not samples:raise ValueError('No independently certified material observations to admit')
    accepted=[row for row in rows if max(row['velocity_ratio'],row['motion_ratio'])<=1]
    audit=dict(status='PASS_MATERIAL_OBSERVATIONS_ONLY',scope=SCOPE,whole_state_certified=False,
        queries=len(samples),requested_queries=len(keys),full_requested_set_certified=not failures,
        rejected_observations=failures,maximum_velocity_ratio=max(r['velocity_ratio'] for r in accepted),
        maximum_motion_ratio=max(r['motion_ratio'] for r in accepted),rows=accepted,
        tolerance=dict(absolute_speed_m_s=.001,relative=.05),contact_exclusion_rings=3,candidate_margin_m=.004,
        lower=dict(path=str(a.lower.resolve()),sha256=digest(a.lower),iterations=lower['native_iterations']),
        higher=dict(path=str(a.higher.resolve()),sha256=digest(a.higher),iterations=higher['native_iterations']),
        input_identity='Exact physical starts, seeds, assets, controls, dt, observed spatial features and committed history',
        input_target_independence=parity,refinement_evidence=refinement_evidence,
        native_calls=0,encoder_calls=0,script_sha256=digest(__file__))
    if declaration:audit['training_material_declaration']=declaration
    audit_path=a.output/'observation_audit.json';audit_path.write_text(json.dumps(audit,indent=2)+'\n')
    path=a.output/'material_observations.pt'
    atomic_save(dict(schema=SCHEMA,valid_for_training=True,whole_state_supervision=False,
        parent_checkpoint=str(parent),parent_checkpoint_sha256=digest(parent),source_run=higher['run'],
        observation_scope=SCOPE,mask_policy='outside_current_actuated_contacts_plus3rings_at4mm_margin',
        audit=str(audit_path.resolve()),audit_sha256=digest(audit_path),samples=samples),path)
    source=dict(path=str(path.resolve()),sha256=digest(path),group='grasp',mode='material_observation',
        source_id=a.source_id,split='training',queries=len(samples),physical_history_policy='actual_autonomous_committed_history_v1',
        whole_state_supervision=False,observation_scope=SCOPE,observation_audit=str(audit_path.resolve()),
        observation_audit_sha256=digest(audit_path),observation_maximum_ratio=max(audit['maximum_velocity_ratio'],audit['maximum_motion_ratio']))
    source.update(requested_queries=len(keys),unresolved_observations=len(failures),
                  full_requested_set_certified=not failures)
    if declaration:
        source.update(reference=declaration['reference'],reference_sha256=declaration['native_run_sha256'],
                      training_material_declaration=declaration)
    encoded_path=a.output/'encoded.pt';atomic_save(dict(source=source,records=records,
        checkpoint_sha256=base['checkpoint_sha256']),encoded_path)
    source.update(encoded_path=str(encoded_path.resolve()),encoded_sha256=digest(encoded_path))
    if any(s['source_id']==source['source_id'] for s in base['sources']):raise ValueError('Duplicate observation source')
    manifest=copy.deepcopy(base);manifest.update(parent_manifest=str(a.base_manifest.resolve()),
        parent_manifest_sha256=digest(a.base_manifest),grasp_physical_history_policy='native_and_observed_material_v4')
    manifest['sources'].append(source);manifest['counts']['grasp/training']+=len(samples)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('rows','input_target_independence')},indent=2))


if __name__=='__main__':main()
