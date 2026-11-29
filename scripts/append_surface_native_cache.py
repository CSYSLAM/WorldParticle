"""Append audited on-policy native pairs using their actual frozen histories.

Only the temporal mixer runs. Spatial features and past tokens were observed
during autonomous collection; upstream identity is verified before reuse.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_convergence(data):
    """Validate the audit identity and exact exported query set, not just a flag."""
    check=data.get('convergence_check')
    if (not check or data.get('training_prohibited',False) or check.get('convergence_scope')!='whole_coupled_state_v2'
            or data.get('diagnostic_only',False) or not data['valid_for_training']
            or check['compared_query_count']!=len(data['samples'])
            or check['refinement']!=data['reference_refinement']
            or check['iterations']!=data['native_iterations']
            or check['maximum_query_tolerance_ratio']>1
            or digest(check['report'])!=check['report_sha256']):
        raise ValueError('A matching independent convergence audit is required')
    convergence=json.loads(Path(check['report']).read_text())
    if convergence.get('convergence_scope')!='whole_coupled_state_v2':
        raise ValueError('Free-region convergence alone cannot certify the coupled state')
    keys={(json.dumps(s['key'],sort_keys=True),float(s['frame']['provenance']['time_start']).hex(),
           float(s['frame']['dt']).hex()) for s in data['samples']}
    if (len(keys)!=len(data['samples']) or keys!={tuple(k) for k in convergence['query_keys']}
            or digest(check['source_path'])!=check['source_sha256']
            or not any(r['path']==check['source_path'] and r['sha256']==check['source_sha256']
                       and r['refinement']==check['refinement'] and r['iterations']==check['iterations']
                       for r in convergence['rows'])
            or not any(r['refinement']==check['refinement'] and r['iterations_after']==check['iterations']
                       and r['within_declared_tolerance'] for r in convergence['fixed_dt_convergence'])):
        raise ValueError('Exported queries or source differ from the convergence audit')
    import torch
    from audit_surface_teacher_convergence import same_input,query_key
    original=torch.load(check['source_path'],map_location='cpu',weights_only=True,mmap=True)
    samples={query_key(s):s for s in original['samples']}
    for sample in data['samples']:
        reference=samples[query_key(sample)]
        for field in ('dt','start','seed','scene','target'):
            same_input(reference['frame'][field],sample['frame'][field],field)
        same_input(reference['native_joint_target'],sample['native_joint_target'],'control')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--native-data', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--require-convergence-check',action='store_true',
                   help='Accept only exact queries exported by an independent paired-iteration convergence audit')
    a = p.parse_args()
    sys.modules['newton'] = sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs, device_values
    from wp_vbd.contact_correction_cache import supervised_loss
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = json.loads(a.manifest.read_text())
    if previous['status'] != 'COMPLETE':
        raise ValueError('Complete original manifest required')
    if digest(previous['checkpoint']) != previous['checkpoint_sha256']:
        raise ValueError('Frozen encoding parent changed')
    frozen = torch.load(previous['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    for key, value in frozen['model'].items():
        # Both are strictly post-encoding readouts. Their changes cannot
        # invalidate an observed frozen spatial/temporal latent.
        if not key.startswith(('direct_response.surface_additive.', 'direct_response.surface_position.', 'direct_response.surface_velocity.')) and not torch.equal(value, saved['model'][key]):
            raise ValueError('Frozen latent upstream differs: '+key)
    model = MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    def forbid(*args, **kwargs):
        raise AssertionError('Spatial encoder forbidden during cache append')
    model.protected_response.hierarchy.forward = forbid
    a.output.mkdir(parents=True, exist_ok=False)
    report = copy.deepcopy(previous)
    report.update(status='RUNNING', parent_manifest=str(a.manifest.resolve()),
        parent_manifest_sha256=digest(a.manifest), added_native_sources=list(previous.get('added_native_sources', [])),
        augmentation_script_sha256=digest(__file__), encoder_calls=0, native_solver_calls=0,
        encoding_method='Observed frozen spatial latent and actual causal history; temporal mixer only')
    def write():
        path = a.output/'manifest.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(path)
    write()
    course = json.loads((ROOT/'outputs/cloth_v46/course/manifest.json').read_text())
    parent_sha = digest(a.checkpoint)
    with torch.no_grad():
        for path in a.native_data:
            data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            if (data['schema'] != 'own_input_native_endpoint_v43' or not data['valid_for_training']
                    or data.get('diagnostic_only',False) or data.get('training_prohibited',False)):
                raise ValueError('Audited independent native endpoints required')
            if a.require_convergence_check or data.get('convergence_check'):
                verify_convergence(data)
            run = json.loads(Path(data['run']).read_text())
            if data['parent_checkpoint_sha256'] != parent_sha or run['checkpoint_sha256'] != parent_sha:
                raise ValueError('Native pairs were collected with another checkpoint')
            if run['status'] != 'COMPLETE' or any(run['forbidden_solver_calls'].values()):
                raise ValueError('Collection must be complete autonomous inference')
            keys = ('membrane_stiffness', 'bending_stiffness', 'membrane_damping',
                    'bending_damping', 'cloth_resolution', 'rest_shape', 'friction')
            matches = []
            for row in course['items']:
                if row['case'] != 'cloth':
                    continue
                material = json.loads((ROOT/row['reference']/'run.json').read_text())['physical_parameters']
                if all(material[key] == run['physical_parameters'][key] for key in keys):
                    matches.append(row)
            if len(matches) != 1 or matches[0]['split'] != 'training':
                raise ValueError('New material must belong to training, never held-out06/07')
            source = dict(path=str(path.resolve()), sha256=digest(path), group='grasp',
                source_id=path.stem, mode='contact', split='training', training_material_id=matches[0]['id'],
                label_role=data.get('label_role','same_step_endpoint' if data['reference_refinement']==1 else 'refined_flow'),
                reference_refinement=data['reference_refinement'],native_iterations=data['native_iterations'])
            if data.get('convergence_check'):source['convergence_check']=data['convergence_check']
            if previous.get('grasp_physical_history_policy') in (
                    'native_endpoint_after_current_encoding_v2','native_and_autonomous_accepted_history_v3'):
                # Each query came from actual autonomous acceptance, not a
                # teacher reset or legacy zero-NN contact-history rollout.
                # Keep this distinct from continuous Native accepted past.
                verify_convergence(data)
                if not all(s.get('history') is not None and s.get('spatial_latent') is not None
                           and s.get('contact_packet') is not None for s in data['samples']):
                    raise ValueError('Actual observed own-state history/features/contact ledger are required')
                source.update(physical_history_policy='actual_autonomous_committed_history_v1',
                    initial_history_policy='exact_own_committed_history_v1',
                    parent_checkpoint_sha256=parent_sha)
                report['grasp_physical_history_policy']='native_and_autonomous_accepted_history_v3'
            if any(s['source_id'] == source['source_id'] for s in report['sources']):
                raise ValueError('Duplicate source identifier')
            records = []
            for index, sample in enumerate(data['samples']):
                frame = sample['frame']
                if frame['provenance']['label_kind'] != 'PURE_NATIVE_VBD_SAME_OWN_START' or not frame['provenance']['endpoint_audit']['valid']:
                    raise ValueError('Unqualified endpoint')
                if any(f['provenance']['time_end'] > frame['provenance']['time_start']+1e-10
                       for f in sample['context_frames']):
                    raise ValueError('Future context')
                batch = pack_graphs([frame], 'cpu')
                latent = sample['spatial_latent']
                history = device_values(sample['history'], 'cpu')
                final, _ = model.direct_response.temporal(latent, batch.features, batch.start, frame['dt'], history)
                records.append(dict(locator=dict(sample_index=index), split='training', final_latent=final.clone()))
            errors = []
            for index in dict.fromkeys((0, len(records)//2)):
                sample = data['samples'][index]
                uncached, _, _ = supervised_loss(model, sample, 'cpu')
                error = float((model.direct_response.last_latent-records[index]['final_latent']).abs().max())
                cached, _, _ = supervised_loss(model, sample, 'cpu', final_latent=records[index]['final_latent'])
                if error > 1e-5 or not torch.allclose(cached, uncached, rtol=1e-5, atol=2e-5):
                    raise ValueError('Observed-history cached route differs: '+str(error))
                errors.append(error)
            destination = a.output/(path.stem+'_encoded.pt')
            torch.save(dict(source=source, records=records, checkpoint_sha256=previous['checkpoint_sha256'],
                collection_checkpoint_sha256=parent_sha), destination)
            report['sources'].append(dict(**source, encoded_path=str(destination.resolve()),
                encoded_sha256=digest(destination), queries=len(records)))
            report['counts']['grasp/training'] += len(records)
            audit = dict(source_id=source['source_id'], queries=len(records),
                material_id=matches[0]['id'], rejected_endpoints=data['rejected_endpoints'],
                cached_route_latent_max_abs=max(errors), validation_queries_added=0)
            report['added_native_sources'].append(audit)
            write(); print(json.dumps(audit), flush=True)
    report['status'] = 'COMPLETE'
    write()


if __name__ == '__main__':
    main()
