"""Build a full-trajectory grasp course alongside existing VBD replay tasks.

Consume newly created final-feature caches, store each causal latent only
once, and retain the original pure-VBD trajectories as physical references.
Old sparse grasp shards are replaced, never mixed as duplicate targets.
"""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-manifest',type=Path,required=True)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--validation',type=Path)
    p.add_argument('--append-training',action='store_true',help='Retain the existing complete course and add one new full training demonstration; keep its validation split unchanged')
    p.add_argument('--append-continuation',action='store_true',help='Explicitly append a complete audited Native recovery from a training-only own state')
    p.add_argument('--require-native-accepted-history',action='store_true',
                   help='Require causal Native endpoint history after current encoding for every grasp source in the new course')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.append_training==bool(a.validation):
        p.error('Use training+validation to replace the grasp course, or --append-training without --validation')
    if a.append_continuation and not a.append_training:
        p.error('Native continuation is an explicit training-only append')
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    previous=json.loads(a.base_manifest.read_text())
    if previous['status']!='COMPLETE':raise ValueError('Complete existing replay course required')
    if a.require_native_accepted_history and a.append_training and any(
            s.get('physical_history_policy')!='native_endpoint_after_current_encoding_v2'
            for s in previous['sources'] if s['group']=='grasp'):
        raise ValueError('Do not mix legacy zero-NN histories into an accepted-Native grasp course')
    a.output.mkdir(parents=True,exist_ok=False)
    report=copy.deepcopy(previous)
    report.update(status='RUNNING',sources=copy.deepcopy(previous['sources']) if a.append_training else [s for s in previous['sources'] if s['group']!='grasp'],
        parent_manifest=str(a.base_manifest.resolve()),parent_manifest_sha256=digest(a.base_manifest),
        grasp_course='complete_continuous_pure_vbd_v56',append_training=a.append_training,
        grasp_sources_replaced=[] if a.append_training else [s['source_id'] for s in previous['sources'] if s['group']=='grasp'],
        teacher_parity_checks=[],counts={},scope=__doc__)
    teacher_materials=[];models={}
    jobs=[(a.training,'training')]+([] if a.append_training else [(a.validation,'development')])
    for path,split in jobs:
        data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if a.require_native_accepted_history and data.get('physical_history_policy')!='native_endpoint_after_current_encoding_v2':
            raise ValueError('This course requires Native accepted-past contact history')
        if a.require_native_accepted_history and data.get('native_body_observation')!='same_bounded_roundoff_projection_as_input':
            raise ValueError('Teacher bodies must use the same bounded Native observation as input bodies')
        if (not data['valid_for_training'] or data.get('training_prohibited',False)
                or data.get('cache_mode')!='frozen_final_latent'):
            raise ValueError('Unprohibited final-feature Native cache required')
        reference=Path(data['reference']);run=json.loads((reference/'run.json').read_text())
        if a.append_continuation:
            audit=json.loads((reference/'continuation_audit.json').read_text())
            if (run['mode']!='continuous_pure_vbd_continuation' or run['status']!='COMPLETE'
                    or audit['status']!='PASS' or audit['split']!='training'
                    or not audit['exact_own_initial_state_and_control']
                    or not audit['original_rest_reference_unchanged']):
                raise ValueError('The full recovery and its training-only lineage must pass first')
        else:
            audit=json.loads((reference/'task_audit.json').read_text())
            if (run['mode']!='continuous_pure_vbd_teacher' or run['status']!='COMPLETE'
                    or audit['status']!='PASS' or audit['recording_backend']!='pure_vbd_reference'):
                raise ValueError('The entire pure VBD grasp demo must pass its task audit first')
        material=run['physical_parameters']
        material_keys=('membrane_stiffness','bending_stiffness','membrane_damping','bending_damping')
        material_id=tuple(material[k] for k in material_keys)
        teacher_materials.append(material_id)
        if a.append_training:
            validation_references={s['reference'] for s in previous['sources']
                if s['group']=='grasp' and s.get('split')=='development' and s.get('reference')}
            if not validation_references:
                raise ValueError('Append mode requires an existing full Native validation source')
            for old_reference in validation_references:
                old_run=json.loads((Path(old_reference)/'run.json').read_text())
                if material_id==tuple(old_run['physical_parameters'][k] for k in material_keys):
                    raise ValueError('An appended training demo cannot reuse a validation material')
            if any(s.get('reference_sha256')==digest(reference/'trajectory.npz') for s in previous['sources']):
                raise ValueError('This complete Native trajectory is already in the course')
        stride=data.get('query_stride',1)
        indices=[s['frame']['provenance']['native_index'] for s in data['samples']]
        if indices!=list(range(0,run['frames_completed'],stride)) or split=='training' and stride!=1:
            raise ValueError('Training must contain every interval of the full Native trajectory')
        parent=Path(data['parent_checkpoint']);parent_sha=data['parent_checkpoint_sha256']
        if digest(parent)!=parent_sha:raise ValueError('Feature parent changed')
        if parent_sha not in models:
            saved=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
            frozen=torch.load(previous['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
            for name,value in frozen['model'].items():
                if not name.startswith(('direct_response.surface_additive.','direct_response.surface_position.',
                                        'direct_response.surface_velocity.')) and not torch.equal(value,saved['model'][name]):
                    raise ValueError('Frozen encoding or temporal weights differ: '+name)
            model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
            model.load_state_dict(saved['model'],strict=True)
            def forbid(*args,**kwargs):raise AssertionError('Encoder forbidden in course validation')
            model.protected_response.hierarchy.forward=forbid;models[parent_sha]=model
        initial_history=data.get('initial_history',{})
        if initial_history.get('policy')=='exact_own_committed_history_v1':
            import numpy as np
            from native_continuation_history import load_initial_history
            from wp_vbd.temporal_dynamics import KEYS
            with np.load(reference/'trajectory.npz') as tape:arrays={k:tape[k].copy() for k in tape.files}
            history,verified=load_initial_history(initial_history['path'],run,arrays,models[parent_sha].state_dict())
            if verified['sha256']!=initial_history['sha256']:raise ValueError('Committed source history changed after extraction')
            memory={k:history[k].clone() for k in KEYS}
            if data.get('initial_temporal_history') is not None and any(
                    not torch.equal(memory[k],data['initial_temporal_history'][k]) for k in KEYS):
                raise ValueError('Cached initial memory differs from its exact-source history')
            # One immutable past memory suffices for all early Native queries;
            # it is never reconstructed from future teacher observations.
            data['initial_temporal_history']=memory
        records=[]
        for index,sample in enumerate(data['samples']):
            frame=sample['frame']
            if frame['provenance']['label_kind']!='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT':
                raise ValueError('Continuous Native labels required')
            z=sample.pop('final_latent')
            if not bool(torch.isfinite(z).all()) or z.shape[:2]!=frame['start']['x'].shape[:2]:
                raise ValueError('Invalid final causal features')
            records.append(dict(locator=dict(sample_index=index),split=split,final_latent=z))
        checks=[]
        with torch.no_grad():
            for index in sorted({0,len(records)//5,len(records)//2,len(records)-1}):
                value,_,_=supervised_loss(models[parent_sha],data['samples'][index],'cpu',
                                          final_latent=records[index]['final_latent'])
                if not bool(torch.isfinite(value)):raise ValueError('Non-finite actual supervised contact/body response')
                checks.append(dict(query=index,time=data['samples'][index]['frame']['provenance']['time_start'],loss=float(value)))
        destination=a.output/(path.stem+'_encoded.pt')
        data['final_latents_stored_in']=str(destination.resolve())
        atomic_save(data,path)
        source=dict(path=str(path.resolve()),sha256=digest(path),mode='contact',group='grasp',
            source_id='full_native_'+split+('_'+path.stem if a.append_training else ''),split=split,reference=str(reference.resolve()),
            reference_sha256=digest(reference/'trajectory.npz'),teacher_queries=run['frames_completed'],
            retained_queries=len(records),stride=stride,label_role='continuous_refined_flow')
        source['physical_history_policy']=data.get('physical_history_policy','zero_nn_endpoint_v1')
        source['initial_history_policy']=data.get('initial_history',{}).get('policy','reference_window_empty_history_v1')
        if a.append_continuation:
            source.update(own_state_native_recovery=True,
                continuation_audit_sha256=digest(reference/'continuation_audit.json'),
                source_material_id=audit['source_material_id'])
        atomic_save(dict(source=source,records=records,checkpoint_sha256=previous['checkpoint_sha256'],
                         collection_checkpoint_sha256=parent_sha),destination)
        report['sources'].append(dict(**source,encoded_path=str(destination.resolve()),encoded_sha256=digest(destination),queries=len(records)))
        report['teacher_parity_checks'].append(dict(source=source['source_id'],checks=checks,
            native_calls=0,encoder_calls=0,scope='Actual cached contact-loss path is finite; not an autonomous rollout certificate'))
    if not a.append_training and teacher_materials[0]==teacher_materials[1]:raise ValueError('Use distinct training and validation material settings')
    counts=collections.Counter()
    for source in report['sources']:
        encoded=torch.load(source['encoded_path'],map_location='cpu',weights_only=True,mmap=True)
        for record in encoded['records']:counts[source['group']+'/'+record['split']]+=1
    report.update(status='COMPLETE',counts=dict(counts))
    if a.require_native_accepted_history:report['grasp_physical_history_policy']='native_endpoint_after_current_encoding_v2'
    (a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],counts=report['counts'],manifest=str(a.output/'manifest.json')),indent=2))


if __name__=='__main__':main()
