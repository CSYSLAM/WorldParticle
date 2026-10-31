"""Report the new active architecture separately from historical capabilities."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'reports/shared_protected_v17'


def read(path):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def pair(learned,physical):
    a,b=read(learned),read(physical)
    if not a or not b or not a.get('results') or not b.get('results'):return None
    assert a['learning_enabled'] and not b['learning_enabled']
    assert a['checkpoint_sha256']==b['checkpoint_sha256']
    assert len(a['results'])==len(b['results'])
    result=[]
    for x,y in zip(a['results'],b['results']):
        assert x['dataset']==y['dataset']
        assert len(x['objects'])==len(y['objects'])
        result.append({'dataset':x['dataset'],'learned_accepted':x['accepted'],'physical_accepted':y['accepted'],
            'learned_future_poison_error':x['future_teacher_poison_error'],'physical_future_poison_error':y['future_teacher_poison_error'],
            'objects':[{'name':u['name'],'learned_position_rmse_over_L':u['rmse_over_L'],'physical_position_rmse_over_L':v['rmse_over_L'],
                'learned_angular_rmse_rad':u['angular_rmse'],'physical_angular_rmse_rad':v['angular_rmse']} for u,v in zip(x['objects'],y['objects'])]})
    return result


def main():
    cfg=read(ROOT/'configs/shared_protected_v17.json')
    trained=read(DIRECTORY/'training.json')
    prototype=torch.load(ROOT/'checkpoints/shared_protected_v17/architecture_probe.pt',weights_only=True,map_location='cpu')
    selected_path=ROOT/'checkpoints/shared_protected_v17/shared_strict.pt'
    selected=torch.load(selected_path,weights_only=True,map_location='cpu') if selected_path.exists() else prototype
    old=[k for k in prototype['model'] if not k.startswith('protected_response.')]
    assert all(torch.equal(prototype['model'][k],selected['model'][k]) for k in old)
    result={'status':'PARTIAL_ARCHITECTURE_EXPERIMENT','architecture':'shared_protected_v17','active_network_parameters':7013,
        'stored_legacy_parameters_unused':109332,'legacy_weights_bitwise_preserved':True,
        'historical_original_demo_training_count':10,'active_architecture_original_demo_training_count':1 if trained and trained['completed_updates']>0 else 0,
        'old_neural_training_inherited':False,'all_51_demo_acceptance':False,
        'prototype_checkpoint_sha256':hashlib.sha256((ROOT/'checkpoints/shared_protected_v17/architecture_probe.pt').read_bytes()).hexdigest(),
        'selected_checkpoint_sha256':hashlib.sha256(selected_path.read_bytes()).hexdigest() if selected_path.exists() else None,
        'prototype_checks':['operator_verification.json','runtime_initial_final.json','legacy_regression.json'],
        'design':'docs/architecture_v3_protected.md','scope':'New shared scalar graph/shape/factor network. Do not attribute physical projector improvements to learning or inherit the old ten-demo training count.'}
    if trained:
        result['training']={'status':trained['status'],'completed_updates':trained['completed_updates'],'selected_update':selected['step'],
            'initial_validation_score':trained['history'][0]['validation_score'],'best_validation_score':trained['best_validation_score'],
            'seconds':trained['seconds'],'trainable_parameters':trained['trainable_parameters'],
            'source_static_values_preserved':trained.get('training_source_static_values_preserved'),
            'frozen_parameters_preserved':trained.get('frozen_parameters_preserved')}
        chosen=next((h for h in trained['history'] if h['step']==selected['step']),None)
        if chosen:result['selected_validation']=chosen['validation']
    native=read(DIRECTORY/'native/summary.json')
    if native:result['native_tasks']=native
    physical=read(DIRECTORY/'curve_physical.json')
    learned=read(DIRECTORY/'native/vbd.example_cable_twist_transfer.json')
    if physical and learned:
        assert not physical['learning_enabled'] and learned['learning_enabled']
        assert physical['checkpoint_sha256']==learned['checkpoint_sha256']
        assert physical['implementation_sha256']==learned['implementation_sha256']
        reference=read(ROOT/'reports/rod_curvature_v13/transfer_cpu256_final.json')['twist_profiles_radians']
        rows=[]
        for name in ('straight','v_kink','semicircle'):
            target=np.asarray(reference[name]);a=np.asarray(learned['original_task_metrics']['twist_profiles_radians'][name]);b=np.asarray(physical['original_task_metrics']['twist_profiles_radians'][name])
            rows.append({'case':name,'learned_terminal_profile_rms_degrees':float(np.degrees(np.sqrt(np.mean((a-target)**2)))),
                'physical_terminal_profile_rms_degrees':float(np.degrees(np.sqrt(np.mean((b-target)**2))))})
        result['same_budget_curve_ablation']={'learned_original_check':learned['test_final'],'physical_original_check':physical['test_final'],'cases':rows,
            'scope':'Same new physical projector, metric, controller, K and acceptance. Terminal profiles only; per-case errors retained.'}
    for name in ('mixed','fresh_holdout'):
        values=pair(DIRECTORY/f'{name}_learned/evaluation.json',DIRECTORY/f'{name}_physical/evaluation.json')
        if values:result[name+'_paired_rollouts']=values
    live=read(DIRECTORY/'mixed_live.json')
    if live:result['rendered_mixed_window']=live
    result['fresh_test_protocol']=read(ROOT/'configs/protected_v17_holdout.json')
    (DIRECTORY/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('status','active_network_parameters','active_architecture_original_demo_training_count','training') if key in result},indent=2))


if __name__=='__main__':main()
