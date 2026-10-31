"""Separate geometry prototypes, reference audits and actual optimizer work."""
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads((ROOT/path).read_text())


def main():
    parent=ROOT/'checkpoints/shared_cycle_v10/shared_strict.pt'
    original=torch.load(parent,weights_only=True,map_location='cpu');variants=[]
    for name,version in (('chain',12),('curvature',13),('precision',14),('flexure',15)):
        checkpoint=ROOT/f'checkpoints/shared_{name}_v{version}/architecture_probe.pt'
        probe=torch.load(checkpoint,weights_only=True,map_location='cpu')
        assert probe['step']==0 and all(torch.equal(value,original['model'][key]) for key,value in probe['model'].items())
        case=read(f'reports/rod_{name}_v{version}/native_transfer_probe.json')
        assert case['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        profiles=case['original_task_metrics']['twist_profiles_radians']
        variants.append({'architecture':probe['architecture'],'checkpoint':str(checkpoint.relative_to(ROOT)),'checkpoint_sha256':case['checkpoint_sha256'],'neural_tensors_equal_trained_parent':True,'optimizer_updates':0,'full_transfer_terminal_check':case['test_final'],'v_kink_pre_radians':abs(profiles['v_kink'][len(profiles['v_kink'])//2-2]),'semicircle_max_second_half_radians':max(abs(v) for v in profiles['semicircle'][len(profiles['semicircle'])//2:]),'simulation_to_wall_ratio':case['simulation_to_wall_ratio']})
    audits=[read(f'reports/refined_transfer_v14/{name}_episode.json') for name in ('train','train_extra','validation','test')]
    assert all(row['within_refinement_limits'] for row in audits)
    result={'status':'PARTIAL_RESEARCH_PROGRESS','variants':variants,'new_neural_parameters':0,'inherited_actual_training_demo_count':10,'new_demo_count':0,'all_51_demo_acceptance':False,'refined_transfer_physical_episodes':4,'reference_iteration_budgets':[128,256],'full_reference_steps_per_episode':3900,'full_dahl_refinement':'reports/rod_chain_v12/dahl_full_refinement.json','independent_linear_audit':'reports/rod_chain_v12/independent_linear_beam.json','unresolved_force_arithmetic':'reports/rod_curvature_v13/curved_force_verification.json','highest_variant_geometry':'reports/rod_flexure_v15/mode_verification.json','scope':'Same trained shared NN, new bounded geometric operators and fixed-h references. Prototype passes do not establish trained-stage, all-demo or physical realtime completion.'}
    for name in ('runtime_final','legacy_replay_verification','native_mapping_probe'):
        path=ROOT/f'reports/rod_flexure_v15/{name}.json'
        if path.exists():result[name]=str(path.relative_to(ROOT))
    training=ROOT/'reports/shared_refined_v16/training.json'
    if training.exists():
        row=json.loads(training.read_text());selected=torch.load(ROOT/'checkpoints/shared_refined_v16/shared.pt',weights_only=True,map_location='cpu')
        result['new_calibration']={'status':row['status'],'completed_optimizer_updates':row['completed_updates'],'validation_selected_stage_update':selected['step'],'best_validation_score':row['best_validation_score'],'trainable_parameters':row['trainable_parameters'],'sampled_training_updates':row['sampled_training_updates'],'training_report':str(training.relative_to(ROOT))}
        result['new_calibration']['initial_validation_score']=row['history'][0]['validation_score']
        strict=ROOT/'checkpoints/shared_refined_v16/shared_strict.pt'
        if strict.exists():result['new_calibration']['checkpoint_sha256']=hashlib.sha256(strict.read_bytes()).hexdigest()
        native=ROOT/'reports/shared_refined_v16/native/summary.json'
        if native.exists():result['trained_native_tasks']=json.loads(native.read_text())
        physical=ROOT/'reports/shared_refined_v16/physical_transfer.json'
        learned=ROOT/'reports/shared_refined_v16/native/vbd.example_cable_twist_transfer.json'
        if physical.exists() and learned.exists():
            baseline=json.loads(physical.read_text());candidate=json.loads(learned.read_text())
            assert baseline['learning_enabled'] is False and baseline['active_neural_parameters']==0
            assert baseline['checkpoint_sha256']==candidate['checkpoint_sha256']
            reference=read('reports/rod_curvature_v13/transfer_cpu256_final.json')['twist_profiles_radians']
            comparisons=[]
            for case in ('straight','v_kink','semicircle'):
                actual=np.asarray(candidate['original_task_metrics']['twist_profiles_radians'][case])
                pure=np.asarray(baseline['original_task_metrics']['twist_profiles_radians'][case])
                target=np.asarray(reference[case])
                comparisons.append({'case':case,'learned_terminal_profile_rms_degrees':float(np.sqrt(np.mean((actual-target)**2))*180/np.pi),'physical_only_terminal_profile_rms_degrees':float(np.sqrt(np.mean((pure-target)**2))*180/np.pi)})
            result['same_budget_learning_ablation']={'comparisons':comparisons,'learned_original_check':candidate['test_final'],'physical_original_check':baseline['test_final'],'scope':'Same trained checkpoint/config/physical budgets and authored controller; only the learning switch differs. Terminal profile comparison is not a full-trajectory or speed benefit certificate.'}
        heldout=ROOT/'reports/shared_refined_v16/heldout_transfer/evaluation.json'
        if heldout.exists():result['heldout_transfer']=json.loads(heldout.read_text())
        live=ROOT/'reports/shared_refined_v16/live_window.json'
        if live.exists():result['rendered_window']=json.loads(live.read_text())
    else:result['new_calibration']={'status':'NOT_STARTED','completed_optimizer_updates':0}
    output=ROOT/'reports/rod_flexure_v15/summary.json';output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('variants',)},indent=2))


if __name__=='__main__':main()
