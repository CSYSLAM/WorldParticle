"""Summarize operator experiments without counting them as optimizer updates."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(path.read_text())


def main():
    directory=ROOT/'reports/rod_boundary_v11';checkpoint=ROOT/'checkpoints/shared_boundary_v11/material_velocity_probe.pt'
    parent=ROOT/'checkpoints/shared_cycle_v10/shared_strict.pt'
    probe=torch.load(checkpoint,weights_only=True,map_location='cpu');trained=torch.load(parent,weights_only=True,map_location='cpu')
    assert probe['step']==0 and all(torch.equal(value,trained['model'][key]) for key,value in probe['model'].items())
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    runtime=read(directory/'velocity_runtime.json');assert runtime['checkpoint_sha256']==digest and runtime['status']=='PASS'
    cases=[]
    for name in ('mapping','transfer','dahl'):
        case=read(directory/f'native_velocity_{name}.json');assert case['checkpoint_sha256']==digest and case['failure'] is None
        cases.append({key:case[key] for key in ('demo','frames','physical_substeps','physical_seconds','test_final','simulation_to_wall_ratio','full_vbd_calls','trajectory_files_read')})
    mapping=read(directory/'native_velocity_mapping.json')['original_task_metrics']['twists_radians']
    error=float(np.sqrt(np.mean((np.array(mapping)-np.linspace(0,np.pi/2,len(mapping)))**2))*180/np.pi)
    live=read(directory/'live_window.json');assert live['checkpoint_sha256']==digest and live['failure'] is None
    comparison=read(directory/'dahl_full_comparison/comparison.json')
    assert comparison['checkpoint_sha256']==digest
    assert read(directory/'mode_verification.json')['status']=='PASS'
    result={'status':'OPERATOR_PROTOTYPE_PARTIAL','architecture':runtime['architecture'],'checkpoint_sha256':digest,'parent_trained_checkpoint_sha256':hashlib.sha256(parent.read_bytes()).hexdigest(),'network_tensors_bitwise_unchanged':True,'operator_stage_optimizer_updates':0,'parent_selected_stage_update':trained['step'],'parent_training_report':'reports/rod_cycle_v10/training.json','inherited_actual_training_demo_count':10,'learned_parameters':sum(value.numel() for value in probe['model'].values()),'new_neural_parameters':0,'largest_twist_system':3,'largest_remaining_beam_system':5,'six_case_runtime_verification':runtime['status'],'mode_verification':'PASS','native_tasks':cases,'mapping_profile_rms_degrees':error,'dahl_full_refined_comparison':comparison,'source_budget_evidence':'reports/rod_boundary_v11/dahl_reference_budget.json','rendered_window':'reports/rod_boundary_v11/live_window.png','all_51_demo_acceptance':False,'scope':'Three full open-rod tasks plus short six-case runtime/gradient checks. Unchanged NN weights come from an actually trained parent; these operator experiments are not a newly optimized checkpoint or full v11 six-case quality acceptance.'}
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({key:result[key] for key in ('status','checkpoint_sha256','network_tensors_bitwise_unchanged','operator_stage_optimizer_updates','mapping_profile_rms_degrees')},indent=2))


if __name__=='__main__':main()
