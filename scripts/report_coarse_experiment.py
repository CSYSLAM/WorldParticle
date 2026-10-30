"""Assemble evidence and identities for the completed coarse-response study."""

import hashlib
import json
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]


def main():
    directory=ROOT/'reports/mixed_coarse_v2'
    read=lambda path:json.loads(path.read_text())
    branches=read(directory/'additive/branch_ablation.json')['records']
    before=read(directory/'additive/pre_optimization/validation_rollout.json')['records'][0]
    after=read(directory/'additive/validation_rollout.json')['records'][0]
    assert before['objects']==after['objects']
    for key in ('completed_steps','minimum_surface_clearance','minimum_tet_detF','minimum_alpha'):
        assert before[key]==after[key],key
    identity={}
    for name,checkpoint in [('balanced','mixed_coarse_v2'),('additive','mixed_coarse_additive_v2'),('control','mixed_coarse_v2_control')]:
        path=ROOT/f'checkpoints/{checkpoint}/shared.pt';initial=ROOT/f'checkpoints/{checkpoint}/initial.pt'
        selected=torch.load(path,map_location='cpu',weights_only=True)
        init=torch.load(initial,map_location='cpu',weights_only=True)
        keys=[key for key in selected['model'] if key.startswith('coarse_gain.')]
        change=sum(float((selected['model'][key]-init['model'][key]).double().square().sum()) for key in keys)**.5
        report=read(directory/('trained' if name=='balanced' else name)/'training.json')
        identity[name]={'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'selected_update':selected['step'],'parameter_count':sum(v.numel() for v in selected['model'].values()),'coarse_head_update_l2':change,'best_validation_score':report['best_validation_score'],'training_completed':report['status']=='COMPLETED','training_batch_seed':report['config']['training']['batch_seed']}
    baseline_path=ROOT/'checkpoints/mixed_response_v1/shared.pt'
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest()=='86fd52e82a83d3e795e50f3dae8725248c9ef30d9741c2706b2ff338ff4e7f24'
    baseline=torch.load(baseline_path,map_location='cpu',weights_only=True)
    control=torch.load(ROOT/'checkpoints/mixed_coarse_v2_control/shared.pt',map_location='cpu',weights_only=True)
    identity['control']['selected_weights_equal_v1']=all(torch.equal(value,control['model'][key]) for key,value in baseline['model'].items())
    regression=read(directory/'additive/frozen_evaluation.json')
    report={'status':'COARSE_STUDY_EXECUTED','selected_candidate':'additive, 400 additional updates from v1','identities':identity,'baseline_checkpoint_preserved':True,'default_v1_entry_preserved':True,'validation_coarse_output_ablation':branches,'operation_reuse_preserves_all_recorded_validation_outputs':True,'previously_observed_material_regression_status':regression['status'],'material_regression_used_for_checkpoint_selection':False,'K_scan':{},'scope':'One small mixed topology, independent plane contacts. Validation-driven architecture study; previous material cases are regression checks, not a new untouched test. No whole-demo or speedup acceptance.'}
    for k in (1,2,8):report['K_scan'][str(k)]=read(directory/f'additive/K{k}.json')['records'][0]
    paths=[ROOT/f'src/wp_vbd/{name}.py' for name in ('mixed_metric','mixed_coarse','mixed_solver','mixed_physics','mixed_experiment','response_operator','feasibility')]
    paths += [Path(__file__).resolve(),ROOT/'scripts/evaluate_mixed_coarse.py',ROOT/'scripts/verify_mixed_metric.py',ROOT/'scripts/run_live.py',ROOT/'scripts/verify_mixed_runtime.py']
    report['milestone_source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report['timing_exclusions']={'trained/validation_rollout.json':'Measured while the additive training process was still active; do not compare its timing to the idle candidates.'}
    (directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(identity,indent=2))


if __name__=='__main__':main()
