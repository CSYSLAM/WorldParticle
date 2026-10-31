"""Collect bounded evidence without turning execution success into acceptance."""
import hashlib
import json
from pathlib import Path
import numpy as np
from summarize_protected_stage import pair
ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'reports/shared_inverse_v18'

def read(path):
    p=Path(path);return json.loads(p.read_text()) if p.exists() else None

def main():
    result={'status':'PARTIAL_ARCHITECTURE_RESEARCH','architecture':'shared_inverse_v18','active_neural_parameters':8163,
        'stored_legacy_parameters_unused':109332,'active_official_training_demo_count':1,'historical_original_demo_training_count':10,
        'all_51_demo_acceptance':False,'default_promoted':False,'design':'docs/architecture_v3_protected.md',
        'scope':'Shared learned shapes with projected physical inverse scaling; sequential architecture iteration, not equal cumulative training budget versus v17.'}
    for name in ('initialization','operator_verification','runtime_initial','legacy_regression','candidate','runtime_trained','mixed_live'):
        r=read(DIRECTORY/f'{name}.json')
        if r:result[name]=r
    result['expressivity_counterexample']=read(DIRECTORY/'expressivity_counterexample.json')
    result['vector_port_component_probe']=read(DIRECTORY/'vector_port_probe.json')
    result['architecture_readiness']='REQUIRES_VECTOR_PORT_CAPACITY_AND_PER_SCENARIO_REGRESSION_CONTROL'
    training=read(DIRECTORY/'training.json')
    if training:
        result['training']={k:training[k] for k in ('status','completed_updates','selected_checkpoint_step','best_validation_score','seconds','trainable_parameters','training_graph_count','shared_gradient_storage_verified','sampled_training_updates')}
        result['training'].update(initial_validation_score=training['history'][0]['validation_score'],
            training_source_static_values_preserved=training.get('training_source_static_values_preserved'),frozen_parameters_preserved=training.get('frozen_parameters_preserved'))
        result['selected_validation']=next(h['validation'] for h in training['history'] if h['step']==training['selected_checkpoint_step'])
    native=read(DIRECTORY/'native/summary.json')
    if native:result['native_tasks']=native
    for name in ('mixed','fresh_holdout'):
        values=pair(DIRECTORY/f'{name}_learned/evaluation.json',DIRECTORY/f'{name}_physical/evaluation.json')
        if values:
            learned=read(DIRECTORY/f'{name}_learned/evaluation.json');physical=read(DIRECTORY/f'{name}_physical/evaluation.json')
            assert learned['implementation_sha256']==physical['implementation_sha256']
            assert learned['config_sha256']==physical['config_sha256']
            result[name+'_paired_rollouts']=values
    a=read(DIRECTORY/'native/vbd.example_cable_twist_transfer.json');b=read(DIRECTORY/'curve_physical.json')
    if a and b:
        assert a['checkpoint_sha256']==b['checkpoint_sha256'] and a['implementation_sha256']==b['implementation_sha256']
        reference=read(ROOT/'reports/rod_curvature_v13/transfer_cpu256_final.json')['twist_profiles_radians'];rows=[]
        for name in ('straight','v_kink','semicircle'):
            target=np.asarray(reference[name]);x=np.asarray(a['original_task_metrics']['twist_profiles_radians'][name]);y=np.asarray(b['original_task_metrics']['twist_profiles_radians'][name])
            rows.append({'case':name,'learned_terminal_rms_degrees':float(np.degrees(np.mean((x-target)**2)**.5)),
                'physical_terminal_rms_degrees':float(np.degrees(np.mean((y-target)**2)**.5))})
        result['same_budget_curve']={'learned_test_final':a['test_final'],'physical_test_final':b['test_final'],'cases':rows}
    a=read(DIRECTORY/'native/vbd.example_cable_michell_threshold.json');b=read(DIRECTORY/'michell_physical.json')
    if a and b:
        assert a['checkpoint_sha256']==b['checkpoint_sha256'] and a['implementation_sha256']==b['implementation_sha256']
        result['same_budget_michell']={'learned_test_final':a['test_final'],'physical_test_final':b['test_final'],
            'physical_metrics':b.get('original_task_metrics'),'learned_metrics':a.get('original_task_metrics')}
    result['fresh_test_protocol']=read(ROOT/'configs/protected_v17_holdout.json')
    result['fresh_reference_audit']=read(ROOT/'reports/shared_protected_v17/holdout_refinement.json')
    result['closed_ring_source_refinement']=read(ROOT/'reports/refined_michell_v18/original_audit_refinement.json')
    result['closed_ring_source_shape_audit']=read(ROOT/'reports/refined_michell_v18/shape_refinement.json')
    result['closed_ring_identical_input_audit']=read(ROOT/'reports/refined_michell_v18/same_input_refinement.json')
    result['closed_ring_higher_identical_input_audit']=read(ROOT/'reports/refined_michell_v18/same_input_higher_refinement.json')
    result['closed_ring_extreme_identical_input_audit']=read(ROOT/'reports/refined_michell_v18/same_input_extreme_refinement.json')
    defaults={}
    for name in ('mixed_conditioned_v4','shared_cycle_v10'):
        path=ROOT/'checkpoints'/name/('shared.pt' if name=='mixed_conditioned_v4' else 'shared_strict.pt')
        defaults[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    result['default_checkpoint_sha256']=defaults
    (DIRECTORY/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','active_neural_parameters','active_official_training_demo_count','training') if k in result},indent=2))

if __name__=='__main__':main()
