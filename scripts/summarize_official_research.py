"""Consolidate provenance, full rollouts, coverage and unresolved regressions."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(path):return json.loads((ROOT/path).read_text())

def main():
    base=Path('reports/official_demos');suite=read(base/'transport/suite/summary.json');training=read(base/'transport/training.json');execution=read(base/'execution/summary.json')
    legacy=read(base/'legacy_checkpoint_regression/evaluation.json')
    old=np.load(ROOT/'reports/coupling_v3/conditioned/evaluation/development_test_prediction.npz');new=np.load(legacy['results'][0]['prediction_path'])
    differences={key:float(np.max(np.abs(old[key]-new[key]))) for key in ('x','q','v','omega')}
    comparison={'status':'PASS' if max(differences.values())==0 else 'FAIL','existing_checkpoint_sha256':legacy['checkpoint_sha256'],'maximum_difference_from_archived_v4_prediction':differences,'default_coupled_window_checkpoint_changed':False}
    (ROOT/base/'legacy_checkpoint_regression/comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    if comparison['status']!='PASS':raise RuntimeError('The existing checkpoint changed behavior')
    official=[];regressions=[]
    for case in suite['cases']:
        result=case['rollout']
        if case['original_test_final']:
            official.append({'dataset':case['dataset_id'],'substeps':result['completed_substeps'],'physical_seconds':result['physical_seconds'],'original_test_final':case['original_test_final']['status'],'objects':result['objects'],'accepted':result['accepted']})
        if case['dataset_id']=='replay_coupled/9':
            for previous,current in zip(legacy['results'][0]['objects'],result['objects']):
                if current['rmse_over_L']>previous['rmse_over_L']*1.05:
                    regressions.append({'family':current['family'],'v4_rmse_over_L':previous['rmse_over_L'],'new_rmse_over_L':current['rmse_over_L']})
    report={'status':'RESEARCH_PROGRESS_PARTIAL','candidate_count':51,'original_constructor_ready':51,'original_execution_snippets_ready':execution['ready'],'reference_snippet_frames':10,'official_demos_in_shared_training':4,'official_demos_pending_operator_admission':47,'training_stage_updates':max(row['step'] for row in training['history']),'selected_training_stage_update':min(training['history'],key=lambda row:row['validation_score'])['step'],'sampled_training_updates':training['sampled_training_updates'],'training_source_arrays_preserved':training['training_source_static_values_preserved'],'checkpoint_sha256':suite['checkpoint_sha256'],'shared_checkpoint_all_six_rollouts':True,'official_results':official,'old_coupling_regressions':regressions,'old_default_checkpoint_regression_check':comparison,'runtime':read(base/'transport/runtime_benchmark.json'),'all_demo_acceptance':False,'strict_reference_convergence':False,'scope':'Four original default-parameter assets are training cases; original test_final passes do not establish all-demo accuracy, no-penetration for general contact, generalization or real-time speed. Raw frame snippets are not admitted training data.'}
    checkpoint=ROOT/'checkpoints/shared_official_transport_v8/shared_strict.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=report['checkpoint_sha256']:raise RuntimeError('Checkpoint changed since validation')
    (ROOT/base/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key not in ('official_results','runtime','sampled_training_updates')},indent=2))

if __name__=='__main__':main()
