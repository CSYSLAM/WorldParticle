"""Summarize executed evidence without promoting missing demo capabilities."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'reports/shared_hierarchy_v20'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    checkpoint=ROOT/'checkpoints/shared_hierarchy_v20/shared_strict.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu');digest=sha(checkpoint)
    initial=torch.load(ROOT/'checkpoints/shared_hierarchy_v20/architecture_probe.pt',weights_only=True,map_location='cpu')
    training=read(DIRECTORY/'training.json');coverage=read(DIRECTORY/'training_coverage.json')
    assert stored['step']==training['selected_checkpoint_step'] and training['completed_updates']==128
    manifest=read(DIRECTORY/'data_manifest.json')
    assert stored['data_manifest_sha256']==sha(DIRECTORY/'data_manifest.json')
    changed={}
    for prefix in ('protected_response.hierarchy.','protected_response.transport.','protected_response.'):
        names=[name for name in stored['model'] if name.startswith(prefix)]
        changed[prefix]={'tensor_count':len(names),'changed_tensor_count':sum(not torch.equal(stored['model'][name],initial['model'][name]) for name in names)}
    typed_changes={}
    for kind in range(4):
        prefix=f'protected_response.hierarchy.tokenizers.{kind}.'
        names=[name for name in stored['model'] if name.startswith(prefix)]
        typed_changes[str(kind)]=sum(not torch.equal(stored['model'][name],initial['model'][name]) for name in names)
    assert all(torch.equal(value,initial['model'][name]) for name,value in stored['model'].items() if not name.startswith('protected_response.'))
    evidence=[]
    for name in ('integration_cpu','backbone_cpu','backbone_cuda','vector_transport_cpu','vector_transport_cuda','training_graph_verification','runtime_trained','history_runtime_trained','legacy_default_after_trust_fix','window_verification'):
        path=DIRECTORY/(name+'.json')
        if not path.exists():
            evidence.append({'report':name,'present':False});continue
        report=read(path);fingerprints=report.get('implementation_sha256',{})
        checks={file:sha(ROOT/'src/wp_vbd'/file)==value for file,value in fingerprints.items()}
        checkpoint_matches=report.get('checkpoint_sha256')==digest if name in ('runtime_trained','history_runtime_trained') else None
        evidence.append({'report':name,'present':True,'status':report['status'],'source_fingerprints_current':checks,'candidate_checkpoint_matches':checkpoint_matches})
    native=read(DIRECTORY/'native/summary.json');native_rows=[]
    for row in native['cases']:
        path=DIRECTORY/'native'/(row['demo']+'.json');record=read(path)
        assert record['checkpoint_sha256']==digest
        fingerprints={name:sha(ROOT/'src/wp_vbd'/name)==value for name,value in record['implementation_sha256'].items()}
        native_rows.append({**row,'source_fingerprints_current':all(fingerprints.values())})
    live=read(DIRECTORY/'mixed_live.json');assert live['checkpoint_sha256']==digest
    design=ROOT/'docs/plans/WorldParticle_VBD_Replacement_Plan_v4.1.md'
    assert sha(design)==sha(Path('/home/oem/文档/WorldParticle_VBD_Replacement_Plan_v4.1.md'))
    defaults={'checkpoints/mixed_conditioned_v4/shared.pt':'5c618135c1039dfb00d809f2e6642af393a343dbccca1a8e809a2522e7de41bb','checkpoints/shared_cycle_v10/shared_strict.pt':'a939ad81162f9fa8094568beff8166cbbd15e40d78f78266d5ac1d3cbd7bf64c'}
    default_checks={path:sha(ROOT/path)==value for path,value in defaults.items()};assert all(default_checks.values())
    newton=Path('/home/oem/code/engine/newton')
    newton_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=newton,text=True).strip()
    assert newton_sha==stored['config']['newton_sha']
    unchanged=subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=newton).returncode==0
    assert unchanged
    audit_good=all(row['present'] and row['status']=='PASS' and all(row.get('source_fingerprints_current',{}).values()) and row.get('candidate_checkpoint_matches') is not False for row in evidence)
    audit_good=audit_good and all(row['source_fingerprints_current'] for row in native_rows)
    audit={'status':'PASS' if audit_good else 'INCOMPLETE_OR_STALE','checkpoint_sha256':digest,'evidence':evidence,'native_current_source':all(row['source_fingerprints_current'] for row in native_rows),'default_checkpoint_hashes_unchanged':default_checks,'newton_sha':newton_sha,'newton_tracked_source_unchanged':unchanged,'original_design_sha256':sha(design),'scope':'Evidence provenance and declared execution gates only. Failed task quality, source arithmetic bands, incomplete physics and performance remain separate.'}
    (DIRECTORY/'evidence_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    selected=next(row for row in training['history'] if row['step']==stored['step'])
    material=read(DIRECTORY/'material_rows.json')
    prior_runs=[]
    for path in sorted((DIRECTORY/'attempts').glob('*/training.json')):
        prior=read(path)
        prior_runs.append({'report':str(path.relative_to(ROOT)),'completed_updates':prior['completed_updates'],'selected_update':prior['selected_checkpoint_step'],'status':prior['status'],'validation':[{'step':row['step'],'score':row['validation_score'],'eligible':row['validation']['selection']['eligible']} for row in prior['history']]})
    summary={'status':'PRELIMINARY_SHARED_HIERARCHY_EXPERIMENT','architecture':stored['architecture'],'checkpoint_sha256':digest,'completed_optimizer_updates':training['completed_updates'],'selected_optimizer_update':stored['step'],'active_neural_parameters':read(DIRECTORY/'initialization.json')['active_parameters'],'changed_tensors':changed,'train_episode_count':sum(row['split']=='train' for row in manifest['scenes']),'validation_episode_count':sum(row['split']=='validation' for row in manifest['scenes']),'selected_validation_score':selected['validation_score'],'selected_per_object_caps_eligible':selected['validation']['selection']['eligible'],'active_architecture_official_training_count':coverage['actually_sampled_in_shared_training'],'all_vbd_targets':coverage['candidate_count'],'all_51_trained':coverage['all_trained'],'historical_other_architecture_training_count':manifest['historical_original_demo_training_count'],'native_original_task_checks_passed':sum(row.get('test_final')=='PASS' for row in native_rows),'native_original_task_checks_attempted':len(native_rows),'native_cases':native_rows,'teacher_scope':manifest['teacher_admission_scope'],'original_material_arithmetic_status':material['status'],'fresh_holdout_test_executed':False,'mixed_window':{'status':live['status'],'frames':live['frames'],'inference_p50_ms':live['inference_p50_ms'],'simulated_seconds_per_wall_second':live['simulated_seconds_per_wall_second'],'trajectory_files_read':live['trajectory_files_read']},'source_evidence_audit':audit['status'],'default_promoted':False,'all_51_demo_acceptance':False,'physical_realtime_accepted':False,'limitations':['Reserved relation kinds are network interfaces; general joint ALM, dynamic rigid/particle-shape contact, self-contact and external exchange are not complete.','Cloth and free-rigid full-episode refinement failed; only separately qualified same-input two-step queries supervise these types.','Frozen H/directions give limited algebraic response properties, not a convergence theorem for the nonlinear solver.','Carrier transport uses tiled quadratic pair arithmetic. Native task assertions do not prove perceptual similarity or 1x physical realtime.','This warm-started 128-update architecture expansion is not a matched-total-training-budget comparison.']}
    summary.update(trainable_parameters_in_selected_stage=training['trainable_parameters'],prior_development_runs=prior_runs,total_v20_optimizer_updates=training['completed_updates']+sum(row['completed_updates'] for row in prior_runs))
    summary['changed_tokenizer_tensor_counts_by_kind']=typed_changes
    summary['inherited_v19_parameters_bitexact']=all(torch.equal(value,initial['model'][name]) for name,value in stored['model'].items() if not name.startswith(('protected_response.hierarchy.','protected_response.transport.')))
    zero_gradients={}
    for row in training.get('optimization_samples',[]):
        if row['gradient_norm_before_clipping']==0:zero_gradients[row['dataset']]=zero_gradients.get(row['dataset'],0)+1
    summary['zero_task_gradient_update_counts_by_dataset']=zero_gradients
    summary['zero_gradient_scope']='An isolated free rigid can be covered by the complete six-dimensional physical space. Sampling this episode does not establish neural learning of rigid dynamics; kind2 also receives gradients through coupled mixed replay.'
    for name in ('development_prefix','hierarchy_ablation_prefix'):
        path=DIRECTORY/(name+'.json')
        if path.exists():
            record=read(path);assert record['checkpoint_sha256']==digest
            assert all(sha(ROOT/'src/wp_vbd'/file)==value for file,value in record['implementation_sha256'].items())
            summary[name]={'report':str(path.relative_to(ROOT)),'status':record['status'],'results':record['results'],'scope':'Observed 240-substep development prefixes only; not complete authored episodes, no new blind-test success or weight selection. Softbody uses a preliminary qualified full reference; cloth full-refinement failed and its trace is a development comparator only.'}
    for name in ('prefix_ablation_comparison','readout_authority','linear_carrier_probe','component_projection_profile'):
        path=DIRECTORY/(name+'.json')
        if path.exists():summary[name]=read(path)
    (DIRECTORY/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key not in ('native_cases','development_full','hierarchy_ablation')},indent=2))
    assert audit_good,'Fix stale/missing provenance before reporting this candidate'


if __name__=='__main__':main()
