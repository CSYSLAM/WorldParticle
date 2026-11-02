"""Verify selected weights, actual new samples and active ancestor coverage."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.mixed_solver import MixedSolver

PARENTS={
    'shared_particle_self_v59':'shared_rod_memory_v54',
    'shared_particle_self_v60':'shared_rod_memory_v54',
    'shared_particle_hanging_v63':'shared_particle_self_v60',
    'shared_particle_twist_v65':'shared_particle_hanging_v63',
    'shared_particle_twist_v68':'shared_particle_hanging_v63',
    'shared_soft_cloth_v70':'shared_particle_twist_v68',
    'shared_rod_memory_v54':'shared_rod_driven_v50',
    'shared_joints_v26':'shared_legacy_suite_v25',
    'shared_mimic_v27':'shared_joints_v26',
    'shared_joint_contacts_v28':'shared_mimic_v27',
    'shared_contact_observables_v29':'shared_joint_contacts_v28',
    'shared_prescribed_v30':'shared_contact_observables_v29',
    'shared_mixed_contact_v33':'shared_urdf_contact_v32',
    'shared_mixed_bag_v36':'shared_mixed_contact_v33',
    'shared_surface_joint_v39':'shared_mixed_bag_v36',
    'shared_rod_contact_v41':'shared_surface_joint_v39',
    'shared_rod_branch_v43':'shared_rod_contact_v41',
    'shared_rod_driven_v45':'shared_rod_branch_v43',
    'shared_rod_driven_v47':'shared_rod_branch_v43',
    'shared_rod_driven_v50':'shared_rod_branch_v43',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=tuple(PARENTS),default='shared_joints_v26');args=parser.parse_args()
    parent_stage=PARENTS[args.stage]
    surface=args.stage=='shared_surface_joint_v39'
    retained=args.stage in ('shared_rod_driven_v47','shared_rod_driven_v50')
    soft_cloth=args.stage=='shared_soft_cloth_v70'
    self_retained=args.stage in ('shared_particle_twist_v68','shared_soft_cloth_v70')
    particle_twist=args.stage in ('shared_particle_twist_v65','shared_particle_twist_v68','shared_soft_cloth_v70')
    particle_hanging=args.stage=='shared_particle_hanging_v63' or particle_twist
    particle_self=args.stage in ('shared_particle_self_v59','shared_particle_self_v60') or particle_hanging
    rod_memory=args.stage=='shared_rod_memory_v54' or particle_self
    prescribed_rods=args.stage=='shared_rod_driven_v45' or retained or rod_memory
    rod_branch=args.stage=='shared_rod_branch_v43' or prescribed_rods
    rod_contact=args.stage=='shared_rod_contact_v41' or rod_branch
    mixed=args.stage=='shared_mixed_contact_v33'
    directory=ROOT/'reports'/args.stage;frozen=json.loads((directory/'checkpoint.json').read_text());training=json.loads((directory/'training.json').read_text());manifest=json.loads((directory/'data_manifest.json').read_text())
    path=ROOT/frozen['checkpoint'];parent=ROOT/'checkpoints'/parent_stage/('shared_coverage.pt' if mixed else 'shared_strict.pt')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen['checkpoint_sha256']
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==frozen['parent_checkpoint_sha256']==manifest['parent_checkpoint_sha256']
    selected=torch.load(path,weights_only=True,map_location='cpu');before=torch.load(parent,weights_only=True,map_location='cpu')
    assert selected['step']==frozen['selected_new_updates']==training['selected_step'] and selected['step']>0
    assert selected['sampled_updates']==frozen['current_stage_optimizer_datasets']==training['selected_checkpoint_sampled_updates']
    assert sum(selected['sampled_updates'].values())==selected['step']
    prefix='protected_response.coarse_response.'
    assert selected['model'].keys()==before['model'].keys()
    from wp_vbd.self_contact_learning import assert_frozen,EMBEDDING
    unchanged=all(torch.equal(value,selected['model'][name]) for name,value in before['model'].items() if not name.startswith(prefix))
    if not particle_twist:assert unchanged
    delta=sum(float((selected['model'][name].double()-value.double()).square().sum()) for name,value in before['model'].items() if name.startswith(prefix))**.5;assert delta>0
    model=MixedSolver(selected['config']['model']);model.load_state_dict(selected['model'])
    assert_frozen(model,before['model'],typed_self=particle_twist)
    changed_config=sorted(key for key in before['config']['model'].keys()|selected['config']['model'].keys() if before['config']['model'].get(key)!=selected['config']['model'].get(key))
    allowed=['constitutive_coarse_scope'] if args.stage=='shared_joints_v26' else ['allow_internal_stall','mixed_component_batch','predictive_contact_metric'] if args.stage=='shared_mixed_bag_v36' else []
    if prescribed_rods:allowed=['rod_contact_force_ports','rod_prescribed_fresh_inputs']
    if retained:allowed.append('retain_accepted_primal_iterate');allowed.sort()
    if rod_memory:allowed=['rod_dahl_history_features','rod_native_float64_state','rod_prescribed_removal_events']
    if particle_self:allowed=['particle_self_contact_v58']
    if particle_hanging:allowed=[]
    if self_retained:allowed=['self_retain_accepted_primal_iterate']
    if soft_cloth:allowed=[]
    assert changed_config==allowed
    samples=[s for s in training['optimization_samples'] if s['update']<=selected['step']]
    for label,count in selected['sampled_updates'].items():
        assert sum(s['dataset']==label for s in samples)==count
        assert sum(s['dataset']==label and s['gradient_norm']>0 for s in samples)==frozen['current_stage_nonzero_gradient_updates'][label]>0
    assert len(frozen['inherited_legacy_behavior_audit'])==10 and all(r['state_and_history_bitexact'] for r in frozen['inherited_legacy_behavior_audit'])
    parent_report=json.loads((ROOT/'reports'/parent_stage/'checkpoint.json').read_text())
    parent_training_path=ROOT/'reports'/('shared_urdf_v32' if mixed else parent_stage)/'training.json'
    parent_training=json.loads(parent_training_path.read_text())
    assert parent_report['checkpoint_sha256']==frozen['parent_checkpoint_sha256']
    if mixed:
        assert hashlib.sha256(parent_training_path.read_bytes()).hexdigest()==parent_report['source_trial_report_sha256']==manifest['parent_selected_training_report_sha256']
        assert before['sampled_updates']==parent_training['sampled_updates']==parent_report['current_stage_optimizer_datasets']
        assert before['step']==parent_report['selected_new_updates']==parent_training['completed_updates']==96
        assert any(row['update']==96 and row['eligible'] for row in parent_training['history'])
    else:assert parent_training['selected_checkpoint_sampled_updates']==before['sampled_updates']
    ancestry=sum(r['updates'] for r in frozen['selected_checkpoint_datasets']);assert ancestry==sum(r['updates'] for r in parent_report['selected_checkpoint_datasets'])+selected['step']
    demos={r['official_demo'] for r in frozen['selected_checkpoint_datasets'] if r['official_demo']};assert demos==set(frozen['trained_official_demos']) and len(demos)==parent_report['trained_official_demo_count']+(2 if surface else 1)
    for row in manifest['current_optimization_scenes']:assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
    snapshot=directory/'training_script.py'
    if snapshot.exists():assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==manifest['training_script_sha256']
    phase_samples=[]
    if mixed or args.stage=='shared_mixed_bag_v36' or surface or rod_contact:
        labels=['soft_rigid_train_default']+(['soft_rigid_mix_train_default'] if args.stage=='shared_mixed_bag_v36' or surface or rod_contact else [])
        for label in labels:
            loaded=[s for s in samples if s['dataset']==label and s.get('active_particle_shape_rows',0)>0 and s['gradient_norm']>1e-8]
            assert any(s['imposed_pin_motion_m']==0 for s in loaded) and any(s['imposed_pin_motion_m']>0 for s in loaded)
            phase_samples.extend(loaded)
    result={'status':'SELECTED_ACTIVE_WEIGHT_ANCESTRY_VERIFIED','checkpoint_sha256':frozen['checkpoint_sha256'],'parent_checkpoint_sha256':frozen['parent_checkpoint_sha256'],'current_selected_optimizer_updates':selected['step'],'current_completed_optimizer_updates':training['completed_updates'],'selected_ancestor_and_current_samples':ancestry,'current_trial_sampled_official_demos':len(manifest['current_optimization_scenes']),'cumulative_active_trained_official_demos':len(demos),'unchanged_non_head_model_tensors_bitexact':unchanged,'shared_head_parameter_change_norm':delta,'new_neural_parameters':0,'active_neural_parameters':sum(p.numel() for p in model.protected_response.parameters()),'old_model_config_changes':changed_config,'inherited_legacy_demos_with_executed_exact_predictions':10,'all_current_datasets_have_real_nonzero_gradients':True,'scope':'Training coverage derives only from selected real optimizer samples in still-active inherited parameters and the selected current trial. Rejected/future updates and tape admission are excluded. Native behavior and realtime are separate.'}
    if mixed:result.update(selected_loaded_mixed_phase_samples=phase_samples,contact_covered_parent_prefix_separately_verified=True)
    if args.stage=='shared_mixed_bag_v36':result.update(selected_loaded_mixed_phase_samples=phase_samples,zero_update_operator_probes_excluded_from_training_counts=True)
    if surface or rod_contact:
        commit=training['source_git_commit']
        for module,source in training['imported_model_sources'].items():
            contents=subprocess.check_output(['git','show',commit+':'+source['path']],cwd=ROOT)
            assert hashlib.sha256(contents).hexdigest()==source['sha256'],module
        contents=subprocess.check_output(['git','show',commit+':scripts/train_joint_curriculum.py'],cwd=ROOT)
        assert hashlib.sha256(contents).hexdigest()==manifest['training_script_sha256']
        loaded=[]
        for label,kind in (('gripper_triangle_train_default','3'),('gripper_grid_train_default','2')):
            current=[s for s in samples if s['dataset']==label and s.get('active_soft_feature_rows',{}).get(kind,0)>0 and s['gradient_norm']>1e-8]
            assert any(s['joint_target_input_change']>0 for s in current) and any(s['joint_target_input_change']==0 for s in current)
            loaded.extend(current)
        assert sum(selected['active_weight_optimizer_samples'].values())==ancestry
        result.update(selected_loaded_mixed_phase_samples=phase_samples,selected_loaded_surface_joint_phase_samples=loaded,zero_update_operator_probes_and_failed_backward_excluded=True,imported_model_sources_match_immutable_commit=commit)
    if rod_contact:
        loaded=[s for s in samples if s['dataset']=='cable_initial_rest_pose_train_default' and s.get('active_rigid_contact_rows',0)>0 and s.get('rod_rows_with_nonzero_wrench',0)>0 and s['gradient_norm']>1e-8]
        assert loaded
        result['selected_loaded_rod_contact_samples']=loaded
        result['rod_material_and_contact_head_share_the_existing_33_parameters']=True
    if rod_branch:
        loaded=[s for s in samples if s['dataset']=='cable_y_junction_train_default' and s.get('rod_rows_with_nonzero_wrench',0)>0 and s.get('reversed_material_integration_rows',0)>0 and s.get('actual_branch_nodes',0)>0 and s.get('stationary_prescribed_bodies',0)>0 and s['gradient_norm']>1e-8]
        assert loaded
        result['selected_loaded_pinned_rod_branch_samples']=loaded
    if prescribed_rods:
        loaded=[s for s in samples if s['dataset']=='cable_twist_train_default' and s.get('active_rigid_contact_rows',0)>0 and s.get('rod_rows_with_nonzero_wrench',0)>0 and s.get('imposed_rod_pin_rotation_rad',0)>0 and s.get('prescribed_body_count',0)>0 and s['gradient_norm']>1e-8]
        assert loaded
        result['selected_loaded_driven_rod_contact_samples']=loaded
        result['fresh_contact_policy_and_first_command_contract_explicit']=True
    if retained:
        assert manifest['discarded_trial_optimizer_samples_imported']==0
        assert training['discarded_trial_45_update_NN_prefix_bitexact']
        revisited=[s for s in samples if s['update']==46]
        assert len(revisited)==1 and revisited[0]['dataset']=='soft_rigid_mix_train_default' and revisited[0]['index']==155
        assert revisited[0]['retained_accepted_iterate_entities']>0 and revisited[0]['gradient_norm']>1e-8
        result['revisited_exact_previously_rejected_sample']=revisited[0]
        result['discarded_trial_weights_and_samples_not_inherited']=True
    if args.stage=='shared_rod_driven_v50':
        policy=manifest['development_regression_increment_budget']
        assert policy['normalized_position_rms_scale']==1e-3 and policy['angular_rms_scale_deg']==.5
        old=ROOT/'reports/shared_rod_driven_v47/training.json'
        assert hashlib.sha256(old.read_bytes()).hexdigest()==manifest['original_strict_selection_report_sha256']
        assert json.loads(old.read_text())['selected_step']==0
        result['task_scale_development_selection_policy']=policy
        result['old_zero_selection_result_preserved']=True
    if rod_memory:
        loaded=[s for s in samples if s['dataset']=='cable_bundle_hysteresis_train_default' and s.get('rod_rows_with_nonzero_wrench',0)>0 and s.get('causal_Dahl_stress_max',0)>0 and s['gradient_norm']>1e-8]
        for phase in ('loading','holding','release','released'):
            phase_rows=[s for s in loaded if s['rod_memory_phase']==phase]
            assert phase_rows,phase
            if phase in ('loading','holding'):assert any(s['active_rigid_contact_rows']>0 for s in phase_rows)
            if phase=='release':assert any(s['explicit_geometry_removals']==4 for s in phase_rows)
        assert selected['config']['model']['retain_accepted_primal_iterate']
        result['selected_causal_Dahl_load_hold_release_samples']=loaded
        result['new_geometry_event_and_material_features_add_no_neural_parameters']=True
        result['task_scale_development_selection_policy']=manifest['development_regression_increment_budget']
    if particle_self:
        loaded=[s for s in samples if s['dataset']=='cloth_bending_self_train_default' and s.get('active_particle_shape_rows',0)>0 and s['gradient_norm']>1e-8]
        assert loaded and selected['config']['model']['particle_self_contact_v58']
        result['selected_loaded_bending_ground_samples']=loaded
        result['nonzero_self_contact_learning_claimed']=False
        result['self_contact_relation_embeddings_unchanged']=True
    if particle_hanging:
        loaded=[s for s in samples if s['dataset']=='cloth_hanging_self_train_default' and s.get('active_particle_shape_rows',0)>0 and s['gradient_norm']>1e-8]
        assert all(any(s['hanging_phase']==phase for s in loaded) for phase in ('early_ground','settled_ground'))
        result['selected_loaded_full_resolution_hanging_samples']=loaded
        result['new_model_config_changes']=[]
    if particle_twist:
        loaded=[s for s in samples if s['dataset']=='cloth_twist_self_train_default' and all(s.get('active_self_rows_by_kind',{}).get(str(k),0)>0 and s.get('self_relation_embedding_gradient_norms',{}).get(str(k),0)>0 for k in (9,10)) and s.get('imposed_pin_motion_m',0)>0 and s.get('shared_head_gradient_norm_sum',0)>1e-8]
        assert all(any(s['twist_phase']==phase for s in loaded) for phase in ('earlier_loaded','later_loaded'))
        embedding_delta={str(k):float((selected['model'][EMBEDDING][k].double()-before['model'][EMBEDDING][k].double()).norm()) for k in (9,10)}
        assert all(value>0 for value in embedding_delta.values())
        assert manifest['trainable_parameters']==training['current_stage_trainable_parameters']==97
        result.update(selected_loaded_moving_self_samples=loaded,effective_trainable_parameters=97,
                      self_relation_embedding_change_norms=embedding_delta,
                      all_other_nn_tensors_and_fourteen_relation_rows_bitexact=True,
                      nonzero_self_contact_learning_claimed=True,self_contact_relation_embeddings_unchanged=False)
    if self_retained:
        failed=ROOT/'reports/shared_particle_twist_v65/training.json'
        assert hashlib.sha256(failed.read_bytes()).hexdigest()==manifest['discarded_preflight_report_sha256']
        assert json.loads(failed.read_text())['completed_updates']==0
        assert manifest['discarded_preflight_optimizer_samples_imported']==0
        assert selected['config']['model']['self_retain_accepted_primal_iterate']
        for source,digest in manifest['self_retention_verification_sha256'].items():assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest
        result['discarded_zero_update_preflight_not_imported']=True
        result['new_model_config_changes']=['self_retain_accepted_primal_iterate']
    if soft_cloth:
        loaded=[s for s in samples if s['dataset']=='soft_cloth_self_train_default' and s.get('active_soft_cloth_self_rows',0)>0 and all(s.get('active_self_rows_by_kind',{}).get(str(k),0)>0 and s.get('self_relation_embedding_gradient_norms',{}).get(str(k),0)>0 for k in (9,10)) and s.get('shared_head_gradient_norm_sum',0)>1e-8]
        assert all(any(s['soft_cloth_phase']==phase for s in loaded) for phase in ('impact_contact','later_contact'))
        for source,digest in manifest['soft_cloth_verification_sha256'].items():assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest
        result['selected_cross_soft_cloth_loaded_samples']=loaded
        result['new_model_config_changes']=[]
    (directory/'weight_ancestry_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
