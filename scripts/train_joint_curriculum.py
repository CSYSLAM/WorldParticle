"""Calibrate affected joint/contact contracts and audit inherited shared learning.

Normally only the shared coarse readout changes. The explicit typed-self
curriculum also admits the existing VF/EE relation embedding rows 9/10.
Legacy relation kinds 0..6 outside
the new finite-joint contract have gain exactly one for all readout weights;
their active inherited NN parameters and physics stay unchanged. Every
affected old contact episode is replayed. Counts distinguish new optimizer
samples from the selected parent lineage, never from raw tape eligibility.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--updates',type=int,default=96);p.add_argument('--validation-interval',type=int,default=48);p.add_argument('--learning-rate',type=float,default=1e-5);p.add_argument('--device',default='cpu');p.add_argument('--include-mimic',action='store_true');p.add_argument('--include-cradle',action='store_true');p.add_argument('--include-conveyor',action='store_true');p.add_argument('--include-prescribed',action='store_true');p.add_argument('--include-urdf',action='store_true');p.add_argument('--include-mixed',action='store_true')
    p.add_argument('--include-mixed-bag',action='store_true')
    p.add_argument('--include-surface-joints',action='store_true')
    p.add_argument('--include-rod-contact',action='store_true')
    p.add_argument('--include-rod-branch',action='store_true')
    p.add_argument('--include-prescribed-rods',action='store_true')
    p.add_argument('--retain-accepted-iterate',action='store_true')
    p.add_argument('--task-scale-selection',action='store_true')
    p.add_argument('--include-rod-memory',action='store_true')
    p.add_argument('--include-particle-self',action='store_true')
    p.add_argument('--include-particle-hanging',action='store_true')
    p.add_argument('--include-particle-twist',action='store_true')
    p.add_argument('--retain-self-iterate',action='store_true')
    p.add_argument('--include-soft-cloth',action='store_true')
    args=p.parse_args()
    if args.include_soft_cloth:args.include_particle_twist=True;args.retain_self_iterate=True
    if args.include_particle_twist:args.include_particle_hanging=True
    if args.retain_self_iterate and not args.include_particle_twist:p.error('Self retention requires the explicit real VF/EE curriculum')
    if args.include_particle_hanging:
        args.include_particle_self=True
        if args.device!='cpu':p.error('Sphere-tree hanging curriculum currently requires CPU geometry')
    if args.include_particle_self:args.include_rod_memory=True
    if args.include_rod_memory:args.include_prescribed_rods=True;args.retain_accepted_iterate=True;args.task_scale_selection=True
    if args.retain_accepted_iterate and not args.include_prescribed_rods:p.error('Iterate retention currently requires the explicit prescribed-rod curriculum')
    if args.task_scale_selection and not args.retain_accepted_iterate:p.error('Task-scale selection requires the separately named retained-iterate curriculum')
    regression_floor=20*(1e4*1e-3**2+100*math.radians(.5)**2)/3 if args.task_scale_selection else 1e-4
    if args.include_prescribed_rods:args.include_rod_branch=True
    if args.include_rod_branch:args.include_rod_contact=True
    if args.include_rod_contact:args.include_surface_joints=True
    if args.include_surface_joints:args.include_mixed_bag=True
    if args.include_mixed_bag:args.include_mixed=True
    if args.include_mixed:args.include_urdf=True
    if args.include_urdf:args.include_prescribed=True
    if args.include_prescribed:args.include_conveyor=True
    if args.include_conveyor:args.include_cradle=True
    if args.include_cradle:args.include_mimic=True
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs,controlled_start,load_sample,loss,clip_gradient_norm_fp64
    from wp_vbd.rigid_contact_data import load_reference as load_contact,query
    from wp_vbd.general_joint_data import load_reference as load_joint,set_controls,apply_prescribed_input
    from wp_vbd.mixed_contact_data import load_reference as load_mixed,apply_pin_input,query as query_mixed
    from wp_vbd.surface_joint_data import load_reference as load_surface
    from wp_vbd.rod_contact_data import load_reference as load_rod_contact,query as query_rod_contact,apply_prescribed_input as apply_rod_input
    if args.include_particle_self:
        from wp_vbd.self_contact_data import load_reference as load_self_contact
    from wp_vbd import math3d as so3
    from wp_vbd.self_contact_learning import configure_parameters,assert_frozen,EMBEDDING
    torch.set_num_threads(1);torch.manual_seed(20261101);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    stage='shared_mixed_contact_v33' if args.include_mixed else 'shared_urdf_v32' if args.include_urdf else 'shared_prescribed_v30' if args.include_prescribed else 'shared_contact_observables_v29' if args.include_conveyor else 'shared_joint_contacts_v28' if args.include_cradle else 'shared_mimic_v27' if args.include_mimic else 'shared_joints_v26'
    parent_stage='shared_urdf_contact_v32' if args.include_mixed else 'shared_prescribed_v30' if args.include_urdf else 'shared_contact_observables_v29' if args.include_prescribed else 'shared_joint_contacts_v28' if args.include_conveyor else 'shared_mimic_v27' if args.include_cradle else 'shared_joints_v26' if args.include_mimic else 'shared_legacy_suite_v25'
    inherited_count=20 if args.include_mixed else 19 if args.include_urdf else 18 if args.include_prescribed else 17 if args.include_conveyor else 16 if args.include_cradle else 15 if args.include_mimic else 14
    if args.include_mixed_bag:stage,parent_stage,inherited_count='shared_mixed_bag_v36','shared_mixed_contact_v33',21
    if args.include_surface_joints:stage,parent_stage,inherited_count='shared_surface_joint_v39','shared_mixed_bag_v36',22
    if args.include_rod_contact:stage,parent_stage,inherited_count='shared_rod_contact_v41','shared_surface_joint_v39',24
    if args.include_rod_branch:stage,parent_stage,inherited_count='shared_rod_branch_v43','shared_rod_contact_v41',25
    if args.include_prescribed_rods:stage,parent_stage,inherited_count='shared_rod_driven_v45','shared_rod_branch_v43',26
    if args.retain_accepted_iterate:stage='shared_rod_driven_v47'
    if args.task_scale_selection:stage='shared_rod_driven_v50'
    if args.include_rod_memory:stage,parent_stage,inherited_count='shared_rod_memory_v54','shared_rod_driven_v50',27
    if args.include_particle_self:stage,parent_stage,inherited_count='shared_particle_self_v60','shared_rod_memory_v54',28
    if args.include_particle_hanging:stage,parent_stage,inherited_count='shared_particle_hanging_v63','shared_particle_self_v60',29
    if args.include_particle_twist:stage,parent_stage,inherited_count='shared_particle_twist_v65','shared_particle_hanging_v63',30
    if args.retain_self_iterate:stage='shared_particle_twist_v68'
    if args.include_soft_cloth:stage,parent_stage,inherited_count='shared_soft_cloth_v70','shared_particle_twist_v68',31
    directory=ROOT/'reports'/stage;checkpoints=ROOT/'checkpoints'/stage
    directory.mkdir(parents=True,exist_ok=True);checkpoints.mkdir(parents=True,exist_ok=True)
    if (directory/'training.json').exists():raise FileExistsError('Archive a previous curriculum trial before changing it')
    special_urdf_parent=args.include_mixed and not args.include_mixed_bag
    parent=ROOT/'checkpoints'/parent_stage/('shared_coverage.pt' if special_urdf_parent else 'shared_strict.pt');parent_raw=parent.read_bytes();parent_sha=hashlib.sha256(parent_raw).hexdigest()
    parent_frozen=json.loads((ROOT/'reports'/parent_stage/'checkpoint.json').read_text());assert parent_frozen['checkpoint_sha256']==parent_sha and parent_frozen['trained_official_demo_count']==inherited_count
    parent_report_path=ROOT/'reports'/('shared_urdf_v32' if special_urdf_parent else parent_stage)/'training.json'
    parent_report=json.loads(parent_report_path.read_text());assert parent_report['status']=='TRAINING_COMPLETED'
    parent_stored=torch.load(parent,weights_only=True,map_location='cpu')
    if special_urdf_parent:
        assert parent_frozen['source_trial_report_sha256']==hashlib.sha256(parent_report_path.read_bytes()).hexdigest()
        assert parent_stored['step']==parent_frozen['selected_new_updates']==parent_report['completed_updates']==96
        assert parent_stored['sampled_updates']==parent_frozen['current_stage_optimizer_datasets']==parent_report['sampled_updates']
        assert any(row['update']==96 and row['eligible'] for row in parent_report['history'])
        ancestry=json.loads((ROOT/'reports'/parent_stage/'weight_ancestry_audit.json').read_text());assert ancestry['checkpoint_sha256']==parent_sha and ancestry['selected_ancestor_and_current_samples']==624
    else:
        assert parent_report['selected_step']==parent_frozen['selected_new_updates']
        assert parent_stored['sampled_updates']==parent_report['selected_checkpoint_sampled_updates']
    initial=parent if args.include_mimic else checkpoints/'architecture_probe.pt';initial_raw=initial.read_bytes();stored=torch.load(initial,weights_only=True,map_location='cpu')
    if not args.include_mimic:assert stored['new_optimizer_updates']==0 and stored['parent_checkpoint_sha256']==parent_sha
    config=copy.deepcopy(stored['config']);config.update(name=stage,report_dir=str(directory),checkpoint_dir=str(checkpoints),initialize_from=str(initial))
    if args.include_urdf:config['model'].update(rigid_component_batch=True,general_joint_singleton_fast_path=True)
    if args.include_mixed_bag:config['model'].update(mixed_component_batch=True,predictive_contact_metric=True,allow_internal_stall=True)
    if args.include_prescribed_rods:config['model'].update(rod_contact_force_ports=True,rod_prescribed_fresh_inputs=True)
    if args.retain_accepted_iterate:config['model']['retain_accepted_primal_iterate']=True
    if args.include_rod_memory:config['model'].update(rod_prescribed_removal_events=True,rod_dahl_history_features=True,rod_native_float64_state=True)
    if args.include_particle_self:config['model']['particle_self_contact_v58']=True
    if args.retain_self_iterate:config['model']['self_retain_accepted_primal_iterate']=True
    config['training'].update(steps=args.updates,learning_rate=args.learning_rate,batch_size=1,horizon=2,validation_interval=args.validation_interval,trainable_prefixes=['protected_response.coarse_response.'])
    config['training']['development_regression_floor']=regression_floor
    model=MixedSolver(config['model']).to(args.device);model.load_state_dict(stored['model'])
    assert model.protected_response.coarse_response.scope=='active_contact_or_finite_joint'
    groups,effective_parameters=configure_parameters(model,typed_self=args.include_particle_twist)
    config['training']['trainable_prefixes']=['protected_response.coarse_response.']+([EMBEDDING+'[9:11]'] if args.include_particle_twist else [])
    config['training']['effective_trainable_parameters']=effective_parameters
    optimizer=torch.optim.AdamW(groups,lr=args.learning_rate)
    episodes=[];rows=[]
    filenames=['rigid_contact_128.npz','balance_bird_authored.npz','domino_spiral_authored.npz','basic_shapes_authored.npz','basic_joints_authored.npz']
    if args.include_mimic:filenames.append('mimic_default.npz')
    if args.include_cradle:filenames.append('newton_cradle_authored.npz')
    if args.include_conveyor:filenames.append('conveyor_forces_authored.npz')
    if args.include_prescribed:filenames.append('conveyor_authored.npz')
    if args.include_urdf:filenames.append('urdf_authored.npz')
    if args.include_mixed:filenames.append('soft_rigid_authored.npz')
    if args.include_mixed_bag:filenames.append('soft_rigid_mix_authored.npz')
    if args.include_surface_joints:filenames.extend(('gripper_triangle_authored.npz','gripper_grid_authored.npz'))
    if args.include_rod_contact:filenames.append('cable_initial_rest_pose_authored.npz')
    if args.include_rod_branch:filenames.append('cable_y_junction_authored.npz')
    if args.include_prescribed_rods:filenames.append('cable_twist_fresh_authored.npz')
    if args.include_rod_memory:filenames.append('cable_bundle_fresh_authored.npz')
    if args.include_particle_self:filenames.append('cloth_bending_self_authored.npz')
    if args.include_particle_hanging:filenames.append('cloth_hanging_self_authored.npz')
    if args.include_particle_twist:filenames.append('cloth_twist_self_authored.npz')
    if args.include_soft_cloth:filenames.append('soft_cloth_self_authored.npz')
    for filename in filenames:
        joint=filename in ('basic_joints_authored.npz','mimic_default.npz','newton_cradle_authored.npz','conveyor_forces_authored.npz','conveyor_authored.npz','urdf_authored.npz');path=ROOT/('.local/general_joint_v26' if joint else '.local/rigid_contact_v21')/filename
        if filename=='mimic_default.npz':path=ROOT/'.local/mimic_v27/default_authored.npz'
        if filename=='newton_cradle_authored.npz':path=ROOT/'.local/general_joint_v28/newton_cradle_authored.npz'
        if filename=='conveyor_forces_authored.npz':path=ROOT/'.local/contact_observables_v29/conveyor_forces_authored.npz'
        if filename=='conveyor_authored.npz':path=ROOT/'.local/prescribed_motion_v30/conveyor_authored.npz'
        if filename=='urdf_authored.npz':path=ROOT/'.local/packed_world_v32/urdf_authored.npz'
        if filename=='soft_rigid_authored.npz':path=ROOT/'.local/mixed_contact_v33/soft_rigid_authored.npz'
        if filename=='soft_rigid_mix_authored.npz':path=ROOT/'.local/mixed_bag_v36/soft_rigid_mix_authored.npz'
        surface=filename in ('gripper_triangle_authored.npz','gripper_grid_authored.npz')
        if surface:path=ROOT/'.local/surface_joint_v38'/filename.removeprefix('gripper_')
        rod_contact=filename in ('cable_initial_rest_pose_authored.npz','cable_y_junction_authored.npz','cable_twist_fresh_authored.npz','cable_bundle_fresh_authored.npz')
        if filename=='cable_initial_rest_pose_authored.npz':path=ROOT/'.local/rod_shape_contact_v40/initial_rest_pose_authored.npz'
        if filename=='cable_y_junction_authored.npz':path=ROOT/'.local/rod_branch_v43/y_junction_authored.npz'
        if filename=='cable_twist_fresh_authored.npz':path=ROOT/'.local/rod_prescribed_v44/twist_fresh_authored.npz'
        if filename=='cable_bundle_fresh_authored.npz':path=ROOT/'.local/rod_memory_v52/bundle_fresh_authored.npz'
        self_contact=filename in ('cloth_bending_self_authored.npz','cloth_hanging_self_authored.npz','cloth_twist_self_authored.npz','soft_cloth_self_authored.npz')
        if filename=='cloth_bending_self_authored.npz':path=ROOT/'.local/cloth_self_contact_v60/bending_authored.npz'
        if filename=='cloth_hanging_self_authored.npz':path=ROOT/'.local/cloth_self_contact_v61/hanging_authored.npz'
        if filename=='cloth_twist_self_authored.npz':path=ROOT/'.local/cloth_self_contact_v64/twist_authored.npz'
        if filename=='soft_cloth_self_authored.npz':path=ROOT/'.local/soft_cloth_v66/dropping_authored.npz'
        scene,states=(load_self_contact if self_contact else load_rod_contact if rod_contact else load_surface if surface else load_mixed if filename in ('soft_rigid_authored.npz','soft_rigid_mix_authored.npz') else load_joint if joint else load_contact)(path,wp,newton,args.device)
        if self_contact and args.include_particle_hanging:
            from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
            source=scene.geometry_oracle.source_model
            scene.metadata['self_contact_broad_phase']='kdtree'
            if filename=='cloth_twist_self_authored.npz':scene.metadata['self_contact_max_rows']=400000
            scene.geometry_oracle=SelfContactCollisionOracle(source,scene,wp,newton)
        label='rigid_contact_train_default' if filename=='rigid_contact_128.npz' else filename.removesuffix('_authored.npz')+'_train_default'
        if filename=='cable_twist_fresh_authored.npz':label='cable_twist_train_default'
        if filename=='cable_bundle_fresh_authored.npz':label='cable_bundle_hysteresis_train_default'
        size=len(states['x'])-1;train_range=(100,min(900,int(.6*size)))
        if surface or rod_contact:train_range=(100,int(.6*size))
        if self_contact:train_range=(880,int(.6*size))
        if filename=='cloth_twist_self_authored.npz':train_range=(800,int(.6*size))
        if filename=='soft_cloth_self_authored.npz':train_range=(300,1800)
        validation=[950,1070,1190,1310,1430] if filename=='rigid_contact_128.npz' else np.linspace(int(.64*size),size-3,5,dtype=int).tolist()
        episodes.append((label,scene,states,joint,train_range,validation))
        rows.append({'dataset_id':label,'demo':scene.metadata['official_demo'],'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'teacher_iterations':scene.metadata['teacher_iterations'],'split':'train_temporal_prefix_and_validation_suffix','train_start_range':list(train_range),'validation_starts':validation})
        if self_contact:rows[-1]['runtime_self_geometry']={key:scene.metadata.get(key,200000 if key=='self_contact_max_rows' else None) for key in ('self_contact_max_rows','self_contact_motion_budget','self_contact_broad_phase')}
    def forbidden(*unused,**kwargs):raise AssertionError('Full SolverVBD forbidden in shared curriculum predictions')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    def advance(scene,state,states,index,joint):
        if scene.metadata.get('contract')=='rod_shape_contact_com_v40':
            state=apply_rod_input(scene,state,states,index)
            query_rod_contact(scene,state,wp)
            return model(scene,state,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
        if scene.metadata.get('contract') in ('elastic_shape_contact_v33','elastic_surface_joint_contact_v38','elastic_surface_joint_self_contact_v58'):
            if scene.metadata.get('contract') in ('elastic_surface_joint_contact_v38','elastic_surface_joint_self_contact_v58'):set_controls(scene,states,index)
            state=apply_pin_input(scene,state,states,index);query_mixed(scene,state,wp)
            return model(scene,state,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
        if joint:
            set_controls(scene,states,index)
            state=apply_prescribed_input(scene,state,states,index)
        query(scene,state,wp)
        return model(scene,state,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
    def validate():
        model.eval();metrics={}
        with torch.no_grad():
            for label,scene,states,joint,_,starts in episodes:
                print(f'validation dataset={label} starts={starts}',flush=True)
                by_object={}
                for index in starts:
                    current=select(states,slice(index,index+1))
                    for offset in range(2):
                        current,d=advance(scene,current,states,index+offset,joint)
                        if not bool(d['accepted'].all()):raise RuntimeError(f'Validation rejected {label} {index+offset}')
                    target=select(states,slice(index+2,index+3));position=(current.x-target.x)/scene.length
                    angle=so3.log(so3.multiply(current.q,so3.conjugate(target.q)))*scene.body[None,:,None]
                    for obj in torch.unique(scene.object_id[scene.movable]).tolist():
                        mask=(scene.object_id==obj)&scene.movable
                        by_object.setdefault(str(obj),[]).append(float((1e4*position[:,mask].square()+100*angle[:,mask].square()).mean()))
                for obj,values in by_object.items():metrics[label+'/'+obj]=sum(values)/len(values)
        model.train();return metrics
    protocol={'status':'PASS','config':config,'current_optimization_scenes':rows,'parent_checkpoint_sha256':parent_sha,'initial_checkpoint_sha256':hashlib.sha256(initial_raw).hexdigest(),'parent_selected_training_report_sha256':hashlib.sha256(parent_report_path.read_bytes()).hexdigest(),'inherited_training_evidence':parent_frozen['selected_checkpoint_datasets'],'inherited_demo_count':inherited_count,'trainable_parameters':33,'inheritance_rule':'Only coarse readout parameters change. Legacy kinds 0..6 outside finite-joint contract have gain one for every readout weight; all their other active parameters remain bitexact. All affected old rigid-contact and joint datasets are replayed. Audit one actual step per inherited legacy demo after selecting weights.','selection':'First fully sampled trained candidate within unchanged per-object 5% caps and loss floor 1e-4, then minimize mean relative loss among eligible trained candidates. No exact-trajectory acceptance gate.','validation_scope':'Temporal suffix of default authored episodes, development only; no held-out material claim.','training_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'command_line':sys.argv}
    if args.include_urdf:
        protocol['selection_score']='Mean relative score within each dataset, then equal mean across datasets, so the 100 replicated robots cannot dominate selection. Every object retains the original 5% cap and 1e-4 loss floor.'
        protocol['operator_provenance']='Direct parent is the real trained v30 artifact. v31 has bitexact identical NN tensors and zero optimization; v32 enables the independently verified component operator. No samples are inherited from the zero-update operator trial.'
        protocol['operator_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [ROOT/'reports/component_batch_v32/verification_cpu_final.json',ROOT/'reports/component_batch_v32/verification_cuda_final.json',ROOT/'reports/packed_world_v32/training_view_cuda.json',ROOT/'reports/packed_world_v32/transfer_0p6s.json']}
    if args.include_mixed:
        protocol['operator_provenance']='Direct parent is the separately frozen contact-covered v32 96-update artifact, not the original 48-update minimum-score selection. Its source trial, selected prefix and 624 active ancestor samples are checked explicitly; no parent reports are rewritten.'
        protocol['mixed_phase_selection']='Selected mixed samples must include actual loaded particle/shape rows and gradient norm above Adam epsilon in both stationary-pin settling and moving-pin lifting phases. Keep every existing per-object cap and score datasets equally.'
        protocol['mixed_sampling']='Alternate settling starts in [100,599) and lifting starts at frame-boundary substeps in [600,900). This explicitly samples the once-per-frame pin command; validation remains the untouched temporal suffix.'
        protocol['mixed_operator_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [ROOT/'reports/mixed_contact_v33/verification_cpu.json',ROOT/'reports/mixed_contact_v33/verification_cuda.json',ROOT/'reports/mixed_contact_v33/training_view_cuda.json',ROOT/'reports/mixed_contact_v33/inherited_compatibility.json']}
    if args.include_mixed_bag:
        protocol['operator_provenance']='Direct parent is the actual selected 21-demo v33 checkpoint. Mixed component packing, positive contact anticipation and bounded internal stalling change only the numerical operator, with zero inherited optimizer samples from v34/v35 probes. Both authored mixed episodes and all ten affected contact/joint datasets are replayed.'
        protocol['mixed_operator_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [ROOT/'reports/contact_anticipation_v35/verification_cpu_final_material.json',ROOT/'reports/contact_anticipation_v35/verification_cuda_final_material.json',ROOT/'reports/contact_anticipation_v35/lifecycle_cpu_final.json',ROOT/'reports/contact_anticipation_v35/lifecycle_cuda_final.json',ROOT/'reports/contact_anticipation_v35/inherited_compatibility.json',ROOT/'reports/mixed_bag_v36/contact_operator_cpu.json',ROOT/'reports/mixed_bag_v36/contact_operator_cuda.json',ROOT/'reports/mixed_bag_v36/partition_cpu.json',ROOT/'reports/mixed_bag_v36/partition_cuda.json',ROOT/'reports/mixed_bag_v36/training_view_cuda.json']}
    if args.include_surface_joints:
        protocol['operator_provenance']='Direct parent is the actual selected 22-demo v36 checkpoint. New weighted analytic contact and finite-joint operators share its complete neural state; v37/v38 zero-update probes add no inherited optimizer samples. All twelve affected older contact/joint/mixed datasets and both grippers are replayed.'
        protocol['surface_sampling']='Alternate driven frame-boundary starts 20*k in [100,1200) and constant-target holding starts in [1400,0.6*T). Validation remains the untouched temporal suffix. No physical clock is added as a neural input.'
        protocol['surface_selection']='Both grippers require actual loaded intended face/edge rows, a shared-head gradient above Adam epsilon, and real samples with changed as well as unchanged target input. Keep every old per-object cap and equal dataset score.'
        protocol['frozen_contact_metric_policy']='Surface solve Jacobian and PSD spectrum are frozen like the existing metrics; physical residual remains differentiable. Preserve the pre-fix nonfinite-gradient report separately; no invalid optimizer update is imported.'
        paths=[ROOT/'reports/surface_joint_v38'/name for name in ('lifecycle_cpu.json','lifecycle_cuda_short.json','triangle_training_view_cpu.json','grid_training_view_cpu.json','triangle_training_view_cuda.json','grid_training_view_cuda.json','inherited_compatibility.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['surface_operator_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.include_rod_contact:
        protocol['operator_provenance']='Direct parent is the actual selected 24-demo v39 artifact, selected at update 48. New COM rod/contact and H-orthogonal material-prefix operators import no optimization from v40 probes. All fourteen affected older datasets and the new rod/contact episode are replayed; other NN tensors are frozen.'
        protocol['rod_contact_selection']='New rod samples require actual normal-loaded rigid contact rows, actual nonzero evaluated rod wrenches, and shared-head gradient above Adam epsilon. Zero-Dahl material history is derived causally from accepted current/past poses; source private previous-pose buffers are not substituted.'
        paths=[ROOT/'reports/rod_shape_contact_v40'/name for name in ('system_cpu_final.json','lifecycle_and_backward_cpu.json','inherited_compatibility.json','training_view_cpu.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['rod_operator_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        protocol['rod_operator_device_scope']='CPU integration and real backward verified; CUDA numerical/native checks remain separate. Current training device is recorded explicitly.'
    if args.include_rod_branch:
        protocol['operator_provenance']='Direct parent is the actual selected 25-demo v41 artifact. Material basis integration is re-rooted at the single stationary prescribed body without changing authored constitutive row orientation. All fifteen affected older datasets and the Y-junction are replayed; zero-update probes add no training samples.'
        protocol['rod_branch_selection']='Y-junction samples require nonzero evaluated rod wrenches, finite shared-head gradient above Adam epsilon, reversed integration rows, an actual branch node and a stationary prescribed body. Ground contact is not required for an authored suspended tree. Existing initial-rest-pose samples still require actual loaded contacts.'
        paths=[ROOT/'reports/rod_branch_v43'/name for name in ('reroot_system_cpu.json','training_view_cpu.json','inherited_compatibility.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['rod_branch_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.include_prescribed_rods:
        protocol['operator_provenance']='Direct parent is the real selected 26-demo v43 checkpoint. Explicit fresh prescribed-pose and force-shaped material operators add no neural parameters or optimizer ancestry. Replay all sixteen affected older datasets and the driven twist episode.'
        protocol['model_config_overrides']={'rod_contact_force_ports':True,'rod_prescribed_fresh_inputs':True}
        protocol['prescribed_rod_selection']='Selected twist samples require actual nonzero endpoint rotation commands, loaded queried contact rows, evaluated rod wrenches and shared-head gradient above Adam epsilon. Reference cadence is explicitly changed from ten substeps to one; original-cadence comparison remains independent.'
        paths=[ROOT/'reports/rod_prescribed_v44'/name for name in ('lifecycle_cpu.json','lifecycle_cuda.json','training_view_cpu.json','training_view_cuda.json','inherited_compatibility.json','reference_policy_comparison.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['prescribed_rod_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    prior_rejected=None
    if args.retain_accepted_iterate and not args.include_rod_memory:
        prior_directory=ROOT/'reports/shared_rod_driven_v45'
        prior_report=json.loads((prior_directory/'training.json').read_text())
        assert prior_report['status']=='FAILED' and prior_report['selected_step']==0 and prior_report['completed_updates']==45
        prior_rejected=torch.load(ROOT/'checkpoints/shared_rod_driven_v45/rejected.pt',weights_only=True,map_location='cpu')
        assert prior_rejected['step']==45
        protocol['model_config_overrides']['retain_accepted_primal_iterate']=True
        protocol['iterate_retention_policy']='Within unchanged K=4 and five line-search scales, retain previously selected iterates when later internal proposals stall. Every entity needs a selected regular iterate or the unchanged numerical-root condition; all geometry, finite/H validity and step rollback guards remain. No source samples are skipped.'
        paths=[ROOT/'reports/rod_prescribed_v44'/name for name in ('iterate_retention_cpu.json','iterate_retention_cuda.json','retention_default_compatibility.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['iterate_retention_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        protocol['discarded_trial_report_sha256']=hashlib.sha256((prior_directory/'training.json').read_bytes()).hexdigest()
        protocol['discarded_trial_optimizer_samples_imported']=0
        protocol['sampling_audit']='Repeat the same seed, order and learning rate from parent26. At update45 require NN tensors and sampled indices to match the rejected trial prefix bitexact; then revisit the exact failed mixed window.'
    if args.task_scale_selection:
        strict=ROOT/'reports/shared_rod_driven_v47/training.json';old=json.loads(strict.read_text())
        assert old['status']=='TRAINING_COMPLETED' and old['completed_updates']==96 and old['selected_step']==0
        protocol['selection']='Selected real updates within per-object 5% relative regression caps and an explicitly task-scaled absolute increment budget; then equal-dataset mean relative score. Old strict zero-selection trial is retained separately. Full native tasks are independent.'
        protocol['development_regression_increment_budget']={'normalized_position_rms_scale':1e-3,'angular_rms_scale_deg':.5,
            'weighted_metric_increment':.05*regression_floor,'metric_floor':regression_floor,
            'formula':'max(5% of reference metric, (1e4*(1e-3)^2+100*radians(0.5)^2)/3)',
            'scope':'A bound on development weighted-error increase, not independent absolute position/angle guarantees or long-task acceptance.'}
        protocol['selection_score']='Equal mean across datasets, using the same declared metric floor for quiet objects. Source contacts, nonzero gradients, phase sampling, geometric guards and task checks are unchanged.'
        protocol['original_strict_selection_report_sha256']=hashlib.sha256(strict.read_bytes()).hexdigest()
    if args.include_rod_memory:
        protocol['operator_provenance']='Direct parent is the real selected 27-demo v50 checkpoint. The same shared head trains all eighteen affected datasets. Explicit non-rod geometry removal preserves material memory; normalized Dahl stress and prior increment occupy reserved rod relation channels. No optimizer samples are imported from zero-update qualification or rejected trials.'
        protocol['model_config_overrides']={'rod_prescribed_removal_events':True,'rod_dahl_history_features':True,'rod_native_float64_state':True}
        protocol['rod_memory_sampling']='Cycle loading [100,599), holding [601,1199), release-crossing input1200, released [1202,train_end). All phases need nonzero causal Dahl stress, evaluated material wrenches and shared-head gradient above Adam epsilon; loading/holding need loaded contact rows, release needs four declared geometry removals.'
        protocol['iterate_retention_policy']='Inherited unchanged from selected parent27; K=4 and five line-search scales remain fixed. Parent26 discarded-prefix replay is not applicable to this different parent and sampling schedule.'
        paths=[ROOT/'reports/rod_memory_v52'/name for name in ('removal_lifecycle_cpu.json','removal_lifecycle_cuda.json','training_view_cpu.json','training_view_cuda.json','inherited_compatibility.json','reference_policy_comparison.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['rod_memory_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.include_particle_self:
        protocol['operator_provenance']='Direct parent is selected28 v54. All eighteen affected previous datasets plus authored cloth bending replay in one shared head. Explicit reciprocal VF/EE assembly adds no parameters or inherited optimization from v58 probes.'
        protocol['model_config_overrides']={'particle_self_contact_v58':True}
        protocol['particle_self_sampling']='Original full bending episode; real ground-loaded starts in [880,0.6*T), temporal suffix unchanged. Sampled VF/EE counts are recorded separately; source accepted-output audit found zero self loads. This stage trains bending/ground behavior, not a claim of learned nonzero self-contact.'
        protocol['particle_self_selection']='Bending needs actual loaded particle-shape rows and shared-head gradient above Adam epsilon. Existing per-object, rod-memory phase, loaded mixed and surface gates remain unchanged. No exact trajectory acceptance requirement.'
        paths=[ROOT/'reports/cloth_self_contact_v60'/name for name in ('system_cpu.json','default_compatibility.json','training_view_cpu.json')]
        for path in paths:assert json.loads(path.read_text())['status']=='PASS',path
        protocol['particle_self_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.include_particle_hanging:
        protocol['operator_provenance']='Direct parent is actual selected29 v60. Replay all nineteen affected older datasets and the original2145-particle cloth hanging in the same head. Explicit CPU sphere-tree prefilter preserves ordered candidates and actual inference; no optimizer samples imported from geometry/performance probes.'
        protocol['particle_hanging_sampling']='Alternate early-ground starts [880,1300) and settled-ground starts [1400,0.6*T). Actual loaded ground rows and gradient above Adam epsilon required in both; VF/EE load counts stay separate. No changed frame rate, material, particle count or controller.'
        protocol['particle_hanging_geometry_override']='CPU conservative AABB sphere-tree prefilter for both particle-self episodes; physical law, row weights, motion bounds and fixed four-round solver unchanged.'
        paths=[ROOT/'reports/cloth_self_contact_v62'/name for name in ('spatial_cpu.json','native_equivalence_cpu.json','hanging_parent29_training_view_cpu.json')]
        for path in paths:assert json.loads(path.read_text())['status'] in ('PASS','NATIVE_SPATIAL_EQUIVALENCE_PASS'),path
        view=json.loads(paths[-1].read_text())
        if not args.include_particle_twist:assert view['checkpoint_sha256']==parent_sha
        protocol['particle_hanging_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.include_particle_twist:
        protocol['operator_provenance']='Direct parent is the real selected30 v63 checkpoint. Replay all twenty affected datasets plus the original 2500-particle moving-boundary twist. The existing shared 33-scalar response head and two 32-wide VF/EE latent rows train together; no per-demo weights or new neural parameters.'
        protocol['trainable_parameters']=effective_parameters
        protocol['pytorch_trainable_parameter_storage']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        protocol['typed_embedding_optimizer']={'learning_rate':args.learning_rate,'epsilon':1e-12,'weight_decay':0.,'reason':'Actual typed latent gradients are much smaller than the scalar-head gradients; prevent Adam epsilon from rounding every FP32 embedding update away. Head epsilon remains 1e-8.'}
        protocol['inheritance_rule']='Only the head and existing relation embedding rows 9/10 may change. Embedding gradients are masked, decay is zero and optimizer moments start empty. All fourteen unrelated rows and every other NN tensor remain bitexact. All twenty affected datasets replay; ten legacy demos still execute exact parent/child comparisons.'
        protocol['particle_twist_sampling']='Alternate earlier loaded starts [800,1300) and later loaded starts [1400,0.6*T). Require both VF and EE loads, actual prescribed pin motion, finite nonzero gradients in both typed rows and a head gradient above Adam epsilon. Temporal validation suffix remains unchanged.'
        protocol['particle_twist_reference_scope']='Original four-iteration production-budget trace, with audited continuity, source final checks and actual source self loads. This is not a converged teacher or a full-rollout quality certificate.'
        protocol['particle_twist_candidate_capacity']=400000
        paths=[ROOT/'reports/cloth_self_contact_v64'/name for name in ('twist_data_qualification.json','twist_reference_audit.json','twist_typed_training_view_cpu.json')]
        assert json.loads(paths[0].read_text())['status']=='SELF_CONTACT_TEACHER_DATA_QUALIFIED'
        assert json.loads(paths[1].read_text())['status']=='FULL_CLOTH_SOURCE_TRACE_AUDITED'
        view=json.loads(paths[2].read_text());assert view['status']=='PASS'
        if not args.include_soft_cloth:assert view['checkpoint_sha256']==parent_sha
        assert view['effective_trainable_parameters']==97
        protocol['particle_twist_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.retain_self_iterate:
        rejected_path=ROOT/'reports/shared_particle_twist_v65/training.json'
        rejected=json.loads(rejected_path.read_text())
        assert rejected['status']=='FAILED_BEFORE_OPTIMIZATION' and rejected['completed_updates']==rejected['selected_step']==0
        verification=ROOT/'reports/cloth_self_contact_v67/retention_cpu.json'
        verified=json.loads(verification.read_text())
        assert verified['status']=='SELF_RETAINED_ITERATE_CPU_PASS'
        if not args.include_soft_cloth:assert verified['checkpoint_sha256']==parent_sha
        assert verified['data_sha256']==next(row['sha256'] for row in rows if row['dataset_id']=='cloth_twist_self_train_default')
        compatibility=ROOT/'reports/cloth_self_contact_v67/default_compatibility_cpu.json'
        assert json.loads(compatibility.read_text())['status']=='SELF_RETENTION_DEFAULT_OFF_BITEXACT'
        capacity=ROOT/'reports/cloth_self_contact_v67/capacity_cpu.json'
        capacity_verified=json.loads(capacity.read_text())
        assert capacity_verified['status']=='COMPLETE_SELF_CAPACITY_CPU_PASS' and capacity_verified['data_sha256']==verified['data_sha256']
        protocol['self_iterate_retention']='Explicit self-contact policy: each entity needs an already selected regular iterate or the unchanged numerical-root condition in K=4. Keep all finite inverse, response, motion, feature-path, material and complete-history checks. Completely stalled steps reject; no added iteration or teacher correction.'
        protocol['model_config_overrides']['self_retain_accepted_primal_iterate']=True
        protocol['self_retention_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (verification,compatibility,capacity)}
        protocol['discarded_preflight_report_sha256']=hashlib.sha256(rejected_path.read_bytes()).hexdigest()
        protocol['discarded_preflight_optimizer_samples_imported']=0
    if args.include_soft_cloth:
        protocol['operator_provenance']='Direct parent is selected31 v68. Replay all twenty-one affected datasets plus the original1877-particle cloth/tet falling-contact episode. The same97 active head/typed-embedding scalars train; all other NN tensors and fourteen unrelated rows remain frozen. The parent already enables self iterate retention; no new model configuration or physical law.'
        assert parent_stored['config']['model']['self_retain_accepted_primal_iterate']
        protocol['soft_cloth_sampling']='Alternate impact-contact starts [300,400) and later loaded starts [1400,1800). Both phases need actual cross-soft/cloth rows, actual VF and EE loads, finite nonzero typed-row gradients and a shared-head gradient above Adam epsilon. Source ranges were independently audited; actual learner rows remain the admission gate.'
        paths=[ROOT/'reports/soft_cloth_v66'/name for name in ('data_qualification.json','reference_coupling_audit.json','reciprocal_system_cpu_final.json','parent31_loaded_training_view_cpu.json')]
        assert json.loads(paths[0].read_text())['status']=='SELF_CONTACT_TEACHER_DATA_QUALIFIED'
        assert json.loads(paths[1].read_text())['status']=='FULL_CLOTH_SOURCE_TRACE_AUDITED'
        assert json.loads(paths[2].read_text())['status']=='SOFT_CLOTH_RECIPROCAL_SYSTEM_PASS'
        view=json.loads(paths[3].read_text());assert view['status']=='PASS' and view['checkpoint_sha256']==parent_sha
        assert all(case['active_soft_cloth_self_rows']>0 for case in view['cases'])
        protocol['soft_cloth_verification_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    (directory/'data_manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (directory/'training_script.py').write_bytes(Path(__file__).read_bytes())
    begin=time.perf_counter()
    try:reference=validate()
    except Exception as error:
        (directory/'training.json').write_text(json.dumps({'status':'FAILED_BEFORE_OPTIMIZATION','failure':repr(error),'completed_updates':0,'selected_step':0,'source_git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'parent_checkpoint_sha256':parent_sha,'full_vbd_prediction_calls':0,'new_training_admissions':0},indent=2)+'\n')
        raise
    best=float('inf');selected=0;counts={e[0]:0 for e in episodes};selected_counts={};history=[];samples=[]
    frozen={n:v.clone() for n,v in model.state_dict().items() if not n.startswith('protected_response.coarse_response.')}
    report={'status':'RUNNING','reference_validation':reference,'optimization_samples':samples,'history':history,'config':config,'current_stage_trainable_parameters':effective_parameters,'inherited_active_training_demos':inherited_count,'parent_checkpoint_sha256':parent_sha,'full_vbd_prediction_calls':0,'implementation_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT/'src/wp_vbd').glob('*.py')}}
    source_root=(ROOT/'src').resolve();loaded_sources={}
    for name,module in list(sys.modules.items()):
        filename=getattr(module,'__file__',None)
        if not name.startswith('wp_vbd') or filename is None:continue
        path=Path(filename).resolve()
        if path.suffix!='.py':continue
        if not path.is_relative_to(source_root):raise AssertionError('Imported model source is outside the declared checkout: '+str(path))
        loaded_sources[name]={'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    report['imported_model_sources']=loaded_sources
    report['source_git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    def save(step,name):
        checkpoint={'architecture':model.architecture_id,'config':config,'model':model.state_dict(),'step':step,'parent_checkpoint_sha256':parent_sha,'initial_checkpoint_sha256':hashlib.sha256(initial_raw).hexdigest(),'sampled_updates':counts.copy(),'data_manifest_sha256':hashlib.sha256((directory/'data_manifest.json').read_bytes()).hexdigest()}
        if args.include_mixed_bag:
            active={r['dataset']:r['updates'] for r in parent_frozen['selected_checkpoint_datasets']}
            for label,count in counts.items():active[label]=active.get(label,0)+count
            checkpoint['active_weight_optimizer_samples']=active
        torch.save(checkpoint,checkpoints/name)
    def progress(status,completed):
        report.update(status=status,completed_updates=completed,selected_step=selected,sampled_updates=counts.copy(),selected_checkpoint_sampled_updates=selected_counts.copy(),seconds=time.perf_counter()-begin,best_relative_validation_score=best)
        (directory/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    progress('RUNNING',0);rng=random.Random(20261101)
    try:
        for update in range(1,args.updates+1):
            label,scene,states,joint,train_range,_=episodes[(update-1)%len(episodes)];index=rng.randrange(*train_range)
            if scene.metadata.get('contract')=='elastic_shape_contact_v33':
                index=rng.randrange(100,599) if counts[label]%2==0 else 5*(rng.randrange(600,900)//5)
            if scene.metadata.get('contract')=='elastic_surface_joint_contact_v38':
                index=20*rng.randrange(5,60) if counts[label]%2==0 else rng.randrange(1400,train_range[1])
            hanging_phase=None
            if label=='cloth_hanging_self_train_default':
                hanging_phase='early_ground' if counts[label]%2==0 else 'settled_ground'
                index=rng.randrange(880,1300) if counts[label]%2==0 else rng.randrange(1400,train_range[1])
            twist_phase=None
            if label=='cloth_twist_self_train_default':
                twist_phase='earlier_loaded' if counts[label]%2==0 else 'later_loaded'
                index=rng.randrange(800,1300) if counts[label]%2==0 else rng.randrange(1400,train_range[1])
            soft_cloth_phase=None
            if label=='soft_cloth_self_train_default':
                soft_cloth_phase='impact_contact' if counts[label]%2==0 else 'later_contact'
                index=rng.randrange(300,400) if counts[label]%2==0 else rng.randrange(1400,1800)
            memory_phase=None
            if scene.metadata.get('dahl_prescribed_fresh_training_schema'):
                phase=counts[label]%4;memory_phase=('loading','holding','release','released')[phase]
                index=(rng.randrange(100,599) if phase==0 else rng.randrange(601,1199) if phase==1 else 1200 if phase==2 else rng.randrange(1202,train_range[1]))
            optimizer.zero_grad(set_to_none=False);current=select(states,slice(index,index+1));objective=current.x.new_zeros(())
            scale=(config.get('loss_reference_dt',scene.metadata['dt'])/scene.metadata['dt'])**4
            mixed_motion=0.;mixed_active=0;surface_active={str(size):0 for size in (1,2,3)};rod_contacts=0;rod_rows=0
            rod_pin_rotation=0.
            self_pin_motion=0.
            soft_cloth_active=0
            retained_iterates=0;rod_memory_stress=0.;rod_geometry_removals=0;self_active={str(kind):0 for kind in (9,10)}
            for offset in range(2):
                if twist_phase:
                    self_pin_motion=max(self_pin_motion,float((states['input_pin_x'][index+offset:index+offset+1]-current.history['pin_x_prev']).norm(dim=-1).max()))
                if memory_phase:
                    rod_memory_stress=max(rod_memory_stress,float(current.history['rod_stress'].detach().abs().max()))
                    rod_geometry_removals+=int(states['input_geometry_removal_mask'][index+offset].sum())
                if scene.metadata.get('contract')=='elastic_shape_contact_v33':
                    mixed_motion=max(mixed_motion,float((states['input_pin_x'][index+offset:index+offset+1]-current.x[:,scene.fixed_particle_ids]).norm(dim=-1).max()))
                if scene.metadata.get('zero_Dahl_prescribed_fresh_training_schema'):
                    ids=scene.prescribed_body_ids
                    command=states['input_pin_q'][index+offset:index+offset+1]
                    rod_pin_rotation=max(rod_pin_rotation,float(so3.log(so3.multiply(command,so3.conjugate(current.q[:,ids]))).norm(dim=-1).max()))
                current,d=advance(scene,current,states,index+offset,joint)
                if 'retained_accepted_iterate_entities' in d:retained_iterates=max(retained_iterates,int(d['retained_accepted_iterate_entities'].sum()))
                mixed_active=max(mixed_active,d.get('active_particle_shape_rows',0))
                for key,value in d.get('active_soft_feature_rows',{}).items():surface_active[key]=max(surface_active[key],value)
                for key,value in d.get('active_self_rows_by_kind',{}).items():self_active[key]=max(self_active[key],value)
                soft_cloth_active=max(soft_cloth_active,d.get('active_soft_cloth_self_rows',0))
                rod_contacts=max(rod_contacts,d.get('active_rigid_contact_rows',0));rod_rows=max(rod_rows,d.get('rod_rows_with_nonzero_wrench',0))
                if not bool(d['accepted'].all()):raise RuntimeError(f'Training rejected {label} {index+offset}')
                objective=objective+loss(scene,current,select(states,slice(index+offset+1,index+offset+2)))*scale/2
            if not bool(torch.isfinite(objective)):raise RuntimeError('Nonfinite training objective')
            objective.backward();gradient=clip_gradient_norm_fp64([p for p in model.parameters() if p.requires_grad],1.)
            if not bool(torch.isfinite(gradient)):raise RuntimeError('Nonfinite shared-head gradient')
            typed_gradients={}
            head_gradient=0.
            if args.include_particle_twist:
                for name,p in model.named_parameters():
                    if p.grad is None:continue
                    if name==EMBEDDING:typed_gradients={str(k):float(p.grad[k].norm()) for k in (9,10)}
                    if name.startswith('protected_response.coarse_response.'):head_gradient+=float(p.grad.norm())
            optimizer.step();counts[label]+=1;samples.append({'update':update,'dataset':label,'index':index,'loss':float(objective),'gradient_norm':float(gradient)})
            if args.retain_accepted_iterate:
                samples[-1]['retained_accepted_iterate_entities']=retained_iterates
                if prior_rejected is not None and update==prior_rejected['step']:
                    assert all(torch.equal(value.cpu(),prior_rejected['model'][name]) for name,value in model.state_dict().items())
                    assert [(s['dataset'],s['index']) for s in samples]==[(s['dataset'],s['index']) for s in prior_report['optimization_samples']]
                    report['discarded_trial_45_update_NN_prefix_bitexact']=True
            if scene.metadata.get('contract')=='elastic_shape_contact_v33':samples[-1].update(imposed_pin_motion_m=mixed_motion,active_particle_shape_rows=mixed_active)
            if scene.metadata.get('contract')=='elastic_surface_joint_contact_v38':
                target_change=float((states['input_joint_target'][index]-states['input_joint_target'][max(index-1,0)]).abs().max())
                samples[-1].update(active_soft_feature_rows=surface_active,joint_target_input_change=target_change)
            if scene.metadata.get('contract')=='elastic_surface_joint_self_contact_v58':
                samples[-1].update(active_particle_shape_rows=mixed_active,active_self_rows_by_kind=self_active)
                if hanging_phase:samples[-1]['hanging_phase']=hanging_phase
                if twist_phase:samples[-1].update(twist_phase=twist_phase,imposed_pin_motion_m=self_pin_motion,self_relation_embedding_gradient_norms=typed_gradients,shared_head_gradient_norm_sum=head_gradient)
                if soft_cloth_phase:samples[-1].update(soft_cloth_phase=soft_cloth_phase,active_soft_cloth_self_rows=soft_cloth_active,self_relation_embedding_gradient_norms=typed_gradients,shared_head_gradient_norm_sum=head_gradient)
            if scene.metadata.get('contract')=='rod_shape_contact_com_v40':
                samples[-1].update(active_rigid_contact_rows=rod_contacts,rod_rows_with_nonzero_wrench=rod_rows)
                if memory_phase:samples[-1].update(rod_memory_phase=memory_phase,causal_Dahl_stress_max=rod_memory_stress,explicit_geometry_removals=rod_geometry_removals)
                if scene.metadata.get('zero_Dahl_prescribed_fresh_training_schema'):
                    samples[-1].update(imposed_rod_pin_rotation_rad=rod_pin_rotation,prescribed_body_count=len(scene.prescribed_body_ids))
                if scene.metadata['official_demo']=='cable.example_cable_y_junction':
                    degree=torch.bincount(scene.rod.joints.flatten(),minlength=scene.n)
                    samples[-1].update(reversed_material_integration_rows=int((scene.rod_integration_child_role==0).sum()),
                                      actual_branch_nodes=int((degree>2).sum()),stationary_prescribed_bodies=int((~scene.movable[:-1]).sum()))
            if update%10==0:progress('RUNNING',update);print(f'update={update} dataset={label} loss={float(objective):.6g} grad={float(gradient):.6g}',flush=True)
            if update%args.validation_interval==0 or update==args.updates:
                metrics=validate();eligible=all(metrics[k]<=reference[k]+.05*max(reference[k],regression_floor) for k in metrics)
                if args.include_mixed:
                    for mixed_label,mixed_scene,*_ in episodes:
                        if mixed_scene.metadata.get('contract')!='elastic_shape_contact_v33':continue
                        loaded=[s for s in samples if s['dataset']==mixed_label and s.get('active_particle_shape_rows',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                        eligible=eligible and any(s['imposed_pin_motion_m']==0 for s in loaded) and any(s['imposed_pin_motion_m']>0 for s in loaded)
                if args.include_surface_joints:
                    for surface_label in ('gripper_triangle_train_default','gripper_grid_train_default'):
                        kind='3' if surface_label=='gripper_triangle_train_default' else '2'
                        loaded=[s for s in samples if s['dataset']==surface_label and s.get('active_soft_feature_rows',{}).get(kind,0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                        eligible=eligible and any(s['joint_target_input_change']>0 for s in loaded) and any(s['joint_target_input_change']==0 for s in loaded)
                if args.include_rod_contact:
                    loaded=[s for s in samples if s['dataset']=='cable_initial_rest_pose_train_default' and s.get('active_rigid_contact_rows',0)>0 and s.get('rod_rows_with_nonzero_wrench',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                    eligible=eligible and bool(loaded)
                if args.include_rod_branch:
                    loaded=[s for s in samples if s['dataset']=='cable_y_junction_train_default' and s.get('rod_rows_with_nonzero_wrench',0)>0 and s.get('reversed_material_integration_rows',0)>0 and s.get('actual_branch_nodes',0)>0 and s.get('stationary_prescribed_bodies',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                    eligible=eligible and bool(loaded)
                if args.include_prescribed_rods:
                    loaded=[s for s in samples if s['dataset']=='cable_twist_train_default' and s.get('active_rigid_contact_rows',0)>0 and s.get('rod_rows_with_nonzero_wrench',0)>0 and s.get('imposed_rod_pin_rotation_rad',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                    eligible=eligible and bool(loaded)
                if args.include_rod_memory:
                    loaded=[s for s in samples if s['dataset']=='cable_bundle_hysteresis_train_default' and s.get('rod_rows_with_nonzero_wrench',0)>0 and s.get('causal_Dahl_stress_max',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                    eligible=eligible and all(any(s['rod_memory_phase']==phase and (s['active_rigid_contact_rows']>0 if phase in ('loading','holding') else s['explicit_geometry_removals']==4 if phase=='release' else True) for s in loaded) for phase in ('loading','holding','release','released'))
                if args.include_particle_self:
                    loaded=[s for s in samples if s['dataset']=='cloth_bending_self_train_default' and s.get('active_particle_shape_rows',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                    eligible=eligible and bool(loaded)
                if args.include_particle_hanging:
                    loaded=[s for s in samples if s['dataset']=='cloth_hanging_self_train_default' and s.get('active_particle_shape_rows',0)>0 and s['gradient_norm']>optimizer.defaults['eps']]
                    eligible=eligible and all(any(s['hanging_phase']==phase for s in loaded) for phase in ('early_ground','settled_ground'))
                if args.include_particle_twist:
                    loaded=[s for s in samples if s['dataset']=='cloth_twist_self_train_default' and all(s.get('active_self_rows_by_kind',{}).get(str(k),0)>0 and s.get('self_relation_embedding_gradient_norms',{}).get(str(k),0)>0 for k in (9,10)) and s.get('imposed_pin_motion_m',0)>0 and s.get('shared_head_gradient_norm_sum',0)>optimizer.defaults['eps']]
                    eligible=eligible and all(any(s['twist_phase']==phase for s in loaded) for phase in ('earlier_loaded','later_loaded'))
                if args.include_soft_cloth:
                    loaded=[s for s in samples if s['dataset']=='soft_cloth_self_train_default' and s.get('active_soft_cloth_self_rows',0)>0 and all(s.get('active_self_rows_by_kind',{}).get(str(k),0)>0 and s.get('self_relation_embedding_gradient_norms',{}).get(str(k),0)>0 for k in (9,10)) and s.get('shared_head_gradient_norm_sum',0)>optimizer.defaults['eps']]
                    eligible=eligible and all(any(s['soft_cloth_phase']==phase for s in loaded) for phase in ('impact_contact','later_contact'))
                score=sum(1+(metrics[k]-reference[k])/max(reference[k],regression_floor) for k in metrics)/len(metrics)
                if args.include_urdf:
                    by_dataset={}
                    for key,value in metrics.items():by_dataset.setdefault(key.rsplit('/',1)[0],[]).append(1+(value-reference[key])/max(reference[key],regression_floor))
                    score=sum(sum(values)/len(values) for values in by_dataset.values())/len(by_dataset)
                history.append({'update':update,'score':score,'eligible':eligible,'metrics':metrics})
                if eligible and all(v>0 for v in counts.values()) and score<best:
                    best=score;selected=update;selected_counts=counts.copy();save(update,'shared.pt')
                print(f'validation={update} score={score:.9g} eligible={eligible} selected={selected}',flush=True);progress('RUNNING',update)
        assert_frozen(model,frozen,typed_self=args.include_particle_twist)
        save(args.updates,'last.pt');report['frozen_active_parameters_bitexact']=True;progress('TRAINING_COMPLETED',args.updates)
    except Exception as error:
        report['failure']=repr(error);save(len(samples),'rejected.pt');progress('FAILED',len(samples));raise
    if not selected:raise RuntimeError('No trained candidate passed the per-object caps')
    chosen=torch.load(checkpoints/'shared.pt',weights_only=True,map_location='cpu');model.load_state_dict(chosen['model']);model.eval()
    assert_frozen(model,frozen,typed_self=args.include_particle_twist)
    if args.include_particle_twist:
        assert all(not torch.equal(chosen['model'][EMBEDDING][k],parent_stored['model'][EMBEDDING][k]) for k in (9,10))
    assert all(v>0 for v in chosen['sampled_updates'].values())
    selected_samples=[v for v in samples if v['update']<=selected]
    nonzero={key:sum(s['dataset']==key and s['gradient_norm']>0 for s in selected_samples) for key in selected_counts}
    assert all(nonzero.values()),nonzero
    # Exact active-weight ancestry is necessary, but we also execute an
    # actual current-state prediction for every inherited legacy demo.
    parent_model=MixedSolver(parent_stored['config']['model']).to(args.device).eval();parent_model.load_state_dict(parent_stored['model'])
    affected={row['demo'] for row in rows};legacy=set(parent_frozen['trained_official_demos'])-affected
    parent_manifest=json.loads((ROOT/'reports/shared_legacy_suite_v25/data_manifest.json').read_text());audited=[]
    for demo in sorted(legacy):
        row=next(r for r in parent_manifest['scenes'] if r.get('demo')==demo and r['split'] in ('train','train_temporal_prefix_and_validation_suffix'))
        path=ROOT/row['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        scene,states=load_sample(path,device=args.device);index=int(scene.qualified_starts[0]) if scene.metadata.get('data_layout')=='teacher_queried_windows_v1' else min(100,len(states['x'])-2)
        current=controlled_start(scene,select(states,slice(index,index+1)),states,index)
        assert not bool((scene.layout.relation_kind>=7).any()) and scene.metadata['contract']!='rigid_joint_contact_finite_v26'
        with torch.no_grad():
            a,ad=parent_model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)));b,bd=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
        assert bool(ad['accepted'].all()) and bool(bd['accepted'].all())
        assert all(torch.equal(getattr(a,k),getattr(b,k)) for k in ('x','q','v','omega'))
        if a.history:assert all(torch.equal(a.history[k],b.history[k]) for k in a.history)
        audited.append({'demo':demo,'dataset':row.get('dataset_id'),'state_and_history_bitexact':True});del scene,states,current,a,b
    assert len(audited)==10
    selected_path=checkpoints/'shared.pt';target=checkpoints/'shared_strict.pt'
    if target.exists():raise FileExistsError('Frozen curriculum checkpoint is immutable')
    target.write_bytes(selected_path.read_bytes())
    lineage={r['dataset']:r.copy() for r in parent_frozen['selected_checkpoint_datasets']}
    for row in rows:
        key=row['dataset_id'];old=lineage.get(key,{'dataset':key,'updates':0,'official_demo':row['demo']})
        lineage[key]={**old,'ancestor_selected_updates':old['updates'],'current_selected_updates':selected_counts[key],'updates':old['updates']+selected_counts[key]}
    demos=sorted({r['official_demo'] for r in lineage.values() if r['official_demo']});assert len(demos)==inherited_count+(1 if args.include_rod_contact else 2 if args.include_surface_joints else 1)
    evidence={'status':'CANDIDATE_FROZEN_FOR_TASK_CHECKS','checkpoint':str(target.relative_to(ROOT)),'checkpoint_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'parent_checkpoint_sha256':parent_sha,'selected_new_updates':selected,'completed_current_trial_updates':args.updates,'trained_official_demo_count':len(demos),'trained_official_demos':demos,'current_stage_optimizer_datasets':selected_counts,'current_stage_nonzero_gradient_updates':nonzero,'selected_checkpoint_datasets':list(lineage.values()),'count_scope':'Cumulative real optimizer samples in selected active-weight ancestry plus this selected trial. Parent counts are never presented as new updates; data eligibility grants no count.','inherited_legacy_behavior_audit':audited,'frozen_active_parameters_bitexact':True,'trainable_parameter_names':[n for n,p in model.named_parameters() if p.requires_grad],'candidate_relative_validation_score':best,'all_object_validation_caps_passed':True,'full_vbd_prediction_calls':0,'scope':'One shared 84139-parameter model, same coarse head for contacts and finite joints. Newly sampled joint is now actually trained; complete native tasks, other 36 demos, self-contact, mixed external exchange and realtime remain separate gates.'}
    evidence['scope']=f'One shared 84139-parameter model. Selected real training ancestry covers {len(demos)}/51 official demos; {51-len(demos)} remain. Current affected contact, finite joint and optional ideal mimic datasets all have actual gradients. Complete native behavior, general self-contact, external exchange and realtime are independent gates.'
    evidence['effective_trainable_parameters']=effective_parameters
    if args.include_particle_twist:
        evidence['trainable_embedding_rows']={EMBEDDING:[9,10]}
        evidence['all_other_nn_tensors_and_fourteen_relation_rows_bitexact']=True
        evidence['self_contact_relation_embeddings_unchanged']=False
    (directory/'checkpoint.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps({k:evidence[k] for k in ('status','checkpoint_sha256','selected_new_updates','trained_official_demo_count','candidate_relative_validation_score')},indent=2),flush=True)


if __name__=='__main__':main()
