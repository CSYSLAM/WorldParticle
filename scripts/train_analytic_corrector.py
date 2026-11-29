"""Supervise the shared backbone after a bounded analytic state prediction."""
import argparse
from collections import OrderedDict,Counter
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--updates',type=int,default=200)
    p.add_argument('--device',default='cuda:0');p.add_argument('--gpu-memory-gib',type=float,default=12.)
    p.add_argument('--preflight',action='store_true');p.add_argument('--validation-interval',type=int,default=50)
    p.add_argument('--replay-manifest',type=Path)
    p.add_argument('--analytic-elastic-postsolve',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--analytic-predictor-rounds',type=int,choices=(1,2,3),default=1)
    p.add_argument('--replay-hops',type=int,help='Explicit autonomous horizon for existing robot references')
    p.add_argument('--replay-every',type=int,default=4)
    p.add_argument('--balance-robot-phases',action='store_true')
    p.add_argument('--official-manifest',type=Path,help='Byte-audited whole-timeline course for all 42 standalone VBD demos')
    p.add_argument('--official-per-update',type=int,default=2)
    p.add_argument('--official-validation-interval',type=int,default=100)
    p.add_argument('--initial-official-validation',action=argparse.BooleanOptionalAction,default=True,
                   help='Initial 42-window evaluation; final official evaluation and gradient coverage are retained')
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--resume',type=Path,help='Resume an atomic completed-update recovery checkpoint into a new output directory')
    p.add_argument('--recovery-interval',type=int,default=10)
    p.add_argument('--self-contact-capacity',type=int,help='Raise offline reference query capacity without changing any candidate geometry or filters')
    p.add_argument('--preflight-official-only',action='store_true')
    p.add_argument('--preflight-demo',action='append',default=[])
    p.add_argument('--direct-response',action='store_true',help='v33 direct response; no new H/Gram in the neural stage')
    p.add_argument('--one-epoch',action='store_true',help='Visit every augmentation trajectory once; retain complete official and robot replay')
    p.add_argument('--epochs',type=int,help='Complete epochs over all native trajectory items (a causal window per trajectory per epoch)')
    p.add_argument('--epoch-batch-trajectories',type=int,default=4)
    p.add_argument('--cosine-warmup-epochs',type=int,default=0)
    p.add_argument('--report-interval',type=int,default=1)
    p.add_argument('--keep-recent-checkpoints',type=int)
    p.add_argument('--temporal-warmup-hops',type=int,default=0)
    p.add_argument('--head-learning-rate',type=float,default=3e-5)
    p.add_argument('--material-head-learning-rate',type=float)
    p.add_argument('--volume-head-learning-rate',type=float)
    p.add_argument('--volume-gain-learning-rate',type=float)
    p.add_argument('--train-material-readouts-only',action='store_true',help='Freeze the migrated backbone and existing outputs for a material-basis feasibility phase')
    p.add_argument('--train-surface-temporal-only',action='store_true')
    p.add_argument('--temporal-dynamics',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--temporal-learning-rate',type=float)
    p.add_argument('--detach-rollout-state',action='store_true',help='Own-state autoregression with truncated step gradients; physical state/history still advance')
    p.add_argument('--freeze-volume-gate',action='store_true')
    p.add_argument('--freeze-spatial-encoder',action='store_true')
    p.add_argument('--material-curvature-weight',type=float,default=0.)
    p.add_argument('--plateau-patience',type=int,default=3)
    p.add_argument('--direct-supervision-weight',type=float,default=.25)
    p.add_argument('--excitation-gated-basis',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--seed-preconditioned',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--incremental-motion-basis',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--material-strain-basis',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--volume-strain-basis',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--surface-temporal-readout',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--positive-volume-position',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--volume-deficit-floor',type=float)
    p.add_argument('--independent-endpoint-velocity',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--contact-increment-projection',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--rollout-hops',type=int,help='Autonomous augmentation horizon; official horizons come from the indexed manifest')
    p.add_argument('--anti-degradation-weight',type=float,default=0.)
    p.add_argument('--contact-retention-weight',type=float,default=0.)
    p.add_argument('--contact-slip-weight',type=float,default=0.,help='Teacher tangential point motion, including physical sliding')
    p.add_argument('--contact-friction-trust',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--direct-maximum-fraction',type=float)
    p.add_argument('--direct-velocity-ratio',type=float)
    p.add_argument('--direct-global-gain-limit',type=float)
    p.add_argument('--state-regret-weight',type=float,default=0.)
    p.add_argument('--temporal-consistency-weight',type=float,default=0.)
    p.add_argument('--surface-curvature-weight',type=float,default=0.)
    p.add_argument('--volume-worst-weight',type=float,default=0.)
    p.add_argument('--scene-cache-capacity',type=int,default=24)
    p.add_argument('--loss-balance-scale',type=float,default=0.,help='Per-window detached gradient scale s/(s+loss); zero keeps original weighting')
    p.add_argument('--continuous-replay',help='Carry one robot trajectory and its predicted history across optimizer updates, with truncated BPTT')
    p.add_argument('--continuous-replay-weight',type=float,default=1.)
    p.add_argument('--continuous-auxiliary',action='append',default=[])
    p.add_argument('--continuous-auxiliary-hops',type=int,default=5)
    p.add_argument('--background-replay-every',type=int,default=0,help='Mix other robot tapes alongside a continuous primary episode')
    p.add_argument('--background-replay-hops',type=int,default=2)
    p.add_argument('--reset-direct-readouts',action='store_true',help='Initialize changed output contracts at zero correction; keep the shared trunk')
    p.add_argument('--plateau-require-full-augmentation',action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if a.epochs is not None and (a.epochs<1 or a.epoch_batch_trajectories<1 or a.one_epoch or a.preflight or a.replay_manifest or a.continuous_replay):p.error('Complete native epochs exclude replay, preflight and the legacy one-epoch option')
    if a.report_interval<1 or a.temporal_warmup_hops<0 or (a.keep_recent_checkpoints is not None and a.keep_recent_checkpoints<1):p.error('Positive report/checkpoint budgets and nonnegative history warmup required')
    if a.cosine_warmup_epochs<0 or a.cosine_warmup_epochs and (a.epochs is None or a.cosine_warmup_epochs>=a.epochs):p.error('Cosine warmup must be shorter than the complete epoch course')
    if not math.isfinite(a.material_curvature_weight) or a.material_curvature_weight<0:p.error('Finite nonnegative material curvature weight required')
    if a.temporal_learning_rate is not None and not 0<a.temporal_learning_rate<1:p.error('Positive finite temporal learning rate required')
    if (a.detach_rollout_state or a.freeze_volume_gate or a.freeze_spatial_encoder or a.material_curvature_weight) and not a.direct_response:p.error('Causal calibration options require direct response')
    if (a.replay_hops is not None and not 1<=a.replay_hops<=24 or a.replay_every<1 or
        a.official_per_update<1 or a.official_validation_interval<1):
        p.error('Bounded positive replay budgets required')
    if a.rollout_hops is not None and not 1<=a.rollout_hops<=24:
        p.error('Autonomous horizons must be between 1 and 24')
    if (not math.isfinite(a.anti_degradation_weight) or not math.isfinite(a.contact_retention_weight)
            or min(a.anti_degradation_weight,a.contact_retention_weight)<0):
        p.error('Finite nonnegative supervision weights required')
    for value in (a.direct_maximum_fraction,a.direct_velocity_ratio):
        if value is not None and (not math.isfinite(value) or not 0<=value<=1):p.error('Finite direct scales between zero and one required')
    if a.reset_direct_readouts and (not a.direct_response or a.resume):p.error('Readout initialization requires a new direct-response training phase')
    if a.direct_global_gain_limit is not None and (not math.isfinite(a.direct_global_gain_limit) or a.direct_global_gain_limit<2):p.error('Finite global gain limit >= 2 required')
    if a.continuous_replay and (not a.direct_response or not a.replay_manifest or a.replay_every!=1):p.error('Continuous replay requires direct training and replay on every update')
    if any(not math.isfinite(v) or v<0 for v in (a.state_regret_weight,a.loss_balance_scale,a.contact_slip_weight,a.temporal_consistency_weight,a.volume_worst_weight,a.surface_curvature_weight)):p.error('Finite nonnegative regret/balance settings required')
    if a.train_material_readouts_only and a.train_surface_temporal_only:p.error('Choose one readout calibration scope')
    if a.scene_cache_capacity<1:p.error('Positive scene cache capacity required')
    if (a.temporal_consistency_weight or a.surface_curvature_weight or a.volume_worst_weight or a.volume_head_learning_rate is not None) and not a.direct_response:p.error('New direct losses/readout rate require direct-response training')
    if not math.isfinite(a.continuous_replay_weight) or a.continuous_replay_weight<=0:p.error('Positive finite continuous replay weight required')
    if (a.preflight_official_only or a.preflight_demo) and (not a.preflight or not a.official_manifest):
        p.error('Official-only/subset checks require --preflight and --official-manifest')
    if not 0<a.learning_rate<1:p.error('A positive finite learning rate below one required')
    if not 0<a.head_learning_rate<1 or (a.material_head_learning_rate is not None and not 0<a.material_head_learning_rate<1):
        p.error('Positive finite readout learning rates below one required')
    if a.volume_head_learning_rate is not None and not 0<a.volume_head_learning_rate<1:p.error('Positive volume readout rate required')
    if a.volume_gain_learning_rate is not None and not 0<a.volume_gain_learning_rate<1:p.error('Positive volume gain rate required')
    if a.background_replay_every<0 or not 1<=a.background_replay_hops<=8 or (a.background_replay_every and not a.continuous_replay):
        p.error('Background robot replay requires a continuous primary and a bounded horizon')
    if (not 1<=a.continuous_auxiliary_hops<=24 or len(set(a.continuous_auxiliary))!=len(a.continuous_auxiliary)
        or a.continuous_auxiliary and not a.continuous_replay):p.error('Distinct continuous auxiliary tracks and a primary are required')
    if a.recovery_interval<1 or a.preflight and a.resume:p.error('Positive recovery interval and training-only resume required')
    if a.self_contact_capacity is not None and a.self_contact_capacity<1:p.error('Positive complete self-contact row capacity required')
    import hashlib
    snapshot=a.output/'implementation_snapshot';snapshot.mkdir()
    source_files=[Path(__file__),*(ROOT/'src/wp_vbd').glob('*.py')]
    source_hashes={}
    for source in source_files:
        relative=source.resolve().relative_to(ROOT)
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);source_hashes[str(relative)]=hashlib.sha256(target.read_bytes()).hexdigest()
    (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.augmentation_data import load_reference,advance,FAMILIES
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,clip_gradient_norm_fp64
    from wp_vbd.multirate_objective import RolloutObjective
    from wp_vbd.multirate_window import inputs_for_span
    from checkpoint_storage import atomic_save
    from wp_vbd.full_demo_course import select_timeline_plan,device_window
    from wp_vbd.supervised_step import advance_reference_span
    ownership=claim_cuda(a.device,ROOT);budget=GpuBudget(a.device,a.gpu_memory_gib)
    budget.trim_unused_cache=True
    torch.set_num_threads(1);torch.manual_seed(20261119);torch.use_deterministic_algorithms(True)
    rng=random.Random(20261119)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    collection=json.loads(a.collection.read_text())
    if collection['newton_sha']!=newton_revision():raise ValueError('Teacher source revision changed')
    train=[r for r in collection['scenes'] if r['split']=='training']
    dev=[r for r in collection['scenes'] if r['split']=='development']
    if not a.preflight and (len(train)<300 or len(dev)<30):raise ValueError('At least 300 independent training and 30 development trajectories required')
    if a.one_epoch:a.updates=(len(train)+1)//2
    official=[];official_audit=None
    if a.official_manifest:
        import hashlib
        official_audit=json.loads(a.official_manifest.read_text());official=official_audit['scenes']
        scope=json.loads((ROOT/'configs/pure_vbd_demo_scope.json').read_text())
        declared={r.get('demo') for r in official};allowed=set(scope['target_demos'])
        subset_probe=bool(a.preflight and a.preflight_demo)
        if (official_audit['newton_sha']!=newton_revision() or declared-allowed or
            (not subset_probe and (declared!=allowed or len(official)!=42)) or
            not all(r.get('full_demo_timeline') for r in official)):
            raise ValueError('Every one of the 42 pure VBD demos needs a continuous, indexed reference')
        from prepare_full_demo_course import digest
        for row in official:
            if subset_probe and row['demo'] not in a.preflight_demo:continue
            if digest(row['path'])!=row['sha256']:raise ValueError('Official trajectory changed: '+row['dataset_id'])
        official_audit_sha=hashlib.sha256(a.official_manifest.read_bytes()).hexdigest()
    official_development_occurrence={row['dataset_id']:i%6 for i,row in enumerate(official)}
    epoch_course=None
    if a.epochs is not None:
        from wp_vbd.epoch_course import EpochCourse
        epoch_course=EpochCourse([*train,*official],a.epochs,a.epoch_batch_trajectories)
        a.updates=epoch_course.updates
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config={**(saved.get('model_config') or saved['config']['model']),
        'analytic_predictor_rounds':a.analytic_predictor_rounds,'analytic_elastic_response':True,'unroll':1,'rod_unroll':1,
        'learned_elastic_shape_direction':False,'elastic_shape_local_heads':0,
        'learned_contact_tangent_seed':False,'terminal_velocity_correction':True,'shared_terminal_velocity':True,
        'resident_static_structure':True,'frozen_residual_backward':True,'maximum_protected_columns':32}
    if a.analytic_elastic_postsolve is not None:config['analytic_elastic_postsolve']=a.analytic_elastic_postsolve
    if official:
        config.update(analytic_material_maximum_nodes=8192,analytic_material_block_solve=True)
    if a.direct_response:
        config.update(direct_state_response=True,direct_maximum_fraction=config.get('direct_maximum_fraction',.08),direct_repair_sweeps=2,
            direct_experts=0,checkpoint_relation_ffn_rows=2048,direct_feature_contract_version=2,
            direct_feature_backward='frozen_first_order_and_contact_history_rows',
            gpu_resident_state=False,resident_state_precision='native_compatible_quantization')
        if a.excitation_gated_basis is not None:config['direct_excitation_gated_basis']=a.excitation_gated_basis
        if a.seed_preconditioned is not None:config['direct_seed_preconditioned']=a.seed_preconditioned
        if a.incremental_motion_basis is not None:config['direct_incremental_motion_basis']=a.incremental_motion_basis
        if a.material_strain_basis is not None:config['direct_material_strain_basis']=a.material_strain_basis
        if a.volume_strain_basis is not None:config['direct_volume_strain_basis']=a.volume_strain_basis
        if a.surface_temporal_readout is not None:config['direct_surface_temporal_readout']=a.surface_temporal_readout
        if a.temporal_dynamics is not None:config['direct_temporal_dynamics']=a.temporal_dynamics
        if a.positive_volume_position is not None:config['direct_positive_volume_position']=a.positive_volume_position
        if a.volume_deficit_floor is not None:config['direct_volume_deficit_floor']=a.volume_deficit_floor
        if a.independent_endpoint_velocity is not None:config['direct_independent_endpoint_velocity']=a.independent_endpoint_velocity
        if a.contact_increment_projection is not None:config['direct_contact_increment_projection']=a.contact_increment_projection
        if a.contact_friction_trust is not None:config['direct_contact_friction_trust']=a.contact_friction_trust
        if a.direct_maximum_fraction is not None:config['direct_maximum_fraction']=a.direct_maximum_fraction
        if a.direct_velocity_ratio is not None:config['direct_velocity_ratio']=a.direct_velocity_ratio
        if a.direct_global_gain_limit is not None:config['direct_global_gain_limit']=a.direct_global_gain_limit
        if config.get('direct_seed_preconditioned'):
            config['direct_feature_contract_version']=3
        if config.get('direct_excitation_gated_basis'):
            config['direct_output_contract']='excitation_gated_readout_v34'
        if config.get('direct_incremental_motion_basis'):
            config['direct_output_contract']='incremental_motion_readout_v36'
            config['direct_feature_contract_version']=4
        if config.get('direct_material_strain_basis'):
            config['direct_output_contract']='material_strain_readout_v37'
            config['direct_feature_contract_version']=5
        if config.get('direct_independent_endpoint_velocity'):
            config['direct_output_contract']='independent_endpoint_state_v38'
        if config.get('direct_volume_strain_basis'):config['direct_output_contract']='material_volume_readout_v39'
        if config.get('direct_positive_volume_position'):config['direct_output_contract']='positive_volume_deficit_readout_v39'
        if config.get('direct_surface_temporal_readout'):config['direct_output_contract']='surface_temporal_readout_v40'
        config['direct_surface_curvature_weight']=a.surface_curvature_weight
        config['direct_material_curvature_weight']=a.material_curvature_weight
        if config.get('direct_temporal_dynamics'):config['direct_output_contract']='causal_accepted_state_dynamics_v41'
        config.update(direct_temporal_consistency_weight=a.temporal_consistency_weight,direct_volume_worst_weight=a.volume_worst_weight)
        config.update(direct_anti_degradation_weight=a.anti_degradation_weight,
                      direct_contact_retention_weight=a.contact_retention_weight)
        if a.state_regret_weight or 'direct_state_regret_weight' in config:
            config['direct_state_regret_weight']=a.state_regret_weight
        if a.contact_slip_weight or 'direct_contact_slip_weight' in config:
            config['direct_contact_slip_weight']=a.contact_slip_weight
    model=MixedSolver(config).to(a.device)
    shared_parent=bool((saved.get('model_config') or saved['config']['model']).get('shared_terminal_velocity',False))
    retired=('elastic_shape_head.','contact_tangent_head.')+(() if shared_parent else ('terminal_velocity.',))
    compatible={k:v for k,v in saved['model'].items() if not k.startswith(retired)}
    missing,extra=model.load_state_dict(compatible,strict=False)
    expected_missing=set() if shared_parent else {'terminal_velocity.shared_readout.weight','terminal_velocity.shared_readout.bias'}
    if a.direct_response:expected_missing|={name for name in model.state_dict() if name.startswith('direct_response.') and name not in compatible}
    if set(missing)!=expected_missing or extra:
        raise ValueError(f'Checkpoint migration mismatch {missing}, {extra}')
    if a.reset_direct_readouts:
        for head in (model.direct_response.local,model.direct_response.velocity,
                     model.direct_response.global_gain,model.direct_response.step_scale):
            torch.nn.init.zeros_(head[-1].weight);torch.nn.init.zeros_(head[-1].bias)
    del saved,compatible
    if a.train_material_readouts_only and not (a.direct_response and model.direct_response.material_strain):
        p.error('Material readout-only training requires the material strain architecture')
    if a.train_surface_temporal_only and not (a.direct_response and model.direct_response.surface_time):p.error('Surface calibration requires the surface temporal readout')
    for name,param in model.named_parameters():
        prefixes=('protected_response.hierarchy.','direct_response.') if a.direct_response else ('protected_response.','terminal_velocity.','shared_material_head.')
        if a.train_material_readouts_only:prefixes=('direct_response.material_local.','direct_response.material_velocity.','direct_response.volume_local.','direct_response.volume_velocity.','direct_response.volume_gain')
        if a.train_surface_temporal_only:prefixes=('direct_response.surface_position.','direct_response.surface_velocity.')
        param.requires_grad_(name.startswith(prefixes))
        if a.freeze_volume_gate and name=='direct_response.volume_gain':param.requires_grad_(False)
        if a.freeze_spatial_encoder and name.startswith('protected_response.hierarchy.') and not name.startswith('protected_response.hierarchy.decoder.'):
            param.requires_grad_(False)
    model.step_saved_tensors_on_cpu=False;model.protected_response.checkpoint_inputs_on_cpu=False
    parameters=[p for p in model.parameters() if p.requires_grad]
    if a.direct_response:
        groups=[]
        temporal_parameters=[p for n,p in model.direct_response.named_parameters() if p.requires_grad and n.startswith('temporal.')]
        if a.temporal_learning_rate is not None and not temporal_parameters:p.error('Temporal rate requires trainable temporal dynamics')
        if temporal_parameters:groups.append({'params':temporal_parameters,'lr':a.temporal_learning_rate or a.head_learning_rate})
        volume_names=('volume_local.','volume_velocity.','volume_node_adapter.','volume_relation_adapter.','volume_gain')
        gain=[p for n,p in model.direct_response.named_parameters() if p.requires_grad and n=='volume_gain']
        if a.volume_gain_learning_rate is not None and not gain:p.error('Gain rate requires a trainable positive-volume gate')
        if gain:groups.append({'params':gain,'lr':a.volume_gain_learning_rate or a.volume_head_learning_rate or a.head_learning_rate})
        volume_parameters=[p for n,p in model.direct_response.named_parameters() if p.requires_grad and n.startswith(volume_names) and n!='volume_gain']
        if a.volume_head_learning_rate is not None and not volume_parameters:p.error('Volume rate requires volume readout')
        if volume_parameters:groups.append({'params':volume_parameters,'lr':a.volume_head_learning_rate or a.material_head_learning_rate or a.head_learning_rate})
        if a.material_head_learning_rate is not None:
            if not model.direct_response.material_strain:p.error('Material readout rate requires the material strain contract')
            extra_names=('material_local.','material_velocity.','strain_node_adapter.','strain_relation_gain')
            groups.extend([{'params':[p for n,p in model.direct_response.named_parameters() if p.requires_grad and not n.startswith(extra_names+volume_names+('temporal.',))],'lr':a.head_learning_rate},
                {'params':[p for n,p in model.direct_response.named_parameters() if p.requires_grad and n.startswith(extra_names)],'lr':a.material_head_learning_rate}])
        else:groups.append({'params':[p for n,p in model.direct_response.named_parameters() if p.requires_grad and not n.startswith(volume_names+('temporal.',))],'lr':a.head_learning_rate})
        groups.append({'params':[p for p in model.protected_response.hierarchy.parameters() if p.requires_grad],'lr':a.learning_rate})
        optimizer=torch.optim.AdamW(groups,weight_decay=1e-6)
    else:
        optimizer=torch.optim.AdamW(parameters,lr=a.learning_rate,weight_decay=1e-6)
    epoch_base_lrs=[group['lr'] for group in optimizer.param_groups]
    cache=OrderedDict();official_cache=OrderedDict();coverage=Counter();samples=[];validation=[];rejects=[]
    official_coverage=Counter();official_gradient_coverage=Counter();timeline_coverage={}
    report={'status':'RUNNING','architecture':model.architecture_id,'model_config':config,'completed_updates':0,
        'training_trajectories':len(train),'development_trajectories':len(dev),'trainable_parameters':sum(p.numel() for p in parameters),
        'native_teacher_calls':collection['native_vbd_steps'],'native_solver_calls_in_learning':0,
        'host_activation_offload':False,'dataset_residency':f'Selected cached trajectories on device; bounded {a.scene_cache_capacity}-scene cache; full demos CPU plus one uploaded window',
        'scene_cache_capacity':a.scene_cache_capacity,
        'rollout_horizons':dict(augmentation=a.rollout_hops or (2 if a.direct_response else 'one normally; two every tenth update'),
            robot=a.replay_hops,official='Indexed manifest horizon',development=2),
        'readout_reset_at_phase_start':a.reset_direct_readouts,
        'plateau_requires_full_augmentation':a.plateau_require_full_augmentation,
        'training_samples':samples,'validation':validation,'rejections':rejects,
        'robot_replay_hops':a.replay_hops,'robot_replay_every_updates':a.replay_every,
        'robot_phase_balancing':a.balance_robot_phases,
        'learning_rate':a.learning_rate,
        'official_training_window_policy':'initial_middle_terminal_hold_v2',
        'reference_self_contact_capacity_override':a.self_contact_capacity,
        'implementation_snapshot_manifest_sha256':hashlib.sha256((a.output/'implementation_snapshot_manifest.json').read_bytes()).hexdigest(),
        'trajectory_coverage':coverage,'source_checkpoint':str(a.checkpoint),'newton_sha':newton_revision()}
    if official:
        report.update(official_manifest=str(a.official_manifest.resolve()),official_manifest_sha256=official_audit_sha,
            official_demo_target_count=42,official_demo_microbatches=official_coverage,
            official_positive_gradient_microbatches=official_gradient_coverage,
            official_timeline_bins=timeline_coverage,official_per_update=a.official_per_update,
            official_reference_storage='CPU trajectories, bounded 2-scene cache; only chosen autonomous window uploaded once; scene geometry resident in cache',
            official_recorded_reference_steps=sum(r['timeline_provenance']['teacher_states']-1 for r in official),
            coverage_scope='Counters record successful finite gradient microbatches. Per-update changed shared weight probes are recorded separately.')
    def write(force=False):
        heartbeat=dict(status=report['status'],completed_updates=report['completed_updates'],updates_target=a.updates,
            epochs_target=a.epochs,completed_epochs=(report['completed_updates']//epoch_course.batches_per_epoch if epoch_course else None),
            current_epoch=((min(report['completed_updates'],a.updates-1)//epoch_course.batches_per_epoch+1) if epoch_course else None),
            unix_time=time.time(),pid=os.getpid(),last_loss=samples[-1]['loss'] if samples else None,
            last_update_seconds=samples[-1]['seconds'] if samples else None,
            recent_mean_update_seconds=sum(s['seconds'] for s in samples[-20:])/len(samples[-20:]) if samples else None,
            latest_complete_epoch=report.get('epoch_coverage',[])[-1:] or None)
        htmp=a.output/'heartbeat.tmp';htmp.write_text(json.dumps(heartbeat)+'\n');htmp.replace(a.output/'heartbeat.json')
        if not force and report['status']=='RUNNING' and report['completed_updates']%a.report_interval:return
        report['gpu']=budget.report();tmp=a.output/'training.tmp';tmp.write_text(json.dumps(report,indent=2,default=str)+'\n');tmp.replace(a.output/'training.json')
    def forbid(*args,**kwargs):raise AssertionError('No native dynamics during supervised learning')
    # Asset rebuilders inspect the original constructor signature. Preserve it.
    import functools
    def forbidden_constructor(original):
        @functools.wraps(original)
        def guard(*args,**kwargs):return forbid(*args,**kwargs)
        return guard
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbidden_constructor(cls.__init__);cls.step=forbid
    def load(row):
        key=row['dataset_id']
        storage=official_cache if row.get('full_demo_timeline') else cache
        if key in storage:storage.move_to_end(key);return storage[key]
        while len(storage)>=(2 if row.get('full_demo_timeline') else a.scene_cache_capacity):storage.popitem(last=False)
        if row['loader']=='augmentation':scene,states=load_reference(row['path'],wp,newton,a.device,state_device=a.device)
        else:
            from wp_vbd.multirate_data import load_reference as original
            runtime_row=row
            if row['loader'] in ('self','elastic_rod') and a.self_contact_capacity is not None:
                runtime_row={**row,'self_contact_max_rows':max(a.self_contact_capacity,row.get('self_contact_max_rows',200000))}
            scene,states=original(runtime_row,wp,newton,a.device)
            if not row.get('full_demo_timeline'):states={k:t.to(a.device) for k,t in states.items()}
        scene.metadata.update(compact_numerical_diagnostics=True,elastic_shape_response=True)
        if scene.metadata.get('training_schema')=='authored_franka_substep_reference_v310':scene.metadata['separate_coarse_ray_step']=False
        if scene.metadata['contract']=='elastic_surface_joint_contact_v38':scene.metadata['joint_tree_coarse_modes']='scalar_tree_twelve_columns_v307'
        if a.direct_response:
            from wp_vbd.direct_objective import DirectObjective
            objective=DirectObjective(scene,anti_degradation_weight=a.anti_degradation_weight,
                contact_retention_weight=a.contact_retention_weight,state_regret_weight=a.state_regret_weight,
                contact_slip_weight=a.contact_slip_weight,volume_worst_weight=a.volume_worst_weight)
        else:objective=RolloutObjective(scene)
        storage[key]=(scene,states,objective);return storage[key]
    continuous={}
    def curvature_value(objective,value,path,targets,intervals,terms):
        if a.material_curvature_weight and len(path)>=3:
            curvature=objective.surface_curvature(path[-3:],targets[-3:],intervals[-2:],include_volume=True)
            terms.append(curvature.detach());value=value+a.material_curvature_weight*curvature
        if a.surface_curvature_weight and len(path)>=3:
            curvature=objective.surface_curvature(path[-3:],targets[-3:],intervals[-2:])
            terms.append(curvature.detach());value=value+a.surface_curvature_weight*curvature
        return value
    def continuous_rollout(row,scene,states,objective,hops,reference_dt):
        from wp_vbd.multirate_data import advance as original
        # Native cloth has exact h=1/180 endpoints; other grids retain the
        # nearest real integer span and report its actual physical duration.
        stride=max(1,round((1/180)/reference_dt));key=row['dataset_id']
        saved=continuous.get(key);count=len(states['x'])
        if saved is None or saved['index']>=count-1:
            current=select(states,slice(0,1));start=0
            cycles=0 if saved is None else saved['cycles']
            initialization=True
        else:
            current=saved['state'].detach();start=saved['index'];cycles=saved['cycles'];initialization=False
        offset=start;losses=[];temporal_losses=[];repairs=[];network_rounds=0
        path=[current];targets=[select(states,slice(start,start+1))];durations=[];curvature_terms=[]
        for hop in range(hops):
            length=min(stride,count-1-offset)
            if length<=0:break
            previous=current;previous_target=select(states,slice(offset,offset+1))
            def step(state,actions,dt):return original(model,row,scene,state,actions,dt,wp)
            current,info,repair=advance_reference_span(current,states,offset,length,reference_dt,step,
                maximum_attempts=3,maximum_split_depth=1)
            if 'regression_attempts' in info:repair['owned_physical_attempts']=info['regression_attempts']
            target=select(states,slice(offset+length,offset+length+1))
            value,_,_=objective(current,target,info)
            path.append(current);targets.append(target);durations.append(length*reference_dt)
            value=curvature_value(objective,value,path,targets,durations,curvature_terms)
            if a.temporal_consistency_weight:
                temporal=objective.temporal_consistency(current,target,previous,previous_target,length*reference_dt)
                value=value+a.temporal_consistency_weight*temporal;temporal_losses.append(temporal.detach())
            value=value+a.direct_supervision_weight*objective.proposal_supervision(
                info['direct_proposal'],target,info['direct_seed_pose'])
            losses.append(value);repairs.append(repair);network_rounds+=repair['neural_rounds'];offset+=length
            if a.detach_rollout_state:current=current.detach();path[-1]=current
        value=sum(losses)/len(losses)
        if not bool(torch.isfinite(value)):raise ValueError('Nonfinite continuous replay loss')
        if offset==count-1:cycles+=1
        # Commit only after this complete window succeeds. The next optimizer
        # update starts from the detached STUDENT state, never a teacher reset.
        continuous[key]={'state':current.detach(),'index':offset,'cycles':cycles}
        return value,dict(hops=len(losses),start=start,end=offset,stride=stride,dt=stride*reference_dt,
            neural_rounds=network_rounds,robot_phase='continuous_episode',
            continuous_episode_cycles=cycles,teacher_initialization=initialization,
            temporal_consistency_loss=float(torch.stack(temporal_losses).mean()) if temporal_losses else None,
            surface_curvature_loss=float(torch.stack(curvature_terms).mean()) if curvature_terms else None,
            causal_history_burnin_calls=0,history_burnin_start=None,adaptive_repairs=repairs)

    def rollout(row,training=True,hops=None):
        material_before=getattr(model,'_analytic_material_total_solves',0)
        loaded_at=time.perf_counter()
        scene,states,objective=load(row);load_seconds=time.perf_counter()-loaded_at
        count=len(states['x']);reference_dt=row.get('reference_dt',scene.metadata['dt'])
        if training and row['dataset_id'] in (a.continuous_replay,*a.continuous_auxiliary):
            return continuous_rollout(row,scene,states,objective,hops or a.replay_hops or 8,reference_dt)
        if row.get('full_demo_timeline'):
            occurrence=coverage[row['dataset_id']] if training else official_development_occurrence[row['dataset_id']]
            plan=select_timeline_plan(row['multirate'],occurrence,development=not training,
                complete_motion_sampling=training)
            start=plan['start'];span=sum(plan['strides'])
            window=device_window(states,start,span,a.device)
            current=select(window,slice(0,1));losses=[];temporal_losses=[];network_rounds=0;offset=0;repairs=[]
            path=[current];targets=[select(window,slice(0,1))];durations=[];curvature_terms=[]
            for stride,duration in zip(plan['strides'],plan['durations']):
                previous=current;previous_target=select(window,slice(offset,offset+1))
                from wp_vbd.multirate_data import advance as original
                def step(state,actions,dt):return original(model,row,scene,state,actions,dt,wp)
                current,info,repair=advance_reference_span(current,window,offset,stride,reference_dt,step,maximum_attempts=3 if a.direct_response else 15,maximum_split_depth=1 if a.direct_response else None)
                repairs.append(repair)
                target=select(window,slice(offset+stride,offset+stride+1))
                value,terms,metrics=objective(current,target,info)
                path.append(current);targets.append(target);durations.append(duration)
                value=curvature_value(objective,value,path,targets,durations,curvature_terms)
                if a.temporal_consistency_weight:
                    temporal=objective.temporal_consistency(current,target,previous,previous_target,duration)
                    value=value+a.temporal_consistency_weight*temporal;temporal_losses.append(temporal.detach())
                if training and a.direct_response:
                    proposal_loss=objective.proposal_supervision(info['direct_proposal'],target,info.get('direct_seed_pose'))
                    value=value+a.direct_supervision_weight*proposal_loss
                if training and not a.direct_response and 'shared_material_supervision' in info:value=value+config.get('shared_material_supervision_weight',0.)*info['shared_material_supervision']
                losses.append(value)
                network_rounds+=repair['neural_rounds']
                offset+=stride
                if training and a.detach_rollout_state:current=current.detach();path[-1]=current
            return sum(losses)/len(losses),{'hops':len(losses),'start':start,'strides':plan['strides'],
                'durations':plan['durations'],'neural_rounds':network_rounds,'phase_bin':plan['phase_bin'],
                'teacher_end':start+span,'reference_seconds':row['timeline_provenance']['physical_seconds'],
                'demo':row['demo'],'robot_phase':None,
                'reference_load_seconds':load_seconds,
                'temporal_consistency_loss':float(torch.stack(temporal_losses).mean()) if temporal_losses else None,
                'surface_curvature_loss':float(torch.stack(curvature_terms).mean()) if curvature_terms else None,
                'adaptive_repairs':repairs,
                'material_reduced_solves':getattr(model,'_analytic_material_total_solves',0)-material_before}
        hops=(1 if training and not a.preflight else 2) if hops is None else hops
        # Two autonomous student hops, mixed physical durations. No reset to
        # teacher state between hops; source inputs remain on device.
        qualified=row.get('multirate',{}).get('training' if training else 'development',{}).get('windows',[])
        if training:
            options=(1,) if row['loader']=='robot_regression' else (1,1,2,3) if row['loader']=='augmentation' else (3,4,10)
            if qualified:
                longest=max(sum(plan['strides']) for plan in qualified)
                options=tuple(stride for stride in options if hops*stride<=longest)
                if not options:raise RuntimeError('Requested autonomous horizon exceeds qualified reference windows')
            stride=rng.choice(options)
        else:
            stride=1 if row['loader']=='robot_regression' else (1,2,3)[row.get('seed',0)%3] if row['loader']=='augmentation' else 4
        start=rng.randrange(max(1,count-hops*stride-1)) if training else max(0,min(count-hops*stride-1,count//2))
        phase=None
        eligible=[plan for plan in qualified if sum(plan['strides'])>=hops*stride]
        if qualified:
            if not eligible:raise RuntimeError('Requested autonomous horizon exceeds qualified reference windows')
            start=(rng.choice(eligible) if training else eligible[len(eligible)//2])['start']
            if training and row.get('cycle_qualified_starts'):start=eligible[coverage[row['dataset_id']]%len(eligible)]['start']
        if not training and 'fixed_start' in row:start=int(row['fixed_start'])
        if training and a.balance_robot_phases and scene.metadata.get('training_schema')=='authored_franka_substep_reference_v310':
            origin=scene.metadata['source_run']['initial_command_time']
            choices=[]
            for label,lower,upper in [('pinch',1.3,2.1),('lift',2.1,3.3),('hold',3.3,3.8),('release',3.8,4.5)]:
                first=max(0,int(round((lower-origin)/reference_dt)))
                last=min(count-hops*stride-1,int(round((upper-origin)/reference_dt))-hops*stride)
                if last>=first:
                    starts=[plan['start'] for plan in eligible if first<=plan['start']<=last] if qualified else None
                    if starts or not qualified:choices.append((label,first,last,starts))
            if choices:
                phase,first,last,starts=rng.choice(choices)
                start=rng.choice(starts) if starts else rng.randint(first,last)
        burnin_calls=0
        warm_start=start
        if a.direct_response and (scene.metadata.get('surface_tangent_memory',False) or a.temporal_warmup_hops):
            warm_stride=max(1,round((1/180)/reference_dt))
            warm_start=max(0,start-max(row.get('history_warmup_hops',8),a.temporal_warmup_hops)*warm_stride)
            warm_start=start-((start-warm_start)//warm_stride)*warm_stride
        current=select(states,slice(warm_start,warm_start+1))
        if warm_start<start:
            from wp_vbd.multirate_data import advance as original
            with torch.no_grad():
                for j in range(warm_start,start,warm_stride):
                    warm_actions=inputs_for_span(states,j,warm_stride,durations=[reference_dt]*warm_stride)
                    if row['loader']=='augmentation':current,warm_info=advance(model,scene,current,warm_actions,warm_stride*reference_dt,wp)
                    else:current,warm_info=original(model,row,scene,current,warm_actions,warm_stride*reference_dt,wp)
                    if not bool(warm_info['accepted'].all()):raise RuntimeError('Rejected causal history burn-in')
                    burnin_calls+=1
            current=current.detach()
        losses=[];temporal_losses=[];network_rounds=0
        path=[current];targets=[select(states,slice(start,start+1))];durations=[];curvature_terms=[]
        for hop in range(hops):
            j=start+hop*stride
            previous=current;previous_target=select(states,slice(j,j+1))
            actions=inputs_for_span(states,j,stride,durations=[reference_dt]*stride)
            if row['loader']=='augmentation':current,info=advance(model,scene,current,actions,stride*reference_dt,wp)
            else:
                from wp_vbd.multirate_data import advance as original
                current,info=original(model,row,scene,current,actions,stride*reference_dt,wp)
            if not bool(info['accepted'].all()):raise RuntimeError('Rejected student proposal')
            target=select(states,slice(j+stride,j+stride+1))
            value,terms,metrics=objective(current,target,info)
            path.append(current);targets.append(target);durations.append(stride*reference_dt)
            value=curvature_value(objective,value,path,targets,durations,curvature_terms)
            if a.temporal_consistency_weight:
                temporal=objective.temporal_consistency(current,target,previous,previous_target,stride*reference_dt)
                value=value+a.temporal_consistency_weight*temporal;temporal_losses.append(temporal.detach())
            if training and a.direct_response:
                proposal_loss=objective.proposal_supervision(info['direct_proposal'],target,info.get('direct_seed_pose'))
                value=value+a.direct_supervision_weight*proposal_loss
            if training and not a.direct_response and 'shared_material_supervision' in info:value=value+config.get('shared_material_supervision_weight',0.)*info['shared_material_supervision']
            losses.append(value)
            network_rounds+=sum(r.get('phase')=='neural_correction' for r in info['iterations'])
            if training and a.detach_rollout_state:current=current.detach();path[-1]=current
        return sum(losses)/hops,{'hops':hops,'start':start,'stride':stride,'dt':stride*reference_dt,
            'neural_rounds':network_rounds,'robot_phase':phase,
            'causal_history_burnin_calls':burnin_calls,'history_burnin_start':warm_start,
            'reference_load_seconds':load_seconds,
            'temporal_consistency_loss':float(torch.stack(temporal_losses).mean()) if temporal_losses else None,
            'surface_curvature_loss':float(torch.stack(curvature_terms).mean()) if curvature_terms else None,
            'material_reduced_solves':getattr(model,'_analytic_material_total_solves',0)-material_before}
    chosen_dev=[next((r for r in dev if r['family']==family),None) for family in FAMILIES]
    if a.direct_response and a.replay_manifest:
        chosen_dev += json.loads(a.replay_manifest.read_text()).get('development',[])
    if a.preflight:chosen_dev=[]
    def validate(step,full=False,force_official=False):
        model.eval();rows=[]
        with torch.no_grad():
            for row in (dev if full else chosen_dev):
                if row is None:continue
                try:
                    value,detail=rollout(row,False)
                    number=float(value)
                    if not math.isfinite(number):raise RuntimeError('Nonfinite development loss')
                    rows.append({'dataset':row['dataset_id'],'loss':number,'detail':detail})
                except RuntimeError as error:rows.append({'dataset':row['dataset_id'],'rejected':str(error)})
        validation.append({'update':step,'suite':'all_30_held_out' if full else 'fixed_10_development','windows':rows});write(force=True)
        if (official and not a.preflight and not full and
            (force_official or (step==0 and a.initial_official_validation) or
             (step>0 and step%a.official_validation_interval==0) or step==a.updates)):
            official_results=[]
            with torch.no_grad():
                for row in official:
                    try:
                        value,detail=rollout(row,False)
                        number=float(value)
                        if not math.isfinite(number):raise RuntimeError('Nonfinite official development loss')
                        official_results.append({'dataset':row['dataset_id'],'demo':row['demo'],'loss':number,'detail':detail})
                    except RuntimeError as error:
                        official_results.append({'dataset':row['dataset_id'],'demo':row['demo'],'rejected':str(error)})
            validation.append({'update':step,'suite':'fixed_42_official_temporal_development',
                'scope':'Same 42 fixed reserved windows at every comparison; temporal development of seen assets only',
                'windows':official_results});write(force=True)
    replay=[];background=[];auxiliary=[]
    if a.replay_manifest:
        replay=[r for r in json.loads(a.replay_manifest.read_text())['scenes'] if r['loader'] in ('surface','robot_cloth','robot_regression') and r.get('split')!='development']
        if official:
            official_demos={row['demo'] for row in official}
            duplicates=[row['dataset_id'] for row in replay if row.get('demo') in official_demos]
            replay=[row for row in replay if row.get('demo') not in official_demos]
            report['replay_excluded_duplicate_official_datasets']=duplicates
        report['active_replay_datasets']=[row['dataset_id'] for row in replay]
    if a.continuous_replay:
        if a.continuous_replay not in {row['dataset_id'] for row in replay}:raise ValueError('Continuous replay dataset is absent')
        if set(a.continuous_auxiliary)-{row['dataset_id'] for row in replay}:raise ValueError('Continuous auxiliary data absent')
        if a.continuous_replay in a.continuous_auxiliary:raise ValueError('Primary and auxiliary tracks must be distinct')
        auxiliary=[row for row in replay if row['dataset_id'] in a.continuous_auxiliary]
        if a.background_replay_every:
            background=[row for row in replay if row['dataset_id'] not in (a.continuous_replay,*a.continuous_auxiliary)]
            background=[row for row in background for _ in range(int(row.get('replay_priority',1)))]
        replay=[row for row in replay if row['dataset_id']==a.continuous_replay]
        report['active_replay_datasets']=[a.continuous_replay]
        report['continuous_replay_dataset']=a.continuous_replay
        report['background_replay_schedule']=[row['dataset_id'] for row in background]
        report['continuous_auxiliary_datasets']=a.continuous_auxiliary
    schedule=list(train);rng.shuffle(schedule);cursor=0
    official_schedule=[row for phase in range(max((r['multirate']['phase_bins'] for r in official),default=0))
                       for row in official if phase<row['multirate']['phase_bins']]
    official_cursor=0
    start_update=0
    def save_recovery(step,target=None):
        carried={key:{'index':value['index'],'cycles':value['cycles'],
            'state':{field:getattr(value['state'],field).detach().cpu() for field in ('x','q','v','omega')},
            'history':{k:v.detach().cpu() for k,v in (value['state'].history or {}).items()}}
            for key,value in continuous.items()}
        atomic_save({'schema':'analytic_corrector_completed_update_recovery_v1','model':model.state_dict(),
            'model_config':config,'step':step,'optimizer':optimizer.state_dict(),
            'report_json':json.dumps(report,default=str),'rng_state':rng.getstate(),
            'torch_rng_state':torch.get_rng_state(),
            'cuda_rng_state':torch.cuda.get_rng_state_all() if str(a.device).startswith('cuda') else [],
            'schedule_ids':[row['dataset_id'] for row in schedule],'cursor':cursor,'official_cursor':official_cursor,
            'collection_sha256':hashlib.sha256(a.collection.read_bytes()).hexdigest(),
            'replay_manifest_sha256':hashlib.sha256(a.replay_manifest.read_bytes()).hexdigest() if a.replay_manifest else None,
            'official_manifest_sha256':official_audit_sha if official else None,
            'continuous_replay_state':carried,
            'learning_rate':a.learning_rate},target or a.output/'recovery.pt')
    if a.resume:
        recovery=torch.load(a.resume,map_location='cpu',weights_only=True)
        expected={'model_config':config,'collection_sha256':hashlib.sha256(a.collection.read_bytes()).hexdigest(),
            'replay_manifest_sha256':hashlib.sha256(a.replay_manifest.read_bytes()).hexdigest() if a.replay_manifest else None,
            'official_manifest_sha256':official_audit_sha if official else None,'learning_rate':a.learning_rate}
        if recovery.get('schema')!='analytic_corrector_completed_update_recovery_v1' or any(recovery.get(k)!=v for k,v in expected.items()):
            raise ValueError('Recovery model, data, replay and optimizer configuration must match')
        model.load_state_dict(recovery['model'],strict=True);optimizer.load_state_dict(recovery['optimizer'])
        previous=json.loads(recovery['report_json']);start_update=recovery['step']
        if previous.get('epoch_course_digest')!=(epoch_course.digest if epoch_course else None):raise ValueError('Recovery complete epoch course changed')
        if previous.get('temporal_warmup_hops',0)!=a.temporal_warmup_hops or previous.get('cosine_warmup_epochs',0)!=a.cosine_warmup_epochs:raise ValueError('Recovery temporal context or LR schedule changed')
        if previous.get('material_readouts_only',False)!=a.train_material_readouts_only:
            raise ValueError('Recovery trainable parameter scope must match')
        if previous.get('surface_temporal_only',False)!=a.train_surface_temporal_only:raise ValueError('Recovery surface calibration scope must match')
        for name in ('detach_rollout_state','freeze_volume_gate','freeze_spatial_encoder'):
            if previous.get(name,False)!=getattr(a,name):raise ValueError('Recovery causal dynamics scope must match: '+name)
        for name in ('material_curvature_weight','temporal_learning_rate'):
            if previous.get(name,0. if name=='material_curvature_weight' else None)!=getattr(a,name):raise ValueError('Recovery causal objective/rate must match: '+name)
        if (previous.get('head_learning_rate',a.head_learning_rate)!=a.head_learning_rate or
            previous.get('material_head_learning_rate')!=a.material_head_learning_rate or
            previous.get('volume_head_learning_rate')!=a.volume_head_learning_rate or
            previous.get('volume_gain_learning_rate')!=a.volume_gain_learning_rate):
            raise ValueError('Recovery readout learning rates and parameter grouping must match')
        if (previous.get('continuous_replay_dataset')!=a.continuous_replay
                or previous.get('loss_balance_scale',0.)!=a.loss_balance_scale
                or previous.get('continuous_replay_weight',1.)!=a.continuous_replay_weight):
            raise ValueError('Recovery continuous replay and gradient weighting must match')
        if (previous.get('background_replay_schedule',[])!=[row['dataset_id'] for row in background] or
            previous.get('background_replay_every',0)!=a.background_replay_every or
            previous.get('background_replay_hops',2)!=a.background_replay_hops):
            raise ValueError('Recovery background robot replay policy must match')
        if (previous.get('continuous_auxiliary_datasets',[])!=a.continuous_auxiliary or
            previous.get('continuous_auxiliary_hops',5)!=a.continuous_auxiliary_hops):
            raise ValueError('Recovery continuous auxiliary policy must match')
        if a.continuous_replay:
            from wp_vbd.data import State
            carried=recovery.get('continuous_replay_state')
            if start_update and not carried:raise ValueError('Recovery lacks the carried student episode')
            if start_update and set(carried)!={a.continuous_replay,*a.continuous_auxiliary}:
                raise ValueError('Recovery is missing a continuous student track')
            for key,value in (carried or {}).items():
                state=State(*(value['state'][k].to(a.device) for k in ('x','q','v','omega')),
                    {k:v.to(a.device) for k,v in value['history'].items()})
                continuous[key]={'state':state,'index':value['index'],'cycles':value['cycles']}
        if previous.get('official_training_window_policy')!=report['official_training_window_policy']:
            report['training_window_policy_migration']={'previous':previous.get('official_training_window_policy','bin_beginning_v1'),
                'current':report['official_training_window_policy'],'at_completed_update':start_update,
                'scope':'Training chooses existing valid initial/middle/terminal windows; fixed development intervals and all source bytes unchanged'}
        if previous.get('reference_self_contact_capacity_override')!=a.self_contact_capacity:
            report['reference_query_capacity_migration']={'previous':previous.get('reference_self_contact_capacity_override'),
                'current':a.self_contact_capacity,'at_completed_update':start_update,
                'scope':'Capacity only: retain the same complete pairs, geometric envelope, filters, materials and source bytes; no truncated snapshot is accepted'}
        policy={'robot_replay_hops':a.replay_hops,'robot_replay_every_updates':a.replay_every,
                'robot_phase_balancing':a.balance_robot_phases,'official_per_update':a.official_per_update if official else None,
                'augmentation_rollout_hops':a.rollout_hops}
        if any(previous.get(key)!=value for key,value in policy.items()):
            raise ValueError('Recovery autonomous horizons, phase balance and optimizer sampling policy must match')
        if previous['completed_updates']!=start_update or [s['update'] for s in previous['training_samples']]!=list(range(1,start_update+1)):
            raise ValueError('Recovery requires an intact completed optimizer prefix')
        samples.extend(previous['training_samples']);validation.extend(previous['validation']);rejects.extend(previous['rejections'])
        coverage.update(previous['trajectory_coverage']);official_coverage.update(previous.get('official_demo_microbatches',{}))
        official_gradient_coverage.update(previous.get('official_positive_gradient_microbatches',{}));timeline_coverage.update(previous.get('official_timeline_bins',{}))
        by_id={row['dataset_id']:row for row in train};schedule=[by_id[key] for key in recovery['schedule_ids']]
        if sorted(recovery['schedule_ids'])!=sorted(by_id):raise ValueError('Recovery augmentation schedule changed')
        cursor=recovery['cursor'];official_cursor=recovery['official_cursor'];rng.setstate(recovery['rng_state'])
        torch.set_rng_state(recovery['torch_rng_state'])
        if str(a.device).startswith('cuda'):torch.cuda.set_rng_state_all(recovery['cuda_rng_state'])
        report.update(completed_updates=start_update,resume_from=str(a.resume.resolve()),
            resumed_prefix_updates=start_update,resumed_prefix_snapshot=previous.get('implementation_snapshot_manifest_sha256'),
            readout_reset_at_phase_start=previous.get('readout_reset_at_phase_start',False),
            selected_update=previous.get('selected_update',0),
            best_development_loss=previous.get('best_development_loss',float('inf')),
            initial_development_loss=previous.get('initial_development_loss'))
        if (a.resume.parent/'selected.pt').exists():shutil.copy2(a.resume.parent/'selected.pt',a.output/'selected.pt')
        if (a.resume.parent/'selected_recovery.pt').exists():shutil.copy2(a.resume.parent/'selected_recovery.pt',a.output/'selected_recovery.pt')
        if epoch_course:
            for point in a.resume.parent.glob('step_*.pt'):shutil.copy2(point,a.output/point.name)
            report['epoch_coverage']=previous.get('epoch_coverage',[])
        del recovery
    report.update(direct_response=a.direct_response,one_epoch=a.one_epoch,head_learning_rate=a.head_learning_rate,
        epochs_target=a.epochs,epoch_course_digest=epoch_course.digest if epoch_course else None,
        epoch_unit='Each native reference trajectory once; a causal sampled window, not every physical frame' if epoch_course else None,
        official_per_update_applied=epoch_course is None,
        epoch_batch_trajectories=a.epoch_batch_trajectories if epoch_course else None,
        trajectory_items_per_epoch=len(epoch_course.rows) if epoch_course else None,
        optimizer_updates_per_epoch=epoch_course.batches_per_epoch if epoch_course else None,
        optimizer_updates_target=a.updates,temporal_warmup_hops=a.temporal_warmup_hops,
        cosine_warmup_epochs=a.cosine_warmup_epochs,
        material_head_learning_rate=a.material_head_learning_rate,
        volume_head_learning_rate=a.volume_head_learning_rate,
        volume_gain_learning_rate=a.volume_gain_learning_rate,
        temporal_consistency_weight=a.temporal_consistency_weight,volume_worst_weight=a.volume_worst_weight,
        material_readouts_only=a.train_material_readouts_only,
        surface_temporal_only=a.train_surface_temporal_only,surface_curvature_weight=a.surface_curvature_weight,
        temporal_learning_rate=a.temporal_learning_rate,detach_rollout_state=a.detach_rollout_state,
        freeze_volume_gate=a.freeze_volume_gate,freeze_spatial_encoder=a.freeze_spatial_encoder,
        material_curvature_weight=a.material_curvature_weight,
        direct_preacceptance_supervision_weight=a.direct_supervision_weight,
        direct_anti_degradation_weight=a.anti_degradation_weight,
        direct_contact_retention_weight=a.contact_retention_weight,
        direct_contact_slip_weight=a.contact_slip_weight,
        direct_state_regret_weight=a.state_regret_weight,loss_balance_scale=a.loss_balance_scale,
        continuous_replay_weight=a.continuous_replay_weight,
        background_replay_every=a.background_replay_every,background_replay_hops=a.background_replay_hops,
        continuous_auxiliary_hops=a.continuous_auxiliary_hops,
        augmentation_rollout_hops=a.rollout_hops,
        direct_seed_mode='one_full_v32_analytic_seed' if a.direct_response else None,
        variable_step_training=True,nominal_deployment_substeps=3,
        direct_feature_vjp=config.get('direct_feature_backward'),
        augmentation_unique_target=len(train),loss_selection='fixed developer windows and complete coverage')
    best_development=report.get('best_development_loss',float('inf'));plateau=0
    if epoch_course:report.setdefault('epoch_coverage',[])
    def prune_checkpoints():
        if a.keep_recent_checkpoints is None:return
        paths=sorted(a.output.glob('step_*.pt'))
        keep={int(path.stem.split('_')[-1]) for path in paths[-a.keep_recent_checkpoints:]}
        keep.add(report.get('selected_update',0))
        positive=[]
        for row in validation:
            if row['suite']=='fixed_10_development' and row['update']>0 and row['windows'] and all('loss' in w and math.isfinite(w['loss']) for w in row['windows']):
                positive.append((sum(w['loss'] for w in row['windows'])/len(row['windows']),row['update']))
        if positive:keep.add(min(positive)[1])
        for path in paths:
            if int(path.stem.split('_')[-1]) not in keep:path.unlink()
    write()
    if not a.resume:
        validate(0)
        fixed=next(v for v in reversed(validation) if v['suite']=='fixed_10_development')
        initial=[r['loss'] for r in fixed['windows'] if 'loss' in r]
        if initial and len(initial)==len(chosen_dev):
            best_development=sum(initial)/len(initial)
            report.update(initial_development_loss=best_development,best_development_loss=best_development,selected_update=0)
            if not a.preflight:
                atomic_save({'model':model.state_dict(),'model_config':config,'step':0,
                    'architecture':model.architecture_id,'training_summary':{'development_loss':best_development,'role':'Initial migrated control, not a trained repair'}},a.output/'selected.pt')
    if not a.preflight:
        save_recovery(start_update)
        if not a.resume and report.get('selected_update')==0:save_recovery(0,a.output/'selected_recovery.pt')
    try:
        preflight_schedule=[*train,*official]
        if a.preflight_official_only:preflight_schedule=list(official)
        if a.preflight_demo:
            requested=set(a.preflight_demo)
            if requested-{r.get('demo') for r in official}:raise ValueError('Unknown requested preflight demo')
            preflight_schedule=[row for row in official if row['demo'] in requested]
        for update in range(start_update+1,(len(preflight_schedule) if a.preflight else a.updates)+1):
            began=time.perf_counter();optimizer.zero_grad(set_to_none=True);model.train();details=[]
            if epoch_course:
                from wp_vbd.epoch_course import cosine_scale
                scale=cosine_scale(update,a.updates,a.cosine_warmup_epochs*epoch_course.batches_per_epoch)
                for parameter_group,base_lr in zip(optimizer.param_groups,epoch_base_lrs):parameter_group['lr']=base_lr*scale
            group=[]
            if a.preflight:
                group=[preflight_schedule[update-1]]
            elif epoch_course:
                group,epoch_index,epoch_batch=epoch_course.group(update)
            else:
                for micro in range(2):
                    if cursor==len(schedule):rng.shuffle(schedule);cursor=0
                    group.append(schedule[cursor]);cursor+=1
                if replay and update%a.replay_every==0:group.append(replay[(update//a.replay_every-1)%len(replay)])
                group.extend(auxiliary)
                if background and update%a.background_replay_every==0:
                    group.append(background[(update//a.background_replay_every-1)%len(background)])
                for micro in range(a.official_per_update if official else 0):
                    group.append(official_schedule[official_cursor%len(official_schedule)]);official_cursor+=1
            for row in group:
                for retry in range(8):
                    try:
                        hops=(a.continuous_auxiliary_hops if row in auxiliary else
                              a.background_replay_hops if row in background else
                              a.rollout_hops if row['loader']=='augmentation' and a.rollout_hops else
                              a.replay_hops if row['loader']!='augmentation' and a.replay_hops else
                              (2 if a.direct_response or update%10==0 or a.preflight else 1))
                        value,detail=rollout(row,hops=hops);break
                    except RuntimeError as error:
                        rejects.append({'update':update,'dataset':row['dataset_id'],'error':str(error)})
                        if row.get('full_demo_timeline') or 'out of memory' in str(error).lower() or retry==7:raise
                if not bool(torch.isfinite(value)):raise ValueError('Nonfinite loss')
                probes={name:param for name,param in model.named_parameters() if name in (
                    'protected_response.hierarchy.decoder.0.query.weight','direct_response.temporal.output.weight',
                    'direct_response.temporal.reads.0.key_value.weight','direct_response.temporal.project.1.weight',
                    'protected_response.hierarchy.encoder.0.query.weight',
                    'protected_response.coarse_response.readout.weight',
                    'terminal_velocity.shared_readout.weight','direct_response.local.1.weight','direct_response.velocity.1.weight',
                    'direct_response.material_local.1.weight','direct_response.material_velocity.1.weight',
                    'direct_response.volume_local.1.weight','direct_response.volume_velocity.1.weight','direct_response.volume_gain',
                    'direct_response.surface_position.1.weight','direct_response.surface_velocity.1.weight')}
                before={name:None if param.grad is None else param.grad.detach().clone() for name,param in probes.items()}
                gradient_weight=(a.loss_balance_scale/(a.loss_balance_scale+value.detach())
                                 if a.loss_balance_scale else value.new_ones(()))
                sampling_weight=a.continuous_replay_weight if row['dataset_id']==a.continuous_replay else 1.
                group_weight=sum(a.continuous_replay_weight if r['dataset_id']==a.continuous_replay else 1. for r in group)
                if value.requires_grad:(value*gradient_weight*sampling_weight/group_weight).backward()
                else:detail['no_trainable_path']=True
                detail['window_gradient_weight']=float(gradient_weight)
                detail['sampling_weight']=sampling_weight
                detail['microbatch_gradient_probes']={name:float((param.grad if before[name] is None else param.grad-before[name]).norm())
                    for name,param in probes.items() if param.grad is not None}
                detail['positive_measured_gradient']=any(v>0 for v in detail['microbatch_gradient_probes'].values())
                coverage[row['dataset_id']]+=1
                if row.get('full_demo_timeline'):
                    official_coverage[row['demo']]+=1
                    if detail['positive_measured_gradient']:official_gradient_coverage[row['demo']]+=1
                    bins=timeline_coverage.setdefault(row['demo'],{})
                    key=str(detail['phase_bin']);bins[key]=bins.get(key,0)+1
                details.append({'dataset':row['dataset_id'],'loss':float(value.detach()),**detail});del value
            norm=(clip_gradient_norm_fp64(parameters,1.) if any(p.grad is not None for p in parameters)
                  else torch.zeros((),device=a.device,dtype=torch.float64))
            zero_gradient=float(norm)==0
            if not bool(torch.isfinite(norm)) or zero_gradient and epoch_course is None:raise ValueError('Missing shared supervision gradient')
            active_probes=[(name,param) for name,param in probes.items() if param.grad is not None]
            probe_name,probe_parameter=(max(active_probes,key=lambda item:float(item[1].grad.abs().max())) if active_probes
                else next((name,param) for name,param in model.named_parameters() if param.requires_grad))
            probe_index=int(probe_parameter.grad.abs().flatten().argmax()) if probe_parameter.grad is not None else 0
            probe_before=float(probe_parameter.detach().flatten()[probe_index])
            if not a.preflight and not zero_gradient:
                optimizer.step()
                if model.direct_response is not None:model.direct_response.project_parameters()
            changed=bool(float(probe_parameter.detach().flatten()[probe_index])!=probe_before)
            shared_probe={name:float(param.grad.norm()) for name,param in model.protected_response.named_parameters()
                if param.grad is not None and (name.endswith('coarse_response.readout.weight') or name.endswith('encoder.0.query.weight') or name.endswith('decoder.0.query.weight'))}
            samples.append({'update':update,'shared_gradient_probes':shared_probe,'loss':sum(d['loss'] for d in details)/len(details),
                'gradient_norm':float(norm),'microbatches':details,'seconds':time.perf_counter()-began})
            if epoch_course:
                samples[-1].update(epoch=epoch_index,batch_in_epoch=epoch_batch,learning_rate_scale=scale,zero_gradient_noop=zero_gradient)
                report['completed_epochs']=update//epoch_course.batches_per_epoch
                if epoch_batch==epoch_course.batches_per_epoch:
                    report['epoch_coverage'].append(epoch_course.audit(epoch_index,samples[-epoch_course.batches_per_epoch:]))
            if model.direct_response is not None and model.direct_response.positive_volume:
                samples[-1]['volume_gate']=float(model.direct_response.volume_gain.detach())
            samples[-1]['actual_shared_weight_probe_changed']=changed
            samples[-1]['changed_weight_probe_parameter']=probe_name
            report['completed_updates']=0 if a.preflight else update;budget.observe();write()
            print(json.dumps(samples[-1]),flush=True)
            if not a.preflight and (update%a.validation_interval==0 or update==a.updates):
                validate(update)
                fixed=next(v for v in reversed(validation) if v['suite']=='fixed_10_development')
                values=[r['loss'] for r in fixed['windows'] if 'loss' in r]
                score=sum(values)/len(values) if len(values)==len(chosen_dev) else float('inf')
                if score<best_development*.995:
                    best_development=score;plateau=0;report['selected_update']=update
                    report['best_development_loss']=score
                    atomic_save({'model':model.state_dict(),'model_config':config,'step':update,
                        'architecture':model.architecture_id,'training_summary':{'development_loss':score,'coverage':dict(coverage)}},a.output/'selected.pt')
                    save_recovery(update,a.output/'selected_recovery.pt')
                else:plateau+=1
                atomic_save({'model':model.state_dict(),'model_config':config,'step':update,
                    'architecture':model.architecture_id,'training_summary':{'independent_training_trajectories':len(train),
                     'seen_trajectories':len(coverage),'host_activation_offload':False,
                     'official_demo_microbatches':dict(official_coverage),'official_timeline_bins':timeline_coverage,
                     'official_positive_gradient_microbatches':dict(official_gradient_coverage),
                     'official_manifest_sha256':official_audit_sha if official else None}},a.output/f'step_{update:06d}.pt')
            if not a.preflight and (update%a.recovery_interval==0 or update==a.updates):save_recovery(update)
            if not a.preflight and (update%a.validation_interval==0 or update==a.updates):prune_checkpoints()
            complete_augmentation=all(coverage[r['dataset_id']] for r in train)
            if (not a.preflight and epoch_course is None and plateau>=a.plateau_patience
                    and (complete_augmentation or not a.plateau_require_full_augmentation)
                    and (not a.continuous_replay or continuous.get(a.continuous_replay,{}).get('cycles',0)>0)
                    and all(continuous.get(row['dataset_id'],{}).get('cycles',0)>0 for row in auxiliary)
                    and all(official_coverage[r['demo']] for r in official)):
                report['stop_reason']='DEVELOPMENT_PLATEAU_AFTER_REQUIRED_COVERAGE'
                atomic_save({'model':model.state_dict(),'model_config':config,'step':update,
                    'architecture':model.architecture_id,'training_summary':{'stop_reason':report['stop_reason'],
                    'coverage':dict(coverage),'official_demo_microbatches':dict(official_coverage)}},a.output/f'step_{update:06d}.pt')
                save_recovery(update)
                break
        if not a.preflight:
            final_step=report['completed_updates']
            if official and not any(v['update']==final_step and v['suite']=='fixed_42_official_temporal_development' for v in validation):
                validate(final_step,force_official=True)
                fixed=next(v for v in reversed(validation) if v['suite']=='fixed_10_development')
                values=[r['loss'] for r in fixed['windows'] if 'loss' in r]
                score=sum(values)/len(values) if len(values)==len(chosen_dev) else float('inf')
                if score<best_development*.995:
                    best_development=score;report.update(selected_update=final_step,best_development_loss=score)
                    atomic_save({'model':model.state_dict(),'model_config':config,'step':final_step,
                        'architecture':model.architecture_id,'training_summary':{'development_loss':score,'final_plateau_evaluation':True}},a.output/'selected.pt')
                    save_recovery(final_step,a.output/'selected_recovery.pt')
            validate(final_step,full=True)
            save_recovery(final_step)
        report['status']='PREFLIGHT_PASS' if a.preflight else 'COMPLETED';write()
    except BaseException as error:
        report.update(status='FAILED',failure=repr(error));write();raise


if __name__=='__main__':main()
