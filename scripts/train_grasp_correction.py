"""Native endpoint/contact fine-tuning with identified causal sources.

Frozen courses reuse matching latent/history caches; full-network courses
re-encode raw query/history states with the current trainable weights.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import shutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,nargs='+',required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--priority-data',type=Path,nargs='+',default=[],help='Training-source subset reserved for the first contact query of each update')
    p.add_argument('--replay-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=30);p.add_argument('--learning-rate',type=float,default=5e-5)
    p.add_argument('--contact-batch-size',type=int,default=2)
    p.add_argument('--balance-query-gradients',action='store_true',help='Clip each contact/replay query before weighted accumulation, preventing a single stiff legacy source from dominating')
    p.add_argument('--expert-only',action='store_true',help='Freeze all original tensors and train a zero-initialized shared-latent grasp expert')
    p.add_argument('--expert-mode',choices=('interface','center'),default='interface')
    p.add_argument('--full-network',action='store_true',help='Re-encode raw causal contexts with current shared weights')
    p.add_argument('--smooth-surface-pooling',action='store_true',help='Experimental continuous cloth pooling at the existing token budget; old checkpoints keep hard pairing')
    p.add_argument('--surface-only',action='store_true',help='Fine-tune cloth readouts, or the optional surface expert; all shared, volume and rigid model tensors remain frozen')
    p.add_argument('--surface-contact-response-only',action='store_true',help='Install/train only a zero-initialized driven-contact cloth residual; all parent tensors frozen')
    p.add_argument('--surface-contact-response',action='store_true',help='Install the bounded driven-contact readout with the declared surface training scope')
    p.add_argument('--surface-contact-feature-source',choices=('material','legacy'),help='Legacy features reuse the frozen base mesh path, isolating contact weights from later material-trunk updates')
    p.add_argument('--surface-contact-version',type=int,choices=(1,2,3),help='2 adds physical contact context; 3 learns bounded cancellation/integration gates on actual A1 tangent slip')
    p.add_argument('--surface-material-residual-only',action='store_true',help='Freeze all legacy cloth/base/shared readouts; train only the material impulse/defect trunk and optional contact/normal residuals')
    p.add_argument('--surface-material-readouts-only',action='store_true',help='Within material-only scope, freeze its feature trunk too; train endpoint/defect/normal readouts only')
    p.add_argument('--surface-material-intrinsic-objective',action='store_true',help='Select/train material changes on six intrinsic deformation/rate terms plus a small original endpoint anchor')
    p.add_argument('--freeze-surface-contact-response',action='store_true',help='Preserve the learned contact mapping during material-only refinement')
    p.add_argument('--surface-contact-bounded-targets',action='store_true',help='Train contact compensation against per-row Native cancellation targets inside the existing envelope; not exact joint-row feasibility')
    p.add_argument('--surface-dynamics-weight',type=float,default=0.,help='Teacher-relative cloth strain/hinge-rate and quadrature supervision; no inference work added')
    p.add_argument('--surface-motion-budget',action='store_true',help='Use time-scaled coupled cloth position/endpoint-velocity readout')
    p.add_argument('--surface-expert',action='store_true',help='Train a zero-initialized nonlinear surface logit corrector with the original model frozen')
    p.add_argument('--surface-raw-position-weight',type=float,default=0.)
    p.add_argument('--surface-self-contact-weight',type=float,default=0.)
    p.add_argument('--surface-material-conditioning',action='store_true',help='Zero-initialized mass/grid/time-normalized explicit cloth material adapter')
    p.add_argument('--surface-direction-readout',action='store_true',help='Zero-initialized typed stretch/bend position and velocity directions')
    p.add_argument('--surface-velocity-budget-factor',type=float)
    p.add_argument('--surface-defect-factor',type=float)
    p.add_argument('--surface-direction-boundary',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--surface-learned-slip-correction',action='store_true')
    p.add_argument('--surface-normal-correction',action='store_true')
    p.add_argument('--surface-causal-warmup',action='store_true')
    p.add_argument('--surface-residual-endpoint',action='store_true',help='Add a zero-initialized bounded endpoint residual after the original velocity chart')
    p.add_argument('--surface-coupled-residual',action='store_true',help='Jointly train the shared model and zero-initialized geometry-conditioned surface impulse/defect residual')
    p.add_argument('--residual-learning-rate',type=float,default=1e-4)
    p.add_argument('--residual-trunk-learning-rate',type=float,help='Separate material feature-branch rate; defaults to the original head rate')
    p.add_argument('--surface-object-scale',action='store_true',help='Normalize material geometry by each sheet rest radius, independently of surrounding robot size')
    p.add_argument('--surface-load-support',action='store_true',help='Use continuous load-weighted driven/fixed support geometry instead of an equal-count centroid of all contacts')
    p.add_argument('--surface-coefficient-weight',type=float,default=0.,help='Detached current-base native coefficient supervision; training only, no extra model/physics forward')
    p.add_argument('--surface-native-world-targets',action='store_true',help='Keep the original same-start native cloth endpoints in coefficient supervision; no whole-sheet rigid retargeting')
    p.add_argument('--surface-residual-contact-hops',type=int,choices=range(-1,5),help='Override the new residual contact neighborhood; -1 retains its native-supervised bounded contact authority')
    p.add_argument('--surface-residual-normal-authority',action=argparse.BooleanOptionalAction,default=None,help='Keep learned residual normal freedom, or restrict it to the legacy gap-retention map while learning tangent compensation')
    p.add_argument('--surface-residual-endpoint-factor',type=float,default=6.)
    p.add_argument('--surface-endpoint-only',action='store_true',help='Freeze the validated model and train only the added endpoint residual readout')
    p.add_argument('--surface-direction-only',action='store_true',help='Train only the new typed field; keep the previously validated grasp readouts frozen')
    p.add_argument('--surface-increment-weight',type=float,default=0.)
    p.add_argument('--surface-direction-version',type=int,choices=(1,2,3,4,5,6),default=1)
    p.add_argument('--surface-relative-membrane-rate',action='store_true')
    p.add_argument('--allow-frozen-encoder-sources',action='store_true',help='Verify upstream weights/configurations bit-identical before mixing downstream-readout parent versions')
    p.add_argument('--allow-raw-context-sources',action='store_true',help='Verify source checkpoints/input configuration and re-encode raw causal queries/history; supports full-network or frozen-encoder surface courses')
    p.add_argument('--surface-all-readouts',action='store_true',help='Train all existing cloth readouts and the optional surface expert; freeze shared/rigid/volume modules')
    p.add_argument('--validation-data',type=Path,nargs='+',help='Independent whole-trajectory native caches; no conditional split of training sources')
    p.add_argument('--validation-samples-per-source',type=int,default=0,help='Fixed evenly spaced holdout queries per source; 0 keeps all. Full autonomous validation remains required')
    p.add_argument('--validation-interval',type=int,default=5)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--backbone-learning-rate',type=float,default=2e-6)
    p.add_argument('--temporal-learning-rate',type=float,default=1e-5)
    p.add_argument('--device',default='cuda:0');p.add_argument('--check-only',action='store_true')
    p.add_argument('--resume',type=Path)
    a=p.parse_args()
    if not set(path.resolve() for path in a.priority_data)<=set(path.resolve() for path in a.data):p.error('Priority data must be a training-source subset')
    if a.priority_data and a.contact_batch_size<2:p.error('Priority replay requires at least two contact queries per update')
    if a.priority_data and not a.validation_data:p.error('Priority replay requires independent validation sources')
    if a.validation_samples_per_source<0 or a.validation_samples_per_source and not a.validation_data:p.error('Sampled validation requires independent validation sources and a nonnegative query count')
    priority_paths={path.resolve() for path in a.priority_data}
    if not 1<=a.updates<=(200 if a.validation_data else 50):p.error('At most 200 updates with independent validation, or 50 in a diagnostic course')
    if a.validation_interval<1 or a.patience<1:p.error('Positive validation interval and patience required')
    maximum_rate=1e-3 if a.expert_only or a.surface_only else 1e-4
    if not 0<a.learning_rate<=maximum_rate:p.error('Learning rate exceeds the readout/expert course limit')
    if a.contact_batch_size<1:p.error('Positive contact batch size required')
    if a.full_network and a.expert_only:p.error('Full-network and expert-only courses are separate')
    if a.surface_coupled_residual and not a.full_network:p.error('Coupled residual requires full-network training')
    if not 0<a.residual_learning_rate<=1e-3:p.error('Residual learning rate must be in (0, 1e-3]')
    if a.residual_trunk_learning_rate is not None and not 0<a.residual_trunk_learning_rate<=1e-3:p.error('Residual trunk learning rate must be in (0, 1e-3]')
    if a.surface_coefficient_weight<0:p.error('Coefficient supervision must be nonnegative')
    if a.surface_only and (a.full_network or a.expert_only):p.error('Surface-only cannot change the shared encoder or install a grasp expert')
    if a.surface_contact_response_only and not a.surface_only:p.error('Contact response requires --surface-only')
    if a.surface_contact_response_only and (a.surface_endpoint_only or a.surface_direction_only or a.surface_expert):p.error('Contact-only scope cannot be combined with another readout scope')
    if a.surface_material_residual_only and not a.surface_only:p.error('Material residual scope requires --surface-only')
    if a.surface_material_readouts_only and not a.surface_material_residual_only:p.error('Material readouts require material-residual-only scope')
    if a.surface_material_intrinsic_objective and not (a.surface_material_residual_only and a.freeze_surface_contact_response):p.error('Intrinsic material course requires an isolated, frozen contact mapping')
    if a.surface_material_residual_only and (a.surface_contact_response_only or a.surface_endpoint_only or a.surface_direction_only or a.surface_expert):p.error('Material residual scope cannot be combined with another readout scope')
    if a.surface_contact_response and not a.surface_only:p.error('Contact response migration requires --surface-only')
    if a.surface_contact_feature_source and not (a.surface_contact_response or a.surface_contact_response_only):p.error('Contact feature source requires a declared contact readout')
    if a.surface_contact_version and not (a.surface_contact_response or a.surface_contact_response_only):p.error('Contact version requires a declared contact readout')
    if a.freeze_surface_contact_response and not a.surface_material_residual_only:p.error('Freezing the contact mapping requires material-residual-only scope')
    if a.surface_contact_bounded_targets and not a.surface_contact_response_only:p.error('Bounded contact targets require contact-only scope')
    if a.surface_dynamics_weight<0:p.error('Nonnegative surface dynamics weight required')
    if a.surface_raw_position_weight<0:p.error('Nonnegative raw surface position weight required')
    if a.surface_self_contact_weight<0:p.error('Nonnegative surface self-contact weight required')
    if a.surface_expert and not a.surface_only:p.error('Surface expert requires --surface-only')
    if a.surface_all_readouts and not a.surface_only:p.error('Surface-all-readouts requires --surface-only')
    if a.surface_material_conditioning and not a.surface_all_readouts:p.error('Material conditioning requires --surface-all-readouts')
    if a.surface_direction_readout and not a.surface_all_readouts:p.error('Surface directions require --surface-all-readouts')
    if a.surface_direction_only and not(a.surface_only and a.surface_direction_readout):p.error('Direction-only requires surface-only typed directions')
    if a.surface_endpoint_only and not(a.surface_only and a.surface_residual_endpoint):p.error('Endpoint-only requires surface-only residual endpoint training')
    if a.surface_endpoint_only and a.surface_direction_only:p.error('Select one fine-tuning scope')
    if a.allow_frozen_encoder_sources and a.full_network:p.error('Frozen-source proof applies only to frozen encoder/history courses')
    if a.allow_raw_context_sources and not (a.full_network or a.surface_only):p.error('Raw-context source migration requires --full-network or --surface-only')
    if a.device.startswith('cuda'):
        from wp_vbd.gpu_ownership import claim_cuda
        ownership=claim_cuda(a.device,ROOT)
    # Cached training has no reason to import or call either physical solver.
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,loss,cpu,encode
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.native_endpoint_audit import audit_cloth_rigid_endpoints
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261123)
    torch.use_deterministic_algorithms(True)
    budget=GpuBudget(a.device,12.);budget.trim_unused_cache=True
    a.output.mkdir(parents=True,exist_ok=bool(a.resume))
    if not a.resume:
        implementation={}
        for path in [*sorted((ROOT/'src/wp_vbd').rglob('*.py')),Path(__file__).resolve(),ROOT/'scripts/checkpoint_storage.py']:
            relative=path.relative_to(ROOT);destination=a.output/'implementation_snapshot'/relative
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
            with path.open('rb') as stream:implementation[str(relative)]=hashlib.file_digest(stream,'sha256').hexdigest()
        (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(implementation,indent=2)+'\n')
    def sha(path):
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    parent_sha=sha(a.checkpoint)
    parent=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config={**parent['model_config'],'persistent_rigid_friction':True,
        'rigid_contact_increment_trust':True,'direct_grasp_mode_projection':False,
        'direct_learned_slip_correction':not a.expert_only,'direct_grasp_slip_expert':a.expert_only,
        'direct_grasp_expert_mode':a.expert_mode}
    if a.smooth_surface_pooling:
        if not a.full_network:p.error('Changed pooling requires full-network/current-encoding training')
        config['smooth_surface_pooling']=True
    if a.surface_contact_response_only or a.surface_contact_response:config['direct_surface_contact_response']=True
    if a.surface_contact_feature_source:config['direct_surface_contact_feature_source']=a.surface_contact_feature_source
    if a.surface_contact_version:config['direct_surface_contact_response_version']=a.surface_contact_version
    if a.surface_contact_bounded_targets:config['direct_surface_contact_bounded_targets']=True
    if a.surface_material_intrinsic_objective:
        config['direct_surface_dynamics_weight']=max(.5,config.get('direct_surface_dynamics_weight',0.))
        config['direct_surface_increment_weight']=max(.5,config.get('direct_surface_increment_weight',0.))
    if a.surface_material_residual_only and not config.get('direct_surface_residual_trunk',False):p.error('Material residual scope requires an existing material feature trunk')
    if a.freeze_surface_contact_response and (not config.get('direct_surface_contact_response',False) or config.get('direct_surface_contact_feature_source')!='legacy'):p.error('Frozen contact mapping requires a validated contact readout on frozen legacy features')
    if a.surface_coupled_residual:
        config.update(direct_surface_residual_endpoint=True,direct_surface_residual_contact_authority=True,
            direct_surface_integrated_residual=True,direct_surface_residual_trunk=True,direct_surface_residual_geometry=True,
            direct_surface_material_endpoint_filter=False,direct_surface_learned_slip_correction=False,
            direct_surface_normal_correction=False)
    if a.surface_coefficient_weight:
        if not config.get('direct_surface_integrated_residual',False):p.error('Native coefficient supervision requires an integrated residual checkpoint or --surface-coupled-residual')
        config['direct_surface_coefficient_weight']=a.surface_coefficient_weight
    if a.surface_native_world_targets:
        if not (a.surface_coefficient_weight or config.get('direct_surface_coefficient_weight',0.)):
            p.error('Native world targets require surface coefficient supervision')
        config['direct_surface_coefficient_body_retarget']=False
    if a.surface_residual_contact_hops is not None:
        if not config.get('direct_surface_residual_endpoint',False):p.error('Residual contact policy requires the residual decoder')
        config['direct_surface_residual_contact_hops']=a.surface_residual_contact_hops
    if a.surface_residual_normal_authority is not None:config['direct_surface_residual_normal_authority']=a.surface_residual_normal_authority
    if a.surface_object_scale:
        if not config.get('direct_surface_residual_geometry',False):p.error('Object scale requires geometry-conditioned material residuals')
        config['direct_surface_residual_object_scale']=True
    if a.surface_load_support:
        if not config.get('direct_surface_residual_geometry',False):p.error('Load-aware supports require residual geometry')
        config['direct_surface_residual_load_support']=True
    if a.surface_dynamics_weight:config['direct_surface_dynamics_weight']=a.surface_dynamics_weight
    if a.surface_motion_budget:
        config.update(direct_surface_motion_budget=True,direct_surface_motion_version=3,direct_surface_defect_factor=1.)
    elif config.get('direct_surface_motion_budget'):config.setdefault('direct_surface_motion_version',1)
    if a.surface_expert:config['direct_surface_dynamics_expert']=True
    if a.surface_raw_position_weight:config['direct_surface_raw_position_weight']=a.surface_raw_position_weight
    if a.surface_self_contact_weight:config['direct_surface_self_contact_weight']=a.surface_self_contact_weight
    if a.surface_material_conditioning:config['direct_surface_material_conditioning']=True
    if a.surface_direction_readout:config['direct_surface_direction_readout']=True
    if a.surface_direction_readout:config['direct_surface_direction_version']=a.surface_direction_version
    if a.surface_relative_membrane_rate:config['direct_surface_relative_membrane_rate']=True
    if a.surface_learned_slip_correction:
        if not (a.surface_only or a.full_network):p.error('Surface slip extension requires native-supervised surface or full-network training')
        config['direct_surface_learned_slip_correction']=True
    if a.surface_normal_correction:
        if not (a.surface_only or a.full_network):p.error('Native-supervised surface or full-network training required')
        config['direct_surface_normal_correction']=True
    if a.surface_causal_warmup:config['direct_surface_causal_warmup']=True
    if a.surface_residual_endpoint:
        if not (a.surface_only or a.full_network):p.error('Residual endpoints require native-supervised surface or full-network training')
        config.update(direct_surface_residual_endpoint=True,direct_surface_residual_endpoint_factor=a.surface_residual_endpoint_factor)
    if a.surface_direction_boundary is not None:
        if not a.surface_direction_readout:p.error('Typed boundary requires the typed direction head')
        config['direct_surface_direction_boundary']=a.surface_direction_boundary
        if a.surface_direction_boundary:
            config['direct_surface_contact_velocity_factor']=parent['model_config'].get('direct_surface_contact_velocity_factor',parent['model_config'].get('direct_surface_velocity_budget_factor',1.))
            config['direct_surface_contact_defect_factor']=parent['model_config'].get('direct_surface_contact_defect_factor',parent['model_config'].get('direct_surface_defect_factor',1.5))
    if a.surface_increment_weight:
        if not a.surface_only or a.surface_increment_weight<0:p.error('Nonnegative cloth-only increment objective required')
        config['direct_surface_increment_weight']=a.surface_increment_weight
    if a.surface_velocity_budget_factor is not None:
        if not a.surface_only:p.error('Typed cloth budget requires surface-only training')
        config['direct_surface_velocity_budget_factor']=a.surface_velocity_budget_factor
    if a.surface_defect_factor is not None:
        if not a.surface_only or not config.get('direct_surface_motion_budget'):p.error('Typed defect budget requires the surface motion chart')
        config['direct_surface_defect_factor']=a.surface_defect_factor
    model=MixedSolver(config).to(a.device)
    missing,unexpected=model.load_state_dict(parent['model'],strict=False)
    allowed={'direct_response.grasp_slip_expert.'+k for k in model.direct_response.grasp_slip_expert.state_dict()} if a.expert_only else set()
    if a.surface_expert:allowed.update('direct_response.surface_expert.'+k for k in model.direct_response.surface_expert.state_dict())
    if a.surface_material_conditioning:allowed.update('direct_response.surface_material_adapter.'+k for k in model.direct_response.surface_material_adapter.state_dict())
    if a.surface_direction_readout:allowed.update('direct_response.surface_direction_head.'+k for k in model.direct_response.surface_direction_head.state_dict())
    if a.surface_residual_endpoint:allowed.update('direct_response.surface_direction_head.endpoint_delta.'+k for k in model.direct_response.surface_direction_head.endpoint_delta.state_dict())
    if a.surface_coupled_residual:
        head=model.direct_response.surface_direction_head
        for part in ('endpoint_delta','residual_defect','residual_geometry'):
            allowed.update('direct_response.surface_direction_head.'+part+'.'+k for k in getattr(head,part).state_dict())
    allowed={k for k in allowed if k not in parent['model']}
    if a.surface_contact_response_only or a.surface_contact_response:
        allowed.update(k for k in model.state_dict() if k.startswith('direct_response.surface_direction_head.contact_response.') and k not in parent['model'])
    if unexpected or set(missing)!=allowed:raise ValueError('Unexpected checkpoint migration')
    names=[];parameters=[]
    readouts=('local.','velocity.','material_local.','material_velocity.','volume_local.','volume_velocity.',
        'global_gain.','step_scale.','surface_position.','surface_velocity.')
    for name,param in model.named_parameters():
        suffix=name.removeprefix('direct_response.')
        train=(name.startswith(('protected_response.hierarchy.','direct_response.')) if a.full_network else
            name.startswith(('direct_response.surface_position.','direct_response.surface_velocity.','direct_response.surface_expert.','direct_response.surface_material_adapter.','direct_response.surface_direction_head.')) if a.surface_only and a.surface_all_readouts else
            (name.startswith(('direct_response.surface_expert.','direct_response.surface_material_adapter.','direct_response.surface_direction_head.')) or a.surface_all_readouts and name.startswith(('direct_response.surface_position.','direct_response.surface_velocity.'))) if a.surface_expert else
            name.startswith(('direct_response.surface_position.','direct_response.surface_velocity.')) if a.surface_only else
            name.startswith('direct_response.grasp_slip_expert.') if a.expert_only else
            name.startswith('direct_response.') and (suffix.startswith(readouts) or suffix=='volume_gain'))
        if a.surface_direction_only:train=name.startswith('direct_response.surface_direction_head.')
        if a.surface_endpoint_only:train=name.startswith('direct_response.surface_direction_head.endpoint_delta.')
        if a.surface_contact_response_only:train=name.startswith('direct_response.surface_direction_head.contact_response.')
        if a.surface_material_residual_only:train=name.startswith(tuple('direct_response.surface_direction_head.'+part for part in ('residual_','endpoint_delta.','normal_bending.','contact_response.')))
        if a.surface_material_readouts_only:train=name.startswith(tuple('direct_response.surface_direction_head.'+part for part in ('endpoint_delta.','residual_defect.','normal_bending.')))
        if a.freeze_surface_contact_response and name.startswith('direct_response.surface_direction_head.contact_response.'):train=False
        param.requires_grad_(train)
        if train:names.append(name);parameters.append(param)
    # eval keeps frozen temporal inputs deterministic; autograd stays enabled.
    model.eval()
    training=[];validation=[];priority=[];sources=[];verified_parents={};rigid_audits={}
    def verify_frozen_source(data):
        source_sha=data['parent_checkpoint_sha256']
        if source_sha in verified_parents:return
        if not (a.allow_frozen_encoder_sources or a.allow_raw_context_sources):raise ValueError('Same-parent native inputs required unless an explicit source migration is requested')
        path=Path(data['parent_checkpoint'])
        if sha(path)!=source_sha:raise ValueError('Cached feature parent checkpoint changed')
        previous=torch.load(path,map_location='cpu',weights_only=True)
        downstream=('direct_response.surface_position.','direct_response.surface_velocity.','direct_response.surface_expert.',
            'direct_response.surface_material_adapter.','direct_response.surface_direction_head.')
        if not a.allow_raw_context_sources:
            for key in set(previous['model'])|set(parent['model']):
                if key.startswith(downstream):continue
                if key not in previous['model'] or key not in parent['model'] or not torch.equal(previous['model'][key],parent['model'][key]):
                    raise ValueError('Cached upstream tensor changed: '+key)
        differences=[k for k in set(previous['model_config'])|set(parent['model_config'])
            if previous['model_config'].get(k)!=parent['model_config'].get(k)]
        neural_pooling={'smooth_surface_pooling','smooth_surface_pooling_bandwidth'} if a.allow_raw_context_sources else set()
        if any(not k.startswith('direct_surface_') and k not in neural_pooling for k in differences):raise ValueError('Cached upstream configuration changed: '+str(differences))
        verified_parents[source_sha]=dict(path=str(path),upstream_tensors_bit_identical=None if a.allow_raw_context_sources else True,
            raw_query_and_history_recomputed=a.allow_raw_context_sources,downstream_configuration_differences=differences)
    if a.validation_data and set(p.resolve() for p in a.data)&set(p.resolve() for p in a.validation_data):
        raise ValueError('Training and whole-trajectory validation sources must be disjoint')
    for path in [*a.data,*(a.validation_data or [])]:
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['schema']!='own_input_native_endpoint_v43':
            raise ValueError('Same-parent, independently labeled native inputs required')
        if data['parent_checkpoint_sha256']!=parent_sha:verify_frozen_source(data)
        if not data.get('valid_for_training') or data.get('reference_pose_contract')!='immutable_fk_matching_model_joint_q':
            raise ValueError('Audited native endpoints with immutable matching FK reference required')
        rigid_audits[str(path)]=audit_cloth_rigid_endpoints(data)
        samples=data['samples']
        if path.resolve() in priority_paths:priority.extend(samples)
        if any('contact_packet' not in sample for sample in samples):raise ValueError('Frozen contact boundary missing; regenerate prefixes')
        if a.full_network:
            for sample in samples:
                past=sample.get('context_frames')
                if past is None:raise ValueError('Full-network training requires raw causal contexts, including an explicit empty list at the initial query')
                valid=sample['history'].get('_learned_time_valid')
                valid_count=0 if valid is None and not past else int(valid.sum()) if valid is not None else -1
                if valid_count!=min(len(past),model.direct_response.temporal.slots):
                    raise ValueError('Raw context count must match the recorded valid-history slots')
        # Consecutive late-phase samples held out; these are conditional
        # endpoint checks, not independent-scene/closed-loop validation.
        heldout=bool(a.validation_data and path in a.validation_data)
        selected=set(range(len(samples)))
        if heldout and a.validation_samples_per_source:
            count=min(a.validation_samples_per_source,len(samples))
            selected={len(samples)//2} if count==1 else {round(i*(len(samples)-1)/(count-1)) for i in range(count)}
        for index,sample in enumerate(samples):
            if heldout and index not in selected:continue
            (validation if (path in a.validation_data if a.validation_data else index%16>=12) else training).append(sample)
        sources.append(dict(path=str(path),sha256=sha(path),case=data['case'],native_steps=data['native_steps'],
            split='validation' if a.validation_data and path in a.validation_data else 'training' if a.validation_data else 'conditional',
            reference=data.get('reference'),label_kinds=sorted({s['frame']['provenance']['label_kind'] for s in samples})))
    if not training or not validation:raise ValueError('Nonempty training and holdout phases required')
    manifest=json.loads(a.replay_manifest.read_text())
    if manifest['status']!='COMPLETED':raise ValueError('Completed native replay cache required')
    official=[r for r in manifest['items'] if r['split']=='training' and r['source']=='official']
    augmented=[r for r in manifest['items'] if r['split']=='training' and r['source']=='augmentation']
    if len(official)!=42 or len(augmented)!=300:raise ValueError('Expected 42 official and 300 augmented native training sources')
    random.Random(20261123).shuffle(training)
    random.Random(20261124).shuffle(priority)
    report=dict(schema='native_grasp_correction_v43',status='CHECKING',parent_checkpoint=str(a.checkpoint),
        parent_sha256=parent_sha,sources=sources,train_samples=len(training),validation_samples=len(validation),
        updates=0,trainable_parameters=sum(p.numel() for p in parameters),trainable_names=names,
        priority_sources=[str(path) for path in a.priority_data],priority_samples=len(priority),
        coupled_surface_residual=a.surface_coupled_residual,residual_learning_rate=a.residual_learning_rate,
        smooth_surface_pooling=config.get('smooth_surface_pooling',False),
        native_world_coefficient_targets=not config.get('direct_surface_coefficient_body_retarget',True),
        load_weighted_kinematic_support=config.get('direct_surface_residual_load_support',False),
        residual_trunk_learning_rate=a.residual_trunk_learning_rate,
        rigid_reference_audits=rigid_audits,
        validation_samples_per_source=a.validation_samples_per_source,
        encoder_and_temporal_frozen=not a.full_network,full_network=a.full_network,optimizer_updates=0,native_calls_in_training=0,
        current_encoder_and_history_recomputed=a.full_network or a.allow_raw_context_sources,
        original_readouts_frozen=a.expert_only or a.surface_direction_only or a.surface_endpoint_only or a.surface_contact_response_only or a.surface_material_residual_only or (a.surface_expert and not a.surface_all_readouts),expert_only=a.expert_only,
        surface_only=a.surface_only,
        surface_contact_response_only=a.surface_contact_response_only,
        surface_material_residual_only=a.surface_material_residual_only,
        surface_material_readouts_only=a.surface_material_readouts_only,
        surface_material_intrinsic_objective=a.surface_material_intrinsic_objective,
        surface_contact_mapping_frozen=a.freeze_surface_contact_response,
        contact_feature_source=config.get('direct_surface_contact_feature_source','material'),
        surface_contact_version=config.get('direct_surface_contact_response_version',1),
        contact_target_contract=('Per-row bounded Native slip cancellation; zero normal residual; coupled feasibility not guaranteed' if a.surface_contact_bounded_targets else 'Original Native endpoints'),
        selection_objective=('Native relative contact tangent velocity, raw tangent velocity/motion and raw normal velocity/motion' if a.surface_contact_response_only else 'Full native endpoint objective'),
        surface_expert=a.surface_expert,
        whole_trajectory_validation=bool(a.validation_data),surface_all_readouts=a.surface_all_readouts and not a.surface_direction_only,
        normalized_surface_material_conditioning=a.surface_material_conditioning,
        typed_surface_direction_readout=a.surface_direction_readout,
        surface_direction_only=a.surface_direction_only,
        surface_endpoint_only=a.surface_endpoint_only,
        frozen_source_migrations=verified_parents,
        raw_context_source_migration=a.allow_raw_context_sources,
        replay_gradient_scope=('Shared encoder, temporal model and readouts; large replay may detach only its encoder under the recorded memory policy' if a.full_network else
            'Pre-contact legacy replay is monitoring only for the gated grasp expert; all original tensors frozen' if a.expert_only else
            'Only surface replay carries gradients; scenes without movable cloth monitor frozen outputs' if a.surface_only else 'Readout replay gradients'),
        replay_visits=[],history_scope=('Raw recorded causal states re-encoded with current weights; past encoder tokens detached, no updated-model physical rollout' if a.full_network or a.allow_raw_context_sources else 'Fixed recorded causal histories from each identified native source, not updated-model on-policy histories'),
        contact_batch_size=a.contact_batch_size,learning_rate=a.learning_rate,
        balance_query_gradients=a.balance_query_gradients,query_gradient_norms=[],
        scope='Conditional endpoint and contact-map supervision only; independent full GPU tasks required before promotion')
    def write():
        report['gpu']=budget.report()
        (a.output/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    if a.surface_contact_bounded_targets:report['selection_objective']='Per-row bounded Native residual pose/velocity plus quarter-weight actual filtered Native tangent velocity'
    if a.surface_material_intrinsic_objective:report['selection_objective']='Mean of six intrinsic surface deformation/rate terms plus 0.05 original full endpoint objective'
    def contact_loss(sample):
        value,terms,audit=supervised_loss(model,sample,a.device,current_encoding=a.full_network or a.allow_raw_context_sources)
        if a.surface_contact_response_only:
            # Same-start native velocities and motion, through the existing
            # Coulomb-limited map. No pose or attachment targets are invented.
            value=terms['contact_tangent_velocity']+terms['raw_contact_tangent_velocity']+.25*terms['raw_contact_tangent_position']
            value=value+.25*terms.get('raw_surface_contact_normal_position',value*0)+.1*terms.get('raw_surface_contact_normal_velocity',value*0)
            if a.surface_contact_bounded_targets:value=terms['surface_contact_bounded_objective']+.25*terms['contact_tangent_velocity']
        if a.surface_material_intrinsic_objective:
            keys=('surface_metric_rate','surface_worst_metric','surface_hinge_rate','surface_hinge_quadrature','surface_deformation_increment','surface_deformation_velocity')
            value=torch.stack([terms[k] for k in keys]).mean()+.05*value
        return value,terms,audit
    # Check loss AND actual gradients before constructing an optimizer.
    first,terms,_=contact_loss(priority[0] if a.surface_contact_response_only and priority else training[0]);first.backward()
    gradient=torch.nn.utils.clip_grad_norm_(parameters,1.)
    if not torch.isfinite(first) or not torch.isfinite(gradient) or gradient<=0:raise ValueError('Invalid contact objective gradient')
    model.zero_grad(set_to_none=True)
    report['gradient_check']=dict(loss=float(first.detach()),norm=float(gradient),status='PASS',
        coefficient_terms={k:float(v.detach()) for k,v in terms.items() if k.startswith('surface_native_coefficient')},
        contact_terms={k:float(v.detach()) for k,v in terms.items() if k.startswith('contact_')})
    if a.check_only:
        report['status']='CHECK_ONLY_NO_PARAMETER_UPDATES';write();return
    if a.full_network:
        groups={}
        for name,param in model.named_parameters():
            if not param.requires_grad:continue
            key='temporal' if name.startswith('direct_response.temporal.') else 'encoder' if name.startswith('protected_response.hierarchy.') or name.startswith(('direct_response.adapter.','direct_response.strain_node_adapter.','direct_response.volume_node_adapter.','direct_response.volume_relation_adapter.')) or name=='direct_response.strain_relation_gain' else 'head'
            if a.surface_coupled_residual and name.startswith(('direct_response.surface_direction_head.endpoint_delta.','direct_response.surface_direction_head.residual_defect.','direct_response.surface_direction_head.normal_bending.')):key='residual'
            elif a.residual_trunk_learning_rate is not None and name.startswith('direct_response.surface_direction_head.residual_'):key='material_trunk'
            groups.setdefault(key,[]).append(param)
        rates={'encoder':a.backbone_learning_rate,'temporal':a.temporal_learning_rate,'head':a.learning_rate,'residual':a.residual_learning_rate,
            'material_trunk':a.residual_trunk_learning_rate}
        optimizer=torch.optim.AdamW([dict(params=params,lr=rates[key],name=key) for key,params in groups.items()],weight_decay=.001)
    else:optimizer=torch.optim.AdamW(parameters,lr=a.learning_rate,weight_decay=.001)
    def checkpoint(path):
        state=cpu(model.state_dict())
        if a.surface_contact_response_only:
            for key,tensor in parent['model'].items():
                if not key.startswith('direct_response.surface_direction_head.contact_response.') and not torch.equal(tensor,state[key]):raise AssertionError('Frozen parent tensor changed: '+key)
            report['all_original_tensors_bit_identical']=True
        if a.surface_material_residual_only:
            for key,tensor in parent['model'].items():
                if key not in names and not torch.equal(tensor,state[key]):raise AssertionError('Frozen legacy/shared tensor changed: '+key)
            report['all_legacy_base_and_shared_tensors_bit_identical']=True
        if a.surface_only:
            prefixes=('direct_response.surface_position.','direct_response.surface_velocity.','direct_response.surface_expert.',
                'direct_response.surface_material_adapter.','direct_response.surface_direction_head.')
            for key,tensor in parent['model'].items():
                if not key.startswith(prefixes) and not torch.equal(tensor,state[key]):raise AssertionError('Frozen non-surface tensor changed: '+key)
            report['frozen_non_surface_tensors_bit_identical']=True
        atomic_save(dict(model=state,model_config=config,optimizer=cpu(optimizer.state_dict()),
            step=report['updates'],rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else [],
            source_checkpoint=str(a.checkpoint),source_checkpoint_sha256=parent_sha,report=report),path)
    def validate():
        with torch.no_grad():
            values=[float(contact_loss(s)[0]) for s in validation]
        return sum(values)/len(values)
    if a.resume:
        recovery=torch.load(a.resume,map_location='cpu',weights_only=True)
        if recovery['model_config']!=config or recovery['source_checkpoint_sha256']!=parent_sha:
            raise ValueError('Resume source/configuration mismatch')
        for key,default in (('balance_query_gradients',False),('validation_samples_per_source',0),('priority_sources',[]),('coupled_surface_residual',False),('surface_contact_response_only',False),('surface_material_residual_only',False),('surface_contact_mapping_frozen',False)):
            if recovery['report'].get(key,default)!=report.get(key,default):
                raise ValueError('Resume training/selection policy changed: '+key)
        if recovery['report']['sources']!=report['sources']:raise ValueError('Resume data changed')
        for key in ('surface_material_readouts_only','surface_material_intrinsic_objective'):
            if recovery['report'].get(key,False)!=report[key]:raise ValueError('Resume material policy changed: '+key)
        model.load_state_dict(recovery['model'],strict=True);optimizer.load_state_dict(recovery['optimizer'])
        report=recovery['report'];report['resume_source']=str(a.resume)
        report['memory_policy']=('Large legacy replay recomputes encoder under no_grad; current contact queries train the shared encoder with fresh causal history'
            if a.full_network else 'Spatial encoder and history frozen; identified cached causal inputs train only the declared readouts')
        torch.set_rng_state(recovery['rng_cpu'])
        if a.device.startswith('cuda'):torch.cuda.set_rng_state_all(recovery['rng_cuda'])
        best=min(row['loss'] for row in report['validation'])
    else:
        report['validation']=[]
        model.direct_response.learned_slip_correction=False
        report['original_map_holdout_loss']=validate()
        model.direct_response.learned_slip_correction=not a.expert_only
        best=validate();report['initial_new_map_holdout_loss']=best
        report['validation'].append(dict(update=0,loss=best));report['selected_update']=0
        checkpoint(a.output/'best.pt')
    stale=0;verified=set()
    accumulators=[torch.zeros_like(param) for param in parameters] if a.balance_query_gradients else None
    def backward_query(value,weight,label):
        if not value.requires_grad:return
        if accumulators is None:
            (weight*value).backward();return
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite query gradient: '+label)
        for accumulator,param in zip(accumulators,parameters):
            if param.grad is not None:accumulator.add_(param.grad,alpha=weight)
        report['query_gradient_norms'].append(dict(update=report['updates']+1,source=label,norm=float(norm),loss=float(value.detach()),weight=weight))
    report['status']='TRAINING';write()
    for step in range(report['updates'],a.updates):
        if (a.output/'STOP').exists():break
        optimizer.zero_grad(set_to_none=True);numbers=[]
        if accumulators is not None:
            for accumulator in accumulators:accumulator.zero_()
        for offset in range(a.contact_batch_size):
            sample=priority[step%len(priority)] if priority and offset==0 else training[(a.contact_batch_size*step+offset)%len(training)]
            value,_,_=contact_loss(sample)
            backward_query(value,1/a.contact_batch_size,'priority' if priority and offset==0 else 'mixed_contact')
            numbers.append(float(value.detach()))
        replay=[official[(2*step+j)%len(official)] for j in range(2)]+[augmented[step%len(augmented)]]
        for row in replay:
            path=Path(row['path'])
            if row['path'] not in verified:
                if sha(path)!=row['sha256']:raise ValueError('Native replay shard changed')
                verified.add(row['path'])
            shard=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            sequence=shard['sequences'][step%len(shard['sequences'])]
            frame=shard['frames'][sequence['frames'][0]]
            if a.surface_endpoint_only:
                values=frame['scene']['values']
                if not bool(((values['kind']==1)&values['movable']).any()):
                    report.setdefault('replay_skipped_frozen_noncloth',[]).append(row['dataset'])
                    continue
            batch=pack_graphs([frame],a.device)
            large=a.full_network and (batch.scene.n>4096 or len(batch.scene.layout.incidence)>20000)
            if large:
                with torch.no_grad():replay_latent=encode(model,batch)
                value,_=loss(model,batch,latent=replay_latent)
                report.setdefault('large_replay_encoder_detached',[]).append(row['dataset'])
            else:value,_=loss(model,batch)
            backward_query(value,.25/len(replay),row['dataset'])
            report['replay_visits'].append(row['dataset'])
        if accumulators is not None:
            for accumulator,param in zip(accumulators,parameters):param.grad=accumulator
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite correction gradient')
        optimizer.step();model.direct_response.project_parameters()
        budget.observe()
        report['updates']=step+1;report['optimizer_updates']=step+1
        report['last_loss']=sum(numbers)/len(numbers)
        if (step+1)%a.validation_interval==0 or step+1==a.updates:
            previous_metric=report['validation'][-1]['loss']
            metric=validate();report['validation'].append(dict(update=step+1,loss=metric))
            if metric<best*(1-1e-4):
                best=metric;report['selected_update']=step+1;stale=0;checkpoint(a.output/'best.pt')
            elif report['selected_update']==0 and metric<previous_metric*(1-1e-3):
                # A newly initialized head may recover from an early
                # overshoot before beating its zero-head baseline. Falling
                # validation loss is not a plateau; the best weight still
                # remains unchanged until it actually improves the baseline.
                # Once a trained checkpoint beats that baseline, only a new
                # global best resets patience; local noise is not progress.
                stale=0
            else:stale+=1
            checkpoint(a.output/'recovery.pt');write();print(json.dumps(report['validation'][-1]),flush=True)
            if stale>=a.patience:break
    report['status']='STOPPED_EARLY' if report['updates']<a.updates else 'COMPLETED'
    checkpoint(a.output/'recovery.pt');write()


if __name__=='__main__':main()
