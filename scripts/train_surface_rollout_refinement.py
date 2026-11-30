"""Fit free material motion along a continuous student-held trajectory.

Only the window's initial state, known controls and loss targets come from
VBD. Intermediate states inside each student window are never replaced.
State derivative horizons and window resets are explicit. Frozen metrics,
active sets and physical history still prevent an exact physics adjoint.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
ACTIVE_OUTPUT = None


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    global ACTIVE_OUTPUT
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'training_reference', 'validation_reference', 'manifest', 'output'):
        p.add_argument('--'+key.replace('_', '-'), type=Path, required=True)
    p.add_argument('--acquisition-reference', type=Path)
    p.add_argument('--acquisition-validation-reference', type=Path)
    p.add_argument('--extra-training-reference',type=Path,action='append',default=[],
                   help='Additional audited pure VBD cloth trajectory or held recovery, training only')
    p.add_argument('--updates', type=int, default=24)
    p.add_argument('--steps-per-update', type=int, default=6)
    p.add_argument('--state-gradient-horizon', type=int, default=1)
    p.add_argument('--deployment-training-stepper',action='store_true',
                   help='Use actual adaptive forward and straight-through Native I/O at the declared state horizon')
    p.add_argument('--fixed-training-windows', action='store_true',
                   help='Reset only between optimizer updates; each warmup/training window uses fixed weights')
    p.add_argument('--window-warmup', type=int, default=0,
                   help='Actual no-gradient student steps before each fixed training window')
    p.add_argument('--cold-acquisition-steps', type=int, default=0,
                   help='Additional continuous training segment starting at frame zero with empty history, every update')
    p.add_argument('--surface-shape-weight', type=float, default=0.,
                   help='Training-only native-relative stretch/collapse tail penalty')
    p.add_argument('--material-position-tolerance', type=float, default=0.,
                   help='Fixed material-relative pose tolerance in meters; zero retains elapsed-time scaling. Training/validation loss only')
    p.add_argument('--motion-target-radius',type=int,default=0,
                   help='Optional Native pose-derived velocity loss labels, radius1..6; positions and all forward inputs remain unchanged')
    p.add_argument('--native-drape-weight',type=float,default=0.,
                   help='Native-relative panel spectrum/normal-coherence loss after lift; training and selection only')
    p.add_argument('--drape-focused-objective', action='store_true',
                   help='Select suspended material weights by panel shape on held windows')
    p.add_argument('--native-fold-weight', type=float, default=0.,
                   help='Penalize extreme hinges beyond the VBD reference in held windows')
    p.add_argument('--native-suspension-depth-weight', type=float, default=0.,
                   help='Match panel depth below the grasped corner in held windows')
    p.add_argument('--native-bending-weight',type=float,default=0.,
                   help='Additional weight on the existing signed Native hinge-angle objective; no runtime change')
    p.add_argument('--recovery-initial-history',type=Path,nargs=2,action='append',default=[],
                   metavar=('REFERENCE','PREFIXES'),help='Audited extra training recovery and its exact committed own-history source')
    p.add_argument('--recovery-rollout-steps',type=int,default=0,
                   help='Additional continuous warm own-recovery segment per cold training update')
    p.add_argument('--alternate-cold-recoveries',action='store_true',
                   help='Alternate whole initial-task and warm recovery segments between optimizer updates')
    p.add_argument('--raw-surface-shape-weight', type=float, default=0.,
                   help='Also supervise the learned material proposal before step limiting/final geometric repair')
    p.add_argument('--surface-shape-guard', action='store_true',
                   help='Require the existing1.6stretch/.25area limits at every validation interval')
    p.add_argument('--validation-steps', type=int, default=72)
    p.add_argument('--validation-interval', type=int, default=8)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--persistent-self-sides', action='store_true')
    p.add_argument('--local-self-contact-guard', action='store_true')
    p.add_argument('--held-window-start', type=float,
                   help='Begin training windows and the held-out validation window at or after this source time')
    p.add_argument('--grasp-retention-guard', action=argparse.BooleanOptionalAction, default=True,
                   help='Reject selections that lose tool tracking after the native reference has lifted the corner')
    p.add_argument('--body-only', action='store_true',
                   help='Fit only the existing articulation readout against native body trajectories')
    p.add_argument('--coupled-only', action='store_true',
                   help='Jointly fit driven-body and local coupled-material readouts')
    p.add_argument('--coupled-free-only', action='store_true',
                   help='Fit only articulation-conditioned free material/integration parameters')
    p.add_argument('--coupled-all', action='store_true',
                   help='Jointly fit body, local material and conditional free material readouts')
    p.add_argument('--full-surface-coupling',action='store_true',help='Fit the complete post-encoding material graph, contact/body and surface position/velocity responses on real student states')
    p.add_argument('--freeze-coupled-body', action='store_true',
                   help='Within full surface coupling, preserve the robot response and optimize material-relative losses')
    p.add_argument('--freeze-base-surface', action='store_true',
                   help='Within full surface coupling, preserve the preexisting surface position/velocity heads')
    p.add_argument('--cold-acquisition-interval', type=int, default=1,
                   help='Run the declared cold training segment every N updates; validation always starts cold')
    p.add_argument('--complete-native-references',action='store_true',help='Use task-audited complete VBD trajectories instead of held-state continuations')
    p.add_argument('--base-surface-learning-rate',type=float,default=1e-7)
    p.add_argument('--material-coupling-only', action='store_true',
                   help='Fit local contact and free material readouts while freezing the robot and shared model')
    p.add_argument('--material-chart-coupling-only', action='store_true',
                   help='Also fit the existing surface position/velocity chart gate; shared encoder and robot remain frozen')
    p.add_argument('--joint-surface-readouts-only', action='store_true',
                   help='Train endpoint velocity and material impulse/defect readouts along actual student states')
    p.add_argument('--coupled-free-adapter-only', action='store_true',
                   help='Fit only the optional nonlinear material adapter on actual autonomous states')
    p.add_argument('--learn-contact-fraction',action='store_true',
                   help='Also train only the separate Gamma tangent row on autonomous states; normal and features stay frozen')
    p.add_argument('--contact-fraction-learning-rate',type=float,default=1e-4)
    p.add_argument('--material-velocity-only', action='store_true',
                   help='Within adapter-only fitting, freeze conditioning/contact and fit only the first ten output rows')
    p.add_argument('--material-fields-only',action='store_true',
                   help='Fit velocity plus bounded material quadrature rows; contact fraction and all conditioning frozen')
    p.add_argument('--material-quadrature-only',action='store_true',
                   help='Freeze velocity/contact/conditioning and fit only ten bounded material integration-defect rows')
    p.add_argument('--material-normal-fields-only',action='store_true',
                   help='Fit only normal-projected material velocity/quadrature and optionally its conditioning')
    p.add_argument('--material-free-frame-only',action='store_true',
                   help='Jointly fit the bounded normal/tangent free-material complement, retaining old robot/contact outputs')
    p.add_argument('--material-suspended-only',action='store_true',
                   help='Train only the additional readout on lifted sheets')
    p.add_argument('--material-tangent-only',action='store_true',
                   help='Within free-frame mode, fit only the new tangent head; preserve the complete trained normal law')
    p.add_argument('--adapter-feature-learning-rate',type=float,
                   help='Separate conditioning rate for normal material fitting; omission freezes conditioning')
    p.add_argument('--preservation-checkpoint',type=Path,
                   help='Use this compatible original model for immutable preservation output references')
    p.add_argument('--full-preservation-validation', action='store_true',
                   help='Check all held-out cached queries, including grasp, instead of the small training preservation bank')
    p.add_argument('--functional-preservation-only',action='store_true',
                   help='Preserve old outputs without optimizing their native objectives again; native validation guards remain')
    p.add_argument('--bag-bank-projection', action='store_true',
                   help='Project/backtrack parameter updates using training-only bag outputs')
    p.add_argument('--bag-bank-interior-fraction', type=float, default=0.)
    p.add_argument('--balance-query-gradients', action='store_true',
                   help='Normalize window/query gradients before their weighted accumulation')
    p.add_argument('--grasp-replay-queries', type=int, default=0,
                   help='Source-balanced training-only cached native grasp queries per update')
    p.add_argument('--grasp-replay-weight',type=float,default=.25,
                   help='Native one-step replay weight alongside autonomous material trajectory learning')
    p.add_argument('--acquisition-start-fraction', type=float, default=1.,
                   help='Cover this fraction of acquisition window starts; held windows still cover their full trajectory')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if a.local_self_contact_guard and not a.persistent_self_sides:
        p.error('The local self-contact guard requires persistent sides')
    if a.held_window_start is not None and (not a.fixed_training_windows or not a.complete_native_references
            or not math.isfinite(a.held_window_start) or a.held_window_start < 0):
        p.error('Use a nonnegative held-window start with fixed full-reference windows')
    if a.material_tangent_only and (not a.material_free_frame_only or a.adapter_feature_learning_rate is not None):
        p.error('Tangent-only fitting requires free-frame mode and frozen conditioning')
    if sum((a.material_velocity_only,a.material_fields_only,a.material_quadrature_only,a.material_normal_fields_only,a.material_free_frame_only,a.material_suspended_only))>1:p.error('Choose one material output scope')
    if a.adapter_feature_learning_rate is not None and (not (a.material_normal_fields_only or a.material_free_frame_only) or not 0<a.adapter_feature_learning_rate<=3e-4):
        p.error('A bounded conditioning rate requires normal material fitting')
    if a.learn_contact_fraction and (not a.coupled_free_adapter_only or a.material_velocity_only or a.material_fields_only
            or a.material_quadrature_only or a.material_normal_fields_only or a.material_free_frame_only or a.material_suspended_only
            or not 0<a.contact_fraction_learning_rate<=1e-3):
        p.error('Joint tangent training needs the full material adapter scope and a bounded separate contact rate')
    if (a.material_velocity_only or a.material_fields_only or a.material_quadrature_only or a.material_normal_fields_only or a.material_free_frame_only or a.material_suspended_only) and not a.coupled_free_adapter_only:
        p.error('Material velocity fitting requires adapter-only scope')
    if (a.freeze_coupled_body or a.freeze_base_surface) and not a.full_surface_coupling:
        p.error('The explicit freezing flags require full surface coupling')
    if a.cold_acquisition_interval < 1:
        p.error('Cold acquisition interval must be positive')
    if not 0<=a.material_position_tolerance<=.05:
        p.error('Use zero or a material-relative position tolerance up to5cm')
    if not 0<=a.motion_target_radius<=6:
        p.error('Use a Native motion target radius of0..6')
    if not 0<=a.native_drape_weight<=10 or (a.native_drape_weight and a.body_only):
        p.error('Use a Native panel weight in[0,10] with a material readout scope')
    if a.drape_focused_objective and not (
            a.material_suspended_only and a.held_window_start is not None and a.native_drape_weight
            and a.surface_shape_guard and a.grasp_retention_guard):
        p.error('Drape-focused fitting requires a suspended head, held windows, panel loss and shape/grasp guards')
    if a.drape_focused_objective and (a.native_bending_weight or a.raw_surface_shape_weight):
        p.error('Drape-focused fitting uses panel loss and the optional accepted-state shape penalty')
    if not 0 <= a.native_fold_weight <= 10 or (a.native_fold_weight and not a.drape_focused_objective):
        p.error('Use a fold weight in [0,10] with the drape-focused objective')
    if not 0 <= a.native_suspension_depth_weight <= 10 or (
            a.native_suspension_depth_weight and not a.drape_focused_objective):
        p.error('Use a suspension depth weight in [0,10] with the drape-focused objective')
    if not 0<=a.native_bending_weight<=10 or (a.native_bending_weight and a.body_only):
        p.error('Use a Native bending weight in[0,10] with a material readout scope')
    if a.extra_training_reference and not a.complete_native_references:
        p.error('Additional whole-task references require complete Native mode')
    if bool(a.acquisition_reference) != bool(a.acquisition_validation_reference):
        p.error('Acquisition training and validation references must be supplied together')
    if sum((a.body_only,a.coupled_only,a.coupled_free_only,a.coupled_all,a.full_surface_coupling,a.material_coupling_only,a.material_chart_coupling_only,a.joint_surface_readouts_only,a.coupled_free_adapter_only))>1:
        p.error('Choose one material/body readout scope')
    if not 1 <= a.state_gradient_horizon <= 6 or a.steps_per_update % a.state_gradient_horizon:
        p.error('The state gradient horizon must divide the update length and lie within1..6')
    history_sources={str(reference.resolve()):prefix for reference,prefix in a.recovery_initial_history}
    if len(history_sources)!=len(a.recovery_initial_history) or any(
            ref not in {str(p.resolve()) for p in a.extra_training_reference} for ref in history_sources):
        p.error('Every unique own-history source must match an extra training reference')
    if a.recovery_rollout_steps<0 or a.recovery_rollout_steps%a.state_gradient_horizon or (
            a.recovery_rollout_steps and (not history_sources or not a.fixed_training_windows)):
        p.error('Warm recovery segments require matched initial histories, fixed windows and a multiple of the state horizon')
    if a.alternate_cold_recoveries and not (a.recovery_rollout_steps and a.cold_acquisition_steps and a.complete_native_references):
        p.error('Alternation requires both full-task and warm recovery training segments')
    if a.window_warmup < 0 or (a.window_warmup and not a.fixed_training_windows):
        p.error('Nonnegative warmup requires fixed training windows')
    if a.cold_acquisition_steps < 0 or a.cold_acquisition_steps % a.state_gradient_horizon or (a.cold_acquisition_steps and
            (not a.fixed_training_windows or (a.acquisition_reference is None and not a.complete_native_references))):
        p.error('Cold acquisition requires fixed windows, paired references and a nonnegative multiple of the state horizon')
    if not 0 <= a.surface_shape_weight <= 10 or not 0 <= a.raw_surface_shape_weight <= 10:
        p.error('Use a shape penalty weight in[0,10]')
    if (a.surface_shape_weight or a.raw_surface_shape_weight) and (a.body_only or a.coupled_only or a.coupled_all):
        p.error('Shape auxiliary objectives currently require a material-only readout scope')
    if not 0 <= a.grasp_replay_queries <= 16:
        p.error('Use0..16 cached grasp training queries')
    if not 0<=a.grasp_replay_weight<=4:p.error('Grasp replay weight must lie in[0,4]')
    if not 0 <= a.bag_bank_interior_fraction <= .5 or (a.bag_bank_interior_fraction and not a.bag_bank_projection):
        p.error('An interior fraction in[0,.5] requires bag parameter projection')
    if not 0 < a.acquisition_start_fraction <= 1 or (a.acquisition_start_fraction != 1 and
            (not a.fixed_training_windows or (a.acquisition_reference is None and not a.complete_native_references))):
        p.error('Acquisition focus requires fixed windows and an acquisition reference')
    if min(a.updates, a.steps_per_update, a.validation_steps, a.validation_interval, a.patience) < 1:
        p.error('Positive training and validation budgets are required')
    if not 0 < a.learning_rate <= 3e-4:
        p.error('Use a bounded readout learning rate')
    if not 0<a.base_surface_learning_rate<=1e-5:p.error('Use a conservative legacy surface readout rate')
    audits = []
    reference_splits=[(a.training_reference,'training'),(a.validation_reference,'validation')]+[
        (reference,'extra_training') for reference in a.extra_training_reference]
    if len({str(path.resolve()) for path,_ in reference_splits})!=len(reference_splits):
        p.error('Training and validation reference directories must be distinct')
    for reference, split in reference_splits:
        if a.complete_native_references:
            run=json.loads((reference/'run.json').read_text())
            if run['mode']=='continuous_pure_vbd_continuation':
                audit=json.loads((reference/'continuation_audit.json').read_text())
                has_history=str(reference.resolve()) in history_sources
                held_window=(a.held_window_start is not None and a.window_warmup>0
                    and audit.get('phase')=='held')
                if (split!='extra_training' or not (has_history or held_window)
                        or run['status']!='COMPLETE' or audit['status']!='PASS' or audit['split']!='training'
                        or not audit['exact_own_initial_state_and_control'] or not audit['original_rest_reference_unchanged']):
                    raise ValueError('An exact-source, training-only audited own recovery is required')
            else:
                audit=json.loads((reference/'task_audit.json').read_text())
                if (run['mode']!='continuous_pure_vbd_teacher' or run['status']!='COMPLETE'
                        or audit['status']!='PASS' or audit.get('recording_backend')!='pure_vbd_reference'):
                    raise ValueError('A complete task-audited pure VBD grasp trajectory is required')
            audit=dict(audit,split=split,source_material_id=tuple(run['physical_parameters'][k] for k in
                       ('membrane_stiffness','bending_stiffness','membrane_damping','bending_damping')))
        else:
            audit = json.loads((reference/'continuation_audit.json').read_text())
            if audit['status'] != 'PASS' or audit['split'] != split:
                raise ValueError('An audited continuation in the declared split is required')
        audits.append(audit)
    if audits[0]['source_material_id'] == audits[1]['source_material_id']:
        raise ValueError('Training and validation materials must be distinct')
    if any(row['source_material_id']==audits[1]['source_material_id'] for row in audits[2:]):
        raise ValueError('Extra training references must not use the validation material')
    os.environ['WP_VBD_NEWTON_ROOT'] = str(ROOT/'.local/newton_pinned_25298')
    os.environ['WP_VBD_STATE_RESIDENCY'] = 'native'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(a.device, ROOT)
    from wp_vbd.newton_source import activate_newton_source, source_record
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow, IntrinsicClothShape, RawClothProposal, NativePanelMoments, window_objective
    from wp_vbd.cached_dynamics import cpu, pack_graphs, pack_state, loss as raw_loss
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd import math3d as so3
    from wp_vbd.multirate_objective import robust
    from train_surface_consolidation import Files, Deck, preservation_fields,detached_fields,preservation_error
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    torch.manual_seed(20261125)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device(a.device)
    if a.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    a.output.mkdir(parents=True, exist_ok=False)
    ACTIVE_OUTPUT = a.output
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    config = configure(dict(saved['model_config']), 'assembly')
    model = MixedSolver(config).to(a.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    if a.full_surface_coupling:
        model.config['direct_surface_body_supervision_weight']=1.
    prefixes = ('direct_response.surface_additive.free_output.',
                'direct_response.surface_additive.free_chart_output.')
    if a.body_only:
        prefixes = ('direct_response.surface_additive.body_contact.',)
    if a.coupled_only:
        prefixes = ('direct_response.surface_additive.body_contact.',
                    'direct_response.surface_additive.contact_material_output.')
        if model.direct_response.surface_additive.contact_material_output is None:
            raise ValueError('Joint coupling needs an initialized local material readout')
    if a.coupled_free_only:
        prefixes = ('direct_response.surface_additive.coupled_free_output.',)
        if model.direct_response.surface_additive.coupled_free_output is None:
            raise ValueError('An initialized articulation-conditioned free readout is required')
    if a.coupled_all:
        prefixes = ('direct_response.surface_additive.body_contact.',
                    'direct_response.surface_additive.contact_material_output.',
                    'direct_response.surface_additive.coupled_free_output.')
        branch = model.direct_response.surface_additive
        if any(getattr(branch, name) is None for name in ('body_contact','contact_material_output','coupled_free_output')):
            raise ValueError('Joint trajectory fitting requires all three initialized coupling readouts')
    if a.material_coupling_only or a.material_chart_coupling_only:
        prefixes = ('direct_response.surface_additive.contact_material_output.',
                    'direct_response.surface_additive.coupled_free_output.')
        branch = model.direct_response.surface_additive
        if any(getattr(branch, name) is None for name in ('contact_material_output','coupled_free_output')):
            raise ValueError('Material coupling requires local and free material readouts')
        if a.material_chart_coupling_only:
            if branch.chart_gate is None:
                raise ValueError('Chart refinement requires the initialized learned position/velocity chart')
            prefixes = (*prefixes, 'direct_response.surface_additive.chart_gate.')
    if a.joint_surface_readouts_only:
        prefixes = ('direct_response.surface_velocity.',*(f'direct_response.surface_additive.{part}.'
            for part in ('output','chart_gate','contact_material_output','coupled_free_output')))
    if a.coupled_free_adapter_only:
        if model.direct_response.surface_additive.coupled_free_adapter is None:
            raise ValueError('Nonlinear adapter refinement requires its initialized checkpoint branch')
        prefixes = ('direct_response.surface_additive.coupled_free_adapter.',)
    if a.material_suspended_only:
        if model.direct_response.surface_additive.coupled_free_adapter.suspended_output is None:
            raise ValueError('Initialize the suspended material head before fitting')
        prefixes = ('direct_response.surface_additive.coupled_free_adapter.suspended_output.',)
    if a.full_surface_coupling:
        prefixes=('direct_response.surface_additive.','direct_response.surface_position.','direct_response.surface_velocity.')
    velocity_scope = None
    if a.material_velocity_only or a.material_fields_only or a.material_quadrature_only or a.material_normal_fields_only or a.material_free_frame_only:
        from wp_vbd.material_velocity_scope import MaterialVelocityScope
        velocity_scope = MaterialVelocityScope(model,quadrature=a.material_fields_only,quadrature_only=a.material_quadrature_only,
            normal_fields_only=a.material_normal_fields_only,free_frame_only=a.material_free_frame_only,
            tangent_only=a.material_tangent_only,
            train_conditioning=a.adapter_feature_learning_rate is not None)
        prefixes = ('direct_response.surface_additive.coupled_free_adapter.' if a.adapter_feature_learning_rate is not None else
                    'direct_response.surface_additive.coupled_free_adapter.output.',)
        if a.material_free_frame_only and a.adapter_feature_learning_rate is None:
            prefixes+=('direct_response.surface_additive.coupled_free_adapter.tangent_output.',)
        if a.material_tangent_only:
            prefixes=('direct_response.surface_additive.coupled_free_adapter.tangent_output.',)
    selected = []
    parameters = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
        if a.freeze_coupled_body and name.startswith('direct_response.surface_additive.body_contact.'):
            parameter.requires_grad_(False)
        if a.freeze_base_surface and name.startswith(('direct_response.surface_position.', 'direct_response.surface_velocity.')):
            parameter.requires_grad_(False)
        if parameter.requires_grad:
            selected.append(name)
            parameters.append(parameter)
    contact_fraction_scope=None
    if a.learn_contact_fraction:
        from wp_vbd.material_velocity_scope import ContactFractionScope
        contact_fraction_scope=ContactFractionScope(model)
        selected=[name for name,p in model.named_parameters() if p.requires_grad]
        parameters=[p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError('The declared initialized surface/body readout is required')
    if a.adapter_feature_learning_rate is not None:
        head_ids={id(p) for p in velocity_scope.output_parameters}
        optimizer=torch.optim.AdamW([
            dict(params=[p for p in parameters if id(p) in head_ids],lr=a.learning_rate),
            dict(params=[p for p in parameters if id(p) not in head_ids],lr=a.adapter_feature_learning_rate)],weight_decay=0.)
    elif a.full_surface_coupling:
        legacy=lambda name:name.startswith(('direct_response.surface_position.','direct_response.surface_velocity.'))
        optimizer=torch.optim.AdamW([dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not legacy(n)],lr=a.learning_rate),
            dict(params=[p for n,p in model.named_parameters() if p.requires_grad and legacy(n)],lr=a.base_surface_learning_rate)],weight_decay=.001)
    elif contact_fraction_scope:
        contact_ids={id(p) for p in contact_fraction_scope.parameters}
        optimizer=torch.optim.AdamW([
            dict(params=[p for p in parameters if id(p) not in contact_ids],lr=a.learning_rate,weight_decay=.001),
            dict(params=contact_fraction_scope.parameters,lr=a.contact_fraction_learning_rate,weight_decay=0.)])
    else:optimizer = torch.optim.AdamW(parameters, lr=a.learning_rate, weight_decay=0. if velocity_scope else .001)
    forbidden = dict(vbd=0, featherstone=0)
    for cls, name in ((newton.solvers.SolverVBD, 'vbd'), (newton.solvers.SolverFeatherstone, 'featherstone')):
        def forbid(*args, _name=name, **kwargs):
            forbidden[_name] += 1
            raise AssertionError('Native dynamics is forbidden during student training')
        cls.__init__ = forbid
        cls.step = forbid
    train = ClothReferenceWindow(a.training_reference, model, wp, newton, a.device,
                                motion_target_radius=a.motion_target_radius,
                                persistent_self_sides=a.persistent_self_sides,
                                local_self_contact_guard=a.local_self_contact_guard)
    validation = ClothReferenceWindow(a.validation_reference, model, wp, newton, a.device,
                                     motion_target_radius=a.motion_target_radius,
                                     persistent_self_sides=a.persistent_self_sides,
                                     local_self_contact_guard=a.local_self_contact_guard)
    training_episodes = [train]
    validation_episodes = [validation]
    training_episodes.extend(ClothReferenceWindow(reference,model,wp,newton,a.device,
        motion_target_radius=a.motion_target_radius,persistent_self_sides=a.persistent_self_sides,
        local_self_contact_guard=a.local_self_contact_guard)
        for reference in a.extra_training_reference)
    if a.acquisition_reference:
        for reference, held, episodes in ((a.acquisition_reference, train, training_episodes),
                                          (a.acquisition_validation_reference, validation, validation_episodes)):
            run = json.loads((reference/'run.json').read_text())
            if run['mode'] != 'continuous_pure_vbd_teacher' or not run['endpoint_audit']['valid']:
                raise ValueError('Acquisition requires a valid independent native teacher')
            keys = ('membrane_stiffness', 'bending_stiffness', 'membrane_damping', 'bending_damping')
            if any(run['physical_parameters'][k] != held.run['physical_parameters'][k] for k in keys):
                raise ValueError('Acquisition and held references must use the same declared material in each split')
            episodes.append(ClothReferenceWindow(reference, model, wp, newton, a.device,
                                                motion_target_radius=a.motion_target_radius,
                                                persistent_self_sides=a.persistent_self_sides,
                                                local_self_contact_guard=a.local_self_contact_guard))
    for episode in training_episodes:
        episode.deployment_training_stepper=a.deployment_training_stepper
        if str(episode.reference.resolve()) in history_sources:
            from native_continuation_history import load_initial_history
            episode.initial_history,episode.initial_history_metadata=load_initial_history(
                history_sources[str(episode.reference.resolve())],episode.run,episode.arrays,saved['model'])
            if a.recovery_rollout_steps>=len(episode.arrays['physical_time']):
                raise ValueError('Warm recovery exceeds its authored control schedule')
    required_training_steps = (a.window_warmup+a.steps_per_update if a.fixed_training_windows
                               else a.updates*a.steps_per_update)
    def window_start(episode):
        if a.held_window_start is None:
            return 0
        local_time = a.held_window_start - episode.run.get('source_start_time_s', 0.)
        return max(0, math.ceil(180 * local_time - 1e-8))

    if any(window_start(e)+required_training_steps >= len(e.arrays['physical_time']) for e in training_episodes):
        raise ValueError('Continuous student episode exceeds its authored control schedule')
    cold_episode=train if a.complete_native_references else training_episodes[-1]
    if a.cold_acquisition_steps and a.cold_acquisition_steps >= len(cold_episode.arrays['physical_time']):
        raise ValueError('Cold acquisition exceeds its authored control schedule')
    if any(window_start(e)+a.validation_steps >= len(e.arrays['physical_time']) for e in validation_episodes):
        raise ValueError('Validation exceeds its authored control schedule')
    shapes = {id(e): IntrinsicClothShape(e) for e in training_episodes+validation_episodes} if (
        a.surface_shape_weight or a.raw_surface_shape_weight or a.surface_shape_guard) else {}
    raw_proposal = RawClothProposal(model.direct_response) if a.raw_surface_shape_weight else None
    panels={id(e):NativePanelMoments(e.authored_initial_particles,e.arrays['faces'],e.e.corner_id,a.device)
            for e in training_episodes+validation_episodes} if a.native_drape_weight else {}
    calls = [0]
    def count(*args):
        calls[0] += 1
    hook = model.protected_response.hierarchy.register_forward_hook(count)
    files = Files()
    manifest = json.loads(a.manifest.read_text())
    if manifest['status'] != 'COMPLETE':
        raise ValueError('Complete preservation manifest required')
    baseline = torch.load(manifest['checkpoint'], map_location='cpu', weights_only=True)
    if digest(manifest['checkpoint']) != manifest['checkpoint_sha256']:
        raise ValueError('Frozen encoding checkpoint changed')
    for key, value in baseline['model'].items():
        allowed=key.startswith('direct_response.surface_additive.') or (
            (a.joint_surface_readouts_only or a.full_surface_coupling) and key.startswith('direct_response.surface_velocity.')) or (
            a.full_surface_coupling and key.startswith('direct_response.surface_position.'))
        if not allowed and not torch.equal(value, saved['model'][key]):
            raise ValueError('Preservation latent upstream differs: '+key)
    bank = {}
    for group in ('bag', 'twist', 'replay'):
        rows = []
        for source in manifest['sources']:
            if source['group'] != group:
                continue
            encoded = files.get(source['encoded_path'], source['encoded_sha256'])
            rows.extend((source, record) for record in encoded['records'] if record['split'] == 'training')
        if len(rows) < 6:
            raise ValueError('Six training preservation inputs per group are required')
        if group == 'bag' and a.bag_bank_projection:
            by_source = {}
            for source, record in rows:
                by_source.setdefault(source['source_id'], []).append((source, record))
            bank[group] = []
            for values in by_source.values():
                bank[group].extend([values[round(j*(len(values)-1)/3)] for j in range(4)]
                                  if len(values) > 4 else values)
        else:
            bank[group] = [rows[round(j*(len(rows)-1)/5)] for j in range(6)]

    grasp_replay = []
    if a.grasp_replay_queries:
        for source in manifest['sources']:
            if source['group'] == 'grasp':
                encoded = files.get(source['encoded_path'], source['encoded_sha256'])
                grasp_replay.extend((source, record) for record in encoded['records'] if record['split'] == 'training')
        if not grasp_replay:
            raise ValueError('Native training grasp queries required')
    grasp_deck = Deck(list(range(len(grasp_replay))),
        [{'source_id': source['source_id']} for source, _ in grasp_replay], 20261125)

    validation_bank = bank
    if a.full_preservation_validation:
        validation_bank = {}
        for group in ('bag', 'twist', 'replay', 'grasp'):
            rows = []
            for source in manifest['sources']:
                if source['group'] != group:
                    continue
                encoded = files.get(source['encoded_path'], source['encoded_sha256'])
                rows.extend((source, record) for record in encoded['records'] if record['split'] == 'development')
            if not rows:
                raise ValueError('Held-out preservation inputs required for '+group)
            validation_bank[group] = rows

    def encoded_query(source, record, query_model=None):
        active_model=model if query_model is None else query_model
        group = source['group']
        data = files.get(source['path'], source['sha256'])
        z = record['final_latent'].to(a.device)
        if source['mode'] == 'contact':
            sample = data['samples'][record['locator']['sample_index']]
            value, _, audit = supervised_loss(active_model, sample, a.device, final_latent=z, return_fields=True)
            fields = audit['filtered_fields']
            frame = sample['frame']
        else:
            frame = data['frames'][record['locator']['frame_index']]
            value, detail = raw_loss(active_model, pack_graphs([frame], a.device), final_latent=z,
                                    self_clearance_weight=1. if group == 'twist' else 0.,
                                    surface_dynamics_weight=.5 if group == 'twist' else .25)
            fields = torch.stack((detail['delta'], detail['velocity']*frame['dt']), -2)
        kinds = frame['scene']['values']
        ids = torch.where((kinds['kind'] == 1) & kinds['movable'])[0].to(a.device)
        current=(preservation_fields(dict(frame=frame),fields,coupled=True)
                 if a.full_surface_coupling else fields[:, ids, :, :3])
        return value, current, frame['dt']

    def bank_query(group, index, *, validation=False):
        source, record = (validation_bank if validation else bank)[group][index]
        return encoded_query(source, record)

    references = {}
    initial_bank = {}
    reference_model=None;preservation_reference=None
    if a.preservation_checkpoint:
        prior=torch.load(a.preservation_checkpoint,map_location='cpu',weights_only=True,mmap=True)
        if prior['model'].keys()!=saved['model'].keys():raise ValueError('Preservation model layout differs')
        if any(not key.startswith('direct_response.surface_additive.coupled_free_adapter.')
                and not torch.equal(value,saved['model'][key]) for key,value in prior['model'].items()):
            raise ValueError('Preservation model differs outside the independent material adapter')
        reference_model=MixedSolver(config).to(a.device).eval().requires_grad_(False)
        reference_model.load_state_dict(prior['model'],strict=True)
        preservation_reference=dict(path=str(a.preservation_checkpoint.resolve()),sha256=digest(a.preservation_checkpoint))
    with torch.no_grad():
        for group in bank:
            values = []
            for index in range(len(bank[group])):
                value, fields, _ = bank_query(group, index)
                if reference_model is not None:
                    _,fields,_=encoded_query(*bank[group][index],query_model=reference_model)
                references[group, index, False] = detached_fields(fields)
                values.append(float(value))
            initial_bank[group] = sum(values)/len(values)
        if a.full_preservation_validation:
            for group, rows in validation_bank.items():
                values = []
                for index in range(len(rows)):
                    value, fields, _ = bank_query(group, index, validation=True)
                    if reference_model is not None and group=='bag':
                        _,fields,_=encoded_query(*rows[index],query_model=reference_model)
                    if group == 'bag':
                        references[group, index, True] = detached_fields(fields)
                    values.append(float(value))
                initial_bank[group] = sum(values)/len(values)
    if reference_model is not None:del reference_model

    def bag_anchor():
        terms = []
        for index in range(len(bank['bag'])):
            _, fields, dt = bank_query('bag', index)
            terms.append(preservation_error(fields,references['bag', index, False],dt))
        return torch.stack(terms).mean()
    budget = GpuBudget(a.device, 6.)
    hashes = {}
    for source in [*sorted((ROOT/'src/wp_vbd').rglob('*.py')), Path(__file__).resolve()]:
        relative = source.relative_to(ROOT)
        target = a.output/'implementation_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[str(relative)] = digest(source)
    (a.output/'implementation_snapshot.json').write_text(json.dumps(hashes, indent=2)+'\n')
    report = dict(status='INITIALIZING', updates=0, selected_update=0, native_selected_update=0, validation=[], steps=[],
        learn_contact_fraction=a.learn_contact_fraction,
        contact_fraction_learning_rate=a.contact_fraction_learning_rate if a.learn_contact_fraction else None,
        effective_contact_fraction_parameters=contact_fraction_scope.effective_parameters if contact_fraction_scope else 0,
        normal_contact_and_conditioning_frozen=bool(contact_fraction_scope),
        joint_surface_readouts_only=a.joint_surface_readouts_only,
        coupled_free_adapter_only=a.coupled_free_adapter_only,
        grasp_replay_weight=a.grasp_replay_weight,
        native_panel_reference_policy='authored_original_geometry_and_height_v2',
        standalone_warm_recovery_segments=True,
        full_surface_coupling=a.full_surface_coupling,complete_native_references=a.complete_native_references,
        freeze_coupled_body=a.freeze_coupled_body,freeze_base_surface=a.freeze_base_surface,
        cold_acquisition_interval=a.cold_acquisition_interval,
        base_surface_learning_rate=a.base_surface_learning_rate,
        functional_preservation_only=a.functional_preservation_only,
        checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=digest(a.checkpoint),
        manifest=str(a.manifest.resolve()), manifest_sha256=digest(a.manifest),
        training_reference=str(a.training_reference.resolve()), validation_reference=str(a.validation_reference.resolve()),
        extra_training_references=[str(path.resolve()) for path in a.extra_training_reference],
        own_recovery_initial_histories=[e.initial_history_metadata for e in training_episodes if e.initial_history_metadata],
        recovery_rollout_steps=a.recovery_rollout_steps,preservation_reference=preservation_reference,
        alternate_cold_recoveries=a.alternate_cold_recoveries,
        acquisition_reference=None if a.acquisition_reference is None else str(a.acquisition_reference.resolve()),
        acquisition_validation_reference=None if a.acquisition_validation_reference is None else str(a.acquisition_validation_reference.resolve()),
        trainable_names=selected, trainable_parameters=sum(p.numel() for p in parameters),
        body_only=a.body_only,
        coupled_only=a.coupled_only,
        coupled_free_only=a.coupled_free_only,
        coupled_all=a.coupled_all,
        material_coupling_only=a.material_coupling_only,
        material_chart_coupling_only=a.material_chart_coupling_only,
        preservation_validation_split='development' if a.full_preservation_validation else 'training',
        preservation_validation_queries={group: len(rows) for group, rows in validation_bank.items()},
        training_preservation_queries={group: len(rows) for group, rows in bank.items()},
        bag_bank_projection=a.bag_bank_projection,
        bag_bank_interior_fraction=a.bag_bank_interior_fraction,
        balance_query_gradients=a.balance_query_gradients,
        grasp_replay_queries_per_update=a.grasp_replay_queries,
        grasp_replay_available_training_queries=len(grasp_replay),
        acquisition_start_fraction=a.acquisition_start_fraction,
        cold_acquisition_steps=a.cold_acquisition_steps,
        surface_shape_weight=a.surface_shape_weight,
        material_position_tolerance=a.material_position_tolerance,
        motion_target_radius=a.motion_target_radius,
        native_drape_weight=a.native_drape_weight, held_window_start_s=a.held_window_start,
        drape_focused_objective=a.drape_focused_objective, native_fold_weight=a.native_fold_weight,
        native_suspension_depth_weight=a.native_suspension_depth_weight,
        held_recoveries_with_student_warmup=[str(e.reference) for e in training_episodes
            if e.run['mode']=='continuous_pure_vbd_continuation' and e.initial_history is None],
        local_self_contact_guard=a.local_self_contact_guard, material_suspended_only=a.material_suspended_only,
        native_bending_weight=a.native_bending_weight,
        velocity_loss_labels='native_pose_quadratic_motion' if a.motion_target_radius else 'native_microstep_endpoint',
        motion_target_scope='Loss targets only; Native poses, forward states, controls and causal history unchanged',
        raw_surface_shape_weight=a.raw_surface_shape_weight,
        raw_proposal_scope='After response contact map, before step limiting/final geometric repair; training only',
        surface_shape_guard=a.surface_shape_guard,
        shape_guard_limits=dict(maximum_principal_stretch=1.6, minimum_triangle_area_ratio=.25),
        state_gradient_horizon=a.state_gradient_horizon,
        deployment_training_stepper=a.deployment_training_stepper,
        training_native_io_state_derivatives_frozen=a.deployment_training_stepper and a.state_gradient_horizon==1,
        training_native_io_straight_through=a.deployment_training_stepper,
        continuous_student_episode=not a.fixed_training_windows,
        fixed_training_windows=a.fixed_training_windows,window_warmup=a.window_warmup,
        steps_per_update=a.steps_per_update,
        grasp_retention_guard=a.grasp_retention_guard,
        validation_uses_deployment_stepper=True,state_residency='native',
        maximum_updates=a.updates, validation_steps=a.validation_steps, native_solver_calls=forbidden,
        newton_source=source_record(), parent_weights_unchanged_except_declared_scope=True,
        teacher_reads='Each window initial state, authored controls, loss targets only; no within-window resets',
        backward='Explicit truncated state horizon, frozen metrics/active sets/history and STE boundary; not exact adjoint',
        scope='Exploratory short autonomous refinement; complete tasks and original twist still required')
    report['reference_sha256'] = {}
    if velocity_scope:
        report.update(material_velocity_only=a.material_velocity_only,material_fields_only=a.material_fields_only,
            material_normal_fields_only=a.material_normal_fields_only,adapter_feature_learning_rate=a.adapter_feature_learning_rate,
            material_free_frame_only=a.material_free_frame_only,
            material_tangent_only=a.material_tangent_only,
            effective_trainable_parameters=velocity_scope.effective_parameters,
                      material_quadrature_only=a.material_quadrature_only,contact_conditioning_and_fraction_frozen=True)
    for episode in training_episodes+validation_episodes:
        report['reference_sha256'][str(episode.reference.resolve())] = {
            name: digest(episode.reference/name) for name in
            ('run.json', 'trajectory.npz', 'continuation_audit.json') if (episode.reference/name).exists()}

    def write():
        report['gpu'] = budget.report()
        temporary = a.output/'training.tmp'
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(a.output/'training.json')

    def checkpoint(name, recovery=False):
        if velocity_scope:velocity_scope.check()
        if contact_fraction_scope:contact_fraction_scope.check()
        state = cpu(model.state_dict())
        for key, value in saved['model'].items():
            if key not in selected and not torch.equal(value, state[key]):
                raise AssertionError('Frozen tensor changed: '+key)
        result = dict(model=state, model_config=config, stage='surface_rollout_refinement_v50',
                      step=report['updates'], qualified=False, report=report)
        if recovery:
            result.update(optimizer=cpu(optimizer.state_dict()), rng_cpu=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else [],
                grasp_replay_deck=grasp_deck.state(),
                student_states=[cpu(pack_state(e.state)) for e in training_episodes],
                student_indices=[e.index for e in training_episodes],
                recovery_scope='Optimizer/RNG/student state retained; exact runtime-cache resume not implemented')
        atomic_save(result, a.output/name)

    def objective(episode, prediction, previous, *, training=False):
        target = episode.target(episode.index)
        panel_loss=prediction.x.sum()*0
        if a.native_drape_weight:
            panel=panels[id(episode)]
            panel_loss=a.native_drape_weight*panel.lifted_weight(target.x)*panel.penalty(prediction.x,target.x)
        if a.drape_focused_objective:
            if a.native_fold_weight:
                panel_loss=panel_loss+a.native_fold_weight*panel.fold_penalty(prediction.x,target.x)
            if a.native_suspension_depth_weight:
                panel_loss=panel_loss+a.native_suspension_depth_weight*panel.suspension_depth_penalty(
                    prediction.x, target.x)
            if training and a.surface_shape_weight:
                panel_loss=panel_loss+a.surface_shape_weight*shapes[id(episode)].penalty(prediction,target)
            return panel_loss
        if a.freeze_coupled_body or not (a.body_only or a.coupled_only or a.coupled_all or a.full_surface_coupling):
            value,terms = window_objective(episode, prediction, target, previous,
                                    elapsed=episode.student_steps/180, material_only=True,
                                    material_position_tolerance=a.material_position_tolerance or None)
            if a.native_bending_weight:
                value=value+a.native_bending_weight*terms.get('cloth_bend',prediction.x.sum()*0)
            if training and a.surface_shape_weight:
                value = value+a.surface_shape_weight*shapes[id(episode)].penalty(prediction, target)
            if training and a.raw_surface_shape_weight:
                if raw_proposal.raw is None:
                    raise RuntimeError('Missing current live raw surface proposal')
                value = value+a.raw_surface_shape_weight*shapes[id(episode)].penalty(
                    raw_proposal.raw, target, worst_weight=1.)
            return value+panel_loss
        ids = torch.where(episode.scene.body & episode.scene.movable)[0]
        if not len(ids):
            raise ValueError('Body trajectory refinement needs movable articulated bodies')
        position = robust(prediction.x[:, ids]-target.x[:, ids], .002).mean()
        rotation = robust(so3.log(so3.multiply(so3.conjugate(target.q[:, ids]),
                                              prediction.q[:, ids])), .02).mean()
        velocity = robust(prediction.v[:, ids]-target.v[:, ids], .02).mean()
        spin = robust(prediction.omega[:, ids]-target.omega[:, ids], .05).mean()
        body = position+.25*rotation+.5*velocity+.125*spin
        if a.body_only:
            return body
        material,terms = window_objective(episode, prediction, target, previous,
                                    elapsed=episode.student_steps/180, material_only=True,
                                    material_position_tolerance=a.material_position_tolerance or None)
        if a.native_bending_weight:
            material=material+a.native_bending_weight*terms.get('cloth_bend',prediction.x.sum()*0)
        if training and a.surface_shape_weight:
            material=material+a.surface_shape_weight*shapes[id(episode)].penalty(prediction,target)
        if training and a.raw_surface_shape_weight:
            if raw_proposal.raw is None:raise RuntimeError('Missing current raw surface proposal')
            material=material+a.raw_surface_shape_weight*shapes[id(episode)].penalty(raw_proposal.raw,target,worst_weight=1.)
        return material+4*body+panel_loss

    validation_steps_total = 0
    validation_calls_total = 0
    validation_intervals_total = 0

    def validate():
        nonlocal validation_steps_total,validation_calls_total,validation_intervals_total
        values = []
        grasp = []
        shape_rows = []
        with torch.no_grad():
            for episode in validation_episodes:
                episode.reset(window_start(episode))
                distances=[]
                calls_before=calls[0]
                maximum_stretch = 0.
                minimum_area = float('inf')
                for step in range(a.validation_steps):
                    previous = episode.state
                    prediction, _ = episode.inference_step()
                    value = objective(episode, prediction, previous)
                    values.append(float(value))
                    if a.surface_shape_guard:
                        stretch, area = shapes[id(episode)].values(prediction)
                        maximum_stretch = max(maximum_stretch, float(stretch.amax()))
                        minimum_area = min(minimum_area, float(area.amin()))
                    target=episode.target(episode.index)
                    distances.append(torch.stack((episode.corner_tool_distance(prediction),
                        episode.corner_tool_distance(target),
                        target.x[:,episode.e.corner_id,2]-episode.scene.rest_x[episode.e.corner_id,2]),-1))
                    validation_intervals_total += 1
                    if (step+1) % 90 == 0:
                        print('VALIDATE_PROGRESS', json.dumps(dict(update=report['updates'],
                            reference=str(episode.reference), intervals=step+1,
                            actual_substeps=episode.runtime.steps, encoder_calls=calls[0]-calls_before,
                            maximum_principal_stretch=maximum_stretch if a.surface_shape_guard else None,
                            minimum_triangle_area_ratio=minimum_area if a.surface_shape_guard else None,
                            corner_tool_distance_m=float(distances[-1][0, 0]))), flush=True)
                validation_steps_total+=episode.runtime.steps
                validation_calls_total+=calls[0]-calls_before
                if a.surface_shape_guard:
                    shape_rows.append(dict(reference=str(episode.reference),
                        maximum_principal_stretch=maximum_stretch, minimum_triangle_area_ratio=minimum_area,
                        passed=maximum_stretch <= 1.6 and minimum_area >= .25))
                trace=torch.stack(distances).squeeze(1).cpu()
                eligible=(trace[:,1]<=.05)&(trace[:,2]>=.05)
                selected=trace[eligible,0]
                # This is a necessary tracking check, not bilateral finger
                # contact or a substitute for the complete independent audit.
                tracking_pass=not len(selected) or bool((selected<=.05).all())
                grasp.append(dict(reference=str(episode.reference),eligible_steps=int(eligible.sum()),
                    maximum_corner_tool_distance_m=float(selected.max()) if len(selected) else None,
                    tracking_fraction=float((selected<=.05).double().mean()) if len(selected) else None,
                    passed=tracking_pass,
                    trace_columns=['model_distance_m','native_distance_m','native_corner_lift_m'],
                    trace=trace.tolist()))
                episode.assert_reference_unchanged()
            ratios = {}
            anchors = []
            for group, rows in validation_bank.items():
                current = []
                for index in range(len(rows)):
                    value, fields, dt = bank_query(group, index, validation=True)
                    current.append(float(value))
                    if group == 'bag':
                        key = (group, index, a.full_preservation_validation)
                        anchors.append(float(preservation_error(fields,references[key],dt)))
                ratios[group] = (sum(current)/len(current))/max(initial_bank[group], 1e-12)
            if report['updates'] == 0 and any(abs(value-1.) > 1e-9 for value in ratios.values()):
                raise AssertionError('Preservation baseline and validation disagree before any parameter update')
        validation.assert_reference_unchanged()
        trace_path=a.output/('validation_grasp_'+str(report['updates']).zfill(3)+'.json')
        trace_path.write_text(json.dumps(grasp,indent=2)+'\n')
        return dict(loss=sum(values)/len(values), bank_ratios=ratios, bag_anchor=sum(anchors)/len(anchors),
            shape_guard_passed=all(row['passed'] for row in shape_rows), shape=shape_rows,
            grasp_tracking_passed=any(row['eligible_steps'] for row in grasp) and all(row['passed'] for row in grasp),
            grasp_tracking_trace=str(trace_path))

    for episode in training_episodes:
        episode.reset(0)
    started = time.perf_counter()
    write()
    best = validate()
    best_value = best['loss']
    native_best_value = best_value
    report['validation'].append(dict(update=0, **best))
    checkpoint('best.pt')
    report['status'] = 'TRAINING'
    write()
    stale = 0
    actual_steps = 0
    requested_training_intervals = 0
    warmup_steps = 0
    for update in range(1, a.updates+1):
        optimizer.zero_grad(set_to_none=True)
        values = []
        window_starts = []
        segment_losses = []
        accumulation = [torch.zeros_like(p) for p in parameters] if a.balance_query_gradients else None
        source_gradient_norms = []
        def accumulate(value, weight=1.):
            if not value.requires_grad:
                return
            if accumulation is None:
                (value*weight).backward()
                return
            gradients = torch.autograd.grad(value, parameters, allow_unused=True)
            squared = sum((g.square().sum() for g in gradients if g is not None), value.new_zeros(()))
            norm = squared.sqrt()
            if not torch.isfinite(norm):
                raise ValueError('Nonfinite source gradient')
            source_gradient_norms.append(float(norm))
            scale = norm.clamp_min(1).reciprocal()*weight
            for total, gradient in zip(accumulation, gradients):
                if gradient is not None:
                    total.add_(gradient.detach()*scale)
        segments = [(episode, a.steps_per_update, False) for episode in training_episodes]
        if (a.cold_acquisition_steps or a.recovery_rollout_steps) and (update-1) % a.cold_acquisition_interval == 0:
            cold=([(train if a.complete_native_references else training_episodes[-1], a.cold_acquisition_steps, True)]
                  if a.cold_acquisition_steps else [])
            if a.recovery_rollout_steps:
                cold.extend((episode,a.recovery_rollout_steps,True)
                    for episode in training_episodes if episode.initial_history is not None)
            segments.extend([cold[((update-1)//a.cold_acquisition_interval)%len(cold)]]
                            if a.alternate_cold_recoveries else cold)
        for episode, segment_steps, cold in segments:
            first_loss = len(values)
            if a.fixed_training_windows:
                earliest = window_start(episode)
                available = len(episode.arrays['physical_time'])-1-a.window_warmup-a.steps_per_update-earliest
                # Deterministic phase coverage; validation materials are
                # never used to choose training starts or states.
                focused=a.complete_native_references or (a.acquisition_reference and episode is training_episodes[-1])
                fraction = a.acquisition_start_fraction if focused else 1.
                phase_count=min(a.updates,8)
                phase=((update-1)%phase_count)/(phase_count-1) if phase_count>1 else 0.
                start = 0 if cold else earliest+round(available*fraction*phase)
                episode.reset(start)
                window_starts.append(dict(reference=str(episode.reference), index=start,
                    warmup_steps=0 if cold else a.window_warmup, training_steps=segment_steps, cold=cold))
                with torch.no_grad():
                    for _ in range(0 if cold else a.window_warmup):
                        before_calls=calls[0]
                        episode.step()
                        actual_steps += calls[0]-before_calls
                        warmup_steps += calls[0]-before_calls
                        requested_training_intervals += 1
            for chunk in range(0, segment_steps, a.state_gradient_horizon):
                episode.state = episode.state.detach()
                chunk_loss = None
                for _ in range(a.state_gradient_horizon):
                    previous = episode.state
                    if raw_proposal is not None:
                        raw_proposal.clear()
                    before_calls=calls[0]
                    prediction, _ = episode.step()
                    actual_steps += calls[0]-before_calls
                    requested_training_intervals += 1
                    value = objective(episode, prediction, previous, training=True)
                    if not torch.isfinite(value):
                        raise ValueError('Nonfinite student objective; do not replace a student state')
                    chunk_loss = value if chunk_loss is None else chunk_loss+value
                    values.append(float(value.detach()))
                if accumulation is None:
                    (chunk_loss/(segment_steps*len(segments))).backward()
                else:
                    accumulate(chunk_loss/a.state_gradient_horizon,
                        a.state_gradient_horizon/(segment_steps*len(segments)))
                if (chunk+a.state_gradient_horizon)%90==0:
                    observed=values[first_loss:]
                    print('TRAIN_PROGRESS',json.dumps(dict(update=update,reference=str(episode.reference),
                        cold=cold,completed_intervals=chunk+a.state_gradient_horizon,
                        requested_intervals=segment_steps,mean_loss=sum(observed)/len(observed))),flush=True)
            segment_values = values[first_loss:]
            segment_losses.append(dict(reference=str(episode.reference), cold=cold,
                steps=segment_steps, mean_loss=sum(segment_values)/len(segment_values)))
        trajectory_gradient=None if accumulation is None else [g.clone() for g in accumulation]
        replay_sources = []
        for index in grasp_deck.take(a.grasp_replay_queries):
            source, record = grasp_replay[index]
            value, _, _ = encoded_query(source, record)
            if not torch.isfinite(value):
                raise ValueError('Nonfinite native grasp replay')
            accumulate(value/(1+initial_bank.get('grasp', 0.)), a.grasp_replay_weight/a.grasp_replay_queries)
            replay_sources.append(source['source_id'])
        for group in bank:
            index = (update-1) % len(bank[group])
            value, fields, dt = bank_query(group, index)
            speed = .002 if group == 'bag' else .02
            anchor = preservation_error(fields,references[group, index, False],dt,material_speed=speed)
            preservation = anchor if a.functional_preservation_only else .1*value+anchor
            accumulate(preservation)
        if accumulation is not None:
            for parameter, gradient in zip(parameters, accumulation):
                parameter.grad = gradient
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        if not torch.isfinite(norm):
            raise ValueError('Nonfinite student gradients')
        step_parameters=None if trajectory_gradient is None else [p.detach().clone() for p in parameters]
        bank_metrics = {}
        if a.bag_bank_projection:
            before = bag_anchor()
            normal = torch.autograd.grad(before, parameters, allow_unused=True)
            previous_parameters = [p.detach().clone() for p in parameters]
        optimizer.step()
        if contact_fraction_scope:contact_fraction_scope.check()
        if a.bag_bank_projection:
            changes = [p.detach()-old for p, old in zip(parameters, previous_parameters)]
            dot = sum((d*g).sum() for d, g in zip(changes, normal) if g is not None)
            squared = sum(g.square().sum() for g in normal if g is not None)
            interior = a.bag_bank_interior_fraction*before.detach()
            projected = bool(before.detach() >= .025 and dot > -interior and squared > 1e-20)
            if projected:
                coefficient = (dot+interior)/squared
                changes = [d-coefficient*g if g is not None else d for d, g in zip(changes, normal)]
            with torch.no_grad():
                alpha = 1.
                for attempt in range(9):
                    for parameter, old, delta in zip(parameters, previous_parameters, changes):
                        parameter.copy_(old+alpha*delta)
                    after = bag_anchor()
                    if bool(after <= .1 or after <= before.detach()):
                        break
                    alpha *= .5
                else:
                    alpha = 0.
                    for parameter, old in zip(parameters, previous_parameters):
                        parameter.copy_(old)
                    after = before.detach()
            bank_metrics = dict(before=float(before.detach()), after=float(after),
                step_scale=alpha, projected=projected)
        model.direct_response.project_parameters()
        trajectory_step_dot=None if trajectory_gradient is None else sum(
            float((g*(p.detach()-old)).sum()) for g,p,old in zip(trajectory_gradient,parameters,step_parameters))
        report['updates'] = update
        row = dict(update=update, student_index=train.index, loss=sum(values)/len(values),
                   approximate_trajectory_gradient_step_dot=trajectory_step_dot,
                   episode_indices=[e.index for e in training_episodes],
                   window_starts=window_starts,
                   segment_losses=segment_losses,
                   grasp_replay_sources=replay_sources,
                   maximum_source_gradient_norm=max(source_gradient_norms, default=None),
                   bag_parameter_trust=bank_metrics,
                   gradient_norm=float(norm), seconds=time.perf_counter()-started)
        report['steps'].append(row)
        report['grasp_replay_seen_sources'] = sorted(grasp_deck.seen)
        print(json.dumps(row), flush=True)
        if update % a.validation_interval == 0 or update == a.updates:
            result = validate()
            native_guards = all(v <= 1.05 for v in result['bank_ratios'].values())
            preservation_guard = native_guards and result['bag_anchor'] <= .25
            guards = (preservation_guard and (not a.grasp_retention_guard or result['grasp_tracking_passed'])
                      and result['shape_guard_passed'])
            report['validation'].append(dict(update=update, preservation_guard_passed=preservation_guard,
                                            selection_guards_passed=guards, **result))
            if native_guards and result['loss'] < native_best_value*(1-.001):
                native_best_value = result['loss']
                report['native_selected_update'] = update
                checkpoint('best_rollout.pt')
            if guards and result['loss'] < best_value*(1-.001):
                best_value = result['loss']
                report['selected_update'] = update
                stale = 0
                checkpoint('best.pt')
            else:
                stale += 1
            checkpoint('recovery.pt', recovery=True)
            print('VALIDATE', update, json.dumps(result), 'selected', report['selected_update'], flush=True)
            if stale >= a.patience:
                report['stop_reason'] = 'Guarded rollout validation plateau'
                break
        budget.observe()
        write()
    for episode in training_episodes:
        episode.assert_reference_unchanged()
    if calls[0] != actual_steps+validation_calls_total:
        raise AssertionError('Expected exactly one shared encoder call per actual student interval')
    report.update(status='COMPLETED', actual_student_steps=actual_steps,
                  training_requested_intervals=requested_training_intervals,training_encoder_calls=actual_steps,
                  training_warmup_steps=warmup_steps,
                  validation_student_steps=validation_steps_total,
                  validation_requested_intervals=validation_intervals_total,
                  validation_backbone_calls=validation_calls_total,
                  validation_uses_deployment_stepper=True,
                  backbone_calls_including_preservation=calls[0], seconds=time.perf_counter()-started)
    report.setdefault('stop_reason', 'Reached declared optimizer update limit')
    checkpoint('recovery.pt', recovery=True)
    write()
    hook.remove()
    if raw_proposal is not None:
        raw_proposal.remove()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if ACTIVE_OUTPUT is not None and ACTIVE_OUTPUT.exists():
            target = ACTIVE_OUTPUT/'training.json'
            report = json.loads(target.read_text()) if target.exists() else {}
            report.update(status='FAILED', error_type=type(error).__name__, error=str(error))
            temporary = target.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(report, indent=2)+'\n')
            temporary.replace(target)
        raise
