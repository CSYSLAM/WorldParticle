"""Source-balanced, guarded training of the zero-compatible surface branch."""
import argparse
import collections
import hashlib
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


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


class Files:
    def __init__(self):self.data=collections.OrderedDict();self.verified={}
    def get(self,path,expected):
        import torch
        stat=Path(path).stat();identity=(stat.st_ino,stat.st_size,stat.st_mtime_ns,expected)
        if self.verified.get(path)!=identity:
            if digest(path)!=expected:raise ValueError('Source changed: '+path)
            self.verified[path]=identity
            self.data.pop(path,None)
        if path not in self.data:self.data[path]=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        self.data.move_to_end(path)
        while len(self.data)>64:self.data.popitem(last=False)
        return self.data[path]


class Deck:
    def __init__(self,indices,metadata,seed):
        self.indices=indices;self.metadata=metadata;self.rng=random.Random(seed);self.queue=[];self.seen=set();self.visited=set()
    def take(self,count):
        result=[]
        for _ in range(count):
            if not self.queue:
                by_source=collections.defaultdict(list)
                for index in self.indices:by_source[self.metadata[index]['source_id']].append(index)
                for values in by_source.values():self.rng.shuffle(values)
                self.queue=[]
                while by_source:
                    keys=list(by_source);self.rng.shuffle(keys)
                    for key in keys:
                        self.queue.append(by_source[key].pop())
                        if not by_source[key]:del by_source[key]
                self.queue.reverse()
            index=self.queue.pop();result.append(index);self.seen.add(self.metadata[index]['source_id']);self.visited.add(index)
        return result
    def state(self):return dict(queue=self.queue,rng=self.rng.getstate(),seen=sorted(self.seen),visited=sorted(self.visited))
    def restore(self,value):self.queue=value['queue'];self.rng.setstate(value['rng']);self.seen=set(value['seen']);self.visited=set(value.get('visited',[]))


def optimization_loss(value,anchor,initial_native,group,*,functional_preservation_only=False,bag_anchor_weight=.05,native_material_rebuild=False):
    """Preserve validated old outputs without simultaneously refitting them."""
    if native_material_rebuild:return value/max(initial_native,1e-12)
    if functional_preservation_only and group in ('bag','replay'):
        return anchor
    return value/(1+initial_native)+(bag_anchor_weight if group=='bag' else .01)*anchor


def preservation_fields(sample,fields,*,coupled=False):
    import torch
    values=sample['frame']['scene']['values'];mobile=values['movable']
    cloth=torch.where((values['kind']==1)&mobile)[0].to(fields.device)
    material=fields[:,cloth,:,:3]
    if not coupled:return material
    bodies=torch.where(values.get('body',values['kind']>=2)&mobile)[0].to(fields.device)
    return dict(cloth=material,body=fields[:,bodies])


def detached_fields(fields):
    if isinstance(fields,dict):return {k:detached_fields(v) for k,v in fields.items()}
    return fields.detach().cpu().clone()


def preservation_error(current,reference,dt,*,material_speed=.002):
    import torch
    if not isinstance(current,dict):return ((current-reference.to(current))/(dt*material_speed)).square().mean()
    cloth=current['cloth'];body=current['body']
    value=cloth.sum()*0
    if cloth.numel():value=value+((cloth-reference['cloth'].to(cloth))/(dt*material_speed)).square().mean()
    if body.numel():
        scale=body.new_tensor([.02]*3+[.05]*3)
        value=value+((body-reference['body'].to(body))/(dt*scale)).square().mean()
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--updates',type=int,default=64);p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--trunk-learning-rate',type=float)
    p.add_argument('--base-surface-learning-rate',type=float,help='Conservative rate for legacy scene-scaled position/velocity readouts during full coupling refinement')
    p.add_argument('--adapter-feature-learning-rate',type=float,help='Separate conditioning-feature rate for the optional material adapter; output uses --learning-rate')
    p.add_argument('--bag-anchor-weight',type=float,default=.05)
    p.add_argument('--balance-query-gradients',action='store_true')
    p.add_argument('--gate-only',action='store_true')
    p.add_argument('--chart-only',action='store_true')
    p.add_argument('--heads-only',action='store_true',help='Fit material output and both physical gates, retaining the message feature trunk')
    p.add_argument('--body-only',action='store_true',help='Calibrate only the zero-initialized driven-body surface-coupling readout')
    p.add_argument('--free-only',action='store_true',help='Fit only free material/integration readouts, keeping the validated contact path frozen')
    p.add_argument('--coupled-free-only',action='store_true',help='Fit only the topology-conditioned free material/integration residual')
    p.add_argument('--coupled-free-adapter-only',action='store_true',help='Train only the nonlinear material-conditioned free coupling adapter')
    p.add_argument('--material-velocity-only',action='store_true',help='Within adapter-only scope, fit only ten velocity rows and freeze contact/conditioning')
    p.add_argument('--material-fields-only',action='store_true',help='Fit velocity and bounded quadrature output rows while freezing the contact fraction and conditioning')
    p.add_argument('--material-normal-quadrature-only',action='store_true',help='Fit only two normal integration-defect rows; freeze velocity, tangential fields, conditioning, contact and robot')
    p.add_argument('--material-normal-fields-only',action='store_true',help='Fit normal-projected velocity and quadrature; retain the parent tangent, robot and contact fields')
    p.add_argument('--material-free-frame-only',action='store_true',help='Jointly fit normal and tangent free-material velocity/quadrature; protect the old contact and robot functions')
    p.add_argument('--material-terminal-fields-only',action='store_true',help='Fit only the separate normal/tangent endpoint velocity readouts; freeze the complete displacement function')
    p.add_argument('--normal-bending-weight',type=float,default=.5,
                   help='Training-only signed Native hinge weight for the normal material scope')
    p.add_argument('--normal-velocity-weight',type=float,default=.5,
                   help='Training-only normal velocity weight for the normal material scope')
    p.add_argument('--native-material-rebuild',action='store_true',help='Rebuild the new full material response against Native labels, not the unqualified initial material output; complete task gates remain mandatory')
    p.add_argument('--learn-contact-fraction',action='store_true',help='Also learn only the separate Gamma tangent fraction through the actual contact map; normal and conditioning stay frozen')
    p.add_argument('--contact-fraction-learning-rate',type=float,default=3e-4)
    p.add_argument('--native-shape-selection-guard',action='store_true',
                   help='Report held-out Native proposal distortion and reject updates that worsen its baseline admissibility envelope')
    p.add_argument('--joint-coupled-adapter-only',action='store_true',help='Fit free material adaptation together with existing local contact and robot reaction readouts')
    p.add_argument('--coupled-boundary-only',action='store_true',help='Fit only local material contact and robot reaction; retain the entire material prior and free adapter')
    p.add_argument('--full-surface-coupling',action='store_true',help='Jointly fit the post-encoding material graph, surface position/velocity, contact and driven-body response using full Native trajectories')
    p.add_argument('--freeze-coupled-body',action='store_true',help='Preserve the driven-body response while refining the full material graph')
    p.add_argument('--freeze-base-surface',action='store_true',help='Preserve the existing scene-scaled surface position and velocity readouts')
    p.add_argument('--coupling-learning-rate',type=float,default=1e-5,help='Conservative rate for existing contact/body readouts in joint coupling refinement')
    p.add_argument('--material-chart-coupling-only',action='store_true',help='Fit existing chart, local material and free coupling readouts only')
    p.add_argument('--joint-surface-readouts-only',action='store_true',help='Jointly fit endpoint velocity, material impulse/defect and chart readouts; freeze spatial/temporal/body weights')
    p.add_argument('--joint-surface-motion-weight',type=float,default=0.,help='Training-only native endpoint impulse and quadrature supervision on grasp queries')
    p.add_argument('--cold-grasp-queries',type=int,default=0,help='Additional source-balanced short-history native grasp queries each update')
    p.add_argument('--held-grasp-queries',type=int,default=0,help='Additional source-balanced continuous VBD queries after2s; training split only')
    p.add_argument('--replay-queries',type=int,default=6,help='Other-object replay queries per update')
    p.add_argument('--grasp-queries',type=int,default=4,help='Regular whole-trajectory grasp queries per update, without replacement within each pass')
    p.add_argument('--bag-queries',type=int,default=2)
    p.add_argument('--raw-surface-shape-weight',type=float,default=0.,help='Training-only intrinsic penalty before step limiting/final repair')
    p.add_argument('--continuous-grasp-only',action='store_true',help='Train grasp on continuous native endpoints; retain all held-out compatibility checks and report continuous-native selection separately')
    p.add_argument('--contact-only',action='store_true',help='Fit only the material contact-slip readout, retaining robot and free material paths')
    p.add_argument('--fit-surface-position',action='store_true',help='Also correct the existing post-encoding surface position readout; all other old weights stay frozen')
    p.add_argument('--surface-self-contact-weight',type=float,default=.25)
    p.add_argument('--bag-bank-projection',action='store_true')
    p.add_argument('--bag-bank-interior-fraction',type=float,default=0.,help='First-order preservation decrease to reserve curvature margin at the bank boundary')
    p.add_argument('--functional-bag-anchor',action='store_true')
    p.add_argument('--functional-replay-anchor',action='store_true',help='Preserve actual initial replay proposals, including a trainable legacy position head')
    p.add_argument('--preservation-checkpoint',type=Path,
                   help='Fresh course only: retain immutable bag/replay output banks from this compatible original model, avoiding re-anchoring drift across stages')
    p.add_argument('--functional-preservation-only',action='store_true',help='For coupling-only refinement, protect bag/replay outputs without fitting their native labels again')
    p.add_argument('--calibrate-chart-at-end',action='store_true',help='Validate a single shared output-head shrinkage after fitting, without further updates')
    p.add_argument('--focus-source',help='Additional audited training source, sampled evenly over its time quartiles')
    p.add_argument('--focus-sources',nargs='+',help='Several audited training sources, balanced within each time quartile')
    p.add_argument('--focus-queries',type=int,default=0)
    p.add_argument('--validation-interval',type=int,default=8);p.add_argument('--patience',type=int,default=2)
    p.add_argument('--plateau-metric',choices=('guarded','native'),default='guarded',
                   help='Stop on guarded selection or native-supervision progress; neither relaxes checkpoint selection guards')
    p.add_argument('--reset-plateau',action='store_true',help='Explicitly reset early stopping when continuing an exploratory recovery with a new stop metric')
    p.add_argument('--require-source-coverage-before-stop',action='store_true',
                   help='Explicitly continue past a validation plateau until all selected sources were visited; default stops at the plateau')
    p.add_argument('--require-query-coverage-before-stop',action='store_true',
                   help='Complete one regular pass through every training group before stopping on a plateau')
    p.add_argument('--device',default='cuda:0');p.add_argument('--check-only',action='store_true')
    p.add_argument('--verify-cache-before-fit',action='store_true',help='Verify causal cached encoding/gradients, then train in the same initialized process')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=bool(a.resume))
    coupled_outputs=a.joint_coupled_adapter_only or a.coupled_boundary_only or a.full_surface_coupling
    if a.preservation_checkpoint and (a.resume or not (a.functional_bag_anchor and a.functional_replay_anchor)):
        raise ValueError('An external preservation model requires a fresh course and both functional output banks; recovery already retains its banks')
    if sum((a.material_velocity_only,a.material_fields_only,a.material_normal_quadrature_only,a.material_normal_fields_only,a.material_free_frame_only,a.material_terminal_fields_only))>1:raise ValueError('Choose one material output scope')
    normal_scope=a.material_normal_quadrature_only or a.material_normal_fields_only or a.material_free_frame_only or a.material_terminal_fields_only
    if a.material_terminal_fields_only and a.adapter_feature_learning_rate is not None:
        raise ValueError('Separate terminal fitting must freeze the entire displacement and conditioning function')
    if not 0<=a.normal_bending_weight<=10 or not 0<=a.normal_velocity_weight<=10:
        raise ValueError('Normal objective weights must lie in[0,10]')
    if not normal_scope and (a.normal_bending_weight!=.5 or a.normal_velocity_weight!=.5):
        raise ValueError('Normal objective weights require the normal material scope')
    if (a.material_velocity_only or a.material_fields_only or normal_scope) and not a.coupled_free_adapter_only:
        raise ValueError('Restricted material outputs require adapter-only scope')
    if (a.material_velocity_only or a.material_fields_only) and a.adapter_feature_learning_rate is not None:
        raise ValueError('Velocity-only fitting requires adapter-only scope and frozen conditioning')
    if a.native_material_rebuild and (not a.coupled_free_adapter_only or a.functional_preservation_only or a.bag_bank_projection):
        raise ValueError('Native material rebuilding requires adapter-only Native learning, without initial-output preservation or parameter projection')
    if a.learn_contact_fraction and (not a.native_material_rebuild or a.adapter_feature_learning_rate is None
            or a.material_velocity_only or a.material_fields_only or not 0<a.contact_fraction_learning_rate<=1e-3):
        raise ValueError('Joint tangent fraction requires Native adapter rebuilding with separate feature rate and bounded contact rate')
    if (a.freeze_coupled_body or a.freeze_base_surface) and not a.full_surface_coupling:
        raise ValueError('Explicit freezing requires full-surface-coupling scope')
    a.functional_replay_anchor=a.functional_replay_anchor or a.fit_surface_position
    if a.updates<1 or a.validation_interval<1 or a.patience<1:raise ValueError('Positive course budgets required')
    if not 1<=a.grasp_queries<=64 or not 1<=a.bag_queries<=24:raise ValueError('Use1..64grasp and1..24bag queries per update')
    if a.reset_plateau and not a.resume:raise ValueError('A plateau reset requires an explicit recovery checkpoint')
    if sum((a.gate_only,a.chart_only,a.heads_only,a.body_only,a.free_only,a.coupled_free_only,a.coupled_free_adapter_only,a.joint_coupled_adapter_only,a.coupled_boundary_only,a.full_surface_coupling,a.contact_only,a.material_chart_coupling_only,a.joint_surface_readouts_only))>1:raise ValueError('Choose one readout scope')
    if a.coupled_free_adapter_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Adapter-only fitting preserves all existing readouts')
    if a.joint_coupled_adapter_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Joint coupling keeps legacy position and material trunk frozen')
    if a.coupled_boundary_only and (a.fit_surface_position or a.trunk_learning_rate is not None or a.adapter_feature_learning_rate is not None):
        raise ValueError('Boundary-only refinement freezes material and its conditioning')
    if not 0<a.coupling_learning_rate<=3e-4:raise ValueError('Use a bounded existing-coupling readout rate')
    if a.adapter_feature_learning_rate is not None and (not (a.coupled_free_adapter_only or a.joint_coupled_adapter_only) or not 0<a.adapter_feature_learning_rate<=1e-3):
        raise ValueError('A bounded separate feature rate requires adapter-only refinement')
    if a.functional_preservation_only and (not (a.coupled_free_adapter_only or a.coupled_free_only or a.joint_coupled_adapter_only or a.coupled_boundary_only or a.full_surface_coupling) or
            not a.functional_bag_anchor or not a.functional_replay_anchor):
        raise ValueError('Functional-only replay requires a topology-conditioned free readout and both output reference banks')
    if not math.isfinite(a.joint_surface_motion_weight) or not 0<=a.joint_surface_motion_weight<=10:raise ValueError('Joint motion weight must be in[0,10]')
    if a.joint_surface_readouts_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Joint motion uses the declared frozen-feature velocity/defect readouts')
    if not 0<=a.cold_grasp_queries<=8 or not 1<=a.replay_queries<=24 or not 0<=a.raw_surface_shape_weight<=10:raise ValueError('Use0..8cold,1..24replay queries and0..10raw shape weight')
    if not 0<=a.held_grasp_queries<=8:raise ValueError('Use0..8extra continuous held-cloth queries')
    if a.material_chart_coupling_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Chart/material coupling has one declared readout scope')
    if a.contact_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Contact-only fitting has one declared readout scope')
    if a.coupled_free_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Coupled-free fitting has one declared readout scope')
    if a.body_only and (a.fit_surface_position or a.trunk_learning_rate is not None):raise ValueError('Body-only calibration has one declared parameter scope')
    if a.calibrate_chart_at_end and not a.chart_only:raise ValueError('Chart calibration requires chart-only fitting')
    if a.focus_source and a.focus_sources:raise ValueError('Use either one focused source or the plural source list')
    focus_sources=sorted(a.focus_sources or ([a.focus_source] if a.focus_source else []))
    if len(set(focus_sources))!=len(focus_sources):raise ValueError('Focused training sources must be distinct')
    if bool(focus_sources)!=bool(a.focus_queries) or a.focus_queries<0 or a.focus_queries>8:
        raise ValueError('Focused source and1..8 extra queries must be specified together')
    if not 0<a.learning_rate<=(1e-2 if a.gate_only or a.chart_only else 1e-3):raise ValueError('Learning rate exceeds this readout scope')
    if a.trunk_learning_rate is not None and not 0<a.trunk_learning_rate<=1e-3:raise ValueError('Invalid material-trunk rate')
    if a.base_surface_learning_rate is not None and (not a.full_surface_coupling or not 0<a.base_surface_learning_rate<=1e-4):
        raise ValueError('A bounded legacy surface rate requires full coupling refinement')
    if not math.isfinite(a.bag_anchor_weight) or a.bag_anchor_weight<0:raise ValueError('Invalid preservation weight')
    if not 0<=a.bag_bank_interior_fraction<=.5 or (a.bag_bank_interior_fraction and not a.bag_bank_projection):
        raise ValueError('Interior bank margin requires projection and a fraction in[0,.5]')
    if not 0<=a.surface_self_contact_weight<=4:raise ValueError('Invalid native self-contact weight')
    if a.device.startswith('cuda'):
        from wp_vbd.gpu_ownership import claim_cuda
        ownership=claim_cuda(a.device,ROOT)
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,loss as raw_loss
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cloth_closed_loop import IntrinsicClothShape
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261125);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(a.device,6.);budget.trim_unused_cache=True
    manifest=json.loads(a.manifest.read_text())
    if manifest['status']!='COMPLETE' or manifest['schema']!='frozen_surface_consolidation_v1':raise ValueError('Complete frozen course required')
    history_policy=manifest.get('grasp_physical_history_policy')
    course_shape_guard=history_policy in ('native_endpoint_after_current_encoding_v2','native_and_autonomous_accepted_history_v3','native_and_observed_material_v4')
    a.native_shape_selection_guard=a.native_shape_selection_guard or course_shape_guard
    if course_shape_guard:
        for source in manifest['sources']:
            if source['group']!='grasp':continue
            if source['mode']=='material_observation':
                from wp_vbd.free_material_observations import SCOPE
                if (history_policy!='native_and_observed_material_v4' or source.get('split')!='training'
                        or source.get('whole_state_supervision') is not False or source.get('observation_scope')!=SCOPE
                        or source.get('observation_maximum_ratio',float('inf'))>1
                        or digest(source['observation_audit'])!=source['observation_audit_sha256']):
                    raise ValueError('Separately certified training-only material observations required')
                check=json.loads(Path(source['observation_audit']).read_text())
                if check['scope']!=SCOPE or check['whole_state_certified'] or check['status']!='PASS_MATERIAL_OBSERVATIONS_ONLY':
                    raise ValueError('Do not confuse partial observation quality with full-state convergence')
                if not (a.material_free_frame_only or a.material_terminal_fields_only):raise ValueError('Partial material observations require an independent free-frame output scope')
                continue
            own=(history_policy in ('native_and_autonomous_accepted_history_v3','native_and_observed_material_v4') and
                 source.get('physical_history_policy')=='actual_autonomous_committed_history_v1')
            if own:
                check=source.get('convergence_check',{})
                if (source.get('split')!='training' or check.get('convergence_scope')!='whole_coupled_state_v2'
                        or check.get('maximum_query_tolerance_ratio',float('inf'))>1):
                    raise ValueError('Own-state grasp labels require training-only coupled convergence')
            elif source.get('physical_history_policy')!='native_endpoint_after_current_encoding_v2':
                raise ValueError('Mixed accepted-history and legacy grasp features are not allowed')
    baseline_path=Path(manifest['checkpoint'])
    if digest(baseline_path)!=manifest['checkpoint_sha256']:raise ValueError('Frozen baseline source changed')
    baseline=torch.load(baseline_path,map_location='cpu',weights_only=True)
    saved=torch.load(a.resume or a.checkpoint or baseline_path,map_location='cpu',weights_only=True)
    query_time_policy=(saved.get('training_objectives',{}).get('query_time_policy','local_reference_time_v1')
                       if a.resume else 'absolute_source_time_and_history_v3')
    if a.resume and a.held_grasp_queries and query_time_policy!='absolute_source_time_and_history_v3':
        raise ValueError('Held-phase sampling was corrected; start a fresh course instead of changing an old recovery deck')
    def query_time(sample):
        provenance=sample['frame']['provenance']
        return (provenance.get('source_time_start',provenance['time_start'])
                if query_time_policy in ('absolute_source_time_and_history_v2','absolute_source_time_and_history_v3') else provenance['time_start'])
    model=MixedSolver(saved['model_config']).to(a.device);model.load_state_dict(saved['model'],strict=True)
    if a.native_material_rebuild:
        material=model.direct_response.surface_additive
        if not (material.coupled_adapter_full_material and material.coupled_material_quadrature and material.coupled_contact_adapter is not None):
            raise ValueError('Native material rebuilding requires full material integration, bounded quadrature and frozen separate contact conditioning')
    prefix='direct_response.surface_additive.'
    adapted_position='direct_response.surface_position.'
    adapted_velocity='direct_response.surface_velocity.'
    def adaptable(name):return name.startswith(prefix) or ((a.fit_surface_position or a.full_surface_coupling) and name.startswith(adapted_position)) or ((a.joint_surface_readouts_only or a.full_surface_coupling) and name.startswith(adapted_velocity))
    for name,value in baseline['model'].items():
        if not adaptable(name) and not torch.equal(value,model.state_dict()[name].cpu()):
            raise ValueError('Frozen baseline tensor differs: '+name)
    parameters=[]
    if a.gate_only and model.direct_response.surface_additive.gate is None:raise ValueError('Gate-only scope requires material gates')
    if a.chart_only and model.direct_response.surface_additive.chart_gate is None:raise ValueError('Chart-only scope requires an integration gate')
    if a.body_only and model.direct_response.surface_additive.body_contact is None:raise ValueError('Body-only scope requires the coupled output module')
    if a.free_only and model.direct_response.surface_additive.free_output is None:raise ValueError('Free-only scope requires a free material adapter')
    if a.coupled_free_only and model.direct_response.surface_additive.coupled_free_output is None:raise ValueError('Coupled-free scope requires its explicit readout')
    if a.coupled_free_adapter_only and model.direct_response.surface_additive.coupled_free_adapter is None:raise ValueError('Initialize the material-conditioned adapter before fitting')
    if a.joint_coupled_adapter_only and any(getattr(model.direct_response.surface_additive,name) is None
            for name in ('coupled_free_adapter','contact_material_output','body_contact')):
        raise ValueError('Joint coupling requires initialized free, local contact and body reaction readouts')
    if a.coupled_boundary_only and any(getattr(model.direct_response.surface_additive,name) is None
            for name in ('contact_material_output','body_contact')):
        raise ValueError('Boundary-only refinement requires initialized local contact and body reaction readouts')
    if a.contact_only and model.direct_response.surface_additive.contact_output is None:raise ValueError('Contact-only scope requires its explicit readout')
    if a.material_chart_coupling_only and any(getattr(model.direct_response.surface_additive,k) is None for k in ('chart_gate','contact_material_output','coupled_free_output')):
        raise ValueError('Initialized chart/local/free readouts required')
    if (a.gate_only or a.chart_only) and a.trunk_learning_rate is not None:raise ValueError('A gate-only course has no trainable material trunk')
    if a.heads_only and a.trunk_learning_rate is not None:raise ValueError('Heads-only fitting has no trainable feature trunk')
    for name,parameter in model.named_parameters():
        scope=(prefix+'body_contact.' if a.body_only else prefix+'chart_gate.' if a.chart_only else prefix+'gate.' if a.gate_only else prefix)
        active=(any(name.startswith(prefix+part+'.') for part in ('output','gate','chart_gate'))
                if a.heads_only else name.startswith(scope))
        if a.free_only:
            active=name.startswith((prefix+'free_output.',prefix+'free_chart_output.'))
        if a.coupled_free_only:
            active=name.startswith(prefix+'coupled_free_output.')
        if a.coupled_free_adapter_only:
            active=name.startswith(prefix+'coupled_free_adapter.')
        if a.joint_coupled_adapter_only:
            active=name.startswith(tuple(prefix+part+'.' for part in ('coupled_free_adapter','contact_material_output','body_contact')))
        if a.coupled_boundary_only:
            active=name.startswith(tuple(prefix+part+'.' for part in ('contact_material_output','body_contact')))
        if a.contact_only:
            active=name.startswith(prefix+'contact_output.')
        if a.material_chart_coupling_only:
            active=name.startswith(tuple(prefix+part+'.' for part in ('chart_gate','contact_material_output','coupled_free_output')))
        if a.joint_surface_readouts_only:
            active=name.startswith((adapted_velocity,*(prefix+part+'.' for part in ('output','chart_gate','contact_material_output','coupled_free_output'))))
        if a.full_surface_coupling:
            active=name.startswith((prefix,adapted_position,adapted_velocity))
        active=active or (a.fit_surface_position and name.startswith(adapted_position))
        if a.freeze_coupled_body and name.startswith(prefix+'body_contact.'):
            active=False
        if a.freeze_base_surface and name.startswith((adapted_position,adapted_velocity)):
            active=False
        parameter.requires_grad_(active)
        if active:parameters.append(parameter)
    velocity_scope=None
    if a.material_terminal_fields_only:
        from wp_vbd.material_velocity_scope import MaterialTerminalScope
        velocity_scope=MaterialTerminalScope(model)
        parameters=[p for p in model.parameters() if p.requires_grad]
    elif a.material_velocity_only or a.material_fields_only or normal_scope:
        from wp_vbd.material_velocity_scope import MaterialVelocityScope
        velocity_scope=MaterialVelocityScope(model,quadrature=a.material_fields_only,
            normal_quadrature_only=a.material_normal_quadrature_only,
            normal_fields_only=a.material_normal_fields_only,
            free_frame_only=a.material_free_frame_only,
            train_conditioning=normal_scope and a.adapter_feature_learning_rate is not None)
        parameters=[p for p in model.parameters() if p.requires_grad]
    contact_fraction_scope=None
    if a.learn_contact_fraction:
        from wp_vbd.material_velocity_scope import ContactFractionScope
        contact_fraction_scope=ContactFractionScope(model)
        parameters=[p for p in model.parameters() if p.requires_grad]
    if not parameters:raise ValueError('An additive surface model is required')
    # Only training objectives change; none of these settings alter the
    # legacy readout, the analytic seed or an inference iteration budget.
    model.config.update(direct_surface_dynamics_weight=.5,direct_surface_increment_weight=.25,
                        direct_surface_relative_membrane_rate=True,direct_surface_self_contact_weight=a.surface_self_contact_weight)
    if model.direct_response.surface_residual_contact_mode=='gap_guard':
        model.config['direct_surface_additive_normal_targets']=True
    if model.direct_response.surface_additive.body_contact is not None:
        model.config['direct_surface_body_supervision_weight']=1.
    model.eval();model.direct_response.surface_additive.train()
    preservation_reference=saved.get('preservation_reference') if a.resume else None
    if a.preservation_checkpoint:
        preservation_reference=dict(path=str(a.preservation_checkpoint.resolve()),sha256=digest(a.preservation_checkpoint))
    def forbid(*args,**kwargs):raise AssertionError('Frozen encoder must not run inside this optimizer')
    encoder_forward=model.protected_response.hierarchy.forward
    model.protected_response.hierarchy.forward=forbid
    if a.adapter_feature_learning_rate is not None or a.joint_coupled_adapter_only:
        output_prefix=(prefix+'coupled_free_adapter.output.',prefix+'coupled_free_adapter.tangent_output.')
        heads=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith(output_prefix)]
        conditioning=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith(prefix+'coupled_free_adapter.') and not n.startswith(output_prefix)]
        if not heads or not conditioning:raise ValueError('Both initialized adapter output and conditioning parameters are required')
        optimizer_groups=[dict(params=heads,lr=a.learning_rate),
            dict(params=conditioning,lr=a.adapter_feature_learning_rate or a.learning_rate)]
        if a.joint_coupled_adapter_only:
            existing=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith(prefix+'coupled_free_adapter.')]
            optimizer_groups.append(dict(params=existing,lr=a.coupling_learning_rate))
        if contact_fraction_scope:
            optimizer_groups.append(dict(params=contact_fraction_scope.parameters,
                lr=a.contact_fraction_learning_rate,weight_decay=0.))
        optimizer=torch.optim.AdamW(optimizer_groups,weight_decay=0. if velocity_scope else .01)
    elif a.trunk_learning_rate is None:
        optimizer=torch.optim.AdamW(parameters,lr=a.learning_rate,weight_decay=0. if velocity_scope else .01)
    else:
        def output_head(name):
            parts=('output.','contact_output.','body_contact.output.')
            if a.full_surface_coupling:parts+=('coupled_free_output.','coupled_free_adapter.output.','contact_material_output.')
            return name.startswith(tuple(prefix+part for part in parts)) or name.startswith((adapted_position,adapted_velocity) if a.full_surface_coupling else (adapted_position,))
        base=lambda name:a.base_surface_learning_rate is not None and name.startswith((adapted_position,adapted_velocity))
        heads=[p for n,p in model.named_parameters() if p.requires_grad and output_head(n) and not base(n)]
        trunk=[p for n,p in model.named_parameters() if p.requires_grad and not output_head(n) and not base(n)]
        optimizer_groups=[dict(params=heads,lr=a.learning_rate),dict(params=trunk,lr=a.trunk_learning_rate)]
        if a.base_surface_learning_rate is not None:
            optimizer_groups.append(dict(params=[p for n,p in model.named_parameters() if p.requires_grad and base(n)],lr=a.base_surface_learning_rate))
        optimizer=torch.optim.AdamW(optimizer_groups,weight_decay=.01)
    files=Files();records=[];groups=collections.defaultdict(list);validation=collections.defaultdict(list)
    for source in manifest['sources']:
        encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        native_data=files.get(source['path'],source['sha256']) if a.continuous_grasp_only and source['group']=='grasp' else None
        for index,record in enumerate(encoded['records']):
            continuous=False
            if native_data is not None:
                if source['mode']!='contact':raise ValueError('Continuous grasp supervision requires contact endpoints')
                sample=native_data['samples'][record['locator']['sample_index']]
                continuous=sample['frame']['provenance']['label_kind']=='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT'
                if record['split']=='training' and not continuous:continue
            row=dict(encoded_path=source['encoded_path'],encoded_sha256=source['encoded_sha256'],index=index,
                     source_id=source['source_id'],group=source['group'],split=record['split'],continuous_native=continuous)
            position=len(records);records.append(row)
            (groups if row['split']=='training' else validation)[row['group']].append(position)
    expected={'twist','grasp','bag','replay'}
    if set(groups)!=expected or set(validation)!=expected:raise ValueError('All four source groups and splits are required')
    # All held-out queries matter: sparse even sampling can miss brief
    # grasp failures and make a conditional mean look falsely reassuring.
    validation_policy='all_held_out_queries_v2'
    decks={group:Deck(indices,records,20261125+j) for j,(group,indices) in enumerate(groups.items())}
    count_per_update=dict(twist=6,grasp=a.grasp_queries,bag=a.bag_queries,replay=a.replay_queries)
    cold_deck=None;cold_counts=collections.Counter()
    if a.cold_grasp_queries:
        cold_indices=[]
        for index in groups['grasp']:
            row=records[index];encoded=files.get(row['encoded_path'],row['encoded_sha256'])
            record=encoded['records'][row['index']];source=encoded['source']
            if source['mode']!='contact':continue
            data=files.get(source['path'],source['sha256']);sample=data['samples'][record['locator']['sample_index']]
            warm=(query_time_policy in ('absolute_source_time_and_history_v2','absolute_source_time_and_history_v3') and
                  source.get('initial_history_policy')=='exact_own_committed_history_v1')
            if not warm and query_time(sample)<=.15 and len(sample['context_frames'])<16:
                cold_indices.append(index);cold_counts[row['source_id']]+=1
        if not cold_indices:raise ValueError('Training-only short-history native queries required')
        cold_deck=Deck(cold_indices,records,20261127)
        count_per_update['grasp']+=a.cold_grasp_queries
    held_deck=None;held_counts=collections.Counter()
    if a.held_grasp_queries:
        held_indices=[]
        for index in groups['grasp']:
            row=records[index];encoded=files.get(row['encoded_path'],row['encoded_sha256'])
            record=encoded['records'][row['index']];source=encoded['source']
            if source['mode']!='contact':continue
            data=files.get(source['path'],source['sha256'])
            sample=data['samples'][record['locator']['sample_index']]
            provenance=sample['frame']['provenance']
            if provenance['label_kind']=='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT' and query_time(sample)>=2.:
                held_indices.append(index);held_counts[row['source_id']]+=1
        if not held_indices:raise ValueError('Audited training continuous VBD held queries required')
        held_deck=Deck(held_indices,records,20261128)
        count_per_update['grasp']+=a.held_grasp_queries
    focused_decks={}
    if focus_sources:
        candidates=[i for i in groups['grasp'] if records[i]['source_id'] in focus_sources]
        if set(records[i]['source_id'] for i in candidates)!=set(focus_sources):
            raise ValueError('Every focused source must belong to the audited training split')
        if len(candidates)<4:raise ValueError('Focused source must be an audited grasp training source with at least4 queries')
        def focus_time(index):
            row=records[index];encoded=files.get(row['encoded_path'],row['encoded_sha256'])
            record=encoded['records'][row['index']];source=encoded['source']
            if source['mode'] not in ('contact','material_observation'):raise ValueError('Focused supervision must be independently qualified current-input data')
            data=files.get(source['path'],source['sha256'])
            return data['samples'][record['locator']['sample_index']]['frame']['provenance']['time_start']
        by_source={source:sorted((i for i in candidates if records[i]['source_id']==source),key=focus_time)
                   for source in focus_sources}
        if any(len(indices)<4 for indices in by_source.values()):
            raise ValueError('Each focused training source needs at least four audited queries')
        for quartile in range(4):
            ids=[i for indices in by_source.values()
                 for i in indices[len(indices)*quartile//4:len(indices)*(quartile+1)//4]]
            focused_decks[str(quartile)]=Deck(ids,records,20261126+quartile)
        count_per_update['grasp']+=a.focus_queries
    group_weight=dict(twist=1.,grasp=1.,bag=.75,replay=.25)
    manifest_sha=digest(a.manifest);update=0;best_score=1.;selected=0;plateau=0
    native_best_score=1.;native_selected=0
    if a.resume:
        if saved.get('plateau_metric','guarded')!=a.plateau_metric and not a.reset_plateau:
            raise ValueError('Changing the recovery stop metric requires an explicit --reset-plateau')
        if saved.get('early_stop_requires_source_coverage',True)!=a.require_source_coverage_before_stop:
            raise ValueError('Resume must preserve the saved early-stop policy; legacy recovery needs --require-source-coverage-before-stop')
        if saved.get('training_objectives',{}).get('joint_surface_motion_weight',0.)!=a.joint_surface_motion_weight:
            raise ValueError('Resume must preserve the joint native motion objective')
        if saved.get('training_objectives',{}).get('held_grasp_queries',0)!=a.held_grasp_queries:
            raise ValueError('Resume must preserve held-query sampling')
        previous_focus=saved.get('training_objectives',{}).get('focus_sources')
        if previous_focus is None and saved.get('focused_decks'):
            raise ValueError('Legacy focused recovery does not declare its source identities; start a fresh course')
        if (previous_focus or [])!=focus_sources:
            raise ValueError('Resume must preserve focused training sources')
        if saved.get('training_objectives',{}).get('focus_queries',0)!=a.focus_queries:
            raise ValueError('Resume must preserve the focused-query count')
        if saved.get('training_objectives',{}).get('functional_preservation_only',False)!=a.functional_preservation_only:
            raise ValueError('Resume must preserve the functional-only replay objective')
        if saved.get('training_objectives',{}).get('native_material_rebuild',False)!=a.native_material_rebuild:
            raise ValueError('Resume must preserve the Native material selection policy')
        if saved.get('training_objectives',{}).get('learn_contact_fraction',False)!=a.learn_contact_fraction:
            raise ValueError('Resume must preserve Gamma fraction scope')
        if saved.get('training_objectives',{}).get('native_shape_selection_guard',False)!=a.native_shape_selection_guard:
            raise ValueError('Resume must preserve Native conditional shape selection')
        if a.learn_contact_fraction and saved['training_objectives'].get('contact_fraction_learning_rate')!=a.contact_fraction_learning_rate:
            raise ValueError('Resume must preserve Gamma fraction rate')
        if saved.get('training_objectives',{}).get('grasp_queries',4)!=a.grasp_queries or saved.get('training_objectives',{}).get('bag_queries',2)!=a.bag_queries:
            raise ValueError('Resume must preserve the per-group query count')
        if saved.get('early_stop_requires_query_coverage',False)!=a.require_query_coverage_before_stop:
            raise ValueError('Resume must preserve full-query coverage policy')
        if saved.get('training_objectives',{}).get('adapter_feature_learning_rate')!=a.adapter_feature_learning_rate:
            raise ValueError('Resume must preserve the adapter optimizer parameter groups')
        if saved.get('training_objectives',{}).get('joint_coupled_adapter_only',False)!=a.joint_coupled_adapter_only:
            raise ValueError('Resume must preserve whole-coupling output protection')
        if saved.get('training_objectives',{}).get('full_surface_coupling',False)!=a.full_surface_coupling:
            raise ValueError('Resume must preserve full-surface coupling scope')
        for name in ('freeze_coupled_body','freeze_base_surface','material_velocity_only','material_fields_only','material_normal_quadrature_only','material_normal_fields_only','material_free_frame_only','material_terminal_fields_only','coupled_boundary_only'):
            if saved.get('training_objectives',{}).get(name,False)!=getattr(a,name):
                raise ValueError('Resume must preserve '+name)
        if normal_scope and saved.get('training_objectives',{}).get('normal_position_objective_version')!=3:
            raise ValueError('Normal-position supervision requires a fresh course, not a legacy mean-loss recovery')
        if normal_scope and any(saved['training_objectives'].get(name,.5)!=getattr(a,name)
                for name in ('normal_bending_weight','normal_velocity_weight')):
            raise ValueError('Resume must preserve normal material objective weights')
        if saved.get('training_objectives',{}).get('base_surface_learning_rate')!=a.base_surface_learning_rate:
            raise ValueError('Resume must preserve legacy surface readout rates')
        if a.joint_coupled_adapter_only and saved['training_objectives']['coupling_learning_rate']!=a.coupling_learning_rate:
            raise ValueError('Resume must preserve existing coupling readout rates')
        if saved.get('trainable_names')!=[n for n,p in model.named_parameters() if p.requires_grad]:
            raise ValueError('Resume must preserve the declared trainable readouts')
        if saved['manifest_sha256']!=manifest_sha:raise ValueError('Recovery corpus differs')
        if saved.get('validation_policy')!=validation_policy:
            raise ValueError('Recovery used sparse validation; start a fresh course with all held-out queries')
        optimizer.load_state_dict(saved['optimizer']);update=saved['step'];best_score=saved['best_score'];selected=saved['selected_update'];plateau=saved['plateau']
        if velocity_scope and any(group['weight_decay'] != 0 for group in optimizer.param_groups):
            raise ValueError('Frozen output rows require zero optimizer weight decay on resume')
        if a.reset_plateau:plateau=0
        native_best_score=saved.get('native_best_score',1.);native_selected=saved.get('native_selected_update',0)
        for group in decks:decks[group].restore(saved['decks'][group])
        if set(saved.get('focused_decks',{}))!=set(focused_decks):raise ValueError('Recovery focused course differs')
        for key,deck in focused_decks.items():deck.restore(saved['focused_decks'][key])
        if cold_deck is not None:
            if saved.get('cold_deck') is None:raise ValueError('Recovery lacks the cold-query sampling state')
            cold_deck.restore(saved['cold_deck'])
        if held_deck is not None:
            if saved.get('held_deck') is None:raise ValueError('Recovery lacks held-query sampling state')
            held_deck.restore(saved['held_deck'])
        torch.set_rng_state(saved['rng_cpu'])
        if a.device.startswith('cuda'):torch.cuda.set_rng_state(saved['rng_cuda'],device=a.device)
    snapshot=a.output/'implementation_snapshot'
    if not snapshot.exists():
        for source in [Path(__file__),ROOT/'scripts/encode_surface_consolidation.py',*(ROOT/'src/wp_vbd').glob('*.py')]:
            target=snapshot/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    source_checkpoint=str(a.checkpoint or saved.get('source_checkpoint') or baseline_path)
    report=dict(status='RUNNING',manifest_sha256=manifest_sha,source_checkpoint=source_checkpoint,
        model_config=model.config,trainable_parameters=sum(p.numel() for p in parameters),completed_updates=update,
        frozen_baseline=manifest['checkpoint_sha256'],training_queries={k:len(v) for k,v in groups.items()},
        validation_queries={k:len(v) for k,v in validation.items()},count_per_update=count_per_update,
        selected_update=selected,validation=[],native_calls_in_optimizer=0,encoder_calls_in_optimizer=0,
        learning_rate=a.learning_rate,trunk_learning_rate=a.trunk_learning_rate,base_surface_learning_rate=a.base_surface_learning_rate,
        adapter_feature_learning_rate=a.adapter_feature_learning_rate,
        functional_preservation_only=a.functional_preservation_only,
        joint_coupled_adapter_only=a.joint_coupled_adapter_only,coupled_boundary_only=a.coupled_boundary_only,full_surface_coupling=a.full_surface_coupling,coupling_learning_rate=a.coupling_learning_rate,
        freeze_coupled_body=a.freeze_coupled_body,freeze_base_surface=a.freeze_base_surface,
        preservation_scope='Cloth translation plus movable body translation/rotation' if coupled_outputs else 'Cloth translation',
        bag_anchor_weight=a.bag_anchor_weight,balance_query_gradients=a.balance_query_gradients,
        gate_only=a.gate_only,bag_bank_projection=a.bag_bank_projection,
        bag_bank_interior_fraction=a.bag_bank_interior_fraction,
        chart_only=a.chart_only,
        heads_only=a.heads_only,
        body_only=a.body_only,
        free_only=a.free_only,
        coupled_free_only=a.coupled_free_only,
        material_chart_coupling_only=a.material_chart_coupling_only,
        trainable_names=[n for n,p in model.named_parameters() if p.requires_grad],
        cold_grasp_queries=a.cold_grasp_queries,cold_training_sources=dict(cold_counts),
        held_grasp_queries=a.held_grasp_queries,held_training_sources=dict(held_counts),
        raw_surface_shape_weight=a.raw_surface_shape_weight,
        continuous_grasp_only=a.continuous_grasp_only,
        joint_surface_readouts_only=a.joint_surface_readouts_only,
        coupled_free_adapter_only=a.coupled_free_adapter_only,
        material_velocity_only=a.material_velocity_only,
        material_fields_only=a.material_fields_only,
        material_normal_quadrature_only=a.material_normal_quadrature_only,
        material_normal_fields_only=a.material_normal_fields_only,
        material_free_frame_only=a.material_free_frame_only,
        material_terminal_fields_only=a.material_terminal_fields_only,
        native_material_rebuild=a.native_material_rebuild,
        native_shape_selection_guard=a.native_shape_selection_guard,
        native_shape_guard_enabled_by_course=course_shape_guard,
        learn_contact_fraction=a.learn_contact_fraction,
        contact_fraction_learning_rate=a.contact_fraction_learning_rate if a.learn_contact_fraction else None,
        effective_contact_fraction_parameters=contact_fraction_scope.effective_parameters if contact_fraction_scope else 0,
        bag_output_anchor_used_for_selection=not a.native_material_rebuild,
        effective_trainable_parameters=(velocity_scope.effective_parameters if velocity_scope else
            sum(p.numel() for p in parameters)-(sum(p.numel() for p in contact_fraction_scope.parameters)
                -contact_fraction_scope.effective_parameters if contact_fraction_scope else 0)),
        joint_surface_motion_weight=a.joint_surface_motion_weight,
        contact_only=a.contact_only,
        fit_surface_position=a.fit_surface_position,surface_self_contact_weight=a.surface_self_contact_weight,
        focus_source=a.focus_source,focus_sources=focus_sources,focus_queries=a.focus_queries,
        plateau_metric=a.plateau_metric,plateau_reset=a.reset_plateau,
        prior_stop_policy=None if not a.resume else dict(metric=saved.get('plateau_metric','guarded'),plateau=saved['plateau'],update=saved['step']),
        validation_policy=validation_policy,
        early_stop_requires_source_coverage=a.require_source_coverage_before_stop,
        early_stop_requires_query_coverage=a.require_query_coverage_before_stop,
        functional_bag_anchor=a.functional_bag_anchor,
        functional_replay_anchor=a.functional_replay_anchor,
        preservation_reference=preservation_reference,
        scope='Frozen baseline, native endpoint/contact/material supervision and explicit bag/replay residual preservation. Teacher-conditioned caches plus same-own-start labels; not multi-step backpropagation through A1 or autonomous task certification.')
    def save_report():
        target=a.output/'training.json';temporary=target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(target)
    def fetch(index):
        row=records[index];encoded=files.get(row['encoded_path'],row['encoded_sha256']);record=encoded['records'][row['index']];source=encoded['source']
        data=files.get(source['path'],source['sha256'])
        sample=data['samples'][record['locator']['sample_index']] if source['mode'] in ('contact','material_observation') else dict(frame=data['frames'][record['locator']['frame_index']])
        return row,sample,record['final_latent'].to(a.device),source['mode']
    functional_references={};replay_references={};joint_statistics={};native_shape_statistics={};normal_statistics={}
    def objective(index,*,training=False):
        row,sample,z,mode=fetch(index)
        if mode=='material_observation':
            if not training:raise ValueError('Partial observations are training only, not full-state validation')
            from wp_vbd.free_material_observations import loss as observation_loss
            value,_=observation_loss(model,sample,a.device,z)
            return value,value*0
        raw_shape=training and row['group']=='grasp' and bool(a.raw_surface_shape_weight)
        joint_motion=row['group']=='grasp' and bool(a.joint_surface_motion_weight)
        track_shape=not training and row['group']=='grasp' and a.native_shape_selection_guard
        normal_motion=row['group']=='grasp' and normal_scope
        if mode=='contact':value,terms,audit=supervised_loss(model,sample,a.device,final_latent=z,
            return_fields=a.functional_bag_anchor and row['group']=='bag',return_proposal=raw_shape or joint_motion or track_shape or normal_motion,
            position_only_auxiliary=training and normal_motion and a.material_normal_quadrature_only)
        else:
            value,detail=raw_loss(model,pack_graphs([sample['frame']],a.device),final_latent=z,
                self_clearance_weight=1. if row['group']=='twist' else 0.,surface_dynamics_weight=.5 if row['group']=='twist' else .25)
        if track_shape:
            if mode!='contact':raise ValueError('Native shape guard requires grasp contact proposals')
            stretch,area=IntrinsicClothShape.from_scene(audit['scene']).values(audit['proposal'])
            native_shape_statistics[index]=(float(stretch.max()),float(area.min()))
        if raw_shape:
            if mode!='contact':raise ValueError('Raw grasp supervision requires real contact geometry')
            value=value+a.raw_surface_shape_weight*IntrinsicClothShape.from_scene(audit['scene']).penalty(
                audit['proposal'],audit['target'],worst_weight=1.)
        if joint_motion:
            from wp_vbd.direct_objective import DirectObjective
            from wp_vbd.cached_dynamics import state as restore_state
            frame=sample['frame']
            joint,_=DirectObjective(audit['scene']).surface_joint_motion(audit['proposal'],audit['target'],
                restore_state(frame['seed'],a.device),sample['contact_packet']['seed_velocity'].to(a.device),frame['dt'])
            joint_statistics[index]=float(joint.detach())
            if training:value=value+a.joint_surface_motion_weight*joint
        if normal_motion:
            from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
            from wp_vbd.multirate_objective import robust
            scene=audit['scene'];seed=audit['seed']
            ids=torch.where((scene.kind==1)&scene.movable)[0]
            faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
            points=seed.x[:,faces]
            area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
            normal=torch.zeros_like(seed.x).index_add(1,faces.flatten(),
                area[:,:,None].expand(-1,-1,3,-1).flatten(1,2))[:,ids]
            normal=torch.nn.functional.normalize(normal,dim=-1,eps=1e-12)
            gain=audit['independent_gain']
            if gain is None or gain.shape[:2]!=(len(seed.x),len(ids)):
                raise ValueError('Normal supervision requires aligned current expert activation')
            weight=gain[...,0]
            error=((audit['proposal'].x[:,ids]-audit['target'].x[:,ids])*normal).sum(-1)
            term=(robust(error,.00025)*weight).sum()/weight.sum().clamp_min(1e-12)
            from wp_vbd.material_strain_features import hinge_coordinates
            hinge=scene.bend_edges[scene.bending_indices]
            free_nodes=seed.x.new_zeros(len(seed.x),scene.n)
            free_nodes[:,ids]=weight
            selected=free_nodes[:,hinge].amin(-1)
            angle=hinge_coordinates(audit['proposal'].x[:,hinge])[0]
            with torch.no_grad():target_angle=hinge_coordinates(audit['target'].x[:,hinge])[0]
            difference=angle-target_angle
            errors=robust(torch.atan2(difference.sin(),difference.cos()),.1)*selected
            bending=errors.sum()/selected.sum().clamp_min(1e-12)
            bending=bending+errors.topk(max(1,(len(hinge)+99)//100),dim=-1).values.mean()
            velocity_error=((audit['proposal'].v[:,ids]-audit['target'].v[:,ids])*normal).sum(-1)
            normal_velocity=(robust(velocity_error,.02)*weight).sum()/weight.sum().clamp_min(1e-12)
            normal_statistics[index]=(float(term.detach()),float(bending.detach()),float(normal_velocity.detach()))
            if training:
                value=value+term+a.normal_bending_weight*bending
                if a.material_normal_fields_only or a.material_free_frame_only or a.material_terminal_fields_only:value=value+a.normal_velocity_weight*normal_velocity
        fields=model.direct_response.last_surface_additive_fields
        anchor=value*0
        if a.functional_bag_anchor and row['group']=='bag':
            if mode!='contact':raise ValueError('Functional bag preservation requires the real contact map')
            current=preservation_fields(sample,audit['filtered_fields'],coupled=coupled_outputs)
            if index not in functional_references:
                raise ValueError('Missing immutable pre-training contact output')
            anchor=preservation_error(current,functional_references[index],sample['frame']['dt'])
        elif a.functional_replay_anchor and row['group']=='replay':
            if mode!='raw':raise ValueError('Replay proposal references require raw-cache mode')
            current=preservation_fields(sample,torch.stack((detail['delta'],detail['velocity']*sample['frame']['dt']),-2),coupled=coupled_outputs)
            anchor=preservation_error(current,replay_references[index],sample['frame']['dt'],material_speed=.02)
        elif fields is not None and row['group'] in ('bag','replay'):
            ids=torch.where((sample['frame']['scene']['values']['kind']==1)&sample['frame']['scene']['values']['movable'])[0].to(a.device)
            speed=.002 if row['group']=='bag' else .02
            anchor=(fields[:,ids,:,:3]/(sample['frame']['dt']*speed)).square().mean()
        return value,anchor
    reference_model=model
    if a.preservation_checkpoint:
        reference_saved=torch.load(a.preservation_checkpoint,map_location='cpu',weights_only=True,mmap=True)
        # These six switches only configure the training objective.
        objective_keys={'direct_surface_dynamics_weight','direct_surface_increment_weight',
            'direct_surface_relative_membrane_rate','direct_surface_self_contact_weight',
            'direct_surface_additive_normal_targets','direct_surface_body_supervision_weight'}
        config_without_objectives=lambda c:{k:v for k,v in c.items() if k not in objective_keys}
        if config_without_objectives(reference_saved['model_config'])!=config_without_objectives(model.config):
            raise ValueError('Preservation model must have exactly the same forward configuration')
        current=model.state_dict();trainable=set(report['trainable_names'])
        if reference_saved['model'].keys()!=current.keys():raise ValueError('Preservation model tensor layout differs')
        if any(not torch.equal(value,current[key].detach().cpu())
                for key,value in reference_saved['model'].items() if key not in trainable):
            raise ValueError('Preservation model changed a tensor outside the declared adaptation scope')
        reference_model=MixedSolver(reference_saved['model_config']).to(a.device).eval().requires_grad_(False)
        reference_model.load_state_dict(reference_saved['model'],strict=True)
        reference_model.protected_response.hierarchy.forward=forbid
    if a.functional_bag_anchor:
        if a.resume:
            if not saved.get('functional_bag_references'):raise ValueError('Recovery lacks the original preservation outputs')
            functional_references=saved['functional_bag_references']
        else:
            with torch.no_grad():
                for index in groups['bag']+validation['bag']:
                    row,sample,z,mode=fetch(index)
                    if mode!='contact':raise ValueError('Bag reference must include actual contact geometry')
                    _,_,audit=supervised_loss(reference_model,sample,a.device,final_latent=z,return_fields=True)
                    functional_references[index]=detached_fields(preservation_fields(sample,audit['filtered_fields'],coupled=coupled_outputs))
        report['functional_bag_reference_count']=len(functional_references)
    if a.functional_replay_anchor:
        if a.resume:
            if not saved.get('functional_replay_references'):raise ValueError('Recovery lacks original replay proposals')
            replay_references=saved['functional_replay_references']
        else:
            from wp_vbd.cached_dynamics import predict
            with torch.no_grad():
                for index in groups['replay']+validation['replay']:
                    _,sample,z,mode=fetch(index)
                    if mode!='raw':raise ValueError('Raw replay proposals required')
                    frame=sample['frame'];batch=pack_graphs([frame],a.device)
                    _,delta,velocity=predict(reference_model,batch,final_latent=z)
                    replay_references[index]=detached_fields(preservation_fields(sample,torch.stack((delta,velocity*frame['dt']),-2),coupled=coupled_outputs))
        report['functional_replay_reference_count']=len(replay_references)
    if reference_model is not model:del reference_model
    def validate():
        model.direct_response.surface_additive.eval();values={}
        with torch.no_grad():
            for group,indices in validation.items():
                raw=[];anchors=[];continuous=[]
                for index in indices:
                    value,anchor=objective(index);raw.append(float(value));anchors.append(float(anchor))
                    if a.continuous_grasp_only and group=='grasp' and records[index]['continuous_native']:
                        continuous.append(float(value))
                values[group]=dict(native=sum(raw)/len(raw),anchor=sum(anchors)/len(anchors))
                if a.joint_surface_motion_weight and group=='grasp':
                    values[group]['joint_native_motion']=sum(joint_statistics[i] for i in indices)/len(indices)
                if normal_scope and group=='grasp':
                    values[group]['normal_native_position']=sum(normal_statistics[i][0] for i in indices)/len(indices)
                    values[group]['normal_native_hinge']=sum(normal_statistics[i][1] for i in indices)/len(indices)
                    if a.material_normal_fields_only or a.material_free_frame_only or a.material_terminal_fields_only:
                        values[group]['normal_native_velocity']=sum(normal_statistics[i][2] for i in indices)/len(indices)
                if a.continuous_grasp_only and group=='grasp':
                    if not continuous:raise ValueError('Held-out continuous-native grasp endpoints required')
                    values[group].update(continuous_native=sum(continuous)/len(continuous),continuous_queries=len(continuous))
                if a.native_shape_selection_guard and group=='grasp':
                    shape=[native_shape_statistics[index] for index in indices]
                    values[group].update(maximum_proposal_stretch=max(s[0] for s in shape),
                        minimum_proposal_area_ratio=min(s[1] for s in shape),
                        unsafe_proposal_fraction=sum(s[0]>1.6 or s[1]<.25 for s in shape)/len(shape))
        model.direct_response.surface_additive.train()
        return values
    # This bank uses training inputs only. Projection changes optimizer
    # updates, never simulation states, physics iterations or inference.
    bank=[]
    bag_sources=collections.defaultdict(list)
    for index in groups['bag']:bag_sources[records[index]['source_id']].append(index)
    for values in bag_sources.values():
        bank += [values[round(j*(len(values)-1)/3)] for j in range(4)] if len(values)>4 else values
    report['bag_bank_indices']=bank
    def bank_anchor():
        from wp_vbd.cached_dynamics import predict
        from wp_vbd.contact_correction_cache import restore
        result=[]
        for index in bank:
            if a.functional_bag_anchor:
                result.append(objective(index)[1]);continue
            _,sample,z,mode=fetch(index);frame=sample['frame'];batch=pack_graphs([frame],a.device)
            contact=restore(batch.scene,sample['contact_packet'])[0] if mode=='contact' else None
            predict(model,batch,final_latent=z,readout_contact=contact)
            fields=model.direct_response.last_surface_additive_fields
            ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
            result.append((fields[:,ids,:,:3]/(frame['dt']*.002)).square().mean())
        return torch.stack(result).mean()
    def save_checkpoint(best=False,native_best=False):
        if velocity_scope:velocity_scope.check()
        if contact_fraction_scope:contact_fraction_scope.check()
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        for name,value in baseline['model'].items():
            if not adaptable(name) and not torch.equal(value,state[name]):raise ValueError('Frozen baseline tensor mutated during training: '+name)
        for name,value in saved['model'].items():
            if name not in report['trainable_names'] and not torch.equal(value,state[name]):
                raise ValueError('Tensor outside the declared readout scope changed: '+name)
        common=dict(model=state,model_config=model.config,step=update,manifest_sha256=manifest_sha,
            source_checkpoint=source_checkpoint,training_stage='frozen_additive_surface_consolidation',qualified=False,
            chart_calibration_scale=report.get('chart_calibration_scale',1.))
        common['preservation_reference']=preservation_reference
        common['validation_policy']=validation_policy
        common['early_stop_requires_source_coverage']=a.require_source_coverage_before_stop
        common['early_stop_requires_query_coverage']=a.require_query_coverage_before_stop
        common['plateau_metric']=a.plateau_metric
        common['trainable_names']=report['trainable_names']
        common['training_objectives']=dict(raw_surface_shape_weight=a.raw_surface_shape_weight,query_time_policy=query_time_policy,
            cold_grasp_queries=a.cold_grasp_queries,replay_queries=a.replay_queries,
            continuous_grasp_only=a.continuous_grasp_only,joint_surface_motion_weight=a.joint_surface_motion_weight,
            held_grasp_queries=a.held_grasp_queries,focus_sources=focus_sources,focus_queries=a.focus_queries,
            functional_preservation_only=a.functional_preservation_only,
            adapter_feature_learning_rate=a.adapter_feature_learning_rate,
            joint_coupled_adapter_only=a.joint_coupled_adapter_only,coupled_boundary_only=a.coupled_boundary_only,full_surface_coupling=a.full_surface_coupling,
            freeze_coupled_body=a.freeze_coupled_body,freeze_base_surface=a.freeze_base_surface,
            material_velocity_only=a.material_velocity_only,
            material_fields_only=a.material_fields_only,
            material_normal_quadrature_only=a.material_normal_quadrature_only,
            material_normal_fields_only=a.material_normal_fields_only,
            material_free_frame_only=a.material_free_frame_only,
            material_terminal_fields_only=a.material_terminal_fields_only,
            normal_position_objective_version=3 if normal_scope else 0,
            normal_bending_weight=a.normal_bending_weight,normal_velocity_weight=a.normal_velocity_weight,
            native_material_rebuild=a.native_material_rebuild,
            learn_contact_fraction=a.learn_contact_fraction,
            native_shape_selection_guard=a.native_shape_selection_guard,
            contact_fraction_learning_rate=a.contact_fraction_learning_rate if a.learn_contact_fraction else None,
            grasp_queries=a.grasp_queries,bag_queries=a.bag_queries,
            base_surface_learning_rate=a.base_surface_learning_rate,coupling_learning_rate=a.coupling_learning_rate)
        recovery=dict(**common,optimizer=optimizer.state_dict(),decks={k:d.state() for k,d in decks.items()},
            focused_decks={k:d.state() for k,d in focused_decks.items()},
            cold_deck=None if cold_deck is None else cold_deck.state(),
            held_deck=None if held_deck is None else held_deck.state(),
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(a.device) if a.device.startswith('cuda') else None,
            baseline_validation=initial,best_score=best_score,selected_update=selected,plateau=plateau)
        recovery.update(native_best_score=native_best_score,native_selected_update=native_selected)
        if a.functional_bag_anchor:recovery['functional_bag_references']=functional_references
        if a.functional_replay_anchor:recovery['functional_replay_references']=replay_references
        atomic_save(recovery,a.output/'recovery.pt')
        if best:
            atomic_save(common,a.output/'best.pt');atomic_save(recovery,a.output/'best_recovery.pt')
        if native_best:
            candidate=dict(common,selection_status='NATIVE_ONLY_EXPLORATORY_AUTONOMOUS_TASK_GATES_REQUIRED')
            atomic_save(candidate,a.output/'best_native.pt');atomic_save(recovery,a.output/'best_native_recovery.pt')
    initial=saved.get('baseline_validation') if a.resume else validate()
    def conditional_shape_guard(values):
        if not a.native_shape_selection_guard:return True
        shape=values['grasp'];base_shape=initial['grasp']
        return (shape['maximum_proposal_stretch']<=max(1.6,base_shape['maximum_proposal_stretch'])+1e-8
            and shape['minimum_proposal_area_ratio']>=min(.25,base_shape['minimum_proposal_area_ratio'])-1e-8)
    def quality(values):
        ratios={k:values[k]['native']/max(initial[k]['native'],1e-12) for k in expected}
        guards=(ratios['bag']<=1.05 and ratios['replay']<=1.05 and ratios['grasp']<=1.02 and ratios['twist']<=1.02 and
                (a.native_material_rebuild or values['bag']['anchor']<=.25))
        guards=guards and conditional_shape_guard(values)
        grasp_score=ratios['grasp']
        if a.continuous_grasp_only:
            grasp_score=values['grasp']['continuous_native']/max(initial['grasp']['continuous_native'],1e-12)
            ratios['continuous_grasp']=grasp_score
            guards=guards and grasp_score<=1.02
        if a.joint_surface_motion_weight:
            grasp_score=values['grasp']['joint_native_motion']/max(initial['grasp']['joint_native_motion'],1e-12)
            ratios['joint_native_motion']=grasp_score
            guards=guards and grasp_score<=1.02
            if coupled_outputs:grasp_score=.5*(grasp_score+ratios['grasp'])
        if normal_scope:
            normal_keys=['normal_native_position','normal_native_hinge']
            if a.material_normal_fields_only or a.material_free_frame_only or a.material_terminal_fields_only:normal_keys.append('normal_native_velocity')
            for key in normal_keys:
                ratios[key]=values['grasp'][key]/max(initial['grasp'][key],1e-12)
                guards=guards and ratios[key]<=1.02
            grasp_score=sum(ratios[key] for key in normal_keys)/len(normal_keys)
        return ratios,guards,.5*(ratios['twist']+grasp_score)
    report['baseline_validation']=initial
    if not a.resume:report['validation'].append(dict(update=0,groups=initial,score=1.,guard_passed=True));save_checkpoint(best=True,native_best=True)
    save_report()
    if a.check_only or a.verify_cache_before_fit:
        # Recompute a real nonempty history one frame at a time, exactly as
        # deployment does. A small old endpoint error must not conceal an
        # incorrectly packed or stale latent cache.
        from wp_vbd.cached_dynamics import encode
        from wp_vbd.temporal_dynamics import PREFIX
        probes=[groups['grasp'][min(12,len(groups['grasp'])-1)]]
        for source in manifest['sources']:
            if source['mode']=='material_observation':
                choices=[i for i in groups['grasp'] if records[i]['source_id']==source['source_id']]
                probes.append(choices[0])
            if source.get('initial_history_policy')=='exact_own_committed_history_v1' and source.get('split')=='training':
                choices=[i for i in groups['grasp'] if records[i]['source_id']==source['source_id']]
                if not choices:raise ValueError('Warm own-history source has no training queries')
                probes.append(choices[min(12,len(choices)-1)])
        checks=[]
        model.protected_response.hierarchy.forward=encoder_forward
        for probe in dict.fromkeys(probes):
            row,sample,z,mode=fetch(probe)
            query=None
            with torch.no_grad():
                if mode=='material_observation':
                    from wp_vbd.cached_dynamics import device_values
                    from wp_vbd.free_material_observations import loss as observation_loss
                    batch=pack_graphs([sample['frame']],a.device)
                    fresh,_=model.direct_response.temporal(sample['spatial_latent'].to(a.device),batch.features,
                        batch.start,sample['frame']['dt'],device_values(sample['history'],a.device))
                    error=float((fresh-z).abs().max())
                    current,_=observation_loss(model,sample,a.device,z)
                    recomputed,_=observation_loss(model,sample,a.device,fresh)
                    if error>1e-5 or not torch.allclose(current,recomputed,rtol=1e-5,atol=2e-5):
                        raise ValueError('Observed causal material features differ')
                    checks.append(dict(source_id=row['source_id'],query=row['index'],maximum_latent_error=error,
                        partial_observations_only=True,whole_state_supervision=False))
                    continue
                temporal=model.direct_response.temporal;past=sample['context_frames'][-temporal.slots:]
                encoded=files.get(row['encoded_path'],row['encoded_sha256']);source=encoded['source']
                data=files.get(source['path'],source['sha256'])
                if data.get('cache_mode')=='frozen_final_latent':
                    if data.get('query_stride',1)!=1:raise ValueError('Check causal parity on the complete training trajectory')
                    query=encoded['records'][row['index']]['locator']['sample_index']
                    past=[s['frame'] for s in data['samples'][max(0,query-temporal.slots):query]]
                tokens=[]
                for frame in past:tokens.append(temporal.project(encode(model,pack_graphs([frame],a.device))))
                frame=sample['frame'];batch=pack_graphs([frame],a.device);spatial=encode(model,batch)
                template=spatial.new_zeros(1,batch.scene.n,temporal.hidden);padding=temporal.slots-len(tokens)
                token_tensor=torch.stack([template]*padding+tokens,2)
                ages=token_tensor.new_tensor([[0.]*padding+[max(0.,frame['provenance']['time_start']-f['provenance']['time_end']) for f in past]])
                valid=torch.tensor([[False]*padding+[True]*len(tokens)],device=a.device)
                if data.get('initial_temporal_history') is not None and query<temporal.slots:
                    memory=data['initial_temporal_history'];elapsed=frame['provenance']['time_start']-data['samples'][0]['frame']['provenance']['time_start']
                    token_tensor[:,:,:padding]=memory[PREFIX+'tokens'][:,:,query:].to(token_tensor)
                    ages[:,:padding]=memory[PREFIX+'age'][:,query:].to(ages)+elapsed
                    valid[:,:padding]=memory[PREFIX+'valid'][:,query:].to(valid.device)
                fresh=dict(sample,spatial_latent=spatial,history={PREFIX+'tokens':token_tensor,PREFIX+'age':ages,PREFIX+'valid':valid})
                uncached,_,_=supervised_loss(model,fresh,a.device)
                latent_error=float((model.direct_response.last_latent-z).abs().max())
                cached,_,_=supervised_loss(model,sample,a.device,final_latent=z)
                if latent_error>1e-4 or not torch.allclose(cached,uncached,rtol=1e-5,atol=2e-5):
                    raise ValueError('Frozen final encoding differs from actual single-frame history: '+str(latent_error))
            checks.append(dict(source_id=row['source_id'],query=row['index'],initial_memory=data.get('initial_temporal_history') is not None,maximum_latent_error=latent_error))
        model.protected_response.hierarchy.forward=forbid
        optimizer.zero_grad(set_to_none=True)
        value,anchor=objective(probe,training=True);(value+.05*anchor).backward()
        norm=sum(float(p.grad.norm()) for p in parameters if p.grad is not None)
        if not math.isfinite(norm) or norm<=0:raise ValueError('No finite additive gradient')
        report.update(cache_verification='PASS',cache_verification_gradient_norm=norm,
            frozen_final_latent_max_abs=max(c['maximum_latent_error'] for c in checks),cache_verification_sources=checks)
        if a.check_only:report.update(status='CHECK_ONLY_PASS',gradient_norm=norm)
        save_report();print('CHECK_ONLY_PASS' if a.check_only else 'CACHE_VERIFICATION_PASS',flush=True)
        if a.check_only:return
        optimizer.zero_grad(set_to_none=True)
    began=time.monotonic()
    while update<a.updates:
        optimizer.zero_grad(set_to_none=True);observed={};cold_sources=[];held_sources=[]
        accumulation=[torch.zeros_like(p) for p in parameters] if a.balance_query_gradients else None
        for group,count in count_per_update.items():
            total=0.
            extra_count=a.focus_queries if group=='grasp' else 0
            cold_count=a.cold_grasp_queries if group=='grasp' else 0
            held_count=a.held_grasp_queries if group=='grasp' else 0
            indices=decks[group].take(count-extra_count-cold_count-held_count)
            for j in range(extra_count):indices+=focused_decks[str((update*extra_count+j)%4)].take(1)
            if cold_count:
                chosen=cold_deck.take(cold_count);indices+=chosen
                cold_sources=[records[i]['source_id'] for i in chosen]
            if held_count:
                chosen=held_deck.take(held_count);indices+=chosen
                held_sources=[records[i]['source_id'] for i in chosen]
            if len(indices)!=count:raise AssertionError('Phase-balanced query count differs from its gradient normalization')
            for index in indices:
                value,anchor=objective(index,training=True)
                loss=optimization_loss(value,anchor,initial[group]['native'],group,
                    functional_preservation_only=a.functional_preservation_only,bag_anchor_weight=a.bag_anchor_weight,
                    native_material_rebuild=a.native_material_rebuild)
                if not torch.isfinite(loss):raise ValueError('Nonfinite native/additive objective')
                if loss.requires_grad:
                    if accumulation is None:(loss*group_weight[group]/count).backward()
                    else:
                        optimizer.zero_grad(set_to_none=True);loss.backward()
                        query_norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
                        if not torch.isfinite(query_norm):raise ValueError('Nonfinite native-query gradient')
                        for total_gradient,parameter in zip(accumulation,parameters):
                            if parameter.grad is not None:total_gradient.add_(parameter.grad,alpha=group_weight[group]/count)
                total+=float(value.detach())/count
            observed[group]=total
        if accumulation is not None:
            for parameter,gradient in zip(parameters,accumulation):parameter.grad=gradient
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite additive gradient')
        bank_metrics={}
        if a.bag_bank_projection:
            before=bank_anchor();reference=torch.autograd.grad(before,parameters,allow_unused=True)
            previous=[p.detach().clone() for p in parameters]
        optimizer.step()
        if a.bag_bank_projection:
            change=[p.detach()-old for p,old in zip(parameters,previous)]
            dot=sum((d*g).sum() for d,g in zip(change,reference) if g is not None)
            squared=sum(g.square().sum() for g in reference if g is not None)
            interior=a.bag_bank_interior_fraction*before.detach()
            projected=bool(before.detach()>=.025 and dot>-interior and squared>1e-20)
            if projected:
                # A tangent step at an active quadratic constraint has
                # positive second-order error and can backtrack forever.
                # Reserve an explicit decrease, keeping the same guard.
                coefficient=(dot+interior)/squared
                change=[d-coefficient*g if g is not None else d for d,g in zip(change,reference)]
            with torch.no_grad():
                alpha=1.
                for attempt in range(9):
                    for parameter,old,delta in zip(parameters,previous,change):parameter.copy_(old+alpha*delta)
                    after=bank_anchor()
                    if bool(after<=.1 or after<=before.detach()):break
                    alpha*=.5
                else:
                    alpha=0.
                    for parameter,old in zip(parameters,previous):parameter.copy_(old)
                    after=before.detach()
            bank_metrics=dict(before=float(before.detach()),after=float(after),step_scale=alpha,projected=projected)
        update+=1;report['completed_updates']=update
        with (a.output/'updates.jsonl').open('a') as file:file.write(json.dumps(dict(update=update,native=observed,gradient_norm=float(norm),bank=bank_metrics,cold_sources=cold_sources,held_sources=held_sources,seconds=time.monotonic()-began))+'\n')
        if update%a.validation_interval==0 or update==a.updates:
            values=validate();ratios,guards,score=quality(values)
            improved=guards and score<best_score*(1-1e-3)
            native_guards=all(ratios[k]<=(1.05 if k in ('bag','replay') else 1.02) for k in expected)
            native_guards=native_guards and conditional_shape_guard(values)
            native_improved=native_guards and score<native_best_score*(1-1e-3)
            if native_improved:native_best_score=score;native_selected=update
            if improved:best_score=score;selected=update
            stop_improved=native_improved if a.plateau_metric=='native' else improved
            plateau=0 if stop_improved else plateau+1
            coverage=all({records[i]['source_id'] for i in groups[k]}<=decks[k].seen for k in groups)
            query_counts={k:len(set(groups[k])&decks[k].visited) for k in groups}
            query_coverage=all(query_counts[k]==len(groups[k]) for k in groups)
            report['validation'].append(dict(update=update,groups=values,ratios=ratios,score=score,guard_passed=guards,
                native_progress=native_improved,plateau_metric=a.plateau_metric,all_training_sources_seen=coverage,
                unique_regular_queries_seen=query_counts,all_training_queries_seen=query_coverage))
            report.update(selected_update=selected,best_score=best_score,plateau=plateau,
                          native_selected_update=native_selected,native_best_score=native_best_score)
            save_checkpoint(best=improved,native_best=native_improved);save_report()
            print(json.dumps(dict(update=update,ratios=ratios,bag_anchor=values['bag']['anchor'],guards=guards,
                selected=selected,native_progress=native_improved,plateau=plateau,plateau_metric=a.plateau_metric)),flush=True)
            if plateau>=a.patience and (coverage or not a.require_source_coverage_before_stop) and (query_coverage or not a.require_query_coverage_before_stop):
                label='Native validation' if a.plateau_metric=='native' else 'Guarded validation'
                report['stop_reason']=label+(' plateau after all selected training sources were visited'
                    if coverage else ' plateau; stopped without requiring remaining source coverage')
                break
        budget.observe()
    if a.calibrate_chart_at_end:
        head=model.direct_response.surface_additive.chart_gate[-1]
        original={k:v.detach().clone() for k,v in head.state_dict().items()}
        report['chart_calibration']=[]
        for scale in (1.,.5,.25,.125,.0625):
            with torch.no_grad():
                for name,parameter in head.named_parameters():parameter.copy_(original[name]*scale)
            values=validate();ratios,guards,score=quality(values)
            report['chart_calibration'].append(dict(scale=scale,groups=values,ratios=ratios,score=score,guard_passed=guards))
            if guards and score<best_score*(1-1e-3):
                best_score=score;selected=update
                report.update(chart_calibration_scale=scale,best_score=score,selected_update=selected)
                save_checkpoint(best=True)
            save_report()
            print(json.dumps(dict(calibration_scale=scale,ratios=ratios,bag_anchor=values['bag']['anchor'],guards=guards,selected=selected)),flush=True)
        # Recovery and best remain the selected calibrated candidate.
        if selected and (a.output/'best.pt').exists():
            chosen=torch.load(a.output/'best.pt',map_location=a.device,weights_only=True)
            model.load_state_dict(chosen['model'],strict=True)
            report['chart_calibration_scale']=chosen.get('chart_calibration_scale',1.)
            save_checkpoint()
    report.update(status='COMPLETED',completed_updates=update,selected_update=selected,wall_seconds=time.monotonic()-began,
        unique_regular_queries_seen={k:len(set(groups[k])&decks[k].visited) for k in groups},
        all_training_queries_seen=all(set(groups[k])<=decks[k].visited for k in groups),
        source_coverage={k:sorted(d.seen) for k,d in decks.items()},
        cold_source_coverage=[] if cold_deck is None else sorted(cold_deck.seen),
        held_source_coverage=[] if held_deck is None else sorted(held_deck.seen),
        focused_source_coverage={key:sorted(deck.seen) for key,deck in focused_decks.items()},
        maximum_cuda_allocated_gib=torch.cuda.max_memory_allocated(a.device)/2**30 if a.device.startswith('cuda') else 0.)
    report.setdefault('stop_reason','Maximum requested optimizer updates reached')
    save_report();print('COMPLETED selected',selected,flush=True)


if __name__=='__main__':main()
